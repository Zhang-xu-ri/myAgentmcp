"""Static argument evidence on already resolved JS/TS call paths. No JS execution."""
import math
import re
import time

from .client_parameters import _properties
from .javascript_callers import _binding_scope, _function_scope
from .javascript_parameters import _items, parameters


_LIMIT = 12
_UNKNOWN = {'status': 'unknown'}
_LITERALS = {'true': True, 'false': False, 'null': None}
_WRAPPERS = {'parenthesized_expression', 'as_expression', 'satisfies_expression', 'non_null_expression'}


def _text(node):
    if node is not None and node.end_byte - node.start_byte <= 160:
        return node.text.decode('utf8')


def _signature(fn):
    """Keep the runtime slots, even if an individual binding cannot be followed."""
    single = fn.child_by_field_name('parameter')
    if single:
        return [(single, None)] if single.type == 'identifier' else [(None, None)]
    formal = fn.child_by_field_name('parameters')
    if not formal or formal.named_child_count > 64:
        return None
    simple = parameters(fn)
    if simple and not any(meta['default_expression'] is not None for _, meta in simple.values()):
        return [(node, None) for node, _ in simple.values()]
    slots = []
    for item in _items(formal):
        if item.type == 'assignment_pattern':
            name, default = item.child_by_field_name('left'), item.child_by_field_name('right')
        elif item.type in ('required_parameter', 'optional_parameter'):
            name, default = item.child_by_field_name('pattern'), item.child_by_field_name('value')
        else:
            name, default = item, None
        if name and name.type == 'this':
            continue
        slots.append((name if name and name.type == 'identifier' else None, default))
    return slots


def _plain_read(node, root):
    """Only allow other reads in the same payload, never a call, write, or escape."""
    while node != root:
        parent = node.parent
        if not parent:
            return False
        if parent == root and root.type == 'arguments':
            return True
        if parent.type == 'member_expression':
            if parent.child_by_field_name('object') != node:
                return False
        elif parent.type not in _WRAPPERS and parent.type not in ('pair', 'object'):
            return False
        node = parent
    return True


def _scalar_copy(ref, value):
    """Reading a known primitive field into a local cannot expose the containing object."""
    member = ref.parent
    if member.type != 'member_expression' or member.child_by_field_name('object') != ref:
        return False
    parent = member.parent
    key = _text(member.child_by_field_name('property'))
    return (parent.type == 'variable_declarator' and parent.child_by_field_name('value') == member
            and 'value' in value.get('fields', {}).get(key, {}))


def _forward(outputs):
    """Keep call-time evidence, but do not treat shared object references as independent values."""
    seen = {}
    remaining = 48
    for decl, value in outputs.items():
        pending = [value]
        while pending:
            current = pending.pop()
            remaining -= 1
            if remaining < 0:
                return False
            fields = current.get('fields')
            if fields:
                origin = current['origin']
                key = (origin['file_path'], origin['line'], origin['column'])
                previous = seen.get(key)
                if previous is not None:
                    outputs[previous] = outputs[decl] = _UNKNOWN
                else:
                    seen[key] = decl
                pending.extend(fields.values())
    return True


class _Flow:
    def __init__(self, scans, deadline):
        self.scans, self.deadline = scans, deadline
        self.bindings, self.signatures = {}, {}

    def _references(self, file, name):
        """Resolve a spelling once against the scopes recorded in the original scan."""
        key = file, name
        if key not in self.bindings:
            refs = self.scans[file][0].get(name, ())
            declarations, uses, writes = {}, {}, set()
            for node, scopes in refs:
                if time.monotonic() >= self.deadline:
                    raise TimeoutError
                scope = _binding_scope(node, scopes)
                if scope == 'write':
                    writes.add(node)
                elif scope is not None:
                    declarations[scope] = node if scope not in declarations else None
            groups = {}
            for node, scopes in refs:
                scope = next((s for s in reversed(scopes) if s in declarations), None)
                decl = declarations.get(scope)
                if decl is not None and node != decl:
                    groups.setdefault(decl, []).append((node, _function_scope(scopes), node in writes))
                    uses[node] = decl
            self.bindings[key] = uses, groups
        return self.bindings[key]

    def _binding(self, node, root):
        uses, groups = self._references(self.file, node.text)
        decl = uses.get(node)
        if not decl or (self.owner and decl.start_byte < self.owner.start_byte):
            return None
        value = self.inputs.get(decl, {})
        init = decl.parent.child_by_field_name('value') if decl.parent.type == 'variable_declarator' else None
        scalar = 'value' in value or (init and init.type in ('string', 'true', 'false', 'null', 'number'))
        for ref, owner, write in groups[decl]:
            if ref == node:
                continue
            if self.owner and owner != self.owner:
                return None
            if ref.start_byte >= self.call.end_byte and not self.in_loop:
                continue
            if write or not (scalar or _plain_read(ref, root) or _scalar_copy(ref, value)):
                return None
        return decl

    def _read(self, node, root, depth=0):
        if time.monotonic() >= self.deadline:
            raise TimeoutError
        self.remaining -= 1
        if not node or depth > 12 or self.remaining < 0:
            return _UNKNOWN
        kind = node.type
        origin = {'file_path': self.file, 'line': node.start_point.row+1, 'column': node.start_point.column}
        if kind in _WRAPPERS:
            return self._read(node.named_child(0), root, depth+1)
        if kind in _LITERALS:
            value = _LITERALS[kind]
        elif kind == 'string' and _text(node) and b'\\' not in node.text:
            value = node.text[1:-1].decode('utf8')
        elif kind in ('number', 'unary_expression') and _text(node):
            raw = _text(node)
            if not re.fullmatch(r'-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?', raw):
                return _UNKNOWN
            value = float(raw) if any(c in raw for c in '.eE') else int(raw)
            if not math.isfinite(value) or abs(value) > 2**53-1:
                return _UNKNOWN
        elif kind in ('identifier', 'shorthand_property_identifier'):
            decl = self._binding(node, root)
            if not decl:
                return _UNKNOWN
            if decl in self.inputs:
                return self.inputs[decl]
            var = decl.parent
            if (var.type != 'variable_declarator' or var.parent.type != 'lexical_declaration'
                    or var.child_by_field_name('name') != decl or var.end_byte > node.start_byte):
                return _UNKNOWN
            init = var.child_by_field_name('value')
            return self._read(init, init, depth+1)
        elif kind == 'member_expression':
            obj = self._read(node.child_by_field_name('object'), root, depth+1)
            key = _text(node.child_by_field_name('property'))
            return obj.get('fields', {}).get(key, _UNKNOWN)
        elif kind == 'object':
            props = _properties(node)
            if props is None or len(props) > _LIMIT or '__proto__' in props or any(len(k) > 160 for k in props):
                return _UNKNOWN
            fields = {k: {**self._read(v, root, depth+1), 'expression': _text(v)} for k, v in props.items()}
            status = 'known' if all(v['status'] == 'known' for v in fields.values()) else 'partial'
            return {'status': status, 'fields': fields, 'origin': origin}
        else:
            return _UNKNOWN
        return {'status': 'known', 'value': value, 'origin': origin}

    def _hop(self, step, inputs, certain):
        self.file, self.owner, self.call, destination, fn = step
        self.inputs, self.remaining = inputs, 96
        if fn not in self.signatures:
            self.signatures[fn] = _signature(fn)
        slots = self.signatures[fn]
        arguments = self.call.child_by_field_name('arguments')
        if slots is None or len(slots) > _LIMIT or not arguments or arguments.named_child_count > 64:
            return [], {}, True
        args = _items(arguments)
        self.in_loop = False
        parent = self.call.parent
        while parent and parent != self.owner:
            if parent.type in ('for_statement', 'for_in_statement', 'while_statement', 'do_statement'):
                self.in_loop = True
                break
            parent = parent.parent
        if self.owner and any(self.owner.start_byte <= ref.start_byte < self.call.end_byte
                              for ref, _ in self.scans[self.file][0].get(b'arguments', ())):
            self.inputs = {}
        rows, outputs = [], {}
        spread = False
        for i, (decl, default) in enumerate(slots):
            arg = args[i] if i < len(args) else None
            spread |= arg is not None and arg.type == 'spread_element'
            row = {'position': i+1, 'parameter': _text(decl), 'expression': _text(arg) if not spread else None}
            value = _UNKNOWN
            if certain and decl and not spread:
                if arg:
                    value = self._read(arg, arguments)
                elif default:
                    row['default_expression'] = _text(default)
                    # Never resolve a callee default against a caller's scope or byte positions.
                    if default.type in ('number', 'string', 'true', 'false', 'null', 'unary_expression'):
                        value = self._read(default, default)
                        if 'origin' in value:
                            value['origin']['file_path'] = destination
            if decl:
                outputs[decl] = value
            rows.append({**value, **row})
        if not _forward(outputs):
            return [], {}, True
        return rows, outputs, self.remaining < 0

    def attach(self, path, steps):
        # Cache declarations globally for this request, but never share values between paths.
        inputs, flow = {}, []
        for index, step in enumerate(steps):
            if time.monotonic() >= self.deadline:
                raise TimeoutError
            rows, inputs, limited = self._hop(step, inputs, path['resolution'] == 'lexical')
            flow.append({'caller': path['functions'][index], 'callee': path['functions'][index+1],
                         'arguments': rows})
            if limited:
                path['parameter_flow_truncated'] = True
        if any(hop['arguments'] for hop in flow):
            path['parameter_flow'] = flow


def attach_argument_flows(traces, scans, deadline):
    """Enrich selected paths only, after caller navigation has finished."""
    flow = _Flow(scans, deadline)
    for path, steps in traces:
        try:
            flow.attach(path, steps)
        except TimeoutError:
            path['parameter_flow_truncated'] = True

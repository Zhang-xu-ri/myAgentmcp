"""Static arguments and branch evidence on resolved JS/TS call paths. No JS execution."""
import math
import re
import time

from .client_arguments import _inactive_arms, match_conditions
from .client_conditions import call_conditions
from .client_parameters import _properties
from .javascript_callbacks import _outer
from .javascript_dispatch import _written
from .javascript_parameters import _items, parameters


_LIMIT = 12
_UNKNOWN = {'status': 'unknown'}
_LITERALS = {'true': True, 'false': False, 'null': None}
_WRAPPERS = {'parenthesized_expression', 'as_expression', 'satisfies_expression', 'non_null_expression'}
_CALLBACK_SOURCES = {
    'fulfilled': ('fulfilled_value',), 'rejected': ('rejection_reason',),
    'per_element': ('element', 'index', 'collection'),
}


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


def _guard_read(ref, controls):
    """A plain test such as opts.flag must not invalidate a later send(opts)."""
    node = ref
    while node not in controls:
        node = node.parent
        if node.type in ('member_expression', 'parenthesized_expression'):
            continue
        if node.type not in ('binary_expression', 'unary_expression'):
            return False
        operator = node.child_by_field_name('operator')
        if not operator or operator.text not in (b'!', b'&&', b'||', b'===', b'!=='):
            return False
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


def _object_key(value):
    origin = value['origin']
    return origin['file_path'], origin['line'], origin['column']


def _after_await(value, changes):
    """Keep the call-time snapshot intact. Only invalidate potentially shared fields."""
    if not value.get('fields'):
        return value
    changed = changes.get(_object_key(value), ())
    if None in changed:
        return _UNKNOWN
    fields = {k: _UNKNOWN if k in changed else _after_await(v, changes)
              for k, v in value['fields'].items()}
    if fields == value['fields']:
        return value
    return {**value, 'fields': fields, 'status': 'partial'}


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
                key = _object_key(current)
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
        self.signatures, self.guards = {}, {}

    def _binding(self, node, root):
        uses, groups = self.scans[self.file][0].bindings(node.text, self.deadline)
        decl = uses.get(node)
        if not decl:
            return None
        if self.owner and decl.start_byte < self.owner.start_byte:
            # A closure can run after registration, so even later writes matter.
            if decl in self.inputs and not any(write for _, _, write in groups[decl]):
                return decl
            return None
        value = self.inputs.get(decl, {})
        init = decl.parent.child_by_field_name('value') if decl.parent.type == 'variable_declarator' else None
        scalar = 'value' in value or (init and init.type in ('string', 'true', 'false', 'null', 'number'))
        for ref, owner, write in groups[decl]:
            if ref == node:
                continue
            if owner != self.owner:
                # A handler created inside the registration cannot alter its preceding guard.
                if (self.cutoff <= self.call.start_byte and self.call.start_byte <= ref.start_byte
                        < self.call.end_byte and not self.in_loop):
                    continue
                return None
            if ref.start_byte >= self.cutoff and not self.in_loop:
                if self.track_changes and not scalar and ref.start_byte >= self.call.end_byte:
                    self.later.setdefault(decl, set()).add(ref)
                continue
            if any(start <= ref.start_byte < end for start, end in self.inactive):
                continue
            if write or not (scalar or _plain_read(ref, root) or _scalar_copy(ref, value)
                             or self.controls and _guard_read(ref, self.controls)):
                return None
        return decl

    def _change(self, value, ref):
        """Track the object actually written, even if only a nested object was passed on."""
        if time.monotonic() >= self.deadline:
            raise TimeoutError
        while value.get('fields'):
            member = _outer(ref).parent
            if member.type != 'member_expression':
                break
            outer = _outer(member)
            if outer.parent.type == 'call_expression' and outer.parent.child_by_field_name('function') == outer:
                # An invoked method can mutate its receiver through this.
                break
            key = _text(member.child_by_field_name('property'))
            if _written(outer):
                self.pending.setdefault(_object_key(value), set()).add(key)
                return
            value, ref = value['fields'].get(key, {}), member
        # An alias or escape can expose every descendant to mutation.
        pending = [value]
        while pending:
            item = pending.pop()
            if fields := item.get('fields'):
                changes = self.pending.setdefault(_object_key(item), set())
                if None not in changes:
                    changes.add(None)
                    pending.extend(fields.values())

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
                value = self.inputs[decl]
            else:
                var = decl.parent
                if (var.type != 'variable_declarator' or var.parent.type != 'lexical_declaration'
                        or var.child_by_field_name('name') != decl or var.end_byte > node.start_byte):
                    return _UNKNOWN
                init = var.child_by_field_name('value')
                value = self._read(init, init, depth+1)
            if self.changes and self.suspension is not None and node.start_byte >= self.suspension:
                value = _after_await(value, self.changes)
            if value.get('fields'):
                for ref in self.later.get(decl, ()):
                    self._change(value, ref)
            return value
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

    def _branch(self, site, certain):
        # Only the syntax is shared. Two callers can supply opposite switch values.
        key = self.file, self.call
        if key not in self.guards:
            guards, _, status = call_conditions(self.call, self.deadline)
            tests = [(node, row['expected']) for row, node in guards]
            self.guards[key] = guards, status, tests, tuple(_inactive_arms(tests))
        guards, status, tests, inactive = self.guards[key]
        self.controls, self.inactive = set(), ()
        if status == 'no_guard_found':
            return
        site.update(conditions=[row for row, _ in guards], condition_status=status, branch_match='unknown')
        if status != 'guarded' or not certain:
            return
        self.controls, self.inactive = {node for node, _ in tests}, inactive
        self.remaining = 96
        values = {}

        def resolve(ref):
            # Later writes must not change a condition already tested.
            self.cutoff = ref.end_byte
            value = self._read(ref, ref).get('value')
            if isinstance(value, (bool, str)):
                values[ref.text.decode('utf8')] = value
                return value

        match = match_conditions(tests, resolve)
        if self.remaining >= 0 and time.monotonic() < self.deadline:
            site['branch_match'] = match
            if values:
                site['argument_values'] = values

    def _dispatch(self, site, certain):
        # The same actions[key]() site can have a different key on every incoming path.
        info = site['dispatch'] = site['dispatch'].copy()
        if not certain or info.get('reason'):
            info['resolution'] = 'candidate'
            return
        if info['kind'] != 'dynamic':
            return
        member = self.call.child_by_field_name('function')
        while member.type in _WRAPPERS:
            member = member.named_child(0)
        key = member.child_by_field_name('index')
        self.remaining, self.cutoff = 96, key.end_byte
        value = self._read(key, key).get('value')
        if key.type in ('identifier', 'member_expression'):
            self.controls.add(key)  # actions[opts.mode](opts.file) only reads opts.mode.
        if isinstance(value, str) and self.remaining >= 0:
            info['key_value'] = value
            info['resolution'] = 'lexical' if value in info['keys'] else 'excluded'
            if value in info.get('unstable_keys', ()):
                info.update(resolution='candidate', reason='unstable_binding')
        elif 'key_value' not in info:
            info['reason'] = 'unknown_key'

    def _hop(self, step, inputs, certain, site):
        self.file, self.owner, self.call, destination, fn = step
        self.suspension = self.scans[self.file][0].suspensions.get(self.owner)
        self.later, self.pending = {}, {}
        self.inputs = inputs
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
        self._branch(site, certain)
        if 'dispatch' in site:
            self._dispatch(site, certain)
            certain = site['dispatch']['resolution'] == 'lexical'
        self.remaining, self.cutoff = 96, self.call.end_byte
        if fn not in self.signatures:
            self.signatures[fn] = _signature(fn)
        slots = self.signatures[fn]
        arguments = self.call.child_by_field_name('arguments')
        if slots is None or len(slots) > _LIMIT or not arguments or arguments.named_child_count > 64:
            return [], {}, True
        args = _items(arguments)
        rows, outputs = [], {}
        spread = False
        callback = site.get('callback')
        sources = ()
        if callback:
            # The handler and registration options are not the handler's arguments.
            if callback['kind'] == 'timer':
                spread = any(a.type == 'spread_element' for a in args[:2])
                args = args[2:]
                self.in_loop = True  # Do not trust a shared object changed after scheduling.
            else:
                sources = _CALLBACK_SOURCES.get(callback['trigger'], ())
                args = []
            # Only forward unchanged primitive captures into a nested lexical callback.
            if (certain and destination == self.file and self.owner
                    and self.owner.start_byte < fn.start_byte < self.owner.end_byte
                    and not self.scans[self.file][0].get(b'arguments')):
                outputs.update((decl, value) for decl, value in inputs.items() if 'value' in value)
        for i, (decl, default) in enumerate(slots):
            arg = args[i] if i < len(args) else None
            spread |= arg is not None and arg.type == 'spread_element'
            row = {'position': i+1, 'parameter': _text(decl), 'expression': _text(arg) if not spread else None}
            if callback:
                row['source'] = ('timer_argument' if arg and not spread else
                                 sources[i] if i < len(sources) else 'unknown')
            value = _UNKNOWN
            if certain and decl and not spread:
                if arg:
                    value = self._read(arg, arguments)
                    # A later argument can suspend before the callee sees this object.
                    if self.changes and (callback or self.suspension is not None
                                         and self.suspension < arguments.end_byte):
                        value = _after_await(value, self.changes)
                elif default and not callback:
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

    def enrich(self, path, steps):
        try:
            return self.attach(path, steps)
        except TimeoutError:
            path['parameter_flow_truncated'] = True
            path['branch_match'] = 'unknown'
            if any('dispatch' in site for site in path['sites']):
                path['resolution'] = 'candidate'
            return True

    def attach(self, path, steps):
        # Cache declarations globally for this request, but never share values between paths.
        inputs, flow = {}, []
        self.changes = {}
        self.track_changes = (any(owner in self.scans[file][0].suspensions for file, owner, *_ in steps)
                              or any(s.get('callback', {}).get('kind') == 'timer' for s in path['sites']))
        certain = path['stop_reason'] != 'candidate'
        for index, step in enumerate(steps):
            if time.monotonic() >= self.deadline:
                raise TimeoutError
            # Paths with a shared suffix also share site dictionaries until this point.
            site = path['sites'][index] = path['sites'][index].copy()
            rows, inputs, limited = self._hop(step, inputs, certain, site)
            for key, changes in self.pending.items():
                self.changes.setdefault(key, set()).update(changes)
            if 'dispatch' in site:
                resolution = site['dispatch']['resolution']
                if resolution == 'excluded':
                    return False
                if resolution == 'candidate':
                    path['resolution'] = 'candidate'
                    certain = False
            flow.append({'caller': path['functions'][index], 'callee': path['functions'][index+1],
                         'arguments': rows})
            if limited:
                path['parameter_flow_truncated'] = True
        if any(hop['arguments'] for hop in flow):
            path['parameter_flow'] = flow
        matches = {s['branch_match'] for s in path['sites'] if 'branch_match' in s}
        if (matches and not certain) or any('callback' in s for s in path['sites']):
            # A reachable registration does not prove the handler will run.
            matches.add('unknown')
        if matches:
            path['branch_match'] = ('excluded' if 'excluded' in matches else
                                    'unknown' if 'unknown' in matches else 'matched')
        return True


def attach_argument_flows(traces, scans, deadline):
    """Enrich selected paths only, after caller navigation has finished."""
    flow = _Flow(scans, deadline)
    for path, steps in traces:
        flow.enrich(path, steps)

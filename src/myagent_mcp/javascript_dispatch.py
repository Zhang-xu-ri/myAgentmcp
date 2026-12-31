"""Bounded reverse lookup through lexical JS aliases and object literals."""
import time
from collections import deque

from .client_conditions import call_conditions
from .javascript_callbacks import _outer, _unwrap
from .javascript_flow import CALLABLES
from .javascript_parameters import _items


def _key(node):
    if not node or node.end_byte - node.start_byte > 160 or b'\\' in node.text:
        return None
    if node.type == 'string':
        return node.text[1:-1].decode()
    if node.type in ('property_identifier', 'shorthand_property_identifier',
                     'shorthand_property_identifier_pattern'):
        return node.text.decode()


def _declarator(value):
    value = _outer(value)
    parent = value.parent
    if parent.type == 'variable_declarator' and parent.child_by_field_name('value') == value:
        return parent.child_by_field_name('name')


def _property(fn):
    parent = _outer(fn).parent
    return parent if parent.type == 'pair' else fn


def _accessor(node):
    return node.type == 'method_definition' and any(c.type in ('get', 'set') for c in node.children)


def object_method_target(packet, path, digest, lookup, runtime, deadline):
    """Source-only fallback for a qualified top-level object method absent from the index."""
    from .javascript_callers import _EXTENSIONS, _module

    if not lookup or lookup.count('.') != 1 or not path.endswith(tuple(_EXTENSIONS)):
        return
    root = _module(packet, path, runtime, deadline)
    if not root:
        return
    receiver, name = lookup.split('.')
    matches = []
    for stmt in root.named_children:
        if time.monotonic() >= deadline:
            return
        if stmt.type == 'export_statement':
            stmt = stmt.child_by_field_name('declaration')
        if not stmt or stmt.type not in ('lexical_declaration', 'variable_declaration'):
            continue
        for decl in _items(stmt):
            binding, obj = decl.child_by_field_name('name'), _unwrap(decl.child_by_field_name('value'))
            if not binding or binding.text != receiver.encode() or not obj or obj.type != 'object':
                continue
            if obj.named_child_count > 64:
                return
            for prop in _items(obj):
                key = prop.child_by_field_name('name') or prop.child_by_field_name('key')
                if _key(key) != name:
                    continue
                fn = _unwrap(prop.child_by_field_name('value')) if prop.type == 'pair' else prop
                if not fn or fn.type not in CALLABLES | {'identifier'} or _accessor(prop):
                    return
                matches.append(prop)
    if len(matches) == 1:
        prop = matches[0]
        return dict(name=name, qualified_name=lookup, kind='method', file_path=path, file_hash=digest,
                    start_line=prop.start_point.row+1, end_line=prop.end_point.row+1, object_name=receiver,
                    provenance=('typescript-tree-sitter' if path.endswith(('.ts', '.tsx', '.mts', '.cts'))
                                else 'javascript-tree-sitter'))


def method_target(refs, wanted, candidate, exact):
    """Match methods on literal objects, never class methods or unrelated bare functions."""
    candidate = candidate or {}
    line = candidate.get('start_line')
    receiver = candidate.get('object_name')
    qualified = candidate.get('qualified_name') or ''
    if not receiver and '.' in qualified:
        prefix = qualified.rsplit('.', 1)[0]
        module = (candidate.get('file_path') or '').rsplit('.', 1)[0].replace('/', '.')
        # A declaration selected by line or short name is qualified by the file, not the object.
        if not (line and candidate.get('kind') == 'method' and prefix == module):
            receiver = prefix.rsplit('.', 1)[-1]
    matches = []
    for fn in refs.methods.get(wanted, ()):
        prop = _property(fn)
        decl = _declarator(prop.parent)
        if not decl or decl.type != 'identifier' or _accessor(prop):
            continue
        if exact is not None:
            if fn != exact:
                continue
        else:
            if line and line not in (fn.start_point.row+1, prop.start_point.row+1):
                continue
            if receiver and receiver != decl.text.decode():
                continue
            # A qualified query without a location refers to the module's receiver.
            if receiver and not line and decl.parent.parent.parent.type not in ('program', 'export_statement'):
                continue
            if fn.type == 'identifier' and not receiver:
                continue
        # A property has no independent module export. Follow its receiver's exports only.
        matches.append((prop, fn, []))
    if len(matches) == 1:
        return matches[0]


def _table(obj):
    """Expose a small set of syntactic choices, without reading computed properties."""
    choices, unstable = {}, False
    if obj.named_child_count > 64:
        return {}, True
    for prop in _items(obj):
        if prop.type == 'pair':
            key = _key(prop.child_by_field_name('key'))
            value = _unwrap(prop.child_by_field_name('value'))
        elif prop.type == 'method_definition':
            key, value = _key(prop.child_by_field_name('name')), prop
        else:
            key, value = _key(prop), prop
        if not key or key == '__proto__' or _accessor(prop) or key in choices:
            unstable = True
        elif value and value.type in CALLABLES:
            choices[key] = key
        elif value and value.type in ('identifier', 'shorthand_property_identifier'):
            choices[key] = value.text[:160].decode(errors='replace')
    return choices, unstable


def _unpack(pattern, key):
    if pattern.named_child_count > 64:
        return
    for part in _items(pattern):
        if part.type == 'pair_pattern':
            name = part.child_by_field_name('value')
            if name and name.type == 'identifier' and _key(part.child_by_field_name('key')) == key:
                yield name
        elif _key(part) == key:
            yield part


def _written(member):
    parent = member.parent
    if parent.type in ('array_pattern', 'rest_pattern', 'pair_pattern'):
        return True
    return (parent.type in ('assignment_expression', 'augmented_assignment_expression', 'for_in_statement',
                            'assignment_pattern')
            and parent.child_by_field_name('left') == member or parent.type == 'update_expression'
            or parent.type == 'unary_expression' and parent.child_by_field_name('operator').text == b'delete')


def _fixed_key(refs, call, deadline):
    """Only a stable string binding or a required strict equality fixes a dynamic key."""
    member = call.child_by_field_name('function')
    while member.type in ('parenthesized_expression', 'as_expression', 'non_null_expression'):
        member = member.named_child(0)
    key = member.child_by_field_name('index')
    if not key or key.type != 'identifier':
        return
    uses, groups = refs.bindings(key.text, deadline)
    decl = uses.get(key)
    if not decl or any(write for _, _, write in groups[decl]) or refs.get(b'arguments'):
        return
    parent = decl.parent
    if parent.type == 'variable_declarator' and parent.end_byte < key.start_byte:
        init = parent.child_by_field_name('value')
        if init and init.type == 'string' and parent.parent.type == 'lexical_declaration':
            return _key(init)
    guards, _, status = call_conditions(call, deadline)
    if status != 'guarded':
        return
    for row, test in guards:
        if test.type != 'binary_expression':
            continue
        op = test.child_by_field_name('operator')
        if not op or (op.text, row['expected']) not in ((b'===', True), (b'!==', False)):
            continue
        left, right = test.child_by_field_name('left'), test.child_by_field_name('right')
        if left.type == 'string':
            left, right = right, left
        if uses.get(left) == decl and right.type == 'string':
            return _key(right)


def _assignment(refs, assignment, deadline):
    """A later assignment supplies a possible binding, never an unconditional replacement."""
    left = assignment.child_by_field_name('left')
    if left.type == 'identifier':
        return refs.bindings(left.text, deadline)[0].get(left), None, None
    if left.type in ('member_expression', 'subscript_expression'):
        base = left.child_by_field_name('object')
        field = _key(left.child_by_field_name('property') or left.child_by_field_name('index'))
        if field and base.type == 'identifier':
            decl = refs.bindings(base.text, deadline)[0].get(base)
            obj = decl and decl.parent.child_by_field_name('value')
            if obj and obj.type == 'object':
                return decl, field, obj
    return None, None, None


def _local_copy(copy, receiver):
    """A previous invocation may already have changed an outer receiver."""
    if copy and (copy.parent.type == 'program' or
                 receiver and receiver.parent.type == 'variable_declarator'
                 and receiver.parent.parent.parent == copy.parent):
        return copy


def _copied_before(copy, write):
    """Only compare statements with a known ordering in the same block."""
    return (copy and write and write.type == 'expression_statement'
            and copy.parent == write.parent and copy.parent.type in ('program', 'statement_block')
            and copy.end_byte <= write.start_byte)


def dispatch_calls(refs, fn, deadline, *, imported=None, callback_refs=None):
    """Follow only references bound to this declaration. Aliases add no call depth."""
    prop = _property(fn)
    if imported:
        seed = fn
        keys, table, unstable = imported
    elif prop.parent.type == 'object':
        seed = _declarator(prop.parent)
        key = _key(prop.child_by_field_name('key') or prop.child_by_field_name('name'))
        table = prop.parent
        keys, unstable = (key,), ()
    else:
        seed = (fn if fn.type == 'identifier' else _declarator(fn) or fn.child_by_field_name('name'))
        keys, table, unstable = (None,), None, ()
    if not seed:
        return [], []

    pending = deque((seed, key, table, 'member' if key else 'direct', False) for key in keys)
    seen, unsafe, tables, found, exports = set(), set(), {}, {}, []
    repacked, writes, captured = {}, {}, {}
    if unstable:
        # Writes in the exporting file have no comparable local statement position.
        writes[table] = dict.fromkeys(unstable)
    callback_uses = []
    remaining = 4096
    while pending:
        decl, key, table, kind, changed = pending.popleft()
        if key and changed:
            unsafe.add(table)
        if (decl, key) in seen:
            continue
        if remaining < 0 or len(seen) >= 64 or time.monotonic() >= deadline:
            refs.dispatch_limited = True
            break
        seen.add((decl, key))
        _, groups = refs.bindings(decl.text, deadline)
        uses = groups.get(decl, ())
        changed |= any(write for _, _, write in uses)
        if table is not None and table not in tables:
            tables[table] = _table(table)
        if key:
            if changed or tables[table][1]:
                unsafe.add(table)
            if decl.parent.type == 'variable_declarator' or (imported and decl == seed):
                exports.append((decl, key, table))
        for ref, owner, write in uses:
            remaining -= 1
            if remaining < 0 or time.monotonic() >= deadline:
                refs.dispatch_limited = True
                break
            if write:
                continue
            value = _outer(ref)
            parent = value.parent
            # Defer alias callbacks until writes through other receiver aliases are known.
            if kind == 'alias' and not changed and parent.type == 'arguments':
                callback_uses.append((ref, table, captured.get(decl)))
                continue
            dynamic = False
            if key:
                if parent.type in ('member_expression', 'subscript_expression') and parent.child_by_field_name('object') == value:
                    sub = parent.child_by_field_name('property') or parent.child_by_field_name('index')
                    selected = _key(sub)
                    if selected is not None and selected != key:
                        continue
                    value = _outer(parent)
                    if _written(value):
                        statement = value.parent.parent
                        changes = writes.setdefault(table, {})
                        first = changes.setdefault(key, statement)
                        if first and first.parent != statement.parent:
                            changes[key] = None
                        elif first and statement.start_byte < first.start_byte:
                            changes[key] = statement
                        continue
                    dynamic = selected is None
                elif (alias := _declarator(value)):
                    if alias.type == 'object_pattern':
                        for name in _unpack(alias, key):
                            captured[name] = key, value.parent.parent
                            pending.append((name, None, table, 'destructured', changed))
                    elif alias.type == 'identifier':
                        pending.append((alias, key, table, 'member', changed))
                    continue
                else:
                    if parent.type not in ('export_statement', 'export_specifier'):
                        unsafe.add(table)
                    continue
            parent = value.parent
            if parent.type == 'call_expression' and parent.child_by_field_name('function') == value:
                args = parent.child_by_field_name('arguments')
                if kind == 'direct' or not args or args.type != 'arguments':
                    continue
                if parent not in found:
                    if len(found) >= 256:
                        refs.dispatch_limited = True
                        break
                    info = {'kind': 'dynamic' if dynamic else kind, 'binding_line': decl.start_point.row+1,
                            'resolution': 'candidate' if changed or dynamic else 'lexical'}
                    if key:
                        info.update(object=ref.text.decode(), keys=[])
                    if dynamic:
                        info['key_expression'] = sub.text.decode()[:160]
                        info['candidates'] = dict(list(tables[table][0].items())[:12])
                        if len(tables[table][0]) > 12:
                            info['candidates_truncated'] = True
                    capture = (key, None) if key else captured.get(decl)
                    found[parent] = (owner, table, info, capture)
                if key:
                    found[parent][2]['keys'].append(key)
            elif not dynamic and (alias := _declarator(value)) and alias.type == 'identifier':
                if key or decl in captured:
                    captured[alias] = (key, value.parent.parent) if key else captured[decl]
                pending.append((alias, None, table, 'alias', changed))
            elif parent.type == 'assignment_expression' and parent.child_by_field_name('right') == value:
                alias, field, obj = _assignment(refs, parent, deadline)
                if alias:
                    pending.append((alias, field, obj, 'member' if field else 'alias', True))
            elif not key:
                if parent.type == 'pair' and parent.child_by_field_name('value') == value:
                    obj, field = parent.parent, _key(parent.child_by_field_name('key'))
                elif value.type == 'shorthand_property_identifier':
                    obj, field = parent, _key(value)
                else:
                    continue
                if field and obj.type == 'object' and (alias := _declarator(obj)) and alias.type == 'identifier':
                    if table is not None:
                        repacked.setdefault(table, set()).add((obj, captured.get(decl)))
                    pending.append((alias, field, obj, 'member', changed))
    # A receiver alias can reveal a write after its method was already followed into
    # another object. Propagate that uncertainty before publishing calls or exports.
    def affected_by_writes(table, capture, *, callback=False):
        changes = writes.get(table, {})
        if not capture:
            return bool(changes)
        field, copy = capture
        if copy and not callback:
            copy = _local_copy(copy, _declarator(table))
        return field in changes and not _copied_before(copy, changes[field])

    for table in writes:
        for obj, copy in repacked.get(table, ()):
            if affected_by_writes(table, copy):
                unsafe.add(obj)
    affected = list(unsafe)
    while affected:
        for obj, _ in repacked.get(affected.pop(), ()):
            if obj not in unsafe:
                unsafe.add(obj)
                affected.append(obj)
    if callback_refs is not None and not refs.dispatch_limited:
        callback_refs.extend(ref for ref, obj, capture in callback_uses
                             if obj not in unsafe and not affected_by_writes(obj, capture, callback=True))
    calls = []
    for call, (owner, obj, info, capture) in found.items():
        if time.monotonic() >= deadline:
            refs.dispatch_limited = True
            break
        if obj in unsafe or refs.dispatch_limited:
            info.update(resolution='candidate', reason='unstable_binding')
        elif info['kind'] == 'dynamic':
            fixed = _fixed_key(refs, call, deadline)
            changes = writes.get(obj, {})
            if fixed is not None:
                if fixed not in info['keys']:
                    continue
                if fixed in changes:
                    info.update(resolution='candidate', reason='unstable_binding')
                else:
                    info.update(resolution='lexical', key_value=fixed)
            elif changes:
                info['unstable_keys'] = list(changes)
        elif affected_by_writes(obj, capture):
            info.update(resolution='candidate', reason='unstable_binding')
        calls.append((call, owner, info))
    return sorted(calls, key=lambda row: row[0].start_byte), [
        (decl, key, obj, obj in unsafe or key in writes.get(obj, {})) for decl, key, obj in exports]

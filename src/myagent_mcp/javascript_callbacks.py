"""Bounded syntax evidence for JS callback registration and await. No runtime dispatch."""
import time

from .javascript_parameters import _items


_WRAPPERS = {'parenthesized_expression', 'as_expression', 'satisfies_expression', 'non_null_expression'}
_PROMISE = {b'then': ('fulfilled', 'rejected'), b'catch': ('rejected',), b'finally': ('settled',)}
_TIMERS = {b'setTimeout': 'delay', b'setInterval': 'interval'}
_ARRAY = {b'map', b'forEach', b'filter', b'find', b'findIndex', b'some', b'every', b'flatMap'}


def _unwrap(node):
    while node and node.type in _WRAPPERS:
        node = node.named_child(0)
    return node


def _outer(node):
    while node.parent and node.parent.type in _WRAPPERS:
        node = node.parent
    return node


def _shadowed(receiver, scan, scopes, deadline, bindings, *, builtin):
    """Reject shadowed globals and obvious custom methods, e.g. const db = {then() {}}."""
    from .javascript_callers import _binding_scope

    if not receiver or receiver.type != 'identifier':
        return False
    name = receiver.text
    if name not in bindings:
        declarations = {}
        for ref, chain in scan[0].get(name, ()):
            if time.monotonic() >= deadline:
                return True
            scope = _binding_scope(ref, chain)
            if scope is not None and scope != 'write':
                declarations[scope] = ref
        bindings[name] = declarations
    declarations = bindings[name]
    decl = next((declarations[s] for s in reversed(scopes) if s in declarations), None)
    if not decl or builtin:
        return decl is not None
    value = decl.parent.child_by_field_name('value')
    return bool(value and value.type == 'object')


def registration(node, scan, deadline, scopes=None, bindings=None):
    """Accept only a handler in an explicit callback slot, never a nested invocation."""
    from .javascript_callers import _SCOPES, _function_scope

    arg = _outer(node)
    args = arg.parent
    if args.type != 'arguments' or args.named_child_count > 64 or args.parent.type != 'call_expression':
        return
    items = _items(args)
    if arg not in items[:2] or items[0].type == 'spread_element':
        return
    index = items.index(arg)
    call = args.parent
    func = call.child_by_field_name('function')
    receiver = None
    if func.type == 'member_expression':
        receiver = func.child_by_field_name('object')
        func = func.child_by_field_name('property')
    if not func or func.type not in ('identifier', 'property_identifier'):
        return
    name = func.text
    if name in _TIMERS and not index:
        if receiver and (receiver.type != 'identifier' or receiver.text not in (b'window', b'globalThis')):
            return
        kind, trigger = 'timer', _TIMERS[name]
    elif receiver and name in _PROMISE and index < len(_PROMISE[name]):
        kind, trigger = 'promise', _PROMISE[name][index]
    elif receiver and name in _ARRAY and not index:
        kind, trigger = 'array', 'per_element'
    else:
        return
    if scopes is None:
        # Inline handlers have no identifier reference in the original scan.
        scopes, parent = [], call.parent
        while parent:
            if parent.type in _SCOPES:
                scopes.append(parent)
            parent = parent.parent
        scopes.reverse()
    if receiver and receiver.type == 'object':
        return
    if _shadowed(receiver or func, scan, scopes, deadline, bindings if bindings is not None else {},
                 builtin=kind == 'timer'):
        return
    info = {'kind': kind, 'method': name.decode(), 'position': index+1, 'trigger': trigger,
            'timing': 'sync' if kind == 'array' else 'async', 'resolution': 'candidate',
            'line': node.start_point.row+1, 'column': node.start_point.column}
    if _outer(call).parent.type == 'await_expression':
        info['registration_awaited'] = True
    if kind == 'timer' and len(items) > 1 and items[1].type != 'spread_element':
        delay = items[1]
        if delay.end_byte - delay.start_byte <= 160:
            info['delay_expression'] = delay.text.decode()
    if receiver and receiver.end_byte - receiver.start_byte <= 160:
        info['receiver'] = receiver.text.decode()
    owner = _function_scope(scopes, call)
    return call, owner if owner.type != 'program' else None, info


def async_steps(steps, sites):
    """The awaited value must be this call itself, not an enclosing call."""
    def is_async(fn):
        return bool(fn and any(c.type == 'async' for c in fn.children))

    rows = []
    for i, (_, caller, call, _, callee) in enumerate(steps):
        awaited = 'callback' not in sites[i] and _outer(call).parent.type == 'await_expression'
        caller_async, callee_async = is_async(caller), is_async(callee)
        if awaited or caller_async or callee_async:
            rows.append({'site_index': i, 'awaited': awaited, 'caller_async': caller_async,
                         'callee_async': callee_async})
    return rows

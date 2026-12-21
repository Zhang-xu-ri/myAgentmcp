"""Bounded nominal receiver syntax for Go method-source navigation, not binding."""
import time

from .go_source import _receiver_type


def _nominal(node):
    while node is not None:
        if node.type == 'type_identifier':
            return node.text.decode('utf8')
        if node.type == 'pointer_type' and len(node.named_children) == 1:
            node = node.named_children[0]
        elif node.type == 'generic_type':
            node = node.child_by_field_name('type')
        else:
            return None


def _selector(node):
    parts = []
    while node is not None and len(parts) < 4:
        if node.type == 'identifier':
            return [node.text.decode('utf8'), *reversed(parts)]
        if node.type != 'selector_expression':
            return None
        field = node.child_by_field_name('field')
        if field is None:
            return None
        parts.append(field.text.decode('utf8'))
        node = node.child_by_field_name('operand')
    return None


def receiver_calls(packet, path, target, *, deadline):
    """Use only the declared receiver and at most two explicitly named fields.

    The shared caller already parsed immutable current packet bytes. A named
    field's type and matching method receiver are spelling witnesses, never
    compiler-resolved identities, build selection or dynamic dispatch proof.
    """
    root = getattr(packet, '_go_call_roots', {}).get(path)
    if root is None or root.has_error or time.monotonic() >= deadline:
        return {}
    selected = [node for node in root.named_children if node.type == 'method_declaration'
        and node.start_point.row + 1 == target['start_line'] and node.end_point.row + 1 == target['end_line']]
    if len(selected) != 1:
        return {}
    method = selected[0]
    receiver = method.child_by_field_name('receiver')
    if receiver is None or len(receiver.named_children) != 1:
        return {}
    parameter = receiver.named_children[0]
    names = parameter.children_by_field_name('name')
    owner = _receiver_type(method)
    if len(names) != 1 or owner is None:
        return {}
    receiver_name = names[0].text.decode('utf8')
    definitions = {}
    for declaration in root.named_children:
        if time.monotonic() >= deadline:
            return {}
        if declaration.type == 'type_declaration':
            for spec in declaration.named_children:
                name = spec.child_by_field_name('name')
                if name is not None:
                    definitions.setdefault(name.text.decode('utf8'), []).append(spec)
    # A receiver may be declared in a sibling file. Its own methods can still
    # be navigation candidates, but fields require a unique current struct.
    def field_type(typ, name):
        specs = definitions.get(typ, [])
        if len(specs) != 1 or specs[0].type != 'type_spec':
            return None
        spec = specs[0]
        body = spec.child_by_field_name('type')
        if body is None or body.type != 'struct_type':
            return None
        parameters = spec.child_by_field_name('type_parameters')
        generics = {n.text.decode('utf8') for p in parameters.named_children
                    for n in p.children_by_field_name('name')} if parameters else set()
        fields = [field for group in body.named_children for field in group.named_children
                  if field.type == 'field_declaration' and any(n.text.decode('utf8') == name
                      for n in field.children_by_field_name('name'))]
        if len(fields) != 1:
            return None
        field = fields[0]
        destination = _nominal(field.child_by_field_name('type'))
        if destination is None or destination in generics:
            return None
        known = definitions.get(destination, [])
        if known and (len(known) != 1 or known[0].type != 'type_spec'
                      or known[0].child_by_field_name('type').type != 'struct_type'):
            return None  # Local aliases/interfaces do not establish concrete method targets.
        return destination, field

    # Rebinding/shadowing the receiver or writing along a selected field chain
    # defeats this lexical navigation. Unrelated field writes do not hide it.
    pending = [node for node in method.named_children if node != receiver]
    calls, writes, local_constructors, visited = [], [], {}, 0
    # Collect simple local constructor assignments before scanning calls. The
    # traversal order of a syntax tree is not execution order, so discovering
    # ``state := newState()`` only when its node is popped can miss a later
    # selector call that appears earlier on the stack.
    constructor_scan = list(pending)
    while constructor_scan and time.monotonic() < deadline:
        node = constructor_scan.pop()
        if node.type == 'short_var_declaration':
            right = node.child_by_field_name('right')
            left = node.child_by_field_name('left')
            values = right.named_children if right is not None and right.type == 'expression_list' else [right]
            names = left.named_children if left is not None and left.type == 'expression_list' else [left]
            for name, value in zip(names, values):
                if (name is not None and name.type == 'identifier' and value is not None
                        and value.type == 'call_expression'):
                    function = value.child_by_field_name('function')
                    if function is not None and function.type == 'identifier':
                        local_constructors[name.text.decode('utf8')] = function.text.decode('utf8')
        constructor_scan.extend(reversed(node.named_children))
    while pending:
        node = pending.pop()
        visited += 1
        if visited > 10000 or time.monotonic() >= deadline:
            return {}
        if node.type in {'parameter_declaration', 'variadic_parameter_declaration', 'var_spec'}:
            if any(n.text.decode('utf8') == receiver_name for n in node.children_by_field_name('name')):
                return {}
        if node.type in {'short_var_declaration', 'range_clause', 'assignment_statement', 'inc_statement', 'dec_statement'}:
            left = node.child_by_field_name('left')
            if left is None:
                left = node.named_children[0] if node.named_children else None
            targets = left.named_children if left is not None and left.type == 'expression_list' else [left]
            for value in targets:
                while value is not None and value.type == 'index_expression':
                    value = value.child_by_field_name('operand')
                parts = _selector(value) if value is not None else None
                if parts and parts[0] == receiver_name:
                    writes.append(parts)
            if node.type == 'short_var_declaration':
                right = node.child_by_field_name('right')
                left = node.child_by_field_name('left')
                values = right.named_children if right is not None and right.type == 'expression_list' else [right]
                names = left.named_children if left is not None and left.type == 'expression_list' else [left]
                for name, value in zip(names, values):
                    if (name is not None and name.type == 'identifier' and value is not None
                            and value.type == 'call_expression'):
                        function = value.child_by_field_name('function')
                        if function is not None and function.type == 'identifier':
                            local_constructors[name.text.decode('utf8')] = function.text.decode('utf8')
        if node.type == 'call_expression':
            function = node.child_by_field_name('function')
            parts = _selector(function) if function is not None else None
            if (parts and 2 <= len(parts) <= 4
                    and (parts[0] == receiver_name or parts[0] in local_constructors)):
                calls.append((parts, node.start_point.row + 1))
        pending.extend(reversed(node.named_children))
    result = {}
    digest = packet.files[path][0]
    for parts, line in calls:
        if len(parts) == 2 and parts[-1] == target.get('name'):
            continue  # The selected declaration already contains this recursion.
        if any(parts[:len(write)] == write for write in writes):
            continue
        typ = owner
        witnesses = [{'file_path':path, 'file_hash':digest, 'line':receiver.start_point.row+1,
                      'end_line':receiver.end_point.row+1}]
        for field_name in parts[1:-1]:
            resolved = field_type(typ, field_name)
            if resolved is None:
                break
            typ, field = resolved
            witnesses.append({'file_path':path, 'file_hash':digest, 'line':field.start_point.row+1,
                              'end_line':field.end_point.row+1})
        else:
            constructor = local_constructors.get(parts[0]) if len(parts) == 2 else None
            key = ((f'__constructor__:{constructor}', parts[-1]) if constructor else (typ, parts[-1]))
            if key not in result and len(result) >= 8:
                continue
            records = result.setdefault(key, [])
            if len(records) < 8:
                records.append({'call_spelling':'.'.join(parts), 'line':line,
                                'receiver_type_hint':None if constructor else typ, 'witnesses':witnesses,
                                **({'constructor_spelling': constructor} if constructor else {})})
    return result

"""Bounded same-file Go type syntax accompanying a function or type read."""
import time


def _references(node, deadline):
    parameters = node.child_by_field_name('type_parameters')
    shadowed = set()
    if parameters:
        for parameter in parameters.named_children:
            shadowed.update(name.text.decode('utf8') for name in parameter.children_by_field_name('name'))
    receiver = node.child_by_field_name('receiver')
    if receiver:
        pending = [receiver]
        while pending:
            current = pending.pop()
            if current.type == 'type_arguments':
                # Generic receiver arguments introduce type parameter names.
                shadowed.update(child.text.decode('utf8') for child in current.named_children)
            else:
                pending.extend(current.named_children)
    fields = ('type', 'type_parameters') if node.type in {'type_spec', 'type_alias'} else (
        'receiver', 'parameters', 'result', 'type_parameters')
    pending = [value for field in fields if (value := node.child_by_field_name(field)) is not None]
    found, count = {}, 0
    while pending:
        count += 1
        if count > 5000 or time.monotonic() >= deadline:
            return None
        current = pending.pop()
        if current.type == 'qualified_type':
            continue  # pkg.Type is not evidence for the same-spelled local Type.
        if current.type == 'type_identifier':
            name = current.text.decode('utf8')
            if name not in shadowed:
                found.setdefault(name, current.start_point.row + 1)
        pending.extend(reversed(current.named_children))
    return sorted(found.items(), key=lambda pair: (pair[1], pair[0]))


def add_go_type_context(packet, path, target, *, deadline, limit):
    result = {'candidates':[], 'status':'unavailable', 'exhaustive':False,
        'interpretation':'Same-file type spellings from signatures and type declarations, up to two '
                         'nested declaration hops. Generic parameters and qualified external names '
                         'are excluded. These are source navigation candidates, not type checking, '
                         'cross-file binding, build-tag selection or runtime behavior.'}
    digest, _ = packet.read(path)
    source = packet.texts[path].encode('utf8')
    if len(source) > 256000 or source.count(b'\n') > 6000:
        return {**result, 'status':'parse_size_budget'}
    if time.monotonic() >= deadline:
        return {**result, 'status':'time_budget'}
    try:
        from tree_sitter import Language, Parser
        import tree_sitter_go
        root = Parser(Language(tree_sitter_go.language())).parse(source).root_node
    except (ImportError, ValueError, RuntimeError, OSError):
        return {**result, 'status':'parser_unavailable'}
    if root.has_error:
        return {**result, 'status':'syntax_error'}
    definitions, targets = {}, []
    for node in root.named_children:
        if time.monotonic() >= deadline:
            return {**result, 'status':'time_budget'}
        nodes = node.named_children if node.type == 'type_declaration' else [node]
        for declaration in nodes:
            name = declaration.child_by_field_name('name')
            if name is None:
                continue
            spelling = name.text.decode('utf8')
            if declaration.type in {'type_spec', 'type_alias'}:
                definitions.setdefault(spelling, []).append(declaration)
            if (spelling == target['name'] and declaration.start_point.row + 1 == target['start_line']
                    and declaration.end_point.row + 1 == target['end_line']):
                targets.append(declaration)
    if len(targets) != 1:
        return {**result, 'status':'target_unresolved'}
    references = _references(targets[0], deadline)
    if references is None:
        return {**result, 'status':'time_or_node_budget'}
    pending = [(name, line, 0) for name, line in references]
    seen = {target['name']} if targets[0].type in {'type_spec', 'type_alias'} else set()
    remaining = min(2400, packet.remaining // 3)
    while pending and len(result['candidates']) < min(limit, 4) and remaining > 80:
        if time.monotonic() >= deadline:
            result['status'] = 'time_budget'
            return result
        name, use_line, depth = pending.pop(0)
        if name in seen:
            continue
        seen.add(name)
        nodes = definitions.get(name, [])
        if len(nodes) != 1:
            continue
        node = nodes[0]
        start, end = node.start_point.row + 1, node.end_point.row + 1
        followup = {'path':path, 'line':start, 'mode':'source', 'max_related':0,
                    'expected_source_sha256':digest}
        before = packet.remaining
        snippet = packet.add(path, start, end, role='referenced_local_type', expected_hash=digest,
            max_chars=min(1200, remaining), metadata={'navigation_only':True, 'identity_unverified':True,
                'body_extent_verified':True, 'usage':{'file_path':path, 'line':use_line, 'type_spelling':name}})
        remaining -= before - packet.remaining
        if not snippet:
            continue
        shown = next(row for row in packet.snippets if row['claim_id'] == snippet)
        complete = shown['line'] <= start and shown['end_line'] >= end
        if not complete:
            shown['next'] = followup
        before = packet.remaining
        usage = packet.add(path, use_line, use_line, role='type_reference', expected_hash=digest,
                           max_chars=min(400, remaining))
        remaining -= before - packet.remaining
        result['candidates'].append({'name':name, 'file_path':path, 'line':start,
            'snippet_id':snippet, 'use_lines':[use_line], 'use_snippet_id':usage,
            'declaration_complete':complete, 'navigation_only':True, 'identity_unverified':True,
            'next':None if complete else followup})
        if depth < 2:
            nested = _references(node, deadline)
            if nested is None:
                return {**result, 'status':'time_or_node_budget'}
            pending.extend((child, line, depth + 1) for child, line in nested)
    return {**result, 'status':'bounded'}

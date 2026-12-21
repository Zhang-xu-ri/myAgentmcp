"""Verify Rust function extents in current source packets."""
import time


def _placeholder_message(raw: bytes) -> bool:
    """Accept only explicit missing-implementation messages.

    Rust projects frequently spell stubs as ``todo!("TODO")`` or
    ``unimplemented!("Complete this")``.  Other messages can be deliberate
    runtime guards and must remain ordinary code.
    """
    import ast
    import re

    if not raw:
        return True
    if not re.fullmatch(rb'"(?:\\.|[^"\\])*"', raw):
        return False
    try:
        message = ast.literal_eval(raw.decode('utf8'))
    except (SyntaxError, UnicodeDecodeError, ValueError):
        return False
    if not isinstance(message, str):
        return False
    normalized = message.strip().casefold()
    return (normalized in {'todo', 'not implemented', 'unimplemented'}
            or normalized.startswith('todo:')
            or normalized.startswith('complete ')
            or normalized.startswith('implement ')
            or normalized.startswith('finish ')
            or 'not yet implemented' in normalized)


def rust_completion(source, path, digest, target, *, deadline):
    """Recognize explicit placeholder syntax, not arbitrary diverging macros."""
    import hashlib
    from io import StringIO
    import re
    result = {'status':'unavailable','facts':[],'exhaustive':False,
        'interpretation':'Rust source syntax only. Macro expansion, binding, type checking and behavior are unverified.'}
    if not target or target.get('kind') not in {'function','method','test'}:
        return {**result,'status':'no_function_target'}
    encoded=source.encode('utf8')
    if len(encoded)>256000 or source.count('\n')>6000:
        return {**result,'status':'parse_size_budget'}
    if hashlib.sha256(encoded).hexdigest()!=digest:
        return {**result,'status':'source_encoding_unverified'}
    if time.monotonic()>=deadline:
        return {**result,'status':'time_budget'}
    try:
        from tree_sitter import Language, Parser
        import tree_sitter_rust
        root=Parser(Language(tree_sitter_rust.language())).parse(encoded).root_node
    except (ImportError,ValueError,RuntimeError,OSError):
        return {**result,'status':'parser_unavailable'}
    if root.has_error:
        return {**result,'status':'syntax_error'}
    pending,matches,shadows,visited=[root],[],[],0
    while pending:
        visited+=1
        if visited>10000 or time.monotonic()>=deadline:
            return {**result,'status':'time_or_node_budget'}
        node=pending.pop()
        name=node.child_by_field_name('name')
        if (node.type=='function_item' and name is not None and name.text.decode('utf8')==target['name']
                and node.start_point.row+1==target['start_line'] and node.end_point.row+1==target['end_line']):
            matches.append(node)
        if node.type in {'macro_definition','use_declaration','extern_crate_declaration','mod_item','attribute_item'}:
            # Conservative local shadow evidence only; no module import resolution.
            shadows.append((node.type, name.text.decode('utf8') if name is not None else '',
                            node.text.decode('utf8'), node.parent.id if node.parent else None))
        pending.extend(node.named_children)
    if len(matches)!=1:
        return {**result,'status':'target_unresolved'}
    body=matches[0].child_by_field_name('body')
    statements=[n for n in body.named_children if n.type not in {'line_comment','block_comment'}] if body else []
    result['status']='sampled'
    if len(statements)!=1:
        return result
    statement=statements[0]
    macro=statement
    if statement.type=='expression_statement' and len(statement.named_children)==1:
        macro=statement.named_children[0]
    if macro.type!='macro_invocation' or statement.start_point.row!=statement.end_point.row:
        return result
    spelling = macro.text
    match = re.fullmatch(
        rb'\s*(?:(std|core)::)?\s*(todo|unimplemented)!\s*\(\s*(.*?)\s*\)\s*',
        spelling, re.DOTALL)
    if match is None:
        return result
    if not _placeholder_message(match[3]):
        return result
    namespace=match[1].decode() if match[1] else None
    identifier=namespace or match[2].decode()
    scopes = set()
    ancestor = matches[0].parent
    while ancestor is not None:
        scopes.add(ancestor.id)
        ancestor = ancestor.parent
    for kind,name,text,scope in shadows:
        if scope not in scopes:
            continue
        if ((kind=='macro_definition' and namespace is None and name==identifier)
                or (kind=='attribute_item' and namespace is None and re.search(r'\bmacro_use\b',text))
                or (kind=='mod_item' and namespace and name==namespace)
                or (kind in {'use_declaration','extern_crate_declaration'}
                    and ('*' in text or re.search(r'\b'+re.escape(identifier)+r'\b',text)))):
            return {**result,'status':'macro_binding_unresolved'}
    lines=StringIO(source,newline='').readlines()
    line=lines[statement.start_point.row].rstrip('\r\n').encode('utf8')
    indent=line[:statement.start_point.column]
    if not indent or indent.strip(b' \t') or line[statement.end_point.column:].strip(b' \t'):
        return result
    result['completion_site']={'path':path,'indent':indent.decode('ascii'),
        'edit_base':{'start_line':statement.start_point.row+1,'end_line':statement.end_point.row+1,
                     'source_sha256':digest},
        'placeholder_syntax':spelling.decode('utf8'),'macro_binding_unverified':True,
        'usage':'Replace this explicit placeholder line with Rust statements or a tail expression at indent, '
                'without outer braces. Preserve signature, comments and neighboring code. Macro binding is not '
                'resolved across modules. check_repair_edits inspects applicability only; compile and run the '
                'original project checks with the client terminal and project toolchain. This source packet '
                'is not compiler or execution evidence; verify_behavior does not run native .rs probes.'}
    return result


def self_method_sites(declarations, source, target, deadline):
    """Locate self calls across same-module impls without claiming dispatch identity."""
    import re
    if time.monotonic() >= deadline or len(source.encode('utf8')) > 256000:
        return {}
    try:
        from tree_sitter import Language, Parser
        import tree_sitter_rust
        root = Parser(Language(tree_sitter_rust.language())).parse(source.encode('utf8')).root_node
    except (ImportError, ValueError, RuntimeError, OSError):
        return {}
    if root.has_error:
        return {}
    by_location = {(row['start_line'], row['name']): row for row in declarations}
    pending, methods, visited = [root], [], 0
    while pending:
        visited += 1
        if visited > 10000 or time.monotonic() >= deadline:
            return {}
        node = pending.pop()
        if node.type == 'function_item' and node.parent and node.parent.parent:
            impl = node.parent.parent
            name = node.child_by_field_name('name')
            receiver = impl.child_by_field_name('type') if impl.type == 'impl_item' else None
            if name is not None and receiver is not None:
                row = by_location.get((node.start_point.row + 1, name.text.decode('utf8')))
                if row is not None and row.get('source_extent') == 'rust-function-item':
                    # Preserve generic arguments: Worker<u8> and Worker<u16>
                    # are not interchangeable. Different generic spelling may
                    # conservatively miss navigation, never invent a binding.
                    key = (impl.parent.id, re.sub(rb'\s+', b'', receiver.text))
                    methods.append((key, node, row))
        pending.extend(node.named_children)
    selected = [(key, node) for key, node, row in methods
                if row['start_line'] == target['start_line'] and row['name'] == target['name']]
    if len(selected) != 1:
        return {}
    receiver_key, function = selected[0]
    candidates = {}
    for key, node, row in methods:
        if key == receiver_key and node.id != function.id:
            candidates.setdefault(row['name'], []).append(row)
    body = function.child_by_field_name('body')
    pending, sites = ([body] if body else []), {}
    while pending:
        visited += 1
        if visited > 10000 or time.monotonic() >= deadline:
            return {}
        node = pending.pop()
        if node.type in {'function_item', 'closure_expression', 'impl_item', 'mod_item'}:
            continue
        if node.type == 'call_expression':
            callee = node.child_by_field_name('function')
            if callee is not None and callee.type == 'field_expression':
                value, field = callee.child_by_field_name('value'), callee.child_by_field_name('field')
                if value is not None and value.type == 'self' and field is not None:
                    rows = candidates.get(field.text.decode('utf8'), [])
                    if len(rows) == 1:
                        row = rows[0]
                        bucket = sites.setdefault(row['qualified_name'], [])
                        if len(bucket) < 3:
                            bucket.append({'file_path': target['file_path'], 'line': callee.start_point.row + 1,
                                'callee_spelling': callee.text.decode('utf8'),
                                'source_owner': target['qualified_name'],
                                'receiver_syntax': receiver_key[1].decode('utf8')})
        pending.extend(node.named_children)
    return sites


def local_constructor_sites(declarations, source, target, deadline):
    """Find bounded lexical routes without merging distinct local bindings.

    Block locals follow declaration order and lexical scope. Assignments,
    mutable escapes and opaque/nested uses are not treated as resolved Rust
    data flow, macro expansion or return types.
    """
    if time.monotonic() >= deadline or len(source.encode('utf8')) > 256000:
        return {}
    try:
        from tree_sitter import Language, Parser
        import tree_sitter_rust
        root = Parser(Language(tree_sitter_rust.language())).parse(source.encode('utf8')).root_node
    except (ImportError, ValueError, RuntimeError, OSError):
        return {}
    if root.has_error:
        return {}
    nodes, pending = [], [root]
    while pending:
        if len(nodes) >= 10000 or time.monotonic() >= deadline:
            return {}
        node = pending.pop()
        nodes.append(node)
        pending.extend(reversed(node.named_children))
    target_nodes = [node for node in nodes if node.type == 'function_item'
        and node.child_by_field_name('name') is not None
        and node.child_by_field_name('name').text.decode('utf8') == target.get('name')
        and node.start_point.row + 1 == target.get('start_line')
        and node.end_point.row + 1 == target.get('end_line')]
    if len(target_nodes) != 1:
        return {}
    function = target_nodes[0]
    body = function.child_by_field_name('body')
    if body is None:
        return {}
    # An impl in an unrelated inline module is not a same-scope candidate.
    # Ancestors remain navigation candidates (e.g. a test module importing its
    # parent); visibility/import binding is deliberately not claimed here.
    visible_scopes = set()
    ancestor = function.parent
    while ancestor is not None:
        if ancestor.type in {'source_file', 'mod_item'}:
            visible_scopes.add(ancestor.id)
        ancestor = ancestor.parent

    def module_scope(node):
        ancestor = node.parent
        while ancestor is not None:
            if ancestor.type in {'source_file', 'mod_item', 'function_item', 'closure_expression'}:
                return ancestor.id
            ancestor = ancestor.parent
        return None

    rows = {}
    by_location = {}
    for row in declarations:
        by_location.setdefault((row.get('start_line'), row.get('name')), []).append(row)
    for node in nodes:
        if time.monotonic() >= deadline:
            return {}
        if node.type == 'impl_item' and module_scope(node) in visible_scopes:
            receiver = node.child_by_field_name('type')
            impl_body = node.child_by_field_name('body')
            if receiver is not None and impl_body is not None:
                owner = receiver.text.decode('utf8')
                for child in impl_body.named_children:
                    if child.type != 'function_item':
                        continue
                    name = child.child_by_field_name('name')
                    candidates = by_location.get((child.start_point.row + 1, name.text.decode('utf8') if name else ''), [])
                    if len(candidates) == 1:
                        rows.setdefault((owner, name.text.decode('utf8')), []).append(candidates[0])
    from bisect import bisect_left
    names = [item for item in nodes if item.type in {'identifier', 'type_identifier', 'shorthand_field_identifier'}]
    offsets = [item.start_byte for item in names]

    def identifiers(node):
        if node is None:
            return set()
        first, last = bisect_left(offsets, node.start_byte), bisect_left(offsets, node.end_byte)
        return {item.text.decode('utf8') for item in names[first:last]}

    # Traverse the actual function only. Nested functions/closures have their
    # own bindings and cannot donate constructors or calls to this owner.
    local_nodes, pending = [], [body]
    blocked = set()
    while pending:
        if time.monotonic() >= deadline:
            return {}
        node = pending.pop()
        if node.type in {'function_item', 'closure_expression', 'mod_item', 'impl_item'}:
            blocked.update(identifiers(node))
            continue
        local_nodes.append(node)
        pending.extend(reversed(node.named_children))

    bindings, blocked_types = {}, set()
    for node in local_nodes:
        if time.monotonic() >= deadline:
            return {}
        if node.type == 'let_declaration' and node.parent.type == 'block':
            pattern, value = node.child_by_field_name('pattern'), node.child_by_field_name('value')
            callee = value.child_by_field_name('function') if value is not None and value.type == 'call_expression' else None
            owner = None
            if pattern is not None and pattern.type == 'identifier' and callee is not None and callee.type == 'scoped_identifier':
                receiver, name = callee.child_by_field_name('path'), callee.child_by_field_name('name')
                annotation = node.child_by_field_name('type')
                if (receiver is not None and receiver.type == 'identifier' and name is not None and name.text == b'new'
                        and (annotation is None or annotation.text == receiver.text)):
                    owner = receiver.text.decode('utf8')
            for variable in identifiers(pattern):
                # Opaque initializers still mask earlier bindings after this
                # declaration. A simple constructor is only a lexical cue.
                bindings.setdefault((node.parent.id, variable), []).append((node, owner))
        if node.type in {'for_expression', 'let_condition', 'match_pattern'}:
            pattern = node.child_by_field_name('pattern')
            if pattern is None and node.type == 'match_pattern':
                pattern = node
            blocked.update(identifiers(pattern))
        if node.type in {'assignment_expression', 'compound_assignment_expr'}:
            blocked.update(identifiers(node.child_by_field_name('left')))
        if node.type == 'reference_expression' and any(c.type == 'mutable_specifier' for c in node.named_children):
            blocked.update(identifiers(node))
        if node.type == 'macro_invocation':
            blocked.update(identifiers(node))
        if node.type in {'struct_item', 'enum_item', 'type_item', 'use_declaration'}:
            blocked_types.update(identifiers(node))
    for node in nodes:
        if function.start_byte <= node.start_byte < body.start_byte and node.type == 'type_parameter':
            blocked_types.update(identifiers(node))

    calls = []
    for node in local_nodes:
        if time.monotonic() >= deadline:
            return {}
        if node.type == 'call_expression':
            callee = node.child_by_field_name('function')
            if callee is not None and callee.type == 'field_expression':
                value, field = callee.child_by_field_name('value'), callee.child_by_field_name('field')
                if value is not None and value.type == 'identifier' and field is not None:
                    calls.append((value.text.decode('utf8'), field.text.decode('utf8'), node))
    result = {}
    for variable, method, call in calls:
        if time.monotonic() >= deadline:
            return {}
        if variable in blocked:
            continue
        binding = None
        ancestor = call.parent
        while ancestor is not None and ancestor.id != function.id:
            choices = bindings.get((ancestor.id, variable), ())
            binding = next((entry for entry in reversed(choices) if entry[0].end_byte <= call.start_byte), None)
            if binding is not None:
                break
            ancestor = ancestor.parent
        if binding is None:
            continue
        initializer, owner = binding
        if owner is None or owner in blocked_types:
            continue
        matches = rows.get((owner, method), [])
        if len(matches) == 1:
            row = matches[0]
            result.setdefault(row['qualified_name'], []).append({
                'file_path': target['file_path'], 'line': call.start_point.row + 1,
                'callee_spelling': f'{variable}.{method}',
                'source_owner': target['qualified_name'],
                'receiver_syntax': owner,
                'initializer_line': initializer.start_point.row + 1,
                'constructor_spelling': f'{owner}::new'})
    return result


def verify_rust_function_spans(declarations, source, deadline, *, source_path=None, source_hash=None):
    """Verify extents; source packets may also discover missed lexical locations.

    Optional discovery never adds persisted symbols or resolves graph identities.
    Nested functions use an explicit source-scope location, not an inferred type.
    """
    if time.monotonic() >= deadline or len(source.encode('utf8')) > 256000 or source.count('\n') > 6000:
        return
    try:
        from tree_sitter import Language, Parser, Query, QueryCursor
        import tree_sitter_rust
        language = Language(tree_sitter_rust.language())
        root = Parser(language).parse(source.encode('utf-8')).root_node
        if root.has_error or time.monotonic() >= deadline:
            return
        pattern = Query(language, '(function_item name: (identifier) @name body: (block)) @function')
        matches = QueryCursor(pattern).matches(root)
    except (ImportError, ValueError, RuntimeError, OSError):
        return
    spans = {}
    for _, capture in matches:
        node, name = capture['function'][0], capture['name'][0]
        key = (node.start_point.row + 1, name.text.decode('utf-8'))
        spans.setdefault(key, []).append(node.end_point.row + 1)
    for row in declarations:
        ends = spans.get((row['start_line'], row['name']))
        if ends and len(ends) == 1 and row['kind'] in ('function', 'method', 'test') and row['provenance'] == 'rust-regex':
            row.update(end_line=ends[0], source_extent='rust-function-item')
    if not source_path or not source_hash or len(matches) > 1000 or time.monotonic() >= deadline:
        return
    from pathlib import PurePosixPath
    module = PurePosixPath(source_path).with_suffix('').as_posix().replace('/', '.')
    existing = {(row['start_line'], row['name']) for row in declarations}
    discovered = []
    for _, capture in matches:
        node, name = capture['function'][0], capture['name'][0].text.decode('utf8')
        start = node.start_point.row + 1
        if (start, name) in existing:
            continue
        parent = node.parent
        owner = module if parent.type == 'source_file' else module + '.__source_scope_L' + str(parent.start_point.row + 1)
        discovered.append({'name': name, 'qualified_name': owner + '.' + name, 'kind': 'function',
            'file_path': source_path, 'file_hash': source_hash, 'start_line': start,
            'end_line': node.end_point.row + 1, 'provenance': 'rust-tree-sitter-source',
            'source_extent': 'rust-function-item', 'navigation_only': True, 'identity_unverified': True,
            'interpretation': 'Current function syntax and lexical source location only; '
                              '__source_scope_L identifies a source scope line, not a resolved type or graph identity.'})
    if time.monotonic() < deadline:
        declarations.extend(discovered)

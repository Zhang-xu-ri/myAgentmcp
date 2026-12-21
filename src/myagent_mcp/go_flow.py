"""Bounded Go syntax witnesses and source-bound explicit completion sites."""
import hashlib
import json
import time


def _completion_site(declaration, encoded, path, digest):
    body = declaration.child_by_field_name('body')
    if body is None or hashlib.sha256(encoded).hexdigest() != digest:
        return None
    # Only an explicit isolated marker is replaceable. Empty functions,
    # nested panics and real error bodies may be intentional implementations.
    statements = [child for child in body.named_children if child.type != 'comment']
    if len(statements) != 1 or statements[0].type != 'statement_list':
        return None
    statements = [child for child in statements[0].named_children if child.type != 'comment']
    if len(statements) != 1 or statements[0].type != 'expression_statement':
        return None
    stub = statements[0]
    if stub.start_point.row != stub.end_point.row:
        return None
    name = declaration.child_by_field_name('name').text
    if stub.text not in (b'panic("TODO")', b'panic("implement ' + name + b'")'):
        return None
    # Line edits must not replace a signature, closing brace or inline comment.
    # Tree-sitter columns count bytes; keep UTF-8 and CRLF coordinates exact.
    if b'\r' in encoded.replace(b'\r\n', b''):
        return None
    line = encoded.split(b'\n')[stub.start_point.row].removesuffix(b'\r')
    indent = line[:stub.start_point.column]
    if not indent or indent.strip(b' \t') or line[stub.end_point.column:].strip(b' \t'):
        return None
    return {'path': path, 'indent': indent.decode('ascii'),
        'edit_base': {'start_line': stub.start_point.row+1, 'end_line': stub.end_point.row+1,
                      'source_sha256': digest},
        'usage': 'For a requested implementation add after with replacement statements at indent, '
                 'without outer braces or a trailing newline. Preserve the signature, comments and '
                 'neighbors. Submit the edit to preview_repair with the configured Go checks or '
                 'verify_build with the project Go compiler. Coordinates are syntax evidence, '
                 'not proof of types, behavior or complete test coverage.'}


def go_flow(source, path, digest, target, *, deadline, max_chars):
    result = {'status':'unavailable', 'facts':[], 'exhaustive':False}
    if not target:
        return {**result, 'status':'no_function_target'}
    encoded = source.encode('utf8')
    if len(encoded) > 256000 or source.count('\n') > 6000:
        return {**result, 'status':'parse_size_budget'}
    if time.monotonic() >= deadline:
        return {**result, 'status':'time_budget'}
    try:
        from tree_sitter import Language, Parser
        import tree_sitter_go
        root = Parser(Language(tree_sitter_go.language())).parse(encoded).root_node
    except (ImportError, ValueError, RuntimeError, OSError):
        return {**result, 'status':'parser_unavailable'}
    if root.has_error:
        return {**result, 'status':'syntax_error'}
    matches = [node for node in root.named_children
        if node.type in {'function_declaration','method_declaration'}
        and node.start_point.row+1 == target['start_line']
        and node.end_point.row+1 == target['end_line']]
    if len(matches) != 1:
        return {**result, 'status':'target_unresolved'}
    if site := _completion_site(matches[0], encoded, path, digest):
        result['completion_site'] = site
    witnesses, pending, visited = [], [(matches[0],())], 0
    truncated = False
    while pending:
        visited += 1
        if visited > 10000 or time.monotonic() >= deadline:
            truncated = True
            break
        node, loops = pending.pop()
        if node.type == 'func_literal':
            continue  # A closure's writes need not occur during its declaration.
        if node.type == 'for_statement':
            clause = next((child for child in node.named_children if child.type=='range_clause'),None)
            if clause is not None:
                loops = (*loops, {'line':clause.start_point.row+1,
                    'end_line':clause.end_point.row+1, 'source':clause.text.decode('utf8')[:240]})
        if loops and node.type == 'assignment_statement':
            left = node.child_by_field_name('left')
            indexed = [child for child in (left.named_children if left is not None else [])
                       if child.type=='index_expression']
            if indexed:
                witness = {'file_path':path,'file_hash':digest,'line':node.start_point.row+1,
                    'end_line':node.end_point.row+1,'write':node.text.decode('utf8')[:320],
                    'write_truncated':len(node.text.decode('utf8'))>320,
                    'enclosing_ranges':list(loops[-4:]),'ranges_truncated':len(loops)>4}
                if len(witnesses)>=6 or len(json.dumps(witnesses+[witness],ensure_ascii=False))>min(2600,max_chars):
                    truncated = True
                    break
                witnesses.append(witness)
        pending.extend((child,loops) for child in reversed(node.named_children))
    result['status']='bounded'
    if witnesses:
        result['collection_flow'] = {'witnesses':witnesses,'truncated':truncated,
            'exhaustive':False,'executed':False,'kind':'go_range_indexed_writes',
            'interpretation':'These indexed writes are lexically inside the listed range loops. '
                'When an enclosing range has zero iterations, that write is not executed. '
                'Before claiming key preservation for empty inner collections, inspect initialization '
                'and writes outside the inner loop. This does not prove map types, aliasing, absence '
                'of other writes, actual inputs or runtime outcomes.'}
    return result

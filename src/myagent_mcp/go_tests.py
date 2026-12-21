"""Current Go test function windows, without running or type-checking tests."""
import time


def go_test_window(path, source, names, *, preferred_names=(), deadline=float('inf')):
    """Return (parser_used, window); identifier spellings are navigation only."""
    if not path.endswith('_test.go'):
        return False, None
    data = source.encode('utf8')
    if len(data) > 256_000 or source.count('\n') > 6000 or time.monotonic() >= deadline:
        return False, None
    try:
        from tree_sitter import Language, Parser
        import tree_sitter_go
        root = Parser(Language(tree_sitter_go.language())).parse(data).root_node
    except (ImportError, ValueError, RuntimeError, OSError):
        return False, None
    if root.has_error:
        return True, None
    testing_names, dot_testing = set(), False
    for declaration in root.named_children:
        if declaration.type != 'import_declaration':
            continue
        pending = [declaration]
        while pending:
            node = pending.pop()
            if node.type == 'import_spec':
                imported = node.child_by_field_name('path')
                alias = node.child_by_field_name('name')
                if imported is not None and imported.text in (b'"testing"', b'`testing`'):
                    name = alias.text.decode('utf8') if alias else 'testing'
                    if name == '.':
                        dot_testing = True
                    elif name != '_':
                        testing_names.add(name)
            pending.extend(node.named_children)
    windows, node_count = [], 0
    names = set(names)
    for function in root.named_children:
        if time.monotonic() >= deadline:
            return True, None
        if function.type != 'function_declaration' or function.child_by_field_name('type_parameters'):
            continue
        name = function.child_by_field_name('name')
        body = function.child_by_field_name('body')
        if name is None or body is None or function.child_by_field_name('result'):
            continue
        spelling = name.text.decode('utf8')
        if not spelling.startswith('Test') or len(spelling) > 4 and spelling[4].islower():
            continue
        parameters = function.child_by_field_name('parameters')
        params = [p for p in parameters.named_children if p.type != 'comment'] if parameters else []
        if len(params) != 1 or params[0].type != 'parameter_declaration':
            continue
        if len(params[0].children_by_field_name('name')) > 1:
            continue
        parameter_type = params[0].child_by_field_name('type')
        if parameter_type is None or parameter_type.type != 'pointer_type' or len(parameter_type.named_children) != 1:
            continue
        pointed = parameter_type.named_children[0]
        if pointed.type == 'qualified_type':
            package = pointed.child_by_field_name('package')
            typename = pointed.child_by_field_name('name')
            if package is None or typename is None or package.text.decode('utf8') not in testing_names or typename.text != b'T':
                continue
        elif not (dot_testing and pointed.type == 'type_identifier' and pointed.text == b'T'):
            continue
        # Comments, strings and helper declarations cannot become observed
        # symbol uses. Subtests/closures stay in the containing test window;
        # they are not independently invented go test selectors.
        uses, pending = [], [body]
        while pending:
            node = pending.pop()
            node_count += 1
            if node_count > 20000 or time.monotonic() >= deadline:
                return True, None
            if node.type in {'identifier', 'type_identifier', 'field_identifier'}:
                text = node.text.decode('utf8')
                if text in names:
                    uses.append((node.start_point.row + 1, text))
            pending.extend(node.named_children)
        if not uses:
            continue
        first, last = function.start_point.row + 1, function.end_point.row + 1
        windows.append({'match_line': min(line for line, _ in uses), 'start': first, 'end': last,
                        'test_name': spelling, 'test_selector': None, 'go_test_name': spelling,
                        'matched_query_names': sorted({text for _, text in uses}),
                        'declaration_truncated': False, 'assertions': [],
                        'scope': 'Parsed Go test body with identifier-spelling matches. No receiver binding, '
                                 'build selection, assertion evaluation or execution is proven.'})
        if len(windows) > 256:
            return True, None
    if not windows:
        return True, None
    # Requested-method uses precede receiver-only navigation; source order is
    # retained within each tier. Keep separate normal/error test functions.
    preferred = set(preferred_names)
    windows.sort(key=lambda row: (bool(preferred) and not preferred.intersection(row['matched_query_names']),
                                  row['start']))
    first, *rest = windows[:3]
    if rest:
        first['additional_windows'] = rest
    if len(windows) > 3:
        remaining = windows[3]
        first['next_test'] = {'line': remaining['start'], 'end_line': remaining['end'],
                              'test_name': remaining['test_name']}
    return True, first

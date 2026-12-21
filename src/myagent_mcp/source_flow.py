"""Small, source-bound syntax outlines, never inferred runtime control flow."""
from __future__ import annotations

import ast
import hashlib
import json
import time
from pathlib import PurePosixPath


def python_placeholder(code, target):
    if code in {'pass', '...', 'raise NotImplementedError', 'raise NotImplementedError()'}:
        return True
    if not code.startswith('raise NotImplementedError('):
        return False
    qualified = target.get('qualified_name') or target['name']
    names = {target['name'], '.'.join(qualified.split('.')[-2:])} if target.get('kind') == 'method' else {target['name']}
    return any(code == f'raise NotImplementedError({quote}{verb} {name}{quote})'
               for name in names for verb in ('Complete', 'Implement') for quote in ('"', "'"))


def _completion_site(function, lines, source, path, digest, target):
    statements = function.body[1:] if ast.get_docstring(function, clean=False) is not None else function.body
    if len(statements) != 1:
        return None
    stub = statements[0]
    if stub.lineno == function.lineno or stub.lineno != stub.end_lineno:
        return None
    line = lines[stub.lineno - 1]
    indent, code = line[:stub.col_offset], line[stub.col_offset:]
    if (not indent or indent.strip(b' \t') or lines[stub.lineno - 2].endswith(b'\\')
            or not python_placeholder(code.rstrip(b' \t').decode('utf8'), target)):
        return None
    # SourcePacket can also display legacy encodings, but line edits require UTF-8.
    raw = source.encode('utf-8')
    if digest not in (hashlib.sha256(raw).hexdigest(), hashlib.sha256(b'\xef\xbb\xbf' + raw).hexdigest()):
        return None
    return {'path': path, 'indent': indent.decode('ascii'),
            'edit_base': {'start_line': stub.lineno, 'end_line': stub.end_lineno, 'source_sha256': digest},
            'usage': 'For a requested implementation add after to edit_base with the indented replacement statements '
                     '(no trailing newline). For authorized verification submit {path,edits:[edit]} directly as '
                     'proposed_edit to verify_tests or verify_behavior; they validate and execute the candidate. '
                     'Use check_repair_edits when only applicability inspection is needed.'}


def _peer_guard(owner, function, deadline):
    """Find one sibling checking a shared input at entry, without inferring a contract."""
    def inputs(fn):
        return {a.arg: ast.dump(a.annotation) if a.annotation else None
                for a in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)
                if a.arg not in {'self', 'cls'}}

    names = inputs(function)
    if not names:
        return None
    peers = [fn for fn in owner.body if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
             and fn.name != function.name]
    for peer in sorted(peers, key=lambda fn: abs(fn.lineno - function.lineno))[:32]:
        if time.monotonic() >= deadline:
            break
        shared = {name for name, annotation in inputs(peer).items()
                  if name in names and annotation == names[name]}
        if not shared or peer.decorator_list:
            continue
        first = int(ast.get_docstring(peer, clean=False) is not None)
        for node in peer.body[first:first + 3]:
            if not (isinstance(node, ast.Assert) or isinstance(node, ast.If) and
                    len(node.body) == 1 and isinstance(node.body[0], ast.Raise) and not node.orelse):
                break
            # A caller reacting to the placeholder's return is not an independent guard.
            if any(isinstance(part, ast.Attribute) and part.attr == function.name
                   for part in ast.walk(node.test)):
                break
            if any(isinstance(part, ast.Name) and part.id in shared for part in ast.walk(node.test)):
                return {'line':peer.lineno, 'end_line':node.end_lineno}
    return None


def source_flow(source: str, path: str, digest: str, target: dict | None, *,
                focus: int, deadline: float, max_chars: int = 4000, tree_sitter=None,
                include_peers=False) -> dict:
    if PurePosixPath(path).suffix.lower() == '.go':
        from .go_flow import go_flow
        return go_flow(source,path,digest,target,deadline=deadline,max_chars=max_chars)
    if PurePosixPath(path).suffix.lower() == '.rs':
        from .rust_source import rust_completion
        return rust_completion(source,path,digest,target,deadline=deadline)
    if PurePosixPath(path).suffix.lower() in {'.js', '.jsx', '.mjs', '.cjs', '.ts', '.tsx', '.mts', '.cts'}:
        from .javascript_flow import javascript_flow
        return javascript_flow(source, path, digest, target, runtime=tree_sitter,
                               focus=focus, deadline=deadline, max_chars=max_chars)
    result = {'status': 'unavailable', 'facts': [], 'exhaustive': False,
              'interpretation': 'Syntax only. Enclosing blocks are lexical, not proven execution paths. '
              'Handler types apply to try_body only. Call positions are source order, not runtime order; '
              'short-circuiting, nested calls, callbacks and exceptions can change execution. '
              'Nested function/class bodies are excluded. Omitted facts do not imply absence.'}
    if PurePosixPath(path).suffix != '.py':
        return {**result, 'status': 'unsupported_language'}
    if not target or target.get('kind') not in {'function', 'method', 'test'}:
        return {**result, 'status': 'no_function_target'}
    if len(source.encode('utf-8')) > 256_000 or source.count('\n') > 6000:
        return {**result, 'status': 'parse_size_budget'}
    if time.monotonic() >= deadline:
        return {**result, 'status': 'time_budget'}
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return {**result, 'status': 'syntax_error'}
    functions = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and node.lineno == target['start_line'] and node.end_lineno == target['end_line']
                 and node.name == target['name']]
    if len(functions) != 1:
        return {**result, 'status': 'target_unresolved'}
    function = functions[0]
    facts, visited, stopped = [], 0, False
    loop_tests, loop_writes = {}, {}
    collection_selections, collection_slices, collection_returns, other_assignments = {}, {}, {}, {}
    lines = [line.encode('utf-8') for line in source.replace('\r\n', '\n').replace('\r', '\n').split('\n')]
    site = _completion_site(function, lines, source, path, digest, target)
    if site:
        # An iterable signature admits single-pass inputs. Report syntax only,
        # without treating the annotation as a runtime type or a stop rule.
        for arg in (*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs):
            annotation = arg.annotation
            if isinstance(annotation, ast.Subscript):
                annotation = annotation.value
            spelling = getattr(annotation, 'id', None) or getattr(annotation, 'attr', None)
            if spelling in ('Iterable','Iterator','Generator','AsyncIterable','AsyncIterator','AsyncGenerator'):
                site.setdefault('stream_inputs', []).append({'parameter':arg.arg,'annotation':spelling,
                                                            'line':annotation.lineno})
                if len(site['stream_inputs']) == 4:
                    break
        if 'stream_inputs' in site:
            site['stream_review'] = ('Annotation spelling only. Check caller limits and test assertions for '
                'single-pass inputs. For independent stop conditions, check each boundary separately, '
                'including disabled limits. Verify pulls and exceptions as well as returned values.')
        if function in tree.body:
            site['verification_target'] = {'path':path, 'symbol':function.name}
            if time.monotonic() < deadline:
                from .pytest_discovery import function_routes
                routes = function_routes(tree, function.name, navigation=True)
                if routes:
                    site['same_file_call_sites'] = [
                        {'caller':caller, 'line':start, 'end_line':end, 'context_end_line':last, 'identity_unverified':True}
                        for caller, sites in routes.items() for start, end, last in sites]
        else:
            owner = next((n for n in tree.body if isinstance(n, ast.ClassDef) and function in n.body), None)
            if owner:
                site['verification_target'] = {'path':path, 'symbol':owner.name + '.' + function.name}
        result['completion_site'] = site

    def span(body):
        return {'line': body[0].lineno, 'end_line': body[-1].end_lineno} if body else None

    def expression(node):
        text = None
        if node is not None:
            first, last = node.lineno - 1, node.end_lineno - 1
            if first == last:
                data = lines[first][node.col_offset:node.end_col_offset]
            else:
                data = b'\n'.join([lines[first][node.col_offset:], *lines[first + 1:last], lines[last][:node.end_col_offset]])
            text = data.decode('utf-8')
        return {'source': text[:160] if text is not None else None,
                'truncated': bool(text and len(text) > 160)}

    def add(node, kind, enclosing, **values):
        facts.append({'kind': kind, 'file_path': path, 'line': node.lineno,
                      'column': node.col_offset, 'within': list(enclosing[-6:]),
                      'within_truncated': len(enclosing) > 6, **values})

    # Only an immediate class-body declaration is a method. A function nested
    # inside a method does not inherit that method's lexical class namespace.
    owners = [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef) and function in node.body]
    owner = owners[0] if len(owners) == 1 else None
    owner_rows = []
    if owner is not None:
        if site and include_peers and (guard := _peer_guard(owner, function, deadline)):
            result['peer_guard'] = guard
        owner_rows.append({'kind': 'class_declaration', 'file_path': path, 'line': owner.lineno,
                           'name': owner.name, 'bases': [expression(base) for base in owner.bases[:8]],
                           'bases_truncated': len(owner.bases) > 8,
                           'keywords': [{'name': keyword.arg, 'value': expression(keyword.value)}
                                        for keyword in owner.keywords[:8]],
                           'keywords_truncated': len(owner.keywords) > 8})
        for statement in owner.body:
            if time.monotonic() >= deadline:
                stopped = True
                break
            if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
                continue
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            # Attribute/subscript mutation is not a class namespace binding.
            names = [node.id for node in targets if isinstance(node, ast.Name)]
            if not names:
                continue
            owner_rows.append({'kind': 'class_assignment' if statement.value is not None else 'class_annotation',
                               'file_path': path, 'line': statement.lineno, 'end_line': statement.end_lineno,
                               'names': names[:8], 'names_truncated': len(names) > 8,
                               'value': expression(statement.value),
                               'annotation': expression(statement.annotation) if isinstance(statement, ast.AnnAssign) else None})

    def block(node, arm, body, enclosing):
        for child in body:
            visit(child, (*enclosing, {'kind': type(node).__name__, 'line': node.lineno, 'arm': arm}))

    def visit(node, enclosing=()):
        nonlocal visited, stopped
        visited += 1
        if visited > 10000 or time.monotonic() >= deadline:
            stopped = True
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        if isinstance(node, ast.If):
            add(node, 'branch', enclosing, condition=expression(node.test),
                body=span(node.body), alternative=span(node.orelse))
            visit(node.test, enclosing)
            block(node, 'body', node.body, enclosing)
            block(node, 'alternative', node.orelse, enclosing)
            return
        if isinstance(node, (ast.Try, ast.TryStar)):
            block(node, 'try_body', node.body, enclosing)
            for handler in node.handlers:
                add(handler, 'except_star' if isinstance(node, ast.TryStar) else 'except', enclosing,
                    caught=expression(handler.type), bare=handler.type is None,
                    try_body=span(node.body), handler_body=span(handler.body))
                block(handler, 'handler_body', handler.body, enclosing)
            block(node, 'else', node.orelse, enclosing)
            block(node, 'finally', node.finalbody, enclosing)
            return
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Match)):
            if isinstance(node, ast.While):
                condition = expression(node.test)
                if not condition['truncated']:
                    for outer in enclosing[-6:]:
                        if outer['kind'] in ('For', 'AsyncFor', 'While') and outer['arm'] == 'body':
                            for name in ast.walk(node.test):
                                if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Load):
                                    loop_tests.setdefault((outer['line'], name.id), (node.lineno, condition['source']))
            # Keep lexical scope even for constructs that this compact view
            # does not interpret. For/with expressions are not loop bodies.
            for field, value in ast.iter_fields(node):
                if field in {'body', 'orelse'}:
                    block(node, field, value, enclosing)
                elif isinstance(value, ast.AST):
                    visit(value, enclosing)
                elif isinstance(value, list):
                    for child in value:
                        if isinstance(child, ast.AST):
                            visit(child, (*enclosing, {'kind': type(node).__name__, 'line': node.lineno, 'arm': field}))
            return
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store) and isinstance(node.value, ast.Name):
            for outer in enclosing[-6:]:
                if outer['kind'] in ('For', 'AsyncFor', 'While') and outer['arm'] == 'body':
                    written = expression(node)
                    if not written['truncated']:
                        loop_writes.setdefault((outer['line'], node.value.id), (node.lineno, written['source']))
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if len(targets) == 1 and isinstance(targets[0], ast.Name):
                name, value = targets[0].id, node.value
                selected = value
                if isinstance(value, ast.Call) and len(value.args) == 1:
                    selected = value.args[0]
                if (isinstance(selected, (ast.ListComp, ast.SetComp, ast.GeneratorExp))
                        and len(selected.generators) == 1 and selected.generators[0].ifs):
                    generator = selected.generators[0]
                    filters = [expression(condition) for condition in generator.ifs]
                    if len(filters) <= 3 and not any(item['truncated'] for item in filters):
                        collection_selections.setdefault(name, []).append({
                            'line': node.lineno, 'end_line': node.end_lineno,
                            'element': expression(selected.elt), 'iterable': expression(generator.iter),
                            'filters': filters, 'within': list(enclosing[-6:]),
                            'within_truncated': len(enclosing) > 6})
                    else:
                        other_assignments.setdefault(name, []).append(node.lineno)
                elif (isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name)
                      and value.value.id == name and isinstance(value.slice, ast.Slice)):
                    collection_slices.setdefault(name, []).append({
                        'line': node.lineno, 'end_line': node.end_lineno, 'value': expression(value),
                        'within': list(enclosing[-6:]), 'within_truncated': len(enclosing) > 6})
                else:
                    other_assignments.setdefault(name, []).append(node.lineno)
        if isinstance(node, ast.Return):
            add(node, 'return', enclosing, value=expression(node.value))
            if isinstance(node.value, ast.Name):
                collection_returns.setdefault(node.value.id, []).append(node.lineno)
        elif isinstance(node, ast.Raise):
            add(node, 'raise', enclosing, value=expression(node.exc))
        elif isinstance(node, ast.Call):
            add(node, 'call_site', enclosing, callee=expression(node.func))
        for child in ast.iter_child_nodes(node):
            visit(child, enclosing)

    try:
        for statement in function.body:
            visit(statement)
    except RecursionError:
        stopped = True
    # Surface exception boundaries and early exits before ordinary calls;
    # the source position remains explicit and no execution order is invented.
    priority = {'except': 0, 'except_star': 0, 'return': 1, 'raise': 1, 'branch': 2, 'call_site': 3}
    chosen, size = [], 0
    collection_flow = {'witnesses': [], 'exhaustive': False, 'executed': False,
        'scope': 'Same lexical name is assigned a filtered comprehension, sliced, then returned in source order. '
                 'Calls, branches, aliasing and rebinding at runtime are unresolved; this is not proven data flow.',
        'usage': 'Before broadening a filter to fix a later removal, trace what the current filter retains and '
                 'what each slice removes in the reported case and unchanged callers. A successful reproduction '
                 'alone does not establish compatibility.'}
    for name, selections in collection_selections.items():
        if stopped:
            break
        if len(selections) != 1 or len(name) > 100:
            continue
        selection = selections[0]
        returns = [line for line in collection_returns.get(name, []) if line > selection['end_line']]
        if not returns:
            continue
        last = min(returns)
        slices = [row for row in collection_slices.get(name, []) if selection['end_line'] < row['line'] < last]
        if (not slices or any(selection['line'] < line < last for line in other_assignments.get(name, []))
                or any(row['value']['truncated'] for row in slices[:3])):
            continue
        witness = {'file_path':path, 'file_hash':digest, 'name':name,
                   'line':selection['line'], 'end_line':last, 'selection':selection,
                   'slices':slices[:3], 'slices_omitted':max(0, len(slices)-3), 'return_line':last}
        proposal = {**collection_flow, 'witnesses': [*collection_flow['witnesses'], witness]}
        cost = len(json.dumps(proposal, ensure_ascii=False, separators=(',', ':'))) + 1
        if cost <= min(2000, max_chars // 2) and len(collection_flow['witnesses']) < 2:
            collection_flow, size = proposal, cost
    owner_facts = []
    owner_budget = min(2000, max_chars // 2)
    for row in owner_rows:
        row = {**row, 'claim_id': f'O{len(owner_facts) + 1}', 'provenance': 'current-python-class-syntax'}
        cost = len(json.dumps(row, ensure_ascii=False, separators=(',', ':'))) + 1
        if len(owner_facts) >= 8 or size + cost > owner_budget:
            continue
        owner_facts.append(row)
        size += cost
    for row in sorted(facts, key=lambda item: (priority[item['kind']], abs(item['line'] - focus), item['column'])):
        row = {**row, 'claim_id': f'F{len(chosen) + 1}', 'provenance': 'current-python-syntax'}
        cost = len(json.dumps(row, ensure_ascii=False, separators=(',', ':'))) + 1
        if len(chosen) >= 24 or size + cost > max_chars:
            continue
        chosen.append(row)
        size += cost
    chosen.sort(key=lambda row: (row['line'], row['column']))
    owner_context = {
        'status': ('bounded' if len(owner_facts) < len(owner_rows) else 'analyzed') if owner else 'no_direct_class_owner',
        'facts': owner_facts, 'facts_observed': len(owner_rows), 'facts_omitted': len(owner_rows) - len(owner_facts),
        'exhaustive': False,
        'interpretation': 'Immediate lexical class header and direct binding syntax only. '
        'Values are expressions, not evaluated defaults or instance fields. Inheritance, conditional '
        'class statements, descriptors, metaclasses and later writes remain unverified.',
    }
    loop_state = []
    for key, (test_line, condition) in loop_tests.items():
        if key in loop_writes:
            write_line, written = loop_writes[key]
            loop_state.append({'file_path':path, 'file_hash':digest, 'loop_line':key[0], 'name':key[1],
                               'test_line':test_line, 'while_condition':condition,
                               'write_line':write_line, 'subscript_write':written})
            if len(loop_state) == 2:
                break
    return {**result, 'status': 'bounded' if stopped or len(chosen) < len(facts) or owner_context['status'] == 'bounded' else 'analyzed',
            **({'collection_flow':collection_flow} if collection_flow['witnesses'] else {}),
            **({'loop_state_witnesses':loop_state} if loop_state else {}),
            'file_hash': digest, 'function': target['qualified_name'], 'facts': chosen,
            'owner_context': owner_context,
            'facts_observed': len(facts), 'facts_omitted': len(facts) - len(chosen),
            'scan_stopped': stopped, 'fact_chars': size, 'fact_char_budget': max_chars}

"""Current diagnostic text as a conservative bridge to indirect test assertions."""
from __future__ import annotations

import ast
from pathlib import PurePosixPath
import re
import time

from .javascript_flow import CALLABLES


def source_diagnostics(source, path, digest, target, *, runtime, deadline):
    if not target or time.monotonic() >= deadline or len(source.encode('utf-8')) > 256_000:
        return []
    rows = []

    def add(value, line, end_line):
        value = value.strip()
        # Avoid generic status words, identifiers, and arbitrarily cut prefixes.
        if (16 <= len(value) <= 160 and len(re.findall(r'\w+', value)) >= 2
                and '\n' not in value and '\r' not in value
                and not any(row['text'] == value for row in rows) and len(rows) < 4):
            rows.append({'text': value, 'file_path': path, 'line': line, 'end_line': end_line,
                         'file_hash': digest, 'provenance': 'current-diagnostic-string-syntax'})

    suffix = PurePosixPath(path).suffix.lower()
    if suffix == '.py':
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError, RecursionError):
            return []
        functions = []
        for count, node in enumerate(ast.walk(tree)):
            if count >= 20000 or time.monotonic() >= deadline:
                return []
            if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.name == target['name'] and node.lineno == target['start_line']
                    and node.end_lineno == target['end_line']):
                functions.append(node)
        if len(functions) != 1:
            return []
        pending = list(reversed(functions[0].body))
        while pending:
            node = pending.pop()
            count += 1
            if count >= 20000 or time.monotonic() >= deadline:
                break
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                continue
            pending.extend(reversed(list(ast.iter_child_nodes(node))))
            if not isinstance(node, ast.Call) or not node.args:
                continue
            name = node.func.id if isinstance(node.func, ast.Name) else ''
            if not name.endswith(('Error', 'Exception')):
                continue
            message = node.args[0]
            parts = message.values if isinstance(message, ast.JoinedStr) else [message]
            for part in parts:
                if isinstance(part, ast.Constant) and isinstance(part.value, str):
                    add(part.value, message.lineno, message.end_lineno)
        return rows
    if suffix not in {'.js', '.jsx', '.mjs', '.cjs', '.ts', '.tsx', '.mts', '.cts'} or runtime is None:
        return []
    language = 'typescript' if suffix in {'.ts', '.tsx', '.mts', '.cts'} else 'javascript'
    if not runtime.can_parse(language):
        return []
    encoded = source.encode('utf-8')
    try:
        tree = runtime._package.get_parser('tsx' if suffix == '.tsx' else language).parse(encoded)
    except Exception:
        return []
    if tree.root_node.has_error:
        return []

    def text(node):
        return encoded[node.start_byte:node.end_byte].decode('utf-8') if node is not None else ''

    matches, pending, count = [], [tree.root_node], 0
    while pending:
        node = pending.pop()
        count += 1
        if count > 20000 or time.monotonic() >= deadline:
            return []
        function = node.child_by_field_name('value') if node.type == 'variable_declarator' else node
        if (function is not None and function.type in CALLABLES
                and text(node.child_by_field_name('name')) == target['name']
                and node.start_point.row + 1 == target['start_line']
                and node.end_point.row + 1 == target['end_line']
                and not (node.type in CALLABLES and node.parent is not None and node.parent.type == 'variable_declarator')):
            matches.append(function)
        pending.extend(node.named_children)
    if len(matches) != 1:
        return []
    pending = [matches[0]]
    while pending:
        node = pending.pop()
        count += 1
        if count > 20000 or time.monotonic() >= deadline:
            break
        if node is not matches[0] and node.type in CALLABLES | {'class_declaration', 'class'}:
            continue
        if node.type == 'new_expression':
            constructor = text(node.child_by_field_name('constructor'))
            arguments = node.child_by_field_name('arguments')
            args = [n for n in arguments.named_children if n.type != 'comment'] if arguments else []
            if re.fullmatch(r'[A-Za-z_$][\w$]*', constructor) and constructor.endswith('Error') and args:
                message = args[0]
                if message.type in {'string', 'template_string'}:
                    for part in message.named_children:
                        if part.type == 'string_fragment':
                            add(text(part), part.start_point.row + 1, part.end_point.row + 1)
        pending.extend(reversed(node.named_children))
    return rows


def diagnostic_assertion_windows(path, source, diagnostics, *, runtime, deadline):
    """Match text only inside parsed assertions, never comments or test titles."""
    from .test_evidence import _match_window
    from .javascript_tests import javascript_test_window
    if not diagnostics or len(source.encode('utf-8')) > 256_000 or time.monotonic() >= deadline:
        return []
    if PurePosixPath(path).suffix.lower() != '.py':
        parsed, window = javascript_test_window(path, source, [], preferred_names=(), runtime=runtime,
                                                deadline=deadline, diagnostic_texts=diagnostics)
        return [window, *window.get('additional_windows', [])] if parsed and window else []
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return []
    parents = {}
    for count, node in enumerate(ast.walk(tree)):
        if count >= 20000 or time.monotonic() >= deadline:
            return []
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    windows, seen = [], set()
    for count, node in enumerate(ast.walk(tree)):
        if count > 20000 or time.monotonic() >= deadline or len(windows) >= 3:
            break
        if not isinstance(node, ast.Assert):
            continue
        comparison = node.test
        if not isinstance(comparison, ast.Compare) or len(comparison.ops) != 1:
            continue
        # Only an expectation operand: assert output == 'text' or
        # assert 'text' in output. Assertion messages/actuals are not evidence.
        if isinstance(comparison.ops[0], (ast.In, ast.NotIn)):
            expected = comparison.left
        elif isinstance(comparison.ops[0], (ast.Eq, ast.NotEq)):
            expected = comparison.comparators[0]
        else:
            continue
        fragments, pending, visited = [], [expected], 0
        while pending:
            visited += 1
            if visited > 20000 or time.monotonic() >= deadline:
                return []
            part = pending.pop()
            if isinstance(part, (ast.Lambda, ast.FormattedValue)):
                continue
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                fragments.append(part.value)
            pending.extend(ast.iter_child_nodes(part))
        matched = [d for d in diagnostics if any(d['text'] in fragment for fragment in fragments)]
        if not matched:
            continue
        owner = parents.get(node)
        while owner is not None and not isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef)):
            owner = parents.get(owner)
        if owner is None or not owner.name.startswith('test') or owner.lineno in seen:
            continue
        enclosing = parents.get(owner)
        while isinstance(enclosing, ast.ClassDef):
            enclosing = parents.get(enclosing)
        if not isinstance(enclosing, ast.Module):
            continue
        # Reuse the normal Python assertion projection anchored to this exact
        # assertion; a spelling in a different function must not replace it.
        lines = source.replace('\r\n', '\n').replace('\r', '\n').split('\n')
        window = _match_window(path, source, lines, [], diagnostic_line=node.lineno)
        if window:
            seen.add(owner.lineno)
            windows.append({**window, 'matched_query_names': [], 'selection': 'diagnostic_text',
                            'matched_diagnostics': matched})
    return windows

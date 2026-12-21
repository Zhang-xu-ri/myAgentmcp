"""Bounded same-file Python caller navigation for test evidence."""
from __future__ import annotations

import ast
import time


def python_same_file_callers(source: str, path: str, target: dict, *, deadline: float):
    """Return direct caller spellings from current Python source.

    Names are lexical navigation only. Imports, aliases, decorators, dynamic
    dispatch and runtime binding remain unresolved.
    """
    if not target or not path.endswith('.py') or time.monotonic() >= deadline:
        return {'callers': [], 'status': 'disabled'}
    if len(source.encode('utf-8')) > 256_000 or source.count('\n') > 6000:
        return {'callers': [], 'status': 'parse_budget'}
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return {'callers': [], 'status': 'syntax_error'}
    target_start, target_end = target.get('start_line'), target.get('end_line')
    target_name = target.get('name')
    callers, visited = [], 0
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)

    def walk_body(node):
        nonlocal visited
        for child in ast.walk(node):
            visited += 1
            if visited > 20000 or time.monotonic() >= deadline:
                raise TimeoutError
            yield child

    for node in ast.walk(tree):
        if not isinstance(node, functions):
            continue
        if node.lineno == target_start and node.end_lineno == target_end and node.name == target_name:
            continue
        try:
            found = any(isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                        and call.func.id == target_name for call in walk_body(node))
        except TimeoutError:
            return {'callers': callers, 'status': 'time_or_node_budget'}
        if found:
            callers.append({'name': node.name, 'line': node.lineno, 'end_line': node.end_lineno,
                            'file_path': path, 'navigation_only': True,
                            'identity_unverified': True, 'call_spelling': target_name})
            if len(callers) >= 6:
                break
    return {'callers': callers, 'status': 'bounded'}

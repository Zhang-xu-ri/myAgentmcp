"""Explicit source forwarding with locations, without claiming runtime identity."""
from __future__ import annotations

import ast
from pathlib import Path
import re


def _python_export(path: str, source: str, name: str) -> tuple[list[dict], bool]:
    tree = ast.parse(source, filename=path)
    rows, ambiguous = [], False
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound = alias.asname or (alias.name.split('.')[0] if isinstance(node, ast.Import) else alias.name)
                if bound == '*':
                    ambiguous = True
                if bound != name:
                    continue
                if isinstance(node, ast.ImportFrom):
                    package = list(Path(path).parent.parts)
                    if node.level > len(package):
                        ambiguous = True
                        continue
                    prefix = package[:len(package) - node.level + 1] if node.level else []
                    target = '.'.join([*prefix, *(node.module.split('.') if node.module else []), alias.name])
                else:
                    target = alias.name if alias.asname else bound
                rows.append({'file_path': path, 'line': node.lineno, 'end_line': node.end_lineno,
                             'destination': target})
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            ambiguous |= node.name == name
        else:
            # Conditional bindings, assignments and deletions cannot establish a
            # single explicit export. Do not execute module initialization.
            ambiguous |= any(
                isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)) and child.id == name
                or isinstance(child, ast.alias) and (child.asname or child.name.split('.')[0]) in {name, '*'}
                or isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and child.name == name
                for child in ast.walk(node))
    return rows, ambiguous


def explicit_export(path: str, source: str, language: str, suffix: str) -> tuple[dict | None, str]:
    """Find one literal named forwarding statement; star/dynamic exports stop."""
    name, _, tail = suffix.partition('.')
    if not name:
        return None, 'declaration_unresolved'
    if language == 'python':
        try:
            rows, ambiguous = _python_export(path, source, name)
        except (SyntaxError, ValueError, RecursionError):
            return None, 'export_parse_error'
    elif language in {'javascript', 'typescript', 'vue'}:
        from myagent.relationship_inference import javascript_return_reexports, javascript_module_name
        from myagent.javascript_aliases import _mask_javascript_non_code

        key = javascript_module_name(path) + '.' + name
        mapping = javascript_return_reexports(path, source)
        if key not in mapping:
            return None, 'declaration_unresolved'
        if not mapping[key]:
            return None, 'export_ambiguous'
        masked = _mask_javascript_non_code(source)
        rows = []
        for match in re.finditer(r'\bexport\s*\{[^}]*\}\s*from\s*([\'"])[^\'"]+\1', source, re.DOTALL):
            if masked[match.start():match.start() + 6] != 'export':
                continue
            if javascript_return_reexports(path, match.group()).get(key) != mapping[key]:
                continue
            rows.append({'file_path': path, 'line': source.count('\n', 0, match.start()) + 1,
                         'end_line': source.count('\n', 0, match.end()) + 1, 'destination': mapping[key]})
        ambiguous = False
    else:
        return None, 'declaration_unresolved'
    if ambiguous or len(rows) > 1:
        return None, 'export_ambiguous'
    if not rows:
        return None, 'declaration_unresolved'
    row = rows[0]
    if tail:
        row['destination'] += '.' + tail
    return row, ''

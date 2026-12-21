"""Proof-backed declaration identity; equal leaf names are never proof."""
from __future__ import annotations

import ast
from collections import defaultdict
from typing import Any, Sequence

from myagent.python_lexical import python_import_binding


OVERLOAD = "python-ast:overload"
IMPLEMENTATION = "python-ast:overload-implementation"


def is_source_scope_anchor(row: dict[str, Any]) -> bool:
    """Select declaration roots without promoting inferred local storage.

    A dot in ``self.value`` does not make it a repository-qualified identity.
    Keep its edge as evidence under its owning declaration, not as a global
    changed-file root. Explicit declarations and semantic event/resource
    identities retain the existing scope policy.
    """
    name = str(row.get('qualified_name', ''))
    if not name:
        return False
    kind = row.get('kind')
    if kind == 'state' and str(row.get('provenance', '')).startswith('semantic-derived:'):
        return False
    return kind not in {'state', 'cache', 'config', 'event', 'database_entity'} or '.' in name


def python_overload_provenance(tree: ast.Module) -> dict[int, str]:
    """Mark overload families only for unshadowed typing imports.

    Be conservative about rebinding, including nested scopes. Missing a proof
    leaves declarations ambiguous; it must not merge unrelated implementations.
    """
    bindings: dict[str, list[str]] = defaultdict(list)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                bindings[alias.asname or alias.name].append(
                    f"{node.module}.{alias.name}" if node.level == 0 else ""
                )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                local, bound_module = python_import_binding(alias)
                bindings[local].append(bound_module)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bindings[node.id].append("")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bindings[node.name].append("")
        elif isinstance(node, ast.arg):
            bindings[node.arg].append("")

    # Only module imports establish decorators for this proof. Imports inside
    # a conditional/local scope are deliberately insufficient.
    imports: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                local = alias.asname or (alias.name.split('.')[0] if isinstance(node, ast.Import) else alias.name)
                choices = bindings[local]
                if len(choices) == 1 and choices[0]:
                    imports[local] = choices[0]

    def is_overload(node: ast.AST) -> bool:
        for decorator in node.decorator_list:
            if isinstance(decorator, ast.Name):
                target = imports.get(decorator.id)
            elif isinstance(decorator, ast.Attribute) and isinstance(decorator.value, ast.Name):
                target = f"{imports.get(decorator.value.id, '')}.{decorator.attr}"
            else:
                continue
            if target in {"typing.overload", "typing_extensions.overload"}:
                return True
        return False

    result: dict[int, str] = {}

    def visit_body(body: list[ast.stmt]) -> None:
        groups: dict[str, list[ast.AST]] = defaultdict(list)
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                groups[node.name].append(node)
        rebound_names = None
        for name, nodes in groups.items():
            if len(nodes) < 2:
                continue
            overloaded = [node for node in nodes if is_overload(node)]
            if not overloaded or len(nodes) - len(overloaded) > 1:
                continue
            # The original proof includes all descendants, including nested scopes.
            # Compute this set at most once per body that has a possible family.
            if rebound_names is None:
                rebound_names = {item.id for statement in body for item in ast.walk(statement)
                                 if isinstance(item, ast.Name) and isinstance(item.ctx, (ast.Store, ast.Del))}
            if name in rebound_names:
                continue
            for node in overloaded:
                result[node.lineno] = OVERLOAD
            for node in nodes:
                if not is_overload(node):
                    result[node.lineno] = IMPLEMENTATION
        for node in body:
            for _field, value in ast.iter_fields(node):
                if isinstance(value, list) and value and all(isinstance(item, ast.stmt) for item in value):
                    visit_body(value)

    visit_body(tree.body)
    return result


def canonical_symbol_candidates(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse a proven family, preserving every declaration as provenance."""
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(str(row.get('qualified_name', '')), str(row.get('file_path', '')),
                str(row.get('file_hash', '')), str(row.get('kind', '')))].append(row)
    result: list[dict[str, Any]] = []
    for (qualified, path, file_hash, kind), members in groups.items():
        impl = [row for row in members if row.get('provenance') == IMPLEMENTATION]
        if (
            len(members) > 1 and qualified and path and file_hash
            and kind in {'function', 'method', 'test'}
            and any(row.get('provenance') == OVERLOAD for row in members)
            and all(row.get('provenance') in {OVERLOAD, IMPLEMENTATION} for row in members)
            and len(impl) <= 1
        ):
            representative = dict(impl[0] if impl else members[-1])
            representative['identity_proof'] = 'python-typing-overload-family'
            representative['declaration_count'] = len(members)
            representative['declarations'] = [
                {'file_path': path, 'line': row.get('start_line'), 'end_line': row.get('end_line'),
                 'provenance': row.get('provenance')} for row in members
            ]
            result.append(representative)
        else:
            result.extend(members)
    return result

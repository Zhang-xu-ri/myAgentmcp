"""Bounded source navigation for member values missing from the call graph."""
from __future__ import annotations

import ast
import hashlib
import time

from myagent.errors import PolicyError
from myagent.python_receivers import _name

from .guards import StaleIndexError

MAX_FILES = 8
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_TOTAL_BYTES = 4 * 1024 * 1024
MAX_NODES = 50_000
MAX_ROWS = 16


def _member_values(content, leaf, *, deadline):
    """Return syntax witnesses, never infer receiver types or dispatch."""
    tree = ast.parse(content)
    records, contexts, pending = [], {}, [(tree, None, tree, None)]
    scopes = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda,
              ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
    while pending:
        if len(records) >= MAX_NODES or time.monotonic() >= deadline:
            return [], 'node_or_time_budget'
        node, parent, scope, owner = pending.pop()
        contexts[node] = (parent, scope, owner)
        records.append(node)
        child_scope = node if isinstance(node, scopes) else scope
        child_owner = node if isinstance(node, ast.ClassDef) else owner
        pending.extend((child, node, child_scope, child_owner)
                       for child in ast.iter_child_nodes(node))

    def field_group(scope, owner, name):
        # Cross-method assignments are only lexical leads. Even an explicit
        # constructor assignment does not establish the runtime receiver.
        if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = [*scope.args.posonlyargs, *scope.args.args]
            if (args and contexts[scope][0] is owner and owner is not None
                    and name.startswith(args[0].arg + '.')):
                return owner, name.split('.', 1)[1]
        return None

    bindings, fields = {}, {}
    for node in records:
        _, scope, owner = contexts[node]
        targets = (node.targets if isinstance(node, ast.Assign) else
                   [node.target] if isinstance(node, ast.AnnAssign) else
                   [node] if isinstance(node, ast.arg) and node.annotation else [])
        for target in targets:
            name = target.arg if isinstance(target, ast.arg) else _name(target)
            if not name:
                continue
            bindings.setdefault((scope, name), []).append(node)
            key = field_group(scope, owner, name)
            if key is not None:
                fields.setdefault(key, []).append(node)

    hits = []
    for node in records:
        if time.monotonic() >= deadline:
            return [], 'time_budget'
        if not (isinstance(node, ast.Attribute) and node.attr == leaf
                and isinstance(node.ctx, ast.Load)):
            continue
        parent, scope, owner = contexts[node]
        if isinstance(parent, ast.Call) and parent.func is node:
            continue
        spelling = _name(node)
        if not spelling:
            continue
        receiver = _name(node.value)
        same_scope = bindings.get((scope, receiver), [])
        nearby = fields.get(field_group(scope, owner, receiver), [])
        hints = sorted(set(same_scope + nearby), key=lambda n: n.lineno)
        hits.append((node, spelling, scope, hints[:2], len(hints) > 2))
    return sorted(hits, key=lambda h: (h[0].lineno, h[0].col_offset)), 'searched'


def reference_values(workspace, symbol, seed_rows, *, limit, budget_seconds=0.75):
    """Search only sampled indexed files; omitted files are not negative evidence."""
    result = {'candidates': [], 'truncated': False, 'files': [], 'exhaustive': False,
              'scope': 'Python files in the bounded incoming-reference sample; other files are not searched.',
              'receiver_evidence': 'Lexical assignments/annotations only; not reaching definitions or dispatch proof.',
              'budget_seconds': budget_seconds, 'max_files': MAX_FILES,
              'max_file_bytes': MAX_FILE_BYTES, 'max_total_bytes': MAX_TOTAL_BYTES,
              'max_nodes_per_file': MAX_NODES}
    if limit <= 0 or '.' not in symbol or symbol.startswith('file:'):
        return {**result, 'status': 'skipped',
                'skip_reason': 'row_budget' if limit <= 0 else 'qualified_symbol_required'}
    files = {}
    for row in seed_rows:
        path, digest = row.get('file_path', ''), row.get('file_hash')
        if path.endswith('.py') and digest:
            files.setdefault(path, digest)
    result['sampled_file_count'] = len(files)
    result['truncated'] = len(files) > MAX_FILES
    deadline = time.monotonic() + budget_seconds
    total_bytes, cap = 0, min(limit, MAX_ROWS)
    for path, digest in list(files.items())[:MAX_FILES]:
        if time.monotonic() >= deadline or total_bytes >= MAX_TOTAL_BYTES:
            result['truncated'] = True
            break
        observation = {'file_path': path, 'status': 'searched'}
        result['files'].append(observation)
        try:
            _, absolute = workspace.require_readable(path)
            allowance = min(MAX_FILE_BYTES, MAX_TOTAL_BYTES - total_bytes)
            with absolute.open('rb') as stream:
                content = stream.read(allowance + 1)
        except (OSError, PolicyError):
            raise StaleIndexError('reference source is no longer readable', {'path': path}) from None
        total_bytes += len(content)
        if len(content) > allowance:
            observation['status'] = 'byte_budget'
            result['truncated'] = True
            continue
        if hashlib.sha256(content).hexdigest() != digest:
            raise StaleIndexError('reference source changed during query', {'path': path})
        try:
            hits, status = _member_values(content, symbol.rsplit('.', 1)[-1], deadline=deadline)
        except (SyntaxError, ValueError, RecursionError):
            hits, status = [], 'parse_unavailable'
        observation['status'] = status
        result['truncated'] |= status != 'searched'
        for node, spelling, scope, hints, hints_truncated in hits:
            if len(result['candidates']) >= cap:
                result['truncated'] = True
                break
            evidence = [{'file_path': path, 'file_hash': digest, 'line': hint.lineno,
                         'kind': 'annotation' if isinstance(hint, (ast.arg, ast.AnnAssign)) else 'assignment',
                         'navigation_only': True} for hint in hints]
            result['candidates'].append({
                'src_symbol': 'file:' + path, 'dst_symbol': spelling, 'edge_type': 'REFERENCES',
                'file_path': path, 'file_hash': digest, 'line': node.lineno,
                'column': node.col_offset, 'provenance': 'python-ast:query-member-value',
                'usage': 'member_value_load', 'resolution': 'none', 'binding_verified': False,
                'navigation_only': True, 'reason': 'member_spelling_only; query_target_unverified',
                'lexical_scope': {'name': getattr(scope, 'name', type(scope).__name__),
                                  'line': getattr(scope, 'lineno', 1)},
                'receiver_evidence': evidence, 'receiver_evidence_truncated': hints_truncated,
            })
    result['bytes_read'] = total_bytes
    result['status'] = 'bounded' if files else 'no_sampled_python_files'
    return result

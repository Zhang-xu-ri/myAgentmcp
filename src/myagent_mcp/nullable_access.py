"""Bounded source cues for newly dereferencing next(..., None) directly."""
import ast
from collections import Counter
from hashlib import sha256
import time

_NONE_ATTRIBUTES = frozenset(dir(None))


def candidate_nullable_accesses(before, candidate, path):
    if not path.endswith('.py') or before == candidate or max(len(before), len(candidate)) > 256000:
        return None
    deadline = time.monotonic() + 0.2

    def collect(raw):
        source = raw.decode('utf-8-sig')
        tree = ast.parse(source)
        nodes = list(ast.walk(tree))
        if len(nodes) > 20000 or time.monotonic() >= deadline:
            raise TimeoutError
        # Do not attribute the builtin's fallback rule to a visibly rebound
        # spelling, including wildcard imports. Dynamic rebinding stays unknown.
        if any(isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)) and n.id == 'next'
               or isinstance(n, ast.arg) and n.arg == 'next'
               or isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == 'next'
               or isinstance(n, ast.alias) and (n.asname or n.name.split('.')[0]) in {'next', '*'}
               for n in nodes):
            return [], True
        rows, pending, counts = [], [(tree, ())], Counter()
        while pending:
            if time.monotonic() >= deadline:
                raise TimeoutError
            node, owner = pending.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                owner = (*owner, node.name)
                counts[owner] += 1
            value = node.value if isinstance(node, (ast.Attribute, ast.Subscript)) else None
            if (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                    and value.func.id == 'next' and len(value.args) == 2 and not value.keywords
                    and isinstance(value.args[1], ast.Constant) and value.args[1].value is None
                    and (not isinstance(node, ast.Attribute) or node.attr not in _NONE_ATTRIBUTES)):
                text = ast.get_source_segment(source, node)
                if text and len(text) <= 480:
                    rows.append({'owner': '.'.join(owner), 'owner_parts': owner,
                        'line': node.lineno, 'end_line': node.end_lineno, 'source': text,
                        'access': 'attribute' if isinstance(node, ast.Attribute) else 'subscript',
                        'key': (owner, ast.dump(node, include_attributes=False))})
            pending.extend((child, owner) for child in ast.iter_child_nodes(node))
        return [row for row in rows if all(counts[row['owner_parts'][:n]] <= 1
                    for n in range(1, len(row['owner_parts'])+1))], False

    try:
        old, old_shadowed = collect(before)
        new, new_shadowed = collect(candidate)
    except (SyntaxError, UnicodeError, ValueError, RecursionError, TimeoutError):
        return None
    if old_shadowed or new_shadowed:
        return None
    previous = Counter(row['key'] for row in old)
    added = []
    for row in new:
        if previous[row['key']]:
            previous[row['key']] -= 1
        else:
            added.append(row)
    if not added:
        return None
    digest = sha256(candidate).hexdigest()
    items = [{key: row[key] for key in ('owner', 'line', 'end_line', 'source', 'access')} | {
        'file_path': path, 'file_hash': digest, 'source_kind': 'proposed_candidate',
        'provenance': 'candidate-bytes:' + digest,
    } for row in added[:4]]
    return {'status': 'source_cues', 'items': items, 'omitted': max(0, len(added)-4),
        'executed': False, 'exhaustive': False, 'candidate_file_sha256': digest,
        'scope': 'New direct attribute/subscript uses of the source spelling next(iterator, None). '
                 'Assigned aliases and other nullable producers are not analyzed.',
        'interpretation': 'If this is builtin next and the iterator is exhausted, its None fallback '
            'does not provide the accessed member/subscript. Iterator validity, runtime binding, '
            'path reachability and exception handling are unverified; this is not a failed check.',
        'review_action': 'Inspect whether empty input is valid at this caller and how None is handled. '
            'Compare valid empty-call behavior with the original implementation using the existing '
            'verification tools; keep previous passing checks. Candidate line numbers are not workspace lines.'}

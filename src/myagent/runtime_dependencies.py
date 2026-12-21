"""Bounded source-backed runtime import navigation, separate from call claims.

No graph rows are written. A Deno extension declaration identifies possible
module providers; it does not prove which runtime executes a consumer. Bare
Node builtins therefore remain explicitly conditional integration candidates.
"""
from __future__ import annotations

from collections import deque
import posixpath
import re
import time

from myagent.errors import PolicyError
from myagent.path_classification import is_test_path
from myagent.workspace import decode_text

_RAW_STRING = re.compile(r'(?:br|r)(#*)"')
_CHARACTER = re.compile(r"'(?:\\.|[^'\\\r\n])'")
_IDENTIFIER = re.compile(r'[A-Za-z_][A-Za-z_0-9]*')


def _tokens(source: str) -> list[tuple[str, str, int]]:
    """Small Rust token reader: comments/strings cannot manufacture macros."""
    result = []
    i = 0
    while i < len(source):
        if source.startswith('//', i):
            end = source.find('\n', i)
            i = len(source) if end < 0 else end
        elif source.startswith('/*', i):
            depth, i = 1, i + 2
            while i < len(source) and depth:
                if source.startswith('/*', i):
                    depth, i = depth + 1, i + 2
                elif source.startswith('*/', i):
                    depth, i = depth - 1, i + 2
                else:
                    i += 1
            if depth:
                return []
        elif match := _RAW_STRING.match(source, i):
            end_marker = '"' + match.group(1)
            begin = match.end()
            end = source.find(end_marker, begin)
            if end < 0:
                return []
            result.append(('string', source[begin:end], i))
            i = end + len(end_marker)
        elif source[i] == '"':
            begin, i = i, i + 1
            escaped = False
            while i < len(source):
                if source[i] == '\\':
                    escaped, i = True, i + 2
                elif source[i] == '"':
                    break
                else:
                    i += 1
            if i >= len(source):
                return []
            result.append(('string', '' if escaped else source[begin + 1:i], begin))
            i += 1
        elif match := _CHARACTER.match(source, i):
            i = match.end()
        elif source[i].isspace():
            i += 1
        elif match := _IDENTIFIER.match(source, i):
            result.append(('identifier', match.group(), i))
            i = match.end()
        else:
            result.append(('punct', source[i], i))
            i += 1
    return result


def _groups(tokens):
    matching, stack, groups = {'(': ')', '[': ']', '{': '}'}, [], {}
    for i, (kind, value, _offset) in enumerate(tokens):
        if kind != 'punct':
            continue
        if value in matching:
            stack.append((i, matching[value]))
        elif value in ')]}':
            if not stack or stack[-1][1] != value:
                return {}
            begin, _ = stack.pop()
            groups[begin] = i
    return {} if stack else groups


def _segments(tokens, start, stop, groups):
    result, begin, i = [], start, start
    while i < stop:
        if i in groups:
            i = groups[i] + 1
        elif tokens[i][:2] == ('punct', ','):
            if begin < i:
                result.append(tokens[begin:i])
            begin, i = i + 1, i + 1
        else:
            i += 1
    if begin < stop:
        result.append(tokens[begin:stop])
    return result


def extension_registrations(path: str, source: str, file_hash: str) -> list[dict]:
    """Read literal top-level deno_core::extension! module declarations only."""
    tokens = _tokens(source)
    groups = _groups(tokens)
    result, i = [], 0
    while i < len(tokens):
        values = [token[1] for token in tokens[i:i + 6]]
        if values == ['deno_core', ':', ':', 'extension', '!', '('] and i + 5 in groups:
            end = groups[i + 5]
            fields = _segments(tokens, i + 6, end, groups)
            # Conditional registries cannot prove that a provider is active.
            previous = tokens[max(0, i - 80):i]
            conditional = i > 0 and tokens[i - 1][1] == ']' and any(
                token[1] in {'cfg', 'cfg_attr'} for token in previous
            )
            if fields and len(fields[0]) == 1 and fields[0][0][0] == 'identifier' and not conditional:
                name = fields[0][0][1]
                for field in fields[1:]:
                    if len(field) < 4 or field[0][1] not in {'esm', 'lazy_loaded_esm', 'js'}:
                        continue
                    if [token[1] for token in field[1:3]] != ['=', '['] or field[-1][1] != ']':
                        continue
                    local_groups = _groups(field)
                    entries = _segments(field, 3, len(field) - 1, local_groups)
                    directory = '.'
                    if entries and [token[:2] for token in entries[0]][:1] == [('identifier', 'dir')]:
                        first = entries.pop(0)
                        if len(first) != 2 or first[1][0] != 'string':
                            continue
                        directory = first[1][1]
                    for entry in entries:
                        if len(entry) == 1 and entry[0][0] == 'string':
                            relative = entry[0][1]
                            alias = f'ext:{name}/{relative}'
                        elif len(entry) == 3 and entry[0][0] == entry[2][0] == 'string' and entry[1][1] == '=':
                            alias, relative = entry[0][1], entry[2][1]
                        else:
                            continue
                        if not directory or not relative or any(
                            re.search(r'[\\\x00:?#]', part) or part.startswith('/')
                            or '..' in part.split('/') for part in (directory, relative)
                        ):
                            continue
                        if not alias.startswith(('ext:', 'node:')) or re.search(r'[\\\x00?#]', alias):
                            continue
                        target = posixpath.normpath(posixpath.join(posixpath.dirname(path), directory, relative))
                        result.append({
                            'specifier': alias, 'target_path': target, 'file_path': path,
                            'line': source.count('\n', 0, entry[0][2]) + 1,
                            'file_hash': file_hash, 'provenance': 'deno-extension-declaration',
                        })
            i = end + 1
        elif i in groups:
            i = groups[i] + 1
        else:
            i += 1
    return result


def runtime_dependency_candidates(index, paths, *, deadline: float, limit: int = 8) -> dict:
    """Follow bounded incoming module imports through literal runtime registries."""
    result = {
        'candidates': [], 'exhaustive': False, 'truncated': False,
        'interpretation': 'Conditional runtime integration candidates; not resolved calls or proof of test relevance.',
    }
    if not paths or time.monotonic() >= deadline:
        return result
    connection = index._connection
    files = connection.execute(
        "SELECT path,file_hash FROM code_files WHERE language='rust' "
        "AND (path='lib.rs' OR path='mod.rs' OR path LIKE '%/lib.rs' OR path LIKE '%/mod.rs') ORDER BY path LIMIT 129"
    ).fetchall()
    if not files:
        return result
    if len(files) > 128:
        result['truncated'] = True
        return result
    if time.monotonic() >= deadline:
        result['truncated'] = True
        return result
    # A case-insensitive LIKE cannot seek in the BINARY destination index.
    # This literal prefix range does, including when a large non-Deno graph
    # contains no extension import. Never pay for an optional full edge scan
    # before the main traversal gets its time slice.
    if connection.execute(
        "SELECT 1 FROM code_edges WHERE edge_type='IMPORTS' "
        "AND dst_symbol >= 'ext:' AND dst_symbol < 'ext;' LIMIT 1"
    ).fetchone() is None:
        return result
    registrations, conflicts = {}, set()
    for row in files:
        if time.monotonic() >= deadline:
            result['truncated'] = True
            return result
        try:
            _, absolute = index.workspace.require_readable(str(row['path']))
            if absolute.stat().st_size > min(index.max_file_bytes, 1_000_000):
                result['truncated'] = True
                return result
            snapshot = index.workspace.snapshot(str(row['path']))
            if snapshot.sha256 != row['file_hash']:
                result['truncated'] = True
                return result
            source = decode_text(snapshot.content or b'')
            if 'deno_core' not in source or 'extension!' not in source:
                continue
            for declaration in extension_registrations(str(row['path']), source, snapshot.sha256 or ''):
                alias = declaration['specifier']
                if alias in registrations:
                    conflicts.add(alias)
                registrations[alias] = declaration
        except (OSError, ValueError, PolicyError):
            result['truncated'] = True
            return result
    aliases_by_path: dict[str, list[dict]] = {}
    for alias, declaration in registrations.items():
        if alias not in conflicts:
            aliases_by_path.setdefault(declaration['target_path'], []).append(declaration)
    if not aliases_by_path:
        return result
    queue = deque((str(path), []) for path in dict.fromkeys(paths))
    visited, selected = set(), set()
    while queue and len(visited) < 48 and len(result['candidates']) < limit:
        if time.monotonic() >= deadline:
            result['truncated'] = True
            break
        target_path, chain = queue.popleft()
        if target_path in visited:
            continue
        visited.add(target_path)
        modules = connection.execute(
            "SELECT qualified_name FROM code_symbols WHERE file_path=? AND kind='module'", (target_path,)
        ).fetchall()
        lookup = {str(row[0]): None for row in modules}
        for declaration in aliases_by_path.get(target_path, []):
            alias = declaration['specifier']
            lookup[alias] = declaration
            if alias.startswith('node:'):
                # Node-compatible bare imports are potential consumers only.
                # Keep the runtime-selection condition attached to the result.
                lookup.setdefault(alias[5:], declaration)
        if not lookup:
            continue
        names = sorted(lookup)
        placeholders = ','.join('?' for _ in names)
        rows = connection.execute(
            # Rank observed uses before the bounded projection. Applying a
            # raw ID LIMIT first makes high-fanout builtins return helpers
            # forever, even when a later test exercises the imported API.
            f"SELECT imports.*, (SELECT COUNT(DISTINCT calls.line) FROM code_edges calls "
            "WHERE calls.file_path=imports.file_path AND calls.edge_type='TESTS' "
            "AND calls.dst_symbol>=imports.dst_symbol||'.' AND calls.dst_symbol<imports.dst_symbol||'/') AS use_count "
            f"FROM code_edges imports WHERE imports.edge_type='IMPORTS' AND imports.dst_symbol IN ({placeholders}) "
            "ORDER BY use_count DESC,imports.id LIMIT 257", names
        ).fetchall()
        result['truncated'] |= len(rows) > 256
        # An individual SQL statement can overrun a cooperative deadline.
        # Project the already fetched, bounded rows; do not throw away useful
        # candidates after paying for the query. The outer loop prevents any
        # further database operation once the deadline has passed.
        result['truncated'] |= time.monotonic() >= deadline
        for row in rows[:256]:
            consumer = str(row['file_path'])
            step = {
                'file_path': consumer, 'line': int(row['line']), 'file_hash': str(row['file_hash']),
                'specifier': str(row['dst_symbol']), 'target_path': target_path,
                'provenance': str(row['provenance']),
            }
            registration = lookup[str(row['dst_symbol'])]
            if registration is not None:
                step['registration'] = registration
            steps = [step, *chain]
            if is_test_path(consumer):
                # A normal test import without any runtime registration is
                # already handled by the primary graph traversal.
                if consumer not in selected and any('registration' in item for item in steps):
                    selected.add(consumer)
                    result['candidates'].append({
                        'test_path': consumer, 'evidence_class': 'runtime_dependency',
                        'resolution': 'conditional', 'chain': steps,
                        'condition': 'Consumer must run with the repository-declared runtime module providers; verify its test harness.',
                    })
                    if len(result['candidates']) >= limit:
                        break
            elif len(steps) < 6 and consumer not in visited:
                queue.append((consumer, steps))
            elif len(steps) >= 6:
                result['truncated'] = True
    result['truncated'] |= bool(queue) or len(result['candidates']) >= limit
    result['visited_modules'] = len(visited)
    return result

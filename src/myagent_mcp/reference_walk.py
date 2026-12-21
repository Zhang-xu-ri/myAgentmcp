"""Bounded caller navigation through file-local helpers; never a binding proof."""
from __future__ import annotations

from collections import deque
import time

MAX_NODES = 8
MAX_DEPTH = 4
MAX_ROWS = 192
_CALLS = {'CALLS', 'TESTS', 'ASYNC_CALLS', 'API_CALLS', 'REFERENCES'}


def _constructed_receiver(index, row, owner, cache):
    """A local Rust struct literal is a navigation hint, never dispatch proof."""
    path = row['file_path']
    if not path.endswith('.rs'):
        return False
    receiver, separator, _ = row['dst_symbol'].partition('.')
    if not separator or not receiver.isidentifier():
        return False
    if path not in cache:
        from tree_sitter import Language, Parser
        import tree_sitter_rust
        _, absolute = index.workspace.require_readable(path)
        if absolute.stat().st_size > 2_000_000:
            return False
        content = absolute.read_bytes()
        cache[path] = Parser(Language(tree_sitter_rust.language())).parse(content).root_node
    pending = [cache[path]]
    while pending:
        node = pending.pop()
        if node.type == 'function_item' and node.start_point.row < row['line'] <= node.end_point.row + 1:
            name = node.child_by_field_name('name')
            if name is None or name.text.decode('utf8') != row['src_symbol'].rsplit('.', 1)[-1]:
                return False
            body = node.child_by_field_name('body')
            if body is None:
                return False
            # Only a direct top-level binding followed by a direct statement
            # is considered. Nested scopes, mutations and aliases stay opaque.
            bindings = []
            for child in body.named_children:
                if child.start_point.row + 1 >= row['line']:
                    break
                if child.type == 'let_declaration':
                    pattern, value = child.child_by_field_name('pattern'), child.child_by_field_name('value')
                    if pattern is not None and pattern.text.decode('utf8') == receiver:
                        bindings.append((child, value))
            if len(bindings) != 1 or bindings[0][1] is None or bindings[0][1].type != 'struct_expression':
                return False
            declaration, value = bindings[0]
            typ = value.child_by_field_name('name')
            if typ is None or typ.text.decode('utf8') != owner:
                return False
            for child in body.named_children:
                if declaration.end_byte <= child.start_byte and child.end_point.row + 1 < row['line']:
                    stack = [child]
                    while stack:
                        part = stack.pop()
                        if part.type == 'identifier' and part.text.decode('utf8') == receiver:
                            return False
                        stack.extend(part.named_children)
                if child.start_point.row + 1 <= row['line'] <= child.end_point.row + 1:
                    return child.type == 'expression_statement' and receiver + '.' in child.text.decode('utf8')
            return False
        if node.type not in {'macro_definition', 'macro_invocation'}:
            pending.extend(node.named_children)
    return False


def walk_references(index, symbol, path, *, deadline, result):
    """Retain cheap indexed leads before optional repository-wide suffix scans.

    Only ascend to declared callers in the same file and lexical owner. Arbitrary
    receivers and other files are output leads, never expansion seeds. Every
    returned edge, including a unique spelling, remains unresolved navigation.
    The caller owns SQLite's deadline handler and preserves result on interruption.
    """
    pending = deque([(symbol, ())])
    visited, identities, queried, syntax_cache = set(), set(), [], {}
    result.update(visited_symbols=[], navigation_truncated=False)

    def retain(rows, query, via):
        for raw in rows:
            if raw['edge_type'] not in _CALLS:
                continue
            key = tuple(raw[k] for k in ('file_path', 'line', 'src_symbol', 'dst_symbol', 'edge_type'))
            if key in identities:
                continue
            if len(identities) >= MAX_ROWS:
                result['truncated'] = result['navigation_truncated'] = True
                break
            identities.add(key)
            result['candidates'].append({**dict(raw), 'queried_symbol': query,
                'navigation_depth': len(via) + 1, 'navigation_via': list(via)})

    def expired():
        if time.monotonic() >= deadline:
            result.update(truncated=True, budget_exceeded=True)
            return True
        return False

    while pending and len(visited) < MAX_NODES:
        if expired():
            return
        query, via = pending.popleft()
        if query in visited:
            continue
        visited.add(query)
        result['visited_symbols'].append(query)
        queried.append((query, via))
        parent, _, leaf = query.rpartition('.')
        # Exact indexed spellings avoid scanning every edge for each helper.
        # Type-qualified static calls can already cross the file boundary here.
        owner = parent.rsplit('.', 1)[-1]
        typed_owner = bool(index._connection.execute(
            "SELECT 1 FROM code_symbols WHERE qualified_name=? AND kind IN ('class','interface') LIMIT 1",
            (parent,)).fetchone())
        spellings = [query, owner + '.' + leaf, owner + '::' + leaf]
        if not via or not typed_owner:
            spellings.append(leaf)
        # Imported static paths may omit the repository's source/package prefix.
        # Retain at least the owner and member; never search all global `resolve`
        # calls when ascending a type's implementation.
        parts = query.split('.')
        if typed_owner:
            spellings.extend('.'.join(parts[i:]) for i in range(1, len(parts)-1))
        spellings = list(dict.fromkeys(spellings))
        placeholders = ','.join('?' for _ in spellings)
        exact = index._connection.execute(
            f"SELECT * FROM code_edges WHERE dst_symbol IN ({placeholders}) "
            "AND edge_type IN ('CALLS','TESTS','ASYNC_CALLS','API_CALLS','REFERENCES') "
            "AND (provenance != 'python-ast:builtin' OR dst_symbol=?) "
            "ORDER BY file_path,line,src_symbol,dst_symbol,id LIMIT 65",
            (*spellings, query if query.startswith('builtins.') else '')).fetchall()
        retain(exact[:64], query, via)
        result['truncated'] |= len(exact) > 64
        local = index._connection.execute(
            "SELECT * FROM code_edges WHERE file_path=? AND (dst_symbol IN (?,?,?,?) OR substr(dst_symbol,-?)=?) "
            "AND edge_type IN ('CALLS','TESTS','ASYNC_CALLS','API_CALLS','REFERENCES') "
            "ORDER BY line,src_symbol,dst_symbol,id LIMIT 33",
            (path, 'self.' + leaf, 'cls.' + leaf, 'this.' + leaf, leaf, len(leaf)+1, '.'+leaf)).fetchall()
        retain(local[:32], query, via)
        result['truncated'] |= len(local) > 32
        for row in [*exact[:64], *local[:32]]:
            caller = row['src_symbol']
            if (row['file_path'] != path or caller.rpartition('.')[0] != parent
                    or caller in visited or any(caller == entry[0] for entry in pending)):
                continue
            if row['dst_symbol'] not in {*spellings, 'self.'+leaf, 'cls.'+leaf, 'this.'+leaf}:
                if not _constructed_receiver(index, row, owner, syntax_cache):
                    continue
            # A synthetic index owner cannot seed the next query. Multiple
            # declarations are not resolved by this navigation walk either.
            declarations = index._connection.execute(
                "SELECT id FROM code_symbols WHERE qualified_name=? AND file_path=? "
                "AND kind IN ('function','method') LIMIT 2", (caller, path)).fetchall()
            if len(declarations) != 1:
                continue
            if len(via) >= MAX_DEPTH:
                result['truncated'] = result['navigation_truncated'] = True
                continue
            witness = {'source_symbol': caller, 'endpoint': row['dst_symbol'],
                       'file_path': path, 'line': row['line'], 'file_hash': row['file_hash']}
            pending.append((caller, (*via, witness)))
    if pending:
        result['truncated'] = result['navigation_truncated'] = True

    # Arbitrary receiver suffixes are useful at the requested target. Applying
    # them to every ancestor amplifies same-name noise (e.g. every `resolve`).
    followups = queried[:1]
    for query, via in followups:
        if expired() or len(identities) >= MAX_ROWS:
            break
        values = index.find_reference_candidates(query, limit=32)
        retain(values['candidates'], query, via)
        result['truncated'] |= values['truncated']

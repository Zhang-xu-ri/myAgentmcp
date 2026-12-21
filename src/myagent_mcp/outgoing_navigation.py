"""Find small declaration windows for groups of Rust calls on the same receiver."""
from collections import defaultdict
import time


def declaration_windows(index, symbol, path, deadline):
    # Read only named, syntactically observed method calls. A spelling locates
    # a declaration for inspection; it cannot establish dispatch.
    calls = index._connection.execute(
        "SELECT dst_symbol,line,file_hash FROM code_edges WHERE src_symbol=? AND edge_type='CALLS' "
        "AND file_path=? AND provenance='rust-tree-sitter-calls' ORDER BY line,id LIMIT 49",
        (symbol, path)).fetchall()
    groups = defaultdict(dict)
    leaves = {}
    for row in calls[:48]:
        parts = row['dst_symbol'].split('.')
        if len(parts) != 2 or not all(part.isidentifier() for part in parts):
            continue
        receiver, leaf = parts
        if time.monotonic() >= deadline:
            break
        if leaf not in leaves:
            # Apply the cap before language/path filters. Avoid turning a
            # partial list of common names into apparent rare declarations.
            matches = index._connection.execute(
                'SELECT name,qualified_name,kind,file_path,start_line,file_hash FROM code_symbols '
                'WHERE name=? LIMIT 4', (leaf,)).fetchall()
            leaves[leaf] = matches if len(matches) <= 3 else ()
        for decl in leaves[leaf]:
            other = decl['file_path']
            if other == path or not other.endswith('.rs') or decl['kind'] != 'method':
                continue
            owner = decl['qualified_name'].rpartition('.')[0]
            key = (receiver, owner, other, decl['file_hash'])
            groups[key].setdefault(leaf, (decl['start_line'], row['line'], row['file_hash']))
    windows = []
    for (receiver, owner, other, digest), matches in groups.items():
        ordered = sorted(matches, key=lambda name: matches[name][0])
        for i, first in enumerate(ordered):
            cluster = [n for n in ordered[i:] if matches[n][0] - matches[first][0] <= 28]
            if len(cluster) < 2:
                continue
            windows.append({'path': other, 'file_hash': digest, 'owner': owner,
                'receiver': receiver, 'methods': {n: matches[n] for n in cluster[:4]}})
            break
    windows.sort(key=lambda w: (-len(w['methods']), min(m[1] for m in w['methods'].values()), w['path']))
    return windows[:4]

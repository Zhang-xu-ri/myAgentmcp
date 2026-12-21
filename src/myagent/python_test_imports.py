"""Bounded import witnesses for navigation; never inferred call bindings."""
from pathlib import PurePosixPath
import time

from myagent.path_classification import is_test_path


def test_import_candidates(connection, paths, *, deadline, limit=4):
    limit = min(max(int(limit), 1), 8)
    result = {'candidates': [], 'exhaustive': False, 'truncated': False,
              'interpretation': 'Indexed Python import witnesses for test navigation only. '
              'Import search paths, shadowing, actual calls and behavioral coverage are not proven. '
              'These are not uniquely resolved affected tests.'}
    selected = list(dict.fromkeys(str(p).replace('\\', '/') for p in paths))
    result['truncated'] = len(selected) > 8
    found = {}
    for path in selected[:8]:
        if time.monotonic() >= deadline:
            result['truncated'] = True
            break
        if not path.endswith('.py') or is_test_path(path):
            continue
        modules = connection.execute(
            "SELECT qualified_name,file_hash,start_line FROM code_symbols "
            "WHERE file_path=? AND kind='module' ORDER BY qualified_name LIMIT 2", (path,),
        ).fetchall()
        if len(modules) != 1:
            continue
        module = dict(modules[0])
        qualified = str(module['qualified_name'])
        if qualified.endswith('.__init__'):
            qualified = qualified[:-9]
        parts = qualified.split('.')
        if not parts or not all(part.isidentifier() for part in parts):
            continue
        # Removing a repository source-root prefix is only a navigation
        # hypothesis. Never relabel the import as an exact canonical call.
        spellings = {'.'.join(parts[n:]) for n in range(min(len(parts), 4))}
        declarations = connection.execute(
            "SELECT name,qualified_name FROM code_symbols WHERE file_path=? "
            "AND kind IN ('class','function') ORDER BY start_line,qualified_name LIMIT 33", (path,),
        ).fetchall()
        if len(declarations) > 32:
            result['truncated'] = True
        targets = set(spellings)
        for row in declarations[:32]:
            name = str(row['name'])
            if str(row['qualified_name']) == str(module['qualified_name']) + '.' + name and name.isidentifier():
                targets.update(spelling + '.' + name for spelling in spellings)
        placeholders = ','.join('?' for _ in targets)
        # Filter for indexed tests before LIMIT; production imports must not
        # displace tests. Filename resemblance orders navigation only.
        stem = PurePosixPath(path).stem if PurePosixPath(path).stem != '__init__' else parts[-1]
        names = ('test_' + stem + '.py', stem + '_test.py')
        patterns = (names[0], '/' + names[0], '/' + names[0],
                    names[1], '/' + names[1], '/' + names[1])
        rows = connection.execute(
            "SELECT e.* FROM code_edges e WHERE e.edge_type='IMPORTS' AND e.file_path LIKE '%.py' "
            f"AND e.dst_symbol IN ({placeholders}) AND e.file_path != ? "
            "AND EXISTS (SELECT 1 FROM code_symbols s WHERE s.file_path=e.file_path AND s.kind='test') "
            "ORDER BY CASE WHEN e.file_path = ? OR substr(e.file_path,-length(?)) = ? "
            "OR e.file_path = ? OR substr(e.file_path,-length(?)) = ? THEN 0 ELSE 1 END, "
            "e.file_path,e.line,e.dst_symbol,e.id LIMIT 65",
            (*sorted(targets), path, *patterns),
        ).fetchall()
        if len(rows) > 64:
            result['truncated'] = True
        for raw in rows[:64]:
            if time.monotonic() >= deadline:
                result['truncated'] = True
                break
            row = dict(raw)
            if not str(row['file_path']).endswith('.py'):
                continue
            key = (str(row['file_path']), path)
            if key in found:
                continue
            if len(found) >= limit:
                result['truncated'] = True
                continue
            found[key] = {
                'test_path': row['file_path'], 'source_path': path,
                'resolution': 'candidate', 'binding_verified': False,
                'import_target': row['dst_symbol'], 'indexed_module': module['qualified_name'],
                'condition': 'The test runtime must resolve this import to the requested source module; '
                             'that binding and the relevant assertions still need inspection.',
                'witnesses': [
                    {'file_path': row['file_path'], 'line': row['line'], 'file_hash': row['file_hash'],
                     'provenance': row['provenance'], 'role': 'import_statement'},
                    {'file_path': path, 'line': module['start_line'], 'file_hash': module['file_hash'],
                     'provenance': 'indexed_module', 'role': 'source_module'},
                ],
            }
    result['candidates'] = list(found.values())
    return result

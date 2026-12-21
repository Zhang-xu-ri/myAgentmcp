"""Keep whole-plan obligations across single-file and file-set references."""
from hashlib import sha256
import json


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode('utf8')


def plans(engine, context, paths, *, connection=None):
    if connection is None:
        with engine.store.transaction() as connection:
            return plans(engine, context, paths, connection=connection)
    else:
        connection.execute('''CREATE TABLE IF NOT EXISTS mcp_bundle_check_plans (
            identity TEXT PRIMARY KEY, context TEXT NOT NULL, payload BLOB NOT NULL,
            generation INTEGER NOT NULL, snapshot TEXT, status TEXT NOT NULL)''')
        rows = connection.execute('SELECT * FROM mcp_bundle_check_plans WHERE context=?',
                                  (sha256(_encode(context)).hexdigest(),)).fetchall()
    result = []
    for row in rows:
        if len(row['payload']) > 96000:
            raise ValueError('Native file-set plan history exceeds budget')
        value = json.loads(row['payload'])
        if set(value['paths']) & set(paths):
            if not set(value['paths']) <= set(paths):
                raise ValueError('Existing file-set obligations require the original complete source set')
            result.append({**value, **{key: row[key] for key in ('identity', 'generation', 'snapshot', 'status')}})
    return result


def register(engine, context, paths, plan, *, single_plan=False):
    # Never silently evict an unresolved plan when another preview is prepared.
    payload = _encode({'paths': paths, 'plan': plan})
    identity = sha256(_encode([context, sorted(paths), plan])).hexdigest()
    with engine.store.transaction() as connection:
        existing = plans(engine, context, paths, connection=connection)
        if single_plan and any(row['identity'] != identity for row in existing):
            raise ValueError('Other retained plans require separate host review; fixed completion cannot execute them')
        if len(payload) > 96000 or len(existing) >= 8 and all(row['identity'] != identity for row in existing):
            raise ValueError('Native file-set check history is full; existing obligations retained')
        if (connection.execute('SELECT 1 FROM mcp_bundle_check_plans WHERE identity=?', (identity,)).fetchone() is None
                and connection.execute('SELECT count(*) FROM mcp_bundle_check_plans').fetchone()[0] >= 64):
            raise ValueError('Native file-set check history storage is full; existing obligations retained')
        connection.execute('''INSERT INTO mcp_bundle_check_plans VALUES (?,?,?,1,NULL,'incomplete')
            ON CONFLICT(identity) DO UPDATE SET generation=generation+1,snapshot=NULL,status='incomplete' ''',
            (identity, sha256(_encode(context)).hexdigest(), payload))
    return identity


def finish(engine, context, paths, pinned, snapshot, status):
    with engine.store.transaction() as connection:
        current = plans(engine, context, paths, connection=connection)
        if {(r['identity'], r['generation']) for r in current} != {(r['identity'], r['generation']) for r in pinned}:
            raise ValueError('Native file-set check obligations changed during verification')
        for row in pinned:
            connection.execute('UPDATE mcp_bundle_check_plans SET snapshot=?,status=? WHERE identity=? AND generation=?',
                (snapshot, status, row['identity'], row['generation']))


def require_resolved(engine, context, paths, snapshot):
    pinned = plans(engine, context, paths)
    if any(row['status'] != 'passed' or row['snapshot'] != snapshot for row in pinned):
        raise ValueError('Candidate has unresolved checks in retained host plans' if len(paths) == 1
                         else 'Native file-set has unresolved check plan obligations')
    from pathlib import Path
    from .repair_checks import check_plan_fresh
    runtime_hashes = {}
    for row in pinned:
        check_plan_fresh(row['plan']['binding'])
        for check in row['plan']['checks']:
            # Repository files are covered by the workspace snapshot. A custom
            # Node runner lives outside it and can change after preview.
            for name, expected in check['arguments'].get('node_test_inputs', {}).items():
                runner = Path(name)
                if not runner.is_absolute():
                    continue
                try:
                    if not runner.is_file() or runner.resolve(strict=True) != runner:
                        raise ValueError('Node test runner is missing or redirected')
                    with runner.open('rb') as stream:
                        digest = sha256(stream.read(1_000_001)).hexdigest()
                except (OSError, RuntimeError) as exc:
                    raise ValueError('Node test runner is no longer readable') from exc
                if digest != expected:
                    raise ValueError('Node test runner changed after verification')
            executable = check['executable']
            if executable not in runtime_hashes:
                runtime_hashes[executable] = sha256(Path(executable).read_bytes()).hexdigest()
            if runtime_hashes[executable] != check['executable_sha256']:
                raise ValueError('Required check runtime changed; retained plan obligations remain')
    return {(row['identity'], row['generation']) for row in pinned}

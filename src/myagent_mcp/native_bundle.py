"""Verify a bounded native file set together using the existing frozen checks."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile


def _copy_git(command, log_directory, *, timeout=30):
    """Never lend Git the MCP protocol stdin; bound the entire child tree."""
    options = ({'creationflags': subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP}
               if os.name == 'nt' else {'start_new_session': True})
    # A descendant retaining a PIPE can make communicate() hang after killing
    # its parent. File output plus wait() keeps timeout recovery bounded.
    with tempfile.TemporaryFile(dir=log_directory) as output:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output, stderr=output,
            env={**os.environ, 'GIT_TERMINAL_PROMPT': '0', 'GIT_OPTIONAL_LOCKS': '0'}, **options)
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            if os.name == 'nt':
                subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                               stdin=subprocess.DEVNULL, capture_output=True, timeout=10)
            else:
                import signal
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.wait(timeout=10)
            raise ValueError('Native verification Git copy timed out; child tree stopped') from exc
        if process.returncode:
            output.seek(0, 2)
            output.seek(max(0, output.tell() - 4000))
            raise ValueError('Native verification Git copy failed: ' + output.read().decode('utf-8', errors='replace'))

from .native_candidate import candidate_edits


MAX_BUNDLE_CANDIDATE_BYTES = 512_000


def source_paths(engine, paths):
    from .test_verification import _test_apparatus
    if (not isinstance(paths, (list, tuple)) or not 2 <= len(paths) <= 8
            or any(not isinstance(path, str) for path in paths)
            or len(set(paths)) != len(paths)):
        raise ValueError('A native file set needs 2 to 8 distinct production paths')
    result = []
    for path in paths:
        relative, _ = engine.workspace.require_readable(path)
        if relative != path or _test_apparatus(path):
            raise ValueError('Native file sets require canonical production paths outside test apparatus')
        result.append(path)
    return result


def _attempt(engine, reference, snapshot, status=None, *, generation=None):
    """A failed/newer attempt invalidates a previously saved success."""
    with engine.store.transaction() as connection:
        connection.execute('''CREATE TABLE IF NOT EXISTS mcp_native_bundle_attempts (
            reference TEXT PRIMARY KEY, snapshot TEXT NOT NULL, status TEXT NOT NULL,
            generation INTEGER NOT NULL)''')
        if status is not None:
            if generation is None:
                connection.execute('''INSERT INTO mcp_native_bundle_attempts VALUES (?,?,?,1)
                    ON CONFLICT(reference) DO UPDATE SET snapshot=excluded.snapshot,
                    status=excluded.status,generation=generation+1''', (reference, snapshot, status))
            else:
                updated = connection.execute('''UPDATE mcp_native_bundle_attempts SET snapshot=?,status=?
                    WHERE reference=? AND generation=?''', (snapshot, status, reference, generation))
                if updated.rowcount != 1:
                    raise ValueError('A newer native file-set verification superseded this attempt')
            connection.execute('''DELETE FROM mcp_native_bundle_attempts WHERE reference NOT IN
                (SELECT reference FROM mcp_required_plans)''')
        row = connection.execute('SELECT snapshot,status,generation FROM mcp_native_bundle_attempts WHERE reference=?',
                                 (reference,)).fetchone()
    return tuple(row) if row else None


def _existing_obligations(engine, paths, context, snapshot):
    from .candidate_delivery import apply_patch_review_gate
    from .contract_verification import _candidate_history_binding, _snapshot, _storage
    history_file = _storage(engine, 'candidate-check-history.json')
    if history_file.exists():
        if history_file.stat().st_size > 2_000_000:
            raise ValueError('Candidate history exceeds budget')
        history = json.loads(history_file.read_text(encoding='utf-8'))
        if _candidate_history_binding(history.get('binding', {})) == _candidate_history_binding(context):
            if history.get('overflow') or any(
                    row['path'] in paths and (row['last_status'] != 'passed'
                    or row['last_checked_candidate'] != snapshot)
                    for row in history['batches'].values()):
                raise ValueError('Existing candidate checks remain unresolved for this file set; cannot bypass them')
    receipt = {**context, 'source_manifest': _snapshot(engine.workspace),
               'candidate_snapshot_sha256': snapshot}
    for path in paths:
        output = {'status': 'passed'}
        if apply_patch_review_gate(engine, receipt, (path, []), output):
            raise ValueError('An existing patch review obligation blocks native file-set delivery')


def verify_bundle(engine, files, plan, reference, context, *, timeout_seconds=30):
    """Check every file in one snapshot, never certify files in isolation."""
    from .candidate_delivery import _save_delivery
    from .contract_verification import _snapshot, _hash, _json, _storage, _git
    from .engine import Engine
    from .repair_checks import execute_retained_plans, RequiredCheckFailure, check_plan_fresh
    from .required_preview import _context
    paths = source_paths(engine, list(files))
    if _context(engine) != context:
        raise ValueError('Native file-set context changed before verification')
    check_plan_fresh(plan['binding'])
    original = _snapshot(engine.workspace)
    expected = dict(original)
    members = []
    total_bytes = 0
    for path in paths:
        _, absolute = engine.workspace.require_readable(path)
        source = absolute.read_bytes()
        candidate = files[path]
        if (not isinstance(candidate, bytes) or len(source) > 1024 * 1024
                or len(candidate) > 1024 * 1024 or sha256(source).hexdigest() != original.get(path)):
            raise ValueError('Native file-set source changed or a member exceeds 1 MiB')
        total_bytes += len(candidate)
        if total_bytes > MAX_BUNDLE_CANDIDATE_BYTES:
            raise ValueError(f'Native file-set delivery exceeds {MAX_BUNDLE_CANDIDATE_BYTES} candidate bytes')
        candidate.decode('utf-8')
        expected[path] = sha256(candidate).hexdigest()
        if candidate != source:
            members.append({'path': path, 'source_sha256': original[path],
                            'candidate_file_sha256': expected[path],
                            'edits': candidate_edits(source, candidate, path)})
    if not members:
        raise ValueError('Native file set contains no changes')
    snapshot = _hash(_json(expected).encode())
    generation = _attempt(engine, reference, snapshot, 'incomplete')[2]
    from . import bundle_history
    bundle_history.register(engine, context, paths, plan)
    pinned_plans = bundle_history.plans(engine, context, paths)
    from .repair_checks import check_candidate_body_scope
    scope_reviews = []
    for entry in pinned_plans:
        check_plan_fresh(entry['plan']['binding'])
        scope = check_candidate_body_scope(engine, entry['plan'], files)
        if scope:
            scope_reviews.append({'plan_sha256': entry['plan']['binding']['sha256'], **scope})
    _existing_obligations(engine, paths, context, snapshot)
    storage = _storage(engine, 'bundle-checks')
    storage.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='run-', dir=storage, ignore_cleanup_errors=True) as directory:
        root = Path(directory)
        workspace = root / 'workspace'
        # Preserve the original HEAD assertions, including when current tests
        # differ from HEAD. No checkout/hooks or model command runs in this copy.
        _copy_git(['git', 'clone', '--shared', '--no-checkout', '--quiet', '--',
                   str(engine.workspace_root), str(workspace)], root)
        _copy_git(['git', '-C', str(workspace), 'reset', '--mixed', '--quiet', context['baseline_commit']], root)
        if _snapshot(engine.workspace, workspace, node_dependency_parent=engine.database.parent) != original:
            raise ValueError('Source changed while preparing the file-set verification copy')
        for path in paths:
            (workspace / path).write_bytes(files[path])
        isolated = Engine(workspace, root / 'state/index.sqlite', data_root=root / 'state',
                          task_file=engine.task_requirements.path if engine.task_requirements else None)
        try:
            if _snapshot(isolated.workspace) != expected:
                raise ValueError('Prepared file-set snapshot differs from captured candidate')
            if _git(isolated.workspace, 'rev-parse', 'HEAD').decode().strip() != context['baseline_commit']:
                raise ValueError('File-set checks lost the original HEAD')
            rows, _, _ = execute_retained_plans(isolated, pinned_plans, plan, timeout_seconds=timeout_seconds)
            if _snapshot(isolated.workspace) != expected:
                raise ValueError('File-set verification copy changed during execution')
        finally:
            isolated.close()
    for row in rows:
        if row.get('source_snapshot_sha256') != snapshot:
            row.update(status='incomplete', reason='check_did_not_verify_the_captured_file_set')
    if _context(engine) != context:
        raise ValueError('Source, task or environment changed during file-set checks')
    if any(row['status'] != 'passed' for row in rows):
        bundle_history.finish(engine, context, paths, pinned_plans, snapshot,
            'failed' if any(row['status'] == 'failed' for row in rows) else 'incomplete')
        _attempt(engine, reference, snapshot, 'failed' if any(row['status'] == 'failed' for row in rows) else 'incomplete',
                 generation=generation)
        raise RequiredCheckFailure(rows)
    _existing_obligations(engine, paths, context, snapshot)
    for entry in pinned_plans:
        check_plan_fresh(entry['plan']['binding'])
    runtimes = {check['executable']: check['executable_sha256']
                for entry in pinned_plans for check in entry['plan']['checks']}
    if any(sha256(Path(path).read_bytes()).hexdigest() != digest for path, digest in runtimes.items()):
        raise ValueError('Required check runtime changed during file-set checks')
    state = {'kind': 'native_file_set', 'binding': context, 'paths': paths, 'files': members,
             'candidate_snapshot_sha256': snapshot, 'required_preview': reference,
             'required_check_plan': plan['binding'], 'required_runtimes': runtimes,
             'replayed_plan_bindings': [entry['plan']['binding'] for entry in pinned_plans],
             'verification': {'status': 'passed', 'scope': 'fixed_checks_on_combined_native_file_set',
                              'exhaustive': False, 'required_checks': {'status': 'passed', 'checks': rows,
                                  'replayed_plans': len(pinned_plans) - 1},
                              'dependencies': 'Executable files pinned; scripts/configuration/dependencies not fingerprinted.'}}
    if scope_reviews:
        state['verification']['edit_scope'] = scope_reviews
    saved = _save_delivery(engine, deepcopy(state))
    if saved is None:
        raise ValueError('Native file-set delivery exceeds persistent storage budget')
    _attempt(engine, reference, snapshot, 'passed', generation=generation)
    bundle_history.finish(engine, context, paths, pinned_plans, snapshot, 'passed')
    return 'myagent://candidate/' + saved, read_bundle(engine, state)


def read_bundle(engine, state):
    from .contract_verification import _snapshot, _hash, _json, _edited_bytes
    from .repair_checks import check_plan_fresh
    from .required_preview import _context
    if _context(engine) != state['binding']:
        raise ValueError('Native file-set delivery is stale: source, task or environment changed')
    from . import bundle_history
    checked_plans = bundle_history.require_resolved(engine, state['binding'], state['paths'], state['candidate_snapshot_sha256'])
    check_plan_fresh(state['required_check_plan'])
    for binding in state.get('replayed_plan_bindings', []):
        check_plan_fresh(binding)
    attempt = _attempt(engine, state['required_preview'], state['candidate_snapshot_sha256'])
    if attempt is None or attempt[:2] != (
            state['candidate_snapshot_sha256'], 'passed'):
        raise ValueError('Native file-set delivery has a newer or unresolved verification attempt')
    for path, digest in state['required_runtimes'].items():
        if sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError('Native file-set delivery is stale: check runtime changed')
    expected = _snapshot(engine.workspace)
    members = []
    for member in state['files']:
        _, absolute = engine.workspace.require_readable(member['path'])
        source = absolute.read_bytes()
        if sha256(source).hexdigest() != member['source_sha256']:
            raise ValueError('Native file-set source changed')
        candidate = _edited_bytes(source, member['edits'])
        if sha256(candidate).hexdigest() != member['candidate_file_sha256']:
            raise ValueError('Native file-set delivery bytes differ from verified bytes')
        expected[member['path']] = member['candidate_file_sha256']
        members.append({**member, 'candidate_text': candidate.decode('utf-8'), 'encoding': 'utf-8'})
    if _hash(_json(expected).encode()) != state['candidate_snapshot_sha256']:
        raise ValueError('Native file-set delivery snapshot mismatch')
    _existing_obligations(engine, state['paths'], state['binding'], state['candidate_snapshot_sha256'])
    if _context(engine) != state['binding']:
        raise ValueError('Native file-set source changed while reading delivery')
    if _attempt(engine, state['required_preview'], state['candidate_snapshot_sha256']) != attempt:
        raise ValueError('Native file-set verification changed while reading delivery')
    if bundle_history.require_resolved(engine, state['binding'], state['paths'], state['candidate_snapshot_sha256']) != checked_plans:
        raise ValueError('Native file-set check obligations changed while reading delivery')
    return {key: state[key] for key in ('kind', 'paths', 'candidate_snapshot_sha256', 'verification')} | {
        'files': members, 'applied': False, 'source_check': 'current workspace matches verified original snapshot'}


def preview_bundle(engine, reference, state, edits, timeout_seconds):
    from .native_candidate import read_candidates
    from .repair_checks import RequiredCheckFailure
    if edits != [{'workspace_candidate': True}]:
        raise ValueError('Native file-set preview captures the prepared work copy; use workspace_candidate=true')
    _attempt(engine, reference, 'pending_capture', 'incomplete')
    files = read_candidates(engine, state['native_workspace'], state['native_paths'])
    output = {'path': state['path'], 'paths': state['native_paths'], 'applied': False,
              'scope': 'fixed_checks_on_combined_native_file_set', 'exhaustive': False,
              'candidate_origin': 'host_prepared_native_workspace'}
    from .nullable_access import candidate_nullable_accesses
    reviews = []
    changed = False
    for path, candidate in files.items():
        _, absolute = engine.workspace.require_readable(path)
        source = absolute.read_bytes()
        if source == candidate:
            continue
        changed = True
        review = candidate_nullable_accesses(source, candidate, path)
        if review:
            reviews.append(review)
    if not changed:
        from .required_preview import preview_unchanged_workspace
        return preview_unchanged_workspace(engine, reference, state, files, timeout_seconds)
    if reviews:
        output['candidate_nullable_accesses'] = {'files': reviews, 'executed': False, 'exhaustive': False}
    try:
        uri, checked = verify_bundle(engine, files, state['plan'], reference, state['context'],
                                     timeout_seconds=timeout_seconds)
    except RequiredCheckFailure as exc:
        output.update(status='failed' if any(row['status'] == 'failed' for row in exc.rows) else 'incomplete',
                      check_results=exc.rows)
    else:
        output.update(status='passed', candidate_snapshot_sha256=checked['candidate_snapshot_sha256'],
                      check_results=checked['verification']['required_checks']['checks'],
                      verified_candidate={'uri': uri, 'paths': checked['paths'],
                          'candidate_snapshot_sha256': checked['candidate_snapshot_sha256'],
                          'usage': 'Read this resource for the exact verified file set. Selected checks only.'})
    try:
        if read_candidates(engine, state['native_workspace'], state['native_paths']) != files:
            raise ValueError('Native file set changed during verification; rerun the complete fixed plan')
    except Exception:
        _attempt(engine, reference, 'capture_changed', 'incomplete')
        raise
    if output['status'] != 'passed':
        output['next_action'] = {'tool': 'preview_repair', 'arguments': {
            'replay_check': reference, 'path': state['path'], 'edits': [{'workspace_candidate': True}]},
            'instruction': 'Revise the permitted source files, then rerun this unchanged whole-plan action.'}
    return output

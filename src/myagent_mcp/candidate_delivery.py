"""On-demand, byte-exact delivery of a candidate whose selected checks passed."""
from __future__ import annotations

import json
from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
import re
import stat
import sqlite3
import tempfile

from myagent.storage import ensure_safe_storage_path


MAX_SAVED_DELIVERIES = 8
MAX_SAVED_BYTES = 2_000_000
MAX_DELIVERY_BYTES = 256_000


def _hash(value: bytes) -> str:
    return sha256(value).hexdigest()


def apply_patch_review_gate(engine, receipt, proposal, result):
    """Require reviewed critical obligations on the exact candidate bytes."""
    baseline = receipt.get('baseline_commit')
    path = proposal[0] if proposal else receipt.get('path')
    with engine.task_lock:
        gate = engine.patch_review_gates.get(baseline)
        if not gate or gate.get('status') != 'blocked':
            return False
        expected_source = gate.get('source_hashes', {}).get(path)
        observed_source = receipt.get('source_manifest', {}).get(path)
        if not expected_source:
            return False
        if observed_source != expected_source:
            result.pop('verified_candidate', None)
            if result.get('status') == 'passed':
                result['status'] = 'unverified'
            result['repair_blocked'] = True
            result['reason'] = 'patch_review_source_changed'
            result['delivery_gate'] = {'status': 'blocked', 'reason': 'review_source_mismatch'}
            result['next_action'] = {
                'tool': 'review_patch_contract', 'changed_paths': [path],
                'instruction': 'Source changed since contract review. Review the current source before delivery.',
            }
            return True

        # A snapshot hash is not a candidate-file identity. Delivery obligations
        # must be joined only by the exact edited file bytes.
        candidate_hash = receipt.get('candidate_file_sha256')
        if not candidate_hash:
            result.pop('verified_candidate', None)
            if result.get('status') == 'passed':
                result['status'] = 'unverified'
            result['repair_blocked'] = True
            result['reason'] = 'patch_review_candidate_identity_required'
            result['delivery_gate'] = {
                'status': 'blocked',
                'reason': 'candidate_file_identity_missing',
                'required_test_selectors': gate.get('required_test_selectors', []),
                'interpretation': 'A snapshot or workspace receipt cannot satisfy a candidate delivery gate. '
                                  'Run verification with the exact proposed_edit so candidate_file_sha256 is present.',
            }
            result['next_action'] = {
                'tool': 'verify_tests',
                'test_selectors': gate.get('required_test_selectors', []),
                'arguments_to_supply': ['python', 'proposed_edit'],
                'mode': 'compatibility',
                'instruction': 'Submit the exact proposed_edit; workspace or snapshot-only receipts cannot be delivered.',
            }
            return True
        # Identical file bytes in a different task or surrounding snapshot do
        # not establish the same behavior. Keep those receipts separate too.
        identity = json.dumps([path, candidate_hash, *(
            receipt.get(key) for key in ('workspace', 'source_snapshot_sha256',
                                        'task_binding', 'environment_sha256', 'executable_sha256')
        )], sort_keys=True)
        evidence = gate.setdefault('candidate_evidence', {}).setdefault(identity, {
            'behavior_passed': False, 'test_status': {},
        })
        if receipt.get('protocol') == 'myagent-contract-verification-v1':
            if receipt.get('mode') == 'compare_head' and result.get('status') == 'passed':
                evidence['behavior_passed'] = True
        elif receipt.get('protocol') == 'myagent-test-verification-v1':
            required = gate.get('required_test_selectors', [])
            selected = set(receipt.get('test_selectors', []))
            observed = {row.get('test_selector'): row.get('status', 'unverified')
                        for row in receipt.get('checks', [])}
            for selector in required:
                if selector in selected:
                    evidence['test_status'][selector] = observed.get(selector, 'unverified')

        required = gate.get('required_test_selectors', [])
        tests_passed = bool(required) and all(
            evidence['test_status'].get(selector) == 'passed' for selector in required
        )
        behavior_passed = (not gate.get('behavior_must_also_pass') or evidence['behavior_passed'])
        gate['candidate_status'] = {
            'candidate_file_sha256': candidate_hash,
            'tests_passed': tests_passed,
            'behavior_passed': evidence['behavior_passed'],
        }
        if tests_passed and behavior_passed:
            # The review gate remains active for later candidate bytes. Only
            # this exact candidate is cleared; never globally unlock the
            # workspace after one candidate passes.
            gate['last_candidate_status'] = {
                'candidate_file_sha256': candidate_hash,
                'status': 'open',
            }
            return False

        missing_tests = [selector for selector in required
                         if evidence['test_status'].get(selector) != 'passed']
        result.pop('verified_candidate', None)
        if result.get('status') == 'passed':
            result['status'] = 'unverified'
            result['reason'] = 'patch_review_delivery_gate_pending'
        result['repair_blocked'] = True
        result['delivery_gate'] = {
            'status': 'blocked',
            'reason': 'required_original_tests_pending' if missing_tests else 'behavior_comparison_pending',
            'candidate_file_sha256': candidate_hash,
            'required_test_selectors': required,
            'required_test_status': {selector: evidence['test_status'].get(selector, 'not_run')
                                     for selector in required},
            'behavior_status': 'passed' if evidence['behavior_passed'] else 'not_run',
            'interpretation': 'The candidate is not deliverable until the required original tests and behavior comparison '
                              'pass on these exact candidate bytes.',
        }
        if missing_tests:
            result['next_action'] = {
                'tool': 'verify_tests', 'test_selectors': missing_tests,
                'arguments_to_supply': ['python', 'proposed_edit'],
                'mode': 'compatibility',
                'instruction': 'Run the required original assertions against this exact candidate. '
                               'Preserve the proposed edit and do not weaken test expectations.',
            }
        else:
            result['next_action'] = {
                'tool': 'verify_behavior', 'mode': 'compare_head',
                'arguments_to_supply': ['command', 'probe_source', 'proposed_edit'],
                'instruction': 'Compare the critical boundary behavior against HEAD on this exact candidate; '
                               'the original tests passed but do not replace this behavior check.',
            }
        return True


def _save_delivery(engine, state):
    """Reuse the existing transaction/connection; retain bounded replay data only."""
    from .contract_verification import _hash, _json
    payload = _json(state).encode('utf8')
    if len(payload) > MAX_DELIVERY_BYTES:
        return None
    reference = 'delivery2.' + _hash(payload)
    with engine.store.transaction() as connection:
        connection.execute('''CREATE TABLE IF NOT EXISTS mcp_candidate_deliveries (
            sequence INTEGER PRIMARY KEY AUTOINCREMENT,
            reference TEXT NOT NULL UNIQUE,
            payload BLOB NOT NULL
        )''')
        connection.execute('DELETE FROM mcp_candidate_deliveries WHERE reference = ?', (reference,))
        connection.execute('INSERT INTO mcp_candidate_deliveries(reference, payload) VALUES (?, ?)',
                           (reference, payload))
        retained, total = 0, 0
        for row in connection.execute('SELECT reference, length(payload) AS bytes FROM '
                                      'mcp_candidate_deliveries ORDER BY sequence DESC').fetchall():
            if retained < MAX_SAVED_DELIVERIES and total + row['bytes'] <= MAX_SAVED_BYTES:
                retained += 1
                total += row['bytes']
            else:
                connection.execute('DELETE FROM mcp_candidate_deliveries WHERE reference = ?', (row['reference'],))
    return reference


def _saved_delivery(engine, reference):
    from .contract_verification import _hash
    try:
        with engine.task_lock:
            row = engine.store._connection.execute(
                'SELECT CASE WHEN length(payload) <= ? THEN payload END AS payload '
                'FROM mcp_candidate_deliveries WHERE reference = ?',
                (MAX_DELIVERY_BYTES, reference)).fetchone()
    except sqlite3.OperationalError as exc:
        raise ValueError('Saved candidate delivery is unavailable in this server storage') from exc
    if row is None:
        raise ValueError('Saved candidate delivery was evicted or belongs to another server storage')
    payload = row['payload']
    if not isinstance(payload, bytes) or 'delivery2.' + _hash(payload) != reference:
        raise ValueError('Saved candidate delivery is corrupt or exceeds its size budget')
    return json.loads(payload)


def attach_delivery(engine, receipt, proposal, result):
    if result.get('status') != 'passed':
        return
    if apply_patch_review_gate(engine, receipt, proposal, result):
        return
    from .contract_verification import _hash, _json, _candidate_history_binding
    path, edits = proposal
    source_hash = receipt['source_manifest'][path]
    file_hash = receipt.get('candidate_file_sha256', receipt['candidate_sha256'])
    snapshot_hash = receipt.get('candidate_snapshot_sha256', receipt['candidate_sha256'])
    binding = {key:receipt.get(key) for key in (
        'workspace','baseline_commit','task_binding','source_snapshot_sha256',
        'environment_sha256','executable_sha256')}
    summary = {'status':'passed', 'scope':result['scope'], 'exhaustive':False,
               'runtime_dependencies':'not_fingerprinted; selected observations only'}
    if result.get('node_execution'):
        summary['node_execution'] = result['node_execution']
    if receipt.get('generated_version'):
        summary['generated_version'] = receipt['generated_version']
    if receipt.get('protocol') == 'myagent-test-verification-v1':
        summary['test_mode'] = receipt.get('mode', 'compatibility')
        for key in ('wrapper_identity','mapping_checks','input_state_checks'):
            if key in receipt:
                summary[key] = receipt[key]
        if receipt.get('pickle_state_checks'):
            summary['pickle_state_checks'] = receipt['pickle_state_checks']
        if receipt.get('exception_checks'):
            summary['exception_checks'] = receipt['exception_checks']
        if receipt.get('restore_checks'):
            summary['restore_checks'] = receipt['restore_checks']
        if receipt.get('baseline_mode_transition'):
            summary['baseline_mode_transition'] = receipt['baseline_mode_transition']
        if receipt.get('changed_callable_execution'):
            summary['changed_callable_execution'] = receipt['changed_callable_execution']
    for key in ('observations_checked','checks_executed'):
        if key in result:
            summary[key] = result[key]
    if 'checks' in result:
        summary['tests'] = [{key:row[key] for key in
            ('test_selector','status','collected','baseline_summary','current_summary','transition_summary',
             'verification_scope','executed_count','baseline_exclusion_count','baseline_exclusions',
             'baseline_exclusions_truncated','baseline_exclusions_sha256','exclusions_preserved',
             'newly_unexecuted_count') if key in row} for row in result['checks']]
    if result.get('pending_checks_replayed'):
        summary['replayed_batches'] = [{key:row[key] for key in
            ('reference','status','submitted_check_status','checks_executed','observations_checked') if key in row}
            for row in result['pending_checks_replayed']['batches']]
    state = {'path':path, 'edits':edits, 'source_sha256':source_hash,
             'candidate_file_sha256':file_hash, 'candidate_snapshot_sha256':snapshot_hash,
             'binding':binding, 'history_identity':_hash(_json(_candidate_history_binding(binding)).encode()),
             'command':receipt['command'], 'verification':summary}
    reference = engine.issue_continuation_token(state, prefix='delivery1.')
    try:
        saved = _save_delivery(engine, state)
        retention_reason = 'record_size_budget' if saved is None else None
    except (OSError, sqlite3.Error):
        # A cache write must not erase a completed execution result. The original
        # process-local delivery remains available with its real lifetime.
        saved, retention_reason = None, 'storage_unavailable'
    result['verified_candidate'] = {
        'uri':f'myagent://candidate/{saved or reference}', 'mime_type':'application/json', 'path':path,
        'candidate_file_sha256':file_hash,
        **({'retention':'bounded_persistent_cache', 'max_retained':MAX_SAVED_DELIVERIES,
            'session_uri':f'myagent://candidate/{reference}'} if saved else
           {'retention':'session', 'retention_reason':retention_reason,
            'expires_in_seconds':engine.continuation_ttl_seconds}),
        'usage':'Read this resource for exact candidate text, edits and verification scope. The client can use '
                'these bytes directly; do not reconstruct them from the final model summary. '
                + ('Survives restart with the same server storage while retained; may be evicted. '
                   if saved else 'Process-local, expires or may be evicted. ')
                + 'Reading rechecks source, task, runtime and outstanding failures without executing tests or applying the edit.'}


def read_delivery(engine, reference):
    from .contract_verification import (_edited_bytes, _git, _hash, _history_environment_hash,
                                       _json, _snapshot, _storage, _candidate_history_binding)
    if not isinstance(reference,str) or not re.fullmatch(r'delivery(?:1\.[a-f0-9]{32}|2\.[a-f0-9]{64})', reference):
        raise ValueError('Invalid candidate delivery reference')
    state = (_saved_delivery(engine, reference) if reference.startswith('delivery2.') else
             engine.get_continuation_token(reference))
    if state is None:
        raise ValueError('Candidate delivery expired or belongs to another server; verify again')
    if state.get('kind') == 'native_file_set':
        from .native_bundle import read_bundle
        return read_bundle(engine, state)
    task = engine.task_requirements
    if task:
        task.fresh()
    binding = state['binding']
    _, file = engine.workspace.require_readable(state['path'])
    with file.open('rb') as stream:
        source = stream.read(1024 * 1024 + 1)
    if len(source)>1024*1024 or _hash(source)!=state['source_sha256']:
        raise ValueError('Candidate delivery is stale: source changed')
    candidate = _edited_bytes(source, state['edits'], path=state['path'], runtime=engine.index.tree_sitter)
    if _hash(candidate)!=state['candidate_file_sha256']:
        raise ValueError('Candidate delivery bytes differ from the verified candidate')
    current = {'workspace':str(engine.workspace_root),
        'baseline_commit':_git(engine.workspace,'rev-parse','--verify','HEAD').decode().strip(),
        'task_binding':task.binding() if task else None,
        'source_snapshot_sha256':_hash(_json(_snapshot(engine.workspace)).encode()),
        'environment_sha256':_history_environment_hash(),
        'executable_sha256':_hash(Path(state['command'][0]).read_bytes())}
    if current!=binding:
        raise ValueError('Candidate delivery is stale: source, task or runtime changed')
    if os.environ.get('MYAGENT_PROBE_ENV_JSON'):
        from .test_verification import _version_input
        _version_input(engine.workspace,current['baseline_commit'])
    from . import bundle_history
    checked_plans = bundle_history.require_resolved(engine, _candidate_history_binding(current),
        [state['path']], state['candidate_snapshot_sha256'])
    if state.get('required_check_plan'):
        from .repair_checks import check_plan_fresh
        check_plan_fresh(state['required_check_plan'])
    for pin in state.get('required_check_runtimes',[]):
        executable = Path(pin['executable'])
        if (not executable.is_file() or
                {**current,'executable_sha256':_hash(executable.read_bytes())} != pin['binding']):
            raise ValueError('Candidate delivery is stale: a required check runtime changed')
    history_file = _storage(engine,'candidate-check-history.json')
    if history_file.exists():
        if history_file.stat().st_size>2_000_000:
            raise ValueError('Candidate history exceeds budget')
        history = json.loads(history_file.read_text(encoding='utf8'))
        # Compare source/task/environment bindings, including pre-upgrade
        # records. Compiler checks and runtime checks share failure obligations.
        if _candidate_history_binding(history.get('binding', {})) == _candidate_history_binding(binding) and (
            history.get('overflow') or any(row['path']==state['path'] and
                (row['last_status']!='passed' or row['last_checked_candidate']!=state['candidate_snapshot_sha256'])
                for row in history['batches'].values())):
            raise ValueError('Candidate now has unresolved checks; replay them before delivery')
    if bundle_history.require_resolved(engine, _candidate_history_binding(current),
            [state['path']], state['candidate_snapshot_sha256']) != checked_plans:
        raise ValueError('Candidate check plan obligations changed while reading delivery')
    return {key:state[key] for key in ('path','edits','source_sha256','candidate_file_sha256',
        'candidate_snapshot_sha256','verification')} | {
            'candidate_text':candidate.decode('utf8'), 'encoding':'utf-8', 'applied':False,
            'source_check':'current workspace matches the verified source snapshot'}


class ApplyRecoveryError(ValueError):
    """Some originals need manual recovery; never discard their backups."""

    def __init__(self, cause, recovery, manifest):
        super().__init__(f'Apply failed: {cause}; original backups retained at {manifest}')
        self.details = {'rollback_complete': False, 'recovery': recovery, 'manifest': str(manifest)}


@contextmanager
def _apply_lock(engine):
    # Workspace-scoped, even when separate servers use different databases.
    # Closing the handle releases the OS lock, including on process exit.
    root = engine.workspace_root
    lock_path = ensure_safe_storage_path(root / '.agent' / 'candidate-apply.lock', root, root)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a+b') as lock:
        try:
            if os.name == 'nt':
                import msvcrt
                if lock.tell() == 0:
                    lock.write(b'0')
                    lock.flush()
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError('Another candidate apply is in progress for this workspace') from exc
        try:
            yield lock_path.parent
        finally:
            if os.name == 'nt':
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _apply_target(engine, path):
    # Check lexical components before resolve() can hide links/reparse points.
    target = ensure_safe_storage_path(engine.workspace_root / path,
                                      engine.workspace_root, engine.workspace_root)
    _, writable = engine.workspace.require_writable(path)
    if writable != target or not stat.S_ISREG(target.lstat().st_mode):
        raise ValueError(f'Candidate apply requires a regular source file: {path}')
    return target


def _stage_bytes(path, content, mode):
    with path.open('xb') as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    path.chmod(mode)


def apply_delivery(engine, reference):
    """Revalidate and replace each file atomically, with recoverable rollback.

    The advisory lock serializes myagent writers, not external editors. Hash
    checks narrow editor races; portable filesystems offer no atomic multi-file
    transaction or compare-and-swap with unrelated writers.
    """
    if isinstance(reference, str):
        reference = reference.removeprefix('myagent://candidate/')
    with _apply_lock(engine) as storage:
        return _apply_delivery_locked(engine, reference, storage)


def _apply_delivery_locked(engine, reference, storage):
    artifact = read_delivery(engine, reference)
    if artifact.get('applied'):
        raise ValueError('Candidate delivery was already applied')
    if artifact.get('kind') == 'native_file_set':
        rows = artifact.get('files')
        if not isinstance(rows, list) or not rows:
            raise ValueError('Verified native delivery contains no files')
        candidates = []
        for row in rows:
            path = row.get('path')
            if not isinstance(path, str) or not isinstance(row.get('candidate_text'), str):
                raise ValueError('Verified native delivery contains an invalid file')
            target = _apply_target(engine, path)
            candidates.append((path, target, row['source_sha256'],
                               row['candidate_file_sha256'], row['candidate_text'].encode('utf-8')))
    else:
        path = artifact.get('path')
        if not isinstance(path, str):
            raise ValueError('Verified candidate has no source path')
        target = _apply_target(engine, path)
        candidates = [(path, target, artifact['source_sha256'], artifact['candidate_file_sha256'],
                       artifact['candidate_text'].encode('utf-8'))]
    if len({path for path, *_ in candidates}) != len(candidates):
        raise ValueError('Verified delivery contains duplicate paths')
    sources = []
    for path, target, source_hash, candidate_hash, candidate in candidates:
        source = target.read_bytes()
        if _hash(source) != source_hash:
            raise ValueError(f'Candidate delivery is stale before apply: {path}')
        if _hash(candidate) != candidate_hash:
            raise ValueError(f'Candidate delivery bytes differ before apply: {path}')
        if target.stat().st_dev != storage.stat().st_dev:
            raise ValueError(f'Candidate source must share the apply storage volume: {path}')
        sources.append((source, stat.S_IMODE(target.stat().st_mode)))
    # Protected, same-volume storage does not pollute the source snapshot.
    stage = Path(tempfile.mkdtemp(prefix='candidate-apply-', dir=storage))
    temporary, backups, replaced, retained = [], [], [], set()
    manifest = stage / 'recovery.json'
    try:
        for index, ((_, _, _, _, candidate), (source, mode)) in enumerate(zip(candidates, sources)):
            temporary.append(stage / f'{index}.candidate')
            backups.append(stage / f'{index}.original')
            _stage_bytes(temporary[-1], candidate, mode)
            _stage_bytes(backups[-1], source, mode)
        _stage_bytes(manifest, json.dumps({'reference': reference, 'files': [
            {'path': path, 'source_sha256': source_hash, 'candidate_file_sha256': candidate_hash,
             'backup': str(backup)}
            for (path, _, source_hash, candidate_hash, _), backup in zip(candidates, backups)
        ]}, ensure_ascii=False).encode('utf-8'), 0o600)
        # Recheck the whole binding after staging, including other source
        # files, task, runtime and unresolved check obligations.
        if read_delivery(engine, reference) != artifact:
            raise ValueError('Candidate delivery is stale after staging')
        for index, ((path, target, source_hash, candidate_hash, _), replacement) in enumerate(
                zip(candidates, temporary)):
            if (_apply_target(engine, path) != target or _hash(target.read_bytes()) != source_hash
                    or stat.S_IMODE(target.stat().st_mode) != sources[index][1]):
                raise ValueError(f'Candidate delivery is stale immediately before apply: {path}')
            os.replace(replacement, target)
            replaced.append(index)
            if _hash(target.read_bytes()) != candidate_hash:
                raise ValueError('Applied candidate hash mismatch')
        for path, target, _, candidate_hash, _ in candidates:
            if _apply_target(engine, path) != target or _hash(target.read_bytes()) != candidate_hash:
                raise ValueError(f'Applied candidate changed before completion: {path}')
    except BaseException as cause:
        recovery = []
        for index in reversed(replaced):
            path, target, source_hash, candidate_hash, _ = candidates[index]
            backup = backups[index]
            try:
                if _apply_target(engine, path) != target:
                    raise ValueError('Source path changed during apply')
                current = _hash(target.read_bytes())
                if current != source_hash:
                    if current != candidate_hash or stat.S_IMODE(target.stat().st_mode) != sources[index][1]:
                        raise ValueError('Source changed after replacement; preserving current editor bytes')
                    restore = stage / f'{index}.restore'
                    temporary.append(restore)
                    _stage_bytes(restore, backup.read_bytes(), sources[index][1])
                    if (_apply_target(engine, path) != target or _hash(target.read_bytes()) != candidate_hash
                            or stat.S_IMODE(target.stat().st_mode) != sources[index][1]):
                        raise ValueError('Source changed while preparing rollback; preserving current editor bytes')
                    os.replace(restore, target)
                    if _hash(target.read_bytes()) != source_hash:
                        raise ValueError('Restored source hash mismatch')
            except Exception as exc:
                retained.add(backup)
                recovery.append({'path': path, 'backup': str(backup), 'source_sha256': source_hash,
                                 'reason': str(exc)})
        if recovery:
            retained.add(manifest)
            raise ApplyRecoveryError(cause, recovery, manifest) from cause
        raise
    finally:
        for file in [*temporary, *backups, manifest]:
            if file in retained:
                continue
            try:
                file.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            stage.rmdir()
        except OSError:
            pass
    return {
        'applied': True,
        'paths': [path for path, *_ in candidates],
        'candidate_file_sha256': {path: digest for path, _, _, digest, _ in candidates},
        'verification': artifact['verification'],
        'source_check': 'full binding rechecked after staging; each source hash rechecked before replacement',
        'write_scope': 'per-file atomic replacement; not an atomic multi-file transaction',
    }

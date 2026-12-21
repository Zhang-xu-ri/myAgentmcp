"""Bounded, unverified drafts retained for the original fixed checks."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sqlite3

from .required_preview import _context, _encode, load_required_state

MAX_DRAFT_BYTES = 512_000
MAX_PAYLOAD_BYTES = 3_200_000
MAX_DRAFTS = 16


def _fresh(engine, state):
    from .repair_checks import check_plan_fresh
    if _context(engine) != state['context']:
        raise ValueError('Recovery is stale: source, HEAD, task or check environment changed')
    check_plan_fresh(state['plan']['binding'])
    for check in state['plan']['checks']:
        if sha256(Path(check['executable']).read_bytes()).hexdigest() != check['executable_sha256']:
            raise ValueError('Recovery check executable changed')


def retain_draft(engine, required_reference):
    """Capture only allowed current bytes after the client process has ended."""
    from .native_candidate import read_candidates
    state = load_required_state(engine, required_reference)
    _fresh(engine, state)
    if 'native_workspace' not in state:
        raise ValueError('Recovery requires a host-prepared native workspace')
    paths = state.get('native_paths', [state['path']])
    candidates = read_candidates(engine, state['native_workspace'], paths)
    if sum(map(len, candidates.values())) > MAX_DRAFT_BYTES:
        raise ValueError('Recovery draft exceeds 512000 bytes')
    if all(sha256(raw).hexdigest() == engine.workspace.hash_file(path) for path, raw in candidates.items()):
        return None
    reference = _store_draft(engine, state, {'required_reference': required_reference,
        'files': {path: raw.decode('utf8') for path, raw in candidates.items()}})
    return {'status': 'unverified', 'recovery_reference': reference,
            'files': [{'path': path, 'sha256': sha256(raw).hexdigest(), 'bytes': len(raw)}
                      for path, raw in candidates.items()],
            'applied': False, 'verification_required': True}


def retain_pending_edit(engine, required_reference, state, artifact, pending):
    # Retain only the bounded edits, not another copy of the entire source file.
    session = os.environ.get('MYAGENT_FIXED_SESSION') if state.get('single_plan') else None
    return _store_draft(engine, state, {'required_reference': required_reference,
        'edits': artifact['edits'], 'candidate_file_sha256': artifact['candidate_file_sha256'],
        **({'session':session} if session and re.fullmatch('[a-f0-9]{32}',session) else {}),
        'pending_check': pending})


def begin_fixed_preview(engine, required_reference):
    """Invalidate an earlier receipt before even validating the next request."""
    session = os.environ.get('MYAGENT_FIXED_SESSION', '')
    if not re.fullmatch('[a-f0-9]{32}', session):
        return None
    with engine.store.transaction() as db:
        db.execute('''CREATE TABLE IF NOT EXISTS mcp_fixed_previews (
            attempt INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT UNIQUE NOT NULL,
            required_reference TEXT NOT NULL, result BLOB)''')
        attempt = db.execute('INSERT OR REPLACE INTO mcp_fixed_previews(session,required_reference) VALUES (?,?)',
                             (session,required_reference)).lastrowid
        db.execute('DELETE FROM mcp_fixed_previews WHERE attempt <= ?', (attempt - 32,))
    return attempt


def finish_fixed_preview(engine, attempt, response):
    data = response.get('data') or {}
    status = data.get('status')
    summary = {'status':'rejected'}
    if not response.get('error') and status in ('passed', 'failed', 'incomplete'):
        summary = {'status':status, 'candidate_file_sha256':data['candidate_file_sha256']}
        if status == 'passed':
            summary['uri'] = data['verified_candidate']['uri']
        else:
            labels = []
            for row in data.get('check_results', []):
                if row['status'] == 'passed':
                    continue
                ids = [row['id'], *row.get('failed_ids', [])]
                if (comparison := row.get('exception_checks')) and comparison.get('status')=='failed':
                    ids.append('exception_checks')
                    ids.extend('exception_checks.'+key for key in comparison.get('mismatched_fields', []))
                ids.extend(d.get('id') for d in row.get('differences', [])
                           if d.get('matches_declared_change') is not True)
                labels.extend(k for k in ids if isinstance(k,str) and re.fullmatch('[a-zA-Z0-9_.-]{1,80}',k))
                if row.get('recovery_reference'):
                    summary['recovery_reference'] = row['recovery_reference']
            summary['check_issues'] = list(dict.fromkeys(labels))[:12]
    # A slower earlier call cannot overwrite a later failure or unfinished attempt.
    with engine.store.transaction() as db:
        db.execute('UPDATE mcp_fixed_previews SET result=? WHERE attempt=?', (_encode(summary),attempt))


def fixed_timeout(engine, required_reference, session):
    """Recover only a complete receipt from this turn. The host must still rerun its plan."""
    with engine.task_lock:
        db = engine.store._connection
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='mcp_fixed_previews'").fetchone():
            return {'status':'no_preview_recorded'}
        row = db.execute('SELECT result FROM mcp_fixed_previews WHERE session=? AND required_reference=? '
                         'AND (result IS NULL OR length(result)<=2048)', (session,required_reference)).fetchone()
    if not row:
        return {'status':'no_preview_recorded'}
    if row[0] is None:
        return {'status':'preview_unfinished'}
    saved = json.loads(row[0])
    if saved.get('status') == 'passed':
        return {'status':'passed', 'uri':saved['uri'], 'candidate_file_sha256':saved['candidate_file_sha256']}
    if saved.get('recovery_reference'):
        draft = pending_handoff(engine, required_reference, session)
        if draft and all(draft[k] == saved[k] for k in ('candidate_file_sha256','recovery_reference')):
            return draft
    issues = [k for k in saved.get('check_issues', []) if re.fullmatch('[a-zA-Z0-9_.-]{1,80}',k)]
    if saved.get('status') in ('failed','incomplete'):
        return {'status':saved['status'], 'check_issues':issues[:12],
                'next':'Review the indicated checks and rerun the same plan on the revised candidate.'}
    return {'status':'preview_rejected'}


def pending_handoff(engine, required_reference, session):
    """Expose only the pending references from this host's fixed client turn."""
    if not session or not re.fullmatch('[a-f0-9]{32}', session):
        return None
    # Fixed edits are capped at 64,000 encoded bytes. Skip unrelated native file drafts.
    try:
        with engine.task_lock:
            row = engine.store._connection.execute(
                'SELECT reference,payload FROM mcp_repair_drafts WHERE length(payload)<=96000 '
                'AND instr(payload,?)>0 ORDER BY sequence DESC LIMIT 1', (_encode({'session':session})[1:-1],)
            ).fetchone()
    except sqlite3.Error:
        return None
    if not row:
        return None
    reference, raw = row
    if not isinstance(raw, bytes) or 'recovery1.' + sha256(raw).hexdigest() != reference:
        return None
    try:
        saved = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    if (not isinstance(saved, dict) or saved.get('session') != session
            or saved.get('required_reference') != required_reference
            or not re.fullmatch(r'candidate1\.[a-f0-9]{64}\.[a-f0-9]{64}', str(saved.get('pending_check')))
            or not re.fullmatch('[a-f0-9]{64}', str(saved.get('candidate_file_sha256')))):
        return None
    try:
        state = load_required_state(engine, required_reference)
        if not state.get('single_plan'):
            return None
        _fresh(engine, state)
    except (KeyError, ValueError, OSError, sqlite3.Error):
        return None
    return {'status':'unverified', 'reason':'host_review_required', 'applied':False,
            'candidate_file_sha256':saved['candidate_file_sha256'], 'recovery_reference':reference,
            'replay_check':saved['pending_check'],
            'next':'Review the saved batch before using recover-repair with --recovery-ref and --replay-check.'}


def _store_draft(engine, state, value):
    payload = _encode(value)
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise ValueError('Recovery payload exceeds storage budget')
    _fresh(engine, state)
    reference = 'recovery1.' + sha256(payload).hexdigest()
    with engine.store.transaction() as connection:
        connection.execute('''CREATE TABLE IF NOT EXISTS mcp_repair_drafts (
            sequence INTEGER PRIMARY KEY AUTOINCREMENT,
            reference TEXT NOT NULL UNIQUE, payload BLOB NOT NULL)''')
        connection.execute('INSERT OR IGNORE INTO mcp_repair_drafts(reference,payload) VALUES (?,?)',
                           (reference, payload))
        connection.execute('''DELETE FROM mcp_repair_drafts WHERE reference NOT IN
            (SELECT reference FROM mcp_repair_drafts ORDER BY sequence DESC LIMIT ?)''', (MAX_DRAFTS,))
    return reference


def recover_draft(engine, reference, *, timeout_seconds=30, replay_check=None):
    """Re-execute the saved complete plan; a draft is never a passing receipt."""
    from .candidate_delivery import read_delivery
    from .native_candidate import candidate_edits
    from .repair_checks import RequiredCheckFailure
    from .required_preview import preview_required_checks
    if (isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (float, int))
            or not math.isfinite(timeout_seconds) or not 0.1 <= timeout_seconds <= 30):
        raise ValueError('timeout_seconds must be between 0.1 and 30')
    if not isinstance(reference, str) or not re.fullmatch(r'recovery1\.[0-9a-f]{64}', reference):
        raise ValueError('Invalid recovery reference')
    try:
        with engine.task_lock:
            row = engine.store._connection.execute(
                'SELECT CASE WHEN length(payload)<=? THEN payload END FROM mcp_repair_drafts WHERE reference=?',
                (MAX_PAYLOAD_BYTES, reference)).fetchone()
    except sqlite3.OperationalError as exc:
        raise ValueError('Recovery draft unavailable in this server storage') from exc
    raw = row[0] if row else None
    if not isinstance(raw, bytes) or 'recovery1.' + sha256(raw).hexdigest() != reference:
        raise ValueError('Recovery draft expired or corrupt')
    saved = json.loads(raw)
    required = saved['required_reference']
    state = load_required_state(engine, required)
    _fresh(engine, state)
    paths = state.get('native_paths', [state['path']])
    if replay_check is not None and replay_check != saved.get('pending_check'):
        raise ValueError('Only the pending check bound to this draft can be authorized')
    if 'edits' in saved:
        from .contract_verification import _edited_bytes, _validate_edits, verify_behavior
        path, = paths
        _, absolute = engine.workspace.require_readable(path)
        edits = saved['edits']
        _validate_edits(path, edits)
        candidate = _edited_bytes(absolute.read_bytes(), edits, path=path, runtime=engine.index.tree_sitter)
        if sha256(candidate).hexdigest() != saved['candidate_file_sha256']:
            raise ValueError('Recovered edits differ from checked candidate bytes')
        candidates = {path: candidate}
        if replay_check is not None:
            replay = verify_behavior(engine, replay_check=replay_check, timeout_seconds=timeout_seconds,
                                     proposed_edit={'path': path, 'edits': edits})
            if replay.get('candidate_file_sha256') != saved['candidate_file_sha256']:
                raise ValueError('History did not verify these candidate bytes')
            if replay.get('submitted_check_status', replay['status']) != 'passed':
                raise RequiredCheckFailure([{'id':'history', 'reference':replay_check,
                    **{k:replay[k] for k in ('status','reason','differences','failed_ids','checks') if k in replay}}])
            _fresh(engine, state)
    else:
        if list(saved['files']) != sorted(paths):
            raise ValueError('Recovery file set differs from original host plan')
        candidates = {path: saved['files'][path].encode('utf8') for path in paths}
        if sum(map(len, candidates.values())) > MAX_DRAFT_BYTES:
            raise ValueError('Recovery draft exceeds storage budget')
    if len(paths) > 1:
        from .native_bundle import verify_bundle
        uri, artifact = verify_bundle(engine, candidates, state['plan'], required,
                                      state['context'], timeout_seconds=timeout_seconds)
    else:
        path = paths[0]
        if 'edits' not in saved:
            _, absolute = engine.workspace.require_readable(path)
            edits = candidate_edits(absolute.read_bytes(), candidates[path], path)
        result = preview_required_checks(engine, required, path, edits, timeout_seconds)
        if result['status'] != 'passed':
            raise RequiredCheckFailure(result['check_results'])
        uri = result['verified_candidate']['uri']
        artifact = read_delivery(engine, uri.rsplit('/', 1)[-1])
    _fresh(engine, state)
    delivered = ({row['path']: row['candidate_text'].encode('utf8') for row in artifact['files']}
                 if len(paths) > 1 else {paths[0]: artifact['candidate_text'].encode('utf8')})
    if any(delivered.get(path, (engine.workspace_root/path).read_bytes()) != data
           for path, data in candidates.items()):
        raise ValueError('Recovered delivery differs from retained draft')
    return {'candidate_uri': uri, **artifact, 'recovered_from': reference,
            'task_complete': 'not_established_by_selected_checks'}

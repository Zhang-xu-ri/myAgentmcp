"""Execute caller-selected pinned checks on one candidate, without model handoffs."""
from copy import deepcopy
import math
from pathlib import Path
import re
import shutil
import sqlite3
import time


def preview_group(engine, references, path, edits, timeout_seconds, include_check_inputs):
    from .contract_verification import preview_repair, _resolve_checked_proposal, _probe_environment
    from .candidate_revision import revision_state, resolve_revision
    if (not 2 <= len(references) <= 4 or any(not isinstance(ref, str) or not re.fullmatch(
            r'(?:check1\.[a-f0-9]{32}|candidate1\.[a-f0-9]{32}|candidate1\.[a-f0-9]{64}\.[a-f0-9]{64})',ref)
            for ref in references) or len(set(references)) != len(references)):
        raise ValueError('A check group needs 2–4 distinct check1/candidate1 references from original saved checks')
    if (isinstance(timeout_seconds,bool) or not isinstance(timeout_seconds,(int,float))
            or not math.isfinite(timeout_seconds) or not 0.1 <= timeout_seconds <= 30):
        raise ValueError('timeout_seconds must be between 0.1 and 30 per command')
    deadline = time.monotonic() + min(60.0,2*timeout_seconds)
    proposal = _resolve_checked_proposal(engine, {'path':path,'edits':edits})
    if isinstance(edits, list) and len(edits)==1 and isinstance(edits[0],dict) and 'candidate_revision' in edits[0]:
        saved = revision_state(engine,edits[0]['candidate_revision'],path)
        proposal = resolve_revision(engine,saved['replay_check'],proposal)
    rows, results, runtime_pins = [], [], []
    for reference in references:
        remaining = deadline-time.monotonic()
        if remaining < 0.2:
            rows.append({'reference':reference,'status':'incomplete','selected_check_status':'incomplete',
                         'reason':'group_time_budget_exhausted','executed':False})
            continue
        result = preview_repair(engine,reference,path,proposal['edits'],min(timeout_seconds,remaining/2),
                                include_check_inputs=include_check_inputs,replay_pending=False)
        results.append(result)
        row = {key:deepcopy(result[key]) for key in (
            'status','submitted_check_status','reason','candidate_file_sha256','candidate_snapshot_sha256',
            'candidate_sha256','observations_checked','checks_executed','differences','candidate_diagnostics',
            'execution_failures','failed_ids','scope','replayed_check','saved_check_inputs') if key in result}
        row['reference'] = reference
        row['selected_check_status'] = result.get('submitted_check_status',result['status'])
        rows.append(row)
        prepared = result.get('prepared_check',{}).get('arguments',{}).get('replay_check')
        saved = engine.get_continuation_token(prepared) if prepared else None
        if saved:
            arguments = saved['entry']['arguments']
            executable = arguments.get('python') if saved['entry']['tool']=='verify_tests' else arguments['command'][0]
            executable = shutil.which(executable,path=_probe_environment().get('PATH'))
            runtime_pins.append({'binding':saved['binding'],'executable':str(Path(executable).resolve()) if executable else ''})
    hashes = {row.get('candidate_file_sha256') for row in rows}
    snapshots = {row.get('candidate_snapshot_sha256',row.get('candidate_sha256')) for row in rows}
    same = len(hashes)==len(snapshots)==1 and None not in hashes and None not in snapshots
    statuses = [row['selected_check_status'] for row in rows]
    status = 'failed' if 'failed' in statuses else 'incomplete'
    all_passed = same and all(status=='passed' for status in statuses) and len(runtime_pins)==len(rows)
    # A prior selected batch may have been incomplete only because a later
    # selected batch still had a recorded failure. The final history gate must
    # also be clear; unrelated unresolved failures cannot disappear here.
    last = results[-1] if results else {}
    if all_passed and last.get('status')=='passed' and last.get('verified_candidate'):
        status = 'passed'
    output = {'status':status,'scope':'selected_check_group_on_exact_candidate','path':path,
              'exhaustive':False,'check_results':rows,'selected_checks':len(rows),
              'same_candidate':same,'applied':False,
              'budget':'All commands share twice timeout_seconds, at most 60s; snapshot/setup overhead may overrun. Unexecuted checks are incomplete.'}
    if same:
        output['candidate_file_sha256'] = next(iter(hashes))
        output['candidate_snapshot_sha256'] = next(iter(snapshots))
    arguments = {'replay_check':list(references),'path':path,'edits':deepcopy(proposal['edits'])}
    if status!='passed':
        output['next_action'] = {'tool':'preview_repair','arguments':arguments,
            'instruction':'Repair the failing check_results; keep this entire replay_check list. Edits target the unchanged workspace. All selected checks rerun on the same candidate.'}
        for result in results:
            if result.get('revise_candidate'):
                output['revise_candidate'] = deepcopy(result['revise_candidate'])
                output['revise_candidate']['arguments']['replay_check'] = list(references)
                output['inspect_candidate'] = deepcopy(result['inspect_candidate'])
                break
        return output
    from .candidate_delivery import _saved_delivery, _save_delivery, read_delivery
    descriptor = last['verified_candidate']
    reference = descriptor['uri'].rsplit('/',1)[-1]
    read_delivery(engine,reference)  # Freshness and shared history gate, no execution.
    state = deepcopy(_saved_delivery(engine,reference) if reference.startswith('delivery2.') else engine.get_continuation_token(reference))
    state['required_check_runtimes'] = runtime_pins
    state['verification']['check_group'] = [{key:row[key] for key in (
        'reference','selected_check_status','candidate_file_sha256','observations_checked','checks_executed') if key in row} for row in rows]
    local = engine.issue_continuation_token(state,prefix='delivery1.')
    try:
        persistent = _save_delivery(engine,state)
    except (OSError,sqlite3.Error):
        persistent = None
    output['verified_candidate'] = {'uri':f'myagent://candidate/{persistent or local}',
        'path':path,'candidate_file_sha256':output['candidate_file_sha256'],
        'retention':'bounded_persistent_cache' if persistent else 'session',
        'usage':'Exact candidate checked by every listed batch; read before applying. Scope is limited to those checks.'}
    output['prepared_check'] = {'tool':'preview_repair',
        'arguments':{'replay_check':list(references),'path':path},
        'instruction':'Add edits against the unchanged workspace. Keep the complete list to rerun every original check.'}
    return output

"""Bounded failed workspace comparisons, separate from the latest batch verdict."""
from __future__ import annotations

import hashlib
import json

MAX_BATCHES = 8


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def binding(receipt):
    return {key: receipt.get(key) for key in ('workspace', 'baseline_commit', 'task_binding')}


def retain(previous, receipt):
    """Only the same probe/spec/runtime passing can resolve its recorded failure."""
    context = binding(receipt)
    if previous.get('binding') != context:
        previous = {'binding': context, 'batches': {}, 'overflow': False}
    history = {**previous, 'batches': dict(previous['batches'])}
    if receipt.get('mode') not in {'compare_head', 'command_exit'}:
        return history
    identity = {key: receipt.get(key) for key in
                ('probe_sha256', 'spec_sha256', 'command', 'probe_suffix',
                 'executable_sha256', 'environment_sha256')}
    key = _digest(identity)
    if receipt.get('status') == 'passed':
        history['batches'].pop(key, None)
    elif receipt.get('status') == 'failed':
        if key not in history['batches'] and len(history['batches']) >= MAX_BATCHES:
            history['overflow'] = True
        else:
            failures = [row['id'] for row in receipt.get('differences', [])
                        if row.get('matches_declared_change') is False]
            history['batches'][key] = {**identity, 'observed_run_id': receipt['run_id'],
                'observed_source_sha256': receipt.get('source_snapshot_sha256'),
                'failed_ids': failures[:8], 'failed_ids_omitted': max(0, len(failures) - 8)}
    # Stale/incomplete/requirements executions never resolve an older failure.
    return history


def summary(history, receipt, *, fresh=True):
    if history.get('binding') != binding(receipt):
        return None
    batches = history.get('batches', {})
    if not batches and not history.get('overflow'):
        return None
    rows = []
    for key, entry in list(batches.items())[:4]:
        same_source = (fresh and bool(receipt.get('source_snapshot_sha256'))
                       and entry.get('observed_source_sha256') == receipt['source_snapshot_sha256'])
        same_runtime = (fresh and all(entry.get(k) == receipt.get(k) for k in
                                     ('command', 'executable_sha256', 'environment_sha256')))
        rows.append({'check_identity': key, **{k: entry[k] for k in
            ('observed_run_id', 'probe_sha256', 'spec_sha256', 'failed_ids', 'failed_ids_omitted')},
            'observation_scope': 'current_execution' if same_source and same_runtime
                and entry['observed_run_id'] == receipt.get('run_id') else
                'earlier_execution_same_source_and_runtime' if same_source and same_runtime else
                'historical_requires_recheck'})
    return {'status': 'unresolved_recorded_comparisons', 'pending_batches': len(batches),
        'overflow': bool(history.get('overflow')), 'items': rows, 'omitted_batches': len(batches) - len(rows),
        'all_checks_passed': False, 'task_completion': 'not_established_by_this_history',
        'instruction': 'The latest batch verdict covers only its probe and expectations. A different passing '
            'probe or requirements check does not resolve these recorded failures. Rerun the original '
            'probe/spec/runtime after repair; only its passing execution resolves that batch. Historical '
            'failures are not proof of a current defect or of task-aligned expectations. If an old assertion '
            'exceeds the original task, report that scope conflict explicitly; do not claim all checks passed '
            'or change production code just to satisfy it. External dependencies remain unverified.'}

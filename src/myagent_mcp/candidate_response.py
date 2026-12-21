"""Compact candidate replies without losing the original observation packet."""
from copy import deepcopy
import json
import re


def retain_check_inputs(engine, tool, arguments, binding, path):
    """Expose the saved apparatus without forcing it into every model prompt."""
    state = {'tool': tool, 'arguments': arguments, 'binding': binding, 'path': path}
    if len(json.dumps(state, ensure_ascii=False, separators=(',', ':')).encode('utf8')) > 64_000:
        return None
    reference = engine.issue_continuation_token(state, prefix='inputs1.')
    return {'uri': f'myagent://verification/inputs/{reference}',
            'expires_in_seconds': engine.continuation_ttl_seconds,
            'usage': 'Read the original saved command, probe/selectors and expectations when needed. '
                     'The replay reference already retains these inputs; do not resend or rewrite them. '
                     'This is a recorded check definition, not verification of current code.'}


def read_check_inputs(engine, reference):
    if not isinstance(reference, str) or not re.fullmatch(r'inputs1\.[a-f0-9]{32}', reference):
        raise ValueError('Invalid saved check inputs reference')
    state = engine.get_continuation_token(reference)
    if state is None:
        raise ValueError('Saved check inputs expired or belong to another server')
    return {**state, 'checks_executed_on_read': False, 'freshness_rechecked': False,
            'interpretation': 'Recorded check inputs at execution time, including their original binding. '
                              'Reading neither executes the check nor proves that its expectations are correct. '
                              'Replay validates source, task and runtime before executing again.'}


def candidate_repair_action(envelope, engine=None):
    """Expose the existing pinned replay through the smaller edit-only tool."""
    data = envelope.get('data')
    if envelope.get('error') or not isinstance(data, dict):
        return envelope
    action = data.get('next_action') or {}
    arguments = action.get('arguments') or {}
    reference = arguments.get('replay_check')
    proposal = arguments.get('proposed_edit')
    if (action.get('tool') != 'verify_behavior' or not isinstance(reference, str)
            or not reference.startswith('candidate1.') or not isinstance(proposal, dict)
            or set(proposal) != {'path', 'edits'} or set(arguments) != {'replay_check', 'proposed_edit'}):
        return envelope
    revised_data = dict(data)
    if engine is not None and re.fullmatch(r'candidate1\.[a-f0-9]{64}\.[a-f0-9]{64}', reference):
        original_reference = reference
        reference = engine.issue_continuation_token({'candidate_replay_reference': reference}, prefix='candidate1.')
        revision = data.get('revise_candidate') or {}
        if revision.get('arguments', {}).get('replay_check') == original_reference:
            revised_data['revise_candidate'] = {**revision,
                'arguments': {**revision['arguments'], 'replay_check': reference}}
        revised_data['replay_reference_lifetime'] = {
            'expires_in_seconds': engine.continuation_ttl_seconds,
            'scope': 'Short reference for the exact saved check; process-local and may be evicted. '
                     'Replay still validates the complete source, task and runtime binding.'}
    return {**envelope, 'data':{**revised_data, 'next_action':{
        **action, 'tool':'preview_repair',
        'arguments':{'replay_check':reference, **proposal},
        'instruction':action.get('instruction', '').replace('proposed_edit (or checked_proposal)', 'edits')
            + ' Ordinary edits target the unchanged workspace, not the previous candidate. '
              'For incremental changes to that candidate, copy revise_candidate.arguments and fill changes. '
              'Use preview_repair with only this reference, path and revised edits; no probe or command.'}}}


def compact_candidate_response(engine, envelope):
    data = envelope.get('data')
    if (envelope.get('error') or not isinstance(data, dict)
            or not (data.get('candidate_sha256') or data.get('candidate_file_sha256'))
            or data.get('scope') not in {'proposed_edits_only','proposed_edits_vs_head','selected_check_group_on_exact_candidate'}):
        return envelope
    encoded = json.dumps(envelope,ensure_ascii=False,separators=(',',':'))
    if len(encoded.encode('utf8')) > 256_000:
        return envelope  # Do not drop evidence which cannot be retained within the cache budget.
    result = deepcopy(data)
    deferred = []
    action = data.get('next_action') or {}
    revision = data.get('revise_candidate') or {}
    original_args = action.get('arguments') or {}
    revision_args = revision.get('arguments') or {}
    # A retained revision already identifies the exact submitted bytes. Do not
    # echo the complete function merely to invite a small correction. Preserve
    # the original workspace edits in the recorded reply for clients needing them.
    changes = revision_args.get('edits')
    if (data.get('status') == 'failed'
            and action.get('tool') == revision.get('tool') == 'preview_repair'
            and isinstance(original_args.get('replay_check'), (str,list))
            and original_args.get('replay_check') == revision_args.get('replay_check')
            and original_args.get('path') == revision_args.get('path')
            and isinstance(changes, list) and len(changes) == 1
            and isinstance(changes[0], dict) and set(changes[0]) == {'candidate_revision', 'changes'}
            and isinstance(changes[0]['candidate_revision'], str)
            and re.fullmatch(r'revision1\.[a-f0-9]{32}', changes[0]['candidate_revision'])
            and changes[0]['changes'] == []
            and isinstance(original_args.get('edits'), list)
            and len(json.dumps(original_args['edits'], ensure_ascii=False).encode('utf8')) > 2000):
        result['next_action'] = {**revision,
            'instruction':'Fill edits[0].changes with exact {before,after} replacements in the retained candidate. '
                          'Do not submit the empty changes template. Reuse the supplied candidate source; '
                          'if the relevant text is missing, call inspect_candidate. This replays the original '
                          'checks unchanged. Full workspace-relative edits remain in verification_details.'}
        deferred.append('next_action.arguments.edits[workspace-relative]')
    main_passed = data.get('status')=='passed' or data.get('submitted_check_status')=='passed'
    if main_passed:
        for key in ('public_fixture','public_predicates','candidate_input_coverage','candidate_order_checks'):
            if key in result:
                result.pop(key)
                deferred.append(key)
        if data.get('candidate_input_coverage'):
            coverage = data['candidate_input_coverage']
            result['coverage_summary'] = {key:deepcopy(coverage[key]) for key in
                ('status','exhaustive','runtime_observed','omitted_calls','sites_truncated','groups_omitted')
                if key in coverage}
            result['coverage_summary'].update(groups_shown_in_details=len(coverage.get('groups',[])),
                interpretation='Sampled input combinations only; passing checks are not complete coverage. '
                               'Read verification_details for unobserved combinations.')
        if data.get('candidate_order_checks'):
            result['source_review_pending'] = {
                'executed':False,'exhaustive':False,
                'instruction':'Lexical branch-order inspection cues are in verification_details; '
                              'a passed check does not resolve those cues.'}

    def passing_rows(packet, prefix):
        rows = packet.get('differences')
        if not isinstance(rows,list):
            return
        passed = [row for row in rows if row.get('matches_declared_change') is True and not row.get('error')]
        diagnostics = packet.get('candidate_diagnostics')
        if isinstance(diagnostics, dict) and isinstance(diagnostics.get('items'), list):
            # Only defer diagnostics with an explicit passing observation in
            # this batch. Missing/truncated observations are not passes, and
            # selected controls still help explain a failure.
            protected = {row.get('id') for row in rows if row not in passed}
            protected.update(packet.get('failed_ids', []))
            protected.update(row.get('id') for row in packet.get('passing_controls', []))
            protected.update(row.get('control_id') for row in
                             packet.get('related_passing_controls', {}).get('pairs', []))
            protected.update(row.get('id') for row in diagnostics['items']
                             if row.get('observation_status') in {'failed', 'unverified'})
            eligible = ({row['id'] for row in passed} |
                        {row['id'] for row in diagnostics['items']
                         if row.get('observation_status') == 'passed'}) - protected
            moved = [row for row in diagnostics['items'] if row.get('id') in eligible]
            if moved:
                diagnostics['items'] = [row for row in diagnostics['items'] if row.get('id') not in eligible]
                diagnostics['passing_items_in'] = 'verification_details'
                diagnostics['deferred_passing_ids'] = list(dict.fromkeys(row['id'] for row in moved))
                deferred.append(prefix+'candidate_diagnostics.items[passed]')
        if passed:
            packet['differences'] = [row for row in rows if not (
                row.get('matches_declared_change') is True and not row.get('error'))]
            packet['passing_observation_ids'] = [row['id'] for row in passed]
            packet['passing_values_in'] = 'verification_details'
            deferred.append(prefix+'differences[passed].values')

    passing_rows(result,'')
    for index,batch in enumerate(result.get('pending_checks_replayed',{}).get('batches',[])):
        passing_rows(batch,f'pending_checks_replayed.batches[{index}].')
    for index,batch in enumerate(result.get('check_results',[])):
        # A failed/partial group still needs every diagnostic from its failed
        # batches. Only proven passes on this exact candidate can defer detail.
        if (batch.get('selected_check_status')=='passed'
                and batch.get('candidate_file_sha256')==data.get('candidate_file_sha256')
                and not batch.get('execution_failures')
                and not batch.get('failed_ids')
                and not any(row.get('matches_declared_change') is False or row.get('error')
                            for row in batch.get('differences',[]))):
            passing_rows(batch,f'check_results[{index}].')
            for key in ('saved_check_inputs','replayed_check'):
                if key in batch:
                    batch.pop(key)
                    deferred.append(f'check_results[{index}].{key}')
    if not deferred:
        return envelope
    result['verification_details'] = {
        'uri':'myagent://verification/candidate/evidence1.'+'0'*32,
        'expires_in_seconds':engine.continuation_ttl_seconds,
        'deferred_fields':deferred,
        'usage':'Read this resource for the original tool reply without executing code again. '
                'It is a recorded observation, not a fresh verification or a deliverable candidate. '
                'Failure details, statuses, hashes and delivery/finalization actions remain in this reply.'}
    projected = {**envelope,'data':result}
    # Account for the extra native resource-link block as well as its JSON entry.
    # A tiny response should not become larger just to move one passing value.
    if len(json.dumps(projected,ensure_ascii=False,separators=(',',':')).encode('utf8'))+400 >= len(encoded.encode('utf8')):
        return envelope
    reference = engine.issue_continuation_token({'envelope':envelope},prefix='evidence1.')
    result['verification_details']['uri']=f'myagent://verification/candidate/{reference}'
    return {**envelope,'data':result}


def read_candidate_evidence(engine, reference):
    if not isinstance(reference,str) or not re.fullmatch(r'evidence1\.[a-f0-9]{32}',reference):
        raise ValueError('Invalid candidate evidence reference')
    state=engine.get_continuation_token(reference)
    if state is None:
        raise ValueError('Candidate evidence expired or belongs to another server')
    return {'recorded_tool_response':state['envelope'],'checks_executed_on_read':False,
            'freshness_rechecked':False,
            'interpretation':'Original recorded tool reply. Its hashes identify the checked source/candidate; '
                             'reading does not establish that the workspace still matches.'}

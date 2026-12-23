"""Translate witnessed source changes and test assertions into bounded checks."""
from __future__ import annotations


def investigation_verification(data, workspace):
    """Turn a unique implementation and witnessed assertions into an opt-in check.

    Do not run Git, pytest or repository code during a source investigation. The
    verifier, not this plan, resolves HEAD and witnesses actual target execution.
    """
    from myagent.path_classification import is_test_path

    review = data['before_edit']
    if not data.get('next_read') or review.get('needs_location'):
        return
    entry = data['locations'][0]
    if (entry['kind'] != 'entry_candidate' or data.get('top_score_ties') != 1
            or review.get('check_implementation') not in (None, entry['source_id'])):
        return
    source = data['sources'][entry['source_id']]
    path, symbol = source['file_path'], entry['symbol']
    if (not path.endswith('.py') or is_test_path(path) or len(symbol) > 500 or len(path) > 500
            or not all(part.isidentifier() for part in symbol.split('.'))):
        return
    selectors = {}
    for row in data['baseline_candidates']:
        selector = row.get('test_selector')
        if (row['kind'] not in {'direct_test_assertion', 'exception_check_candidate'}
                or not selector or row.get('symbol') != symbol or not row.get('import_source_id')
                or len(selector) > 600 or selector.startswith('-')):
            continue
        test = data['sources'][row['source_id']]
        if selector.partition('::')[0] == test['file_path'] and is_test_path(test['file_path']):
            selectors.setdefault(selector, row['source_id'])
    target = {'path': path, 'symbol': symbol}
    arguments = {'target': target, 'mode': 'compatibility'}
    if selectors:
        arguments['test_selectors'] = list(selectors)[:6]
    plan = {
        'status': 'not_run', 'target_source_id': entry['source_id'],
        'selection': 'current_assertion_candidates' if selectors else 'discover_in_head',
        'assertion_source_ids': list(selectors.values())[:6],
        'omitted_selectors': max(0, len(selectors) - 6),
        'requires': ['execution_permission', 'git_root_with_head', 'external_task_python'],
        'scope': 'Original HEAD tests only. A pass does not verify new behavior or unselected callers.',
    }
    if not (workspace.root / '.git').exists():
        plan.update(status='needs_git_root')
    else:
        plan['next_action'] = {'tool': 'verify_tests', 'arguments': arguments, 'supply': ['python']}
        if not source.get('range_truncated') and not entry.get('body_cut'):
            plan['draft'] = {'path': path, 'edits': [{'symbol': symbol, 'source_sha256': source['file_hash']}]}
            plan['draft_usage'] = ('Before writing: add the complete indented body to edits[0], pass draft as '
                                   'proposed_edit. Keep unchanged branches and docstring.')
            if continuation := entry.get('fallthrough'):
                line = continuation['continuation_line']
                plan['local_edit'] = {
                    'path': path, 'edits': [{'insert_before_line': line, 'source_sha256': source['file_hash']}],
                }
                plan['local_edit_usage'] = (
                    'For a new case after the existing guards, fill edits[0].insert with only the new indented '
                    'branch and pass local_edit as proposed_edit. The original fallback is retained automatically. '
                    'Use only if no required checks or effects are bypassed.')
    data['verification_plan'] = plan


def _accepted_changes(requirements):
    """Join observed existing-value changes with exact host clauses, not verdicts."""
    from .prose import executed_change_text
    checks = {row['id']: row for row in requirements.get('requirement_checks', [])}
    sources = requirements.get('requirement_sources', {})
    rows, clauses, used = [], {}, 0
    def excluded_snapshots(change):
        return [target['check_id'] for target in change.get('snapshot_scope', {}).get('targets', [])
                if target.get('recorded_result') == 'passed'
                and target.get('scope') == 'field_outside_selected_snapshot'
                and not target.get('field_in_selected_target_before')
                and not target.get('field_in_selected_target_after')]
    changes = requirements.get('predicate_observations', {}).get('changes', [])[:8]
    for change in sorted(changes, key=lambda row: not bool(excluded_snapshots(row))):
        source = sources.get(change.get('check_id'), {})
        if (change.get('predicate_result') != 'passed' or change.get('before', {}).get('status') != 'value'
                or not source.get('claim_id') or not source.get('quote') or not source.get('file_path')):
            continue
        fact = executed_change_text(change, change.get('observed_call'))
        check = checks.get(change['check_id'])
        if not fact or not check:
            continue
        key = source['claim_id']
        cost = len(fact) + len(check['expression'][:240]) + (len(source['quote']) if key not in clauses else 0)
        if used + cost > 8000:
            continue  # Never truncate a clause's conditions to fit the display.
        clauses[key] = {k: source[k] for k in ('claim_id', 'file_path', 'line', 'end_line', 'quote', 'file_hash') if k in source}
        rows.append({'check_id': change['check_id'], 'requirement_claim_id': key,
            'predicate': check['expression'][:240],
            'predicate_truncated': bool(check.get('expression_truncated')) or len(check['expression']) > 240,
            'observed_behavior': fact,
            **({'snapshot_checks_not_covering_field': excluded_snapshots(change),
                'snapshot_scope_note': 'These listed passed object/array snapshots did not contain this field '
                    'before or after the action. Other checks are unclassified; the task determines whether it must remain.'}
               if excluded_snapshots(change) else {})})
        used += cost
    return rows, list(clauses.values())


def execution_verification_plan(receipt):
    """Reuse observed checks for immediate feedback; no source scan or execution."""
    if (receipt.get('mode') != 'requirements' or receipt.get('status') != 'passed'
            or not receipt.get('task_check_evidence') or receipt.get('next_action')):
        return None
    plan = patch_verification_plan({'requirements_verification': receipt})
    action = plan['next_action']
    if not action.get('tool'):
        return None
    return {'status': 'unverified', 'submitted_check_status': 'passed',
        'scope': 'current requirements receipt only; no patch-scope, original-test or compatibility review',
        'task_completion': 'not_established', 'next_action': action, 'exhaustive': False}


def patch_verification_plan(review: dict) -> dict:
    evidence = review.get('test_evidence', {})
    candidates = (review.get('baseline_test_evidence', {}).get('candidates', [])
                  + evidence.get('candidates', []))
    checks, seen, explanations = [], set(), []
    for removed in review.get('removed_contracts', []):
        for syntax in removed.get('constraint_syntax', []):
            parameter, owner = syntax['parameter'], syntax['owner']
            anchors = [anchor for anchor in evidence.get('query_anchors', [])
                       if anchor['file_path'] == removed['path'] and anchor['query_name'] in owner.split('.')]
            if not anchors:
                continue
            for candidate in candidates:
                selector = candidate.get('test_selector')
                if not selector or not any(anchor['query_name'] in candidate.get('matched_query_names', []) for anchor in anchors):
                    continue
                for assertion in candidate.get('assertions', []):
                    keys = [key for key in assertion['keys'] if key['key'] == parameter]
                    marker = (removed['path'], owner, parameter, selector)
                    if not keys or marker in seen or len(checks) >= 6:
                        continue
                    seen.add(marker)
                    key = keys[0]
                    production = f"{removed['path']}:{syntax['baseline_line']} (HEAD)"
                    test_location = f"{candidate['file_path']}:{assertion['line']}"
                    baseline = candidate.get('baseline_commit')
                    comparison = candidate.get('current_assertion_status', 'not_compared')
                    checks.append({
                        'id': f'V{len(checks) + 1}', 'status': 'unverified',
                        'reason': 'removed_parameter_appears_in_related_assertion',
                        'parameter': parameter, 'owner': owner,
                        'source_change': {'file_path': removed['path'], 'line': removed['line'],
                                          'baseline_line': syntax['baseline_line'], 'baseline_commit': review.get('baseline_commit')},
                        'assertion': {'claim_id': f'VA{len(checks) + 1}', 'claim_type': 'test_assertion_syntax',
                                      'file_path': candidate['file_path'], 'line': assertion['line'],
                                      'key_line': key['line'], 'observed_expression': assertion['observed_expression'],
                                      'snippet_id': candidate['snippet_id'],
                                      'snapshot': 'HEAD' if baseline else 'current', 'baseline_commit': baseline,
                                      'provenance': candidate.get('provenance', 'current-python-assert-syntax')},
                        'current_assertion_status': comparison,
                        'test_selector': selector,
                        'executed': False, 'coverage_proven': False,
                    })
                    label = ' (HEAD)' if baseline else ' (current)'
                    explanations.append(f"{production} removes {parameter!r} from {owner}; {test_location}{label} "
                            f"asserts {assertion['observed_expression']} with key {parameter!r} "
                            f"at {candidate['file_path']}:{key['line']}. Input probes alone do not check this assertion. "
                            f"Check {selector} against its original expectation with the task's interpreter/options. "
                            + ("The original assertion is absent from the current sample; a pass after editing the "
                               "expectation does not verify HEAD compatibility. " if comparison == 'not_observed_in_current_sample' else '')
                            + "Preserve the output contract unless the task calls for changing it; otherwise report the output change explicitly.")
    selectors = list(dict.fromkeys(check['test_selector'] for check in checks))
    samples, sample_keys = [], set()
    for finding in review.get('blocking_findings', []):
        for probe in finding.get('probe_inputs', []):
            values = [(probe['input'], probe['input_type'])]
            if probe['input_type'] == 'int' and probe.get('numeric_constraint_satisfied'):
                number = probe['input']
                values.extend([(f'{number:+d}', 'str'), (f' {number} ', 'str'), (str(number), 'ascii_bytes')])
            for value, kind in values:
                marker = (kind, value)
                if marker in sample_keys or len(samples) >= 24:
                    continue
                sample_keys.add(marker)
                samples.append({'input': value, 'input_type': kind, 'expected': 'compare_HEAD',
                                'file_path': finding['path'], 'line': finding['line'],
                                'parameter': probe['parameter'], 'bound': probe['value_source']})
    behavior = review.get('behavioral_verification', {})
    behavior_check = {'tool': 'verify_behavior', 'receipt_status': behavior.get('status', 'not_run'),
        'unresolved_observation_ids': behavior.get('unresolved_observation_ids', [row['id'] for row in behavior.get('differences', [])
                                       if not row.get('matches_declared_change')]),
        'requested_input_samples': samples, 'sample_coverage': 'not_inferred_from_caller_defined_observation_ids',
        'instruction': 'Use the public repository entry point and the task runtime to compare acceptance and values against HEAD. '
            'A passed assertion does not cover these input samples. ascii_bytes means encode that text as ASCII. '
            'Only task-required error/output changes may be declared as expected_current (actual desired JSON); '
            'the tool observes the baseline automatically. '
            'Also examine signed strings, whitespace and bytes when validation order changes; this bounded list is not exhaustive.'}
    receipt = review.get('test_verification', {})
    fresh_workspace_tests = (receipt.get('status') in {'passed', 'failed'}
        and receipt.get('baseline_commit') == review.get('baseline_commit')
        and receipt.get('mode') == 'compatibility'
        and receipt.get('scope') == 'original_selected_pytest_tests')
    if fresh_workspace_tests:
        observed = {row['test_selector']: row for row in receipt.get('checks', [])}
        for check in checks:
            row = observed.get(check['test_selector'], {})
            if check['assertion']['snapshot'] == 'HEAD' and row.get('status') in {'passed', 'failed'}:
                check.update(status=row['status'], executed=True, run_id=receipt['run_id'])
    other = list(dict.fromkeys(candidate['test_selector'] for candidate in evidence.get('candidates', [])
                               if candidate.get('test_selector') and candidate['test_selector'] not in selectors))
    # Promote source-linked tests for critical findings to explicit execution
    # obligations; behavior probes cannot substitute for original assertions.
    required_test_selectors = []
    required_test_reasons = {}
    for finding in review.get('blocking_findings', []):
        parameter_names = {
            syntax.get('parameter') for contract in review.get('removed_contracts', [])
            if contract.get('path') == finding.get('path')
            for syntax in contract.get('constraint_syntax', []) if syntax.get('parameter')
        }
        parameter_names.update(probe.get('parameter') for probe in finding.get('probe_inputs', [])
                               if probe.get('parameter'))
        for candidate in candidates:
            selector = candidate.get('test_selector')
            if not selector:
                continue
            if selector not in required_test_selectors:
                required_test_selectors.append(selector)
            required_test_reasons.setdefault(selector, []).append({
                'finding': finding.get('code', 'blocking_finding'),
                'path': finding.get('path'), 'parameters': sorted(parameter_names),
                'evidence': 'bounded_source_related_test_candidate',
            })
    required_test_selectors = list(dict.fromkeys(required_test_selectors))[:8]
    selectors = list(dict.fromkeys([*selectors, *required_test_selectors]))
    # Services already recheck source/HEAD/runtime freshness. These receipts
    # describe the working tree, not an unapplied candidate. Advance the
    # workspace plan without relaxing the separate candidate delivery gate.
    workspace_test_status = {selector: 'unverified' for selector in selectors}
    if fresh_workspace_tests:
        for row in receipt.get('checks', []):
            if row.get('test_selector') in workspace_test_status:
                workspace_test_status[row['test_selector']] = row.get('status', 'unverified')
    pending_selectors = [selector for selector in selectors if workspace_test_status[selector] != 'passed']
    pending_required = [selector for selector in required_test_selectors if workspace_test_status[selector] != 'passed']
    # This review has no candidate-byte identity, so workspace/HEAD receipts
    # cannot satisfy candidate delivery obligations, even when they passed.
    required_test_status = {selector: 'not_run_on_candidate' for selector in required_test_selectors}
    required_tests_passed = False
    behavior_status = 'not_run_on_candidate'
    critical_unresolved = bool(review.get('blocking_findings'))
    delivery_gate = {
        'scope': 'unapplied_candidate',
        'status': 'blocked' if critical_unresolved else 'open',
        'reason': ('critical_original_test_failed' if 'failed' in required_test_status.values()
                   else 'critical_original_test_unverified' if not required_tests_passed and critical_unresolved
                   else 'critical_behavior_not_verified' if critical_unresolved
                   else 'no_unresolved_critical_original_test_obligation'),
        'repair_blocked': critical_unresolved,
        'required_tools': ([{'tool': 'verify_tests', 'test_selectors': required_test_selectors,
                             'mode': 'compatibility'}] if critical_unresolved and required_test_selectors else []),
        'required_test_selectors': required_test_selectors,
        'required_test_status': required_test_status,
        'required_test_reasons': required_test_reasons,
        'behavior_must_also_pass': bool(samples) or bool(review.get('blocking_findings')),
        'behavior_status': behavior_status,
        'workspace_test_receipt_status': receipt.get('status', 'not_run'),
        'interpretation': 'This gate applies to delivery of unapplied candidate bytes. Workspace passes do not clear it. '
                          'For the working tree follow next_action and workspace_tests; already fresh passed selectors need no rerun. '
                          'Candidates require their own original-test and behavior evidence.',
    }
    statuses = {check['status'] for check in checks}
    status = ('failed' if 'failed' in statuses else 'unverified' if 'unverified' in statuses else 'passed') if checks else 'no_direct_link_in_sample'
    assertion_status = status
    summary = (
        f"{len(checks)} source-linked assertion check(s): {status}. "
        + ' '.join(explanations[:2])
        if checks else 'No direct source-to-assertion key link was found in this bounded sample. This does not establish safety.'
    )
    if samples:
        summary = (f"Input behavior requires a separate comparison (latest receipt: {behavior_check['receipt_status']}). "
                   "Call verify_behavior for the requested typed samples; test success alone does not resolve input risk. " + summary)
    behavior_status = behavior.get('status', 'not_run')
    if behavior_status == 'failed':
        status = 'failed'
        summary = ('Executed behavior comparison still has unresolved differences: '
                   + ', '.join(behavior_check['unresolved_observation_ids'][:8])
                   + '. Resolve or explicitly report these differences; static syntax and passing tests do not clear them. ' + summary)
    elif behavior_status in {'stale', 'incomplete'}:
        status = 'failed' if assertion_status == 'failed' else 'unverified'
        summary = f'Behavior receipt is {behavior_status}; no current behavior pass is established. ' + summary
    elif samples and behavior_status == 'not_run' and status != 'failed':
        status = 'unverified'
    requirements = review.get('requirements_verification', {})
    requirements_check = {'tool': 'verify_behavior', 'mode': 'requirements',
        'receipt_status': requirements.get('status', 'not_run'),
        'unresolved_observation_ids': requirements.get('unresolved_observation_ids', []),
        'coverage': requirements.get('coverage', {'status': 'not_declared', 'instrumented': False}),
        'scope': 'caller_declared_requirements_only; no compatibility or exhaustive coverage claim'}
    if requirements_check['receipt_status'] == 'failed':
        status = 'failed'
        summary = ('Executed requirement checks failed: ' + ', '.join(requirements_check['unresolved_observation_ids'][:8])
                   + '. Correct the observed outputs or report unmet requirements. ' + summary)
    elif requirements_check['receipt_status'] in {'incomplete', 'stale'}:
        if status != 'failed':
            status = 'unverified'
        summary = f"Requirement receipt is {requirements_check['receipt_status']}; no current requirements pass is established. " + summary
        missing = requirements_check['coverage'].get('missing_combination_count', 0)
        if missing:
            summary = f'{missing} declared state combinations have no emitted observation; add probes before claiming completion. ' + summary
    elif requirements_check['receipt_status'] == 'passed':
        summary += (' Submitted predicates passed for the listed inputs. Whether they implement the quoted task '
                    'clauses is unverified; HEAD compatibility and completeness are separate.')
    changed = bool(review.get('changed_files') or review.get('changed_source_locations')
                   or review.get('removed_contracts') or review.get('added_contracts'))
    if changed and requirements_check['receipt_status'] == 'not_run':
        if status != 'failed':
            status = 'unverified'
        summary += (' Task requirements have not been executed here. Before claiming the repair is complete, '
                    'derive expected outputs from the task and existing contracts, then run requirements-mode probes. '
                    'Do not copy the current implementation into the expected values or change an expectation merely '
                    'because the probe failed. A broken HEAD and a passing smoke check are not the specification.')
    next_action = {
        'tool': 'verify_behavior', 'mode': 'requirements',
        'arguments_to_supply': ['command', 'probe_source', 'expected_current'],
        'preservation_checks': {
            'argument': 'expected_relations', 'replaces': 'expected_current entries for these IDs',
            'rule': {'relation': 'equal', 'requirement': 'Quote the relevant preservation clause from the task.'},
            'observation_value': {'before': 'copy selected values before the production call',
                                  'after': 'read the same values after the call'},
            'instruction': 'For preserved fields compare actual before/after values with equal. For append-only arrays use prefix. '
                           'Deep-copy objects/arrays before the call; a live alias is not a before snapshot. '
                           'Emit separate observations for fields that may change and fields that must remain unchanged.',
        },
        'alternative': 'Reuse spec_path when a probe/spec already exists; do not mix it with inline arguments.',
        'instruction': ('Translate each relevant task clause into an expected output before measuring current output. '
            'For stateful behavior include pre-existing versus absent state, enabled versus disabled options, '
            'and interacting/nested cases when applicable. Preserve task-required fields in those expected values. '
            'Emit all observations even if earlier ones differ; the tool compares them and reports failures. '
            'Use coverage_matrix for explicitly chosen combinations; its labels do not prove semantic coverage.'),
    }
    if requirements_check['receipt_status'] == 'failed':
        next_action['instruction'] = ('Repair the reported unmet requirements, keeping task-derived expected values; '
                                      'rerun the same probe. ' + next_action['instruction'])
    elif behavior_status in {'failed', 'stale', 'incomplete'} or (critical_unresolved and behavior_status != 'passed'):
        next_action.update(mode='compare_head', arguments_to_supply=['command', 'probe_source'],
                           instruction=behavior_check['instruction'])
    elif 'failed' in statuses:
        next_action = {'tool': 'verify_tests', 'test_selectors': pending_selectors,
                       'arguments_to_supply': ['python'],
                       'instruction': 'Repair the original assertion failures and rerun these selectors without weakening their expectations.'}
    elif pending_selectors and (requirements_check['receipt_status'] == 'passed' or not changed):
        next_action = {'tool': 'verify_tests', 'test_selectors': pending_selectors,
                       'arguments_to_supply': ['python'],
                       'instruction': 'Execute the original named assertions with the task interpreter; report remaining scope gaps.'}
    elif requirements_check['receipt_status'] == 'passed':
        next_action = {'tool': None, 'instruction': 'Declared requirements passed. Inspect remaining task clauses and relevant original tests; complete behavior coverage is not established.'}
    changed_paths = review.get('changed_files', [])
    if (changed_paths and all(isinstance(path, str) and path.rsplit('.', 1)[-1].lower() in
            {'py', 'js', 'jsx', 'mjs', 'cjs', 'ts', 'tsx', 'mts', 'cts'} for path in changed_paths)
            and next_action.get('tool') == 'verify_behavior' and next_action.get('mode') == 'requirements'):
        next_action['arguments_to_supply'] = ['command', 'probe_source', 'checks']
        next_action['check_shape'] = {'id': 'stable case ID', 'requirement': 'relevant task clause',
                                     'expression': 'a Python/JS expression that must return boolean true'}
        next_action['preservation_checks'] = {
            'argument': 'checks', 'action_argument': 'action_source',
            'shape': {'id': 'preserved_field', 'requirement': 'exact preservation clause',
                      'expression': 'the whole existing object when all fields must remain', 'relation': 'preserves'},
            'instruction': 'Prepare inputs in probe_source; move the production mutation to action_source. '
                'The tool snapshots each relation expression before the action and compares after it. '
                'Use preserves for all existing object fields (new keys/array appends allowed), equal for individual fields, '
                'prefix for append-only arrays; do not replace preservation with '
                'a literal expected value. Use separate boolean checks for absent-state/required changes.'}
        next_action['instruction'] = ('Use probe_source for imports, fixtures and production calls, checks for '
            'task-derived boolean predicates. The tool emits JSON and executes every listed predicate; do not '
            'supply expected_* mappings with checks. ' + next_action['instruction'])
    # Keep the original-test gate ahead of any optional behavior follow-up.
    # This is intentionally deterministic: a critical finding with an
    # unexecuted or failed named assertion always remains blocked.
    if critical_unresolved and pending_required:
        next_action = {
            'tool': 'verify_tests',
            'test_selectors': pending_required,
            'arguments_to_supply': ['python'],
            'mode': 'compatibility',
            'instruction': 'Run every named original assertion with the task interpreter before delivery. '
                           'Do not weaken or edit the test expectation. A passing behavior probe does not clear '
                           'this gate; after these tests pass, rerun any requested verify_behavior checks.',
            'delivery_gate': 'required_original_tests',
        }
    execution = ({'pytest_args': ['-m', 'pytest', '-q', *pending_selectors],
                  'tool': 'verify_tests', 'test_selectors': pending_selectors,
                  'instruction': 'Call verify_tests with the task Python interpreter and these selectors to check original HEAD assertions against current production code.',
                  'original_assertions_required': any(check['assertion']['snapshot'] == 'HEAD' for check in checks),
                  'runtime': 'Use the same Python interpreter and repository options as the task tests.'}
                 if pending_selectors else {'tool': None, 'test_selectors': [], 'pytest_args': [],
                  'instruction': ('Named original tests already passed on the fresh working-tree snapshot; follow next_action for remaining obligations.'
                                  if selectors else 'No runnable original-test selector was resolved. Use the task runtime and next_action; test source candidates alone are not executable selectors.')})
    task_evidence = requirements.get('task_check_evidence')
    if task_evidence:
        requirements_check['task_completion'] = 'not_established'
        requirements_check['clauses_without_checks'] = task_evidence['clauses_without_checks']
        requirements_check['automatic_snapshot_checks_executed'] = task_evidence['automatic_snapshot_checks_executed']
        missing_clauses = [row for row in task_evidence['clauses'] if row['check_count'] == 0]
        if status != 'failed':
            status = 'unverified'
        summary = task_evidence['summary'] + ' ' + summary
        if missing_clauses:
            if next_action.get('tool') is None:
                next_action = {'tool': 'verify_behavior', 'mode': 'requirements',
                    'arguments_to_supply': ['command', 'probe_source', 'action_source', 'checks'],
                    'instruction': 'Review the cited task clauses absent from the latest probe. Execute relevant '
                        'behavioral cases, keeping preservation separate from required mutations. For instructions '
                        'checked through source review or prior runs, state that evidence explicitly. '
                        'A passing unrelated predicate does not check an omitted clause.'}
            next_action['task_clauses_to_review'] = [{key: row[key] for key in
                ('claim_id', 'file_path', 'line', 'end_line', 'quote')} for row in missing_clauses[:5]]
    state_checks = [{'claim_id': row['claim_id'], 'file_path': row['file_path'], 'line': row['line'],
                     'target': row['target'], 'existing_object': row['existing_object'],
                     'status': 'requires_task_interpretation'}
                    for row in review.get('state_effects', {}).get('candidates', [])[:6]]
    if state_checks:
        # A narrow probe pass cannot discharge source-write witnesses. Keep a
        # concrete next action even when no original-test selector was found.
        if status != 'failed':
            status = 'unverified'
        if next_action.get('tool') is None:
            next_action = {
                'tool': 'verify_behavior', 'mode': 'requirements',
                'arguments_to_supply': ['command', 'probe_source', 'action_source', 'checks'],
                'preservation_checks': {
                    'shape': {'id': 'existing_result', 'requirement': 'exact task clause',
                              'expression': 'the existing object from your setup', 'relation': 'preserves'}},
                'instruction': 'Interpret the cited writes against the task. If existing fields must remain, '
                    'check the whole existing object around the production action; also check absent-state behavior. '
                    'If replacement is authorized, check that required change instead. A prior focused pass '
                    'does not establish execution or correctness of these writes; report any unresolved scope.'}
        locations = '; '.join(f"[{row['claim_id']}] {row['target']} ({row['file_path']}:{row['line']})"
                              for row in state_checks[:3])
        summary = ('Existing-state write witnesses: ' + locations + '. Check the full branch conditions in state_effects. '
            'These may be intended writes, not bug findings. If the task requires preservation, capture pre-call '
            'and post-call values: checks.relation=preserves on the whole existing object prevents omitting '
            'a field when the task preserves all existing fields; action_source separates setup and mutation. '
            'do not copy the assignment into a passing predicate. '
            'A declared probe pass does not establish that these writes were exercised. ' + summary)
    unresolved = requirements.get('unresolved_preservation_checks', [])
    if unresolved or requirements.get('preservation_history_overflow'):
        if status != 'failed':
            status = 'unverified'
        requirements_check['unresolved_preservation_checks'] = unresolved
        requirements_check['preservation_history_overflow'] = requirements.get('preservation_history_overflow', False)
        summary = ('Executed preservation failures remain unresolved; a different passing predicate does not clear them. '
                   'Replay original checks against current code or explicitly explain a disputed requirement. ' + summary)
        followup = requirements.get('preservation_followup', {})
        if (followup.get('next_action') and requirements_check['receipt_status'] in {'failed', 'incomplete'}
                and behavior_status not in {'failed', 'stale', 'incomplete'} and assertion_status != 'failed'):
            next_action = dict(followup['next_action'])
        elif unresolved and (requirements_check['receipt_status'] not in {'failed', 'incomplete'}
                           or requirements.get('reason') == 'unresolved_prior_preservation_checks'):
            next_action = {'tool': 'verify_behavior', 'replay_check': unresolved[0]['replay_check'],
                           'instruction': 'Rerun the saved failed check unchanged on current code; omit other inline/spec arguments.'}
    input_pairs = [{**pair, 'module': group['module'], 'export': group['export']}
                   for group in requirements.get('probe_inputs', {}).get('groups', [])
                   for pair in group['pairs_not_observed_together']][:8]
    if input_pairs and requirements_check['receipt_status'] != 'stale':
        if status != 'failed':
            status = 'unverified'
        summary = ('Recorded probe inputs contain values never observed together: ' + '; '.join(
            f"{row['export']}: {row.get('parameter') or row['option']}={row['option_value']} with {row['field']}={row['field_value']}"
            for row in input_pairs[:3]) + '. Check which combinations the task requires; missing pairs are not bug verdicts. ' + summary)
        if (requirements_check['receipt_status'] == 'passed'
                and behavior_status not in {'failed', 'stale', 'incomplete'}
                and assertion_status != 'failed' and not unresolved
                and not requirements.get('preservation_history_overflow')
                and next_action.get('tool') in {None, 'verify_behavior'}):
            # Concrete sampled-input gaps must not be buried behind unquoted
            # prose such as runtime/install instructions. This is a test-design
            # action, never an inferred expected result or mandatory Cartesian product.
            next_action = {**next_action, 'tool': 'verify_behavior', 'mode': 'requirements',
                'arguments_to_supply': ['command', 'probe_source', 'action_source', 'checks'],
                'instruction': 'First assess each listed input combination against the task and source. '
                    'For feasible task-relevant pairs, extend the existing probe and keep its original checks; '
                    'derive the new expected behavior from the task, not the current implementation. '
                    'For an inapplicable pair, state the specific constraint and its source. '
                    'Then review the remaining task clauses. These are sampled gaps, not bug verdicts '
                    'or an exhaustive required test matrix. A passing subset does not complete this review.'}
        elif next_action.get('tool') is None:
            next_action = {'tool': 'verify_behavior', 'mode': 'requirements',
                           'instruction': 'Design task-derived cases for feasible input pairs; keep the original expectations. '
                               'Input observations are not branch coverage or proof of correctness.'}
        next_action = {'tool': next_action.get('tool'),
                       **{key: next_action[key] for key in ('mode', 'instruction') if key in next_action},
                       'input_pairs_to_consider': input_pairs, **next_action}
    arguments = requirements.get('argument_observations', {})
    if arguments.get('items') and requirements_check['receipt_status'] != 'stale':
        if status != 'failed':
            status = 'unverified'
        root_rows = sorted((row for row in arguments.get('items', [])
                            if row.get('differs_from_all_sampled_children')),
                           key=lambda row: (not bool(row.get('candidate_clause_ids')),
                                            not bool(row.get('predicate_named_property'))))[:4]
        if root_rows:
            # Keep concrete root/child facts in the follow-up even when a
            # replay or compatibility failure remains higher priority. This
            # is evidence for the next review, never an inferred expected mode.
            next_action = {**next_action, 'root_observations_to_review': [
                {key: row[key] for key in ('module', 'export', 'probe_line', 'probe_section', 'argument',
                                            'argument_expression', 'argument_expression_truncated', 'property',
                                            'before', 'after', 'child_arrays', 'root_checks',
                                            'candidate_clause_ids') if key in row}
                for row in root_rows]}
        if (root_rows and requirements_check['receipt_status'] == 'passed'
                and behavior_status not in {'failed', 'stale', 'incomplete'}
                and assertion_status != 'failed' and not unresolved
                and not requirements.get('preservation_history_overflow')
                and next_action.get('tool') in {None, 'verify_behavior'}):
            next_action = {**next_action, 'tool': 'verify_behavior', 'mode': 'requirements',
                'review_focus': 'root_outcomes',
                'instruction': 'First inspect root_observations_to_review and task_clause_candidates: the actual top-level '
                    'argument fields and direct children may have different values. Read root_checks and the exact '
                    'task_clause_candidates alongside them: a named, passing root assertion does not prove its '
                    'expected value or selected clause is correct. Candidates share literal values only; determine '
                    'applicability from the full task conditions. Derive the root expectation from that clause, '
                    'keeping existing checks. A descendant check alone does not establish the root outcome. '
                    'Other snapshots or tests may cover it; identify that evidence rather than assuming coverage. '
                    'Then assess the remaining input pairs and clauses.'}
    edit_scope = review.get('edit_scope', {'status': 'not_declared'})
    transitions = requirements.get('predicate_observations', {}).get('changes', [])
    if transitions and requirements_check['receipt_status'] != 'stale':
        if status != 'failed':
            status = 'unverified'
        summary = ('Observed fields changed across action_source even where a predicate passed: ' + '; '.join(
            f"{row['expression']}: {row['before']} -> {row['after']} ({row.get('requirement_claim_id') or row['check_id']})"
            for row in transitions[:3]) + '. Read the original clause before treating these changes as intended. ' + summary)
        if next_action.get('tool') is None:
            next_action = {'tool': 'verify_behavior', 'mode': 'requirements',
                'instruction': 'Inspect actual predicate_observations against the original requirements. '
                    'For fields that must remain, use automatic before/after relations with the same triggering inputs. '
                    'An output predicate accepting a changed value does not demonstrate preservation.'}
        if (requirements_check['receipt_status'] == 'passed'
                and behavior_status not in {'failed', 'stale', 'incomplete'}
                and assertion_status != 'failed' and not unresolved
                and not requirements.get('preservation_history_overflow')
                and next_action.get('tool') in {None, 'verify_behavior'}):
            accepted, clauses = _accepted_changes(requirements)
            uncovered = [row for row in accepted if row.get('snapshot_checks_not_covering_field')]
            root_candidates = any(row.get('candidate_clause_ids')
                                  for row in next_action.get('root_observations_to_review', []))
            if accepted and (uncovered or not root_candidates):
                next_action = {**next_action, 'tool': 'verify_behavior', 'mode': 'requirements',
                    'review_focus': 'snapshot_scope' if uncovered else 'accepted_changes',
                    'arguments_to_supply': ['command', 'probe_source', 'action_source', 'checks'],
                    'accepted_changes_to_review': accepted, 'accepted_change_task_clauses': clauses,
                    'accepted_changes_exhaustive': False,
                    'instruction': 'First review accepted_changes_to_review beside their exact accepted_change_task_clauses. '
                        'These predicates passed while existing values actually changed. Determine from each full clause '
                        'whether that change is required or forbidden; the observation alone does not decide. '
                        'If preservation is required, retain the triggering inputs and check the actual existing value '
                        'with equal, or the whole existing object with preserves; repair the overwrite and rerun. '
                        'Do not replace a preservation requirement with a predicate accepting the new value. '
                        'snapshot_checks_not_covering_field names specific passed snapshots outside this field; '
                        'their pass cannot establish its preservation. '
                        'If mutation is required, identify the clause conditions that authorize it. '
                        'Then resolve the root observations with task_clause_candidates, input pairs and remaining clauses. '
                        'A passing subset is not completion; report unresolved task behavior explicitly.'}
            elif root_candidates:
                # No semantic claim that the other mutations are correct: they
                # remain in the receipt. Do not let every legitimate transition
                # keep replacing an actionable, clause-linked root observation.
                next_action['review_focus'] = 'root_outcomes'
                next_action['instruction'] = (
                    'First compare each root_observations_to_review outcome with the complete candidate_task_clauses '
                    '(task_clause_candidates in the full receipt). Check their conditions against the actual root and '
                    'direct children; literal overlap does not choose the applicable rule. Add the root expectation '
                    'derived from that rule to the SAME triggering fixture, retain existing checks, and run verify_behavior. '
                    'A child-only pass does not verify its root. If an existing check covers that root, cite its actual '
                    'target and result; do not infer coverage from a similar field elsewhere. '
                    'Then review other predicate changes and input pairs in the receipt. They may be valid or invalid; '
                    'this ordering does not settle them. A passing subset is not a completed task.')
    if requirements.get('reason') == 'previously_declared_preservation_check_omitted':
        if status != 'failed':
            status = 'unverified'
        next_action = requirements['next_action']
        summary = 'Previously declared preservation checks are absent for the same task clauses. ' + summary
    if requirements.get('invalid_preservation_checks'):
        if status != 'failed':
            status = 'unverified'
        next_action = requirements['next_action']
        summary = ('Preservation probe input is invalid: select the existing object itself, not a boolean predicate. '
                   'This is not evidence that production code failed or passed. ' + summary)
    if edit_scope['status'] in {'failed', 'unverified'}:
        if status != 'failed':
            status = 'failed' if edit_scope['status'] == 'failed' else 'unverified'
        locations = ', '.join(f"{row['file_path']}:{row['line']}" for row in edit_scope.get('findings', [])[:3])
        summary = (f"Function-body edit scope {edit_scope['status']}" + (f": {locations}" if locations else '')
                   + '. Passing behavior checks do not authorize edits outside the task scope. ' + summary)
        next_action = {'tool': None,
            'instruction': 'Inspect edit_scope evidence. Repair out-of-scope edits or resolve unverified boundaries, '
                'then rerun review_patch_contract with the same task-authorized allowed_function_bodies. '
                'Do not broaden the declaration to bless the patch. Behavior failures remain separate.',
            'after_edit': {'tool': 'review_patch_contract', 'changed_paths': review.get('changed_paths', []),
                           'allowed_function_bodies': edit_scope.get('allowed_function_bodies', [])}}
    if critical_unresolved:
        if 'failed' in required_test_status.values():
            status = 'failed'
        elif status != 'failed':
            status = 'unverified'
        summary = 'Unapplied candidate delivery remains blocked pending candidate-specific original tests and behavior checks. ' + summary
    return {'status': status, 'assertion_status': assertion_status, 'edit_scope_status': edit_scope['status'],
            'probe_input_pairs': input_pairs,
            'state_preservation_checks': state_checks,
            'delivery_gate': delivery_gate,
            'repair_blocked': critical_unresolved,
            'required_test_selectors': required_test_selectors,
            'workspace_tests': {'scope': 'current_working_tree', 'status_by_selector': workspace_test_status,
                                'pending_selectors': pending_selectors,
                                'run_id': receipt.get('run_id') if fresh_workspace_tests else None,
                                'exhaustive': False},
            'next_action': next_action, 'model_summary': summary,
            'behavior_check': behavior_check, 'requirements_check': requirements_check,
            'checks': checks, 'other_test_candidates': other[:3],
            'execution': execution,
            'exhaustive': False, 'interpretation':
                'Same parameter spelling in changed source and a related test assertion is a check priority, '
                'not proof of runtime dependence or failure. Only a fresh verify_tests receipt for the same HEAD and named test '
                'can resolve this check. External test executions and other probes do not resolve it. A passed selected test is not exhaustive coverage.'}

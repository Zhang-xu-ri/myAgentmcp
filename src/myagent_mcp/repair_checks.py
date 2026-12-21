"""Host-selected repair checks: immutable input, actual execution, exact delivery."""
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import time

MAX_PLAN_BYTES = 64_000


def typing_requirement(engine, path, plan, head):
    """Report the project's type policy without implicitly executing project plugins."""
    if not path.endswith('.py'):
        return None
    from .pytest_discovery import build_tools
    config = build_tools(engine.workspace, head).get('mypy')
    pinned = any(c['tool']=='verify_build' and Path(c['executable']).name.lower() in ('mypy','mypy.exe')
                 and './'+path in c['arguments']['command'] for c in plan['checks'])
    if not pinned and not isinstance(config,dict):
        return None
    result = {'checker':'mypy', 'target':path, 'status':'in_plan' if pinned else 'not_selected'}
    if isinstance(config,dict):
        result.update(source='HEAD:pyproject.toml [tool.mypy]', strict=config.get('strict') is True)
    if not pinned:
        result['next'] = 'Use --mypy with the trusted project checker to verify this file.'
    return result


def typing_prompt(requirement):
    if not requirement:
        return ''
    return ('\nPython typing: use distinct names for raw and converted values of different types. '
            'Reuse a helper result directly when it already has the required type. Project check selection: '
            + json.dumps(requirement,ensure_ascii=False))


class RequiredCheckFailure(ValueError):
    """Executed evidence retained for both CLI rejection and in-session repair."""
    def __init__(self, rows):
        self.rows = rows
        detail = json.dumps({'status': 'not_deliverable', 'required_checks': rows}, ensure_ascii=False)
        super().__init__('Required repair checks did not all pass: ' + detail[:16000])


def _read(path):
    with Path(path).open('rb') as stream:
        raw = stream.read(MAX_PLAN_BYTES + 1)
    if len(raw) > MAX_PLAN_BYTES:
        raise ValueError('Repair check plan exceeds 64000 bytes')
    return raw


def check_plan_fresh(binding):
    if sha256(_read(binding['path'])).hexdigest() != binding['sha256']:
        raise ValueError('Required repair check plan changed; start a new repair with the intended checks')


def _unique_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f'Duplicate check-plan field: {name}')
        result[name] = value
    return result


def _expand_mode_checks(rows):
    """Compile paired probes to ordinary fixed checks before binding or execution."""
    expanded, names = [], set()
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get('id'), str)
                or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', row['id']) or row['id'] in names):
            raise ValueError('Each fixed check requires a unique bounded id')
        names.add(row['id'])
        if 'paired_cases' not in row:
            expanded.append((row, None))
            continue
        cases = row['paired_cases']
        if (row.get('tool') != 'verify_behavior'
                or not isinstance(cases, list) or not 1 <= len(cases) <= 128
                or any(not isinstance(case, str) or not 1 <= len(case) <= 160 for case in cases)
                or len(set(cases)) != len(cases)):
            raise ValueError('paired_cases requires a verify_behavior check and 1–128 unique observation IDs')
        base = {key: value for key, value in row.items() if key != 'paired_cases'}
        arguments = base.get('arguments')
        if not isinstance(arguments, dict) or not isinstance(arguments.get('command'), list):
            raise ValueError('A paired probe requires a command argv')
        for flag in ('false', 'true'):
            expanded.append(({**base, 'id': f"{base['id']}-{flag}", 'arguments': {
                **arguments, 'command': [*arguments['command'], flag]}}, cases))
    if len(expanded) > 4:
        raise ValueError('Expanded plan exceeds the limit of four fixed checks')
    return expanded


def load_check_plan(engine, filename):
    """Reject invalid apparatus before spending a model call or running commands."""
    from .build_verification import build_command
    from .test_verification import _parameters
    requested = Path(filename)
    path = requested.resolve()
    raw = _read(path)
    generated = re.fullmatch(r'(?:task-examples|node-tests)-([0-9a-f]{64})\.json', requested.name)
    if generated and sha256(raw).hexdigest() != generated[1]:
        raise ValueError('Generated task example plan changed')
    value = json.loads(raw.decode('utf-8-sig'), object_pairs_hook=_unique_object)
    node_plan = generated and requested.name.startswith('node-tests-')
    if node_plan:
        from .contract_verification import _git
        if not isinstance(value, dict) or value.pop('node_test_head', None) != _git(engine.workspace,'rev-parse','--verify','HEAD').decode().strip():
            raise ValueError('HEAD changed after selecting Node tests')
    if (not isinstance(value, dict) or not {'version', 'checks'} <= set(value)
            or set(value) - {'version', 'checks', 'allowed_function_bodies'} or
            type(value['version']) is not int or value['version'] != 1 or
            not isinstance(value['checks'], list) or not 1 <= len(value['checks']) <= 4):
        raise ValueError('Check plan requires version=1 and 1–4 checks')
    scope = None
    if 'allowed_function_bodies' in value:
        from .patch_scope import review_candidate_body_scope
        scope = review_candidate_body_scope(engine, {}, value['allowed_function_bodies'])
        if scope['status'] != 'passed':
            raise ValueError('Host function-body scope cannot be verified: ' + json.dumps(scope, ensure_ascii=False)[:4000])
    checks, names, signatures = [], set(), set()
    for row, paired_cases in _expand_mode_checks(value['checks']):
        replay = row.get('regex_replay')
        strings = row.get('empty_string_replay')
        if 'regex_replay' in row or 'empty_string_replay' in row:
            from .regex_replay import compile_replay
            if paired_cases is not None or {'regex_replay','empty_string_replay'} <= row.keys():
                raise ValueError('Use separate checks for paired_cases, regex_replay and empty_string_replay')
            row = compile_replay(engine, row)
        if (not isinstance(row, dict) or set(row) != {'id', 'tool', 'arguments'} or
                not isinstance(row['id'], str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', row['id']) or
                row['id'] in names or not isinstance(row['arguments'], dict)):
            raise ValueError('Each check requires a unique id, tool and arguments object')
        names.add(row['id'])
        args = deepcopy(row['arguments'])
        derived = {}
        timeout = args.setdefault('timeout_seconds', 20.0)
        maximum = 60 if node_plan and row['id'] == 'original-tests' and row['tool'] == 'verify_build' else 30
        if (isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or
                not math.isfinite(timeout) or not 0.1 <= timeout <= maximum):
            raise ValueError(f'Check timeout_seconds must be between 0.1 and {maximum}')
        if row['tool'] == 'task_examples':
            from .task_examples import task_example_arguments
            from .patch_scope import review_candidate_body_scope
            compiled, derived = task_example_arguments(engine, args)
            target = review_candidate_body_scope(engine, {}, [{'path':args['path'], 'symbol':args['symbol']}])
            if target['status'] != 'passed' or (scope and scope['allowed_function_bodies'] != target['allowed_function_bodies']):
                raise ValueError('task_examples must target one verified function body')
            scope = target
            args = compiled
            executable = args['command'][0]
            row = {**row, 'tool':'verify_behavior'}
        elif row['tool'] == 'verify_build':
            pinned = args.pop('node_test_inputs', None) if node_plan else None
            if 'command' not in args or set(args) - {'command', 'timeout_seconds', 'execution_targets'}:
                raise ValueError('verify_build plan accepts command, execution_targets and timeout_seconds')
            args['command'] = build_command(engine, args['command'])
            if node_plan and row['id'] == 'typescript':
                from .node_execution import typecheck_command
                if (not scope or len(scope['allowed_function_bodies']) != 1 or pinned is not None
                        or 'execution_targets' in args or len(value['checks']) != 2
                        or not isinstance(value['checks'][1], dict)
                        or value['checks'][1].get('id') != 'original-tests'
                        or value['checks'][1].get('tool') != 'verify_build'
                        or args['command'] != typecheck_command(args['command'][0], scope['allowed_function_bodies'][0]['path'])):
                    raise ValueError('Invalid generated TypeScript project check')
            elif node_plan:
                expected = [arg for arg in args['command'][1:] if arg != '--test']
                if (not isinstance(pinned, dict) or not expected or set(pinned) != set(expected)
                        or not args.get('execution_targets') or not scope
                        or args['execution_targets'] != scope['allowed_function_bodies']
                        or any(not isinstance(v, str) or not re.fullmatch('[a-f0-9]{64}', v) for v in pinned.values())):
                    raise ValueError('Invalid original Node test bindings')
                args['node_test_inputs'] = pinned
            if 'execution_targets' in args:
                from .node_execution import execution_targets
                normalized = execution_targets(engine, args['command'], args['execution_targets'])
                if not normalized:
                    raise ValueError('A declared execution_targets plan must not be empty')
                args['execution_targets'] = [{key: target[key] for key in ('path', 'symbol')} for target in normalized]
            executable = args['command'][0]
        elif row['tool'] == 'verify_tests':
            if not {'python', 'test_selectors'} <= set(args) or set(args) - {
                    'python', 'test_selectors', 'pytest_args', 'mode', 'timeout_seconds', 'check_pickle_state', 'check_exceptions', 'restore_contract', 'auto_target'}:
                raise ValueError('verify_tests plan accepts python, test_selectors, pytest_args, mode, check_pickle_state, check_exceptions, restore_contract and timeout_seconds')
            if 'auto_target' in args:
                from .contract_verification import _git
                auto = args['auto_target']
                if (not generated or not scope or not isinstance(auto, dict) or set(auto) != {'path','symbol','head'}
                        or scope['allowed_function_bodies'] != [{'path':auto['path'], 'symbol':auto['symbol']}]
                        or _git(engine.workspace, 'rev-parse', '--verify', 'HEAD').decode().strip() != auto['head']):
                    raise ValueError('Automatic test selection no longer matches the fixed target or HEAD')
            if 'restore_contract' in args:
                from .restore_contract import restore_rules
                args['restore_contract'] = restore_rules(args['restore_contract'])
                if not args['restore_contract']:
                    raise ValueError('restore_contract must specify at least one rule')
            args.setdefault('mode', 'compatibility')
            for flag in ('check_pickle_state', 'check_exceptions'):
                if flag in args and type(args[flag]) is not bool:
                    raise ValueError(f'{flag} must be a boolean')
            if args['mode'] not in ('compatibility', 'repair'):
                raise ValueError('Test check mode must be compatibility or repair')
            executable, selectors, overrides = _parameters(engine, args['python'], args['test_selectors'],
                                                            args.get('pytest_args'), timeout)
            args.update(python=executable, test_selectors=selectors, pytest_args=overrides)
        elif row['tool'] == 'verify_behavior':
            from .contract_verification import _comparison_expectations, _validate_probe_command, _probe_suffix
            if not {'command', 'probe_source'} <= set(args) or set(args) - {
                    'command', 'probe_source', 'probe_suffix', 'mode', 'timeout_seconds',
                    'expected_changes', 'expected_current'}:
                raise ValueError('verify_behavior plan requires command and probe_source and only supports HEAD comparisons')
            if args.setdefault('mode', 'compare_head') != 'compare_head':
                raise ValueError('verify_behavior plan mode must be compare_head')
            _comparison_expectations(args)
            if paired_cases is not None:
                args['required_observation_ids'] = paired_cases
            source = args['probe_source']
            if not isinstance(source, str) or not source.strip() or len(source.encode('utf8')) > 64_000:
                raise ValueError('verify_behavior plan probe_source must contain 1 to 64000 UTF-8 bytes')
            if generated and row['id'] == 'repeat':
                if not checks or checks[-1]['tool'] != 'verify_tests':
                    raise ValueError('Repeat probes need the original test selection')
                args['_frozen_tests'] = checks[-1]['arguments']['test_selectors']
            args['command'] = build_command(engine, args['command'])
            _validate_probe_command(args['command'])
            args['probe_suffix'] = _probe_suffix(args['command'], args.get('probe_suffix'))
            executable = args['command'][0]
        else:
            raise ValueError('Check tool must be verify_build, verify_tests, task_examples or verify_behavior(compare_head)')
        signature = json.dumps([row['tool'], args], sort_keys=True)
        if signature in signatures:
            raise ValueError('Duplicate repair checks do not establish additional coverage')
        signatures.add(signature)
        checks.append({'id': row['id'], 'tool': row['tool'], 'arguments': args,
                       **({'regex_replay':replay} if replay else {}),
                       **({'empty_string_replay':strings} if strings else {}),
                       **({'order_probes':derived} if derived else {}),
                       'executable': executable, 'executable_sha256': sha256(Path(executable).read_bytes()).hexdigest()})
    return {'binding': {'path': str(path), 'sha256': sha256(raw).hexdigest()}, 'checks': checks,
            **({'allowed_function_bodies': scope['allowed_function_bodies']} if scope else {})}


def preflight_baselines(engine, plan):
    """Check that fixed comparisons can measure HEAD before starting a client."""
    from .contract_verification import _execute, _probe_relative
    from .node_dependency_selection import dependency_commands
    from .node_dependencies import dependency_preparation_budget
    comparisons = [check for check in plan['checks'] if check['tool'] == 'verify_behavior'
                   and check['arguments']['mode'] == 'compare_head']
    if not comparisons:
        return
    measured = {}
    commands = [row['arguments'].get('command', []) for row in plan['checks']]
    with dependency_commands(commands if all(commands) else None), dependency_preparation_budget():
        for check in comparisons:
            check_plan_fresh(plan['binding'])
            args = check['arguments']
            if sha256(Path(check['executable']).read_bytes()).hexdigest() != check['executable_sha256']:
                raise ValueError(f'Required check executable changed: {check["id"]}')
            receipt = _execute(engine, args, args['probe_source'].encode('utf8'),
                _probe_relative(args['probe_suffix']), args['timeout_seconds'],
                {'invocation': 'mcp_inline'}, lambda: True, baseline_only=True)
            check_plan_fresh(plan['binding'])
            if receipt['status'] != 'ready':
                run = receipt.get('runs', {}).get('baseline', {})
                reason = run.get('error') or receipt.get('reason', 'unknown')
                detail = run.get('stderr_excerpt', '').strip()[-800:]
                raise ValueError(f"HEAD preflight failed before client launch ({check['id']}): {reason}. "
                    'The probe must report observations even on a broken baseline. ' + detail)
            measured[check['id']] = (receipt['baseline_commit'], receipt['runs']['baseline']['observations'])
    return measured


def capture_baseline(engine, filename, destination, *, observed_calls=None):
    """Freeze stable observations from a host-selected HEAD into a regular repair plan."""
    from .contract_verification import _git, _json
    output = Path(destination).absolute()
    if output.exists():
        raise ValueError('Use a new output path; existing plans are never overwritten')
    plan = load_check_plan(engine, filename)
    raw = _read(plan['binding']['path'])
    if sha256(raw).hexdigest() != plan['binding']['sha256']:
        raise ValueError('Input plan changed before capture')
    document = json.loads(raw.decode('utf-8-sig'), object_pairs_hook=_unique_object)
    probes = [row for row in document['checks'] if row['tool'] == 'verify_behavior']
    if any(row['tool'] == 'task_examples' for row in document['checks']):
        raise ValueError('task_examples are current task expectations, not a historical baseline')
    if not probes or any('paired_cases' in row or 'regex_replay' in row or {'expected_current', 'expected_changes'} & row['arguments'].keys()
                         for row in probes):
        raise ValueError('Capture requires unpaired verify_behavior probes without supplied expectations')
    head = _git(engine.workspace, 'rev-parse', '--verify', 'HEAD').decode().strip()
    first = preflight_baselines(engine, plan)
    if observed_calls is not None and _json(first.get('calls')) != _json(observed_calls):
        raise ValueError('Standalone replay did not reproduce the original test calls on the same HEAD')
    second = preflight_baselines(engine, plan)
    if (_json(first) != _json(second) or any(commit != head for commit, _ in first.values())
            or _git(engine.workspace, 'rev-parse', '--verify', 'HEAD').decode().strip() != head):
        raise ValueError('HEAD or observed values changed between captures')
    for row in probes:
        row['arguments']['expected_current'] = first[row['id']][1]
    frozen = (_json(document) + '\n').encode('utf8')
    if len(frozen) > MAX_PLAN_BYTES:
        raise ValueError('Captured plan exceeds 64000 bytes; narrow the observations')
    check_plan_fresh(plan['binding'])
    with output.open('xb') as stream:
        stream.write(frozen)
    return {'status': 'captured', 'baseline_commit': head, 'checks_file': str(output),
            'sha256': sha256(frozen).hexdigest(), 'input_sha256': plan['binding']['sha256'],
            'observations': {key: len(values) for key, (_, values) in first.items()}}


def check_candidate_body_scope(engine, plan, candidates):
    if 'allowed_function_bodies' not in plan:
        return None
    from .patch_scope import review_candidate_body_scope
    result = review_candidate_body_scope(engine, candidates, plan['allowed_function_bodies'])
    if result['status'] != 'passed':
        raise RequiredCheckFailure([{'id': 'host-function-body-scope', 'tool': 'function_body_scope',
            'status': 'failed' if result['status'] == 'failed' else 'incomplete',
            'reason': 'Candidate must change only the host-declared bodies; signatures/imports/siblings stay intact.',
            'scope_review': result}])
    return result


def execute_check_plan(engine, plan, *, proposed_edit=None, timeout_seconds=30):
    """Execute immutable host checks; share the same runner for file/set candidates."""
    from .node_dependency_selection import dependency_commands
    from .node_dependencies import dependency_preparation_budget
    commands = [row['arguments'].get('command', []) for row in plan['checks']]
    with dependency_commands(commands if all(commands) else None), dependency_preparation_budget() as credit:
        return _execute_check_plan(engine, plan, proposed_edit=proposed_edit,
                                   timeout_seconds=timeout_seconds, preparation_credit=credit)


def _execute_check_plan(engine, plan, *, proposed_edit=None, timeout_seconds=30, preparation_credit):
    from .build_verification import verify_build
    from .test_verification import verify_tests
    from .contract_verification import verify_behavior
    check_plan_fresh(plan['binding'])
    rows, pins, last = [], [], {}
    deadline = time.monotonic() + min(60.0, 2 * timeout_seconds)
    for check in plan['checks']:
        check_plan_fresh(plan['binding'])
        # Report compiler feedback immediately for rejected candidate previews.
        # A starting diagnosis still needs both results for the original file.
        if (proposed_edit is not None and check['arguments'].get('node_test_inputs')
                and rows and rows[-1]['id'] == 'typescript' and rows[-1]['status'] != 'passed'):
            rows.append({'id': check['id'], 'tool': check['tool'], 'status': 'incomplete',
                         'reason': 'typescript_not_passed', 'observations_checked': 0})
            continue
        remaining = deadline - time.monotonic() + preparation_credit()
        if remaining < 0.2:
            rows.append({'id': check['id'], 'status': 'incomplete', 'reason': 'host_check_budget_exhausted'})
            continue
        if sha256(Path(check['executable']).read_bytes()).hexdigest() != check['executable_sha256']:
            raise ValueError(f'Required check executable changed: {check["id"]}')
        declared = check['arguments']['timeout_seconds']
        # A pinned Node suite runs only against the current candidate. It has
        # no baseline run for which to reserve the second half of the budget.
        long_suite = check['arguments'].get('node_test_inputs') and declared > 20 and timeout_seconds >= 20
        limit = remaining if long_suite else min(timeout_seconds, remaining / 2)
        args = {**check['arguments'], 'timeout_seconds': min(declared, limit)}
        operation = {'verify_build': verify_build, 'verify_tests': verify_tests,
                     'verify_behavior': verify_behavior}[check['tool']]
        preparation_before = preparation_credit()
        result = operation(engine, **args, proposed_edit=proposed_edit)
        last = result
        selected = result.get('submitted_check_status', result['status'])
        row = {'id': check['id'], 'tool': check['tool'], 'status': selected,
               'candidate_file_sha256': result.get('candidate_file_sha256'),
               'candidate_snapshot_sha256': result.get('candidate_snapshot_sha256', result.get('candidate_sha256'))}
        preparation_ms = round(1000 * (preparation_credit() - preparation_before))
        if preparation_ms:
            row['dependency_preparation_ms'] = preparation_ms
        if proposed_edit is None:
            row['source_snapshot_sha256'] = result.get('source_snapshot_sha256')
            if args.get('mode') == 'compare_head':
                row['baseline_executed'] = result.get('baseline_executed') is True
        if args.get('mode') == 'requirements':
            row['task_example_ids'] = [c['id'] for c in args['checks'] if c['id'] == c['requirement_id']]
            constraints = {c['id']:c['requirement_id'] for c in args['checks'] if c['id'].endswith('.unchanged')}
            if check.get('order_probes'):
                row['order_probes'] = check['order_probes']
            if constraints:
                row['input_preservation_sources'] = constraints
            row['non_example_clause_ids'] = [c['claim_id'] for c in engine.task_requirements.clauses
                                             if c['claim_id'] not in row['task_example_ids']]
        if check['tool'] == 'verify_tests' and (target := args.get('auto_target')):
            observed = next((t for t in result.get('changed_callable_execution', {}).get('targets', [])
                             if t['file_path'] == target['path'] and t['symbol'] == target['symbol']), {})
            row['target_execution'] = {'path':target['path'], 'symbol':target['symbol'],
                                       'observed_tests':observed.get('observed_test_count')}
            row['exception_comparison'] = (result.get('exception_checks') or {}).get('status',
                'incomplete' if args.get('check_exceptions') else 'not_requested')
        for key in ('mode', 'scope', 'observations_checked', 'checks_executed', 'pickle_state_checks', 'exception_checks', 'restore_checks', 'node_execution', 'generated_version', 'wrapper_identity', 'mapping_checks', 'input_state_checks'):
            if key in result:
                row[key] = result[key]
        if selected != 'passed':
            if (comparison := row.get('exception_checks')) and comparison.get('status')=='failed':
                from .exception_checks import mismatch_fields
                comparison['mismatched_fields'] = mismatch_fields(comparison)
                if 'context_type' in comparison['mismatched_fields']:
                    comparison['context_hint'] = ('If HEAD has no context, check the invalid condition before the '
                        'operation or raise outside the except block. from None hides context but retains it.')
            # Keep actual diagnostic evidence. Missing execution is not a count of failed assertions.
            row.update({key: result[key] for key in ('reason', 'execution_failures', 'differences',
                'failed_ids', 'counterexamples', 'counterexamples_omitted',
                'comparison_review', 'missing_observation_ids', 'unexpected_observation_ids',
                'candidate_diagnostics', 'command_diagnostics', 'checker_exit_code', 'checks') if key in result})
            if row.get('input_preservation_sources') or row.get('order_probes'):
                clauses = {c['claim_id']: c for c in engine.task_requirements.clauses}
                for item in row.get('counterexamples', []):
                    key = item['id'].removesuffix('.unchanged')
                    if key in row.get('order_probes', {}):
                        probe = row['order_probes'][key]
                        item['derived_example'] = probe
                        item['example_source'] = clauses[probe['source']]
                        item['reason'] = 'stable_deduplication_mismatch'
                    if item['id'] in row.get('input_preservation_sources', {}):
                        if key in clauses:
                            item['example_source'] = clauses[key]
                        item['reason'] = 'input_content_changed_after_call'
            if check['tool'] == 'verify_behavior' and row.get('differences'):
                from .contract_verification import _bounded_value
                # HEAD can be a placeholder; explicit plan expectations take precedence.
                for diff in row['differences']:
                    name = diff['id']
                    if diff.get('matches_declared_change') is not False:
                        continue
                    if name in args.get('expected_current', {}):
                        diff['required_current'] = _bounded_value(args['expected_current'][name])
                    elif name in args.get('expected_changes', {}):
                        pair = args['expected_changes'][name]
                        diff['required_current'] = _bounded_value(pair['current'])
                        diff['required_baseline'] = _bounded_value(pair['baseline'])
                if check.get('empty_string_replay'):
                    from .regex_replay import paired_failures
                    if pairs := paired_failures(row['differences'],check['empty_string_replay']):
                        row['paired_failures'] = pairs
        rows.append(row)
        reference = result.get('prepared_check', {}).get('arguments', {}).get('replay_check')
        saved = engine.get_continuation_token(reference) if reference else None
        if saved and selected == 'passed':
            # verify_build wraps the command in Python; bind both wrapper and
            # selected compiler/test executable in the persisted final receipt.
            arguments = saved['entry']['arguments']
            wrapper = arguments.get('python') or arguments['command'][0]
            pins.append({'binding': saved['binding'], 'executable': wrapper})
            pins.append({'binding': {**saved['binding'], 'executable_sha256': check['executable_sha256']},
                         'executable': check['executable']})
    check_plan_fresh(plan['binding'])
    return rows, pins, last


def execute_retained_plans(engine, entries, plan, *, proposed_edit=None, timeout_seconds=30):
    """Replay retained host plans once per check under one scheduling budget."""
    from .node_dependencies import dependency_preparation_budget
    with dependency_preparation_budget() as credit:
        return _execute_retained_plans(engine, entries, plan, proposed_edit=proposed_edit,
                                       timeout_seconds=timeout_seconds, preparation_credit=credit)


def _execute_retained_plans(engine, entries, plan, *, proposed_edit=None, timeout_seconds=30, preparation_credit):
    rows, pins, last, seen = [], [], {}, set()
    if timeout_seconds >= 20 and any(c['arguments'].get('node_test_inputs') and c['arguments']['timeout_seconds'] > 20
                                     for c in plan['checks']):
        timeout_seconds = 30  # Host selected the full 60s scheduling window.
    deadline = time.monotonic() + min(60.0, 2 * timeout_seconds)
    ordered = sorted(entries, key=lambda entry: entry['plan']['binding'] != plan['binding'])
    for entry in ordered:
        saved = entry['plan']
        check_plan_fresh(saved['binding'])
        checks = []
        for check in saved['checks']:
            signature = json.dumps({key: check[key] for key in
                ('tool', 'arguments', 'executable_sha256')}, sort_keys=True)
            if signature not in seen:
                seen.add(signature)
                checks.append(check)
        if not checks:
            continue
        remaining = deadline - time.monotonic() + preparation_credit()
        if remaining < 0.2:
            rows.extend({'id': check['id'], 'status': 'incomplete',
                         'reason': 'whole_plan_replay_budget_exhausted'} for check in checks)
            continue
        checked, runtimes, last = execute_check_plan(engine, {**saved, 'checks': checks},
            proposed_edit=proposed_edit, timeout_seconds=min(timeout_seconds, remaining / 2))
        rows.extend(checked)
        pins.extend(runtimes)
    return rows, pins, last


def verify_check_plan(engine, artifact, plan, *, timeout_seconds=30, single_plan=False):
    """Preserve every host plan, including scopes and checks not yet executed."""
    from .candidate_delivery import _saved_delivery, _save_delivery, read_delivery
    from . import bundle_history
    from .required_preview import _context
    context, paths = _context(engine), [artifact['path']]
    check_plan_fresh(plan['binding'])
    identity = bundle_history.register(engine, context, paths, plan, single_plan=single_plan)
    retained = bundle_history.plans(engine, context, paths)
    if single_plan and {entry['identity'] for entry in retained} != {identity}:
        raise ValueError('Other retained plans require separate host review; fixed completion cannot execute them')
    scopes = []
    for entry in retained:
        check_plan_fresh(entry['plan']['binding'])
        scope = check_candidate_body_scope(engine, entry['plan'],
            {artifact['path']: artifact['candidate_text'].encode('utf8')})
        if scope:
            scopes.append(scope)
    proposal = {key: artifact[key] for key in ('path', 'edits')}
    expected = artifact['candidate_file_sha256']
    rows, pins, last = execute_retained_plans(engine, retained, plan,
        proposed_edit=proposal, timeout_seconds=timeout_seconds)
    snapshots = {row.get('candidate_snapshot_sha256') for row in rows}
    success = (all(row['status'] == 'passed' and row.get('candidate_file_sha256') == expected for row in rows)
               and len(snapshots) == 1 and None not in snapshots and len(pins) == 2 * len(rows)
               and last.get('status') == 'passed' and last.get('verified_candidate'))
    if not success:
        if rows and all(row['status'] == 'passed' for row in rows):
            gate = {'id': 'candidate_delivery', 'status': 'incomplete',
                    'reason': last.get('reason') or 'candidate_receipt_or_binding_incomplete'}
            if gate['reason'] == 'original_candidate_checks_not_rechecked':
                history = last.get('candidate_check_history', {})
                gate.update({key: history[key] for key in ('pending_batches', 'overflow') if key in history})
                action = last.get('next_action', {})
                reference = action.get('arguments', {}).get('replay_check', '')
                if (action.get('tool') == 'verify_behavior' and not history.get('overflow')
                        and re.fullmatch(r'candidate1\.[a-f0-9]{64}\.[a-f0-9]{64}', reference)):
                    gate['pending_checks'] = [{'reference': reference, 'status': 'incomplete',
                                               'reason': 'host_review_required'}]
            for batch in last.get('pending_checks_replayed', {}).get('batches', []):
                if batch.get('status') != 'passed':
                    gate.setdefault('pending_checks', []).append({key: batch[key] for key in
                        ('reference', 'status', 'reason', 'error') if key in batch})
            rows.append(gate)
        # Bound diagnostic output; a nonzero exit never emits candidate code on stdout.
        raise RequiredCheckFailure(rows)
    if _context(engine) != context:
        raise ValueError('Source, task or environment changed during required checks')
    for entry in retained:
        check_plan_fresh(entry['plan']['binding'])
    for pin in pins:
        if sha256(Path(pin['executable']).read_bytes()).hexdigest() != pin['binding']['executable_sha256']:
            raise ValueError('Required check runtime changed during required checks')
    bundle_history.finish(engine, context, paths, retained, next(iter(snapshots)), 'passed')
    reference = last['verified_candidate']['uri'].rsplit('/', 1)[-1]
    checked = read_delivery(engine, reference)
    if checked['candidate_text'] != artifact['candidate_text']:
        raise ValueError('Required checks produced different candidate bytes')
    state = deepcopy(_saved_delivery(engine, reference) if reference.startswith('delivery2.')
                     else engine.get_continuation_token(reference))
    state['required_check_runtimes'] = pins
    state['required_check_plan'] = plan['binding']
    state['replayed_plan_bindings'] = [entry['plan']['binding'] for entry in retained]
    state['verification']['required_checks'] = {
        'plan_sha256': plan['binding']['sha256'], 'status': 'passed', 'checks': rows,
        'replayed_plans': len(retained) - 1,
        'scope': 'Host executed every listed check on these exact candidate bytes; task completeness not established.',
        'budget': '60s scheduling budget plus at most 120s measured Node dependency preparation shared by all plans; per-command timeouts unchanged. Other snapshot/setup overhead may overrun.',
        'dependencies': 'Executable files pinned; external scripts/configuration/dependencies not fingerprinted.'}
    if scopes:
        state['verification']['edit_scope'] = scopes[0] if len(scopes) == 1 else {'status': 'passed', 'plans': scopes}
    persistent = _save_delivery(engine, state)
    if persistent is None:
        raise ValueError('Required-check delivery exceeds persistent storage budget')
    return 'myagent://candidate/' + persistent, read_delivery(engine, persistent)

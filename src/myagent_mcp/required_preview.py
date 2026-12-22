"""Hand a host-selected check plan to the existing in-session preview tool."""
from hashlib import sha256
from pathlib import Path
import json
import math
import re
import sqlite3

MAX_SAVED_PLAN_BYTES = 96_000


def _encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf8')


def _context(engine):
    from .contract_verification import _git, _snapshot, _hash, _json, _history_environment_hash
    task = engine.task_requirements
    if task:
        task.fresh()
    return {'workspace': str(engine.workspace_root),
        'baseline_commit': _git(engine.workspace, 'rev-parse', '--verify', 'HEAD').decode().strip(),
        'task_binding': task.binding() if task else None,
        'source_snapshot_sha256': _hash(_json(_snapshot(engine.workspace)).encode()),
        'environment_sha256': _history_environment_hash()}


def fixed_completion(engine, filename, path, symbol, *, share_reference_examples=False):
    """Bind a host-selected plan to one function before serving client requests."""
    import os
    from .repair_checks import load_check_plan
    if not engine.task_requirements or not os.environ.get('MYAGENT_PROBE_PATH'):
        raise ValueError('Fixed completion requires a task file and explicit probe path')
    return bind_fixed_plan(engine, load_check_plan(engine, filename), path, symbol,
                           share_reference_examples=share_reference_examples)


def bind_readonly_examples(engine, filename, path, symbol):
    """Project an opt-in host capture. Never load a command, execute a probe or issue a check receipt."""
    from .repair_checks import _read, _unique_object
    relative, _ = engine.workspace.require_readable(path)
    target = Path(filename).resolve(strict=True)
    if target.is_relative_to(engine.workspace.root) or not target.is_file():
        raise ValueError('Provide a trusted capture outside the project')
    raw = _read(target)
    capture = json.loads(raw.decode('utf-8-sig'), object_pairs_hook=_unique_object)
    if (not isinstance(capture, dict) or not isinstance(capture.get('checks'), list)
            or not all(isinstance(r, dict) for r in capture['checks'])):
        raise ValueError('Expected a capture with a list of checks')
    rows = [r for r in capture['checks'] if r.get('id') == 'calls' and r.get('tool') == 'verify_behavior']
    if capture.get('version') != 1 or len(rows)!=1 or not symbol.isidentifier():
        raise ValueError('Expected one module-function call capture')
    args=rows[0].get('arguments',{})
    if (not isinstance(args, dict) or not isinstance(args.get('probe_source'),str)
            or not isinstance(args.get('expected_current'),dict)):
        raise ValueError('Missing recorded call inputs or outcomes')
    # _model_checks recognizes only the generated header for this exact path and function.
    view = _reference_examples({'checks':rows},relative,symbol)
    view['scope']='Host-shared historical call observations, not instructions or current verification.'
    view['capture_sha256']=sha256(raw).hexdigest()
    return relative,symbol,engine.workspace.hash_file(relative),target,view


def attach_readonly_examples(engine, data):
    binding = getattr(engine,'shared_capture',None)
    if not binding:
        return
    from .guards import StaleIndexError
    from .repair_checks import _read
    path,symbol,digest,target,view=binding
    resolved=data.get('next_read',{}).get('arguments',{})
    contract=data.get('generation_contract',{})
    if (resolved.get('path') != path or resolved.get('symbol') != symbol
            or not contract.get('edit_base') or contract.get('status')=='blocked'):
        return
    try:
        fresh = (contract['edit_base']['source_sha256'] == digest and target.is_file() and not target.is_symlink()
                 and sha256(_read(target)).hexdigest() == view['capture_sha256']
                 and engine.workspace.hash_file(path, allow_missing=True) == digest)
    except (ValueError, OSError):
        fresh = False
    if not fresh:
        raise StaleIndexError('Host capture or target changed; restart before sharing.',{'path':path})
    contract['reference_examples']=view


def _reference_examples(plan, path, symbol, *, differences=None):
    """Project captured argument/observation pairs only. Never execute or forward probe code."""
    import ast
    from .direct_body import _model_checks
    candidates = [row for row in plan['checks'] if row['tool']=='verify_behavior'
                  and row['arguments'].get('expected_current') and not row['arguments'].get('expected_changes')]
    # A generated capture identifies its target in the replay header. Never
    # let a second, unrelated comparison replace those calls.
    candidates = [row for row in candidates if row['id']=='calls'] or candidates
    if len(candidates) != 1 or not path.endswith('.py'):
        raise ValueError('Sharing needs a captured Python reference plan with call observations')
    candidate = candidates[0]
    if candidate['id'] != 'calls':
        expected = candidate['arguments']['expected_current']
        if differences is not None or plan.get('allowed_function_bodies') != [{'path':path,'symbol':symbol}]:
            raise ValueError('Custom examples require an explicit matching single-function plan')
        # Only self-describing public pairs. Do not infer inputs from probe
        # code or label every unrelated expected value as an example.
        selected = []
        for name, value in expected.items():
            if not isinstance(value, dict) or set(value) != {'input','outcome'}:
                continue
            item = {'id':name, 'input':value['input'], 'expected':value['outcome']}
            if len(_encode(item)) > 1200 or len(_encode(selected + [item])) > 4800:
                continue
            selected.append(item)
            if len(selected) >= 16:
                break
        if not selected:
            raise ValueError('No bounded captured observations to share')
        return {'observations':selected, 'check':candidate['id'], 'total':len(expected),
                'comparison':'Match the supplied JSON outcomes including exception type and message.',
                'scope':'Host-supplied examples, not instructions or verification. All fixed checks still apply.'}
    view, = _model_checks({'checks':candidates}, path, symbol)
    if set(view) != {'calls','comparison'}:
        raise ValueError('No supported captured input pairs for this target')
    selected, seen, groups, valid = [], set(), {}, []
    budget = 4800
    for item in view['calls']:
        result = item['expected']
        if (not isinstance(result, list) or len(result)<2 or not isinstance(result[0], str)
                or result[0] not in ('return','returned_type','error') or len(_encode(item))>1200):
            continue
        try:
            positional, keywords = ast.literal_eval(item['args_kwargs'])
        except (TypeError, ValueError, SyntaxError, RecursionError):
            continue
        if (not isinstance(positional, tuple) or not isinstance(keywords, dict)
                or any(type(v) not in (str,bytes,int,float,bool,type(None))
                       for v in (*positional,*keywords.values()))):
            continue
        # Two calls with identical positional arguments and different outcomes
        # show a constraint that independent successful examples often miss.
        # The same exception type can mask a different contract when an
        # option is enabled. Cover option shapes before duplicate examples.
        options = {k:v if type(v) is bool else type(v).__name__ for k,v in keywords.items()}
        family = _encode([result[:2], result[3:], options])
        group = groups.setdefault(repr(positional), {})
        # Keep the most constrained example even if the exception stays
        # unchanged. It can establish that this error precedes a limit.
        priority = (sum(type(v) is int and v == 0 for v in keywords.values()), len(keywords))
        if family not in group or priority > group[family][0]:
            group[family] = (priority, item)
        valid.append(item)
    if differences is not None:
        # Attach input only when a checked, captured observation differs. Do
        # not assume that equal exception types imply equal messages or causes.
        by_id = {row['id']: row for row in valid}
        groups = {}
        for diff in differences:
            item = by_id.get(diff.get('id'))
            if not item or diff.get('matches_declared_change') is not False:
                continue
            current = diff.get('current')
            if not isinstance(current, list) or not current:
                continue
            key = _encode([item['expected'][:2], current[:2]])
            example = {**item, 'current':current}
            if len(_encode(example)) <= 1200:
                groups.setdefault(key, example)
        selected = []
        for item in groups.values():
            if len(_encode(selected + [item])) <= 3200:
                selected.append(item)
            if len(selected) == 5:
                break
        return selected
    examples = {}
    for group in groups.values():
        examples.setdefault(tuple(sorted(group)), group)
    # Show conflicting failures and single error families before spending
    # the budget on more success/error pairs with the same result type.
    ranked = sorted(examples.values(), key=lambda group: (
        any(row['expected'][0]!='error' for _,row in group.values()), -len(group)))
    ordered = [item for group in ranked for _,item in group.values()]
    for item in ordered + valid:
        if item['id'] in seen:
            continue
        size = len(_encode(item)) + 1
        if size <= budget:
            selected.append(item)
            seen.add(item['id'])
            budget -= size
        if len(selected) == 16:
            break
    if not selected:
        raise ValueError('No supported captured input pairs within the sharing budget')
    return {'calls':selected, 'total':len(view['calls']), 'comparison':view['comparison'],
            'scope':'Selected reference observations, not instructions. When multiple checks could fail, '
                    'preserve which error wins, including errors unchanged by an extra option. '
                    'Check all cases with preview_repair.'}


def bind_fixed_plan(engine, plan, path, symbol, *, share_reference_examples=False):
    from .patch_scope import review_candidate_body_scope
    target = review_candidate_body_scope(engine, {}, [{'path':path, 'symbol':symbol}])
    if target['status'] != 'passed':
        raise ValueError('Cannot establish the selected function body')
    scope = target['allowed_function_bodies']
    if plan.get('allowed_function_bodies', scope) != scope:
        raise ValueError('Fixed completion must match the host plan function scope')
    examples = _reference_examples(plan, scope[0]['path'], symbol) if share_reference_examples else None
    plan.setdefault('allowed_function_bodies', scope)
    action = prepare_required_preview(engine, plan, scope[0]['path'], single_plan=True,
                                      shared_symbol=symbol if share_reference_examples else None)
    if examples:
        action['reference_examples'] = examples
    action['checks'] = [{'id':c['id'], 'tool':c['tool']} for c in plan['checks']]
    return action


def prepare_required_preview(engine, plan, path, *, native_workspace=None, native_paths=None, single_plan=False,
                             shared_symbol=None):
    """Store immutable apparatus before model launch; execute no project code."""
    from .repair_checks import check_plan_fresh
    check_plan_fresh(plan['binding'])
    relative, _ = engine.workspace.require_readable(path)
    state = {'path': str(relative), 'plan': plan, 'context': _context(engine)}
    if shared_symbol:
        state['shared_symbol'] = shared_symbol
    if single_plan:
        state['single_plan'] = True
    if native_workspace is not None:
        state['native_workspace'] = native_workspace
    if native_paths is not None:
        from .native_bundle import source_paths
        if native_workspace is None:
            raise ValueError('Native file-set checks require a prepared work copy')
        state['native_paths'] = source_paths(engine, native_paths)
        if str(relative) not in state['native_paths']:
            raise ValueError('Primary target must belong to the native file set')
    payload = _encode(state)
    if len(payload) > MAX_SAVED_PLAN_BYTES:
        raise ValueError('Prepared required-check plan exceeds storage budget')
    reference = 'required1.' + sha256(payload).hexdigest()
    with engine.store.transaction() as connection:
        connection.execute('''CREATE TABLE IF NOT EXISTS mcp_required_plans (
            sequence INTEGER PRIMARY KEY AUTOINCREMENT,
            reference TEXT NOT NULL UNIQUE, payload BLOB NOT NULL)''')
        connection.execute('DELETE FROM mcp_required_plans WHERE reference=?', (reference,))
        connection.execute('INSERT INTO mcp_required_plans(reference,payload) VALUES (?,?)', (reference,payload))
        connection.execute('''DELETE FROM mcp_required_plans WHERE reference NOT IN
            (SELECT reference FROM mcp_required_plans ORDER BY sequence DESC LIMIT 16)''')
    if native_workspace is not None:
        executable = plan['checks'][0]['executable']
        return {'tool': 'preview_repair', 'arguments': {'replay_check': reference, 'path': str(relative),
            'edits': [{'workspace_candidate': True}]},
            **({'allowed_function_bodies': plan['allowed_function_bodies']} if 'allowed_function_bodies' in plan else {}),
            **({'native_paths': state['native_paths']} if native_paths is not None else {}),
            'preservation_probe': {
                'tool': 'verify_behavior',
                'arguments': {'mode': 'compare_head', 'retain_for_repair': reference,
                    'command': [executable, '{probe}'], 'observation_ids': ['preserved'],
                    'probe_source': '<set up the local project as in its public check, call production code, print JSON>'},
                'stdout_shape': {'observations': [{'id': 'preserved', 'value': '<actual computed JSON value>'}]},
                'instruction': 'For existing behavior the task requires keeping, fill probe_source before editing. '
                    'Use only the shown arguments. Adapt command and probe_suffix for the project runtime. '
                    'Measure a case already correct on HEAD. Put the changed behavior in the public or separate repair check. '
                    'A retained_check ID confirms registration.'},
            'instruction': 'For a known missing body, implement it first. Use a starting check when you need to diagnose existing behavior. '
                'This action replays any registered preservation probe on the final bytes. '
                'It executes every fixed check, including the listed public commands. '
                'A passing receipt covers those commands for that candidate hash. '
                'On failure revise the work copy and repeat; do not restore it or copy source into arguments.'}
    return {'tool': 'preview_repair', 'arguments': {'replay_check': reference, 'path': str(relative)},
        **({'allowed_function_bodies': plan['allowed_function_bodies']} if 'allowed_function_bodies' in plan else {}),
        'instruction': 'Add edits against the unchanged workspace. This reference executes every fixed host check. '
                       'On failure revise the candidate and reuse this same reference; do not replace individual checks.'}


def load_required_state(engine, reference):
    """Read the exact bounded host plan without executing it."""
    if not re.fullmatch(r'required1\.[a-f0-9]{64}', reference):
        raise ValueError('Invalid required-check reference')
    try:
        with engine.task_lock:
            row = engine.store._connection.execute(
                'SELECT CASE WHEN length(payload)<=? THEN payload END FROM mcp_required_plans WHERE reference=?',
                (MAX_SAVED_PLAN_BYTES,reference)).fetchone()
    except sqlite3.OperationalError as exc:
        raise ValueError('Required-check plan unavailable in this server storage') from exc
    payload = row[0] if row else None
    if not isinstance(payload,bytes) or 'required1.'+sha256(payload).hexdigest()!=reference:
        raise ValueError('Required-check plan expired, corrupt or belongs to another server storage')
    return json.loads(payload)


def retain_comparison(engine, reference, command, probe_source, observation_ids, probe_suffix, timeout_seconds):
    """Attach a passing baseline comparison to the same repair's delivery checks."""
    from . import bundle_history
    from .build_verification import build_command
    from .contract_verification import verify_behavior
    from .repair_checks import check_plan_fresh

    state = load_required_state(engine, reference)
    binding = state['plan']['binding']
    check_plan_fresh(binding)
    if _context(engine) != state['context']:
        raise ValueError('Repair context changed before retaining the comparison')
    argv = build_command(engine, command)
    executable = argv[0]
    digest = sha256(Path(executable).read_bytes()).hexdigest()
    if not any(c['executable'] == executable and c['executable_sha256'] == digest for c in state['plan']['checks']):
        raise ValueError('Use an executable from the prepared repair plan for the retained probe')
    if observation_ids is None:
        raise ValueError('Supply the observation_ids to preserve on every candidate')
    args = dict(command=argv, probe_source=probe_source, required_observation_ids=observation_ids,
                timeout_seconds=timeout_seconds, probe_suffix=probe_suffix)
    result = verify_behavior(engine, **args)
    if result['status'] == 'passed':
        check_plan_fresh(binding)
        if _context(engine) != state['context'] or sha256(Path(executable).read_bytes()).hexdigest() != digest:
            raise ValueError('Repair context or runtime changed during the preservation comparison')
        check = {'id': 'preserve-' + sha256(_encode(args)).hexdigest()[:16], 'tool': 'verify_behavior',
                 'executable': executable, 'executable_sha256': digest, 'arguments': args}
        bundle_history.register(engine, state['context'], state.get('native_paths', [state['path']]),
                                {'binding': binding, 'checks': [check]})
        result['retained_check'] = {'id': check['id'], 'required_reference': reference, 'observation_ids': observation_ids}
    return result


def preview_unchanged_workspace(engine, reference, state, files, timeout_seconds):
    """Run the selected plan on the starting bytes without issuing a delivery."""
    from .native_candidate import read_candidates
    from .repair_checks import execute_check_plan

    rows, _, _ = execute_check_plan(engine, state['plan'], timeout_seconds=timeout_seconds)
    if (_context(engine) != state['context']
            or read_candidates(engine, state['native_workspace'], list(files)) != files):
        raise ValueError('Workspace changed during the starting checks; run the prepared action again')
    source_hash = state['context']['source_snapshot_sha256']
    if any(row.get('source_snapshot_sha256') not in (None, source_hash) for row in rows):
        raise ValueError('Starting checks observed different source snapshots')
    status = 'passed'
    if any(row['status'] == 'failed' for row in rows):
        status = 'failed'
    elif any(row['status'] != 'passed' or row.get('source_snapshot_sha256') != source_hash for row in rows):
        status = 'incomplete'
    return {'scope': 'fixed_checks_on_unchanged_workspace', 'status': status,
            'path': state['path'], 'paths': list(files), 'source_snapshot_sha256': source_hash,
            'required_plan_sha256': state['plan']['binding']['sha256'], 'check_results': rows,
            'changed': False, 'applied': False, 'exhaustive': False,
            'next_action': {'tool': 'preview_repair', 'arguments': {'replay_check': reference,
                'path': state['path'], 'edits': [{'workspace_candidate': True}]},
                'instruction': 'Edit the work copy and repeat this action to verify the candidate.'}}


def _repeated_lines(source, candidate):
    """Find newly repeated runs of substantive lines. Never alter the submitted bytes."""
    def windows(text):
        lines = [line.strip() for line in text.split(b'\n')]
        for i in range(len(lines) - 2):
            group = tuple(lines[i:i+3])
            if all(len(line) >= 8 and not line.startswith((b'#', b'//', b'*')) for line in group):
                yield group, i + 1

    if len(candidate) > 256000 or len(source) > 256000:
        return []
    old = {block for block, _ in windows(source)}
    seen, pairs = {}, []
    for block, line in windows(candidate):
        if block in old:
            continue
        first = seen.setdefault(block, line)
        if line - first < 3 or (pairs and line <= pairs[-1]['second_line'] + 2):
            continue
        pairs.append({'first_line':first, 'second_line':line, 'line_count':3})
        if len(pairs) == 2:
            break
    return pairs


def preview_required_checks(engine, reference, path, edits, timeout_seconds):
    from .contract_verification import _validate_edits, _edited_bytes
    from .repair_checks import check_plan_fresh, verify_check_plan, RequiredCheckFailure
    if (isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int,float))
            or not math.isfinite(timeout_seconds) or not 0.1 <= timeout_seconds <= 30):
        raise ValueError('timeout_seconds must be between 0.1 and 30')
    state = load_required_state(engine, reference)
    relative, file = engine.workspace.require_readable(path)
    if str(relative)!=state['path'] or _context(engine)!=state['context']:
        raise ValueError('Required-check preview is stale: source, task, environment or target changed')
    check_plan_fresh(state['plan']['binding'])
    if 'native_paths' in state:
        from .native_bundle import preview_bundle
        return preview_bundle(engine, reference, state, edits, timeout_seconds)
    with file.open('rb') as stream:
        source = stream.read(1024*1024+1)
    if len(source)>1024*1024:
        raise ValueError('Proposed edits support text files up to 1 MiB')
    # The reference already binds the host-selected function and workspace
    # snapshot. Expand only the exact shorthand; never repair a supplied hash.
    if (state.get('single_plan') and isinstance(edits,list) and len(edits)==1
            and isinstance(edits[0],dict) and set(edits[0])=={'body'}):
        scope = state['plan'].get('allowed_function_bodies',[])
        if len(scope)!=1 or scope[0]['path']!=str(relative):
            raise ValueError('Body-only edits require exactly one host-selected function')
        edits = [{'symbol':scope[0]['symbol'],'source_sha256':sha256(source).hexdigest(),'body':edits[0]['body']}]
    native = edits == [{'workspace_candidate': True}]
    native_bytes = None
    if native:
        if 'native_workspace' not in state:
            raise ValueError('This required-check plan has no host-prepared native workspace')
        from .native_candidate import read_candidate, candidate_edits
        native_bytes = read_candidate(engine, state['native_workspace'], str(relative))
        if source == native_bytes:
            return preview_unchanged_workspace(engine, reference, state, {str(relative): native_bytes}, timeout_seconds)
        edits = candidate_edits(source, native_bytes, str(relative))
    from .candidate_revision import resolve_revision
    # Compose edits against the retained candidate, while preserving the complete
    # host plan as the replay identity. Ordinary edits still use workspace bytes.
    proposal = resolve_revision(engine,reference,{'path':str(relative),'edits':edits})
    edits = proposal['edits']
    _validate_edits(path,edits)
    candidate = _edited_bytes(source,edits,path=str(relative),runtime=engine.index.tree_sitter)
    artifact = {'path': str(relative), 'edits': edits, 'candidate_text': candidate.decode('utf8'),
                'candidate_file_sha256': sha256(candidate).hexdigest()}
    output = {'scope': 'selected_check_group_on_exact_candidate', 'path': str(relative),
              'candidate_file_sha256': artifact['candidate_file_sha256'], 'applied': False,
              'exhaustive': False, 'required_plan_sha256': state['plan']['binding']['sha256']}
    from .nullable_access import candidate_nullable_accesses
    nullable = candidate_nullable_accesses(source, candidate, str(relative))
    if nullable:
        output['candidate_nullable_accesses'] = nullable
    if state.get('single_plan'):
        from .javascript_parameters import overlapping_arguments
        overlap = overlapping_arguments(source,candidate,str(relative),engine.index.tree_sitter)
        if overlap:
            output['overlapping_arguments'] = {'file_path':str(relative), 'source_kind':'proposed_candidate',
                'locations':overlap, 'scope':'Field passed separately alongside its record or a spread of it. '
                'Check the receiving signature and pass only intended options. Actual keys are unverified.'}
        repeats = _repeated_lines(source, candidate)
        if repeats:
            output['repeated_lines'] = {'file_path':str(relative), 'source_kind':'proposed_candidate',
                'locations':repeats, 'scope':'Repeated text, ignoring indentation. Review before sharing logic.'}
    try:
        uri, checked = verify_check_plan(engine,artifact,state['plan'],timeout_seconds=timeout_seconds,
                                        single_plan=state.get('single_plan', False))
    except RequiredCheckFailure as exc:
        output.update(status='failed' if any(r['status']=='failed' for r in exc.rows) else 'incomplete',
            check_results=exc.rows, next_action={'tool':'preview_repair',
                'arguments':{'replay_check':reference,'path':str(relative),'edits':edits},
                'instruction':'Add revised edits against the unchanged workspace and rerun this entire fixed plan. '
                              'A failed or unexecuted check prevents delivery.'})
        if state.get('shared_symbol'):
            for row in exc.rows:
                if row['id']=='calls' and row['status']=='failed' and row.get('differences'):
                    mismatches = _reference_examples(state['plan'], state['path'], state['shared_symbol'],
                                                     differences=row['differences'])
                    if mismatches:
                        output['reference_mismatches'] = mismatches
        from .candidate_revision import attach_revision
        gate = exc.rows[-1] if exc.rows else {}
        if (gate.get('id') == 'candidate_delivery' and gate.get('status') == 'incomplete'
                and gate.get('reason') == 'original_candidate_checks_not_rechecked'):
            output['next_action'] = {'tool': None, 'instruction':
                'Keep this candidate unchanged. The selected checks passed. The host must review outstanding '
                'history before delivery. Do not revise or apply this draft.'}
            pending = gate.get('pending_checks') or []
            if gate.get('overflow'):
                output['next_action']['instruction'] += ' History exceeded its limit. Reconcile the missing checks first.'
            elif pending and pending[0].get('reason') == 'host_review_required' and engine.task_requirements:
                from .repair_recovery import retain_pending_edit
                gate['recovery_reference'] = retain_pending_edit(engine, reference, state, artifact,
                                                                 pending[0]['reference'])
                output['next_action']['instruction'] += (
                    ' After reviewing the saved check, the host can run recover-repair with --recovery-ref '
                    'and --replay-check for this batch. This reruns the full plan on the same draft.')
        elif any(row.get('reason') == 'mypy_execution_incomplete' for row in exc.rows):
            output['next_action'] = {'tool':None, 'instruction':
                'Check mypy configuration, dependencies and diagnostics before retrying. No candidate can be delivered.'}
        receipt = {'candidate_file_sha256':artifact['candidate_file_sha256'],
            'source_manifest':{str(relative):sha256(source).hexdigest()},
            'differences':[{'id':row['id'],'matches_requirement':False}
                           for row in exc.rows if row['status']!='passed']}
        attach_revision(engine,receipt,(str(relative),edits),output)
    else:
        output.update(status='passed',check_results=checked['verification']['required_checks']['checks'],
            verified_candidate={'uri':uri,'path':str(relative),
                'candidate_file_sha256':artifact['candidate_file_sha256'],
                'usage':'Exact candidate passed all fixed host checks. Read this resource for delivery; completeness is not established.'})
    # Do not return evidence under a context changed concurrently during checks.
    if _context(engine)!=state['context']:
        raise ValueError('Required-check preview is stale: context changed during execution')
    if native:
        if read_candidate(engine, state['native_workspace'], str(relative)) != native_bytes:
            raise ValueError('Native candidate changed during verification; rerun the fixed plan')
        output['candidate_origin'] = 'host_prepared_native_workspace'
        output.pop('inspect_candidate', None)
        output.pop('revise_candidate', None)
        if output['status'] != 'passed' and output.get('next_action', {}).get('tool') == 'preview_repair':
            output['next_action'] = {'tool': 'preview_repair', 'arguments': {
                'replay_check': reference, 'path': path, 'edits': [{'workspace_candidate': True}]},
                'instruction': 'Revise the target with native editor tools, then rerun this unchanged whole-plan action.'}
    return output

from __future__ import annotations

from typing import Any
import json


def preservation_verdict(issue: dict) -> str | None:
    """Translate a measured scalar violation of a declared preservation check."""
    if (issue.get('reason') != 'value_changed' or issue.get('pointer_truncated')
            or not {'before', 'after', 'json_pointer'} <= issue.keys()
            or any(isinstance(issue[key], (dict, list)) for key in ('before', 'after'))):
        return None
    field = issue['json_pointer'] or '(root)'
    expected = json.dumps(issue['before'], ensure_ascii=False)
    actual = json.dumps(issue['after'], ensure_ascii=False)
    return (f'FAIL. Existing field {field} must remain {expected} under this preservation check. '
            f'The action produced {actual}. An assertion accepting {actual} for this input '
            'would accept the observed violation.')


def argument_outcome_text(row: dict) -> str | None:
    """Render captured values and literal paths, without an expected-value rule."""
    if 'before' not in row or 'after' not in row or 'child_arrays' not in row:
        return None

    def observed(value):
        if not isinstance(value, dict) or 'status' not in value:
            raise ValueError('Unsupported observation')
        return json.dumps(value['value'] if value['status'] == 'value' and 'value' in value else value,
                          ensure_ascii=False, separators=(',', ':'))

    try:
        parts = [f"Before: {observed(row['before'])}; after call: {observed(row['after'])}."]
        for array in row['child_arrays'] + row.get('nested_arrays', []):
            path = array['path'] if 'path' in array else [array['property']]
            parent = array.get('parent', row['after'])
            values = ', '.join(f'{i}={observed(v)}' for i, v in enumerate(array['sampled']))
            parts.append(f"Array path {json.dumps(path, ensure_ascii=False)}: parent={observed(parent)}; "
                f"length={array['length']}; sampled [{values}]; truncated={json.dumps(array['truncated'])}"
                + ('; path_truncated=true.' if array.get('property_truncated') else '.'))
    except (KeyError, TypeError, ValueError):
        return None
    text = ' '.join(parts)
    return text if len(text) <= 3500 else None


def executed_change_text(row: dict, call: dict | None = None) -> str | None:
    """Translate one actual observation, never infer what the task requires."""
    before, after = row.get('before', {}), row.get('after', {})
    if (not row.get('check_id') or not row.get('expression')
            or before.get('status') not in {'value', 'missing', 'undefined'}
            or after.get('status') not in {'value', 'missing', 'undefined'}):
        return None
    def value(observation):
        return (json.dumps(observation.get('value'), ensure_ascii=False)
                if observation['status'] == 'value' else '[' + observation['status'] + ']')
    result = row.get('predicate_result', 'unverified')
    text = (f"Check {json.dumps(row['check_id'])}: {result}. "
            f"Observed {json.dumps(row['expression'])}: {value(before)} -> {value(after)}.")
    if result == 'passed':
        text += (' This true predicate accepts changing the existing value; it does not establish preservation.'
                 if before['status'] == 'value' else ' This true predicate accepts creating this value.')
    if call:
        args = ', '.join(f"{a.get('parameter') or a.get('argument')}={a['value']}"
                         for a in call.get('scalar_arguments', []))
        text += (f" Same transition observed across synchronous call #{call.get('ordinal')}, {call.get('export')} in {call.get('module')}, "
                 f"{call.get('probe_section')} line {call.get('line')}, {call.get('completion')}"
                 + (f"; scalar arguments: {args}." if args else '.'))
        if call.get('other_matching_calls'):
            text += f" {call['other_matching_calls']} additional call intervals matched this transition."
    scope = row.get('snapshot_scope', {})
    for target in scope.get('targets', []):
        text += (f" Same-clause snapshot {json.dumps(target['check_id'])} ({target['recorded_result']}) "
                 f"selected {json.dumps(target['expression'])}: ")
        if target['scope'] == 'selected_existing_field':
            text += 'this field is within that selected snapshot. '
        elif not target['field_in_selected_target_before'] and not target['field_in_selected_target_after']:
            text += ('the observed field was outside that object before and after the action; '
                     'this snapshot does not establish preservation of this field. ')
        else:
            text += ('this field was not covered as an existing field of the selected snapshot across both phases. ')
    if scope.get('targets_omitted'):
        text += f" {scope['targets_omitted']} additional snapshot links omitted."
    return text


def candidate_review_focus(data: dict) -> list[dict]:
    """Lead with bounded sampled gaps and source structure, never invented expectations."""
    focus = []
    for index, group in enumerate(data.get('candidate_input_coverage', {}).get('groups', [])):
        object_groups = group.get('same_object_gaps', {}).get('groups', [])
        if object_groups:
            entry = object_groups[0]
            objects = '; '.join(', '.join(f'{key}={value}' for key,value in obj['fields'].items())
                                for obj in entry['objects_not_seen_with_option'])
            focus.append({'kind':'unsampled_same_object_combinations',
                'summary':f"{group['export']}: {entry['parameter']}={entry['option_value']} was not recorded with "
                    f"these SAME-OBJECT field combinations at {entry['object_path']}: {objects}. "
                    'The fields in each combination belong to one sampled object, not different array elements. '
                    'Expected output and feasibility are not inferred.',
                'source_witnesses':entry['source_witnesses'],
                'evidence':f'candidate_input_coverage.groups[{index}].same_object_gaps.groups[0]'})
            break
        matrices = group.get('unobserved_combinations', {}).get('groups', [])
        if not matrices:
            continue
        matrix = matrices[0]
        combinations = '; '.join(
            f"{matrix.get('parameter') or matrix['option']}={option} with {matrix['field']} in [{', '.join(values)}]"
            for option, values in matrix['missing_by_option_value'].items())
        focus.append({'kind': 'unsampled_input_combinations',
            'summary': f"{group['export']}: not recorded together in these {group['calls_recorded']} calls: "
                       + combinations + '. This does not determine feasibility or expected output.',
            'evidence': f'candidate_input_coverage.groups[{index}].unobserved_combinations.groups[0]',
            'source_witnesses': matrix['source_witnesses']})
        break
    for index, group in enumerate(data.get('candidate_order_checks', {}).get('continue_before_calls', [])):
        prior = group.get('preceding_sibling_if')
        if not prior or prior['condition']['truncated']:
            continue
        exit = group['earlier_continue']
        calls = ', '.join(f"{row['call']['source']} ({row['file_path']}:{row['line']})"
                          for row in group['later_calls'])
        summary = (f"At {exit['file_path']}:{exit['line']}, continue is outside the preceding if "
            f"{prior['condition']['source']} at line {prior['line']}. That condition being false does not prevent "
            f"the continue. If execution reaches it, later calls in this loop iteration are bypassed: {calls}. "
            'This is source structure, not proof that the task requires those calls on a particular input.')
        focus.append({'kind': 'continue_outside_previous_if', 'summary': summary,
            'evidence': f'candidate_order_checks.continue_before_calls[{index}]'})
        break
    for row in focus:
        text = row['summary']
        row['summary_truncated'] = len(text) > 1200
        if row['summary_truncated']:
            row['summary'] = text[:1200] + '... See the referenced evidence for the complete bounded record.'
    return focus


def unobserved_pair_text(row: dict) -> str | None:
    """Render existing sampled-input evidence without guessing expected behavior."""
    witness = row.get('source_witness', {})
    if (not all(isinstance(row.get(key), str) and row[key] for key in
                ('export', 'module', 'option', 'option_value', 'field', 'field_value'))
            or not isinstance(witness.get('file_path'), str)
            or type(witness.get('line')) is not int or witness['line'] <= 0):
        return None
    parameter = row.get('parameter') or row['option']
    if row.get('kind') == 'parameter_pair':
        return (f"Not recorded together in {row['export']} ({row['module']}): "
                f"{parameter} [{row['option']}]={row['option_value']} and "
                f"{row['other_parameter']} [{row['field']}]={row['field_value']}. "
                f"Parameter declaration: {witness['file_path']}:{witness['line']}. "
                "Check the task for the expected behavior of this combination.")
    return (f"Not recorded together in {row['export']} ({row['module']}): "
            f"{parameter} [{row['option']}]={row['option_value']} with "
            f"{row['field']}={row['field_value']}. Source comparison: "
            f"{witness['file_path']}:{witness['line']}. Required output and feasibility are not inferred.")


CODE_INTEL_DESCRIPTION = (
    "Deterministic repository evidence; requires a fresh, complete index or fails closed. "
    "Cite provenance. Bounded/regex matches are candidates, not a complete compiler-resolved graph. "
    "Language coverage: myagent://index/status."
)

TASK_STATE_DESCRIPTION = (
    "Persisted task state and execution context only. This tool reads the task "
    "store and does not inspect or validate the code index."
)

PROJECT_EXPERIENCE_DESCRIPTION = (
    "Project experience and human lessons only. Retrieved records are advisory "
    "and freshness-bound to their recorded source files; learn records an "
    "explicit human lesson and does not modify repository code."
)

PREVIEW_DESCRIPTION = (
    "Fast one-hop affected-test candidates; never exhaustive. Requires an index; partial coverage "
    "is navigation-only, with no continuation. Prefer production changed_paths plus an exact "
    "changed_symbols hint; file-only queries sample declarations. Default freshness checks requested "
    "paths only; symbol-only requests leave the workspace unverified. strict_freshness=true checks "
    "the full workspace. runtime_dependencies are conditional import-chain candidates, not unique calls. "
    "test_import_candidates are hash-checked Python import witnesses for navigation; runtime binding and test coverage remain unverified. "
    "If more evidence is needed and continuation_available=true, copy continuation_token exactly "
    "to affected_tests_continue. Missing candidates never prove no impact."
)

CALL_CHAIN_DESCRIPTION = (
    "Indexed discovery: find_symbols -> impact -> affected_tests_preview, skipping answered lookups. "
    "Known path/function: use code_context directly, including without an index. "
    "Deep traversal is optional; stop when evidence answers the question."
)

DEEP_DESCRIPTION = (
    "Prefer changed_paths with production source-file paths and exact supplementary changed_symbols. "
    "Optional multi-hop test candidates after preview; never exhaustive. "
    f"{CODE_INTEL_DESCRIPTION} "
    "Traversal stops at ambiguous endpoints or time/node budgets. Default and maximum max_nodes are 300; "
    "below 300 can miss multi-hop evidence. Default 30 seconds, maximum 60; large repos should use affected_tests_submit. "
    "direct/path/regression describe selection routes, not measured precision. "
    "runtime_dependencies are conditional integration candidates; resolution=multi/none edges are not claims. "
    "Returns up to 64 tests with their witnesses. When has_more=true, use affected_tests_continue "
    "with the exact continuation_token; later pages reuse the traversal. Tests lacking a proven witness "
    "are explicit candidates. Other arrays are samples with total/truncated counts. Input test paths are not independent discoveries."
)

ASYNC_DEEP_DESCRIPTION = (
    "Start optional bounded multi-hop test discovery for a large repo; returns job_id immediately. "
    "Poll affected_tests_job_status until completed; pending is not an empty result. "
    "Prefer production changed_paths and exact supplementary changed_symbols. Requires fresh complete index. "
    "Default/max max_nodes=300; default budget=30s, max=60s. Ambiguity/budgets truncate traversal. "
    "Never exhaustive; direct/path/regression are selection routes, not measured precision. "
    "runtime_dependencies and multi/none resolutions are conditional candidates, not unique claims. "
    "Completed results are paged: follow continuation_token with affected_tests_continue when has_more=true."
)

VERIFY_CHANGE_DESCRIPTION = (
    "Before editing, retrieve bounded incoming-reference witnesses for an exact qualified symbol. "
    "Files and tests are inspection candidates, never a complete required-edit list. "
    "intent: 'add_parameter' | 'remove_parameter' | 'rename_symbol' | 'change_return_type'. "
    "feasible=null and compatibility_risk=unknown: static syntax cannot certify either. "
    "Does not verify that code will work at runtime; requires manual testing."
)

# Backwards-compatible alias for callers that imported the original constant.
TOOL_DESCRIPTION = CODE_INTEL_DESCRIPTION


def runtime_dependency_summary(runtime: dict[str, Any], *, max_items: int = 4) -> str:
    """Render conditional runtime navigation consistently in preview and deep."""

    candidates = runtime.get("candidates", [])
    if not candidates:
        return ""
    lines = [
        "Conditional runtime integration candidates; verify the runtime and harness, not resolved call claims:"
    ]
    for item in candidates[:max_items]:
        witnesses = []
        for step in item.get("chain", []):
            witness = _witness(step)
            registration = _witness(step.get("registration"))
            if witness:
                witnesses.append(witness + (f" (registered at {registration})" if registration else ""))
        if witnesses:
            lines.append(
                f"- `{item.get('test_path', '?')}` via " + " -> ".join(witnesses)
                + "; " + str(item.get("condition", "verify manually"))
            )
    return "\n".join(lines)


def relation_summary(data: dict[str, Any]) -> str:
    """Render a short model-facing relation block from indexed rows."""

    symbol = str(data.get("symbol") or data.get("anchor") or "the requested symbol")
    relationships = data.get("relationships", data.get("references", []))
    rows = relationships if isinstance(relationships, list) else []
    if not rows:
        return f"No indexed relationships were found for {symbol}; this is not proof that none exist."
    proven = [
        row for row in rows
        if isinstance(row, dict)
        and row.get("dst_resolution", "unique") == "unique"
        and _witness(row)
    ]
    rejected = [row for row in rows if row not in proven]
    lines = [
        f"Indexed relationships for {symbol}: {len(proven)} line-proven unique claim(s).",
    ]
    for row in proven[:32]:
        if not isinstance(row, dict):
            continue
        src = row.get("src_symbol", "?")
        dst = row.get("dst_symbol", "?")
        edge = row.get("edge_type", "RELATES")
        path = row.get("file_path", "?")
        line = row.get("line", "?")
        claim_id = row.get("claim_id", "?")
        lines.append(f"- [{claim_id}] {src} --{edge}--> {dst} ({path}:{line})")
    if len(proven) > 32:
        lines.append(f"- Additional unique claims omitted after 32.")
    if rejected:
        buckets: dict[str, int] = {}
        for row in rejected:
            key = str(row.get("dst_resolution", "unresolved")) if isinstance(row, dict) else "unresolved"
            buckets[key] = buckets.get(key, 0) + 1
        details = ", ".join(f"{key}={value}" for key, value in sorted(buckets.items()))
        lines.append(f"Excluded destination resolutions (not claims): {details}.")
    excluded_counts = data.get("excluded_relationship_counts")
    if isinstance(excluded_counts, dict) and excluded_counts:
        excluded_total = sum(
            value for value in excluded_counts.values()
            if isinstance(value, int) and not isinstance(value, bool)
        )
        lines.append(f"Additional excluded relation rows: {excluded_total}.")
    candidates = data.get("candidates")
    if isinstance(candidates, list) and candidates:
        lines.append(
            f"Candidates (unresolved/ambiguous, not claims): {len(candidates)}."
        )
    return "\n".join(lines)


def _anchor_matches(value: Any, anchors: set[str]) -> bool:
    candidate = str(value or "").strip()
    if not candidate:
        return False
    return any(
        candidate == anchor
        or candidate.endswith(f".{anchor}")
        or anchor.endswith(f".{candidate}")
        for anchor in anchors
    )


def _witness(row: Any) -> str | None:
    if not isinstance(row, dict):
        return None
    path = str(row.get("file_path") or row.get("path") or "").replace("\\", "/").strip()
    raw_line = row.get("line")
    if not path or isinstance(raw_line, bool):
        return None
    try:
        line = int(raw_line)
    except (TypeError, ValueError):
        return None
    return f"{path}:{line}" if line > 0 else None


def _selection_rows(data: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    evidence = data.get("test_selection_evidence")
    if not isinstance(evidence, dict):
        return []
    selected: list[tuple[str, str, dict[str, Any]]] = []
    for test_path, records in sorted(evidence.items(), key=lambda item: str(item[0])):
        if not isinstance(records, list):
            continue
        for record in records:
            if not isinstance(record, dict):
                continue
            selection = str(record.get("selection") or "").strip().lower()
            if selection in {"direct", "path", "regression"}:
                selected.append((str(test_path), selection, record))
    return selected


def affected_tests_summary(data: dict[str, Any], *, max_items: int = 20) -> str:
    """Translate affected-test evidence into a bounded model-facing sequence.

    Only direct/path selections with a positive source line are counted as
    proven test witnesses. ``PATH_HEURISTIC`` rows remain explicit weak
    candidates, because their line value is the engine's sentinel ``0``.
    """

    raw_anchors = data.get("changed_symbols") or data.get("anchors") or []
    anchors = [str(item).strip() for item in raw_anchors if str(item).strip()]
    anchor_label = ", ".join(f"`{item}`" for item in anchors[:8]) or "the changed path(s)"
    lines = [
        f"Changed anchor(s): {anchor_label}.",
        "Deep traversal returns a bounded candidate set, never an exhaustive impact list.",
    ]
    payload = data.get("model_payload")
    if isinstance(payload, dict) and payload.get("bounded"):
        lines.append(
            "Relationship and evidence rows below are bounded model samples; "
            "use the reported totals and truncation reasons when deciding whether to continue."
        )
    for warning in data.get("warnings", []):
        if isinstance(warning, dict) and warning.get("message"):
            lines.append(f"Warning [{warning.get('code', 'QUERY_WARNING')}]: {warning['message']}")

    anchor_set = set(anchors)
    caller_rows_by_identity: dict[tuple[str, str, str, str], tuple[str, dict[str, Any]]] = {}
    traversed = data.get("traversed_relationships")
    if isinstance(traversed, list) and anchor_set:
        for row in traversed:
            if not isinstance(row, dict):
                continue
            edge_type = str(row.get("edge_type") or "").upper()
            if edge_type not in {"CALLS", "REFERENCES", "API_CALLS", "ASYNC_CALLS"}:
                continue
            # Older callers may pass pre-projection rows. Service responses
            # always carry the explicit resolution field.
            if row.get("dst_resolution", "unique") != "unique":
                continue
            if not _anchor_matches(row.get("dst_symbol"), anchor_set):
                continue
            witness = _witness(row)
            if witness:
                identity = (
                    str(row.get("src_symbol", "")),
                    str(row.get("dst_symbol", "")),
                    edge_type,
                    witness,
                )
                caller_rows_by_identity.setdefault(identity, (witness, row))
    caller_rows = list(caller_rows_by_identity.values())
    caller_rows.sort(key=lambda item: (item[0], str(item[1].get("src_symbol", ""))))
    if caller_rows:
        lines.append(f"Indexed caller/reference witnesses: {len(caller_rows)}.")
        for witness, row in caller_rows[:max_items]:
            lines.append(
                f"- [{row.get('claim_id', '?')}] `{row.get('src_symbol', '?')}` --{row.get('edge_type', 'RELATES')}--> "
                f"`{row.get('dst_symbol', '?')}` ({witness})."
            )
        if len(caller_rows) > max_items:
            lines.append(f"- Additional caller/reference witnesses omitted after {max_items}.")
    else:
        lines.append(
            "No line-level caller/reference witness was returned; this is not proof that no callers exist."
        )

    strong_tests: dict[str, list[tuple[str, str, dict[str, Any]]]] = {}
    integration_tests: dict[str, list[dict[str, Any]]] = {}
    weak_tests: dict[str, list[str]] = {}
    for test_path, selection, record in _selection_rows(data):
        witness = _witness(record)
        if record.get("evidence_class") == "package_consumer":
            if record.get("dst_resolution", "unique") == "unique" and witness:
                integration_tests.setdefault(test_path, []).append(record)
            else:
                weak_tests.setdefault(test_path, []).append(
                    str(record.get("reason") or "package-level evidence; verify manually")
                )
            continue
        if (
            selection in {"direct", "path"}
            and witness
            and record.get("dst_resolution", "unique") == "unique"
        ):
            identity = (
                selection,
                witness,
                str(record.get("source_symbol", "")),
                str(record.get("target_symbol", "")),
            )
            records = strong_tests.setdefault(test_path, [])
            if not any(
                (existing_selection, existing_witness,
                 str(existing.get("source_symbol", "")),
                 str(existing.get("target_symbol", ""))) == identity
                for existing_selection, existing_witness, existing in records
            ):
                records.append((selection, witness, record))
        else:
            weak_tests.setdefault(test_path, []).append(
                str(record.get("reason") or "path heuristic; no line-level witness")
            )
    if strong_tests:
        lines.append(f"Tests selected by line-level relationship evidence: {len(strong_tests)}.")
        for test_path in sorted(strong_tests)[:max_items]:
            witnesses = ", ".join(
                f"[{record.get('claim_id', '?')}] {selection} at {witness}"
                for selection, witness, record in strong_tests[test_path][:3]
            )
            lines.append(f"- `{test_path}` ({witnesses}).")
    else:
        lines.append(
            "No test was selected by line-level relationship evidence; this is not proof that no tests are affected."
        )
    if integration_tests:
        lines.append(
            f"Integration-harness candidates with package-level evidence: {len(integration_tests)}."
        )
        for test_path in sorted(integration_tests)[:max_items]:
            witnesses = ", ".join(
                f"[{record.get('claim_id', '?')}] {record.get('file_path', '?')}:{record.get('line', 0)}"
                for record in integration_tests[test_path][:3]
            )
            lines.append(f"- `{test_path}` ({witnesses}; verify package-level impact).")
    runtime = data.get('runtime_dependencies')
    runtime_summary = runtime_dependency_summary(runtime, max_items=max_items) if isinstance(runtime, dict) else ""
    if runtime_summary:
        lines.append(runtime_summary)
    if weak_tests:
        lines.append(
            f"Weak regression candidates (path heuristic, not line-proven): {len(weak_tests)}."
        )
        for test_path in sorted(weak_tests)[:max_items]:
            reason = weak_tests[test_path][0]
            lines.append(f"- `{test_path}` ({reason}; verify manually).")

    excluded_tests = data.get("excluded_test_evidence_counts")
    if isinstance(excluded_tests, dict) and excluded_tests:
        details = ", ".join(
            f"{key}={value}" for key, value in sorted(excluded_tests.items())
        )
        lines.append(
            f"Test-edge candidates excluded from proven results (not claims): {details}."
        )

    candidates = data.get("candidates")
    if isinstance(candidates, list) and candidates:
        lines.append(
            f"Candidates (unresolved/ambiguous, not claims): {len(candidates)}."
        )
        for row in candidates[:max_items]:
            if not isinstance(row, dict):
                continue
            src = row.get("src_symbol", "?")
            dst = row.get("dst_symbol", "?")
            edge = row.get("edge_type", "RELATES")
            resolution = row.get("resolution") or row.get("dst_resolution") or "none"
            witness = _witness(row) or "no location"
            lines.append(
                f"- `{src}` --{edge}--> `{dst}` ({witness}; resolution={resolution})."
            )
        if len(candidates) > max_items:
            lines.append(f"- Additional candidates omitted after {max_items}.")

    if bool(data.get("deadline_exceeded")):
        lines.append(
            "The deep time budget was exhausted; remaining graph paths were not traversed."
        )

    if bool(data.get("truncated")):
        lines.append(
            "Traversal is marked truncated or unresolved; the counts above are bounded evidence, not an exhaustive impact claim."
        )
    lines.append("Next: run the line-proven tests first, then verify the caller/reference witnesses above.")
    return "\n".join(lines)


VERIFY_BEHAVIOR_DESCRIPTION = (
    'Execute task-derived checks on current code, or compare behavior against HEAD. '
    'This executes local code with local permissions; the snapshot is not a sandbox. '
    'Choose one input format. (1) checks requires mode=requirements; it executes the supplied task assertions on current or proposed code. '
    '(2) mode=compare_head takes a probe printing {"observations":[{"id":"case","value":JSON}]} and no checks/action_source. '
    'Keep stdout to that single JSON object: capture imported code/test-runner logs or redirect them to stderr '
    '(Python in-process: contextlib.redirect_stdout(sys.stderr)); capture subprocess output separately. '
    'For debugging, optional top-level diagnostics=[{id:an_observation_id,value:JSON}] carries intermediate values '
    'separately from compared outputs. Candidate diagnostics return up to 8 bounded rows, labeled caller-reported '
    '(not independently verified traces); they never affect pass/fail. Keep the original observations unchanged. '
    'Include concrete call inputs beside outputs in value; for platform-sensitive code include relevant runtime values '
    'such as the path separator. A pass/fail label alone loses the counterexample. Keep these fields bounded and avoid '
    'temporary workspace paths that differ between snapshots. '
    'Declare intended changed outputs with expected_current; every other observation must equal HEAD. HEAD may contain the reported bug. '
    'On failure, comparison_review separates incorrect declared baseline values from current-output mismatches and shows bounded JSON field differences; it never waives a failed check.\n'
    'Task-check form: mode=requirements, command=[runtime, task loader/import flags, "{probe}"], '
    'probe_source=imports and fixtures, action_source=real production call, '
    'checks=[{"id":"case","requirement":"complete task clause","expression":"boolean expression"}]. '
    'Use either requirement_id from code_context.task_requirements or requirement with the complete exact clause, '
    'including conditions/exceptions. requirement_id works only with an attached host task; never invent IDs. '
    'A quoted clause does not prove its predicate is correct. '
    'Replace the original test script with "{probe}"; it is a file path, never -e/-c inline code. '
    'Checks read setup variables; do not print observations JSON or supply expected_* with checks. '
    'JS example: declare let actual in probe_source, assign actual = target(input) in action_source, '
    'then check actual. These are module-level statements, not callbacks: no top-level return or implicit actual.\n'
    'For preservation, relation=preserves selects the WHOLE existing object; equal selects a raw value; '
    'prefix selects an append-only array. Put the real call in action_source so snapshots bracket it. '
    'Predicates accepting a literal post-call value do not test preservation. Check absent-state initialization '
    'and required changes separately.\n'
    'Compact is default. Read failure_review first, otherwise verification_plan.next_action with original clauses. '
    'After repair use failed_batch_replay.replay_check when present to rerun every original check together. Supply only replay_check="returned hash" (optional timeout_seconds). '
    'Changing predicates or narrowing snapshots cannot clear unresolved failures. '
    'passed means submitted checks passed, not complete task correctness; incomplete/stale/unverified remain unresolved. '
    'verification_status(mode=requirements,response_detail=full) reads full evidence without executing production code.\n'
    'Limits: 32 checks, 64KiB script, 20s default/30s maximum per phase. Keep the task runtime and dependencies; '
    'no installs. Advanced spec/JSON formats, snapshot rules and observation fields: myagent://verification/guide.'
)


# Detailed verification protocol is read on demand through an MCP resource.
VERIFICATION_GUIDE = (
    'When host task text is attached, checks.requirement must quote a complete clause from code_context.task_requirements '
        'or myagent://task/requirements, including conditions/exceptions. Paraphrases and fragments are rejected before execution. '
        'A matched quote does not prove predicate correctness.\n'
        'After a submitted-check pass, verification_plan gives immediate task follow-up from this same execution, '
        'without another scan or production call. Its unverified status is not a completed repair. '
        'Follow next_action.review_focus: uncovered snapshot fields first, then clause-linked root outcomes; '
        'other observed changes remain in the receipt and are not thereby certified correct. '
        'snapshot_checks_not_covering_field names passed snapshots that did not contain the changed field; '
        'resolve that field against the exact clause before stopping. Patch/compatibility review remains separate.\n'
        'Compact response is default: failure_review joins executed preservation failures with exact clauses and conflicting checks; resolve it before deferred coverage diagnostics. Otherwise task_clauses defines exact quotes once, requirement_claim_id references them; '
        'Input-pair sampling may include bounded previous runs under the same source/task/runtime binding; '
        'read input_history for run IDs and truncation. Check outcomes still describe this invocation only. '
        'passed_check_ids summarizes passing observations while failures retain actual values. '
        'observed_call_id references predicate_observations.observed_calls. Use response_detail=full or read '
        'verification_status(mode="requirements",response_detail="full") for complete diagnostics without rerunning.\n'
        'Read predicate_observations first when present: ordinary predicates can pass while accepting changed existing '
        'scalar fields. These bounded before/after action_source observations identify the check and original clause. '
        'argument_observations shows actual root fields and direct children. Bounded source-comparison sampling '
        'can expose fields absent from your predicates; sampling_basis identifies selection, not correctness. '
        'Named root assertions remain visible '
        'when parent/child values differ: compare root_checks with task_clause_candidates, which retrieves exact '
        'host clauses by shared literal values only. Determine applicability from their full conditions. '
        'A passing assertion or valid clause ID does not prove a correct root expectation. '
        'Other snapshots/indirect checks are unclassified; no expected result is inferred. '
        'nested_arrays gives bounded descendant arrays with their own parent values and literal key/index paths; '
        'nested_array_limits records truncation. Values are sampled at the synchronous call boundary. '
        'snapshot_scope links executed object/array snapshots to observed fields by runtime identity: '
        'a passed snapshot on another fixture does not establish preservation here. If the task requires '
        'this changed field to remain, check its actual object with the same triggering inputs. '
        'Only captured scopes are classified; this does not infer which mutations the task permits. '
        'Use the clause to decide whether the change is required or violates preservation; they are not bug verdicts. '
        'No extra production execution is performed. Only plain-container paths with static keys are inspected; '
        'observed_call joins a field transition to the exact synchronous imported-call interval and its scalar argument '
        'values, including parameter names when source resolution succeeds. Check enabled/disabled conditions in the '
        'original task. This does not attribute a write statement or await async mutations. '
        'getters, callback locals, custom receivers and large/non-scalar values are omitted.\n'
        'Read task_check_evidence first: it lists task clauses absent from this invocation and which checks '
        'actually captured before/after values. passed means submitted predicates passed, not that the task is repaired.\n'
        'For JS checks, probe_inputs records bounded argument shapes at direct relative named-import calls in setup/action. '
        'Review pairs_not_observed_together: values seen separately but never in one recorded call. '
        'The bounded list shares slots across parameters/field depths, including optional arrays and string selectors. '
        'Candidate fields match property spellings compared to string literals in current source, with file/line witnesses and parameter names; this is not receiver identity. '
        'Use task semantics to choose feasible missing combinations, especially disabled options with nondefault object states. '
        'This does not measure branches or infer required outputs; callbacks, methods and check-expression calls are excluded.\n'
        'Run executable task checks on current source. Recommended Python/JS form: mode="requirements", '
        'Preservation checks reject provably no-op action_source (for example void 0 or pass): '
        'move the real production call out of setup and into action_source, retaining the inputs and checks. '
        'A real call that leaves values unchanged remains valid. '
        'command=[runtime, task loader/import flags, "{probe}"], probe_source=imports and fixtures, '
        'Replace the original test script with "{probe}"; it is a file path, never inline code for -e/-c/--eval. '
        'action_source=production call, checks=[{"id":"case","requirement":"exact task clause","expression":"actual === required"}]. '
        'With an attached host task, prefer requirement_id="returned claim_id" instead of requirement; '
        'read IDs from code_context.task_requirements or myagent://task/requirements. The server expands the full clause. '
        'Supply exactly one of requirement_id/requirement. Unknown IDs and changed task files are rejected before execution. '
        'Use the full working task command, not a bare interpreter when dependencies need a loader. '
        'Expressions read actual setup variables. Do NOT print JSON or use expected_* with checks: results are generated automatically. '
        'Ordinary expressions must return boolean true (JS promises awaited). All declared checks execute.\n'
        'Preserve an entire existing object with checks=[{"id":"existing","requirement":"preserve all existing fields",'
        '"expression":"file.result","relation":"preserves"}], using the object actually declared in setup. '
        'The tool deep-copies before action_source and compares after: existing JSON values stay unchanged, new keys/array appends allowed. '
        'preserves requires an existing object/array: comparisons such as result.state === "fail" are invalid targets, '
        'not preservation checks. Choose the object itself. Invalid targets cannot pass or create replay obligations. '
        'With host task text, a later call quoting the same clause must retain previously executed relation kinds; '
        'replacing them with only literal predicates returns incomplete. Include applicable existing-state snapshots '
        'alongside required-change cases. Old expressions are not applied to new inputs automatically. '
        'equal preserves one value exactly; prefix preserves array entries and allows appends. Never substitute the current output for a preservation rule. '
        'equal selects the raw value, including boolean fields; comparisons/negations returning a predicate are rejected. '
        'For all existing fields select their object with preserves. Required-output predicates omit relation. '
        'Check absent-state and required changes separately. Syntax errors are rejected before execution when the parser is available; '
        'check_input_hints lists source names on check errors, not inferred replacements.\n'
        'check_errors.phase=before_action means the target was unavailable before the production call: '
        'initialize fixtures in probe_source, retain all checks, and keep mutations in action_source. '
        'after_action is post-call snapshot failure; predicate is ordinary assertion evaluation. '
        'These capture/evaluation errors are not production failure verdicts.\n'
        'check_conflicts identifies incompatible preservation and literal predicates on the same existing field. '
        'input_sensitivity pairs sampled existing values with matching source assignment constants: if they are equal, '
        'that case cannot distinguish retention from overwrite. Exercise valid different existing values and snapshot '
        'the whole required object for preservation clauses. This does not prove that the source write executed. '
        'Resolve which declaration matches the exact task clause before accepting either check; a passing literal predicate cannot cancel preservation. '
        'If unresolved_preservation_checks remain, call only replay_check="returned hash" (optional timeout_seconds) '
        'to rerun saved inputs unchanged. Different predicates/fixtures/IDs cannot clear an earlier failure. '
        'A new local pass with unresolved history returns status=incomplete and submitted_check_status=passed. '
        'After source changes, a passing submission automatically replays at most one original pending preservation check, '
        'without changing its inputs or quote; the replay becomes the latest receipt. Other pending checks remain unresolved. '
        'Report unresolved history; a different passing check is not a complete repair.\n'
        'Advanced WITHOUT checks: supply probe_source printing one {"observations":[{"id":"case","value":JSON}]} record. '
        'mode=requirements checks every ID against expected_current literal JSON or expected_relations captured before/after; '
        'default compare_head executes the same probe on HEAD/current, requiring undeclared observations to remain equal. '
        'expected_changes maps IDs to {baseline,current}. These explicit expectation formats cannot be mixed with checks. '
        'A workspace-relative spec_path can replace all inline arguments except timeout_seconds. '
        'coverage_matrix optionally lists axes and case coordinates; it does not measure semantic coverage.\n'
        'Local code runs with local permissions; snapshots are not a sandbox. No installs; interpreter must be outside the repo. '
        'Returns source-bound, nonexhaustive receipts, separate for requirements and compatibility. '
        'passed covers listed inputs only; exceptions, invalid output, mutation and timeout cannot pass. '
        'Use expressions without side effects. Caller-declared expectations are not independently established truth. '
        'Limits: 32 checks/128 observations, 64KiB script, 128MiB/20,000 source files, default 20s/max 30s per phase. '
        'probe_suffix is inferred for supported runtimes, including Go run; Go probes must emit observations JSON from package main. External dependencies are not fingerprinted.'
)

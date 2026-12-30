"""Compact MCP presentation; stored execution receipts and service results stay intact."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from urllib.parse import quote

from .prose import argument_outcome_text, executed_change_text, unobserved_pair_text, preservation_verdict


def _context_snippets(data):
    # Compact views defer the declaration catalog, but its source completeness
    # and continuation are needed to interpret each retained helper excerpt.
    by_snippet = {}
    keys = ('symbol', 'body_complete', 'navigation_only', 'identity_unverified', 'match_basis', 'call_sites', 'via_call_site', 'documented_at', 'next')
    for declaration in data.get('available_declarations', []):
        by_snippet.setdefault(declaration['snippet_id'], []).append(
            {key: declaration[key] for key in keys if key in declaration})
    tests = {}
    receivers = {}
    for dependency in (data.get('source_dependencies') or {}).get('candidates', []):
        if dependency.get('receiver_navigation'):
            receivers.setdefault(dependency['snippet_id'], []).append({
                **dependency['receiver_navigation'], 'symbol':dependency['candidate_symbol'],
                'navigation_only':True, 'identity_unverified':True,
                'body_complete':dependency['body_complete'], 'next':dependency['next'],
                'witness_snippet_ids':list(dependency['receiver_witness_snippet_ids'])})
        if dependency.get('candidate_kind') == 'module_binding':
            by_snippet.setdefault(dependency['snippet_id'], []).append({
                'symbol': dependency['candidate_symbol'], 'body_complete': dependency['body_complete'],
                'navigation_only': True, 'identity_unverified': True,
                'match_basis': 'current_import_module_assignment', 'next': dependency.get('next')})
    for candidate in data.get('test_evidence', {}).get('candidates', []):
        ref = {key: candidate[key] for key in ('file_path', 'test_selector', 'go_test_name', 'scope', 'line', 'executed',
               'identity_unverified', 'resolution') if key in candidate}
        assertions, pytest_assertions = [], []
        for row in candidate.get('assertions', []):
            syntax = row.get('unittest_syntax') or row.get('pytest_syntax')
            if not syntax or not row.get('extent_complete'):
                continue
            evidence = {key: row[key] for key in ('line', 'end_line', 'observed_expression', 'context_call', 'call_line', 'callback_name') if key in row}
            if syntax in ('assertRaisesRegex', 'pytest.raises.match'):
                evidence['message_check'] = 'regex_search; exact message not established'
            elif syntax in ('assertRaises', 'pytest.raises'):
                evidence['message_check'] = 'exception type only; message unverified'
            (pytest_assertions if row.get('pytest_syntax') else assertions).append(evidence)
        if assertions:
            ref['unittest_assertions'] = assertions[:3]
        if pytest_assertions:
            ref['pytest_assertions'] = pytest_assertions[:3]
        for snippet_id in [candidate['snippet_id'], *candidate.get('parameter_snippets', [])]:
            tests.setdefault(snippet_id, []).append(ref)
    return [{**row,
             **({'declaration_context': by_snippet[row['claim_id']]} if row.get('claim_id') in by_snippet else {}),
             **({'test_context': tests[row['claim_id']]} if row.get('claim_id') in tests else {}),
             **({'receiver_context': receivers[row['claim_id']]} if row.get('claim_id') in receivers else {})}
            for row in data.get('snippets', [])]


def _blocking_action_summary(data):
    """Expose critical source-contract actions before the larger evidence catalogs."""
    rows = []
    for finding in data.get('blocking_findings', ()):
        if not isinstance(finding, dict):
            continue
        row = {key: finding[key] for key in (
            'severity', 'code', 'path', 'line', 'message', 'required_action', 'repair_strategy'
        ) if key in finding}
        if row:
            rows.append(row)
        if len(rows) >= 4:
            break
    return rows


def _reference_repeated_actions(result):
    """Keep complete priority actions once, with explicit links from findings."""
    actions = result.get('priority_actions', [])
    for finding in result.get('blocking_findings', []):
        if not isinstance(finding, dict):
            continue
        for index, action in enumerate(actions):
            identity = ('code', 'path', 'line')
            if not all(key in action and finding.get(key) == action[key] for key in identity):
                continue
            fields = [key for key in ('message', 'required_action', 'repair_strategy')
                      if key in action and finding.get(key) == action[key]]
            if not fields:
                continue
            ref = {'path': f'data.priority_actions[{index}]', 'fields': fields}
            # Do not expand small findings merely to create an indirection.
            if len(json.dumps(ref)) >= len(json.dumps({key: finding[key] for key in fields})):
                continue
            for key in fields:
                finding.pop(key)
            finding['action_reference'] = ref
            break


def _completion_site(data):
    site = data.get('syntax_flow', {}).get('completion_site')
    if not site:
        return None
    site = dict(site)
    candidates = data.get('test_evidence', {}).get('candidates', [])
    selectors = list(dict.fromkeys(row['test_selector'] for row in candidates if row.get('test_selector')
                                    and row.get('file_path', '').endswith('.py')))
    target = site.pop('verification_target', None)
    if selectors or target:
        site['verification'] = {'tool':'verify_tests',
            **({'target':target} if target else {}),
            **({'test_selectors':selectors[:6]} if selectors else {}),
            'usage':'Use the project interpreter as python and submit {path,edits} as proposed_edit. '
                    + ('Pass target to require execution. Omit test_selectors for automatic discovery. '
                       'Use mode=repair if HEAD contains a stub. ' if target else '')
                    + 'Check candidate_sha256 and replay the same tests after revision. Only selected assertions are checked.'}
    return site


def compact_context(envelope):
    """Keep every source witness and limit; defer duplicate analysis catalogs."""
    if envelope.get('error'):
        return envelope
    data = envelope['data']
    deferred = {'syntax_flow', 'source_dependencies', 'source_bindings',
                'available_declarations', 'test_evidence', 'nearby_import_calls'} & data.keys()
    result = {key: value for key, value in data.items() if key not in deferred}
    result['snippets'] = _context_snippets(data)
    if site := _completion_site(data):
        result['completion_site'] = site
    if selection := data.get('syntax_flow', {}).get('collection_flow'):
        result['collection_flow'] = selection
    if loop_state := data.get('syntax_flow', {}).get('loop_state_witnesses'):
        result['loop_state_witnesses'] = {
            'sites':loop_state, 'scope':'The while condition reads a name whose subscript is written in the '
            'same enclosing loop. Account for earlier iterations when describing the condition. '
            'The snippets identify lexical sites, not the values reached on a particular run.'}
    result.update(_test_search_view(data))
    if data.get('source_bindings'):
        result['binding_search'] = {key:data['source_bindings'][key] for key in (
            'status','exhaustive','bindings_omitted','shadowed_names_omitted','interpretation','dependencies')
            if key in data['source_bindings']}
    # Candidate counts are not proof of identity or completeness. Source text,
    # hashes, truncation and next-page instructions are never compacted away.
    result['response_view'] = {
        'detail': 'compact', 'deferred_to_full': sorted(deferred),
        'scope': 'All selected source excerpts retained; callers, imports and tests are navigation candidates, not proven identities or execution.',
        'next': {'tool':'code_context', 'path':data['path'],
                 'symbol':data.get('requested_symbol'), 'line':data.get('requested_line', 1),
                 **({'mode':'range'} if data.get('context_mode')=='range' else {}),
                 **({'mode':'source', 'additional_symbols':data['requested_symbols'][1:]}
                    if data.get('requested_symbols') else {}),
                 'response_detail':'full'},
    }
    if data.get('context_mode') in {'source', 'indexed', 'range'} and data.get('source_kind') != 'proposed_candidate':
        digest = next((row['file_hash'] for row in data['snippets'] if row['file_path'] == data['path']), None)
        if digest:
            result['response_view']['next']['expected_source_sha256'] = digest
    return {**envelope, 'data':result}


def _test_search_view(data):
    evidence = data.get('test_evidence')
    if evidence is None:
        return {}
    return {'test_search': {key: evidence[key] for key in
        ('stopped_reason', 'search_performed', 'exhaustive', 'executed', 'next_tests', 'next_parameters',
         'parameter_declarations_omitted', 'javascript_same_file_chains', 'javascript_cross_file_chains',
         'scope', 'next') if key in evidence}}


def add_python_module_context(workspace, evidence, max_chars):
    """Include late imports and related module bindings from the same source version."""
    import ast
    from .code_context import MAX_PARSE_BYTES, SourcePacket
    path = evidence.get('path', '')
    digest = (evidence.get('completion_site') or {}).get('edit_base', {}).get('source_sha256')
    if not path.endswith('.py') or not digest:
        return
    packet = SourcePacket(workspace, max_chars=min(3200,max_chars))
    packet.read(path, digest)
    text = packet.texts[path]
    if len(text.encode('utf8')) > MAX_PARSE_BYTES:
        return
    try:
        nodes = ast.parse(text).body
    except (SyntaxError, ValueError, RecursionError):
        return
    snippets = evidence['snippets']
    omitted = 0
    import re
    target = evidence['target_symbol'].rsplit('.', 1)[-1]
    words = {part for part in target.lower().split('_') if len(part) >= 4}
    start = (evidence.get('target_coverage') or {}).get('declaration_start_line')
    for fn in nodes:
        if (isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn.name == target
                and fn.lineno == start and fn.returns):
            # A return type like BuildTag can point to a module's _build_tag_regex.
            for annotation in ast.walk(fn.returns):
                if isinstance(annotation, ast.Name):
                    words.update(token.lower() for token in re.findall(r'[A-Z][a-z]{2,}', annotation.id))
    for node in nodes:
        role = 'module_import'
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            names = node.targets if isinstance(node, ast.Assign) else [node.target]
            if not any(isinstance(n, ast.Name) and words.intersection(n.id.lower().split('_')) for n in names):
                continue
            role = 'related_module_binding'
        elif not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        first, last = node.lineno, node.end_lineno
        if any(s.get('file_path') == path and s.get('file_hash') == digest and not s.get('range_truncated')
               and s['line'] <= first <= last <= s['end_line'] for s in snippets):
            continue
        if len(packet.snippets) >= 16 or not packet.add(path, first, last, role=role, expected_hash=digest):
            omitted += 1
    for row in packet.snippets:
        if row.get('range_truncated'):
            omitted += 1
            continue
        row['claim_id'] = 'module-' + str(row['line'])
        snippets.append(row)
    if omitted:
        evidence['omitted'] = [*(evidence.get('omitted') or []), {'role':'module_context', 'count':omitted}]


def completion_evidence(data, *, engine=None):
    """Keep completion evidence, deferring declarations supported only by proximity."""
    keys = ('path', 'target_symbol', 'target_coverage', 'completion_site', 'snippets', 'test_search', 'binding_search', 'omitted',
            'workspace_changes_unverified', 'budget_exceeded', 'task_requirements', 'implementation_examples')
    result = {key:data[key] for key in keys if key in data}
    # Full code_context responses keep syntax_flow deferred. Project the
    # hash-bound edit site here as well so direct complete-function prompts do
    # not mistake a valid JS/TS/Rust placeholder for an unresolved target.
    if 'completion_site' not in result:
        if site := _completion_site(data):
            result['completion_site'] = site
    # A source-backed draft is useful navigation, but prior real completion
    # runs showed that passing a finite test subset is not enough to call the
    # first draft ready. Keep this machine-readable policy beside the evidence
    # so clients cannot mistake a proposed edit for a deliverable.
    result['delivery_policy'] = {
        'status': 'verification_required',
        'direct_draft_delivery': False,
        'required_before_delivery': (
            'Run project-appropriate fixed verification on the exact proposed_edit; '
            'deliver only a verified_candidate whose source hash matches the executed candidate.'
        ),
        'scope': 'Selected checks and source evidence are bounded; passing them does not prove untested behavior.',
    }
    kept, covered_rows, deferred, available_apis = [], [], 0, []
    api_bytes, apis_omitted = 0, 0
    modules = [row for row in data.get('snippets', [])
               if row.get('complete_file')
               and not row.get('range_truncated')]
    for row in data.get('snippets', []):
        if row in modules:
            kept.append(row)
            continue
        if row not in modules and any(
                row.get('file_path') == module['file_path'] and row.get('file_hash') == module['file_hash']
                and module['line'] <= row.get('line', 0) <= row.get('end_line', 0) <= module['end_line']
                for module in modules):
            covered_rows.append(row)
            continue  # Source already appears once in the complete small module.
        declarations = row.get('declaration_context', [])
        if (row.get('role') == 'available_declaration' and not row.get('sync_async_peer') and not row.get('state_links') and declarations and
                all(d.get('match_basis') == 'nearby_declaration' for d in declarations)):
            deferred += 1
            for declaration in declarations:
                # Preserve discovery without suggesting that proximity establishes
                # a dependency. The source range was already read and hash-checked.
                api = {
                    'symbol':declaration['symbol'], 'file_path':row['file_path'],
                    'line':row['line'], 'file_hash':row['file_hash'],
                    'navigation_only':True, 'identity_unverified':True,
                    'match_basis':'nearby_declaration',
                    'next':{'tool':'code_context', 'path':row['file_path'],
                            'symbol':declaration['symbol'], 'mode':'source', 'max_related':0},
                }
                # Already-read source helps choose which API deserves another
                # call. Keep exact numbered lines, not a generated summary.
                preview, preview_bytes = [], 0
                source_lines = row.get('text', '').split('\n')
                for line in source_lines[:4]:
                    size = len((line + '\n').encode('utf8'))
                    if preview_bytes + size > 400:
                        break
                    preview.append(line)
                    preview_bytes += size
                if preview:
                    api['source_preview'] = '\n'.join(preview)
                    api['preview_complete'] = bool(declaration.get('body_complete')
                        and not row.get('range_truncated') and len(preview) == len(source_lines))
                size = len(json.dumps(api,ensure_ascii=False,separators=(',',':')).encode('utf8'))
                if len(available_apis) == 6 or api_bytes + size > 2000:
                    apis_omitted += 1
                    continue
                available_apis.append(api)
                api_bytes += size
        else:
            kept.append(row)
    # One test can supply a body, parameters, imports and constant definitions.
    # Keep its semantics once, linked to every displayed witness. Resolve covered
    # excerpts to their retained whole-module snippet rather than losing the link.
    tests = {}
    for row in data.get('snippets', []):
        if not row.get('test_context'):
            continue
        witness = next((item for item in kept if item.get('claim_id') == row.get('claim_id')), None)
        if witness is None:
            witness = next((item for item in modules if item['file_path'] == row['file_path']
                and item['file_hash'] == row['file_hash']
                and item['line'] <= row['line'] <= row['end_line'] <= item['end_line']), None)
        if witness is None:
            continue
        for context in row['test_context']:
            key = json.dumps(context, sort_keys=True, ensure_ascii=False)
            entry = tests.setdefault(key, {**deepcopy(context), 'snippet_ids':[]})
            if witness['claim_id'] not in entry['snippet_ids']:
                entry['snippet_ids'].append(witness['claim_id'])
    result['snippets'] = [{key:value for key,value in row.items() if key != 'test_context'} for row in kept]
    if engine is not None and any(row.get('role')=='collection_read' for row in kept):
        from .javascript_tests import collection_example
        if example := collection_example(engine, kept):
            covered = any(row['file_path'] == example['file_path'] and row['file_hash'] == example['file_hash']
                          and row['line'] <= example['line'] <= example['end_line'] <= row['end_line'] for row in kept)
            if not covered and sum(len(row['text'])+1 for row in kept + [example]) <= 18000:
                result['snippets'].append(dict(example, claim_id='collection_example'))
    mentions = result.get('completion_site', {}).get('literal_mentions')
    if mentions:
        result['completion_site'] = deepcopy(result['completion_site'])
        for match in result['completion_site']['literal_mentions']['matches']:
            if not any(s['claim_id'] == match['snippet_id'] for s in kept):
                module = next((s for s in modules if s['file_path'] == mentions['file_path']
                    and s['file_hash'] == mentions['file_hash'] and s['line'] <= match['line'] <= s['end_line']), None)
                if module:
                    match['snippet_id'] = module['claim_id']
    if tests:
        result['test_contexts'] = list(tests.values())
    if available_apis:
        result['available_apis'] = available_apis
    from .generation import completion_review
    # A whole-module snippet can replace a sibling or type excerpt. Use the
    # original roles for guidance, but only if the text was actually retained.
    review = completion_review(result.get('completion_site'), kept + covered_rows)
    if review:
        result['before_edit'] = review
    result['context_selection'] = {'proximity_only_declarations_deferred':deferred,
        'available_apis_omitted':apis_omitted,
        'complete_small_modules':[row['file_path'] for row in modules],
        'scope':'Small modules are supplied whole; other files retain observed calls, references, test assertions and setup. available_apis lists nearby declarations, not required dependencies. Use exact source_preview lines to judge relevance. preview_complete means the verified declaration body is shown; otherwise read a relevant API through next before relying on its behavior. Neither proximity nor a complete body proves call binding or applicability.'}
    return result


def _file_citation(workspace, snippet):
    """Render a current workspace location, never a link to unapplied draft bytes."""
    if workspace is None or snippet.get('source_kind') == 'proposed_candidate':
        return None
    from myagent.errors import PolicyError
    try:
        path, absolute = workspace.require_readable(snippet['file_path'])
    except (OSError, ValueError, PolicyError):
        return None
    start, end = snippet['line'], snippet['end_line']
    label = f'{path}:{start}' + (f'-{end}' if end != start else '')
    label = label.replace('\\', '\\\\').replace('[', '\\[').replace(']', '\\]')
    # Encode Markdown delimiters, URL fragments and literal percent escapes.
    # The destination opens the first displayed line; the label states the
    # inspected excerpt range. Version identity remains in sources/file_hash.
    destination = quote(absolute.as_posix(), safe='/:') + f':{start}'
    return f'[{label}](<{destination}>)'


def answer_context(envelope, workspace=None, *, compact=True):
    """Keep citations attached to their source even when files share line numbers."""
    if envelope.get('error'):
        return envelope
    data = compact_context(envelope)['data'] if compact else envelope['data']
    result = {k:deepcopy(data[k]) for k in ('path', 'requested_symbol', 'target_symbol', 'target_resolution',
              'target_coverage', 'target_candidates', 'context_mode', 'graph_available', 'index_fallback',
              'freshness_scope', 'workspace_changes_unverified', 'budget_exceeded',
              'omitted', 'exhaustive', 'loop_state_witnesses', 'collection_flow', 'test_search', 'binding_search', 'next',
              'source_kind', 'draft_sha256', 'base_source_sha256', 'scope', 'checks_replayed',
              'implementation_examples', 'requested_symbols', 'targets', 'batch_scope') if k in data}
    for continuation in (result.get('target_coverage', {}).get('next'), result.get('next')):
        if isinstance(continuation, dict) and continuation.get('path'):
            continuation['response_detail'] = 'answer'
    result['sources'] = {}
    unread = (envelope['data'].get('source_dependencies') or {}).get('unread_imports')
    if unread:
        result['unread_imports'] = unread
    result['source_text_format'] = 'numbered-lines'
    source_labels = {}
    snippets = list(data['snippets'])
    if data.get('source_kind') == 'proposed_candidate':
        snippets.extend({**row, 'source_kind':'current_workspace'}
                        for row in envelope['data'].get('test_evidence', {}).get('snippets', []))
    for snippet in snippets:
        # S1 restarts in every packet. Bind markers to the file version and
        # range so citations from multiple calls cannot silently change files.
        identity = [snippet['file_path'], snippet['file_hash'], snippet['line'], snippet['end_line']]
        label = 'S' + hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode('utf8')).hexdigest()[:16]
        if snippet.get('claim_id'):
            source_labels[snippet['claim_id']] = label
        result['sources'][label] = {k:snippet[k] for k in
            ('file_path','file_hash','line','end_line','role','range_truncated','declaration_context',
             'source_kind','provenance','navigation_only','identity_unverified','body_extent_verified','usage','symbol','method_context','state_links','sync_async_peer',
             'documentation_start_line','documentation_end_line','documentation_complete',
             'parameter_names','table_rows','test_selector','go_test_name','executed','test_context','selection_context',
             'binding_names','lexical_scope','interpretation','setup_window','group_context','import_context','type_context','documented_at','next') if k in snippet}
        if snippet.get('receiver_context'):
            result['sources'][label]['receiver_context'] = deepcopy(snippet['receiver_context'])
        if isinstance(snippet.get('next'), dict):
            result['sources'][label]['next'] = {**snippet['next'], 'response_detail':'answer'}
        if snippet.get('declaration_context'):
            declarations = deepcopy(snippet['declaration_context'])
            for declaration in declarations:
                if isinstance(declaration.get('next'), dict):
                    declaration['next']['response_detail'] = 'answer'
            result['sources'][label]['declaration_context'] = declarations
        # The stable source key and citation identify this file-version excerpt.
        # Repeating that hash on every line inflates model context without adding
        # source information; retain the original numbered text byte-for-byte.
        result['sources'][label]['text'] = snippet['text']
        result['sources'][label]['citation'] = f"[{label}:{snippet['line']}-{snippet['end_line']}]"
        # A draft may share a path with the workspace, but linking that path
        # would display the old body. Only separately labeled original evidence
        # in a draft response is eligible for filesystem citations.
        if (data.get('source_kind') != 'proposed_candidate'
                or snippet.get('source_kind') == 'current_workspace'):
            if citation := _file_citation(workspace, snippet):
                result['sources'][label]['file_citation'] = citation
    for source in result['sources'].values():
        if source.get('type_context'):
            source['type_context'] = deepcopy(source['type_context'])
            for context in source['type_context']:
                binding = context.get('import_context')
                if binding and 'snippet_id' in binding:
                    witness = binding.pop('snippet_id')
                    if witness in source_labels:
                        binding['source_id'] = source_labels[witness]
        for navigation in source.get('receiver_context', []):
            navigation['witness_source_ids'] = [source_labels[key] for key in navigation.pop('witness_snippet_ids')]
            if isinstance(navigation.get('next'), dict):
                navigation['next']['response_detail'] = 'answer'
    for target in result.get('targets', []):
        target['source_ids'] = [source_labels[key] for key in target.pop('snippet_ids')]
        next_read = target['target_coverage'].get('next')
        if isinstance(next_read, dict):
            next_read['response_detail'] = 'answer'
        for choice in target.get('target_candidates', {}).get('candidates', []):
            choice['source_id'] = source_labels[choice.pop('snippet_id')]
            choice['next']['response_detail'] = 'answer'
    for choice in result.get('target_candidates', {}).get('candidates', []):
        choice['source_id'] = source_labels[choice.pop('snippet_id')]
        choice['next']['response_detail'] = 'answer'
    for example in result.get('implementation_examples', {}).get('candidates', []):
        example['source_id'] = source_labels[example.pop('snippet_id')]
        example['next']['response_detail'] = 'answer'
    result['citation_format'] = ('Each sources entry is one file-version excerpt; text uses "line: code". '
        'Cite its citation field [source_id:start-end] beside each claim, or a narrower displayed line range '
        'using that same sources key. Never borrow a key from another excerpt. '
        'For conclusions spanning conditions, writes or error exits, copy the source citation field or cite the '
        'specific supporting range; a function signature alone does not support behavior. '
        'For navigation_only or identity_unverified helpers (including declaration_context), distinguish inspected '
        'helper behavior from inferred call binding in the answer. '
        'Cite multiple files separately. Follow next for missing relevant source; state which details lack evidence. '
        'Source-body completeness does not establish complete repository behavior.')
    if any('file_citation' in row for row in result['sources'].values()):
        result['citation_format'] += (
            ' If the client uses clickable file references, copy file_citation verbatim instead of '
            'reconstructing a path. Do not shorten, rebase or invent workspace paths. File links open '
            'the current file; source IDs and file_hash identify the inspected version. '
            'An unapplied candidate has no file link; cite its source-ID marker.')
    return {**envelope, 'data':result}


def repair_context(envelope, engine, known_source_sha256=None):
    """Show inspected source beside the current run's failing public predicates."""
    if envelope.get('error'):
        return envelope
    from .contract_verification import verification_status
    data = envelope['data']
    snippets = _context_snippets(data)
    witnesses = {(row['file_path'], row['file_hash']) for row in snippets}
    receipt = verification_status(engine, mode='requirements', source_witnesses=witnesses, repair_sources=True)
    checks = {key: receipt[key] for key in ('status', 'reason', 'first_unverified_binding',
        'run_id', 'source_snapshot_sha256', 'source_witnesses_match', 'scope') if key in receipt}
    if checks.get('source_witnesses_match') and checks['status'] == 'passed':
        passing = receipt.get('passing_batch_replay') or {}
        if passing.get('replay_check'):
            checks.update(check_count=passing['check_count'], replay_check=passing['replay_check'],
                          scope_of_pass='Only the executed predicates passed. Replay them as controls when testing additional repository examples.')
    batch = receipt.get('failed_batch_replay', {})
    if (checks.get('source_witnesses_match') and receipt['status'] == 'failed'
            and batch.get('observed_run_id') and batch['observed_run_id'] == checks.get('run_id')):
        checks.update({key: batch[key] for key in ('failed_ids', 'observed_field_samples', 'passing_controls',
              'replay_check', 'check_count', 'public_predicates') if key in batch})
        checks.update({key: batch['reproduction'][key] for key in ('failed_checks', 'omitted_failed_checks')
          if key in batch.get('reproduction', {})})
        checks['public_fixture'] = {key: value for key, value in batch.get('reproduction', {}).items()
                                    if key in {'setup_source', 'action_source', 'setup_truncated', 'action_truncated'}}
        if receipt.get('same_fixture_controls'):
            checks['same_fixture_controls'] = receipt['same_fixture_controls']
    if checks.get('source_witnesses_match') and checks['status'] == 'failed' and checks.get('run_id'):
        violations = []
        equal_examples = []
        for row in receipt.get('unresolved_preservation_checks', []):
            if row.get('observed_run_id') == checks['run_id']:
                clause_id = (row.get('requirement_source') or {}).get('claim_id')
                clause = {'requirement_id': clause_id} if clause_id else {}
                for issue in (row.get('preservation') or {}).get('violations', [])[:2]:
                    sample = {'check_id': row['check']['id'], **clause, **issue}
                    verdict = preservation_verdict(issue) if row['check'].get('relation') == 'preserves' else None
                    if verdict:
                        sample['predicate_verdict'] = verdict
                    violations.append(sample)
                observation = row.get('observation') or {}
                if (row['check'].get('relation') == 'equal' and isinstance(observation, dict)
                        and {'before', 'after'} <= observation.keys() and len(equal_examples) < 4
                        and len(json.dumps(observation, ensure_ascii=False)) <= 320):
                    equal_examples.append({'check_id': row['check']['id'], **clause, 'expression': row['check']['expression'],
                                           'relation': 'equal', 'before': observation['before'], 'after': observation['after']})
        if violations:
            checks = {'sampled_preservation_violations': violations[:6], **checks}
        if equal_examples:
            checks['sampled_equality_failures'] = equal_examples
        writes = (data.get('syntax_flow') or {}).get('model_summary')
        if writes and (violations or equal_examples):
            checks['source_writes_to_inspect'] = writes
    deferred = {'syntax_flow', 'test_evidence', 'source_dependencies', 'source_bindings', 'available_declarations',
                'nearby_import_calls', 'related', 'unresolved_candidates'} & data.keys()
    result = {'requirements_run': checks, **{k:v for k,v in data.items() if k not in deferred}}
    result['snippets'] = snippets
    if site := _completion_site(data):
        result['completion_site'] = site
    if selection := data.get('syntax_flow', {}).get('collection_flow'):
        result['collection_flow'] = selection
    result.update(_test_search_view(data))
    target = next((row for row in snippets if row.get('file_path') == data.get('path')), None)
    if target and checks.get('replay_check'):
        result['candidate_preview'] = {'tool': 'preview_repair', 'path': data['path'],
            'replay_check': checks['replay_check'], 'source_sha256': target['file_hash'],
            'usage': 'Use exact {before,after} edits for localized changes or {symbol,source_sha256,body} for a named function. '
                     'Keep passing controls. In JS/TS body edits include block braces. Replay the same batch.'}
        fixture = checks.get('public_fixture', {})
        if (fixture.get('setup_truncated') is False and fixture.get('action_truncated') is False
                and checks.get('public_predicates', {}).get('omitted') == 0):
            result['candidate_preview']['include_check_inputs'] = False
    if known_source_sha256 and snippets:
        result['snippets'] = [
            {**{key: value for key, value in row.items() if key != 'text'}, 'text_in_client_source': True}
            if row.get('file_path') == data.get('path') and row['file_hash'] == known_source_sha256 else row
            for row in snippets]
    result['response_view'] = {'detail': 'repair', 'deferred_to_full': sorted(deferred),
        'scope': 'Numbered source excerpts and workspace-level public check observations. Source attribution is unverified.',
        'check_details': {'tool':'verification_status', 'mode':'requirements'}}
    return {**envelope, 'data': result}


def observed_requirements(envelope, engine):
    """Pair current preservation failures with the exact attached requirement in the ordinary source view."""
    context = repair_context(envelope, engine)['data']
    checks = context['requirements_run']
    clauses = {row['claim_id']: row for row in context.get('task_requirements', {}).get('clauses', [])}
    failures = []
    for key in ('sampled_preservation_violations', 'sampled_equality_failures'):
        for observation in checks.get(key, []):
            clause = clauses.get(observation.get('requirement_id'))
            if clause:
                failures.append({'observed': observation, 'requirement': clause})
    return {'run_id': checks.get('run_id'), 'failures': failures,
            'scope': 'These workspace checks failed on this source snapshot. The measured transition violates the declared check. Read the quoted clause to judge the required behavior.'}


def _failure_view(data, tool, arguments):
    """Present an executed blocker before optional coverage diagnostics.

    This is a read-only projection. No new execution, semantic verdict, or
    source-to-runtime attribution is introduced; full receipts remain intact.
    """
    review = tool == 'review_patch_contract'
    receipt = data.get('requirements_verification', {}) if review else data
    followup = receipt.get('preservation_followup', {})
    pending = receipt.get('unresolved_preservation_checks', [])
    plan = data.get('verification_plan', {})
    action = plan.get('next_action', {}) if review else receipt.get('next_action', {})
    if (receipt.get('mode') != 'requirements' or receipt.get('status') not in {'failed', 'incomplete'}
            or not followup.get('failure_observed_on_source_snapshot')
            or not (any(row.get('replay_check') == action.get('replay_check') for row in pending)
                    or action.get('replay_check') and action['replay_check'] == receipt.get('failed_batch_replay', {}).get('replay_check'))
            or action.get('stage') != 'reconcile_then_repair_and_replay'):
        return None

    def pick(value, keys):
        return {key: deepcopy(value[key]) for key in keys if key in value}

    items = []
    for row in pending:
        item = pick(row, ('requirement_source', 'check', 'observation_scope', 'observed_run_id',
                         'observed_source_sha256', 'preservation', 'replay_check',
                         'declaration_conflicts', 'declaration_conflicts_run_id'))
        clause = item.get('requirement_source') or {}
        if clause.get('quote') and clause['quote'] == item.get('check', {}).get('requirement'):
            item['check'].pop('requirement')
        for conflict in item.get('declaration_conflicts', []):
            for key in ('requirement_source', 'predicate_requirement_source'):
                if conflict.get(key) == clause and clause:
                    conflict.pop(key)
                    conflict[key + '_in'] = 'this item.requirement_source'
        # Incomplete or unclassified captures must retain their original values.
        preservation = item.get('preservation') or {}
        if not preservation.get('complete') or not preservation.get('violations'):
            item['observation'] = deepcopy(row.get('observation'))
        items.append(item)
    current_ids = {row['check']['id'] for row in pending
                   if row.get('observation_scope') == 'current_execution'}
    result = pick(receipt, ('status', 'reason', 'submitted_check_status', 'mode', 'run_id',
        'source_snapshot_sha256', 'baseline_commit', 'task_binding', 'scope', 'exhaustive',
        'total_latency_ms', 'preservation_history_overflow', 'preservation_contract_overflow',
        'check_errors', 'check_conflicts', 'runs', 'coverage', 'check_scope', 'failed_batch_replay',
        'invalid_preservation_checks', 'omitted_preservation_checks', 'comparison_history',
        'omitted_preservation_check_count', 'automatic_replay', 'unresolved_observation_ids',
        'unresolved_observation_count', 'unresolved_observation_ids_truncated', 'differences_truncated'))
    result['next_action'] = pick(action, ('tool', 'mode', 'replay_check', 'stage', 'instruction'))
    result['failure_review'] = {
        'status': followup['status'], 'items': items,
        'task_completion': 'not_established',
        'interpretation': 'Each item joins the original clause, caller-declared snapshot and actual failure. '
            'A conflicting literal predicate is not permission to overwrite existing data. '
            'Resolve its declaration against the complete clause, repair if required, then replay the saved check. '
            'Observation scope and run IDs distinguish current, same-source and historical evidence. '
            'Source-write candidates below are lexical witnesses, not proof that a statement caused the failure.'}
    result['differences'] = deepcopy([row for row in receipt.get('differences', [])
        if not row.get('matches_requirement') and row['id'] not in current_ids])
    result['preservation_differences_in'] = 'failure_review.items'
    result['passed_check_ids'] = [row['id'] for row in receipt.get('differences', []) if row.get('matches_requirement')]
    if review:
        # Keep every other review verdict, warning and blocker. Only optional
        # catalogs are deferred; syntax/scope/test/compatibility results remain.
        excluded = {'requirements_verification', 'verification_plan', 'state_effects',
                    'test_evidence', 'baseline_test_evidence', 'task_requirements'}
        outer = {key: deepcopy(value) for key, value in data.items() if key not in excluded}
        outer['verification_plan'] = pick(plan, ('status', 'assertion_status', 'edit_scope_status',
            'task_completion', 'exhaustive', 'interpretation', 'delivery_gate',
            'repair_blocked', 'required_test_selectors', 'workspace_tests'))
        outer['verification_plan']['next_action'] = result.pop('next_action')
        outer['failure_review'] = result.pop('failure_review')
        if data.get('state_effects'):
            outer['failure_review']['source_write_candidates'] = deepcopy(data['state_effects'])
        outer['requirements_verification'] = result
        result = outer
    full = ({'tool': tool, **arguments, 'response_detail': 'full'} if review else
            {'tool': 'verification_status', 'mode': 'requirements', 'response_detail': 'full'})
    result['response_view'] = {'detail': 'compact', 'focus': 'preservation_failure', 'full_response': full,
        'deferred': ['input/argument coverage catalogs', 'passing behavior details', 'unrelated task clauses',
                     'test-source candidates' if review else 'execution diagnostics'],
        'interpretation': 'Resolve the executed blocker first; deferred evidence is not passed or dismissed. '
            'Full output retains every original observation. Reading it does not execute production code.'}
    first = ('status', 'reason', 'verification_plan', 'next_action', 'failure_review', 'requirements_verification')
    return {**{key: result[key] for key in first if key in result}, **result}


def _compact_arguments(result):
    evidence = result.get('argument_observations')
    if not evidence:
        return
    for row in evidence.get('items', []):
        text = argument_outcome_text(row)
        if text is None:
            continue
        row['observed_outcome'] = text
        for key in ('before', 'after', 'child_arrays', 'nested_arrays'):
            row.pop(key, None)
    known = {tuple(row.get(k) for k in ('claim_id', 'file_path', 'line', 'end_line', 'quote'))
             for row in result.get('task_clauses', [])}
    candidates = evidence.get('task_clause_candidates', [])
    if candidates and all(tuple(row.get(k) for k in ('claim_id', 'file_path', 'line', 'end_line', 'quote')) in known
                          for row in candidates):
        evidence.pop('task_clause_candidates')
        evidence['task_clause_candidates_in'] = 'task_clauses'
    evidence['instruction'] = (
        'observed_outcome renders captured before/after values and sampled arrays with literal key/index paths. '
        'Unknown values and truncation remain explicit. argument_expression is original probe syntax, never re-evaluated; '
        'sampling_basis identifies bounded source-comparison or predicate selection; unnamed fields can appear. '
        'spread-shifted positions have no label. root_checks are caller declarations, not proof that expectations '
        'follow the task. candidate_clause_ids link literal-overlap candidates, not selected requirements. '
        'Read their full conditions. Values are synchronous call-completion samples; later mutations may differ. '
        'Other checks remain unclassified. Raw arrays and full diagnostic instructions are available in the full receipt.')


def _receipt(data):
    result = deepcopy(data)
    evidence = result.get('task_check_evidence')
    sources = result.get('requirement_sources', {})
    clauses = {row['claim_id']: row for row in (evidence or {}).get('clauses', [])}
    clauses.update({row['claim_id']: row for row in sources.values()})
    quote_ids = {row['quote']: key for key, row in clauses.items()}

    def references(value):
        if isinstance(value, list):
            return [references(item) for item in value]
        if not isinstance(value, dict):
            return value
        copied = {}
        for key, item in value.items():
            if key == 'requirement_source' and isinstance(item, dict) and item.get('claim_id') in clauses:
                copied['requirement_claim_id'] = item['claim_id']
            elif key == 'predicate_requirement_source' and isinstance(item, dict) and item.get('claim_id') in clauses:
                copied['predicate_requirement_claim_id'] = item['claim_id']
            elif key == 'requirement' and isinstance(item, str) and item in quote_ids:
                copied['requirement_claim_id'] = quote_ids[item]
            else:
                copied[key] = references(item)
        return copied

    # Every omitted field below is either repeated elsewhere or diagnostic
    # machinery available through verification_status(response_detail='full').
    for key in ('requirement_sources', 'expected_current', 'expected_relations', 'expected_changes',
                'executable_sha256', 'probe_sha256', 'spec_sha256', 'check_input_hints',
                'observation_ids', 'workspace', 'created_unix', 'protocol', 'record_origin',
                'expected_current_count', 'expected_current_truncated', 'expected_relation_count',
                'expected_relations_truncated', 'expected_change_count', 'expected_changes_truncated'):
        result.pop(key, None)
    result = references(result)
    followup = result.get('preservation_followup', {})
    if followup.get('next_action') and followup['next_action'] == result.get('next_action'):
        followup.pop('next_action')
        followup['next_action_in'] = 'next_action'
        if followup.get('instruction') == result['next_action'].get('instruction'):
            followup.pop('instruction')
    differences = result.get('differences', [])
    passed = [row for row in differences if row.get('matches_requirement')]
    if passed:
        result['passed_check_ids'] = [row['id'] for row in passed]
        result['differences'] = [row for row in differences if not row.get('matches_requirement')]
        result['passed_observations_in_full_receipt'] = len(passed)
    transitions = result.get('predicate_observations', {})
    calls, identifiers = {}, {}
    for row in transitions.get('changes', []):
        call = row.pop('observed_call', None)
        if call is not None:
            marker = json.dumps(call, sort_keys=True)
            if marker not in identifiers:
                name = f'C{len(calls) + 1}'
                identifiers[marker] = name
                calls[name] = call
            row['observed_call_id'] = identifiers[marker]
    if calls:
        transitions['observed_calls'] = calls
    if evidence:
        result['task_check_evidence'] = {key: value for key, value in evidence.items()
            if key not in {'clauses', 'summary', 'instruction'}}
        result['task_clauses'] = [{key: row[key] for key in ('claim_id', 'file_path', 'line', 'end_line', 'quote') if key in row}
                                  for row in clauses.values()]
        result['task_check_evidence']['unchecked_clause_ids'] = [row['claim_id'] for row in evidence['clauses'] if not row['check_count']]
        # Place exact task text next to its observed behavior. This replaces the
        # verbose transition rows in compact only; the stored/full receipt is
        # untouched. Unbound or over-budget rows remain in their original form.
        task_rows = {row['claim_id']: row for row in result['task_clauses']}
        remaining, rendered, used = [], 0, 0
        for row in transitions.get('changes', []):
            clause = task_rows.get(row.get('requirement_claim_id'))
            call = transitions.get('observed_calls', {}).get(row.get('observed_call_id'))
            text = executed_change_text(row, call) if clause else None
            if text is None or used + len(text) > 6000:
                remaining.append(row)
                continue
            clause.setdefault('observed_behavior', []).append(text)
            used += len(text)
            rendered += 1
        if rendered:
            for check in result.get('requirement_checks', []):
                clause = task_rows.get(check.get('requirement_claim_id'))
                if clause and clause.get('observed_behavior') and check.get('relation'):
                    clause.setdefault('snapshot_checks', []).append({key: check[key]
                        for key in ('id', 'expression', 'expression_truncated', 'relation') if key in check})
            result['task_clauses'].sort(key=lambda row: (not bool(row.get('observed_behavior')),
                                                       not bool(row.get('snapshot_checks'))))
            transitions['changes'] = remaining
            retained_calls = {row.get('observed_call_id') for row in remaining}
            transitions['observed_calls'] = {key: value for key, value in calls.items() if key in retained_calls}
            transitions['changes_in_task_clauses'] = rendered
            transitions['interpretation'] = ('Exact task text and actual changes are joined in task_clauses.observed_behavior. '
                'A passed predicate accepts the observed value; whether that behavior satisfies the clause is not inferred. '
                'Snapshot checks list only their declared targets. Observations are bounded and not write-statement attribution; '
                'omitted arguments are not resolved to defaults. Raw rows and call records remain in the full receipt.')
        # A relation-only replay has no boolean transitions. Keep its real
        # failure beside the exact clause instead of burying it after unrelated
        # clauses or presenting every saved failure as an old-source result.
        for row in result.get('unresolved_preservation_checks', []):
            clause = task_rows.get(row.get('requirement_claim_id'))
            if clause is None:
                continue
            check = row.get('check', {})
            changes = row.get('preservation') or {}
            summary = {key: check[key] for key in ('id', 'expression', 'relation') if key in check}
            summary.update(observation_scope=row.get('observation_scope', 'unclassified'),
                           observed_run_id=row.get('observed_run_id'),
                           observed_source_sha256=row.get('observed_source_sha256'))
            if changes:
                summary.update({key: changes[key] for key in
                    ('violations', 'violation_count', 'violations_truncated', 'complete') if key in changes})
            else:
                summary['observation'] = row.get('observation')
            clause.setdefault('snapshot_failures', []).append(summary)
        result['task_clauses'].sort(key=lambda row: (not bool(row.get('snapshot_failures')),
            not bool(row.get('observed_behavior')), not bool(row.get('snapshot_checks'))))
    _compact_arguments(result)
    inputs = result.get('probe_inputs')
    if inputs:
        for group in inputs.get('groups', []):
            # Missing-pair witnesses carry the exact compared source and line.
            # Repeated comparison catalogs/domains are diagnostic, not new proof.
            source = group.pop('source_dimensions', {})
            group['source_status'] = source.get('status', 'unavailable')
            for key in ('observed_domains', 'call_sites', 'input_sensitivity'):
                group.pop(key, None)
    return result


def _compact_plan(result, receipt, receipt_path):
    plan = result.get('verification_plan', {})
    action = plan.get('next_action', {})
    root_rows = action.get('root_observations_to_review', [])
    rendered_roots = []
    for row in root_rows:
        text = argument_outcome_text(row)
        if text is None:
            break
        rendered_roots.append({key: value for key, value in row.items()
                               if key not in {'before', 'after', 'child_arrays', 'nested_arrays'}}
                              | {'observed_outcome': text})
    if len(rendered_roots) == len(root_rows) and root_rows:
        action['root_observations_to_review'] = rendered_roots
        # These exact observations are now at the front of this response.
        # Remove only matching rows from the later projected receipt.
        def identity(row):
            return tuple(row.get(key) for key in ('module', 'export', 'probe_section', 'probe_line',
                                                  'argument', 'property', 'observed_outcome'))
        selected = {identity(row) for row in rendered_roots}
        argument_rows = receipt.get('argument_observations', {})
        original = argument_rows.get('items', [])
        remaining = [row for row in original if identity(row) not in selected]
        if len(remaining) != len(original):
            # Keep metadata absent from the plan with its corresponding row;
            # this preserves budgets, check scope, and source provenance.
            for row in original:
                for index, selected_row in enumerate(rendered_roots):
                    if identity(row) == identity(selected_row):
                        rendered_roots[index] = {**row, **selected_row}
            argument_rows['items'] = remaining
            argument_rows['items_in_verification_plan'] = len(original) - len(remaining)
            argument_rows['items_in'] = 'verification_plan.next_action.root_observations_to_review'
        relevant = {key for row in root_rows for key in row.get('candidate_clause_ids', [])}
        clauses = receipt.get('task_clauses', [])
        action['candidate_task_clauses'] = [{key: row[key] for key in
            ('claim_id', 'file_path', 'line', 'end_line', 'quote') if key in row}
            for row in clauses if row['claim_id'] in relevant]
        # One exact quote location, with explicit references for later rows.
        for row in clauses:
            if row['claim_id'] in relevant:
                row.pop('quote')
                row['quote_in'] = 'verification_plan.next_action.candidate_task_clauses'
        action = {'tool': action.get('tool'), **{key: action[key] for key in
            ('mode', 'review_focus', 'instruction', 'root_observations_to_review', 'candidate_task_clauses') if key in action}, **action}
        plan['next_action'] = action
    pairs = action.get('input_pairs_to_consider', [])
    rendered = [unobserved_pair_text(row) for row in pairs]
    if pairs and all(rendered) and sum(map(len, rendered)) <= 5000:
        action['input_pairs_to_consider'] = rendered
        # Keep every original row in full output; avoid repeating the same
        # pair catalog in the compact receipt under the same review.
        inputs = receipt.get('probe_inputs', {})
        for group in inputs.get('groups', []):
            original = group.get('pairs_not_observed_together', [])
            if original and all({**row, 'module': group['module'], 'export': group['export']} in pairs
                                for row in original):
                group.pop('pairs_not_observed_together')
                group['pairs_in_verification_plan'] = len(original)
    retained = receipt.get('task_clauses', [])
    accepted = action.get('accepted_changes_to_review', [])
    accepted_quotes = {(row['claim_id'], row['quote']) for row in action.get('accepted_change_task_clauses', [])}
    if accepted:
        # Move exact already-rendered facts; do not multiply the context cost.
        facts = {row['observed_behavior'] for row in accepted}
        for clause in retained:
            original = clause.get('observed_behavior', [])
            remaining = [fact for fact in original if fact not in facts]
            if len(remaining) != len(original):
                clause['observed_behavior'] = remaining
                clause['accepted_changes_in'] = 'verification_plan.next_action.accepted_changes_to_review'
        moved_candidates = {row['claim_id'] for row in action.get('candidate_task_clauses', [])
                            if (row['claim_id'], row.get('quote')) in accepted_quotes}
        for clause in retained + action.get('candidate_task_clauses', []):
            if ((clause.get('claim_id'), clause.get('quote')) in accepted_quotes
                    or clause.get('claim_id') in moved_candidates
                    and clause.get('quote_in') == 'verification_plan.next_action.candidate_task_clauses'):
                clause.pop('quote', None)
                clause['quote_in'] = 'verification_plan.next_action.accepted_change_task_clauses'
        action = {**{key: action[key] for key in ('tool', 'mode', 'review_focus', 'instruction',
            'accepted_changes_to_review', 'accepted_change_task_clauses', 'accepted_changes_exhaustive') if key in action}, **action}
        plan['next_action'] = action
    retained_quotes = {(row['claim_id'], row['quote']) for row in retained if 'quote' in row}
    retained_quotes.update((row['claim_id'], row['quote']) for row in action.get('candidate_task_clauses', []) if 'quote' in row)
    retained_quotes.update(accepted_quotes)
    if 'task_clauses_to_review' in action:
        selected_ids = {row['claim_id'] for row in action.get('candidate_task_clauses', [])}
        accepted_ids = {row['claim_id'] for row in action.get('accepted_change_task_clauses', [])}
        action['task_clauses_to_review'] = [
            {'requirement_claim_id': row['claim_id'], 'quote_in':
                'verification_plan.next_action.accepted_change_task_clauses' if row['claim_id'] in accepted_ids
                else 'verification_plan.next_action.candidate_task_clauses' if row['claim_id'] in selected_ids
                else receipt_path + 'task_clauses'}
            if (row['claim_id'], row['quote']) in retained_quotes else row
            for row in action['task_clauses_to_review']]
    # The source-bound receipt immediately below carries the same facts.
    for key in ('probe_input_pairs', 'requirements_check', 'behavior_check', 'model_summary'):
        plan.pop(key, None)
    if plan:
        result['verification_plan'] = {key: plan[key] for key in ('status', 'next_action') if key in plan} | plan
    return retained_quotes


def _historical_view(data):
    if (data.get('mode') != 'requirements' or data.get('first_unverified_binding') != 'environment'
            or data.get('status') != 'stale'):
        return None
    full = {'tool': 'verification_status', 'mode': 'requirements', 'response_detail': 'full'}
    if data.get('recorded_status') == 'passed' and not data.get('failed_batch_replay'):
        keys = ('status', 'recorded_status', 'reason', 'first_unverified_binding', 'mode', 'run_id',
                'task_binding', 'record_origin', 'source_snapshot_sha256', 'required_preservation_relations',
                'exhaustive', 'observations_checked', 'difference_count', 'differences_truncated', 'check_scope',
                'passing_batch_replay', 'comparison_history')
        result = {key: data[key] for key in keys if key in data}
        result['historical_passed_ids'] = [row['id'] for row in data.get('differences', []) if row.get('matches_requirement')]
        result['historical_input_samples'] = [{key: group[key] for key in (
            'module', 'export', 'calls_recorded', 'partial_calls', 'pairs_not_observed_together', 'pairs_omitted') if key in group}
            for group in data.get('probe_inputs', {}).get('groups', [])]
        result['response_view'] = {'detail': 'compact', 'focus': 'historical_pass',
            'interpretation': 'The listed checks passed in the saved invocation. Current source and runtime equivalence '
                'are unverified. Inspect feasible unsampled combinations using the original requirements and caller. '
                'Each sampled_at entry identifies one side in a saved probe. Expected behavior requires independent evidence.',
            'full_response': full}
        return result
    if data.get('next_action', {}).get('stage') == 'replay_on_current_source':
        # An environment mismatch short-circuits source verification. Preserve
        # original observations as history and make replay the primary action.
        keys = ('mode', 'status', 'first_unverified_binding', 'reason', 'run_id', 'source_snapshot_sha256',
                'task_binding', 'next_action', 'unresolved_preservation_checks', 'failed_batch_replay',
                'unresolved_observation_ids', 'unresolved_observation_count', 'preservation_history_overflow',
                'preservation_contract_overflow', 'required_preservation_relations', 'record_origin',
                'check_errors', 'check_conflicts', 'comparison_history')
        result = {key: deepcopy(data[key]) for key in keys if key in data}
        for row in result.get('unresolved_preservation_checks', []):
            preservation = row.get('preservation')
            if preservation and preservation.get('complete') and preservation.get('violations'):
                row.pop('observation', None)
        result['response_view'] = {'detail': 'compact', 'focus': 'historical_reproduction',
            'interpretation': 'These failures were observed in the saved run. Source and runtime equivalence '
                              'are unverified. Replay the original checks before drawing a current conclusion.',
            'full_response': full}
        return result


def response_view(envelope, tool, arguments, detail):
    if detail == 'full' or envelope.get('error') or not isinstance(envelope.get('data'), dict):
        return envelope
    data = envelope['data']
    if tool == 'verification_status' and (historical := _historical_view(data)):
        return {**envelope, 'data': historical}
    if tool == 'verify_behavior' and data.get('scope') == 'proposed_edits_vs_head':
        rows = []
        for row in data['differences']:
            if 'required_current' not in row:
                rows.append(row)
                continue
            result = {'id': row['id'], 'required_current': row['required_current'], 'candidate_current': row['current']}
            if 'required_baseline' in row:
                result.update(required_baseline=row['required_baseline'], observed_baseline=row['baseline'])
            for key in ('matches_declared_change', 'field_comparison', 'field_changes'):
                if key in row:
                    result[key] = row[key]
            rows.append(result)
        return {**envelope, 'data': {**data, 'differences': rows}}
    failure = _failure_view(data, tool, arguments)
    if failure is not None:
        return {**envelope, 'data': failure}
    if tool == 'review_patch_contract':
        result = deepcopy(data)
        if actions := _blocking_action_summary(result):
            result['priority_actions'] = actions
            _reference_repeated_actions(result)
        if 'requirements_verification' in result:
            receipt = result['requirements_verification']
            result['requirements_verification'] = _historical_view(receipt) or _receipt(receipt)
        result.get('requirements_verification', {}).pop('verification_plan', None)
        retained_quotes = _compact_plan(result, result.get('requirements_verification', {}), 'requirements_verification.')
        for key in ('test_evidence', 'baseline_test_evidence'):
            evidence = result.get(key, {})
            evidence.pop('query_anchors', None)
        # Remove the task catalog only when every exact clause is retained in
        # the projected receipt. An absent/partial receipt cannot replace it.
        catalog = result.get('task_requirements', {}).get('clauses', [])
        retained = result.get('requirements_verification', {}).get('task_clauses', [])
        if catalog and {(r['claim_id'], r['quote']) for r in catalog} <= retained_quotes:
            result.pop('task_requirements')
    elif data.get('mode') == 'requirements':
        result = _receipt(data)
        if result.get('verification_plan'):
            _compact_plan(result, result, '')
    else:
        return envelope
    if tool == 'verify_behavior':
        full = {'tool': 'verification_status', 'mode': data.get('mode', 'requirements'), 'response_detail': 'full'}
    else:
        full = {'tool': tool, **arguments, 'response_detail': 'full'}
    result['response_view'] = {'detail': 'compact', 'full_response': full,
        'interpretation': 'Repeated task quotes and diagnostic catalogs omitted; exact clauses are listed once. '
            'Review next_action translates witnessed missing input pairs; repeated pairs remain in full output. '
            'task_clauses.observed_behavior joins original clauses to real transitions; snapshot_checks identifies declared scope. '
            'Passed observations are summarized by ID; failed/error observations retain actual values. '
            'observed_call_id refers to observed_calls in predicate_observations. Execution status is unchanged. '
            'Full receipt can be read without rerunning production code.'}
    # Put concrete transitions and failed observations before catalogs.
    ordered = {key: result[key] for key in ('status', 'reason', 'priority_actions', 'verification_plan', 'edit_scope',
               'requirements_verification', 'submitted_check_status', 'next_action',
               'check_errors', 'check_conflicts', 'input_sensitivity', 'unresolved_observation_ids', 'differences',
               'preservation_followup', 'task_clauses', 'argument_observations', 'predicate_observations') if key in result}
    return {**envelope, 'data': {**ordered, **result}}

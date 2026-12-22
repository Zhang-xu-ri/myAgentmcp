"""Link current-source witnesses before editing. No model or test execution."""
import time

from myagent.errors import PolicyError
from myagent.path_classification import is_test_path
from .code_context import SourcePacket
from .response_view import answer_context


def completion_review(site, rows):
    """Carry pre-edit guidance through projection without another source lookup."""
    review = []
    for row in rows:
        for link in row.get('state_links', ()):
            if link['role']=='callback_registration':
                review.append(f"{row['file_path']}:{link['register_line']} registers a callback whose body includes "
                              f"a delete at line {link['remove_line']}. Check for redundant cleanup. Static match only.")
            if link['role']=='asserted_field_writer':
                test = link['test']
                review.append(f"{test['file_path']}:{test['line']}-{test['end_line']} checks {link['property']} immediately after a call. "
                              f"Compare the getter and {link['field']} write at {row['file_path']}:{link['write_line']}. "
                              'Review existing helper guards and side effects before duplicating them. Receiver identity unverified.')
        context = row.get('call_context', {})
        if context.get('call_complete') and context.get('consumer_sites'):
            sites = ', '.join(f"{s['kind']}:{s['line']}" for s in context['consumer_sites'])
            review.append(f"{row['file_path']}:{context['call_line']} — check caller use ({sites}). "
                          'An enclosing handler does not prove the call raises.')
    if any(row.get('role') == 'adapter_input' for row in rows):
        review.append('Check the helper return shape against the sibling input. Account for every output, '
                      'including errors, and compare the combined behavior with test assertions. '
                      'Matching annotations suggest a possible path, not an observed call.')
    if any(row.get('role') == 'adjacent_test_assertion' for row in rows):
        review.append('Check the adjacent_test_assertion excerpts for state read immediately after a call. '
                      'A deferred update may pass delayed checks but fail an immediate read.')
    if site and site.get('stream_review'):
        for arg in site.get('stream_inputs', ()):
            if any(row['file_path']==site['path'] and row['file_hash']==site['edit_base']['source_sha256']
                   and row['line']<=arg['line']<=row['end_line'] for row in rows):
                review.append(site['stream_review'])
                break
    if any(row.get('sync_async_peer') for row in rows):
        review.append('Compare the sync/async sibling and its imported APIs. Check ordering, cleanup and '
                      'error boundaries. Match the target execution mode; the sibling is not a specification.')
    if any(d.get('match_basis') == 'explicit_function_export' for row in rows
           for d in row.get('declaration_context', ())):
        review.append('Check imported argument order and return values. Prefer existing helpers over '
                      'reimplementing a branch. Check comments against actual code and examples; '
                      'imports are candidates, not required calls.')
    for row in rows:
        for bound in row.get('type_context', ()):
            if bound.get('field_lines'):
                review.append(f"{bound['use_file_path']}:{bound['field_lines'][0]} uses a constrained type. "
                              f"Check {bound['name']} at {bound['file_path']}:{bound['line']} before calling methods. "
                              'A default implementation does not guarantee extra methods on the generic field.')
    if any(row.get('type_context') for row in rows):
        review.append('Compare argument positions and option keys with cited declarations. '
                      'Passing or spreading a whole internal record can expose extra keys to overrides. '
                      'Types are navigation, not runtime checks.')
    if any(row.get('role') == 'completion_delegate' for row in rows):
        review.append('Check the delegated methods for existing branches before writing a parallel implementation. '
                      'A caller may cover only a subset of inputs; these static sites are not runtime guarantees.')
    if any(d.get('match_basis') == 'documented_term_with_shared_prefix' for row in rows
           for d in row.get('declaration_context', ())):
        review.append('Match documented terms to the candidate helpers and their imported rules. Check order, '
                      'consumed input, return types and error boundaries before adding duplicate logic. '
                      'A shared name prefix is not proof of a call.')
    return review


def focus_sections(sections):
    """Keep errors, provenance, coverage and continuations; skip repeated catalogs."""
    for name in ('source', 'impact', 'affected_tests'):
        data = sections[name].get('data')
        if data:
            sections[name]['data'] = {k: data[k] for k in (
                'path', 'target_symbol', 'target_resolution', 'target_coverage', 'target_candidates',
                'symbol', 'source_ids', 'omitted', 'unread_imports', 'budget_exceeded', 'next',
                'references_total', 'references_truncated', 'excluded_relationship_counts',
                'index_context', 'coverage_complete', 'freshness_scope', 'workspace_changes_unverified',
                'hit_counts', 'preview_complete', 'exhaustive', 'continuation_token', 'has_more',
                'continuation_blocked_reason', 'unverified_paths_total') if k in data}


def _covering(sources, path, line, digest=None):
    return next((key for key, s in sources.items() if s['file_path'] == path
                 and (not digest or s['file_hash'] == digest)
                 and s['line'] <= line <= s['end_line']), None)


def _caller_windows(workspace, rows, sources, max_chars, deadline):
    packet = SourcePacket(workspace, max_chars=max_chars)
    for row in rows:
        if packet.remaining <= 0 or time.monotonic() >= deadline:
            break
        path, line = row['file_path'], row['line']
        if not row.get('file_hash') or _covering(sources, path, line, row['file_hash']):
            continue
        if any(s['file_path'] == path and s['line'] <= line <= s['end_line'] for s in packet.snippets):
            continue
        try:
            packet.add(path, line, line + 2, role='caller_window', expected_hash=row['file_hash'],
                       max_chars=500, metadata={'navigation_only': True})
        except (PolicyError, OSError, ValueError):
            continue  # Keep the graph location, never manufacture source text.
    if packet.snippets:
        extra = answer_context({'data': {'snippets': packet.snippets}, 'error': None}, workspace, compact=False)
        sources.update(extra['data']['sources'])


def complete_discovery(engine, data, max_chars, max_related, deadline):
    """Use the same verified edit site for task-first and declaration-first completion."""
    from .guards import StaleIndexError
    from .response_view import _context_snippets, add_python_module_context
    from .services import code_context
    from .source_focus import eligible

    sources = data['sources']
    args = data['next_read']['arguments']
    site = data['completion_site']
    budget = max_chars - sum(len(s['text']) + 1 for s in sources.values())
    remaining = deadline - time.monotonic()
    if remaining < 0.15:
        data['before_edit']['incomplete'] = True
        return
    result = code_context(engine, args['path'], symbol=args['symbol'], mode='source',
                          expected_source_sha256=args['expected_source_sha256'],
                          max_chars=max(12000, max_chars), max_related=max_related, include_tests=bool(max_related),
                          test_question=data['intent']['requirement'], budget_seconds=min(remaining, 5.0))
    if result.get('error'):
        if result['error']['code'] == 'SOURCE_CHANGED':
            raise StaleIndexError('Completion target changed', {'path': args['path']})
        data['before_edit']['incomplete'] = True
        return
    raw = result['data']
    verified = raw.get('syntax_flow', {}).get('completion_site') or {}
    if raw.get('target_resolution') != 'unique_in_current_file' or verified.get('edit_base') != site['edit_base']:
        data['before_edit']['incomplete'] = True
        return
    # Do not display a second copy of the declaration, callers or tests. Prefer
    # local bindings and imported APIs over large class bodies in the remaining space.
    extras = {'path': args['path'], 'target_symbol':raw['target_symbol'], 'completion_site':site,
              'target_coverage':raw['target_coverage'], 'snippets':[]}
    if max_related and budget >= 100:
        add_python_module_context(engine.workspace, extras, budget)
    primary = ('completion_import_api', 'completion_import_guard', 'adapter_input', 'referenced_module_binding', 'available_declaration')
    candidates = _context_snippets(raw) if max_related else []
    guard_names = {(r['file_path'], r['symbol']) for r in candidates if r['role']=='completion_import_guard'}
    guarded_imports = {r['import_context']['line'] for r in candidates if r.get('import_context') and
                       (r['file_path'], r['import_context'].get('imported_name')) in guard_names}

    def priority(row):
        role = row['role']
        if (role == 'module_import' and row['line'] in guarded_imports or
                role == 'completion_import_api' and (row['file_path'],
                    row.get('import_context',{}).get('imported_name')) in guard_names):
            return 0
        if role=='completion_import_guard':
            return 1
        if role=='related_module_binding':
            return 2
        if role in primary or role=='module_import':
            return 3
        return 4

    rows = sorted(extras['snippets'] + candidates, key=priority)
    kept = []
    for row in rows:
        path = row['file_path']
        if time.monotonic() >= deadline:
            data['before_edit']['incomplete'] = True
            break
        if not eligible(path) or row['role'] in ('target', 'completion_module', 'file_setup') or row.get('receiver_context'):
            continue
        if any(s['file_path'] == path and s['line'] <= row['line'] and row['end_line'] <= s['end_line']
               for s in (*sources.values(), *kept)):
            continue
        cost = len(row['text']) + 1
        if cost > budget:
            data['before_edit']['incomplete'] = True
            continue
        kept.append(row)
        budget -= cost
    additional = answer_context({'data': {'snippets': kept}, 'error': None}, engine.workspace, compact=False)
    sources.update(additional['data']['sources'])
    sections = {'source':{'data':{'source_ids':list(sources)}}, 'impact':{}, 'affected_tests':{}}
    contract = generation_contract(engine.workspace, sections, raw, sources, deadline=deadline, max_chars=0)
    contract['evidence_limits']['contract_scope'] = 'current_source_only'
    contract['available_sources'] = [key for key,s in sources.items() if s['role'] in primary or
                                     s['role'] in ('module_import','related_module_binding')]
    contract['evidence_limits']['source_omissions'] |= bool(data['before_edit'].get('incomplete'))
    guards = [key for key,s in sources.items() if s['role']=='completion_import_guard']
    if guards:
        contract['imported_error_branches'] = guards
        contract['evidence_limits']['caller_error_translation_verified'] = False
        contract['before_edit'].append('These branches belong to the imported helper. Preserve distinct error cases; '
                                       'the caller’s public messages are not established by helper exceptions.')
    data['generation_contract'] = contract
    versions = {(s['file_path'],s['file_hash']) for s in sources.values()}
    for path,expected in versions:
        if engine.workspace.hash_file(path, allow_missing=True) != expected:
            raise StaleIndexError('Source changed while adding completion evidence', {'path':path})


def generation_contract(workspace, sections, raw, sources, *, deadline, max_chars):
    path, symbol = raw.get('path'), raw.get('target_symbol')
    coverage = raw.get('target_coverage') or {}
    start, end = coverage.get('declaration_start_line'), coverage.get('declaration_end_line')
    ids = [key for key in (sections['source'].get('data') or {}).get('source_ids', [])
           if start and end and sources[key]['file_path'] == path
           and sources[key]['line'] <= end and sources[key]['end_line'] >= start]
    complete = bool(ids and symbol and raw.get('target_resolution') == 'unique_in_current_file'
                    and coverage.get('extent_verified') and coverage.get('complete'))
    impact = sections['impact'].get('data') or {}
    item = next((i for i in impact.get('items', [impact]) if symbol and i.get('symbol') == symbol), {})
    refs = [r for r in item.get('references', []) if r.get('dst_symbol') == symbol
            and r.get('resolution') == 'unique' and r.get('file_path') and r.get('line')]
    calls = [r for r in refs if r['edge_type'] in ('CALLS', 'ASYNC_CALLS', 'API_CALLS')
             and not is_test_path(r['file_path'])]
    calls.sort(key=lambda r: r['file_path'] == path)
    if complete:
        _caller_windows(workspace, calls[:12], sources, max_chars, deadline)

    def relation(row):
        return {**{k: row[k] for k in ('claim_id', 'file_path', 'line', 'src_symbol', 'edge_type', 'resolution')},
                'source_id': _covering(sources, row['file_path'], row['line'], row.get('file_hash'))}

    # Keep syntax-only callers usable without an index. A lexical match must
    # never inherit graph confidence merely by sharing a short symbol name.
    sites = {(r['file_path'], r['line']): relation(r) for r in calls}
    for row in raw.get('snippets', []):
        role, file = row['role'], row['file_path']
        if role == 'python_caller':
            line = row['line']
        elif role == 'go_caller':
            line = row['usage']['line']
        elif role == 'method_call':
            line = row.get('method_context', {}).get('call_line')
        else:
            line = row.get('call_context', {}).get('call_line')
        locations = [line] + [call['call_line'] for call in row.get('additional_calls', ())]
        for location in locations:
            if location and row['line'] <= location <= row['end_line'] and not is_test_path(file):
                if key := _covering(sources, file, location, row['file_hash']):
                    sites.setdefault((file, location), dict(file_path=file, line=location, source_id=key,
                                                           resolution='lexical_candidate'))
    callers = list(sites.values())[:12]

    tests = {}
    for key in (sections['source'].get('data') or {}).get('source_ids', []):
        source = sources[key]
        for test in source.get('test_context', []):
            selector = test.get('test_selector') or test.get('go_test_name')
            identity = test['file_path'], selector, test.get('line')
            entry = tests.setdefault(identity, dict(file_path=identity[0], selector=selector, line=identity[2],
                                     source_ids=[], executed=False, resolution='lexical_candidate'))
            entry['source_ids'].append(key)
    preview = sections['affected_tests'].get('data') or {}
    files = {key[0] for key in tests}
    navigation = dict.fromkeys(preview.get('direct_test_candidates', []), 'direct_candidate')
    for row in (preview.get('test_import_candidates') or {}).get('candidates', []):
        navigation.setdefault(row['test_path'], 'import_candidate')
    for file, kind in navigation.items():
        if file not in files:
            tests[file] = dict(file_path=file, resolution=kind, binding_verified=False, executed=False,
                               scope='changed_anchors_not_target_specific')

    flow = raw.get('syntax_flow') or {}
    boundaries = []
    if not flow.get('completion_site'):
        for fact in flow.get('facts', []):
            if fact.get('kind') not in ('branch', 'return', 'raise', 'throw'):
                continue
            if key := _covering(sources, path, fact['line'], flow.get('file_hash')):
                boundaries.append(dict(kind=fact['kind'], line=fact['line'], source_id=key))
    dependencies = []
    type_info = (raw.get('source_bindings') or {}).get('type_context') or {}
    missing_witnesses = 0
    for key in (sections['source'].get('data') or {}).get('source_ids', []):
        for dep in sources[key].get('type_context', []):
            if not dep.get('origin'):
                continue
            use = _covering(sources, dep['use_file_path'], dep['use_line'])
            binding = dep.get('import_context')
            if not use or (binding and not binding.get('source_id')):
                missing_witnesses += 1
                continue
            dependencies.append(dict(kind='type', symbol=dep['name'], origin=dep['origin'],
                use_line=dep['use_line'], use_source_id=use, source_id=key,
                **({'import_source_id':binding['source_id']} if binding else {}),
                body_complete=dep['declaration_complete'], binding_verified=False))
    for dep in (raw.get('source_dependencies') or {}).get('candidates', []):
        dest = next((s for s in raw['snippets'] if s['claim_id'] == dep.get('snippet_id')), None)
        if dest and (key := _covering(sources, dest['file_path'], dest['line'], dest['file_hash'])):
            dependencies.append(dict(symbol=dep.get('candidate_symbol'), source_id=key,
                use_line=dep.get('line'), body_complete=dep.get('body_complete'), binding_verified=False))
    errors = [name for name, section in sections.items() if section.get('error')]
    imports = [relation(r) for r in refs if r['edge_type'] == 'IMPORTS']
    constraints = item.get('source_contracts', {})
    limits = {'packet_exhaustive': False, 'sections_with_errors': errors,
              'type_references_omitted': type_info.get('pending_references', 0) + missing_witnesses,
              'type_references_unresolved': type_info.get('unresolved_references', 0),
              'callers_omitted': max(0, len(sites)-12), 'references_truncated': item.get('references_truncated'),
              'imports_omitted': max(0, len(imports)-8), 'flow_status': flow.get('status'),
              'constraints_truncated': bool(constraints.get('truncated') or len(constraints.get('constraints', [])) > 8),
              'tests_omitted': max(0, len(tests)-8), 'boundaries_omitted': max(0, len(boundaries)-12),
              'dependencies_omitted': max(0, len(dependencies)-8), 'source_omissions': bool(raw.get('omitted'))}
    partial = (errors or not item or raw.get('budget_exceeded') or raw.get('omitted')
               or type_info.get('status') not in (None, 'disabled', 'bounded') or limits['type_references_unresolved']
               or any(v for k,v in limits.items() if k.endswith(('_omitted', '_truncated')))
               or flow.get('facts_omitted') or preview.get('preview_complete') is False
               or any(c['source_id'] is None for c in callers)
               or any(not dep['body_complete'] for dep in dependencies))
    status = 'blocked' if not complete else 'partial' if partial else 'ready_with_bounded_evidence'
    result = {
        'status': status, 'target': dict(path=path, requested_symbol=raw.get('requested_symbol'),
            resolved_symbol=symbol, resolution=raw.get('target_resolution'), source_ids=ids),
        'callers': callers, 'imports': imports[:8],
        'dependencies': dependencies[:8], 'tests': list(tests.values())[:8], 'behavior_sites': boundaries[:12],
        'source_constraints': constraints.get('constraints', [])[:8],
        'must_preserve': ['Signature, caller-visible results, exceptions and state unless the task changes them.'],
        'before_edit': ['Resolve blocked targets first. Inspect cited branches, caller uses and unexecuted examples.'],
        'after_edit': ['Verify the exact proposed edit against original tests before delivery.'],
        'evidence_limits': limits,
    }
    site = flow.get('completion_site')
    result['before_edit'].extend(completion_review(site if complete else None, sources.values()))
    if complete and site and site.get('edit_base'):
        result['edit_base'] = site['edit_base']
        for key in ('owner_members', 'test_titles'):
            if site.get(key):
                result[key] = site[key]
        for arg in site.get('stream_inputs', [])[:4]:
            if key := _covering(sources,path,arg['line'],flow.get('file_hash')):
                result.setdefault('stream_inputs', []).append({**arg,'source_id':key,'binding_verified':False})
    return result

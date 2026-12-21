"""Reuse bounded source navigation for short declaration discoveries."""
import time

from .code_context import SourcePacket, _add_source_dependencies, _add_local_declarations, _analyze_packet_file
from .source_bindings import add_source_bindings


def add_discovery_imports(engine, packet, path, target, *, deadline):
    # Keep the main declaration and other ranked candidates' space intact. A
    # separate bounded packet also keeps the helper file limit independent of
    # the discovery ranking cache. Neither packet executes code or initializers.
    local = SourcePacket(packet.workspace, max_chars=min(1500, packet.remaining))
    local.files[path] = packet.files[path]
    local.texts[path] = packet.texts[path]
    bindings = add_source_bindings(local, path, target, runtime=engine.index.tree_sitter,
        deadline=deadline, limit=2, include_types=False)
    uses = bindings.get('import_value_uses', ())
    imports, verified_uses = {}, []
    omitted = max(0, len(uses) - 2)
    for use in uses[:2]:
        claim = local.add(path, use['import_line'], use['import_end_line'], role='import_witness')
        shown = next((s for s in local.snippets if s['claim_id'] == claim), None)
        if shown is None or shown['end_line'] < use['import_end_line']:
            omitted += 1
            continue
        imports[use['destination']] = claim
        verified_uses.append(use)
    # Only the named value-import uses that passed the existing lexical walk
    # feed this expansion. Raw analyzer CALLS and receiver guesses are excluded.
    dependencies = _add_source_dependencies(engine, local, path, target, [],
        {'language': target['language']}, limit=2, deadline=deadline,
        binding_uses=verified_uses, include_receivers=False)
    items = []
    for candidate in bindings.get('candidates', ()):
        shown = next(s for s in local.snippets if s['claim_id'] == candidate['snippet_id'])
        complete = candidate['declaration_complete']
        items.append({'name': candidate['name'], 'file_path': path, 'line': shown['line'],
            'end_line': shown['end_line'], 'source_read_complete': complete,
            'navigation_only': True, 'identity_unverified': True,
            'status': 'module_const_source', 'snippet_ids': [candidate['snippet_id']],
            'next': None if complete else {'tool': 'code_context', 'path': path,
                'line': candidate['line'], 'mode': 'source', 'max_related': 0,
                'expected_source_sha256': local.files[path][0]}})
    for candidate in dependencies['candidates']:
        shown = next(s for s in local.snippets if s['claim_id'] == candidate['snippet_id'])
        complete = (shown.get('body_extent_verified', False)
                    and not shown.get('declaration_truncated', True)
                    and not shown.get('range_truncated', True))
        import_id = imports.get(candidate['requested_symbol']) or candidate['import_snippet_id']
        ids = [candidate['snippet_id'], import_id, candidate['usage_snippet_id']]
        ids.extend(hop['snippet_id'] for hop in candidate['export_chain'])
        items.append({'name': candidate['candidate_symbol'], 'file_path': candidate['candidate_path'],
            'line': shown['line'], 'end_line': shown['end_line'],
            'status': 'import_source_candidate', 'resolution': 'path_candidate',
            'navigation_only': True, 'identity_unverified': True,
            'source_read_complete': complete, 'snippet_ids': ids,
            'next': None if complete else {'tool': 'code_context', 'path': candidate['candidate_path'],
                'symbol': candidate['candidate_symbol'], 'mode': 'source', 'max_related': 0,
                'expected_source_sha256': shown['file_hash']}})
    _merge_dependency_sources(packet, local, items)
    return {'status': bindings['status'], 'items': items,
        'omitted': omitted + len(dependencies['unresolved']) + len(local.omitted), 'exhaustive': False,
        'interpretation': 'Bounded named value-import and module-const source navigation; helper source '
            'and import statements are inspected, runtime binding and upstream dependencies are not verified.'}


def _merge_dependency_sources(packet, local, items):
    """Remap local excerpt IDs into the shared discovery source packet."""
    mapped = {}
    for snippet in local.snippets:
        mapped[snippet['claim_id']] = packet.add(snippet['file_path'], snippet['line'], snippet['end_line'],
            role=snippet['role'], expected_hash=snippet['file_hash'],
            metadata={key: snippet[key] for key in ('body_extent_verified', 'declaration_truncated',
                'navigation_only', 'identity_unverified', 'symbol', 'usage', 'interpretation') if key in snippet})
    for item in items:
        item['snippet_ids'] = list(dict.fromkeys(mapped[key] for key in item['snippet_ids'] if mapped.get(key)))


def add_go_discovery_helpers(engine, packet, path, target, *, deadline):
    local = SourcePacket(packet.workspace, max_chars=min(4000, packet.remaining))
    local.files[path] = packet.files[path]
    local.texts[path] = packet.texts[path]
    declarations, edges, analysis = _analyze_packet_file(engine, local, path, deadline)
    if analysis['status'] != 'analyzed':
        return {'status': analysis['status'], 'items': [], 'omitted': 0, 'exhaustive': False}
    available = _add_local_declarations(local, path, target, declarations,
        enabled=True, edges=edges, deadline=deadline)
    dependencies = _add_source_dependencies(engine, local, path, target, edges, analysis,
        limit=2, deadline=deadline)
    candidates = [(row, 'go_local_call_candidate') for row in available
        if row['match_basis'] in {'call_spelling_in_lexical_body', 'call_spelling_in_direct_helper'}]
    candidates.extend((row, 'go_package_call_candidate') for row in dependencies['candidates'])
    items = []
    for candidate, status in candidates:
        shown = next(row for row in local.snippets if row['claim_id'] == candidate['snippet_id'])
        complete = bool(candidate['body_complete'])
        items.append({'name': candidate['symbol'], 'file_path': shown['file_path'],
            'line': shown['line'], 'end_line': shown['end_line'], 'status': status,
            **({'receiver_type_hint':candidate['receiver_type_hint']} if candidate.get('receiver_type_hint') else {}),
            'navigation_only': True, 'identity_unverified': True,
            'source_read_complete': complete,
            'snippet_ids': [shown['claim_id'], *candidate.get('receiver_witness_snippet_ids', [])],
            'next': None if complete else {'tool': 'code_context', 'mode': 'source', **candidate['next']}})
    # Drop optional nearby declarations, not the current call witnesses. Only
    # snippets referenced by these items become additional discovery evidence.
    used = {key for item in items for key in item['snippet_ids']}
    local.snippets = [row for row in local.snippets if row['claim_id'] in used]
    _merge_dependency_sources(packet, local, items)
    return {'status': 'time_budget' if time.monotonic() >= deadline else 'bounded',
        'items': items, 'omitted': len(local.omitted), 'exhaustive': False,
        'interpretation': 'Bounded Go call-spelling source candidates, including direct same-file helper '
            'calls and one local helper hop, plus method declarations matching explicit receiver/field-type '
            'spellings. Arbitrary selectors remain excluded; compiler identity, build selection and '
            'complete dependencies remain unverified.'}

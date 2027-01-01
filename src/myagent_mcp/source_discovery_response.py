"""Bound the actual two-representation MCP discovery reply without losing witnesses."""
from copy import deepcopy
import json

from .envelope import fail, ok, provenance_bundle


SOURCE_DISCOVERY_MCP_BYTES = 18000


def _query_rank(row, query):
    names = (row.get('name', ''), row.get('qualified_name', ''))
    return (0 if query in names else 1 if query.casefold() in
            (name.casefold() for name in names) else 2)


def serialized_mcp_bytes(envelope):
    text = json.dumps(envelope, ensure_ascii=False, separators=(',', ':'))
    result = {'content': [{'type': 'text', 'text': text}], 'structuredContent': envelope, 'isError': False}
    # ASCII escaping bounds clients that serialize non-ASCII as escapes too.
    return len(json.dumps(result, ensure_ascii=True, separators=(',', ':')).encode('utf-8'))


def _largest_dependency(data):
    """Select one optional item, accounting for shared/declaration witnesses."""
    primary = {row['source_id'] for row in data['symbols']}
    references = {}
    candidates = []
    for row in data['symbols']:
        for index, item in enumerate(row.get('binding_dependencies', {}).get('items', [])):
            candidates.append((row, index, item))
            for key in set(item.get('source_ids', [])):
                references[key] = references.get(key, 0) + 1
    if not candidates:
        return None

    def cost(candidate):
        item = candidate[2]
        exclusive = {key: data['sources'][key] for key in item.get('source_ids', [])
                     if key in data['sources'] and key not in primary and references[key] == 1}
        return serialized_mcp_bytes({'item': item, 'sources': exclusive})

    row, index, _ = max(candidates, key=cost)
    return row, index


def bounded_source_discovery(envelope):
    if envelope.get('error') or (envelope.get('data') or {}).get('query_mode') != 'source':
        return envelope
    data = deepcopy(envelope['data'])
    presentation = data.setdefault('presentation', {})
    original_count = len(data['symbols']) + presentation.get('wire_budget_omitted', 0)
    deferred_bindings = presentation.get('wire_budget_deferred_bindings', 0)
    omitted_items = presentation.get('wire_budget_omitted_dependency_items', 0)
    while True:
        for coverage in data.get('query_coverage', []):
            coverage['returned'] = sum(coverage['query'] in row.get('matched_queries', [])
                                       for row in data['symbols'])
        for coverage in data.get('path_coverage', []):
            coverage['returned'] = sum(row['file_path'] == coverage['path'] for row in data['symbols'])
        presentation.update(returned=len(data['symbols']),
                            omitted_observed=presentation.get('observed_matches', original_count) - len(data['symbols']),
                            mcp_byte_budget=SOURCE_DISCOVERY_MCP_BYTES,
                            wire_budget_omitted=original_count - len(data['symbols']),
                            wire_budget_deferred_bindings=deferred_bindings,
                            wire_budget_omitted_dependency_items=omitted_items)
        from .retrieval import summary
        data.update(summary(data.get('search',{}),presentation.get('observed_matches',original_count),len(data['symbols'])))
        data['has_more'] = bool(data.get('next'))
        if presentation['wire_budget_omitted']:
            data['truncated_by'].append('response_bytes')
        if data['truncated_by']:
            data['status'] = 'partial'
        used = {row['source_id'] for row in data['symbols']}
        used.update(key for key, source in data['sources'].items() if source.get('role') == 'literal_context')
        used.update(key for row in data['symbols']
                    for item in row.get('binding_dependencies', {}).get('items', [])
                    for key in item.get('source_ids', []))
        data['sources'] = {key: row for key, row in data['sources'].items() if key in used}
        # Cite the actual supplied excerpts once. Symbol navigation and next
        # locations repeat those witnesses; they are not additional evidence.
        provenance, meta = provenance_bundle({'sources': data['sources']})
        provenance.append({'source': 'current_source'})
        result = ok(data, provenance, provenance_meta=meta)
        if serialized_mcp_bytes(result) <= SOURCE_DISCOVERY_MCP_BYTES:
            return result
        if not presentation.get('metadata_compacted_for_budget'):
            # Prefer inspected source over repeated catalogue prose and a
            # second clickable rendering of the same source-ID location.
            # Keep the concrete search limits, identity flags, hashes, ranges,
            # read-completeness and follow-ups in their existing data fields.
            presentation['metadata_compacted_for_budget'] = True
            data['citation_format'] = ('Cite [source_id:start-end] using the returned sources. '
                'Citations verify current text locations, not semantic support or execution.')
            data['interpretation'] = ('Bounded current-source declaration and helper navigation, never exhaustive. '
                'declaration_read_complete and source_read_complete cover only the shown definition text. '
                'Names, overloads, imports and call/receiver spellings are lexical navigation, not compiler/runtime '
                'identity, build/platform selection, runtime values, decorators or caller compatibility. '
                'Follow next for missing premises; an empty bounded search is not proof of absence.')
            # These ranking explanations repeat navigation policy, not source
            # evidence or concrete limits. Retain all measured search counters.
            data.get('search', {}).pop('traversal_order', None)
            presentation.pop('ranking', None)
            for source in data['sources'].values():
                source.pop('file_citation', None)
                if source.get('navigation_only') and source.get('identity_unverified'):
                    source.pop('interpretation', None)
            for row in data['symbols']:
                row.get('binding_dependencies', {}).pop('interpretation', None)
            continue
        # In a multi-name request keep one candidate per spelling before
        # spending the reply on duplicates/fuzzy alternatives. Otherwise a
        # second spelling's premises can lose to the first spelling's fanout.
        redundant = next((index for index in range(len(data['symbols'])-1, -1, -1)
            if (data.get('queries') or data.get('path_coverage')) and all(any(query in other.get('matched_queries', [])
                and _query_rank(other, query) <= _query_rank(data['symbols'][index], query)
                for other_index, other in enumerate(data['symbols']) if other_index != index)
                for query in data['symbols'][index].get('matched_queries', []))
            and (not data.get('path_coverage') or any(other['file_path'] == data['symbols'][index]['file_path']
                 for other_index, other in enumerate(data['symbols']) if other_index != index))), None)
        if redundant is not None:
            data['symbols'].pop(redundant)
            continue
        # Preserve complete item/witness bundles rather than discarding an
        # entire group. Largest marginal wire cost frees space without double
        # counting witnesses shared with another helper or the declaration.
        optional = _largest_dependency(data)
        if optional is not None:
            row, index = optional
            dependencies = row['binding_dependencies']
            dependencies['items'].pop(index)
            dependencies['wire_budget_omitted_items'] = dependencies.get('wire_budget_omitted_items', 0) + 1
            dependencies.setdefault('discovery_status', dependencies['status'])
            dependencies['status'] = 'wire_budget_partial' if dependencies['items'] else 'wire_budget_deferred'
            dependencies['exhaustive'] = False
            dependencies['next'] = row['next']
            omitted_items += 1
            if not dependencies['items']:
                deferred_bindings += 1
            continue
        if not data['symbols'] and data['sources']:
            data['sources'].popitem()
            presentation['literal_context_truncated'] = True
            continue
        if not data['symbols']:
            return fail('RESPONSE_BUDGET_EXCEEDED',
                        'Discovery metadata cannot fit its MCP byte budget; shorten the query or path scope.')
        data['symbols'].pop()

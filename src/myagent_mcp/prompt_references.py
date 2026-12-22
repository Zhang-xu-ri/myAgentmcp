"""Fetch bounded incoming-reference evidence before handing a question to a client."""
from __future__ import annotations

import time

from . import services
from .response_view import answer_context


def supplement_current(engine, data, symbol, path, *, seconds, chars):
    """Optional navigation must not replace, delay behind a build, or invalidate source-only results."""
    if not symbol or not path or seconds < 0.15 or chars < 500 or not hasattr(engine, 'guard'):
        return
    if not engine.code_lock.acquire(blocking=False):
        return
    try:
        if engine.index_build_status()['state'] not in ('idle', 'partial', 'complete'):
            return
        if engine.index.index_coverage()['status'] not in ('complete', 'incomplete'):
            return
        packet = {'path':path,'target_symbol':symbol,'sources':dict(data['sources'])}
        context = preload_references(engine, packet, max_sources=2, max_chars=min(3000,chars),
                                     budget_seconds=min(seconds,0.45))
        if context['status'] != 'bounded':
            return
        refs = [r for r in context['references'] if r['source_ids']]
        if not refs:
            return
        for ref in refs:
            for key in ref['source_ids']:
                data['sources'][key] = packet['sources'][key]
        data['indexed_navigation'] = {
            'target':symbol, 'coverage_complete':context['index_context']['coverage_complete'],
            'exhaustive':False, 'binding_verified':False, 'freshness_scope':'returned_source_witnesses',
            'sites':[{k:r[k] for k in ('line','source_ids','edge_type','navigation_depth')} for r in refs],
        }
    finally:
        engine.code_lock.release()


def _navigation(engine, symbol, path, budget_seconds):
    """Scoped navigation only; emitted source witnesses are hash-checked below.

    Public find_references keeps its full-workspace guard and identity contract.
    A prompt needs candidate locations, not uninspected graph identity claims.
    """
    def collect(guard):
        navigation = engine.index._reference_navigation(
            symbol, deadline=guard['_preview_deadline'], path=path)
        exact = [row for row in navigation['references']
                 if row.get('edge_type') not in {'DEFINES', 'CONTAINS'}]
        rows = [*exact, *navigation['candidates']]
        from .reference_values import reference_values
        values = reference_values(engine.workspace, symbol, rows, limit=16,
            budget_seconds=max(0.0, min(0.75, guard['_preview_deadline'] - time.monotonic())))
        rows.extend(values['candidates'])
        candidates, seen = [], set()
        for row in rows:
            identity = (row['file_path'], row['line'], row['src_symbol'], row['dst_symbol'], row['edge_type'])
            if identity in seen:
                continue
            seen.add(identity)
            candidates.append({**row, 'resolution': 'none', 'binding_verified': False,
                               'navigation_only': True})
        return {'candidates': candidates, 'outgoing_windows': navigation.get('outgoing_windows', []),
                'candidates_truncated': navigation['truncated']
                or values['truncated'] or len(exact) >= 64,
                'navigation_budget_exceeded': navigation['budget_exceeded'],
                'visited_symbols': navigation.get('visited_symbols', [symbol]),
                'navigation_truncated': navigation.get('navigation_truncated', False),
                'freshness_scope': 'returned_source_witnesses',
                'workspace_changes_unverified': True, 'exhaustive': False}
    return services.guarded_preview(engine, collect, budget_seconds=budget_seconds, paths=[path])


def preload_references(engine, data, *, max_sources=4, max_chars=6000, budget_seconds=2.0):
    target = data.get('target_symbol')
    if not target:
        return {'status': 'skipped', 'reason': 'target_not_unique', 'exhaustive': False}
    started = time.monotonic()
    # Optional graph expansion must leave time to read the evidence it found.
    navigation_budget = min(0.75, max(0.0, budget_seconds * 0.4))
    envelope = _navigation(engine, target, data['path'], navigation_budget)
    if envelope.get('error'):
        return {'status': 'unavailable', 'error': envelope['error'], 'exhaustive': False,
                'interpretation': 'Only the supplied source excerpts are available; no graph evidence was used.'}
    query = envelope['data']
    rows = [r for r in (*query.get('references', []), *query.get('candidates', []))
            if r.get('edge_type') not in {'DEFINES', 'CONTAINS'}]
    result = {'status': 'bounded', 'symbol': target, 'references': [], 'exhaustive': False,
              'sampled_relationships': len(rows), 'query_truncated': bool(
                  query.get('candidates_truncated') or query.get('references_truncated')
                  or query.get('references_total', 0) >= 64),
              'index_context': query.get('index_context'), 'max_new_sources': max_sources,
              'max_source_chars': max_chars, 'budget_seconds': budget_seconds,
              'navigation_budget_seconds': navigation_budget,
              'navigation_budget_exceeded': query.get('navigation_budget_exceeded', False),
              'visited_symbols': query.get('visited_symbols', [target]),
              'navigation_truncated': query.get('navigation_truncated', False),
              'freshness_scope': 'returned_source_witnesses', 'workspace_changes_unverified': True,
              'interpretation': 'Hash-checked source witnesses from indexed navigation, not an exhaustive '
                  'caller or test list. Unreturned/new files were not checked. All receiver/endpoint '
                  'matches remain unverified navigation candidates; no tests were executed. '
                  'Depth > 1 identifies an indirect lead reached through file-local helpers, not a '
                  'direct caller of the requested target. navigation_routes are unverified routes, not call-chain proofs.',
              'navigation_routes': {}}
    sources = data.setdefault('sources', {})
    added, used = {}, 0
    # Select each owner's shortest route before spending source-read slots.
    # File diversity applies within a distance tier: a remote benchmark must
    # not displace a direct same-file caller merely because it is cross-file.
    owners_by_path = {}
    rank = lambda row: (row.get('navigation_depth', 1), row['line'])
    for row in rows:
        key = (row['file_path'], row['src_symbol'], row.get('usage') or row['edge_type'])
        if key not in owners_by_path or rank(row) < rank(owners_by_path[key]):
            owners_by_path[key] = row
    tiers = {}
    for key, row in sorted(owners_by_path.items(), key=lambda item: (
            item[1].get('navigation_depth', 1), item[1]['file_path'] == data['path'], item[0])):
        tier = tiers.setdefault(row.get('navigation_depth', 1), {})
        tier.setdefault(row['file_path'], []).append(row)
    ordered = []
    for by_file in tiers.values():
        while any(by_file.values()):
            for group in by_file.values():
                if group:
                    ordered.append(group.pop(0))
    fetched, owners = 0, set()
    if query.get('outgoing_windows'):
        from .code_context import SourcePacket
        from .guards import StaleIndexError
        packet = SourcePacket(engine.workspace, max_chars=max_chars)
        covered_paths = set()
        for window in query['outgoing_windows']:
            if fetched >= min(2, max_sources) or time.monotonic() - started >= budget_seconds:
                break
            path = window['path']
            call_sites = window['methods']
            # Each lookup must have an inspected call site in the original
            # target, even when the index guard checked only that one path.
            if path in covered_paths or not all(any(
                    s['role'] == 'target' and s['file_path'] == data['path'] and s['file_hash'] == digest
                    and s['line'] <= line <= s['end_line'] for s in sources.values())
                    for _, line, digest in call_sites.values()):
                continue
            locations = [position for position, _, _ in call_sites.values()]
            if packet.remaining < 500:
                break
            fetched += 1
            try:
                snippet_id = packet.add(path, min(locations)-15, max(locations)+12, role='outgoing_method_candidates',
                    expected_hash=window['file_hash'], max_chars=min(2200, packet.remaining),
                    metadata={'navigation_only': True, 'identity_unverified': True})
            except StaleIndexError:
                return {'status': 'source_changed', 'error': {'code': 'SOURCE_CHANGED', 'path': path},
                        'exhaustive': False}
            except ValueError:
                continue
            if not snippet_id:
                continue
            snippet = packet.snippets[-1]
            hits = [{'declaration_line': decl, 'target_call_line': call, 'method': name}
                    for name, (decl, call, _) in call_sites.items() if decl <= snippet['end_line']]
            if len(hits) < 2:
                packet.snippets.pop()
                continue
            result.setdefault('outgoing_sites', []).append({'file_path': path, 'owner': window['owner'],
                'receiver_spelling': window['receiver'], 'sites': hits, 'binding_verified': False})
            covered_paths.add(path)
        selected = answer_context({'data': {'path': data['path'], 'snippets': packet.snippets},
                                   'error': None}, engine.workspace)['data']
        for key, source in selected['sources'].items():
            if key not in sources:
                added[key] = source
                used += len(source['text'])
        if selected['sources']:
            result['outgoing_declarations'] = {
                'source_ids': list(selected['sources']), 'binding_verified': False,
                'basis': 'Nearby method declarations share spellings with multiple calls on one receiver in the target.'}
    for row in ordered:
        if len(result['references']) >= 12:
            break
        path, line, digest = row['file_path'], row['line'], row.get('file_hash')
        source_ids = [key for key, source in {**sources, **added}.items()
                      if source['file_path'] == path and source['file_hash'] == digest
                      and source['line'] <= line <= source['end_line']]
        owner = None
        coverage = None
        if (not source_ids and fetched < max_sources and max_chars-used >= 500
                and time.monotonic() - started < budget_seconds):
            fetched += 1
            packet = services.code_context(engine, path, line=line, max_chars=min(1800, max_chars-used),
                max_related=0, budget_seconds=min(0.5, max(0.0, budget_seconds - (time.monotonic()-started))), mode='source',
                expected_source_sha256=digest, include_tests=False)
            if packet.get('error'):
                # Discard the whole graph supplement after a race; never mix
                # pre-change edges with a post-change source window.
                return {'status': 'source_changed' if packet['error'].get('code') == 'SOURCE_CHANGED' else 'unavailable',
                        'error': packet['error'], 'exhaustive': False}
            selected = answer_context(packet, engine.workspace)['data']
            owner, coverage = selected.get('target_symbol'), selected.get('target_coverage')
            fresh = {key: source for key, source in selected['sources'].items()
                     if key not in sources and key not in added}
            chars = sum(len(source.get('text', '')) for source in fresh.values())
            if chars > max_chars-used:
                continue
            added.update(fresh)
            used += chars
            source_ids = [key for key, source in selected['sources'].items()
                          if source['file_path'] == path and source['file_hash'] == digest
                          and source['line'] <= line <= source['end_line']]
        identity = (path, owner or row.get('src_symbol'), row.get('usage', row['edge_type']))
        if identity in owners:
            continue
        owners.add(identity)
        via = row.get('navigation_via', [])
        route_id = None
        if via:
            routes = result['navigation_routes']
            route_id = next((key for key, route in routes.items() if route == via), None)
            if route_id is None:
                route_id = f'V{len(routes)+1}'
                routes[route_id] = via
        result['references'].append({
            'file_path': path, 'line': line, 'file_hash': digest,
            'source_symbol': owner or row.get('src_symbol'),
            'source_symbol_basis': 'source_declaration' if owner else 'indexed_or_lexical_spelling',
            'endpoint': row['dst_symbol'], 'edge_type': row['edge_type'],
            'usage': row.get('usage'), 'resolution': row.get('resolution', 'none'),
            'queried_symbol': row.get('queried_symbol', target),
            'navigation_depth': row.get('navigation_depth', 1),
            'navigation_route': route_id,
            'binding_verified': row.get('binding_verified', False),
            'navigation_only': bool(row.get('navigation_only', False)),
            'source_ids': source_ids, 'source_coverage': coverage,
            'next': None if source_ids else {'path': path, 'line': line,
                'mode': 'source', 'response_detail': 'answer', 'max_related': 0,
                'expected_source_sha256': digest},
        })
    # All excerpts must still describe the same bytes when joined into a prompt.
    witnesses = {(s['file_path'], s['file_hash']) for s in (*sources.values(), *added.values())}
    witnesses.update((r['file_path'], r['file_hash']) for r in result['references'])
    witnesses.update((hop['file_path'], hop['file_hash']) for route in result['navigation_routes'].values()
                     for hop in route)
    for path, digest in witnesses:
        try:
            current = engine.workspace.hash_file(path)
        except Exception:
            current = None
        if current != digest:
            return {'status': 'source_changed', 'error': {'code': 'SOURCE_CHANGED', 'path': path},
                    'exhaustive': False}
    sources.update(added)
    result.update(prefetched_sources=fetched, source_chars=used,
                  omitted_relationships=len(rows)-len(result['references']),
                  elapsed_ms=round((time.monotonic()-started)*1000, 3))
    return result

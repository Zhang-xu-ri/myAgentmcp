"""Fill already located test-source gaps without another repository search."""
from __future__ import annotations

import time

from .code_context import SourcePacket
from .guards import StaleIndexError
from .response_view import answer_context


def _test_gaps(sources):
    # A test can go through a local assertion helper instead of naming the target.
    spans = sorted((s['file_path'], s['file_hash'], s['line'], s['end_line'])
                   for s in sources if s.get('role') == 'related_test_source')
    previous, end = None, 0
    for path, digest, first, last in spans:
        if previous != (path, digest):
            previous, end = (path, digest), last
            continue
        if 1 <= first - end - 1 <= 20:
            yield path, digest, end + 1, first - 1
        end = max(end, last)


def preload_test_continuations(engine, data, *, max_chars=4000, max_sources=3,
                               budget_seconds=0.4, total_source_chars=12000):
    sources = data['sources']
    search = data.get('test_search', {})
    pending = search.get('next_tests', [])
    allowance = max(0, min(max_chars, total_source_chars - sum(len(s['text']) + 1 for s in sources.values())))
    result = {'prefetched': 0, 'new_source_chars': 0, 'max_source_chars': allowance,
              'max_sources': max_sources, 'budget_seconds': budget_seconds,
              'exhaustive': False, 'executed': False,
              'scope': 'Already located test-source windows only; no new search or test execution.'}
    if not pending and not any(_test_gaps(sources.values())):
        return result
    deadline = time.monotonic() + budget_seconds
    packet = SourcePacket(engine.workspace, max_chars=allowance)
    remaining = []
    added = {}
    for row in pending:
        path, digest = row['file_path'], row['file_hash']
        first, last = row['line'], row['end_line']
        # Existing exact-version source need not be copied into a second window.
        if any(s['file_path'] == path and s['file_hash'] == digest
               and s['line'] <= first <= last <= s['end_line']
               for s in (*sources.values(), *added.values())):
            continue
        if result['prefetched'] >= max_sources or not packet.remaining or time.monotonic() >= deadline:
            remaining.append(row)
            continue
        start_count = len(packet.snippets)
        ref = packet.add(path, first, last, role='related_test_source', expected_hash=digest,
                         metadata={'navigation_only': True, 'identity_unverified': True,
                                   'executed': False})
        if not ref:
            remaining.append(row)
            continue
        snippet = next(s for s in packet.snippets if s['claim_id'] == ref)
        snippet['next'] = ({'tool': 'code_context', 'path': path, 'line': snippet['end_line'] + 1,
                            'mode': 'range', 'max_related': 0, 'expected_source_sha256': digest}
                           if snippet['end_line'] < last else None)
        envelope = {'data': {'path': path, 'snippets': packet.snippets[start_count:]},
                    'provenance': [], 'error': None}
        added.update(answer_context(envelope, engine.workspace)['data']['sources'])
        result['prefetched'] += 1
        if snippet['next']:
            remaining.append({**row, 'line': snippet['end_line'] + 1, 'next': snippet['next']})
    # Only fill complete, nonblank gaps after explicit continuations. Never
    # label the intervening source as a matched test or an executed check.
    result['gap_windows'] = 0
    for path, digest, first, last in _test_gaps((*sources.values(), *added.values())):
        if remaining or result['prefetched'] >= max_sources or not packet.remaining or time.monotonic() >= deadline:
            break
        _, lines = packet.read(path, digest)
        if not any(line.strip() for line in lines[first-1:last]):
            continue
        cost = sum(len(f'{n}: {lines[n-1]}\n') for n in range(first, last+1))
        if cost > packet.remaining:
            continue
        packet.add(path, first, last, role='test_context_gap', expected_hash=digest,
                   metadata={'navigation_only': True, 'identity_unverified': True, 'executed': False})
        envelope = {'data': {'path': path, 'snippets': packet.snippets[-1:]}, 'error': None}
        added.update(answer_context(envelope, engine.workspace)['data']['sources'])
        result['prefetched'] += 1
        result['gap_windows'] += 1
    # Reject mixed file versions, including a primary file changed while a
    # different test file was read. Do not silently retry with new bytes.
    for path, digest in {(s['file_path'], s['file_hash']) for s in (*sources.values(), *added.values())}:
        if engine.workspace.hash_file(path, allow_missing=True) != digest:
            raise StaleIndexError('source changed during test prefetch', {'path': path})
    sources.update(added)
    search['next_tests'] = remaining
    result.update(new_source_chars=allowance - packet.remaining,
                  pending_locations=len(remaining), budget_exceeded=time.monotonic() >= deadline)
    return result

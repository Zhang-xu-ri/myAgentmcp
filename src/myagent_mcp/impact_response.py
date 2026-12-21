"""Project deep-query diagnostics without discarding candidate evidence."""
from copy import deepcopy
import json
import re

from .envelope import fail
from .guards import StaleIndexError


_DETAIL_FIELDS = (
    'changed_symbols', 'traversed_relationships', 'excluded_relationships',
    'candidates', 'excluded_test_evidence', 'navigation_ambiguities',
    'ambiguous_endpoints', 'unresolved_endpoints', 'model_summary',
)


def compact_impact_response(engine, envelope):
    if envelope.get('error') or not isinstance(envelope.get('data'), dict):
        return envelope
    data = envelope['data']
    # Job polling wraps the ordinary envelope. Pending/error states must not
    # acquire candidate lists or look like completed empty results.
    if data.get('status') == 'completed' and isinstance(data.get('result'), dict):
        result = deepcopy(envelope)
        result['data']['result'] = compact_impact_response(engine, data['result'])
        return result
    if data.get('query_mode') != 'deep' or data.get('impact_details'):
        return envelope
    if len(json.dumps(envelope, ensure_ascii=False, separators=(',', ':')).encode('utf-8')) <= 16000:
        return envelope
    deferred = [key for key in _DETAIL_FIELDS if key in data]
    if not deferred:
        return envelope
    fingerprint = next((row['index_fingerprint'] for row in envelope.get('provenance', [])
                        if row.get('index_fingerprint')), None)
    if not fingerprint:
        return envelope
    reference = engine.issue_continuation_token(
        {'envelope': envelope, 'index_fingerprint': fingerprint}, prefix='impact1.')
    result = deepcopy(envelope)
    result['data'] = {key: value for key, value in result['data'].items() if key not in deferred}
    compact = result['data']
    for key in deferred:
        if isinstance(data[key], list):
            # This is the number of rows deferred from this bounded response,
            # not the number of real relations or unresolved sites in the repo.
            compact.setdefault('deferred_diagnostic_rows', {})[key] = len(data[key])
    compact['impact_details'] = {
        'uri': f'myagent://impact/details/{reference}',
        'fields': deferred,
        'expires_in_seconds': engine.continuation_ttl_seconds,
        'instruction': 'Read for the original page and diagnostic samples. Reading rechecks workspace '
                       'freshness, does not repeat traversal, and does not discover additional candidates.',
    }
    compact['model_summary'] = (
        'Bounded candidate page, never exhaustive. All tests and their available witnesses on this page '
        'are retained. direct/path/regression describe selection routes, not guaranteed relevance. '
        'Read the cited test assertions before editing; no tests were executed. '
        'Follow continuation_token for remaining pages; impact_details contains this page\'s diagnostics.'
    )
    return result


def read_impact_details(engine, reference):
    if not isinstance(reference, str) or not re.fullmatch(r'impact1\.[a-f0-9]{32}', reference):
        return fail('INVALID_ARGUMENT', 'Invalid impact details reference')
    state = engine.get_continuation_token(reference)
    if state is None:
        return fail('CONTINUATION_EXPIRED', 'Impact details expired or belong to another server')
    try:
        with engine.code_lock:
            freshness = engine.guard.check()
    except StaleIndexError as exc:
        return fail('STALE_INDEX', str(exc), details=exc.details)
    if freshness['index_fingerprint'] != state['index_fingerprint']:
        return fail('STALE_CONTINUATION', 'Impact details belong to a different index snapshot')
    return state['envelope']

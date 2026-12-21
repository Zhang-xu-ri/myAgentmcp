"""Require a cited block for each delivered ask answer item, without a model loop."""
import json

from .answer_citations import MAX_ANSWER_BYTES, _MARKER
from .answer_rendering import render_answer_citations


ANSWER_BLOCK_INSTRUCTION = (
    'Final answer format: output only a JSON object {"claims":["one answer point with '
    '[source_id:start-end]", "another supported point with its own source marker"]}. '
    'Use 1 to 24 nonempty strings, each containing its own returned source-ID citation. '
    'Use one item per requested point, combining its outcome, conditions, evidence and limits. '
    'For brief questions aim for 1-4 items, not a list of every example. Do not repeat conclusions. '
    'No extra JSON keys, code fences or prose outside the object. The host renders the cited items '
    'as readable paragraphs. A valid citation verifies its location, not the truth or completeness of a claim.'
)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON keys are not accepted')
        result[key] = value
    return result


def render_answer_blocks(answer, sources, workspace):
    if len(answer.encode('utf-8')) > MAX_ANSWER_BYTES:
        raise ValueError('Answer exceeds the 256 KB citation-check limit')
    try:
        data = json.loads(answer, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError) as exc:
        raise ValueError('Final answer must be a JSON object with cited claims') from exc
    return _render_claims(data, sources, workspace)


def render_batch(answer, groups, workspace):
    if len(answer.encode('utf-8')) > MAX_ANSWER_BYTES:
        raise ValueError('Combined answer exceeds the 256 KB citation-check limit')
    try:
        data = json.loads(answer, object_pairs_hook=_unique_object)
    except RecursionError as exc:
        raise ValueError('Answer nesting too deep') from exc
    if not isinstance(data, dict) or data.keys() != groups.keys():
        raise ValueError('Expected one answer for each of ' + ', '.join(groups))
    paragraphs = {}
    for key, sources in groups.items():
        rendered, report = _render_claims(data[key], sources, workspace)
        if report['status'] == 'rejected':
            return '', {**report, 'question':key}
        paragraphs[key] = rendered
    return paragraphs, {'status':'locations_checked'}


def _render_claims(data, sources, workspace):
    if not isinstance(data, dict) or set(data) != {'claims'}:
        raise ValueError('Final answer must contain only claims')
    claims = data['claims']
    if not isinstance(claims, list) or not 1 <= len(claims) <= 24:
        raise ValueError('Final answer requires 1 to 24 cited claims')
    for number, claim in enumerate(claims, 1):
        if not isinstance(claim, str) or not claim.strip() or not _MARKER.search(claim):
            raise ValueError(f'Answer claim {number} needs its own returned source-ID citation')
    for source_id, row in sources.items():
        if call := row.get('paired_call'):
            if not any(call['name'] in claim and any(
                    key == source_id and int(first) <= call['line'] <= int(last or first)
                    for key, first, last in _MARKER.findall(claim)) for claim in claims):
                raise ValueError('Missing paired test name or call citation for ' + call['name'])
    # Keep the client's text exactly. Never attach a guessed source, remove an
    # uncited item, repair a citation, or ask the model for another attempt.
    text = claims[0] if len(claims) == 1 else '\n\n'.join(f'{n}. {claim}' for n, claim in enumerate(claims, 1))
    rendered, report = render_answer_citations(text, sources, workspace, require_supplied_ranges=True)
    report.update(answer_blocks=len(claims), cited_answer_blocks=len(claims),
                  atomic_claim_support_verified=False)
    return rendered, report

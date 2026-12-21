"""Bounded, source-backed choices for an unresolved declaration lookup."""
from collections import Counter

from myagent.symbol_identity import canonical_symbol_candidates


def add_target_candidates(packet, path, symbol, target, declarations, *, limited=False):
    if target or not symbol:
        return None
    rows = canonical_symbol_candidates(declarations)
    exact = [row for row in rows if row['qualified_name'] == symbol]
    matches = exact or [row for row in rows if row['qualified_name'].endswith('.' + symbol)]
    if not matches:
        return None
    counts = Counter(row['qualified_name'] for row in rows)
    digest, _ = packet.read(path)
    remaining = min(1600, packet.remaining // 2)
    choices = []
    for row in sorted(matches, key=lambda row: row['start_line'])[:6]:
        name, start = row['qualified_name'], row['start_line']
        # Repeated qualified names require a line-based choice, otherwise the
        # follow-up would repeat the same ambiguous request.
        followup = {'path':path, 'line':start, 'mode':'source', 'max_related':0,
                    'expected_source_sha256':digest}
        if counts[name] == 1 and not limited:
            followup['symbol'] = name
        before = packet.remaining
        snippet = packet.add(path, start, min(row['end_line'], start + 1),
            role='target_candidate', expected_hash=digest, max_chars=min(320, remaining),
            metadata={'symbol':name, 'navigation_only':True, 'identity_unverified':True,
                      'next':followup})
        remaining -= before - packet.remaining
        if snippet:
            choices.append({'file_path':path, 'line':start, 'symbol':name, 'kind':row['kind'],
                            'snippet_id':snippet, 'next':followup})
        if remaining < 1:
            break
    return {'candidates':choices, 'matching_declarations':len(matches),
            'omitted':len(matches) - len(choices), 'declaration_sample_limited':limited,
            'scope':'Matching locations from this file\'s declaration sample, not exhaustive language coverage. Read the relevant choice through next; '
                    'signature excerpts do not establish full bodies or call identity. No target has been selected.'}

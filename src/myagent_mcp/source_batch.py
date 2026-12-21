"""Read explicit same-file declarations under one current-source budget."""
import time

from .code_context import (SourcePacket, _add_target, _analyze_packet_file,
    _finish_source_packet, _read_context_target, _resolve_source_target, _target_coverage)
from .target_candidates import add_target_candidates


def build_source_batch(engine, path, symbols, *, line, max_chars, deadline, expected_source_sha256=None):
    packet = SourcePacket(engine.workspace, max_chars=max_chars)
    packet.declarations_only = True
    digest, lines = _read_context_target(packet, path, expected_source_sha256)
    if not lines or line > len(lines):
        raise ValueError('line must point to an existing source line')
    declarations, _, analysis = _analyze_packet_file(engine, packet, path, deadline)
    selected = []
    for symbol in symbols:
        target, candidates, status, lookup = _resolve_source_target(
            engine, packet, path, digest, line, symbol, declarations, dict(analysis), deadline)
        selected.append((symbol, target, candidates, status, lookup))
    # Explicit requests take precedence over optional signatures for unresolved
    # names. No automatic helpers, callers, test searching or module setup.
    for index, (_, target, _, _, _) in enumerate(selected):
        if target:
            _add_target(packet, path, line if index == 0 else int(target['start_line']), digest, target,
                        indexed=False, include_related=False, declarations=declarations)
    targets = []
    candidate_sets = [add_target_candidates(packet, path, lookup, target, candidates)
                      for _, target, candidates, _, lookup in selected]
    for (symbol, target, _, status, _), choices in zip(selected, candidate_sets):
        coverage = (_target_coverage(packet, path, target, max_chars, primary_symbol=target['qualified_name'])
                    if target else {'extent_verified': False, 'complete': None, 'next': None,
                        'interpretation': 'No unique declaration selected for this name. Inspect its candidates; '
                                          'an unresolved bounded lookup is not proof of absence.'})
        if target and coverage['complete'] is False and not coverage['next']:
            # No room at all is still an unread declaration, with a usable
            # single-target continuation rather than a silent missing body.
            coverage['next'] = {'tool': 'code_context', 'path': path, 'symbol': target['qualified_name'],
                'line': coverage['missing_ranges'][0]['line'], 'mode': 'source', 'max_related': 0,
                'max_chars': max_chars, 'expected_source_sha256': digest}
        if isinstance(coverage.get('next'), dict):
            coverage['next']['mode'] = 'source'
        spans = [(target['start_line'], target['end_line'])] if target else []
        if choices:
            spans.extend((row['line'], row['line'] + 1) for row in choices['candidates'])
        targets.append({'requested_symbol': symbol, 'target_symbol': target['qualified_name'] if target else None,
            'target_resolution': 'unique_in_current_file' if target else 'not_resolved',
            'target_coverage': coverage, 'source_analysis': status,
            'snippet_ids': [s['claim_id'] for s in packet.snippets
                if any(s['line'] <= end and s['end_line'] >= start for start, end in spans)],
            **({'target_candidates': choices} if choices else {})})
    _finish_source_packet(packet, path, digest, include_setup=False)
    first = targets[0]
    return {'path': path, 'requested_line': line, 'requested_symbol': symbols[0],
        'requested_symbols': list(symbols), 'context_mode': 'source', 'graph_available': False,
        'target_symbol': first['target_symbol'], 'target_resolution': first['target_resolution'],
        'target_coverage': first['target_coverage'], 'targets': targets,
        'batch_scope': 'Explicit declarations in this file, in request order, share one text/time budget. '
            'Automatic helper, caller, import and test expansion is disabled. Check every target coverage '
            'and follow its single-target next for unread text; an unresolved name is not proof of absence.',
        'snippets': packet.snippets, 'omitted': packet.omitted[:12],
        'source_chars_returned': max_chars - packet.remaining, 'max_chars': max_chars,
        'witness_files_checked': len(packet.files), 'exhaustive': False,
        'freshness_scope': 'current_source_witnesses', 'workspace_changes_unverified': True,
        'budget_exceeded': time.monotonic() >= deadline,
        'interpretation': 'Current source text and declaration extents only; no compiler/runtime '
            'binding, execution, related-code coverage or complete repository behavior is established.'}

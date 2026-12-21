"""Source witnesses for writes in lexical branches selecting existing objects."""
from __future__ import annotations

from pathlib import PurePosixPath
import re
import time

from myagent.errors import PolicyError
from myagent.path_classification import is_test_path

from .guards import StaleIndexError


def _candidate_flow(source, path, symbol, runtime, digest, *, ordered):
    if PurePosixPath(path).suffix not in {'.js', '.jsx', '.mjs', '.cjs', '.ts', '.tsx', '.mts', '.cts'} or len(source) > 256_000:
        return None
    from .patch_scope import _outside
    from .javascript_flow import javascript_flow
    deadline = time.monotonic() + 0.2
    try:
        _, bounds = _outside(source, path, [symbol], runtime)
        return javascript_flow(source.decode('utf8'), path, digest, {'kind':'function', 'name':symbol.rsplit('.', 1)[-1]},
            runtime=runtime, focus=0, deadline=deadline, max_chars=0, body_span=bounds[symbol], ordered_checks=ordered)
    except (ValueError, UnicodeError, RecursionError):
        return None


def candidate_order_checks(source, path, symbol, runtime, digest):
    """Inspect only the proposed bytes, without executing or changing expectations."""
    flow = _candidate_flow(source, path, symbol, runtime, digest, ordered=True) or {}
    rows = flow.get('write_before_tests')
    exits = flow.get('continue_before_calls')
    if not rows and not exits:
        return None
    return {'file_hash': digest, 'source_kind': 'proposed_candidate', 'pairs': rows or [],
        **({'continue_before_calls': exits} if exits else {}), 'exhaustive': False,
        'scope': 'Same member spelling and callable owner, in lexical source order. Not a proven execution path; '
                 'aliases, calls, setters and intervening writes are unresolved.',
        'instruction': 'Check whether an earlier write changes a later decision, or a continue skips a required helper call. Exercise the original state with '
                       'the earlier write enabled and inspect the later branch effects against the task; a passing '
                       'saved batch alone does not establish that this combination was tested.'}


def mismatch_write_sites(source, path, symbol, runtime, digest, differences):
    """Find writes of an expected enum spelling guarded by the observed spelling."""
    pairs = []
    for diff in differences:
        if diff['matches_declared_change']:
            continue
        fields = diff.get('field_changes', {}).get('violations', [])
        if not fields:
            fields = [{'json_pointer':'', 'before':diff.get('required_current', diff.get('baseline')),
                       'after':diff.get('current')}]
        for field in fields:
            expected, observed = field.get('before'), field.get('after')
            if (expected != observed and all(isinstance(v, str) and re.fullmatch(r'[\w-]{1,64}', v)
                                              for v in (expected, observed))):
                pairs.append((diff['id'], field['json_pointer'], expected, observed))
    if not pairs:
        return None
    flow = _candidate_flow(source, path, symbol, runtime, digest, ordered=False) or {}
    sites = []
    for fact in flow.get('facts', []):
        if fact['kind'] != 'write' or fact['operator'] != '=' or fact['target']['truncated']:
            continue
        for obs_id, pointer, expected, observed in pairs:
            if fact['value']['source'] not in (repr(expected), f'"{expected}"'):
                continue
            guards = [frame for frame in fact['within'] if frame.get('condition')
                      and not frame['condition']['truncated']]
            matching = [f for f in guards if any(q + observed + q in f['condition']['source'] for q in ('"', "'"))]
            if matching:
                focus = matching[-1]
                expression = focus['condition']['source']
                line = source.split(b'\n')[focus['line'] - 1].rstrip(b'\r').decode('utf8')
                local = {}
                if (focus['kind'] == 'if_statement' and expression.startswith('(') and expression.endswith(')')
                        and len(line) <= 480 and line.count(expression) == 1 and '\n' not in expression):
                    prefix, suffix = line.split(expression)
                    local = {'local_completion': {
                        'start_line':focus['line'], 'end_line':focus['line'], 'source_sha256':digest,
                        'original_line':line, 'expression':expression[1:-1],
                        'prefix':prefix + '(', 'suffix':')' + suffix,
                        'instruction':'If this guard explains the failing case and its passing control, complete just '
                                      'the condition between prefix and suffix. Derive which inputs distinguish the '
                                      'required output from the passing control. For a matching workspace file submit '
                                      'start_line, end_line, source_sha256 and prefix + new expression + suffix as after. '
                                      'For a retained draft, use its draft_sha256 and a unique before/after replacement.'}}
                sites.append({'id':obs_id, 'json_pointer':pointer, 'expected':expected, 'observed':observed,
                    'file_path':path, 'line':fact['line'], 'write':fact['target']['source'] + ' = ' + fact['value']['source'],
                    'guards':[{'line':f['line'], 'arm':f['arm'], 'source':f['condition']['source']} for f in guards],
                    **local})
                break
        if len(sites) == 3:
            break
    if sites:
        return {'file_hash':digest, 'source_kind':'proposed_candidate', 'sites':sites, 'exhaustive':False,
                'scope':'Lexical matches in the checked function. Execution of each site is unverified. '
                        'Compare the failing input and passing control at these guards before changing other branches.'}


def changed_write_conditions(before, current, path, symbol, spans, runtime, deadline):
    """Pair unchanged member writes and calls by owner name and full spelling."""
    from .javascript_flow import javascript_flow
    groups = []
    result = {'status': 'unverified', 'changes': [], 'call_changes': [], 'exhaustive': False}
    for source, span in zip((before, current), spans):
        target = {'name': symbol.rsplit('.', 1)[-1], 'kind': 'function'}
        flow = javascript_flow(source.decode('utf8'), path, None, target, runtime=runtime,
                               focus=0, deadline=deadline, max_chars=0, body_span=span)
        if flow['status'] != 'analyzed':
            return {**result, 'reason': flow['status']}
        statements = {}
        for fact in flow['facts']:
            if fact['kind'] == 'call':
                key = (fact['owner']['name'], 'call', fact['call']['source'])
            else:
                key = (fact['owner']['name'], 'write', fact['target']['source'], fact['operator'], fact['value']['source'])
            statements.setdefault(key, []).append(fact)
        groups.append(statements)
    old, new = groups
    for key, left in old.items():
        right = new.get(key, [])
        if key[0] == '<anonymous>' or len(left) != 1 or len(right) != 1:
            continue
        pair = [left[0], right[0]]
        fields = ('call',) if key[1] == 'call' else ('target', 'value')
        if any(row['within_truncated'] or any(row[field]['truncated'] for field in fields)
               or any(frame.get('condition', {}).get('truncated') for frame in row['within']) for row in pair):
            continue
        sides = []
        for fact in pair:
            conditions = [(f['kind'], f['arm'], f.get('operator'), f.get('condition', {}).get('source'))
                          for f in fact['within']]
            sides.append({'line': fact['line'], 'conditions': conditions,
                          'condition_lines': [f['line'] for f in fact['within']]})
        if sides[0]['conditions'] != sides[1]['conditions']:
            group = result['call_changes'] if key[1] == 'call' else result['changes']
            if len(group) < 4:
                statement = {'call': key[2]} if key[1] == 'call' else {'target': key[2], 'operator': key[3], 'value': key[4]}
                group.append({'file_path': path, 'line': sides[1]['line'], 'owner': key[0], **statement,
                              'head': sides[0], 'current': sides[1]})
    return {**result, 'status': 'sampled', 'interpretation': 'Same source spelling under different lexical conditions. '
            'Exercise an input distinguishing HEAD and current. Check the return or state and the side effects of each '
            'listed call against the task, including when a filter is active and another is disabled.'}


def _existing_object(frame):
    if frame.get('kind') != 'if_statement':
        return None
    condition = frame.get('condition') or {}
    if condition.get('truncated') or not isinstance(condition.get('source'), str):
        return None
    expression = condition['source'].strip().strip('()').strip()
    match = re.fullmatch(r'(!?)\s*([A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*)', expression)
    if not match:
        return None
    negated, path = match.groups()
    if (bool(negated) and frame.get('arm') == 'alternative'
            or not negated and frame.get('arm') == 'body'):
        return path
    return None


def existing_state_writes(flow):
    """Selection from checked parser facts; never classify writes as unwanted."""
    rows = []
    for fact in flow.get('facts', []):
        if fact.get('kind') != 'write' or fact.get('within_truncated'):
            continue
        target = fact.get('target', {})
        if target.get('truncated'):
            continue
        spelling = target.get('source', '')
        if not re.fullmatch(r'[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)+', spelling):
            continue
        for frame in reversed(fact.get('within', [])):
            existing = _existing_object(frame)
            if existing and spelling.startswith(existing + '.'):
                rows.append({'file_path': fact['file_path'], 'line': fact['line'],
                    'column': fact['column'], 'owner': fact['owner'],
                    'source_fact_id': fact['claim_id'],
                    'target': spelling, 'operator': fact['operator'], 'value': fact['value'],
                    'existing_object': existing, 'branch': frame,
                    'other_conditions': [item for item in fact['within'] if item != frame and item.get('condition')],
                    'scope': 'lexical_branch_only', 'preservation_required': None})
                break
    return rows


def state_write_summary(flow, *, max_chars=1800):
    candidates = existing_state_writes(flow)
    if not candidates:
        return None
    lines = ['Check these current writes against any preservation requirement in the task:']
    guidance = ('Lexical facts only, not a bug verdict or proof of execution. If the task requires preservation, '
        'use verify_behavior checks.relation=preserves on the whole existing object around action_source '
        'when all existing fields must remain; equal checks a single field. New keys/array appends are allowed by preserves; '
        'otherwise check the task-authorized replacement. Do not infer the expected value from this assignment.')
    shown = 0
    for row in candidates[:3]:
        value = row['value'].get('source')
        value = '' if value is None else value + (' [truncated]' if row['value'].get('truncated') else '')
        branch = row['branch']
        block = [f"[{row['source_fact_id']}] {row['target']} {row['operator']} {value} "
            f"({row['file_path']}:{row['line']}), inside {branch['arm']} of "
            f"{branch['condition']['source']} ({row['file_path']}:{branch['line']})."]
        if row['other_conditions']:
            block.append('Other enclosing conditions: ' + '; '.join(
                f"{item['arm']} of {item['condition']['source']}"
                + (' [truncated]' if item['condition'].get('truncated') else '')
                + f" ({row['file_path']}:{item['line']})" for item in row['other_conditions']))
        if len('\n'.join([*lines, *block, guidance])) + 70 > max_chars:
            continue
        lines.extend(block)
        shown += 1
    if not shown:
        return None
    if shown < len(candidates):
        lines.append(f'{len(candidates)-shown} further matched writes omitted from this summary.')
    lines.append(guidance)
    return '\n'.join(lines)


def review_state_effects(engine, locations, *, budget_seconds=0.6):
    from .code_context import SourcePacket, _analyze_packet_file, _select_target, _verified_span
    from .source_flow import source_flow
    started = time.monotonic()
    deadline = started + budget_seconds
    packet = SourcePacket(engine.workspace, max_chars=2400)
    analyzed, visited, candidates, scans = {}, set(), [], []
    truncated = False
    for location in locations[:64]:
        path, line = location['file_path'], location['line']
        if is_test_path(path) or PurePosixPath(path).suffix.lower() not in {'.js', '.jsx', '.ts', '.tsx', '.mjs', '.cjs', '.mts', '.cts'}:
            continue
        if time.monotonic() >= deadline or len(visited) >= 4 or len(candidates) >= 6:
            truncated = True
            break
        try:
            if path not in analyzed:
                if len(analyzed) >= 3:
                    truncated = True
                    break
                analyzed[path] = _analyze_packet_file(engine, packet, path, deadline)[0]
            declarations = analyzed[path]
            target = _select_target(declarations, line, None)
            if not target or not _verified_span(target):
                key = (path, '<unresolved>')
                if key not in visited:
                    visited.add(key)
                    scans.append({'file_path': path, 'symbol': None, 'status': 'target_unresolved', 'facts_omitted': None})
                truncated = True
                continue
            enclosing = [row for row in declarations if _verified_span(row)
                and row['kind'] in {'function', 'method', 'test'}
                and row['start_line'] <= target['start_line'] <= target['end_line'] <= row['end_line']
                and target['qualified_name'].startswith(row['qualified_name'] + '.')]
            target = max(enclosing, key=lambda row: row['end_line'] - row['start_line']) if enclosing else target
            key = (path, target['qualified_name'])
            if key in visited:
                continue
            visited.add(key)
            digest = packet.files[path][0]
            flow = source_flow(packet.texts[path], path, digest, target, focus=line, deadline=deadline,
                               max_chars=4000, tree_sitter=engine.index.tree_sitter)
            scans.append({'file_path': path, 'symbol': target['qualified_name'],
                          'status': flow['status'], 'facts_omitted': flow.get('facts_omitted')})
            truncated |= flow['status'] != 'analyzed'
            for row in existing_state_writes(flow):
                if len(candidates) >= 6:
                    truncated = True
                    break
                witness = packet.add(path, row['line'], row['line'], role='existing_state_write', max_chars=500)
                branch = packet.add(path, row['branch']['line'], row['branch']['line'], role='existing_state_branch', max_chars=500)
                if not witness or not branch:
                    truncated = True
                    continue
                row.pop('source_fact_id', None)
                candidates.append({**row, 'claim_id': f'M{len(candidates)+1}',
                    'provenance': 'current-javascript-write-syntax', 'file_hash': digest,
                    'snippet_id': witness, 'branch_snippet_id': branch})
        except (OSError, ValueError, PolicyError):
            truncated = True
    for path, (digest, _) in packet.files.items():
        if engine.workspace.hash_file(path, allow_missing=True) != digest:
            raise StaleIndexError('source changed during state-write review', {'path': path})
    # Other review sections own independent SourcePackets with S1, S2, ... .
    # Namespace these witnesses so the enclosing envelope has no ID collision.
    identifiers = {row['claim_id']: f'W{i}' for i, row in enumerate(packet.snippets, 1)}
    for row in packet.snippets:
        row['claim_id'] = identifiers[row['claim_id']]
    for row in candidates:
        row['snippet_id'] = identifiers[row['snippet_id']]
        row['branch_snippet_id'] = identifiers[row['branch_snippet_id']]
    return {'status': 'bounded' if scans or truncated else 'not_applicable',
            'candidates': candidates, 'snippets': packet.snippets, 'scans': scans,
            'truncated': truncated, 'exhaustive': False,
            'latency_ms': round((time.monotonic()-started)*1000, 3),
            'interpretation': 'Current JS/TS writes inside lexical branches selecting a truthy receiver expression, '
                'in functions touched by the diff. These writes may predate the patch. This is not proof '
                'of execution, an existing field value, or a bug: calls/aliases/earlier mutations may '
                'change state. Check the task before choosing preservation versus authorized replacement.'}

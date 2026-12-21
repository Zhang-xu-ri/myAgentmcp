"""Bounded JS/TS lexical conditions and writes from the installed native parser."""
from __future__ import annotations

import json
import hashlib
from io import StringIO
from pathlib import PurePosixPath
import time


CALLABLES = {'function_declaration', 'generator_function_declaration', 'function_expression',
             'generator_function', 'arrow_function', 'method_definition'}
_COLLECTION_METHODS = {'push', 'pop', 'shift', 'unshift', 'splice', 'sort', 'reverse', 'fill',
                       'copyWithin', 'add', 'set', 'delete', 'clear'}


def _completion_site(body, encoded, path, digest):
    """An isolated explicit stub only; empty bodies can be intentional no-ops."""
    if body.type != 'statement_block' or hashlib.sha256(encoded).hexdigest() != digest:
        return None
    statements = [node for node in body.named_children if node.type != 'comment']
    if len(statements) != 1 or statements[0].type != 'throw_statement':
        return None
    stub = statements[0]
    if stub.start_point.row != stub.end_point.row:
        return None
    value = next(iter(stub.named_children), None)
    if value is None or value.type != 'new_expression':
        return None
    constructor = value.child_by_field_name('constructor')
    args = value.child_by_field_name('arguments')
    if (constructor is None or encoded[constructor.start_byte:constructor.end_byte] != b'Error'
            or args is None or len(args.named_children) != 1):
        return None
    message = args.named_children[0]
    raw = encoded[message.start_byte:message.end_byte]
    if message.type != 'string':
        return None
    placeholder = raw[1:-1].decode('utf-8', errors='replace').strip().lower().rstrip('.')
    # Keep this lexical and explicit: only an isolated throw with a clearly
    # placeholder-like message qualifies. Ordinary runtime errors such as
    # "unavailable" remain behavior and are never exposed as edit sites.
    if not (
        placeholder in {'not implemented', 'todo', 'unimplemented'}
        or placeholder.startswith('complete ')
        or placeholder.startswith('implement ')
    ):
        return None
    # Keep comments, braces, signatures, indentation and newline style intact.
    lines = StringIO(encoded.decode('utf-8'), newline='').readlines()
    line = lines[stub.start_point.row].rstrip('\r\n').encode('utf-8')
    prefix = line[:stub.start_point.column]
    inline = bool(prefix.strip(b' \t'))
    trailing = line[stub.end_point.column:].strip(b' \t')
    # Minified/single-line declarations place the enclosing `}` (and
    # occasionally a trailing `;`/`,`) after the statement on the same line.
    # Permit delimiters only; another token would mean the body is not an
    # isolated placeholder.
    if not prefix or (not inline and prefix.strip(b' \t')) or (
        trailing and (b'}' not in trailing or any(byte not in b'};,' for byte in trailing))
    ):
        return None
    site = {'path': path, 'indent': '' if inline else prefix.decode('ascii'),
            'placeholder_message': placeholder,
            'edit_base': {'start_line': stub.start_point.row + 1, 'end_line': stub.end_point.row + 1,
                          'source_sha256': digest},
            'usage': 'Add after with replacement statements at indent, without outer block braces. '
                     'Keep existing comments, signatures and neighboring code. Use verify_behavior with the '
                     'project runtime and loader to execute the proposed edit; pytest selectors do not apply.'}
    if inline:
        site['inline'] = True
        site['edit_base']['before'] = encoded[stub.start_byte:stub.end_byte].decode('utf-8')
        site['usage'] = (
            'This placeholder shares a physical line with its declaration. Use an exact before/after edit '
            'against edit_base.before; do not submit a line replacement that removes the signature.'
        )
    return site


def javascript_flow(source, path, digest, target, *, runtime, focus, deadline, max_chars, body_span=None, ordered_checks=False):
    result = {'status': 'unavailable', 'facts': [], 'exhaustive': False,
        'interpretation': 'Lexical syntax only, not execution or a complete write set. Member/subscript writes '
        'are shown; mutations through calls, setters and aliases are not resolved. Nested callable bodies '
        'have separate owners and reset enclosing conditions: their creation conditions do not prove when '
        'they run. Class bodies are excluded. Branch arms and switch cases are lexical; early exits, '
        'short-circuiting, exceptions and case fallthrough still require reasoning or execution.'}
    if not target or target.get('kind') not in {'function', 'method', 'test'}:
        return {**result, 'status': 'no_function_target'}
    encoded = source.encode('utf-8')
    if len(encoded) > 256_000 or source.count('\n') > 6000:
        return {**result, 'status': 'parse_size_budget'}
    if time.monotonic() >= deadline:
        return {**result, 'status': 'time_budget'}
    suffix = PurePosixPath(path).suffix.lower()
    language = 'typescript' if suffix in {'.ts', '.tsx', '.mts', '.cts'} else 'javascript'
    if runtime is None or not runtime.can_parse(language):
        return {**result, 'status': 'parser_unavailable'}
    try:
        parser = runtime._package.get_parser('tsx' if suffix == '.tsx' else language)
        tree = parser.parse(encoded)
    except Exception:
        return {**result, 'status': 'parser_error'}
    if tree.root_node.has_error:
        return {**result, 'status': 'syntax_error'}

    def text(node):
        return encoded[node.start_byte:node.end_byte].decode('utf-8') if node is not None else None

    def expression(node):
        value = text(node)
        limit = 320 if ordered_checks else 160
        return {'source': value[:limit] if value is not None else None,
                'truncated': bool(value and len(value) > limit)}

    def location(node):
        return {'line': int(node.start_point.row) + 1, 'end_line': int(node.end_point.row) + 1}

    def named(node):
        name = node.child_by_field_name('name')
        if name is None and node.parent is not None and node.parent.type == 'variable_declarator':
            name = node.parent.child_by_field_name('name')
        return text(name)

    pending, matches, visited = [tree.root_node], [], 0
    while pending:
        visited += 1
        if visited > 10000 or time.monotonic() >= deadline:
            return {**result, 'status': 'time_or_node_budget'}
        node = pending.pop()
        declaration, function = node, node
        if node.type == 'variable_declarator':
            function = node.child_by_field_name('value')
        if (function is not None and function.type in CALLABLES
                and named(declaration) == target['name']
                and ((body_span is None and location(declaration) == {'line': target['start_line'], 'end_line': target['end_line']})
                     or (body_span is not None and (block := function.child_by_field_name('body')) is not None
                         and (block.start_byte, block.end_byte) == body_span))):
            # A bound arrow/function expression is represented by its variable
            # declaration in the engine; do not count the child a second time.
            if not (node.type in CALLABLES and node.parent is not None
                    and node.parent.type == 'variable_declarator'):
                matches.append(function)
        pending.extend(node.named_children)
    if len(matches) != 1:
        return {**result, 'status': 'target_unresolved'}
    function = matches[0]
    body = function.child_by_field_name('body')
    if body is None:
        return {**result, 'status': 'no_function_body'}
    if site := _completion_site(body, encoded, path, digest):
        result['completion_site'] = site
    facts, stopped, nested, excluded_classes = [], False, 0, 0
    write_syntax = False

    def owner(node):
        return {'name': named(node) or '<anonymous>', 'line': int(node.start_point.row) + 1,
                'column': int(node.start_point.column)}

    def add(node, kind, within, current_owner, **values):
        facts.append({'kind': kind, 'file_path': path, 'line': int(node.start_point.row) + 1,
                      **({'end_line':node.end_point.row + 1} if kind in {'throw','write','collection_call'} and node.end_point.row != node.start_point.row else {}),
                      'column': int(node.start_point.column), 'owner': current_owner,
                      'within': list(within[-6:]), 'within_truncated': len(within) > 6, **values})

    def frame(node, arm, condition=None):
        return {'kind': node.type, 'line': int(node.start_point.row) + 1,
                'column': int(node.start_point.column), 'arm': arm,
                **({'condition': expression(condition)} if condition is not None else {})}

    def walk(node, within, current_owner):
        nonlocal visited, stopped, nested, excluded_classes, write_syntax
        if node is None or stopped:
            return
        visited += 1
        if visited > 20000 or time.monotonic() >= deadline:
            stopped = True
            return
        kind = node.type
        # A wrapped or destructured assignment may not yield a simple member target.
        if kind in {'assignment_expression', 'augmented_assignment_expression', 'update_expression',
                    'for_in_statement', 'assignment_pattern'} or (kind == 'unary_expression' and
                    text(node.child_by_field_name('operator')) == 'delete'):
            write_syntax = True
        if kind in {'class', 'class_declaration'}:
            excluded_classes += 1
            return
        if kind in CALLABLES:
            nested += 1
            walk(node.child_by_field_name('body'), (), owner(node))
            return
        if kind in {'if_statement', 'ternary_expression'}:
            condition = node.child_by_field_name('condition')
            reads, nodes = [], [condition] if ordered_checks and condition is not None else []
            count = 0
            while nodes and count < 128 and len(reads) < 8:
                child = nodes.pop()
                count += 1
                if child.type in CALLABLES:
                    continue
                if child.type in {'member_expression', 'subscript_expression'}:
                    spelling = expression(child)
                    if not spelling['truncated'] and spelling['source'] not in reads:
                        reads.append(spelling['source'])
                nodes.extend(reversed(child.named_children))
            add(node, 'branch', within, current_owner, condition=expression(condition),
                **({'member_reads': reads} if ordered_checks else {}))
            walk(condition, within, current_owner)
            for field, arm in [('consequence', 'body'), ('alternative', 'alternative')]:
                walk(node.child_by_field_name(field), (*within, frame(node, arm, condition)), current_owner)
            return
        if kind == 'binary_expression':
            operator = text(node.child_by_field_name('operator'))
            if operator in {'&&', '||', '??'}:
                left = node.child_by_field_name('left')
                walk(left, within, current_owner)
                walk(node.child_by_field_name('right'),
                     (*within, {**frame(node, 'right_operand', left), 'operator': operator}), current_owner)
                return
        if body_span is not None and kind == 'call_expression':
            # Pair complete call spellings only in the two-snapshot review.
            add(node, 'call', within, current_owner, call=expression(node))
        elif kind == 'call_expression':
            callee = node.child_by_field_name('function')
            if callee and callee.type == 'member_expression' and text(callee.child_by_field_name('property')) in _COLLECTION_METHODS:
                receiver = callee.child_by_field_name('object')
                if receiver and receiver.type == 'member_expression' and receiver.child_by_field_name('object').type == 'this':
                    add(node, 'collection_call', within, current_owner, value=expression(node))
        if kind in {'assignment_expression', 'augmented_assignment_expression', 'update_expression'}:
            left = node.child_by_field_name('argument' if kind == 'update_expression' else 'left')
            if left is not None and left.type in {'member_expression', 'subscript_expression'}:
                add(node, 'write', within, current_owner, target=expression(left),
                    operator=text(node.child_by_field_name('operator')) or '=',
                    value=expression(node.child_by_field_name('right')))
        elif kind in {'return_statement', 'throw_statement', 'break_statement', 'continue_statement'}:
            value = next((child for child in node.named_children if child.type != 'comment'), None)
            preceding = None
            if ordered_checks and kind == 'continue_statement' and node.parent.type == 'statement_block':
                siblings = [child for child in node.parent.named_children if child.type != 'comment']
                position = next((i for i, child in enumerate(siblings) if child == node), 0)
                prior = siblings[position - 1] if position else None
                if prior is not None and prior.type == 'if_statement':
                    preceding = {'file_path':path, **location(prior),
                        'condition':expression(prior.child_by_field_name('condition')),
                        'body':expression(prior.child_by_field_name('consequence')),
                        'alternative':expression(prior.child_by_field_name('alternative')),
                        'scope':'This if statement is an earlier sibling, not an enclosing guard of the continue.'}
            constructor = value.child_by_field_name('constructor') if kind == 'throw_statement' and value is not None and value.type == 'new_expression' else None
            add(node, kind.removesuffix('_statement'), within, current_owner, value=expression(value),
                **({'constructor':expression(constructor)} if constructor is not None else {}),
                **({'preceding_sibling_if':preceding} if preceding else {}))
        for child in node.named_children:
            contexts = within
            if kind == 'try_statement':
                arm = ('try_body' if child == node.child_by_field_name('body') else
                       'handler' if child == node.child_by_field_name('handler') else 'finally')
                contexts = (*within, frame(node, arm))
            elif kind in {'for_statement', 'for_in_statement', 'while_statement', 'do_statement'}:
                if child == node.child_by_field_name('body'):
                    contexts = (*within, frame(node, 'body', node.child_by_field_name('condition')))
            elif kind in {'switch_case', 'switch_default'} and child != node.child_by_field_name('value'):
                contexts = (*within, frame(node, 'case_body', node.child_by_field_name('value')))
            walk(child, contexts, current_owner)

    try:
        walk(body, (), owner(function))
    except RecursionError:
        stopped = True
    if body_span is not None:
        # For a two-snapshot comparison, a presentation sample cannot establish uniqueness.
        return {'status': 'bounded' if stopped else 'analyzed',
                'facts': [row for row in facts if row['kind'] in {'write', 'call'}] if not stopped else [],
                **({'write_before_tests': _write_before_tests(facts), 'continue_before_calls': _continue_before_calls(facts)}
                   if ordered_checks and not stopped else {})}
    # Give distinct write spellings a chance before repeated writes consume
    # the sample. This is a presentation priority, never alias resolution.
    seen, priority = set(), {}
    for index, row in enumerate(facts):
        if row['kind'] == 'write':
            spelling = (row['owner']['line'], row['owner']['column'], row['target']['source'])
            priority[index] = 1 if spelling in seen else 0
            seen.add(spelling)
        else:
            priority[index] = 2 if row['kind'] != 'branch' else 3
    chosen, size = [], 0
    for index in sorted(range(len(facts)), key=lambda i: (priority[i], abs(facts[i]['line'] - focus), facts[i]['column'])):
        row = {**facts[index], 'claim_id': f'F{len(chosen) + 1}', 'provenance': f'current-{language}-syntax'}
        cost = len(json.dumps(row, ensure_ascii=False, separators=(',', ':'))) + 1
        if len(chosen) >= 24 or size + cost > max_chars:
            continue
        chosen.append(row)
        size += cost
    chosen.sort(key=lambda row: (row['line'], row['column']))
    projection = {**result, 'status': 'bounded' if stopped or len(chosen) < len(facts) else 'analyzed',
            'no_assignment_syntax': not (stopped or nested or excluded_classes or write_syntax),
            'file_hash': digest, 'function': target['qualified_name'], 'function_owner':owner(function), 'facts': chosen,
            'column_encoding': 'utf8_byte_offsets',
            'facts_observed': len(facts), 'facts_omitted': len(facts) - len(chosen),
            'nested_callable_count': nested, 'excluded_class_count': excluded_classes,
            'scan_stopped': stopped, 'fact_chars': size, 'fact_char_budget': max_chars}
    from .state_effects import state_write_summary
    summary = state_write_summary(projection, max_chars=min(1800, max_chars // 2))
    # Only render facts already included in this bounded response. The summary
    # is a check priority, not a new semantic claim or a bigger fact universe.
    return {'model_summary': summary, **projection} if summary else projection


def _write_before_tests(facts):
    """Bounded lexical pairs; neither branch feasibility nor runtime identity is inferred."""
    rows, writes, exits, seen, used = [], [], [], set(), 0
    for fact in facts:
        if fact['kind'] in {'return', 'throw', 'continue'} and not fact['within_truncated']:
            exits.append(fact)
        if fact['kind'] == 'write' and not fact['target']['truncated'] and not fact['value']['truncated']:
            writes.append(fact)
        if fact['kind'] != 'branch' or fact['condition']['truncated'] or fact['within_truncated']:
            continue
        if any(frame.get('condition', {}).get('truncated') for frame in fact['within']):
            continue
        for write in reversed(writes[-64:]):
            target = write['target']['source']
            marker = (write['owner']['line'], write['owner']['column'], target)
            if (marker in seen or target not in fact.get('member_reads', [])
                    or write['owner'] != fact['owner'] or write['within_truncated']
                    or any(frame.get('condition', {}).get('truncated') for frame in write['within'])
                    or (write['line'], write['column']) >= (fact['line'], fact['column'])):
                continue
            arms = {(f['kind'], f['line'], f['column']): f['arm'] for f in write['within']}
            if any(arms.get((f['kind'], f['line'], f['column']), f['arm']) != f['arm'] for f in fact['within']):
                continue
            if any(exit['owner'] == write['owner']
                   and (write['line'], write['column']) < (exit['line'], exit['column']) < (fact['line'], fact['column'])
                   and all(arms.get((f['kind'], f['line'], f['column'])) == f['arm'] for f in exit['within'])
                   for exit in exits[-64:]):
                continue
            row = {'target': target, 'owner': write['owner'],
                'earlier_write': {key: write[key] for key in ('file_path', 'line', 'column', 'operator', 'value', 'within')},
                'later_test': {key: fact[key] for key in ('file_path', 'line', 'column', 'condition', 'within')}}
            cost = len(json.dumps(row, ensure_ascii=False))
            if used + cost > 2800 or len(rows) == 3:
                continue
            rows.append(row)
            seen.add(marker)
            used += cost
    return rows


def _continue_before_calls(facts):
    """Show later calls in the same lexical loop that an unlabeled continue bypasses."""
    loops = {'for_statement', 'for_in_statement', 'while_statement', 'do_statement'}
    def loop(row):
        return next(((f['kind'], f['line'], f['column']) for f in reversed(row['within']) if f['kind'] in loops), None)
    candidates = []
    for exit in facts:
        if (exit['kind'] != 'continue' or exit['within_truncated'] or exit['value']['source'] is not None
                or loop(exit) is None or any(f.get('condition', {}).get('truncated') for f in exit['within'])):
            continue
        arms = {(f['kind'], f['line'], f['column']): f['arm'] for f in exit['within']}
        calls = []
        for call in facts:
            if (call['kind'] != 'call' or call['owner'] != exit['owner'] or loop(call) != loop(exit)
                    or call['within_truncated'] or call['call']['truncated']
                    or (call['line'], call['column']) <= (exit['line'], exit['column'])
                    or any(f.get('condition', {}).get('truncated') for f in call['within'])
                    or any(arms.get((f['kind'], f['line'], f['column']), f['arm']) != f['arm'] for f in call['within'])
                    or any(f['kind'] == 'try_statement' and f['arm'] == 'finally' for f in call['within'])):
                continue
            calls.append({key: call[key] for key in ('file_path', 'line', 'column', 'call', 'within')})
        if calls:
            # Keep a potential recursive call visible even when earlier predicate
            # helpers consume the presentation slots. This is spelling, not resolution.
            owner_name = exit['owner']['name']
            calls.sort(key=lambda row: (not row['call']['source'].startswith(owner_name + '('),
                                        row['line'], row['column']))
            omitted = max(0, len(calls) - 3)
            calls = calls[:3]
            group = {'owner': exit['owner'], 'earlier_continue': {key: exit[key] for key in ('file_path', 'line', 'column', 'within')},
                     'later_calls': calls, 'later_calls_omitted': omitted}
            if exit.get('preceding_sibling_if'):
                group['preceding_sibling_if'] = exit['preceding_sibling_if']
                sibling = exit['preceding_sibling_if']
                if not sibling['condition']['truncated']:
                    group['model_summary'] = (
                        f"The if at {sibling['file_path']}:{sibling['line']} tests {sibling['condition']['source']}. "
                        f"The continue at {exit['file_path']}:{exit['line']} is OUTSIDE that if. "
                        'The inner condition being false does not by itself prevent this continue; inspect its enclosing '
                        'conditions separately. Consider the case where the outer conditions hold and the inner condition '
                        'is false, then check whether the later helper operations are still required by the task. '
                        'This is source structure, not an observed runtime input.')
            candidates.append(group)
    # An if/else immediately before continue often handles both cases already.
    # Prioritize a one-arm if whose false branch still reaches the continue.
    candidates.sort(key=lambda group: (
        not bool(group.get('preceding_sibling_if')),
        group.get('preceding_sibling_if', {}).get('alternative', {}).get('source') is not None,
        group['earlier_continue']['line'], group['earlier_continue']['column']))
    groups, used = [], 0
    for group in candidates:
        if len(groups) >= 2:
            break
        while len(group['later_calls']) > 1 and used + len(json.dumps(group, ensure_ascii=False)) > 3500:
            group['later_calls'].pop()
            group['later_calls_omitted'] += 1
        cost = len(json.dumps(group, ensure_ascii=False))
        if used + cost <= 3500:
            groups.append(group)
            used += cost
    return groups

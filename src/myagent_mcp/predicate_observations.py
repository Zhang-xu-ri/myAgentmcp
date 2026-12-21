"""Observe bounded scalar fields used in predicates, without inferring expectations."""
from __future__ import annotations

import ast
from collections import defaultdict
from itertools import zip_longest
import json


def _interleave(groups):
    return [row for batch in zip_longest(*groups) for row in batch if row is not None]


def _every_fields(call, path, spelling, check_id):
    """Project a single, static callback comparison onto bounded array slots."""
    method = call.child_by_field_name('function')
    args = call.child_by_field_name('arguments')
    if method.type != 'member_expression' or args is None or len(args.named_children) != 1:
        return []
    prop = method.child_by_field_name('property')
    array = method.child_by_field_name('object')
    callback, = args.named_children
    if prop is None or spelling(prop) != 'every' or callback.type != 'arrow_function':
        return []
    param = callback.child_by_field_name('parameter') or callback.child_by_field_name('parameters')
    if param is not None and param.type == 'formal_parameters' and len(param.named_children) == 1:
        param, = param.named_children
    body = callback.child_by_field_name('body')
    if param is None or param.type != 'identifier' or body.type != 'binary_expression':
        return []
    left, op, right = (body.child_by_field_name(key) for key in ('left', 'operator', 'right'))
    if spelling(op) != '===' or right.type != 'string' or '\\' in spelling(right):
        return []
    receiver, member = path(array), path(left)
    if not receiver or not member or member[0] != spelling(param) or not member[1]:
        return []
    root, prefix = receiver
    if len(prefix) + len(member[1]) + 1 > 7 or len(spelling(call)) > 240:
        return []
    tail = ''.join('[' + json.dumps(key, ensure_ascii=False) + ']' for key in member[1])
    return [dict(check_id=check_id, root=root, keys=[*prefix, i, *member[1]],
                 expression=f'{spelling(array)}[{i}]{tail}', array_offset=len(prefix),
                 compared_string=spelling(right)[1:-1]) for i in range(6)]


def predicate_paths(checks, suffix, runtime, focus=()):
    groups, seen, truncated = [], set(), False
    status = 'parsed'
    for check in checks:
        if check.get('relation'):
            continue
        rows = []
        expression = check['expression']
        if suffix == '.py':
            try:
                tree = ast.parse(expression, mode='eval')
            except (SyntaxError, ValueError):
                continue

            def path(node, depth=0):
                if depth > 7:
                    return None
                if isinstance(node, ast.Name):
                    return node.id, []
                if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
                    key = node.slice.value
                    base = path(node.value, depth + 1)
                    if type(key) in (str, int) and base:
                        return base[0], [*base[1], key]
                return None

            children = ast.iter_child_nodes
            excluded = (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
            spelling = ast.unparse
        else:
            if runtime is None or not runtime.can_parse('javascript'):
                status = 'parser_unavailable'
                break
            raw = ('(' + expression + '\n)').encode('utf-8')
            tree = runtime._package.get_parser('javascript').parse(raw).root_node
            if tree.has_error:
                continue
            spelling = lambda node: raw[node.start_byte:node.end_byte].decode('utf-8')

            def path(node, depth=0):
                if node is None or depth > 7:
                    return None
                if node.type == 'identifier':
                    return spelling(node), []
                if node.type in {'member_expression', 'subscript_expression'}:
                    base = path(node.child_by_field_name('object'), depth + 1)
                    prop = node.child_by_field_name('property') or node.child_by_field_name('index')
                    if not base or prop is None:
                        return None
                    key = spelling(prop)
                    if prop.type == 'property_identifier':
                        pass
                    elif prop.type == 'string' and '\\' not in key:
                        key = key[1:-1]
                    elif prop.type == 'number' and key.isdecimal():
                        key = int(key)
                    else:
                        return None
                    return base[0], [*base[1], key]
                return None

            children = lambda node: node.named_children
            excluded = {'arrow_function', 'function_expression', 'generator_function', 'class', 'method_definition'}
        pending, visited = [tree], 0
        while pending and visited < 3000:
            node = pending.pop(); visited += 1
            skip = isinstance(node, excluded) if suffix == '.py' else node.type in excluded
            if skip:
                continue
            if suffix != '.py' and node.type == 'call_expression':
                for row in _every_fields(node, path, spelling, check['id']):
                    key = (check['id'], row['root'], tuple(row['keys']))
                    if key not in seen and len(rows) < 32:
                        seen.add(key)
                        rows.append(row)
                    truncated = True  # Only the first six slots are eligible.
                # A method used as a callee is not a predicate data field.
                fn = node.child_by_field_name('function')
                args = node.child_by_field_name('arguments')
                if args is not None:
                    pending.extend(reversed(args.named_children))
                if fn.type == 'call_expression':
                    pending.append(fn)
                continue
            selected = path(node)
            if selected and selected[1]:
                root, keys = selected
                key = (check['id'], root, tuple(keys))
                if key not in seen:
                    if len(rows) >= 32 or len(keys) > 7 or len(spelling(node)) > 240:
                        truncated = True
                    else:
                        seen.add(key)
                        rows.append({'check_id': check['id'], 'expression': spelling(node), 'root': root, 'keys': keys})
                # A maximal path identifies the scalar; its parent objects add no evidence.
                continue
            pending.extend(reversed(list(children(node))))
        truncated |= bool(pending)
        groups.append(rows)
    rows = _interleave(groups)
    if focus and len(rows) > 32:
        failed = set(focus)
        priority = [row for row in rows if row['check_id'] in failed]
        controls = [row for row in rows if row['check_id'] not in failed]
        # Keep room for control regressions; spend unused slots on either group.
        slots = max(24, 32 - len(controls))
        rows = priority[:slots] + controls + priority[slots:]
    return {'status': status, 'paths': rows[:32], 'truncated': truncated or len(rows) > 32}


def observation_code(checks, suffix, runtime, prefix, *, enabled, focus=()):
    """Generated snapshots bracket action_source, never re-evaluate predicates."""
    meta = predicate_paths(checks, suffix, runtime, focus) if enabled else {
        'status': 'no_separate_action', 'paths': [], 'truncated': False}
    if suffix == '.py':
        before = '''
import math as PREFIX_math
PREFIX_predicate_meta = META
def PREFIX_read_field(root, keys):
    value = root
    for key in keys:
        if type(value) is dict:
            if key not in value: return {'status': 'missing'}
            value = value[key]
        elif type(value) is list and type(key) is int:
            if not -len(value) <= key < len(value): return {'status': 'missing'}
            value = value[key]
        else: return {'status': 'unsupported_receiver'}
    if (value is None or type(value) is bool or type(value) is int and value.bit_length() <= 256
            or type(value) is float and PREFIX_math.isfinite(value)):
        return {'status': 'value', 'value': value}
    if type(value) is str and len(value) <= 240: return {'status': 'value', 'value': value}
    return {'status': 'not_bounded_scalar'}
def PREFIX_take_fields():
    result = []
    for path in PREFIX_predicate_meta['paths']:
        try: result.append(PREFIX_read_field(eval(path['root'], globals()), path['keys']))
        except Exception: result.append({'status': 'unavailable'})
    return result
PREFIX_predicate_before = PREFIX_take_fields()
'''.replace('META', repr(meta))
        after = 'PREFIX_predicate_after = PREFIX_take_fields()\n'
        output = "{**PREFIX_predicate_meta, 'before': PREFIX_predicate_before, 'after': PREFIX_predicate_after}"
    else:
        before = '''
const PREFIX_predicate_meta = META;
function PREFIX_read_field(root, keys, arrayOffset) {
  let value = root;
  for (const [offset, key] of keys.entries()) {
    if (offset === arrayOffset && (!Array.isArray(value) || Object.getPrototypeOf(value) !== Array.prototype
        || Object.hasOwn(value, 'every') || !Object.hasOwn(value, key))) return {status:'unsampled_slot'};
    if (value === null || typeof value !== 'object') return {status:'unsupported_receiver'};
    if (!Array.isArray(value) && Object.getPrototypeOf(value) !== Object.prototype && Object.getPrototypeOf(value) !== null)
      return {status:'unsupported_receiver'};
    const descriptor = Object.getOwnPropertyDescriptor(value, key);
    if (!descriptor) return {status:'missing'};
    if (!Object.hasOwn(descriptor, 'value')) return {status:'accessor_not_read'};
    value = descriptor.value;
  }
  if (value === undefined) return {status:'undefined'};
  if (value === null || typeof value === 'boolean' || typeof value === 'number' && Number.isFinite(value)
      || typeof value === 'string' && value.length <= 240) return {status:'value', value};
  return {status:'not_bounded_scalar'};
}
function PREFIX_take_fields() {
  return PREFIX_predicate_meta.paths.map(PREFIX_target => {
    try { return PREFIX_read_field(eval(PREFIX_target.root), PREFIX_target.keys, PREFIX_target.array_offset); }
    catch (_) { return {status:'unavailable'}; }
  });
}
const PREFIX_predicate_before = PREFIX_take_fields();
const PREFIX_predicate_calls = [];
let PREFIX_predicate_calls_omitted = 0;
let PREFIX_predicate_call_chars = 0;
if (typeof PREFIX_callObserver !== 'undefined') {
  PREFIX_callObserver = {
    before(site, args) {
      if (PREFIX_predicate_calls.length >= 48 || PREFIX_predicate_call_chars >= 24000) {
        PREFIX_predicate_calls_omitted++; return null;
      }
      const scalar_arguments = {};
      for (let index = 0; index < Math.min(args.length, 8); index++) {
        const value = args[index];
        if (value === undefined) scalar_arguments[index] = 'undefined';
        else if (value === null) scalar_arguments[index] = 'null';
        else if (typeof value === 'boolean') scalar_arguments[index] = String(value);
        else if (typeof value === 'number' && Number.isFinite(value)) scalar_arguments[index] = 'number:' + value;
        else if (typeof value === 'string' && value.length <= 40) scalar_arguments[index] = 'string:' + value;
      }
      let argument_sample;
      try { argument_sample = PREFIX_argument_before(site, args); } catch (_) {}
      return {site, scalar_arguments, argc:args.length, before:PREFIX_take_fields(), argument_sample};
    },
    after(observation, completed) {
      try { PREFIX_argument_after(observation.site, observation.argument_sample, completed); } catch (_) {}
      const after = PREFIX_take_fields();
      const changes = [];
      observation.before.forEach((before, index) => {
        if (JSON.stringify(before) !== JSON.stringify(after[index])) changes.push({index, before, after:after[index]});
      });
      const record = {site:observation.site, scalar_arguments:observation.scalar_arguments,
        argc:observation.argc, completion:completed ? 'returned' : 'threw', changes};
      const cost = JSON.stringify(record).length;
      if (PREFIX_predicate_call_chars + cost > 24000) {
        PREFIX_predicate_calls_omitted++; PREFIX_predicate_call_chars = 24000; return;
      }
      PREFIX_predicate_call_chars += cost;
      PREFIX_predicate_calls.push(record);
    }
  };
}
'''.replace('META', json.dumps(meta))
        after = 'const PREFIX_predicate_after = PREFIX_take_fields();\n'
        output = ('{...PREFIX_predicate_meta, before: PREFIX_predicate_before, after: PREFIX_predicate_after, '
                  'calls: PREFIX_predicate_calls, calls_omitted: PREFIX_predicate_calls_omitted}')
    from .preservation_scope import scope_code
    scope_before, scope_after = scope_code(suffix)
    before += '\n' + scope_before
    after += '\n' + scope_after
    if suffix != '.py':
        from .argument_observations import JAVASCRIPT
        before += '\n' + JAVASCRIPT
        output = output[:-1] + ', argument_calls: PREFIX_argument_calls, argument_calls_omitted: PREFIX_argument_omitted}'
    output = output[:-1] + (", 'preservation_scopes': PREFIX_scope_records}" if suffix == '.py'
                           else ', preservation_scopes: PREFIX_scope_records}')
    return tuple(value.replace('PREFIX', prefix) for value in (before, after, output))


def _call_context(path, trace, sites):
    """One sampled action using this root spelling, with the same property on its receiver/children."""
    keys = path['keys']
    if not keys or not isinstance(keys[-1], str):
        return None
    matches = []
    for call in trace.get('argument_calls', ()):
        site = sites.get(call['site'], {})
        if site.get('probe_section') != 'action':
            continue
        labels = site.get('argument_expressions', ())
        for row in call['rows']:
            arg = row['argument']
            if (arg >= len(labels) or labels[arg]['truncated'] or labels[arg]['expression'] != path['root']
                    or row['property'] != keys[-1]):
                continue
            arrays = row['child_arrays']
            if len(keys) == 1:
                if path['check_id'] not in row['named_after']:
                    continue
            elif len(keys) == 3 and type(keys[1]) is int:
                arrays = [a for a in arrays if not a['property_truncated'] and a['property'] == keys[0]
                          and 0 <= keys[1] < len(a['sampled'])]
                if not arrays:
                    continue
            else:
                continue
            matches.append((site, call, row, arrays))
    if len(matches) != 1:
        return None
    site, call, row, arrays = matches[0]
    return {'basis': 'same root spelling at this retained synchronous invocation',
            'other_call_records_omitted': trace.get('argument_calls_omitted', 0),
            'module': site['module'], 'export': site['export'], 'action_line': site['line'],
            'argument_syntax_prefix': site['argument_expressions'], 'completion': call['completion'],
            'argument_index': row['argument'], 'property': row['property'], 'receiver_after': row['after'],
            'child_arrays_sampled': arrays[:2]}


def failed_field_samples(run, failed_ids):
    """Keep action-boundary readings even when the failed predicate's field stayed unchanged."""
    groups = defaultdict(list)
    trace = run.get('predicate_trace')
    if not isinstance(trace, dict):
        return []
    sites = {s['id']: s for s in (run.get('input_trace') or {}).get('sites', ())}
    for path, before, after in zip(trace.get('paths', [])[:32], trace.get('before', []), trace.get('after', [])):
        if path['check_id'] not in failed_ids or any(s.get('status') not in {'value', 'missing', 'undefined'}
                                                     for s in (before, after)):
            continue
        # Within this check show a concrete mismatch before matching controls.
        control = 'compared_string' in path and after.get('value') == path['compared_string']
        groups[path['check_id']].append((control, (path, before, after)))
    selected = _interleave([[row for _, row in sorted(group, key=lambda entry: entry[0])] for group in groups.values()])[:6]
    result = []
    for path, before, after in selected:
        sample = {'check_id': path['check_id'], 'field': path['expression'], 'before_action': before, 'after_action': after}
        if context := _call_context(path, trace, sites):
            sample['sampled_call'] = context
        result.append(sample)
    return result


def same_fixture_controls(receipt, batch):
    """Pair executed checks by a common root spelling in the retained predicate trace."""
    trace = receipt.get('runs', {}).get('current', {}).get('predicate_trace') or {}
    roots = defaultdict(set)
    for path in trace.get('paths', [])[:32]:
        roots[path['check_id']].add(path['root'])
    passed = set(batch.get('observed_passed_ids', []))
    checks = batch['arguments']['checks']
    pairs = []
    for failed_id in batch['failed_ids']:
        for check in checks:
            if check['id'] not in passed:
                continue
            shared = roots[failed_id] & roots[check['id']]
            if shared:
                expression = check['expression']
                pairs.append({'failed_id': failed_id, 'passed_id': check['id'], 'shared_root': min(shared),
                              'passed_expression': expression[:200], 'expression_truncated': len(expression) > 200,
                              'relation': check.get('relation', 'predicate')})
                break
        if len(pairs) == 6:
            break
    return pairs


def predicate_evidence(trace, receipt):
    if not isinstance(trace, dict):
        return None
    rows, unavailable = [], 0
    outcomes = {row['id']: row for row in receipt.get('differences', [])}
    for index, (path, before, after) in enumerate(zip(trace.get('paths', [])[:32], trace.get('before', [])[:32], trace.get('after', [])[:32])):
        if before.get('status') not in {'value', 'missing', 'undefined'} or after.get('status') not in {'value', 'missing', 'undefined'}:
            unavailable += 1
            continue
        if json.dumps(before, sort_keys=True) == json.dumps(after, sort_keys=True):
            continue
        outcome = outcomes.get(path['check_id'], {})
        rows.append({'_path_index': index, 'check_id': path['check_id'], 'expression': path['expression'], 'before': before, 'after': after,
            'predicate_result': 'passed' if outcome.get('matches_requirement') else 'failed' if outcome and not outcome.get('error') else 'unverified',
            'requirement_claim_id': receipt.get('requirement_sources', {}).get(path['check_id'], {}).get('claim_id')})
    groups = defaultdict(list)
    for row in rows:
        groups[row['check_id']].append(row)
    rows = _interleave([sorted(group, key=lambda row: row['before']['status'] != 'value')
                        for group in groups.values()])
    input_trace = receipt.get('runs', {}).get('current', {}).get('input_trace') or {}
    sites = {row['id']: row for row in input_trace.get('sites', [])}
    sources = {(group['module'], group['export']): group['source_dimensions']
               for group in receipt.get('probe_inputs', {}).get('groups', [])}
    for position, row in enumerate(rows):
        index = row.pop('_path_index')
        if position >= 8:
            continue
        from .preservation_scope import attach_scope
        attach_scope(row, index, trace['paths'][index], trace, receipt)
        matches = []
        for number, call in enumerate(trace.get('calls', [])[:48]):
            if call.get('site') not in sites:
                continue
            if any(change['index'] == index
                   and json.dumps(change['before'], sort_keys=True) == json.dumps(row['before'], sort_keys=True)
                   and json.dumps(change['after'], sort_keys=True) == json.dumps(row['after'], sort_keys=True)
                   for change in call.get('changes', [])):
                matches.append((number, call))
        if not matches:
            continue
        number, call = matches[0]
        site = sites[call['site']]
        source = sources.get((site['module'], site['export']), {})
        names = source.get('parameter_names', [])
        arguments = dict(call.get('scalar_arguments', {}))
        for arg in range(call.get('argc', 0), min(8, len(names))):
            arguments[str(arg)] = 'omitted'
        row['observed_call'] = {'ordinal': number + 1, 'module': site['module'], 'export': site['export'],
            'probe_section': site['probe_section'], 'line': site['line'], 'completion': call['completion'],
            'window': 'synchronous_call_only; promises are not awaited',
            'scalar_arguments': [{'argument': 'arg' + str(arg), 'parameter': names[int(arg)] if int(arg) < len(names) else None,
                                  'value': value} for arg, value in arguments.items()],
            'other_matching_calls': len(matches) - 1}
    return {'status': trace.get('status', 'unavailable'), 'changes': rows[:8], 'change_count': len(rows),
        'call_intervals_sampled': min(48, len(trace.get('calls', []))), 'call_intervals_omitted': trace.get('calls_omitted', 0),
        'paths_sampled': min(32, len(trace.get('paths', []))), 'unavailable_paths': unavailable,
        'truncated': trace.get('truncated', False) or len(rows) > 8 or bool(trace.get('calls_omitted')), 'exhaustive': False,
        'scope': 'scalar fields named in ordinary predicates, immediately before/after action_source; not production write attribution',
        'interpretation': 'A true predicate can accept overwriting an existing value. Compare these actual transitions '
            'with the cited task clauses. Changes can be required or forbidden; this observation does not infer which. '
            'When observed_call is present, the same field transition was also observed across that direct imported call '
            'with the listed scalar arguments. This does not identify the write statement or exclude other mutations. '
            'Omitted arguments are not resolved to defaults. '
            'Expressions with calls/dynamic keys/callback locals, custom receivers, accessors and large/non-scalar values '
            'are not fully observed. Calls in setup and predicate evaluation are outside this interval.'}

"""Bounded input observations at direct local-import calls in generated JS probes."""
from __future__ import annotations

from collections import defaultdict
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import re

from myagent.workspace import Workspace
from myagent.errors import PolicyError


def _interleave(groups):
    return [row for batch in zip_longest(*groups) for row in batch if row is not None]


def _missing_option_pairs(options, domains, records, source):
    """Find unsampled joint settings of named parameters at the same invocation."""
    names = source['parameter_names']
    slots = sorted((int(path[3:]), path) for path in options)
    slots = [(i, path) for i, path in slots if i < len(names) and names[i]]
    pairs = []
    for pos, (i, left) in enumerate(slots):
        for j, right in slots[pos + 1:]:
            seen = {(a, b) for call in records for a in call.get(left, ()) for b in call.get(right, ())}
            missing = []
            for a in sorted(domains[left])[:12]:
                for b in sorted(domains[right])[:12]:
                    # An omitted earlier positional slot cannot precede a supplied later slot.
                    if a == 'omitted' or b == 'omitted' or (a, b) in seen:
                        continue
                    missing.append({'kind': 'parameter_pair', 'option': left, 'option_value': a,
                        'field': right, 'field_value': b, 'parameter': names[i], 'other_parameter': names[j],
                        'source_witness': {'file_path': source['file_path'], 'line': source['line']}})
            missing.sort(key=lambda row: sum(row[k] in {'undefined', 'null', 'false', 'array:empty'}
                                             for k in ('option_value', 'field_value')))
            pairs.append(missing)
    return _interleave(pairs)


def _source_dimensions(module, export, root, runtime):
    """Prioritize property spellings actually compared to string literals."""
    result = {'status': 'unavailable', 'comparisons': [], 'parameter_names': []}
    if root is None or runtime is None:
        return result
    try:
        path, absolute = Workspace(root).require_readable(module)
        if absolute.stat().st_size > 256_000:
            return {**result, 'status': 'source_budget'}
        suffix = Path(path).suffix.lower()
        language = ('typescript' if suffix in {'.ts', '.tsx', '.mts', '.cts'} else
                    'javascript' if suffix in {'.js', '.jsx', '.mjs', '.cjs'} else None)
        if not language or not runtime.can_parse(language):
            return result
        raw = absolute.read_bytes()
        parser = runtime._package.get_parser('tsx' if suffix == '.tsx' else language)
        tree = parser.parse(raw)
        if tree.root_node.has_error:
            return {**result, 'status': 'syntax_error'}
        def text(node):
            return raw[node.start_byte:node.end_byte].decode('utf-8') if node is not None else ''
        pending, matches, visited = [tree.root_node], [], 0
        while pending and visited < 10000:
            node = pending.pop(); visited += 1
            if node.type in {'function_declaration', 'generator_function_declaration'}:
                if text(node.child_by_field_name('name')) == export:
                    matches.append(node)
            pending.extend(node.named_children)
        if pending or len(matches) != 1:
            return {**result, 'status': 'target_unresolved'}
        function = matches[0]
        parameters = function.child_by_field_name('parameters')
        names = []
        for parameter in parameters.named_children if parameters is not None else []:
            if parameter.type == 'comment':
                continue
            name = (parameter if parameter.type == 'identifier' else
                    parameter.child_by_field_name('pattern') or parameter.child_by_field_name('left'))
            names.append(text(name) if name is not None and name.type == 'identifier' else None)
        pending, comparisons, visited = [function], [], 0
        while pending and visited < 10000 and len(comparisons) < 32:
            node = pending.pop(); visited += 1
            if node.type == 'binary_expression' and text(node.child_by_field_name('operator')) in {'==', '===', '!=', '!=='}:
                left, right = node.child_by_field_name('left'), node.child_by_field_name('right')
                for member, literal in ((left, right), (right, left)):
                    if member is None or literal is None or member.type != 'member_expression' or literal.type != 'string':
                        continue
                    prop = member.child_by_field_name('property')
                    value = text(literal)[1:-1]
                    if prop is not None and prop.type == 'property_identifier' and '\\' not in value and len(value) <= 40:
                        comparisons.append({'file_path': path, 'line': node.start_point.row + 1,
                            'property': text(prop), 'value': 'string:' + value,
                            'source': text(node)[:160], 'source_truncated': len(text(node)) > 160})
            pending.extend(node.named_children)
        writes, write_pending, write_visited = [], [function.child_by_field_name('body')], 0
        excluded = {'function_declaration', 'generator_function_declaration', 'function_expression',
                    'generator_function', 'arrow_function', 'method_definition', 'class_declaration', 'class'}
        while write_pending and write_visited < 10000 and len(writes) < 16:
            node = write_pending.pop(); write_visited += 1
            if node is None or node.type in excluded:
                continue
            if node.type == 'assignment_expression':
                left, right = node.child_by_field_name('left'), node.child_by_field_name('right')
                target = text(left)
                value = text(right)
                operator = raw[left.end_byte:right.start_byte].decode('utf-8').strip() if left and right else ''
                if (operator == '=' and left.type == 'member_expression' and right.type in {'string', 'true', 'false', 'null'}
                        and re.fullmatch(r'[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*){1,6}', target)
                        and target.split('.')[0] in names[:8] and len(value) <= 42 and '\\' not in value):
                    parameter, *keys = target.split('.')
                    index = names.index(parameter)
                    writes.append({'file_path': path, 'line': node.start_point.row + 1,
                        'parameter': parameter, 'argument_path': 'arg' + str(index) + '.' + '.'.join(keys),
                        'written_value': 'string:' + value[1:-1] if right.type == 'string' else value,
                        'source': text(node)[:160], 'source_truncated': len(text(node)) > 160})
            write_pending.extend(reversed(node.named_children))
        return {'status': 'bounded' if pending else 'analyzed', 'file_path': path,
            'line': function.start_point.row + 1, 'file_hash': hashlib.sha256(raw).hexdigest(),
            'parameter_names': names[:8], 'comparisons': comparisons,
            'literal_parameter_writes': writes, 'literal_writes_truncated': bool(write_pending),
            'interpretation': 'Property spelling matches lexical literal comparisons in this declaration, '
                'including nested functions; no receiver alias identity or complete branch coverage is inferred.'}
    except (OSError, ValueError, PolicyError, RuntimeError, RecursionError):
        return result


def instrument_inputs(setup, action, runtime, prefix, *, source_root=None, replay_target=None):
    meta = {'status': 'unavailable', 'sites': [], 'scope': 'direct named relative-import calls in probe setup/action; '
            'including lexical function wrappers; methods, classes, dynamic imports and check expressions excluded', 'truncated': False}
    if runtime is None or not runtime.can_parse('javascript'):
        return setup, action, '', json.dumps(meta)
    parser = runtime._package.get_parser('javascript')
    segments = [setup or '', action or '']
    trees = [parser.parse(source.encode('utf-8')) for source in segments]
    if any(tree.root_node.has_error for tree in trees):
        return setup, action, '', json.dumps({**meta, 'status': 'syntax_unavailable'})
    imports, source_samples = {}, {}
    raw_setup = segments[0].encode('utf-8')
    for statement in trees[0].root_node.named_children:
        if statement.type != 'import_statement':
            continue
        source = statement.child_by_field_name('source')
        if source is None:
            continue
        module = raw_setup[source.start_byte:source.end_byte].decode('utf-8')[1:-1]
        if not module.startswith(('./', '../')) or '\\' in module or len(module) > 300:
            continue
        pending = list(statement.named_children)
        while pending:
            node = pending.pop()
            if node.type == 'import_specifier':
                name = node.child_by_field_name('name')
                alias = node.child_by_field_name('alias') or name
                if name is not None and alias is not None and name.type == alias.type == 'identifier':
                    spelling = lambda item: raw_setup[item.start_byte:item.end_byte].decode('utf-8')
                    imports[spelling(alias)] = {'module': module, 'export': spelling(name)}
            pending.extend(node.named_children)
    excluded = {'function_declaration', 'generator_function_declaration', 'function_expression',
                'generator_function', 'arrow_function', 'method_definition', 'class_declaration', 'class'}
    for segment, (source, tree) in enumerate(zip(segments, trees)):
        raw = source.encode('utf-8')
        edits, pending, visited = [], [tree.root_node], 0
        scope_bindings = {}

        def bindings(scope):
            if scope.id in scope_bindings:
                return scope_bindings[scope.id]
            names, nodes = set(), list(scope.named_children)
            if scope.type in excluded:
                for field in ('name', 'parameters', 'parameter'):
                    pattern = scope.child_by_field_name(field)
                    leaves = [pattern] if pattern is not None else []
                    while leaves:
                        leaf = leaves.pop()
                        if leaf.type in {'identifier', 'shorthand_property_identifier_pattern'}:
                            names.add(raw[leaf.start_byte:leaf.end_byte].decode('utf-8'))
                        leaves.extend(leaf.named_children)
            if scope.type == 'catch_clause':
                parameter = scope.child_by_field_name('parameter')
                if parameter is not None:
                    nodes.append(parameter)
            while nodes:
                item = nodes.pop()
                pattern = (item.child_by_field_name('name') if item.type == 'variable_declarator' or item.type in excluded
                           else item.child_by_field_name('parameter') if item.type == 'catch_clause' else None)
                if pattern is not None:
                    leaves = [pattern]
                    while leaves:
                        leaf = leaves.pop()
                        if leaf.type in {'identifier', 'shorthand_property_identifier_pattern'}:
                            names.add(raw[leaf.start_byte:leaf.end_byte].decode('utf-8'))
                        leaves.extend(leaf.named_children)
                if item.type not in excluded:
                    nodes.extend(item.named_children)
            scope_bindings[scope.id] = names
            return names

        while pending:
            node = pending.pop()
            visited += 1
            if visited > 10000 or len(meta['sites']) >= 32:
                meta['truncated'] = True
                break
            if node.type in {'method_definition', 'class_declaration', 'class'}:
                continue
            if node.type == 'call_expression':
                callee = node.child_by_field_name('function')
                args = node.child_by_field_name('arguments')
                name = raw[callee.start_byte:callee.end_byte].decode('utf-8') if callee is not None else ''
                if callee is not None and callee.type == 'identifier' and name in imports and args is not None:
                    if any(child.type == 'optional_chain' for child in node.children):
                        continue
                    # Skip a lexically shadowed binding rather than claim it is
                    # the import. Module-level imported names cannot be rebound.
                    ancestor = node.parent
                    shadowed = False
                    while ancestor is not None and ancestor.type != 'program':
                        if name in bindings(ancestor):
                            shadowed = True
                            break
                        ancestor = ancestor.parent
                    if replay_target and (imports[name]['module'], imports[name]['export']) != replay_target:
                        pending.extend(reversed(node.named_children))
                        continue
                    if not shadowed:
                        site = len(meta['sites'])
                        target = (imports[name]['module'], imports[name]['export'])
                        sample = {'status': 'source_unavailable', 'properties': []}
                        if source_root is not None:
                            if target not in source_samples and len(source_samples) < 4:
                                dimensions = _source_dimensions(*target, source_root, runtime)
                                properties = list(dict.fromkeys(row['property'] for row in dimensions['comparisons']))
                                selected = [key for key in properties if len(key) <= 80][:8]
                                source_samples[target] = {
                                    'status': dimensions['status'], 'properties': selected,
                                    'properties_omitted': len(properties) - len(selected),
                                    'file_path': dimensions.get('file_path'), 'file_hash': dimensions.get('file_hash'),
                                }
                            sample = source_samples.get(target, {'status': 'target_budget', 'properties': []})
                        # Syntax labels only; never evaluate an argument again.
                        # After a spread, syntax positions no longer identify
                        # runtime positions, even when a spread happens to be empty.
                        labels = []
                        for argument in args.named_children:
                            if argument.type == 'comment':
                                continue
                            if argument.type == 'spread_element' or len(labels) >= 8:
                                break
                            expression = raw[argument.start_byte:argument.end_byte].decode('utf-8')
                            labels.append({'expression': expression[:160], 'truncated': len(expression) > 160})
                        meta['sites'].append({'id': site, **imports[name], 'binding': name,
                            'probe_section': 'setup' if segment == 0 else 'action',
                            'line': node.start_point.row + 1, 'argument_expressions': labels,
                            'source_sample': sample})
                        arguments = raw[args.start_byte + 1:args.end_byte - 1].decode('utf-8')
                        # Callee and arguments evaluate once in the original order.
                        # The original return value/Promise and exceptions propagate.
                        replacement = f'{prefix}_invoke({site}, {name}, [{arguments}])'
                        edits.append((node.start_byte, node.end_byte, replacement.encode('utf-8')))
                        continue  # Nested calls in arguments aren't double-wrapped.
            pending.extend(reversed(node.named_children))
        for start, end, replacement in sorted(edits, reverse=True):
            raw = raw[:start] + replacement + raw[end:]
        segments[segment] = raw.decode('utf-8')
    meta['status'] = 'instrumented' if meta['sites'] else 'no_supported_calls'
    if not meta['sites']:
        return setup, action, '', json.dumps(meta)
    if replay_target:
        return segments[0], segments[1], '', json.dumps(meta)
    prelude = r'''
const PREFIX_inputMeta = META;
const PREFIX_inputCalls = [];
let PREFIX_inputOmitted = 0;
let PREFIX_callObserver = null;
function PREFIX_invoke(site, fn, args) {
  if (PREFIX_inputCalls.length >= 48) PREFIX_inputOmitted++;
  else {
    const record = {site, features: {}, objects: [], partial: false, argc: args.length};
    let nodes = 0;
    const ancestors = new Set();
    function add(path, value) {
      if (Object.keys(record.features).length >= 48) { record.partial = true; return; }
      const values = record.features[path] ||= [];
      if (!values.includes(value)) {
        if (values.length < 6) values.push(value); else record.partial = true;
      }
    }
    function visit(value, path, depth) {
      if (++nodes > 256 || depth > 7) { record.partial = true; return; }
      if (value === undefined) { add(path, 'undefined'); return; }
      if (value === null) { add(path, 'null'); return; }
      const type = typeof value;
      if (type === 'boolean') { add(path, String(value)); return; }
      if (type === 'string') { if (value.length <= 40) add(path, 'string:' + value); else record.partial = true; return; }
      if (type !== 'object') return;
      if (ancestors.has(value)) { record.partial = true; return; }
      if (!Array.isArray(value) && Object.getPrototypeOf(value) !== Object.prototype && Object.getPrototypeOf(value) !== null) {
        add(path, 'non_plain_object'); return;
      }
      ancestors.add(value);
      if (Array.isArray(value)) {
        add(path, value.length ? 'array:nonempty' : 'array:empty');
        add(path + '.length', value.length ? 'nonempty' : 'empty');
        if (value.length > 8) record.partial = true;
        for (let i = 0; i < Math.min(value.length, 8); i++) {
          const descriptor = Object.getOwnPropertyDescriptor(value, String(i));
          if (descriptor && Object.hasOwn(descriptor, 'value')) visit(descriptor.value, path + '[]', depth + 1);
          else record.partial = true;
        }
      } else {
        const keys = Object.keys(value);
        const fields = Object.create(null);
        const comparedFields = PREFIX_inputMeta.sites[site].source_sample.properties;
        if (keys.length > 24) record.partial = true;
        for (const key of keys.slice(0, 24)) {
          if (!/^[A-Za-z_$][\w$]{0,39}$/.test(key)) { record.partial = true; continue; }
          const descriptor = Object.getOwnPropertyDescriptor(value, key);
          if (descriptor && Object.hasOwn(descriptor, 'value')) {
            const scalar = descriptor.value;
            if (comparedFields.includes(key) && ((typeof scalar === 'string' && scalar.length <= 40) || typeof scalar === 'boolean')) {
              if (Object.keys(fields).length < 8) fields[key] = typeof scalar === 'string' ? 'string:' + scalar : String(scalar);
              else record.partial = true;
            }
            visit(scalar, path + '.' + key, depth + 1);
          }
          else record.partial = true;
        }
        if (Object.keys(fields).length >= 2) {
          if (record.objects.length < 24) record.objects.push({path, fields});
          else record.partial = true;
        }
      }
      ancestors.delete(value);
    }
    try { for (let i = 0; i < Math.min(args.length, 8); i++) visit(args[i], 'arg' + i, 0); }
    catch (_) { record.partial = true; }
    if (args.length > 8) record.partial = true;
    PREFIX_inputCalls.push(record);
  }
  let observation;
  if (PREFIX_callObserver) {
    try { observation = PREFIX_callObserver.before(site, args); } catch (_) {}
  }
  let completed = false;
  try {
    const value = Reflect.apply(fn, undefined, args);
    completed = true;
    return value;
  } finally {
    if (PREFIX_callObserver && observation) {
      try { PREFIX_callObserver.after(observation, completed); } catch (_) {}
    }
  }
}
'''.replace('PREFIX', prefix).replace('META', json.dumps(meta))
    expression = f'{{...{prefix}_inputMeta, calls: {prefix}_inputCalls, omitted_calls: {prefix}_inputOmitted}}'
    return segments[0], segments[1], prelude, expression


def valid_input_trace(trace):
    """Reject malformed saved samples instead of merging unreliable history."""
    if not isinstance(trace, dict):
        return False
    sites, calls = trace.get('sites', []), trace.get('calls', [])
    if not isinstance(sites, list) or len(sites) > 32 or not isinstance(calls, list) or len(calls) > 48:
        return False
    identifiers = set()
    for site in sites:
        if (not isinstance(site, dict) or type(site.get('id')) is not int or site['id'] in identifiers
                or any(not isinstance(site.get(k), str) for k in ('module', 'export', 'probe_section'))
                or type(site.get('line')) is not int):
            return False
        identifiers.add(site['id'])
    for call in calls:
        if (not isinstance(call, dict) or type(call.get('site')) is not int or call['site'] not in identifiers
                or type(call.get('argc')) is not int or call['argc'] < 0
                or type(call.get('partial')) is not bool or not isinstance(call.get('features'), dict)
                or len(call['features']) > 48):
            return False
        for path, values in call['features'].items():
            if (not isinstance(path, str) or len(path) > 400 or not isinstance(values, list) or len(values) > 6
                    or any(not isinstance(value, str) or len(value) > 64 for value in values)):
                return False
        objects = call.get('objects', [])
        if not isinstance(objects, list) or len(objects) > 24:
            return False
        for obj in objects:
            if (not isinstance(obj, dict) or not isinstance(obj.get('path'), str) or len(obj['path']) > 400
                    or not isinstance(obj.get('fields'), dict) or len(obj['fields']) > 8
                    or any(not isinstance(key, str) or len(key) > 40 or not isinstance(value, str)
                           or len(value) > 64 for key, value in obj['fields'].items())):
                return False
    return (type(trace.get('omitted_calls', 0)) is int and trace.get('omitted_calls', 0) >= 0
            and type(trace.get('truncated', False)) is bool)


def _object_pair_gaps(calls, records, options, source):
    """Keep two properties on the same sampled object, rather than cross array elements."""
    compared = defaultdict(set)
    for witness in source['comparisons']:
        compared[witness['property']].add(witness['value'])
    properties = sorted(compared, key=lambda key: (-len(compared[key]), key))[:8]
    witnesses = {key: next({k: row[k] for k in ('file_path','line','source')} for row in source['comparisons']
                           if row['property'] == key) for key in properties}
    tuples = {}
    tuple_budget_reached = False
    usable = [i for i, (_, call, _) in enumerate(calls) if 'objects' in call]
    for i in usable:
        site, call, run_id = calls[i]
        for obj in call['objects']:
            names = [name for name in properties if name in obj['fields']]
            for pos, left in enumerate(names):
                for right in names[pos + 1:]:
                    key = obj['path'], left, obj['fields'][left], right, obj['fields'][right]
                    if key not in tuples and len(tuples) >= 128:
                        tuple_budget_reached = True
                        continue
                    entry = tuples.setdefault(key, {'indices':set(), 'sampled_at':{
                        'run_id':run_id, 'probe_section':site['probe_section'], 'line':site['line'], 'site_id':site['id']}})
                    entry['indices'].add(i)
    groups = {}
    # Report only supplied, observed option values. Legacy traces do not prove a joint setting.
    ordered = sorted(tuples.items(), key=lambda item: ('[]' not in item[0][0], len(item[0][0]), item[0]))
    for option in sorted(options, key=lambda path: (not any(records[i].get(path, set()) & {'true','false'} for i in usable), path)):
        values = sorted(set().union(*(records[i].get(option, set()) for i in usable)) - {'omitted'},
                        key=lambda value:(value != 'true', value))[:8]
        for (path, left, a, right, b), entry in ordered:
            if path.split('.', 1)[0] == option:
                continue
            for value in values:
                if any(value in records[i].get(option, ()) for i in entry['indices']):
                    continue
                key = option, value, path, left, right
                option_index = int(option[3:])
                names = source['parameter_names']
                group = groups.setdefault(key, {'option':option, 'option_value':value,
                    'parameter':names[option_index] if option_index < len(names) else option,
                    'object_path':path, 'objects_not_seen_with_option':[], 'source_witnesses':[witnesses[left], witnesses[right]]})
                group['objects_not_seen_with_option'].append({'fields':{left:a,right:b}, 'sampled_at':entry['sampled_at']})
    result = []
    ranked = sorted(groups.values(), key=lambda group:(
        group['option'] != next(iter(groups))[0], group['option_value'] != 'true',
        '[]' not in group['object_path'], len(group['object_path'])))
    for group in ranked[:2]:
        objects = group['objects_not_seen_with_option']
        result.append({**group, 'objects_not_seen_with_option':objects[:6], 'objects_omitted':max(0,len(objects)-6)})
    return {'groups':result, 'groups_omitted':max(0,len(groups)-len(result)), 'calls_with_object_samples':len(usable),
        'tuple_budget_reached':tuple_budget_reached,
        'interpretation':'Each fields mapping was sampled on ONE object. No such object was recorded together '
            'with the listed option in these calls. Array element indices and parent/child identity are not retained. '
            'These are sampled input gaps, not expected outputs, feasible-case guarantees or branch coverage.'}


def _pair_groups(pairs):
    """Compress property pairs before the example budget hides other observed values."""
    groups = {}
    for pair in pairs:
        if pair.get('kind') == 'parameter_pair':
            continue
        key = pair['option'], pair['field']
        group = groups.setdefault(key, {'option': pair['option'], 'parameter': pair['parameter'],
            'field': pair['field'], 'missing_by_option_value': {}, 'source_witnesses': []})
        group['missing_by_option_value'].setdefault(pair['option_value'], []).append(pair['field_value'])
        witness = {k: pair['source_witness'][k] for k in ('file_path', 'line')}
        if witness not in group['source_witnesses']:
            group['source_witnesses'].append(witness)
    result = []
    for group in list(groups.values())[:2]:
        missing = group['missing_by_option_value']
        displayed = {option: values[:6] for option, values in list(missing.items())[:6]}
        result.append({**group, 'missing_by_option_value': displayed,
            'pairs_omitted': sum(map(len, missing.values())) - sum(map(len, displayed.values())),
            'source_witnesses': group['source_witnesses'][:6],
            'source_witnesses_omitted': max(0, len(group['source_witnesses']) - 6)})
    return {'groups': result, 'groups_omitted': max(0, len(groups) - len(result)),
        'interpretation': 'Each listed option value was never recorded together with any of its listed field values. '
            'Values come from the sampled calls, not generated expectations. Feasibility and required outputs are unknown.'}


def input_evidence(trace, *, source_root=None, runtime=None, history=None, current_run_id='current', group_pairs=False):
    """Find absent cross-argument pairs drawn only from observed value domains."""
    if not isinstance(trace, dict):
        return None
    history = [row for row in (history or [])[:8] if isinstance(row, dict) and isinstance(row.get('run_id'), str)
               and valid_input_trace(row.get('trace'))]
    traces = [{'run_id': current_run_id, 'trace': trace}, *history]
    result = {'status': trace.get('status', 'unavailable'), 'scope': trace.get('scope'),
        'runtime_observed': any(row['trace'].get('calls') for row in traces), 'exhaustive': False, 'groups': [],
        'omitted_calls': sum(row['trace'].get('omitted_calls', 0) for row in traces),
        'sites_truncated': any(row['trace'].get('truncated', False) for row in traces),
        'history_runs': len(history), 'history_calls_recorded': sum(len(row['trace'].get('calls', [])) for row in history),
        'current_run_included': bool(trace.get('calls')),
        'interpretation': 'Values sampled immediately before direct probe calls. Names refer to imported bindings, '
            'not proof of the ultimate implementation. Pairs below were observed separately but never together '
            'in recorded calls; they are test-design prompts, not bugs or mandatory/feasible combinations. '
            'arg0 is the first argument. Array argument labels distinguish empty/nonempty, not element values. '
            'Pair slots are shared across parameters and field paths. Array [] paths collapse elements existentially; no element correlation '
            'or branch execution coverage is claimed. Omitted arguments are not resolved to defaults. '
            'Numbers, long strings, accessors, cycles and custom objects are not fully inspected. '
            'history_runs/history_calls_recorded count prior executions only; call_sites.run_id identifies them. '
            'Input sampling does not establish passing expectations; per-check outcomes remain latest-invocation only.'}
    if history:
        result['current_trace_status'] = result['status']
        if not trace.get('calls') and result['runtime_observed']:
            result['status'] = 'historical_samples_only'
    groups = defaultdict(list)
    for history_row in traces:
        source_trace = history_row['trace']
        sites = {site['id']: site for site in source_trace.get('sites', [])[:32]}
        for call in source_trace.get('calls', [])[:48]:
            site = sites.get(call.get('site'))
            if site:
                groups[(site['module'], site['export'])].append((site, call, history_row['run_id']))
    for (module, export), calls in list(groups.items())[:4]:
        source = _source_dimensions(module, export, source_root, runtime)
        properties = defaultdict(set)
        for comparison in source['comparisons']:
            properties[comparison['property']].add(comparison['value'])
        domains = defaultdict(set)
        width = min(8, max(call['argc'] for _, call, _ in calls))
        records = []
        for site, call, _ in calls:
            features = {path: set(values) for path, values in call['features'].items()}
            for i in range(call['argc'], width):
                features[f'arg{i}'] = {'omitted'}
            for path, values in features.items():
                domains[path].update(values)
            records.append(features)
        sensitivity = []
        for witness in source.get('literal_parameter_writes', []):
            field, value = witness['argument_path'], witness['written_value']
            sampled = [row[field] for (site, _, run_id), row in zip(calls, records)
                       if run_id == current_run_id and site['probe_section'] == 'action' and field in row]
            observed = set().union(*sampled) if sampled else set()
            if observed == {value}:
                sensitivity.append({'field': field, 'observed_values': sorted(observed),
                    'calls_with_field': len(sampled), 'source_witness': witness,
                    'finding': 'sampled_existing_value_equals_source_write_literal',
                    'instruction': 'These sampled inputs alone cannot distinguish retaining this field from '
                        'assigning this same literal if the write executes. If the task requires preserving existing '
                        'values, add a valid different existing value and snapshot the whole required object. '
                        'Choose that value and expected behavior from the task/types; this is not a bug verdict '
                        'or proof that this write executed. Source paths are lexical; aliases/reassignments are not resolved.'})
        options = [path for path, values in domains.items() if '.' not in path and '[]' not in path
                   and len(values) > 1 and (values & {'true', 'false', 'undefined', 'omitted', 'null'}
                        or any(v.startswith(('array:', 'string:')) for v in values))]
        fields = [path for path, values in domains.items() if '.' in path
                  and path.rsplit('.', 1)[-1] in properties and any(value.startswith('string:') for value in values)]
        fields.sort(key=lambda path: (-len(properties[path.rsplit('.', 1)[-1]]),
                                     '[]' not in path, len(path), path))
        parameter_pairs = []
        for option in sorted(options, key=lambda path: (not domains[path] & {'true', 'false'}, path)):
            field_pairs = []
            for field in fields[:24]:
                if field.split('.', 1)[0] == option:
                    continue
                pairs = []
                for left in sorted(domains[option]):
                    for right in sorted(domains[field])[:12]:
                        if not any(left in row.get(option, ()) and right in row.get(field, ()) for row in records):
                            index = int(option.removeprefix('arg'))
                            names = source['parameter_names']
                            witnesses = [row for row in source['comparisons']
                                         if row['property'] == field.rsplit('.', 1)[-1]]
                            witness = next((row for row in witnesses if row['value'] == right), witnesses[0])
                            pairs.append({'option': option, 'option_value': left, 'field': field, 'field_value': right,
                                'parameter': names[index] if index < len(names) else None,
                                'source_witness': witness})
                field_pairs.append(pairs)
            parameter_pairs.append(_interleave(field_pairs))
        pairs = _interleave([_interleave(parameter_pairs), _missing_option_pairs(options, domains, records, source)])
        # Preserve the actual two call sites behind each suggested combination.
        for pair in pairs[:8]:
            witnesses = []
            for path, value in ((pair['option'], pair['option_value']), (pair['field'], pair['field_value'])):
                for (site, _, run_id), record in zip(calls, records):
                    if value in record.get(path, ()):
                        witnesses.append({'path': path, 'value': value, 'run_id': run_id,
                            'probe_section': site['probe_section'], 'line': site['line'], 'site_id': site['id']})
                        break
            pair['sampled_at'] = witnesses
        observed = [{'argument_path': path, 'values': sorted(values)[:12], 'values_truncated': len(values) > 12}
                    for path, values in sorted(domains.items()) if path in options or path in fields[:8]]
        result['groups'].append({'module': module, 'export': export, 'calls_recorded': len(calls),
            **({'unobserved_combinations': _pair_groups(pairs),
                'same_object_gaps': _object_pair_gaps(calls, records, options, source)} if group_pairs else {}),
            'source_dimensions': source,
            'partial_calls': sum(bool(call['partial']) for _, call, _ in calls),
            'call_sites': list({(run_id, site['probe_section'], site['line']):
                {'run_id': run_id, 'probe_section': site['probe_section'], 'line': site['line']}
                for site, _, run_id in calls}.values())[:12],
            'calls_from_history': sum(1 for _, _, run_id in calls if run_id != current_run_id),
            'observed_domains': observed[:16], 'domains_omitted': max(0, len(observed) - 16),
            'input_sensitivity': sensitivity[:4], 'input_sensitivity_omitted': max(0, len(sensitivity) - 4),
            'pairs_not_observed_together': pairs[:8], 'pairs_omitted': max(0, len(pairs) - 8)})
    result['groups_omitted'] = max(0, len(groups) - 4)
    return result

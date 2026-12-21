"""Show actual root outcomes and their declared checks without inferring correctness."""
from __future__ import annotations

import re

JAVASCRIPT = r'''
const PREFIX_argument_calls = [];
let PREFIX_argument_chars = 0, PREFIX_argument_omitted = 0;
function PREFIX_plain(value) {
  return value !== null && typeof value === 'object'
    && (Array.isArray(value) || Object.getPrototypeOf(value) === Object.prototype || Object.getPrototypeOf(value) === null);
}
function PREFIX_named_fields(target, key) {
  return PREFIX_predicate_meta.paths.flatMap(PREFIX_path => {
    if (PREFIX_path.keys.at(-1) !== key) return [];
    const PREFIX_nodes = PREFIX_lineage(PREFIX_path);
    return PREFIX_nodes?.at(-1)?.[0] === target ? [PREFIX_path.check_id] : [];
  });
}
function PREFIX_argument_before(site, args) {
  const sample = PREFIX_inputMeta.sites.find(item => item.id === site)?.source_sample;
  const source_keys = sample?.properties || [];
  const predicate_keys = PREFIX_predicate_meta.paths.map(path => path.keys.at(-1))
    .filter(key => typeof key === 'string');
  const all_keys = [...new Set([...source_keys, ...predicate_keys])];
  const keys = all_keys.slice(0, 16);
  const rows = [];
  for (let arg = 0; arg < Math.min(args.length, 8); arg++) {
    const target = args[arg];
    if (!PREFIX_plain(target) || Array.isArray(target)) continue;
    for (const key of keys) {
      if (rows.length >= 8) return {rows, truncated:true};
      const before = PREFIX_read_field(target, [key]);
      if (before.status !== 'value') continue;
      rows.push({argument:arg, key, before, target,
        source_compared_property:source_keys.includes(key), predicate_named_property:predicate_keys.includes(key),
        named_before:[...new Set(PREFIX_named_fields(target, key))]});
    }
  }
  return {rows, truncated:args.length > 8 || all_keys.length > 16};
}
function PREFIX_argument_after(site, sampled, completed) {
  if (!sampled) return;
  const rows = [];
  for (const row of sampled.rows) {
    const after = PREFIX_read_field(row.target, [row.key]);
    if (after.status !== 'value') continue;
    const child_arrays = [];
    const nested_arrays = [];
    const pending_arrays = [];
    const seen_arrays = new Set();
    const nested_limits = new Set();
    const names = Object.keys(row.target);
    for (const name of names.slice(0, 24)) {
      const descriptor = Object.getOwnPropertyDescriptor(row.target, name);
      if (!descriptor || !Object.hasOwn(descriptor, 'value') || !Array.isArray(descriptor.value)) continue;
      if (child_arrays.length >= 2) break;
      const array = descriptor.value;
      const values = [];
      for (let index = 0; index < Math.min(array.length, 8); index++) {
        const item = Object.getOwnPropertyDescriptor(array, String(index));
        values.push(item && Object.hasOwn(item, 'value')
          ? PREFIX_read_field(item.value, [row.key]) : {status:'unavailable'});
      }
      child_arrays.push({property:name.slice(0, 80), property_truncated:name.length>80,
        length:array.length, sampled:values, truncated:array.length>8});
      if (name.length <= 80) {
        pending_arrays.push({array, path:[name], depth:1});
        seen_arrays.add(array);
      } else nested_limits.add('path_budget');
      if (array.length > 8) nested_limits.add('element_budget');
    }
    // Keep direct arrays above once; nested rows carry their own parent value.
    // Paths are key/index segments, so dots or brackets in keys stay literal.
    let nested_nodes = 0;
    while (pending_arrays.length && nested_nodes < 40) {
      const current = pending_arrays.shift();
      for (let index = 0; index < Math.min(current.array.length, 8) && nested_nodes < 40; index++) {
        nested_nodes++;
        const item_descriptor = Object.getOwnPropertyDescriptor(current.array, String(index));
        if (!item_descriptor || !Object.hasOwn(item_descriptor, 'value')) continue;
        const item = item_descriptor.value;
        if (!PREFIX_plain(item) || Array.isArray(item)) continue;
        const child_names = Object.keys(item);
        if (child_names.length > 16) nested_limits.add('key_budget');
        for (const child_name of child_names.slice(0, 16)) {
          const child_descriptor = Object.getOwnPropertyDescriptor(item, child_name);
          if (!child_descriptor || !Object.hasOwn(child_descriptor, 'value') || !Array.isArray(child_descriptor.value)) continue;
          if (current.depth >= 3) { nested_limits.add('depth_budget'); continue; }
          if (child_name.length > 80) { nested_limits.add('path_budget'); continue; }
          const array = child_descriptor.value;
          if (seen_arrays.has(array)) { nested_limits.add('repeated_array'); continue; }
          if (nested_arrays.length >= 6) { nested_limits.add('array_budget'); continue; }
          seen_arrays.add(array);
          const path = [...current.path, index, child_name];
          const values = [];
          for (let j = 0; j < Math.min(array.length, 8); j++) {
            const entry = Object.getOwnPropertyDescriptor(array, String(j));
            values.push(entry && Object.hasOwn(entry, 'value')
              ? PREFIX_read_field(entry.value, [row.key]) : {status:'unavailable'});
          }
          nested_arrays.push({path, parent:PREFIX_read_field(item, [row.key]),
            length:array.length, sampled:values, truncated:array.length>8});
          if (array.length > 8) nested_limits.add('element_budget');
          pending_arrays.push({array, path, depth:current.depth+1});
        }
      }
      if (nested_nodes >= 40 && (pending_arrays.length || current.array.length > 0)) nested_limits.add('node_budget');
    }
    rows.push({argument:row.argument, property:row.key, before:row.before, after,
      source_compared_property:row.source_compared_property, predicate_named_property:row.predicate_named_property,
      named_before:row.named_before, named_after:[...new Set(PREFIX_named_fields(row.target, row.key))],
      child_arrays, nested_arrays, nested_arrays_truncated:nested_limits.size>0,
      nested_array_limits:[...nested_limits],
      child_keys_truncated:names.length>24});
  }
  const record = {site, completion:completed?'returned':'threw', rows, truncated:sampled.truncated};
  const cost = JSON.stringify(record).length;
  if (PREFIX_argument_calls.length >= 24 || PREFIX_argument_chars + cost > 16000) {
    PREFIX_argument_omitted++; return;
  }
  PREFIX_argument_chars += cost;
  PREFIX_argument_calls.push(record);
}
'''


def _array_differs(array, parent):
    return bool(parent.get('status') == 'value' and array['sampled'] and not array['truncated'] and all(
        v.get('status') == 'value' and (type(v['value']) is not type(parent['value'])
            or v['value'] != parent['value']) for v in array['sampled']))


def _different_children(row):
    return any(_array_differs(a, row['after']) for a in row['child_arrays'])


def _clause_candidates(row, clauses):
    """Exact bounded literal overlap is retrieval, never a semantic assignment."""
    parent = row['after']['value']
    if not isinstance(parent, str) or not 1 <= len(parent) <= 40:
        return []
    children = {v['value'] for a in row['child_arrays'] if not a['truncated'] for v in a['sampled']
                if v.get('status') == 'value' and isinstance(v['value'], str)
                and 1 <= len(v['value']) <= 40 and v['value'] != parent}
    if not children:
        return []
    def mentions(value, quote):
        return re.search(r'(?<![\w$])' + re.escape(value) + r'(?![\w$])', quote) is not None
    found = []
    for clause in clauses:
        quote = clause['quote']
        if mentions(parent, quote) and any(mentions(v, quote) for v in children):
            found.append(clause)
    return found


def argument_evidence(trace, receipt):
    if not isinstance(trace, dict) or not trace.get('argument_calls'):
        return None
    input_trace = receipt.get('runs', {}).get('current', {}).get('input_trace') or {}
    sites = {row['id']: row for row in input_trace.get('sites', [])}
    sources = {(group['module'], group['export']): group['source_dimensions']
               for group in receipt.get('probe_inputs', {}).get('groups', [])}
    checks = {row['id']: row for row in receipt.get('requirement_checks', [])}
    outcomes = {row['id']: row for row in receipt.get('differences', [])}
    declared = receipt.get('requirement_sources', {})
    fields = []
    for call in trace['argument_calls'][:24]:
        site = sites.get(call['site'])
        if not site or site['probe_section'] != 'action':
            continue
        source = sources.get((site['module'], site['export']), {})
        for row in call['rows'][:8]:
            witness = next((c for c in source.get('comparisons', []) if c['property'] == row['property']), None)
            if witness is None:
                continue
            sample = site.get('source_sample', {})
            source_bound = (row.get('source_compared_property') and bool(sample.get('file_hash'))
                            and sample['file_hash'] == source.get('file_hash'))
            # A field selected from pre-execution source is not promoted to a
            # source-bound fact if that source changed before the snapshot.
            if row.get('source_compared_property') and not source_bound and not row.get('predicate_named_property'):
                continue
            children = row['child_arrays']
            if not children:
                continue
            named = list(dict.fromkeys(row['named_before'] + row['named_after']))
            differs = _different_children(row)
            nested_differs = any(_array_differs(a, a['parent']) for a in row.get('nested_arrays', []))
            if named and not differs and not nested_differs:
                continue
            predicates = []
            for name in named[:4]:
                check = checks.get(name)
                if check is None:
                    continue
                outcome = outcomes.get(name, {})
                predicates.append({'id': name, 'expression': check['expression'][:240],
                    'expression_truncated': len(check['expression']) > 240,
                    'requirement_claim_id': declared.get(name, {}).get('claim_id'),
                    'recorded_result': ('passed' if outcome['matches_requirement'] else 'failed')
                        if 'matches_requirement' in outcome and not outcome.get('error') else 'unavailable'})
            labels = site.get('argument_expressions', [])
            label = labels[row['argument']] if row['argument'] < len(labels) else None
            fields.append({**row, 'module': site['module'], 'export': site['export'],
                **({'argument_expression': label['expression'],
                    'argument_expression_truncated': label['truncated']} if label else {}),
                'argument': 'arg' + str(row['argument']), 'probe_section': site['probe_section'],
                'probe_line': site['line'], 'completion': call['completion'], 'source_witness': witness,
                'sampling_basis': 'source_comparison_and_predicate' if source_bound and row.get('predicate_named_property')
                    else 'source_comparison' if source_bound else 'predicate_property',
                'sampling_source_hash': source.get('file_hash'),
                'source_sampling_status': sample.get('status', 'not_requested'),
                'source_sampling_properties_omitted': sample.get('properties_omitted', 0),
                'field_sampling_truncated': bool(call.get('truncated')),
                'check_scope': 'named_by_sampled_direct_predicate_paths' if named else
                    'not_named_by_sampled_direct_predicate_paths; other checks unclassified',
                'root_checks': predicates, 'root_checks_omitted': max(0, len(named)-4),
                'differs_from_all_sampled_children': differs,
                'nested_parent_child_difference': nested_differs})
    if not fields:
        return None
    # A parent differs from every sampled direct child is an observable shape,
    # not an expected result. Show such shapes first without naming any mode.
    fields.sort(key=lambda row: (not row['differs_from_all_sampled_children'], not row['nested_parent_child_difference']))
    catalog, used = {}, 0
    for row in fields[:8]:
        candidates = _clause_candidates(row, receipt.get('task_clause_catalog', []))
        row['candidate_clause_ids'] = []
        for clause in candidates[:3]:
            key = clause['claim_id']
            if key not in catalog:
                if len(catalog) >= 6 or used + len(clause['quote']) > 4000:
                    continue
                catalog[key] = {k: clause[k] for k in ('claim_id', 'file_path', 'line', 'end_line', 'quote', 'file_hash')}
                used += len(clause['quote'])
            row['candidate_clause_ids'].append(key)
        row['candidate_clauses_omitted'] = len(candidates) - len(row['candidate_clause_ids'])
    return {'items': fields[:8], 'omitted': max(0, len(fields)-8) + trace.get('argument_calls_omitted', 0),
        'task_clause_candidates': list(catalog.values()),
        'receipt_status': receipt.get('status'), 'exhaustive': False,
        'scope': 'direct JS imported synchronous calls; plain own fields selected by literal source comparisons '
                 'or sampled predicate paths, with a matching source comparison witness; receiver alias identity not inferred',
        'instruction': 'These top-level values were observed at the actual call, including unchanged values. '
            'check_scope distinguishes fields named by sampled direct paths from unnamed fields; aliases use runtime identity. '
            'sampling_basis identifies fields selected from source comparisons even when no predicate names them. '
            'Source selection is bounded to four imports/eight properties each and checked against the executed source hash; '
            'matching property spellings are retrieval cues, not proof of which receiver a source comparison used. '
            'Named fields remain visible when a complete sampled direct array has no child with the parent value. '
            'nested_arrays follows at most three array levels and lists each nested parent separately; '
            'paths are literal key/index segments from the argument. Direct arrays are not repeated. '
            'Nested parent/child differences also keep an observation visible; all differences may be valid. '
            'nested_array_limits records stopped traversal, repeated arrays or omitted fields. '
            'root_checks gives the actual declarations and their clause IDs; a passing predicate can have the wrong expectation. '
            'Root values are sampled at call completion; checks run after action_source and may see later mutations. '
            'task_clause_candidates retrieves exact host clauses containing the parent value and a different observed child value. '
            'This is literal overlap, not proof of applicability, a semantic contradiction or a selected requirement. '
            'Compare each relevant clause INCLUDING ITS CONDITIONS with the root and children before accepting the assertion. '
            'Object snapshots, callbacks, computed paths, external tests and omitted expressions are unclassified, '
            'so this is not proof of missing tests. Children show only sampled direct array elements. '
            'Root and child states may legitimately differ. Retain existing checks; correct an expectation only from the task. '
            'The tool does not infer the required value, semantic correctness or branch coverage.'}

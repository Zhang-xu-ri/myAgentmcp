"""Link executed object snapshots to observed fields by runtime identity."""
from __future__ import annotations


def scope_code(suffix):
    """Use already evaluated snapshot targets; no extra predicate/production calls."""
    if suffix == '.py':
        before = '''
PREFIX_scope_records = {}
def PREFIX_lineage(path):
    try:
        value = eval(path['root'], globals())
        nodes = []
        for offset, key in enumerate(path['keys']):
            if type(value) is dict:
                if key not in value: return None
            elif type(value) is list and type(key) is int:
                if not -len(value) <= key < len(value): return None
            else: return None
            nodes.append((value, offset))
            value = value[key]
        return nodes
    except Exception: return None
PREFIX_scope_before = [PREFIX_lineage(path) for path in PREFIX_predicate_meta['paths']]
PREFIX_scope_after = []
def PREFIX_record_scope(check, target, phase):
    observed = PREFIX_scope_before if phase == 'before' else PREFIX_scope_after
    record = PREFIX_scope_records.setdefault(check['id'], {})
    if type(target) not in (dict, list):
        record[phase] = {'status': 'unsupported_target'}
        return
    matches = []
    for index, nodes in enumerate(observed):
        for value, offset in nodes or []:
            if value is target:
                matches.append([index, offset])
                break
    record[phase] = {'status': 'observed', 'matches': matches,
                     'unavailable': [index for index, nodes in enumerate(observed) if nodes is None]}
for PREFIX_check in PREFIX_checks:
    PREFIX_saved = PREFIX_before.get(PREFIX_check['id'], {})
    if 'target' in PREFIX_saved:
        PREFIX_record_scope(PREFIX_check, PREFIX_saved['target'], 'before')
'''
        after = "PREFIX_scope_after = [PREFIX_lineage(path) for path in PREFIX_predicate_meta['paths']]\n"
    else:
        before = '''
const PREFIX_scope_records = Object.create(null);
function PREFIX_lineage(PREFIX_path) {
  try {
    let PREFIX_value = eval(PREFIX_path.root);
    const PREFIX_nodes = [];
    for (let PREFIX_offset = 0; PREFIX_offset < PREFIX_path.keys.length; PREFIX_offset++) {
      if (PREFIX_value === null || typeof PREFIX_value !== 'object') return null;
      if (!Array.isArray(PREFIX_value) && Object.getPrototypeOf(PREFIX_value) !== Object.prototype
          && Object.getPrototypeOf(PREFIX_value) !== null) return null;
      const PREFIX_descriptor = Object.getOwnPropertyDescriptor(PREFIX_value, PREFIX_path.keys[PREFIX_offset]);
      if (!PREFIX_descriptor || !Object.hasOwn(PREFIX_descriptor, 'value')) return null;
      PREFIX_nodes.push([PREFIX_value, PREFIX_offset]);
      PREFIX_value = PREFIX_descriptor.value;
    }
    return PREFIX_nodes;
  } catch (_) { return null; }
}
const PREFIX_scope_before = PREFIX_predicate_meta.paths.map(PREFIX_lineage);
let PREFIX_scope_after = [];
function PREFIX_record_scope(check, target, phase) {
  const observed = phase === 'before' ? PREFIX_scope_before : PREFIX_scope_after;
  const record = PREFIX_scope_records[check.id] ??= {};
  if (target === null || typeof target !== 'object'
      || (!Array.isArray(target) && Object.getPrototypeOf(target) !== Object.prototype
          && Object.getPrototypeOf(target) !== null)) {
    record[phase] = {status:'unsupported_target'}; return;
  }
  const matches = [];
  observed.forEach((nodes, index) => {
    for (const [value, offset] of nodes || []) {
      if (value === target) { matches.push([index, offset]); break; }
    }
  });
  record[phase] = {status:'observed', matches,
    unavailable: observed.flatMap((nodes, index) => nodes === null ? [index] : [])};
}
for (const check of PREFIX_checks) {
  const saved = PREFIX_before.get(check.id);
  if (saved && Object.hasOwn(saved, 'target')) PREFIX_record_scope(check, saved.target, 'before');
}
'''
        after = 'PREFIX_scope_after = PREFIX_predicate_meta.paths.map(PREFIX_lineage);\n'
    return before, after


def attach_scope(row, index, path, trace, receipt):
    """Annotate a real changed field; this does not infer whether it should change."""
    clause = row.get('requirement_claim_id')
    if not clause or row['before'].get('status') != 'value':
        return
    records = trace.get('preservation_scopes', {})
    outcomes = {r['id']: r for r in receipt.get('differences', [])}
    targets = []
    from .check_conflicts import _at, _MISSING
    for check in receipt.get('requirement_checks', []):
        if (not check.get('relation')
                or receipt.get('requirement_sources', {}).get(check['id'], {}).get('claim_id') != clause):
            continue
        outcome = outcomes.get(check['id'], {})
        if outcome.get('error') or 'matches_requirement' not in outcome:
            continue
        record = records.get(check['id'], {})
        before, after = record.get('before', {}), record.get('after', {})
        if (before.get('status') != 'observed' or after.get('status') != 'observed'
                or index in before.get('unavailable', []) or index in after.get('unavailable', [])):
            continue
        prior = next((offset for i, offset in before.get('matches', []) if i == index), None)
        current = next((offset for i, offset in after.get('matches', []) if i == index), None)
        contains = prior is not None and prior == current
        protected = False
        if contains:
            tail = path['keys'][prior:]
            snapshot = outcome.get('current', {}).get('before')
            protected = _at(snapshot, tail) is not _MISSING
            # Exact equality also preserves array length; append-preserving
            # relations intentionally do not constrain that derived property.
            if (check['relation'] == 'equal' and tail and tail[-1] == 'length'
                    and type(_at(snapshot, tail[:-1])) is list):
                protected = True
            if check['relation'] == 'prefix':
                protected &= type(snapshot) is list
        targets.append({'check_id': check['id'], 'expression': check['expression'][:240],
            'expression_truncated': len(check['expression']) > 240, 'relation': check['relation'],
            'recorded_result': 'passed' if outcome['matches_requirement'] else 'failed',
            'field_in_selected_target_before': prior is not None,
            'field_in_selected_target_after': current is not None,
            'scope': 'selected_existing_field' if protected else 'field_outside_selected_snapshot'})
    if targets:
        row['snapshot_scope'] = {'basis': 'same invocation; object identity along plain-container field paths',
            'targets': targets[:8], 'targets_omitted': max(0, len(targets) - 8),
            'interpretation': 'Only these executed object/array snapshots were linked. Scalars, unavailable paths '
                'and other checks are not classified. Matching values on another object do not cover this field. '
                'Whether this change is required or forbidden must be derived from the original task.'}

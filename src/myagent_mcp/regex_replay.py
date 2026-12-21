"""Opt-in call replay for synchronous Node observation probes."""
import json
from pathlib import Path
import re

from .probe_inputs import instrument_inputs


_HARNESS = r'''
import { isDeepStrictEqual as __maRx_equal } from 'node:util';
const __maRx_samples = [];
function __maRx_invoke(site, fn, args) {
  const pattern = args[ARGUMENT];
  if ((typeof pattern === 'string' || pattern instanceof RegExp) && __maRx_samples.length < 4) {
    const copy = structuredClone(args);
    copy[ARGUMENT] = undefined;
    __maRx_samples.push({fn, copy, site});
  }
  return Reflect.apply(fn, undefined, args);
}
function __maRx_result(report) {
  if (!__maRx_samples.length) throw Error('No executed string or RegExp argument for regex_replay');
  const saved = structuredClone(report);
  const lines = LINES;
  const failures = [], cursors = [];
  for (const {fn, copy, site} of __maRx_samples) {
    const reference = [];
    for (const flags of ['', 'g', 'y']) {
      // Nonempty strings match at position zero. A stale cursor changes this anchored result.
      const pattern = new RegExp('^[\\s\\S]', flags);
      let matches = 0;
      Object.defineProperty(pattern,'exec',{value(text) {
        const match = RegExp.prototype.exec.call(this,text);
        if (match) matches++;
        return match;
      }});
      for (let attempt = 0; attempt < 2; attempt++) {
        const args = structuredClone(copy);
        args[ARGUMENT] = pattern;
        const result = Reflect.apply(fn, undefined, args);
        if (PRESERVE) {
          if (!Number.isSafeInteger(pattern.lastIndex) || pattern.lastIndex < 0)
            throw Error('Cannot compare non-integer regex cursor');
          cursors.push(pattern.lastIndex);
        }
        if (result && typeof result.then === 'function') throw Error('regex_replay needs a synchronous target');
        args[ARGUMENT] = undefined;
        const outcome = structuredClone({result,args});
        if (!flags) reference.push(outcome);
        else if (!__maRx_equal(reference[attempt],outcome) && failures.length < 4) {
          failures.push({probe_line:lines[site], flag:flags, call:attempt+1,
            return_changed:!__maRx_equal(reference[attempt].result,outcome.result),
            changed_args:args.flatMap((value,i)=>__maRx_equal(reference[attempt].args[i],value)?[]:[i])});
        }
      }
      if (!matches && failures.length < 4) failures.push({probe_line:lines[site], flag:flags || 'plain',
        reason:'no_successful_match_observed'});
    }
  }
  const observations = [...saved.observations,{id:CHECK_ID,value:failures}];
  if (PRESERVE) observations.push({id:CHECK_ID+'.lastIndex.plain_g_y_twice',value:cursors});
  return {...saved, observations};
}
'''


_EMPTY_STRINGS = r'''
const __maRx_samples = [];
function __maRx_invoke(site, fn, args) {
  if (__maRx_samples.length < 4) __maRx_samples.push({site, fn, args:structuredClone(args)});
  return Reflect.apply(fn, undefined, args);
}
function __maRx_result(report) {
  const saved = structuredClone(report), cases = [];
  const optional = OMIT_FIELD;
  function replay({site,fn,args}, omit) {
    if (omit) {
      args = structuredClone(args);
      const input = args[ARGUMENT];
      if (!input || Array.isArray(input) || typeof input !== 'object' || !Object.hasOwn(input,optional)) return;
      delete input[optional];
    }
    const seen = new Set(), queue = [[args[ARGUMENT], []]];
    for (const [value,path] of queue) {
      if (cases.length >= limit) break;
      if (typeof value === 'string' && value.length) {
        const copy = structuredClone(args);
        let owner = copy, key = ARGUMENT;
        for (const part of path) { owner = owner[key]; key = part; }
        owner[key] = '';
        let output;
        try { output = {returned:Reflect.apply(fn,undefined,copy)}; }
        catch (error) {
          if (!(error instanceof Error)) throw error;
          output = {threw:error.name,message:error.message};
        }
        const v = output.returned;
        if ('returned' in output && !(typeof v === 'string' || typeof v === 'boolean' || v === null ||
            (Array.isArray(v) && v.length <= 128 && Array.from(v).every(s => typeof s === 'string'))))
          throw Error('empty_string_replay requires a synchronous string, string array, boolean or null');
        cases.push({site,path,...(omit ? {omitted:optional} : {}),...structuredClone(output)});
      } else if (value && typeof value === 'object' && !seen.has(value) && path.length < 4) {
        seen.add(value);
        for (const part of Object.keys(value)) {
          if (queue.length >= 64) break;
          queue.push([value[part], [...path,part]]);
        }
      }
    }
  }
  let limit = 12;
  for (const sample of __maRx_samples) replay(sample,false);
  if (!cases.length) throw Error('No nonempty string in empty_string_replay samples');
  if (optional) {
    const count = cases.length;
    limit = count + 12;
    for (const sample of __maRx_samples) replay(sample,true);
    if (cases.length === count) throw Error('No string replay possible after omitting the selected field');
    if (CUT_CHAIN) {
      const before = cases.length;
      limit = before + 12;
      for (const sample of __maRx_samples) {
        const args = structuredClone(sample.args), root = args[ARGUMENT];
        if (!root || typeof root !== 'object' || !Object.hasOwn(root, optional)) continue;
        const child = root[optional];
        if (!child || typeof child !== 'object' || child === root || Array.isArray(child)
            || !Object.hasOwn(child,optional)) continue;
        delete child[optional];
        const start = cases.length;
        replay({...sample,args},false);
        for (let i=start; i<cases.length; i++) cases[i].cut = [optional,optional];
      }
      if (cases.length === before) throw Error('Missing nested optional field for cut_chain');
    }
    return {...saved,observations:[...saved.observations,...cases.map((value,i) => ({
      id: CHECK_ID+'.'+i+(value.cut ? '.cut' : value.omitted ? '.omitted' : '.present'), value
    }))]};
  }
  return {...saved,observations:[...saved.observations,{id:CHECK_ID,value:cases}]};
}
'''


def paired_failures(differences, spec):
    """Only pair two executed variants at the same site with the same changed path."""
    field = spec.get('omit_optional')
    if not field:
        return []
    prefix = f"empty_string_replay.{spec['export']}.arg{spec['argument']}."
    samples, ambiguous = {}, set()
    for diff in differences:
        current, expected = diff.get('current'), diff.get('required_current',diff.get('baseline'))
        if (not diff['id'].startswith(prefix) or not isinstance(current,dict) or not isinstance(expected,dict)
                or 'returned' not in current or 'returned' not in expected or current.keys()!=expected.keys()
                or current.get('omitted') not in (None,field) or type(current.get('site'))!=int
                or not isinstance(current.get('path'),list) or not all(isinstance(p,str) for p in current['path'])
                or any(current.get(k)!=expected.get(k) for k in ('site','path','omitted','cut'))):
            continue
        key = current['site'],tuple(current['path'])
        side = 'cut' if 'cut' in current else 'omitted' if 'omitted' in current else 'present'
        if side in samples.setdefault(key,{}):
            ambiguous.add(key)
        samples[key][side] = {
            'actual_return':current['returned'], 'required_return':expected['returned'],
            'passed':diff.get('matches_declared_change') is True}
    results = []
    for (site,path), pair in samples.items():
        if (site,path) in ambiguous or len({case['passed'] for case in pair.values()})!=2:
            continue
        record = {'argument_index':spec['argument'],'call_site':site,'set_path':path,'set_value':'',
                  'top_level_field':field,**{k:pair[k] for k in ('present','omitted','cut') if k in pair}}
        if 'cut' in pair:
            record['cut_removes_nested_path'] = [field,field]
        if len(json.dumps(record,ensure_ascii=False))<=600:
            results.append(record)
    return results[:2]


def compile_replay(engine, row):
    """Retain existing observations and append a required, same-candidate comparison."""
    kind = 'empty_string_replay' if 'empty_string_replay' in row else 'regex_replay'
    empty = kind == 'empty_string_replay'
    optional = {'omit_optional','cut_chain'} if empty else {'preserve_last_index'}
    spec = row[kind]
    args = row.get('arguments')
    if (row.get('tool') != 'verify_behavior' or not isinstance(args, dict)
            or not isinstance(spec, dict) or set(spec)-optional != {'module','export','argument'}
            or type(spec.get('preserve_last_index', False)) is not bool
            or not isinstance(spec['module'], str) or not spec['module'].startswith('./')
            or not isinstance(spec['export'], str) or not re.fullmatch(r'[A-Za-z_$][\w$]{0,79}', spec['export'])
            or type(spec['argument']) is not int or not 0 <= spec['argument'] < 8):
        raise ValueError(f'{kind} requires a verify_behavior module, named export and argument index 0–7')
    omit = spec.get('omit_optional')
    if 'cut_chain' in spec and (type(spec['cut_chain']) is not bool or not omit):
        raise ValueError('cut_chain requires a boolean and an omit_optional field')
    if 'omit_optional' in spec and (not isinstance(omit,str) or not re.fullmatch(r'[A-Za-z_$][\w$]{0,79}',omit)):
        raise ValueError('omit_optional must name one optional top-level field')
    source, cmd = args.get('probe_source'), args.get('command')
    if (not isinstance(source, str) or len(source.encode()) > 64000 or '__maRx' in source
            or not isinstance(cmd, list) or not cmd or not isinstance(cmd[0], str)
            or Path(cmd[0]).stem.lower() not in ('node','nodejs') or cmd[-1] != '{probe}'
            or args.get('probe_suffix','.mjs') != '.mjs'):
        raise ValueError(f'{kind} requires a Node .mjs probe, ending in {{probe}}, without reserved __maRx names')
    engine.workspace.require_readable(spec['module'])
    runtime = engine.index.tree_sitter
    source, _, _, meta = instrument_inputs(source, '', runtime, '__maRx',
        replay_target=(spec['module'], spec['export']))
    meta = json.loads(meta)
    if not meta['sites'] or meta['truncated']:
        raise ValueError(f'{kind} needs a parsed direct named import call in a bounded probe')
    raw = source.encode()
    root = runtime._package.get_parser('javascript').parse(raw).root_node
    statements = [n for n in root.named_children if n.type != 'comment']
    call = statements[-1].named_children[0] if statements and statements[-1].type == 'expression_statement' else None
    def sole_argument(node, name):
        if node is not None and node.type == 'call_expression':
            callee = node.child_by_field_name('function')
            arguments = node.child_by_field_name('arguments')
            if callee.text == name and arguments.type == 'arguments' and len(arguments.named_children) == 1:
                return arguments.named_children[0]
        raise ValueError(f'{kind} needs a final console.log(JSON.stringify(report))')
    report = sole_argument(sole_argument(call,b'console.log'),b'JSON.stringify')
    check_id = f"{kind}.{spec['export']}.arg{spec['argument']}"
    expected = args.get('expected_current', {})
    changes = args.get('expected_changes', {})
    def replay_id(key):
        if not empty:
            return False
        return bool(re.fullmatch(re.escape(check_id)+r'\.\d{1,2}\.(?:present|omitted|cut)',key)) if omit else key==check_id

    if (not isinstance(expected, dict) or not isinstance(changes, dict) or root.has_error
            or any(k.startswith(kind+'.') and not (replay_id(k) and k not in changes)
                   for k in expected.keys() | changes.keys())):
        raise ValueError(f'Invalid probe or reserved {kind} observation ID')
    script = ((_EMPTY_STRINGS if empty else _HARNESS).replace('ARGUMENT',str(spec['argument']))
              .replace('PRESERVE',json.dumps(spec.get('preserve_last_index', False)))
              .replace('LINES',json.dumps([s['line'] for s in meta['sites']]))
              .replace('CHECK_ID',json.dumps(check_id))
              .replace('CUT_CHAIN',json.dumps(spec.get('cut_chain',False)))
              .replace('OMIT_FIELD',json.dumps(omit)))
    script += (raw[:report.start_byte] + b'__maRx_result(' + report.text + b')' + raw[report.end_byte:]).decode()
    clean = {key:value for key,value in row.items() if key != kind}
    if empty:
        if expected and not any(map(replay_id,expected)):
            raise ValueError('Capture empty_string_replay against HEAD before supplying expected_current')
        return {**clean, 'arguments':{**args, 'probe_source':script}}
    return {**clean, 'arguments':{**args, 'probe_source':script, 'expected_current':{**expected,check_id:[]}}}

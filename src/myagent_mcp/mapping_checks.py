"""Small differential checks for two-input Python mapping merges in compatibility mode."""
import ast
from pathlib import Path


_CASES = {
    'overlap': ({'z':1,'common':2}, {'common':3,'a':4}),
    'left_none_value': ({'x':None,'z':None}, {'x':1,'keep':2}),
    'right_none_value': ({'keep':1}, {'x':None}),
    'false_zero_empty': ({'x':False,'y':0,'z':''}, {'a':False,'b':0,'c':''}),
    'empty': ({}, {}),
    'left_absent': (None, {'x':None}), 'right_absent': ({'x':None}, None),
    'non_mapping': (False, True),
}


def mapping_target(root, manifest, target):
    """Derive eligibility from HEAD only. Do not guess a contract from a draft."""
    from .pytest_discovery import _bindings, _scope_nodes
    path, symbol = target['path'], target['symbol']
    if not symbol.isidentifier() or path not in manifest or (root/path).stat().st_size > 256_000:
        return None
    try:
        tree = ast.parse((root/path).read_bytes())
    except (SyntaxError, ValueError, RecursionError):
        return None
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == symbol), None)
    counts = _bindings(tree)
    if not fn or fn.decorator_list or counts[symbol] != 1 or counts['*'] or counts['isinstance']:
        return None
    params = fn.args.posonlyargs + fn.args.args
    if len(params) < 2 or len(params) - len(fn.args.defaults) > 2 or None in fn.args.kw_defaults:
        return None
    nodes = list(_scope_nodes(fn))
    calls = [n for n in nodes if isinstance(n, ast.Call)]
    guarded = {c.args[0].id for c in calls if isinstance(c.func, ast.Name) and c.func.id == 'isinstance'
               and len(c.args)==2 and isinstance(c.args[0], ast.Name) and isinstance(c.args[1], ast.Name)
               and c.args[1].id in ('Mapping', 'MutableMapping', 'dict')}
    methods = {c.func.attr for c in calls if isinstance(c.func, ast.Attribute)}
    if (not all(p.arg in guarded for p in params[:2]) or 'update' not in methods
            or methods - {'update','keys','items','values','get','copy','pop','setdefault'}
            or any(isinstance(n, (ast.Yield, ast.YieldFrom, ast.Global, ast.Nonlocal)) for n in nodes)):
        return None
    parts = list(Path(path).with_suffix('').parts)
    if parts[0] in ('src','Lib'):
        parts.pop(0)
    if parts and parts[-1]=='__init__':
        parts.pop()
    if parts and all(p.isidentifier() for p in parts):
        return {'module':'.'.join(parts), 'path':path, 'symbol':symbol, 'cases':_CASES}


RUNNER_MAPPING = '''
def mapping_results(target):
    from collections.abc import Mapping
    module = sys.modules.get(target['module'])
    if not getattr(module, '__file__', None) or not os.path.samefile(module.__file__, target['path']):
        return None
    fn = vars(module).get(target['symbol'])
    code = getattr(fn, '__code__', None)
    if not code or code.co_qualname != target['symbol'] or not os.path.samefile(code.co_filename, target['path']):
        return None
    def snapshot(value):
        if isinstance(value, Mapping):
            if len(value)>12:
                raise ValueError
            items = list(value.items())
        else:
            items = [('',value)]
        if any(type(k) is not str or len(k)>40 or type(v) not in (type(None),bool,int,str)
               or len(str(v))>40 for k,v in items):
            raise ValueError
        return [type(value).__module__+'.'+type(value).__qualname__,
                [[k,type(v).__name__,v] for k,v in items]]
    out = {}
    for name, (left,right) in target['cases'].items():
        try:
            try:
                result = fn(left,right)
            except Exception as exc:
                outcome = {'exception_type':type(exc).__module__+'.'+type(exc).__qualname__}
            else:
                outcome = {'result':snapshot(result), 'identity':[result is left, result is right]}
            out[name] = {**outcome, 'left_after':snapshot(left), 'right_after':snapshot(right)}
        except Exception:
            out[name] = None
    return out
'''


def mapping_report(baseline, current):
    """Compare only defined HEAD outcomes; expose case labels and fields, not arbitrary returned data."""
    if (not isinstance(baseline, dict) or not isinstance(current, dict)
            or baseline.keys()!=_CASES.keys() or current.keys()!=_CASES.keys()
            or not any('result' in (baseline[k] or {}) for k in ('overlap','empty','false_zero_empty'))):
        return {'status':'incomplete', 'reason':'missing_mapping_observations'}
    checked = 0
    differences = {}
    keys = {}
    for name, expected in baseline.items():
        if expected is None:
            continue
        checked += 1
        actual = current[name]
        if actual != expected:
            differences[name] = ([key for key in expected if expected[key]!=actual.get(key)]
                                 if isinstance(actual, dict) else ['unsupported'])
            if isinstance(actual, dict) and 'result' in actual and 'result' in differences[name]:
                # Only report the known synthetic keys, not arbitrary repository data.
                def order(row):
                    return [k for k, _, _ in row['result'][1] if any(isinstance(v,dict) and k in v for v in _CASES[name])]
                if order(expected) != order(actual):
                    keys[name] = {'head':order(expected), 'candidate':order(actual)}
    return {'status':'failed' if differences else 'passed' if checked else 'incomplete',
            'compared':checked, 'unsupported_head':len(baseline)-checked, 'differences':differences,
            **({'result_key_order':keys} if keys else {}),
            'scope':'Synthetic inputs vs HEAD: type, ordered items, input state, identity or exception type (not message).'}

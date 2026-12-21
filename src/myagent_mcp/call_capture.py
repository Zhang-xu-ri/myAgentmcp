"""Host-only extraction of replayable Python calls from selected passing tests."""
from pathlib import Path
from tempfile import TemporaryDirectory

from .contract_verification import _json
from .repair_checks import capture_baseline, load_check_plan, preflight_baselines
from .test_verification import _parameters
from .pytest_examples import SERIAL_MARKERS


_IMPORT = '''import ast, contextlib, functools, importlib, json, math, os, sys, unittest
from pathlib import Path
sys.path.insert(0, root)
sys.modules.pop(module, None)
target = importlib.import_module(module)
fn = getattr(target, symbol)
if Path(target.__file__).resolve() != Path(path).resolve() or fn.__module__ != module:
    raise ValueError('Selected function did not load from the requested module')
'''

_SCALARS = '''
def scalar(x):
    if type(x) not in (str, bytes, int, bool, float, type(None)) or (type(x) is float and not math.isfinite(x)):
        raise ValueError('Only finite primitive Python values can be replayed')
    return ascii(x)

def failure(exc):
    value = ['error', type(exc).__module__ + '.' + type(exc).__qualname__, str(exc)]
    if exc.__cause__ is not None or exc.__suppress_context__:
        cause = type(exc.__cause__)
        value.append({'cause_type': None if exc.__cause__ is None else cause.__module__ + '.' + cause.__qualname__,
                      'suppress_context': exc.__suppress_context__})
    return value
'''

_VALUES = _SCALARS + '''
def prepare(args, kwargs):
    if not capture_state:
        for item in (*args, *kwargs.values()):
            scalar(item)
        return lambda result, error: error if error is not None else ['return', scalar(result)]

    # IDs are assigned in traversal order, never compared across processes by address.
    objects, ids = [], {}
    def snapshot(values, initial=False):
        seen, active = set(), set()
        remaining = 512
        def visit(x, depth=0):
            nonlocal remaining
            remaining -= 1
            if depth > 12 or remaining < 0:
                raise ValueError('State capture exceeds depth or item budget')
            if type(x) not in (dict, list):
                return scalar(x)
            if id(x) in active or (initial and id(x) in seen):
                raise ValueError('Cannot replay cycles or shared mutable inputs')
            if id(x) not in ids:
                ids[id(x)] = len(objects)
                objects.append(x)
            index = ids[id(x)]
            if id(x) in seen:
                return {'ref': index}
            seen.add(id(x))
            active.add(id(x))
            items = ([[scalar(k), visit(v, depth+1)] for k, v in x.items()] if type(x) is dict
                     else [visit(v, depth+1) for v in x])
            active.remove(id(x))
            return {'id': index, type(x).__name__: items}
        return [visit(v) for v in values]

    inputs = (*args, *kwargs.values())
    snapshot(inputs, initial=True)
    originals = tuple(objects)
    def finish(result, error):
        # Also observe children removed from their parent during the call.
        state = snapshot((*inputs, result, *originals))
        n = len(inputs)
        return {'outcome': error if error is not None else ['return', state[n]],
                'inputs_after': state[:n], 'originals_after': state[n+1:]}
    return finish
'''

_RECORD = '''
calls = {}
attempted = recorded = 0
@functools.wraps(fn)
def record(*args, **kwargs):
    global attempted
    attempted += 1
    finish = prepare(args, kwargs)
    key = ascii((args, kwargs))
    try:
        value = fn(*args, **kwargs)
    except Exception as exc:
        store(key, finish(None, failure(exc)))
        raise
    store(key, finish(value, None))
    return value

def store(key, result):
    global recorded
    if (len(calls) >= 128 and key not in calls) or calls.setdefault(key, result) != result:
        raise RuntimeError('Ambiguous or excessive calls; narrow the selection')
    recorded += 1

setattr(target, symbol, record)
'''

_DIGIT_VALUES = _SCALARS + '''
# Successful parses can return opaque project types. The original tests still
# check their values. For this probe compare acceptance, type and exception text.
def prepare(args, kwargs):
    for item in (*args, *kwargs.values()):
        scalar(item)
    def finish(result, error):
        if error is not None:
            return error
        if type(result) in (str, bytes, int, bool, float, type(None)):
            return ['return', scalar(result)]
        return ['returned_type', type(result).__module__ + '.' + type(result).__qualname__]
    return finish
'''

_OBJECT_RESULT = '''    def finish(result, error):
        if error is not None:
            return error
        other = fn(*args, **kwargs)
        if type(other) is not type(result):
            raise ValueError('Repeated factory call changed type')
        equal = result == other
        if type(equal) is not bool:
            raise ValueError('Object comparison requires boolean equality')
        try:
            pickle.dumps(result)
        except Exception as exc:
            serialization = type(exc).__module__ + '.' + type(exc).__qualname__
        else:
            serialization = 'ok'
        return {'returned_type':type(result).__module__ + '.' + type(result).__qualname__,
                'repeat_equal':equal, 'repeat_identical':result is other, 'pickle_dumps':serialization}
    return finish
'''

_OBJECT_VALUES = _SCALARS + '''
import pickle
def prepare(args, kwargs):
    for item in (*args, *kwargs.values()):
        scalar(item)
''' + _OBJECT_RESULT

# Let pytest reconstruct complex arguments in each snapshot. Never turn their
# repr into code or persist a pickled input. Bind observations to test and order.
_OBJECT_TESTS = _SCALARS + '''
import pickle
def prepare(args, kwargs):
''' + _OBJECT_RESULT + '''
import inspect
signature = inspect.signature(fn)
tuple_options = dict([(p.name,p.default) for p in signature.parameters.values()
                      if p.kind == p.KEYWORD_ONLY and type(p.default) is tuple and p.default][:2])

def boundary_calls(node, args, kwargs):
    # Keep the other arguments from a real, successful call. A tuple default
    # alone cannot tell us how a scalar should be normalized or rejected.
    for name in list(tuple_options):
        if name in kwargs:
            continue
        default = tuple_options.pop(name)
        for label, sample in [('first default item', default[0]), ('None', None), ('0', 0)]:
            if len(events) >= 127:
                raise ValueError('Too many calls for object comparison')
            changed = dict(kwargs, **{name:sample})
            try:
                result = fn(*args, **changed)
            except Exception as exc:
                value = failure(exc)
            else:
                value = ['returned_type', type(result).__module__ + '.' + type(result).__qualname__]
            events.append({'test':node, 'argument':name, 'sample':label, 'value':value})

events = []
@functools.wraps(fn)
def record(*args, **kwargs):
    node = os.environ.get('PYTEST_CURRENT_TEST', '')
    if not node.endswith(' (call)'):
        return fn(*args, **kwargs)
    event = {'test':node[:-7]}
    events.append(event)
    if len(events) > 127:
        raise ValueError('Too many calls for object comparison')
    try:
        result = fn(*args, **kwargs)
    except Exception as exc:
        event['value'] = failure(exc)
        raise
    event['value'] = prepare(args, kwargs)(result, None)
    if tuple_options:
        boundary_calls(event['test'], args, kwargs)
    return result
setattr(target, symbol, record)
'''

_OBJECT_REPORT = '''
if (len(events) > 127 or any('value' not in e or e['test'] not in nodes for e in events)
        or not any(isinstance(e['value'], dict) for e in events)):
    raise ValueError('Expected complete object observations in passing test calls')
rows = [{'id':str(i), 'value':event} for i,event in enumerate(events)]
rows.append({'id':'suite','value':[len(nodes),test_ids]})
print(json.dumps({'observations':rows}))
'''

_DIGITS = '''
import re
setattr(target, symbol, fn)
def variants():
    for key, outcome in list(calls.items()):
        if outcome[0] == 'error':
            continue
        args, kwargs = ast.literal_eval(key)
        for pos, value in (*enumerate(args), *kwargs.items()):
            if type(value) is not str or len(value) > 512:
                continue
            for match in re.finditer('[0-9]+', value):
                # Vary one digit run at a time, retaining the numerical value.
                changed = ''.join(chr(ord(c) + 0xFEE0) for c in match[0])
                changed = value[:match.start()] + changed + value[match.end():]
                if isinstance(pos, int):
                    yield args[:pos] + (changed,) + args[pos+1:], kwargs
                else:
                    yield args, {**kwargs, pos: changed}

for args, named in variants():
    if len(calls) >= min(128, observed_count+32):
        break
    key = ascii((args, named))
    if key in calls:
        continue
    try:
        record(*args, **named)
    except Exception:
        if key not in calls:
            raise
if len(calls) == observed_count:
    raise ValueError('Need a successful string input containing ASCII digits and room for a new probe')
'''

_OPTIONS = '''
import inspect
setattr(target, symbol, fn)
params = inspect.signature(fn).parameters
options, failures, controls = {}, [], []
for key, outcome in list(calls.items()):
    args, named = ast.literal_eval(key)
    if outcome[0] == 'error':
        failures.append((args, named))
    elif not named and len(args)==1 and type(args[0]) is str and len(args[0])<=256:
        controls.append(args[0])
    for name, value in named.items():
        if name not in params or params[name].kind != inspect.Parameter.KEYWORD_ONLY:
            continue
        if type(value) is bool or (type(value) is int and 0 < value <= 1000):
            options.setdefault(name, True if type(value) is bool else 0)

def combined_fields():
    # Relative to a passing value, combine two single-field failures at
    # distinct positions. Keep the triggering boolean option unchanged.
    for control in controls[:4]:
        for sep in dict.fromkeys(c for c in control if c in '-.,:|;'):
            fields = control.split(sep)
            if not 2 <= len(fields) <= 12 or not all(fields):
                continue
            edits = []
            for args, named in failures:
                if len(args)!=1 or type(args[0]) is not str or len(args[0])>256:
                    continue
                parts = args[0].split(sep)
                if len(parts)!=len(fields):
                    continue
                diff = [i for i, part in enumerate(parts) if part!=fields[i]]
                if len(diff)==1:
                    edits.append((diff[0], parts[diff[0]], named))
            for i, value, opts in edits:
                if len(opts)!=1 or not any(opts.get(k) is True for k in options):
                    continue
                for j, other, other_opts in edits:
                    if i!=j and not other_opts:
                        merged = fields.copy()
                        merged[i], merged[j] = value, other
                        yield (sep.join(merged),), opts

def option_variants():
    import itertools
    yield from itertools.islice(combined_fields(), 6)
    # A manually quoted error and repr(value) look alike on ordinary inputs.
    # Keep one witness for each distinct error pattern, within the same cap.
    patterns = set()
    for args, named in failures:
        if not options or len(patterns) == 3:
            break
        if len(args) != 1 or type(args[0]) is not str or not 1 <= len(args[0]) <= 256:
            continue
        message = calls[ascii((args, named))][2]
        prefix, quoted, suffix = message.partition(repr(args[0]))
        pattern = (prefix, suffix.partition(':')[0])
        if quoted and pattern not in patterns:
            patterns.add(pattern)
            yield (args[0] + "'",), named
    for args, named in failures:
        for name, value in list(options.items())[:3]:
            if name not in named:
                yield args, {**named, name:value}

for args, changed in option_variants():
    if len(calls) >= min(128, observed_count+32):
        break
    key = ascii((args, changed))
    if key in calls:
        continue
    try:
        record(*args, **changed)
    except Exception:
        if key not in calls:
            raise
if len(calls) == observed_count:
    raise ValueError('Need failing test inputs and omitted boolean or positive integer keyword-only options')
'''

_VARARGS = '''
import inspect
setattr(target, symbol, fn)
signature = inspect.signature(fn)
params = list(signature.parameters.values())
fixed = next((i for i, p in enumerate(params) if p.kind == p.VAR_POSITIONAL), None)
if fixed is None:
    raise ValueError('Expected a function with *args')

# Vary the tail only. Reparse each call so inputs never share mutable state.
examples = {}
for key in calls:
    args, kwargs = ast.literal_eval(key)
    for value in args[fixed:]:
        examples.setdefault(ascii(value), (args[:fixed], kwargs))
    if len(examples) >= 2:
        break
if len(examples) < 2:
    raise ValueError('Need two distinct observed variadic values')
a, b = list(examples)[:2]
prefix, kwargs = examples[a]
for tail in ((), (a, b), (b, a)):
    key = ascii((prefix + tuple(ast.literal_eval(v) for v in tail), kwargs))
    if key in calls:
        continue
    args, named = ast.literal_eval(key)
    signature.bind(*args, **named)
    try:
        record(*args, **named)
    except Exception:
        if key not in calls:
            raise
'''

_PYTEST = SERIAL_MARKERS + '''
os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] = '1'
os.environ.pop('PYTEST_ADDOPTS', None)
import pytest
class Passed(SerialMarkers):
    nodes = []
    def pytest_runtest_logreport(self, report):
        if report.skipped or hasattr(report, 'wasxfail'):
            raise ValueError('Skipped or expected failure in selection')
        if report.when == 'call' and report.passed:
            self.nodes.append(report.nodeid)
passed = Passed()
with contextlib.redirect_stdout(sys.stderr):
    code = pytest.main(['-q','-p','no:cacheprovider','--rootdir',os.getcwd(),
                        '--confcutdir',os.getcwd(),'-o','addopts=', *selectors], plugins=[passed])
if code or not passed.nodes:
    raise ValueError('Original tests did not pass')
nodes = passed.nodes
'''

_UNITTEST = '''
suite = unittest.TestSuite()
for selector in selectors:
    filename, *names = selector.split('::')
    test = Path(filename)
    sys.path.insert(0, str(test.parent))
    loaded = importlib.import_module(test.stem)
    if Path(loaded.__file__).resolve() != test.resolve():
        raise ValueError('Ambiguous test module')
    loader = unittest.defaultTestLoader
    suite.addTests(loader.loadTestsFromName('.'.join(names), loaded) if names else loader.loadTestsFromModule(loaded))
nodes = []
class Passed(unittest.TextTestResult):
    def addSuccess(self, test):
        nodes.append(test.id())
        super().addSuccess(test)
with contextlib.redirect_stdout(sys.stderr):
    result = unittest.TextTestRunner(resultclass=Passed).run(suite)
if not nodes or len(nodes) != result.testsRun or not result.wasSuccessful() or result.skipped or result.expectedFailures:
    raise ValueError('Original tests did not pass')
'''

_TEST_IDS = '''
import hashlib
test_ids = hashlib.sha256(json.dumps(sorted(nodes)).encode()).hexdigest()
'''

_REPLAY = '''
rows = []
for i, key in enumerate(inputs):
    args, kwargs = ast.literal_eval(key)
    finish = prepare(args, kwargs)
    try:
        result = fn(*args, **kwargs)
    except Exception as exc:
        value = finish(None, failure(exc))
    else:
        value = finish(result, None)
    rows.append({'id':str(i), 'value':value})
print(json.dumps({'observations':rows}))
'''


def capture_header(relative, symbol):
    parts = list(Path(relative).with_suffix('').parts)
    root = parts.pop(0) if parts[0] in ('src', 'Lib') else '.'
    if parts and parts[-1] == '__init__':
        parts.pop()
    if not relative.endswith('.py') or not parts or not all(x.isidentifier() for x in [*parts, symbol]):
        raise ValueError('Select a module-level Python function')
    module = '.'.join(parts)
    return f'root,module,path,symbol = {ascii((root, module, relative, symbol))}\n'


_REPEAT_METHOD = _SCALARS + '''
import copy, hashlib, inspect, types
original = vars(fn)[method]
if (not inspect.isfunction(original) or inspect.iscoroutinefunction(original)
        or inspect.isgeneratorfunction(original) or inspect.isasyncgenfunction(original)
        or Path(original.__code__.co_filename).resolve() != Path(path).resolve()
        or original.__qualname__ != symbol + '.' + method):
    raise ValueError('Expected a plain instance method on the selected class')

def storage(obj):
    # Read storage only, never evaluate a user property or serialize a project object.
    fields = {}
    for cls in type(obj).__mro__:
        for name, member in vars(cls).items():
            if name == '__dict__' and type(member) is types.GetSetDescriptorType:
                stored = member.__get__(obj)
                if len(stored) > 128 or any(type(k) is not str or k in fields for k in stored):
                    raise ValueError('Unsupported receiver storage')
                fields.update(stored)
            elif type(member) is types.MemberDescriptorType:
                try:
                    if name in fields:
                        raise ValueError('Ambiguous receiver slot')
                    fields[name] = member.__get__(obj)
                except AttributeError:
                    pass
    if len(fields) > 128:
        raise ValueError('Unsupported receiver storage')
    return fields

def state(obj, mutable=None):
    fields = storage(obj)
    remaining, chars = 512, 65536
    containers, scalars, partial = {}, {}, set()
    def snapshot(value, depth=0):
        nonlocal remaining, chars
        remaining -= 1
        if type(value) in (str, bytes):
            chars -= len(value)
        if depth > 12 or remaining < 0 or chars < 0:
            raise ValueError('Receiver state exceeds capture budget')
        kind = type(value)
        if kind in (str, bytes, int, bool, float, type(None)):
            return scalar(value)
        if kind not in (list, tuple, dict, set, frozenset):
            if (type(kind) is type and kind.__base__ is object and kind.__module__ == module
                    and vars(target).get(kind.__name__) is kind):
                # Only plain records in the selected source module. No properties or repr.
                if mutable is not None:
                    mutable.add(id(value))
                record = storage(value)
                return ['record', kind.__qualname__, {k:snapshot(v,depth+1) for k,v in sorted(record.items())}]
            partial.add(name)
            return None
        if mutable is not None and kind in (list, dict, set):
            mutable.add(id(value))
        if kind is dict:
            items = [[snapshot(k,depth+1), snapshot(v,depth+1)] for k,v in value.items()]
        else:
            items = [snapshot(v,depth+1) for v in value]
            if kind in (set, frozenset):
                items.sort(key=json.dumps)
        return [kind.__name__, items]

    for name, value in fields.items():
        if type(value) in (list, tuple, dict, set, frozenset):
            containers[name] = fingerprint(snapshot(value))
        elif type(value) in (str, bytes, int, bool, float, type(None)):
            scalars[name] = snapshot(value)
    return scalars, containers, sorted(partial)

def fingerprint(fields):
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()

def field_hashes(sample):
    scalars, containers, partial = sample
    return {**{k:fingerprint(['scalar',v]) for k,v in scalars.items()},
            **{k:fingerprint(['container',v,k in partial]) for k,v in containers.items()}}

rows = []
states = []
raised = []
capture_failed = False
busy = False
successful = 0
@functools.wraps(original)
def observe(obj, *args, **kwargs):
    global busy, successful, capture_failed
    if busy or (successful >= 8 and len(raised) >= 8):
        return original(obj, *args, **kwargs)
    busy = True
    try:
        try:
            result = original(obj, *args, **kwargs)
        except Exception as exc:
            # The original selected test may only check a prefix. Do not retry a failed call.
            if len(raised) < 8:
                try:
                    states.append({'id':'state_raised'+str(len(raised)),
                                   'value':{'exception':field_hashes(state(obj))}})
                    event = failure(exc)
                    message = event[2]
                    if len(message) > 200:
                        event[2] = {'prefix':message[:200], 'sha256':hashlib.sha256(message.encode()).hexdigest()}
                    raised.append({'id':'raised'+str(len(raised)), 'value':event})
                except Exception:
                    capture_failed = True
            raise
        if successful >= 8:
            return result
        # Even if pytest catches a capture error, a partial trace cannot pass.
        successful += 1
        for item in (*args, *kwargs.values()):
            scalar(item)
        first = scalar(result)
        original_ids, copy_ids = set(), set()
        before = state(obj, original_ids)
        clone = copy.deepcopy(obj)
        if (clone is obj or type(clone) is not type(obj) or state(clone, copy_ids) != before
                or not original_ids.isdisjoint(copy_ids)):
            raise ValueError('Cannot isolate the repeated call')
        try:
            again = original(clone, *args, **kwargs)
        except Exception as exc:
            repeated = failure(exc)
        else:
            repeated = ['return', scalar(again)]
        after = state(clone)
        if state(obj) != before:
            raise ValueError('Repeated call modified the original receiver')
        def changed(left, right):
            return sorted(k for k in left.keys() | right.keys() if left.get(k) != right.get(k))
        value = {'args_kwargs':ascii((args, kwargs)), 'first':first, 'repeat':repeated,
                 'changed_scalar_fields':changed(before[0], after[0])}
        if before[1] or after[1]:
            value['changed_container_fields'] = changed(before[1], after[1])
        if before[2] or after[2]:
            value['partial_container_fields'] = sorted(set(before[2]) | set(after[2]))
        if len(json.dumps(value)) > 1200:
            raise ValueError('Repeated call exceeds the evidence budget')
        states.append({'id':'state'+str(len(rows)), 'value':{
            'first':field_hashes(before), 'repeat':field_hashes(after)}})
        rows.append({'id':'repeat'+str(len(rows)), 'value':value})
        return result
    finally:
        busy = False
setattr(fn, method, observe)
'''

_REPEAT_REPORT = '''
if capture_failed or not rows or successful != len(rows) or vars(fn).get(method) is not observe:
    raise ValueError('No stable repeated method observations')
print(json.dumps({'observations':rows + states + raised + [{'id':'suite','value':test_ids}]}))
'''


def summarize_repeat_fields(before, after):
    """Drop individual hashes before retaining receipts or returning passing controls."""
    from hashlib import sha256
    details = {}
    for name in before.keys() | after.keys():
        if not name.startswith('state'):
            continue
        samples = [result[name] for result in (before, after) if name in result]
        phases = ('exception',) if name.startswith('state_raised') else ('first', 'repeat')
        if not all(isinstance(sample, dict) and set(sample) == set(phases)
                   and all(isinstance(values, dict) for values in sample.values()) for sample in samples):
            raise ValueError('Invalid receiver field snapshot')
        if len(samples) == 2:
            for phase in phases:
                expected, observed = before[name][phase], after[name][phase]
                fields = sorted(k for k in expected.keys() | observed.keys() if expected.get(k) != observed.get(k))
                if fields:
                    item = details.setdefault(name, {})
                    item.setdefault('mismatched_fields', {})[phase] = [k[:100] for k in fields[:8]]
                    if len(fields) > 8:
                        item.setdefault('omitted_fields', {})[phase] = len(fields)-8
        for result in (before, after):
            if name in result:
                result[name] = [sha256(_json(result[name][phase]).encode()).hexdigest() for phase in phases]
    return details


def repeat_check(relative, symbol, executable, selectors):
    owner, _, method = symbol.rpartition('.')
    if not owner.isidentifier() or not method.isidentifier() or method.startswith('__'):
        raise ValueError('Use --probe-repeat with a plain Class.method')
    setup = capture_header(relative, owner) + f'method = {method!r}\n' + _IMPORT
    return {'id':'repeat', 'tool':'verify_behavior', 'arguments':{
        'command':[executable, '-I', '-B', '{probe}'],
        'probe_source':setup + _REPEAT_METHOD + f'selectors = {ascii(selectors)}\n' + _PYTEST + _TEST_IDS + _REPEAT_REPORT}}


def factory_check(relative, symbol, executable, selectors):
    setup = capture_header(relative, symbol) + 'capture_state = False\n' + _IMPORT
    tests = f'selectors = {ascii(selectors)}\n' + _PYTEST + _TEST_IDS
    return {'id':'calls', 'tool':'verify_behavior', 'arguments':{
        'command':[executable, '-I', '-B', '{probe}'],
        'probe_source':setup + _OBJECT_TESTS + tests + _OBJECT_REPORT}}


def capture_tests(engine, destination, *, path, symbol, python, selectors, runner, capture_state=False,
                  probe_varargs=False, probe_digits=False, auto_tests=False, probe_objects=False, probe_options=False):
    if probe_options and (capture_state or probe_varargs or probe_digits or probe_objects):
        raise ValueError('Option probes require a standalone capture')
    if probe_objects and (capture_state or probe_varargs or probe_digits):
        raise ValueError('Object probes require a standalone capture')
    if probe_digits and (capture_state or probe_varargs):
        raise ValueError('Digit acceptance probes cannot be combined with state or varargs capture')
    if Path(destination).exists():
        raise ValueError('Use a new output path; existing plans are never overwritten')
    relative, _ = engine.workspace.require_readable(path)
    if auto_tests:
        from .pytest_discovery import discover
        if runner != 'pytest' or selectors is not None:
            raise ValueError('Automatic capture requires pytest without explicit selectors')
        selected_head, selectors = discover(engine.workspace, relative, symbol)
    executable, selectors, _ = _parameters(engine, python, selectors, None, 20)
    setup = capture_header(relative, symbol) + f'capture_state = {bool(capture_state)}\n' + _IMPORT
    tests = f'selectors = {ascii(selectors)}\n' + {'pytest': _PYTEST, 'unittest': _UNITTEST}[runner] + _TEST_IDS
    values = _OBJECT_VALUES if probe_objects else _DIGIT_VALUES if probe_digits or probe_options else _VALUES
    discovery = setup + values + _RECORD + tests + 'observed_count = len(calls)\n'
    if probe_varargs:
        discovery += _VARARGS
    if probe_digits:
        discovery += _DIGITS
    if probe_options:
        discovery += _OPTIONS
    discovery += '''
if not calls or attempted != recorded:
    raise ValueError('No complete target call trace; narrow selection to supported inputs and outputs')
print(json.dumps({'observations':[{'id':'trace','value':[len(nodes),test_ids,observed_count,list(calls.items())]}]}))
'''
    command = [executable, '-I', '-B']
    def probe(script):
        return {'id':'calls', 'tool':'verify_behavior', 'arguments':{
            'command':[*command, '{probe}'], 'probe_source':script}}

    with TemporaryDirectory() as temp:
        template = Path(temp)/'checks.json'
        in_test = auto_tests and probe_objects
        check = factory_check(relative, symbol, executable, selectors) if in_test else probe(discovery)
        template.write_text(_json({'version':1, 'checks':[check]}), encoding='utf8')
        head, observed = preflight_baselines(engine, load_check_plan(engine, template))['calls']
        if auto_tests and head != selected_head:
            raise ValueError('HEAD changed between test selection and capture')
        if in_test:
            expected = observed
            count, test_ids = expected['suite']
            observed_count = len(expected) - 1
        else:
            count, test_ids, observed_count, pairs = observed['trace']
            inputs = [key for key, _ in pairs]
            expected = {str(i): value for i, (_, value) in enumerate(pairs)}
            if probe_objects and not any(isinstance(v, dict) and 'repeat_equal' in v for v in expected.values()):
                raise ValueError('Object probes need at least one successful return')
            check = probe(setup + values + f'inputs = {ascii(inputs)}\n' + _REPLAY)
        original = setup + tests + f'if test_ids != {test_ids!r}: raise ValueError("Executed test IDs changed")\n'
        checks = [{'id':'original-tests', 'tool':'verify_build', 'arguments':{'command':[*command,'-c',original]}},
                  check]
        template.write_text(_json({'version':1, 'checks':checks}), encoding='utf8')
        result = capture_baseline(engine, template, destination, observed_calls=(head, expected))
    return {**result, 'tests':count, 'selectors':selectors, 'symbol':symbol, 'path':relative,
            'test_ids_sha256':test_ids, 'observed_calls':observed_count,
            **({'replay':'pytest_call_phase_in_test_order'} if in_test else {}),
            'added_vararg_calls':len(pairs)-observed_count if probe_varargs else 0,
            **({'added_option_calls':len(pairs)-observed_count, 'comparison':'scalar_or_type_or_exception'} if probe_options else {}),
            **({'comparison':'return_type_repeat_equality_identity_pickle_dumps'} if probe_objects else {}),
            **({'added_digit_calls':len(pairs)-observed_count, 'comparison':'scalar_or_type_or_exception'} if probe_digits else {})}

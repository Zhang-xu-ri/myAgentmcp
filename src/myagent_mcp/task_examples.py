"""Compile explicit task examples into existing host-bound requirement checks."""
import json
import os
import re
from hashlib import sha256
from pathlib import Path

from .call_capture import _IMPORT
from .repair_checks import _unique_object
from .requirement_checks import MAX_REQUIREMENT_CHECKS, compile_checks
from .task_requirements import resolve_requirement_checks


def example_plan(engine, python, path, symbol, *, probe_order=False, selectors=None, auto_tests=False,
                 reference_plan=None, preserve_exceptions=False, probe_objects=False, probe_options=False,
                 mypy=None, mypy_args=None, probe_repeat=False):
    """Keep the generated host plan available for candidate revalidation."""
    relative, _ = engine.workspace.require_readable(path.replace('\\', '/'))
    if not Path(python).is_absolute():
        raise ValueError('Use an absolute --test-python path outside the workspace')
    if mypy_args and mypy is None:
        raise ValueError('Use --mypy-arg with --mypy')
    if mypy is not None:
        tool = Path(mypy)
        if (not tool.is_absolute() or not tool.is_file() or tool.resolve().is_relative_to(engine.workspace_root)
                or tool.name.lower() not in ('mypy', 'mypy.exe')):
            raise ValueError('Use an absolute external mypy executable')
        # Do not let help/version or another input selector pass without checking the target.
        for flag in mypy_args or ():
            if not re.fullmatch(r'--(?:strict|no-native-parser|platform=[A-Za-z0-9_-]+|python-version=3\.\d+)', flag):
                raise ValueError('Use --mypy-arg=--strict, --no-native-parser, --platform=NAME or --python-version=3.X')
        if not relative.endswith('.py'):
            raise ValueError('Use --mypy with a Python target')
    if preserve_exceptions and not (auto_tests or selectors):
        raise ValueError('Exception comparison needs selected tests')
    if probe_repeat and (not (selectors or auto_tests) or reference_plan or probe_objects or probe_options or probe_order):
        raise ValueError('Repeat probes require selected Python tests and no other reference probes')
    if probe_objects and (not auto_tests or reference_plan is not None):
        raise ValueError('Use --probe-objects with --auto-tests and no separate reference plan')
    if probe_options and (not auto_tests or reference_plan is not None or probe_objects or selectors is not None):
        raise ValueError('Option probes need automatic tests without other reference probes')
    if '.' in symbol and (probe_options or probe_objects or probe_order):
        raise ValueError('Standalone argument probes cannot reconstruct a method receiver. Use original project tests.')
    arguments = {'path': relative, 'python': python, 'symbol': symbol, 'chinese_examples': True}
    if probe_order:
        arguments['probe_order'] = True
    plan = {'version':1, 'checks':[{'id':'examples','tool':'task_examples','arguments':arguments}]}
    pinned = None
    if auto_tests:
        from .pytest_discovery import discover, declared_plugins
        if selectors is not None:
            raise ValueError('Choose automatic or explicit test selection')
        head, selectors = discover(engine.workspace, relative, symbol)
        pinned = {'path':relative, 'symbol':symbol, 'head':head}
    elif selectors and relative.endswith('.py') and '.' in symbol and all(p.isidentifier() for p in symbol.split('.')):
        # Tests construct the receiver. Require actual execution of the qualified method.
        from .contract_verification import _git
        pinned = {'path':relative, 'symbol':symbol,
                  'head':_git(engine.workspace, 'rev-parse', '--verify', 'HEAD').decode().strip()}
    if pinned:
        task = engine.task_requirements
        if task and not probe_order and not any(
                c['quote'].startswith(('check:', '输入')) or _input_rule(c['quote']) for c in task.clauses):
            task.fresh()
            plan = {'version': 1, 'checks': [],
                    'allowed_function_bodies': [{'path': relative, 'symbol': symbol}]}
    if selectors is not None:
        from .test_verification import _parameters
        executable, selected, _ = _parameters(engine, python, selectors, None, 20)
        plan['checks'].append({'id':'original-tests', 'tool':'verify_tests', 'arguments':{
            'python':executable, 'test_selectors':selected, 'mode':'compatibility'}})
        if preserve_exceptions:
            plan['checks'][-1]['arguments']['check_exceptions'] = True
        if pinned:
            from .pytest_discovery import raises_not_implemented
            tests = plan['checks'][-1]['arguments']
            tests['auto_target'] = pinned
            if raises_not_implemented(engine.workspace, pinned['head'], relative, symbol):
                if probe_objects or probe_options or probe_repeat:
                    raise ValueError('Reference comparison needs a working HEAD. Capture a trusted older version with --reference-plan instead.')
                tests['mode'] = 'repair'
        plugins = declared_plugins(engine.workspace, head) if auto_tests else []
        if plugins:
            tests['pytest_args'] = plugins
        if probe_repeat:
            from .call_capture import repeat_check
            plan['checks'].append(repeat_check(relative, symbol, executable, [*plugins, *selected]))
        if auto_tests:
            if probe_objects:
                from .call_capture import factory_check
                plan['checks'].append(factory_check(relative, symbol, executable, selected))
            if probe_options:
                from tempfile import TemporaryDirectory
                from .call_capture import capture_tests
                from .contract_verification import _storage
                from .repair_checks import _read
                with TemporaryDirectory(dir=_storage(engine, 'probe-temporary').parent) as temp:
                    destination = Path(temp)/'reference.json'
                    result = capture_tests(engine, destination, path=relative, symbol=symbol, python=executable,
                                           selectors=selected, runner='pytest', probe_options=True)
                    raw = _read(destination)
                    if result['baseline_commit'] != head or sha256(raw).hexdigest() != result['sha256']:
                        raise ValueError('HEAD or option probe plan changed during capture')
                    # The original tests already run via verify_tests with the same frozen selectors.
                    original, calls = json.loads(raw)['checks']
                    if original['id'] != 'original-tests' or calls['id'] != 'calls':
                        raise ValueError('Unexpected captured option checks')
                    plan['checks'].append(calls)
    if reference_plan is not None:
        from .repair_checks import _read, load_check_plan
        reference = Path(reference_plan).resolve()
        if reference.is_relative_to(engine.workspace_root):
            raise ValueError('Keep trusted reference plans outside the workspace')
        validated = load_check_plan(engine, reference)
        raw = _read(reference)
        if sha256(raw).hexdigest() != validated['binding']['sha256']:
            raise ValueError('Reference plan changed during preparation')
        document = json.loads(raw.decode('utf-8-sig'), object_pairs_hook=_unique_object)
        scope = [{'path':relative, 'symbol':symbol}]
        if document.get('allowed_function_bodies', scope) != scope:
            raise ValueError('Reference plan targets a different function')
        rows = document['checks']
        captured_tests = [(row['tool'],row['id']) for row in rows] == [
            ('verify_build','original-tests'), ('verify_behavior','calls')]
        if captured_tests:
            from .call_capture import capture_header
            header = capture_header(relative, symbol)
            command = rows[0]['arguments']['command']
            if (command[1:4] != ['-I','-B','-c'] or len(command) != 5 or not command[4].startswith(header)
                    or not rows[1]['arguments']['probe_source'].startswith(header)):
                raise ValueError('Captured tests must match the selected Python function')
            rows[0]['id'] = 'reference-tests'
        for row in rows:
            args = row['arguments']
            captured = row['tool'] == 'verify_behavior' and args.get('expected_current') and not args.get('expected_changes')
            if (not (captured or (captured_tests and row is rows[0]))
                    or Path(args['command'][0]).resolve() != Path(python).resolve()):
                raise ValueError('Use captured verify_behavior checks with the same Python interpreter')
            plan['checks'].append(row)
    if mypy is not None:
        command = [str(tool.resolve()), *(mypy_args or ()), '--no-incremental', '--cache-dir=' + os.devnull, './' + relative]
        plan['checks'].append({'id':'mypy', 'tool':'verify_build', 'arguments':{'command':command}})
    if len(plan['checks']) > 4:
        raise ValueError('Combined plan exceeds four checks')
    return save_plan(engine, plan, 'task-examples')


def save_plan(engine, plan, prefix):
    from .contract_verification import _storage
    from .repair_checks import _read
    payload = json.dumps(plan, ensure_ascii=False, sort_keys=True).encode('utf8')
    destination = _storage(engine, prefix + '-' + sha256(payload).hexdigest() + '.json')
    try:
        with destination.open('xb') as handle:
            handle.write(payload)
    except FileExistsError:
        if _read(destination) != payload:
            raise ValueError('Generated task example plan changed')
    return str(destination)


def _value(text):
    for name, value in (('空列表', []), ('空数组', []), ('空字符串', ''), ('空字典', {})):
        if text.startswith(name):
            return value, text[len(name):].strip()
    value, end = json.JSONDecoder(object_pairs_hook=_unique_object).raw_decode(text)
    return value, text[end:].strip()


_KEEP_INPUT = r'(?:不要修改输入|不得修改输入|不修改输入|输入保持不变|原输入保持不变)'


def _input_rule(text):
    return _rule(text, _KEEP_INPUT + r'(?:[，,]\s*(?:并且|同时|任何[^，,]*都应)[^，,]+)?')


def _rule(text, pattern):
    # Only an unconditional instruction at a sentence boundary. Never use a
    # quoted example or the postcondition on one example as a global rule.
    if text.startswith('check:') or (text.startswith('输入') and not re.match(_KEEP_INPUT, text)):
        return False
    # Mask quoted spans before splitting prose. Conditional exceptions must
    # not silently become unconditional checks on every example.
    unquoted = re.sub(r'“[^”]*”|「[^」]*」|`[^`]*`|"[^"]*"', '…', text)
    for sentence in re.split(r'[。；]', unquoted):
        if re.search(r'除非|例外|否则|但是|只在|如果|仅当|除了', sentence):
            continue
        if re.fullmatch(pattern, sentence.strip()):
            return True
    return False


def _order_examples(clauses, originals):
    rule = next((c for c in clauses if _rule(c['quote'], r'按首次出现(?:的)?顺序去重')), None)
    if not rule:
        raise ValueError('Order probes require an explicit sentence: 按首次出现顺序去重。')
    seeds = {}
    seen = set()
    for source, case in originals:
        args = case.get('args', [])
        if len(args) != 1 or case.get('kwargs') or not isinstance(args[0], list):
            raise ValueError(f'{source}: order probes require one list argument')
        values = args[0]
        seen.add(json.dumps(values))
        if 'raises' in case:
            continue
        if not values:
            if case['returns'] != []:
                raise ValueError(f'{source}: expected empty list for stable deduplication')
            continue
        kind = type(values[0])
        if kind not in (int, str) or any(type(v) is not kind for v in values):
            raise ValueError(f'{source}: order probes require homogeneous integer or string lists')
        unique = list(dict.fromkeys(values))
        if json.dumps(unique) != json.dumps(case['returns']):
            raise ValueError(f'{source}: example conflicts with plain stable deduplication')
        if len(unique) >= 2:
            seeds.setdefault(kind, (source, unique[:3]))
    derived = {}
    for source, items in seeds.values():
        for suffix, order in [('reverse', items[::-1]), ('forward', items)]:
            values = order + [order[0]]
            if json.dumps(values) in seen:
                continue
            derived[f'{source}.{suffix}'] = {'source':source, 'rule':rule['claim_id'],
                                             'args':[values], 'returns':order}
    if not derived:
        raise ValueError('Need at least two distinct example values and an untested order probe')
    return derived


def chinese_case(text):
    """One positional argument; consume the entire clause, including any postcondition."""
    text = text.removesuffix('。').strip()
    supplied, rest = _value(re.sub(r'^输入\s*(?:为|[:：])?\s*', '', text, count=1))
    match = re.match(r'^(?:时\s*)?[,，]\s*(?:应当|应该|应|必须)?(返回|抛出)\s*[:：]?\s*', rest)
    if not match:
        raise ValueError('Expected 输入 <value>，返回 <value> or 输入 <value>，抛出 <exception>')
    case = {'args':[supplied]}
    rest = rest[match.end():]
    if match[1] == '返回':
        case['returns'], rest = _value(rest)
    else:
        name = re.match(r'[\w.]+', rest)
        if not name:
            raise ValueError('Missing exception type')
        exception = name[0]
        if '.' not in exception:
            import builtins
            cls = getattr(builtins, exception, None)
            if not isinstance(cls, type) or not issubclass(cls, Exception):
                raise ValueError('Use a fully qualified name for project exceptions')
            exception = 'builtins.' + exception
        case['raises'] = exception
        rest = rest[name.end():].strip()
    if rest:
        if not re.fullmatch(r'[,，]\s*' + _KEEP_INPUT, rest):
            raise ValueError('Unsupported condition after the expected result')
        case['unchanged'] = True
    return case


_RUN = '''
import copy, inspect, functools
signature = inspect.signature(fn)

def matches(value, expected):
    if type(value) is not type(expected):
        return False
    if type(value) is list:
        return len(value) == len(expected) and all(matches(x, y) for x, y in zip(value, expected))
    if type(value) is dict:
        return (all(type(k) is str for k in value) and value.keys() == expected.keys()
                and all(matches(value[k], v) for k, v in expected.items()))
    return value == expected

@functools.lru_cache(maxsize=None)
def check_example(index):
    case = cases[index]
    args, kwargs = case.get('args', []), case.get('kwargs', {})
    signature.bind(*args, **kwargs)
    if case.get('unchanged'):
        before = copy.deepcopy([args, kwargs])
    try:
        result = fn(*args, **kwargs)
    except Exception as exc:
        ok = case.get('raises') == type(exc).__module__ + '.' + type(exc).__qualname__
    else:
        ok = 'returns' in case and matches(result, case['returns'])
    preserved = not case.get('unchanged') or matches([args, kwargs], before)
    return ok, preserved
'''


def task_example_arguments(engine, options):
    from .build_verification import build_command
    task = engine.task_requirements
    chinese = options.get('chinese_examples', False)
    order = options.get('probe_order', False)
    if type(order) is not bool or (order and not chinese):
        raise ValueError('probe_order requires chinese_examples=true')
    if not task or type(chinese) is not bool or set(options) - {'chinese_examples','probe_order'} != {'path','symbol','python','timeout_seconds'}:
        raise ValueError('task_examples needs a task file, path, symbol and python')
    task.fresh()
    path, _ = engine.workspace.require_readable(options['path'])
    symbol = options['symbol']
    parts = list(Path(path).with_suffix('').parts)
    root = parts.pop(0) if parts[0] in ('src', 'Lib') else '.'
    if parts and parts[-1] == '__init__':
        parts.pop()
    if not path.endswith('.py') or not parts or not all(isinstance(s, str) and s.isidentifier() for s in [*parts,symbol]):
        raise ValueError('task_examples requires a module-level Python function')
    command = build_command(engine, [options['python'], '-I', '-B', '{probe}'])
    originals = []
    rules = [c for c in task.clauses if chinese and _input_rule(c['quote'])]
    rule = rules[0] if rules else None
    for clause in task.clauses:
        text = clause['quote']
        if clause in rules:
            continue
        if not text.startswith('check:') and not (chinese and text.startswith('输入')):
            continue
        try:
            case = json.loads(text[6:], object_pairs_hook=_unique_object) if text.startswith('check:') else chinese_case(text)
            if (not isinstance(case, dict) or set(case) - {'args','kwargs','returns','raises','unchanged'}
                    or ('returns' in case) == ('raises' in case)
                    or not isinstance(case.get('args', []), list) or not isinstance(case.get('kwargs', {}), dict)
                    or type(case.get('unchanged', False)) is not bool):
                raise ValueError('Use JSON args/kwargs, either returns or raises, and optional unchanged')
            if 'raises' in case:
                name = case['raises']
                if not isinstance(name, str) or '.' not in name or not all(s.isidentifier() for s in name.split('.')):
                    raise ValueError('raises must be a fully qualified exception type')
            json.dumps(case, allow_nan=False)
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"Invalid task example on line {clause['line']}: {exc}") from exc
        originals.append((clause['claim_id'], case))
    if not originals:
        raise ValueError('task_examples needs an explicit example: - 输入 [1]，返回 [1]。' if chinese else
                         'task_examples needs at least one explicit - check: JSON task clause')
    derived = _order_examples(task.clauses, originals) if order else {}
    cases, checks = [], []
    extra = [(key, {'args':v['args'], 'returns':v['returns']}) for key, v in derived.items()]
    for key, case in originals + extra:
        call = f'check_example({len(cases)})'
        checks.append({'id':key, 'requirement_id':derived[key]['rule'] if key in derived else key,
                       'expression': f'{call}[0]' if rule else f'all({call})'})
        if rule:
            if case.get('unchanged') is False:
                raise ValueError(f'Conflicting input preservation for {key}')
            case['unchanged'] = True
            checks.append({'id': key + '.unchanged', 'requirement_id': rule['claim_id'],
                           'expression': f'{call}[1]'})
        cases.append(case)
    if rule and len(checks) > MAX_REQUIREMENT_CHECKS:
        raise ValueError(f'Global input preservation requires two checks per example; use at most {MAX_REQUIREMENT_CHECKS // 2} examples')
    setup = (f'root,module,path,symbol = {ascii((root, ".".join(parts), path, symbol))}\n' + _IMPORT
             + f'cases = json.loads({json.dumps(cases)!r})\n' + _RUN)
    expanded, _ = resolve_requirement_checks(checks, task)
    compile_checks(command, '.py', setup, expanded)
    return {'mode':'requirements', 'command':command, 'probe_source':setup, 'checks':checks,
            'probe_suffix':'.py', 'timeout_seconds':options['timeout_seconds']}, derived

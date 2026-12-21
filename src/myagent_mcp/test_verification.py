"""Run original pytest assertions against HEAD and current production snapshots."""
from __future__ import annotations

import json
import math
import os
from collections import Counter
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import uuid

from myagent.errors import PolicyError
from myagent.path_classification import is_test_path
from .pytest_examples import RUNNER_SUPPORT, SERIAL_MARKERS
from .test_execution_witness import RUNNER_WITNESS, changed_targets, execution_report, compare_input_states
from .pickle_state import RUNNER_PICKLE_STATE, compare_state_checks
from .exception_checks import RUNNER_EXCEPTIONS, compare_exceptions
from .restore_contract import RUNNER_RESTORE, restore_report, restore_rules
from .mapping_checks import RUNNER_MAPPING, mapping_report, mapping_target
from .contract_verification import (_file_hashes, _git, _hash, _head_snapshot, _json, _public,
                                    _run, _snapshot, _stage_proposal, _storage, _validate_edits,
                                    _history_environment_hash, _retain_candidate_failures)

RECEIPT = 'test-verification.json'
MAX_TESTS = 512
MAX_NODE_CHARS = 600
MAX_COLLECTED_NODE_CHARS = 4096
_CONFIGS = {'conftest.py', 'pytest.ini', 'pyproject.toml', 'setup.cfg', 'tox.ini'}
_RUNNER = '''import contextlib, hashlib, json, math, os, sys
''' + RUNNER_SUPPORT + SERIAL_MARKERS + '''
os.environ.pop('PYTEST_ADDOPTS', None)
os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] = '1'
# Keep generated Hypothesis data outside the immutable source tree. The runner
# lives in a disposable staging directory; HEAD and candidate must not share it.
os.environ.setdefault('HYPOTHESIS_STORAGE_DIRECTORY',
                      os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hypothesis-' + sys.argv[4]))
sys.path.insert(0, os.getcwd())
import pytest
''' + RUNNER_WITNESS + RUNNER_PICKLE_STATE + RUNNER_EXCEPTIONS + RUNNER_RESTORE + RUNNER_MAPPING + '''
class Results(SerialMarkers):
    def __init__(self): self.rows = {}; self.collected = []; self.failure_samples = {}; self.examples = {}; self.exclusions = {}; self.test_lines = {}
    def pytest_runtest_makereport(self, item, call):
        if call.when != 'call' or call.excinfo is None or len(self.test_lines) >= 8:
            return
        # unittest's exception location can be in its own assertion helpers.
        # Keep the innermost frame in the actual selected test file instead.
        for frame in reversed(call.excinfo.traceback):
            if frame.path == item.path:
                self.test_lines[item.nodeid] = frame.lineno + 1
                break
    def pytest_collection_finish(self, session):
        self.collected = [item.nodeid for item in session.items]
        if len(self.collected) > int(sys.argv[2]):
            raise pytest.UsageError('Selection exceeds the ' + sys.argv[2] + ' test limit; use narrower node selectors')
        if any(len(name) > int(sys.argv[3]) for name in self.collected):
            raise pytest.UsageError('Collected test node ID exceeds the ' + sys.argv[3] + ' character limit')
        if sys.argv[4] in {'candidate', 'current'}:
            # Do not spend a prefix budget on passing tests before knowing
            # which collected cases fail. Keep one bounded witness per item;
            # MAX_TESTS already caps collection. Only eight failures and four
            # related passing controls are emitted by selected_examples.
            # With the 512-item limit, serialized witnesses stay <= 2 MiB.
            for item in session.items:
                example = collected_example(item)
                if example is not None:
                    if len(json.dumps(example)) <= 4096:
                        self.examples[item.nodeid] = example
    def pytest_runtest_logreport(self, report):
        unexpected_pass = report.passed and hasattr(report, 'wasxfail')
        if report.failed or unexpected_pass:
            self.rows[report.nodeid] = 'failed'
            if sys.argv[4] in {'candidate', 'current'} and len(self.failure_samples) < 8:
                crash = getattr(report.longrepr, 'reprcrash', None)
                if crash:
                    self.failure_samples[report.nodeid] = {'status':'failed', 'phase':report.when,
                        'message':str(crash.message)[:600], 'line':crash.lineno,
                        **({'test_line':self.test_lines[report.nodeid]} if report.when == 'call' and report.nodeid in self.test_lines else {})}
                elif unexpected_pass:
                    self.failure_samples[report.nodeid] = {'status':'failed', 'phase':report.when,
                        'message':'Unexpected pass of an expected-failure test (XPASS)'}
        elif report.skipped and self.rows.get(report.nodeid) != 'failed':
            self.rows[report.nodeid] = 'skipped'
            kind = 'xfail' if hasattr(report, 'wasxfail') else 'skip'
            reason = str(report.wasxfail) if kind == 'xfail' else (
                str(report.longrepr[2]) if isinstance(report.longrepr, tuple) and len(report.longrepr) == 3
                else str(report.longrepr))
            self.exclusions.setdefault(report.nodeid, []).append({'kind':kind, 'phase':report.when,
                'reason':reason[:200], 'reason_sha256':hashlib.sha256(reason.encode('utf8')).hexdigest()})
        elif report.when == 'call': self.rows.setdefault(report.nodeid, 'passed')
plugin = Results()
witness = ExecutionWitness()
exceptions = CapturedExceptions() if witness.restore or (len(sys.argv) > 7 and sys.argv[7] == '1') else None
pickle_state = PickleStateChecks() if len(sys.argv) > 6 and sys.argv[6] == '1' else None
if pickle_state is not None:
    pickle_state.install()
# Baseline evidence needs every outcome, not hundreds of rendered tracebacks.
# Both edited-workspace and proposed-candidate reports retain diagnostics.
report_args = ['--tb=no'] if sys.argv[4] == 'baseline' else []
with contextlib.redirect_stdout(sys.stderr):
    code = pytest.main(['-q', '-p', 'no:cacheprovider', '--rootdir', os.getcwd(),
                        '--confcutdir', os.getcwd(), '-o', 'addopts=', *report_args,
                        *json.loads(sys.argv[1])], plugins=[p for p in (plugin, witness, pickle_state, exceptions) if p is not None])
if code not in (0, 1): raise SystemExit(int(code))
if len(set(plugin.collected)) != len(plugin.collected): raise SystemExit(6)
def wrapper_results(target):
    import functools
    module = sys.modules.get(target['module'])
    if not module or not os.path.samefile(module.__file__, target['path']):
        return None
    resolve = getattr(module, target['symbol'])
    def base(): pass
    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(): return fn()
        return wrapper
    wrapped, bound = decorate(base), functools.partial(base)
    labels = [(base,'base'), (wrapped,'wrapper(base)'), (bound,'partial(base)')]
    results = {}
    for label, arg in [('wrapper(partial(base))', decorate(bound)), ('partial(wrapper(base))', functools.partial(wrapped))]:
        try:
            value = resolve(arg)
            results[label] = next((name for item,name in labels if value is item), 'other')
        except Exception as exc:
            results[label] = 'raised ' + type(exc).__name__[:80]
    return results
wrapper_target = json.loads(sys.argv[5]).get('wrapper_target') if len(sys.argv)>5 else None
merge = witness.spec.get('mapping_target')
with contextlib.redirect_stdout(sys.stderr):
    wrapper_identity = wrapper_results(wrapper_target) if wrapper_target and not code else None
    mapping_outcomes = mapping_results(merge) if merge and not code else None
examples, controls = selected_examples(plugin)
observations = []
for name in plugin.collected:
    value = plugin.failure_samples.get(name, plugin.rows.get(name, 'not_run'))
    if value == 'skipped':
        value = {'status':'skipped', 'exclusions':plugin.exclusions.get(name, [])}
    if name in examples:
        value = {**(value if isinstance(value, dict) else {'status':value}),
                 'parameter_example': examples[name], 'passing_control': name in controls}
    observations.append({'id':name, 'value':value})
print(json.dumps({'observations': observations, 'execution_witness': witness.result(),
    'wrapper_identity': wrapper_identity,
    'mapping_outcomes': mapping_outcomes,
    'input_states': witness.input_rows,
    **({'restore': {'rows': witness.restore.rows, 'error': witness.restore.error or exceptions.error}} if witness.restore else {}),
    **({'caught': {'error': exceptions.error, 'rows': exceptions.rows}} if exceptions else {}),
    **({'pickle_state_checks': pickle_state.result()} if pickle_state is not None else {})}))
'''


def _test_apparatus(path: str) -> bool:
    return (is_test_path(path) or Path(path).name in _CONFIGS
            or any(part.casefold() == 'testdata' for part in Path(path).parts))


def freeze_tests(baseline, current, baseline_manifest, current_manifest, selectors, *, candidate=None):
    """Use the same committed pytest files and configuration in both temporary trees."""
    selected = {s.partition('::')[0] for s in selectors}
    if not selected <= baseline_manifest.keys():
        raise ValueError('Selected test file is absent from HEAD')
    frozen = {p: h for p, h in baseline_manifest.items() if p in selected or _test_apparatus(p)}
    if candidate and (candidate in frozen or _test_apparatus(candidate)):
        raise ValueError('Cannot replace a proposed change with frozen test files')
    for relative, digest in frozen.items():
        if current_manifest.get(relative) != digest:
            target = current / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(baseline / relative, target)
            current_manifest[relative] = digest
    for relative in current_manifest.keys() - frozen.keys():
        if _test_apparatus(relative):
            (current / relative).unlink(missing_ok=True)
            current_manifest.pop(relative)
    return frozen


def _parameters(engine, python: str, selectors, pytest_args, timeout):
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or not 0.1 <= timeout <= 30:
        raise ValueError('timeout_seconds must be between 0.1 and 30 per test run')
    if isinstance(selectors, str):
        selectors = [selectors]
    if not isinstance(selectors, (list, tuple)) or not 1 <= len(selectors) <= 6:
        raise ValueError('test_selectors must contain 1 to 6 original pytest files or node IDs')
    normalized = []
    for selector in selectors:
        if not isinstance(selector, str) or len(selector) > MAX_NODE_CHARS or '\x00' in selector:
            raise ValueError('Invalid test selector')
        path, separator, node = selector.partition('::')
        relative, _ = engine.workspace.resolve(path, allow_missing=True)
        if ((separator and not node) or relative != path or path.startswith('-')
                or not path.endswith('.py') or engine.workspace.is_protected(path)):
            raise ValueError('Use repository-relative file.py or file.py::test_name selectors')
        normalized.append(selector)
    args = list(pytest_args or []) if isinstance(pytest_args, (list, tuple, type(None))) else None
    if args is None or len(args) > 16 or len(args) % 2:
        raise ValueError('pytest_args supports paired -o key=value overrides, --hypothesis-seed N and -p pytester, -p pytest_mock or -p no:cacheprovider')
    overrides = []
    for flag, value in zip(args[::2], args[1::2]):
        if flag == '--hypothesis-seed':
            if (flag in overrides or not isinstance(value, str) or not value.isascii()
                    or not value.isdecimal() or len(value) > 18):
                raise ValueError('Use a single --hypothesis-seed with 1-18 decimal digits')
            overrides.extend((flag, value))
            continue
        # Native pytest commands commonly include this. The runner already
        # applies the same flag; accept that exact redundant pair only.
        if flag == '-p' and value == 'no:cacheprovider':
            continue
        # These common fixture plugins are explicit task dependencies. Keep
        # the same selection in baseline/current/replayed checks; no autoload
        # or arbitrary plugin/module/path names are enabled here.
        if flag == '-p' and isinstance(value, str) and value in {'pytester', 'pytest_mock'}:
            if ('-p', value) not in list(zip(overrides[::2], overrides[1::2])):
                overrides.extend((flag, value))
            continue
        if flag != '-o' or not isinstance(value, str) or len(value) > 1000 or '=' not in value:
            raise ValueError('pytest_args supports paired -o key=value overrides, --hypothesis-seed N and -p pytester, -p pytest_mock or -p no:cacheprovider')
        if value.split('=', 1)[0] not in {'addopts', 'markers', 'filterwarnings', 'asyncio_mode'} or (value.startswith('addopts=') and value != 'addopts='):
            raise ValueError('Unsupported pytest override')
        overrides.extend((flag, value))
    if not isinstance(python, str) or not python:
        raise ValueError('python must name the task test interpreter')
    executable = shutil.which(python)
    if not executable:
        raise ValueError('Task Python interpreter was not found')
    executable = Path(executable).resolve()
    if executable.is_relative_to(engine.workspace_root):
        raise ValueError('Use a test interpreter outside the compared repository')
    return str(executable), list(dict.fromkeys(normalized)), overrides


def _matches(node_id, selector):
    return node_id == selector or node_id.startswith(selector + '[') or node_id.startswith(selector + '::')


def _selection_result(before_values, after_values, selector, mode):
    """Verify executed assertions; preserve witnessed baseline exclusions explicitly."""
    status_of = lambda value: value.get('status') if isinstance(value, dict) else value
    before = {key:status_of(value) for key,value in before_values.items() if _matches(key, selector)}
    after = {key:status_of(value) for key,value in after_values.items() if _matches(key, selector)}
    excluded = {key for key,status in before.items() if status == 'skipped'}
    active = set(before) - excluded
    exclusions = []
    stable = True
    for key in sorted(excluded):
        original, current = before_values[key], after_values.get(key)
        witnesses = original.get('exclusions') if isinstance(original, dict) else None
        preserved = bool(witnesses and isinstance(current, dict) and current.get('status') == 'skipped'
                         and current.get('exclusions') == witnesses)
        stable &= preserved
        exclusions.append({'node_id':key, 'preserved':preserved, 'witnesses':witnesses or []})
    allowed = {'passed', 'failed'} if mode == 'repair' else {'passed'}
    status = 'incomplete'
    if active and set(before) == set(after) and stable and all(before[key] in allowed for key in active):
        if any(after[key] == 'failed' for key in active):
            status = 'failed'
        elif all(after[key] == 'passed' for key in active):
            status = 'passed'
    return {'status':status,
        'verification_scope':'executed_selected_assertions; preserved baseline exclusions are unverified',
        'executed':any(value in {'passed','failed'} for value in after.values()),
        'executed_count':sum(value in {'passed','failed'} for value in after.values()),
        'baseline_exclusion_count':len(excluded), 'baseline_exclusions':exclusions[:16],
        'baseline_exclusions_truncated':len(exclusions)>16,
        'baseline_exclusions_sha256':_hash(_json(exclusions).encode()),
        'exclusions_preserved':stable,
        'newly_unexecuted_count':sum(after.get(key) not in {'passed','failed'} for key in active)}


def _pytest_command(executable, args, selectors):
    # Explicit seed opts in to the installed plugin; never enable general autoload.
    plugins = ['-p', '_hypothesis_pytestplugin'] if '--hypothesis-seed' in args else []
    return [executable, '{probe}', json.dumps([*plugins, *args, *selectors]), str(MAX_TESTS), str(MAX_COLLECTED_NODE_CHARS)]


def _failure_source(root, frozen, node, line):
    """Quote only the committed test frame, never a path supplied by a traceback."""
    relative = node.split('::', 1)[0]
    if relative not in frozen or not relative.endswith('.py') or type(line) is not int or line < 1:
        return None
    try:
        with (root / relative).open('rb') as stream:
            raw = stream.read(512001)
        if len(raw) > 512000 or _hash(raw) != frozen[relative]:
            return None
        lines = raw.decode('utf-8-sig').replace('\r\n', '\n').replace('\r', '\n').split('\n')
    except (OSError, UnicodeError):
        return None
    if line > len(lines):
        return None
    start, end = max(1, line-5), min(len(lines), line+1)
    while start < line and sum(len(s)+1 for s in lines[start-1:end]) > 480:
        start += 1
    return {'file_path':relative, 'file_hash':frozen[relative], 'line':line, 'start_line':start,
            'text':'\n'.join(lines[start-1:end])[:480], 'source_kind':'frozen_HEAD_test'}


def selected_test_span(tree, names):
    """Find a unique pytest function, including decorators but no adjacent cases."""
    import ast
    scope = tree
    for name in names:
        matches = [n for n in scope.body if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                   and n.name == name]
        if len(matches) != 1:
            return
        scope = matches[0]
    if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return min([scope.lineno, *(d.lineno for d in scope.decorator_list)]), scope.end_lineno


def _selected_test_sources(root, manifest, nodes):
    """Include original assertions and branches alongside single-runtime examples."""
    import ast
    budget, sources = 5000, {}
    for node in nodes:
        selector = node.partition('[')[0]
        path, *names = selector.split('::')
        if selector in sources or path not in manifest or not names or not path.endswith('.py'):
            continue
        file = root / path
        if file.stat().st_size > 512000:
            continue
        try:
            text = file.read_text(encoding='utf-8-sig')
            scope = ast.parse(text)
        except (UnicodeError, SyntaxError, ValueError, RecursionError):
            continue
        if span := selected_test_span(scope, names):
            start, end = span
            excerpt = '\n'.join(text.splitlines()[start-1:end])
            if len(excerpt) <= budget:
                sources[selector] = {'line': start, 'end_line': end, 'text': excerpt}
                budget -= len(excerpt)
    return sources


def head_exception_examples(engine, check, head, *, include_explicit_cause=False):
    """Bounded examples from the authorized tests. Final comparison runs separately."""
    from .exception_checks import _capture_error, representative_events
    args = check['arguments']
    python, selectors, flags = _parameters(engine, args['python'], args['test_selectors'],
                                           args.get('pytest_args'), args['timeout_seconds'])
    if (_git(engine.workspace, 'rev-parse', '--verify', 'HEAD').decode().strip() != head
            or _hash(Path(python).read_bytes()) != check['executable_sha256']):
        raise ValueError('HEAD or selected test interpreter changed before exception capture')
    parent = _storage(engine, 'test-checks')
    parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as temp:
        root, runner, log = Path(temp)/'head', Path(temp)/'runner.py', Path(temp)/'baseline'
        root.mkdir()
        manifest = _head_snapshot(engine.workspace, head, root)
        version_input = _version_input(engine.workspace,head)
        if version_input:
            relative, raw = version_input
            with (root/relative).open('xb') as stream:
                stream.write(raw)
            manifest[relative] = _hash(raw)
        runner.write_text(_RUNNER, encoding='utf8')
        command = _pytest_command(python, flags, selectors)
        target = args.get('auto_target')
        if target and target['symbol'].startswith(Path(target['path']).with_suffix('').as_posix().replace('/', '.') + '.'):
            # File-qualified edit aliases are not runtime code.co_qualname values.
            from .patch_scope import _bodies, _unique_body
            path = target['path']
            if path not in manifest or (root/path).stat().st_size > 1024*1024:
                raise ValueError('Cannot resolve the fixed exception target in HEAD')
            bodies = _bodies((root/path).read_bytes(), path, engine.index.tree_sitter)
            name, *_ = _unique_body(bodies, target['symbol'])
            target = {**target, 'symbol':name}
        spec = {'targets':[], 'omitted':[], 'exception_target':target, 'example_causes':include_explicit_cause}
        run = _run([*command, 'baseline', json.dumps(spec), '0', '1'],
                   root, runner, log, args['timeout_seconds'], max_observations=MAX_TESTS,
                   max_id_chars=MAX_COLLECTED_NODE_CHARS)
        if (run['error'] or _file_hashes(root) != manifest
                or _version_input(engine.workspace,head) != version_input):
            raise ValueError('Could not collect baseline exception examples: ' + (run['error'] or 'source changed'))
        capture = json.loads(log.with_suffix('.out').read_bytes())['caught']
        outcomes = run['observations']
        if error := _capture_error(capture, outcomes, examples=include_explicit_cause):
            raise ValueError('Could not collect exception examples: ' + error)
        examples, nodes = [], []
        rows = capture['rows']
        if args.get('auto_target'):
            rows = {node:[e for e in events if e.get('via_target') or
                         (include_explicit_cause and e.get('example_site'))] for node, events in rows.items()}
        for node, event in representative_events(rows, outcomes):
            nodes.append(node)
            sample = {'test': node[:240], 'suppress_context': event['suppress_context']}
            if event.get('example_site') and not event['via_target']:
                sample['target_traceback'] = 'explicit_cause'
            if 'assertion_line' in event:
                sample['assertion_line'] = event['assertion_line']
            if 'context_type' in event:
                sample['context_type'] = event['context_type']
            for key in ('exception','cause'):
                value = event[key]
                if value:
                    msg = value['message']
                    sample[key] = {'type':value['type'], 'message':msg,
                                   'truncated':_hash(msg.encode('utf8')) != value['sha256']}
            examples.append(sample)
        if not examples:
            raise ValueError('No caught exception in passing HEAD tests for the requested comparison'
                             + (' through ' + args['auto_target']['symbol'] if args.get('auto_target') else ''))
        return {'observations': examples, 'original_tests': _selected_test_sources(root, manifest, nodes),
                'scope': 'Observed on one interpreter. Preserve conditional assertions on other versions; '
                         'derive variable text from runtime values instead of hardcoding this sample.'}


def _wrapper_target(root, manifest, selectors, target):
    """Only combine input forms documented by HEAD and exercised by identity assertions."""
    import ast
    path, symbol = target['path'], target['symbol']
    if path not in manifest or (root/path).stat().st_size > 512000:
        return None
    try:
        source = (root/path).read_text(encoding='utf-8-sig')
        if 'functools.partial' not in source or 'functools.wraps' not in source:
            return None
        functions = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == symbol]
        if len(functions)!=1 or functions[0].decorator_list:
            return None
        doc = ast.get_docstring(functions[0]) or ''
        if not all(name in doc for name in ('functools.partial','functools.wraps')):
            return None
        forms = set()
        for row in _selected_test_sources(root, manifest, selectors).values():
            tree = ast.parse(row['text'])
            calls = [n.left for n in ast.walk(tree) if isinstance(n,ast.Compare) and isinstance(n.ops[0],ast.Is)
                     and isinstance(n.left,ast.Call) and isinstance(n.left.func,ast.Name) and n.left.func.id==symbol]
            if calls:
                forms.update(n.func.id for n in ast.walk(tree) if isinstance(n,ast.Call)
                             and isinstance(n.func,ast.Name) and n.func.id in ('wraps','partial'))
    except (SyntaxError,ValueError,RecursionError):
        return None
    if len(forms)==2:
        parts = list(Path(path).with_suffix('').parts)
        if parts[0] in ('src','Lib'):
            parts.pop(0)
        if parts and parts[-1]=='__init__':
            parts.pop()
        return {'path':path,'symbol':symbol,'module':'.'.join(parts)}


def _version_input(workspace, head):
    """Allow one host-pinned generated file declared by the committed build configuration."""
    from .pytest_discovery import build_tools
    from .contract_verification import _probe_environment
    if 'MYAGENT_PROBE_ENV_JSON' not in os.environ:
        return None
    expected = _probe_environment().get('MYAGENT_SCM_VERSION_SHA256')
    if expected is None:
        return None
    if len(expected)!=64 or any(c not in '0123456789abcdef' for c in expected):
        raise ValueError('MYAGENT_SCM_VERSION_SHA256 requires a lowercase SHA256')
    scm = build_tools(workspace,head).get('setuptools_scm')
    if not isinstance(scm,dict):
        raise ValueError('Missing committed setuptools_scm configuration for pinned version')
    relative = scm.get('version_file') or scm.get('write_to')
    if (not isinstance(relative,str) or relative.split('/')[-1]!='_version.py'
            or not all(p.isidentifier() for p in relative.split('/')[:-1]) or _test_apparatus(relative)):
        raise ValueError('Expected a repository-local setuptools_scm _version.py output')
    normalized, file = workspace.require_readable(relative)
    if normalized != relative or file.is_symlink() or not file.is_file() or file.stat().st_size>65536:
        raise ValueError('Invalid generated version file')
    if (_git(workspace,'ls-files','--cached','--others','--exclude-standard','--',relative)
            or _git(workspace,'ls-tree',head,'--',relative)):
        raise ValueError('Generated version input must be ignored and absent from both Git snapshots')
    with file.open('rb') as stream:
        raw = stream.read(65537)
    if len(raw)>65536 or _hash(raw)!=expected:
        raise ValueError('Generated version file changed or differs from the host pin')
    return relative,raw


def verify_tests(engine, python: str, test_selectors, *, pytest_args=None, timeout_seconds=20.0,
                 proposed_edit=None, mode='compatibility', check_pickle_state=False, check_exceptions=False,
                 restore_contract=None, auto_target=None) -> dict:
    """Explicitly execute repository tests; snapshots are isolation, not a sandbox."""
    started = time.monotonic()
    rules = restore_rules(restore_contract)
    if type(check_exceptions) is not bool:
        raise ValueError('check_exceptions must be a boolean')
    if type(check_pickle_state) is not bool:
        raise ValueError('check_pickle_state must be a boolean')
    if not isinstance(mode, str) or mode not in {'compatibility', 'repair'}:
        raise ValueError('mode must be compatibility or repair')
    executable, selectors, args = _parameters(engine, python, test_selectors, pytest_args, timeout_seconds)
    workspace = engine.workspace
    checked = None
    if isinstance(proposed_edit, dict) and set(proposed_edit) == {'path','checked_edit'}:
        token = proposed_edit['checked_edit']
        checked = engine.get_continuation_token(token) if isinstance(token,str) and token.startswith('edit1.') else None
        if checked is None or checked['path'] != proposed_edit['path']:
            raise ValueError('Checked edit is unknown, expired or for another file. Run check_repair_edits again.')
        proposed_edit = {'path':checked['path'], 'edits':checked['edits']}
    if proposed_edit is not None:
        if not isinstance(proposed_edit, dict) or set(proposed_edit) != {'path', 'edits'}:
            raise ValueError('Supply one proposed_edit with path and edits')
        path, edits = proposed_edit['path'], proposed_edit['edits']
        _validate_edits(path, edits)
        relative, _ = workspace.require_readable(path)
        if (relative != path or _test_apparatus(path) or
                any(path == s.split('::')[0] for s in selectors)):
            raise ValueError('Propose a production source edit outside the frozen test apparatus')
    if _git(workspace, 'rev-parse', '--show-prefix').strip():
        raise ValueError('Run verification from the Git repository root')
    head = _git(workspace, 'rev-parse', '--verify', 'HEAD').decode().strip()
    if auto_target and head != auto_target['head']:
        raise ValueError('HEAD changed after automatic test selection')
    selected_paths = list(dict.fromkeys(selector.split('::', 1)[0] for selector in selectors))
    head_paths = set(_git(workspace, 'ls-tree', '-r', '-z', '--name-only', head, '--',
                          *selected_paths).decode('utf-8').split('\0'))
    missing = [path for path in selected_paths if path not in head_paths]
    if missing:
        raise ValueError('Selected test file is absent from HEAD: ' + ', '.join(missing) +
                         '. verify_tests runs original HEAD assertions only. Run new tests with the project '
                         'test command separately, or express task-derived checks in verify_behavior '
                         '(mode=requirements); neither substitutes for original-test compatibility.')
    receipt = {'protocol': 'myagent-test-verification-v1', 'run_id': str(uuid.uuid4()),
        'status': 'incomplete', 'mode':mode, 'baseline_commit': head, 'workspace': str(workspace.root),
        'test_selectors': selectors, 'pytest_args': args, 'command': [executable],
        'executable_sha256': _hash(Path(executable).read_bytes()), 'created_unix': time.time(),
        'environment_sha256': _history_environment_hash(),
        'task_binding': engine.task_requirements.binding() if engine.task_requirements else None,
        'timeout_seconds': float(timeout_seconds),
        'scope': 'original_selected_pytest_tests', 'exhaustive': False, 'checks': [],
        'max_collected_tests': MAX_TESTS,
        'runtime_dependencies': 'not_fingerprinted; describes the runtime at execution',
        'interpretation': 'Original HEAD test files, conventional test directories and pytest settings are frozen. '
            'Current production code is tested in disposable snapshots. Helper code outside these paths can change. '
            'Only collected selected tests are measured; a pass is not complete behavioral coverage.'}
    if auto_target:
        receipt['auto_target'] = auto_target
    if check_pickle_state:
        receipt['check_pickle_state'] = True
    if check_exceptions:
        receipt['check_exceptions'] = True
    if rules:
        receipt['restore_contract'] = rules
    temporary_root = _storage(engine, 'test-checks')
    if proposed_edit is not None:
        receipt.update(scope='proposed_edit_original_selected_pytest_tests', candidate_path=path,
                       interpretation='current_summary describes the proposed production file in a disposable '
                                      'snapshot, tested against the selected original HEAD assertions.')
    if mode == 'repair':
        receipt['interpretation'] += (' Repair mode permits observed HEAD test failures only when the same '
            'original selected non-excluded tests execute and pass on current/candidate code. It does not claim HEAD '
            'passed, unselected tests passed, or that the selected assertions cover the full task.')
    receipt['interpretation'] += (' Original skip/xfail nodes may remain excluded only with identical type, reason '
        'and phase witnesses. Excluded assertions remain unverified, are not counted as passes, and a selection '
        'with no executed assertions cannot pass. New skips, changed exclusions and XPASS cannot pass.')
    temporary_root.mkdir(exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix='run-', dir=temporary_root) as temp:
            staging = Path(temp)
            current, baseline = staging / 'current', staging / 'baseline'
            current.mkdir(); baseline.mkdir()
            manifest = _snapshot(workspace, current)
            receipt['source_manifest'] = manifest
            receipt['source_snapshot_sha256'] = _hash(_json(manifest).encode())
            baseline_manifest = _head_snapshot(workspace, head, baseline)
            current_manifest = dict(manifest)
            version_input = _version_input(workspace,head)
            if version_input:
                relative, raw = version_input
                if relative in manifest or relative in baseline_manifest or relative in selected_paths:
                    raise ValueError('Generated version input must be ignored and absent from both Git snapshots')
                for folder in (baseline,current):
                    with (folder/relative).open('xb') as stream:
                        stream.write(raw)
                receipt['generated_version'] = {'path':relative,'sha256':_hash(raw)}
            if proposed_edit is not None:
                if checked and manifest.get(path) != checked['source_sha256']:
                    raise ValueError('Source changed after check_repair_edits. Inspect the current file again.')
                candidate_hash = _stage_proposal(current, manifest, path, edits, engine.index.tree_sitter, inspection=receipt)
                if checked and candidate_hash != checked['candidate_sha256']:
                    raise ValueError('Replayed bytes differ from the checked candidate.')
                receipt.update(source_sha256=manifest[path], candidate_sha256=candidate_hash,
                               candidate_file_sha256=candidate_hash)
                current_manifest[path] = candidate_hash
                receipt['candidate_snapshot_sha256'] = _hash(_json(current_manifest).encode())
            frozen = freeze_tests(baseline, current, baseline_manifest, current_manifest, selectors,
                                  candidate=path if proposed_edit is not None else None)
            receipt['frozen_test_files'] = len(frozen)
            receipt['frozen_test_snapshot_sha256'] = _hash(_json(frozen).encode())
            runner = staging / 'runner.py'
            runner.write_text(_RUNNER, encoding='utf-8')
            command = _pytest_command(executable, args, selectors)
            outcomes = {}
            pickle_outcomes = {}
            captures = {}
            changed_python = sorted(p for p,h in current_manifest.items() if p.endswith('.py')
                and not _test_apparatus(p) and baseline_manifest.get(p)!=h)
            if proposed_edit is not None and path in changed_python:
                changed_python.remove(path)
                changed_python.insert(0,path)
            if auto_target:
                target_path = auto_target['path']
                changed_python = [target_path] + [p for p in changed_python if p != target_path]
            witness_spec = changed_targets(baseline, current, changed_python, required=auto_target)
            baseline_spec = {'targets':[], 'omitted':[]}
            inputs = {}
            if auto_target and mode=='compatibility':
                baseline_spec = changed_targets(baseline, baseline, [target_path], required=auto_target)
                for traced in (baseline_spec, witness_spec):
                    for index, info in enumerate(traced['targets']):
                        if info['file_path']==target_path and info['symbol']==auto_target['symbol']:
                            traced['input_target'] = str(index)
            wrapper = (auto_target and mode=='compatibility' and
                       _wrapper_target(baseline,baseline_manifest,selectors,auto_target))
            merge = (auto_target and mode=='compatibility' and mapping_target(baseline,baseline_manifest,auto_target))
            mappings = {}
            identities = {}
            if rules:
                witness_spec['restore_contract'] = rules
            expected_snapshots = {'baseline': baseline_manifest, 'current': current_manifest}
            if version_input:
                # Generated inputs belong to the pinned environment. The candidate
                # snapshot hash must still describe only the proposed source edits.
                spec_version = receipt['generated_version']
                for files in expected_snapshots.values():
                    files[spec_version['path']] = spec_version['sha256']
            for label, directory in (('baseline', baseline), ('current', current)):
                phase = 'candidate' if proposed_edit is not None and label == 'current' else label
                spec = witness_spec if label == 'current' else baseline_spec
                if auto_target and check_exceptions:
                    spec['exception_target'] = auto_target
                if wrapper:
                    spec['wrapper_target'] = wrapper
                if merge:
                    spec['mapping_target'] = merge
                outcomes[label] = _run([*command, phase, json.dumps(spec), str(int(check_pickle_state)), str(int(check_exceptions))], directory, runner, staging / label, float(timeout_seconds),
                                       max_observations=MAX_TESTS, max_id_chars=MAX_COLLECTED_NODE_CHARS)
                if (auto_target or check_pickle_state or check_exceptions or label == 'current') and not outcomes[label]['error']:
                    payload = json.loads((staging / label).with_suffix('.out').read_text(encoding='utf8'))
                    inputs[label] = payload.get('input_states')
                    mappings[label] = payload.get('mapping_outcomes')
                    identities[label] = payload.get('wrapper_identity')
                    pickle_outcomes[label] = payload.get('pickle_state_checks')
                    captures[label] = payload.get('caught')
                if label == 'current' and not outcomes[label]['error']:
                    receipt['changed_callable_execution'] = execution_report(spec, payload.get('execution_witness'))
                    if (receipt['status'] == 'passed'
                            and receipt['changed_callable_execution'].get('status') == 'incomplete_external_activity'):
                        receipt.update(status='incomplete', reason='execution_witness_incomplete')
                    for row in receipt['changed_callable_execution'].get('targets', []):
                        row['source_kind'] = 'proposed_candidate' if proposed_edit is not None else 'current_workspace'
                        if proposed_edit is None and auto_target:
                            files = {node.partition('::')[0] for node in row['test_node_samples']}
                            row['test_source_hashes'] = {p:frozen[p] for p in files if p in frozen}
                        if proposed_edit is not None:
                            row['next'] = None
                            row['read_guidance'] = ('These line numbers refer to the tested candidate, not workspace source. '
                                'Read verified_candidate.uri when available or inspect the submitted proposed_edit; '
                                'do not pass this candidate hash as a workspace continuation.')
                if _file_hashes(directory) != expected_snapshots[label]:
                    outcomes[label]['error'] = 'tests_modified_source_snapshot'
            receipt['runs'] = outcomes
            if any(run['error'] for run in outcomes.values()):
                receipt['reason'] = 'test_execution_incomplete'
            else:
                before_values, after = (outcomes[label]['observations'] for label in ('baseline', 'current'))
                selection_results = {selector:_selection_result(before_values, after, selector, mode) for selector in selectors}
                before = {key:value['status'] if isinstance(value, dict) else value for key,value in before_values.items()}
                failure_samples = {node: value for node, value in after.items()
                                   if isinstance(value, dict) and value.get('status') == 'failed'}
                for node, sample in failure_samples.items():
                    if source := _failure_source(baseline, frozen, node, sample.pop('test_line', None)):
                        sample['test_source'] = source
                controls = {node:value for node,value in after.items() if isinstance(value, dict)
                            and value.get('status') == 'passed' and value.get('passing_control')}
                for sample in [*failure_samples.values(), *controls.values()]:
                    example = sample.get('parameter_example')
                    if example:
                        digest = frozen.get(example['file_path'])
                        if digest:
                            example.update(file_hash=digest, source_kind='frozen_HEAD_test',
                                           scope='Collected parameters before test/fixture execution; not observed call arguments or output.')
                        else:
                            sample.pop('parameter_example')
                after = {key:value['status'] if isinstance(value, dict) else value for key,value in after.items()}
                for selector in selectors:
                    ids = {name for name in before if _matches(name, selector)}
                    current_ids = {name for name in after if _matches(name, selector)}
                    receipt['checks'].append({'test_selector': selector, **selection_results[selector],
                        'collected': len(ids),
                        'baseline_summary': dict(Counter(before[name] for name in ids)),
                        'current_summary': dict(Counter(after[name] for name in current_ids)),
                        'current_collected': len(current_ids),
                        'transition_summary': {
                            'failed_to_passed':sum(before[node]=='failed' and after[node]=='passed' for node in ids & current_ids),
                            'passed_to_failed':sum(before[node]=='passed' and after[node]=='failed' for node in ids & current_ids),
                            'still_failed':sum(before[node]=='failed' and after[node]=='failed' for node in ids & current_ids),
                            'preserved_passes':sum(before[node]=='passed' and after[node]=='passed' for node in ids & current_ids)},
                        **({'failure_samples': {node:sample for node,sample in failure_samples.items() if node in current_ids}}
                           if failure_samples else {}),
                        **({'passing_controls': {node:sample for node,sample in controls.items() if node in current_ids}}
                           if controls else {}),
                        'failures': [name for name in sorted(current_ids) if after[name] == 'failed'][:8]})
                statuses = {check['status'] for check in receipt['checks']}
                receipt['status'] = 'incomplete' if 'incomplete' in statuses else ('failed' if 'failed' in statuses else 'passed')
                if (receipt['status'] == 'passed'
                        and receipt.get('changed_callable_execution', {}).get('status') == 'incomplete_external_activity'):
                    receipt.update(status='incomplete', reason='execution_witness_incomplete')
                if receipt['status'] == 'incomplete':
                    receipt.setdefault('reason', ('baseline_not_green_or_current_tests_missing_or_skipped' if mode == 'compatibility'
                                                  else 'selected_tests_missing_skipped_or_not_run'))
                if rules:
                    review = restore_report(rules, receipt['changed_callable_execution'], payload.get('restore'), after)
                    receipt['restore_checks'] = review
                    if review['status'] != 'passed' and receipt['status'] == 'passed':
                        receipt.update(status=review['status'], reason=review['reason'])
                if check_exceptions:
                    comparison = compare_exceptions(captures, before, after, require_target=bool(auto_target),
                                                    failure_samples=failure_samples)
                    for site in comparison.get('target_sites', []):
                        site['file_hash'] = frozen.get(site['test'].partition('::')[0])
                    receipt['exception_checks'] = comparison
                    if comparison['status'] != 'passed' and receipt['status'] == 'passed':
                        receipt['status'] = comparison['status']
                        receipt['reason'] = comparison.get('reason', 'caught_exception_changed')
                if check_pickle_state:
                    state_result = compare_state_checks(pickle_outcomes.get('baseline'), pickle_outcomes.get('current'),
                        baseline_manifest, current_manifest, outcomes['baseline']['observations'], outcomes['current']['observations'], mode=mode)
                    receipt['pickle_state_checks'] = state_result
                    if state_result['status'] != 'passed' and receipt['status'] == 'passed':
                        receipt['status'] = state_result['status']
                        receipt['reason'] = (('pickle_state_regression' if state_result['observed_regressions']
                                              else 'pickle_state_not_repaired') if state_result['status'] == 'failed'
                                             else 'pickle_state_checks_incomplete')
            if wrapper and receipt['status']=='passed':
                expected = identities.get('baseline')
                if (not isinstance(expected,dict) or len(expected)!=2 or not identities.get('current')
                        or not all(v in ('base','wrapper(base)','partial(base)') for v in expected.values())):
                    receipt.update(status='incomplete',reason='wrapper_identity_unobserved')
                elif expected != identities['current']:
                    receipt.update(status='failed',reason='wrapper_identity_changed')
                receipt['wrapper_identity'] = dict(identities,status=receipt['status'])
            if auto_target and receipt['status'] == 'passed':
                witness = receipt.get('changed_callable_execution', {})
                if not any(t['file_path'] == auto_target['path'] and t['symbol'] == auto_target['symbol']
                           and t['entered'] and t['observed_test_count'] > 0 for t in witness.get('targets', [])):
                    receipt.update(status='incomplete', reason='automatic_tests_did_not_observe_target')
            if receipt['status']=='passed' and (review := compare_input_states(
                    inputs.get('baseline'), inputs.get('current'), (name for name in after if after[name]=='passed'))):
                receipt['input_state_checks'] = review
                if proposed_edit is None:
                    for t in witness['targets']:
                        if t['file_path']==target_path and t['symbol']==auto_target['symbol']:
                            for sample in review['samples']:
                                file = sample['selector'].partition('::')[0]
                                if file in frozen:
                                    t['test_source_hashes'][file] = frozen[file]
                if review['status'] != 'passed':
                    receipt.update(status=review['status'],reason='input_state_changed'
                                   if review['status']=='failed' else 'input_state_unmatched')
            if merge and receipt['status']=='passed':
                review = mapping_report(mappings.get('baseline'), mappings.get('current'))
                receipt['mapping_checks'] = review
                if review['status'] != 'passed':
                    receipt.update(status=review['status'], reason='mapping_behavior_changed'
                                   if review['status']=='failed' else 'mapping_behavior_unobserved')
            if (_snapshot(workspace) != manifest or _git(workspace, 'rev-parse', 'HEAD').decode().strip() != head
                    or _version_input(workspace,head) != version_input
                    or _hash(Path(executable).read_bytes()) != receipt['executable_sha256']):
                receipt['status'] = 'stale'
                receipt['reason'] = 'source_or_runtime_changed_during_verification'
    except (OSError, ValueError, PolicyError, subprocess.SubprocessError) as exc:
        receipt['status'] = 'incomplete'
        receipt['reason'] = f'{type(exc).__name__}: {exc}'
    receipt['total_latency_ms'] = round((time.monotonic() - started) * 1000)
    if proposed_edit is not None:
        # A checked draft must never certify the unchanged workspace.
        result = _public(receipt)
        _retain_candidate_failures(engine, receipt, result, (path, edits))
        from .candidate_delivery import attach_delivery
        attach_delivery(engine, receipt, (path, edits), result)
        return result
    path = _storage(engine, RECEIPT)
    pending = _storage(engine, f'{RECEIPT}.{receipt["run_id"]}.tmp')
    pending.write_text(_json(receipt), encoding='utf-8')
    pending.replace(path)
    return _public(receipt)


def test_verification_status(engine, *, exception_target=None) -> dict:
    path = _storage(engine, RECEIPT)
    if not path.exists():
        return {'status': 'not_run', 'scope': 'original_selected_pytest_tests', 'exhaustive': False}
    if path.stat().st_size > 8_000_000:
        raise ValueError('Test verification receipt exceeds size budget')
    receipt = json.loads(path.read_text(encoding='utf-8'))
    if exception_target:
        target = receipt.get('auto_target') or {}
        if (receipt.get('status') != 'passed' or not receipt.get('exception_checks', {}).get('target_sites')
                or (target.get('path'),target.get('symbol')) != exception_target
                or receipt.get('environment_sha256') != _history_environment_hash()):
            return {'status':'unavailable'}
    result = _public(receipt)
    try:
        fresh = (receipt['workspace'] == str(engine.workspace_root)
                 and _git(engine.workspace, 'rev-parse', 'HEAD').decode().strip() == receipt['baseline_commit']
                 and _snapshot(engine.workspace) == receipt['source_manifest']
                 and _hash(Path(receipt['command'][0]).read_bytes()) == receipt['executable_sha256'])
        if fresh and receipt.get('generated_version'):
            version = _version_input(engine.workspace,receipt['baseline_commit'])
            fresh = bool(version and receipt['generated_version']=={'path':version[0],'sha256':_hash(version[1])})
    except (OSError, ValueError, KeyError, PolicyError, subprocess.SubprocessError):
        fresh = False
    if not fresh:
        result['status'] = 'stale'
        result['reason'] = 'source_or_runtime_changed'
    result['record_origin'] = 'local_execution_receipt; local files are trusted, not cryptographically attested'
    return result

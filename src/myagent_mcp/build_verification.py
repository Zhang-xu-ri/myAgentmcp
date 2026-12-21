"""Adapt an installed compiler/build command to the existing candidate checks."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys


_PROBE = '''import hashlib,json,os,subprocess,sys
from pathlib import Path
command = json.loads(COMMAND_JSON)
with open(command[0], 'rb') as stream:
    actual = hashlib.file_digest(stream, 'sha256').hexdigest()
if actual != EXECUTABLE_HASH:
    raise RuntimeError('Build executable changed; prepare a new check')
EXECUTION_SETUP
process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, shell=False, env=execution_environment)
tail = b''
head = b''
report = bytearray()
total = 0
while True:
    chunk = process.stdout.read(4096)
    if not chunk:
        break
    # Parent verifier bounds this log and terminates the tree on timeout/overflow.
    sys.stderr.buffer.write(chunk)
    sys.stderr.buffer.flush()
    total += len(chunk)
    if total <= 1_048_576:
        report.extend(chunk)
    else:
        report.clear()
    head = (head + chunk)[:2000]
    tail = (tail + chunk)[-2000:]
code = process.wait()
EXECUTION_FINISH
sections = [('output', head, 7)] if total <= 2000 else [('head', head[:1200], 3), ('tail', tail[-1200:], 3)]
if execution_details and total > 400 * (7-len(execution_details)):
    slots = 7-len(execution_details)
    first, last = slots//2, slots-slots//2
    sections = [('head',head[:400*first],first),('tail',tail[-400*last:],last)]
structured = None
if code != 0 and total <= 1_048_576:
    try:
        document = json.loads(report)
        suites = document.get('testResults') if isinstance(document, dict) else None
        if isinstance(suites, list):
            failures = []
            count = 0
            for suite in suites:
                if not isinstance(suite, dict) or not isinstance(suite.get('assertionResults'), list):
                    continue
                for assertion in suite['assertionResults']:
                    if not isinstance(assertion, dict) or assertion.get('status') != 'failed':
                        continue
                    count += 1
                    if len(failures) < 2:
                        messages = assertion.get('failureMessages', [])
                        message = next((v for v in messages if isinstance(v, str)), '') if isinstance(messages, list) else ''
                        failures.append({'file': str(suite.get('name', ''))[-180:],
                            'test': str(assertion.get('fullName', assertion.get('title', '')))[:180],
                            'message': message[:550]})
            if failures:
                structured = {'format': 'structured_test_failures', 'failed_assertions_reported': count,
                    'failures_shown': len(failures), 'failure_text_may_be_truncated': True,
                    'scope': 'Diagnostic excerpt of command JSON; exit status alone determines this build check.'}
                excerpt = json.dumps(failures, ensure_ascii=False).encode('utf8')
                sections = [('test_failures', excerpt[:2400], 6)]
    except (ValueError, RecursionError):
        pass
details = []
truncated = total > 2000 or structured is not None
for section, raw, count in sections:
    remaining = raw.decode('utf8',errors='replace')
    for part in range(count):
        if not remaining:
            break
        text = remaining[:400]
        value = {'section':section, 'part':part, 'text':text}
        # Each row must fit the existing 600-byte diagnostic value budget,
        # including JSON escaping. Do not let a second truncation hide errors.
        while len(json.dumps(value,ensure_ascii=True).encode('utf8')) > 540:
            text = text[:len(text)//2]
            value['text'] = text
        details.append({'id':'build_exit','value':value})
        remaining = remaining[len(text):]
    truncated = truncated or bool(remaining)
print(json.dumps({'observations':[{'id':'build_exit','value':code}],
    'diagnostics':[{'id':'build_exit','value':{'exit_code':code,'output_bytes':total,
        'truncated':truncated,**(structured or {'format':'Concatenate ordered parts within each section; head/tail omit the middle.'})}}, *execution_details, *details]}))
'''


def build_command(engine, command):
    """Validate and resolve a build argv without executing it."""
    if (not isinstance(command,list) or not 1 <= len(command) <= 64 or
            any(not isinstance(arg,str) or '\x00' in arg or len(arg)>4000 for arg in command) or
            not command[0] or sum(map(len,command))>16000):
        raise ValueError('command must be an argv list of 1–64 strings, at most 16000 characters')
    probe_path = os.environ.get('MYAGENT_PROBE_PATH')
    executable = shutil.which(command[0], path=probe_path) if probe_path else None
    if executable is None:
        executable = shutil.which(command[0])
    if executable is None:
        name = Path(command[0]).name
        raise ValueError(f'Build executable not found: {name!r}. Install the project toolchain or include its absolute '
                         'directory in --probe-path/MYAGENT_PROBE_PATH; dependencies are never installed automatically.')
    executable = Path(executable).resolve()
    if executable.is_relative_to(engine.workspace_root) or executable.suffix.lower() in {'.cmd','.bat'}:
        raise ValueError('Use an external executable; for JS tools use node plus the compiler script, not a shell launcher')
    return [str(executable),*command[1:]]


def classify_build_failure(receipt, run):
    """Classify before saving the verdict, including when replaying the pinned probe."""
    items = (run.get('probe_diagnostics') or {}).get('items', ())
    values = [item['value'] for item in items if isinstance(item.get('value'), dict)]
    if not any(value.get('checker') == 'mypy' for value in values):
        return
    code = run['observations']['build_exit']
    if code == 1 and 'INTERNAL ERROR' not in ''.join(str(item.get('text', '')) for item in values):
        return
    receipt.update(status='incomplete', reason='mypy_execution_incomplete', checker_exit_code=code)
    receipt['next_action'] = {'tool':None, 'instruction':
        'Stop editing. Check mypy configuration, dependencies and diagnostics before retrying. No candidate can be delivered.'}


def verify_build(engine, command, *, proposed_edit=None, timeout_seconds=20.0, execution_targets=None,
                 node_test_inputs=None):
    argv = build_command(engine, command)
    from .node_execution import execution_targets as normalize, NODE_EXECUTION_RUNNER
    targets = normalize(engine, argv, execution_targets)
    executable = Path(argv[0])
    digest = sha256(executable.read_bytes()).hexdigest()
    setup, finish = '''execution_environment = dict(os.environ)
command_name = Path(command[0]).name.casefold()
if command_name in {'cargo', 'cargo.exe'}:
    # Cargo writes target artifacts into the source tree by default. Keep
    # generated files outside the disposable source snapshot so a successful
    # compiler check is not misclassified as a source mutation.
    execution_environment['CARGO_TARGET_DIR'] = str(
        Path.cwd().parent / (Path.cwd().name + '-cargo-target'))
execution_details = []''', ''
    if executable.name.lower() in ('mypy', 'mypy.exe'):
        setup += '''
execution_environment['MYPY_CACHE_DIR'] = os.devnull
execution_details.append({'id':'build_exit','value':{'checker':'mypy'}})'''
    if targets:
        setup = '''coverage = tempfile.TemporaryDirectory(prefix='node-coverage-',dir=Path.cwd().parent)
execution_environment = {**os.environ,'NODE_V8_COVERAGE':coverage.name}
execution_details = []'''
        finish = '''try:
    try:
        witness = node_execution_report(coverage.name, node_targets)
    except (OSError,ValueError,RuntimeError):
        if code == 0:
            raise
        witness = {'status':'unavailable','targets':[],'coverage_files':0}
finally:
    coverage.cleanup()
if code == 0 and witness['status'] != 'observed':
    raise RuntimeError('NODE_SOURCE_EXECUTION_NOT_OBSERVED: command exited zero but required callables were not entered: '
                       + json.dumps([row for row in witness['targets'] if not row['entered']]))
execution_details = [{'id':'build_exit','value':{'kind':'node_execution_summary','status':witness['status'],
    'required_targets':len(node_targets),'coverage_files':witness['coverage_files']}}]
execution_details.extend({'id':'build_exit','value':{'kind':'node_execution_target',**row}} for row in witness['targets'])'''
    if node_test_inputs:
        setup = 'test_inputs = ' + ascii(node_test_inputs) + '''
def verify_test_inputs():
    for path, expected in test_inputs.items():
        with Path(path).open('rb') as handle:
            if hashlib.file_digest(handle, 'sha256').hexdigest() != expected:
                raise RuntimeError('Node test input changed: ' + path)
verify_test_inputs()
''' + setup
        finish += '\nverify_test_inputs()'
    from .node_dependency_selection import dependency_arguments
    installed_args = dependency_arguments(engine.workspace_root, argv)
    if installed_args:
        setup = ('installed_arguments = ' + repr(installed_args) + '''
dependency_parent = next((parent for parent in Path.cwd().parents
    if (parent / '.myagent-node-dependencies.json').is_file()
    and (parent / 'node_modules').is_dir()), None)
if dependency_parent is None:
    raise RuntimeError('Isolated Node dependency snapshot is unavailable')
dependency_root = (dependency_parent / 'node_modules').resolve()
for index, relative in installed_arguments:
    target = (dependency_root / relative).resolve()
    if not target.is_relative_to(dependency_root) or not target.exists():
        raise RuntimeError('Node dependency argument is absent from the isolated install: ' + relative)
    command[index] = str(target)
''' + setup)
    probe = (_PROBE.replace('EXECUTION_SETUP', setup).replace('EXECUTION_FINISH', finish)
             .replace('EXECUTABLE_HASH',repr(digest)).replace('COMMAND_JSON',repr(json.dumps(argv))))
    if targets:
        probe = 'node_targets = ' + repr(targets) + '\n' + NODE_EXECUTION_RUNNER + '\n' + probe
    from .contract_verification import verify_behavior
    from .node_dependency_selection import dependency_commands
    with dependency_commands([argv]):
        result = verify_behavior(engine,[sys.executable,'{probe}'],probe,probe_suffix='.py',
            mode='command_exit', expected_current={'build_exit':0},
            proposed_edit=proposed_edit,timeout_seconds=timeout_seconds,
            _pinned_node_suite=bool(node_test_inputs and targets))
    if result.get('status') == 'failed':
        diagnostic_text = json.dumps(result, ensure_ascii=False).casefold()
        environment_markers = (
            'link.exe not found', 'linker `link.exe` not found', 'msvc build tools',
            "could not open 'kernel32.lib'", "could not open 'ntdll.lib'",
            'windows sdk',
            'could not choose a version of cargo to run',
            'program not found', 'the system cannot find the file specified',
        )
        if any(marker in diagnostic_text for marker in environment_markers):
            result['status'] = 'incomplete'
            result['reason'] = 'toolchain_unavailable'
            result['environment_failure'] = {
                'markers': [marker for marker in environment_markers if marker in diagnostic_text],
                'interpretation': 'The selected compiler/toolchain could not execute in this environment. '
                    'This is not a candidate behavior verdict; install or expose the required toolchain and replay the same check.',
            }
            result.pop('verified_candidate', None)
    result['build_check'] = {'command':argv,'executable_sha256':digest,'required_exit_code':0,
        **({'execution_targets': [{key: row[key] for key in ('path', 'symbol')} for row in targets]} if targets else {}),
        'scope':'Selected command exit status on the disposable current/candidate snapshot; HEAD is not executed. '
            'Exit zero is required, not equivalence with a broken baseline. No install or type-check inference '
            'is performed: choose the actual project compiler/check flags. External script/config/dependency '
            'versions are not fingerprinted. This does not establish runtime correctness or full project readiness.'}
    return result

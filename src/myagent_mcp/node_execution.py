"""Opt-in Node V8 witnesses for existing, uniquely named JS/TS callables."""
from pathlib import Path

JS = {'.js', '.cjs', '.mjs'}
TS = {'.ts', '.cts', '.mts'}


_TYPECHECK = '''
const ts = require(process.argv[1])
const path = require('node:path')
const format = {getCurrentDirectory: process.cwd, getCanonicalFileName: x => x, getNewLine: () => '\\n'}
const config = ts.getParsedCommandLineOfConfigFile(path.resolve('tsconfig.json'), {noEmit:true, noCheck:false}, {
  ...ts.sys, onUnRecoverableConfigFileDiagnostic(error) { throw Error(ts.formatDiagnostics([error], format)) }
})
const program = ts.createProgram({rootNames:config.fileNames, options:config.options, projectReferences:config.projectReferences})
const target = program.getSourceFile(path.resolve(process.argv[2]))
if (!target || target.isDeclarationFile) throw Error('tsconfig.json does not include ' + process.argv[2])
const errors = [...config.errors, ...ts.getPreEmitDiagnostics(program)]
if (errors.length) {
  errors.sort((a,b) => Number(b.file === target) - Number(a.file === target))
  console.error(ts.formatDiagnostics(errors.slice(0,10), format))
  process.exitCode = 1
}
'''


def typecheck_command(node, path):
    # Explicit module path lets verify_build bind the isolated installation.
    return [node, '-e', _TYPECHECK, 'node_modules/typescript/lib/typescript.js', path]


def _runtime_source(name):
    return Path(name).suffix in JS | TS and not name.endswith(('.d.ts', '.d.mts', '.d.cts'))


def _test_file(name):
    file = Path(name)
    return (file.stem.endswith(('.test', '.spec', '-test', '_test'))
            or file.stem.startswith('test-') or file.stem == 'test'
            or file.parent.name in {'test', 'tests', '__tests__'})


def node_test_plan(engine, node, path, symbol, *, selectors=None, runner=None, timeout_seconds=20.0):
    from hashlib import sha256
    from .contract_verification import _git
    from .task_examples import save_plan
    workspace = engine.workspace
    if type(timeout_seconds) not in (float, int) or not 0.1 <= timeout_seconds <= 60:
        raise ValueError('Node suite --timeout-seconds must be between 0.1 and 60')
    if not Path(node).is_absolute():
        raise ValueError('Use an absolute --test-node path outside the workspace')
    relative, _ = workspace.require_readable(path.replace('\\', '/'))
    target = {'path':relative, 'symbol':symbol}
    head = _git(workspace, 'rev-parse', '--verify', 'HEAD').decode().strip()
    files = {}
    for entry in _git(workspace, 'ls-tree', '-rlz', head).split(b'\0'):
        if not entry:
            continue
        metadata, name = entry.split(b'\t', 1)
        mode, kind, oid, size = metadata.split()
        name = name.decode('utf8')
        if (mode in (b'100644', b'100755') and kind == b'blob' and not workspace.is_protected(name)
                and _runtime_source(name) and name != relative):
            files[name] = (oid.decode(), int(size))
    if selectors is None:
        # Existing JS auto plans must not start executing extra TS files.
        include_ts = Path(relative).suffix in TS
        selectors = [p for p in files if (include_ts or Path(p).suffix in JS) and _test_file(p)]
    if not 1 <= len(selectors) <= 6 or len(set(selectors)) != len(selectors):
        raise ValueError('Select 1 to 6 distinct committed JS/TS test files with --from-tests')
    inputs = {}
    for name in selectors:
        if (name not in files or name.startswith('-') or any(c in name for c in '*?[]{}')
                or files[name][1] > 1_000_000):
            raise ValueError('Expected a literal JS/TS test path in HEAD of at most 1 MB: ' + name)
        _, file = workspace.require_readable(name)
        original = _git(workspace, 'cat-file', 'blob', files[name][0])
        if file.stat().st_size > 2_000_000:
            raise ValueError('Test file exceeds size budget: ' + name)
        raw = file.read_bytes()
        if raw.replace(b'\r\n', b'\n') != original.replace(b'\r\n', b'\n'):
            raise ValueError('Test differs from committed HEAD: ' + name)
        inputs[name] = sha256(raw).hexdigest()
    argv = [node, '--test']
    if runner is not None:
        script = Path(runner).resolve(strict=True)
        if (not Path(runner).is_absolute() or script.is_relative_to(workspace.root) or not script.is_file()
                or script.suffix not in JS or script.stat().st_size > 1_000_000):
            raise ValueError('Use an absolute trusted external --node-runner script of at most 1 MB')
        inputs[str(script)] = sha256(script.read_bytes()).hexdigest()
        argv = [node, str(script)]
    check = {'id':'original-tests','tool':'verify_build','arguments':{
        'command':[*argv, *selectors], 'execution_targets':[target], 'node_test_inputs':inputs,
        'timeout_seconds':timeout_seconds}}
    checks = [check]
    if Path(relative).suffix in TS and (workspace.root / 'tsconfig.json').is_file():
        command = typecheck_command(node, relative)
        if not (workspace.root / command[3]).is_file():
            raise ValueError('TS project checks require the local TypeScript compiler. Install project dependencies or supply --checks-file with your own checks.')
        checks.insert(0, {'id':'typescript', 'tool':'verify_build', 'arguments':{'command':command}})
    return save_plan(engine, {'version':1,'checks':checks,'allowed_function_bodies':[target],
                              'node_test_head':head}, 'node-tests')


def execution_targets(engine, command, value):
    if value is None:
        return []
    if Path(command[0]).stem.lower() not in {'node', 'nodejs'}:
        raise ValueError('execution_targets requires an external Node runtime')
    if not isinstance(value, (list, tuple)) or not 1 <= len(value) <= 4:
        raise ValueError('execution_targets requires 1 to 4 {path, symbol} objects')
    from .patch_scope import _bodies, _unique_body
    result, sources = [], {}
    for item in value:
        if (not isinstance(item, dict) or set(item) != {'path', 'symbol'} or
                not isinstance(item['path'], str) or not isinstance(item['symbol'], str) or
                not item['symbol'].strip() or len(item['symbol']) > 120):
            raise ValueError('Each execution target requires path and a nonempty symbol of at most 120 characters')
        path, file = engine.workspace.require_readable(item['path'])
        if path != item['path'] or len(path) > 240 or not _runtime_source(path):
            raise ValueError('Execution targets require canonical JS/TS runtime paths of at most 240 characters')
        if path not in sources:
            with file.open('rb') as stream:
                raw = stream.read(256001)
            if len(raw) > 256000:
                raise ValueError('Node execution target source exceeds 256000 bytes')
            sources[path] = _bodies(raw, path, engine.index.tree_sitter)
        rows = sources[path]
        target = _unique_body(rows, item['symbol'])
        name = target[0].rsplit('.', 1)[-1]
        if sum(row[0].rsplit('.', 1)[-1] == name for row in rows) != 1:
            raise ValueError('Node execution target must have a unique callable leaf name in its file')
        row = {'path': path, 'symbol': target[0], 'name': name}
        if row in result:
            raise ValueError('Duplicate execution target')
        result.append(row)
    return result


# Coverage lives beside the disposable source tree. The existing runner still
# enforces command time/output budgets and rejects all source modifications.
NODE_EXECUTION_RUNNER = '''
import hashlib,os,tempfile
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname

def node_execution_report(directory, targets):
    rows = [{**target,'source_sha256':hashlib.sha256(Path(target['path']).read_bytes()).hexdigest(),
             'url_seen':False,'entered':False} for target in targets]
    locations = {}
    for row in rows:
        locations.setdefault(os.path.normcase(str(Path(row['path']).resolve())),[]).append(row)
    files, total = 0, 0
    for file in Path(directory).glob('*.json'):
        files += 1
        if files > 8 or file.stat().st_size > 4_000_000:
            raise RuntimeError('Node source execution coverage exceeded its file/byte budget')
        with file.open('rb') as stream:
            raw = stream.read(4_000_001)
        total += len(raw)
        if len(raw) > 4_000_000 or total > 16_000_000:
            raise RuntimeError('Node source execution coverage exceeded its byte budget')
        scripts = json.loads(raw).get('result')
        if not isinstance(scripts,list):
            raise RuntimeError('Node source execution coverage is malformed')
        for script in scripts:
            url = urlsplit(script.get('url',''))
            if url.scheme != 'file' or url.netloc not in ('','localhost'):
                continue
            path = os.path.normcase(str(Path(url2pathname(url.path)).resolve()))
            for row in locations.get(path,[]):
                row['url_seen'] = True
                candidates = [fn for fn in script.get('functions',[]) if fn.get('functionName') == row['name']]
                if len(candidates) > 1:
                    raise RuntimeError('Node source execution has ambiguous runtime callable names')
                if candidates:
                    ranges = candidates[0].get('ranges',[])
                    if not ranges or type(ranges[0].get('count')) is not int:
                        raise RuntimeError('Node source execution coverage has invalid function counts')
                    row['entered'] |= ranges[0]['count'] > 0
    if not files:
        raise RuntimeError('Node source execution coverage is unavailable; no pass established')
    return {'status':'observed' if all(row['entered'] for row in rows) else 'not_observed',
            'targets':rows,'coverage_files':files}
'''


def execution_summary(receipt):
    if (receipt.get('mode') != 'command_exit' or
            not receipt.get('inline_probe', '').startswith('node_targets = ')):
        return None
    items = receipt.get('runs', {}).get('current', {}).get('probe_diagnostics', {}).get('items', [])
    summary = next((row['value'] for row in items if isinstance(row.get('value'), dict)
                    and row['value'].get('kind') == 'node_execution_summary'), None)
    if (summary is None or type(summary.get('required_targets')) is not int or
            not 1 <= summary['required_targets'] <= 4 or
            summary.get('status') not in {'observed', 'not_observed', 'unavailable'}):
        return None
    targets = [row['value'] for row in items if isinstance(row.get('value'), dict)
               and row['value'].get('kind') == 'node_execution_target']
    return {**summary, 'targets': targets, 'targets_omitted': summary['required_targets'] - len(targets),
        'exhaustive': False, 'scope': 'V8 matching file URLs and unique callable entry counts during the selected '
        'Node command; current snapshot hashes checked. Transforms/source maps, branch outcomes, all inputs '
        'and uninstrumented processes are not established.'}

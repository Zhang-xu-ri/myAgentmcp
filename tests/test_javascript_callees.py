"""Forward navigation starts at a JS handler, with no index or JS execution."""
import time

import pytest

from myagent_mcp.code_context import SourcePacket
from myagent_mcp.engine import Engine
from myagent_mcp.javascript_callers import javascript_call_chains, javascript_same_file_callers


@pytest.fixture
def js(tmp_path):
    engine = Engine(tmp_path)
    try:
        runtime = engine.index.tree_sitter
        if not runtime or not all(runtime.can_parse(lang) for lang in ('javascript', 'typescript')):
            pytest.skip('requires JS/TS parsers')
        yield engine
    finally:
        engine.close()


def _trace(js, source, *, path='page.ts', target=None, direction='outgoing', **options):
    options.setdefault('deadline', time.monotonic() + 5)
    return javascript_call_chains(source, path, target or {'name': 'handleExport'},
                                  runtime=js.index.tree_sitter, direction=direction, **options)


@pytest.mark.parametrize('path', ['page.js', 'page.ts', 'page.tsx'])
def test_button_handler_to_download_keeps_flow_and_locations(js, path):
    source = """const handleExport = () => exportOrder('csv')
async function exportOrder(format) {
    if (format === 'csv') return await download(format)
    return preview()
}
async function download(type) {}
function preview() {}"""
    result = _trace(js, source, path=path)
    assert result['status'] == 'bounded'
    assert [row['name'] for row in result['callees']] == ['exportOrder']
    download, preview = result['chains']['paths']
    assert download['functions'] == ['handleExport', 'exportOrder', 'download']
    assert [site['line'] for site in download['sites']] == [1, 3]
    assert download['sites'][1]['target_line'] == 6
    assert download['branch_match'] == 'matched'
    assert preview['branch_match'] == 'excluded'
    assert download['async_steps'][-1]['awaited']
    assert download['parameter_flow'][1]['arguments'][0]['value'] == 'csv'


def test_both_directions_use_one_scan_and_preserve_caller_result(js, monkeypatch):
    import myagent_mcp.javascript_callers as callers
    source = 'function click(){handleExport()} function handleExport(){download()} function download(){}'
    before = javascript_same_file_callers(source, 'page.ts', {'name': 'handleExport'}, max_depth=4,
                                          runtime=js.index.tree_sitter, deadline=time.monotonic()+5)
    counted = []
    scan = callers._scan_references

    def count(*args, **kwargs):
        counted.append(1)
        return scan(*args, **kwargs)

    monkeypatch.setattr(callers, '_scan_references', count)
    result = _trace(js, source, direction='both')
    assert counted == [1]
    assert result['incoming'] == before
    assert result['outgoing']['chains']['paths'][0]['functions'] == ['handleExport', 'download']


def test_forward_uses_the_nearest_binding_and_excludes_uncalled_nested_bodies(js):
    source = """function send(){ wrong() }
function wrong() {}
function handleExport() {
  function unused(){ wrong() }
  function send() { download() }
  send()
}
function download() {}"""
    result = _trace(js, source)
    assert [row['functions'] for row in result['chains']['paths']] == [['handleExport', 'send', 'download']]
    assert result['callees'][0]['line'] == 5


def test_parameter_and_other_object_do_not_bind_to_bare_function(js):
    source = """function download(){ wrong() }
function wrong() {}
function handleExport(download){ download(); db.download() }"""
    result = _trace(js, source)
    assert not result['callees'] and not result['chains']['paths']
    assert [item['call_spelling'] for item in result['unresolved']] == ['download', 'db.download']


def test_forward_cross_file_explicit_reexport_and_alias(js, tmp_path, monkeypatch):
    source = "import { run as send } from '@/orders'\nfunction handleExport() { send(42) }"
    files = {'src/page.ts': source,
             'tsconfig.json': '{"compilerOptions":{"baseUrl":".","paths":{"@/*":["src/*"]}}}',
             'src/orders/index.ts': "export { exportOrder as run } from './service'",
             'src/orders/service.ts': "import download from '../api'\nexport function exportOrder(id){download(id)}",
             'src/api.ts': "export default (orderId: number) => http.post('/download', orderId)",
             'src/unrelated.ts': 'function download(){}'}
    for file, text in files.items():
        dest = tmp_path / file
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_text(text, encoding='utf8')
    packet = SourcePacket(js.workspace, max_chars=4000)
    packet.resolve_path_aliases = True
    monkeypatch.setattr('myagent_mcp.javascript_import_callers._paths', lambda *a: pytest.fail('repository scan'))
    result = _trace(js, source, path='src/page.ts', packet=packet)
    [row] = result['cross_file_chains']['paths']
    assert row['functions'] == ['handleExport', 'exportOrder', 'download']
    first, second = row['sites']
    assert (first['import_line'], first['local_name'], first['export_name']) == (1, 'send', 'run')
    assert first['target_file_path'] == 'src/orders/service.ts'
    assert first['reexports'][0]['file_path'] == 'src/orders/index.ts'
    assert second['target_file_path'] == 'src/api.ts'
    assert row['parameter_flow'][-1]['arguments'][0]['value'] == 42
    assert row['stop_reason'] == 'unresolved_callee'
    assert result['unresolved'][0]['call_spelling'] == 'http.post'
    assert 'src/unrelated.ts' not in packet.texts


def test_recursive_branch_does_not_hide_sibling_and_depth_is_bounded(js):
    source = """function handleExport(){ run(); flush() }
function run(){ handleExport() }
function flush(){}"""
    result = _trace(js, source)
    cycle, sibling = result['chains']['paths']
    assert cycle['functions'] == ['handleExport', 'run', 'handleExport']
    assert cycle['stop_reason'] == 'cycle' and sibling['functions'] == ['handleExport', 'flush']
    assert _trace(js, source, max_depth=1)['chains']['truncated_reasons'] == ['depth_limit']
    assert _trace(js, source, max_paths=1)['chains']['truncated_reasons'] == ['path_limit']
    assert not _trace(js, source, max_paths=0)['chains']['paths']


def test_callback_is_a_separate_candidate_and_cannot_displace_an_ordinary_call(js):
    source = """function handleExport(){ setTimeout(() => download(), 50); log() }
function log(){}
function download(){}"""
    result = _trace(js, source)
    assert [row['name'] for row in result['callees']] == ['log']
    [callback] = result['chains']['callback_paths']
    assert callback['resolution'] == 'candidate'
    assert callback['functions'] == ['handleExport', '<anonymous>', 'download']
    assert callback['sites'][0]['callback']['timing'] == 'async'
    assert _trace(js, source, max_paths=1)['chains']['paths'][0]['functions'] == ['handleExport', 'log']


def test_object_uses_exact_receiver_and_stable_key(js):
    source = """const service = { send: () => download() }
const db = { send() { wrong() } }
function handleExport(){ const k='send'; service[k](); db[unknown]() }
function download() {}
function wrong() {}"""
    result = _trace(js, source)
    assert result['chains']['paths'][0]['functions'] == ['handleExport', 'send', 'download']
    assert result['unresolved'][0]['reason'] == 'dynamic_key'


@pytest.mark.parametrize('mutation', ['api.send = other', 'const alias=api; alias.send = other'])
def test_member_mutation_is_not_a_proven_call(js, mutation):
    source = f"""const api={{send:original}}
function original(){{wrong()}}
function other(){{}}
function handleExport(){{ {mutation}; api.send() }}"""
    [row] = _trace(js, source)['chains']['paths']
    assert row['resolution'] == row['stop_reason'] == 'candidate'


def test_forward_import_reassignment_cannot_prove_old_target(js, tmp_path):
    (tmp_path / 'api.ts').write_text('export function send(){ stale() } send = replacement', encoding='utf8')
    source = "import { send } from './api'; function handleExport(){ send() }"
    result = _trace(js, source, packet=SourcePacket(js.workspace, max_chars=4000))
    [row] = result['cross_file_chains']['paths']
    assert row['stop_reason'] == row['resolution'] == 'candidate'
    assert not result['unresolved']


@pytest.mark.parametrize('files,reason', [
    ({'api.ts': 'function send(){}'}, 'export_not_found'),
    ({'api.ts': 'export function send(){}', 'api.js': 'export function send(){}'}, 'ambiguous_module'),
    ({'api.ts': "export {send} from './b'", 'b.ts': "export {send} from './api'"}, 'reexport_cycle'),
    ({'api.ts': 'export function send('}, 'syntax_error'),
    ({'api.ts': 'export function send(){}; export {send}'}, 'ambiguous_export'),
])
def test_unresolved_import_is_diagnosed_without_losing_valid_calls(js, tmp_path, files, reason):
    for path, text in files.items():
        (tmp_path / path).write_text(text, encoding='utf8')
    source = "import {send} from './api'; function handleExport(){send(); send(); log()} function log(){}"
    result = _trace(js, source, packet=SourcePacket(js.workspace, max_chars=4000))
    assert [row['reason'] for row in result['unresolved']] == [reason, reason]
    assert [row['name'] for row in result['callees']] == ['log']
    assert 'cross_file_chains' not in result
    if reason == 'syntax_error':
        assert result['chains']['files_skipped'] == 1 and result['chains']['truncated']


def test_forward_import_then_export_and_shadowed_import(js, tmp_path):
    (tmp_path / 'api.ts').write_text("import {run as local} from './other'; export {local as send}")
    (tmp_path / 'other.ts').write_text('export const run = () => {}')
    source = """import { send } from './api'
function handleExport(){ { const send = () => {}; send() } send() }"""
    result = _trace(js, source, packet=SourcePacket(js.workspace, max_chars=4000))
    assert result['chains']['paths'][0]['functions'] == ['handleExport', 'send']
    assert result['cross_file_chains']['paths'][0]['functions'] == ['handleExport', 'run']


def test_forward_failure_status_and_deadline(js):
    assert _trace(js, 'function handleExport(')['status'] == 'syntax_error'
    assert _trace(js, '')['status'] == 'target_not_found'
    assert _trace(js, 'function handleExport(){} function handleExport(){}')['status'] == 'ambiguous_target'
    result = _trace(js, 'function handleExport(){}', deadline=0)
    assert 'time_budget' in result['chains']['truncated_reasons']
    with pytest.raises(ValueError, match='direction'):
        _trace(js, '', direction='other')


def test_reassigned_entry_is_not_a_proven_start(js):
    source = "let handleExport = () => stale(); handleExport = () => newExport(); function stale(){}"
    result = _trace(js, source)
    assert result['callees'][0]['resolution'] == 'candidate'
    assert result['chains']['paths'][0]['resolution'] == 'candidate'


@pytest.mark.parametrize('mutation,expected', [('', 'lexical'), ('api.send = alternate;', 'candidate')])
def test_imported_object_checks_writes_in_both_files(js, tmp_path, mutation, expected):
    (tmp_path / 'api.ts').write_text('export const api = {send() {}}', encoding='utf8')
    source = "import { api } from './api'; " + mutation + "function handleExport(){ api.send() }"
    result = _trace(js, source, packet=SourcePacket(js.workspace, max_chars=4000))
    [row] = result['cross_file_chains']['paths']
    assert row['functions'] == ['handleExport', 'send'] and row['resolution'] == expected


def test_import_without_project_context_retains_the_lookup_key(js):
    source = "import {download as run} from './api'; function handleExport(){run()}"
    [row] = _trace(js, source)['unresolved']
    assert row['reason'] == 'source_packet_required'
    assert (row['specifier'], row['export_name'], row['local_name']) == ('./api', 'download', 'run')


def test_forward_alias_chain_and_cross_file_cycle(js, tmp_path):
    source = "import {send} from './api'; export function handleExport(){ const start=send; start() }"
    (tmp_path / 'page.ts').write_text(source, encoding='utf8')
    (tmp_path / 'api.ts').write_text("import {handleExport} from './page'; export function send(){handleExport()}")
    result = _trace(js, source, packet=SourcePacket(js.workspace, max_chars=4000))
    [row] = result['cross_file_chains']['paths']
    assert row['functions'] == ['handleExport', 'send', 'handleExport']
    assert row['stop_reason'] == 'cycle'
    assert result['cross_file_chains']['files_scanned'] == 2

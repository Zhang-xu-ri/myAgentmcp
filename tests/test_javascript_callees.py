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


@pytest.mark.parametrize('wrapper,local,call', [
    ('export const files = {upload: send}', 'files', 'files.upload'),
    ('export const upload = send', 'upload', 'upload'),
])
def test_forward_keeps_each_import_with_its_own_file(js, tmp_path, wrapper, local, call):
    source = f"import {{{local}}} from './bridge'\nfunction handleExport(){{ {call}('A') }}"
    (tmp_path / 'bridge.ts').write_text("// bridge\nimport {uploadFile as send} from './api'\n" + wrapper)
    (tmp_path / 'api.ts').write_text("// api\n\n\nexport function uploadFile(file){}")
    result = _trace(js, source, packet=SourcePacket(js.workspace, max_chars=4000))
    [row] = result['cross_file_chains']['paths']
    assert row['functions'] == ['handleExport', 'uploadFile']
    [site] = row['sites']
    assert (site['file_path'], site['import_line'], site['local_name'], site['specifier']) == (
        'page.ts', 1, local, './bridge')
    assert (site['export_name'], site['export_file_path'], site['export_line']) == (local, 'bridge.ts', 3)
    assert (site['target_file_path'], site['target_line']) == ('api.ts', 4)
    [binding] = site['binding_imports']
    assert (binding['file_path'], binding['import_line'], binding['local_name'], binding['specifier']) == (
        'bridge.ts', 2, 'send', './api')
    assert (binding['export_name'], binding['export_file_path'], binding['export_line']) == (
        'uploadFile', 'api.ts', 4)


def test_forward_reexports_stay_with_the_correct_binding(js, tmp_path):
    source = "import {run as start} from './index'\nfunction handleExport(){start()}"
    for name, text in {
        'index.ts': "export {run} from './bridge'",
        'bridge.ts': "// bridge\nimport {submit as local} from './service'\nexport const run = local",
        'service.ts': "import save from './barrel'\nexport const submit=save",
        'barrel.ts': "import api from './api'\nexport default api",
        'api.ts': "export default () => {}",
    }.items():
        (tmp_path / name).write_text(text, encoding='utf8')
    result = _trace(js, source, packet=SourcePacket(js.workspace, max_chars=4000))
    [row] = result['cross_file_chains']['paths']
    [site] = row['sites']
    assert row['functions'] == ['handleExport', 'save']
    assert (site['local_name'], site['specifier']) == ('start', './index')
    assert [(r['file_path'], r['specifier']) for r in site['reexports']] == [('index.ts', './bridge')]
    first, second = site['binding_imports']
    assert (first['file_path'], first['import_line'], first['specifier']) == ('bridge.ts', 2, './service')
    assert (second['file_path'], second['local_name'], second['specifier']) == ('service.ts', 'save', './barrel')
    [via] = second['reexports']
    assert (via['file_path'], via['import_line'], via['local_name'], via['specifier'], via['line']) == (
        'barrel.ts', 1, 'api', './api', 2)


def test_missing_second_import_keeps_page_evidence(js, tmp_path):
    source = "import {start} from './bridge'\nfunction handleExport(){start()}"
    (tmp_path / 'bridge.ts').write_text("// bridge\nimport save from './missing'\nexport const start = save")
    [site] = _trace(js, source, packet=SourcePacket(js.workspace, max_chars=4000))['unresolved']
    assert (site['file_path'], site['specifier'], site['import_line']) == ('page.ts', './bridge', 1)
    [via] = site['binding_imports']
    assert (via['file_path'], via['specifier'], via['import_line']) == ('bridge.ts', './missing', 2)
    assert site['reason'] == 'unresolved_module'


@pytest.mark.parametrize('cross', [False, True])
@pytest.mark.parametrize('register,method,arg_source', [
    ('task.then(done)', 'then', 'fulfilled_value'),
    ('setTimeout(done, 20, true)', 'setTimeout', 'timer_argument'),
    ('items.map(done)', 'map', 'element'),
])
def test_stable_alias_callback_agrees_in_both_directions(js, tmp_path, cross, register, method, arg_source):
    api = 'export async function uploadFile(file){}'
    head = "import {uploadFile as send} from './api'" if cross else api + '\nconst send = uploadFile'
    source = f"""{head}
function handleExport(task){{
  const step = send
  const done = step
  {register}
}}"""
    (tmp_path / 'api.ts').write_text(api, encoding='utf8')
    (tmp_path / 'page.ts').write_text(source, encoding='utf8')
    packet = SourcePacket(js.workspace, max_chars=4000)
    forward = _trace(js, source, packet=packet)
    reverse = _trace(js, api if cross else source, path='api.ts' if cross else 'page.ts',
                     direction='incoming', target={'name': 'uploadFile'}, packet=packet)
    assert not reverse['callers'] and not forward['callees']
    for result in (forward, reverse):
        group = result['cross_file_chains' if cross else 'chains']
        assert not group['paths'] and not group['truncated']
        [path] = group['callback_paths']
        assert path['functions'] == ['handleExport', 'uploadFile']
        assert path['resolution'] == 'candidate' and path['branch_match'] == 'unknown'
        [site] = path['sites']
        assert site['line'] == site['callback']['line'] == (5 if cross else 6)
        assert site['callback']['method'] == method
        [arg] = path['parameter_flow'][0]['arguments']
        assert arg['source'] == arg_source
        if method == 'setTimeout':
            assert arg['value'] is True


def test_reassigned_callback_alias_does_not_bind_to_old_target(js):
    source = """function uploadFile() {}
function other() {}
function handleExport(task){ let done = uploadFile; done = other; task.then(done) }"""
    reverse = _trace(js, source, direction='incoming', target={'name': 'uploadFile'})
    assert not reverse.get('chains', {}).get('callback_paths')
    forward = _trace(js, source)
    assert not forward['chains'].get('callback_paths')
    assert any(r['reason'] == 'unstable_callback_binding' for r in forward['unresolved'])


def test_alias_callback_respects_scopes_and_does_not_duplicate_direct_calls(js):
    source = """function uploadFile() {}
const done = uploadFile
function shadow(task, done) { task.then(done) }
function fake(setTimeout) { setTimeout(done, 1) }
function wrapped(task) { task.then(done()) }
function schedule(task) { task.then(done, done) }
function custom() { const db = {then(){}}; db.then(done) }"""
    reverse = _trace(js, source, direction='incoming', target={'name': 'uploadFile'})
    assert [c['name'] for c in reverse['callers']] == ['wrapped']
    chains = reverse['chains']
    assert [p['functions'][0] for p in chains['paths']] == ['wrapped']
    assert [(p['functions'][0], p['sites'][0]['callback']['position']) for p in chains['callback_paths']] == [
        ('schedule', 1), ('schedule', 2)]


@pytest.mark.parametrize('mutate', [False, True])
def test_wrapped_function_alias_callback_keeps_page_and_bridge_separate(js, tmp_path, mutate):
    api = 'export function uploadFile(file){}'
    page = """import {files} from './bridge'
function handleExport(task) {
  const done = files.upload
  task.then(done)
}"""
    wrong = "import {files} from './bridge'; function wrong(task){task.then(files)}"
    bridge = "// header\nimport {uploadFile as send} from './api'\nexport const files = {upload:send}"
    if mutate:
        bridge += '\nfiles.upload = other'
    for name, source in [('api.ts', api), ('bridge.ts', bridge), ('page.ts', page), ('wrong.ts', wrong)]:
        (tmp_path / name).write_text(source, encoding='utf8')
    packet = SourcePacket(js.workspace, max_chars=4000)
    forward = _trace(js, page, packet=packet)
    reverse = _trace(js, api, path='api.ts', direction='incoming', target={'name': 'uploadFile'}, packet=packet)
    for result in (forward, reverse):
        callbacks = result.get('cross_file_chains', {}).get('callback_paths', [])
        if mutate:
            assert not callbacks
            continue
        [row] = callbacks
        assert row['resolution'] == 'candidate' and row['functions'] == ['handleExport', 'uploadFile']
        [site] = row['sites']
        assert (site['file_path'], site['local_name'], site['import_line']) == ('page.ts', 'files', 1)
        assert site['callback']['method'] == 'then'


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


@pytest.mark.parametrize('direction', ['incoming', 'outgoing'])
@pytest.mark.parametrize('update', ['opts.flag = true', 'const alias=opts; alias.flag=true', 'change(opts)'])
@pytest.mark.parametrize('suspended', [True, False])
def test_async_object_evidence_is_valid_only_until_suspension(js, direction, update, suspended):
    source = f"""function handleExport() {{
  const opts = {{flag:false}}
  check(opts)
  {update}
}}
async function check(opts) {{
  {'await pause()' if suspended else ''}
  if (opts.flag) download(opts.flag)
  {'' if suspended else 'await pause()'}
}}
function download(flag) {{}}"""
    target = {'name': 'download' if direction == 'incoming' else 'handleExport'}
    [row] = _trace(js, source, target=target, direction=direction)['chains']['paths']
    assert row['branch_match'] == ('unknown' if suspended else 'excluded')
    assert row['parameter_flow'][0]['arguments'][0]['fields']['flag']['value'] is False
    assert row['parameter_flow'][-1]['arguments'][0]['status'] == ('unknown' if suspended else 'known')


@pytest.mark.parametrize('update', ['', 'opts.other = true', 'const view = opts.flag'])
def test_unaffected_field_and_copied_primitive_survive_await(js, update):
    source = f"""function handleExport() {{
  const opts = {{flag:false}}
  check(opts, opts.flag)
  {update}
}}
async function check(opts, saved) {{
  await pause()
  if (opts.flag) download(saved)
}}
function download(flag) {{}}"""
    [row] = _trace(js, source)['chains']['paths']
    assert row['branch_match'] == 'excluded'
    assert row['parameter_flow'][-1]['arguments'][0]['value'] is False


def test_async_dynamic_key_cannot_exclude_changed_target(js):
    source = """function handleExport(){const opts={kind:'preview'}; relay(opts); opts.kind='upload'}
function relay(opts){ check(opts) }
async function check(opts){ await pause(); actions[opts.kind]() }
const actions={upload:download, preview:preview}
function download(){}
function preview(){}"""
    for name in ('download', 'preview'):
        result = _trace(js, source, direction='incoming', target={'name': name})
        [row] = result['chains']['paths']
        assert row['resolution'] == 'candidate'
        assert 'key_value' not in row['sites'][-1]['dispatch']


@pytest.mark.parametrize('init,read,expected', [
    ('opts', 'copy.flag', 'unknown'),
    ('opts.flag', 'copy', 'excluded'),
])
def test_local_copy_before_await_distinguishes_object_and_primitive(js, init, read, expected):
    source = f"""function handleExport(){{const opts={{flag:false}}; check(opts); opts.flag=true}}
async function check(opts) {{
  const copy = {init}
  await pause()
  if ({read}) download({read})
}}
function download(flag) {{}}"""
    [row] = _trace(js, source)['chains']['paths']
    assert row['branch_match'] == expected
    assert row['parameter_flow'][-1]['arguments'][0].get('value') is (False if expected == 'excluded' else None)


def test_async_nested_argument_is_still_shared_with_caller(js):
    source = """function handleExport(){const opts={data:{flag:false}}; check(opts.data); opts.data.flag=true}
async function check(data) {await ready(); if (data.flag) download(data.flag)}
function download(flag) {}"""
    [row] = _trace(js, source)['chains']['paths']
    assert row['branch_match'] == 'unknown'
    assert row['parameter_flow'][-1]['arguments'][0]['status'] == 'unknown'


@pytest.mark.parametrize('direction', ['incoming', 'outgoing'])
@pytest.mark.parametrize('update,expected', [
    ('opts.a.b.flag = true', 'unknown'), ('mutate(opts.a)', 'unknown'),
    ('const alias = opts; alias.a.b.flag = true', 'unknown'), ('opts.a.b.other = true', 'excluded'),
    ('opts.a.b.enable()', 'unknown'), ('[opts.a.b.flag] = [true]', 'unknown'),
    ('({value:opts.a.b.flag} = {value:true})', 'unknown'),
])
def test_async_deep_field_is_checked_on_the_forwarded_object(js, direction, update, expected):
    source = f"""function handleExport() {{
  const opts = {{a: {{b: {{flag: false, enable: function(){{this.flag=true}}}}}}}}
  check(opts.a.b);
  {update}
}}
async function check(data) {{ await ready(); if (data.flag) download(data.flag) }}
function download(flag) {{}}"""
    target = {'name': 'download' if direction == 'incoming' else 'handleExport'}
    [row] = _trace(js, source, target=target, direction=direction)['chains']['paths']
    assert row['branch_match'] == expected
    assert row['parameter_flow'][0]['arguments'][0]['fields']['flag']['value'] is False
    assert row['parameter_flow'][-1]['arguments'][0].get('value') is (False if expected == 'excluded' else None)


@pytest.mark.parametrize('update', ["opts.a.b.kind = 'upload'", "opts.a.b.change()", "[opts.a.b.kind] = ['upload']"])
def test_changed_nested_key_does_not_select_the_old_action(js, update):
    source = """function handleExport() {
  const opts = {a:{b:{kind:'preview',change:function(){this.kind='upload'}}}}
  check(opts.a.b);
""" + update + """
}
async function check(data){ await ready(); actions[data.kind]() }
const actions = {upload: download, preview: preview}
function download(){}
function preview(){}"""
    for name in ('download', 'preview'):
        [row] = _trace(js, source, direction='incoming', target={'name': name})['chains']['paths']
        assert row['resolution'] == 'candidate'
        assert 'key_value' not in row['sites'][-1]['dispatch']


@pytest.mark.parametrize('direction', ['incoming', 'outgoing'])
@pytest.mark.parametrize('timer', ['setTimeout', 'setInterval'])
@pytest.mark.parametrize('argument,read,expected', [
    ('opts', 'data.flag', 'unknown'), ('opts.flag', 'data', 'excluded'),
])
def test_timer_forwarding_distinguishes_objects_from_copied_values(js, direction, timer, argument, read, expected):
    source = f"""function handleExport(){{ const opts={{flag:false}}; relay(opts); opts.flag=true }}
function relay(opts){{ {timer}(check, 10, {argument}) }}
function check(data){{ if ({read}) download({read}) }}
function download(flag){{}}"""
    target = {'name': 'download' if direction == 'incoming' else 'handleExport'}
    [row] = _trace(js, source, target=target, direction=direction)['chains']['callback_paths']
    assert row['branch_match'] == expected
    assert row['sites'][-1]['branch_match'] == expected
    assert row['parameter_flow'][-1]['arguments'][0].get('value') is (False if expected == 'excluded' else None)


@pytest.mark.parametrize('remote', [False, True])
@pytest.mark.parametrize('update,stable', [
    ('', True), ('alias.remove = other', True), ("api['remove'] = other", True),
    ('alias.upload = other', False), ('alias[key] = other', False), ('mutate(alias)', False),
])
def test_callback_receiver_alias_checks_the_selected_property(js, tmp_path, remote, update, stable):
    api = "function uploadFile(){}; export const api = { upload:uploadFile, remove(){} }"
    if remote:
        (tmp_path / 'api.ts').write_text(api, encoding='utf8')
        api = "import {api} from './api'"
    source = f"""{api}
function handleExport(task) {{
  const alias = api
  {update}
  const done = alias.upload
  task.then(done)
}}"""
    result = _trace(js, source, packet=SourcePacket(js.workspace, max_chars=4000))
    group = 'cross_file_chains' if remote else 'chains'
    paths = result.get(group, {}).get('callback_paths', [])
    if stable:
        [row] = paths
        assert row['functions'] == ['handleExport', 'uploadFile']
        assert row['resolution'] == 'candidate'
    else:
        assert not paths
        assert any(r['reason'] == 'unstable_callback_binding' for r in result['unresolved'])


def test_callback_stability_cache_is_per_property(js):
    source = """function uploadFile() {}
function removeFile() {}
const api = {upload: uploadFile, remove: removeFile}
api.remove = other
function handleExport(task) {
  const stale = api.remove, done = api.upload
  task.then(stale)
  task.then(done)
}"""
    result = _trace(js, source)
    [row] = result['chains']['callback_paths']
    assert row['functions'] == ['handleExport', 'uploadFile']
    assert any(r['reason'] == 'unstable_callback_binding' for r in result['unresolved'])


@pytest.mark.parametrize('args,read,expected', [
    ('opts, await token()', 'x.flag', 'unknown'), ('opts.flag, await token()', 'x', 'excluded'),
    ('opts, token()', 'x.flag', 'excluded'),
])
def test_suspension_between_arguments_keeps_only_primitive_snapshots(js, args, read, expected):
    source = f"""function handleExport() {{ const opts={{flag:false}}; check(opts); opts.flag=true }}
async function check(opts) {{ relay({args}) }}
function relay(x, token) {{ if ({read}) download({read}) }}
function download(flag) {{}}"""
    [row] = _trace(js, source)['chains']['paths']
    assert row['branch_match'] == expected
    assert row['parameter_flow'][-1]['arguments'][0].get('value') is (False if expected == 'excluded' else None)


@pytest.mark.parametrize('target', [{'qualified_name': 'api.upload'}, {'object_name': 'api'}])
def test_local_receiver_does_not_hide_module_method(js, target):
    source = """function upload() { wrong() }
function wrong() {}
function save() {}
export const api = {upload() { save() }}
function submit() { api.upload() }
function local() { const api = {upload: wrong}; api.upload() }
function free() { upload() }"""
    result = _trace(js, source, target={'name': 'upload', **target}, direction='both')
    assert [r['name'] for r in result['incoming']['callers']] == ['submit']
    assert [r['name'] for r in result['outgoing']['callees']] == ['save']


@pytest.mark.parametrize('capture', [
    'const done = api.upload; api.upload = other',
    'api.retry = other; const done = api.upload',
])
@pytest.mark.parametrize('local', [True, False])
def test_callback_uses_property_at_capture_time(js, capture, local):
    source = f"""function uploadFile() {{}}
function other() {{}}
const api = {{upload:uploadFile, retry:uploadFile}}
{'' if local else capture}
function handleExport(task) {{ {capture if local else ''}; task.then(done) }}"""
    for name, direction in [('handleExport', 'outgoing'), ('uploadFile', 'incoming')]:
        result = _trace(js, source, target={'name': name}, direction=direction)
        [row] = result['chains']['callback_paths']
        assert row['functions'] == ['handleExport', 'uploadFile'] and row['resolution'] == 'candidate'


@pytest.mark.parametrize('shared', [True, False])
@pytest.mark.parametrize('call', ['done(x)', 'const box = {done}; box.done(x)'])
def test_repeated_capture_after_method_replacement(js, shared, call):
    create = 'const api = {send: uploadFile}'
    source = f"""function uploadFile(x) {{ if (x === 'second') report() }}
function report() {{}}
function other() {{}}
{create if shared else ''}
function submit(x) {{
  {'' if shared else create}
  const done = api.send
  api.send = other
  {call}
}}
function handleExport() {{ submit('first'); submit('second') }}"""
    rows = _trace(js, source)['chains']['paths']
    assert len(rows) == 2
    if shared:
        assert all(r['resolution'] == 'candidate' and r.get('branch_match') != 'matched' for r in rows)
    else:
        assert [r['branch_match'] for r in rows] == ['excluded', 'matched']

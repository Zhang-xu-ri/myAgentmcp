"""Same-file JS/TS call sites, resolved without running user code."""

import time

import pytest

from myagent_mcp.code_context import SourcePacket
from myagent_mcp.engine import Engine
from myagent_mcp.javascript_callers import javascript_same_file_callers, local_inbound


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


def _lookup(js, source, *, path='api.ts', first=1, last=1, parameter=None):
    target = dict(name='uploadFile', start_line=first, end_line=last)
    runtime, deadline = js.index.tree_sitter, time.monotonic() + 5
    packet = SourcePacket(js.workspace, max_chars=4000)
    packet.texts[path] = source
    result = javascript_same_file_callers(source, path, target, runtime=runtime, deadline=deadline)
    match = local_inbound(packet, path, target['name'], parameter, runtime, deadline, target, same_file=True)
    return result['callers'], list(match[2]) if match else []


@pytest.mark.parametrize('path', ['api.js', 'api.ts', 'api.tsx'])
def test_direct_callers_have_separate_declaration_and_call_positions(js, path):
    source = """function uploadFile(file) {}
function submit() {
  return uploadFile(file)
}
const retry = () => uploadFile(file)
function other() { return db.uploadFile(file) }
function mock(uploadFile) { return uploadFile(file) }
"""
    callers, sites = _lookup(js, source, path=path)
    assert [c['name'] for c in callers] == ['submit', 'retry']
    assert [(c['line'], c['call_line'], c['call_column']) for c in callers] == [(2, 3, 9), (5, 5, 20)]
    assert all(c['file_path'] == path and c['call_spelling'] == 'uploadFile'
               and c['identity_unverified'] and c['resolution'] == 'lexical' for c in callers)
    assert [(s[1], s[3]) for s in sites] == [(3, 'submit'), (5, 'retry')]


def test_only_immediate_function_owns_call_even_on_one_line(js):
    source = """function uploadFile() {} function submit() {
  function check() { uploadFile() }
  check()
}
function retry() { uploadFile() }"""
    callers, sites = _lookup(js, source)
    assert [c['name'] for c in callers] == ['check', 'retry']
    assert [s[3] for s in sites] == ['check', 'retry']
    callers, sites = _lookup(js, 'function uploadFile() {} const submit = () => uploadFile()')
    assert [c['name'] for c in callers] == ['submit']
    assert [s[3] for s in sites] == ['submit']


@pytest.mark.parametrize('signature', ['file => file', '(file: File) => file', 'function(file) { return file }'])
def test_variable_function_target_keeps_argument_slot(js, signature):
    source = f"export const uploadFile = {signature}\nconst submit = () => uploadFile(row.file)"
    callers, [site] = _lookup(js, source, parameter='file')
    assert [c['name'] for c in callers] == ['submit']
    assert (site[3], site[5]) == ('submit', 'uploadFile') and 'row.file' in site[6]


def test_block_binding_does_not_hide_calls_outside_it(js):
    source = """function uploadFile() {}
function submit() {
  if (skip) { const uploadFile = mock; uploadFile() }
  try {} catch (uploadFile) { uploadFile() }
  for (const uploadFile of tasks) { uploadFile() }
  uploadFile()
}
function retry() { uploadFile(); if (skip) { var uploadFile = mock } }
function run({action: uploadFile}) { uploadFile() }
function other({uploadFile: renamed}) { uploadFile() }"""
    callers, sites = _lookup(js, source)
    assert [c['name'] for c in callers] == ['submit', 'other']
    assert [(s[3], s[1]) for s in sites] == [('submit', 6), ('other', 10)]


def test_nested_target_uses_its_own_declaration_and_hoisting(js):
    source = """function uploadFile() {}
function submit() {
  uploadFile()
  function uploadFile() {}
}
function retry() { uploadFile() }"""
    for line, expected in [(1, 'retry'), (4, 'submit')]:
        callers, sites = _lookup(js, source, first=line, last=line)
        assert [c['name'] for c in callers] == [expected]
        assert [s[3] for s in sites] == [expected]


def test_anonymous_callback_is_not_a_direct_call_from_submit(js):
    source = """function uploadFile() {}
function submit(items) {
  items.map(item => uploadFile(item))
}"""
    callers, [site] = _lookup(js, source)
    assert 'submit' not in [c['name'] for c in callers]
    assert site[3:5] == (None, 3)


def test_reassigned_function_is_only_a_candidate(js):
    source = """function uploadFile() {}
uploadFile = replacement
function submit() { uploadFile() }"""
    [caller], sites = _lookup(js, source)
    assert caller['resolution'] == 'candidate' and caller['identity_unverified']
    assert not sites


def test_default_values_and_nested_writes_do_not_rebind_outer_function(js):
    source = """function uploadFile(file) { return file }
function submit(fn = uploadFile) { return uploadFile(item) }
const mock = uploadFile => { uploadFile = other; uploadFile() }
const page = { retry() { return uploadFile(item) } }
"""
    callers, sites = _lookup(js, source)
    assert [c['name'] for c in callers] == ['submit', 'retry']
    assert [s[3] for s in sites] == ['submit', 'retry']


def test_typescript_signature_names_do_not_bind_runtime_calls(js):
    source = """function uploadFile() {}
type Send = (uploadFile: string) => void
interface Uploader { send(uploadFile: string): void }
function submit() { uploadFile() }"""
    [caller], [site] = _lookup(js, source)
    assert caller['resolution'] == 'lexical' and site[3] == 'submit'


def test_renamed_import_does_not_shadow_the_local_function(js):
    source = """import {uploadFile as remote} from './other'
function uploadFile(file) { return file }
function submit(file) { return uploadFile(file) }
function retry(file) { return remote(file) }"""
    [caller], [site] = _lookup(js, source, first=2, last=2)
    assert caller['name'] == site[3] == 'submit' and caller['resolution'] == 'lexical'


def test_bare_calls_are_not_evidence_for_a_method_of_the_same_name(js):
    source = """const service = { uploadFile() {} }
function submit() { uploadFile() }"""
    assert _lookup(js, source) == ([], [])


def test_incomplete_scans_do_not_confirm_bindings(js):
    source = 'function uploadFile() {}\nfunction submit() { uploadFile() }\n' + 'value();' * 5100
    result = javascript_same_file_callers(source, 'api.js', {'name': 'uploadFile'}, runtime=js.index.tree_sitter,
                                          deadline=time.monotonic()+5)
    assert result == {'callers': [], 'status': 'time_or_node_budget'}


def test_body_var_does_not_shadow_call_in_parameter_default(js):
    source = """function uploadFile() {}
function submit(file = uploadFile()) {
  var uploadFile = mock
  uploadFile()
}"""
    [caller], [site] = _lookup(js, source)
    assert caller['call_line'] == site[1] == 2


def test_same_line_calls_keep_argument_sites_and_utf8_columns(js):
    source = """function uploadFile(file) {}
function submit() { /* 上传 */ uploadFile(one); uploadFile(two) }"""
    [caller], sites = _lookup(js, source, parameter='file')
    assert caller['call_column'] == source.splitlines()[1].encode().index(b'uploadFile')
    assert len(sites) == 2 and 'one' in sites[0][6] and 'two' in sites[1][6]


def test_one_scan_can_resolve_multiple_names(js):
    from myagent_mcp.javascript_callers import _direct_calls, _scan_references, _source_tree

    source = """function uploadFile() {}
const retry = () => uploadFile()
function submit() { retry() }"""
    deadline = time.monotonic() + 5
    root, _ = _source_tree(source, 'api.ts', js.index.tree_sitter, deadline)
    scan = _scan_references(root, deadline)
    for name, at in [(b'uploadFile', 2), (b'retry', 3)]:
        direct, resolution = _direct_calls(scan, name, None, deadline)
        assert resolution == 'lexical'
        assert [call.start_point.row+1 for call, _ in direct[2]] == [at]


def test_source_entry_points_agree_on_an_arrow_target(js, tmp_path):
    from myagent_mcp.repository_question import source_question
    from myagent_mcp.services import code_context

    (tmp_path / 'api.ts').write_text("""export const uploadFile = file => file
function submit() {
  function check() { return uploadFile(item) }
  return check()
}
function mock(uploadFile) { return uploadFile(fake) }
""", encoding='utf8')
    data = code_context(js, 'api.ts', symbol='uploadFile', mode='source')['data']
    assert [c['name'] for c in data['test_evidence']['javascript_same_file_callers']] == ['check']
    data = source_question(js, '谁调用了 uploadFile，分别传入了什么参数？', path='api.ts')['data']
    assert data['caller_lookup']['sites'] == 1
    assert '`check`' in data['answer'] and 'uploadFile(item)' in data['answer']


def test_navigation_reuses_packet_tree_and_respects_limits(js):
    from myagent_mcp.javascript_callers import _module

    packet = SourcePacket(js.workspace, max_chars=4000)
    source = 'function uploadFile() {}\n' + ''.join(f'function f{i}() {{ uploadFile() }}\n' for i in range(10))
    packet.texts['api.js'] = source
    deadline = time.monotonic()+5
    _module(packet, 'api.js', js.index.tree_sitter, deadline)
    target = dict(name='uploadFile', start_line=1, end_line=1)
    result = javascript_same_file_callers(source, 'api.js', target, runtime=None, deadline=deadline,
                                          trees=packet.js_binding_trees)
    assert [c['name'] for c in result['callers']] == [f'f{i}' for i in range(6)]
    result = javascript_same_file_callers(source, 'api.js', target, runtime=None, deadline=0,
                                          trees=packet.js_binding_trees)
    assert result == {'callers': [], 'status': 'parse_budget'}


def test_cached_tree_must_match_current_source_and_offsets(js):
    trees = {}
    def lookup(source):
        data = javascript_same_file_callers(source, 'api.ts', {'name': 'uploadFile'},
                                            runtime=js.index.tree_sitter, deadline=time.monotonic()+5, trees=trees)
        return [(r['name'], r['call_line']) for r in data['callers']]
    src = '  function uploadFile() {}\nfunction submit() { uploadFile() }'
    assert lookup(src) == [('submit', 2)]
    tree = trees['api.ts']
    assert lookup(src) == [('submit', 2)] and trees['api.ts'] is tree
    assert lookup(src.replace('submit', 'resend')) == [('resend', 2)]
    assert lookup('\n' + src[1:].replace('submit', 'resend')) == [('resend', 3)]


def _chains(js, source, *, path='api.ts', max_depth=4, max_paths=6):
    return javascript_same_file_callers(
        source, path, {'name': 'uploadFile'}, runtime=js.index.tree_sitter,
        deadline=time.monotonic()+5, max_depth=max_depth, max_paths=max_paths)['chains']


def test_chains_resolve_exact_nested_declarations_in_one_walk(js, monkeypatch):
    from myagent_mcp import javascript_callers

    source = """function uploadFile() {}
function check() {}
function other() { check() }
function submit() { const check = () => uploadFile(); check() }
function retry() { function check() { uploadFile() } check() }
function mock(check) { check() }"""
    scans = []
    original = javascript_callers._scan_references

    def scan(*args, **kwargs):
        scans.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(javascript_callers, '_scan_references', scan)
    chains = _chains(js, source)
    assert len(scans) == 1 and not chains['truncated']
    assert [p['functions'] for p in chains['paths']] == [
        ['submit', 'check', 'uploadFile'], ['retry', 'check', 'uploadFile']]
    assert all(p['resolution'] == 'lexical' for p in chains['paths'])
    assert [(s['line'], s['column']) for s in chains['paths'][0]['sites']] == [
        (4, source.splitlines()[3].rindex('check()')), (4, source.splitlines()[3].index('uploadFile'))]


def test_shared_callers_keep_both_paths_and_distinct_call_sites(js):
    source = """function uploadFile() {}
const left = () => uploadFile()
const right = function() { uploadFile() }
function submit() { left(); right() }
function run() { /* 提交 */ submit(); submit() }"""
    paths = _chains(js, source)['paths']
    assert [p['functions'] for p in paths] == [
        ['run', 'submit', side, 'uploadFile'] for side in ('left', 'left', 'right', 'right')]
    line = source.splitlines()[-1].encode()
    assert [p['sites'][0]['column'] for p in paths[:2]] == [line.index(b'submit'), line.rindex(b'submit')]


def test_cycles_stop_on_the_current_path_only(js):
    source = """function uploadFile() { uploadFile(); check() }
function check() { uploadFile() }
function submit() { check() }"""
    paths = _chains(js, source)['paths']
    assert [(p['functions'], p['stop_reason']) for p in paths] == [
        (['uploadFile', 'uploadFile'], 'cycle'),
        (['uploadFile', 'check', 'uploadFile'], 'cycle'),
        (['submit', 'check', 'uploadFile'], 'no_local_caller')]


def test_repeated_name_in_different_scopes_is_not_a_cycle(js):
    source = """function uploadFile() {}
function check() { uploadFile() }
function run() { const uploadFile = () => check(); uploadFile() }"""
    [path] = _chains(js, source)['paths']
    assert path['functions'] == ['run', 'uploadFile', 'check', 'uploadFile']
    assert path['stop_reason'] == 'no_local_caller'


@pytest.mark.parametrize('path', ['api.js', 'api.ts'])
def test_class_field_arrows_keep_member_names_and_positions(js, path):
    source = """function uploadFile(file) {}
function check(file) { uploadFile(file) }
class Uploader {
  submit =
    file => uploadFile(file)
  static retry = async file => check(file)
}
function submit() {}
function retry() {}
function unrelated() { submit(); retry() }"""
    callers, sites = _lookup(js, source, path=path)
    assert [(c['name'], c['line'], c['call_line']) for c in callers] == [('check', 2, 2), ('submit', 4, 5)]
    assert [(s[3], s[4]) for s in sites] == [('check', 2), ('submit', 4)]
    paths = _chains(js, source, path=path)['paths']
    assert [p['functions'] for p in paths] == [['retry', 'check', 'uploadFile'], ['submit', 'uploadFile']]
    assert all(p['stop_reason'] == 'member' for p in paths)


@pytest.mark.parametrize('path', ['api.js', 'api.ts'])
def test_instance_initializers_do_not_run_when_the_class_is_declared(js, path):
    source = """function uploadFile() {}
function check() { uploadFile() }
function build() { class X { value = check(); static ready = check() } return X }
function run() { return build() }"""
    instance, static = _chains(js, source, path=path)['paths']
    assert instance['stop_reason'] == 'instance_field' and 'build' not in instance['functions']
    assert static['functions'] == ['run', 'build', 'check', 'uploadFile']

    source = """function uploadFile() {}
function build() {
  class X { value = uploadFile(); static { uploadFile() } [uploadFile()] = 1 }
}"""
    callers, sites = _lookup(js, source, path=path)
    assert [c['name'] for c in callers] == ['build']
    assert [s[3] for s in sites] == ['<instance_field>', '<class_static_block>', 'build']


def test_chains_stop_at_callbacks_members_and_module_scope(js):
    source = """function uploadFile() {}
function process(items) { items.map(x => uploadFile(x)) }
const api = { check() { uploadFile() }, send: () => uploadFile() }
function check() {}
function send() {}
function wrong() { check(); send() }
uploadFile()"""
    paths = _chains(js, source)['paths']
    assert [p['stop_reason'] for p in paths] == ['anonymous_callback', 'member', 'member', 'module_scope']
    assert all(len(p['functions']) == 2 for p in paths)


def test_reassigned_intermediate_is_only_a_candidate(js):
    source = """function uploadFile() {}
function check() { uploadFile() }
check = mock
function submit() { check() }
function run() { submit() }"""
    [path] = _chains(js, source)['paths']
    assert path['functions'] == ['submit', 'check', 'uploadFile']
    assert path['resolution'] == path['stop_reason'] == 'candidate'


def test_depth_and_path_limits_report_incomplete_chains(js):
    source = """function uploadFile() {}
function check() { uploadFile() }
function submit() { check() }
function run() { submit() }
function retry() { check() }"""
    depth = _chains(js, source, max_depth=2)
    assert depth['truncated'] and depth['paths'][0]['stop_reason'] == 'depth_limit'
    assert depth['paths'][0]['functions'] == ['submit', 'check', 'uploadFile']
    assert depth['paths'][1]['stop_reason'] == 'no_local_caller'
    limited = _chains(js, source, max_paths=1)
    assert limited['truncated'] and len(limited['paths']) == 1
    assert not _chains(js, source, max_paths=2, max_depth=3)['truncated']


def test_mcp_context_shows_chains_separately_from_direct_callers(js, tmp_path):
    import asyncio
    from myagent_mcp.server import create_server

    (tmp_path / 'api.ts').write_text("""export function uploadFile() {}
function check() { uploadFile() }
function submit() { check() }
""", encoding='utf8')
    server, engine = create_server(str(tmp_path), auto_index=False)
    try:
        def lookup(**options):
            params = {'path': 'api.ts', 'symbol': 'uploadFile', 'mode': 'source', **options}
            _, result = asyncio.run(server.call_tool('code_context', params))
            assert not result['error']
            return result['data']

        full = lookup(response_detail='full')['test_evidence']
        assert [r['name'] for r in full['javascript_same_file_callers']] == ['check']
        chains = full['javascript_same_file_chains']
        assert chains['paths'][0]['functions'] == ['submit', 'check', 'uploadFile']
        assert lookup()['test_search']['javascript_same_file_chains'] == chains
        assert 'javascript_same_file_chains' not in lookup(max_related=0)['test_search']
        isolated = lookup(response_detail='full', max_related=0)['test_evidence']
        assert 'javascript_same_file_callers' not in isolated
        assert 'javascript_same_file_chains' not in isolated
        assert 'check' not in isolated['query_names']
    finally:
        engine.close()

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
    assert limited['truncated_reasons'] == ['path_limit']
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


def _cross_context(js, files, *, path='api.ts', **options):
    from myagent_mcp.services import code_context

    for name, content in files.items():
        file = js.workspace.root / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(content, encoding='utf8')
    result = code_context(js, path, symbol='uploadFile', mode='source', **options)
    assert not result['error']
    return result['data']['test_evidence']


def test_imported_chains_follow_aliases_and_default_exports_across_directories(js):
    evidence = _cross_context(js, {
        'api.ts': 'export const uploadFile = (file: string) => file',
        'services/check.ts': """import { uploadFile as send } from '../api.js'
export default function check(file: string) { return send(file) }
function mock(send) { send(fake) }""",
        'pages/form.js': """import validate from '../services/check'
const submit = file => validate(file)
function click() { submit(row) }""",
    })
    assert 'javascript_same_file_callers' not in evidence and 'javascript_same_file_chains' not in evidence
    [chain] = evidence['javascript_cross_file_chains']['paths']
    assert chain['functions'] == ['click', 'submit', 'check', 'uploadFile']
    assert [(s['file_path'], s['line']) for s in chain['sites']] == [
        ('pages/form.js', 3), ('pages/form.js', 2), ('services/check.ts', 2)]
    assert [(s['local_name'], s['export_name'], s['import_line']) for s in chain['sites'][1:]] == [
        ('validate', 'default', 1), ('send', 'uploadFile', 1)]


def test_cross_file_lookup_can_start_with_local_call_and_end_at_a_member(js):
    evidence = _cross_context(js, {
        'api.ts': """function uploadFile() {}
const check = () => uploadFile()
export {check as validate}""",
        'form.js': """import {validate as check} from './api'
class Uploader { submit = () => check() }
function submit() {}
function unrelated() { submit() }""",
    })
    [local] = evidence['javascript_same_file_chains']['paths']
    [chain] = evidence['javascript_cross_file_chains']['paths']
    assert local['functions'] == ['check', 'uploadFile']
    assert chain['functions'] == ['submit', 'check', 'uploadFile']
    assert chain['stop_reason'] == 'member'
    assert chain['sites'][0]['export_line'] == 3


def test_cross_file_calls_require_matching_value_import_and_exact_scope(js):
    evidence = _cross_context(js, {
        'api.ts': 'export function uploadFile() {}',
        'other.ts': 'export function uploadFile() {}',
        'wrong.ts': "import {uploadFile} from './other'; function wrong() { uploadFile() }",
        'types.ts': "import type {uploadFile} from './api'; function wrong() { uploadFile() }",
        'bad.ts': "import {type uploadFile} from './api'; function wrong() { uploadFile() }",
        'good.ts': """import {uploadFile} from './api'
function submit() { uploadFile() }
function mock(uploadFile) { uploadFile() }
function fake() { const uploadFile = other; uploadFile() }
function wrong() { obj.uploadFile() }""",
    })
    [chain] = evidence['javascript_cross_file_chains']['paths']
    assert chain['functions'] == ['submit', 'uploadFile']
    assert chain['sites'][0]['file_path'] == 'good.ts'


def test_cross_file_cycles_leave_other_entries_reachable(js):
    evidence = _cross_context(js, {
        'api.ts': "import {check} from './service'; export function uploadFile() { check() }",
        'service.ts': "import {uploadFile} from './api'; export function check() { uploadFile() }",
        'page.ts': "import {check} from './service'; function click() { check() }",
    })
    paths = evidence['javascript_cross_file_chains']['paths']
    assert {(tuple(p['functions']), p['stop_reason']) for p in paths} == {
        (('uploadFile', 'check', 'uploadFile'), 'cycle'),
        (('click', 'check', 'uploadFile'), 'no_caller_found')}


def test_ambiguous_modules_and_unexported_functions_are_not_linked(js):
    evidence = _cross_context(js, {
        'api.ts': 'export function uploadFile() {}',
        'api.js': 'export function uploadFile() {}',
        'page.ts': "import {uploadFile} from './api'; function click() { uploadFile() }",
    })
    assert 'javascript_cross_file_chains' not in evidence
    evidence = _cross_context(js, {
        'api.ts': 'function uploadFile() {}',
        'page.ts': "import {uploadFile} from './api.ts'; function click() { uploadFile() }",
    })
    assert 'javascript_cross_file_chains' not in evidence


def test_cross_file_limits_and_module_reuse(js, monkeypatch):
    from myagent_mcp import javascript_callers
    scans = []
    original = javascript_callers._scan_references

    def count(root, *args, **kwargs):
        scans.append(root.text)
        return original(root, *args, **kwargs)

    monkeypatch.setattr(javascript_callers, '_scan_references', count)
    files = {
        'api.ts': 'function uploadFile() {}\nexport default uploadFile',
        'page.ts': """import send from './api'
function a() { send() }
function b() { send() }
function click() { a(); b() }""",
    }
    evidence = _cross_context(js, files)
    assert len(scans) == len(set(scans)) == 2
    chains = evidence['javascript_cross_file_chains']
    assert len(chains['paths']) == 2 and not chains['truncated']
    limited = _cross_context(js, files, max_related=1)['javascript_cross_file_chains']
    assert limited['truncated'] and len(limited['paths']) == 1
    assert limited['truncated_reasons'] == ['path_limit']
    assert 'javascript_cross_file_chains' not in _cross_context(js, files, max_related=0)
    assert 'javascript_cross_file_chains' not in _cross_context(js, files, include_tests=False)


@pytest.mark.parametrize('skip_count,limit', [(2, 1), (2, 2), (5, 4), (5, 5)])
@pytest.mark.parametrize('valid_first', [True, False])
def test_excluded_import_dispatches_do_not_spend_path_slots(js, skip_count, limit, valid_first):
    skip = [f"function skip{i}(){{const opts={{mode:'remove'}}; actions[opts.mode]({i})}}"
            for i in range(skip_count)]
    skip.insert(0 if valid_first else len(skip), 'function submit(){actions.upload(42)}')
    cross = _cross_context(js, {
        'api.ts': 'export function uploadFile(id){}',
        'page.ts': """import {uploadFile} from './api'
const actions = {upload:uploadFile, remove:other}
""" + '\n'.join(skip),
    }, max_related=limit)['javascript_cross_file_chains']
    [row] = cross['paths']
    assert row['functions'] == ['submit', 'uploadFile']
    assert row['parameter_flow'][0]['arguments'][0]['value'] == 42
    assert not cross['truncated']


def test_unknown_dispatch_is_a_candidate_and_real_overflow_is_reported(js):
    files = {
        'api.ts': 'export function uploadFile(){}',
        'page.ts': """import {uploadFile} from './api'
const actions = {upload:uploadFile, remove:other}
function skip(){const opts={mode:'remove'}; actions[opts.mode]()}
function submit(){actions.upload()}
function choose(mode){actions[mode]()}""",
    }
    limited = _cross_context(js, files, max_related=1)['javascript_cross_file_chains']
    assert [row['functions'][0] for row in limited['paths']] == ['submit']
    assert limited['truncated'] and limited['truncated_reasons'] == ['path_limit']
    both = _cross_context(js, files, max_related=2)['javascript_cross_file_chains']
    assert [(p['functions'][0], p['resolution']) for p in both['paths']] == [
        ('submit', 'lexical'), ('choose', 'candidate')]
    assert not both['truncated']


@pytest.mark.parametrize('mutation', ['', 'api.upload = other'])
def test_imported_function_repacked_in_exported_object(js, mutation):
    files = {
        'api.ts': 'export function uploadFile(id){}',
        'service.ts': """import {uploadFile as send} from './api'
export const api = {upload:send, remove:other}
""" + mutation,
        'barrel.ts': "export {api as files} from './service'",
        'page.ts': """import { files as client } from './barrel'
function submit(){client.upload(9)}
function wrong(){client.remove(0)}
function mock(client){client.upload(0)}""",
        'other.ts': 'export const api={upload:other}',
        'wrong.ts': "import {api} from './other'; function wrong(){api.upload(0)}",
    }
    cross = _cross_context(js, files)['javascript_cross_file_chains']
    [row] = cross['paths']
    assert row['functions'] == ['submit', 'uploadFile']
    assert row['resolution'] == ('candidate' if mutation else 'lexical')
    [site] = row['sites']
    assert (site['file_path'], site['local_name'], site['export_name']) == ('page.ts', 'client', 'files')
    assert [s['file_path'] for s in site['reexports']] == ['barrel.ts', 'service.ts']
    assert site['reexports'][1]['members'] == ['upload']
    assert site['reexports'][1]['import_line'] == 1
    assert site['dispatch']['resolution'] == row['resolution']
    if not mutation:
        assert row['parameter_flow'][0]['arguments'][0]['value'] == 9


def test_forward_reverse_agree_on_multiple_keys_of_imported_function(js):
    from myagent_mcp.javascript_callers import javascript_call_chains
    files = {
        'api.ts': 'export function uploadFile(id){}',
        'service.ts': "import {uploadFile} from './api'; export const api={send:uploadFile, retry:uploadFile}",
        'page.ts': """import {api} from './service'
function submit(){api.send(1)}
function retry(){api.retry(2)}""",
    }
    cross = _cross_context(js, files)['javascript_cross_file_chains']
    assert [row['functions'] for row in cross['paths']] == [
        ['submit', 'uploadFile'], ['retry', 'uploadFile']]
    for row in cross['paths']:
        result = javascript_call_chains(files['page.ts'], 'page.ts', {'name': row['functions'][0]},
                                        runtime=js.index.tree_sitter, deadline=time.monotonic()+5,
                                        packet=SourcePacket(js.workspace, max_chars=4000), direction='outgoing')
        [forward] = result['cross_file_chains']['paths']
        assert forward['functions'] == row['functions']
        assert forward['parameter_flow'] == row['parameter_flow']


def test_wrapped_default_function_keeps_its_import_name_in_both_directions(js):
    from myagent_mcp.javascript_callers import javascript_call_chains
    files = {
        'api.ts': 'function uploadFile(id){}\nexport default (id:number) => uploadFile(id)',
        'service.ts': "import save from './api'; export const api={send:save}",
        'page.ts': "import {api} from './service'; function submit(){api.send(123)}",
    }
    [reverse] = _cross_context(js, files)['javascript_cross_file_chains']['paths']
    result = javascript_call_chains(files['page.ts'], 'page.ts', {'name': 'submit'}, direction='outgoing',
                                    runtime=js.index.tree_sitter, deadline=time.monotonic()+5,
                                    packet=SourcePacket(js.workspace, max_chars=4000))
    [forward] = result['cross_file_chains']['paths']
    assert reverse['functions'] == forward['functions'] == ['submit', 'save', 'uploadFile']
    assert reverse['parameter_flow'] == forward['parameter_flow']


@pytest.mark.parametrize('mutation', ['', '; api.retry = other'])
def test_one_dynamic_site_for_multiple_wrapped_keys_uses_one_path_slot(js, mutation):
    files = {
        'api.ts': 'export function uploadFile(){}',
        'service.ts': "import {uploadFile as send} from './api'; export const api={send, retry:send}" + mutation,
        'page.ts': "import {api} from './service'; function submit(mode){api[mode]()}",
    }
    cross = _cross_context(js, files, max_related=1)['javascript_cross_file_chains']
    [row] = cross['paths']
    assert row['resolution'] == 'candidate' and not cross['truncated']
    assert set(row['sites'][0]['dispatch']['keys']) == {'send', 'retry'}


def test_changed_sibling_counts_each_real_call_once(js):
    cross = _cross_context(js, {
        'api.ts': 'export function uploadFile(x){}; export const api={retry:uploadFile,send:uploadFile}; api.retry=other',
        'page.ts': """import {api} from './api'
function run(key, x){api[key](x)}
function page(){run('send', 1); run('retry', 2); run('skip', 3)}
function submit(){const key='send'; api[key](4)}
function confirm(){api.send(5)}""",
    })['javascript_cross_file_chains']
    assert not cross['truncated']
    assert [(r['functions'][0], r['resolution']) for r in cross['paths']] == [
        ('page', 'lexical'), ('page', 'candidate'), ('submit', 'lexical'), ('confirm', 'lexical')]


def test_imported_receiver_modified_before_reexport_remains_uncertain(js):
    cross = _cross_context(js, {
        'api.ts': 'export function uploadFile(){}',
        'service.ts': "import {uploadFile} from './api'; export const api={send:uploadFile}",
        'bridge.ts': "import {api} from './service'; api.send = other; export {api as files}",
        'page.ts': "import {files} from './bridge'; function submit(){files.send()}",
    })['javascript_cross_file_chains']
    [row] = cross['paths']
    assert row['functions'] == ['submit', 'uploadFile']
    assert row['resolution'] == row['sites'][0]['dispatch']['resolution'] == 'candidate'


def test_cross_file_candidates_have_a_separate_visit_limit(js, monkeypatch):
    from myagent_mcp.javascript_import_callers import ImportCallers
    original = ImportCallers.callers

    def many_skips(self, *args, **kwargs):
        for edge in original(self, *args, **kwargs):
            for _ in range(260):
                yield edge

    monkeypatch.setattr(ImportCallers, 'callers', many_skips)
    cross = _cross_context(js, {
        'api.ts': 'export function uploadFile(){}',
        'page.ts': """import {uploadFile} from './api'
const actions = {upload:uploadFile, remove:other}
function skip(){const opts={mode:'remove'}; actions[opts.mode]()}""",
    }, max_related=1)['javascript_cross_file_chains']
    assert cross['truncated'] and 'visit_limit' in cross['truncated_reasons']
    assert 'path_limit' not in cross['truncated_reasons'] and not cross['paths']


def test_index_and_configured_imports_reach_compact_and_full_views(js, tmp_path):
    import asyncio
    from myagent_mcp.server import create_server

    files = {
        'tsconfig.json': '{"compilerOptions":{"paths":{"@/*":["src/*"]}}}',
        'src/api/index.ts': 'export function uploadFile(type: boolean, fileId: number) {}',
        'src/api/service.ts': "import {uploadFile} from './'; export const check = (id, flag) => flag && uploadFile(flag, id)",
        'src/page.ts': "import {check} from '@/api/service'; function submit() { check(100, true) }",
    }
    for path, text in files.items():
        file = tmp_path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding='utf8')
    server, engine = create_server(str(tmp_path), auto_index=False)
    try:
        def read(**options):
            params = {'path': 'src/api/index.ts', 'symbol': 'uploadFile', **options}
            _, reply = asyncio.run(server.call_tool('code_context', params))
            assert not reply['error']
            return reply['data']

        full = read(response_detail='full')['test_evidence']['javascript_cross_file_chains']
        assert [p['functions'] for p in full['paths']] == [['submit', 'check', 'uploadFile']]
        assert full['paths'][0]['branch_match'] == 'matched'
        assert full['paths'][0]['sites'][-1]['argument_values'] == {'flag': True}
        rows = full['paths'][0]['parameter_flow'][-1]['arguments']
        assert [(row['parameter'], row['value']) for row in rows] == [('type', True), ('fileId', 100)]
        assert rows[1]['origin']['file_path'] == 'src/page.ts'
        assert read()['test_search']['javascript_cross_file_chains'] == full
        engine.index.refresh()
        engine.guard.baseline_fingerprint = engine.index.index_fingerprint()
        for mode in ('source', 'auto', 'indexed'):
            result = read(mode=mode, response_detail='full')
            assert result['context_mode'] == ('source' if mode == 'source' else 'indexed')
            assert result['test_evidence']['javascript_cross_file_chains'] == full
        assert read()['test_search']['javascript_cross_file_chains'] == full
        assert 'javascript_cross_file_chains' not in read(max_related=0)['test_search']
    finally:
        engine.close()


def test_depth_limit_before_first_import_is_reported(js):
    evidence = _cross_context(js, {
        'api.ts': """function uploadFile() {}
function a() { uploadFile() }
function b() { a() }
function c() { b() }
export function d() { c() }""",
        'page.ts': "import {d} from './api'; function click() { d() }",
    })
    assert not evidence['javascript_same_file_chains']['truncated']
    cross = evidence['javascript_cross_file_chains']
    assert cross['truncated'] and not cross['paths']
    assert cross['truncated_reasons'] == ['depth_limit']


def test_cross_file_screening_shares_file_budget_between_directories(js, monkeypatch):
    from myagent_mcp import javascript_import_callers as imports

    paths, screen = imports._paths, imports._screen_text

    def entries(*args):
        for index in range(160):
            yield f'other/helper{index}.ts', 12
        yield from paths(*args)

    def read(workspace, entry):
        return 'const x = 1;' if entry[0].startswith('other/') else screen(workspace, entry)

    monkeypatch.setattr(imports, '_paths', entries)
    monkeypatch.setattr(imports, '_screen_text', read)
    evidence = _cross_context(js, {
        'api.ts': 'export function uploadFile() {}',
        'pages/page.ts': "import {uploadFile as send} from '../api'; function click() { send() }",
    })
    cross = evidence['javascript_cross_file_chains']
    assert cross['truncated']
    assert cross['truncated_reasons'] == ['file_budget']
    assert (cross['files_scanned'], cross['files_skipped']) == (128, 34)
    assert [p['functions'] for p in cross['paths']] == [['click', 'uploadFile']]


@pytest.mark.parametrize('decl', ['file => uploadFile(file)', 'function(file) { return uploadFile(file) }',
                                  '(async file => uploadFile(file))'])
def test_anonymous_default_export_uses_the_import_binding(js, decl):
    evidence = _cross_context(js, {
        'api.ts': 'export function uploadFile(file) {}',
        'service.ts': "import {uploadFile} from './api'\nexport default " + decl,
        'a.ts': "import validate from './service'; function submit() { validate(row) }",
        'b.ts': "import {default as send} from './service'; function retry() { send(row) }",
    })
    chains = evidence['javascript_cross_file_chains']['paths']
    assert [p['functions'] for p in chains] == [
        ['submit', 'validate', 'uploadFile'], ['retry', 'send', 'uploadFile']]
    assert [(p['sites'][0]['local_name'], p['sites'][0]['export_line']) for p in chains] == [
        ('validate', 2), ('send', 2)]


def test_anonymous_callback_inside_default_export_stays_a_boundary(js):
    evidence = _cross_context(js, {
        'api.ts': 'export function uploadFile(file) {}',
        'service.ts': "import {uploadFile} from './api'\nexport default xs => xs.map(x => uploadFile(x))",
        'page.ts': "import check from './service'; function submit() { check(rows) }",
    })
    [chain] = evidence['javascript_cross_file_chains']['paths']
    assert chain['functions'] == ['<anonymous>', 'uploadFile']
    assert chain['stop_reason'] == 'anonymous_callback'


@pytest.mark.parametrize('folder, module', [('src', '.'), ('src/pages', '..')])
def test_directory_shorthand_for_index_exports(js, folder, module):
    evidence = _cross_context(js, {
        'src/index.ts': 'export function uploadFile() {}',
        f'{folder}/page.ts': "import {uploadFile} from '" + module + "'; function click() { uploadFile() }",
    }, path='src/index.ts')
    [chain] = evidence['javascript_cross_file_chains']['paths']
    assert chain['functions'] == ['click', 'uploadFile']


def test_unrelated_packages_do_not_consume_alias_scopes(js, monkeypatch):
    from myagent_mcp import javascript_import_callers as imports
    lookups = []
    resolve = imports.source_aliases

    def counted(packet, path, deadline):
        lookups.append(path)
        return resolve(packet, path, deadline)

    monkeypatch.setattr(imports, 'source_aliases', counted)
    files = {
        'tsconfig.json': '{"compilerOptions":{"paths":{"@/*":["src/*"]}}}',
        'src/api.ts': 'export function uploadFile() {}',
        'src/pages/z.ts': "import {uploadFile} from '@/api'; function click() { uploadFile() }",
        'src/pages/y.ts': "import {uploadFile as send} from '@/api'; function save() { send() }",
        'src/other/tsconfig.json': '{"compilerOptions":{"paths":{"@/*":["./*"]}}}',
        'src/other/api.ts': 'export function uploadFile() {}',
        'src/other/page.ts': "import {uploadFile} from '@/api'; function wrong() { uploadFile() }",
    }
    files.update({f'src/pages/a{i}.ts': "import {ref} from '@vue/reactivity'" for i in range(12)})
    evidence = _cross_context(js, files, path='src/api.ts')
    cross = evidence['javascript_cross_file_chains']
    assert not cross['truncated']
    assert {p['functions'][0] for p in cross['paths']} == {'save', 'click'}
    assert len(lookups) == 2 and not any('/pages/a' in f for f in lookups)


@pytest.mark.parametrize('bridge', [
    "export { uploadFile as send } from './upload'",
    "import { uploadFile as local } from './upload'\nexport { local as send }",
])
def test_named_reexports_are_evidence_not_functions(js, bridge):
    evidence = _cross_context(js, {
        'src/api/upload.ts': 'export function uploadFile() {}',
        'src/api/index.ts': bridge,
        'src/page.ts': """import {send as save} from './api'
function submit() { save() }
function mock(save) { save() }""",
    }, path='src/api/upload.ts')
    cross = evidence['javascript_cross_file_chains']
    assert not cross['truncated'] and cross['truncated_reasons'] == []
    assert (cross['files_scanned'], cross['files_skipped']) == (3, 0)
    [path] = cross['paths']
    assert path['functions'] == ['submit', 'uploadFile']
    [site] = path['sites']
    assert (site['file_path'], site['local_name'], site['line']) == ('src/page.ts', 'save', 2)
    [step] = site['reexports']
    assert (step['file_path'], step['line']) == ('src/api/index.ts', len(bridge.splitlines()))
    assert (step['source_name'], step['export_name']) == ('uploadFile', 'send')
    if bridge.startswith('import'):
        assert (step['import_line'], step['local_name']) == (1, 'local')


def test_multiple_reexports_and_real_calls_share_the_same_depth_budget(js):
    files = {
        'api.ts': 'export default function uploadFile() {}',
        'first.ts': "export { default as send } from './api'",
        'second.js': "import { send as save } from './first'; export default save",
        'third.ts': "export {default as post} from './second'",
        'page.js': """import {post} from './third'
function check() { post() }
function submit() { check() }
function click() { submit() }
function start() { click() }""",
    }
    cross = _cross_context(js, files)['javascript_cross_file_chains']
    [path] = cross['paths']
    assert not cross['truncated'] and path['functions'] == ['start', 'click', 'submit', 'check', 'uploadFile']
    assert [step['file_path'] for step in path['sites'][-1]['reexports']] == ['third.ts', 'second.js', 'first.ts']


def test_reexport_cycle_and_distinct_public_names(js):
    cross = _cross_context(js, {
        'api.ts': 'export function uploadFile() {}',
        'a.ts': "export {uploadFile as send} from './api'; export {back} from './b'",
        'b.ts': "export {send as back, back as retry} from './a'",
        'page.ts': "import {retry} from './b'; function submit(){retry()}",
    })['javascript_cross_file_chains']
    [path] = cross['paths']
    assert path['functions'] == ['submit', 'uploadFile'] and not cross['truncated']
    assert [step['export_name'] for step in path['sites'][0]['reexports']] == ['retry', 'back', 'back', 'send']


@pytest.mark.parametrize('bridge', [
    "export * from './api'",
    "export type {uploadFile} from './api'",
    "export {type uploadFile} from './api'",
    "import {uploadFile} from './api'; export type {uploadFile}",
    "import {uploadFile as save} from './api'; export {uploadFile} from './other'",
])
def test_unrelated_reexports_are_not_callers(js, bridge):
    evidence = _cross_context(js, {
        'api.ts': 'export function uploadFile() {}',
        'other.ts': 'export function uploadFile() {}',
        'index.ts': bridge,
        'page.ts': "import {uploadFile} from './index'; function click(){uploadFile()}",
    })
    assert 'javascript_cross_file_chains' not in evidence


def test_screening_diagnostics_keep_successful_calls(js):
    cross = _cross_context(js, {
        'api.ts': 'export function uploadFile() {}',
        'bad.ts': "import {uploadFile} from './api'; function broken(",
        'large.ts': ' ' * 256001,
        'page.ts': "import {uploadFile} from './api'; function submit(){uploadFile()}",
    })['javascript_cross_file_chains']
    assert cross['truncated'] and set(cross['truncated_reasons']) == {'file_too_large', 'syntax_error'}
    assert (cross['files_scanned'], cross['files_skipped']) == (3, 1)
    assert [p['functions'] for p in cross['paths']] == [['submit', 'uploadFile']]


def test_alias_budget_has_a_distinct_reason(js):
    files = {'api.ts': 'export function uploadFile() {}'}
    files.update({f'page{i}/index.ts': "import {uploadFile} from '@/api'" for i in range(9)})
    cross = _cross_context(js, files)['javascript_cross_file_chains']
    assert cross['truncated_reasons'] == ['alias_budget'] and cross['truncated']


def test_conflicting_reexports_do_not_hide_valid_direct_callers(js):
    cross = _cross_context(js, {
        'api.ts': 'export function uploadFile() {}',
        'other.ts': 'export function uploadFile() {}',
        'index.ts': "export {uploadFile} from './api'; export {uploadFile} from './other'",
        'page.ts': "import {uploadFile} from './index'; function wrong() { uploadFile() }",
        'service.ts': "import {uploadFile} from './api'; function check() { uploadFile() }",
    })['javascript_cross_file_chains']
    assert [p['functions'] for p in cross['paths']] == [['check', 'uploadFile']]
    assert cross['truncated'] and cross['truncated_reasons'] == ['ambiguous_export']


@pytest.mark.parametrize('count, size, scanned, reasons', [
    (13, 250000, 12, ['byte_budget']),
    (1025, 12, 128, ['candidate_budget', 'file_budget']),
])
def test_diagnostics_count_only_known_skips(js, monkeypatch, count, size, scanned, reasons):
    from myagent_mcp import javascript_import_callers as imports

    def entries(*args):
        for i in range(count):
            yield f'helper{i}.ts', size

    monkeypatch.setattr(imports, '_paths', entries)
    monkeypatch.setattr(imports, '_screen_text', lambda workspace, entry: ' ' * entry[1])
    cross = _cross_context(js, {'api.ts': 'export function uploadFile() {}'})['javascript_cross_file_chains']
    assert cross['truncated'] and cross['truncated_reasons'] == reasons
    assert (cross['files_scanned'], cross['files_skipped']) == (scanned, count-scanned)


def test_expired_cross_file_scan_has_a_reason_without_inventing_file_counts(js, monkeypatch):
    from myagent_mcp.javascript_import_callers import ImportCallers

    original = ImportCallers._sources

    def expired(lookup):
        lookup.deadline = 0
        return original(lookup)

    monkeypatch.setattr(ImportCallers, '_sources', expired)
    cross = _cross_context(js, {'api.ts': 'export function uploadFile() {}'})['javascript_cross_file_chains']
    assert cross['truncated_reasons'] == ['time_budget'] and cross['truncated']
    assert cross['files_scanned'] == cross['files_skipped'] == 0


def _argument_rows(path, hop=-1):
    return {a['parameter']: a for a in path['parameter_flow'][hop]['arguments']}


@pytest.mark.parametrize('path', ['api.js', 'api.ts'])
def test_parameter_flow_tracks_positions_across_renames_and_reordering(js, path):
    source = """function uploadFile(type, fileId) {}
function check(id, ordinary) { uploadFile(ordinary, id) }
function submit() { check(100, true) }"""
    [chain] = _chains(js, source, path=path)['paths']
    assert [(h['caller'], h['callee']) for h in chain['parameter_flow']] == [
        ('submit', 'check'), ('check', 'uploadFile')]
    rows = _argument_rows(chain)
    assert [(p['position'], p['expression'], p['value']) for p in rows.values()] == [
        (1, 'ordinary', True), (2, 'id', 100)]
    assert rows['fileId']['origin'] == {'file_path': path, 'line': 3, 'column': 26}
    assert _argument_rows(chain, 0)['id']['value'] == 100


def test_parameter_flow_separates_sibling_paths_and_shared_call_sites(js):
    source = """function uploadFile(data) {}
const check = opts => uploadFile(opts)
function submit() { check({id: 1, ordinary: true}); check({id: 2, ordinary: false}) }
function retry() { check({id: 0, ordinary: null}) }"""
    paths = _chains(js, source)['paths']
    assert len(paths) == 3
    for chain, expected in zip(paths, [(1, True), (2, False), (0, None)]):
        row = _argument_rows(chain)['data']
        assert row['status'] == 'known'
        assert (row['fields']['id']['value'], row['fields']['ordinary']['value']) == expected
        assert row['fields']['ordinary']['status'] == 'known'


def test_parameter_flow_tracks_nested_local_payloads_and_unknown_fields(js):
    source = """function uploadFile(params) {}
function check(opts) {
  const payload = {fileId: opts.file.id, mode: opts.mode, name: readName()}
  uploadFile(payload)
}
function submit() {
  const id = 42
  const mode = 'init'
  const input = {file: {id}, mode}
  check(input)
}"""
    [path] = _chains(js, source)['paths']
    row = _argument_rows(path)['params']
    assert row['status'] == 'partial' and row['expression'] == 'payload'
    assert row['fields']['fileId']['value'] == 42 and row['fields']['fileId']['origin']['line'] == 7
    assert row['fields']['mode']['value'] == 'init'
    assert row['fields']['name']['status'] == 'unknown' and 'value' not in row['fields']['name']


def test_parameter_flow_across_default_alias_and_reexport(js):
    cross = _cross_context(js, {
        'api.ts': 'export function uploadFile(id: number, flag: boolean) {}',
        'index.ts': "export {uploadFile as save} from './api'",
        'service.ts': """import {save as store} from './index'
export default (data: Options) => store(data.id, data.ordinary)""",
        'page.js': """import check from './service'
function submit() { const id = 17; check({id, ordinary: false}) }""",
    })['javascript_cross_file_chains']
    [path] = cross['paths']
    assert path['functions'] == ['submit', 'check', 'uploadFile']
    assert len(path['parameter_flow']) == len(path['sites']) == 2
    rows = _argument_rows(path)
    assert rows['id']['value'] == 17 and rows['flag']['value'] is False
    assert rows['id']['origin']['file_path'] == 'page.js'
    assert rows['id']['origin']['line'] == 2
    assert path['sites'][1]['reexports'][0]['file_path'] == 'index.ts'


@pytest.mark.parametrize('middle', [
    'data.ordinary = false; uploadFile(data)',
    'adjust(data); uploadFile(data)',
    'data = read(); uploadFile(data)',
    'const alias = data; alias.ordinary = false; uploadFile(data)',
    'const copy = data; data.ordinary = false; uploadFile(copy)',
    'if (test) { let data = load(); uploadFile(data) }',
    'const p = {ordinary: true}; p.ordinary = false; uploadFile(p)',
    'const p = {ordinary: true}; uploadFile(p, adjust(p))',
    'uploadFile({...data, ordinary: other})',
    'uploadFile({get ordinary() {return true}})',
])
def test_parameter_flow_does_not_invent_values_after_writes_or_escapes(js, middle):
    source = f"""function uploadFile(params) {{}}
function check(data) {{ {middle} }}
function submit() {{ check({{ordinary: true}}) }}"""
    [path] = _chains(js, source)['paths']
    row = _argument_rows(path)['params']
    assert row['status'] == 'unknown' and 'value' not in row and 'fields' not in row


def test_parameter_flow_uses_local_shadow_and_keeps_same_name_values_separate(js):
    [path] = _chains(js, """function uploadFile(id) {}
function check(id) { if (test) { const id = 7; uploadFile(id) } }
function submit() { check(12) }""")['paths']
    assert _argument_rows(path, 0)['id']['value'] == 12
    assert _argument_rows(path)['id']['value'] == 7


def test_parameter_flow_handles_literal_defaults_and_unstable_slots(js):
    paths = _chains(js, """function uploadFile(a, b = false, c = 'init') {}
function submit() { uploadFile(0); uploadFile(1, ...xs, true); uploadFile(2, read(), null) }""")['paths']
    first, spread, dynamic = map(_argument_rows, paths)
    assert first['a']['value'] == 0 and first['b']['value'] is False and first['c']['value'] == 'init'
    assert spread['a']['value'] == 1 and spread['b']['status'] == spread['c']['status'] == 'unknown'
    assert dynamic['b']['status'] == 'unknown' and dynamic['c']['value'] is None


def test_parameter_flow_never_confirms_a_candidate(js):
    [path] = _chains(js, """function uploadFile(id) {}
uploadFile = mock
function submit() { uploadFile(123) }""")['paths']
    row = _argument_rows(path)['id']
    assert row['expression'] == '123' and row['status'] == 'unknown' and 'value' not in row


@pytest.mark.parametrize('args,write', [('v, v', 'a.id = 2'), ('{x: v}, v', 'a.x.id = 2')])
def test_parameter_flow_shared_objects_are_not_independent(js, args, write):
    [chain] = _chains(js, f"""function uploadFile(id) {{}}
function check(a, b) {{ {write}; uploadFile(b.id) }}
function submit() {{ const v = {{id:1}}; check({args}) }}""")['paths']
    assert _argument_rows(chain, 0)['b']['fields']['id']['value'] == 1
    assert _argument_rows(chain)['id']['status'] == 'unknown'


def test_parameter_flow_reuses_unchanged_primitives_but_stops_on_assignment(js):
    chains = _chains(js, """function uploadFile(id) {}
function check(id) { uploadFile(id); uploadFile(id); id = 9; uploadFile(id) }
function submit() { check(0) }""")['paths']
    assert [_argument_rows(path)['id'].get('value') for path in chains] == [0, 0, None]


def test_parameter_flow_static_field_reads_into_multiple_locals(js):
    [path] = _chains(js, """function uploadFile(id, ordinary) {}
function check(opts) {
    const flag = opts.ordinary
    const key = opts.id
    uploadFile(key, flag)
}
function submit() { check({id:14, ordinary:true}) }""")['paths']
    assert [r['value'] for r in _argument_rows(path).values()] == [14, True]


def test_parameter_flow_default_values_use_the_definition_file(js):
    cross = _cross_context(js, {
        'api.ts': 'let flag=true;' + ' ' * 80 + "flag=false; export function uploadFile(x=flag, y=0){}",
        'page.ts': "import {uploadFile} from './api'; uploadFile()",
    })['javascript_cross_file_chains']
    [path] = cross['paths']
    args = _argument_rows(path)
    assert args['x']['status'] == 'unknown'
    assert args['y']['value'] == 0 and args['y']['origin']['file_path'] == 'api.ts'


def test_parameter_flow_keeps_slots_around_types_and_destructuring(js):
    [chain] = _chains(js, """function uploadFile(this: Client, {id}: File, mode: string, ...rest: string[]) {}
function submit() { uploadFile({id: 9}, 'init', 'a', 'b') }""")['paths']
    rows = chain['parameter_flow'][0]['arguments']
    assert [r['status'] for r in rows] == ['unknown', 'known', 'unknown']
    assert (rows[1]['parameter'], rows[1]['position'], rows[1]['value']) == ('mode', 2, 'init')


def test_parameter_flow_limits_nested_output_without_losing_the_path(js):
    import json

    fields = ','.join(f'key{i}: x' for i in range(12))
    [path] = _chains(js, f"""function uploadFile(data) {{}}
function a(x) {{uploadFile({{{fields}}})}}
function b(x) {{a({{{fields}}})}}
function c(x) {{b({{{fields}}})}}
function submit() {{ c({{id:42}}) }}""")['paths']
    assert path['functions'] == ['submit', 'c', 'b', 'a', 'uploadFile']
    assert len(json.dumps(path)) < 20000


def test_parameter_flow_preserves_local_alias_source_and_uses_one_scan(js, monkeypatch):
    from myagent_mcp import javascript_callers

    scans = []
    original = javascript_callers._scan_references

    def count(root, *args, **kwargs):
        scans.append(root)
        return original(root, *args, **kwargs)

    monkeypatch.setattr(javascript_callers, '_scan_references', count)
    [path] = _chains(js, """function uploadFile(params) {}
function check(id) {
  const fileId = id
  const data = { fileId, source: 'page' }
  uploadFile(data)
}
function submit() { check(100) }""")['paths']
    assert len(scans) == 1
    fields = _argument_rows(path)['params']['fields']
    assert fields['fileId']['value'] == 100 and fields['fileId']['origin']['line'] == 7
    assert fields['fileId']['expression'] == 'fileId' and fields['source']['value'] == 'page'


def test_parameter_flow_reports_target_scan_omissions(js):
    source = 'function uploadFile(id) {}\n' + 'noop();' * 5100
    evidence = _cross_context(js, {'api.ts': source})
    chains = evidence['javascript_same_file_chains']
    assert chains['truncated_reasons'] == ['time_or_node_budget'] and not chains['paths']


def test_parameter_flow_cross_file_timeout_retains_resolved_call(js, monkeypatch):
    from types import SimpleNamespace
    from myagent_mcp import javascript_callers, javascript_import_callers

    original = javascript_import_callers.ImportCallers.callers

    def slow(self, *args, **kwargs):
        for edge in original(self, *args, **kwargs):
            yield edge
            clock = SimpleNamespace(monotonic=lambda: time.monotonic()+1)
            monkeypatch.setattr(javascript_callers, 'time', clock)

    monkeypatch.setattr(javascript_import_callers.ImportCallers, 'callers', slow)
    evidence = _cross_context(js, {
        'api.ts': 'export function uploadFile(id) {}',
        'page.ts': "import {uploadFile} from './api'; function submit() { uploadFile(12) }",
    })
    cross = evidence['javascript_cross_file_chains']
    [path] = cross['paths']
    assert path['functions'] == ['submit', 'uploadFile'] and 'time_budget' in cross['truncated_reasons']
    assert _argument_rows(path)['id']['value'] == 12


@pytest.mark.parametrize('file', ['api.js', 'api.ts'])
def test_branch_matching_is_per_path_even_at_one_shared_call(js, file):
    paths = _chains(js, """function uploadFile(data) {}
function check(opts) {
  if (opts.ordinary) return uploadFile(opts)
}
function submit() { check({ordinary: true}) }
function retry() { check({ordinary: false}) }
function dynamic() { check({ordinary: read()}) }""", path=file)['paths']
    assert [p['branch_match'] for p in paths] == ['matched', 'excluded', 'unknown']
    for path in paths:
        site = path['sites'][-1]
        assert site['condition_status'] == 'guarded' and site['branch_match'] == path['branch_match']
        assert site['conditions'] == [dict(expression='opts.ordinary', expected=True, kind='if', line=3, column=6)]
    assert paths[0]['sites'][-1]['argument_values'] == {'opts.ordinary': True}
    assert paths[1]['sites'][-1]['argument_values'] == {'opts.ordinary': False}
    assert _argument_rows(paths[0])['data']['fields']['ordinary']['value'] is True


def test_branch_conditions_distinguish_calls_on_both_arms_and_early_exits(js):
    paths = _chains(js, """function uploadFile(stage) {}
function check(opts) {
  if (!opts.enabled) throw Error()
  if (opts.ordinary) return uploadFile('ordinary')
  if (opts.phase === 'init') uploadFile('init')
  else if (opts.phase === 'confirm') uploadFile('confirm')
  else uploadFile('other')
}
function submit() { check({enabled: true, ordinary: false, phase: 'confirm'}) }""")['paths']
    assert [p['branch_match'] for p in paths] == ['excluded', 'excluded', 'matched', 'excluded']
    guards = paths[2]['sites'][-1]['conditions']
    assert [(g['kind'], g['expected']) for g in guards] == [
        ('early_exit', False), ('early_exit', False), ('else', False), ('if', True)]
    assert [g['exit_kind'] for g in guards[:2]] == ['throw', 'return']


@pytest.mark.parametrize('case,expected', [
    ('flag ? uploadFile() : skip()', 'matched'),
    ('flag ? skip() : uploadFile()', 'excluded'),
    ('!flag || uploadFile()', 'matched'),
    ('!flag && uploadFile()', 'excluded'),
    ("if (flag && mode !== 'init') uploadFile()", 'matched'),
    ("if (flag || mode === 'init') uploadFile()", 'matched'),
    ("if (flag) { if (mode === 'init') uploadFile() }", 'excluded'),
    ('if (flag) skip(); else uploadFile()', 'excluded'),
    ('if (flag) return; uploadFile()', 'excluded'),
    ('if (!flag) return; uploadFile()', 'matched'),
    ('if (runtime()) uploadFile()', 'unknown'),
])
def test_branch_expressions_on_parameterless_target(js, case, expected):
    [path] = _chains(js, f"""function uploadFile() {{}}
function check(flag, mode = 'confirm') {{ {case} }}
function submit() {{ check(true) }}""")['paths']
    assert path['branch_match'] == expected
    assert path['sites'][-1]['branch_match'] == expected


def test_branch_matching_across_files_combines_every_guard(js):
    chains = _cross_context(js, {
        'api.ts': 'export function uploadFile() {}',
        'check.ts': """import {uploadFile} from './api'
export function check(p) { if (p.phase === 'confirm') uploadFile() }""",
        'form.ts': """import {check as send} from './check'
export const forward = (opts) => { if (opts.ordinary) send(opts) }""",
        'page.ts': """import {forward} from './form'
function submit() { forward({ordinary: true, phase: 'confirm'}) }
function retry() { forward({ordinary: false, phase: 'confirm'}) }
function other() { forward({ordinary: true, phase: 'init'}) }""",
    })['javascript_cross_file_chains']
    paths = {p['functions'][0]: p for p in chains['paths']}
    assert {k: p['branch_match'] for k, p in paths.items()} == {
        'submit': 'matched', 'retry': 'excluded', 'other': 'excluded'}
    assert paths['submit']['sites'][-1]['argument_values'] == {'p.phase': 'confirm'}
    assert paths['retry']['sites'][1]['branch_match'] == 'excluded'
    assert paths['other']['sites'][-1]['file_path'] == 'check.ts'


@pytest.mark.parametrize('body,argument', [
    ('opts.flag = false; if (opts.flag) uploadFile()', '{flag: true}'),
    ('adjust(opts); if (opts.flag) uploadFile()', '{flag: false}'),
    ('if (opts.flag) uploadFile()', '{get flag() { return true }}'),
    ('if (opts.flag) uploadFile()', '{}'),
    ('if (opts === true) uploadFile()', '1'),
    ('if (opts) uploadFile()', 'read()'),
    ('if (opts) uploadFile()', '...args'),
    ('if (opts.flag) uploadFile()', '{flag: read()}'),
    ('if (opts.flag) uploadFile()', '{...other, flag: true}'),
    ('if (opts) { while (running) uploadFile() }', 'false'),
    ('try { if (opts) uploadFile() } finally {}', 'false'),
    ('if (opts) { ' * 9 + 'uploadFile()' + ' }' * 9, 'false'),
])
def test_branch_unknown_values_or_incomplete_evidence_cannot_exclude(js, body, argument):
    [path] = _chains(js, f"""function uploadFile() {{}}
function check(opts) {{ {body} }}
function submit() {{ check({argument}) }}""")['paths']
    assert path['branch_match'] == path['sites'][-1]['branch_match'] == 'unknown'


def test_branch_shared_argument_mutation_and_candidate_calls_are_unknown(js):
    [path] = _chains(js, """function uploadFile() {}
function check(a, b) { a.flag = false; if (b.flag) uploadFile() }
function submit() { const obj = {flag: true}; check(obj, obj) }""")['paths']
    assert path['branch_match'] == 'unknown'
    [path] = _chains(js, """function uploadFile() {}
uploadFile = other
function submit() { if (false) uploadFile() }""")['paths']
    assert path['resolution'] == 'candidate' and path['branch_match'] == 'unknown'


def test_branch_shadows_and_timing_of_mutations(js):
    [path] = _chains(js, """function uploadFile(data) {}
function check(opts) {
  if (opts.flag) {
    opts.flag = false
    uploadFile(opts)
  }
}
function submit() { check({flag: true}) }""")['paths']
    assert path['branch_match'] == 'matched' and _argument_rows(path)['data']['status'] == 'unknown'
    [path] = _chains(js, """function uploadFile() {}
function check(flag) { { const flag = false; if (flag) uploadFile() } }
function submit() { check(true) }""")['paths']
    assert path['branch_match'] == 'excluded'


def test_branch_stops_at_callback_and_does_not_require_parameter_flow(js):
    [path] = _chains(js, """function uploadFile() {}
function submit() {
  if (outside) later(() => { const inside = true; if (inside) uploadFile() })
}""")['paths']
    assert path['stop_reason'] == 'anonymous_callback' and 'parameter_flow' not in path
    assert path['branch_match'] == 'matched'
    assert [g['expression'] for g in path['sites'][0]['conditions']] == ['inside']


def test_branch_syntax_reused_without_an_extra_file_scan(js, monkeypatch):
    from myagent_mcp import javascript_arguments, javascript_callers

    guards, scans = [], []
    collect, scan = javascript_arguments.call_conditions, javascript_callers._scan_references

    def counted(node, deadline):
        guards.append(node)
        return collect(node, deadline)

    def walk(*args, **kwargs):
        scans.append(True)
        return scan(*args, **kwargs)

    monkeypatch.setattr(javascript_arguments, 'call_conditions', counted)
    monkeypatch.setattr(javascript_callers, '_scan_references', walk)
    paths = _chains(js, """function uploadFile() {}
function check(opts) { if (opts.ordinary) return; if (!opts.disabled) uploadFile() }
function submit() { check({ordinary: true, disabled: false}); check({ordinary: false, disabled: false}) }""")['paths']
    assert len(scans) == 1 and len(guards) == len(set(guards)) == 3
    assert [p['branch_match'] for p in paths] == ['excluded', 'matched']


def test_branch_module_capture_cannot_use_stale_initial_value(js):
    [path] = _chains(js, """function uploadFile() {}
let flag = true
toggle()
if (!flag) uploadFile()
function toggle() { flag = false }""")['paths']
    assert path['stop_reason'] == 'module_scope' and path['branch_match'] == 'unknown'


def test_branch_utf8_switch_and_unconditional_call(js):
    flag = '开关' * 28
    guarded, plain = _chains(js, f"""function uploadFile() {{}}
function submit() {{ const {flag} = true; if ({flag}) uploadFile(); uploadFile() }}""")['paths']
    assert guarded['sites'][0]['argument_values'] == {flag: True}
    assert guarded['branch_match'] == 'matched'
    assert 'branch_match' not in plain and 'conditions' not in plain['sites'][0]


@pytest.mark.parametrize('file', ['api.js', 'api.ts'])
def test_js06_promise_registration_is_separate_from_direct_calls(js, file):
    source = """function uploadFile(file) {}
function submit(file) {
  validate(file).then(result => uploadFile(result))
}
function click() { submit('photo') }"""
    assert _lookup(js, source, path=file)[0] == []
    chains = _chains(js, source, path=file)
    [direct] = chains['paths']
    assert direct['functions'] == ['<anonymous>', 'uploadFile']
    assert direct['stop_reason'] == 'anonymous_callback'
    [path] = chains['callback_paths']
    assert path['functions'] == ['click', 'submit', '<anonymous>', 'uploadFile']
    assert path['resolution'] == 'candidate'
    site = path['sites'][1]
    assert (site['line'], site['column']) == (3, 2)
    cb = site['callback']
    assert (cb['method'], cb['trigger'], cb['timing']) == ('then', 'fulfilled', 'async')
    assert cb['receiver'] == 'validate(file)' and cb['position'] == 1
    assert _argument_rows(path, 1)['result']['source'] == 'fulfilled_value'
    assert _argument_rows(path)['file']['status'] == 'unknown'


@pytest.mark.parametrize('expression,method,trigger,timing', [
    ('task.then(uploadFile)', 'then', 'fulfilled', 'async'),
    ('task.then(null, uploadFile)', 'then', 'rejected', 'async'),
    ('task.catch(uploadFile)', 'catch', 'rejected', 'async'),
    ('task.finally(uploadFile)', 'finally', 'settled', 'async'),
    ('setTimeout(uploadFile, 50)', 'setTimeout', 'delay', 'async'),
    ('window.setInterval(uploadFile, 20)', 'setInterval', 'interval', 'async'),
    ('items.map(uploadFile)', 'map', 'per_element', 'sync'),
    ('items.forEach(uploadFile)', 'forEach', 'per_element', 'sync'),
])
def test_js06_named_registration_only(js, expression, method, trigger, timing):
    source = f"""function uploadFile(item) {{}}
function submit() {{ {expression} }}"""
    assert _lookup(js, source) == ([], [])
    chains = _chains(js, source)
    assert chains['paths'] == []
    [path] = chains['callback_paths']
    assert path['functions'] == ['submit', 'uploadFile']
    cb = path['sites'][0]['callback']
    assert (cb['method'], cb['trigger'], cb['timing']) == (method, trigger, timing)
    assert _argument_rows(path)['item']['status'] == 'unknown'


def test_js06_await_and_async_are_independent_of_callback_edges(js):
    paths = _chains(js, """async function uploadFile(data) {}
async function submit() { await (uploadFile(1)); await check(uploadFile(2)) }
function retry() { return uploadFile(3) }""")['paths']
    assert [p['async_steps'][0]['awaited'] for p in paths] == [True, False, False]
    assert all(p['async_steps'][0]['callee_async'] for p in paths)
    assert [_argument_rows(p)['data']['value'] for p in paths] == [1, 2, 3]


def test_js06_nested_callbacks_and_timer_arguments(js):
    chains = _chains(js, """function uploadFile(flag) {}
function submit() {
  items.forEach(item => setTimeout(function later(enabled) {
    if (enabled) uploadFile(enabled)
  }, 100, true))
}""")
    [path] = chains['callback_paths']
    assert path['functions'] == ['submit', '<anonymous>', 'later', 'uploadFile']
    assert [s['callback']['method'] for s in path['sites'][:2]] == ['forEach', 'setTimeout']
    assert path['sites'][1]['callback']['delay_expression'] == '100'
    assert _argument_rows(path, 0)['item']['source'] == 'element'
    assert _argument_rows(path, 1)['enabled']['value'] is True
    assert _argument_rows(path)['flag']['value'] is True
    assert path['sites'][-1]['branch_match'] == 'matched'


def test_js06_named_handler_preserves_scope_and_mixed_direct_calls(js):
    source = """function uploadFile(id) {}
const send = id => uploadFile(id)
function submit() { task.then(send); send(7) }
function mock(send) { task.then(send) }
function shadow(uploadFile) { setTimeout(uploadFile, 1) }"""
    chains = _chains(js, source)
    [direct] = chains['paths']
    [cb] = chains['callback_paths']
    assert cb['functions'] == direct['functions'] == ['submit', 'send', 'uploadFile']
    assert _argument_rows(direct)['id']['value'] == 7
    assert _argument_rows(cb)['id']['status'] == 'unknown'


def test_js06_cross_file_callback_alias_and_registration_guard(js):
    evidence = _cross_context(js, {
        'api.ts': 'export function uploadFile(file) {}',
        'service.ts': """import { uploadFile as send } from './api'
export function check(active) { if (active) validate().then(send) }""",
        'page.ts': """import {check} from './service'
function submit() { check(true) }
function retry() { check(false) }""",
    })
    paths = evidence['javascript_cross_file_chains']['callback_paths']
    assert [p['functions'] for p in paths] == [['submit', 'check', 'uploadFile'], ['retry', 'check', 'uploadFile']]
    assert [p['sites'][-1]['branch_match'] for p in paths] == ['matched', 'excluded']
    assert paths[0]['sites'][-1]['local_name'] == 'send'
    assert paths[0]['sites'][-1]['file_path'] == 'service.ts'
    assert paths[0]['branch_match'] == 'unknown'


@pytest.mark.parametrize('source', [
    'function submit(setTimeout) { setTimeout(uploadFile, 10) }',
    'function submit(window) { window.setInterval(() => uploadFile(), 10) }',
    'function submit() { later(() => uploadFile()) }',
    'function submit() { const task = {then(cb){}}; task.then(uploadFile) }',
    'function submit() { items.map(other, uploadFile); task.then(f, g, uploadFile) }',
    'function submit() { task.then(...handlers, uploadFile) }',
    'function submit() { task.then(uploadFile()) }',
    'function submit() { obj.setTimeout(uploadFile, 10) }',
    'function submit() { task.then(() => () => uploadFile()) }',
])
def test_js06_no_registration_for_shadowed_or_unrelated_uses(js, source):
    result = javascript_same_file_callers(
        'function uploadFile() {}\n'+source, 'api.ts', {'name': 'uploadFile'}, runtime=js.index.tree_sitter,
        deadline=time.monotonic()+5, max_depth=5)
    assert 'callback_paths' not in result.get('chains', {})


def test_js06_nearest_binding_and_separate_callback_slots(js):
    paths = _chains(js, """function uploadFile() {}
const task = {then() {}}
function submit(task) { task.then((uploadFile), uploadFile as Handler) }""")['callback_paths']
    assert [p['sites'][0]['callback']['trigger'] for p in paths] == ['fulfilled', 'rejected']


def test_js06_outer_condition_and_inner_guard_have_different_scopes(js):
    paths = _chains(js, """function uploadFile(data) {}
function send(flag) {
  if (flag) task.then(result => { if (result.ok) uploadFile(flag) })
}
function submit() { send(true); send(false) }""")['callback_paths']
    assert [p['sites'][1]['branch_match'] for p in paths] == ['matched', 'excluded']
    assert [p['branch_match'] for p in paths] == ['unknown', 'excluded']
    for path in paths:
        assert [c['expression'] for c in path['sites'][2]['conditions']] == ['result.ok']
        assert path['sites'][2]['branch_match'] == 'unknown'
    assert _argument_rows(paths[0])['data']['value'] is True


@pytest.mark.parametrize('before,after', [
    ('', 'flag = false'),
    ('', 'arguments[0] = false'),
    ('const run = () => { flag = false }', 'run()'),
])
def test_js06_late_closure_writes_do_not_leak_original_values(js, before, after):
    [path] = _chains(js, f"""function uploadFile(data) {{}}
function send(flag) {{ {before}; setTimeout(() => uploadFile(flag), 100); {after} }}
function submit() {{ send(true) }}""")['callback_paths']
    assert _argument_rows(path)['data']['status'] == 'unknown'


def test_js06_timer_argument_sources_do_not_include_delay_or_unsafe_objects(js):
    paths = _chains(js, """function uploadFile(data) {}
function submit() {
  const p = {flag: true}
  setTimeout(uploadFile, 20, p)
  p.flag = false
  setInterval(uploadFile, ...args)
  globalThis.setTimeout(uploadFile, 5, 'photo')
}""")['callback_paths']
    assert [_argument_rows(p)['data']['status'] for p in paths] == ['unknown', 'unknown', 'known']
    assert _argument_rows(paths[-1])['data']['value'] == 'photo'


def test_js06_implicit_callback_arguments_ignore_defaults_and_this_arg(js):
    paths = _chains(js, """function uploadFile(item = true, index = 1, list) {}
function submit() { rows.map(uploadFile, false); task.then(uploadFile) }""")['callback_paths']
    assert [row['source'] for row in paths[0]['parameter_flow'][0]['arguments']] == [
        'element', 'index', 'collection']
    assert all(row['status'] == 'unknown' and row['expression'] is None
               for p in paths for row in p['parameter_flow'][0]['arguments'])


def test_js06_callbacks_preserve_direct_budget_and_bound_cycles(js):
    source = """function uploadFile() {}
function submit() { setTimeout(uploadFile, 10); task.then(uploadFile); uploadFile() }"""
    limited = _chains(js, source, max_paths=1)
    assert len(limited['paths']) == len(limited['callback_paths']) == 1
    assert 'path_limit' in limited['truncated_reasons']
    deep = _chains(js, """function uploadFile() {}
function submit() { task.then(() => items.map(() => uploadFile())) }""", max_depth=2)
    assert 'depth_limit' in deep['truncated_reasons']
    assert len(deep['callback_paths'][0]['sites']) == 2
    cycle = _chains(js, 'function uploadFile() { setTimeout(uploadFile, 20) }')
    assert cycle['callback_paths'][0]['stop_reason'] == 'cycle'


def test_js06_anonymous_default_callback_resumes_through_import(js):
    result = _cross_context(js, {
        'api.ts': 'export function uploadFile(file) {}',
        'service.ts': "import {uploadFile} from './api'; export default xs => xs.map(x => uploadFile(x))",
        'page.ts': "import run from './service'; function submit(){ run(items) }",
    })['javascript_cross_file_chains']
    assert result['paths'][0]['stop_reason'] == 'anonymous_callback'
    [path] = result['callback_paths']
    assert path['functions'] == ['submit', 'run', '<anonymous>', 'uploadFile']
    assert path['sites'][1]['file_path'] == 'service.ts'
    assert path['sites'][1]['callback']['method'] == 'map'


def test_js06_mcp_callbacks_survive_indexed_and_compact_views(js, tmp_path):
    import asyncio
    from myagent_mcp.server import create_server

    (tmp_path / 'api.ts').write_text('export async function uploadFile(data) {}', encoding='utf8')
    (tmp_path / 'page.ts').write_text("""import { uploadFile as send } from './api'
async function submit() { await ready().then(send) }""", encoding='utf8')
    server, engine = create_server(str(tmp_path), auto_index=False)
    try:
        def lookup(**options):
            params = {'path': 'api.ts', 'symbol': 'uploadFile', **options}
            _, result = asyncio.run(server.call_tool('code_context', params))
            assert not result['error']
            return result['data']

        key = 'javascript_cross_file_chains'
        full = lookup(mode='source', response_detail='full')['test_evidence'][key]
        assert full['paths'] == []
        [path] = full['callback_paths']
        assert path['functions'] == ['submit', 'uploadFile']
        assert path['sites'][0]['callback']['registration_awaited']
        assert path['async_steps'] == [dict(site_index=0, awaited=False, caller_async=True, callee_async=True)]
        assert lookup()['test_search'][key] == full
        engine.index.refresh()
        engine.guard.baseline_fingerprint = engine.index.index_fingerprint()
        assert lookup(mode='indexed')['test_search'][key] == full
        assert key not in lookup(max_related=0)['test_search']
        assert key not in lookup(include_tests=False, response_detail='full')['test_evidence']
    finally:
        engine.close()


def test_js06_callbacks_reuse_scan_and_distinguish_both_then_handlers(js, monkeypatch):
    from myagent_mcp import javascript_callers

    scan, files = javascript_callers._scan_references, []

    def counted(*args, **kwargs):
        files.append(True)
        return scan(*args, **kwargs)

    monkeypatch.setattr(javascript_callers, '_scan_references', counted)
    paths = _chains(js, """function uploadFile(a) {}
function check(x) { uploadFile(x) }
function submit() { verify().then(check, err => check(err)) }""")['callback_paths']
    assert len(files) == 1
    assert [p['sites'][0]['callback']['trigger'] for p in paths] == ['fulfilled', 'rejected']
    assert [p['functions'] for p in paths] == [
        ['submit', 'check', 'uploadFile'], ['submit', '<anonymous>', 'check', 'uploadFile']]

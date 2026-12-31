"""JS-07. Bind a call to the actual declaration, including through an object or alias."""
import time

import pytest

from myagent_mcp.engine import Engine
from myagent_mcp.javascript_callers import javascript_same_file_callers
from myagent_mcp.services import code_context


@pytest.fixture
def js(tmp_path):
    engine = Engine(tmp_path)
    try:
        if not all(engine.index.tree_sitter.can_parse(lang) for lang in ('javascript', 'typescript')):
            pytest.skip('requires JS/TS parsers')
        yield engine
    finally:
        engine.close()


def lookup(js, source, name='uploadFile', *, file='api.ts', limit=8, target=None):
    return javascript_same_file_callers(
        source, file, target or {'name': name}, runtime=js.index.tree_sitter,
        deadline=time.monotonic()+5, max_depth=4, max_paths=limit)


@pytest.mark.parametrize('file', ['api.js', 'api.ts', 'api.tsx'])
def test_object_keys_alias_destructuring_and_scope(js, file):
    source = """function uploadFile(data) {}
const api = { upload: uploadFile, uploadFile }
const db = { upload: other }
const send = uploadFile
const {upload: save} = api
function submit() { api.upload(1) }
function retry() { api['upload'](2) }
function rename() { send(3) }
function unpack() { save(4) }
function short() { api.uploadFile(5) }
function wrong(api, send) { api.upload(6); db.upload(7); send(8) }
function shadow() { const save = other; save(9) }"""
    result = lookup(js, source, file=file)
    names = ['submit', 'retry', 'rename', 'unpack', 'short']
    assert [c['name'] for c in result['callers']] == names
    paths = result['chains']['paths']
    assert [p['functions'][0] for p in paths] == names
    assert [p['parameter_flow'][0]['arguments'][0]['value'] for p in paths] == [1, 2, 3, 4, 5]
    assert all(p['sites'][0]['dispatch']['resolution'] == 'lexical' for p in paths)


def test_indirect_binding_stays_with_its_own_object(js):
    [path] = lookup(js, """function uploadFile(data) {}
const service = {upload: uploadFile}
const api = service
const {upload} = api
const send = upload
function submit() { send('photo') }
function shadow() { const service = {upload: other}; service.upload(1) }""")['chains']['paths']
    assert path['functions'] == ['submit', 'uploadFile']
    assert path['parameter_flow'][0]['arguments'][0]['value'] == 'photo'


def test_dynamic_switch_matches_each_path_independently(js):
    source = """function uploadFile(data) {}
function deleteFile(data) {}
const actions = {upload: uploadFile, remove: deleteFile}
function submit(type, file) { actions[type](file) }
function drop() { submit('remove', 'a') }
function click() { submit('upload', 'b') }
function dynamic() { submit(read(), 'c') }"""
    for name, entry, key in [('uploadFile', 'click', 'upload'), ('deleteFile', 'drop', 'remove')]:
        paths = lookup(js, source, name)['chains']['paths']
        assert [p['functions'][0] for p in paths] == [entry, 'dynamic']
        assert [p['resolution'] for p in paths] == ['lexical', 'candidate']
        assert paths[0]['sites'][-1]['dispatch']['key_value'] == key
        dispatch = paths[1]['sites'][-1]['dispatch']
        assert dispatch['candidates'] == {'upload': 'uploadFile', 'remove': 'deleteFile'}
        assert dispatch['resolution'] == 'candidate'
    limited = lookup(js, source, limit=1)['chains']
    assert limited['paths'][0]['functions'][0] == 'click' and limited['truncated']


def test_object_member_caller_continues_outwards(js):
    result = lookup(js, """function uploadFile(file) {}
const api = { save(file) { uploadFile(file) } }
const db = { save(file) { other(file) } }
function click() { api.save('ok') }
function invalid() { db.save('db') }""")
    [path] = result['chains']['paths']
    assert path['functions'] == ['click', 'save', 'uploadFile']
    assert path['parameter_flow'][1]['arguments'][0]['value'] == 'ok'


@pytest.mark.parametrize('member', ['upload(file) {}', 'upload: file => file', 'upload: function(file) {}'])
def test_object_method_target_uses_qualified_name(js, member):
    source = f"""const api = {{ {member} }}
const db = {{ upload(file) {{}} }}
function submit() {{ api.upload(1) }}
function wrong() {{ db.upload(2) }}"""
    result = lookup(js, source, target={'kind': 'method', 'name': 'upload', 'qualified_name': 'api.upload'})
    [path] = result['chains']['paths']
    assert path['functions'] == ['submit', 'upload']
    assert [c['name'] for c in result['callers']] == ['submit']


@pytest.mark.parametrize('change', [
    'api.upload = other', 'delete api.upload', 'api[name] = other',
    'const ref = api; ref.upload = other', 'mutate(api)', 'Object.assign(api, overrides)',
])
def test_object_changes_cannot_leave_certain_binding(js, change):
    source = f"""function uploadFile() {{}}
const api = {{upload: uploadFile}}
{change}
function click() {{ api.upload() }}"""
    result = lookup(js, source)
    assert result['callers'][0]['resolution'] == 'candidate'
    assert result['chains']['paths'][0]['resolution'] == 'candidate'


def test_function_alias_reassignment_cannot_confirm_target(js):
    result = lookup(js, """function uploadFile() {}
let send = uploadFile
send = other
function click() { send() }""")
    assert result['chains']['paths'][0]['resolution'] == 'candidate'


def test_imported_function_through_dynamic_key(js):
    for file, text in {
        'api.ts': 'export function uploadFile(file) {}',
        'service.ts': """import {uploadFile as send} from './api'
const actions = { upload: send, remove: removeFile }
export function dispatch(key, f) { if (key) actions[key](f) }""",
        'page.ts': """import {dispatch} from './service'
function submit() { dispatch('upload', 'photo') }
function wrong() { dispatch('remove', 'photo') }""",
    }.items():
        (js.workspace.root / file).write_text(text, encoding='utf8')
    evidence = code_context(js, 'api.ts', symbol='uploadFile', mode='source')['data']['test_evidence']
    [path] = evidence['javascript_cross_file_chains']['paths']
    assert path['functions'] == ['submit', 'dispatch', 'uploadFile']
    assert path['branch_match'] == 'matched'
    assert path['sites'][-1]['local_name'] == 'send'
    assert path['parameter_flow'][-1]['arguments'][0]['value'] == 'photo'


@pytest.mark.parametrize('extract', ['const send = api.send', 'const {send} = api'])
@pytest.mark.parametrize('mutation', ['', 'api.send = other', 'if (flag) alias.send = other'])
def test_repacked_method_keeps_receiver_uncertainty(js, extract, mutation):
    result = lookup(js, f"""function uploadFile() {{}}
function other() {{}}
const api = {{send: uploadFile}}
const alias = api
{mutation}
{extract}
const wrap = {{send}}
const wrapped = wrap.send
const actions = {{wrapped}}
function submit() {{ actions.wrapped() }}""")
    expected = 'candidate' if mutation else 'lexical'
    [caller] = result['callers']
    [row] = result['chains']['paths']
    assert caller['resolution'] == row['resolution'] == expected
    assert row['sites'][0]['dispatch']['resolution'] == expected


@pytest.mark.parametrize('extract', ['const send = api.send', 'const {send} = api'])
def test_method_copied_before_top_level_replacement_remains_stable(js, extract):
    result = lookup(js, f"""function uploadFile() {{}}
const api = {{send: uploadFile}}
{extract}
api.send = other
const actions = {{send}}
function submit() {{ actions.send() }}""")
    [row] = result['chains']['paths']
    assert row['resolution'] == 'lexical'


@pytest.mark.parametrize('file,member', [
    ('api.ts', 'upload: x => x'), ('api.ts', 'upload(x) {return x}'),
    ('service.ts', 'upload: x => x'), ('api.ts', None),
])
def test_qualified_member_takes_precedence_over_module_spelling(js, file, member):
    obj = f'const api = {{ {member} }}' if member else ''
    text = f"""function upload() {{}}
{obj}
function submit() {{ api.upload(1) }}
function free() {{ upload() }}"""
    (js.workspace.root / file).write_text(text, encoding='utf8')
    js.index.refresh()
    js.guard.baseline_fingerprint = js.index.index_fingerprint()
    for mode in ('source', 'indexed'):
        for symbol, expected in [('api.upload', 'submit' if member else 'free'), ('upload', 'free')]:
            result = code_context(js, file, symbol=symbol, mode=mode)
            assert not result['error']
            evidence = result['data']['test_evidence']
            if symbol == 'upload' and member and result['data']['target_resolution'] == 'not_resolved':
                assert not evidence.get('javascript_same_file_callers')
                continue
            assert [c['name'] for c in evidence['javascript_same_file_callers']] == [expected]
            assert evidence['javascript_same_file_chains']['paths'][0]['functions'] == [expected, 'upload']


def test_qualified_direct_query_avoids_same_named_free_function(js):
    result = lookup(js, """function upload() {}
const api = {upload: x => x}
function submit() {api.upload(1)}
function free() {upload()}""", target={'name': 'upload', 'qualified_name': 'api.upload'})
    assert [c['name'] for c in result['callers']] == ['submit']


@pytest.mark.parametrize('query', [{'line': 2}, {'symbol': 'upload'}])
@pytest.mark.parametrize('file', ['service.ts', 'src/file.service.ts'])
def test_method_location_does_not_use_module_name_as_receiver(js, query, file):
    source = js.workspace.root / file
    source.parent.mkdir(exist_ok=True)
    source.write_text("""export const api = {
  upload(file) { return file }
}
function submit() { api.upload('local') }""", encoding='utf8')
    (js.workspace.root / 'page.ts').write_text(
        f"import {{api}} from './{file[:-3]}'; function click() {{ api.upload('remote') }}", encoding='utf8')
    js.index.refresh()
    js.guard.baseline_fingerprint = js.index.index_fingerprint()
    for mode in ('source', 'indexed'):
        evidence = code_context(js, file, mode=mode, **query)['data']['test_evidence']
        assert [c['name'] for c in evidence.get('javascript_same_file_callers', [])] == ['submit']
        [row] = evidence['javascript_cross_file_chains']['paths']
        assert row['functions'] == ['click', 'upload']


@pytest.mark.parametrize('member', ['upload(file) { return file }', 'upload: file => file'])
def test_exported_method_never_matches_an_independent_export(js, member):
    (js.workspace.root / 'service.ts').write_text(f"""function upload(file) {{}}
const api = {{ {member} }}
export {{api, upload}}""", encoding='utf8')
    (js.workspace.root / 'page.ts').write_text("""import {api, upload as send} from './service'
function submit() { api.upload('object') }
function free() { send('plain') }""", encoding='utf8')
    for query, caller, value in [({'symbol': 'api.upload'}, 'submit', 'object'), ({'line': 1}, 'free', 'plain')]:
        evidence = code_context(js, 'service.ts', mode='source', **query)['data']['test_evidence']
        [row] = evidence['javascript_cross_file_chains']['paths']
        assert row['functions'] == [caller, 'upload']
        assert row['parameter_flow'][0]['arguments'][0]['value'] == value


@pytest.mark.parametrize('definition', [
    '{ upload(file) { return file } } as const', '{ upload: file => file } as const',
    '{ upload: send }', '({ upload: send } as const)', '{ upload: (send) }', '{ upload: send as Fn }',
])
def test_qualified_query_follows_only_the_requested_property(js, definition):
    source = f"""function upload(file) {{}}
function send(file) {{ return file }}
export const api = {definition}
const db = {{upload: send}}
function submit() {{ api.upload('yes') }}
function wrong() {{ upload('no'); send('no'); db.upload('no') }}"""
    target = {'name': 'upload', 'qualified_name': 'api.upload'}
    assert [c['name'] for c in lookup(js, source, target=target)['callers']] == ['submit']
    (js.workspace.root / 'api.ts').write_text(source, encoding='utf8')
    js.index.refresh()
    js.guard.baseline_fingerprint = js.index.index_fingerprint()
    for mode in ('source', 'indexed'):
        evidence = code_context(js, 'api.ts', symbol='api.upload', mode=mode)['data']['test_evidence']
        [row] = evidence['javascript_same_file_chains']['paths']
        assert row['functions'] == ['submit', 'upload']
        assert row['parameter_flow'][0]['arguments'][0]['value'] == 'yes'


def test_unresolved_property_cannot_fall_back_to_a_bare_function(js):
    source = """function upload() {}
const api = {upload: missing}
function wrong() { upload() }"""
    target = {'name': 'upload', 'qualified_name': 'api.upload'}
    result = lookup(js, source, target=target)
    assert result['status'] == 'target_not_found' and not result['callers']


@pytest.mark.parametrize('definition', [
    'export const api = {upload: uploadFile}',
    'const api = {upload: uploadFile}; export {api}',
])
def test_imported_receiver_and_renamed_destructuring(js, definition):
    (js.workspace.root / 'service.ts').write_text('function uploadFile(file) {}\n' + definition, encoding='utf8')
    (js.workspace.root / 'page.ts').write_text("""import {api as files} from './service'
const {upload: send} = files
function page() { send('a') }
function wrong(files) { files.upload(1) }""", encoding='utf8')
    data = code_context(js, 'service.ts', symbol='uploadFile', mode='source')['data']
    [path] = data['test_evidence']['javascript_cross_file_chains']['paths']
    assert path['functions'] == ['page', 'uploadFile']
    assert path['sites'][0]['local_name'] == 'files'


@pytest.mark.parametrize('file', ['service.ts', 'api.ts'])
@pytest.mark.parametrize('definition', ['upload: x => x', 'upload(x) { return x }'])
def test_mcp_qualified_method_lookup_is_consistent_after_indexing(js, definition, file):
    (js.workspace.root / file).write_text(f"""export const api = {{ {definition} }}
const other = {{ upload(x) {{}} }}
function page() {{ api.upload('photo') }}
function wrong() {{ other.upload('fake') }}""", encoding='utf8')
    js.index.refresh()
    js.guard.baseline_fingerprint = js.index.index_fingerprint()
    for mode in ('source', 'indexed'):
        result = code_context(js, file, symbol='api.upload', mode=mode)
        assert not result['error']
        data = result['data']
        assert data['target_symbol'] == 'api.upload'
        [path] = data['test_evidence']['javascript_same_file_chains']['paths']
        assert path['functions'] == ['page', 'upload']


@pytest.mark.parametrize('key,expected', [('upload', True), ('remove', False)])
def test_stable_module_key_and_guard_filter_both_views(js, key, expected):
    source = f"""function uploadFile() {{}}
const actions = {{upload: uploadFile, remove: other}}
const type = '{key}'
function submit() {{ actions[type]() }}
function check(flag) {{ if (flag === '{key}') actions[flag]() }}"""
    result = lookup(js, source)
    paths = result.get('chains', {}).get('paths', [])
    assert [p['functions'][0] for p in paths] == (['submit', 'check'] if expected else [])
    assert [c['name'] for c in result['callers']] == (['submit', 'check'] if expected else [])
    assert all(p['resolution'] == 'lexical' for p in paths)


def test_key_modified_since_guard_is_not_assumed_known(js):
    result = lookup(js, """function uploadFile() {}
const actions = {upload: uploadFile, remove: other}
function submit(key) { if (key === 'remove') { key = read(); actions[key]() } }""")
    assert result['chains']['paths'][0]['resolution'] == 'candidate'


def test_same_function_under_two_keys_does_not_duplicate_calls(js):
    result = lookup(js, """function uploadFile() {}
const actions = {upload: uploadFile, retry: uploadFile}
function check(key) { actions[key]() }
function submit() { check('retry') }""")
    [path] = result['chains']['paths']
    assert path['resolution'] == 'lexical'
    assert set(path['sites'][-1]['dispatch']['keys']) == {'upload', 'retry'}


def test_late_assignment_is_evidence_for_both_possible_functions(js):
    source = """function uploadFile() {}
function removeFile() {}
const api = {upload: removeFile}
if (enabled) api.upload = uploadFile
function upload() { api.upload() }"""
    for name in ('uploadFile', 'removeFile'):
        [path] = lookup(js, source, name)['chains']['paths']
        assert path['functions'] == ['upload', name] and path['resolution'] == 'candidate'


def test_dynamic_call_inside_callback_keeps_two_kinds_of_evidence(js):
    result = lookup(js, """function uploadFile(data) {}
const api = {upload: uploadFile}
function submit() { task.then(file => api.upload(file)) }""")['chains']
    [path] = result['callback_paths']
    assert path['functions'] == ['submit', '<anonymous>', 'uploadFile']
    assert path['sites'][0]['callback']['trigger'] == 'fulfilled'
    assert path['sites'][1]['dispatch']['object'] == 'api'
    assert path['resolution'] == 'candidate'


def test_loop_bound_shared_scan_and_candidate_limit(js, monkeypatch):
    from myagent_mcp import javascript_callers
    original = javascript_callers._scan_references
    scans = []

    def counted(*args, **kwargs):
        scans.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(javascript_callers, '_scan_references', counted)
    fields = ', '.join(f'k{i}: fn{i}' for i in range(25))
    result = lookup(js, f"""function uploadFile(data) {{}}
const actions = {{upload: uploadFile, {fields}}}
function choose(key) {{ actions[key](1) }}
function submit() {{ choose(read()) }}""")['chains']
    assert len(scans) == 1
    dispatch = result['paths'][0]['sites'][-1]['dispatch']
    assert dispatch['candidates_truncated'] and len(dispatch['candidates']) <= 12
    recursive = lookup(js, """function uploadFile() { api.retry() }
const api = {retry: uploadFile}""")['chains']
    assert recursive['paths'][0]['stop_reason'] == 'cycle'


def test_excessive_alias_chain_is_bounded_without_inventing_a_call(js):
    aliases = '\n'.join(f'const a{i+1} = a{i}' for i in range(100))
    result = lookup(js, f"""function uploadFile() {{}}
const a0 = uploadFile
{aliases}
function submit() {{ a100() }}""")['chains']
    assert 'dispatch_budget' in result['truncated_reasons'] and not result['paths']


def test_stable_mapping_ignores_unrelated_writes_and_non_calls(js):
    result = lookup(js, """function uploadFile() {}
const api = { upload: uploadFile, remove: other }
api.remove = replacement
function page() { const save = api.upload; save() }
function notACall() { return api.upload }
function pass() { log(api.upload) }""")
    [path] = result['chains']['paths']
    assert path['resolution'] == 'lexical' and path['functions'][0] == 'page'


def test_shadowed_object_key_and_getters_never_create_a_false_match(js):
    result = lookup(js, """function uploadFile() {}
const api = { get upload() {return uploadFile} }
function wrong() { api.upload() }
function mock(uploadFile) {
  const api = {upload: uploadFile}
  api.upload()
}""")
    assert not result['callers'] and not result.get('chains', {}).get('paths')


def test_key_and_argument_can_read_the_same_object(js):
    paths = lookup(js, """function uploadFile(file) {}
const actions = {upload: uploadFile, remove: other}
function submit(opts) { actions[opts.mode](opts.file) }
function click() { submit({mode:'upload', file:'photo'}) }
function wrong() { submit({mode:'remove', file:'fake'}) }""")['chains']['paths']
    [path] = paths
    assert path['functions'] == ['click', 'submit', 'uploadFile']
    assert path['parameter_flow'][-1]['arguments'][0]['value'] == 'photo'

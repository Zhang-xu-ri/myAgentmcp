import json

import pytest

from myagent_mcp.engine import Engine
from myagent_mcp.services import code_context


@pytest.fixture
def alias_project(tmp_path, monkeypatch):
    for name in ('src', 'lib', 'config'):
        (tmp_path/name).mkdir()
    (tmp_path/'src/app.ts').write_text(
        "import { normalize } from '@helpers';\nexport function render(value: string) { return normalize(value); }\n")
    (tmp_path/'lib/helpers.ts').write_text('export function normalize(value: string) { return value.trim(); }\n')
    (tmp_path/'tsconfig.json').write_text('{"extends":"./config/paths.json"}')
    (tmp_path/'config/paths.json').write_text(json.dumps({
        'compilerOptions': {'paths': {'@helpers':['../lib/helpers.ts']}}}))
    engine = Engine(tmp_path)
    monkeypatch.setattr(engine.workspace, 'iter_files', lambda **_: pytest.fail('must not enumerate repository'))
    try:
        yield engine, tmp_path
    finally:
        engine.close()


def test_source_follows_existing_tsconfig_alias_with_config_witnesses(alias_project):
    engine, _ = alias_project
    result = code_context(engine, 'src/app.ts', symbol='render', mode='source')
    assert result['error'] is None
    data = result['data']
    assert any(s['file_path']=='lib/helpers.ts' and 'return value.trim()' in s['text'] for s in data['snippets'])
    assert {s['file_path'] for s in data['snippets'] if s['role']=='path_alias_config'} == {
        'tsconfig.json', 'config/paths.json'}
    assert data['source_analysis']['path_aliases']['status'] == 'used'
    assert data['snippets'][0]['role'] == 'target'
    assert data['source_chars_returned'] <= data['max_chars']
    assert engine.index.index_coverage()['status'] == 'not_run'


def test_disabled_related_context_does_not_load_alias_configuration(alias_project):
    engine, _ = alias_project
    data = code_context(engine, 'src/app.ts', symbol='render', mode='source', max_related=0)['data']
    assert data['witness_files_checked'] == 1
    assert 'path_aliases' not in data['source_analysis']
    assert {s['file_path'] for s in data['snippets']} == {'src/app.ts'}


@pytest.mark.parametrize('config', [
    '{"extends":"./absent.json"}',
    '{"extends":"../outside.json"}',
    '{"compilerOptions":{"paths":{"@helpers":["lib/helpers"]}}}',
    '{broken',
    '{"extends":"./tsconfig.json"}',
])
def test_source_alias_does_not_guess_invalid_or_ambiguous_targets(alias_project, config):
    engine, root = alias_project
    (root/'lib/helpers.js').write_text('export function normalize(value) { return "wrong"; }\n')
    (root/'tsconfig.json').write_text(config)
    data = code_context(engine, 'src/app.ts', symbol='render', mode='source')['data']
    assert not any(s['role']=='imported_source' for s in data['snippets'])
    assert not data['source_dependencies']['candidates']


def test_source_alias_config_changes_invalidate_packet(alias_project, monkeypatch):
    engine, _ = alias_project
    actual_hash = engine.workspace.hash_file
    monkeypatch.setattr(engine.workspace, 'hash_file',
        lambda path, **kwargs: '0'*64 if path=='config/paths.json' else actual_hash(path, **kwargs))
    result = code_context(engine, 'src/app.ts', symbol='render', mode='source')
    assert result['error']['code'] == 'SOURCE_CHANGED' and result['data'] is None


def test_deadline_cannot_promote_an_incomplete_path_probe_to_unique(alias_project, monkeypatch):
    from myagent_mcp.source_aliases import _SourceAliases
    engine, _ = alias_project
    original = _SourceAliases._is_available
    def expire_after_hit(resolver, path):
        found = original(resolver, path)
        if found:
            resolver._source_deadline = 0
        return found
    monkeypatch.setattr(_SourceAliases, '_is_available', expire_after_hit)
    result = code_context(engine, 'src/app.ts', symbol='render', mode='source')
    assert result['error'] is None
    assert not result['data']['source_dependencies']['candidates']


def test_static_vite_alias_uses_same_source_navigation(alias_project):
    engine, root = alias_project
    (root/'tsconfig.json').write_text('{}')
    (root/'vite.config.ts').write_text(
        "import { defineConfig } from 'vite';\nimport { resolve } from 'node:path';\n"
        "export default defineConfig({resolve: {alias: {'@helpers': resolve(__dirname, './lib/helpers.ts')}}});\n")
    data = code_context(engine, 'src/app.ts', symbol='render', mode='source')['data']
    assert any(s['file_path']=='lib/helpers.ts' and 'return value.trim()' in s['text'] for s in data['snippets'])
    assert any(s['file_path']=='vite.config.ts' and s['role']=='path_alias_config' for s in data['snippets'])


def test_answer_keeps_truncated_configuration_continuation(alias_project):
    from myagent_mcp.response_view import answer_context
    engine, root = alias_project
    paths = {'@helpers':['lib/helpers.ts'], **{f'@unused{i}':[f'lib/unused{i}.ts'] for i in range(80)}}
    (root/'tsconfig.json').write_text(json.dumps({'compilerOptions':{'paths':paths}}, indent=2))
    response = code_context(engine, 'src/app.ts', symbol='render', mode='source', max_chars=2000)
    answer = answer_context(response)['data']
    config = next(s for s in answer['sources'].values() if s['role']=='path_alias_config')
    assert config['range_truncated']
    assert config['next']['line'] == config['end_line'] + 1
    assert config['next']['expected_source_sha256'] == config['file_hash']
    assert config['next']['response_detail'] == 'answer'

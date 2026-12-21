import json

import anyio

from myagent_mcp.answer_sources import AnswerSources, ENVIRONMENT_KEY
from myagent_mcp.server import ASK_INDEX_TOOLS, create_server


def test_ask_advertises_and_enforces_only_read_only_tools(tmp_path, monkeypatch):
    root = tmp_path / 'repo'
    root.mkdir()
    (root / 'app.py').write_text('def value(): return 42\n', encoding='utf-8')
    monkeypatch.delenv(ENVIRONMENT_KEY, raising=False)
    full, full_engine = create_server(str(root))
    registry = AnswerSources.create(tmp_path / 'sources.sqlite', root)
    monkeypatch.setenv(ENVIRONMENT_KEY, str(registry.path))
    ask, ask_engine = create_server(str(root))
    executions = []

    @ask.tool()
    def undeclared_tool() -> dict:
        executions.append('called')
        return {'unexpected': True}

    async def exercise():
        ordinary = await full.list_tools()
        expected = {tool.name for tool in ordinary
                    if tool.annotations and tool.annotations.readOnlyHint is True} - ASK_INDEX_TOOLS
        listed = await ask.list_tools()
        assert {tool.name for tool in listed} == expected
        assert max(len(tool.description or '') for tool in listed) < 400
        assert 'never exhaustive' in next(tool.description for tool in listed if tool.name == 'find_symbols')
        excluded = {tool.name for tool in ordinary} - expected
        assert excluded == {'preview_repair', 'recover_repair', 'verify_behavior', 'verify_build', 'verify_tests', 'apply_candidate', 'learn'} | ASK_INDEX_TOOLS
        # Hiding a schema alone must not permit direct calls to execute it.
        for name in excluded | {'undeclared_tool', 'missing_tool'}:
            rejected = await ask.call_tool(name, {})
            assert rejected.isError
            assert rejected.structuredContent['error']['code'] == 'TOOL_NOT_AVAILABLE'
        assert not executions
        _, source = await ask.call_tool('code_context', {
            'path': 'app.py', 'symbol': 'value', 'response_detail': 'answer', 'max_related': 0})
        assert source['error'] is None
        assert any('return 42' in row['text'] for row in source['data']['sources'].values())
        assert registry.merge({}).keys() == source['data']['sources'].keys()
        info = json.loads(list(await ask.read_resource('myagent://server/info'))[0].content)
        assert info['session_mode'] == 'read_only_ask'
        assert 'unavailable' in info['verification']
        assert set(info['tool_availability']['hidden_without_index']) == ASK_INDEX_TOOLS
        assert 'verify_behavior' not in ask.instructions
        assert 'current-source excerpts already supplied' in ask.instructions
        assert 'data.sources' in ask.instructions
        assert 'Follow the continuation for a missing premise' in ask.instructions
        assert 'find_symbols(mode="source")' in ask.instructions
        assert 'code_context_batch' in ask.instructions
        assert any(tool.name == 'investigate_change_packet' for tool in listed)
        batch = next(tool for tool in listed if tool.name == 'code_context_batch')
        size = batch.inputSchema['$defs']['SourceRead']['properties']['max_chars']
        assert (size['minimum'], size['maximum']) == (500, 4000)
        # Ordinary servers retain the complete repair and execution surface.
        assert 'verify_behavior' in full.instructions
        assert {tool.name for tool in await full.list_tools()} == {tool.name for tool in ordinary}

    try:
        anyio.run(exercise)
    finally:
        ask_engine.close()
        full_engine.close()


def test_structured_only_wire_mode_removes_duplicate_text_payload(tmp_path, monkeypatch):
    root = tmp_path / 'repo'
    root.mkdir()
    (root / 'app.py').write_text('def value():\n    return 42\n', encoding='utf-8')
    monkeypatch.setenv('MYAGENT_MCP_WIRE_MODE', 'structured_only')
    server, engine = create_server(str(root))

    async def exercise():
        content, structured = await server.call_tool('code_context', {
            'path': 'app.py', 'symbol': 'value', 'response_detail': 'answer', 'max_related': 0})
        assert structured['error'] is None
        assert content == []
        info = json.loads(list(await server.read_resource('myagent://server/info'))[0].content)
        assert info['wire_mode'] == 'structured_only'

    try:
        anyio.run(exercise)
    finally:
        engine.close()


def test_cli_wire_mode_is_accepted_for_ask(monkeypatch):
    from myagent_mcp import __main__ as cli
    monkeypatch.setattr(cli.sys, 'argv', ['myagent-mcp', 'ask', '--wire-mode', 'structured_only'])
    args = cli._parser().parse_args()
    assert args.wire_mode == 'structured_only'

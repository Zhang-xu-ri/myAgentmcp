import json
from pathlib import Path
import subprocess
import sys
import tomllib
import pytest

from myagent_mcp.client_config import render_client_config
from myagent_mcp.server import create_server


def test_codex_config_pins_current_runtime_and_waits_for_mcp(tmp_path):
    root=tmp_path/'space 中文'
    root.mkdir()
    result=tomllib.loads(render_client_config('codex',root))['mcp_servers']['myagent']
    assert result['command']==str(Path(sys.executable).resolve())
    assert result['args']==['-m','myagent_mcp','serve','--workspace',str(root.resolve())]
    assert result['required'] is True and result['startup_timeout_sec']==30 and result['tool_timeout_sec']==90
    assert not (root/'.agent').exists()


def test_client_config_can_emit_structured_only_wire_mode(tmp_path):
    result = tomllib.loads(render_client_config('codex', tmp_path, wire_mode='structured_only'))
    assert result['mcp_servers']['myagent']['args'][-2:] == ['--wire-mode', 'structured_only']


def test_claude_has_only_portable_stdio_fields(tmp_path):
    value=json.loads(render_client_config('claude',tmp_path,'index.db',tmp_path))['mcpServers']['myagent']
    assert set(value)=={'command','args'}
    assert value['args'][-4:]==['--database','index.db','--data-root',str(tmp_path.resolve())]


def test_cli_generates_parseable_config_without_index_or_database(tmp_path):
    result=subprocess.run([sys.executable,'-m','myagent_mcp','client-config','--workspace',str(tmp_path)],
        capture_output=True,check=True)
    config=tomllib.loads(result.stdout.decode())
    assert config['mcp_servers']['myagent']['required']
    assert not (tmp_path/'.agent').exists()


def test_initial_client_description_keeps_read_review_verify_and_preservation(tmp_path):
    server,engine=create_server(str(tmp_path))
    try:
        summary=server.instructions[:260]
        for word in ('code_context','review_patch_contract','verify_behavior','relation=preserves','action_source'):
            assert word in summary
    finally:
        engine.close()


def test_optional_workflow_is_client_configuration_and_keeps_mcp_wiring(tmp_path):
    plain = tomllib.loads(render_client_config('codex',tmp_path))
    configured = tomllib.loads(render_client_config('codex',tmp_path,with_workflow=True))
    assert configured['mcp_servers'] == plain['mcp_servers']
    assert 'developer_instructions' not in plain
    text = configured['developer_instructions']
    assert 'source_question' in text and 'next.arguments' in text and 'upstream_calls' in text
    assert 'verification_status(mode="requirements")' in text and 'replay_check before editing' in text
    assert 'before editing to establish failures' in text and 'same checks without weakening' in text
    assert 'relation="equal"' in text and 'state=fail' not in text
    assert 'pre-action snapshot to the post-action state' in text
    assert 'public representation' in text and 'JSON Schema' in text
    assert 'Use compact tool responses by default' in text
    assert 'expected value is copied from the observed output' in text
    with pytest.raises(ValueError,match='Codex'):
        render_client_config('claude',tmp_path,with_workflow=True)


def test_cli_workflow_flag_is_explicit_and_parseable(tmp_path):
    result=subprocess.run([sys.executable,'-m','myagent_mcp','client-config','--workspace',str(tmp_path),'--with-workflow'],
        capture_output=True,check=True)
    data=tomllib.loads(result.stdout.decode())
    assert data['mcp_servers']['myagent']['required']
    assert 'verify_behavior' in data['developer_instructions']
    assert not (tmp_path/'.agent').exists()

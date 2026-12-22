import hashlib
import json
import sys

import pytest

from myagent_mcp import services
from myagent_mcp.engine import Engine
from myagent_mcp.required_preview import bind_readonly_examples


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "repo"
    pkg = root / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").touch()
    (pkg / "api.py").write_bytes(
        b"from .helpers import Bad, Missing, parse_part\n"
        b"def parse_value(value, *, strict=False):\n    raise NotImplementedError\n"
    )
    (pkg / "helpers.py").write_bytes(
        b"class Bad(Exception): pass\nclass Missing(Exception): pass\n"
        b"def parse_part(value, *, strict=False):\n"
        b'    def callback():\n        if value:\n            raise Bad("nested")\n'
        b'    if not value:\n        raise Missing("no input")\n'
        b'    if strict and value == "bad":\n        raise Bad("invalid")\n    return value\n'
    )
    (root / "noxfile.py").write_bytes(b'TOOLS = {"wheel": True}\ndef tool(name):\n    return TOOLS[name]\n')
    engine = Engine(root)
    try:
        yield engine
    finally:
        engine.close()


def ask(engine, **kwargs):
    args = {
        "requirement": "Implement parse_value for wheel. Reuse existing helpers.",
        "source_path": "pkg/api.py",
        "source_symbol": "parse_value",
        "max_chars": 5000,
    }
    return services.investigate_change_packet(engine, **{**args, **kwargs})


def test_completion_is_not_a_registry_example(project):
    data = ask(project)["data"]
    top = data["locations"][0]
    assert top["symbol"] == "parse_value" and top["kind"] == "completion_target"
    assert data["before_edit"]["check_implementation"] == top["source_id"]
    assert data["sources"][top["source_id"]]["role"] == "completion_target"
    contract = data["generation_contract"]
    target = project.workspace.root / "pkg/api.py"
    assert contract["edit_base"] == {
        "start_line": 3,
        "end_line": 3,
        "source_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    }
    assert sum(len(r["text"]) for r in data["sources"].values()) <= 5000
    guards = [data["sources"][i]["text"] for i in contract["imported_error_branches"]]
    assert len(guards) == 2 and "no input" in guards[0] and "invalid" in guards[1]
    assert "nested" not in "".join(guards)
    assert not contract["evidence_limits"]["caller_error_translation_verified"]


def test_no_wrong_edit_site(project):
    assert "completion_site" not in ask(project, source_path="noxfile.py")["data"]
    assert "completion_site" not in ask(project, source_symbol="missing")["data"]
    assert "completion_site" not in ask(project, requirement="参考 parse_value，补全 parse_other")["data"]
    path = project.workspace.root / "pkg/api.py"
    source = path.read_bytes()
    path.write_bytes(source + source)
    assert "completion_site" not in ask(project)["data"]
    path.write_bytes(source.replace(b"raise NotImplementedError", b"return value"))
    assert "completion_site" not in ask(project)["data"]


def capture(tmp_path):
    from myagent_mcp.call_capture import _IMPORT, _REPLAY, _VALUES, capture_header

    script = (
        capture_header("pkg/api.py", "parse_value")
        + "capture_state = False\n"
        + _IMPORT
        + _VALUES
        + "inputs = "
        + repr([repr((("hello",), {}))])
        + "\n"
        + _REPLAY
    )
    record = tmp_path / "private.json"
    args = {
        "probe_source": script,
        "command": ["private-command"],
        "expected_current": {"0": ["error", "ValueError", "known outcome"]},
    }
    record.write_text(
        json.dumps({"version": 1, "checks": [{"id": "calls", "tool": "verify_behavior", "arguments": args}]})
    )
    return record


@pytest.mark.parametrize("changed", ["target", "record"])
def test_bound_examples_without_related_scan(project, tmp_path, changed):
    record = capture(tmp_path)
    args = {"max_related": 0, "requirement": "补全这个函数", "response_detail": "focus"}
    assert "reference_examples" not in ask(project, **args)["data"]["generation_contract"]
    with pytest.raises(ValueError):
        bind_readonly_examples(project, record, "pkg/api.py", "another")
    project.shared_capture = bind_readonly_examples(project, record, "pkg/api.py", "parse_value")
    data = ask(project, **args)["data"]
    examples = data["generation_contract"]["reference_examples"]
    assert len(data["sources"]) == 1 and examples["calls"][0]["expected"][-1] == "known outcome"
    assert not any(
        secret in json.dumps(data) for secret in ["probe_source", "private-command", "private.json"]
    )
    if changed == "record":
        record.write_bytes(b"x" * 65000)
    else:
        path = project.workspace.root / "pkg/api.py"
        path.write_bytes(path.read_bytes() + b"# changed\n")
    result = ask(project, **args)
    assert result["error"]["code"] == "SOURCE_CHANGED" and "known outcome" not in json.dumps(result)


@pytest.mark.parametrize("extra", [[], ["--share-reference-examples", "--allow-verification"]])
def test_read_capture_requires_explicit_sharing_without_execution(monkeypatch, extra):
    from myagent_mcp.__main__ import main

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "myagent-mcp",
            "serve",
            "--reference-plan",
            "unused",
            "--path",
            "pkg/api.py",
            "--symbol",
            "parse_value",
            *extra,
        ],
    )
    with pytest.raises(SystemExit) as caught:
        main()
    assert caught.value.code == 2

import asyncio
import time

from myagent_mcp.server import create_server


def test_boundary_examples_displace_generic_assertions(tmp_path):
    from myagent_mcp import services
    from myagent_mcp.engine import Engine

    (tmp_path / "formats.py").write_text('def parse_value(text): return text.split("||")\n')
    (tmp_path / "test_formats.py").write_text(
        "from formats import parse_value\nimport pytest\n"
        'def test_plain(): assert parse_value("abc") == ["abc"]\n'
        'def test_simple(): assert parse_value("a||{b}")\n'
        'def test_nested(): assert parse_value("{a||b}")\n'
        '@pytest.mark.parametrize("s",["{||}"])\n'
        "def test_invalid(s):\n    with pytest.raises(ValueError):\n        parse_value(s)\n"
    )
    engine = Engine(tmp_path)
    try:
        d = services.investigate_change_packet(engine, requirement="检查 parse_value 对 {} 中 || 的处理")[
            "data"
        ]
        assert {r["test_selector"].split("::")[-1] for r in d["baseline_candidates"]} == {
            "test_nested",
            "test_invalid",
        }
        invalid = next(r for r in d["baseline_candidates"] if r["kind"] == "exception_check_candidate")
        assert "pytest.mark.parametrize" in d["sources"][invalid["source_id"]]["text"]
    finally:
        engine.close()


def test_single_word_field_write_keeps_remote_guard_and_call(tmp_path):
    from myagent_mcp.engine import Engine
    from myagent_mcp.repository_question import source_question

    (tmp_path / "jobs.py").write_bytes(
        b'def other():\n    """status is mentioned here"""\n    pass\n'
        b"def save_job(item):\n    if item.enabled:\n        pass\n    else:\n"
        + b"        # padding\n" * 40
        + b"        item.status = normalize(item)\n"
    )
    engine = Engine(tmp_path)
    try:
        result = source_question(engine, "save_job 里的 status 在什么条件下写入？", path="jobs.py")["data"]
        (site,) = result["sites"]
        assert site["symbol"] == "save_job" and site["operation"] == "write" and site["branch"] == "else"
        assert "if item.enabled" in result["sources"][site["condition_source_id"]]["text"]
        assert site["statement_calls"] == [{"name": "normalize", "line": 48}]
        assert "item.status = normalize(item)" in result["sources"][site["source_id"]]["text"]
    finally:
        engine.close()


def test_field_writes_beat_keyword_noise_and_keep_both_branches(tmp_path):
    from myagent_mcp.engine import Engine
    from myagent_mcp.repository_question import source_question

    (tmp_path / "jobs.py").write_bytes(
        b"def notify(x):\n"
        + b"    send(context=x)\n" * 7
        + b"def save(self, other):\n    other.context = 0\n    if self.active:\n"
        b"        if other.active:\n            self.context = other.context\n"
        b"        else:\n            self.context = None\n"
    )
    engine = Engine(tmp_path)
    try:
        for key in ("context", "self.context"):
            data = source_question(engine, f"{key} 在什么条件下写入？", path="jobs.py")["data"]
            assert data["status"] == "local_answer" and not data["exhaustive"]
            writes = [r for r in data["sites"] if r["operation"] == "write"]
            assert [r["line"] for r in writes] == ([10, 13, 15] if key == "context" else [13, 15])
            assert "self.context = None" in data["answer"] and "send(" not in data["answer"]
            chain = writes[-1]["enclosing_conditions"]
            assert [(c["condition_line"], c["branch"]) for c in chain] == [(11, "then"), (12, "else")]
            for c in chain:
                assert (
                    c["condition_source_id"] in data["sources"] and c["condition_source_id"] in data["answer"]
                )
    finally:
        engine.close()


def test_named_literal_beats_generic_symptom_on_parse_failure(tmp_path):
    from myagent_mcp import services
    from myagent_mcp.engine import Engine

    (tmp_path / "incompatible.py").write_text(
        "def parse_filter(item):\n    if item.invalid:\n        raise ValueError()\ninvalid syntax here\n"
    )
    (tmp_path / "unrelated.py").write_text("def error(): return 0\n")
    engine = Engine(tmp_path)
    try:
        data = services.investigate_change_packet(engine, requirement="检查 parse_filter 异常")["data"]
        assert data["status"] == "partial"
        assert data["locations"][0]["literal"] == "parse_filter"
        assert "item.invalid" in data["sources"][data["locations"][0]["source_id"]]["text"]
    finally:
        engine.close()


def test_index_supplements_current_sources_but_never_blocks_them(tmp_path):
    from myagent_mcp import services
    from myagent_mcp.engine import Engine
    from myagent_mcp.repository_question import source_question

    (tmp_path / "service.py").write_bytes(b'def save_item(data):\n    return data.get("raw_text")\n')
    user = tmp_path / "consumer.py"
    user.write_bytes(b"from service import save_item\ndef send(data):\n    return save_item(data)\n")
    engine = Engine(tmp_path)
    try:
        engine.index.refresh()
        engine.guard.baseline_fingerprint = engine.index.index_fingerprint()
        for result in (
            services.investigate_change_packet(engine, requirement="修复 save_item"),
            source_question(engine, "raw_text 取的是什么？", path="service.py"),
        ):
            assert not result["error"]
            data = result["data"]
            assert data.get("indexed_navigation"), data.keys()
            ref = data["indexed_navigation"]["sites"][0]
            assert "return save_item(data)" in data["sources"][ref["source_ids"][0]]["text"]
        user.write_bytes(b"def send(data): return None\n")
        current = source_question(engine, "raw_text 取的是什么？", path="service.py")["data"]
        assert current["sources"] and not current.get("indexed_navigation")
    finally:
        engine.close()


def test_ignored_build_assets_do_not_consume_coverage_or_appear_in_source(tmp_path):
    from myagent_mcp import services
    from myagent_mcp.engine import Engine

    (tmp_path / ".myagentignore").write_text("gateway/built/\n*.min.js\n")
    junk = tmp_path / "gateway/built"
    junk.mkdir(parents=True)
    (junk / "copy.py").write_bytes(b"def actual(): return False\n")
    (tmp_path / "v.min.js").write_bytes(b"x" * 1000001)
    (tmp_path / "app.py").write_bytes(b"def actual(): return True\n")
    engine = Engine(tmp_path)
    try:
        coverage = engine.index.refresh_resumable()["coverage"]
        assert coverage["complete"] and coverage["candidate_file_count"] == 1
        packet = services.investigate_change_packet(engine, requirement="检查 actual")["data"]
        assert {s["file_path"] for s in packet["sources"].values()} == {"app.py"}
    finally:
        engine.close()


def test_oversize_omissions_are_not_source_drift(tmp_path):
    from myagent_mcp import services
    from myagent_mcp.engine import Engine

    app = tmp_path / "app.py"
    app.write_bytes(b"def price(): return 4\ndef buy(): return price()\n")
    bundle = tmp_path / "vendor.min.js"
    bundle.write_bytes(b"x" * 1000001)
    engine = Engine(tmp_path)
    try:
        engine.index.refresh_resumable()
        engine.guard.baseline_fingerprint = engine.index.index_fingerprint()
        for op in (services.find_symbols, services.find_references, services.relationships, services.impact):
            result = op(engine, "app.price")
            assert result["error"] is None, result["error"]
            d = result["data"]
            assert d["coverage_complete"] is False and d["exhaustive"] is False
            assert d["excluded_oversize"]["sample"] == [bundle.name]
            assert d.get("symbols") or d.get("references") or d.get("relationships") or d.get("definitions")
        app.write_bytes(b"def price(): return 5\ndef buy(): return price()\n")
        assert services.impact(engine, "app.price")["error"]["code"] == "STALE_INDEX"
        app.write_bytes(b"def price(): return 4\ndef buy(): return price()\n")
        bundle.write_bytes(b"const price = 1")
        assert services.find_symbols(engine, "price")["error"]["code"] == "STALE_INDEX"
    finally:
        engine.close()


def test_named_module_field_does_not_pick_a_duplicate(tmp_path):
    from myagent_mcp.repository_question import _field_module
    from myagent_mcp.engine import Engine

    for folder in ('first', 'second'):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / 'job_runner.py').write_text('other = 1\n')
    engine = Engine(tmp_path)
    try:
        assert _field_module(engine.workspace, 'job_runner 中的 original_key', time.monotonic()+1) is None
    finally:
        engine.close()


def test_mixed_checkout_without_index(tmp_path):
    root = tmp_path / "repo"
    junk = root / "a_first"
    junk.mkdir(parents=True)
    for i in range(3500):
        suffix = "py" if i % 2 else "js"
        (junk / f"module{i}.{suffix}").write_bytes(b"other = 1\n" * 200)
    app = root / "z_last"
    app.mkdir()
    (app / "policy.py").write_bytes(b"def validate(role): return role >= 0\n")
    (app / "rules.py").write_bytes(
        b"from .policy import validate as valid\ndef check_scope(role):\n"
        b"    if not valid(role): raise ValueError\n    if role == 3:\n        return True\n    return False\n"
    )
    (app / "test_rules.py").write_bytes(
        b"from z_last.rules import check_scope as check\n"
        b"def test_shadow(check): assert check(8)\n"
        b"class TestScope:\n    def test_allow(self):\n        assert check(3) is True\n"
    )
    (app / "test_other.py").write_bytes(
        b"from elsewhere.rules import check_scope\ndef test_wrong(): assert check_scope(0)\n"
    )
    (app / "endpoint.py").write_bytes(
        b"from rules import check_scope\ndef post(role):\n    return check_scope(role)\n"
    )
    path = app / "job_runner.py"
    path.write_bytes(
        b"_NOISE = 123\n"
        + b"# padding\n" * 27000
        + b'def save(item):\n    if item.get("original_key"):\n        return store(item["original_key"])\n'
    )
    srv, engine = create_server(str(root), auto_index=False)

    def call(tool, **args):
        start = time.monotonic()
        _, result = asyncio.run(srv.call_tool(tool, args))
        print(tool, sorted(args), round(time.monotonic() - start, 3), "seconds")
        assert not result["error"], result["error"]
        return result["data"]

    try:
        q = "修改 check_scope 的过滤条件，保留 role 3 不限"
        for kwargs in ({}, {"source_path": "z_last/rules.py", "source_symbol": "check_scope"}):
            d = call("investigate_change_packet", requirement=q, **kwargs)
            assert d["locations"][0]["symbol"] == "check_scope", d["scan"]
            assert any(r.get("symbol") == "post" for r in d["impact"]), d["impact"]
            helper = next(r for r in d["design"] if r.get("symbol") == "validate")
            assert helper["called_at"] == 3 and helper["caller_source_id"] == d["locations"][0]["source_id"]
            assert d["sources"][helper["source_id"]]["file_path"] == "z_last/policy.py"
            (test,) = d["baseline_candidates"]
            assert test["test_selector"] == "z_last/test_rules.py::TestScope::test_allow"
            assert "assert check(3)" in d["sources"][test["source_id"]]["text"]
            assert "check_scope as check" in d["sources"][test["import_source_id"]]["text"]
            assert d["before_edit"]["review_tests"] == [test["source_id"]] and not d["tests_run"]
            assert d["scan"]["files_read"] < 30
        inferred = call("source_question", question="job_runner 里的 original_key 在什么条件下写入？")
        assert inferred["sites"][0]["symbol"] == "save"
        assert not any("_NOISE" in row["text"] for row in inferred["sources"].values())
        for key in ("original_key", "changed_key"):
            data = call(
                "source_question",
                question=f"job_runner 里的 {key} 在什么条件下写入？",
                path="z_last/job_runner.py",
            )
            text = "\n".join(s["text"] for s in data["sources"].values())
            assert "if item.get" in text and key in text and "store(" in text and "_NOISE" not in text
            assert data["sites"][0]["symbol"] == "save"
            if key == "original_key":
                path.write_bytes(path.read_bytes().replace(b"original_key", b"changed_key"))
        assert engine.index.index_coverage()["status"] == "not_run"
    finally:
        engine.close()

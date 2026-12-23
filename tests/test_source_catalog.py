import asyncio
import os
import subprocess
import sys
import time

import pytest

from myagent_mcp.server import create_server
from myagent_mcp.source_discovery_response import serialized_mcp_bytes


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.delenv("MYAGENT_MCP_DATA_ROOT", raising=False)
    monkeypatch.setenv("LOCALAPPDATA" if os.name == "nt" else "XDG_CACHE_HOME", str(tmp_path / "cache"))
    server, engine = create_server(str(root))

    def call(name, **kwargs):
        start = time.monotonic()
        _, env = asyncio.run(server.call_tool(name, kwargs))
        print(name, round(time.monotonic() - start, 3), serialized_mcp_bytes(env))
        if name == "find_symbols":
            assert serialized_mcp_bytes(env) <= 18000
        assert not env.get("error"), env["error"]
        return env["data"]

    try:
        assert engine.database.is_relative_to(tmp_path / "cache")
        yield root, call, server
        assert not (root / ".agent").exists()
        assert engine.index.index_coverage()["status"] == "not_run"
    finally:
        engine.close()


def test_catalog_and_pages(repo):
    root, call, server = repo
    folder = root / "service"
    folder.mkdir()
    for i in range(20):
        (folder / f"a{i}.py").write_text(f"UPLOAD_{i}=True\nUPLOAD_ALIAS_{i}=False\n")
    target = folder / "zz.py"
    target.write_text("#padding\n" * 32000 + "def confirm_uploads():\n    return True\n")
    args = {"query": "upload", "path_prefix": "service", "limit": 120}
    d = call("find_symbols", **args)
    assert d["scan_complete"] and d["returned"] == d["observed_matches"] == 41
    assert d["symbols"][0]["name"] == "confirm_uploads"
    d = call("find_symbols", **{**args, "limit": 12})
    assert d["has_more"] and d["omitted_observed"] == 29
    names = []
    while True:
        names.extend(item["name"] for item in d["symbols"])
        if not d["has_more"]:
            break
        d = call("find_symbols", **d["next"]["arguments"])
    assert len(set(names)) == 41 and not d["omitted_observed"] and not d["truncated_by"]
    d = call("find_symbols", **{**args, "limit": 1})
    for f in folder.glob("a*.py"):
        f.write_text("CHANGED=True\n")
    _, env = asyncio.run(server.call_tool("find_symbols", d["next"]["arguments"]))
    assert env["error"]["code"] == "SOURCE_CHANGED"


def upload_fixture(root, n=0):
    for i in range(n):
        (root / f"noise{i}.py").write_bytes(b"def unrelated(): return 1\n")
    (root / "api.py").write_text(
        '@r.post("/uploads/init")\ndef init_upload(): return backend.init_upload()\n'
    )
    (root / "queue.py").write_text(
        '@r.post("/import/uploads/complete")\ndef finalize(): return finish()\n@r.post("/import/confirm")\ndef confirm(): return commit()\n'
    )
    (root / "ui.js").write_text("export function uploadFileInParts() {}\n")
    (root / "other.js").write_text("uploadFileInParts(data)\n")
    (root / "backend.py").write_text(
        'from storage import AssetRecord\ndef init_upload(): return AssetRecord()\ndef confirm_uploads(ok):\n    with FeatureLock("custom-key"):\n        if ok:\n            return StartTask(task_type="custom-job")\n'
    )
    (root / "storage.py").write_text("class AssetRecord: pass\n")
    for i in range(4):
        (root / f"consumer{i}.py").write_text(
            'def other():\n    with FeatureLock("custom-key"):\n        return '
            + ("StartTask" if i != 3 else "lookup")
            + '(task_type="custom-job")\n'
        )
    (root / "decoy.py").write_text('# FeatureLock("custom-key")\n# StartTask(task_type="custom-job")\n')


def test_shared_values_not_just_text(repo):
    root, call, _ = repo
    upload_fixture(root, 220)
    question = "分析文件上传完整流程，覆盖前后端、锁和任务"
    for name, arg in [("source_question", "question"), ("investigate_change_packet", "requirement")]:
        d = call(name, **{arg: question})
        g = d["groups"]
        assert len(g["lock_argument"]) == 5 and len(g["creation_candidate"]) == 4
        assert len(g["type_argument"]) == 1
        assert {"ui.js", "other.js"} == {r["file_path"] for r in g["client"]}
        assert any(r["route"] == "/import/confirm" for r in g["route"])
        assert any(r["symbol"] == "AssetRecord" for r in g["class"])
        assert any(
            r.get("owner") == "confirm_uploads" and r["conditions"][0]["line"] == 5
            for r in g["creation_candidate"]
        )
    refs = call("find_references", symbol="custom-key")
    assert not refs["references"] and not refs["binding_verified"]
    assert len([r for r in refs["candidates"] if r["kind"] == "literal_argument"]) == 5
    assert len([r for r in refs["candidates"] if r["kind"] == "text"]) == 1


def test_ui_calls_different_route_and_early_consumers(repo):
    root, call, _ = repo
    (root / "View.vue").write_text(
        '<button @click="send">上传</button>\n<script>\nfunction send() {\n await docApi.createDoc({})\n}\n</script>',
        encoding="utf8",
    )
    (root / "api.ts").write_text("export const docApi = {\ncreateDoc: x => api.post('/v1/docs', x)\n}")
    (root / "routes.py").write_text(
        '@api.post("/docs")\ndef save_doc(): pass\n@api.post("/docs/upload")\ndef confirm_upload():\n    return GuardLock("gate")\n'
    )
    (root / "upload.py").write_text('def upload(): pass\ndef other(): GuardLock("gate")\n')
    q = "分析上传完整流程，包括前后端"
    groups = call("source_question", question=q)["groups"]
    assert groups["client_call"][0]["callee"] == "docApi.createDoc"
    assert groups["client_request"][0]["route"] == "/v1/docs"
    assert {r["route"]: r["client_suffix_candidates"] for r in groups["route"]} == {
        "/docs": ["/v1/docs"],
        "/docs/upload": [],
    }
    assert len(groups["lock_argument"]) == 2
    (root / "decoy.py").write_text("def not_GuardLock(): pass\n")
    assert len(call("find_references", symbol="GuardLock")["candidates"]) == 2


def test_change_and_workflow_share_one_plan(repo):
    root, call, _ = repo
    (root / "core.py").write_text("""from records import fetch_manifest
def approve_document(item):
    with ResourceLock("doc-gate"):
        if item.published:
            return
        record = fetch_manifest(item)
        item.published = True
        return QueueTask(task_type="reconcile")
""")
    (root / "records.py").write_text(
        "def fetch_manifest(item): return item.id\ndef fetch_manifest_batch(items): return [x.id for x in items]\n"
    )
    (root / "workers.py").write_text("""def run(job):
    if job.task_type == "reconcile": return job.run()
def other(item):
    with ResourceLock("doc-gate"):
        return item.published
""")
    (root / "api.py").write_text(
        "from core import approve_document\ndef endpoint(obj):return approve_document(obj)\n"
    )
    (root / "test_core.py").write_text(
        "from core import approve_document\ndef test_done(): assert approve_document(done) is None\n"
    )
    for q in (
        "优化 approve_document 的批量耗时，保留旧行为",
        "优化 approve_document 完整流程的批量耗时，保留旧行为",
    ):
        d = call("investigate_change_packet", requirement=q)
        assert d["locations"][0]["symbol"] == "approve_document"
        assert d["intent"]["clauses"][-1]["hint"] == "preserve"
        assert d["design"] and d["baseline_candidates"] and d["before_edit"]["review_tests"]
        assert not d["tests_run"] and d["before_edit"]["check_conditions"]
        g = d["groups"]
        assert len(g["lock_argument"]) == 2 and g["task_consumer"][0]["file_path"] == "workers.py"
        assert g["reuse"][0]["symbol"] == "fetch_manifest_batch"
        assert g["reuse"][0]["source_id"] in d["before_edit"]["compare_not_edit"]
        assert g["caller"][0]["owner"] == "endpoint"
        assert any(row["owner"] == "other" for row in g["field_read"])
        assert not d["investigation"]["unresolved"] and not d["before_edit"]["incomplete"]
        assert all(row["source_id"] in d["sources"] for rows in g.values() for row in rows)
    (root / "workers.py").write_text("def run(job): return None\n")
    broken = call("investigate_change_packet", requirement=q)
    assert "task_dispatch" in broken["investigation"]["unresolved"] and broken["before_edit"]["incomplete"]


def test_raw_hits_survive_parse_errors_and_paging_checks_hash(repo):
    root, call, server = repo
    src = root / "broken.py"
    src.write_text("def bad(:\n" + "invoke(important_code)\n" * 22)
    args = {"requirement": "修复 important_code"}
    d = call("investigate_change_packet", **args)
    hits = d["discovery"]
    assert hits["groups"]["important_code"]["observed"] == 22 and hits["has_more"]
    assert d["status"] == "partial" and hits["hits"][0]["line"] == 2
    page = call("investigate_change_packet", **hits["next"]["arguments"])["discovery"]
    assert not page["has_more"] and hits["returned"] + page["returned"] == 22
    src.write_text("x = 2\n")
    _, env = asyncio.run(server.call_tool("investigate_change_packet", hits["next"]["arguments"]))
    assert env["error"]["code"] == "SOURCE_CHANGED"


def test_independent_obligations_do_not_mask_each_other(repo):
    root, call, _ = repo
    (root / "jobs.py").write_text("""def start_jobs():
    with FeatureLock("gate-a"):
        other = FeatureLock("gate-b")
        send = WorkTask(task_type="send")
        save = WorkTask(task_type="save")
def handle(job):
    if job.task_type == "send": return job.send()
    if job.task_type != "save": return 0
""")
    d = call("investigate_change_packet", requirement="修复 start_jobs 的重复执行")
    assert d["investigation"]["missing_values"] == {"lock_cleanup": ["gate-b"], "task_dispatch": ["save"]}
    assert d["before_edit"]["incomplete"]


def test_two_import_hops_find_hidden_shared_key_but_not_unrelated_method(repo):
    root, call, _ = repo
    (root / "entry.py").write_text(
        "from adapter import save as persist\ndef submit_request(x): return persist(x)\n"
    )
    (root / "adapter.py").write_text("import storage as db\ndef save(x): return db.commit(x)\n")
    (root / "storage.py").write_text('def commit(x):\n    with GateLock("real-gate"):\n        return x\n')
    (root / "peer.py").write_text('def release(): return GateLock("real-gate")\n')
    (root / "test_decoy.py").write_text(
        "from entry import submit_request\ndef test_old(x): assert x.submit_request(2)\ndef test_fake(submit_request): assert submit_request(0)\n"
    )
    args = {"requirement": "修复 submit_request，核对事务和幂等", "source_symbol": "submit_request"}
    d = call("investigate_change_packet", **args)
    g = d["groups"]
    assert {r["file_path"] for r in g["lock_argument"]} == {"storage.py", "peer.py"}
    assert d["discovery"]["groups"]["real-gate"]["observed"] == 2
    assert {r["depth"] for r in g["dependency"]} == {1, 2}
    assert len(g["unresolved_call"]) == 2 and not g.get("test")
    assert {"regression_tests", "transaction", "idempotency"} <= set(d["investigation"]["unresolved"])
    assert d["before_edit"]["review_shared_resources"]
    (root / "test_entry.py").write_text(
        "from entry import submit_request as run\ndef test_valid():\n    assert run(0)==0\n    assert run(1)==1\n    assert run(-1)==-1\n"
    )
    d = call("investigate_change_packet", **args)
    assert "regression_tests" not in d["investigation"]["unresolved"]
    assert "assert run(-1)" in d["sources"][d["before_edit"]["review_tests"][0]]["text"]
    assert all(r["file_path"] == "test_entry.py" for r in d["groups"]["test"])


def test_method_targets_do_not_share_resource_keys(repo):
    root, call, _ = repo
    (root / "service.py").write_text(
        'class First:\n    def finish(self): return GateLock("a-key")\nclass Second:\n    def finish(self): return GateLock("b-key")\n'
    )
    d = call(
        "investigate_change_packet",
        requirement="修改 First.finish",
        source_path="service.py",
        source_symbol="First.finish",
    )
    assert [r["value"] for r in d["groups"]["lock_argument"]] == ["a-key"]


def test_nested_functions_keep_owner_and_outer_shadow(repo):
    root, call, _ = repo
    (root / "core.py").write_text(
        'import os as sysos\ndef render_name(path):return sysos.path.join(path,"suffix")\n'
    )
    (root / "views.py").write_text(
        "from core import render_name\n"
        "def page(x):\n    def nested():return render_name(x)\n    return nested()\n"
        "def other(render_name):\n    def nested():return render_name(42)\n    return nested()\n"
    )
    d = call("investigate_change_packet", requirement="修改 render_name 并核查上游")
    assert [r["owner"] for r in d["groups"]["caller"]] == ["page.nested"]
    assert [r["owner"] for r in d["groups"]["unresolved_call"]] == ["other.nested"]
    assert "join" not in d["discovery"]["groups"]


def test_multiple_passes_count_each_literal_line_once(repo):
    root, call, _ = repo
    (root / "worker.py").write_text("def process_event(): return 1\n")
    (root / "notes.py").write_text("# process_event\n" * 78)
    d = call("investigate_change_packet", requirement="修改 process_event ，找出 missing_token")
    hits = d["discovery"]
    assert hits["groups"]["process_event"] == {"observed": 79, "retained": 79}
    assert hits["groups"]["missing_token"]["observed"] == 0
    seen = []
    while True:
        seen.extend((r["file_path"], r["line"]) for r in hits["hits"] if "process_event" in r["terms"])
        if not hits["has_more"]:
            break
        hits = call("investigate_change_packet", **hits["next"]["arguments"])["discovery"]
    assert len(seen) == len(set(seen)) == 79


def test_plan_carries_only_direct_unshadowed_test_selectors(repo):
    root, call, _ = repo
    (root / "core.py").write_text("def compute_price(x):\n    if x is None: return None\n    return x * 2\n")
    (root / "test_core.py").write_text("""def helper():
    from core import compute_price
    return compute_price(8)
def test_wrong():
    from core import compute_price as price
    price = str
    assert price(0) == '0'
def test_early():
    assert compute_price(0) == 1
    from core import compute_price
""")
    q = "优化 compute_price，保留现有边界行为"
    d = call("investigate_change_packet", requirement=q)
    assert "regression_tests" in d["investigation"]["unresolved"]
    assert not d["baseline_candidates"]
    assert d["verification_plan"]["status"] == "needs_git_root"
    assert "next_action" not in d["verification_plan"]
    (root / "test_price.py").write_text("""class TestPrice:
    def test_ok(self):
        from core import compute_price as price
        assert price(2) == 4
""")
    (root / ".git").mkdir()  # Static plan only; no Git or pytest invocation during discovery.
    d = call("investigate_change_packet", requirement=q)
    plan = d["verification_plan"]
    assert plan["status"] == "not_run" and not d["tests_run"]
    assert plan["next_action"]["arguments"] == {
        "target": {"path": "core.py", "symbol": "compute_price"},
        "mode": "compatibility",
        "test_selectors": ["test_price.py::TestPrice::test_ok"],
    }
    edit = plan["local_edit"]["edits"][0]
    assert edit["insert_before_line"] == 3 and "after" not in edit
    assert edit["source_sha256"] == d["sources"][plan["target_source_id"]]["file_hash"]
    assert "verification_plan" not in call(
        "investigate_change_packet", requirement="新增折扣功能，参考 compute_price"
    )
    (root / "core.py").write_text(
        "def compute_price(x):\n    if x is None: return None\n    else: return x * 2\n"
    )
    assert "local_edit" not in call("investigate_change_packet", requirement=q)["verification_plan"]


def test_source_insertion_handoff_is_bound_and_does_not_write(repo):
    from hashlib import sha256

    root, call, server = repo
    (root / ".git").mkdir()
    path = root / "core.py"
    old = b"def compute_price(x):\r\n    if x is None: return None\r\n    return x * 2"
    path.write_bytes(old)
    d = call("investigate_change_packet", requirement="优化 compute_price，保留旧行为")
    proposed = d["verification_plan"]["local_edit"]
    edit = proposed["edits"][0]
    edit["insert"] = "    if x == 0:\n        return 0\n"
    response = call("check_repair_edits", **proposed)
    expected = old.replace(b"    return x", b"    if x == 0:\r\n        return 0\r\n    return x")
    assert response["candidate_sha256"] == sha256(expected).hexdigest()
    assert response["checks_executed"] == 0 and path.read_bytes() == old
    for text in ["    return x * 2", "  ", "    if x == 0: return 0\n    return x * 2\n"]:
        edit["insert"] = text
        _, out = asyncio.run(server.call_tool("check_repair_edits", proposed))
        assert out["error"] and not out.get("data")
    edit["insert"] = "    if x == 0: return 0"
    path.write_bytes(old + b"\r\n")
    _, out = asyncio.run(server.call_tool("check_repair_edits", proposed))
    assert out["error"] and "different source bytes" in out["error"]["message"]


def test_failed_requirement_survives_passing_tests_and_replays_on_revision(repo, monkeypatch):
    root, call, _ = repo
    monkeypatch.delenv("MYAGENT_PROBE_ENV_JSON", raising=False)
    original = b"def price(x):\n    if x is None: return None\n    return x * 2\n"
    (root / "core.py").write_bytes(original)
    (root / "test_core.py").write_text("from core import price\ndef test_price(): assert price(1)==2\n")
    for args in [("init",), ("add", "."), ("commit", "-m", "fixture")]:
        subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.org",
                        "-c", "commit.gpgsign=false", *args], cwd=root, check=True)
    plan = call("investigate_change_packet", requirement="修改 price，保留旧行为", source_symbol="price")["verification_plan"]
    draft = plan["local_edit"]
    draft["edits"][0]["insert"] = "    if x == 3: return 8"
    probe = '''import json
from core import price
print(json.dumps({"observations":[{"id":"new_price", "value":price(3)}]}))'''
    args = dict(command=[sys.executable, "{probe}"], mode="requirements", expected_current={"new_price": 9},
                proposed_edit=draft, response_detail="full")
    failed = call("verify_behavior", probe_source=probe, **args)
    assert failed["status"] == "failed" and failed["inspect_candidate"]["arguments"]["line"] == 3
    action = plan["next_action"]
    def regression():
        return call(action["tool"], **action["arguments"], python=sys.executable, proposed_edit=draft)
    blocked = regression()
    assert blocked["reason"] == "original_candidate_checks_not_rechecked" and not blocked.get("verified_candidate")
    assert blocked["checks"][0]["transition_summary"]["preserved_passes"] == 1
    repair = failed["revise_candidate"]["arguments"]
    repair["edits"][0]["changes"] = [{"before": "return 8", "after": "return 9"}]
    fixed = call("preview_repair", **repair)
    assert fixed["status"] == "passed", fixed
    draft["edits"][0]["insert"] = "    if x == 3: return 9"
    passed = regression()
    assert passed["status"] == "passed" and passed["verified_candidate"]
    assert passed["candidate_file_sha256"] == fixed["candidate_file_sha256"]
    incomplete = call("verify_behavior", probe_source="raise RuntimeError('unavailable')", **args)
    assert incomplete["status"] == "incomplete"
    assert regression()["reason"] == "original_candidate_checks_not_rechecked"
    assert (root / "core.py").read_bytes() == original

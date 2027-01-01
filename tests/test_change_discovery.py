"""Requirement-led navigation, without a graph or importing application code."""

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from myagent.workspace import Workspace
from myagent_mcp import services
from myagent_mcp.change_discovery import discover_change
from myagent_mcp.client_routes import _requests
from myagent_mcp.code_context import SourcePacket
from myagent_mcp.engine import DEFAULT_PROTECTED, Engine
from myagent_mcp.server import create_server


def write(root, path, text):
    file = root / path
    file.parent.mkdir(exist_ok=True, parents=True)
    file.write_text(text, encoding="utf8")


def run(root, requirement, *, engine=None, **kw):
    if engine is None:
        engine = SimpleNamespace(workspace=Workspace(root, DEFAULT_PROTECTED))
    result = services.investigate_change_packet(engine, requirement=requirement, **kw)
    assert not result["error"]
    data = result["data"]
    for group in ("locations", "design", "impact", "baseline_candidates"):
        for item in data[group]:
            src = data["sources"][item["source_id"]]
            assert src["line"] <= item["line"] <= src["end_line"]
            for field in ("entry_write", "write"):
                for step in item.get(field, {}).get("steps", ()):
                    witness = data["sources"][step["source_id"]]
                    assert witness["line"] <= step["line"] <= witness["end_line"]
            for lines in item.get("behavior_sites", {}).values():
                assert all(src["line"] <= n <= src["end_line"] for n in lines)
            for facts in item.get("observations", {}).values():
                for fact in facts:
                    assert (
                        src["line"]
                        <= fact["line"]
                        <= fact.get("action_line", fact["line"])
                        <= src["end_line"]
                    )
            for binding in item.get("guard_inputs", []):
                assert src["line"] <= binding["argument_line"] <= src["end_line"]
                guard = data["sources"][item["guard_source_id"]]
                assert all(guard["line"] <= n <= guard["end_line"] for n in binding["guard_lines"])
    return data


def test_requirement_through_mcp_follows_shared_method_and_route(tmp_path):
    write(
        tmp_path,
        "billing/urls.py",
        "from . import views\nurlpatterns = [path('<int:id>/refund/',views.Return.as_view())]",
    )
    write(
        tmp_path,
        "billing/views.py",
        '''from .service import Ledger as L
class Return:
    permission_classes = [Staff]
    def post(self, account):
        """退回押金"""
        L.adjust(account)
class Charge:
    def post(self, account):
        L.adjust(account)
def unrelated(L):
    L.adjust(None)
''',
    )
    write(
        tmp_path,
        "billing/service.py",
        """raise AssertionError('never import')
class Ledger:
    def adjust(account):
        if account.locked:
            raise ValueError()
        account.balance += 1
        account.save()
""",
    )
    write(tmp_path, "other/service.py", "class Ledger:\n    def adjust(account): pass")
    write(tmp_path, "page.vue", "api.get('/12/refund/')\napi.post('/12/refund/')")
    write(tmp_path, "tests/test_api.py", "def test_return():\n    client.post('/12/refund/')")
    server, engine = create_server(str(tmp_path), auto_index=False)
    try:
        query = "修复退回押金时的权限判断，保留冻结规则"
        _, r = asyncio.run(server.call_tool("investigate_change_packet", {"requirement": query}))
        assert not r["error"] and r["provenance"]
        d = r["data"]
        assert [c["hint"] for c in d["intent"]["clauses"]] == ["change", "preserve"]
        assert d["locations"][0]["symbol"] == "Return.post"
        follow = d["next_read"]
        assert follow["arguments"]["path"] == "billing/views.py"
        _, read = asyncio.run(server.call_tool(follow["tool"], follow["arguments"]))
        assert not read["error"] and read["data"]["sources"]
        write(tmp_path, "billing/views.py", "class Return:\n    def post(self): pass")
        _, stale = asyncio.run(server.call_tool(follow["tool"], follow["arguments"]))
        assert stale["error"] and not stale["data"]
        target = next(x for x in d["design"] if x["kind"] == "delegated_method")
        assert d["sources"][target["source_id"]]["file_path"] == "billing/service.py"
        assert target["behavior_sites"]["attribute_writes"] == [6]
        assert [x["symbol"] for x in d["impact"] if x["kind"] == "other_caller"] == ["Charge.post"]
        assert [x["line"] for x in d["impact"] if x["kind"] == "client_request"] == [2]
        assert d["baseline_candidates"] and d["tests_run"] is False
    finally:
        engine.close()


def test_existing_endpoint_is_reference_not_new_feature_and_conflicting_write_is_visible(tmp_path):
    write(tmp_path, "models.py", "class Loan(Model):\n    state = Field()")
    write(
        tmp_path,
        "reader.py",
        '''from models import Loan
router = APIRouter(prefix='/v1/reader',tags=['读者端'])
@router.post('/loans')
async def borrow():
    """创建借阅"""
    await Loan.create(state='new')
''',
    )
    write(
        tmp_path,
        "staff.py",
        '''from models import Loan
router = APIRouter(prefix='/v1/staff')
@router.get('/loans')
def listing():
    """借阅列表"""
    return Loan.all()
@router.post('/confirm')
def confirm():
    """管理员确认借阅"""
    record = Loan.get()
    record.state = 'confirmed'
    record.save()
''',
    )
    write(tmp_path, "web/api.ts", "borrowItem: () => api.post('/reader/loans')")
    write(tmp_path, "web/index.vue", "await api.borrowItem()")
    q = "新增读者取消借阅，参考创建借阅，不影响管理员确认"
    d = run(tmp_path, q)
    assert d["status"] == "candidates"
    assert d["locations"][0]["kind"] == "extension_reference"
    assert d["locations"][0]["review_role"] == "example_not_edit_target"
    assert d["locations"][0]["symbol"] == "borrow"
    assert d["before_edit"]["extension_candidate"]["pattern"] == "same_router"
    assert [c["hint"] for c in d["intent"]["clauses"]] == ["change", "reference", "preserve"]
    assert "Loan.state" in {x.get("symbol") for x in d["design"]}
    assert [x["kind"] for x in d["impact"][:2]] == ["client_request", "client_usage"]
    assert d["impact"][2]["symbol"] == "confirm"
    assert d["impact"][2]["review_role"] == "regression_check"
    assert d["impact"][2]["behavior_sites"]["attribute_writes"]
    assert not d["baseline_candidates"] and not d["exhaustive"]


def test_django_extension_uses_route_label_and_checks_base_and_existing_paths(tmp_path):
    write(
        tmp_path,
        "orders/urls.py",
        """from . import views
urlpatterns = [
    path('stats/',views.Stats.as_view()),
    # 关闭订单
    path('close/',views.Close.as_view()),
]""",
    )
    write(
        tmp_path,
        "orders/views.py",
        '''class Gate:
    @require_team
    def dispatch(self, request):
        if not request.active:
            return unavailable()
        return super().dispatch(request)
class Stats(Gate):
    def get(self):
        """订单接口统计"""
class Close(Gate):
    def post(self):
        return '订单已关闭'
''',
    )
    d = run(tmp_path, "新增订单撤回接口，参考关闭订单，不复制权限判断")
    assert d["locations"][0]["symbol"] == "Close.post"
    assert d["intent"]["clauses"][-1]["hint"] == "preserve"
    plan = d["before_edit"]
    candidate = plan["extension_candidate"]
    assert candidate["pattern"] == "sibling_view_and_route"
    reg = d["sources"][candidate["registration_source_id"]]
    assert reg["file_path"] == "orders/urls.py" and "# 关闭订单" in reg["text"]
    assert "@require_team" in d["sources"][plan["check_base_dispatch"]]["text"]
    dup = run(tmp_path, "新增订单 /close/ 接口，参考关闭订单")
    assert "extension_candidate" not in dup["before_edit"]
    assert (
        "views.Close.as_view" in dup["sources"][dup["before_edit"]["check_existing_registration"][0]]["text"]
    )


def test_read_example_not_shadowed_by_post_and_static_prefixed_path_is_checked(tmp_path):
    write(
        tmp_path,
        "api.py",
        '''router = APIRouter(prefix='/v2')
def response(data): return data
def serialize(entry): return {'key':entry.key}
@router.post('/tickets')
def create_ticket():
    """新建票据详情"""
@router.get('/tickets')
def list_tickets():
    """票据记录列表"""
    return response(serialize(entry))
''',
    )
    d = run(tmp_path, "新增票据详情，参考票据列表", max_related=1)
    assert d["locations"][0]["symbol"] == "list_tickets"
    assert [r["symbol"] for r in d["design"] if r.get("nested_return_candidate")] == ["serialize"]
    dup = run(tmp_path, "新增票据 /v2/tickets 接口，参考票据列表")
    assert "extension_candidate" not in dup["before_edit"]
    assert {r["method"] for r in dup["locations"] if r["kind"] == "route_literal_match"} == {"post", "get"}
    assert len(dup["before_edit"]["check_existing_registration"]) == 2
    write(
        tmp_path,
        "api.py",
        '''router = APIRouter(prefix='/v2')
def require(team): return verify(team)
def response(data): return data
def serialize(entry): return {'key':entry.key}
def compute(): return 5
@router.post('/tickets')
def create_ticket(user=Depends(require('staff'))):
    """创建票据"""
    entry = compute()
    return response(serialize(entry))
''',
    )
    extended = run(tmp_path, "新增票据撤回，参考创建票据")
    assert [r["symbol"] for r in extended["design"] if r["kind"] == "existing_helper"] == [
        "require",
        "serialize",
    ]


def test_request_binding_cross_app_alias_control_and_review_scope(tmp_path):
    write(
        tmp_path,
        "service.py",
        '''router=APIRouter(prefix='/v1/shop')
@router.post('/loans/{id}/confirm')
def confirm():
    """确认借阅"""
''',
    )
    write(
        tmp_path,
        "shop/vite.config.ts",
        "import {resolve} from 'path'\nexport default {resolve:{alias:{'@':resolve(__dirname, 'src')}}}",
    )
    write(
        tmp_path,
        "shop/src/api.ts",
        """export const desk = {
  confirm: (id: number) => http.post('/shop/loans/' + id + '/confirm', {
    version: 2
  }),
}
""",
    )
    write(
        tmp_path,
        "shop/src/Dashboard.vue",
        """<script setup lang="ts">
import {desk} from './api'
desk.confirm(9)
</script>""",
    )
    write(
        tmp_path,
        "shop/src/Loans.vue",
        """<template>
<h3>我的借阅</h3>
<el-table :data="loans">
<el-table-column prop="state"/>
</el-table>
<button :disabled="busy" @click="approve(row.id)">确认</button>
</template>
<script setup lang="ts">
import {desk as api} from '@/api'
async function approve(id: number){
  if(busy){
    return
  }
  await api.confirm(id)
  await refresh()
}
</script>""",
    )
    write(
        tmp_path,
        "other/src/api.ts",
        "export const desk = {confirm: () => http.post('/other/loans/3/confirm')}",
    )
    write(tmp_path, "other/src/Other.vue", "<script>import {desk} from './api'; desk.confirm(1)</script>")
    write(
        tmp_path,
        "shop/src/Shadow.vue",
        "<script>import {desk} from './api'; function act(desk){desk.confirm(5)}</script>",
    )
    server, engine = create_server(str(tmp_path), auto_index=False)
    try:
        if not engine.index.tree_sitter or not engine.index.tree_sitter.can_parse("typescript"):
            pytest.skip("requires installed TypeScript parser")

        def invoke(q, limit):
            _, res = asyncio.run(
                server.call_tool("investigate_change_packet", {"requirement": q, "max_related": limit})
            )
            assert not res["error"]
            return res["data"]

        q = "新增借阅撤回，参考确认借阅，在我的借阅页面增加按钮"
        d = invoke(q, 5)
        sources = d["sources"]
        rows = [r for r in d["impact"] if r["kind"].startswith("client_")]
        assert [r["kind"] for r in rows] == [
            "client_request",
            "client_usage",
            "client_control",
            "client_usage",
        ]
        request, usage, control, other = rows
        assert usage["request_source_id"] == request["source_id"] and usage["receiver"] == "api"
        assert "desk as api" in sources[usage["import_source_id"]]["text"]
        assert "export const desk" in sources[usage["export_source_id"]]["text"]
        assert "我的借阅" in sources[usage["heading_source_id"]]["text"]
        assert "refresh()" in sources[usage["source_id"]]["text"]
        assert (
            control["caller_source_id"] == usage["source_id"]
            and ":disabled" in sources[control["source_id"]]["text"]
        )
        assert sources[other["source_id"]]["file_path"] == "shop/src/Dashboard.vue"
        assert 'prop="state"' in sources[usage["list_source_id"]]["text"]
        assert d["before_edit"]["inspect_client"] == [
            request["source_id"],
            usage["source_id"],
            usage["list_source_id"],
        ]
        assert other["source_id"] in d["before_edit"]["regression_review"]
        assert d["scan"]["client_alias_configs"][0]["file_path"] == "shop/vite.config.ts"
        narrow = invoke(q, 2)
        assert [r.get("handler") for r in narrow["impact"] if r["kind"] == "client_usage"] == ["approve"]
        protected = invoke("修复确认借阅，不改前端页面和按钮", 2)
        assert "inspect_client" not in protected["before_edit"]
        assert all(r["review_role"] == "regression_check" for r in protected["impact"])
    finally:
        engine.close()


@pytest.mark.parametrize("path, language", [("api.js", "javascript"), ("api.ts", "typescript")])
def test_request_owner_is_the_direct_exported_function_body(tmp_path, path, language):
    write(
        tmp_path,
        path,
        """export const files = {
  inline: () => http.post('/confirm'), sibling: () => http.post('/confirm'),
  split: opts =>
    http.post('/confirm', opts),
  save: function (opts) {
    const data = {id: opts.id}
    return /* 确认 */ http.post('/confirm', data)
  },
  later: () => queue(() => http.post('/confirm')),
  retry: () => {
    function nested() { return http.post('/confirm') }
    return nested()
  },
  defaults: (flag = http.post('/confirm')) => flag,
  inner: {confirm: () => http.post('/confirm')},
}
""",
    )
    engine = Engine(tmp_path)
    try:
        runtime = engine.index.tree_sitter
        if not runtime or not runtime.can_parse(language):
            pytest.skip(f"requires installed {language} parser")
        packet = SourcePacket(engine.workspace, max_chars=4000)
        packet.read(path)
        hits = _requests(packet, [path], "post", "/confirm", time.monotonic() + 5, runtime)
        assert [(line, owner and owner[0], key) for _, line, owner, key, _ in hits] == [
            (2, "files", "inline"),
            (2, "files", "sibling"),
            (4, "files", "split"),
            (7, "files", "save"),
            (9, None, None),
            (11, None, None),
            (14, None, None),
            (15, None, None),
        ]
    finally:
        engine.close()


def test_both_upload_routes_link_to_the_shared_vue_handler(tmp_path):
    write(
        tmp_path,
        "service.py",
        '''router = APIRouter()
@router.post('/upload/confirm')
def confirm_upload():
    """普通上传确认"""
@router.post('/import/confirm')
def confirm_import():
    """知识库导入确认"""
''',
    )
    write(
        tmp_path,
        "api.ts",
        """export const files = {
  confirm: (opts: Options) => {
    const data = {id: opts.id}
    if (opts.ordinary) {
      return http.post('/upload/confirm', data)
    }
    return http.post('/import/confirm', data)
  }
}
""",
    )
    write(
        tmp_path,
        "Upload.vue",
        """<template>
<h3>我的上传</h3>
<button @click="submit(opts)">确认</button>
</template>
<script setup lang="ts">
import {files as api} from './api'
async function submit(opts) {
  await api.confirm(opts)
}
</script>""",
    )
    server, engine = create_server(str(tmp_path), auto_index=False)
    try:
        if not engine.index.tree_sitter or not engine.index.tree_sitter.can_parse("typescript"):
            pytest.skip("requires installed TypeScript parser")
        for action, line in (("普通上传确认", 5), ("知识库导入确认", 7)):
            args = {"requirement": f"新增上传撤回，参考{action}，在我的上传页面增加按钮", "max_related": 6}
            _, result = asyncio.run(server.call_tool("investigate_change_packet", args))
            assert not result["error"]
            data = result["data"]
            rows = [r for r in data["impact"] if r["kind"].startswith("client_")]
            assert [r["kind"] for r in rows] == ["client_request", "client_usage", "client_control"]
            request, usage, control = rows
            assert (request["line"], request["member"]) == (line, "confirm")
            assert data["sources"][usage["source_id"]]["file_path"] == "Upload.vue"
            assert usage["request_source_id"] == request["source_id"]
            assert control["caller_source_id"] == usage["source_id"]
            assert (control["handler"], control["event"], control["line"]) == ("submit", "@click", 3)
    finally:
        engine.close()


def test_only_same_owner_writes_and_explicit_relation_paths_are_prioritized(tmp_path):
    write(
        tmp_path,
        "shop/models.py",
        """class Member(Model):
    state = Field()
class Loan(Model):
    state = Field()
class Receipt(Model):
    loan = fields.OneToOneField('shop.Loan')
    state = Field()
class Stock(Model):
    used = Field()
""",
    )
    write(
        tmp_path,
        "api.py",
        '''from shop.models import Member, Loan, Stock
async def issue():
    """创建借阅"""
    member = await Member.get_or_none()
    await Stock.filter(used__lt=limit).update(used=F('used')+1)
    await Loan.create(state='active')
def wrong():
    Loan.objects.get()
    Member.objects.filter(pk=12).update(state='closed')
def rebind(other):
    obj = Loan.get()
    if other:
        obj = Member.get()
    obj.state = 'closed'
def approve():
    obj = Loan.objects.get()
    if obj.state != 'active':
        raise Conflict()
    obj.state = 'approved'
''',
    )
    write(
        tmp_path,
        "desk.py",
        """from shop.models import Receipt as R
async def close():
    ticket = await R.filter(pk=3).select_for_update().prefetch_related('loan').first()
    copy = ticket.loan
    ticket.state = 'paid'
"""
        + "    # unrelated\n" * 20
        + """    copy.state = 'closed'
    await copy.save()
""",
    )
    q = "新增取消借阅，参考创建借阅"
    d = run(tmp_path, q)
    assert {r["symbol"] for r in d["design"] if "write" in r} == {"Loan.state", "Stock.used"}
    assert [(r["symbol"], r["shared_symbol"], r["shared_field"]) for r in d["impact"]] == [
        ("approve", "Loan", "state"),
        ("close", "Loan", "state"),
    ]
    direct, linked = d["impact"]
    assert direct["observations"]["guard_branches"][0]["exception"] == "Conflict"
    assert linked["line"] == 26 and linked["entry_write"]["operation"] == "create"
    assert [(d["sources"][s["source_id"]]["file_path"], s["line"]) for s in linked["write"]["steps"]] == [
        ("desk.py", 3),
        ("shop/models.py", 6),
        ("desk.py", 4),
        ("desk.py", 26),
    ]
    short = run(tmp_path, q, max_chars=sum(len(s["text"]) + 1 for s in d["sources"].values()) - 5)
    assert short["status"] == "partial" and not any(r.get("symbol") == "close" for r in short["impact"])
    wide = run(tmp_path, q, max_related=8)
    assert {r["symbol"] for r in wide["impact"] if "shared_field" in r} == {"approve", "close"}
    write(
        tmp_path,
        "shop/models.py",
        (tmp_path / "shop/models.py").read_text().replace("shop.Loan", "other.Loan"),
    )
    assert not any(r.get("symbol") == "close" for r in run(tmp_path, q)["impact"])


def test_reopen_preserves_negative_clause_and_does_not_guess_helper_return_types(tmp_path):
    write(
        tmp_path,
        "tickets.py",
        '''class Issue(Model):
    revision = Field()
class Audit(Model):
    revision = Field()
def visible():
    return Issue.objects.get()
def log():
    Audit.objects.create()
class Service:
    @staticmethod
    def transition():
        item = visible()
        item.revision += 1
        log()
def reopen_issue():
    """重新打开问题单"""
    Service.transition()
def unrelated():
    """绕过原有权限和版本校验"""
''',
    )
    d = run(tmp_path, "修复问题单重开时重复计数，不允许绕过原有权限和版本校验")
    assert d["intent"]["clauses"][-1]["hint"] == "preserve"
    assert d["locations"][0]["symbol"] == "reopen_issue"
    assert [r["symbol"] for r in d["design"] if r["kind"] == "indirect_field_candidate"] == ["Issue.revision"]
    assert not any("write" in r for r in d["design"])


def test_before_edit_compares_explicit_sibling_writes_only(tmp_path):
    write(
        tmp_path,
        "entities.py",
        """class Document(Model):
    def save(self):
        if self.archived:
            self.pinned = False
""",
    )
    write(
        tmp_path,
        "ops.py",
        """from entities import Document
from operators import flip
class Panel:
    model = Document
    def toggle(self, rows):
        return rows.update(archived=flip())
    def dynamic(self, rows, extra):
        rows.update(archived=True, **extra)
    def rebound(self, rows):
        rows = other()
        rows.update(archived=False, hidden=True)
    def archive(self, rows):
        rows.update(archived=True, pinned=False)
    def restore(self, rows):
        rows.update(archived=False)
    def apply(self, rows):
        self.toggle(rows)
""",
    )
    d = run(tmp_path, "修复批量切换后置顶状态不正确，保留原有通知")
    plan = d["before_edit"]
    assert d["locations"][0]["symbol"] == "Panel.toggle"
    assert plan["inspect_first"] == d["locations"][0]["source_id"]
    assert plan["regression_review"] == [d["impact"][0]["source_id"]]
    imports = [
        d["sources"][r["source_id"]]["text"]
        for r in d["design"]
        if r["kind"] == "expression_import_candidate"
    ]
    assert imports == ["2: from operators import flip"]
    assert [r["symbol"] for r in d["design"] if r["source_id"] in plan["compare_not_edit"]] == [
        "Panel.archive",
        "Panel.restore",
        "Document.save",
    ]
    diff = plan["compare_branches"]
    assert diff["flag"] == "archived" and diff["different_keywords"] == ["pinned"]
    assert [(e["value"], e["explicit"]) for e in diff["examples"]] == [(True, ["pinned"]), (False, [])]
    assert all("rows.update" in d["sources"][s["source_id"]]["text"] for s in diff["examples"])
    limited = run(tmp_path, "修复批量切换", max_related=1)
    assert "compare_branches" not in limited["before_edit"]


def test_ambiguous_or_missing_target_does_not_launch_follow_up(tmp_path):
    write(tmp_path, "settings.py", 'def forbidden(): return "秘密配置"')
    write(tmp_path, ".agent/hidden.py", 'def forbidden(): return "秘密配置"')
    for filename in ["left.py", "right.py"]:
        write(tmp_path, filename, 'def apply(): return "付款审核"')
    d = run(tmp_path, "修改付款审核")
    assert d["status"] == "ambiguous" and len(d["locations"]) == 2 and "next_read" not in d
    assert d["before_edit"] == {"needs_location": True}
    assert not d["design"] and not d["impact"]
    for q in ["秘密配置", "保留付款审核", "修复退货，不影响付款审核"]:
        d = run(tmp_path, q)
        assert d["status"] == "no_match" and not d["sources"] and "next_read" not in d


def test_new_resource_compares_siblings_and_shared_type_not_unrelated_write(tmp_path):
    write(
        tmp_path,
        "api.py",
        '''class Record(Model): pass
router=APIRouter(prefix='/desk')
@router.get('/records')
def listing():
    """档案列表"""
    return Record.filter(active=True)
@router.post('/records')
def insert():
    """录入档案"""
    return Record.create()
@router.patch('/records/{id}/notes')
def notes():
    """档案备注"""
    Record.update()
''',
    )
    d = run(tmp_path, "新增档案标星")
    assert {r["symbol"] for r in d["locations"]} == {"listing", "insert"}
    assert d["before_edit"]["shared_sources"] == [d["design"][0]["source_id"]]
    assert {r["symbol"] for r in d["design"]} == {"Record"}
    assert any("data_write_candidate" in r["roles"] for r in d["before_edit"]["compare_candidates"])
    assert "next_read" not in d
    write(tmp_path, "api.py", 'def reverse(): """最新在前，返回成员列表"""')
    assert run(tmp_path, "新增档案标星，在前端我的档案列表加按钮")["status"] == "no_match"


def test_calculation_and_its_real_caller_not_just_endpoint(tmp_path):
    write(
        tmp_path,
        "rules.py",
        '''def compute_fee(rate, days):
    """结算费用"""
    return rate * days
''',
    )
    write(
        tmp_path,
        "api.py",
        '''from rules import compute_fee as fee
@router.put('/fee')
def revise():
    """调整结算费用"""
    return fee(2,3)
''',
    )
    d = run(tmp_path, "新增结算费用减免")
    assert d["locations"][0]["symbol"] == "compute_fee"
    assert d["locations"][0]["signal_lines"] == {"arithmetic": 3}
    assert d["before_edit"]["check_implementation"] == d["locations"][0]["source_id"]
    assert [r["symbol"] for r in d["impact"]] == ["revise"]


def test_tied_endpoints_follow_local_calls_reject_shadow_and_substring(tmp_path):
    write(tmp_path, "source.py", "def events():\n    yield 1\ndef restore(): return True")
    write(
        tmp_path,
        "entry.py",
        '''def assess(): pass
@router.get('/new')
def receive():
    """SSE"""
    from source import events as feed
    return feed()
@router.post('/old')
def resume():
    """SSE"""
    from source import restore
    return restore()
''',
    )
    d = run(tmp_path, "排查 SSE")
    assert d["status"] == "ambiguous" and "next_read" not in d
    assert {r["symbol"] for r in d["design"]} == {"events", "restore"}
    assert all(c["related_sources"] for c in d["before_edit"]["compare_candidates"])
    for c in d["before_edit"]["compare_candidates"]:
        args = c["next_read"]["arguments"]
        assert args["symbol"] in {"receive", "resume"}
        assert args["expected_source_sha256"] == d["sources"][c["source_id"]]["file_hash"]
    for r in d["design"]:
        assert r["symbol"] in d["sources"][r["source_id"]]["text"]
        assert r["caller_source_id"] in d["sources"]
    write(
        tmp_path,
        "entry.py",
        '''def assess(): pass
def receive():
    """SSE"""
    from source import events as feed
    feed = other
    return feed()
''',
    )
    d = run(tmp_path, "排查 SSE")
    assert not d["design"] and not run(tmp_path, "排查 SSE", max_related=0)["design"]


def test_shared_calculation_sync_and_async_only_when_structure_agrees(tmp_path):
    content = """class Shared: pass
class Unrelated: pass
class Ledger(Shared):
    @cached_property
    def daily_rate(self):
        return round(self.total / self.days)
    def show_daily_rate(self): return self.daily_rate
class AsyncLedger(Shared):
    async def adaily_rate(self):
        if self.saved is None:
            self.saved = round(await self.total() / self.days)
        return self.saved
"""
    write(tmp_path, "ledger.py", content)
    q = "修复 daily_rate 取整问题，同步异步都要正确，保留缓存"
    d = run(tmp_path, q)
    assert d["locations"][0]["symbol"] == "Ledger.daily_rate"
    assert "calculation_candidate" in d["locations"][0]["candidate_roles"]
    first, second = d["before_edit"]["compare_sync_async"]
    assert "@cached_property" in d["sources"][first]["text"]
    assert "self.saved" in d["sources"][second]["text"]
    assert "class Shared" in d["sources"][d["before_edit"]["check_common_base"]]["text"]
    assert "compare_sync_async" not in run(tmp_path, q, max_related=0)["before_edit"]
    for variant in (
        content.replace("AsyncLedger(Shared)", "AsyncLedger(Unrelated)"),
        content.replace("adaily_rate(self)", "adaily_rate(self, other)"),
        content + "    adaily_rate=another\n",
    ):
        write(tmp_path, "ledger.py", variant)
        assert "compare_sync_async" not in run(tmp_path, q)["before_edit"]


def test_rounding_in_parallel_methods_not_similar_entrypoint(tmp_path):
    write(
        tmp_path,
        "usage.py",
        '''class Usage: pass
class Bills(Usage):
    def buckets(self):
        """流量计费"""
        return ceil(self.size / self.step)
    def show(self):
        """流量计费"""
        return self.buckets()
class AsyncBills(Usage):
    async def abuckets(self):
        """流量计费"""
        return ceil(await self.size() / self.step)
''',
    )
    d = run(tmp_path, "流量计费少算一个单位")
    assert {r["symbol"] for r in d["locations"]} == {"Bills.buckets", "AsyncBills.abuckets"}
    assert len(d["before_edit"]["compare_sync_async"]) == 2
    assert "class Usage" in d["sources"][d["before_edit"]["check_common_base"]]["text"]
    assert run(tmp_path, "库存少算一个单位")["status"] == "no_match"


def test_parallel_entry_follows_validation_to_property_and_async_call(tmp_path):
    write(
        tmp_path,
        "stock.py",
        '''class Base: pass
class Store(Base):
    def submit(self):
        """库存提交"""
        return self.validate()
    def validate(self): return self.free > 0
    @property
    def free(self): return self.total - self.reserved
class AsyncStore(Base):
    async def asubmit(self): return await self.avalidate()
    async def avalidate(self): return await self.afree() > 0
    async def afree(self): return self.total - self.reserved
''',
    )
    q = "库存提交失败，同步和异步行为不一致"
    d = run(tmp_path, q)
    assert len(d["before_edit"]["review_calculations"]) == 2
    deps = [r for r in d["design"] if r["kind"] == "parallel_dependency"]
    assert [r["symbol"] for r in deps] == [
        "Store.validate",
        "Store.free",
        "AsyncStore.avalidate",
        "AsyncStore.afree",
    ]
    for r in deps:
        caller = d["sources"][r["caller_source_id"]]
        assert caller["line"] <= r["used_at"] <= caller["end_line"]
    assert "review_calculations" not in run(tmp_path, q, max_chars=500)["before_edit"]


def test_named_method_tracks_inherited_overrides_and_other_return_contract(tmp_path):
    write(
        tmp_path,
        "pkg/base.py",
        """class Items:
    def publish_many(self, keys): pass
    async def apublish_many(self, keys): pass
""",
    )
    write(
        tmp_path,
        "pkg/sql.py",
        """from .base import Items as Parent
class SQLBase(Parent): pass
class Store(SQLBase):
    def cleanup(self): self._post([])
    def other(self): self._post([])
    def publish_many(self, keys): self._post(keys)
    def _post(self, keys): return bool(keys)
    def publish(self, key): return self._post([key])
""",
    )
    write(
        tmp_path,
        "other.py",
        """class Items: pass
class Noise(Items):
    def publish_many(self, keys): pass
""",
    )
    q = "修改 Items.publish_many 的返回值"
    d = run(tmp_path, q)
    (override,) = [r for r in d["design"] if r["kind"] == "method_override_candidate"]
    assert override["symbol"] == "Store.publish_many"
    assert [d["sources"][s]["line"] for s in override["inheritance_source_ids"]] == [1, 1, 2, 3]
    assert override["base_source_id"] == d["before_edit"]["inspect_first"]
    assert d["impact"][0]["symbol"] == "Store.publish"
    assert d["impact"][0]["helper_source_id"] == d["before_edit"]["check_implementation_helpers"][0]
    assert d["before_edit"]["check_return_contract"] == [d["impact"][0]["source_id"]]
    assert "review_overrides" not in run(tmp_path, q, max_related=0)["before_edit"]
    write(
        tmp_path,
        "pkg/sql.py",
        "from .base import Items as Parent\nParent=Other\nclass Store(Parent):\n    def publish_many(self, keys): pass",
    )
    assert "review_overrides" not in run(tmp_path, q)["before_edit"]


def test_jointly_requested_methods_and_client_construction_are_cited(tmp_path):
    write(
        tmp_path,
        "core.py",
        '''class Base:
    def push_all(self, keys): pass
    async def apush_all(self, keys):
        """See push_all()"""
        pass
''',
    )
    source = """from core import Base
class Driver:
    def push_all(self, keys): return 2
class Backend(Base):
    def __init__(self):
        self.factory=Driver
    @cached_property
    def client(self):
        return self.factory()
    def push_all(self, keys):
        self.client.push_all(keys)
"""
    write(tmp_path, "driver.py", source)
    q = "修改 push_all 和 apush_all 返回值"
    d = run(tmp_path, q)
    assert d["status"] == "candidates" and "needs_location" not in d["before_edit"]
    assert "next_read" not in d and len(d["before_edit"]["inspect_together"]) == 2
    assert {r["symbol"] for r in d["locations"]} == {"Base.push_all", "Base.apush_all"}
    (row,) = [r for r in d["design"] if r["kind"] == "delegate_factory_candidate"]
    assert row["identity_unverified"] and row["symbol"] == "Driver.push_all"
    assert [d["sources"][sid]["line"] for sid in row["factory_source_ids"]] == [7, 6]
    alternatives = run(tmp_path, "修改 push_all 或 apush_all 返回值")
    assert alternatives["status"] == "ambiguous" and "next_read" not in alternatives
    assert len(alternatives["before_edit"]["compare_candidates"]) == 2
    assert "inspect_together" not in alternatives["before_edit"]
    for q2 in [
        "修改 push_all，保留 apush_all 行为",
        "修改 push_all 和 Other.apush_all 返回值",
    ]:
        assert "inspect_together" not in run(tmp_path, q2)["before_edit"]
    write(
        tmp_path,
        "driver.py",
        source.replace("self.factory=Driver", "self.factory=Driver\n        self.factory=Other"),
    )
    assert "check_delegate_return" not in run(tmp_path, q)["before_edit"]


def test_boundaries_and_source_drift(tmp_path, monkeypatch):
    write(tmp_path, "app.py", 'def apply():\n    """付款审核"""\n' + ("    ok = True\n" * 100))
    q = "修复付款审核"
    d = run(tmp_path, q, max_chars=500, max_related=0)
    assert d["status"] == "partial" and not d["impact"] and not d["design"]
    assert sum(len(s["text"]) for s in d["sources"].values()) <= 500
    engine = SimpleNamespace(workspace=Workspace(tmp_path, DEFAULT_PROTECTED))
    expired = discover_change(engine.workspace, q, 1000, 2, time.monotonic() - 1)
    assert expired["status"] == "partial" and not expired["sources"]
    assert run(tmp_path, q, changed_paths="app.py")["locations"][0]["symbol"] == "apply"
    monkeypatch.setattr(Workspace, "hash_file", lambda *a, **kw: "changed")
    result = services.investigate_change_packet(engine, requirement=q)
    assert result["error"]["code"] == "SOURCE_CHANGED" and not result["data"]


def test_ambiguous_import_and_inline_constraints(tmp_path):
    write(
        tmp_path,
        "app.py",
        '''from shared import Billing
def act():
    """退回押金"""
    Billing.refund()
''',
    )
    for path in ["one/shared.py", "two/shared.py"]:
        write(tmp_path, path, "class Billing:\n    def refund(): pass")
    q = "修复退回押金但不影响结算"
    d = run(tmp_path, q)
    assert d["locations"][0]["symbol"] == "act"
    assert not d["design"] and not d["impact"]
    clause = d["intent"]["clauses"][-1]
    assert clause["hint"] == "preserve" and q[clause["offset"] :] == "不影响结算"


def test_dispatch_alias_preload_and_derived_defaults(tmp_path):
    project = tmp_path / "app"
    write(
        project,
        "formats.py",
        "class Text: pass\nclass Stack: pass\nclass Base: pass\nFORMATS: dict = {'plain': Text, 'binary': Binary}",
    )
    write(
        project,
        "reader.py",
        "from formats import FORMATS as registry, Stack, Base\ndef select(key) -> Base:\n    return Stack(registry.get(key))\n",
    )
    write(
        project,
        "sender.py",
        "from formats import FORMATS\nDEFAULTS = list(FORMATS.keys())\ndef send():\n    return DEFAULTS\n",
    )
    write(
        project,
        "other.py",
        "from formats import FORMATS\ndef shadow(FORMATS, key):\n    return FORMATS[key]\n",
    )
    task = "Handle x-plain like plain. Keep existing defaults."
    d = run(project, task)
    assert d["locations"][0]["symbol"] == "select"
    table = next(r for r in d["design"] if r["kind"] == "dispatch_table")
    assert table["matched_key"] == "plain" and table["lookup_source_id"] == d["locations"][0]["source_id"]
    assert {row["symbol"] for row in d["design"]} == {"FORMATS", "Text", "Stack"}
    assert [(r["symbol"], r["kind"]) for r in d["impact"]] == [
        ("DEFAULTS", "derived_default"),
        ("send", "default_consumer"),
    ]
    assert d["impact"][0]["table_source_id"] == table["source_id"]
    server, engine = create_server(str(project), auto_index=False)
    try:
        msg = asyncio.run(server.get_prompt("investigate-change", {"requirement": task}))
        text = msg.messages[0].content.text
        packet = json.loads(text.split("\nSource evidence:\n")[-1])
        assert packet["sources"].keys() == d["sources"].keys()
        assert text.count("return Stack(registry.get(key))") == 1 and "file_citation" not in text
        scoped = asyncio.run(
            server.get_prompt("investigate-change", {"requirement": task, "changed_paths": "reader.py"})
        )
        assert '"paths":["reader.py"]' in scoped.messages[0].content.text
    finally:
        engine.close()
    write(tmp_path, "task.txt", task)
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "myagent_mcp",
            "repair-prompt",
            "--workspace",
            str(project),
            "--task-file",
            str(tmp_path / "task.txt"),
        ],
        capture_output=True,
        env={**os.environ, "PYTHONPATH": str(Path(services.__file__).resolve().parents[1])},
        check=True,
    )
    cli = json.loads(result.stdout.decode("utf8").split("\nSource evidence:\n")[-1])
    assert cli["sources"] == packet["sources"] and cli["tests_run"] is False


def test_conditional_key_cleanup_and_receiver_chain(tmp_path):
    write(
        tmp_path,
        "delivery.py",
        """class Transport:
    def _redirect_headers(self, headers, method):
        if method == "GET":
            headers.pop("Payload-Length", None)
        else:
            headers.pop("Payload-Fallback", None)
        headers.pop("Transient", None)
        return headers
    def build(self):
        return self._redirect_headers({}, self.method)
class Sender(Transport):
    def send(self):
        return self.build()
class AsyncSender(Transport):
    async def send(self):
        return self.build()
class Local(Transport):
    def build(self): pass
    def send(self): return self.build()
class Other:
    def get_headers(self): return {"Payload-Format":"text"}
    def send(self): return self.build()
""",
    )
    d = run(tmp_path, "修复重定向时请求方法变成 GET 后仍带 Payload-Format 请求头的问题", max_related=4)
    assert d["locations"][0]["symbol"] == "Transport._redirect_headers"
    effects = d["locations"][0]["observations"]["effects"]
    assert [(e["argument"], e.get("enclosing_if")) for e in effects] == [
        ("Payload-Length", [{"line": 3, "branch": "then"}]),
        ("Payload-Fallback", [{"line": 3, "branch": "else"}]),
        ("Transient", None),
    ]
    assert [(x["symbol"], x["depth"]) for x in d["impact"]] == [
        ("Transport.build", 1),
        ("Sender.send", 2),
        ("AsyncSender.send", 2),
    ]
    assert all(x["identity_unverified"] for x in d["impact"])


def test_shared_method_guard_arguments_and_visible_effects(tmp_path):
    write(
        tmp_path,
        "api.py",
        '''from ledger import Ledger
def refund(account, user):
    """退回押金"""
    Ledger.apply(account, 'refund', user)
def capture(account,user):
    Ledger.apply(account, user=user, mode='capture')
def dispatch(account,user,mode):
    Ledger.apply(account, mode, user)
''',
    )
    write(
        tmp_path,
        "ledger.py",
        """class Ledger:
    @staticmethod
    @transaction.atomic
    def apply(account, mode, user):
        if mode in {'refund','capture'} and not user.staff:
            raise PermissionDenied()
        account.balance += 1
        emit(account)
        def unused():
            if user.disabled:
                raise Disabled()
            account.unrelated = 2
""",
    )
    d = run(tmp_path, "修复退回押金权限，保留账单记录")
    entry = d["locations"][0]
    impl = next(x for x in d["design"] if x["kind"] == "delegated_method")
    assert impl["caller_source_id"] == entry["source_id"]
    assert impl["review_role"] == "shared_implementation_check_callers_before_edit"
    obs = impl["observations"]
    assert len(obs["guard_branches"]) == 1 and obs["guard_branches"][0]["exception"] == "PermissionDenied"
    assert obs["boundaries"] == [{"line": 3, "decorator": "transaction.atomic"}]
    assert obs["effects"] == [
        {"line": 7, "assign": "account.balance"},
        {"line": 8, "standalone_call": "emit"},
    ]
    for caller, expected in zip([entry, *d["impact"]], ["refund", "capture", None], strict=True):
        mode = next(arg for arg in caller["guard_inputs"] if arg["parameter"] == "mode")
        assert mode.get("literal") == expected and mode["guard_lines"] == [5]
        assert caller["guard_source_id"] == impl["source_id"]
    limited = run(tmp_path, "修复退回押金权限", max_related=1)
    assert limited["scan"]["direct_callers_omitted"] == 1


def test_visible_replay_branch_and_filtered_update_not_truncated_claims(tmp_path):
    root = tmp_path / "repo"
    write(
        root,
        "orders.py",
        '''@router.post('/return')
async def receive():
    """图书归还"""
    async with acquire():
        previous=await Receipt.first()
        if previous:
            saved=await Book.get(previous.book_id)
            return saved
        await Book.filter(stock__lt=limit).update(stock=F('stock')+1)
        # '''
        + "x" * 500
        + """
        if not approved:
            raise Rejected()
""",
    )
    # A tight response budget can issue a continuation for omitted evidence.
    _, engine = create_server(str(root), data_root=str(tmp_path / "cache"))
    try:
        d = run(root, "图书归还", engine=engine, max_chars=500)
    finally:
        engine.close()
    assert d["status"] == "partial"
    obs = d["locations"][0]["observations"]
    assert obs["boundaries"] == [{"line": 4, "context": "acquire"}]
    assert obs["guard_branches"] == [{"line": 6, "action_line": 8, "action": "return", "when": "previous"}]
    assert obs["effects"] == [
        {"line": 9, "filter_call": "Book.filter", "conditions": ["stock__lt"], "update": ["stock"]}
    ]

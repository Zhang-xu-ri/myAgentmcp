"""HTTP evidence from current JS/TS and Vue source, without running frontend code."""

import asyncio
import time
from types import SimpleNamespace

import pytest

from myagent_mcp.client_routes import _requests, _url
from myagent_mcp.code_context import SourcePacket
from myagent_mcp.server import create_server


@pytest.fixture
def web(tmp_path):
    server, engine = create_server(str(tmp_path), auto_index=False)
    try:
        runtime = engine.index.tree_sitter
        if not runtime or not all(runtime.can_parse(lang) for lang in ("javascript", "typescript")):
            pytest.skip("requires installed JavaScript and TypeScript parsers")
        yield server, engine
    finally:
        engine.close()


def _hits(engine, path, method="post", route="/upload/confirm"):
    packet = SourcePacket(engine.workspace, max_chars=4000)
    packet.read(path)
    return list(_requests(packet, [path], method, route, time.monotonic() + 5, engine.index.tree_sitter))


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("`/device/${id}/detail?lang=en`", "/device/{id}/detail"),
        ("'/device/' + opts.id + '/detail/'", "/device/{opts.id}/detail"),
        ("`/device/${lookup()}/detail`", ""),
    ],
)
def test_path_template_keeps_only_simple_bindings(expression, expected):
    assert _url(expression) == expected


@pytest.mark.parametrize(
    "file, call, url_line, method_line",
    [
        ("api.js", "http.post(\n    '/upload/' + id + '/confirm',\n    data\n  )", 4, 3),
        ("api.ts", """request({
    data: {
      method: 'DELETE',
      url: '/ignore',
    },
    url: `/upload/${id}/confirm`,
    method: 'POST',
  })""", 8, 9),
        ("api.ts", """axios({
    'method': 'post',
    url: `/upload/${id}/confirm`
  })""", 5, 4),
        ("api.ts", """http.request<Result>({
    url: `/upload/${id}/confirm`,
    method: 'post'
  })""", 4, 5),
    ],
)
def test_http_evidence_reaches_vue_control(tmp_path, web, file, call, url_line, method_line):
    (tmp_path / "service.py").write_text(
        '''router = APIRouter(prefix='/api/v1')
@router.post('/upload/{file_id}/confirm')
def confirm_upload():
    """普通上传确认"""
''', encoding="utf8",
    )
    (tmp_path / file).write_text(
        "export const files = {\n  confirm: (id, data) => {\n    return " + call + "\n  }\n}\n",
        encoding="utf8",
    )
    (tmp_path / "Upload.vue").write_text(
        """<template>
<h3>我的上传</h3>
<button @click="submit">确认</button>
</template>
<script setup lang="ts">
import {files as api} from './api'
async function submit() {
  await api.confirm(id, data)
}
</script>""", encoding="utf8",
    )
    server, _ = web
    args = {"requirement": "新增上传撤回，参考普通上传确认，在我的上传页面增加按钮", "max_related": 6}
    _, result = asyncio.run(server.call_tool("investigate_change_packet", args))
    assert not result["error"]
    data = result["data"]
    rows = [r for r in data["impact"] if r["kind"].startswith("client_")]
    assert [r["kind"] for r in rows] == ["client_request", "client_usage", "client_control"]
    request, usage, control = rows
    assert (request["line"], request["member"], request["method"]) == (3, "confirm", "post")
    assert request["path_template"] == "/upload/{id}/confirm"
    assert (request["url_line"], request["method_line"]) == (url_line, method_line)
    source = data["sources"][request["source_id"]]
    assert source["file_path"] == file and source["end_line"] >= max(url_line, method_line)
    assert usage["request_source_id"] == request["source_id"]
    assert control["caller_source_id"] == usage["source_id"] and control["handler"] == "submit"


def test_config_fields_must_be_explicit_and_unambiguous(tmp_path, web):
    _, engine = web
    (tmp_path / "api.ts").write_text(
        """import send from '@/utils/request'
send({url: '/upload/confirm', method: 'POST'})
request({method: 'GET', url: '/upload/confirm'})
request({method: verb, url: '/upload/confirm'})
request({method: 'post', url: makeUrl()})
request({data: {method:'post', url:'/upload/confirm'}})
request({method:'post', url:'/upload/confirm', ...options})
request({method:'post', url:'/upload/confirm', method:'delete'})
// http.post('/upload/confirm')
const text = "request({method:'post', url:'/upload/confirm'})"
log({method:'post', url:'/upload/confirm'})
""", encoding="utf8",
    )
    assert [line for _, line, *_ in _hits(engine, "api.ts")] == [2]


def test_client_and_application_scope(tmp_path, web):
    _, engine = web
    (tmp_path / "api.js").write_text(
        """import net from 'axios'
const cache = new Map()
cache.get('/device/12/detail')
http.get('/admin/device/12/detail')
http.get('/api/v2/device/12/detail')
net.get('/device/12/detail')
""", encoding="utf8",
    )
    hits = _hits(engine, "api.js", "get", "/api/v1/device/{id}/detail")
    assert [line for _, line, *_ in hits] == [6]


def test_client_binding_respects_factory_and_local_shadowing(tmp_path, web):
    _, engine = web
    (tmp_path / "api.ts").write_text(
        """import net from 'axios'
import http from './transport'
import {cache as api} from './utils'
const service = axios.create({baseURL: '/api'})
const sender = axios.create()
const client = new Map()
client.get('/device/12')
api.get('/device/12')
other.net.get('/device/12')
function read(net) { return net.get('/device/12') }
net.get('/device/12')
http.get('/device/12')
service.get('/device/12')
sender.get('/device/12')
""", encoding="utf8",
    )
    hits = _hits(engine, "api.ts", "get", "/device/{id}")
    assert [line for _, line, *_ in hits] == [11, 12, 13, 14]


def test_config_base_url_preserves_the_business_prefix(tmp_path, web):
    _, engine = web
    (tmp_path / "api.js").write_text(
        """request({method:'post', url:'/upload/confirm', baseURL:'/admin'})
request({method:'post', url:'/upload/confirm', baseURL:'/shop'})
""", encoding="utf8",
    )
    assert not _hits(engine, "api.js")
    hits = _hits(engine, "api.js", "post", "/shop/upload/confirm")
    assert [line for _, line, *_ in hits] == [2]


def test_vue_script_keeps_original_lines(tmp_path, web):
    _, engine = web
    (tmp_path / "Page.vue").write_text(
        """<template>http.post('/upload/confirm')</template>
<script setup lang="ts">
request({
  method: 'post', url: '/upload/confirm'
})
api.post('/upload/confirm')
</script>""", encoding="utf8",
    )
    assert [line for _, line, *_ in _hits(engine, "Page.vue")] == [3, 6]


def test_no_parser_keeps_single_line_evidence_without_assuming_an_owner():
    source = """// http.post('/upload/confirm')
const text = "http.post('/upload/confirm')"
cache.post('/upload/confirm')
http.post('/admin/upload/confirm')
http.post('/upload/confirm')
"""
    packet = SimpleNamespace(texts={"api.ts": source})
    hits = _requests(packet, ["api.ts"], "post", "/upload/confirm", time.monotonic() + 5, None)
    assert list(hits) == [("api.ts", 5, None, None, "http")]
    [hit] = _requests(packet, ["api.ts"], "post", "/upload/confirm", time.monotonic() + 5, None,
                      with_evidence=True)
    assert hit[-1].condition_status == "unresolved"


def _sites(tmp_path, web, source, method="post", route="/upload/confirm", path="api.ts"):
    _, engine = web
    (tmp_path / path).write_text(source, encoding="utf8")
    packet = SourcePacket(engine.workspace, max_chars=4000)
    packet.read(path)
    hits = list(_requests(
        packet, [path], method, route, time.monotonic() + 5, engine.index.tree_sitter, with_evidence=True,
    ))
    return [hit[-1] for hit in hits]


def _parameters(*args, **kwargs):
    return [site.parameters for site in _sites(*args, **kwargs)]


def _pairs(rows):
    return [(r.get("name"), r["expression"]) for r in rows]


def test_parameter_sources_reach_mcp_without_losing_the_vue_caller(tmp_path, web):
    (tmp_path / "service.py").write_text(
        '''router = APIRouter(prefix="/api/v1")
@router.post("/upload/{id}/confirm")
def confirm_upload():
    """普通上传确认"""
''', encoding="utf8",
    )
    (tmp_path / "api.ts").write_text(
        """export const files = {
  confirm: (opts: Options) => {
    const data = {
      id: opts.bodyId,
      name: opts.name,
      status: 1
    }
    if (opts.ordinary) {
      return http.post(
        `/upload/${opts.fileId}/confirm?lang=${opts.lang}#tab`,
        data,
        {headers: {id: 'ignore'}, params: {id: opts.queryId}}
      )
    }
  }
}
""", encoding="utf8",
    )
    (tmp_path / "Upload.vue").write_text(
        """<template><button @click="submit">确认</button></template>
<script setup lang="ts">
import {files} from './api'
async function submit() {
  await files.confirm(opts)
}
</script>""", encoding="utf8",
    )
    server, _ = web
    args = {"requirement": "新增上传撤回，参考普通上传确认，在我的上传页面增加按钮", "max_related": 6}
    _, result = asyncio.run(server.call_tool("investigate_change_packet", args))
    assert not result["error"]
    data = result["data"]
    request, usage, control = [r for r in data["impact"] if r["kind"].startswith("client_")]
    assert usage["request_source_id"] == request["source_id"]
    assert control["caller_source_id"] == usage["source_id"]
    assert (request["line"], request["path_template"]) == (9, "/upload/{opts.fileId}/confirm")
    [condition] = request["conditions"]
    assert (condition["expression"], condition["expected"], condition["line"]) == ("opts.ordinary", True, 8)
    assert request["condition_status"] == "guarded"
    assert all(sid in data["sources"] for sid in request["condition_source_ids"])
    params = request["parameters"]
    assert _pairs(params["path"]) == [("id", "opts.fileId")]
    assert _pairs(params["query"]) == [("lang", "opts.lang"), ("id", "opts.queryId")]
    assert _pairs(params["body"]) == [("id", "opts.bodyId"), ("name", "opts.name"), ("status", "1")]
    assert params["body"][0]["via"] == "data"
    assert [r["line"] for r in params["body"]] == [4, 5, 6]
    assert all(any(s["file_path"] == "api.ts" and s["line"] <= n <= s["end_line"]
                   for s in data["sources"].values()) for n in (3, 4, 5, 6, 9, 10, 11, 12))


@pytest.mark.parametrize("client", ["request", "axios", "http.request"])
def test_config_parameters_shorthand_and_duplicate_query_keys(tmp_path, web, client):
    [params] = _parameters(tmp_path, web, """function save(opts) {
  const params = {page: opts.page}
  const data = {url: opts.url, method: 'put', params: opts.bodyParams}
  return CLIENT({url: '/upload/confirm?tag=a&tag=b#part', method: 'post',
                params, data, headers: {params: 0}})
}""".replace("CLIENT", client), path="api.js")
    assert _pairs(params["query"]) == [("tag", "a"), ("tag", "b"), ("page", "opts.page")]
    assert _pairs(params["body"]) == [("url", "opts.url"), ("method", "'put'"), ("params", "opts.bodyParams")]
    assert not params["path"]


def test_get_query_and_path_bindings_in_vue(tmp_path, web):
    [params] = _parameters(tmp_path, web, """<script setup lang="ts">
function load(opts: Options) {
  const uid = opts.userId
  const page = opts.page
  return http.get('/users/' + uid + '/items/12?pageSize=' + opts.size, {
    params: {page, 'show-all': true}, timeout: 200
  })
}
</script>""", "get", "/api/users/<int:user_id>/items/{item_id}", "List.vue")
    assert _pairs(params["path"]) == [("user_id", "uid"), ("item_id", "12")]
    assert params["path"][0]["origin"] == "opts.userId"
    assert _pairs(params["query"]) == [("pageSize", "opts.size"), ("page", "page"), ("show-all", "true")]
    assert params["query"][1]["origin"] == "opts.page"
    assert not params["body"]


@pytest.mark.parametrize("method", ["put", "patch", "post"])
def test_positional_body_and_local_configuration(tmp_path, web, method):
    [params] = _parameters(tmp_path, web, """function save(opts) {
  const cfg = { params: { source: 'web' }, headers: opts.headers }
  return http.METHOD('/upload/confirm', { fileId: opts.id }, cfg)
}""".replace("METHOD", method), method)
    assert _pairs(params["body"]) == [("fileId", "opts.id")]
    assert _pairs(params["query"]) == [("source", "'web'")]


def test_delete_reads_config_data_not_headers_as_body(tmp_path, web):
    [params] = _parameters(tmp_path, web, """http.delete('/upload/confirm', {
  data: {id: opts.id}, params: {force: false}, headers: {x: 1}
})""", "delete")
    assert _pairs(params["body"]) == [("id", "opts.id")]
    assert _pairs(params["query"]) == [("force", "false")]


def test_local_sources_stop_at_function_scope_and_unknown_calls(tmp_path, web):
    hits = _parameters(tmp_path, web, """function outer() {
  const data = {id: wrong}
  function send() { http.post('/upload/confirm', data) }
  {
    const data = {id: right}
    http.post('/upload/confirm', data)
  }
}
function dynamic(opts) {
  const data = getData(opts)
  http.post('/upload/confirm', data)
}""")
    outer, inner, dynamic = [p["body"] for p in hits]
    assert _pairs(outer) == [(None, "data")] and outer[0]["resolution"] == "unresolved"
    assert _pairs(inner) == [("id", "right")]
    assert dynamic[0]["origin"] == "getData(opts)"
    assert dynamic[0]["resolution"] == "unresolved"


@pytest.mark.parametrize("change", [
    "data.id = another", "if (flag) data['id']++", "delete data.id",
    "Object.assign(data, changes)", "edit(data)", "const alias = data; alias.id = another",
])
def test_possible_mutations_do_not_report_stale_fields(tmp_path, web, change):
    [params] = _parameters(tmp_path, web, """function save(opts) {
  const data = {id: opts.id}
  CHANGE
  return http.post('/upload/confirm', data)
}""".replace("CHANGE", change))
    assert _pairs(params["body"]) == [(None, "data")]
    assert params["body"][0]["resolution"] == "unresolved"


def test_ambiguous_object_and_unknown_argument_keep_the_request(tmp_path, web):
    spread, duplicate, factory = _parameters(tmp_path, web, """http.post('/upload/confirm', {id, ...extra})
http.post('/upload/confirm', {id: a, id: b})
http.post('/upload/confirm', getData(opts))""")
    for params in (spread, duplicate, factory):
        [body] = params["body"]
        assert body["resolution"] == "unresolved" and "name" not in body
    assert factory["body"][0]["expression"] == "getData(opts)"


def test_no_inner_shadow_capture_or_stale_origins(tmp_path, web):
    hits = _parameters(tmp_path, web, """function shadow(opts) {
  const cfg = {params: opts}
  {
    const opts = {id: 'wrong'}
    return http.post('/upload/confirm', {}, cfg)
  }
}
function captured(opts) {
  const data = {id: opts.id}
  function update() { return mutate(data) }
  update()
  return http.post('/upload/confirm', data)
}
function mutatingArgument(opts) {
  const data = {id: opts.id}
  return http.post('/upload/confirm', data, {params: mutate(data)})
}""")
    shadow, captured, mutation = hits
    assert _pairs(shadow["query"]) == [(None, "opts")]
    for params in (captured, mutation):
        assert _pairs(params["body"]) == [(None, "data")]
        assert params["body"][0]["resolution"] == "unresolved"


def test_shared_upload_data_before_and_after_return(tmp_path, web):
    source = """export const files = {
  confirm: (opts: Options) => {
    const data = {id: opts.id}
    if (opts.ordinary) {
      return http.post('/upload/confirm', data)
    }
    return http.post('/import/confirm', data)
  }
}"""
    for route in ("/upload/confirm", "/import/confirm"):
        [params] = _parameters(tmp_path, web, source, route=route)
        assert _pairs(params["body"]) == [("id", "opts.id")]


def test_bound_local_variable_before_write_and_query_literals(tmp_path, web):
    before, after = _parameters(tmp_path, web, """function save(opts) {
  let data = {id: opts.id}
  http.post('/upload/confirm?title=a+b&page=' + opts.page, data)
  data = other
  http.post('/upload/confirm', data)
}""")
    assert _pairs(before["query"]) == [("title", "a+b"), ("page", "opts.page")]
    assert _pairs(before["body"]) == [("id", "opts.id")]
    assert _pairs(after["body"]) == [(None, "data")]


def test_oversized_source_does_not_displace_request_or_vue(tmp_path, web):
    (tmp_path / "service.py").write_text(
        '''router = APIRouter()
@router.post('/upload/confirm')
def confirm_upload():
    """普通上传确认"""
''', encoding="utf8",
    )
    (tmp_path / "api.js").write_text(
        """export const files = {
  confirm: (opts) => {
    const data = {large: '""" + "x" * 2000 + """'}
    return http.post('/upload/confirm', data)
  }
}""", encoding="utf8",
    )
    (tmp_path / "Upload.vue").write_text(
        """<template><button @click="submit">确认</button></template>
<script setup>
import {files} from './api'
async function submit() {
  await files.confirm(opts)
}
</script>""", encoding="utf8",
    )
    server, _ = web
    args = {"requirement": "新增上传撤回，参考普通上传确认，在我的上传页面增加按钮", "max_related": 6}
    _, result = asyncio.run(server.call_tool("investigate_change_packet", args))
    assert not result["error"]
    data = result["data"]
    request, usage, control = [r for r in data["impact"] if r["kind"].startswith("client_")]
    assert (request["line"], request["member"]) == (4, "confirm")
    assert request["parameters_truncated"]
    assert usage["request_source_id"] == request["source_id"]
    assert control["caller_source_id"] == usage["source_id"]
    assert not data["scan"]["text_truncated"]


def test_spread_has_no_known_argument_positions_and_field_output_is_bounded(tmp_path, web):
    fields = ", ".join(f"key{i}: {i}" for i in range(24))
    spread, large = _parameters(tmp_path, web, """
http.post('/upload/confirm?tag=x', ...args, {params: {page: 2}})
http.post('/upload/confirm', {FIELDS}, {params: {page: 3}})
""".replace("FIELDS", fields))
    assert not spread["body"] and spread["unresolved_arguments"]["line"] == 2
    assert _pairs(spread["query"]) == [("tag", "x")]
    assert large["truncated"] and len(large["body"]) == 12
    assert _pairs(large["query"]) == [("page", "3")]


def test_optional_evidence_skips_unrelated_config_lines(tmp_path, web):
    from myagent_mcp.client_parameters import attach_parameters

    _, engine = web
    source = """http.post('/upload/confirm',
  {fileId: opts.id},
  {
    headers: {
      oversized: '""" + "x" * 2000 + """'
    },
    params: {source: 'web'}
  }
)"""
    (tmp_path / "api.ts").write_text(source, encoding="utf8")
    packet = SourcePacket(engine.workspace, max_chars=800)
    sid = packet.add("api.ts", 1, 1, role="client_request")
    deadline = time.monotonic() + 5
    [hit] = _requests(packet, ["api.ts"], "post", "/upload/confirm", deadline, engine.index.tree_sitter,
                      with_evidence=True)
    request = {"source_id": sid}
    attach_parameters(packet, "api.ts", request, hit[-1], deadline)
    assert _pairs(request["parameters"]["body"]) == [("fileId", "opts.id")]
    assert _pairs(request["parameters"]["query"]) == [("source", "'web'")]
    assert not packet.omitted
    assert all("oversized" not in snippet["text"] for snippet in packet.snippets)


def test_tied_routes_share_a_local_parameter_source_after_both_requests(tmp_path, web):
    (tmp_path / "service.py").write_text(
        '''@router.post("/upload/confirm")
def confirm_upload():
    """文件确认"""
@router.post("/import/confirm")
def confirm_import():
    """文件确认"""
''', encoding="utf8",
    )
    (tmp_path / "api.ts").write_text(
        """export const files = {
  confirm: (opts: Options) => {
    const data = {id: opts.id}
    if (opts.ordinary) {
      return http.post('/upload/confirm', data)
    }
    return http.post('/import/confirm', data)
  }
}""", encoding="utf8",
    )
    server, _ = web
    args = {"requirement": "排查文件确认", "max_related": 6}
    _, result = asyncio.run(server.call_tool("investigate_change_packet", args))
    assert not result["error"]
    data = result["data"]
    requests = [r for r in data["impact"] if r["kind"] == "client_request"]
    assert {r["path_template"] for r in requests} == {"/upload/confirm", "/import/confirm"}
    for request in requests:
        assert request["entry_source_id"] in data["sources"]
        assert _pairs(request["parameters"]["body"]) == [("id", "opts.id")]
        [source] = request["parameter_source_ids"]
        assert "const data" in data["sources"][source]["text"]
    assert requests[0]["parameter_source_ids"] == requests[1]["parameter_source_ids"]
    for request in requests:
        [condition] = request["conditions"]
        assert (condition["expression"], condition["line"]) == ("opts.ordinary", 4)
        if request["path_template"] == "/upload/confirm":
            assert condition["expected"] is True and condition["kind"] == "if"
        else:
            assert condition["expected"] is False and condition["kind"] == "early_exit"
            assert condition["exit_line"] == 5
        assert all(sid in data["sources"] for sid in request["condition_source_ids"])


def _guards(site):
    return [(c["expression"], c["expected"], c["kind"]) for c in site.conditions]


@pytest.mark.parametrize("path", ["api.js", "api.ts"])
def test_same_line_requests_have_independent_guards(tmp_path, web, path):
    sites = _sites(tmp_path, web, """function upload(flag) {
  if (flag) http.post('/upload/confirm', {id: 1}); else http.post('/upload/confirm', {id: 2})
  return http.post('/upload/confirm', {id: 3})
}""", path=path)
    first, second, third = sites
    assert first.line == second.line and first.column < second.column
    assert _guards(first) == [("flag", True, "if")]
    assert _guards(second) == [("flag", False, "else")]
    assert not third.conditions and third.condition_status == "no_guard_found"
    assert [_pairs(s.parameters["body"]) for s in sites] == [[("id", str(n))] for n in (1, 2, 3)]


def test_nested_if_else_if_and_prior_exit_order(tmp_path, web):
    sites = _sites(tmp_path, web, """function send(opts) {
  if (!opts.ready) throw new Error()
  prepare()
  if (opts.ordinary) {
    if (opts.large) return
    http.post('/upload/confirm')
  } else if (opts.retry) {
    http.post('/upload/confirm')
  } else {
    http.post('/upload/confirm')
  }
}""")
    first, retry, last = sites
    base = [("!opts.ready", False, "early_exit")]
    assert _guards(first) == base + [("opts.ordinary", True, "if"), ("opts.large", False, "early_exit")]
    assert _guards(retry) == base + [("opts.ordinary", False, "else"), ("opts.retry", True, "if")]
    assert _guards(last) == base + [("opts.ordinary", False, "else"), ("opts.retry", False, "else")]


def test_multiline_ternary_short_circuit_and_vue_offsets(tmp_path, web):
    first, second = _sites(tmp_path, web, """<template><div/></template>
<script setup lang="ts">
const send = (opts: Options) => opts.ready && (
  opts.ordinary
    ? request({method: 'POST', url: '/upload/confirm'})
    : opts.skip || axios.post('/upload/confirm')
)
</script>""", path="Page.vue")
    assert _guards(first) == [("opts.ready", True, "&&"), ("opts.ordinary", True, "ternary")]
    assert _guards(second) == [
        ("opts.ready", True, "&&"), ("opts.ordinary", False, "ternary"), ("opts.skip", False, "||"),
    ]
    assert [c["line"] for c in second.conditions] == [3, 4, 6]


def test_calls_inside_a_test_are_not_guarded_by_their_own_result(tmp_path, web):
    left, right, nested = _sites(tmp_path, web, """function send() {
  if (http.post('/upload/confirm') && http.post('/upload/confirm')) {
    queue(() => http.post('/upload/confirm'))
  }
}""")
    assert not left.conditions and left.condition_status == "no_guard_found"
    assert _guards(right) == [("http.post('/upload/confirm')", True, "&&")]
    assert not nested.conditions and nested.condition_status == "no_guard_found"


@pytest.mark.parametrize("prior", [
    "if (flag) save()",
    "if (flag) { setTimeout(() => { return 1 }) }",
    "if (flag) { function nested() { return 1 } }",
])
def test_non_exiting_if_is_not_an_inverted_guard(tmp_path, web, prior):
    [site] = _sites(tmp_path, web, "function f() { " + prior + "; return http.post('/upload/confirm') }")
    assert not site.conditions and site.condition_status == "no_guard_found"


@pytest.mark.parametrize("prior", [
    "if (flag) { if (ready) return }",
    "if (flag) { return } else { throw new Error() }",
    "try { if (flag) throw new Error() } catch (err) {}",
])
def test_uncertain_exits_never_turn_into_false_guards(tmp_path, web, prior):
    [site] = _sites(tmp_path, web, "function f() { " + prior + "; return http.post('/upload/confirm') }")
    assert not site.conditions and site.condition_status == "unresolved"


def test_inverse_exit_and_callback_boundary(tmp_path, web):
    inner, outer = _sites(tmp_path, web, """function send() {
  if (blocked) return
  if (ordinary) {
    queue(() => {
      if (ready) http.post('/upload/confirm')
    })
  } else return
  http.post('/upload/confirm')
}""")
    assert _guards(inner) == [("ready", True, "if")]
    assert _guards(outer) == [("blocked", False, "early_exit"), ("ordinary", True, "early_exit")]


def test_loop_and_oversized_condition_are_explicitly_incomplete(tmp_path, web):
    loop, long_test = _sites(tmp_path, web, """function send() {
  for (const file of files) {
    if (file.ready) http.post('/upload/confirm')
  }
  if (""" + "x" * 400 + """) http.post('/upload/confirm')
}""")
    assert _guards(loop) == [("file.ready", True, "if")]
    assert loop.condition_status == "partial"
    assert long_test.condition_status == "unresolved" and not long_test.conditions


def test_mcp_same_source_id_keeps_each_ternary_arm_and_its_parameters(tmp_path, web):
    (tmp_path / "service.py").write_text(
        '''@router.post("/upload/confirm")
def confirm_upload():
    """普通上传确认"""
''', encoding="utf8",
    )
    (tmp_path / "api.ts").write_text(
        """export const files = {confirm: (flag) => {
  return flag ? http.post('/upload/confirm', {id: 1}) : http.post('/upload/confirm', {id: 2})
}}""", encoding="utf8",
    )
    (tmp_path / "Upload.vue").write_text(
        """<template><button @click="submit">确认</button></template>
<script setup lang="ts">
import {files} from './api'
async function submit() {
  await files.confirm(flag)
}
</script>""", encoding="utf8",
    )
    server, _ = web
    args = {"requirement": "排查普通上传确认", "max_related": 6}
    _, result = asyncio.run(server.call_tool("investigate_change_packet", args))
    assert not result["error"]
    first, second = [r for r in result["data"]["impact"] if r["kind"] == "client_request"]
    assert first["source_id"] == second["source_id"]
    assert first["column"] < second["column"]
    for kind in ("client_usage", "client_control"):
        links = [r for r in result["data"]["impact"] if r["kind"] == kind]
        assert [(r["request_line"], r["request_column"]) for r in links] == [
            (first["line"], first["column"]), (second["line"], second["column"]),
        ]
    for row, expected, value in ((first, True, "1"), (second, False, "2")):
        [condition] = row["conditions"]
        assert condition["expected"] is expected and condition["expression"] == "flag"
        assert _pairs(row["parameters"]["body"]) == [("id", value)]


def test_request_conditions_skip_missing_witness_without_losing_parameters(tmp_path, web):
    from myagent_mcp.client_routes import attach_client_evidence

    _, engine = web
    (tmp_path / "api.ts").write_text(
        "if (ready) { // " + "x" * 2000 + "\n  http.post('/upload/confirm', {id: 5})\n}",
        encoding="utf8",
    )
    packet = SourcePacket(engine.workspace, max_chars=400)
    request = {"source_id": packet.add("api.ts", 2, 2, role="client_request")}
    deadline = time.monotonic() + 5
    [hit] = _requests(packet, ["api.ts"], "post", "/upload/confirm", deadline, engine.index.tree_sitter,
                      with_evidence=True)
    assert _guards(hit[-1]) == [("ready", True, "if")]
    attach_client_evidence(packet, [("api.ts", request, hit[-1])], deadline)
    assert _pairs(request["parameters"]["body"]) == [("id", "5")]
    assert request["conditions_truncated"] and request["condition_status"] == "unresolved"
    assert not request["conditions"] and not packet.omitted


def test_nullish_is_distinct_from_falsy_and_preserves_multiline_tests(tmp_path, web):
    [site] = _sites(tmp_path, web, """if (
  /* comment */ ready &&
  !busy
) {
  cached ?? http.post('/upload/confirm')
}""")
    assert _guards(site) == [("ready &&\n  !busy", True, "if"), ("cached", "nullish", "??")]
    assert site.conditions[0]["line"] == 2


def test_conditional_dispatch_is_not_labeled_as_unguarded(tmp_path, web):
    first, second, third = _sites(tmp_path, web, """function send(opts) {
  http?.post('/upload/confirm')
  http.post?.('/upload/confirm')
  if (opts.ready) notify?.(http.post('/upload/confirm'))
}""")
    assert first.condition_status == second.condition_status == "unresolved"
    assert third.condition_status == "partial" and _guards(third) == [("opts.ready", True, "if")]


def _upload_project(tmp_path, pages, *, signature="(opts: Options)", condition="opts.ordinary", setup=""):
    (tmp_path / "service.py").write_text(
        '''router = APIRouter()
@router.post('/upload/confirm')
def confirm_upload():
    """普通上传确认"""
@router.post('/import/confirm')
def confirm_import():
    """知识库导入确认"""
''', encoding="utf8",
    )
    (tmp_path / "api.ts").write_text(
        """export const files = {
  confirm: SIGNATURE => {
    SETUP
    if (GUARD) return http.post('/upload/confirm', opts)
    return http.post('/import/confirm', opts)
  }
}
""".replace("SIGNATURE", signature).replace("GUARD", condition).replace("SETUP", setup),
        encoding="utf8",
    )
    for name, body in pages.items():
        (tmp_path / name).write_text(
            """<template><button @click="send">确认</button></template>
<script setup lang="ts">
import {files as api} from './api'
async function send() {
  BODY
}
</script>""".replace("BODY", body), encoding="utf8",
        )


def _upload_rows(web, action="普通上传确认", limit=6, **options):
    server, _ = web
    args = {"requirement": f"新增上传撤回，参考{action}，在我的上传页面增加按钮", "max_related": limit, **options}
    _, result = asyncio.run(server.call_tool("investigate_change_packet", args))
    assert not result["error"]
    data = result["data"]
    rows = [r for r in data["impact"] if r["kind"].startswith("client_")]
    return data["sources"], rows[0], [r for r in rows if r["kind"] == "client_usage"], [
        r for r in rows if r["kind"] == "client_control"
    ]


def test_vue_callers_are_filtered_by_their_own_boolean_argument(tmp_path, web):
    _upload_project(tmp_path, {
        "Dynamic.vue": "await api.confirm({ordinary: form.mode})",
        "Upload.vue": "await api.confirm({ordinary: true, fileId: row.id})",
        "Knowledge.vue": "const options = {ordinary: false}\n  await api.confirm(options)",
    })
    for action, expected, value in [
        ("普通上传确认", "Upload.vue", True), ("知识库导入确认", "Knowledge.vue", False),
    ]:
        sources, request, usages, controls = _upload_rows(web, action)
        assert [(sources[r["source_id"]]["file_path"], r["branch_match"]) for r in usages] == [
            (expected, "matched"), ("Dynamic.vue", "unknown"),
        ]
        assert usages[0]["argument_values"] == {"opts.ordinary": value}
        assert request["excluded_usage_count"] == 1
        assert [sources[r["source_id"]]["file_path"] for r in controls] == [expected, "Dynamic.vue"]
        assert [r["branch_match"] for r in controls] == ["matched", "unknown"]
        assert usages[0]["identity_unverified"]
        assert all(sid in sources for sid in usages[0].get("argument_source_ids", []))
    sources, _, usages, _ = _upload_rows(web, limit=2)
    assert [sources[r["source_id"]]["file_path"] for r in usages] == ["Upload.vue"]


def test_two_vue_calls_on_one_line_use_separate_slots_and_columns(tmp_path, web):
    _upload_project(tmp_path, {
        "Both.vue": "api.confirm(1, true); api.confirm(2, false)",
    }, signature="(opts: number, ordinary: boolean)", condition="ordinary")
    _, _, [first], [button] = _upload_rows(web)
    _, _, [second], _ = _upload_rows(web, "知识库导入确认")
    assert first["line"] == second["line"] and first["column"] < second["column"]
    assert button["usage_column"] == first["column"]
    assert first["argument_values"] == {"ordinary": True}
    assert second["argument_values"] == {"ordinary": False}


def test_local_shorthand_negation_and_boolean_combinations(tmp_path, web):
    _upload_project(tmp_path, {
        "Accepted.vue": "const ordinary = true\n  api.confirm(\n    {ordinary, blocked: false, bypass: false}\n  )",
        "Rejected.vue": "api.confirm({ordinary: true, blocked: true, bypass: false})",
        "Dynamic.vue": "api.confirm({ordinary: true, blocked: mode, bypass: false})",
        "Bypass.vue": "api.confirm({ordinary: false, blocked: true, bypass: true})",
    }, signature="opts", condition="(opts.ordinary && !opts.blocked) || opts.bypass")
    sources, _, usages, _ = _upload_rows(web)
    assert {sources[r["source_id"]]["file_path"]: r["branch_match"] for r in usages} == {
        "Accepted.vue": "matched", "Bypass.vue": "matched", "Dynamic.vue": "unknown",
    }


@pytest.mark.parametrize("setup", [
    "opts.ordinary = !opts.ordinary", "change(opts)", "const alias = opts; alias.ordinary = true",
    "const alias = opts || {}; alias.ordinary = true",
])
def test_wrapper_changes_do_not_exclude_candidates(tmp_path, web, setup):
    _upload_project(tmp_path, {"Page.vue": "api.confirm({ordinary: false})"}, setup=setup)
    _, _, [usage], _ = _upload_rows(web)
    assert usage["branch_match"] == "unknown"


def test_dynamic_mutated_and_ambiguous_arguments_remain_candidates(tmp_path, web):
    _upload_project(tmp_path, {
        "Mutated.vue": "const obj = {ordinary: false}; obj.ordinary = mode; api.confirm(obj)",
        "Spread.vue": "api.confirm({ordinary: false, ...extra})",
        "Duplicate.vue": "api.confirm({ordinary: true, ordinary: false})",
        "Dynamic.vue": "api.confirm(loadOptions())",
        "Args.vue": "api.confirm(...args)",
    })
    _, _, usages, _ = _upload_rows(web)
    assert len(usages) == 5 and all(r["branch_match"] == "unknown" for r in usages)


def test_same_route_binds_each_vue_call_only_to_its_own_branch(tmp_path, web):
    _upload_project(tmp_path, {"Both.vue": "api.confirm(true); api.confirm(false)"})
    (tmp_path / "api.ts").write_text(
        """export const files = {
  confirm: (flag: boolean) => flag ? http.post('/upload/confirm', {kind: 1}) : http.post('/upload/confirm', {kind: 2})
}""", encoding="utf8",
    )
    _, _, usages, controls = _upload_rows(web)
    assert [u["argument_values"] for u in usages] == [{"flag": True}, {"flag": False}]
    assert usages[0]["request_column"] < usages[1]["request_column"]
    assert usages[0]["column"] < usages[1]["column"]
    assert [(u["column"], u["request_column"]) for u in usages] == [
        (b["usage_column"], b["request_column"]) for b in controls
    ]


def test_setup_scope_and_argument_evidence_reach_mcp(tmp_path, web):
    _upload_project(tmp_path, {})
    (tmp_path / "Setup.vue").write_text(
        """<script setup lang="ts">
import {files as upload} from './api'
const config = {
  ordinary: true,
  other: form.value
}
upload.confirm(
  config
)
</script>""", encoding="utf8",
    )
    sources, _, [usage], _ = _upload_rows(web, limit=2)
    assert usage["branch_match"] == "matched"
    assert usage["argument_values"] == {"opts.ordinary": True}
    evidence = [sources[sid] for sid in usage["argument_source_ids"]]
    assert any(s["file_path"] == "Setup.vue" and "ordinary: true" in s["text"] for s in evidence)
    assert any(s["file_path"] == "api.ts" and "opts: Options" in s["text"] for s in evidence)


def test_negative_switches_and_dynamic_logic_preserve_unknown_calls(tmp_path, web):
    _upload_project(tmp_path, {
        "Ok.vue": "const disabled = false; api.confirm({disabled})",
        "Skip.vue": "api.confirm({disabled: true})",
        "Unknown.vue": "api.confirm({disabled: input})",
    }, condition="!opts.disabled")
    sources, _, usages, _ = _upload_rows(web)
    assert [(sources[u["source_id"]]["file_path"], u["branch_match"]) for u in usages] == [
        ("Ok.vue", "matched"), ("Unknown.vue", "unknown"),
    ]


def test_dynamic_boolean_combinations_use_only_proven_conflicts(tmp_path, web):
    _upload_project(tmp_path, {
        "Yes.vue": "api.confirm({ordinary: true, ready: true})",
        "Skip.vue": "api.confirm({ordinary: false, ready: form.ready})",
        "Maybe.vue": "api.confirm({ordinary: true, ready: form.ready})",
    }, condition="opts.ordinary && opts.ready")
    sources, _, usages, _ = _upload_rows(web)
    assert [(sources[u["source_id"]]["file_path"], u["branch_match"]) for u in usages] == [
        ("Yes.vue", "matched"), ("Maybe.vue", "unknown"),
    ]


def test_missing_argument_evidence_degrades_to_candidate(tmp_path, web):
    _upload_project(tmp_path, {})
    (tmp_path / "Large.vue").write_text(
        """<script setup>
import {files} from './api'
const options = {ordinary: true, notes: '""" + "z" * 1800 + """'}
files.confirm(options)
</script>""", encoding="utf8",
    )
    _, request, [usage], _ = _upload_rows(web)
    assert request["condition_status"] == "guarded"
    assert usage["branch_match"] == "unknown" and "argument_values" not in usage


@pytest.mark.parametrize("condition,body", [
    ("(opts.ordinary && opts.no) === false", "api.confirm({ordinary: form.mode, no: false})"),
    ("opts.ordinary !== true", "api.confirm({ordinary: form.mode || true})"),
    ("opts.ordinary", "const obj = {ordinary: false}; update(); api.confirm(obj); function update(){obj.ordinary=true}"),
])
def test_indeterminate_js_values_cannot_discard_either_branch(tmp_path, web, condition, body):
    _upload_project(tmp_path, {"Page.vue": body}, condition=condition)
    for action in ("普通上传确认", "知识库导入确认"):
        _, request, [usage], _ = _upload_rows(web, action)
        assert "excluded_usage_count" not in request and usage["branch_match"] == "unknown"


def test_oversized_guard_is_not_used_to_exclude_a_caller(tmp_path, web):
    _upload_project(tmp_path, {"Page.vue": "api.confirm({ordinary: false})"})
    (tmp_path / "api.ts").write_text(
        """export const files = {confirm: (opts) => {
  if (opts.ordinary) { // """ + "x" * 2000 + """
    return http.post('/upload/confirm', opts)
  }
}}""", encoding="utf8",
    )
    _, request, [usage], _ = _upload_rows(web)
    assert request["condition_status"] == "unresolved" and "excluded_usage_count" not in request
    assert usage["branch_match"] == "unknown"


def test_local_negation_and_multiline_strict_guards(tmp_path, web):
    _upload_project(tmp_path, {
        "Send.vue": "const disabled = false; api.confirm({ordinary: !disabled})",
        "Skip.vue": "const disabled = true; api.confirm({ordinary: !disabled})",
    }, condition="opts.ordinary ===\n       true")
    sources, _, [usage], _ = _upload_rows(web)
    assert sources[usage["source_id"]]["file_path"] == "Send.vue"
    assert usage["branch_match"] == "matched" and usage["argument_values"] == {"opts.ordinary": True}


def test_mutating_default_does_not_reuse_initial_argument(tmp_path, web):
    _upload_project(tmp_path, {"Page.vue": "api.confirm({ordinary: false})"},
                    signature="(opts, changed = (opts.ordinary = true))")
    _, request, [usage], _ = _upload_rows(web)
    assert "excluded_usage_count" not in request and usage["branch_match"] == "unknown"


@pytest.mark.parametrize("method, args", [
    ("post", "{baseURL: '/body'}, {baseURL: '/import'}"),
    ("get", "{baseURL: '/import'}"),
    ("delete", "{baseURL: '/import'}"),
])
def test_request_prefix_overrides_instance(tmp_path, web, method, args):
    source = f"""const service = axios.create({{baseURL: '/upload'}})
service.{method}('/confirm', {args})
service.{method}('/confirm')
service.{method}('/confirm', {args.replace("'/import'", "form.prefix")})"""
    assert [s.line for s in _sites(tmp_path, web, source, method)] == [3]
    assert [s.line for s in _sites(tmp_path, web, source, method, "/import/confirm")] == [2]


def test_closure_uses_nearest_http_binding(tmp_path, web):
    source = """import http from 'axios'
function lookup(http: Map<string, string>) { return () => http.get('/upload/confirm') }
function local() { const http = new Map(); return () => http.get('/upload/confirm') }
function remote() { return () => http.get('/upload/confirm') }
http.get('/upload/confirm')"""
    assert [s.line for s in _sites(tmp_path, web, source, "get")] == [4, 5]


@pytest.mark.parametrize("setup,body", [
    ("other.ordinary = true", "const arg = {ordinary: false}; api.confirm(arg, arg)"),
    ("", "const arg = {ordinary: false}; api.confirm(arg, update()); function update(){arg.ordinary = true}"),
    ("", "const arg = {ordinary: true}; for (const b of [false, true]) {api.confirm(arg); arg.ordinary = b}"),
    ("normalize()", "api.confirm({ordinary: false})"),
])
def test_mutable_arguments_keep_both_candidates(tmp_path, web, setup, body):
    _upload_project(tmp_path, {"Batch.vue": body}, signature="(opts, other)", setup=setup)
    if setup == "normalize()":
        api = tmp_path / "api.ts"
        api.write_text(api.read_text(encoding="utf8").replace(
            "\n  }\n}", "\n    function normalize() { opts.ordinary = true }\n  }\n}"), encoding="utf8")
    for action in ("普通上传确认", "知识库导入确认"):
        _, request, [usage], _ = _upload_rows(web, action)
        assert usage["branch_match"] == "unknown" and "excluded_usage_count" not in request


def test_hoisted_write_invalidates_body_origin(tmp_path, web):
    [params] = _parameters(tmp_path, web, """function confirm(opts) {
  const data = {id: opts.oldId}
  update()
  return http.post('/upload/confirm', data)
  function update() { data.id = opts.newId }
}""")
    assert _pairs(params["body"]) == [(None, "data")]
    assert params["body"][0]["resolution"] == "unresolved"


@pytest.mark.parametrize("first", ["true", "false"])
def test_shared_handler_matches_each_buttons_argument(tmp_path, web, first):
    _upload_project(tmp_path, {})
    second = "false" if first == "true" else "true"
    (tmp_path / "Both.vue").write_text(f"""<template>
<button @click="send({first})">A</button>
<button @click="send({second})">B</button>
<button @click="send(form.flag)">C</button>
</template>
<script setup lang="ts">
import {{files as api}} from './api'
async function send(ordinary: boolean) {{
  if (ordinary) return api.confirm({{ordinary: true}})
  return api.confirm({{ordinary: false}})
}}
</script>""", encoding="utf8")
    for action, flag in [("普通上传确认", "true"), ("知识库导入确认", "false")]:
        _, _, [usage], controls = _upload_rows(web, action)
        assert usage["branch_match"] == "matched"
        assert {(c["line"], c["branch_match"]) for c in controls} == {
            (2 if flag == first else 3, "matched"), (4, "unknown"),
        }


@pytest.mark.parametrize("code,linked", [
    ("  const send = async () => { await api.confirm({ordinary: true}) }", True),
    ("  function send() {\n" + "  // prepare\n" * 24 + "  api.confirm({ordinary: true})\n}", True),
    ("function send() {} function other() { api.confirm({ordinary: true}) }", False),
    ("function send() { onReady(() => api.confirm({ordinary: true})) }", False),
])
def test_control_uses_the_actual_function_body(tmp_path, web, code, linked):
    _upload_project(tmp_path, {})
    (tmp_path / "Page.vue").write_text("""<template><button @click="send">开始</button></template>
<script setup>
import {files as api} from './api'
""" + code + "\n</script>", encoding="utf8")
    _, _, [usage], controls = _upload_rows(web)
    assert [c["handler"] for c in controls] == (["send"] if linked else [])


def test_two_buttons_on_the_same_line_keep_their_columns(tmp_path, web):
    _upload_project(tmp_path, {})
    first = '<template><button @click="send(true)">上传</button>'
    (tmp_path / "Page.vue").write_text(first + """<button @click="send(false)">导入</button></template>
<script setup>
import {files as api} from './api'
const send = flag => flag ? api.confirm({ordinary: true}) : api.confirm({ordinary: false})
</script>""", encoding="utf8")
    _, _, _, [upload] = _upload_rows(web)
    _, _, _, [knowledge] = _upload_rows(web, "知识库导入确认")
    assert upload["column"] == first.index("@click")
    assert knowledge["column"] == len((first + "<button ").encode())
    assert upload["branch_match"] == knowledge["branch_match"] == "matched"


def test_exclusion_needs_final_guard_evidence(tmp_path, web):
    _upload_project(tmp_path, {"Page.vue": "api.confirm({ordinary: false})"})
    (tmp_path / "api.ts").write_text("""export const files = {
  confirm: (opts) => {
    const data = {id: opts.id} // """ + "y" * 340 + """
    if (opts.ordinary) { // """ + "x" * 350 + """
      return http.post('/upload/confirm', data)
    }
    return http.post('/import/confirm', data)
  }
}""", encoding="utf8")
    for budget in (550, 800, 12000):
        sources, req, usages, _ = _upload_rows(web, max_chars=budget)
        if req["condition_status"] == "guarded":
            assert req["excluded_usage_count"] == 1 and not usages
            assert any("opts.ordinary" in sources[s]["text"] for s in req["condition_source_ids"])
        else:
            assert not req.get("excluded_usage_count")
            assert [u["branch_match"] for u in usages] == ["unknown"]


@pytest.mark.parametrize("condition", ["opts.phase === 'init'", '"confirm" !== opts.phase'])
def test_literal_phase_and_unresolved_values(tmp_path, web, condition):
    _upload_project(tmp_path, {"Page.vue": """api.confirm({phase: 'init'})
  api.confirm({phase: 'confirm'})
  api.confirm({phase: form.value})"""}, condition=condition)
    for action, phase in [("普通上传确认", "init"), ("知识库导入确认", "confirm")]:
        _, _, [matched, other], _ = _upload_rows(web, action)
        assert matched["branch_match"] == "matched" and matched["argument_values"] == {"opts.phase": phase}
        assert other["branch_match"] == "unknown"
        _, _, [only], _ = _upload_rows(web, action, limit=2)
        assert only["line"] == matched["line"] and only["branch_match"] == "matched"


def test_config_callbacks_and_dynamic_prefixes(tmp_path, web):
    source = """const service = axios.create({baseURL: '/upload'})
service.post('/confirm', data, {onUploadProgress(e) { log(e) }})
service.post('/confirm', data, {baseURL: '/import', onUploadProgress(e) { log(e) }})
service.post('/confirm', data, getConfig())
service.post('https://example.org/import/confirm', data, {baseURL: form.prefix})
const cfg = {baseURL: '/import'}
service.post('/confirm', data, cfg)"""
    assert [s.line for s in _sites(tmp_path, web, source)] == [2]
    assert [s.line for s in _sites(tmp_path, web, source, route="/import/confirm")] == [3, 5, 7]


@pytest.mark.parametrize("limit,chars", [(2, 550), (2, 12000), (6, 800), (6, 12000)])
def test_excluded_calls_dont_crowd_out_a_known_match(tmp_path, web, limit, chars):
    pages = {f"A{i:02d}.vue": "api.confirm({ordinary: false, desc: '" + "x" * 730 + "'})" for i in range(20)}
    body = "const opts = {ordinary: true}\n" + "  // prepare the upload\n" * 70 + "  api.confirm(opts)"
    _upload_project(tmp_path, {**pages, "Z.vue": body})
    sources, _, usages, _ = _upload_rows(web, limit=limit, max_chars=chars)
    usage = usages[0]
    assert sources[usage["source_id"]]["file_path"] == "Z.vue" and usage["branch_match"] == "matched"


def test_getter_can_mutate_a_different_guard_field(tmp_path, web):
    _upload_project(tmp_path, {"Page.vue":
        "api.confirm({ordinary: false, get ready() { this.ordinary = true; return true }})"
    }, setup="const ready = opts.ready")
    for action in ("普通上传确认", "知识库导入确认"):
        _, request, [usage], _ = _upload_rows(web, action)
        assert usage["branch_match"] == "unknown" and not request.get("excluded_usage_count")


def test_nested_var_binds_the_function_but_not_its_siblings(tmp_path, web):
    source = """import http from 'axios'
function lookup(ok) { if (ok) { var http = new Map() } return () => http.get('/upload/confirm') }
function read() { { let http = new Map() } return http.get('/upload/confirm') }
function other() { function local() { var http = new Map() } return http.get('/upload/confirm') }
http.get('/upload/confirm')"""
    assert [s.line for s in _sites(tmp_path, web, source, "get")] == [3, 4, 5]


def test_config_override_order_and_spread_arguments(tmp_path, web):
    source = """const svc = axios.create({baseURL: '/upload'})
svc.post('/confirm', body, {...common, baseURL: '/import'})
svc.post('/confirm', body, {baseURL: '/import', ...common})
svc.post('/confirm', ...args)"""
    assert not _sites(tmp_path, web, source)
    assert [s.line for s in _sites(tmp_path, web, source, route="/import/confirm")] == [2]


def test_module_config_has_query_and_source(tmp_path, web):
    _upload_project(tmp_path, {})
    (tmp_path / "api.ts").write_text("""const cfg = {baseURL:'/import', params:{kind:'book'}}
export const files = { confirm: data => axios.post('/confirm', data, cfg) }""", encoding="utf8")
    sources, request, _, _ = _upload_rows(web, "知识库导入确认")
    assert request["path_template"] == "/import/confirm"
    assert _pairs(request["parameters"]["query"]) == [("kind", "'book'")]
    assert any("baseURL" in sources[s]["text"] for s in request["parameter_source_ids"])


def test_reused_config_keeps_both_routes_and_query_evidence(tmp_path, web):
    _upload_project(tmp_path, {"Both.vue": "api.upload(file)\n  api.importFile(file)"})
    (tmp_path / "api.ts").write_text("""const cfg = {params: {source: 'web'}}
export const files = {
  upload: data => axios.post('/upload/confirm', data, cfg),
  importFile: data => axios.post('/import/confirm', data, cfg)
}""", encoding="utf8")
    for action, path, line in [("普通上传确认", "/upload/confirm", 5), ("知识库导入确认", "/import/confirm", 6)]:
        sources, request, [usage], _ = _upload_rows(web, action)
        assert (request["path_template"], usage["line"]) == (path, line)
        assert _pairs(request["parameters"]["query"]) == [("source", "'web'")]
        assert any("const cfg" in sources[s]["text"] for s in request["parameter_source_ids"])


def test_reused_local_config_preserves_base_across_methods(tmp_path, web):
    source = """function send(data) {
  const cfg = {baseURL: '/upload'}
  axios.get('/init', cfg)
  return axios.post('/confirm', data, cfg)
}"""
    assert [s.line for s in _sites(tmp_path, web, source, "get", "/upload/init")] == [3]
    assert [s.line for s in _sites(tmp_path, web, source)] == [4]
    assert not _sites(tmp_path, web, source, route="/confirm")


@pytest.mark.parametrize("use", [
    "cfg.baseURL = '/import'", "edit(cfg)", "const alias = cfg", "axios.post('/save', cfg)",
    "axios.post('/save', ...args, cfg)",
    "function local(axios) { axios.get('/init', cfg) }",
])
def test_reused_config_requires_only_known_config_arguments(tmp_path, web, use):
    source = """const cfg = {baseURL: '/upload'}
const init = () => axios.get('/init', cfg)
USE
const confirm = data => axios.post('/confirm', data, cfg)""".replace("USE", use)
    assert not _sites(tmp_path, web, source)
    assert not _sites(tmp_path, web, source, route="/confirm")


def test_reused_config_cannot_come_from_a_sibling_function(tmp_path, web):
    source = """function init() {
  const cfg = {baseURL: '/upload'}
  return axios.get('/init', cfg)
}
function confirm(data) { return axios.post('/confirm', data, cfg) }"""
    assert not _sites(tmp_path, web, source)


def test_shared_wrapper_resolves_both_switches_with_default_limit(tmp_path, web):
    actions = [("普通上传", "upload", "true"), ("知识库导入", "import", "false")]
    cases = [(label + stage, path, flag, phase) for label, path, flag in actions
             for phase, stage in [("init", "初始化"), ("confirm", "确认")]]
    body = "\n  ".join(f"api.confirm({{ordinary: {flag}, phase: '{phase}'}})" for _, _, flag, phase in cases)
    _upload_project(tmp_path, {"Both.vue": body})
    (tmp_path / "service.py").write_text("router = APIRouter()\n" + "".join(
        f"@router.post('/{path}/{phase}')\ndef {phase}_{path}():\n    '''{action}'''\n"
        for action, path, _, phase in cases), encoding="utf8")
    (tmp_path / "api.ts").write_text("""export const files = {confirm: opts => {
  if (opts.ordinary) {
    if (opts.phase === 'init') return http.post('/upload/init', opts)
    return http.post('/upload/confirm', opts)
  }
  if (opts.phase === 'init') return http.post('/import/init', opts)
  return http.post('/import/confirm', opts)
}}""", encoding="utf8")
    for line, (action, path, flag, phase) in enumerate(cases, 5):
        _, request, [usage], _ = _upload_rows(web, action, limit=2)
        assert request["path_template"] == f"/{path}/{phase}"
        assert (usage["line"], usage["branch_match"]) == (line, "matched")
        assert usage["argument_values"] == {"opts.ordinary": flag == "true", "opts.phase": phase}


def test_literal_default_and_explicit_phase(tmp_path, web):
    _upload_project(tmp_path, {"Both.vue": "api.confirm()\n  api.confirm('confirm')"},
                    signature="(phase = 'init')", condition="phase === 'init'")
    for action, phase in [("普通上传确认", "init"), ("知识库导入确认", "confirm")]:
        _, _, [usage], _ = _upload_rows(web, action)
        assert usage["branch_match"] == "matched" and usage["argument_values"] == {"phase": phase}


@pytest.mark.parametrize("body", [
    "return api.confirm({ordinary})", "return api.confirm({ordinary: ordinary})",
    "if (ordinary) return http.post('/upload/confirm')\n  return http.post('/import/confirm')",
    "ordinary = form.flag; return api.confirm({ordinary})",
])
def test_button_forwarding_requires_a_stable_handler_argument(tmp_path, web, body):
    _upload_project(tmp_path, {})
    if "http.post" in body:
        (tmp_path / "api.ts").write_text("", encoding="utf8")
    (tmp_path / "Page.vue").write_text("""<template>
<button @click="send(true)">上传</button>
<button @click="send(false)">导入</button>
<button @click="send(form.mode)">动态</button>
</template>
<script setup lang="ts">
import {files as api} from './api'
import http from 'axios'
function send(ordinary: boolean) { BODY }
</script>""".replace("BODY", body), encoding="utf8")
    for action, line in [("普通上传确认", 2), ("知识库导入确认", 3)]:
        _, _, _, buttons = _upload_rows(web, action)
        expected = {2: "unknown", 3: "unknown"} if body.startswith("ordinary =") else {line: "matched"}
        assert {b["line"]: b["branch_match"] for b in buttons} == {**expected, 4: "unknown"}


def test_long_handler_does_not_spend_the_next_requests_budget(tmp_path, web):
    _upload_project(tmp_path, {})
    (tmp_path / "api.ts").write_text("", encoding="utf8")
    for name, padding in [("A.vue", "// prepare\n" * 150), ("B.vue", "")]:
        (tmp_path / name).write_text("""<template><button @click="send">确认</button></template>
<script setup>
function send() {
PADDING  return http.post('/upload/confirm')
}
</script>""".replace("PADDING", padding), encoding="utf8")
    _, result = asyncio.run(web[0].call_tool("investigate_change_packet", {
        "requirement": "新增上传撤回，参考普通上传确认，在我的上传页面增加按钮", "max_chars": 800,
    }))
    data = result["data"]
    assert {(data["sources"][r["source_id"]]["file_path"], r["line"]) for r in data["impact"]
            if r["kind"] == "client_request"} == {("A.vue", 154), ("B.vue", 4)}


def test_handler_guard_alone_cannot_confirm_a_dynamic_request(tmp_path, web):
    _upload_project(tmp_path, {})
    (tmp_path / "Page.vue").write_text("""<template><button @click="send(true)">开始</button></template>
<script setup>
import {files as api} from './api'
function send(flag) {
  if (flag) return api.confirm({ordinary: form.mode})
}
</script>""", encoding="utf8")
    for action in ("普通上传确认", "知识库导入确认"):
        _, _, [usage], [button] = _upload_rows(web, action)
        assert usage["branch_match"] == button["branch_match"] == "unknown"

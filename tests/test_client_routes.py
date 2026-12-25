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

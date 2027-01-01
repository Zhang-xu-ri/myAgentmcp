"""Bounded workflow evidence. Search again by actual values found at call sites."""

import ast
import re
import time
from collections import defaultdict

from myagent.errors import PolicyError

from .code_context import SourcePacket
from .envelope import fail, ok, provenance_bundle
from .retrieval import call_sites, search, summary
from .source_focus import eligible
from .source_symbols import _paths, _scope

CLIENT_EXTENSIONS = (".vue", ".js", ".jsx", ".ts", ".tsx")


def _client_sites(lines, needle, add, client_methods, requests):
    """Lexical UI -> method -> literal HTTP candidates, even without a JS parser."""
    handlers = set()
    for i, text in enumerate(lines, 1):
        if len(text) > 4000 or text.lstrip().startswith(("//", "/*", "*")):
            continue
        if needle.search(text):
            add("client", i)
            handlers.update(re.findall(r"""(?:@click|v-on:click|onClick)\s*=\s*["'{]\s*([\w$]+)""", text))
    owner = None
    for i, text in enumerate(lines, 1):
        if len(text) > 4000 or text.lstrip().startswith(("//", "/*", "*")):
            continue
        definition = re.match(r"^\s*(?:export\s+)?(?:async\s+)?(?:function\s+|const\s+)([\w$]+)", text)
        if definition:
            owner = definition[1] if definition[1] in handlers or needle.search(definition[1]) else None
        if owner:
            for method in re.finditer(
                r"\b([\w$]*(?:api|client|service))\.([\w$]+)\s*\(", text, re.IGNORECASE
            ):
                client_methods.add(method[2])
                add("client_call", i, owner=owner, callee=method[1] + "." + method[2])
        if text.startswith("}"):
            owner = None
        request = re.search(
            r"""\.(get|post|put|patch|delete)(?:<[^>]{1,120}>)?\s*\(\s*['"`](/[^'"`\s]{1,180})['"`]""", text
        )
        if request:
            wrapper = re.match(r"^\s*([\w$]+)\s*:", text)
            requests.append(
                (add, i, wrapper[1] if wrapper else owner, request[1], request[2], bool(needle.search(text)))
            )


def workflow_terms(question, symbol=None):
    if not isinstance(question, str) or not re.search(
        r"全流程|完整流程|前后端|调用流程|争用|同一把锁|共享锁|端到端|\b(?:workflow|end.to.end|shared lock)\b",
        question,
        re.IGNORECASE,
    ):
        return []
    words = re.findall(r"(?<![a-zA-Z0-9_])[a-zA-Z][a-zA-Z_0-9]{2,79}", question)
    terms = [symbol.split(".")[-1]] if symbol else []
    terms.extend(
        w
        for w in words
        if w.lower()
        not in {
            "the",
            "workflow",
            "and",
            "end",
            "for",
            "how",
            "does",
            "from",
            "shared",
            "lock",
            "with",
            "show",
            "what",
            "are",
            "this",
        }
    )
    for cn, en in [
        ("上传", "upload"),
        ("下载", "download"),
        ("导入", "import"),
        ("导出", "export"),
        ("订单", "order"),
        ("支付", "payment"),
        ("登录", "login"),
        ("通知", "notify"),
        ("退款", "refund"),
        ("注册", "register"),
        ("审批", "approve"),
    ]:
        if cn in question:
            terms.extend((cn, en))
    if not terms:
        from .change_discovery import _intent, _terms

        weights = _terms(_intent(question[:2000]))
        terms = sorted(weights, key=weights.get, reverse=True)[:6]
    return list(dict.fromkeys(terms))[:10]


def _shared(call, name):
    leaf = name.rsplit(".", 1)[-1]
    if re.search(r"(?:^|[_.])lock(?:$|_)|Lock(?:$|[.A-Z])|_lock$", name) and "unlock" not in name.lower():
        for arg in [
            *call.args,
            *(
                kw.value
                for kw in call.keywords
                if kw.arg in ("name", "key", "feature", "lock_name", "lock_key")
            ),
        ]:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                yield "lock_argument", arg
                break
    for kw in call.keywords:
        if (
            kw.arg in ("task_type", "job_type", "event_type")
            and isinstance(kw.value, ast.Constant)
            and isinstance(kw.value.value, str)
        ):
            creation = leaf.endswith(("Task", "Job", "Event")) or leaf.startswith(
                ("create", "enqueue", "submit", "add_")
            )
            yield ("creation_candidate" if creation else "type_argument"), kw.value


def workflow(
    engine,
    question,
    terms,
    paths=(),
    *,
    seconds=5,
    max_chars=12000,
    packet=None,
    discovery=None,
    targets=(),
    broad=True,
):
    from .change_discovery import _dotted, _route
    from .investigation import Associations

    start = time.monotonic()
    end = start + seconds
    ws = engine.workspace
    scan = {"entries_seen": 0, "unreadable_entries": 0, "stopped_reason": None}
    selected = []
    for path in paths:
        relative, file = _scope(ws, path)
        if not eligible(relative) or not file.is_file():
            raise ValueError("Expected an eligible source file")
        selected.append(relative)
    needle = re.compile("|".join(map(re.escape, terms)), re.IGNORECASE)
    if packet is None:
        packet = SourcePacket(ws, max_chars=0)
        until = start + seconds * 0.45
        entries = (e for e in _paths(ws, ws.root, until, scan) if eligible(e[0]))
        first = search(
            ws, entries, dict.fromkeys(terms, 1), until, scan, inventory=packet.inventory, limit=100
        )
    else:
        scan.update(discovery["scan"])
        first = [(p, 0) for p, text in packet.texts.items() if needle.search(p) or needle.search(text)]
    inventory = packet.inventory
    for p in packet.files:
        inventory.setdefault(p, 0)
    relations = Associations(targets, question, end, inventory)
    groups = defaultdict(list)
    versions, keys, models, methods = {}, set(), set(), set()
    shared, routes, requests, client_methods = [], [], [], set()
    classes = []
    scanned = set()
    seen = set()

    def inspect(path, expanding):
        if path in scanned:
            return
        if len(scanned) >= 200 or (
            path not in packet.files and scan.get("bytes", 0) + inventory.get(path, 0) > 12_000_000
        ):
            scan["stopped_reason"] = "analysis_file_budget"
            return
        if path not in packet.files:
            scan["bytes"] = scan.get("bytes", 0) + inventory.get(path, 0)
        try:
            digest, lines = packet.read(path)
        except (OSError, ValueError, PolicyError):
            scan["unreadable_entries"] += 1
            return
        scanned.add(path)
        versions[path] = digest

        def add(kind, line, **attrs):
            key = (kind, path, line, attrs.get("value"), attrs.get("column"))
            if key in seen or len(groups[kind]) >= 1000:
                if len(groups[kind]) >= 1000:
                    scan["stopped_reason"] = "match_budget"
                return
            seen.add(key)
            groups[kind].append(dict(file_path=path, line=line, text=lines[line - 1].strip()[:180], **attrs))

        if path.endswith(CLIENT_EXTENSIONS):
            _client_sites(lines, needle, add, client_methods, requests)
            return
        if not path.endswith(".py"):
            for line, text in enumerate(lines, 1):
                if needle.search(text) and not text.strip().startswith(("//", "/*", "*")):
                    add("text", line)
            return
        try:
            tree = packet.python_tree(path)
        except (ValueError, RecursionError, SyntaxError):
            scan["parse_errors"] = scan.get("parse_errors", 0) + 1
            for line, text in enumerate(lines, 1):
                if needle.search(text) or any(k in text for k in keys):
                    add("text", line)
            return
        relevant = set()
        relations.record(path, tree, add)
        for fn in ast.walk(tree):
            if isinstance(fn, ast.ClassDef):
                classes.append((path, fn.name, fn.lineno, lines[fn.lineno - 1].strip()[:180]))
            if not isinstance(fn, (ast.AsyncFunctionDef, ast.FunctionDef)):
                continue
            route = _route(fn, {})
            matched = (
                (path, relations.qualified.get(fn)) in targets
                or fn.name in methods
                or (broad and (needle.search(fn.name) or (route and needle.search(route[1]))))
            )
            if route:
                dec = next(
                    d
                    for d in fn.decorator_list
                    if isinstance(d, ast.Call) and d.args and getattr(d.args[0], "value", None) == route[1]
                )
                matched = matched or (
                    broad
                    and not expanding
                    and re.search(r"/(?:confirm|complete|parts?|init|import)(?:/|$)", route[1])
                )
                routes.append((add, dec.lineno, fn.name, route[0], route[1], bool(matched)))
            if matched or (
                broad
                and not expanding
                and (needle.search(path) or path in selected)
                and re.search(r"(?:init|save|complete|confirm|merge|assemble|part)", fn.name, re.IGNORECASE)
            ):
                qualified = relations.qualified.get(fn, fn.name)
                relevant.add(qualified)
                add("implementation", fn.lineno, symbol=qualified, end_line=fn.end_lineno)
                if not expanding:
                    models.update(
                        n.id
                        for statement in fn.body
                        for n in ast.walk(statement)
                        if isinstance(n, ast.Name)
                        and isinstance(n.ctx, ast.Load)
                        and n.id[:1].isupper()
                        and n.id not in relations.stdlib[path]
                        and not n.id.isupper()
                        and not n.id.endswith(("Exception", "Error"))
                    )
        for call, owner, branches in call_sites(tree):
            name = _dotted(call.func)
            if not name:
                continue
            leaf = name.split(".")[-1]
            linked = owner in relevant or (broad and needle.search(name))
            if linked and not expanding:
                if leaf in ("delay", "apply_async", "enqueue") and "." in name:
                    methods.add(name.split(".")[0])
                if (
                    "." in name
                    and len(leaf) > 5
                    and "_" in leaf
                    and name.split(".")[0] not in relations.stdlib[path]
                ):
                    methods.add(leaf)
                if (
                    needle.search(name)
                    or leaf in methods
                    or name.split(".")[0] in models
                    or leaf in ("apply_async", "delay", "enqueue", "write_bytes", "write_text")
                ):
                    add("call", call.lineno, owner=owner, callee=name)
            for kind, arg in _shared(call, name):
                if not 1 <= len(arg.value) <= 120:
                    continue
                if linked and not expanding:
                    keys.add(arg.value)
                conditions = [
                    {"line": i, "branch": arm, "text": lines[i - 1].strip()[:140]} for i, arm in branches[-3:]
                ]
                shared.append(
                    (
                        add,
                        kind,
                        arg.lineno,
                        arg.col_offset,
                        name,
                        owner,
                        arg.value,
                        conditions,
                        call.lineno,
                        path,
                    )
                )

    for path in dict.fromkeys([*(p for p, _ in targets), *selected, *(p for p, _ in first)]):
        if time.monotonic() >= start + seconds * 0.72:
            scan["stopped_reason"] = "analysis_budget"
            break
        inspect(path, False)
    relations.trace(inspect, scan)
    related = relations.expand(scan)
    keys.update(relations.resources)
    neighbors = (
        sorted(keys)[:64]
        + sorted(client_methods)[:16]
        + sorted(models)[:32]
        + sorted(methods)[:16]
        + sorted(related)[:32]
    )
    if set(neighbors) != keys | client_methods | models | methods | related:
        scan["stopped_reason"] = scan["stopped_reason"] or "related_term_budget"
    if neighbors:
        follow = {"unreadable_entries": 0, "stopped_reason": None}
        scan["related_search"] = follow
        hits = getattr(packet, "hits", None)
        # A first-pass file may itself contain several uses of a newly discovered key.
        # Include it in the same literal group without a second disk read or AST parse.
        if hits is not None:
            for p, digest in versions.items():
                if time.monotonic() >= start + seconds * 0.90:
                    hits.incomplete = True
                    break
                hits.observe(p, packet.texts[p], digest, neighbors, start + seconds * 0.90)
        candidates = search(
            ws,
            (
                (p, n)
                for p, n in inventory.items()
                if p not in scanned
                and (p.endswith(".py") or (client_methods and p.endswith(CLIENT_EXTENSIONS)))
            ),
            {
                name: 10 if name in keys else 5 if name in client_methods or name in related else 1
                for name in neighbors
            },
            start + seconds * 0.91,
            follow,
            limit=100,
            cached=packet,
            evidence=hits,
        )
        if follow["stopped_reason"] or follow["unreadable_entries"] or follow.get("oversize"):
            scan["stopped_reason"] = scan["stopped_reason"] or "related_search_partial"
        for path, _ in candidates:
            if time.monotonic() >= end:
                scan["stopped_reason"] = "time_budget"
                break
            inspect(path, True)
    relations.finish(scan)
    # Resolve after both passes: a consumer can sort before the file that supplies the key.
    for emit, kind, line, column, name, owner, value, conditions, call_line, path in shared:
        if value in keys:
            emit(
                kind,
                line,
                column=column,
                callee=name,
                owner=owner,
                value=value,
                conditions=conditions,
                call_line=call_line,
                at_target=(path, owner) in relations.targets,
            )
    urls = set()
    for emit, line, wrapper, method, url, matched in requests:
        if matched or wrapper in client_methods:
            emit("client_request", line, symbol=wrapper, method=method, route=url)
            urls.add((method, url.split("?")[0].rstrip("/")))
    for emit, line, name, method, route, matched in routes:
        matches = sorted(
            url
            for verb, url in urls
            if verb == method and route.strip("/") and url.endswith("/" + route.strip("/"))
        )
        if matches or matched:
            emit("route", line, symbol=name, method=method, route=route, client_suffix_candidates=matches[:3])
    for path, name, line, text in classes:
        if name in models or needle.search(name):
            groups["class"].append({"file_path": path, "line": line, "text": text, "symbol": name})
    return _report(
        engine, groups, versions, scan, question, max_chars, start, (discovery or {}).get("sources", {})
    )


def _report(engine, groups, versions, scan, question, budget, start, prior):
    import hashlib
    import json

    labels = {
        "lock_argument": "锁实参",
        "creation_candidate": "任务创建候选",
        "type_argument": "类型参数",
        "route": "后端路由",
        "caller": "调用方候选",
        "field_read": "同名字段读取",
        "field_write": "同名字段写入",
        "task_consumer": "任务分支候选",
        "test": "测试调用",
        "reuse": "复用候选",
        "guard": "条件分支",
        "cleanup": "异常及清理路径",
        "transaction": "事务边界",
        "dependency": "依赖实现候选",
        "client_call": "前端调用候选",
        "client_request": "前端请求候选",
        "implementation": "实现候选",
        "client": "前端文本",
        "class": "类定义",
        "call": "调用",
        "unresolved_call": "同名调用（未确认绑定）",
        "unresolved_dependency": "同名定义（未确认依赖）",
        "text": "文本",
    }
    ws = engine.workspace
    shown, sources = defaultdict(list), {}
    remaining = []
    retention = 512_000
    # Show one hit per file before expanding a noisy file. Round-robin across roles.
    for rows in groups.values():
        counts = defaultdict(int)

        def cycle(row, counts=counts):
            counts[row["file_path"]] += 1
            return counts[row["file_path"]]

        rows.sort(key=cycle)
    for offset in range(max(map(len, groups.values()), default=0)):
        for kind in labels:
            if offset >= len(groups.get(kind, ())):
                continue
            row = groups[kind][offset]
            encoded = json.dumps(row, ensure_ascii=False)
            cost = len(encoded)
            if cost > budget:
                size = len(encoded.encode('utf8'))
                if size <= retention and len(remaining) < 2000:
                    remaining.append((kind, row))
                    retention -= size
                continue
            path, line = row["file_path"], row["line"]
            digest = versions[path]
            source_id = "S" + hashlib.sha256(f"{path}:{line}:{digest}".encode()).hexdigest()[:16]
            source_id = next(
                (
                    key
                    for key, s in prior.items()
                    if s["file_path"] == path
                    and s["line"] <= line <= s["end_line"]
                    and s["file_hash"] == digest
                ),
                source_id,
            )
            budget -= cost
            sources[source_id] = {
                "file_path": path,
                "line": line,
                "end_line": line,
                "file_hash": digest,
                "text": row["text"],
                "role": kind,
            }
            shown[kind].append(dict(source_id=source_id, **{k: v for k, v in row.items() if k != "text"}))
    try:
        expected = {s["file_path"]: s["file_hash"] for s in prior.values()}
        expected.update((s["file_path"], s["file_hash"]) for s in sources.values())
        if any(ws.hash_file(path, allow_missing=True) != digest for path, digest in expected.items()):
            return fail("SOURCE_CHANGED", "Workflow evidence changed during search.")
    except (OSError, PolicyError):
        return fail("SOURCE_CHANGED", "Workflow source became unavailable.")
    counts = {k: len(v) for k, v in groups.items()}
    scan["files_analyzed"] = len(versions)
    scan["files_read"] = max(scan.get("files_read", 0), len(versions))
    stats = summary(scan, sum(counts.values()), sum(map(len, shown.values())))
    if stats['omitted_observed']:
        stats['unavailable_relations'] = stats['omitted_observed'] - len(remaining)
        if remaining:
            token = engine.issue_continuation_token({
                'requirement':question, 'rows':remaining, 'versions':versions, 'anchors':expected,
            }, prefix='facts1.')
            stats['next_relations'] = _next_relations(token, question, 0)
    locations = shown.get("implementation", []) or shown.get("route", [])
    answer = ["静态检索，仅列出观察到的源码位置；不证明运行顺序、实际锁争用或任务已执行。"]
    if not shown:
        answer.append("当前范围未获得可展示的流程证据。请指定入口文件或函数继续查找。")
    for row in shown.get("creation_candidate", []):
        if row.get("owner") and re.search("confirm|finalize|commit", row["owner"], re.IGNORECASE):
            answer.append(
                f"确认阶段 {row['owner']} 内有 {row['value']} 创建候选 [{row['source_id']}:{row['line']}]；不能由此前阶段未见创建推断确认后也不创建。"
            )
    for kind, rows in shown.items():
        examples = []
        for row in rows[:5]:
            name = row.get("value") or row.get("route") or row.get("symbol") or row.get("callee") or ""
            examples.append(f"{row.get('owner') or ''} {name} [{row['file_path']}:{row['line']}]")
        answer.append(f"{labels[kind]}（展示 {len(rows)}/{counts[kind]}）：" + "；".join(examples))
    witnesses, meta = provenance_bundle(sources)
    from .change_discovery import _intent

    clauses = _intent(question[:2000])
    for part in clauses:
        if part["hint"] == "change":
            part["hint"] = "investigate"
    return ok(
        dict(
            query_mode="workflow",
            status="partial" if stats["truncated_by"] or not shown else "candidates",
            intent={"requirement": question, "kind": "investigate", "clauses": clauses},
            answer="\n".join(answer),
            before_edit={
                "inspect_first": locations[:3],
                "incomplete": bool(stats["truncated_by"] or not locations),
                "review_role": "navigation_only",
            },
            groups=shown,
            observed_by_kind=counts,
            locations=locations,
            scan=scan,
            sources=sources,
            impact=shown.get("lock_argument", []) + shown.get("creation_candidate", []),
            tests_run=False,
            model_calls=0,
            elapsed_ms=round((time.monotonic() - start) * 1000, 2),
            **stats,
        ),
        witnesses,
        provenance_meta=meta,
    )


def _next_relations(key, question, offset):
    return {'tool':'investigate_change_packet', 'arguments':{'requirement':question, 'cursor':f'{key}:{offset}'}}


def relation_page(engine, requirement, cursor):
    key, _, raw = cursor.partition(':')
    state = engine.get_continuation_token(key) if key.startswith('facts1.') else None
    if (not state or state['requirement'] != requirement or not raw.isdecimal() or len(raw)>4
            or int(raw) >= len(state['rows']) or int(raw) % 24):
        return fail('INVALID_ARGUMENT','Use next_relations.arguments of the same investigation.')
    start = int(raw)
    rows = state['rows'][start:start+24]
    hashes = {r['file_path']:state['versions'][r['file_path']] for _,r in rows}
    try:
        changed = any(engine.workspace.hash_file(p, allow_missing=True) != digest
                      for p,digest in (state['anchors'] | hashes).items())
    except (OSError,PolicyError):
        changed = True
    if changed:
        return fail('SOURCE_CHANGED','Evidence changed. Restart investigation.')
    groups = defaultdict(list)
    for kind,row in rows:
        groups[kind].append(row)
    end = start + len(rows)
    data = dict(query_mode='relation_page',groups=groups,offset=start,returned=len(rows),
                file_hashes=hashes,remaining=len(state['rows'])-end,exhaustive=False)
    if data['remaining']:
        data['next_relations'] = _next_relations(key, requirement, end)
    witnesses, meta = provenance_bundle(groups)
    return ok(data, witnesses, provenance_meta=meta)

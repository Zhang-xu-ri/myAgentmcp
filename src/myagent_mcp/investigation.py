"""Plan one bounded source investigation. No model, project imports or test execution."""

import ast
import re
import sys
import time
from collections import defaultdict, deque

from myagent.path_classification import is_test_path

from .change_discovery import _dotted, _local_nodes, discover_change
from .code_context import SourcePacket
from .guards import StaleIndexError
from .python_binding_dependencies import _bound
from .search_hits import SearchHits
from .source_focus import _modules, local_imports
from .workflow_search import _shared, workflow, workflow_terms


def task_kind(text):
    for kind, pattern in [
        ("repair", r"修复|排查|故障|\b(?:fix|bug|debug)\b"),
        ("addition", r"新增|增加|添加|\b(?:add|implement)\b"),
        ("change", r"优化|修改|调整|重构|\b(?:optimize|change|refactor)\b"),
    ]:
        if re.search(pattern, text, re.IGNORECASE):
            return kind
    return "investigate"


class Associations:
    """Request-local worklist: target body -> resource/name -> candidate readers and consumers."""

    def __init__(self, targets, question, deadline, inventory):
        self.targets = set(targets)
        self.roots = set(targets)
        self.inventory = inventory
        self.defs = defaultdict(list)
        self.bindings = {}
        self.module_paths = {}
        self.shadowed = {}
        self.local = {}
        self.qualified = {}
        self.outer = {}
        self.stdlib = {}
        self.local_modules = {segment.removesuffix(".py") for p in inventory for segment in p.split("/")}
        self.resources = set()
        self.deadline = deadline
        self.names = {name.split(".")[-1] for _, name in targets}
        self.functions = []
        self.fields = set()
        self.dependencies = set()
        self.jobs = set()
        self.batch = bool(
            re.search(r"批量|耗时|性能|优化|\b(?:batch|bulk|optimize)\b", question, re.IGNORECASE)
        )
        self.related = set()

    def record(self, path, tree, emit):
        bindings = defaultdict(list)
        for stmt in tree.body:
            for key in _bound(stmt):
                bindings[key].append(stmt)
        for node in _local_nodes(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                bindings[node.id].append(node)
        self.bindings[path] = bindings
        external = self.stdlib[path] = set()
        for stmt in tree.body:
            if not isinstance(stmt, (ast.Import, ast.ImportFrom)) or getattr(stmt, "level", 0):
                continue
            for alias in stmt.names:
                module = (stmt.module if isinstance(stmt, ast.ImportFrom) else alias.name).split(".")[0]
                key = alias.asname or alias.name.split(".")[0]
                if (
                    module in sys.stdlib_module_names
                    and module not in self.local_modules
                    and len(bindings[key]) == 1
                    and "*" not in bindings
                ):
                    external.add(key)
        pending = [(n, "", None) for n in reversed(tree.body)]
        while pending:
            node, prefix, outer = pending.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = prefix + node.name
                if not isinstance(node, ast.ClassDef):
                    self.qualified[node] = name
                    if any(isinstance(stmt, (ast.Import, ast.ImportFrom)) for stmt in node.body):
                        self.local[node] = local_imports(node)
                    self.outer[node] = outer
                    self.defs[path, name].append((node, emit))
                    self.functions.append((path, node, emit))
                    outer = node
                prefix = name + "."
            for _, field in ast.iter_fields(node):
                if isinstance(field, list):
                    pending.extend(
                        (n, prefix, outer)
                        for n in reversed(field)
                        if isinstance(n, (ast.stmt, ast.ExceptHandler, ast.match_case))
                    )

    def shadow(self, fn, head):
        while fn is not None:
            if fn not in self.shadowed:
                self.shadowed[fn] = {key for node in ast.walk(fn) for key in _bound(node) if node is not fn}
            if head in self.shadowed[fn]:
                return True
            fn = self.outer[fn]
        return False

    def resolve(self, path, fn, name, line):
        """Match static module bindings only, never infer the type of an arbitrary receiver."""
        head, _, suffix = name.partition(".")
        if not head:
            return None
        stmt = self.local.get(fn, {}).get(head)
        if stmt is not None:
            if stmt.end_lineno >= line:
                return None
        else:
            if self.shadow(fn, head) or "*" in self.bindings[path]:
                return None
            options = self.bindings[path].get(head, [])
            if len(options) != 1:
                return None
            stmt = options[0]
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return path, name
        if isinstance(stmt, ast.ImportFrom) and stmt.module:
            alias = next(a for a in stmt.names if (a.asname or a.name) == head)
            symbol = alias.name + ("." + suffix if suffix else "")
        elif isinstance(stmt, ast.Import) and suffix:
            alias = next(a for a in stmt.names if (a.asname or a.name.split(".")[0]) == head)
            if not alias.asname and not name.startswith(alias.name + "."):
                return None
            symbol = suffix if alias.asname else name[len(alias.name) + 1 :]
            stmt = ast.ImportFrom(module=alias.name, level=0)
        else:
            return None
        module = (path if stmt.level else "", stmt.level, stmt.module)
        if module not in self.module_paths:
            self.module_paths[module] = _modules(path, stmt, self.inventory)
        paths = self.module_paths[module]
        if len(paths) == 1:
            return paths[0], symbol

    def trace(self, inspect, scan):
        """Load a bounded set of directly bound callees before the shared-resource search."""
        queue = deque((key, 0) for key in sorted(self.roots))
        seen = set(self.roots)
        while queue:
            (path, name), depth = queue.popleft()
            if time.monotonic() >= self.deadline:
                scan["stopped_reason"] = "analysis_budget"
                break
            if len(self.defs[path, name]) != 1:
                continue
            fn, emit = self.defs[path, name][0]
            for node in _local_nodes(fn):
                if not isinstance(node, ast.Call):
                    continue
                callee = _dotted(node.func)
                head = callee.split(".")[0]
                if head not in self.bindings[path] and head not in self.local.get(fn, {}):
                    continue
                key = self.resolve(path, fn, callee, node.lineno)
                if not key or key in seen or is_test_path(key[0]):
                    continue
                if depth >= 2 or len(seen) - len(self.roots) >= 12 or time.monotonic() >= self.deadline:
                    scan["dependency_truncated"] = True
                    continue
                seen.add(key)
                inspect(key[0], True)
                if len(self.defs[key]) != 1:
                    continue
                child, show = self.defs[key][0]
                self.targets.add(key)
                emit("call", node.lineno, owner=name, callee=callee, column=node.col_offset)
                show("dependency", child.lineno, symbol=key[1], via=name, depth=depth + 1)
                queue.append((key, depth + 1))

    def expand(self, scan):
        for path, fn, emit in self.functions:
            if (path, self.qualified[fn]) not in self.targets:
                continue
            for node in _local_nodes(fn):
                if time.monotonic() >= self.deadline:
                    scan["stopped_reason"] = "analysis_budget"
                    return set()
                if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                    self.fields.add(node.attr)
                elif isinstance(node, ast.If):
                    emit(
                        "guard",
                        node.lineno,
                        owner=self.qualified[fn],
                        early_exit=isinstance(node.body[-1], (ast.Return, ast.Raise)),
                    )
                elif isinstance(node, ast.Try) and node.finalbody:
                    emit("cleanup", node.finalbody[0].lineno, owner=fn.name, basis="finally_body")
                elif isinstance(node, (ast.With, ast.AsyncWith)):
                    for item in node.items:
                        ctx = item.context_expr
                        if isinstance(ctx, ast.Call):
                            name = _dotted(ctx.func)
                            if name.endswith(("atomic", "transaction", "begin")):
                                emit("transaction", ctx.lineno, owner=fn.name, callee=name)
                            for k, arg in _shared(ctx, name):
                                if k == "lock_argument":
                                    emit(
                                        "cleanup",
                                        ctx.lineno,
                                        owner=self.qualified[fn],
                                        value=arg.value,
                                        basis="lock_context_manager",
                                    )
                elif isinstance(node, ast.Call):
                    name = _dotted(node.func)
                    for kind, arg in _shared(node, name):
                        if not 1 <= len(arg.value) <= 120:
                            continue
                        self.resources.add(arg.value)
                        if kind == "creation_candidate":
                            self.jobs.add(arg.value)
                    leaf = name.split(".")[-1]
                    head = name.split(".")[0]
                    if head in self.stdlib[path] and not self.shadow(fn, head):
                        continue
                    if leaf and ("." in name or "_" in leaf) and len(leaf) > 3:
                        self.dependencies.add(leaf)
        self.related = self.fields | self.names | self.dependencies
        if self.batch and self.dependencies:
            self.related.update(("bulk_", "batch_", "_batch", "_many"))
        return self.related

    def finish(self, scan):
        if not self.targets:
            return
        for path, fn, emit in self.functions:
            target = (path, self.qualified[fn]) in self.targets
            if time.monotonic() >= self.deadline:
                scan["stopped_reason"] = "analysis_budget"
                break
            test = is_test_path(path)
            if not target and not test:
                if fn.name in self.dependencies:
                    emit("unresolved_dependency", fn.lineno, symbol=self.qualified[fn])
                if self.batch and re.search(r"(^|_)(batch|bulk|many)(_|$)", fn.name):
                    stem = set(fn.name.split("_")) - {"batch", "bulk", "many", "get", "find", "by", "all", ""}
                    if any(stem.intersection(name.split("_")) for name in self.names | self.dependencies):
                        emit("reuse", fn.lineno, symbol=fn.name)
            for node in _local_nodes(fn):
                if isinstance(node, ast.Call):
                    name = _dotted(node.func)
                    if target or not name:
                        continue
                    leaf_match = name.split(".")[-1] in self.names
                    if not leaf_match and not isinstance(node.func, ast.Name):
                        continue
                    if (
                        not leaf_match
                        and name not in self.bindings[path]
                        and name not in self.local.get(fn, {})
                    ):
                        continue
                    bound = self.resolve(path, fn, name, node.lineno)
                    linked = bound in self.roots and len(self.defs[bound]) == 1
                    if leaf_match or linked:
                        owner = self.qualified[fn]
                        test_entry = test and self.outer[fn] is None and fn.name.startswith("test")
                        emit(
                            ("test" if test else "caller") if linked else "unresolved_call",
                            node.lineno,
                            owner=owner,
                            callee=name,
                            column=node.col_offset,
                            binding="static" if linked else "unresolved",
                            **(
                                {"test_selector": path + "::" + owner.replace(".", "::")}
                                if test_entry and linked
                                else {}
                            ),
                            positional=len(node.args),
                            keywords=[k.arg for k in node.keywords][:8],
                        )
                elif isinstance(node, ast.Attribute) and node.attr in self.fields and not test:
                    emit(
                        "field_write" if isinstance(node.ctx, ast.Store) else "field_read",
                        node.lineno,
                        owner=fn.name,
                        symbol=_dotted(node) or node.attr,
                        binding_verified=False,
                    )
                elif (
                    self.jobs
                    and isinstance(node, ast.Compare)
                    and not test
                    and len(node.ops) == 1
                    and isinstance(node.ops[0], ast.Eq)
                ):
                    parts = [node.left, *node.comparators]
                    if any(
                        _dotted(x).split(".")[-1] in ("task_type", "event_type", "job_type") for x in parts
                    ):
                        for part in parts:
                            if isinstance(part, ast.Constant) and part.value in self.jobs:
                                emit(
                                    "task_consumer",
                                    node.lineno,
                                    owner=fn.name,
                                    value=part.value,
                                    basis="type_comparison",
                                )


def review(data, kind):
    groups = data.get("groups", {})
    plan = data["before_edit"]
    checks = {}
    missing = {}
    request = data["intent"]["requirement"]

    def check(name, rows):
        checks[name] = list(dict.fromkeys(r["source_id"] for r in rows))[:6]

    check("location", data["locations"] if not plan.get("needs_location") else [])
    if kind != "investigate" or re.search(r"测试|回归|\btests?\b", request, re.IGNORECASE):
        check(
            "regression_tests",
            [r for r in data["baseline_candidates"] if r["kind"] != "route_text_match"]
            + [r for r in groups.get("test", []) if r.get("test_selector")],
        )
    if groups.get("lock_argument"):
        check("lock_sites", groups["lock_argument"])
        managed = [r for r in groups.get("cleanup", []) if r.get("basis") == "lock_context_manager"]
        check("lock_cleanup", managed)
        for row in groups["lock_argument"]:
            if row.get("at_target") and not any(
                r["file_path"] == row["file_path"]
                and r["owner"] == row["owner"]
                and r["line"] == row.get("call_line")
                and r["value"] == row["value"]
                for r in managed
            ):
                missing.setdefault("lock_cleanup", []).append(row["value"])
    if groups.get("creation_candidate"):
        check("task_creation", groups["creation_candidate"])
        check("task_dispatch", groups.get("task_consumer", []))
        pending = {r["value"] for r in groups["creation_candidate"]} - {
            r["value"] for r in groups.get("task_consumer", [])
        }
        if pending:
            missing["task_dispatch"] = sorted(pending)
    if groups.get("field_write"):
        check("state_writes", groups["field_write"])
        check("state_readers", groups.get("field_read", []))
        fields = {r["symbol"].split(".")[-1] for r in groups["field_write"]}
        fields.difference_update(r["symbol"].split(".")[-1] for r in groups.get("field_read", []))
        if fields:
            missing["state_readers"] = sorted(fields)
    for key in ("caller", "guard", "transaction", "dependency", "reuse", "client_request"):
        if groups.get(key):
            check(key, groups[key])
    for pattern, key in [
        (r"并发锁|共享锁|互斥|加锁|\blocks?\b", "lock_sites"),
        (r"批量|\b(?:bulk|batch)\b", "reuse"),
        (r"事务|\btransactions?\b", "transaction"),
        (r"任务创建|切片任务|创建任务|\b(?:enqueue|task creation)\b", "task_creation"),
        (r"上游|调用方|谁调用|\bcallers?\b", "caller"),
        (r"前后端|前端请求", "client_request"),
    ]:
        if re.search(pattern, request, re.IGNORECASE):
            checks.setdefault(key, [])
    if re.search(r"幂等|重复执行|\bidempoten\w*", request, re.IGNORECASE):
        check("early_exit_candidates", [r for r in groups.get("guard", []) if r.get("early_exit")])
        # A static early exit does not demonstrate the result of replaying an operation.
        checks["idempotency"] = []
    shared = [
        r["source_id"]
        for k in ("lock_argument", "creation_candidate", "task_consumer", "field_read", "field_write")
        for r in groups.get(k, [])
        if not r.get("at_target")
    ]
    if shared:
        plan["review_shared_resources"] = list(dict.fromkeys(shared))[:16]
    if groups.get("reuse"):
        plan["compare_not_edit"] = list(dict.fromkeys(plan.get("compare_not_edit", []) + checks["reuse"]))
    if groups.get("test") and not plan.get("review_tests"):
        plan["inspect_test_candidates"] = [r["source_id"] for r in groups["test"][:5]]
    gaps = list(dict.fromkeys([name for name, ids in checks.items() if not ids] + list(missing)))
    if kind != "investigate" and data["locations"] and data["locations"][0]["kind"] == "extension_reference":
        plan["reference_only"] = [data["locations"][0]["source_id"]]
        if not plan.get("extension_candidate"):
            gaps.append("extension_site")
    if groups.get("client_request"):
        paths = {r["route"].split("?")[0].rstrip("/") for r in groups["client_request"]}
        unmatched = paths - {
            url for r in groups.get("route", []) for url in r.get("client_suffix_candidates", [])
        }
        if unmatched:
            gaps.append("client_routes")
            missing["client_routes"] = sorted(unmatched)
    if plan.get("incomplete") and not gaps:
        gaps.append("source_context")
    if (
        data.get("status") == "partial"
        or data.get("truncated_by")
        or data.get("discovery", {}).get("retention_limited")
    ):
        gaps.append("coverage")
    data["investigation"] = {
        "task": kind,
        "evidence": checks,
        "unresolved": gaps,
        "missing_values": missing,
        "requires_confirmation": [
            name
            for key, name in [
                ("field_read", "same_object_identity"),
                ("task_consumer", "actual_task_execution"),
                ("lock_argument", "runtime_lock_scope"),
                ("unresolved_call", "receiver_or_import_binding"),
            ]
            if groups.get(key)
        ],
        "exhaustive": False,
        "scope": "Static candidates only. Empty checks are unknown, never proof of absence.",
    }
    if not plan.get("needs_location") or any(k not in ("implementation", "call") for k in groups):
        plan["incomplete"] = bool(plan.get("incomplete") or gaps)


def investigate(engine, requirement, paths, symbols, max_chars, max_related, deadline, full):
    packet = SourcePacket(engine.workspace, max_chars=max_chars)
    kind = task_kind(requirement)
    terms = workflow_terms(requirement, symbols[0] if symbols else None) if max_related and full else []
    if max_related and full:
        packet.hits = SearchHits()
    data = discover_change(
        engine.workspace,
        requirement,
        max_chars,
        max_related,
        deadline,
        runtime=getattr(getattr(engine, "index", None), "tree_sitter", None),
        paths=paths,
        symbols=symbols,
        packet=packet,
        search_terms=terms,
    )
    if not hasattr(packet, "hits") or data.get("completion_site"):
        return data
    targets = []
    if data.get("next_read") and data["locations"][0]["kind"] != "extension_reference":
        anchor = data["next_read"]["arguments"]
        targets.append((anchor["path"], anchor["symbol"]))
    elif data.get("top_score_ties", 0) > 1:
        for loc in data["locations"][: max_related + 1]:
            if loc.get("symbol"):
                targets.append((data["sources"][loc["source_id"]]["file_path"], loc["symbol"]))
    targets = list(dict.fromkeys(targets))[: max_related + 1]
    if terms or targets:
        remaining = deadline - time.monotonic()
        chars = max_chars - sum(len(s["text"]) for s in data["sources"].values())
        if remaining > 0 and chars > 0:
            result = workflow(
                engine,
                requirement,
                terms or [targets[0][1].split(".")[-1]],
                paths,
                seconds=remaining,
                max_chars=chars,
                packet=packet,
                discovery=data,
                targets=targets,
                broad=bool(terms),
            )
            if result["error"]:
                raise StaleIndexError("Workflow sources changed", {})
            extra = result["data"]
            for key, source in extra["sources"].items():
                data["sources"].setdefault(key, source)
            for field in (
                "groups",
                "observed_by_kind",
                "answer",
                "scan_complete",
                "truncated_by",
                "scan",
                "observed_matches",
                "returned",
                "omitted_observed",
            ):
                data[field] = extra[field]
            for field in ('next_relations', 'unavailable_relations'):
                if field in extra:
                    data[field] = extra[field]
            data["scan"]["files_read"] = len(packet.files)
            data["query_mode"] = "workflow" if terms else "change"
            if not data["locations"] and extra["locations"]:
                data["status"] = "ambiguous" if len(extra["locations"]) > 1 else "candidates"
                data["before_edit"]["inspect_candidates"] = [
                    row["source_id"] for row in extra["locations"][:5]
                ]
            if extra["truncated_by"]:
                data["status"] = "partial"
        else:
            data["status"] = "partial"
            data["truncated_by"] = ["analysis_budget"]
    packet.hits.attach(engine, data, requirement, max_chars)
    scan = data["scan"]
    reasons = data.setdefault("truncated_by", [])
    for cause in (
        scan.get("stopped_reason"),
        *(
            key
            for key in (
                "parse_errors",
                "unreadable_entries",
                "oversize",
                "imports_truncated",
                "dependency_truncated",
                "text_truncated",
            )
            if scan.get(key)
        ),
    ):
        if cause and cause not in reasons:
            reasons.append(cause)
    if data.get("discovery", {}).get("retention_limited"):
        reasons.append("literal_budget")
    data["scan_complete"] = not any(reason != "result_limit" for reason in reasons)
    data["has_more"] = data.get("discovery", {}).get("has_more", False)
    if data["has_more"]:
        data["next"] = data["discovery"]["next"]
    if reasons and data["status"] != "ambiguous":
        data["status"] = "partial"
    review(data, kind)
    return data

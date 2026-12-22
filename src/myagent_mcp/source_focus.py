"""Rank current file contents before spending the AST and evidence budgets."""

import ast
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath

from myagent.errors import PolicyError
from myagent.path_classification import is_test_path
from myagent.processes import resolve_executable

from .code_context import MAX_FILE_BYTES
from .source_symbols import _paths, _scope, _screen_text


def _prefilter(ws, entries, words, deadline, scan):
    """Use fixed strings via stdin. Only probe already screened paths; never trust rg as a source witness."""
    rg = resolve_executable("rg", excluded_roots=(ws.root,))
    if not rg or not words or (os.name == "nt" and not rg.lower().endswith(".exe")):
        return entries
    patterns = "\n".join(k for k in words if k.strip() and "\n" not in k and "\r" not in k).encode()
    if not patterns:
        return entries
    candidates = []
    offset = 0
    while offset < len(entries):
        start = offset
        length = 0
        while offset < len(entries) and length < 24000:
            length += len(entries[offset][0].encode()) + 4
            offset += 1
        batch = entries[start:offset]
        if time.monotonic() >= deadline:
            scan["stopped_reason"] = "search_budget"
            break
        try:
            result = subprocess.run(
                [
                    rg,
                    "--no-config",
                    "--no-mmap",
                    "--files-with-matches",
                    "-0",
                    "-i",
                    "-F",
                    "-f",
                    "-",
                    "--",
                    *(p for p, _ in batch),
                ],
                cwd=ws.root,
                input=patterns,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=max(0.01, deadline - time.monotonic()),
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.TimeoutExpired):
            return candidates + entries[start:]
        if result.returncode not in (0, 1):
            return candidates + entries[start:]
        matched = {os.fsdecode(p).replace("\\", "/") for p in result.stdout.split(b"\0") if p}
        candidates.extend(e for e in batch if e[0] in matched or PurePosixPath(e[0]).stem.casefold() in words)
        scan["rg_files"] = offset
    return candidates


def literal_sites(packet, queries, deadline, *, limit=6):
    """Find actual identifier/field uses, not matches in qualified file names."""
    names = [q for q in queries if q and len(q) <= 120]
    if not names:
        return []
    pattern = re.compile(r"(?<![a-zA-Z0-9_$])(?:" + "|".join(map(re.escape, names)) + r")(?![a-zA-Z0-9_$])")
    found = []
    for path, (_, lines) in packet.files.items():
        if time.monotonic() >= deadline:
            break
        hits = []
        for i, line in enumerate(lines, 1):
            if len(line) > 4000 or line.lstrip().startswith(("#", "//")):
                continue
            match = pattern.search(line)
            if match:
                hits.append((i, match[0]))
            if len(hits) >= 16:
                break
        if not hits:
            continue
        bodies = []
        if path.endswith(".py"):
            try:
                tree = ast.parse(packet.texts[path])
                bodies = [
                    n
                    for n in ast.walk(tree)
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                ]
            except (SyntaxError, RecursionError, ValueError):
                pass
        for at, key in hits:
            owner = min(
                (n for n in bodies if n.lineno <= at <= n.end_lineno),
                key=lambda n: n.end_lineno - n.lineno,
                default=None,
            )
            start = max(1, at - 7)
            end = min(len(lines), at + 14)
            if owner:
                start = owner.lineno if at - owner.lineno <= 18 else start
                end = min(owner.end_lineno, at + 12)
            # Keep the actual line in view even in a large method.
            while start < at and sum(len(s) + 12 for s in lines[start - 1 : at]) > 1500:
                start += 1
            claim = packet.add(path, start, end, role="literal_use", max_chars=2800)
            src = next((s for s in packet.snippets if s["claim_id"] == claim), None)
            if not src or not src["line"] <= at <= src["end_line"]:
                continue
            item = {"source_id": claim, "line": at, "literal": key, "kind": "literal_use"}
            if owner:
                header = packet.add(path, owner.lineno, owner.lineno, role="enclosing_declaration")
                if header:
                    item.update(symbol=owner.name, heading_source_id=header)
            found.append(item)
            if len(found) >= limit:
                return found
    return found


def eligible(path):
    file = PurePosixPath(path)
    return (
        file.suffix
        in {
            ".py",
            ".ts",
            ".js",
            ".tsx",
            ".jsx",
            ".vue",
            ".go",
            ".rs",
            ".java",
            ".cs",
            ".php",
            ".cpp",
            ".c",
            ".h",
            ".rb",
        }
        and not file.name.startswith(".")
        and file.stem.casefold() not in {"settings", "secrets", "credentials"}
        and not {
            "migrations",
            "media",
            "static",
            "vendor",
            "fixtures",
            "logs",
            "node_modules",
            "settings",
            "secrets",
        }.intersection(s.casefold() for s in file.parts)
    )


def _field_sites(packet, path, queries, deadline, *, prefer_writes=False):
    """Rank writes and call arguments in a named file ahead of declarations and comments."""
    from .change_discovery import _dotted

    try:
        tree = ast.parse(packet.texts[path])
    except (SyntaxError, RecursionError, ValueError):
        return []
    names = set(queries)
    pending = [(tree, None, None, None, None)]
    hits = []
    inspect_until = time.monotonic() + max(0, deadline - time.monotonic()) * 0.85
    while pending and time.monotonic() < inspect_until:
        node, parent, owner, branch, stmt = pending.pop()
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            owner, branch = node, None
        if isinstance(node, ast.stmt):
            stmt = node
        if isinstance(node, ast.If):
            for label, body in [("else", node.orelse), ("then", node.body)]:
                pending.extend(
                    (child, node, owner, (node.test, label, branch), stmt) for child in reversed(body)
                )
            pending.append((node.test, node, owner, branch, stmt))
            continue
        pending.extend(
            (child, node, owner, branch, stmt) for child in reversed(list(ast.iter_child_nodes(node)))
        )
        key = None
        op = "read"
        if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
            if isinstance(node, ast.Name):
                key = node.id
            elif isinstance(node, ast.Attribute):
                qualified = _dotted(node)
                key = qualified if qualified in names else node.attr
            elif isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                key = node.slice.value
            if isinstance(parent, ast.Call) and parent.func is node:
                continue
            if isinstance(node.ctx, ast.Store):
                op = "declaration" if isinstance(parent, ast.AnnAssign) and parent.value is None else "write"
            elif isinstance(node.ctx, ast.Del):
                op = "delete"
        elif isinstance(node, ast.keyword):
            key, op = node.arg, "keyword_argument"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in names:
            if isinstance(parent, ast.Dict) and node in parent.keys:
                key, op = node.value, "dict_key"
            elif isinstance(parent, ast.Call) and node in parent.args:
                key, op = node.value, "literal_argument"
        if key in names and stmt:
            hits.append((node, owner, branch, stmt, key, op))

    hits.sort(
        key=lambda h: (
            not (h[1] and h[1].name in names),
            prefer_writes and h[5] != "write",
            h[5] in ("read", "declaration"),
            h[0].lineno,
        )
    )
    sites = []
    seen = set()
    for node, owner, branch, stmt, key, op in hits:
        if (node.lineno, key) in seen or time.monotonic() >= deadline:
            continue
        seen.add((node.lineno, key))
        start = max(owner.lineno if owner else 1, min(stmt.lineno, node.lineno - 4), node.lineno - 6)
        if branch and node.lineno - branch[0].lineno <= 6:
            start = min(start, branch[0].lineno)
        end = min(stmt.end_lineno, node.lineno + 9)
        claim = packet.add(path, start, end, role="field_use", max_chars=1600)
        source = next((s for s in packet.snippets if s["claim_id"] == claim), None)
        if not source or source["end_line"] < node.lineno:
            continue
        item = {"source_id": claim, "line": node.lineno, "literal": key, "kind": "field_use", "operation": op}
        if owner:
            header = packet.add(path, owner.lineno, owner.lineno, role="enclosing_declaration", max_chars=360)
            if header:
                item.update(symbol=owner.name, heading_source_id=header)
        conditions = []
        while branch and len(conditions) < 6 and time.monotonic() < deadline:
            test, arm, branch = branch
            witness = packet.add(
                path, test.lineno, test.end_lineno, role="enclosing_condition", max_chars=560
            )
            if witness and any(
                s["claim_id"] == witness and s["end_line"] >= test.end_lineno for s in packet.snippets
            ):
                conditions.append(
                    {
                        "condition_source_id": witness,
                        "condition_line": test.lineno,
                        "condition_end_line": test.end_lineno,
                        "branch": arm,
                    }
                )
            else:
                item["conditions_truncated"] = True
                break
        if conditions:
            item.update(conditions[0])
            item["enclosing_conditions"] = conditions[::-1]
        if branch:
            item["conditions_truncated"] = True
        if stmt.end_lineno <= source["end_line"] and stmt.lineno >= start:
            if op == "write" and isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                item["assignment_end_line"] = stmt.end_lineno
            calls = [
                {"line": c.lineno, "name": _dotted(c.func)}
                for c in ast.walk(stmt)
                if isinstance(c, ast.Call) and _dotted(c.func)
            ]
            if calls:
                item["statement_calls"] = calls[:4]
        sites.append(item)
        if len(sites) >= 6:
            break
    return sites


def _assignment_answer(sites, path, lines):
    """Cite the actual statement and enclosing branches, not inferred runtime reachability."""
    rows = []
    for site in sites:
        if not site.get("assignment_end_line") or site.get("conditions_truncated"):
            continue
        at = site["line"]
        code = " ".join(s.strip() for s in lines[at - 1 : site["assignment_end_line"]])
        parts = []
        for condition in site.get("enclosing_conditions", ()):
            start = condition["condition_line"]
            test = " ".join(s.strip() for s in lines[start - 1 : condition["condition_end_line"]])
            parts.append(f"{test} → {condition['branch']} [{condition['condition_source_id']}:{start}]")
        parts.append(f"{code} [{site['source_id']}:{at}]")
        rows.append(f"{path}:{at} " + " → ".join(parts))
    return "源码中的赋值与外层分支（静态、非穷尽）：\n" + "\n".join(rows) if rows else None


def field_evidence(workspace, queries, paths, deadline, *, inspect_fields=False, prefer_writes=False):
    from .code_context import SourcePacket
    from .response_view import answer_context

    packet = SourcePacket(workspace, max_chars=8500)
    scan = {"entries_seen": 0, "unreadable_entries": 0, "bytes": 0, "stopped_reason": None}
    now = time.monotonic()
    focus_files(
        packet, scan, dict.fromkeys(queries, 1), paths, now + (deadline - now) * 0.78, only_paths=bool(paths)
    )
    semantic = (
        _field_sites(packet, paths[0], queries, deadline, prefer_writes=prefer_writes)
        if inspect_fields and paths and paths[0].endswith(".py") and paths[0] in packet.files
        else []
    )
    sites = semantic or literal_sites(packet, queries, deadline)
    if not sites:
        return None
    sources = answer_context(
        {"data": {"snippets": packet.snippets}, "error": None}, workspace, compact=False
    )["data"]["sources"]
    labels = {(s["file_path"], s["line"], s["end_line"]): key for key, s in sources.items()}
    ids = {s["claim_id"]: labels[s["file_path"], s["line"], s["end_line"]] for s in packet.snippets}
    for site in sites:
        for condition in site.get("enclosing_conditions", ()):
            condition["condition_source_id"] = ids[condition["condition_source_id"]]
        for k in ("source_id", "heading_source_id", "condition_source_id"):
            if k in site:
                site[k] = ids[site[k]]
    scan.update(files_read=len(packet.files), text_truncated=bool(packet.omitted))
    answer = (
        _assignment_answer(sites, paths[0], packet.files[paths[0]][1]) if semantic and prefer_writes else None
    )
    return {
        "sources": sources,
        **({"answer": answer} if answer else {}),
        "sites": sites,
        "search": scan,
        "query": sites[0]["literal"] if semantic else queries[0],
        **({"field_syntax": True} if semantic else {}),
        "queries": queries,
        "query_mode": "content",
        "exhaustive": False,
        "identity_unverified": True,
    }


def _modules(path, stmt, inventory):
    tail = stmt.module.replace(".", "/") + ".py"
    if stmt.level:
        parents = PurePosixPath(path).parents
        if stmt.level > len(parents):
            return []
        tail = str(parents[stmt.level - 1] / tail)
        return [tail] if tail in inventory else []
    return [p for p in inventory if p == tail or p.endswith("/" + tail)]


def _assertion_candidates(packet, path, name, inventory, deadline, local_nodes):
    """Only direct calls inside assertions via an unshadowed, unique import."""
    from .python_binding_dependencies import _bound

    for p, text in packet.texts.items():
        if time.monotonic() >= deadline:
            return
        if not p.endswith(".py") or not is_test_path(p) or name not in text:
            continue
        try:
            tree = ast.parse(text)
        except (SyntaxError, RecursionError, ValueError):
            continue
        imports = {}
        for stmt in tree.body:
            if isinstance(stmt, ast.ImportFrom) and stmt.module:
                for alias in stmt.names:
                    if alias.name == name and _modules(p, stmt, inventory) == [path]:
                        imports[alias.asname or name] = stmt
        if not imports:
            continue
        for item in (*tree.body, *local_nodes(tree)):
            for key in _bound(item):
                if key == "*":
                    imports.clear()
                elif imports.get(key) is not item:
                    imports.pop(key, None)
        for owner in [tree, *(n for n in tree.body if isinstance(n, ast.ClassDef))]:
            for fn in owner.body:
                if time.monotonic() >= deadline:
                    return
                if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or not fn.name.startswith(
                    "test"
                ):
                    continue
                keys = imports.keys() - {key for n in ast.walk(fn) for key in _bound(n)}
                if not keys:
                    continue
                for assertion in local_nodes(fn):
                    if isinstance(assertion, ast.Assert):
                        check = assertion.test
                    elif (
                        isinstance(assertion, ast.With)
                        and len(assertion.items) == 1
                        and isinstance(ctx := assertion.items[0].context_expr, ast.Call)
                        and isinstance(ctx.func, ast.Attribute)
                        and ctx.func.attr in ("raises", "assertRaises")
                        and len(assertion.body) == 1
                        and isinstance(assertion.body[0], ast.Expr)
                    ):
                        check = assertion.body[0].value
                    else:
                        continue
                    if assertion.end_lineno - assertion.lineno > 20:
                        continue
                    if any(isinstance(n, ast.Lambda) for n in ast.walk(check)):
                        continue
                    calls = [
                        n
                        for n in ast.walk(check)
                        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in keys
                    ]
                    if calls:
                        call = calls[0]
                        prefix = "" if owner is tree else owner.name + "::"
                        yield p, imports[call.func.id], prefix + fn.name, fn, assertion, call


def direct_assertions(packet, path, name, inventory, deadline, local_nodes, terms, requirement):
    """Rank by requested examples in executable strings, not incidental syntax like empty lists."""
    tokens = [t for t in terms if t != name.casefold()][:32]
    separators = set(re.findall(r"[:./_+=|@#%~-]{2,8}", requirement))
    pairs = [(a, b) for a, b in ("[]", "{}", "()", "<>") if a + b in requirement]
    best = {}
    for i, row in enumerate(_assertion_candidates(packet, path, name, inventory, deadline, local_nodes)):
        p, _, selector, fn, assertion, _ = row
        start = max(fn.lineno, assertion.lineno - 3)
        include = [assertion]
        if fn.decorator_list and assertion.lineno - fn.decorator_list[0].lineno <= 10:
            start = fn.decorator_list[0].lineno
            include.extend(fn.decorator_list)
        strings = [
            n.value[:512]
            for root in include
            for n in ast.walk(root)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)
        ]
        text = "\n".join(packet.files[p][1][start - 1 : assertion.end_lineno]).casefold()
        score = sum(1 for t in tokens if t in text)
        score += 3 * sum(any(s in value for value in strings) for s in separators)
        for a, b in pairs:
            examples = [
                v.partition(a)[2].partition(b)[0] for v in strings if a in v and b in v.partition(a)[2]
            ]
            if examples:
                score += 3 + int(any(s in example for s in separators for example in examples))
        if score and isinstance(assertion, ast.With):
            score += 1
        if (p, selector) not in best or score > best[p, selector][0]:
            best[p, selector] = (score, (*row, start))
        if i >= 63 or time.monotonic() >= deadline:
            break
    for _, candidate in sorted(best.values(), key=lambda pair: -pair[0]):
        yield candidate


def follow_imports(packet, path, fn, bindings, inventory, scan, deadline, register, local_nodes):
    """Read only modules used at the shortlisted call sites. Do not rerank their declarations as targets."""
    called = set()
    for call in local_nodes(fn):
        if isinstance(call, ast.Call):
            callee = call.func
            while isinstance(callee, ast.Attribute):
                callee = callee.value
            if isinstance(callee, ast.Name):
                called.add(callee.id)
    statements = {values[0][0] for key, values in bindings.items() if key in called and len(values) == 1}
    statements.update(
        stmt
        for stmt in fn.body
        if isinstance(stmt, ast.ImportFrom)
        and stmt.module
        and any((a.asname or a.name) in called for a in stmt.names)
    )
    for stmt in sorted(statements, key=lambda n: n.lineno):
        if time.monotonic() >= deadline:
            scan["stopped_reason"] = "time_budget"
            return
        options = _modules(path, stmt, inventory)
        if len(options) > 1:
            stmt.ambiguous_module = True
            scan["ambiguous_imports"] = scan.get("ambiguous_imports", 0) + 1
        if len(options) != 1 or options[0] in packet.files:
            continue
        dep = options[0]
        if scan.get("import_files", 0) >= 6 or scan["bytes"] + inventory[dep] > 6_000_000:
            scan["imports_truncated"] = True
            continue
        try:
            packet.read(dep)
        except (ValueError, OSError, PolicyError):
            scan["unreadable_entries"] += 1
            continue
        scan["import_files"] = scan.get("import_files", 0) + 1
        scan["bytes"] += inventory[dep]
        register(dep, packet.texts[dep])


def focus_files(packet, scan, terms, paths, deadline, *, only_paths=False, anchors=()):
    """Lightweight search and full source reads have separate limits and deadlines."""
    ws = packet.workspace
    now = time.monotonic()
    screen_end = now + (deadline - now) * 0.78
    scan.update(screened_files=0, screened_bytes=0)
    for path in paths:
        if time.monotonic() >= deadline:
            scan["stopped_reason"] = "time_budget"
            return
        rel, absolute = _scope(ws, path)
        if not eligible(rel) or not absolute.is_file():
            raise ValueError("Expected an eligible repository source file")
        size = absolute.stat().st_size
        if scan["bytes"] + size > 6_000_000 or size > MAX_FILE_BYTES:
            scan["stopped_reason"] = "source_budget"
            continue
        packet.read(rel)
        scan["bytes"] += size
    if only_paths:
        return

    entries = []
    for p, size in _paths(ws, ws.root, screen_end, scan):
        if p in packet.files or not eligible(p):
            continue
        if size > MAX_FILE_BYTES:
            scan["oversize"] = scan.get("oversize", 0) + 1
            continue
        entries.append((p, size))
    words = {k.casefold(): v for k, v in terms.items() if k}
    needles = {s.rsplit(".", 1)[-1].casefold(): 36 for s in anchors}
    identifiers = [k for k in words if k.isascii() and k.isidentifier()][:12]
    decl = (
        re.compile(
            r"(?m)^[ \t]*(?:(?:async\s+)?(?:def|class|function|func|fn)\s+)?(?:"
            + "|".join(map(re.escape, identifiers))
            + r")\b"
        )
        if identifiers
        else None
    )

    def ordering(entry):
        file = PurePosixPath(entry[0])
        return (file.stem.casefold() not in words, file.suffix != ".py", entry[1] > 256000)

    def score(entry):
        if time.monotonic() >= screen_end:
            return None
        try:
            text = _screen_text(ws, entry)
        except (OSError, PolicyError, ValueError):
            return None
        if text is None:
            return None
        folded = text.casefold()
        weight = sum(v for k, v in words.items() if k in folded)
        if any(k in folded for k in needles):
            weight += 10000
        return (bool(weight and decl and decl.search(folded)), weight, not is_test_path(entry[0]))

    compact = len(entries) <= 180 and sum(s for _, s in entries) <= 5_000_000
    inventory = {p: size for p, size in entries if p.endswith(".py") and not is_test_path(p)}
    inventory.update((p, 0) for p in packet.files if p.endswith(".py") and not is_test_path(p))
    if not compact:
        entries.sort(key=ordering)
        all_entries = entries
        rg_deadline = now + (screen_end - now) * 0.8
        if len(entries) > 180 and time.monotonic() < rg_deadline:
            entries = _prefilter(ws, entries, needles or words, rg_deadline, scan)
            if not entries and needles and not paths and time.monotonic() < rg_deadline:
                entries = _prefilter(ws, all_entries, words, rg_deadline, scan)
        hits = []
        with ThreadPoolExecutor(max_workers=8) as pool:
            for offset in range(0, len(entries), 48):
                if time.monotonic() >= screen_end or scan["screened_bytes"] >= 128_000_000:
                    scan["stopped_reason"] = "search_budget"
                    break
                batch = entries[offset : offset + 48]
                for entry, rank in zip(batch, pool.map(score, batch), strict=True):
                    if rank is None:
                        scan["unreadable_entries"] += 1
                        continue
                    scan["screened_files"] += 1
                    scan["screened_bytes"] += entry[1]
                    if rank[1] or PurePosixPath(entry[0]).stem.casefold() in words:
                        hits.append((rank, entry))
        hits.sort(key=lambda h: (h[0][1] >= 10000, h[0]), reverse=True)
        scan["matching_files"] = len(hits)
        entries = [e for _, e in hits[:64]]
        if needles:
            # Prefer actual mentions even when rg is unavailable.
            scan["focused_identifiers"] = list(needles)
        if len(hits) > len(entries):
            scan["stopped_reason"] = scan["stopped_reason"] or "candidate_budget"
    for p, size in entries:
        if time.monotonic() >= deadline:
            scan["stopped_reason"] = "time_budget"
            break
        if scan["bytes"] + size > 6_000_000:
            scan["stopped_reason"] = "source_budget"
            continue
        try:
            packet.read(p)
            scan["bytes"] += size
        except (OSError, ValueError, PolicyError):
            scan["unreadable_entries"] += 1
    return inventory

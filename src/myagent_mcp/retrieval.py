"""One bounded scan for a set of literal queries. Parse only files that matched."""

from __future__ import annotations

import ast
import re
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import PurePosixPath

from myagent.errors import PolicyError
from myagent.processes import resolve_executable

from .code_context import MAX_FILE_BYTES, SourcePacket
from .envelope import fail, ok, provenance_bundle
from .guards import StaleIndexError
from .source_symbols import _paths, _screen_text


def python_declarations(path, source):
    """Directory navigation does not need the full relationship graph for each hit."""
    rows = []
    try:
        tree = ast.parse(source)
    except (ValueError, SyntaxError, RecursionError):
        return [], {"language": "python", "status": "syntax_error"}

    def add(node, name, kind, prefix=""):
        rows.append(
            {
                "name": name,
                "qualified_name": prefix + name,
                "kind": kind,
                "file_path": path,
                "start_line": node.lineno,
                "end_line": node.end_lineno,
                "provenance": "python-ast",
            }
        )

    for owner in [tree, *(n for n in tree.body if isinstance(n, ast.ClassDef))]:
        prefix = "" if owner is tree else owner.name + "."
        for node in owner.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                add(node, node.name, "method" if prefix else "function", prefix)
                for dec in node.decorator_list:
                    if (
                        isinstance(dec, ast.Call)
                        and isinstance(dec.func, ast.Attribute)
                        and dec.args
                        and dec.func.attr in ("get", "post", "put", "patch", "delete", "route")
                        and isinstance(dec.args[0], ast.Constant)
                        and isinstance(dec.args[0].value, str)
                    ):
                        add(dec, dec.args[0].value, "api_route")
            elif isinstance(node, ast.ClassDef):
                add(node, node.name, "class", prefix)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    if isinstance(target, ast.Name):
                        add(node, target.id, "constant", prefix)
    return rows, {"language": "python", "status": "analyzed"}


def catalog_page(engine, query, rows, scan, total, limit, offset=0):
    from .source_discovery_response import (
        SOURCE_DISCOVERY_MCP_BYTES,
        serialized_mcp_bytes,
    )

    size = min(len(rows), limit)
    while size:
        hashes = {p: h for p, _, _, _, h in rows[:size]}
        items = [
            {"file_path": p, "start_line": line, "name": name, "kind": kind}
            for p, line, name, kind, _ in rows[:size]
        ]
        stats = summary(scan, total - offset, size)
        stats.update(observed_matches=total, offset=offset, has_more=size < len(rows))
        if total - offset > len(rows):
            stats["truncated_by"].append("candidate_pool")
        data = dict(
            **stats,
            query=query,
            query_mode="source_catalog",
            symbols=items,
            file_hashes=hashes,
            search=scan,
            identity_unverified=True,
            hash_scope="current_page",
        )
        data["status"] = "partial" if data["omitted_observed"] or not data["scan_complete"] else "catalog"
        if data["has_more"]:
            data["next"] = {
                "tool": "find_symbols",
                "arguments": {"query": query, "cursor": "catalog1." + "0" * 32},
            }
        if serialized_mcp_bytes(ok(data, [{"source": "current_source"}])) <= SOURCE_DISCOVERY_MCP_BYTES - 100:
            break
        size = size * 3 // 4
    if not size:
        raise ValueError("Catalog item too large; narrow the query")
    if any(engine.workspace.hash_file(p, allow_missing=True) != digest for p, digest in hashes.items()):
        raise StaleIndexError("Catalog source changed; restart search", {})
    if data["has_more"]:
        token = engine.issue_continuation_token(
            {
                "query": query,
                "rows": rows[size:],
                "scan": scan,
                "total": total,
                "limit": limit,
                "offset": offset + size,
            },
            prefix="catalog1.",
        )
        data["next"]["arguments"]["cursor"] = token
    return data


def catalog_next(engine, cursor, query):
    state = engine.get_continuation_token(cursor) if cursor.startswith("catalog1.") else None
    if not state or state["query"] != query:
        return fail("INVALID_ARGUMENT", "Expired or mismatched catalog cursor")
    try:
        return ok(catalog_page(engine, **state), [{"source": "current_source"}])
    except (StaleIndexError, OSError, PolicyError):
        return fail("SOURCE_CHANGED", "Catalog source changed; restart search")


def search(
    ws, entries, terms, deadline, scan, *, inventory=None, required=(), limit=128, evidence=None, cached=None
):
    """Interleave enumeration and screening. Keep hit locations before spending the AST budget."""
    from .source_focus import _prefilter

    words = {x.casefold(): weight for x, weight in terms.items() if x}
    needles = {x.casefold() for x in required if x}
    for name in needles:
        words.setdefault(name, 1)
    if evidence is not None:
        evidence.register(words)
    scan.update(screened_files=0, screened_bytes=0, considered_files=0, matching_files=0)
    hits = []
    wanted = needles or words.keys()
    identifiers = [re.escape(x) for x in wanted if x.isidentifier()][:32]
    decl = (
        re.compile(
            r"(?m)^\s*(?:async\s+)?(?:def|class|function|func|fn)\s+\w*(?:" + "|".join(identifiers) + r")\w*"
        )
        if identifiers
        else None
    )

    def screen(entry):
        if time.monotonic() >= deadline:
            return None
        try:
            if cached and entry[0] in cached.files:
                text = cached.texts[entry[0]]
                digest = cached.files[entry[0]][0]
            elif evidence is not None:
                content = _screen_text(ws, entry, snapshot=True)
                if content is None:
                    return None
                text, digest = content
            else:
                text = _screen_text(ws, entry)
        except (OSError, PolicyError, ValueError):
            return None
        if text is None:
            return None
        folded = text.casefold()
        stem = PurePosixPath(entry[0]).stem.casefold()
        matched = [k for k in words if k in folded]
        named = [k for k in wanted if k in stem]
        if not matched and not named:
            return ()
        declaration = decl.search(folded) if decl else None
        priority = (
            bool(needles.intersection(matched)),
            max((words[k] for k in matched), default=0),
            bool(declaration),
            bool(named),
            sum(words[k] for k in matched),
            -entry[1],
        )
        return priority, entry, matched, (text, digest) if evidence is not None else None

    iterator = iter(entries)
    rg = None
    resolved = False
    with ThreadPoolExecutor(max_workers=6) as pool:
        while time.monotonic() < deadline:
            batch = list(islice(iterator, 768))
            if not batch:
                break
            eligible = []
            for p, size in batch:
                if size > MAX_FILE_BYTES:
                    scan["oversize"] = scan.get("oversize", 0) + 1
                    scan.setdefault("oversize_sample", [])
                    if len(scan["oversize_sample"]) < 5:
                        scan["oversize_sample"].append(p)
                    continue
                if inventory is not None:
                    inventory[p] = size
                eligible.append((p, size))
            scan["considered_files"] += len(eligible)
            # For tiny files on Windows launching an extra process per batch costs more than reading them.
            if len(eligible) > 180 and sum(size for _, size in eligible) > 512_000:
                if not resolved:
                    rg = resolve_executable("rg", excluded_roots=(ws.root,))
                    resolved = True
                now = time.monotonic()
                matching = _prefilter(
                    ws,
                    eligible,
                    words if evidence is not None else wanted,
                    now + (deadline - now) * 0.8,
                    scan,
                    rg,
                )
                names = {p for p, _ in matching}
                eligible = [
                    e
                    for e in eligible
                    if e[0] in names or any(k in PurePosixPath(e[0]).stem.casefold() for k in wanted)
                ]
            for start in range(0, len(eligible), 32):
                block = eligible[start : start + 32]
                if time.monotonic() >= deadline or scan["screened_bytes"] >= 128_000_000:
                    scan["stopped_reason"] = "search_budget"
                    break
                for entry, result in zip(block, pool.map(screen, block), strict=True):
                    if result is None:
                        scan["unreadable_entries"] += 1
                        continue
                    scan["screened_bytes"] += entry[1]
                    scan["screened_files"] += 1
                    if result:
                        rank, match, matched, content = result
                        hits.append((rank, match, matched))
                        if content:
                            evidence.observe(match[0], *content, matched, deadline)
            if scan.get("stopped_reason"):
                break
        else:
            scan["stopped_reason"] = "search_budget"
    hits.sort(key=lambda hit: hit[0], reverse=True)
    scan["matching_files"] = len(hits)
    if needles and any(rank[0] for rank, _, _ in hits):
        # Keep all line evidence, but don't parse dozens of unrelated English
        # prose matches if the requested symbol is already in the candidate set.
        focused = [hit for hit in hits if hit[0][0] or hit[0][3]]
        scan["text_only_files"] = len(hits) - len(focused)
        hits = focused
    if len(hits) > limit:
        scan["omitted_files"] = len(hits) - limit
        scan["stopped_reason"] = scan.get("stopped_reason") or "candidate_budget"
    # Reserve one best candidate per literal before filling the shared analysis budget.
    representatives = {}
    for _, entry, matched in hits:
        for word in matched:
            representatives.setdefault(word, entry)
    order = sorted(representatives, key=lambda w: (w not in needles, -words[w]))
    selected = dict.fromkeys(representatives[w] for w in order)
    selected.update(dict.fromkeys(entry for _, entry, _ in hits))
    return list(selected)[:limit]


def summary(scan, observed, returned):
    reasons = [scan["stopped_reason"]] if scan.get("stopped_reason") else []
    reasons.extend(
        k for k in ("oversize", "unreadable_entries", "parse_errors", "omitted_files") if scan.get(k)
    )
    complete = not reasons
    if returned < observed:
        reasons.append("result_limit")
    return {
        "observed_matches": observed,
        "returned": returned,
        "omitted_observed": observed - returned,
        "scan_complete": complete,
        "truncated_by": reasons,
        "exhaustive": False,
    }


def matching_files(workspace, terms, deadline, scan, paths=()):
    from .source_focus import eligible

    entries = (
        e for e in _paths(workspace, workspace.root, deadline, scan) if eligible(e[0]) and e[0] not in paths
    )
    return search(workspace, entries, dict.fromkeys(terms, 1), deadline, scan, limit=200)


def call_sites(tree):
    """Yield calls with lexical owner; do not imply receiver or runtime identity."""
    pending = [(tree, None, ())]
    while pending:
        node, owner, branches = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            owner, branches = (f"{owner}.{node.name}" if owner else node.name), ()
        if isinstance(node, ast.If):
            for label, body in [("else", node.orelse), ("then", node.body)]:
                pending.extend((child, owner, (*branches, (node.lineno, label))) for child in reversed(body))
            pending.append((node.test, owner, branches))
            continue
        if isinstance(node, ast.Call):
            yield node, owner, branches
        pending.extend((child, owner, branches) for child in reversed(list(ast.iter_child_nodes(node))))


def source_references(engine, symbol, limit, seconds):
    from .change_discovery import _dotted

    start = time.monotonic()
    scan = {"entries_seen": 0, "unreadable_entries": 0, "stopped_reason": None}
    ws = engine.workspace
    leaf = symbol.rsplit(".", 1)[-1] if all(t.isidentifier() for t in symbol.split(".")) else symbol
    pattern = re.compile(r"(?<!\w)" + re.escape(leaf) + r"(?!\w)" if leaf.isidentifier() else re.escape(leaf))
    files = matching_files(ws, [leaf], start + seconds * 0.62, scan)
    matches, versions = [], {}
    for path, _ in files:
        if time.monotonic() >= start + seconds:
            scan["stopped_reason"] = "time_budget"
            break
        packet = SourcePacket(ws, max_chars=0)
        try:
            digest, lines = packet.read(path)
        except (OSError, ValueError, PolicyError):
            scan["unreadable_entries"] += 1
            continue
        hits = {}
        for i, s in enumerate(lines, 1):
            if not pattern.search(s):
                continue
            if len(matches) + len(hits) >= 5000:
                scan["stopped_reason"] = "match_budget"
                break
            hits[i] = {"file_path": path, "line": i, "text": s.strip()[:210], "kind": "text"}
        if path.endswith(".py") and hits:
            try:
                tree = ast.parse(packet.texts[path])
            except (SyntaxError, ValueError, RecursionError):
                scan["parse_errors"] = scan.get("parse_errors", 0) + 1
            else:
                for call, owner, branches in call_sites(tree):
                    name = _dotted(call.func)
                    if name and name.split(".")[-1] == leaf and call.func.lineno in hits:
                        hits[call.func.lineno].update(kind="call", owner=owner, callee=name)
                    for arg in [*call.args, *(kw.value for kw in call.keywords)]:
                        if isinstance(arg, ast.Constant) and arg.value == symbol and arg.lineno in hits:
                            hits[arg.lineno].update(kind="literal_argument", owner=owner, callee=name)
                for node in ast.walk(tree):
                    if (
                        isinstance(node, (ast.Name, ast.Attribute))
                        and isinstance(node.ctx, ast.Store)
                        and _dotted(node).split(".")[-1] == leaf
                        and node.lineno in hits
                    ):
                        hits[node.lineno].update(kind="write")
        versions[path] = digest
        matches.extend(hits.values())
        if scan.get("stopped_reason") == "match_budget":
            break
    matches.sort(key=lambda r: r["kind"] == "text")
    return reference_page(engine, symbol, matches, versions, scan, min(limit, 120))


def reference_page(engine, symbol, matches, versions, scan, limit, offset=0, snapshot=None):
    rows = matches[offset:offset + limit]
    hashes = {r["file_path"]: versions[r["file_path"]] for r in rows}
    try:
        changed = any(engine.workspace.hash_file(p, allow_missing=True) != h for p, h in hashes.items())
    except (PolicyError, OSError):
        changed = True
    if changed:
        return fail("SOURCE_CHANGED", "Reference source changed; repeat the search.")
    end = offset + len(rows)
    stats = summary(scan, len(matches) - offset, len(rows))
    stats.update(offset=offset, observed_matches=len(matches), has_more=end < len(matches))
    if stats['has_more']:
        saved = snapshot or engine.issue_continuation_token(dict(symbol=symbol, matches=matches,
            versions=versions, scan=scan, limit=limit), prefix='refs1.')
        stats['next'] = {'tool':'find_references', 'arguments':{'symbol':symbol, 'mode':'source', 'cursor':f'{saved}:{end}'}}
    witnesses, meta = provenance_bundle(rows)
    return ok(
        dict(
            symbol=symbol,
            query_mode="source",
            binding_verified=False,
            references=[],
            candidates=rows,
            file_hashes=hashes,
            search=scan,
            candidate_scope="Current text and syntax, not graph identities.",
            **stats,
        ),
        witnesses,
        provenance_meta=meta,
    )


def next_references(engine, symbol, cursor):
    key, _, offset = cursor.partition(':')
    state = engine.get_continuation_token(key) if key.startswith('refs1.') else None
    if (not state or state['symbol'] != symbol or not offset.isdecimal() or len(offset)>5 or
            not 0 < int(offset) < len(state['matches']) or int(offset) % state['limit']):
        return fail('INVALID_ARGUMENT','Use next.arguments of the same reference search.')
    return reference_page(engine, **state, offset=int(offset), snapshot=key)

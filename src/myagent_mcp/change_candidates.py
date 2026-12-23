"""Compare source candidates before spending the excerpt budget on one target."""

import ast
import re
import time
from collections import Counter

from .python_binding_dependencies import _bound


def numeric_symptom(clauses):
    """Hints about numeric results, never a substitute for a matching subject."""
    change = " ".join(c["quote"] for c in clauses if c["hint"] == "change")
    return bool(
        re.search(
            r"精度|舍入|四舍五入|少算|多算|大数(?!据)|浮点|取整|\b(?:precision|rounding|undercounts?|overcounts?)\b",
            change,
            re.IGNORECASE,
        )
    )


def matches(term, text):
    # An acronym is not an arbitrary substring of another identifier.
    if term not in text:
        return False
    if term.isascii() and term.isalnum():
        # A plural resource segment (e.g. records) still describes its singular subject.
        suffix = 's?' if len(term)>3 and term.isalpha() and not term.endswith('s') else ''
        return bool(re.search(r"(?<![a-z0-9])" + re.escape(term) + suffix + r"(?![a-z0-9])", text))
    return True


def signals(nodes):
    sites = {}
    for n in nodes:
        if isinstance(n, (ast.Yield, ast.YieldFrom)):
            sites.setdefault("yield", n.lineno)
        elif (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr in ("create", "update", "save", "delete", "bulk_create")
        ):
            sites.setdefault("write_call", n.lineno)
        elif isinstance(n, (ast.Assign, ast.AnnAssign, ast.Return, ast.AugAssign)):
            expr = n if isinstance(n, ast.AugAssign) else n.value
            # Calculated results are often wrapped by a conversion or rounding call.
            rounded = False
            if (
                isinstance(expr, ast.Call)
                and isinstance(expr.func, ast.Name)
                and expr.func.id in ("ceil", "floor", "round", "int", "float", "max", "min", "abs")
            ):
                rounded = expr.func.id in ("ceil", "floor", "round", "int")
                expr = next((arg for arg in expr.args if isinstance(arg, ast.BinOp)), None)
            if not (
                isinstance(expr, (ast.BinOp, ast.AugAssign))
                and isinstance(expr.op, (ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Add))
            ):
                continue
            if not any(
                isinstance(c, (ast.JoinedStr, ast.List, ast.Tuple))
                or isinstance(c, ast.Constant)
                and isinstance(c.value, str)
                for c in ast.iter_child_nodes(expr)
            ):
                sites["arithmetic"] = expr.lineno
                if isinstance(expr.op, ast.Div):
                    sites["division"] = expr.lineno
                    if rounded:
                        sites["rounded_division"] = expr.lineno
    return sites


def _family(path, route):
    if route:
        return path, route[2], route[1].strip("/").split("/")[0]


def _unique_method(cls, key):
    if not cls:
        return
    members = [n for n in cls.body if key in _bound(n)]
    if len(members) != 1 or not isinstance(members[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        return
    if any(key in _bound(n) for stmt in cls.body if stmt is not members[0] for n in ast.walk(stmt)):
        return
    return members[0]


def sync_async_pair(path, name, fn, definitions):
    """One same-module counterpart, never infer equivalence from a spelling alone."""
    owner, dot, method = name.partition(".")
    if not dot or method.startswith("_"):
        return
    asynchronous = isinstance(fn, ast.AsyncFunctionDef)
    if asynchronous and not method.startswith("a"):
        return
    other_method = method[1:] if asynchronous else "a" + method
    other_owner = owner.removeprefix("Async") if asynchronous else "Async" + owner

    def local_class(key):
        rows = [n for p, n in definitions.get(key, ()) if p == path]
        if len(rows) == 1 and isinstance(rows[0], ast.ClassDef):
            return rows[0]

    cls = local_class(owner)
    if _unique_method(cls, method) is not fn:
        return
    pairs = []
    for key in dict.fromkeys((owner, other_owner)):
        other = local_class(key)
        peer = _unique_method(other, other_method)
        if not isinstance(peer, ast.FunctionDef if asynchronous else ast.AsyncFunctionDef):
            continue
        if ast.dump(peer.args) != ast.dump(fn.args):
            continue
        base = None
        if cls is not other:
            if (
                len(cls.bases) != 1
                or len(other.bases) != 1
                or not isinstance(cls.bases[0], ast.Name)
                or ast.dump(cls.bases[0]) != ast.dump(other.bases[0])
            ):
                continue
            base = local_class(cls.bases[0].id)
            if not base:
                continue
        pairs.append((cls, other, peer, base))
    if len(pairs) == 1:
        return pairs[0]


def _calculation_chain(cls, fn, local_nodes, deadline):
    """Two same-owner hops, only through explicit calls or property reads."""
    pending = [(fn, [])]
    seen = {fn}
    while pending and len(seen) < 10 and time.monotonic() < deadline:
        source, chain = pending.pop(0)
        args = source.args.posonlyargs + source.args.args
        if (
            not args
            or args[0].arg != "self"
            or any(
                isinstance(x, ast.Name) and x.id == "self" and not isinstance(x.ctx, ast.Load)
                for x in local_nodes(source)
            )
        ):
            continue
        for n in local_nodes(source):
            ref = n.func if isinstance(n, ast.Call) else n
            if (
                not isinstance(ref, ast.Attribute)
                or not isinstance(ref.value, ast.Name)
                or ref.value.id != "self"
                or not isinstance(ref.ctx, ast.Load)
            ):
                continue
            target = _unique_method(cls, ref.attr)
            if not target or target in seen or target.end_lineno - target.lineno > 25:
                continue
            prop = any(
                isinstance(d, ast.Name) and d.id in ("property", "cached_property")
                for d in target.decorator_list
            )
            if not prop and not isinstance(n, ast.Call):
                continue
            seen.add(target)
            steps = [*chain, (ref.lineno, target)]
            if "arithmetic" in signals(local_nodes(target)):
                return steps
            if len(steps) < 2:
                pending.append((target, steps))
            if len(seen) >= 10 or time.monotonic() >= deadline:
                break
    return []


def named_pair_scope(parts, first, second):
    """Do not turn alternatives, examples or preservation clauses into two edits."""

    def token(name):
        owner, _, method = name.partition(".")
        return r"(?<![a-zA-Z0-9_.])(?:" + re.escape(owner) + r"\.)?" + re.escape(method) + r"(?![a-zA-Z0-9_])"

    for c in parts:
        if c["hint"] != "change":
            continue
        for left, right in ((first, second), (second, first)):
            connector = re.search(
                token(left) + r"`?\s*(和|与|及|、|\band\b|&|或(?:者)?|\bor\b)\s*`?" + token(right),
                c["quote"],
                re.IGNORECASE,
            )
            if connector:
                return "alternatives" if connector[1].lower() in ("或", "或者", "or") else "joint"


def cite_pair(cite, path, pair, *, peer_visible):
    cls, other, peer, base = pair
    for owner in dict.fromkeys((cls, other, base)):
        if not owner:
            continue
        end = max([owner.lineno, *(b.end_lineno for b in owner.bases)])
        if not cite(
            "design",
            "shared_base_candidate" if owner is base else "implementation_owner",
            path,
            owner.lineno,
            end,
            require_end=end,
            symbol=owner.name,
        ):
            return
    if peer_visible:
        return True
    start = min([peer.lineno, *(d.lineno for d in peer.decorator_list)])
    end = min(peer.end_lineno, peer.lineno + 40)
    return cite(
        "design",
        "sync_async_counterpart",
        path,
        start,
        end,
        at=peer.lineno,
        node=peer,
        symbol=other.name + "." + peer.name,
        identity_unverified=True,
        body_cut=end < peer.end_lineno,
    )


def pair_calculations(cite, path, pair, fn, entry, peer_row, local_nodes, deadline):
    cls, other, peer, _ = pair
    left = _calculation_chain(cls, fn, local_nodes, deadline)
    right = _calculation_chain(other, peer, local_nodes, deadline)
    if not left or len(left) != len(right):
        return
    for (_, a), (_, b) in zip(left, right, strict=True):
        sync, async_fn = (a, b) if isinstance(a, ast.FunctionDef) else (b, a)
        if not isinstance(async_fn, ast.AsyncFunctionDef) or async_fn.name != "a" + sync.name:
            return
    for owner, chain, caller in ((cls, left, entry), (other, right, peer_row)):
        for line, target in chain:
            start = min([target.lineno, *(d.lineno for d in target.decorator_list)])
            caller = cite(
                "design",
                "parallel_dependency",
                path,
                start,
                target.end_lineno,
                at=target.lineno,
                require_end=target.end_lineno,
                symbol=owner.name + "." + target.name,
                caller_source_id=caller["source_id"],
                used_at=line,
                identity_unverified=True,
                signal_lines=signals(local_nodes(target)),
            )
            if not caller:
                return


def rerank(rows, facts, *, addition, reference):
    """Prefer a supported resource over an unrelated sub-action for a new feature.

    A calculation needs its own lexical support; a verb or a numeric literal
    alone never selects a change target. No HTTP verb gets a score multiplier.
    """
    families = Counter(_family(p, r) for _, p, _, fn, r in rows if r and facts[fn]["header_hits"])
    result = []
    for (priority, score), path, name, fn, route in rows:
        f = facts[fn]
        if addition and not reference and route and f["header_hits"]:
            resource = route[1].strip("/").split("/")
            if len(resource) == 1 or resource[-1].startswith(("{", "<")):
                score += min(3, families[_family(path, route)] - 1)
        if (
            not reference
            and not route
            and "arithmetic" in f["sites"]
            and f["hits"]
            and (
                f["header_hits"]
                or len(f["hits"]) > 1
                or re.search(r"(?:^|_)(calculate|compute|aggregate|evaluate)(?:_|$)", fn.name.lower())
            )
        ):
            score += min(9, 3 * len(f["hits"]))
        result.append(((priority, score), path, name, fn, route))
    result.sort(key=lambda r: (-r[0][0], -r[0][1], r[1], r[3].lineno))
    return result


def describe(row, fact, lines, start, end):
    if not row:
        return
    visible = "\n".join(lines[start - 1 : end]).lower()
    row["matched_terms"] = [t for t in fact["hits"] if matches(t, visible)][:8]
    roles = []
    if fact["endpoint"]:
        roles.append("endpoint")
    visible_sites = {k: v for k, v in fact["sites"].items() if start <= v <= end}
    if visible_sites:
        row["signal_lines"] = visible_sites
        for key, role in [
            ("arithmetic", "calculation_candidate"),
            ("write_call", "data_write_candidate"),
            ("yield", "stream_candidate"),
        ]:
            if key in visible_sites:
                roles.append(role)
    row["candidate_roles"] = roles


def local_calls(path, fn, definitions, resolve, local_nodes):
    """Unconditional local from-imports followed by direct calls; skip rebinding."""
    bindings = {}
    for stmt in fn.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.module:
            for item in stmt.names:
                bindings[item.asname or item.name] = (stmt, item.name)
    if not bindings:
        return {}
    counts = Counter()
    for n in ast.walk(fn):
        if isinstance(n, ast.alias):
            counts[n.asname or n.name.split(".")[0]] += 1
        elif isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            counts[n.id] += 1
        elif isinstance(n, ast.arg):
            counts[n.arg] += 1
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.ExceptHandler)):
            counts[n.name] += 1
    links = {}
    for call in local_nodes(fn):
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
            continue
        key = call.func.id
        if key not in bindings or counts[key] != 1 or bindings[key][0].end_lineno >= call.lineno:
            continue
        target = resolve(path, key, definitions, {path: {key: [bindings[key]]}})
        if target and isinstance(target[1], (ast.FunctionDef, ast.AsyncFunctionDef)) and target[1] is not fn:
            links.setdefault(target, call.lineno)
    return links


def _alternatives(ranked, facts, addition):
    best, path, _, _, route = ranked[0]
    family = _family(path, route)
    others = []
    for r in ranked[1:24]:
        detail = facts[r[3]]
        sibling = addition and family and _family(r[1], r[4]) == family and detail["header_hits"]
        calc = (
            "arithmetic" in detail["sites"]
            and not r[4]
            and (
                detail.get("numeric_match")
                or re.search(r"^(calculate|compute|aggregate|evaluate)_", r[3].name.lower())
            )
        )
        same_subject = facts[ranked[0][3]].get("numeric_match") and path == r[1] and detail["header_hits"]
        if (
            calc
            or sibling
            or (r[0][1] * 3 >= best[1] * 2 and detail["header_hits"] and (r[4] or same_subject))
        ):
            others.append((0 if calc else 1 if sibling else 2, r))
    return [r for _, r in sorted(others, key=lambda item: item[0])]


def _resource_call(fn, target, at, end, local_nodes, resolve):
    """Only describe an observed call, not authorization or database semantics."""
    for call in local_nodes(fn):
        if not isinstance(call, ast.Call) or call.lineno != at or call.end_lineno > end:
            continue
        attr = call.func
        if not isinstance(attr, ast.Attribute) or not isinstance(attr.value, ast.Name):
            continue
        if resolve(attr.value.id) != target:
            continue
        return {"method": attr.attr, "line": at, "keywords": [k.arg for k in call.keywords if k.arg][:12]}


def compare(
    packet,
    cite,
    ranked,
    facts,
    tied,
    entry,
    limit,
    deadline,
    links_for,
    local_nodes,
    addition,
    resolve,
    peer=None,
):
    """Shortlist first, then follow one hop fairly. Never choose a winner by filename."""
    best = ranked[0][0]
    count = min(tied, limit + 1) if tied > 1 else 1
    selected = ranked[:count]
    if tied == 1 and limit and best[0] == 0:
        # Preserve a plausible implementation even when its endpoint wins on wording.
        selected += [r for r in _alternatives(ranked, facts, addition) if r[3] is not peer][: min(limit, 3)]
    pending = []
    for i, (_, path, name, fn, route) in enumerate(selected):
        if time.monotonic() >= deadline:
            break
        first = min([fn.lineno, *(d.lineno for d in fn.decorator_list)])
        fact = facts[fn]
        row = entry if i == 0 else None
        if not row:
            end = min(fn.end_lineno, fn.lineno + (21 if tied > 1 else 14))
            if tied > 1:
                # Finish a small multiline call at the boundary. Never infer
                # its argument contract from an excerpt ending mid-call.
                end = max(
                    [
                        end,
                        *(
                            n.end_lineno
                            for n in local_nodes(fn)
                            if isinstance(n, ast.Call) and n.lineno <= end < n.end_lineno <= end + 8
                        ),
                    ]
                )
            row = cite(
                "locations",
                "ambiguous_match" if tied > 1 else "alternative_candidate",
                path,
                first,
                end,
                at=fn.lineno,
                symbol=name,
            )
        if not row:
            continue
        src = next(s for s in packet.snippets if s["claim_id"] == row["source_id"])
        describe(row, fact, packet.files[path][1], first, src["end_line"])
        if limit and (tied > 1 or i == 0):
            calls = {
                target: at
                for target, at in links_for(path, fn, tied > 1).items()
                if fn.body[0].lineno <= at <= src["end_line"]
                and isinstance(target[1], (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            }
            pending.append((row, calls, fn, path, src["end_line"]))
    frequency = Counter(target for _, calls, *_ in pending for target in calls)
    for row, calls, fn, path, visible_end in pending:
        returned = {
            call.lineno
            for n in local_nodes(fn)
            if isinstance(n, (ast.Return, ast.Yield, ast.YieldFrom)) and n.value
            for call in ast.walk(n.value)
            if isinstance(call, ast.Call) and call.end_lineno <= visible_end
        }

        def priority(target, calls=calls, returned=returned):
            body = target[1]
            shared_type = isinstance(body, ast.ClassDef) and frequency[target] > 1
            detail = facts.get(body, {})
            # A shared resource matters for additions. For diagnosis, distinguish
            # the returned implementation from incidental setup common to every entry.
            return (
                not (addition and shared_type),
                not bool(detail.get("header_hits")),
                calls[target] not in returned,
                not shared_type,
                frequency[target] if not shared_type else -frequency[target],
                calls[target],
            )

        ordered = sorted(calls, key=priority)
        for p, body, sym in ordered[: 1 if tied > 1 else limit]:
            at = calls[p, body, sym]
            linked = _follow(packet, cite, p, body, sym, at, row, tied, facts, local_nodes, deadline)
            if linked and isinstance(body, ast.ClassDef):
                use = _resource_call(
                    fn, (p, body, sym), at, visible_end, local_nodes, lambda k, path=path: resolve(path, k)
                )
                if use:
                    linked["caller_operation"] = use


def _follow(packet, cite, p, body, sym, line, row, tied, facts, local_nodes, deadline):
    if time.monotonic() >= deadline:
        return
    if isinstance(body, ast.ClassDef):
        return cite(
            "design",
            "candidate_type",
            p,
            body.lineno,
            min(body.end_lineno, body.lineno + 10),
            symbol=sym,
            used_at=line,
            caller_source_id=row["source_id"],
        )
    end = min(body.end_lineno, body.lineno + (18 if tied > 1 else 32))
    linked = cite(
        "design",
        "candidate_callee",
        p,
        body.lineno,
        end,
        symbol=sym,
        called_at=line,
        caller_source_id=row["source_id"],
    )
    if linked:
        src = next(s for s in packet.snippets if s["claim_id"] == linked["source_id"])
        detail = facts.get(body) or {"endpoint": False, "hits": [], "sites": signals(local_nodes(body))}
        describe(linked, detail, packet.files[p][1], body.lineno, src["end_line"])

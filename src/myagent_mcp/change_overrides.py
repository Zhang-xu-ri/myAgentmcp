"""Bounded review of explicitly named methods across local Python backends."""

import ast
import time

from .change_candidates import _unique_method


def _lineage(path, cls, owner, resolve):
    # Only single inheritance through local or uniquely resolved from-imports.
    trail = []
    for _ in range(4):
        if len(cls.bases) != 1 or not isinstance(cls.bases[0], ast.Name):
            return
        name = cls.bases[0].id
        parent = resolve(path, name)
        if not parent or not isinstance(parent[1], ast.ClassDef):
            return
        trail.append((path, cls, name))
        if parent[1] is owner:
            return trail
        path, cls, _ = parent


def _method_calls(fn, local_nodes):
    args = fn.args.posonlyargs + fn.args.args
    if (
        not args
        or args[0].arg != "self"
        or any(isinstance(d, ast.Name) and d.id == "staticmethod" for d in fn.decorator_list)
    ):
        return
    nodes = list(local_nodes(fn))
    if any(isinstance(n, ast.Name) and n.id == "self" and not isinstance(n.ctx, ast.Load) for n in nodes):
        return
    for n in nodes:
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            obj = n.func.value
            if isinstance(obj, ast.Name) and obj.id == "self":
                yield n.func.attr, n.lineno, None
            elif (
                isinstance(obj, ast.Attribute) and isinstance(obj.value, ast.Name) and obj.value.id == "self"
            ):
                yield n.func.attr, n.lineno, obj.attr


def _factory(cls, attribute, target, local_nodes):
    """Show how a property constructs a client. Never assert runtime identity."""
    prop = _unique_method(cls, attribute)
    if not prop or not any(
        isinstance(d, ast.Name) and d.id in ("cached_property", "property") for d in prop.decorator_list
    ):
        return
    if len(prop.body) != 1 or not isinstance(prop.body[0], ast.Return):
        return
    call = prop.body[0].value
    if not isinstance(call, ast.Call) or prop.end_lineno - prop.lineno > 8:
        return
    if isinstance(call.func, ast.Name) and call.func.id == target:
        return [prop]
    ref = call.func
    if not isinstance(ref, ast.Attribute) or not isinstance(ref.value, ast.Name) or ref.value.id != "self":
        return
    init = _unique_method(cls, "__init__")
    if not init:
        return
    writes = [
        n
        for n in local_nodes(init)
        if isinstance(n, ast.Attribute)
        and n.attr == ref.attr
        and isinstance(n.value, ast.Name)
        and n.value.id == "self"
        and not isinstance(n.ctx, ast.Load)
    ]
    if len(writes) != 1:
        return
    for stmt in init.body:
        if (
            isinstance(stmt, ast.Assign)
            and stmt.targets == writes
            and isinstance(stmt.value, ast.Name)
            and stmt.value.id == target
        ):
            return [prop, stmt]


def _neighbors(cite, path, cls, fn, row, functions, local_nodes, deadline):
    for key, at, indirect in _method_calls(fn, local_nodes):
        if time.monotonic() >= deadline:
            return
        if indirect:
            # A same-file client with a matching name isn't proof of dispatch.
            if key != fn.name:
                continue
            nearby = [
                (sym, body)
                for p, sym, body, _ in functions
                if p == path and sym.endswith("." + key) and body is not fn
            ]
            if len(nearby) == 1:
                sym, body = nearby[0]
                sites = _factory(cls, indirect, sym.partition(".")[0], local_nodes)
                refs = []
                for site in sites or ():
                    start = min([site.lineno, *(d.lineno for d in getattr(site, "decorator_list", ()))])
                    proof = cite(
                        "design", "factory_witness", path, start, site.end_lineno, require_end=site.end_lineno
                    )
                    if not proof:
                        return
                    refs.append(proof["source_id"])
                cite(
                    "design",
                    "delegate_factory_candidate" if refs else "delegate_name_candidate",
                    path,
                    body.lineno,
                    min(body.end_lineno, body.lineno + 12),
                    symbol=sym,
                    caller_source_id=row["source_id"],
                    called_at=at,
                    factory_source_ids=refs,
                    identity_unverified=True,
                )
            continue
        helper = _unique_method(cls, key)
        if not helper or helper is fn or not key.startswith("_"):
            continue
        proof = cite(
            "design",
            "override_helper",
            path,
            helper.lineno,
            min(helper.end_lineno, helper.lineno + 32),
            symbol=cls.name + "." + key,
            caller_source_id=row["source_id"],
            called_at=at,
            identity_unverified=True,
        )
        if not proof:
            return
        consumers = []
        for other in cls.body:
            if time.monotonic() >= deadline:
                return
            if not isinstance(other, (ast.FunctionDef, ast.AsyncFunctionDef)) or other in (fn, helper):
                continue
            for name, line, nested in _method_calls(other, local_nodes):
                if name == key and not nested:
                    # A direct return exposes changes in the helper's return type
                    # to callers. Don't let a cleanup call hide that contract.
                    returned = any(
                        isinstance(n, ast.Return)
                        and isinstance(n.value, ast.Call)
                        and isinstance(n.value.func, ast.Attribute)
                        and n.value.func.attr == key
                        and isinstance(n.value.func.value, ast.Name)
                        and n.value.func.value.id == "self"
                        and n.lineno == n.value.lineno == line
                        for n in local_nodes(other)
                    )
                    consumers.append((not returned, line, other))
        for ignored, line, other in sorted(consumers, key=lambda t: t[:2])[:2]:
            cite(
                "impact",
                "shared_helper_caller",
                path,
                max(other.lineno, line - 6),
                min(other.end_lineno, line + 3),
                at=line,
                symbol=cls.name + "." + other.name,
                shared_symbol=cls.name + "." + key,
                helper_source_id=proof["source_id"],
                identity_unverified=True,
                direct_return=not ignored,
            )
        return


def collect_overrides(cite, roots, functions, imports, resolve, local_nodes, limit, deadline, scan):
    """Expose competing implementations before spending spare space on helper callers."""
    pending = []
    for path, name, fn, source in roots:
        owner = resolve(path, name.partition(".")[0])
        if not owner or not isinstance(owner[1], ast.ClassDef) or _unique_method(owner[1], fn.name) is not fn:
            continue
        for p, sym, body, _ in functions:
            if time.monotonic() >= deadline:
                scan["stopped_reason"] = "time_budget"
                return
            if body is fn or body.name != fn.name or "." not in sym:
                continue
            target = resolve(p, sym.partition(".")[0])
            if not target or not isinstance(target[1], ast.ClassDef):
                continue
            cls = target[1]
            trail = _lineage(p, cls, owner[1], resolve)
            if not trail or _unique_method(cls, fn.name) is not body:
                continue
            if len(pending) >= min(8, 2 * limit):
                scan["override_limit"] = True
                break
            parent_header = cite("design", "inheritance_witness", path, owner[1].lineno, owner[1].lineno)
            if not parent_header:
                return
            chain = [parent_header["source_id"]]
            for loc, child, key in reversed(trail):
                binding = imports[loc].get(key, ())
                sites = [(child.lineno, child.bases[0].end_lineno)]
                if binding:
                    stmt = binding[0][0]
                    sites.insert(0, (stmt.lineno, stmt.end_lineno))
                for start, end in sites:
                    proof = cite("design", "inheritance_witness", loc, start, end, require_end=end)
                    if not proof:
                        return
                    chain.append(proof["source_id"])
            end = min(body.end_lineno, body.lineno + 30)
            row = cite(
                "design",
                "method_override_candidate",
                p,
                body.lineno,
                end,
                at=body.lineno,
                require_end=end,
                symbol=sym,
                base_source_id=source,
                inheritance_source_ids=chain,
                identity_unverified=True,
                body_cut=end < body.end_lineno,
            )
            if not row:
                return
            pending.append((p, cls, body, row))
    for p, cls, body, row in pending:
        if not row["body_cut"]:
            _neighbors(cite, p, cls, body, row, functions, local_nodes, deadline)

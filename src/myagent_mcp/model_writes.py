"""Conservative source witnesses for model writes, not a runtime ORM resolver."""

import ast
from collections import Counter
from typing import NamedTuple


def parameter_updates(fn, nodes):
    """Keyword writes through an unchanged parameter; its runtime type is unknown."""
    params = {arg.arg for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)} - {"self", "cls"}
    params.difference_update(
        n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))
    )
    params.difference_update(n.asname or n.name.split(".")[0] for n in nodes if isinstance(n, ast.alias))
    params.difference_update(
        n.name for n in nodes if isinstance(n, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar))
    )
    params.difference_update(
        n.name
        for n in ast.walk(fn)
        if n is not fn and isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    )
    for call in nodes:
        if (
            not isinstance(call, ast.Call)
            or not isinstance(call.func, ast.Attribute)
            or call.func.attr != "update"
            or call.args
            or any(kw.arg is None for kw in call.keywords)
            or len(call.keywords) > 8
        ):
            continue
        obj = call.func.value
        if isinstance(obj, ast.Name) and obj.id in params:
            keys = {kw.arg for kw in call.keywords if kw.arg}
            if keys:
                yield obj.id, keys, call


class Write(NamedTuple):
    path: str
    model: tuple
    field: str
    operation: str
    site: ast.AST
    via: tuple = ()


def relations(models, fields, resolve):
    """Only an explicit, uniquely resolved forward relation can change the owner."""
    result = {}
    for owner in models:
        path, cls, _ = owner
        for key, stmt in fields(cls):
            call = stmt.value
            if not isinstance(call, ast.Call) or not call.args:
                continue
            if getattr(call.func, "attr", getattr(call.func, "id", None)) not in {
                "ForeignKey",
                "ForeignKeyField",
                "OneToOneField",
            }:
                continue
            ref = call.args[0]
            if isinstance(ref, ast.Name):
                name = ref.id
            elif isinstance(ref, ast.Constant) and isinstance(ref.value, str):
                prefix, _, name = ref.value.rpartition(".")
                if prefix and prefix not in path.split("/")[:-1]:
                    continue
            else:
                continue
            target = resolve(path, name)
            if target in models:
                result[owner, key] = (target, (path, stmt))
    return result


def _root(call, bindings, resolve):
    # Whitelist query-preserving operations: values(), arbitrary factories etc. are not records.
    obj = call.func.value
    for _ in range(10):
        if (
            isinstance(obj, ast.Call)
            and isinstance(obj.func, ast.Attribute)
            and obj.func.attr
            in {
                "filter",
                "exclude",
                "select_related",
                "select_for_update",
                "prefetch_related",
                "order_by",
                "all",
            }
        ):
            obj = obj.func.value
        else:
            break
    if isinstance(obj, ast.Attribute) and obj.attr == "objects":
        obj = obj.value
    if isinstance(obj, ast.Name) and obj.id not in bindings:
        return resolve(obj.id)


def model_writes(path, fn, nodes, resolve, relations, helper_fields=None):
    """Single-assignment record handles; never infer a model from a variable's spelling."""
    bindings = Counter(
        n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))
    )
    bindings.update(n.arg for n in ast.walk(fn.args) if isinstance(n, ast.arg))
    bindings.update(n.asname or n.name.split(".")[0] for n in nodes if isinstance(n, ast.alias))
    bindings.update(n.name for n in nodes if isinstance(n, ast.ExceptHandler) and n.name)
    bindings.update(n.name for n in nodes if isinstance(n, (ast.MatchAs, ast.MatchStar)) and n.name)
    bindings.update(
        n.name
        for n in ast.walk(fn)
        if n is not fn and isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    )
    handles = {}
    helpers = {}

    def record(expr):
        if isinstance(expr, ast.Name):
            return handles.get(expr.id)
        if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
            base = handles.get(expr.value.id)
            if base and len(base[1]) == 1 and (link := relations.get((base[0], expr.attr))):
                return link[0], (*base[1], link[1])

    for n in nodes:
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            dest = n.target if isinstance(n, ast.AnnAssign) else n.targets[0]
            if not isinstance(dest, ast.Name) or bindings[dest.id] != 1:
                continue
            expr = n.value.value if isinstance(n.value, ast.Await) else n.value
            if (
                isinstance(expr, ast.Call)
                and isinstance(expr.func, ast.Attribute)
                and expr.func.attr in {"get", "get_or_none", "first", "last", "create"}
            ):
                if model := _root(expr, bindings, resolve):
                    handles[dest.id] = model, ((path, n),)
            elif isinstance(expr, ast.Attribute) and (origin := record(expr)):
                handles[dest.id] = origin[0], (*origin[1], (path, n))
            elif (
                isinstance(expr, ast.Call)
                and isinstance(expr.func, ast.Name)
                and expr.func.id not in bindings
            ):
                helpers[dest.id] = expr.func.id
        elif isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store):
            if origin := record(n.value):
                yield Write(path, origin[0], n.attr, "assign", n, origin[1])
            elif helper_fields is not None and isinstance(n.value, ast.Name) and n.value.id in helpers:
                helper_fields[helpers[n.value.id]].add(n.attr)
        elif (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr in ("create", "update")
        ):
            if model := _root(n, bindings, resolve):
                for kw in n.keywords:
                    if kw.arg:
                        yield Write(path, model, kw.arg, n.func.attr, n)

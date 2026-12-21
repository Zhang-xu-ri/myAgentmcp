"""Static Django URLconf candidates; never import or execute project code."""

from __future__ import annotations

import ast
from pathlib import PurePosixPath

from myagent.relationship_inference import HTTP_METHODS, canonical_api_route, join_api_paths


def _name(node: ast.AST | None) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _name(node.value)
        return f"{parent}.{node.attr}" if parent else ""
    return ""


def _module(path: str) -> str:
    module = str(PurePosixPath(path).with_suffix("")).replace("/", ".")
    return module.removesuffix(".__init__")


def _module_binding_counts(tree: ast.Module) -> dict[str, int]:
    """Count module bindings, excluding ordinary function/class-local stores."""
    counts: dict[str, int] = {}
    pending: list[ast.AST] = list(tree.body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            counts[node.name] = counts.get(node.name, 0) + 1
            globals_written = {name for child in ast.walk(node) if isinstance(child, ast.Global) for name in child.names}
            for child in ast.walk(node):
                if isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)) and child.id in globals_written:
                    counts[child.id] = counts.get(child.id, 0) + 1
            pending.extend(node.decorator_list)
            continue
        if isinstance(node, (ast.Lambda, ast.comprehension)):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                name = alias.asname or (alias.name.split(".", 1)[0] if isinstance(node, ast.Import) else alias.name)
                counts[name] = counts.get(name, 0) + 1
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            counts[node.id] = counts.get(node.id, 0) + 1
        pending.extend(ast.iter_child_nodes(node))
    return counts


def django_imports(path: str, tree: ast.Module) -> dict[str, str]:
    """Only non-rebound runtime module imports can identify Django factories."""
    imports: dict[str, str] = {}
    counts = _module_binding_counts(tree)
    for statement in tree.body:
        if isinstance(statement, ast.Import):
            for alias in statement.names:
                local = alias.asname or alias.name.split(".", 1)[0]
                imports[local] = alias.name if alias.asname else local
        elif isinstance(statement, ast.ImportFrom):
            package = _module(path).split(".")
            if not path.replace("\\", "/").endswith("/__init__.py"):
                package = package[:-1]
            if statement.level:
                package = package[:len(package) - statement.level + 1]
                target = ".".join((*package, *(statement.module or "").split("."))).strip(".")
            else:
                target = statement.module or ""
            for alias in statement.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                imports[local] = f"{target}.{alias.name}".strip(".")
    return {name: target for name, target in imports.items() if counts.get(name) == 1}


def django_url_routes(
    sources: dict[str, tuple[str, str]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, set[str]]]:
    """Return cleanup declarations, expanded routes with witnesses, diagnostics.

    Unmounted literal URLconfs are candidates when no literal ROOT_URLCONF is
    available. They are not proof that a deployed Django process uses them.
    """
    trees: dict[str, ast.Module] = {}
    imports: dict[str, dict[str, str]] = {}
    modules: dict[str, list[str]] = {}
    functions: dict[str, tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = {}
    declarations: list[dict[str, object]] = []
    diagnostics: dict[str, set[str]] = {}
    configs: dict[str, ast.AST] = {}
    explicit_roots: set[str] = set()
    root_evidence: dict[str, list[tuple[str, str, int]]] = {}
    root_declared = False

    def unresolved(path: str, message: str, child: str | None = None) -> None:
        diagnostics.setdefault(path, set()).add(message)
        if child:
            diagnostics.setdefault(child, set()).add(message)

    def resolve(path: str, spelling: str) -> str:
        root, separator, suffix = spelling.partition(".")
        target = imports[path].get(root, f"{_module(path)}.{root}")
        return f"{target}.{suffix}" if separator else target

    for path, (source, _digest) in sources.items():
        try:
            tree = ast.parse(source, filename=path)
        except (SyntaxError, ValueError):
            continue
        trees[path] = tree
        imports[path] = django_imports(path, tree)
        bindings = _module_binding_counts(tree)
        modules.setdefault(_module(path), []).append(path)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and bindings.get(node.name) == 1:
                functions[f"{_module(path)}.{node.name}"] = (path, node)
        assignments: list[ast.AST] = []
        root_assignments = []
        for node in tree.body:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
            if any(isinstance(target, ast.Name) and target.id == "urlpatterns" for target in targets):
                assignments.append(node.value)
            if any(isinstance(target, ast.Name) and target.id == "ROOT_URLCONF" for target in targets):
                root_assignments.append(node)
        if bindings.get("ROOT_URLCONF"):
            root_declared = True
            if bindings["ROOT_URLCONF"] == 1 and len(root_assignments) == 1:
                root = root_assignments[0]
                if isinstance(root.value, ast.Constant) and isinstance(root.value.value, str):
                    explicit_roots.add(root.value.value)
                    root_evidence.setdefault(root.value.value, []).append((path, sources[path][1], root.lineno))
                else:
                    unresolved(path, "Django ROOT_URLCONF is dynamic")
            else:
                unresolved(path, "Django ROOT_URLCONF is conditional or rebound")
        mutated = any(
            (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and _name(node.func.value) == "urlpatterns")
            or (isinstance(node, ast.Subscript) and _name(node.value) == "urlpatterns" and isinstance(node.ctx, (ast.Store, ast.Del)))
            for node in ast.walk(tree)
        )
        if bindings.get("urlpatterns"):
            if bindings["urlpatterns"] == 1 and len(assignments) == 1 and isinstance(assignments[0], (ast.List, ast.Tuple)) and not mutated:
                configs[path] = assignments[0]
            else:
                unresolved(path, "Django urlpatterns is dynamic, conditional, or rebound")
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and resolve(path, _name(node.func)) in {"django.urls.path", "django.urls.re_path", "django.conf.urls.url"}:
                declarations.append({"file_path": path, "line": node.lineno, "cleanup_only": True})

    def target_config(path: str, node: ast.AST | None) -> str | None:
        if isinstance(node, ast.Tuple) and len(node.elts) == 2:
            node = node.elts[0]  # app_name and namespace do not alter URL paths.
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            target = node.value
        elif _name(node):
            target = resolve(path, _name(node))
            target = target.removesuffix(".urlpatterns")
        else:
            return None
        paths = modules.get(target, [])
        return paths[0] if len(paths) == 1 else None

    def view_methods(path: str, handler: str) -> tuple[list[str], list[tuple[str, str, int]]] | None:
        definition = functions.get(handler)
        if definition is None:
            unresolved(path, f"Django view {handler} has no indexed function definition")
            return None
        view_path, node = definition
        methods = {"get"}
        restricted_seen = False
        witnesses: list[tuple[str, str, int]] = []
        for decorator in node.decorator_list:
            callee = decorator.func if isinstance(decorator, ast.Call) else decorator
            target = resolve(view_path, _name(callee))
            if target == "django.views.decorators.http.require_GET":
                restricted = {"get"}
            elif target == "django.views.decorators.http.require_POST":
                restricted = {"post"}
            elif target == "django.views.decorators.http.require_safe":
                restricted = {"get", "head"}
            elif target in {"django.views.decorators.http.require_http_methods", "rest_framework.decorators.api_view"}:
                argument = decorator.args[0] if isinstance(decorator, ast.Call) and decorator.args else None
                if not isinstance(argument, (ast.List, ast.Tuple)) or not all(
                    isinstance(item, ast.Constant) and isinstance(item.value, str) and item.value.casefold() in HTTP_METHODS
                    for item in argument.elts
                ):
                    unresolved(path, f"Django view {handler} has dynamic HTTP methods", view_path)
                    return None
                restricted = {item.value.casefold() for item in argument.elts}
            else:
                continue
            if not restricted_seen:
                methods = set(HTTP_METHODS)
                restricted_seen = True
            methods &= restricted
            witnesses.append((view_path, sources[view_path][1], decorator.lineno))
        return sorted(methods), witnesses

    local_routes: dict[str, list[dict[str, object]]] = {}
    children: dict[str, list[tuple[str, str, int]]] = {}
    registered: set[str] = set()

    def parse_patterns(path: str, patterns: ast.AST, prefix: str = "", inline_witnesses: tuple[int, ...] = ()) -> None:
        if len(inline_witnesses) >= 32:
            unresolved(path, "Django inline include exceeds 32 levels")
            return
        if not isinstance(patterns, (ast.List, ast.Tuple)):
            unresolved(path, "Django include has dynamic inline urlpatterns")
            return
        for node in patterns.elts:
            if not isinstance(node, ast.Call):
                unresolved(path, f"Django URL pattern at line {node.lineno} is dynamic")
                continue
            factory = resolve(path, _name(node.func))
            if factory not in {"django.urls.path", "django.urls.re_path", "django.conf.urls.url"}:
                unresolved(path, f"Django URL pattern at line {node.lineno} has an unresolved factory")
                continue
            route_node = node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg == "route"), None)
            view = node.args[1] if len(node.args) > 1 else next((kw.value for kw in node.keywords if kw.arg == "view"), None)
            is_include = isinstance(view, ast.Call) and resolve(path, _name(view.func)) == "django.urls.include"
            child_node = view.args[0] if is_include and view.args else next((kw.value for kw in view.keywords if kw.arg == "arg"), None) if is_include else None
            child = target_config(path, child_node) if is_include else None
            if child:
                registered.add(child)
            if factory != "django.urls.path":
                unresolved(path, f"Django regex URL at line {node.lineno} requires investigation", child)
                continue
            if not isinstance(route_node, ast.Constant) or not isinstance(route_node.value, str) or any(kw.arg is None for kw in node.keywords):
                unresolved(path, f"Django URL at line {node.lineno} has a dynamic path or kwargs", child)
                continue
            route_path = join_api_paths(prefix, route_node.value)
            if is_include:
                if any(kw.arg is None for kw in view.keywords):
                    unresolved(path, f"Django include at line {node.lineno} has dynamic kwargs", child)
                elif isinstance(child_node, (ast.List, ast.Tuple)) and (isinstance(child_node, ast.List) or not child_node.elts or isinstance(child_node.elts[0], ast.Call)):
                    parse_patterns(path, child_node, route_path, (*inline_witnesses, node.lineno))
                elif isinstance(child_node, ast.Tuple) and len(child_node.elts) == 2 and isinstance(child_node.elts[0], (ast.List, ast.Tuple)):
                    parse_patterns(path, child_node.elts[0], route_path, (*inline_witnesses, node.lineno))
                elif child and child in configs:
                    children.setdefault(path, []).append((child, route_path, node.lineno))
                else:
                    unresolved(path, f"Django include at line {node.lineno} has an unresolved URLconf", child)
                continue
            spelling = _name(view)
            if not spelling:
                unresolved(path, f"Django view at line {node.lineno} is dynamic or class-based")
                continue
            handler = resolve(path, spelling)
            result = view_methods(path, handler)
            if result is None:
                continue
            methods, view_witnesses = result
            for method in methods:
                local_routes.setdefault(path, []).append({
                    "file_path": path, "file_hash": sources[path][1], "line": node.lineno,
                    "route": canonical_api_route(method, route_path), "handler": handler,
                    "confidence": 0.9, "provenance": "python-ast:django-urlconf",
                    "witnesses": [(path, sources[path][1], line) for line in (*inline_witnesses, node.lineno)] + view_witnesses,
                })

    for path, patterns in configs.items():
        parse_patterns(path, patterns)
    roots: list[str] = []
    if root_declared:
        for module in sorted(explicit_roots):
            paths = modules.get(module, [])
            if len(paths) == 1 and paths[0] in configs:
                roots.append(paths[0])
            else:
                for path, tree in trees.items():
                    if any(isinstance(node, ast.Name) and node.id == "ROOT_URLCONF" for node in ast.walk(tree)):
                        unresolved(path, f"Django ROOT_URLCONF {module} has no indexed literal urlpatterns")
    else:
        roots = sorted(set(configs) - registered)
    # Even a closed include cycle with no root must surface its uncertainty.
    for start in configs:
        stack = [(start, (start,))]
        inspected = 0
        while stack:
            inspected += 1
            if inspected > 1024:
                unresolved(start, "Django include expansion exceeded 1024 paths")
                return declarations, [], diagnostics
            parent, seen = stack.pop()
            for child, _prefix, line in children.get(parent, []):
                if child in seen or len(seen) >= 32:
                    unresolved(parent, f"Django include at line {line} has a cycle or exceeds 32 levels", child)
                else:
                    stack.append((child, (*seen, child)))
            if len(stack) > 1024:
                unresolved(start, "Django include expansion exceeded 1024 pending paths")
                return declarations, [], diagnostics
    expanded: list[dict[str, object]] = []
    queue = [(root, "", (root,), tuple(root_evidence.get(_module(root), ()))) for root in roots]
    inspected = 0
    while queue:
        inspected += 1
        if inspected > 1024:
            unresolved(queue[-1][0], "Django include expansion exceeded 1024 paths")
            return declarations, [], diagnostics
        parent, prefix, seen, witnesses = queue.pop()
        for local in local_routes.get(parent, []):
            method, _separator, path = str(local["route"]).partition(" ")
            expanded.append({**local, "route": canonical_api_route(method, join_api_paths(prefix, path)), "witnesses": [*witnesses, *local["witnesses"]]})
            if len(expanded) >= 1024:
                unresolved(parent, "Django URL expansion exceeded 1024 route records")
                return declarations, [], diagnostics
        for child, child_prefix, line in children.get(parent, []):
            if child in seen or len(seen) >= 32:
                continue
            queue.append((child, join_api_paths(prefix, child_prefix), (*seen, child), (*witnesses, (parent, sources[parent][1], line))))
    return declarations, expanded, diagnostics

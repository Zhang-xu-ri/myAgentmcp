"""Source witnesses for calls through explicitly constructed instance fields."""
from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ConstructorReceiverCall:
    owner: str
    source: str
    raw_endpoint: str
    constructor: str
    binding_line: int
    call_line: int


@dataclass(frozen=True)
class ParameterReceiverCall:
    source: str
    raw_endpoint: str
    annotated_class: str
    annotation_line: int
    call_line: int


@dataclass(frozen=True)
class FactoryReceiverCall:
    """A bounded witness for ``factory().method()`` dispatch.

    This is intentionally narrower than general return-value inference.  The
    factory must have one direct constructor return and an explicit nominal
    return annotation; callers using branches, aliases, or dynamic values are
    left unresolved for the investigation layer.
    """

    source: str
    factory: str
    factory_symbol: str
    constructor: str
    return_annotation: str
    method: str
    factory_line: int
    annotation_line: int
    call_line: int
    factory_file_path: str
    factory_file_hash: str


@dataclass(frozen=True)
class FactoryReturnProof:
    """A source-bound proof for one explicit nominal factory return."""

    qualified_name: str
    constructor: str
    return_annotation: str
    factory_line: int
    annotation_line: int
    file_path: str
    file_hash: str


def _name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _name(node.value)
        return f"{parent}.{node.attr}" if parent else ""
    return ""


def _parameters(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    return {arg.arg for arg in (
        *node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs,
        *([node.args.vararg] if node.args.vararg else []),
        *([node.args.kwarg] if node.args.kwarg else []),
    )}


def _scope_nodes(function: ast.FunctionDef | ast.AsyncFunctionDef) -> Iterator[ast.AST]:
    def walk(node: ast.AST) -> Iterator[ast.AST]:
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        for child in ast.iter_child_nodes(node):
            yield from walk(child)
    for statement in function.body:
        yield from walk(statement)


def _scope_bindings(function: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    result = _parameters(function)
    for node in _scope_nodes(function):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            result.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            result.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            result.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
    return result


def _field_nodes(method: ast.FunctionDef | ast.AsyncFunctionDef, receiver: str) -> Iterator[ast.AST]:
    def walk(node: ast.AST) -> Iterator[ast.AST]:
        if isinstance(node, (ast.ClassDef, ast.Lambda)):
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and receiver in _scope_bindings(node):
            return
        yield node
        for child in ast.iter_child_nodes(node):
            yield from walk(child)
    for statement in method.body:
        yield from walk(statement)


def _module_bindings(tree: ast.Module, module: str) -> tuple[Counter, dict[str, str]]:
    counts: Counter[str] = Counter()
    targets: dict[str, str] = {}

    class Collector(ast.NodeVisitor):
        def visit_Import(self, node: ast.Import) -> None:
            for alias in node.names:
                local = alias.asname or alias.name.split(".")[0]
                counts[local] += 1
                targets[local] = alias.name if alias.asname else local

        def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
            prefix = module.split(".")[:-node.level] if node.level else []
            suffix = node.module.split(".") if node.module else []
            owner = ".".join((*prefix, *suffix)) if node.level else node.module or ""
            for alias in node.names:
                local = alias.asname or alias.name
                counts[local] += 1
                targets[local] = f"{owner}.{alias.name}".strip(".")

        def visit_Name(self, node: ast.Name) -> None:
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                counts[node.id] += 1

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            counts[node.name] += 1
            targets[node.name] = f"{module}.{node.name}"

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            counts[node.name] += 1

        visit_AsyncFunctionDef = visit_FunctionDef

    Collector().visit(tree)
    return counts, targets


def _annotation_name(node: ast.AST | None) -> str:
    """Return a simple annotation spelling, including quoted annotations."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            parsed = ast.parse(node.value, mode="eval").body
        except (SyntaxError, ValueError):
            return ""
        return _name(parsed)
    return _name(node) if node is not None else ""


def _factory_target(
    spelling: str,
    *,
    module: str,
    counts: Counter,
    targets: dict[str, str],
    local_classes: set[str],
) -> str | None:
    """Resolve one unambiguous local/imported class spelling."""
    root, separator, suffix = spelling.partition(".")
    if not root or counts[root] != 1:
        return None
    if separator:
        imported = targets.get(root)
        if not imported:
            return None
        return f"{imported}.{suffix}" if suffix else imported
    if root in local_classes:
        return f"{module}.{root}"
    imported = targets.get(root)
    return imported if imported else None


def factory_return_proofs(
    tree: ast.Module, module: str, file_path: str, file_hash: str
) -> Iterator[FactoryReturnProof]:
    """Yield source-bound proofs for simple module-level factory functions."""
    counts, targets = _module_bindings(tree, module)
    local_classes = {
        statement.name for statement in tree.body if isinstance(statement, ast.ClassDef)
    }
    if any(
        (isinstance(node, ast.Call) and _name(node.func) in {
            "exec", "eval", "setattr", "delattr", "globals",
        })
        or (isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names))
        for node in ast.walk(tree)
    ):
        return

    for statement in tree.body:
        if not isinstance(statement, ast.FunctionDef) or statement.decorator_list:
            continue
        if statement.returns is None:
            continue
        direct_returns = [item for item in statement.body if isinstance(item, ast.Return)]
        if len(direct_returns) != 1:
            continue
        # A direct return is the only executable statement accepted.  A
        # leading docstring is harmless and remains part of the source proof.
        executable = [
            item for item in statement.body
            if not (isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant)
                    and isinstance(item.value.value, str))
            and not isinstance(item, ast.Pass)
        ]
        if executable != direct_returns:
            continue
        returned = direct_returns[0].value
        if (
            not isinstance(returned, ast.Call)
            or returned.args
            or returned.keywords
        ):
            continue
        constructor_spelling = _name(returned.func)
        annotation_spelling = _annotation_name(statement.returns)
        if not constructor_spelling or not annotation_spelling:
            continue
        constructor = _factory_target(
            constructor_spelling,
            module=module,
            counts=counts,
            targets=targets,
            local_classes=local_classes,
        )
        annotation = _factory_target(
            annotation_spelling,
            module=module,
            counts=counts,
            targets=targets,
            local_classes=local_classes,
        )
        if not constructor or not annotation:
            continue
        # A module-level rebind or a nested global assignment invalidates the
        # function identity even if the declaration itself is unique.
        if counts[statement.name] != 1 or any(
            isinstance(node, ast.Attribute)
            and node.attr == statement.name
            and isinstance(node.ctx, (ast.Store, ast.Del))
            for node in ast.walk(tree)
        ):
            continue
        yield FactoryReturnProof(
            qualified_name=f"{module}.{statement.name}",
            constructor=constructor,
            return_annotation=annotation,
            factory_line=statement.lineno,
            annotation_line=int(getattr(statement.returns, "lineno", statement.lineno)),
            file_path=file_path,
            file_hash=file_hash,
        )


def factory_receiver_calls(
    tree: ast.Module,
    module: str,
    factory_proofs: Sequence[FactoryReturnProof] = (),
) -> Iterator[FactoryReceiverCall]:
    """Yield calls through unique local or explicitly imported factory proofs.

    Imported identities may use a package prefix that differs from the
    source-relative index namespace. A suffix match is accepted only when it
    selects one proof from one source file.
    """
    if not factory_proofs:
        factory_proofs = tuple(factory_return_proofs(tree, module, "", ""))
    if any(
        (isinstance(node, ast.Call) and _name(node.func) in {
            "exec", "eval", "setattr", "delattr", "globals",
        })
        or (isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names))
        for node in ast.walk(tree)
    ):
        return
    counts, targets = _module_bindings(tree, module)
    local_factory_candidates: dict[str, list[FactoryReturnProof]] = {}
    for proof in factory_proofs:
        if (
            proof.qualified_name.startswith(module + ".")
            and proof.qualified_name.count(".") == module.count(".") + 1
        ):
            local_factory_candidates.setdefault(
                proof.qualified_name.rsplit(".", 1)[-1], []
            ).append(proof)

    def callable_nodes() -> Iterator[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str]]:
        for statement in tree.body:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                yield statement, f"{module}.{statement.name}"
            elif isinstance(statement, ast.ClassDef):
                for item in statement.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        yield item, f"{module}.{statement.name}.{item.name}"

    for function, source in callable_nodes():
        local_bindings = _scope_bindings(function)
        for node in _scope_nodes(function):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            receiver = node.func.value
            if not isinstance(receiver, ast.Call) or receiver.args or receiver.keywords:
                continue
            spelling = _name(receiver.func)
            root = spelling.partition(".")[0]
            if not spelling or root in local_bindings or counts[root] != 1:
                continue
            local_candidates = (
                local_factory_candidates.get(spelling, [])
                if "." not in spelling else []
            )
            if local_candidates:
                candidates = local_candidates
                factory_symbol = local_candidates[0].qualified_name
            else:
                target = _factory_target(
                    spelling,
                    module=module,
                    counts=counts,
                    targets=targets,
                    local_classes=set(),
                )
                if target is None:
                    continue
                candidates = [
                    proof for proof in factory_proofs
                    if proof.qualified_name == target
                    or proof.qualified_name.endswith("." + target)
                ]
                identities = {
                    (proof.qualified_name, proof.file_path) for proof in candidates
                }
                if len(identities) != 1:
                    continue
                factory_symbol = target
            if len(candidates) != 1:
                continue
            proof = candidates[0]
            yield FactoryReceiverCall(
                source=source,
                factory=spelling,
                factory_symbol=factory_symbol,
                constructor=proof.constructor,
                return_annotation=proof.return_annotation,
                method=node.func.attr,
                factory_line=proof.factory_line,
                annotation_line=proof.annotation_line,
                call_line=node.lineno,
                factory_file_path=proof.file_path,
                factory_file_hash=proof.file_hash,
            )


def _classes(tree: ast.Module, module: str) -> Iterator[tuple[ast.ClassDef, str]]:
    def walk(node: ast.AST, owner: str) -> Iterator[tuple[ast.ClassDef, str]]:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            owner = f"{owner}.{node.name}"
        if isinstance(node, ast.ClassDef):
            yield node, owner
        for child in ast.iter_child_nodes(node):
            yield from walk(child, owner)
    yield from walk(tree, module)


def _receiver(method: ast.FunctionDef | ast.AsyncFunctionDef) -> str | None:
    if any((_name(item) or "").rsplit(".", 1)[-1] in {"staticmethod", "classmethod"}
           for item in method.decorator_list):
        return None
    args = (*method.args.posonlyargs, *method.args.args)
    return args[0].arg if args else None


def _field_mutations(cls: ast.ClassDef):
    writes: Counter[str] = Counter()
    dynamic: set[str] = set()
    all_dynamic = False
    methods = [item for item in cls.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))]
    descriptors = {item.name for item in methods}
    for statement in cls.body:
        if isinstance(statement, ast.Assign):
            descriptors.update(target.id for target in statement.targets if isinstance(target, ast.Name))
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None and isinstance(statement.target, ast.Name):
            descriptors.add(statement.target.id)
    for method in methods:
        receiver = _receiver(method)
        if not receiver:
            continue
        for node in _field_nodes(method, receiver):
            if (isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del))
                and _name(node.value) == receiver):
                writes[node.attr] += 1
            if isinstance(node, ast.Call):
                called = _name(node.func)
                if called.rsplit(".", 1)[-1] in {"setattr", "delattr", "__setattr__", "__delattr__"}:
                    arguments = ([node.func.value, *node.args] if isinstance(node.func, ast.Attribute)
                                 and _name(node.func.value) == receiver else node.args)
                    if arguments and _name(arguments[0]) == receiver:
                        if len(arguments) > 1 and isinstance(arguments[1], ast.Constant) and isinstance(arguments[1].value, str):
                            dynamic.add(arguments[1].value)
                        else:
                            all_dynamic = True
                if called.startswith(receiver + ".__dict__.") and called.rsplit(".", 1)[-1] in {
                    "update", "clear", "pop", "popitem", "setdefault", "__setitem__", "__delitem__",
                }:
                    all_dynamic = True
            if isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
                if _name(node.value) == receiver + ".__dict__":
                    all_dynamic = True
                if (isinstance(node.value, ast.Call) and _name(node.value.func) == "vars"
                    and node.value.args and _name(node.value.args[0]) == receiver):
                    all_dynamic = True
    return writes, dynamic, all_dynamic, descriptors


def receiver_subclass_mutations(tree: ast.Module, module: str) -> dict[str, tuple[set[str], bool]]:
    """Known subclass mutations must prevent narrowing an inherited method."""
    result = {}
    for cls, owner in _classes(tree, module):
        writes, dynamic, all_dynamic, descriptors = _field_mutations(cls)
        initializers = [item for item in cls.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and item.name == "__init__"]
        preserves_initializer = not initializers or (
            len(initializers) == 1 and any(
                isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
                and isinstance(statement.value.func, ast.Attribute) and statement.value.func.attr == "__init__"
                and isinstance(statement.value.func.value, ast.Call) and _name(statement.value.func.value.func) == "super"
                for statement in initializers[0].body
            )
        )
        hooks = any(isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and item.name in {"__getattr__", "__getattribute__", "__setattr__"} for item in cls.body)
        result[owner] = (set(writes) | dynamic | descriptors,
                         all_dynamic or hooks or not preserves_initializer or len(cls.bases) > 1)
    return result


def nominal_constructor_classes(tree: ast.Module, module: str) -> dict[str, bool]:
    return {owner: not cls.decorator_list and not any(keyword.arg == "metaclass" for keyword in cls.keywords)
            and not any(isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == "__new__"
                        for item in cls.body) for cls, owner in _classes(tree, module)}


def parameter_receiver_calls(tree: ast.Module, module: str) -> Iterator[ParameterReceiverCall]:
    """Collect stable, simple nominal parameter annotations and direct calls.

    Only module-level functions and methods of module-level classes are
    supported. Nested annotation scopes, strings, unions, generics, conditional
    imports, rebound names, and dynamic receiver changes stay unproven.
    """
    counts, targets = _module_bindings(tree, module)
    direct_names = set()
    for statement in tree.body:
        if isinstance(statement, ast.ClassDef):
            direct_names.add(statement.name)
        elif isinstance(statement, (ast.Import, ast.ImportFrom)):
            direct_names.update(alias.asname or alias.name.split(".")[0]
                                for alias in statement.names if alias.name != "*")
    # A nested global write can also invalidate a seemingly unique import.
    global_writes = {name for node in ast.walk(tree) if isinstance(node, ast.Global)
                     for name in node.names}
    if any(isinstance(node, ast.Call) and _name(node.func) in {"exec", "eval"}
           or isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names)
           for node in ast.walk(tree)):
        return

    functions = []
    for statement in tree.body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append((statement, f"{module}.{statement.name}"))
        elif isinstance(statement, ast.ClassDef):
            functions.extend((method, f"{module}.{statement.name}.{method.name}")
                             for method in statement.body
                             if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)))
    for function, source in functions:
        scope_nodes = tuple(_scope_nodes(function))
        for argument in (*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs):
            raw = _name(argument.annotation) if argument.annotation is not None else ""
            root, separator, suffix = raw.partition(".")
            if not root or counts[root] != 1 or root not in direct_names or root in global_writes:
                continue
            target = targets.get(root)
            if not target:
                continue
            receiver = argument.arg
            # Function/class declarations, imports, exception and match aliases
            # are bindings even though their AST contains no Name(Store).
            rebound = any(
                isinstance(node, ast.Name) and node.id == receiver and isinstance(node.ctx, (ast.Store, ast.Del))
                or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == receiver
                or isinstance(node, (ast.Import, ast.ImportFrom)) and any(
                    (alias.asname or alias.name.split(".")[0]) == receiver for alias in node.names)
                or isinstance(node, ast.ExceptHandler) and node.name == receiver
                or isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name == receiver
                or isinstance(node, ast.MatchMapping) and node.rest == receiver
                for node in scope_nodes
            )
            # Nonlocal closure writes and direct method replacement also make
            # the declared receiver an unreliable method binding. Conservatively
            # reject nested writes even when a nested scope shadows the name.
            mutated = any(
                isinstance(node, ast.Nonlocal) and receiver in node.names
                or isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del))
                and _name(node.value).split(".")[0] == receiver
                or isinstance(node, ast.Call) and _name(node.func) in {"setattr", "delattr"}
                and node.args and _name(node.args[0]) == receiver
                for node in ast.walk(function)
            )
            if rebound or mutated:
                continue
            annotated = target + (f".{suffix}" if separator else "")
            for node in scope_nodes:
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == receiver
                    and not (node.func.attr.startswith("__") and not node.func.attr.endswith("__"))):
                    yield ParameterReceiverCall(source, _name(node.func), annotated,
                                                argument.lineno, node.lineno)


def constructor_receiver_calls(tree: ast.Module, module: str) -> Iterator[ConstructorReceiverCall]:
    """Keep uncertain bindings unresolved rather than selecting a same-name method.

    A binding requires one direct constructor assignment in __init__, a stable
    module/class import, and no other field writes, descriptors or dynamic
    attribute hooks. Nested closures can capture the receiver; shadowing it
    starts a different scope and cannot inherit the field binding.
    """
    module_counts, module_targets = _module_bindings(tree, module)
    for cls, owner in _classes(tree, module):
        methods = [item for item in cls.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))]
        initializers = [item for item in methods if item.name == "__init__"]
        if len(initializers) != 1 or any(item.name in {"__getattr__", "__getattribute__", "__setattr__"}
                                         for item in methods):
            continue
        initializer = initializers[0]
        receiver = _receiver(initializer)
        if not receiver:
            continue
        field_writes, dynamic_fields, all_dynamic, class_fields = _field_mutations(cls)
        if all_dynamic:
            continue
        bindings: dict[str, tuple[str, int]] = {}
        local_bindings = _scope_bindings(initializer)
        # Receiver reassignment means constructor writes no longer describe
        # the same instance. Parameters count separately from actual stores.
        receiver_rebound = any(isinstance(node, ast.Name) and node.id == receiver
                               and isinstance(node.ctx, (ast.Store, ast.Del)) for node in _scope_nodes(initializer))
        if receiver_rebound:
            continue
        for statement in initializer.body:
            if isinstance(statement, (ast.Return, ast.Raise)) or any(
                isinstance(node, (ast.Return, ast.Raise)) for node in ast.walk(statement)
                if not isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            ):
                break
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
                target, value = statement.targets[0], statement.value
            elif isinstance(statement, ast.AnnAssign):
                target, value = statement.target, statement.value
            else:
                continue
            if (not isinstance(target, ast.Attribute) or _name(target.value) != receiver
                or field_writes[target.attr] != 1 or target.attr in dynamic_fields | class_fields
                or not isinstance(value, ast.Call)):
                continue
            called = _name(value.func)
            root, separator, suffix = called.partition(".")
            if not root or root in local_bindings or module_counts[root] != 1 or root not in module_targets:
                continue
            constructor = module_targets[root] + (f".{suffix}" if separator else "")
            bindings[target.attr] = constructor, statement.lineno
        if not bindings:
            continue
        for method in methods:
            method_receiver = _receiver(method)
            if not method_receiver:
                continue

            def visit(function, source: str, inherited: bool = False):
                scope = _scope_bindings(function)
                if inherited and method_receiver in scope:
                    return
                if any(isinstance(node, ast.Name) and node.id == method_receiver
                       and isinstance(node.ctx, (ast.Store, ast.Del)) for node in _scope_nodes(function)):
                    return
                for node in _scope_nodes(function):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        yield from visit(node, f"{source}.{node.name}", True)
                    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                        continue
                    field = node.func.value
                    if not isinstance(field, ast.Attribute) or _name(field.value) != method_receiver:
                        continue
                    binding = bindings.get(field.attr)
                    if not binding or (method is initializer and node.lineno <= binding[1]):
                        continue
                    if node.func.attr.startswith("__") and not node.func.attr.endswith("__"):
                        continue
                    yield ConstructorReceiverCall(owner, source, _name(node.func), binding[0], binding[1], node.lineno)

            yield from visit(method, f"{owner}.{method.name}")

"""Conservative, scope-local effects for statically identified Python collections."""

from __future__ import annotations

import ast
from collections import Counter

from myagent.index_records import EdgeRecord


_COLLECTION_TYPES = {"list", "dict", "set"}
_TYPE_ALIASES = {
    **{f"builtins.{name}": name for name in _COLLECTION_TYPES},
    "typing.List": "list", "typing.Dict": "dict", "typing.Set": "set",
}
_MUTATORS = {
    "list": {"append", "extend", "insert", "pop", "remove", "clear", "reverse", "sort"},
    "dict": {"update", "setdefault", "pop", "popitem", "clear"},
    "set": {
        "add", "update", "remove", "discard", "pop", "clear", "difference_update",
        "intersection_update", "symmetric_difference_update",
    },
}


def _receiver(function: ast.FunctionDef | ast.AsyncFunctionDef) -> str | None:
    """Return an ordinary instance receiver, excluding static/class methods."""
    if any((_name(item) or "").rsplit(".", 1)[-1] in {"staticmethod", "classmethod"}
           for item in function.decorator_list):
        return None
    arguments = (*function.args.posonlyargs, *function.args.args)
    return arguments[0].arg if arguments else None


def _method_nodes(function: ast.FunctionDef | ast.AsyncFunctionDef):
    """Walk a method body without entering nested functions/classes."""
    def walk(node: ast.AST):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        yield node
        for child in ast.iter_child_nodes(node):
            yield from walk(child)
    for statement in function.body:
        yield from walk(statement)


def _collection_literal_kind(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.List):
        return "list"
    if isinstance(node, ast.Dict):
        return "dict"
    if isinstance(node, ast.Set):
        return "set"
    return None


def _annotation_collection_kind(node: ast.AST | None) -> str | None:
    spelling = _name(node) or ""
    root = spelling.rsplit(".", 1)[-1]
    return root if root in _COLLECTION_TYPES else None


def _class_collection_fields(
    node: ast.ClassDef, qualified: str,
) -> dict[str, tuple[str, str]]:
    """Infer collection-valued instance fields from one simple constructor.

    A field is accepted only when it has one direct constructor assignment to a
    literal collection (or an explicitly annotated literal), has no direct
    reassignment elsewhere, and the class has no dynamic attribute hooks or
    descriptor with the same name. This deliberately leaves factory-created,
    conditional, inherited, and reflective fields unresolved.
    """
    methods = [item for item in node.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))]
    initializers = [item for item in methods if item.name == "__init__"]
    if len(initializers) != 1:
        return {}
    initializer = initializers[0]
    receiver = _receiver(initializer)
    if not receiver:
        return {}
    if any(item.name in {"__getattr__", "__getattribute__", "__setattr__", "__delattr__"}
           for item in methods):
        return {}
    candidate: dict[str, tuple[str, str]] = {}
    writes: dict[str, int] = Counter()
    invalid: set[str] = set()

    # A method/property or class-level value with the same name can intercept
    # an instance access, so do not treat that spelling as a stable field.
    descriptors: set[str] = {
        item.name for item in methods if item.name != "__init__"
    }
    for statement in node.body:
        if isinstance(statement, ast.Assign):
            descriptors.update(
                target.id for target in statement.targets if isinstance(target, ast.Name)
            )
        elif isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
            # A bare class annotation is compatible with an instance field;
            # an initialized class value is not.
            if statement.value is not None:
                descriptors.add(statement.target.id)

    for method in methods:
        for item in _method_nodes(method):
            if isinstance(item, ast.Attribute) and _name(item.value) == receiver:
                if isinstance(item.ctx, (ast.Store, ast.Del)):
                    writes[item.attr] += 1
                    if method is not initializer:
                        invalid.add(item.attr)
            if isinstance(item, ast.Call):
                called = _name(item.func) or ""
                if called.rsplit(".", 1)[-1] in {"setattr", "delattr", "__setattr__", "__delattr__"}:
                    arguments = [item.func.value, *item.args] if (
                        isinstance(item.func, ast.Attribute) and _name(item.func.value) == receiver
                    ) else list(item.args)
                    if arguments and _name(arguments[0]) == receiver:
                        if len(arguments) < 2 or not isinstance(arguments[1], ast.Constant) or not isinstance(arguments[1].value, str):
                            return {}
                        invalid.add(arguments[1].value)
                if called.startswith(receiver + ".__dict__."):
                    return {}

        if method is not initializer:
            continue
        # Only direct, unconditional constructor writes prove a field's origin.
        for statement in initializer.body:
            target: ast.AST | None = None
            value: ast.AST | None = None
            annotation: ast.AST | None = None
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
                target, value = statement.targets[0], statement.value
            elif isinstance(statement, ast.AnnAssign):
                target, value, annotation = statement.target, statement.value, statement.annotation
            if not isinstance(target, ast.Attribute) or _name(target.value) != receiver:
                continue
            kind = _collection_literal_kind(value)
            if kind is None and value is not None:
                continue
            if kind is None:
                kind = _annotation_collection_kind(annotation)
            if kind is not None:
                candidate[target.attr] = (kind, f"{qualified}.{target.attr}")

    return {
        name: value
        for name, value in candidate.items()
        if writes.get(name) == 1 and name not in invalid and name not in descriptors
    }


def class_collection_fields(node: ast.ClassDef, qualified: str) -> dict[str, tuple[str, str]]:
    """Public analyzer hook for suppressing the raw unresolved method spelling."""
    return _class_collection_fields(node, qualified)


def _name(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _name(node.value)
        return f"{parent}.{node.attr}" if parent else None
    return None


def _definition_expressions(node):
    expressions = list(node.decorator_list)
    if isinstance(node, ast.ClassDef):
        return expressions + node.bases + [keyword.value for keyword in node.keywords]
    arguments = node.args
    expressions.extend(arguments.defaults)
    expressions.extend(value for value in arguments.kw_defaults if value is not None)
    expressions.extend(arg.annotation for arg in (
        *arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs,
        arguments.vararg, arguments.kwarg,
    ) if arg is not None and arg.annotation is not None)
    if node.returns is not None:
        expressions.append(node.returns)
    return expressions


def _bindings(
    statements: list[ast.AST], external_names: set[str] | None = None
) -> Counter[str]:
    """Collect bindings in this scope, without entering nested callable/class bodies."""
    result: Counter[str] = Counter()

    class Collector(ast.NodeVisitor):
        def visit_Name(self, node):
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                result[node.id] += 1

        def visit_FunctionDef(self, node):
            result[node.name] += 1
            for expression in _definition_expressions(node):
                self.visit(expression)

        visit_AsyncFunctionDef = visit_FunctionDef
        visit_ClassDef = visit_FunctionDef

        def visit_Lambda(self, node):
            pass

        def visit_ListComp(self, node):
            # Loop targets are local to the comprehension; assignment
            # expressions instead bind the containing function or module.
            class WalrusCollector(ast.NodeVisitor):
                def visit_NamedExpr(self, expression):
                    collector.visit(expression.target)
                    self.visit(expression.value)

                def visit_Lambda(self, expression):
                    pass

            WalrusCollector().visit(node)

        visit_SetComp = visit_ListComp
        visit_DictComp = visit_ListComp
        visit_GeneratorExp = visit_ListComp

        def visit_Import(self, node):
            result.update(alias.asname or alias.name.split(".")[0] for alias in node.names)

        def visit_ImportFrom(self, node):
            result.update(alias.asname or alias.name for alias in node.names)

        def visit_ExceptHandler(self, node):
            if node.name:
                result[node.name] += 1
            self.generic_visit(node)

        def visit_MatchAs(self, node):
            if node.name:
                result[node.name] += 1
            self.generic_visit(node)

        visit_MatchStar = visit_MatchAs

        def visit_MatchMapping(self, node):
            if node.rest:
                result[node.rest] += 1
            self.generic_visit(node)

        def visit_Global(self, node):
            if external_names is not None:
                external_names.update(node.names)

        visit_Nonlocal = visit_Global

    collector = Collector()
    for statement in statements:
        collector.visit(statement)
    return result


def python_collection_effects(
    tree: ast.Module, module: str, path: str, file_hash: str
) -> tuple[EdgeRecord, ...]:
    """Emit candidates from literal collections or explicit built-in/typing annotations.

    Destinations identify a binding inside its callable, not a repository-wide
    variable or a claim of runtime object identity. Attribute receivers, untyped
    factories, nested closures and ambiguous rebindings are intentionally omitted.
    """
    module_bindings = _bindings(tree.body)
    imports: dict[str, str] = {}
    for statement in tree.body:
        if isinstance(statement, ast.Import):
            for alias in statement.names:
                local = alias.asname or alias.name.split(".")[0]
                if module_bindings[local] == 1:
                    imports[local] = alias.name if alias.asname else alias.name.split(".")[0]
        elif isinstance(statement, ast.ImportFrom) and not statement.level:
            for alias in statement.names:
                local = alias.asname or alias.name
                if module_bindings[local] == 1:
                    imports[local] = f"{statement.module}.{alias.name}"
    edges: list[EdgeRecord] = []

    class EffectCollector(ast.NodeVisitor):
        def __init__(self, function, qualified, inherited_shadowing, attribute_values=None):
            self.qualified = qualified
            arguments = function.args
            self.parameters = {
                arg.arg for arg in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)
            }
            self.parameters.update(
                arg.arg for arg in (arguments.vararg, arguments.kwarg) if arg is not None
            )
            self.external_names: set[str] = set()
            bindings = set(_bindings(function.body, self.external_names))
            self.shadowed = bindings | self.parameters | inherited_shadowing | self.external_names
            self.local_names = bindings | inherited_shadowing | self.external_names
            self.attribute_values = dict(attribute_values or {})
            self.receiver = _receiver(function)
            if self.receiver and any(
                isinstance(item, ast.Name)
                and item.id == self.receiver
                and isinstance(item.ctx, (ast.Store, ast.Del))
                for item in _method_nodes(function)
            ):
                self.attribute_values = {}
            self.values: dict[str, tuple[str, str]] = {}
            for arg in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs):
                annotation = arg.annotation
                if isinstance(annotation, ast.Subscript):
                    annotation = annotation.value
                kind = self.type_name(annotation)
                if kind:
                    self.values[arg.arg] = (kind, f"{qualified}.{arg.arg}")

        def type_name(self, node):
            spelling = _name(node)
            if not spelling:
                return None
            root, _, suffix = spelling.partition(".")
            if root not in self.local_names and root not in self.parameters and root in imports:
                return _TYPE_ALIASES.get(imports[root] + ("." + suffix if suffix else ""))
            if (spelling in _COLLECTION_TYPES and root not in self.shadowed
                    and root not in module_bindings and "*" not in module_bindings):
                return spelling
            return None

        def emit(self, binding, edge_type, line):
            edges.append(EdgeRecord(
                self.qualified, binding, edge_type, path, line, file_hash, 0.82,
                "python-ast:collection-effect",
            ))

        def value(self, node):
            if isinstance(node, ast.Name):
                return self.values.get(node.id)
            for cls, kind in ((ast.List, "list"), (ast.Dict, "dict"), (ast.Set, "set")):
                if isinstance(node, cls):
                    return kind, ""
            if isinstance(node, ast.Call):
                kind = self.type_name(node.func)
                if kind and isinstance(node.func, (ast.Name, ast.Attribute)):
                    # typing.List/Dict/Set are annotation aliases, not constructors.
                    spelling = _name(node.func) or ""
                    root, _, suffix = spelling.partition(".")
                    resolved = imports.get(root, root) + ("." + suffix if suffix else "")
                    if not resolved.startswith("typing."):
                        return kind, ""
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    receiver = self.values.get(node.func.value.id)
                    if receiver and node.func.attr == "copy":
                        return receiver[0], ""
            return None

        def forget(self, name):
            old = self.values.pop(name, None)
            if old and old[1] == f"{self.qualified}.{name}":
                # Once the origin is rebound, its spelling no longer proves the
                # object behind aliases. Keep the alias calls unresolved.
                self.values = {key: value for key, value in self.values.items() if value != old}

        def store(self, target, value, line):
            if isinstance(target, ast.Name):
                self.forget(target.id)
                if value and target.id not in self.external_names:
                    kind, identity = value
                    identity = identity or f"{self.qualified}.{target.id}"
                    self.values[target.id] = kind, identity
                    if not value[1]:
                        self.emit(identity, "WRITES_STATE", line)
            elif isinstance(target, (ast.Tuple, ast.List)):
                for item in target.elts:
                    self.store(item, None, line)
            elif isinstance(target, ast.Starred):
                self.store(target.value, None, line)
            elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                binding = self.values.get(target.value.id)
                if binding and binding[0] in {"list", "dict"}:
                    self.emit(binding[1], "WRITES_STATE", line)
                self.visit(target.value)
                self.visit(target.slice)

        def visit_Name(self, node):
            if isinstance(node.ctx, ast.Load) and node.id in self.values:
                self.emit(self.values[node.id][1], "READS_STATE", node.lineno)

        def attribute_value(self, node):
            if not self.receiver or not isinstance(node, ast.Attribute):
                return None
            if _name(node.value) != self.receiver:
                return None
            return self.attribute_values.get(node.attr)

        def visit_Attribute(self, node):
            binding = self.attribute_value(node)
            if binding and isinstance(node.ctx, ast.Load):
                self.emit(binding[1], "READS_STATE", node.lineno)
            self.generic_visit(node)

        def visit_Call(self, node):
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                binding = self.values.get(node.func.value.id)
                if binding and node.func.attr in _MUTATORS[binding[0]]:
                    self.emit(binding[1], "WRITES_STATE", node.lineno)
            elif isinstance(node.func, ast.Attribute):
                binding = self.attribute_value(node.func.value)
                if binding and node.func.attr in _MUTATORS[binding[0]]:
                    self.emit(binding[1], "WRITES_STATE", node.lineno)
            self.generic_visit(node)

        def visit_Assign(self, node):
            value = self.value(node.value)
            self.visit(node.value)
            for target in node.targets:
                self.store(target, value, node.lineno)
                if isinstance(target, ast.Name) and value and not value[1]:
                    value = self.values.get(target.id)

        def visit_AnnAssign(self, node):
            if node.value is not None:
                value = self.value(node.value)
                self.visit(node.value)
                self.store(node.target, value, node.lineno)

        def visit_NamedExpr(self, node):
            value = self.value(node.value)
            self.visit(node.value)
            self.store(node.target, value, node.lineno)

        def visit_AugAssign(self, node):
            if isinstance(node.target, ast.Name) and node.target.id in self.values:
                identity = self.values[node.target.id][1]
                self.emit(identity, "READS_STATE", node.lineno)
                self.emit(identity, "WRITES_STATE", node.lineno)
                kind = self.values[node.target.id][0]
                if not (
                    (kind == "list" and isinstance(node.op, (ast.Add, ast.Mult)))
                    or (kind == "dict" and isinstance(node.op, ast.BitOr))
                    or (kind == "set" and isinstance(node.op, (ast.BitOr, ast.BitAnd, ast.BitXor, ast.Sub)))
                ):
                    self.forget(node.target.id)
            elif isinstance(node.target, ast.Subscript):
                self.store(node.target, None, node.lineno)
            self.visit(node.value)

        def visit_Delete(self, node):
            for target in node.targets:
                self.store(target, None, node.lineno)

        def visit_If(self, node):
            self.visit(node.test)
            before = dict(self.values)
            self.visit_statements(node.body)
            body = dict(self.values)
            self.values = dict(before)
            self.visit_statements(node.orelse)
            self.values = {name: value for name, value in body.items() if self.values.get(name) == value}

        def visit_IfExp(self, node):
            self.visit(node.test)
            before = dict(self.values)
            self.visit(node.body)
            body = dict(self.values)
            self.values = dict(before)
            self.visit(node.orelse)
            self.values = {name: value for name, value in body.items() if self.values.get(name) == value}

        def visit_BoolOp(self, node):
            self.visit(node.values[0])
            for expression in node.values[1:]:
                before = dict(self.values)
                self.visit(expression)
                self.values = {name: value for name, value in before.items() if self.values.get(name) == value}

        def visit_Compare(self, node):
            self.visit(node.left)
            self.visit(node.comparators[0])
            for expression in node.comparators[1:]:
                before = dict(self.values)
                self.visit(expression)
                self.values = {name: value for name, value in before.items() if self.values.get(name) == value}

        def visit_statements(self, statements):
            for statement in statements:
                self.visit(statement)

        def uncertain_start(self, node):
            modified = set(_bindings([node]))
            for name in modified:
                self.forget(name)
            return dict(self.values)

        def visit_For(self, node):
            self.visit(node.iter)
            before = self.uncertain_start(node)
            self.visit_statements(node.body)
            self.values = dict(before)
            self.visit_statements(node.orelse)
            self.values = before

        visit_AsyncFor = visit_For

        def visit_While(self, node):
            before = self.uncertain_start(node)
            self.visit(node.test)
            self.visit_statements(node.body)
            self.values = dict(before)
            self.visit_statements(node.orelse)
            self.values = before

        def visit_Try(self, node):
            before = self.uncertain_start(node)
            self.visit_statements(node.body)
            self.visit_statements(node.orelse)
            for handler in node.handlers:
                self.values = dict(before)
                self.visit(handler)
            self.values = dict(before)
            self.visit_statements(node.finalbody)
            self.values = before

        visit_TryStar = visit_Try

        def visit_Match(self, node):
            self.visit(node.subject)
            before = self.uncertain_start(node)
            for case in node.cases:
                self.values = dict(before)
                if case.guard is not None:
                    self.visit(case.guard)
                self.visit_statements(case.body)
            self.values = before

        def visit_With(self, node):
            for item in node.items:
                self.visit(item.context_expr)
                if item.optional_vars is not None:
                    self.store(item.optional_vars, None, node.lineno)
            self.visit_statements(node.body)

        visit_AsyncWith = visit_With

        def visit_Import(self, node):
            for alias in node.names:
                self.forget(alias.asname or alias.name.split(".")[0])

        def visit_ImportFrom(self, node):
            for alias in node.names:
                self.forget(alias.asname or alias.name)

        def visit_Global(self, node):
            for name in node.names:
                self.forget(name)

        visit_Nonlocal = visit_Global

        def visit_FunctionDef(self, node):
            for expression in _definition_expressions(node):
                self.visit(expression)
            self.forget(node.name)

        visit_AsyncFunctionDef = visit_FunctionDef
        visit_ClassDef = visit_FunctionDef

        def visit_Lambda(self, node):
            pass

        def visit_ListComp(self, node):
            # Comprehension variables belong to their own scope. Do not merge
            # them with same-named collection parameters in the containing one.
            # A walrus can still rebind the containing scope. Drop uncertain
            # bindings even though effects inside this scope are not emitted.
            self.uncertain_start(node)

        visit_SetComp = visit_ListComp
        visit_DictComp = visit_ListComp
        visit_GeneratorExp = visit_ListComp

    class Functions(ast.NodeVisitor):
        def __init__(self):
            self.scope: list[str] = []
            self.shadowing: list[set[str]] = []
            self.class_attributes: list[dict[str, tuple[str, str]]] = []
            self.function_depth = 0

        def visit_ClassDef(self, node):
            qualified = ".".join((module, *self.scope, node.name))
            self.scope.append(node.name)
            self.shadowing.append(set(_bindings(node.body)))
            self.class_attributes.append(_class_collection_fields(node, qualified))
            self.generic_visit(node)
            self.class_attributes.pop()
            self.shadowing.pop()
            self.scope.pop()

        def visit_FunctionDef(self, node):
            qualified = ".".join((module, *self.scope, node.name))
            inherited = set().union(*self.shadowing)
            attributes = (
                self.class_attributes[-1]
                if self.class_attributes and self.function_depth == 0
                else {}
            )
            collector = EffectCollector(node, qualified, inherited, attributes)
            collector.visit_statements(node.body)
            self.scope.append(node.name)
            self.shadowing.append(collector.shadowed)
            self.function_depth += 1
            self.generic_visit(node)
            self.function_depth -= 1
            self.shadowing.pop()
            self.scope.pop()

        visit_AsyncFunctionDef = visit_FunctionDef

    Functions().visit(tree)
    return tuple(edges)

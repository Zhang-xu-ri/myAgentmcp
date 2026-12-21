"""Conservative standard-type erasure for source-local Python annotations."""
from __future__ import annotations

import ast
from collections import Counter


_BUILTINS = frozenset({"str", "bytes", "list", "dict", "set", "tuple"})
_GENERICS = frozenset({"builtins.list", "builtins.dict", "builtins.set", "builtins.tuple"})
_TYPING_TYPES = {"typing." + name: "builtins." + name.lower()
                 for name in ("List", "Dict", "Set", "Tuple")}
_MUTATION_HELPERS = frozenset({"setattr", "delattr", "vars"})


def _name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        owner = _name(node.value)
        return owner + "." + node.attr if owner else ""
    return ""


class PythonStandardAnnotations:
    """Resolve explicit annotations; factories, unions and ambiguous bindings stay unknown."""

    def __init__(self, tree: ast.Module, module: str, standard_types: set[str]) -> None:
        self.standard_types = standard_types
        self.counts: Counter[str] = Counter()
        self.imports: dict[str, str] = {}
        self.aliases: dict[str, ast.AST] = {}
        self.mutations: set[str] = set()
        self._mutation_imports: dict[str, str] = {}
        # Count bindings throughout the source, including lexical shadows and
        # global writes. This intentionally retains uncertainty when the same
        # spelling has multiple environments rather than borrowing a file alias.
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                self.counts[node.id] += 1
            elif isinstance(node, ast.arg):
                self.counts[node.arg] += 1
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.counts[node.name] += 1
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    self.counts[alias.asname or alias.name.split(".")[0]] += 1
        def add_import(node: ast.AST, targets: dict[str, str]) -> None:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.asname or alias.name.split(".")[0]
                    targets[root] = alias.name if alias.asname else root
            elif isinstance(node, ast.ImportFrom):
                prefix = module.split(".")[:-node.level] if node.level else []
                owner = ".".join((*prefix, *((node.module or "").split(".")))).strip(".")
                for alias in node.names:
                    targets[alias.asname or alias.name] = (owner + "." + alias.name).strip(".")

        # A function-local import can still mutate a shared module/type. Use
        # these bindings only to reject unsafe proofs, not to infer annotations.
        for node in ast.walk(tree):
            add_import(node, self._mutation_imports)
        for node in tree.body:
            add_import(node, self.imports)
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if isinstance(node.value, (ast.Name, ast.Attribute, ast.Subscript)):
                    self.aliases[node.targets[0].id] = node.value
        self._collect_mutations(tree)

        def declarations(body):
            for node in body:
                yield node
                if not isinstance(node, ast.If):
                    continue
                condition = _name(node.test)
                root, separator, suffix = condition.partition(".")
                imported = self.imports.get(root, "")
                resolved = imported + ("." + suffix if separator else "")
                if (self.counts[root] == 1 and resolved == "typing.TYPE_CHECKING"
                    and not self.is_mutated(resolved)):
                    yield from declarations(node.body)

        nodes = list(declarations(tree.body))
        for node in nodes:
            add_import(node, self.imports)
        for node in nodes:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if isinstance(node.value, (ast.Name, ast.Attribute, ast.Subscript)):
                    self.aliases[node.targets[0].id] = node.value
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
                marker = _name(node.annotation)
                root, separator, suffix = marker.partition(".")
                imported = self.imports.get(root, "")
                resolved = imported + ("." + suffix if separator else "")
                if (self.counts[root] == 1 and resolved in {"typing.TypeAlias", "typing_extensions.TypeAlias"}
                    and not self.is_mutated(resolved)):
                    self.aliases[node.target.id] = node.value
        self._collect_mutations(tree)

    def _qualified(self, node: ast.AST, seen: frozenset[str] = frozenset()) -> str:
        """Name a mutation owner without assuming its value is a standard type."""
        if len(seen) >= 16:
            return ""
        raw = _name(node.value if isinstance(node, ast.Subscript) else node)
        root, separator, suffix = raw.partition(".")
        if not root or root in seen:
            return ""
        if self.counts[root] == 1 and root in self._mutation_imports:
            target = self._mutation_imports[root]
        elif self.counts[root] == 1 and root in self.aliases:
            target = self._qualified(self.aliases[root], seen | {root})
        elif not self.counts[root] and root in _BUILTINS | _MUTATION_HELPERS:
            target = "builtins." + root
        else:
            return ""
        return target + ("." + suffix if separator else "") if target else ""

    def _namespace(self, node: ast.AST) -> str:
        if isinstance(node, ast.Attribute) and node.attr == "__dict__":
            return self._qualified(node.value)
        if (isinstance(node, ast.Call) and self._qualified(node.func) == "builtins.vars"
            and len(node.args) == 1 and not node.keywords):
            return self._qualified(node.args[0])
        return ""

    def _collect_mutations(self, tree: ast.Module) -> None:
        def record(owner: str, member: ast.AST | None = None) -> None:
            if not owner:
                return
            suffix = member.value if isinstance(member, ast.Constant) and isinstance(member.value, str) else ""
            self.mutations.add(owner + ("." + suffix if suffix else ""))

        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
                record(self._namespace(node) or self._qualified(node))
            elif isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
                record(self._namespace(node.value), node.slice)
            elif isinstance(node, ast.Call):
                if self._qualified(node.func) in {"builtins.setattr", "builtins.delattr"} and node.args:
                    record(self._qualified(node.args[0]), node.args[1] if len(node.args) > 1 else None)
                elif isinstance(node.func, ast.Attribute) and node.func.attr in {"__setattr__", "__delattr__"}:
                    record(self._qualified(node.func.value), node.args[0] if node.args else None)

    def is_mutated(self, qualified: str) -> bool:
        """Keep a type/namespace uncertain if it or one of its members is written."""
        return any(qualified == changed or qualified.startswith(changed + ".")
                   or changed.startswith(qualified + ".") for changed in self.mutations)

    def is_mutated_annotation(self, node: ast.AST | None) -> bool:
        return self._resolve(node, frozenset(), False) is not None and self.resolve(node) is None

    def resolve(self, node: ast.AST | None, seen: frozenset[str] = frozenset()) -> str | None:
        return self._resolve(node, seen, True)

    def _resolve(self, node: ast.AST | None, seen: frozenset[str], check_mutations: bool) -> str | None:
        if node is None or len(seen) >= 16:
            return None
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            try:
                parsed = ast.parse(node.value, mode="eval").body
            except (SyntaxError, ValueError):
                return None
            return self._resolve(parsed, seen | {"quoted:" + node.value}, check_mutations)
        generic = isinstance(node, ast.Subscript)
        raw = _name(node.value if generic else node)
        if not raw:
            return None
        root, separator, suffix = raw.partition(".")
        if root in seen:
            return None
        if not separator and root in self.aliases and self.counts[root] == 1:
            # A fully parameterized alias is usable as a name, not as a fresh
            # generic constructor. Do not bless invalid or custom subscripting.
            if generic and isinstance(self.aliases[root], ast.Subscript):
                return None
            resolved = self._resolve(self.aliases[root], seen | {root}, check_mutations)
        elif root in self.imports and self.counts[root] == 1:
            imported = self.imports[root] + ("." + suffix if separator else "")
            if check_mutations and self.is_mutated(imported):
                return None
            resolved = _TYPING_TYPES.get(imported, imported)
        elif not separator and raw in _BUILTINS and not self.counts[root]:
            resolved = "builtins." + raw
        else:
            return None
        if resolved not in self.standard_types or generic and resolved not in _GENERICS:
            return None
        if check_mutations and self.is_mutated(resolved):
            return None
        return resolved

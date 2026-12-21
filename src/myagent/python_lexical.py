from __future__ import annotations

import ast
import symtable


def python_import_binding(alias: ast.alias) -> tuple[str, str]:
    """Return the local name and module denoted by a plain import.

    ``import pkg.child`` loads the child but binds ``pkg`` to the root package;
    ``import pkg.child as local`` binds the alias to the child module.
    """
    local = alias.asname or alias.name.split('.', 1)[0]
    return local, alias.name if alias.asname else local


class PythonReferenceScopes:
    """Distinguish local values from static names using Python's lexical rules.

    Reject false REFERENCES and recognize lexically unbound globals. This does
    not infer a value's type or guess the target of an indirect call.
    """

    def __init__(self, source: str, path: str) -> None:
        try:
            root = symtable.symtable(source, path, "exec")
        except (SyntaxError, ValueError):
            # AST-parseable compiler fixtures need not be executable modules.
            # Keep their original uncertain edges when no table is available.
            root = None
        self.stack = [root]
        self.value_names: list[set[str]] = [set()]
        self._visited_children: set[int] = set()
        self._global_writes: set[str] = set()
        self._dynamic_globals = False
        if root is not None:
            def collect(table):
                self._global_writes.update(
                    symbol.get_name() for symbol in table.get_symbols()
                    if symbol.is_global() and (
                        symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace()
                    )
                )
                for child in table.get_children():
                    collect(child)
            collect(root)

    def note_dynamic_globals(self, tree: ast.Module) -> None:
        """Reject builtin proofs after explicit unknown module-namespace writes."""
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names):
                self._dynamic_globals = True
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"exec", "eval"}:
                self._dynamic_globals = True
            elif isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
                owner = node.value
                if isinstance(owner, ast.Name) and owner.id == "__builtins__":
                    self._dynamic_globals = True
                elif (isinstance(owner, ast.Call) and isinstance(owner.func, ast.Name)
                      and owner.func.id in {"globals", "locals"} and not owner.args and not owner.keywords):
                    if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                        self._global_writes.add(node.slice.value)
                    else:
                        self._dynamic_globals = True
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
                if isinstance(node.value, ast.Name) and node.value.id == "__builtins__":
                    self._global_writes.add(node.attr)

    def is_unbound_global(self, name: str) -> bool:
        """Prove ordinary lexical lookup reaches the interpreter's builtin table."""
        root, current = self.stack[0], self.stack[-1]
        if (root is None or current is None or self._dynamic_globals
            or name in self._global_writes or "__builtins__" in self._global_writes
            or name in self.value_names[-1]):
            return False
        try:
            symbol = current.lookup(name)
        except KeyError:
            return False
        if not symbol.is_global():
            return False
        try:
            module_symbol = root.lookup(name)
        except KeyError:
            return True
        return not (module_symbol.is_assigned() or module_symbol.is_imported() or module_symbol.is_namespace())

    def push(self, name: str, line: int, value_names: set[str] | None = None) -> None:
        parent = self.stack[-1]
        child = None
        if parent is not None:
            child = next(
                (item for item in parent.get_children()
                 if item.get_name() == name and item.get_lineno() == line
                 and item.get_id() not in self._visited_children),
                None,
            )
        if child is not None:
            self._visited_children.add(child.get_id())
        elif name in {"listcomp", "setcomp", "dictcomp"}:
            # Python 3.12+ inlines these scopes and omits their symbol table.
            # Their loop targets still have a separate lexical lifetime.
            child = parent
        self.stack.append(child)
        self.value_names.append(value_names or set())

    def pop(self) -> None:
        self.stack.pop()
        self.value_names.pop()

    def is_local_value(self, name: str) -> bool:
        current = self.stack[-1]
        if name in self.value_names[-1]:
            return True
        if current is None:
            return False
        try:
            symbol = current.lookup(name)
        except KeyError:
            return False
        if symbol.is_free():
            # A class namespace is not an enclosing lexical scope for a method.
            # The same rule holds for a function nested in a class in a closure.
            for parent, values in reversed(list(zip(self.stack[:-1], self.value_names[:-1]))):
                if name in values:
                    return True
                if parent is None or parent.get_type() != "function":
                    continue
                try:
                    enclosing = parent.lookup(name)
                except KeyError:
                    continue
                if enclosing.is_local():
                    return self._is_value(enclosing)
            return False
        return (
            current.get_type() == "function"
            and symbol.is_local()
            and self._is_value(symbol)
        )

    @staticmethod
    def _is_value(symbol: symtable.Symbol) -> bool:
        return symbol.is_parameter() or not (symbol.is_imported() or symbol.is_namespace())

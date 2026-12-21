"""Conservative static Express router mounts without executing project code."""

from __future__ import annotations

import re
from dataclasses import dataclass

from myagent.relationship_inference import (
    HTTP_METHODS,
    canonical_api_route,
    javascript_import_targets,
    javascript_module_name,
    join_api_paths,
)


@dataclass(frozen=True)
class _Token:
    value: str
    line: int
    depth: tuple[int, int, int]
    literal: bool = False


_NAME = re.compile(r"[A-Za-z_$][\w$]*\Z")
_LEXEME = re.compile(r"[A-Za-z_$][\w$]*|\d+(?:\.\d+)?|=>|===|!==|==|!=|&&|\|\||\?\?|\?\.|\+\+|--|\+=|-=|[^\s]")
_CONTINUATIONS = {".", "?.", "(", "[", "&&", "||", "??", "?", ":", "+", "-", "*", "/", "="}


def _tokens(source: str) -> list[_Token]:
    """Keep strings as atoms and ignore comments/regex payloads."""
    result: list[_Token] = []
    depth = [0, 0, 0]
    index, line = 0, 1
    while index < len(source):
        char = source[index]
        if char.isspace():
            line += char == "\n"
            index += 1
            continue
        if source.startswith("//", index):
            end = source.find("\n", index)
            index = end if end >= 0 else len(source)
            continue
        if source.startswith("/*", index):
            end = source.find("*/", index + 2)
            end = end + 2 if end >= 0 else len(source)
            line += source[index:end].count("\n")
            index = end
            continue
        if char in "'\"`":
            end, escaped = index + 1, False
            while end < len(source):
                current = source[end]
                end += 1
                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == char:
                    break
            value = source[index:end]
            literal = value.endswith(char) and len(value) >= 2 and "\\" not in value and "${" not in value
            result.append(_Token(value, line, tuple(depth), literal))
            line += value.count("\n")
            index = end
            continue
        if char == "/" and (
            not result or result[-1].value in {"=", "(", "[", "{", ",", ":", ";", "!", "?", "=>", "return", "case"}
        ):
            end, escaped, bracket = index + 1, False, False
            while end < len(source) and source[end] not in "\r\n":
                current = source[end]
                end += 1
                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == "[":
                    bracket = True
                elif current == "]":
                    bracket = False
                elif current == "/" and not bracket:
                    while end < len(source) and source[end].isalpha():
                        end += 1
                    break
            result.append(_Token("<regex>", line, tuple(depth)))
            index = end
            continue
        match = _LEXEME.match(source, index)
        if match is None:
            index += 1
            continue
        value = match.group()
        result.append(_Token(value, line, tuple(depth)))
        if value in "({[":
            depth["({[".index(value)] += 1
        elif value in ")}]":
            position = ")}]".index(value)
            depth[position] = max(0, depth[position] - 1)
        index = match.end()
    return result


def _name(tokens: list[_Token]) -> str:
    values = [item.value for item in tokens]
    if not values or not all(_NAME.fullmatch(value) for value in values[::2]):
        return ""
    if len(values) % 2 != 1 or any(value != "." for value in values[1::2]):
        return ""
    return "".join(values)


def _call_arguments(tokens: list[_Token], opening: int) -> tuple[list[list[_Token]], int] | None:
    baseline = tokens[opening].depth
    arguments: list[list[_Token]] = []
    start = opening + 1
    inside = (baseline[0] + 1, baseline[1], baseline[2])
    for index in range(start, len(tokens)):
        token = tokens[index]
        if token.value == ")" and token.depth == inside:
            if index > start:
                arguments.append(tokens[start:index])
            return arguments, index + 1
        if token.value == "," and token.depth == inside:
            arguments.append(tokens[start:index])
            start = index + 1
    return None


def _direct_statement(tokens: list[_Token], index: int) -> bool:
    token = tokens[index]
    if token.depth != (0, 0, 0):
        return False
    if index == 0 or tokens[index - 1].value == ";":
        return True
    previous = tokens[index - 1]
    if previous.value == "}" and previous.depth == (0, 1, 0):
        return True
    if previous.line >= token.line or previous.value in {"&&", "||", "?", ":", "=", "=>", ","}:
        return False
    for position in range(index - 1, -1, -1):
        earlier = tokens[position]
        if earlier.value == ";" and earlier.depth == (0, 0, 0):
            break
        if earlier.value == "}" and earlier.depth == (0, 1, 0):
            break
        if earlier.depth == (0, 0, 0) and earlier.value in {"if", "for", "while", "switch", "else", "do"}:
            return False
    return True


def _literal_path(arguments: list[_Token]) -> str | None:
    if len(arguments) != 1 or not arguments[0].literal:
        return None
    value = arguments[0].value[1:-1]
    if value and not value.startswith("/"):
        return None
    if any(char in value for char in "*?()[]"):
        return None
    return value


def _module_imports(path: str, tokens: list[_Token]) -> dict[str, str]:
    statements: list[str] = []
    for index, token in enumerate(tokens):
        if token.depth != (0, 0, 0) or token.value not in {"import", "const"}:
            continue
        if not _direct_statement(tokens, index):
            continue
        end = index + 1
        while end < len(tokens):
            current = tokens[end]
            if current.depth == (0, 0, 0) and current.value == ";":
                end += 1
                break
            if current.depth == (0, 0, 0) and current.value in {"import", "const", "let", "var", "export", "function", "class"}:
                break
            end += 1
        statements.append(" ".join(item.value for item in tokens[index:end]) + ";")
    return javascript_import_targets(path, "\n".join(statements))


def _export_bindings(tokens: list[_Token], objects: dict[str, str]) -> dict[str, str]:
    exports: dict[str, str] = {}
    invalid: set[str] = set()

    def bind(exported: str, local: str) -> None:
        if exported in exports:
            invalid.add(exported)
        if local in objects:
            exports[exported] = local
        else:
            invalid.add(exported)

    def terminal(index: int) -> bool:
        return (
            index >= len(tokens) or tokens[index].value == ";"
            or (tokens[index].line > tokens[index - 1].line and tokens[index].value not in _CONTINUATIONS)
        )

    values = [token.value for token in tokens]
    for index, token in enumerate(tokens):
        tail = values[index : index + 6]
        commonjs_default = len(tail) >= 5 and tail[:4] == ["module", ".", "exports", "="]
        commonjs_named = len(tail) >= 5 and tail[0:2] == ["exports", "."] and tail[3] == "="
        if (commonjs_default or commonjs_named) and not _direct_statement(tokens, index):
            invalid.add("default" if commonjs_default else tail[2])
            continue
        if token.depth != (0, 0, 0):
            continue
        if len(tail) >= 3 and tail[:2] == ["export", "default"]:
            if terminal(index + 3):
                bind("default", tail[2])
        elif len(tail) >= 3 and tail[0] == "export" and tail[1] in {"const", "let", "var"}:
            bind(tail[2], tail[2])
        elif len(tail) >= 3 and tail[:2] == ["export", "{"]:
            end = next((i for i in range(index + 2, len(tokens)) if tokens[i].value == "}" and tokens[i].depth == (0, 1, 0)), None)
            if end is None or (end + 1 < len(tokens) and tokens[end + 1].value == "from"):
                continue
            for item in " ".join(values[index + 2 : end]).split(","):
                parts = item.strip().split()
                if len(parts) == 1:
                    bind(parts[0], parts[0])
                elif len(parts) == 3 and parts[1] == "as":
                    bind(parts[2], parts[0])
        elif len(tail) >= 5 and tail[:4] == ["module", ".", "exports", "="]:
            bind("default", tail[4] if terminal(index + 5) else "")
        elif len(tail) >= 5 and tail[0:2] == ["exports", "."] and tail[3] == "=":
            bind(tail[2], tail[4] if terminal(index + 5) else "")
    return {name: local for name, local in exports.items() if name not in invalid}


def express_router_mounts(
    sources: dict[str, tuple[str, str]],
) -> tuple[
    list[dict[str, object]],
    list[tuple[str, str, str, str, str, int]],
    dict[str, set[str]],
    set[tuple[str, str]],
]:
    """Return local declarations and proven prefixes with each registration witness.

    Dynamic expressions are investigation boundaries, never guessed prefixes.
    The caller is responsible for selecting sources matching indexed hashes.
    """
    tokens_by_path: dict[str, list[_Token]] = {}
    imports_by_path: dict[str, dict[str, str]] = {}
    objects: dict[tuple[str, str], str] = {}
    exports: dict[str, tuple[str, str]] = {}
    duplicate_exports: set[str] = set()
    diagnostics: dict[str, set[str]] = {}
    registered: set[tuple[str, str]] = set()
    routes: list[dict[str, object]] = []

    def unresolved(path: str, message: str, child: tuple[str, str] | None = None) -> None:
        diagnostics.setdefault(path, set()).add(message)
        if child:
            diagnostics.setdefault(child[0], set()).add(message)

    for path, (source, _digest) in sources.items():
        tokens = _tokens(source)
        tokens_by_path[path] = tokens
        imports = _module_imports(path, tokens)
        stores: dict[str, int] = {}
        declaration_assignments: set[int] = set()
        declarations: list[tuple[int, str, int]] = []
        for index, token in enumerate(tokens[:-2]):
            if token.value not in {"const", "let", "var"} or not _NAME.fullmatch(tokens[index + 1].value):
                continue
            assignment = index + 2
            while assignment < len(tokens) and tokens[assignment].value not in {"=", ";", ",", "("}:
                assignment += 1
            if assignment < len(tokens) and tokens[assignment].value == "=":
                name = tokens[index + 1].value
                stores[name] = stores.get(name, 0) + 1
                declaration_assignments.add(assignment)
                declarations.append((index, name, assignment))
        for index, token in enumerate(tokens[:-1]):
            if _NAME.fullmatch(token.value) and tokens[index + 1].value in {"=", "+=", "-=", "++", "--"}:
                if index + 1 not in declaration_assignments and (index == 0 or tokens[index - 1].value not in {".", "?."}):
                    stores[token.value] = stores.get(token.value, 0) + 1
        # A require declaration is the import's own assignment, not a rebind.
        require_bindings = {
            name for index, name, assignment in declarations
            if tokens[index].depth == (0, 0, 0)
            and assignment + 1 < len(tokens) and tokens[assignment + 1].value == "require"
        }
        for name in tuple(imports):
            if stores.get(name, 0) and name not in require_bindings:
                imports.pop(name)
            elif stores.get(name, 0) > 1:
                imports.pop(name)
            elif any(
                tokens[i].value == name and tokens[i + 1].value == "."
                and tokens[i + 2].value in {"Router", "default"} and tokens[i + 3].value == "="
                for i in range(len(tokens) - 3)
            ):
                imports.pop(name)
        imports_by_path[path] = imports
        local_objects: dict[str, str] = {}
        for index, name, assignment in declarations:
            token = tokens[index]
            if token.depth != (0, 0, 0):
                continue
            if stores.get(name) != 1:
                continue
            opening = assignment + 1
            while opening < len(tokens) and (_NAME.fullmatch(tokens[opening].value) or tokens[opening].value == "."):
                opening += 1
            if opening >= len(tokens) or tokens[opening].value != "(":
                continue
            factory = _name(tokens[assignment + 1 : opening])
            root, separator, suffix = factory.partition(".")
            resolved = imports.get(root, "")
            if separator and resolved:
                resolved += "." + suffix
            if resolved in {"express", "express.default"}:
                kind = "app"
            elif resolved in {"express.Router", "express.default.Router"}:
                kind = "router"
            else:
                kind = ""
            if not kind:
                continue
            statement_start = index - 1 if index and tokens[index - 1].value == "export" else index
            if not _direct_statement(tokens, statement_start):
                unresolved(path, f"Express declaration at line {token.line} is conditional")
                continue
            parsed = _call_arguments(tokens, opening)
            if parsed is None:
                unresolved(path, f"Express declaration at line {token.line} has incomplete arguments")
                continue
            _arguments, end = parsed
            if end < len(tokens) and tokens[end].value not in {";", ","} and (
                tokens[end].line == tokens[end - 1].line or tokens[end].value in _CONTINUATIONS
            ):
                unresolved(path, f"Express declaration at line {token.line} has a dynamic initializer")
                continue
            local_objects[name] = kind
            objects[(path, name)] = kind
        for exported, local in _export_bindings(tokens, local_objects).items():
            qualified = f"{javascript_module_name(path)}.{exported}"
            if qualified in exports:
                duplicate_exports.add(qualified)
            exports[qualified] = (path, local)
    for qualified in duplicate_exports:
        exports.pop(qualified, None)

    def resolve(path: str, spelling: str) -> tuple[str, str] | None:
        if (path, spelling) in objects:
            return path, spelling
        root, separator, suffix = spelling.partition(".")
        target = imports_by_path[path].get(root, "")
        if separator and target:
            target += "." + suffix
        return exports.get(target)

    children: dict[tuple[str, str], list[tuple[tuple[str, str], str, str, str, int]]] = {}
    for path, tokens in tokens_by_path.items():
        for index in range(len(tokens) - 3):
            receiver = tokens[index]
            if not _NAME.fullmatch(receiver.value) or [tokens[index + 1].value, tokens[index + 3].value] != [".", "("]:
                continue
            if index and tokens[index - 1].value in {".", "?."}:
                continue
            operation = tokens[index + 2].value
            parent = resolve(path, receiver.value)
            if operation not in HTTP_METHODS | {"use"} or (parent is None and operation != "use"):
                continue
            parsed = _call_arguments(tokens, index + 3)
            if parsed is None:
                unresolved(path, f"Express registration at line {receiver.line} has incomplete arguments", parent)
                continue
            arguments, _end = parsed
            direct = _direct_statement(tokens, index)
            if operation != "use":
                if parent[0] != path or not arguments:
                    continue
                # Remove file-local heuristic routes on this line before
                # rebuilding only the declarations this pass can prove.
                routes.append({"file_path": path, "line": receiver.line, "cleanup_only": True})
                prefix = _literal_path(arguments[0])
                if prefix is None or not direct:
                    unresolved(path, f"Express route at line {receiver.line} is dynamic or conditional", parent)
                    continue
                route = canonical_api_route(operation, prefix)
                for argument in arguments[1:]:
                    handler = _name(argument)
                    if not handler:
                        unresolved(path, f"Express route at line {receiver.line} has an unresolved handler", parent)
                        continue
                    root, separator, suffix = handler.partition(".")
                    qualified = imports_by_path[path].get(root, f"{javascript_module_name(path)}.{root}")
                    if separator:
                        qualified += "." + suffix
                    routes.append({
                        "file_path": path, "file_hash": sources[path][1], "line": receiver.line,
                        "route": route, "handler": qualified, "receiver": receiver.value,
                        "confidence": 0.9, "provenance": "javascript-static:router-declaration",
                    })
                continue
            child_objects = [
                child for arg in arguments
                if (child := resolve(path, _name(arg))) is not None and objects[child] == "router"
            ]
            if not child_objects:
                # Ordinary middleware such as express.json() is not a router.
                if any(_name(arg).split(".", 1)[0] in imports_by_path[path] for arg in arguments):
                    unresolved(path, f"Express mount at line {receiver.line} has an unresolved target")
                continue
            if arguments and resolve(path, _name(arguments[0])):
                prefix = ""
            else:
                prefix = _literal_path(arguments[0]) if arguments else None
            for child in child_objects:
                registered.add(child)
                if parent is None:
                    unresolved(path, f"Express mount at line {receiver.line} has an unresolved application binding", child)
                    continue
                if prefix is None or not direct:
                    unresolved(path, f"Express mount at line {receiver.line} has a dynamic prefix or conditional registration", child)
                    continue
                children.setdefault(parent, []).append((child, prefix, path, sources[path][1], receiver.line))
    mounts: set[tuple[str, str, str, str, str, int]] = set()
    queue = [(key, "", (key,), ()) for key, kind in sorted(objects.items()) if kind == "app"]
    while queue:
        parent, prefix, seen, evidence = queue.pop()
        for child, local_prefix, path, digest, line in children.get(parent, []):
            if child in seen or len(seen) >= 32:
                unresolved(path, f"Express mount at line {line} has a cycle or exceeds 32 levels", child)
                continue
            mounted_prefix = join_api_paths(prefix, local_prefix)
            witnesses = (*evidence, (path, digest, line))
            for evidence_path, evidence_hash, evidence_line in witnesses:
                mounts.add((*child, mounted_prefix, evidence_path, evidence_hash, evidence_line))
            if len(mounts) >= 1024:
                unresolved(path, "Express router expansion exceeded 1024 evidence records", child)
                return routes, [], diagnostics, registered
            queue.append((child, mounted_prefix, (*seen, child), witnesses))
    return routes, sorted(mounts), diagnostics, registered

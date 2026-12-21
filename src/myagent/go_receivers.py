"""Bounded, source-backed Go concrete receiver flow (not a type checker).

Only straight-line local bindings and local factories with one proven concrete
return type are followed. Branches/closures are barriers, writes invalidate old
bindings, and missing/duplicate declarations never become unique dispatch.
"""
from __future__ import annotations

import hashlib
import re
from bisect import bisect_right
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Sequence

from myagent.index_records import EdgeRecord


_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
_ASSIGN = re.compile(rf"^(?P<lhs>{_IDENT}(?:\s*,\s*{_IDENT})*)\s*(?P<op>:=|=(?!=))\s*(?P<rhs>.*)$", re.S)
_WRITES = re.compile(rf"(?<![\w.])({_IDENT}(?:\s*,\s*{_IDENT})*)\s*(?::=|=(?!=)|\+\+|--|[+*/-]=)")
_CALL = re.compile(rf"(?<![\w.])({_IDENT})\s*\.\s*({_IDENT})\s*\(")
_HEADER = re.compile(rf"[ \t]*func\s+(?:\((?P<receiver>[^)]*)\)\s*)?(?P<name>{_IDENT})\s*\(")


@dataclass(frozen=True)
class _Value:
    owner: str
    witnesses: tuple[str, ...]


@dataclass(frozen=True)
class _Function:
    path: str
    module: str
    symbol: str
    body: str
    body_start: int
    parameters: frozenset[str]
    receiver: str
    statements: tuple[tuple[int, str], ...]


def _matching(code: str, opening: int) -> int | None:
    pairs = {"(": ")", "[": "]", "{": "}"}
    if opening < 0 or opening >= len(code) or code[opening] not in pairs:
        return None
    stack: list[str] = []
    for index in range(opening, len(code)):
        char = code[index]
        if char in pairs:
            stack.append(pairs[char])
        elif char in ")]}":
            if not stack or stack.pop() != char:
                return None
            if not stack:
                return index
    return None


def _statements(body: str) -> tuple[tuple[int, str], ...]:
    """Split only at balanced statement boundaries; offsets remain intact."""
    result: list[tuple[int, str]] = []
    start = 0
    stack: list[str] = []
    pairs = {"(": ")", "[": "]", "{": "}"}
    for index, char in enumerate(body):
        if char in pairs:
            stack.append(pairs[char])
        elif char in ")]}":
            if not stack or stack.pop() != char:
                return ()
        if char in "\n;" and not stack:
            text = body[start:index]
            if text.strip():
                result.append((start, text))
            start = index + 1
    if stack:
        return ()
    if body[start:].strip():
        result.append((start, body[start:]))
    return tuple(result)


def concrete_receiver_edges(
    sources: Mapping[str, tuple[str, str, str]],
    symbols: Sequence[Mapping[str, object]],
    calls: Iterable[Mapping[str, object]],
    *,
    mask: Callable[[str], str],
    split: Callable[[str], tuple[str, ...] | None],
) -> Iterable[EdgeRecord]:
    """Resolve receiver calls via actual constructor returns, never leaf names.

    ``sources`` contains current hash-checked (source, hash, package) tuples.
    Only indexed call sites are emitted; all proof inputs are from that same
    source snapshot. Factories are followed at most eight calls deep.
    """
    masked = {path: mask(source) for path, (source, _hash, _module) in sources.items()}
    newlines = {path: [-1] + [i for i, c in enumerate(code) if c == "\n"] for path, code in masked.items()}
    by_symbol: dict[str, list[Mapping[str, object]]] = {}
    for row in symbols:
        by_symbol.setdefault(str(row["qualified_name"]), []).append(row)
    unique = {name: rows[0] for name, rows in by_symbol.items() if len(rows) == 1}
    types = {name for name, row in unique.items() if row["kind"] == "class"}
    functions: dict[str, _Function] = {}
    free: dict[tuple[str, str], str] = {}
    methods: dict[tuple[str, str], str] = {}
    for symbol, row in unique.items():
        if row["kind"] not in {"function", "method", "test"}:
            continue
        path = str(row["file_path"])
        if path not in masked:
            continue
        code = masked[path]
        line = int(row["start_line"])
        offsets = newlines[path]
        if not 1 <= line <= len(offsets):
            continue
        start = offsets[line - 1] + 1
        header = _HEADER.match(code, start)
        if header is None:
            continue
        opening = header.end() - 1
        closing = _matching(code, opening)
        if closing is None:
            continue
        # Limit signatures to ordinary result types. Anonymous struct/interface
        # results and generic declarations are deliberately unsupported.
        body_start = code.find("{", closing + 1)
        if body_start < 0 or re.search(r"\b(?:func|struct|interface)\b", code[closing + 1:body_start]):
            continue
        body_end = _matching(code, body_start)
        if body_end is None:
            continue
        body = code[body_start + 1:body_end]
        statements = _statements(body)
        if not statements:
            continue
        # Labels are top-level statements. A field name inside a composite
        # literal also ends in ':' and must not be mistaken for a goto label.
        if re.search(r"\bgoto\b", body) or any(
            re.match(rf"^\s*{_IDENT}\s*:(?!=)", statement)
            for _offset, statement in statements
        ):
            continue
        parameter_parts = split(code[opening + 1:closing]) or ()
        parameter_names: set[str] = set()
        pending_names: list[str] = []
        for part in parameter_parts:
            named = re.fullmatch(rf"\s*({_IDENT})\s+(.+)", part, re.S)
            if named and named.group(1) not in {"chan", "func", "interface", "struct", "map"}:
                parameter_names.update((*pending_names, named.group(1)))
                pending_names.clear()
            elif re.fullmatch(_IDENT, part.strip()):
                pending_names.append(part.strip())
            else:
                pending_names.clear()
        params = frozenset(parameter_names)
        receiver_text = header.group("receiver") or ""
        receiver_match = re.fullmatch(rf"\s*({_IDENT})\s+\*?({_IDENT})\s*", receiver_text)
        receiver = receiver_match.group(1) if receiver_match else ""
        module = sources[path][2]
        functions[symbol] = _Function(path, module, symbol, body, body_start + 1, params, receiver, statements)
        name = header.group("name")
        if receiver_match:
            owner = f"{module}.{receiver_match.group(2)}"
            if symbol == f"{owner}.{name}" and owner in types:
                methods[owner, name] = symbol
        elif symbol == f"{module}.{name}":
            free[module, name] = symbol

    # Keep only actual raw call sites so comments, signatures, and literal
    # contents cannot generate new relationships through this pass.
    raw: dict[tuple[str, str, int, str], Mapping[str, object]] = {}
    requested: set[str] = set()
    for edge in calls:
        endpoint = str(edge["dst_symbol"])
        if not re.fullmatch(rf"{_IDENT}\.{_IDENT}", endpoint):
            continue
        source = str(edge["src_symbol"])
        path = str(edge["file_path"])
        if source in functions and path == functions[source].path:
            raw[path, source, int(edge["line"]), endpoint] = edge
            requested.add(source)

    summaries: dict[str, _Value | None] = {}
    active: set[str] = set()

    def witness(function: _Function, offset: int) -> str:
        line = bisect_right(newlines[function.path], function.body_start + offset - 1)
        return f"{function.path}:{line}:{sources[function.path][1]}"

    def extend(value: _Value | None, function: _Function, offset: int) -> _Value | None:
        if value is None:
            return None
        witnesses = tuple(dict.fromkeys((*value.witnesses, witness(function, offset))))
        return _Value(value.owner, witnesses) if len(witnesses) <= 24 else None

    def expression(text: str, env: dict[str, _Value | None], function: _Function, depth: int) -> _Value | None:
        text = text.strip()
        literal = re.match(rf"&?({_IDENT})\s*\{{", text)
        if literal:
            owner = f"{function.module}.{literal.group(1)}"
            closing = _matching(text, literal.end() - 1)
            if owner in types and literal.group(1) not in env and closing == len(text) - 1:
                return _Value(owner, ())
            return None
        if re.fullmatch(_IDENT, text):
            return env.get(text)
        call = re.match(rf"({_IDENT})(?:\s*\.\s*({_IDENT}))?\s*\(", text)
        if call is None or _matching(text, call.end() - 1) != len(text) - 1:
            return None
        name, method = call.groups()
        if method:
            receiver = env.get(name)
            target = methods.get((receiver.owner, method)) if receiver else None
        else:
            target = free.get((function.module, name)) if name not in env else None
        return summary(target, depth + 1) if target else None

    def summary(symbol: str, depth: int) -> _Value | None:
        if symbol in summaries:
            return summaries[symbol]
        if symbol in active or depth > 8 or symbol not in functions:
            return None
        active.add(symbol)
        try:
            values, _edges = flow(functions[symbol], depth, emit=False)
            value = values[0] if values and all(v is not None and v.owner == values[0].owner for v in values) else None
            if value:
                witnesses = tuple(dict.fromkeys(w for v in values if v for w in v.witnesses))
                value = _Value(value.owner, witnesses) if len(witnesses) <= 24 else None
            # Depth/cycle cutoffs must not poison another independent query.
            if value is not None:
                summaries[symbol] = value
            return value
        finally:
            active.remove(symbol)

    def flow(function: _Function, depth: int, *, emit: bool) -> tuple[list[_Value | None], list[EdgeRecord]]:
        env: dict[str, _Value | None] = dict.fromkeys(function.parameters)
        if function.receiver:
            env[function.receiver] = _Value(function.symbol.rsplit(".", 1)[0], ())
        returns: list[_Value | None] = []
        output: list[EdgeRecord] = []
        for offset, statement in function.statements:
            stripped = statement.strip()
            # Even an uninitialized local declaration shadows a package
            # factory/type. Never borrow the global identity for such names.
            declaration = re.match(rf"(?:var|const|type)\s+({_IDENT})\b", stripped)
            if declaration:
                env[declaration.group(1)] = None
            if re.match(r"(?:var|const|type)\s*\(", stripped):
                for declared in re.finditer(rf"(?m)^\s*({_IDENT})\b", stripped[stripped.find("(") + 1:]):
                    env[declared.group(1)] = None
            # Nested scopes, closures, loops, and branches are barriers. Any
            # variable they write loses its old binding. A non-nil nested
            # return makes a factory summary unknown (never pick one branch).
            complex_scope = bool(re.match(r"(?:if|for|switch|select|else|go|defer)\b|^\{", stripped) or re.search(r"\bfunc\s*\(", stripped))
            if complex_scope:
                for write in _WRITES.finditer(statement):
                    for name in write.group(1).split(","):
                        env[name.strip()] = None
                for returned in re.finditer(r"\breturn\s+([^\n;}]+)", statement):
                    first = (split(returned.group(1)) or ("",))[0].strip()
                    if first != "nil":
                        returns.append(None)
                for address in re.finditer(rf"&\s*({_IDENT})\b(?!\s*\{{)", statement):
                    env[address.group(1)] = None
                continue
            for address in re.finditer(rf"&\s*({_IDENT})\b(?!\s*\{{)", statement):
                env[address.group(1)] = None
            if emit:
                for call in _CALL.finditer(statement):
                    receiver, method = call.groups()
                    value = env.get(receiver)
                    target = methods.get((value.owner, method)) if value else None
                    line = bisect_right(newlines[function.path], function.body_start + offset + call.start() - 1)
                    raw_edge = raw.get((function.path, function.symbol, line, f"{receiver}.{method}"))
                    if target and raw_edge and value:
                        proof = "|".join((*value.witnesses, witness(function, offset)))
                        output.append(EdgeRecord(function.symbol, target, str(raw_edge["edge_type"]), function.path, line, sources[function.path][1], 0.86, "index-derived:go-concrete-receiver:" + hashlib.sha256(proof.encode()).hexdigest()))
            if stripped.startswith("return "):
                parts = split(stripped[7:])
                first = parts[0].strip() if parts else ""
                if first != "nil":
                    returns.append(extend(expression(first, env, function, depth), function, offset))
                break
            assignment = _ASSIGN.fullmatch(stripped)
            if assignment:
                lhs = [name.strip() for name in assignment.group("lhs").split(",")]
                parts = split(assignment.group("rhs"))
                value = expression(parts[0], env, function, depth) if parts else None
                for name in lhs:
                    env[name] = None
                if lhs[0] != "_":
                    env[lhs[0]] = extend(value, function, offset)
            else:
                for write in _WRITES.finditer(statement):
                    for name in write.group(1).split(","):
                        env[name.strip()] = None
        return returns, output

    for symbol in sorted(requested):
        _returns, output = flow(functions[symbol], 0, emit=True)
        yield from output

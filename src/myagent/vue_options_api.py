"""Prove component-owned Vue Options API state without global this aliases.

Targets describe source definitions, not shared runtime component instances.
Both native and fallback analyzers use the same offset-based proof. Dynamic
options, conditional data returns and uncertain receiver scopes stay unbound.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, replace

from myagent.index_records import EdgeRecord, SymbolRecord
from myagent.relationship_inference import (
    javascript_import_targets,
    javascript_module_name,
)
from myagent.vue_templates import vue_source

_NAME = r"[A-Za-z_$][\w$]*"
_ASSIGNMENT = r"(?:\*\*|>>>|<<|>>|&&|\|\||\?\?|[+\-*/%&|^])=|=(?!=|>)"


@dataclass(frozen=True)
class OptionsState:
    name: str
    target: str
    kind: str
    line: int
    owner: str
    setter_owner: str = ""


@dataclass(frozen=True)
class _Property:
    name: str
    key: int
    value: int
    end: int
    method: bool
    asynchronous: bool = False


@dataclass(frozen=True)
class _Member:
    name: str
    owner: str
    kind: str
    key: int
    start: int
    end: int
    binds_this: bool


@dataclass(frozen=True)
class _Component:
    source: str
    code: str
    states: tuple[OptionsState, ...]
    members: tuple[_Member, ...]
    registered_components: tuple[tuple[str, str], ...] | None = None


def collect_options_api_state(
    source: str, module: str, *, setup_code: str = "",
) -> tuple[OptionsState, ...]:
    """Return unique Options state, excluding names owned by ``script setup``.

    Vue permits a component to contain both an Options ``<script>`` block and
    a ``<script setup>`` block.  The two blocks share the component instance
    namespace, so a same-named binding cannot be attributed safely.  Different
    names are independent and can be retained as bounded relationship
    evidence.
    """
    component = _component(source, module)
    if component is None:
        return ()
    return _without_setup_collisions(component.states, setup_code, module)


def collect_options_api_components(
    source: str, module: str,
) -> tuple[tuple[str, str], ...] | None:
    """Return local component keys and bindings from one static Options object.

    The result is intentionally empty for dynamic, spread, computed, duplicate,
    or otherwise unprovable ``components`` registrations.
    """
    component = _component(source, module)
    if component is None:
        return None
    return component.registered_components


def normalize_options_api_edges(
    path: str, source: str,
    analysis: tuple[tuple[SymbolRecord, ...], tuple[EdgeRecord, ...], str],
) -> tuple[tuple[SymbolRecord, ...], tuple[EdgeRecord, ...], str]:
    """Connect script writers, computed getters and template state resources."""
    if not path.lower().endswith(".vue"):
        return analysis
    module = javascript_module_name(path)
    component = _component(source, module)
    if component is not None and "<script" in source:
        vue = vue_source(source)
        component = replace(
            component,
            states=_without_setup_collisions(component.states, vue.setup_code, module),
        )
    if component is None or not component.states:
        return _normalize_unsupported_options_state(path, source, analysis)
    symbols, original_edges, provenance = analysis
    states = {item.name: item for item in component.states}
    code, script = component.code, component.source
    # Line-only analyzer edges cannot distinguish two compact methods. Remove
    # their known this-state observations and rebuild from exact source offsets.
    proven_members = [
        member for member in component.members
        if member.binds_this and not re.search(
            r"\b(?:function|class|eval)\b|\)\s*\{(?!\s*$)",
            code[member.start:member.end],
        )
    ]
    member_lines = {
        line
        for member in proven_members
        for line in range(_line(script, member.key), _line(script, member.end) + 1)
    }
    edges = [
        edge for edge in original_edges
        if not (
            edge.edge_type in {"READS_STATE", "WRITES_STATE"}
            and edge.line in member_lines
            and re.fullmatch(rf"this\.({'|'.join(map(re.escape, states))})(?:\..*)?", edge.dst_symbol)
        )
    ]
    extra_symbols = list(symbols)
    file_hash = next((item.file_hash for item in symbols), "")
    for member in component.members:
        if not any(item.qualified_name == member.owner for item in extra_symbols):
            extra_symbols.append(SymbolRecord(
                member.name, member.owner, "function", path, _line(script, member.key),
                _line(script, member.end), file_hash, 0.84,
                provenance + ":options-member",
            ))
        if member not in proven_members:
            continue
        # Nested functions, classes, object methods, accessors and dynamic
        # evaluation change or obscure the receiver. Keep their this accesses
        # outside the qualified proof. Arrow callbacks retain the receiver.
        body = code[member.start:member.end]
        for match in re.finditer(
            rf"(?<![\w$.])this\s*\.\s*({_NAME})"
            rf"((?:\s*\.\s*{_NAME})*)", body,
        ):
            state = states.get(match.group(1))
            if state is None:
                continue
            target = state.target + re.sub(r"\s+", "", match.group(2))
            tail = body[match.end():]
            if re.match(r"\s*(?:\(|\[)", tail):
                continue
            assigned = re.match(rf"\s*({_ASSIGNMENT})", tail)
            updated = re.match(r"[^\S\r\n\u2028\u2029]*(\+\+|--)", tail)
            prefixed = re.search(r"(\+\+|--)\s*$", body[:match.start()])
            operation = (assigned.group(1) if assigned else updated.group(1)
                         if updated else prefixed.group(1) if prefixed else "")
            line = _line(script, member.start + match.start())
            types = [] if operation == "=" else ["READS_STATE"]
            if operation and state.kind == "options":
                types.append("WRITES_STATE")
            for edge_type in types:
                edges.append(EdgeRecord(
                    member.owner, target, edge_type, path, line, file_hash, 0.84,
                    provenance + ":options-state",
                ))
            if state.kind == "options-computed" and operation != "=":
                edges.append(EdgeRecord(
                    member.owner, state.owner, "CALLS", path, line, file_hash, 0.84,
                    provenance + ":options-computed-execution",
                ))
            if (
                state.kind == "options-computed"
                and state.setter_owner
                and operation
                and not match.group(2).strip()
            ):
                edges.append(EdgeRecord(
                    member.owner, state.setter_owner, "CALLS", path, line, file_hash, 0.84,
                    provenance + ":options-computed-setter",
                ))
    from myagent.code_index import _unique_edges
    from myagent.javascript_aliases import (
        bound_reference_edges,
        vue_options_api_method_bindings,
    )
    # The fallback analyzer may find only the first compact method on a line.
    # Rebind events after adding source-proven member symbols, so later methods
    # can still become executable entry points.
    bindings = vue_options_api_method_bindings(
        script, extra_symbols, module, javascript_import_targets(path, script),
    )
    rebound = [
        bound
        for edge in edges
        for bound in (
            bound_reference_edges(edge, bindings)
            if edge.edge_type == "BINDS_EVENT" and edge.src_symbol == module
            and not edge.provenance.endswith(":destructured-reference")
            else (edge,)
        )
    ]
    return tuple(extra_symbols), tuple(_unique_edges(rebound)), provenance


def _normalize_unsupported_options_state(
    path: str, source: str,
    analysis: tuple[tuple[SymbolRecord, ...], tuple[EdgeRecord, ...], str],
) -> tuple[tuple[SymbolRecord, ...], tuple[EdgeRecord, ...], str]:
    """Keep rejected Options API state as an explicit investigation boundary.

    A failed static proof must not silently turn ``this.foo`` into a generic
    graph state node.  Such a node is shared by unrelated components and lets
    task traversal claim that dynamic state is understood.  Replace only the
    Vue Options API state observations with non-traversable boundary edges;
    setup scripts and unrelated lexical state remain untouched.
    """
    if not path.lower().endswith(".vue") or "<script setup" in source.lower():
        return analysis
    vue = vue_source(source)
    script = vue.script_code
    if not script.strip() or not re.search(r"\bexport\s+default\b", script):
        return analysis
    from myagent.code_index import _unique_edges

    symbols, original_edges, provenance = analysis
    module = javascript_module_name(path)
    boundary_edges: list[EdgeRecord] = []
    retained: list[EdgeRecord] = []
    for edge in original_edges:
        edge_type = str(edge.edge_type).upper()
        target = str(edge.dst_symbol).strip()
        if edge_type not in {"READS_STATE", "WRITES_STATE"}:
            retained.append(edge)
            continue
        # Only edges owned by the component or its script members can be
        # Options state.  A template's module edge is included because it is
        # the user-visible readback that may depend on the rejected state.
        source_symbol = str(edge.src_symbol)
        generic = bool(re.fullmatch(r"this\.[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*", target))
        generic = generic or bool(re.fullmatch(r"[A-Za-z_$][\w$]*", target))
        owned = source_symbol == module or source_symbol.startswith(module + ".")
        if not generic or not owned:
            retained.append(edge)
            continue
        boundary_edges.append(EdgeRecord(
            edge.src_symbol,
            target,
            "UNRESOLVED_STATE",
            edge.file_path,
            edge.line,
            edge.file_hash,
            max(0.8, float(edge.confidence)),
            f"{edge.provenance}:dynamic-options-state",
        ))
    # A dynamic data/computed return may leave no script-side ``this.foo``
    # observation at all.  Template consumption is still a relevant state
    # boundary, so retain conservative bare-name witnesses at the expression
    # line instead of declaring the component understood from an empty graph.
    if not re.search(r"\b(?:data|computed|methods|props)\s*[:(]", script):
        return tuple(symbols), tuple(_unique_edges([*retained, *boundary_edges])), provenance
    reserved = {
        "true", "false", "null", "undefined", "this", "return", "typeof",
        "new", "Math", "Date", "JSON", "Array", "Object", "String", "Number",
    }
    known_targets = {(edge.dst_symbol, edge.line) for edge in boundary_edges}
    for expression in vue.expressions:
        for match in re.finditer(rf"\b({_NAME})\b", expression.expression):
            name = match.group(1)
            if name in reserved or name in expression.shadowed:
                continue
            key = (name, int(expression.line or 1))
            if key in known_targets:
                continue
            boundary_edges.append(EdgeRecord(
                module,
                name,
                "UNRESOLVED_STATE",
                path,
                int(expression.line or 1),
                next((item.file_hash for item in symbols), ""),
                0.78,
                "vue-template:dynamic-options-state",
            ))
            known_targets.add(key)
    if not boundary_edges:
        return analysis
    return tuple(symbols), tuple(_unique_edges([*retained, *boundary_edges])), provenance


def _component(source: str, module: str) -> _Component | None:
    from myagent.code_index import _mask_vue_expression
    # Mask SFC tags before lexing: </script> is not a JavaScript regex.
    if "<script" in source:
        vue = vue_source(source)
        script = vue.script_code
    else:
        script = source
    code = _mask_vue_expression(script)
    if code is None:
        return None
    groups = _groups(code)
    if groups is None:
        return None
    exports = list(re.finditer(r"\bexport\s+default\b", code))
    if len(exports) != 1 or _depth(code, exports[0].start()) != 0:
        return None
    cursor = _space(code, exports[0].end())
    factory = re.match(rf"({_NAME}(?:\s*\.\s*{_NAME})?)\s*\(\s*(?=\{{)", code[cursor:])
    wrapper_end = None
    if factory:
        callee = re.sub(r"\s+", "", factory.group(1))
        root, separator, suffix = callee.partition(".")
        imports = javascript_import_targets("component.vue", script)
        target = imports.get(root, "") + ("." + suffix if separator else "")
        if target != "vue.defineComponent":
            return None
        # The import must stay a unique, stable receiver.
        if re.search(rf"\b(?:const|let|var|function|class)\s+{re.escape(root)}\b|"
                     rf"(?<![\w$.])(?:{re.escape(callee)}|{re.escape(root)})"
                     rf"\s*(?:{_ASSIGNMENT}|\+\+|--)", code):
            return None
        wrapper_start = cursor + factory.group().index("(")
        wrapper_end = groups.get(wrapper_start)
        cursor += factory.end()
    if cursor >= len(code) or code[cursor] != "{":
        return None
    closing = groups.get(cursor)
    if closing is None:
        return None
    expression_end = closing
    if wrapper_end is not None:
        if code[closing + 1:wrapper_end].strip():
            return None
        expression_end = wrapper_end
    following = code[expression_end + 1:].lstrip()
    # Postfix operations or object composition invalidate the literal export.
    if following and following[0] in ".([?:+-*/|&":
        return None
    props = _properties(code, cursor + 1, closing, groups)
    if props is None or any(item.name in {"mixins", "extends", "setup"} for item in props):
        return None
    counts = Counter(item.name for item in props)
    if any(counts[name] > 1 for name in ("data", "computed", "methods", "props")):
        return None
    by_name = {item.name: item for item in props}
    registered_components = (
        None if counts["components"] > 1
        else _options_component_bindings(code, by_name.get("components"), groups)
    )
    states: list[OptionsState] = []
    members: list[_Member] = []
    collisions: list[str] = []
    data = by_name.get("data")
    if data:
        member = _callable(code, data, f"{module}.data", "data", groups)
        if member:
            members.append(member)
            returned = _data_object(code, member, groups)
            if returned:
                keys = _properties(code, returned[0] + 1, returned[1], groups)
                if keys is not None:
                    collisions.extend(item.name for item in keys)
                    for item in keys:
                        states.append(OptionsState(
                            item.name, f"{module}.$options.{item.name}", "options",
                            _line(script, item.key), member.owner,
                        ))
    for kind in ("computed", "methods"):
        group = by_name.get(kind)
        if group is None:
            continue
        if group.method or code[group.value:group.value + 1] != "{":
            return None
        group_end = groups.get(group.value)
        if group_end is None or code[group_end + 1:group.end].strip():
            return None
        entries = _properties(code, group.value + 1, group_end, groups)
        if entries is None:
            return None
        collisions.extend(item.name for item in entries)
        entry_counts = Counter(item.name for item in entries)
        for item in entries:
            if entry_counts[item.name] != 1:
                continue
            member = _callable(code, item, f"{module}.{item.name}", kind, groups)
            if (
                member is None and kind == "computed"
                and not item.method and code[item.value:item.value + 1] == "{"
            ):
                getter_end = groups.get(item.value)
                getter_props = (
                    _properties(code, item.value + 1, getter_end, groups)
                    if getter_end is not None else None
                )
                # Getter-only computed objects are still executable computed
                # members, but they do not expose a setter. Writable getter /
                # setter objects require a distinct setter execution proof.
                if getter_props is not None and {p.name for p in getter_props} == {"get"} and len(getter_props) == 1:
                    getter_prop = getter_props[0]
                    getter = _callable(
                        code, getter_prop, f"{module}.{item.name}", kind, groups,
                    )
                    if getter:
                        member = replace(getter, name=item.name, key=item.key)
                elif getter_props is not None and {p.name for p in getter_props} == {"get", "set"} and len(getter_props) == 2:
                    getter_prop = next((p for p in getter_props if p.name == "get"), None)
                    setter_prop = next((p for p in getter_props if p.name == "set"), None)
                    getter = _callable(
                        code, getter_prop, f"{module}.{item.name}", kind, groups,
                    ) if getter_prop is not None else None
                    setter = _callable(
                        code, setter_prop, f"{module}.{item.name}.set", "computed-setter", groups,
                    ) if setter_prop is not None else None
                    setter_body = code[setter.start:setter.end] if setter else ""
                    # An empty/no-op setter is not enough to prove a writable
                    # component property. Require an explicit receiver use so
                    # dynamic or unrelated setter objects remain unresolved.
                    if getter and setter and setter.binds_this and re.search(r"\bthis\s*\.", setter_body):
                        member = replace(getter, name=item.name, key=item.key)
                        members.append(replace(
                            setter, name=item.name, key=setter_prop.key,
                        ))
            if member:
                members.append(member)
                if kind == "computed":
                    states.append(OptionsState(
                        item.name, f"{module}.$options.{item.name}", "options-computed",
                        _line(script, item.key), member.owner,
                        f"{module}.{item.name}.set" if any(
                            candidate.name == item.name
                            and candidate.owner == f"{module}.{item.name}.set"
                            for candidate in members
                        ) else "",
                    ))
    # Prop resolution shares the component instance namespace with state.
    prop_declaration = by_name.get("props")
    if prop_declaration:
        prop_end = groups.get(prop_declaration.value)
        if prop_end is None or code[prop_end + 1:prop_declaration.end].strip():
            return None
        if code[prop_declaration.value] == "{":
            prop_entries = _properties(code, prop_declaration.value + 1, prop_end, groups)
            if prop_entries is None:
                return None
            collisions.extend(item.name for item in prop_entries)
        elif code[prop_declaration.value] == "[":
            raw = script[prop_declaration.value + 1:prop_end]
            if not re.fullmatch(
                rf"\s*(?:(?:'{_NAME}'|\"{_NAME}\")\s*,\s*)*"
                rf"(?:'{_NAME}'|\"{_NAME}\")?\s*,?\s*", raw,
            ):
                return None
            collisions.extend(re.findall(rf"['\"]({_NAME})['\"]", raw))
        else:
            return None
    name_counts = Counter(collisions)
    # A component method and a top-level function with the same qualified
    # analyzer identity cannot safely share a writer/getter node.
    external_names = {
        match.group(1)
        for match in re.finditer(rf"\b(?:function|class|const|let|var)\s+({_NAME})", code)
        if not cursor <= match.start() <= closing and _depth(code, match.start()) == 0
    }
    if "data" in external_names:
        return None
    states = [item for item in states if name_counts[item.name] == 1]
    states = [item for item in states
              if item.kind != "options-computed" or item.name not in external_names]
    members = [item for item in members
               if item.name not in external_names
               and (item.name == "data" or name_counts[item.name] == 1)]
    return _Component(script, code, tuple(states), tuple(members), registered_components)


def _without_setup_collisions(
    states: tuple[OptionsState, ...], setup_code: str, module: str,
) -> tuple[OptionsState, ...]:
    """Drop Options state whose public name is bound by ``script setup``.

    This helper intentionally uses the shared lexical fallback rather than a
    broad token scan.  Nested locals therefore do not shadow component-level
    Options state, while top-level imports and declarations do.
    """
    if not setup_code.strip() or not states:
        return states
    from myagent.code_index import (
        _heuristic_line_scopes,
        _javascript_binding_context,
        _javascript_binding_declarations,
    )
    lines = setup_code.splitlines()
    scopes = _heuristic_line_scopes(lines, module)
    code, visible, _offsets, records, _depth = _javascript_binding_context(
        lines, scopes, module,
    )
    declarations, _functions = _javascript_binding_declarations(
        code, visible, records, module,
    )
    names = {
        str(name)
        for name, count in declarations.get(module, {}).items()
        if count > 0
    }
    # The lexical declaration helper deliberately excludes imports.  Import
    # aliases are still component-level bindings and must participate in the
    # collision check.
    names.update(javascript_import_targets("component.vue", setup_code))
    return tuple(item for item in states if item.name not in names)


def _callable(code: str, prop: _Property, owner: str, kind: str,
              groups: dict[int, int]) -> _Member | None:
    cursor = prop.value
    arrow = False
    if prop.asynchronous and kind != "methods":
        return None
    if not prop.method:
        function = re.match(rf"(?:async\s+)?function(?:\s+{_NAME})?\s*(?=\()", code[cursor:])
        if function:
            if code[cursor:cursor + function.end()].startswith("async") and kind != "methods":
                return None
            cursor += function.end()
        else:
            arrow = True
            asynchronous = re.match(r"async\s+", code[cursor:])
            if asynchronous:
                cursor += asynchronous.end()
    if cursor >= len(code):
        return None
    if code[cursor] == "(":
        parameters_end = groups.get(cursor)
        if parameters_end is None:
            return None
        cursor = _space(code, parameters_end + 1)
    elif arrow:
        parameter = re.match(_NAME, code[cursor:])
        if parameter is None:
            return None
        cursor = _space(code, cursor + parameter.end())
    else:
        return None
    if arrow:
        if code[cursor:cursor + 2] != "=>":
            return None
        cursor = _space(code, cursor + 2)
        # Arrow data/computed may return an object or expression directly.
        if code[cursor:cursor + 1] == "(":
            end = groups.get(cursor)
            if end is None or code[end + 1:prop.end].strip():
                return None
            return _Member(prop.name, owner, kind + "-expression", prop.key,
                           cursor + 1, end, False)
    if code[cursor:cursor + 1] != "{":
        return None
    end = groups.get(cursor)
    if end is None or code[end + 1:prop.end].strip():
        return None
    return _Member(prop.name, owner, kind, prop.key, cursor + 1, end, not arrow)


def _data_object(code: str, member: _Member, groups: dict[int, int]) -> tuple[int, int] | None:
    body = code[member.start:member.end]
    if member.kind.endswith("-expression"):
        start = _space(code, member.start)
        end = groups.get(start)
        return (start, end) if end is not None and not code[end + 1:member.end].strip() else None
    # Require one unconditional outer return. Nested/conditional returns and
    # early exits cannot establish one stable component-state definition.
    returns = list(re.finditer(r"\breturn\b", body))
    if len(returns) != 1 or re.search(r"\b(?:if|switch|for|while|try|function|class|throw)\b", body):
        return None
    pos = member.start + returns[0].end()
    gap = re.match(r"\s*", code[pos:]).group()
    if any(char in gap for char in "\r\n\u2028\u2029"):
        return None  # JavaScript's return-newline automatic semicolon insertion.
    start = pos + len(gap)
    parenthesized = code[start:start + 1] == "("
    if parenthesized:
        start = _space(code, start + 1)
    if code[start:start + 1] != "{":
        return None
    end = groups.get(start)
    if end is None:
        return None
    tail = code[end + 1:member.end].strip()
    allowed_tail = (")", ");") if parenthesized else ("", ";")
    if tail not in allowed_tail:
        return None
    return start, end


def _properties(code: str, start: int, end: int,
                groups: dict[int, int]) -> tuple[_Property, ...] | None:
    result = []
    cursor = start
    segment = start
    while cursor <= end:
        if cursor == end or code[cursor] == ",":
            left = _space(code, segment)
            if left < cursor:
                match = re.match(_NAME, code[left:cursor])
                if match is None:
                    return None
                value = _space(code, left + match.end())
                asynchronous = False
                if match.group() == "async" and value < cursor and code[value] != ":":
                    method_name = re.match(rf"({_NAME})\s*(?=\()", code[value:cursor])
                    if method_name is None:
                        return None
                    asynchronous = True
                    left = value
                    match = method_name
                    value = _space(code, left + match.end())
                method = code[value:value + 1] == "("
                if not method and value < cursor:
                    if code[value] != ":":
                        return None
                    value = _space(code, value + 1)
                result.append(_Property(match.group().strip(), left, value, cursor, method, asynchronous))
            segment = cursor + 1
        elif cursor in groups:
            cursor = groups[cursor]
        cursor += 1
    return tuple(result)


def _options_component_bindings(
    code: str, prop: _Property | None, groups: dict[int, int],
) -> tuple[tuple[str, str], ...] | None:
    if prop is None:
        return ()
    if prop.method or code[prop.value:prop.value + 1] != "{":
        return None
    closing = groups.get(prop.value)
    if closing is None or code[closing + 1:prop.end].strip():
        return None
    from myagent.javascript_aliases import _top_level_object_segments
    segments = _top_level_object_segments(code[prop.value + 1:closing])
    registrations: list[tuple[str, str]] = []
    seen: set[str] = set()
    for segment in segments:
        shorthand = re.fullmatch(_NAME, segment)
        alias = re.fullmatch(rf"({_NAME})\s*:\s*({_NAME})", segment)
        if shorthand:
            name = binding = shorthand.group()
        elif alias:
            name, binding = alias.groups()
        else:
            return None
        if name in seen:
            return None
        seen.add(name)
        registrations.append((name, binding))
    return tuple(registrations)


def _groups(code: str) -> dict[int, int] | None:
    stack = []
    result = {}
    pairs = {"(": ")", "{": "}", "[": "]"}
    for index, char in enumerate(code):
        if char in pairs:
            stack.append((index, char))
        elif char in ")}]":
            if not stack or pairs[stack[-1][1]] != char:
                return None
            opening, _ = stack.pop()
            result[opening] = index
    return None if stack else result


def _depth(code: str, offset: int) -> int:
    return sum(1 if char in "({[" else -1 if char in ")}]" else 0
               for char in code[:offset])


def _space(code: str, offset: int) -> int:
    while offset < len(code) and code[offset].isspace():
        offset += 1
    return offset


def _line(source: str, offset: int) -> int:
    return source.count("\n", 0, offset) + 1

"""Bind proven composable state returns without treating state as a callable.

Targets identify state definitions, not shared runtime instances. Only stable
const bindings initialized by explicitly imported Vue factories and returned
in a static object are eligible. Dynamic returns remain outside this proof.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import replace
import re

from myagent.index_records import EdgeRecord, SymbolRecord
from myagent.relationship_inference import javascript_import_targets, javascript_module_name
from myagent.vue_templates import vue_source


StateBinding = tuple[str, str]  # Qualified definition, ref/reactive/computed.
StateReturns = dict[str, dict[str, StateBinding]]
_NAME = r"[A-Za-z_$][\w$]*"
_ASSIGNMENT = r"(?:\*\*|>>>|<<|>>|&&|\|\||\?\?|[+\-*/%&|^])=|=(?!=|>)"


class _Context:
    def __init__(self, path: str, source: str):
        # The existing grammar-free lexical proof is also used by the native
        # path, so parser availability cannot change a returned-state identity.
        from myagent.code_index import (
            _heuristic_line_scopes, _javascript_binding_context,
            _javascript_binding_declarations, _mask_vue_expression,
        )

        self.module = javascript_module_name(path)
        source = source.replace("\r\n", "\n").replace("\r", "\n")
        self.script = vue_source(source).script_code if path.lower().endswith(".vue") else source
        self.code = _mask_vue_expression(self.script)
        self.lines = (self.code or "").splitlines()
        self.scopes = _heuristic_line_scopes(self.lines, self.module)
        code, visible, offsets, records, depth = _javascript_binding_context(
            self.lines, self.scopes, self.module,
        )
        self.visible, self.offsets, self.records, self.depth = visible, offsets, records, depth
        self.declarations, self.functions = _javascript_binding_declarations(
            code, visible, records, self.module,
        )
        self.imports = javascript_import_targets(path, self.script)

    def scope(self, offset: int) -> str:
        from myagent.code_index import _javascript_binding_scope
        return _javascript_binding_scope(offset, self.records, self.module)

    def chain(self, scope: str):
        while scope:
            yield scope
            if scope == self.module:
                break
            scope = scope.rsplit(".", 1)[0]

    def owner(self, scope: str, name: str) -> str:
        return next((parent for parent in self.chain(scope)
                     if name in self.declarations.get(parent, {})), "")

    def writes(self, name: str, owner: str) -> list[int]:
        assert self.code is not None
        return [
            match.start() for match in re.finditer(
                rf"(?<![\w$.]){re.escape(name)}\s*(?:{_ASSIGNMENT}|\+\+|--)|"
                rf"(?:\+\+|--)\s*{re.escape(name)}(?![\w$.])", self.code,
            )
            if self.owner(self.scope(match.start()), name) == owner
        ]

    def state_declarations(self) -> dict[str, dict[str, StateBinding]]:
        if self.code is None:
            return {}
        result: dict[str, dict[str, StateBinding]] = {}
        for match in re.finditer(
            rf"\bconst\s+({_NAME})\s*=\s*({_NAME}(?:\.{_NAME})?)\s*\(", self.code,
        ):
            name, factory = match.groups()
            scope = self.scope(match.start())
            expected_depth = self.depth(self.records[scope][0]) + 1 if scope in self.records else 0
            root, separator, suffix = factory.partition(".")
            if self.owner(scope, root):
                continue
            if re.search(rf"(?<![\w$.]){re.escape(factory)}\s*(?:{_ASSIGNMENT}|\+\+|--)", self.code):
                continue
            target = self.imports.get(root, "") + ("." + suffix if separator else "")
            if (
                target not in {"vue.ref", "vue.reactive", "vue.computed"}
                or self.declarations.get(scope, {}).get(name) != 1
                or self.depth(match.start()) != expected_depth
                or len(self.writes(name, scope)) != 1
            ):
                continue
            result.setdefault(scope, {})[name] = (f"{scope}.{name}", target.rsplit(".", 1)[-1])
        return result

    def returns(self, local: dict[str, dict[str, StateBinding]]) -> StateReturns:
        from myagent.code_index import _javascript_fallback_return_bindings

        if not local:
            return {}
        values = {scope: {name: value[0] for name, value in names.items()}
                  for scope, names in local.items()}
        kinds = {binding[0]: binding for names in local.values() for binding in names.values()}
        returned = _javascript_fallback_return_bindings(
            self.lines, line_scopes=self.scopes, module=self.module, value_bindings=values,
        )
        return {factory: {prop: kinds[target] for prop, target in properties.items()}
                for factory, properties in returned.items()}


def collect_composable_state_returns(path: str, source: str) -> StateReturns:
    """Collect static state properties under their exact factory identities."""
    if "return" not in source and "=>" not in source:
        return {}
    if not any(name in source for name in ("ref", "reactive", "computed")):
        return {}
    context = _Context(path, source)
    return context.returns(context.state_declarations())


def bind_composable_state_accesses(
    path: str, source: str, file_hash: str,
    analysis: tuple[tuple[SymbolRecord, ...], tuple[EdgeRecord, ...], str],
    external_returns: StateReturns | None = None,
) -> tuple[tuple[SymbolRecord, ...], tuple[EdgeRecord, ...], str]:
    """Connect returned-state writers and consumers to one definition node."""
    from myagent.code_index import (
        _javascript_fallback_reference_bindings, _javascript_static_object_pairs,
        _unique_edges, _vue_template_relationships,
    )

    source = source.replace("\r\n", "\n").replace("\r", "\n")

    if not external_returns and not (
        ("return" in source or "=>" in source)
        and any(name in source for name in ("ref", "reactive", "computed"))
    ):
        return analysis
    context = _Context(path, source)
    if context.code is None:
        return analysis
    local_states = context.state_declarations()
    returns = dict(external_returns or {})
    returns.update(context.returns(local_states))
    if not returns:
        if local_states:
            return _normalize_unsupported_composable_state(path, source, analysis, context, local_states)
        return analysis
    kinds = {binding[0]: binding for properties in returns.values() for binding in properties.values()}
    state_references = _javascript_fallback_reference_bindings(
        context.lines, line_scopes=context.scopes, module=context.module,
        reference_targets=context.imports,
        external_return_bindings={factory: {prop: binding[0] for prop, binding in properties.items()}
                                  for factory, properties in returns.items()},
        include_local_returns=False,
    )
    aliases: dict[str, dict[str, StateBinding]] = {}
    for match in re.finditer(r"\bconst\s+(\{[^{}]*\})", context.code):
        pairs = _javascript_static_object_pairs(match.group(1))
        if pairs is None:
            continue
        scope = context.scope(match.start())
        for _prop, name in pairs:
            target = state_references.get(scope, {}).get(name, "")
            if target in kinds and not context.writes(name, scope):
                aliases.setdefault(scope, {})[name] = kinds[target]

    local: dict[str, dict[str, StateBinding | None]] = {
        scope: {name: None for name in names} for scope, names in context.declarations.items()
    }
    for scope, names in local_states.items():
        for name, binding in names.items():
            if binding[0] in kinds:
                local.setdefault(scope, {})[name] = binding
    for scope, names in aliases.items():
        local.setdefault(scope, {}).update(names)

    def lookup(scope: str, name: str) -> StateBinding | None:
        for parent in context.chain(scope):
            if name in local.get(parent, {}):
                return local[parent][name]
        return None

    symbols, original_edges, analyzer = analysis
    edges: list[EdgeRecord] = []
    for edge in original_edges:
        scope = context.module if ".__vue_inline_event_" in edge.src_symbol else edge.src_symbol
        root, separator, suffix = edge.dst_symbol.partition(".")
        if edge.edge_type == "CALLS" and ":destructured-reference" in edge.provenance:
            owner = context.owner(scope, root)
            factory = (
                context.functions.get(owner, {}).get(root, "")
                if owner and context.declarations[owner].get(root) == 1
                else context.imports.get(root, "") if not owner else ""
            )
            if separator and factory:
                factory += "." + suffix
            if factory in returns:
                prefix = edge.provenance.split(":destructured-reference", 1)[0]
                edges.append(replace(
                    edge, dst_symbol=factory, provenance=prefix + ":destructured-binding:" + edge.dst_symbol,
                ))
        binding = lookup(scope, root)
        if binding and edge.edge_type in {"READS_STATE", "WRITES_STATE"}:
            # Replace parser guesses with offset-based observations below.
            # Existing template edges are already scoped and have exact lines.
            if ":template-" in edge.provenance:
                target = binding[0] + ("." + suffix if separator else "")
                edges.append(replace(edge, dst_symbol=target))
            continue
        edges.append(edge)

    # Script ref access is explicit .value; reactive access uses its property.
    # A bare object/returned reference is not a read of its displayed value.
    unsupported_parameters: set[str] = set()
    for arrow in re.finditer(rf"(?:\(([^()]*)\)|({_NAME}))\s*=>|\bfunction\s*\(([^()]*)\)", context.code):
        parameters = next((group for group in arrow.groups() if group is not None), "")
        unsupported_parameters.update(re.findall(_NAME, parameters))
    for match in re.finditer(rf"(?<![\w$.])({_NAME})((?:\s*\.\s*{_NAME})+)", context.code):
        name, raw_suffix = match.groups()
        scope = context.scope(match.start())
        binding = lookup(scope, name)
        if not binding or name in unsupported_parameters:
            continue
        suffix = re.sub(r"\s+", "", raw_suffix)
        if binding[1] in {"ref", "computed"} and not (suffix == ".value" or suffix.startswith(".value.")):
            continue
        tail = context.code[match.end():]
        if re.match(r"\s*\(", tail):
            continue
        # Anonymous parameter scopes cannot be proven by the named-function
        # fallback. Leave unsupported syntax unclaimed.
        line_start = context.code.rfind("\n", 0, match.start()) + 1
        prefix = context.code[line_start:match.start()]
        if "=>" in prefix and not re.match(r"\s*(?:export\s+)?const\s+" + _NAME + r"\s*=", prefix):
            continue
        assigned = re.match(rf"\s*({_ASSIGNMENT})", tail)
        updated = re.match(r"[^\S\r\n]*(\+\+|--)", tail)
        prefixed = re.search(r"(\+\+|--)\s*$", context.code[:match.start()])
        operation = assigned.group(1) if assigned else updated.group(1) if updated else prefixed.group(1) if prefixed else ""
        types = [] if operation == "=" else ["READS_STATE"]
        if operation and binding[1] != "computed":
            types.append("WRITES_STATE")
        for edge_type in types:
            edges.append(EdgeRecord(
                scope, binding[0] + suffix, edge_type, path,
                bisect_right(context.offsets, match.start()), file_hash, 0.84,
                analyzer + ":composable-state",
            ))

    # Preserve an initializer witness on each returned state definition.
    for match in re.finditer(rf"\bconst\s+({_NAME})\s*=", context.code):
        scope = context.scope(match.start())
        binding = local_states.get(scope, {}).get(match.group(1))
        if binding and binding[0] in kinds:
            edges.append(EdgeRecord(
                scope, binding[0] + (".value" if binding[1] in {"ref", "computed"} else ""),
                "WRITES_STATE", path, bisect_right(context.offsets, match.start()),
                file_hash, 0.84, analyzer + ":composable-state-initializer",
            ))

    if path.lower().endswith(".vue"):
        vue = vue_source(source)
        # A declaration in a normal script is not exposed by <script setup>.
        exposed: set[str] = set()
        for declaration in re.finditer(rf"\bconst\s+({_NAME}|\{{[^{{}}]*\}})", vue.setup_code):
            if context.scope(declaration.start()) != context.module or context.depth(declaration.start()) != 0:
                continue
            pattern = declaration.group(1)
            pairs = _javascript_static_object_pairs(pattern) if pattern.startswith("{") else None
            exposed.update(alias for _prop, alias in pairs or ())
            if not pattern.startswith("{"):
                exposed.add(pattern)
        template_bindings = {name: binding for name in exposed
                             if (binding := lookup(context.module, name))}
        if template_bindings:
            extra_symbols, extra_edges, resolved = _vue_template_relationships(
                vue, path, context.module, file_hash, analyzer,
                extra_state_bindings=template_bindings,
            )
            symbols = tuple(dict.fromkeys((*symbols, *extra_symbols)))
            edges = [edge for edge in edges if not (
                edge.edge_type == "UNRESOLVED_EVENT" and edge.src_symbol == context.module
                and edge.dst_symbol.rsplit(":", 1)[0] in resolved
            )]
            edges.extend(extra_edges)
    return symbols, tuple(_unique_edges(edges)), analyzer


def _normalize_unsupported_composable_state(
    path: str,
    source: str,
    analysis: tuple[tuple[SymbolRecord, ...], tuple[EdgeRecord, ...], str],
    context: _Context,
    local_states: dict[str, dict[str, StateBinding]],
) -> tuple[tuple[SymbolRecord, ...], tuple[EdgeRecord, ...], str]:
    """Expose dynamic composable returns as non-traversable state boundaries.

    A factory can create a real Vue ref while returning it conditionally,
    through a spread, or from a multi-stage helper.  The previous behavior
    left generic ``count.value`` edges in the graph, which looked like a
    verified state flow.  Preserve the source observation, but require an
    investigator to establish the returned property and its consumer before
    implementation proceeds.
    """
    symbols, original_edges, analyzer = analysis
    # Module-owned state does not need a factory return. In particular Vue
    # exposes script-setup refs through its compiler, even when an unrelated
    # function elsewhere in the SFC contains a return statement.
    local_states = {scope: names for scope, names in local_states.items()
                    if scope != context.module}
    if not local_states:
        return analysis
    retained: list[EdgeRecord] = []
    boundaries: list[EdgeRecord] = []
    for edge in original_edges:
        if edge.edge_type not in {"READS_STATE", "WRITES_STATE"}:
            retained.append(edge)
            continue
        target = str(edge.dst_symbol).strip()
        root = target.split(".", 1)[0]
        if not any(root in names and (edge.src_symbol == scope or edge.src_symbol.startswith(scope + "."))
                   for scope, names in local_states.items()):
            retained.append(edge)
            continue
        boundaries.append(replace(
            edge,
            edge_type="UNRESOLVED_STATE",
            confidence=max(0.8, float(edge.confidence)),
            provenance=edge.provenance + ":dynamic-composable-state",
        ))
    # Keep a definition witness even when the fallback parser emitted no
    # access edge for a state that is only returned through a dynamic branch.
    file_hash = next((item.file_hash for item in symbols), "")
    if not boundaries:
        for scope, names in local_states.items():
            for name, (target, _kind) in names.items():
                boundaries.append(EdgeRecord(
                    scope, target, "UNRESOLVED_STATE", path,
                    bisect_right(context.offsets, max(0, context.code.find(name))),
                    file_hash, 0.78, analyzer + ":dynamic-composable-state",
                ))
    if not boundaries:
        return analysis
    from myagent.code_index import _unique_edges
    return tuple(symbols), tuple(_unique_edges([*retained, *boundaries])), analyzer

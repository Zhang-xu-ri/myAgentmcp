"""Static Vue component event connections, scoped to component definitions.

Only statically proven component definitions, explicit SFC imports, and bounded
Options/global registrations establish these connections. They are candidate
paths between definitions, not proof of which mounted instance emitted an
event or of runtime ordering.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Callable, Collection
from dataclasses import dataclass

from myagent.index_records import EdgeRecord, SymbolRecord
from myagent.javascript_paths import resolve_javascript_path
from myagent.relationship_inference import (
    javascript_import_targets,
    javascript_module_name,
    javascript_module_target,
)
from myagent.vue_templates import (
    VueSource,
    inline_event_handler_name,
    template_event_body,
    template_event_targets,
    vue_source,
)

_NAME = r"[A-Za-z_$][\w$]*"
_WRITE = r"(?:\*\*|>>>|<<|>>|&&|\|\||\?\?|[+\-*/%&|^])=|=(?!=|>)|\+\+|--"


@dataclass(frozen=True)
class VueGlobalComponentRegistration:
    tag: str
    target: str
    line: int
    root: str
    app: str
    # For registrations discovered inside a plugin module, the witness is
    # the plugin source rather than the bootstrap file that called app.use().
    # Keeping the witness path/hash attached prevents a plugin line from being
    # paired with the bootstrap file's digest during evidence replay.
    file_path: str = ""
    file_hash: str = ""
    source_module: str = ""


def _hyphenate(name: str) -> str:
    return re.sub(r"\B([A-Z])", r"-\1", name).lower()


def _event(module: str, name: str) -> str:
    return f"vue-event:{module}:{_hyphenate(name)}"


def _template_component_bindings(tag: str) -> set[str]:
    parts = tag.split("-")
    pascal = "".join(part[:1].upper() + part[1:] for part in parts if part)
    camel = (pascal[:1].lower() + pascal[1:]) if pascal else ""
    return {item for item in (tag, pascal, camel) if item}


def _stable_imported_vue_components(
    path: str, source: str, available_vue_paths: set[str], *, script_context: bool = False,
) -> dict[str, str]:
    context = _Setup(path, source, script_context=script_context)
    script = context.source
    components: dict[str, str] = {}
    for match in re.finditer(
        rf'''\bimport\s+({_NAME})\s+from\s+(['"])([^'"\n]*\.vue)\2''', script,
    ):
        alias, _quote, relative = match.groups()
        target = resolve_javascript_path(path, relative)
        expected = javascript_module_target(path, relative) + ".default"
        if (context.code[match.start():match.start() + 6] != "import"
                or target not in available_vue_paths or context.imports.get(alias) != expected
                or context.declarations.get(context.module, {}).get(alias)
                or context.writes(alias)):
            continue
        components[alias] = target
    return components


def _resolved_source_path(
    importer: str,
    specifier: str,
    source_paths: Collection[str],
) -> str | None:
    """Resolve a local module to one of the currently snapshotted sources.

    ``resolve_javascript_path`` already applies the active tsconfig/Vite alias
    resolver.  The small extension probe is only for callers without an active
    resolver (notably a standalone plugin helper); it accepts a path only when
    exactly one source candidate exists, so it cannot turn an ambiguous import
    into a relationship.
    """
    target = resolve_javascript_path(importer, specifier)
    if target is None:
        return None
    if target in source_paths:
        return target
    candidates = [
        f"{target}{extension}"
        for extension in (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".cts")
        if f"{target}{extension}" in source_paths
    ]
    candidates.extend(
        f"{target}/index{extension}"
        for extension in (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".cts")
        if f"{target}/index{extension}" in source_paths
    )
    return candidates[0] if len(candidates) == 1 else None


def _plugin_component_registrations(
    plugin_path: str,
    plugin_source: str,
    plugin_hash: str,
    root: str,
    app: str,
    available_vue_paths: set[str],
) -> tuple[VueGlobalComponentRegistration, ...] | None:
    """Prove the component registrations made by one local Vue plugin.

    This deliberately supports one narrow, common plugin shape only::

        export default {
          install(app) {
            app.component("PaymentButton", PaymentButton)
          },
        }

    The plugin must import every registered SFC through a stable default
    binding.  Dynamic component names, spreads, reassignments, nested
    registration calls, or a non-object export return ``None`` (unknown), not
    a guessed global component.  An empty but statically proven install method
    returns an empty tuple and is safe to combine with another known plugin.
    """
    from myagent.code_index import (
        _javascript_fallback_group_ends,
        _mask_javascript_non_code,
    )

    masked = _mask_javascript_non_code(plugin_source)
    export_matches = list(re.finditer(r"\bexport\s+default\s*\{", masked))
    if len(export_matches) != 1:
        return None
    export = export_matches[0]
    object_start = export.end() - 1
    groups = _javascript_fallback_group_ends(masked)
    object_end = groups.get(object_start)
    if object_end is None or masked[object_end + 1 :].strip(" ;\t\r\n"):
        return None

    # Find an install method at the top level of the exported object.  A
    # nested object method named install is not a plugin entry point.
    install_patterns = (
        re.compile(
            rf"(?:async\s+)?install\s*\(\s*(?P<parameter>{_NAME})"
            rf"(?:\s*,\s*(?P<unused>{_NAME}))?\s*\)\s*\{{"
        ),
        re.compile(
            rf"install\s*:\s*(?:async\s*)?\(\s*(?P<parameter>{_NAME})"
            rf"(?:\s*,\s*(?P<unused>{_NAME}))?\s*\)\s*=>\s*\{{"
        ),
        re.compile(
            rf"install\s*:\s*(?:async\s+)?(?P<parameter>{_NAME})\s*=>\s*\{{"
        ),
    )
    install_matches: list[tuple[re.Match[str], str, tuple[str, ...]]] = []
    for install_pattern in install_patterns:
        for match in install_pattern.finditer(masked):
            if not object_start < match.start() < object_end:
                continue
            depth = sum(1 for char in masked[object_start + 1 : match.start()] if char == "{") - sum(
                1 for char in masked[object_start + 1 : match.start()] if char == "}"
            )
            if depth == 0:
                unused = match.groupdict().get("unused")
                install_matches.append((match, match.group("parameter"), (unused,) if unused else ()))
    if len(install_matches) != 1:
        return None
    install, parameter, unused_parameters = install_matches[0]
    body_start = install.end() - 1
    body_end = groups.get(body_start)
    if body_end is None:
        return None
    body = plugin_source[body_start + 1 : body_end]
    body_masked = masked[body_start + 1 : body_end]

    if any(re.search(rf"\b{re.escape(item)}\b", body_masked) for item in unused_parameters):
        return None

    # Only the install receiver may be used.  A second app.use, a reassignment,
    # or a dynamic property assignment makes the plugin's effects unknown.
    if re.search(rf"(?:\b(?:const|let|var)\s+{re.escape(parameter)}\b|"
                 rf"(?<![.\w$]){re.escape(parameter)}\s*=(?!=))", body_masked):
        return None
    if re.search(rf"(?<![\w$.]){re.escape(parameter)}\s*\.\s*use\s*\(", body_masked):
        return None

    # Accept only a plugin object whose complete public effect is one static
    # install method, and whose install body consists entirely of the static
    # component registrations parsed below.  This excludes hidden registrations
    # in helper functions, callbacks, loops and getters.
    object_body = list(masked[object_start + 1 : object_end])
    install_start = install.start() - (object_start + 1)
    install_end = body_end + 1 - (object_start + 1)
    object_body[install_start:install_end] = " " * max(0, install_end - install_start)
    if "".join(object_body).replace(",", " ").strip():
        return None

    components = _stable_imported_vue_components(
        plugin_path, plugin_source, available_vue_paths, script_context=True,
    )
    component_calls = list(re.finditer(
        rf"(?<![\w$.]){re.escape(parameter)}\s*\.\s*component\s*\(",
        body_masked,
    ))
    registrations: list[VueGlobalComponentRegistration] = []
    for call in component_calls:
        absolute_open = body_start + 1 + call.end() - 1
        close = groups.get(absolute_open)
        if close is None or close > body_end:
            return None
        local_open = call.end() - 1
        local_close = close - (body_start + 1)
        arguments = body[local_open : local_close + 1]
        parts = _split_static_arguments(arguments[1:-1])
        if len(parts) != 2:
            return None
        tag_match = re.fullmatch(r"\s*(['\"])([A-Za-z_$][\w:$-]*)\1\s*", parts[0])
        alias_match = re.fullmatch(rf"\s*({_NAME})\s*", parts[1])
        if tag_match is None or alias_match is None:
            return None
        tag, alias = tag_match.group(2), alias_match.group(1)
        target = components.get(alias)
        if not target:
            return None
        relative_offset = body_start + 1 + call.start()
        registrations.append(VueGlobalComponentRegistration(
            tag=tag,
            target=target,
            line=plugin_source.count("\n", 0, relative_offset) + 1,
            root=root,
            app=app,
            file_path=plugin_path,
            file_hash=plugin_hash,
            source_module=javascript_module_name(plugin_path),
        ))

    # No control-flow or helper statements are admitted.  After erasing the
    # exact component calls, only separators and whitespace may remain.
    residual = list(body_masked)
    for call in component_calls:
        absolute_open = body_start + 1 + call.end() - 1
        close = groups.get(absolute_open)
        if close is None or close > body_end:
            return None
        start = call.start()
        end = close + 1 - (body_start + 1)
        residual[start:end] = " " * max(0, end - start)
    if "".join(residual).replace(";", " ").replace(",", " ").strip():
        return None
    return tuple(registrations)


def _split_static_arguments(value: str) -> list[str]:
    """Split a short call argument list without interpreting expressions."""
    from myagent.code_index import _mask_javascript_non_code

    masked = _mask_javascript_non_code(value)
    parts: list[str] = []
    start = 0
    stack: list[str] = []
    matching = {"(": ")", "[": "]", "{": "}"}
    for index, character in enumerate(masked):
        if character in matching:
            stack.append(matching[character])
        elif character in ")]}":
            if not stack or stack.pop() != character:
                return []
        elif character == "," and not stack:
            parts.append(value[start:index])
            start = index + 1
    if stack:
        return []
    parts.append(value[start:])
    return parts


def explicit_global_component_registrations(
    path: str, source: str, available_vue_paths: set[str],
    *, available_module_paths: Collection[str] = (),
    load_module: Callable[[str], tuple[str, str] | None] | None = None,
) -> tuple[VueGlobalComponentRegistration, ...]:
    """Find app-scoped static ``createApp(Root)`` registrations.

    A registration is useful for a component event only when the app root is a
    statically imported SFC and the same app has a static ``mount`` call.  A
    bare ``createApp({})`` (or a root expression that cannot be resolved to an
    indexed SFC) deliberately produces no global witness: repository-wide tag
    uniqueness is not enough to prove that a page belongs to that app.  Local
    plugins are accepted only when their complete static `install` body proves
    every registered component and the source snapshot is still current.
    """
    if (path.lower().endswith(".vue") or ".vue" not in source
            or "createApp" not in source
            or not re.search(r"\bapp\s*\.\s*(?:component|use)\s*\(", source)):
        return ()
    context = _Setup(path, source, script_context=True)
    script = context.source
    if not script.strip():
        return ()
    imported_components = _stable_imported_vue_components(
        path, script, available_vue_paths, script_context=True,
    )
    create_app_names = {
        local for local, target in context.imports.items() if target == "vue.createApp"
    }
    namespaces = {local for local, target in context.imports.items() if target == "vue"}
    declaration: tuple[re.Match[str], str] | None = None
    for match in re.finditer(
        rf"\bconst\s+app(?:\s*:\s*[^=;\n]+)?\s*=\s*"
        rf"(({_NAME})(?:\s*\.\s*{_NAME})?)\s*\(\s*({_NAME})\s*\)", context.code,
    ):
        callee = re.sub(r"\s+", "", match.group(1))
        root_alias = match.group(3)
        root, separator, suffix = callee.partition(".")
        valid = (not separator and root in create_app_names) or (
            separator and root in namespaces and suffix == "createApp"
        )
        root_target = imported_components.get(root_alias, "")
        if (valid and context.scope(match.start()) == context.module
                and context.depth(match.start()) == 0
                and context.declarations.get(context.module, {}).get("app") == 1
                and len(context.writes("app")) == 1
                and not context.declarations.get(context.module, {}).get(root)
                and not context.writes(root)
                and root_target):
            if declaration is not None:
                return ()
            declaration = (match, root_target)
    if declaration is None:
        return ()
    if re.search(rf"(?<![\w$.])app\s*\.\s*component\s*(?:{_WRITE})", context.code):
        return ()
    if re.search(r"\bapp\s*\[", context.code):
        return ()
    mount_calls = list(re.finditer(r"\bapp\s*\.\s*mount\s*\(", context.code))
    if len(mount_calls) != 1:
        return ()
    mount = mount_calls[0]
    if (context.scope(mount.start()) != context.module
            or context.depth(mount.start()) != 0
            or mount.start() < declaration[0].end()):
        return ()
    root_target = declaration[1]
    registrations: list[VueGlobalComponentRegistration] = []
    call_pattern = re.compile(
        rf"\bapp\s*\.\s*component\s*\(\s*(['\"])([A-Za-z_$][\w:$-]*)\1"
        rf"\s*,\s*({_NAME})\s*\)",
    )
    candidates = list(re.finditer(r"\bapp\s*\.\s*component\s*\(", context.code))
    for candidate in candidates:
        if (context.scope(candidate.start()) != context.module
                or context.depth(candidate.start()) != 0
                or candidate.start() < declaration[0].end()
                or candidate.start() > mount.start()):
            return ()
        match = call_pattern.match(script, candidate.start())
        if match is None:
            return ()
        tag, alias = match.group(2), match.group(3)
        target = imported_components.get(alias)
        if not target:
            return ()
        registrations.append(VueGlobalComponentRegistration(
            tag=tag,
            target=target,
            line=script.count("\n", 0, candidate.start()) + 1,
            root=root_target,
            app=path,
            file_path=path,
            file_hash="",
            source_module=javascript_module_name(path),
        ))

    # Resolve only stable local default-plugin imports. Unknown/external plugin
    # effects remain a hard boundary because they may register the same tag.
    stable_plugins: dict[str, str] = {}
    module_paths = set(available_module_paths)
    for imported in re.finditer(
        rf'''\bimport\s+({_NAME})\s+from\s+(['"])([^'"\n]+)\2''', script,
    ):
        alias, _quote, specifier = imported.groups()
        module_path = _resolved_source_path(path, specifier, module_paths)
        expected = javascript_module_target(path, specifier) + ".default"
        if (module_path and context.code[imported.start():imported.start() + 6] == "import"
                and context.imports.get(alias) == expected
                and not context.declarations.get(context.module, {}).get(alias)
                and not context.writes(alias)):
            stable_plugins[alias] = module_path

    from myagent.code_index import _javascript_fallback_group_ends
    group_ends = _javascript_fallback_group_ends(context.code)
    plugin_calls = list(re.finditer(r"\bapp\s*\.\s*use\s*\(", context.code))
    for call in plugin_calls:
        opening = call.end() - 1
        closing = group_ends.get(opening)
        if (closing is None or context.scope(call.start()) != context.module
                or context.depth(call.start()) != 0
                or call.start() < declaration[0].end()
                or call.start() > mount.start()):
            return ()
        argument = script[opening + 1:closing]
        arguments = _split_static_arguments(argument)
        if len(arguments) != 1:
            return ()
        plugin_alias = re.fullmatch(rf"\s*({_NAME})\s*", arguments[0])
        if plugin_alias is None:
            return ()
        plugin_path = stable_plugins.get(plugin_alias.group(1))
        if plugin_path is None or load_module is None:
            return ()
        loaded = load_module(plugin_path)
        if loaded is None:
            return ()
        plugin_source, plugin_hash = loaded
        discovered = _plugin_component_registrations(
            plugin_path, plugin_source, plugin_hash, root_target, path,
            available_vue_paths,
        )
        if discovered is None:
            return ()
        registrations.extend(discovered)

    # Every app-level call that can mutate the registration lifecycle must be
    # one of the statically checked component/use/mount calls. This prevents a
    # chained or aliased dynamic operation from bypassing the static pass.
    allowed_calls = {"component", "use", "mount"}
    for method in re.finditer(r"\bapp\s*\.\s*([A-Za-z_$][\w$]*)\s*\(", context.code):
        if method.group(1) not in allowed_calls:
            return ()
    return tuple(registrations)


def static_vue_child_paths(
    path: str, source: str, available_vue_paths: set[str],
) -> set[str]:
    """Return SFC children proven by a component's static template registry."""
    context = _Setup(path, source)
    setup_imports = _stable_imported_vue_components(
        path, source, available_vue_paths,
    )
    script_imports = _stable_imported_vue_components(
        path, source, available_vue_paths, script_context=True,
    )
    setup_mode = bool(context.vue.setup_code.strip())
    registered_imports = setup_imports if setup_mode else {}
    if not setup_mode and re.search(r"\bexport\s+default\b", context.vue.script_code):
        from myagent.vue_options_api import collect_options_api_components
        registrations = collect_options_api_components(context.vue.script_code, context.module)
        if registrations:
            registered_imports = {
                component_name: script_imports[binding]
                for component_name, binding in registrations
                if binding in script_imports
            }
    tags = context.vue.component_tags
    children: set[str] = set()
    for alias, target in registered_imports.items():
        if any(
            _template_component_bindings(tag).intersection({alias, _hyphenate(alias)})
            for tag in tags
        ):
            children.add(target)
    return children


def static_vue_component_scope(
    apps: dict[str, str], sources: dict[str, tuple[str, str]], available_vue_paths: set[str],
) -> dict[str, set[str]]:
    """Map each statically reachable SFC to the app entry modules that contain it."""
    scopes: dict[str, set[str]] = {}
    child_cache: dict[str, set[str]] = {}
    for app, root in sorted(apps.items()):
        if root not in sources:
            continue
        queue = deque([root])
        seen: set[str] = set()
        while queue:
            current = queue.popleft()
            if current in seen or current not in sources:
                continue
            seen.add(current)
            scopes.setdefault(current, set()).add(app)
            if current not in child_cache:
                child_cache[current] = static_vue_child_paths(
                    current, sources[current][0], available_vue_paths,
                )
            for child in child_cache[current]:
                if child not in seen:
                    queue.append(child)
    return scopes


class _Setup:
    def __init__(self, path: str, source: str, *, script_context: bool = False):
        from myagent.code_index import (
            _heuristic_line_scopes,
            _javascript_binding_context,
            _javascript_binding_declarations,
        )

        self.module = javascript_module_name(path)
        normalized = source.replace("\r\n", "\n").replace("\r", "\n")
        self.vue = (
            vue_source(normalized)
            if path.lower().endswith(".vue")
            else VueSource(normalized, normalized, ())
        )
        self.source = self.vue.script_code if script_context else self.vue.setup_code
        lines = self.source.splitlines()
        scopes = _heuristic_line_scopes(lines, self.module)
        (self.code, self.visible, _offsets, self.records,
         self.depth) = _javascript_binding_context(lines, scopes, self.module)
        self.declarations, self.functions = _javascript_binding_declarations(
            self.code, self.visible, self.records, self.module,
        )
        self.imports = javascript_import_targets(path, self.source)

    def scope(self, offset: int) -> str:
        from myagent.code_index import _javascript_binding_scope
        return _javascript_binding_scope(offset, self.records, self.module)

    def owner(self, offset: int, name: str) -> str:
        scope = self.scope(offset)
        while scope:
            if name in self.declarations.get(scope, {}):
                return scope
            if scope == self.module:
                break
            scope = scope.rsplit(".", 1)[0]
        return ""

    def writes(self, name: str) -> list[int]:
        return [match.start() for match in re.finditer(
            rf"(?<![\w$.]){re.escape(name)}\s*(?:{_WRITE})|"
            rf"(?:\+\+|--)\s*{re.escape(name)}(?![\w$.])", self.code,
        ) if self.owner(match.start(), name) in {"", self.module}]

    def emitters(self) -> set[str]:
        if (self.imports.get("defineEmits", "") not in {"", "vue.defineEmits"}
                or self.declarations.get(self.module, {}).get("defineEmits")
                or self.writes("defineEmits")):
            return set()
        return {match.group(1) for match in re.finditer(
            rf"\bconst\s+({_NAME})\s*=\s*defineEmits\s*(?:<[^<>]*>\s*)?\(", self.code,
        ) if self.scope(match.start()) == self.module and self.depth(match.start()) == 0
                and self.declarations.get(self.module, {}).get(match.group(1)) == 1
                and match.group(1) not in self.imports
                and len(self.writes(match.group(1))) == 1}

    def local_handler(self, name: str) -> str:
        target = self.functions.get(self.module, {}).get(name, "")
        if not target or self.declarations.get(self.module, {}).get(name) != 1:
            return ""
        declaration = self.records[target][4]
        expected_writes = int(bool(re.search(rf"\b(?:const|let|var)\s+{re.escape(name)}\s*=", declaration)))
        return target if len(self.writes(name)) == expected_writes else ""


def _emissions(code: str, visible: str, emitters: set[str]):
    from myagent.code_index import _javascript_fallback_group_ends

    ends = _javascript_fallback_group_ends(code)
    for match in re.finditer(rf"(?<![\w$.])({_NAME})\s*\(", code):
        if match.group(1) not in emitters or match.end() - 1 not in ends:
            continue
        literal = re.match(r'''\s*(['"])([A-Za-z_$][\w:$-]*)\1\s*(?=[,)])''', visible[match.end():])
        if literal:
            yield match.start(), match.group(1), literal.group(2)


def normalize_component_emitters(
    path: str, source: str, file_hash: str,
    analysis: tuple[tuple[SymbolRecord, ...], tuple[EdgeRecord, ...], str],
) -> tuple[tuple[SymbolRecord, ...], tuple[EdgeRecord, ...], str]:
    if not path.lower().endswith(".vue") or "defineEmits" not in source:
        return analysis
    from myagent.code_index import _unique_edges

    context = _Setup(path, source)
    emitters = context.emitters()
    if not emitters:
        return analysis
    symbols, original_edges, analyzer = analysis
    edges = list(original_edges)
    added_symbols: list[SymbolRecord] = []
    replacements: set[tuple[str, str, int]] = set()
    provenance = analyzer + ":vue-component-event"

    def publish(owner: str, event: str, line: int):
        target = _event(context.module, event)
        replacements.add((owner, event, line))
        edges.append(EdgeRecord(owner, target, "PUBLISHES", path, line, file_hash, 0.9, provenance))
        added_symbols.append(SymbolRecord(
            event, target, "event", path, line, line, file_hash, 0.9, provenance,
        ))

    for offset, alias, event in _emissions(context.code, context.visible, emitters):
        scope = context.scope(offset)
        if context.owner(offset, alias) == context.module and (
            scope != context.module or context.depth(offset) == 0
        ):
            publish(scope, event, context.source.count("\n", 0, offset) + 1)

    for observation in context.vue.expressions:
        if not observation.event_attribute or "*" in observation.shadowed:
            continue
        body = template_event_body(observation.expression, observation.shadowed)
        if body is None:
            continue
        aliases = emitters - body.shadowed - body.mutated
        emissions = list(_emissions(body.code, observation.expression, aliases))
        if not emissions:
            continue
        name = inline_event_handler_name(observation)
        handler = f"{context.module}.{name}"
        added_symbols.append(SymbolRecord(
            name, handler, "function", path, observation.attribute_line,
            observation.line + len(observation.source_line_starts), file_hash, 0.9, provenance,
        ))
        edges.append(EdgeRecord(context.module, handler, "BINDS_EVENT", path,
                                observation.attribute_line, file_hash, 0.9, provenance))
        for offset, _alias, event in emissions:
            publish(handler, event, observation.line_at(offset))

    edges = [edge for edge in edges if edge.edge_type != "PUBLISHES"
             or (edge.src_symbol, edge.dst_symbol, edge.line) not in replacements]
    # A macro event must not also remain a global event-bus channel. Preserve
    # the old semantic node only if another relationship still uses it.
    referenced = {edge.dst_symbol for edge in edges}
    symbols = tuple(symbol for symbol in symbols
                    if symbol.kind != "event" or symbol.qualified_name in referenced)
    known = {(symbol.qualified_name, symbol.kind, symbol.start_line) for symbol in symbols}
    for symbol in added_symbols:
        key = (symbol.qualified_name, symbol.kind, symbol.start_line)
        if key not in known:
            known.add(key)
            symbols += (symbol,)
    return symbols, tuple(_unique_edges(edges)), analyzer


def component_event_listeners(
    path: str, source: str, file_hash: str, available_vue_paths: set[str],
    handler_bindings: dict[tuple[int, str], str] | None = None,
    inline_handlers: set[tuple[int, str]] | None = None,
    options_handlers: dict[str, str] | None = None,
    global_components: dict[str, str] | None = None,
) -> tuple[EdgeRecord, ...]:
    context = _Setup(path, source)
    setup_mode = bool(context.vue.setup_code.strip())
    if not setup_mode:
        context = _Setup(path, source, script_context=True)
    imported_components: dict[str, str] = {}
    for match in re.finditer(
        rf'''\bimport\s+({_NAME})\s+from\s+(['"])([^'"\n]*\.vue)\2''', context.source,
    ):
        alias, _quote, relative = match.groups()
        target = resolve_javascript_path(path, relative)
        expected = javascript_module_target(path, relative) + ".default"
        if (context.code[match.start():match.start() + 6] != "import"
                or target not in available_vue_paths or context.imports.get(alias) != expected
                or context.declarations.get(context.module, {}).get(alias) or context.writes(alias)):
            continue
        imported_components[alias] = target

    components = dict(imported_components) if setup_mode else {}
    local_component_names = set(components)
    options_registry_unknown = False
    options_script = context.vue.script_code
    if re.search(r"\bexport\s+default\b", options_script):
        from myagent.vue_options_api import collect_options_api_components
        registrations = collect_options_api_components(options_script, context.module)
        if registrations is None:
            options_registry_unknown = True
        else:
            option_imports = _stable_imported_vue_components(
                path, source, available_vue_paths, script_context=True,
            )
            for component_name, binding in registrations:
                local_component_names.add(component_name)
                target = option_imports.get(binding)
                if target:
                    components[component_name] = target

    edges: list[EdgeRecord] = []
    for observation in context.vue.expressions:
        event = re.fullmatch(r"(?:@|v-on:)([A-Za-z_$][\w:$-]*)(?:\.[\w-]+)*", observation.event_attribute)
        if not event or "native" in observation.event_attribute.split(".")[1:]:
            continue
        if "*" in observation.shadowed:
            continue
        tag = observation.component_tag
        if tag.casefold() == "component":
            continue
        tag_names = _template_component_bindings(tag)
        local_candidates = [(alias, target) for alias, target in components.items()
                            if tag_names.intersection({alias, _hyphenate(alias)})]
        if len(local_candidates) > 1:
            continue
        if local_candidates:
            alias, target = local_candidates[0]
            if alias in observation.shadowed:
                continue
        else:
            local_names = local_component_names | set(context.imports) | set(
                context.declarations.get(context.module, {}) if setup_mode else ()
            )
            if (options_registry_unknown
                    or any(name in local_names for name in tag_names)):
                continue
            global_candidates = [(name, target) for name, target in (global_components or {}).items()
                                 if tag_names.intersection({name, _hyphenate(name)})]
            if len(global_candidates) != 1:
                continue
            alias, target = global_candidates[0]
        body = template_event_body(observation.expression, observation.shadowed)
        if body is None:
            continue
        target_event = _event(javascript_module_name(target), event.group(1))
        inline = f"{context.module}.{inline_event_handler_name(observation)}"
        if (observation.attribute_line, inline) in (inline_handlers or set()):
            edges.append(EdgeRecord(
                inline, target_event, "CONSUMES", path, observation.attribute_line,
                file_hash, 0.88, "index-derived:vue-component-event",
            ))
        for handler in template_event_targets(observation.expression, observation.shadowed):
            root, separator, _suffix = handler.partition(".")
            if not re.fullmatch(rf"{_NAME}(?:\.{_NAME})*", handler) or root in body.shadowed:
                continue
            owner = context.local_handler(handler) if setup_mode and not separator else ""
            if not owner and not separator:
                owner = (options_handlers or {}).get(handler, "")
            if not owner:
                owner = (handler_bindings or {}).get((observation.attribute_line, handler), "")
            if (not owner and not separator and handler in context.imports
                    and not context.declarations.get(context.module, {}).get(handler)
                    and not context.writes(handler)):
                owner = context.imports[handler]
            if owner:
                edges.append(EdgeRecord(
                    owner, target_event, "CONSUMES",
                    path, observation.attribute_line, file_hash, 0.88,
                    "index-derived:vue-component-event",
                ))
    return tuple(edges)

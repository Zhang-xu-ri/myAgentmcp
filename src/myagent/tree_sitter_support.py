from __future__ import annotations

import errno
import hashlib
import html
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Iterable

from myagent.errors import ConfigError
from myagent.index_records import EdgeRecord, SymbolRecord
from myagent.javascript_aliases import (
    bound_reference_edges,
    vue_options_api_method_bindings,
)
from myagent.relationship_inference import (
    canonical_api_route,
    infer_access_relationship,
    infer_call_relationships,
    javascript_http_client_aliases,
    javascript_http_method_aliases,
    javascript_http_client_prefixes,
    javascript_import_targets,
    javascript_module_name,
    javascript_module_target,
    join_api_paths,
    route_from_call,
)
from myagent.user_config import user_config_directory
from myagent.vue_templates import template_event_targets, vue_source
from myagent.vue_options_api import normalize_options_api_edges
from myagent.path_classification import is_test_path


SUPPORTED_LANGUAGES = ("javascript", "typescript", "vue")
_BUNDLED_CACHE_ENV = "MYAGENT_BUNDLED_TREE_SITTER"
_BUNDLED_MANIFEST = "myagent-tree-sitter-manifest.json"
_INSTALL_EXPANSIONS = {
    "javascript": ("javascript",),
    # .tsx is presented as TypeScript by the index, but the native package
    # extracts a separate grammar. Materialize it before signing the cache.
    "typescript": ("typescript", "tsx"),
    "vue": ("vue", "javascript", "typescript", "tsx"),
}
_PUBLISH_METHODS = {
    "dispatch",
    "dispatchEvent",
    "emit",
    "enqueue",
    "produce",
    "publish",
}
_DOM_EVENT_CONSTRUCTORS = frozenset({
    "CustomEvent", "Event", "MessageEvent", "ProgressEvent", "CloseEvent",
    "ErrorEvent", "HashChangeEvent", "PopStateEvent", "StorageEvent",
    "SubmitEvent", "BeforeUnloadEvent", "PageTransitionEvent", "WheelEvent",
    "MouseEvent", "KeyboardEvent", "PointerEvent", "FocusEvent", "InputEvent",
    "DragEvent", "ClipboardEvent", "TouchEvent",
})
_CONSUME_METHODS = {
    "addEventListener",
    "addListener",
    "consume",
    "listen",
    "on",
    "registerHandler",
    "subscribe",
}
_JAVASCRIPT_ASYNC_CALLBACK_ARGUMENTS = {
    "settimeout": (0,),
    "setinterval": (0,),
    "queuemicrotask": (0,),
    "requestanimationframe": (0,),
    "requestidlecallback": (0,),
    "nexttick": (0,),
    "posttask": (0,),
}
_JAVASCRIPT_SCHEDULER_RECEIVER_NAMES = frozenset(
    {"globalthis", "process", "queue", "scheduler", "window"}
)
_JAVASCRIPT_EVENT_HANDLER_ARGUMENTS = {
    "addeventlistener": (1,),
    "addlistener": (1,),
    "listen": (1,),
    "on": (1,),
    "registerhandler": (1,),
    "subscribe": (1,),
}
_STATE_NAMES = {
    "active",
    "balance",
    "checked",
    "count",
    "current",
    "disabled",
    "enabled",
    "loading",
    "paid",
    "phase",
    "selected",
    "state",
    "status",
    "value",
}


def install_languages(cache_root: str | Path, languages: Iterable[str]) -> dict[str, object]:
    requested = tuple(dict.fromkeys(str(item).lower() for item in languages))
    invalid = sorted(set(requested) - set(SUPPORTED_LANGUAGES))
    if invalid:
        raise ConfigError(f"Unsupported Tree-sitter language: {', '.join(invalid)}")
    if not requested:
        raise ConfigError("At least one Tree-sitter language must be selected")
    package = _load_language_pack(required=True)
    cache = Path(cache_root).resolve()
    expanded = tuple(
        dict.fromkeys(
            dependency
            for language in requested
            for dependency in _INSTALL_EXPANSIONS[language]
        )
    )
    try:
        cache.mkdir(parents=True, exist_ok=True)
        package.configure(package.PackConfig(cache_dir=str(cache)))
        # tree-sitter-language-pack 1.19 exposes both ``download`` and
        # ``prefetch``.  ``download`` reports a count but only stages the
        # remote bundle; ``prefetch`` extracts and loads the native libraries
        # into the configured cache.  Older/fake packages used by downstream
        # integrations may only expose ``download``, so retain that fallback.
        prefetch = getattr(package, "prefetch", None)
        if callable(prefetch):
            result = prefetch(list(expanded))
            installed_count = (
                int(result) if isinstance(result, int) else len(expanded)
            )
        else:
            installed_count = int(package.download(list(expanded)))
        libraries = _native_library_hashes(cache)
        if not libraries:
            raise ConfigError("The language package did not create any native parser libraries")
        receipt = _write_cache_receipt(cache, libraries)
    except Exception as exc:
        raise ConfigError(
            f"Tree-sitter language installation failed for {', '.join(expanded)}: {exc}"
        ) from exc
    return {
        "requested": list(requested),
        "installed": list(expanded),
        "installed_count": installed_count,
        "cache": str(cache),
        "trust_receipt": str(receipt),
    }


def language_status(cache_root: str | Path) -> dict[str, object]:
    cache = Path(cache_root).resolve()
    package = _load_language_pack(required=False)
    bundled = _bundled_cache_root()
    bundled_languages = _bundled_cached_languages(bundled)
    if package is None:
        return {
            "dependency_installed": False,
            "dependency_error": _tree_sitter_binding_issue(),
            "cache": str(cache),
            "cache_trusted": False,
            "bundled_cache": str(bundled) if bundled else None,
            "bundled_cache_trusted": bool(bundled_languages),
            "languages": {language: False for language in SUPPORTED_LANGUAGES},
        }
    trusted = _trusted_cached_languages(cache)
    try:
        package.configure(package.PackConfig(cache_dir=str(cache)))
    except Exception:
        trusted = set()
    languages = {
        language: language in trusted or language in bundled_languages
        for language in SUPPORTED_LANGUAGES
    }
    return {
        "dependency_installed": True,
        "cache": str(cache),
        "cache_trusted": bool(trusted),
        "bundled_cache": str(bundled) if bundled else None,
        "bundled_cache_trusted": bool(bundled_languages),
        "languages": languages,
    }


class TreeSitterRuntime:
    def __init__(self, cache_root: str | Path, *, verify_cache: bool = True) -> None:
        self.cache_root = Path(cache_root).resolve()
        self._package = _load_language_pack(required=False)
        self._downloaded: set[str] = set()
        self._active_cache = self.cache_root
        if self._package is not None:
            try:
                self._package.configure(
                    self._package.PackConfig(cache_dir=str(self.cache_root))
                )
                self._downloaded = (
                    _trusted_cached_languages(self.cache_root)
                    if verify_cache
                    else set(self._package.downloaded_languages())
                )
                if verify_cache and not self._downloaded:
                    bundled = _bundled_cache_root()
                    bundled_languages = _bundled_cached_languages(bundled)
                    if bundled and bundled_languages:
                        self._package.configure(
                            self._package.PackConfig(cache_dir=str(bundled))
                        )
                        self._active_cache = bundled
                        self._downloaded = bundled_languages
            except Exception:
                self._package = None

    def can_parse(self, language: str) -> bool:
        if self._package is None:
            return False
        if language == "vue":
            return {"vue", "javascript", "typescript"} <= self._downloaded
        return language in self._downloaded

    def preferred_analyzer(self, language: str) -> str:
        if language == 'go':
            return 'go-regex+tree-sitter-calls'
        if self.can_parse(language):
            return f"{language}-tree-sitter"
        if language in {"assembly", "html", "css"}:
            return f"{language}-resource-only"
        return f"{language}-regex"

    def analyze(
        self,
        path: str,
        source: str,
        file_hash: str,
        language: str,
        *,
        external_http_client_prefixes: dict[str, str] | None = None,
        external_return_bindings: dict[str, dict[str, str]] | None = None,
        declarations_only: bool = False,
    ) -> tuple[tuple[SymbolRecord, ...], tuple[EdgeRecord, ...], str] | None:
        # Transient declaration queries skip relationship inference. Normal
        # index output stays unchanged; Vue retains its full component pass.
        if declarations_only and language not in {'javascript', 'typescript'}:
            return None
        if not self.can_parse(language) or self._package is None:
            return None
        try:
            if language == "vue":
                return self._analyze_vue(
                    path,
                    source,
                    file_hash,
                    external_http_client_prefixes=external_http_client_prefixes,
                    external_return_bindings=external_return_bindings,
                )
            parser_name = _parser_name(path, language)
            parser = self._package.get_parser(parser_name)
            analyzer = JavaScriptAnalyzer(
                path,
                source,
                file_hash,
                parser,
                provenance=f"{language}-tree-sitter",
                external_http_client_prefixes=external_http_client_prefixes,
                external_return_bindings=external_return_bindings,
                declarations_only=declarations_only,
            )
            return analyzer.analyze()
        except Exception:
            return None

    def _analyze_vue(
        self,
        path: str,
        source: str,
        file_hash: str,
        *,
        external_http_client_prefixes: dict[str, str] | None = None,
        external_return_bindings: dict[str, dict[str, str]] | None = None,
    ) -> tuple[tuple[SymbolRecord, ...], tuple[EdgeRecord, ...], str] | None:
        assert self._package is not None
        parser = self._package.get_parser("vue")
        source_bytes = source.encode("utf-8")
        tree = parser.parse(source_bytes)
        if tree.root_node.has_error:
            return None

        module = _module_name(path)
        line_count = max(1, len(source.splitlines()))
        symbols: list[SymbolRecord] = [
            SymbolRecord(
                Path(path).stem,
                module,
                "module",
                path,
                1,
                line_count,
                file_hash,
                0.98,
                "vue-tree-sitter",
            )
        ]
        edges: list[EdgeRecord] = []
        template_bindings: dict[str, str] = {}
        template_reference_targets: dict[str, str] = {}
        vue = vue_source(source)
        source_lines = source.split("\n")
        event_locals = {(item.attribute_line, len(source_lines[item.attribute_line - 1][:item.attribute_column].encode("utf-8"))): item.shadowed
                        for item in vue.expressions if item.event_attribute}
        for node in _walk(tree.root_node):
            if node.type == "script_element":
                raw = next(
                    (child for child in node.named_children if child.type == "raw_text"),
                    None,
                )
                if raw is None:
                    continue
                script_language = _vue_script_language(node, source_bytes)
                if script_language not in self._downloaded:
                    continue
                script_parser = self._package.get_parser(script_language)
                script_source = _text(raw, source_bytes)
                script_analyzer = JavaScriptAnalyzer(
                    path,
                    script_source,
                    file_hash,
                    script_parser,
                    provenance=f"vue-tree-sitter:{script_language}",
                    module=module,
                    line_offset=int(raw.start_point.row),
                    include_module=False,
                    external_http_client_prefixes=external_http_client_prefixes,
                    external_return_bindings=external_return_bindings,
                )
                script_result = script_analyzer.analyze()
                symbols.extend(script_result[0])
                edges.extend(script_result[1])
                for name, target in script_analyzer.local_reference_bindings.get(module, {}).items():
                    # Multiple declarations cannot establish a unique template
                    # binding, including declarations in separate scripts.
                    template_bindings[name] = "" if name in template_bindings else target
                for name, target in script_analyzer.reference_targets.items():
                    if name in template_reference_targets and template_reference_targets[name] != target:
                        template_reference_targets[name] = ""
                    elif name not in template_reference_targets:
                        template_reference_targets[name] = target
            elif node.type == "directive_attribute":
                attribute = _text(node, source_bytes).split("=", 1)[0].strip()
                if not (attribute.startswith("@") or attribute.startswith("v-on:")):
                    continue
                events = _vue_event_targets(
                    node, source_bytes, self._package.get_parser("javascript"),
                    event_locals.get((int(node.start_point.row) + 1, int(node.start_point.column)), frozenset({"*"})),
                )
                for event in events:
                    edges.append(
                        EdgeRecord(
                            module,
                            event,
                            "BINDS_EVENT",
                            path,
                            int(node.start_point.row) + 1,
                            file_hash,
                            0.9,
                            "vue-tree-sitter",
                        )
                    )
                if not events:
                    edges.append(
                        EdgeRecord(
                            module,
                            _unresolved_event_symbol(
                                path, int(node.start_point.row) + 1, attribute
                            ),
                            "UNRESOLVED_EVENT",
                            path,
                            int(node.start_point.row) + 1,
                            file_hash,
                            0.95,
                            "vue-tree-sitter:dynamic-event",
                        )
                    )
        bound_edges = [
            bound
            for edge in edges
            for bound in (
                bound_reference_edges(edge, template_bindings)
                if edge.edge_type == "BINDS_EVENT" and edge.src_symbol == module
                else (edge,)
            )
        ]
        options_bindings = vue_options_api_method_bindings(
            source, tuple(symbols), module, template_reference_targets
        )
        if options_bindings:
            rebound: list[EdgeRecord] = []
            for edge in bound_edges:
                if edge.edge_type != "BINDS_EVENT" or edge.src_symbol != module:
                    rebound.append(edge)
                    continue
                target = options_bindings.get(edge.dst_symbol.strip())
                if target is None:
                    rebound.append(edge)
                    continue
                rebound.extend(bound_reference_edges(edge, {edge.dst_symbol.strip(): target}))
            bound_edges = rebound
        from myagent.code_index import _vue_template_relationships
        template_symbols, template_edges, resolved_events = _vue_template_relationships(
            vue, path, module, file_hash, "vue-tree-sitter",
        )
        symbols.extend(template_symbols)
        bound_edges = [
            edge for edge in bound_edges if not (
                edge.edge_type == "UNRESOLVED_EVENT" and edge.src_symbol == module
                and edge.dst_symbol.rsplit(":", 1)[0] in resolved_events
            )
        ]
        bound_edges.extend(template_edges)
        return normalize_options_api_edges(
            path, source,
            (tuple(symbols), tuple(_unique_edges(bound_edges)), "vue-tree-sitter"),
        )


class JavaScriptAnalyzer:
    _CLASS_TYPES = {"class_declaration", "class"}
    _INTERFACE_TYPES = {"interface_declaration"}
    _FUNCTION_TYPES = {"function_declaration", "generator_function_declaration"}
    _METHOD_TYPES = {"method_definition", "method_signature", "abstract_method_signature"}

    def __init__(
        self,
        path: str,
        source: str,
        file_hash: str,
        parser: Any,
        *,
        provenance: str,
        module: str | None = None,
        line_offset: int = 0,
        include_module: bool = True,
        external_http_client_prefixes: dict[str, str] | None = None,
        external_return_bindings: dict[str, dict[str, str]] | None = None,
        declarations_only: bool = False,
    ) -> None:
        self.path = path
        self.source = source
        self.source_bytes = source.encode("utf-8")
        self.file_hash = file_hash
        self.parser = parser
        self.provenance = provenance
        self.module = module or _module_name(path)
        self.line_offset = line_offset
        self.include_module = include_module
        self.declarations_only = declarations_only
        self.symbols: list[SymbolRecord] = []
        self.edges: list[EdgeRecord] = []
        self.controller_prefixes: dict[str, str] = {}
        self.reference_names: set[str] = set()
        self.reference_targets: dict[str, str] = {}
        # Scope-local aliases created by object destructuring of a statically
        # resolved composable call, e.g. ``{ submit: confirm }``.
        self.local_reference_bindings: dict[str, dict[str, str]] = {}
        self.external_return_bindings = external_return_bindings or {}
        self.http_client_prefixes: dict[str, str] = {}
        # Framework state bindings are scoped to the lexical function/class
        # path.  React's useReducer returns a state value and a dispatcher;
        # keeping that pair explicit lets us connect ``dispatch(action)`` to
        # the state resource without treating every function named
        # ``dispatch`` as a state write.
        self.framework_state_bindings: dict[tuple[str, ...], set[str]] = {}
        # All lexical names are collected before relationship traversal.  A
        # nested function can close over a framework state binding, but a
        # parameter or local declaration with the same spelling shadows that
        # binding.  Keeping this separate from framework bindings lets the
        # resolver distinguish a real closure from a same-named local.
        self.lexical_bindings: dict[tuple[str, ...], set[str]] = {}
        # Parameters denote runtime values, even when an imported/global
        # declaration happens to have the same spelling.
        self.parameter_bindings: dict[tuple[str, ...], set[str]] = {}
        # React's useState updater is not required to follow the conventional
        # ``set<Name>`` spelling. Keep an exact updater -> state map per
        # lexical scope so Tree-sitter and the regex fallback agree on custom
        # names such as ``applyPhase``.
        self.state_updaters: dict[tuple[str, ...], dict[str, str]] = {}
        self.reducer_dispatches: dict[tuple[str, ...], dict[str, str]] = {}
        self.external_http_client_prefixes = dict(
            external_http_client_prefixes or {}
        )

    @staticmethod
    def _block_scope(scope: tuple[str, ...], node: Any) -> tuple[str, ...]:
        """Return a stable lexical child scope for a non-function block.

        Symbol paths intentionally remain function based.  The extra marker
        is used only by state/alias resolution, so a ``let``/``const`` inside
        an ``if`` or an anonymous callback can shadow a closed-over framework
        binding without changing the public symbol identity.
        """
        return (*scope, f"__block@{int(node.start_byte)}")

    def _enters_lexical_block(self, node: Any, parent: Any | None) -> bool:
        if node.type in {"switch_body", "for_statement", "for_in_statement", "for_of_statement"}:
            return True
        if node.type != "statement_block" or parent is None:
            return False
        return parent.type not in self._FUNCTION_TYPES | self._METHOD_TYPES | self._CLASS_TYPES | self._INTERFACE_TYPES | {
            "function_declaration", "function_expression", "generator_function",
            "arrow_function", "method_definition", "class_declaration", "class",
        }

    @staticmethod
    def _anonymous_function(node: Any, parent: Any | None) -> bool:
        if node.type not in {"arrow_function", "function_expression", "generator_function"}:
            return False
        if parent is None or parent.type != "variable_declarator":
            return True
        name = parent.child_by_field_name("name")
        return name is None or name.type != "identifier"

    @staticmethod
    def _function_binding_scope(scope: tuple[str, ...]) -> tuple[str, ...]:
        while scope and scope[-1].startswith("__block@"):
            scope = scope[:-1]
        return scope

    def analyze(self) -> tuple[tuple[SymbolRecord, ...], tuple[EdgeRecord, ...], str]:
        tree = self.parser.parse(self.source_bytes)
        if tree.root_node.has_error:
            raise ValueError(f"Tree-sitter could not parse {self.path}")
        # The bounded lexical binding rules are shared with the grammar-free
        # analyzer. Import lazily because CodeIndex owns the parser facade.
        if not self.declarations_only:
            self.reference_names = _javascript_reference_names(tree.root_node, self.source_bytes)
            self.reference_targets = _javascript_import_targets(self.path, self.source)
            from myagent.code_index import _heuristic_line_scopes, _javascript_fallback_reference_bindings
            self.local_reference_bindings = _javascript_fallback_reference_bindings(
                self.source.splitlines(),
                line_scopes=_heuristic_line_scopes(self.source.splitlines(), self.module),
                module=self.module,
                reference_targets=self.reference_targets,
                external_return_bindings=self.external_return_bindings,
            )
            self.http_client_prefixes = dict(self.external_http_client_prefixes)
            self.http_client_prefixes.update(javascript_http_client_prefixes(self.source))
            self.http_client_prefixes.update(javascript_http_client_aliases(self.source, self.http_client_prefixes))
            self.http_method_aliases = javascript_http_method_aliases(self.source, self.http_client_prefixes)
        if self.include_module:
            self.symbols.append(
                SymbolRecord(
                    Path(self.path).stem,
                    self.module,
                    "module",
                    self.path,
                    1,
                    max(1, len(self.source.splitlines())),
                    self.file_hash,
                    0.98,
                    self.provenance,
                )
            )
        if not self.declarations_only:
            self._collect_lexical_bindings(tree.root_node)
        self._visit(tree.root_node, (), None, None)
        return (
            tuple(_unique_symbols(self.symbols)),
            tuple(_unique_edges(self.edges)),
            self.provenance.split(":", 1)[0],
        )

    def _visit(
        self,
        node: Any,
        scope: tuple[str, ...],
        class_scope: str | None,
        parent: Any | None,
        lexical_scope: tuple[str, ...] | None = None,
    ) -> None:
        if lexical_scope is None:
            lexical_scope = scope
        if self._enters_lexical_block(node, parent):
            lexical_scope = self._block_scope(lexical_scope, node)
        elif node.type == "catch_clause":
            lexical_scope = self._block_scope(lexical_scope, node)
            parameter = node.child_by_field_name("parameter")
            self._record_lexical_binding(lexical_scope, parameter)
        elif self._anonymous_function(node, parent):
            lexical_scope = (*lexical_scope, f"__callback@{int(node.start_byte)}")
        if node.type in self._CLASS_TYPES | self._INTERFACE_TYPES:
            name_node = node.child_by_field_name("name")
            name = _text(name_node, self.source_bytes) if name_node else ""
            if name:
                qualified = ".".join((self.module, *scope, name))
                kind = "interface" if node.type in self._INTERFACE_TYPES else "class"
                self._symbol(name, qualified, kind, node)
                if not self.declarations_only:
                    self._heritage_edges(node, qualified)
                controller_prefix = _decorator_path(node, self.source_bytes, {"Controller"})
                if controller_prefix is not None:
                    self.controller_prefixes[qualified] = controller_prefix
                for child in node.named_children:
                    if child is not name_node:
                        self._visit(child, (*scope, name), qualified, node, (*lexical_scope, name))
                return

        if node.type in self._FUNCTION_TYPES:
            name_node = node.child_by_field_name("name")
            name = _text(name_node, self.source_bytes) if name_node else ""
            if name:
                qualified = ".".join((self.module, *scope, name))
                kind = "test" if _is_test_definition(self.path, name) else "function"
                self._symbol(name, qualified, kind, node)
                for child in node.named_children:
                    if child is not name_node:
                        self._visit(child, (*scope, name), class_scope, node, (*lexical_scope, name))
                return

        if node.type in self._METHOD_TYPES:
            name_node = node.child_by_field_name("name")
            name = _text(name_node, self.source_bytes) if name_node else ""
            if name:
                qualified = ".".join((self.module, *scope, name))
                kind = "test" if _is_test_definition(self.path, name) else "method"
                self._symbol(name, qualified, kind, node)
                if class_scope in self.controller_prefixes:
                    route = _nestjs_route(
                        node,
                        self.source_bytes,
                        self.controller_prefixes[class_scope],
                    )
                    if route:
                        self._api_route(route, qualified, node, 0.98)
                for child in node.named_children:
                    if child is not name_node:
                        self._visit(child, (*scope, name), class_scope, node, (*lexical_scope, name))
                return

        if not self.declarations_only and node.type == "jsx_attribute":
            name_node = node.child_by_field_name("name")
            value_node = node.child_by_field_name("value")
            # JS and TSX grammars expose positional named children here, not
            # name/value fields. Only a JSX expression can contain a handler;
            # string and valueless attributes are not symbol references.
            if name_node is None:
                name_node = next(iter(node.named_children), None)
            if value_node is None:
                value_node = next(
                    (
                        child for child in node.named_children
                        if child.type == "jsx_expression"
                    ),
                    None,
                )
            name = _text(name_node, self.source_bytes) if name_node else ""
            if (
                re.fullmatch(r"on[A-Z][A-Za-z0-9_$]*", name)
                and value_node is not None
                and value_node.type == "jsx_expression"
            ):
                targets = _static_event_targets(value_node, self.source_bytes)
                for target in targets:
                    self._reference_edge(
                        scope, target, "BINDS_EVENT", node, 0.88,
                        resolve_imports=True,
                        class_scope=class_scope, lexical_scope=lexical_scope,
                    )
                if not targets:
                    self._edge(
                        scope,
                        _unresolved_event_symbol(
                            self.path, self._line(node), name
                        ),
                        "UNRESOLVED_EVENT",
                        node,
                        0.95,
                    )

        if node.type == "assignment_expression":
            left = node.child_by_field_name("left")
            right = node.child_by_field_name("right")
            state = _node_name(left, self.source_bytes)
            if (
                self._state_binding_shadowed(lexical_scope, state.split(".", 1)[0])
                or (
                    left is not None and left.type == "identifier"
                    and not _is_state_name(state)
                    and not self._state_binding_known(lexical_scope, state)
                )
            ):
                state = ""
            if state:
                self._edge(scope, state, "WRITES_STATE", node, 0.95)
            if left is not None and left.type in {"member_expression", "subscript_expression"}:
                owner = left.child_by_field_name("object")
                if owner is not None:
                    self._visit(owner, scope, class_scope, left, lexical_scope)
            if right is not None:
                self._visit(right, scope, class_scope, node, lexical_scope)
            return

        if node.type == "augmented_assignment_expression":
            left = node.child_by_field_name("left")
            right = node.child_by_field_name("right")
            state = _node_name(left, self.source_bytes)
            if (
                self._state_binding_shadowed(lexical_scope, state.split(".", 1)[0])
                or (
                    left is not None and left.type == "identifier"
                    and not _is_state_name(state)
                    and not self._state_binding_known(lexical_scope, state)
                )
            ):
                state = ""
            if state:
                self._edge(scope, state, "READS_STATE", node, 0.88)
                self._edge(scope, state, "WRITES_STATE", node, 0.95)
            if right is not None:
                self._visit(right, scope, class_scope, node, lexical_scope)
            return

        if node.type == "update_expression":
            argument = next(iter(node.named_children), None)
            state = _node_name(argument, self.source_bytes)
            if (
                self._state_binding_shadowed(lexical_scope, state.split(".", 1)[0])
                or (
                    argument is not None and argument.type == "identifier"
                    and not _is_state_name(state)
                    and not self._state_binding_known(lexical_scope, state)
                )
            ):
                state = ""
            if state:
                self._edge(scope, state, "READS_STATE", node, 0.88)
                self._edge(scope, state, "WRITES_STATE", node, 0.95)
            return

        if node.type == "variable_declarator":
            name_node = node.child_by_field_name("name")
            value_node = node.child_by_field_name("value")
            if value_node is not None and value_node.type in {
                "arrow_function",
                "function_expression",
                "generator_function",
            }:
                name = _text(name_node, self.source_bytes) if name_node else ""
                if name:
                    qualified = ".".join((self.module, *scope, name))
                    kind = "test" if _is_test_definition(self.path, name) else "function"
                    self._symbol(name, qualified, kind, node)
                    self._visit(value_node, (*scope, name), class_scope, node, (*lexical_scope, name))
                    return
            if value_node is not None and not self.declarations_only:
                if parent is not None and parent.type == "variable_declaration":
                    lexical_scope = self._function_binding_scope(lexical_scope)
                value_name = _node_name(
                    value_node.child_by_field_name("function")
                    if value_node.type == "call_expression"
                    else None,
                    self.source_bytes,
                )
                initializer = _framework_initializer_kind(value_name)
                if initializer in {"reactive", "ref", "useState", "useReducer"}:
                    if initializer == "useReducer":
                        # Only the ordinary two-item tuple is unambiguous.
                        # A third binding, nested pattern, or setter-like
                        # name is left for the raw CALLS evidence.
                        if (
                            name_node is not None
                            and name_node.type == "array_pattern"
                            and len(name_node.named_children) == 2
                            and all(
                                child.type == "identifier"
                                for child in name_node.named_children
                            )
                        ):
                            state_name, dispatcher = (
                                _text(child, self.source_bytes)
                                for child in name_node.named_children
                            )
                            if not state_name.startswith("set"):
                                self.framework_state_bindings.setdefault(lexical_scope, set()).add(state_name)
                                self.reducer_dispatches.setdefault(lexical_scope, {})[dispatcher] = state_name
                                self._edge(scope, state_name, "WRITES_STATE", node, 0.9)
                    elif initializer == "useState":
                        # Only the ordinary two-item tuple of simple
                        # identifiers is unambiguous. Nested, computed, or
                        # three-item patterns remain fail-closed; in
                        # particular, do not mistake an updater for state.
                        if (
                            name_node is not None
                            and name_node.type == "array_pattern"
                            and len(name_node.named_children) == 2
                            and all(
                                child.type == "identifier"
                                for child in name_node.named_children
                            )
                        ):
                            state_name, updater = (
                                _text(child, self.source_bytes)
                                for child in name_node.named_children
                            )
                            if not state_name.startswith("set"):
                                self.framework_state_bindings.setdefault(lexical_scope, set()).add(state_name)
                                self.state_updaters.setdefault(lexical_scope, {})[updater] = state_name
                                self._edge(scope, state_name, "WRITES_STATE", node, 0.9)
                    elif (
                        name_node is not None
                        and name_node.type == "identifier"
                    ):
                        # Vue refs/reactives/computed values are only promoted
                        # when the receiver itself is a simple binding. A
                        # nested/object destructuring pattern is ambiguous and
                        # must remain ordinary code evidence, matching the
                        # regex fallback's fail-closed behavior.
                        binding = _text(name_node, self.source_bytes)
                        if binding:
                            self.framework_state_bindings.setdefault(lexical_scope, set()).add(binding)
                            self._edge(scope, binding, "WRITES_STATE", node, 0.9)

        if self.declarations_only:
            if node.type == 'call_expression':
                function = node.child_by_field_name('function')
                destination = _node_name(function, self.source_bytes)
                arguments = node.child_by_field_name('arguments')
                items = arguments.named_children if arguments else []
                if destination and destination != 'require':
                    self._call_route(node, scope, destination, items,
                                     [_text(item, self.source_bytes) for item in items])
            for child in node.named_children:
                self._visit(child, scope, class_scope, node, lexical_scope)
            return

        if node.type == "import_statement" or (
            node.type == "export_statement" and not node.has_error
            and any(child.type in {"*", "namespace_export"} for child in node.children)
            and not any(child.type == "type" for child in node.children)
        ):
            source_node = node.child_by_field_name("source")
            destination = javascript_module_target(
                self.path, _strip_quotes(_text(source_node, self.source_bytes))
            )
            if destination:
                self._edge(scope, destination, "IMPORTS", node, 1.0)

        if node.type == "call_expression":
            function = node.child_by_field_name("function")
            destination = _node_name(function, self.source_bytes)
            if destination:
                if destination == "require":
                    arguments = node.child_by_field_name("arguments")
                    first = arguments.named_children[0] if arguments and arguments.named_children else None
                    imported = javascript_module_target(
                        self.path, _strip_quotes(_text(first, self.source_bytes))
                    )
                    if imported:
                        self._edge(scope, imported, "IMPORTS", node, 0.98)
                else:
                    bindings = self.local_reference_bindings.get(".".join((self.module, *scope)), {})
                    is_parameter = self._parameter_reference(lexical_scope, destination)
                    is_bound_reference = not is_parameter and destination.split(".", 1)[0] in bindings
                    local_provenance = (
                        f"{self.provenance}:local-parameter" if is_parameter
                        else f"{self.provenance}:destructured-reference" if is_bound_reference
                        else None
                    )
                    self._edge(
                        scope, destination, "CALLS", node, 0.85,
                        provenance_override=local_provenance,
                    )
                    root, separator, suffix = destination.partition(".")
                    bound = bindings.get(root)
                    resolved_destination = (
                        f"{bound}.{suffix}" if bound and separator else bound
                    ) if bound is not None else _resolve_imported_call_target(
                        destination, self.reference_targets
                    )
                    if is_parameter:
                        resolved_destination = None
                    if resolved_destination is None and not is_parameter:
                        resolved_destination = _javascript_class_member_target(
                            destination, class_scope
                        )
                    if parent is not None and parent.type in {"await_expression", "await"}:
                        self._edge(
                            scope, resolved_destination or destination, "ASYNC_CALLS", node, 0.92,
                            provenance_override=(
                                f"{self.provenance}:destructured-binding:{destination}"
                                if is_bound_reference and resolved_destination
                                else local_provenance
                            ),
                        )
                    if resolved_destination and resolved_destination != destination:
                        self._edge(
                            scope,
                            resolved_destination,
                            "CALLS",
                            node,
                            0.84,
                            provenance_override=(
                                f"{self.provenance}:destructured-binding:{destination}"
                                if is_bound_reference
                                else None
                            ),
                        )
                    if _is_test_path(self.path):
                        self._edge(
                            scope, destination, "TESTS", node, 0.9,
                            provenance_override=(
                                local_provenance
                            ),
                        )
                        if is_bound_reference and resolved_destination:
                            self._edge(
                                scope, resolved_destination, "TESTS", node, 0.89,
                                provenance_override=f"{self.provenance}:destructured-binding:{destination}",
                            )
                    arguments = node.child_by_field_name("arguments")
                    callback_arguments = tuple(
                        child for child in (arguments.named_children if arguments else ())
                        if child.type != "comment"
                    )
                    first = callback_arguments[0] if callback_arguments else None
                    method = destination.rsplit(".", 1)[-1]
                    if method in {"then", "catch", "finally"} and function.type == "member_expression":
                        # then has two independent continuations; catch/finally
                        # only use the first argument. A factory call evaluates
                        # immediately and does not identify its returned callback.
                        for argument in callback_arguments[:2 if method == "then" else 1]:
                            if argument.type == "spread_element":
                                # A spread makes every later argument's runtime
                                # position unknown, including the rejection slot.
                                break
                            continuation = _javascript_static_callback_name(argument, self.source_bytes)
                            if continuation:
                                self._reference_edge(
                                    scope,
                                    continuation,
                                    "ASYNC_CALLS", function.child_by_field_name("property") or node, 0.86,
                                    resolve_imports=True,
                                    class_scope=class_scope, lexical_scope=lexical_scope,
                                )
                    callback_method = method.casefold()
                    static_callee = _javascript_static_callback_name(function, self.source_bytes)
                    if _javascript_is_scheduler_call(static_callee, callback_method):
                        for argument_index in _JAVASCRIPT_ASYNC_CALLBACK_ARGUMENTS.get(
                            callback_method, ()
                        ):
                            if argument_index >= len(callback_arguments):
                                continue
                            callback = _javascript_static_callback_name(
                                callback_arguments[argument_index], self.source_bytes
                            )
                            if callback:
                                self._reference_edge(
                                    scope,
                                    callback,
                                    "ASYNC_CALLS", node, 0.86,
                                    resolve_imports=True,
                                    class_scope=class_scope, lexical_scope=lexical_scope,
                                )
                    event = _javascript_event_name(first, self.source_bytes)
                    constructor_name = (
                        _node_name(
                            first.child_by_field_name("constructor"),
                            self.source_bytes,
                        )
                        if first is not None and first.type == "new_expression"
                        else ""
                    )
                    if method == "dispatchEvent":
                        if constructor_name in _DOM_EVENT_CONSTRUCTORS:
                            pass
                        elif first is not None and first.type == "identifier":
                            event = self._stable_dom_event_binding(
                                _text(first, self.source_bytes), node
                            )
                        else:
                            # DOM dispatchEvent receives an Event object, not
                            # the event channel itself. Dynamic factories and
                            # non-local bindings do not prove which event it carries.
                            event = ""
                    if event and method in _PUBLISH_METHODS:
                        self._edge(scope, event, "PUBLISHES", node, 0.82)
                    if event and method in _CONSUME_METHODS:
                        self._edge(scope, event, "CONSUMES", node, 0.82)
                        for argument_index in _JAVASCRIPT_EVENT_HANDLER_ARGUMENTS.get(
                            method.replace("_", "").casefold(), ()
                        ):
                            if argument_index >= len(callback_arguments):
                                continue
                            callback = _javascript_static_callback_name(
                                callback_arguments[argument_index], self.source_bytes
                            )
                            if not callback:
                                continue
                            self._reference_edge(
                                scope,
                                callback,
                                "ASYNC_CALLS",
                                node,
                                0.86,
                                resolve_imports=True,
                                class_scope=class_scope, lexical_scope=lexical_scope,
                            )
                    state = self._state_updater_state(lexical_scope, destination)
                    if not state and not self._framework_updater_shadowed(lexical_scope, destination):
                        # Preserve the historical spelling-based heuristic for
                        # calls that have no proven local useState declaration.
                        state = _setter_state(method)
                    if state:
                        self._edge(scope, state, "WRITES_STATE", node, 0.88)
                    reducer_state = self._reducer_dispatch_state(lexical_scope, destination)
                    if reducer_state:
                        self._edge(scope, reducer_state, "WRITES_STATE", node, 0.88)
                    argument_values = [
                        _text(item, self.source_bytes)
                        for item in callback_arguments
                    ]
                    for argument in callback_arguments:
                        reference = self._reference_name(argument)
                        if reference:
                            self._reference_edge(
                                scope, reference, "REFERENCES", argument, 0.72,
                                class_scope=class_scope, lexical_scope=lexical_scope,
                            )
                    self._call_route(node, scope, destination, callback_arguments, argument_values)
                    for inferred in infer_call_relationships(
                        self.http_method_aliases.get(destination, destination),
                        argument_values,
                        language=self.provenance.split("-", 1)[0],
                        api_prefix=self.http_client_prefixes.get(
                            self.http_method_aliases.get(destination, destination).split(".", 1)[0],
                            self.http_client_prefixes.get(destination.split(".", 1)[0], ""),
                        ),
                    ):
                        self._edge(
                            scope,
                            inferred.destination,
                            inferred.edge_type,
                            node,
                            inferred.confidence,
                        )

        if node.type == "throw_statement":
            value = next(
                (child for child in node.named_children if child.type != "comment"),
                None,
            )
            while value is not None and value.type == "parenthesized_expression":
                value = next(
                    (child for child in value.named_children if child.type != "comment"),
                    None,
                )
            constructor = (
                value.child_by_field_name("constructor")
                if value is not None and value.type == "new_expression" else None
            )
            exception = _javascript_exception_name(constructor, self.source_bytes)
            self._exception_edge(
                scope, exception or "<dynamic-exception>", "RAISES", node, 0.95
            )

        if node.type == "binary_expression":
            exception = _javascript_guarded_exception(node, self.source_bytes)
            if exception:
                self._exception_edge(scope, exception, "HANDLES", node, 0.88)

        if node.type in {"member_expression", "subscript_expression"}:
            state = _node_name(node, self.source_bytes)
            leaf = state.rsplit(".", 1)[-1] if state else ""
            is_call_target = (
                parent is not None
                and parent.type == "call_expression"
                and parent.child_by_field_name("function") == node
            )
            if (
                state
                and not is_call_target
                and not self._state_binding_shadowed(lexical_scope, state.split(".", 1)[0])
                and (
                    _is_state_name(leaf)
                    or self._state_binding_known(lexical_scope, leaf)
                    or self._state_binding_known(lexical_scope, state.split(".", 1)[0])
                    or (self.provenance.startswith("vue-") and leaf == "value")
                )
            ):
                self._edge(scope, state, "READS_STATE", node, 0.82)
            config = infer_access_relationship(state)
            if state and not is_call_target and config:
                self._edge(
                    scope,
                    config.destination,
                    config.edge_type,
                    node,
                    config.confidence,
                )

        if node.type == "identifier":
            name = _text(node, self.source_bytes)
            if name and self._state_binding_known(lexical_scope, name):
                # Declaration names and call targets are not state reads.
                declaration_parent = (
                    parent is not None
                    and (
                        (
                            parent.type == "variable_declarator"
                            and parent.child_by_field_name("name") == node
                        )
                        # Destructured reducer/state bindings sit below an
                        # array/object pattern rather than directly below
                        # variable_declarator.  Their declaration identifiers
                        # are not reads of the newly created state.
                        or parent.type
                        in {"array_pattern", "object_pattern", "rest_pattern", "assignment_pattern"}
                    )
                )
                assignment_target = (
                    parent is not None
                    and parent.type in {"assignment_expression", "augmented_assignment_expression"}
                    and parent.child_by_field_name("left") == node
                )
                call_target = (
                    parent is not None
                    and parent.type == "call_expression"
                    and parent.child_by_field_name("function") == node
                )
                if not declaration_parent and not assignment_target and not call_target:
                    self._edge(scope, name, "READS_STATE", node, 0.82)

        for child in node.named_children:
            self._visit(child, scope, class_scope, node, lexical_scope)

    def _record_lexical_binding(self, scope: tuple[str, ...], node: Any | None) -> None:
        for name in _lexical_binding_names(node, self.source_bytes):
            if name:
                self.lexical_bindings.setdefault(scope, set()).add(name)

    def _record_parameters(self, scope: tuple[str, ...], node: Any | None) -> None:
        self._record_lexical_binding(scope, node)
        self.parameter_bindings.setdefault(scope, set()).update(
            _lexical_binding_names(node, self.source_bytes)
        )

    def _parameter_reference(self, scope: tuple[str, ...], destination: str) -> bool:
        root = destination.split('.', 1)[0]
        for length in range(len(scope), -1, -1):
            owner = scope[:length]
            if root in self.lexical_bindings.get(owner, ()):
                return root in self.parameter_bindings.get(owner, ())
        return False

    def _stable_dom_event_binding(self, name: str, dispatch: Any) -> str:
        function_types = self._FUNCTION_TYPES | self._METHOD_TYPES | {
            "arrow_function", "function_expression", "generator_function",
        }
        boundary = dispatch.parent
        while boundary is not None and boundary.type not in function_types:
            boundary = boundary.parent
        if boundary is None:
            return ""
        body = boundary.child_by_field_name("body")
        if body is None or body.type != "statement_block":
            return ""
        parameters = (
            boundary.child_by_field_name("parameters")
            or boundary.child_by_field_name("parameter")
        )
        if name in _binding_names(parameters, self.source_bytes):
            return ""

        declarations: list[Any] = []
        nested_functions: list[Any] = []
        descendants: list[Any] = []
        pending = list(boundary.named_children)
        while pending:
            descendant = pending.pop()
            if descendant.type in function_types:
                nested_functions.append(descendant)
                continue
            descendants.append(descendant)
            pending.extend(descendant.named_children)
        for descendant in descendants:
            if descendant.type != "variable_declarator":
                continue
            binding = descendant.child_by_field_name("name")
            if binding is not None and binding.type == "identifier":
                if _text(binding, self.source_bytes) == name:
                    declarations.append(descendant)
        if len(declarations) != 1:
            return ""

        declaration = declarations[0]
        value = declaration.child_by_field_name("value")
        if value is None or value.type != "new_expression":
            return ""
        constructor = _node_name(value.child_by_field_name("constructor"), self.source_bytes)
        if constructor not in _DOM_EVENT_CONSTRUCTORS:
            return ""
        event = _javascript_event_name(value, self.source_bytes)
        if not event or declaration.start_byte >= dispatch.start_byte:
            return ""

        declaration_scope = declaration.parent
        while declaration_scope is not None and declaration_scope != body:
            if declaration_scope.type in {"statement_block", "switch_body"}:
                return ""
            declaration_scope = declaration_scope.parent
        if declaration_scope != body:
            return ""

        for nested in nested_functions:
            if any(
                child.type == "identifier" and _text(child, self.source_bytes) == name
                for child in _walk(nested)
            ):
                return ""
        for descendant in descendants:
            if descendant.type == "assignment_expression" and descendant.start_byte < dispatch.start_byte:
                left = descendant.child_by_field_name("left")
                if left is not None and (
                    (left.type == "identifier" and _text(left, self.source_bytes) == name)
                    or (
                        left.type in {"object_pattern", "array_pattern"}
                        and name in _binding_names(left, self.source_bytes)
                    )
                ):
                    return ""
            if descendant.type in {"for_in_statement", "for_of_statement"}:
                left = descendant.child_by_field_name("left")
                if (
                    left is not None
                    and name in _binding_names(left, self.source_bytes)
                    and left.start_byte < dispatch.start_byte
                ):
                    return ""
            if (
                descendant.type in {"augmented_assignment_expression", "update_expression"}
                and descendant.start_byte < dispatch.start_byte
            ):
                left = descendant.child_by_field_name("left")
                if left is None:
                    left = next(iter(descendant.named_children), None)
                if left is not None and left.type == "identifier" and _text(left, self.source_bytes) == name:
                    return ""
        return event

    def _collect_lexical_bindings(
        self,
        node: Any,
        scope: tuple[str, ...] = (),
        class_scope: str | None = None,
        lexical_scope: tuple[str, ...] | None = None,
    ) -> None:
        """Collect lexical declarations before state/closure resolution.

        This mirrors the scope names used by ``_visit`` but intentionally
        records only bindings, not relationships.  Pre-collecting declarations
        means a shadowing declaration that appears after a reference in the
        same function still blocks an unsound outer-state edge.
        """
        if lexical_scope is None:
            lexical_scope = scope
        if self._enters_lexical_block(node, getattr(node, "parent", None)):
            lexical_scope = self._block_scope(lexical_scope, node)
        elif node.type == "catch_clause":
            lexical_scope = self._block_scope(lexical_scope, node)
            parameter = node.child_by_field_name("parameter")
            self._record_lexical_binding(lexical_scope, parameter)
        elif self._anonymous_function(node, getattr(node, "parent", None)):
            lexical_scope = (*lexical_scope, f"__callback@{int(node.start_byte)}")
            self._record_parameters(
                lexical_scope,
                node.child_by_field_name("parameters") or node.child_by_field_name("parameter"),
            )
            self._record_lexical_binding(lexical_scope, node.child_by_field_name("name"))
        if node.type == "for_in_statement" and re.match(r"\s*for\s*(?:await\s*)?\(\s*(?:const|let|var)\b", _text(node, self.source_bytes)):
            target_scope = self._function_binding_scope(lexical_scope) if re.match(
                r"\s*for\s*(?:await\s*)?\(\s*var\b", _text(node, self.source_bytes)
            ) else lexical_scope
            self._record_lexical_binding(target_scope, node.child_by_field_name("left"))
        if node.type in self._CLASS_TYPES | self._INTERFACE_TYPES:
            name_node = node.child_by_field_name("name")
            name = _text(name_node, self.source_bytes) if name_node else ""
            if name:
                self._record_lexical_binding(lexical_scope, name_node)
                child_scope = (*scope, name)
                child_lexical_scope = (*lexical_scope, name)
                for child in node.named_children:
                    if child is not name_node:
                        self._collect_lexical_bindings(child, child_scope, ".".join((self.module, *child_scope)), child_lexical_scope)
                return
        if node.type in self._FUNCTION_TYPES:
            name_node = node.child_by_field_name("name")
            name = _text(name_node, self.source_bytes) if name_node else ""
            if name:
                self._record_lexical_binding(lexical_scope, name_node)
                child_scope = (*scope, name)
                child_lexical_scope = (*lexical_scope, name)
                parameters = node.child_by_field_name("parameters")
                self._record_parameters(child_lexical_scope, parameters)
                for child in node.named_children:
                    if child is not name_node and child is not parameters:
                        self._collect_lexical_bindings(child, child_scope, class_scope, child_lexical_scope)
                return
        if node.type in self._METHOD_TYPES:
            name_node = node.child_by_field_name("name")
            name = _text(name_node, self.source_bytes) if name_node else ""
            if name:
                self._record_lexical_binding(lexical_scope, name_node)
                child_scope = (*scope, name)
                child_lexical_scope = (*lexical_scope, name)
                parameters = node.child_by_field_name("parameters")
                self._record_parameters(child_lexical_scope, parameters)
                for child in node.named_children:
                    if child is not name_node and child is not parameters:
                        self._collect_lexical_bindings(child, child_scope, class_scope, child_lexical_scope)
                return
        if node.type == "variable_declarator":
            name_node = node.child_by_field_name("name")
            value_node = node.child_by_field_name("value")
            parent = getattr(node, "parent", None)
            binding_scope = self._function_binding_scope(lexical_scope) if (
                parent is not None and parent.type == "variable_declaration"
            ) else lexical_scope
            self._record_lexical_binding(binding_scope, name_node)
            if value_node is not None and value_node.type in {
                "arrow_function", "function_expression", "generator_function",
            }:
                name = _text(name_node, self.source_bytes) if name_node else ""
                if name:
                    child_scope = (*scope, name)
                    child_lexical_scope = (*lexical_scope, name)
                    parameters = (
                        value_node.child_by_field_name("parameters")
                        or value_node.child_by_field_name("parameter")
                    )
                    self._record_parameters(child_lexical_scope, parameters)
                    for child in value_node.named_children:
                        if child is not parameters:
                            self._collect_lexical_bindings(child, child_scope, class_scope, child_lexical_scope)
                return
        for child in node.named_children:
            self._collect_lexical_bindings(child, scope, class_scope, lexical_scope)

    def _heritage_edges(self, node: Any, source: str) -> None:
        for child in node.named_children:
            if child.type not in {
                "class_heritage",
                "extends_clause",
                "extends_type_clause",
                "implements_clause",
            }:
                continue
            for clause in _walk(child):
                if clause.type not in {"extends_clause", "extends_type_clause", "implements_clause"}:
                    continue
                edge_type = "IMPLEMENTS" if clause.type == "implements_clause" else "INHERITS"
                destinations = _type_names(clause, self.source_bytes)
                for destination in destinations:
                    self.edges.append(
                        EdgeRecord(
                            source,
                            destination,
                            edge_type,
                            self.path,
                            self._line(clause),
                            self.file_hash,
                            0.98,
                            self.provenance,
                        )
                    )

    def _symbol(self, name: str, qualified: str, kind: str, node: Any) -> None:
        self.symbols.append(
            SymbolRecord(
                name,
                qualified,
                kind,
                self.path,
                self._line(node),
                int(node.end_point.row) + self.line_offset + 1,
                self.file_hash,
                0.98,
                self.provenance,
            )
        )

    def _api_route(
        self, route: str, handler: str, node: Any, confidence: float,
        *, reference_scope: tuple[str, ...] | None = None,
    ) -> None:
        self._symbol(route, route, "api_route", node)
        if self.declarations_only:
            return
        edge = EdgeRecord(
                route,
                handler,
                "ROUTES_TO",
                self.path,
                self._line(node),
                self.file_hash,
                confidence,
                self.provenance,
            )
        self.edges.extend(
            bound_reference_edges(
                edge,
                self.local_reference_bindings.get(
                    ".".join((self.module, *reference_scope)), {}
                ),
            ) if reference_scope is not None else (edge,)
        )

    def _call_route(self, node, scope, destination, arguments, values):
        route = route_from_call(destination, values)
        if route:
            handler = (_node_name(arguments[1], self.source_bytes) if len(arguments) > 1
                       else '.'.join((self.module, *scope)) if scope else self.module)
            self._api_route(route, handler, node, 0.94, reference_scope=scope)

    def _reference_edge(
        self,
        scope: tuple[str, ...],
        destination: str,
        edge_type: str,
        node: Any,
        confidence: float,
        *,
        resolve_imports: bool = False,
        class_scope: str | None = None,
        lexical_scope: tuple[str, ...] | None = None,
    ) -> None:
        source = ".".join((self.module, *scope))
        if self._parameter_reference(lexical_scope if lexical_scope is not None else scope, destination):
            self._edge(scope, destination, edge_type, node, confidence,
                       provenance_override=f"{self.provenance}:local-parameter")
            return
        resolved_member = _javascript_class_member_target(destination, class_scope)
        if resolved_member:
            destination = resolved_member
        edge = EdgeRecord(
            source, destination, edge_type, self.path, self._line(node),
            self.file_hash, confidence, self.provenance,
        )
        self.edges.extend(bound_reference_edges(
            edge,
            self.local_reference_bindings.get(source, {}),
            unbound_destination=(
                _resolve_imported_call_target(destination, self.reference_targets)
                if resolve_imports else None
            ),
        ))

    def _edge(
        self,
        scope: tuple[str, ...],
        destination: str,
        edge_type: str,
        node: Any,
        confidence: float,
        *,
        provenance_override: str | None = None,
    ) -> None:
        if self.declarations_only:
            return
        source = ".".join((self.module, *scope)) if scope else self.module
        self.edges.append(
            EdgeRecord(
                source,
                destination,
                edge_type,
                self.path,
                self._line(node),
                self.file_hash,
                confidence,
                provenance_override or self.provenance,
            )
        )

    def _exception_edge(
        self,
        scope: tuple[str, ...],
        destination: str,
        edge_type: str,
        node: Any,
        confidence: float,
    ) -> None:
        self._edge(scope, destination, edge_type, node, confidence)
        resolved = _resolve_imported_call_target(destination, self.reference_targets)
        if resolved and resolved != destination:
            self._edge(scope, resolved, edge_type, node, confidence - 0.01)

    def _line(self, node: Any) -> int:
        return int(node.start_point.row) + self.line_offset + 1

    def _state_binding_known(self, scope: tuple[str, ...], name: str) -> bool:
        """Check a reducer/ref binding in the current lexical scope chain."""
        if not name:
            return False
        for length in range(len(scope), -1, -1):
            lexical = self.lexical_bindings.get(scope[:length], set())
            if name in lexical:
                return name in self.framework_state_bindings.get(scope[:length], set())
            if name in self.framework_state_bindings.get(scope[:length], set()):
                return True
        return False

    def _state_binding_shadowed(self, scope: tuple[str, ...], name: str) -> bool:
        """Whether a nearer ordinary lexical binding hides a state name."""
        if not name:
            return False
        for length in range(len(scope), -1, -1):
            current = scope[:length]
            if name not in self.lexical_bindings.get(current, set()):
                continue
            return name not in self.framework_state_bindings.get(current, set()) and any(
                name in self.framework_state_bindings.get(scope[:outer], set())
                for outer in range(length)
            )
        return False

    def _reducer_dispatch_state(self, scope: tuple[str, ...], callee: str) -> str:
        """Resolve a locally declared useReducer dispatcher, if any."""
        if not callee or "." in callee:
            return ""
        for length in range(len(scope), -1, -1):
            if callee in self.lexical_bindings.get(scope[:length], set()):
                state = self.reducer_dispatches.get(scope[:length], {}).get(callee)
                return state or ""
            state = self.reducer_dispatches.get(scope[:length], {}).get(callee)
            if state:
                return state
        return ""

    def _state_updater_state(self, scope: tuple[str, ...], callee: str) -> str:
        """Resolve a locally declared useState updater, if any."""
        if not callee or "." in callee:
            return ""
        for length in range(len(scope), -1, -1):
            if callee in self.lexical_bindings.get(scope[:length], set()):
                state = self.state_updaters.get(scope[:length], {}).get(callee)
                return state or ""
            state = self.state_updaters.get(scope[:length], {}).get(callee)
            if state:
                return state
        return ""

    def _framework_updater_shadowed(self, scope: tuple[str, ...], callee: str) -> bool:
        """An ordinary local cannot restore an outer setter's name heuristic."""
        if not callee or "." in callee:
            return False
        for length in range(len(scope), -1, -1):
            current = scope[:length]
            if callee not in self.lexical_bindings.get(current, set()):
                continue
            if callee in self.state_updaters.get(current, {}) or callee in self.reducer_dispatches.get(current, {}):
                return False
            return any(
                callee in self.state_updaters.get(scope[:outer], {})
                or callee in self.reducer_dispatches.get(scope[:outer], {})
                for outer in range(length)
            )
        return False

    def _reference_name(self, node: Any) -> str:
        if node.type == "identifier":
            name = _text(node, self.source_bytes)
            return name if name in self.reference_names else ""
        if node.type in {"member_expression", "subscript_expression"}:
            name = _node_name(node, self.source_bytes)
            root = name.split(".", 1)[0] if name else ""
            if name in self.reference_names or root in self.reference_names:
                return name
        return ""


def _decorators_for(node: Any) -> list[Any]:
    decorators = [child for child in node.named_children if child.type == "decorator"]
    parent = getattr(node, "parent", None)
    if parent is None:
        return decorators
    preceding: list[Any] = []
    for child in parent.named_children:
        if child == node:
            break
        if child.type == "decorator":
            preceding.append(child)
        else:
            preceding = []
    return [*preceding, *decorators]


def _decorator_call(decorator: Any, source: bytes) -> tuple[str, list[str]]:
    call = next(
        (child for child in _walk(decorator) if child.type == "call_expression"),
        None,
    )
    if call is None:
        name = next(
            (
                _text(child, source)
                for child in _walk(decorator)
                if child.type in {"identifier", "property_identifier"}
            ),
            "",
        )
        return name, []
    name = _node_name(call.child_by_field_name("function"), source)
    arguments = call.child_by_field_name("arguments")
    values = [_text(item, source) for item in arguments.named_children] if arguments else []
    return name, values


def _decorator_path(node: Any, source: bytes, names: set[str]) -> str | None:
    for decorator in _decorators_for(node):
        name, arguments = _decorator_call(decorator, source)
        if name.rsplit(".", 1)[-1] in names:
            return arguments[0] if arguments else ""
    return None


def _nestjs_route(node: Any, source: bytes, prefix: str) -> str:
    methods = {
        "Delete": "DELETE",
        "Get": "GET",
        "Head": "HEAD",
        "Options": "OPTIONS",
        "Patch": "PATCH",
        "Post": "POST",
        "Put": "PUT",
    }
    for decorator in _decorators_for(node):
        name, arguments = _decorator_call(decorator, source)
        method = methods.get(name.rsplit(".", 1)[-1])
        if method:
            path = join_api_paths(prefix, arguments[0] if arguments else "")
            return canonical_api_route(method, path)
    return ""


def _load_language_pack(*, required: bool) -> Any | None:
    try:
        import tree_sitter_language_pack
    except (ImportError, OSError) as exc:
        if required:
            raise ConfigError(
                "Tree-sitter support is not installed. Install MyAgent with "
                "'pip install \"myagent-cli[intelligence]\"', then retry."
            ) from exc
        return None
    issue = _tree_sitter_binding_issue()
    if issue:
        if required:
            raise ConfigError(issue)
        return None
    return tree_sitter_language_pack


def _tree_sitter_binding_issue() -> str:
    # Windows 0.26.0 reproducibly corrupts native nodes while analyzing the
    # real Vite build.ts/config.ts files. Python cannot catch the resulting
    # access violation. Keep existing installations on the regex path until
    # they install the tested binding pinned by the intelligence extra.
    if sys.platform != "win32":
        return ""
    try:
        binding_version = version("tree-sitter")
    except PackageNotFoundError:
        return ""
    if binding_version == "0.26.0":
        return (
            "Tree-sitter 0.26.0 is incompatible with this Windows analyzer. "
            "Install the tested binding with 'pip install tree-sitter==0.25.2'; "
            "uncorrected installations use the regex fallback."
        )
    return ""


def _bundled_cache_root() -> Path | None:
    configured = os.environ.get(_BUNDLED_CACHE_ENV, "").strip()
    candidates = [Path(configured)] if configured else []
    meipass = getattr(sys, "_MEIPASS", "")
    if meipass:
        candidates.append(Path(meipass) / "myagent_tree_sitter")
    candidates.append(Path(__file__).resolve().parent.parent.parent / "build" / "tree-sitter")
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if (resolved / _BUNDLED_MANIFEST).is_file():
            return resolved
    return None


def _bundled_cached_languages(cache: Path | None) -> set[str]:
    if cache is None:
        return set()
    try:
        payload = json.loads((cache / _BUNDLED_MANIFEST).read_text(encoding="utf-8"))
        if payload.get("version") != 1 or payload.get("languages") != list(SUPPORTED_LANGUAGES):
            return set()
        libraries = payload.get("libraries")
        if not isinstance(libraries, dict) or libraries != _native_library_hashes(cache):
            return set()
        return {
            language
            for language in SUPPORTED_LANGUAGES
            if any(f"tree_sitter_{language}" in name.lower() for name in libraries)
        }
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, AttributeError, TypeError):
        return set()


def _native_library_hashes(cache: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(cache.rglob("*")):
        if (
            path.is_file()
            and path.name.lower().startswith("tree_sitter_")
            and path.suffix.lower() in {".dll", ".dylib", ".so"}
        ):
            relative = path.relative_to(cache).as_posix()
            result[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _trusted_cached_languages(cache: Path) -> set[str]:
    receipt = _cache_receipt_path(cache)
    try:
        payload = json.loads(receipt.read_text(encoding="utf-8"))
        expected = payload["libraries"]
        if (
            payload.get("version") != 1
            or payload.get("cache") != str(cache.resolve())
            or not isinstance(expected, dict)
            or not all(isinstance(key, str) and isinstance(value, str) for key, value in expected.items())
        ):
            return set()
        if expected != _native_library_hashes(cache):
            return set()
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError):
        return set()

    filenames = "\n".join(expected).lower()
    languages = {
        language
        for language in SUPPORTED_LANGUAGES
        if f"tree_sitter_{language}" in filenames
    }
    return languages


def _write_cache_receipt(cache: Path, libraries: dict[str, str]) -> Path:
    receipt = _cache_receipt_path(cache)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(
        {
            "version": 1,
            "cache": str(cache.resolve()),
            "libraries": libraries,
        },
        indent=2,
        sort_keys=True,
    ) + "\n"
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="\n",
            dir=receipt.parent,
            prefix=f".{receipt.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            handle.write(content)
            temporary = Path(handle.name)
        try:
            os.replace(temporary, receipt)
        except OSError as exc:
            if not _is_cross_device_error(exc):
                raise
            # Managed Windows profiles can reject an atomic rename even when
            # both paths share a parent.  Preserve the old receipt and fall
            # back to a bounded copy so a failed write cannot destroy trust.
            if receipt.is_symlink() or (receipt.exists() and not receipt.is_file()):
                raise
            backup: Path | None = None
            try:
                if receipt.exists():
                    with tempfile.NamedTemporaryFile(
                        "wb",
                        dir=receipt.parent,
                        prefix=f".{receipt.name}.backup-",
                        suffix=".tmp",
                        delete=False,
                    ) as handle:
                        backup = Path(handle.name)
                    shutil.copyfile(receipt, backup)
                shutil.copyfile(temporary, receipt)
            except Exception:
                if backup is not None and backup.exists():
                    shutil.copyfile(backup, receipt)
                elif receipt.exists() and not receipt.is_symlink():
                    receipt.unlink()
                raise
            finally:
                if backup is not None:
                    backup.unlink(missing_ok=True)
    except OSError as exc:
        raise ConfigError(f"Cannot record trusted Tree-sitter cache: {exc}") from exc
    finally:
        if temporary is not None and temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass
    return receipt


def _is_cross_device_error(error: OSError) -> bool:
    return getattr(error, "winerror", None) == 17 or error.errno == errno.EXDEV


def _cache_receipt_path(cache: Path) -> Path:
    normalized = os.path.normcase(str(cache.resolve())).encode("utf-8")
    cache_id = hashlib.sha256(normalized).hexdigest()
    return user_config_directory() / "tree-sitter-cache-trust" / f"{cache_id}.json"


def _parser_name(path: str, language: str) -> str:
    if Path(path).suffix.lower() == ".tsx":
        return "tsx"
    return language


def _module_name(path: str) -> str:
    return javascript_module_name(path)


def _walk(node: Any) -> Iterable[Any]:
    yield node
    for child in node.named_children:
        yield from _walk(child)


def _text(node: Any | None, source: bytes) -> str:
    if node is None:
        return ""
    return source[int(node.start_byte) : int(node.end_byte)].decode("utf-8", errors="replace")


def _strip_quotes(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] in {'"', "'", "`"} and value[-1] == value[0]:
        return value[1:-1]
    return ""


def _node_name(node: Any | None, source: bytes) -> str:
    if node is None:
        return ""
    if node.type in {
        "identifier",
        "type_identifier",
        "property_identifier",
        "private_property_identifier",
        "this",
        "super",
    }:
        return _text(node, source)
    if node.type in {"string", "string_fragment"}:
        return _strip_quotes(_text(node, source)) or _text(node, source)
    if node.type in {"member_expression", "subscript_expression"}:
        left = _node_name(node.child_by_field_name("object"), source)
        right = _node_name(node.child_by_field_name("property"), source)
        return ".".join(part for part in (left, right) if part)
    if node.type == "call_expression":
        return _node_name(node.child_by_field_name("function"), source)
    if node.type == "new_expression":
        return _node_name(
            node.child_by_field_name("constructor")
            or node.child_by_field_name("function"),
            source,
        )
    if node.type in {"parenthesized_expression", "non_null_expression"}:
        names = [_node_name(child, source) for child in node.named_children]
        return next((name for name in names if name), "")
    return ""


def _binding_names(node: Any | None, source: bytes) -> list[str]:
    if node is None:
        return []
    if node.type == "identifier":
        return [_text(node, source)]
    return [
        _text(child, source)
        for child in _walk(node)
        if child.type in {"identifier", "shorthand_property_identifier_pattern"}
    ]


def _lexical_binding_names(node: Any | None, source: bytes) -> set[str]:
    """Only declarations shadow names; defaults, keys and type names do not."""
    if node is None:
        return set()
    if node.type in {"identifier", "shorthand_property_identifier_pattern"}:
        return {_text(node, source)}
    if node.type in {"required_parameter", "optional_parameter"}:
        return _lexical_binding_names(node.child_by_field_name("pattern"), source)
    if node.type in {"assignment_pattern", "object_assignment_pattern"}:
        return _lexical_binding_names(node.child_by_field_name("left"), source)
    if node.type == "pair_pattern":
        return _lexical_binding_names(node.child_by_field_name("value"), source)
    if node.type in {"formal_parameters", "array_pattern", "object_pattern", "rest_pattern"}:
        return set().union(*(
            _lexical_binding_names(child, source) for child in node.named_children
        ))
    return set()


def _javascript_static_callback_name(node: Any | None, source: bytes) -> str:
    """Identify a reference passed as a callback, never a computed result."""
    if node is None:
        return ""
    if node.type == "parenthesized_expression":
        children = [child for child in node.named_children if child.type != "comment"]
        return _javascript_static_callback_name(children[0], source) if len(children) == 1 else ""
    if node.type == "identifier":
        name = _text(node, source)
        return "" if name in {"undefined", "null", "true", "false"} else name
    if node.type == "call_expression":
        function = node.child_by_field_name("function")
        arguments = node.child_by_field_name("arguments")
        if (
            function is not None
            and function.type == "member_expression"
            and _text(function.child_by_field_name("property"), source) == "bind"
            and arguments is not None
            and len(
                [child for child in arguments.named_children if child.type != "comment"]
            ) == 1
            and _text(
                [child for child in arguments.named_children if child.type != "comment"][0],
                source,
            ).strip() == "this"
        ):
            receiver = function.child_by_field_name("object")
            return _javascript_static_callback_name(receiver, source)
        return ""
    if node.type == "member_expression":
        receiver = node.child_by_field_name("object")
        owner = (
            _text(receiver, source) if receiver is not None and receiver.type in {"this", "super"}
            else _javascript_static_callback_name(receiver, source)
        )
        member = node.child_by_field_name("property")
        if owner and member is not None and member.type in {"property_identifier", "private_property_identifier"}:
            return f"{owner}.{_text(member, source)}"
    return ""


def _javascript_class_member_target(
    target: str, class_scope: str | None
) -> str | None:
    """Resolve a static ``this.member`` reference to its containing class."""

    if not class_scope or not target.startswith("this."):
        return None
    member = target[5:]
    if not re.fullmatch(r"#?[A-Za-z_$][\w$]*(?:\.#?[A-Za-z_$][\w$]*)*", member):
        return None
    return f"{class_scope}.{member}"


def _is_static_exception_name(name: str) -> bool:
    return bool(
        name not in {"any", "unknown", "never"}
        and re.fullmatch(r"[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*", name)
    )


def _javascript_exception_name(node: Any | None, source: bytes) -> str:
    if node is None or node.type not in {"identifier", "member_expression"}:
        return ""
    name = _text(node, source).strip()
    return name if _is_static_exception_name(name) else ""


def _javascript_guarded_exception(node: Any, source: bytes) -> str:
    """Bind a positive instanceof guard to its nearest lexical catch value."""
    if _text(node.child_by_field_name("operator"), source) != "instanceof":
        return ""
    left = node.child_by_field_name("left")
    exception = _javascript_exception_name(node.child_by_field_name("right"), source)
    if left is None or left.type != "identifier" or not exception:
        return ""
    # Only a positive if condition is type evidence. Negation, comparison,
    # helper calls, or a nested callable do not prove this catch checks a type.
    condition = node
    parent = condition.parent
    while parent is not None and parent.type == "parenthesized_expression":
        condition, parent = parent, parent.parent
    if (
        parent is None or parent.type != "if_statement"
        or parent.child_by_field_name("condition") != condition
    ):
        return ""
    boundary = parent.parent
    callable_types = {
        "function_declaration", "function_expression", "generator_function",
        "generator_function_declaration", "arrow_function", "method_definition",
        "class_declaration", "class",
    }
    while boundary is not None and boundary.type not in callable_types | {"catch_clause"}:
        boundary = boundary.parent
    if boundary is None or boundary.type != "catch_clause":
        return ""
    parameter = boundary.child_by_field_name("parameter")
    if parameter is None or _text(parameter, source) != _text(left, source):
        return ""
    name = _text(parameter, source)

    def stable(current: Any) -> bool:
        if current.type in callable_types | {"catch_clause"}:
            return True
        if current.type in {"assignment_expression", "augmented_assignment_expression"}:
            left = current.child_by_field_name("left")
            if left is not None and left.type not in {
                "member_expression", "subscript_expression",
            } and name in _binding_names(left, source):
                return False
        if current.type == "update_expression":
            if any(_text(child, source) == name for child in current.named_children):
                return False
        if current.type == "variable_declarator":
            if name in _binding_names(current.child_by_field_name("name"), source):
                return False
        return all(stable(child) for child in current.named_children)

    body = boundary.child_by_field_name("body")
    return exception if body is not None and stable(body) else ""


def _javascript_reference_names(node: Any, source: bytes) -> set[str]:
    """Collect declared/imported names eligible for non-call REFERENCES edges."""
    names: set[str] = set()
    declaration_types = {
        "class_declaration",
        "class",
        "function_declaration",
        "generator_function_declaration",
        "method_definition",
        "method_signature",
        "abstract_method_signature",
    }
    for descendant in _walk(node):
        if descendant.type in declaration_types:
            name_node = descendant.child_by_field_name("name")
            if name_node is not None:
                names.add(_text(name_node, source))
        elif descendant.type == "variable_declarator":
            names.update(_binding_names(descendant.child_by_field_name("name"), source))
        elif descendant.type == "import_statement":
            names.update(
                _text(child, source)
                for child in _walk(descendant)
                if child.type in {"identifier", "type_identifier"}
            )
    return {name for name in names if name}


def _javascript_import_targets(path: str, source: str) -> dict[str, str]:
    """Share the fallback analyzer's conservative module-binding rules."""
    return javascript_import_targets(path, source)


def _resolve_imported_call_target(
    callee: str, targets: dict[str, str]
) -> str | None:
    root, separator, suffix = callee.partition(".")
    target = targets.get(root)
    if not target:
        return None
    if separator:
        return f"{target}.{suffix}" if suffix else target
    return target


def _javascript_event_name(node: Any | None, source: bytes) -> str:
    if node is None:
        return ""
    value = _text(node, source).strip()
    if node.type in {"string", "template_string"}:
        return _strip_quotes(value)
    if node.type == "new_expression":
        constructor = node.child_by_field_name("constructor")
        constructor_name = _node_name(constructor, source)
        if constructor_name in _DOM_EVENT_CONSTRUCTORS:
            arguments = node.child_by_field_name("arguments")
            first = next(
                (child for child in (arguments.named_children if arguments else ())
                 if child.type != "comment"),
                None,
            )
            if first is None or first.type not in {"string", "template_string"}:
                return ""
            literal = _text(first, source).strip()
            if literal.startswith("`") and "${" in literal:
                return ""
            return _strip_quotes(literal)
        return constructor_name
    if node.type == "call_expression":
        return _node_name(
            node.child_by_field_name("function")
            or node.child_by_field_name("constructor"),
            source,
        )
    # Keep Tree-sitter and regex fallback aligned for Redux-style/event
    # envelope calls such as ``dispatch({type: 'OrderPaid'})``.  Dynamic
    # object values intentionally remain unresolved.
    object_match = re.match(r"^\{\s*([A-Za-z_$][\w$]*)\s*:\s*([^,}]+)", value)
    if object_match and object_match.group(1).casefold() in {
        "channel", "event", "eventname", "eventtype", "name", "topic", "type",
    }:
        candidate = object_match.group(2).strip()
        if len(candidate) >= 2 and candidate[0] in {"'", '"', "`"} and candidate[-1] == candidate[0]:
            return candidate[1:-1]
        if re.fullmatch(r"[A-Z_$][\w$]*", candidate):
            return candidate
        return ""
    if node.type in {"identifier", "member_expression"}:
        return _node_name(node, source)
    return ""


def _setter_state(method: str) -> str:
    if len(method) > 3 and method.startswith("set") and method[3].isupper():
        return method[3].lower() + method[4:]
    return ""


def _framework_initializer_kind(value_name: str) -> str:
    """Return a framework initializer only for the shared static receiver set."""
    parts = tuple(part for part in value_name.split(".") if part)
    if not parts:
        return ""
    initializer = parts[-1]
    if len(parts) == 1:
        return initializer if initializer in {
            "computed", "reactive", "ref", "useReducer", "useState"
        } else ""
    if len(parts) != 2:
        return ""
    receiver = parts[0]
    if initializer in {"useReducer", "useState"} and receiver in {"Preact", "React"}:
        return initializer
    if initializer in {"computed", "reactive", "ref"} and receiver in {"Vue", "vue"}:
        return initializer
    return ""


def _javascript_is_scheduler_call(callee: str, method: str) -> bool:
    """Require a known global scheduler before deriving asynchronous flow."""
    if method not in _JAVASCRIPT_ASYNC_CALLBACK_ARGUMENTS:
        return False
    parts = callee.split(".")
    if len(parts) == 1:
        return parts[0].casefold() == method
    return (
        parts[-1].casefold() == method
        and parts[0].casefold() in _JAVASCRIPT_SCHEDULER_RECEIVER_NAMES
    )


def _is_state_name(name: str) -> bool:
    lowered = name.lower()
    return lowered in _STATE_NAMES or lowered.endswith(("state", "status"))


def _type_names(node: Any, source: bytes) -> list[str]:
    names: list[str] = []
    for descendant in _walk(node):
        if (
            descendant.type == node.type
            and descendant.start_byte == node.start_byte
            and descendant.end_byte == node.end_byte
        ):
            continue
        if descendant.type in {"identifier", "type_identifier", "nested_type_identifier"}:
            name = _text(descendant, source)
            if name and name not in names:
                names.append(name)
    return names


def _vue_script_language(node: Any, source: bytes) -> str:
    start_tag = next(
        (child for child in node.named_children if child.type == "start_tag"),
        None,
    )
    if start_tag is None:
        return "javascript"
    for attribute in start_tag.named_children:
        if attribute.type != "attribute":
            continue
        name = next(
            (child for child in attribute.named_children if child.type == "attribute_name"),
            None,
        )
        if _text(name, source) != "lang":
            continue
        value = next(
            (
                child
                for child in _walk(attribute)
                if child.type in {"attribute_value", "quoted_attribute_value"}
            ),
            None,
        )
        language = _strip_quotes(_text(value, source)) or _text(value, source)
        return "typescript" if language.lower() in {"ts", "tsx", "typescript"} else "javascript"
    return "javascript"


def _vue_event_targets(
    node: Any, source: bytes, parser: Any, shadowed: frozenset[str] = frozenset(),
) -> tuple[str, ...]:
    """Parse Vue's inline JavaScript without guessing names from literal text."""
    value = next(
        (
            child
            for child in _walk(node)
            if child.type in {"attribute_value", "quoted_attribute_value"}
        ),
        None,
    )
    expression = _text(value, source).strip()
    if value is not None and value.type == "quoted_attribute_value":
        expression = _strip_quotes(expression)
    expression = html.unescape(expression)
    if not expression:
        return ()
    # A handler may be an expression or several inline statements. Try both
    # syntactic contexts; malformed/unsupported code remains unresolved.
    for wrapped in (f"({expression}\n)", f"async () => {{\n{expression}\n}}"):
        expression_bytes = wrapped.encode("utf-8")
        tree = parser.parse(expression_bytes)
        if not tree.root_node.has_error:
            return template_event_targets(expression, shadowed)
    return ()


def _static_event_targets(node: Any, source: bytes) -> tuple[str, ...]:
    """Keep direct names and real calls; strings/comments are never handlers."""
    while node.type in {
        "program", "expression_statement", "jsx_expression", "parenthesized_expression",
    }:
        children = [child for child in node.named_children if child.type != "comment"]
        if len(children) != 1:
            break
        node = children[0]

    def static_name(candidate: Any | None) -> str:
        if candidate is None or candidate.type not in {
            "identifier", "member_expression",
        }:
            return ""
        name = _text(candidate, source).strip()
        return name if re.fullmatch(
            r"[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*", name
        ) else ""

    direct = static_name(node)
    if direct:
        return (direct,)
    # Reuse the callback parser so ``onClick={submitPayment.bind(this)}``
    # resolves to the underlying handler.  A non-this bind is intentionally
    # left unresolved instead of exposing the implementation method ``bind``.
    bound = _javascript_static_callback_name(node, source)
    if bound:
        return (bound,)
    targets: list[str] = []
    for descendant in _walk(node):
        target = ""
        if descendant.type == "call_expression":
            function = descendant.child_by_field_name("function")
            if function is not None and function.type in {
                "call_expression", "parenthesized_expression",
            }:
                # handler.bind(this)() invokes the returned callback. The
                # bind call on its own inside an arrow merely creates it.
                target = _javascript_static_callback_name(function, source)
            elif not (
                function is not None
                and function.type == "member_expression"
                and _text(function.child_by_field_name("property"), source) == "bind"
            ):
                target = static_name(function)
        elif descendant.type == "binary_expression":
            # Preserve explicit member selections such as ready && form.save.
            # Bare-name conditionals and computed dispatch remain unresolved.
            right = descendant.child_by_field_name("right")
            left = descendant.child_by_field_name("left")
            operator = ""
            if left is not None and right is not None:
                operator = source[
                    int(left.end_byte):int(right.start_byte)
                ].decode("utf-8").strip()
            if (
                operator in {"&&", "||", "??"}
                and right is not None
                and right.type == "member_expression"
            ):
                target = static_name(right)
        if target and target not in targets:
            targets.append(target)
    return tuple(targets)


def _unresolved_event_symbol(path: str, line: int, attribute: str = "event") -> str:
    """Return a stable non-symbol identity for a dynamic event boundary."""
    return f"event:{Path(path).as_posix()}:{line}:{attribute}:unresolved"


def _is_test_path(path: str) -> bool:
    return is_test_path(path)


def _is_test_definition(path: str, name: str) -> bool:
    """Recognize conventional named test entry points without marking helpers."""
    if not _is_test_path(path):
        return False
    normalized = str(name).strip().lower()
    return normalized.startswith("test_") or normalized in {"test", "it", "spec"}


def _unique_symbols(symbols: Iterable[SymbolRecord]) -> list[SymbolRecord]:
    seen: set[tuple[str, str, str, int]] = set()
    result: list[SymbolRecord] = []
    for symbol in symbols:
        key = (symbol.qualified_name, symbol.kind, symbol.file_path, symbol.start_line)
        if key not in seen:
            seen.add(key)
            result.append(symbol)
    return result


def _unique_edges(edges: Iterable[EdgeRecord]) -> list[EdgeRecord]:
    seen: set[tuple[str, str, str, str, int]] = set()
    result: list[EdgeRecord] = []
    for edge in edges:
        key = (
            edge.src_symbol,
            edge.dst_symbol,
            edge.edge_type,
            edge.file_path,
            edge.line,
        )
        if key not in seen:
            seen.add(key)
            result.append(edge)
    return result

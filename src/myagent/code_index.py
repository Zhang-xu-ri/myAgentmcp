from __future__ import annotations

import ast
import base64
from bisect import bisect_right
from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import html
from html.parser import HTMLParser
import json
import os
import posixpath
import re
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence


_DERIVED_PYTHON_CACHE_MAX_ENTRIES = 128
_DERIVED_PYTHON_CACHE_MAX_NODES = 200_000
_DERIVED_PYTHON_CACHE_MAX_CHARS = 4_000_000
_QUERY_ENDPOINT_CACHE_MAX = 32_768

from myagent.index_records import (
    CODE_INDEX_DERIVATION_VERSION,
    EdgeRecord,
    SymbolRecord,
)
from myagent.javascript_aliases import (
    bound_reference_edges,
    vue_options_api_method_bindings,
)
from myagent.javascript_paths import (
    JavaScriptPathAliases, is_alias_config, is_json_alias_config, using_javascript_paths,
)
from myagent.errors import PolicyError
from myagent.dependency_pages import (
    DEPENDENCY_PAGE_PROTOCOL, DEPENDENCY_PAGE_SIZE, decode_dependency_continuation,
    dependency_continuation, dependency_snapshot_digest,
)
from myagent.python_receivers import (
    constructor_receiver_calls, factory_receiver_calls, factory_return_proofs,
    nominal_constructor_classes,
    parameter_receiver_calls,
    receiver_subclass_mutations,
)
from myagent.python_lexical import PythonReferenceScopes, python_import_binding
from myagent.python_annotation_types import PythonStandardAnnotations
from myagent.patching import parse_unified_diff
from myagent.relationship_inference import (
    HTTP_METHODS,
    canonical_api_route,
    infer_access_relationship,
    infer_call_relationships,
    javascript_exported_http_client_prefixes,
    javascript_http_client_aliases,
    javascript_http_method_aliases,
    javascript_http_client_reexports,
    javascript_http_client_prefixes,
    javascript_imported_http_client_prefixes,
    javascript_import_targets,
    javascript_return_reexports,
    javascript_module_name,
    javascript_module_target,
    join_api_paths,
    normalize_api_path,
    route_from_call,
)
from myagent.nestjs_routes import has_nest_controller_decorator, nest_global_prefixes
from myagent.nestjs_modules import extract_nest_modules
from myagent.nestjs_di import extract_nest_injections
from myagent.nestjs_events import extract_nest_event_handlers
from myagent.storage import ensure_safe_storage_path
from myagent.router_mounts import express_router_mounts
from myagent.django_routes import django_url_routes
from myagent.tree_sitter_support import TreeSitterRuntime
from myagent.workspace import Workspace, decode_text
from myagent.python_collections import class_collection_fields, python_collection_effects
from myagent.path_classification import is_test_path
from myagent.affected_frontier import AffectedFrontier
from myagent.symbol_identity import canonical_symbol_candidates, is_source_scope_anchor, python_overload_provenance
from myagent.vue_templates import (
    VueSource, inline_event_handler_name, template_event_body, template_event_targets, vue_source,
)
from myagent.vue_options_api import collect_options_api_state, normalize_options_api_edges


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
_AMBIGUOUS_STANDARD_TYPE = "<ambiguous-standard-type>"
_MUTATED_STANDARD_TYPE = "<mutated-standard-type>"
# Stable builtin functions shared by supported Python versions. Their short
# spellings are external only after compiler scope analysis proves no binding.
_PYTHON_BUILTIN_FUNCTIONS = frozenset({
    "abs", "aiter", "all", "anext", "any", "ascii", "bin", "breakpoint",
    "callable", "chr", "compile", "delattr", "dir", "divmod", "enumerate",
    "eval", "exec", "filter", "format", "getattr", "globals", "hasattr",
    "hash", "hex", "id", "input", "isinstance", "issubclass", "iter", "len",
    "locals", "map", "max", "min", "next", "oct", "open", "ord", "pow",
    "print", "repr", "reversed", "round", "setattr", "sorted", "sum", "vars", "zip",
})
# A bare import such as ``from typing import cast`` names a top-level
# interpreter module.  Repository symbols whose qualified names merely end in
# ``.typing.cast`` are unrelated implementations and must not be treated as
# source-package aliases for that import.  Keep the set derived from the
# running interpreter so this remains correct across supported Python
# versions; typing_extensions is included because it is the standard typing
# companion used by many repositories despite being a third-party package.
_PYTHON_EXTERNAL_MODULE_ROOTS = frozenset(
    (*getattr(sys, "stdlib_module_names", ()), "typing_extensions")
)
_NORMALIZED_PUBLISH_METHODS = frozenset(
    item.replace("_", "").casefold() for item in _PUBLISH_METHODS
)
_COLLECTION_FIELD_METHODS = {
    "list": frozenset({
        "append", "extend", "insert", "pop", "remove", "clear", "reverse", "sort",
        "copy", "count", "index",
    }),
    "dict": frozenset({
        "update", "setdefault", "pop", "popitem", "clear", "copy", "get", "items", "keys", "values",
    }),
    "set": frozenset({
        "add", "update", "remove", "discard", "pop", "clear", "copy", "difference_update",
        "intersection_update", "symmetric_difference_update",
    }),
}

INDEX_CHECKPOINT_PROTOCOL = "myagent-code-index-checkpoint-v1"
CHANGED_SYMBOL_ATTRIBUTION_PROTOCOL = "myagent-changed-symbol-attribution-v1"
INDEX_CHECKPOINT_COMMIT_INTERVAL = 128
INDEX_CONTEXT_CHECKPOINT_COMMIT_INTERVAL = 16
INDEX_CHECKPOINT_REPLACE_RETRIES = 8
INDEX_CHECKPOINT_REPLACE_DELAY_SECONDS = 0.05


def _checkpoint_payload_digest(payload: dict[str, object]) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _candidate_paths_digest(paths: Iterable[str]) -> str:
    encoded = json.dumps(
        sorted(paths), ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_index_checkpoint(path: Path, payload: dict[str, object]) -> str:
    """Atomically persist an index queue checkpoint and return its digest."""

    path.parent.mkdir(parents=True, exist_ok=True)
    body = dict(payload)
    body["protocol"] = INDEX_CHECKPOINT_PROTOCOL
    body["digest"] = _checkpoint_payload_digest(
        {key: value for key, value in body.items() if key != "digest"}
    )
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(body, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    last_error: PermissionError | None = None
    for attempt in range(INDEX_CHECKPOINT_REPLACE_RETRIES):
        try:
            os.replace(temporary, path)
            break
        except PermissionError as exc:
            last_error = exc
            if attempt + 1 >= INDEX_CHECKPOINT_REPLACE_RETRIES:
                raise
            time.sleep(INDEX_CHECKPOINT_REPLACE_DELAY_SECONDS)
    if last_error is not None and temporary.exists():
        raise last_error
    return str(body["digest"])


def _load_index_checkpoint(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"unable to read index checkpoint: {path}") from exc
    if not isinstance(value, dict) or value.get("protocol") != INDEX_CHECKPOINT_PROTOCOL:
        raise ValueError("index checkpoint protocol is unsupported")
    digest = str(value.get("digest", "")).strip().lower()
    unsigned = {key: item for key, item in value.items() if key != "digest"}
    if digest != _checkpoint_payload_digest(unsigned):
        raise ValueError("index checkpoint digest does not match its contents")
    return value


def _javascript_context_payload(path: str, source: str) -> dict[str, object]:
    """Extract the cross-file facts needed before bounded indexing begins."""
    module = javascript_module_name(path)
    source_lines = source.splitlines()
    from myagent.vue_composable_states import collect_composable_state_returns

    return {
        "module": module,
        "returns": _javascript_fallback_return_bindings(
            source_lines,
            line_scopes=_heuristic_line_scopes(source_lines, module),
            module=module,
        ),
        "states": collect_composable_state_returns(path, source),
        "return_reexports": javascript_return_reexports(path, source),
        "http_clients": javascript_exported_http_client_prefixes(path, source),
        "http_client_reexports": javascript_http_client_reexports(path, source),
    }

# Keep this ordering explicit and versioned: continuation offsets are only
# meaningful when every page uses the same ordering strategy.
TASK_SLICE_RELATIONSHIP_ORDER_VERSION = "qualified-first-literal-files-v3"
INDEX_COVERAGE_SNAPSHOT_FIELDS = (
    "protocol",
    "status",
    "complete",
    "candidate_file_count",
    "selected_file_count",
    "analyzed_file_count",
    "deferred_file_count",
    "skipped_file_count",
    "budget_exhausted",
    "priority_paths_missing",
    "priority_paths_deferred",
    "completed_file_count",
    "remaining_file_count",
)
# Navigation ambiguity is audit context, not authoritative relationship
# evidence. Keep a bounded witness sample in model-facing packets while
# preserving the full count for coverage and diagnostics.
TASK_SLICE_NAVIGATION_SAMPLE_LIMIT = 64
_TASK_SLICE_EDGE_PRIORITY = {
    "API_CALLS": 0,
    "ROUTES_TO": 1,
    "READS_DB": 2,
    "WRITES_DB": 2,
    "READS_CACHE": 3,
    "WRITES_CACHE": 3,
    "INVALIDATES_CACHE": 3,
    "PUBLISHES": 4,
    "CONSUMES": 4,
    "BINDS_EVENT": 4,
    "UNRESOLVED_EVENT": 4,
    "UNRESOLVED_STATE": 6,
    "ASYNC_CALLS": 5,
    "WRITES_STATE": 6,
    "READS_STATE": 6,
    "CALLS": 7,
    "RAISES": 8,
    "HANDLES": 8,
    "TESTS": 9,
    "IMPLEMENTS": 10,
    "OVERRIDES": 10,
    "INHERITS": 10,
    "REFERENCES": 11,
    "DEPENDS_ON": 11,
    "IMPORTS": 12,
    # A package boundary must be crossed before the package's broad ownership
    # fan-out consumes the bounded task-slice budget.
    "PACKAGE_CONTAINS": 13,
    "DEFINES": 13,
}

_QUERY_DESTINATION_MAX_ROWS = 500_000
_QUERY_DESTINATION_MAX_BYTES = 64 * 1024 * 1024
_QUERY_DESTINATION_PREP_SECONDS = 4.0


def _relationship_order_clause(prioritize: bool) -> str:
    if not prioritize:
        return (
            "CASE WHEN edge_type = 'DEFINES' THEN 1 ELSE 0 END, "
            "confidence DESC, file_path, line, id"
        )
    cases = " ".join(
        f"WHEN '{edge_type}' THEN {priority}"
        for edge_type, priority in _TASK_SLICE_EDGE_PRIORITY.items()
    )
    return (
        f"CASE edge_type {cases} ELSE 99 END, "
        "confidence DESC, file_path, line, id"
    )


def _encode_task_slice_edge_key(value: int | tuple[object, ...]) -> list[object]:
    if isinstance(value, int):
        return ["id", value]
    return ["tuple", list(value)]


def _decode_task_slice_edge_key(value: object) -> int | tuple[object, ...]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("invalid task slice edge key")
    if value[0] == "id" and isinstance(value[1], int):
        return value[1]
    if value[0] == "tuple" and isinstance(value[1], list):
        return tuple(value[1])
    raise ValueError("invalid task slice edge key")


def _encode_task_slice_continuation(state: dict[str, object]) -> str:
    payload = json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    envelope = {"protocol": "task-slice-continuation-v3", "digest": digest, "state": state}
    raw = json.dumps(envelope, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _decode_task_slice_continuation(token: str) -> dict[str, object]:
    try:
        padded = str(token) + "=" * (-len(str(token)) % 4)
        envelope = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        if envelope.get("protocol") != "task-slice-continuation-v3":
            raise ValueError
        state = envelope.get("state")
        if not isinstance(state, dict):
            raise ValueError
        payload = json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if envelope.get("digest") != hashlib.sha256(payload.encode("utf-8")).hexdigest():
            raise ValueError
        required = {
            "index_fingerprint", "anchors", "max_depth", "max_edges", "direction",
            "follow_runtime_flows", "relationship_order", "page_index", "queue", "cursor", "seen_symbols",
            "seen_nodes", "seen_edges", "ambiguous_anchors", "ambiguous_endpoints",
            "unresolved_endpoints", "exception_hub_cache", "relationship_hub_cache",
            "relationship_offsets", "pending_nodes",
        }
        if not required <= set(state):
            raise ValueError
        return state
    except (ValueError, TypeError, KeyError, json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError("invalid task slice continuation token") from exc
_CONSUME_METHODS = {
    "add_listener",
    "consume",
    "listen",
    "on",
    "register_handler",
    "subscribe",
}
_PYTHON_EVENT_HANDLER_ARGUMENTS = {
    "add_listener": (1,),
    "listen": (1,),
    "on": (1,),
    "register_handler": (1,),
    "subscribe": (1,),
}
_PYTHON_EVENT_HANDLER_KEYWORDS = frozenset(
    {"callback", "handler", "listener", "on_message_callback"}
)
_PYTHON_ASYNC_CALLBACK_ARGUMENTS = {
    "add_callback": (0,),
    "add_done_callback": (0,),
    "apply_async": (0,),
    "call_at": (1,),
    "call_later": (1,),
    "call_soon": (0,),
    "call_soon_threadsafe": (0,),
    "create_task": (0,),
    "map": (0,),
    "map_async": (0,),
    "process": (1,),
    "run_in_executor": (1,),
    "starmap_async": (0,),
    "submit": (0,),
    "thread": (1,),
    "timer": (1,),
    "to_thread": (0,),
}
_PYTHON_ASYNC_CALLBACK_KEYWORDS = {
    "apply_async": ("func", "callback", "error_callback"),
    "map": ("fn", "func"),
    "map_async": ("func", "callback", "error_callback"),
    "process": ("target",),
    "starmap_async": ("func", "callback", "error_callback"),
    "submit": ("fn",),
    "thread": ("target",),
    "timer": ("function",),
    "to_thread": ("func",),
}
_PYTHON_SCHEDULER_RECEIVER_NAMES = frozenset(
    {
        "asyncio",
        "concurrent",
        "event_loop",
        "executor",
        "executor_pool",
        "futures",
        "fut",
        "future",
        "handle",
        "loop",
        "multiprocessing",
        "pool",
        "process_pool",
        "scheduler",
        "task",
        "task_group",
        "tasks",
        "thread_pool",
        "threading",
    }
)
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

_SYMBOL_QUERY_STOPWORDS = {
    "add", "bug", "change", "check", "create", "debug", "error", "feature",
    "fix", "implement", "investigate", "issue", "method", "please", "remove",
    "repair", "show", "trace", "update", "verify", "what", "where", "which",
    "preserve", "report", "describe", "explain",
    "修复", "修改", "检查", "实现", "调查", "问题", "跟踪", "验证", "删除", "新增",
}

_SEMANTIC_QUERY_STOPWORDS = _SYMBOL_QUERY_STOPWORDS | {
    "about", "across", "after", "also", "and", "before", "both", "but",
    "can", "cause", "compare", "first", "for", "from", "identify", "into",
    "only", "root", "second", "subsequent", "that", "the", "then", "this",
    "with", "when",
    # These names are common state/parameter labels.  A single occurrence
    # should not create a semantic navigation candidate merely because the
    # name also appears in a changed file path.
    "data", "item", "object", "result", "service", "state", "status", "value",
}


INDEX_SCHEMA = """
CREATE TABLE IF NOT EXISTS code_files (
    path TEXT PRIMARY KEY,
    file_hash TEXT NOT NULL,
    mtime_ns INTEGER NOT NULL,
    size INTEGER NOT NULL,
    language TEXT NOT NULL,
    analyzer TEXT NOT NULL,
    index_version TEXT NOT NULL DEFAULT '',
    indexed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS code_symbols (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    qualified_name TEXT NOT NULL,
    kind TEXT NOT NULL,
    file_path TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    file_hash TEXT NOT NULL,
    confidence REAL NOT NULL,
    provenance TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_code_symbols_name ON code_symbols(name);
CREATE INDEX IF NOT EXISTS idx_code_symbols_qualified ON code_symbols(qualified_name);
CREATE INDEX IF NOT EXISTS idx_code_symbols_file ON code_symbols(file_path);
-- Only module suffix lookups need this index. A global kind-leading index
-- makes SQLite choose a broad class/trait scan over exact name indexes during
-- inheritance derivation in large Rust repositories.
DROP INDEX IF EXISTS idx_code_symbols_kind_qualified;
CREATE INDEX IF NOT EXISTS idx_code_symbols_module_qualified ON code_symbols(qualified_name) WHERE kind = 'module';

CREATE TABLE IF NOT EXISTS code_edges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    src_symbol TEXT NOT NULL,
    dst_symbol TEXT NOT NULL,
    edge_type TEXT NOT NULL,
    file_path TEXT NOT NULL,
    line INTEGER NOT NULL,
    file_hash TEXT NOT NULL,
    confidence REAL NOT NULL,
    provenance TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_code_edges_dst ON code_edges(dst_symbol, edge_type);
CREATE INDEX IF NOT EXISTS idx_code_edges_src ON code_edges(src_symbol, edge_type);
-- SQLite's default LIKE uses ASCII NOCASE, so the binary src index cannot
-- bound descendant-prefix searches. Keep exact equality on the binary index
-- and let the OR query combine it with this compatible LIKE range index.
CREATE INDEX IF NOT EXISTS idx_code_edges_src_nocase ON code_edges(src_symbol COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS idx_code_edges_file ON code_edges(file_path);
-- File-local import and constructor proofs are frequent during test recall.
-- Keep their lookup bounded by file/type/line rather than a broad source hub.
CREATE INDEX IF NOT EXISTS idx_code_edges_file_type_line ON code_edges(file_path, edge_type, line);
CREATE INDEX IF NOT EXISTS idx_code_edges_test_file_dst_line ON code_edges(file_path, dst_symbol, line) WHERE edge_type = 'TESTS';

CREATE TABLE IF NOT EXISTS code_python_route_declarations (
    file_path TEXT NOT NULL,
    file_hash TEXT NOT NULL,
    line INTEGER NOT NULL,
    route TEXT NOT NULL,
    handler TEXT NOT NULL,
    confidence REAL NOT NULL,
    provenance TEXT NOT NULL,
    PRIMARY KEY (file_path, line, route, handler)
);

CREATE TABLE IF NOT EXISTS code_index_diagnostics (
    path TEXT PRIMARY KEY,
    file_hash TEXT NOT NULL,
    language TEXT NOT NULL,
    phase TEXT NOT NULL,
    error_type TEXT NOT NULL,
    message TEXT NOT NULL,
    analyzer TEXT NOT NULL,
    recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_code_index_diagnostics_hash
    ON code_index_diagnostics(file_hash);

CREATE TABLE IF NOT EXISTS code_index_context (
    context_key TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    file_path TEXT NOT NULL,
    payload TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL,
    PRIMARY KEY (context_key, ordinal)
);

CREATE TABLE IF NOT EXISTS code_file_context_cache (
    file_path TEXT PRIMARY KEY,
    input_digest TEXT NOT NULL,
    payload TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS code_index_coverage (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    protocol TEXT NOT NULL,
    status TEXT NOT NULL,
    complete INTEGER NOT NULL,
    candidate_file_count INTEGER NOT NULL,
    selected_file_count INTEGER NOT NULL,
    analyzed_file_count INTEGER NOT NULL,
    deferred_file_count INTEGER NOT NULL,
    skipped_file_count INTEGER NOT NULL,
    max_files INTEGER,
    budget_exhausted INTEGER NOT NULL DEFAULT 0,
    selection_strategy TEXT NOT NULL,
    priority_paths TEXT NOT NULL,
    priority_paths_missing TEXT NOT NULL,
    priority_paths_deferred TEXT NOT NULL,
    deferred_file_sample TEXT NOT NULL,
    resumable INTEGER NOT NULL DEFAULT 0,
    resumed INTEGER NOT NULL DEFAULT 0,
    snapshot_id TEXT NOT NULL DEFAULT '',
    completed_file_count INTEGER NOT NULL DEFAULT 0,
    remaining_file_count INTEGER NOT NULL DEFAULT 0,
    checkpoint_path TEXT NOT NULL DEFAULT '',
    checkpoint_digest TEXT NOT NULL DEFAULT '',
    refreshed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


class CodeIndex:
    EXTENSIONS = {
        ".py": "python",
        ".js": "javascript",
        ".jsx": "javascript",
        ".ts": "typescript",
        ".tsx": "typescript",
        ".mjs": "javascript",
        ".cjs": "javascript",
        ".mts": "typescript",
        ".cts": "typescript",
        ".vue": "vue",
        ".java": "java",
        ".cs": "csharp",
        # Polyglot bounded fallback coverage. These languages intentionally
        # use the conservative heuristic analyzer until a grammar-specific
        # analyzer is available; indexing a useful module/definition/call
        # skeleton is better than silently ignoring the file altogether.
        ".rb": "ruby",
        ".rake": "ruby",
        ".php": "php",
        ".php3": "php",
        ".php4": "php",
        ".php5": "php",
        ".phtml": "php",
        ".kt": "kotlin",
        ".kts": "kotlin",
        ".swift": "swift",
        ".scala": "scala",
        ".sc": "scala",
        ".dart": "dart",
        ".lua": "lua",
        ".sh": "shell",
        ".bash": "shell",
        ".zsh": "shell",
        ".fish": "shell",
        ".sql": "sql",
        ".ex": "elixir",
        ".exs": "elixir",
        ".erl": "erlang",
        ".hrl": "erlang",
        ".jl": "julia",
        ".r": "r",
        ".pl": "perl",
        ".pm": "perl",
        ".groovy": "groovy",
        ".gvy": "groovy",
        ".m": "objective-c",
        ".mm": "objective-cpp",
        ".fs": "fsharp",
        ".fsx": "fsharp",
        ".vb": "visual-basic",
        ".pas": "pascal",
        ".pp": "pascal",
        ".asm": "assembly",
        ".s": "assembly",
        ".svelte": "svelte",
        ".html": "html",
        ".htm": "html",
        ".css": "css",
        ".scss": "css",
        ".less": "css",
        # Conservative systems-language indexing is intentionally syntax-only.
        # It gives unfamiliar-repository tasks real anchors without claiming
        # compiler-level name resolution for macros, generics, or dynamic dispatch.
        ".rs": "rust",
        ".go": "go",
        ".c": "c",
        ".h": "c",
        ".cc": "cpp",
        ".cp": "cpp",
        ".cpp": "cpp",
        ".cxx": "cpp",
        ".hh": "cpp",
        ".hpp": "cpp",
        ".hxx": "cpp",
        ".json": "package-json",
    }
    IGNORED_DIRECTORIES = {
        ".agent",
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".tox",
        ".venv",
        "__pycache__",
        "build",
        "dist",
        "node_modules",
        "release-assets",
        "release-check",
        # Repository-local build/test artifacts are intentionally kept under
        # ``work`` by this project. Indexing them creates duplicate symbols
        # from prior install and benchmark runs and makes task anchors
        # ambiguous.
        "work",
        "target",
        "venv",
    }

    def __init__(
        self,
        database_path: str | Path,
        workspace: Workspace,
        max_file_bytes: int,
        *,
        tree_sitter_cache: str | Path | None = None,
        allow_external_storage: bool = False,
    ) -> None:
        self.database_path = Path(database_path)
        self.workspace = workspace
        self.max_file_bytes = max_file_bytes
        cache_path = Path(tree_sitter_cache or (self.workspace.root / ".agent" / "index" / "tree-sitter"))
        ensure_safe_storage_path(
            self.database_path,
            self.workspace.root,
            self.database_path.parent,
            allow_external=allow_external_storage,
        )
        if allow_external_storage:
            ensure_safe_storage_path(
                cache_path / ".cache-marker",
                self.workspace.root,
                cache_path.parent,
                allow_external=True,
            )
        self.tree_sitter = TreeSitterRuntime(cache_path)
        self.language_analyzer = LanguageAnalyzer(tree_sitter=self.tree_sitter)
        self._python_import_cache: dict[
            str, tuple[str | None, dict[str, str]]
        ] = {}
        self._javascript_import_cache: dict[
            str, tuple[str | None, dict[str, str]]
        ] = {}
        self._javascript_path_aliases: JavaScriptPathAliases | None = None
        self._qualified_symbol_cache: dict[str, tuple[sqlite3.Row, ...]] | None = None
        self._qualified_symbol_cache_rows = 0
        self._query_python_imports: dict[str, dict[str, str]] | None = None
        self._query_javascript_imports: dict[str, dict[str, str]] | None = None
        self._query_symbols: OrderedDict[tuple[str, int], list[dict[str, object]]] | None = None
        self._query_relationship_ids: dict[tuple[str, str, bool], tuple[tuple[int, ...], bool]] | None = None
        self._query_relationship_id_count = 0
        self._query_relationship_destinations: dict[str, object] | None = None
        self._query_python_endpoints: dict[tuple[str, str, str], list[dict[str, object]] | None] | None = None
        self._query_python_import_targets: dict[tuple[str, str], tuple[str, ...]] | None = None
        self._query_python_mapped_targets: dict[str, tuple[dict[str, object], ...]] | None = None
        self._query_python_mapped_target_rows = 0
        self._query_callable_symbols: dict[str, bool] | None = None
        self._connection = sqlite3.connect(self.database_path)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA busy_timeout = 5000")
        # Code-index writes can be much larger than ordinary task events. Keep
        # their shared WAL bounded even when this connection performs the
        # refresh while the task store is open.
        self._connection.execute("PRAGMA journal_mode = WAL")
        self._connection.execute("PRAGMA wal_autocheckpoint = 1000")
        self._connection.execute("PRAGMA journal_size_limit = 67108864")
        self._connection.executescript(INDEX_SCHEMA)
        self._migrate_schema()
        self._connection.commit()

    def close(self) -> None:
        self._connection.close()

    def _migrate_schema(self) -> None:
        columns = {
            str(row["name"])
            for row in self._connection.execute("PRAGMA table_info(code_files)")
        }
        if "index_version" not in columns:
            self._connection.execute(
                "ALTER TABLE code_files ADD COLUMN index_version TEXT NOT NULL DEFAULT ''"
            )
        coverage_columns = {
            str(row["name"])
            for row in self._connection.execute("PRAGMA table_info(code_index_coverage)")
        }
        if coverage_columns and "budget_exhausted" not in coverage_columns:
            self._connection.execute(
                "ALTER TABLE code_index_coverage ADD COLUMN budget_exhausted INTEGER NOT NULL DEFAULT 0"
            )
        for column, definition in (
            ("resumable", "INTEGER NOT NULL DEFAULT 0"),
            ("resumed", "INTEGER NOT NULL DEFAULT 0"),
            ("snapshot_id", "TEXT NOT NULL DEFAULT ''"),
            ("completed_file_count", "INTEGER NOT NULL DEFAULT 0"),
            ("remaining_file_count", "INTEGER NOT NULL DEFAULT 0"),
            ("checkpoint_path", "TEXT NOT NULL DEFAULT ''"),
            ("checkpoint_digest", "TEXT NOT NULL DEFAULT ''"),
        ):
            if coverage_columns and column not in coverage_columns:
                self._connection.execute(
                    f"ALTER TABLE code_index_coverage ADD COLUMN {column} {definition}"
                )

    def index_diagnostics(
        self, paths: Sequence[str] = ()
    ) -> list[dict[str, object]]:
        """Return explicit per-file analysis failures, optionally path-scoped."""

        normalized = sorted(
            {
                str(path).replace("\\", "/").strip()
                for path in paths
                if str(path).strip()
            }
        )
        if normalized:
            placeholders = ",".join("?" for _ in normalized)
            rows = self._connection.execute(
                "SELECT path, file_hash, language, phase, error_type, message, "
                "analyzer, recorded_at FROM code_index_diagnostics "
                f"WHERE path IN ({placeholders}) ORDER BY path",
                normalized,
            ).fetchall()
        else:
            rows = self._connection.execute(
                "SELECT path, file_hash, language, phase, error_type, message, "
                "analyzer, recorded_at FROM code_index_diagnostics ORDER BY path"
            ).fetchall()
        return [dict(row) for row in rows]

    def language_summary(self) -> dict[str, object]:
        """Return the indexed language/analyzer distribution and diagnostics.

        This metadata helps clients calibrate evidence. It never upgrades a
        heuristic analyzer into a compiler-backed one.
        """

        rows = self._connection.execute(
            "SELECT language, analyzer, COUNT(*) AS files "
            "FROM code_files GROUP BY language, analyzer "
            "ORDER BY language, analyzer"
        ).fetchall()
        languages: dict[str, dict[str, object]] = {}
        for row in rows:
            language = str(row["language"])
            entry = languages.setdefault(language, {"files": 0, "analyzers": {}})
            files = int(row["files"])
            entry["files"] = int(entry["files"]) + files
            analyzers = entry["analyzers"]
            assert isinstance(analyzers, dict)
            analyzers[str(row["analyzer"])] = files
        diagnostic_count = int(
            self._connection.execute(
                "SELECT COUNT(*) AS count FROM code_index_diagnostics"
            ).fetchone()["count"]
        )
        diagnostic_rows = self._connection.execute(
            "SELECT path, file_hash, language, phase, error_type, message, "
            "analyzer, recorded_at FROM code_index_diagnostics "
            "ORDER BY path LIMIT 32"
        ).fetchall()
        return {
            "languages": languages,
            "diagnostic_count": diagnostic_count,
            "diagnostics_sample": [dict(row) for row in diagnostic_rows],
        }

    def index_coverage(self) -> dict[str, object]:
        """Return the latest explicit index coverage contract.

        A bounded refresh is useful for large repositories only when callers
        can distinguish a complete index from a deliberately partial one.
        The record is persisted with the index so a later task-slice query
        cannot silently forget how the current graph was produced.
        """

        row = self._connection.execute(
            "SELECT protocol, status, complete, candidate_file_count, "
            "selected_file_count, analyzed_file_count, deferred_file_count, "
            "skipped_file_count, max_files, selection_strategy, priority_paths, "
            "budget_exhausted, priority_paths_missing, priority_paths_deferred, deferred_file_sample, "
            "resumable, resumed, snapshot_id, completed_file_count, remaining_file_count, "
            "checkpoint_path, checkpoint_digest, refreshed_at FROM code_index_coverage WHERE id = 1"
        ).fetchone()
        if row is None:
            return {
                "protocol": "myagent-code-index-coverage-v1",
                "status": "not_run",
                "complete": False,
                "candidate_file_count": 0,
                "selected_file_count": 0,
                "analyzed_file_count": 0,
                "deferred_file_count": 0,
                "skipped_file_count": 0,
                "max_files": None,
                "budget_exhausted": False,
                "selection_strategy": "uninitialized",
                "priority_paths": [],
                "priority_paths_missing": [],
                "priority_paths_deferred": [],
                "deferred_file_sample": [],
                "resumable": False,
                "resumed": False,
                "snapshot_id": "",
                "completed_file_count": 0,
                "remaining_file_count": 0,
                "checkpoint_path": "",
                "checkpoint_digest": "",
                "refreshed_at": "",
            }

        def decode_list(value: object) -> list[str]:
            try:
                parsed = json.loads(str(value))
            except (TypeError, json.JSONDecodeError):
                return []
            if not isinstance(parsed, list):
                return []
            return [str(item) for item in parsed if str(item).strip()]

        return {
            "protocol": str(row["protocol"]),
            "status": str(row["status"]),
            "complete": bool(row["complete"]),
            "candidate_file_count": int(row["candidate_file_count"]),
            "selected_file_count": int(row["selected_file_count"]),
            "analyzed_file_count": int(row["analyzed_file_count"]),
            "deferred_file_count": int(row["deferred_file_count"]),
            "skipped_file_count": int(row["skipped_file_count"]),
            "max_files": (
                int(row["max_files"]) if row["max_files"] is not None else None
            ),
            "budget_exhausted": bool(row["budget_exhausted"]),
            "selection_strategy": str(row["selection_strategy"]),
            "priority_paths": decode_list(row["priority_paths"]),
            "priority_paths_missing": decode_list(row["priority_paths_missing"]),
            "priority_paths_deferred": decode_list(row["priority_paths_deferred"]),
            "deferred_file_sample": decode_list(row["deferred_file_sample"]),
            "resumable": bool(row["resumable"]),
            "resumed": bool(row["resumed"]),
            "snapshot_id": str(row["snapshot_id"]),
            "completed_file_count": int(row["completed_file_count"]),
            "remaining_file_count": int(row["remaining_file_count"]),
            "checkpoint_path": str(row["checkpoint_path"]),
            "checkpoint_digest": str(row["checkpoint_digest"]),
            "refreshed_at": str(row["refreshed_at"]),
        }

    def _store_index_coverage(self, coverage: dict[str, object]) -> None:
        list_fields = (
            "priority_paths",
            "priority_paths_missing",
            "priority_paths_deferred",
            "deferred_file_sample",
        )
        serialized = {
            field: json.dumps(
                coverage.get(field, []), ensure_ascii=False, separators=(",", ":")
            )
            for field in list_fields
        }
        self._connection.execute(
            "INSERT INTO code_index_coverage ("
            "id, protocol, status, complete, candidate_file_count, "
            "selected_file_count, analyzed_file_count, deferred_file_count, "
            "skipped_file_count, max_files, budget_exhausted, selection_strategy, "
            "priority_paths, priority_paths_missing, priority_paths_deferred, "
            "deferred_file_sample, resumable, resumed, snapshot_id, "
            "completed_file_count, remaining_file_count, checkpoint_path, checkpoint_digest"
            ") VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET protocol=excluded.protocol, "
            "status=excluded.status, complete=excluded.complete, "
            "candidate_file_count=excluded.candidate_file_count, "
            "selected_file_count=excluded.selected_file_count, "
            "analyzed_file_count=excluded.analyzed_file_count, "
            "deferred_file_count=excluded.deferred_file_count, "
            "skipped_file_count=excluded.skipped_file_count, "
            "max_files=excluded.max_files, "
            "budget_exhausted=excluded.budget_exhausted, "
            "selection_strategy=excluded.selection_strategy, "
            "priority_paths=excluded.priority_paths, "
            "priority_paths_missing=excluded.priority_paths_missing, "
            "priority_paths_deferred=excluded.priority_paths_deferred, "
            "deferred_file_sample=excluded.deferred_file_sample, "
            "resumable=excluded.resumable, resumed=excluded.resumed, "
            "snapshot_id=excluded.snapshot_id, "
            "completed_file_count=excluded.completed_file_count, "
            "remaining_file_count=excluded.remaining_file_count, "
            "checkpoint_path=excluded.checkpoint_path, "
            "checkpoint_digest=excluded.checkpoint_digest, "
            "refreshed_at=CURRENT_TIMESTAMP",
            (
                "myagent-code-index-coverage-v1",
                str(coverage.get("status", "incomplete")),
                1 if coverage.get("complete") is True else 0,
                int(coverage.get("candidate_file_count", 0) or 0),
                int(coverage.get("selected_file_count", 0) or 0),
                int(coverage.get("analyzed_file_count", 0) or 0),
                int(coverage.get("deferred_file_count", 0) or 0),
                int(coverage.get("skipped_file_count", 0) or 0),
                coverage.get("max_files"),
                1 if coverage.get("budget_exhausted") is True else 0,
                str(coverage.get("selection_strategy", "priority-then-path-v1")),
                serialized["priority_paths"],
                serialized["priority_paths_missing"],
                serialized["priority_paths_deferred"],
                serialized["deferred_file_sample"],
                1 if coverage.get("resumable") is True else 0,
                1 if coverage.get("resumed") is True else 0,
                str(coverage.get("snapshot_id", "")),
                int(coverage.get("completed_file_count", 0) or 0),
                int(coverage.get("remaining_file_count", 0) or 0),
                str(coverage.get("checkpoint_path", "")),
                str(coverage.get("checkpoint_digest", "")),
            ),
        )

    def _clear_index_diagnostic(self, path: str) -> None:
        self._connection.execute(
            "DELETE FROM code_index_diagnostics WHERE path = ?", (path,)
        )

    def _record_index_diagnostic(
        self,
        *,
        path: str,
        file_hash: str,
        language: str,
        phase: str,
        error: Exception,
        analyzer: str,
    ) -> None:
        message = str(error).strip() or error.__class__.__name__
        # Keep persisted diagnostics bounded and deterministic enough for
        # review artifacts while retaining the exception class separately.
        message = message[:2000]
        self._connection.execute(
            "INSERT INTO code_index_diagnostics "
            "(path, file_hash, language, phase, error_type, message, analyzer) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(path) DO UPDATE SET file_hash=excluded.file_hash, "
            "language=excluded.language, phase=excluded.phase, "
            "error_type=excluded.error_type, message=excluded.message, "
            "analyzer=excluded.analyzer, recorded_at=CURRENT_TIMESTAMP",
            (
                path,
                file_hash,
                language,
                phase,
                error.__class__.__name__,
                message,
                analyzer,
            ),
        )

    def refresh(
        self,
        *,
        max_files: int | None = None,
        priority_paths: Sequence[str] = (),
        checkpoint_path: str | Path | None = None,
        snapshot_id: str | None = None,
    ) -> dict[str, object]:
        """Refresh source and configuration bindings in one repository context."""
        paths = self._iter_indexable_workspace_paths()
        self._javascript_path_aliases = JavaScriptPathAliases(
            self.workspace, paths, self.max_file_bytes, workspace_discovered=True
        )
        with using_javascript_paths(self._javascript_path_aliases):
            return self._refresh(
                source_paths=paths, max_files=max_files, priority_paths=priority_paths,
                checkpoint_path=checkpoint_path, snapshot_id=snapshot_id,
            )

    def _refresh(
        self,
        *,
        source_paths: Sequence[str],
        max_files: int | None = None,
        priority_paths: Sequence[str] = (),
        checkpoint_path: str | Path | None = None,
        snapshot_id: str | None = None,
    ) -> dict[str, object]:
        """Refresh the index with an explicit, auditable file-selection policy.

        ``max_files`` is intentionally opt-in.  When supplied, task-relevant
        ``priority_paths`` are always selected before the stable path-order
        remainder.  Deferred files are removed from the persisted graph and
        the resulting incomplete coverage contract is exposed to every
        task-slice consumer; callers must not treat a partial index as a
        complete understanding of the repository.

        When ``checkpoint_path`` is supplied, bounded refreshes become
        resumable. The checkpoint binds the candidate file set, priority paths,
        and caller-provided ``snapshot_id``. Reusing it against a different
        source snapshot fails closed; completed files remain in the SQLite index
        and the next run selects only the remaining queue.
        """

        if max_files is not None:
            if isinstance(max_files, bool) or not isinstance(max_files, int) or max_files < 1:
                raise ValueError("max_files must be a positive integer or None")
        checkpoint = Path(checkpoint_path).resolve() if checkpoint_path is not None else None
        if checkpoint is not None and not str(snapshot_id or "").strip():
            raise ValueError("snapshot_id is required when checkpoint_path is supplied")
        self._python_import_cache.clear()
        self._javascript_import_cache.clear()
        # Keep the facade in sync with the public runtime attribute.  Tests and
        # callers may replace ``tree_sitter`` after construction when a parser
        # cache becomes available.
        self.language_analyzer.tree_sitter = self.tree_sitter
        supported = [
            path
            for path in source_paths
            if Path(path).suffix.lower() in self.EXTENSIONS
            and (
                Path(path).suffix.lower() != ".json"
                or Path(path).name.casefold() == "package.json"
                or self._is_javascript_config(path)
            )
            and self._is_indexable(path)
        ]
        normalized_priority = sorted(
            {
                str(path).replace("\\", "/").strip("/")
                for path in priority_paths
                if str(path).strip()
            }
        )
        supported_set = set(supported)
        candidate_path_digest = _candidate_paths_digest(supported_set)
        # Accept both an exact source file and a repository-relative directory
        # prefix. Keep the original tokens in coverage/checkpoints while using
        # the expanded set for deterministic selection and deferred accounting.
        priority_path_set: set[str] = set()
        priority_paths_missing: list[str] = []
        for priority in normalized_priority:
            matches = {
                path
                for path in supported_set
                if path == priority or path.startswith(priority.rstrip("/") + "/")
            }
            if not matches:
                priority_paths_missing.append(priority)
            priority_path_set.update(matches)
        prioritized_supported = [
            path for path in supported if path in priority_path_set
        ]
        resumable = checkpoint is not None
        resumed = False
        completed_paths: set[str] = set()
        derived_edges_pending = False
        if resumable:
            assert checkpoint is not None
            if checkpoint.exists():
                state = _load_index_checkpoint(checkpoint)
                if state.get("derivation_version") != CODE_INDEX_DERIVATION_VERSION:
                    raise ValueError(
                        "index checkpoint derivation_version does not match this analyzer; "
                        "rebuild in a new checkpoint directory"
                    )
                if str(state.get("snapshot_id", "")) != str(snapshot_id):
                    raise ValueError("index checkpoint snapshot_id does not match the source snapshot")
                checkpoint_candidate_paths = state.get("candidate_paths")
                checkpoint_candidate_digest = state.get("candidate_path_digest")
                if (
                    checkpoint_candidate_paths is not None
                    and checkpoint_candidate_paths != sorted(supported_set)
                ) or (
                    checkpoint_candidate_digest is not None
                    and checkpoint_candidate_digest != candidate_path_digest
                ) or (
                    checkpoint_candidate_paths is None
                    and checkpoint_candidate_digest != candidate_path_digest
                ):
                    raise ValueError("index checkpoint candidate file set does not match the source snapshot")
                if state.get("priority_paths") != normalized_priority:
                    raise ValueError("index checkpoint priority paths do not match the task")
                if state.get("path_alias_digest", "") != self._javascript_path_aliases.digest:
                    raise ValueError("index checkpoint path alias configuration changed; rebuild in a new checkpoint directory")
                raw_completed = state.get("completed_paths")
                if not isinstance(raw_completed, list) or any(
                    not isinstance(path, str) for path in raw_completed
                ):
                    raise ValueError("index checkpoint completed_paths is invalid")
                completed_paths = {str(path) for path in raw_completed}
                if not completed_paths <= supported_set:
                    raise ValueError("index checkpoint contains paths outside the source snapshot")
                derived_edges_pending = state.get("derived_edges_pending") is True
                resumed = True
            pending_paths = sorted(supported_set - completed_paths)
            pending_priority = [path for path in prioritized_supported if path in set(pending_paths)]
            if max_files is None:
                selected_paths = pending_paths
            else:
                remainder = [path for path in pending_paths if path not in set(pending_priority)]
                # A task-relevant path is never silently sacrificed to satisfy
                # a budget. If priorities exceed the budget, select all of
                # them and keep the queue explicitly incomplete.
                selected_paths = pending_priority + remainder[
                    : max(0, max_files - len(pending_priority))
                ]
            selected_set = set(selected_paths)
            deferred_paths = sorted(set(pending_paths) - selected_set)
        else:
            if max_files is None:
                selected_paths = list(supported)
            else:
                remainder = [path for path in supported if path not in set(normalized_priority)]
                # A task-relevant path is never silently sacrificed to satisfy a
                # budget.  If there are more priority paths than the budget, the
                # explicit coverage record reports the overrun and selects all of
                # them so the task slice is not biased by an arbitrary cutoff.
                selected_paths = prioritized_supported + remainder[
                    : max(0, max_files - len(prioritized_supported))
                ]
            selected_set = set(selected_paths)
            deferred_paths = sorted(supported_set - selected_set)
        budget_exhausted = bool(
            max_files is not None
            and (
                (len(prioritized_supported) > max_files and not resumable)
                or bool(deferred_paths)
            )
        )

        known = {
            row["path"]: row
            for row in self._connection.execute(
                "SELECT path, file_hash, mtime_ns, size, language, analyzer, "
                "index_version FROM code_files"
            )
        }
        if resumable:
            # A checkpoint owns the queue. Keep completed files and remove only
            # files that disappeared from the validated source snapshot.
            if resumed:
                missing_indexed = completed_paths - set(known)
                if missing_indexed:
                    raise ValueError(
                        "index checkpoint is ahead of its SQLite index: "
                        + ", ".join(sorted(missing_indexed)[:5])
                    )
                stale_indexed = {
                    path for path in completed_paths
                    if known[path]["index_version"] != CODE_INDEX_DERIVATION_VERSION
                    and not str(known[path]["index_version"]).startswith(
                        CODE_INDEX_DERIVATION_VERSION + ":"
                    )
                }
                if stale_indexed:
                    raise ValueError(
                        "index checkpoint contains outdated SQLite derivations; "
                        "rebuild in a new checkpoint directory: "
                        + ", ".join(sorted(stale_indexed)[:5])
                    )
            for rel in sorted(set(known) - supported_set):
                self._connection.execute("DELETE FROM code_symbols WHERE file_path = ?", (rel,))
                self._connection.execute("DELETE FROM code_edges WHERE file_path = ?", (rel,))
                self._connection.execute("DELETE FROM code_files WHERE path = ?", (rel,))
                self._clear_index_diagnostic(rel)
        else:
            # Never leave stale symbols from a previous full refresh visible
            # when a bounded refresh intentionally omits a file.
            for rel in deferred_paths:
                self._connection.execute("DELETE FROM code_symbols WHERE file_path = ?", (rel,))
                self._connection.execute("DELETE FROM code_edges WHERE file_path = ?", (rel,))
                self._connection.execute("DELETE FROM code_files WHERE path = ?", (rel,))
                self._clear_index_diagnostic(rel)

        exported_http_clients: dict[str, str] = {}
        returned_javascript_functions: dict[str, dict[str, str]] = {}
        returned_javascript_states: dict[str, dict[str, tuple[str, str]]] = {}
        ambiguous_return_functions: set[str] = set()
        return_reexports: dict[str, str] = {}
        ambiguous_return_reexports: set[str] = set()
        javascript_modules: set[str] = set()
        http_client_reexports: dict[str, str] = {}
        ambiguous_http_clients: set[str] = set()
        context_paths = [
            rel for rel in (supported if resumable else selected_paths)
            if self.EXTENSIONS[Path(rel).suffix.lower()] in {"javascript", "typescript", "vue"}
            and not self._is_javascript_config(rel)
        ]
        context_candidate_digest = hashlib.sha256(
            json.dumps(context_paths, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        context_cursor = 0
        context_payloads: list[dict[str, object]] = []
        context_key = ""
        if resumable:
            context_key = hashlib.sha256(
                json.dumps(
                    [
                        str(snapshot_id),
                        CODE_INDEX_DERIVATION_VERSION,
                        self._javascript_path_aliases.digest,
                        context_candidate_digest,
                    ],
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            if resumed:
                checkpoint_context_digest = state.get("context_candidate_digest")
                if checkpoint_context_digest not in (None, context_candidate_digest):
                    raise ValueError("index checkpoint JavaScript context candidates changed")
                raw_context_cursor = state.get("context_cursor", 0)
                if (
                    isinstance(raw_context_cursor, bool)
                    or not isinstance(raw_context_cursor, int)
                    or not 0 <= raw_context_cursor <= len(context_paths)
                ):
                    raise ValueError("index checkpoint context_cursor is invalid")
                if raw_context_cursor and checkpoint_context_digest is None:
                    raise ValueError("index checkpoint context cursor has no candidate digest")
                context_cursor = raw_context_cursor
            cached_context = self._connection.execute(
                "SELECT ordinal, file_path, payload, payload_sha256 "
                "FROM code_index_context WHERE context_key = ? AND ordinal < ? "
                "ORDER BY ordinal",
                (context_key, context_cursor),
            ).fetchall()
            if len(cached_context) != context_cursor:
                raise ValueError("index checkpoint context cursor is ahead of its SQLite context")
            for ordinal, row in enumerate(cached_context):
                payload_text = str(row["payload"])
                if (
                    int(row["ordinal"]) != ordinal
                    or str(row["file_path"]) != context_paths[ordinal]
                    or hashlib.sha256(payload_text.encode("utf-8")).hexdigest()
                    != str(row["payload_sha256"])
                ):
                    raise ValueError("index checkpoint context does not match its SQLite context")
                try:
                    payload = json.loads(payload_text)
                except json.JSONDecodeError as exc:
                    raise ValueError("index checkpoint SQLite context is invalid") from exc
                if not isinstance(payload, dict):
                    raise TypeError("index checkpoint SQLite context is not an object")
                context_payloads.append(payload)
            self._connection.execute(
                "DELETE FROM code_index_context WHERE context_key = ? AND ordinal >= ?",
                (context_key, context_cursor),
            )

        def checkpoint_context_progress() -> None:
            if not resumable:
                return
            self._connection.commit()
            assert checkpoint is not None
            _write_index_checkpoint(
                checkpoint,
                {
                    "snapshot_id": str(snapshot_id),
                    "candidate_path_digest": candidate_path_digest,
                    "priority_paths": normalized_priority,
                    "completed_paths": sorted(completed_paths),
                    "derivation_version": CODE_INDEX_DERIVATION_VERSION,
                    "path_alias_digest": self._javascript_path_aliases.digest,
                    "derived_edges_pending": derived_edges_pending,
                    "context_candidate_digest": context_candidate_digest,
                    "context_cursor": context_cursor,
                },
            )

        context_scan_start = context_cursor if resumable else 0
        context_reused = 0
        context_scope = (CODE_INDEX_DERIVATION_VERSION, self._javascript_path_aliases.digest, context_candidate_digest)
        for ordinal in range(context_scan_start, len(context_paths)):
            rel = context_paths[ordinal]
            _normalized, path = self.workspace.resolve(rel)
            if path.stat().st_size > self.max_file_bytes:
                payload = {
                    "module": "",
                    "returns": {},
                    "states": {},
                    "return_reexports": {},
                    "http_clients": {},
                    "http_client_reexports": {},
                }
            else:
                snapshot = self.workspace.snapshot(rel)
                # A new repository snapshot invalidates the queue, not unchanged
                # per-file exports. Include the full module layout and aliases.
                key = hashlib.sha256(json.dumps([*context_scope, rel, snapshot.sha256]).encode()).hexdigest()
                cached = self._connection.execute(
                    'SELECT payload, payload_sha256 FROM code_file_context_cache WHERE file_path=? AND input_digest=?',
                    (rel, key),
                ).fetchone()
                if cached and hashlib.sha256(cached['payload'].encode()).hexdigest() == cached['payload_sha256']:
                    payload = json.loads(cached['payload'])
                    context_reused += 1
                else:
                    payload = _javascript_context_payload(rel, decode_text(snapshot.content or b""))
                    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
                    self._connection.execute(
                        'INSERT OR REPLACE INTO code_file_context_cache VALUES (?,?,?,?)',
                        (rel, key, encoded, hashlib.sha256(encoded.encode()).hexdigest()),
                    )
            context_payloads.append(payload)
            if resumable:
                payload_text = json.dumps(
                    payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                )
                self._connection.execute(
                    "INSERT OR REPLACE INTO code_index_context "
                    "(context_key, ordinal, file_path, payload, payload_sha256) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        context_key,
                        ordinal,
                        rel,
                        payload_text,
                        hashlib.sha256(payload_text.encode("utf-8")).hexdigest(),
                    ),
                )
                context_cursor = ordinal + 1
                if context_cursor % INDEX_CONTEXT_CHECKPOINT_COMMIT_INTERVAL == 0:
                    checkpoint_context_progress()
        if resumable:
            checkpoint_context_progress()

        for context in context_payloads:
            source_module = str(context.get("module", ""))
            if source_module:
                javascript_modules.add(source_module)
            returns = context.get("returns", {})
            if isinstance(returns, dict):
                for target, properties in returns.items():
                    if not isinstance(target, str) or not isinstance(properties, dict):
                        continue
                    if target in returned_javascript_functions:
                        ambiguous_return_functions.add(target)
                    else:
                        returned_javascript_functions[target] = {
                            str(name): str(value) for name, value in properties.items()
                        }
            states = context.get("states", {})
            if isinstance(states, dict):
                for target, properties in states.items():
                    if not isinstance(target, str) or not isinstance(properties, dict):
                        continue
                    if target in returned_javascript_states:
                        ambiguous_return_functions.add(target)
                    else:
                        returned_javascript_states[target] = {
                            str(name): tuple(value)
                            for name, value in properties.items()
                            if isinstance(value, (list, tuple)) and len(value) == 2
                        }
            reexports = context.get("return_reexports", {})
            if isinstance(reexports, dict):
                for target, source_target in reexports.items():
                    if not isinstance(target, str) or not source_target:
                        if isinstance(target, str):
                            ambiguous_return_reexports.add(target)
                    elif target in return_reexports:
                        ambiguous_return_reexports.add(target)
                    else:
                        return_reexports[target] = str(source_target)
            http_clients = context.get("http_clients", {})
            if isinstance(http_clients, dict):
                for target, prefix in http_clients.items():
                    if not isinstance(target, str) or not isinstance(prefix, str):
                        continue
                    if target in exported_http_clients or target in http_client_reexports:
                        ambiguous_http_clients.add(target)
                    else:
                        exported_http_clients[target] = prefix
            client_reexports = context.get("http_client_reexports", {})
            if isinstance(client_reexports, dict):
                for target, source_target in client_reexports.items():
                    if not isinstance(target, str) or not isinstance(source_target, str):
                        continue
                    if target in exported_http_clients or target in http_client_reexports:
                        ambiguous_http_clients.add(target)
                    else:
                        http_client_reexports[target] = source_target
        for target in ambiguous_http_clients:
            exported_http_clients.pop(target, None)
            http_client_reexports.pop(target, None)
        ambiguous_return_functions.update(
            set(return_reexports) & (set(returned_javascript_functions) | set(returned_javascript_states))
        )
        ambiguous_return_functions.update(ambiguous_return_reexports)
        for target in ambiguous_return_functions:
            returned_javascript_functions.pop(target, None)
            returned_javascript_states.pop(target, None)
        for target in ambiguous_return_functions:
            return_reexports.pop(target, None)

        # Directory imports use the resolver's normalized directory identity.
        # Add that alias only when an actual sibling module cannot compete.
        for source_module in sorted(javascript_modules):
            if not source_module.endswith(".index"):
                continue
            directory_module = source_module[:-len(".index")]
            if directory_module in javascript_modules:
                continue
            for target in list(returned_javascript_functions) + list(returned_javascript_states) + list(return_reexports):
                if target.startswith(source_module + "."):
                    alias = directory_module + target[len(source_module):]
                    return_reexports[alias] = target
        for _ in range(len(return_reexports)):
            changed = False
            for target, source_target in return_reexports.items():
                properties = returned_javascript_functions.get(source_target)
                if properties is not None and returned_javascript_functions.get(target) != properties:
                    returned_javascript_functions[target] = dict(properties)
                    changed = True
                states = returned_javascript_states.get(source_target)
                if states is not None and returned_javascript_states.get(target) != states:
                    returned_javascript_states[target] = dict(states)
                    changed = True
            if not changed:
                break
        # Resolve only explicit named re-exports. A cycle without a statically
        # proven local client never enters the map, while a finite chain rooted
        # at one direct export converges in at most one pass per re-export.
        for _ in range(len(http_client_reexports)):
            changed = False
            for target, source_target in http_client_reexports.items():
                prefix = exported_http_clients.get(source_target)
                if prefix and exported_http_clients.get(target) != prefix:
                    exported_http_clients[target] = prefix
                    changed = True
            if not changed:
                break
        updated = 0
        unchanged = 0
        skipped = 0
        errors = 0
        skipped_priority_paths: list[str] = []
        skipped_paths: set[str] = set()
        analysis_failed_paths: set[str] = set()
        completed_this_run: set[str] = set()
        current_paths: set[str] = set(supported_set if resumable else selected_paths)
        processed_since_checkpoint = 0
        graph_changed_since_checkpoint = bool(set(known) - supported_set)

        def checkpoint_progress() -> None:
            nonlocal processed_since_checkpoint
            nonlocal graph_changed_since_checkpoint, derived_edges_pending
            if not resumable:
                return
            processed_since_checkpoint += 1
            if processed_since_checkpoint < INDEX_CHECKPOINT_COMMIT_INTERVAL:
                return
            checkpointed_paths = (completed_paths | completed_this_run) - (
                skipped_paths | analysis_failed_paths
            )
            derived_edges_pending = (
                derived_edges_pending or graph_changed_since_checkpoint
            )
            self._connection.commit()
            assert checkpoint is not None
            _write_index_checkpoint(
                checkpoint,
                {
                    "snapshot_id": str(snapshot_id),
                    "candidate_path_digest": candidate_path_digest,
                    "priority_paths": normalized_priority,
                    "completed_paths": sorted(checkpointed_paths),
                    "derivation_version": CODE_INDEX_DERIVATION_VERSION,
                    "path_alias_digest": self._javascript_path_aliases.digest,
                    "derived_edges_pending": derived_edges_pending,
                    "context_candidate_digest": context_candidate_digest,
                    "context_cursor": context_cursor,
                },
            )
            completed_paths.clear()
            completed_paths.update(checkpointed_paths)
            completed_this_run.clear()
            skipped_paths.clear()
            analysis_failed_paths.clear()
            processed_since_checkpoint = 0
            graph_changed_since_checkpoint = False

        for rel in selected_paths:
            _normalized, path = self.workspace.resolve(rel)
            stat = path.stat()
            current_paths.add(rel)
            previous = known.get(rel)
            if stat.st_size > self.max_file_bytes:
                self._connection.execute("DELETE FROM code_symbols WHERE file_path = ?", (rel,))
                self._connection.execute("DELETE FROM code_edges WHERE file_path = ?", (rel,))
                self._connection.execute("DELETE FROM code_files WHERE path = ?", (rel,))
                self._clear_index_diagnostic(rel)
                skipped += 1
                skipped_paths.add(rel)
                graph_changed_since_checkpoint = True
                if rel in priority_path_set:
                    skipped_priority_paths.append(rel)
                checkpoint_progress()
                continue
            # The export-discovery pass above intentionally does not retain
            # every source buffer. Large JavaScript repositories can contain
            # tens of thousands of files; rereading the selected file here
            # keeps peak memory bounded while preserving the same derivation.
            snapshot = self.workspace.snapshot(rel)
            source = decode_text(snapshot.content or b"")
            language = self.EXTENSIONS[path.suffix.lower()]
            imported_http_clients = (
                javascript_imported_http_client_prefixes(
                    rel, source, exported_http_clients
                )
                if language in {"javascript", "typescript", "vue"}
                else {}
            )
            effective_index_version = CODE_INDEX_DERIVATION_VERSION
            if language in {"javascript", "typescript", "vue"} and self._javascript_path_aliases.digest:
                effective_index_version += ":path-aliases:" + self._javascript_path_aliases.digest[:16]
            imported_javascript_targets = set(javascript_import_targets(rel, source).values()) if language in {
                "javascript", "typescript", "vue"
            } else set()
            imported_returns = {
                target: properties
                for target, properties in returned_javascript_functions.items()
                if any(
                    target == imported or target.startswith(imported + ".")
                    for imported in imported_javascript_targets
                )
            } if language in {"javascript", "typescript", "vue"} else {}
            imported_state_returns = {
                target: properties
                for target, properties in returned_javascript_states.items()
                if any(
                    target == imported or target.startswith(imported + ".")
                    for imported in imported_javascript_targets
                )
            } if language in {"javascript", "typescript", "vue"} else {}
            if imported_state_returns:
                effective_index_version += ":return-states:" + hashlib.sha256(
                    json.dumps(imported_state_returns, sort_keys=True).encode("utf-8")
                ).hexdigest()[:16]
            if imported_returns:
                effective_index_version += ":returns:" + hashlib.sha256(
                    json.dumps(imported_returns, sort_keys=True).encode("utf-8")
                ).hexdigest()[:16]
            if imported_http_clients:
                dependency_payload = json.dumps(
                    imported_http_clients,
                    ensure_ascii=True,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                effective_index_version += ":http-client:" + hashlib.sha256(
                    dependency_payload.encode("utf-8")
                ).hexdigest()[:16]
            preferred_analyzer = (
                "javascript-config" if self._is_javascript_config(rel)
                else "python-ast" if language == "python"
                else self.tree_sitter.preferred_analyzer(language)
            )
            if (
                previous
                and previous["file_hash"] == snapshot.sha256
                and previous["analyzer"] == preferred_analyzer
                and previous["index_version"] == effective_index_version
            ):
                self._connection.execute(
                    "UPDATE code_files SET mtime_ns = ?, size = ? WHERE path = ?",
                    (stat.st_mtime_ns, stat.st_size, rel),
                )
                unchanged += 1
                completed_this_run.add(rel)
                checkpoint_progress()
                continue
            analysis_failed = False
            try:
                analysis = LanguageAnalysis((), (), "javascript-config") if self._is_javascript_config(rel) else self.language_analyzer.analyze(
                    rel,
                    source,
                    snapshot.sha256 or "",
                    language,
                    external_http_client_prefixes=imported_http_clients,
                    external_return_bindings=imported_returns,
                    external_return_states=imported_state_returns,
                )
                symbols, edges, analyzer = (
                    analysis.symbols,
                    analysis.edges,
                    analysis.analyzer,
                )
                symbols = _materialize_semantic_symbols(symbols, edges)
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as exc:
                errors += 1
                analysis_failed = True
                analysis_failed_paths.add(rel)
                analyzer = f"index-error:{preferred_analyzer}"
                symbols = ()
                edges = ()
                self._record_index_diagnostic(
                    path=rel,
                    file_hash=snapshot.sha256 or "",
                    language=language,
                    phase="analyze",
                    error=exc,
                    analyzer=analyzer,
                )
            # Keep the physical file as a first-class, hash-bound navigation
            # node.  It is deliberately not connected to business symbols by
            # a synthetic relationship: file containment is already carried
            # by each symbol's file_path and inventing an execution edge would
            # pollute task-relationship scoring.
            line_count = max(1, len(source.splitlines()))
            file_symbol = SymbolRecord(
                name=rel,
                qualified_name=f"file:{rel}",
                kind="file",
                file_path=rel,
                start_line=1,
                end_line=line_count,
                file_hash=snapshot.sha256 or "",
                confidence=1.0,
                provenance=f"file-derived:{analyzer}",
            )
            symbols = (file_symbol, *symbols)
            if is_alias_config(rel) or self._is_javascript_config(rel):
                symbols += (SymbolRecord(
                    name=rel, qualified_name=f"config:{rel}", kind="config", file_path=rel,
                    start_line=1, end_line=line_count, file_hash=snapshot.sha256 or "",
                    confidence=1.0, provenance="source-config:path-aliases",
                ),)
            config_dependencies = self._javascript_path_aliases.used.get(rel, set())
            edges += tuple(EdgeRecord(
                symbol.qualified_name, f"config:{dependency}", "USES_CONFIG", rel,
                symbol.start_line, snapshot.sha256 or "", 0.90, f"{analyzer}:path-alias-config",
            ) for symbol in symbols if symbol.kind in {"module", "function", "method"}
                for dependency in sorted(config_dependencies))
            self._replace_file(
                rel,
                snapshot.sha256 or "",
                stat.st_mtime_ns,
                stat.st_size,
                language,
                analyzer,
                symbols,
                edges,
                index_version=effective_index_version,
            )
            graph_changed_since_checkpoint = True
            if not analysis_failed:
                self._clear_index_diagnostic(rel)
                completed_this_run.add(rel)
            updated += 1
            checkpoint_progress()

        removed = sorted(set(known) - current_paths)
        for rel in removed:
            self._connection.execute("DELETE FROM code_symbols WHERE file_path = ?", (rel,))
            self._connection.execute("DELETE FROM code_edges WHERE file_path = ?", (rel,))
            self._connection.execute("DELETE FROM code_files WHERE path = ?", (rel,))
            self._clear_index_diagnostic(rel)
        if resumable:
            completed_paths.update(completed_this_run)
            completed_paths.difference_update(skipped_paths | analysis_failed_paths)
            remaining_paths = sorted(supported_set - completed_paths)
        else:
            remaining_paths = deferred_paths
        priority_paths_deferred = sorted(
            set(priority_paths_missing)
            | set(skipped_priority_paths)
            | (
                priority_path_set & set(remaining_paths)
                if resumable
                else set()
            )
        )
        complete = not (
            remaining_paths
            or priority_paths_missing
            or skipped
            or priority_paths_deferred
            or budget_exhausted
            or (resumable and errors)
        )
        checkpoint_digest = ""
        checkpoint_payload: dict[str, object] | None = None
        if resumable:
            assert checkpoint is not None
            checkpoint_payload = {
                "snapshot_id": str(snapshot_id),
                "candidate_path_digest": candidate_path_digest,
                "priority_paths": normalized_priority,
                "completed_paths": sorted(completed_paths),
                "derivation_version": CODE_INDEX_DERIVATION_VERSION,
                "path_alias_digest": self._javascript_path_aliases.digest,
                "derived_edges_pending": False,
                "context_candidate_digest": context_candidate_digest,
                "context_cursor": context_cursor,
            }
        coverage: dict[str, object] = {
            "protocol": "myagent-code-index-coverage-v1",
            "status": "complete" if complete else "incomplete",
            "complete": complete,
            "candidate_file_count": len(supported),
            "selected_file_count": len(selected_paths),
            "analyzed_file_count": updated + unchanged,
            "deferred_file_count": len(remaining_paths),
            "skipped_file_count": skipped,
            "max_files": max_files,
            "budget_exhausted": budget_exhausted,
            "selection_strategy": (
                "checkpoint-priority-then-path-v1"
                if resumable and max_files is not None
                else "checkpoint-all-paths-v1"
                if resumable
                else "priority-then-path-v1"
                if max_files is not None
                else "all-paths-v1"
            ),
            "priority_paths": normalized_priority,
            "priority_paths_missing": priority_paths_missing,
            "priority_paths_deferred": priority_paths_deferred,
            "deferred_file_sample": remaining_paths[:50],
            "resumable": resumable,
            "resumed": resumed,
            "snapshot_id": str(snapshot_id) if resumable else "",
            "completed_file_count": len(completed_paths) if resumable else 0,
            "remaining_file_count": len(remaining_paths),
            "checkpoint_path": str(checkpoint) if resumable else "",
            "checkpoint_digest": checkpoint_digest,
        }
        # Derived edges are persisted with each file refresh. A resumable
        # checkpoint can legitimately select no files on a later inspection;
        # rebuilding the entire repository graph in that case is both
        # redundant and prohibitively expensive for large repositories.
        if updated or removed or deferred_paths or derived_edges_pending:
            self._materialize_python_router_mounts()
            self._materialize_django_url_mounts()
            self._materialize_express_router_mounts()
            self._materialize_nest_module_registrations()
            self._materialize_nest_injection_edges()
            self._materialize_nest_event_edges()
            self._materialize_nest_global_prefixes()
            self._rebuild_derived_edges()
        self._store_index_coverage(coverage)
        self._connection.commit()
        if checkpoint_payload is not None:
            assert checkpoint is not None
            checkpoint_digest = _write_index_checkpoint(checkpoint, checkpoint_payload)
            coverage["checkpoint_digest"] = checkpoint_digest
            self._store_index_coverage(coverage)
            self._connection.commit()
        return {
            "updated": updated,
            "context_reused": context_reused,
            "unchanged": unchanged,
            "removed": len(removed),
            "skipped": skipped,
            "errors": errors,
            "coverage": coverage,
        }

    def task_priority_paths(
        self,
        task: str,
        *,
        limit: int = 32,
    ) -> dict[str, object]:
        """Rank source paths that can be selected before a bounded refresh.

        This pass deliberately reads only workspace paths and the task text;
        it does not inspect source contents or the SQLite symbol graph. That
        keeps initial discovery cheap while making explicit file/path tokens
        useful on repositories too large for an eager full index.
        """

        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        candidates = [
            path
            for path in self._iter_indexable_workspace_paths()
            if Path(path).suffix.lower() in self.EXTENSIONS
            and (
                Path(path).suffix.lower() != ".json"
                or Path(path).name.casefold() == "package.json"
            )
            and self._is_indexable(path)
        ]
        tokens = list(dict.fromkeys(_task_anchor_tokens(str(task))))
        ranked: list[tuple[int, str, set[str]]] = []
        matched_tokens: set[str] = set()
        for path in candidates:
            normalized = path.replace("\\", "/").casefold()
            parts = tuple(part for part in normalized.split("/") if part)
            basename = parts[-1] if parts else normalized
            stem = Path(basename).stem.casefold()
            score = 0
            path_matches: set[str] = set()
            for token in tokens:
                value = str(token).replace("\\", "/").strip().casefold()
                if not value:
                    continue
                value_stem = Path(value).stem.casefold()
                if value == normalized or value == basename:
                    score += 100
                    path_matches.add(token)
                elif "/" in value and normalized.endswith("/" + value):
                    score += 95
                    path_matches.add(token)
                elif value_stem and value_stem == stem:
                    score += 80
                    path_matches.add(token)
                elif value in parts:
                    score += 60
                    path_matches.add(token)
                elif len(value) >= 4 and value in normalized:
                    score += 25
                    path_matches.add(token)
                else:
                    # CamelCase and singular/plural variants are useful path
                    # hints, but remain lower priority than explicit paths.
                    for variant in _semantic_query_variants(value):
                        if len(variant) >= 4 and variant in normalized:
                            score += 10
                            path_matches.add(token)
                            break
            if score:
                ranked.append((score, path, path_matches))
                matched_tokens.update(path_matches)
        ranked.sort(key=lambda item: (-item[0], item[1]))
        selected = [path for _score, path, _matches in ranked[:limit]]
        return {
            "protocol": "myagent-task-priority-paths-v1",
            "task_tokens": tokens[: max(limit * 2, 24)],
            "candidate_file_count": len(candidates),
            "paths": selected,
            "matched_tokens": sorted(matched_tokens),
            "unmatched_tokens": [token for token in tokens if token not in matched_tokens],
            "limit": limit,
        }

    def _is_indexable(self, path: str) -> bool:
        parts = tuple(part.lower() for part in Path(path).parts)
        return not any(
            part in self.IGNORED_DIRECTORIES or part.endswith(".egg-info")
            for part in parts[:-1]
        )

    def _iter_indexable_workspace_paths(self) -> list[str]:
        """Discover workspace files without descending into ignored trees."""

        paths: list[str] = []

        def raise_walk_error(error: OSError) -> None:
            raise error

        for current_root, directories, names in os.walk(
            self.workspace.root, onerror=raise_walk_error
        ):
            directory = Path(current_root).relative_to(self.workspace.root).as_posix()
            prefix = "" if directory == "." else directory + "/"
            directories[:] = [
                name
                for name in directories
                if name.casefold() not in self.IGNORED_DIRECTORIES
                and not name.casefold().endswith(".egg-info")
                and not self.workspace.is_protected(prefix + name)
            ]
            for name in names:
                relative = prefix + name
                # Ignored parent directories were already pruned above.
                # Rebuilding Path objects for every file repeated the same
                # ancestor work tens of thousands of times on large repos.
                if not self.workspace.is_protected(relative):
                    paths.append(relative)
        return sorted(paths)

    def _is_javascript_config(self, path: str) -> bool:
        return is_json_alias_config(path) or bool(
            path.endswith(".json") and self._javascript_path_aliases is not None
            and path in self._javascript_path_aliases.configs
        )

    def is_indexable_source_path(self, path: str) -> bool:
        """Return whether a repository path belongs to the analyzer scope."""

        candidate = Path(str(path))
        suffix = candidate.suffix.lower()
        if suffix not in self.EXTENSIONS:
            return False
        if suffix == ".json" and candidate.name.casefold() != "package.json" and not self._is_javascript_config(candidate.as_posix()):
            return False
        return self._is_indexable(str(path))

    def find_symbols(
        self,
        query: str,
        limit: int = 50,
        *,
        path_prefix: str | None = None,
        path_is_directory: bool = True,
    ) -> list[dict[str, object]]:
        """Find declarations, optionally restricted to one source scope.

        ``path_prefix`` is deliberately applied in SQL.  Filtering the
        already-ranked global result set would silently drop an exact match
        when unrelated files consume the query limit (common for short names
        such as ``copy`` in large repositories).
        """
        scope_sql = ""
        scope_params: tuple[object, ...] = ()
        scoped_kind_order = ""
        if path_prefix is not None:
            normalized_scope = str(path_prefix).replace("\\", "/").rstrip("/")
            if not normalized_scope or normalized_scope == ".":
                normalized_scope = ""
            if normalized_scope:
                if path_is_directory:
                    scope_sql = " AND (file_path = ? OR file_path LIKE ? ESCAPE '\\')"
                    scope_params = (normalized_scope, normalized_scope + "/%")
                else:
                    scope_sql = " AND file_path = ?"
                    scope_params = (normalized_scope,)
                # A file-scoped navigation query is usually asking for
                # declarations. Keep low-signal lexical state rows available
                # only after callable/module/file declarations so a bounded
                # limit is not consumed by local variables.
                scoped_kind_order = (
                    ", CASE kind WHEN 'file' THEN 0 WHEN 'module' THEN 1 "
                    "WHEN 'class' THEN 2 WHEN 'function' THEN 2 WHEN 'method' THEN 2 "
                    "WHEN 'type_alias' THEN 2 ELSE 3 END"
                )
        # A package identity is already qualified by the manifest namespace.
        # Do not let the general fuzzy fallback turn ``@scope/name`` into a
        # prefix search that returns sibling packages such as
        # ``@scope/name-playwright``. Task graph and impact callers rely on an
        # exact package lookup to keep dependency boundaries precise.
        normalized_query = str(query).strip()
        package_qualified = (
            normalized_query
            if normalized_query.startswith("package:")
            else f"package:{normalized_query}"
        )
        is_explicit_package_query = (
            normalized_query.startswith("package:")
            or normalized_query.startswith("@")
        )
        if is_explicit_package_query:
            exact_package = self._connection.execute(
                "SELECT * FROM code_symbols WHERE qualified_name = ? "
                + scope_sql +
                "ORDER BY confidence DESC, file_path, start_line LIMIT ?",
                (package_qualified, *scope_params, limit),
            ).fetchall()
            if exact_package:
                return [dict(row) for row in exact_package]
        escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        rows = self._connection.execute(
            "SELECT * FROM code_symbols WHERE (name = ? OR qualified_name = ? "
            "OR name LIKE ? ESCAPE '\\' OR qualified_name LIKE ? ESCAPE '\\') "
            + scope_sql +
            "ORDER BY CASE WHEN qualified_name = ? THEN 0 WHEN name = ? THEN 1 ELSE 2 END"
            + scoped_kind_order + ", confidence DESC, file_path, start_line LIMIT ?",
            (query, query, f"%{escaped}%", f"%{escaped}%", *scope_params, query, query, limit),
        ).fetchall()
        if rows:
            return [dict(row) for row in rows]
        fragments = [
            fragment.casefold()
            for fragment in re.findall(
                r"[A-Za-z_][A-Za-z0-9_]{2,}|[\u4e00-\u9fff]{2,}", query
            )
            if fragment.casefold() not in _SYMBOL_QUERY_STOPWORDS
        ]
        if not fragments:
            return []
        clauses = " OR ".join(
            "name LIKE ? ESCAPE '\\' OR qualified_name LIKE ? ESCAPE '\\'"
            for _ in fragments
        )
        parameters: list[object] = []
        for fragment in fragments:
            escaped_fragment = (
                fragment.replace("\\", "\\\\")
                .replace("%", "\\%")
                .replace("_", "\\_")
            )
            parameters.extend((f"%{escaped_fragment}%", f"%{escaped_fragment}%"))
        candidates = self._connection.execute(
            f"SELECT * FROM code_symbols WHERE ({clauses})" + scope_sql + " LIMIT ?",
            (*parameters, *scope_params, max(limit * 8, 200)),
        ).fetchall()
        ranked: list[tuple[int, float, str, int, dict[str, object]]] = []
        for row in candidates:
            name = str(row["name"]).casefold()
            qualified = str(row["qualified_name"]).casefold()
            score = 0
            for fragment in fragments:
                if fragment == name:
                    score += 40
                elif fragment in name:
                    score += 20
                elif fragment in qualified:
                    score += 10
            if score:
                ranked.append(
                    (
                        score,
                        float(row["confidence"]),
                        str(row["qualified_name"]),
                        int(row["start_line"]),
                        dict(row),
                    )
                )
        ranked.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))
        return [item[4] for item in ranked[:limit]]

    def find_exact_symbols(self, qualified_name: str, limit: int = 500) -> list[dict[str, object]]:
        """Read one canonical identity without fuzzy navigation candidates."""
        if limit < 1:
            raise ValueError('limit must be positive')
        rows = self._connection.execute(
            'SELECT * FROM code_symbols WHERE qualified_name = ? ORDER BY confidence DESC LIMIT ?',
            (qualified_name, limit),
        ).fetchall()
        return [dict(row) for row in rows]

    def find_anchor_symbols(
        self, query: str, limit: int = 50
    ) -> list[dict[str, object]]:
        """Resolve only identities precise enough to seed a task graph.

        ``find_symbols`` intentionally supports fuzzy navigation. A task graph
        anchor has a stronger contract: a typo or missing qualified symbol must
        not become an unrelated unique fuzzy result. Module-shortened qualified
        names remain useful (``Service.save`` may resolve
        ``package.Service.save``), as do exact leaf names and file paths.
        """
        normalized = str(query).strip().replace("\\", "/")
        if not normalized:
            return []
        # SQLite LIKE is case-insensitive for ASCII by default.  A shortened
        # qualified-name anchor is an identity lookup, so ``PyPy`` must not
        # resolve the unrelated constant ``PYPY`` merely because the spelling
        # differs by case.  ``substr`` preserves exact identifier semantics
        # while still allowing ``Service.save`` to resolve ``pkg.Service.save``.
        suffix = f".{normalized}"
        rows = self._connection.execute(
            "SELECT * FROM code_symbols WHERE "
            "name = ? OR qualified_name = ? OR substr(qualified_name, -?) = ? "
            "OR file_path = ? OR qualified_name = ? "
            "ORDER BY CASE WHEN qualified_name = ? THEN 0 "
            "WHEN name = ? THEN 1 WHEN file_path = ? THEN 2 ELSE 3 END, "
            "confidence DESC, qualified_name, start_line LIMIT ?",
            (
                normalized,
                normalized,
                len(suffix),
                suffix,
                normalized,
                f"file:{normalized}",
                normalized,
                normalized,
                normalized,
                limit,
            ),
        ).fetchall()
        result = [dict(row) for row in rows]
        if Path(normalized).suffix.lower() in self.EXTENSIONS:
            result = [item for item in result if str(item.get("kind", "")) == "file"]
        return result

    def find_issue_references(
        self, issue_numbers: Iterable[str], *, limit: int = 100
    ) -> list[dict[str, object]]:
        """Find exact issue references in comments and bind them to symbols.

        Issue numbers are useful repository-local anchors, but a number alone
        is not evidence of a code location.  This method only accepts comment
        references in currently indexed source files and requires a containing
        or immediately adjacent indexed symbol.  It therefore exposes useful
        navigation evidence without treating arbitrary log text or string
        literals as task anchors.
        """
        requested = {
            str(item).strip()
            for item in issue_numbers
            if str(item).strip().isdigit()
        }
        if not requested or limit < 1:
            return []
        rows = self._connection.execute(
            "SELECT path, file_hash, language FROM code_files "
            "ORDER BY path"
        ).fetchall()
        references: list[dict[str, object]] = []
        for row in rows:
            path = str(row["path"])
            if str(row["language"]) == "package-json":
                continue
            try:
                snapshot = self.workspace.snapshot(path)
            except (OSError, PolicyError):
                continue
            if not snapshot.exists or snapshot.sha256 != str(row["file_hash"]):
                # The index refresh is the freshness boundary.  Never report
                # a comment from a file whose contents changed underneath it.
                continue
            text = decode_text(snapshot.content or b"")
            symbols = [
                item
                for item in self.find_symbols_in_file(path, limit=500)
                if str(item.get("kind", "")) not in {"file", "module"}
            ]
            if not symbols:
                continue
            for line_number, line in enumerate(text.splitlines(), 1):
                matched_numbers = _comment_issue_numbers(line) & requested
                if not matched_numbers:
                    continue
                symbol = _symbol_for_issue_line(symbols, line_number)
                if symbol is None:
                    continue
                for issue_number in sorted(matched_numbers, key=int):
                    references.append(
                        {
                            "issue": issue_number,
                            "qualified_name": str(symbol["qualified_name"]),
                            "file_path": path,
                            "line": line_number,
                            "file_hash": str(snapshot.sha256 or ""),
                            "source": "comment_issue_reference",
                            "candidate_only": True,
                        }
                    )
                    if len(references) >= limit:
                        return references
        return references

    def discover_task_anchors(
        self,
        task: str,
        *,
        limit: int = 12,
        allow_bare_names: bool = False,
        navigation_query: str | None = None,
        preferred_paths: Sequence[str] = (),
    ) -> dict[str, object]:
        """Resolve code-like names in a task before a model supplies a plan.

        This is intentionally conservative.  Only identifiers that look like
        source symbols, qualified names, paths, or backtick-quoted names are
        probed.  A short name is selected only when it resolves to one indexed
        qualified symbol; ambiguous names remain visible as evidence and never
        fan out into a task slice.  ``allow_bare_names`` is reserved for an
        explicit symbol query (for example ``understand --query save``).  It
        deliberately does not apply to ordinary task prose, where a common
        word can otherwise be mistaken for a code anchor.

        When a caller supplies ``preferred_paths`` from a pinned change set,
        a bare natural-language match outside those files is retained only as
        navigation evidence.  Explicit backtick symbols and issue-comment
        references remain eligible because they carry a stronger identity
        signal.
        """
        if limit < 1:
            raise ValueError("task anchor limit must be positive")
        # Keep the deterministic probe bounded even when a user pastes a very
        # large log or generated diff into the task prompt.
        task_text = str(task)
        # Absolute interpreter/workspace paths are operational context, not
        # repository symbols.  The anchor token regex otherwise sees their
        # capitalized path components (for example ``Users`` or ``Python``)
        # and can promote an unrelated unique symbol to the task graph.  Keep
        # relative source paths and backtick-qualified symbols intact, while
        # removing only Windows/UNC absolute path spans before tokenization.
        def normalize_absolute_anchor(match: re.Match[str]) -> str:
            raw_path = match.group(0).rstrip(".,;:)]}")
            try:
                candidate = Path(raw_path).resolve(strict=False)
                root = self.workspace.root.resolve(strict=False)
                relative = candidate.relative_to(root).as_posix()
            except (OSError, ValueError):
                # Paths outside this repository are operational context (for
                # example a test interpreter) and must not seed the graph.
                return " "
            return f" {relative} "

        anchor_task_text = re.sub(
            r"(?i)(?:[A-Za-z]:[\\/]|\\\\)(?:[^\s`]+)",
            normalize_absolute_anchor,
            task_text,
        )
        # Tooling instructions often leave a language/tool label immediately
        # before the removed path (``Python dependencies ... C:\\...``).
        # That label describes the test environment, not a repository symbol.
        anchor_task_text = re.sub(
            r"(?i)\b(?:python|node|java|rust|go)\s+"
            r"(?:dependencies|dependency|interpreter|runtime|executable)\b",
            " ",
            anchor_task_text,
        )
        tokens = _task_anchor_tokens(anchor_task_text)[: max(limit * 4, 24)]
        # Ordinary task prose commonly contains verbs such as "trace" or
        # "verify" that also happen to be real symbol names in large repos.
        # Do not turn those verbs into graph roots. Explicit backtick names
        # remain eligible, as do qualified/path tokens and explicit bare-name
        # queries handled by callers with ``allow_bare_names``.
        explicit_tokens = {
            item.replace("\\", "/").strip()
            for item in re.findall(r"`([^`\n]+)`", anchor_task_text)
        }
        repository_labels = {
            match.casefold()
            for match in re.findall(
                r"\b([A-Za-z][A-Za-z0-9_-]*)\s+issue\s*#\d+", task_text, re.I
            )
        }
        repository_labels.add(self.workspace.root.name.casefold())
        tokens = [
            token
            for token in tokens
            if (
                token in explicit_tokens
                or allow_bare_names
                or (
                    token.casefold() not in repository_labels
                    and (
                        token.casefold() not in _SYMBOL_QUERY_STOPWORDS
                        or "." in token
                        or "/" in token
                        or "\\" in token
                        or "_" in token
                    )
                )
            )
        ]
        probes: list[dict[str, object]] = []
        anchors: list[str] = []
        for token in tokens:
            fuzzy_matches = self.find_symbols(token, limit=20)
            matches = self.find_anchor_symbols(token, limit=20)
            is_file_query = Path(token).suffix.lower() in self.EXTENSIONS
            if is_file_query:
                # A file anchor is intentionally a file node only. Including
                # every symbol in that file would silently turn a navigation
                # query into a business-logic task slice.
                matches = [
                    item for item in matches if str(item.get("kind", "")) == "file"
                ]
                if not matches:
                    matches = [
                        item
                        for item in self.find_symbols_in_file(token.replace("\\", "/"))
                        if str(item.get("kind", "")) == "file"
                    ]
            exact_matches = [
                item
                for item in matches
                if str(item.get("name", "")) == token
                or str(item.get("qualified_name", "")) == token
            ]
            candidates = (
                exact_matches or matches
                if exact_matches or allow_bare_names or _looks_like_anchor_token(token)
                else []
            )
            qualified = list(
                dict.fromkeys(
                    str(item.get("qualified_name", "")).strip()
                    for item in candidates
                    if str(item.get("qualified_name", "")).strip()
                )
            )
            selected: list[str] = []
            if len(qualified) == 1:
                selected = qualified
                if qualified[0] not in anchors:
                    anchors.append(qualified[0])
                    if len(anchors) >= limit:
                        probes.append(
                            {"query": token, "candidates": qualified, "selected": selected}
                        )
                        break
            probes.append(
                {
                    "query": token,
                    "candidates": qualified[:20],
                    "selected": selected,
                    "ambiguous": len(qualified) > 1,
                    # Keep near matches for auditability only. They are never
                    # eligible for task-slice expansion.
                    "rejected_fuzzy_candidates": list(
                        dict.fromkeys(
                            str(item.get("qualified_name", "")).strip()
                            for item in fuzzy_matches
                            if str(item.get("qualified_name", "")).strip()
                            and str(item.get("qualified_name", "")).strip()
                            not in qualified
                        )
                    )[:8],
                }
            )
        issue_numbers = _task_issue_numbers(task_text)
        issue_references = self.find_issue_references(
            issue_numbers, limit=max(limit * 4, 32)
        )
        issue_candidates: list[dict[str, object]] = []
        for issue_number in issue_numbers:
            matches = [
                item
                for item in issue_references
                if str(item.get("issue", "")) == issue_number
            ]
            qualified = list(
                dict.fromkeys(
                    str(item.get("qualified_name", "")).strip()
                    for item in matches
                    if str(item.get("qualified_name", "")).strip()
                )
            )
            selected = qualified if len(qualified) == 1 else []
            if selected and selected[0] not in anchors and len(anchors) < limit:
                anchors.append(selected[0])
            probes.append(
                {
                    "query": f"issue #{issue_number}",
                    "issue": issue_number,
                    "candidates": qualified[:20],
                    "selected": selected,
                    "ambiguous": len(qualified) > 1,
                    "source": "comment_issue_reference",
                    "references": matches[:20],
                }
            )
            if len(qualified) > 1:
                for item in matches:
                    candidate = dict(item)
                    candidate["matched_terms"] = [f"issue:{issue_number}"]
                    candidate["source"] = "comment_issue_reference"
                    issue_candidates.append(candidate)

        # A test symbol is useful evidence, but it is not a production
        # execution root.  Keep the test anchor and its indexed TESTS edges
        # separate, then promote a production destination only when the
        # current graph binds that destination to exactly one source symbol.
        # This prevents a test filename or function name from silently
        # becoming the business entry point while still making test-driven
        # issue reports navigable.
        test_anchors: list[str] = []
        test_mappings: list[dict[str, object]] = []

        def classify_test_anchor(anchor: str) -> tuple[bool, list[dict[str, object]]]:
            rows = self.find_anchor_symbols(anchor, limit=50)
            if not rows:
                return False, []
            test_rows = [
                row for row in rows
                if str(row.get("kind", "")) == "test"
                or _is_test_path(str(row.get("file_path", "")))
            ]
            # An exact qualified identity should not be demoted merely
            # because another broad file query returned unrelated rows.
            exact_rows = [
                row for row in test_rows
                if str(row.get("qualified_name", "")).strip() == anchor
            ]
            if exact_rows:
                return True, exact_rows
            return bool(test_rows and not any(
                str(row.get("qualified_name", "")).strip() == anchor
                and row not in test_rows
                for row in rows
            )), test_rows

        def map_test_anchor(
            anchor: str,
            test_rows: Sequence[dict[str, object]],
            *,
            candidate_only: bool = False,
        ) -> dict[str, object]:
            """Map a test node through explicit TESTS edges only."""
            production: dict[str, dict[str, object]] = {}
            witnesses: list[dict[str, object]] = []
            test_symbols: list[str] = []
            test_files: set[str] = set()
            for test_row in test_rows:
                source = str(test_row.get("qualified_name", "")).strip()
                if not source:
                    continue
                if source not in test_symbols:
                    test_symbols.append(source)
                test_file = str(test_row.get("file_path", "")).replace("\\", "/").strip()
                if test_file:
                    test_files.add(test_file)
                for edge in self.find_relationships(source, direction="outgoing", limit=200):
                    # ``find_relationships`` intentionally includes descendant
                    # symbols for class/module navigation. A test-module query
                    # must not borrow a child test function's TESTS witnesses
                    # and pretend the module itself is the mapped test node.
                    if str(edge.get("src_symbol", "")).strip() != source:
                        continue
                    if str(edge.get("edge_type", "")).upper() != "TESTS":
                        continue
                    destination = str(edge.get("dst_symbol", "")).strip()
                    if not destination:
                        continue
                    matches = [
                        item for item in self.find_anchor_symbols(destination, limit=50)
                        if str(item.get("kind", "")) != "test"
                        and not _is_test_path(str(item.get("file_path", "")))
                    ]
                    qualified = {
                        str(item.get("qualified_name", "")).strip(): item
                        for item in matches
                        if str(item.get("qualified_name", "")).strip()
                    }
                    witnesses.append({
                        "test_symbol": source,
                        "production_query": destination,
                        "edge_type": "TESTS",
                        "file_path": str(edge.get("file_path", "")),
                        "line": int(edge.get("line", 0) or 0),
                        "candidates": sorted(qualified),
                    })
                    if len(qualified) == 1:
                        production.update(qualified)
            production_names = sorted(production)
            uniquely_mapped = bool(production_names)
            # A natural-language test candidate may only seed production
            # navigation when the complete candidate maps to one symbol via
            # unambiguous TESTS witnesses. Exact test anchors retain the
            # historical behavior of recording every individually resolved
            # production destination.
            candidate_has_unique_mapping = (
                bool(witnesses)
                and len(production_names) == 1
                and all(len(witness.get("candidates", [])) == 1 for witness in witnesses)
            )
            if candidate_only and not candidate_has_unique_mapping:
                production_names = []
            mapped = bool(production_names)
            record: dict[str, object] = {
                "test_anchor": anchor,
                "test_symbols": test_symbols,
                # Canonical single-node fields are useful for semantic
                # candidates; retain the historical plural/anchor fields for
                # compatibility with existing artifacts and reviewers.
                "test_symbol": test_symbols[0] if len(test_symbols) == 1 else anchor,
                "test_file": sorted(test_files)[0] if len(test_files) == 1 else "",
                "production_anchors": production_names,
                "witnesses": witnesses,
                "status": (
                    "mapped" if mapped else
                    "unresolved" if witnesses else "no_tests_edge"
                ),
                "candidate_only": bool(candidate_only) or not mapped,
            }
            test_mappings.append(record)
            if not candidate_only:
                for qualified in production_names:
                    if qualified not in anchors:
                        anchors.append(qualified)
            return record

        retained_anchors: list[str] = []
        for anchor in anchors:
            is_test, rows = classify_test_anchor(str(anchor).strip())
            if is_test:
                normalized_anchor = str(anchor).strip()
                if normalized_anchor and normalized_anchor not in test_anchors:
                    test_anchors.append(normalized_anchor)
                map_test_anchor(normalized_anchor, rows)
            else:
                retained_anchors.append(anchor)
        anchors = retained_anchors
        # ``map_test_anchor`` may add proven production destinations while the
        # retained list is being built.  Keep those additions, but never
        # re-add the test root itself.
        mapped_production = [
            str(item).strip()
            for mapping in test_mappings
            if isinstance(mapping, dict)
            for item in mapping.get("production_anchors", [])
            if str(item).strip()
        ]
        anchors = list(dict.fromkeys([*anchors, *mapped_production]))
        normalized_preferred_paths = {
            str(path).replace("\\", "/").strip("/")
            for path in preferred_paths
            if str(path).strip()
        }
        demoted_anchors: list[dict[str, object]] = []
        if normalized_preferred_paths and anchors and not allow_bare_names:
            explicit_anchor_tokens = {
                str(item).replace("\\", "/").strip()
                for item in explicit_tokens
                if str(item).strip()
            }
            issue_anchor_names = {
                str(item.get("qualified_name", "")).strip()
                for item in issue_references
                if isinstance(item, dict)
                and str(item.get("qualified_name", "")).strip()
            }
            retained: list[str] = []
            for anchor in anchors:
                if anchor in issue_anchor_names or any(
                    token == anchor or anchor.endswith("." + token)
                    for token in explicit_anchor_tokens
                ):
                    retained.append(anchor)
                    continue
                matches = self.find_anchor_symbols(anchor, limit=50)
                anchor_paths = {
                    str(item.get("file_path", "")).replace("\\", "/").strip("/")
                    for item in matches
                    if isinstance(item, dict) and str(item.get("file_path", "")).strip()
                }
                if anchor_paths & normalized_preferred_paths:
                    retained.append(anchor)
                    continue
                demoted_anchors.append(
                    {
                        "anchor": anchor,
                        "reason": "bare natural-language anchor is outside pinned preferred paths",
                        "preferred_paths": sorted(normalized_preferred_paths),
                        "matched_paths": sorted(anchor_paths),
                        "candidate_only": True,
                    }
                )
            anchors = retained
        # A class anchor is useful for identity, but its source range can be
        # thousands of lines long.  Surface a small, task-ranked member list
        # as navigation evidence so the runtime can bootstrap the relevant
        # method instead of delivering the class body.  These records are
        # explicitly candidate-only and never authorize an edit scope.
        class_member_candidates = self._class_member_navigation_candidates(
            anchors,
            task_text,
            limit=min(max(limit, 1), 16),
        )
        semantic_candidates = (
            []
            if allow_bare_names
            else issue_candidates
            + self._semantic_navigation_candidates(
                    task_text,
                    anchors,
                    limit=limit,
                    ignored_labels=repository_labels,
                    priority_query=navigation_query,
                )
        )
        anchored = {str(item).strip() for item in anchors if str(item).strip()}
        # Natural-language navigation can surface a test function before the
        # model has supplied a plan. Reuse the same TESTS-edge mapping used by
        # explicit test anchors, but keep the resulting record candidate-only
        # and never promote the test node itself to ``anchors``.
        mapped_test_navigation: list[dict[str, object]] = []
        for candidate in semantic_candidates:
            if not isinstance(candidate, dict):
                continue
            candidate_path = str(candidate.get("file_path", "")).replace("\\", "/")
            is_test_candidate = (
                str(candidate.get("anchor_role", "")) == "test_evidence"
                or str(candidate.get("kind", "")) == "test"
                or _is_test_path(candidate_path)
            )
            if not is_test_candidate:
                continue
            candidate_name = str(candidate.get("qualified_name", "")).strip()
            if not candidate_name:
                continue
            rows = [
                item
                for item in self.find_anchor_symbols(candidate_name, limit=50)
                if str(item.get("qualified_name", "")).strip() == candidate_name
                and (
                    str(item.get("kind", "")) == "test"
                    or _is_test_path(str(item.get("file_path", "")))
                )
            ]
            if not rows:
                continue
            if not any(str(item.get("kind", "")) == "test" for item in rows):
                # Test-file modules and file nodes may appear in semantic
                # navigation, but only an actual indexed test definition is
                # eligible for a test-to-production mapping.
                continue
            mapping = map_test_anchor(
                candidate_name,
                rows,
                candidate_only=True,
            )
            candidate["test_mapping"] = dict(mapping)
            candidate["production_anchors"] = list(
                mapping.get("production_anchors", [])
            )
            candidate["witnesses"] = list(mapping.get("witnesses", []))
            candidate["mapping_status"] = str(mapping.get("status", ""))
            # Even a uniquely mapped production symbol remains a semantic
            # navigation hint until source evidence qualifies it.
            candidate["candidate_only"] = True
            if candidate_name not in test_anchors:
                test_anchors.append(candidate_name)
            production_names = mapping.get("production_anchors", [])
            if not isinstance(production_names, list) or len(production_names) != 1:
                continue
            production_name = str(production_names[0]).strip()
            # A uniquely mapped production symbol that is already an exact
            # task anchor must not be reintroduced as semantic navigation.
            # Keeping both records makes the understanding audit report a
            # false "candidate promoted to initial anchor" blocker.
            if production_name in anchored:
                continue
            production_rows = [
                item
                for item in self.find_anchor_symbols(production_name, limit=50)
                if str(item.get("qualified_name", "")).strip() == production_name
                and str(item.get("kind", "")) != "test"
                and not _is_test_path(str(item.get("file_path", "")))
            ]
            if len(production_rows) != 1:
                continue
            production_row = production_rows[0]
            mapped_test_navigation.append(
                {
                    "qualified_name": production_name,
                    "name": str(production_row.get("name", "")),
                    "kind": str(production_row.get("kind", "")),
                    "file_path": str(production_row.get("file_path", "")),
                    "file_hash": str(production_row.get("file_hash", "")).strip().lower(),
                    "start_line": int(production_row.get("start_line", 0) or 0),
                    "end_line": int(production_row.get("end_line", 0) or 0),
                    "matched_terms": list(candidate.get("matched_terms", [])),
                    "candidate_only": True,
                    "source": "test_relationship_mapping",
                    "anchor_role": "production_navigation",
                    "mapped_from_test_symbol": candidate_name,
                    "mapped_from_test_file": candidate_path,
                    "test_mapping": dict(mapping),
                }
            )
        if mapped_test_navigation:
            merged_candidates: list[dict[str, object]] = []
            seen_candidates: set[str] = set()
            # Proven TESTS destinations lead the read-only navigation list;
            # ordinary semantic candidates retain their original ranking.
            for candidate in [*mapped_test_navigation, *semantic_candidates]:
                if not isinstance(candidate, dict):
                    continue
                qualified = str(candidate.get("qualified_name", "")).strip()
                if not qualified or qualified in seen_candidates:
                    continue
                seen_candidates.add(qualified)
                merged_candidates.append(candidate)
            semantic_candidates = merged_candidates[:limit]
        return {
            "anchors": anchors,
            "test_anchors": test_anchors,
            "test_mappings": test_mappings,
            "probes": probes,
            "issue_references": issue_references,
            "semantic_candidates": semantic_candidates,
            "class_member_candidates": class_member_candidates,
            "demoted_anchors": demoted_anchors,
            "token_count": len(tokens),
            "limit": limit,
        }

    def _class_member_navigation_candidates(
        self,
        anchors: Sequence[str],
        task: str,
        *,
        limit: int,
    ) -> list[dict[str, object]]:
        """Return bounded, task-ranked methods below class anchors.

        The class declaration remains the authoritative anchor.  Members are
        only source-navigation hints: broad class ranges are deliberately not
        copied into the initial model context and these hints never become a
        plan's writable scope without later source-bound evidence.
        """
        if limit < 1:
            return []
        task_terms: set[str] = set()
        for raw in re.findall(r"[A-Za-z_$][A-Za-z0-9_$-]{2,}", str(task)):
            value = raw.replace("-", "_").casefold()
            if value in _SEMANTIC_QUERY_STOPWORDS:
                continue
            task_terms.update(_semantic_query_variants(value))
        results: list[tuple[int, int, str, dict[str, object]]] = []
        seen: set[str] = set()
        for anchor in anchors:
            identity = str(anchor).strip()
            if not identity or identity in seen:
                continue
            class_rows = self._connection.execute(
                "SELECT * FROM code_symbols WHERE qualified_name = ? "
                "AND kind IN ('class', 'interface') LIMIT 1",
                (identity,),
            ).fetchall()
            if not class_rows:
                continue
            members = self._connection.execute(
                "SELECT * FROM code_symbols WHERE qualified_name LIKE ? "
                "AND kind IN ('method', 'function', 'test') "
                "ORDER BY start_line, end_line, qualified_name LIMIT ?",
                (identity + ".%", max(limit * 4, 32)),
            ).fetchall()
            for row in members:
                qualified = str(row["qualified_name"]).strip()
                if not qualified or qualified in seen:
                    continue
                member_name = str(row["name"])
                variants = set(_semantic_query_variants(member_name))
                path_terms = set(
                    _semantic_query_variants(Path(str(row["file_path"])).stem)
                )
                matched = sorted(task_terms & (variants | path_terms))
                score = len(matched) * 20
                # Exact method-name mentions are stronger than a shared file
                # term; retain a small fallback score for explicit class
                # tasks whose useful method name is not repeated in prose.
                if member_name.casefold() in task_terms:
                    score += 20
                if str(row["kind"]) == "test":
                    score -= 4
                if score <= 0 and task_terms:
                    continue
                candidate = {
                    "qualified_name": qualified,
                    "name": member_name,
                    "kind": str(row["kind"]),
                    "file_path": str(row["file_path"]),
                    "file_hash": str(row["file_hash"]).strip().lower(),
                    "start_line": int(row["start_line"]),
                    "end_line": int(row["end_line"]),
                    "candidate_only": True,
                    "source": "class_member_navigation",
                    "parent_class": identity,
                    "matched_terms": matched,
                }
                results.append((score, int(row["start_line"]), qualified, candidate))
                seen.add(qualified)
        results.sort(key=lambda item: (-item[0], item[1], item[2]))
        return [item[3] for item in results[:limit]]

    def _semantic_navigation_candidates(
        self,
        task: str,
        anchors: Sequence[str],
        *,
        limit: int,
        ignored_labels: set[str],
        priority_query: str | None,
    ) -> list[dict[str, object]]:
        """Return bounded prose-to-symbol navigation hints without expansion.

        Natural-language issue reports often name a domain concept rather than
        a Python/TypeScript identifier.  These hints expose symbols whose names
        share multiple meaningful terms (or one unusually specific term), but
        they are deliberately not added to ``anchors``: a model must qualify
        and read them before they can influence a task slice.
        """

        fragment_groups: list[tuple[str, tuple[str, ...]]] = []
        for raw in re.findall(r"[A-Za-z][A-Za-z0-9_$-]{3,}", str(task)):
            value = raw.casefold().replace("-", "_")
            if (
                value in _SEMANTIC_QUERY_STOPWORDS
                or value in ignored_labels
                or any(value == original for original, _ in fragment_groups)
            ):
                continue
            fragment_groups.append((value, _semantic_query_variants(value)))
            if len(fragment_groups) >= 24:
                break
        if not fragment_groups:
            return []
        priority_terms: set[str] = set()
        for raw in re.findall(
            r"[A-Za-z][A-Za-z0-9_$-]{3,}", priority_query or ""
        ):
            priority_terms.update(_semantic_query_variants(raw))
        rows_by_name: dict[str, dict[str, object]] = {}
        for _original, variants in fragment_groups:
            for variant in variants:
                for row in self.find_symbols(variant, limit=max(48, limit * 8)):
                    qualified = str(row.get("qualified_name", "")).strip()
                    if qualified:
                        rows_by_name[qualified] = row
        anchored = {str(item).strip() for item in anchors if str(item).strip()}
        scored: list[tuple[int, int, str, dict[str, object]]] = []
        for row in rows_by_name.values():
            qualified = str(row.get("qualified_name", "")).strip()
            if not qualified or qualified in anchored or qualified.startswith("file:"):
                continue
            name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(row.get("name", ""))).casefold()
            path = str(row.get("file_path", "")).casefold().replace("-", "_")
            name_terms = {
                original
                for original, variants in fragment_groups
                if any(term in name for term in variants)
            }
            path_terms = {
                original
                for original, variants in fragment_groups
                if any(term in path for term in variants)
            }
            matched = name_terms | path_terms
            exact_terms = [
                original
                for original, variants in fragment_groups
                if any(
                    re.search(rf"(?:^|[._/]){re.escape(term)}(?:$|[._/])", name)
                    or re.search(rf"(?:^|[._/]){re.escape(term)}(?:$|[._/])", path)
                    for term in variants
                )
            ]
            eligible = len(matched) >= 2 or any(
                len(term) >= 8
                or (
                    len(term) >= 4
                    and any(variant in priority_terms for variant in _semantic_query_variants(term))
                    and term in name_terms
                )
                for term in exact_terms
            )
            if not eligible:
                continue
            score = (
                len(name_terms) * 20
                + len(path_terms - name_terms) * 5
                + len(exact_terms) * 4
                + sum(
                    8
                    for term in name_terms
                    if any(variant in priority_terms for variant in _semantic_query_variants(term))
                )
            )
            if "/src/" in path or path.startswith("src/"):
                score += 3
            candidate = {
                "qualified_name": qualified,
                "name": str(row.get("name", "")),
                "kind": str(row.get("kind", "")),
                "file_path": str(row.get("file_path", "")),
                "file_hash": str(row.get("file_hash", "")).strip().lower(),
                "start_line": int(row.get("start_line", 0) or 0),
                "end_line": int(row.get("end_line", 0) or 0),
                "matched_terms": sorted(matched),
                "exact_terms": sorted(set(exact_terms)),
                "candidate_only": True,
                "source": "natural_language_symbol_match",
                "anchor_role": (
                    "test_evidence"
                    if str(row.get("kind", "")) == "test"
                    or _is_test_path(str(row.get("file_path", "")))
                    else "production_navigation"
                ),
            }
            # Production symbols are more useful as navigation roots. Test
            # symbols remain visible, but are ordered after production
            # candidates unless the query is explicitly test-scoped.
            role_bias = -10 if candidate["anchor_role"] == "test_evidence" else 0
            scored.append((score + role_bias, len(matched), qualified, candidate))
        scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
        return [item[3] for item in scored[:limit]]

    def find_symbols_in_file(
        self, path: str, limit: int = 200
    ) -> list[dict[str, object]]:
        rows = self._connection.execute(
            "SELECT * FROM code_symbols WHERE file_path = ? "
            "ORDER BY start_line, end_line LIMIT ?",
            (path.replace("\\", "/"), limit),
        ).fetchall()
        return [dict(row) for row in rows]

    def find_symbols_in_file_page(
        self, path: str, *, limit: int = 200, offset: int = 0
    ) -> list[dict[str, object]]:
        """Return a stable, role-prioritized page of symbols for a source path.

        A source-file query can contain hundreds of state/attribute rows. The
        affected-tests service needs a deterministic way to page through those
        rows without allowing the first page to hide all callable symbols.
        """
        if limit <= 0 or offset < 0:
            raise ValueError("limit must be positive and offset must be non-negative")
        rows = self._connection.execute(
            "SELECT * FROM code_symbols WHERE file_path = ? "
            "ORDER BY CASE kind "
            "WHEN 'file' THEN 0 WHEN 'module' THEN 0 "
            "WHEN 'class' THEN 1 WHEN 'function' THEN 1 WHEN 'method' THEN 1 "
            "WHEN 'type_alias' THEN 1 ELSE 2 END, start_line, end_line, id "
            "LIMIT ? OFFSET ?",
            (path.replace("\\", "/"), limit, offset),
        ).fetchall()
        return [dict(row) for row in rows]

    def snapshot_symbols_for_paths(
        self, paths: Sequence[str]
    ) -> dict[str, list[dict[str, object]]]:
        """Capture the pre-edit symbol table used by later diff attribution."""

        return {
            normalized: self._all_symbols_in_file(normalized)
            for normalized in dict.fromkeys(
                str(path).replace("\\", "/")
                for path in paths
                if str(path).strip()
            )
        }

    def _all_symbols_in_file(self, path: str) -> list[dict[str, object]]:
        rows = self._connection.execute(
            "SELECT * FROM code_symbols WHERE file_path = ? "
            "ORDER BY start_line, end_line, id",
            (path.replace("\\", "/"),),
        ).fetchall()
        return [dict(row) for row in rows]

    def attribute_patch_symbols(
        self,
        patch_text: str,
        before_symbols: dict[str, list[dict[str, object]]],
        *,
        changeset_id: str,
        file_versions: Sequence[dict[str, object]],
    ) -> dict[str, object]:
        """Bind every changed diff line to its pre/post owning declaration.

        The pre-edit records must be captured before PatchEngine writes the
        files. The post-edit records come from the freshly rebuilt index. This
        prevents a plan-declared symbol from masquerading as the symbol that
        the patch actually touched.
        """

        versions = {
            str(item.get("path", "")).replace("\\", "/"): item
            for item in file_versions
            if str(item.get("path", "")).strip()
        }
        files: list[dict[str, object]] = []
        actual_symbols: list[str] = []
        for file_patch in parse_unified_diff(patch_text):
            path = file_patch.path.replace("\\", "/")
            version = versions.get(path, {})
            pre_records = list(before_symbols.get(path, ()))
            post_records = self._all_symbols_in_file(path)
            old_lines, new_lines = _changed_diff_lines(file_patch.hunks)
            indexable = self.is_indexable_source_path(path)
            diagnostics = self.index_diagnostics([path]) if indexable else []
            if indexable:
                before_attribution = _attribute_lines_to_symbols(
                    old_lines, pre_records
                )
                after_attribution = _attribute_lines_to_symbols(
                    new_lines, post_records
                )
            else:
                before_attribution = _path_level_line_attribution(old_lines)
                after_attribution = _path_level_line_attribution(new_lines)

            symbols = list(
                dict.fromkeys(
                    str(symbol)
                    for record in (
                        *before_attribution["lines"],
                        *after_attribution["lines"],
                    )
                    for symbol in record.get("symbols", [])
                    if str(symbol).strip()
                )
            )
            for symbol in symbols:
                if symbol not in actual_symbols:
                    actual_symbols.append(symbol)

            pre_hash = str(version.get("pre_hash") or "").lower() or None
            post_hash = str(version.get("post_hash") or "").lower() or None
            pre_record_hashes = sorted(
                {
                    str(item.get("file_hash", "")).strip().lower()
                    for item in pre_records
                    if str(item.get("file_hash", "")).strip()
                }
            )
            post_record_hashes = sorted(
                {
                    str(item.get("file_hash", "")).strip().lower()
                    for item in post_records
                    if str(item.get("file_hash", "")).strip()
                }
            )
            pre_hash_matches = bool(file_patch.is_create) or (
                bool(pre_hash) and pre_record_hashes == [pre_hash]
            )
            post_hash_matches = bool(post_hash) and post_record_hashes == [post_hash]
            complete = bool(
                not diagnostics
                and (
                    not indexable
                    or (
                        not before_attribution["unattributed_lines"]
                        and not after_attribution["unattributed_lines"]
                        and not before_attribution["ambiguous_lines"]
                        and not after_attribution["ambiguous_lines"]
                        and pre_hash_matches
                        and post_hash_matches
                    )
                )
            )
            files.append(
                {
                    "path": path,
                    "granularity": "symbol" if indexable else "path",
                    "indexable": indexable,
                    "pre_sha256": pre_hash,
                    "post_sha256": post_hash,
                    "pre_index_sha256": pre_record_hashes,
                    "post_index_sha256": post_record_hashes,
                    "pre_index_matches_source": pre_hash_matches,
                    "post_index_matches_source": post_hash_matches,
                    "old_changed_lines": old_lines,
                    "new_changed_lines": new_lines,
                    "before_line_attribution": before_attribution["lines"],
                    "after_line_attribution": after_attribution["lines"],
                    "unattributed_old_lines": before_attribution[
                        "unattributed_lines"
                    ],
                    "unattributed_new_lines": after_attribution[
                        "unattributed_lines"
                    ],
                    "ambiguous_old_lines": before_attribution["ambiguous_lines"],
                    "ambiguous_new_lines": after_attribution["ambiguous_lines"],
                    "actual_symbols": symbols,
                    "index_diagnostics": diagnostics,
                    "complete": complete,
                }
            )
        return {
            "protocol": CHANGED_SYMBOL_ATTRIBUTION_PROTOCOL,
            "changeset_id": str(changeset_id),
            "patch_sha256": hashlib.sha256(patch_text.encode("utf-8")).hexdigest(),
            "files": files,
            "actual_changed_symbols": actual_symbols,
            "complete": bool(files) and all(
                item.get("complete") is True for item in files
            ),
        }

    def find_references(self, symbol: str, limit: int = 100) -> list[dict[str, object]]:
        incoming_clause, incoming_parameters = self._incoming_relationship_match(symbol)
        order = _relationship_order_clause(False)
        order_parameters: tuple[object, ...] = ()
        if "." in symbol:
            order = f"CASE WHEN dst_symbol = ? THEN 0 ELSE 1 END, {order}"
            order_parameters = (symbol,)
        rows = self._connection.execute(
            f"SELECT * FROM code_edges WHERE {incoming_clause} "
            f"ORDER BY {order} LIMIT ?",
            (*incoming_parameters, *order_parameters, limit),
        ).fetchall()
        return [dict(row) for row in rows]

    def find_reference_candidates(self, symbol: str, limit: int = 32) -> dict[str, object]:
        """Return unresolved receiver spellings for navigation, never bound edges.

        Keep this separate from the shared traversal query: suffix discovery
        must not silently widen graph reachability or resolve a receiver by name.
        """
        if limit < 1 or "." not in symbol or symbol.startswith("file:"):
            return {"candidates": [], "truncated": False}
        leaf = symbol.rsplit(".", 1)[-1]
        if not leaf:
            return {"candidates": [], "truncated": False}
        suffix = "." + leaf
        paths = [str(row[0]) for row in self._connection.execute(
            "SELECT DISTINCT file_path FROM code_symbols WHERE qualified_name=? AND kind != 'state' "
            "ORDER BY file_path LIMIT 8", (symbol,)
        )]
        directories = sorted({path.rpartition('/')[0] for path in paths})
        locality, locality_args = [], []
        for directory in directories:
            prefix = directory + '/' if directory else ''
            locality.append("(substr(e.file_path,1,?)=? AND instr(substr(e.file_path,?),'/')=0)")
            locality_args.extend((len(prefix), prefix, len(prefix) + 1))
        # Locality is a navigation ordering hint, never receiver identity.
        nearby = ' OR '.join(locality) or '0'
        rows = self._connection.execute(
            "WITH matches AS (SELECT e.*, "
            f"CASE WHEN {nearby} THEN 0 ELSE 1 END AS navigation_rank, "
            "ROW_NUMBER() OVER (PARTITION BY e.file_path,e.src_symbol "
            "ORDER BY e.line,e.dst_symbol,e.edge_type,e.id) AS owner_row "
            "FROM code_edges e "
            "WHERE substr(e.dst_symbol, -?) = ? AND e.dst_symbol != ? "
            "AND e.edge_type IN ('CALLS', 'TESTS', 'ASYNC_CALLS', 'API_CALLS', 'REFERENCES', 'READS_STATE', 'WRITES_STATE') "
            "AND NOT EXISTS (SELECT 1 FROM code_symbols s WHERE s.qualified_name=e.dst_symbol AND s.kind != 'state') "
            ") SELECT * FROM matches ORDER BY navigation_rank,owner_row, "
            "file_path,src_symbol,line,dst_symbol,edge_type,id LIMIT ?",
            (*locality_args, len(suffix), suffix, symbol, min(limit, 32) + 1),
        ).fetchall()
        return {"candidates": [{k: row[k] for k in row.keys() if k not in {'navigation_rank', 'owner_row'}}
                               for row in rows[:min(limit, 32)]],
                "truncated": len(rows) > min(limit, 32)}

    def find_relationships(
        self,
        symbol: str,
        limit: int = 200,
        *,
        direction: str = "both",
        offset: int = 0,
        prioritize: bool = False,
        deadline: float | None = None,
    ) -> list[dict[str, object]]:
        if direction not in {"incoming", "outgoing", "both"}:
            raise ValueError("direction must be incoming, outgoing, or both")
        if offset < 0 or limit < 1:
            raise ValueError("relationship offset must be non-negative and limit positive")
        if direction != 'outgoing' and '.' not in symbol and '\x00' not in symbol and not symbol.startswith('file:'):
            self._prepare_relationship_destination_lookup(deadline)
        escaped = symbol.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        outgoing_clause = "src_symbol = ? OR src_symbol LIKE ? ESCAPE '\\'"
        outgoing_parameters: tuple[object, ...] = (symbol, f"{escaped}.%")
        incoming_clause, incoming_parameters = self._incoming_relationship_match(symbol)
        if direction == "outgoing":
            where_clause = outgoing_clause
            parameters = outgoing_parameters
        elif direction == "incoming":
            where_clause = incoming_clause
            parameters = incoming_parameters
        else:
            # A bare incoming suffix can force the combined OR to scan every
            # wide edge row. Union matching IDs first so each direction can
            # use its own index, then fetch and rank only the matched rows.
            where_clause = (
                "id IN (SELECT id FROM code_edges WHERE " + outgoing_clause
                + " UNION SELECT id FROM code_edges WHERE " + incoming_clause + ")"
            ) if "." not in symbol and not symbol.startswith("file:") else (
                f"({outgoing_clause}) OR ({incoming_clause})"
            )
            parameters = (*outgoing_parameters, *incoming_parameters)
        order = _relationship_order_clause(prioritize)
        order_parameters: tuple[object, ...] = ()
        if "." in symbol and direction != "outgoing":
            # Rank qualified witnesses before short-name incoming candidates,
            # before LIMIT is applied. L3 can demote candidates, but cannot
            # recover a real edge that a flood of global names has evicted.
            relevant_clause = "dst_symbol = ?"
            order_parameters = (symbol,)
            if direction == "both":
                relevant_clause = f"({outgoing_clause}) OR ({relevant_clause})"
                order_parameters = (*outgoing_parameters, *order_parameters)
            order = f"CASE WHEN {relevant_clause} THEN 0 ELSE 1 END, {order}"
        # Checking only between pages lets one broad suffix query overrun
        # the entire traversal budget. Interrupt SQLite on its owner thread;
        # an interrupted page is not an empty, successfully exhausted page.
        interrupted = False

        def expired() -> bool:
            nonlocal interrupted
            interrupted = deadline is not None and time.monotonic() >= deadline
            return interrupted

        if deadline is not None:
            if expired():
                raise TimeoutError("Relationship query deadline exceeded")
            self._connection.set_progress_handler(expired, 1000)
        try:
            cache = self._query_relationship_ids
            key = (symbol, direction, prioritize)
            entry = cache.get(key) if cache is not None else None
            if entry is None and cache is not None and offset == 0 and len(cache) < 1024:
                capacity = min(4096, 32768 - self._query_relationship_id_count)
                if capacity > 0:
                    # Sorting repeats for every OFFSET page. Keep only IDs in
                    # this request, bounded across all symbols; source rows are
                    # fetched below in the exact original order. Never claim a
                    # bounded prefix is the complete matching relation set.
                    matches = self._connection.execute(
                        f'SELECT id FROM code_edges WHERE {where_clause} '
                        f'ORDER BY {order} LIMIT ?',
                        (*parameters, *order_parameters, capacity + 1),
                    ).fetchall()
                    ids = tuple(int(row['id']) for row in matches[:capacity])
                    entry = (ids, len(matches) <= capacity)
                    cache[key] = entry
                    self._query_relationship_id_count += len(ids)
            if entry is not None:
                ids, complete = entry
                if complete or offset + limit <= len(ids):
                    selected = ids[offset:offset + limit]
                    by_id = {}
                    # Public limits may exceed SQLite's bind-parameter cap.
                    for start in range(0, len(selected), 500):
                        chunk = selected[start:start + 500]
                        marks = ','.join('?' for _ in chunk)
                        for row in self._connection.execute(
                            f'SELECT * FROM code_edges WHERE id IN ({marks})', chunk
                        ):
                            by_id[int(row['id'])] = dict(row)
                    return [by_id[identity] for identity in selected]
            rows = self._connection.execute(
                f"SELECT * FROM code_edges WHERE {where_clause} "
                f"ORDER BY {order} LIMIT ? OFFSET ?",
                (*parameters, *order_parameters, limit, offset),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            if interrupted and getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
                raise TimeoutError("Relationship query deadline exceeded") from exc
            raise
        finally:
            if deadline is not None:
                self._connection.set_progress_handler(None, 0)
        return [dict(row) for row in rows]

    def find_relationship_records(
        self,
        identity: tuple[str, str, str],
    ) -> list[dict[str, object]]:
        """Return exact indexed witnesses for a relationship identity."""

        source, destination, edge_type = identity
        rows = self._connection.execute(
            "SELECT * FROM code_edges WHERE src_symbol = ? AND dst_symbol = ? "
            "AND edge_type = ? ORDER BY file_path, line, file_hash, provenance, confidence",
            (source, destination, edge_type.upper()),
        ).fetchall()
        return [dict(row) for row in rows]

    def find_tests(self, symbol: str, limit: int = 100) -> list[dict[str, object]]:
        incoming_clause, incoming_parameters = self._incoming_relationship_match(symbol)
        rows = self._connection.execute(
            "SELECT * FROM code_edges WHERE edge_type = 'TESTS' AND "
            f"({incoming_clause}) "
            "ORDER BY confidence DESC, file_path, line LIMIT ?",
            (*incoming_parameters, limit),
        ).fetchall()
        return [dict(row) for row in rows]

    def _incoming_relationship_match(
        self, symbol: str,
    ) -> tuple[str, tuple[object, ...]]:
        """Build a bounded incoming-edge query without merging qualified names."""
        if symbol.startswith("file:"):
            # A path is a literal graph identity, not a dotted symbol. Its
            # extension must never turn into an incoming short-name query.
            return "dst_symbol = ?", (symbol,)
        short_name = symbol.rsplit(".", 1)[-1]
        if short_name != symbol:
            clause, parameters = "dst_symbol = ? OR dst_symbol = ?", (symbol, short_name)
        else:
            escaped = (
                symbol.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            )
            lookup = self._query_relationship_destinations
            if lookup is not None and lookup['ready'] and '\x00' not in symbol:
                # Complete destination names include unresolved endpoints too.
                # The original equality/LIKE predicates still decide matches;
                # NOCASE leaf lookup only narrows the covering-index scan.
                clause = (
                    f"dst_symbol IN (SELECT destination FROM temp.{lookup['table']} "
                    "WHERE leaf = ? AND (destination = ? OR destination LIKE ? ESCAPE '\\'))"
                )
                parameters = (symbol, symbol, f"%.{escaped}")
            else:
                clause = (
                    "id IN (SELECT id FROM code_edges WHERE dst_symbol = ? UNION "
                    "SELECT id FROM code_edges WHERE dst_symbol LIKE ? ESCAPE '\\')"
                )
                parameters = (symbol, f"%.{escaped}")
        # Short source spellings of proven builtins are witnesses, not incoming
        # callers of same-named repository declarations. Keep explicit canonical
        # builtin queries useful while filtering before LIMIT/OFFSET is applied.
        builtin_target = symbol if symbol.startswith("builtins.") else ""
        return (
            f"({clause}) AND (provenance != 'python-ast:builtin' OR dst_symbol = ?)",
            (*parameters, builtin_target),
        )

    def _prepare_relationship_destination_lookup(self, deadline: float | None) -> None:
        """Build a complete, request-local suffix accelerator or use old SQL."""
        state = self._query_relationship_destinations
        if state is None or state['attempted']:
            return
        state['attempted'] = True
        limit = time.monotonic() + _QUERY_DESTINATION_PREP_SECONDS
        if deadline is not None:
            limit = min(deadline, limit)
        table = str(state['table'])  # Generated from the live state ID, never input text.
        point = table + '_prepare'
        connection = self._connection
        connection.execute(f'SAVEPOINT {point}')
        try:
            # SELECT DISTINCT already supplies unique destination names. A
            # second full-text B-tree duplicates that work and can consume the
            # preparation budget before the only useful index (leaf) exists.
            connection.execute(f'CREATE TEMP TABLE {table} (destination TEXT, leaf TEXT COLLATE NOCASE)')
            count = size = 0
            cursor = None
            while True:
                if time.monotonic() >= limit:
                    raise TimeoutError('Destination lookup preparation budget exhausted')
                # Interrupt only SELECT work. Interrupting an INSERT can roll
                # back the transaction containing our savepoint in SQLite.
                connection.set_progress_handler(lambda: time.monotonic() >= limit, 1000)
                try:
                    if cursor is None:
                        cursor = connection.execute('SELECT DISTINCT dst_symbol FROM code_edges')
                    rows = cursor.fetchmany(512)
                finally:
                    connection.set_progress_handler(None, 0)
                if not rows:
                    break
                entries = []
                for row in rows:
                    destination = row[0]
                    if not isinstance(destination, str):
                        raise TimeoutError('Destination lookup requires text index data')
                    # SQLite LIKE stops at NUL, while text equality does not.
                    # Keep the full destination for the final predicates and
                    # narrow by its LIKE-visible suffix only. NUL queries use
                    # the original SQL above.
                    leaf = destination.split('\x00', 1)[0].rsplit('.', 1)[-1]
                    count += 1
                    size += len(destination.encode('utf-8')) + len(leaf.encode('utf-8'))
                    if count > _QUERY_DESTINATION_MAX_ROWS or size > _QUERY_DESTINATION_MAX_BYTES:
                        raise TimeoutError('Destination lookup exceeds its row/text budget')
                    entries.append((destination, leaf))
                connection.executemany(f'INSERT INTO temp.{table} VALUES (?, ?)', entries)
            if time.monotonic() >= limit:
                raise TimeoutError('Destination lookup preparation budget exhausted')
            connection.execute(f'CREATE INDEX temp.{table}_leaf ON {table}(leaf)')
            state['ready'] = True
        except (TimeoutError, sqlite3.OperationalError) as exc:
            connection.set_progress_handler(None, 0)
            connection.execute(f'ROLLBACK TO {point}')
            if not isinstance(exc, TimeoutError) and not (
                    getattr(exc, 'sqlite_errorcode', None) == sqlite3.SQLITE_INTERRUPT
                    and time.monotonic() >= limit):
                raise
        except BaseException:
            connection.set_progress_handler(None, 0)
            connection.execute(f'ROLLBACK TO {point}')
            raise
        finally:
            connection.set_progress_handler(None, 0)
            connection.execute(f'RELEASE {point}')

    def test_import_candidates(
        self, paths: Sequence[str], *, deadline: float, limit: int = 4,
    ) -> dict[str, object]:
        from myagent.python_test_imports import test_import_candidates
        return test_import_candidates(self._connection, paths, deadline=deadline, limit=limit)

    def find_dependencies(self, path: str, limit: int = 100) -> list[dict[str, object]]:
        rows = self._connection.execute(
            "SELECT * FROM code_edges WHERE file_path = ? "
            "AND edge_type IN ('IMPORTS', 'DEPENDS_ON') "
            "ORDER BY confidence DESC, line, src_symbol, dst_symbol, edge_type, id LIMIT ?",
            (path.replace("\\", "/"), limit),
        ).fetchall()
        return [dict(row) for row in rows]

    def dependency_page(
        self, path: str, continuation_token: str | None = None,
    ) -> dict[str, object]:
        """Return one bounded page bound to source, graph content and rules."""
        path = path.replace("\\", "/")
        file_row = self._connection.execute(
            "SELECT file_hash FROM code_files WHERE path = ?", (path,),
        ).fetchone()
        if file_row is None:
            raise ValueError("dependency target is not indexed; expand index coverage first")
        file_hash = str(file_row["file_hash"])
        rows = self._connection.execute(
            "SELECT * FROM code_edges WHERE file_path = ? "
            "AND edge_type IN ('IMPORTS', 'DEPENDS_ON') "
            "ORDER BY confidence DESC, line, src_symbol, dst_symbol, edge_type, id",
            (path,),
        ).fetchall()
        dependencies = [dict(row) for row in rows]
        snapshot = dependency_snapshot_digest(
            path, file_hash, CODE_INDEX_DERIVATION_VERSION, dependencies,
        )
        offset = 0
        if continuation_token is not None:
            state = decode_dependency_continuation(continuation_token)
            if state["path"] != path or state["snapshot_sha256"] != snapshot:
                raise ValueError("dependency continuation belongs to a different index snapshot or path")
            offset = state["offset"]
            if offset >= len(dependencies):
                raise ValueError("dependency continuation offset is outside the snapshot")
        page = dependencies[offset:offset + DEPENDENCY_PAGE_SIZE]
        has_more = offset + len(page) < len(dependencies)
        return {
            "dependencies": page, "count": len(page), "truncated": has_more,
            "continuation_token": dependency_continuation(path, snapshot, offset + len(page)) if has_more else None,
            "dependency_page": {
                "protocol": DEPENDENCY_PAGE_PROTOCOL, "offset": offset,
                "page_size": DEPENDENCY_PAGE_SIZE, "returned_count": len(page),
                "total_count": len(dependencies), "has_more": has_more,
                "snapshot_sha256": snapshot, "derivation_version": CODE_INDEX_DERIVATION_VERSION,
            },
        }

    def affected_tests(
        self,
        changed_symbols: Sequence[str] = (),
        changed_paths: Sequence[str] = (),
        *,
        max_nodes: int = 300,
        deadline: float | None = None,
    ) -> dict[str, object]:
        """Select tests with fresh request-local import and candidate caches."""
        previous = self._query_python_imports
        previous_javascript = self._query_javascript_imports
        previous_qualified = self._qualified_symbol_cache
        previous_qualified_rows = self._qualified_symbol_cache_rows
        previous_symbols = self._query_symbols
        previous_endpoints = self._query_python_endpoints
        previous_import_targets = self._query_python_import_targets
        previous_mapped_targets = self._query_python_mapped_targets
        previous_mapped_target_rows = self._query_python_mapped_target_rows
        previous_callable_symbols = self._query_callable_symbols
        previous_relationships = self._query_relationship_ids
        previous_relationship_count = self._query_relationship_id_count
        previous_destinations = self._query_relationship_destinations
        self._query_python_imports = {}
        self._query_javascript_imports = {}
        self._qualified_symbol_cache = {}
        self._qualified_symbol_cache_rows = 0
        self._query_symbols = OrderedDict()
        self._query_python_endpoints = {}
        self._query_python_import_targets = {}
        self._query_python_mapped_targets = {}
        self._query_python_mapped_target_rows = 0
        self._query_callable_symbols = {}
        self._query_relationship_ids = {}
        self._query_relationship_id_count = 0
        destination_lookup = {'attempted': False, 'ready': False}
        destination_lookup['table'] = f'relationship_destinations_{id(destination_lookup)}'
        self._query_relationship_destinations = destination_lookup
        try:
            with self._symbol_leaf_lookup(deadline=deadline):
                return self._affected_tests(
                    changed_symbols, changed_paths, max_nodes=max_nodes, deadline=deadline
                )
        finally:
            self._query_python_imports = previous
            self._query_javascript_imports = previous_javascript
            self._qualified_symbol_cache = previous_qualified
            self._qualified_symbol_cache_rows = previous_qualified_rows
            self._query_symbols = previous_symbols
            self._query_python_endpoints = previous_endpoints
            self._query_python_import_targets = previous_import_targets
            self._query_python_mapped_targets = previous_mapped_targets
            self._query_python_mapped_target_rows = previous_mapped_target_rows
            self._query_callable_symbols = previous_callable_symbols
            self._query_relationship_ids = previous_relationships
            self._query_relationship_id_count = previous_relationship_count
            self._query_relationship_destinations = previous_destinations
            self._connection.execute(f"DROP TABLE IF EXISTS temp.{destination_lookup['table']}")

    def runtime_dependency_candidates(
        self, changed_paths: Sequence[str], *, deadline: float, limit: int = 8,
    ) -> dict[str, object]:
        """Read conditional module-import paths without changing stored facts."""
        from myagent.runtime_dependencies import runtime_dependency_candidates

        return runtime_dependency_candidates(self, changed_paths, deadline=deadline, limit=limit)

    def _affected_tests(
        self,
        changed_symbols: Sequence[str] = (),
        changed_paths: Sequence[str] = (),
        *,
        max_nodes: int = 300,
        deadline: float | None = None,
    ) -> dict[str, object]:
        """Select tests through the indexed relationship graph.

        Traversal follows incoming callers, outgoing downstream edges, and TESTS
        edges. Path heuristics are used only when symbols are unavailable.
        """
        def budget_expired() -> bool:
            return deadline is not None and time.monotonic() >= deadline

        deadline_exceeded = False
        requested_anchors = [
            str(item).strip() for item in changed_symbols if str(item).strip()
        ]
        paths = {str(path).replace("\\", "/") for path in changed_paths}
        if not requested_anchors:
            for path in paths:
                for symbol in self.find_symbols_in_file(path):
                    if is_source_scope_anchor(symbol):
                        requested_anchors.append(str(symbol["qualified_name"]))
        queue: list[str] = []
        ambiguous_endpoints: list[dict[str, object]] = []
        navigation_ambiguities: list[dict[str, object]] = []
        navigation_ambiguity_count = 0
        for anchor in dict.fromkeys(requested_anchors):
            if budget_expired():
                deadline_exceeded = True
                break
            candidates = self._resolve_symbols(anchor)
            resolved, ambiguous = self._resolve_endpoint_candidates(anchor, candidates)
            if ambiguous:
                ambiguous_endpoints.append(
                    {
                        "endpoint": anchor,
                        "candidates": [
                            str(item.get("qualified_name", ""))
                            for item in candidates
                            if item.get("qualified_name")
                        ],
                    }
                )
                continue
            if resolved:
                queue.extend(str(item["qualified_name"]) for item in resolved)
            else:
                queue.append(anchor)
        anchors = list(dict.fromkeys(queue))
        anchor_set = set(anchors)
        queue = AffectedFrontier(anchors, max_nodes)
        seen = queue.started
        tests: set[str] = set()
        direct_tests: set[str] = set()
        path_tests: set[str] = set()
        regression_tests: set[str] = set()
        # Keep a per-test explanation alongside the aggregate path set.  The
        # aggregate is convenient for runners, but by itself cannot prove
        # that a test was selected from the relationship graph rather than a
        # filename heuristic.  Records are deliberately small and contain
        # only indexed edge data so they can be persisted in review packets.
        test_selection_evidence: dict[str, list[dict[str, object]]] = {}
        traversed: list[dict[str, object]] = []
        relationship_limit_hit = False
        unresolved_endpoints: list[dict[str, object]] = []
        # Ambiguities are retained for audit, but test-local and TESTS-edge
        # spellings are navigation hints rather than production boundaries.
        navigation_ambiguities: list[dict[str, object]] = []
        # Inspect initial-scope incoming test/import witnesses in batches.
        # This is one-hop graph work, not 135 separately expanded BFS nodes.
        # It prevents a source file's many declarations from starving both
        # direct evidence and the reserved discovered-node frontier.
        direct_scan_pages = 0
        direct_scan_edges = 0
        direct_scan_complete = True
        # Read complete identities before broad leaf spellings. In a large
        # polyglot repository a method leaf (String/load/value) can have
        # thousands of unrelated test edges before the first relevant row.
        # Keep a time share for BFS even when that secondary scan is noisy.
        canonical_names = sorted(anchor_set)
        short_names = sorted({name.rsplit('.', 1)[-1] for name in anchors} - anchor_set)
        lookup_chunks = [
            names[offset:offset + 200]
            for names in (canonical_names, short_names)
            for offset in range(0, len(names), 200)
        ]
        direct_edge_budget = max_nodes * 200
        direct_started = time.monotonic()
        direct_deadline = (
            direct_started + max(0.0, deadline - direct_started) * 0.5
            if deadline is not None else None
        )
        direct_scan_budget_exceeded = False
        for names in lookup_chunks:
            placeholders = ','.join('?' for _ in names)
            cursor = 0
            while True:
                direct_scan_budget_exceeded = direct_deadline is not None and time.monotonic() >= direct_deadline
                if budget_expired() or direct_scan_budget_exceeded or direct_scan_edges >= direct_edge_budget:
                    direct_scan_complete = False
                    deadline_exceeded = budget_expired()
                    relationship_limit_hit = direct_scan_edges >= direct_edge_budget
                    break
                rows = self._connection.execute(
                    f"SELECT * FROM code_edges WHERE edge_type IN ('TESTS','IMPORTS') "
                    f"AND dst_symbol IN ({placeholders}) AND id > ? ORDER BY id LIMIT 200",
                    (*names, cursor),
                ).fetchall()
                direct_scan_pages += 1
                if not rows:
                    break
                for raw in rows:
                    if direct_deadline is not None and time.monotonic() >= direct_deadline:
                        direct_scan_budget_exceeded = True
                        direct_scan_complete = False
                        break
                    if budget_expired():
                        deadline_exceeded = True
                        direct_scan_complete = False
                        break
                    cursor = int(raw['id'])
                    direct_scan_edges += 1
                    edge = dict(raw)
                    test_path = str(edge['file_path'])
                    if not _is_test_path(test_path):
                        continue
                    destination = str(edge['dst_symbol'])
                    # A destination that is already one of the request's
                    # canonical anchors is proven by the query scope itself.
                    # Avoid repeating file-context/import resolution for every
                    # TESTS edge in large repositories; short or non-canonical
                    # spellings still use the conservative resolver below.
                    if destination in anchor_set:
                        contextual = None
                        candidates = [{"qualified_name": destination}]
                    else:
                        contextual = self._contextual_endpoint_candidates(edge, destination)
                        candidates = contextual if contextual is not None else self._resolve_symbols(destination)
                    resolved, ambiguous = self._resolve_endpoint_candidates(destination, candidates)
                    identities = {str(row['qualified_name']) for row in resolved}
                    matched = identities & anchor_set
                    if ambiguous or len(identities) != 1 or not matched:
                        continue
                    canonical = next(iter(matched))
                    matches, _ambiguity = self._slice_edge_matches(edge, canonical, 'incoming')
                    if not matches:
                        continue
                    tests.add(test_path)
                    direct_tests.add(test_path)
                    records = test_selection_evidence.setdefault(test_path, [])
                    # Repeated calls to one target in a test file do not need
                    # hundreds of duplicate proofs before other files get one.
                    if any(record.get('target_symbol') == canonical and record.get('selection') == 'direct' for record in records):
                        continue
                    evidence = {
                        'source_symbol': str(edge['src_symbol']), 'target_symbol': canonical,
                        'original_target_symbol': destination, 'edge_type': str(edge['edge_type']),
                        'file_path': test_path, 'file_hash': str(edge['file_hash']),
                        'line': int(edge['line']), 'traversal_root': canonical, 'selection': 'direct',
                        'resolution_method': 'file_context' if contextual is not None else 'indexed_identity',
                    }
                    records.append(evidence)
                    traversed.append(edge)
                if deadline_exceeded or direct_scan_budget_exceeded or len(rows) < 200:
                    break
            if not direct_scan_complete:
                break
        direct_scan_latency_ms = round((time.monotonic() - direct_started) * 1000, 3)
        relationship_pages = 0
        max_pages = max_nodes * 8
        # When the bounded direct scan already found a large, complete set of
        # TESTS/IMPORTS witnesses, broad multi-hop expansion has sharply
        # diminishing value on large repositories: it spends the remaining
        # deadline walking framework hubs and produces mostly ambiguous edges.
        # Keep the result explicitly bounded and let callers opt into a deeper
        # task slice when they need fan-out exploration.
        direct_heavy_short_circuit = bool(
            direct_scan_complete
            and max_nodes >= 32
            and len(direct_tests) >= 32
            and direct_scan_edges >= 32
        )
        direct_heavy_fanout_truncated = False
        if direct_heavy_short_circuit:
            # Preserve a small amount of multi-hop recall for callers that
            # need path-level candidates, while preventing a large direct
            # witness set from handing the entire request to framework hubs.
            fanout_deadline = time.monotonic() + 2.0
            if deadline is not None:
                fanout_deadline = min(deadline, fanout_deadline)
        else:
            fanout_deadline = deadline
        while queue and relationship_pages < max_pages and not deadline_exceeded:
            if fanout_deadline is not None and time.monotonic() >= fanout_deadline:
                if direct_heavy_short_circuit and (deadline is None or fanout_deadline < deadline):
                    direct_heavy_fanout_truncated = True
                else:
                    deadline_exceeded = True
                break
            page = queue.pop_page()
            if page is None:
                break
            symbol, offset = page
            relationship_pages += 1

            # A source module can be consumed through its package entry point
            # without importing the internal module directly.  This is common
            # for integration tests (for example a playground config imports
            # ``vite`` while the changed node lives below ``packages/vite``).
            # Package ownership is a bounded bridge: inspect only direct
            # package consumers and never walk the package's broad containment
            # fan-out as ordinary runtime code.
            if symbol.startswith("package:") and offset == 0:
                package_name = symbol[len("package:"):]
                consumer_rows = self._package_consumer_edges(package_name)
                for raw_consumer in consumer_rows:
                    if budget_expired():
                        deadline_exceeded = True
                        break
                    edge = dict(raw_consumer)
                    consumer_path = str(edge.get("file_path", ""))
                    for test_path in self._package_harness_test_paths(consumer_path):
                        tests.add(test_path)
                        path_tests.add(test_path)
                        records = test_selection_evidence.setdefault(test_path, [])
                        evidence = {
                            "source_symbol": str(edge.get("src_symbol", "")),
                            "target_symbol": symbol,
                            "original_target_symbol": str(edge.get("dst_symbol", "")),
                            "edge_type": str(edge.get("edge_type", "IMPORTS")),
                            # The witness is the consumer/config source, not
                            # the test filename selected by the harness.
                            "file_path": consumer_path,
                            "file_hash": str(edge.get("file_hash", "")),
                            "line": int(edge.get("line", 0) or 0),
                            "traversal_root": symbol,
                            "selection": "path",
                            "evidence_class": "package_consumer",
                            "resolution_method": "package_consumer_harness",
                        }
                        if evidence not in records:
                            records.append(evidence)
                    if edge not in traversed:
                        traversed.append(edge)
                if deadline_exceeded:
                    break
                continue
            try:
                relationships = self.find_relationships(
                    symbol, limit=201, offset=offset, prioritize=True,
                    deadline=fanout_deadline,
                )
            except TimeoutError:
                # Preserve completed direct witnesses, but keep this page
                # pending and expose truncation instead of claiming no edges.
                queue.resume(symbol, offset)
                if direct_heavy_short_circuit and (deadline is None or fanout_deadline < deadline):
                    direct_heavy_fanout_truncated = True
                else:
                    deadline_exceeded = True
                break
            if len(relationships) > 200:
                queue.resume(symbol, offset + 200)
            for edge in relationships[:200]:
                if budget_expired():
                    deadline_exceeded = True
                    break
                matches_symbol, ambiguous_match = self._slice_edge_matches(
                    edge, symbol, "both"
                )
                if ambiguous_match is not None:
                    if self._is_navigation_ambiguity(ambiguous_match):
                        navigation_ambiguity_count += 1
                        if (
                            ambiguous_match not in navigation_ambiguities
                            and len(navigation_ambiguities)
                            < TASK_SLICE_NAVIGATION_SAMPLE_LIMIT
                        ):
                            navigation_ambiguities.append(ambiguous_match)
                    elif ambiguous_match not in ambiguous_endpoints:
                        ambiguous_endpoints.append(ambiguous_match)
                    continue
                if not matches_symbol:
                    continue
                traversed.append(edge)
                edge_type = str(edge.get("edge_type", ""))
                src = str(edge.get("src_symbol", ""))
                dst = str(edge.get("dst_symbol", ""))
                if edge_type == "PACKAGE_CONTAINS":
                    # The reverse ownership edge is the only package bridge
                    # needed here. Once the package node is reached, the
                    # bounded consumer probe above handles its integration
                    # tests without expanding every package member.
                    if src.startswith("package:") and not symbol.startswith("package:"):
                        # Package consumers are the only bounded bridge from
                        # an internal implementation to public/integration
                        # tests. Put this boundary ahead of ordinary
                        # discovered symbols so a large source file's
                        # declaration fan-out cannot starve it.
                        queue.append_priority(src)
                    continue
                if edge.get("provenance") == "python-ast:mutated-standard-type":
                    unresolved = {
                        "endpoint": dst, "source": src, "edge_type": edge_type,
                        "file_path": str(edge.get("file_path", "")),
                        "line": int(edge.get("line", 0) or 0),
                        "reason": "standard namespace or type is explicitly mutated in this source",
                    }
                    if unresolved not in unresolved_endpoints:
                        unresolved_endpoints.append(unresolved)
                    continue
                if edge_type.upper() in {"UNRESOLVED_EVENT", "UNRESOLVED_STATE"}:
                    unresolved = {
                        "endpoint": dst,
                        "source": src,
                        "edge_type": edge_type.upper(),
                        "file_path": str(edge.get("file_path", "")),
                        "line": int(edge.get("line", 0) or 0),
                        "reason": str(edge.get("provenance", "")),
                    }
                    if unresolved not in unresolved_endpoints:
                        unresolved_endpoints.append(unresolved)
                    # The boundary is known, but there is no safe target to
                    # traverse for test selection.
                    continue
                if edge_type.upper() == "RAISES" and dst.startswith("<"):
                    unresolved = {
                        "endpoint": dst,
                        "source": src,
                        "edge_type": "RAISES",
                        "file_path": str(edge.get("file_path", "")),
                        "line": int(edge.get("line", 0) or 0),
                        "reason": "exception value has no proven static type",
                    }
                    if unresolved not in unresolved_endpoints:
                        unresolved_endpoints.append(unresolved)
                    continue
                if ":local-parameter" in str(edge.get("provenance", "")):
                    unresolved_endpoints.append({
                        "endpoint": dst, "source": src, "edge_type": edge_type,
                        "file_path": str(edge.get("file_path", "")),
                        "line": int(edge.get("line", 0) or 0),
                        "reason": "callback parameter has no proven runtime target",
                    })
                    continue
                if ":destructured-reference" in str(edge.get("provenance", "")):
                    # The fallback analyzer keeps the source spelling (for
                    # example ``confirm``) as evidence.  It may only affect
                    # traversal when a separate, statically proven binding
                    # edge exists for the same call site; otherwise resolving
                    # the short spelling globally would select an unrelated
                    # same-named function/test.
                    if not self._destructured_reference_has_target(edge):
                        unresolved = {
                            "endpoint": dst,
                            "source": src,
                            "edge_type": edge_type,
                            "file_path": str(edge.get("file_path", "")),
                            "line": int(edge.get("line", 0) or 0),
                            "reason": "local binding has no unique static returned target",
                        }
                        if unresolved not in unresolved_endpoints:
                            unresolved_endpoints.append(unresolved)
                    continue
                if edge_type == "TESTS" or (
                    edge_type == "IMPORTS"
                    and _is_test_path(str(edge.get("file_path", "")))
                ):
                    test_path = str(edge.get("file_path", ""))
                    if not _is_test_path(test_path):
                        continue
                    tests.add(test_path)
                    (direct_tests if symbol in anchor_set else path_tests).add(test_path)
                    evidence = {
                        "source_symbol": src,
                        "target_symbol": dst,
                        "edge_type": edge_type,
                        "file_path": str(edge.get("file_path", "")),
                        "line": int(edge.get("line", 0) or 0),
                        "traversal_root": symbol,
                        "selection": "direct" if symbol in anchor_set else "path",
                    }
                    records = test_selection_evidence.setdefault(test_path, [])
                    if evidence not in records:
                        records.append(evidence)
                else:
                    # Test impact is a graph problem, not a same-file or
                    # direct-caller lookup. Continue across relationship kinds
                    # that can carry a user-visible effect through the stack.
                    traversable = {
                        "CALLS", "REFERENCES", "IMPORTS", "READS_STATE", "WRITES_STATE",
                        "API_CALLS", "ROUTES_TO", "PUBLISHES", "CONSUMES", "ASYNC_CALLS",
                        "BINDS_EVENT", "READS_DB", "WRITES_DB", "READS_CACHE",
                        "WRITES_CACHE", "INVALIDATES_CACHE", "USES_CONFIG",
                        "RAISES", "HANDLES", "INHERITS", "IMPLEMENTS", "OVERRIDES",
                    }
                    if edge_type not in traversable:
                        continue
                    for endpoint in (src, dst):
                        if budget_expired():
                            deadline_exceeded = True
                            break
                        if not endpoint or endpoint == symbol:
                            continue
                        # Keep the same repository-boundary semantics as
                        # task_slice: runtime/library hubs are evidence on the
                        # edge, but they cannot become ambiguous test-impact
                        # traversal roots. Otherwise affected_tests would
                        # reintroduce Promise/Object/receiver noise filtered
                        # from the primary task graph.
                        index_alias = self._module_index_alias(endpoint)
                        if index_alias:
                            queue.append(index_alias)
                            continue
                        if self._is_non_traversable_external_hub(endpoint, edge):
                            continue
                        contextual = self._lexical_endpoint_candidates(edge, src, endpoint)
                        if contextual is None:
                            contextual = self._contextual_endpoint_candidates(edge, endpoint)
                        candidates = (
                            contextual
                            if contextual is not None
                            else self._resolve_symbols(endpoint)
                        )
                        resolved, ambiguous = self._resolve_endpoint_candidates(
                            endpoint, candidates
                        )
                        boundary = self._traversal_identity_boundary(edge, endpoint, resolved or candidates)
                        if boundary is not None:
                            if boundary not in unresolved_endpoints:
                                unresolved_endpoints.append(boundary)
                            continue
                        if ambiguous:
                            if self._has_typed_call_resolution(edge, endpoint):
                                continue
                            record = {
                                "endpoint": endpoint,
                                "candidates": [
                                    str(item.get("qualified_name", ""))
                                    for item in candidates
                                    if item.get("qualified_name")
                                ],
                                # Keep the source location with the ambiguity
                                # so a later bounded probe can prove this
                                # exact edge rather than globally selecting a
                                # same-named symbol.
                                "source": str(edge.get("src_symbol", "")),
                                "file_path": str(edge.get("file_path", "")),
                                "line": int(edge.get("line", 0) or 0),
                                "edge_type": str(edge.get("edge_type", "")).upper(),
                            }
                            if self._is_navigation_ambiguity(record, edge=edge, candidates=candidates):
                                navigation_ambiguity_count += 1
                                if (
                                    record not in navigation_ambiguities
                                    and len(navigation_ambiguities)
                                    < TASK_SLICE_NAVIGATION_SAMPLE_LIMIT
                                ):
                                    navigation_ambiguities.append(record)
                            elif record not in ambiguous_endpoints:
                                ambiguous_endpoints.append(record)
                            continue
                        if resolved:
                            queue.extend(
                                str(item["qualified_name"])
                                for item in resolved
                                if str(item["qualified_name"]) not in seen
                            )
                        elif (
                            contextual is not None
                            and self._is_static_rust_path_edge(edge, endpoint)
                        ):
                            unresolved = {
                                "endpoint": endpoint,
                                "source": src,
                                "edge_type": edge_type,
                                "file_path": str(edge.get("file_path", "")),
                                "line": int(edge.get("line", 0) or 0),
                                "reason": "explicit Rust path has no indexed target",
                            }
                            if unresolved not in unresolved_endpoints:
                                unresolved_endpoints.append(unresolved)
                        elif (
                            endpoint not in seen
                            and _should_expand_unresolved_endpoint(endpoint)
                        ):
                            queue.append(endpoint)
                    if deadline_exceeded:
                        break
                if deadline_exceeded:
                    break
            if deadline_exceeded:
                break
        # Include conventional path tests as a safe fallback and regression set.
        if not deadline_exceeded:
            for path in sorted(paths):
                if budget_expired():
                    deadline_exceeded = True
                    break
                stem = Path(path).stem.lower()
                compact_stem = stem.replace("_", "")
                rows = self._connection.execute(
                    "SELECT DISTINCT file_path FROM code_symbols "
                    "WHERE instr(lower(file_path), ?) > 0 "
                    "OR instr(lower(file_path), ?) > 0",
                    (stem, compact_stem),
                ).fetchall()
                candidates = {
                    str(row["file_path"])
                    for row in rows
                    if _is_test_path(str(row["file_path"]))
                }
                tests.update(candidates)
                regression_tests.update(candidates)
                for test_path in sorted(candidates):
                    records = test_selection_evidence.setdefault(test_path, [])
                    fallback = {
                        "source_symbol": None,
                        "target_symbol": None,
                        "edge_type": "PATH_HEURISTIC",
                        "file_path": path,
                        "line": 0,
                        "traversal_root": path,
                        "selection": "regression",
                        "reason": "test path shares the changed file stem",
                    }
                    if fallback not in records:
                        records.append(fallback)
        # A path test is any graph-discovered test that was not directly attached
        # to an edited symbol; regression tests are the conventional fallback set.
        path_tests.update(tests - direct_tests - regression_tests)
        return {
            "changed_symbols": list(dict.fromkeys(anchors)),
            "changed_paths": sorted(paths),
            "tests": sorted(item for item in tests if item),
            "direct_tests": sorted(item for item in direct_tests if item),
            "path_tests": sorted(item for item in path_tests if item),
            "regression_tests": sorted(item for item in regression_tests if item),
            "test_selection_evidence": {
                path: records[:20]
                for path, records in sorted(test_selection_evidence.items())
                if path
            },
            "traversed_relationships": traversed[: max_nodes * 4],
            "truncated": bool(
                queue or ambiguous_endpoints or relationship_limit_hit
                or unresolved_endpoints
                or deadline_exceeded
                or not direct_scan_complete
                or direct_heavy_short_circuit
                or len(traversed) > max_nodes * 4
            ),
            "deadline_exceeded": deadline_exceeded,
            "expanded_node_count": len(seen),
            "direct_scan_complete": direct_scan_complete,
            "direct_scan_budget_exceeded": direct_scan_budget_exceeded,
            "direct_scan_pages": direct_scan_pages,
            "direct_scan_edges": direct_scan_edges,
            "direct_scan_latency_ms": direct_scan_latency_ms,
            "relationship_pages": relationship_pages,
            "pending_adjacency_pages": len(queue.pages),
            "pending_root_count": len(queue.roots),
            "pending_discovered_count": len(queue.discovered),
            "direct_heavy_short_circuit": direct_heavy_short_circuit,
            "direct_heavy_fanout_truncated": direct_heavy_fanout_truncated,
            "ambiguous_endpoints": ambiguous_endpoints,
            "navigation_ambiguities": navigation_ambiguities,
            "navigation_ambiguity_count": navigation_ambiguity_count,
            "unresolved_endpoints": unresolved_endpoints,
        }

    def _package_consumer_edges(self, package_name: str) -> list[dict[str, object]]:
        """Return direct source consumers of a package identity.

        Import edges keep the source spelling (``vite``), while package
        ownership uses ``package:vite``.  Resolve that boundary explicitly so
        integration harnesses can be reported without treating the package as
        an unbounded graph hub.
        """
        normalized = str(package_name).strip()
        if not normalized:
            return []
        rows = self._connection.execute(
            "SELECT * FROM code_edges WHERE edge_type IN ('IMPORTS','DEPENDS_ON') "
            "AND (dst_symbol = ? OR dst_symbol = ?) "
            "ORDER BY file_path, line, src_symbol, id",
            (normalized, f"package:{normalized}"),
        ).fetchall()
        return [dict(row) for row in rows]

    def _package_harness_test_paths(self, consumer_path: str) -> list[str]:
        """Map a package consumer/config to tests in the same local harness."""
        normalized = str(consumer_path).replace("\\", "/").strip("/")
        if not normalized:
            return []
        name = Path(normalized).name.casefold()
        # Monorepos often expose a changed internal package through a public
        # package whose own test package imports that public entry point. A
        # package.json under ``test/`` is a bounded harness root: return only
        # test files below that package, never the entire repository.
        if name == "package.json" and normalized.startswith("test/"):
            parent = normalized.rsplit("/", 1)[0]
            rows = self._connection.execute(
                "SELECT path FROM code_files WHERE path LIKE ? ORDER BY path",
                (parent + "/test/%",),
            ).fetchall()
            return [
                str(row["path"])
                for row in rows
                if _is_test_path(str(row["path"]))
                and (
                    ".test." in Path(str(row["path"])).name.casefold()
                    or ".spec." in Path(str(row["path"])).name.casefold()
                    or Path(str(row["path"])).name.casefold().startswith("test_")
                )
            ]
        if _is_test_path(normalized):
            return [normalized]
        if not (name.startswith("vite.config.") or name in {"vitest.config.ts", "vitest.config.js"}):
            return []
        parent = normalized.rsplit("/", 1)[0] if "/" in normalized else ""
        if not parent:
            return []
        prefix = parent + "/"
        rows = self._connection.execute(
            "SELECT path FROM code_files WHERE path LIKE ? ORDER BY path",
            (prefix + "%",),
        ).fetchall()
        return [
            str(row["path"])
            for row in rows
            if _is_test_path(str(row["path"]))
        ]

    def impact(self, symbol: str) -> dict[str, object]:
        definitions = self.find_symbols(symbol)
        references = self.find_references(symbol)
        files = sorted(
            {str(item["file_path"]) for item in definitions}
            | {str(item["file_path"]) for item in references}
        )
        tests = [path for path in files if _is_test_path(path)]
        return {
            "symbol": symbol,
            "definitions": definitions,
            "references": references,
            "files": files,
            "tests": tests,
        }

    def task_slice(
        self,
        anchors: Sequence[str],
        *,
        max_depth: int = 3,
        max_edges: int = 500,
        direction: str = "both",
        follow_runtime_flows: bool = False,
        continuation_token: str | None = None,
    ) -> dict[str, object]:
        if max_depth < 0 or max_edges < 1:
            raise ValueError("task slice limits must be positive")
        if direction not in {"incoming", "outgoing", "both"}:
            raise ValueError("direction must be incoming, outgoing, or both")
        queue: list[tuple[str, int]] = []
        symbols: list[dict[str, object]] = []
        seen_symbols: set[tuple[str, str, int]] = set()
        ambiguous_anchors: list[dict[str, object]] = []
        relationships: list[dict[str, object]] = []
        seen_edges: set[int | tuple[object, ...]] = set()
        seen_nodes: dict[str, int] = {}
        ambiguous_endpoints: list[dict[str, object]] = []
        unresolved_endpoints: list[dict[str, object]] = []
        external_endpoints: list[dict[str, object]] = []
        # Keep navigation-only ambiguity separate from blocking production
        # ambiguity. This state is carried through every continuation page.
        navigation_ambiguities: list[dict[str, object]] = []
        navigation_ambiguity_count = 0
        exception_hub_cache: dict[str, bool] = {}
        relationship_hub_cache: dict[str, bool] = {}
        relationship_offsets: dict[str, int] = {}
        pending_nodes: list[tuple[str, int]] = []
        page_index = 0
        normalized_anchors = [str(item) for item in anchors]
        index_fingerprint = self.index_fingerprint()
        continuation_fingerprint = self._task_slice_index_fingerprint()
        if continuation_token:
            state = _decode_task_slice_continuation(continuation_token)
            if state["index_fingerprint"] != continuation_fingerprint:
                raise ValueError(
                    "task slice continuation belongs to a different index snapshot"
                )
            expected = {
                "anchors": normalized_anchors,
                "max_depth": max_depth,
                "max_edges": max_edges,
                "direction": direction,
                "follow_runtime_flows": follow_runtime_flows,
                "relationship_order": TASK_SLICE_RELATIONSHIP_ORDER_VERSION,
            }
            actual = {
                key: state[key]
                for key in expected
            }
            if actual != expected:
                raise ValueError(
                    "task slice continuation parameters do not match the original page"
                )
            queue = [
                (str(identifier), int(depth))
                for identifier, depth in state["queue"]
            ]
            page_index = int(state["page_index"]) + 1
            cursor = int(state["cursor"])
            seen_symbols = {
                (str(item[0]), str(item[1]), int(item[2]))
                for item in state["seen_symbols"]
            }
            ambiguous_anchors = list(state["ambiguous_anchors"])
            ambiguous_endpoints = list(state["ambiguous_endpoints"])
            navigation_ambiguities = list(state.get("navigation_ambiguities", []))
            navigation_ambiguity_count = int(
                state.get("navigation_ambiguity_count", len(navigation_ambiguities))
            )
            unresolved_endpoints = list(state["unresolved_endpoints"])
            external_endpoints = list(state.get("external_endpoints", []))
            seen_nodes = {
                str(identifier): int(depth)
                for identifier, depth in state["seen_nodes"].items()
            }
            seen_edges = {
                _decode_task_slice_edge_key(item)
                for item in state["seen_edges"]
            }
            exception_hub_cache = {
                str(key): bool(value)
                for key, value in state["exception_hub_cache"].items()
            }
            relationship_hub_cache = {
                str(key): bool(value)
                for key, value in state["relationship_hub_cache"].items()
            }
            relationship_offsets = {
                str(key): int(value)
                for key, value in state["relationship_offsets"].items()
            }
            pending_nodes = [
                (str(identifier), int(depth))
                for identifier, depth in state["pending_nodes"]
            ]
        else:
            cursor = 0
            for anchor in anchors:
                matches = self._resolve_symbols(anchor)
                resolved, ambiguous = self._resolve_endpoint_candidates(anchor, matches)
                if ambiguous:
                    ambiguous_anchors.append(
                        {
                            "endpoint": str(anchor),
                            "candidates": [
                                str(item.get("qualified_name", ""))
                                for item in matches
                                if item.get("qualified_name")
                            ],
                        }
                    )
                if resolved:
                    for match in resolved:
                        queue.append((str(match["qualified_name"]), 0))
                        self._add_slice_symbol(match, symbols, seen_symbols)
                elif anchor.strip():
                    # An unresolved endpoint can still be queried. An ambiguous
                    # short name cannot: doing so would merge unrelated symbols.
                    if not ambiguous:
                        queue.append((anchor.strip(), 0))
        truncated = False
        while pending_nodes or cursor < len(queue):
            is_resume = bool(pending_nodes)
            if is_resume:
                identifier, depth = pending_nodes.pop(0)
            else:
                identifier, depth = queue[cursor]
                cursor += 1
            previous_depth = seen_nodes.get(identifier)
            if not is_resume and previous_depth is not None and previous_depth <= depth:
                continue
            seen_nodes[identifier] = depth
            relationship_offset = relationship_offsets.get(identifier, 0)
            source_batches: list[tuple[str, list[dict[str, object]]]] = []
            if follow_runtime_flows and direction == "outgoing":
                # Stored CONSUMES/HANDLES edges describe ownership
                # (consumer/handler -> event/exception), not execution from a
                # registration method into the event. They enter a forward
                # flow only when traversal reaches the event/exception node.
                outgoing_key = f"{identifier}|outgoing"
                runtime_key = f"{identifier}|runtime-incoming"
                outgoing_related = self.find_relationships(
                    identifier,
                    limit=max_edges + 1,
                    direction="outgoing",
                    offset=relationship_offsets.get(
                        outgoing_key, relationship_offset
                    ),
                    prioritize=True,
                )
                incoming_related = [
                    {
                        **edge,
                        "flow_direction": "dst_to_src",
                    }
                    for edge in self.find_relationships(
                        identifier,
                        limit=max_edges + 1,
                        direction="incoming",
                        offset=relationship_offsets.get(runtime_key, 0),
                        prioritize=True,
                    )
                    if str(edge.get("edge_type", "")).upper()
                    in {"CONSUMES", "HANDLES"}
                    and _relationship_endpoint_matches(
                        str(edge.get("dst_symbol", "")), identifier
                    )
                ]
                source_batches = [
                    (outgoing_key, outgoing_related),
                    (runtime_key, incoming_related),
                ]
            else:
                related = self.find_relationships(
                    identifier,
                    limit=max_edges + 1,
                    direction=direction,
                    offset=relationship_offset,
                    prioritize=True,
                )
                source_batches = [(identifier, related)]
            related_pairs = [
                (source_key, edge)
                for source_key, batch in source_batches
                for edge in batch
            ]
            source_more = any(len(batch) >= max_edges + 1 for _key, batch in source_batches)
            consumed_from_node = 0
            consumed_by_source: dict[str, int] = {}
            for source_key, edge in related_pairs:
                if len(relationships) >= max_edges:
                    truncated = True
                    pending_nodes.insert(0, (identifier, depth))
                    break
                consumed_by_source[source_key] = consumed_by_source.get(source_key, 0) + 1
                consumed_from_node += 1
                if (
                    follow_runtime_flows
                    and direction == "outgoing"
                    and source_key.endswith("|outgoing")
                    and str(edge.get("edge_type", "")).upper()
                    in {"CONSUMES", "HANDLES"}
                ):
                    continue
                matches_identifier, ambiguous_match = self._slice_edge_matches(
                    edge, identifier, direction
                )
                if ambiguous_match is not None:
                    if self._is_navigation_ambiguity(ambiguous_match):
                        navigation_ambiguity_count += 1
                        if (
                            ambiguous_match not in navigation_ambiguities
                            and len(navigation_ambiguities)
                            < TASK_SLICE_NAVIGATION_SAMPLE_LIMIT
                        ):
                            navigation_ambiguities.append(ambiguous_match)
                    elif ambiguous_match not in ambiguous_endpoints:
                        ambiguous_endpoints.append(ambiguous_match)
                    continue
                if not matches_identifier:
                    continue
                edge_key: int | tuple[object, ...] = int(edge["id"]) if "id" in edge else (
                    edge["src_symbol"], edge["dst_symbol"], edge["edge_type"],
                    edge["file_path"], edge["line"],
                )
                if edge_key in seen_edges:
                    continue
                seen_edges.add(edge_key)
                relationships.append(edge)
                if ":local-parameter" in str(edge.get("provenance", "")):
                    unresolved_endpoints.append({
                        "endpoint": str(edge.get("dst_symbol", "")),
                        "source": str(edge.get("src_symbol", "")),
                        "edge_type": str(edge.get("edge_type", "")), "depth": depth,
                        "file_path": str(edge.get("file_path", "")),
                        "line": int(edge.get("line", 0) or 0),
                        "reason": "callback parameter has no proven runtime target",
                    })
                    continue
                if ":destructured-reference" in str(edge.get("provenance", "")):
                    # Raw local spelling is useful evidence, but must not
                    # resolve through global same-name lookup. A separately
                    # proven alias edge carries the concrete execution target.
                    if not self._destructured_reference_has_target(edge):
                        unresolved = {
                            "endpoint": str(edge.get("dst_symbol", "")),
                            "source": str(edge.get("src_symbol", "")),
                            "edge_type": str(edge.get("edge_type", "")),
                            "depth": depth,
                            "file_path": str(edge.get("file_path", "")),
                            "line": int(edge.get("line", 0) or 0),
                            "reason": "local binding has no unique static returned target",
                        }
                        if unresolved not in unresolved_endpoints:
                            unresolved_endpoints.append(unresolved)
                    continue
                if str(edge.get("edge_type", "")).upper() in {"UNRESOLVED_EVENT", "UNRESOLVED_STATE"}:
                    unresolved = {
                        "endpoint": str(edge.get("dst_symbol", "")),
                        "source": str(edge.get("src_symbol", "")),
                        "edge_type": str(edge.get("edge_type", "")).upper(),
                        "depth": depth,
                        "file_path": str(edge.get("file_path", "")),
                        "line": int(edge.get("line", 0) or 0),
                        "reason": str(edge.get("provenance", "")),
                    }
                    if unresolved not in unresolved_endpoints:
                        unresolved_endpoints.append(unresolved)
                    # An unresolved event is evidence that the boundary was
                    # found, not a symbol that can safely be expanded.
                    continue
                if (
                    str(edge.get("edge_type", "")).upper() == "RAISES"
                    and str(edge.get("dst_symbol", "")).startswith("<")
                ):
                    unresolved = {
                        "endpoint": str(edge.get("dst_symbol", "")),
                        "source": str(edge.get("src_symbol", "")),
                        "edge_type": "RAISES",
                        "depth": depth,
                        "file_path": str(edge.get("file_path", "")),
                        "line": int(edge.get("line", 0) or 0),
                        "reason": "exception value has no proven static type",
                    }
                    if unresolved not in unresolved_endpoints:
                        unresolved_endpoints.append(unresolved)
                    continue
                if str(edge.get("provenance", "")) in {
                    "python-ast:ambiguous-standard-type", "python-ast:mutated-standard-type",
                }:
                    unresolved = {
                        "endpoint": str(edge.get("dst_symbol", "")),
                        "source": str(edge.get("src_symbol", "")),
                        "edge_type": str(edge.get("edge_type", "")),
                        "depth": depth,
                        "file_path": str(edge.get("file_path", "")),
                        "line": int(edge.get("line", 0) or 0),
                        "reason": "standard namespace or type is explicitly mutated in this source"
                        if edge.get("provenance") == "python-ast:mutated-standard-type"
                        else "receiver type has incompatible static branches",
                    }
                    if unresolved not in unresolved_endpoints:
                        unresolved_endpoints.append(unresolved)
                    continue
                if depth >= max_depth:
                    continue
                # Containment is normally structural evidence only: walking
                # upward through a class/module would fan a focused slice into
                # unrelated siblings. A directly nested callable is different:
                # decorators and callback factories execute through that body,
                # so follow only the lexical callable -> callable direction.
                if edge["edge_type"] == "DEFINES":
                    source_symbol = str(edge.get("src_symbol", ""))
                    destination_symbol = str(edge.get("dst_symbol", ""))
                    if (
                        source_symbol != identifier
                        or not destination_symbol.startswith(source_symbol + ".")
                        or not self._is_callable_symbol(source_symbol)
                        or not self._is_callable_symbol(destination_symbol)
                        or not self._callable_references_nested(
                            source_symbol,
                            destination_symbol,
                            str(edge.get("file_path", "")),
                        )
                    ):
                        continue
                if edge.get("flow_direction") == "dst_to_src":
                    endpoints = (str(edge["src_symbol"]),)
                elif direction == "outgoing":
                    endpoints = (str(edge["dst_symbol"]),)
                elif direction == "incoming":
                    endpoints = (str(edge["src_symbol"]),)
                else:
                    endpoints = (str(edge["src_symbol"]), str(edge["dst_symbol"]))
                for endpoint in endpoints:
                    if str(edge.get("provenance", "")).startswith(
                        "python-ast:stdlib-typed"
                    ):
                        # Explicit parameter-type evidence proves this is a
                        # standard-library receiver. Keep the CALLS edge as
                        # evidence, but do not turn it into a repository
                        # relationship boundary.
                        continue
                    if self._is_non_traversable_external_hub(endpoint, edge):
                        # Keep the relationship as evidence, but do not expand
                        # ubiquitous builtin/standard-library hubs into
                        # unrelated repository code.
                        continue
                    if _is_exception_hub_candidate(endpoint):
                        is_hub = exception_hub_cache.get(endpoint)
                        if is_hub is None:
                            is_hub = len(
                                self.find_relationships(
                                    endpoint,
                                    limit=51,
                                    direction="both",
                                    prioritize=True,
                                )
                            ) > 50
                            exception_hub_cache[endpoint] = is_hub
                        if is_hub:
                            # Custom exception classes can be just as global as
                            # builtins. Preserve the RAISES/HANDLES edge while
                            # preventing a repository-wide exception fan-out.
                            continue
                    candidates = self._lexical_endpoint_candidates(
                        edge, str(edge.get("src_symbol", "")), endpoint
                    )
                    if candidates is None:
                        contextual = self._contextual_endpoint_candidates(
                            edge, endpoint
                        )
                        if contextual is None:
                            contextual = self._typed_parameter_candidates(
                                edge, endpoint
                            )
                        candidates = contextual if contextual is not None else self._resolve_symbols(endpoint)
                    resolved, ambiguous = self._resolve_endpoint_candidates(
                        endpoint, candidates
                    )
                    boundary = self._traversal_identity_boundary(edge, endpoint, resolved or candidates)
                    if boundary is not None:
                        boundary['depth'] = depth
                        if boundary not in unresolved_endpoints:
                            unresolved_endpoints.append(boundary)
                        continue
                    if ambiguous:
                        if self._has_typed_call_resolution(edge, endpoint):
                            continue
                        record = {
                            "endpoint": endpoint,
                            "candidates": [
                                str(item.get("qualified_name", ""))
                                for item in candidates
                                if item.get("qualified_name")
                            ],
                            # Preserve the exact edge witness for a later
                            # source-bound controller probe.  A candidate's
                            # global existence is only a navigation hint;
                            # the probe must bind it to this call site.
                            "source": str(edge.get("src_symbol", "")),
                            "file_path": str(edge.get("file_path", "")),
                            "line": int(edge.get("line", 0) or 0),
                            "edge_type": str(edge.get("edge_type", "")).upper(),
                        }
                        if self._is_navigation_ambiguity(record, edge=edge, candidates=candidates):
                            navigation_ambiguity_count += 1
                            if (
                                record not in navigation_ambiguities
                                and len(navigation_ambiguities)
                                < TASK_SLICE_NAVIGATION_SAMPLE_LIMIT
                            ):
                                navigation_ambiguities.append(record)
                        elif record not in ambiguous_endpoints:
                            ambiguous_endpoints.append(record)
                        continue
                    if resolved:
                        for match in resolved:
                            self._add_slice_symbol(match, symbols, seen_symbols)
                            qualified_name = str(match["qualified_name"])
                            if (
                                str(edge.get("edge_type", "")).upper()
                                in {"REFERENCES", "IMPORTS"}
                                and str(match.get("kind", ""))
                                in {
                                    "state", "event", "cache", "database_entity",
                                    "config", "module", "file",
                                }
                            ):
                                continue
                            if (
                                direction == "both"
                                and str(match.get("kind", ""))
                                in {
                                    "state", "event", "cache", "database_entity",
                                    "config",
                                }
                            ):
                                # A bidirectional walk through a shared
                                # resource changes direction at the resource
                                # and pulls unrelated writers/readers into the
                                # task graph. Keep the edge and resource node
                                # as evidence; directional slices combine the
                                # two sides explicitly when that flow matters.
                                continue
                            # Tests are first-class mapping evidence, but their
                            # assertions, fixtures, and test-framework helpers
                            # are not part of the production execution path.
                            # A test explicitly supplied as an anchor is still
                            # traversed by the initial queue above.
                            if (
                                str(match.get("kind", "")) == "test"
                                or _is_test_path(str(match.get("file_path", "")))
                            ):
                                continue
                            is_hub = relationship_hub_cache.get(qualified_name)
                            if is_hub is None:
                                # Package nodes intentionally have broad
                                # PACKAGE_CONTAINS fan-out. Treating that
                                # ownership fan-out as a generic hub would
                                # prevent a bounded slice from crossing a
                                # package dependency into its implementation.
                                if str(match.get("kind", "")) == "package":
                                    is_hub = False
                                else:
                                    is_hub = len(
                                        self.find_relationships(
                                            qualified_name,
                                            limit=51,
                                            direction="both",
                                            prioritize=True,
                                        )
                                    ) > 50
                                relationship_hub_cache[qualified_name] = is_hub
                            if not is_hub:
                                queue.append((qualified_name, depth + 1))
                    elif (
                        str(edge.get("edge_type", "")).upper()
                        in {"REFERENCES", "IMPORTS"}
                    ):
                        index_alias = self._module_index_alias(endpoint)
                        if index_alias:
                            queue.append((index_alias, depth + 1))
                            continue
                        if self._is_non_traversable_external_hub(endpoint, edge):
                            # Keep standard-library/module references as
                            # evidence, but do not turn them into unresolved
                            # repository boundaries or graph hubs.
                            continue
                        external = self._external_import_boundary(edge, endpoint)
                        if external is not None:
                            if external not in external_endpoints:
                                external_endpoints.append(external)
                            # An explicit import with no indexed repository
                            # target is an external evidence boundary. Keep the
                            # relationship, but do not force the model to
                            # qualify a symbol that cannot exist in this
                            # workspace.
                            continue
                        unresolved = {
                            "endpoint": endpoint,
                            "source": str(edge.get("src_symbol", "")),
                            "edge_type": str(edge.get("edge_type", "")),
                            "depth": depth,
                        }
                        if unresolved not in unresolved_endpoints:
                            unresolved_endpoints.append(unresolved)
                    elif (
                        candidates is not None
                        and self._is_static_rust_path_edge(edge, endpoint)
                    ):
                        unresolved = {
                            "endpoint": endpoint,
                            "source": str(edge.get("src_symbol", "")),
                            "edge_type": str(edge.get("edge_type", "")),
                            "depth": depth,
                            "file_path": str(edge.get("file_path", "")),
                            "line": int(edge.get("line", 0) or 0),
                            "reason": "explicit Rust path has no indexed target",
                        }
                        if unresolved not in unresolved_endpoints:
                            unresolved_endpoints.append(unresolved)
                    elif endpoint not in seen_nodes:
                        external = self._external_import_boundary(edge, endpoint)
                        if external is not None:
                            if external not in external_endpoints:
                                external_endpoints.append(external)
                            continue
                        if _should_expand_unresolved_endpoint(endpoint):
                            queue.append((endpoint, depth + 1))
                            continue
                        unresolved = {
                            "endpoint": endpoint,
                            "source": str(edge.get("src_symbol", "")),
                            "edge_type": str(edge.get("edge_type", "")),
                            "depth": depth,
                        }
                        if unresolved not in unresolved_endpoints:
                            unresolved_endpoints.append(unresolved)
            if follow_runtime_flows and direction == "outgoing":
                for source_key, consumed in consumed_by_source.items():
                    relationship_offsets[source_key] = (
                        relationship_offsets.get(source_key, 0) + consumed
                    )
            else:
                relationship_offsets[identifier] = relationship_offset + consumed_from_node
            if not truncated and source_more:
                truncated = True
                pending_nodes.insert(0, (identifier, depth))
            if truncated:
                break

        files = sorted(
            {str(item["file_path"]) for item in symbols}
            | {str(item["file_path"]) for item in relationships}
        )
        diagnostics = self.index_diagnostics(files)
        continuation = None
        if truncated:
            continuation = _encode_task_slice_continuation(
                {
                    "index_fingerprint": continuation_fingerprint,
                    "anchors": normalized_anchors,
                    "max_depth": max_depth,
                    "max_edges": max_edges,
                    "direction": direction,
                    "follow_runtime_flows": follow_runtime_flows,
                    "relationship_order": TASK_SLICE_RELATIONSHIP_ORDER_VERSION,
                    "page_index": page_index,
                    "queue": queue,
                    "cursor": cursor,
                    "seen_symbols": [list(item) for item in sorted(seen_symbols)],
                    "seen_nodes": seen_nodes,
                    "seen_edges": [
                        _encode_task_slice_edge_key(item) for item in seen_edges
                    ],
                    "ambiguous_anchors": ambiguous_anchors,
                    "ambiguous_endpoints": ambiguous_endpoints,
                    "navigation_ambiguities": navigation_ambiguities,
                    "navigation_ambiguity_count": navigation_ambiguity_count,
                    "unresolved_endpoints": unresolved_endpoints,
                    "external_endpoints": external_endpoints,
                    "exception_hub_cache": exception_hub_cache,
                    "relationship_hub_cache": relationship_hub_cache,
                    "relationship_offsets": relationship_offsets,
                    "pending_nodes": pending_nodes,
                }
            )
        return {
            "anchors": normalized_anchors,
            "direction": direction,
            "symbols": symbols,
            "relationships": relationships,
            "files": files,
            "max_depth": max_depth,
            "max_edges": max_edges,
            "follow_runtime_flows": follow_runtime_flows,
            "relationship_order": TASK_SLICE_RELATIONSHIP_ORDER_VERSION,
            "truncated": truncated,
            "page_index": page_index,
            "continuation_token": continuation,
            "ambiguous_anchors": ambiguous_anchors,
            "ambiguous_endpoints": ambiguous_endpoints,
            "navigation_ambiguities": navigation_ambiguities,
            "navigation_ambiguity_count": navigation_ambiguity_count,
            "unresolved_endpoints": unresolved_endpoints,
            "external_endpoints": external_endpoints,
            "index_diagnostics": diagnostics,
            "index_coverage": self.index_coverage(),
            "index_fingerprint": index_fingerprint,
        }

    def task_slice_pages(
        self,
        anchors: Sequence[str],
        *,
        max_depth: int = 3,
        max_edges: int = 500,
        direction: str = "both",
        follow_runtime_flows: bool = False,
        max_pages: int = 4,
        continuation_token: str | None = None,
    ) -> dict[str, object]:
        """Collect bounded, hash-bound task-slice pages.

        Each page keeps the normal edge limit. A continuation can therefore
        increase recall without making one unbounded query authoritative. The
        merged result remains truncated when ``max_pages`` is reached.
        """
        if max_pages < 1:
            raise ValueError("max_pages must be positive")
        page = self.task_slice(
            anchors,
            max_depth=max_depth,
            max_edges=max_edges,
            direction=direction,
            follow_runtime_flows=follow_runtime_flows,
            continuation_token=continuation_token,
        )
        pages = [page]
        while page.get("continuation_token") and len(pages) < max_pages:
            page = self.task_slice(
                anchors,
                max_depth=max_depth,
                max_edges=max_edges,
                direction=direction,
                follow_runtime_flows=follow_runtime_flows,
                continuation_token=str(page["continuation_token"]),
            )
            pages.append(page)
        merged: dict[str, object] = dict(pages[0])
        for key in ("symbols", "relationships", "files"):
            values: list[object] = []
            seen: set[str] = set()
            for item in pages:
                for value in item.get(key, []):
                    marker = json.dumps(value, sort_keys=True, ensure_ascii=False)
                    if marker not in seen:
                        seen.add(marker)
                        values.append(value)
            merged[key] = values
        for key in (
            "ambiguous_anchors",
            "ambiguous_endpoints",
            "navigation_ambiguities",
            "unresolved_endpoints",
            "external_endpoints",
            "index_diagnostics",
        ):
            values = []
            seen = set()
            for item in pages:
                for value in item.get(key, []):
                    marker = json.dumps(value, sort_keys=True, ensure_ascii=False)
                    if marker not in seen:
                        seen.add(marker)
                        values.append(value)
            merged[key] = values
        # Each continuation page carries the cumulative count. The witness
        # list is intentionally bounded, so do not infer the count from it.
        merged["navigation_ambiguity_count"] = max(
            int(item.get("navigation_ambiguity_count", len(item.get("navigation_ambiguities", []))) or 0)
            for item in pages
        )
        # Coverage is a single refresh-level contract, not page-local graph
        # evidence.  Preserve the latest record and fail closed if any page
        # was produced from an incomplete index snapshot.
        coverage_values = [
            item.get("index_coverage")
            for item in pages
            if isinstance(item.get("index_coverage"), dict)
        ]
        merged["index_coverage"] = (
            coverage_values[-1]
            if coverage_values
            else self.index_coverage()
        )
        merged["truncated"] = bool(pages[-1].get("continuation_token"))
        merged["page_count"] = len(pages)
        merged["page_boundaries"] = [
            {
                "page_index": int(item.get("page_index", index)),
                "relationship_count": len(item.get("relationships", [])),
                "truncated": bool(item.get("truncated")),
            }
            for index, item in enumerate(pages)
        ]
        merged["continuation_token"] = pages[-1].get("continuation_token")
        return merged

    def refresh_cache_revision(self, source_hashes: dict[str, str]) -> str | None:
        """Bind a refresh cache to current content and persisted index state.

        Return no reusable revision when a source changed during refresh or
        another consumer left stale file rows. This is cache invalidation only;
        it does not change graph derivation or index coverage semantics.
        """
        indexed = self._connection.execute(
            "SELECT path, file_hash FROM code_files ORDER BY path"
        ).fetchall()
        if any(source_hashes.get(str(row["path"])) != str(row["file_hash"])
               for row in indexed):
            return None
        payload = {
            "sources": sorted(source_hashes.items()),
            "index": self._task_slice_index_fingerprint(),
            "max_file_bytes": self.max_file_bytes,
            "analyzer_instance": id(self.tree_sitter),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def _task_slice_index_fingerprint(self) -> str:
        rows = self._connection.execute(
            "SELECT path, file_hash, index_version FROM code_files "
            "ORDER BY path"
        ).fetchall()
        coverage = self.index_coverage()
        coverage.pop("refreshed_at", None)
        payload: dict[str, object] = {
            # Endpoint resolution changes can affect the slice even before
            # refresh replaces the persisted file rows.
            "derivation_version": CODE_INDEX_DERIVATION_VERSION,
            "files": [
                [
                    str(row["path"]),
                    str(row["file_hash"]),
                    str(row["index_version"]),
                ]
                for row in rows
            ],
            # A continuation must not silently cross from a complete index to
            # a bounded/incomplete one (or vice versa), even when the selected
            # file rows happen to be unchanged.
            "coverage": coverage,
        }
        return hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()

    def index_derivation_status(self) -> dict[str, object]:
        versions = self._connection.execute(
            "SELECT index_version, COUNT(*) AS files FROM code_files GROUP BY index_version"
        ).fetchall()
        stale = [dict(row) for row in versions if (
            str(row['index_version']) != CODE_INDEX_DERIVATION_VERSION
            and not str(row['index_version']).startswith(CODE_INDEX_DERIVATION_VERSION + ':')
        )]
        return {
            'expected_version': CODE_INDEX_DERIVATION_VERSION,
            'compatible': not stale,
            'stale_file_count': sum(int(row['files']) for row in stale),
            'stale_versions': stale[:20],
        }

    def index_fingerprint(self) -> str:
        """Return a stable digest of indexed sources and graph-completeness state."""

        rows = self._connection.execute(
            "SELECT path, file_hash, index_version FROM code_files ORDER BY path"
        ).fetchall()
        coverage = self.index_coverage()
        payload = {
            "derivation_version": CODE_INDEX_DERIVATION_VERSION,
            "files": [
                [
                    str(row["path"]),
                    str(row["file_hash"]),
                    str(row["index_version"]),
                ]
                for row in rows
            ],
            "coverage": {
                field: coverage.get(field)
                for field in INDEX_COVERAGE_SNAPSHOT_FIELDS
            },
        }
        return hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()

    def workspace_source_mismatches(
        self, paths: Sequence[str] | None = None
    ) -> dict[str, list[str]]:
        """Compare indexed source bytes with the current workspace.

        With ``paths`` set, perform a query-scoped check without walking or
        hashing the entire repository. This is used only by the explicitly
        non-exhaustive preview path; strict code-intelligence calls keep the
        complete fail-closed comparison.
        """

        requested_paths = paths
        indexed_rows = self._connection.execute(
            "SELECT path, file_hash FROM code_files ORDER BY path"
        ).fetchall()
        indexed = {str(row["path"]): str(row["file_hash"]) for row in indexed_rows}
        if requested_paths is not None:
            requested = sorted({
                str(path).replace("\\", "/").strip("/")
                for path in requested_paths
                if str(path).strip()
            })
            added: list[str] = []
            removed: list[str] = []
            changed: list[str] = []
            unreadable: list[str] = []
            for path in requested:
                try:
                    relative, absolute = self.workspace.resolve(path, allow_missing=True)
                except (OSError, PolicyError, ValueError):
                    unreadable.append(path)
                    continue
                if not absolute.exists():
                    if relative in indexed:
                        removed.append(relative)
                    continue
                # An already indexed path is authoritative even when it is a
                # language-specific config discovered through an alias pass.
                # For new paths, only report formats the index could include;
                # arbitrary user files should not make preview freshness noisy.
                suffix = Path(relative).suffix.lower()
                supported_path = suffix in self.EXTENSIONS and (
                    suffix != ".json" or Path(relative).name.casefold() == "package.json"
                )
                if relative not in indexed and not supported_path:
                    continue
                if relative not in indexed:
                    added.append(relative)
                    continue
                try:
                    current_hash = self.workspace.hash_file(relative)
                except (OSError, PolicyError, ValueError):
                    unreadable.append(relative)
                    continue
                if current_hash != indexed[relative]:
                    changed.append(relative)
            return {
                "added": added,
                "removed": removed,
                "changed": changed,
                "unreadable": unreadable,
            }

        # Prune ignored dependency/build trees before both discovery and hashing.
        discovered_paths = self._iter_indexable_workspace_paths()
        aliases = JavaScriptPathAliases(
            self.workspace,
            discovered_paths,
            self.max_file_bytes,
            workspace_discovered=True,
        )
        # A strict freshness check has just discovered this exact workspace
        # and rebuilt its alias context. Reuse it for the following query:
        # otherwise the first JS endpoint walks a large repository again
        # inside the traversal deadline. Reassign on every strict check so
        # config changes cannot leave a process-wide stale alias cache.
        self._javascript_path_aliases = aliases
        supported = {
            path
            for path in discovered_paths
            if Path(path).suffix.lower() in self.EXTENSIONS
            and (
                Path(path).suffix.lower() != ".json"
                or Path(path).name.casefold() == "package.json"
                or path in aliases.configs
            )
        }
        added = sorted(supported - indexed.keys())
        removed = sorted(indexed.keys() - supported)
        changed: list[str] = []
        unreadable: list[str] = []
        common = sorted(supported & indexed.keys())

        def check_hash(path: str) -> tuple[str, str | None, bool]:
            try:
                return path, self.workspace.hash_file(path), False
            except (OSError, PolicyError, ValueError):
                return path, None, True

        # Hashing is I/O-bound on normal workspaces. Keep the pool bounded and
        # hash in chunks (``Workspace.hash_file``) so a large repository can
        # finish its fail-closed check before an MCP client response timeout.
        # Eight workers is still conservative for the supported desktop
        # runtime, while four workers made the 32k-file Node snapshot exceed
        # two minutes on the reference machine.
        workers = min(16, len(common))
        if workers > 1:
            def check_batch(paths: list[str]) -> list[tuple[str, str | None, bool]]:
                return [check_hash(path) for path in paths]

            # Keep I/O concurrency, but schedule batches rather than one
            # Future per source. A 34k-file workspace otherwise allocates and
            # synchronizes 34k futures before the model gets any evidence.
            batches = (common[offset:offset + 64] for offset in range(0, len(common), 64))
            with ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="myagent-freshness"
            ) as executor:
                for batch in executor.map(check_batch, batches):
                    for path, current_hash, failed in batch:
                        if failed:
                            unreadable.append(path)
                        elif current_hash != indexed[path]:
                            changed.append(path)
        else:
            for path in common:
                path, current_hash, failed = check_hash(path)
                if failed:
                    unreadable.append(path)
                elif current_hash != indexed[path]:
                    changed.append(path)
        return {
            "added": added,
            "removed": removed,
            "changed": changed,
            "unreadable": unreadable,
        }

    def _destructured_reference_has_target(self, edge: dict[str, object]) -> bool:
        """Require binding proof for this exact local spelling and call site."""
        analyzer = str(edge.get("provenance", "")).split(":destructured-reference", 1)[0]
        proof = f"{analyzer}:destructured-binding:{edge.get('dst_symbol', '')}"
        return self._connection.execute(
            "SELECT 1 FROM code_edges WHERE file_path = ? AND src_symbol = ? "
            "AND line = ? AND edge_type = ? AND provenance = ? LIMIT 1",
            (
                edge["file_path"],
                edge["src_symbol"],
                edge["line"],
                edge["edge_type"],
                proof,
            ),
        ).fetchone() is not None

    def _slice_edge_matches(
        self,
        edge: dict[str, object],
        identifier: str,
        direction: str,
    ) -> tuple[bool, dict[str, object] | None]:
        """Reject suffix-only SQL matches that do not resolve to this node."""
        if edge.get("flow_direction") == "dst_to_src":
            endpoint_roles = ((str(edge.get("dst_symbol", "")), "incoming"),)
        elif direction == "outgoing":
            endpoint_roles = ((str(edge.get("src_symbol", "")), "outgoing"),)
        elif direction == "incoming":
            endpoint_roles = ((str(edge.get("dst_symbol", "")), "incoming"),)
        else:
            endpoint_roles = (
                (str(edge.get("src_symbol", "")), "outgoing"),
                (str(edge.get("dst_symbol", "")), "incoming"),
            )
        ambiguity: dict[str, object] | None = None
        for endpoint, role in endpoint_roles:
            if role == "incoming" and edge.get("provenance") == "python-ast:builtin":
                # A proven builtin spelling is not a caller of a same-named
                # repository symbol, including one with an exact spelling.
                continue
            if role == "incoming" and any(marker in str(edge.get("provenance", ""))
                                          for marker in (":destructured-reference", ":local-parameter")):
                # Local spellings are source evidence, not repository symbol
                # identities. Only the separately proven binding edge can
                # establish an incoming caller of a concrete function.
                continue
            if endpoint == identifier:
                return True, None
            if role == "outgoing" and endpoint.startswith(identifier + "."):
                if (
                    self._is_callable_symbol(identifier)
                    and str(edge.get("edge_type", "")) != "DEFINES"
                ):
                    # SQL prefix lookup lets class/module queries include
                    # descendants. A callable must enter a nested callable
                    # through its referenced DEFINES edge first; otherwise an
                    # unused sibling closure leaks its internal calls into the
                    # outer function's task slice.
                    continue
                return True, None
            if (
                role == "incoming"
                and "." not in endpoint
                and "." in identifier
                and str(edge.get("src_symbol", ""))
                == identifier.rsplit(".", 1)[0]
                and self._is_callable_symbol(identifier)
            ):
                return True, None
            if (
                role == "incoming"
                and "." not in endpoint
                and "." in identifier
                and self._is_callable_symbol(identifier)
                and self._is_callable_symbol(identifier.rsplit(".", 1)[0])
            ):
                continue
            if not endpoint or endpoint.rsplit(".", 1)[-1] != identifier.rsplit(".", 1)[-1]:
                continue
            # Two distinct qualified endpoints merely share a leaf name; the
            # SQL suffix match is noise for this task node.
            if "." in endpoint and "." in identifier:
                continue
            contextual = self._contextual_endpoint_candidates(edge, endpoint)
            # File-local import/type evidence outranks the repository-wide
            # external-hub filter. ``import copy`` is a concrete module
            # witness even though the bare leaf ``copy`` is globally noisy.
            if contextual is None and self._is_non_traversable_external_hub(endpoint, edge):
                continue
            candidates = contextual if contextual is not None else self._resolve_symbols(endpoint)
            resolved, ambiguous = self._resolve_endpoint_candidates(
                endpoint, candidates
            )
            if ambiguous:
                ambiguity = {
                    "endpoint": endpoint,
                    "candidates": [
                        str(item.get("qualified_name", ""))
                        for item in candidates
                        if item.get("qualified_name")
                    ],
                    # Preserve the exact edge witness that caused the
                    # ambiguity.  A later controller probe can then prove a
                    # candidate binding against this source location instead
                    # of merely observing that the candidate exists globally.
                    "source": str(edge.get("src_symbol", "")),
                    "file_path": str(edge.get("file_path", "")),
                    "line": int(edge.get("line", 0) or 0),
                    "edge_type": str(edge.get("edge_type", "")).upper(),
                }
                continue
            if any(
                str(item.get("qualified_name", "")) == identifier
                for item in resolved
            ):
                return True, None
        return False, ambiguity

    def _is_navigation_ambiguity(
        self,
        record: dict[str, object],
        *,
        edge: dict[str, object] | None = None,
        candidates: Sequence[dict[str, object]] | None = None,
    ) -> bool:
        """Classify ambiguity that is useful for navigation but cannot block.

        TESTS edges describe test-to-production mapping.  Their short endpoint
        is evidence for a reviewer, but resolving every same-named test-local
        object would incorrectly make the production task slice incomplete.
        The same rule applies to a test source calling a symbol declared in
        that test file (for example a local ``Model`` fixture).  Business
        ambiguity in production files and imported/module receivers remains
        fail-closed.
        """
        edge = edge or record
        edge_type = str(record.get("edge_type") or edge.get("edge_type") or "").upper()
        if edge_type == "TESTS":
            return True
        # Dynamic container/property calls are useful relationship evidence,
        # but a short method leaf such as ``choice.get`` commonly resolves to
        # dozens of unrelated declarations in a repository-wide index.  Do
        # not turn those ubiquitous names into blocking task-slice duties
        # unless the index has an exact qualified local declaration or a
        # stronger type/context binding (those are handled before this method
        # is called).  We retain a bounded navigation record for auditability.
        endpoint = str(record.get("endpoint", "")).strip()
        candidate_rows = candidates
        if (
            edge_type in {"CALLS", "REFERENCES"}
            and _is_low_signal_property_endpoint(endpoint)
            and candidate_rows is not None
            and len(candidate_rows) >= 2
            and not any(
                str(item.get("qualified_name", "")).strip() == endpoint
                for item in candidate_rows
                if isinstance(item, dict)
            )
        ):
            return True
        file_path = str(record.get("file_path") or edge.get("file_path") or "")
        if not _is_test_path(file_path):
            return False
        if not endpoint or "." in endpoint:
            return False
        candidate_rows = candidates
        if candidate_rows is None:
            # ``_slice_edge_matches`` intentionally keeps the compact record
            # free of full symbol rows. Rehydrate candidates here so a local
            # declaration can still be distinguished from an imported one.
            candidate_rows = self._resolve_symbols(endpoint)
        normalized_file = file_path.replace("\\", "/")
        # A declaration in the test file is a local fixture/helper.  It is
        # safe to leave as a navigation hint because it cannot identify a
        # production execution target by itself.
        if any(
            str(item.get("file_path", "")).replace("\\", "/") == normalized_file
            for item in candidate_rows
            if isinstance(item, dict)
        ):
            return True
        # Bare class-like names in test bodies are commonly local fixtures or
        # parametrized test models. When the index cannot bind them to a
        # source-local declaration, retain the ambiguity for navigation but do
        # not let it block the production execution slice. Lower-case
        # imported/business names (save, process, handlers, ...) stay strict.
        return endpoint[:1].isupper()

    @staticmethod
    def _resolve_endpoint_candidates(
        identifier: str, candidates: Sequence[dict[str, object]]
    ) -> tuple[list[dict[str, object]], bool]:
        """Resolve an endpoint without fanning out an ambiguous short name.

        Exact qualified names are authoritative. A short name is safe only
        when it resolves to one indexed symbol; confidence ordering alone is
        not enough to silently choose between same-named implementations.
        The second return value tells callers to surface the ambiguity as an
        investigation blocker instead of querying a merged node.
        """
        identifier = str(identifier).strip()
        if not identifier:
            return [], False
        candidates = canonical_symbol_candidates(candidates)
        exact = [
            item for item in candidates
            if str(item.get("qualified_name", "")).strip() == identifier
        ]
        if not exact and any(item.get('candidate_search_truncated') for item in candidates):
            return [], True
        if exact:
            # A semantic endpoint such as ``repo`` is often materialized once
            # per source location. Treat repeated local dependency names as an
            # ambiguity instead of expanding every occurrence into the task
            # slice. Literal/domain endpoints retain their global identity.
            if (
                len(exact) > 1
                and len({str(item.get("file_path", "")) for item in exact}) > 1
                and identifier.rsplit(".", 1)[-1].casefold()
                in _LOCAL_SEMANTIC_ENDPOINT_NAMES
                and all(
                    str(item.get("kind", ""))
                    in {"database_entity", "cache", "event", "state", "config"}
                    for item in exact
                )
            ):
                return [], True
            # Multiple rows can legitimately materialize the same canonical
            # state/event endpoint at different source locations. They are
            # one graph identity, not a short-name ambiguity.
            return exact, False
        files = [
            item for item in candidates
            if item.get("kind") == "file" and item.get("file_path") == identifier
        ]
        if len(files) == 1:
            return files, False
        normalized = [
            item for item in candidates if str(item.get("qualified_name", "")).strip()
        ]
        if len(normalized) == 1:
            return normalized, False
        if len(normalized) > 1:
            return [], True
        return [], False

    def _resolve_symbols(self, identifier: str, limit: int = 20) -> list[dict[str, object]]:
        cache = self._query_symbols
        cache_key = (identifier, limit)
        if cache is not None and cache_key in cache:
            cache.move_to_end(cache_key)
            return cache[cache_key]
        # Endpoint resolution already gives an exact qualified identity
        # precedence over every suffix/leaf match. Read that same winning
        # set through the B-tree first, instead of scanning the entire symbol
        # table for each of a large source file's canonical anchors. Bare
        # names retain the original ambiguity/navigation candidate pool.
        if '.' in identifier or identifier.startswith('file:'):
            exact = self.find_exact_symbols(identifier, limit=limit + 1)
            if exact:
                result = exact[:limit]
                if len(exact) > limit:
                    for row in result:
                        row['candidate_search_truncated'] = True
                if cache is not None:
                    if len(cache) >= 2048:
                        cache.popitem(last=False)
                    cache[cache_key] = result
                return result
        short_name = identifier.rsplit(".", 1)[-1]
        escaped_short = (
            short_name.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        )
        suffix_filter = ""
        suffix_parameters: tuple[object, ...] = ()
        if getattr(self, "_derived_symbol_leaves_ready", False):
            suffix_filter = (
                "id IN (SELECT symbol_id FROM temp.derived_symbol_leaves WHERE leaf = ?) AND "
            )
            suffix_parameters = (short_name,)
        rows = self._connection.execute(
            # Scan the existing covering name indexes for IDs, then fetch only
            # matching wide rows. A leading-wildcard OR otherwise forces a
            # full table scan, repeated for each unresolved graph endpoint.
            "SELECT * FROM code_symbols WHERE id IN ("
            "SELECT id FROM code_symbols WHERE qualified_name = ? UNION "
            "SELECT id FROM code_symbols WHERE name = ? UNION "
            f"SELECT id FROM code_symbols WHERE {suffix_filter}qualified_name LIKE ? ESCAPE '\\') "
            "ORDER BY CASE WHEN qualified_name = ? THEN 0 "
            "WHEN name = ? THEN 1 ELSE 2 END, confidence DESC LIMIT ?",
            (identifier, identifier, *suffix_parameters, f"%.{escaped_short}", identifier, identifier, limit + 1),
        ).fetchall()
        result = [dict(row) for row in rows[:limit]]
        if len(rows) > limit:
            for row in result:
                row['candidate_search_truncated'] = True
        if cache is not None:
            # Large frontiers keep introducing names. Retaining only the
            # first 2048 makes every later repeated name hit SQLite again.
            if len(cache) >= 2048:
                cache.popitem(last=False)
            cache[cache_key] = result
        return result

    @staticmethod
    def _traversal_identity_boundary(
        edge: dict[str, object], endpoint: str, candidates: Sequence[dict[str, object]],
    ) -> dict[str, object] | None:
        """A call spelling or effect witness is not proof of shared identity.

        Semantic materialization gives raw edge spellings source locations;
        it does not prove that two local values denote the same state, or that
        a published event is a callable with the same spelling. Keep the edge
        for inspection, but do not use that inferred node as an identity bridge.
        Missing call declarations stay unresolved, rather than joining every
        use of the same callback spelling. Explicit declarations and semantic
        event/database/cache relations retain their existing traversal.
        """
        if endpoint != str(edge.get('dst_symbol', '')):
            return None
        is_call = str(edge.get('edge_type', '')).upper() in {'CALLS', 'ASYNC_CALLS', 'API_CALLS', 'TESTS'}
        if not candidates:
            if not is_call:
                return None
            reason = 'call target has no resolved repository declaration'
        elif not all(str(row.get('provenance', '')).startswith('semantic-derived:') for row in candidates):
            return None
        elif is_call:
            reason = 'synthetic effect node is not a callable declaration'
        elif all(row.get('kind') == 'state' for row in candidates):
            reason = 'synthetic state spelling does not prove shared storage identity'
        else:
            return None
        return {'endpoint': endpoint, 'source': str(edge.get('src_symbol', '')),
                'edge_type': str(edge.get('edge_type', '')).upper(),
                'file_path': str(edge.get('file_path', '')), 'line': int(edge.get('line', 0) or 0),
                'reason': reason}

    def _is_callable_symbol(self, identifier: str) -> bool:
        cache = self._query_callable_symbols
        if cache is not None and identifier in cache:
            return cache[identifier]
        row = self._connection.execute(
            "SELECT kind FROM code_symbols WHERE qualified_name = ? "
            "AND kind IN ('function', 'method', 'test') LIMIT 1",
            (identifier,),
        ).fetchone()
        result = row is not None
        if cache is not None and len(cache) < _QUERY_ENDPOINT_CACHE_MAX:
            cache[identifier] = result
        return result

    def _is_non_traversable_external_hub(
        self, endpoint: str, edge: dict[str, object] | None = None
    ) -> bool:
        """Treat a library-shaped name as external only without an exact repo symbol."""
        if (edge is not None and edge.get("provenance") == "python-ast:builtin"
            and endpoint == str(edge.get("dst_symbol", ""))):
            return True
        if (edge is not None and str(edge.get("file_path", "")).endswith(".py")
            and endpoint == str(edge.get("dst_symbol", ""))
            and endpoint in _PYTHON_BUILTIN_FUNCTIONS):
            # Python builtins with a local/imported binding must not inherit
            # the older language-agnostic short-name hub shortcut.
            return False
        if _is_non_traversable_hub(endpoint):
            exact = self._connection.execute(
                "SELECT 1 FROM code_symbols WHERE qualified_name = ? LIMIT 1",
                (str(endpoint).strip(),),
            ).fetchone()
            return exact is None
        if (
            edge is not None
            and str(edge.get("file_path", "")).endswith(".py")
            and endpoint == str(edge.get("dst_symbol", ""))
        ):
            # The source spelling of an imported library function (for
            # example cast or an alias) is an external boundary too. Do not
            # queue that spelling: a later incoming lookup would merge every
            # same-named repository caller despite the resolved edge being
            # safely excluded. A lexical declaration wins over the import.
            imports = self._python_import_bindings(str(edge["file_path"]))
            root, separator, suffix = str(endpoint).partition(".")
            target = imports.get(root)
            if target and not self._lexical_endpoint_candidates(
                edge, str(edge.get("src_symbol", "")), endpoint
            ):
                mapped = f"{target}.{suffix}" if separator else target
                if mapped.split(".", 1)[0] in _PYTHON_EXTERNAL_MODULE_ROOTS:
                    exact = self._connection.execute(
                        "SELECT 1 FROM code_symbols WHERE qualified_name = ? LIMIT 1",
                        (mapped,),
                    ).fetchone()
                    return exact is None
        return False

    def _external_import_boundary(
        self, edge: dict[str, object], endpoint: str
    ) -> dict[str, object] | None:
        """Return evidence for an explicit import outside this index.

        An unresolved receiver such as ``repository.save`` remains a blocking
        local boundary because there is no ownership evidence.  An imported
        symbol is different: the source already names its dependency, and the
        absence of that dependency from this repository index means it is an
        external package (or standard library) boundary.  Keep that edge in
        the graph for review, but do not make implementation depend on finding
        source that is not in the workspace.
        """
        file_path = str(edge.get("file_path", ""))
        if not file_path.casefold().endswith(".py"):
            return None
        normalized = str(endpoint).strip()
        if not normalized:
            return None
        imports = self._python_import_bindings(file_path)
        module = Path(file_path).with_suffix("").as_posix().replace("/", ".")
        targets: list[str] = []
        root, separator, _suffix = normalized.partition(".")
        if root in imports:
            mapped = _python_resolve_imported_name(normalized, module, imports)
            if mapped:
                targets.append(mapped)
        # Resolved import spellings are persisted as IMPORTS edges and may no
        # longer contain the local alias used by the call/reference edge.
        rows = self._connection.execute(
            "SELECT DISTINCT dst_symbol FROM code_edges "
            "WHERE file_path = ? AND edge_type = 'IMPORTS' "
            "AND src_symbol IN (?, ?)",
            (file_path, str(edge.get("src_symbol", "")), module),
        ).fetchall()
        targets.extend(str(row["dst_symbol"]).strip() for row in rows)
        targets = list(dict.fromkeys(item for item in targets if item))
        matching: list[str] = []
        for target in targets:
            if normalized == target or normalized.startswith(target + "."):
                matching.append(target)
                continue
            # ``from package import Name`` can leave a source spelling such as
            # ``Name`` on the relationship while the import edge carries the
            # fully-qualified target.
            if not separator and target.rsplit(".", 1)[-1] == normalized:
                matching.append(target)
        if not matching:
            return None
        target = matching[0]
        module_root = target.split(".", 1)[0]
        has_repository_symbol = self._connection.execute(
            "SELECT 1 FROM code_symbols "
            "WHERE qualified_name = ? OR qualified_name LIKE ? ESCAPE '\\' LIMIT 1",
            (
                module_root,
                module_root.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + ".%",
            ),
        ).fetchone() is not None
        if has_repository_symbol:
            return None
        return {
            "endpoint": normalized,
            "source": str(edge.get("src_symbol", "")),
            "edge_type": str(edge.get("edge_type", "")).upper(),
            "file_path": file_path,
            "line": int(edge.get("line", 0) or 0),
            "module": module_root,
            "target": target,
            "reason": "explicit import target is outside the indexed repository",
        }

    def _module_index_alias(self, endpoint: str) -> str | None:
        """Resolve a directory import to its indexed ``index`` module."""
        normalized = str(endpoint).strip()
        if not normalized or normalized.endswith(".index"):
            return None
        candidate = normalized + ".index"
        row = self._connection.execute(
            "SELECT 1 FROM code_symbols WHERE qualified_name = ? "
            "AND kind = 'module' LIMIT 1",
            (candidate,),
        ).fetchone()
        return candidate if row is not None else None

    def _callable_references_nested(
        self, source: str, destination: str, file_path: str
    ) -> bool:
        leaf = destination.rsplit(".", 1)[-1]
        return self._connection.execute(
            "SELECT 1 FROM code_edges WHERE src_symbol = ? AND file_path = ? "
            "AND edge_type IN ('CALLS', 'REFERENCES', 'ASYNC_CALLS', 'BINDS_EVENT') "
            "AND dst_symbol IN (?, ?) LIMIT 1",
            (source, file_path, destination, leaf),
        ).fetchone() is not None

    def _has_typed_call_resolution(self, edge: dict[str, object], endpoint: str) -> bool:
        if (
            str(edge.get("edge_type", "")) != "CALLS"
            or str(edge.get("dst_symbol", "")) != endpoint
            or "." not in endpoint
        ):
            return False
        receiver, method = endpoint.rsplit(".", 1)
        rows = self._connection.execute(
            "SELECT dst_symbol, provenance FROM code_edges WHERE src_symbol = ? "
            "AND file_path = ? AND line = ? AND edge_type = 'CALLS' "
            "AND provenance LIKE 'index-derived:contextvar-type:%'",
            (
                str(edge["src_symbol"]), str(edge["file_path"]),
                int(edge["line"]),
            ),
        ).fetchall()
        return any(
            str(row["dst_symbol"]).rsplit(".", 1)[-1] == method
            and str(row["provenance"]).rsplit(":", 1)[-1]
            == receiver.rsplit(".", 1)[-1]
            for row in rows
        )

    def _contextual_endpoint_candidates(
        self, edge: dict[str, object], endpoint: str
    ) -> list[dict[str, object]] | None:
        """Resolve an endpoint using file-local import evidence when available."""
        file_path = str(edge.get("file_path", ""))
        suffix = Path(file_path).suffix.casefold()
        if suffix == ".py":
            local_receiver = self._contextual_python_local_receiver_candidates(
                edge, endpoint
            )
            if local_receiver is not None:
                return local_receiver
            constructed = self._constructed_python_receiver_candidates(edge, endpoint)
            if constructed is not None:
                return constructed
            return self._contextual_python_endpoint_candidates(edge, endpoint)
        if suffix in {".js", ".jsx", ".ts", ".tsx", ".vue"}:
            return self._contextual_javascript_endpoint_candidates(edge, endpoint)
        if suffix == ".rs":
            return self._contextual_rust_endpoint_candidates(edge, endpoint)
        return None

    def _contextual_python_local_receiver_candidates(
        self, edge: dict[str, object], endpoint: str,
    ) -> list[dict[str, object]] | None:
        """Bind ``self.method``/``cls.method`` to the current source class.

        A repository-wide lookup of a receiver-qualified method can produce a
        large set of same-named methods.  For Python instance/class receivers,
        the source symbol already identifies the containing class.  An exact
        declaration on that class is therefore stronger than the global leaf
        lookup.  Missing declarations intentionally return ``None`` so dynamic
        fields retain the existing fail-closed ambiguity behavior.
        """
        normalized = str(endpoint).strip()
        if not normalized.startswith(("self.", "cls.")):
            return None
        source = str(edge.get("src_symbol", "")).strip()
        file_path = str(edge.get("file_path", ""))
        if not source or not file_path.casefold().endswith(".py"):
            return None
        parts = source.split(".")
        if len(parts) < 3:
            return None
        receiver, separator, suffix = normalized.partition(".")
        if not separator or not suffix:
            return None
        class_name = parts[-2]
        module = Path(file_path).with_suffix("").as_posix().replace("/", ".")
        qualified = f"{module}.{class_name}.{suffix}"
        rows = self._connection.execute(
            "SELECT * FROM code_symbols WHERE qualified_name = ? "
            "AND file_path = ? AND kind IN ('function', 'method', 'class')",
            (qualified, file_path),
        ).fetchall()
        return [dict(row) for row in rows] if rows else None

    def _contextual_rust_endpoint_candidates(
        self, edge: dict[str, object], endpoint: str
    ) -> list[dict[str, object]] | None:
        """Resolve a proven Rust path by its complete crate-relative suffix."""

        if not self._is_static_rust_path_edge(edge, endpoint):
            return None
        escaped = (
            str(endpoint)
            .replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        rows = self._connection.execute(
            "SELECT * FROM code_symbols WHERE qualified_name = ? "
            "OR qualified_name LIKE ? ESCAPE '\\' "
            "ORDER BY CASE WHEN qualified_name = ? THEN 0 ELSE 1 END, "
            "confidence DESC, qualified_name",
            (endpoint, f"%.{escaped}", endpoint),
        ).fetchall()
        # An empty list is authoritative: do not replace a missing explicit
        # Rust path with an unrelated repository symbol that shares its leaf.
        return [dict(row) for row in rows]

    @staticmethod
    def _is_static_rust_path_edge(
        edge: dict[str, object], endpoint: str
    ) -> bool:
        provenance = str(edge.get("provenance", ""))
        return (
            Path(str(edge.get("file_path", ""))).suffix.casefold() == ".rs"
            and "." in str(endpoint)
            and (
                ":static-call" in provenance
                or ":static-trait" in provenance
            )
        )

    def _constructed_python_receiver_candidates(
        self, edge: dict[str, object], endpoint: str,
    ) -> list[dict[str, object]] | None:
        if endpoint != str(edge.get("dst_symbol", "")) or edge.get("edge_type") not in {"CALLS", "TESTS"}:
            return None
        rows = self._connection.execute(
            "SELECT dst_symbol, provenance FROM code_edges WHERE src_symbol=? AND file_path=? "
            "AND line=? AND file_hash=? AND edge_type='CALLS' "
            "AND provenance LIKE 'index-derived:python-constructor:%'",
            (edge.get("src_symbol"), edge.get("file_path"), edge.get("line"), edge.get("file_hash")),
        ).fetchall()
        targets = {str(row["dst_symbol"]) for row in rows
                   if str(row["provenance"]).endswith(":receiver:" + endpoint)}
        if not targets:
            return None
        result = []
        for target in sorted(targets):
            result.extend(dict(row) for row in self._connection.execute(
                "SELECT * FROM code_symbols WHERE qualified_name=?", (target,),
            ))
        return result

    def _contextual_python_endpoint_candidates(
        self, edge: dict[str, object], endpoint: str
    ) -> list[dict[str, object]] | None:
        cache = self._query_python_endpoints
        if cache is None:
            return self._uncached_contextual_python_endpoint_candidates(edge, endpoint)
        file_path = str(edge.get('file_path', ''))
        imports = self._python_import_bindings(file_path)
        root = str(endpoint).partition('.')[0]
        # A proven module import maps independently of the test function and
        # call line. Constructor/receiver proofs remain outside this cache.
        source = '' if root in imports else str(edge.get('src_symbol', ''))
        key = (file_path, source, endpoint)
        if key in cache:
            return cache[key]
        result = self._uncached_contextual_python_endpoint_candidates(edge, endpoint)
        if len(cache) < _QUERY_ENDPOINT_CACHE_MAX:
            cache[key] = result
        return result

    def _uncached_contextual_python_endpoint_candidates(
        self, edge: dict[str, object], endpoint: str
    ) -> list[dict[str, object]] | None:
        """Resolve an imported Python endpoint against the current file.

        The index keeps source-relative module names (for example
        ``src._pytest.nodes``), while Python imports often use the runtime
        package name (``_pytest.nodes``).  Import bindings are stronger than
        a global short-name lookup, so use them to bridge repository prefixes
        and aliases.  A suffix match is accepted only when the imported name
        has a unique indexed definition; multiple matches remain ambiguous.
        ``None`` means no import binding was found and callers may use the
        normal repository-wide resolver.  An empty list means the file proves
        an import, but the target is external or not indexed.
        """
        file_path = str(edge.get("file_path", ""))
        if not file_path.casefold().endswith(".py"):
            return None
        imports = self._python_import_bindings(file_path)
        source = str(edge.get("src_symbol", ""))
        module = Path(file_path).with_suffix("").as_posix().replace("/", ".")
        target_cache = self._query_python_import_targets
        # Imports inside different functions are distinct scope evidence.
        target_key = (file_path, source)
        if target_cache is not None and target_key in target_cache:
            imported_targets = list(target_cache[target_key])
        else:
            import_rows = self._connection.execute(
                "SELECT DISTINCT dst_symbol FROM code_edges "
                "WHERE file_path = ? AND edge_type = 'IMPORTS' "
                "AND src_symbol IN (?, ?)",
                (file_path, source, module),
            ).fetchall()
            imported_targets = list(dict.fromkeys(
                [str(value) for value in imports.values()]
                + [str(row["dst_symbol"]) for row in import_rows]
            ))
            if target_cache is not None and len(target_cache) < _QUERY_ENDPOINT_CACHE_MAX:
                target_cache[target_key] = tuple(imported_targets)
        if not imports and not imported_targets:
            return None
        root, separator, _suffix = str(endpoint).strip().partition(".")
        if not root:
            return None
        if root in imports:
            mapped = _python_resolve_imported_name(endpoint, module, imports)
        else:
            # The analyzer also keeps a resolved import spelling such as
            # ``_pytest.outcomes.fail`` as a second CALLS edge.  It is not a
            # local binding root, but it is still constrained by the import
            # target in this file and must use the same suffix resolution.
            exact_targets = [
                target
                for target in imported_targets
                if endpoint == target or endpoint.startswith(target + ".")
            ]
            if not exact_targets:
                leaf = endpoint.rsplit(".", 1)[-1]
                wildcard_targets = [
                    target[:-2] + "." + leaf
                    for target in imported_targets
                    if target.endswith(".*")
                ]
                exact_targets = [
                    target for target in wildcard_targets
                    if self._qualified_symbol_candidates(target)
                ]
            if not exact_targets:
                leaf = endpoint.rsplit(".", 1)[-1]
                exact_targets = [
                    target
                    for target in imported_targets
                    if target.rsplit(".", 1)[-1] == leaf
                ]
            if len(exact_targets) > 1:
                matches: list[dict[str, object]] = []
                for target in exact_targets:
                    matches.extend(self._qualified_symbol_candidates(target))
                return matches
            if exact_targets:
                target = exact_targets[0]
                mapped = endpoint if endpoint.startswith(target + ".") else target
            else:
                mapped = None
            if mapped is None:
                return None
        if not mapped:
            return []

        return self._python_mapped_import_candidates(mapped)

    def _python_mapped_import_candidates(self, mapped: str) -> list[dict[str, object]]:
        """Reuse a mapped identity only within this affected-test request.

        File/function import mapping happens before this lookup. Two aliases
        sharing a spelling therefore keep their distinct lexical identities;
        only the resulting complete target can share these unchanged reads.
        """
        cache = self._query_python_mapped_targets
        if cache is not None and mapped in cache:
            return [dict(row) for row in cache[mapped]]
        result = self._uncached_python_mapped_import_candidates(mapped)
        if (cache is not None and len(cache) < 4096 and len(result) <= 256
                and self._query_python_mapped_target_rows + len(result) <= 16_384):
            # Callers may annotate dictionaries. Cache independent copies so
            # a local filter cannot contaminate a later imported identity.
            cache[mapped] = tuple(dict(row) for row in result)
            self._query_python_mapped_target_rows += len(result)
        return result

    def _uncached_python_mapped_import_candidates(self, mapped: str) -> list[dict[str, object]]:

        # A resolved standard-library import is authoritative even when the
        # external module is not part of the repository index.  The generic
        # suffix lookup below exists to bridge source roots such as
        # ``src.pkg.handlers`` to the runtime import ``pkg.handlers``; using
        # it for ``typing.cast`` would instead select unrelated local modules
        # such as ``pydantic.typing.cast`` and manufacture an ambiguity.
        exact_rows = self._connection.execute(
            "SELECT * FROM code_symbols WHERE qualified_name = ?",
            (mapped,),
        ).fetchall()
        if exact_rows:
            return [dict(row) for row in exact_rows]
        # ``import copy`` (and the equivalent ``import pkg.module``) carries
        # module identity even when this repository stores a source-root
        # prefix such as ``Lib.copy``.  Prefer the unique module suffix over
        # the global leaf-name pool, which also contains unrelated functions
        # named ``copy`` and would otherwise turn a valid test edge into an
        # ambiguity.
        escaped_mapped = mapped.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        module_rows = self._connection.execute(
            "SELECT * FROM code_symbols WHERE kind = 'module' "
            "AND (qualified_name = ? OR qualified_name LIKE ? ESCAPE '\\') "
            "ORDER BY qualified_name, file_path, start_line",
            (mapped, f"%.{escaped_mapped}"),
        ).fetchall()
        if module_rows:
            return [dict(row) for row in module_rows]
        if mapped.split(".", 1)[0] in _PYTHON_EXTERNAL_MODULE_ROOTS:
            return []

        # Imported attributes such as ``Scope.Function`` may not be indexed as
        # separate symbols. Walk to the nearest imported owner only after the
        # complete target has failed to resolve; this preserves the class as
        # evidence without inventing an enum-member symbol.
        probes = [mapped]
        while "." in probes[-1]:
            probes.append(probes[-1].rsplit(".", 1)[0])
        for probe in probes:
            matches = self._qualified_symbol_candidates(probe)
            if matches:
                return matches
        package_exports = self._python_package_export_candidates(mapped)
        if package_exports:
            return package_exports
        return []

    def _python_package_export_candidates(
        self, qualified: str
    ) -> list[dict[str, object]]:
        """Resolve ``package.Symbol`` through a package ``__init__.py`` re-export."""
        parts = [part for part in str(qualified).split(".") if part]
        if len(parts) < 2:
            return []
        for package_length in range(len(parts) - 1, 0, -1):
            package = parts[:package_length]
            attribute = ".".join(parts[package_length:])
            init_path = "/".join(package) + "/__init__.py"
            try:
                snapshot = self.workspace.snapshot(init_path)
            except (OSError, PolicyError):
                continue
            if snapshot.content is None:
                continue
            imports = self._python_import_bindings(init_path)
            mapped = imports.get(attribute)
            wildcard_targets = [
                str(row["dst_symbol"])
                for row in self._connection.execute(
                    "SELECT DISTINCT dst_symbol FROM code_edges "
                    "WHERE file_path = ? AND edge_type = 'IMPORTS' "
                    "AND dst_symbol LIKE ?",
                    (init_path, "%.*"),
                ).fetchall()
                if str(row["dst_symbol"]).endswith(".*")
            ]
            if not mapped:
                wildcard_prefixes = [
                    *(value[:-2] for value in imports.values() if value.endswith(".*")),
                    *(value[:-2] for value in wildcard_targets),
                ]
                wildcard_rows: list[dict[str, object]] = []
                for prefix in wildcard_prefixes:
                    escaped_prefix = (
                        prefix.replace("\\", "\\\\")
                        .replace("%", "\\%")
                        .replace("_", "\\_")
                    )
                    escaped_attribute = (
                        attribute.replace("\\", "\\\\")
                        .replace("%", "\\%")
                        .replace("_", "\\_")
                    )
                    rows = self._connection.execute(
                        "SELECT * FROM code_symbols WHERE qualified_name = ? "
                        "OR qualified_name LIKE ? ESCAPE '\\' ORDER BY qualified_name",
                        (
                            f"{prefix}.{attribute}",
                            f"{escaped_prefix}.{escaped_attribute}",
                        ),
                    ).fetchall()
                    wildcard_rows.extend(dict(row) for row in rows)
                if len({str(row.get("qualified_name", "")) for row in wildcard_rows}) == 1:
                    return wildcard_rows
                continue
            rows = self._qualified_symbol_candidates(mapped)
            if rows:
                return rows
        return []

    def _python_import_bindings(self, file_path: str) -> dict[str, str]:
        query_cache = self._query_python_imports
        if query_cache is not None and file_path in query_cache:
            return dict(query_cache[file_path])
        cached = self._python_import_cache.get(file_path)
        try:
            snapshot = self.workspace.snapshot(file_path)
        except (OSError, PolicyError):
            return {}
        if snapshot.content is None or snapshot.sha256 is None:
            return {}
        if cached is not None and cached[0] == snapshot.sha256:
            if query_cache is not None and len(query_cache) < 4096:
                query_cache[file_path] = dict(cached[1])
            return dict(cached[1])
        try:
            tree = ast.parse(decode_text(snapshot.content), filename=file_path)
        except (SyntaxError, ValueError):
            imports: dict[str, str] = {}
        else:
            module = Path(file_path).with_suffix("").as_posix().replace("/", ".")
            imports = _python_module_imports(tree, module)
        self._python_import_cache[file_path] = (snapshot.sha256, imports)
        if query_cache is not None and len(query_cache) < 4096:
            query_cache[file_path] = dict(imports)
        return dict(imports)

    def _contextual_javascript_endpoint_candidates(
        self, edge: dict[str, object], endpoint: str
    ) -> list[dict[str, object]] | None:
        """Resolve JS/TS imported endpoints against the current module.

        Import bindings are deterministic evidence for relative modules and
        exported names.  The resolver maps the source spelling to indexed
        module identities, but refuses to choose between duplicate exports.
        External package specifiers and untyped receiver methods intentionally
        fall back to the normal bounded resolver.
        """
        file_path = str(edge.get("file_path", ""))
        if Path(file_path).suffix.casefold() not in {
            ".js", ".jsx", ".ts", ".tsx", ".vue"
        }:
            return None
        provenance = str(edge.get("provenance", ""))
        if endpoint == str(edge.get("dst_symbol", "")):
            if ":local-parameter" in provenance:
                return []
            if ":destructured-reference" in provenance:
                return []
            if ":destructured-binding" in provenance:
                # The binding already carries a complete graph identity.
                # A missing target must not fall back to the imported owner.
                return self._qualified_symbol_candidates(endpoint)
        imports = self._javascript_import_bindings(file_path)
        if not imports:
            return None
        endpoint = str(endpoint).strip()
        if not endpoint:
            return None
        # The fallback analyzer may already have emitted a fully qualified
        # local symbol (for example ``usePayment.usePayment.submit``) after
        # resolving a destructured composable property.  Preserve that exact
        # graph identity before applying import-root mapping; mapping it as
        # though it were the source spelling ``usePayment.submit`` would add
        # the imported export name a second time and collapse the call to the
        # composable owner.
        already_resolved = any(
            endpoint == target or endpoint.startswith(target + ".")
            for target in imports.values()
        ) or ":destructured-binding" in str(edge.get("provenance", ""))
        exact = self._qualified_symbol_candidates(endpoint) if already_resolved else []
        if any(
            str(item.get("qualified_name", "")) == endpoint
            for item in exact
        ):
            return exact
        mapped = imports.get(endpoint)
        if mapped is None:
            root, separator, suffix = endpoint.partition(".")
            target = imports.get(root)
            if target and separator and suffix:
                mapped = f"{target}.{suffix}"
        if mapped is None:
            return None
        probes = [mapped]
        while "." in probes[-1]:
            probes.append(probes[-1].rsplit(".", 1)[0])
        for probe in probes:
            matches = self._qualified_symbol_candidates(probe)
            if matches:
                return matches
        return []

    def _javascript_import_bindings(self, file_path: str) -> dict[str, str]:
        query_cache = self._query_javascript_imports
        if query_cache is not None and file_path in query_cache:
            return dict(query_cache[file_path])
        cached = self._javascript_import_cache.get(file_path)
        try:
            snapshot = self.workspace.snapshot(file_path)
        except (OSError, PolicyError):
            return {}
        if snapshot.content is None or snapshot.sha256 is None:
            return {}
        if self._javascript_path_aliases is None:
            paths = self._iter_indexable_workspace_paths()
            self._javascript_path_aliases = JavaScriptPathAliases(
                self.workspace, paths, self.max_file_bytes, workspace_discovered=True
            )
        dependency_hash = snapshot.sha256 + ":" + self._javascript_path_aliases.digest
        if cached is not None and cached[0] == dependency_hash:
            if query_cache is not None and len(query_cache) < 4096:
                query_cache[file_path] = dict(cached[1])
            return dict(cached[1])
        with using_javascript_paths(self._javascript_path_aliases):
            imports = javascript_import_targets(file_path, decode_text(snapshot.content))
        self._javascript_import_cache[file_path] = (dependency_hash, imports)
        if query_cache is not None and len(query_cache) < 4096:
            query_cache[file_path] = dict(imports)
        return dict(imports)

    def _qualified_symbol_candidates(self, qualified: str) -> list[dict[str, object]]:
        cache = self._qualified_symbol_cache
        if cache is not None and qualified in cache:
            # Rows are immutable; callers get fresh dictionaries so a local
            # annotation or candidate filter cannot contaminate later lookups.
            return [dict(row) for row in cache[qualified]]
        escaped = (
            qualified.replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        if getattr(self, "_derived_symbol_leaves_ready", False):
            # Narrow the scan by the last dotted component, then apply the
            # original predicates. NOCASE matches SQLite LIKE's ASCII folding;
            # the final predicates still decide exact/suffix identity.
            rows = self._connection.execute(
                "SELECT * FROM code_symbols WHERE id IN ("
                "SELECT symbol_id FROM temp.derived_symbol_leaves WHERE leaf = ?) "
                "AND (qualified_name = ? OR qualified_name LIKE ? ESCAPE '\\') "
                "ORDER BY qualified_name, file_path, start_line",
                (qualified.rsplit('.', 1)[-1], qualified, f"%.{escaped}"),
            ).fetchall()
        else:
            rows = self._connection.execute(
                "SELECT * FROM code_symbols WHERE id IN ("
                "SELECT id FROM code_symbols WHERE qualified_name = ? UNION "
                "SELECT id FROM code_symbols WHERE qualified_name LIKE ? ESCAPE '\\') "
                "ORDER BY qualified_name, file_path, start_line",
                (qualified, f"%.{escaped}"),
            ).fetchall()
        if (
            cache is not None
            and len(cache) < 4096
            and len(rows) <= 256
            and self._qualified_symbol_cache_rows + len(rows) <= 16_384
        ):
            cache[qualified] = tuple(rows)
            self._qualified_symbol_cache_rows += len(rows)
        return [dict(row) for row in rows]

    def _typed_parameter_candidates(
        self, edge: dict[str, object], endpoint: str
    ) -> list[dict[str, object]] | None:
        """Resolve a bare parameter reference from its explicit annotation."""
        file_path = str(edge.get("file_path", ""))
        source = str(edge.get("src_symbol", ""))
        if (
            not file_path.casefold().endswith(".py")
            or not endpoint
            or "." in endpoint
            or not source
        ):
            return None
        try:
            snapshot = self.workspace.snapshot(file_path)
            if snapshot.content is None:
                return None
            tree = ast.parse(decode_text(snapshot.content), filename=file_path)
        except (OSError, PolicyError, SyntaxError, ValueError):
            return None
        module = Path(file_path).with_suffix("").as_posix().replace("/", ".")
        reference_targets = _python_reference_targets(tree, module)
        for function, qualified_name in _python_callable_nodes(tree, module):
            if qualified_name != source:
                continue
            arguments = (
                *function.args.posonlyargs,
                *function.args.args,
                *function.args.kwonlyargs,
            )
            for argument in arguments:
                if argument.arg != endpoint or argument.annotation is None:
                    continue
                raw = _python_name(argument.annotation)
                if not raw:
                    continue
                root, separator, suffix = raw.partition(".")
                imported = reference_targets.get(root)
                if imported and imported == root and not separator:
                    resolved = f"{module}.{raw}"
                elif imported:
                    resolved = (
                        f"{imported}.{suffix}"
                        if separator and suffix
                        else imported
                    )
                else:
                    resolved = raw
                matches = self._qualified_symbol_candidates(resolved)
                if matches:
                    return matches
        return None

    def _lexical_endpoint_candidates(
        self, edge: dict[str, object], source: str, endpoint: str
    ) -> list[dict[str, object]] | None:
        if (
            str(edge.get("src_symbol", "")) != source
            or str(edge.get("file_path", "")).rsplit(".", 1)[-1] != "py"
            or "." in endpoint
            or not self._is_callable_symbol(source)
        ):
            return None
        file_path = str(edge["file_path"])
        module = Path(file_path).with_suffix("").as_posix().replace("/", ".")
        names = (f"{source}.{endpoint}", f"{module}.{endpoint}")
        rows = self._connection.execute(
            "SELECT * FROM code_symbols WHERE qualified_name IN (?, ?) "
            "AND file_path = ? AND kind IN ('function', 'method', 'test', 'class')",
            (*names, file_path),
        ).fetchall()
        return [dict(row) for row in rows] if rows else None

    @staticmethod
    def _add_slice_symbol(
        symbol: dict[str, object],
        destination: list[dict[str, object]],
        seen: set[tuple[str, str, int]],
    ) -> None:
        key = (
            str(symbol["qualified_name"]),
            str(symbol["file_path"]),
            int(symbol["start_line"]),
        )
        if key not in seen:
            seen.add(key)
            destination.append(symbol)

    def _replace_file(
        self,
        path: str,
        file_hash: str,
        mtime_ns: int,
        size: int,
        language: str,
        analyzer: str,
        symbols: Sequence[SymbolRecord],
        edges: Sequence[EdgeRecord],
        *,
        index_version: str = CODE_INDEX_DERIVATION_VERSION,
    ) -> None:
        self._connection.execute("DELETE FROM code_symbols WHERE file_path = ?", (path,))
        self._connection.execute("DELETE FROM code_edges WHERE file_path = ?", (path,))
        self._connection.execute(
            "DELETE FROM code_python_route_declarations WHERE file_path = ?", (path,)
        )
        self._connection.execute(
            "INSERT INTO code_files(path, file_hash, mtime_ns, size, language, analyzer, index_version) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(path) DO UPDATE SET file_hash=excluded.file_hash, "
            "mtime_ns=excluded.mtime_ns, size=excluded.size, language=excluded.language, "
            "analyzer=excluded.analyzer, index_version=excluded.index_version, "
            "indexed_at=CURRENT_TIMESTAMP",
            (
                path,
                file_hash,
                mtime_ns,
                size,
                language,
                analyzer,
                index_version,
            ),
        )
        self._connection.executemany(
            "INSERT INTO code_symbols(name, qualified_name, kind, file_path, start_line, end_line, "
            "file_hash, confidence, provenance) VALUES (:name, :qualified_name, :kind, :file_path, "
            ":start_line, :end_line, :file_hash, :confidence, :provenance)",
            [asdict(item) for item in symbols],
        )
        self._connection.executemany(
            "INSERT INTO code_edges(src_symbol, dst_symbol, edge_type, file_path, line, file_hash, "
            "confidence, provenance) VALUES (:src_symbol, :dst_symbol, :edge_type, :file_path, :line, "
            ":file_hash, :confidence, :provenance)",
            [asdict(item) for item in edges],
        )
        if language == "python":
            self._connection.executemany(
                "INSERT OR IGNORE INTO code_python_route_declarations "
                "(file_path, file_hash, line, route, handler, confidence, provenance) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (path, file_hash, edge.line, edge.src_symbol, edge.dst_symbol,
                     edge.confidence, edge.provenance)
                    for edge in edges if edge.edge_type == "ROUTES_TO"
                ],
            )

    def _materialize_python_router_mounts(self) -> None:
        """Add hash-bound routes for literal cross-file router mounts.

        Route decorators are intentionally analyzed file-locally.  This pass
        adds the application mount prefix only when an explicit import binding
        and a literal FastAPI/Flask registration prefix prove
        the connection. The local declaration is stored separately so it does
        not masquerade as a public endpoint after the router has been mounted.
        """

        self._connection.execute(
            "DELETE FROM code_edges WHERE provenance = 'python-ast:router-mount'"
        )
        self._connection.execute(
            "DELETE FROM code_symbols WHERE provenance = 'python-ast:router-mount'"
        )
        self._connection.execute(
            "DELETE FROM code_python_route_declarations "
            "WHERE file_path NOT IN (SELECT path FROM code_files)"
        )
        sources: dict[str, tuple[str, str]] = {}
        for indexed in self._connection.execute(
            "SELECT DISTINCT f.path, f.file_hash FROM code_files f "
            "JOIN code_edges e ON e.file_path = f.path "
            "WHERE f.language = 'python' AND f.analyzer = 'python-ast' AND ("
            "(e.edge_type = 'IMPORTS' AND "
            "(e.dst_symbol = 'fastapi' OR e.dst_symbol LIKE 'fastapi.%' "
            "OR e.dst_symbol = 'flask' OR e.dst_symbol LIKE 'flask.%')) OR "
            "(e.edge_type = 'CALLS' AND "
            "(e.dst_symbol LIKE '%.include_router' OR "
            "e.dst_symbol LIKE '%.register_blueprint'))) "
            "ORDER BY f.path"
        ):
            relative = str(indexed["path"])
            snapshot = self.workspace.snapshot(relative)
            if snapshot.sha256 != indexed["file_hash"]:
                continue
            source = decode_text(snapshot.content or b"")
            sources[relative] = (source, str(snapshot.sha256))
        self._connection.execute(
            "DELETE FROM code_index_diagnostics WHERE phase = 'router-mount' AND language = 'python'"
        )
        mounts, mount_diagnostics, registered = _python_router_mounts(sources)
        for path, messages in mount_diagnostics.items():
            self._record_index_diagnostic(
                path=path,
                file_hash=sources[path][1],
                language="python",
                phase="router-mount",
                error=ValueError("; ".join(sorted(messages))),
                analyzer="python-ast:router-mount",
            )
        decorators = {
            path: _python_route_decorators(source)
            for path, (source, _hash) in sources.items()
        }
        declaration_rows = self._connection.execute(
            "SELECT d.* FROM code_python_route_declarations d "
            "JOIN code_files f ON f.path = d.file_path AND f.file_hash = d.file_hash "
            "ORDER BY d.file_path, d.line, d.route, d.handler"
        ).fetchall()
        declarations: dict[tuple[str, str], list[sqlite3.Row]] = {}
        for row in declaration_rows:
            path, line = str(row["file_path"]), int(row["line"])
            receiver, _raw_path = decorators.get(path, {}).get(line, ("", ""))
            declarations.setdefault((path, receiver), []).append(row)
            self._connection.execute(
                "DELETE FROM code_edges WHERE src_symbol = ? AND dst_symbol = ? "
                "AND edge_type = 'ROUTES_TO' AND file_path = ? AND line = ?",
                (row["route"], row["handler"], path, line),
            )
            self._connection.execute(
                "DELETE FROM code_symbols WHERE kind = 'api_route' "
                "AND qualified_name = ? AND file_path = ? AND start_line = ?",
                (row["route"], path, line),
            )
            if (path, receiver) not in registered:
                self._persist_api_route(
                    str(row["route"]), row, path, str(row["file_hash"]), line,
                    str(row["provenance"]), float(row["confidence"]),
                )
        for target_path, target_name, prefix, mount_path, mount_hash, mount_line in mounts:
            for row in declarations.get((target_path, target_name), []):
                route = str(row["route"])
                method, separator, _local_path = route.partition(" ")
                _receiver, path = decorators.get(target_path, {}).get(int(row["line"]), ("", ""))
                if not separator or not path.startswith("/"):
                    continue
                mounted = canonical_api_route(method, join_api_paths(prefix, path))
                if not mounted:
                    continue
                exists = self._connection.execute(
                    "SELECT 1 FROM code_edges WHERE src_symbol = ? AND dst_symbol = ? "
                    "AND edge_type = 'ROUTES_TO' AND file_path = ? AND line = ? LIMIT 1",
                    (mounted, str(row["handler"]), mount_path, mount_line),
                ).fetchone()
                if exists:
                    continue
                self._persist_api_route(
                    mounted, row, mount_path, mount_hash, mount_line,
                    "python-ast:router-mount", float(row["confidence"]) * 0.95,
                )

    def _materialize_django_url_mounts(self) -> None:
        """Expand conservative Django ``urlpatterns``/``include`` routes.

        The ordinary Python analyzer records a local ``path()`` call, but an
        ``include()`` target is a module boundary rather than a view.  Rebuild
        those candidates from current hash-matched sources and keep every
        include line as an independently inspectable witness.
        """
        self._connection.execute(
            "DELETE FROM code_edges WHERE provenance = 'python-ast:django-urlconf'"
        )
        self._connection.execute(
            "DELETE FROM code_symbols WHERE provenance = 'python-ast:django-urlconf'"
        )
        self._connection.execute(
            "DELETE FROM code_index_diagnostics WHERE phase = 'django-urlconf' AND language = 'python'"
        )
        sources: dict[str, tuple[str, str]] = {}
        for indexed in self._connection.execute(
            "SELECT DISTINCT f.path, f.file_hash FROM code_files f "
            "JOIN code_edges e ON e.file_path = f.path "
            "WHERE f.language = 'python' AND f.analyzer = 'python-ast' AND ("
            "(e.edge_type = 'IMPORTS' AND (e.dst_symbol = 'django' OR e.dst_symbol LIKE 'django.%')) OR "
            "(e.edge_type = 'CALLS' AND e.dst_symbol LIKE '%.include')) "
            "ORDER BY f.path"
        ):
            relative = str(indexed["path"])
            snapshot = self.workspace.snapshot(relative)
            if snapshot.sha256 == indexed["file_hash"]:
                sources[relative] = (decode_text(snapshot.content or b""), str(snapshot.sha256))
        if not sources:
            return
        # URLconfs commonly import plain Python view functions from modules
        # that have no Django import of their own. Include every current
        # Python snapshot once a Django boundary is detected so the handler
        # binding can be proven without importing application code.
        for indexed in self._connection.execute(
            "SELECT path, file_hash FROM code_files "
            "WHERE language = 'python' AND analyzer = 'python-ast' ORDER BY path"
        ):
            relative = str(indexed["path"])
            if relative in sources:
                continue
            snapshot = self.workspace.snapshot(relative)
            if snapshot.sha256 == indexed["file_hash"]:
                sources[relative] = (decode_text(snapshot.content or b""), str(snapshot.sha256))
        cleanup, routes, diagnostics = django_url_routes(sources)
        for path, messages in diagnostics.items():
            if path not in sources:
                continue
            self._record_index_diagnostic(
                path=path,
                file_hash=sources[path][1],
                language="python",
                phase="django-urlconf",
                error=ValueError("; ".join(sorted(messages))),
                analyzer="python-ast:django-urlconf",
            )
        # Remove local path() candidates that this pass has claimed, including
        # the analyzer's placeholder ``include`` handler.  A route is then
        # materialized only from the expanded, current URLconf result.
        for item in cleanup:
            path = str(item.get("file_path", ""))
            line = int(item.get("line", 0) or 0)
            if not path or line <= 0:
                continue
            self._connection.execute(
                "DELETE FROM code_edges WHERE edge_type = 'ROUTES_TO' AND file_path = ? AND line = ?",
                (path, line),
            )
            self._connection.execute(
                "DELETE FROM code_symbols WHERE kind = 'api_route' AND file_path = ? AND start_line = ?",
                (path, line),
            )
        for route in routes:
            route_path = str(route.get("file_path", ""))
            if route_path not in sources:
                continue
            witnesses = route.get("witnesses", ())
            if not isinstance(witnesses, (list, tuple)) or not witnesses:
                witnesses = [(route_path, sources[route_path][1], int(route.get("line", 1)))]
            for evidence in witnesses:
                if not isinstance(evidence, (list, tuple)) or len(evidence) != 3:
                    continue
                evidence_path, evidence_hash, evidence_line = map(str, evidence)
                if evidence_path not in sources or sources[evidence_path][1] != evidence_hash:
                    continue
                exists = self._connection.execute(
                    "SELECT 1 FROM code_edges WHERE src_symbol = ? AND dst_symbol = ? "
                    "AND edge_type = 'ROUTES_TO' AND file_path = ? AND line = ? LIMIT 1",
                    (route["route"], route["handler"], evidence_path, int(evidence_line)),
                ).fetchone()
                if exists:
                    continue
                self._persist_api_route(
                    str(route["route"]), route, evidence_path, evidence_hash,
                    int(evidence_line), "python-ast:django-urlconf",
                    float(route.get("confidence", 0.9)) * 0.95,
                )

    def _materialize_express_router_mounts(self) -> None:
        self._connection.execute(
            "DELETE FROM code_edges WHERE provenance LIKE 'javascript-static:router-%'"
        )
        self._connection.execute(
            "DELETE FROM code_symbols WHERE provenance LIKE 'javascript-static:router-%'"
        )
        self._connection.execute(
            "DELETE FROM code_index_diagnostics WHERE phase = 'router-mount' "
            "AND language IN ('javascript', 'typescript')"
        )
        sources: dict[str, tuple[str, str]] = {}
        languages: dict[str, str] = {}
        for indexed in self._connection.execute(
            "SELECT DISTINCT f.path, f.file_hash, f.language FROM code_files f "
            "JOIN code_edges e ON e.file_path = f.path "
            "WHERE f.language IN ('javascript', 'typescript') AND ("
            "(e.edge_type = 'IMPORTS' AND e.dst_symbol = 'express') OR "
            "(e.edge_type = 'CALLS' AND e.dst_symbol LIKE '%.use')) ORDER BY f.path"
        ):
            path = str(indexed["path"])
            snapshot = self.workspace.snapshot(path)
            if snapshot.sha256 != indexed["file_hash"]:
                continue
            sources[path] = (decode_text(snapshot.content or b""), str(snapshot.sha256))
            languages[path] = str(indexed["language"])
        routes, mounts, diagnostics, registered = express_router_mounts(sources)
        for path, messages in diagnostics.items():
            self._record_index_diagnostic(
                path=path, file_hash=sources[path][1], language=languages[path],
                phase="router-mount", error=ValueError("; ".join(sorted(messages))),
                analyzer="javascript-static:router-mount",
            )
        declarations: dict[tuple[str, str], list[dict[str, object]]] = {}
        for row in routes:
            path, line = str(row["file_path"]), int(row["line"])
            if row.get("cleanup_only"):
                self._connection.execute(
                    "DELETE FROM code_edges WHERE edge_type = 'ROUTES_TO' AND file_path = ? AND line = ?",
                    (path, line),
                )
                self._connection.execute(
                    "DELETE FROM code_symbols WHERE kind = 'api_route' AND file_path = ? AND start_line = ?",
                    (path, line),
                )
                continue
            declarations.setdefault((path, str(row["receiver"])), []).append(row)
            self._connection.execute(
                "DELETE FROM code_edges WHERE src_symbol = ? AND edge_type = 'ROUTES_TO' "
                "AND file_path = ? AND line = ?", (row["route"], path, line),
            )
            self._connection.execute(
                "DELETE FROM code_symbols WHERE kind = 'api_route' "
                "AND qualified_name = ? AND file_path = ? AND start_line = ?",
                (row["route"], path, line),
            )
        for row in routes:
            if row.get("cleanup_only"):
                continue
            path, receiver = str(row["file_path"]), str(row["receiver"])
            if (path, receiver) not in registered:
                self._persist_api_route(
                    str(row["route"]), row, path, str(row["file_hash"]), int(row["line"]),
                    str(row["provenance"]), float(row["confidence"]),
                )
        for target_path, target_name, prefix, mount_path, mount_hash, mount_line in mounts:
            for row in declarations.get((target_path, target_name), []):
                method, _separator, path = str(row["route"]).partition(" ")
                route = canonical_api_route(method, join_api_paths(prefix, path))
                exists = self._connection.execute(
                    "SELECT 1 FROM code_edges WHERE src_symbol = ? AND dst_symbol = ? "
                    "AND edge_type = 'ROUTES_TO' AND file_path = ? AND line = ? LIMIT 1",
                    (route, row["handler"], mount_path, mount_line),
                ).fetchone()
                if not exists:
                    self._persist_api_route(
                        route, row, mount_path, mount_hash, mount_line,
                        "javascript-static:router-mount", float(row["confidence"]) * 0.95,
                    )

    def _materialize_nest_global_prefixes(self) -> None:
        """Expand literal NestJS ``setGlobalPrefix`` calls across controllers.

        Tree-sitter/heuristic analysis correctly identifies a controller's
        local route, but the application bootstrap owns the public prefix.
        Rebuild only the route edges whose handler is a controller method and
        retain the bootstrap file, line, and hash as the mount witness.
        """
        self._connection.execute(
            "DELETE FROM code_edges WHERE provenance = 'javascript-static:nest-global-prefix'"
        )
        self._connection.execute(
            "DELETE FROM code_symbols WHERE provenance = 'javascript-static:nest-global-prefix'"
        )
        self._connection.execute(
            "DELETE FROM code_index_diagnostics WHERE phase = 'nest-module' "
            "AND analyzer = 'javascript-static:nest-prefix' "
            "AND language IN ('javascript', 'typescript')"
        )
        sources: dict[str, tuple[str, str]] = {}
        controller_paths: set[str] = set()
        for indexed in self._connection.execute(
            "SELECT path, file_hash, language FROM code_files "
            "WHERE language IN ('javascript', 'typescript') ORDER BY path"
        ):
            path = str(indexed["path"])
            snapshot = self.workspace.snapshot(path)
            if snapshot.sha256 != indexed["file_hash"]:
                continue
            source = decode_text(snapshot.content or b"")
            if "setGlobalPrefix" in source:
                sources[path] = (source, str(snapshot.sha256))
            if has_nest_controller_decorator(source):
                controller_paths.add(path)
        prefixes, diagnostics = nest_global_prefixes(sources)
        for path, messages in diagnostics.items():
            if path not in sources:
                continue
            self._record_index_diagnostic(
                path=path,
                file_hash=sources[path][1],
                language="typescript" if path.lower().endswith((".ts", ".tsx")) else "javascript",
                phase="nest-module",
                error=ValueError("; ".join(messages)),
                analyzer="javascript-static:nest-prefix",
            )
        if not prefixes:
            return
        # One literal prefix may be present in a bootstrap file more than once
        # (for instance in a test setup). Preserve every call as a witness,
        # while avoiding duplicate route edges for the same line.
        routes = self._connection.execute(
            "SELECT s.*, s.start_line AS line, e.dst_symbol AS handler, "
            "e.confidence AS edge_confidence "
            "FROM code_symbols s JOIN code_edges e "
            "ON e.src_symbol = s.qualified_name AND e.edge_type = 'ROUTES_TO' "
            "WHERE s.kind = 'api_route' AND e.provenance NOT LIKE 'javascript-static:nest-global-prefix' "
            "ORDER BY s.file_path, s.start_line, s.qualified_name"
        ).fetchall()
        for prefix in prefixes:
            for row in routes:
                if str(row["file_path"]) not in controller_paths:
                    continue
                local_route = str(row["qualified_name"])
                method, separator, local_path = local_route.partition(" ")
                if not separator or not local_path.startswith("/"):
                    continue
                mounted = canonical_api_route(method, join_api_paths(prefix.path, local_path))
                if not mounted or mounted == local_route:
                    continue
                exists = self._connection.execute(
                    "SELECT 1 FROM code_edges WHERE src_symbol = ? AND dst_symbol = ? "
                    "AND edge_type = 'ROUTES_TO' AND file_path = ? AND line = ? LIMIT 1",
                    (mounted, str(row["handler"]), prefix.file_path, prefix.line),
                ).fetchone()
                if exists:
                    continue
                self._persist_api_route(
                    mounted,
                    row,
                    prefix.file_path,
                    prefix.file_hash,
                    prefix.line,
                    "javascript-static:nest-global-prefix",
                    min(float(row["confidence"]), float(row["edge_confidence"])) * 0.95,
                )

    def _materialize_nest_module_registrations(self) -> None:
        """Persist literal ``@Module`` registration relationships.

        The decorator metadata is kept separate from route mounting so a
        bootstrap prefix can be stale or unresolved without hiding the
        controller/module registration evidence.  Dynamic metadata is stored
        as a diagnostic and never expanded into a guessed graph edge.
        """
        provenance = "javascript-static:nest-module"
        self._connection.execute(
            "DELETE FROM code_edges WHERE provenance LIKE ?", (provenance + "%",)
        )
        self._connection.execute(
            "DELETE FROM code_index_diagnostics WHERE phase = 'nest-module' "
            "AND language IN ('javascript', 'typescript')"
        )
        sources: dict[str, tuple[str, str]] = {}
        for indexed in self._connection.execute(
            "SELECT path, file_hash FROM code_files "
            "WHERE language IN ('javascript', 'typescript') ORDER BY path"
        ):
            path = str(indexed["path"])
            snapshot = self.workspace.snapshot(path)
            if snapshot.sha256 != indexed["file_hash"]:
                continue
            source = decode_text(snapshot.content or b"")
            if "@Module" in source:
                sources[path] = (source, str(snapshot.sha256))
        metadata, diagnostics = extract_nest_modules(sources)
        for path, messages in diagnostics.items():
            self._record_index_diagnostic(
                path=path,
                file_hash=sources[path][1],
                language="typescript" if path.lower().endswith((".ts", ".tsx")) else "javascript",
                phase="nest-module",
                error=ValueError("; ".join(messages)),
                analyzer=provenance,
            )
        for item in metadata:
            source_module = javascript_module_name(item.file_path)
            source_text = sources[item.file_path][0]
            bindings = javascript_import_targets(item.file_path, source_text)
            module_symbol = f"{source_module}.{item.module_name}"
            module_row = self._connection.execute(
                "SELECT 1 FROM code_symbols WHERE qualified_name = ? LIMIT 1",
                (module_symbol,),
            ).fetchone()
            if not module_row:
                continue
            for registration in item.registrations:
                root, separator, suffix = registration.target_name.partition(".")
                target_symbol = bindings.get(root, "")
                if target_symbol and separator and suffix:
                    target_symbol = f"{target_symbol}.{suffix}"
                if not target_symbol:
                    target_symbol = f"{source_module}.{registration.target_name}"
                target_row = self._connection.execute(
                    "SELECT qualified_name FROM code_symbols WHERE qualified_name = ? LIMIT 1",
                    (target_symbol,),
                ).fetchone()
                if not target_row:
                    # Import specifiers such as ``./orders.controller`` lose
                    # the dotted basename in the shared JS module normalizer
                    # (it must also accept extensionless package imports).
                    # Recover only when the exported class name is unique in
                    # the repository; ambiguity remains unresolved.
                    candidates = self._connection.execute(
                        "SELECT qualified_name FROM code_symbols "
                        "WHERE name = ? AND kind IN ('class', 'interface') "
                        "ORDER BY qualified_name",
                        (root,),
                    ).fetchall()
                    if len(candidates) == 1:
                        target_symbol = str(candidates[0]["qualified_name"])
                        target_row = candidates[0]
                if not target_row:
                    continue
                edge_type = "IMPORTS" if registration.category == "imports" else "DEFINES"
                edge_provenance = f"{provenance}:{registration.category}"
                exists = self._connection.execute(
                    "SELECT 1 FROM code_edges WHERE src_symbol = ? AND dst_symbol = ? "
                    "AND edge_type = ? AND file_path = ? AND line = ? LIMIT 1",
                    (
                        module_symbol,
                        target_symbol,
                        edge_type,
                        registration.file_path,
                        registration.line,
                    ),
                ).fetchone()
                if exists:
                    continue
                self._connection.execute(
                    "INSERT INTO code_edges(src_symbol, dst_symbol, edge_type, file_path, "
                    "line, file_hash, confidence, provenance) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        module_symbol,
                        target_symbol,
                        edge_type,
                        registration.file_path,
                        registration.line,
                        registration.file_hash,
                        0.94,
                        edge_provenance,
                    ),
                )

    def _materialize_nest_injection_edges(self) -> None:
        """Bind explicit NestJS constructor injections to provider methods.

        A raw TypeScript call such as ``this.paymentService.confirm()`` is
        useful evidence but does not identify the provider by itself.  When a
        constructor parameter or class field carries a single concrete type,
        and that type resolves to one indexed class, retain the raw call and
        add a hash-bound qualified ``CALLS`` edge. Dynamic, duplicate, or
        untyped dependencies stay unresolved with a diagnostic.
        """
        provenance = "javascript-static:nest-di"
        self._connection.execute(
            "DELETE FROM code_edges WHERE provenance LIKE ?", (provenance + "%",)
        )
        self._connection.execute(
            "DELETE FROM code_index_diagnostics WHERE phase = 'nest-di' "
            "AND language IN ('javascript', 'typescript')"
        )
        sources: dict[str, tuple[str, str]] = {}
        for indexed in self._connection.execute(
            "SELECT path, file_hash FROM code_files "
            "WHERE language IN ('javascript', 'typescript') ORDER BY path"
        ):
            path = str(indexed["path"])
            snapshot = self.workspace.snapshot(path)
            if snapshot.sha256 != indexed["file_hash"]:
                continue
            source = decode_text(snapshot.content or b"")
            # Constructor type annotations are common in arbitrary TypeScript
            # tests and compiler code. Restrict the Nest DI pass to explicit
            # Nest signals or conventional provider/controller filenames so a
            # generic class such as ``Test`` cannot create repository-wide
            # ambiguity diagnostics.
            basename = Path(path).name.casefold()
            nest_filename = any(
                marker in basename
                for marker in (
                    ".controller.", ".service.", ".provider.", ".module.",
                    ".gateway.", ".resolver.", ".guard.", ".interceptor.",
                    ".pipe.", ".middleware.", ".consumer.",
                )
            )
            nest_source = bool(
                re.search(
                    r"(?:from|require\s*\()\s*['\"]@nestjs/|"
                    r"@(?:Controller|Injectable|Module|Inject|Catch|Guard|"
                    r"Interceptor|Pipe|Middleware|Gateway|Resolver|Processor)\b",
                    source,
                )
            )
            if ("constructor" in source or ":" in source) and (nest_filename or nest_source):
                sources[path] = (source, str(snapshot.sha256))
        injections, diagnostics = extract_nest_injections(sources)
        for path, messages in diagnostics.items():
            self._record_index_diagnostic(
                path=path,
                file_hash=sources[path][1],
                language="typescript" if path.lower().endswith((".ts", ".tsx")) else "javascript",
                phase="nest-di",
                error=ValueError("; ".join(messages)),
                analyzer=provenance,
            )
        for injection in injections:
            module = javascript_module_name(injection.file_path)
            owner = f"{module}.{injection.class_name}"
            source_text = sources[injection.file_path][0]
            bindings = javascript_import_targets(injection.file_path, source_text)
            imported_type = bindings.get(injection.type_name, "")
            class_rows = self._connection.execute(
                "SELECT qualified_name, file_path FROM code_symbols "
                "WHERE kind IN ('class', 'interface') AND name = ? "
                "ORDER BY qualified_name",
                (injection.type_name,),
            ).fetchall()
            if imported_type:
                # The shared JavaScript module normalizer intentionally strips
                # the final dotted component as if it were a file extension.
                # An extensionless import such as ``./payments.service`` can
                # therefore produce ``payments.PaymentService`` while the
                # indexed class is ``payments.service.PaymentService``.  Keep
                # exact import binding as the first choice, then use the
                # imported module prefix only when it identifies one class.
                imported_name = imported_type.rsplit(".", 1)[-1]
                if not class_rows and imported_name != injection.type_name:
                    class_rows = self._connection.execute(
                        "SELECT qualified_name, file_path FROM code_symbols "
                        "WHERE kind IN ('class', 'interface') AND name = ? "
                        "ORDER BY qualified_name",
                        (imported_name,),
                    ).fetchall()
                class_rows = [
                    row for row in class_rows
                    if str(row["qualified_name"]) == imported_type
                ]
                if not class_rows:
                    imported_module = imported_type.rsplit(".", 1)[0]
                    candidates = [
                        row for row in (
                            self._connection.execute(
                                "SELECT qualified_name, file_path FROM code_symbols "
                                "WHERE kind IN ('class', 'interface') AND name = ? "
                                "ORDER BY qualified_name",
                                (imported_name,),
                            ).fetchall()
                        )
                        if str(row["qualified_name"]).startswith(imported_module + ".")
                    ]
                    if len(candidates) == 1:
                        class_rows = candidates
                    elif len(candidates) > 1:
                        self._record_index_diagnostic(
                            path=injection.file_path,
                            file_hash=injection.file_hash,
                            language="typescript" if injection.file_path.lower().endswith((".ts", ".tsx")) else "javascript",
                            phase="nest-di",
                            error=ValueError(
                                f"ambiguous provider type {injection.type_name}: "
                                f"{len(candidates)} imported candidates"
                            ),
                            analyzer=provenance,
                        )
            if len(class_rows) != 1:
                if not imported_type and len(class_rows) > 1:
                    self._record_index_diagnostic(
                        path=injection.file_path,
                        file_hash=injection.file_hash,
                        language="typescript" if injection.file_path.lower().endswith((".ts", ".tsx")) else "javascript",
                        phase="nest-di",
                        error=ValueError(
                            f"ambiguous provider type {injection.type_name}: "
                            f"{len(class_rows)} indexed candidates"
                        ),
                        analyzer=provenance,
                    )
                continue
            target_class = str(class_rows[0]["qualified_name"])
            rows = self._connection.execute(
                "SELECT * FROM code_edges WHERE edge_type = 'CALLS' "
                "AND file_path = ? AND src_symbol LIKE ? "
                "AND (dst_symbol LIKE ? OR dst_symbol LIKE ?) "
                "ORDER BY line, id",
                (
                    injection.file_path,
                    owner + ".%",
                    "this." + injection.property_name + ".%",
                    injection.property_name + ".%",
                ),
            ).fetchall()
            for row in rows:
                destination = str(row["dst_symbol"])
                prefix = "this." + injection.property_name + "."
                short_prefix = injection.property_name + "."
                if destination.startswith(prefix):
                    method = destination[len(prefix):]
                elif destination.startswith(short_prefix):
                    method = destination[len(short_prefix):]
                else:
                    continue
                if not re.fullmatch(r"[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*", method):
                    continue
                target = f"{target_class}.{method}"
                target_methods = self._connection.execute(
                    "SELECT 1 FROM code_symbols WHERE qualified_name = ? "
                    "AND kind IN ('method', 'function') LIMIT 1",
                    (target,),
                ).fetchall()
                if len(target_methods) != 1:
                    continue
                exists = self._connection.execute(
                    "SELECT 1 FROM code_edges WHERE src_symbol = ? AND dst_symbol = ? "
                    "AND edge_type = 'CALLS' AND file_path = ? AND line = ? LIMIT 1",
                    (
                        str(row["src_symbol"]), target, injection.file_path, int(row["line"]),
                    ),
                ).fetchone()
                if exists:
                    continue
                self._connection.execute(
                    "INSERT INTO code_edges(src_symbol, dst_symbol, edge_type, file_path, "
                    "line, file_hash, confidence, provenance) VALUES (?, ?, 'CALLS', ?, ?, ?, ?, ?)",
                    (
                        str(row["src_symbol"]), target, injection.file_path,
                        int(row["line"]), str(row["file_hash"]),
                        min(float(row["confidence"]), 0.94) * 0.92, provenance,
                    ),
                )

    def _materialize_nest_event_edges(self) -> None:
        """Materialize literal NestJS ``@OnEvent`` consumer relationships."""
        provenance = "javascript-static:nest-event"
        synthetic_provenance = "semantic-derived:" + provenance
        self._connection.execute(
            "DELETE FROM code_edges WHERE provenance LIKE ?", (provenance + "%",)
        )
        self._connection.execute(
            "DELETE FROM code_symbols WHERE provenance = ?", (synthetic_provenance,)
        )
        self._connection.execute(
            "DELETE FROM code_index_diagnostics WHERE phase = 'nest-event' "
            "AND language IN ('javascript', 'typescript')"
        )
        sources: dict[str, tuple[str, str]] = {}
        for indexed in self._connection.execute(
            "SELECT path, file_hash FROM code_files "
            "WHERE language IN ('javascript', 'typescript') ORDER BY path"
        ):
            path = str(indexed["path"])
            snapshot = self.workspace.snapshot(path)
            if snapshot.sha256 != indexed["file_hash"]:
                continue
            source = decode_text(snapshot.content or b"")
            if "OnEvent" in source:
                sources[path] = (source, str(snapshot.sha256))
        handlers, diagnostics = extract_nest_event_handlers(sources)
        for path, messages in diagnostics.items():
            self._record_index_diagnostic(
                path=path,
                file_hash=sources[path][1],
                language="typescript" if path.lower().endswith((".ts", ".tsx")) else "javascript",
                phase="nest-event",
                error=ValueError("; ".join(messages)),
                analyzer=provenance,
            )
        for handler in handlers:
            module = javascript_module_name(handler.file_path)
            owner = f"{module}.{handler.class_name}.{handler.method_name}"
            method_row = self._connection.execute(
                "SELECT 1 FROM code_symbols WHERE qualified_name = ? AND kind IN ('method', 'function') LIMIT 1",
                (owner,),
            ).fetchone()
            if not method_row:
                continue
            event_row = self._connection.execute(
                "SELECT 1 FROM code_symbols WHERE qualified_name = ? AND kind = 'event' LIMIT 1",
                (handler.event_name,),
            ).fetchone()
            if not event_row:
                self._connection.execute(
                    "INSERT INTO code_symbols(name, qualified_name, kind, file_path, start_line, end_line, "
                    "file_hash, confidence, provenance) VALUES (?, ?, 'event', ?, ?, ?, ?, ?, ?)",
                    (
                        handler.event_name.rsplit(".", 1)[-1], handler.event_name,
                        handler.file_path, handler.line, handler.line, handler.file_hash,
                        0.78, synthetic_provenance,
                    ),
                )
            exists = self._connection.execute(
                "SELECT 1 FROM code_edges WHERE src_symbol = ? AND dst_symbol = ? "
                "AND edge_type = 'CONSUMES' AND file_path = ? AND line = ? LIMIT 1",
                (owner, handler.event_name, handler.file_path, handler.line),
            ).fetchone()
            if exists:
                continue
            self._connection.execute(
                "INSERT INTO code_edges(src_symbol, dst_symbol, edge_type, file_path, line, "
                "file_hash, confidence, provenance) VALUES (?, ?, 'CONSUMES', ?, ?, ?, ?, ?)",
                (
                    owner, handler.event_name, handler.file_path, handler.line, handler.file_hash,
                    0.88, provenance,
                ),
            )

    def _persist_api_route(
        self, route: str, declaration: sqlite3.Row | dict[str, object], evidence_path: str,
        evidence_hash: str, evidence_line: int, provenance: str, confidence: float,
    ) -> None:
        symbol = self._connection.execute(
            "SELECT 1 FROM code_symbols WHERE kind = 'api_route' "
            "AND qualified_name = ? AND file_path = ? AND start_line = ?",
            (route, declaration["file_path"], declaration["line"]),
        ).fetchone()
        if not symbol:
            self._connection.execute(
                "INSERT INTO code_symbols(name, qualified_name, kind, file_path, "
                "start_line, end_line, file_hash, confidence, provenance) "
                "VALUES (?, ?, 'api_route', ?, ?, ?, ?, ?, ?)",
                (
                    route, route, str(declaration["file_path"]),
                    int(declaration["line"]), int(declaration["line"]),
                    str(declaration["file_hash"]), confidence, provenance,
                ),
            )
        self._connection.execute(
            "INSERT INTO code_edges(src_symbol, dst_symbol, edge_type, file_path, "
            "line, file_hash, confidence, provenance) "
            "VALUES (?, ?, 'ROUTES_TO', ?, ?, ?, ?, ?)",
            (
                route, str(declaration["handler"]), evidence_path,
                evidence_line, evidence_hash, confidence, provenance,
            ),
        )

    @contextmanager
    def _symbol_leaf_lookup(self, *, deadline: float | None = None):
        """Narrow suffix scans while preserving the original SQL predicates.

        A savepoint confines preparation only: graph reads must not leave a
        transaction open, and a rebuild must retain its caller-owned writes.
        Nested users share the table.
        """
        if getattr(self, "_derived_symbol_leaves_ready", False):
            yield
            return
        if deadline is not None and time.monotonic() >= deadline:
            yield
            return
        self._connection.execute("SAVEPOINT symbol_leaf_lookup")
        try:
            # Rolling back caller writes can resurrect a DROP from the prior
            # rebuild. Never reuse that table against a new symbol snapshot.
            self._connection.execute("DROP TABLE IF EXISTS temp.derived_symbol_leaves")
            self._connection.execute(
                "CREATE TEMP TABLE derived_symbol_leaves "
                "(symbol_id INTEGER PRIMARY KEY, leaf TEXT COLLATE NOCASE)"
            )

            def entries():
                for number, row in enumerate(self._connection.execute(
                    "SELECT id, qualified_name FROM code_symbols"
                )):
                    if number % 128 == 0 and deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError("Symbol lookup preparation deadline exceeded")
                    yield row["id"], str(row["qualified_name"]).rsplit('.', 1)[-1]

            self._connection.executemany(
                "INSERT INTO temp.derived_symbol_leaves VALUES (?, ?)", entries(),
            )
            self._connection.execute(
                "CREATE INDEX temp.derived_symbol_leaf ON derived_symbol_leaves(leaf)"
            )
            self._derived_symbol_leaves_ready = True
        except TimeoutError:
            # The traversal's own deadline checks publish a bounded result.
            # Do not turn expired preparation into a successful empty graph.
            self._connection.execute("ROLLBACK TO symbol_leaf_lookup")
        except BaseException:
            self._connection.execute("ROLLBACK TO symbol_leaf_lookup")
            raise
        finally:
            self._connection.execute("RELEASE symbol_leaf_lookup")
        try:
            yield
        finally:
            self._derived_symbol_leaves_ready = False
            self._connection.execute("DROP TABLE IF EXISTS temp.derived_symbol_leaves")

    def _rebuild_derived_edges(self) -> None:
        # Derived-edge materialization reads a fixed symbol table and writes
        # only edges. Import/base resolution often repeats the same suffix
        # scan thousands of times. Share those reads only within this rebuild,
        # with bounds on both query keys and retained candidate rows.
        previous_cache = self._qualified_symbol_cache
        previous_rows = self._qualified_symbol_cache_rows
        previous_python_cache = getattr(self, "_derived_python_cache", None)
        previous_python_nodes = getattr(self, "_derived_python_nodes", 0)
        previous_python_chars = getattr(self, "_derived_python_chars", 0)
        previous_imports = self._query_python_imports
        self._derived_python_cache = OrderedDict()
        self._derived_python_nodes = 0
        self._derived_python_chars = 0
        self._qualified_symbol_cache = {}
        self._qualified_symbol_cache_rows = 0
        self._query_python_imports = {}
        try:
            with self._symbol_leaf_lookup():
                self._rebuild_derived_edges_from_symbols()
        finally:
            self._qualified_symbol_cache = previous_cache
            self._qualified_symbol_cache_rows = previous_rows
            self._derived_python_cache = previous_python_cache
            self._derived_python_nodes = previous_python_nodes
            self._derived_python_chars = previous_python_chars
            self._query_python_imports = previous_imports

    def _derived_python_tree(self, path: str, file_hash: str):
        """Reuse hash-bound Python trees within a bounded rebuild-local LRU."""
        cache = getattr(self, "_derived_python_cache", None)
        key = (str(path), str(file_hash))
        if cache is not None and key in cache:
            cache.move_to_end(key)
            return cache[key][0]
        try:
            snapshot = self.workspace.snapshot(path)
            if snapshot.sha256 != str(file_hash) or snapshot.content is None:
                value = None
            else:
                source = decode_text(snapshot.content)
                value = (source, ast.parse(source, filename=path))
        except (OSError, PolicyError, SyntaxError, ValueError, UnicodeError):
            value = None
        if cache is not None:
            # Count AST nodes as well as source characters: short expressions
            # can expand into many Python objects. Oversized trees still get
            # analyzed, but are not retained between stages.
            nodes = sum(1 for _ in ast.walk(value[1])) if value else 0
            chars = len(value[0]) if value else 0
            if nodes <= _DERIVED_PYTHON_CACHE_MAX_NODES and chars <= _DERIVED_PYTHON_CACHE_MAX_CHARS:
                while cache and (len(cache) >= _DERIVED_PYTHON_CACHE_MAX_ENTRIES
                                 or self._derived_python_nodes + nodes > _DERIVED_PYTHON_CACHE_MAX_NODES
                                 or self._derived_python_chars + chars > _DERIVED_PYTHON_CACHE_MAX_CHARS):
                    _, (_, old_nodes, old_chars) = cache.popitem(last=False)
                    self._derived_python_nodes -= old_nodes
                    self._derived_python_chars -= old_chars
                cache[key] = (value, nodes, chars)
                self._derived_python_nodes += nodes
                self._derived_python_chars += chars
        return value

    def _rebuild_derived_edges_from_symbols(self) -> None:
        provenance = "index-derived"
        self._connection.execute(
            "DELETE FROM code_edges WHERE provenance = ? "
            "OR provenance LIKE 'index-derived:%'", (provenance,)
        )
        inheritance = self._connection.execute(
            "SELECT * FROM code_edges WHERE edge_type IN ('INHERITS', 'IMPLEMENTS') "
            "AND provenance != ?",
            (provenance,),
        ).fetchall()
        rust_trait_overrides = self._connection.execute(
            "SELECT * FROM code_edges WHERE edge_type = 'OVERRIDES' "
            "AND provenance LIKE 'rust-regex:trait-impl%'"
        ).fetchall()
        # Override discovery is performed for every inheritance edge.  Querying
        # all method rows again for each edge becomes quadratic in large
        # repositories (notably type-checker/compiler codebases).  Build the
        # direct-method lookup once and keep the exact qualified-name filter in
        # memory.
        direct_methods: dict[str, list[sqlite3.Row]] = {}
        for method in self._connection.execute(
            "SELECT * FROM code_symbols WHERE kind = 'method'"
        ):
            qualified = str(method["qualified_name"])
            owner = qualified.rsplit(".", 1)[0] if "." in qualified else ""
            if owner:
                direct_methods.setdefault(owner, []).append(method)
        # Large repositories can contain millions of symbols. Keep derived
        # edge materialization bounded by inserting definition edges in
        # chunks instead of retaining the complete graph in Python memory.
        seen_edges: set[tuple[object, ...]] = set()
        pending: list[EdgeRecord] = []

        def emit(edge: EdgeRecord) -> None:
            key = (
                edge.src_symbol,
                edge.dst_symbol,
                edge.edge_type,
                edge.file_path,
                edge.line,
                edge.file_hash,
                edge.provenance,
            )
            if key in seen_edges:
                return
            seen_edges.add(key)
            pending.append(edge)
            if len(pending) >= 2000:
                self._insert_derived_edges(pending)
                pending.clear()

        for edge in self._definition_edges_stream(provenance):
            emit(edge)
        for edge in self._rust_module_edges(provenance):
            emit(edge)
        for edge in self._package_ownership_edges(provenance):
            emit(edge)
        for edge in self._typed_contextvar_call_edges(provenance):
            emit(edge)
        for edge in self._typed_python_parameter_call_edges(provenance):
            emit(edge)
        for edge in self._factory_receiver_call_edges(provenance, inheritance):
            emit(edge)
        for edge in self._vue_component_event_edges():
            emit(edge)
        for edge in self._constructor_receiver_call_edges(provenance, inheritance):
            emit(edge)
        for edge in inheritance:
            destination = str(edge["dst_symbol"])
            rust_implementation = (
                str(edge["edge_type"]) == "IMPLEMENTS"
                and str(edge["provenance"]).startswith("rust-regex")
            )
            normalized_destination = (
                _rust_type_identity(destination) if rust_implementation else destination
            )
            short_name = normalized_destination.rsplit(".", 1)[-1]
            base_candidates = self._connection.execute(
                "SELECT * FROM code_symbols WHERE kind IN ('class', 'interface') "
                "AND (qualified_name = ? OR name = ?) "
                "ORDER BY CASE WHEN qualified_name = ? THEN 0 ELSE 1 END, confidence DESC",
                (normalized_destination, short_name, normalized_destination),
            ).fetchall()
            exact_bases = [
                base
                for base in base_candidates
                if str(base["qualified_name"]) == normalized_destination
            ]
            suffix_bases = [
                base
                for base in base_candidates
                if str(base["qualified_name"]).endswith(
                    "." + normalized_destination
                )
            ]
            if exact_bases:
                bases = exact_bases
            elif suffix_bases:
                qualified_suffixes = {
                    str(base["qualified_name"]) for base in suffix_bases
                }
                bases = suffix_bases if len(qualified_suffixes) == 1 else []
            elif rust_implementation and "." in normalized_destination:
                # An explicit Rust path is authoritative. If its complete
                # module suffix is absent, a leaf-name fallback could attach
                # the implementation to a different same-named trait.
                bases = []
            else:
                qualified_bases = {
                    str(base["qualified_name"]) for base in base_candidates
                }
                # A short base name that resolves to multiple repository
                # definitions is an investigation boundary, not permission to
                # connect the implementation to every candidate.
                bases = base_candidates if len(qualified_bases) == 1 else []
            for base in bases:
                source_class = str(edge["src_symbol"])
                base_class = str(base["qualified_name"])
                if source_class == base_class:
                    continue
                relation = (
                    "IMPLEMENTS"
                    if edge["edge_type"] == "IMPLEMENTS" or base["kind"] == "interface"
                    else "INHERITS"
                )
                confidence = (
                    0.95
                    if base["qualified_name"] == normalized_destination
                    else 0.88
                    if str(base["qualified_name"]).endswith(
                        "." + normalized_destination
                    )
                    else 0.75
                )
                emit(
                    EdgeRecord(
                        source_class,
                        base_class,
                        relation,
                        str(edge["file_path"]),
                        int(edge["line"]),
                        str(edge["file_hash"]),
                        confidence,
                        provenance,
                    )
                )
                if rust_implementation:
                    base_methods = {
                        str(method["name"]): method
                        for method in direct_methods.get(base_class, ())
                    }
                    for raw_override in rust_trait_overrides:
                        raw_source = str(raw_override["src_symbol"])
                        raw_trait, separator, method_name = str(
                            raw_override["dst_symbol"]
                        ).rpartition(".")
                        if (
                            not separator
                            or not raw_source.startswith(source_class + ".")
                            or _rust_type_identity(raw_trait)
                            != _rust_type_identity(destination)
                            or method_name not in base_methods
                        ):
                            continue
                        emit(
                            EdgeRecord(
                                raw_source,
                                str(base_methods[method_name]["qualified_name"]),
                                "OVERRIDES",
                                str(raw_override["file_path"]),
                                int(raw_override["line"]),
                                str(raw_override["file_hash"]),
                                0.86,
                                provenance + ":rust-trait-impl",
                            )
                        )
                    continue
                for override in self._override_edges(
                    source_class,
                    base_class,
                    str(edge["file_path"]),
                    str(edge["file_hash"]),
                    provenance,
                    direct_methods=direct_methods,
                ):
                    emit(override)

        # Go uses structural interfaces: implementations do not declare an
        # ``implements`` clause.  Resolve only same-package interfaces with a
        # non-empty, fully indexed method set and concrete types that provide
        # every method. This is intentionally conservative static navigation
        # evidence, not proof of runtime assignment compatibility.
        go_files = {
            str(row["path"])
            for row in self._connection.execute(
                "SELECT path FROM code_files WHERE language = 'go'"
            ).fetchall()
        }
        if go_files:
            # Interface satisfaction is structural in Go, but method names are
            # insufficient evidence. Re-read only current, hash-matching Go
            # sources and keep signature parsing conservative; an unknown or
            # unsupported signature must remain unresolved.
            go_interface_contracts: dict[str, tuple[dict[str, str], bool]] = {}
            go_method_contracts: dict[str, dict[str, tuple[str, bool]]] = {}
            for go_path in sorted(go_files):
                try:
                    snapshot = self.workspace.snapshot(go_path)
                    source = decode_text(snapshot.content or b"")
                    file_row = self._connection.execute(
                        "SELECT file_hash FROM code_files WHERE path = ?", (go_path,)
                    ).fetchone()
                except (OSError, UnicodeError, ValueError):
                    continue
                if file_row is None or str(file_row["file_hash"]) != snapshot.sha256:
                    continue
                module = SystemsAnalyzer(go_path, source, snapshot.sha256, "go").module
                for interface_name, methods, _line, complete in _go_interface_contracts(source):
                    qualified = f"{module}.{interface_name}"
                    go_interface_contracts[qualified] = (
                        {
                            method_name: signature
                            for method_name, _method_line, signature in methods
                            if signature
                        },
                        complete and all(signature for _name, _line, signature in methods),
                    )
                for owner, method_name, signature, pointer_receiver in _go_method_contracts(
                    source, module
                ):
                    go_method_contracts.setdefault(owner, {})[method_name] = (
                        signature,
                        pointer_receiver,
                    )
            interface_rows = [
                row
                for row in self._connection.execute(
                    "SELECT * FROM code_symbols WHERE kind = 'interface' ORDER BY qualified_name"
                ).fetchall()
                if str(row["file_path"]) in go_files
            ]
            class_rows = [
                row
                for row in self._connection.execute(
                    "SELECT * FROM code_symbols WHERE kind = 'class' ORDER BY qualified_name"
                ).fetchall()
                if str(row["file_path"]) in go_files
            ]
            method_rows = [
                row
                for row in self._connection.execute(
                    "SELECT * FROM code_symbols WHERE kind = 'method' ORDER BY qualified_name"
                ).fetchall()
                if str(row["file_path"]) in go_files
            ]
            methods_by_owner: dict[str, dict[str, sqlite3.Row]] = {}
            for method in method_rows:
                qualified = str(method["qualified_name"])
                if "." not in qualified:
                    continue
                owner, method_name = qualified.rsplit(".", 1)
                methods_by_owner.setdefault(owner, {})[method_name] = method
            classes_by_package: dict[str, list[sqlite3.Row]] = {}
            for class_row in class_rows:
                qualified = str(class_row["qualified_name"])
                if "." not in qualified:
                    continue
                package = qualified.rsplit(".", 1)[0]
                classes_by_package.setdefault(package, []).append(class_row)
            for interface in interface_rows:
                interface_name = str(interface["qualified_name"])
                interface_methods = methods_by_owner.get(interface_name, {})
                interface_contract, contract_complete = go_interface_contracts.get(
                    interface_name, ({}, False)
                )
                if (
                    not interface_methods
                    or not contract_complete
                    or set(interface_methods) != set(interface_contract)
                    or "." not in interface_name
                ):
                    continue
                package = interface_name.rsplit(".", 1)[0]
                for class_row in classes_by_package.get(package, ()):
                    class_name = str(class_row["qualified_name"])
                    if class_name == interface_name:
                        continue
                    concrete_methods = methods_by_owner.get(class_name, {})
                    concrete_contract = go_method_contracts.get(class_name, {})
                    if not set(interface_methods).issubset(concrete_methods):
                        continue
                    if any(
                        method_name not in concrete_contract
                        or concrete_contract[method_name][0]
                        != interface_contract[method_name]
                        for method_name in interface_methods
                    ):
                        continue
                    pointer_receiver = any(
                        concrete_contract[method_name][1]
                        for method_name in interface_methods
                    )
                    receiver_form = "pointer" if pointer_receiver else "value"
                    emit(
                        EdgeRecord(
                            class_name,
                            interface_name,
                            "IMPLEMENTS",
                            str(interface["file_path"]),
                            int(interface["start_line"]),
                            str(interface["file_hash"]),
                            0.62 if pointer_receiver else 0.68,
                            provenance + ":go-implicit-interface:" + receiver_form,
                        )
                    )
                    for method_name, interface_method in interface_methods.items():
                        concrete_method = concrete_methods[method_name]
                        emit(
                            EdgeRecord(
                                str(concrete_method["qualified_name"]),
                                str(interface_method["qualified_name"]),
                                "OVERRIDES",
                                str(concrete_method["file_path"]),
                                int(concrete_method["start_line"]),
                                str(concrete_method["file_hash"]),
                                0.60 if pointer_receiver else 0.66,
                                provenance + ":go-implicit-interface:" + receiver_form,
                            )
                        )
            # Resolve local interface dispatch only when the call site's
            # receiver can be traced through a same-package factory and a
            # concrete Resolve method.  A repository-wide method-name match
            # would be unsound because Go interfaces are implemented
            # structurally and many packages can expose Snapshot/Close/etc.
            for edge in self._go_interface_dispatch_edges(go_files):
                emit(edge)
        if pending:
            self._insert_derived_edges(pending)

    def _go_interface_dispatch_edges(self, go_files: set[str]) -> Iterable[EdgeRecord]:
        """Trace hash-matching local factories to concrete receiver calls."""
        from myagent.go_receivers import concrete_receiver_edges

        sources: dict[str, tuple[str, str, str]] = {}
        for row in self._connection.execute(
            "SELECT path,file_hash FROM code_files WHERE language='go'"
        ):
            path = str(row["path"])
            if path not in go_files:
                continue
            try:
                snapshot = self.workspace.snapshot(path)
            except (OSError, UnicodeError, ValueError, PolicyError):
                continue
            if snapshot.sha256 != str(row["file_hash"]):
                continue
            source = decode_text(snapshot.content or b"")
            sources[path] = (
                source, snapshot.sha256,
                SystemsAnalyzer(path, source, snapshot.sha256, "go").module,
            )
        if not sources:
            return
        # Join code_files instead of generating one SQL parameter per file;
        # large Go repositories must not hit SQLite's variable limit.
        symbols = [
            dict(row) for row in self._connection.execute(
                "SELECT s.* FROM code_symbols s JOIN code_files f ON f.path=s.file_path "
                "WHERE f.language='go' AND s.kind IN ('class','function','method','test')"
            ) if str(row["file_path"]) in sources
        ]
        calls = (
            dict(row) for row in self._connection.execute(
                "SELECT e.* FROM code_edges e JOIN code_files f ON f.path=e.file_path "
                "WHERE f.language='go' AND e.edge_type IN ('CALLS','TESTS') "
                "AND e.provenance NOT LIKE 'index-derived%'"
            ) if str(row["file_path"]) in sources
        )

        def mask_source(source: str) -> str:
            masked: list[str] = []
            block = False
            raw_end: str | None = None
            quote: str | None = None
            for line in source.splitlines():
                code, block, raw_end, quote = _mask_system_non_code(
                    line, block, "go", raw_end=raw_end, quote_state=quote,
                )
                masked.append(code)
            return "\n".join(masked)

        yield from concrete_receiver_edges(
            sources, symbols, calls, mask=mask_source, split=_go_split_top_level,
        )

    def _insert_derived_edges(self, edges: Sequence[EdgeRecord]) -> None:
        if edges:
            self._connection.executemany(
                "INSERT INTO code_edges(src_symbol, dst_symbol, edge_type, file_path, line, "
                "file_hash, confidence, provenance) VALUES (:src_symbol, :dst_symbol, "
                ":edge_type, :file_path, :line, :file_hash, :confidence, :provenance)",
                [asdict(item) for item in edges],
            )

    def _vue_component_event_edges(self) -> Iterable[EdgeRecord]:
        from myagent.vue_component_events import (
            component_event_listeners,
            explicit_global_component_registrations,
            static_vue_component_scope,
        )

        indexed_sources: dict[str, tuple[str, str]] = {}
        languages: dict[str, str] = {}
        for row in self._connection.execute(
            "SELECT path, file_hash, language FROM code_files "
            "WHERE language IN ('vue', 'javascript', 'typescript')"
        ).fetchall():
            path = str(row["path"])
            try:
                snapshot = self.workspace.snapshot(path)
            except (OSError, ValueError, PolicyError):
                continue
            if snapshot.sha256 != row["file_hash"]:
                continue
            indexed_sources[path] = (
                decode_text(snapshot.content or b""), snapshot.sha256,
            )
            languages[path] = str(row["language"])

        current_sources: dict[str, tuple[str, str]] = {}
        for path, source in indexed_sources.items():
            if languages.get(path) == "vue":
                current_sources[path] = source
        available_paths = set(current_sources)
        available_module_paths = set(indexed_sources)
        global_component_candidates: dict[str, dict[str, set[str]]] = {}
        global_app_roots: dict[str, str] = {}
        global_registration_edges: list[EdgeRecord] = []
        invalid_global_apps: set[str] = set()
        for path, (source, source_hash) in indexed_sources.items():
            if languages.get(path) not in {"javascript", "typescript"}:
                continue
            for registration in explicit_global_component_registrations(
                path, source, available_paths,
                available_module_paths=available_module_paths,
                load_module=indexed_sources.get,
            ):
                app_id = registration.app
                if app_id in invalid_global_apps:
                    continue
                previous_root = global_app_roots.get(app_id)
                if previous_root and previous_root != registration.root:
                    global_app_roots.pop(app_id, None)
                    global_component_candidates.pop(app_id, None)
                    invalid_global_apps.add(app_id)
                    continue
                global_app_roots[app_id] = registration.root
                global_component_candidates.setdefault(app_id, {}).setdefault(
                    registration.tag, set(),
                ).add(registration.target)
                witness_path = registration.file_path or path
                witness_hash = registration.file_hash or source_hash
                witness_source = registration.source_module or javascript_module_name(witness_path)
                global_registration_edges.append(EdgeRecord(
                    witness_source,
                    javascript_module_name(registration.target),
                    "REFERENCES", witness_path, registration.line, witness_hash, 0.9,
                    "index-derived:vue-global-component-registration",
                ))
        for edge in global_registration_edges:
            yield edge
        global_scopes = static_vue_component_scope(
            global_app_roots, current_sources, available_paths,
        )
        for path, (source, file_hash) in current_sources.items():
            vue = vue_source(source)
            options_handlers: dict[str, str] = {}
            if not vue.setup_code.strip():
                indexed_symbols = tuple(
                    SymbolRecord(
                        str(row["name"]), str(row["qualified_name"]), str(row["kind"]),
                        str(row["file_path"]), int(row["start_line"]), int(row["end_line"]),
                        str(row["file_hash"]), float(row["confidence"]), str(row["provenance"]),
                    )
                    for row in self._connection.execute(
                        "SELECT * FROM code_symbols WHERE file_path = ? AND kind IN ('function', 'method')",
                        (path,),
                    ).fetchall()
                )
                options_handlers = vue_options_api_method_bindings(
                    vue.script_code, indexed_symbols, javascript_module_name(path),
                    javascript_import_targets(path, vue.script_code),
                )
            bound_candidates: dict[tuple[int, str], set[str]] = {}
            inline_handlers: set[tuple[int, str]] = set()
            for row in self._connection.execute(
                "SELECT line, dst_symbol, provenance FROM code_edges "
                "WHERE file_path = ? AND edge_type = 'BINDS_EVENT'", (path,),
            ):
                _prefix, marker, reference = str(row["provenance"]).rpartition(":destructured-binding:")
                if marker:
                    bound_candidates.setdefault((int(row["line"]), reference), set()).add(str(row["dst_symbol"]))
                if str(row["provenance"]).endswith((":template-inline-event", ":vue-component-event")):
                    inline_handlers.add((int(row["line"]), str(row["dst_symbol"])))
            bindings = {key: next(iter(targets)) for key, targets in bound_candidates.items() if len(targets) == 1}
            scoped_candidates: dict[str, set[str]] = {}
            for app_id in global_scopes.get(path, ()):
                for tag, targets in global_component_candidates.get(app_id, {}).items():
                    scoped_candidates.setdefault(tag, set()).update(targets)
            global_components = {
                tag: next(iter(targets)) for tag, targets in scoped_candidates.items()
                if len(targets) == 1
            }
            for edge in component_event_listeners(
                path, source, file_hash, available_paths, bindings, inline_handlers,
                options_handlers, global_components,
            ):
                # An unsupported or failed analyzer cannot create a consumer
                # merely because its source resembles a function declaration.
                if len(self._connection.execute(
                    "SELECT DISTINCT file_path, qualified_name FROM code_symbols WHERE qualified_name = ? "
                    "AND kind IN ('function', 'method') LIMIT 2", (edge.src_symbol,),
                ).fetchall()) == 1:
                    yield edge

    def _definition_edges_stream(self, provenance: str) -> Iterable[EdgeRecord]:
        """Yield containment edges one file at a time for bounded memory."""

        paths = self._connection.execute(
            "SELECT DISTINCT file_path FROM code_symbols ORDER BY file_path"
        )
        for path_row in paths:
            file_path = str(path_row["file_path"])
            symbols = self._connection.execute(
                "SELECT * FROM code_symbols WHERE file_path = ? "
                "ORDER BY start_line, end_line",
                (file_path,),
            ).fetchall()
            modules = [row for row in symbols if row["kind"] == "module"]
            module = modules[0] if modules else None
            containers = [
                row for row in symbols
                if row["kind"] in {"class", "interface", "function", "method", "test"}
            ]
            containers.sort(
                key=lambda row: (
                    int(row["start_line"]),
                    -int(row["end_line"]),
                    str(row["qualified_name"]),
                )
            )
            ordered_symbols = sorted(
                symbols,
                key=lambda row: (
                    int(row["start_line"]),
                    -int(row["end_line"]),
                    str(row["qualified_name"]),
                ),
            )
            active: list[sqlite3.Row] = []
            container_offset = 0
            for symbol in ordered_symbols:
                start_line = int(symbol["start_line"])
                while container_offset < len(containers) and int(
                    containers[container_offset]["start_line"]
                ) <= start_line:
                    active.append(containers[container_offset])
                    container_offset += 1
                if symbol["kind"] in {"file", "module"}:
                    continue
                symbol_end = int(symbol["end_line"])
                active = [
                    candidate for candidate in active
                    if int(candidate["end_line"]) >= symbol_end
                ]
                enclosing = [
                    candidate for candidate in active
                    if candidate["id"] != symbol["id"]
                ]
                parent = min(
                    enclosing,
                    key=lambda item: (
                        int(item["end_line"]) - int(item["start_line"]),
                        -len(str(item["qualified_name"])),
                    ),
                    default=module,
                )
                source = (
                    str(parent["qualified_name"])
                    if parent is not None
                    else file_path
                )
                destination = str(symbol["qualified_name"])
                if source == destination:
                    continue
                yield EdgeRecord(
                    source,
                    destination,
                    "DEFINES",
                    file_path,
                    int(symbol["start_line"]),
                    str(symbol["file_hash"]),
                    float(symbol["confidence"]),
                    provenance,
                )

    def _package_ownership_edges(self, provenance: str) -> list[EdgeRecord]:
        """Connect package manifests to modules in their nearest package root."""
        packages = self._connection.execute(
            "SELECT qualified_name, file_path, file_hash FROM code_symbols "
            "WHERE kind = 'package' ORDER BY file_path, qualified_name"
        ).fetchall()
        if not packages:
            return []
        roots: list[tuple[str, str, str, str]] = []
        for row in packages:
            qualified = str(row["qualified_name"])
            manifest = str(row["file_path"]).replace("\\", "/").strip("/")
            root = str(Path(manifest).parent).replace("\\", "/")
            if root == ".":
                root = ""
            roots.append((root, qualified, str(row["file_path"]), str(row["file_hash"])))

        candidates = self._connection.execute(
            "SELECT qualified_name, kind, file_path FROM code_symbols "
            "WHERE kind IN ('module', 'file') "
            "ORDER BY file_path, CASE WHEN kind = 'module' THEN 0 ELSE 1 END, "
            "start_line, qualified_name"
        ).fetchall()
        preferred_candidates: dict[str, sqlite3.Row] = {}
        for row in candidates:
            path = str(row["file_path"])
            current = preferred_candidates.get(path)
            if current is None or (
                str(current["kind"]) == "file"
                and str(row["kind"]) == "module"
            ):
                preferred_candidates[path] = row
        result: list[EdgeRecord] = []
        for row in preferred_candidates.values():
            path = str(row["file_path"]).replace("\\", "/").strip("/")
            if path.casefold().endswith("/package.json") or path.casefold() == "package.json":
                continue
            matching = [
                item for item in roots
                if not item[0] or path == item[0] or path.startswith(item[0] + "/")
            ]
            if not matching:
                continue
            root, package_symbol, manifest_path, package_hash = max(
                matching, key=lambda item: len(item[0])
            )
            result.append(
                EdgeRecord(
                    package_symbol,
                    str(row["qualified_name"]),
                    "PACKAGE_CONTAINS",
                    manifest_path,
                    1,
                    package_hash,
                    0.96,
                    provenance + ":package-ownership",
                )
            )
        return result

    def _rust_module_edges(self, provenance: str) -> list[EdgeRecord]:
        """Resolve out-of-line Rust ``mod name;`` declarations conservatively.

        The file-local analyzer retains the raw import spelling for
        diagnostics. This pass can additionally connect it to an indexed
        module only when the source path's Cargo module context identifies one
        exact module identity. A same-named module in another tree therefore
        remains an unresolved boundary instead of becoming a fan-out edge.
        """

        rows = self._connection.execute(
            "SELECT src_symbol, dst_symbol, file_path, line, file_hash, confidence "
            "FROM code_edges WHERE edge_type = 'IMPORTS' "
            "AND provenance LIKE '%:mod' AND file_path LIKE '%.rs'"
        ).fetchall()
        result: list[EdgeRecord] = []
        for row in rows:
            raw_target = str(row["dst_symbol"]).strip()
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", raw_target):
                continue
            source_path = str(row["file_path"])
            context = _rust_module_context(source_path)
            if not context:
                continue
            target = f"{context}.{raw_target}"
            candidates = self._connection.execute(
                "SELECT DISTINCT qualified_name FROM code_symbols "
                "WHERE kind = 'module' AND qualified_name = ?",
                (target,),
            ).fetchall()
            if len(candidates) != 1:
                continue
            result.append(
                EdgeRecord(
                    str(row["src_symbol"]),
                    target,
                    "IMPORTS",
                    source_path,
                    int(row["line"]),
                    str(row["file_hash"]),
                    min(0.96, max(0.0, float(row["confidence"]))),
                    provenance + ":rust-module",
                )
            )
        return result

    def _definition_edges(self, provenance: str) -> list[EdgeRecord]:
        """Materialize containment without turning it into graph expansion noise."""
        rows = self._connection.execute(
            "SELECT * FROM code_symbols ORDER BY file_path, start_line, end_line"
        ).fetchall()
        by_file: dict[str, list[sqlite3.Row]] = {}
        for row in rows:
            by_file.setdefault(str(row["file_path"]), []).append(row)
        result: list[EdgeRecord] = []
        for file_path, symbols in by_file.items():
            modules = [row for row in symbols if row["kind"] == "module"]
            module = modules[0] if modules else None
            # Keep only callable-like containers in a start-line sweep.  The
            # previous implementation compared every symbol with every other
            # symbol in the file, which made a large unfamiliar repository
            # effectively quadratic before task slicing even began.  An
            # active interval can only contain symbols whose start line has
            # already been reached; filtering those intervals preserves the
            # same smallest-container selection while making normal nesting
            # close to linear in the number of definitions.
            containers = [
                row
                for row in symbols
                if row["kind"] in {"class", "interface", "function", "method", "test"}
            ]
            containers.sort(
                key=lambda row: (
                    int(row["start_line"]),
                    -int(row["end_line"]),
                    str(row["qualified_name"]),
                )
            )
            ordered_symbols = sorted(
                symbols,
                key=lambda row: (
                    int(row["start_line"]),
                    -int(row["end_line"]),
                    str(row["qualified_name"]),
                ),
            )
            active: list[sqlite3.Row] = []
            container_offset = 0
            for symbol in ordered_symbols:
                start_line = int(symbol["start_line"])
                while container_offset < len(containers) and int(
                    containers[container_offset]["start_line"]
                ) <= start_line:
                    active.append(containers[container_offset])
                    container_offset += 1
                # File/module navigation nodes are not semantic containers;
                # do not let their wider line span evict real containers from
                # the active interval set before the next definition.
                if symbol["kind"] in {"file", "module"}:
                    continue
                symbol_end = int(symbol["end_line"])
                active = [
                    candidate
                    for candidate in active
                    if int(candidate["end_line"]) >= symbol_end
                ]
                enclosing = [
                    candidate
                    for candidate in active
                    if candidate["id"] != symbol["id"]
                ]
                parent = min(
                    enclosing,
                    key=lambda item: (
                        int(item["end_line"]) - int(item["start_line"]),
                        -len(str(item["qualified_name"])),
                    ),
                    default=module,
                )
                source = (
                    str(parent["qualified_name"])
                    if parent is not None
                    else file_path
                )
                destination = str(symbol["qualified_name"])
                if source == destination:
                    continue
                result.append(
                    EdgeRecord(
                        source,
                        destination,
                        "DEFINES",
                        file_path,
                        int(symbol["start_line"]),
                        str(symbol["file_hash"]),
                        float(symbol["confidence"]),
                        provenance,
                    )
                )
        return result

    def _constructor_receiver_call_edges(
        self, provenance: str, inheritance: Sequence[sqlite3.Row] = (),
    ) -> Iterable[EdgeRecord]:
        descendants: dict[str, set[str]] = {}
        parents: dict[str, set[str]] = {}
        for edge in inheritance:
            if not str(edge["file_path"]).endswith(".py"):
                continue
            base = str(edge["dst_symbol"])
            contextual = self._contextual_python_endpoint_candidates(dict(edge), base)
            if contextual is None:
                module = Path(str(edge["file_path"])).with_suffix("").as_posix().replace("/", ".")
                contextual = self._qualified_symbol_candidates(base if "." in base else module + "." + base)
            for candidate in contextual:
                if candidate.get("kind") == "class":
                    descendants.setdefault(str(candidate["qualified_name"]), set()).add(str(edge["src_symbol"]))
                    parents.setdefault(str(edge["src_symbol"]), set()).add(str(candidate["qualified_name"]))
        mutation_cache: dict[str, dict[str, tuple[set[str], bool]]] = {}
        nominal_classes: dict[str, dict[str, bool]] = {}
        conflict_cache: dict[tuple[str, str], bool] = {}
        nominal_cache: dict[str, bool] = {}

        def nominal_constructor(owner: str) -> bool:
            pending, seen = [owner], set()
            while pending:
                candidate = pending.pop()
                if candidate in seen:
                    continue
                seen.add(candidate)
                if len(seen) > 256:
                    return False
                rows = self._connection.execute(
                    "SELECT file_path, file_hash FROM code_symbols WHERE qualified_name=? AND kind='class'", (candidate,),
                ).fetchall()
                if len(rows) != 1:
                    return False
                path, file_hash = str(rows[0]["file_path"]), str(rows[0]["file_hash"])
                if path not in nominal_classes:
                    parsed = self._derived_python_tree(path, file_hash)
                    if parsed is None:
                        return False
                    _source, tree = parsed
                    module = Path(path).with_suffix("").as_posix().replace("/", ".")
                    nominal_classes[path] = nominal_constructor_classes(tree, module)
                if not nominal_classes[path].get(candidate, False):
                    return False
                pending.extend(parents.get(candidate, ()))
            return True

        def subclass_conflict(owner: str, field: str) -> bool:
            pending = list(descendants.get(owner, ()))
            seen = set()
            while pending:
                child = pending.pop()
                if child in seen:
                    continue
                seen.add(child)
                if len(seen) > 256:
                    return True
                locations = self._connection.execute(
                    "SELECT file_path, file_hash FROM code_symbols WHERE qualified_name=? AND kind='class'", (child,),
                ).fetchall()
                if len(locations) != 1:
                    return True
                path, file_hash = str(locations[0]["file_path"]), str(locations[0]["file_hash"])
                if path not in mutation_cache:
                    parsed = self._derived_python_tree(path, file_hash)
                    if parsed is None:
                        return True
                    _source, tree = parsed
                    module = Path(path).with_suffix("").as_posix().replace("/", ".")
                    mutation_cache[path] = receiver_subclass_mutations(tree, module)
                mutations = mutation_cache[path].get(child)
                if mutations is None or mutations[1] or field in mutations[0]:
                    return True
                pending.extend(descendants.get(child, ()))
            return False

        for row in self._connection.execute("SELECT path, file_hash FROM code_files WHERE language='python'").fetchall():
            path, file_hash = str(row["path"]), str(row["file_hash"])
            parsed = self._derived_python_tree(path, file_hash)
            if parsed is None:
                continue
            _source, tree = parsed
            module = Path(path).with_suffix("").as_posix().replace("/", ".")
            for proof in constructor_receiver_calls(tree, module):
                field = proof.raw_endpoint.rsplit(".", 1)[0].rsplit(".", 1)[-1]
                key = (proof.owner, field)
                if key not in conflict_cache:
                    conflict_cache[key] = subclass_conflict(proof.owner, field)
                if conflict_cache[key]:
                    continue
                constructors, ambiguous = self._resolve_endpoint_candidates(proof.constructor, [
                    item for item in self._qualified_symbol_candidates(proof.constructor) if item.get("kind") == "class"
                ])
                if ambiguous or len(constructors) != 1:
                    continue
                owner = str(constructors[0]["qualified_name"])
                if owner not in nominal_cache:
                    nominal_cache[owner] = nominal_constructor(owner)
                if not nominal_cache[owner]:
                    continue
                methods = self._constructed_method_candidates(owner, proof.raw_endpoint.rsplit(".", 1)[-1])
                if len(methods) != 1:
                    continue
                target = str(methods[0]["qualified_name"])
                raw_call = self._connection.execute(
                    "SELECT 1 FROM code_edges WHERE src_symbol=? AND file_path=? AND line=? "
                    "AND edge_type='CALLS' AND dst_symbol=? AND file_hash=? LIMIT 1",
                    (proof.source, path, proof.call_line, proof.raw_endpoint, file_hash),
                ).fetchone()
                if raw_call is None:
                    continue
                binding = f"{provenance}:python-constructor:{proof.binding_line}:{file_hash}:receiver:{proof.raw_endpoint}"
                yield EdgeRecord(proof.source, target, "CALLS", path, proof.call_line, file_hash, 0.90, binding)
                if _is_test_path(path):
                    yield EdgeRecord(proof.source, target, "TESTS", path, proof.call_line, file_hash, 0.90, binding)

    def _factory_receiver_call_edges(
        self, provenance: str, inheritance: Sequence[sqlite3.Row] = (),
    ) -> Iterable[EdgeRecord]:
        """Resolve a direct-return factory only when its nominal proof is complete.

        ``factory().method()`` has no receiver name for the ordinary AST call
        visitor.  This pass joins the source witness to indexed classes and
        follows only explicit inheritance/implementation edges.  Unknown
        return paths, duplicate implementations, and dynamic factories stay
        unresolved rather than becoming guessed dispatch edges.
        """
        inheritance_rows = [dict(row) for row in inheritance if str(row["file_path"]).endswith(".py")]
        python_files = self._connection.execute(
            "SELECT path, file_hash FROM code_files WHERE language='python' ORDER BY path"
        ).fetchall()
        factory_proofs = []
        for row in python_files:
            path, file_hash = str(row["path"]), str(row["file_hash"])
            parsed = self._derived_python_tree(path, file_hash)
            if parsed is None:
                continue
            _source, tree = parsed
            module = Path(path).with_suffix("").as_posix().replace("/", ".")
            factory_proofs.extend(
                factory_return_proofs(tree, module, path, file_hash)
            )

        def subtype(concrete: str, annotation: str) -> bool:
            if concrete == annotation:
                return True
            pending = [concrete]
            seen: set[str] = set()
            while pending and len(seen) < 256:
                current = pending.pop()
                if current in seen:
                    continue
                seen.add(current)
                for raw in inheritance_rows:
                    if str(raw.get("src_symbol")) != current:
                        continue
                    base_spelling = str(raw.get("dst_symbol", ""))
                    contextual = self._contextual_python_endpoint_candidates(raw, base_spelling)
                    if contextual is None:
                        module = Path(str(raw.get("file_path", ""))).with_suffix("").as_posix().replace("/", ".")
                        contextual = self._qualified_symbol_candidates(
                            base_spelling if "." in base_spelling else module + "." + base_spelling
                        )
                    candidates = [item for item in contextual if item.get("kind") in {"class", "interface"}]
                    resolved, ambiguous = self._resolve_endpoint_candidates(base_spelling, candidates)
                    if ambiguous:
                        continue
                    for candidate in resolved:
                        target = str(candidate.get("qualified_name", ""))
                        if target == annotation:
                            return True
                        if target and target not in seen:
                            pending.append(target)
            return False

        for row in python_files:
            path, file_hash = str(row["path"]), str(row["file_hash"])
            parsed = self._derived_python_tree(path, file_hash)
            if parsed is None:
                continue
            _source, tree = parsed
            module = Path(path).with_suffix("").as_posix().replace("/", ".")
            for proof in factory_receiver_calls(tree, module, factory_proofs):
                raw_call = self._connection.execute(
                    "SELECT 1 FROM code_edges WHERE src_symbol=? AND file_path=? "
                    "AND line=? AND file_hash=? AND edge_type='CALLS' "
                    "AND dst_symbol IN (?, ?) LIMIT 1",
                    (
                        proof.source, path, proof.call_line, file_hash,
                        proof.factory, proof.factory_symbol,
                    ),
                ).fetchone()
                if raw_call is None:
                    continue
                constructors = [
                    item for item in self._qualified_symbol_candidates(proof.constructor)
                    if item.get("kind") == "class"
                ]
                constructor_names = {str(item.get("qualified_name", "")) for item in constructors}
                if len(constructors) != 1 or len(constructor_names) != 1:
                    continue
                constructor = next(iter(constructor_names))
                annotations = [
                    item for item in self._qualified_symbol_candidates(proof.return_annotation)
                    if item.get("kind") in {"class", "interface"}
                ]
                annotation_names = {str(item.get("qualified_name", "")) for item in annotations}
                if len(annotations) != 1 or len(annotation_names) != 1:
                    continue
                annotation = next(iter(annotation_names))
                constructor_path = str(constructors[0]["file_path"])
                constructor_hash = str(constructors[0]["file_hash"])
                parsed_constructor = self._derived_python_tree(
                    constructor_path, constructor_hash
                )
                if parsed_constructor is None:
                    continue
                _constructor_source, constructor_tree = parsed_constructor
                constructor_module = Path(constructor_path).with_suffix("").as_posix().replace("/", ".")
                if not nominal_constructor_classes(constructor_tree, constructor_module).get(constructor, False):
                    continue
                if not subtype(constructor, annotation):
                    continue
                methods = self._constructed_method_candidates(constructor, proof.method)
                if len(methods) != 1:
                    continue
                target = str(methods[0]["qualified_name"])
                binding = (
                    f"{provenance}:python-factory:{proof.factory_file_path}:"
                    f"{proof.factory_line}:{proof.annotation_line}:"
                    f"{proof.factory_file_hash}:consumer:{file_hash}:"
                    f"factory:{proof.factory_symbol}:return:{annotation}:"
                    f"constructor:{constructor}:"
                    f"receiver:{proof.factory}.{proof.method}"
                )
                yield EdgeRecord(proof.source, target, "CALLS", path, proof.call_line, file_hash, 0.90, binding)
                if _is_test_path(path):
                    yield EdgeRecord(proof.source, target, "TESTS", path, proof.call_line, file_hash, 0.90, binding)

    def _constructed_method_candidates(self, owner: str, method: str) -> list[dict[str, object]]:
        """Follow a unique inheritance chain; conflicting bases remain unknown."""
        seen = set()
        while owner not in seen and len(seen) < 16:
            seen.add(owner)
            methods = self._connection.execute(
                "SELECT * FROM code_symbols WHERE qualified_name=? AND kind='method'", (owner + "." + method,),
            ).fetchall()
            if methods:
                return [dict(row) for row in methods] if len(methods) == 1 else []
            bases = self._connection.execute(
                "SELECT * FROM code_edges WHERE src_symbol=? AND edge_type='INHERITS'", (owner,),
            ).fetchall()
            if len(bases) != 1:
                return []
            base_edge = dict(bases[0])
            base = str(base_edge["dst_symbol"])
            candidates = self._contextual_python_endpoint_candidates(base_edge, base)
            if candidates is None:
                module = Path(str(base_edge["file_path"])).with_suffix("").as_posix().replace("/", ".")
                candidates = self._qualified_symbol_candidates(base if "." in base else module + "." + base)
            resolved, ambiguous = self._resolve_endpoint_candidates(base, [
                item for item in candidates if item.get("kind") == "class"
            ])
            if ambiguous or len(resolved) != 1:
                return []
            owner = str(resolved[0]["qualified_name"])
        return []

    def _typed_contextvar_call_edges(self, provenance: str) -> list[EdgeRecord]:
        """Resolve calls through a typed ContextVar.get() captured by a closure."""
        python_files = self._connection.execute(
            "SELECT path, file_hash FROM code_files WHERE language = 'python'"
        ).fetchall()
        contextvars: dict[str, tuple[str, int, str]] = {}
        typed_vars: dict[str, tuple[str, str, int, str]] = {}
        imports_by_path: dict[str, dict[str, str]] = {}
        for row in python_files:
            path = str(row["path"])
            annotation_hash = str(row["file_hash"])
            parsed_tree = self._derived_python_tree(path, annotation_hash)
            if parsed_tree is None:
                continue
            _source, tree = parsed_tree
            module = Path(path).with_suffix("").as_posix().replace("/", ".")
            imports = _python_module_imports(tree, module)
            imports_by_path[path] = imports
            for item, binding, target in _python_typed_contextvar_declarations(
                tree, module, imports
            ):
                contextvars[binding] = (path, item.lineno, annotation_hash)
                found = self._connection.execute(
                    "SELECT 1 FROM code_symbols WHERE qualified_name = ? "
                    "AND kind IN ('class', 'interface') LIMIT 1",
                    (target,),
                ).fetchone()
                if found:
                    typed_vars[binding] = (
                        target, path, item.lineno, annotation_hash,
                    )

        if not contextvars:
            return []

        result: list[EdgeRecord] = []
        aliases_by_callable: dict[str, dict[str, tuple[str, int]]] = {}
        for row in python_files:
            path, file_hash = str(row["path"]), str(row["file_hash"])
            if path not in imports_by_path:
                continue
            parsed_tree = self._derived_python_tree(path, file_hash)
            if parsed_tree is None:
                continue
            _source, tree = parsed_tree
            module = Path(path).with_suffix("").as_posix().replace("/", ".")
            imports = imports_by_path[path]
            for function, function_qualified in _python_callable_nodes(tree, module):
                parent_qualified = function_qualified.rsplit(".", 1)[0]
                inherited_aliases = aliases_by_callable.get(parent_qualified, {})
                local_aliases = _python_direct_contextvar_aliases(
                    function,
                    module,
                    imports,
                    set(contextvars),
                    inherited_aliases=inherited_aliases,
                )
                aliases_by_callable[function_qualified] = local_aliases
                for call in _python_direct_calls(function):
                    if (
                        not isinstance(call.func, ast.Attribute)
                        or call.func.attr not in {"get", "set", "reset"}
                    ):
                        continue
                    contextvar = _python_name(call.func.value) or ""
                    contextvar_root = contextvar.partition(".")[0]
                    local_alias = local_aliases.get(contextvar)
                    if contextvar_root in _python_function_parameters(function):
                        continue
                    if local_alias and local_alias[1] < call.lineno:
                        contextvar_binding = local_alias[0]
                    elif _python_scope_store_count(function, contextvar_root) > 0:
                        continue
                    else:
                        contextvar_binding = _python_resolve_imported_name(
                            contextvar, module, imports
                        )
                    declaration = contextvars.get(contextvar_binding)
                    if not declaration:
                        continue
                    annotation_path, annotation_line, annotation_hash = declaration
                    raw_call = self._connection.execute(
                        "SELECT 1 FROM code_edges WHERE file_path = ? "
                        "AND src_symbol = ? AND edge_type = 'CALLS' AND line = ? "
                        "AND dst_symbol IN (?, ?) LIMIT 1",
                        (
                            path,
                            function_qualified,
                            call.lineno,
                            f"{contextvar}.{call.func.attr}",
                            f"{contextvar_binding}.{call.func.attr}",
                        ),
                    ).fetchone()
                    if not raw_call:
                        continue
                    receiver = contextvar.rsplit(".", 1)[-1]
                    derived_provenance = (
                        f"{provenance}:contextvar-type:"
                        f"{annotation_path}:{annotation_line}:"
                        f"{annotation_hash}:{receiver}"
                    )
                    result.append(
                        EdgeRecord(
                            function_qualified,
                            contextvar_binding,
                            "READS_STATE" if call.func.attr == "get" else "WRITES_STATE",
                            path,
                            call.lineno,
                            file_hash,
                            0.92,
                            derived_provenance,
                        )
                    )
                    result.append(
                        EdgeRecord(
                            function_qualified,
                            f"contextvars.ContextVar.{call.func.attr}",
                            "CALLS",
                            path,
                            call.lineno,
                            file_hash,
                            0.88,
                            derived_provenance,
                        )
                    )
                for assignment in function.body:
                    if isinstance(assignment, ast.Assign):
                        targets = assignment.targets
                        value = assignment.value
                        local_annotation = None
                    elif isinstance(assignment, ast.AnnAssign):
                        targets = [assignment.target]
                        value = assignment.value
                        local_annotation = _python_name(assignment.annotation)
                    else:
                        continue
                    if (
                        len(targets) != 1
                        or not isinstance(targets[0], ast.Name)
                        or not isinstance(value, ast.Call)
                        or not isinstance(value.func, ast.Attribute)
                        or value.func.attr != "get"
                    ):
                        continue
                    receiver = targets[0].id
                    contextvar = _python_name(value.func.value) or ""
                    contextvar_root = contextvar.partition(".")[0]
                    local_alias = local_aliases.get(contextvar)
                    if contextvar_root in _python_function_parameters(function):
                        continue
                    if local_alias and local_alias[1] < value.lineno:
                        contextvar_binding = local_alias[0]
                    elif _python_scope_store_count(function, contextvar_root) > 0:
                        continue
                    else:
                        contextvar_binding = _python_resolve_imported_name(
                            contextvar, module, imports
                        )
                    typed_binding = typed_vars.get(contextvar_binding)
                    if not typed_binding:
                        continue
                    contextvar_type, annotation_path, annotation_line, annotation_hash = typed_binding
                    if local_annotation and imports.get(
                        local_annotation, f"{module}.{local_annotation}"
                    ) != contextvar_type:
                        continue
                    writes = _python_scope_store_count(function, receiver)
                    if writes != 1:
                        continue
                    for inner in function.body:
                        if not isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            continue
                        if receiver in _python_function_parameters(inner):
                            continue
                        source = f"{function_qualified}.{inner.name}"
                        for call in ast.walk(inner):
                            if (
                                not isinstance(call, ast.Call)
                                or not isinstance(call.func, ast.Attribute)
                                or not isinstance(call.func.value, ast.Name)
                                or call.func.value.id != receiver
                            ):
                                continue
                            destination = f"{contextvar_type}.{call.func.attr}"
                            method = self._connection.execute(
                                "SELECT 1 FROM code_symbols WHERE qualified_name = ? "
                                "AND kind = 'method' LIMIT 1",
                                (destination,),
                            ).fetchone()
                            raw_call = self._connection.execute(
                                "SELECT 1 FROM code_edges WHERE file_path = ? "
                                "AND src_symbol = ? AND dst_symbol = ? "
                                "AND edge_type = 'CALLS' AND line = ? LIMIT 1",
                                (path, source, f"{receiver}.{call.func.attr}", call.lineno),
                            ).fetchone()
                            if method and raw_call:
                                result.append(
                                    EdgeRecord(
                                        source, destination, "CALLS", path,
                                        call.lineno, file_hash, 0.88,
                                        f"{provenance}:contextvar-type:"
                                        f"{annotation_path}:{annotation_line}:"
                                        f"{annotation_hash}:{receiver}",
                                    )
                                )
        return result

    def _typed_python_parameter_call_edges(self, provenance: str) -> list[EdgeRecord]:
        """Bind ``parameter.method()`` calls to a uniquely annotated class method.

        A Python receiver's annotation is useful navigation evidence only when
        the annotation resolves to one indexed class and the call site has not
        reassigned the parameter.  This deliberately handles simple nominal
        annotations (including imported aliases) and leaves unions, dynamic
        assignments, and duplicate definitions unresolved.
        """
        result: list[EdgeRecord] = []
        for row in self._connection.execute(
            "SELECT path, file_hash FROM code_files WHERE language = 'python' ORDER BY path"
        ):
            path, file_hash = str(row["path"]), str(row["file_hash"])
            parsed_tree = self._derived_python_tree(path, file_hash)
            if parsed_tree is None:
                continue
            _source, tree = parsed_tree
            module = Path(path).with_suffix("").as_posix().replace("/", ".")
            for proof in parameter_receiver_calls(tree, module):
                raw_call = self._connection.execute(
                    "SELECT 1 FROM code_edges WHERE src_symbol=? AND file_path=? "
                    "AND line=? AND file_hash=? AND edge_type='CALLS' "
                    "AND dst_symbol=? LIMIT 1",
                    (proof.source, path, proof.call_line, file_hash, proof.raw_endpoint),
                ).fetchone()
                if raw_call is None:
                    continue
                candidates = [
                    item for item in self._qualified_symbol_candidates(proof.annotated_class)
                    if item.get("kind") == "class"
                ]
                qualified_classes = {
                    str(item.get("qualified_name", "")) for item in candidates
                }
                if len(qualified_classes) != 1:
                    continue
                owner = next(iter(qualified_classes))
                method_name = proof.raw_endpoint.rsplit(".", 1)[-1]
                methods = self._constructed_method_candidates(owner, method_name)
                if len(methods) != 1:
                    continue
                target = str(methods[0]["qualified_name"])
                binding = (
                    f"{provenance}:python-parameter:{proof.annotation_line}:"
                    f"{file_hash}:receiver:{proof.raw_endpoint}"
                )
                result.append(
                    EdgeRecord(
                        proof.source,
                        target,
                        "CALLS",
                        path,
                        proof.call_line,
                        file_hash,
                        0.90,
                        binding,
                    )
                )
                if _is_test_path(path):
                    result.append(
                        EdgeRecord(
                            proof.source,
                            target,
                            "TESTS",
                            path,
                            proof.call_line,
                            file_hash,
                            0.90,
                            binding,
                        )
                    )
        return result

    def _override_edges(
        self,
        source_class: str,
        base_class: str,
        file_path: str,
        file_hash: str,
        provenance: str,
        *,
        direct_methods: dict[str, list[sqlite3.Row]] | None = None,
    ) -> list[EdgeRecord]:
        source_methods = (
            direct_methods.get(source_class, [])
            if direct_methods is not None
            else self._direct_methods(source_class)
        )
        base_rows = (
            direct_methods.get(base_class, [])
            if direct_methods is not None
            else self._direct_methods(base_class)
        )
        base_methods = {row["name"]: row for row in base_rows}
        return [
            EdgeRecord(
                str(method["qualified_name"]),
                str(base_methods[method["name"]]["qualified_name"]),
                "OVERRIDES",
                file_path,
                int(method["start_line"]),
                file_hash,
                0.9,
                provenance,
            )
            for method in source_methods
            if method["name"] in base_methods
        ]

    def _direct_methods(self, class_name: str) -> list[sqlite3.Row]:
        rows = self._connection.execute(
            "SELECT * FROM code_symbols WHERE kind = 'method' AND qualified_name LIKE ?",
            (class_name + ".%",),
        ).fetchall()
        return [
            row
            for row in rows
            if str(row["qualified_name"]).rsplit(".", 1)[0] == class_name
        ]


def analyze_source(
    path: str,
    source: str,
    file_hash: str,
    language: str,
    *,
    tree_sitter: TreeSitterRuntime | None = None,
    external_http_client_prefixes: dict[str, str] | None = None,
    external_return_bindings: dict[str, dict[str, str]] | None = None,
    external_return_states: dict[str, dict[str, tuple[str, str]]] | None = None,
) -> tuple[tuple[SymbolRecord, ...], tuple[EdgeRecord, ...], str]:
    if language == "python":
        try:
            return PythonAnalyzer(path, source, file_hash).analyze()
        except SyntaxError:
            return (), (), "python-ast-error"
    if language == "package-json":
        return PackageJsonAnalyzer(path, source, file_hash).analyze()
    if language in {"assembly", "html", "css"}:
        module = javascript_module_name(path)
        symbol = SymbolRecord(
            Path(path).stem,
            module,
            "module",
            path,
            1,
            max(1, len(source.splitlines())),
            file_hash,
            0.45,
            f"{language}-resource-only",
        )
        return (symbol,), (), f"{language}-resource-only"
    if language in {"rust", "go", "c", "cpp"}:
        return SystemsAnalyzer(path, source, file_hash, language).analyze()
    if tree_sitter is not None:
        if external_http_client_prefixes or external_return_bindings:
            structured = tree_sitter.analyze(
                path,
                source,
                file_hash,
                language,
                external_http_client_prefixes=external_http_client_prefixes,
                external_return_bindings=external_return_bindings,
            )
        else:
            structured = tree_sitter.analyze(path, source, file_hash, language)
        if structured is not None:
            from myagent.vue_component_events import normalize_component_emitters
            from myagent.vue_composable_states import bind_composable_state_accesses
            return normalize_component_emitters(path, source, file_hash, bind_composable_state_accesses(
                path, source, file_hash, structured, external_return_states,
            ))
    result = HeuristicAnalyzer(
        path,
        source,
        file_hash,
        language,
        external_http_client_prefixes=external_http_client_prefixes,
        external_return_bindings=external_return_bindings,
    ).analyze()
    from myagent.vue_component_events import normalize_component_emitters
    from myagent.vue_composable_states import bind_composable_state_accesses
    return normalize_component_emitters(path, source, file_hash, bind_composable_state_accesses(
        path, source, file_hash, result, external_return_states,
    ))


@dataclass(frozen=True)
class LanguageAnalysis:
    """Normalized output of one language analyzer.

    The indexer historically exposed a raw ``(symbols, edges, analyzer)``
    tuple.  Keeping that tuple as the storage boundary is useful for backward
    compatibility, but callers that build task relationship graphs need a
    stable semantic API instead of knowing every edge spelling.  This object
    provides the V0.2 parser facets while retaining the complete raw result.
    """

    symbols: tuple[SymbolRecord, ...]
    edges: tuple[EdgeRecord, ...]
    analyzer: str

    def parse_symbols(self) -> tuple[SymbolRecord, ...]:
        return self.symbols

    def parse_imports(self) -> tuple[EdgeRecord, ...]:
        return self._edges_of("IMPORTS")

    def parse_calls(self) -> tuple[EdgeRecord, ...]:
        return self._edges_of("CALLS", "ASYNC_CALLS")

    def parse_inheritance(self) -> tuple[EdgeRecord, ...]:
        return self._edges_of("INHERITS", "IMPLEMENTS", "OVERRIDES")

    def parse_references(self) -> tuple[EdgeRecord, ...]:
        return self._edges_of("REFERENCES")

    def parse_state_access(self) -> tuple[EdgeRecord, ...]:
        return self._edges_of("READS_STATE", "WRITES_STATE")

    def _edges_of(self, *edge_types: str) -> tuple[EdgeRecord, ...]:
        accepted = frozenset(edge_types)
        return tuple(edge for edge in self.edges if edge.edge_type in accepted)


class LanguageAnalyzer:
    """Unified language-analysis facade for Python and supported source types.

    Concrete parsers remain deliberately conservative: Python uses the AST,
    JavaScript/TypeScript/Vue use the optional Tree-sitter runtime with a
    heuristic fallback, and Rust/Go/C/C++ use the bounded systems analyzer.
    The facade makes those choices an implementation detail while exposing the
    semantic parser operations required by the task relationship graph.
    """

    def __init__(
        self,
        *,
        tree_sitter: TreeSitterRuntime | None = None,
        external_http_client_prefixes: dict[str, str] | None = None,
    ) -> None:
        self.tree_sitter = tree_sitter
        self.external_http_client_prefixes = dict(
            external_http_client_prefixes or {}
        )

    def analyze(
        self,
        path: str,
        source: str,
        file_hash: str,
        language: str,
        *,
        external_http_client_prefixes: dict[str, str] | None = None,
        external_return_bindings: dict[str, dict[str, str]] | None = None,
        external_return_states: dict[str, dict[str, tuple[str, str]]] | None = None,
    ) -> LanguageAnalysis:
        symbols, edges, analyzer = analyze_source(
            path,
            source,
            file_hash,
            language,
            tree_sitter=self.tree_sitter,
            external_return_bindings=external_return_bindings,
            external_return_states=external_return_states,
            external_http_client_prefixes=(
                self.external_http_client_prefixes
                if external_http_client_prefixes is None
                else external_http_client_prefixes
            ),
        )
        return LanguageAnalysis(symbols, edges, analyzer)

    def parse_symbols(
        self, path: str, source: str, file_hash: str, language: str
    ) -> tuple[SymbolRecord, ...]:
        return self.analyze(path, source, file_hash, language).parse_symbols()

    def parse_imports(
        self, path: str, source: str, file_hash: str, language: str
    ) -> tuple[EdgeRecord, ...]:
        return self.analyze(path, source, file_hash, language).parse_imports()

    def parse_calls(
        self, path: str, source: str, file_hash: str, language: str
    ) -> tuple[EdgeRecord, ...]:
        return self.analyze(path, source, file_hash, language).parse_calls()

    def parse_inheritance(
        self, path: str, source: str, file_hash: str, language: str
    ) -> tuple[EdgeRecord, ...]:
        return self.analyze(path, source, file_hash, language).parse_inheritance()

    def parse_references(
        self, path: str, source: str, file_hash: str, language: str
    ) -> tuple[EdgeRecord, ...]:
        return self.analyze(path, source, file_hash, language).parse_references()

    def parse_state_access(
        self, path: str, source: str, file_hash: str, language: str
    ) -> tuple[EdgeRecord, ...]:
        return self.analyze(path, source, file_hash, language).parse_state_access()


class PackageJsonAnalyzer:
    """Index package ownership metadata without treating JSON as source code."""

    _DEPENDENCY_FIELDS = (
        "dependencies",
        "devDependencies",
        "peerDependencies",
        "optionalDependencies",
    )

    def __init__(self, path: str, source: str, file_hash: str) -> None:
        self.path = path
        self.source = source
        self.file_hash = file_hash

    def analyze(
        self,
    ) -> tuple[tuple[SymbolRecord, ...], tuple[EdgeRecord, ...], str]:
        try:
            payload = json.loads(self.source)
        except (TypeError, ValueError, json.JSONDecodeError):
            return (), (), "package-json-error"
        if not isinstance(payload, dict):
            return (), (), "package-json"
        package_name = str(payload.get("name", "")).strip()
        if not package_name:
            package_name = f"file:{self.path}"
        package_symbol = f"package:{package_name}"
        module = Path(self.path).parent.as_posix().replace("/", ".")
        symbols = [
            SymbolRecord(
                package_name,
                package_symbol,
                "package",
                self.path,
                1,
                max(1, len(self.source.splitlines())),
                self.file_hash,
                0.98,
                "package-json",
            )
        ]
        edges: list[EdgeRecord] = []
        for field in self._DEPENDENCY_FIELDS:
            dependencies = payload.get(field)
            if not isinstance(dependencies, dict):
                continue
            for dependency in sorted(str(name).strip() for name in dependencies):
                if not dependency:
                    continue
                edges.append(
                    EdgeRecord(
                        package_symbol,
                        f"package:{dependency}",
                        "DEPENDS_ON",
                        self.path,
                        1,
                        self.file_hash,
                        0.92,
                        f"package-json:{field}",
                    )
                )
        return tuple(symbols), tuple(edges), "package-json"


_SEMANTIC_NODE_KINDS = {
    "READS_STATE": "state",
    "WRITES_STATE": "state",
    "PUBLISHES": "event",
    "CONSUMES": "event",
    "READS_DB": "database_entity",
    "WRITES_DB": "database_entity",
    "READS_CACHE": "cache",
    "WRITES_CACHE": "cache",
    "INVALIDATES_CACHE": "cache",
    "USES_CONFIG": "config",
    "DEPENDS_ON": "package",
}

# These names usually refer to a file/function-local dependency rather than a
# repository-wide domain object. Materialized semantic endpoints retain the
# original spelling for evidence compatibility, but duplicate occurrences
# must not silently become one graph hub during task-slice traversal.
_LOCAL_SEMANTIC_ENDPOINT_NAMES = frozenset(
    {
        "bus", "cache", "client", "connection", "db", "database",
        "dispatcher", "queue", "repo", "repository", "request",
        "response", "session", "store",
    }
)

# Method leaves that are overwhelmingly used as generic container or
# metadata accessors.  This list is intentionally small: business verbs such
# as ``save``/``process`` remain strict and continue to require qualification
# when the repository cannot bind them safely.
_LOW_SIGNAL_PROPERTY_NAMES = frozenset(
    {
        "__init__", "append", "clear", "copy", "extend", "get", "items",
        "keys", "pop", "setdefault", "type", "update", "values",
    }
)


def _is_low_signal_property_endpoint(endpoint: str) -> bool:
    """Return whether an endpoint is a generic property-style method call."""
    normalized = str(endpoint).strip()
    if "." not in normalized:
        return False
    receiver, leaf = normalized.rsplit(".", 1)
    if not receiver or not leaf.casefold() in _LOW_SIGNAL_PROPERTY_NAMES:
        return False
    # Keep obvious local/service receivers fail-closed.  These names often
    # represent an injected dependency whose method is part of the task
    # boundary even when its implementation is not indexed.
    receiver_root = receiver.split(".", 1)[0].casefold()
    if receiver_root in {
        "self", "cls", "repo", "repository", "service", "client",
        "db", "database", "store", "cache", "dispatcher", "queue",
    }:
        return False
    # These spellings are overwhelmingly generic values/metadata in the
    # affected repositories. Keep the allow-list explicit so a local
    # dependency named ``other`` or ``worker`` remains a blocking ambiguity.
    return receiver.casefold() == "cls.__dict__" or receiver_root in {
        "annotations", "choice", "computed_fields", "core_config", "data",
        "decorators", "field_info", "fields", "input_value", "item",
        "enum_type", "js_updates", "metadata", "metadata_schema", "namedtuple_cls",
        "original_schema", "payload", "record", "result", "schema", "value",
    } or leaf.casefold() in {"__init__", "type"}


def _materialize_semantic_symbols(
    symbols: Sequence[SymbolRecord], edges: Sequence[EdgeRecord]
) -> tuple[SymbolRecord, ...]:
    """Turn inferred external-effect endpoints into inspectable graph nodes.

    Relationship endpoints used to exist only as strings in ``code_edges``.
    Materializing them preserves the exact endpoint while giving task slices
    and reviewers a kind/provenance/file anchor for state, event, database,
    cache, and configuration facts. Existing declarations win over synthetic
    nodes, so a real class or config definition is never shadowed.
    """
    result = list(symbols)
    declared_names = {
        str(item.qualified_name)
        for item in symbols
    } | {
        str(item.name)
        for item in symbols
    }
    seen: set[tuple[str, str, str, int]] = {
        (
            str(item.qualified_name),
            str(item.kind),
            str(item.file_path),
            int(item.start_line),
        )
        for item in symbols
    }
    for edge in edges:
        # Package manifests already declare their dependency package symbols.
        # Materializing every DEPENDS_ON destination per manifest creates
        # duplicate synthetic package nodes and makes package names look like
        # unrelated graph hubs. Keep the relationship; resolve the destination
        # against the real package.json declaration during graph traversal.
        if str(edge.edge_type).upper() == "DEPENDS_ON":
            continue
        kind = _SEMANTIC_NODE_KINDS.get(str(edge.edge_type).upper())
        destination = str(edge.dst_symbol).strip()
        if not kind or not destination or destination.startswith("<"):
            continue
        if destination in declared_names:
            continue
        key = (destination, kind, str(edge.file_path), int(edge.line))
        if key in seen:
            continue
        seen.add(key)
        result.append(
            SymbolRecord(
                name=destination.rsplit(".", 1)[-1],
                qualified_name=destination,
                kind=kind,
                file_path=str(edge.file_path),
                start_line=int(edge.line),
                end_line=int(edge.line),
                file_hash=str(edge.file_hash),
                confidence=max(0.1, min(0.95, float(edge.confidence) * 0.9)),
                provenance="semantic-derived:" + str(edge.provenance),
            )
        )
    return tuple(result)


class PythonAnalyzer(ast.NodeVisitor):
    def __init__(self, path: str, source: str, file_hash: str) -> None:
        self.path = path
        self.source = source
        self.file_hash = file_hash
        self.module = Path(path).with_suffix("").as_posix().replace("/", ".")
        self.scope: list[str] = []
        self.scope_kinds: list[str] = []
        self.symbols: list[SymbolRecord] = []
        self.edges: list[EdgeRecord] = []
        self.route_prefixes: dict[str, str] = {}
        self.reference_targets: dict[str, str] = {}
        self.standard_receiver_stack: list[dict[str, str]] = []
        self.standard_function_returns: dict[str, str] = {}
        self.standard_annotations: PythonStandardAnnotations | None = None
        self.reference_scopes = PythonReferenceScopes(source, path)
        self.collection_field_stack: list[dict[str, tuple[str, str]]] = []
        self.collection_receiver_stack: list[str | None] = []
        self.overload_provenance: dict[int, str] = {}

    def analyze(self) -> tuple[tuple[SymbolRecord, ...], tuple[EdgeRecord, ...], str]:
        try:
            tree = ast.parse(self.source, filename=self.path)
        except ValueError as exc:
            # Some parser/formatter fixtures trigger compiler-level AST
            # validation errors instead of SyntaxError on supported Python
            # versions. Treat only this parse failure as a bad source file;
            # errors later in analysis must still surface.
            raise SyntaxError(f"Python parser rejected source: {exc}") from exc
        line_count = max(1, len(self.source.splitlines()))
        self.symbols.append(
            SymbolRecord(
                self.module.rsplit(".", 1)[-1], self.module, "module", self.path, 1, line_count,
                self.file_hash, 1.0, "python-ast",
            )
        )
        module_imports = _python_module_imports(tree, self.module)
        self.overload_provenance = python_overload_provenance(tree)
        self.reference_scopes.note_dynamic_globals(tree)
        self.reference_targets = _python_reference_targets(tree, self.module)
        self.standard_annotations = PythonStandardAnnotations(tree, self.module, set(_STANDARD_LIBRARY_METHODS))
        self.standard_function_returns = _python_standard_return_types(
            tree, self.module, self.reference_targets, self.standard_annotations
        )
        for declaration, binding, _value_type in _python_typed_contextvar_declarations(
            tree, self.module, module_imports
        ):
            name = declaration.target.id
            self.reference_targets[name] = binding
            self.symbols.append(
                SymbolRecord(
                    name,
                    binding,
                    "state",
                    self.path,
                    declaration.lineno,
                    int(getattr(declaration, "end_lineno", declaration.lineno)),
                    self.file_hash,
                    0.98,
                    "python-ast:contextvar",
                )
            )
            self._edge_from(
                self.module,
                binding,
                "WRITES_STATE",
                declaration.lineno,
                0.98,
            )
        self.visit(tree)
        self.edges.extend(python_collection_effects(tree, self.module, self.path, self.file_hash))
        return tuple(self.symbols), tuple(self.edges), "python-ast"

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        name = node.name
        qualified = ".".join((self.module, *self.scope, name))
        kind = "interface" if _is_python_interface(node) else "class"
        self.symbols.append(
            SymbolRecord(
                name,
                qualified,
                kind,
                self.path,
                node.lineno,
                int(getattr(node, "end_lineno", node.lineno)),
                self.file_hash,
                1.0,
                "python-ast",
            )
        )
        for base in node.bases:
            base_name = _python_name(base)
            if base_name:
                self._edge_from(qualified, base_name, "INHERITS", node.lineno, 1.0)
        self.scope.append(name)
        self.scope_kinds.append("class")
        self.collection_field_stack.append(class_collection_fields(node, qualified))
        for item in (*node.decorator_list, *node.bases, *node.keywords, *getattr(node, "type_params", ())):
            self.visit(item)
        self.reference_scopes.push(name, node.lineno)
        for item in node.body:
            self.visit(item)
        self.reference_scopes.pop()
        self.collection_field_stack.pop()
        self.scope_kinds.pop()
        self.scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        kind = "method" if self.scope_kinds and self.scope_kinds[-1] == "class" else "function"
        self._visit_definition(node, kind)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        kind = "method" if self.scope_kinds and self.scope_kinds[-1] == "class" else "function"
        self._visit_definition(node, kind)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            local_name, bound_module = python_import_binding(alias)
            self.reference_targets[local_name] = bound_module
            self._edge(alias.name, "IMPORTS", node.lineno, 1.0)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            target = _python_import_from_target(self.module, node, alias.name)
            self.reference_targets[alias.asname or alias.name] = target
            self._edge(target, "IMPORTS", node.lineno, 1.0)

    def visit_Name(self, node: ast.Name) -> None:
        builtin = self._builtin_name_provenance(node.id) if isinstance(node.ctx, ast.Load) else None
        if builtin:
            self._edge(f"builtins.{node.id}", "REFERENCES", node.lineno, 0.99, provenance=builtin)
            return
        target = self.reference_targets.get(node.id)
        if isinstance(node.ctx, ast.Load) and target and not self.reference_scopes.is_local_value(node.id):
            self._edge(target, "REFERENCES", node.lineno, 0.72)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.visit(node.args)
        self.reference_scopes.push("lambda", node.lineno)
        self.visit(node.body)
        self.reference_scopes.pop()

    def _visit_comprehension(self, node: ast.AST, name: str) -> None:
        generators = getattr(node, "generators")
        # Only the outermost iterable is evaluated in the enclosing scope.
        self.visit(generators[0].iter)
        value_names = {
            item.id for generator in generators for item in ast.walk(generator.target)
            if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store)
        }
        self.reference_scopes.push(name, getattr(node, "lineno"), value_names)
        for position, generator in enumerate(generators):
            self.visit(generator.target)
            if position:
                self.visit(generator.iter)
            for condition in generator.ifs:
                self.visit(condition)
        for field in ("key", "value", "elt"):
            value = getattr(node, field, None)
            if value is not None:
                self.visit(value)
        self.reference_scopes.pop()

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comprehension(node, "listcomp")

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comprehension(node, "setcomp")

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comprehension(node, "dictcomp")

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comprehension(node, "genexpr")

    def visit_Attribute(self, node: ast.Attribute) -> None:
        access = infer_access_relationship(_python_name(node) or "")
        if isinstance(node.ctx, ast.Load) and access:
            self._edge(access.destination, access.edge_type, node.lineno, access.confidence)
        qualified = _python_name(node)
        root, _, suffix = (qualified or "").partition(".")
        target = self.reference_targets.get(root)
        if target and suffix:
            target = f"{target}.{suffix}"
        elif node.attr in self.reference_targets:
            target = qualified
        else:
            target = None
        if isinstance(node.ctx, ast.Load) and target:
            self._edge(target, "REFERENCES", node.lineno, 0.72)
        state = _python_state_name(node)
        if isinstance(node.ctx, ast.Load) and state and _is_state_name(node.attr):
            self._edge(state, "READS_STATE", node.lineno, 0.82)
        self.visit(node.value)

    def visit_Call(self, node: ast.Call) -> None:
        called = _python_name(node.func)
        if called:
            collection_field_call = self._is_collection_field_call(node)
            builtin = self._builtin_name_provenance(called) if isinstance(node.func, ast.Name) else None
            typed_standard_type = self._typed_standard_call_type(called)
            provenance = (
                builtin
                if builtin
                else "python-ast:mutated-standard-type"
                if self._is_mutated_standard_call(called)
                else "python-ast:stdlib-typed"
                if typed_standard_type
                else "python-ast:ambiguous-standard-type"
                if self._is_ambiguous_standard_call(called)
                else "python-ast"
            )
            if not collection_field_call:
                self._edge(
                    called,
                    "CALLS",
                    node.lineno,
                    0.65,
                    provenance=provenance,
                )
            if typed_standard_type and "." in called:
                self._edge(
                    f"{typed_standard_type}.{called.rsplit('.', 1)[-1]}",
                    "CALLS",
                    node.lineno,
                    0.66,
                    provenance="python-ast:typed-receiver",
                )
            resolved_called = f"builtins.{called}" if builtin else self._resolve_call_target(called)
            if resolved_called and resolved_called != called:
                # Keep the source spelling for backward-compatible evidence,
                # while also persisting the import/local-definition target so
                # cross-module slices do not depend on suffix matching.
                self._edge(
                    resolved_called, "CALLS", node.lineno, 0.64,
                    provenance=provenance if builtin or provenance == "python-ast:mutated-standard-type" else "python-ast",
                )
                if _is_test_path(self.path):
                    self._edge(
                        resolved_called, "TESTS", node.lineno, 0.74,
                        provenance=provenance if builtin or provenance == "python-ast:mutated-standard-type" else "python-ast",
                    )
            if not collection_field_call and _is_test_path(self.path):
                self._edge(
                    called, "TESTS", node.lineno, 0.75,
                    provenance=provenance if builtin or provenance == "python-ast:mutated-standard-type" else "python-ast",
                )
            event = _python_event_name(node)
            method = called.rsplit(".", 1)[-1].lower()
            if event and method in _PUBLISH_METHODS:
                self._edge(event, "PUBLISHES", node.lineno, 0.82)
            if event and method in _CONSUME_METHODS:
                self._edge(event, "CONSUMES", node.lineno, 0.82)
                for argument_index in _PYTHON_EVENT_HANDLER_ARGUMENTS.get(
                    method, ()
                ):
                    if argument_index >= len(node.args):
                        continue
                    callback = _python_async_target(node.args[argument_index])
                    if callback:
                        resolved_callback = self._resolve_call_target(callback)
                        self._edge(
                            resolved_callback or callback,
                            "ASYNC_CALLS",
                            node.lineno,
                            0.8 if resolved_callback else 0.7,
                        )
                for keyword in node.keywords:
                    if keyword.arg not in _PYTHON_EVENT_HANDLER_KEYWORDS:
                        continue
                    callback = _python_async_target(keyword.value)
                    if callback:
                        resolved_callback = self._resolve_call_target(callback)
                        self._edge(
                            resolved_callback or callback,
                            "ASYNC_CALLS",
                            node.lineno,
                            0.8 if resolved_callback else 0.7,
                        )
            arguments = [_python_source(item) for item in node.args]
            keyword_arguments = {
                str(item.arg): _python_source(item.value)
                for item in node.keywords
                if item.arg is not None
            }
            for inferred in infer_call_relationships(
                called,
                arguments,
                language="python",
                keyword_arguments=keyword_arguments,
            ):
                self._edge(
                    inferred.destination,
                    inferred.edge_type,
                    node.lineno,
                    inferred.confidence,
                )
            if called.rsplit(".", 1)[-1] == "path" and len(node.args) >= 2:
                route = canonical_api_route("GET", _python_source(node.args[0]))
                handler = _python_name(node.args[1])
                if route and handler:
                    self._api_route(route, handler, node.lineno, 0.88)
            callback_method = (resolved_called or called).rsplit(".", 1)[-1].casefold()
            if not _python_is_scheduler_call(
                called, resolved_called, callback_method
            ):
                callback_argument_indexes: tuple[int, ...] = ()
            else:
                callback_argument_indexes = _PYTHON_ASYNC_CALLBACK_ARGUMENTS.get(
                    callback_method, ()
                )
            for argument_index in callback_argument_indexes:
                if argument_index >= len(node.args):
                    continue
                callback = _python_async_target(node.args[argument_index])
                if not callback:
                    continue
                resolved_callback = self._resolve_call_target(callback)
                self._edge(
                    resolved_callback or callback,
                    "ASYNC_CALLS",
                    node.lineno,
                    0.8 if resolved_callback else 0.68,
                )
            if callback_argument_indexes:
                callback_keywords = _PYTHON_ASYNC_CALLBACK_KEYWORDS.get(
                    callback_method, ()
                )
                for keyword in node.keywords:
                    if keyword.arg not in callback_keywords:
                        continue
                    callback = _python_async_target(keyword.value)
                    if not callback:
                        continue
                    resolved_callback = self._resolve_call_target(callback)
                    self._edge(
                        resolved_callback or callback,
                        "ASYNC_CALLS",
                        node.lineno,
                        0.8 if resolved_callback else 0.68,
                    )
        if isinstance(node.func, ast.Attribute):
            self.visit(node.func.value)
        for argument in node.args:
            self.visit(argument)
        for keyword in node.keywords:
            self.visit(keyword.value)

    def visit_Await(self, node: ast.Await) -> None:
        """Record explicit Python await boundaries separately from CALLS."""
        if isinstance(node.value, ast.Call):
            called = _python_name(node.value.func)
            if called:
                resolved = self._resolve_call_target(called) or called
                self._edge(resolved, "ASYNC_CALLS", node.lineno, 0.82)
        self.generic_visit(node)

    def visit_Raise(self, node: ast.Raise) -> None:
        exception_name = "<reraised>"
        if isinstance(node.exc, ast.Call):
            exception_name = _python_name(node.exc.func) or exception_name
        elif node.exc is not None:
            exception_name = _python_name(node.exc) or exception_name
        self._edge(exception_name, "RAISES", node.lineno, 0.95)
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        exception_types: list[ast.AST]
        if isinstance(node.type, ast.Tuple):
            exception_types = list(node.type.elts)
        elif node.type is None:
            exception_types = []
        else:
            exception_types = [node.type]
        if not exception_types:
            self._edge("BaseException", "HANDLES", node.lineno, 0.75)
        for exception_type in exception_types:
            name = _python_name(exception_type)
            if name:
                self._edge(name, "HANDLES", node.lineno, 0.95)
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        inferred_type = self._infer_standard_value_type(node.value)
        if self.standard_receiver_stack:
            for target in node.targets:
                if isinstance(target, ast.Name):
                    if inferred_type:
                        self.standard_receiver_stack[-1][target.id] = inferred_type
                    else:
                        self.standard_receiver_stack[-1].pop(target.id, None)
        self._record_router_prefix(node.targets, node.value)
        if not self.scope and not self.scope_kinds:
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and (target.id.isupper() or _is_python_type_alias_value(node.value))
                ):
                    qualified = f"{self.module}.{target.id}"
                    self.reference_targets[target.id] = qualified
                    if _is_python_type_alias_value(node.value) and not any(
                        str(item.qualified_name) == qualified for item in self.symbols
                    ):
                        self.symbols.append(
                            SymbolRecord(
                                target.id,
                                qualified,
                                "type_alias",
                                self.path,
                                node.lineno,
                                int(getattr(node, "end_lineno", node.lineno)),
                                self.file_hash,
                                0.95,
                                "python-ast:type-alias",
                            )
                        )
                    if not any(
                        str(item.qualified_name) == qualified for item in self.symbols
                    ):
                        self.symbols.append(
                            SymbolRecord(
                                target.id,
                                qualified,
                                "constant",
                                self.path,
                                node.lineno,
                                int(getattr(node, "end_lineno", node.lineno)),
                                self.file_hash,
                                0.98,
                                "python-ast:module-constant",
                            )
                        )
        for target in node.targets:
            self._write_state(target, node.lineno)
        self.visit(node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._record_router_prefix([node.target], node.value)
        # Type aliases are repository symbols too.  Without a node for a
        # module-level ``Name: TypeAlias = ...`` declaration, imported aliases
        # appear as unresolved REFERENCES and can incorrectly block a task
        # slice even though their source is present and inspectable.
        if (
            not self.scope
            and not self.scope_kinds
            and isinstance(node.target, ast.Name)
            and (_python_name(node.annotation) or "").rsplit(".", 1)[-1]
            == "TypeAlias"
        ):
            qualified = f"{self.module}.{node.target.id}"
            self.reference_targets[node.target.id] = qualified
            if not any(str(item.qualified_name) == qualified for item in self.symbols):
                self.symbols.append(
                    SymbolRecord(
                        node.target.id,
                        qualified,
                        "type_alias",
                        self.path,
                        node.lineno,
                        int(getattr(node, "end_lineno", node.lineno)),
                        self.file_hash,
                        0.95,
                        "python-ast:type-alias",
                    )
                )
        inferred_type = self._infer_standard_value_type(node.value) if node.value else None
        if self.standard_receiver_stack and isinstance(node.target, ast.Name):
            if inferred_type:
                self.standard_receiver_stack[-1][node.target.id] = inferred_type
            elif node.value is not None:
                self.standard_receiver_stack[-1].pop(node.target.id, None)
        if (
            not self.scope
            and not self.scope_kinds
            and isinstance(node.target, ast.Name)
            and node.target.id.isupper()
        ):
            qualified = f"{self.module}.{node.target.id}"
            self.reference_targets[node.target.id] = qualified
            if not any(
                str(item.qualified_name) == qualified for item in self.symbols
            ):
                self.symbols.append(
                    SymbolRecord(
                        node.target.id,
                        qualified,
                        "constant",
                        self.path,
                        node.lineno,
                        int(getattr(node, "end_lineno", node.lineno)),
                        self.file_hash,
                        0.98,
                        "python-ast:module-constant",
                    )
                )
        self._write_state(node.target, node.lineno)
        if node.value is not None:
            self.visit(node.value)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        state = _python_state_name(node.target)
        if state:
            self._edge(state, "READS_STATE", node.lineno, 0.88)
            self._edge(state, "WRITES_STATE", node.lineno, 0.95)
        self.visit(node.value)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        owner = _python_name(node.value) or ""
        key = _python_subscript_key(node)
        if owner in {"os.environ", "environ"} and key:
            self._edge(key, "USES_CONFIG", node.lineno, 0.95)
        state = _python_state_name(node)
        if isinstance(node.ctx, ast.Load) and state and key and _is_state_name(key):
            self._edge(state, "READS_STATE", node.lineno, 0.82)
        self.visit(node.value)
        self.visit(node.slice)

    def _record_router_prefix(self, targets: list[ast.AST], value: ast.AST | None) -> None:
        if not isinstance(value, ast.Call):
            return
        spelling = _python_name(value.func) or ""
        factory = (self._resolve_call_target(spelling) or spelling).rsplit(".", 1)[-1]
        if factory not in {"APIRouter", "Blueprint"}:
            return
        prefix_keyword = "url_prefix" if factory == "Blueprint" else "prefix"
        prefix = next(
            (_python_source(keyword.value) for keyword in value.keywords if keyword.arg == prefix_keyword),
            "",
        )
        if prefix == "None" and factory == "Blueprint":
            prefix = ""
        for target in targets:
            if isinstance(target, ast.Name):
                self.route_prefixes[target.id] = prefix

    def _visit_definition(self, node: ast.AST, kind: str) -> None:
        name = str(getattr(node, "name"))
        qualified = ".".join((self.module, *self.scope, name))
        # Keep tests as first-class graph nodes. The TESTS edge remains the
        # execution/coverage relationship, while the node kind lets graph
        # consumers distinguish a test entry point from ordinary functions.
        if kind in {"function", "method"} and _is_test_definition(self.path, name):
            kind = "test"
        self.symbols.append(
            SymbolRecord(
                name,
                qualified,
                kind,
                self.path,
                int(getattr(node, "lineno")),
                int(getattr(node, "end_lineno", getattr(node, "lineno"))),
                self.file_hash,
                1.0,
                self.overload_provenance.get(int(getattr(node, "lineno")), "python-ast"),
            )
        )
        for route, line in _python_api_routes(node, self.route_prefixes):
            self._api_route(route, qualified, line, 0.98)
        self.scope.append(name)
        self.scope_kinds.append("function")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            receiver = None
            if not any((_python_name(item) or "").rsplit(".", 1)[-1] in {"staticmethod", "classmethod"}
                       for item in node.decorator_list):
                arguments = (*node.args.posonlyargs, *node.args.args)
                receiver = arguments[0].arg if arguments else None
            self.collection_receiver_stack.append(receiver)
            self.standard_receiver_stack.append(
                _python_standard_receiver_types(node, self.reference_targets, self.standard_annotations)
            )
            # Decorators, defaults and annotations belong to the enclosing
            # binding environment, even though their graph source is this def.
            for item in (*node.decorator_list, node.args, *getattr(node, "type_params", ())):
                self.visit(item)
            if node.returns is not None:
                self.visit(node.returns)
            self.reference_scopes.push(name, node.lineno)
            for item in node.body:
                self.visit(item)
            self.reference_scopes.pop()
        else:
            self.generic_visit(node)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self.collection_receiver_stack.pop()
            self.standard_receiver_stack.pop()
        self.scope_kinds.pop()
        self.scope.pop()

    def _edge(
        self,
        destination: str,
        edge_type: str,
        line: int,
        confidence: float,
        *,
        provenance: str = "python-ast",
    ) -> None:
        source = ".".join((self.module, *self.scope)) if self.scope else self.module
        self._edge_from(
            source,
            destination,
            edge_type,
            line,
            confidence,
            provenance=provenance,
        )

    def _is_collection_field_call(self, node: ast.Call) -> bool:
        if not self.collection_field_stack or not self.collection_receiver_stack:
            return False
        if not isinstance(node.func, ast.Attribute) or not isinstance(node.func.value, ast.Attribute):
            return False
        receiver = self.collection_receiver_stack[-1]
        owner = node.func.value.value
        if not receiver or not isinstance(owner, ast.Name) or owner.id != receiver:
            return False
        binding = self.collection_field_stack[-1].get(node.func.value.attr)
        return bool(binding and node.func.attr in _COLLECTION_FIELD_METHODS.get(binding[0], ()))

    def _is_typed_standard_call(self, called: str) -> bool:
        return self._typed_standard_call_type(called) is not None

    def _builtin_name_provenance(self, name: str) -> str | None:
        if name not in _PYTHON_BUILTIN_FUNCTIONS or not self.reference_scopes.is_unbound_global(name):
            return None
        if self.standard_annotations and self.standard_annotations.is_mutated("builtins." + name):
            return "python-ast:mutated-standard-type"
        return "python-ast:builtin"

    def _typed_standard_call_type(self, called: str) -> str | None:
        if not self.standard_receiver_stack:
            return None
        receiver, separator, method = called.partition(".")
        if not separator or not method:
            return None
        type_name = self.standard_receiver_stack[-1].get(receiver)
        if type_name and self.standard_annotations and self.standard_annotations.is_mutated(type_name):
            return None
        if type_name and _is_standard_library_method(type_name, method):
            return type_name
        return None

    def _is_mutated_standard_call(self, called: str) -> bool:
        if not self.standard_annotations:
            return False
        receiver, separator, suffix = called.partition(".")
        type_name = self.standard_receiver_stack[-1].get(receiver) if self.standard_receiver_stack else None
        if separator and type_name == _MUTATED_STANDARD_TYPE:
            return True
        if type_name in _STANDARD_LIBRARY_METHODS:
            return bool(separator) and self.standard_annotations.is_mutated(type_name)
        if self.reference_scopes.is_local_value(receiver):
            return False
        imported = self.reference_targets.get(receiver)
        qualified = imported + ("." + suffix if separator else "") if imported else called
        return any(
            (qualified == standard or qualified.startswith(standard + "."))
            and self.standard_annotations.is_mutated(standard)
            for standard in _STANDARD_LIBRARY_METHODS
        )

    def _is_ambiguous_standard_call(self, called: str) -> bool:
        if not self.standard_receiver_stack:
            return False
        receiver, separator, _method = called.partition(".")
        return bool(
            separator
            and self.standard_receiver_stack[-1].get(receiver)
            == _AMBIGUOUS_STANDARD_TYPE
        )

    def _infer_standard_value_type(self, node: ast.AST | None) -> str | None:
        """Infer only explicit, local standard-library constructor/return types."""
        if node is None or not self.standard_receiver_stack:
            return None
        if isinstance(node, ast.IfExp):
            body_type = self._infer_standard_value_type(node.body)
            else_type = self._infer_standard_value_type(node.orelse)
            if isinstance(node.body, ast.Constant) and node.body.value is None:
                return else_type
            if isinstance(node.orelse, ast.Constant) and node.orelse.value is None:
                return body_type
            if body_type is None and else_type is None:
                return None
            if body_type and else_type and body_type == else_type:
                return body_type
            return _AMBIGUOUS_STANDARD_TYPE
        if isinstance(node, ast.BinOp):
            # pathlib.Path supports explicit path composition with ``/``. Keep
            # this bounded to a proven standard receiver; arbitrary operators
            # and untyped user objects remain unresolved.
            if isinstance(node.op, ast.Div):
                return self._infer_standard_value_type(node.left) or self._infer_standard_value_type(
                    node.right
                )
            return None
        if isinstance(node, ast.Name):
            imported = self.reference_targets.get(node.id)
            if imported in _STANDARD_LIBRARY_METHODS:
                if self.standard_annotations and self.standard_annotations.is_mutated(imported):
                    return _MUTATED_STANDARD_TYPE
                return imported
            return None
        if isinstance(node, ast.Call):
            called = _python_name(node.func) or ""
            root, separator, suffix = called.partition(".")
            imported = self.reference_targets.get(root)
            qualified = (
                f"{imported}.{suffix}" if imported and separator and suffix
                else imported or called
            )
            if qualified in _STANDARD_LIBRARY_METHODS:
                if self.reference_scopes.is_local_value(root):
                    return None
                if self.standard_annotations and self.standard_annotations.is_mutated(qualified):
                    return _MUTATED_STANDARD_TYPE
                return qualified
            if not separator and qualified in {"pathlib.Path", "pathlib.PurePath"}:
                return qualified
            returned = self.standard_function_returns.get(called)
            if returned is None and separator:
                returned = self.standard_function_returns.get(qualified)
            if self.reference_scopes.is_local_value(root):
                returned = None
            if returned in _STANDARD_LIBRARY_METHODS or returned == _MUTATED_STANDARD_TYPE:
                return returned
            if isinstance(node.func, ast.Attribute):
                receiver = _python_name(node.func.value) or ""
                receiver_type = self.standard_receiver_stack[-1].get(receiver)
                if receiver_type is None:
                    receiver_type = self._infer_standard_value_type(node.func.value)
                if receiver_type == _MUTATED_STANDARD_TYPE:
                    return _MUTATED_STANDARD_TYPE
                if receiver_type == "pathlib.Path" and node.func.attr in {
                    "absolute", "resolve", "with_name", "with_suffix"
                }:
                    return "pathlib.Path"
                if receiver_type == "pathlib.PurePath" and node.func.attr in {
                    "relative_to", "with_name", "with_suffix"
                }:
                    return "pathlib.PurePath"
        return None

    def _resolve_call_target(self, called: str) -> str | None:
        """Resolve imported aliases and local definitions to module symbols."""
        if not called:
            return None
        root, separator, suffix = called.partition(".")
        target = self.reference_targets.get(root)
        if target is None:
            return None
        if separator:
            # ``import package`` followed by ``package.fn()`` already carries
            # the imported module in the target; append the accessed suffix.
            if target == root:
                return called
            return f"{target}.{suffix}" if suffix else target
        if target == called:
            # Local definitions are intentionally left in their source
            # spelling for compatibility. Imported aliases are the case that
            # needs a second, module-qualified execution edge.
            return None
        return target

    def _write_state(self, target: ast.AST, line: int) -> None:
        if isinstance(target, (ast.List, ast.Tuple)):
            for item in target.elts:
                self._write_state(item, line)
            return
        state = _python_state_name(target)
        if state:
            self._edge(state, "WRITES_STATE", line, 0.95)
            if isinstance(target, (ast.Attribute, ast.Subscript)):
                self.visit(target.value)

    def _edge_from(
        self,
        source: str,
        destination: str,
        edge_type: str,
        line: int,
        confidence: float,
        *,
        provenance: str = "python-ast",
    ) -> None:
        self.edges.append(
            EdgeRecord(
                source,
                destination,
                edge_type,
                self.path,
                line,
                self.file_hash,
                confidence,
                provenance,
            )
        )

    def _api_route(
        self, route: str, handler: str, line: int, confidence: float
    ) -> None:
        self.symbols.append(
            SymbolRecord(
                route,
                route,
                "api_route",
                self.path,
                line,
                line,
                self.file_hash,
                confidence,
                "python-ast",
            )
        )
        self._edge_from(route, handler, "ROUTES_TO", line, confidence)


def _rust_type_identity(value: str) -> str:
    """Normalize a Rust type path only as far as static identity permits."""

    normalized = re.sub(r"<.*>$", "", str(value).strip()).replace("::", ".")
    if normalized.startswith("crate."):
        normalized = normalized[len("crate.") :]
    return normalized


def _rust_module_context(path: str) -> str:
    """Return the Cargo-style module namespace containing a Rust file.

    ``SystemsAnalyzer.module`` intentionally retains the physical file stem
    (for example ``src.lib``) because it is the stable symbol namespace used
    by the index.  Rust's ``self`` and ``super`` paths instead refer to the
    containing module, where ``src/lib.rs`` and ``src/main.rs`` are the crate
    root and ``src/foo/mod.rs`` is the ``src.foo`` module.
    """

    normalized = str(path).replace("\\", "/").strip("/")
    if not normalized:
        return ""
    parts = [part for part in normalized.split("/") if part and part != "."]
    if not parts:
        return ""
    filename = parts.pop()
    stem = filename.rsplit(".", 1)[0] if "." in filename else filename
    if stem not in {"lib", "main", "mod"}:
        parts.append(stem)
    return ".".join(parts)


def _rust_relative_path_target(module_context: str, spelling: str) -> str | None:
    """Resolve a Rust ``self``/``super`` path without leaf-name fallback."""

    context_parts = [part for part in str(module_context).split(".") if part]
    path_parts = [part for part in str(spelling).split("::") if part]
    if not path_parts or path_parts[0] not in {"self", "super"}:
        return None
    index = 0
    if path_parts[0] == "self":
        index = 1
    else:
        while index < len(path_parts) and path_parts[index] == "super":
            # The first context component is the physical crate-root prefix
            # (``src`` in a Cargo source tree); there is no valid ``super``
            # path above it.
            if len(context_parts) <= 1:
                return None
            context_parts.pop()
            index += 1
    if index < len(path_parts) and path_parts[index] == "self":
        return None
    target_parts = context_parts + path_parts[index:]
    return ".".join(target_parts) or None


_RUST_STATIC_PATH = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*"
)
_RUST_STATIC_IMPORT_ROOTS = frozenset({"crate", "std", "core", "alloc"})
_RUST_RELATIVE_IMPORT_ROOTS = frozenset({"self", "super"})


def _rust_import_bindings(
    source: str, module_context: str = ""
) -> dict[str, str]:
    """Return unambiguous bindings from conservative, single-line Rust uses.

    Repository bindings must start at ``crate`` or an explicitly contextual
    ``self``/``super`` path. The Rust standard-library roots are retained as
    explicit external boundaries. Globs and nested groups remain unresolved.
    """

    candidates: dict[str, set[str]] = {}
    block_comment = False
    raw_end: str | None = None
    quote_state: str | None = None
    use_pattern = re.compile(
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?use\s+([^;]+);"
    )
    for line in source.splitlines():
        masked, block_comment, raw_end, quote_state = _mask_system_non_code(
            line,
            block_comment,
            "rust",
            mask_strings=False,
            raw_end=raw_end,
            quote_state=quote_state,
        )
        match = use_pattern.match(masked)
        if match is None:
            continue
        clause = re.sub(r"\s*::\s*", "::", match.group(1).strip())
        if "*" in clause:
            continue
        group = re.fullmatch(r"(.+)::\{([^{}]+)\}", clause)
        if group is not None:
            prefix = group.group(1).strip()
            if not _RUST_STATIC_PATH.fullmatch(prefix):
                continue
            root = prefix.split("::", 1)[0]
            if root not in _RUST_STATIC_IMPORT_ROOTS | _RUST_RELATIVE_IMPORT_ROOTS:
                continue
            if root in _RUST_RELATIVE_IMPORT_ROOTS and not module_context:
                continue
            items = [item.strip() for item in group.group(2).split(",")]
            if not items or any(not item for item in items):
                continue
            parsed: list[tuple[str, str]] = []
            for item in items:
                item_match = re.fullmatch(
                    r"([A-Za-z_][A-Za-z0-9_]*)(?:\s+as\s+([A-Za-z_][A-Za-z0-9_]*))?",
                    item,
                )
                if item_match is None or item_match.group(1) == "self":
                    parsed = []
                    break
                imported_name, alias = item_match.groups()
                parsed.append(
                    (alias or imported_name, f"{prefix}::{imported_name}")
                )
            raw_bindings = parsed
        else:
            direct = re.fullmatch(
                r"([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*)"
                r"(?:\s+as\s+([A-Za-z_][A-Za-z0-9_]*))?",
                clause,
            )
            if direct is None:
                continue
            imported_path, alias = direct.groups()
            root = imported_path.split("::", 1)[0]
            if root not in _RUST_STATIC_IMPORT_ROOTS | _RUST_RELATIVE_IMPORT_ROOTS:
                continue
            if root in _RUST_RELATIVE_IMPORT_ROOTS and not module_context:
                continue
            imported_name = imported_path.rsplit("::", 1)[-1]
            if imported_name == "self":
                continue
            raw_bindings = [(alias or imported_name, imported_path)]
        for local_name, imported_path in raw_bindings:
            target = (
                _rust_relative_path_target(module_context, imported_path)
                if imported_path.split("::", 1)[0] in _RUST_RELATIVE_IMPORT_ROOTS
                else _rust_type_identity(imported_path)
            )
            if target:
                candidates.setdefault(local_name, set()).add(target)
    return {
        local_name: next(iter(targets))
        for local_name, targets in candidates.items()
        if len(targets) == 1
    }


def _rust_static_call_target(
    callee: str,
    module: str,
    declarations: dict[str, str],
    import_bindings: dict[str, str],
    module_context: str = "",
) -> str | None:
    """Resolve a Rust call only from an explicit path or owned declaration."""

    spelling = str(callee).strip()
    if not spelling:
        return None
    if "::" not in spelling:
        return import_bindings.get(spelling)
    parts = spelling.split("::")
    if not parts or any(
        not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", part) for part in parts
    ):
        return None
    root = parts[0]
    suffix = ".".join(parts[1:])
    if root in _RUST_RELATIVE_IMPORT_ROOTS:
        return _rust_relative_path_target(module_context, spelling)
    imported = import_bindings.get(root)
    if imported and suffix:
        return f"{imported}.{suffix}"
    if root == "crate" and suffix:
        return _rust_type_identity(spelling)
    if root in {"std", "core", "alloc"} and suffix:
        return spelling.replace("::", ".")
    local_type = f"{module}.{root}"
    if declarations.get(local_type) in {"class", "interface"} and suffix:
        return f"{local_type}.{suffix}"
    return None


def _rust_static_type_target(
    type_path: str,
    module: str,
    declarations: dict[str, str],
    import_bindings: dict[str, str],
    module_context: str = "",
) -> str | None:
    """Resolve a Rust impl type only when its namespace identity is explicit."""

    spelling = re.sub(r"<.*>$", "", str(type_path).strip())
    if not spelling or not _RUST_STATIC_PATH.fullmatch(spelling):
        return None
    if spelling.split("::", 1)[0] in _RUST_RELATIVE_IMPORT_ROOTS:
        return _rust_relative_path_target(module_context, spelling)
    if "::" not in spelling:
        imported = import_bindings.get(spelling)
        if imported:
            return imported
        local_type = f"{module}.{spelling}"
        if declarations.get(local_type) in {"class", "interface"}:
            return local_type
        return None
    root, suffix = spelling.split("::", 1)
    imported = import_bindings.get(root)
    if imported:
        return f"{imported}.{suffix.replace('::', '.')}"
    if root == "crate":
        return _rust_type_identity(spelling)
    return None


def _rust_impl_headers(source: str, root=None) -> tuple[dict[int, tuple[int, str, str | None, int]], set[int]]:
    """Read impl ownership from syntax, including nested bounds and where clauses.

    The rest of SystemsAnalyzer remains conservative text analysis. Only header
    lines are removed from that scan: Fn bounds are types, not runtime calls,
    and braces in const generic arguments must not open an implementation body.
    Native grammar support is a declared dependency; a missing parser must not
    silently turn methods into module-level functions.
    """
    from tree_sitter import Language, Parser
    import tree_sitter_rust

    if root is None:
        root = Parser(Language(tree_sitter_rust.language())).parse(source.encode('utf-8')).root_node
    headers: dict[int, tuple[int, str, str | None, int]] = {}
    preamble: set[int] = set()
    pending = [root]
    source_lines = source.splitlines()
    while pending:
        node = pending.pop()
        if node.type == 'impl_item':
            # A negative impl explicitly denies a trait. It must never become
            # an IMPLEMENTS edge (and cannot contain associated methods).
            if any(child.type == '!' for child in node.children):
                continue
            body = node.child_by_field_name('body')
            target = node.child_by_field_name('type')
            trait = node.child_by_field_name('trait')
            if body is not None and target is not None and not target.has_error:
                # Only named types can supply a declaration identity. References,
                # tuples and other composite targets need type analysis instead.
                identity = target
                while identity is not None and identity.type == 'generic_type':
                    identity = identity.child_by_field_name('type')
                if identity is not None and identity.type in {'type_identifier', 'scoped_type_identifier'}:
                    start, opening = node.start_point.row + 1, body.start_point.row + 1
                    prefix = source_lines[opening - 1].encode('utf-8')[:body.start_point.column]
                    headers[opening] = (
                        start, identity.text.decode('utf-8'),
                        trait.text.decode('utf-8') if trait is not None else None,
                        len(prefix.decode('utf-8')),
                    )
                    preamble.update(range(start, opening))
        # Macro token trees are not expanded source declarations.
        if node.type not in {'macro_definition', 'macro_invocation'}:
            pending.extend(node.named_children)
    return headers, preamble


class SystemsAnalyzer:
    """Conservative first-pass indexer for Rust, Go, and C-family sources.

    This is deliberately not a parser or a linker.  It records declarations,
    imports/includes, statically visible calls, tests, and explicit Rust
    ``impl`` / Go interface-shaped declarations.  Anything requiring macro
    expansion, type inference, overload resolution, or dynamic dispatch is
    left as an unresolved spelling instead of being promoted to a false edge.
    """

    _RUST_DECL = re.compile(
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?"
        r"(fn|struct|enum|trait|type|mod)\s+([A-Za-z_][A-Za-z0-9_]*)"
    )
    _GO_FUNC = re.compile(
        r"^\s*func\s+(?:(\([^)]*\))\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*\("
    )
    _GO_TYPE = re.compile(
        r"^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)\s+(struct|interface)\b"
    )
    _C_DECL = re.compile(
        r"^\s*(?:(?:static|inline|extern|virtual|constexpr|const|unsigned|signed|long|short)\s+)*"
        r"(?:[A-Za-z_][A-Za-z0-9_:<>*&\s]+?)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{}]*\)\s*(?:\{|$)"
    )
    _C_DECL_PREFIX = re.compile(
        r"^\s*(?:(?:static|inline|extern|virtual|constexpr|const|unsigned|signed|long|short|"
        r"Py_LOCAL_INLINE|Py_LOCAL_STATIC)\s+)*(?:struct\s+)?"
        r"[A-Za-z_][A-Za-z0-9_:<>]*(?:\s*[*&])?\s*$"
    )
    _C_CONTROL_NAMES = frozenset(
        {"if", "for", "while", "switch", "catch", "return", "sizeof"}
    )
    _CPP_TEST = re.compile(
        r"^\s*TEST(?:_F|_P|_SUITE)?\s*\(\s*([^,()]+)(?:\s*,\s*([^()]+))?\s*\)"
    )
    # Keep arguments deliberately non-nested.  A nested or macro-generated call
    # is retained as a CALLS spelling but is not promoted to an effect edge.
    _CALL = re.compile(r"\b([A-Za-z_][A-Za-z0-9_:.]*)\s*\(([^()]*)\)")
    _RUST_USE = re.compile(
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?use\s+([^;]+);"
    )
    _RUST_MOD = re.compile(r"^\s*(?:pub\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)")
    _GO_IMPORT = re.compile(r"^\s*import\s+(?:[A-Za-z_][A-Za-z0-9_]*\s+)?\"([^\"]+)\"")
    _INCLUDE = re.compile(r"^\s*#\s*include\s*[<\"]([^>\"]+)[>\"]")
    _GO_CHANNEL_CREATE = re.compile(
        r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(?::=|=)\s*(?:make\s*\(\s*chan\b|chan\b)"
    )
    _GO_CHANNEL_PARAM = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s+chan(?:\s+[A-Za-z_][A-Za-z0-9_<>.]*)?")
    _GO_CHANNEL_SEND = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*<-")
    _GO_CHANNEL_RECV = re.compile(r"<-\s*([A-Za-z_][A-Za-z0-9_]*)\b")
    _RUST_SEND_RECV = re.compile(
        r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\.\s*(send|recv|try_recv)\s*\("
    )
    _STATE_ASSIGNMENT = re.compile(
        r"(?<![A-Za-z0-9_$.])\*?([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?)"
        r"\s*(?:=|\+=|-=|\*=|/=)"
    )
    _STATE_MEMBER = re.compile(
        r"\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?)\b"
    )

    def __init__(self, path: str, source: str, file_hash: str, language: str) -> None:
        self.path = path
        self.source = source
        self.file_hash = file_hash
        self.language = language
        if language == "go":
            package = re.search(
                r"(?m)^\s*package\s+([A-Za-z_][A-Za-z0-9_]*)\b", source
            )
            directory = Path(path).parent.as_posix().strip("./").replace("/", ".")
            package_name = package.group(1) if package is not None else ""
            package_module = ".".join(
                part for part in (directory, package_name) if part
            )
            self.module = package_module or Path(path).with_suffix("").as_posix().replace("/", ".")
        else:
            self.module = Path(path).with_suffix("").as_posix().replace("/", ".")
        self.rust_module_context = (
            _rust_module_context(path) if language == "rust" else ""
        )

    def analyze(self) -> tuple[tuple[SymbolRecord, ...], tuple[EdgeRecord, ...], str]:
        provenance = f"{self.language}-regex"
        go_calls = None
        if self.language == 'go':
            from .go_call_syntax import call_sites
            go_calls = call_sites(self.source)
        rust_root, rust_calls = None, None
        if self.language == 'rust':
            from .rust_call_syntax import parse_calls
            rust_root, rust_calls = parse_calls(self.source)
        lines = self.source.splitlines()
        symbols: list[SymbolRecord] = [
            SymbolRecord(
                Path(self.path).stem,
                self.module,
                "module",
                self.path,
                1,
                max(1, len(lines)),
                self.file_hash,
                0.82,
                provenance,
            )
        ]
        edges: list[EdgeRecord] = []
        scopes: list[tuple[int, str]] = []
        pending_scope: tuple[int, str] | None = None
        rust_impl_scopes: list[tuple[int, str, str | None, str | None]] = []
        declarations: dict[str, str] = {}
        rust_import_bindings = (
            _rust_import_bindings(self.source, self.rust_module_context)
            if self.language == "rust"
            else {}
        )
        brace_depth = 0
        pending_rust_test = False
        go_import_block = False
        channel_names: set[str] = set()
        system_block_comment = False
        system_raw_end: str | None = None
        system_quote: str | None = None
        c_decl_buffer: list[str] = []
        rust_headers, rust_preamble = (
            _rust_impl_headers(self.source, rust_root) if self.language == 'rust' else ({}, set())
        )

        def current_scope() -> str:
            return scopes[-1][1] if scopes else self.module

        def add_symbol(name: str, kind: str, line: int, qualified: str | None = None) -> str:
            qualified_name = qualified or f"{current_scope()}.{name}"
            if qualified_name not in declarations:
                symbols.append(
                    SymbolRecord(
                        name,
                        qualified_name,
                        kind,
                        self.path,
                        line,
                        line,
                        self.file_hash,
                        0.72,
                        provenance,
                    )
                )
                declarations[qualified_name] = kind
            return qualified_name

        for line_number, line in enumerate(lines, 1):
            stripped = line.strip()
            comment_line, _, _, _ = _mask_system_non_code(
                line,
                system_block_comment,
                self.language,
                mask_strings=False,
                raw_end=system_raw_end,
                quote_state=system_quote,
            )
            code_line, system_block_comment, system_raw_end, system_quote = _mask_system_non_code(
                line,
                system_block_comment,
                self.language,
                raw_end=system_raw_end,
                quote_state=system_quote,
            )
            if line_number in rust_preamble:
                continue
            impl = rust_headers.get(line_number)
            if impl is not None:
                code_line = code_line[impl[3]:]
            if self.language == "rust" and stripped.startswith("#["):
                if re.match(r"#\[(?:[A-Za-z_][A-Za-z0-9_:]*::)?test(?:\s*[,\]])", stripped):
                    pending_rust_test = True
                brace_depth += code_line.count("{") - code_line.count("}")
                continue
            is_include = bool(
                self.language in {"c", "cpp"} and self._INCLUDE.match(line)
            )
            # A leading ``*`` is normally a continuation line in a C-style
            # block comment, but it is also valid Go/Rust/C syntax for a
            # pointer dereference assignment (``*status = ...``).  Do not
            # discard the latter before semantic-edge extraction; otherwise
            # explicit state writes disappear from the relationship graph.
            star_comment = stripped.startswith("*") and not self._STATE_ASSIGNMENT.search(code_line)
            go_import_continuation = self.language == "go" and go_import_block
            if (
                not stripped
                or (not code_line.strip() and not go_import_continuation)
                or star_comment
            ) and not is_include:
                brace_depth += code_line.count("{") - code_line.count("}")
                continue

            if pending_scope is not None:
                if "{" in code_line:
                    scopes.append(pending_scope)
                    pending_scope = None
                elif code_line.rstrip().endswith(";"):
                    pending_scope = None

            imported: str | None = None
            imported_from_rust_mod = False
            if self.language == "rust":
                match = self._RUST_USE.match(comment_line)
                if match:
                    imported = match.group(1).strip()
                else:
                    match = self._RUST_MOD.match(comment_line)
                    if match and ";" in comment_line:
                        imported = match.group(1)
                        imported_from_rust_mod = True
            elif self.language == "go":
                match = self._GO_IMPORT.match(comment_line)
                if match:
                    imported = match.group(1)
                elif go_import_block:
                    quoted = re.search(r'"([^"]+)"', comment_line)
                    if quoted:
                        imported = quoted.group(1)
                    if ")" in comment_line:
                        go_import_block = False
                elif re.match(r"^\s*import\s*\(\s*$", comment_line):
                    go_import_block = True
            elif self.language in {"c", "cpp"}:
                match = self._INCLUDE.match(comment_line)
                if match:
                    imported = match.group(1)
            if imported:
                edges.append(
                    EdgeRecord(
                        self.module,
                        imported,
                        "IMPORTS",
                        self.path,
                        line_number,
                        self.file_hash,
                        0.92,
                        provenance + (":mod" if imported_from_rust_mod else ""),
                    )
                )

            for channel in self._GO_CHANNEL_CREATE.findall(code_line) if self.language == "go" else ():
                channel_names.add(channel)
            for channel in self._GO_CHANNEL_PARAM.findall(code_line) if self.language == "go" else ():
                channel_names.add(channel)

            if impl:
                impl_line, target, trait, _ = impl
                target_name = target.split("::")[-1].split("<", 1)[0]
                target_qualified = add_symbol(target_name, "class", impl_line)
                trait_target = (
                    _rust_static_type_target(
                        trait,
                        self.module,
                        declarations,
                        rust_import_bindings,
                        self.rust_module_context,
                    )
                    if trait
                    else None
                )
                if trait:
                    edges.append(
                        EdgeRecord(
                            target_qualified,
                            trait_target or trait,
                            "IMPLEMENTS",
                            self.path,
                            impl_line,
                            self.file_hash,
                            0.86 if trait_target else 0.78,
                            provenance + ":static-trait" if trait_target else provenance,
                        )
                    )
                if "{" in code_line:
                    scopes.append((brace_depth, target_qualified))
                    rust_impl_scopes.append(
                        (brace_depth, target_qualified, trait, trait_target)
                    )

            declaration_code = code_line
            if self.language in {"c", "cpp"}:
                current_code = code_line.strip()
                if c_decl_buffer:
                    c_decl_buffer.append(current_code)
                    combined = " ".join(item for item in c_decl_buffer if item)
                    complete = (
                        "(" in combined
                        and ")" in combined
                        and ("{" in current_code or ";" in current_code or ")" in current_code)
                    )
                    if complete:
                        declaration_code = combined
                        c_decl_buffer.clear()
                    elif ";" in current_code or len(c_decl_buffer) >= 12:
                        c_decl_buffer.clear()
                elif (
                    current_code
                    and "(" not in current_code
                    and ";" not in current_code
                    and "{" not in current_code
                    and self._C_DECL_PREFIX.match(current_code)
                ):
                    c_decl_buffer.append(current_code)
            declaration = self._declaration(declaration_code)
            if declaration and declaration[0] in self._C_CONTROL_NAMES:
                declaration = None
            cpp_test = self._CPP_TEST.match(code_line) if self.language in {"c", "cpp"} else None
            test_scope: str | None = None
            if cpp_test:
                raw_name = "_".join(
                    part.strip() for part in cpp_test.groups() if part and part.strip()
                )
                test_name = raw_name or f"test_at_{line_number}"
                qualified = add_symbol(test_name, "test", line_number)
                declarations[qualified] = "test"
                test_scope = qualified
                declaration = None
            if declaration:
                name, kind = declaration
                rust_impl = (
                    rust_impl_scopes[-1]
                    if self.language == "rust"
                    and rust_impl_scopes
                    and current_scope() == rust_impl_scopes[-1][1]
                    else None
                )
                if (
                    self.language == "rust"
                    and kind == "function"
                    and (
                        rust_impl is not None
                        or declarations.get(current_scope()) == "interface"
                    )
                ):
                    kind = "method"
                is_test = pending_rust_test or _is_test_definition(self.path, name)
                qualified_override = None
                if self.language == "go":
                    receiver_type = self._go_receiver_type(code_line)
                    if receiver_type:
                        receiver_qualified = f"{self.module}.{receiver_type}"
                        if receiver_qualified not in declarations:
                            add_symbol(receiver_type, "class", line_number, receiver_qualified)
                        qualified_override = f"{receiver_qualified}.{name}"
                elif self.language == "rust" and rust_impl is not None:
                    _depth, target_qualified, trait, _trait_target = rust_impl
                    if trait:
                        qualified_override = (
                            f"{target_qualified}.{_rust_type_identity(trait)}.{name}"
                        )
                    else:
                        qualified_override = f"{target_qualified}.{name}"
                elif (
                    self.language == "rust"
                    and kind == "module"
                    and ";" in declaration_code
                ):
                    # An out-of-line module item belongs to the containing
                    # Rust module, not to the physical ``lib.rs``/``mod.rs``
                    # file stem retained by ``self.module``. Inline modules
                    # keep the ordinary scope-based identity.
                    module_base = current_scope()
                    if module_base == self.module:
                        module_base = self.rust_module_context or self.module
                    qualified_override = (
                        f"{module_base}.{name}" if module_base else name
                    )
                qualified = add_symbol(
                    name,
                    "test" if kind in {"function", "method"} and is_test else kind,
                    line_number,
                    qualified_override,
                )
                if self.language == "rust" and rust_impl is not None and rust_impl[2]:
                    edges.append(
                        EdgeRecord(
                            qualified,
                            f"{rust_impl[3] or rust_impl[2]}.{name}",
                            "OVERRIDES",
                            self.path,
                            line_number,
                            self.file_hash,
                            0.82,
                            provenance
                            + (
                                ":trait-impl:static-trait"
                                if rust_impl[3]
                                else ":trait-impl"
                            ),
                        )
                    )
                pending_rust_test = False
                if (
                    self.language == "rust"
                    and kind in {"class", "interface", "module"}
                    and (
                        "{" in declaration_code
                        or not declaration_code.rstrip().endswith(";")
                    )
                ):
                    if "{" in declaration_code:
                        scopes.append((brace_depth, qualified))
                    else:
                        pending_scope = (brace_depth, qualified)
                elif kind in {"function", "method"} and (
                    "{" in declaration_code
                    or not declaration_code.rstrip().endswith(";")
                ):
                    if "{" in declaration_code:
                        scopes.append((brace_depth, qualified))
                    else:
                        pending_scope = (brace_depth, qualified)

            scope = test_scope or current_scope()
            edges.extend(
                self._system_semantic_edges(
                    code_line,
                    line_number,
                    scope,
                    channel_names,
                    provenance,
                )
            )
            call_rows = [(name, args, name.startswith('<receiver>.'), 'go-tree-sitter-calls')
                         for name, args in go_calls.get(line_number, [])] if go_calls is not None else [
                (match.group(1), _split_arguments(match.group(2)),
                 code_line[:match.start(1)].rstrip().endswith((".", "->")), provenance)
                for match in self._CALL.finditer(code_line)
            ]
            if rust_calls is not None:
                syntax = rust_calls.get(line_number, [])
                names = {name for name, _ in syntax}
                # Prefer syntax arguments when both passes see the same call;
                # preserve existing regex-only macro candidates and contracts.
                call_rows = [row for row in call_rows if row[0] not in names]
                call_rows.extend((name, args, name.startswith('<receiver>.'), 'rust-tree-sitter-calls')
                                 for name, args in syntax)
            for callee, arguments, receiver_missing, call_provenance in call_rows:
                if callee in {"if", "for", "while", "switch", "match", "catch", "sizeof", "return"}:
                    continue
                if call_provenance == provenance and declaration and callee == declaration[0]:
                    continue
                # A chained/member call may begin after ')' / ']' or on a new
                # line. The regex then captures only the leaf after the dot.
                # Preserve the unknown receiver instead of binding that leaf
                # to an unrelated same-named declaration in this file.
                resolved = f"<receiver>.{callee}" if receiver_missing and call_provenance == provenance else callee
                rust_target = (
                    _rust_static_call_target(
                        callee,
                        self.module,
                        declarations,
                        rust_import_bindings,
                        self.rust_module_context,
                    )
                    if self.language == "rust" and not receiver_missing
                    else None
                )
                if rust_target is not None:
                    resolved = rust_target
                edge_type = (
                    "TESTS"
                    if _is_test_path(self.path) or declarations.get(scope) == "test"
                    else "CALLS"
                )
                edges.append(
                    EdgeRecord(
                        scope,
                        resolved,
                        edge_type,
                        self.path,
                        line_number,
                        self.file_hash,
                        0.78
                        if rust_target is not None
                        else (0.55 if resolved != callee and not receiver_missing else 0.42),
                        call_provenance + ":static-call" if rust_target is not None else call_provenance,
                    )
                )
                inferred_callee = callee.replace("::", ".")
                for inferred in infer_call_relationships(
                    inferred_callee,
                    arguments,
                    language=self.language,
                ):
                    edges.append(
                        EdgeRecord(
                            scope,
                            inferred.destination,
                            inferred.edge_type,
                            self.path,
                            line_number,
                            self.file_hash,
                            inferred.confidence * 0.82,
                            call_provenance,
                        )
                    )

            brace_depth += code_line.count("{") - code_line.count("}")
            while scopes and brace_depth <= scopes[-1][0]:
                scopes.pop()
            while rust_impl_scopes and brace_depth <= rust_impl_scopes[-1][0]:
                rust_impl_scopes.pop()

        # Resolve forward references only when the leaf name has exactly one
        # declared repository target.  This handles ordinary Go/Rust/C helper
        # calls declared later in a file without guessing through overloads,
        # traits, macros, or dynamic dispatch.
        resolved_edges: list[EdgeRecord] = []
        for edge in edges:
            if edge.edge_type not in {"CALLS", "TESTS"}:
                resolved_edges.append(edge)
                continue
            destination = str(edge.dst_symbol)
            if self.language == "rust" and "::" in destination:
                rust_target = _rust_static_call_target(
                    destination,
                    self.module,
                    declarations,
                    rust_import_bindings,
                    self.rust_module_context,
                )
                if rust_target is not None:
                    resolved_edges.append(
                        EdgeRecord(
                            edge.src_symbol,
                            rust_target,
                            edge.edge_type,
                            edge.file_path,
                            edge.line,
                            edge.file_hash,
                            max(edge.confidence, 0.78),
                            edge.provenance + ":static-call",
                        )
                    )
                    continue
            resolved_edges.append(edge)
            if "." in destination or "::" in destination:
                continue
            # Resolve free calls only along the lexical owner chain, after all
            # declarations are known. Leaf uniqueness alone is not evidence of
            # receiver identity, and declaration order must not choose targets.
            owner = str(edge.src_symbol)
            if declarations.get(owner) in {"function", "method", "test"}:
                owner = owner.rsplit(".", 1)[0]
            target = None
            while owner == self.module or owner.startswith(self.module + "."):
                candidate = f"{owner}.{destination}"
                if declarations.get(candidate) in {"function", "test", "class"}:
                    target = candidate
                    break
                if owner == self.module:
                    break
                owner = owner.rsplit(".", 1)[0]
            if target is None:
                continue
            resolved_edges.append(
                EdgeRecord(
                    edge.src_symbol,
                    target,
                    edge.edge_type,
                    edge.file_path,
                    edge.line,
                    edge.file_hash,
                    max(0.1, min(0.95, edge.confidence - 0.01)),
                    edge.provenance + ":resolved",
                )
            )

        # Go interfaces are satisfied implicitly, so there is no source-level
        # ``implements`` clause for the file-local analyzer to copy. Materialize
        # their method symbols here; the global index rebuild below joins
        # complete same-package method sets without claiming runtime certainty.
        if self.language == "go":
            for (
                interface_name,
                interface_methods,
                _interface_line,
                _interface_complete,
            ) in _go_interface_contracts(self.source):
                interface_qualified = f"{self.module}.{interface_name}"
                if (
                    declarations.get(interface_qualified) != "interface"
                    or not interface_methods
                ):
                    continue
                for method_name, method_line, _signature in interface_methods:
                    method_qualified = f"{interface_qualified}.{method_name}"
                    if method_qualified in declarations:
                        continue
                    symbols.append(
                        SymbolRecord(
                            method_name,
                            method_qualified,
                            "method",
                            self.path,
                            method_line,
                            method_line,
                            self.file_hash,
                            0.78,
                            provenance + ":interface",
                        )
                    )
                    declarations[method_qualified] = "method"

        unique_symbols: list[SymbolRecord] = []
        seen_symbols: set[tuple[str, str, int]] = set()
        for symbol in symbols:
            key = (symbol.qualified_name, symbol.file_path, symbol.start_line)
            if key not in seen_symbols:
                seen_symbols.add(key)
                unique_symbols.append(symbol)
        analyzer = f'{self.language}-regex+tree-sitter-calls' if go_calls is not None or rust_calls is not None else provenance
        return tuple(unique_symbols), tuple(_unique_edges(resolved_edges)), analyzer

    def _system_semantic_edges(
        self,
        line: str,
        line_number: int,
        scope: str,
        channel_names: set[str],
        provenance: str,
    ) -> list[EdgeRecord]:
        """Infer only explicit system-language state and event operations."""
        edges: list[EdgeRecord] = []

        def add(destination: str, edge_type: str, confidence: float) -> None:
            if destination:
                edges.append(
                    EdgeRecord(
                        scope,
                        destination,
                        edge_type,
                        self.path,
                        line_number,
                        self.file_hash,
                        confidence,
                        provenance + ":semantic",
                    )
                )

        if self.language == "go":
            for channel in self._GO_CHANNEL_SEND.findall(line):
                if channel in channel_names or re.search(r"\bchan\b", line):
                    add(channel, "PUBLISHES", 0.78)
            for channel in self._GO_CHANNEL_RECV.findall(line):
                if channel in channel_names or re.search(r"\bchan\b", line):
                    add(channel, "CONSUMES", 0.78)
        if self.language == "rust":
            for receiver, operation in self._RUST_SEND_RECV.findall(line):
                if operation == "send":
                    add(receiver, "PUBLISHES", 0.72)
                else:
                    add(receiver, "CONSUMES", 0.72)

        assignment_spans: list[tuple[int, int]] = []
        for match in self._STATE_ASSIGNMENT.finditer(line):
            target = match.group(1)
            assignment_spans.append(match.span(1))
            if _system_state_name(target):
                add(target, "WRITES_STATE", 0.70)
        # Reads are restricted to clear state-like identifiers and exclude the
        # assignment target itself. This avoids treating every local variable
        # in systems code as a state flow claim.
        for match in self._STATE_MEMBER.finditer(line):
            target = match.group(1)
            if not _system_state_name(target):
                continue
            if any(start <= match.start(1) < end for start, end in assignment_spans):
                continue
            add(target, "READS_STATE", 0.62)
        return _unique_edges(edges)

    def _declaration(self, line: str) -> tuple[str, str] | None:
        if self.language == "rust":
            match = self._RUST_DECL.match(line)
            if not match:
                return None
            kind, name = match.groups()
            return name, {"fn": "function", "struct": "class", "enum": "class", "trait": "interface", "type": "class", "mod": "module"}[kind]
        if self.language == "go":
            match = self._GO_FUNC.match(line)
            if match:
                return match.group(2), "method" if match.group(1) else "function"
            match = self._GO_TYPE.match(line)
            if match:
                return match.group(1), "interface" if match.group(2) == "interface" else "class"
            return None
        match = self._C_DECL.match(line)
        return (match.group(1), "function") if match else None

    def _go_receiver_type(self, line: str) -> str | None:
        if self.language != "go":
            return None
        match = self._GO_FUNC.match(line)
        if not match or not match.group(1):
            return None
        receiver = match.group(1).strip("() ")
        # Accept pointer and generic receiver spellings but only retain the
        # concrete type identifier; interface dispatch remains unresolved.
        receiver_parts = receiver.split()
        if not receiver_parts:
            return None
        receiver = receiver_parts[-1].lstrip("*")
        receiver = receiver.split("[", 1)[0]
        return receiver if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", receiver) else None


def _go_split_top_level(value: str) -> tuple[str, ...] | None:
    """Split Go parameter/result groups without crossing nested delimiters."""

    parts: list[str] = []
    start = 0
    stack: list[str] = []
    matching = {")": "(",
        "]": "[",
        "}": "{",
    }
    for index, character in enumerate(value):
        if character in "([{":
            stack.append(character)
        elif character in ")]}":
            if not stack or stack[-1] != matching[character]:
                return None
            stack.pop()
        elif character == "," and not stack:
            part = value[start:index].strip()
            if not part:
                return None
            parts.append(part)
            start = index + 1
    if stack:
        return None
    tail = value[start:].strip()
    if not tail:
        return tuple(parts)
    parts.append(tail)
    return tuple(parts)


def _go_normalize_parameter(value: str) -> str | None:
    value = re.sub(r"\s+", " ", value.strip())
    value = re.sub(r"\s+`[^`]*`$", "", value).strip()
    if not value:
        return None
    tokens = value.split(" ")
    if len(tokens) == 1:
        return tokens[0]
    # A named parameter/result has an identifier before its type. Keep type
    # constructors (func/map/chan/struct/interface) intact; malformed or
    # ambiguous groups are rejected by the caller instead of guessed.
    first = tokens[0]
    type_prefixes = (
        "*", "&", "[", "...", "~", "<-", "map[", "chan", "<-chan", "chan<-",
        "func(", "interface{", "struct{",
    )
    if first.startswith(type_prefixes) or first in {"func", "interface", "struct"}:
        return " ".join(tokens)
    remainder = " ".join(tokens[1:]).strip()
    return remainder or None


def _go_signature_key(parameters: str, results: str) -> str | None:
    parameter_parts = _go_split_top_level(parameters)
    if parameter_parts is None:
        return None
    normalized_parameters = _go_expand_named_groups(parameter_parts)
    if normalized_parameters is None:
        return None

    result_text = re.sub(r"//.*$", "", results).strip().rstrip("}").strip()
    if not result_text:
        normalized_results: list[str] = []
    elif result_text.startswith("(") and result_text.endswith(")"):
        result_parts = _go_split_top_level(result_text[1:-1])
        if result_parts is None:
            return None
        normalized_results = _go_expand_named_groups(result_parts)
        if normalized_results is None:
            return None
    else:
        normalized = _go_normalize_parameter(result_text)
        if normalized is None:
            return None
        normalized_results = [normalized]
    return "(" + ",".join(normalized_parameters) + ")->(" + ",".join(normalized_results) + ")"


def _go_expand_named_groups(parts: tuple[str, ...]) -> list[str] | None:
    """Normalize Go parameter groups, including comma-separated names.

    ``key, pin string`` is split lexically as ``key`` / ``pin string`` by the
    top-level comma parser.  Both names have type ``string``; preserving only
    the type makes interface and implementation signatures comparable.
    """

    named_pattern = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s+(.+)$", re.S)
    type_constructors = {"chan", "func", "interface", "struct", "map"}

    def named(part: str) -> re.Match[str] | None:
        match = named_pattern.fullmatch(part.strip())
        return match if match and match.group(1) not in type_constructors else None

    # Go lists have either named groups or unnamed types. Looking ahead one
    # comma loses the first name in ``a, b, c int``; select the mode once.
    named_mode = any(named(part) is not None for part in parts)
    normalized: list[str] = []
    pending = 0
    for part in parts:
        raw = part.strip()
        match = named(raw)
        if named_mode and match is None:
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", raw):
                return None
            pending += 1
            continue
        value = match.group(2).strip() if match else _go_normalize_parameter(raw)
        if not value:
            return None
        normalized.extend([value] * (pending + 1))
        pending = 0
    return None if pending else normalized


def _go_matching_delimiter(value: str, opening: int) -> int | None:
    if opening < 0 or opening >= len(value) or value[opening] != "(":
        return None
    depth = 0
    for index in range(opening, len(value)):
        character = value[index]
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
            if depth == 0:
                return index
    return None


def _go_interface_contracts(
    source: str,
) -> tuple[
    tuple[str, tuple[tuple[str, int, str | None], ...], int, bool], ...
]:
    """Return conservative method declarations from Go interface blocks.

    Go interfaces are structural and therefore do not expose an explicit
    implementation edge. This helper records only ordinary named methods in a
    balanced ``type ... interface { ... }`` block. Embedded interfaces,
    generic constraints, and malformed syntax remain unresolved.
    """

    lines = source.splitlines()
    masked_lines: list[str] = []
    in_block_comment = False
    raw_end: str | None = None
    quote_state: str | None = None
    for line in lines:
        masked, in_block_comment, raw_end, quote_state = _mask_system_non_code(
            line,
            in_block_comment,
            "go",
            raw_end=raw_end,
            quote_state=quote_state,
        )
        masked_lines.append(masked)
    masked_source = "\n".join(masked_lines)
    declaration_pattern = re.compile(
        r"(?m)^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)\s+interface\s*\{"
    )
    method_pattern = re.compile(
        r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]*)\s*\([^{}\n]*\)"
    )
    results: list[
        tuple[str, tuple[tuple[str, int, str | None], ...], int, bool]
    ] = []
    for declaration in declaration_pattern.finditer(masked_source):
        open_brace = masked_source.find("{", declaration.start(), declaration.end())
        if open_brace < 0:
            continue
        depth = 0
        close_brace: int | None = None
        for position in range(open_brace, len(masked_source)):
            character = masked_source[position]
            if character == "{":
                depth += 1
            elif character == "}":
                depth -= 1
                if depth == 0:
                    close_brace = position
                    break
        if close_brace is None:
            continue
        body_start = open_brace + 1
        body = masked_source[body_start:close_brace]
        methods: list[tuple[str, int, str | None]] = []
        seen_methods: set[str] = set()
        complete = True
        for method in method_pattern.finditer(body):
            name = method.group(1)
            if name in {"type", "interface", "func"} or name in seen_methods:
                continue
            seen_methods.add(name)
            line = masked_source[: body_start + method.start(1)].count("\n") + 1
            opening = body.find("(", method.start(1))
            closing = _go_matching_delimiter(body, opening)
            if closing is None:
                complete = False
                signature = None
            else:
                line_end = body.find("\n", closing)
                if line_end < 0:
                    line_end = len(body)
                signature = _go_signature_key(
                    body[opening + 1 : closing], body[closing + 1 : line_end]
                )
                if signature is None:
                    complete = False
            methods.append((name, line, signature))
        # Embedded interfaces, type sets, and other non-method declarations
        # are intentionally not treated as a complete contract.
        for raw_line in body.splitlines():
            candidate = raw_line.strip().strip("}").strip()
            if not candidate:
                continue
            if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*\(", candidate):
                complete = False
                break
        declaration_line = masked_source[: declaration.start(1)].count("\n") + 1
        results.append((declaration.group(1), tuple(methods), declaration_line, complete))
    return tuple(results)


def _go_method_contracts(
    source: str, module: str
) -> tuple[tuple[str, str, str, bool], ...]:
    """Return signature evidence for ordinary Go receiver methods only."""

    records: list[tuple[str, str, str, bool]] = []
    lines = source.splitlines()
    block_comment = False
    raw_end: str | None = None
    quote_state: str | None = None
    for line in lines:
        masked, block_comment, raw_end, quote_state = _mask_system_non_code(
            line,
            block_comment,
            "go",
            raw_end=raw_end,
            quote_state=quote_state,
        )
        match = SystemsAnalyzer._GO_FUNC.match(masked)
        if not match or not match.group(1):
            continue
        opening = masked.find("(", match.start(2))
        closing = _go_matching_delimiter(masked, opening)
        if closing is None:
            continue
        results = masked[closing + 1 :]
        if "{" in results:
            results = results.split("{", 1)[0]
        signature = _go_signature_key(masked[opening + 1 : closing], results)
        if signature is None:
            continue
        receiver = match.group(1).strip("() ")
        receiver_parts = receiver.split()
        if not receiver_parts:
            continue
        receiver_token = receiver_parts[-1]
        pointer_receiver = receiver_token.startswith("*")
        receiver_type = receiver_token.lstrip("*").split("[", 1)[0]
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", receiver_type):
            continue
        records.append(
            (
                f"{module}.{receiver_type}",
                match.group(2),
                signature,
                pointer_receiver,
            )
        )
    return tuple(records)




class HeuristicAnalyzer:
    DEFINITION_PATTERNS = (
        ("class", re.compile(r"\b(?:class|interface)\s+([A-Za-z_$][\w$]*)")),
        ("function", re.compile(r"\bfunction\s+([A-Za-z_$][\w$]*)\s*\(")),
        ("function", re.compile(r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=.*=>")),
    )
    # This is intentionally narrower than a JavaScript grammar. It recognizes
    # ordinary class/object methods while excluding control-flow statements;
    # unresolved syntax is left for the strict understanding layer.
    METHOD_PATTERN = re.compile(
        r"(?:^|[;{}])\s*"
        # NestJS commonly places a method decorator and its declaration on
        # the same line, for example ``@Post('confirm') confirm() { ... }``.
        # Keep the decorator grammar deliberately small: a decorator name
        # with an optional parenthesized, brace-free argument list. More
        # complex decorator syntax remains unresolved instead of being
        # mistaken for a method declaration.
        r"(?:(?:@[A-Za-z_$][\w$]*(?:\s*\([^{}\n]*\))?)\s*)*"
        r"(?:(?:public|private|protected|static|abstract|async|get|set)\s+)*"
        r"([A-Za-z_$][\w$]*)\s*\([^)]*\)\s*\{"
    )
    CONTROL_METHOD_NAMES = frozenset(
        {"if", "for", "while", "switch", "catch", "with", "do"}
    )
    CLASS_HEADER_PATTERN = re.compile(
        r"\b(class|interface)\s+([A-Za-z_$][\w$]*)\s*(?P<tail>[^\{]*)\{?"
    )
    IMPORT_PATTERN = re.compile(
        r"\b(?:from\s+['\"]([^'\"]+)['\"]|import\s+.*?from\s+['\"]([^'\"]+)['\"]|require\(['\"]([^'\"]+)['\"]\))"
    )
    CALL_PATTERN = re.compile(
        # Permit a chained method after an earlier call (``fetch().then``),
        # while still preventing matches from starting inside an identifier.
        r"(?<![\w$])([A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*)\s*(?=\()"
    )
    NON_CALL_KEYWORDS = CONTROL_METHOD_NAMES | frozenset(
        {"await", "async", "typeof", "void", "delete", "return", "throw", "yield",
         "function", "import", "super", "finally", "default"}
    )
    CONFIG_PATTERN = re.compile(
        r"\b(process\.env\.[A-Za-z_$][\w$]*|import\.meta\.env\.[A-Za-z_$][\w$]*|(?:config|settings)\.[A-Za-z_$][\w$]*)"
    )

    _POLYGLOT_DEFINITION_PATTERNS = {
        "ruby": (
            ("class", re.compile(r"^\s*class\s+([A-Za-z_][\w:]*)")),
            ("module", re.compile(r"^\s*module\s+([A-Za-z_][\w:]*)")),
            ("function", re.compile(r"^\s*def\s+([A-Za-z_][\w!?=]*)")),
        ),
        "php": (
            ("class", re.compile(r"\b(?:class|interface|trait|enum)\s+([A-Za-z_][\w]*)\b")),
            ("function", re.compile(r"\bfunction\s+&?\s*([A-Za-z_][\w]*)\s*\(")),
        ),
        "kotlin": (
            ("class", re.compile(r"\b(?:class|interface|object|data\s+class|enum\s+class)\s+([A-Za-z_][\w]*)")),
            ("function", re.compile(r"\bfun\s+([A-Za-z_][\w]*)\s*\(")),
        ),
        "swift": (
            ("class", re.compile(r"\b(?:class|struct|protocol|enum|actor)\s+([A-Za-z_][\w]*)")),
            ("function", re.compile(r"\bfunc\s+([A-Za-z_][\w]*)\s*\(")),
        ),
        "scala": (
            ("class", re.compile(r"\b(?:class|trait|object|enum)\s+([A-Za-z_][\w]*)")),
            ("function", re.compile(r"\bdef\s+([A-Za-z_][\w]*)\s*(?:\[[^\]]*\])?\s*\(")),
        ),
        "dart": (
            ("class", re.compile(r"\b(?:class|mixin|extension|enum)\s+([A-Za-z_][\w]*)")),
            ("function", re.compile(r"\b(?:Future(?:<[^>]+>)?|Stream(?:<[^>]+>)?|void|[A-Za-z_][\w<>?]*)\s+([A-Za-z_][\w]*)\s*\(")),
        ),
        "lua": (
            ("function", re.compile(r"^\s*(?:local\s+)?function\s+([A-Za-z_][\w.:]*)\s*\(")),
        ),
        "shell": (
            ("function", re.compile(r"^\s*(?:function\s+)?([A-Za-z_][\w-]*)\s*(?:\(\))?\s*\{")),
        ),
        "sql": (
            ("function", re.compile(r"\bCREATE\s+(?:OR\s+REPLACE\s+)?(?:FUNCTION|PROCEDURE|TRIGGER|VIEW)\s+([A-Za-z_][\w.$]*)", re.IGNORECASE)),
        ),
        "elixir": (
            ("module", re.compile(r"\bdefmodule\s+([A-Za-z_][\w.]*)")),
            ("function", re.compile(r"\bdefp?\s+([A-Za-z_][\w!?]*)")),
        ),
        "erlang": (
            ("module", re.compile(r"^-module\s*\(\s*([A-Za-z_][\w@]*)\s*\)")),
            ("function", re.compile(r"^\s*([a-z][\w@]*)\s*\([^)]*\)\s*->")),
        ),
        "julia": (
            ("function", re.compile(r"\bfunction\s+([A-Za-z_][\w!?]*)")),
        ),
        "r": (
            ("function", re.compile(r"^\s*([A-Za-z.][\w.]*)\s*<-\s*function\s*\(")),
        ),
        "perl": (
            ("function", re.compile(r"\bsub\s+([A-Za-z_][\w]*)")),
        ),
        "groovy": (
            ("class", re.compile(r"\b(?:class|interface|trait|enum)\s+([A-Za-z_][\w]*)")),
            ("function", re.compile(r"\bdef\s+([A-Za-z_][\w]*)\s*\(")),
        ),
        "fsharp": (
            ("class", re.compile(r"\btype\s+([A-Za-z_][\w]*)")),
            ("function", re.compile(r"^\s*let\s+(?:rec\s+)?([A-Za-z_][\w']*)")),
        ),
        "visual-basic": (
            ("class", re.compile(r"\b(?:Class|Module|Interface|Structure)\s+([A-Za-z_][\w]*)", re.IGNORECASE)),
            ("function", re.compile(r"\b(?:Function|Sub|Property)\s+([A-Za-z_][\w]*)", re.IGNORECASE)),
        ),
        "pascal": (
            ("class", re.compile(r"\b(?:type\s+)?([A-Za-z_][\w]*)\s*=\s*class\b", re.IGNORECASE)),
            ("function", re.compile(r"\b(?:function|procedure)\s+([A-Za-z_][\w]*)", re.IGNORECASE)),
        ),
        "objective-c": (
            ("class", re.compile(r"@interface\s+([A-Za-z_][\w]*)")),
            ("function", re.compile(r"[-+]\s*\([^)]*\)\s*([A-Za-z_][\w:]*)")),
        ),
        "objective-cpp": (
            ("class", re.compile(r"@interface\s+([A-Za-z_][\w]*)")),
            ("function", re.compile(r"[-+]\s*\([^)]*\)\s*([A-Za-z_][\w:]*)")),
        ),
        "java": (
            ("class", re.compile(r"\b(?:class|interface|enum|record)\s+([A-Za-z_][\w]*)")),
            ("function", re.compile(
                r"\b(?:void|boolean|byte|char|short|int|long|float|double|[A-Z][\w]*(?:<[^>{};]+>)?)\s+"
                r"([A-Za-z_][\w]*)\s*\([^;{}]*\)"
            )),
        ),
        "csharp": (
            ("class", re.compile(r"\b(?:class|interface|struct|record|enum)\s+([A-Za-z_][\w]*)")),
            ("function", re.compile(
                r"\b(?:void|bool|byte|char|short|int|long|float|double|decimal|string|[A-Z][\w]*(?:<[^>{};]+>)?)\s+"
                r"([A-Za-z_][\w]*)\s*\([^;{}]*\)"
            )),
        ),
    }
    _POLYGLOT_IMPORT_PATTERNS = {
        "ruby": re.compile(
            r"^\s*(?:require|require_relative)\s*\(?\s*['\"]([^'\"]+)['\"]"
        ),
        "php": re.compile(
            r"^\s*(?:use|require|require_once|include|include_once)\b\s*"
            r"['\"]?([^'\";]+)"
        ),
        "kotlin": re.compile(r"^\s*import\s+([A-Za-z_][\w.]*)"),
        "swift": re.compile(r"^\s*import\s+([A-Za-z_][\w.]*)"),
        "scala": re.compile(r"^\s*import\s+([A-Za-z_][\w.]*)"),
        "dart": re.compile(r"^\s*import\s+['\"]([^'\"]+)['\"]"),
        "lua": re.compile(
            r"\brequire\s*\(\s*['\"]([^'\"]+)['\"]\s*\)"
        ),
        "shell": re.compile(r"^\s*(?:source|\.)\s+([^\s;]+)"),
        "elixir": re.compile(r"^\s*(?:alias|import|require)\s+([A-Z][\w.]*)"),
        "erlang": re.compile(
            r"^\s*-include(?:_lib)?\s*\(\s*['\"]([^'\"]+)['\"]"
        ),
    }

    def __init__(
        self,
        path: str,
        source: str,
        file_hash: str,
        language: str,
        *,
        external_http_client_prefixes: dict[str, str] | None = None,
        external_return_bindings: dict[str, dict[str, str]] | None = None,
    ) -> None:
        self.path = path
        self.source = source
        self.file_hash = file_hash
        self.language = language
        self.external_http_client_prefixes = dict(
            external_http_client_prefixes or {}
        )
        self.external_return_bindings = external_return_bindings or {}

    def definition_patterns(self) -> tuple[tuple[str, re.Pattern[str]], ...]:
        """Return syntax patterns appropriate for this language family."""

        # A language-specific pattern set is authoritative for the bounded
        # fallback. Appending JavaScript patterns here used to create duplicate
        # symbols (for example Ruby ``class Foo`` matched both sets) and could
        # manufacture a CALLS edge from a declaration line. Unknown/legacy
        # languages continue to use the original conservative patterns.
        return self._patterns_for_language(self.language)

    @classmethod
    def _patterns_for_language(
        cls, language: str
    ) -> tuple[tuple[str, re.Pattern[str]], ...]:
        extra = cls._POLYGLOT_DEFINITION_PATTERNS.get(language, ())
        return extra or cls.DEFINITION_PATTERNS

    def analyze(self) -> tuple[tuple[SymbolRecord, ...], tuple[EdgeRecord, ...], str]:
        module = javascript_module_name(self.path)
        provenance = f"{self.language}-regex"
        line_count = max(1, len(self.source.splitlines()))
        symbols: list[SymbolRecord] = [
            SymbolRecord(
                Path(self.path).stem,
                module,
                "module",
                self.path,
                1,
                line_count,
                self.file_hash,
                0.5,
                provenance,
            )
        ]
        edges: list[EdgeRecord] = []
        vue = vue_source(self.source) if self.language == "vue" else None
        analysis_source = vue.script_code if vue is not None else self.source
        lines = analysis_source.splitlines()
        call_code_source = _mask_javascript_non_code(analysis_source)
        call_code_lines = call_code_source.splitlines()
        argument_source = _mask_javascript_non_code(analysis_source, mask_strings=False)
        argument_ends = _javascript_fallback_group_ends(call_code_source)
        line_offsets: list[int] = []
        source_offset = 0
        for source_line in self.source.splitlines(keepends=True):
            line_offsets.append(source_offset)
            source_offset += len(source_line)
        reference_targets = javascript_import_targets(self.path, analysis_source)
        reference_names: set[str] = set(reference_targets)
        definition_patterns = self.definition_patterns()
        for line in lines:
            for _kind, pattern in definition_patterns:
                match = pattern.search(line)
                if match:
                    reference_names.add(match.group(1))
            method_match = _heuristic_method_match(line)
            if method_match:
                reference_names.add(method_match.group(1))
        line_scopes = _heuristic_language_line_scopes(
            lines, module, self.language
        )
        # Keep exact class prefixes available for resolving instance callback
        # references such as ``bus.on('paid', this.onPaid)``.  A class name
        # alone is insufficient evidence when unrelated modules define the
        # same method, so only declarations in this file are eligible.
        class_scopes = frozenset(
            f"{module}.{match.group(2)}"
            for match in self.CLASS_HEADER_PATTERN.finditer(call_code_source)
        )
        # The grammar-free path needs a small amount of lexical data to
        # follow the common composable pattern:
        # ``const { submit: confirm } = usePayment()`` followed by
        # ``confirm()``.  Keep these bindings scoped to the containing
        # function/module; a same-named property in another composable must
        # never become a global name-based guess.
        javascript_bindings = _javascript_fallback_reference_bindings(
            lines,
            line_scopes=line_scopes,
            module=module,
            reference_targets=reference_targets,
            external_return_bindings=self.external_return_bindings,
        )
        dom_event_bindings = _javascript_fallback_dom_event_bindings(
            analysis_source,
            analysis_source,
            module=module,
            line_scopes=line_scopes,
        )
        analysis_line_offsets: list[int] = []
        analysis_offset = 0
        for analysis_line in analysis_source.splitlines(keepends=True):
            analysis_line_offsets.append(analysis_offset)
            analysis_offset += len(analysis_line)

        def append_reference_edge(
            source: str,
            target: str,
            edge_type: str,
            line_number: int,
            confidence: float,
            *,
            resolve_imports: bool = False,
            binding_scope: str | None = None,
        ) -> None:
            resolved_member = _javascript_class_member_target(
                target, source, module, class_scopes
            )
            if resolved_member:
                target = resolved_member
            edge = EdgeRecord(
                source, target, edge_type, self.path, line_number,
                self.file_hash, confidence, provenance,
            )
            edges.extend(bound_reference_edges(
                edge,
                javascript_bindings.get(binding_scope or source, {}),
                unbound_destination=(
                    _resolve_javascript_call_target(target, reference_targets)
                    if resolve_imports else None
                ),
            ))

        exception_observations = _javascript_fallback_exception_observations(
            call_code_source, argument_ends
        )
        exceptions_by_line: dict[int, list[tuple[str, str]]] = {}
        for exception_offset, exception, edge_type in exception_observations:
            exception_line = bisect_right(line_offsets, exception_offset)
            exceptions_by_line.setdefault(exception_line, []).append((exception, edge_type))
        # Keep framework state bindings available to the line-oriented fallback
        # parser.  Without a grammar, names such as ``orderPhase`` are not
        # recognizable from their spelling alone, but their useState/ref
        # declaration is strong local evidence that later reads are state flow.
        state_bindings = _javascript_fallback_state_bindings(
            lines, line_scopes=line_scopes, module=module
        )
        block_shadowing = _javascript_fallback_block_shadowing(
            lines, line_scopes=line_scopes, state_bindings=state_bindings
        )

        def block_markers_at(line_number: int, column: int) -> tuple[str, ...]:
            return tuple(
                marker
                for start, end, markers in block_shadowing.get(line_number, ())
                if start <= column < end
                for marker in markers
            )
        http_client_prefixes = dict(self.external_http_client_prefixes)
        http_client_prefixes.update(javascript_http_client_prefixes(self.source))
        http_client_aliases = javascript_http_client_aliases(
            self.source, http_client_prefixes
        )
        http_client_prefixes.update(http_client_aliases)
        http_method_aliases = javascript_http_method_aliases(
            self.source, http_client_prefixes
        )
        jsx_events_by_line: dict[int, tuple[str, ...]] = {}
        jsx_unresolved_by_line: dict[int, tuple[str, ...]] = {}
        vue_events_by_line: dict[int, tuple[str, ...]] = {}
        vue_unresolved_by_line: dict[int, tuple[str, ...]] = {}
        if self.language == "vue":
            event_targets: dict[int, list[str]] = {}
            unresolved_targets: dict[int, list[str]] = {}
            observations = [
                (item.attribute_line, item.event_attribute, item.expression, True, item.shadowed)
                for item in vue.expressions if item.event_attribute
            ]
            observations.extend((line, attribute, expression, False, frozenset({"*"}))
                                for line, attribute, expression, complete in _vue_fallback_event_observations(self.source)
                                if not complete)
            for event_line, attribute, expression, complete, shadowed in observations:
                targets = template_event_targets(expression, shadowed) if complete else ()
                if targets:
                    event_targets.setdefault(event_line, []).extend(targets)
                else:
                    reason = "dynamic" if complete else "unclosed"
                    unresolved_targets.setdefault(event_line, []).append(
                        f"event:{Path(self.path).as_posix()}:{event_line}:{attribute}:{reason}"
                    )
            vue_events_by_line = {
                event_line: tuple(dict.fromkeys(targets))
                for event_line, targets in event_targets.items()
            }
            vue_unresolved_by_line = {
                event_line: tuple(dict.fromkeys(targets))
                for event_line, targets in unresolved_targets.items()
            }
        if self.language in {"javascript", "typescript"}:
            event_targets: dict[int, list[str]] = {}
            unresolved_targets: dict[int, list[str]] = {}
            for event_line, attribute, expression, complete in (
                _jsx_fallback_event_observations(self.source)
            ):
                targets = _explicit_event_call_targets(expression) if complete else ()
                if targets:
                    event_targets.setdefault(event_line, []).extend(targets)
                else:
                    state = "complete" if complete else "unclosed"
                    unresolved_targets.setdefault(event_line, []).append(
                        f"event:{Path(self.path).as_posix()}:{event_line}:{attribute}:{state}"
                    )
            jsx_events_by_line = {
                event_line: tuple(dict.fromkeys(targets))
                for event_line, targets in event_targets.items()
            }
            jsx_unresolved_by_line = {
                event_line: tuple(dict.fromkeys(targets))
                for event_line, targets in unresolved_targets.items()
            }
        for route, handler, line_number in _javascript_decorator_routes(
            lines, module, line_scopes
        ):
            symbols.append(
                SymbolRecord(
                    route,
                    route,
                    "api_route",
                    self.path,
                    line_number,
                    line_number,
                    self.file_hash,
                    0.66,
                    provenance,
                )
            )
            edges.append(
                EdgeRecord(
                    route,
                    handler,
                    "ROUTES_TO",
                    self.path,
                    line_number,
                    self.file_hash,
                    0.63,
                    provenance,
                )
            )
        for line_number, line in enumerate(lines, 1):
            base_scope = line_scopes.get(line_number, module)
            scope = base_scope
            # The line-oriented fallback normally assigns a class declaration
            # line to the class scope.  A compact TypeScript declaration can
            # also put its only method on that same line, however:
            # ``export class PaymentService { confirm() { ... } }``.  Calls
            # and semantic edges on that line belong to the method, while the
            # class symbol itself remains indexed separately.  Promote only
            # an unambiguous single inline method; multiple methods stay at
            # the conservative class scope because regex parsing cannot split
            # their bodies reliably.
            scope = _heuristic_inline_method_scope(line, base_scope, module)
            declaration_spans = _heuristic_declaration_name_spans(line, self.language)
            # Vue files use the same conservative fallback parser when the
            # optional Vue/JavaScript grammars are unavailable. Preserve the
            # user-visible entry point from a template event to its script
            # handler so a task slice does not start after the UI boundary.
            if self.language == "vue":
                for event in vue_events_by_line.get(line_number, ()):
                    append_reference_edge(module, event, "BINDS_EVENT", line_number, 0.72)
                for unresolved in vue_unresolved_by_line.get(line_number, ()):
                    edges.append(
                        EdgeRecord(
                            module,
                            unresolved,
                            "UNRESOLVED_EVENT",
                            self.path,
                            line_number,
                            self.file_hash,
                            0.95,
                            f"{provenance}:dynamic-event",
                        )
                    )
            if self.language in {"javascript", "typescript"}:
                for event in jsx_events_by_line.get(line_number, ()):
                    append_reference_edge(
                        scope,
                        event,
                        "BINDS_EVENT",
                        line_number,
                        0.62,
                        resolve_imports=True,
                    )
                for unresolved in jsx_unresolved_by_line.get(line_number, ()):
                    edges.append(
                        EdgeRecord(
                            scope,
                            unresolved,
                            "UNRESOLVED_EVENT",
                            self.path,
                            line_number,
                            self.file_hash,
                            0.95,
                            f"{provenance}:dynamic-event",
                        )
                    )
            for kind, pattern in definition_patterns:
                match = pattern.search(line)
                if match:
                    name = match.group(1)
                    symbol_kind = (
                        "interface"
                        if kind == "class" and re.search(r"\binterface\b", line)
                        else ("test" if _is_test_definition(self.path, name) else kind)
                    )
                    symbols.append(
                        SymbolRecord(
                            name, base_scope, symbol_kind, self.path, line_number, line_number,
                            self.file_hash, 0.55, provenance,
                        )
                    )
                    if kind == "class":
                        class_match = self.CLASS_HEADER_PATTERN.search(line)
                        if class_match:
                            class_name = class_match.group(2)
                            class_symbol = (
                                base_scope
                                if base_scope.rsplit(".", 1)[-1] == class_name
                                else f"{module}.{class_name}"
                            )
                            for base, relation in _javascript_class_bases(
                                line, reference_targets
                            ):
                                edges.append(
                                    EdgeRecord(
                                        class_symbol,
                                        base,
                                        relation,
                                        self.path,
                                        line_number,
                                        self.file_hash,
                                        0.55,
                                        provenance,
                                    )
                                )
            method_match = _heuristic_method_match(line)
            if method_match:
                name = method_match.group(1)
                qualified = (
                    scope
                    if scope.rsplit(".", 1)[-1] == name
                    else f"{scope}.{name}"
                )
                symbols.append(
                    SymbolRecord(
                        name,
                        qualified,
                        "method",
                        self.path,
                        line_number,
                        line_number,
                        self.file_hash,
                        0.5,
                        provenance,
                    )
                )
            import_match = self.IMPORT_PATTERN.search(line)
            if import_match:
                destination = javascript_module_target(
                    self.path,
                    next(group for group in import_match.groups() if group),
                )
                if not destination:
                    continue
                edges.append(
                    EdgeRecord(
                        module, destination, "IMPORTS", self.path, line_number, self.file_hash,
                        0.6, provenance,
                    )
                )
            polyglot_import = self._POLYGLOT_IMPORT_PATTERNS.get(self.language)
            if polyglot_import is not None:
                polyglot_match = polyglot_import.search(line)
                if polyglot_match:
                    destination = _polyglot_import_target(
                        self.path, polyglot_match.group(1), self.language
                    )
                    if destination:
                        edges.append(
                            EdgeRecord(
                                module,
                                destination,
                                "IMPORTS",
                                self.path,
                                line_number,
                                self.file_hash,
                                0.52,
                                provenance,
                            )
                        )
            for state, edge_type in _javascript_fallback_state_accesses(
                line,
                state_bindings=state_bindings.get(scope, ()),
                shadow_markers_at=lambda column: block_markers_at(line_number, column),
            ):
                edges.append(
                    EdgeRecord(
                        scope,
                        state,
                        edge_type,
                        self.path,
                        line_number,
                        self.file_hash,
                        0.57 if edge_type == "WRITES_STATE" else 0.52,
                        provenance,
                    )
                )
            call_code = call_code_lines[line_number - 1]
            call_offset = 0
            if line.lstrip().startswith("@"):
                # A decorator-only line must not produce calls from its
                # metadata. When the decorator and method share a line, scan
                # only the method body so calls such as
                # ``this.paymentService.confirm()`` are retained.
                decorated_method = _heuristic_method_match(line)
                if decorated_method:
                    # ``METHOD_PATTERN`` includes the opening brace in its
                    # match, so start immediately after that brace.
                    body_start = decorated_method.end() - 1
                    if body_start >= 0:
                        call_offset = body_start + 1
                        call_code = call_code[call_offset:]
                    else:
                        call_code = ""
                else:
                    call_code = ""
            call_matches = self.CALL_PATTERN.finditer(call_code)
            for match in call_matches:
                callee = match.group(1)
                absolute_start = match.start(1) + call_offset
                absolute_end = match.end(1) + call_offset
                preceding = call_code_lines[line_number - 1][:absolute_start].rstrip()
                if (
                    (callee in self.NON_CALL_KEYWORDS and not preceding.endswith("."))
                    or (absolute_start, absolute_end) in declaration_spans
                ):
                    continue
                argument_text = _javascript_fallback_call_arguments(
                    argument_source,
                    line_offsets[line_number - 1] + absolute_end,
                    argument_ends,
                )
                if argument_text is None:
                    continue
                arguments = _split_arguments(argument_text)
                is_bound_reference = callee.split(".", 1)[0] in javascript_bindings.get(scope, {})
                initializer_reference = bool(
                    re.search(
                        r"\b(?:const|let|var)\s*\{[^{}]*\}\s*=\s*$",
                        call_code_lines[line_number - 1][:absolute_start],
                    )
                )
                edges.append(
                    EdgeRecord(
                        scope, callee, "CALLS", self.path, line_number,
                        self.file_hash, 0.4,
                        f"{provenance}:destructured-reference"
                        if is_bound_reference or initializer_reference else provenance,
                    )
                )
                resolved_callee = _resolve_javascript_call_target(
                    callee,
                    reference_targets,
                    bindings=javascript_bindings.get(scope, {}),
                )
                class_member_callee = _javascript_class_member_target(
                    callee, scope, module, class_scopes
                )
                if resolved_callee is None and class_member_callee:
                    resolved_callee = class_member_callee
                if resolved_callee and resolved_callee != callee:
                    resolved_provenance = (
                        f"{provenance}:destructured-binding:{callee}"
                        if is_bound_reference
                        else provenance
                    )
                    edges.append(
                        EdgeRecord(
                            scope,
                            resolved_callee,
                            "CALLS",
                            self.path,
                            line_number,
                            self.file_hash,
                            0.39,
                            resolved_provenance,
                        )
                    )
                    if _is_test_path(self.path):
                        edges.append(
                            EdgeRecord(
                                scope,
                                resolved_callee,
                                "TESTS",
                                self.path,
                                line_number,
                                self.file_hash,
                                0.38,
                                resolved_provenance,
                            )
                        )
                elif _is_test_path(self.path):
                    edges.append(
                        EdgeRecord(
                            scope,
                            callee,
                            "TESTS",
                            self.path,
                            line_number,
                            self.file_hash,
                            0.38,
                            f"{provenance}:destructured-reference"
                            if is_bound_reference else provenance,
                        )
                    )
                event = _javascript_fallback_event_name(
                    arguments[0] if arguments else ""
                )
                method = callee.rsplit(".", 1)[-1]
                normalized_method = method.replace("_", "").casefold()
                dom_constructor = re.match(
                    r"^new\s+([A-Za-z_$][\w$]*)\s*\(",
                    arguments[0].strip(),
                ) if arguments else None
                if normalized_method == "dispatchevent":
                    if dom_constructor is not None and dom_constructor.group(1) in _DOM_EVENT_CONSTRUCTORS:
                        pass
                    else:
                        variable = re.fullmatch(r"[A-Za-z_$][\w$]*", arguments[0].strip()) if arguments else None
                        event = dom_event_bindings.get(
                            (
                                scope,
                                variable.group(0),
                                line_number,
                                analysis_line_offsets[line_number - 1] + absolute_start,
                            )
                            if variable else None,
                            "",
                        )
                if event and normalized_method in _NORMALIZED_PUBLISH_METHODS:
                    edges.append(
                        EdgeRecord(
                            scope,
                            event,
                            "PUBLISHES",
                            self.path,
                            line_number,
                            self.file_hash,
                            0.57,
                            provenance,
                        )
                    )
                if event and normalized_method in {
                    "addeventlistener", "addlistener", "consume", "listen", "on",
                    "registerhandler", "subscribe",
                }:
                    edges.append(
                        EdgeRecord(
                            scope,
                            event,
                            "CONSUMES",
                            self.path,
                            line_number,
                            self.file_hash,
                            0.57,
                            provenance,
                        )
                    )
                    for argument_index in _JAVASCRIPT_EVENT_HANDLER_ARGUMENTS.get(
                        normalized_method, ()
                    ):
                        if argument_index >= len(arguments):
                            continue
                        callback = _javascript_static_callback_target(
                            arguments[argument_index]
                        )
                        if not callback:
                            continue
                        append_reference_edge(
                            scope, callback, "ASYNC_CALLS", line_number, 0.68,
                            resolve_imports=True,
                        )
                # A framework declaration gives an exact updater -> state
                # association (including names such as ``applyPhase`` and
                # ``setDelivery``).  Do not let the older ``setXxx`` naming
                # heuristic add a competing, incorrect endpoint.
                exact_updater = _javascript_fallback_updater_state(
                    method,
                    state_bindings=(
                        *state_bindings.get(scope, ()),
                        *block_markers_at(line_number, match.start()),
                    ),
                )
                updater_blocked = (
                    f"__myagent_block_shadowed_updater:{callee}" in (
                        *state_bindings.get(scope, ()),
                        *block_markers_at(line_number, match.start()),
                    )
                    or f"__myagent_shadowed_updater:{callee}" in state_bindings.get(scope, ())
                )
                setter_state = "" if exact_updater or updater_blocked else _javascript_setter_state(method)
                if setter_state:
                    edges.append(
                        EdgeRecord(
                            scope,
                            setter_state,
                            "WRITES_STATE",
                            self.path,
                            line_number,
                            self.file_hash,
                            0.61,
                            provenance,
                        )
                    )
                if _javascript_call_is_awaited(line, match.start()):
                    edges.append(
                        EdgeRecord(
                            scope,
                            resolved_callee or callee,
                            "ASYNC_CALLS",
                            self.path,
                            line_number,
                            self.file_hash,
                            0.72,
                            (
                                f"{provenance}:destructured-binding:{callee}"
                                if is_bound_reference and resolved_callee
                                else f"{provenance}:destructured-reference"
                                if is_bound_reference
                                else provenance
                            ),
                        )
                    )
                if method in {"then", "catch", "finally"} and (
                    "." in callee or preceding.endswith(".")
                ):
                    for continuation in _javascript_promise_continuations(arguments, method):
                        append_reference_edge(
                            scope, continuation, "ASYNC_CALLS", line_number, 0.66,
                            resolve_imports=True,
                        )
                callback_method = method.casefold()
                if _javascript_is_scheduler_call(callee, callback_method) and not (
                    "." not in callee and preceding.endswith(".")
                ):
                    for argument_index in _JAVASCRIPT_ASYNC_CALLBACK_ARGUMENTS.get(
                        callback_method, ()
                    ):
                        if argument_index >= len(arguments):
                            continue
                        callback = _javascript_static_callback_target(
                            arguments[argument_index]
                        )
                        if not callback:
                            continue
                        append_reference_edge(
                            scope, callback, "ASYNC_CALLS", line_number, 0.68,
                            resolve_imports=True,
                        )
                for argument in arguments:
                    candidate = argument.strip()
                    if not re.fullmatch(
                        r"[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*", candidate
                    ):
                        continue
                    root = candidate.split(".", 1)[0]
                    if (
                        candidate in reference_names or root in reference_names
                        or root in javascript_bindings.get(scope, {})
                    ):
                        append_reference_edge(
                            scope, candidate, "REFERENCES", line_number, 0.32,
                        )
                route = route_from_call(callee, arguments)
                if route:
                    handler = arguments[1].strip() if len(arguments) > 1 else scope
                    symbols.append(
                        SymbolRecord(
                            route, route, "api_route", self.path, line_number, line_number,
                            self.file_hash, 0.62, provenance,
                        )
                    )
                    append_reference_edge(
                        route, handler, "ROUTES_TO", line_number, 0.58,
                        binding_scope=scope,
                    )
                for inferred in infer_call_relationships(
                    http_method_aliases.get(callee, callee),
                    arguments,
                    language=self.language,
                    api_prefix=http_client_prefixes.get(
                        http_method_aliases.get(callee, callee).split(".", 1)[0],
                        http_client_prefixes.get(callee.split(".", 1)[0], ""),
                    ),
                ):
                    edges.append(
                        EdgeRecord(
                            scope,
                            inferred.destination,
                            inferred.edge_type,
                            self.path,
                            line_number,
                            self.file_hash,
                            inferred.confidence * 0.7,
                            provenance,
                        )
                    )
            for exception_name, edge_type in exceptions_by_line.get(line_number, ()):
                destinations = [exception_name]
                resolved_exception = _resolve_javascript_call_target(
                    exception_name, reference_targets
                )
                if resolved_exception and resolved_exception != exception_name:
                    destinations.append(resolved_exception)
                for destination in destinations:
                    edges.append(
                        EdgeRecord(
                            scope,
                            destination,
                            edge_type,
                            self.path,
                            line_number,
                            self.file_hash,
                            0.54,
                            provenance,
                        )
                    )
            for access_match in self.CONFIG_PATTERN.finditer(line):
                inferred = infer_access_relationship(access_match.group(1))
                if inferred:
                    edges.append(
                        EdgeRecord(
                            scope,
                            inferred.destination,
                            inferred.edge_type,
                            self.path,
                            line_number,
                            self.file_hash,
                            inferred.confidence * 0.7,
                            provenance,
                        )
                    )
        # Vue Options API templates refer to methods by bare name rather than
        # through a JavaScript lexical binding. Add a qualified edge only
        # when a bounded ``methods: { ... }`` object proves one unique method
        # in this component; setup functions and duplicate names remain as
        # their original conservative template edges.
        if self.language == "vue":
            assert vue is not None
            template_symbols, template_edges, resolved_events = _vue_template_relationships(
                vue, self.path, module, self.file_hash, provenance,
            )
            symbols.extend(template_symbols)
            edges = [
                edge for edge in edges if not (
                    edge.edge_type == "UNRESOLVED_EVENT" and edge.src_symbol == module
                    and edge.dst_symbol.rsplit(":", 1)[0] in resolved_events
                )
            ]
            edges.extend(template_edges)
            template_bindings = vue_options_api_method_bindings(
                self.source, symbols, module, reference_targets
            )
            if template_bindings:
                rebound: list[EdgeRecord] = []
                for edge in edges:
                    if edge.edge_type != "BINDS_EVENT" or edge.src_symbol != module:
                        rebound.append(edge)
                        continue
                    root = edge.dst_symbol.strip()
                    target = template_bindings.get(root)
                    if target is None:
                        rebound.append(edge)
                        continue
                    rebound.extend(bound_reference_edges(edge, {root: target}))
                edges = rebound
        return normalize_options_api_edges(
            self.path, self.source, (tuple(symbols), tuple(_unique_edges(edges)), provenance),
        )


def _python_source(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except (AttributeError, ValueError):
        return ""


def _python_api_routes(
    node: ast.AST, route_prefixes: dict[str, str]
) -> list[tuple[str, int]]:
    routes: list[tuple[str, int]] = []
    for decorator in getattr(node, "decorator_list", []):
        if not isinstance(decorator, ast.Call):
            continue
        callee = _python_name(decorator.func) or ""
        receiver = callee.rsplit(".", 1)[0].rsplit(".", 1)[-1]
        if receiver in route_prefixes and "." in callee:
            callee = "router." + callee.rsplit(".", 1)[-1]
        arguments = [_python_source(argument) for argument in decorator.args]
        methods: list[str] = []
        for keyword in decorator.keywords:
            if keyword.arg != "methods":
                continue
            if isinstance(keyword.value, (ast.List, ast.Tuple, ast.Set)):
                methods.extend(
                    str(item.value)
                    for item in keyword.value.elts
                    if isinstance(item, ast.Constant) and isinstance(item.value, str)
                )
        candidates = methods or [""]
        for method in candidates:
            route = route_from_call(
                callee,
                arguments,
                methods=[method] if method else None,
            )
            if not route:
                continue
            http_method, path = route.split(" ", 1)
            prefix = route_prefixes.get(receiver, "")
            if prefix:
                route = canonical_api_route(http_method, join_api_paths(prefix, path))
            routes.append((route, int(getattr(decorator, "lineno", getattr(node, "lineno", 1)))))
    return routes


def _python_router_mounts(
    sources: dict[str, tuple[str, str]],
) -> tuple[
    list[tuple[str, str, str, str, str, int]],
    dict[str, set[str]],
    set[tuple[str, str]],
]:
    """Resolve literal cross-file router mounts to their target source file."""

    module_to_path: dict[str, str] = {}
    trees: dict[str, ast.Module] = {}
    import_maps: dict[str, dict[str, str]] = {}
    objects: dict[tuple[str, str], tuple[str, str, str]] = {}
    diagnostics: dict[str, set[str]] = {}
    registered: set[tuple[str, str]] = set()

    def unresolved(path: str, message: str, child: tuple[str, str] | None = None) -> None:
        diagnostics.setdefault(path, set()).add(message)
        if child is not None:
            diagnostics.setdefault(child[0], set()).add(message)

    def literal_prefix(node: ast.AST, framework: str) -> str | None:
        if framework == "flask" and isinstance(node, ast.Constant) and node.value is None:
            return ""
        if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
            return None
        value = node.value
        if value and (not value.startswith("/") or (framework == "fastapi" and value.endswith("/"))):
            return None
        return value

    for relative in sources:
        module = Path(relative).with_suffix("").as_posix().replace("/", ".")
        module_to_path[module] = relative
        if module.endswith(".__init__"):
            module_to_path[module[: -len(".__init__")]] = relative
        source, _source_hash = sources[relative]
        try:
            tree = ast.parse(source, filename=relative)
        except (SyntaxError, ValueError):
            continue
        imports = _python_module_imports(tree, module)
        stores: dict[str, int] = {}
        pending: list[ast.AST] = list(tree.body)
        while pending:
            item = pending.pop()
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                # A definition binds its name in the enclosing module, but its
                # body has a separate namespace. Local variables must not
                # invalidate an otherwise proven application/router binding.
                stores[item.name] = stores.get(item.name, 0) + 1
                pending.extend(item.decorator_list)
                if isinstance(item, ast.ClassDef):
                    pending.extend(item.bases)
                    pending.extend(item.keywords)
                else:
                    pending.extend(item.args.defaults)
                    pending.extend(value for value in item.args.kw_defaults if value is not None)
                # A global write inside a deferred body remains an uncertainty
                # even though ordinary local stores do not shadow the module.
                globals_written = {
                    name
                    for node in ast.walk(item)
                    if isinstance(node, ast.Global)
                    for name in node.names
                }
                for node in ast.walk(item):
                    if (
                        isinstance(node, ast.Name)
                        and isinstance(node.ctx, (ast.Store, ast.Del))
                        and node.id in globals_written
                    ):
                        stores[node.id] = stores.get(node.id, 0) + 1
                continue
            if isinstance(item, ast.Lambda):
                pending.extend(item.args.defaults)
                pending.extend(value for value in item.args.kw_defaults if value is not None)
                continue
            if isinstance(item, ast.comprehension):
                pending.append(item.iter)
                pending.extend(item.ifs)
                continue
            if isinstance(item, ast.Name) and isinstance(item.ctx, (ast.Store, ast.Del)):
                stores[item.id] = stores.get(item.id, 0) + 1
            pending.extend(ast.iter_child_nodes(item))
        for rebound in stores:
            imports.pop(rebound, None)
        trees[relative] = tree
        import_maps[relative] = imports
        for item in tree.body:
            if isinstance(item, ast.Assign):
                targets, value = item.targets, item.value
            elif isinstance(item, ast.AnnAssign):
                targets, value = [item.target], item.value
            else:
                continue
            if not isinstance(value, ast.Call):
                continue
            factory = _python_name(value.func) or ""
            resolved_factory = _python_resolve_imported_name(factory, module, imports)
            if resolved_factory in {
                "fastapi.FastAPI", "fastapi.applications.FastAPI",
                "flask.Flask", "flask.app.Flask",
            }:
                object_kind = "app"
            elif resolved_factory in {
                "fastapi.APIRouter", "fastapi.routing.APIRouter",
                "flask.Blueprint", "flask.blueprints.Blueprint",
            }:
                object_kind = "router"
            else:
                continue
            framework = resolved_factory.split(".", 1)[0]
            prefix_keyword = "url_prefix" if framework == "flask" else "prefix"
            prefix_node = next(
                (keyword.value for keyword in value.keywords if keyword.arg == prefix_keyword),
                ast.Constant(value=""),
            )
            if (
                literal_prefix(prefix_node, framework) is None
                or any(keyword.arg is None for keyword in value.keywords)
            ):
                unresolved(relative, f"Router declaration at line {item.lineno} has an unresolved prefix or kwargs")
                continue
            for target in targets:
                if isinstance(target, ast.Name) and stores.get(target.id) == 1:
                    prefix = literal_prefix(prefix_node, framework) if object_kind == "router" else ""
                    assert prefix is not None
                    objects[(relative, target.id)] = (object_kind, prefix, framework)

    def resolve_object(relative: str, spelling: str) -> tuple[str, str] | None:
        if (relative, spelling) in objects:
            return relative, spelling
        module = Path(relative).with_suffix("").as_posix().replace("/", ".")
        target = _python_resolve_imported_name(
            spelling, module, import_maps.get(relative, {})
        )
        if "." not in target:
            return None
        target_module, name = target.rsplit(".", 1)
        path = module_to_path.get(target_module)
        return (path, name) if path and (path, name) in objects else None

    children: dict[
        tuple[str, str], list[tuple[tuple[str, str], str, str, str, int]]
    ] = {}
    for relative, tree in trees.items():
        top_level_calls = {
            id(item.value)
            for item in tree.body
            if isinstance(item, ast.Expr) and isinstance(item.value, ast.Call)
        }
        for call in (item for item in ast.walk(tree) if isinstance(item, ast.Call)):
            if not isinstance(call.func, ast.Attribute) or call.func.attr not in {
                "include_router", "register_blueprint"
            }:
                continue
            mount_method = call.func.attr
            framework = "flask" if mount_method == "register_blueprint" else "fastapi"
            target_keyword = "blueprint" if framework == "flask" else "router"
            parent = resolve_object(relative, _python_name(call.func.value) or "")
            argument = call.args[0] if call.args else next(
                (keyword.value for keyword in call.keywords if keyword.arg == target_keyword),
                None,
            )
            child = resolve_object(relative, _python_name(argument) or "")
            if parent is None:
                continue
            if child is None or objects[child][0] != "router":
                unresolved(relative, f"Router mount at line {call.lineno} has an unresolved target")
                continue
            if objects[parent][2] != framework or objects[child][2] != framework:
                unresolved(relative, f"Router mount at line {call.lineno} has a framework mismatch", child)
                continue
            registered.add(child)
            if id(call) not in top_level_calls:
                unresolved(relative, f"Router mount at line {call.lineno} is conditional or function-local", child)
                continue
            prefix_keyword = "url_prefix" if framework == "flask" else "prefix"
            prefix_node = next(
                (
                    keyword.value
                    for keyword in call.keywords
                    if keyword.arg == prefix_keyword
                ),
                ast.Constant(value=None if framework == "flask" else ""),
            )
            if (
                literal_prefix(prefix_node, framework) is None
                or any(keyword.arg is None for keyword in call.keywords)
                or (framework == "fastapi" and any(keyword.arg == "url_prefix" for keyword in call.keywords))
            ):
                unresolved(relative, f"Router mount at line {call.lineno} has an unresolved prefix or kwargs", child)
                continue
            prefix = literal_prefix(prefix_node, framework)
            assert prefix is not None
            if framework == "flask":
                # Flask registration replaces the child's own prefix. None
                # (including an omitted keyword) falls back to that prefix;
                # an explicit empty string intentionally clears it.
                if isinstance(prefix_node, ast.Constant) and prefix_node.value is None:
                    prefix = objects[child][1]
            else:
                prefix = join_api_paths(prefix, objects[child][1])
            children.setdefault(parent, []).append(
                (child, prefix, relative, sources[relative][1], call.lineno)
            )

    mounts: set[tuple[str, str, str, str, str, int]] = set()
    queue = [
        (key, "", (key,), ())
        for key, (kind, _prefix, _framework) in sorted(objects.items())
        if kind == "app"
    ]
    while queue:
        parent, parent_prefix, seen, evidence = queue.pop()
        for child, mount_prefix, path, digest, line in children.get(parent, []):
            if child in seen or len(seen) >= 32:
                unresolved(path, f"Router mount at line {line} has a cycle or exceeds 32 levels", child)
                continue
            prefix = join_api_paths(parent_prefix, mount_prefix)
            next_evidence = (*evidence, (path, digest, line))
            for evidence_path, evidence_hash, evidence_line in next_evidence:
                mounts.add(
                    (*child, prefix, evidence_path, evidence_hash, evidence_line)
                )
            if len(mounts) >= 1024:
                unresolved(path, "Router mount expansion exceeded 1024 evidence records", child)
                return [], diagnostics, registered
            queue.append(
                (
                    child,
                    prefix,
                    (*seen, child),
                    next_evidence,
                )
            )
    return sorted(mounts), diagnostics, registered


def _python_route_decorators(source: str) -> dict[int, tuple[str, str]]:
    """Map decorator lines to receiver and literal path before router prefixes."""

    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return {}
    result: dict[int, tuple[str, str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            if not isinstance(decorator, ast.Call):
                continue
            callee = _python_name(decorator.func) or ""
            if "." not in callee:
                continue
            operation = callee.rsplit(".", 1)[-1].casefold()
            receiver = callee.rsplit(".", 1)[0].rsplit(".", 1)[-1]
            if operation in HTTP_METHODS or operation == "route":
                argument = decorator.args[0] if decorator.args else None
                path = argument.value if isinstance(argument, ast.Constant) and isinstance(argument.value, str) else ""
                result[int(getattr(decorator, "lineno", node.lineno))] = (receiver, path)
    return result


def _split_arguments(value: str) -> list[str]:
    arguments: list[str] = []
    start = 0
    stack: list[str] = []
    quote = ""
    escaped = False
    matching = {"(": ")", "[": "]", "{": "}"}
    for index, character in enumerate(value):
        if quote:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == quote:
                quote = ""
            continue
        if character in {'"', "'", "`"}:
            quote = character
        elif character in matching:
            stack.append(matching[character])
        elif stack and character == stack[-1]:
            stack.pop()
        elif character == "," and not stack:
            argument = value[start:index].strip()
            if argument:
                arguments.append(argument)
            start = index + 1
    argument = value[start:].strip()
    if argument:
        arguments.append(argument)
    return arguments


def _heuristic_line_scopes(
    lines: Sequence[str], module: str, language: str = ""
) -> dict[int, str]:
    """Assign fallback-parser lines to their nearest function/class scope.

    This is intentionally conservative: brace counting is only used to bound
    a scope after a definition line, and one-line definitions remain scoped to
    their declaration line. It prevents a later function from claiming calls
    that belong to an earlier function without pretending regex analysis is a
    full parser.
    """
    # Scope boundaries must be computed from code, not raw text. A payload
    # such as ``const template = "}"`` or a commented brace otherwise closes
    # the current function early and sends later relationships to the module
    # scope. The masking helper preserves newlines, so reported line numbers
    # remain aligned with the original source.
    scan_lines = _scope_scan_lines(lines)
    definitions: list[tuple[int, int, str, str]] = []
    for start, line in enumerate(scan_lines, 1):
        matched = _heuristic_definition_match(line, language)
        if matched is None:
            continue
        kind, name = matched
        depth = line.count("{") - line.count("}")
        end = start
        if depth > 0:
            current = depth
            for index in range(start, len(scan_lines)):
                if index == start:
                    continue
                current += scan_lines[index].count("{") - scan_lines[index].count("}")
                if current <= 0:
                    end = index + 1
                    break
            else:
                end = len(scan_lines)
        definitions.append((start, end, kind, name))

    class_ranges = [
        item for item in definitions if item[2] == "class"
    ]
    ranges: list[tuple[int, int, int, str]] = []
    for start, end, kind, name in definitions:
        qualified = f"{module}.{name}"
        containing = [item for item in definitions if item[0] < start <= item[1]]
        containing_classes = [item for item in class_ranges if item[0] < start <= item[1]]
        if kind == "method" and containing_classes:
            parent = max(containing_classes, key=lambda item: item[0])
            qualified = f"{module}.{parent[3]}.{name}"
        elif containing:
            parent = max(containing, key=lambda item: item[0])
            parent_qualified = next(
                (item[3] for item in ranges if item[0] == parent[0] and item[2] == parent[0]),
                f"{module}.{parent[3]}",
            )
            qualified = f"{parent_qualified}.{name}"
        ranges.append((start, end, start, qualified))
    scopes: dict[int, str] = {}
    for line_number in range(1, len(lines) + 1):
        containing = [item for item in ranges if item[0] <= line_number <= item[1]]
        if containing:
            scopes[line_number] = max(containing, key=lambda item: item[2])[3]
    return scopes


def _heuristic_language_line_scopes(
    lines: Sequence[str], module: str, language: str
) -> dict[int, str]:
    """Use bounded block tracking for common ``end``-delimited languages."""

    if language not in {"ruby", "lua", "elixir"}:
        return _heuristic_line_scopes(lines, module, language)

    patterns = HeuristicAnalyzer._patterns_for_language(language)
    stack: list[tuple[str, str]] = []
    scopes: dict[int, str] = {}
    for line_number, raw_line in enumerate(lines, 1):
        line = raw_line.strip()
        if not line:
            scopes[line_number] = _end_block_scope(stack, module)
            continue
        if re.match(r"^(?:end|until)\b", line):
            if stack:
                stack.pop()
            scopes[line_number] = _end_block_scope(stack, module)
            continue

        active_scope = _end_block_scope(stack, module)
        scopes[line_number] = active_scope
        definition: tuple[str, str] | None = None
        for kind, pattern in patterns:
            match = pattern.search(raw_line)
            if match:
                definition = kind, match.group(1)
                break

        if language == "ruby":
            opener = re.match(
                r"^(class|module|def|if|unless|case|begin|while|until|for)\b", line
            )
            block_opener = bool(opener) or bool(re.search(r"\bdo\s*(?:\|[^|]*\|)?\s*$", line))
        elif language == "lua":
            opener = re.match(r"^(?:function\b|if\b|for\b|while\b|do\b|repeat\b)", line)
            block_opener = bool(opener)
        else:
            opener = re.match(
                r"^(?:defmodule|defprotocol|defimpl|defmacro|defp?|if|unless|case|cond|receive|try|with)\b",
                line,
            )
            block_opener = bool(opener) and re.search(r"\bdo\s*$", line) is not None

        qualified_definition = None
        if definition is not None:
            kind, name = definition
            qualified_definition = f"{_end_block_scope(stack, module)}.{name}"
            scopes[line_number] = qualified_definition

        if block_opener:
            if definition is not None and qualified_definition is not None:
                kind, _name = definition
                stack.append((kind, qualified_definition))
            else:
                stack.append(("block", _end_block_scope(stack, module)))
            # Compact one-line definitions/blocks do not persist into the next
            # source line; keeping their body edge at the parent is safer.
            if re.search(r"\bend\s*$", line) or (language == "lua" and line.endswith("end")):
                stack.pop()
    return scopes


def _end_block_scope(stack: Sequence[tuple[str, str]], module: str) -> str:
    for kind, qualified in reversed(stack):
        if kind in {"class", "module", "function"}:
            return qualified
    return module


def _scope_scan_lines(lines: Sequence[str]) -> list[str]:
    """Mask strings/comments for brace scopes without mistaking regexes for comments."""
    result: list[str] = []
    block_comment = False
    for raw in lines:
        line = _mask_javascript_strings(raw)
        if block_comment:
            end = line.find("*/")
            if end < 0:
                result.append("")
                continue
            line = line[end + 2 :]
            block_comment = False
        # A comment marker at the start of a lexical segment is sufficient for
        # scope accounting; regex literals (for example /(?<=^|;)\s*import/)
        # are left intact and therefore cannot swallow later definitions.
        comment = re.search(r"(?<![\\])//", line)
        if comment:
            line = line[: comment.start()]
        regex_literal = line.lstrip().startswith("/") and not line.lstrip().startswith(("//", "/*"))
        if not regex_literal:
            while True:
                start = line.find("/*")
                if start < 0:
                    break
                end = line.find("*/", start + 2)
                if end < 0:
                    line = line[:start]
                    block_comment = True
                    break
                line = line[:start] + line[end + 2 :]
        result.append(line)
    return result


def _heuristic_definition_match(
    line: str, language: str = ""
) -> tuple[str, str] | None:
    """Return one conservative fallback definition for a source line."""
    for kind, pattern in HeuristicAnalyzer._patterns_for_language(language):
        match = pattern.search(line)
        if match:
            return kind, match.group(1)
    method = _heuristic_method_match(line)
    if method:
        return "method", method.group(1)
    return None


def _heuristic_method_match(line: str) -> re.Match[str] | None:
    match = HeuristicAnalyzer.METHOD_PATTERN.search(line)
    if not match:
        return None
    if match.group(1) in HeuristicAnalyzer.CONTROL_METHOD_NAMES:
        return None
    # A method-like call followed by an inline block is uncommon but should
    # not be promoted to a declaration merely because regex sees braces.
    prefix = line[: match.start()].rstrip()
    if prefix.endswith(("return", "new")):
        return None
    return match


def _heuristic_inline_method_scope(line: str, scope: str, module: str) -> str:
    """Attribute an unambiguous class-and-method declaration line.

    ``_heuristic_line_scopes`` intentionally works at line granularity, so a
    compact class such as ``class Foo { run() { bus.emit('done') } }`` would
    otherwise attribute the call to ``Foo``.  Only promote the line when the
    class header and exactly one valid method declaration are present.  This
    keeps object literals, control-flow blocks, constructors with multiple
    methods, and other syntax that the regex fallback cannot partition at the
    class scope.
    """
    class_match = HeuristicAnalyzer.CLASS_HEADER_PATTERN.search(line)
    if not class_match:
        return scope
    method_matches = []
    for candidate in HeuristicAnalyzer.METHOD_PATTERN.finditer(line):
        if candidate.group(1) in HeuristicAnalyzer.CONTROL_METHOD_NAMES:
            continue
        prefix = line[: candidate.start()].rstrip()
        if prefix.endswith(("return", "new")):
            continue
        # A method must occur after the class opening brace.  This excludes
        # function-like expressions in a class header or decorator metadata.
        opening = line.find("{", class_match.start())
        # ``METHOD_PATTERN`` includes the class opening brace in its
        # zero-width separator, so its match starts exactly at ``opening``.
        if opening < 0 or candidate.start() < opening:
            continue
        method_matches.append(candidate)
    if len(method_matches) != 1:
        return scope
    method = method_matches[0]
    class_name = class_match.group(2)
    class_scope = (
        scope
        if scope.rsplit(".", 1)[-1] == class_name
        else f"{module}.{class_name}"
    )
    return f"{class_scope}.{method.group(1)}"


def _heuristic_declaration_name_spans(
    line: str, language: str = ""
) -> set[tuple[int, int]]:
    """Locate declaration names so fallback call scanning skips fake calls."""
    spans: set[tuple[int, int]] = set()
    for _kind, pattern in HeuristicAnalyzer._patterns_for_language(language):
        for definition in pattern.finditer(line):
            spans.add(definition.span(1))
    method = _heuristic_method_match(line)
    if method:
        spans.add(method.span(1))
    return spans


def _polyglot_import_target(path: str, spelling: str, language: str) -> str:
    """Normalize a bounded-fallback import without pretending to resolve it.

    The target is intentionally a stable repository/package identity rather
    than a compiler-resolved symbol. This gives ``impact`` and ``relationships``
    useful cross-file anchors while preserving an explicit regex provenance.
    """

    value = str(spelling).strip().strip("'\"")
    if not value:
        return ""
    if language == "php":
        return value.rstrip(";").replace("\\", ".")
    if language == "dart" and value.startswith("package:"):
        prefix, _, rest = value.partition(":")
        return f"{prefix}:{_polyglot_module_path(rest)}"
    if language in {"ruby", "lua", "shell", "erlang", "dart"} and value.startswith("."):
        parent = posixpath.dirname(str(path).replace("\\", "/"))
        value = posixpath.normpath(posixpath.join(parent, value))
    return _polyglot_module_path(value)


def _polyglot_module_path(value: str) -> str:
    normalized = posixpath.normpath(str(value).replace("\\", "/"))
    if (
        not normalized
        or normalized in {".", ".."}
        or normalized.startswith("../")
        or normalized.startswith("/")
        or re.match(r"^[A-Za-z]:", normalized)
    ):
        return ""
    suffix = posixpath.splitext(normalized)[1].lower()
    if suffix in {
        ".rb", ".php", ".kt", ".kts", ".swift", ".scala", ".sc", ".dart",
        ".lua", ".sh", ".bash", ".zsh", ".fish", ".ex", ".exs", ".erl",
        ".hrl", ".jl", ".r", ".pl", ".pm", ".groovy", ".gvy", ".fs",
        ".fsx", ".vb", ".pas", ".pp", ".asm", ".s", ".m", ".mm",
    }:
        normalized = normalized[: -len(suffix)]
    return normalized.replace("/", ".")


def _javascript_fallback_state_bindings(
    lines: Sequence[str],
    *,
    line_scopes: dict[int, str],
    module: str,
) -> dict[str, frozenset[str]]:
    """Return conservative framework state names for regex analysis.

    Only declarations with a recognizable state initializer are promoted;
    arbitrary variables are intentionally left to the existing name-based
    heuristics so fallback indexing does not turn ordinary object fields into
    state claims.
    """
    scope_sources: dict[str, list[str]] = {}
    for line_number, line in enumerate(lines, 1):
        scope = line_scopes.get(line_number, module)
        # The line heuristic may promote an outer variable declaration to an
        # inline arrow-function scope (for example ``const total =
        # computed(() => ...)``).  Framework bindings belong to the
        # declaration's surrounding scope, so attribute this one-line
        # initializer to its parent when that promotion is unambiguous.
        masked_line = _mask_javascript_non_code(line)
        if "." in scope and re.search(r"\b(?:const|let|var)\b", masked_line):
            has_framework_initializer = re.search(
                r"(?:(?:(?:React|Preact)\.)?(?:useState|useReducer)|"
                r"(?:(?:Vue|vue)\.)?(?:ref|reactive|computed))\s*\(",
                masked_line,
            )
            if has_framework_initializer and "=>" in masked_line:
                scope = scope.rsplit(".", 1)[0]
        scope_sources.setdefault(scope, []).append(line)

    bindings_by_scope: dict[str, set[str]] = {}
    for scope, source_lines in scope_sources.items():
        # Joining only lines from one lexical fallback scope permits common
        # multiline destructuring while preventing a declaration in one
        # function from becoming evidence in another function.
        # Mask comments as well as strings.  A commented-out declaration is
        # not lexical evidence and must never make a later identifier look
        # like framework state.
        code = _mask_javascript_non_code("\n".join(source_lines))
        bindings = bindings_by_scope.setdefault(scope, set())
        # A tuple is deliberately limited to two simple identifiers.  This
        # accepts a trailing comma while staying fail-closed for nested or
        # three-item destructuring.
        tuple_pattern = re.compile(
            r"\b(?:const|let|var)\s*\[\s*([A-Za-z_$][\w$]*)\s*,\s*"
            r"([A-Za-z_$][\w$]*)\s*,?\s*\]\s*=\s*"
            r"(?:(?:React|Preact)\.)?useState\s*\(",
        )
        for tuple_state in tuple_pattern.finditer(code):
            state, updater = tuple_state.groups()
            if not state.startswith("set"):
                bindings.add(state)
                bindings.add(f"__myagent_state_updater__:{updater}:{state}")

        reducer_pattern = re.compile(
            r"\b(?:const|let|var)\s*\[\s*([A-Za-z_$][\w$]*)\s*,\s*"
            r"([A-Za-z_$][\w$]*)\s*,?\s*\]\s*=\s*"
            r"(?:(?:React|Preact)\.)?useReducer\s*\(",
        )
        for reducer_state in reducer_pattern.finditer(code):
            state, dispatcher = reducer_state.groups()
            if not state.startswith("set"):
                bindings.add(state)
                bindings.add(
                    f"__myagent_reducer_dispatch__:{dispatcher}:{state}"
                )

        ref_pattern = re.compile(
            r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*"
            r"(?:(?:Vue|vue)\.)?(?:ref|reactive|computed)\s*\(",
        )
        for ref_state in ref_pattern.finditer(code):
            bindings.add(ref_state.group(1))
    # A nested function/arrow closes over framework bindings declared in its
    # lexical parents.  Tree-sitter resolves that chain while walking the
    # syntax tree; keep the regex fallback equivalent by materializing the
    # inherited bindings for every known child scope.  Only exact dotted
    # prefixes that were themselves observed as scopes are considered, so a
    # module name containing dots cannot accidentally contribute unrelated
    # sibling bindings.
    def updater_name(binding: str) -> str:
        marker, separator, payload = binding.partition(":")
        if separator and marker in {
            "__myagent_reducer_dispatch__", "__myagent_state_updater__",
        }:
            return payload.split(":", 1)[0]
        return ""

    # Collect ordinary lexical declarations as well as framework bindings.
    # When a nested function declares ``phase`` or ``applyPhase`` itself, the
    # corresponding outer state/updater must not be inherited.  A local
    # ``phase`` does not shadow the *name* of a closed-over ``applyPhase``
    # updater, however, so marker bindings are checked by updater name only.
    binding_code, binding_visible, _binding_offsets, binding_records, _binding_depth = (
        _javascript_binding_context(lines, line_scopes, module)
    )
    lexical_declarations, _binding_functions = _javascript_binding_declarations(
        binding_code, binding_visible, binding_records, module
    )

    result: dict[str, frozenset[str]] = {}
    for scope, local_bindings in bindings_by_scope.items():
        inherited = set(local_bindings)
        # Visit the original local records from nearest to farthest. Using
        # already merged parent records would reintroduce an outer updater
        # shadowed by a nearer declaration and depend on iteration order.
        shadowed = {updater_name(binding) for binding in local_bindings} - {""}
        local_names = set(lexical_declarations.get(scope, {}))
        shadowed_states: set[str] = set()
        shadowed_updaters: set[str] = set()
        parts = scope.split(".")
        for end in range(len(parts) - 1, 0, -1):
            parent_bindings = bindings_by_scope.get(".".join(parts[:end]), ())
            for binding in parent_bindings:
                updater = updater_name(binding)
                if updater:
                    if updater not in shadowed and updater not in local_names:
                        inherited.add(binding)
                    else:
                        shadowed_updaters.add(updater)
                elif binding in local_names:
                    # The child still has a state-like identifier in source;
                    # tell the access parser that this spelling is shadowed so
                    # its ordinary local reads do not become state edges.
                    if binding not in inherited:
                        shadowed_states.add(binding)
                else:
                    inherited.add(binding)
            shadowed.update(updater_name(binding) for binding in parent_bindings)
            local_names.update(lexical_declarations.get(".".join(parts[:end]), {}))
        inherited.update(
            f"__myagent_shadowed_state:{name}" for name in shadowed_states
        )
        inherited.update(
            f"__myagent_shadowed_updater:{name}" for name in shadowed_updaters
        )
        result[scope] = frozenset(inherited)
    return result


def _javascript_fallback_block_shadowing(
    lines: Sequence[str],
    *,
    line_scopes: dict[int, str],
    state_bindings: dict[str, frozenset[str]],
) -> dict[int, tuple[tuple[int, int, tuple[str, ...]], ...]]:
    """Collect block scoped declarations that hide an outer framework state.

    The fallback parser deliberately does not expose block symbols.  It still
    needs the lexical boundary for ``let``/``const`` declarations so a local
    variable cannot be mistaken for a closed-over React/Vue binding.  This
    helper emits only shadow markers consumed by the existing access parser.
    """
    source = "\n".join(lines)
    code = _mask_javascript_non_code(source)
    groups = _javascript_fallback_group_ends(code)
    offsets = [0]
    offsets.extend(match.end() for match in re.finditer("\n", code))

    def line_for(offset: int) -> int:
        return bisect_right(offsets, offset)

    def binding_names(text: str) -> set[str]:
        names: set[str] = set()
        for match in re.finditer(
            r"\b(?:const|let)\s+(\[[^\]]*\]|\{[^}]*\}|[A-Za-z_$][\w$]*)",
            text,
        ):
            value = match.group(1)
            names.update(re.findall(r"[A-Za-z_$][\w$]*", value))
        return names

    result: dict[int, list[tuple[int, int, tuple[str, ...]]]] = {}
    for opening, closing in groups.items():
        if code[opening:opening + 1] != "{" or closing <= opening:
            continue
        prefix = code[max(0, opening - 180):opening].rstrip()
        if re.search(
            r"(?:\bfunction(?:\s+[A-Za-z_$][\w$]*)?\s*\([^)]*\)|"
            r"\bclass\s+[A-Za-z_$][\w$]*(?:[^{}]*)|=>)\s*$",
            prefix,
        ):
            # Callable/class bodies have their own function scope and are
            # already represented by ``state_bindings`` for that symbol.
            continue
        start_line, end_line = line_for(opening), line_for(closing)
        if end_line < start_line:
            continue
        scope = line_scopes.get(start_line) or line_scopes.get(end_line)
        if not scope:
            continue
        bindings = state_bindings.get(scope, ())
        state_names = {
            item for item in bindings
            if item and not item.startswith("__myagent_")
        }
        updater_names: set[str] = set()
        for item in bindings:
            marker, separator, payload = item.partition(":")
            if marker in {"__myagent_state_updater__", "__myagent_reducer_dispatch__"} and separator:
                updater_names.add(payload.split(":", 1)[0])
        if not state_names and not updater_names:
            continue
        # Declarations belong to their nearest block. Blank nested block
        # bodies while preserving array/object declaration patterns; a local
        # in a child block must not hide a state in its enclosing sibling.
        direct = list(code[opening:closing + 1])
        for child_start, child_end in groups.items():
            if not (opening < child_start < child_end < closing) or code[child_start] != "{":
                continue
            before_child = code[max(opening, child_start - 40):child_start].rstrip()
            if re.search(r"\b(?:const|let)\s*$", before_child):
                continue
            for offset in range(child_start, child_end + 1):
                if direct[offset - opening] != "\n":
                    direct[offset - opening] = " "
        body = "".join(direct)
        names = binding_names(body)
        catch_match = re.search(
            r"\bcatch\s*\(\s*([A-Za-z_$][\w$]*)\s*\)\s*$",
            prefix,
        )
        if catch_match:
            names.add(catch_match.group(1))
        if not names:
            continue
        # A framework initializer establishes a new local state binding; it
        # must not be treated as a shadow of an outer state with the same name.
        for declaration in re.finditer(
            r"\b(?:const|let|var)\s+(\[[^\]]*\]|\{[^}]*\}|[A-Za-z_$][\w$]*)\s*=\s*",
            body,
        ):
            tail = body[declaration.end():declaration.end() + 80]
            if re.match(
                r"(?:(?:React|Preact)\.)?(?:useState|useReducer)\s*\(|"
                r"(?:(?:Vue|vue)\.)?(?:ref|reactive|computed)\s*\(",
                tail,
            ):
                names.difference_update(
                    re.findall(r"[A-Za-z_$][\w$]*", declaration.group(1))
                )
        shadowed_states = names & state_names
        shadowed_updaters = names & updater_names
        markers = {
            f"__myagent_block_shadowed_state:{name}" for name in shadowed_states
        }
        markers.update(
            f"__myagent_block_shadowed_updater:{name}" for name in shadowed_updaters
        )
        if not markers:
            continue
        start_line = line_for(opening)
        for line_number in range(start_line, end_line + 1):
            line_start = offsets[line_number - 1]
            line_end = offsets[line_number] if line_number < len(offsets) else len(code)
            start_column = max(0, opening - line_start) if line_number == start_line else 0
            end_column = min(line_end - line_start, closing - line_start + 1) if line_number == end_line else line_end - line_start
            result.setdefault(line_number, []).append((start_column, end_column, tuple(sorted(markers))))
    return {line: tuple(records) for line, records in result.items()}


def _javascript_fallback_state_accesses(
    line: str,
    *,
    state_bindings: Iterable[str] = (),
    shadow_markers_at: Callable[[int], Iterable[str]] | None = None,
) -> tuple[tuple[str, str], ...]:
    """Infer only simple state reads/writes in regex fallback mode."""
    code = _mask_javascript_non_code(line)
    known_state_bindings = set(state_bindings)
    known_states = {
        binding
        for binding in known_state_bindings
        if not binding.startswith("__myagent_")
    }
    shadowed_states = {
        binding.split(":", 1)[1]
        for binding in known_state_bindings
        if binding.startswith(("__myagent_shadowed_state:", "__myagent_block_shadowed_state:"))
    }
    shadowed_updaters = {
        binding.split(":", 1)[1]
        for binding in known_state_bindings
        if binding.startswith("__myagent_block_shadowed_updater:")
    }
    def shadowed_at(position: int, name: str) -> bool:
        markers = tuple(shadow_markers_at(position)) if shadow_markers_at else ()
        return (
            f"__myagent_block_shadowed_state:{name}" in markers
            or f"__myagent_block_shadowed_updater:{name}" in markers
        )
    results: list[tuple[str, str]] = []

    for binding in known_state_bindings:
        marker, separator, payload = binding.partition(":")
        if marker not in {
            "__myagent_reducer_dispatch__",
            "__myagent_state_updater__",
        }:
            continue
        updater, separator, state = payload.partition(":")
        if not separator or not updater or not state:
            continue
        if updater in shadowed_updaters:
            continue
        for call in re.finditer(rf"\b{re.escape(updater)}\s*\(", code):
            if shadowed_at(call.start(), updater):
                continue
            prefix = code[: call.start()].rstrip()
            # ``service . dispatch(...)`` is a member call, not the local
            # dispatcher/updater captured from a tuple declaration.
            if prefix.endswith(".") or re.search(r"[A-Za-z_$][\w$]*\s*\.\s*$", prefix):
                continue
            results.append((state, "WRITES_STATE"))

    # A multiline declaration can put the initializer on a line separate
    # from its binding.  If the scope has exactly one framework state and this
    # line contains an initializer, retain that unambiguous declaration edge.
    initializer = re.search(
        r"(?:(?:(?:React|Preact)\.)?(?:useState|useReducer)|"
        r"(?:(?:Vue|vue)\.)?(?:ref|reactive|computed))\s*\(",
        code,
    )
    if initializer and len(known_states) == 1:
        results.append((next(iter(known_states)), "WRITES_STATE"))

    # React-style tuple state and Vue-style ref/reactive bindings are the
    # useful framework conventions that remain statically identifiable even
    # without Tree-sitter.  The initializer is a state write; later setter
    # calls are handled by _javascript_setter_state below.
    tuple_state = re.search(
        r"\b(?:const|let|var)\s*\[\s*([A-Za-z_$][\w$]*)\s*,\s*"
        r"([A-Za-z_$][\w$]*)\s*,?\s*\]\s*=\s*"
        r"(?:(?:React|Preact)\.)?useState\s*\(",
        code,
    )
    if tuple_state:
        results.append((tuple_state.group(1), "WRITES_STATE"))
    reducer_state = re.search(
        r"\b(?:const|let|var)\s*\[\s*([A-Za-z_$][\w$]*)\s*,\s*"
        r"([A-Za-z_$][\w$]*)\s*,?\s*\]\s*=\s*"
        r"(?:(?:React|Preact)\.)?useReducer\s*\(",
        code,
    )
    if reducer_state and not reducer_state.group(1).startswith("set"):
        results.append((reducer_state.group(1), "WRITES_STATE"))
    ref_state = re.search(
        r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*"
        r"(?:(?:Vue|vue)\.)?(?:ref|reactive|computed)\s*\(",
        code,
    )
    if ref_state:
        results.append((ref_state.group(1), "WRITES_STATE"))

    assignment_spans: dict[tuple[int, int], str] = {}
    assignment = re.compile(
        r"\b([A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*)\s*"
        r"(\+\+|--|\+=|-=|\*=|/=|\?\?=|&&=|\|\|=|=(?!=|>))"
    )
    for match in assignment.finditer(code):
        state = match.group(1)
        leaf = state.rsplit(".", 1)[-1]
        owner = state.split(".", 1)[0]
        if shadowed_at(match.start(1), leaf) or shadowed_at(match.start(1), owner):
            continue
        if (
            leaf in shadowed_states
            or owner in shadowed_states
            or not (_is_state_name(leaf) or state in known_states or owner in known_states)
        ):
            continue
        operation = match.group(2)
        assignment_spans[match.span(1)] = operation
        if operation != "=":
            results.append((state, "READS_STATE"))
        results.append((state, "WRITES_STATE"))

    for match in re.finditer(
        r"\b[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)+\b", code
    ):
        state = match.group(0)
        owner, leaf = state.rsplit(".", 1)
        if shadowed_at(match.start(), leaf) or shadowed_at(match.start(), owner):
            continue
        if not (
            (_is_state_name(leaf) and leaf != "value")
            or (state in known_states and state not in shadowed_states)
            or (owner in known_states and owner not in shadowed_states)
        ):
            continue
        if match.span() in assignment_spans:
            continue
        if re.match(r"\s*\(", code[match.end():]):
            continue
        results.append((state, "READS_STATE"))
    for match in re.finditer(r"\b[A-Za-z_$][\w$]*\b", code):
        state = match.group(0)
        if shadowed_at(match.start(), state):
            continue
        adjacent = code[max(0, match.start() - 1) : match.start() + 1]
        is_state = (
            (state not in shadowed_states)
            and (_is_state_name(state) or state in known_state_bindings)
        )
        if not is_state or "." in adjacent:
            continue
        before = code[: match.start()].rstrip()
        after = code[match.end():].lstrip()
        if before.endswith((".", "const", "let", "var", "function")):
            continue
        # Tuple destructuring declarations expose the state identifier before
        # the assignment; that occurrence is a declaration, not a read.
        if re.search(r"\b(?:const|let|var)\s*\[[^\]]*$", before):
            continue
        if after.startswith(("=", ":", "(")):
            continue
        results.append((state, "READS_STATE"))
    return tuple(dict.fromkeys(results))


def _javascript_fallback_updater_state(
    method: str,
    *,
    state_bindings: Iterable[str] = (),
) -> str:
    """Resolve an exact local framework updater without name guessing."""
    if not method or "." in method:
        return ""
    known = set(state_bindings)
    shadowed = {
        binding.split(":", 1)[1]
        for binding in known
        if binding.startswith(("__myagent_shadowed_updater:", "__myagent_block_shadowed_updater:"))
    }
    for binding in known:
        marker, separator, payload = binding.partition(":")
        if marker not in {
            "__myagent_reducer_dispatch__",
            "__myagent_state_updater__",
        }:
            continue
        updater, separator, state = payload.partition(":")
        if separator and updater == method and updater not in shadowed:
            return state
    return ""


def _mask_javascript_strings(line: str) -> str:
    """Blank quoted text while preserving offsets for conservative regexes."""
    result = list(line)
    quote = ""
    escaped = False
    for index, character in enumerate(line):
        if quote:
            result[index] = " "
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == quote:
                quote = ""
            continue
        if character in {"'", '"', "`"}:
            quote = character
            result[index] = " "
    return "".join(result)


def _javascript_fallback_event_name(argument: str) -> str:
    value = argument.strip()
    if len(value) >= 2 and value[0] in {"'", '"', "`"} and value[-1] == value[0]:
        return value[1:-1]
    # DOM EventTarget uses ``dispatchEvent(new CustomEvent('name'))`` rather
    # than passing the event channel as a direct argument.  Only recognize a
    # closed allow-list of platform event constructors and a literal first
    # constructor argument; arbitrary ``new Foo(...)`` values remain the
    # historical symbolic event spelling, and dynamic constructor arguments
    # remain unresolved.
    constructor = re.match(
        r"^new\s+(?P<name>CustomEvent|Event|MessageEvent|ProgressEvent|"
        r"CloseEvent|ErrorEvent|HashChangeEvent|PopStateEvent|StorageEvent|"
        r"SubmitEvent|BeforeUnloadEvent|PageTransitionEvent|WheelEvent|"
        r"MouseEvent|KeyboardEvent|PointerEvent|FocusEvent|InputEvent|"
        r"DragEvent|ClipboardEvent|TouchEvent)\s*\(\s*"
        r"(?P<literal>'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"|`(?:\\.|[^`\\])*`)",
        value,
    )
    if constructor:
        literal = constructor.group("literal")
        if literal.startswith("`") and "${" in literal:
            return ""
        return literal[1:-1]
    # Redux-style dispatch and event envelopes commonly carry the channel in
    # a static object property rather than as a positional string:
    # ``dispatch({type: "OrderPaid", payload})``.  Only accept a small,
    # explicit property vocabulary and static string/identifier values so
    # dynamic objects do not become false event edges.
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
    value = re.sub(r"^new\s+", "", value)
    match = re.match(r"([A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*)", value)
    return match.group(1) if match else ""


def _javascript_fallback_dom_event_bindings(
    source: str,
    argument_source: str,
    *,
    module: str,
    line_scopes: dict[int, str],
) -> dict[tuple[str, str, int, int], str]:
    """Resolve only same-function, single-declaration DOM event locals."""
    code_source = _mask_javascript_non_code(source)
    code_lines = code_source.splitlines()
    argument_lines = argument_source.splitlines()
    offsets: list[int] = []
    brace_depths: list[int] = []
    offset = 0
    brace_depth = 0
    for line_index, line in enumerate(source.splitlines(keepends=True)):
        offsets.append(offset)
        brace_depths.append(brace_depth)
        brace_depth += code_lines[line_index].count("{") - code_lines[line_index].count("}")
        offset += len(line)

    declaration_pattern = re.compile(
        r"\b(?:const|let|var)\s+"
        r"(?P<name>[A-Za-z_$][\w$]*)\b"
    )
    static_event_declaration = re.compile(
        r"^\s*(?:export\s+)?(?:const|let|var)\s+"
        r"(?P<name>[A-Za-z_$][\w$]*)\s*=\s*new\s+"
        r"(?P<constructor>[A-Za-z_$][\w$]*)\s*(?P<open>\()\s*"
    )
    assignments: dict[tuple[str, str], list[tuple[int, int]]] = {}
    declarations: dict[tuple[str, str], list[tuple[str, int, int]]] = {}
    declaration_assignment_offsets: set[tuple[int, int]] = set()
    call_ends = _javascript_fallback_group_ends(code_source)
    static_event_literal = re.compile(
        r"^(?:'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"|"
        r"`(?:\\.|[^`\\])*`)$"
    )

    for line_number, code_line in enumerate(code_lines, 1):
        scope = line_scopes.get(line_number, module)
        for declaration in declaration_pattern.finditer(code_line):
            name = declaration.group("name")
            key = (scope, name)
            event_line = argument_lines[line_number - 1] if line_number <= len(argument_lines) else ""
            event_declaration = static_event_declaration.match(event_line)
            event_name = ""
            if (
                event_declaration is not None
                and event_declaration.group("name") == name
                and event_declaration.group("constructor") in _DOM_EVENT_CONSTRUCTORS
            ):
                opening = offsets[line_number - 1] + event_declaration.start("open")
                closing = call_ends.get(opening)
                if closing is not None:
                    arguments = _split_arguments(argument_source[opening + 1:closing])
                    literal = arguments[0].strip() if arguments else ""
                    tail = argument_source[closing + 1:].splitlines()
                    closing_line_tail = tail[0] if tail else ""
                    if (
                        len(arguments) in {1, 2}
                        and static_event_literal.fullmatch(literal)
                        and not (literal.startswith("`") and "${" in literal)
                        and re.fullmatch(r"\s*;?\s*", closing_line_tail)
                    ):
                        event_name = literal[1:-1]
                        declaration_assignment_offsets.add(
                            (line_number, declaration.start("name"))
                        )
            declarations.setdefault(key, []).append(
                (event_name, line_number, offsets[line_number - 1] + declaration.start("name"))
            )

    assignment_pattern = re.compile(
        r"(?<![\w$])(?P<name>[A-Za-z_$][\w$]*)\s*(?:"
        r"(?<![=!<>])=(?!=|>)|\+=|-=|\*=|/=|%=|&&=|\|\|=|\?\?=|\+\+|--)"
    )
    destructuring_assignment = re.compile(
        r"[\[{][^\[\]{}\n]*\b(?P<name>[A-Za-z_$][\w$]*)\b"
        r"[^\[\]{}\n]*[\]}]\s*=(?!=|>)"
    )
    iteration_assignment = re.compile(
        r"\bfor\s*\(\s*(?:(?:const|let|var)\s+)?"
        r"(?P<name>[A-Za-z_$][\w$]*)\s+(?:of|in)\b"
    )
    for line_number, code_line in enumerate(code_lines, 1):
        scope = line_scopes.get(line_number, module)
        for assignment in assignment_pattern.finditer(code_line):
            if (line_number, assignment.start("name")) in declaration_assignment_offsets:
                continue
            assignments.setdefault((scope, assignment.group("name")), []).append(
                (line_number, offsets[line_number - 1] + assignment.start("name"))
            )
        for assignment in destructuring_assignment.finditer(code_line):
            assignments.setdefault((scope, assignment.group("name")), []).append(
                (line_number, offsets[line_number - 1] + assignment.start("name"))
            )
        for assignment in iteration_assignment.finditer(code_line):
            assignments.setdefault((scope, assignment.group("name")), []).append(
                (line_number, offsets[line_number - 1] + assignment.start("name"))
            )

    candidates: dict[tuple[str, str], tuple[str, int, int, int]] = {}
    for key, entries in declarations.items():
        if len(entries) == 1 and entries[0][0]:
            event_name, declaration_line, declaration_offset = entries[0]
            line = code_lines[declaration_line - 1]
            declaration_column = declaration_offset - offsets[declaration_line - 1]
            depth = brace_depths[declaration_line - 1] + (
                line[:declaration_column].count("{")
                - line[:declaration_column].count("}")
            )
            candidates[key] = (event_name, declaration_line, declaration_offset, depth)

    dispatches: dict[tuple[str, str, int, int], str] = {}
    for line_number, code_line in enumerate(code_lines, 1):
        scope = line_scopes.get(line_number, module)
        for call in HeuristicAnalyzer.CALL_PATTERN.finditer(code_line):
            if call.group(1).rsplit(".", 1)[-1].replace("_", "").casefold() != "dispatchevent":
                continue
            absolute_end = offsets[line_number - 1] + call.end(1)
            argument_text = _javascript_fallback_call_arguments(
                argument_source, absolute_end, call_ends
            )
            if argument_text is None:
                continue
            arguments = _split_arguments(argument_text)
            if not arguments or not re.fullmatch(r"[A-Za-z_$][\w$]*", arguments[0].strip()):
                continue
            name = arguments[0].strip()
            key = (scope, name)
            binding = candidates.get(key)
            if binding is None:
                continue
            event_name, declaration_line, declaration_offset, declaration_depth = binding
            call_offset = offsets[line_number - 1] + call.start(1)
            call_depth = brace_depths[line_number - 1] + (
                code_line[:call.start(1)].count("{")
                - code_line[:call.start(1)].count("}")
            )
            if call_depth != declaration_depth:
                continue
            if (line_number, offsets[line_number - 1] + call.start(1)) <= (
                declaration_line, declaration_offset
            ):
                continue
            declaration_to_call = code_source[declaration_offset:call_offset]
            if re.search(r"=>|\bfunction\b|\bcatch\b", declaration_to_call):
                # The line-oriented fallback cannot prove parameter bindings
                # for expression-bodied callbacks or catch clauses. Do not
                # let an outer event binding cross those lexical boundaries.
                continue
            if any(
                written_offset < call_offset
                for _written_line, written_offset in assignments.get(key, ())
            ):
                continue
            # A write in a nested fallback scope could be a closure mutation;
            # invalidate the outer binding instead of guessing its target.
            if any(
                written_name == name
                and written_scope.startswith(scope + ".")
                for written_scope, written_name in assignments
            ):
                continue
            dispatches[(scope, name, line_number, call_offset)] = event_name
    return dispatches


def _javascript_setter_state(method: str) -> str:
    if len(method) > 3 and method.startswith("set") and method[3].isupper():
        return method[3].lower() + method[4:]
    return ""


def _javascript_call_is_awaited(line: str, call_start: int) -> bool:
    prefix = _mask_javascript_strings(line[:call_start]).rstrip()
    return bool(re.search(r"\bawait\s*$", prefix))


def _javascript_promise_continuations(arguments: Sequence[str], method: str) -> tuple[str, ...]:
    targets: list[str] = []
    for argument in arguments[:2 if method == "then" else 1]:
        if _mask_javascript_non_code(argument, mask_strings=False).lstrip().startswith("..."):
            break
        target = _javascript_static_callback_target(argument)
        if target:
            targets.append(target)
    return tuple(targets)


def _javascript_static_callback_target(expression: str) -> str:
    """Return a callback reference; a factory call is an immediate CALLS edge."""
    candidate = _mask_javascript_non_code(expression, mask_strings=False).strip()
    while candidate.startswith("(") and _javascript_fallback_group_ends(
        _mask_javascript_non_code(candidate)
    ).get(0) == len(candidate) - 1:
        candidate = candidate[1:-1].strip()
    if candidate in {"undefined", "null", "true", "false", "this", "super"}:
        return ""
    bound = re.fullmatch(
        r"([A-Za-z_$][\w$]*(?:\s*\.\s*[A-Za-z_$][\w$]*)*)"
        r"\s*\.\s*bind\s*\(\s*this\s*\)",
        candidate,
    )
    if bound:
        return re.sub(r"\s*\.\s*", ".", bound.group(1))
    if re.fullmatch(r"[A-Za-z_$][\w$]*(?:\s*\.\s*[A-Za-z_$][\w$]*)*", candidate):
        candidate = re.sub(r"\s*\.\s*", ".", candidate)
        return candidate
    return ""


def _javascript_class_member_target(
    target: str,
    scope: str,
    module: str,
    class_scopes: set[str] | frozenset[str] = frozenset(),
) -> str | None:
    """Resolve a statically referenced ``this.member`` inside a known class.

    ``this`` is lexical to the containing class instance.  The fallback
    analyzer has no AST receiver type, so it only rewrites the reference when
    the current scope has an exact class prefix collected from a class
    declaration.  A dynamic member (``this[key]``), a bare module/function
    scope, or an unknown class remains unresolved rather than being matched by
    a same-named symbol elsewhere in the repository.
    """

    if not target.startswith("this."):
        return None
    member = target[5:]
    if not re.fullmatch(r"[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*", member):
        return None
    prefix = scope
    while prefix and prefix.startswith(module + "."):
        if prefix in class_scopes:
            return f"{prefix}.{member}"
        if "." not in prefix[len(module) + 1 :]:
            break
        prefix = prefix.rsplit(".", 1)[0]
    return None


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


def _javascript_fallback_exception_observations(
    code: str, group_ends: dict[int, int]
) -> tuple[tuple[int, str, str], ...]:
    """Keep explicit constructed/narrowed exception types in lexical code."""
    name_pattern = r"[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*"
    observations: list[tuple[int, str, str]] = []
    for thrown in re.finditer(r"(?<![\w$.])throw\b", code):
        start = thrown.end()
        # A line break immediately after throw is illegal JavaScript.
        horizontal = re.match(r"[^\S\n\r\u2028\u2029]*", code[start:])
        start += len(horizontal.group(0)) if horizontal else 0
        if code[start:start + 1] == ":":
            continue
        group_end = group_ends.get(start)
        if group_end is not None and code[start] == "(":
            after_group = group_end + 1
            while after_group < len(code) and code[after_group].isspace():
                after_group += 1
            if code[after_group:after_group + 1] == "{":
                # A method named throw is not a throw statement.
                continue
        wrappers: list[int] = []
        while start < len(code) and code[start] == "(" and start in group_ends:
            wrappers.append(group_ends[start])
            start += 1
            while start < len(code) and code[start].isspace():
                start += 1
        constructed = re.match(rf"new\s+({name_pattern})(?![\w$.\[])", code[start:])
        exception = "<dynamic-exception>"
        if constructed:
            end = start + constructed.end()
            while end < len(code) and code[end].isspace():
                end += 1
            if end < len(code) and code[end] == "(":
                closing = group_ends.get(end)
                end = closing + 1 if closing is not None else -1
            if end >= 0:
                while wrappers:
                    while end < len(code) and code[end].isspace():
                        end += 1
                    if end != wrappers.pop():
                        end = -1
                        break
                    end += 1
            if end >= 0:
                tail = code[end:]
                whitespace = re.match(r"\s*", tail).group(0)
                following = tail[len(whitespace):]
                line_break = any(character in whitespace for character in "\n\r\u2028\u2029")
                continues = bool(following) and following[0] in ".([?+*/%<>=!&|^,-"
                if (
                    not following or following[0] in ";}"
                    or (line_break and not continues)
                ):
                    exception = constructed.group(1)
        observations.append((thrown.start(), exception, "RAISES"))

    catches: list[tuple[int, int, str]] = []
    group_starts = {closing: opening for opening, closing in group_ends.items()}
    for catch in re.finditer(r"(?<![\w$.])catch\s*\(", code):
        previous_end = catch.start() - 1
        while previous_end >= 0 and code[previous_end].isspace():
            previous_end -= 1
        try_start = group_starts.get(previous_end)
        if try_start is None or code[try_start] != "{":
            continue
        before_try = try_start
        while before_try > 0 and code[before_try - 1].isspace():
            before_try -= 1
        if code[max(0, before_try - 3):before_try] != "try":
            continue
        opening = catch.end() - 1
        closing = group_ends.get(opening)
        if closing is None:
            continue
        parameter = re.fullmatch(
            rf"\s*([A-Za-z_$][\w$]*)(?:\s*:\s*({name_pattern}))?\s*",
            code[opening + 1:closing],
        )
        body_start = closing + 1
        while body_start < len(code) and code[body_start].isspace():
            body_start += 1
        body_end = group_ends.get(body_start)
        if (
            parameter is None or body_end is None
            or code[body_start] != "{"
        ):
            continue
        catches.append((body_start, body_end, parameter.group(1)))
        # A TS catch annotation can legally be only any/unknown. A custom
        # annotation is not evidence of a runtime exception type; only an
        # explicit guard on the caught value contributes HANDLES below.

    if not catches:
        return tuple(dict.fromkeys(observations))

    # Identify callable/class bodies so a guard in a nested function cannot
    # borrow an enclosing catch parameter. Braces inside balanced parameters
    # are skipped by using their exact closing offset.
    callable_blocks: list[tuple[int, int]] = []
    for opening, closing in group_ends.items():
        if code[opening] != "(":
            continue
        body_start = closing + 1
        while body_start < len(code) and code[body_start].isspace():
            body_start += 1
        if code[body_start:body_start + 2] == "=>":
            body_start += 2
            while body_start < len(code) and code[body_start].isspace():
                body_start += 1
            is_callable = True
        else:
            name_end = opening
            while name_end > 0 and code[name_end - 1].isspace():
                name_end -= 1
            name_start = name_end
            while name_start > 0 and (
                code[name_start - 1].isalnum() or code[name_start - 1] in "_$"
            ):
                name_start -= 1
            preceding = code[name_start:name_end]
            is_callable = bool(
                preceding and preceding
                not in HeuristicAnalyzer.CONTROL_METHOD_NAMES | {"try"}
            )
        if is_callable and body_start in group_ends and code[body_start] == "{":
            callable_blocks.append((body_start, group_ends[body_start]))
    for match in re.finditer(r"=>\s*\{|\bclass\s+[A-Za-z_$][\w$]*[^;{}]*\{", code):
        opening = match.end() - 1
        if opening in group_ends:
            callable_blocks.append((opening, group_ends[opening]))

    for guard in re.finditer(r"(?<![\w$.])if\s*\(", code):
        opening = guard.end() - 1
        closing = group_ends.get(opening)
        if closing is None:
            continue
        condition_start, condition_end = opening + 1, closing
        while True:
            expression = code[condition_start:condition_end].strip()
            if not expression.startswith("("):
                break
            nested = condition_start + code[condition_start:condition_end].index("(")
            nested_end = group_ends.get(nested)
            if nested_end is None or code[nested_end + 1:condition_end].strip():
                break
            condition_start, condition_end = nested + 1, nested_end
        check = re.fullmatch(
            rf"\s*([A-Za-z_$][\w$]*)\s+instanceof\s+({name_pattern})\s*",
            code[condition_start:condition_end],
        )
        if check is None:
            continue
        boundaries = [
            (start, end, name) for start, end, name in catches
            if start < guard.start() < end
        ]
        if not boundaries:
            continue
        body_start, body_end, parameter = max(boundaries, key=lambda item: item[0])
        if parameter != check.group(1) or any(
            body_start < start < guard.start() < end
            for start, end in callable_blocks
        ):
            continue
        body = list(code[body_start + 1:body_end])
        for start, end in callable_blocks + [(a, b) for a, b, _ in catches]:
            if body_start < start < end < body_end:
                body[start - body_start - 1:end - body_start] = " " * (end - start + 1)
        catch_code = "".join(body)
        binding = re.escape(parameter)
        if re.search(
            rf"(?<![\w$.]){binding}\s*(?:=(?!=|>)|[+*/%&|^-]=|\+\+|--)"
            rf"|(?:\+\+|--)\s*{binding}\b"
            rf"|\b(?:const|let|var)\s+{binding}\b",
            catch_code,
        ) or re.search(
            rf"[\[{{][^;=\n]*\b{binding}\b[^;=\n]*[\]}}]\s*=",
            catch_code,
        ):
            continue
        guard_offset = condition_start + len(
            code[condition_start:condition_end]
        ) - len(code[condition_start:condition_end].lstrip())
        observations.append((guard_offset, check.group(2), "HANDLES"))
    return tuple(dict.fromkeys(observations))


def _javascript_class_bases(
    line: str, reference_targets: dict[str, str]
) -> tuple[tuple[str, str], ...]:
    """Extract ``extends``/``implements`` targets from a class header."""
    match = HeuristicAnalyzer.CLASS_HEADER_PATTERN.search(line)
    if not match:
        return ()
    tail = match.group("tail") or ""
    results: list[tuple[str, str]] = []
    extends = re.search(
        r"\bextends\s+([A-Za-z_$][\w$]*(?:\s*,\s*[A-Za-z_$][\w$]*)*)",
        tail,
    )
    if extends:
        for candidate in re.split(r"\s*,\s*", extends.group(1)):
            results.append((reference_targets.get(candidate, candidate), "INHERITS"))
    implements = re.search(
        r"\bimplements\s+([A-Za-z_$][\w$]*(?:\s*,\s*[A-Za-z_$][\w$]*)*)",
        tail,
    )
    if implements:
        for candidate in re.split(r"\s*,\s*", implements.group(1)):
            results.append((reference_targets.get(candidate, candidate), "IMPLEMENTS"))
    return tuple(dict.fromkeys(results))


def _javascript_decorator_routes(
    lines: Sequence[str], module: str, line_scopes: dict[int, str]
) -> tuple[tuple[str, str, int], ...]:
    """Infer simple NestJS controller routes in fallback mode."""
    controller_prefixes: dict[str, str] = {}
    controller_pattern = re.compile(
        r"(?:^|[;{}])\s*@Controller\s*\(\s*(?:([\"'])(.*?)\1)?\s*\)"
    )
    for index, line in enumerate(lines):
        match = controller_pattern.search(line)
        if not match:
            continue
        target = _decorated_heuristic_definition(lines, index, "class")
        if target is not None:
            _target_line, class_name = target
            controller_prefixes[class_name] = match.group(2) or ""

    routes: list[tuple[str, str, int]] = []
    route_pattern = re.compile(
        r"(?:^|[;{}])\s*@(Get|Post|Put|Patch|Delete|Options|Head)\s*"
        r"\(\s*(?:([\"'])(.*?)\2)?\s*\)",
        re.IGNORECASE,
    )
    for index, line in enumerate(lines):
        match = route_pattern.search(line)
        if not match:
            continue
        target = _decorated_heuristic_definition(lines, index, "method")
        if target is None:
            # A valid compact class can place the route decorator after the
            # class opening brace on the same line. The generic definition
            # matcher sees the class first, so use the conservative method
            # matcher and bind the result to that class scope.
            inline_method = _heuristic_method_match(line)
            class_match = HeuristicAnalyzer.CLASS_HEADER_PATTERN.search(line)
            if inline_method is None or class_match is None:
                continue
            if inline_method.start() < match.start():
                continue
            class_name = class_match.group(2)
            base_scope = line_scopes.get(index + 1, module)
            class_scope = (
                base_scope
                if base_scope.rsplit(".", 1)[-1] == class_name
                else f"{module}.{class_name}"
            )
            target_line, method_name = index + 1, inline_method.group(1)
            handler = f"{class_scope}.{method_name}"
        else:
            target_line, method_name = target
            handler = line_scopes.get(target_line, f"{module}.{method_name}")
        if handler.rsplit(".", 1)[-1] != method_name:
            handler = f"{handler}.{method_name}"
        parts = handler.split(".")
        class_name = parts[-2] if len(parts) >= 3 else ""
        path = join_api_paths(
            controller_prefixes.get(class_name, ""), match.group(3) or ""
        )
        route = canonical_api_route(match.group(1), path)
        if route:
            routes.append((route, handler, index + 1))
    return tuple(dict.fromkeys(routes))


def _decorated_heuristic_definition(
    lines: Sequence[str], decorator_index: int, expected_kind: str
) -> tuple[int, str] | None:
    """Find the declaration governed by a decorator.

    NestJS permits both the conventional two-line form and a compact
    same-line form (``@Get('/') read() { ... }``).  The fallback parser keeps
    the existing conservative next-line rule while checking the decorator
    line first.  A declaration on that line is returned with its original
    source line as evidence.
    """

    if 0 <= decorator_index < len(lines):
        matched = _heuristic_definition_match(lines[decorator_index])
        if matched and matched[0] == expected_kind:
            return decorator_index + 1, matched[1]
    return _next_heuristic_definition(lines, decorator_index + 1, expected_kind)


def _next_heuristic_definition(
    lines: Sequence[str], start_index: int, expected_kind: str
) -> tuple[int, str] | None:
    """Find the declaration immediately governed by a decorator."""
    for index in range(start_index, min(len(lines), start_index + 8)):
        stripped = lines[index].strip()
        if not stripped or stripped.startswith("@"):
            continue
        matched = _heuristic_definition_match(lines[index])
        if matched and matched[0] == expected_kind:
            return index + 1, matched[1]
        return None
    return None


def _mask_vue_expression(source: str) -> str | None:
    """Mask literal regex contents as well as strings and comments.

    The script fallback's shared masker leaves regex tokens visible. A Vue
    inline expression like ``/phase++/.test(text)`` must not invent a state
    mutation. Operand-position slashes start a regex; slashes after values
    and postfix updates remain division operators. Offsets stay unchanged.
    """
    code = _mask_javascript_non_code(source)
    visible = _mask_javascript_non_code(source, mask_strings=False)
    result = list(code)
    index = 0
    while index < len(code):
        if code[index] != "/":
            index += 1
            continue
        prefix = visible[max(0, index - 160):index].rstrip()
        regex_position = (
            not prefix
            or prefix[-1] in "=([{,:;!?&|+-*%^~"
            or prefix.endswith("=>")
            or re.search(r"\b(?:return|throw|case|void|typeof|delete|yield|await|in|of|instanceof)\s*$", prefix)
            or re.search(r"\b(?:if|while|for|with)\s*\([^()]*\)\s*$", prefix)
        ) and not prefix.endswith(("++", "--"))
        if not regex_position:
            index += 1
            continue
        end = index + 1
        escaped = False
        character_class = False
        while end < len(code):
            char = code[end]
            if char in "\r\n\u2028\u2029":
                return None
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == "[":
                character_class = True
            elif char == "]":
                character_class = False
            elif char == "/" and not character_class:
                break
            end += 1
        if end == len(code):
            return None
        end += 1
        while end < len(code) and code[end].isalpha():
            end += 1
        result[index:end] = " " * (end - index)
        index = end
    return "".join(result)


def _vue_template_relationships(
    vue: VueSource, path: str, module: str, file_hash: str, provenance: str,
    *, extra_state_bindings: dict[str, tuple[str, str]] | None = None,
) -> tuple[tuple[SymbolRecord, ...], tuple[EdgeRecord, ...], frozenset[str]]:
    """Bind template reads, model writes and inline events to setup state.

    Vue unwraps refs in templates. Mapping ``phase`` to ``phase.value`` keeps
    a page read connected to the script mutation of the same state resource.
    Plain text, literal attributes, scoped slot props and loop items are not
    script-state evidence. Unsupported local expression scopes stay unclaimed.
    """
    lines = vue.setup_code.splitlines()
    scopes = _heuristic_line_scopes(lines, module)
    code, _visible, _offsets, records, depth = _javascript_binding_context(lines, scopes, module)
    declarations, _functions = _javascript_binding_declarations(code, _visible, records, module)
    bindings: dict[str, str] = {}
    for match in re.finditer(
        r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*"
        r"(?:(?:Vue|vue)\.)?(ref|reactive|computed)\s*\(", code,
    ):
        name, kind = match.groups()
        if (
            _javascript_binding_scope(match.start(), records, module) == module
            and depth(match.start()) == 0
            and declarations.get(module, {}).get(name) == 1
        ):
            bindings[name] = kind
    options_states = collect_options_api_state(vue.script_code, module, setup_code=vue.setup_code)
    merged_state_bindings = dict(extra_state_bindings or {})
    merged_state_bindings.update({item.name: (item.target, item.kind) for item in options_states})
    bindings.update({name: kind for name, (_target, kind) in merged_state_bindings.items()})
    symbols: list[SymbolRecord] = []
    edges: list[EdgeRecord] = []
    # ``data()`` creates the component-owned state resource. Keep this
    # declaration edge separate from method writes so an Options API page can
    # be traced from initial state through an event and back to its template.
    for item in options_states:
        if item.kind == "options" and item.owner:
            edges.append(EdgeRecord(
                item.owner,
                item.target,
                "WRITES_STATE",
                path,
                item.line,
                file_hash,
                0.84,
                provenance + ":options-data",
            ))
    resolved_events: set[str] = set()
    event_counts: dict[str, int] = {}
    for observation in vue.expressions:
        if observation.event_attribute:
            event_key = f"event:{Path(path).as_posix()}:{observation.attribute_line}:{observation.event_attribute}"
            event_counts[event_key] = event_counts.get(event_key, 0) + 1
    for observation in vue.expressions:
        expression = _mask_vue_expression(observation.expression)
        if expression is None:
            continue
        shadowed = set(observation.shadowed)
        if observation.event_attribute:
            body = template_event_body(observation.expression, observation.shadowed)
            if body is None:
                continue
            shadowed = set(body.shadowed)
            expression = body.code
        if "*" in shadowed or re.search(
            r"=>|\b(?:function|class|const|let|var|catch)\b|\)\s*\{", expression,
        ):
            continue
        if observation.event_attribute and re.fullmatch(
            r"\s*[A-Za-z_$][\w$]*(?:\s*\.\s*[A-Za-z_$][\w$]*)*\s*", expression,
        ):
            # A method reference is bound by the existing handler resolver;
            # it is not an anonymous function that reads state on an event.
            continue
        model_target = re.fullmatch(
            r"\s*([A-Za-z_$][\w$]*(?:\s*\.\s*[A-Za-z_$][\w$]*)*)\s*", expression,
        )
        accesses: list[EdgeRecord] = []
        handler_name = inline_event_handler_name(observation)
        source_symbol = f"{module}.{handler_name}" if observation.event_attribute else module
        for match in re.finditer(
            r"(?<![\w$.])[A-Za-z_$][\w$]*(?:\s*(?:\?\.|\.)\s*[A-Za-z_$][\w$]*)*", expression,
        ):
            target = re.sub(r"\s+", "", match.group()).replace("?.", ".")
            root, separator, suffix = target.partition(".")
            kind = bindings.get(root)
            if not kind or root in shadowed:
                continue
            tail = expression[match.end():]
            if re.match(r"\s*\(", tail):
                continue
            if (
                not separator and re.match(r"\s*:", tail)
                and expression[:match.start()].rstrip().endswith(("{", ","))
            ):
                continue
            if kind in {"ref", "computed"}:
                target = root + ".value" + ("." + suffix if separator else "")
            if root in merged_state_bindings:
                target = merged_state_bindings[root][0] + target[len(root):]
            operation = None
            if observation.event_attribute and "?." not in match.group():
                assigned = re.match(
                    r"\s*((?:\*\*|>>>|<<|>>|&&|\|\||\?\?|[+\-*/%&|^])=|=(?!=|>))", tail,
                )
                updated = re.match(r"[^\S\r\n\u2028\u2029]*(\+\+|--)", tail)
                prefixed = re.search(r"(\+\+|--)\s*$", expression[:match.start()])
                operation = assigned.group(1) if assigned else updated.group(1) if updated else prefixed.group(1) if prefixed else None
            types = [] if operation == "=" else ["READS_STATE"]
            if observation.model and model_target and kind not in {"computed", "options-computed"}:
                types.append("WRITES_STATE")
            if operation and kind not in {"computed", "options-computed"}:
                types.append("WRITES_STATE")
            if kind == "options-computed" and "READS_STATE" in types:
                computed = next(
                    (item for item in options_states
                     if item.name == root and item.kind == "options-computed"),
                    None,
                )
                if computed is not None:
                    edges.append(EdgeRecord(
                        source_symbol, computed.owner, "CALLS", path,
                        observation.line_at(match.start()), file_hash, 0.8,
                        provenance + ":template-computed-execution",
                    ))
            if kind == "options-computed":
                computed = next(
                    (item for item in options_states
                     if item.name == root and item.kind == "options-computed"),
                    None,
                )
                # A writable Options computed is a component property whose
                # assignment executes its setter.  Keep the getter read edge
                # above, and record both the property write and the explicit
                # setter call for v-model and inline assignments.  Readonly
                # computed values remain fail-closed.
                if computed is not None and computed.setter_owner and not separator and (
                    (observation.model and model_target) or operation
                ):
                    if "WRITES_STATE" not in types:
                        types.append("WRITES_STATE")
                    edges.append(EdgeRecord(
                        source_symbol, computed.setter_owner, "CALLS", path,
                        observation.line_at(match.start()), file_hash, 0.84,
                        provenance + ":template-computed-setter",
                    ))
            for edge_type in types:
                accesses.append(EdgeRecord(
                    source_symbol, target, edge_type, path,
                    observation.line_at(match.start()),
                    file_hash, 0.84,
                    provenance + (":template-event-state" if observation.event_attribute else ":template-state"),
                ))
        edges.extend(accesses)
        if observation.event_attribute and accesses:
            symbols.append(SymbolRecord(
                handler_name, source_symbol, "function", path, observation.attribute_line,
                observation.line + len(observation.source_line_starts), file_hash,
                0.84, provenance + ":template-inline-event",
            ))
            edges.append(EdgeRecord(
                module, source_symbol, "BINDS_EVENT", path, observation.attribute_line,
                file_hash, 0.84, provenance + ":template-inline-event",
            ))
            body = expression.strip()
            if body.startswith("{") and body.endswith("}"):
                body = body[1:-1].strip()
            static_event = re.fullmatch(r"(?:@|v-on:)[A-Za-z_$][\w:$-]*(?:\.[\w-]+)*", observation.event_attribute)
            simple_update = re.fullmatch(
                r"(?:(?:\+\+|--)\s*[A-Za-z_$][\w$]*(?:\s*\.\s*[A-Za-z_$][\w$]*)*|"
                r"[A-Za-z_$][\w$]*(?:\s*\.\s*[A-Za-z_$][\w$]*)*\s*(?:\+\+|--))\s*;?", body,
            )
            if static_event and simple_update and any(edge.edge_type == "WRITES_STATE" for edge in accesses):
                resolved_events.add(f"event:{Path(path).as_posix()}:{observation.attribute_line}:{observation.event_attribute}")
    # The existing unresolved identity has no source column. Two elements
    # on one line can share it; resolving one must not hide the other.
    return tuple(symbols), tuple(_unique_edges(edges)), frozenset(
        key for key in resolved_events if event_counts.get(key) == 1
    )


class _VueFallbackEventScanner(HTMLParser):
    """Locate real template attributes without an optional native grammar."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.template_depth = 0
        self.observations: list[tuple[int, str, str, bool]] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag == "template":
            self.template_depth += 1
        if self.template_depth:
            self._observe(self.get_starttag_text(), self.getpos()[0])

    def handle_startendtag(self, tag: str, attrs) -> None:
        if self.template_depth:
            self._observe(self.get_starttag_text(), self.getpos()[0])

    def handle_endtag(self, tag: str) -> None:
        if tag == "template" and self.template_depth:
            self.template_depth -= 1

    def _observe(self, raw: str, line: int) -> None:
        tag = re.match(r"<[\w:-]+", raw)
        if tag is None:
            return
        index = tag.end()
        while index < len(raw):
            if raw[index].isspace():
                index += 1
                continue
            if raw[index] in "/>":
                break
            attribute = re.match(r"[^\s\"'<>/=]+", raw[index:])
            if attribute is None:
                break
            start = index
            name = attribute.group(0)
            index += len(name)
            while index < len(raw) and raw[index].isspace():
                index += 1
            expression = ""
            complete = True
            if index < len(raw) and raw[index] == "=":
                index += 1
                while index < len(raw) and raw[index].isspace():
                    index += 1
                if index < len(raw) and raw[index] in "\"'":
                    quote = raw[index]
                    closing = raw.find(quote, index + 1)
                    if closing == -1:
                        complete = False
                        index = len(raw)
                    else:
                        expression = raw[index + 1:closing]
                        index = closing + 1
                else:
                    value = re.match(r"[^\s>]+", raw[index:])
                    if value:
                        expression = value.group(0)
                        index += len(expression)
                    else:
                        complete = False
            if name.startswith("@") or name.startswith("v-on:"):
                self.observations.append((
                    line + raw.count("\n", 0, start), name, html.unescape(expression), complete,
                ))
            if not complete:
                break


def _vue_fallback_event_observations(source: str) -> tuple[tuple[int, str, str, bool], ...]:
    scanner = _VueFallbackEventScanner()
    scanner.feed(source)
    # HTMLParser buffers an unfinished opening tag; keep its event as an
    # unresolved boundary instead of guessing a handler from its partial text.
    if scanner.template_depth and scanner.rawdata:
        scanner._observe(scanner.rawdata, scanner.getpos()[0])
    scanner.close()
    return tuple(scanner.observations)


def _jsx_fallback_event_handlers(line: str) -> tuple[str, ...]:
    """Extract static JSX event targets without parsing arbitrary JSX.

    The expression is bounded by one brace pair on the same source line. A
    multiline JSX expression remains unresolved for the strict investigation
    layer instead of being guessed from incomplete text.
    """
    handlers: list[str] = []
    for match in re.finditer(
        r"\bon[A-Z][A-Za-z0-9_$]*\s*=\s*\{([^{}]*)\}", line
    ):
        for candidate in _explicit_event_call_targets(match.group(1).strip()):
            if candidate not in handlers:
                handlers.append(candidate)
    return tuple(handlers)


def _jsx_fallback_event_handlers_in_source(
    source: str,
) -> tuple[tuple[int, str], ...]:
    """Extract conservative JSX event targets, including multiline values.

    The fallback index has no JSX grammar on some managed workstations. A
    line regex cannot see ``onClick={\n  () => save()\n}``, but treating the
    whole expression as a handler would be even worse. This scanner only
    accepts a balanced brace expression and delegates target extraction to
    the same explicit-call rules used by the single-line parser. Unclosed or
    malformed expressions are deliberately ignored so strict exploration can
    report them as unresolved evidence.
    """
    return tuple(
        (line, target)
        for line, _attribute, expression, complete in _jsx_fallback_event_observations(source)
        if complete
        for target in _explicit_event_call_targets(expression)
    )


def _jsx_fallback_event_observations(
    source: str,
) -> tuple[tuple[int, str, str, bool], ...]:
    """Return JSX event attributes and whether their brace value is complete."""
    results: list[tuple[int, str, str, bool]] = []
    scan_source = _mask_javascript_non_code(source)
    attribute = re.compile(r"\bon([A-Z][A-Za-z0-9_$]*)\s*=\s*")
    index = 0
    while True:
        match = attribute.search(scan_source, index)
        if match is None:
            break
        name = "on" + match.group(1)
        value_start = match.end()
        line = source.count("\n", 0, match.start()) + 1
        if value_start >= len(scan_source) or scan_source[value_start] != "{":
            index = value_start
            continue
        value_end = _balanced_javascript_group_end(scan_source, value_start)
        if value_end is None:
            results.append((line, name, "", False))
            index = value_start + 1
            continue
        expression = scan_source[value_start + 1 : value_end - 1].strip()
        results.append((line, name, expression, True))
        index = value_end
    return tuple(results)


def _javascript_fallback_group_ends(masked: str) -> dict[int, int]:
    """Pair balanced lexical delimiters once, including multiline calls."""
    stack: list[tuple[str, int]] = []
    matching = {"(": ")", "[": "]", "{": "}"}
    ends: dict[int, int] = {}
    for index, character in enumerate(masked):
        if character in matching:
            stack.append((character, index))
        elif character in {"}", "]", ")"}:
            if not stack or matching[stack[-1][0]] != character:
                # Malformed delimiters are not evidence for a complete call.
                stack.clear()
                continue
            opening, start = stack.pop()
            ends[start] = index
    return ends


def _javascript_fallback_call_arguments(
    source: str, start: int, argument_ends: dict[int, int]
) -> str | None:
    # The source retains string literals but has comments blanked. Reuse the
    # full-file delimiter map so a call can span lines without scanning the
    # remainder of the file again for every callee.
    while start < len(source) and source[start].isspace():
        start += 1
    if start >= len(source) or source[start] != "(":
        return None
    end = argument_ends.get(start)
    return source[start + 1:end] if end is not None else None


def _balanced_javascript_group_end(source: str, start: int) -> int | None:
    """Return the exclusive end of a balanced ``{...}`` group.

    Strings and template literals are skipped so braces in a URL or string
    interpolation do not terminate the JSX expression early. This is a
    bounded lexical helper, not a JavaScript parser; syntax errors remain
    unresolved rather than being converted into graph edges.
    """
    if start >= len(source) or source[start] != "{":
        return None
    depth = 0
    quote = ""
    escaped = False
    for index in range(start, len(source)):
        character = source[index]
        if quote:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == quote:
                quote = ""
            continue
        if character in {"'", '"', "`"}:
            quote = character
            continue
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return index + 1
    return None


def _mask_javascript_non_code(source: str, *, mask_strings: bool = True) -> str:
    """Blank comments and optionally strings, preserving offsets/newlines."""
    # ``HeuristicAnalyzer`` addresses the masked text with line numbers from
    # ``source.splitlines()``. Preserve every boundary recognized by that API,
    # including JavaScript's U+2028/U+2029 line separators inside strings.
    splitline_boundaries = {
        "\n",
        "\r",
        "\v",
        "\f",
        "\x1c",
        "\x1d",
        "\x1e",
        "\x85",
        "\u2028",
        "\u2029",
    }

    def masked(character: str) -> str:
        return character if character in splitline_boundaries else " "

    result = list(source)
    quote = ""
    escaped = False
    index = 0
    while index < len(source):
        character = source[index]
        if quote:
            if mask_strings:
                result[index] = masked(character)
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == quote:
                quote = ""
            index += 1
            continue
        if character in {"'", '"', "`"}:
            quote = character
            if mask_strings:
                result[index] = " "
            index += 1
            continue
        if character == "/" and index + 1 < len(source):
            next_character = source[index + 1]
            if next_character == "/":
                result[index] = result[index + 1] = " "
                index += 2
                while index < len(source) and source[index] not in {
                    "\n",
                    "\r",
                    "\u2028",
                    "\u2029",
                }:
                    result[index] = masked(source[index])
                    index += 1
                continue
            if next_character == "*":
                result[index] = result[index + 1] = " "
                index += 2
                while index < len(source):
                    result[index] = masked(source[index])
                    if source[index] == "*" and index + 1 < len(source) and source[index + 1] == "/":
                        result[index + 1] = " "
                        index += 2
                        break
                    index += 1
                continue
        index += 1
    return "".join(result)


def _mask_system_non_code(
    line: str,
    in_block_comment: bool,
    language: str,
    *,
    mask_strings: bool = True,
    raw_end: str | None = None,
    quote_state: str | None = None,
) -> tuple[str, bool, str | None, str | None]:
    """Blank strings/comments for conservative Go/Rust/C semantic regexes.

    ``SystemsAnalyzer`` intentionally remains a bounded lexical fallback.  It
    must nevertheless never promote words inside a diagnostic string or a
    comment into state/event edges.  Offsets are preserved so the resulting
    evidence still points at the original source line.  This helper does not
    try to parse raw strings, macros, or interpolation; those constructs remain
    non-semantic rather than being guessed.
    """
    result = list(line)
    quote = quote_state or ""
    escaped = False
    index = 0
    while index < len(line):
        if raw_end is not None:
            end = line.find(raw_end, index)
            limit = len(line) if end < 0 else end + len(raw_end)
            for position in range(index, limit):
                result[position] = " "
            index = limit
            if end >= 0:
                raw_end = None
            continue
        character = line[index]
        if in_block_comment:
            result[index] = " "
            if character == "*" and index + 1 < len(line) and line[index + 1] == "/":
                result[index + 1] = " "
                index += 2
                in_block_comment = False
                continue
            index += 1
            continue
        if quote:
            if mask_strings:
                result[index] = " "
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == quote:
                quote = ""
            index += 1
            continue
        # Go raw strings use backticks; Rust/C++ raw literals still contain a
        # quoted body that is conservatively treated as non-code here.  We do
        # not attempt interpolation or delimiter parsing in the regex fallback.
        if language == "rust" and character == "'":
            lifetime = re.match(r"'[A-Za-z_][A-Za-z0-9_]*", line[index:])
            if lifetime and (index + lifetime.end() == len(line)
                             or line[index + lifetime.end()] != "'"):
                # 'a / '_ / 'static and loop labels are identifiers, not
                # multiline character literals. Keep real 'a' / '\\n' masked.
                index += lifetime.end()
                continue
        if character in {"'", '"', "`"}:
            quote = character
            if mask_strings:
                result[index] = " "
            index += 1
            continue
        if language == "rust":
            raw = re.match(r"(?:br|r)(?P<hashes>#{0,16})\"", line[index:])
            if raw:
                hashes = raw.group("hashes")
                raw_end = '"' + hashes
                prefix_end = index + raw.end()
                for position in range(index, prefix_end):
                    result[position] = " "
                index = prefix_end
                continue
        if language == "cpp":
            raw = re.match(r'(?:u8)?R"(?P<delimiter>[^\s()\\]{0,16})\(', line[index:])
            if raw:
                delimiter = raw.group("delimiter")
                raw_end = ")" + delimiter + '"'
                prefix_end = index + raw.end()
                for position in range(index, prefix_end):
                    result[position] = " "
                index = prefix_end
                continue
        if character == "/" and index + 1 < len(line):
            next_character = line[index + 1]
            if next_character == "/":
                result[index:] = [" "] * (len(line) - index)
                break
            if next_character == "*":
                result[index] = result[index + 1] = " "
                in_block_comment = True
                index += 2
                continue
        index += 1
    return "".join(result), in_block_comment, raw_end, (quote or None)


def _explicit_event_call_targets(expression: str, *, allow_reference: bool = True) -> tuple[str, ...]:
    """Return direct handler names or explicit call targets from an expression."""
    direct = _javascript_static_callback_target(expression) if allow_reference else ""
    if direct:
        return (direct,)
    code = _mask_javascript_non_code(expression)
    group_ends = _javascript_fallback_group_ends(code)
    handlers: list[str] = []
    calls = tuple(re.finditer(
        r"(?<![A-Za-z0-9_$\.])"
        r"([A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*)\s*\(",
        code,
    ))
    call_openings = {
        call.end() - 1 for call in calls
        if call.group(1) not in HeuristicAnalyzer.NON_CALL_KEYWORDS
    }
    for call in calls:
        called = call.group(1)
        if called in HeuristicAnalyzer.NON_CALL_KEYWORDS or re.search(r"\b(?:new|function)\s*$", code[:call.start()]):
            continue
        end = group_ends.get(call.end() - 1)
        if end is None or code[end + 1:].lstrip().startswith("{"):
            continue
        bound_target = _javascript_static_callback_target(code[call.start():end + 1])
        if bound_target:
            # A bind call creates a function; inside a wrapper it does not
            # execute the handler unless the resulting function is called.
            # Only unwrap parentheses that enclose this exact bind expression,
            # never arguments of another call such as wrap(handler.bind(this)).
            start = call.start()
            after = end + 1
            while True:
                before = start - 1
                while before >= 0 and code[before].isspace():
                    before -= 1
                while after < len(code) and code[after].isspace():
                    after += 1
                if before < 0 or code[before] != "(" or group_ends.get(before) != after:
                    break
                prefix = code[:before].rstrip()
                if before in call_openings or (prefix and prefix[-1] in ").]"):
                    break
                start = before
                after += 1
            invoked = (
                after < len(code)
                and code[after] == "("
                and after in group_ends
            )
            if invoked and bound_target not in handlers:
                handlers.append(bound_target)
            continue
        # ``handler.bind(other)`` is dynamic; never expose ``handler.bind``
        # as if it were the event handler itself.
        if called.rsplit(".", 1)[-1] == "bind":
            continue
        if called not in handlers:
            handlers.append(called)
    for member in re.finditer(
        r"(?:&&|\|\||\?\?)\s*([A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)+)"
        r"(?![\w$.]|\s*[\[(])",
        code,
    ):
        target = member.group(1)
        if allow_reference and target not in handlers:
            handlers.append(target)
    return tuple(handlers)


def _javascript_fallback_reference_bindings(
    lines: Sequence[str],
    *,
    line_scopes: dict[int, str],
    module: str,
    reference_targets: dict[str, str],
    external_return_bindings: dict[str, dict[str, str]] | None = None,
    include_local_returns: bool = True,
) -> dict[str, dict[str, str]]:
    """Resolve conservative local aliases used by JS/TS fallback analysis.

    The useful case is a composable return value being destructured at the
    call site, for example ``const { submit: confirm } = usePayment()``.
    This is lexical evidence tied to the imported function target; it does not
    merge same-named properties from unrelated composables or infer dynamic
    object spreads.
    """
    code, visible, offsets, records, depth = _javascript_binding_context(lines, line_scopes, module)
    returns = dict(external_return_bindings or {})
    if include_local_returns:
        returns.update(_javascript_fallback_return_bindings(lines, line_scopes=line_scopes, module=module))
    declarations, functions = _javascript_binding_declarations(code, visible, records, module)

    def scope_at(offset: int) -> str:
        return _javascript_binding_scope(offset, records, module)

    candidates: list[tuple[str, str, str, str, int]] = []
    alias_names: set[str] = set()
    for match in re.finditer(r"\b(?:const|let|var)\s+(\{[^{}]*\}|[A-Za-z_$][\w$]*)", code):
        scope = scope_at(match.start())
        binding = visible[match.start(1):match.end(1)]
        if not binding.startswith("{"):
            continue
        pairs = _javascript_static_object_pairs(binding)
        # Even unsupported patterns shadow outer aliases; never inherit a
        # parent's target through a dynamic/default/rest destructuring.
        names = {alias for _prop, alias in pairs} if pairs is not None else set(re.findall(r"[A-Za-z_$][\w$]*", binding))
        for alias in names:
            alias_names.add(alias)
        callee = re.match(r"\s*=\s*([A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*)\s*\(", code[match.end():])
        if pairs is not None and callee:
            for prop, alias in pairs:
                candidates.append((scope, alias, prop, callee.group(1), match.start()))

    local: dict[str, dict[str, str]] = {
        scope: {name: "" for name in names if name in alias_names}
        for scope, names in declarations.items()
    }
    for scope, alias, prop, callee, offset in candidates:
        expected_depth = depth(records[scope][0]) + 1 if scope in records else 0
        if declarations[scope].get(alias) != 1 or depth(offset) != expected_depth:
            continue
        # Reassignments, including writes in closures, invalidate a binding.
        if re.search(rf"(?<![\w$.]){re.escape(alias)}\s*(?:=(?!=|>)|\+=|-=|\+\+|--)", code):
            continue
        if (callee == "require" and scope == module and alias in reference_targets
                and "require" not in declarations.get(module, {}) and "require" not in reference_targets
                and not re.search(r"(?<![\w$.])require\s*=(?!=|>)", code)):
            # A static CommonJS import is already proven by the shared import
            # parser. Do not erase it as an unknown composable object return.
            local[scope][alias] = reference_targets[alias]
            continue
        root, separator, suffix = callee.partition(".")
        target = ""
        parent = scope
        while parent:
            if root in declarations.get(parent, {}):
                if declarations[parent][root] == 1:
                    target = functions.get(parent, {}).get(root, "")
                break
            if parent == module:
                target = reference_targets.get(root, "")
                break
            parent = parent.rsplit(".", 1)[0]
        if separator and target:
            target += "." + suffix
        proven = returns.get(target, {}).get(prop, "")
        if proven:
            local[scope][alias] = proven

    result: dict[str, dict[str, str]] = {}
    for scope in set(line_scopes.values()) | {module}:
        chain: list[str] = []
        parent = scope
        while parent:
            chain.append(parent)
            if parent == module:
                break
            parent = parent.rsplit(".", 1)[0]
        merged: dict[str, str] = {}
        for parent in reversed(chain):
            merged.update(local.get(parent, {}))
        result[scope] = merged
    return result


def _javascript_fallback_return_bindings(
    lines: Sequence[str],
    *,
    line_scopes: dict[int, str],
    module: str,
    value_bindings: dict[str, dict[str, str]] | None = None,
) -> dict[str, dict[str, str]]:
    """Collect statically returned object properties for JS/TS fallback.

    Only a literal object with simple identifier values is accepted.  The
    value must name a function declared in the same lexical scope, which keeps
    ``return { submit }`` tied to that composable and prevents same-named
    functions in another module from being selected by spelling alone.
    An explicit value_bindings map restricts collection to separately proven
    state values; those values never enter the callable binding map.
    """
    code, visible, offsets, records, depth = _javascript_binding_context(lines, line_scopes, module)
    groups = _javascript_fallback_group_ends(code)
    observations: dict[str, list[re.Match[str]]] = {}
    for match in re.finditer(r"(?<![\w$.])return\b", code):
        scope = _javascript_binding_scope(match.start(), records, module)
        observations.setdefault(scope, []).append(match)
    returned: dict[str, dict[str, str]] = {}
    declarations, functions = _javascript_binding_declarations(code, visible, records, module)
    stability: dict[str, bool] = {}

    def stable(target: str) -> bool:
        if target in stability:
            return stability[target]
        start, _end, name, _parameters, declaration = records[target]
        if name == "default":
            stability[target] = "=>" in declaration and not re.search(r"\basync\b", declaration)
            return stability[target]
        writes = list(re.finditer(
            rf"(?<![\w$.]){re.escape(name)}\s*(?:=(?!=|>)|\+=|-=|\+\+|--)", code
        ))
        if re.search(r"\bfunction\s+" + re.escape(name) + r"\b", declaration):
            stability[target] = not writes
            return stability[target]
        # Only the const initializer may write a returned arrow binding.
        initializer = re.search(r"\bconst\s+" + re.escape(name) + r"\s*=", declaration)
        if initializer is None or len(writes) != 1:
            stability[target] = False
            return False
        # ``start`` is the arrow body offset, not the declaration offset.
        # The sole write must occur before that body and must be the initializer.
        stability[target] = writes[0].end() <= start
        return stability[target]

    def collect_properties(scope: str, start: int, value: str, return_offset: int) -> dict[str, str]:
        value = value.strip().rstrip(";").strip()
        if value.startswith("(") and value.endswith(")"):
            value = value[1:-1].strip()
        pairs = _javascript_static_object_pairs(value)
        if pairs is None:
            return {}
        properties: dict[str, str] = {}
        for prop, name in pairs:
            parent = scope
            target = ""
            while parent:
                if name in declarations.get(parent, {}):
                    if declarations[parent][name] == 1:
                        target = (
                            value_bindings.get(parent, {}).get(name, "")
                            if value_bindings is not None
                            else functions.get(parent, {}).get(name, "")
                        )
                    break
                if parent == module:
                    break
                parent = parent.rsplit(".", 1)[0]
            if not target:
                continue
            if value_bindings is not None:
                properties[prop] = target
                continue
            if not stable(target):
                continue
            parent_scope = target.rsplit(".", 1)[0]
            expected_depth = depth(records[parent_scope][0]) + 1 if parent_scope in records else 0
            child_start, _child_end, _child_name, _child_params, child_declaration = records[target]
            if depth(child_start) != expected_depth:
                continue
            if "=>" in child_declaration and child_start >= return_offset:
                continue
            properties[prop] = target
        return properties

    # Concise arrow composables: ``const usePayment = () => ({ submit })``.
    for scope, (start, _end, _name, _parameters, declaration) in records.items():
        if "=>" not in declaration or re.search(r"=>\s*\{|\basync\b", declaration):
            continue
        properties = collect_properties(scope, start, declaration.split("=>", 1)[1], start)
        if properties and stable(scope):
            returned[scope] = properties

    for scope, matches in observations.items():
        if len(matches) != 1 or scope not in records or scope in returned:
            continue
        start, end, _name, _parameters, declaration = records[scope]
        match = matches[0]
        if re.search(r"\basync\b|function\s*\*", declaration):
            continue
        literal = re.match(r"[^\S\n\r]*\{", code[match.end():])
        if not literal or depth(match.start()) != depth(start) + 1:
            continue
        opening = match.end() + literal.end() - 1
        closing = groups.get(opening)
        if closing is None or code[closing + 1:end].strip(" \t\r\n;"):
            continue
        line_start = offsets[bisect_right(offsets, match.start()) - 1]
        before = code[max(line_start, start + 1):match.start()].strip()
        if before:
            continue
        properties = collect_properties(scope, start, visible[opening:closing + 1], match.start())
        if properties and stable(scope):
            returned[scope] = properties
            if "export default" in declaration:
                returned[f"{module}.default"] = properties
    return returned


def _javascript_static_object_pairs(value: str) -> tuple[tuple[str, str], ...] | None:
    """Accept identifier shorthand/pairs; reject spreads, defaults and duplicates."""
    value = value.strip()
    if not value.startswith("{") or not value.endswith("}"):
        return None
    parts = value[1:-1].split(",")
    if parts and not parts[-1].strip():
        parts.pop()
    result: list[tuple[str, str]] = []
    names: set[str] = set()
    for part in parts:
        match = re.fullmatch(r"\s*([A-Za-z_$][\w$]*)(?:\s*:\s*([A-Za-z_$][\w$]*))?\s*", part)
        if not match or match.group(1) in names:
            return None
        names.add(match.group(1))
        result.append((match.group(1), match.group(2) or match.group(1)))
    return tuple(result)


def _javascript_binding_context(lines: Sequence[str], line_scopes: dict[int, str], module: str):
    """Bound the supported lexical syntax without requiring native grammars."""
    source = "\n".join(lines)
    code = _mask_javascript_non_code(source)
    visible = _mask_javascript_non_code(source, mask_strings=False)
    groups = _javascript_fallback_group_ends(code)
    offsets = [0]
    offsets.extend(match.end() for match in re.finditer("\n", code))
    opens = [index for index, char in enumerate(code) if char == "{"]
    closes = [index for index, char in enumerate(code) if char == "}"]

    def depth(offset: int) -> int:
        return bisect_right(opens, offset - 1) - bisect_right(closes, offset - 1)

    records: dict[str, tuple[int, int, str, str, str]] = {}
    invalid: set[str] = set()
    for line_number, line in enumerate(code.splitlines(), 1):
        function = re.search(r"\bfunction\s+([A-Za-z_$][\w$]*)\s*\(([^)]*)\)\s*\{", line)
        arrow = re.search(r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s+)?(?:\(([^)]*)\)|([A-Za-z_$][\w$]*))\s*=>\s*\{", line)
        arrow_expression = re.search(
            r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*"
            r"(?:async\s+)?(?:\(([^)]*)\)|([A-Za-z_$][\w$]*))\s*=>\s*(?!\{)(.+)$",
            line,
        )
        default_arrow = re.search(
            r"\bexport\s+default\s+(?:async\s+)?(?:\(([^)]*)\)|([A-Za-z_$][\w$]*))\s*=>\s*\{",
            line,
        )
        default_expression = re.search(
            r"\bexport\s+default\s+(?:async\s+)?(?:\(([^)]*)\)|([A-Za-z_$][\w$]*))\s*=>\s*(?!\{)(.+)$",
            line,
        )
        match = function or arrow or arrow_expression or default_arrow or default_expression
        if not match or len(re.findall(r"\bfunction\b|=>", line)) > 1:
            continue
        is_default = match is default_arrow or match is default_expression
        is_expression = match is arrow_expression or match is default_expression
        name = "default" if is_default else match.group(1)
        declaration_offset = offsets[line_number - 1] + match.start()
        containing = [
            (record[0], scope)
            for scope, record in records.items()
            if record[0] <= declaration_offset < record[1]
        ]
        parent_scope = max(containing)[1] if containing else module
        qualified = f"{parent_scope}.{name}"
        if is_expression:
            expression_group = 3 if is_default else 4
            start = offsets[line_number - 1] + match.start(expression_group)
            end = offsets[line_number - 1] + len(line)
        else:
            start = offsets[line_number - 1] + match.end() - 1
            end = groups.get(start)
        if end is None:
            continue
        if qualified in records:
            invalid.add(qualified)
        if is_default:
            parameters = match.group(1) or match.group(2) or ""
        elif match is function:
            parameters = match.group(2) or ""
        else:
            parameters = match.group(2) or match.group(3) or ""
        records[qualified] = (start, end, name, parameters, line)
    for qualified in invalid:
        records.pop(qualified, None)
    return code, visible, offsets, records, depth


def _javascript_binding_scope(offset: int, records: dict, module: str) -> str:
    """Locate a body by offsets; a function declaration belongs to its parent."""
    containing = [(record[0], scope) for scope, record in records.items() if record[0] <= offset < record[1]]
    return max(containing)[1] if containing else module


def _javascript_binding_declarations(code: str, visible: str, records: dict, module: str):
    declarations: dict[str, dict[str, int]] = {}
    functions: dict[str, dict[str, str]] = {}

    def declare(scope: str, name: str) -> None:
        bucket = declarations.setdefault(scope, {})
        bucket[name] = bucket.get(name, 0) + 1

    for scope, (_start, _end, name, parameters, _declaration) in records.items():
        functions.setdefault(scope.rsplit(".", 1)[0], {})[name] = scope
        for parameter in re.findall(r"[A-Za-z_$][\w$]*", parameters):
            declare(scope, parameter)
    record_by_start = {record[0]: scope for scope, record in records.items()}
    for match in re.finditer(r"\bfunction\s+([A-Za-z_$][\w$]*)|\b(?:const|let|var)\s+(\{[^{}]*\}|[A-Za-z_$][\w$]*)", code):
        record_scope = record_by_start.get(match.start())
        scope = record_scope.rsplit(".", 1)[0] if record_scope else _javascript_binding_scope(match.start(), records, module)
        binding = visible[match.start(1):match.end(1)] if match.group(1) else visible[match.start(2):match.end(2)]
        if binding.startswith("{"):
            pairs = _javascript_static_object_pairs(binding)
            names = {alias for _prop, alias in pairs} if pairs is not None else set(re.findall(r"[A-Za-z_$][\w$]*", binding))
            for name in names:
                declare(scope, name)
        else:
            declare(scope, binding)
    return declarations, functions


def _resolve_javascript_call_target(
    callee: str,
    reference_targets: dict[str, str],
    *,
    bindings: dict[str, str] | None = None,
) -> str | None:
    if not callee:
        return None
    root, separator, suffix = callee.partition(".")
    if bindings is not None and root in bindings:
        bound = bindings[root]
        return (f"{bound}.{suffix}" if separator else bound) if bound else None
    target = reference_targets.get(root)
    if not target:
        return None
    if separator:
        return f"{target}.{suffix}" if suffix else target
    return target


def _is_python_type_alias_value(node: ast.AST | None) -> bool:
    """Recognize common module-level typing expressions used as aliases."""
    if node is None:
        return False
    if isinstance(node, ast.Subscript):
        name = _python_name(node.value) or ""
        leaf = name.rsplit(".", 1)[-1]
        if leaf in {
            "Annotated", "ClassVar", "Final", "Literal", "Mapping", "Optional",
            "Type", "Union", "Callable", "GenericAlias", "TypeAliasType",
        }:
            return True
        return _is_python_type_alias_value(node.value)
    if isinstance(node, (ast.Name, ast.Attribute)):
        return (_python_name(node) or "").rsplit(".", 1)[-1] in {
            "NewType", "TypeVar", "TypeAliasType",
        }
    return False


def _python_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _python_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return None


def _python_async_target(node: ast.AST) -> str | None:
    """Return a static callback/coroutine target from a scheduler argument."""
    if isinstance(node, ast.Call):
        return _python_name(node.func)
    return _python_name(node)


def _python_is_scheduler_call(
    called: str, resolved_called: str | None, method: str
) -> bool:
    """Require a known scheduler receiver before deriving async flow."""
    if method not in _PYTHON_ASYNC_CALLBACK_ARGUMENTS:
        return False
    target = resolved_called or called
    receiver_parts = target.split(".")[:-1]
    return any(
        part.casefold() in _PYTHON_SCHEDULER_RECEIVER_NAMES
        for part in receiver_parts
    )


def _python_module_imports(tree: ast.Module, module: str) -> dict[str, str]:
    imports: dict[str, str] = {}

    def collect(body: Sequence[ast.stmt]) -> None:
        for item in body:
            if isinstance(item, ast.Import):
                for alias in item.names:
                    local, bound_module = python_import_binding(alias)
                    imports[local] = bound_module
            elif isinstance(item, ast.ImportFrom):
                prefix = module.split(".")[:-item.level] if item.level else []
                suffix = item.module.split(".") if item.module else []
                target_module = ".".join((*prefix, *suffix)) if item.level else item.module or ""
                for alias in item.names:
                    imports[alias.asname or alias.name] = f"{target_module}.{alias.name}"
            elif (
                isinstance(item, ast.If)
                and (_python_name(item.test) or "").rsplit(".", 1)[-1]
                == "TYPE_CHECKING"
            ):
                collect(item.body)

    collect(tree.body)
    return imports


def _python_import_from_target(
    module: str, node: ast.ImportFrom, imported_name: str
) -> str:
    prefix = module.split(".")[:-node.level] if node.level else []
    suffix = node.module.split(".") if node.module else []
    target_module = ".".join((*prefix, *suffix)) if node.level else node.module or ""
    return f"{target_module}.{imported_name}".strip(".")


def _python_resolve_imported_name(
    name: str, module: str, imports: dict[str, str]
) -> str:
    root, separator, suffix = name.partition(".")
    target = imports.get(root)
    if target:
        return f"{target}.{suffix}" if separator and suffix else target
    return f"{module}.{name}" if name else ""


def _python_typed_contextvar_declarations(
    tree: ast.Module,
    module: str,
    imports: dict[str, str],
) -> tuple[tuple[ast.AnnAssign, str, str], ...]:
    """Return non-rebound module ContextVar declarations and their value type."""
    result: list[tuple[ast.AnnAssign, str, str]] = []
    for item in tree.body:
        if not isinstance(item, ast.AnnAssign) or not isinstance(item.target, ast.Name):
            continue
        if sum(
            isinstance(candidate, (ast.Assign, ast.AnnAssign, ast.AugAssign))
            and any(
                isinstance(name, ast.Name)
                and isinstance(name.ctx, ast.Store)
                and name.id == item.target.id
                for name in ast.walk(candidate)
            )
            for candidate in tree.body
        ) != 1:
            continue
        annotation = item.annotation
        if not isinstance(annotation, ast.Subscript):
            continue
        factory = _python_name(annotation.value) or ""
        if imports.get(factory, factory) != "contextvars.ContextVar":
            continue
        if (
            not isinstance(item.value, ast.Call)
            or imports.get(_python_name(item.value.func) or "", "")
            != "contextvars.ContextVar"
        ):
            continue
        type_name = _python_name(annotation.slice)
        if not type_name:
            continue
        value_type = imports.get(type_name, f"{module}.{type_name}")
        result.append((item, f"{module}.{item.target.id}", value_type))
    return tuple(result)


def _python_function_parameters(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    arguments = node.args
    return {
        argument.arg
        for argument in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)
    } | {
        argument.arg
        for argument in (arguments.vararg, arguments.kwarg)
        if argument is not None
    }


_STANDARD_LIBRARY_METHODS: dict[str, frozenset[str]] = {
    "pathlib.Path": frozenset(
        {
            "absolute",
            "exists",
            "is_absolute",
            "is_dir",
            "is_file",
            "is_symlink",
            "iterdir",
            "mkdir",
            "open",
            "read_bytes",
            "read_text",
            "relative_to",
            "resolve",
            "rmdir",
            "stat",
            "unlink",
            "with_name",
            "with_suffix",
            "write_bytes",
            "write_text",
        }
    ),
    "pathlib.PurePath": frozenset(
        {"is_absolute", "match", "relative_to", "with_name", "with_suffix"}
    ),
    "os.PathLike": frozenset({"__fspath__"}),
    "builtins.str": frozenset(
        {
            "casefold",
            "capitalize",
            "encode",
            "endswith",
            "format",
            "join",
            "lower",
            "replace",
            "split",
            "startswith",
            "strip",
            "upper",
        }
    ),
    "builtins.bytes": frozenset(
        {"decode", "endswith", "replace", "split", "startswith", "strip"}
    ),
    "builtins.list": frozenset(
        {"append", "clear", "copy", "extend", "insert", "pop", "remove", "reverse", "sort"}
    ),
    "builtins.dict": frozenset(
        {"clear", "copy", "get", "items", "keys", "pop", "setdefault", "update", "values"}
    ),
    "builtins.set": frozenset(
        {"add", "clear", "copy", "difference", "discard", "intersection", "pop", "remove", "update"}
    ),
    "builtins.tuple": frozenset({"count", "index"}),
}

_BUILTIN_ANNOTATIONS = frozenset({"str", "bytes", "list", "dict", "set", "tuple"})


def _python_standard_receiver_types(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    reference_targets: dict[str, str],
    annotations: PythonStandardAnnotations | None = None,
) -> dict[str, str]:
    """Resolve explicit standard-library parameter annotations only."""
    arguments = node.args
    result: dict[str, str] = {}
    for argument in (
        *arguments.posonlyargs,
        *arguments.args,
        *arguments.kwonlyargs,
    ):
        if annotations is not None:
            resolved = annotations.resolve(argument.annotation)
            if resolved:
                result[argument.arg] = resolved
            elif annotations.is_mutated_annotation(argument.annotation):
                result[argument.arg] = _MUTATED_STANDARD_TYPE
            continue
        raw = _python_name(argument.annotation) if argument.annotation is not None else None
        if not raw:
            continue
        if raw in _BUILTIN_ANNOTATIONS:
            resolved = f"builtins.{raw}"
        else:
            root, separator, suffix = raw.partition(".")
            imported = reference_targets.get(root)
            resolved = (
                f"{imported}.{suffix}"
                if imported and separator and suffix
                else imported or raw
            )
        if resolved in _STANDARD_LIBRARY_METHODS:
            result[argument.arg] = resolved
    return result


def _python_standard_return_types(
    tree: ast.Module,
    module: str,
    reference_targets: dict[str, str],
    annotations: PythonStandardAnnotations | None = None,
) -> dict[str, str]:
    """Collect explicit standard-library return annotations for local helpers."""
    result: dict[str, str] = {}
    callables = _python_callable_nodes(tree, module)
    short_counts: dict[str, int] = {}
    for _node, qualified_name in callables:
        short_name = qualified_name.rsplit(".", 1)[-1]
        short_counts[short_name] = short_counts.get(short_name, 0) + 1
    for node, qualified_name in callables:
        annotation = getattr(node, "returns", None)
        if annotations is not None:
            resolved = annotations.resolve(annotation)
            if resolved is None and annotations.is_mutated_annotation(annotation):
                resolved = _MUTATED_STANDARD_TYPE
            if resolved:
                result[qualified_name] = resolved
                short_name = qualified_name.rsplit(".", 1)[-1]
                if short_counts[short_name] == 1:
                    result[short_name] = resolved
            continue
        raw = _python_name(annotation) if annotation is not None else None
        if not raw:
            continue
        if raw in _BUILTIN_ANNOTATIONS:
            resolved = f"builtins.{raw}"
        else:
            root, separator, suffix = raw.partition(".")
            imported = reference_targets.get(root)
            resolved = (
                f"{imported}.{suffix}" if imported and separator and suffix
                else imported or raw
            )
        if resolved in _STANDARD_LIBRARY_METHODS:
            result[qualified_name] = resolved
            short_name = qualified_name.rsplit(".", 1)[-1]
            if short_counts[short_name] == 1:
                result[short_name] = resolved
    return result


def _is_standard_library_method(type_name: str, method: str) -> bool:
    return method in _STANDARD_LIBRARY_METHODS.get(type_name, frozenset())


def _python_callable_nodes(
    tree: ast.Module, module: str
) -> tuple[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str], ...]:
    result: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str]] = []

    class Collector(ast.NodeVisitor):
        def __init__(self) -> None:
            self.scope: list[str] = []

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()

        def _function(
            self, node: ast.FunctionDef | ast.AsyncFunctionDef
        ) -> None:
            qualified = ".".join((module, *self.scope, node.name))
            result.append((node, qualified))
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()

        visit_FunctionDef = _function
        visit_AsyncFunctionDef = _function

    Collector().visit(tree)
    return tuple(result)


def _python_direct_calls(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[ast.Call, ...]:
    """Collect calls owned by one callable without entering nested scopes."""
    result: list[ast.Call] = []

    class Collector(ast.NodeVisitor):
        def visit_Call(self, node: ast.Call) -> None:
            result.append(node)
            self.generic_visit(node)

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            return

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            return

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            return

        def visit_Lambda(self, node: ast.Lambda) -> None:
            return

    collector = Collector()
    for statement in function.body:
        collector.visit(statement)
    return tuple(result)


def _python_scope_store_count(
    function: ast.FunctionDef | ast.AsyncFunctionDef, name: str
) -> int:
    count = 0

    class ScopeVisitor(ast.NodeVisitor):
        def visit_Name(self, node: ast.Name) -> None:
            nonlocal count
            if node.id == name and isinstance(node.ctx, (ast.Store, ast.Del)):
                count += 1

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            if node is not function:
                return
            self.generic_visit(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            if node is not function:
                return
            self.generic_visit(node)

        def visit_Lambda(self, node: ast.Lambda) -> None:
            return

    ScopeVisitor().visit(function)
    return count


def _python_direct_contextvar_aliases(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    module: str,
    imports: dict[str, str],
    contextvar_bindings: set[str],
    *,
    inherited_aliases: dict[str, tuple[str, int]] | None = None,
) -> dict[str, tuple[str, int]]:
    """Resolve simple local aliases to proven module ContextVar bindings.

    Only a single top-level assignment owned by the callable is accepted. This
    intentionally excludes conditional aliases, reassignments, destructuring,
    parameters, and uses before the binding statement.
    """
    aliases: dict[str, tuple[str, int]] = dict(inherited_aliases or {})
    parameters = _python_function_parameters(function)
    for statement in function.body:
        if (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
        ):
            target = statement.targets[0]
            value = statement.value
        elif isinstance(statement, ast.AnnAssign) and isinstance(
            statement.target, ast.Name
        ):
            target = statement.target
            value = statement.value
        else:
            continue
        if value is None or target.id in parameters:
            continue
        if _python_scope_store_count(function, target.id) != 1:
            continue
        source = _python_name(value) or ""
        if not source:
            continue
        source_root = source.partition(".")[0]
        source_alias = aliases.get(source)
        if source_alias and source_alias[1] < statement.lineno:
            binding = source_alias[0]
        elif (
            source_root in parameters
            or _python_scope_store_count(function, source_root) > 0
        ):
            continue
        else:
            binding = _python_resolve_imported_name(source, module, imports)
        if binding in contextvar_bindings:
            aliases[target.id] = (binding, statement.lineno)
    return aliases


def _python_reference_targets(tree: ast.AST, module: str) -> dict[str, str]:
    """Map meaningful local names to stable relationship destinations."""
    targets: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            targets.setdefault(node.name, node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                local, bound_module = python_import_binding(alias)
                targets[local] = bound_module
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                targets[alias.asname or alias.name] = _python_import_from_target(
                    module, node, alias.name
                )
    return targets


def _python_state_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name) and _is_state_name(node.id):
        return node.id
    if isinstance(node, ast.Attribute):
        return _python_name(node)
    if isinstance(node, ast.Subscript):
        owner = _python_name(node.value)
        key = _python_subscript_key(node)
        if owner and key:
            return f"{owner}.{key}"
    return None


def _python_subscript_key(node: ast.Subscript) -> str | None:
    if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
        return node.slice.value
    return None


def _python_event_name(node: ast.Call) -> str | None:
    candidates: list[tuple[ast.AST, bool]] = [
        (node.args[0], False)
    ] if node.args else []
    # Event-bus clients frequently expose ``publish(event=...)`` or
    # ``subscribe(topic=...)``.  Restrict keyword lookup to common channel
    # names; arbitrary keywords would turn unrelated calls into event edges.
    channel_keywords = {
        "channel", "event", "event_name", "event_type", "name", "topic", "type",
    }
    candidates.extend(
        (keyword.value, True)
        for keyword in node.keywords
        if keyword.arg and keyword.arg.casefold() in channel_keywords
    )
    for argument, from_keyword in candidates:
        if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
            return argument.value
        if isinstance(argument, ast.Call):
            target = _python_name(argument.func)
            if target:
                return target
        target = _python_name(argument)
        # A keyword value such as ``topic=topic`` is runtime data, not an
        # event identity.  Preserve symbolic event classes/constants while
        # rejecting ordinary lower-case local variables.
        if target and (not from_keyword or target.rsplit(".", 1)[-1][:1].isupper() or target.isupper()):
            return target
    return None


def _is_python_interface(node: ast.ClassDef) -> bool:
    base_names = {_python_name(base) or "" for base in node.bases}
    if any(name.rsplit(".", 1)[-1] in {"ABC", "Protocol"} for name in base_names):
        return True
    for item in node.body:
        if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        decorators = {_python_name(decorator) or "" for decorator in item.decorator_list}
        if any(name.rsplit(".", 1)[-1] == "abstractmethod" for name in decorators):
            return True
    return False


def _is_state_name(name: str) -> bool:
    lowered = name.lower()
    return lowered in _STATE_NAMES or lowered.endswith(("_state", "_status"))


def _unique_edges(edges: Sequence[EdgeRecord]) -> list[EdgeRecord]:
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


def _relationship_endpoint_matches(candidate: str, identifier: str) -> bool:
    if candidate == identifier:
        return True
    if "." in candidate and "." in identifier:
        return False
    return candidate.rsplit(".", 1)[-1] == identifier.rsplit(".", 1)[-1]


def _should_expand_unresolved_endpoint(endpoint: str) -> bool:
    """Avoid suffix-based fan-out for unresolved local dependency calls.

    A call such as ``repo.save`` has no declaration in many repositories. If
    it is queued anyway, the incoming lookup for ``save`` can pull every
    unrelated repository adapter into the task slice. Explicitly indexed
    symbols and semantic endpoints are still traversed; this guard only
    applies to unresolved, receiver-qualified names.
    """
    if str(endpoint).startswith("<"):
        return False
    root, separator, _suffix = str(endpoint).partition(".")
    if not separator:
        return True
    return root.casefold() not in _LOCAL_SEMANTIC_ENDPOINT_NAMES | {
        "api", "app", "bus", "client", "config", "event_bus", "service",
        "self", "cls", "os", "pathlib", "typing", "unittest", "pytest", "builtins",
        "json", "re", "sys",
    }


_NON_TRAVERSABLE_HUB_NAMES = frozenset(
    {
        "BaseException",
        "Exception",
        "ArithmeticError",
        "AssertionError",
        "AttributeError",
        "EOFError",
        "IndexError",
        "KeyError",
        "LookupError",
        "MemoryError",
        "NameError",
        "NotImplementedError",
        "OSError",
        "RuntimeError",
        "StopIteration",
        "SyntaxError",
        "SystemError",
        "TimeoutError",
        "TypeError",
        "ValueError",
        "ZeroDivisionError",
        "bool",
        "bytes",
        "dict",
        "float",
        "int",
        "len",
        "list",
        "print",
        "set",
        "str",
        "tuple",
        # Common standard-library/module roots are useful as relationship
        # evidence, but resolving them as graph nodes creates repository-wide
        # hubs (for example every ``os`` reference shares one destination).
        "abc",
        "collections",
        "contextvars",
        "dataclasses",
        "datetime",
        "functools",
        "itertools",
        "json",
        "hashlib",
        "subprocess",
        "logging",
        "math",
        "os",
        "pathlib",
        "re",
        "sys",
        "typing",
        "typing_extensions",
        "types",
        "weakref",
        "unittest",
        # Ubiquitous receiver methods are often indexed as unresolved bare
        # endpoints. They remain useful edge evidence but must not merge every
        # unrelated receiver into one task-slice hub.
        "append",
        "casefold",
        "copy",
        "endswith",
        "extend",
        "format",
        "get",
        "items",
        "join",
        "keys",
        "lower",
        "mkdir",
        "pop",
        "read_text",
        "replace",
        "resolve",
        "setdefault",
        "split",
        "startswith",
        "strip",
        "upper",
        "values",
        "write_text",
        # JavaScript built-in/global receiver methods.
        "filter",
        "foreach",
        "find",
        "some",
        "every",
        "includes",
        "reduce",
        "then",
        "catch",
        "finally",
        "tostring",
    }
)


def _is_non_traversable_hub(endpoint: str) -> bool:
    """Keep ubiquitous library/builtin edges without expanding their hubs."""
    normalized = str(endpoint).strip()
    leaf = normalized.rsplit(".", 1)[-1]
    folded = normalized.casefold()
    # Receiver-qualified forms such as ``options.forEach`` are just as
    # ubiquitous as the bare method name.  The caller still checks for an
    # exact repository symbol before applying this external-hub classification,
    # so a local business method with the same qualified name remains visible.
    if leaf.casefold() in {
        "filter",
        "foreach",
        "find",
        "some",
        "every",
        "includes",
        "reduce",
        "then",
        "catch",
        "finally",
        "tostring",
    }:
        return True
    if folded.startswith("node:"):
        return True
    # A slash-qualified bare specifier is an external package subpath (for
    # example ``vitest/node`` or ``vite/module-runner``). Relative imports have
    # already been normalized to dotted repository modules before this point,
    # so they must not be classified here.
    if "/" in normalized and not folded.startswith(("./", "../")):
        return True
    if folded.startswith("@") or folded in {
        "vue", "react", "react-dom", "svelte", "rollup", "esbuild",
        "typescript", "vite", "vitest", "object", "promise", "console",
        "reflect", "symbol", "function", "array", "map", "set", "weakmap",
        "weakset", "date", "regexp", "process", "buffer", "url", "util",
        "assert", "events", "stream", "crypto", "timers", "module",
        "perf_hooks", "worker_threads",
    }:
        return True
    if "." not in normalized:
        return leaf in _NON_TRAVERSABLE_HUB_NAMES
    if folded.startswith(
        (
            "builtins.",
            "collections.",
            "contextvars.",
            "pathlib.",
            "typing.",
            "typing_extensions.",
            "std.",
            "core.",
            "alloc.",
            "object.",
            "promise.",
            "console.",
            "reflect.",
            "symbol.",
            "function.",
            "array.",
            "map.",
            "set.",
            "weakmap.",
            "weakset.",
            "date.",
            "regexp.",
            "process.",
            "buffer.",
            "url.",
            "util.",
            "assert.",
            "events.",
            "stream.",
            "crypto.",
            "timers.",
            "worker_threads.",
            "perf_hooks.",
            "module.",
            "vue.",
            "react.",
            "react_dom.",
            "svelte.",
            "rollup.",
            "esbuild.",
            "typescript.",
            "vite.",
            "vitest.",
        )
    ):
        return True
    # A qualified standard-library endpoint such as ``json.dumps`` or
    # ``os.environ.get`` is still useful edge evidence, but it is not an
    # unresolved repository boundary and must not become a graph hub.
    module_root = folded.split(".", 1)[0]
    return module_root in {
        "abc",
        "asyncio",
        "collections",
        "contextvars",
        "dataclasses",
        "datetime",
        "functools",
        "itertools",
        "json",
        "hashlib",
        "logging",
        "math",
        "os",
        "pathlib",
        "re",
        "sys",
        "subprocess",
        "typing",
        "typing_extensions",
        "types",
        "weakref",
        "unittest",
    }


def _is_exception_hub_candidate(endpoint: str) -> bool:
    """Identify exception-like endpoints eligible for degree-based capping."""
    leaf = str(endpoint).strip().rsplit(".", 1)[-1]
    return leaf.endswith(("Error", "Exception"))


_TASK_ANCHOR_TOKEN_RE = re.compile(
    r"`([^`\n]+)`|"
    r"(?<![A-Za-z0-9_$])(@[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)"
    r"|"
    r"(?<![A-Za-z0-9_$])([A-Za-z_$][A-Za-z0-9_$]*(?:\.[A-Za-z_$][A-Za-z0-9_$]*)+)"
    r"|(?<![A-Za-z0-9_$])([A-Za-z_$][A-Za-z0-9_$]*(?:[_$][A-Za-z0-9_$]+)+)"
    r"|(?<![A-Za-z0-9_$])([A-Z][A-Za-z0-9_$]{2,})(?![A-Za-z0-9_$])"
    r"|(?<![A-Za-z0-9_])([-A-Za-z0-9_./\\]+\.(?:py|js|jsx|ts|tsx|vue|java|cs|rs|go|c|h|cc|cp|cpp|cxx|hh|hpp|hxx))"
)

_TASK_ISSUE_RE = re.compile(
    r"(?:\bissues?\s*#?\s*|/(?:issues|pull)/|(?<![A-Za-z0-9_])#)"
    r"(\d+)\b",
    re.IGNORECASE,
)
_COMMENT_ISSUE_PATTERNS = (
    # ``#13312`` immediately after a language comment marker.
    re.compile(r"(?:^|\s)(?:#|//|/\*|\*)\s*(?:#\s*)?(\d+)\b"),
    # ``# issue #13312`` / ``// PR 13312`` style references.
    re.compile(
        r"(?:^|\s)(?:#|//|/\*|\*)[^\r\n]*?"
        r"\b(?:issues?|bugs?|prs?|pull\s+requests?)\s*#?\s*(\d+)\b",
        re.IGNORECASE,
    ),
    # Full GitHub links in comments, for example ``# .../issues/13312``.
    re.compile(
        r"(?:^|\s)(?:#|//|/\*|\*)[^\r\n]*?/(?:issues|pull)/(\d+)\b",
        re.IGNORECASE,
    ),
)


def _task_issue_numbers(task: str) -> tuple[str, ...]:
    """Return unique issue/PR numbers explicitly named by the task text."""
    return tuple(dict.fromkeys(match.group(1) for match in _TASK_ISSUE_RE.finditer(str(task))))


def _comment_issue_numbers(line: str) -> set[str]:
    # Comment markers inside a quoted log message are not repository evidence.
    # This bounded lexical mask is sufficient for one-line references while
    # leaving comment delimiters and their issue text at stable offsets.
    masked = list(str(line))
    quote = ""
    escaped = False
    for index, character in enumerate(str(line)):
        if quote:
            masked[index] = " "
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == quote:
                quote = ""
            continue
        if character in {"'", '"', "`"}:
            quote = character
            masked[index] = " "
    numbers: set[str] = set()
    for pattern in _COMMENT_ISSUE_PATTERNS:
        numbers.update(match.group(1) for match in pattern.finditer("".join(masked)))
    return numbers


def _symbol_for_issue_line(
    symbols: Sequence[dict[str, object]], line_number: int
) -> dict[str, object] | None:
    """Bind a comment to its smallest containing or adjacent symbol."""
    containing = [
        item
        for item in symbols
        if int(item.get("start_line", 0) or 0)
        <= line_number
        <= int(item.get("end_line", 0) or 0)
    ]
    if containing:
        return min(
            containing,
            key=lambda item: (
                int(item.get("end_line", 0) or 0)
                - int(item.get("start_line", 0) or 0),
                int(item.get("start_line", 0) or 0),
            ),
        )
    adjacent = [
        item
        for item in symbols
        if 0 < int(item.get("start_line", 0) or 0) - line_number <= 3
    ]
    return min(
        adjacent,
        key=lambda item: int(item.get("start_line", 0) or 0),
        default=None,
    )


def _changed_diff_lines(hunks: Sequence[object]) -> tuple[list[int], list[int]]:
    """Return exact pre/post line coordinates changed by parsed diff hunks."""

    old_lines: list[int] = []
    new_lines: list[int] = []
    for hunk in hunks:
        old_line = int(getattr(hunk, "old_start", 0) or 0)
        new_line = int(getattr(hunk, "new_start", 0) or 0)
        for item in getattr(hunk, "lines", ()):
            kind = str(getattr(item, "kind", ""))
            if kind == "-":
                if old_line > 0:
                    old_lines.append(old_line)
                old_line += 1
            elif kind == "+":
                if new_line > 0:
                    new_lines.append(new_line)
                new_line += 1
            elif kind == " ":
                old_line += 1
                new_line += 1
    return list(dict.fromkeys(old_lines)), list(dict.fromkeys(new_lines))


def _path_level_line_attribution(lines: Sequence[int]) -> dict[str, object]:
    return {
        "lines": [
            {"line": int(line), "symbols": [], "source": "path_scope"}
            for line in lines
        ],
        "unattributed_lines": [],
        "ambiguous_lines": [],
    }


def _attribute_lines_to_symbols(
    lines: Sequence[int], symbols: Sequence[dict[str, object]]
) -> dict[str, object]:
    """Choose the most specific source declaration owning each changed line."""

    owners = [
        item
        for item in symbols
        if not str(item.get("provenance", "")).startswith("semantic-derived:")
        and str(item.get("kind", "")) != "file"
        and int(item.get("start_line", 0) or 0) > 0
        and int(item.get("end_line", 0) or 0)
        >= int(item.get("start_line", 0) or 0)
    ]
    attributed: list[dict[str, object]] = []
    unattributed: list[int] = []
    ambiguous: list[dict[str, object]] = []
    for raw_line in lines:
        line = int(raw_line)
        containing = [
            item
            for item in owners
            if int(item.get("start_line", 0) or 0)
            <= line
            <= int(item.get("end_line", 0) or 0)
        ]
        if not containing:
            unattributed.append(line)
            continue
        best_specificity = max(
            _symbol_owner_specificity(str(item.get("kind", "")))
            for item in containing
        )
        containing = [
            item
            for item in containing
            if _symbol_owner_specificity(str(item.get("kind", "")))
            == best_specificity
        ]
        smallest_span = min(
            int(item.get("end_line", 0) or 0)
            - int(item.get("start_line", 0) or 0)
            for item in containing
        )
        containing = [
            item
            for item in containing
            if int(item.get("end_line", 0) or 0)
            - int(item.get("start_line", 0) or 0)
            == smallest_span
        ]
        best_confidence = max(float(item.get("confidence", 0.0) or 0.0) for item in containing)
        candidates = sorted(
            {
                str(item.get("qualified_name", "")).strip()
                for item in containing
                if float(item.get("confidence", 0.0) or 0.0) == best_confidence
                and str(item.get("qualified_name", "")).strip()
            }
        )
        if not candidates:
            unattributed.append(line)
            continue
        record = {
            "line": line,
            "symbols": candidates,
            "source": "smallest_containing_declaration",
        }
        attributed.append(record)
        if len(candidates) > 1:
            ambiguous.append(record)
    return {
        "lines": attributed,
        "unattributed_lines": unattributed,
        "ambiguous_lines": ambiguous,
    }


def _symbol_owner_specificity(kind: str) -> int:
    normalized = str(kind).strip().casefold()
    if normalized in {"file"}:
        return 0
    if normalized in {"module", "package"}:
        return 1
    if normalized in {"class", "interface", "enum", "struct", "trait"}:
        return 2
    return 3


def _task_anchor_tokens(task: str) -> list[str]:
    tokens: list[str] = []
    raw = str(task).strip()
    if re.fullmatch(
        r"[A-Za-z_$][A-Za-z0-9_$]*(?:\.[A-Za-z_$][A-Za-z0-9_$]*)*",
        raw,
    ) or re.fullmatch(
        r"[-A-Za-z0-9_./\\]+\.(?:py|js|jsx|ts|tsx|vue|java|cs|rs|go|c|h|cc|cp|cpp|cxx|hh|hpp|hxx)",
        raw,
        flags=re.IGNORECASE,
    ):
        tokens.append(raw.replace("\\", "/"))
    for match in _TASK_ANCHOR_TOKEN_RE.finditer(task):
        value = next((group for group in match.groups() if group), "").strip()
        value = value.replace("\\", "/")
        if value and value not in tokens:
            tokens.append(value)
    return tokens


def _semantic_query_variants(value: str) -> tuple[str, ...]:
    """Return conservative lexical variants for prose-to-symbol navigation.

    These variants only widen candidate discovery. They never become task
    anchors without an exact symbol probe and subsequent source review.
    """
    raw_value = str(value).replace("-", "_").strip()
    normalized = raw_value.casefold()
    if not normalized:
        return ()
    variants: list[str] = [normalized]

    # Explicit symbol probes are often camelCase (``scanDependencies``),
    # while prose uses separate words. Keep the whole token and expose its
    # stable components for ranking without treating them as anchors.
    camel_parts = tuple(
        part.casefold()
        for part in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", raw_value)
        if part
    )
    if len(camel_parts) > 1:
        variants.extend(camel_parts)
        variants.extend(
            _semantic_query_variants(part)[0]
            for part in camel_parts
            if len(part) >= 4
        )

    if normalized.endswith("ies") and len(normalized) > 4:
        variants.append(normalized[:-3] + "y")
    elif normalized.endswith("s") and not normalized.endswith("ss") and len(normalized) > 4:
        variants.append(normalized[:-1])

    if normalized.endswith("ing") and len(normalized) > 6:
        stem = normalized[:-3]
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        variants.append(stem)
    elif normalized.endswith("ed") and len(normalized) > 5:
        variants.append(normalized[:-2])

    return tuple(dict.fromkeys(item for item in variants if len(item) >= 3))


def _looks_like_anchor_token(token: str) -> bool:
    return bool(
        "." in token
        or "_" in token
        or "/" in token
        or "\\" in token
        or (token[:1].isupper() and len(token) >= 3)
    )


def _is_test_path(path: str) -> bool:
    return is_test_path(path)


def _is_test_definition(path: str, name: str) -> bool:
    """Recognize conventional named test entry points without marking helpers."""
    if not _is_test_path(path):
        return False
    normalized = str(name).strip().lower()
    return normalized.startswith("test_") or normalized.startswith("test") or normalized in {"test", "it", "spec"}


def _system_state_name(value: str) -> bool:
    """Return true only for conventional state-like identifiers."""
    normalized = str(value).strip().rsplit(".", 1)[-1].casefold()
    return (
        normalized in _STATE_NAMES
        or normalized.endswith("_state")
        or normalized.endswith("_status")
        or normalized.endswith("status")
        or normalized.endswith("phase")
    )

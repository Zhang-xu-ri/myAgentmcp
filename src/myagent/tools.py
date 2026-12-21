from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

from myagent.code_index import CodeIndex
from myagent.config import AgentConfig
from myagent.domain import EvidenceKind, RuntimeState
from myagent.errors import AgentError, PolicyError, StateError
from myagent.exploration_contracts import (
    FORWARD_PATH_RELATIONSHIP_TYPES as _FORWARD_PATH_RELATIONSHIP_TYPES,
    RELATIONSHIP_EVIDENCE_PURPOSE_TYPES,
    UPSTREAM_CALLER_RELATIONSHIP_TYPES as _UPSTREAM_CALLER_RELATIONSHIP_TYPES,
)
from myagent.patching import PatchEngine
from myagent.path_classification import is_test_path
from myagent.processes import resolve_executable, sanitized_environment
from myagent.storage import TaskStore
from myagent.understanding import refresh_task_index
from myagent.workspace import Workspace, decode_text, search_scope_snapshot


READ_ONLY_TOOLS = {
    "list_files",
    "read_file",
    "search",
    "find_symbol",
    "find_references",
    "find_relationships",
    "task_slice",
    "find_tests",
    "find_dependencies",
    "git_history",
    "git_status",
    "git_diff",
}

CONTROLLER_PAGE_MAX_CHARS = 24_000


def _relationship_ref(item: dict[str, Any]) -> dict[str, Any]:
    """Keep a stable, source-locatable identity for indexed graph evidence."""
    return {
        "src_symbol": str(item.get("src_symbol", "")),
        "dst_symbol": str(item.get("dst_symbol", "")),
        "edge_type": str(item.get("edge_type", "")).upper(),
        "file_path": str(item.get("file_path", "")),
        "line": int(item.get("line", 0) or 0),
        "file_hash": str(item.get("file_hash", "")),
        "confidence": item.get("confidence"),
        "provenance": str(item.get("provenance", "")),
    }


def _relationship_identity(item: dict[str, Any]) -> tuple[str, str, str, str, int]:
    return (
        str(item.get("src_symbol", "")),
        str(item.get("dst_symbol", "")),
        str(item.get("edge_type", "")).upper(),
        str(item.get("file_path", "")).replace("\\", "/"),
        int(item.get("line", 0) or 0),
    )


def _is_test_source_path(value: object) -> bool:
    return is_test_path(value)


def validate_test_lookup_symbol(code_index: CodeIndex, symbol: str) -> None:
    """Reject a test node/path as the subject of a test-coverage query."""

    normalized_symbol = str(symbol).replace("\\", "/").strip("/")
    if _is_test_source_path(normalized_symbol):
        raise PolicyError(
            "find_tests requires a production symbol; this query identifies a test node or test path. "
            "Inspect its outgoing TESTS relationship or query the uniquely mapped production symbol."
        )
    candidate_rows = code_index.find_anchor_symbols(str(symbol), limit=50)
    test_rows = [
        item
        for item in candidate_rows
        if str(item.get("kind", "")) == "test"
        or _is_test_source_path(item.get("file_path", ""))
    ]
    production_rows = [item for item in candidate_rows if item not in test_rows]
    if test_rows and not production_rows:
        raise PolicyError(
            "find_tests requires a production symbol; this query identifies a test node or test path. "
            "Inspect its outgoing TESTS relationship or query the uniquely mapped production symbol."
        )


class ToolBroker:
    def __init__(
        self,
        config: AgentConfig,
        workspace: Workspace,
        store: TaskStore,
        patch_engine: PatchEngine,
        code_index: CodeIndex | None = None,
    ) -> None:
        self.config = config
        self.workspace = workspace
        self.store = store
        self.patch_engine = patch_engine
        self.code_index = code_index
        # Indexed read-only queries are often issued back-to-back during one
        # investigation checkpoint.  Keep the refresh result per task and
        # invalidate it by current source content and persisted index state.
        # Hashing files avoids repeating parser and derived-graph work without
        # weakening freshness checks to timestamps or file sizes.
        self._index_refresh_cache: dict[str, tuple[str, str, dict[str, object]]] = {}
        self.git_executable = resolve_executable("git", excluded_roots=(workspace.root,))
        self.ripgrep_executable = resolve_executable("rg", excluded_roots=(workspace.root,))

    def _scope_metadata(self, result_count: int) -> dict[str, Any]:
        return search_scope_snapshot(self.workspace) if result_count == 0 else {}

    def _refresh_index_for_task(self, task_id: str) -> dict[str, object]:
        """Refresh indexed evidence using the same task-start policy as runtime.

        Indexed tools are called after the runtime's initial refresh, but they
        still cross a source-freshness boundary before returning evidence.  A
        plain ``refresh()`` here would silently turn a bounded task into a full
        repository scan, so derive priorities from the persisted task prompt
        and reuse the configured budget on every read-only index query.
        """

        if self.code_index is None:
            raise PolicyError("Code index is disabled")
        task = self.store.get_task(task_id)
        prompt = str(task.get("prompt", ""))
        revision = self._workspace_manifest_revision()
        max_files = self.config.index.initial_max_files
        priority_limit = self.config.index.initial_priority_path_limit
        cached = self._index_refresh_cache.get(task_id)
        if cached is not None:
            cached_revision, cached_prompt, cached_result = cached
            if (
                revision is not None
                and cached_revision == revision
                and cached_prompt == prompt
                and cached_result.get("max_files") == max_files
                and cached_result.get("priority_path_limit") == priority_limit
            ):
                return {
                    **cached_result,
                    "cache_hit": True,
                    "refresh_latency_ms": 0.0,
                }
        started = time.perf_counter()
        refreshed = refresh_task_index(
            self.code_index,
            prompt,
            max_files=max_files,
            priority_path_limit=priority_limit,
        )
        result = {
            **refreshed,
            "cache_hit": False,
            "refresh_latency_ms": max(0.0, round((time.perf_counter() - started) * 1000.0, 3)),
            "max_files": max_files,
            "priority_path_limit": priority_limit,
        }
        self.remember_index_refresh(task_id, result)
        return result

    def remember_index_refresh(
        self, task_id: str, refresh_result: dict[str, object]
    ) -> None:
        """Seed the per-task cache after the runtime's initial index pass."""

        task = self.store.get_task(task_id)
        result = {
            **refresh_result,
            "cache_hit": False,
            "max_files": self.config.index.initial_max_files,
            "priority_path_limit": self.config.index.initial_priority_path_limit,
        }
        revision = self._workspace_manifest_revision()
        if revision is None or refresh_result.get("errors"):
            self.invalidate_index_refresh(task_id)
        else:
            self._index_refresh_cache[task_id] = (
                revision, str(task.get("prompt", "")), result,
            )

    def invalidate_index_refresh(self, task_id: str) -> None:
        """Drop a task cache entry after an explicit index rebuild or undo."""

        self._index_refresh_cache.pop(task_id, None)

    def _workspace_manifest_revision(self) -> str | None:
        """Hash the analyzer's readable scope; unreadable sources cannot hit."""
        if self.code_index is None:
            return None
        source_hashes: dict[str, str] = {}
        for relative in self.workspace.iter_files():
            if not self.code_index.is_indexable_source_path(relative):
                continue
            try:
                digest = self.workspace.hash_file(relative)
            except (OSError, PolicyError):
                return None
            if not digest:
                return None
            source_hashes[str(relative).replace("\\", "/")] = digest
        return self.code_index.refresh_cache_revision(source_hashes)

    def execute(
        self,
        task_id: str,
        state: RuntimeState,
        name: str,
        arguments: dict[str, Any],
        *,
        permit_id: str | None = None,
        visible_reads: tuple[dict[str, Any], ...] | None = None,
        event_source: str = "model",
        evidence_dimension: str | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            actual = RuntimeState(self.store.get_task(task_id)["state"])
            if actual != state:
                raise StateError(f"Tool request state is stale: expected {state.value}, found {actual.value}")
            if (
                event_source == "controller"
                and name == "read_file"
                and isinstance(arguments, dict)
                and arguments.get("page") is True
                and "page_max_chars" not in arguments
            ):
                arguments = {
                    **arguments,
                    "page_max_chars": min(
                        CONTROLLER_PAGE_MAX_CHARS,
                        max(1_000, self.config.runtime.max_tool_output_chars - 1_024),
                    ),
                }
            if (state in {RuntimeState.DISCOVER, RuntimeState.DIAGNOSE} and name in READ_ONLY_TOOLS
                or state == RuntimeState.EDIT and name == "read_file"):
                source_dimension = None
                if name == "read_file":
                    source_dimension = (
                        evidence_dimension.strip()
                        if event_source == "controller"
                        and isinstance(evidence_dimension, str)
                        and evidence_dimension.strip()
                        else "target_files"
                    )
                result = self._execute_read_only(
                    task_id,
                    name,
                    arguments,
                    evidence_dimension=source_dimension,
                )
            elif state == RuntimeState.EDIT and name == "apply_patch":
                if not permit_id:
                    raise PolicyError("apply_patch requires a runtime-issued write permit")
                patch_text = str(arguments.get("patch", ""))
                applied = self.patch_engine.apply(task_id, permit_id, patch_text, visible_reads=visible_reads)
                result = {
                    "changeset_id": applied.changeset_id,
                    "paths": list(applied.paths),
                    "additions": applied.additions,
                    "deletions": applied.deletions,
                }
            else:
                raise PolicyError(f"Tool {name!r} is not available in state {state.value}")
        except AgentError:
            raise
        except Exception as exc:
            raise PolicyError(f"Tool {name!r} failed with invalid input or runtime error: {exc}") from exc
        self.store.append_event(
            task_id,
            "tool_completed",
            {
                "state": state.value,
                "tool": name,
                "source": event_source if event_source in {"model", "controller"} else "model",
                "result_summary": _summarize_result(result),
                "latency_ms": (time.perf_counter() - started) * 1_000,
            },
        )
        return result

    def _execute_read_only(
        self,
        task_id: str,
        name: str,
        arguments: dict[str, Any],
        *,
        evidence_dimension: str | None = None,
    ) -> dict[str, Any]:
        if name == "list_files":
            limit = min(max(int(arguments.get("limit", 500)), 1), 2000)
            files = self.workspace.iter_files()
            return {"files": files[:limit], "total": len(files), "truncated": len(files) > limit}
        if name == "read_file":
            raw_paths = arguments.get("paths")
            if isinstance(raw_paths, list):
                paths = [str(path).strip() for path in raw_paths if str(path).strip()]
                if not paths:
                    raise PolicyError("read_file.paths must contain at least one path")
                if len(paths) > 8:
                    raise PolicyError("read_file.paths accepts at most 8 paths")
                if len(paths) == 1:
                    arguments = {**arguments, "path": paths[0]}
                else:
                    files = [
                        self._execute_read_only(
                            task_id,
                            "read_file",
                            {**arguments, "path": path, "paths": None},
                            evidence_dimension=evidence_dimension,
                        )
                        for path in paths
                    ]
                    return {
                        "files": files,
                        "file_hashes": {
                            str(item.get("path")): str(item.get("sha256"))
                            for item in files
                            if str(item.get("path", "")).strip()
                            and str(item.get("sha256", "")).strip()
                        },
                        "count": len(files),
                    }
            path = str(arguments.get("path", ""))
            start_line = int(arguments.get("start_line", 1))
            end_value = arguments.get("end_line")
            end_line = int(end_value) if end_value is not None else None
            page = arguments.get("page", False)
            if type(page) is not bool:
                raise PolicyError("read_file.page must be a boolean")
            read_options = {
                "start_line": start_line, "end_line": end_line,
                "max_bytes": max(1_000, self.config.runtime.max_tool_output_chars - 2_000),
                "encodings": self.config.runtime.encoding_fallbacks,
            }
            if page:
                # Controller probes may request a smaller page budget than the
                # general model-facing tool.  Keep the value internal and
                # bounded by the runtime response budget so a probe cannot
                # enlarge a source response or bypass whole-line delivery.
                raw_page_max_chars = arguments.get("page_max_chars")
                if raw_page_max_chars is None:
                    page_max_chars = max(
                        0, self.config.runtime.max_tool_output_chars - 1_024
                    )
                else:
                    if (
                        type(raw_page_max_chars) is not int
                        or raw_page_max_chars < 1_000
                    ):
                        raise PolicyError(
                            "read_file.page_max_chars must be an integer of at least 1000"
                        )
                    page_max_chars = min(
                        raw_page_max_chars,
                        max(1_000, self.config.runtime.max_tool_output_chars - 1_024),
                    )
                snapshot, content, returned_end = self.workspace.read_text_page(
                    path, **read_options,
                    max_chars=max(
                        0,
                        page_max_chars - len(json.dumps(path, ensure_ascii=False)),
                    ),
                )
            else:
                snapshot, content = self.workspace.read_text(path, **read_options)
            expected_hash = arguments.get("expected_sha256")
            if expected_hash is not None and expected_hash != snapshot.sha256:
                raise PolicyError("read_file source changed since the investigation step; recompute its unread ranges")
            full_text = decode_text(
                snapshot.content or b"", self.config.runtime.encoding_fallbacks
            )
            total_lines = len(full_text.splitlines())
            if not page:
                returned_end = min(end_line if end_line is not None else total_lines, total_lines)
            read_range = {
                "start_line": start_line,
                "end_line": returned_end,
                "total_lines": total_lines,
                "complete": start_line == 1 and returned_end >= total_lines,
                "response_truncated": False,
            }
            result = {
                "path": snapshot.path,
                "sha256": snapshot.sha256,
                "content": content,
                "read_range": read_range,
            }
            if page and returned_end < total_lines and returned_end < (end_line or total_lines):
                result["next_read"] = {
                    "path": snapshot.path, "start_line": returned_end + 1,
                    "page": True, "expected_sha256": snapshot.sha256,
                    **({"end_line": end_line} if end_line is not None else {}),
                }
            serialized_chars = len(json.dumps(result, ensure_ascii=False))
            response_truncated = serialized_chars > self.config.runtime.max_tool_output_chars
            read_range["response_truncated"] = response_truncated
            read_range["complete"] = bool(read_range["complete"] and not response_truncated)
            if page and response_truncated:
                raise PolicyError("read_file page metadata exceeds the response budget; no read evidence was recorded")
            serialized_chars = len(json.dumps(result, ensure_ascii=False))
            self.store.record_evidence(
                task_id,
                EvidenceKind.FILE_READ,
                "File content returned by read_file",
                path=snapshot.path,
                file_hash=snapshot.sha256,
                metadata={
                    **read_range,
                    "response_chars": serialized_chars,
                    **(
                        {"exploration_dimension": evidence_dimension.strip()}
                        if isinstance(evidence_dimension, str)
                        and evidence_dimension.strip()
                        else {}
                    ),
                },
            )
            return result
        if name == "search":
            return self._search(task_id, arguments)
        if name == "find_symbol":
            return self._find_symbol(task_id, arguments)
        if name == "find_references":
            return self._find_references(task_id, arguments)
        if name == "find_relationships":
            return self._find_relationships(task_id, arguments)
        if name == "task_slice":
            return self._task_slice(task_id, arguments)
        if name == "find_tests":
            return self._find_tests(task_id, arguments)
        if name == "find_dependencies":
            return self._find_dependencies(task_id, arguments)
        if name == "git_history":
            return self._git_history(task_id, arguments)
        if name == "git_status":
            return {"output": self._git("status", "--short", "--branch")}
        if name == "git_diff":
            return {"output": self._git("diff", "--no-ext-diff", "--")}
        raise PolicyError(f"Unknown tool: {name}")

    def _find_symbol(self, task_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if self.code_index is None:
            raise PolicyError("Code index is disabled")
        query = str(arguments.get("query", "")).strip()
        if not query:
            raise PolicyError("find_symbol.query is required")
        refresh = self._refresh_index_for_task(task_id)
        raw_symbols = self.code_index.find_symbols(query, limit=51)
        truncated = len(raw_symbols) > 50
        symbols = raw_symbols[:50]
        diagnostic_paths = sorted(
            {str(item.get("file_path", "")) for item in symbols if str(item.get("file_path", "")).strip()}
        )
        index_diagnostics = self.code_index.index_diagnostics(diagnostic_paths)
        ambiguity_resolution = arguments.get("ambiguity_resolution")
        evidence_metadata = {
            "purpose": "general",
            "query": query,
            "result_count": len(symbols),
            "truncated": truncated,
            "symbol_refs": [
                {
                    "qualified_name": str(item.get("qualified_name", "")),
                    "file_path": str(item.get("file_path", "")),
                    "start_line": int(item.get("start_line", 0) or 0),
                    "end_line": int(item.get("end_line", 0) or 0),
                    "file_hash": str(item.get("file_hash", "")),
                }
                for item in symbols
                if str(item.get("qualified_name", "")).strip()
            ],
            **self._scope_metadata(len(symbols)),
            "index_diagnostics": index_diagnostics,
            "index_coverage": refresh.get("coverage"),
        }
        if isinstance(ambiguity_resolution, dict):
            evidence_metadata["ambiguity_resolution"] = dict(ambiguity_resolution)
        self.store.record_evidence(
            task_id,
            EvidenceKind.SEARCH,
            "Indexed symbol lookup",
            metadata=evidence_metadata,
        )
        return {
            "symbols": symbols,
            "count": len(symbols),
            "truncated": truncated,
            "index_refresh": refresh,
            "index_diagnostics": index_diagnostics,
            "index_coverage": refresh.get("coverage"),
        }

    def _find_references(self, task_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if self.code_index is None:
            raise PolicyError("Code index is disabled")
        symbol = str(arguments.get("symbol", "")).strip()
        if not symbol:
            raise PolicyError("find_references.symbol is required")
        refresh = self._refresh_index_for_task(task_id)
        raw_references = self.code_index.find_references(symbol, limit=101)
        truncated = len(raw_references) > 100
        references = raw_references[:100]
        diagnostic_paths = sorted(
            {str(item.get("file_path", "")) for item in references if str(item.get("file_path", "")).strip()}
        )
        index_diagnostics = self.code_index.index_diagnostics(diagnostic_paths)
        upstream_references = [
            item
            for item in references
            if str(item.get("edge_type", "")).upper()
            in _UPSTREAM_CALLER_RELATIONSHIP_TYPES
        ]
        evidence_by_purpose = {
            "references": references,
            # ``find_references`` is an incoming-edge adapter, but its SQL
            # result also contains non-call references (for example
            # ``DEFINES``/``REFERENCES``).  Only the relationship types in the
            # shared evidence contract can prove an executable upstream
            # caller.  Keep the broad result in the ordinary references duty
            # while narrowing the caller evidence to the safe subset.
            "upstream_callers": upstream_references,
        }
        for purpose, purpose_references in evidence_by_purpose.items():
            file_hashes: dict[str, str] = {}
            for path in sorted({str(item["file_path"]) for item in purpose_references}):
                try:
                    current_hash = self.workspace.hash_file(path)
                except PolicyError:
                    continue
                if current_hash:
                    file_hashes[path] = current_hash
            result_count = len(purpose_references)
            self.store.record_evidence(
                task_id,
                EvidenceKind.SEARCH,
                "Indexed incoming reference lookup",
                metadata={
                    "purpose": purpose,
                    "query": symbol,
                    "direction": "incoming",
                    "result_count": result_count,
                    "truncated": truncated,
                    "file_hashes": file_hashes,
                    "relationship_refs": [
                        _relationship_ref(item) for item in purpose_references
                    ],
                    **self._scope_metadata(result_count),
                    "index_diagnostics": index_diagnostics,
                    "index_coverage": refresh.get("coverage"),
                },
            )
        return {
            "references": references,
            "count": len(references),
            "truncated": truncated,
            "index_refresh": refresh,
            "index_diagnostics": index_diagnostics,
            "index_coverage": refresh.get("coverage"),
        }

    def _find_relationships(self, task_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if self.code_index is None:
            raise PolicyError("Code index is disabled")
        symbol = str(arguments.get("symbol", "")).strip()
        if not symbol:
            raise PolicyError("find_relationships.symbol is required")
        direction = str(arguments.get("direction", "")).strip().lower()
        if direction not in {"incoming", "outgoing", "both"}:
            raise PolicyError(
                "find_relationships.direction must be incoming, outgoing, or both"
            )
        refresh = self._refresh_index_for_task(task_id)
        try:
            requested_limit = int(arguments.get("limit", 200) or 200)
        except (TypeError, ValueError) as exc:
            raise PolicyError("find_relationships.limit must be an integer") from exc
        limit = min(max(requested_limit, 1), 200)
        raw_relationships = self.code_index.find_relationships(
            symbol, limit=limit + 1, direction=direction
        )
        truncated = len(raw_relationships) > limit
        relationships = raw_relationships[:limit]
        diagnostic_paths = sorted(
            {str(item.get("file_path", "")) for item in relationships if str(item.get("file_path", "")).strip()}
        )
        index_diagnostics = self.code_index.index_diagnostics(diagnostic_paths)
        relationship_ids = {_relationship_identity(item) for item in relationships}
        if direction == "both":
            outgoing_ids = {
                _relationship_identity(item)
                for item in self.code_index.find_relationships(
                    symbol, limit=limit + 1, direction="outgoing"
                )
                if _relationship_identity(item) in relationship_ids
            }
            incoming_ids = {
                _relationship_identity(item)
                for item in self.code_index.find_relationships(
                    symbol, limit=limit + 1, direction="incoming"
                )
                if _relationship_identity(item) in relationship_ids
            }
        else:
            outgoing_ids = relationship_ids if direction == "outgoing" else set()
            incoming_ids = relationship_ids if direction == "incoming" else set()
        # A relationship lookup can expose an API or route edge, but it does
        # not establish an ordered runtime path.  Cross-layer evidence is
        # reserved for ``task_slice(follow_runtime_flows=True)`` below; this
        # keeps a single edge from being mislabeled as a complete frontend ->
        # API -> handler path.
        purpose_types = {
            purpose: edge_types
            for purpose, edge_types in RELATIONSHIP_EVIDENCE_PURPOSE_TYPES.items()
            if purpose != "cross_layer_path"
        }
        if direction in {"outgoing", "both"}:
            purpose_types["forward_execution_path"] = (
                _FORWARD_PATH_RELATIONSHIP_TYPES
            )
        if direction in {"incoming", "both"}:
            purpose_types["upstream_callers"] = (
                _UPSTREAM_CALLER_RELATIONSHIP_TYPES
            )
        # These classifications all describe one relationship lookup. Bind
        # its zero-result witnesses to one fresh scope snapshot, rather than
        # rehashing the repository for every absent relationship type. This
        # snapshot is local to this invocation and is never reused by a later
        # tool call or current-evidence audit.
        zero_result_scope: dict[str, Any] | None = None
        for purpose, edge_types in purpose_types.items():
            candidates = [
                item
                for item in relationships
                if edge_types is None or item["edge_type"] in edge_types
            ]
            if purpose == "forward_execution_path":
                candidates = [
                    item for item in candidates
                    if _relationship_identity(item) in outgoing_ids
                ]
            elif purpose == "upstream_callers":
                candidates = [
                    item for item in candidates
                    if _relationship_identity(item) in incoming_ids
                ]
            file_hashes: dict[str, str] = {}
            for path in sorted({str(item["file_path"]) for item in candidates}):
                try:
                    current_hash = self.workspace.hash_file(path)
                except PolicyError:
                    continue
                if current_hash:
                    file_hashes[path] = current_hash
            count = len(candidates)
            scope_metadata = {}
            if count == 0:
                if zero_result_scope is None:
                    zero_result_scope = self._scope_metadata(0)
                scope_metadata = zero_result_scope
            self.store.record_evidence(
                task_id,
                EvidenceKind.SEARCH,
                f"Indexed {purpose} relationship lookup",
                metadata={
                    "purpose": purpose,
                    "query": symbol,
                    "direction": direction,
                    "result_count": count,
                    "truncated": truncated,
                    "file_hashes": file_hashes,
                    "relationship_refs": [
                        _relationship_ref(item)
                        for item in candidates
                    ],
                    **scope_metadata,
                    "index_diagnostics": index_diagnostics,
                    "index_coverage": refresh.get("coverage"),
                    **({"ambiguity_resolution": dict(arguments["ambiguity_resolution"])}
                       if isinstance(arguments.get("ambiguity_resolution"), dict)
                       else {}),
                },
            )
        return {
            "relationships": relationships,
            "count": len(relationships),
            "truncated": truncated,
            "direction": direction,
            "index_refresh": refresh,
            "index_diagnostics": index_diagnostics,
            "index_coverage": refresh.get("coverage"),
        }

    def _task_slice(self, task_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if self.code_index is None:
            raise PolicyError("Code index is disabled")
        raw_anchors = arguments.get("anchors", [])
        if not isinstance(raw_anchors, list):
            raise PolicyError("task_slice.anchors must be an array")
        anchors = [str(item).strip() for item in raw_anchors if str(item).strip()]
        if not anchors:
            raise PolicyError("task_slice.anchors is required")
        if len(anchors) > 10:
            raise PolicyError("task_slice accepts at most 10 anchors")
        direction = str(arguments.get("direction", "both")).strip().lower()
        if direction not in {"incoming", "outgoing", "both"}:
            raise PolicyError("task_slice.direction must be incoming, outgoing, or both")
        follow_runtime_flows = arguments.get("follow_runtime_flows", False)
        if not isinstance(follow_runtime_flows, bool):
            raise PolicyError("task_slice.follow_runtime_flows must be a boolean")
        try:
            max_depth = min(max(int(arguments.get("max_depth", 3)), 0), 8)
            max_edges = min(max(int(arguments.get("max_edges", 500)), 1), 500)
            max_pages = min(max(int(arguments.get("max_pages", 4)), 1), 8)
        except (TypeError, ValueError) as exc:
            raise PolicyError("task_slice limits must be integers") from exc
        continuation_token = arguments.get("continuation_token")
        if continuation_token is not None and not isinstance(continuation_token, str):
            raise PolicyError("task_slice.continuation_token must be a string")

        refresh = self._refresh_index_for_task(task_id)
        try:
            result = self.code_index.task_slice_pages(
                anchors,
                max_depth=max_depth,
                max_edges=max_edges,
                direction=direction,
                follow_runtime_flows=follow_runtime_flows,
                max_pages=max_pages,
                continuation_token=continuation_token,
            )
        except (TypeError, ValueError) as exc:
            raise PolicyError(f"task_slice failed: {exc}") from exc

        relationships = [
            item for item in result.get("relationships", [])
            if isinstance(item, dict)
        ]
        relationship_refs = [_relationship_ref(item) for item in relationships]
        files = sorted({str(item) for item in result.get("files", []) if str(item).strip()})
        file_hashes: dict[str, str] = {}
        for path in files:
            try:
                current_hash = self.workspace.hash_file(path)
            except PolicyError:
                continue
            if current_hash:
                file_hashes[path] = current_hash
        metadata = {
            "purpose": "task_slice_bounds",
            "anchors": anchors,
            "direction": str(result.get("direction", direction)),
            "follow_runtime_flows": bool(result.get("follow_runtime_flows", follow_runtime_flows)),
            "max_depth": int(result.get("max_depth", max_depth)),
            "max_edges": int(result.get("max_edges", max_edges)),
            "relationship_count": len(relationships),
            "relationship_refs": relationship_refs,
            "files": files,
            "file_hashes": file_hashes,
            "page_count": int(result.get("page_count", 1)),
            "page_boundaries": list(result.get("page_boundaries", [])),
            "continuation_token": result.get("continuation_token"),
            "input_continuation_token": continuation_token,
            "truncated": bool(result.get("truncated", False)),
            "ambiguous_anchors": list(result.get("ambiguous_anchors", [])),
            "ambiguous_endpoints": list(result.get("ambiguous_endpoints", [])),
            "unresolved_endpoints": list(result.get("unresolved_endpoints", [])),
            "index_diagnostics": list(result.get("index_diagnostics", [])),
            "index_coverage": result.get("index_coverage", refresh.get("coverage")),
            "index_refresh": refresh,
        }
        self.store.record_evidence(
            task_id,
            EvidenceKind.SEARCH,
            "Bounded indexed task relationship slice",
            metadata={**metadata, "purpose": "task_slice_bounds"},
        )
        cross_layer_refs = [
            item for item in relationship_refs
            if item["edge_type"] in {"API_CALLS", "ROUTES_TO"}
        ]
        cross_layer_requested = bool(
            result.get("follow_runtime_flows", follow_runtime_flows)
        )
        if cross_layer_requested:
            cross_layer_scope = (
                self._scope_metadata(0) if not cross_layer_refs else {}
            )
            self.store.record_evidence(
                task_id,
                EvidenceKind.SEARCH,
                "Bounded indexed cross-layer relationship slice",
                metadata={
                    **metadata,
                    "purpose": "cross_layer_path",
                    "relationship_count": len(cross_layer_refs),
                    "result_count": len(cross_layer_refs),
                    "relationship_refs": cross_layer_refs,
                    **cross_layer_scope,
                },
            )
        return {
            **result,
            "count": len(relationships),
            "index_refresh": refresh,
            "index_coverage": result.get("index_coverage", refresh.get("coverage")),
        }

    def _find_dependencies(self, task_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
        raw_path = str(arguments.get("path", "")).strip()
        if not raw_path:
            raise PolicyError("find_dependencies.path is required")
        path, _absolute = self.workspace.require_readable(raw_path)
        if self.code_index is None:
            raise PolicyError("Code index is disabled")
        refresh = self._refresh_index_for_task(task_id)
        try:
            page = self.code_index.dependency_page(path, arguments.get("continuation_token"))
        except (ValueError, TypeError) as exc:
            raise PolicyError(str(exc)) from exc
        dependencies = page["dependencies"]
        truncated = page["truncated"]
        index_diagnostics = self.code_index.index_diagnostics([path])
        file_hash = self.workspace.hash_file(path)
        self.store.record_evidence(
            task_id,
            EvidenceKind.SEARCH,
            "Indexed dependency lookup",
            metadata={
                "purpose": "dependencies",
                "query": path,
                "result_count": len(dependencies),
                "truncated": truncated,
                "dependency_page": page["dependency_page"],
                "continuation_token": page["continuation_token"],
                "file_hashes": {path: file_hash} if file_hash else {},
                "relationship_refs": [_relationship_ref(item) for item in dependencies],
                **self._scope_metadata(len(dependencies)),
                "index_diagnostics": index_diagnostics,
                "index_coverage": refresh.get("coverage"),
            },
        )
        return {
            **page,
            "index_refresh": refresh,
            "index_diagnostics": index_diagnostics,
            "index_coverage": refresh.get("coverage"),
        }

    def _find_tests(self, task_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if self.code_index is None:
            raise PolicyError("Code index is disabled")
        symbol = str(arguments.get("symbol", "")).strip()
        if not symbol:
            raise PolicyError("find_tests.symbol is required")
        refresh = self._refresh_index_for_task(task_id)
        validate_test_lookup_symbol(self.code_index, symbol)
        raw_tests = self.code_index.find_tests(symbol, limit=101)
        truncated = len(raw_tests) > 100
        tests = raw_tests[:100]
        diagnostic_paths = sorted(
            {str(item.get("file_path", "")) for item in tests if str(item.get("file_path", "")).strip()}
        )
        index_diagnostics = self.code_index.index_diagnostics(diagnostic_paths)
        file_hashes: dict[str, str] = {}
        for path in sorted({str(item["file_path"]) for item in tests}):
            try:
                current_hash = self.workspace.hash_file(path)
            except PolicyError:
                continue
            if current_hash:
                file_hashes[path] = current_hash
        self.store.record_evidence(
            task_id,
            EvidenceKind.SEARCH,
            "Indexed test lookup",
            metadata={
                "purpose": "tests",
                "query": symbol,
                "result_count": len(tests),
                "truncated": truncated,
                "files": sorted(file_hashes),
                "file_hashes": file_hashes,
                "relationship_refs": [_relationship_ref(item) for item in tests],
                **self._scope_metadata(len(tests)),
                "index_diagnostics": index_diagnostics,
                "index_coverage": refresh.get("coverage"),
            },
        )
        return {
            "tests": tests,
            "count": len(tests),
            "truncated": truncated,
            "index_refresh": refresh,
            "index_diagnostics": index_diagnostics,
            "index_coverage": refresh.get("coverage"),
        }

    def _git_history(self, task_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if self.git_executable is None:
            raise PolicyError("Git executable is unavailable outside the workspace")
        raw_paths = arguments.get("paths", [])
        if not isinstance(raw_paths, list) or not raw_paths:
            raise PolicyError("git_history.paths must be a non-empty array")
        if len(raw_paths) > 8:
            raise PolicyError("git_history accepts at most 8 paths")
        paths: list[str] = []
        file_hashes: dict[str, str] = {}
        for raw_path in raw_paths:
            path, _absolute = self.workspace.require_readable(str(raw_path))
            if path not in paths:
                paths.append(path)
            file_hash = self.workspace.hash_file(path)
            if file_hash:
                file_hashes[path] = file_hash
        follow_renames = arguments.get("follow_renames", len(paths) == 1)
        if not isinstance(follow_renames, bool):
            raise PolicyError("git_history.follow_renames must be a boolean")
        if follow_renames and len(paths) != 1:
            raise PolicyError("git_history.follow_renames requires exactly one path")
        max_count = min(max(int(arguments.get("max_count", 10)), 1), 20)
        head_completed = subprocess.run(
            [self.git_executable, "rev-parse", "--verify", "HEAD"],
            cwd=self.workspace.root,
            env=sanitized_environment(
                extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=min(self.config.runtime.command_timeout_seconds, 60),
            check=False,
        )
        repository_head = decode_text(
            head_completed.stdout, self.config.runtime.encoding_fallbacks
        ).strip().lower()
        if head_completed.returncode != 0 or not repository_head:
            repository_head = "unborn"
        history_command = [
            self.git_executable,
            "log",
            "--no-show-signature",
        ]
        if follow_renames:
            history_command.append("--follow")
        history_command.extend(
            [
                f"--max-count={max_count}",
                "--format=%H%x1f%aI%x1f%s",
                "--",
                *(f":(top,literal){path}" for path in paths),
            ]
        )
        completed = subprocess.run(
            history_command,
            cwd=self.workspace.root,
            env=sanitized_environment(
                extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=min(self.config.runtime.command_timeout_seconds, 60),
            check=False,
        )
        stderr = decode_text(
            completed.stderr, self.config.runtime.encoding_fallbacks
        ).strip()
        if completed.returncode != 0 and not _is_unborn_git_history(stderr):
            raise PolicyError(f"git history failed: {stderr}")
        commits: list[dict[str, str]] = []
        output = decode_text(
            completed.stdout, self.config.runtime.encoding_fallbacks
        )
        for line in output.splitlines():
            parts = line.split("\x1f", 2)
            if len(parts) != 3:
                continue
            commits.append(
                {
                    "commit": parts[0],
                    "authored_at": parts[1],
                    "subject": parts[2][:500],
                }
            )
        self.store.record_evidence(
            task_id,
            EvidenceKind.SEARCH,
            "Bounded Git history lookup",
            metadata={
                "purpose": "git_history",
                "query": paths,
                "paths": paths,
                "follow_renames": follow_renames,
                "max_count": max_count,
                "repository_head": repository_head,
                "result_count": len(commits),
                "file_hashes": file_hashes,
                "commits": commits,
                **self._scope_metadata(len(commits)),
            },
        )
        return {
            "paths": paths,
            "follow_renames": follow_renames,
            "commits": commits,
            "count": len(commits),
        }

    def _search(self, task_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
        query = str(arguments.get("query", ""))
        purpose = str(arguments.get("purpose", "general"))
        glob = arguments.get("glob")
        if not query:
            raise PolicyError("search.query is required")
        allowed_purposes = {
            "general",
            "references",
            "forward_execution_path",
            "upstream_callers",
            "dependencies",
            "tests",
            "async",
            "state",
            "persistence",
            "cache",
            "api",
            "config",
            "exceptions",
            "implementations",
            "cross_layer_path",
        }
        if purpose not in allowed_purposes:
            raise PolicyError("search.purpose is not a supported exploration dimension")
        limit = min(max(int(arguments.get("limit", 200)), 1), 1000)
        raw_matches = (
            self._search_rg(query, glob, limit + 1)
            if self.ripgrep_executable
            else self._search_python(query, glob, limit + 1)
        )
        truncated = len(raw_matches) > limit
        matches = raw_matches[:limit]
        matched_files = sorted({item["path"] for item in matches})
        file_hashes: dict[str, str] = {}
        for path in matched_files:
            try:
                file_hash = self.workspace.hash_file(path)
            except PolicyError:
                continue
            if file_hash:
                file_hashes[path] = file_hash
        scope_metadata = (
            search_scope_snapshot(self.workspace, str(glob) if glob else None)
            if not matches
            else {}
        )
        self.store.record_evidence(
            task_id,
            EvidenceKind.SEARCH,
            f"Runtime search for {purpose}",
            metadata={
                "purpose": purpose,
                "query": query,
                "glob": glob,
                "result_count": len(matches),
                "truncated": truncated,
                "files": matched_files,
                "file_hashes": file_hashes,
                "match_refs": [
                    {
                        "path": str(item.get("path", "")),
                        "line": int(item.get("line", 0) or 0),
                    }
                    for item in matches
                    if str(item.get("path", "")).strip()
                ],
                **scope_metadata,
            },
        )
        return {"matches": matches, "count": len(matches), "truncated": truncated}

    def _search_rg(self, query: str, glob: Any, limit: int) -> list[dict[str, Any]]:
        command = [
            self.ripgrep_executable or "rg",
            "--json",
            "--line-number",
            "--color",
            "never",
        ]
        if glob:
            command.extend(["--glob", str(glob)])
        for pattern in self._protected_globs():
            command.extend(["--glob", f"!{pattern}"])
        command.extend(["--", query, "."])
        completed = subprocess.run(
            command,
            cwd=self.workspace.root,
            env=sanitized_environment(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=min(self.config.runtime.command_timeout_seconds, 60),
            check=False,
        )
        if completed.returncode not in {0, 1}:
            raise PolicyError(f"ripgrep failed: {decode_text(completed.stderr).strip()}")
        matches: list[dict[str, Any]] = []
        for raw_line in completed.stdout.splitlines():
            try:
                item = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            if item.get("type") != "match":
                continue
            data = item["data"]
            path = str(data["path"].get("text", "")).replace("\\", "/")
            if path.startswith("./"):
                path = path[2:]
            if not path or self.workspace.is_protected(path):
                continue
            matches.append(
                {
                    "path": path,
                    "line": int(data.get("line_number", 0)),
                    "text": str(data["lines"].get("text", "")).rstrip("\r\n"),
                }
            )
            if len(matches) >= limit:
                break
        return matches

    def _search_python(self, query: str, glob: Any, limit: int) -> list[dict[str, Any]]:
        matches: list[dict[str, Any]] = []
        for rel in self.workspace.iter_files():
            if glob and not Path(rel).match(str(glob)):
                continue
            try:
                snapshot = self.workspace.snapshot(rel)
                text = decode_text(snapshot.content or b"", self.config.runtime.encoding_fallbacks)
            except (OSError, UnicodeError, PolicyError):
                continue
            for line_number, line in enumerate(text.splitlines(), 1):
                if query in line:
                    matches.append({"path": rel, "line": line_number, "text": line})
                    if len(matches) >= limit:
                        return matches
        return matches

    def _git(self, *args: str) -> str:
        if self.git_executable is None:
            raise PolicyError("Git executable is unavailable outside the workspace")
        if args and args[0] == "diff":
            return self._git_diff(args)
        command = [self.git_executable, *args]
        if args and args[0] == "status":
            if "--" not in args:
                command.append("--")
            command.append(".")
            command.extend(
                f":(top,exclude,glob){pattern}" for pattern in self._protected_globs()
            )
        completed = subprocess.run(
            command,
            cwd=self.workspace.root,
            env=sanitized_environment(
                extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=min(self.config.runtime.command_timeout_seconds, 60),
            check=False,
        )
        if completed.returncode != 0:
            raise PolicyError(f"git {' '.join(args)} failed: {decode_text(completed.stderr).strip()}")
        return decode_text(completed.stdout, self.config.runtime.encoding_fallbacks)[:100_000]

    def _git_diff(self, args: tuple[str, ...]) -> str:
        separator = args.index("--") if "--" in args else len(args)
        options = list(args[1:separator])
        names = subprocess.run(
            [self.git_executable or "git", "diff", *options, "--name-only", "-z", "--", "."],
            cwd=self.workspace.root,
            env=sanitized_environment(
                extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=min(self.config.runtime.command_timeout_seconds, 60),
            check=False,
        )
        if names.returncode != 0:
            raise PolicyError(
                f"git diff failed: {decode_text(names.stderr, self.config.runtime.encoding_fallbacks).strip()}"
            )
        visible_paths = []
        for raw_path in names.stdout.split(b"\x00"):
            if not raw_path:
                continue
            path = decode_text(raw_path, self.config.runtime.encoding_fallbacks).replace("\\", "/")
            if not self.workspace.is_protected(path):
                visible_paths.append(path)
        if not visible_paths:
            return ""
        command = [
            self.git_executable or "git",
            "diff",
            *options,
            "--",
            *(f":(top,literal){path}" for path in visible_paths),
        ]
        completed = subprocess.run(
            command,
            cwd=self.workspace.root,
            env=sanitized_environment(
                extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=min(self.config.runtime.command_timeout_seconds, 60),
            check=False,
        )
        if completed.returncode != 0:
            raise PolicyError(
                f"git diff failed: {decode_text(completed.stderr, self.config.runtime.encoding_fallbacks).strip()}"
            )
        return decode_text(completed.stdout, self.config.runtime.encoding_fallbacks)[:100_000]

    def _protected_globs(self) -> tuple[str, ...]:
        patterns: list[str] = []
        for raw_pattern in self.workspace.protected_patterns:
            pattern = raw_pattern.replace("\\", "/").strip("/")
            if not pattern:
                continue
            patterns.append(pattern)
            if not pattern.endswith("/**"):
                patterns.append(f"{pattern}/**")
        return tuple(dict.fromkeys(patterns))

    @staticmethod
    def read_only_specs() -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "list_files",
                    "description": "List repository files excluding protected agent and git data.",
                    "parameters": {
                        "type": "object",
                        "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 2000}},
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a repository text file and record hash-bound evidence. Set page=true for a bounded whole-line page; follow next_read until the requested range is complete.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "start_line": {"type": "integer", "minimum": 1},
                            "end_line": {"type": "integer", "minimum": 1},
                            "page": {"type": "boolean"},
                            "expected_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                        },
                        "required": ["path"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "task_slice",
                    "description": (
                        "Expand a bounded multi-hop relationship slice from exact anchors and "
                        "record hash-bound task/cross-layer evidence."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "anchors": {
                                "type": "array",
                                "items": {"type": "string"},
                                "minItems": 1,
                                "maxItems": 10,
                            },
                            "max_depth": {"type": "integer", "minimum": 0, "maximum": 8},
                            "max_edges": {"type": "integer", "minimum": 1, "maximum": 500},
                            "max_pages": {"type": "integer", "minimum": 1, "maximum": 8},
                            "direction": {
                                "type": "string",
                                "enum": ["incoming", "outgoing", "both"],
                            },
                            "limit": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": 200,
                            },
                            "follow_runtime_flows": {"type": "boolean"},
                            "continuation_token": {"type": "string"},
                        },
                        "required": ["anchors"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "Search repository text and label the relationship dimension being investigated.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "purpose": {
                                "type": "string",
                                "enum": [
                                    "general",
                                    "references",
                                    "forward_execution_path",
                                    "upstream_callers",
                                    "dependencies",
                                    "tests",
                                    "async",
                                    "state",
                                    "persistence",
                                    "cache",
                                    "api",
                                    "config",
                                    "exceptions",
                                    "implementations",
                                    "cross_layer_path",
                                ],
                            },
                            "glob": {"type": "string"},
                            "limit": {"type": "integer", "minimum": 1, "maximum": 1000},
                        },
                        "required": ["query", "purpose"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "find_symbol",
                    "description": "Find indexed definitions. Results include confidence and parser provenance.",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "find_references",
                    "description": (
                        "Find indexed incoming callers/references and record both general-reference "
                        "and upstream-caller evidence."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {"symbol": {"type": "string"}},
                        "required": ["symbol"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "find_relationships",
                    "description": (
                        "Find indexed code, API, database, cache, config, state, event, and test "
                        "relationships for a symbol in an explicit direction. Use both only when "
                        "you intend to inspect both the forward path and upstream callers."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "symbol": {"type": "string"},
                            "direction": {
                                "type": "string",
                                "enum": ["incoming", "outgoing", "both"],
                            },
                        },
                        "required": ["symbol", "direction"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "find_tests",
                    "description": "Find tests that call an indexed symbol and record test evidence.",
                    "parameters": {
                        "type": "object",
                        "properties": {"symbol": {"type": "string"}},
                        "required": ["symbol"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "find_dependencies",
                    "description": "Find a bounded page of indexed file dependencies. Continue with continuation_token until null; all pages are required to prove complete dependency evidence.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "continuation_token": {"type": "string"},
                        },
                        "required": ["path"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "git_history",
                    "description": (
                        "Read bounded commit history for up to eight unprotected repository paths."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "paths": {
                                "type": "array",
                                "items": {"type": "string"},
                                "minItems": 1,
                                "maxItems": 8,
                            },
                            "max_count": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": 20,
                            },
                            "follow_renames": {
                                "type": "boolean",
                                "description": "Follow a single path through Git renames; defaults to true for one path.",
                            },
                        },
                        "required": ["paths"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "git_status",
                    "description": "Show concise git status.",
                    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "git_diff",
                    "description": "Show the current unstaged git diff.",
                    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
                },
            },
        ]

    @staticmethod
    def edit_specs() -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "apply_patch",
                    "description": "Apply one unified diff under the runtime-issued write permit.",
                    "parameters": {
                        "type": "object",
                        "properties": {"patch": {"type": "string"}},
                        "required": ["patch"],
                        "additionalProperties": False,
                    },
                },
            }
        ] + [spec for spec in ToolBroker.read_only_specs() if spec["function"]["name"] == "read_file"]


def _is_unborn_git_history(stderr: str) -> bool:
    lowered = stderr.lower()
    return any(
        marker in lowered
        for marker in (
            "does not have any commits yet",
            "bad revision 'head'",
        )
    )


def is_git_repository(root: Path) -> bool:
    git_executable = resolve_executable("git", excluded_roots=(root,))
    if git_executable is None:
        return False
    try:
        completed = subprocess.run(
            [git_executable, "rev-parse", "--is-inside-work-tree"],
            cwd=root,
            env=sanitized_environment(
                extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return completed.returncode == 0 and completed.stdout.strip() == b"true"


def find_git_root(start: Path) -> Path | None:
    """Return the enclosing worktree root, including for linked worktrees."""

    resolved_start = start.resolve()
    marker_root = next(
        (
            candidate
            for candidate in (resolved_start, *resolved_start.parents)
            if (candidate / ".git").exists()
        ),
        None,
    )
    excluded_root = marker_root or resolved_start
    git_executable = resolve_executable("git", excluded_roots=(excluded_root,))
    if git_executable is None:
        return marker_root
    try:
        completed = subprocess.run(
            [git_executable, "rev-parse", "--show-toplevel"],
            cwd=resolved_start,
            env=sanitized_environment(
                extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0 or not completed.stdout.strip():
        return None
    value = decode_text(completed.stdout, ("utf-8", "gb18030")).strip()
    return Path(value).resolve() if value else None


def _summarize_result(result: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key, value in result.items():
        if key in {"content", "output", "matches"}:
            summary[f"{key}_length"] = len(value)
        else:
            summary[key] = value
    return summary

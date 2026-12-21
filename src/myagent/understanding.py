from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from myagent.code_index import (
    INDEX_COVERAGE_SNAPSHOT_FIELDS,
    CodeIndex,
    TASK_SLICE_RELATIONSHIP_ORDER_VERSION,
)
from myagent.critic_sources import (
    CRITIC_SOURCE_CONTEXT_PROTOCOL as _CRITIC_SOURCE_CONTEXT_PROTOCOL,
    build_critic_source_context,
    critic_source_call_record_valid,
    critic_source_context_blockers,
    mark_critic_source_visibility,
)
from myagent.boundary_review import (
    boundary_metadata,
    boundary_review_errors,
    boundary_review_ready,
    build_boundary_review,
    collect_boundary_relationships,
    critic_source_read_valid,
)
from myagent.domain import EvidenceKind, Plan, PlanChange, TaskMode
from myagent.dependency_pages import DEPENDENCY_REF_KEYS, combine_dependency_pages
from myagent.index_records import CODE_INDEX_DERIVATION_VERSION
from myagent.errors import PolicyError
from myagent.exploration import (
    DETERMINISTIC_EXPLORATION_PROTOCOL,
    DETERMINISTIC_EXPLORATION_TOOLS,
    candidate_navigation_step_error,
)
from myagent.exploration_contracts import (
    FORWARD_PATH_RELATIONSHIP_TYPES as _FORWARD_PATH_RELATIONSHIPS,
    RELATIONSHIP_VIEW_CONTRACT_VERSION as _RELATIONSHIP_VIEW_CONTRACT_VERSION,
    UPSTREAM_CALLER_RELATIONSHIP_TYPES as _UPSTREAM_CALLER_RELATIONSHIPS,
    relationship_view_indexes as _relationship_view_indexes,
)
from myagent.models import ModelProvider
from myagent.processes import resolve_executable, sanitized_environment
from myagent.router import IntentRouter, TaskClassification
from myagent.scenarios import (
    MAX_BEHAVIORAL_FLOWS,
    MAX_CROSS_LAYER_CHAIN_LENGTH,
    MAX_CROSS_LAYER_PATHS,
    behavioral_readback_verification_target,
    build_behavioral_flows,
    build_cross_layer_candidates,
    cross_layer_verification_target,
)
from myagent.workspace import Workspace, decode_text, search_scope_snapshot
from myagent.path_classification import is_test_path


@dataclass(frozen=True)
class ChecklistItem:
    name: str
    required: bool
    status: str
    evidence_count: int = 0
    note: str = ""


# These dimensions describe optional behavior. They may be explicitly ruled out by
# the investigator, but only with a persisted rationale and evidence.
_NOT_APPLICABLE_DIMENSIONS = frozenset(
    {
        "alternative_implementations",
        "exception_paths",
        "async_paths",
        "state_reads_writes",
        "persistence",
        "cache",
        "config",
        "frontend_api",
        # A strict task can expose API and route edges without an ordered
        # static path (for example, a dynamically mounted route).  A complete
        # zero-result cross-layer probe may then close this graph-promoted
        # duty explicitly as NOT_APPLICABLE; it must never be inferred from
        # the absence of a candidate alone.
        "cross_layer_path",
        "git_history",
        "dependencies",
        "tests",
    }
)


@dataclass(frozen=True)
class ExplorationDecision:
    ready: bool
    missing: tuple[str, ...]
    artifact: dict[str, Any]


_QUALIFIED_PLAN_SYMBOL = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+$"
)


def _is_fully_qualified_plan_symbol(value: object) -> bool:
    """Return whether a plan symbol is precise enough for cross-file context.

    A plan change is file-scoped, but its causal graph often names a callee or
    state owner in another file.  Only dotted identifier paths qualify; file
    paths, expressions, and bare names remain subject to the original
    change-file binding rule.
    """

    return bool(_QUALIFIED_PLAN_SYMBOL.fullmatch(str(value).strip()))


_SIGNALS = {
    "async_paths": (
        "async", "await", "event", "queue", "consumer", "异步", "事件", "消息", "队列"
    ),
    "state_reads_writes": ("state", "status", "状态", "读写", "写入", "更新状态"),
    "persistence": ("database", " db ", "sql", "数据库", "持久化", "仓储"),
    "cache": ("cache", "redis", "缓存"),
    "config": ("config", "configuration", "environment", "配置", "环境变量"),
    "frontend_api": (
        "frontend", "vue", "react", "component", "button", "endpoint", "controller",
        "前端", "页面", "按钮", "接口",
    ),
}

_BUG_SIGNALS = (
    "bug",
    "error",
    "exception",
    "failure",
    "错误",
    "异常",
    "失败",
)

_BUG_SYMPTOM_SIGNALS = (
    "still pending",
    "remains pending",
    "stays pending",
    "does not update",
    "doesn't update",
    "not updating",
    "does not refresh",
    "doesn't refresh",
    "not refreshing",
    "fails to update",
    "fails to refresh",
    "stale state",
    "inconsistent state",
    "intermittently",
    "仍然 pending",
    "仍是 pending",
    "仍处于 pending",
    "仍显示 pending",
    "依旧 pending",
    "仍未更新",
    "仍未刷新",
    "还是 pending",
    "有时不更新",
    "有时不刷新",
    "状态不一致",
    "状态异常",
    "点击后没有刷新",
)

# Structural edges are useful for navigation but cannot, by themselves, prove
# the behavior path that authorizes a code change. Critical relationships must
# capture an executable, stateful, test, or external-effect dependency.
_CRITICAL_RELATIONSHIP_TYPES = frozenset(
    {
        "API_CALLS",
        "BINDS_EVENT",
        "CALLS",
        "CONSUMES",
        "HANDLES",
        "IMPLEMENTS",
        "INHERITS",
        "INVALIDATES_CACHE",
        "OVERRIDES",
        "PUBLISHES",
        "RAISES",
        "READS_CACHE",
        "READS_DB",
        "READS_STATE",
        "ROUTES_TO",
        "TESTS",
        "USES_CONFIG",
        "WRITES_CACHE",
        "WRITES_DB",
        "WRITES_STATE",
        "ASYNC_CALLS",
    }
)

# Evidence attached to a semantic investigation duty must not be satisfied by
# an unrelated graph edge.  The deterministic artifact builder already emits
# these scoped buckets; the audit repeats the rule so hand-edited/imported
# artifacts cannot regain the old "any task-slice edge proves everything"
# behavior.
_EVIDENCE_RELATIONSHIP_TYPES = {
    "references": None,
    "task_slice_bounds": None,
    "forward_execution_path": _FORWARD_PATH_RELATIONSHIPS,
    "upstream_callers": _UPSTREAM_CALLER_RELATIONSHIPS,
    "alternative_implementations": {"IMPLEMENTS", "INHERITS", "OVERRIDES"},
    "dependencies": {"IMPORTS", "DEPENDS_ON"},
    "exception_paths": {"RAISES", "HANDLES"},
    "async_paths": {"PUBLISHES", "CONSUMES", "ASYNC_CALLS"},
    "state_reads_writes": {"READS_STATE", "WRITES_STATE"},
    "persistence": {"READS_DB", "WRITES_DB"},
    "cache": {"READS_CACHE", "WRITES_CACHE", "INVALIDATES_CACHE"},
    "config": {"USES_CONFIG"},
    "frontend_api": {"API_CALLS", "ROUTES_TO"},
    "cross_layer_path": {"API_CALLS", "ROUTES_TO"},
    # A readback can include the route/call chain and the effect edge; permit
    # all behavioral edges here because the shared resource is audited by the
    # behavioral-flow contract itself.
    "behavioral_readback": _CRITICAL_RELATIONSHIP_TYPES,
}

_EVIDENCE_SEARCH_PURPOSES = {
    "alternative_implementations": "implementations",
    "exception_paths": "exceptions",
    "async_paths": "async",
    "state_reads_writes": "state",
    "frontend_api": "api",
    "cross_layer_path": "cross_layer_path",
    "reinvestigation_obligations": "reinvestigation",
}

_EVIDENCE_RELATIONSHIP_DIRECTIONS = {
    "forward_execution_path": {"outgoing", "both"},
    "upstream_callers": {"incoming", "both"},
}

# Semantic duties emitted by the current Task Analyzer and understood by the
# deterministic standalone artifact builder. Future duties must remain
# visible as blocking unknowns until a dedicated evidence adapter exists.
_SUPPORTED_TASK_ANALYZER_DIMENSIONS = frozenset(
    {
        "references",
        "forward_execution_path",
        "upstream_callers",
        "alternative_implementations",
        "exception_paths",
        "git_history",
        "dependencies",
        "tests",
        "async_paths",
        "state_reads_writes",
        "persistence",
        "cache",
        "config",
        "frontend_api",
        "cross_layer_path",
    }
)

# ``task_slice.unresolved_endpoints`` contains both unresolved dynamic event
# boundaries and ordinary repository relationship endpoints. Only the former
# can be closed through their typed ``resolved_*_boundaries`` fields; the latter remain a
# task-slice-bound investigation duty. Keep the accepted vocabulary explicit
# so a tampered artifact cannot smuggle an unknown relationship type through
# the deterministic audit.
_UNRESOLVED_ENDPOINT_RELATIONSHIP_TYPES = frozenset(
    {
        "API_CALLS", "ROUTES_TO", "READS_DB", "WRITES_DB", "READS_CACHE",
        "WRITES_CACHE", "INVALIDATES_CACHE", "PUBLISHES", "CONSUMES",
        "BINDS_EVENT", "UNRESOLVED_EVENT", "ASYNC_CALLS", "WRITES_STATE",
        "UNRESOLVED_STATE", "READS_STATE", "CALLS", "RAISES", "HANDLES", "TESTS", "IMPLEMENTS",
        "OVERRIDES", "INHERITS", "REFERENCES", "IMPORTS", "DEFINES",
        "DEPENDS_ON", "PACKAGE_CONTAINS",
    }
)

GRAPH_COVERAGE_PROTOCOL = "myagent-task-graph-coverage-v1"
_GRAPH_RELATIONSHIP_FIELDS = (
    "relationships",
    # The controller's internal graph calls the canonical edge collection
    # ``references``; persisted artifacts expose the same edges as
    # ``relationships``.  Count both so the report is stable across the
    # internal-to-persisted boundary.
    "references",
    "execution_paths",
    "forward_execution_paths",
    "upstream_callers",
    "state_reads",
    "state_writes",
    "async_paths",
    "exception_paths",
    "external_effects",
    "api_paths",
    "database",
    "cache",
    "config",
    "implementations",
    "dependencies",
    "tests",
    "cross_layer_paths",
    "behavioral_flows",
)
_GRAPH_COVERAGE_DIMENSIONS = {
    "forward_execution_path": "forward_execution_paths",
    "upstream_callers": "upstream_callers",
    "state_reads_writes": ("state_reads", "state_writes"),
    "async_paths": "async_paths",
    "exception_paths": "exception_paths",
    "persistence": "database",
    "cache": "cache",
    "config": "config",
    "frontend_api": "api_paths",
    "alternative_implementations": "implementations",
    "dependencies": "dependencies",
    "tests": "tests",
    "cross_layer_path": "cross_layer_paths",
    "behavioral_readback": "behavioral_flows",
}


def build_graph_coverage_report(value: dict[str, Any]) -> dict[str, Any]:
    """Summarize deterministic task-graph coverage without claiming runtime truth.

    ``value`` may be the controller's internal graph or a persisted artifact.
    The report intentionally counts unique relationship identities, because the
    same edge is exposed in several directional/semantic buckets.  Its digest
    lets the artifact audit detect a hand-edited summary independently of the
    underlying relationship arrays.
    """

    if not isinstance(value, dict):
        value = {}
    relationship_records: list[dict[str, Any]] = []

    def collect_relationships(records: object) -> None:
        if not isinstance(records, list):
            return
        for item in records:
            if not isinstance(item, dict):
                continue
            relationship_records.append(item)
            # Cross-layer and behavioral records wrap graph edges in path
            # objects. Traverse only known schema fields to keep this summary
            # deterministic and bounded.
            collect_relationships(item.get("relationship_chain"))
            for path_name in ("action_path", "observation_path"):
                path = item.get(path_name)
                if isinstance(path, dict):
                    collect_relationships(path.get("relationship_chain"))
            for effect_name in ("action_effect", "readback_effect"):
                effect = item.get(effect_name)
                if isinstance(effect, dict):
                    relationship_records.append(effect)

    for field in _GRAPH_RELATIONSHIP_FIELDS:
        collect_relationships(value.get(field, []))
    unique_relationships: dict[tuple[str, str, str], dict[str, Any]] = {}
    for item in relationship_records:
        identity = _relationship_identity(item)
        if identity is not None:
            unique_relationships.setdefault(identity, item)

    relationship_type_counts: dict[str, int] = {}
    for _src, _dst, edge_type in sorted(unique_relationships):
        relationship_type_counts[edge_type] = relationship_type_counts.get(edge_type, 0) + 1

    def count_fields(fields: Sequence[str]) -> int:
        identities: set[tuple[str, str, str]] = set()
        for field in fields:
            scoped: list[dict[str, Any]] = []

            def collect_scoped(records: object) -> None:
                if not isinstance(records, list):
                    return
                for item in records:
                    if not isinstance(item, dict):
                        continue
                    scoped.append(item)
                    collect_scoped(item.get("relationship_chain"))
                    for path_name in ("action_path", "observation_path"):
                        path = item.get(path_name)
                        if isinstance(path, dict):
                            collect_scoped(path.get("relationship_chain"))

            collect_scoped(value.get(field, []))
            identities.update(
                identity
                for item in scoped
                if (identity := _relationship_identity(item)) is not None
            )
        return len(identities)

    slice_metadata = value.get("slice_metadata")
    if not isinstance(slice_metadata, dict):
        evidence = value.get("evidence")
        evidence_map = evidence if isinstance(evidence, dict) else {}
        slice_metadata = evidence_map.get("task_slice")
    if not isinstance(slice_metadata, dict):
        slice_metadata = {}
    unresolved = value.get("unresolved_endpoints", [])
    unresolved_count = len(unresolved) if isinstance(unresolved, list) else 0
    ambiguous_anchors = slice_metadata.get("ambiguous_anchor_count", 0)
    ambiguous_endpoints = slice_metadata.get("ambiguous_endpoint_count", 0)
    navigation_ambiguities = slice_metadata.get("navigation_ambiguity_count", 0)
    try:
        ambiguous_anchors = max(0, int(ambiguous_anchors or 0))
    except (TypeError, ValueError):
        ambiguous_anchors = 0
    try:
        ambiguous_endpoints = max(0, int(ambiguous_endpoints or 0))
    except (TypeError, ValueError):
        ambiguous_endpoints = 0
    try:
        navigation_ambiguities = max(0, int(navigation_ambiguities or 0))
    except (TypeError, ValueError):
        navigation_ambiguities = 0
    try:
        diagnostic_count = max(
            0, int(slice_metadata.get("index_diagnostic_count", 0) or 0)
        )
    except (TypeError, ValueError):
        diagnostic_count = 0
    index_coverage = slice_metadata.get("index_coverage")
    if not isinstance(index_coverage, dict):
        index_coverage = value.get("index_coverage")
    coverage_incomplete = (
        isinstance(index_coverage, dict)
        and index_coverage.get("complete") is not True
    )
    truncation = {
        field: bool(slice_metadata.get(field))
        for field in (
            "truncated",
            "forward_truncated",
            "upstream_truncated",
            "continuation_token",
        )
    }
    boundary_incomplete = bool(
        unresolved_count
        or ambiguous_anchors
        or ambiguous_endpoints
        or any(truncation.values())
        or diagnostic_count > 0
        or coverage_incomplete
    )
    symbol_records: list[object] = []
    for field in ("semantic_nodes", "definitions", "entry_points", "related_symbols"):
        records = value.get(field, [])
        if isinstance(records, list):
            symbol_records.extend(records)
    symbol_keys: set[str] = set()
    for item in symbol_records:
        if isinstance(item, dict):
            identity = str(
                item.get("qualified_name") or item.get("name") or ""
            ).strip()
            if not identity:
                identity = "|".join(
                    str(item.get(key, "")).strip()
                    for key in ("file_path", "start_line", "end_line")
                ).strip("|")
        else:
            identity = str(item).strip()
        if identity:
            symbol_keys.add(identity)

    file_keys: set[str] = set()
    for field in ("files", "file_nodes", "affected_components", "supporting_components"):
        records = value.get(field, [])
        if not isinstance(records, list):
            continue
        for item in records:
            path = (
                item.get("file_path") or item.get("path")
                if isinstance(item, dict)
                else item
            )
            normalized = str(path).replace("\\", "/").strip()
            if normalized:
                file_keys.add(normalized)
    covered_dimensions: list[str] = []
    for dimension, fields in _GRAPH_COVERAGE_DIMENSIONS.items():
        field_names = (fields,) if isinstance(fields, str) else fields
        if any(
            isinstance(value.get(field), list) and value.get(field)
            for field in field_names
        ):
            covered_dimensions.append(dimension)
    report: dict[str, Any] = {
        "protocol": GRAPH_COVERAGE_PROTOCOL,
        "status": "incomplete" if boundary_incomplete else "complete",
        "runtime_verified": False,
        "relationship_count": len(unique_relationships),
        "relationship_type_counts": relationship_type_counts,
        "forward_relationship_count": count_fields(("forward_execution_paths",)),
        "upstream_relationship_count": count_fields(("upstream_callers",)),
        "symbol_count": len(symbol_keys),
        "file_count": len(file_keys),
        "covered_dimensions": covered_dimensions,
        "unresolved_endpoint_count": unresolved_count,
        "ambiguous_anchor_count": ambiguous_anchors,
        "ambiguous_endpoint_count": ambiguous_endpoints,
        "navigation_ambiguity_count": navigation_ambiguities,
        "index_diagnostic_count": diagnostic_count,
        "index_coverage_status": (
            str(index_coverage.get("status", "incomplete"))
            if isinstance(index_coverage, dict)
            else None
        ),
        "index_coverage_complete": (
            bool(index_coverage.get("complete"))
            if isinstance(index_coverage, dict)
            else None
        ),
        "index_deferred_file_count": (
            max(0, int(index_coverage.get("deferred_file_count", 0) or 0))
            if isinstance(index_coverage, dict)
            else 0
        ),
        "truncation": truncation,
    }
    canonical = json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    report["sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return report


class ExplorationController:
    def __init__(
        self,
        workspace: Workspace,
        index: CodeIndex | None,
        *,
        strict_task_analysis: bool = False,
    ) -> None:
        self.workspace = workspace
        self.index = index
        self.strict_task_analysis = strict_task_analysis

    def checkpoint(
        self,
        task: str,
        mode: TaskMode,
        evidence: Sequence[dict[str, Any]],
        *,
        classification: TaskClassification,
        initial_anchors: Sequence[str] = (),
        semantic_navigation_candidates: Sequence[dict[str, Any]] = (),
        test_mappings: Sequence[dict[str, Any]] = (),
        reinvestigation_obligations: Sequence[str] = (),
        reinvestigation_evidence_boundaries: dict[str, Sequence[str]] | None = None,
    ) -> dict[str, Any]:
        """Inspect coverage during discovery, without saving or authorizing a plan.

        Reuse the actual controller rather than trusting a model's progress
        claims. The local Plan is only an adapter for navigation inputs; its
        paths are never emitted as proposed edits or persisted as write scope.
        """
        paths: dict[str, list[str]] = {}
        current_reads: dict[str, list[dict[str, Any]]] = {}
        current_initial_anchors: list[str] = []
        # Exact task anchors retain priority over recently read navigation
        # candidates. Indexed locations must still match the current source.
        if self.index is not None:
            for anchor in initial_anchors[:12]:
                for symbol in self.index.find_anchor_symbols(str(anchor)):
                    path = str(symbol.get("file_path", ""))
                    try:
                        path, _ = self.workspace.require_readable(path)
                        if self.workspace.hash_file(path) != symbol.get("file_hash"):
                            continue
                    except (PolicyError, OSError):
                        continue
                    qualified = str(symbol.get("qualified_name", ""))
                    if qualified:
                        names = paths.setdefault(path, [])
                        if qualified not in names:
                            names.append(qualified)
                        if qualified not in current_initial_anchors:
                            current_initial_anchors.append(qualified)
        for item in reversed(evidence):
            if item.get("kind") != EvidenceKind.FILE_READ.value:
                continue
            try:
                path, _ = self.workspace.require_readable(str(item.get("path", "")))
                if self.workspace.hash_file(path) != item.get("file_hash"):
                    continue
            except (PolicyError, OSError):
                continue
            if self.index is not None and not self.index.is_indexable_source_path(path):
                continue
            paths.setdefault(path, [])
            current_reads.setdefault(path, []).append(item)
        selected_paths = list(paths)[:8]
        # Symbol queries made during discovery can identify a better anchor
        # than a file node. Bind them to a current source read and exact index
        # location whose declaration was actually returned to the model,
        # retaining only a few symbols per selected file as navigation hints.
        if self.index is not None:
            for item in reversed(evidence):
                metadata = item.get("metadata", {})
                refs = metadata.get("symbol_refs", []) if isinstance(metadata, dict) else []
                if item.get("kind") != EvidenceKind.SEARCH.value or not isinstance(refs, list):
                    continue
                for ref in refs:
                    if not isinstance(ref, dict):
                        continue
                    path = str(ref.get("file_path", ""))
                    qualified = str(ref.get("qualified_name", ""))
                    if path not in selected_paths or not qualified or len(paths[path]) >= 4:
                        continue
                    if qualified in paths[path]:
                        continue
                    start_line = ref.get("start_line")
                    if type(start_line) is not int or start_line < 1:
                        continue
                    location_read = False
                    for read in current_reads.get(path, []):
                        read_metadata = read.get("metadata", {})
                        if not isinstance(read_metadata, dict) or read_metadata.get("response_truncated") is True:
                            continue
                        first = read_metadata.get("start_line", 1)
                        last = read_metadata.get("end_line", 0)
                        if read_metadata.get("complete") is True or (
                            type(first) is int and type(last) is int
                            and 1 <= first <= start_line <= last
                        ):
                            location_read = True
                            break
                    if not location_read:
                        continue
                    matches = self.index.find_anchor_symbols(qualified)
                    exact_location = any(
                        symbol.get("file_path") == path
                        and symbol.get("file_hash") == ref.get("file_hash")
                        and symbol.get("start_line") == ref.get("start_line")
                        and symbol.get("end_line") == ref.get("end_line")
                        for symbol in matches
                    )
                    try:
                        current_hash = self.workspace.hash_file(path)
                    except (PolicyError, OSError):
                        continue
                    if exact_location and current_hash == ref.get("file_hash"):
                        paths[path].append(qualified)
        navigation = Plan(
            "Read-only investigation navigation",
            ("Inspect missing task relationships",),
            tuple(
                PlanChange(path, "Current investigation subject only", symbols=tuple(paths[path]))
                for path in selected_paths
            ),
        )
        decision = self.evaluate(
            task, navigation, mode, evidence,
            classification=classification,
            initial_anchors=current_initial_anchors,
            semantic_navigation_candidates=semantic_navigation_candidates,
            test_mappings=test_mappings,
            reinvestigation_obligations=reinvestigation_obligations,
            reinvestigation_evidence_boundaries=reinvestigation_evidence_boundaries,
            refresh_index=False,
        )
        artifact = decision.artifact
        steps = artifact["next_exploration"]
        not_applicable_candidates = not_applicable_probe_candidates(
            evidence,
            [item["name"] for item in artifact.get("checklist", [])
             if isinstance(item, dict) and item.get("status") == "missing"],
        )
        return {
            "protocol": "myagent-exploration-checkpoint-v1",
            "candidate_only": True,
            "verified": False,
            "change_scope_authorized": False,
            "navigation_paths": selected_paths,
            "navigation_anchors": [name for path in selected_paths for name in paths[path]],
            "navigation_scope_truncated": len(paths) > len(selected_paths),
            "checklist": artifact["checklist"],
            "missing": list(decision.missing),
            "graph_coverage": artifact["graph_coverage"],
            "next_exploration": steps[:24],
            "next_exploration_truncated": len(steps) > 24,
            "not_applicable_candidates": not_applicable_candidates[:16],
            "reinvestigation_obligations": list(reinvestigation_obligations),
            "next_action": (
                "Inspect the missing dimensions or provide evidence-backed NOT_APPLICABLE claims; "
                "submit a candidate plan and Understanding Artifact when ready for independent review."
                if decision.missing
                else "Submit a candidate plan and Understanding Artifact for independent review."
            ),
        }

    def evaluate(
        self,
        task: str,
        plan: Plan,
        mode: TaskMode,
        evidence: Sequence[dict[str, Any]],
        classification: TaskClassification | None = None,
        project_memory: Sequence[dict[str, Any]] = (),
        project_facts: Sequence[dict[str, Any]] = (),
        initial_anchors: Sequence[str] = (),
        initial_anchor_probes: Sequence[dict[str, Any]] = (),
        semantic_navigation_candidates: Sequence[dict[str, Any]] = (),
        test_mappings: Sequence[dict[str, Any]] = (),
        initial_task_slice: dict[str, Any] | None = None,
        reinvestigation_obligations: Sequence[str] = (),
        reinvestigation_evidence_boundaries: dict[str, Sequence[str]] | None = None,
        refresh_index: bool = True,
    ) -> ExplorationDecision:
        classification = classification or IntentRouter().classify(task)
        if self.index is not None and refresh_index:
            self.index.refresh()
        current_searches = [
            item
            for item in evidence
            if item.get("kind") == EvidenceKind.SEARCH.value
            and self._search_is_current(item)
        ]
        # A purpose label alone is not evidence that the search challenged the
        # current task model.  Keep zero-result searches as explicit probes,
        # but require result-bearing searches to carry a query related to the
        # task or one of the planned targets.
        relevant_searches = [
            item
            for item in current_searches
            if self._search_is_relevant(item, task, plan)
        ]
        dependency_progress = _dependency_probe_progress(
            relevant_searches, self.workspace, self.index,
        )
        completed_dependency_paths = {
            item["metadata"]["query"] for item in dependency_progress["complete_searches"]
        }
        complete_relevant_searches = [
            item
            for item in relevant_searches
            if item.get("metadata", {}).get("truncated") is not True
            and "dependency_page" not in item.get("metadata", {})
            and not (
                item.get("metadata", {}).get("purpose") == "dependencies"
                and item.get("metadata", {}).get("query") in completed_dependency_paths
            )
        ] + dependency_progress["complete_searches"]
        reinvestigation_searches = [
            item
            for item in current_searches
            if item.get("metadata", {}).get("truncated") is not True
            and "dependency_page" not in item.get("metadata", {})
            and not (
                item.get("metadata", {}).get("purpose") == "dependencies"
                and item.get("metadata", {}).get("query") in completed_dependency_paths
            )
            and str(item.get("metadata", {}).get("query", "")).strip()
        ]
        purposes = {
            str(item.get("metadata", {}).get("purpose"))
            for item in complete_relevant_searches
        }
        target_source_paths = _existing_plan_source_paths(plan, self.workspace)
        dependency_probe_paths = _covered_dependency_probe_paths(
            complete_relevant_searches, self.workspace
        )
        history_probe_paths = _covered_history_probe_paths(
            complete_relevant_searches, self.workspace
        )
        semantic_required = self._required_dimensions(task, mode, classification)
        # A failed implementation or acceptance review can prove that the
        # original task model missed a concrete caller/consumer/path. Carry
        # those obligations into the deterministic checklist so a rebuilt
        # artifact cannot pass merely by repeating the original exploration.
        reinvestigation_required = {
            str(item).strip().casefold()
            for item in reinvestigation_obligations
            if str(item).strip()
        }
        required = set(semantic_required)
        graph = self._task_graph(plan, current_searches, initial_anchors)
        semantic_navigation_candidates = _filter_deterministically_bound_candidates(
            semantic_navigation_candidates,
            graph,
        )
        # Understanding only needs current source coverage for the symbols and
        # relationship witnesses that define this task.  The EDIT/preflight
        # gate still calls ``_current_target_reads`` without a graph and thus
        # requires complete target-file coverage before a patch is authorized.
        target_reads = self._current_target_reads(plan, evidence, graph=graph)
        flow_input = {
            "entry_points": graph["definitions"],
            "relationships": graph["references"],
            "forward_execution_paths": graph["forward_execution_paths"],
            "external_effects": graph["external_effects"],
            "config": graph["config"],
            "state_reads": graph["state_reads"],
            "state_writes": graph["state_writes"],
        }
        cross_layer_paths = build_cross_layer_candidates(flow_input, max_paths=16)
        behavioral_flows = build_behavioral_flows(
            {**flow_input, "cross_layer_paths": cross_layer_paths}
        )
        graph_coverage = build_graph_coverage_report(graph)
        readback_resources = _mutation_resources(graph)
        behavioral_readback_required = bool(
            self.strict_task_analysis
            and classification.task_type == "bugfix"
            and _text_requires_behavioral_readback(task)
            and readback_resources
        )
        graph["behavioral_readback_resources"] = readback_resources
        # Strict analysis is the product's correctness gate, even when the
        # router selected FAST for a short prompt.  Once the deterministic
        # slice discovers behavioral dimensions (for example API_CALLS and
        # ROUTES_TO), those dimensions must become explicit duties; otherwise
        # a fast route could silently skip the cross-layer path required by
        # the article's frontend-to-backend model.
        if classification.needs_graph or self.strict_task_analysis:
            required.update(_graph_required_dimensions(graph))
        slice_truncated = any(
            bool(graph["slice_metadata"].get(field))
            for field in (
                "truncated", "forward_truncated", "upstream_truncated",
                "ambiguous_anchor_count", "ambiguous_endpoint_count",
                "unresolved_plan_symbol_count",
                "index_diagnostic_count",
            )
        )
        unresolved_slice = bool(
            self.strict_task_analysis
            and graph["slice_metadata"].get("unresolved_endpoint_count")
        )
        slice_truncated = slice_truncated or unresolved_slice
        checklist = [
            ChecklistItem(
                "target_files",
                True,
                "covered" if target_reads["complete"] else "missing",
                len(target_reads["paths"]),
                "Every existing planned target must have current hash-bound coverage for its task-relevant source ranges; EDIT still requires the complete file.",
            )
        ]
        if reinvestigation_required:
            checklist.append(
                ChecklistItem(
                "reinvestigation_obligations",
                True,
                "covered"
                if _reinvestigation_evidence_covers(
                    reinvestigation_obligations,
                    reinvestigation_searches,
                    reinvestigation_evidence_boundaries,
                )
                else "missing",
                len(reinvestigation_required),
                "Every concrete counterexample from a prior review must be re-investigated with current evidence.",
                )
            )
        checklist.append(
            ChecklistItem(
                "entry_points",
                True,
                "covered" if graph["definitions"] or target_reads["paths"] else "missing",
                    len(graph["definitions"]),
                    "A file anchor is retained when no indexed symbol is available.",
                )
            )
        checklist.append(
            ChecklistItem(
                "symptom",
                True,
                "covered" if str(task).strip() else "missing",
                1 if str(task).strip() else 0,
                "The user-visible symptom or requested behavior must remain explicit in the artifact.",
            )
        )
        if self.index is not None:
            slice_metadata = graph["slice_metadata"]
            slice_issue = (
                "ambiguous relationship endpoints require qualified anchors or explicit disambiguation"
                if slice_metadata.get("ambiguous_anchor_count")
                or slice_metadata.get("ambiguous_endpoint_count")
                else "one or more planned symbols did not resolve exactly in the current index"
                if slice_metadata.get("unresolved_plan_symbol_count")
                else "unresolved local dependency endpoints require qualified symbols or explicit investigation"
                if slice_metadata.get("unresolved_endpoint_count")
                else "one or more task-slice files could not be analyzed; repair the index diagnostic before editing"
                if slice_metadata.get("index_diagnostic_count")
                else "the bounded relationship slice was truncated; narrow anchors or inspect specific relationships before editing"
                if slice_truncated
                else "the bounded relationship slice is complete"
            )
            checklist.append(
                ChecklistItem(
                    "task_slice_bounds",
                    slice_truncated,
                    "missing" if slice_truncated else "covered",
                    int(graph["slice_metadata"].get("relationship_count", 0)),
                    slice_issue,
                )
            )
        for dimension in (
            "references", "forward_execution_path", "upstream_callers",
            "alternative_implementations", "exception_paths", "git_history",
            "dependencies", "tests", "async_paths",
            "state_reads_writes", "persistence", "cache", "config", "frontend_api",
            "cross_layer_path",
        ):
            is_required = dimension in required
            if dimension in {"dependencies", "git_history"} and not target_source_paths:
                # These file-scoped checks have no subject for a create-only plan.
                is_required = False
            purpose = _purpose_for_dimension(dimension)
            inspected = purpose in purposes
            if dimension == "dependencies" and target_source_paths:
                inspected = target_source_paths.issubset(dependency_probe_paths)
            elif dimension == "git_history" and target_source_paths:
                inspected = target_source_paths.issubset(history_probe_paths)
            result_count = _purpose_result_count(complete_relevant_searches, purpose)
            if dimension == "cross_layer_path":
                # A named probe is not enough when a static candidate exists:
                # the indexed graph must still yield an ordered path.  When
                # strict exploration finds no candidate, a complete relevant
                # zero-result probe is an explicit observation that can be
                # closed by the investigator with evidence-backed
                # NOT_APPLICABLE.  Compatibility mode retains its historical
                # zero-result behavior.
                inspected = inspected and (
                    bool(cross_layer_paths)
                    or (self.strict_task_analysis and result_count == 0)
                )
            needs_explicit_exclusion = bool(
                self.strict_task_analysis
                and is_required
                and dimension in _NOT_APPLICABLE_DIMENSIONS
                and inspected
                and result_count == 0
            )
            checklist.append(
                ChecklistItem(
                    dimension,
                    is_required,
                    "covered" if inspected and not needs_explicit_exclusion else (
                        "missing" if is_required else "not_required"
                    ),
                    result_count,
                    (
                        "The zero-result probe must be closed with an evidence-backed NOT_APPLICABLE claim."
                        if needs_explicit_exclusion
                        else "A zero-result search is an explicit inspection in compatibility mode."
                        if inspected and result_count == 0
                        else ""
                    ),
                )
            )
        if behavioral_readback_required:
            checklist.append(
                ChecklistItem(
                    "behavioral_readback",
                    True,
                    "covered" if behavioral_flows else "missing",
                    len(behavioral_flows),
                    (
                        "Indexed write and readback paths share resource(s): "
                        + ", ".join(readback_resources)
                        if behavioral_flows
                        else "Find a frontend/API readback path for written resource(s): "
                        + ", ".join(readback_resources)
                    ),
                )
            )

        # The Task Analyzer contract is intentionally extensible.  If a newer
        # router (or a repository-specific policy) declares a duty that this
        # controller does not yet understand, keep that duty visible and
        # blocking instead of silently dropping it from the checklist.  This
        # preserves the article's fail-closed rule: an unimplemented
        # investigation dimension cannot be mistaken for completed coverage.
        known_checklist_dimensions = {item.name for item in checklist}
        for dimension in sorted(required - known_checklist_dimensions):
            checklist.append(
                ChecklistItem(
                    dimension,
                    True,
                    "missing",
                    0,
                    "Task Analyzer declared an unsupported investigation duty; "
                    "the duty needs an explicit evidence adapter before editing.",
                )
            )

        missing = tuple(
            item.name for item in checklist if item.required and item.status == "missing"
        )
        required_items = [item for item in checklist if item.required]
        covered_items = [item for item in required_items if item.status == "covered"]
        evidence_by_dimension = _exploration_evidence_by_dimension(
            checklist,
            target_reads=target_reads,
            graph=graph,
            complete_relevant_searches=complete_relevant_searches,
            task=task,
            reinvestigation_obligations=reinvestigation_obligations,
            reinvestigation_evidence=reinvestigation_searches,
            reinvestigation_evidence_boundaries=reinvestigation_evidence_boundaries,
        )
        evidence_manifest = _evidence_manifest(evidence_by_dimension)
        next_exploration = _next_exploration_steps(
            checklist,
            plan,
            graph,
            task,
            semantic_navigation_candidates=semantic_navigation_candidates,
            test_mappings=[
                *[
                    item for item in test_mappings
                    if isinstance(item, dict)
                ],
                *[
                    item for item in graph.get("test_mappings", [])
                    if isinstance(item, dict)
                ],
            ],
            exact_initial_anchors=initial_anchors,
            target_source_paths=target_source_paths,
            dependency_probe_paths=dependency_probe_paths,
            history_probe_paths=history_probe_paths,
            dependency_continuations=dependency_progress["continuations"],
            pending_target_reads=target_reads["pending"],
        )
        artifact = {
            "task": task,
            "change_intent": [asdict(change) for change in plan.intended_changes],
            "boundary_relationships": collect_boundary_relationships(self.index, graph),
            "symptom": task,
            "mode": mode.value,
            "task_analysis": classification.to_dict(),
            "initial_anchors": graph.get("initial_anchors", []),
            # Preserve the pre-plan bounded expansion as advisory evidence.
            # The controller still recomputes the authoritative slice from the
            # proposed plan, but retaining this snapshot lets reviewers see
            # whether the model's first plan ignored an already visible path.
            "initial_task_slice": dict(initial_task_slice or {}),
            "semantic_navigation_candidates": [
                dict(item)
                for item in semantic_navigation_candidates
                if isinstance(item, dict)
            ],
            "unresolved_plan_symbols": graph.get("unresolved_plan_symbols", []),
                "index_diagnostics": list(
                    graph.get("slice_metadata", {}).get("index_diagnostics", [])
                ),
                "index_coverage": graph.get("slice_metadata", {}).get(
                    "index_coverage"
                ),
            "entry_points": graph["definitions"],
            "test_mappings": graph.get("test_mappings", []),
            "test_anchors": [
                str(item.get("test_symbol", "")).strip()
                for item in graph.get("test_mappings", [])
                if isinstance(item, dict) and str(item.get("test_symbol", "")).strip()
            ],
            "related_symbols": graph["related_symbols"],
            "file_nodes": graph.get("file_nodes", []),
            "semantic_nodes": graph.get("semantic_nodes", []),
            "graph_coverage": graph_coverage,
            # Canonical task-graph edge collection. Direction-specific views
            # below remain available for callers that need traversal semantics.
            "relationships": graph["references"],
            "execution_paths": graph["references"],
            "forward_execution_paths": graph["forward_execution_paths"],
            "cross_layer_paths": cross_layer_paths,
            "behavioral_flows": behavioral_flows,
            "behavioral_readback_resources": readback_resources,
            "upstream_callers": graph["upstream_callers"],
            "critical_relationships": [],
            "directional_path_semantics": "indexed-reachability-candidates-not-proven-runtime-traces",
            "state_reads": graph["state_reads"],
            "state_writes": graph["state_writes"],
            "async_paths": graph["async_paths"],
            "exception_paths": graph["exception_paths"],
            "external_effects": graph["external_effects"],
            "api_paths": graph["api_paths"],
            "database": graph["database"],
            "cache": graph["cache"],
            "config": graph["config"],
            "implementations": graph["implementations"],
            "git_context": graph["git_context"],
            "project_memory": _project_memory_provenance(project_memory),
            "project_facts": _project_facts_provenance(project_facts),
            "dependencies": graph["dependencies"],
            "tests": graph["tests"],
            "unresolved_endpoints": list(
                graph.get("slice_metadata", {}).get("unresolved_endpoints", [])
            ),
            "external_endpoints": list(
                graph.get("slice_metadata", {}).get("external_endpoints", [])
            ),
            "resolved_event_boundaries": [],
            "resolved_state_boundaries": [],
            "root_cause_hypotheses": [],
            "invariants": [],
            "affected_components": graph["files"],
            "supporting_components": [],
            "checklist": [asdict(item) for item in checklist],
            "reinvestigation_obligations": list(
                str(item).strip()
                for item in reinvestigation_obligations
                if str(item).strip()
            ),
            "reinvestigation_evidence_boundaries": {
                str(key): list(values)
                for key, values in (reinvestigation_evidence_boundaries or {}).items()
            },
            "not_applicable": [],
            "exploration_coverage": {
                "required": len(required_items),
                "covered": len(covered_items),
                "not_applicable": 0,
                "missing": len(required_items) - len(covered_items),
                "satisfied": len(covered_items),
                "ratio": (
                    len(covered_items) / len(required_items)
                    if required_items else 1.0
                ),
                "evidence_by_dimension": evidence_by_dimension,
                "evidence_manifest": evidence_manifest,
            },
            "next_exploration": next_exploration,
            "unknowns": list(missing),
            "blocking_unknowns": list(missing),
            "non_blocking_unknowns": [],
            "evidence": {
                "source": "runtime-evidence-and-sqlite-index",
                "root": str(self.workspace.root),
                "target_reads": target_reads["paths"],
                "target_read_refs": target_reads.get("refs", []),
                "search_purposes": sorted(purposes),
                "search_queries": [
                    {
                        "purpose": item.get("metadata", {}).get("purpose"),
                        "query": item.get("metadata", {}).get("query"),
                        "glob": item.get("metadata", {}).get("glob"),
                        "result_count": int(item.get("metadata", {}).get("result_count", 0)),
                        "truncated": item.get("metadata", {}).get("truncated") is True,
                        "relevant": item in relevant_searches,
                        **{
                            key: item.get("metadata", {}).get(key)
                            for key in (
                                "scope_file_hashes",
                                "scope_sha256",
                                "scope_truncated",
                                "scope_unreadable",
                                "follow_runtime_flows",
                                "relationship_count",
                                "relationship_refs",
                            )
                            if key in item.get("metadata", {})
                        },
                    }
                    for item in current_searches
                ],
                "task_slice": graph["slice_metadata"],
                "initial_task_slice": dict(initial_task_slice or {}),
                "initial_anchor_probes": list(initial_anchor_probes),
                "semantic_navigation_candidates": [
                    dict(item)
                    for item in semantic_navigation_candidates
                    if isinstance(item, dict)
                ],
                "evidence_by_dimension": evidence_by_dimension,
                "evidence_manifest": evidence_manifest,
            },
            "exploration_complete": not missing,
            "verified": False,
            "critic_verdict": "not_run",
            "verification_note": (
                "Deterministic exploration requirements are satisfied; independent "
                "understanding review has not run."
                if not missing
                else "Resolve every required unknown before editing."
            ),
        }
        # Recompute after all persisted graph views (including nested
        # cross-layer/readback paths) have been attached. This keeps the
        # protocol digest identical to what the artifact audit will rebuild.
        artifact["graph_coverage"] = build_graph_coverage_report(artifact)
        return ExplorationDecision(not missing, missing, artifact)


    def _required_dimensions(
        self,
        task: str,
        mode: TaskMode,
        classification: TaskClassification | None = None,
    ) -> set[str]:
        required: set[str] = set()
        if mode in {TaskMode.BOUNDED, TaskMode.DEEP}:
            required.update(
                ("references", "forward_execution_path", "upstream_callers", "tests")
            )
        if mode == TaskMode.DEEP:
            required.update(
                ("dependencies", "alternative_implementations", "git_history")
            )
        normalized = f" {task.lower()} "
        if any(_contains_signal(normalized, keyword) for keyword in _BUG_SIGNALS) or any(
            _contains_signal(normalized, keyword) for keyword in _BUG_SYMPTOM_SIGNALS
        ):
            required.update(
                ("alternative_implementations", "exception_paths", "git_history")
            )
        for dimension, keywords in _SIGNALS.items():
            if any(_contains_signal(normalized, keyword) for keyword in keywords):
                required.add(dimension)
        if classification is not None and self.strict_task_analysis:
            required.update(classification.required_dimensions)
        return required

    def _current_target_reads(
        self,
        plan: Plan,
        evidence: Sequence[dict[str, Any]],
        *,
        graph: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        relevant_ranges = _target_relevant_ranges(plan, graph)
        covered: list[str] = []
        refs: list[dict[str, Any]] = []
        pending: list[dict[str, Any]] = []
        complete = True
        for change in plan.intended_changes:
            try:
                relative_path, _absolute = self.workspace.require_writable(change.path)
                snapshot = self.workspace.snapshot(relative_path, allow_missing=True)
            except PolicyError:
                complete = False
                continue
            if change.operation == "create" and not snapshot.exists:
                covered.append(relative_path)
                continue
            matches = [
                item
                for item in evidence
                if item.get("kind") == EvidenceKind.FILE_READ.value
                and item.get("path") == snapshot.path
                and item.get("file_hash") == snapshot.sha256
            ]
            required_ranges = relevant_ranges.get(snapshot.path, [])
            if required_ranges:
                total = len(decode_text(snapshot.content or b"").splitlines())
                required_ranges = [
                    (max(1, first), min(total, last))
                    for first, last in required_ranges
                    if first <= total and total > 0
                ]
                if required_ranges:
                    read_ranges = _read_evidence_ranges(matches, total)
                else:
                    read_ranges = []
                if required_ranges and _ranges_cover_ranges(read_ranges, required_ranges):
                    covered.append(snapshot.path)
                    first = min(start for start, _end in required_ranges)
                    last = max(end for _start, end in required_ranges)
                    refs.append(
                        {
                            "kind": "file_read",
                            "path": snapshot.path,
                            "file_hash": snapshot.sha256,
                            "start_line": first,
                            "end_line": last,
                            "complete": True,
                            "coverage": "task_relevant_ranges",
                            "required_ranges": [list(item) for item in required_ranges],
                        }
                    )
                elif required_ranges:
                    complete = False
                    for first, last in _missing_line_ranges(required_ranges, read_ranges):
                        pending.append(
                            {
                                "path": snapshot.path,
                                "start_line": first,
                                "end_line": last,
                                "page": True,
                                "expected_sha256": snapshot.sha256,
                            }
                        )
                if required_ranges:
                    continue
            if _reads_cover_file(matches):
                covered.append(snapshot.path)
                latest = matches[-1]
                metadata = latest.get("metadata", {})
                refs.append(
                    {
                        "kind": "file_read",
                        "path": snapshot.path,
                        "file_hash": str(latest.get("file_hash", snapshot.sha256)),
                        "start_line": int(metadata.get("start_line", 1) or 1),
                        "end_line": int(metadata.get("end_line", 0) or 0),
                        "complete": True,
                    }
                )
            else:
                complete = False
                if snapshot.exists:
                    total = len(decode_text(snapshot.content or b"").splitlines())
                    ranges = []
                    for read in matches:
                        metadata = read.get("metadata", {})
                        if not isinstance(metadata, dict) or metadata.get("response_truncated") is True:
                            continue
                        first, last, count = (metadata.get(key) for key in ("start_line", "end_line", "total_lines"))
                        if (all(type(value) is int for value in (first, last, count))
                            and count == total and 1 <= first <= last <= total):
                            ranges.append((first, last))
                    cursor, stop = 1, total
                    for first, last in sorted(ranges):
                        if first > cursor:
                            stop = first - 1
                            break
                        cursor = max(cursor, last + 1)
                    pending.append({
                        "path": snapshot.path, "start_line": cursor, "page": True,
                        "expected_sha256": snapshot.sha256,
                        **({"end_line": stop} if stop >= cursor else {}),
                    })
        return {"complete": complete, "paths": covered, "refs": refs, "pending": pending}

    def _search_is_current(self, item: dict[str, Any]) -> bool:
        metadata = item.get("metadata", {})
        file_hashes = metadata.get("file_hashes", {})
        if not isinstance(file_hashes, dict):
            return False
        if int(metadata.get("result_count", 0)) > 0 and not file_hashes:
            return False
        for path, expected_hash in file_hashes.items():
            try:
                if self.workspace.hash_file(path) != expected_hash:
                    return False
            except PolicyError:
                return False
        return True

    @staticmethod
    def _ambiguity_resolution_bindings(
        evidence: Sequence[dict[str, Any]],
    ) -> dict[tuple[str, str, str, int], dict[str, Any]]:
        """Return source-bound candidate resolutions proved by controller probes.

        A global ``find_symbol`` hit is only a navigation hint.  It becomes a
        relationship resolution when the same bounded probe also returns an
        indexed edge whose source, destination, file, and line match the
        ambiguous edge witness.  This keeps the controller useful without
        allowing a candidate's mere existence to close an unknown.
        """

        symbol_hits: dict[tuple[str, str], bool] = {}
        relationship_hits: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for item in evidence:
            if item.get("kind") != EvidenceKind.SEARCH.value:
                continue
            metadata = item.get("metadata", {})
            if not isinstance(metadata, dict):
                continue
            resolution = metadata.get("ambiguity_resolution")
            if not isinstance(resolution, dict):
                continue
            endpoint = str(resolution.get("endpoint", "")).strip()
            candidate = str(resolution.get("candidate", "")).strip()
            if not endpoint or not candidate:
                continue
            purpose = str(metadata.get("purpose", "")).strip().casefold()
            if purpose == "general":
                exact = any(
                    isinstance(ref, dict)
                    and str(ref.get("qualified_name", "")).strip() == candidate
                    and re.fullmatch(
                        r"[0-9a-fA-F]{64}", str(ref.get("file_hash", "")).strip()
                    )
                    for ref in metadata.get("symbol_refs", [])
                    if isinstance(metadata.get("symbol_refs", []), list)
                )
                if exact and metadata.get("truncated") is not True:
                    symbol_hits[(endpoint, candidate)] = True
                continue
            refs = metadata.get("relationship_refs", [])
            if not isinstance(refs, list):
                continue
            relationship_hits.setdefault((endpoint, candidate), []).extend(
                ref for ref in refs if isinstance(ref, dict)
            )

        resolved: dict[tuple[str, str, str, int], dict[str, Any]] = {}
        for (endpoint, candidate), refs in relationship_hits.items():
            if not symbol_hits.get((endpoint, candidate)):
                continue
            for ref in refs:
                source = str(ref.get("src_symbol", "")).strip()
                destination = str(ref.get("dst_symbol", "")).strip()
                witness_source = ""
                if source == candidate:
                    witness_source = destination
                elif destination == candidate:
                    witness_source = source
                expected_source = str(
                    next(
                        (
                            item.get("metadata", {})
                            .get("ambiguity_resolution", {})
                            .get("source", "")
                            for item in evidence
                            if isinstance(item.get("metadata"), dict)
                            and isinstance(
                                item.get("metadata", {}).get("ambiguity_resolution"),
                                dict,
                            )
                            and str(
                                item.get("metadata", {})
                                .get("ambiguity_resolution", {})
                                .get("endpoint", "")
                            ).strip()
                            == endpoint
                            and str(
                                item.get("metadata", {})
                                .get("ambiguity_resolution", {})
                                .get("candidate", "")
                            ).strip()
                            == candidate
                        ),
                        "",
                    )
                ).strip()
                if expected_source and witness_source != expected_source:
                    continue
                file_path = str(ref.get("file_path", "")).replace("\\", "/").strip()
                line = int(ref.get("line", 0) or 0)
                expected_file = str(
                    next(
                        (
                            item.get("metadata", {})
                            .get("ambiguity_resolution", {})
                            .get("file_path", "")
                            for item in evidence
                            if isinstance(item.get("metadata"), dict)
                            and isinstance(
                                item.get("metadata", {}).get("ambiguity_resolution"),
                                dict,
                            )
                            and str(
                                item.get("metadata", {})
                                .get("ambiguity_resolution", {})
                                .get("endpoint", "")
                            ).strip()
                            == endpoint
                            and str(
                                item.get("metadata", {})
                                .get("ambiguity_resolution", {})
                                .get("candidate", "")
                            ).strip()
                            == candidate
                        ),
                        "",
                    )
                ).replace("\\", "/").strip()
                expected_line = int(
                    next(
                        (
                            item.get("metadata", {})
                            .get("ambiguity_resolution", {})
                            .get("line", 0)
                            for item in evidence
                            if isinstance(item.get("metadata"), dict)
                            and isinstance(
                                item.get("metadata", {}).get("ambiguity_resolution"),
                                dict,
                            )
                            and str(
                                item.get("metadata", {})
                                .get("ambiguity_resolution", {})
                                .get("endpoint", "")
                            ).strip()
                            == endpoint
                            and str(
                                item.get("metadata", {})
                                .get("ambiguity_resolution", {})
                                .get("candidate", "")
                            ).strip()
                            == candidate
                        ),
                        0,
                    )
                    or 0
                )
                if expected_file and file_path != expected_file:
                    continue
                if expected_line and line != expected_line:
                    continue
                key = (endpoint, candidate, file_path, line)
                resolved[key] = {
                    "endpoint": endpoint,
                    "candidate": candidate,
                    # The controller may omit source metadata in its query
                    # envelope; the returned relationship is still required
                    # to provide the exact source witness.
                    "source": expected_source or source,
                    "file_path": file_path,
                    "line": line,
                    "edge_type": str(ref.get("edge_type", "")).upper(),
                    "relationship": dict(ref),
                }
                break
        return resolved

    @staticmethod
    def _search_is_relevant(item: dict[str, Any], task: str, plan: Plan) -> bool:
        metadata = item.get("metadata", {})
        raw_query = metadata.get("query", "")
        query = str(raw_query).strip()
        if not query:
            return False
        purpose = str(metadata.get("purpose", "")).casefold()
        planned_paths = {
            os.path.normcase(os.path.normpath(change.path.replace("\\", "/")))
            for change in plan.intended_changes
        }
        if (
            purpose == "dependencies"
            and isinstance(raw_query, str)
            and os.path.normcase(os.path.normpath(query.replace("\\", "/")))
            in planned_paths
        ):
            return True
        if purpose == "git_history":
            raw_paths = metadata.get("paths", raw_query)
            if isinstance(raw_paths, list) and any(
                isinstance(path, str)
                and os.path.normcase(os.path.normpath(path.replace("\\", "/")))
                in planned_paths
                for path in raw_paths
            ):
                return True
        corpus = " ".join(
            [
                task,
                plan.summary,
                *(change.path for change in plan.intended_changes),
                *(symbol for change in plan.intended_changes for symbol in change.symbols),
            ]
        ).casefold()
        # Queries can be regexes (the runtime search tool accepts them), so
        # extract plain identifier/word fragments rather than comparing the
        # raw expression.  One overlapping fragment is enough to establish a
        # minimal link to the planned change.
        fragments = [part.casefold() for part in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}|[\u4e00-\u9fff]{2,}", query)]
        if not fragments:
            return False
        if any(fragment in corpus for fragment in fragments):
            return True
        # These are conventional probes used when the task is phrased in a
        # different language or uses a domain-specific name not present in a
        # short plan summary. They still carry semantic intent by dimension;
        # arbitrary unrelated terms do not pass this fallback.
        generic_by_purpose = {
            "references": {"ref", "reference", "call", "calls", "usage", "value"},
            "forward_execution_path": {
                "call", "calls", "callee", "downstream", "forward", "execution", "value"
            },
            "upstream_callers": {
                "ref", "reference", "caller", "callers", "upstream", "usage", "value"
            },
            "tests": {"test", "tests", "spec", "fixture"},
            "state": {"state", "status", "value", "field", "update"},
            "cache": {"cache", "cached", "redis", "invalidate"},
            "api": {"api", "route", "endpoint", "http", "post", "get"},
            "cross_layer_path": {
                "cross", "layer", "frontend", "backend", "route", "endpoint",
                "api", "path", "flow", "chain", "client", "handler",
            },
            "exceptions": {"error", "exception", "failure", "raise", "catch"},
            "implementations": {"impl", "implementation", "override", "inherit"},
            "dependencies": {"import", "include", "dependency", "require"},
            "persistence": {"db", "database", "sql", "persist", "save", "load"},
            "config": {"config", "configuration", "env", "environment"},
            "async": {"async", "await", "event", "queue", "consumer", "publish"},
            "git_history": {"history", "commit", "log", "change"},
        }
        return any(fragment in generic_by_purpose.get(purpose, set()) for fragment in fragments)

    def _task_graph(
        self,
        plan: Plan,
        evidence: Sequence[dict[str, Any]],
        initial_anchors: Sequence[str] = (),
    ) -> dict[str, Any]:
        definitions: list[dict[str, Any]] = []
        references: list[dict[str, Any]] = []
        dependencies: list[dict[str, Any]] = []
        unresolved_plan_symbols: list[dict[str, str]] = []
        test_mappings: list[dict[str, Any]] = []
        authoritative_initial_anchors = [
            str(item).strip() for item in initial_anchors if str(item).strip()
        ]
        ambiguity_bindings = self._ambiguity_resolution_bindings(evidence)
        resolved_ambiguity_endpoints: list[dict[str, Any]] = []
        files = {change.path.replace("\\", "/") for change in plan.intended_changes}
        if self.index is not None:
            for change in plan.intended_changes:
                change_path = change.path.replace("\\", "/")
                found: list[dict[str, Any]] = []
                for symbol in change.symbols:
                    matches = self.index.find_anchor_symbols(symbol)
                    path_matches = [
                        item
                        for item in matches
                        if str(item.get("file_path", "")).replace("\\", "/")
                        == change_path
                    ]
                    if path_matches:
                        found.extend(path_matches)
                    elif matches and _is_fully_qualified_plan_symbol(symbol):
                        # A plan may name a supporting symbol in a different
                        # file than the file being edited (for example, a
                        # config-stack method that the target handler calls).
                        # Exact qualified matches are safe context anchors;
                        # they must not be reported as unresolved merely
                        # because the change scope is another file.  Keep
                        # ambiguous or unqualified matches conservative so a
                        # typo cannot silently widen the task graph.
                        qualified = {
                            str(item.get("qualified_name", "")).strip()
                            for item in matches
                            if str(item.get("qualified_name", "")).strip()
                        }
                        if len(qualified) == 1:
                            found.extend(matches)
                        else:
                            unresolved_plan_symbols.append(
                                {"symbol": str(symbol), "path": change_path}
                            )
                    else:
                        unresolved_plan_symbols.append(
                            {"symbol": str(symbol), "path": change_path}
                        )
                if not found:
                    # A path-only plan is a file-level navigation anchor.  Do
                    # not promote every definition in that file into the task
                    # graph: doing so turns "this file is relevant" into an
                    # unsupported claim that every local symbol is relevant.
                    found.extend(
                        item
                        for item in self.index.find_symbols_in_file(change_path)
                        if str(item.get("kind", "")) == "file"
                    )
                definitions.extend(found)
                dependencies.extend(self.index.find_dependencies(change_path))
            production_definitions: list[dict[str, Any]] = []
            mapped_production_anchors: list[str] = []
            for definition in definitions:
                definition_path = str(definition.get("file_path", ""))
                definition_kind = str(definition.get("kind", ""))
                is_test_definition = (
                    definition_kind == "test" or _is_test_path(definition_path)
                )
                if not is_test_definition:
                    production_definitions.append(definition)
                    continue
                test_symbol = str(definition.get("qualified_name", "")).strip()
                witnesses: list[dict[str, Any]] = []
                mapped: set[str] = set()
                if test_symbol:
                    for edge in self.index.find_relationships(
                        test_symbol, direction="outgoing", limit=200
                    ):
                        if str(edge.get("edge_type", "")).upper() != "TESTS":
                            continue
                        destination = str(edge.get("dst_symbol", "")).strip()
                        candidates = {
                            str(item.get("qualified_name", "")).strip()
                            for item in self.index.find_anchor_symbols(destination, limit=50)
                            if str(item.get("qualified_name", "")).strip()
                            and str(item.get("kind", "")) != "test"
                            and not _is_test_path(str(item.get("file_path", "")))
                        }
                        witnesses.append({
                            "test_symbol": test_symbol,
                            "production_query": destination,
                            "edge_type": "TESTS",
                            "file_path": str(edge.get("file_path", "")),
                            "line": int(edge.get("line", 0) or 0),
                            "candidates": sorted(candidates),
                        })
                        if len(candidates) == 1:
                            mapped.update(candidates)
                mapped_production_anchors.extend(sorted(mapped))
                test_mappings.append({
                    "test_symbol": test_symbol,
                    "test_file": definition_path,
                    "production_anchors": sorted(mapped),
                    "witnesses": witnesses,
                    "status": (
                        "mapped" if mapped else
                        "unresolved" if witnesses else "no_tests_edge"
                    ),
                    "candidate_only": not bool(mapped),
                })
            safe_initial_anchors: list[str] = []
            for raw_anchor in initial_anchors:
                anchor = str(raw_anchor).strip()
                if not anchor:
                    continue
                rows = self.index.find_anchor_symbols(anchor, limit=50)
                exact_rows = [
                    row for row in rows
                    if str(row.get("qualified_name", "")).strip() == anchor
                ]
                if exact_rows and all(
                    str(row.get("kind", "")) == "test"
                    or _is_test_path(str(row.get("file_path", "")))
                    for row in exact_rows
                ):
                    # Runtime discovery normally removes test roots before
                    # this point. Keep the graph fail-closed for callers that
                    # provide an older or hand-built anchor list.
                    continue
                safe_initial_anchors.append(anchor)
            authoritative_initial_anchors = list(dict.fromkeys(safe_initial_anchors))
            anchors = list(
                dict.fromkeys(
                    [str(item["qualified_name"]) for item in _unique(production_definitions)]
                    + safe_initial_anchors
                    + mapped_production_anchors
                )
            )
            forward_slice = self.index.task_slice_pages(
                anchors,
                max_depth=8,
                max_edges=500,
                direction="outgoing",
                follow_runtime_flows=True,
                max_pages=4,
            )
            upstream_slice = self.index.task_slice_pages(
                anchors,
                max_depth=8,
                max_edges=500,
                direction="incoming",
                max_pages=4,
            )
            # A recursive ``both`` traversal can change direction at every
            # node: anchor -> shared callee -> unrelated caller -> its callees.
            # The task graph instead combines two monotonic traversals so it
            # contains downstream behavior and upstream entry points without
            # importing code that merely shares a dependency.
            task_slice = _merge_directional_task_slices(
                forward_slice, upstream_slice
            )
            # Controller task-slice continuations are current, hash-bound
            # evidence. Fold their relationship pages into the graph so a
            # bounded first page does not remain the only view forever. A
            # continuation can clear truncation only when it explicitly
            # consumed a prior token and returned a complete final page.
            graph_anchor_names = {
                str(item.get("qualified_name", "")).strip()
                for item in definitions
                if isinstance(item, dict)
            } | {
                str(item).strip()
                for item in authoritative_initial_anchors
                if str(item).strip()
            }
            continuation_complete: set[str] = set()
            for evidence_item in evidence:
                if evidence_item.get("kind") != EvidenceKind.SEARCH.value:
                    continue
                metadata = evidence_item.get("metadata", {})
                if not isinstance(metadata, dict) or metadata.get("purpose") != "task_slice_bounds":
                    continue
                raw_anchors = metadata.get("anchors", [])
                anchors = {
                    str(item).strip() for item in raw_anchors
                    if str(item).strip()
                } if isinstance(raw_anchors, list) else set()
                if not anchors or not (anchors & graph_anchor_names):
                    continue
                raw_refs = metadata.get("relationship_refs", [])
                if isinstance(raw_refs, list):
                    for ref in raw_refs:
                        if not isinstance(ref, dict):
                            continue
                        normalized_ref = {
                            **ref,
                            "edge_type": str(ref.get("edge_type", "")).upper(),
                            "confidence": float(ref.get("confidence", 0.8) or 0.8),
                            "provenance": str(
                                ref.get("provenance", "controller-task-slice")
                            ),
                        }
                        if not any(
                            _relationship_identity(item) == _relationship_identity(normalized_ref)
                            for item in task_slice.get("relationships", [])
                        ):
                            task_slice.setdefault("relationships", []).append(normalized_ref)
                direction = str(metadata.get("direction", "both")).strip().lower()
                if (
                    metadata.get("input_continuation_token")
                    and metadata.get("truncated") is False
                    and metadata.get("continuation_token") in {None, ""}
                    and direction in {"outgoing", "incoming"}
                ):
                    continuation_complete.add(direction)
                for anchor_name in anchors:
                    graph_anchor_names.add(anchor_name)
                    if self.index is not None:
                        task_slice.setdefault("symbols", []).extend(
                            self.index.find_anchor_symbols(anchor_name)
                        )
            task_slice["relationships"] = _unique(task_slice.get("relationships", []))
            task_slice["symbols"] = _unique(task_slice.get("symbols", []))
            if "outgoing" in continuation_complete:
                forward_slice["truncated"] = False
                task_slice["truncated"] = bool(upstream_slice.get("truncated"))
                task_slice["forward_truncated"] = False
            if "incoming" in continuation_complete:
                upstream_slice["truncated"] = False
                task_slice["truncated"] = bool(forward_slice.get("truncated"))
                task_slice["upstream_truncated"] = False
            ownership_relationships = _task_symbol_ownership_relationships(
                self.index, task_slice["symbols"]
            )
            task_slice["relationships"] = _unique(
                [*task_slice["relationships"], *ownership_relationships]
            )
            task_slice["files"] = sorted(
                {
                    *task_slice["files"],
                    *(
                        str(item.get("file_path", ""))
                        for item in ownership_relationships
                        if str(item.get("file_path", "")).strip()
                    ),
                }
            )
            if ambiguity_bindings and task_slice.get("ambiguous_endpoints"):
                remaining_ambiguous: list[dict[str, Any]] = []
                for ambiguous in task_slice.get("ambiguous_endpoints", []):
                    if not isinstance(ambiguous, dict):
                        remaining_ambiguous.append(ambiguous)
                        continue
                    endpoint = str(ambiguous.get("endpoint", "")).strip()
                    expected_source = str(ambiguous.get("source", "")).strip()
                    expected_edge_type = str(
                        ambiguous.get("edge_type", "")
                    ).strip().upper()
                    file_path = str(ambiguous.get("file_path", "")).replace("\\", "/").strip()
                    line = int(ambiguous.get("line", 0) or 0)
                    matches = [
                        binding
                        for key, binding in ambiguity_bindings.items()
                        if key[0] == endpoint
                        and (
                            not expected_source
                            or str(binding.get("source", "")).strip()
                            == expected_source
                        )
                        and (
                            not expected_edge_type
                            or str(binding.get("edge_type", "")).strip().upper()
                            == expected_edge_type
                        )
                        and (not file_path or key[2] == file_path)
                        and (not line or key[3] == line)
                        and str(binding.get("candidate", "")).strip()
                        in {
                            str(candidate).strip()
                            for candidate in ambiguous.get("candidates", [])
                        }
                    ]
                    if matches:
                        resolved_ambiguity_endpoints.append(
                            {
                                **ambiguous,
                                "resolution": matches[0],
                                "status": "resolved_by_source_bound_probe",
                            }
                        )
                    else:
                        remaining_ambiguous.append(ambiguous)
                task_slice["ambiguous_endpoints"] = remaining_ambiguous
                for resolved in resolved_ambiguity_endpoints:
                    witness = resolved.get("resolution", {}).get("relationship")
                    if not isinstance(witness, dict):
                        continue
                    normalized_witness = {
                        **witness,
                        "edge_type": str(witness.get("edge_type", "")).upper(),
                        "confidence": float(witness.get("confidence", 0.8) or 0.8),
                        "provenance": str(
                            witness.get("provenance", "controller-source-bound-probe")
                        ),
                    }
                    if not any(
                        _relationship_identity(item) == _relationship_identity(normalized_witness)
                        for item in task_slice.get("relationships", [])
                    ):
                        task_slice.setdefault("relationships", []).append(normalized_witness)
                    candidate = str(resolved.get("resolution", {}).get("candidate", "")).strip()
                    if candidate and self.index is not None:
                        task_slice.setdefault("symbols", []).extend(
                            self.index.find_anchor_symbols(candidate)
                        )
                task_slice["relationships"] = _unique(task_slice.get("relationships", []))
                task_slice["symbols"] = _unique(task_slice.get("symbols", []))
            references.extend(task_slice["relationships"])
            forward_execution_paths = _unique(
                item
                for item in forward_slice["relationships"]
                if str(item.get("edge_type", "")).upper()
                in _FORWARD_PATH_RELATIONSHIPS
            )
            upstream_callers = _unique(
                item
                for item in upstream_slice["relationships"]
                if str(item.get("edge_type", "")).upper()
                in _UPSTREAM_CALLER_RELATIONSHIPS
            )
            related_symbols = task_slice["symbols"]
            file_nodes = [
                item for item in related_symbols
                if str(item.get("kind", "")) == "file"
            ]
            semantic_nodes = [
                item
                for item in related_symbols
                if str(item.get("kind", "")) in {
                    "test", "state", "event", "database_entity", "cache", "config",
                    "package",
                }
            ]
            files.update(str(path) for path in task_slice["files"])
            for path in task_slice["files"]:
                dependencies.extend(self.index.find_dependencies(str(path)))
            slice_metadata = {
                "max_depth": task_slice["max_depth"],
                "max_edges": task_slice["max_edges"],
                # Persist the query semantics, not only the resulting counts.
                # This makes an artifact independently auditable: a reviewer
                # can tell which direction/runtime-flow policy produced each
                # relationship set and which deterministic ordering governed
                # continuation pages.
                "relationship_order": TASK_SLICE_RELATIONSHIP_ORDER_VERSION,
                "continuation_protocol": "task-slice-continuation-v3",
                "traversal_strategy": "directional-union-v1",
                "direction": str(task_slice.get("direction", "both")),
                "follow_runtime_flows": bool(task_slice.get("follow_runtime_flows", False)),
                "forward_direction": str(forward_slice.get("direction", "outgoing")),
                "forward_follow_runtime_flows": bool(
                    forward_slice.get("follow_runtime_flows", True)
                ),
                "upstream_direction": str(upstream_slice.get("direction", "incoming")),
                "upstream_follow_runtime_flows": bool(
                    upstream_slice.get("follow_runtime_flows", False)
                ),
                "relationship_count": len(task_slice["relationships"]),
                "ownership_relationship_count": len(ownership_relationships),
                "page_count": int(task_slice.get("page_count", 1)),
                "page_boundaries": list(task_slice.get("page_boundaries", [])),
                "continuation_token": task_slice.get("continuation_token"),
                "truncated": task_slice["truncated"],
                "forward_truncated": forward_slice["truncated"],
                "upstream_truncated": upstream_slice["truncated"],
                "forward_page_count": int(forward_slice.get("page_count", 1)),
                "upstream_page_count": int(upstream_slice.get("page_count", 1)),
                "forward_page_boundaries": list(
                    forward_slice.get("page_boundaries", [])
                ),
                "upstream_page_boundaries": list(
                    upstream_slice.get("page_boundaries", [])
                ),
                "forward_continuation_token": forward_slice.get(
                    "continuation_token"
                ),
                "upstream_continuation_token": upstream_slice.get(
                    "continuation_token"
                ),
                "ambiguous_anchor_count": len(task_slice["ambiguous_anchors"]),
                "ambiguous_endpoint_count": len(task_slice["ambiguous_endpoints"]),
                "navigation_ambiguity_count": int(
                    task_slice.get(
                        "navigation_ambiguity_count",
                        len(task_slice.get("navigation_ambiguities", [])),
                    )
                    or 0
                ),
                    "unresolved_endpoint_count": len(task_slice["unresolved_endpoints"]),
                "index_diagnostics": list(task_slice.get("index_diagnostics", [])),
                "index_diagnostic_count": len(task_slice.get("index_diagnostics", [])),
                "index_coverage": dict(
                    task_slice.get("index_coverage", self.index.index_coverage())
                ),
                "index_fingerprint": str(
                    task_slice.get("index_fingerprint", self.index.index_fingerprint())
                ),
                "unresolved_plan_symbol_count": len(unresolved_plan_symbols),
                "unresolved_plan_symbols": list(unresolved_plan_symbols),
                "ambiguous_anchors": _unique(
                    item
                    for item in task_slice.get("ambiguous_anchors", [])
                ),
                "ambiguous_endpoints": _unique(
                    item
                    for item in task_slice.get("ambiguous_endpoints", [])
                ),
                "navigation_ambiguities": _unique(
                    item
                    for item in task_slice.get("navigation_ambiguities", [])
                ),
                "resolved_ambiguous_endpoints": _unique(
                    item for item in resolved_ambiguity_endpoints
                ),
                "resolved_ambiguity_count": len(resolved_ambiguity_endpoints),
                "unresolved_endpoints": _unique(
                    item
                    for item in task_slice.get("unresolved_endpoints", [])
                ),
                "external_endpoints": _unique(
                    item
                    for item in task_slice.get("external_endpoints", [])
                ),
                "forward_relationship_count": len(forward_execution_paths),
                "upstream_relationship_count": len(upstream_callers),
            }
        else:
            forward_execution_paths = []
            upstream_callers = []
            related_symbols = []
            file_nodes = []
            semantic_nodes = []
            slice_metadata = {
                "max_depth": 0,
                "max_edges": 0,
                "relationship_order": TASK_SLICE_RELATIONSHIP_ORDER_VERSION,
                "continuation_protocol": "task-slice-continuation-v3",
                "traversal_strategy": "directional-union-v1",
                "direction": "both",
                "follow_runtime_flows": False,
                "index_coverage": None,
                "index_fingerprint": "",
                "forward_direction": "outgoing",
                "forward_follow_runtime_flows": True,
                "upstream_direction": "incoming",
                "upstream_follow_runtime_flows": False,
                "relationship_count": 0,
                "ownership_relationship_count": 0,
                "page_count": 0,
                "page_boundaries": [],
                "continuation_token": None,
                "truncated": False,
                "forward_truncated": False,
                "upstream_truncated": False,
                "forward_page_count": 0,
                "upstream_page_count": 0,
                "forward_page_boundaries": [],
                "upstream_page_boundaries": [],
                "forward_continuation_token": None,
                "upstream_continuation_token": None,
                "ambiguous_anchor_count": 0,
                "ambiguous_endpoint_count": 0,
                "navigation_ambiguity_count": 0,
                "ambiguous_anchors": [],
                "ambiguous_endpoints": [],
                "navigation_ambiguities": [],
                "unresolved_endpoints": [],
                "external_endpoints": [],
                "unresolved_endpoint_count": 0,
                "index_diagnostics": [],
                "index_diagnostic_count": 0,
                "forward_relationship_count": 0,
                "upstream_relationship_count": 0,
            }
        definitions = _unique(definitions)
        references = _unique(references)
        dependencies = _unique(dependencies)
        files.update(str(item["file_path"]) for item in definitions + references)
        state_reads = [item for item in references if item["edge_type"] == "READS_STATE"]
        state_writes = [item for item in references if item["edge_type"] == "WRITES_STATE"]
        async_paths = [
            item
            for item in references
            if item["edge_type"] in {"PUBLISHES", "CONSUMES", "ASYNC_CALLS"}
        ]
        api_paths = [
            item for item in references
            if item["edge_type"] in {"API_CALLS", "ROUTES_TO"}
        ]
        database = [
            item for item in references
            if item["edge_type"] in {"READS_DB", "WRITES_DB"}
        ]
        cache = [
            item for item in references
            if item["edge_type"] in {
                "READS_CACHE", "WRITES_CACHE", "INVALIDATES_CACHE"
            }
        ]
        config = [item for item in references if item["edge_type"] == "USES_CONFIG"]
        exception_paths = [
            item
            for item in references
            if item["edge_type"] in {"RAISES", "HANDLES"}
        ]
        implementations = [
            item
            for item in references
            if item["edge_type"] in {"IMPLEMENTS", "INHERITS", "OVERRIDES"}
        ]
        external_effects = _unique([*api_paths, *database, *cache, *async_paths])
        git_context = _unique(
            [
                commit
                for item in evidence
                if item.get("kind") == EvidenceKind.SEARCH.value
                and item.get("metadata", {}).get("purpose") == "git_history"
                for commit in item.get("metadata", {}).get("commits", [])
                if isinstance(commit, dict)
            ]
        )
        test_files = {
            str(path)
            for item in evidence
            if item.get("kind") == EvidenceKind.SEARCH.value
            and item.get("metadata", {}).get("purpose") == "tests"
            for path in item.get("metadata", {}).get("files", [])
        }
        test_files.update(
            str(item["file_path"])
            for item in references
            if item["edge_type"] == "TESTS"
        )
        test_files.update(path for path in files if _is_test_path(path))
        return {
            "definitions": definitions,
            "related_symbols": related_symbols,
            "file_nodes": file_nodes,
            "semantic_nodes": semantic_nodes,
            "references": references,
            "forward_execution_paths": forward_execution_paths,
            "upstream_callers": upstream_callers,
            "state_reads": state_reads,
            "state_writes": state_writes,
            "async_paths": async_paths,
            "exception_paths": exception_paths,
            "external_effects": external_effects,
            "api_paths": api_paths,
            "database": database,
            "cache": cache,
            "config": config,
            "implementations": implementations,
            "git_context": git_context,
            "dependencies": dependencies,
            "tests": sorted(test_files),
            "files": sorted(files | test_files),
            "slice_metadata": slice_metadata,
            "external_endpoints": list(
                slice_metadata.get("external_endpoints", [])
                if isinstance(slice_metadata, dict)
                else []
            ),
            "unresolved_plan_symbols": list(unresolved_plan_symbols),
            "test_mappings": test_mappings,
            "initial_anchors": list(
                dict.fromkeys(authoritative_initial_anchors)
            ),
        }


def _reinvestigation_evidence_covers(
    obligations: Sequence[str],
    evidence: Sequence[dict[str, Any]],
    boundaries: dict[str, Sequence[str]] | None = None,
) -> bool:
    """Require a current complete probe for every prior review counterexample."""

    for item in obligations:
        text = str(item).strip().casefold()
        if not text:
            continue
        prior_ids = {
            str(value).strip()
            for value in (boundaries or {}).get(text, ())
            if str(value).strip()
        }
        # Reviewer prose is often not copied verbatim into a search result.
        # Require several meaningful tokens from the finding instead of the
        # complete sentence, while ignoring generic review words.
        tokens = [
            token
            for token in re.findall(r"[a-z_][a-z0-9_]{2,}|[\u4e00-\u9fff]{2,}", text)
            if token not in {"the", "and", "path", "model", "original", "project"}
        ]
        if not tokens or not any(
            _reinvestigation_probe_matches(tokens, candidate)
            for candidate in evidence
            if isinstance(candidate, dict)
            and (
                text not in (boundaries or {})
                or (
                    bool(str(candidate.get("id", "")).strip())
                    and str(candidate["id"]).strip() not in prior_ids
                )
            )
        ):
            return False
    return True


def reinvestigation_evidence_boundaries(
    contracts: Sequence[dict[str, Any]],
) -> dict[str, list[str]]:
    """Require new queries after each failure that invalidates understanding.

    Critic findings were the first source of freshness boundaries, but the
    same rule applies when verification, diagnosis, or acceptance proves that
    the project model is incomplete.  All of those failures start a new
    investigation epoch; otherwise a matching search recorded before the
    failed implementation could be replayed as if it were new evidence.
    """
    boundaries: dict[str, set[str]] = {}
    for contract in contracts:
        if not isinstance(contract, dict):
            continue
        source = str(contract.get("source", "")).strip().lower()
        if source not in {
            "critic_review",
            "verification",
            "diagnosis",
            "acceptance_review",
            "post_manual_acceptance_review",
        }:
            continue
        prior_ids = contract.get("prior_evidence_ids", [])
        if not isinstance(prior_ids, list):
            # An older persisted contract has no freshness boundary.  Keep the
            # compatibility shape readable, while strict audit callers can
            # still reject such a contract when they require fresh evidence.
            prior_ids = []
        for obligation in contract.get("obligations", []):
            key = str(obligation).strip().casefold()
            if key:
                # The first rejection defines the freshness boundary for a
                # finding. Later cumulative contracts must not retroactively
                # invalidate the fresh probe that closed that earlier finding.
                boundaries.setdefault(
                    key,
                    {
                        str(value).strip()
                        for value in prior_ids
                        if str(value).strip()
                    },
                )
    return {key: sorted(values) for key, values in boundaries.items()}


def _reinvestigation_probe_matches(
    tokens: Sequence[str], evidence: dict[str, Any]
) -> bool:
    metadata = evidence.get("metadata", {})
    if (
        not isinstance(metadata, dict) or metadata.get("truncated") is True
        or "dependency_page" in metadata
    ):
        return False
    query = str(metadata.get("query", "")).casefold()
    matched = sum(token in query for token in tokens)
    return bool(query and matched >= min(2, len(tokens)))


def reinvestigation_evidence_errors(
    artifact: dict[str, Any],
    *,
    required_obligations: Sequence[str] | None = None,
    expected_boundaries: dict[str, list[str]] | None = None,
) -> list[str]:
    """Replay critic freshness against the controller's persisted search refs."""
    obligations = artifact.get("reinvestigation_obligations", [])
    boundaries = artifact.get("reinvestigation_evidence_boundaries", {})
    if (
        not isinstance(obligations, list)
        or any(not isinstance(item, str) or not item.strip() for item in obligations)
        or len({item.strip().casefold() for item in obligations}) != len(obligations)
    ):
        return ["reinvestigation_obligations must contain unique non-empty strings"]
    if not isinstance(boundaries, dict):
        return ["reinvestigation_evidence_boundaries must be an object"]
    obligation_keys = {item.strip().casefold() for item in obligations}
    for key, prior_ids in boundaries.items():
        if (
            not isinstance(key, str)
            or key != key.strip().casefold()
            or key not in obligation_keys
            or not isinstance(prior_ids, list)
            or any(
                not isinstance(value, str) or not value or value != value.strip()
                for value in prior_ids
            )
            or len(set(prior_ids)) != len(prior_ids)
        ):
            return ["reinvestigation_evidence_boundaries contain an invalid finding or evidence ID"]
    if expected_boundaries is not None and boundaries != expected_boundaries:
        return ["reinvestigation_evidence_boundaries do not match the recorded critic contracts"]
    if expected_boundaries and required_obligations is not None:
        if obligations != list(required_obligations):
            return ["reinvestigation_obligations do not match the recorded cumulative findings"]
    if not boundaries:
        return []
    coverage = artifact.get("exploration_coverage")
    dimensions = coverage.get("evidence_by_dimension") if isinstance(coverage, dict) else None
    refs = dimensions.get("reinvestigation_obligations") if isinstance(dimensions, dict) else None
    if not isinstance(refs, list):
        return ["critic reinvestigation lacks deterministic search evidence"]
    probes: list[dict[str, Any]] = []
    probes_by_id: dict[str, dict[str, Any]] = {}
    for ref in refs:
        if not isinstance(ref, dict):
            return ["critic reinvestigation search evidence must contain objects"]
        evidence_id = ref.get("evidence_id")
        query = ref.get("query")
        count = ref.get("result_count")
        if (
            ref.get("kind") != "search"
            or ref.get("purpose") != "reinvestigation"
            or not isinstance(evidence_id, str)
            or not evidence_id or evidence_id != evidence_id.strip()
            or not isinstance(query, str) or not query.strip()
            or not isinstance(count, int) or isinstance(count, bool) or count < 0
            or ref.get("truncated", False) is not False
            or ref.get("response_truncated", False) is not False
        ):
            return ["critic reinvestigation needs complete search evidence with an ID and query"]
        if evidence_id in probes_by_id and probes_by_id[evidence_id] != ref:
            return ["critic reinvestigation reuses an evidence ID for different searches"]
        probes_by_id[evidence_id] = ref
        probes.append({"id": evidence_id, "metadata": {"query": query, "truncated": False}})
    return [
        f"critic reinvestigation lacks a fresh matching search: {obligation}"
        for obligation in obligations
        if obligation.strip().casefold() in boundaries
        and not _reinvestigation_evidence_covers((obligation,), probes, boundaries)
    ]


class UnderstandingCritic:
    def __init__(
        self,
        provider: ModelProvider,
        workspace: Workspace,
        max_context_chars: int = 60_000,
        index: CodeIndex | None = None,
        *,
        max_tool_calls: int = 16,
        max_tool_output_chars: int = 20_000,
        require_tool_query: bool = False,
        require_directional_relationship_query: bool = False,
        max_index_files: int | None = None,
        index_priority_path_limit: int = 32,
    ) -> None:
        self.provider = provider
        self.workspace = workspace
        self.max_context_chars = max_context_chars
        self.index = index
        self.max_tool_calls = max_tool_calls
        self.max_tool_output_chars = max_tool_output_chars
        self.require_tool_query = require_tool_query
        self.require_directional_relationship_query = (
            require_directional_relationship_query
        )
        self.max_index_files = max_index_files
        self.index_priority_path_limit = index_priority_path_limit

    def review(
        self,
        artifact: dict[str, Any],
        *,
        required_reinvestigation: Sequence[str] = (),
        verification_command_names: Sequence[str] = (),
    ) -> dict[str, Any]:
        boundary_request = build_boundary_review(artifact, self.workspace)
        if boundary_request["obligations"] and boundary_request["blockers"]:
            return _invalid_critic("Boundary impact review is unavailable: " + "; ".join(boundary_request["blockers"]))
        payload = {
            "required_reinvestigation": list(required_reinvestigation),
            "understanding": artifact,
        }
        configured_checks = [
            str(name).strip()
            for name in verification_command_names
            if str(name).strip()
        ]
        if configured_checks:
            payload["verification_context"] = {
                "configured_check_names": configured_checks,
                "execution_status": "not_run_until_implementation_verification",
            }
        if boundary_request["obligations"]:
            payload["boundary_review"] = {key: value for key, value in boundary_request.items() if key != "blockers"}
        payload_limit = max(256, self.max_context_chars // 2)
        # Compact an oversized artifact before allocating source pages. A
        # small file must not be omitted merely because graph metadata filled
        # the entire request budget.
        payload = json.loads(_bounded_critic_payload(payload, payload_limit))
        if payload.get("required_context_overflow"):
            return _invalid_critic("Required independent review obligations exceed the context budget; narrow the task scope or increase the review context budget")
        source_context, source_context_audit = build_critic_source_context(
            artifact, self.workspace,
            max(0, payload_limit - len(json.dumps(payload, ensure_ascii=False)) - 256),
            _artifact_evidence_paths(artifact),
        )
        payload.update(relevant_sources=source_context, relevant_sources_audit=source_context_audit)
        bounded_payload = _bounded_critic_payload(payload, payload_limit)
        mark_critic_source_visibility(source_context_audit, bounded_payload)
        payload["relevant_sources_audit"] = source_context_audit
        bounded_payload = _bounded_critic_payload(payload, payload_limit)
        if json.loads(bounded_payload).get("required_context_overflow"):
            return _invalid_critic("Required independent review obligations exceed the context budget; narrow the task scope or increase the review context budget")
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "Act as an independent understanding critic before any code is edited. "
                    "Look for missing entry points, callers, implementations, state changes, "
                "async paths, persistence/cache effects, frontend/API links, tests, and "
                "unsupported claims. Treat every UNRESOLVED_EVENT or UNRESOLVED_STATE in unresolved_endpoints as "
                "a blocking missing boundary unless the matching resolved_event_boundaries or "
                "resolved_state_boundaries entry contains an exact endpoint/file_path/line match with a non-empty resolution and grounded "
                "evidence. Return one JSON object with verdict pass|fail and arrays "
                "missing_relationships, unsupported_claims, alternative_paths, and "
                "required_investigation. Also return unknowns_assessment as an array of objects "
                "with unknown, impact (blocking|non_blocking), and evidence[]; every supplied "
                "non_blocking_unknown must be assessed with concrete evidence before a pass. "
                "When required_reinvestigation is non-empty, also return reinvestigation_assessment "
                "with one object per exact obligation: obligation, status (resolved|unresolved), "
                "and evidence[]. A pass requires every prior counterexample to be resolved with "
                "current repository or independent-tool evidence. "
                "Keep review scope tied to the explicit task and currently supported contract. "
                "Do not require new semantics for undocumented input types when the current "
                "implementation already establishes a narrower input contract; record such "
                "questions as non_blocking_unknowns when useful. A return-type distinction is "
                "non-blocking when the explicit value contract and existing tests use value "
                "equality and do not require an exact type. Do not demand repository manifests "
                "to prove a configured verification tool is installed: if verification_context "
                "lists the check, its actual post-edit execution is the availability evidence; "
                "never claim it passed before that execution. Do not invent implementation "
                "alternatives that satisfy the same stated and tested behavior. "
                "When boundary_review is supplied, return boundary_review with the exact protocol, "
                "scope_sha256 and assessments[]; assess EVERY exact boundary ID with id, impact "
                "(blocking|non_blocking), a concrete task-specific rationale and evidence[]. "
                "Independently read_file at each boundary's exact source line AND the proposed "
                "change scope; cite only the returned critic-read evidence_refs for these decisions. "
                "A single source read may cover several boundaries. Preserve all unresolved symbols "
                "and candidates: non_blocking is an impact decision, not a resolution. Never dismiss "
                "a critical behavioral relationship or incomplete/truncated exploration. If unsure "
                "mark blocking, fail, and request concrete further investigation. "
                "relevant_sources is structured bootstrap context, not independent review evidence. "
                "Each source item declares start_line, end_line, total_lines, range_complete, and "
                "response_truncated. Any item with response_truncated=true, range_complete=false, "
                "context_role=navigation, payload_visible=false, or an error is navigation only and "
                "cannot support a pass. Independently call read_file for the affected path and a "
                "task-relevant source range before passing; cite only the returned critic-read evidence_ref. "
                "Cover exact entry-point and critical-relationship line ranges; without exact task "
                "locations, complete file coverage is required. Several complete tool pages may be combined. "
                "A complete bootstrap page is still provisional and does not replace an independent "
                "read when the source context audit says it was omitted from the model payload. "
                "Each evidence item must be an exact affected path:line, artifact symbol, or "
                "evidence_ref returned by an independent tool; unsupported prose is not evidence. "
                "Do not propose a patch. You may use the bounded read-only tools to independently "
                    "challenge the supplied task slice. When checking relationships, explicitly "
                    "query incoming and outgoing directions; one direction must not be inferred "
                    "from the other. When an independent tool query is required, at least one "
                    "successful complete query must target a task anchor, affected source path, "
                    "or a specific term from the task; unrelated repository reads do not count."
                ),
            },
            {
                "role": "user",
                "content": bounded_payload,
            },
        ]
        # Candidate navigation is an independent critic obligation.  The
        # historical six-call default was enough for one source/relationship
        # check, but it is too small when the controller surfaces several
        # semantic candidates: every candidate needs a find_symbol query in
        # addition to the critic's source and directional checks.  Expand only
        # the default-sized budget, cap it tightly, and leave explicitly small
        # budgets fail-closed for tests and constrained deployments.
        candidate_count = sum(
            1
            for item in artifact.get("semantic_navigation_candidates", [])
            if isinstance(item, dict) and str(item.get("qualified_name", "")).strip()
        )
        tool_budget = self.max_tool_calls
        if candidate_count and self.max_tool_calls == 16:
            tool_budget = min(24, max(self.max_tool_calls, candidate_count + 12))
        remaining_calls = tool_budget
        remaining_tool_chars = max(256, self.max_context_chars // 2)
        tool_trace: list[dict[str, Any]] = []
        while True:
            specs = (
                self._tool_specs()
                if remaining_calls > 0 and remaining_tool_chars > 0
                else []
            )
            response = self.provider.complete(messages, specs)
            if not response.tool_calls:
                break
            if remaining_calls <= 0 or len(response.tool_calls) > remaining_calls:
                return _invalid_critic("Understanding critic exceeded its read-only tool budget")
            messages.append(_critic_assistant_message(response))
            for call in response.tool_calls:
                try:
                    result = self._execute_tool(
                        call.name,
                        call.arguments,
                        task=str(artifact.get("task", "")),
                    )
                except (PolicyError, TypeError, ValueError) as exc:
                    result = {"error": str(exc)}
                tool_content = _bounded_tool_json(
                    result,
                    min(self.max_tool_output_chars, remaining_tool_chars),
                )
                try:
                    visible_result = json.loads(tool_content)
                except json.JSONDecodeError:
                    visible_result = {"truncated": True}
                response_truncated = (
                    isinstance(visible_result, dict)
                    and visible_result.get("truncated") is True
                    and result.get("truncated") is not True
                )
                tool_trace.append(
                    {
                        "name": call.name,
                        "arguments": call.arguments,
                        "succeeded": "error" not in result,
                        "complete": _critic_tool_result_complete(
                            result, response_truncated=response_truncated
                        ),
                        "response_truncated": response_truncated,
                        "evidence_refs": _critic_tool_evidence_refs(result),
                        "evidence": _critic_tool_evidence(
                            call.name, call.arguments, result
                        ),
                    }
                )
                remaining_tool_chars -= len(tool_content)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": tool_content,
                    }
                )
            remaining_calls -= len(response.tool_calls)
        try:
            value = _parse_json_object(response.content)
            # Some reasoning-compatible endpoints return a syntactically valid
            # but contradictory ``pass`` object (for example pass plus a
            # non-empty alternative_paths array). Give providers that expose
            # request controls one bounded protocol-recovery turn. Fixed test
            # providers intentionally lack the setter and remain fail-closed.
            if (
                str(value.get("verdict", "")).lower() == "pass"
                and any(
                    _string_list(value, key)
                    for key in (
                        "missing_relationships",
                        "unsupported_claims",
                        "alternative_paths",
                        "required_investigation",
                    )
                )
                and callable(getattr(self.provider, "set_reasoning_effort", None))
            ):
                # A completed textual response must not be represented with an
                # empty tool_calls array: OpenAI-compatible endpoints reject
                # that message shape when it is followed by a new request.
                recovery_assistant = {
                    "role": "assistant",
                    "content": response.content or "",
                }
                if response.reasoning_content is not None:
                    recovery_assistant["reasoning_content"] = response.reasoning_content
                messages.append(recovery_assistant)
                messages.append(
                    {
                        "role": "system",
                        "content": (
                            "Protocol recovery: your previous critic JSON was contradictory. "
                            "Return exactly one JSON object and no prose. Use verdict=fail if "
                            "any finding remains; use verdict=pass only when all four finding "
                            "arrays are exactly []. Preserve concrete findings in the arrays."
                        ),
                    }
                )
                set_reasoning_effort = getattr(self.provider, "set_reasoning_effort")
                set_reasoning_effort("low")
                try:
                    response = self.provider.complete(messages, [])
                finally:
                    set_reasoning_effort(None)
                value = _parse_json_object(response.content)
            verdict = str(value.get("verdict", "")).lower()
            if verdict not in {"pass", "fail"}:
                raise ValueError("invalid verdict")
            result = {
                "verdict": verdict,
                "missing_relationships": _string_list(value, "missing_relationships"),
                "unsupported_claims": _string_list(value, "unsupported_claims"),
                "alternative_paths": _string_list(value, "alternative_paths"),
                "required_investigation": _string_list(value, "required_investigation"),
                "unknowns_assessment": _unknowns_assessment(value),
                "reinvestigation_assessment": _reinvestigation_assessment(value),
                "source_context_protocol": _CRITIC_SOURCE_CONTEXT_PROTOCOL,
                "source_context_audit": source_context_audit,
            }
            if "boundary_review" in value:
                result["boundary_review"] = value["boundary_review"]
            if verdict == "fail" and isinstance(value.get("boundary_review"), dict):
                for item in value["boundary_review"].get("assessments", []):
                    if isinstance(item, dict) and item.get("impact") == "blocking":
                        result["required_investigation"].append(
                            "Investigate boundary " + str(item.get("id", "")) + ": " + str(item.get("rationale", ""))
                        )
            if verdict == "pass":
                unresolved_fields = [
                    key
                    for key in (
                        "missing_relationships",
                        "unsupported_claims",
                        "alternative_paths",
                        "required_investigation",
                    )
                    if result[key]
                ]
                blocking_assessments = [
                    item["unknown"]
                    for item in result["unknowns_assessment"]
                    if item["impact"] == "blocking"
                ]
                if unresolved_fields or blocking_assessments:
                    findings = [*unresolved_fields]
                    if blocking_assessments:
                        findings.append("blocking unknowns")
                    raise ValueError(
                        "pass verdict contains unresolved findings: "
                        + ", ".join(findings)
                    )
            if verdict == "pass" and self.require_directional_relationship_query:
                grounded_directions: set[str] = set()
                anchors = _critic_relationship_anchors(artifact)
                for call in tool_trace:
                    if not call["complete"]:
                        continue
                    arguments = call["arguments"]
                    if call["name"] == "find_relationships":
                        symbol = str(arguments.get("symbol", "")).strip()
                        if not _critic_query_matches_anchors(symbol, anchors):
                            continue
                        direction = str(arguments.get("direction", "")).lower()
                    elif call["name"] == "task_slice":
                        raw_slice_anchors = arguments.get("anchors", [])
                        if not isinstance(raw_slice_anchors, list) or not any(
                            _critic_query_matches_anchors(str(item), anchors)
                            for item in raw_slice_anchors
                        ):
                            continue
                        direction = str(arguments.get("direction", "both")).lower()
                    else:
                        continue
                    if direction == "both":
                        grounded_directions.update(("incoming", "outgoing"))
                    elif direction in {"incoming", "outgoing"}:
                        grounded_directions.add(direction)
                missing_directions = sorted(
                    {"incoming", "outgoing"} - grounded_directions
                )
                if missing_directions:
                    raise ValueError(
                        "release understanding review must independently query successful "
                        "incoming and outgoing relationships for task-relevant anchors "
                        "before passing; missing: "
                        + ", ".join(missing_directions)
                    )
            if self.require_tool_query and not any(
                call["complete"] for call in tool_trace
            ):
                raise ValueError(
                    "independent understanding review must perform at least one successful, "
                    "complete read-only tool query"
                )
            if self.require_tool_query and not any(
                call["complete"]
                and _critic_tool_call_is_task_relevant(call, artifact)
                for call in tool_trace
            ):
                raise ValueError(
                    "independent understanding review must perform at least one successful, "
                    "complete task-relevant tool query"
                )
            if verdict == "pass":
                source_context_blockers = critic_source_context_blockers(
                    source_context_audit, tool_trace, artifact,
                    _artifact_evidence_paths(artifact), self.workspace,
                )
                if source_context_blockers:
                    result["verdict"] = "fail"
                    result["required_investigation"].append(
                        "automatic source context is incomplete; independent read_file evidence is required: "
                        + "; ".join(source_context_blockers)
                    )
            supplied_non_blocking = {
                str(item).strip()
                for item in artifact.get("non_blocking_unknowns", [])
                if str(item).strip()
            }
            assessed_items = {
                item["unknown"]: item
                for item in result["unknowns_assessment"]
            }
            assessed = set(assessed_items)
            required_unknowns = _unknowns_requiring_critic_assessment(
                artifact, result, self.workspace
            )
            if verdict == "pass" and supplied_non_blocking:
                missing = sorted(
                    item
                    for item in supplied_non_blocking
                    if item not in assessed_items
                    or assessed_items[item]["impact"] != "non_blocking"
                    or not _critic_unknown_evidence_is_grounded(
                        assessed_items[item], artifact, self.workspace, tool_trace
                    )
                )
                if missing:
                    raise ValueError(
                        "non_blocking_unknowns need grounded critic evidence and a non_blocking assessment: "
                        + ", ".join(missing)
                    )
            missing_unknowns = sorted(required_unknowns - assessed)
            unexpected_unknowns = sorted(assessed - required_unknowns)
            if verdict == "pass" and (missing_unknowns or unexpected_unknowns):
                details: list[str] = []
                if missing_unknowns:
                    details.append("missing assessments: " + ", ".join(missing_unknowns))
                if unexpected_unknowns:
                    details.append("unexpected assessments: " + ", ".join(unexpected_unknowns))
                raise ValueError(
                    "every ordinary artifact unknown must have exactly one critic assessment; "
                    + "; ".join(details)
                )
            if verdict == "pass":
                ungrounded_unknowns = sorted(
                    unknown
                    for unknown in required_unknowns
                    if not _critic_unknown_evidence_is_grounded(
                        assessed_items[unknown], artifact, self.workspace, tool_trace
                    )
                )
                if ungrounded_unknowns:
                    raise ValueError(
                        "unknowns_assessment evidence must be grounded in the independent review: "
                        + ", ".join(ungrounded_unknowns)
                    )
            required_reinvestigation_map = {
                str(item).strip().casefold(): str(item).strip()
                for item in required_reinvestigation
                if str(item).strip()
            }
            if verdict == "pass" and required_reinvestigation_map:
                assessments = {
                    item["obligation"].casefold(): item
                    for item in result["reinvestigation_assessment"]
                }
                missing_or_unresolved = sorted(
                    required_reinvestigation_map[key]
                    for key in required_reinvestigation_map
                    if key not in assessments
                    or assessments[key]["status"] != "resolved"
                    or not _critic_unknown_evidence_is_grounded(
                        assessments[key], artifact, self.workspace, tool_trace
                    )
                )
                unexpected = sorted(
                    item["obligation"]
                    for key, item in assessments.items()
                    if key not in required_reinvestigation_map
                )
                if missing_or_unresolved or unexpected:
                    details: list[str] = []
                    if missing_or_unresolved:
                        details.append(
                            "unresolved prior findings: "
                            + ", ".join(missing_or_unresolved)
                        )
                    if unexpected:
                        details.append(
                            "unknown prior findings: " + ", ".join(unexpected)
                        )
                    raise ValueError(
                        "reinvestigation assessment is incomplete: "
                        + "; ".join(details)
                    )
            if verdict == "fail" and not any(
                result.get(key)
                for key in (
                    "missing_relationships",
                    "unsupported_claims",
                    "alternative_paths",
                    "required_investigation",
                    "unknowns_assessment",
                    "reinvestigation_assessment",
                )
            ):
                raise ValueError("fail verdict requires a concrete finding")
            # A history probe is evidence about a moving repository. Re-run it
            # before accepting a critic verdict so a ref rewrite during the
            # model turn cannot be mistaken for a stable review.
            for call in tool_trace:
                evidence = call.get("evidence")
                if not isinstance(evidence, dict) or evidence.get("purpose") != "git_history":
                    continue
                replay_blockers: list[str] = []
                _validate_git_history_evidence(
                    evidence,
                    "critic git_history",
                    replay_blockers,
                    workspace=self.workspace,
                    require_current_evidence=True,
                )
                if replay_blockers:
                    result["verdict"] = "fail"
                    result["required_investigation"].append(
                        "; ".join(replay_blockers)
                    )
                    break
            graph_source_blockers = _critic_graph_source_blockers(
                tool_trace, self.workspace
            )
            if graph_source_blockers:
                result["verdict"] = "fail"
                result["required_investigation"].append(
                    "Independent graph evidence is stale or unavailable: "
                    + "; ".join(graph_source_blockers)
                )
            result["tool_usage"] = {
                "count": len(tool_trace),
                "calls": tool_trace,
                "limit": tool_budget,
            }
            if result["verdict"] == "pass":
                boundary_errors = boundary_review_errors(artifact, result, self.workspace)
                if boundary_errors:
                    raise ValueError("Independent boundary impact evidence is incomplete: " + "; ".join(boundary_errors))
            result["candidate_navigation"] = _critic_candidate_navigation(
                artifact, tool_trace
            )
            return result
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            return {
                **_invalid_critic(f"Invalid critic response: {exc}"),
                "source_context_protocol": _CRITIC_SOURCE_CONTEXT_PROTOCOL,
                "source_context_audit": source_context_audit,
            }

    def _execute_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        task: str = "",
    ) -> dict[str, Any]:
        if name == "read_file":
            path = str(arguments.get("path", "")).strip()
            if not path:
                raise ValueError("read_file.path is required")
            start_line = max(1, int(arguments.get("start_line", 1)))
            raw_end = arguments.get("end_line")
            end_line = int(raw_end) if raw_end is not None else None
            if end_line is not None and end_line < start_line:
                raise ValueError("read_file.end_line must not precede start_line")
            snapshot, content, returned_end = self.workspace.read_text_page(
                path,
                start_line=start_line,
                end_line=end_line,
                max_bytes=min(self.max_context_chars, 256_000),
                max_chars=min(self.max_context_chars, 256_000),
            )
            total_lines = len(decode_text(snapshot.content or b"").splitlines())
            expected_end = min(end_line if end_line is not None else total_lines, total_lines)
            range_complete = bool(
                (start_line == 1 and total_lines == 0)
                or (start_line <= total_lines and returned_end >= expected_end)
            )
            return {
                "path": snapshot.path,
                "sha256": snapshot.sha256,
                "content": content,
                "start_line": start_line,
                "end_line": returned_end,
                "total_lines": total_lines,
                "requested_end_line": end_line,
                "range_complete": range_complete,
                "response_truncated": not range_complete,
                "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                "evidence_ref": f"critic-read:{snapshot.path}:{start_line}",
            }
        if name == "search_code":
            return self._search_code(arguments)
        if name == "git_history":
            return self._git_history(arguments)
        if self.index is None:
            raise ValueError("Code index is disabled")
        refresh_task_index(
            self.index,
            task,
            max_files=self.max_index_files,
            priority_path_limit=self.index_priority_path_limit,
        )
        if name == "find_symbol":
            query = str(arguments.get("query", "")).strip()
            if not query:
                raise ValueError("find_symbol.query is required")
            raw_symbols = self.index.find_symbols(query, limit=51)
            truncated = len(raw_symbols) > 50
            symbols = raw_symbols[:50]
            indexed_paths = sorted(
                {
                    str(item.get("file_path", "")).replace("\\", "/").strip()
                    for item in symbols
                    if str(item.get("file_path", "")).strip()
                }
            )
            return {
                "symbols": symbols,
                "count": len(symbols),
                "truncated": truncated,
                "index_coverage": self.index.index_coverage(),
                "index_diagnostics": self.index.index_diagnostics(indexed_paths),
                "evidence_ref": f"critic-symbol:{query}:{len(symbols)}",
            }
        if name == "find_relationships":
            symbol = str(arguments.get("symbol", "")).strip()
            if not symbol:
                raise ValueError("find_relationships.symbol is required")
            direction = str(arguments.get("direction", "")).strip().lower()
            if direction not in {"incoming", "outgoing", "both"}:
                raise ValueError(
                    "find_relationships.direction must be incoming, outgoing, or both"
                )
            raw_relationships = self.index.find_relationships(
                symbol, limit=201, direction=direction
            )
            truncated = len(raw_relationships) > 200
            relationships = raw_relationships[:200]
            indexed_paths = sorted(
                {
                    str(item.get("file_path", "")).replace("\\", "/").strip()
                    for item in relationships
                    if str(item.get("file_path", "")).strip()
                }
            )
            result = {
                "relationships": relationships,
                "count": len(relationships),
                "truncated": truncated,
                "direction": direction,
                "index_coverage": self.index.index_coverage(),
                "index_diagnostics": self.index.index_diagnostics(indexed_paths),
                "evidence_ref": (
                    f"critic-relationships:{symbol}:{direction}:{len(relationships)}"
                ),
            }
            result["relationship_view_contract"] = _RELATIONSHIP_VIEW_CONTRACT_VERSION
            result["relationship_view_indexes"] = _relationship_view_indexes(
                relationships,
                anchor=symbol,
                direction=direction,
            )
            return result
        if name == "task_slice":
            raw_anchors = arguments.get("anchors", [])
            if not isinstance(raw_anchors, list):
                raise TypeError("task_slice.anchors must be an array")
            anchors = [str(item).strip() for item in raw_anchors if str(item).strip()]
            if not anchors:
                raise ValueError("task_slice.anchors is required")
            direction = str(arguments.get("direction", "both")).strip().lower()
            if direction not in {"incoming", "outgoing", "both"}:
                raise ValueError(
                    "task_slice.direction must be incoming, outgoing, or both"
                )
            raw_follow_runtime_flows = arguments.get("follow_runtime_flows", False)
            if not isinstance(raw_follow_runtime_flows, bool):
                raise TypeError("task_slice.follow_runtime_flows must be a boolean")
            follow_runtime_flows = raw_follow_runtime_flows
            result = self.index.task_slice(
                anchors[:10],
                max_depth=min(max(int(arguments.get("max_depth", 3)), 0), 8),
                max_edges=min(max(int(arguments.get("max_edges", 100)), 1), 500),
                direction=direction,
                follow_runtime_flows=follow_runtime_flows,
                continuation_token=(
                    str(arguments["continuation_token"])
                    if arguments.get("continuation_token")
                    else None
                ),
            )
            result["evidence_ref"] = (
                "critic-task-slice:"
                + ",".join(anchors[:10])
                + f":{direction}:{int(follow_runtime_flows)}"
            )
            relationships = result.get("relationships", [])
            if isinstance(relationships, list):
                result["relationship_view_contract"] = _RELATIONSHIP_VIEW_CONTRACT_VERSION
                result["relationship_view_indexes"] = _relationship_view_indexes(
                    relationships,
                    anchors=anchors[:10],
                    direction=direction,
                    follow_runtime_flows=follow_runtime_flows,
                )
            return result
        raise ValueError(f"Unknown critic tool: {name}")

    def inspection_tool_specs(self) -> list[dict[str, Any]]:
        """Expose the same read-only inspection surface to acceptance review."""
        return self._tool_specs()

    def inspect_repository(
        self, name: str, arguments: dict[str, Any], *, task: str = ""
    ) -> dict[str, Any]:
        """Query repository evidence without invoking the critic's model."""
        allowed = {spec["function"]["name"] for spec in self.inspection_tool_specs()}
        if name not in allowed:
            raise ValueError(f"Unknown read-only inspection tool: {name}")
        return self._execute_tool(name, arguments, task=task)

    def _git_history(self, arguments: dict[str, Any]) -> dict[str, Any]:
        raw_paths = arguments.get("paths", [])
        if not isinstance(raw_paths, list) or not raw_paths:
            raise ValueError("git_history.paths must be a non-empty array")
        if len(raw_paths) > 8:
            raise ValueError("git_history accepts at most 8 paths")
        paths: list[str] = []
        for raw_path in raw_paths:
            path, _absolute = self.workspace.require_readable(str(raw_path))
            if path not in paths:
                paths.append(path)
        git_executable = resolve_executable(
            "git", excluded_roots=(self.workspace.root,)
        )
        if git_executable is None:
            raise ValueError("Git executable is unavailable outside the workspace")
        follow_renames = arguments.get("follow_renames", len(paths) == 1)
        if not isinstance(follow_renames, bool):
            raise ValueError("git_history.follow_renames must be a boolean")
        if follow_renames and len(paths) != 1:
            raise ValueError("git_history.follow_renames requires exactly one path")
        max_count = min(max(int(arguments.get("max_count", 10)), 1), 20)
        head_completed = subprocess.run(
            [git_executable, "rev-parse", "--verify", "HEAD"],
            cwd=self.workspace.root,
            env=sanitized_environment(
                extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=60,
            check=False,
        )
        repository_head = decode_text(head_completed.stdout).strip().lower()
        if head_completed.returncode != 0 or not repository_head:
            repository_head = "unborn"
        history_command = [
            git_executable,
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
            timeout=60,
            check=False,
        )
        stderr = decode_text(completed.stderr).strip()
        if completed.returncode != 0 and "does not have any commits yet" not in stderr.lower():
            raise ValueError(f"git history failed: {stderr}")
        commits: list[dict[str, str]] = []
        for line in decode_text(completed.stdout).splitlines():
            parts = line.split("\x1f", 2)
            if len(parts) == 3:
                commits.append(
                    {
                        "commit": parts[0],
                        "authored_at": parts[1],
                        "subject": parts[2][:500],
                    }
                )
        return {
            "paths": paths,
            "follow_renames": follow_renames,
            "max_count": max_count,
            "repository_head": repository_head,
            "file_hashes": {
                path: self.workspace.hash_file(path) for path in paths
            },
            "commits": commits,
            "count": len(commits),
            "evidence_ref": "critic-git-history:" + ",".join(paths),
        }

    def _search_code(self, arguments: dict[str, Any]) -> dict[str, Any]:
        query = str(arguments.get("query", ""))
        if not query:
            raise ValueError("search_code.query is required")
        glob = str(arguments.get("glob", "")).strip()
        limit = min(max(int(arguments.get("limit", 50)), 1), 100)
        matches: list[dict[str, Any]] = []
        scanned = 0
        candidate_paths = [
            path
            for path in self.workspace.iter_files()
            if not glob or fnmatch.fnmatchcase(path, glob)
        ]
        file_limit = 2_000
        skipped_files: list[str] = []
        for path in candidate_paths[:file_limit]:
            scanned += 1
            try:
                _snapshot, content = self.workspace.read_text(path, max_bytes=256_000)
            except (OSError, PolicyError):
                skipped_files.append(path)
                continue
            for line_number, line in enumerate(content.splitlines(), 1):
                text = line.split(": ", 1)[-1]
                if query.lower() in text.lower():
                    matches.append(
                        {"path": path, "line": line_number, "text": text[:500]}
                    )
                    if len(matches) >= limit:
                        return {
                            "matches": matches,
                            "count": len(matches),
                            "scanned_files": scanned,
                            "truncated": True,
                            "file_limit_hit": len(candidate_paths) > file_limit,
                            "skipped_files": skipped_files[:20],
                            "evidence_ref": (
                                f"critic-search:{query}:{len(matches)}:truncated"
                            ),
                        }
        truncated = len(candidate_paths) > file_limit or bool(skipped_files)
        return {
            "matches": matches,
            "count": len(matches),
            "scanned_files": scanned,
            "truncated": truncated,
            "file_limit_hit": len(candidate_paths) > file_limit,
            "skipped_files": skipped_files[:20],
            "evidence_ref": (
                f"critic-search:{query}:{len(matches)}:"
                + ("truncated" if truncated else "complete")
            ),
        }

    def _tool_specs(self) -> list[dict[str, Any]]:
        specs = [
            _critic_tool_spec(
                "read_file",
                "Read a repository text file. Protected paths remain unavailable.",
                {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                },
                ["path"],
            ),
            _critic_tool_spec(
                "search_code",
                "Search unprotected repository text for a literal, case-insensitive string.",
                {
                    "query": {"type": "string"},
                    "glob": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                },
                ["query"],
            ),
            _critic_tool_spec(
                "git_history",
                "Read bounded commit history for unprotected repository paths.",
                {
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
                ["paths"],
            ),
        ]
        if self.index is not None:
            specs.extend(
                [
                    _critic_tool_spec(
                        "find_symbol",
                        "Find indexed symbol definitions with confidence and provenance.",
                        {"query": {"type": "string"}},
                        ["query"],
                    ),
                    _critic_tool_spec(
                        "find_relationships",
                        "Find indexed relationships for a symbol in an explicit direction.",
                        {
                            "symbol": {"type": "string"},
                            "direction": {
                                "type": "string",
                                "enum": ["incoming", "outgoing", "both"],
                            },
                        },
                        ["symbol", "direction"],
                    ),
                    _critic_tool_spec(
                        "task_slice",
                        "Expand a bounded multi-hop relationship slice from exact anchors.",
                        {
                            "anchors": {"type": "array", "items": {"type": "string"}},
                            "max_depth": {"type": "integer", "minimum": 0, "maximum": 8},
                            "max_edges": {"type": "integer", "minimum": 1, "maximum": 500},
                            "direction": {
                                "type": "string",
                                "enum": ["incoming", "outgoing", "both"],
                            },
                            "follow_runtime_flows": {"type": "boolean"},
                            "continuation_token": {"type": "string"},
                        },
                        ["anchors"],
                    ),
                ]
            )
        return specs


def _build_initial_task_slice(
    index: CodeIndex,
    anchor_data: dict[str, Any],
    classification: TaskClassification,
) -> dict[str, Any]:
    """Create the same bounded, advisory pre-plan slice used by runtime runs."""
    anchors = [
        str(item).strip()
        for item in anchor_data.get("anchors", [])
        if str(item).strip()
    ]
    base: dict[str, Any] = {
        "protocol": "myagent-initial-task-slice-v1",
        "status": "not_started" if not anchors else "no_anchors",
        "anchors": anchors,
        "symbols": [],
        "relationships": [],
        "files": [],
        # Preserve the coverage contract even when no exact anchor was found;
        # otherwise a bounded refresh can look like an ordinary missing-anchor
        # case and hide the fact that the index itself is incomplete.
        "index_coverage": index.index_coverage(),
        "index_fingerprint": index.index_fingerprint(),
    }
    if not anchors:
        # A semantic candidate is not an authoritative anchor: it may be a
        # test, a similarly named implementation, or a domain-only hint.  It
        # is nevertheless wasteful to make the model rediscover every edge
        # from an empty graph.  Build a bounded, read-only navigation slice
        # around the highest-ranked candidates and keep it separate from the
        # exact-anchor fields.  The candidate review and understanding gates
        # still require explicit qualification before implementation.
        candidate_anchors = _candidate_navigation_anchors(anchor_data, limit=4)
        if candidate_anchors:
            selected_mode = classification.mode
            candidate_slice = index.task_slice_pages(
                candidate_anchors,
                max_depth=3 if selected_mode == TaskMode.DEEP else 2,
                max_edges=120,
                direction="both",
                follow_runtime_flows=True,
                max_pages=2,
            )
            return {
                **base,
                "status": "candidate",
                "candidate_only": True,
                "candidate_anchors": candidate_anchors,
                "symbols": list(candidate_slice.get("symbols", [])),
                "relationships": list(candidate_slice.get("relationships", [])),
                "files": list(candidate_slice.get("files", [])),
                "candidate_graph": candidate_slice,
                "reason": (
                    "No exact code anchor was found; this bounded graph is only "
                    "candidate navigation evidence and requires source-bound qualification."
                ),
            }
        base["reason"] = "No exact code anchor was found; semantic candidates remain navigation hints."
        return base
    selected_mode = classification.mode
    return {
        **base,
        "status": "candidate",
        **index.task_slice_pages(
            anchors,
            max_depth=3 if selected_mode == TaskMode.DEEP else 2,
            max_edges=120,
            direction="both",
            follow_runtime_flows=True,
            max_pages=2,
        ),
    }


def _candidate_navigation_anchors(
    anchor_data: dict[str, Any],
    *,
    limit: int = 4,
) -> list[str]:
    """Return bounded candidate roots, preferring proven TESTS destinations.

    Semantic candidates are advisory. When a candidate is a test node and its
    indexed TESTS witnesses bind it to exactly one production symbol, use that
    production symbol for the read-only navigation slice. Unresolved test
    candidates remain visible as candidate nodes but are never treated as
    business execution roots.
    """

    if limit < 1:
        return []
    roots: list[str] = []
    candidates = anchor_data.get("semantic_candidates", [])
    if not isinstance(candidates, list):
        return roots
    for item in candidates:
        if not isinstance(item, dict):
            continue
        is_test_candidate = (
            str(item.get("anchor_role", "")) == "test_evidence"
            or str(item.get("kind", "")) == "test"
            or _is_test_path(str(item.get("file_path", "")))
        )
        mapped = item.get("production_anchors", [])
        if is_test_candidate:
            if (
                str(item.get("mapping_status", "")) != "mapped"
                or not isinstance(mapped, list)
                or len(mapped) != 1
            ):
                # An unresolved test stays candidate-only evidence; never make
                # it a task-slice root just because the production mapping is
                # missing or ambiguous.
                continue
            qualified = str(mapped[0]).strip()
        else:
            qualified = str(item.get("qualified_name", "")).strip()
        if not qualified or not str(item.get("file_path", "")).strip():
            continue
        if qualified not in roots:
            roots.append(qualified)
        if len(roots) >= limit:
            break
    return roots


def _filter_deterministically_bound_candidates(
    candidates: Sequence[dict[str, Any]], graph: dict[str, Any]
) -> list[dict[str, Any]]:
    """Keep only semantic candidates that still need independent qualification.

    Natural-language discovery can emit modules and tests that are already
    present in the authoritative, hash-bound task graph. Requiring the critic
    to query those exact records again creates a redundant navigation loop and
    can exhaust the critic budget before it reviews behavior. A candidate is
    removed only when its qualified name, source path, line, and current hash
    all match a graph symbol; unresolved or fuzzy candidates remain visible.
    """

    authoritative: dict[tuple[str, str, int, str], str] = {}
    for field in ("definitions", "related_symbols", "entry_points", "semantic_nodes"):
        values = graph.get(field, [])
        if not isinstance(values, list):
            continue
        for value in values:
            if not isinstance(value, dict):
                continue
            qualified = str(value.get("qualified_name", "")).strip()
            path = str(value.get("file_path", "")).replace("\\", "/").strip()
            file_hash = str(value.get("file_hash", "")).strip().lower()
            line = value.get("start_line")
            if (
                not qualified
                or not path
                or isinstance(line, bool)
                or not isinstance(line, int)
                or line < 1
                or not re.fullmatch(r"[0-9a-f]{64}", file_hash)
            ):
                continue
            authoritative[(qualified, path, line, file_hash)] = qualified

    result: list[dict[str, Any]] = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        qualified = str(candidate.get("qualified_name", "")).strip()
        path = str(candidate.get("file_path", "")).replace("\\", "/").strip()
        file_hash = str(candidate.get("file_hash", "")).strip().lower()
        line = candidate.get("start_line")
        exact = (
            qualified,
            path,
            line,
            file_hash,
        ) in authoritative
        if not exact:
            result.append(dict(candidate))
    return result


def build_understanding_artifact(
    task: str,
    index: CodeIndex,
    workspace: Workspace,
    *,
    query: str | None = None,
    limit: int = 100,
    strict_task_analysis: bool = False,
    refresh_index: bool = True,
    initial_max_files: int | None = None,
    initial_priority_path_limit: int = 32,
) -> dict[str, Any]:
    if refresh_index:
        refresh_task_index(
            index,
            task,
            max_files=initial_max_files,
            priority_path_limit=initial_priority_path_limit,
        )
    classification = IntentRouter().classify(task)
    explicit_query = bool(query and query.strip())
    anchor_query = (query or task).strip()
    # ``--query`` is an explicit symbol probe, so even a bare short name must
    # be checked for uniqueness.  Natural-language task text keeps the more
    # conservative code-like-token extraction used by the runtime.
    initial_anchor_data = index.discover_task_anchors(
        anchor_query,
        allow_bare_names=explicit_query,
        # An explicit query is an anchor probe, not a replacement for the
        # user's task semantics.  Keep semantic navigation alive when a
        # benchmark query is descriptive rather than an exact symbol.
        navigation_query=task,
    )
    if explicit_query:
        # ``allow_bare_names`` intentionally disables semantic expansion for
        # a direct probe.  Run a second task-text-only probe so a descriptive
        # benchmark query (for example ``scanDependencies``) still produces
        # bounded candidate navigation without authorizing fuzzy anchors.
        semantic_probe = index.discover_task_anchors(
            task,
            # The explicit probe should dominate candidate ranking; prose
            # remains the semantic source, but generic words such as
            # ``start`` must not outrank the requested symbol family.
            navigation_query=anchor_query,
        )
        anchored_names = {
            str(item).strip()
            for item in initial_anchor_data.get("anchors", [])
            if str(item).strip()
        }
        # The explicit query is often a descriptive benchmark phrase.  Keep
        # exact issue-comment anchors discovered from the original task text;
        # unlike fuzzy prose matches they are hash-bound to a source symbol and
        # are safe to include in the pre-plan slice.
        issue_anchors = [
            str(selected).strip()
            for probe in semantic_probe.get("probes", [])
            if isinstance(probe, dict)
            and probe.get("source") == "comment_issue_reference"
            for selected in probe.get("selected", [])
            if str(selected).strip()
        ]
        initial_anchor_data = {
            **initial_anchor_data,
            "anchors": list(
                dict.fromkeys(
                    [
                        *initial_anchor_data.get("anchors", []),
                        *issue_anchors,
                    ]
                )
            ),
            "probes": [
                *initial_anchor_data.get("probes", []),
                *[
                    probe
                    for probe in semantic_probe.get("probes", [])
                    if isinstance(probe, dict)
                    and probe.get("source") == "comment_issue_reference"
                ],
            ],
            "issue_references": list(
                semantic_probe.get("issue_references", [])
            ),
            "semantic_candidates": list(
                candidate
                for candidate in semantic_probe.get("semantic_candidates", [])
                if isinstance(candidate, dict)
                and str(candidate.get("qualified_name", "")).strip()
                not in anchored_names
            ),
        }
    initial_task_slice = _build_initial_task_slice(
        index,
        initial_anchor_data,
        classification,
    )
    ambiguous_query = any(
        str(item.get("query", "")).strip() == anchor_query
        and bool(item.get("ambiguous"))
        for item in initial_anchor_data.get("probes", [])
        if isinstance(item, dict)
    )
    # A direct short-name query that resolves to multiple indexed symbols is
    # not a usable task anchor. Do not expand fuzzy matches into a broad graph.
    # Natural-language prose must not be sent through the fuzzy symbol query.
    # A common domain word (for example ``pending`` or ``save``) can match an
    # unrelated helper and silently become the task entry point. Ordinary
    # tasks are anchored only by conservative code-like tokens; a direct
    # ``--query`` is the explicit opt-in for symbol lookup.
    definitions = (
        []
        if ambiguous_query or not explicit_query
        else index.find_anchor_symbols(anchor_query, limit=limit)
    )
    for anchor in initial_anchor_data.get("anchors", []):
        definitions.extend(index.find_anchor_symbols(str(anchor), limit=limit))
    seen_definitions: set[tuple[str, str, int]] = set()
    unique_definitions: list[dict[str, Any]] = []
    for item in definitions:
        key = (
            str(item.get("qualified_name", "")),
            str(item.get("file_path", "")),
            int(item.get("start_line", 0)),
        )
        if key not in seen_definitions:
            seen_definitions.add(key)
            unique_definitions.append(item)
    definitions = unique_definitions
    if not definitions:
        semantic_checklist = [
            asdict(
                ChecklistItem(
                    dimension,
                    True,
                    "missing",
                    0,
                    (
                        "Task Analyzer declared an unsupported investigation duty; "
                        "the duty needs an explicit evidence adapter before editing."
                        if dimension not in _SUPPORTED_TASK_ANALYZER_DIMENSIONS
                        else ""
                    ),
                )
            )
            for dimension in (
                classification.required_dimensions if strict_task_analysis else ()
            )
        ]
        checklist = [
            asdict(ChecklistItem("entry_points", True, "missing")),
            asdict(ChecklistItem(
                "symptom",
                True,
                "covered" if str(task).strip() else "missing",
                1 if str(task).strip() else 0,
                "The user-visible symptom or requested behavior must remain explicit in the artifact.",
            )),
            *semantic_checklist,
        ]
        anchor_reason = (
            "The query is ambiguous; provide a qualified symbol or file path."
            if ambiguous_query
            else (
                "No exact indexed anchor matched; near fuzzy candidates were rejected; "
                "provide the qualified symbol or file path."
                if any(
                    isinstance(item, dict) and item.get("rejected_fuzzy_candidates")
                    for item in initial_anchor_data.get("probes", [])
                )
                else "No indexed anchor matched; provide --query with a symbol."
            )
        )
        unknowns = [
            anchor_reason,
            *(classification.required_dimensions if strict_task_analysis else ()),
        ]
        next_exploration: list[dict[str, Any]] = []
        # Semantic matches are navigation hints, never anchors. Make them
        # explicit controller obligations so an investigator has a bounded,
        # auditable way to qualify likely domain symbols instead of relying on
        # another unconstrained prose search.
        semantic_candidates = [
            candidate
            for candidate in initial_anchor_data.get("semantic_candidates", [])[:4]
            if isinstance(candidate, dict)
            and str(candidate.get("qualified_name", "")).strip()
        ]
        next_exploration.extend(
            {
                "dimension": "entry_points",
                "tool": "find_symbol",
                "query": str(candidate.get("qualified_name", "")),
                "arguments": {
                    "query": str(candidate.get("qualified_name", "")),
                },
                "reason": (
                    "Qualify this semantic navigation candidate by reading its source "
                    "and relationship evidence; it is not yet a task anchor."
                ),
                "candidate_only": True,
                "matched_terms": list(candidate.get("matched_terms", [])),
            }
            for candidate in semantic_candidates
        )
        for candidate in semantic_candidates:
            path = str(candidate.get("file_path", "")).replace("\\", "/").strip()
            file_hash = str(candidate.get("file_hash", "")).strip().lower()
            start_line = candidate.get("start_line")
            end_line = candidate.get("end_line")
            if (
                not path
                or not re.fullmatch(r"[0-9a-f]{64}", file_hash)
                or type(start_line) is not int
                or start_line < 1
            ):
                continue
            bounded_end = start_line + 80 - 1
            if type(end_line) is int and end_line >= start_line:
                bounded_end = min(bounded_end, end_line + 24)
            next_exploration.append(
                {
                    "dimension": "entry_points",
                    "tool": "read_file",
                    "arguments": {
                        "path": path,
                        "start_line": max(1, start_line - 12),
                        "end_line": bounded_end,
                        "expected_sha256": file_hash,
                    },
                    "reason": (
                        "Read the candidate declaration and nearby source to qualify its "
                        "identity before treating it as a task entry point."
                    ),
                    "candidate_navigation": True,
                    "candidate_symbol": str(candidate.get("qualified_name", "")),
                }
            )
        next_exploration.append(
            {
                "dimension": "entry_points",
                "tool": "symbols",
                "query": anchor_query,
                "reason": anchor_reason,
            }
        )
        for dimension in classification.required_dimensions:
            unknown_dimension = dimension not in _SUPPORTED_TASK_ANALYZER_DIMENSIONS
            next_exploration.append(
                {
                    "dimension": dimension,
                    "tool": "search",
                    "query": anchor_query,
                    "arguments": {
                        "query": anchor_query,
                        "purpose": "general" if unknown_dimension else _purpose_for_dimension(dimension),
                        **({"unknown_dimension": dimension} if unknown_dimension else {}),
                    },
                    "reason": (
                        "Inspect the unsupported investigation duty; a purpose-specific "
                        "evidence adapter is required before editing."
                        if unknown_dimension
                        else "Required by task analysis until an entry point is identified."
                    ),
                }
            )
        return {
            "task": task,
            "symptom": task,
            "anchor_query": anchor_query,
            "initial_anchors": list(initial_anchor_data.get("anchors", [])),
            # Test roots are retained as mapping evidence, never as business
            # execution roots. A production anchor is added only when the
            # index exposes a unique TESTS destination.
            "test_anchors": list(initial_anchor_data.get("test_anchors", [])),
            "test_mappings": list(initial_anchor_data.get("test_mappings", [])),
            "initial_task_slice": initial_task_slice,
            "semantic_navigation_candidates": list(
                initial_anchor_data.get("semantic_candidates", [])
            ),
            "task_analysis": classification.to_dict(),
            "entry_points": [],
            "related_symbols": [],
            "file_nodes": [],
            "semantic_nodes": [],
            "graph_coverage": build_graph_coverage_report({
                "entry_points": [],
                "related_symbols": [],
                "file_nodes": [],
                "relationships": [],
                "unresolved_endpoints": [],
                "slice_metadata": initial_task_slice.get("slice_metadata", {})
                if isinstance(initial_task_slice, dict)
                else {},
            }),
            "relationships": [],
            "execution_paths": [],
            "forward_execution_paths": [],
            "cross_layer_paths": [],
            "behavioral_flows": [],
            "behavioral_readback_resources": [],
            "upstream_callers": [],
            "critical_relationships": [],
            "state_reads": [],
            "state_writes": [],
            "async_paths": [],
            "exception_paths": [],
            "external_effects": [],
            "api_paths": [],
            "database": [],
            "cache": [],
            "config": [],
            "implementations": [],
            "git_context": [],
            "project_memory": [],
            "project_facts": [],
            "dependencies": [],
            "tests": [],
            "unresolved_endpoints": [],
            "resolved_event_boundaries": [],
            "resolved_state_boundaries": [],
            "root_cause_hypotheses": [],
            "invariants": [],
            "affected_components": [],
            "supporting_components": [],
            "checklist": checklist,
            "unknowns": unknowns,
            "blocking_unknowns": list(unknowns),
            "non_blocking_unknowns": [],
            "not_applicable": [],
            "next_exploration": next_exploration,
            "evidence": {
                "source": "sqlite-index",
                "target_reads": [],
                "search_purposes": [],
                "search_queries": [],
                "initial_anchor_probes": list(initial_anchor_data.get("probes", [])),
                "semantic_navigation_candidates": list(
                    initial_anchor_data.get("semantic_candidates", [])
                ),
                "task_slice": {
                    "anchor_query": anchor_query,
                    "definition_count": 0,
                    "relationship_count": 0,
                    "relationship_order": TASK_SLICE_RELATIONSHIP_ORDER_VERSION,
                    "continuation_protocol": "task-slice-continuation-v3",
                    "traversal_strategy": "directional-union-v1",
                    "direction": "both",
                    "follow_runtime_flows": False,
                    "index_coverage": index.index_coverage(),
                    "index_fingerprint": index.index_fingerprint(),
                    "forward_direction": "outgoing",
                    "forward_follow_runtime_flows": True,
                    "upstream_direction": "incoming",
                    "upstream_follow_runtime_flows": False,
                    "navigation_ambiguity_count": 0,
                    "navigation_ambiguities": [],
                },
                "initial_task_slice": initial_task_slice,
            },
            "exploration_coverage": {
                "required": len(checklist),
                "covered": 0,
                "not_applicable": 0,
                "missing": len(checklist),
                "satisfied": 0,
                "ratio": 0.0,
                "evidence_by_dimension": {},
                "evidence_manifest": _evidence_manifest({}),
            },
            "exploration_complete": False,
            "verified": False,
        }
    anchors_by_path: dict[str, list[str]] = {}
    for item in definitions:
        anchors_by_path.setdefault(str(item["file_path"]), []).append(
            str(item["qualified_name"])
        )
    plan = Plan.from_dict(
        {
            "summary": "Build task relationship slice",
            "steps": ["Inspect indexed relationships"],
            "intended_changes": [
                {
                    "path": path,
                    "reason": "matched task anchor",
                    "symbols": symbols,
                }
                for path, symbols in anchors_by_path.items()
            ],
        }
    )
    evidence = []
    for change in plan.intended_changes:
        try:
            snapshot = workspace.snapshot(change.path)
        except PolicyError:
            continue
        evidence.append(
            {
                "kind": EvidenceKind.FILE_READ.value,
                "path": snapshot.path,
                "file_hash": snapshot.sha256,
                "metadata": {"complete": True, "response_truncated": False},
            }
        )
    artifact = ExplorationController(
        workspace,
        index,
        strict_task_analysis=strict_task_analysis,
    ).evaluate(
        task,
        plan,
        classification.mode if strict_task_analysis else TaskMode.FAST,
        evidence,
        classification=classification,
        initial_anchors=initial_anchor_data.get("anchors", []),
        initial_anchor_probes=initial_anchor_data.get("probes", []),
        semantic_navigation_candidates=initial_anchor_data.get(
            "semantic_candidates", []
        ),
        test_mappings=initial_anchor_data.get("test_mappings", []),
        initial_task_slice=initial_task_slice,
        refresh_index=False,
    ).artifact
    artifact["anchor_query"] = anchor_query
    artifact["test_anchors"] = list(initial_anchor_data.get("test_anchors", []))
    artifact["test_mappings"] = list(initial_anchor_data.get("test_mappings", []))
    artifact["verified"] = False
    artifact["verification_note"] = "Standalone index output requires model or human review."
    _refresh_resolved_event_boundary_readiness(artifact)
    return artifact


def refresh_task_index(
    index: CodeIndex,
    task: str,
    *,
    max_files: int | None = None,
    priority_path_limit: int = 32,
) -> dict[str, object]:
    """Refresh the source index using the article's task-first policy.

    ``max_files=None`` intentionally preserves the compatibility full-refresh
    behavior. When a budget is configured, only deterministic path hints from
    the task are used to prioritize files; the returned coverage contract is
    the authority for whether the resulting graph is complete.
    """

    priority_paths: Sequence[str] = ()
    if max_files is not None:
        refresh_priority_paths = index.task_priority_paths(
            task,
            limit=priority_path_limit,
        ).get("paths", [])
        # Keep the runtime-facing payload small and typed even if a future
        # index implementation returns non-string navigation hints.
        priority_paths = tuple(
            str(path).replace("\\", "/")
            for path in refresh_priority_paths
            if str(path).strip()
        )
    return index.refresh(max_files=max_files, priority_paths=priority_paths)


def merge_investigator_understanding(
    artifact: dict[str, Any], claims: Any
) -> dict[str, Any]:
    if claims is None:
        return artifact
    if not isinstance(claims, dict):
        raise ValueError("understanding must be an object")
    symptom = str(claims.get("symptom", "")).strip()
    if symptom:
        artifact["symptom"] = symptom
    # Investigator responses are incremental.  A later response may only
    # address one missing duty (for example, resolve an event boundary or
    # classify an unknown) and omit the other claim fields.  Treat omitted
    # fields as "no update" so an otherwise valid understanding cannot lose
    # its evidence-backed root cause, invariants, or selected relationships
    # during retry/resume/critic flows.  Explicit fields still go through the
    # existing validators and retain the historical replacement semantics.
    if "root_cause_hypotheses" in claims:
        artifact["root_cause_hypotheses"] = _root_cause_claims(claims)
    if "invariants" in claims:
        artifact["invariants"] = _claim_list(claims, "invariants")
    if "supporting_components" in claims:
        raw_supporting = claims.get("supporting_components")
        if not isinstance(raw_supporting, list):
            raise ValueError("understanding.supporting_components must be an array")
        # Supporting files contribute to the deterministic file count. Refresh
        # the summary for this legitimate scope update, but never repair a
        # pre-existing invalid summary that the artifact audit must reject.
        refresh_graph_coverage = (
            isinstance(artifact.get("graph_coverage"), dict)
            and artifact["graph_coverage"] == build_graph_coverage_report(artifact)
        )
        artifact["supporting_components"] = list(
            dict.fromkeys(_artifact_component_paths(raw_supporting))
        )
        if refresh_graph_coverage:
            artifact["graph_coverage"] = build_graph_coverage_report(artifact)
    if "critical_relationships" in claims:
        artifact["critical_relationships"] = _critical_relationship_claims(
            claims, artifact
        )
    artifact["resolved_event_boundaries"] = _resolved_event_boundary_claims(
        claims, artifact
    )
    artifact["resolved_state_boundaries"] = _resolved_state_boundary_claims(
        claims, artifact
    )
    _refresh_resolved_event_boundary_readiness(artifact)
    not_applicable = _not_applicable_claims(claims, artifact)
    if not_applicable:
        existing = {
            str(item.get("dimension", "")).strip(): item
            for item in artifact.get("not_applicable", [])
            if isinstance(item, dict) and str(item.get("dimension", "")).strip()
        }
        for item in not_applicable:
            existing[item["dimension"]] = item
        artifact["not_applicable"] = list(existing.values())
        claimed = set(existing)
        for item in artifact.get("checklist", []):
            if not isinstance(item, dict) or item.get("name") not in claimed:
                continue
            item["status"] = "not_applicable"
            item["note"] = next(
                claim["rationale"]
                for claim in existing.values()
                if claim["dimension"] == item["name"]
            )
        required = [
            item for item in artifact.get("checklist", [])
            if isinstance(item, dict) and bool(item.get("required"))
        ]
        covered = [item for item in required if item.get("status") == "covered"]
        ruled_out = [item for item in required if item.get("status") == "not_applicable"]
        missing = [item["name"] for item in required if item.get("status") == "missing"]
        artifact["unknowns"] = [
            item for item in artifact.get("unknowns", []) if item not in claimed
        ]
        artifact["blocking_unknowns"] = [
            item for item in artifact.get("blocking_unknowns", []) if item not in claimed
        ]
        artifact["exploration_coverage"] = {
            **artifact.get("exploration_coverage", {}),
            "required": len(required),
            "covered": len(covered),
            "not_applicable": len(ruled_out),
            "missing": len(missing),
            "satisfied": len(covered) + len(ruled_out),
            "ratio": (
                (len(covered) + len(ruled_out)) / len(required)
                if required else 1.0
            ),
        }
        artifact["next_exploration"] = [
            step for step in artifact.get("next_exploration", [])
            if step.get("dimension") not in claimed
        ]
        artifact["exploration_complete"] = not missing
    reported_unknowns = _claim_list(claims, "unknowns")
    non_blocking_unknowns = _claim_list(claims, "non_blocking_unknowns")
    # A disposition is meaningful only for an unknown that is visible in the
    # same artifact update or was already present in the controller-owned
    # artifact.  Rejecting an orphan disposition early keeps the article's
    # ``unknowns -> reviewer judgment`` contract explicit and lets the runtime
    # ask the investigator for a corrected incremental response instead of
    # persisting an artifact that can only fail its later audit.
    known_unknowns = {
        str(item).strip()
        for item in artifact.get("unknowns", [])
        if str(item).strip()
    }
    orphan_dispositions = sorted(
        set(non_blocking_unknowns) - known_unknowns - set(reported_unknowns)
    )
    if orphan_dispositions:
        raise ValueError(
            "understanding.non_blocking_unknowns must copy an existing unknown: "
            + ", ".join(orphan_dispositions)
        )
    claimed_not_applicable = {
        str(item.get("dimension", "")).strip()
        for item in artifact.get("not_applicable", [])
        if isinstance(item, dict) and str(item.get("dimension", "")).strip()
    }
    conflicting_unknowns = claimed_not_applicable.intersection(reported_unknowns)
    conflicting_unknowns.update(
        claimed_not_applicable.intersection(non_blocking_unknowns)
    )
    if conflicting_unknowns:
        raise ValueError(
            "understanding.not_applicable cannot also be listed as unknown: "
            + ", ".join(sorted(conflicting_unknowns))
        )
    artifact["unknowns"] = list(
        dict.fromkeys([*artifact.get("unknowns", []), *reported_unknowns])
    )
    artifact["non_blocking_unknowns"] = list(
        dict.fromkeys(
            [*artifact.get("non_blocking_unknowns", []), *non_blocking_unknowns]
        )
    )
    artifact["blocking_unknowns"] = [
        item
        for item in artifact["unknowns"]
        if item not in set(artifact["non_blocking_unknowns"])
    ]
    artifact["investigator_claims_supplied"] = True
    return artifact


def _resolved_event_boundary_claims(
    claims: dict[str, Any], artifact: dict[str, Any]
) -> list[dict[str, Any]]:
    """Normalize model evidence that closes deterministic dynamic-event boundaries."""
    existing_raw = artifact.get("resolved_event_boundaries", [])
    existing = existing_raw if isinstance(existing_raw, list) else []
    # Investigator responses are incremental. Omitting this optional field, or
    # returning an empty subset, must not erase a boundary already closed by
    # earlier evidence.
    raw = claims.get("resolved_event_boundaries", existing)
    if raw is None:
        raw = existing
    if not isinstance(raw, list):
        raise ValueError("understanding.resolved_event_boundaries must be an array")
    unresolved = artifact.get("unresolved_endpoints", [])
    unresolved = unresolved if isinstance(unresolved, list) else []
    available = {
        _event_boundary_identity(item): item
        for item in unresolved
        if (
            isinstance(item, dict)
            and str(item.get("edge_type", "")).strip().upper() == "UNRESOLVED_EVENT"
            and _event_boundary_identity(item) is not None
        )
    }
    combined = list(existing)
    existing_keys = {
        _event_boundary_identity(item)
        for item in existing
        if _event_boundary_identity(item) is not None
    }
    for item in raw:
        key = _event_boundary_identity(item)
        if key in existing_keys:
            continue
        combined.append(item)
        if key is not None:
            existing_keys.add(key)
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    for index, item in enumerate(combined):
        if not isinstance(item, dict):
            raise ValueError(
                f"understanding.resolved_event_boundaries[{index}] must be an object"
            )
        endpoint = str(item.get("endpoint", "")).strip()
        file_path = str(item.get("file_path", "")).replace("\\", "/").strip()
        try:
            line = int(item.get("line", 0) or 0)
        except (TypeError, ValueError):
            line = 0
        resolution = str(item.get("resolution", "")).strip()
        evidence = item.get("evidence", [])
        if not endpoint or not file_path or line < 1 or not resolution:
            raise ValueError(
                f"understanding.resolved_event_boundaries[{index}] needs endpoint, file_path, line, and resolution"
            )
        if not isinstance(evidence, list) or not any(str(value).strip() for value in evidence):
            raise ValueError(
                f"understanding.resolved_event_boundaries[{index}] needs evidence[]"
            )
        identity = (file_path, endpoint, line)
        if identity in seen:
            raise ValueError(
                "understanding.resolved_event_boundaries contains a duplicate: "
                + f"{file_path}:{line}:{endpoint}"
            )
        if identity not in available:
            raise ValueError(
                "resolved event boundary is absent from deterministic evidence: "
                + f"{file_path}:{line}:{endpoint}"
            )
        seen.add(identity)
        result.append(
            {
                "endpoint": endpoint,
                "file_path": file_path,
                "line": line,
                "resolution": resolution,
                "evidence": [str(value).strip() for value in evidence if str(value).strip()],
            }
        )
    return result


def _event_boundary_identity(value: Any) -> tuple[str, str, int] | None:
    if not isinstance(value, dict):
        return None
    file_path = str(value.get("file_path", "")).replace("\\", "/").strip()
    endpoint = str(value.get("endpoint", "")).strip()
    try:
        line = int(value.get("line", 0) or 0)
    except (TypeError, ValueError):
        line = 0
    if not file_path or not endpoint or line < 1:
        return None
    return file_path, endpoint, line


def _state_boundary_identity(value: Any) -> tuple[str, str, int] | None:
    """Stable identity for an unresolved Options/composable state boundary."""
    return _event_boundary_identity(value)


def _resolved_state_boundary_claims(
    claims: dict[str, Any], artifact: dict[str, Any]
) -> list[dict[str, Any]]:
    """Merge exact evidence that closes a typed ``UNRESOLVED_STATE`` edge."""
    field = "resolved_state_boundaries"
    existing = artifact.get(field, [])
    existing = existing if isinstance(existing, list) else []
    raw = claims.get(field, existing)
    if raw is None:
        raw = existing
    if not isinstance(raw, list):
        raise ValueError(f"understanding.{field} must be an array")
    unresolved = artifact.get("unresolved_endpoints", [])
    available = {
        _state_boundary_identity(item)
        for item in unresolved if isinstance(item, dict)
        and str(item.get("edge_type", "")).strip().upper() == "UNRESOLVED_STATE"
    }
    combined = list(existing)
    seen_existing = {_state_boundary_identity(item) for item in existing}
    for item in raw:
        key = _state_boundary_identity(item)
        if key not in seen_existing:
            combined.append(item)
            seen_existing.add(key)
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    for index, item in enumerate(combined):
        if not isinstance(item, dict):
            raise ValueError(f"understanding.{field}[{index}] must be an object")
        endpoint = str(item.get("endpoint", "")).strip()
        file_path = str(item.get("file_path", "")).replace("\\", "/").strip()
        try:
            line = int(item.get("line", 0) or 0)
        except (TypeError, ValueError):
            line = 0
        resolution = str(item.get("resolution", "")).strip()
        evidence = item.get("evidence", [])
        if not endpoint or not file_path or line < 1 or not resolution:
            raise ValueError(f"understanding.{field}[{index}] needs endpoint, file_path, line, and resolution")
        if not isinstance(evidence, list) or not any(str(value).strip() for value in evidence):
            raise ValueError(f"understanding.{field}[{index}] needs evidence[]")
        identity = (file_path, endpoint, line)
        if identity in seen:
            raise ValueError(f"understanding.{field} contains a duplicate: {file_path}:{line}:{endpoint}")
        if identity not in available:
            raise ValueError("resolved state boundary is absent from deterministic evidence: "
                             + f"{file_path}:{line}:{endpoint}")
        seen.add(identity)
        result.append({"endpoint": endpoint, "file_path": file_path, "line": line,
                       "resolution": resolution,
                       "evidence": [str(value).strip() for value in evidence if str(value).strip()]})
    return result


def _refresh_resolved_event_boundary_readiness(artifact: dict[str, Any]) -> None:
    unresolved = artifact.get("unresolved_endpoints", [])
    resolved = artifact.get("resolved_event_boundaries", [])
    unresolved = unresolved if isinstance(unresolved, list) else []
    resolved_keys = {
        _event_boundary_identity(item)
        for item in (resolved if isinstance(resolved, list) else [])
    }
    state_resolved_keys = {
        _state_boundary_identity(item)
        for item in (artifact.get("resolved_state_boundaries", [])
                     if isinstance(artifact.get("resolved_state_boundaries", []), list) else [])
    }
    def _boundary_is_resolved(item: Any) -> bool:
        identity = _event_boundary_identity(item)
        edge_type = str(item.get("edge_type", "")).strip().upper() if isinstance(item, dict) else ""
        if edge_type == "UNRESOLVED_STATE":
            return identity in state_resolved_keys
        if edge_type == "UNRESOLVED_EVENT":
            return identity in resolved_keys
        return identity in resolved_keys or identity in state_resolved_keys

    remaining = [item for item in unresolved if not _boundary_is_resolved(item)]
    remaining_events = [
        item for item in remaining
        if isinstance(item, dict)
        and str(item.get("edge_type", "")).strip().upper() == "UNRESOLVED_EVENT"
    ]
    remaining_states = [
        item for item in remaining
        if isinstance(item, dict)
        and str(item.get("edge_type", "")).strip().upper() == "UNRESOLVED_STATE"
    ]
    remaining_dependencies = [
        item for item in remaining
        if not isinstance(item, dict)
        or str(item.get("edge_type", "")).strip().upper() != "UNRESOLVED_EVENT"
    ]
    metadata = boundary_metadata(artifact)
    other_slice_issues = any(metadata.get(name) for name in (
        "truncated", "forward_truncated", "upstream_truncated", "ambiguous_anchor_count",
        "ambiguous_endpoint_count", "unresolved_plan_symbol_count", "index_diagnostic_count",
    ))
    for item in artifact.get("checklist", []):
        if not isinstance(item, dict) or item.get("name") != "task_slice_bounds":
            continue
        if not remaining and not other_slice_issues:
            item["status"] = "covered"
            item["note"] = "Every unresolved task-slice endpoint has been resolved."
        elif remaining:
            item["status"] = "missing"
            duties: list[str] = []
            if remaining_events:
                duties.append("dynamic event boundaries with exact evidence")
            if remaining_states:
                duties.append("dynamic state boundaries with exact evidence")
            if remaining_dependencies:
                duties.append("repository relationship endpoints with qualified symbols")
            item["note"] = "Resolve " + " and ".join(duties) + "."
    required = [
        item for item in artifact.get("checklist", [])
        if isinstance(item, dict) and bool(item.get("required"))
    ]
    missing = [item["name"] for item in required if item.get("status") == "missing"]
    artifact["unknowns"] = [
        item for item in artifact.get("unknowns", [])
        if item != "task_slice_bounds" or remaining or other_slice_issues
    ]
    artifact["blocking_unknowns"] = [
        item for item in artifact.get("blocking_unknowns", [])
        if item != "task_slice_bounds" or remaining or other_slice_issues
    ]
    # Typed state boundaries are their own blocking investigation duty. Keep
    # the marker in the artifact so a later implementation stage cannot infer
    # readiness merely from an otherwise complete checklist.
    for field_name in ("unknowns", "blocking_unknowns"):
        values = artifact.get(field_name, [])
        if not isinstance(values, list):
            values = []
        values = [item for item in values if item != "unresolved_state_boundaries"]
        if remaining_states:
            values.append("unresolved_state_boundaries")
        artifact[field_name] = values
    coverage = artifact.get("exploration_coverage", {})
    if isinstance(coverage, dict):
        covered = sum(item.get("status") == "covered" for item in required)
        not_applicable = sum(item.get("status") == "not_applicable" for item in required)
        coverage.update(
            {
                "required": len(required),
                "covered": covered,
                "not_applicable": not_applicable,
                "missing": len(missing),
                "satisfied": covered + not_applicable,
                "ratio": (covered + not_applicable) / len(required) if required else 1.0,
            }
        )
    artifact["exploration_complete"] = not missing and not remaining_states


def _validate_resolved_event_boundary_evidence(
    artifact: dict[str, Any],
    workspace: Workspace | None,
    unresolved: list[Any],
    resolved: list[Any],
    *, boundary_kind: str = "event",
) -> list[str]:
    """Ensure every boundary resolution maps to current deterministic evidence."""
    errors: list[str] = []
    available = {
        _event_boundary_identity(item)
        for item in unresolved
        if _event_boundary_identity(item) is not None
    }
    symbols: set[str] = set()
    for field in (
        "entry_points", "related_symbols", "semantic_nodes", "relationships",
        "execution_paths", "forward_execution_paths", "upstream_callers",
    ):
        values = artifact.get(field, [])
        if not isinstance(values, list):
            continue
        for value in values:
            if not isinstance(value, dict):
                continue
            for key in ("qualified_name", "src_symbol", "dst_symbol"):
                candidate = str(value.get(key, "")).strip()
                if candidate:
                    symbols.add(candidate)
    affected = set(_artifact_evidence_paths(artifact))
    seen: set[tuple[str, str, int]] = set()
    for index, item in enumerate(resolved, 1):
        label = f"resolved_{boundary_kind}_boundaries[{index}]"
        identity = _event_boundary_identity(item)
        if identity is None:
            errors.append(f"{label} needs file_path, endpoint, and positive line")
            continue
        if identity in seen:
            errors.append(f"{label} duplicates an earlier resolution")
        seen.add(identity)
        if identity not in available:
            errors.append(f"{label} does not match an indexed unresolved endpoint")
        if not isinstance(item, dict) or not str(item.get("resolution", "")).strip():
            errors.append(f"{label} needs a non-empty resolution")
        evidence = item.get("evidence", []) if isinstance(item, dict) else []
        if not isinstance(evidence, list) or not evidence:
            errors.append(f"{label} needs evidence")
            continue
        valid_evidence = False
        for raw in evidence:
            reference = str(raw).strip()
            if not reference:
                continue
            if _symbol_reference_resolves(reference, symbols):
                valid_evidence = True
                break
            match = re.match(r"^(.+):(\d+)$", reference)
            if not match:
                continue
            path = match.group(1).replace("\\", "/").strip()
            line = int(match.group(2))
            if path not in affected or line < 1:
                continue
            if workspace is None:
                valid_evidence = True
                break
            try:
                _snapshot, content = workspace.read_text(path, max_bytes=256_000)
            except Exception:
                continue
            if line <= len(content.splitlines()):
                valid_evidence = True
                break
        if not valid_evidence:
            errors.append(f"{label} has no evidence bound to a current symbol or path:line")
    return list(dict.fromkeys(errors))


def _not_applicable_claims(
    claims: dict[str, Any], artifact: dict[str, Any]
) -> list[dict[str, Any]]:
    raw = claims.get("not_applicable", [])
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("understanding.not_applicable must be an array")
    checklist = {
        str(item.get("name", "")).strip(): item
        for item in artifact.get("checklist", [])
        if isinstance(item, dict)
    }
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"understanding.not_applicable[{index}] must be an object")
        dimension = str(item.get("dimension", "")).strip()
        rationale = str(item.get("rationale", "")).strip()
        raw_evidence = item.get("evidence", [])
        if not isinstance(raw_evidence, list):
            raise ValueError(
                f"understanding.not_applicable[{index}].evidence must be an array"
            )
        evidence = [str(value).strip() for value in raw_evidence if str(value).strip()]
        if dimension not in _NOT_APPLICABLE_DIMENSIONS:
            raise ValueError(
                f"understanding.not_applicable[{index}] has unsupported dimension: {dimension or '<empty>'}"
            )
        if dimension not in checklist:
            raise ValueError(f"understanding.not_applicable[{index}] is not in the checklist: {dimension}")
        if not rationale or not evidence:
            raise ValueError(
                f"understanding.not_applicable[{index}] needs rationale and evidence[]"
            )
        if dimension in seen:
            raise ValueError(f"understanding.not_applicable contains a duplicate: {dimension}")
        seen.add(dimension)
        result.append({"dimension": dimension, "rationale": rationale, "evidence": evidence})
    return result


def validate_root_cause_evidence(
    artifact: dict[str, Any], workspace: Workspace
) -> tuple[str, ...]:
    """Check that structured root-cause references resolve to current evidence.

    A non-empty evidence array is not proof by itself. References must point to
    a discovered symbol/relationship or to a readable source line in the
    current workspace. This keeps model prose from silently becoming a causal
    fact.
    """
    raw_claims = artifact.get("root_cause_hypotheses", [])
    if not isinstance(raw_claims, list):
        return ("understanding.root_cause_hypotheses must be an array",)

    symbols: set[str] = set()
    symbol_bindings: list[tuple[str, str]] = []
    for field in (
        "entry_points", "related_symbols", "file_nodes", "semantic_nodes", "execution_paths", "state_reads",
        "forward_execution_paths", "upstream_callers",
        "critical_relationships",
        "state_writes", "async_paths", "exception_paths", "external_effects",
        "api_paths", "database", "cache", "config", "implementations",
        "relationships",
    ):
        value = artifact.get(field, [])
        if not isinstance(value, list):
            continue
        for item in value:
            if not isinstance(item, dict):
                continue
            for key in ("qualified_name", "src_symbol", "dst_symbol"):
                candidate = str(item.get(key, "")).strip()
                if candidate:
                    symbols.add(candidate)
                    item_path = str(item.get("file_path", item.get("path", ""))).replace("\\", "/").strip()
                    if item_path:
                        symbol_bindings.append((item_path, candidate))
    affected = set(_artifact_evidence_paths(artifact))
    errors: list[str] = []
    for claim in raw_claims:
        if not isinstance(claim, dict):
            if str(claim).strip():
                errors.append(
                    "root cause claims must use structured id, claim, and evidence fields"
                )
            continue
        claim_id = str(claim.get("id", "")).strip() or "<unnamed>"
        raw_evidence = claim.get("evidence", [])
        if not isinstance(raw_evidence, list):
            errors.append(
                f"root cause {claim_id} evidence must be an array"
            )
            continue
        if not str(claim.get("claim", "")).strip():
            errors.append(f"root cause {claim_id} needs a non-empty claim")
        for reference in raw_evidence:
            ref = str(reference).strip()
            if not ref:
                errors.append(f"root cause {claim_id} contains an empty evidence reference")
                continue
            if _symbol_reference_resolves(ref, symbols) or _path_symbol_reference_resolves(
                ref, symbol_bindings
            ):
                continue
            path_line = _parse_path_line_reference(ref)
            if path_line is None:
                errors.append(
                    f"root cause {claim_id} evidence {ref!r} is not a discovered symbol or path:line"
                )
                continue
            path, ranges = path_line
            if path not in affected:
                errors.append(
                    f"root cause {claim_id} evidence {ref!r} points outside affected components"
                )
                continue
            try:
                # Read each cited range through the bounded range reader. This
                # works for oversized files and prevents a valid later line
                # from masking an invalid earlier range.
                snapshot = None
                for _start_line, end_line in ranges:
                    snapshot, content = workspace.read_text(
                        path, start_line=end_line, end_line=end_line, max_bytes=256_000
                    )
                    if not content:
                        break
            except Exception as exc:
                errors.append(f"root cause {claim_id} evidence {ref!r} is unreadable: {exc}")
                continue
            if not content:
                errors.append(
                    f"root cause {claim_id} evidence {ref!r} is outside {snapshot.path}"
                )
    return tuple(dict.fromkeys(errors))


def _parse_path_line_reference(
    reference: str,
) -> tuple[str, list[tuple[int, int]]] | None:
    """Parse a path:line citation with an optional copied source excerpt.

    Models commonly return ``path.py:42 code = value`` after reading numbered
    source. The path and line remain the auditable identity; the trailing
    excerpt is presentation noise and must not make an otherwise current
    citation fail closed. Callers still validate that the path is affected,
    readable, and within its current line count.
    """
    text = str(reference).strip()
    # The optional prose suffix is display-only. Keep every cited range so
    # a valid first line cannot mask a reversed or out-of-file later range.
    match = re.match(
        r"^(.+?):(\d+(?:-\d+)?(?:,\s*\d+(?:-\d+)?)*)((?::\s*)?(?:\s+.*)?)$",
        text,
    )
    if match is None:
        return None
    path = match.group(1).replace("\\", "/").strip()
    if not path:
        return None
    ranges = []
    for raw_range in match.group(2).split(","):
        first, _separator, last = raw_range.strip().partition("-")
        start_line = int(first)
        end_line = int(last) if last else start_line
        if start_line < 1 or end_line < start_line:
            return None
        ranges.append((start_line, end_line))
    return path, ranges


def _path_symbol_reference_resolves(
    reference: str, bindings: Sequence[tuple[str, str]]
) -> bool:
    return _resolve_path_symbol_reference(reference, bindings) is not None


def _resolve_path_symbol_reference(
    reference: str, bindings: Sequence[tuple[str, str]]
) -> tuple[str, str] | None:
    """Resolve ``path:Symbol`` citations against discovered current symbols.

    Models often retain the repository path while shortening a qualified
    symbol (for example ``pydantic/json_schema.py:GenerateJsonSchema.foo``).
    Accept this only when the path is bound to exactly one discovered symbol
    whose qualified name is the supplied name or ends with it.  This keeps the
    convenience syntax evidence-bound and avoids accepting free-form prose.
    """
    text = str(reference).strip().replace("\\", "/")
    match = re.match(r"^(.+?):([A-Za-z_][A-Za-z0-9_.$]*)$", text)
    if match is None:
        return None
    path, short_name = match.group(1).strip(), match.group(2).strip()
    if not path or not short_name or short_name.isdigit():
        return None
    matches = {
        qualified
        for bound_path, qualified in bindings
        if bound_path == path
        and (qualified == short_name or qualified.endswith("." + short_name))
    }
    return (path, next(iter(matches))) if len(matches) == 1 else None


def validate_not_applicable_evidence(
    artifact: dict[str, Any],
    workspace: Workspace,
    *,
    require_current_evidence: bool = False,
) -> tuple[str, ...]:
    """Validate evidence used to rule out an optional investigation dimension.

    ``NOT_APPLICABLE`` is a claim about the repository, not a free-form note.
    Accept only references that resolve to the current artifact: a discovered
    symbol/relationship, a readable ``path:line`` in an affected component, or
    an explicit zero-result search probe (``search:<purpose>:0``).  This keeps a
    model from satisfying the gate with text such as ``"no cache"`` while never
    inspecting the repository.
    """
    claims = artifact.get("not_applicable", [])
    if not isinstance(claims, list):
        return ("understanding.not_applicable must be an array",)
    # Repeated zero-result citations often share the same search scope.
    # Capture each scope once for this validation operation; the next audit
    # starts fresh and still rejects content changes or added/removed files.
    current_search_scopes: dict[str | None, dict[str, object]] = {}
    symbols: set[str] = set()
    symbol_bindings: list[tuple[str, str]] = []
    symbol_sources: dict[str, set[tuple[str, str]]] = {}
    relationships: set[tuple[str, str, str]] = set()
    relationship_sources: dict[tuple[str, str, str], set[tuple[str, str]]] = {}
    for field in (
        "entry_points", "related_symbols", "file_nodes", "semantic_nodes", "execution_paths",
        "forward_execution_paths", "upstream_callers", "state_reads", "state_writes",
        "async_paths", "exception_paths", "external_effects", "api_paths", "database",
        "cache", "config", "implementations", "dependencies", "relationships",
    ):
        values = artifact.get(field, [])
        if not isinstance(values, list):
            continue
        for item in values:
            if isinstance(item, str) and item.strip():
                symbols.add(item.strip())
            elif isinstance(item, dict):
                source_path = str(item.get("file_path", "")).replace("\\", "/").strip()
                source_hash = str(item.get("file_hash", "")).strip().lower()
                for key in ("qualified_name", "src_symbol", "dst_symbol"):
                    value = str(item.get(key, "")).strip()
                    if value:
                        symbols.add(value)
                        if source_path:
                            symbol_bindings.append((source_path, value))
                        if source_path or source_hash:
                            symbol_sources.setdefault(value, set()).add(
                                (source_path, source_hash)
                            )
                identity = _relationship_identity(item)
                if identity is not None:
                    relationships.add(identity)
                    if source_path or source_hash:
                        relationship_sources.setdefault(identity, set()).add(
                            (source_path, source_hash)
                        )
    affected = set(_artifact_evidence_paths(artifact))
    search_probes: set[tuple[str, int]] = set()
    evidence_payload = artifact.get("evidence", {})
    if isinstance(evidence_payload, dict):
        queries = evidence_payload.get("search_queries", [])
        if isinstance(queries, list):
            for query in queries:
                if not isinstance(query, dict):
                    continue
                purpose = str(query.get("purpose", "")).strip()
                try:
                    result_count = int(query.get("result_count", -1))
                except (TypeError, ValueError):
                    continue
                if purpose and result_count == 0 and query.get("relevant") is True:
                    search_probes.add((purpose, 0))

    errors: list[str] = []
    relationship_pattern = re.compile(
        r"^(.+?)\s+-\[([A-Za-z0-9_]+)\]->\s+(.+?)$"
    )

    def current_source_errors(
        label: str, bindings: set[tuple[str, str]]
    ) -> list[str]:
        if not require_current_evidence:
            return []
        if not bindings:
            return [f"{label} has no current-source file/hash binding"]
        failures: list[str] = []
        for path, expected_hash in sorted(bindings):
            if not path or not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
                failures.append(f"{label} has an invalid current-source file/hash binding")
                continue
            try:
                current_hash = workspace.hash_file(path)
            except Exception as exc:
                failures.append(f"{label} source is unavailable: {exc}")
                continue
            if current_hash != expected_hash:
                failures.append(f"{label} SHA-256 does not match current source")
        return failures

    for index, claim in enumerate(claims, 1):
        if not isinstance(claim, dict):
            errors.append(f"not_applicable[{index}] must be an object")
            continue
        dimension = str(claim.get("dimension", "")).strip() or "<unnamed>"
        evidence = claim.get("evidence", [])
        if not isinstance(evidence, list) or not any(str(item).strip() for item in evidence):
            errors.append(f"not_applicable {dimension} lacks evidence")
            continue
        for raw_reference in evidence:
            reference = str(raw_reference).strip()
            if not reference:
                continue
            if reference.startswith("search:"):
                parts = reference.split(":", 2)
                if len(parts) == 3 and parts[2] == "0" and (parts[1], 0) in search_probes:
                    if require_current_evidence:
                        query_metadata_list: list[dict[str, Any]] = []
                        for query in evidence_payload.get("search_queries", []):
                            if not isinstance(query, dict):
                                continue
                            try:
                                query_count = int(query.get("result_count", -1))
                            except (TypeError, ValueError):
                                continue
                            if (
                                str(query.get("purpose", "")).strip() == parts[1]
                                and query_count == 0
                                and query.get("relevant") is True
                            ):
                                query_metadata_list.append(query)
                        if not query_metadata_list:
                            errors.append(
                                f"not_applicable {dimension} evidence {reference!r} lacks search scope metadata"
                            )
                            continue
                        for query_metadata in query_metadata_list:
                            if (
                                parts[1] == "cross_layer_path"
                                and not _is_cross_layer_zero_probe(query_metadata)
                            ):
                                errors.append(
                                    f"not_applicable {dimension} evidence {reference!r} "
                                    "must reference a zero-result task_slice runtime-flow probe"
                                )
                                continue
                            expected_hashes = query_metadata.get("scope_file_hashes")
                            expected_digest = str(query_metadata.get("scope_sha256", "")).strip().lower()
                            if (
                                not isinstance(expected_hashes, dict)
                                or not expected_digest
                                or query_metadata.get("scope_truncated") is True
                                or query_metadata.get("scope_unreadable")
                            ):
                                errors.append(
                                    f"not_applicable {dimension} evidence {reference!r} has incomplete search scope metadata"
                                )
                                continue
                            scope_glob = (
                                str(query_metadata.get("glob")).strip() or None
                                if query_metadata.get("glob") else None
                            )
                            if scope_glob not in current_search_scopes:
                                current_search_scopes[scope_glob] = search_scope_snapshot(workspace, scope_glob)
                            current_scope = current_search_scopes[scope_glob]
                            if (
                                current_scope.get("scope_file_hashes") != expected_hashes
                                or current_scope.get("scope_sha256") != expected_digest
                                or current_scope.get("scope_truncated") is True
                                or current_scope.get("scope_unreadable")
                            ):
                                errors.append(
                                    f"not_applicable {dimension} evidence {reference!r} search scope does not match current sources"
                                )
                    continue
                errors.append(
                    f"not_applicable {dimension} evidence {reference!r} is not a recorded zero-result search"
                )
                continue
            relationship_match = relationship_pattern.match(reference)
            if relationship_match:
                identity = (
                    relationship_match.group(1).strip(),
                    relationship_match.group(3).strip(),
                    relationship_match.group(2).upper(),
                )
                if identity in relationships:
                    errors.extend(
                        current_source_errors(
                            f"not_applicable {dimension} relationship {reference!r}",
                            relationship_sources.get(identity, set()),
                        )
                    )
                    continue
                errors.append(
                    f"not_applicable {dimension} evidence {reference!r} is not a discovered relationship"
                )
                continue
            path_symbol = _resolve_path_symbol_reference(reference, symbol_bindings)
            if _symbol_reference_resolves(reference, symbols) or path_symbol is not None:
                matching_sources: set[tuple[str, str]] = set()
                for symbol, bindings in symbol_sources.items():
                    if path_symbol is not None:
                        bound_path, bound_symbol = path_symbol
                        if symbol == bound_symbol:
                            matching_sources.update(
                                binding for binding in bindings if binding[0] == bound_path
                            )
                    elif _symbol_reference_resolves(reference, {symbol}):
                        matching_sources.update(bindings)
                errors.extend(
                    current_source_errors(
                        f"not_applicable {dimension} symbol {reference!r}",
                        matching_sources,
                    )
                )
                continue
            path_match = _parse_path_line_reference(reference)
            if path_match is not None:
                path, ranges = path_match
                if path not in affected:
                    errors.append(
                        f"not_applicable {dimension} evidence {reference!r} points outside affected components"
                    )
                    continue
                try:
                    content = ""
                    for _start_line, end_line in ranges:
                        _snapshot, content = workspace.read_text(
                            path, start_line=end_line, end_line=end_line, max_bytes=256_000
                        )
                        if not content:
                            break
                except Exception as exc:
                    errors.append(
                        f"not_applicable {dimension} evidence {reference!r} is unreadable: {exc}"
                    )
                    continue
                if not content:
                    errors.append(
                        f"not_applicable {dimension} evidence {reference!r} is outside the source file"
                    )
                continue
            errors.append(
                f"not_applicable {dimension} evidence {reference!r} is not a discovered symbol, relationship, path:line, or search:<purpose>:0 probe"
            )
    return tuple(dict.fromkeys(errors))


def _critical_relationship_claims(
    claims: dict[str, Any], artifact: dict[str, Any]
) -> list[dict[str, Any]]:
    raw = claims.get("critical_relationships", [])
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("understanding.critical_relationships must be an array")
    available: dict[tuple[str, str, str], dict[str, Any]] = {}
    for field in (
        "execution_paths",
        "forward_execution_paths",
        "upstream_callers",
        "state_reads",
        "state_writes",
        "async_paths",
        "exception_paths",
        "external_effects",
        "api_paths",
        "database",
        "cache",
        "config",
        "implementations",
    ):
        value = artifact.get(field, [])
        if not isinstance(value, list):
            continue
        for item in value:
            if not isinstance(item, dict):
                continue
            key = _relationship_identity(item)
            if key is not None:
                available.setdefault(key, item)
    navigation_ambiguities = _artifact_navigation_ambiguities(artifact)
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(
                f"understanding.critical_relationships[{index}] must be an object"
            )
        key = _relationship_identity(item)
        if key is None:
            raise ValueError(
                f"understanding.critical_relationships[{index}] needs "
                "src_symbol, dst_symbol, and edge_type"
            )
        match = available.get(key)
        if match is None:
            raise ValueError(
                "understanding.critical_relationships contains a relationship "
                f"not present in current evidence: {key[0]} -[{key[2]}]-> {key[1]}"
            )
        if any(
            _navigation_ambiguity_matches(key, item)
            for item in navigation_ambiguities
        ):
            raise ValueError(
                "understanding.critical_relationships cannot select a navigation-only "
                f"ambiguity: {key[0]} -[{key[2]}]-> {key[1]}"
            )
        if key[2] not in _CRITICAL_RELATIONSHIP_TYPES:
            raise ValueError(
                "understanding.critical_relationships must select a behavioral "
                f"relationship, not {key[2]}: {key[0]} -> {key[1]}"
            )
        if key not in seen:
            seen.add(key)
            result.append(dict(match))
    return result


def _relationship_identity(value: dict[str, Any]) -> tuple[str, str, str] | None:
    source = str(value.get("src_symbol", "")).strip()
    destination = str(value.get("dst_symbol", "")).strip()
    edge_type = str(value.get("edge_type", "")).strip().upper()
    if not source or not destination or not edge_type:
        return None
    return source, destination, edge_type


def _relationship_source_witness(
    value: dict[str, Any],
) -> tuple[str, int, str] | None:
    """Return the source-location identity for one indexed relationship."""

    path = str(value.get("file_path", "")).replace("\\", "/").strip()
    line = value.get("line")
    file_hash = str(value.get("file_hash", "")).strip().lower()
    if (
        not path
        or isinstance(line, bool)
        or not isinstance(line, int)
        or line < 1
        or not re.fullmatch(r"[0-9a-f]{64}", file_hash)
    ):
        return None
    return path, line, file_hash


def _strict_relationship_metadata(
    value: dict[str, Any],
) -> tuple[str, float] | None:
    provenance = value.get("provenance")
    confidence = value.get("confidence")
    if (
        not isinstance(provenance, str)
        or not provenance.strip()
        or isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
    ):
        return None
    try:
        normalized_confidence = float(confidence)
    except (OverflowError, TypeError, ValueError):
        return None
    if not 0.0 <= normalized_confidence <= 1.0:
        return None
    return provenance.strip(), normalized_confidence


def _artifact_navigation_ambiguities(artifact: dict[str, Any]) -> list[dict[str, Any]]:
    """Return navigation-only endpoint records retained by task-slice evidence."""
    metadata = artifact.get("slice_metadata")
    if not isinstance(metadata, dict):
        evidence = artifact.get("evidence")
        metadata = evidence.get("task_slice", {}) if isinstance(evidence, dict) else {}
    records = metadata.get("navigation_ambiguities", []) if isinstance(metadata, dict) else []
    return [item for item in records if isinstance(item, dict)]


def _navigation_ambiguity_matches(
    identity: tuple[str, str, str], record: dict[str, Any]
) -> bool:
    source, destination, edge_type = identity
    expected_source = str(record.get("source", "")).strip()
    expected_endpoint = str(record.get("endpoint", "")).strip()
    expected_type = str(record.get("edge_type", "")).strip().upper()
    if expected_source and expected_source != source:
        return False
    if expected_type and expected_type != edge_type:
        return False
    if not expected_endpoint:
        return False
    return destination == expected_endpoint or destination.rsplit(".", 1)[-1] == expected_endpoint


def _same_or_unique_leaf(
    destination: str, source: str, chain: list[Any]
) -> bool:
    if destination == source:
        return True
    if "." in destination and "." in source:
        return False
    leaf = destination.rsplit(".", 1)[-1]
    matches: set[str] = set()
    for edge in chain:
        if not isinstance(edge, dict):
            continue
        candidate = str(edge.get("src_symbol", "")).strip()
        if edge.get("flow_direction") == "dst_to_src":
            candidate = str(edge.get("dst_symbol", "")).strip()
        if candidate.rsplit(".", 1)[-1] == leaf:
            matches.add(candidate)
    return len(matches) == 1 and source in matches


def _symbol_reference_resolves(reference: str, symbols: set[str]) -> bool:
    """Resolve exact symbols or one unambiguous unqualified short name."""
    normalized = reference.strip()
    if normalized in symbols:
        return True
    if not normalized or "." in normalized:
        return False
    matches = {
        symbol
        for symbol in symbols
        if symbol.rsplit(".", 1)[-1] == normalized
    }
    return len(matches) == 1


def _requires_behavioral_readback(artifact: dict[str, Any]) -> bool:
    text = " ".join(
        str(artifact.get(field, "")).casefold()
        for field in ("task", "symptom")
    )
    return _text_requires_behavioral_readback(text)


def _text_requires_behavioral_readback(text: str) -> bool:
    return any(signal.casefold() in text for signal in _BUG_SYMPTOM_SIGNALS)


def _mutation_resources(graph: dict[str, Any]) -> list[str]:
    mutation_types = {
        "INVALIDATES_CACHE", "WRITES_CACHE", "WRITES_DB", "WRITES_STATE"
    }
    resources: list[str] = []
    for field in ("external_effects", "state_writes"):
        values = graph.get(field, [])
        if not isinstance(values, list):
            continue
        for edge in values:
            if not isinstance(edge, dict):
                continue
            if str(edge.get("edge_type", "")).upper() not in mutation_types:
                continue
            resource = str(edge.get("dst_symbol", "")).strip()
            if resource:
                resources.append(resource)
    return list(dict.fromkeys(resources))


def blocking_unknowns(
    artifact: dict[str, Any], *, honor_non_blocking: bool = True
) -> tuple[str, ...]:
    """Return unresolved unknowns that must be closed before editing.

    Older persisted artifacts only have ``unknowns``. Treat those as blocking
    unless they are explicitly classified as non-blocking by the investigator.
    This keeps the default conservative while allowing irrelevant uncertainty
    to remain visible in the artifact.
    """
    raw_unknowns = (
        artifact.get("blocking_unknowns") if honor_non_blocking else artifact.get("unknowns")
    )
    if not isinstance(raw_unknowns, list):
        raw_unknowns = artifact.get("unknowns", [])
    non_blocking = (
        {
            str(item).strip()
            for item in artifact.get("non_blocking_unknowns", [])
            if str(item).strip()
        }
        if honor_non_blocking
        else set()
    )
    return tuple(
        dict.fromkeys(
            str(item).strip()
            for item in raw_unknowns
            if str(item).strip() and str(item).strip() not in non_blocking
        )
    )


def _validate_semantic_navigation_evidence(
    artifact: dict[str, Any],
    *,
    workspace: Workspace | None = None,
    require_current_evidence: bool = False,
    require_candidate_review: bool = False,
) -> list[str]:
    """Validate controller-owned semantic candidates and their next steps.

    These records are navigation hints rather than truth, but they still form
    part of the auditable exploration protocol.  A malformed or promoted hint
    must not silently become an anchor after an artifact is persisted.
    """

    blockers: list[str] = []
    raw_candidates = artifact.get("semantic_navigation_candidates", [])
    if raw_candidates is None:
        raw_candidates = []
    if not isinstance(raw_candidates, list):
        return ["semantic_navigation_candidates must be an array"]
    candidates: dict[str, dict[str, Any]] = {}
    anchors = {
        str(value).strip()
        for value in artifact.get("initial_anchors", [])
        if str(value).strip()
    }
    for index, candidate in enumerate(raw_candidates, 1):
        label = f"semantic_navigation_candidates[{index}]"
        if not isinstance(candidate, dict):
            blockers.append(f"{label} must be an object")
            continue
        qualified = str(candidate.get("qualified_name", "")).strip()
        if not qualified:
            blockers.append(f"{label} needs qualified_name")
            continue
        if qualified in anchors:
            blockers.append(f"{label} must not be promoted to initial_anchors")
        if candidate.get("candidate_only") is not True:
            blockers.append(f"{label} must be marked candidate_only")
        if candidate.get("source") != "natural_language_symbol_match":
            blockers.append(f"{label} has invalid source")
        if not str(candidate.get("file_path", "")).strip():
            blockers.append(f"{label} needs file_path")
        file_hash = str(candidate.get("file_hash", "")).strip().lower()
        if file_hash and not re.fullmatch(r"[0-9a-f]{64}", file_hash):
            blockers.append(f"{label} has an invalid file_hash")
        if require_current_evidence:
            if not file_hash:
                blockers.append(f"{label} lacks current-source file_hash")
            elif workspace is None:
                blockers.append(f"{label} cannot verify current source without a workspace")
            else:
                try:
                    current_hash = workspace.hash_file(
                        str(candidate.get("file_path", "")).replace("\\", "/")
                    )
                except Exception as exc:
                    blockers.append(f"{label} source is unavailable: {exc}")
                else:
                    if current_hash != file_hash:
                        blockers.append(f"{label} file_hash does not match current source")
        line = candidate.get("start_line")
        if isinstance(line, bool) or not isinstance(line, int) or line < 1:
            blockers.append(f"{label} needs a positive start_line")
        matched_terms = candidate.get("matched_terms")
        if (
            not isinstance(matched_terms, list)
            or not matched_terms
            or any(not str(term).strip() for term in matched_terms)
        ):
            blockers.append(f"{label} needs non-empty matched_terms")
        if qualified not in candidates:
            candidates[qualified] = candidate

    evidence = artifact.get("evidence", {})
    if isinstance(evidence, dict) and "semantic_navigation_candidates" in evidence:
        if evidence.get("semantic_navigation_candidates") != raw_candidates:
            blockers.append(
                "evidence.semantic_navigation_candidates does not match artifact candidates"
            )

    steps = artifact.get("next_exploration", [])
    if not isinstance(steps, list):
        blockers.append("next_exploration must be an array")
        return blockers
    seen_steps: set[str] = set()
    for index, step in enumerate(steps, 1):
        if not isinstance(step, dict) or step.get("candidate_only") is not True:
            continue
        label = f"next_exploration[{index}]"
        if step.get("dimension") != "entry_points" or step.get("tool") != "find_symbol":
            blockers.append(f"{label} candidate step must use entry_points/find_symbol")
            continue
        arguments = step.get("arguments")
        if not isinstance(arguments, dict):
            blockers.append(f"{label} candidate step needs arguments")
            continue
        query = str(arguments.get("query", "")).strip()
        if not query or query not in candidates:
            blockers.append(f"{label} candidate step is not bound to a candidate")
            continue
        if query in seen_steps:
            blockers.append(f"{label} duplicates a candidate investigation step")
        seen_steps.add(query)
    review = artifact.get("candidate_navigation_review")
    if require_candidate_review and candidates and review is None:
        blockers.append(
            "semantic navigation candidates require an independent candidate_navigation_review"
        )
    if review is not None:
        if not isinstance(review, list):
            blockers.append("candidate_navigation_review must be an array")
        else:
            reviewed_candidates: set[str] = set()
            for index, item in enumerate(review, 1):
                label = f"candidate_navigation_review[{index}]"
                if not isinstance(item, dict):
                    blockers.append(f"{label} must be an object")
                    continue
                qualified = str(item.get("qualified_name", "")).strip()
                if qualified not in candidates:
                    blockers.append(f"{label} is not bound to a semantic candidate")
                elif qualified in reviewed_candidates:
                    blockers.append(f"{label} duplicates a semantic candidate review")
                else:
                    reviewed_candidates.add(qualified)
                if str(item.get("status", "")).strip() not in {
                    "not_queried", "queried_unresolved", "confirmed"
                }:
                    blockers.append(f"{label} has an invalid status")
                refs = item.get("evidence_refs", [])
                if not isinstance(refs, list) or any(not str(ref).strip() for ref in refs):
                    blockers.append(f"{label} has invalid evidence_refs")
                status = str(item.get("status", "")).strip()
                if status == "queried_unresolved" and not refs:
                    blockers.append(
                        f"{label} queried_unresolved status needs evidence_refs"
                    )
                symbol_evidence = item.get("symbol_evidence")
                if status == "confirmed":
                    if not refs:
                        blockers.append(f"{label} confirmed status needs evidence_refs")
                    if not isinstance(symbol_evidence, dict):
                        blockers.append(f"{label} confirmed status needs symbol_evidence")
                    else:
                        evidence_qualified = str(
                            symbol_evidence.get("qualified_name", "")
                        ).strip()
                        if evidence_qualified != qualified:
                            blockers.append(
                                f"{label} symbol_evidence qualified_name does not match candidate"
                            )
                        candidate = candidates.get(qualified, {})
                        evidence_path = str(
                            symbol_evidence.get("file_path", "")
                        ).replace("\\", "/").strip()
                        candidate_path = str(
                            candidate.get("file_path", "")
                        ).replace("\\", "/").strip()
                        if not evidence_path or evidence_path != candidate_path:
                            blockers.append(
                                f"{label} symbol_evidence file_path does not match candidate"
                            )
                        evidence_line = symbol_evidence.get("start_line")
                        candidate_line = candidate.get("start_line")
                        if (
                            isinstance(evidence_line, bool)
                            or not isinstance(evidence_line, int)
                            or evidence_line < 1
                            or evidence_line != candidate_line
                        ):
                            blockers.append(
                                f"{label} symbol_evidence start_line does not match candidate"
                            )
                        evidence_hash = str(
                            symbol_evidence.get("file_hash", "")
                        ).strip().lower()
                        candidate_hash = str(
                            candidate.get("file_hash", "")
                        ).strip().lower()
                        if not re.fullmatch(r"[0-9a-f]{64}", evidence_hash):
                            blockers.append(
                                f"{label} symbol_evidence has an invalid file_hash"
                            )
                        if not candidate_hash or evidence_hash != candidate_hash:
                            blockers.append(
                                f"{label} symbol_evidence file_hash does not match candidate"
                            )
                        if require_current_evidence:
                            if workspace is None:
                                blockers.append(
                                    f"{label} cannot verify symbol_evidence without a workspace"
                                )
                            else:
                                try:
                                    current_hash = workspace.hash_file(evidence_path)
                                except Exception as exc:
                                    blockers.append(
                                        f"{label} symbol_evidence source is unavailable: {exc}"
                                    )
                                else:
                                    if current_hash != evidence_hash:
                                        blockers.append(
                                            f"{label} symbol_evidence file_hash does not match current source"
                                        )
            if require_candidate_review:
                missing_reviews = sorted(set(candidates) - reviewed_candidates)
                if missing_reviews:
                    blockers.append(
                        "candidate_navigation_review is missing candidates: "
                        + ", ".join(missing_reviews)
                    )
                unqueried = sorted(
                    str(item.get("qualified_name", "")).strip()
                    for item in review
                    if isinstance(item, dict)
                    and str(item.get("status", "")).strip() == "not_queried"
                )
                if unqueried:
                    blockers.append(
                        "semantic navigation candidates remain not_queried: "
                        + ", ".join(unqueried)
                    )
    return blockers


def _validate_initial_task_slice(
    artifact: dict[str, Any],
    *,
    workspace: Workspace | None,
    require_current_evidence: bool,
) -> list[str]:
    """Validate the pre-plan graph without treating it as write authority.

    The initial slice is deliberately advisory, but it is still evidence shown
    to the investigator and reviewer.  Keep its schema and source hashes
    replayable so a stale or edited candidate graph cannot silently look like
    current repository evidence.
    """
    raw = artifact.get("initial_task_slice")
    if raw is None:
        return []
    blockers: list[str] = []
    if not isinstance(raw, dict):
        return ["understanding.initial_task_slice must be an object"]
    if raw.get("protocol") != "myagent-initial-task-slice-v1":
        blockers.append("initial_task_slice has an unsupported protocol")
    status = str(raw.get("status", "")).strip()
    if status not in {"not_started", "no_anchors", "candidate"}:
        blockers.append("initial_task_slice has an invalid status")
    for field in ("anchors", "symbols", "relationships", "files"):
        if not isinstance(raw.get(field, []), list):
            blockers.append(f"initial_task_slice.{field} must be an array")
    anchors = raw.get("anchors", [])
    if isinstance(anchors, list):
        if any(not isinstance(item, str) or not item.strip() for item in anchors):
            blockers.append("initial_task_slice.anchors must contain non-empty strings")
        if len(set(anchors)) != len(anchors):
            blockers.append("initial_task_slice.anchors must be unique")
    candidate_anchors = raw.get("candidate_anchors", [])
    if candidate_anchors is None:
        candidate_anchors = []
    if not isinstance(candidate_anchors, list):
        blockers.append("initial_task_slice.candidate_anchors must be an array")
        candidate_anchors = []
    elif any(not isinstance(item, str) or not item.strip() for item in candidate_anchors):
        blockers.append("initial_task_slice.candidate_anchors must contain non-empty strings")
    if status == "candidate" and isinstance(anchors, list) and not anchors and not candidate_anchors:
        blockers.append("candidate initial_task_slice requires an exact or candidate anchor")
    if candidate_anchors and raw.get("candidate_only") is not True:
        blockers.append("initial_task_slice with candidate_anchors must be marked candidate_only")
    candidate_graph = raw.get("candidate_graph")
    if candidate_graph is not None:
        if not isinstance(candidate_graph, dict):
            blockers.append("initial_task_slice.candidate_graph must be an object")
        else:
            graph_anchors = candidate_graph.get("anchors", [])
            if not isinstance(graph_anchors, list) or set(str(item).strip() for item in graph_anchors) != set(candidate_anchors):
                blockers.append("initial_task_slice.candidate_graph anchors do not match candidate_anchors")
    symbols = raw.get("symbols", [])
    relationships = raw.get("relationships", [])
    files = raw.get("files", [])
    if isinstance(symbols, list) and len(symbols) > 240:
        blockers.append("initial_task_slice.symbols exceeds the two-page bound")
    if isinstance(relationships, list) and len(relationships) > 240:
        blockers.append("initial_task_slice.relationships exceeds the two-page bound")
    if isinstance(files, list) and any(
        not isinstance(item, str) or not item.strip() for item in files
    ):
        blockers.append("initial_task_slice.files must contain non-empty paths")

    def check_record(item: Any, label: str, *, relationship: bool) -> None:
        if not isinstance(item, dict):
            blockers.append(f"{label} must be an object")
            return
        if relationship:
            for field in ("src_symbol", "dst_symbol", "edge_type"):
                if not str(item.get(field, "")).strip():
                    blockers.append(f"{label} needs {field}")
        elif not str(item.get("qualified_name", "")).strip():
            blockers.append(f"{label} needs qualified_name")
        path = str(item.get("file_path", "")).strip()
        digest = str(item.get("file_hash", "")).strip().lower()
        if not path:
            blockers.append(f"{label} needs file_path")
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            blockers.append(f"{label} needs a 64-character file_hash")
        line = item.get("line", item.get("start_line", 0))
        if not isinstance(line, int) or line < 0:
            blockers.append(f"{label} has an invalid source line")
        if workspace is not None and require_current_evidence and path and digest:
            try:
                snapshot = workspace.snapshot(path)
            except (OSError, PolicyError) as exc:
                blockers.append(f"{label} source cannot be resolved: {exc}")
            else:
                if snapshot.sha256 != digest:
                    blockers.append(f"{label} file_hash is stale")

    if isinstance(symbols, list):
        for index, item in enumerate(symbols, 1):
            check_record(item, f"initial_task_slice.symbols[{index}]", relationship=False)
    if isinstance(relationships, list):
        for index, item in enumerate(relationships, 1):
            check_record(
                item,
                f"initial_task_slice.relationships[{index}]",
                relationship=True,
            )
    return blockers


def _exploration_probe_key(value: dict[str, Any]) -> str | None:
    """Return the canonical identity used to consume a controller probe once."""

    dimension = str(value.get("dimension", "")).strip()
    tool = str(value.get("tool", "")).strip()
    arguments = value.get("arguments")
    if not dimension or not tool or not isinstance(arguments, dict):
        return None
    return json.dumps(
        {"dimension": dimension, "tool": tool, "arguments": arguments},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _validate_exploration_hash_map(
    value: Any,
    label: str,
    blockers: list[str],
    *,
    workspace: Workspace | None,
    require_current_evidence: bool,
) -> None:
    if value is None:
        return
    if not isinstance(value, dict):
        blockers.append(f"{label} must be an object")
        return
    for raw_path, raw_hash in value.items():
        path = str(raw_path).replace("\\", "/").strip()
        digest = str(raw_hash).strip().lower()
        if not path or not re.fullmatch(r"[0-9a-f]{64}", digest):
            blockers.append(f"{label} contains an invalid path or SHA-256")
            continue
        if require_current_evidence:
            if workspace is None:
                blockers.append(f"{label} cannot be checked without a workspace")
                continue
            try:
                current = workspace.hash_file(path)
            except (OSError, PolicyError) as exc:
                blockers.append(f"{label}[{path}] source cannot be resolved: {exc}")
                continue
            if current != digest:
                blockers.append(f"{label}[{path}] SHA-256 does not match current source")


def _validate_deterministic_exploration(
    artifact: dict[str, Any],
    *,
    workspace: Workspace | None,
    require_current_evidence: bool,
) -> list[str]:
    """Audit the immutable continuation log and its pending queue.

    The controller's queue is useful only when its replay history is
    structurally trustworthy.  This check deliberately validates records rather
    than inferring whether a probe's conclusion is correct; the independent
    critic still owns that semantic decision.
    """

    blockers: list[str] = []
    history = artifact.get("deterministic_exploration")
    continuation = artifact.get("exploration_continuation")
    if history is None and continuation is None:
        return blockers
    if not isinstance(history, list):
        blockers.append("strict understanding deterministic_exploration must be an array")
        history = []
    attempted: set[str] = set()
    latest_probe_count = 0
    for history_index, record in enumerate(history, 1):
        label = f"deterministic_exploration[{history_index}]"
        if not isinstance(record, dict):
            blockers.append(f"{label} must be an object")
            continue
        if record.get("protocol") != DETERMINISTIC_EXPLORATION_PROTOCOL:
            blockers.append(f"{label} has an unsupported protocol")
        raw_max = record.get("max_probes")
        if (
            isinstance(raw_max, bool)
            or not isinstance(raw_max, int)
            or not 1 <= raw_max <= 4
        ):
            blockers.append(f"{label}.max_probes must be an integer from 1 to 4")
        probes = record.get("probes", [])
        if not isinstance(probes, list):
            blockers.append(f"{label}.probes must be an array")
            probes = []
        elif isinstance(raw_max, int) and not isinstance(raw_max, bool) and len(probes) > raw_max:
            blockers.append(f"{label}.probes exceeds max_probes")
        latest_probe_count = len(probes)
        for probe_index, probe in enumerate(probes, 1):
            probe_label = f"{label}.probes[{probe_index}]"
            if not isinstance(probe, dict):
                blockers.append(f"{probe_label} must be an object")
                continue
            tool = str(probe.get("tool", "")).strip()
            if tool not in DETERMINISTIC_EXPLORATION_TOOLS:
                blockers.append(f"{probe_label} has an unsupported tool")
            if probe.get("candidate_only") is True:
                candidate_error = candidate_navigation_step_error(probe)
                if candidate_error is not None:
                    blockers.append(f"{probe_label} is invalid candidate navigation: {candidate_error}")
                qualification = probe.get("qualification")
                if status := str(probe.get("status", "")).strip().lower():
                    if status == "completed":
                        if not isinstance(qualification, dict):
                            blockers.append(f"{probe_label} candidate navigation needs qualification metadata")
                        elif qualification.get("candidate_only") is not True:
                            blockers.append(f"{probe_label}.qualification must remain candidate_only")
                        elif qualification.get("authorization") != "none":
                            blockers.append(f"{probe_label}.qualification must have authorization=none")
                        elif str(qualification.get("query", "")).strip() != str(
                            probe.get("arguments", {}).get("query", "")
                        ).strip():
                            blockers.append(f"{probe_label}.qualification query does not match arguments")
                        elif qualification.get("exact_match") is True and qualification.get("binding_valid") is not True:
                            blockers.append(f"{probe_label}.qualification exact match lacks current symbol binding")
                        elif qualification.get("status") not in {"confirmed", "queried_unresolved"}:
                            blockers.append(f"{probe_label}.qualification has an invalid status")
            key = _exploration_probe_key(probe)
            if key is None:
                blockers.append(f"{probe_label} needs dimension, tool, and object arguments")
            elif key in attempted:
                blockers.append(f"{probe_label} duplicates an earlier attempted probe")
            else:
                attempted.add(key)
            status = str(probe.get("status", "")).strip().lower()
            if status not in {"completed", "failed"}:
                blockers.append(f"{probe_label} has an invalid status")
            evidence_ref = str(probe.get("evidence_ref", "")).strip()
            if not evidence_ref:
                blockers.append(f"{probe_label} needs evidence_ref")
            source = str(probe.get("source", "")).strip()
            if not source:
                blockers.append(f"{probe_label} needs source")
            if status == "completed":
                result = probe.get("result")
                if not isinstance(result, dict):
                    blockers.append(f"{probe_label} completed probe needs an object result")
                    continue
                _validate_exploration_hash_map(
                    result.get("file_hashes"),
                    f"{probe_label}.result.file_hashes",
                    blockers,
                    workspace=workspace,
                    require_current_evidence=require_current_evidence,
                )
                for collection_name in (
                    "files", "symbols", "references", "relationships", "tests", "dependencies"
                ):
                    collection = result.get(collection_name)
                    if not isinstance(collection, list):
                        continue
                    for item_index, item in enumerate(collection, 1):
                        if not isinstance(item, dict):
                            continue
                        if "file_hash" in item:
                            _validate_exploration_hash_map(
                                {item.get("file_path", item.get("path", "")): item.get("file_hash")},
                                f"{probe_label}.result.{collection_name}[{item_index}].file_hash",
                                blockers,
                                workspace=workspace,
                                require_current_evidence=require_current_evidence,
                            )
            elif not str(probe.get("error", "")).strip():
                blockers.append(f"{probe_label} failed probe needs an error")
        skipped = record.get("skipped_steps", [])
        if not isinstance(skipped, list):
            blockers.append(f"{label}.skipped_steps must be an array")
        else:
            for skipped_index, item in enumerate(skipped, 1):
                skipped_label = f"{label}.skipped_steps[{skipped_index}]"
                if not isinstance(item, dict):
                    blockers.append(f"{skipped_label} must be an object")
                    continue
                if str(item.get("status", "")).strip().lower() != "skipped":
                    blockers.append(f"{skipped_label} must have status=skipped")
                if not str(item.get("reason", "")).strip():
                    blockers.append(f"{skipped_label} needs a reason")

    pending = artifact.get("next_exploration", [])
    if not isinstance(pending, list):
        blockers.append("strict understanding next_exploration must be an array")
        pending = []
    pending_keys: set[str] = set()
    for pending_index, raw_step in enumerate(pending, 1):
        label = f"next_exploration[{pending_index}]"
        if not isinstance(raw_step, dict):
            blockers.append(f"{label} must be an object")
            continue
        if raw_step.get("candidate_only") is True:
            continue
        key = _exploration_probe_key(raw_step)
        if key is None:
            blockers.append(f"{label} needs dimension, tool, and object arguments")
            continue
        if key in attempted:
            blockers.append(f"{label} was already attempted and cannot remain pending")
        if key in pending_keys:
            blockers.append(f"{label} duplicates another pending probe")
        pending_keys.add(key)

    if continuation is not None:
        if not isinstance(continuation, dict):
            blockers.append("exploration_continuation must be an object")
        else:
            if continuation.get("protocol") != "myagent-exploration-continuation-v1":
                blockers.append("exploration_continuation has an unsupported protocol")
            raw_count = continuation.get("probe_count")
            if isinstance(raw_count, bool) or not isinstance(raw_count, int) or raw_count != latest_probe_count:
                blockers.append("exploration_continuation.probe_count does not match the latest history")
            raw_remaining = continuation.get("remaining_step_count")
            if isinstance(raw_remaining, bool) or not isinstance(raw_remaining, int) or raw_remaining != len(pending):
                blockers.append("exploration_continuation.remaining_step_count does not match next_exploration")
            fingerprint = str(continuation.get("index_fingerprint", "")).strip().lower()
            if not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
                blockers.append("exploration_continuation.index_fingerprint must be a SHA-256 digest")
    return blockers


def audit_understanding_artifact(
    artifact: dict[str, Any], *, allow_blocking_unknowns: bool = False,
    require_bug_root_cause: bool = False,
    require_critical_relationships: bool = False,
    require_evidence_metadata: bool = False,
    require_symptom: bool = False,
    require_behavioral_readback: bool = False,
    require_exploration_evidence: bool = False,
    require_evidence_manifest: bool = False,
    workspace: Workspace | None = None,
    require_current_evidence: bool = False,
    code_index: CodeIndex | None = None,
    require_indexed_relationships: bool = False,
    require_candidate_review: bool = False,
    allow_boundary_review: bool = False,
) -> dict[str, Any]:
    """Check internal consistency before an artifact can ground implementation.

    The audit is deliberately model-independent.  It does not decide whether a
    relationship is true in the repository; it verifies that claimed critical
    relationships, checklist completion, unknown classification, and verified
    status are consistent with the deterministic artifact already assembled.
    Strict quality profiles may additionally require every indexed relationship
    to carry bounded confidence and non-empty analyzer provenance.
    """
    blockers: list[str] = []
    warnings: list[str] = []
    if not isinstance(artifact, dict):
        return {
            "protocol": "myagent-understanding-artifact-audit-v1",
            "passed": False,
            "blockers": ["Understanding Artifact must be an object"],
            "warnings": [],
        }
    if require_indexed_relationships:
        if code_index is None:
            blockers.append(
                "strict understanding requires the current CodeIndex to verify relationship witnesses"
            )
        if workspace is None:
            blockers.append(
                "strict understanding requires a workspace to verify relationship source freshness"
            )
        else:
            # The complete relationship replay is grouped with the ordinary
            # evidence checks below so lineages are deduplicated across every
            # view of the same graph edge.
            pass
    boundary_request = build_boundary_review(artifact, workspace)
    boundary_errors = boundary_review_errors(artifact, artifact.get("critic_review"), workspace)
    boundaries_reviewed = bool(boundary_request["obligations"]) and not boundary_errors
    boundaries_pending_review = bool(
        allow_boundary_review and workspace is not None
        and boundary_request["obligations"] and not boundary_request["blockers"]
    )
    if allow_boundary_review:
        blockers.extend(boundary_request["blockers"])
    elif boundary_request["obligations"] or boundary_request["blockers"] or (
        isinstance(artifact.get("critic_review"), dict) and "boundary_review" in artifact["critic_review"]
    ):
        blockers.extend(boundary_errors)
    boundaries_admissible = boundaries_reviewed or boundaries_pending_review
    if require_symptom and not str(artifact.get("symptom", "")).strip():
        blockers.append(
            "strict understanding requires a non-empty user-visible symptom or requested behavior"
        )

    task_analysis = artifact.get("task_analysis", {})
    task_type = (
        str(task_analysis.get("task_type", "")).strip().lower()
        if isinstance(task_analysis, dict)
        else ""
    )

    array_fields = (
        "entry_points", "related_symbols", "file_nodes", "semantic_nodes", "relationships", "execution_paths",
        "forward_execution_paths", "cross_layer_paths", "behavioral_flows", "behavioral_readback_resources", "upstream_callers", "critical_relationships",
        "state_reads", "state_writes", "async_paths", "exception_paths",
        "external_effects", "api_paths", "database", "cache", "config",
        "implementations", "dependencies", "tests", "affected_components",
        "supporting_components",
        "unresolved_endpoints", "resolved_event_boundaries", "resolved_state_boundaries",
        "root_cause_hypotheses", "invariants", "unknowns",
        "blocking_unknowns", "non_blocking_unknowns", "checklist", "not_applicable",
        "reinvestigation_obligations",
        "index_diagnostics",
    )
    for field in array_fields:
        value = artifact.get(field, [])
        if not isinstance(value, list):
            blockers.append(f"understanding.{field} must be an array")

    # ``graph_coverage`` is a deterministic summary of the relationship graph,
    # not model-supplied prose.  Validate it whenever present so a hand-edited
    # artifact cannot silently downgrade graph completeness.  Older manually
    # authored fixtures predate this field; strict generated artifacts are
    # recognized by their current sqlite/runtime evidence source and require it.
    graph_coverage = artifact.get("graph_coverage")
    generated_with_current_graph = (
        isinstance(artifact.get("evidence"), dict)
        and str(artifact["evidence"].get("source", "")).strip()
        in {"sqlite-index", "runtime-evidence-and-sqlite-index"}
    )
    # Current generated artifacts carry the deterministic Task Analyzer
    # protocol.  In strict mode, require its investigation contract to remain
    # intact so a model or hand edit cannot silently remove an investigation
    # duty while leaving the checklist looking complete.  Older hand-authored
    # fixtures may omit task_analysis entirely and remain compatible.
    investigation_contract_required = bool(
        require_exploration_evidence and generated_with_current_graph
    )
    if investigation_contract_required and "task_analysis" not in artifact:
        blockers.append(
            "strict understanding generated artifacts require task_analysis"
        )
    if investigation_contract_required:
        required_dimensions = task_analysis.get("required_dimensions")
        contract = task_analysis.get("investigation_contract")
        if not isinstance(required_dimensions, (list, tuple)):
            blockers.append(
                "strict understanding task_analysis.required_dimensions must be an array"
            )
            required_dimensions = []
        if not isinstance(contract, list):
            blockers.append(
                "strict understanding task_analysis.investigation_contract must be an array"
            )
            contract = []
        expected_dimensions = [str(item).strip() for item in required_dimensions]
        actual_dimensions = [
            str(item.get("dimension", "")).strip()
            for item in contract
            if isinstance(item, dict)
        ]
        if actual_dimensions != expected_dimensions:
            blockers.append(
                "strict understanding investigation_contract dimensions do not match required_dimensions"
            )
        expected_contract = IntentRouter.investigation_contract(expected_dimensions)
        if contract != expected_contract:
            blockers.append(
                "strict understanding investigation_contract does not match the deterministic Task Analyzer contract"
            )
        for index, item in enumerate(contract, 1):
            if not isinstance(item, dict):
                blockers.append(f"investigation_contract[{index}] must be an object")
                continue
            if not str(item.get("dimension", "")).strip():
                blockers.append(f"investigation_contract[{index}] needs dimension")
            if not str(item.get("question", "")).strip():
                blockers.append(f"investigation_contract[{index}] needs question")
            evidence = item.get("evidence")
            if not isinstance(evidence, list) or not any(
                str(value).strip() for value in evidence
            ):
                blockers.append(f"investigation_contract[{index}] needs evidence")
            if not str(item.get("omission_risk", "")).strip():
                blockers.append(f"investigation_contract[{index}] needs omission_risk")
    if graph_coverage is None:
        if require_exploration_evidence and generated_with_current_graph:
            blockers.append(
                "strict understanding requires graph_coverage for generated artifacts"
            )
    elif not isinstance(graph_coverage, dict):
        blockers.append("understanding.graph_coverage must be an object")
    else:
        if graph_coverage.get("protocol") != GRAPH_COVERAGE_PROTOCOL:
            blockers.append(
                "understanding.graph_coverage has unsupported protocol"
            )
        expected_graph_coverage = build_graph_coverage_report(artifact)
        comparable_expected = {
            key: value for key, value in expected_graph_coverage.items()
            if key != "sha256"
        }
        comparable_actual = {
            key: value for key, value in graph_coverage.items()
            if key != "sha256"
        }
        if comparable_actual != comparable_expected:
            blockers.append(
                "understanding.graph_coverage does not match deterministic graph data"
            )
        expected_digest = expected_graph_coverage["sha256"]
        if graph_coverage.get("sha256") != expected_digest:
            blockers.append(
                "understanding.graph_coverage sha256 does not match deterministic graph data"
            )
        if graph_coverage.get("runtime_verified") is True:
            blockers.append(
                "understanding.graph_coverage cannot claim runtime verification"
            )

    slice_metadata = artifact.get("slice_metadata")
    if not isinstance(slice_metadata, dict):
        evidence_map = artifact.get("evidence")
        slice_metadata = (
            evidence_map.get("task_slice", {})
            if isinstance(evidence_map, dict)
            else {}
        )
    diagnostic_count = 0
    if isinstance(slice_metadata, dict):
        try:
            diagnostic_count = max(
                0, int(slice_metadata.get("index_diagnostic_count", 0) or 0)
            )
        except (TypeError, ValueError):
            diagnostic_count = 0
    if diagnostic_count and require_exploration_evidence:
        blockers.append(
            "strict understanding cannot proceed while task-slice index diagnostics remain"
        )
    index_coverage = (
        slice_metadata.get("index_coverage")
        if isinstance(slice_metadata, dict)
        else None
    )
    generated_task_slice = bool(
        isinstance(artifact.get("slice_metadata"), dict)
        or (
            isinstance(artifact.get("evidence"), dict)
            and isinstance(artifact["evidence"].get("task_slice"), dict)
        )
        or "initial_task_slice" in artifact
    )
    if (
        require_indexed_relationships
        and code_index is not None
    ):
        try:
            current_index_coverage = code_index.index_coverage()
        except (sqlite3.Error, TypeError, ValueError, OSError, PolicyError) as exc:
            current_index_coverage = None
            blockers.append(f"strict understanding cannot read current CodeIndex coverage: {exc}")
        if not isinstance(current_index_coverage, dict):
            blockers.append("strict understanding requires current CodeIndex coverage metadata")
        else:
            if current_index_coverage.get("complete") is not True:
                blockers.append(
                    "strict understanding cannot proceed while current CodeIndex coverage is incomplete"
                )
            try:
                workspace_mismatches = code_index.workspace_source_mismatches()
            except (sqlite3.Error, TypeError, ValueError, OSError, PolicyError) as exc:
                blockers.append(
                    f"strict understanding cannot compare CodeIndex with current workspace sources: {exc}"
                )
            else:
                mismatched_paths = [
                    path
                    for field in ("added", "removed", "changed", "unreadable")
                    for path in workspace_mismatches.get(field, [])
                ]
                if mismatched_paths:
                    mismatch_counts = {
                        field: len(workspace_mismatches.get(field, []))
                        for field in ("added", "removed", "changed", "unreadable")
                    }
                    blockers.append(
                        "CodeIndex is stale against the workspace "
                        f"(added={mismatch_counts['added']}, removed={mismatch_counts['removed']}, "
                        f"changed={mismatch_counts['changed']}, unreadable={mismatch_counts['unreadable']}): "
                        + ", ".join(sorted(set(mismatched_paths))[:10])
                    )
            if not isinstance(index_coverage, dict):
                blockers.append(
                    "strict understanding generated artifacts require CodeIndex coverage metadata"
                )
            else:
                current_stable_coverage = {
                    field: current_index_coverage.get(field)
                    for field in INDEX_COVERAGE_SNAPSHOT_FIELDS
                }
                artifact_stable_coverage = {
                    field: index_coverage.get(field)
                    for field in INDEX_COVERAGE_SNAPSHOT_FIELDS
                }
                if artifact_stable_coverage != current_stable_coverage:
                    blockers.append(
                        "understanding task-slice coverage does not match current CodeIndex coverage"
                    )
        fingerprint = (
            str(slice_metadata.get("index_fingerprint", "")).strip().lower()
            if isinstance(slice_metadata, dict)
            else ""
        )
        if not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
            blockers.append(
                "strict understanding generated artifacts require a CodeIndex fingerprint"
            )
        else:
            try:
                current_fingerprint = code_index.index_fingerprint()
            except (sqlite3.Error, TypeError, ValueError) as exc:
                blockers.append(f"strict understanding cannot read current CodeIndex fingerprint: {exc}")
            else:
                if fingerprint != current_fingerprint:
                    blockers.append(
                        "understanding task-slice index fingerprint does not match the current CodeIndex"
                    )
        top_level_slice = artifact.get("slice_metadata")
        evidence_payload = artifact.get("evidence")
        evidence_slice = (
            evidence_payload.get("task_slice")
            if isinstance(evidence_payload, dict)
            else None
        )
        if isinstance(top_level_slice, dict) and isinstance(evidence_slice, dict):
            for field in ("index_coverage", "index_fingerprint"):
                if top_level_slice.get(field) != evidence_slice.get(field):
                    blockers.append(
                        f"understanding slice_metadata and evidence.task_slice disagree on {field}"
                    )
    if isinstance(index_coverage, dict) and index_coverage.get("complete") is not True:
        if require_exploration_evidence:
            blockers.append(
                "strict understanding cannot proceed while index coverage is incomplete"
            )
    elif require_exploration_evidence and generated_task_slice and "index_coverage" not in slice_metadata:
        blockers.append(
            "strict understanding generated artifacts require index_coverage metadata"
        )
    artifact_diagnostics = artifact.get("index_diagnostics", [])
    evidence_diagnostics = (
        slice_metadata.get("index_diagnostics", [])
        if isinstance(slice_metadata, dict)
        else []
    )
    if require_exploration_evidence and diagnostic_count:
        if not isinstance(artifact_diagnostics, list) or len(artifact_diagnostics) != diagnostic_count:
            blockers.append(
                "understanding.index_diagnostics does not match task-slice diagnostic count"
            )
        if not isinstance(evidence_diagnostics, list) or len(evidence_diagnostics) != diagnostic_count:
            blockers.append(
                "understanding evidence.task_slice.index_diagnostics does not match its count"
            )

    blockers.extend(
        _validate_semantic_navigation_evidence(
            artifact,
            workspace=workspace,
            require_current_evidence=require_current_evidence,
            require_candidate_review=require_candidate_review,
        )
    )
    blockers.extend(
        _validate_initial_task_slice(
            artifact,
            workspace=workspace,
            require_current_evidence=require_current_evidence,
        )
    )
    if require_exploration_evidence:
        blockers.extend(
            _validate_deterministic_exploration(
                artifact,
                workspace=workspace,
                require_current_evidence=require_current_evidence,
            )
        )

    unresolved_endpoints = artifact.get("unresolved_endpoints", [])
    resolved_event_boundaries = artifact.get("resolved_event_boundaries", [])
    resolved_state_boundaries = artifact.get("resolved_state_boundaries", [])
    if not isinstance(resolved_event_boundaries, list):
        resolved_event_boundaries = []
    if not isinstance(resolved_state_boundaries, list):
        resolved_state_boundaries = []
    if isinstance(unresolved_endpoints, list):
        unresolved_event_boundaries: list[dict[str, Any]] = []
        unresolved_state_boundaries: list[dict[str, Any]] = []
        unresolved_relationship_endpoints: list[dict[str, Any]] = []
        for index, endpoint in enumerate(unresolved_endpoints, 1):
            label = f"unresolved_endpoints[{index}]"
            if not isinstance(endpoint, dict):
                blockers.append(f"{label} must be an object")
                continue
            if not str(endpoint.get("endpoint", "")).strip():
                blockers.append(f"{label} needs endpoint")
            edge_type = str(endpoint.get("edge_type", "")).strip().upper()
            if edge_type not in _UNRESOLVED_ENDPOINT_RELATIONSHIP_TYPES:
                blockers.append(f"{label} has unsupported edge_type: {edge_type or '<empty>'}")
            elif edge_type == "UNRESOLVED_EVENT":
                unresolved_event_boundaries.append(endpoint)
            elif edge_type == "UNRESOLVED_STATE":
                unresolved_state_boundaries.append(endpoint)
            else:
                unresolved_relationship_endpoints.append(endpoint)
        remaining_unresolved = [
            item for item in unresolved_event_boundaries
            if _event_boundary_identity(item) not in {
                _event_boundary_identity(value)
                for value in resolved_event_boundaries
            }
        ]
        if remaining_unresolved:
            blockers.append(
                "understanding contains unresolved event boundaries; resolve them before implementation"
            )
        remaining_state = [
            item for item in unresolved_state_boundaries
            if _state_boundary_identity(item) not in {
                _state_boundary_identity(value) for value in resolved_state_boundaries
            }
        ]
        if remaining_state:
            blockers.append(
                "understanding contains unresolved state boundaries; resolve them before implementation"
            )
        if unresolved_relationship_endpoints and not boundaries_admissible:
            blockers.append(
                "understanding contains unresolved task-slice relationship endpoints; "
                "resolve them with qualified repository symbols before implementation"
            )
        blockers.extend(
            _validate_resolved_event_boundary_evidence(
                artifact, workspace, unresolved_event_boundaries, resolved_event_boundaries
            )
        )
        blockers.extend(
            _validate_resolved_event_boundary_evidence(
                artifact, workspace, unresolved_state_boundaries, resolved_state_boundaries,
                boundary_kind="state",
            )
        )

    cross_layer_paths = artifact.get("cross_layer_paths", [])
    if isinstance(cross_layer_paths, list):
        if len(cross_layer_paths) > MAX_CROSS_LAYER_PATHS:
            blockers.append(
                "understanding.cross_layer_paths exceeds the bounded artifact limit "
                f"({MAX_CROSS_LAYER_PATHS})"
            )
        for index, candidate in enumerate(cross_layer_paths[:MAX_CROSS_LAYER_PATHS], 1):
            label = f"cross_layer_paths[{index}]"
            if not isinstance(candidate, dict):
                blockers.append(f"{label} must be an object")
                continue
            layers = candidate.get("layers")
            completeness = str(candidate.get("completeness", "")).strip()
            missing_layers = candidate.get("missing_layers")
            chain_kind = str(candidate.get("chain_kind", "")).strip()
            chain = candidate.get("relationship_chain")
            verification_requirement = str(
                candidate.get("verification_requirement", "")
            ).strip()
            if not chain_kind:
                blockers.append(f"{label} needs chain_kind")
            if not isinstance(layers, list) or len(layers) < 2:
                blockers.append(f"{label} needs an ordered layers array")
            if not isinstance(chain, list) or not chain:
                blockers.append(f"{label} needs a relationship_chain")
            elif len(chain) > MAX_CROSS_LAYER_CHAIN_LENGTH:
                blockers.append(
                    f"{label}.relationship_chain exceeds the bounded artifact limit "
                    f"({MAX_CROSS_LAYER_CHAIN_LENGTH})"
                )
            elif isinstance(layers, list) and len(layers) != len(chain) + 1:
                blockers.append(f"{label} layers must align with relationship_chain")
            if completeness not in {"complete", "partial"}:
                blockers.append(f"{label} has invalid completeness")
            if not isinstance(missing_layers, list):
                blockers.append(f"{label} needs a missing_layers array")
            elif (completeness == "complete" and missing_layers) or (
                completeness == "partial" and not missing_layers
            ):
                blockers.append(f"{label} has inconsistent completeness metadata")
            if candidate.get("static_candidate") is not True:
                blockers.append(f"{label} must be marked static_candidate")
            if candidate.get("runtime_verified") is not False:
                blockers.append(f"{label} cannot claim runtime verification")
            if candidate.get("candidate_truncated") is True:
                blockers.append(f"{label} cannot use a truncated replay candidate")
            expected_requirement = (
                "runtime_verification_required"
                if completeness == "complete"
                else "needs_manual_verification"
            )
            if verification_requirement != expected_requirement:
                blockers.append(f"{label} has inconsistent verification_requirement")
            bounded_chain = (
                isinstance(chain, list)
                and bool(chain)
                and len(chain) <= MAX_CROSS_LAYER_CHAIN_LENGTH
            )
            if (
                bounded_chain
                and "verification_target" in candidate
                and candidate.get("verification_target")
                != cross_layer_verification_target(candidate)
            ):
                blockers.append(f"{label} has invalid verification_target")

    behavioral_flows = artifact.get("behavioral_flows", [])
    if isinstance(behavioral_flows, list):
        if len(behavioral_flows) > MAX_BEHAVIORAL_FLOWS:
            blockers.append(
                "understanding.behavioral_flows exceeds the bounded artifact limit "
                f"({MAX_BEHAVIORAL_FLOWS})"
            )
        for index, flow in enumerate(behavioral_flows[:MAX_BEHAVIORAL_FLOWS], 1):
            label = f"behavioral_flows[{index}]"
            if not isinstance(flow, dict):
                blockers.append(f"{label} must be an object")
                continue
            if flow.get("flow_kind") != "write_then_readback":
                blockers.append(f"{label} has invalid flow_kind")
            if str(flow.get("effect_domain", "")) not in {"database", "cache", "state"}:
                blockers.append(f"{label} has invalid effect_domain")
            if not str(flow.get("shared_resource", "")).strip():
                blockers.append(f"{label} has no shared_resource")
            for path_name in ("action_path", "observation_path"):
                path = flow.get(path_name)
                if not isinstance(path, dict) or not path.get("relationship_chain"):
                    blockers.append(f"{label} needs {path_name}.relationship_chain")
                elif len(path.get("relationship_chain", [])) > MAX_CROSS_LAYER_CHAIN_LENGTH:
                    blockers.append(
                        f"{label}.{path_name}.relationship_chain exceeds the bounded artifact limit "
                        f"({MAX_CROSS_LAYER_CHAIN_LENGTH})"
                    )
                elif path.get("candidate_truncated") is True:
                    blockers.append(
                        f"{label}.{path_name} cannot use a truncated replay candidate"
                    )
            if flow.get("static_candidate") is not True:
                blockers.append(f"{label} must be static_candidate")
            if flow.get("runtime_verified") is not False:
                blockers.append(f"{label} cannot claim runtime verification")
            if flow.get("verification_requirement") != "end_to_end_runtime_verification_required":
                blockers.append(f"{label} has invalid verification_requirement")
            bounded_paths = all(
                isinstance(flow.get(path_name), dict)
                and isinstance(flow[path_name].get("relationship_chain"), list)
                and bool(flow[path_name].get("relationship_chain"))
                and len(flow[path_name]["relationship_chain"]) <= MAX_CROSS_LAYER_CHAIN_LENGTH
                for path_name in ("action_path", "observation_path")
            )
            if (
                bounded_paths
                and "verification_target" in flow
                and flow.get("verification_target")
                != behavioral_readback_verification_target(flow)
            ):
                blockers.append(f"{label} has invalid verification_target")

    mutation_types = {"INVALIDATES_CACHE", "WRITES_CACHE", "WRITES_DB", "WRITES_STATE"}
    has_mutation = any(
        isinstance(edge, dict)
        and str(edge.get("edge_type", "")).upper() in mutation_types
        for field in ("external_effects", "state_writes", "relationships")
        for edge in (artifact.get(field, []) if isinstance(artifact.get(field, []), list) else [])
    )
    requires_readback = _requires_behavioral_readback(artifact)
    if (
        require_behavioral_readback
        and task_type == "bugfix"
        and requires_readback
        and has_mutation
    ):
        if not isinstance(behavioral_flows, list) or not behavioral_flows:
            blockers.append(
                "strict bugfix understanding requires an indexed write-then-readback behavioral flow"
            )

    checklist = artifact.get("checklist", [])
    checklist_names: set[str] = set()
    reinvestigation_obligations = artifact.get("reinvestigation_obligations", [])
    if isinstance(reinvestigation_obligations, list) and reinvestigation_obligations:
        obligation_item = next(
            (
                item
                for item in checklist
                if isinstance(item, dict)
                and str(item.get("name", "")).strip()
                == "reinvestigation_obligations"
            ),
            None,
        )
        if obligation_item is None:
            blockers.append(
                "reinvestigation_obligations require a matching checklist item"
            )
        elif str(obligation_item.get("status", "")).strip().lower() != "covered":
            blockers.append(
                "understanding contains unresolved reinvestigation obligations"
            )
    blockers.extend(reinvestigation_evidence_errors(artifact))
    if isinstance(checklist, list):
        names: set[str] = set()
        for index, item in enumerate(checklist, 1):
            if not isinstance(item, dict):
                blockers.append(f"checklist[{index}] must be an object")
                continue
            name = str(item.get("name", "")).strip()
            if not name:
                blockers.append(f"checklist[{index}] needs a name")
            elif name in names:
                blockers.append(f"checklist item is duplicated: {name}")
            names.add(name)
            checklist_names.add(name)
            required = bool(item.get("required", False))
            status = str(item.get("status", "")).strip().lower()
            if status not in {
                "covered", "missing", "not_applicable", "not_required"
            }:
                blockers.append(f"unsupported checklist status: {name or '<unnamed>'}")
            if required and status == "not_required":
                blockers.append(
                    f"required checklist item cannot be not_required: {name or '<unnamed>'}"
                )
            if required and status != "covered":
                if name == "task_slice_bounds" and status == "missing" and boundaries_pending_review:
                    continue
                if status == "not_applicable":
                    claims_source = artifact.get("not_applicable", [])
                    claims = {
                        str(claim.get("dimension", "")).strip(): claim
                        for claim in (claims_source if isinstance(claims_source, list) else [])
                        if isinstance(claim, dict)
                    }
                    claim = claims.get(name)
                    if not claim or not str(claim.get("rationale", "")).strip() or not claim.get("evidence"):
                        blockers.append(
                            f"not_applicable checklist item lacks rationale/evidence: {name or '<unnamed>'}"
                        )
                    continue
                blockers.append(
                    f"required checklist item is not covered: {name or '<unnamed>'}"
                )
        if investigation_contract_required:
            required_dimensions = {
                str(item).strip()
                for item in task_analysis.get("required_dimensions", [])
                if str(item).strip()
            }
            missing_contract_checklist = sorted(required_dimensions - names)
            for dimension in missing_contract_checklist:
                blockers.append(
                    "strict understanding checklist is missing Task Analyzer duty: "
                    + dimension
                )
    if require_symptom:
        symptom_items = [
            item for item in checklist
            if isinstance(item, dict) and str(item.get("name", "")).strip() == "symptom"
        ] if isinstance(checklist, list) else []
        if not symptom_items:
            blockers.append("strict understanding checklist must include symptom")
        elif not any(
            bool(item.get("required")) and str(item.get("status", "")).strip().lower() == "covered"
            for item in symptom_items
        ):
            blockers.append("strict understanding symptom checklist item must be covered")

    if require_exploration_evidence:
        coverage = artifact.get("exploration_coverage", {})
        by_dimension = coverage.get("evidence_by_dimension") if isinstance(coverage, dict) else None
        if not isinstance(by_dimension, dict):
            blockers.append("strict understanding requires exploration_coverage.evidence_by_dimension")
        else:
            for item in checklist if isinstance(checklist, list) else []:
                if not isinstance(item, dict) or not item.get("required"):
                    continue
                name = str(item.get("name", "")).strip()
                status = str(item.get("status", "")).strip().lower()
                if status == "covered" and not isinstance(by_dimension.get(name), list):
                    blockers.append(f"covered checklist item lacks deterministic evidence: {name}")
                elif status == "covered" and not any(
                    isinstance(value, dict) and str(value.get("kind", "")).strip()
                    for value in by_dimension.get(name, [])
                ):
                    blockers.append(f"covered checklist item has empty deterministic evidence: {name}")
            manifest = coverage.get("evidence_manifest") if isinstance(coverage, dict) else None
            expected_manifest = _evidence_manifest(by_dimension)
            if not isinstance(manifest, dict):
                if require_evidence_manifest:
                    blockers.append("strict understanding requires exploration_coverage.evidence_manifest")
            elif (
                str(manifest.get("algorithm", "")) != expected_manifest["algorithm"]
                or str(manifest.get("sha256", "")) != expected_manifest["sha256"]
                or manifest.get("dimensions") != expected_manifest["dimensions"]
                or manifest.get("entry_count") != expected_manifest["entry_count"]
            ):
                blockers.append("exploration evidence manifest does not match evidence_by_dimension")
            blockers.extend(
                _validate_exploration_evidence_bindings(
                    artifact,
                    by_dimension,
                    workspace=workspace,
                    require_current_evidence=require_current_evidence,
                )
            )

    if require_indexed_relationships and code_index is not None and workspace is not None:
        current_relationship_hashes: dict[str, str | None] = {}
        blockers.extend(
            _validate_indexed_relationship_bindings(
                artifact, code_index, workspace, current_relationship_hashes
            )
        )
        coverage = artifact.get("exploration_coverage")
        by_dimension = (
            coverage.get("evidence_by_dimension")
            if isinstance(coverage, dict)
            else None
        )
        blockers.extend(
            _validate_exploration_relationship_witnesses(
                artifact,
                by_dimension,
                code_index,
                workspace,
                current_relationship_hashes,
            )
        )

    not_applicable = artifact.get("not_applicable", [])
    not_applicable_dimensions: set[str] = set()
    if isinstance(not_applicable, list):
        for index, claim in enumerate(not_applicable, 1):
            if not isinstance(claim, dict):
                blockers.append(f"not_applicable[{index}] must be an object")
                continue
            dimension = str(claim.get("dimension", "")).strip()
            rationale = str(claim.get("rationale", "")).strip()
            evidence = claim.get("evidence", [])
            if not dimension:
                blockers.append(f"not_applicable[{index}] needs a dimension")
                continue
            if dimension in not_applicable_dimensions:
                blockers.append(f"not_applicable contains a duplicate: {dimension}")
            not_applicable_dimensions.add(dimension)
            if dimension not in _NOT_APPLICABLE_DIMENSIONS:
                blockers.append(f"not_applicable has unsupported dimension: {dimension}")
            if dimension not in checklist_names:
                blockers.append(f"not_applicable dimension is not in checklist: {dimension}")
            if not rationale:
                blockers.append(f"not_applicable lacks rationale: {dimension}")
            if not isinstance(evidence, list) or not any(str(item).strip() for item in evidence):
                blockers.append(f"not_applicable lacks evidence: {dimension}")
    elif not_applicable is not None:
        # The generic array-field check above records the type error; keep the
        # local set empty so the consistency checks below remain deterministic.
        not_applicable = []

    if require_current_evidence:
        if workspace is None:
            blockers.append(
                "strict understanding cannot validate current NOT_APPLICABLE evidence without a workspace"
            )
        else:
            blockers.extend(
                validate_not_applicable_evidence(
                    artifact,
                    workspace,
                    require_current_evidence=True,
                )
            )

    unknown_values = {
        str(value).strip()
        for field in ("unknowns", "blocking_unknowns", "non_blocking_unknowns")
        for value in artifact.get(field, [])
        if str(value).strip()
    }
    conflicting_not_applicable = sorted(
        not_applicable_dimensions.intersection(unknown_values)
    )
    if conflicting_not_applicable:
        blockers.append(
            "not_applicable dimensions cannot remain unknown: "
            + ", ".join(conflicting_not_applicable)
        )

    for item in checklist if isinstance(checklist, list) else []:
        if (
            not isinstance(item, dict)
            or not item.get("required")
            or item.get("status") != "not_applicable"
        ):
            continue
        name = str(item.get("name", "")).strip()
        if name not in not_applicable_dimensions:
            blockers.append(
                f"not_applicable checklist item lacks a matching claim: {name or '<unnamed>'}"
            )

    unknowns = {
        str(item).strip()
        for item in artifact.get("unknowns", [])
        if str(item).strip()
    }
    blocking = {
        str(item).strip()
        for item in artifact.get("blocking_unknowns", [])
        if str(item).strip()
    }
    non_blocking = {
        str(item).strip()
        for item in artifact.get("non_blocking_unknowns", [])
        if str(item).strip()
    }
    if not blocking <= unknowns:
        blockers.append("blocking_unknowns contains an item absent from unknowns")
    if not non_blocking <= unknowns:
        blockers.append("non_blocking_unknowns contains an item absent from unknowns")
    overlap = sorted(blocking & non_blocking)
    if overlap:
        blockers.append("an unknown cannot be both blocking and non_blocking: " + "; ".join(overlap))
    effective_blocking = blocking - ({"task_slice_bounds"} if boundaries_pending_review else set())
    if effective_blocking and not allow_blocking_unknowns:
        blockers.append("change-relevant unknowns remain unresolved: " + "; ".join(sorted(effective_blocking)))

    relationship_fields = (
        "relationships", "execution_paths", "forward_execution_paths", "upstream_callers",
        "state_reads", "state_writes", "async_paths", "exception_paths",
        "external_effects", "api_paths", "database", "cache", "config",
        "implementations",
    )
    available: set[tuple[str, str, str]] = set()
    evidence_metadata_missing: list[str] = []
    evidence_metadata_invalid: list[str] = []
    symbol_metadata_missing: list[str] = []
    symbol_metadata_invalid: list[str] = []
    if require_evidence_metadata:
        for field in ("entry_points", "related_symbols", "file_nodes", "semantic_nodes"):
            records = artifact.get(field, [])
            if not isinstance(records, list):
                continue
            for index, item in enumerate(records, 1):
                if not isinstance(item, dict):
                    continue
                symbol = str(
                    item.get("qualified_name")
                    or item.get("name")
                    or item.get("file_path")
                    or "<unnamed>"
                ).strip()
                label = f"{field}[{index}:{symbol}]"
                if not str(item.get("provenance", "")).strip():
                    symbol_metadata_missing.append(f"{label} provenance")
                confidence = item.get("confidence")
                if (
                    isinstance(confidence, bool)
                    or not isinstance(confidence, (int, float))
                    or not 0.0 <= float(confidence) <= 1.0
                ):
                    symbol_metadata_invalid.append(f"{label} confidence")
    for field in relationship_fields:
        records = artifact.get(field, [])
        if not isinstance(records, list):
            continue
        for item in records:
            if not isinstance(item, dict):
                continue
            identity = _relationship_identity(item)
            if identity is not None:
                available.add(identity)
                if require_evidence_metadata:
                    provenance = str(item.get("provenance", "")).strip()
                    confidence = item.get("confidence")
                    label = f"{field}[{identity[0]} -[{identity[2]}]-> {identity[1]}]"
                    if not provenance:
                        evidence_metadata_missing.append(f"{label} provenance")
                    if (
                        isinstance(confidence, bool)
                        or not isinstance(confidence, (int, float))
                        or not 0.0 <= float(confidence) <= 1.0
                    ):
                        evidence_metadata_invalid.append(f"{label} confidence")

    if isinstance(cross_layer_paths, list):
        cross_path_identities = {
            tuple(
                _relationship_identity(edge)
                for edge in (
                    candidate.get("relationship_chain", [])
                    if isinstance(candidate.get("relationship_chain", []), list)
                    else []
                )[:MAX_CROSS_LAYER_CHAIN_LENGTH]
                if isinstance(edge, dict) and _relationship_identity(edge) is not None
            )
            for candidate in cross_layer_paths[:MAX_CROSS_LAYER_PATHS]
            if isinstance(candidate, dict)
        }
        for path_index, candidate in enumerate(
            cross_layer_paths[:MAX_CROSS_LAYER_PATHS], 1
        ):
            if not isinstance(candidate, dict):
                continue
            chain = candidate.get("relationship_chain", [])
            if not isinstance(chain, list):
                continue
            previous_destination = ""
            for edge_index, edge in enumerate(chain[:MAX_CROSS_LAYER_CHAIN_LENGTH], 1):
                label = f"cross_layer_paths[{path_index}].relationship_chain[{edge_index}]"
                if not isinstance(edge, dict):
                    blockers.append(f"{label} must be an object")
                    continue
                identity = _relationship_identity(edge)
                if identity is None or identity not in available:
                    blockers.append(f"{label} is absent from deterministic evidence")
                source = str(edge.get("src_symbol", "")).strip()
                destination = str(edge.get("dst_symbol", "")).strip()
                if edge.get("flow_direction") == "dst_to_src":
                    source, destination = destination, source
                if previous_destination and not _same_or_unique_leaf(
                    previous_destination, source, chain[:MAX_CROSS_LAYER_CHAIN_LENGTH]
                ):
                    blockers.append(f"{label} is disconnected from the previous edge")
                previous_destination = destination
    else:
        cross_path_identities = set()

    if isinstance(behavioral_flows, list):
        write_types = {"INVALIDATES_CACHE", "WRITES_CACHE", "WRITES_DB", "WRITES_STATE"}
        read_types = {"READS_CACHE", "READS_DB", "READS_STATE"}
        for flow_index, flow in enumerate(
            behavioral_flows[:MAX_BEHAVIORAL_FLOWS], 1
        ):
            if not isinstance(flow, dict):
                continue
            label = f"behavioral_flows[{flow_index}]"
            for path_name in ("action_path", "observation_path"):
                path = flow.get(path_name, {})
                chain = path.get("relationship_chain", []) if isinstance(path, dict) else []
                bounded_chain = (
                    chain[:MAX_CROSS_LAYER_CHAIN_LENGTH]
                    if isinstance(chain, list)
                    else []
                )
                identity = tuple(
                    edge_identity
                    for edge in bounded_chain
                    if isinstance(edge, dict)
                    and (edge_identity := _relationship_identity(edge)) is not None
                )
                if identity not in cross_path_identities:
                    blockers.append(f"{label}.{path_name} is absent from cross_layer_paths")
            action_effect = flow.get("action_effect", {})
            readback_effect = flow.get("readback_effect", {})
            action_identity = (
                _relationship_identity(action_effect)
                if isinstance(action_effect, dict)
                else None
            )
            readback_identity = (
                _relationship_identity(readback_effect)
                if isinstance(readback_effect, dict)
                else None
            )
            if action_identity not in available or (
                action_identity is not None and action_identity[2] not in write_types
            ):
                blockers.append(f"{label}.action_effect is not an indexed mutation")
            if readback_identity not in available or (
                readback_identity is not None and readback_identity[2] not in read_types
            ):
                blockers.append(f"{label}.readback_effect is not an indexed read")
            resource = str(flow.get("shared_resource", "")).strip().strip("'\"").casefold()
            action_resource = (
                str(action_effect.get("dst_symbol", "")).strip().strip("'\"").casefold()
                if isinstance(action_effect, dict)
                else ""
            )
            read_resource = (
                str(readback_effect.get("dst_symbol", "")).strip().strip("'\"").casefold()
                if isinstance(readback_effect, dict)
                else ""
            )
            if not resource or resource != action_resource or resource != read_resource:
                blockers.append(f"{label} does not share one indexed effect resource")

    if evidence_metadata_missing:
        blockers.append(
            "strict understanding relationships require provenance: "
            + "; ".join(evidence_metadata_missing[:20])
        )
    if evidence_metadata_invalid:
        blockers.append(
            "strict understanding relationships require confidence in [0, 1]: "
            + "; ".join(evidence_metadata_invalid[:20])
        )
    if symbol_metadata_missing:
        blockers.append(
            "strict understanding symbols require provenance: "
            + "; ".join(symbol_metadata_missing[:20])
        )
    if symbol_metadata_invalid:
        blockers.append(
            "strict understanding symbols require confidence in [0, 1]: "
            + "; ".join(symbol_metadata_invalid[:20])
        )
    critical_seen: set[tuple[str, str, str]] = set()
    navigation_ambiguities = _artifact_navigation_ambiguities(artifact)
    critical = artifact.get("critical_relationships", [])
    if isinstance(critical, list):
        for index, item in enumerate(critical, 1):
            if not isinstance(item, dict):
                blockers.append(f"critical_relationships[{index}] must be an object")
                continue
            identity = _relationship_identity(item)
            if identity is None:
                blockers.append(
                    f"critical_relationships[{index}] needs src_symbol, dst_symbol, and edge_type"
                )
                continue
            if identity in critical_seen:
                blockers.append(
                    "critical_relationships contains a duplicate: "
                    + f"{identity[0]} -[{identity[2]}]-> {identity[1]}"
                )
            critical_seen.add(identity)
            if identity not in available:
                blockers.append(
                    "critical relationship is absent from deterministic evidence: "
                    + f"{identity[0]} -[{identity[2]}]-> {identity[1]}"
                )
            if any(
                _navigation_ambiguity_matches(identity, item)
                for item in navigation_ambiguities
            ):
                blockers.append(
                    "critical relationship cannot rely on a navigation-only ambiguity: "
                    + f"{identity[0]} -[{identity[2]}]-> {identity[1]}"
                )
            if identity[2] not in _CRITICAL_RELATIONSHIP_TYPES:
                blockers.append(
                    "critical relationship is structural rather than behavioral: "
                    + f"{identity[0]} -[{identity[2]}]-> {identity[1]}"
                )

    task_analysis = artifact.get("task_analysis", {})
    task_type = (
        str(task_analysis.get("task_type", "")).strip().lower()
        if isinstance(task_analysis, dict)
        else ""
    )
    root_causes = artifact.get("root_cause_hypotheses", [])
    if require_bug_root_cause and task_type == "bugfix":
        structured_root_causes = [
            item
            for item in root_causes if isinstance(item, dict)
            and str(item.get("claim", "")).strip()
            and isinstance(item.get("evidence"), list)
            and any(str(value).strip() for value in item.get("evidence", []))
        ] if isinstance(root_causes, list) else []
        if not structured_root_causes:
            blockers.append(
                "release bugfix understanding requires an evidence-backed root cause hypothesis"
            )
    available_critical = {
        identity
        for identity in available
        if identity[2] in _CRITICAL_RELATIONSHIP_TYPES
    }
    valid_critical_seen = {
        identity
        for identity in critical_seen
        if identity in available_critical
    }
    if require_critical_relationships and available_critical and not valid_critical_seen:
        blockers.append(
            "strict understanding must select at least one behavioral critical relationship from deterministic evidence"
        )

    affected = artifact.get("affected_components", [])
    if isinstance(affected, list) and not affected:
        warnings.append("artifact has no affected_components")
    if artifact.get("exploration_complete") is not True and not boundaries_pending_review:
        blockers.append("exploration_complete must be true before implementation")
    verified = artifact.get("verified") is True
    critic_verdict = str(artifact.get("critic_verdict", "")).strip().lower()
    if verified and critic_verdict != "pass":
        blockers.append("verified=true requires critic_verdict=pass")
    return {
        "protocol": "myagent-understanding-artifact-audit-v1",
        "passed": not blockers,
        "blockers": blockers,
        "warnings": warnings,
        "stage": "read_only_review" if allow_boundary_review else "implementation",
        "implementation_ready": not blockers and not allow_boundary_review,
        "boundary_review_required_count": len(boundary_request["obligations"]),
        "critical_relationship_count": len(valid_critical_seen),
        "selected_relationship_count": len(critical_seen),
        "available_relationship_count": len(available),
        "available_critical_relationship_count": len(available_critical),
        "blocking_unknown_count": len(blocking),
        "required_checklist_items": sum(
            isinstance(item, dict) and bool(item.get("required"))
            for item in checklist
        ) if isinstance(checklist, list) else 0,
        "bug_root_cause_required": require_bug_root_cause,
        "critical_relationships_required": require_critical_relationships,
        "evidence_metadata_required": require_evidence_metadata,
        "evidence_metadata_missing_count": len(evidence_metadata_missing),
        "evidence_metadata_invalid_count": len(evidence_metadata_invalid),
        "exploration_evidence_required": require_exploration_evidence,
        "investigation_contract_required": investigation_contract_required,
        "current_evidence_required": require_current_evidence,
        "symbol_metadata_missing_count": len(symbol_metadata_missing),
        "symbol_metadata_invalid_count": len(symbol_metadata_invalid),
        "symptom_required": require_symptom,
        "behavioral_readback_required": require_behavioral_readback,
        "behavioral_readback_applicable": requires_readback and has_mutation,
        "unresolved_endpoint_count": len(unresolved_endpoints)
        if isinstance(unresolved_endpoints, list)
        else 0,
    }


def write_artifact(artifact: dict[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(artifact, ensure_ascii=False, indent=2) + "\n"
    temporary_path: Path | None = None
    try:
        # Keep the temporary file beside the destination so os.replace remains
        # atomic on Windows and POSIX filesystems alike.
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass
    return destination


def _exploration_evidence_by_dimension(
    checklist: Sequence[ChecklistItem],
    *,
    target_reads: dict[str, Any],
    graph: dict[str, Any],
    complete_relevant_searches: Sequence[dict[str, Any]],
    task: str,
    reinvestigation_obligations: Sequence[str] = (),
    reinvestigation_evidence: Sequence[dict[str, Any]] = (),
    reinvestigation_evidence_boundaries: dict[str, Sequence[str]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Map deterministic evidence to duties without accepting model prose."""

    # Search tools intentionally return a broad relationship set.  That is
    # useful for navigation, but the persisted artifact must only retain
    # edges that are present in its own deterministic slice.  In particular,
    # ``find_references`` can mix incoming callers, tests, definitions, and
    # unrelated endpoint spellings; copying that payload directly makes a
    # directional evidence view fail closed even when the valid task slice is
    # complete.  Keep the audit strict and scope search relationships here.
    artifact_relationships: set[tuple[str, str, str]] = set()
    for field in (
        "references",
        "relationships",
        "execution_paths",
        "forward_execution_paths",
        "upstream_callers",
        "state_reads",
        "state_writes",
        "async_paths",
        "exception_paths",
        "external_effects",
        "api_paths",
        "database",
        "cache",
        "config",
        "implementations",
        "dependencies",
        "tests",
    ):
        values = graph.get(field, [])
        if not isinstance(values, list):
            continue
        artifact_relationships.update(
            identity
            for value in values
            if isinstance(value, dict)
            and (identity := _relationship_identity(value)) is not None
        )
    directional_relationships = {
        "forward_execution_path": {
            identity
            for value in graph.get("forward_execution_paths", [])
            if isinstance(value, dict)
            and (identity := _relationship_identity(value)) is not None
        },
        "upstream_callers": {
            identity
            for value in graph.get("upstream_callers", [])
            if isinstance(value, dict)
            and (identity := _relationship_identity(value)) is not None
        },
    }
    purpose_dimensions = {
        "implementations": "alternative_implementations",
        "exceptions": "exception_paths",
        "async": "async_paths",
        "state": "state_reads_writes",
        "persistence": "persistence",
        "cache": "cache",
        "config": "config",
        "api": "frontend_api",
        "cross_layer_path": "cross_layer_path",
        "dependencies": "dependencies",
        "forward_execution_path": "forward_execution_path",
        "upstream_callers": "upstream_callers",
        "references": "references",
    }

    def scope_search_relationships(
        purpose: str,
        raw_relationships: object,
    ) -> tuple[list[dict[str, Any]], list[tuple[str, str, str]]]:
        if not isinstance(raw_relationships, list):
            return [], []
        dimension = purpose_dimensions.get(purpose, purpose)
        allowed_types = _EVIDENCE_RELATIONSHIP_TYPES.get(dimension)
        directional = directional_relationships.get(dimension)
        accepted: list[dict[str, Any]] = []
        rejected: list[tuple[str, str, str]] = []
        for value in raw_relationships:
            if not isinstance(value, dict):
                continue
            identity = _relationship_identity(value)
            if identity is None:
                continue
            if identity not in artifact_relationships:
                rejected.append(identity)
                continue
            if allowed_types is not None and identity[2] not in allowed_types:
                rejected.append(identity)
                continue
            if directional is not None and identity not in directional:
                rejected.append(identity)
                continue
            accepted.append(dict(value))
        return accepted, rejected

    search_by_purpose: dict[str, list[dict[str, Any]]] = {}
    search_inputs = list(complete_relevant_searches)
    for item in reinvestigation_evidence:
        if item not in search_inputs:
            search_inputs.append(item)
    for item in search_inputs:
        metadata = item.get("metadata", {})
        # One page, including a terminal page, cannot establish complete
        # coverage. Dependency searches enter this mapping only after the
        # controller has replayed their entire chain into a dependency_scan.
        if "dependency_page" in metadata:
            continue
        purpose = str(metadata.get("purpose", "")).strip()
        if not purpose:
            continue
        # A generic text search may be labeled with a semantic purpose by the
        # model, but it cannot establish a directional relationship view
        # without an explicit incoming/outgoing/both direction.  Do not
        # persist such a record as directional evidence; the controller's
        # task-slice or relationship probe must supply the missing proof.
        allowed_directions = _EVIDENCE_RELATIONSHIP_DIRECTIONS.get(purpose)
        if (
            allowed_directions is not None
            and str(metadata.get("direction", "")).strip() not in allowed_directions
        ):
            continue
        evidence = {
            "kind": "search",
            "purpose": purpose,
            "query": str(metadata.get("query", "")),
            "result_count": int(metadata.get("result_count", 0)),
        }
        if str(item.get("id", "")).strip():
            evidence["evidence_id"] = str(item["id"]).strip()
        if "direction" in metadata:
            evidence["direction"] = str(metadata.get("direction", ""))
        if "glob" in metadata:
            evidence["glob"] = metadata.get("glob")
        for key in (
            "scope_file_hashes",
            "scope_sha256",
            "scope_truncated",
            "scope_unreadable",
        ):
            if key in metadata:
                evidence[key] = metadata.get(key)
        if isinstance(metadata.get("file_hashes"), dict):
            evidence["file_hashes"] = {
                str(path).replace("\\", "/"): str(file_hash)
                for path, file_hash in metadata["file_hashes"].items()
                if str(path).strip() and str(file_hash).strip()
            }
        if purpose == "git_history":
            for key in (
                "paths", "follow_renames", "max_count", "repository_head", "commits"
            ):
                if key in metadata:
                    evidence[key] = metadata.get(key)
        if isinstance(metadata.get("dependency_scan"), dict):
            evidence["dependency_scan"] = metadata["dependency_scan"]
        if isinstance(metadata.get("match_refs"), list):
            evidence["matches"] = [
                {
                    "path": str(match.get("path", "")),
                    "line": int(match.get("line", 0) or 0),
                }
                for match in metadata["match_refs"]
                if isinstance(match, dict) and str(match.get("path", "")).strip()
            ]
        if isinstance(metadata.get("relationship_refs"), list):
            scoped_relationships, rejected_relationships = scope_search_relationships(
                purpose,
                metadata["relationship_refs"],
            )
            evidence["relationships"] = scoped_relationships
            if rejected_relationships:
                # Retain a deterministic diagnostic without treating rejected
                # edges as evidence.  This makes the root cause visible in the
                # artifact while preserving fail-closed relationship auditing.
                evidence["relationship_filter"] = {
                    "protocol": "myagent-artifact-relationship-scope-v1",
                    "input_count": len(metadata["relationship_refs"]),
                    "accepted_count": len(scoped_relationships),
                    "rejected_count": len(rejected_relationships),
                    "rejected_identities": [
                        {
                            "src_symbol": source,
                            "dst_symbol": destination,
                            "edge_type": edge_type,
                        }
                        for source, destination, edge_type in rejected_relationships[:100]
                    ],
                }
        search_by_purpose.setdefault(purpose, []).append(evidence)
    relationship_count = int(graph.get("slice_metadata", {}).get("relationship_count", 0) or 0)
    symbol_count = len(graph.get("definitions", [])) + len(graph.get("related_symbols", []))
    relationships = [
        item for item in graph.get("references", [])
        if isinstance(item, dict) and _relationship_identity(item) is not None
    ]
    relation_ref = (
        [{
            "kind": "task_slice",
            "relationship_count": relationship_count,
            "relationships": [
                {
                    "src_symbol": str(item.get("src_symbol", "")),
                    "dst_symbol": str(item.get("dst_symbol", "")),
                    "edge_type": str(item.get("edge_type", "")).upper(),
                    "file_path": str(item.get("file_path", "")),
                    "line": int(item.get("line", 0) or 0),
                    "file_hash": str(item.get("file_hash", "")),
                    "confidence": item.get("confidence"),
                    "provenance": str(item.get("provenance", "")),
                }
                for item in relationships[:500]
            ],
        }] if relationship_count else []
    )
    def scoped_relation_ref(
        source: Sequence[dict[str, Any]],
        edge_types: set[str] | None = None,
        *,
        direction: str = "both",
    ) -> list[dict[str, Any]]:
        scoped = (
            list(source)
            if edge_types is None
            else [
                item for item in source
                if str(item.get("edge_type", "")).upper() in edge_types
            ]
        )
        if not scoped:
            return []
        return [{
            "kind": "task_slice",
            "direction": direction,
            "relationship_count": len(scoped),
            "relationships": [
                {
                    "src_symbol": str(item.get("src_symbol", "")),
                    "dst_symbol": str(item.get("dst_symbol", "")),
                    "edge_type": str(item.get("edge_type", "")).upper(),
                    "file_path": str(item.get("file_path", "")),
                    "line": int(item.get("line", 0) or 0),
                    "file_hash": str(item.get("file_hash", "")),
                    "confidence": item.get("confidence"),
                    "provenance": str(item.get("provenance", "")),
                }
                for item in scoped[:500]
            ],
        }]

    forward_ref = scoped_relation_ref(
        [
            item for item in graph.get("forward_execution_paths", [])
            if isinstance(item, dict)
        ],
        _FORWARD_PATH_RELATIONSHIPS,
        direction="outgoing",
    )
    upstream_ref = scoped_relation_ref(
        [
            item for item in graph.get("upstream_callers", [])
            if isinstance(item, dict)
        ],
        _UPSTREAM_CALLER_RELATIONSHIPS,
        direction="incoming",
    )
    implementation_ref = scoped_relation_ref(relationships, {"IMPLEMENTS", "INHERITS", "OVERRIDES"})
    exception_ref = scoped_relation_ref(relationships, {"RAISES", "HANDLES"})
    async_ref = scoped_relation_ref(relationships, {"PUBLISHES", "CONSUMES", "ASYNC_CALLS"})
    state_ref = scoped_relation_ref(relationships, {"READS_STATE", "WRITES_STATE"})
    persistence_ref = scoped_relation_ref(relationships, {"READS_DB", "WRITES_DB"})
    cache_ref = scoped_relation_ref(relationships, {"READS_CACHE", "WRITES_CACHE", "INVALIDATES_CACHE"})
    config_ref = scoped_relation_ref(relationships, {"USES_CONFIG"})
    cross_layer_ref = scoped_relation_ref(relationships, {"API_CALLS", "ROUTES_TO"})
    symbol_ref = ([{
        "kind": "indexed_symbols",
        "count": symbol_count,
        "symbols": [
            {
                "qualified_name": str(item.get("qualified_name", "")),
                "file_path": str(item.get("file_path", "")),
                "start_line": int(item.get("start_line", 0) or 0),
                "end_line": int(item.get("end_line", 0) or 0),
                "file_hash": str(item.get("file_hash", "")),
            }
            for item in [*graph.get("definitions", []), *graph.get("related_symbols", [])]
            if isinstance(item, dict) and str(item.get("qualified_name", "")).strip()
        ][:500],
    }] if symbol_count else [])
    read_refs = [
        dict(item) for item in target_reads.get("refs", [])
        if isinstance(item, dict) and str(item.get("path", "")).strip()
    ]
    if not read_refs:
        read_refs = [
            {"kind": "file_read", "path": str(path)}
            for path in target_reads.get("paths", [])
            if str(path).strip()
        ]
    test_refs = search_by_purpose.get("tests", [])
    reinvestigation_refs = [
        {
            **evidence_ref,
            "purpose": "reinvestigation",
            "source_purpose": str(raw.get("metadata", {}).get("purpose", "")),
        }
        for raw in reinvestigation_evidence
        if any(
            _reinvestigation_evidence_covers(
                (obligation,), (raw,), reinvestigation_evidence_boundaries,
            )
            for obligation in reinvestigation_obligations
            if str(obligation).strip()
        )
        for evidence_ref in search_by_purpose.get(
            str(raw.get("metadata", {}).get("purpose", "")).strip(), []
        )
        if evidence_ref.get("query")
        == str(raw.get("metadata", {}).get("query", ""))
        and evidence_ref.get("evidence_id", "") == str(raw.get("id", "")).strip()
    ]
    mapping = {
        "target_files": read_refs,
        "entry_points": symbol_ref or read_refs,
        "symptom": [{"kind": "task_text", "value": task}] if task.strip() else [],
        "task_slice_bounds": relation_ref,
        "references": relation_ref + search_by_purpose.get("references", []),
        "forward_execution_path": forward_ref + search_by_purpose.get("forward_execution_path", []),
        "upstream_callers": upstream_ref + search_by_purpose.get("upstream_callers", []),
        "alternative_implementations": search_by_purpose.get("implementations", []) + implementation_ref,
        "exception_paths": search_by_purpose.get("exceptions", []) + exception_ref,
        "git_history": search_by_purpose.get("git_history", []),
        "dependencies": search_by_purpose.get("dependencies", []),
        "tests": test_refs or ([{"kind": "indexed_tests", "count": len(graph.get("tests", []))}] if graph.get("tests") else []),
        "async_paths": search_by_purpose.get("async", []) + async_ref,
        "state_reads_writes": search_by_purpose.get("state", []) + state_ref,
        "persistence": search_by_purpose.get("persistence", []) + persistence_ref,
        "cache": search_by_purpose.get("cache", []) + cache_ref,
        "config": search_by_purpose.get("config", []) + config_ref,
        "frontend_api": search_by_purpose.get("api", []) + cross_layer_ref,
        "cross_layer_path": search_by_purpose.get("cross_layer_path", []) + cross_layer_ref,
        "behavioral_readback": relation_ref,
        "reinvestigation_obligations": reinvestigation_refs,
    }
    return {
        item.name: list(mapping.get(item.name, []))
        for item in checklist
        if item.status == "covered"
    }


def _evidence_manifest(
    evidence_by_dimension: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Return a deterministic digest for the controller-owned evidence index."""
    canonical = json.dumps(
        evidence_by_dimension,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "algorithm": "sha256-canonical-json-v1",
        "sha256": hashlib.sha256(canonical).hexdigest(),
        "dimensions": sorted(str(key) for key in evidence_by_dimension),
        "entry_count": sum(
            len(value) for value in evidence_by_dimension.values() if isinstance(value, list)
        ),
    }


def _indexed_relationship_records(
    artifact: dict[str, Any],
) -> list[tuple[str, dict[str, Any]]]:
    records: list[tuple[str, dict[str, Any]]] = []
    initial_slice = artifact.get("initial_task_slice")
    if isinstance(initial_slice, dict):
        relationships = initial_slice.get("relationships", [])
        if isinstance(relationships, list):
            records.extend(
                ("initial_task_slice.relationships", item)
                for item in relationships if isinstance(item, dict)
            )
        candidate_graph = initial_slice.get("candidate_graph")
        candidate_relationships = (
            candidate_graph.get("relationships", [])
            if isinstance(candidate_graph, dict)
            else []
        )
        if isinstance(candidate_relationships, list):
            records.extend(
                ("initial_task_slice.candidate_graph.relationships", item)
                for item in candidate_relationships if isinstance(item, dict)
            )
    for field in (
        "relationships",
        "execution_paths",
        "forward_execution_paths",
        "upstream_callers",
        "state_reads",
        "state_writes",
        "async_paths",
        "exception_paths",
        "external_effects",
        "api_paths",
        "database",
        "cache",
        "config",
        "implementations",
        "critical_relationships",
        "tests",
    ):
        values = artifact.get(field, [])
        if isinstance(values, list):
            records.extend(
                (field, item) for item in values if isinstance(item, dict)
            )
    for field in ("cross_layer_paths", "behavioral_flows"):
        values = artifact.get(field, [])
        if not isinstance(values, list):
            continue
        for item in values:
            if not isinstance(item, dict):
                continue
            if field == "cross_layer_paths":
                edges = item.get("relationship_chain", [])
                if isinstance(edges, list):
                    records.extend(
                        (f"{field}.relationship_chain", edge)
                        for edge in edges if isinstance(edge, dict)
                    )
                continue
            for path_field in ("action_path", "observation_path"):
                path = item.get(path_field, {})
                edges = path.get("relationship_chain", []) if isinstance(path, dict) else []
                if isinstance(edges, list):
                    records.extend(
                        (f"{field}.{path_field}.relationship_chain", edge)
                        for edge in edges if isinstance(edge, dict)
                    )
            for effect_field in ("action_effect", "readback_effect"):
                effect = item.get(effect_field)
                if isinstance(effect, dict):
                    records.append((f"{field}.{effect_field}", effect))
    return records


def _relationship_source_freshness_blocker(
    witness: tuple[str, int, str],
    workspace: Workspace,
    current_hashes: dict[str, str | None],
    label: str,
) -> str | None:
    path, line, expected_hash = witness
    if path not in current_hashes:
        try:
            current_hashes[path] = workspace.hash_file(path)
        except Exception:
            current_hashes[path] = None
    current_hash = current_hashes[path]
    if current_hash is None:
        return f"{label} source is unavailable for current relationship evidence: {path}:{line}"
    if current_hash != expected_hash:
        return f"{label} source hash is stale for current relationship evidence: {path}:{line}"
    return None


def _validate_indexed_relationship_bindings(
    artifact: dict[str, Any],
    index: CodeIndex,
    workspace: Workspace,
    current_hashes: dict[str, str | None],
) -> list[str]:
    """Re-query the current index for every relationship claimed by an artifact."""

    blockers: list[str] = []
    seen: set[
        tuple[str, tuple[str, str, str], tuple[str, int, str], str, Any]
    ] = set()
    for field, record in _indexed_relationship_records(artifact):
        identity = _relationship_identity(record)
        witness = _relationship_source_witness(record)
        label = field
        if identity is None:
            # Non-graph hand-authored fixtures remain supported outside strict
            # generated artifacts. A strict artifact may never smuggle a
            # partially shaped relationship into an evidence-backed claim.
            if any(key in record for key in ("src_symbol", "dst_symbol", "edge_type")):
                blockers.append(f"{label} has an incomplete indexed relationship identity")
            continue
        if witness is None:
            blockers.append(
                f"{label} relationship {identity[0]} -[{identity[2]}]-> {identity[1]} "
                "lacks a valid source-location witness"
            )
            continue
        freshness_blocker = _relationship_source_freshness_blocker(
            witness, workspace, current_hashes, label
        )
        if freshness_blocker:
            blockers.append(freshness_blocker)
            continue
        metadata = _strict_relationship_metadata(record)
        if metadata is None:
            blockers.append(
                f"{label} relationship lacks valid provenance or confidence in [0, 1]"
            )
            continue
        binding = (
            field,
            identity,
            witness,
            metadata[0],
            metadata[1],
        )
        if binding in seen:
            continue
        seen.add(binding)
        try:
            indexed = index.find_relationship_records(identity)
        except Exception as exc:
            blockers.append(f"{label} cannot be rechecked against the current CodeIndex: {exc}")
            continue
        matched = any(
            _relationship_source_witness(item) == witness
            and str(item.get("edge_type", "")).strip().upper() == identity[2]
            and item.get("provenance") == metadata[0]
            and item.get("confidence") == metadata[1]
            for item in indexed
        )
        if not matched:
            blockers.append(
                f"{label} relationship {identity[0]} -[{identity[2]}]-> {identity[1]} "
                f"is absent from the current CodeIndex at {witness[0]}:{witness[1]}"
            )
    return list(dict.fromkeys(blockers))


def _validate_exploration_relationship_witnesses(
    artifact: dict[str, Any],
    evidence_by_dimension: Any,
    index: CodeIndex,
    workspace: Workspace,
    current_hashes: dict[str, str | None],
) -> list[str]:
    """Require graph evidence to bind the artifact and exact indexed witness."""

    if not isinstance(evidence_by_dimension, dict):
        return []
    blockers: list[str] = []
    artifact_witnesses: list[
        tuple[tuple[str, str, str], tuple[str, int, str], str, Any]
    ] = []
    for _field, relationship in _indexed_relationship_records(artifact):
        identity = _relationship_identity(relationship)
        witness = _relationship_source_witness(relationship)
        if identity is not None and witness is not None:
            artifact_witnesses.append((
                identity, witness,
                str(relationship.get("provenance", "")).strip(),
                relationship.get("confidence"),
            ))
    seen: set[
        tuple[str, tuple[str, str, str], tuple[str, int, str], str, Any]
    ] = set()
    for dimension, entries in evidence_by_dimension.items():
        if not isinstance(entries, list):
            continue
        for entry_number, entry in enumerate(entries, 1):
            if not isinstance(entry, dict):
                continue
            kind = str(entry.get("kind", "")).strip()
            if kind not in {"task_slice", "search"}:
                continue
            relationships = entry.get("relationships", [])
            if not isinstance(relationships, list):
                continue
            for relationship_number, relationship in enumerate(relationships, 1):
                label = (
                    f"exploration evidence {dimension!r}[{entry_number}]"
                    f" {kind}.relationships[{relationship_number}]"
                )
                if not isinstance(relationship, dict):
                    blockers.append(f"{label} must be an object")
                    continue
                identity = _relationship_identity(relationship)
                witness = _relationship_source_witness(relationship)
                if identity is None or witness is None:
                    blockers.append(
                        f"{label} lacks an exact identity, source line, and SHA-256 binding"
                    )
                    continue
                freshness_blocker = _relationship_source_freshness_blocker(
                    witness, workspace, current_hashes, label
                )
                if freshness_blocker:
                    blockers.append(freshness_blocker)
                    continue
                metadata = _strict_relationship_metadata(relationship)
                if metadata is None:
                    blockers.append(
                        f"{label} has invalid provenance or confidence in [0, 1]"
                    )
                    continue
                artifact_binding = (
                    identity,
                    witness,
                    metadata[0],
                    metadata[1],
                )
                if not any(
                    artifact_binding == item for item in artifact_witnesses
                ):
                    blockers.append(
                        f"{label} source witness is not bound to the artifact relationship"
                    )
                binding = (
                    str(dimension),
                    identity,
                    witness,
                    metadata[0],
                    metadata[1],
                )
                if binding in seen:
                    continue
                seen.add(binding)
                try:
                    indexed = index.find_relationship_records(identity)
                except Exception as exc:
                    blockers.append(f"{label} cannot be rechecked against the current CodeIndex: {exc}")
                    continue
                if not any(
                    _relationship_source_witness(item) == witness
                    and item.get("provenance") == metadata[0]
                    and item.get("confidence") == metadata[1]
                    for item in indexed
                ):
                    blockers.append(
                        f"{label} is not an exact current CodeIndex relationship witness"
                    )
    return list(dict.fromkeys(blockers))


def _validate_exploration_evidence_bindings(
    artifact: dict[str, Any],
    evidence_by_dimension: dict[str, Any],
    *,
    workspace: Workspace | None = None,
    require_current_evidence: bool = False,
) -> list[str]:
    """Ensure controller evidence references objects in this Artifact."""
    blockers: list[str] = []
    symbols = {
        str(item.get("qualified_name", "")).strip()
        for field in ("entry_points", "related_symbols")
        for item in (artifact.get(field, []) if isinstance(artifact.get(field, []), list) else [])
        if isinstance(item, dict) and str(item.get("qualified_name", "")).strip()
    }
    relationships = {
        identity
        for field in ("relationships", "execution_paths", "forward_execution_paths", "upstream_callers")
        for item in (artifact.get(field, []) if isinstance(artifact.get(field, []), list) else [])
        if isinstance(item, dict)
        and (identity := _relationship_identity(item)) is not None
    }
    directional_relationships = {
        "forward_execution_path": {
            identity
            for item in (
                artifact.get("forward_execution_paths", [])
                if isinstance(artifact.get("forward_execution_paths", []), list)
                else []
            )
            if isinstance(item, dict)
            and (identity := _relationship_identity(item)) is not None
        },
        "upstream_callers": {
            identity
            for item in (
                artifact.get("upstream_callers", [])
                if isinstance(artifact.get("upstream_callers", []), list)
                else []
            )
            if isinstance(item, dict)
            and (identity := _relationship_identity(item)) is not None
        },
    }
    # Component entries may be emitted as plain paths or as structured records
    # (for example ``{"file_path": "service.py", "role": "supporting"}``).
    # Evidence binding must normalize both forms; stringifying a structured
    # record would bind the source page to its Python-dict representation and
    # reject otherwise valid current-source evidence.
    files = {
        path
        for field in ("affected_components", "supporting_components")
        for path in _artifact_component_paths(artifact.get(field, []))
    }
    semantic_candidates = {
        str(item.get("qualified_name", "")).strip(): item
        for item in (
            artifact.get("semantic_navigation_candidates", [])
            if isinstance(artifact.get("semantic_navigation_candidates", []), list)
            else []
        )
        if isinstance(item, dict) and str(item.get("qualified_name", "")).strip()
    }
    evidence = artifact.get("evidence", {})
    if isinstance(evidence, dict):
        files.update(_artifact_component_paths(evidence.get("target_reads", [])))
    for dimension, entries in evidence_by_dimension.items():
        label = f"exploration evidence {dimension!r}"
        if not isinstance(entries, list):
            blockers.append(f"{label} must be an array")
            continue
        for index, entry in enumerate(entries, 1):
            prefix = f"{label}[{index}]"
            if not isinstance(entry, dict):
                blockers.append(f"{prefix} must be an object")
                continue
            kind = str(entry.get("kind", "")).strip()
            if kind == "task_text":
                value = str(entry.get("value", "")).strip()
                expected_task = str(artifact.get("task", "")).strip() or str(artifact.get("symptom", "")).strip()
                if not value or value != expected_task:
                    blockers.append(f"{prefix} task_text is not bound to artifact.task")
            elif kind == "file_read":
                path = str(entry.get("path", "")).replace("\\", "/").strip()
                if not path or path not in files:
                    blockers.append(f"{prefix} file_read path is not in current artifact files")
                file_hash = str(entry.get("file_hash", "")).strip()
                if file_hash and not re.fullmatch(r"[0-9a-fA-F]{64}", file_hash):
                    blockers.append(f"{prefix} file_read has an invalid SHA-256")
                if require_current_evidence:
                    if workspace is None:
                        blockers.append(f"{prefix} cannot verify current source without a workspace")
                    elif not file_hash:
                        blockers.append(f"{prefix} file_read is missing current-source SHA-256")
                    else:
                        try:
                            current_hash = workspace.hash_file(path)
                        except Exception as exc:
                            blockers.append(f"{prefix} file_read source is unavailable: {exc}")
                        else:
                            if current_hash != file_hash.lower():
                                blockers.append(f"{prefix} file_read SHA-256 does not match current source")
                if entry.get("complete") is False:
                    blockers.append(f"{prefix} file_read is not complete")
            elif kind == "indexed_symbols":
                raw_symbols = entry.get("symbols", [])
                if not isinstance(raw_symbols, list) or not raw_symbols:
                    blockers.append(f"{prefix} indexed_symbols has no symbol identities")
                    continue
                for symbol in raw_symbols:
                    if not isinstance(symbol, dict) or str(symbol.get("qualified_name", "")).strip() not in symbols:
                        blockers.append(f"{prefix} references a symbol outside the current artifact")
                        break
                    if require_current_evidence:
                        symbol_path = str(symbol.get("file_path", "")).replace("\\", "/").strip()
                        symbol_hash = str(symbol.get("file_hash", "")).strip().lower()
                        if not symbol_path or not re.fullmatch(r"[0-9a-f]{64}", symbol_hash):
                            blockers.append(f"{prefix} symbol lacks current-source location/hash")
                            break
                        try:
                            current_hash = workspace.hash_file(symbol_path) if workspace else None
                        except Exception as exc:
                            blockers.append(f"{prefix} symbol source is unavailable: {exc}")
                            break
                        if current_hash != symbol_hash:
                            blockers.append(f"{prefix} symbol SHA-256 does not match current source")
                            break
            elif kind == "candidate_symbols":
                if entry.get("candidate_only") is not True:
                    blockers.append(f"{prefix} candidate_symbols must remain candidate_only")
                qualification = entry.get("qualification")
                if not isinstance(qualification, dict):
                    blockers.append(f"{prefix} candidate_symbols needs qualification metadata")
                else:
                    query = str(qualification.get("query", "")).strip()
                    candidate = semantic_candidates.get(query)
                    if candidate is None:
                        blockers.append(
                            f"{prefix}.qualification query is not bound to a semantic candidate"
                        )
                    if qualification.get("candidate_only") is not True:
                        blockers.append(f"{prefix}.qualification must remain candidate_only")
                    if qualification.get("authorization") != "none":
                        blockers.append(f"{prefix}.qualification must have authorization=none")
                    if qualification.get("status") != "confirmed":
                        blockers.append(f"{prefix}.qualification evidence must be confirmed")
                    if qualification.get("binding_valid") is not True:
                        blockers.append(f"{prefix}.qualification must bind an exact current symbol")
                raw_symbols = entry.get("symbols", [])
                if not isinstance(raw_symbols, list) or not raw_symbols:
                    blockers.append(f"{prefix} candidate_symbols has no symbol identities")
                    continue
                for symbol in raw_symbols:
                    if not isinstance(symbol, dict):
                        blockers.append(f"{prefix} candidate_symbols contains an invalid symbol")
                        break
                    qualified = str(symbol.get("qualified_name", "")).strip()
                    if not qualified:
                        blockers.append(f"{prefix} candidate symbol needs qualified_name")
                        break
                    if not isinstance(qualification, dict) or qualified != str(
                        qualification.get("query", "")
                    ).strip():
                        blockers.append(
                            f"{prefix} candidate symbol is not the exact queried symbol"
                        )
                        break
                    symbol_path = str(symbol.get("file_path", "")).replace("\\", "/").strip()
                    symbol_hash = str(symbol.get("file_hash", "")).strip().lower()
                    if not symbol_path or not re.fullmatch(r"[0-9a-f]{64}", symbol_hash):
                        blockers.append(f"{prefix} candidate symbol lacks current-source location/hash")
                        break
                    if require_current_evidence:
                        try:
                            current_hash = workspace.hash_file(symbol_path) if workspace else None
                        except Exception as exc:
                            blockers.append(f"{prefix} candidate symbol source is unavailable: {exc}")
                            break
                        if current_hash != symbol_hash:
                            blockers.append(f"{prefix} candidate symbol SHA-256 does not match current source")
                            break
                    candidate = semantic_candidates.get(
                        str(qualification.get("query", "")).strip()
                    ) if isinstance(qualification, dict) else None
                    if isinstance(candidate, dict):
                        candidate_path = str(candidate.get("file_path", "")).replace(
                            "\\", "/"
                        ).strip()
                        candidate_hash = str(candidate.get("file_hash", "")).strip().lower()
                        if (
                            candidate_path != symbol_path
                            or candidate.get("start_line") != symbol.get("start_line")
                            or candidate_hash != symbol_hash
                        ):
                            blockers.append(
                                f"{prefix} candidate symbol does not match the semantic candidate binding"
                            )
                            break
            elif kind == "task_slice":
                allowed_directions = _EVIDENCE_RELATIONSHIP_DIRECTIONS.get(dimension)
                if allowed_directions is not None and str(entry.get("direction", "")).strip() not in allowed_directions:
                    blockers.append(f"{prefix} task_slice direction does not prove {dimension}")
                raw_relationships = entry.get("relationships", [])
                if not isinstance(raw_relationships, list) or not raw_relationships:
                    blockers.append(f"{prefix} task_slice has no relationship identities")
                    continue
                allowed_types = _EVIDENCE_RELATIONSHIP_TYPES.get(dimension)
                for relationship in raw_relationships:
                    identity = (
                        _relationship_identity(relationship)
                        if isinstance(relationship, dict)
                        else None
                    )
                    if identity is None or identity not in relationships:
                        blockers.append(f"{prefix} references a relationship outside the current artifact")
                        break
                    if allowed_types is not None and identity[2] not in allowed_types:
                        blockers.append(
                            f"{prefix} relationship type {identity[2]} does not prove {dimension}"
                        )
                        break
                    if (
                        dimension in directional_relationships
                        and identity not in directional_relationships[dimension]
                    ):
                        blockers.append(
                            f"{prefix} relationship is outside artifact {dimension} view"
                        )
                        break
                    if require_current_evidence:
                        relationship_path = str(relationship.get("file_path", "")).replace("\\", "/").strip()
                        relationship_hash = str(relationship.get("file_hash", "")).strip().lower()
                        if not relationship_path or not re.fullmatch(r"[0-9a-f]{64}", relationship_hash):
                            blockers.append(f"{prefix} relationship lacks current-source location/hash")
                            break
                        try:
                            current_hash = workspace.hash_file(relationship_path) if workspace else None
                        except Exception as exc:
                            blockers.append(f"{prefix} relationship source is unavailable: {exc}")
                            break
                        if current_hash != relationship_hash:
                            blockers.append(f"{prefix} relationship SHA-256 does not match current source")
                            break
            elif kind == "search":
                if not str(entry.get("purpose", "")).strip() or not str(entry.get("query", "")).strip():
                    blockers.append(f"{prefix} search needs purpose and query")
                expected_purpose = _EVIDENCE_SEARCH_PURPOSES.get(dimension, dimension)
                if str(entry.get("purpose", "")).strip() != expected_purpose:
                    blockers.append(f"{prefix} search purpose does not prove {dimension}")
                allowed_directions = _EVIDENCE_RELATIONSHIP_DIRECTIONS.get(dimension)
                if allowed_directions is not None and str(entry.get("direction", "")).strip() not in allowed_directions:
                    blockers.append(f"{prefix} search direction does not prove {dimension}")
                result_count = entry.get("result_count", 0)
                if not isinstance(result_count, int) or isinstance(result_count, bool) or result_count < 0:
                    blockers.append(f"{prefix} search has an invalid result_count")
                if str(entry.get("purpose", "")).strip() == "git_history":
                    _validate_git_history_evidence(
                        entry,
                        prefix,
                        blockers,
                        workspace=workspace,
                        require_current_evidence=require_current_evidence,
                    )
                if "dependency_scan" in entry:
                    scan = entry.get("dependency_scan")
                    try:
                        path = str(entry.get("query", ""))
                        file_hash = entry.get("file_hashes", {}).get(path, "")
                        combined = combine_dependency_pages(
                            scan["pages"], path=path, file_hash=file_hash,
                            derivation=CODE_INDEX_DERIVATION_VERSION,
                        )
                        valid = (
                            scan.get("protocol") == "myagent-dependency-scan-v1"
                            and scan.get("derivation_version") == CODE_INDEX_DERIVATION_VERSION
                            and combined is not None and combined["complete"]
                            and combined["snapshot_sha256"] == scan.get("snapshot_sha256")
                            and len(combined["relationship_refs"]) == result_count
                            and (
                                not require_current_evidence or workspace is None
                                or workspace.hash_file(path) == file_hash
                            )
                        )
                    except (KeyError, TypeError, ValueError, AttributeError, PolicyError, OSError):
                        valid = False
                    if not valid:
                        blockers.append(f"{prefix} dependency scan has an incomplete or invalid page chain")
                matches = entry.get("matches")
                file_hashes = entry.get("file_hashes", {})
                if file_hashes is not None and not isinstance(file_hashes, dict):
                    blockers.append(f"{prefix} search file_hashes must be an object")
                    file_hashes = {}
                if require_current_evidence and result_count > 0:
                    if not file_hashes:
                        blockers.append(f"{prefix} search is missing current-source file hashes")
                    elif workspace is not None:
                        match_paths = {
                            str(match.get("path", "")).replace("\\", "/").strip()
                            for match in (matches if isinstance(matches, list) else [])
                            if isinstance(match, dict) and str(match.get("path", "")).strip()
                        }
                        missing_match_hashes = sorted(
                            path for path in match_paths if path not in file_hashes
                        )
                        if missing_match_hashes:
                            blockers.append(
                                f"{prefix} search is missing hashes for matched files: "
                                + ", ".join(missing_match_hashes[:5])
                            )
                        for path, expected_hash in file_hashes.items():
                            normalized_path = str(path).replace("\\", "/").strip()
                            normalized_hash = str(expected_hash).strip().lower()
                            if not normalized_path or not re.fullmatch(r"[0-9a-f]{64}", normalized_hash):
                                blockers.append(f"{prefix} search contains an invalid file hash")
                                continue
                            try:
                                current_hash = workspace.hash_file(normalized_path)
                            except Exception as exc:
                                blockers.append(f"{prefix} search source is unavailable: {exc}")
                                continue
                            if current_hash != normalized_hash:
                                blockers.append(f"{prefix} search SHA-256 does not match current source")
                if matches is not None:
                    if not isinstance(matches, list):
                        blockers.append(f"{prefix} search matches must be an array")
                    else:
                        for match in matches:
                            line = match.get("line", 0) if isinstance(match, dict) else 0
                            if (
                                not isinstance(match, dict)
                                or not str(match.get("path", "")).strip()
                                or isinstance(line, bool)
                                or not isinstance(line, int)
                                or line < 1
                            ):
                                blockers.append(f"{prefix} search contains an unlocatable match")
                                break
                raw_relationships = entry.get("relationships")
                if raw_relationships is not None and isinstance(raw_relationships, list):
                    if any(
                        not isinstance(item, dict)
                        or _relationship_identity(item) not in relationships
                        for item in raw_relationships
                    ):
                        blockers.append(f"{prefix} search references a relationship outside the current artifact")
                    allowed_types = _EVIDENCE_RELATIONSHIP_TYPES.get(dimension)
                    if allowed_types is not None and any(
                        isinstance(item, dict)
                        and (identity := _relationship_identity(item)) is not None
                        and identity[2] not in allowed_types
                        for item in raw_relationships
                    ):
                        blockers.append(f"{prefix} search relationship type does not prove {dimension}")
                    directional = directional_relationships.get(dimension)
                    if directional is not None and any(
                        isinstance(item, dict)
                        and (identity := _relationship_identity(item)) is not None
                        and identity not in directional
                        for item in raw_relationships
                    ):
                        blockers.append(
                            f"{prefix} search relationship is outside artifact {dimension} view"
                        )
            elif kind == "indexed_tests":
                count = entry.get("count", 0)
                if not isinstance(count, int) or isinstance(count, bool) or count < 1:
                    blockers.append(f"{prefix} indexed_tests has no positive count")
            else:
                blockers.append(f"{prefix} has unsupported evidence kind: {kind or '<empty>'}")
    return list(dict.fromkeys(blockers))


def _existing_plan_source_paths(plan: Plan, workspace: Workspace) -> set[str]:
    """Return existing, in-workspace source files named by the proposed plan."""
    paths: set[str] = set()
    for change in plan.intended_changes:
        try:
            relative_path, absolute_path = workspace.resolve(change.path)
        except PolicyError:
            continue
        if absolute_path.is_file():
            paths.add(relative_path)
    return paths


def _target_relevant_ranges(
    plan: Plan, graph: dict[str, Any] | None,
) -> dict[str, list[tuple[int, int]]]:
    """Project a task graph onto bounded source ranges in planned files.

    Understanding needs enough current source to inspect the causal slice, not
    an entire generated or vendored file.  This helper deliberately uses only
    controller-owned indexed coordinates.  It is never used by the edit
    permit, whose full-file read requirement remains unchanged.
    """
    if not isinstance(graph, dict):
        return {}
    planned = {
        str(change.path).replace("\\", "/").strip()
        for change in plan.intended_changes
        if str(change.path).strip()
    }
    ranges: dict[str, list[tuple[int, int]]] = {path: [] for path in planned}

    def add(path: Any, first: Any, last: Any, padding: int = 0) -> None:
        normalized = str(path).replace("\\", "/").strip()
        if normalized not in ranges:
            return
        if type(first) is not int or type(last) is not int or first < 1 or last < first:
            return
        ranges[normalized].append((max(1, first - padding), last + padding))

    for field in ("definitions", "related_symbols", "entry_points"):
        items = graph.get(field, [])
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, dict):
                add(item.get("file_path"), item.get("start_line"), item.get("end_line"), 12)
    for field in (
        "references", "relationships", "forward_execution_paths", "upstream_callers",
        "critical_relationships", "state_reads", "state_writes", "external_effects",
        "api_paths", "implementations", "exception_paths", "async_paths",
    ):
        items = graph.get(field, [])
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, dict):
                line = item.get("line")
                add(item.get("file_path"), line, line, 10)

    result: dict[str, list[tuple[int, int]]] = {}
    for path, raw in ranges.items():
        if not raw:
            continue
        merged: list[list[int]] = []
        for first, last in sorted(raw):
            if not merged or first > merged[-1][1] + 1:
                merged.append([first, last])
            else:
                merged[-1][1] = max(merged[-1][1], last)
        result[path] = [(first, last) for first, last in merged]
    return result


def _read_evidence_ranges(
    reads: Sequence[dict[str, Any]], total_lines: int,
) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for item in reads:
        metadata = item.get("metadata", {})
        if not isinstance(metadata, dict) or metadata.get("response_truncated") is True:
            continue
        first, last, total = (
            metadata.get("start_line"),
            metadata.get("end_line"),
            metadata.get("total_lines"),
        )
        if metadata.get("complete") is True:
            ranges.append((1, total_lines))
            continue
        if (
            type(first) is int and type(last) is int and type(total) is int
            and total == total_lines and 1 <= first <= last <= total_lines
        ):
            ranges.append((first, last))
    return _merge_line_ranges(ranges)


def _merge_line_ranges(ranges: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[list[int]] = []
    for first, last in sorted(ranges):
        if last < first:
            continue
        if not merged or first > merged[-1][1] + 1:
            merged.append([first, last])
        else:
            merged[-1][1] = max(merged[-1][1], last)
    return [(first, last) for first, last in merged]


def _ranges_cover_ranges(
    available: Sequence[tuple[int, int]], required: Sequence[tuple[int, int]],
) -> bool:
    available = _merge_line_ranges(available)
    return all(
        any(first <= required_first and last >= required_last for first, last in available)
        for required_first, required_last in required
    )


def _missing_line_ranges(
    required: Sequence[tuple[int, int]], available: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    available = _merge_line_ranges(available)
    missing: list[tuple[int, int]] = []
    for required_first, required_last in required:
        cursor = required_first
        for available_first, available_last in available:
            if available_last < cursor:
                continue
            if available_first > required_last:
                break
            if available_first > cursor:
                missing.append((cursor, min(required_last, available_first - 1)))
            cursor = max(cursor, available_last + 1)
            if cursor > required_last:
                break
        if cursor <= required_last:
            missing.append((cursor, required_last))
    return _merge_line_ranges(missing)


def _dependency_probe_progress(
    searches: Sequence[dict[str, Any]], workspace: Workspace, index: CodeIndex | None,
) -> dict[str, Any]:
    """Replay current pages and expose either a next page or a complete scan."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    continuations: dict[str, str] = {}
    complete_searches: list[dict[str, Any]] = []
    for item in searches:
        metadata = item.get("metadata", {})
        if not isinstance(metadata, dict):
            continue
        if metadata.get("purpose") == "dependencies" and "dependency_page" in metadata:
            path = metadata.get("query")
            if isinstance(path, str):
                grouped.setdefault(path, []).append(metadata)
    if index is None:
        return {"continuations": continuations, "complete_searches": complete_searches}
    for path, pages in grouped.items():
        try:
            relative, _absolute = workspace.require_readable(path)
            file_hash = workspace.hash_file(relative)
            first = index.dependency_page(relative)
        except (PolicyError, OSError, ValueError):
            continue
        if not file_hash or relative != path:
            continue
        snapshot = first["dependency_page"]["snapshot_sha256"]
        total = first["dependency_page"]["total_count"]
        current_refs = index.find_dependencies(relative, limit=total)
        replayed_pages = []
        for metadata in pages:
            page = metadata.get("dependency_page")
            if not isinstance(page, dict) or page.get("snapshot_sha256") != snapshot:
                continue
            offset, count = page.get("offset"), page.get("returned_count")
            refs = metadata.get("relationship_refs")
            if (
                type(offset) is not int or type(count) is not int
                or offset < 0 or count < 0 or page.get("total_count") != total
                or not isinstance(refs, list) or any(not isinstance(ref, dict) for ref in refs)
            ):
                continue
            if [
                {key: ref.get(key) for key in DEPENDENCY_REF_KEYS} for ref in refs
            ] != [
                {key: ref.get(key) for key in DEPENDENCY_REF_KEYS}
                for ref in current_refs[offset:offset + count]
            ]:
                continue
            replayed_pages.append(metadata)
        combined = combine_dependency_pages(
            replayed_pages, path=path, file_hash=file_hash, derivation=CODE_INDEX_DERIVATION_VERSION,
        )
        if combined is None:
            continue
        if not combined["complete"]:
            continuations[path] = combined["continuation_token"]
            continue
        # Preserve the individual page proofs in the coverage manifest. The
        # synthesized complete search is controller-owned and replayable;
        # a last-page result alone never becomes a coverage claim.
        proof_keys = (
            "purpose", "query", "file_hashes", "result_count", "truncated",
            "dependency_page", "continuation_token", "relationship_refs", "index_diagnostics",
            "scope_truncated", "scope_unreadable",
        )
        complete_searches.append({
            "kind": EvidenceKind.SEARCH.value,
            "metadata": {
                "purpose": "dependencies", "query": path,
                "file_hashes": {path: file_hash}, "truncated": False,
                "result_count": len(combined["relationship_refs"]),
                "dependency_scan": {
                    "protocol": "myagent-dependency-scan-v1",
                    "snapshot_sha256": snapshot,
                    "derivation_version": CODE_INDEX_DERIVATION_VERSION,
                    "pages": [{key: page[key] for key in proof_keys if key in page}
                              for page in combined["pages"]],
                },
            },
        })
    return {"continuations": continuations, "complete_searches": complete_searches}


def _covered_dependency_probe_paths(
    searches: Sequence[dict[str, Any]], workspace: Workspace
) -> set[str]:
    """Accept dependency probes only when they bind one current target file."""
    covered: set[str] = set()
    for item in searches:
        metadata = item.get("metadata", {})
        if (
            metadata.get("purpose") != "dependencies"
            or metadata.get("truncated") is True
            or "dependency_page" in metadata
        ):
            continue
        query = metadata.get("query")
        file_hashes = metadata.get("file_hashes")
        if not isinstance(query, str) or not isinstance(file_hashes, dict):
            continue
        try:
            relative_path, _absolute_path = workspace.require_readable(query)
            current_hash = workspace.hash_file(relative_path)
        except PolicyError:
            continue
        if current_hash and file_hashes.get(relative_path) == current_hash:
            covered.add(relative_path)
    return covered


def _covered_history_probe_paths(
    searches: Sequence[dict[str, Any]], workspace: Workspace
) -> set[str]:
    """Accept only bounded history probes replayable against the current repo."""
    covered: set[str] = set()
    for item in searches:
        metadata = item.get("metadata", {})
        raw_paths = metadata.get("paths")
        file_hashes = metadata.get("file_hashes")
        if (
            metadata.get("purpose") != "git_history"
            or metadata.get("truncated") is True
            or not isinstance(raw_paths, list)
            or not raw_paths
            or len(raw_paths) > 8
            or not isinstance(file_hashes, dict)
        ):
            continue
        normalized_paths: list[str] = []
        current_hashes_match = True
        try:
            for raw_path in raw_paths:
                if not isinstance(raw_path, str) or not raw_path.strip():
                    current_hashes_match = False
                    break
                relative_path, _absolute_path = workspace.require_readable(raw_path)
                current_hash = workspace.hash_file(relative_path)
                if (
                    not current_hash
                    or file_hashes.get(relative_path) != current_hash
                    or relative_path in normalized_paths
                ):
                    current_hashes_match = False
                    break
                normalized_paths.append(relative_path)
        except PolicyError:
            current_hashes_match = False
        if not current_hashes_match or len(normalized_paths) != len(raw_paths):
            continue
        blockers: list[str] = []
        _validate_git_history_evidence(
            metadata,
            "exploration git history",
            blockers,
            workspace=workspace,
            require_current_evidence=True,
        )
        if not blockers:
            covered.update(normalized_paths)
    return covered


def _purpose_for_dimension(dimension: str) -> str:
    return {
        "alternative_implementations": "implementations",
        "exception_paths": "exceptions",
        "async_paths": "async",
        "state_reads_writes": "state",
        "frontend_api": "api",
        "cross_layer_path": "cross_layer_path",
    }.get(dimension, dimension)


def _is_cross_layer_zero_probe(metadata: dict[str, Any]) -> bool:
    """Return whether metadata came from an actual runtime-flow task slice.

    The ``cross_layer_path`` duty is a relationship-graph obligation.  A
    normal text search carrying the same purpose is useful navigation but
    cannot prove that the bounded API/route slice was inspected.  ToolBroker
    records the runtime-flow flag, zero relationship count, and an explicit
    relationship-ref list for the dedicated task-slice evidence.
    """

    if metadata.get("follow_runtime_flows") is not True:
        return False
    try:
        relationship_count = int(metadata.get("relationship_count", -1))
    except (TypeError, ValueError):
        return False
    return relationship_count == 0 and isinstance(
        metadata.get("relationship_refs"), list
    )


def not_applicable_probe_candidates(
    evidence: Sequence[dict[str, Any]],
    dimensions: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Expose strict, copyable NOT_APPLICABLE candidates from zero-result probes.

    A zero-result search is still only an observation. This helper never marks
    a checklist item resolved; it gives the investigator the exact evidence
    identity required to make an explicit, reviewable claim. Only complete,
    relevant searches qualify, and the latest query for each purpose wins.
    """
    allowed = {
        str(item).strip()
        for item in dimensions
        if str(item).strip() in _NOT_APPLICABLE_DIMENSIONS
    }
    candidates: dict[str, dict[str, Any]] = {}
    for item in evidence:
        if not isinstance(item, dict) or item.get("kind") != EvidenceKind.SEARCH.value:
            continue
        metadata = item.get("metadata", {})
        if not isinstance(metadata, dict):
            continue
        purpose = str(metadata.get("purpose", "")).strip()
        dimension = next(
            (
                name for name in (allowed or _NOT_APPLICABLE_DIMENSIONS)
                if _purpose_for_dimension(name) == purpose
            ),
            None,
        )
        if dimension is None:
            continue
        try:
            result_count = int(metadata.get("result_count", -1))
        except (TypeError, ValueError):
            continue
        if (
            result_count != 0
            or metadata.get("truncated") is True
            or metadata.get("scope_unreadable")
            or metadata.get("scope_truncated") is True
        ):
            continue
        if dimension == "cross_layer_path" and not _is_cross_layer_zero_probe(metadata):
            # A generic search with a cross-layer label is not the bounded
            # relationship probe required to establish NOT_APPLICABLE.
            continue
        candidates[dimension] = {
            "dimension": dimension,
            "purpose": purpose,
            "query": str(metadata.get("query", "")),
            "evidence": [f"search:{purpose}:0"],
            "evidence_id": str(item.get("id", "")),
            "scope_complete": bool(
                isinstance(metadata.get("scope_file_hashes"), dict)
                and str(metadata.get("scope_sha256", "")).strip()
                and not metadata.get("scope_unreadable")
                and metadata.get("scope_truncated") is not True
            ),
            "scope_sha256": str(metadata.get("scope_sha256", "")).strip(),
            "status": "candidate_only",
        }
    return [candidates[key] for key in sorted(candidates)]


def _validate_git_history_evidence(
    entry: dict[str, Any],
    prefix: str,
    blockers: list[str],
    *,
    workspace: Workspace | None,
    require_current_evidence: bool,
) -> None:
    """Re-run a bounded history probe before strict evidence is trusted.

    File hashes alone are insufficient for history evidence: a repository can
    keep the same working tree while its refs are rewritten.  Strict audits
    therefore bind the recorded commits to the current HEAD and exact query.
    Older diagnostic artifacts may omit this metadata and remain readable.
    """
    if not require_current_evidence:
        return
    if workspace is None:
        blockers.append(f"{prefix} git history cannot be checked without a workspace")
        return
    raw_paths = entry.get("paths")
    raw_follow_renames = entry.get("follow_renames")
    raw_max_count = entry.get("max_count")
    recorded_head = str(entry.get("repository_head", "")).strip().lower()
    recorded_commits = entry.get("commits")
    if (
        not isinstance(raw_paths, list)
        or not raw_paths
        or len(raw_paths) > 8
        or any(not isinstance(path, str) or not path.strip() for path in raw_paths)
    ):
        blockers.append(f"{prefix} git history is missing a bounded paths query")
        return
    # Evidence generated before rename-following was introduced omitted this
    # field; replay those records with the historical non-following behavior.
    follow_renames = False if raw_follow_renames is None else raw_follow_renames
    if not isinstance(follow_renames, bool):
        blockers.append(f"{prefix} git history has an invalid follow_renames flag")
        return
    if follow_renames and len(raw_paths) != 1:
        blockers.append(f"{prefix} git history follow_renames requires one path")
        return
    if not isinstance(raw_max_count, int) or isinstance(raw_max_count, bool) or not 1 <= raw_max_count <= 20:
        blockers.append(f"{prefix} git history has an invalid max_count")
        return
    if not re.fullmatch(r"[0-9a-f]{40}|unborn", recorded_head):
        blockers.append(f"{prefix} git history has an invalid repository_head")
        return
    if not isinstance(recorded_commits, list):
        blockers.append(f"{prefix} git history is missing commit results")
        return
    try:
        paths: list[str] = []
        for raw_path in raw_paths:
            path, _absolute = workspace.require_readable(raw_path)
            if path not in paths:
                paths.append(path)
    except Exception as exc:
        blockers.append(f"{prefix} git history path is unavailable: {exc}")
        return
    git_executable = resolve_executable("git", excluded_roots=(workspace.root,))
    if git_executable is None:
        blockers.append(f"{prefix} git executable is unavailable")
        return
    env = sanitized_environment(
        extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
    )
    head = subprocess.run(
        [git_executable, "rev-parse", "--verify", "HEAD"],
        cwd=workspace.root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=60,
        check=False,
    )
    current_head = decode_text(head.stdout).strip().lower()
    if head.returncode != 0 or not current_head:
        current_head = "unborn"
    if current_head != recorded_head:
        blockers.append(f"{prefix} repository HEAD does not match recorded git history")
        return
    history_command = [git_executable, "log", "--no-show-signature"]
    if follow_renames:
        history_command.append("--follow")
    history_command.extend(
        [
            f"--max-count={raw_max_count}",
            "--format=%H%x1f%aI%x1f%s",
            "--",
            *(f":(top,literal){path}" for path in paths),
        ]
    )
    history = subprocess.run(
        history_command,
        cwd=workspace.root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=60,
        check=False,
    )
    stderr = decode_text(history.stderr).strip()
    if history.returncode != 0 and not _is_unborn_git_history(stderr):
        blockers.append(f"{prefix} git history replay failed: {stderr}")
        return
    current_commits: list[dict[str, str]] = []
    for line in decode_text(history.stdout).splitlines():
        parts = line.split("\x1f", 2)
        if len(parts) == 3:
            current_commits.append(
                {
                    "commit": parts[0],
                    "authored_at": parts[1],
                    "subject": parts[2][:500],
                }
            )
    if paths != [str(path).replace("\\", "/") for path in raw_paths if str(path).strip()]:
        blockers.append(f"{prefix} git history paths are not normalized")
    if current_commits != recorded_commits:
        blockers.append(f"{prefix} git history results do not match current repository")


def _is_unborn_git_history(stderr: str) -> bool:
    lowered = str(stderr).casefold()
    return (
        "does not have any commits yet" in lowered
        or "your current branch has no commits yet" in lowered
        or "bad default revision 'head'" in lowered
    )


def _preferred_test_probe_anchor(
    test_mappings: Sequence[dict[str, Any]],
    semantic_navigation_candidates: Sequence[dict[str, Any]],
    anchor: str,
    *,
    allow_unanchored: bool = False,
) -> str | None:
    """Select one unique production target for a graph-backed test probe."""

    production: list[str] = []
    semantic_targets: set[str] = set()
    records = [item for item in test_mappings if isinstance(item, dict)]
    for candidate in semantic_navigation_candidates:
        if not isinstance(candidate, dict):
            continue
        mapping = candidate.get("test_mapping")
        if isinstance(mapping, dict):
            records.append(mapping)
            if str(mapping.get("status", "")).strip() == "mapped":
                anchors = mapping.get("production_anchors", [])
                if isinstance(anchors, list) and len(anchors) == 1:
                    value = str(anchors[0]).strip()
                    if value:
                        semantic_targets.add(value)
    anchor_targets: set[str] = set()
    for mapping in records:
        if not _test_mapping_matches_anchor(mapping, anchor):
            continue
        if str(mapping.get("status", "")).strip() != "mapped":
            continue
        anchors = mapping.get("production_anchors", [])
        if isinstance(anchors, list) and len(anchors) == 1:
            value = str(anchors[0]).strip()
            if value:
                anchor_targets.add(value)
    if len(anchor_targets) == 1:
        return next(iter(anchor_targets))
    if len(anchor_targets) > 1:
        return None
    if allow_unanchored and len(semantic_targets) == 1:
        return next(iter(semantic_targets))
    if allow_unanchored and len(semantic_targets) > 1:
        return None
    for mapping in records:
        if not _test_mapping_matches_anchor(mapping, anchor):
            continue
        if str(mapping.get("status", "")).strip() != "mapped":
            continue
        anchors = mapping.get("production_anchors", [])
        if not isinstance(anchors, list) or len(anchors) != 1:
            continue
        mapped_anchor = str(anchors[0]).strip()
        if mapped_anchor and mapped_anchor not in production:
            production.append(mapped_anchor)
    return production[0] if len(production) == 1 else None


def _test_mapping_matches_anchor(mapping: dict[str, Any], anchor: str) -> bool:
    normalized_anchor = str(anchor).replace("\\", "/").strip()
    if not normalized_anchor:
        return False
    names: set[str] = set()
    for key in ("test_symbol", "test_anchor"):
        value = str(mapping.get(key, "")).strip()
        if value:
            names.add(value)
    raw_production = mapping.get("production_anchors", [])
    if isinstance(raw_production, list):
        names.update(str(item).strip() for item in raw_production if str(item).strip())
    raw_symbols = mapping.get("test_symbols", [])
    if isinstance(raw_symbols, list):
        names.update(str(item).strip() for item in raw_symbols if str(item).strip())
    if any(
        normalized_anchor == name
        or normalized_anchor.startswith(name + ".")
        or name.startswith(normalized_anchor + ".")
        for name in names
    ):
        return True
    raw_file = str(mapping.get("test_file", "")).replace("\\", "/").strip()
    if raw_file and normalized_anchor.casefold() in {
        raw_file.casefold(),
        raw_file.rsplit(".", 1)[0].replace("/", ".").casefold(),
    }:
        return True
    return False


def _test_navigation_symbols(
    test_mappings: Sequence[dict[str, Any]],
    semantic_navigation_candidates: Sequence[dict[str, Any]],
) -> set[str]:
    symbols: set[str] = set()
    records = [item for item in test_mappings if isinstance(item, dict)]
    for candidate in semantic_navigation_candidates:
        if not isinstance(candidate, dict):
            continue
        mapping = candidate.get("test_mapping")
        if isinstance(mapping, dict):
            records.append(mapping)
        if str(candidate.get("anchor_role", "")) == "test_evidence":
            qualified = str(candidate.get("qualified_name", "")).strip()
            if qualified:
                symbols.add(qualified)
    for mapping in records:
        for key in ("test_symbol", "test_anchor"):
            value = str(mapping.get(key, "")).strip()
            if value:
                symbols.add(value)
        raw_symbols = mapping.get("test_symbols", [])
        if isinstance(raw_symbols, list):
            symbols.update(str(item).strip() for item in raw_symbols if str(item).strip())
    return symbols


def _unresolved_test_probe_anchor(
    test_mappings: Sequence[dict[str, Any]],
    semantic_navigation_candidates: Sequence[dict[str, Any]],
) -> str | None:
    candidates: set[str] = set()
    records = [item for item in test_mappings if isinstance(item, dict)]
    for candidate in semantic_navigation_candidates:
        if not isinstance(candidate, dict):
            continue
        mapping = candidate.get("test_mapping")
        if isinstance(mapping, dict):
            records.append(mapping)
        if str(candidate.get("anchor_role", "")) == "test_evidence":
            if str(candidate.get("mapping_status", "")) != "mapped":
                qualified = str(candidate.get("qualified_name", "")).strip()
                if qualified:
                    candidates.add(qualified)
    for mapping in records:
        if str(mapping.get("status", "")).strip() == "mapped":
            continue
        for key in ("test_symbol", "test_anchor"):
            value = str(mapping.get(key, "")).strip()
            if value:
                candidates.add(value)
        raw_symbols = mapping.get("test_symbols", [])
        if isinstance(raw_symbols, list):
            candidates.update(str(item).strip() for item in raw_symbols if str(item).strip())
    return next(iter(candidates)) if len(candidates) == 1 else None


def _next_exploration_steps(
    checklist: Sequence[ChecklistItem],
    plan: Plan,
    graph: dict[str, Any],
    task: str,
    *,
    semantic_navigation_candidates: Sequence[dict[str, Any]] = (),
    test_mappings: Sequence[dict[str, Any]] = (),
    exact_initial_anchors: Sequence[str] = (),
    target_source_paths: set[str] | frozenset[str] = frozenset(),
    dependency_probe_paths: set[str] | frozenset[str] = frozenset(),
    history_probe_paths: set[str] | frozenset[str] = frozenset(),
    dependency_continuations: dict[str, str] | None = None,
    pending_target_reads: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Turn missing checklist dimensions into deterministic, actionable probes.

    The planner/model still chooses the exact query, but the controller supplies a
    bounded default so a rejected plan can resume investigation instead of guessing.
    """
    symbols = [
        symbol
        for change in plan.intended_changes
        for symbol in change.symbols
        if str(symbol).strip()
    ]
    navigation_anchors = list(dict.fromkeys(str(symbol).strip() for symbol in symbols))
    # A model may submit a valid path-only candidate before it has qualified
    # the symbol name. Reuse deterministic exact task anchors as navigation
    # anchors in that case so the controller can expand the task graph around
    # the repository location already found at task start. These anchors are
    # still evidence candidates; the normal relationship and understanding
    # gates continue to require current source evidence before editing.
    if not navigation_anchors:
        navigation_anchors = list(
            dict.fromkeys(str(anchor).strip() for anchor in exact_initial_anchors if str(anchor).strip())
        )
    anchor = symbols[0] if symbols else (
        navigation_anchors[0]
        if navigation_anchors
        else (str(plan.intended_changes[0].path) if plan.intended_changes else task)
    )
    readback_resources = graph.get("behavioral_readback_resources", [])
    readback_resources = (
        [str(item).strip() for item in readback_resources if str(item).strip()]
        if isinstance(readback_resources, list)
        else []
    )
    readback_anchor = readback_resources[0] if readback_resources else anchor
    mapped_test_anchor = _preferred_test_probe_anchor(
        test_mappings,
        semantic_navigation_candidates,
        anchor,
        allow_unanchored=not bool(navigation_anchors),
    )
    test_navigation_symbols = _test_navigation_symbols(
        test_mappings,
        semantic_navigation_candidates,
    )
    unresolved_test_anchor = _unresolved_test_probe_anchor(
        test_mappings,
        semantic_navigation_candidates,
    )
    suggestions: dict[str, tuple[str, str, dict[str, Any]]] = {
        "target_files": (
            "read", "Read every existing planned target completely and record its current hash.",
            {"paths": [change.path for change in plan.intended_changes]},
        ),
        "entry_points": (
            "find_symbol", "Resolve the planned symbol or file anchor in the index.",
            {"query": anchor},
        ),
        "task_slice_bounds": (
            "find_relationships", "Inspect a narrower bidirectional slice around the target anchor.",
            {"symbol": anchor, "direction": "both"},
        ),
        "references": (
            "find_references", "Inspect incoming references and callers of the target symbol.",
            {"symbol": anchor},
        ),
        "forward_execution_path": (
            "find_relationships", "Inspect outgoing runtime relationships from the target.",
            {"symbol": anchor, "direction": "outgoing"},
        ),
        "upstream_callers": (
            "find_relationships", "Inspect incoming runtime relationships to the target.",
            {"symbol": anchor, "direction": "incoming"},
        ),
        "alternative_implementations": (
            "find_relationships", "Inspect inheritance, implementations, and overrides.",
            {"symbol": anchor, "direction": "both"},
        ),
        "exception_paths": (
            "find_relationships", "Inspect raises and handlers around the target.",
            {"symbol": anchor, "direction": "both"},
        ),
        "tests": (
            "find_tests", "Locate tests that exercise the target symbol.",
            {"symbol": anchor},
        ),
        "behavioral_readback": (
            "find_relationships",
            "Inspect all readers of the written DB/cache/state resource, then trace the reader back to its API and frontend consumer.",
            {"symbol": readback_anchor, "direction": "both"},
        ),
        "cross_layer_path": (
            "task_slice",
            "Trace the ordered frontend -> API client -> route -> backend handler path and record each relationship in the task slice.",
            {
                "anchors": [anchor],
                "direction": "both",
                "follow_runtime_flows": True,
            },
        ),
    }
    slice_metadata = graph.get("slice_metadata", {})
    ambiguous = (
        slice_metadata.get("ambiguous_anchors", [])
        if isinstance(slice_metadata, dict)
        else []
    )
    ambiguous = [
        item for item in ambiguous
        if isinstance(item, dict) and item.get("candidates")
    ]
    ambiguous_endpoints = (
        slice_metadata.get("ambiguous_endpoints", [])
        if isinstance(slice_metadata, dict)
        else []
    )
    ambiguous_endpoints = [
        item for item in ambiguous_endpoints
        if isinstance(item, dict) and item.get("candidates")
    ]
    unresolved_endpoints = (
        slice_metadata.get("unresolved_endpoints", [])
        if isinstance(slice_metadata, dict)
        else []
    )
    unresolved_endpoints = [
        item for item in unresolved_endpoints
        if isinstance(item, dict) and item.get("endpoint")
    ]
    if ambiguous or ambiguous_endpoints:
        suggestions["task_slice_bounds"] = (
            "find_symbol",
            "Resolve every ambiguous short relationship endpoint with a qualified symbol before expanding the slice.",
            {
                "query": anchor,
                "ambiguous_anchors": ambiguous,
                "ambiguous_endpoints": ambiguous_endpoints,
            },
        )
    elif unresolved_endpoints:
        suggestions["task_slice_bounds"] = (
            "find_symbol",
            "Resolve unresolved local dependency endpoints with qualified symbols before treating the execution slice as complete.",
            {"query": unresolved_endpoints[0].get("endpoint"), "unresolved_endpoints": unresolved_endpoints},
        )
    elif isinstance(slice_metadata, dict) and (
        slice_metadata.get("continuation_token")
        or slice_metadata.get("forward_continuation_token")
        or slice_metadata.get("upstream_continuation_token")
    ):
        continuation_token = (
            slice_metadata.get("continuation_token")
            or slice_metadata.get("forward_continuation_token")
            or slice_metadata.get("upstream_continuation_token")
        )
        continuation_direction = (
            "both"
            if slice_metadata.get("continuation_token")
            else "outgoing"
            if slice_metadata.get("forward_continuation_token")
            else "incoming"
        )
        suggestions["task_slice_bounds"] = (
            "task_slice",
            "Continue the hash-bound task relationship slice from its next page before treating the bounded graph as complete.",
            {
                "anchors": [anchor],
                "max_depth": int(slice_metadata.get("max_depth", 8) or 8),
                "max_edges": int(slice_metadata.get("max_edges", 500) or 500),
                "direction": continuation_direction,
                "follow_runtime_flows": continuation_direction == "outgoing",
                "continuation_token": str(continuation_token),
            },
        )
    search_dimensions = {
        "async_paths": "async",
        "state_reads_writes": "state",
        "persistence": "persistence",
        "cache": "cache",
        "config": "config",
        "frontend_api": "api",
    }
    steps: list[dict[str, Any]] = []
    # Semantic candidates are the only available entry points when exact
    # anchors are absent. Put them first in that case so the bounded
    # controller/model loop can qualify a real symbol before spending its
    # first probes on generic dimension searches. They remain candidate-only
    # and never authorize a task slice or edit by themselves.
    candidate_steps: list[dict[str, Any]] = []
    candidate_source_steps: list[dict[str, Any]] = []
    for candidate in semantic_navigation_candidates[:4]:
        if not isinstance(candidate, dict):
            continue
        qualified = str(candidate.get("qualified_name", "")).strip()
        if not qualified:
            continue
        candidate_steps.append(
            {
                "priority": 0,
                "dimension": "entry_points",
                "tool": "find_symbol",
                "arguments": {"query": qualified},
                "rationale": (
                    "Qualify this semantic navigation candidate with source and "
                    "relationship evidence before using it as an anchor."
                ),
                "candidate_only": True,
                "matched_terms": list(candidate.get("matched_terms", [])),
            }
        )
        # A symbol lookup only tells the model that an indexed candidate
        # exists.  Give the controller one bounded, hash-bound source page at
        # that declaration so the model can qualify the candidate from source
        # evidence before spending another round rediscovering its location.
        # This page is ordinary read-only evidence; it is deliberately not
        # marked candidate_only and never becomes an anchor or write scope by
        # itself.
        path = str(candidate.get("file_path", "")).replace("\\", "/").strip()
        file_hash = str(candidate.get("file_hash", "")).strip().lower()
        start_line = candidate.get("start_line")
        end_line = candidate.get("end_line")
        if (
            path
            and re.fullmatch(r"[0-9a-f]{64}", file_hash)
            and type(start_line) is int
            and start_line >= 1
        ):
            bounded_end = start_line + 80 - 1
            if type(end_line) is int and end_line >= start_line:
                bounded_end = min(bounded_end, end_line + 24)
            candidate_source_steps.append(
                {
                    "priority": 0,
                    "dimension": "entry_points",
                    "tool": "read_file",
                    "arguments": {
                        "path": path,
                        "start_line": max(1, start_line - 12),
                        "end_line": bounded_end,
                        "expected_sha256": file_hash,
                    },
                    "rationale": (
                        "Read the candidate declaration and nearby source to qualify its "
                        "identity before treating it as a task entry point."
                    ),
                    "candidate_navigation": True,
                    "candidate_symbol": qualified,
                }
            )
    if not any(str(item).strip() for item in exact_initial_anchors):
        steps.extend(candidate_steps)
        steps.extend(candidate_source_steps)
    next_step_priority = 1
    anchor_cursor = 0
    for item in checklist:
        if not item.required or item.status != "missing":
            continue
        name = item.name
        if name == "target_files" and pending_target_reads is not None:
            for arguments in pending_target_reads:
                steps.append({
                    "priority": next_step_priority, "dimension": name,
                    "tool": "read_file", "arguments": dict(arguments),
                    "rationale": "Read the next uncovered source range; recompute coverage before continuing.",
                })
                next_step_priority += 1
            continue
        step_anchor = anchor
        anchor_dependent = name not in {"target_files", "dependencies", "git_history"}
        if anchor_dependent and navigation_anchors:
            step_anchor = navigation_anchors[anchor_cursor % len(navigation_anchors)]
            anchor_cursor += 1
        if name == "dependencies" and target_source_paths:
            for path in sorted(set(target_source_paths) - set(dependency_probe_paths)):
                steps.append(
                    {
                        "priority": next_step_priority,
                        "dimension": name,
                        "tool": "find_dependencies",
                        "arguments": {
                            "path": path,
                            **({"continuation_token": dependency_continuations[path]}
                               if dependency_continuations and path in dependency_continuations else {}),
                        },
                        "rationale": f"Inspect direct dependencies of the uncovered target file {path}.",
                    }
                )
                next_step_priority += 1
            continue
        if name == "git_history" and target_source_paths:
            uncovered_paths = sorted(set(target_source_paths) - set(history_probe_paths))
            for offset in range(0, len(uncovered_paths), 8):
                path_batch = uncovered_paths[offset : offset + 8]
                steps.append(
                    {
                        "priority": next_step_priority,
                        "dimension": name,
                        "tool": "git_history",
                        "arguments": {"paths": path_batch},
                        "rationale": "Inspect bounded Git history for this uncovered batch of target files.",
                    }
                )
                next_step_priority += 1
            continue
        if name in search_dimensions:
            tool = "search"
            rationale = f"Search explicitly for the {name.replace('_', ' ')} dimension."
            arguments = {"query": step_anchor, "purpose": search_dimensions[name]}
        elif name in suggestions:
            tool, rationale, arguments = suggestions[name]
        else:
            # There is no safe generic evidence adapter for a future
            # dimension. Offer a bounded general search as a navigation hint,
            # but retain the unknown duty as blocking until a purpose-specific
            # adapter is added.
            tool, rationale, arguments = (
                "search",
                f"Inspect the unsupported {name.replace('_', ' ')} dimension; "
                "a purpose-specific evidence adapter is still required.",
                {
                    "query": step_anchor,
                    "purpose": "general",
                    "unknown_dimension": name,
                },
            )
        if name == "tests":
            if mapped_test_anchor:
                # A test candidate is useful only after its TESTS witness has
                # uniquely identified a production symbol. Query that symbol
                # so the tool result represents real coverage rather than a
                # test-module lookup that happens to return zero rows.
                arguments = {
                    **(arguments if isinstance(arguments, dict) else {}),
                    "symbol": mapped_test_anchor,
                }
                rationale = (
                    "Locate tests through the uniquely mapped production anchor "
                    "proven by an indexed TESTS witness."
                )
            elif (
                step_anchor in test_navigation_symbols
                or any(
                    _test_mapping_matches_anchor(mapping, step_anchor)
                    for mapping in [
                        *[item for item in test_mappings if isinstance(item, dict)],
                        *[
                            candidate["test_mapping"]
                            for candidate in semantic_navigation_candidates
                            if isinstance(candidate, dict)
                            and isinstance(candidate.get("test_mapping"), dict)
                        ],
                    ]
                )
            ):
                # Never issue find_tests against a test node itself. Without a
                # unique production destination, inspect its outgoing indexed
                # relationships (including TESTS witnesses) while keeping the
                # tests duty unresolved and blocking.
                tool = "find_relationships"
                rationale = (
                    "Inspect the candidate test node's outgoing indexed edges to "
                    "resolve its TESTS destination; this does not itself prove test coverage."
                )
                arguments = {"symbol": step_anchor, "direction": "outgoing"}
            elif not navigation_anchors and unresolved_test_anchor:
                # With no exact plan anchor, a single unresolved semantic test
                # may be inspected for its own TESTS edge, but must not be
                # queried as a coverage target or converted into a root.
                tool = "find_relationships"
                rationale = (
                    "Inspect the unresolved candidate test's outgoing indexed edges "
                    "for a uniquely bindable TESTS destination."
                )
                arguments = {
                    "symbol": unresolved_test_anchor,
                    "direction": "outgoing",
                }
        if anchor_dependent and isinstance(arguments, dict):
            # Keep resource-specific readback probes intact while rotating
            # symbol-dependent duties across every currently discovered
            # navigation anchor.
            if arguments.get("symbol") == anchor:
                arguments = {**arguments, "symbol": step_anchor}
            if arguments.get("query") == anchor:
                arguments = {**arguments, "query": step_anchor}
            if arguments.get("anchors") == [anchor]:
                arguments = {**arguments, "anchors": [step_anchor]}
        steps.append(
            {
                "priority": next_step_priority,
                "dimension": name,
                "tool": tool,
                "arguments": arguments,
                "rationale": rationale,
            }
        )
        next_step_priority += 1
    existing_candidate_queries = {
        str(item.get("arguments", {}).get("query", ""))
        for item in steps
        if isinstance(item, dict)
        and item.get("candidate_only") is True
        and isinstance(item.get("arguments"), dict)
    }
    next_priority = len(steps) + 1
    if navigation_anchors:
        for candidate_step in candidate_steps:
            qualified = str(candidate_step.get("arguments", {}).get("query", ""))
            if not qualified or qualified in existing_candidate_queries:
                continue
            steps.append({**candidate_step, "priority": next_priority})
            existing_candidate_queries.add(qualified)
            next_priority += 1
    return steps


def _graph_required_dimensions(graph: dict[str, Any]) -> set[str]:
    """Promote discovered relationship kinds into explicit investigation duties."""
    required: set[str] = set()
    mappings = (
        ("implementations", "alternative_implementations"),
        ("exception_paths", "exception_paths"),
        ("async_paths", "async_paths"),
        ("database", "persistence"),
        ("cache", "cache"),
        ("config", "config"),
        ("api_paths", "frontend_api"),
    )
    for field, dimension in mappings:
        if graph.get(field):
            required.add(dimension)
    if graph.get("state_reads") or graph.get("state_writes"):
        required.add("state_reads_writes")
    api_edge_types = {
        str(item.get("edge_type", "")).upper()
        for item in graph.get("api_paths", [])
        if isinstance(item, dict)
    }
    if {"API_CALLS", "ROUTES_TO"}.issubset(api_edge_types):
        required.add("cross_layer_path")
    return required


def _project_memory_provenance(
    memories: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Persist bounded provenance for advisory experience records.

    Memories can influence an investigator's plan, but they are not current
    source evidence. Keep their identity and coordinates auditable without
    allowing an unbounded historical note to become part of the artifact.
    """
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in memories:
        if len(result) >= 20:
            break
        if not isinstance(item, dict):
            continue
        experience_id = str(item.get("id", "")).strip()
        if not experience_id or experience_id in seen:
            continue
        seen.add(experience_id)
        raw_paths = item.get("paths", [])
        raw_paths = raw_paths if isinstance(raw_paths, (list, tuple)) else []
        raw_symbols = item.get("symbols", [])
        raw_symbols = raw_symbols if isinstance(raw_symbols, (list, tuple)) else []
        paths = [
            str(path).replace("\\", "/").strip()
            for path in raw_paths
            if str(path).strip()
        ]
        symbols = [
            str(symbol).strip()
            for symbol in raw_symbols
            if str(symbol).strip()
        ]
        try:
            confidence = float(item.get("confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        try:
            retrieval_score = float(item.get("retrieval_score", 0.0) or 0.0)
        except (TypeError, ValueError):
            retrieval_score = 0.0
        result.append(
            {
                "id": experience_id,
                "source": "experience_store",
                "outcome": str(item.get("outcome", "")).strip(),
                "summary": str(item.get("summary", "")).strip()[:500],
                "resolution": str(item.get("resolution", "")).strip()[:500],
                "paths": list(dict.fromkeys(paths))[:20],
                "symbols": list(dict.fromkeys(symbols))[:20],
                "confidence": max(0.0, min(1.0, confidence)),
                "human_modified": bool(item.get("human_modified", False)),
                "retrieval_score": retrieval_score,
                "advisory": True,
            }
        )
    return result


def _project_facts_provenance(
    facts: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Persist bounded provenance for hash-bound relationship hints."""
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in facts:
        if len(result) >= 20 or not isinstance(item, dict):
            break
        fact_id = str(item.get("id", "")).strip()
        if not fact_id or fact_id in seen:
            continue
        seen.add(fact_id)
        try:
            confidence = float(item.get("confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        try:
            understanding_version = max(
                0, int(item.get("understanding_version", 0) or 0)
            )
        except (TypeError, ValueError):
            understanding_version = 0
        result.append(
            {
                "id": fact_id,
                "source": "project_facts",
                "task_id": item.get("task_id"),
                "subject": str(item.get("subject", "")).strip(),
                "predicate": str(item.get("predicate", "")).strip(),
                "object": str(item.get("object", "")).strip(),
                "confidence": max(0.0, min(1.0, confidence)),
                "understanding_version": understanding_version,
                "advisory": True,
            }
        )
    return result


def _critic_assistant_message(response: Any) -> dict[str, Any]:
    message = {
        "role": "assistant",
        "content": response.content or None,
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(call.arguments, ensure_ascii=False),
                },
            }
            for call in response.tool_calls
        ],
    }
    reasoning_content = getattr(response, "reasoning_content", None)
    if reasoning_content is not None:
        message["reasoning_content"] = reasoning_content
    return message


def _bounded_tool_json(value: dict[str, Any], limit: int) -> str:
    serialized = json.dumps(value, ensure_ascii=False)
    if len(serialized) <= limit:
        return serialized
    preview = serialized[: max(0, limit - 80)]
    bounded = json.dumps({"truncated": True, "preview": preview}, ensure_ascii=False)
    while len(bounded) > limit and preview:
        preview = preview[: max(0, len(preview) - (len(bounded) - limit))]
        bounded = json.dumps({"truncated": True, "preview": preview}, ensure_ascii=False)
    return bounded[:limit]


def _bounded_critic_payload(value: dict[str, Any], limit: int) -> str:
    """Bound critic context while preserving controller-owned obligations."""
    serialized = json.dumps(value, ensure_ascii=False)
    if len(serialized) <= limit:
        return serialized
    source_metadata: list[dict[str, Any]] = []
    raw_sources = value.get("relevant_sources", [])
    if isinstance(raw_sources, list):
        for item in raw_sources:
            if not isinstance(item, dict):
                continue
            source_metadata.append(
                {
                    key: item.get(key)
                    for key in (
                        "path", "sha256", "start_line", "end_line", "requested_end_line",
                        "total_lines", "range_complete", "response_truncated", "context_role",
                        "payload_visible", "error", "evidence_ref",
                    )
                    if key in item
                }
                | {"payload_visible": False}
            )
    source_audit = value.get("relevant_sources_audit", {})
    source_audit = dict(source_audit) if isinstance(source_audit, dict) else {}
    source_audit["pages"] = [
        {**item, "payload_visible": False}
        for item in source_audit.get("pages", []) if isinstance(item, dict)
    ]
    source_audit.update(complete=False, payload_complete=False)
    without_source_content = {
        **value,
        "relevant_sources": source_metadata,
        "relevant_sources_audit": source_audit,
    }
    result = json.dumps(without_source_content, ensure_ascii=False)
    if len(result) <= limit:
        return result
    compact = {
        "required_reinvestigation": list(value.get("required_reinvestigation", [])),
        "understanding": {"truncated": True},
        "relevant_sources": source_metadata,
        "relevant_sources_audit": source_audit,
    }
    artifact = value.get("understanding", {})
    compact["understanding"] = {
        key: artifact[key]
        for key in (
            "task", "symptom", "change_intent", "initial_anchors", "affected_components",
            "supporting_components", "entry_points", "critical_relationships",
            "root_cause_hypotheses", "invariants", "non_blocking_unknowns",
        )
        if key in artifact
    }
    compact["understanding"]["truncated"] = True
    if "boundary_review" in value:
        compact["boundary_review"] = value["boundary_review"]
    result = json.dumps(compact, ensure_ascii=False)
    if len(result) <= limit:
        return result
    if "boundary_review" in value:
        return json.dumps({"required_context_overflow": True})
    # Keep the request valid JSON even when the context budget is tiny.  The
    # source audit remains in the in-memory review result, while the model is
    # told that the bootstrap pages were not delivered in this request.
    minimal = {
        "required_reinvestigation": list(value.get("required_reinvestigation", [])),
        "understanding": {"truncated": True},
        "relevant_sources": [],
        "relevant_sources_audit": {
            "payload_complete": False,
        },
        "truncated": True,
    }
    result = json.dumps(minimal, ensure_ascii=False)
    return result if len(result) <= limit else json.dumps({"required_context_overflow": True})


def _critic_tool_spec(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str],
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def _purpose_result_count(evidence: Sequence[dict[str, Any]], purpose: str) -> int:
    return sum(
        int(item.get("metadata", {}).get("result_count", 0))
        for item in evidence
        if item.get("kind") == EvidenceKind.SEARCH.value
        and item.get("metadata", {}).get("purpose") == purpose
    )


def _parse_json_object(content: str) -> dict[str, Any]:
    """Extract a critic response from prose, fences, or multiple JSON snippets.

    The critic contract is structured, but a model may include a small
    reasoning object before the actual response.  Parse balanced candidates
    independently and prefer the object carrying critic envelope fields so a
    stray brace or nested example cannot invalidate the whole turn.
    """

    stripped = str(content).strip()
    if not stripped:
        raise ValueError("no JSON object found")
    decoder = json.JSONDecoder()
    candidates: list[tuple[int, int, dict[str, Any]]] = []

    def collect(text: str, offset: int = 0) -> None:
        for match in re.finditer(r"\{", text):
            start = match.start()
            try:
                value, _end = decoder.raw_decode(text[start:])
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            if not isinstance(value, dict):
                continue
            keys = set(value)
            score = sum(
                weight
                for key, weight in {
                    "verdict": 20,
                    "missing_relationships": 12,
                    "unsupported_claims": 12,
                    "required_investigation": 12,
                    "alternative_paths": 8,
                    "unknowns_assessment": 8,
                    "root_cause_claims": 8,
                    "tool_usage": 4,
                    "candidate_navigation_review": 4,
                }.items()
                if key in keys
            )
            candidates.append((score, offset + start, value))

    fenced = list(re.finditer(r"```(?:json)?\s*\n?(.*?)```", stripped, flags=re.IGNORECASE | re.DOTALL))
    for block in fenced:
        collect(block.group(1), block.start(1))
    collect(stripped)
    if not candidates:
        raise ValueError("no JSON object found")
    _score, _position, value = max(candidates, key=lambda item: (item[0], -item[1]))
    return value


def _string_list(value: dict[str, Any], key: str) -> list[str]:
    raw = value.get(key, [])
    if not isinstance(raw, list):
        raise TypeError(f"{key} must be an array")
    return [str(item).strip() for item in raw if str(item).strip()]


def _unknowns_assessment(value: dict[str, Any]) -> list[dict[str, Any]]:
    raw = value.get("unknowns_assessment", [])
    if not isinstance(raw, list):
        raise TypeError("unknowns_assessment must be an array")
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            raise TypeError("unknowns_assessment items must be objects")
        unknown = str(item.get("unknown", "")).strip()
        impact = str(item.get("impact", "")).strip().lower()
        evidence = item.get("evidence", [])
        if not unknown or impact not in {"blocking", "non_blocking"}:
            raise ValueError("invalid unknowns_assessment item")
        if not isinstance(evidence, list):
            raise TypeError("unknowns_assessment evidence must be an array")
        normalized_evidence = [str(entry).strip() for entry in evidence if str(entry).strip()]
        if unknown in seen:
            raise ValueError(f"duplicate unknowns_assessment item: {unknown}")
        seen.add(unknown)
        result.append(
            {"unknown": unknown, "impact": impact, "evidence": normalized_evidence}
        )
    return result


def _reinvestigation_assessment(value: dict[str, Any]) -> list[dict[str, Any]]:
    raw = value.get("reinvestigation_assessment", [])
    if not isinstance(raw, list):
        raise TypeError("reinvestigation_assessment must be an array")
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            raise TypeError("reinvestigation_assessment items must be objects")
        obligation = str(item.get("obligation", "")).strip()
        status = str(item.get("status", "")).strip().lower()
        evidence = item.get("evidence", [])
        if not obligation or status not in {"resolved", "unresolved"}:
            raise ValueError("invalid reinvestigation_assessment item")
        if not isinstance(evidence, list):
            raise TypeError("reinvestigation_assessment evidence must be an array")
        normalized_evidence = [
            str(entry).strip() for entry in evidence if str(entry).strip()
        ]
        key = obligation.casefold()
        if key in seen:
            raise ValueError(
                f"duplicate reinvestigation_assessment item: {obligation}"
            )
        seen.add(key)
        result.append(
            {
                "obligation": obligation,
                "status": status,
                "evidence": normalized_evidence,
            }
        )
    return result


def _claim_list(value: dict[str, Any], key: str) -> list[str]:
    raw = value.get(key, [])
    if not isinstance(raw, list):
        raise ValueError(f"understanding.{key} must be an array")
    return [str(item).strip() for item in raw if str(item).strip()]


def _artifact_component_paths(value: Any) -> tuple[str, ...]:
    """Normalize string and structured affected-component entries."""
    if not isinstance(value, (list, tuple, set)):
        return ()
    paths: list[str] = []
    for item in value:
        candidate = (
            item.get("file_path", item.get("path", ""))
            if isinstance(item, dict)
            else item
        )
        path = str(candidate).replace("\\", "/").strip()
        if path and path not in paths:
            paths.append(path)
    return tuple(paths)


def _artifact_evidence_paths(artifact: dict[str, Any]) -> set[str]:
    """Return current source paths usable as read-only artifact evidence.

    ``affected_components`` is the change-scope contract. Supporting files
    are intentionally separate: they may prove a root cause or boundary but
    must not silently become writable scope.
    """
    paths = set(_artifact_component_paths(artifact.get("affected_components", [])))
    paths.update(_artifact_component_paths(artifact.get("supporting_components", [])))
    return paths




def _root_cause_claims(value: dict[str, Any]) -> list[str | dict[str, Any]]:
    raw = value.get("root_cause_hypotheses", [])
    if not isinstance(raw, list):
        raise ValueError("understanding.root_cause_hypotheses must be an array")
    result: list[str | dict[str, Any]] = []
    for index, item in enumerate(raw):
        if isinstance(item, dict):
            claim_id = str(item.get("id", "")).strip()
            claim = str(item.get("claim", "")).strip()
            evidence = item.get("evidence", [])
            if not claim_id or not claim:
                raise ValueError(
                    "understanding.root_cause_hypotheses"
                    f"[{index}] needs non-empty id and claim"
                )
            if not isinstance(evidence, list):
                raise ValueError(
                    "understanding.root_cause_hypotheses"
                    f"[{index}].evidence must be an array"
                )
            normalized_evidence = [
                str(reference).strip()
                for reference in evidence
                if str(reference).strip()
            ]
            if not normalized_evidence:
                raise ValueError(
                    "understanding.root_cause_hypotheses"
                    f"[{index}] needs at least one evidence reference"
                )
            result.append(
                {
                    "id": claim_id,
                    "claim": claim,
                    "evidence": normalized_evidence,
                }
            )
            continue
        claim = str(item).strip()
        if claim:
            result.append(claim)
    return result


def _invalid_critic(reason: str) -> dict[str, Any]:
    return {
        "verdict": "fail",
        "response_valid": False,
        "missing_relationships": [],
        "unsupported_claims": [],
        "alternative_paths": [],
        "required_investigation": [reason],
    }


def critic_reinvestigation_obligations(review: dict[str, Any]) -> tuple[str, ...]:
    """Preserve concrete findings, excluding malformed-response diagnostics."""
    if review.get("verdict") != "fail" or review.get("response_valid") is False:
        return ()
    values: list[Any] = []
    for field in (
        "missing_relationships", "unsupported_claims", "alternative_paths", "required_investigation",
    ):
        findings = review.get(field, [])
        if isinstance(findings, list):
            values.extend(findings)
    for field, name, condition in (
        ("unknowns_assessment", "unknown", ("impact", "blocking")),
        ("reinvestigation_assessment", "obligation", ("status", "unresolved")),
    ):
        assessments = review.get(field, [])
        if isinstance(assessments, list):
            values.extend(
                item.get(name, "") for item in assessments
                if isinstance(item, dict) and item.get(condition[0]) == condition[1]
            )
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value).strip()
        key = text.casefold()
        if text and key not in seen:
            result.append(text)
            seen.add(key)
    return tuple(result)


def _critic_tool_evidence_refs(result: dict[str, Any]) -> list[str]:
    reference = result.get("evidence_ref")
    if isinstance(reference, str) and reference.strip():
        return [reference.strip()]
    if isinstance(reference, list):
        return [str(item).strip() for item in reference if str(item).strip()]
    return []


def _critic_symbol_evidence(symbols: Any) -> list[dict[str, Any]]:
    if not isinstance(symbols, list):
        return []
    return [
        {
            "qualified_name": str(item.get("qualified_name", "")).strip(),
            "file_path": str(item.get("file_path", "")).replace("\\", "/").strip(),
            "start_line": int(item.get("start_line", 0) or 0),
            "file_hash": str(item.get("file_hash", "")).strip().lower(),
        }
        for item in symbols
        if isinstance(item, dict) and str(item.get("qualified_name", "")).strip()
    ]


def _critic_relationship_evidence(relationships: Any) -> list[dict[str, Any]]:
    if not isinstance(relationships, list):
        return []
    return [
        {
            "src_symbol": str(item.get("src_symbol", "")).strip(),
            "dst_symbol": str(item.get("dst_symbol", "")).strip(),
            "edge_type": str(item.get("edge_type", "")).strip(),
            "file_path": str(item.get("file_path", "")).replace("\\", "/").strip(),
            "line": int(item.get("line", 0) or 0),
            "file_hash": str(item.get("file_hash", "")).strip().lower(),
            "confidence": item.get("confidence"),
            "provenance": str(item.get("provenance", "")).strip(),
        }
        for item in relationships
        if isinstance(item, dict)
    ]


def _critic_index_evidence(result: dict[str, Any]) -> dict[str, Any]:
    coverage = result.get("index_coverage")
    diagnostics = result.get("index_diagnostics")
    return {
        "index_coverage": dict(coverage) if isinstance(coverage, dict) else {},
        "index_diagnostics": list(diagnostics) if isinstance(diagnostics, list) else [],
    }


def _critic_tool_evidence(
    name: str, arguments: dict[str, Any], result: dict[str, Any]
) -> dict[str, Any] | None:
    """Keep bounded structured metadata needed to replay sensitive probes."""

    if "error" in result:
        return None
    if name == "read_file":
        return {
            "purpose": "read_file", "path": result.get("path"),
            "file_hash": result.get("sha256"),
            **{key: result.get(key) for key in (
                "start_line", "end_line", "total_lines", "requested_end_line",
                "range_complete", "response_truncated", "content_sha256",
            )},
        }
    if name == "find_symbol":
        return {
            "purpose": "find_symbol",
            "query": str(arguments.get("query", "")).strip(),
            "symbols": _critic_symbol_evidence(result.get("symbols")),
            "result_count": int(result.get("count", 0) or 0),
            "truncated": bool(result.get("truncated", False)),
            **_critic_index_evidence(result),
        }
    if name == "find_relationships":
        relationships = _critic_relationship_evidence(result.get("relationships"))
        symbol = str(arguments.get("symbol", "")).strip()
        direction = str(arguments.get("direction", "")).strip().lower()
        return {
            "purpose": "find_relationships",
            "symbol": symbol,
            "direction": str(result.get("direction", direction)).strip().lower(),
            "relationships": relationships,
            "result_count": int(result.get("count", 0) or 0),
            "truncated": bool(result.get("truncated", False)),
            "relationship_view_contract": result.get(
                "relationship_view_contract", _RELATIONSHIP_VIEW_CONTRACT_VERSION
            ),
            "relationship_view_indexes": result.get(
                "relationship_view_indexes",
                _relationship_view_indexes(
                    relationships, anchor=symbol, direction=direction
                ),
            ),
            **_critic_index_evidence(result),
        }
    if name == "task_slice":
        relationships = _critic_relationship_evidence(result.get("relationships"))
        anchors = [
            str(item).strip()
            for item in result.get("anchors", arguments.get("anchors", []))
            if str(item).strip()
        ]
        direction = str(result.get("direction", arguments.get("direction", "both"))).strip().lower()
        follow_runtime_flows = result.get(
            "follow_runtime_flows", arguments.get("follow_runtime_flows", False)
        )
        return {
            "purpose": "task_slice",
            "anchors": anchors,
            "direction": direction,
            "follow_runtime_flows": follow_runtime_flows,
            "max_depth": result.get("max_depth"),
            "max_edges": result.get("max_edges"),
            "relationship_order": str(result.get("relationship_order", "")).strip(),
            "symbols": _critic_symbol_evidence(result.get("symbols")),
            "relationships": relationships,
            "symbol_count": len(result.get("symbols", [])),
            "result_count": len(result.get("relationships", [])),
            "files": [
                str(item).replace("\\", "/").strip()
                for item in result.get("files", [])
                if str(item).strip()
            ],
            "truncated": bool(result.get("truncated", False)),
            "continuation_present": bool(result.get("continuation_token")),
            "ambiguous_anchors": list(result.get("ambiguous_anchors", [])),
            "ambiguous_endpoints": list(result.get("ambiguous_endpoints", [])),
            "navigation_ambiguities": list(result.get("navigation_ambiguities", [])),
            "unresolved_endpoints": list(result.get("unresolved_endpoints", [])),
            "relationship_view_contract": result.get(
                "relationship_view_contract", _RELATIONSHIP_VIEW_CONTRACT_VERSION
            ),
            "relationship_view_indexes": result.get(
                "relationship_view_indexes",
                _relationship_view_indexes(
                    relationships,
                    anchors=anchors,
                    direction=direction,
                    follow_runtime_flows=follow_runtime_flows is True,
                ),
            ),
            **_critic_index_evidence(result),
        }
    if name == "git_history" and "repository_head" in result:
        return {
            "purpose": "git_history",
            "query": list(result.get("paths", [])),
            "result_count": int(result.get("count", 0) or 0),
            "paths": list(result.get("paths", [])),
            "follow_renames": result.get("follow_renames"),
            "max_count": result.get("max_count"),
            "repository_head": result.get("repository_head"),
            "file_hashes": dict(result.get("file_hashes", {})),
            "commits": list(result.get("commits", [])),
        }
    return None


def _critic_tool_result_complete(
    result: dict[str, Any], *, response_truncated: bool
) -> bool:
    if (
        "error" in result
        or result.get("truncated") is True
        or response_truncated
        or (
            "range_complete" in result
            and result.get("range_complete") is not True
        )
        or result.get("response_truncated") is True
    ):
        return False
    if "index_coverage" not in result and "index_diagnostics" not in result:
        return True
    coverage = result.get("index_coverage")
    diagnostics = result.get("index_diagnostics")
    return (
        isinstance(coverage, dict)
        and coverage.get("complete") is True
        and isinstance(diagnostics, list)
        and not diagnostics
    )


def _critic_candidate_navigation(
    artifact: dict[str, Any], tool_trace: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Bind semantic candidates to successful independent critic queries."""

    raw = artifact.get("semantic_navigation_candidates", [])
    if not isinstance(raw, list):
        return []
    result: list[dict[str, Any]] = []
    for candidate in raw:
        if not isinstance(candidate, dict):
            continue
        qualified = str(candidate.get("qualified_name", "")).strip()
        if not qualified:
            continue
        status = "not_queried"
        evidence_refs: list[str] = []
        symbol_evidence: dict[str, Any] | None = None
        for call in tool_trace:
            if call.get("name") != "find_symbol" or not call.get("complete"):
                continue
            arguments = call.get("arguments", {})
            if not isinstance(arguments, dict) or str(arguments.get("query", "")).strip() != qualified:
                continue
            evidence_refs = [
                str(value).strip()
                for value in call.get("evidence_refs", [])
                if str(value).strip()
            ]
            evidence = call.get("evidence")
            symbols = evidence.get("symbols", []) if isinstance(evidence, dict) else []
            exact = any(
                isinstance(item, dict)
                and str(item.get("qualified_name", "")).strip() == qualified
                for item in symbols
            )
            status = "confirmed" if exact else "queried_unresolved"
            if exact:
                matched = next(
                    (
                        item
                        for item in symbols
                        if isinstance(item, dict)
                        and str(item.get("qualified_name", "")).strip() == qualified
                    ),
                    None,
                )
                if isinstance(matched, dict):
                    symbol_evidence = {
                        "qualified_name": str(
                            matched.get("qualified_name", "")
                        ).strip(),
                        "file_path": str(matched.get("file_path", ""))
                        .replace("\\", "/")
                        .strip(),
                        "start_line": int(matched.get("start_line", 0) or 0),
                        "file_hash": str(matched.get("file_hash", ""))
                        .strip()
                        .lower(),
                    }
            break
        review_item = {
            "qualified_name": qualified,
            "status": status,
            "evidence_refs": evidence_refs,
        }
        if symbol_evidence is not None:
            review_item["symbol_evidence"] = symbol_evidence
        result.append(review_item)
    return result


def _critic_unknown_evidence_is_grounded(
    assessment: dict[str, Any],
    artifact: dict[str, Any],
    workspace: Workspace | None,
    tool_trace: Sequence[dict[str, Any]],
) -> bool:
    """Require unknown evidence to resolve to this review run."""
    tool_references: set[str] = set()
    for call in tool_trace:
        if not isinstance(call, dict) or not call.get(
            "complete", call.get("succeeded")
        ):
            continue
        references = call.get("evidence_refs", [])
        if not isinstance(references, list):
            continue
        tool_references.update(
            str(reference).strip()
            for reference in references
            if str(reference).strip()
        )
    artifact_anchors = set(_critic_relationship_anchors(artifact))
    affected_paths = {
        path.casefold()
        for path in _artifact_evidence_paths(artifact)
    }
    for raw_reference in assessment.get("evidence", []):
        reference = str(raw_reference).strip()
        if not reference:
            continue
        if reference in tool_references:
            return True
        normalized = reference.replace("\\", "/").casefold()
        if normalized in artifact_anchors:
            return True
        match = re.match(r"^(.+):(\d+)$", reference)
        if match is None:
            continue
        path = match.group(1).replace("\\", "/").strip()
        line = int(match.group(2))
        if path.casefold() not in affected_paths:
            continue
        if workspace is None:
            continue
        try:
            _snapshot, content = workspace.read_text(path, max_bytes=256_000)
        except (OSError, PolicyError):
            continue
        if 1 <= line <= len(content.splitlines()):
            return True
    return False


def _critic_relationship_anchors(artifact: dict[str, Any]) -> tuple[str, ...]:
    """Collect canonical symbols/paths the critic is expected to challenge."""
    anchors: list[str] = []
    for field in (
        "entry_points",
        "related_symbols",
        "file_nodes",
        "semantic_nodes",
        "execution_paths",
        "forward_execution_paths",
        "upstream_callers",
        "critical_relationships",
        "implementations",
    ):
        value = artifact.get(field, [])
        if not isinstance(value, list):
            continue
        for item in value:
            if isinstance(item, str):
                candidate = item
                candidates = (candidate,)
            elif isinstance(item, dict):
                candidates = tuple(
                    str(item.get(key, ""))
                    for key in ("qualified_name", "src_symbol", "dst_symbol", "file_path", "path")
                )
            else:
                candidates = ()
            for candidate in candidates:
                normalized = candidate.replace("\\", "/").strip().casefold()
                if normalized and normalized not in anchors:
                    anchors.append(normalized)
    return tuple(anchors)


def _critic_query_matches_anchors(query: str, anchors: Sequence[str]) -> bool:
    normalized = query.replace("\\", "/").strip().casefold()
    if not normalized:
        return False
    if any(normalized == anchor for anchor in anchors):
        return True
    if "." in normalized or "/" in normalized:
        return False
    matches = {
        anchor
        for anchor in anchors
        if anchor.rsplit("/", 1)[-1].rsplit(".", 1)[-1] == normalized
    }
    return len(matches) == 1


def _critic_tool_call_is_task_relevant(
    call: dict[str, Any], artifact: dict[str, Any]
) -> bool:
    """Bind the critic's minimum tool use to the supplied task model."""

    name = str(call.get("name", "")).strip()
    arguments = call.get("arguments")
    if not name or not isinstance(arguments, dict):
        return False
    anchors = list(_critic_relationship_anchors(artifact))
    candidates = artifact.get("semantic_navigation_candidates", [])
    if isinstance(candidates, list):
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            qualified_name = str(candidate.get("qualified_name", "")).strip().casefold()
            if qualified_name and qualified_name not in anchors:
                anchors.append(qualified_name)
    affected_paths = {
        _critic_normalized_path(path)
        for path in _artifact_evidence_paths(artifact)
    }
    affected_paths.discard("")

    if name == "read_file":
        path = _critic_normalized_path(arguments.get("path", ""))
        return bool(path and (path in affected_paths or path in anchors))
    if name == "git_history":
        paths = arguments.get("paths", [])
        return isinstance(paths, list) and any(
            (path := _critic_normalized_path(item))
            and (path in affected_paths or path in anchors)
            for item in paths
        )
    if name == "find_symbol":
        return _critic_query_matches_anchors(
            str(arguments.get("query", "")), anchors
        )
    if name == "find_relationships":
        return _critic_query_matches_anchors(
            str(arguments.get("symbol", "")), anchors
        )
    if name == "task_slice":
        slice_anchors = arguments.get("anchors", [])
        return isinstance(slice_anchors, list) and any(
            _critic_query_matches_anchors(str(item), anchors)
            for item in slice_anchors
        )
    if name == "search_code":
        query = str(arguments.get("query", "")).strip().casefold()
        if _critic_query_matches_anchors(query, anchors):
            return True
        query_terms = set(re.findall(r"[^\W\d_][\w.-]{2,}", query))
        task_terms = set(
            re.findall(
                r"[^\W\d_][\w.-]{2,}",
                str(artifact.get("task", "")).casefold(),
            )
        )
        generic_terms = {
            "bug",
            "change",
            "check",
            "code",
            "error",
            "feature",
            "find",
            "fix",
            "inspect",
            "issue",
            "trace",
            "update",
        }
        return bool((query_terms - generic_terms) & (task_terms - generic_terms))
    return False


def _critic_normalized_path(value: Any) -> str:
    path = str(value).replace("\\", "/").strip().casefold()
    while path.startswith("./"):
        path = path[2:]
    return path


def _critic_index_evidence_valid(
    call: dict[str, Any], evidence: dict[str, Any]
) -> bool:
    coverage = evidence.get("index_coverage")
    diagnostics = evidence.get("index_diagnostics")
    if (
        not isinstance(coverage, dict)
        or coverage.get("protocol") != "myagent-code-index-coverage-v1"
        or coverage.get("status") not in {"complete", "incomplete", "not_run"}
        or not isinstance(coverage.get("complete"), bool)
        or not isinstance(coverage.get("budget_exhausted"), bool)
        or not isinstance(diagnostics, list)
        or any(not isinstance(item, dict) for item in diagnostics)
    ):
        return False
    for key in (
        "candidate_file_count",
        "selected_file_count",
        "analyzed_file_count",
        "deferred_file_count",
        "skipped_file_count",
        "completed_file_count",
        "remaining_file_count",
    ):
        value = coverage.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            return False
    for key in (
        "priority_paths",
        "priority_paths_missing",
        "priority_paths_deferred",
        "deferred_file_sample",
    ):
        values = coverage.get(key)
        if not isinstance(values, list) or any(
            not isinstance(value, str) or not value.strip() for value in values
        ):
            return False
    if coverage["complete"] is True and coverage["status"] != "complete":
        return False
    if call.get("complete") is True and (
        coverage["complete"] is not True or diagnostics
    ):
        return False
    return True


def _critic_symbol_record_valid(symbol: Any) -> bool:
    if not isinstance(symbol, dict):
        return False
    qualified_name = symbol.get("qualified_name")
    file_path = symbol.get("file_path")
    start_line = symbol.get("start_line")
    file_hash = symbol.get("file_hash")
    return bool(
        isinstance(qualified_name, str)
        and qualified_name.strip()
        and isinstance(file_path, str)
        and file_path.strip()
        and isinstance(start_line, int)
        and not isinstance(start_line, bool)
        and start_line >= 1
        and isinstance(file_hash, str)
        and re.fullmatch(r"[0-9a-f]{64}", file_hash.strip().lower())
    )


def _critic_relationship_record_valid(relationship: Any) -> bool:
    if not isinstance(relationship, dict):
        return False
    line = relationship.get("line")
    confidence = relationship.get("confidence")
    file_hash = relationship.get("file_hash")
    return bool(
        all(
            isinstance(relationship.get(key), str)
            and str(relationship[key]).strip()
            for key in (
                "src_symbol",
                "dst_symbol",
                "edge_type",
                "file_path",
                "provenance",
            )
        )
        and isinstance(line, int)
        and not isinstance(line, bool)
        # Index/source locations are one-based.  Zero is a sentinel used by
        # a few non-source heuristics, but it cannot be independent graph
        # evidence for a critic or acceptance reviewer.
        and line >= 1
        and isinstance(file_hash, str)
        and re.fullmatch(r"[0-9a-f]{64}", file_hash.strip().lower())
        and isinstance(confidence, (int, float))
        and not isinstance(confidence, bool)
        and 0.0 <= float(confidence) <= 1.0
    )


def _critic_relationship_views_valid(
    call: dict[str, Any],
    evidence: dict[str, Any],
    relationships: Sequence[dict[str, Any]],
) -> bool:
    """Replay the shared relationship-purpose contract when it is present."""

    contract = evidence.get("relationship_view_contract")
    indexes = evidence.get("relationship_view_indexes")
    # Older persisted reviews predate the view contract.  Keep their schema
    # compatibility, while every newly produced critic record includes and is
    # fully checked against it.
    if contract is None and indexes is None:
        return True
    if contract != _RELATIONSHIP_VIEW_CONTRACT_VERSION or not isinstance(indexes, dict):
        return False
    if any(
        not isinstance(values, list)
        or any(
            not isinstance(index, int)
            or isinstance(index, bool)
            or index < 0
            or index >= len(relationships)
            for index in values
        )
        or len(values) != len(set(values))
        for values in indexes.values()
    ):
        return False
    arguments = call.get("arguments", {})
    if not isinstance(arguments, dict):
        return False
    if call.get("name") == "find_relationships":
        expected = _relationship_view_indexes(
            relationships,
            anchor=str(arguments.get("symbol", "")).strip(),
            direction=str(arguments.get("direction", "")).strip().lower(),
        )
    elif call.get("name") == "task_slice":
        raw_anchors = arguments.get("anchors", [])
        if not isinstance(raw_anchors, list):
            return False
        expected = _relationship_view_indexes(
            relationships,
            anchors=[str(item).strip() for item in raw_anchors if str(item).strip()][:10],
            direction=str(arguments.get("direction", "both")).strip().lower(),
            follow_runtime_flows=arguments.get("follow_runtime_flows") is True,
        )
    else:
        return False
    normalized = {
        str(purpose): [int(index) for index in values]
        for purpose, values in indexes.items()
    }
    return normalized == expected


def _critic_graph_source_blockers(
    calls: Sequence[dict[str, Any]], workspace: Workspace,
) -> list[str]:
    """Return blockers when persisted graph evidence no longer matches files.

    Relationship records are useful only while the source that produced their
    line/hash witness is unchanged.  Rechecking the referenced files is cheap
    compared with accepting a stale independent review and keeps this rule
    available to both the online critic and saved-review replay.
    """

    expected: dict[str, str] = {}
    records_by_path: dict[str, list[dict[str, Any]]] = {}
    blockers: list[str] = []
    for call in calls:
        if not call.get("complete") or call.get("name") not in {
            "find_symbol", "find_relationships", "task_slice",
        }:
            continue
        evidence = call.get("evidence")
        if not isinstance(evidence, dict):
            continue
        records: list[dict[str, Any]] = []
        for field in ("symbols", "relationships"):
            values = evidence.get(field, [])
            if isinstance(values, list):
                records.extend(item for item in values if isinstance(item, dict))
        for record in records:
            path = str(record.get("file_path", "")).replace("\\", "/").strip()
            digest = str(record.get("file_hash", "")).strip().lower()
            if not path or not digest:
                continue
            prior = expected.get(path)
            if prior is not None and prior != digest:
                blockers.append(
                    f"critic graph evidence has conflicting hashes for {path}"
                )
                continue
            expected[path] = digest
            records_by_path.setdefault(path, []).append(record)
    for path, digest in sorted(expected.items()):
        try:
            snapshot = workspace.snapshot(path)
            current = snapshot.sha256
        except Exception as exc:
            blockers.append(f"critic graph evidence source is unavailable: {path}: {exc}")
            continue
        if current != digest:
            blockers.append(
                f"critic graph evidence SHA-256 does not match current source: {path}"
            )
            continue
        try:
            total_lines = len(decode_text(snapshot.content or b"").splitlines())
        except Exception as exc:
            blockers.append(f"critic graph evidence source cannot be decoded: {path}: {exc}")
            continue
        for record in records_by_path.get(path, []):
            if "start_line" in record:
                line = record.get("start_line")
                if not isinstance(line, int) or isinstance(line, bool) or not 1 <= line <= total_lines:
                    blockers.append(
                        f"critic symbol evidence line is outside current source: {path}:{line}"
                    )
            if "line" in record:
                line = record.get("line")
                if not isinstance(line, int) or isinstance(line, bool) or not 1 <= line <= total_lines:
                    blockers.append(
                        f"critic relationship evidence line is outside current source: {path}:{line}"
                    )
    return list(dict.fromkeys(blockers))


def _critic_find_symbol_evidence_valid(
    call: dict[str, Any], evidence: dict[str, Any]
) -> bool:
    """Validate the bounded symbol result persisted by the critic."""

    if call.get("name") != "find_symbol" or evidence.get("purpose") != "find_symbol":
        return False
    arguments = call.get("arguments", {})
    query = str(arguments.get("query", "")).strip() if isinstance(arguments, dict) else ""
    symbols = evidence.get("symbols")
    result_count = evidence.get("result_count")
    truncated = evidence.get("truncated")
    if (
        not query
        or evidence.get("query") != query
        or not isinstance(symbols, list)
        or len(symbols) > 50
        or not isinstance(result_count, int)
        or isinstance(result_count, bool)
        or result_count != len(symbols)
        or not isinstance(truncated, bool)
        or not _critic_index_evidence_valid(call, evidence)
    ):
        return False
    expected_reference = f"critic-symbol:{query}:{result_count}"
    if expected_reference not in call.get("evidence_refs", []):
        return False
    return all(_critic_symbol_record_valid(symbol) for symbol in symbols)


def _critic_relationship_evidence_valid(
    call: dict[str, Any], evidence: dict[str, Any]
) -> bool:
    arguments = call.get("arguments", {})
    symbol = str(arguments.get("symbol", "")).strip() if isinstance(arguments, dict) else ""
    direction = (
        str(arguments.get("direction", "")).strip().lower()
        if isinstance(arguments, dict)
        else ""
    )
    relationships = evidence.get("relationships")
    result_count = evidence.get("result_count")
    truncated = evidence.get("truncated")
    if (
        call.get("name") != "find_relationships"
        or evidence.get("purpose") != "find_relationships"
        or not symbol
        or direction not in {"incoming", "outgoing", "both"}
        or evidence.get("symbol") != symbol
        or evidence.get("direction") != direction
        or not isinstance(relationships, list)
        or len(relationships) > 200
        or not isinstance(result_count, int)
        or isinstance(result_count, bool)
        or result_count != len(relationships)
        or not isinstance(truncated, bool)
        or not _critic_index_evidence_valid(call, evidence)
    ):
        return False
    expected_reference = (
        f"critic-relationships:{symbol}:{direction}:{result_count}"
    )
    return bool(
        expected_reference in call.get("evidence_refs", [])
        and all(
            _critic_relationship_record_valid(relationship)
            for relationship in relationships
        )
        and _critic_relationship_query_records_valid(call, relationships)
        and _critic_relationship_views_valid(call, evidence, relationships)
    )


def _critic_relationship_query_records_valid(
    call: dict[str, Any], relationships: Sequence[dict[str, Any]]
) -> bool:
    """Ensure a find_relationships result is actually scoped to its anchor.

    The relationship-view indexes classify returned edges, but they cannot
    detect an injected unrelated edge when the attacker edits both the raw
    rows and the indexes.  Replaying the query's endpoint predicate closes
    that gap while preserving qualified/short-name matching used by
    ``CodeIndex._incoming_relationship_match``.
    """

    arguments = call.get("arguments", {})
    if not isinstance(arguments, dict):
        return False
    anchor = str(arguments.get("symbol", "")).strip()
    direction = str(arguments.get("direction", "")).strip().lower()
    if not anchor or direction not in {"incoming", "outgoing", "both"}:
        return False
    short = anchor.rsplit(".", 1)[-1]

    def outgoing(value: Any) -> bool:
        text = str(value).strip()
        return text == anchor or text.startswith(anchor + ".")

    def incoming(value: Any, provenance: Any) -> bool:
        text = str(value).strip()
        if short != anchor:
            matched = text in {anchor, short}
        else:
            matched = text == anchor or text.endswith("." + anchor)
        # Match CodeIndex's builtin guard.  A short builtin witness is only
        # an incoming result when the queried anchor is the canonical builtin.
        if str(provenance).strip() == "python-ast:builtin" and not anchor.startswith("builtins."):
            return False
        return matched

    for relationship in relationships:
        if not isinstance(relationship, dict):
            return False
        has_outgoing = outgoing(relationship.get("src_symbol"))
        has_incoming = incoming(
            relationship.get("dst_symbol"), relationship.get("provenance", "")
        )
        if direction == "outgoing" and not has_outgoing:
            return False
        if direction == "incoming" and not has_incoming:
            return False
        if direction == "both" and not (has_outgoing or has_incoming):
            return False
    return True


def _critic_task_slice_evidence_valid(
    call: dict[str, Any], evidence: dict[str, Any]
) -> bool:
    arguments = call.get("arguments", {})
    raw_anchors = arguments.get("anchors", []) if isinstance(arguments, dict) else []
    if not isinstance(raw_anchors, list):
        return False
    anchors = [str(item).strip() for item in raw_anchors if str(item).strip()][:10]
    direction = str(arguments.get("direction", "both")).strip().lower()
    follow_runtime_flows = arguments.get("follow_runtime_flows", False)
    try:
        max_depth = min(max(int(arguments.get("max_depth", 3)), 0), 8)
        max_edges = min(max(int(arguments.get("max_edges", 100)), 1), 500)
    except (TypeError, ValueError):
        return False
    symbols = evidence.get("symbols")
    relationships = evidence.get("relationships")
    files = evidence.get("files")
    symbol_count = evidence.get("symbol_count")
    result_count = evidence.get("result_count")
    ambiguous_fields = (
        evidence.get("ambiguous_anchors"),
        evidence.get("ambiguous_endpoints"),
        evidence.get("unresolved_endpoints"),
    )
    if (
        call.get("name") != "task_slice"
        or evidence.get("purpose") != "task_slice"
        or not anchors
        or direction not in {"incoming", "outgoing", "both"}
        or not isinstance(follow_runtime_flows, bool)
        or evidence.get("anchors") != anchors
        or evidence.get("direction") != direction
        or evidence.get("follow_runtime_flows") is not follow_runtime_flows
        or evidence.get("max_depth") != max_depth
        or evidence.get("max_edges") != max_edges
        or not str(evidence.get("relationship_order", "")).strip()
        or not isinstance(symbols, list)
        or not isinstance(relationships, list)
        or not isinstance(files, list)
        or any(not isinstance(path, str) or not path.strip() for path in files)
        or not isinstance(symbol_count, int)
        or isinstance(symbol_count, bool)
        or symbol_count != len(symbols)
        or not isinstance(result_count, int)
        or isinstance(result_count, bool)
        or result_count != len(relationships)
        or not isinstance(evidence.get("truncated"), bool)
        or not isinstance(evidence.get("continuation_present"), bool)
        or evidence["continuation_present"] != evidence["truncated"]
        or any(not isinstance(value, list) for value in ambiguous_fields)
        or not _critic_index_evidence_valid(call, evidence)
    ):
        return False
    expected_files = sorted(
        {
            str(item.get("file_path", "")).replace("\\", "/").strip()
            for item in [*symbols, *relationships]
            if isinstance(item, dict) and str(item.get("file_path", "")).strip()
        }
    )
    expected_reference = (
        "critic-task-slice:"
        + ",".join(anchors)
        + f":{direction}:{int(follow_runtime_flows)}"
    )
    return bool(
        files == expected_files
        and expected_reference in call.get("evidence_refs", [])
        and all(_critic_symbol_record_valid(symbol) for symbol in symbols)
        and all(
            _critic_relationship_record_valid(relationship)
            for relationship in relationships
        )
        and _critic_relationship_views_valid(call, evidence, relationships)
    )


def _critic_candidate_navigation_matches_tool_calls(
    navigation: Sequence[dict[str, Any]], calls: Sequence[dict[str, Any]]
) -> bool:
    """Bind every persisted candidate result to this review's symbol evidence."""

    for item in navigation:
        qualified_name = str(item.get("qualified_name", "")).strip()
        status = str(item.get("status", "")).strip()
        references = {
            str(reference).strip()
            for reference in item.get("evidence_refs", [])
            if str(reference).strip()
        }
        matched_call: dict[str, Any] | None = None
        for call in calls:
            arguments = call.get("arguments", {})
            evidence = call.get("evidence")
            if (
                call.get("name") == "find_symbol"
                and isinstance(arguments, dict)
                and str(arguments.get("query", "")).strip() == qualified_name
                and isinstance(evidence, dict)
                and evidence.get("purpose") == "find_symbol"
                and references.intersection(
                    str(reference).strip()
                    for reference in call.get("evidence_refs", [])
                    if str(reference).strip()
                )
            ):
                matched_call = call
                break
        if matched_call is None:
            return False
        evidence = matched_call["evidence"]
        exact_symbols = [
            symbol
            for symbol in evidence["symbols"]
            if str(symbol.get("qualified_name", "")).strip() == qualified_name
        ]
        if status == "queried_unresolved":
            if exact_symbols:
                return False
            continue
        if status != "confirmed" or not exact_symbols:
            return False
        recorded_symbol = item.get("symbol_evidence")
        if not isinstance(recorded_symbol, dict) or not any(
            str(symbol.get("file_path", "")).replace("\\", "/").strip()
            == str(recorded_symbol.get("file_path", "")).replace("\\", "/").strip()
            and symbol.get("start_line") == recorded_symbol.get("start_line")
            and str(symbol.get("file_hash", "")).strip().lower()
            == str(recorded_symbol.get("file_hash", "")).strip().lower()
            for symbol in exact_symbols
        ):
            return False
    return True


def understanding_review_evidence_valid(
    artifact: Any,
    review: Any,
    *,
    require_tool_query: bool = True,
    require_directional_relationship_query: bool = True,
    require_source_context_audit: bool = False,
    required_reinvestigation: Sequence[str] = (),
    workspace: Workspace | None = None,
) -> bool:
    """Validate persisted critic evidence without trusting its pass flag."""

    if not isinstance(artifact, dict) or not isinstance(review, dict):
        return False
    boundary_errors = boundary_review_errors(artifact, review, workspace)
    if boundary_errors:
        return False
    # Candidate navigation is produced by the independent critic, then copied
    # into the persisted artifact by Runtime. Revalidate that binding during
    # report replay so editing the artifact cannot manufacture a confirmation
    # that was never present in the critic payload.
    candidate_blockers = _validate_semantic_navigation_evidence(
        artifact,
        require_candidate_review=True,
    )
    if candidate_blockers:
        return False
    candidates = artifact.get("semantic_navigation_candidates", [])
    if isinstance(candidates, list) and candidates:
        critic_navigation = review.get("candidate_navigation")
        persisted_navigation = artifact.get("candidate_navigation_review")
        if not isinstance(critic_navigation, list) or not isinstance(
            persisted_navigation, list
        ):
            return False
        if critic_navigation != persisted_navigation:
            return False
    finding_fields = (
        "missing_relationships",
        "unsupported_claims",
        "alternative_paths",
        "required_investigation",
    )
    if review.get("verdict") != "pass" or any(
        not isinstance(review.get(field), list) or review[field]
        for field in finding_fields
    ):
        return False
    assessments = review.get("unknowns_assessment")
    if not isinstance(assessments, list):
        return False
    assessed: dict[str, dict[str, Any]] = {}
    for item in assessments:
        if not isinstance(item, dict):
            return False
        unknown = str(item.get("unknown", "")).strip()
        impact = str(item.get("impact", "")).strip().lower()
        evidence = item.get("evidence")
        if (
            not unknown
            or unknown in assessed
            or impact not in {"blocking", "non_blocking"}
            or not isinstance(evidence, list)
            or any(not str(value).strip() for value in evidence)
            or impact == "blocking"
        ):
            return False
        assessed[unknown] = item
    required_unknowns = _unknowns_requiring_critic_assessment(
        artifact, review, workspace
    )
    if set(assessed) != required_unknowns:
        return False
    tool_usage = review.get("tool_usage")
    replay_calls = (
        tool_usage.get("calls", [])
        if isinstance(tool_usage, dict)
        else []
    )
    if any(
        not _critic_unknown_evidence_is_grounded(
            assessed[unknown], artifact, workspace, replay_calls
        )
        for unknown in required_unknowns
    ):
        return False
    supplied_non_blocking = {
        str(item).strip()
        for item in artifact.get("non_blocking_unknowns", [])
        if str(item).strip()
    }
    if any(
        unknown not in assessed
        or assessed[unknown].get("impact") != "non_blocking"
        or not assessed[unknown].get("evidence")
        for unknown in supplied_non_blocking
    ):
        return False

    reinvestigation = review.get("reinvestigation_assessment", [])
    if not isinstance(reinvestigation, list):
        return False
    reinvestigation_by_obligation: dict[str, dict[str, Any]] = {}
    for item in reinvestigation:
        if not isinstance(item, dict):
            return False
        obligation = str(item.get("obligation", "")).strip()
        key = obligation.casefold()
        status = str(item.get("status", "")).strip().lower()
        evidence = item.get("evidence")
        if (
            not obligation
            or key in reinvestigation_by_obligation
            or status not in {"resolved", "unresolved"}
            or not isinstance(evidence, list)
            or any(not str(value).strip() for value in evidence)
        ):
            return False
        reinvestigation_by_obligation[key] = item
    required_reinvestigation_map = {
        str(item).strip().casefold(): str(item).strip()
        for item in required_reinvestigation
        if str(item).strip()
    }
    if set(reinvestigation_by_obligation) != set(required_reinvestigation_map):
        return False
    if any(
        item.get("status") != "resolved" or not item.get("evidence")
        for item in reinvestigation_by_obligation.values()
    ):
        return False

    usage = review.get("tool_usage")
    if not isinstance(usage, dict):
        return False
    count = usage.get("count")
    limit = usage.get("limit")
    calls = usage.get("calls")
    if (
        not isinstance(count, int)
        or isinstance(count, bool)
        or not isinstance(limit, int)
        or isinstance(limit, bool)
        or not isinstance(calls, list)
        or count != len(calls)
        or count < 0
        or limit < count
    ):
        return False
    complete_calls: list[dict[str, Any]] = []
    for call in calls:
        if (
            not isinstance(call, dict)
            or not str(call.get("name", "")).strip()
            or not isinstance(call.get("arguments"), dict)
            or not isinstance(call.get("succeeded"), bool)
            or not isinstance(call.get("complete"), bool)
            or not isinstance(call.get("response_truncated"), bool)
            or not isinstance(call.get("evidence_refs"), list)
            or any(not str(value).strip() for value in call["evidence_refs"])
        ):
            return False
        evidence = call.get("evidence")
        if evidence is not None:
            if not isinstance(evidence, dict):
                return False
            purpose = evidence.get("purpose")
            if purpose == "read_file":
                if not critic_source_call_record_valid(call):
                    return False
            elif purpose == "find_symbol":
                if not _critic_find_symbol_evidence_valid(call, evidence):
                    return False
            elif purpose == "find_relationships":
                if not _critic_relationship_evidence_valid(call, evidence):
                    return False
            elif purpose == "task_slice":
                if not _critic_task_slice_evidence_valid(call, evidence):
                    return False
            elif purpose == "git_history":
                follow_renames = evidence.get("follow_renames")
                if (
                    call["name"] != "git_history"
                    or not isinstance(evidence.get("paths"), list)
                    or not evidence["paths"]
                    or any(not isinstance(path, str) or not path.strip() for path in evidence["paths"])
                    or len(evidence["paths"]) > 8
                    or follow_renames is not None
                    and not isinstance(follow_renames, bool)
                    or follow_renames is True
                    and len(evidence["paths"]) != 1
                    or not isinstance(evidence.get("max_count"), int)
                    or isinstance(evidence.get("max_count"), bool)
                    or not 1 <= evidence["max_count"] <= 20
                    or not re.fullmatch(r"[0-9a-f]{40}|unborn", str(evidence.get("repository_head", "")).lower())
                    or not isinstance(evidence.get("commits"), list)
                    or not isinstance(evidence.get("result_count"), int)
                    or isinstance(evidence.get("result_count"), bool)
                    or evidence["result_count"] != len(evidence["commits"])
                    or not isinstance(evidence.get("file_hashes"), dict)
                ):
                    return False
            else:
                return False
        elif call["name"] in {"find_symbol", "find_relationships", "task_slice", "git_history"}:
            return False
        if call["complete"]:
            if not call["succeeded"] or call["response_truncated"]:
                return False
            complete_calls.append(call)
    if (require_source_context_audit or "source_context_audit" in review
            or "source_context_protocol" in review or "critic_source_context_protocol" in artifact):
        if review.get("source_context_protocol") != _CRITIC_SOURCE_CONTEXT_PROTOCOL:
            return False
        artifact_protocol = artifact.get("critic_source_context_protocol")
        if artifact_protocol is not None and artifact_protocol != _CRITIC_SOURCE_CONTEXT_PROTOCOL:
            return False
        if critic_source_context_blockers(
            review.get("source_context_audit"), calls, artifact,
            _artifact_evidence_paths(artifact), workspace,
        ):
            return False
    if workspace is not None and _critic_graph_source_blockers(
        calls, workspace
    ):
        return False
    if require_tool_query and not complete_calls:
        return False
    if require_tool_query and not any(
        _critic_tool_call_is_task_relevant(call, artifact)
        for call in complete_calls
    ):
        return False
    if isinstance(candidates, list) and candidates and not _critic_candidate_navigation_matches_tool_calls(
        review["candidate_navigation"], complete_calls
    ):
        return False
    if require_directional_relationship_query:
        anchors = _critic_relationship_anchors(artifact)
        grounded_directions: set[str] = set()
        for call in complete_calls:
            arguments = call["arguments"]
            if call["name"] == "find_relationships":
                if not _critic_query_matches_anchors(
                    str(arguments.get("symbol", "")), anchors
                ):
                    continue
                direction = str(arguments.get("direction", "")).strip().lower()
            elif call["name"] == "task_slice":
                raw_slice_anchors = arguments.get("anchors", [])
                if not isinstance(raw_slice_anchors, list) or not any(
                    _critic_query_matches_anchors(str(item), anchors)
                    for item in raw_slice_anchors
                ):
                    continue
                direction = str(arguments.get("direction", "both")).strip().lower()
            else:
                continue
            if direction == "both":
                grounded_directions.update(("incoming", "outgoing"))
            elif direction in {"incoming", "outgoing"}:
                grounded_directions.add(direction)
        if grounded_directions != {"incoming", "outgoing"}:
            return False
    return True


def _unknowns_requiring_critic_assessment(
    artifact: dict[str, Any],
    review: dict[str, Any],
    workspace: Workspace | None,
) -> set[str]:
    """Return ordinary unknowns that a passing critic must classify.

    ``task_slice_bounds`` is the one exception: when a complete boundary
    review has passed, its impact decision is already represented by the
    boundary protocol and must not be duplicated in ``unknowns_assessment``.
    Every other artifact unknown remains part of the critic contract, including
    typed unresolved-state duties.
    """
    required = {
        str(value).strip()
        for field in ("unknowns", "blocking_unknowns", "non_blocking_unknowns")
        for value in artifact.get(field, [])
        if str(value).strip()
    }
    boundary_request = build_boundary_review(artifact, workspace)
    if (
        "task_slice_bounds" in required
        and boundary_request["obligations"]
        and isinstance(review.get("boundary_review"), dict)
    ):
        required.remove("task_slice_bounds")
    return required


def _contains_signal(text: str, keyword: str) -> bool:
    if keyword.isascii() and keyword.strip() == keyword:
        return re.search(rf"\b{re.escape(keyword)}\b", text) is not None
    return keyword in text


def _reads_cover_file(reads: Sequence[dict[str, Any]]) -> bool:
    ranges: list[tuple[int, int, int]] = []
    for item in reads:
        metadata = item.get("metadata", {})
        if not isinstance(metadata, dict) or metadata.get("response_truncated") is True:
            continue
        if metadata.get("complete") is True:
            return True
        start = metadata.get("start_line")
        end = metadata.get("end_line")
        total = metadata.get("total_lines")
        if not all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in (start, end, total)
        ):
            continue
        if start < 1 or end < start or total < 0:
            continue
        ranges.append((start, end, total))
    if not ranges:
        return False
    total_lines = ranges[0][2]
    if any(total != total_lines for _start, _end, total in ranges):
        return False
    next_line = 1
    for start, end, _total in sorted(ranges):
        if start > next_line:
            return False
        next_line = max(next_line, end + 1)
        if next_line > total_lines:
            return True
    return total_lines == 0


def _merge_directional_task_slices(
    forward: dict[str, Any], upstream: dict[str, Any]
) -> dict[str, Any]:
    """Build the task graph from monotonic downstream and upstream walks."""

    page_boundaries: list[dict[str, Any]] = []
    for direction, task_slice in (("outgoing", forward), ("incoming", upstream)):
        for boundary in task_slice.get("page_boundaries", []):
            if isinstance(boundary, dict):
                page_boundaries.append({**boundary, "direction": direction})
    coverage_values = [
        item.get("index_coverage")
        for item in (forward, upstream)
        if isinstance(item.get("index_coverage"), dict)
    ]
    index_coverage: dict[str, Any] | None = None
    if coverage_values:
        index_coverage = dict(coverage_values[0])
        for candidate in coverage_values[1:]:
            if candidate.get("complete") is not True:
                index_coverage["complete"] = False
                index_coverage["status"] = "incomplete"
            for field in (
                "candidate_file_count",
                "selected_file_count",
                "analyzed_file_count",
                "deferred_file_count",
                "skipped_file_count",
            ):
                try:
                    index_coverage[field] = max(
                        int(index_coverage.get(field, 0) or 0),
                        int(candidate.get(field, 0) or 0),
                    )
                except (TypeError, ValueError):
                    index_coverage[field] = 0
            for field in (
                "priority_paths_missing",
                "priority_paths_deferred",
                "deferred_file_sample",
            ):
                values = list(index_coverage.get(field, []))
                for value in candidate.get(field, []):
                    if value not in values:
                        values.append(value)
                index_coverage[field] = values
            if candidate.get("budget_exhausted") is True:
                index_coverage["budget_exhausted"] = True
    return {
        "anchors": list(
            dict.fromkeys(
                str(item)
                for task_slice in (forward, upstream)
                for item in task_slice.get("anchors", [])
            )
        ),
        "direction": "both",
        "symbols": _unique(
            [
                item
                for task_slice in (forward, upstream)
                for item in task_slice.get("symbols", [])
                if isinstance(item, dict)
            ]
        ),
        "relationships": _unique(
            [
                item
                for task_slice in (forward, upstream)
                for item in task_slice.get("relationships", [])
                if isinstance(item, dict)
            ]
        ),
        "files": sorted(
            {
                str(item)
                for task_slice in (forward, upstream)
                for item in task_slice.get("files", [])
                if str(item).strip()
            }
        ),
        "max_depth": max(
            int(forward.get("max_depth", 0)), int(upstream.get("max_depth", 0))
        ),
        "max_edges": max(
            int(forward.get("max_edges", 0)), int(upstream.get("max_edges", 0))
        ),
        "follow_runtime_flows": False,
        "relationship_order": TASK_SLICE_RELATIONSHIP_ORDER_VERSION,
        "truncated": bool(forward.get("truncated") or upstream.get("truncated")),
        "page_count": int(forward.get("page_count", 1))
        + int(upstream.get("page_count", 1)),
        "page_boundaries": page_boundaries,
        # Each directional continuation is retained separately in the artifact.
        "continuation_token": None,
        "ambiguous_anchors": _unique(
            [
                item
                for task_slice in (forward, upstream)
                for item in task_slice.get("ambiguous_anchors", [])
                if isinstance(item, dict)
            ]
        ),
        "ambiguous_endpoints": _unique(
            [
                item
                for task_slice in (forward, upstream)
                for item in task_slice.get("ambiguous_endpoints", [])
                if isinstance(item, dict)
            ]
        ),
        "navigation_ambiguities": _unique(
            [
                item
                for task_slice in (forward, upstream)
                for item in task_slice.get("navigation_ambiguities", [])
                if isinstance(item, dict)
            ]
        ),
        "navigation_ambiguity_count": sum(
            int(
                task_slice.get(
                    "navigation_ambiguity_count",
                    len(task_slice.get("navigation_ambiguities", [])),
                )
                or 0
            )
            for task_slice in (forward, upstream)
        ),
        "unresolved_endpoints": _unique(
            [
                item
                for task_slice in (forward, upstream)
                for item in task_slice.get("unresolved_endpoints", [])
                if isinstance(item, dict)
            ]
        ),
        "external_endpoints": _unique(
            [
                item
                for task_slice in (forward, upstream)
                for item in task_slice.get("external_endpoints", [])
                if isinstance(item, dict)
            ]
        ),
        "index_diagnostics": _unique(
            [
                item
                for task_slice in (forward, upstream)
                for item in task_slice.get("index_diagnostics", [])
                if isinstance(item, dict)
            ]
        ),
        "index_coverage": index_coverage,
    }


def _task_symbol_ownership_relationships(
    index: CodeIndex, symbols: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Retain direct ownership for selected symbols without walking siblings."""

    selected = {
        str(item.get("qualified_name", "")).strip()
        for item in symbols
        if str(item.get("qualified_name", "")).strip()
    }
    ownership: list[dict[str, Any]] = []
    for symbol in sorted(selected):
        for relationship in index.find_relationships(
            symbol, direction="incoming", limit=100, prioritize=True
        ):
            if (
                str(relationship.get("edge_type", "")).upper() == "DEFINES"
                and str(relationship.get("dst_symbol", "")) == symbol
            ):
                ownership.append(relationship)
    return _unique(ownership)


def _unique(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    result: list[dict[str, Any]] = []
    for record in records:
        key = json.dumps(record, sort_keys=True, ensure_ascii=False)
        if key not in seen:
            seen.add(key)
            result.append(record)
    return result


def _is_test_path(path: str) -> bool:
    return is_test_path(path)

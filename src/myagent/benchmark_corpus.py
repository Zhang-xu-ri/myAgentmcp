from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import tarfile
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Sequence

from myagent.benchmark import (
    EXTERNAL_RUNNER_PROTOCOL,
    _CODING_PRIMARY_CLAIM_METRICS,
    _run_process,
    BenchmarkManifest,
    ProcessSpec,
)
from myagent.benchmark_claims import DEFAULT_MINIMUM_PRIMARY_OBSERVATIONS
from myagent.benchmark_git import cleanup_pinned_worktree, materialize_pinned_worktree
from myagent.benchmark_refs import pinned_commit_sha
from myagent.code_index import CodeIndex
from myagent.errors import ConfigError, PolicyError
from myagent.index_records import CODE_INDEX_DERIVATION_VERSION
from myagent.processes import resolve_executable, sanitized_environment
from myagent.router import IntentRouter
from myagent.understanding_benchmark import (
    UNDERSTANDING_EXTERNAL_RUNNER_PROTOCOL,
    _UNDERSTANDING_PRIMARY_CLAIM_METRICS,
    UnderstandingBenchmarkManifest,
    UnderstandingGroundTruth,
)
from myagent.workspace import Workspace
from myagent.path_classification import is_test_path


CORPUS_PROTOCOL = "myagent-benchmark-corpus-v1"
REVIEW_WORKSPACE_PROTOCOL = "myagent-benchmark-review-workspace-v1"
REVIEW_WORKSPACE_AUDIT_PROTOCOL = "myagent-benchmark-review-workspace-audit-v1"
CODING_REVIEW_ATTESTATION_PROTOCOL = "myagent-coding-review-attestation-v1"
CODING_EVALUATOR_CALIBRATION_PROTOCOL = "myagent-coding-evaluator-calibration-v1"
CODING_EVALUATOR_FIX_VERIFICATION_PROTOCOL = "myagent-coding-evaluator-fix-verification-v1"
CANDIDATE_BASELINE_EVIDENCE_PROTOCOL = "myagent-candidate-baseline-evidence-v1"
CANDIDATE_BASELINE_CAPTURE_BATCH_PROTOCOL = (
    "myagent-candidate-baseline-capture-batch-v1"
)
CANDIDATE_BASELINE_CAPTURE_PLAN_PROTOCOL = (
    "myagent-candidate-baseline-capture-plan-v1"
)
CANDIDATE_BASELINE_ARTIFACT_KINDS = frozenset(
    {"command_output", "screenshot", "test_report", "trace"}
)
REPOSITORY_MERGE_BASE_RULE = "github-pr-merge-first-parent-v1"
REPOSITORY_SQUASH_BASE_RULE = "github-pr-squash-parent-v1"
REPOSITORY_DIRECT_COMMIT_BASE_RULE = "github-direct-commit-parent-v1"
REPOSITORY_BASE_RULES = frozenset(
    {
        REPOSITORY_MERGE_BASE_RULE,
        REPOSITORY_SQUASH_BASE_RULE,
        REPOSITORY_DIRECT_COMMIT_BASE_RULE,
    }
)
# Large compiler/runtime repositories can require more than a minute to walk
# every object reachable from a pinned commit.  The check remains fail-closed:
# this only gives the read-only Git traversal enough time to finish.
GIT_OBJECT_COMPLETENESS_TIMEOUT_SECONDS = 300
# Benchmark review needs to see generated/compiler sources that are larger than
# the interactive index's conservative 1 MB limit. This remains bounded to
# avoid treating arbitrary repository blobs as source.
BENCHMARK_INDEX_MAX_FILE_BYTES = 16_000_000
# A baseline may exist simultaneously as an archive, extracted regular files,
# and an index/database. Keep a small floor so tiny fixtures remain usable, but
# cap the extra diagnostic headroom for large repositories; later writes still
# fail closed if the estimate is incomplete.
REVIEW_STORAGE_MIN_HEADROOM_BYTES = 8 * 1024 * 1024
REVIEW_STORAGE_MAX_HEADROOM_BYTES = 128 * 1024 * 1024


def _plan_path(value: str | Path, base: str | Path) -> str:
    """Serialize a review-plan path, including across Windows drives.

    Keep normal references relative to the plan directory.  Windows cannot
    compute a relative path between different drive letters, though, and
    external C: captures with E: packet/evidence output are an intended
    low-system-disk workflow.  In that case retain an absolute path; plan
    readers already resolve both absolute and relative references.
    """

    resolved_value = Path(value).resolve()
    resolved_base = Path(base).resolve()
    try:
        return os.path.relpath(resolved_value, resolved_base)
    except ValueError:
        return str(resolved_value)
CORPUS_DIMENSIONS = frozenset(
    {
        "api",
        "async_event",
        "cache",
        "config",
        "database",
        "execution_path",
        "exception",
        "frontend_backend",
        "cross_layer_path",
        "behavioral_readback",
        "implementation",
        "root_cause",
        "state_flow",
        "test_mapping",
    }
)
PROVENANCE_SOURCES = frozenset(
    {"bug_report", "commit", "issue", "manual_reproduction", "pull_request"}
)
_DIMENSION_RELATIONSHIP_REQUIREMENTS = {
    # Each tuple item is one required group; an edge from every group must be
    # present. Most dimensions have one alternative group. A frontend/backend
    # case needs evidence on both sides of the endpoint boundary.
    "api": (frozenset({"API_CALLS", "ROUTES_TO"}),),
    "async_event": (frozenset({"ASYNC_CALLS", "CONSUMES", "PUBLISHES"}),),
    "cache": (frozenset({"INVALIDATES_CACHE", "READS_CACHE", "WRITES_CACHE"}),),
    "config": (frozenset({"USES_CONFIG"}),),
    "database": (frozenset({"READS_DB", "WRITES_DB"}),),
    "exception": (frozenset({"HANDLES", "RAISES"}),),
    "frontend_backend": (
        frozenset({"API_CALLS"}),
        frozenset({"ROUTES_TO"}),
    ),
    "implementation": (frozenset({"IMPLEMENTS", "INHERITS", "OVERRIDES"}),),
}
_DIMENSION_TRUTH_FIELDS = {
    "root_cause": "root_cause_ids",
    "state_flow": "state_flow",
    "test_mapping": "tests",
}

# These are reviewer duties, not analyzer conclusions. Every item starts in
# ``pending`` so a missing model guess cannot be mistaken for NOT_APPLICABLE.
_REVIEW_CHECKLIST_DUTIES = (
    ("symptom", "task/user-visible behavior", ()),
    ("entry_points", "entry point and initial anchors", ("symbols",)),
    ("forward_execution_path", "directional forward execution path", ("forward_execution_paths",)),
    ("upstream_callers", "upstream callers and alternate entry paths", ("upstream_callers",)),
    ("state_reads_writes", "state reads and writes", ("state_flow",)),
    ("alternative_implementations", "alternative implementations and overrides", ("symbols", "relationships")),
    ("exception_paths", "exception raising and handling paths", ("relationships",)),
    ("async_paths", "async/event publish and consume paths", ("relationships",)),
    ("persistence", "database or other persistence effects", ("relationships",)),
    ("cache", "cache reads, writes, and invalidation", ("relationships",)),
    ("frontend_api", "frontend/API boundary and route mapping", ("relationships",)),
    ("tests", "tests that cover the traced behavior", ("tests",)),
    ("root_cause", "evidence-backed root-cause hypothesis", ("root_cause_ids",)),
    ("cross_layer_path", "ordered cross-layer execution chain", ("cross_layer_paths",)),
    ("behavioral_readback", "write-then-readback over one shared resource", ("behavioral_readbacks",)),
    ("unknowns", "remaining unknowns and whether they affect the task", ()),
)

_DIMENSION_CHECKLIST_REQUIREMENTS = {
    "api": {"frontend_api"},
    "async_event": {"async_paths"},
    "cache": {"cache"},
    "config": {"unknowns"},
    "database": {"persistence"},
    "exception": {"exception_paths"},
    "frontend_backend": {"frontend_api", "cross_layer_path"},
    "implementation": {"alternative_implementations"},
    "root_cause": {"root_cause"},
    "state_flow": {"state_reads_writes"},
    "test_mapping": {"tests"},
    "cross_layer_path": {"cross_layer_path"},
    "behavioral_readback": {"behavioral_readback"},
}


def _review_checklist(kind: str, task: str, dimensions: Sequence[str]) -> list[dict[str, Any]]:
    """Create unresolved human-review duties without deriving any truth."""

    normalized_dimensions = {str(item).strip().lower() for item in dimensions}
    required = {
        "symptom",
        "entry_points",
        "forward_execution_path",
        "upstream_callers",
        "tests",
    }
    if kind == "understanding":
        for dimension in normalized_dimensions:
            required.update(_DIMENSION_CHECKLIST_REQUIREMENTS.get(dimension, ()))
    checklist: list[dict[str, Any]] = []
    for duty, description, truth_fields in _REVIEW_CHECKLIST_DUTIES:
        checklist.append(
            {
                "id": duty,
                "description": description,
                "required_by_case": duty in required,
                "status": "pending",
                "allowed_statuses": ["covered", "not_applicable"],
                "human_ground_truth_required": True,
                "ground_truth_fields": list(truth_fields),
                "evidence": [],
                # Packet evidence is deliberately separate from the human
                # evidence field used by reviewed ground truth. These refs
                # point only to bounded static candidates.
                "evidence_refs": [],
                "missing_evidence": ["independent_human_trace"],
                "reviewer_action": "Inspect the pinned baseline and record externally sourced evidence.",
                "note": "",
            }
        )
    return checklist


def _audit_ground_truth_checklist(value: Any, blockers: list[str]) -> None:
    """Require explicit, evidenced reviewer decisions for every draft duty."""

    if not isinstance(value, list):
        blockers.append("ground_truth.review_checklist must be an array")
        return
    expected = {duty for duty, _description, _fields in _REVIEW_CHECKLIST_DUTIES}
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, dict):
            blockers.append("ground_truth.review_checklist entries must be objects")
            continue
        duty = item.get("id")
        if not isinstance(duty, str) or duty not in expected or duty in seen:
            blockers.append("ground_truth.review_checklist contains an unknown or duplicate duty")
            continue
        seen.add(duty)
        status = item.get("status")
        if status not in ("covered", "not_applicable"):
            blockers.append(f"review_checklist.{duty} must be covered or not_applicable")
            continue
        evidence = item.get("evidence")
        if not isinstance(evidence, list) or not evidence or any(
            not isinstance(reference, str) or not reference.strip() for reference in evidence
        ):
            blockers.append(f"review_checklist.{duty} requires non-empty human evidence references")
        elif any(
            not _valid_human_evidence_reference(reference)
            for reference in evidence
        ):
            blockers.append(
                f"review_checklist.{duty} evidence references must identify an external, auditable source"
            )
        if status == "not_applicable" and not str(item.get("note", "")).strip():
            blockers.append(f"review_checklist.{duty} not_applicable requires a reason")
        if any(key in item for key in ("static_candidate_evidence", "static_candidate_only")):
            blockers.append(f"review_checklist.{duty} cannot contain static candidate evidence")
    if seen != expected:
        blockers.append(
            "ground_truth.review_checklist must include every investigation duty: "
            + ", ".join(sorted(expected - seen))
        )


def _valid_human_evidence_reference(value: Any) -> bool:
    """Reject local placeholders that cannot identify independently auditable evidence."""

    reference = str(value).strip()
    if not reference or reference.casefold().startswith("manual://"):
        return False
    if reference.casefold().startswith(("candidate://", "static://", "packet://")):
        return False
    return bool(re.match(r"^(https?://|file://|git://|issue://|pr://|commit://|[A-Za-z0-9_.-]+:)", reference, re.I))


def _audit_human_evidence_manifest(
    value: Any,
    *,
    ground_truth: Mapping[str, Any],
    corpus_directory: Path,
    repository: Path,
    blockers: list[str],
) -> None:
    """Validate the local evidence manifest without judging reviewer claims."""

    if value is None:
        blockers.append("ground_truth.human_evidence_manifest is required")
        return
    if not isinstance(value, Mapping):
        blockers.append("ground_truth.human_evidence_manifest must be an object")
        return
    protocol = str(value.get("protocol", "")).strip()
    if protocol != "myagent-human-evidence-manifest-v1":
        blockers.append(
            "ground_truth.human_evidence_manifest.protocol must be myagent-human-evidence-manifest-v1"
        )
    entries = value.get("entries")
    if not isinstance(entries, list) or not entries:
        blockers.append("ground_truth.human_evidence_manifest.entries must be non-empty")
        return
    seen: set[str] = set()
    referenced_ids: set[str] = set()
    for field_name in ("review_checklist", "task_analysis_review"):
        checklist = ground_truth.get(field_name)
        if not isinstance(checklist, list):
            continue
        for item in checklist:
            if not isinstance(item, Mapping) or not isinstance(item.get("evidence"), list):
                continue
            for reference in item["evidence"]:
                if isinstance(reference, str):
                    match = re.match(r"^(?:evidence|file)://([A-Za-z0-9_.-]+)(?:#.*)?$", reference.strip(), re.I)
                    if match:
                        referenced_ids.add(match.group(1))
    for index, entry in enumerate(entries, 1):
        if not isinstance(entry, Mapping):
            blockers.append(f"human_evidence_manifest entry {index} must be an object")
            continue
        evidence_id = str(entry.get("id", "")).strip()
        path_value = str(entry.get("path", "")).strip()
        digest = str(entry.get("sha256", "")).strip().lower()
        kind = str(entry.get("kind", "")).strip().lower()
        if not evidence_id or evidence_id in seen:
            blockers.append(f"human_evidence_manifest entry {index} has duplicate or empty id")
            continue
        seen.add(evidence_id)
        if evidence_id not in referenced_ids:
            blockers.append(
                f"human_evidence_manifest entry {evidence_id} is not referenced by a review obligation"
            )
        if not path_value:
            blockers.append(f"human_evidence_manifest entry {index} requires path")
            continue
        if kind not in {"issue", "pr", "commit", "reproduction", "review_notes"}:
            blockers.append(f"human_evidence_manifest entry {evidence_id} has unsupported kind")
        path = Path(path_value)
        path = (path if path.is_absolute() else corpus_directory / path).resolve()
        try:
            path.relative_to(repository)
        except ValueError:
            pass
        else:
            blockers.append(f"human_evidence_manifest entry {evidence_id} is inside the benchmark repository")
        if not path.is_file():
            blockers.append(f"human_evidence_manifest entry {evidence_id} path does not exist")
        elif not re.fullmatch(r"[0-9a-f]{64}", digest) or _path_digest(path) != digest:
            blockers.append(f"human_evidence_manifest entry {evidence_id} sha256 does not match content")


def _audit_authored_ground_truth(
    value: Mapping[str, Any],
    blockers: list[str],
    *,
    corpus_directory: Path | None = None,
    repository: Path | None = None,
) -> None:
    """Reject candidate markers and require explicit human evidence bindings."""

    # Legacy hand-authored cases remain readable for diagnostics, but a
    # repository-capture case must opt into the checklist before it can be
    # treated as empirical evidence. The caller marks that boundary explicitly
    # so old non-corpus fixtures are not silently upgraded or rejected.
    if not (
        value.get("review_checklist_protocol") == "myagent-review-checklist-v1"
        or value.get("review_checklist_required") is True
    ):
        return
    if value.get("human_verified") is not True:
        blockers.append("ground_truth.human_verified must be true")
    if value.get("static_candidate_only") is True:
        blockers.append("ground_truth must remove static_candidate_only")
    source = value.get("static_candidate_source")
    if isinstance(source, Mapping):
        blockers.append("ground_truth must remove static_candidate_source")
    checklist = value.get("review_checklist")
    _audit_ground_truth_checklist(checklist, blockers)
    if corpus_directory is not None and repository is not None:
        _audit_human_evidence_manifest(
            value.get("human_evidence_manifest"),
            ground_truth=value,
            corpus_directory=corpus_directory,
            repository=repository,
            blockers=blockers,
        )
    analysis = value.get("task_analysis_review")
    if not isinstance(analysis, list):
        blockers.append("ground_truth.task_analysis_review must be an array")


def _require_review_checklist_for_captured_case(
    case: Mapping[str, Any], blockers: list[str]
) -> None:
    """Require the authored checklist on captured repository benchmark cases."""

    if not isinstance(case.get("candidate_source"), Mapping):
        return
    truth = case.get("ground_truth")
    if not isinstance(truth, Mapping):
        return
    if truth.get("review_checklist_protocol") != "myagent-review-checklist-v1":
        blockers.append(
            "captured repository ground truth requires review_checklist_protocol"
        )


def _audit_ground_truth_candidate_stripping(
    value: Mapping[str, Any], blockers: list[str]
) -> None:
    """Prevent reviewer drafts from retaining candidate-only navigation fields."""

    if value.get("static_candidate_only") is True:
        blockers.append("ground truth contains static candidate markers")
    for key in ("static_candidate_source", "candidate_fields", "candidate_navigation_evidence"):
        if key in value:
            blockers.append(f"ground truth must remove candidate field {key}")


def _review_checklist_summary(case: Mapping[str, Any]) -> dict[str, Any]:
    """Return machine-readable checklist progress for review-plan consumers."""

    truth = case.get("ground_truth")
    if not isinstance(truth, dict):
        return {
            "required": False,
            "present": False,
            "complete": False,
            "status": "missing",
            "total": 0,
            "covered": 0,
            "not_applicable": 0,
            "pending": 0,
            "invalid": 0,
            "missing_evidence": 0,
        }
    protocol = truth.get("review_checklist_protocol")
    required = protocol == "myagent-review-checklist-v1" or truth.get(
        "review_checklist_required"
    ) is True
    checklist = truth.get("review_checklist")
    if not isinstance(checklist, list):
        return {
            "required": required,
            "present": False,
            "complete": False,
            "status": "missing",
            "total": 0,
            "covered": 0,
            "not_applicable": 0,
            "pending": 0,
            "invalid": 0,
            "missing_evidence": 0,
        }
    counts = {"covered": 0, "not_applicable": 0, "pending": 0, "invalid": 0}
    missing_evidence = 0
    expected = {duty for duty, _description, _fields in _REVIEW_CHECKLIST_DUTIES}
    seen: set[str] = set()
    for item in checklist:
        if not isinstance(item, dict):
            counts["invalid"] += 1
            continue
        duty = str(item.get("id", ""))
        status = str(item.get("status", "")).strip().lower()
        if duty not in expected or duty in seen or status not in counts:
            counts["invalid"] += 1
        else:
            seen.add(duty)
            counts[status] += 1
        evidence = item.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            missing_evidence += 1
    missing_duties = len(expected - seen)
    if missing_duties:
        counts["invalid"] += missing_duties
    complete = (
        bool(checklist)
        and counts["invalid"] == 0
        and counts["pending"] == 0
        and missing_evidence == 0
        and (not required or len(checklist) == len(expected))
    )
    return {
        "required": required,
        "present": True,
        "complete": complete,
        "status": "complete" if complete else "pending",
        "total": len(checklist),
        **counts,
        "missing_evidence": missing_evidence,
    }


def _task_analysis_review_summary(case: Mapping[str, Any]) -> dict[str, Any]:
    """Return progress for the independent Task Analyzer review section.

    This is a read-only progress view. It derives the expected dimensions from
    the deterministic router contract and never treats static packet output as
    reviewer evidence.
    """

    truth = case.get("ground_truth")
    if not isinstance(truth, dict):
        return {
            "required": False,
            "present": False,
            "complete": False,
            "status": "missing",
            "total": 0,
            "covered": 0,
            "not_applicable": 0,
            "pending": 0,
            "invalid": 0,
            "missing_evidence": 0,
            "pending_dimensions": [],
            "missing_dimensions": [],
            "invalid_dimensions": [],
        }
    required = truth.get("task_analysis_review_protocol") == (
        "myagent-task-analysis-review-v1"
    )
    task = str(case.get("task", "")).strip()
    expected = {
        str(item.get("dimension", "")).strip()
        for item in _task_analysis_review_obligations(IntentRouter().analyze(task))
        if str(item.get("dimension", "")).strip()
    }
    review = truth.get("task_analysis_review")
    if not isinstance(review, list):
        return {
            "required": required,
            "present": False,
            "complete": not required,
            "status": "not_required" if not required else "missing",
            "total": len(expected),
            "covered": 0,
            "not_applicable": 0,
            "pending": 0,
            "invalid": 0,
            "missing_evidence": 0,
            "pending_dimensions": sorted(expected),
            "missing_dimensions": sorted(expected),
            "invalid_dimensions": [],
        }

    counts = {"covered": 0, "not_applicable": 0, "pending": 0, "invalid": 0}
    missing_evidence = 0
    seen: set[str] = set()
    pending_dimensions: set[str] = set()
    invalid_dimensions: set[str] = set()
    for item in review:
        if not isinstance(item, dict):
            counts["invalid"] += 1
            continue
        dimension = str(item.get("dimension", "")).strip()
        status = str(item.get("status", "")).strip().lower()
        valid_identity = dimension in expected and dimension not in seen
        if not valid_identity or status not in counts:
            counts["invalid"] += 1
            if dimension:
                invalid_dimensions.add(dimension)
        else:
            seen.add(dimension)
            counts[status] += 1
            if status == "pending":
                pending_dimensions.add(dimension)
        evidence = item.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            missing_evidence += 1
        if status == "not_applicable" and not str(item.get("note", "")).strip():
            counts["invalid"] += 1
            if dimension:
                invalid_dimensions.add(dimension)

    missing_dimensions = expected - seen
    pending_dimensions.update(missing_dimensions)
    complete = not required or bool(
        review
        and counts["invalid"] == 0
        and counts["pending"] == 0
        and missing_evidence == 0
        and not missing_dimensions
        and len(review) == len(expected)
    )
    return {
        "required": required,
        "present": True,
        "complete": complete,
        "status": "not_required" if not required else ("complete" if complete else "pending"),
        "total": len(expected),
        "covered": counts["covered"],
        "not_applicable": counts["not_applicable"],
        "pending": counts["pending"],
        "invalid": counts["invalid"],
        "missing_evidence": missing_evidence,
        "pending_dimensions": sorted(pending_dimensions),
        "missing_dimensions": sorted(missing_dimensions),
        "invalid_dimensions": sorted(invalid_dimensions),
    }


def _attach_static_checklist_candidates(
    checklist: list[dict[str, Any]], graph: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Attach bounded graph candidates while preserving human-only status.

    The returned values are navigation aids. They intentionally carry no
    ``covered``/``not_applicable`` decision and are never copied to corpus
    truth by the inspection command.
    """

    forward = [item for item in graph.get("forward_relationships", []) if isinstance(item, dict)]
    upstream = [item for item in graph.get("upstream_relationships", []) if isinstance(item, dict)]
    all_edges = _merge_records(forward, upstream)
    semantic_nodes = [item for item in graph.get("semantic_nodes", []) if isinstance(item, dict)]
    semantic_candidates = [
        item
        for item in graph.get("semantic_navigation_candidates", [])
        if isinstance(item, dict)
    ]
    anchors = [str(item) for item in graph.get("initial_anchors", []) if str(item).strip()]
    tests = [str(item) for item in graph.get("candidate_tests", []) if str(item).strip()]

    edge_groups = {
        "forward_execution_path": (forward, {"CALLS", "API_CALLS", "ROUTES_TO", "ASYNC_CALLS", "PUBLISHES", "CONSUMES"}),
        "upstream_callers": (upstream, {"CALLS", "REFERENCES", "API_CALLS", "ROUTES_TO", "ASYNC_CALLS"}),
        "state_reads_writes": (all_edges, {"READS_STATE", "WRITES_STATE"}),
        "alternative_implementations": (all_edges, {"INHERITS", "IMPLEMENTS", "OVERRIDES"}),
        "exception_paths": (all_edges, {"RAISES", "HANDLES"}),
        "async_paths": (all_edges, {"ASYNC_CALLS", "PUBLISHES", "CONSUMES", "BINDS_EVENT"}),
        "persistence": (all_edges, {"READS_DB", "WRITES_DB"}),
        "cache": (all_edges, {"READS_CACHE", "WRITES_CACHE", "INVALIDATES_CACHE"}),
        "frontend_api": (all_edges, {"API_CALLS", "ROUTES_TO"}),
    }
    for item in checklist:
        duty = str(item.get("id", ""))
        candidates: list[dict[str, Any]] = []
        if duty == "symptom":
            text = str(graph.get("anchor_text", "")).strip()
            if text:
                candidates.append({"kind": "task_text", "value": text})
        elif duty == "entry_points":
            candidates.extend(
                {"kind": "symbol", "value": anchor, "source": "initial_anchor"}
                for anchor in anchors
            )
            candidates.extend(
                {
                    "kind": "symbol",
                    "value": str(node.get("qualified_name", "")),
                    "path": str(node.get("file_path", "")),
                    "line": node.get("start_line"),
                    "source": "static_task_slice",
                }
                for node in semantic_nodes[:20]
                if str(node.get("qualified_name", "")).strip()
            )
            candidates.extend(
                {
                    "kind": "semantic_symbol_candidate",
                    "value": str(candidate.get("qualified_name", "")),
                    "path": str(candidate.get("file_path", "")),
                    "line": candidate.get("start_line"),
                    "matched_terms": list(candidate.get("matched_terms", [])),
                    "source": str(
                        candidate.get("source") or "natural_language_symbol_match"
                    ),
                }
                for candidate in semantic_candidates[:20]
                if str(candidate.get("qualified_name", "")).strip()
            )
        elif duty == "tests":
            candidates.extend({"kind": "test_path", "value": path} for path in tests[:50])
        elif duty in {"cross_layer_path", "behavioral_readback"}:
            # Keep these structured claims human-authored. Surface only the
            # raw edges that a reviewer may follow, never a synthetic chain.
            candidates.extend(
                {"kind": "relationship", **_review_edge_reference(edge)}
                for edge in forward[:80]
            )
        elif duty == "root_cause":
            candidates = []
        elif duty == "unknowns":
            candidates.extend(
                {"kind": "ambiguity", **dict(value)}
                for value in graph.get("ambiguous_endpoints", [])
                if isinstance(value, dict)
            )
            candidates.extend(
                {"kind": "unresolved", **dict(value)}
                for value in graph.get("unresolved_endpoints", [])
                if isinstance(value, dict)
            )
            if graph.get("truncated"):
                candidates.append({"kind": "truncated_slice", "value": True})
        elif duty in edge_groups:
            source_edges, types = edge_groups[duty]
            candidates.extend(
                {"kind": "relationship", **_review_edge_reference(edge)}
                for edge in source_edges
                if str(edge.get("edge_type", "")).upper() in types
            )
        bounded_candidates = candidates[:80]
        for candidate in bounded_candidates:
            candidate["evidence_id"] = _static_candidate_evidence_id(duty, candidate)
        item["static_candidate_evidence"] = bounded_candidates
        item["evidence_refs"] = [
            str(candidate["evidence_id"])
            for candidate in bounded_candidates
            if str(candidate.get("evidence_id", "")).strip()
        ]
        item["candidate_evidence_refs"] = list(item["evidence_refs"])
        item["static_candidate_count"] = len(candidates)
        item["static_candidate_only"] = True
        if bounded_candidates:
            item["missing_evidence"] = ["independent_human_trace"]
            item["reviewer_action"] = (
                "Inspect the candidate references in the pinned baseline, then replace them "
                "with externally sourced human evidence."
            )
        else:
            item["missing_evidence"] = ["human_evidence_or_not_applicable_decision"]
            item["reviewer_action"] = (
                "Determine whether this duty applies; if it does, trace it manually, "
                "otherwise record a justified not_applicable decision."
            )
    return checklist


def _static_graph_next_actions(graph: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Expose incomplete static-graph conditions as reviewer obligations.

    A review packet is allowed to contain bounded candidates, but it must not
    look complete when graph expansion was ambiguous or truncated.  These
    actions are guidance only; they never promote candidates into truth.
    """

    actions: list[dict[str, Any]] = []
    semantic_candidates = [
        item
        for item in graph.get("semantic_navigation_candidates", [])
        if isinstance(item, dict)
        and str(item.get("qualified_name", "")).strip()
    ]
    if semantic_candidates:
        actions.append(
            {
                "action": "investigate_semantic_navigation_candidates",
                "reason": (
                    "Natural-language matching found navigation candidates, not verified task anchors. "
                    "The reviewer must inspect each candidate in the pinned baseline and its relationships "
                    "before deciding whether it belongs in the manually authored ground truth."
                ),
                "count": len(semantic_candidates),
                "candidate_only": True,
                "sample": [
                    {
                        "qualified_name": str(item.get("qualified_name", "")),
                        "file_path": str(item.get("file_path", "")),
                        "start_line": item.get("start_line"),
                        "matched_terms": [
                            str(term)
                            for term in item.get("matched_terms", [])
                            if str(term).strip()
                        ][:8],
                    }
                    for item in semantic_candidates[:12]
                ],
            }
        )
    index_diagnostics = [
        item
        for item in graph.get("index_diagnostics", [])
        if isinstance(item, dict) and str(item.get("path", "")).strip()
    ]
    if index_diagnostics:
        actions.append(
            {
                "action": "resolve_index_diagnostics",
                "reason": (
                    "One or more files in the task slice could not be analyzed. "
                    "Repair the analyzer/input and rerun static graph derivation; "
                    "do not treat the incomplete graph as ground truth."
                ),
                "count": len(index_diagnostics),
                "candidate_only": False,
                "diagnostics": [
                    {
                        "path": str(item.get("path", "")),
                        "language": str(item.get("language", "")),
                        "phase": str(item.get("phase", "")),
                        "error_type": str(item.get("error_type", "")),
                        "message": str(item.get("message", ""))[:240],
                        "analyzer": str(item.get("analyzer", "")),
                    }
                    for item in index_diagnostics[:20]
                ],
            }
        )
    index_coverage = graph.get("index_coverage")
    if isinstance(index_coverage, dict) and index_coverage.get("complete") is not True:
        deferred = int(index_coverage.get("deferred_file_count", 0) or 0)
        skipped = int(index_coverage.get("skipped_file_count", 0) or 0)
        budget_exhausted = bool(index_coverage.get("budget_exhausted"))
        actions.append(
            {
                "action": "complete_index_coverage",
                "reason": (
                    "The repository index was produced with incomplete file coverage. "
                    "Inspect the deferred/skipped paths or rerun with a larger budget; "
                    "do not treat the partial graph as complete task understanding."
                ),
                "count": deferred + skipped + (1 if budget_exhausted else 0),
                "candidate_only": False,
                "coverage": {
                    "status": str(index_coverage.get("status", "incomplete")),
                    "candidate_file_count": int(
                        index_coverage.get("candidate_file_count", 0) or 0
                    ),
                    "selected_file_count": int(
                        index_coverage.get("selected_file_count", 0) or 0
                    ),
                    "deferred_file_count": deferred,
                    "skipped_file_count": skipped,
                    "max_files": index_coverage.get("max_files"),
                    "budget_exhausted": budget_exhausted,
                    "priority_paths_missing": list(
                        index_coverage.get("priority_paths_missing", [])
                    )[:20],
                    "priority_paths_deferred": list(
                        index_coverage.get("priority_paths_deferred", [])
                    )[:20],
                    "deferred_file_sample": list(
                        index_coverage.get("deferred_file_sample", [])
                    )[:20],
                },
            }
        )
    previews = [
        item
        for item in graph.get("candidate_relationship_previews", [])
        if isinstance(item, dict)
        and item.get("candidate_only") is True
        and str(item.get("qualified_name", "")).strip()
    ]
    if previews:
        actions.append(
            {
                "action": "inspect_candidate_relationship_previews",
                "reason": (
                    "Candidate-only relationship previews are navigation evidence, not verified paths. "
                    "Inspect their direct edges and ambiguity boundaries before selecting any relationship "
                    "for human ground truth."
                ),
                "count": len(previews),
                "candidate_only": True,
                "sample": [
                    {
                        "evidence_id": _static_preview_evidence_id(item),
                        "qualified_name": str(item.get("qualified_name", "")),
                        "forward_edge_count": len(item.get("forward_relationships", [])),
                        "upstream_edge_count": len(item.get("upstream_relationships", [])),
                        "ambiguous_endpoint_count": len(item.get("ambiguous_endpoints", [])),
                        "unresolved_endpoint_count": len(item.get("unresolved_endpoints", [])),
                    }
                    for item in previews[:8]
                ],
            }
        )
    ambiguous = [
        item for item in graph.get("ambiguous_endpoints", []) if isinstance(item, dict)
    ]
    if ambiguous:
        actions.append(
            {
                "action": "resolve_ambiguous_relationship_endpoints",
                "reason": (
                    "Static expansion found multiple possible relationship endpoints; "
                    "the reviewer must select or reject each relevant path manually."
                ),
                "count": len(ambiguous),
                "sample": [
                    str(item.get("endpoint") or item.get("src_symbol") or "")
                    for item in ambiguous[:12]
                ],
            }
        )
    unresolved = [
        item for item in graph.get("unresolved_endpoints", []) if isinstance(item, dict)
    ]
    if unresolved:
        actions.append(
            {
                "action": "resolve_unresolved_relationship_endpoints",
                "reason": (
                    "Static expansion encountered unresolved repository boundaries; "
                    "the reviewer must inspect them before claiming a complete path."
                ),
                "count": len(unresolved),
                "sample": [
                    str(item.get("endpoint") or item.get("src_symbol") or "")
                    for item in unresolved[:12]
                ],
            }
        )
    if graph.get("truncated") is True:
        sources = [
            str(item)
            for item in graph.get("truncation_sources", [])
            if str(item).strip()
        ] or ["bounded_task_graph"]
        actions.append(
            {
                "action": "expand_truncated_task_slice",
                "reason": (
                    "Bounded static review data is incomplete ("
                    + ", ".join(sources)
                    + "); the reviewer must continue from the recorded boundaries "
                    "or inspect the affected-test expansion manually."
                ),
                "sources": sources,
                "forward_page_count": graph.get("forward_page_count"),
                "upstream_page_count": graph.get("upstream_page_count"),
                "forward_page_boundaries": list(graph.get("forward_page_boundaries", []))[:12],
                "upstream_page_boundaries": list(graph.get("upstream_page_boundaries", []))[:12],
            }
        )
    return actions


def _audit_packet_task_analysis(
    packet: Mapping[str, Any], blockers: list[str]
) -> None:
    """Recompute the deterministic Task Analyzer contract for new packets.

    Older persisted packets do not contain ``task_analysis`` and remain usable
    for diagnostic review. Whenever the field is present, however, it is
    treated as protocol data rather than reviewer prose: the task text is the
    sole input and the complete object must match the current router.
    """

    value = packet.get("task_analysis")
    if value is None:
        return
    if not isinstance(value, Mapping):
        blockers.append("task_analysis must be an object")
        return
    task = str(packet.get("task", "")).strip()
    # ``IntentRouter`` uses tuples internally, while persisted JSON stores
    # arrays. Normalize through the same JSON boundary before comparing so
    # in-memory packet construction and reload/audit have identical semantics.
    expected = json.loads(
        json.dumps(IntentRouter().analyze(task), ensure_ascii=False)
    )
    if dict(value) != expected:
        blockers.append(
            "task_analysis does not match the deterministic Task Analyzer contract"
        )
        return
    obligations = packet.get("task_analysis_review_obligations")
    if not isinstance(obligations, list):
        blockers.append(
            "task_analysis_review_obligations must be an array for generated packets"
        )
        return
    expected_obligations = _task_analysis_review_obligations(value)
    if obligations != expected_obligations:
        blockers.append(
            "task_analysis_review_obligations do not match the investigation contract"
        )


def _task_analysis_review_obligations(
    task_analysis: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Materialize every Task Analyzer duty as an independent review item.

    These are deliberately separate from the historical ground-truth checklist:
    the latter is a stable corpus schema, while this list is the router's
    versioned investigation contract. Keeping both lets new router duties be
    added without silently dropping them from benchmark review.
    """

    contract = task_analysis.get("investigation_contract", [])
    if not isinstance(contract, list):
        return []
    obligations: list[dict[str, Any]] = []
    for item in contract:
        if not isinstance(item, Mapping):
            continue
        obligations.append(
            {
                "dimension": str(item.get("dimension", "")).strip(),
                "question": str(item.get("question", "")).strip(),
                "evidence": [
                    str(value).strip()
                    for value in item.get("evidence", [])
                    if str(value).strip()
                ] if isinstance(item.get("evidence"), list) else [],
                "omission_risk": str(item.get("omission_risk", "")).strip(),
                "status": "pending",
                "human_evidence": [],
                "not_applicable_reason": "",
            }
        )
    return obligations


def _task_analysis_ground_truth_template(
    task_analysis: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Create unresolved human decisions for every Task Analyzer duty.

    Packet obligations are navigation metadata.  This separate list lives in
    externally authored ground truth and is the only form that can close a
    duty for benchmark release.
    """

    return [
        {
            "dimension": str(item.get("dimension", "")).strip(),
            "status": "pending",
            "evidence": [],
            "note": "",
        }
        for item in _task_analysis_review_obligations(task_analysis)
        if str(item.get("dimension", "")).strip()
    ]


def _audit_task_analysis_ground_truth(
    task_analysis: Mapping[str, Any],
    value: Any,
    blockers: list[str],
) -> None:
    """Require independent evidence for every deterministic analyzer duty."""

    if not isinstance(value, list):
        blockers.append("ground_truth.task_analysis_review must be an array")
        return
    expected = {
        str(item.get("dimension", "")).strip()
        for item in _task_analysis_review_obligations(task_analysis)
        if str(item.get("dimension", "")).strip()
    }
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, Mapping):
            blockers.append("ground_truth.task_analysis_review entries must be objects")
            continue
        dimension = str(item.get("dimension", "")).strip()
        if not dimension or dimension not in expected or dimension in seen:
            blockers.append(
                "ground_truth.task_analysis_review contains an unknown or duplicate dimension"
            )
            continue
        seen.add(dimension)
        status = str(item.get("status", "")).strip().lower()
        if status not in {"covered", "not_applicable"}:
            blockers.append(
                f"task_analysis_review.{dimension} must be covered or not_applicable"
            )
        evidence = item.get("evidence")
        if not isinstance(evidence, list) or not evidence or any(
            not isinstance(reference, str) or not reference.strip()
            for reference in evidence
        ):
            blockers.append(
                f"task_analysis_review.{dimension} requires non-empty human evidence references"
            )
        elif any(
            not _valid_human_evidence_reference(reference)
            for reference in evidence
        ):
            blockers.append(
                f"task_analysis_review.{dimension} evidence references must identify an external, auditable source"
            )
        if status == "not_applicable" and not str(item.get("note", "")).strip():
            blockers.append(
                f"task_analysis_review.{dimension} not_applicable requires a reason"
            )
        if any(
            key in item
            for key in (
                "static_candidate_evidence",
                "static_candidate_only",
                "human_evidence",
            )
        ):
            blockers.append(
                f"task_analysis_review.{dimension} cannot contain packet candidate evidence"
            )
    if seen != expected:
        blockers.append(
            "ground_truth.task_analysis_review must include every analyzer duty: "
            + ", ".join(sorted(expected - seen))
        )


def _review_edge_reference(edge: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "src_symbol": str(edge.get("src_symbol", "")),
        "dst_symbol": str(edge.get("dst_symbol", "")),
        "edge_type": str(edge.get("edge_type", "")),
        "file_path": str(edge.get("file_path", "")),
        "line": edge.get("line"),
        "confidence": edge.get("confidence"),
        "provenance": edge.get("provenance"),
    }


def _static_candidate_evidence_id(duty: str, candidate: Mapping[str, Any]) -> str:
    """Return a deterministic ID for one packet-only candidate.

    The ID is derived from the duty and candidate payload, excluding any
    existing ID, so regenerated packets can be compared without relying on
    list position. It is navigation metadata, never human evidence.
    """

    payload = {
        "duty": str(duty).strip(),
        "candidate": {
            str(key): value
            for key, value in candidate.items()
            if str(key) not in {"evidence_id", "id"}
        },
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return f"static:{str(duty).strip()}:{hashlib.sha256(encoded).hexdigest()[:24]}"


def _static_preview_evidence_id(preview: Mapping[str, Any]) -> str:
    """Return a stable ID for one candidate-only relationship preview."""

    payload = {
        str(key): value
        for key, value in preview.items()
        if str(key) not in {"evidence_id", "id"}
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    qualified = str(preview.get("qualified_name", "candidate")).strip() or "candidate"
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "-", qualified)[:80]
    return f"preview:{safe_name}:{hashlib.sha256(encoded).hexdigest()[:24]}"


def _build_static_evidence_registry(
    checklist: Sequence[Mapping[str, Any]],
    graph: Mapping[str, Any],
    git: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Build a stable, packet-local registry for reviewer navigation.

    Registry records are intentionally derived only from read-only candidates
    and Git metadata. They do not assert that a relationship is true.
    """

    registry: dict[str, dict[str, Any]] = {}
    for item in checklist:
        duty = str(item.get("id", "")).strip()
        candidates = item.get("static_candidate_evidence", [])
        if not isinstance(candidates, list):
            continue
        for value in candidates:
            if not isinstance(value, dict):
                continue
            candidate = dict(value)
            evidence_id = _static_candidate_evidence_id(duty, candidate)
            candidate["evidence_id"] = evidence_id
            registry[evidence_id] = {
                "id": evidence_id,
                "kind": "static_candidate",
                "duty": duty,
                "candidate": candidate,
                "static_candidate_only": True,
                "provenance": {
                    "base_ref": str(graph.get("base_ref", "")).strip().lower(),
                    "derivation_version": graph.get("derivation_version"),
                },
            }

    for value in graph.get("candidate_relationship_previews", []):
        if not isinstance(value, Mapping):
            continue
        preview = dict(value)
        evidence_id = _static_preview_evidence_id(preview)
        registry[evidence_id] = {
            "id": evidence_id,
            "kind": "static_relationship_preview",
            "preview": preview,
            "static_candidate_only": True,
            "provenance": {
                "base_ref": str(graph.get("base_ref", "")).strip().lower(),
                "derivation_version": graph.get("derivation_version"),
            },
        }

    base_ref = str(git.get("base_ref", graph.get("base_ref", ""))).strip().lower()
    if base_ref:
        registry[f"git:baseline:{base_ref}"] = {
            "id": f"git:baseline:{base_ref}",
            "kind": "baseline_commit",
            "value": base_ref,
            "static_candidate_only": True,
        }
    changed_files = git.get("changed_files", [])
    if isinstance(changed_files, list) and changed_files:
        payload = {
            "changed_files": changed_files,
            "diff_stat": str(git.get("diff_stat", "")),
        }
        digest = hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:24]
        evidence_id = f"git:changed-files:{digest}"
        registry[evidence_id] = {
            "id": evidence_id,
            "kind": "fix_diff_metadata",
            "changed_files": changed_files,
            "diff_stat": str(git.get("diff_stat", "")),
            "static_candidate_only": True,
        }
    return registry


def _audit_candidate_relationship_previews(
    packet: Mapping[str, Any], blockers: list[str]
) -> None:
    """Keep relationship previews bounded navigation evidence, never truth."""

    graph = packet.get("static_task_graph")
    if not isinstance(graph, Mapping):
        return
    previews = graph.get("candidate_relationship_previews")
    if previews is None:
        return
    if not isinstance(previews, list):
        blockers.append("static_task_graph.candidate_relationship_previews must be an array")
        return
    candidates = graph.get("semantic_navigation_candidates", [])
    candidate_names = {
        str(item.get("qualified_name", "")).strip()
        for item in candidates
        if isinstance(item, Mapping) and str(item.get("qualified_name", "")).strip()
    }
    if len(previews) > 8:
        blockers.append("candidate_relationship_previews may contain at most 8 entries")
    registry = packet.get("evidence_registry")
    seen: set[str] = set()
    for index, preview in enumerate(previews):
        label = f"candidate_relationship_previews[{index}]"
        if not isinstance(preview, Mapping):
            blockers.append(f"{label} must be an object")
            continue
        qualified = str(preview.get("qualified_name", "")).strip()
        if not qualified or qualified in seen:
            blockers.append(f"{label} must identify a unique candidate")
        seen.add(qualified)
        if qualified not in candidate_names:
            blockers.append(f"{label} is not bound to a semantic navigation candidate")
        if preview.get("candidate_only") is not True:
            blockers.append(f"{label} must remain candidate_only")
        evidence_id = _static_preview_evidence_id(preview)
        if isinstance(registry, Mapping):
            record = registry.get(evidence_id)
            if not isinstance(record, Mapping) or record.get("kind") != "static_relationship_preview":
                blockers.append(f"{label} references missing evidence {evidence_id}")
            elif record.get("preview") != dict(preview):
                blockers.append(f"evidence {evidence_id} preview does not match graph")
            elif record.get("static_candidate_only") is not True:
                blockers.append(f"evidence {evidence_id} must remain static_candidate_only")
        for field in ("forward_relationships", "upstream_relationships", "ambiguous_endpoints", "unresolved_endpoints"):
            values = preview.get(field)
            if not isinstance(values, list):
                blockers.append(f"{label}.{field} must be an array")
                continue
            if field.endswith("relationships"):
                for edge_index, edge in enumerate(values):
                    if not isinstance(edge, Mapping):
                        blockers.append(f"{label}.{field}[{edge_index}] must be an object")
                        continue
                    if not all(str(edge.get(key, "")).strip() for key in ("src_symbol", "dst_symbol", "edge_type")):
                        blockers.append(f"{label}.{field}[{edge_index}] is missing relationship identity")
                    else:
                        source = str(edge.get("src_symbol", ""))
                        target = str(edge.get("dst_symbol", ""))
                        leaf = qualified.rsplit(".", 1)[-1]
                        if not (
                            source == qualified
                            or target == qualified
                            or (target == leaf and "." not in target)
                            or (source == leaf and "." not in source)
                        ):
                            blockers.append(
                                f"{label}.{field}[{edge_index}] is not directly attached to its candidate"
                            )


def _audit_review_packet_evidence(
    packet: Mapping[str, Any], blockers: list[str]
) -> None:
    """Recompute packet candidate references instead of trusting their claims."""

    registry = packet.get("evidence_registry")
    checklist = packet.get("review_checklist")
    if not isinstance(registry, dict):
        blockers.append("evidence_registry must be an object")
        return
    if not isinstance(checklist, list):
        blockers.append("review_checklist must be an array")
        return
    for item in checklist:
        if not isinstance(item, dict):
            blockers.append("review_checklist entries must be objects")
            continue
        duty = str(item.get("id", "")).strip()
        candidates = item.get("static_candidate_evidence", [])
        refs = item.get("evidence_refs", [])
        if not isinstance(candidates, list) or not isinstance(refs, list):
            blockers.append(f"review_checklist.{duty} evidence references must be arrays")
            continue
        expected: list[str] = []
        for candidate in candidates:
            if not isinstance(candidate, dict):
                blockers.append(f"review_checklist.{duty} has a non-object candidate")
                continue
            evidence_id = _static_candidate_evidence_id(duty, candidate)
            expected.append(evidence_id)
            record = registry.get(evidence_id)
            if not isinstance(record, dict) or record.get("kind") != "static_candidate":
                blockers.append(f"review_checklist.{duty} references missing evidence {evidence_id}")
            elif record.get("static_candidate_only") is not True:
                blockers.append(f"evidence {evidence_id} is not marked static_candidate_only")
        if refs != expected:
            blockers.append(f"review_checklist.{duty} evidence_refs do not match candidates")


def _refresh_packet_evidence(packet: dict[str, Any]) -> None:
    """Attach and validate the packet-local static evidence registry."""

    graph = packet.get("static_task_graph")
    graph = graph if isinstance(graph, dict) else {}
    checklist = packet.get("review_checklist")
    checklist = checklist if isinstance(checklist, list) else []
    git = packet.get("git")
    git = git if isinstance(git, dict) else {}
    packet["evidence_registry"] = _build_static_evidence_registry(
        checklist, graph, git
    )
    blockers: list[str] = []
    _audit_candidate_relationship_previews(packet, blockers)
    _audit_review_packet_evidence(packet, blockers)
    packet["evidence_audit"] = {
        "valid": not blockers,
        "blockers": blockers,
        "static_candidate_only": True,
    }


def _audit_index_coverage(
    value: object,
    blockers: list[str],
    *,
    label: str = "static_task_graph.index_coverage",
) -> None:
    """Validate the internally deterministic index-coverage contract."""

    if not isinstance(value, dict):
        blockers.append(f"{label} must be an object")
        return
    if value.get("protocol") != "myagent-code-index-coverage-v1":
        blockers.append(f"{label} has unsupported protocol")

    counts: dict[str, int] = {}
    for field in (
        "candidate_file_count",
        "selected_file_count",
        "analyzed_file_count",
        "deferred_file_count",
        "skipped_file_count",
    ):
        raw = value.get(field)
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
            blockers.append(f"{label}.{field} must be a non-negative integer")
            counts[field] = 0
        else:
            counts[field] = raw
    candidate_count = counts.get("candidate_file_count", 0)
    selected_count = counts.get("selected_file_count", 0)
    analyzed_count = counts.get("analyzed_file_count", 0)
    deferred_count = counts.get("deferred_file_count", 0)
    skipped_count = counts.get("skipped_file_count", 0)
    if selected_count > candidate_count:
        blockers.append(f"{label}.selected_file_count exceeds candidates")
    if analyzed_count + skipped_count != selected_count:
        blockers.append(
            f"{label} analyzed/skipped counts do not match selected_file_count"
        )
    resumable = value.get("resumable") is True
    if resumable:
        completed_count = value.get("completed_file_count")
        remaining_count = value.get("remaining_file_count")
        if (
            isinstance(completed_count, bool)
            or not isinstance(completed_count, int)
            or completed_count < 0
            or isinstance(remaining_count, bool)
            or not isinstance(remaining_count, int)
            or remaining_count < 0
        ):
            blockers.append(
                f"{label}.completed_file_count and remaining_file_count must be non-negative integers"
            )
        elif completed_count + remaining_count != candidate_count:
            blockers.append(
                f"{label}.completed_file_count plus remaining_file_count does not match candidates"
            )
        if remaining_count != deferred_count:
            blockers.append(
                f"{label}.deferred_file_count does not match resumable remaining queue"
            )
    elif candidate_count - selected_count != deferred_count:
        blockers.append(
            f"{label}.deferred_file_count does not match candidate selection"
        )

    max_files = value.get("max_files")
    if max_files is not None and (
        isinstance(max_files, bool) or not isinstance(max_files, int) or max_files < 1
    ):
        blockers.append(f"{label}.max_files must be a positive integer or null")
    budget_exhausted = value.get("budget_exhausted")
    if not isinstance(budget_exhausted, bool):
        blockers.append(f"{label}.budget_exhausted must be a boolean")
        budget_exhausted = False
    if max_files is None and budget_exhausted:
        blockers.append(f"{label} cannot exhaust an unbounded file budget")

    list_values: dict[str, list[str]] = {}
    for field in (
        "priority_paths",
        "priority_paths_missing",
        "priority_paths_deferred",
        "deferred_file_sample",
    ):
        raw = value.get(field)
        if not isinstance(raw, list) or any(not str(item).strip() for item in raw):
            blockers.append(f"{label}.{field} must be an array of non-empty paths")
            list_values[field] = []
        else:
            normalized = [str(item).replace("\\", "/").strip() for item in raw]
            if len(normalized) != len(set(normalized)):
                blockers.append(f"{label}.{field} must not contain duplicates")
            list_values[field] = normalized
    priority_paths = set(list_values.get("priority_paths", []))
    for field in ("priority_paths_missing", "priority_paths_deferred"):
        unexpected = sorted(set(list_values.get(field, [])) - priority_paths)
        if unexpected:
            blockers.append(f"{label}.{field} contains non-priority paths")
    if len(list_values.get("deferred_file_sample", [])) > min(deferred_count, 50):
        blockers.append(f"{label}.deferred_file_sample exceeds its bounded count")

    expected_complete = not (
        deferred_count
        or skipped_count
        or budget_exhausted
        or list_values.get("priority_paths_missing")
        or list_values.get("priority_paths_deferred")
    )
    if value.get("complete") is not expected_complete:
        blockers.append(f"{label}.complete does not match coverage counts")
    expected_status = "complete" if expected_complete else "incomplete"
    if value.get("status") != expected_status:
        blockers.append(f"{label}.status does not match complete")
    strategy = str(value.get("selection_strategy", ""))
    if resumable:
        expected_strategy = (
            "checkpoint-all-paths-v1"
            if max_files is None
            else "checkpoint-priority-then-path-v1"
        )
    else:
        expected_strategy = "all-paths-v1" if max_files is None else "priority-then-path-v1"
    if strategy != expected_strategy:
        blockers.append(f"{label}.selection_strategy does not match max_files")


def _review_packet_navigation_audit(
    blockers: Sequence[str],
    *,
    static_candidate_only: bool,
    human_verified: bool,
) -> tuple[bool, list[str]]:
    """Classify whether a packet is safe for candidate-only navigation.

    An incomplete static index can still help a human locate likely files and
    anchors.  That navigation path is deliberately narrower than the strict
    packet audit: only coverage incompleteness is tolerated.  Malformed
    registries, parser diagnostics, stale evidence, or any human-verified
    marker remain blockers.
    """

    navigation_blockers: list[str] = []
    for blocker in blockers:
        text = str(blocker)
        if text == "static task graph index coverage is incomplete; rerun analysis with complete coverage":
            continue
        if text == (
            "static task graph derivation failed: code index coverage is incomplete; "
            "static graph cannot be treated as complete"
        ):
            continue
        navigation_blockers.append(text)
    if not static_candidate_only:
        navigation_blockers.append(
            "packet is not marked static_candidate_only"
        )
    if human_verified:
        navigation_blockers.append(
            "candidate navigation cannot be exported from a human-verified packet"
        )
    return not navigation_blockers, list(dict.fromkeys(navigation_blockers))


def audit_review_packet(path: str | Path, *, require_valid: bool = False) -> dict[str, Any]:
    """Audit one persisted review packet without reading its repository.

    Packet candidates are generated from a pinned tree, but the packet itself
    is an external review artifact and can be edited or partially copied. This
    audit recomputes candidate IDs and compares registry payloads so a reviewer
    or CI job can detect that drift independently of packet generation.
    """

    packet_file = Path(path).resolve()
    try:
        raw = json.loads(packet_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load review packet {packet_file}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("Review packet must be a JSON object")

    blockers: list[str] = []
    if raw.get("protocol") != "myagent-benchmark-review-packet-v1":
        blockers.append("unsupported review packet protocol")
    if str(raw.get("kind", "")).strip().lower() not in {"understanding", "coding"}:
        blockers.append("review packet kind must be understanding or coding")
    _audit_packet_task_analysis(raw, blockers)
    registry = raw.get("evidence_registry")
    checklist = raw.get("review_checklist")
    if not isinstance(registry, dict):
        blockers.append("evidence_registry must be an object")
    if not isinstance(checklist, list):
        blockers.append("review_checklist must be an array")
    static_graph = raw.get("static_task_graph")
    if isinstance(static_graph, dict):
        # Legacy navigation-only fixtures may omit a derivation version. A
        # packet that declares one must never pass as current evidence after
        # the analyzer has changed, even when its coverage counts are complete.
        if (
            "derivation_version" in static_graph
            and static_graph.get("derivation_version") != CODE_INDEX_DERIVATION_VERSION
        ):
            blockers.append(
                "outdated or missing graph derivation version; regenerate the review packet"
            )
        graph_errors = static_graph.get("errors", [])
        if not isinstance(graph_errors, list):
            blockers.append("static_task_graph.errors must be an array")
        elif graph_errors:
            blockers.extend(
                "static task graph derivation failed: " + str(error)
                for error in graph_errors
            )
        graph_diagnostics = static_graph.get("index_diagnostics", [])
        if not isinstance(graph_diagnostics, list):
            blockers.append("static_task_graph.index_diagnostics must be an array")
        elif graph_diagnostics:
            blockers.append(
                "static task graph contains file index diagnostics; rerun analysis before review"
            )
        if "index_coverage" in static_graph:
            graph_coverage = static_graph.get("index_coverage")
            _audit_index_coverage(graph_coverage, blockers)
            if isinstance(graph_coverage, dict) and graph_coverage.get("complete") is not True:
                blockers.append(
                    "static task graph index coverage is incomplete; rerun analysis with complete coverage"
                )
            refresh = static_graph.get("index_refresh")
            if isinstance(refresh, dict) and refresh.get("coverage") != graph_coverage:
                blockers.append(
                    "static_task_graph.index_refresh.coverage does not match index_coverage"
                )

    if isinstance(registry, dict) and isinstance(checklist, list):
        _audit_candidate_relationship_previews(raw, blockers)
        _audit_review_packet_evidence(raw, blockers)
        referenced: set[str] = set()
        candidate_count = 0
        for item in checklist:
            if not isinstance(item, dict):
                continue
            duty = str(item.get("id", "")).strip()
            if item.get("static_candidate_only") is not True:
                blockers.append(f"review_checklist.{duty} must remain static_candidate_only")
            candidates = item.get("static_candidate_evidence", [])
            if not isinstance(candidates, list):
                continue
            for candidate in candidates:
                if not isinstance(candidate, dict):
                    continue
                candidate_count += 1
                evidence_id = _static_candidate_evidence_id(duty, candidate)
                referenced.add(evidence_id)
                record = registry.get(evidence_id)
                if not isinstance(record, dict):
                    continue
                stored_candidate = record.get("candidate")
                expected_candidate = dict(candidate)
                expected_candidate["evidence_id"] = evidence_id
                if stored_candidate != expected_candidate:
                    blockers.append(
                        f"evidence {evidence_id} registry candidate does not match checklist"
                    )
                if record.get("static_candidate_only") is not True:
                    blockers.append(f"evidence {evidence_id} must remain static_candidate_only")
        orphan_ids = sorted(set(registry) - referenced - {
            key for key, value in registry.items()
            if isinstance(value, dict) and value.get("kind") in {
                "baseline_commit", "fix_diff_metadata", "static_relationship_preview"
            }
        })
        if orphan_ids:
            blockers.append(
                "evidence_registry contains unreferenced candidate IDs: "
                + ", ".join(orphan_ids[:8])
            )
    else:
        candidate_count = 0

    human_verified = bool(raw.get("review_state", {}).get("human_verified") is True)
    static_candidate_only = (
        all(
            isinstance(item, dict) and item.get("static_candidate_only") is True
            for item in checklist
        )
        if isinstance(checklist, list)
        else False
    )
    navigation_passed, navigation_blockers = _review_packet_navigation_audit(
        blockers,
        static_candidate_only=static_candidate_only,
        human_verified=human_verified,
    )
    result = {
        "protocol": "myagent-review-packet-audit-v1",
        "packet": str(packet_file),
        "name": str(raw.get("name", "")).strip(),
        "kind": str(raw.get("kind", "")).strip().lower(),
        "passed": not blockers,
        "blockers": list(dict.fromkeys(blockers)),
        "registry_count": len(registry) if isinstance(registry, dict) else 0,
        "checklist_count": len(checklist) if isinstance(checklist, list) else 0,
        "candidate_count": candidate_count,
        "static_candidate_only": static_candidate_only,
        "human_verified": human_verified,
        "navigation_passed": navigation_passed,
        "navigation_blockers": navigation_blockers,
    }
    if require_valid and not result["passed"]:
        raise ConfigError(
            "Review packet evidence audit failed: "
            + "; ".join(result["blockers"])
        )
    return result


def audit_review_packet_batch(
    directory: str | Path,
    *,
    require_valid: bool = False,
) -> dict[str, Any]:
    """Audit every persisted review packet in a directory without mutation.

    Batch auditing keeps packet validation aligned with ``inspect-batch`` and
    makes it practical to gate a review directory in CI or ordinary CMD.  A
    malformed individual packet is reported as a case blocker instead of
    preventing the remaining packets from being diagnosed.
    """

    root = Path(directory).resolve()
    if not root.is_dir():
        raise ConfigError(f"Review packet directory does not exist: {root}")
    packet_paths = sorted(root.glob("*.json"), key=lambda item: item.name.casefold())
    if not packet_paths:
        raise ConfigError(f"Review packet directory contains no JSON packets: {root}")

    cases: list[dict[str, Any]] = []
    for packet_path in packet_paths:
        try:
            result = audit_review_packet(packet_path)
        except ConfigError as exc:
            result = {
                "packet": str(packet_path.resolve()),
                "name": packet_path.stem,
                "kind": "",
                "passed": False,
                "blockers": [str(exc)],
            }
        cases.append(result)

    blockers = [
        f"{case.get('name') or Path(str(case.get('packet', ''))).stem}: {blocker}"
        for case in cases
        if case.get("passed") is not True
        for blocker in case.get("blockers", [])
    ]
    result = {
        "protocol": "myagent-review-packet-batch-audit-v1",
        "directory": str(root),
        "packets": len(cases),
        "passed_packets": sum(1 for case in cases if case.get("passed") is True),
        "blocked_packets": sum(1 for case in cases if case.get("passed") is not True),
        "passed": not blockers,
        "blockers": list(dict.fromkeys(blockers)),
        "cases": cases,
        "mutated": False,
    }
    if require_valid and not result["passed"]:
        raise ConfigError(
            "Review packet batch audit failed: " + "; ".join(result["blockers"])
        )
    return result


def _prune_completed_packet_checkpoint(
    packet_path: Path,
    checkpoint_directory: Path | None,
    *,
    checkpoint_name: str | None = None,
) -> bool:
    """Remove one named checkpoint only after the persisted packet passes audit."""

    if checkpoint_directory is None:
        return False
    packet = packet_path.resolve()
    root = checkpoint_directory.resolve()
    audit = audit_review_packet(packet, require_valid=True)
    if str(audit.get("name", "")).casefold() != packet.stem.casefold():
        raise ConfigError("Completed packet name does not match its checkpoint directory")
    selected_name = checkpoint_name or packet.stem
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", selected_name):
        raise ConfigError("Checkpoint name is not a safe directory name")
    target = root / selected_name
    if target.is_symlink():
        raise ConfigError(f"Refusing to prune a symlink checkpoint: {target}")
    if not target.exists():
        return False
    if not target.is_dir():
        raise ConfigError(f"Checkpoint target is not a directory: {target}")
    try:
        target.resolve().relative_to(root)
    except ValueError as exc:
        raise ConfigError(f"Checkpoint target escapes its root: {target}") from exc
    shutil.rmtree(target)
    return True


CHECKPOINT_PRUNE_PROTOCOL = "myagent-benchmark-checkpoint-prune-v1"


def prune_review_checkpoints(
    packet_directory: str | Path,
    checkpoint_directory: str | Path,
    *,
    apply: bool = False,
) -> dict[str, Any]:
    """Preview or remove only checkpoints proven unnecessary by packet audits.

    A completed packet is the durable evidence boundary.  Its index checkpoint
    is disposable only when the persisted packet passes the current strict
    audit; failed, stale, malformed, or missing packets retain their
    checkpoint so an interrupted batch can be resumed without treating a
    partial graph as evidence.  The default is a read-only preview and the
    caller must explicitly opt into deletion with ``apply=True``.
    """

    packets = Path(packet_directory).resolve()
    checkpoints = Path(checkpoint_directory).resolve()
    if not packets.is_dir():
        raise ConfigError(f"Review packet directory does not exist: {packets}")
    if not checkpoints.exists():
        return {
            "protocol": CHECKPOINT_PRUNE_PROTOCOL,
            "packet_directory": str(packets),
            "checkpoint_directory": str(checkpoints),
            "apply": bool(apply),
            "scanned_packets": 0,
            "eligible": [],
            "removed": [],
            "kept": [],
            "blockers": [],
            "mutated": False,
        }
    if not checkpoints.is_dir():
        raise ConfigError(f"Checkpoint directory is not a directory: {checkpoints}")

    eligible: list[dict[str, Any]] = []
    kept: list[dict[str, Any]] = []
    blockers: list[str] = []
    removed: list[str] = []
    packet_paths = sorted(packets.glob("*.json"), key=lambda item: item.name.casefold())
    for packet_path in packet_paths:
        try:
            audit = audit_review_packet(packet_path)
        except ConfigError as exc:
            kept.append({"case": packet_path.stem, "reason": str(exc)})
            continue
        case_name = str(audit.get("name", "")).strip()
        if audit.get("passed") is not True:
            kept.append(
                {
                    "case": case_name or packet_path.stem,
                    "reason": "packet audit is not passed",
                    "blockers": list(audit.get("blockers", [])),
                }
            )
            continue
        if case_name.casefold() != packet_path.stem.casefold():
            blockers.append(
                f"{packet_path.name}: audited packet name does not match filename"
            )
            continue
        target = checkpoints / packet_path.stem
        try:
            target.relative_to(checkpoints)
        except ValueError:
            blockers.append(f"{packet_path.name}: checkpoint path escapes checkpoint directory")
            continue
        if not target.exists():
            kept.append({"case": packet_path.stem, "reason": "checkpoint is already absent"})
            continue
        if target.is_symlink() or not target.is_dir():
            blockers.append(f"{packet_path.name}: checkpoint target is not a regular directory")
            continue
        size = sum(
            item.stat().st_size
            for item in target.rglob("*")
            if item.is_file() and not item.is_symlink()
        )
        record = {"case": packet_path.stem, "path": str(target), "bytes": size}
        eligible.append(record)
        if apply:
            try:
                _prune_completed_packet_checkpoint(packet_path, checkpoints)
            except OSError as exc:
                blockers.append(f"{packet_path.name}: unable to remove checkpoint: {exc}")
            except ConfigError as exc:
                blockers.append(f"{packet_path.name}: {exc}")
            else:
                removed.append(packet_path.stem)

    return {
        "protocol": CHECKPOINT_PRUNE_PROTOCOL,
        "packet_directory": str(packets),
        "checkpoint_directory": str(checkpoints),
        "apply": bool(apply),
        "scanned_packets": len(packet_paths),
        "eligible": eligible,
        "removed": removed,
        "kept": kept,
        "blockers": list(dict.fromkeys(blockers)),
        "mutated": bool(apply and removed),
    }


def write_corpus_template(kind: str, path: str | Path) -> Path:
    normalized = _corpus_kind(kind)
    output = Path(path).resolve()
    if output.exists():
        raise ConfigError(f"Benchmark corpus already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "example_only": False,
        "protocol": CORPUS_PROTOCOL,
        "kind": normalized,
        "description": "Add independently sourced, human-verified cases with init-case and add-case.",
        "cases": [],
    }
    _write_json(payload, output, exclusive=True)
    return output


def write_case_template(
    kind: str,
    path: str | Path,
    *,
    repository: str | Path | None = None,
    base_ref: str | None = None,
    name: str | None = None,
) -> Path:
    """Create one editable case file for incremental corpus collection.

    Repository metadata is optional so this remains a useful blank template.
    When supplied, it is copied into the skeleton; the commit is never
    inferred implicitly because release audits require an explicit full SHA.
    """
    normalized = _corpus_kind(kind)
    output = Path(path).resolve()
    if output.exists():
        raise ConfigError(f"Benchmark case already exists: {output}")
    case = (
        _understanding_case_template()
        if normalized == "understanding"
        else _coding_case_template()
    )
    if repository is not None:
        case["repository"] = str(Path(repository).resolve())
    if base_ref is not None:
        case["base_ref"] = str(base_ref).strip().lower()
    if name is not None and str(name).strip():
        case["name"] = str(name).strip()
    if normalized == "understanding":
        case["ground_truth"] = _understanding_ground_truth_template(
            IntentRouter().analyze(str(case.get("task", "")))
        )
    _write_json(case, output, exclusive=True)
    return output


def write_case_batch(
    kind: str,
    plan_path: str | Path,
    output_directory: str | Path,
) -> list[Path]:
    """Create independent, explicitly unverified case skeletons from a plan.

    A plan is only collection metadata.  It may provide ``name``,
    ``repository``, ``base_ref``, and a task (``task`` for understanding or
    ``prompt`` for coding), plus optional ``query``.  Ground truth, hidden
    evaluators, and human review are intentionally left in their template
    state so this command cannot manufacture benchmark evidence.
    """
    normalized = _corpus_kind(kind)
    plan_file = Path(plan_path).resolve()
    try:
        raw = json.loads(plan_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load benchmark case plan {plan_file}: {exc}") from exc
    entries = raw.get("cases") if isinstance(raw, dict) else raw
    if not isinstance(entries, list) or not entries:
        raise ConfigError("Benchmark case plan must contain a non-empty cases array")
    plan_digest = _path_digest(plan_file)
    if plan_digest is None:
        raise ConfigError(f"Benchmark case plan is not a readable file: {plan_file}")
    plan_source = {
        "path": str(plan_file),
        "sha256": plan_digest,
        "captured_at": date.today().isoformat(),
    }

    output = Path(output_directory).resolve()
    prepared: list[tuple[Path, dict[str, Any]]] = []
    names: set[str] = set()
    destinations: set[Path] = set()
    for index, entry in enumerate(entries, 1):
        if not isinstance(entry, dict):
            raise ConfigError(f"Benchmark case plan entry {index} must be an object")
        default_name = f"case-{index:03d}"
        name = str(entry.get("name", default_name)).strip()
        if not name:
            raise ConfigError(f"Benchmark case plan entry {index} has an empty name")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
            raise ConfigError(
                f"Benchmark case name {name!r} may contain only letters, digits, '.', '_', and '-'")
        if name.casefold() in names:
            raise ConfigError(f"Benchmark case plan name is duplicated: {name}")
        names.add(name.casefold())
        task_key = "task" if normalized == "understanding" else "prompt"
        task = str(entry.get(task_key, entry.get("task", ""))).strip()
        if not task:
            raise ConfigError(f"Benchmark case plan entry {index} requires {task_key}")
        case = (
            _understanding_case_template()
            if normalized == "understanding"
            else _coding_case_template()
        )
        case["name"] = name
        case[task_key] = task
        if normalized == "understanding":
            case["ground_truth"] = _understanding_ground_truth_template(
                IntentRouter().analyze(task)
            )
        case["case_plan_source"] = dict(plan_source)
        if normalized == "understanding":
            case["query"] = str(entry.get("query", task)).strip() or task
        if "dimensions" in entry:
            case["dimensions"] = list(
                _normalize_case_dimensions(
                    entry.get("dimensions"),
                    f"Benchmark case plan entry {index}.dimensions",
                )
            )
        for key in ("repository", "base_ref", "prepared_by"):
            if key in entry and str(entry[key]).strip():
                value = str(entry[key]).strip()
                case[key] = str(Path(value).resolve()) if key == "repository" else value
        if isinstance(entry.get("provenance"), dict):
            case["provenance"] = dict(entry["provenance"])
        destination = output / f"{name}.json"
        if destination in destinations or destination.exists():
            raise ConfigError(f"Benchmark case output already exists: {destination}")
        destinations.add(destination)
        prepared.append((destination, case))

    output.mkdir(parents=True, exist_ok=True)
    temporary_paths: list[Path] = []
    try:
        for destination, case in prepared:
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            if temporary.exists():
                raise ConfigError(f"Benchmark case temporary output already exists: {temporary}")
            _write_json(case, temporary, exclusive=True)
            temporary_paths.append(temporary)
        for temporary, (destination, _case) in zip(temporary_paths, prepared):
            os.replace(temporary, destination)
    except Exception:
        for temporary in temporary_paths:
            try:
                temporary.unlink()
            except OSError:
                pass
        raise
    return [destination for destination, _case in prepared]


def prepare_repository_task_capture_plan(
    plan_path: str | Path,
    repository_root: str | Path,
    output_path: str | Path,
    *,
    replace: bool = False,
) -> dict[str, Any]:
    """Resolve fetched benchmark PR refs into an auditable capture plan.

    The candidate plan is user-supplied metadata, not ground truth. Tasks with
    missing repositories, fix PRs, refs, or complete objects remain explicitly
    unresolved instead of entering the capture-ready ``cases`` array.
    """
    source = Path(plan_path).resolve()
    root = Path(repository_root).resolve()
    output = Path(output_path).resolve()
    if output == source:
        raise ConfigError(
            "Prepared repository task plan must not overwrite the candidate source plan"
        )
    try:
        output.relative_to(root)
    except ValueError:
        pass
    else:
        raise ConfigError(
            "Prepared repository task plan must be outside the repository root"
        )
    if output.exists() and not replace:
        raise ConfigError(f"Prepared repository task plan already exists: {output}")
    if not root.is_dir():
        raise ConfigError(f"Benchmark repository root does not exist: {root}")
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load repository task plan {source}: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("protocol") != "myagent-repository-task-plan-v1":
        raise ConfigError("Repository task plan uses an unsupported protocol")
    tasks = raw.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ConfigError("Repository task plan must contain a non-empty tasks array")
    source_digest = _path_digest(source)
    if source_digest is None:
        raise ConfigError(f"Repository task plan is not readable: {source}")
    git = resolve_executable("git", excluded_roots=(root,))
    if git is None:
        raise ConfigError("Git is unavailable outside the benchmark repository root")
    env = sanitized_environment(extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))

    cases: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    identifiers: set[str] = set()

    def resolve(repository: Path, revision: str) -> str | None:
        completed = subprocess.run(
            [git, "-C", str(repository), "rev-parse", "--verify", revision],
            cwd=repository,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )
        value = completed.stdout.decode("ascii", errors="ignore").strip().lower()
        if completed.returncode != 0 or not re.fullmatch(r"[0-9a-f]{40}", value):
            return None
        return value

    for index, task in enumerate(tasks, 1):
        if not isinstance(task, dict):
            raise ConfigError(f"Repository task plan entry {index} must be an object")
        identifier = str(task.get("id", "")).strip()
        slug = str(task.get("repository", "")).strip()
        task_text = str(task.get("task", "")).strip()
        query = str(task.get("query", task_text)).strip() or task_text
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", identifier):
            raise ConfigError(f"Repository task plan entry {index} has an invalid id")
        if identifier.casefold() in identifiers:
            raise ConfigError(f"Repository task plan id is duplicated: {identifier}")
        identifiers.add(identifier.casefold())
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", slug):
            raise ConfigError(f"Repository task {identifier} has an invalid repository slug")
        if not task_text:
            raise ConfigError(f"Repository task {identifier} requires task text")
        if "prompt" in task:
            raw_prompt = task["prompt"]
            if not isinstance(raw_prompt, str) or not raw_prompt.strip():
                raise ConfigError(f"Repository task {identifier}.prompt must be a non-empty string")
            coding_prompt = raw_prompt.strip()
        else:
            coding_prompt = (
                "Fix the issue described below in this repository. Implement the necessary changes, "
                "add regression coverage, and verify the reported behavior while preserving existing behavior.\n\n"
                + task_text
            )
        dimensions = list(
            _normalize_case_dimensions(
                task.get("benchmark_dimensions"),
                f"Repository task {identifier}.benchmark_dimensions",
            )
        )
        issue = task.get("issue")
        if not isinstance(issue, int) or issue <= 0:
            raise ConfigError(f"Repository task {identifier} requires a positive issue number")
        repository = (root / slug.split("/", 1)[1]).resolve()
        try:
            repository.relative_to(root)
        except ValueError as exc:
            raise ConfigError(f"Repository task {identifier} escapes the repository root") from exc

        reason = ""
        fix_pr = task.get("fix_pr")
        fix_commit = str(task.get("fix_commit", "")).strip().lower()
        valid_fix_pr = isinstance(fix_pr, int) and fix_pr > 0
        valid_fix_commit = bool(re.fullmatch(r"[0-9a-f]{40}", fix_commit))
        if valid_fix_pr and valid_fix_commit:
            reason = "fix_pr and fix_commit are mutually exclusive"
        elif not valid_fix_pr and not valid_fix_commit:
            reason = "fix_pr is not yet identified"
        elif not repository.is_dir():
            reason = "repository has not been fetched"
        elif not (repository / ".git").exists():
            reason = "repository path is not a Git worktree"
        else:
            expected_remote = f"https://github.com/{slug}.git"
            actual_remote = _git_config_value(repository, "remote.origin.url", git)
            if _normalized_git_remote(actual_remote) != _normalized_git_remote(expected_remote):
                reason = "repository origin does not match the candidate plan"
            else:
                try:
                    worktree_status = subprocess.run(
                        [
                            git,
                            "-C",
                            str(repository),
                            "status",
                            "--porcelain",
                            "--untracked-files=all",
                        ],
                        cwd=repository,
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        timeout=30,
                        check=False,
                    )
                except (OSError, subprocess.TimeoutExpired):
                    reason = "unable to inspect repository worktree cleanliness"
                else:
                    if worktree_status.returncode != 0:
                        reason = "unable to inspect repository worktree cleanliness"
                    elif worktree_status.stdout.strip():
                        reason = (
                            "repository worktree has uncommitted or untracked changes"
                        )

        base_ref: str | None = None
        fix_ref: str | None = None
        base_rule: str | None = None
        merge_ref = f"refs/benchmark/pr/{fix_pr}/merge" if not reason and valid_fix_pr else ""
        head_ref = f"refs/benchmark/pr/{fix_pr}/head" if not reason and valid_fix_pr else ""
        direct_ref = (
            f"refs/benchmark/commit/{fix_commit}"
            if not reason and valid_fix_commit
            else ""
        )
        if not reason:
            if valid_fix_commit:
                fix_ref = resolve(repository, f"{direct_ref}^{{commit}}")
                base_ref = resolve(repository, f"{direct_ref}^1^{{commit}}")
                second_parent = resolve(repository, f"{direct_ref}^2^{{commit}}")
                if fix_ref != fix_commit or not base_ref:
                    reason = "benchmark direct commit ref does not resolve"
                elif second_parent:
                    reason = "benchmark direct commit must have exactly one parent"
                else:
                    base_rule = REPOSITORY_DIRECT_COMMIT_BASE_RULE
            else:
                merge_commit = resolve(repository, f"{merge_ref}^{{commit}}")
                base_ref = resolve(repository, f"{merge_ref}^1^{{commit}}")
                merge_head = resolve(repository, f"{merge_ref}^2^{{commit}}")
                merge_extra = resolve(repository, f"{merge_ref}^3^{{commit}}")
                if not merge_commit or not base_ref:
                    reason = "benchmark PR head/merge refs do not resolve"
                elif merge_extra:
                    reason = "benchmark PR merge has more than two parents"
                elif merge_head:
                    fix_ref = merge_head
                    base_rule = REPOSITORY_MERGE_BASE_RULE
                    fetched_head = resolve(repository, f"{head_ref}^{{commit}}")
                    if not fetched_head:
                        reason = "benchmark PR head/merge refs do not resolve"
                    elif merge_head != fetched_head:
                        reason = "benchmark PR merge second parent does not match the fetched PR head"
                else:
                    # Squash merges are real, reproducible fixes too. Their merge
                    # commit is the fix and its sole parent is the baseline.
                    fix_ref = merge_commit
                    base_rule = REPOSITORY_SQUASH_BASE_RULE
            if not reason and not fix_ref:
                reason = "benchmark PR head/merge refs do not resolve"
            elif not reason and base_ref == fix_ref:
                reason = "benchmark PR base and fix commits are identical"
        if not reason:
            for label, commit in (("base", base_ref), ("fix", fix_ref)):
                missing_count, completeness_error = _git_missing_object_count(
                    repository, str(commit), git
                )
                if completeness_error:
                    reason = f"unable to verify {label} object completeness: {completeness_error}"
                    break
                if missing_count:
                    reason = f"{label} commit has {missing_count} missing reachable object(s)"
                    break

        if reason:
            if reason == "repository has not been fetched":
                next_action = (
                    "Run scripts\\fetch-repository-tasks.cmd with this repository root, "
                    "then rerun prepare-repository-plan."
                )
            elif reason == "fix_pr is not yet identified":
                next_action = (
                    "Identify and add the merged fix PR number to the candidate plan; "
                    "do not infer a base commit from the issue number."
                )
            elif "origin" in reason:
                next_action = (
                    "Use a clean clone whose origin matches the repository slug; "
                    "do not retarget an unrelated repository."
                )
            elif "worktree" in reason:
                next_action = (
                    "Use a separate clean clone, or preserve and commit intentional "
                    "changes before rerunning; do not reset the current worktree automatically."
                )
            else:
                next_action = (
                    "Inspect the benchmark PR refs and Git object completeness, "
                    "then rerun this command."
                )
            unresolved.append(
                {
                    "id": identifier,
                    "repository": slug,
                    "issue": issue,
                    "fix_pr": fix_pr if valid_fix_pr else None,
                    "fix_commit": fix_commit if valid_fix_commit else None,
                    "reason": reason,
                    "next_action": next_action,
                }
            )
            continue

        cases.append(
            {
                "name": identifier,
                "repository": str(repository),
                "base_ref": base_ref,
                "task": task_text,
                "prompt": coding_prompt,
                "query": query,
                "dimensions": dimensions,
                "prepared_by": "repository-task-plan",
                "provenance": {"source": "commit", "reference": fix_ref},
                "candidate_source": {
                    "issue": f"https://github.com/{slug}/issues/{issue}",
                    **(
                        {
                            "fix_pr": f"https://github.com/{slug}/pull/{fix_pr}",
                            "merge_ref": merge_ref,
                            "head_ref": head_ref,
                        }
                        if valid_fix_pr
                        else {
                            "fix_commit": f"https://github.com/{slug}/commit/{fix_commit}",
                            "commit_ref": direct_ref,
                        }
                    ),
                    "base_rule": base_rule,
                    "human_confirmation_required": True,
                },
            }
        )

    unresolved_reasons = {item["reason"] for item in unresolved}
    next_commands: list[dict[str, Any]] = []
    if "repository has not been fetched" in unresolved_reasons:
        next_commands.append(
            {
                "action": "fetch_repositories",
                "command": f"scripts\\fetch-repository-tasks.cmd \"{root}\"",
                "purpose": "Fetch complete Git objects and fixed PR refs for known tasks.",
                "copyable": True,
            }
        )
    if "fix_pr is not yet identified" in unresolved_reasons:
        next_commands.append(
            {
                "action": "complete_fix_pr_metadata",
                "command": "Edit benchmarks\\repository-tasks-2026.json and add the merged fix_pr number.",
                "purpose": "Issue numbers alone are not sufficient to derive a reproducible base commit.",
                "copyable": False,
            }
        )
    next_commands.append(
        {
            "action": "refresh_capture_plan",
            "command": f"myagent benchmark-corpus prepare-repository-plan \"{source}\" \"{root}\" \"{output}\" --replace",
            "purpose": "Recompute refs and unresolved tasks from the current repositories and candidate plan.",
            "copyable": False,
        }
    )
    if cases:
        next_commands.append(
            {
                "action": "capture_cases",
                "command": f"myagent benchmark-corpus capture-batch understanding \"{output}\" \"<CAPTURED_CASE_DIRECTORY>\"",
                "purpose": "Capture only cases whose commit and object checks passed; they remain unverified.",
                "copyable": False,
            }
        )
    payload = {
        "protocol": "myagent-repository-task-capture-plan-v1",
        "kind": "understanding",
        "source_plan": str(source),
        "source_sha256": source_digest,
        "repository_root": str(root),
        "prepared_at": date.today().isoformat(),
        "cases": cases,
        "unresolved_tasks": unresolved,
        "summary": {
            "candidate_tasks": len(tasks),
            "capture_ready_cases": len(cases),
            "unresolved_tasks": len(unresolved),
            "human_verified_cases": 0,
        },
        "next_commands": next_commands,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(payload, output, exclusive=not replace)
    return {
        "created": str(output),
        **payload["summary"],
        "network_used": False,
        "human_verified": False,
        "next_commands": next_commands,
    }


def capture_case_batch(
    kind: str,
    plan_path: str | Path,
    output_directory: str | Path,
) -> list[Path]:
    """Capture multiple clean repositories without leaving a partial batch.

    Each plan entry must provide ``repository``, a task (``task`` for
    understanding or ``prompt`` for coding), and ``provenance_reference``.
    ``base_ref`` is optional and defaults to the repository's current HEAD;
    ``capture_case_template`` resolves it to a full commit SHA.  The staged
    files remain unverified and still need independent review.
    """
    normalized = _corpus_kind(kind)
    plan_file = Path(plan_path).resolve()
    try:
        raw = json.loads(plan_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load benchmark capture plan {plan_file}: {exc}") from exc
    entries = raw.get("cases") if isinstance(raw, dict) else raw
    if not isinstance(entries, list) or not entries:
        raise ConfigError("Benchmark capture plan must contain a non-empty cases array")
    plan_digest = _path_digest(plan_file)
    if plan_digest is None:
        raise ConfigError(f"Benchmark capture plan is not a readable file: {plan_file}")
    plan_source = {
        "path": str(plan_file),
        "sha256": plan_digest,
        "captured_at": date.today().isoformat(),
    }

    output = Path(output_directory).resolve()
    names: set[str] = set()
    destinations: list[Path] = []
    normalized_entries: list[dict[str, Any]] = []
    for index, entry in enumerate(entries, 1):
        if not isinstance(entry, dict):
            raise ConfigError(f"Benchmark capture plan entry {index} must be an object")
        name = str(entry.get("name", f"case-{index:03d}")).strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
            raise ConfigError(
                f"Benchmark case name {name!r} may contain only letters, digits, '.', '_', and '-'"
            )
        if name.casefold() in names:
            raise ConfigError(f"Benchmark capture plan name is duplicated: {name}")
        names.add(name.casefold())
        repository = str(entry.get("repository", "")).strip()
        if not repository:
            raise ConfigError(f"Benchmark capture plan entry {index} requires repository")
        task_key = "task" if normalized == "understanding" else "prompt"
        task = str(entry.get(task_key, entry.get("task", ""))).strip()
        if not task:
            raise ConfigError(f"Benchmark capture plan entry {index} requires {task_key}")
        provenance = entry.get("provenance")
        provenance_source = str(entry.get("provenance_source", "manual_reproduction")).strip()
        provenance_reference = str(entry.get("provenance_reference", "")).strip()
        if isinstance(provenance, dict):
            provenance_source = str(provenance.get("source", provenance_source)).strip()
            provenance_reference = str(provenance.get("reference", provenance_reference)).strip()
        if not provenance_reference:
            raise ConfigError(
                f"Benchmark capture plan entry {index} requires provenance_reference"
            )
        candidate_source = entry.get("candidate_source")
        if candidate_source is not None and not isinstance(candidate_source, dict):
            raise ConfigError(
                f"Benchmark capture plan entry {index}.candidate_source must be an object"
            )
        destination = output / f"{name}.json"
        if destination.exists() or destination in destinations:
            raise ConfigError(f"Benchmark case output already exists: {destination}")
        destinations.append(destination)
        normalized_entries.append(
            {
                "name": name,
                "repository": repository,
                "task": task,
                "query": str(entry.get("query", "")).strip(),
                "base_ref": str(entry.get("base_ref", "")).strip() or None,
                "provenance_source": provenance_source,
                "provenance_reference": provenance_reference,
                "prepared_by": str(entry.get("prepared_by", "case-author")).strip()
                or "case-author",
                "reviewer": str(entry.get("reviewer", "")).strip(),
                "candidate_source": (
                    json.loads(json.dumps(candidate_source))
                    if isinstance(candidate_source, dict)
                    else None
                ),
                "dimensions": (
                    _normalize_case_dimensions(
                        entry.get("dimensions"),
                        f"Benchmark capture plan entry {index}.dimensions",
                    )
                    if "dimensions" in entry
                    else None
                ),
            }
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    moved: list[Path] = []
    with tempfile.TemporaryDirectory(
        dir=output.parent, prefix=f".{output.name}.capture-"
    ) as staging_name:
        staging = Path(staging_name)
        staged_paths: list[Path] = []
        for entry in normalized_entries:
            staged = staging / f"{entry['name']}.json"
            capture_case_template(
                normalized,
                staged,
                repository=entry["repository"],
                name=entry["name"],
                task=entry["task"],
                query=entry["query"] or None,
                base_ref=entry["base_ref"],
                provenance_reference=entry["provenance_reference"],
                provenance_source=entry["provenance_source"],
                prepared_by=entry["prepared_by"],
                reviewer=entry["reviewer"],
                candidate_source=entry["candidate_source"],
                dimensions=entry["dimensions"],
            )
            captured = json.loads(staged.read_text(encoding="utf-8"))
            captured["case_plan_source"] = dict(plan_source)
            _write_json(captured, staged)
            staged_paths.append(staged)
        try:
            output.mkdir(parents=True, exist_ok=True)
            for staged, destination in zip(staged_paths, destinations):
                if destination.exists():
                    raise ConfigError(f"Benchmark case output already exists: {destination}")
                os.replace(staged, destination)
                moved.append(destination)
        except Exception:
            for path in moved:
                try:
                    path.unlink()
                except OSError:
                    pass
            raise
    return destinations


def retarget_capture_plan(
    plan_path: str | Path,
    output_path: str | Path,
    *,
    from_root: str | Path,
    to_root: str | Path,
) -> dict[str, Any]:
    """Create a capture plan that points at independently prepared full clones.

    Every mapped repository is checked before the new plan is written. The
    source plan remains unchanged, and this command never clones, fetches, or
    changes repository configuration.
    """

    source = Path(plan_path).resolve()
    output = Path(output_path).resolve()
    if output.exists():
        raise ConfigError(f"Retargeted benchmark capture plan already exists: {output}")
    if output == source:
        raise ConfigError("Retargeted benchmark capture plan must not overwrite its source")
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load benchmark capture plan {source}: {exc}") from exc
    entries = raw.get("cases") if isinstance(raw, dict) else raw
    if not isinstance(entries, list) or not entries:
        raise ConfigError("Benchmark capture plan must contain a non-empty cases array")

    old_root = Path(from_root).resolve()
    new_root = Path(to_root).resolve()
    if not old_root.is_dir():
        raise ConfigError(f"Capture-plan source repository root does not exist: {old_root}")
    if not new_root.is_dir():
        raise ConfigError(f"Capture-plan target repository root does not exist: {new_root}")
    source_digest = _path_digest(source)
    if source_digest is None:
        raise ConfigError(f"Benchmark capture plan is not readable: {source}")

    rewritten_entries = json.loads(json.dumps(entries))
    checked_refs: dict[tuple[str, str], tuple[int | None, str | None]] = {}
    repositories: dict[str, dict[str, Any]] = {}
    for index, entry in enumerate(rewritten_entries, 1):
        if not isinstance(entry, dict):
            raise ConfigError(f"Benchmark capture plan entry {index} must be an object")
        raw_repository = str(entry.get("repository", "")).strip()
        if not raw_repository:
            raise ConfigError(f"Benchmark capture plan entry {index} requires repository")
        repository = Path(raw_repository)
        if not repository.is_absolute():
            raise ConfigError(
                f"Benchmark capture plan entry {index}.repository must be absolute before retargeting"
            )
        repository = repository.resolve()
        try:
            relative = repository.relative_to(old_root)
        except ValueError as exc:
            raise ConfigError(
                f"Benchmark capture plan entry {index}.repository is outside --from-root: {repository}"
            ) from exc
        replacement = (new_root / relative).resolve()
        try:
            replacement.relative_to(new_root)
        except ValueError as exc:
            raise ConfigError(
                f"Retargeted repository escapes --to-root: {replacement}"
            ) from exc
        if not replacement.is_dir():
            raise ConfigError(f"Retargeted benchmark repository does not exist: {replacement}")
        try:
            output.relative_to(replacement)
        except ValueError:
            pass
        else:
            raise ConfigError("Retargeted capture plan must be outside benchmark repositories")

        git = resolve_executable("git", excluded_roots=(replacement,))
        if git is None:
            raise ConfigError("Git is unavailable outside the benchmark repository")
        old_origin = _git_config_value(repository, "remote.origin.url")
        new_origin = _git_config_value(replacement, "remote.origin.url", git)
        if old_origin and _normalized_git_remote(old_origin) != _normalized_git_remote(new_origin):
            raise ConfigError(
                "Retargeted benchmark repository origin does not match the source: "
                f"{replacement}"
            )
        try:
            worktree_status = subprocess.run(
                [
                    git,
                    "-C",
                    str(replacement),
                    "status",
                    "--porcelain",
                    "--untracked-files=all",
                ],
                cwd=replacement,
                env=sanitized_environment(
                    extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
                ),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ConfigError(
                "Unable to inspect retargeted benchmark repository worktree: "
                f"{replacement}"
            ) from exc
        if worktree_status.returncode != 0:
            raise ConfigError(
                "Unable to inspect retargeted benchmark repository worktree: "
                f"{replacement}"
            )
        if worktree_status.stdout.strip():
            raise ConfigError(
                "Retargeted benchmark repository must have a clean worktree; use a "
                f"separate clean clone and preserve the current worktree: {replacement}"
            )

        refs = [str(entry.get("base_ref", "")).strip().lower()]
        provenance = entry.get("provenance")
        if isinstance(provenance, dict) and provenance.get("source") == "commit":
            refs.append(str(provenance.get("reference", "")).strip().lower())
        for ref in dict.fromkeys(refs):
            if not re.fullmatch(r"[0-9a-f]{40}", ref) or ref == "0" * 40:
                raise ConfigError(
                    f"Benchmark capture plan entry {index} needs full base/provenance commit SHAs"
                )
            resolved = subprocess.run(
                [git, "-C", str(replacement), "rev-parse", "--verify", f"{ref}^{{commit}}"],
                cwd=replacement,
                env=sanitized_environment(
                    extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
                ),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=30,
                check=False,
            )
            actual = resolved.stdout.decode("ascii", errors="ignore").strip().lower()
            if resolved.returncode != 0 or actual != ref:
                raise ConfigError(
                    f"Retargeted benchmark repository does not contain commit {ref}: {replacement}"
                )
            key = (str(replacement), ref)
            if key not in checked_refs:
                checked_refs[key] = _git_missing_object_count(replacement, ref, git)
            missing_count, completeness_error = checked_refs[key]
            if completeness_error:
                raise ConfigError(
                    f"Unable to verify retargeted repository objects for {ref}: {completeness_error}"
                )
            if missing_count:
                raise ConfigError(
                    "Retargeted benchmark repository is still incomplete for "
                    f"{ref} ({missing_count} reachable object(s) missing): {replacement}"
                )
        entry["repository"] = str(replacement)
        repositories[str(repository)] = {
            "source": str(repository),
            "target": str(replacement),
            "origin": new_origin,
        }

    payload = dict(raw) if isinstance(raw, dict) else {}
    payload["cases"] = rewritten_entries
    # The prepared plan's root is part of the readiness contract.  Retargeting
    # changes every case path, so retaining the source root would make the
    # otherwise valid target plan fail the repository-root containment check.
    payload["repository_root"] = str(new_root)
    payload["retarget"] = {
        "protocol": "myagent-benchmark-plan-retarget-v1",
        "source_plan": str(source),
        "source_sha256": source_digest,
        "from_root": str(old_root),
        "to_root": str(new_root),
        "retargeted_at": date.today().isoformat(),
    }
    _write_json(payload, output, exclusive=True)
    return {
        "created": str(output),
        "cases": len(rewritten_entries),
        "repositories": list(repositories.values()),
        "source_plan": str(source),
        "source_sha256": source_digest,
        "network_used": False,
        "source_modified": False,
    }


def capture_case_template(
    kind: str,
    path: str | Path,
    *,
    repository: str | Path,
    name: str,
    task: str,
    query: str | None = None,
    base_ref: str | None = None,
    provenance_reference: str,
    provenance_source: str = "manual_reproduction",
    prepared_by: str = "case-author",
    reviewer: str = "",
    candidate_source: Mapping[str, Any] | None = None,
    dimensions: Sequence[str] | None = None,
) -> Path:
    """Capture reproducible repository metadata without fabricating evidence.

    The repository must be clean. The resulting case still contains empty or
    unverified ground truth/evaluation placeholders and therefore cannot pass
    corpus audit until an independent author fills and reviews them.
    """
    normalized = _corpus_kind(kind)
    output = Path(path).resolve()
    if output.exists():
        raise ConfigError(f"Benchmark case already exists: {output}")
    repository_path = Path(repository).resolve()
    if not repository_path.is_dir():
        raise ConfigError(f"Benchmark repository does not exist: {repository_path}")
    try:
        output.relative_to(repository_path)
    except ValueError:
        pass
    else:
        raise ConfigError("Captured case output must be outside the benchmark repository")
    git = resolve_executable("git", excluded_roots=(repository_path,))
    if git is None:
        raise ConfigError("Git is unavailable outside the benchmark repository")
    status = subprocess.run(
        [git, "-C", str(repository_path), "status", "--porcelain", "--untracked-files=all"],
        cwd=repository_path,
        env=sanitized_environment(extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30,
        check=False,
    )
    if status.returncode != 0:
        raise ConfigError(
            status.stderr.decode("utf-8", errors="replace").strip()
            or "Unable to inspect benchmark repository status"
        )
    if status.stdout.strip():
        raise ConfigError(
            "Benchmark repository must be clean before capture-case; commit or remove "
            "working-tree changes first"
        )
    raw_ref = str(base_ref or "HEAD").strip()
    requested_ref = "HEAD" if raw_ref.upper() == "HEAD" else raw_ref.lower()
    if requested_ref != "HEAD" and not re.fullmatch(r"[0-9a-f]{40}", requested_ref):
        raise ConfigError("capture-case --base-ref must be a full 40-character commit SHA")
    head = subprocess.run(
        [git, "-C", str(repository_path), "rev-parse", "--verify", f"{requested_ref}^{{commit}}"],
        cwd=repository_path,
        env=sanitized_environment(extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30,
        check=False,
    )
    base_ref = head.stdout.decode("ascii", errors="ignore").strip().lower()
    if head.returncode != 0 or not re.fullmatch(r"[0-9a-f]{40}", base_ref):
        raise ConfigError("Benchmark repository must resolve the requested full commit SHA")
    if requested_ref != "HEAD" and base_ref != requested_ref:
        raise ConfigError("Benchmark repository resolved a different commit than --base-ref")
    missing_count, completeness_error = _git_missing_object_count(
        repository_path, base_ref, git
    )
    if completeness_error:
        raise ConfigError(
            "Unable to verify complete Git objects for benchmark capture: "
            + completeness_error
        )
    if missing_count:
        raise ConfigError(
            "Benchmark repository has an incomplete Git object set for the pinned "
            f"commit ({missing_count} reachable object(s) missing); use a full clone"
        )
    task_text = str(task).strip()
    case_name = str(name).strip()
    if not case_name or not task_text:
        raise ConfigError("capture-case requires non-empty name and task")
    source = str(provenance_source).strip().lower()
    reference = str(provenance_reference).strip()
    if source not in PROVENANCE_SOURCES:
        raise ConfigError(
            "provenance source must be one of: " + ", ".join(sorted(PROVENANCE_SOURCES))
        )
    if not reference:
        raise ConfigError("capture-case requires a provenance reference")
    case = _understanding_case_template() if normalized == "understanding" else _coding_case_template()
    case["name"] = case_name
    case["repository"] = str(repository_path)
    case["base_ref"] = base_ref
    case["prepared_by"] = str(prepared_by).strip() or "case-author"
    case["provenance"] = {
        "source": source,
        "reference": reference,
        "captured_at": date.today().isoformat(),
    }
    if candidate_source is not None:
        if not isinstance(candidate_source, Mapping):
            raise ConfigError("capture-case candidate_source must be an object")
        case["candidate_source"] = json.loads(json.dumps(dict(candidate_source)))
        case["baseline_review"] = {
            "confirmed": False,
            "reviewer": "",
            "reviewed_at": "",
            "notes": "",
        }
    if normalized == "understanding":
        case["task"] = task_text
        case["query"] = str(query or task_text).strip()
        case["ground_truth"] = _understanding_ground_truth_template(
            IntentRouter().analyze(task_text)
        )
    else:
        case["prompt"] = task_text
    if dimensions is not None:
        case["dimensions"] = list(
            _normalize_case_dimensions(dimensions, "capture-case dimensions")
        )
    reviewer_name = str(reviewer).strip()
    case["human_review"] = {
        "reviewer": reviewer_name,
        "reviewed_at": date.today().isoformat() if reviewer_name else "",
        "notes": "Independent review is required before this case can enter a corpus.",
    }
    _write_json(case, output, exclusive=True)
    return output


def _prepare_review_temporary_directory(
    value: str | Path | None, repositories: Sequence[Path]
) -> Path | None:
    if value is None:
        return None
    root = Path(value).resolve()
    for repository in repositories:
        if root.is_relative_to(repository.resolve()):
            raise ConfigError("temporary_directory must be outside every benchmark repository")
    if root.exists() and not root.is_dir():
        raise ConfigError("temporary_directory must be a directory")
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ConfigError(f"Cannot create review temporary directory {root}: {exc}") from exc
    # Validate the actual operation the review will need before starting a
    # batch.  A directory can exist while its ACL denies child creation (a
    # common managed-Windows profile); discovering that only after a large
    # baseline archive has been written leaves an expensive, misleading
    # partial run.  The probe is removed immediately and never becomes
    # benchmark evidence.
    probe_path: Path | None = None
    try:
        probe_fd, probe_name = tempfile.mkstemp(
            prefix=".myagent-review-write-probe-",
            dir=str(root),
        )
        probe_path = Path(probe_name)
        os.close(probe_fd)
        probe_path.unlink()
    except OSError as exc:
        if probe_path is not None:
            try:
                probe_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise ConfigError(
            f"Review temporary directory is not writable: {root}: {exc}"
        ) from exc
    return root


def _estimate_git_tree_bytes(
    *, git: str, repository: Path, base_ref: str, env: Mapping[str, str]
) -> int | None:
    """Estimate regular-file bytes in a pinned tree without materializing it."""

    try:
        completed = subprocess.run(
            [git, "-C", str(repository), "ls-tree", "-r", "-l", base_ref],
            cwd=repository,
            env=dict(env),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    total = 0
    for raw_line in completed.stdout.decode("utf-8", errors="replace").splitlines():
        # ``git ls-tree -r -l`` emits: mode type object size<TAB>path. Git
        # uses '-' for non-blob entries; those have no materialized bytes.
        fields = raw_line.split(None, 4)
        if len(fields) < 4 or fields[3] == "-":
            continue
        try:
            size = int(fields[3])
        except ValueError:
            continue
        if size >= 0:
            total += size
    return total


def _preflight_review_storage(
    *,
    git: str,
    repository: Path,
    base_ref: str,
    env: Mapping[str, str],
    temporary_root: Path | None,
) -> None:
    """Fail early when a pinned baseline cannot fit the review workspace."""

    storage_root = temporary_root or Path(tempfile.gettempdir())
    try:
        free_bytes = int(shutil.disk_usage(storage_root).free)
    except OSError:
        # The actual archive/worktree operation remains authoritative when the
        # filesystem cannot report usage (for example, a virtual mount).
        return
    tree_bytes = _estimate_git_tree_bytes(
        git=git, repository=repository, base_ref=base_ref, env=env
    )
    if tree_bytes is None:
        return
    # Archive + extraction + index overhead is intentionally conservative. The
    # headroom scales with the tree so tiny repositories do not inherit a
    # fixed 128 MB requirement, while large repositories retain a meaningful
    # bounded allowance for metadata and temporary files.
    headroom = min(
        REVIEW_STORAGE_MAX_HEADROOM_BYTES,
        max(REVIEW_STORAGE_MIN_HEADROOM_BYTES, tree_bytes // 2),
    )
    required_bytes = tree_bytes * 3 + headroom
    if free_bytes < required_bytes:
        raise ConfigError(
            "Insufficient free storage for read-only review baseline: "
            f"{storage_root} has {free_bytes} bytes free, estimated tree is "
            f"{tree_bytes} bytes, required at least {required_bytes} bytes"
        )


def inspect_corpus_case(
    kind: str,
    path: str | Path,
    *,
    max_index_files: int | None = None,
    index_checkpoint_directory: str | Path | None = None,
    temporary_directory: str | Path | None = None,
) -> dict[str, Any]:
    """Build a read-only review packet for one captured benchmark case.

    This never executes the repository, derives ground truth from a fix commit,
    or changes review flags. When the pinned baseline is available, it also
    builds a read-only static task graph in a temporary detached worktree. The
    graph is only reviewer guidance: it is explicitly marked as a candidate and
    can never satisfy the independent human-ground-truth gates.
    """

    normalized = _corpus_kind(kind)
    if (
        max_index_files is not None
        and (
            isinstance(max_index_files, bool)
            or not isinstance(max_index_files, int)
            or max_index_files < 1
        )
    ):
        raise ConfigError("max_index_files must be a positive integer or None")
    checkpoint_directory = (
        Path(index_checkpoint_directory).resolve()
        if index_checkpoint_directory is not None
        else None
    )
    case_path = Path(path).resolve()
    try:
        case = json.loads(case_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load benchmark case {case_path}: {exc}") from exc
    if not isinstance(case, dict):
        raise ConfigError("Benchmark case must be a JSON object")

    repository_value = str(case.get("repository", "")).strip()
    repository = Path(repository_value).resolve() if repository_value else None
    temporary_root = _prepare_review_temporary_directory(
        temporary_directory, [repository] if repository is not None else []
    )
    base_ref = str(case.get("base_ref", "")).strip().lower()
    provenance = case.get("provenance")
    if not isinstance(provenance, dict):
        provenance = {}
    provenance_reference = str(provenance.get("reference", "")).strip().lower()
    task_key = "task" if normalized == "understanding" else "prompt"
    task_text = str(case.get(task_key, "")).strip()
    review = case.get("human_review")
    review = review if isinstance(review, dict) else {}
    dimensions = case.get("dimensions")
    dimensions = [str(item).strip().lower() for item in dimensions] if isinstance(dimensions, list) else []

    required_evidence = [
        "independent reviewer and review notes",
        "pinned baseline commit verified in the source repository",
    ]
    if normalized == "understanding":
        required_evidence.extend(
            [
                "external ground_truth_source outside the source repository",
                "manually traced symbols and relationships",
                "at least one directional execution path",
                "critical_relationships for the release subset",
            ]
        )
        if "cross_layer_path" in dimensions:
            required_evidence.append("ordered cross-layer relationship chains")
        if "behavioral_readback" in dimensions:
            required_evidence.append("write/read-back evidence over one shared resource")
    else:
        required_evidence.extend(
            [
                "human_verified review",
                "external coding_evidence_source outside the source repository",
                "hidden acceptance evaluator outside the agent repository",
                "hidden regression evaluator outside the agent repository",
            ]
        )

    ground_truth = case.get("ground_truth")
    ground_truth_status = "missing"
    if normalized == "coding":
        coding_fields = (
            "acceptance_scenarios",
            "evaluation",
            "evaluations",
            "coding_evidence",
        )
        has_coding_evidence = any(
            isinstance(case.get(field), (list, dict)) and bool(case.get(field))
            for field in coding_fields
        )
        if case.get("human_verified") is True and has_coding_evidence:
            ground_truth_status = "human_verified"
        elif case.get("human_verified") is True:
            ground_truth_status = "invalid_human_verified"
        elif has_coding_evidence:
            ground_truth_status = "populated_unverified"
        else:
            ground_truth_status = "empty_placeholder"
    elif isinstance(ground_truth, dict):
        truth_fields = (
            "symbols",
            "relationships",
            "forward_execution_paths",
            "upstream_callers",
            "critical_relationships",
            "state_flow",
            "tests",
            "root_cause_ids",
            "cross_layer_paths",
            "behavioral_readbacks",
        )
        has_claims = any(
            isinstance(ground_truth.get(field), list) and ground_truth.get(field)
            for field in truth_fields
        )
        if ground_truth.get("human_verified") is True and has_claims:
            ground_truth_status = "human_verified"
        elif ground_truth.get("human_verified") is True:
            ground_truth_status = "invalid_human_verified"
        elif ground_truth.get("static_candidate_only") is True:
            ground_truth_status = "static_candidate"
        elif has_claims:
            ground_truth_status = "populated_unverified"
        else:
            ground_truth_status = "empty_placeholder"

    packet: dict[str, Any] = {
        "protocol": "myagent-benchmark-review-packet-v1",
        "kind": normalized,
        "case": str(case_path),
        "name": str(case.get("name", "")).strip(),
        "repository": str(repository) if repository is not None else "",
        "base_ref": base_ref,
        "task": task_text,
        # Persist the deterministic analyzer decision alongside the reviewer
        # checklist so benchmark review has the same bounded duties as a live
        # runtime investigation.
        "task_analysis": json.loads(
            json.dumps(IntentRouter().analyze(task_text), ensure_ascii=False)
        ),
        "task_analysis_review_obligations": [],
        "query": str(case.get("query", "")).strip() if normalized == "understanding" else None,
        "dimensions": dimensions,
        "provenance": {
            "source": str(provenance.get("source", "")).strip().lower(),
            "reference": provenance_reference,
            "captured_at": str(provenance.get("captured_at", "")).strip(),
        },
        "review_state": {
            "prepared_by": str(case.get("prepared_by", "")).strip(),
            "reviewer": str(review.get("reviewer", "")).strip(),
            "reviewed_at": str(review.get("reviewed_at", "")).strip(),
            "human_verified": bool(
                case.get("human_verified") is True
                or (
                    isinstance(case.get("ground_truth"), dict)
                    and case["ground_truth"].get("human_verified") is True
                )
            ),
        },
        "required_evidence": required_evidence,
        "review_checklist": _review_checklist(
            normalized,
            str(case.get(task_key, "")).strip(),
            dimensions,
        ),
        "git": {
            "repository_exists": bool(repository and repository.is_dir()),
            "base_ref_valid": bool(re.fullmatch(r"[0-9a-f]{40}", base_ref)),
            "provenance_reference_is_commit": bool(
                re.fullmatch(r"[0-9a-f]{40}", provenance_reference)
            ),
            "changed_files": [],
            "changed_test_files": [],
            "diff_stat": "",
            "errors": [],
        },
        "ground_truth_present": isinstance(ground_truth, dict),
        "ground_truth_status": ground_truth_status,
        "ground_truth_written": False,
        "mutated": False,
        "next_actions": [],
        "static_task_graph": _empty_static_task_graph(base_ref),
    }
    packet["task_analysis_review_obligations"] = _task_analysis_review_obligations(
        packet["task_analysis"]
    )
    packet["review_checklist"] = _attach_static_checklist_candidates(
        packet["review_checklist"], packet["static_task_graph"]
    )
    _refresh_packet_evidence(packet)

    if repository is None or not repository.is_dir():
        packet["git"]["errors"].append("repository does not exist")
        packet["next_actions"].append(
            {
                "action": "restore_repository",
                "reason": "Provide a readable full clone at the captured repository path before review.",
            }
        )
        return packet
    git = resolve_executable("git", excluded_roots=(repository,))
    if git is None:
        packet["git"]["errors"].append("Git is unavailable outside the benchmark repository")
        packet["next_actions"].append(
            {
                "action": "install_git",
                "reason": "Make Git available outside the benchmark repository before review.",
            }
        )
        return packet

    env = sanitized_environment(extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))

    def run_git(*arguments: str) -> tuple[int, str, str]:
        try:
            completed = subprocess.run(
                [git, "-C", str(repository), *arguments],
                cwd=repository,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return 1, "", str(exc)
        return (
            completed.returncode,
            completed.stdout.decode("utf-8", errors="replace"),
            completed.stderr.decode("utf-8", errors="replace").strip(),
        )

    base_ref_verified = False
    for label, ref in (("base", base_ref), ("provenance", provenance_reference)):
        if not re.fullmatch(r"[0-9a-f]{40}", ref):
            continue
        code, resolved, error = run_git("rev-parse", "--verify", f"{ref}^{{commit}}")
        if code != 0 or resolved.strip().lower() != ref:
            packet["git"]["errors"].append(
                f"{label}_ref does not resolve to the declared commit"
                + (f": {error}" if error else "")
            )
        elif label == "base":
            base_ref_verified = True

    if (
        re.fullmatch(r"[0-9a-f]{40}", base_ref)
        and re.fullmatch(r"[0-9a-f]{40}", provenance_reference)
        and not packet["git"]["errors"]
    ):
        code, names, error = run_git(
            "diff", "--name-status", "--find-renames", base_ref, provenance_reference, "--"
        )
        if code == 0:
            changed_files: list[dict[str, str]] = []
            for line in names.splitlines():
                fields = line.split("\t")
                if len(fields) >= 2:
                    changed_files.append({"status": fields[0], "path": fields[-1]})
            packet["git"]["changed_files"] = changed_files
            packet["git"]["changed_test_files"] = [
                item["path"]
                for item in changed_files
                if _review_packet_test_path(item["path"])
            ]
            stat_code, stat, stat_error = run_git(
                "diff", "--stat", base_ref, provenance_reference, "--"
            )
            if stat_code == 0:
                packet["git"]["diff_stat"] = stat.strip()
            elif stat_error:
                packet["git"]["errors"].append(f"unable to read diff stat: {stat_error}")
        elif error:
            packet["git"]["errors"].append(f"unable to read changed files: {error}")

    # Static reviewer guidance only needs a verified baseline. A missing or
    # stale provenance commit must remain visible in ``git.errors`` but should
    # not suppress analysis of the clean baseline tree.
    if base_ref_verified:
        _preflight_review_storage(
            git=git,
            repository=repository,
            base_ref=base_ref,
            env=env,
            temporary_root=temporary_root,
        )
        packet["static_task_graph"] = _derive_static_task_graph(
            repository=repository,
            base_ref=base_ref,
            task=str(case.get(task_key, "")).strip(),
            query=(str(case.get("query", "")).strip() if normalized == "understanding" else ""),
            changed_files=[
                str(item.get("path", ""))
                for item in packet["git"]["changed_files"]
                if isinstance(item, dict)
            ],
            git=git,
            env=env,
            max_index_files=max_index_files,
            index_checkpoint_directory=checkpoint_directory,
            temporary_directory=temporary_root,
            snapshot_id=base_ref,
        )
    packet["review_checklist"] = _attach_static_checklist_candidates(
        packet["review_checklist"], packet["static_task_graph"]
    )
    _refresh_packet_evidence(packet)
    if ground_truth_status != "human_verified":
        packet["next_actions"].append(
            {
                "action": "complete_independent_ground_truth",
                "reason": "An independent reviewer must trace the pinned baseline and replace the placeholder or static candidate with externally sourced, human-verified truth.",
            }
        )
    graph_actions = packet["static_task_graph"].get("next_actions", [])
    if not isinstance(graph_actions, list) or not graph_actions:
        graph_actions = _static_graph_next_actions(packet["static_task_graph"])
        packet["static_task_graph"]["next_actions"] = list(graph_actions)
    packet["next_actions"].extend(
        item for item in graph_actions if isinstance(item, dict)
    )

    return packet


def write_review_packet(
    kind: str,
    case_path: str | Path,
    output_path: str | Path,
    *,
    max_index_files: int | None = None,
    index_checkpoint_directory: str | Path | None = None,
    temporary_directory: str | Path | None = None,
) -> Path:
    """Write one read-only review packet outside its source repository.

    The packet is generated before any write, and the destination is exclusive
    so a reviewer cannot accidentally replace a captured case or an earlier
    packet with a partial result.
    """

    packet = inspect_corpus_case(
        kind,
        case_path,
        max_index_files=max_index_files,
        index_checkpoint_directory=index_checkpoint_directory,
        temporary_directory=temporary_directory,
    )
    output = Path(output_path).resolve()
    repository_value = str(packet.get("repository", "")).strip()
    if repository_value:
        repository = Path(repository_value).resolve()
        try:
            output.relative_to(repository)
        except ValueError:
            pass
        else:
            raise ConfigError(
                "Review packet output must be outside the benchmark repository"
            )
    _write_json(packet, output, exclusive=True)
    return output


def write_review_packet_markdown(
    packet_path: str | Path,
    output_path: str | Path,
    *,
    allow_incomplete_candidate: bool = False,
) -> Path:
    """Export an audited review packet as a read-only Markdown handoff.

    The Markdown is a reviewer aid, not evidence.  It deliberately renders
    static graph material as candidate-only navigation and never copies it
    into ground-truth fields.  The persisted packet is audited before any
    output is written, and the destination is exclusive and repository
    external just like the JSON packet workflow.  ``allow_incomplete_candidate``
    permits only the narrow static-index coverage blocker for navigation.
    """

    packet_file = Path(packet_path).resolve()
    try:
        packet = json.loads(packet_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load review packet {packet_file}: {exc}") from exc
    if not isinstance(packet, dict):
        raise ConfigError("Review packet must be a JSON object")
    if packet.get("protocol") != "myagent-benchmark-review-packet-v1":
        raise ConfigError("Unsupported benchmark review packet protocol")
    packet_audit = audit_review_packet(packet_file)
    navigation_only_incomplete = packet_audit.get("passed") is not True
    if allow_incomplete_candidate:
        if packet_audit.get("navigation_passed") is not True:
            raise ConfigError(
                "Review packet is not safe for candidate navigation: "
                + "; ".join(
                    str(item)
                    for item in packet_audit.get("navigation_blockers", [])
                )
            )
    elif navigation_only_incomplete:
        raise ConfigError(
            "Review packet evidence audit failed: "
            + "; ".join(str(item) for item in packet_audit.get("blockers", []))
        )

    output = Path(output_path).resolve()
    repository_value = str(packet.get("repository", "")).strip()
    if repository_value:
        repository = Path(repository_value).resolve()
        try:
            output.relative_to(repository)
        except ValueError:
            pass
        else:
            raise ConfigError(
                "Review Markdown output must be outside the benchmark repository"
            )
    temporary = output.with_suffix(output.suffix + ".tmp")
    if output.exists() or temporary.exists():
        raise ConfigError(f"Review Markdown already exists: {output}")

    def cell(value: Any) -> str:
        text = str(value if value is not None else "")
        return text.replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()

    def list_values(values: Any, limit: int = 24) -> list[str]:
        if not isinstance(values, list):
            return []
        result: list[str] = []
        for value in values[:limit]:
            if isinstance(value, Mapping):
                label = str(
                    value.get("qualified_name")
                    or value.get("endpoint")
                    or value.get("path")
                    or value.get("src_symbol")
                    or ""
                ).strip()
            else:
                label = str(value).strip()
            if label:
                result.append(label)
        return result

    graph = packet.get("static_task_graph")
    graph = graph if isinstance(graph, Mapping) else {}
    checklist = packet.get("review_checklist")
    checklist = checklist if isinstance(checklist, list) else []
    git = packet.get("git")
    git = git if isinstance(git, Mapping) else {}
    actions = packet.get("next_actions")
    actions = actions if isinstance(actions, list) else []
    lines = [
        f"# Review Packet: {cell(packet.get('name') or packet_file.stem)}",
        "",
        "> This is a read-only reviewer handoff. Static graph entries are candidate-only navigation evidence, not Ground Truth.",
        "> Do not mark a duty covered from this document alone; inspect the pinned baseline and record independent evidence in the review plan.",
        "",
        "## Identity",
        "",
        f"- **Kind:** `{cell(packet.get('kind'))}`",
        f"- **Task:** {cell(packet.get('task'))}",
        f"- **Repository:** `{cell(packet.get('repository'))}`",
        f"- **Base commit:** `{cell(packet.get('base_ref'))}`",
        f"- **Packet:** `{cell(packet_file)}`",
        f"- **Ground-truth status:** `{cell(packet.get('ground_truth_status') or 'not_written')}`",
        f"- **Strict packet audit:** `{'failed' if navigation_only_incomplete else 'passed'}`",
        "",
        "## Git Evidence",
        "",
        f"- Base ref valid: `{bool(git.get('base_ref_valid'))}`",
        f"- Provenance ref valid: `{bool(git.get('provenance_reference_is_commit'))}`",
        f"- Diff stat: {cell(git.get('diff_stat') or 'none')}",
        "",
        "Changed files:",
    ]
    if navigation_only_incomplete:
        lines[4:4] = [
            "> **CANDIDATE NAVIGATION ONLY:** strict packet audit failed because static index coverage is incomplete.",
            "> This handoff is a reviewer navigation aid only. It must not be used as Ground Truth or benchmark evidence.",
            "> Strict packet blockers: "
            + "; ".join(
                cell(item) for item in packet_audit.get("blockers", [])
            ),
            "",
        ]
    changed_files = git.get("changed_files")
    if isinstance(changed_files, list) and changed_files:
        for item in changed_files[:80]:
            if isinstance(item, Mapping):
                lines.append(f"- `{cell(item.get('status'))}` `{cell(item.get('path'))}`")
    else:
        lines.append("- none recorded")

    lines.extend(
        [
            "",
            "## Review Checklist",
            "",
            "| Duty | Status | Required | Evidence refs |",
            "| --- | --- | --- | --- |",
        ]
    )
    for item in checklist:
        if not isinstance(item, Mapping):
            continue
        refs = item.get("evidence_refs")
        refs_text = ", ".join(f"`{cell(value)}`" for value in refs[:8]) if isinstance(refs, list) else ""
        lines.append(
            f"| `{cell(item.get('id'))}` | `{cell(item.get('status') or 'pending')}` | "
            f"`{bool(item.get('required_by_case'))}` | {refs_text or 'none'} |"
        )
    if not checklist:
        lines.append("| none | `missing` | `false` | none |")

    semantic = list_values(graph.get("semantic_navigation_candidates"))
    anchors = list_values(graph.get("initial_anchors"))
    demoted = graph.get("demoted_anchors")
    demoted = demoted if isinstance(demoted, list) else []
    previews = graph.get("candidate_relationship_previews")
    previews = previews if isinstance(previews, list) else []
    ambiguous = list_values(graph.get("ambiguous_endpoints"))
    unresolved = list_values(graph.get("unresolved_endpoints"))
    lines.extend(
        [
            "",
            "## Candidate Navigation (Not Truth)",
            "",
            f"- Graph derivation version: `{cell(graph.get('derivation_version') or 'not_recorded')}`",
            f"- Semantic navigation candidates: `{len(semantic)}` shown (bounded)",
            f"- Relationship previews: `{len(previews)}` shown (bounded)",
            f"- Ambiguous endpoints: `{len(ambiguous)}` shown (bounded)",
            f"- Unresolved endpoints: `{len(unresolved)}` shown (bounded)",
            f"- Slice truncated: `{bool(graph.get('truncated'))}`",
            "",
        ]
    )
    if anchors:
        lines.extend(["Initial graph anchors (static candidates):", ""])
        lines.extend(f"- `{cell(value)}`" for value in anchors)
        lines.append("")
    if demoted:
        lines.extend(["Demoted anchors (candidate-only; excluded from initial graph anchors):", ""])
        for item in demoted[:24]:
            if isinstance(item, Mapping):
                lines.append(f"- `{cell(item.get('anchor'))}`: {cell(item.get('reason'))}")
        lines.append("")
    if semantic:
        lines.append("Semantic candidates:")
        lines.extend(f"- `{cell(value)}`" for value in semantic)
        lines.append("")
    if previews:
        lines.extend(
            [
                "Relationship preview symbols:",
                *(
                    f"- `{cell(item.get('qualified_name'))}`: "
                    f"forward={len(item.get('forward_relationships', [])) if isinstance(item, Mapping) else 0}, "
                    f"upstream={len(item.get('upstream_relationships', [])) if isinstance(item, Mapping) else 0}"
                    for item in previews[:24]
                    if isinstance(item, Mapping)
                ),
                "",
            ]
        )
    for title, values in (("Ambiguous endpoints", ambiguous), ("Unresolved endpoints", unresolved)):
        if values:
            lines.append(f"{title}:")
            lines.extend(f"- `{cell(value)}`" for value in values)
            lines.append("")

    lines.extend(["## Required Next Actions", ""])
    if actions:
        for item in actions[:40]:
            if not isinstance(item, Mapping):
                continue
            action = cell(item.get("action") or "review")
            reason = cell(item.get("reason") or "")
            lines.append(f"- **`{action}`**: {reason}")
    else:
        lines.append("- none recorded")
    lines.extend(
        [
            "",
            "## Evidence Boundary",
            "",
            "This export does not create reviewer identity, notes, Ground Truth, hidden evaluators, or runtime verification.",
            "Complete those independently, then run `audit-review-plan --complete` before `review-batch`.",
            "",
        ]
    )
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        os.replace(temporary, output)
    except Exception:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise
    return output


def write_review_packet_markdown_batch(
    packet_directory: str | Path,
    output_directory: str | Path,
    *,
    allow_incomplete_candidate: bool = False,
) -> list[Path]:
    """Export every audited packet in a directory as Markdown atomically.

    The complete packet directory is audited before the destination is
    created.  Markdown files are rendered in a sibling staging directory and
    the directory is published only after every packet succeeds, so a failed
    packet cannot leave a partial reviewer handoff behind.  Candidate mode
    keeps the same atomic behavior while tolerating only coverage-incomplete
    static packets.
    """

    source = Path(packet_directory).resolve()
    output = Path(output_directory).resolve()
    if not source.is_dir():
        raise ConfigError(f"Review packet directory does not exist: {source}")
    if output.exists():
        raise ConfigError(f"Review Markdown output directory already exists: {output}")

    # Audit before creating either the final output directory or a staging
    # directory. Candidate navigation mode only tolerates the narrow
    # coverage-incomplete classification.
    batch_audit = audit_review_packet_batch(source)
    if allow_incomplete_candidate:
        unsafe = [
            case for case in batch_audit.get("cases", [])
            if case.get("navigation_passed") is not True
        ]
        if unsafe:
            details = []
            for case in unsafe:
                details.append(
                    str(case.get("name") or case.get("packet") or "packet")
                    + ": "
                    + "; ".join(
                        str(item) for item in case.get("navigation_blockers", [])
                    )
                )
            raise ConfigError(
                "Review packet batch is not safe for candidate navigation: "
                + "; ".join(details)
            )
    elif not batch_audit.get("passed"):
        raise ConfigError(
            "Review packet batch audit failed: "
            + "; ".join(str(item) for item in batch_audit.get("blockers", []))
        )
    packet_paths = sorted(source.glob("*.json"), key=lambda item: item.name.casefold())
    if not packet_paths:
        # Keep this guard explicit even though the batch audit already checks
        # it; it protects the function if the audit implementation changes.
        raise ConfigError(f"Review packet directory contains no JSON packets: {source}")

    destinations = [output / f"{packet_path.stem}.md" for packet_path in packet_paths]
    destination_names = [path.name.casefold() for path in destinations]
    if len(destination_names) != len(set(destination_names)):
        raise ConfigError("Review packet filenames collide after Markdown export")

    for packet_path in packet_paths:
        try:
            raw = json.loads(packet_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Cannot load review packet {packet_path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigError(f"Review packet must be a JSON object: {packet_path}")
        repository_value = str(raw.get("repository", "")).strip()
        if repository_value:
            repository = Path(repository_value).resolve()
            try:
                output.relative_to(repository)
            except ValueError:
                pass
            else:
                raise ConfigError(
                    "Review Markdown output directory must be outside all benchmark repositories"
                )

    # Create only the parent.  The final output directory itself is created by
    # the atomic rename below after every file has been rendered successfully.
    output.parent.mkdir(parents=True, exist_ok=True)
    staging: Path | None = None
    manifest_entries: list[dict[str, Any]] = []
    try:
        staging = Path(
            tempfile.mkdtemp(prefix=f".{output.name}.review-markdown-", dir=output.parent)
        )
        for packet_path, destination in zip(packet_paths, destinations):
            staged_destination = staging / destination.name
            write_review_packet_markdown(
                packet_path,
                staged_destination,
                allow_incomplete_candidate=allow_incomplete_candidate,
            )
            try:
                packet_payload = json.loads(packet_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ConfigError(f"Cannot reload review packet {packet_path}: {exc}") from exc
            if not isinstance(packet_payload, dict):
                raise ConfigError(f"Review packet must be a JSON object: {packet_path}")
            packet_digest = _path_digest(packet_path)
            markdown_digest = _path_digest(staged_destination)
            if packet_digest is None or markdown_digest is None:
                raise ConfigError(
                    f"Cannot hash review handoff inputs: {packet_path}"
                )
            checklist = packet_payload.get("review_checklist")
            packet_audit = audit_review_packet(packet_path)
            manifest_entries.append(
                {
                    "name": str(packet_payload.get("name") or packet_path.stem),
                    "packet": str(packet_path),
                    "packet_sha256": packet_digest,
                    "markdown": destination.name,
                    "markdown_sha256": markdown_digest,
                    "kind": str(packet_payload.get("kind", "")),
                    "repository": str(packet_payload.get("repository", "")),
                    "base_ref": str(packet_payload.get("base_ref", "")),
                    "checklist_count": len(checklist) if isinstance(checklist, list) else 0,
                    "candidate_only": True,
                    "human_verified": bool(
                        isinstance(packet_payload.get("review_state"), dict)
                        and packet_payload["review_state"].get("human_verified") is True
                    ),
                    "packet_audit_passed": packet_audit.get("passed") is True,
                    "packet_audit_blockers": list(packet_audit.get("blockers", [])),
                    "navigation_only_incomplete": packet_audit.get("passed") is not True,
                }
            )
        navigation_only_incomplete = any(
            item.get("navigation_only_incomplete") is True for item in manifest_entries
        )
        manifest = {
            "protocol": "myagent-benchmark-review-markdown-bundle-v1",
            "source_directory": str(source),
            "packet_count": len(manifest_entries),
            "entries": manifest_entries,
            "read_only": True,
            "candidate_only": True,
            "ground_truth_written": False,
            "navigation_only_incomplete": navigation_only_incomplete,
            "human_verified_cases": sum(
                1 for item in manifest_entries if item["human_verified"] is True
            ),
            "mutated": False,
        }
        _write_json(manifest, staging / "review-manifest.json", exclusive=True)
        if output.exists():
            raise ConfigError(f"Review Markdown output directory already exists: {output}")
        os.replace(staging, output)
        staging = None
    except Exception:
        # ``write_review_packet_markdown`` only writes inside staging, and the
        # final directory is published once.  Removing staging is therefore
        # enough to guarantee no partial output remains at the requested path.
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
        raise

    return destinations


def audit_review_markdown_bundle(
    bundle_directory: str | Path,
    *,
    require_valid: bool = False,
) -> dict[str, Any]:
    """Audit a previously exported Markdown reviewer handoff without mutation."""

    root = Path(bundle_directory).resolve()
    manifest_path = root / "review-manifest.json"
    blockers: list[str] = []
    if not root.is_dir():
        raise ConfigError(f"Review Markdown bundle directory does not exist: {root}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load review Markdown manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ConfigError("Review Markdown manifest must be a JSON object")
    if manifest.get("protocol") != "myagent-benchmark-review-markdown-bundle-v1":
        blockers.append("unsupported review Markdown bundle protocol")
    if manifest.get("candidate_only") is not True:
        blockers.append("bundle must remain candidate_only")
    if manifest.get("read_only") is not True:
        blockers.append("bundle must remain read_only")
    if manifest.get("ground_truth_written") is not False:
        blockers.append("bundle must not claim Ground Truth was written")
    navigation_only_incomplete = manifest.get("navigation_only_incomplete") is True
    if "navigation_only_incomplete" in manifest and not isinstance(
        manifest.get("navigation_only_incomplete"), bool
    ):
        blockers.append("manifest.navigation_only_incomplete must be boolean")
    source_value = str(manifest.get("source_directory", "")).strip()
    source_directory = Path(source_value).resolve() if source_value else None
    if source_directory is None or not source_directory.is_dir():
        blockers.append("manifest.source_directory does not exist")
    entries = manifest.get("entries")
    if not isinstance(entries, list):
        blockers.append("manifest.entries must be an array")
        entries = []
    expected_count = manifest.get("packet_count")
    if not isinstance(expected_count, int) or expected_count != len(entries):
        blockers.append("manifest.packet_count does not match entries")
    seen_markdown: set[str] = set()
    verified_count = 0
    for index, entry in enumerate(entries, 1):
        label = f"manifest.entries[{index}]"
        if not isinstance(entry, dict):
            blockers.append(f"{label} must be an object")
            continue
        if entry.get("candidate_only") is not True:
            blockers.append(f"{label}.candidate_only must be true")
        entry_navigation_only = entry.get("navigation_only_incomplete") is True
        entry_packet_audit_passed = entry.get("packet_audit_passed") is True
        entry_blockers = entry.get("packet_audit_blockers", [])
        if "navigation_only_incomplete" in entry and not isinstance(
            entry.get("navigation_only_incomplete"), bool
        ):
            blockers.append(f"{label}.navigation_only_incomplete must be boolean")
        if "packet_audit_passed" in entry and not isinstance(
            entry.get("packet_audit_passed"), bool
        ):
            blockers.append(f"{label}.packet_audit_passed must be boolean")
        if "packet_audit_blockers" in entry and not isinstance(entry_blockers, list):
            blockers.append(f"{label}.packet_audit_blockers must be an array")
        human_verified = entry.get("human_verified") is True
        verified_count += int(human_verified)
        packet_value = str(entry.get("packet", "")).strip()
        markdown_value = str(entry.get("markdown", "")).strip()
        packet_candidate = Path(packet_value) if packet_value else None
        if packet_candidate is not None and not packet_candidate.is_absolute():
            blockers.append(f"{label}.packet must be an absolute path")
        packet_path = packet_candidate.resolve() if packet_candidate is not None else None
        markdown_path = (root / markdown_value).resolve() if markdown_value else None
        if not packet_path or not packet_path.is_file():
            blockers.append(f"{label} packet does not exist")
            continue
        if source_directory is not None and packet_path.parent != source_directory:
            blockers.append(f"{label}.packet is outside manifest.source_directory")
        if not markdown_path:
            blockers.append(f"{label}.markdown is required")
            continue
        try:
            markdown_path.relative_to(root)
        except ValueError:
            blockers.append(f"{label}.markdown escapes the bundle directory")
            continue
        if markdown_path.suffix.casefold() != ".md":
            blockers.append(f"{label}.markdown must reference a Markdown file")
        markdown_key = str(markdown_path).casefold()
        if markdown_key in seen_markdown:
            blockers.append(f"{label}.markdown is duplicated")
        seen_markdown.add(markdown_key)
        packet_digest = _path_digest(packet_path)
        markdown_digest = _path_digest(markdown_path)
        if packet_digest is None or packet_digest != str(entry.get("packet_sha256", "")).lower():
            blockers.append(f"{label}.packet_sha256 does not match the source packet")
        if markdown_digest is None or markdown_digest != str(entry.get("markdown_sha256", "")).lower():
            blockers.append(f"{label}.markdown_sha256 does not match the exported Markdown")
        try:
            packet_payload = json.loads(packet_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            blockers.append(f"{label} packet JSON cannot be loaded: {exc}")
            continue
        if not isinstance(packet_payload, dict):
            blockers.append(f"{label} packet must be a JSON object")
            continue
        packet_audit = audit_review_packet(packet_path)
        if packet_audit.get("passed") is not True:
            if not navigation_only_incomplete or packet_audit.get("navigation_passed") is not True:
                blockers.append(
                    f"{label} source packet failed evidence audit: "
                    + "; ".join(str(item) for item in packet_audit.get("blockers", [])[:8])
                )
        if "packet_audit_passed" in entry and entry_packet_audit_passed != (
            packet_audit.get("passed") is True
        ):
            blockers.append(f"{label}.packet_audit_passed does not match the source packet")
        if isinstance(entry_blockers, list) and entry_blockers != list(
            packet_audit.get("blockers", [])
        ):
            blockers.append(f"{label}.packet_audit_blockers do not match the source packet")
        if "navigation_only_incomplete" in entry and entry_navigation_only != (
            packet_audit.get("passed") is not True
        ):
            blockers.append(
                f"{label}.navigation_only_incomplete does not match the source packet"
            )
        for field in ("name", "kind", "repository", "base_ref"):
            if str(entry.get(field, "")) != str(packet_payload.get(field, "")):
                blockers.append(f"{label}.{field} does not match the source packet")
        packet_human_verified = bool(
            isinstance(packet_payload.get("review_state"), dict)
            and packet_payload["review_state"].get("human_verified") is True
        )
        if human_verified != packet_human_verified:
            blockers.append(f"{label}.human_verified does not match the source packet")
        try:
            markdown_text = markdown_path.read_text(encoding="utf-8")
        except OSError as exc:
            blockers.append(f"{label} Markdown cannot be read: {exc}")
        else:
            if "candidate-only" not in markdown_text:
                blockers.append(f"{label} Markdown is missing the candidate-only boundary")
        checklist = packet_payload.get("review_checklist")
        if entry.get("checklist_count") != (
            len(checklist) if isinstance(checklist, list) else 0
        ):
            blockers.append(f"{label}.checklist_count does not match the source packet")
    if manifest.get("human_verified_cases") != verified_count:
        blockers.append("manifest.human_verified_cases does not match entries")
    actual_navigation_only = any(
        isinstance(entry, dict) and entry.get("navigation_only_incomplete") is True
        for entry in entries
    )
    if "navigation_only_incomplete" in manifest and navigation_only_incomplete != actual_navigation_only:
        blockers.append("manifest.navigation_only_incomplete does not match entries")
    if navigation_only_incomplete:
        if verified_count:
            blockers.append("candidate navigation bundle cannot contain human-verified cases")
        if any(
            isinstance(entry, dict)
            and entry.get("navigation_only_incomplete") is not True
            and entry.get("packet_audit_passed") is not True
            for entry in entries
        ):
            blockers.append(
                "navigation-only bundle contains an entry without a valid strict audit"
            )
    listed_markdown = {
        str((root / str(entry.get("markdown", ""))).resolve()).casefold()
        for entry in entries
        if isinstance(entry, dict) and str(entry.get("markdown", "")).strip()
    }
    actual_markdown = {
        str(path.resolve()).casefold() for path in root.glob("*.md") if path.is_file()
    }
    if listed_markdown != actual_markdown:
        blockers.append("bundle Markdown files do not match manifest entries")
    result = {
        "protocol": "myagent-benchmark-review-markdown-bundle-audit-v1",
        "bundle": str(root),
        "manifest": str(manifest_path),
        "packets": len(entries),
        "passed": not blockers,
        "blockers": list(dict.fromkeys(blockers)),
        "candidate_only": manifest.get("candidate_only") is True,
        "navigation_only_incomplete": navigation_only_incomplete,
        "human_verified_cases": verified_count,
        "mutated": False,
    }
    if require_valid and not result["passed"]:
        raise ConfigError(
            "Review Markdown bundle audit failed: " + "; ".join(result["blockers"])
        )
    return result


def _copy_workspace_coding_fixtures(
    evidence: dict[str, Any],
    source_evidence_path: Path,
    destination_evidence_path: Path,
    staging_root: Path,
) -> list[dict[str, Any]]:
    """Relocate existing coding fixtures into an editable workspace.

    Candidate evidence may contain absolute paths from a preparation machine.
    Valid existing files/directories are copied and references are rewritten;
    missing placeholders are left untouched so the reviewer can author a real
    evaluator later and the normal audit can still report the missing evidence.
    """

    evaluation = evidence.get("evaluation")
    if not isinstance(evaluation, list):
        return []
    bindings: list[dict[str, Any]] = []
    fixture_root = destination_evidence_path.parent / "fixtures"
    for index, item in enumerate(evaluation, 1):
        if not isinstance(item, dict):
            continue
        fixture_value = str(item.get("fixture", "")).strip()
        if not fixture_value:
            continue
        source_fixture = Path(fixture_value)
        source_fixture = (
            source_fixture
            if source_fixture.is_absolute()
            else source_evidence_path.parent / source_fixture
        ).resolve()
        if not source_fixture.is_file() and not source_fixture.is_dir():
            continue
        source_digest = _path_digest(source_fixture)
        if source_digest is None:
            continue
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", source_fixture.name)
        safe_name = safe_name or f"fixture-{index}"
        destination_fixture = fixture_root / f"{index}-{safe_name}"
        if destination_fixture.exists():
            raise ConfigError(
                f"Coding fixture destination is duplicated: {destination_fixture}"
            )
        fixture_root.mkdir(parents=True, exist_ok=True)
        if source_fixture.is_dir():
            shutil.copytree(source_fixture, destination_fixture)
        else:
            shutil.copyfile(source_fixture, destination_fixture)
        destination_digest = _path_digest(destination_fixture)
        if destination_digest is None:
            raise ConfigError(f"Cannot hash copied coding fixture: {destination_fixture}")
        relative_fixture = Path(
            os.path.relpath(destination_fixture, destination_evidence_path.parent)
        ).as_posix()
        normalized_item = dict(item)
        normalized_item["fixture"] = relative_fixture
        for key in ("program",):
            part = str(item.get(key, "")).strip()
            if part and not part.startswith("-"):
                candidate = Path(part)
                candidate = (
                    candidate
                    if candidate.is_absolute()
                    else source_evidence_path.parent / candidate
                ).resolve()
                if candidate == source_fixture:
                    normalized_item[key] = relative_fixture
        args = item.get("args")
        if isinstance(args, list):
            normalized_args: list[Any] = []
            for arg in args:
                part = str(arg).strip()
                if part and not part.startswith("-"):
                    candidate = Path(part)
                    candidate = (
                        candidate
                        if candidate.is_absolute()
                        else source_evidence_path.parent / candidate
                    ).resolve()
                    if candidate == source_fixture:
                        normalized_args.append(relative_fixture)
                        continue
                normalized_args.append(arg)
            normalized_item["args"] = normalized_args
        evaluation[index - 1] = normalized_item
        bindings.append(
            {
                "evaluation_index": index,
                "source": str(source_fixture),
                "source_sha256": source_digest,
                "copy": str(Path("evidence") / "fixtures" / destination_fixture.name),
                "copy_sha256": destination_digest,
            }
        )
    return bindings


def write_review_workspace(
    kind: str,
    plan_path: str | Path,
    output_directory: str | Path,
    *,
    blind: bool = False,
    allow_incomplete_candidate: bool = False,
) -> dict[str, Any]:
    """Create an editable, evidence-bound independent-review workspace.

    Unlike the read-only Markdown bundle, this workspace contains an editable
    evidence file and review plan for each case. The copies stay explicitly
    unverified; only an independent reviewer may fill them. ``blind=True``
    creates evidence templates without copying candidate truth, baseline
    evidence, or coding fixtures, so static navigation material cannot silently
    become reviewer confirmation. A manifest binds every editable entry to the
    original plan, captured case, review packet, and rendered Markdown without
    treating candidate evidence as Ground Truth. ``allow_incomplete_candidate``
    permits only packets whose strict audit is blocked by static index coverage.
    """

    normalized = _corpus_kind(kind)
    blind_mode = bool(blind)
    source_plan = Path(plan_path).resolve()
    output = Path(output_directory).resolve()
    if output.exists():
        raise ConfigError(f"Review workspace output directory already exists: {output}")
    try:
        raw_plan = json.loads(source_plan.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load review plan {source_plan}: {exc}") from exc
    if not isinstance(raw_plan, dict):
        raise ConfigError("Review workspace source plan must be a JSON object")
    if raw_plan.get("protocol") != "myagent-benchmark-review-plan-v1":
        raise ConfigError("Unsupported benchmark review plan protocol")
    if str(raw_plan.get("kind", "")).strip().lower() != normalized:
        raise ConfigError(f"Review plan kind does not match {normalized}")
    entries = raw_plan.get("cases")
    if not isinstance(entries, list) or not entries:
        raise ConfigError("Benchmark review plan must contain a non-empty cases array")
    source_plan_digest = _path_digest(source_plan)
    if source_plan_digest is None:
        raise ConfigError(f"Cannot hash review plan: {source_plan}")

    output.parent.mkdir(parents=True, exist_ok=True)
    staging: Path | None = None
    try:
        staging = Path(
            tempfile.mkdtemp(prefix=f".{output.name}.review-workspace-", dir=output.parent)
        )
        editable_entries: list[dict[str, Any]] = []
        manifest_entries: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        evidence_key = "ground_truth" if normalized == "understanding" else "coding_evidence"
        for index, entry in enumerate(entries, 1):
            if not isinstance(entry, dict):
                raise ConfigError(f"Benchmark review plan entry {index} must be an object")
            raw_case = str(entry.get("case", entry.get("path", ""))).strip()
            if not raw_case:
                raise ConfigError(f"Benchmark review plan entry {index} requires case")
            case_candidate = Path(raw_case)
            case_path = (
                case_candidate
                if case_candidate.is_absolute()
                else source_plan.parent / case_candidate
            ).resolve()
            try:
                case = json.loads(case_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ConfigError(f"Cannot load benchmark case {case_path}: {exc}") from exc
            if not isinstance(case, dict):
                raise ConfigError(f"Benchmark case must be a JSON object: {case_path}")
            name = str(case.get("name", "")).strip()
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
                raise ConfigError(f"Benchmark case name is not safe: {name!r}")
            if name.casefold() in seen_names:
                raise ConfigError(f"Benchmark case name is duplicated: {name}")
            seen_names.add(name.casefold())
            repository = _case_repository(case, case_path.parent)
            try:
                output.relative_to(repository)
            except ValueError:
                pass
            else:
                raise ConfigError(
                    "Review workspace output directory must be outside every benchmark repository"
                )

            packet_value = str(entry.get("review_packet", "")).strip()
            if not packet_value:
                raise ConfigError(
                    f"Benchmark review plan entry {index} requires review_packet"
                )
            packet_candidate = Path(packet_value)
            packet_path = (
                packet_candidate
                if packet_candidate.is_absolute()
                else source_plan.parent / packet_candidate
            ).resolve()
            packet_audit = audit_review_packet(packet_path)
            packet_navigation_only = packet_audit.get("passed") is not True
            if allow_incomplete_candidate:
                if packet_audit.get("navigation_passed") is not True:
                    raise ConfigError(
                        f"Review packet is not safe for candidate navigation: {name}: "
                        + "; ".join(
                            str(item)
                            for item in packet_audit.get("navigation_blockers", [])
                        )
                    )
            elif packet_navigation_only:
                raise ConfigError(
                    f"Review packet evidence audit failed for {name}: "
                    + "; ".join(str(item) for item in packet_audit.get("blockers", []))
                )
            try:
                packet = json.loads(packet_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ConfigError(f"Cannot load review packet {packet_path}: {exc}") from exc
            if not isinstance(packet, dict):
                raise ConfigError(f"Review packet must be a JSON object: {packet_path}")
            if str(packet.get("name", "")).casefold() != name.casefold():
                raise ConfigError(f"Review packet name does not match case {name}")
            if str(packet.get("kind", "")).strip().lower() != normalized:
                raise ConfigError(f"Review packet kind does not match case {name}")
            if Path(str(packet.get("repository", ""))).resolve() != repository:
                raise ConfigError(f"Review packet repository does not match case {name}")
            if str(packet.get("base_ref", "")) != str(case.get("base_ref", "")):
                raise ConfigError(f"Review packet base_ref does not match case {name}")

            markdown_relative = Path("review") / f"{name}.md"
            markdown_path = staging / markdown_relative
            write_review_packet_markdown(
                packet_path,
                markdown_path,
                allow_incomplete_candidate=allow_incomplete_candidate,
            )

            evidence_relative = Path("evidence") / f"{name}.json"
            evidence_path = staging / evidence_relative
            source_evidence_value = str(entry.get(evidence_key, "")).strip()
            source_evidence_path: Path | None = None
            source_evidence_digest: str | None = None
            if source_evidence_value:
                candidate = Path(source_evidence_value)
                source_evidence_path = (
                    candidate if candidate.is_absolute() else source_plan.parent / candidate
                ).resolve()
            if (
                not blind_mode
                and source_evidence_path is not None
                and source_evidence_path.is_file()
            ):
                try:
                    evidence_payload = json.loads(
                        source_evidence_path.read_text(encoding="utf-8")
                    )
                except (OSError, json.JSONDecodeError) as exc:
                    raise ConfigError(
                        f"Cannot load review evidence {source_evidence_path}: {exc}"
                    ) from exc
                if not isinstance(evidence_payload, dict):
                    raise ConfigError(
                        f"Review evidence must be a JSON object: {source_evidence_path}"
                    )
                source_evidence_digest = _path_digest(source_evidence_path)
                if source_evidence_digest is None:
                    raise ConfigError(
                        f"Cannot hash review evidence: {source_evidence_path}"
                    )
                evidence_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source_evidence_path, evidence_path)
                fixture_bindings = (
                    _copy_workspace_coding_fixtures(
                        evidence_payload,
                        source_evidence_path,
                        evidence_path,
                        staging,
                    )
                    if normalized == "coding"
                    else []
                )
                if fixture_bindings:
                    _write_json(evidence_payload, evidence_path)
            else:
                fixture_bindings = []
                _write_json(
                    (
                        _understanding_ground_truth_template(
                            IntentRouter().analyze(str(case.get("task", "")))
                        )
                        if normalized == "understanding"
                        else _coding_evidence_template()
                    ),
                    evidence_path,
                    exclusive=True,
                )

            baseline_evidence_relative: Path | None = None
            baseline_evidence_path: Path | None = None
            baseline_evidence_seed_digest: str | None = None
            source_baseline_evidence_path: Path | None = None
            source_baseline_evidence_digest: str | None = None
            source_baseline_value = str(entry.get("baseline_evidence", "")).strip()
            if _candidate_baseline_confirmation_required(case):
                baseline_evidence_relative = Path("baseline-evidence") / f"{name}.json"
                baseline_evidence_path = staging / baseline_evidence_relative
                if source_baseline_value:
                    source_baseline_candidate = Path(source_baseline_value)
                    source_baseline_evidence_path = (
                        source_baseline_candidate
                        if source_baseline_candidate.is_absolute()
                        else source_plan.parent / source_baseline_candidate
                    ).resolve()
                if (
                    not blind_mode
                    and
                    source_baseline_evidence_path is not None
                    and source_baseline_evidence_path.is_file()
                ):
                    try:
                        source_baseline_evidence_path.relative_to(repository)
                    except ValueError:
                        pass
                    else:
                        raise ConfigError(
                            f"Candidate baseline evidence must be outside the benchmark repository for {name}"
                        )
                    try:
                        baseline_payload = json.loads(
                            source_baseline_evidence_path.read_text(encoding="utf-8")
                        )
                    except (OSError, json.JSONDecodeError) as exc:
                        raise ConfigError(
                            "Cannot load candidate baseline evidence "
                            f"{source_baseline_evidence_path}: {exc}"
                        ) from exc
                    if not isinstance(baseline_payload, dict):
                        raise ConfigError(
                            "Candidate baseline evidence must be a JSON object: "
                            f"{source_baseline_evidence_path}"
                        )
                    source_baseline_evidence_digest = _path_digest(
                        source_baseline_evidence_path
                    )
                    baseline_evidence_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(
                        source_baseline_evidence_path,
                        baseline_evidence_path,
                    )
                else:
                    _write_json(
                        _candidate_baseline_evidence_template(case),
                        baseline_evidence_path,
                        exclusive=True,
                    )
                baseline_evidence_seed_digest = _path_digest(baseline_evidence_path)
                if baseline_evidence_seed_digest is None:
                    raise ConfigError(
                        f"Cannot hash candidate baseline evidence for {name}"
                    )
            elif source_baseline_value:
                raise ConfigError(
                    f"baseline_evidence is only valid for a candidate-backed case: {name}"
                )

            output_name = str(entry.get("output", f"{name}.json")).strip()
            if (
                Path(output_name).name != output_name
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*\.json", output_name)
            ):
                raise ConfigError(f"Review output filename is invalid for {name}")
            editable_entry: dict[str, Any] = {
                "case": str(case_path),
                "reviewer": str(entry.get("reviewer", "")),
                "notes": str(entry.get("notes", "")),
                "output": output_name,
                evidence_key: str(evidence_relative),
                "review_packet": str(packet_path),
                "packet_audit_passed": packet_audit.get("passed") is True,
                "packet_audit_blockers": list(packet_audit.get("blockers", [])),
                "navigation_only_incomplete": packet_navigation_only,
            }
            if _candidate_baseline_confirmation_required(case):
                editable_entry["confirm_candidate_baseline"] = (
                    entry.get("confirm_candidate_baseline") is True
                )
                assert baseline_evidence_relative is not None
                editable_entry["baseline_evidence"] = baseline_evidence_relative.as_posix()
            editable_entries.append(editable_entry)

            case_digest = _path_digest(case_path)
            packet_digest = _path_digest(packet_path)
            markdown_digest = _path_digest(markdown_path)
            evidence_seed_digest = _path_digest(evidence_path)
            if not all((case_digest, packet_digest, markdown_digest, evidence_seed_digest)):
                raise ConfigError(f"Cannot hash review workspace inputs for {name}")
            manifest_entry: dict[str, Any] = {
                "index": index,
                "name": name,
                "case": str(case_path),
                "case_sha256": case_digest,
                "review_packet": str(packet_path),
                "review_packet_sha256": packet_digest,
                "markdown": markdown_relative.as_posix(),
                "markdown_sha256": markdown_digest,
                "evidence": evidence_relative.as_posix(),
                "evidence_seed_sha256": evidence_seed_digest,
                "source_evidence": (
                    str(source_evidence_path)
                    if (
                        not blind_mode
                        and source_evidence_path is not None
                        and source_evidence_path.is_file()
                    )
                    else None
                ),
                "source_evidence_sha256": source_evidence_digest,
                "fixture_bindings": fixture_bindings,
                "output": output_name,
                "repository": str(repository),
                "base_ref": str(case.get("base_ref", "")),
                "packet_audit_passed": packet_audit.get("passed") is True,
                "packet_audit_blockers": list(packet_audit.get("blockers", [])),
                "navigation_only_incomplete": packet_navigation_only,
            }
            if baseline_evidence_relative is not None:
                manifest_entry.update(
                    {
                        "baseline_evidence": baseline_evidence_relative.as_posix(),
                        "baseline_evidence_seed_sha256": baseline_evidence_seed_digest,
                        "source_baseline_evidence": (
                            str(source_baseline_evidence_path)
                            if (
                                not blind_mode
                                and source_baseline_evidence_path is not None
                                and source_baseline_evidence_path.is_file()
                            )
                            else None
                        ),
                        "source_baseline_evidence_sha256": source_baseline_evidence_digest,
                    }
                )
            manifest_entries.append(manifest_entry)

        editable_plan = staging / "review-plan.json"
        _write_json(
            {
                "protocol": "myagent-benchmark-review-plan-v1",
                "kind": normalized,
                "status": "incomplete",
                "navigation_only_incomplete": any(
                    item.get("navigation_only_incomplete") is True
                    for item in manifest_entries
                ),
                "instructions": (
                    ("This is an evidence-blind workspace: candidate evidence was intentionally "
                     "not copied. " if blind_mode else "")
                    + "An independent reviewer must inspect review/*.md, fill reviewer and notes, "
                    "confirm candidate baselines when required, and replace candidate-only "
                    "evidence with independently verified evidence/*.json content. Candidate "
                    "cases also require an edited baseline-evidence/*.json manifest and at "
                    "least one hash-bound reproduction artifact."
                ),
                "cases": editable_entries,
            },
            editable_plan,
            exclusive=True,
        )
        guide = staging / "REVIEW.md"
        guide.write_text(
            "\n".join(
                [
                    "# Independent Review Workspace",
                    "",
                    "The Markdown and copied evidence are navigation material, not Ground Truth.",
                    *(
                        [
                            "Some packets are candidate-navigation-only because their strict audit reports incomplete static index coverage.",
                            "Reviewers must independently inspect the pinned baseline; this mode never creates Ground Truth or benchmark evidence.",
                        ]
                        if any(
                            item.get("navigation_only_incomplete") is True
                            for item in manifest_entries
                        )
                        else []
                    ),
                    *([
                        "This workspace is evidence-blind: candidate truth, baseline seeds, and coding fixtures were not copied.",
                        "Author the evidence from the pinned source and external issue/fix material.",
                    ] if blind_mode else []),
                    "For every case, inspect the pinned baseline and external issue/fix evidence.",
                    "Then edit `review-plan.json` and the matching file under `evidence/`.",
                    "Remove candidate-only fields only after independently checking each claim.",
                    *(
                        [
                            "",
                            "Coding evidence can be recorded without hand-editing JSON:",
                            "",
                            "```cmd",
                            f"myagent.cmd benchmark-corpus record-review-coding-scenario {output} CASE_NAME USER_VISIBLE_SCENARIO",
                            f"myagent.cmd benchmark-corpus record-review-coding-evaluation {output} CASE_NAME --name hidden-acceptance --purpose acceptance --fixture evidence\\fixtures\\ACCEPTANCE_FIXTURE --program PROGRAM",
                            f"myagent.cmd benchmark-corpus record-review-coding-evaluation {output} CASE_NAME --name hidden-regression --purpose regression --fixture evidence\\fixtures\\REGRESSION_FIXTURE --program PROGRAM",
                            f"myagent.cmd benchmark-corpus calibrate-review-coding-evaluator {output} CASE_NAME --name hidden-acceptance",
                            f"myagent.cmd benchmark-corpus calibrate-review-coding-evaluator {output} CASE_NAME --name hidden-regression",
                            f"myagent.cmd benchmark-corpus verify-review-coding-evaluator-fix {output} CASE_NAME --name hidden-acceptance",
                            f"myagent.cmd benchmark-corpus verify-review-coding-evaluator-fix {output} CASE_NAME --name hidden-regression",
                            f"myagent.cmd benchmark-corpus finalize-review-coding-evidence {output} CASE_NAME --attest-independent",
                            "```",
                            "",
                            "The fixture files must be authored before recording; these commands do not generate or execute them.",
                        ]
                        if normalized == "coding"
                        else []
                    ),
                    *(
                        [
                            "",
                            "Candidate baseline capture plans can be checked before any command runs:",
                            "",
                            "```cmd",
                            f"myagent.cmd benchmark-corpus audit-review-baseline-capture-plan {output} captures.json",
                            "```",
                        ]
                        if any(
                            isinstance(item, dict) and item.get("baseline_evidence")
                            for item in manifest_entries
                        )
                        else []
                    ),
                    "",
                    "Validate without changing files:",
                    "",
                    "```cmd",
                    f'myagent.cmd benchmark-corpus review-progress {normalized} "{output / "review-plan.json"}"'
                    + (
                        " --allow-incomplete-candidate"
                        if any(item.get("navigation_only_incomplete") is True for item in manifest_entries)
                        else ""
                    ),
                    f"myagent.cmd benchmark-corpus audit-review-workspace {output} --complete",
                    "```",
                    "",
                    "After validation, create reviewed case copies:",
                    "",
                    "```cmd",
                    f"myagent.cmd benchmark-corpus review-batch {normalized} {output / 'review-plan.json'} REVIEWED_CASE_DIRECTORY",
                    "```",
                    "",
                ]
            ),
            encoding="utf-8",
            newline="\n",
        )
        manifest = {
            "protocol": REVIEW_WORKSPACE_PROTOCOL,
            "kind": normalized,
            "source_plan": str(source_plan),
            "source_plan_sha256": source_plan_digest,
            "editable_plan": "review-plan.json",
            "guide": "REVIEW.md",
            "guide_sha256": _path_digest(guide),
            "review_mode": "evidence-blind" if blind_mode else "candidate-seeded",
            "navigation_only_incomplete": any(
                item.get("navigation_only_incomplete") is True
                for item in manifest_entries
            ),
            "case_count": len(manifest_entries),
            "entries": manifest_entries,
            "source_material_read_only": True,
            "review_evidence_editable": True,
            "ground_truth_created": False,
            "mutated_source": False,
        }
        _write_json(manifest, staging / "workspace-manifest.json", exclusive=True)
        if output.exists():
            raise ConfigError(f"Review workspace output directory already exists: {output}")
        os.replace(staging, output)
        staging = None
    except Exception:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
        raise

    return {
        "protocol": REVIEW_WORKSPACE_PROTOCOL,
        "workspace": str(output),
        "plan": str(output / "review-plan.json"),
        "manifest": str(output / "workspace-manifest.json"),
        "cases": len(entries),
        "review_mode": "evidence-blind" if blind_mode else "candidate-seeded",
        "navigation_only_incomplete": any(
            item.get("navigation_only_incomplete") is True
            for item in manifest_entries
        ),
        "ground_truth_created": False,
        "mutated_source": False,
    }


def audit_review_workspace(
    workspace_directory: str | Path,
    *,
    require_complete: bool = False,
) -> dict[str, Any]:
    """Audit immutable workspace bindings and current reviewer progress."""

    root = Path(workspace_directory).resolve()
    manifest_path = root / "workspace-manifest.json"
    if not root.is_dir():
        raise ConfigError(f"Review workspace directory does not exist: {root}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load review workspace manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ConfigError("Review workspace manifest must be a JSON object")

    blockers: list[str] = []
    if manifest.get("protocol") != REVIEW_WORKSPACE_PROTOCOL:
        blockers.append("unsupported review workspace protocol")
    try:
        normalized = _corpus_kind(str(manifest.get("kind", "")))
    except ConfigError as exc:
        normalized = "understanding"
        blockers.append(str(exc))
    if manifest.get("source_material_read_only") is not True:
        blockers.append("workspace must preserve source_material_read_only=true")
    if manifest.get("review_evidence_editable") is not True:
        blockers.append("workspace must declare review_evidence_editable=true")
    if manifest.get("ground_truth_created") is not False:
        blockers.append("workspace must not claim Ground Truth was created")
    if manifest.get("mutated_source") is not False:
        blockers.append("workspace must declare mutated_source=false")
    review_mode = str(manifest.get("review_mode", "candidate-seeded")).strip().lower()
    if review_mode not in {"candidate-seeded", "evidence-blind"}:
        blockers.append("workspace.review_mode must be candidate-seeded or evidence-blind")
    navigation_only_incomplete = manifest.get("navigation_only_incomplete") is True
    if "navigation_only_incomplete" in manifest and not isinstance(
        manifest.get("navigation_only_incomplete"), bool
    ):
        blockers.append("workspace.navigation_only_incomplete must be boolean")

    source_plan_value = str(manifest.get("source_plan", "")).strip()
    source_plan = Path(source_plan_value) if source_plan_value else None
    if source_plan is None or not source_plan.is_absolute() or not source_plan.is_file():
        blockers.append("manifest.source_plan must reference an existing absolute file")
        source_plan_payload: dict[str, Any] | None = None
    else:
        source_plan = source_plan.resolve()
        if _path_digest(source_plan) != str(manifest.get("source_plan_sha256", "")).lower():
            blockers.append("manifest.source_plan_sha256 does not match the source plan")
        try:
            loaded_source_plan = json.loads(source_plan.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            blockers.append(f"source plan cannot be loaded: {exc}")
            source_plan_payload = None
        else:
            source_plan_payload = loaded_source_plan if isinstance(loaded_source_plan, dict) else None
            if source_plan_payload is None:
                blockers.append("source plan must be a JSON object")
            else:
                if source_plan_payload.get("protocol") != "myagent-benchmark-review-plan-v1":
                    blockers.append("source plan uses an unsupported protocol")
                if str(source_plan_payload.get("kind", "")).strip().lower() != normalized:
                    blockers.append("source plan kind does not match the workspace")

    editable_value = str(manifest.get("editable_plan", "")).strip()
    editable_plan = (root / editable_value).resolve() if editable_value else None
    if editable_plan is None:
        blockers.append("manifest.editable_plan is required")
    else:
        try:
            editable_plan.relative_to(root)
        except ValueError:
            blockers.append("manifest.editable_plan escapes the workspace")
        if editable_plan.name != "review-plan.json" or not editable_plan.is_file():
            blockers.append("editable review-plan.json does not exist")
    try:
        editable_payload = (
            json.loads(editable_plan.read_text(encoding="utf-8"))
            if editable_plan is not None and editable_plan.is_file()
            else None
        )
    except (OSError, json.JSONDecodeError) as exc:
        editable_payload = None
        blockers.append(f"editable review plan cannot be loaded: {exc}")
    if not isinstance(editable_payload, dict):
        editable_entries: list[Any] = []
        blockers.append("editable review plan must be a JSON object")
    else:
        if editable_payload.get("protocol") != "myagent-benchmark-review-plan-v1":
            blockers.append("editable review plan uses an unsupported protocol")
        if str(editable_payload.get("kind", "")).strip().lower() != normalized:
            blockers.append("editable review plan kind does not match the workspace")
        value = editable_payload.get("cases")
        editable_entries = value if isinstance(value, list) else []
        if not isinstance(value, list):
            blockers.append("editable review plan cases must be an array")

    manifest_entries_value = manifest.get("entries")
    manifest_entries = manifest_entries_value if isinstance(manifest_entries_value, list) else []
    if not isinstance(manifest_entries_value, list):
        blockers.append("manifest.entries must be an array")
    if manifest.get("case_count") != len(manifest_entries):
        blockers.append("manifest.case_count does not match entries")
    if len(editable_entries) != len(manifest_entries):
        blockers.append("editable review plan case count does not match manifest")
    source_entries = (
        source_plan_payload.get("cases", [])
        if isinstance(source_plan_payload, dict)
        and isinstance(source_plan_payload.get("cases"), list)
        else []
    )
    if source_plan_payload is not None and len(source_entries) != len(manifest_entries):
        blockers.append("source review plan case count does not match manifest")

    evidence_key = "ground_truth" if normalized == "understanding" else "coding_evidence"
    seen_names: set[str] = set()
    edited_evidence_cases: list[str] = []
    edited_baseline_evidence_cases: list[str] = []
    edited_fixture_cases: list[str] = []
    for offset, manifest_entry in enumerate(manifest_entries):
        label = f"manifest.entries[{offset + 1}]"
        if not isinstance(manifest_entry, dict):
            blockers.append(f"{label} must be an object")
            continue
        name = str(manifest_entry.get("name", "")).strip()
        if manifest_entry.get("index") != offset + 1:
            blockers.append(f"{label}.index does not match its position")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
            blockers.append(f"{label}.name is invalid")
        elif name.casefold() in seen_names:
            blockers.append(f"{label}.name is duplicated")
        seen_names.add(name.casefold())

        case_value = str(manifest_entry.get("case", "")).strip()
        case_path = Path(case_value) if case_value else None
        if case_path is None or not case_path.is_absolute() or not case_path.is_file():
            blockers.append(f"{label}.case must reference an existing absolute file")
            case_payload = None
        else:
            case_path = case_path.resolve()
            if _path_digest(case_path) != str(manifest_entry.get("case_sha256", "")).lower():
                blockers.append(f"{label}.case_sha256 does not match the source case")
            try:
                loaded_case = json.loads(case_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                blockers.append(f"{label} case cannot be loaded: {exc}")
                case_payload = None
            else:
                case_payload = loaded_case if isinstance(loaded_case, dict) else None
                if case_payload is None:
                    blockers.append(f"{label} case must be a JSON object")
                else:
                    if str(case_payload.get("name", "")) != name:
                        blockers.append(f"{label}.name does not match the source case")
                    if str(case_payload.get("base_ref", "")) != str(
                        manifest_entry.get("base_ref", "")
                    ):
                        blockers.append(f"{label}.base_ref does not match the source case")
                    repository = _case_repository(case_payload, case_path.parent)
                    if str(repository) != str(manifest_entry.get("repository", "")):
                        blockers.append(f"{label}.repository does not match the source case")
                    try:
                        root.relative_to(repository)
                    except ValueError:
                        pass
                    else:
                        blockers.append(f"{label} workspace is inside the benchmark repository")

        packet_value = str(manifest_entry.get("review_packet", "")).strip()
        packet_path = Path(packet_value) if packet_value else None
        if packet_path is None or not packet_path.is_absolute() or not packet_path.is_file():
            blockers.append(f"{label}.review_packet must reference an existing absolute file")
        else:
            packet_path = packet_path.resolve()
            if _path_digest(packet_path) != str(
                manifest_entry.get("review_packet_sha256", "")
            ).lower():
                blockers.append(f"{label}.review_packet_sha256 does not match")
            packet_audit = audit_review_packet(packet_path)
            if packet_audit.get("passed") is not True:
                if not navigation_only_incomplete or packet_audit.get("navigation_passed") is not True:
                    blockers.append(f"{label} review packet failed evidence audit")
            if str(packet_audit.get("name", "")) != name:
                blockers.append(f"{label} review packet name does not match")
            declared_packet_audit = manifest_entry.get("packet_audit_passed")
            if "packet_audit_passed" in manifest_entry and not isinstance(declared_packet_audit, bool):
                blockers.append(f"{label}.packet_audit_passed must be boolean")
            elif "packet_audit_passed" in manifest_entry and declared_packet_audit != (
                packet_audit.get("passed") is True
            ):
                blockers.append(f"{label}.packet_audit_passed does not match source packet")
            declared_packet_blockers = manifest_entry.get("packet_audit_blockers", [])
            if "packet_audit_blockers" in manifest_entry:
                if not isinstance(declared_packet_blockers, list):
                    blockers.append(f"{label}.packet_audit_blockers must be an array")
                elif declared_packet_blockers != list(packet_audit.get("blockers", [])):
                    blockers.append(f"{label}.packet_audit_blockers do not match source packet")
            declared_navigation_only = manifest_entry.get("navigation_only_incomplete")
            if "navigation_only_incomplete" in manifest_entry and not isinstance(declared_navigation_only, bool):
                blockers.append(f"{label}.navigation_only_incomplete must be boolean")
            elif "navigation_only_incomplete" in manifest_entry and declared_navigation_only != (
                packet_audit.get("passed") is not True
            ):
                blockers.append(
                    f"{label}.navigation_only_incomplete does not match source packet"
                )

        for field, suffix in (("markdown", ".md"), ("evidence", ".json")):
            relative_value = str(manifest_entry.get(field, "")).strip()
            path = (root / relative_value).resolve() if relative_value else None
            if path is None:
                blockers.append(f"{label}.{field} is required")
                continue
            try:
                path.relative_to(root)
            except ValueError:
                blockers.append(f"{label}.{field} escapes the workspace")
                continue
            if path.suffix.casefold() != suffix or not path.is_file():
                blockers.append(f"{label}.{field} does not reference an existing {suffix} file")
            expected_relative = (
                Path("review") / f"{name}.md"
                if field == "markdown"
                else Path("evidence") / f"{name}.json"
            )
            if Path(relative_value.replace("\\", "/")) != expected_relative:
                blockers.append(f"{label}.{field} does not match the case filename")
            if field == "markdown" and _path_digest(path) != str(
                manifest_entry.get("markdown_sha256", "")
            ).lower():
                blockers.append(f"{label}.markdown_sha256 does not match")
            if field == "evidence":
                seed_digest = str(
                    manifest_entry.get("evidence_seed_sha256", "")
                ).lower()
                if not re.fullmatch(r"[0-9a-f]{64}", seed_digest):
                    blockers.append(f"{label}.evidence_seed_sha256 is invalid")
                elif _path_digest(path) != seed_digest:
                    edited_evidence_cases.append(name)

        baseline_relative_value = str(
            manifest_entry.get("baseline_evidence", "")
        ).strip()
        candidate_baseline_required = bool(
            isinstance(case_payload, Mapping)
            and _candidate_baseline_confirmation_required(case_payload)
        )
        if candidate_baseline_required:
            baseline_path = (
                (root / baseline_relative_value).resolve()
                if baseline_relative_value
                else None
            )
            if baseline_path is None:
                blockers.append(f"{label}.baseline_evidence is required")
            else:
                try:
                    baseline_path.relative_to(root)
                except ValueError:
                    blockers.append(f"{label}.baseline_evidence escapes the workspace")
                expected_baseline = Path("baseline-evidence") / f"{name}.json"
                if Path(baseline_relative_value.replace("\\", "/")) != expected_baseline:
                    blockers.append(
                        f"{label}.baseline_evidence does not match the case filename"
                    )
                if not baseline_path.is_file():
                    blockers.append(
                        f"{label}.baseline_evidence does not reference an existing .json file"
                    )
                else:
                    seed_digest = str(
                        manifest_entry.get("baseline_evidence_seed_sha256", "")
                    ).lower()
                    if not re.fullmatch(r"[0-9a-f]{64}", seed_digest):
                        blockers.append(
                            f"{label}.baseline_evidence_seed_sha256 is invalid"
                        )
                    elif _path_digest(baseline_path) != seed_digest:
                        edited_baseline_evidence_cases.append(name)
        elif baseline_relative_value:
            blockers.append(
                f"{label}.baseline_evidence requires a candidate-backed case"
            )

        fixture_bindings = manifest_entry.get("fixture_bindings", [])
        if not isinstance(fixture_bindings, list):
            blockers.append(f"{label}.fixture_bindings must be an array")
            fixture_bindings = []
        for fixture_index, binding in enumerate(fixture_bindings, 1):
            binding_label = f"{label}.fixture_bindings[{fixture_index}]"
            if not isinstance(binding, dict):
                blockers.append(f"{binding_label} must be an object")
                continue
            evaluation_index = binding.get("evaluation_index")
            if not isinstance(evaluation_index, int) or evaluation_index < 1:
                blockers.append(f"{binding_label}.evaluation_index is invalid")
            copy_value = str(binding.get("copy", "")).strip()
            copy_path = (root / copy_value).resolve() if copy_value else None
            if copy_path is None:
                blockers.append(f"{binding_label}.copy is required")
            else:
                try:
                    copy_path.relative_to(root)
                except ValueError:
                    blockers.append(f"{binding_label}.copy escapes the workspace")
                if not copy_path.exists():
                    blockers.append(f"{binding_label}.copy does not exist")
                elif _path_digest(copy_path) != str(
                    binding.get("copy_sha256", "")
                ).lower():
                    # Fixture copies are reviewer-editable hidden evaluator
                    # drafts. The source fixture remains immutable below;
                    # the changed copy is reported, then normal evidence
                    # auditing verifies its new hash and command binding.
                    edited_fixture_cases.append(name)
            source_value = str(binding.get("source", "")).strip()
            source_path = Path(source_value).resolve() if source_value else None
            if source_path is None or not source_path.exists():
                blockers.append(f"{binding_label}.source does not exist")
            elif _path_digest(source_path) != str(
                binding.get("source_sha256", "")
            ).lower():
                blockers.append(f"{binding_label}.source_sha256 does not match")

        if offset < len(editable_entries):
            editable_entry = editable_entries[offset]
            if not isinstance(editable_entry, dict):
                blockers.append(f"editable plan entry {offset + 1} must be an object")
            else:
                expected_evidence = str(manifest_entry.get("evidence", "")).replace("/", os.sep)
                immutable_values = {
                    "case": str(case_path) if case_path is not None else case_value,
                    "review_packet": str(packet_path) if packet_path is not None else packet_value,
                    "output": str(manifest_entry.get("output", "")),
                    evidence_key: expected_evidence,
                }
                if baseline_relative_value:
                    immutable_values["baseline_evidence"] = baseline_relative_value.replace(
                        "/", os.sep
                    )
                for field, expected in immutable_values.items():
                    actual = str(editable_entry.get(field, ""))
                    if field in {evidence_key, "baseline_evidence"}:
                        actual = actual.replace("/", os.sep)
                    if actual != expected:
                        blockers.append(
                            f"editable plan entry {offset + 1}.{field} changed its workspace binding"
                        )

        if offset < len(source_entries) and isinstance(source_entries[offset], dict):
            source_entry = source_entries[offset]
            raw_source_case = str(
                source_entry.get("case", source_entry.get("path", ""))
            ).strip()
            source_case_candidate = Path(raw_source_case)
            expected_source_case = (
                source_case_candidate
                if source_case_candidate.is_absolute()
                else source_plan.parent / source_case_candidate
            ).resolve() if source_plan is not None and raw_source_case else None
            if case_path is not None and expected_source_case != case_path:
                blockers.append(f"{label}.case does not match the source plan entry")
            source_packet_value = str(source_entry.get("review_packet", "")).strip()
            source_packet_candidate = Path(source_packet_value)
            expected_source_packet = (
                source_packet_candidate
                if source_packet_candidate.is_absolute()
                else source_plan.parent / source_packet_candidate
            ).resolve() if source_plan is not None and source_packet_value else None
            if packet_path is not None and expected_source_packet != packet_path:
                blockers.append(f"{label}.review_packet does not match the source plan entry")
            if str(source_entry.get("output", f"{name}.json")) != str(
                manifest_entry.get("output", "")
            ):
                blockers.append(f"{label}.output does not match the source plan entry")
            source_evidence_plan_value = str(source_entry.get(evidence_key, "")).strip()
            source_evidence_plan_candidate = Path(source_evidence_plan_value)
            expected_source_evidence = (
                source_evidence_plan_candidate
                if source_evidence_plan_candidate.is_absolute()
                else source_plan.parent / source_evidence_plan_candidate
            ).resolve() if source_plan is not None and source_evidence_plan_value else None
            recorded_source_evidence = manifest_entry.get("source_evidence")
            recorded_source_path = (
                Path(str(recorded_source_evidence)).resolve()
                if recorded_source_evidence is not None
                else None
            )
            if expected_source_evidence is not None and expected_source_evidence.is_file():
                if review_mode == "evidence-blind":
                    if recorded_source_path is not None:
                        blockers.append(
                            f"{label}.source_evidence must stay hidden in an evidence-blind workspace"
                        )
                elif recorded_source_path != expected_source_evidence:
                    blockers.append(
                        f"{label}.source_evidence does not match the source plan entry"
                    )
            elif recorded_source_path is not None:
                blockers.append(
                    f"{label}.source_evidence was not present in the source plan"
                )

            source_baseline_plan_value = str(
                source_entry.get("baseline_evidence", "")
            ).strip()
            source_baseline_plan_candidate = Path(source_baseline_plan_value)
            expected_source_baseline = (
                (
                    source_baseline_plan_candidate
                    if source_baseline_plan_candidate.is_absolute()
                    else source_plan.parent / source_baseline_plan_candidate
                ).resolve()
                if source_plan is not None and source_baseline_plan_value
                else None
            )
            recorded_source_baseline = manifest_entry.get(
                "source_baseline_evidence"
            )
            recorded_source_baseline_path = (
                Path(str(recorded_source_baseline)).resolve()
                if recorded_source_baseline is not None
                else None
            )
            if (
                expected_source_baseline is not None
                and expected_source_baseline.is_file()
            ):
                if review_mode == "evidence-blind":
                    if recorded_source_baseline_path is not None:
                        blockers.append(
                            f"{label}.source_baseline_evidence must stay hidden in an evidence-blind workspace"
                        )
                elif recorded_source_baseline_path != expected_source_baseline:
                    blockers.append(
                        f"{label}.source_baseline_evidence does not match the source plan entry"
                    )
            elif recorded_source_baseline_path is not None:
                blockers.append(
                    f"{label}.source_baseline_evidence was not present in the source plan"
                )

        source_evidence_value = manifest_entry.get("source_evidence")
        source_evidence_digest = manifest_entry.get("source_evidence_sha256")
        if source_evidence_value is not None:
            source_evidence = Path(str(source_evidence_value))
            if not source_evidence.is_absolute() or not source_evidence.is_file():
                blockers.append(f"{label}.source_evidence is missing")
            elif _path_digest(source_evidence) != str(source_evidence_digest).lower():
                blockers.append(f"{label}.source_evidence_sha256 does not match")
        elif source_evidence_digest is not None:
            blockers.append(f"{label}.source_evidence_sha256 requires source_evidence")

        source_baseline_value = manifest_entry.get("source_baseline_evidence")
        source_baseline_digest = manifest_entry.get(
            "source_baseline_evidence_sha256"
        )
        if source_baseline_value is not None:
            source_baseline = Path(str(source_baseline_value))
            if not source_baseline.is_absolute() or not source_baseline.is_file():
                blockers.append(f"{label}.source_baseline_evidence is missing")
            elif _path_digest(source_baseline) != str(source_baseline_digest).lower():
                blockers.append(
                    f"{label}.source_baseline_evidence_sha256 does not match"
                )
        elif source_baseline_digest is not None:
            blockers.append(
                f"{label}.source_baseline_evidence_sha256 requires source_baseline_evidence"
            )

    guide_value = str(manifest.get("guide", "")).strip()
    guide_path = (root / guide_value).resolve() if guide_value else None
    if guide_path is None or not guide_path.is_file():
        blockers.append("workspace review guide is missing")
    else:
        try:
            guide_path.relative_to(root)
        except ValueError:
            blockers.append("workspace review guide escapes the workspace")
        if guide_value.replace("\\", "/") != "REVIEW.md":
            blockers.append("workspace review guide path must be REVIEW.md")
        if _path_digest(guide_path) != str(manifest.get("guide_sha256", "")).lower():
            blockers.append("workspace review guide hash does not match")

    plan_audit: dict[str, Any] | None = None
    if editable_plan is not None and editable_plan.is_file():
        try:
            plan_audit = audit_review_plan(
                normalized,
                editable_plan,
                allow_incomplete_candidate=navigation_only_incomplete,
            )
        except ConfigError as exc:
            blockers.append(f"editable review plan audit failed: {exc}")
    integrity_passed = not blockers
    actual_navigation_only = any(
        isinstance(item, dict) and item.get("navigation_only_incomplete") is True
        for item in manifest_entries
    )
    if "navigation_only_incomplete" in manifest and navigation_only_incomplete != actual_navigation_only:
        blockers.append("workspace.navigation_only_incomplete does not match entries")
    if navigation_only_incomplete and any(
        isinstance(item, dict)
        and item.get("navigation_only_incomplete") is not True
        and item.get("packet_audit_passed") is not True
        for item in manifest_entries
    ):
        blockers.append("navigation-only workspace contains an entry without valid strict audit")
    integrity_passed = not blockers
    complete = bool(integrity_passed and plan_audit and plan_audit.get("complete") is True)
    result = {
        "protocol": REVIEW_WORKSPACE_AUDIT_PROTOCOL,
        "workspace": str(root),
        "kind": normalized,
        "review_mode": review_mode,
        "evidence_blind": review_mode == "evidence-blind",
        "navigation_only_incomplete": navigation_only_incomplete,
        "cases": len(manifest_entries),
        "integrity_passed": integrity_passed,
        "complete": complete,
        "ready_cases": plan_audit.get("ready_cases", 0) if plan_audit else 0,
        "blocked_cases": plan_audit.get("blocked_cases", len(manifest_entries)) if plan_audit else len(manifest_entries),
        "edited_evidence_cases": edited_evidence_cases,
        "edited_baseline_evidence_cases": sorted(
            set(edited_baseline_evidence_cases)
        ),
        "edited_fixture_cases": sorted(set(edited_fixture_cases)),
        "blockers": list(dict.fromkeys(blockers)),
        "review_blockers": (
            [
                f"{item.get('name', '')}: {reason}"
                for item in plan_audit.get("case_results", [])
                for reason in item.get("blockers", [])
            ]
            if plan_audit
            else []
        ),
        "mutated": False,
    }
    if require_complete and not complete:
        reasons = [*result["blockers"], *result["review_blockers"]]
        raise ConfigError(
            "Review workspace is incomplete: " + "; ".join(reasons[:12])
        )
    return result


def write_static_ground_truth_draft(
    kind: str,
    packet_path: str | Path,
    output_path: str | Path,
) -> Path:
    """Write an explicitly unverified truth draft from an inspect packet.

    This is a reviewer convenience only.  It copies bounded static candidates
    into the normal ground-truth shape, but leaves human-only fields empty and
    marks every populated claim as a static candidate.  The corpus audit
    rejects the marker until an independent reviewer replaces the candidate
    evidence with manually confirmed truth.
    """

    normalized = _corpus_kind(kind)
    if normalized != "understanding":
        raise ConfigError("Static ground-truth drafts are only supported for understanding cases")
    packet_file = Path(packet_path).resolve()
    output = Path(output_path).resolve()
    try:
        packet = json.loads(packet_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load review packet {packet_file}: {exc}") from exc
    if not isinstance(packet, dict):
        raise ConfigError("Review packet must be a JSON object")
    if packet.get("protocol") != "myagent-benchmark-review-packet-v1":
        raise ConfigError("Unsupported benchmark review packet protocol")
    if str(packet.get("kind", "")).strip().lower() != normalized:
        raise ConfigError("Review packet kind does not match understanding")
    graph_value = packet.get("static_task_graph")
    if not isinstance(graph_value, dict) or graph_value.get("static_candidate") is not True:
        raise ConfigError("Review packet does not contain a static candidate graph")
    if output.exists() or output.with_suffix(output.suffix + ".tmp").exists():
        raise ConfigError(f"Ground-truth draft already exists: {output}")
    repository = Path(str(packet.get("repository", "")).strip()).resolve()
    if not str(packet.get("repository", "")).strip():
        raise ConfigError("Review packet repository is required")
    try:
        output.relative_to(repository)
    except ValueError:
        pass
    else:
        raise ConfigError("Ground-truth draft must be outside the benchmark repository")

    graph = graph_value
    forward = [item for item in graph.get("forward_relationships", []) if isinstance(item, dict)]
    upstream = [item for item in graph.get("upstream_relationships", []) if isinstance(item, dict)]
    all_edges = _merge_records(forward, upstream)

    def edge(edge: Mapping[str, Any]) -> dict[str, Any]:
        return _review_edge_reference(edge)

    symbols: list[str] = []
    for value in graph.get("initial_anchors", []):
        name = str(value).strip()
        if name and name not in symbols:
            symbols.append(name)
    for node in graph.get("semantic_nodes", []):
        if not isinstance(node, dict):
            continue
        name = str(node.get("qualified_name", "")).strip()
        if name and name not in symbols:
            symbols.append(name)
    for item in all_edges:
        for key in ("src_symbol", "dst_symbol"):
            name = str(item.get(key, "")).strip()
            if name and name not in symbols:
                symbols.append(name)

    relationship_candidates = [edge(item) for item in all_edges]
    # Keep candidate relationship previews available to a human reviewer, but
    # separate them from the normal truth fields.  These records are bounded
    # navigation hints from the packet and must never be scored as ground truth.
    candidate_navigation_evidence: list[dict[str, Any]] = []
    for value in graph.get("candidate_relationship_previews", []):
        if not isinstance(value, Mapping):
            continue
        preview = dict(value)
        preview["candidate_only"] = True
        candidate_navigation_evidence.append(preview)
    execution_types = {
        "CALLS", "API_CALLS", "ROUTES_TO", "ASYNC_CALLS", "PUBLISHES", "CONSUMES",
    }
    state_types = {"READS_STATE", "WRITES_STATE"}
    forward_candidates = [edge(item) for item in forward if str(item.get("edge_type", "")).upper() in execution_types]
    upstream_candidates = [edge(item) for item in upstream if str(item.get("edge_type", "")).upper() in execution_types]
    state_candidates = [edge(item) for item in all_edges if str(item.get("edge_type", "")).upper() in state_types]
    tests = []
    for value in graph.get("candidate_tests", []):
        test_path = str(value).strip()
        if test_path and test_path not in tests:
            tests.append(test_path)

    candidate_fields = {
        "symbols": bool(symbols),
        "relationships": bool(relationship_candidates),
        "forward_execution_paths": bool(forward_candidates),
        "upstream_callers": bool(upstream_candidates),
        "state_flow": bool(state_candidates),
        "tests": bool(tests),
    }
    draft: dict[str, Any] = {
        "human_verified": False,
        "static_candidate_only": True,
        "task_analysis_review_protocol": "myagent-task-analysis-review-v1",
        "task_analysis_review": _task_analysis_ground_truth_template(
            packet.get("task_analysis", {})
            if isinstance(packet.get("task_analysis"), Mapping)
            else {}
        ),
        "review_checklist_protocol": "myagent-review-checklist-v1",
        "static_candidate_source": {
            "protocol": "myagent-benchmark-static-ground-truth-draft-v1",
            "packet": str(packet_file),
            "case": str(packet.get("case", "")).strip(),
            "base_ref": str(packet.get("base_ref", "")).strip().lower(),
            "derivation_version": graph.get("derivation_version"),
        },
        "candidate_fields": candidate_fields,
        "candidate_navigation_evidence": candidate_navigation_evidence,
        "review_checklist": [
            {
                "id": duty,
                "status": "pending",
                "evidence": [],
                "note": "",
            }
            for duty, _description, _fields in _REVIEW_CHECKLIST_DUTIES
        ],
        "human_evidence_manifest": {
            "protocol": "myagent-human-evidence-manifest-v1",
            "entries": [],
        },
        "symbols": symbols,
        "relationships": relationship_candidates,
        "forward_execution_paths": forward_candidates,
        "upstream_callers": upstream_candidates,
        # Critical relationships, root causes, cross-layer chains, and
        # readbacks require a human to select and prove them explicitly.
        "critical_relationships": [],
        "state_flow": state_candidates,
        "tests": tests,
        "root_cause_ids": [],
        "cross_layer_paths": [],
        "behavioral_readbacks": [],
    }
    _write_json(draft, output, exclusive=True)
    return output


def write_static_ground_truth_draft_batch(
    kind: str,
    packet_directory: str | Path,
    output_directory: str | Path,
    *,
    additional_packet_directories: Sequence[str | Path] = (),
) -> list[Path]:
    """Create candidate-only ground-truth drafts for every audited packet.

    The batch operation is deliberately conservative: it requires an empty
    destination, audits every packet before writing, and removes all outputs
    if any packet or draft fails. It never marks a draft human verified.
    """

    normalized = _corpus_kind(kind)
    if normalized != "understanding":
        raise ConfigError("Batch static ground-truth drafts support understanding only")
    sources = [Path(packet_directory).resolve()]
    sources.extend(Path(value).resolve() for value in additional_packet_directories)
    output = Path(output_directory).resolve()
    for source in sources:
        if not source.is_dir():
            raise ConfigError(f"Review packet directory does not exist: {source}")
    packet_paths = sorted(
        (packet_path for source in sources for packet_path in source.glob("*.json")),
        key=lambda item: (item.name.casefold(), str(item).casefold()),
    )
    if not packet_paths:
        locations = ", ".join(str(source) for source in sources)
        raise ConfigError(f"Review packet directories contain no JSON packets: {locations}")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ConfigError(f"Ground-truth draft output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    destinations = [output / path.name for path in packet_paths]
    destination_names = [path.name.casefold() for path in destinations]
    if len(set(destination_names)) != len(destination_names):
        raise ConfigError("Ground-truth draft packet filenames are duplicated")
    created: list[Path] = []
    try:
        for packet_path, destination in zip(packet_paths, destinations):
            packet_audit = audit_review_packet(packet_path)
            if not packet_audit["passed"]:
                raise ConfigError(
                    f"Review packet failed evidence audit: {packet_path}: "
                    + "; ".join(packet_audit["blockers"][:8])
                )
            write_static_ground_truth_draft(normalized, packet_path, destination)
            created.append(destination)
    except Exception:
        for destination in created:
            try:
                destination.unlink()
            except OSError:
                pass
        try:
            if output.exists() and not any(output.iterdir()):
                output.rmdir()
        except OSError:
            pass
        raise
    return created


def _empty_static_task_graph(base_ref: str) -> dict[str, Any]:
    """Return a fail-closed graph payload for invalid or unavailable cases."""

    return {
        "static_candidate": True,
        "human_ground_truth_required": True,
        "ground_truth_written": False,
        "base_ref": base_ref,
        "derivation_version": CODE_INDEX_DERIVATION_VERSION,
        "baseline_materialization": {
            "method": None,
            "fallback_reason": "",
        },
        "anchor_text": "",
        "initial_anchors": [],
        "anchor_probes": [],
        "demoted_anchors": [],
        "semantic_navigation_candidates": [],
        "candidate_relationship_previews": [],
        "forward_relationships": [],
        "upstream_relationships": [],
        "forward_page_count": 0,
        "upstream_page_count": 0,
        "forward_page_boundaries": [],
        "upstream_page_boundaries": [],
        "semantic_nodes": [],
        "file_nodes": [],
        "index_diagnostics": [],
        "index_coverage": {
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
            "refreshed_at": "",
        },
        "candidate_tests": [],
        "ambiguous_anchors": [],
        "ambiguous_endpoints": [],
        "unresolved_endpoints": [],
        "truncated": False,
        "forward_truncated": False,
        "upstream_truncated": False,
        "affected_tests_truncated": False,
        "truncation_sources": [],
        "object_completeness": {
            "checked": False,
            "complete": False,
            "missing_object_count": None,
            "missing_object_sample": [],
        },
        "next_actions": [],
        "errors": [],
    }


def _derive_static_task_graph(
    *,
    repository: Path,
    base_ref: str,
    task: str,
    query: str,
    changed_files: Sequence[str],
    git: str,
    env: Mapping[str, str],
    max_index_files: int | None = None,
    index_checkpoint_directory: Path | None = None,
    temporary_directory: Path | None = None,
    snapshot_id: str | None = None,
) -> dict[str, Any]:
    """Index a pinned baseline in a disposable detached worktree.

    This helper is intentionally isolated from corpus truth. It reads only the
    baseline tree and emits candidates with explicit provenance; no result is
    copied into ``ground_truth`` or review flags.
    """

    graph = _empty_static_task_graph(base_ref)
    anchor_text = "\n".join(item for item in (task, query) if item.strip())
    graph["anchor_text"] = anchor_text
    if not anchor_text:
        graph["errors"].append("case has no task or query text for static anchor discovery")
        return graph

    def run_git(*arguments: str) -> tuple[int, str, str]:
        try:
            completed = subprocess.run(
                [git, "-C", str(repository), *arguments],
                cwd=repository,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=GIT_OBJECT_COMPLETENESS_TIMEOUT_SECONDS,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return 1, "", str(exc)
        return (
            completed.returncode,
            completed.stdout.decode("utf-8", errors="replace"),
            completed.stderr.decode("utf-8", errors="replace").strip(),
        )

    # Large Windows repositories can leave a parser/file handle briefly open
    # while the final packet is already complete.  Do not turn that cleanup
    # race into a failed read-only review; TemporaryDirectory will retry and
    # leave only the locked disposable files when the OS still refuses removal.
    with tempfile.TemporaryDirectory(
        prefix="myagent-benchmark-review-",
        dir=str(temporary_directory) if temporary_directory is not None else None,
        ignore_cleanup_errors=True,
    ) as temporary_name:
        worktree = Path(temporary_name) / "baseline"
        created_git_worktree = False
        # A blobless/partial clone can make ``git worktree add`` silently
        # fetch missing objects. Review packets must remain offline and
        # read-only, so detect incompleteness before invoking worktree APIs.
        missing_code, missing_output, missing_error = run_git(
            "rev-list", "--objects", "--missing=print", base_ref
        )
        if missing_code != 0:
            graph["object_completeness"] = {
                "checked": False,
                "complete": False,
                "missing_object_count": None,
                "missing_object_sample": [],
            }
            graph["errors"].append(
                "unable to inspect baseline object completeness"
                + (f": {missing_error}" if missing_error else "")
            )
            graph["next_actions"].append(
                {
                    "action": "diagnose_git_objects",
                    "reason": "Run the bounded object-completeness check again after restoring the full clone.",
                    "command": f'git -C "{repository}" rev-list --objects --missing=print {base_ref}',
                }
            )
            return graph
        missing_objects = [
            line.strip()
            for line in missing_output.splitlines()
            if line.strip().startswith("?")
        ]
        if missing_objects:
            graph["object_completeness"] = {
                "checked": True,
                "complete": False,
                "missing_object_count": len(missing_objects),
                "missing_object_sample": missing_objects[:20],
            }
            graph["errors"].append(
                "baseline Git tree is incomplete; refusing worktree creation to avoid remote fetch "
                f"({len(missing_objects)} missing object(s))"
            )
            graph["next_actions"].append(
                {
                    "action": "restore_complete_git_objects",
                    "reason": "Recapture or restore a complete pinned clone before static graph inspection; review must remain offline and fail closed.",
                    "command": f'git -C "{repository}" rev-list --objects --missing=print {base_ref}',
                }
            )
            return graph
        graph["object_completeness"] = {
            "checked": True,
            "complete": True,
            "missing_object_count": 0,
            "missing_object_sample": [],
        }
        code, _output, error = run_git("worktree", "add", "--detach", str(worktree), base_ref)
        if code == 0:
            created_git_worktree = True
            graph["baseline_materialization"] = {
                "method": "git-worktree",
                "fallback_reason": "",
            }
        else:
            # Some managed Windows profiles allow read access to a repository
            # but deny writes below ``.git/worktrees``.  A review packet only
            # needs the pinned tree, so materialize the exact commit through
            # ``git archive`` instead of failing the entire static graph.  The
            # archive path is deliberately regular-files-only and never writes
            # back into the source repository.
            archive_error = _extract_git_archive_baseline(
                git=git,
                repository=repository,
                base_ref=base_ref,
                destination=worktree,
                env=env,
            )
            if archive_error is not None:
                graph["errors"].append(
                    "unable to create temporary baseline worktree"
                    + (f": {error}" if error else "")
                )
                graph["errors"].append(
                    "unable to materialize baseline with git archive"
                    + (f": {archive_error}" if archive_error else "")
                )
                return graph
            graph["baseline_materialization"] = {
                "method": "git-archive",
                "fallback_reason": error or "git worktree creation failed",
            }
        index: CodeIndex | None = None
        try:
            external_index_root = (
                Path(index_checkpoint_directory).resolve()
                if index_checkpoint_directory is not None
                else None
            )
            if external_index_root is not None:
                try:
                    external_index_root.relative_to(repository)
                except ValueError:
                    pass
                else:
                    graph["errors"].append(
                        "index checkpoint directory must be outside the benchmark repository"
                    )
                    return graph
                external_index_root.mkdir(parents=True, exist_ok=True)
            database = (
                external_index_root / "index.sqlite"
                if external_index_root is not None
                else worktree / ".myagent-review-index" / "index.sqlite"
            )
            database.parent.mkdir(parents=True, exist_ok=True)
            workspace = Workspace(worktree)
            index = CodeIndex(
                database,
                workspace,
                max_file_bytes=BENCHMARK_INDEX_MAX_FILE_BYTES,
                tree_sitter_cache=(
                    external_index_root / "tree-sitter"
                    if external_index_root is not None
                    else Path(temporary_name) / "tree-sitter"
                ),
                allow_external_storage=external_index_root is not None,
            )
            priority_paths: list[str] = []
            priority_candidates = [str(path) for path in changed_files]
            priority_candidates.extend(
                token.replace("\\", "/").strip("./")
                for token in re.findall(
                    r"[A-Za-z0-9_./\\-]+\.[A-Za-z0-9]+", anchor_text
                )
            )
            for candidate in priority_candidates:
                normalized_path = candidate.replace("\\", "/").strip("/")
                if not normalized_path or normalized_path in priority_paths:
                    continue
                if not index.is_indexable_source_path(normalized_path):
                    continue
                try:
                    resolved_path = workspace.resolve(normalized_path)[1]
                except (OSError, PolicyError):
                    continue
                if resolved_path.is_file():
                    priority_paths.append(normalized_path)
            refresh = index.refresh(
                max_files=max_index_files,
                priority_paths=priority_paths,
                checkpoint_path=(
                    external_index_root / "index-checkpoint.json"
                    if external_index_root is not None
                    else None
                ),
                snapshot_id=(str(snapshot_id or base_ref) if external_index_root is not None else None),
            )
            graph["index_refresh"] = refresh
            graph["index_coverage"] = dict(
                refresh.get("coverage", index.index_coverage())
            )
            if graph["index_coverage"].get("complete") is not True:
                graph["errors"].append(
                    "code index coverage is incomplete; static graph cannot be treated as complete"
                )
            anchors = index.discover_task_anchors(
                anchor_text,
                limit=12,
                navigation_query=query,
                preferred_paths=changed_files,
            )
            graph["initial_anchors"] = list(anchors.get("anchors", []))
            graph["anchor_probes"] = list(anchors.get("probes", []))
            graph["demoted_anchors"] = list(anchors.get("demoted_anchors", []))
            graph["semantic_navigation_candidates"] = list(
                anchors.get("semantic_candidates", [])
            )
            # A provenance diff often identifies the right file while the
            # issue prose contains no exact symbol name. Keep the file node
            # as the only formal anchor, but expose a very small, ranked set
            # of definitions from each changed file as navigation evidence.
            # These records are candidate-only and cannot expand the
            # authoritative task slice or ground truth.
            changed_file_candidates: list[dict[str, Any]] = []
            candidate_names = {
                str(item.get("qualified_name", "")).strip()
                for item in graph["semantic_navigation_candidates"]
                if isinstance(item, dict)
                and str(item.get("qualified_name", "")).strip()
            }
            candidate_kinds = {"class", "interface", "function", "method", "test"}
            stopwords = {
                "an", "and", "are", "can", "cause", "compare", "determine",
                "fix", "for", "from", "identify", "in", "investigate", "issue",
                "map", "of", "on", "path", "regression", "the", "then", "to",
                "trace", "with",
            }
            ignored_terms = stopwords | {
                "src", "test", "tests", "crates", workspace.root.name.casefold()
            }
            ignored_terms.update(
                match.casefold()
                for match in re.findall(
                    r"\b([A-Za-z][A-Za-z0-9_-]*)\s+issue\s*#\d+", anchor_text, re.I
                )
            )

            def lexical_parts(value: str) -> set[str]:
                raw = str(value).replace("-", "_")
                parts = re.findall(r"[A-Za-z][A-Za-z0-9_]{2,}", raw)
                result: set[str] = set()
                for part in parts:
                    normalized = part.casefold()
                    if normalized in stopwords:
                        continue
                    result.add(normalized)
                    for fragment in re.findall(
                        r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", part
                    ):
                        fragment = fragment.casefold()
                        if len(fragment) >= 3 and fragment not in stopwords:
                            result.add(fragment)
                return result

            query_terms = {
                term for term in lexical_parts(anchor_text) if term not in ignored_terms
            }
            for changed_file in changed_files:
                normalized_file = str(changed_file).replace("\\", "/").strip()
                if not normalized_file:
                    continue
                rows = index.find_symbols_in_file(normalized_file, limit=200)
                ranked: list[tuple[int, int, str, dict[str, Any]]] = []
                for row in rows:
                    kind = str(row.get("kind", "")).strip().lower()
                    qualified = str(row.get("qualified_name", "")).strip()
                    if kind not in candidate_kinds or not qualified:
                        continue
                    if qualified in candidate_names:
                        continue
                    name = str(row.get("name", "")).strip()
                    if name.casefold() in {
                        "if", "for", "while", "switch", "return", "else", "do"
                    }:
                        continue
                    symbol_terms = lexical_parts(name)
                    path_terms = lexical_parts(normalized_file)
                    matched = sorted(query_terms & (symbol_terms | path_terms))
                    score = len(matched) * 20
                    score += len(query_terms & symbol_terms) * 12
                    score += 3 if kind in {"function", "method"} else 1
                    if kind == "test" and any(
                        term in query_terms
                        for term in {"test", "tests", "regression", "coverage"}
                    ):
                        score += 10
                    ranked.append(
                        (
                            score,
                            len(matched),
                            qualified,
                            {
                                "qualified_name": qualified,
                                "name": name,
                                "kind": kind,
                                "file_path": normalized_file,
                                "file_hash": str(row.get("file_hash", "")).strip().lower(),
                                "start_line": int(row.get("start_line", 0) or 0),
                                "matched_terms": matched,
                                "exact_terms": sorted(query_terms & symbol_terms),
                                "candidate_only": True,
                                "source": "provenance_changed_file_symbol",
                            },
                        )
                    )
                ranked.sort(key=lambda item: (-item[0], -item[1], item[2]))
                # Keep lexical matches first. If the issue is entirely prose,
                # retain at most two bounded definitions as a starting point.
                selected = [item for item in ranked if item[1] > 0][:4]
                if not selected:
                    selected = ranked[:2]
                for _score, _matched_count, _qualified, candidate in selected:
                    if candidate["qualified_name"] in candidate_names:
                        continue
                    candidate_names.add(candidate["qualified_name"])
                    changed_file_candidates.append(candidate)
                    if len(changed_file_candidates) >= 12:
                        break
                if len(changed_file_candidates) >= 12:
                    break
            graph["semantic_navigation_candidates"].extend(changed_file_candidates)
            # A file anchor is useful navigation context but has no outgoing
            # graph edges of its own.  Give the reviewer a bounded preview for
            # semantic candidates without promoting them into the authoritative
            # task slice, implementation scope, or ground truth.
            candidate_previews: list[dict[str, Any]] = []

            def direct_candidate_edges(
                values: object, qualified_name: str
            ) -> list[dict[str, Any]]:
                if not isinstance(values, list):
                    return []
                leaf = qualified_name.rsplit(".", 1)[-1]
                result: list[dict[str, Any]] = []
                for value in values:
                    if not isinstance(value, dict):
                        continue
                    source = str(value.get("src_symbol", ""))
                    target = str(value.get("dst_symbol", ""))
                    touches = (
                        source == qualified_name
                        or target == qualified_name
                        or (target == leaf and "." not in target)
                        or (source == leaf and "." not in source)
                    )
                    if touches:
                        result.append(dict(value))
                return result

            preview_candidates: list[dict[str, Any]] = []
            # Reserve half of the bounded preview budget for provenance
            # symbols so file-local evidence is not hidden behind unrelated
            # natural-language matches.
            for candidate in graph["semantic_navigation_candidates"]:
                if (
                    isinstance(candidate, dict)
                    and candidate.get("source") == "provenance_changed_file_symbol"
                ):
                    preview_candidates.append(candidate)
                    if len(preview_candidates) >= 4:
                        break
            for candidate in graph["semantic_navigation_candidates"]:
                if len(preview_candidates) >= 8:
                    break
                if not isinstance(candidate, dict):
                    continue
                qualified = str(candidate.get("qualified_name", "")).strip()
                if qualified and all(
                    str(item.get("qualified_name", "")).strip() != qualified
                    for item in preview_candidates
                ):
                    preview_candidates.append(candidate)
            for candidate in preview_candidates:
                if not isinstance(candidate, dict):
                    continue
                qualified = str(candidate.get("qualified_name", "")).strip()
                if not qualified:
                    continue
                forward_preview = index.task_slice_pages(
                    [qualified],
                    max_depth=1,
                    max_edges=80,
                    direction="outgoing",
                    follow_runtime_flows=True,
                    max_pages=1,
                )
                upstream_preview = index.task_slice_pages(
                    [qualified],
                    max_depth=1,
                    max_edges=80,
                    direction="incoming",
                    max_pages=1,
                )
                candidate_previews.append(
                    {
                        "candidate_only": True,
                        "qualified_name": qualified,
                        "file_path": str(candidate.get("file_path", "")),
                        "start_line": int(candidate.get("start_line", 0) or 0),
                        "forward_relationships": direct_candidate_edges(
                            forward_preview.get("relationships", []), qualified
                        ),
                        "upstream_relationships": direct_candidate_edges(
                            upstream_preview.get("relationships", []), qualified
                        ),
                        "ambiguous_endpoints": list(
                            forward_preview.get("ambiguous_endpoints", [])
                        )
                        + list(
                            upstream_preview.get("ambiguous_endpoints", [])
                        ),
                        "unresolved_endpoints": list(
                            forward_preview.get("unresolved_endpoints", [])
                        )
                        + list(
                            upstream_preview.get("unresolved_endpoints", [])
                        ),
                        "truncated": bool(
                            forward_preview.get("truncated")
                            or upstream_preview.get("truncated")
                        ),
                    }
                )
            graph["candidate_relationship_previews"] = candidate_previews
            # Issue prose often names behavior rather than an exact symbol.
            # When that leaves no deterministic anchor, use only files changed
            # by the pinned provenance commit as navigation candidates.  This
            # keeps review guidance useful without promoting every definition
            # in those files into the task graph or treating the diff as truth.
            if not graph["initial_anchors"] and changed_files:
                changed_file_anchors: list[str] = []
                for changed_file in changed_files:
                    normalized_file = str(changed_file).replace("\\", "/").strip()
                    if not normalized_file:
                        continue
                    matches = index.find_symbols(
                        f"file:{normalized_file}", limit=4
                    )
                    file_matches = [
                        item
                        for item in matches
                        if str(item.get("kind", "")) == "file"
                        and str(item.get("qualified_name", "")).strip()
                    ]
                    if not file_matches:
                        continue
                    qualified = str(file_matches[0]["qualified_name"]).strip()
                    if qualified not in changed_file_anchors:
                        changed_file_anchors.append(qualified)
                        graph["anchor_probes"].append(
                            {
                                "query": normalized_file,
                                "candidates": [qualified],
                                "selected": [qualified],
                                "source": "provenance_changed_file",
                            }
                        )
                    if len(changed_file_anchors) >= 12:
                        break
                graph["initial_anchors"] = changed_file_anchors
            graph["ambiguous_anchors"] = [
                probe
                for probe in anchors.get("probes", [])
                if isinstance(probe, dict) and probe.get("ambiguous")
            ]
            forward = index.task_slice_pages(
                graph["initial_anchors"],
                direction="outgoing",
                follow_runtime_flows=True,
                max_pages=4,
            )
            upstream = index.task_slice_pages(
                graph["initial_anchors"],
                direction="incoming",
                max_pages=4,
            )
            graph["forward_relationships"] = list(forward.get("relationships", []))
            graph["upstream_relationships"] = list(upstream.get("relationships", []))
            graph["forward_page_count"] = int(forward.get("page_count", 1))
            graph["upstream_page_count"] = int(upstream.get("page_count", 1))
            graph["forward_page_boundaries"] = list(
                forward.get("page_boundaries", [])
            )
            graph["upstream_page_boundaries"] = list(
                upstream.get("page_boundaries", [])
            )
            graph["semantic_nodes"] = _merge_static_nodes(
                forward.get("symbols", []), upstream.get("symbols", [])
            )
            graph["file_nodes"] = sorted(
                {
                    str(item)
                    for slice_result in (forward, upstream)
                    for item in slice_result.get("files", [])
                    if str(item).strip()
                }
            )
            baseline_root = worktree.resolve()

            def baseline_file_exists(relative: str) -> bool:
                candidate = Path(str(relative).replace("\\", "/"))
                if candidate.is_absolute():
                    return False
                resolved = (worktree / candidate).resolve(strict=False)
                try:
                    resolved.relative_to(baseline_root)
                except ValueError:
                    return False
                return resolved.is_file()

            # A path named directly by the task is useful reviewer context
            # even when the baseline parser found no symbol in that file.
            baseline_paths = {
                str(path).replace("\\", "/").strip()
                for path in changed_files
                if str(path).strip()
                and baseline_file_exists(str(path))
            }
            for token in re.findall(r"[A-Za-z0-9_./\\-]+", anchor_text):
                normalized = token.replace("\\", "/").strip("./")
                if normalized and baseline_file_exists(normalized):
                    baseline_paths.add(normalized)
            graph["file_nodes"] = sorted(
                set(graph["file_nodes"]) | baseline_paths
            )
            affected = index.affected_tests(
                changed_symbols=graph["initial_anchors"],
                changed_paths=changed_files,
            )
            graph["candidate_tests"] = list(affected.get("tests", []))
            graph["ambiguous_endpoints"] = _merge_records(
                forward.get("ambiguous_endpoints", []),
                upstream.get("ambiguous_endpoints", []),
                affected.get("ambiguous_endpoints", []),
            )
            graph["unresolved_endpoints"] = _merge_records(
                forward.get("unresolved_endpoints", []),
                upstream.get("unresolved_endpoints", []),
                affected.get("unresolved_endpoints", []),
            )
            diagnostic_paths = sorted(
                {
                    *{
                        str(path).replace("\\", "/").strip()
                        for path in graph.get("file_nodes", [])
                        if str(path).strip()
                    },
                    *{
                        str(path).replace("\\", "/").strip()
                        for path in changed_files
                        if str(path).strip()
                    },
                    *{
                        str(path).replace("\\", "/").strip()
                        for path in affected.get("tests", [])
                        if str(path).strip()
                    },
                }
            )
            diagnostics = index.index_diagnostics(diagnostic_paths)
            graph["index_diagnostics"] = diagnostics
            if diagnostics:
                graph["errors"].append(
                    "code index diagnostics prevent complete static graph derivation: "
                    + "; ".join(
                        f"{item.get('path', '')}: {item.get('error_type', '')}: "
                        f"{item.get('message', '')}"[:240]
                        for item in diagnostics[:20]
                    )
                )
            graph["truncated"] = bool(
                forward.get("truncated")
                or upstream.get("truncated")
                or affected.get("truncated")
            )
            graph["forward_truncated"] = bool(forward.get("truncated"))
            graph["upstream_truncated"] = bool(upstream.get("truncated"))
            graph["affected_tests_truncated"] = bool(affected.get("truncated"))
            graph["truncation_sources"] = [
                source
                for source, value in (
                    ("forward_relationships", graph["forward_truncated"]),
                    ("upstream_relationships", graph["upstream_truncated"]),
                    ("affected_tests", graph["affected_tests_truncated"]),
                )
                if value
            ]
            graph["next_actions"] = _static_graph_next_actions(graph)
        except Exception as exc:
            # The Git packet remains useful even if one analyzer cannot parse a
            # repository. Never turn analyzer failure into an empty truth claim.
            graph["errors"].append(
                f"static task graph derivation failed: {exc}"
            )
        finally:
            if index is not None:
                index.close()
            if created_git_worktree:
                remove_code, _removed, remove_error = run_git(
                    "worktree", "remove", "--force", str(worktree)
                )
                if remove_code != 0:
                    graph["errors"].append(
                        "unable to remove temporary baseline worktree"
                        + (f": {remove_error}" if remove_error else "")
                    )
            elif worktree.exists():
                # The archive fallback lives entirely inside TemporaryDirectory;
                # remove it without touching repository Git metadata.
                shutil.rmtree(worktree, ignore_errors=True)
    return graph


def _extract_git_archive_baseline(
    *,
    git: str,
    repository: Path,
    base_ref: str,
    destination: Path,
    env: Mapping[str, str],
) -> str | None:
    """Materialize a pinned Git tree without creating ``.git/worktrees``.

    ``git archive`` is read-only with respect to the source repository.  Only
    regular files and directories are extracted because links or special tar
    members could escape the disposable destination or execute repository
    metadata during review.
    """

    archive_path = destination.parent / "baseline.tar"
    try:
        destination.mkdir(parents=True, exist_ok=False)
        with archive_path.open("wb") as archive_file:
            completed = subprocess.run(
                [git, "-C", str(repository), "archive", "--format=tar", base_ref],
                cwd=repository,
                env=env,
                stdout=archive_file,
                stderr=subprocess.PIPE,
                timeout=60,
                check=False,
            )
        if completed.returncode != 0:
            return completed.stderr.decode("utf-8", errors="replace").strip() or (
                f"git archive exited with status {completed.returncode}"
            )
        root = destination.resolve()
        with tarfile.open(archive_path, mode="r:") as archive:
            for member in archive.getmembers():
                name = str(member.name).replace("\\", "/")
                parts = tuple(part for part in name.split("/") if part)
                if not parts or name.startswith("/") or ".." in parts:
                    return f"unsafe archive member: {member.name}"
                target = (destination.joinpath(*parts)).resolve(strict=False)
                try:
                    target.relative_to(root)
                except ValueError:
                    return f"archive member escapes destination: {member.name}"
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if not member.isfile():
                    # Symlinks/hardlinks/devices are not needed for static
                    # indexing and are intentionally excluded from review.
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    return f"unable to read archive member: {member.name}"
                with source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
    except (OSError, tarfile.TarError, subprocess.TimeoutExpired) as exc:
        return str(exc)
    finally:
        archive_path.unlink(missing_ok=True)
    return None


def _merge_records(*groups: object) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for group in groups:
        if not isinstance(group, list):
            continue
        for item in group:
            if not isinstance(item, dict):
                continue
            key = json.dumps(item, ensure_ascii=True, sort_keys=True)
            if key not in seen:
                seen.add(key)
                merged.append(dict(item))
    return merged


def _merge_static_nodes(*groups: object) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for group in groups:
        if not isinstance(group, list):
            continue
        for item in group:
            if not isinstance(item, dict):
                continue
            key = (
                str(item.get("qualified_name", "")),
                str(item.get("kind", "")),
                str(item.get("file_path", "")),
                str(item.get("start_line", "")),
            )
            if key not in seen:
                seen.add(key)
                merged.append(dict(item))
    merged.sort(
        key=lambda item: (
            str(item.get("file_path", "")),
            int(item.get("start_line", 0) or 0),
            str(item.get("qualified_name", "")),
        )
    )
    return merged


def _review_packet_test_path(path: str) -> bool:
    """Recognize conventional test paths without reading or executing them."""
    return is_test_path(path)


def inspect_corpus_case_batch(
    kind: str,
    case_directory: str | Path,
    output_directory: str | Path,
    *,
    max_index_files: int | None = None,
    index_checkpoint_directory: str | Path | None = None,
    temporary_directory: str | Path | None = None,
    resume: bool = False,
    durable: bool = False,
    prune_completed_checkpoints: bool = False,
    repair_invalid_packets: bool = False,
) -> list[Path]:
    """Write read-only review packets for every case in a directory.

    ``resume`` is an explicit recovery mode for long-running batches. Existing
    packets are reused only after strict packet auditing and exact identity
    binding to the current case; missing packets are generated individually so
    an interruption does not discard completed work. The default remains a
    new-directory atomic batch. ``durable`` is an explicit opt-in for the
    initial long-running pass: each completed packet is written directly to the
    output directory so an interruption can be followed by ``resume``. It is
    intentionally separate from the default atomic mode because a durable
    batch may leave a partial directory after a later case fails. When
    ``prune_completed_checkpoints`` is enabled, only checkpoints whose persisted
    packets pass the strict current-version audit are removed; failed or
    incomplete packets keep their checkpoint for diagnosis and recovery. In
    resume mode, ``repair_invalid_packets`` permits replacement only when an
    invalid existing packet still matches the exact case identity; each new
    packet is strictly audited in a same-directory staging location before the
    old file is atomically replaced.
    """

    normalized = _corpus_kind(kind)
    if repair_invalid_packets and not resume:
        raise ConfigError("repair_invalid_packets requires resume=True")
    source = Path(case_directory).resolve()
    if not source.is_dir():
        raise ConfigError(f"Benchmark case directory does not exist: {source}")
    case_paths = sorted(source.glob("*.json"), key=lambda item: item.name.casefold())
    if not case_paths:
        raise ConfigError(f"Benchmark case directory contains no JSON cases: {source}")

    # Validate all repositories before creating any temporary baseline. A root
    # inside a later case must not be written by an earlier case in the batch.
    if temporary_directory is not None:
        repositories: list[Path] = []
        for case_path in case_paths:
            try:
                case = json.loads(case_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ConfigError(f"Cannot load benchmark case {case_path}: {exc}") from exc
            if not isinstance(case, dict):
                raise ConfigError(f"Benchmark case must be a JSON object: {case_path}")
            repository_value = str(case.get("repository", "")).strip()
            if repository_value:
                repositories.append(Path(repository_value).resolve())
        temporary_directory = _prepare_review_temporary_directory(
            temporary_directory, repositories
        )

    output = Path(output_directory).resolve()
    checkpoint_root = (
        Path(index_checkpoint_directory).resolve()
        if index_checkpoint_directory is not None
        else None
    )
    if output.exists() and not resume:
        raise ConfigError(f"Review packet output directory already exists: {output}")
    if resume and output.exists() and not output.is_dir():
        raise ConfigError(f"Review packet resume target is not a directory: {output}")
    if resume and not output.exists():
        raise ConfigError(
            f"Review packet resume target does not exist; start a new batch first: {output}"
        )
    output.parent.mkdir(parents=True, exist_ok=True)

    def packet_destination(
        packet: Mapping[str, Any], case_path: Path, names: set[str]
    ) -> Path:
        name = str(packet.get("name", "")).strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
            raise ConfigError(f"Benchmark case name is not a safe filename: {name!r}")
        if name.casefold() in names:
            raise ConfigError(f"Benchmark case name is duplicated: {name}")
        names.add(name.casefold())
        repository_value = str(packet.get("repository", "")).strip()
        if repository_value:
            repository = Path(repository_value).resolve()
            try:
                output.relative_to(repository)
            except ValueError:
                pass
            else:
                raise ConfigError(
                    "Review packet output directory must be outside every benchmark repository"
                )
        return output / f"{name}.json"

    if durable and not resume:
        names: set[str] = set()
        destinations: list[Path] = []
        for case_path in case_paths:
            packet = inspect_corpus_case(
                normalized,
                case_path,
                max_index_files=max_index_files,
                index_checkpoint_directory=(
                    checkpoint_root / case_path.stem
                    if checkpoint_root is not None
                    else None
                ),
                temporary_directory=temporary_directory,
            )
            destination = packet_destination(packet, case_path, names)
            output.mkdir(parents=True, exist_ok=True)
            _write_json(packet, destination, exclusive=True)
            if prune_completed_checkpoints:
                _prune_completed_packet_checkpoint(
                    destination, checkpoint_root, checkpoint_name=case_path.stem
                )
            destinations.append(destination)
        return destinations

    if resume:
        expected_names = {
            case_path.stem.casefold(): case_path for case_path in case_paths
        }
        existing_paths = sorted(output.glob("*.json"), key=lambda item: item.name.casefold())
        unexpected = [
            path.name
            for path in existing_paths
            if path.stem.casefold() not in expected_names
        ]
        if unexpected:
            raise ConfigError(
                "Review packet resume directory contains unexpected packets: "
                + ", ".join(unexpected)
            )

        resumed: list[Path] = []
        repair_names: set[str] = set()
        for case_path in case_paths:
            destination = output / f"{case_path.stem}.json"
            if not destination.exists():
                continue
            audit = audit_review_packet(destination)
            try:
                packet = json.loads(destination.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise ConfigError(
                    f"Cannot load resumed review packet {destination}: {exc}"
                ) from exc
            if not isinstance(packet, dict):
                raise ConfigError(f"Resumed review packet must be an object: {destination}")
            graph = packet.get("static_task_graph")
            if (
                not isinstance(graph, dict)
                or graph.get("derivation_version") != CODE_INDEX_DERIVATION_VERSION
            ):
                if repair_invalid_packets:
                    if not _review_packet_matches_case(packet, normalized, case_path):
                        raise ConfigError(
                            "Refusing to repair a packet whose identity does not match its case: "
                            f"{destination}"
                        )
                    repair_names.add(case_path.stem.casefold())
                    continue
                raise ConfigError(
                    "Resumed review packet uses an outdated or missing graph derivation version; "
                    f"generate a new packet directory: {destination}"
                )
            if audit.get("passed") is not True:
                if not repair_invalid_packets:
                    raise ConfigError(
                        "Existing review packet failed strict audit; pass "
                        "--repair-invalid only when its case identity is unchanged: "
                        f"{destination}"
                    )
                if not _review_packet_matches_case(packet, normalized, case_path):
                    raise ConfigError(
                        "Refusing to repair a packet whose identity does not match its case: "
                        f"{destination}"
                    )
                repair_names.add(case_path.stem.casefold())
                continue
            if not _review_packet_matches_case(packet, normalized, case_path):
                raise ConfigError(
                    "Resumed review packet does not match its current benchmark case: "
                    f"{destination}"
                )
            resumed.append(destination)

        if prune_completed_checkpoints:
            for destination in resumed:
                _prune_completed_packet_checkpoint(destination, checkpoint_root)

        destinations = list(resumed)
        for case_path in case_paths:
            destination = output / f"{case_path.stem}.json"
            is_repair = case_path.stem.casefold() in repair_names
            if destination.exists() and not is_repair:
                continue
            packet = inspect_corpus_case(
                normalized,
                case_path,
                max_index_files=max_index_files,
                index_checkpoint_directory=(
                    checkpoint_root / case_path.stem
                    if checkpoint_root is not None
                    else None
                ),
                temporary_directory=temporary_directory,
            )
            name = str(packet.get("name", "")).strip()
            if name.casefold() != case_path.stem.casefold():
                raise ConfigError(
                    f"Benchmark case name does not match its filename: {case_path.name}"
                )
            if is_repair:
                if not _review_packet_matches_case(packet, normalized, case_path):
                    raise ConfigError(
                        f"Replacement review packet identity does not match case: {case_path}"
                    )
                with tempfile.TemporaryDirectory(
                    dir=output, prefix=f".{destination.name}.repair-"
                ) as staging_name:
                    staged = Path(staging_name) / destination.name
                    _write_json(packet, staged, exclusive=True)
                    staged_audit = audit_review_packet(staged)
                    if staged_audit.get("passed") is not True:
                        raise ConfigError(
                            "Replacement review packet failed strict audit; original packet was "
                            f"preserved: {destination}: "
                            + "; ".join(staged_audit.get("blockers", [])[:8])
                        )
                    os.replace(staged, destination)
            else:
                _write_json(packet, destination, exclusive=True)
            if prune_completed_checkpoints:
                _prune_completed_packet_checkpoint(
                    destination, checkpoint_root, checkpoint_name=case_path.stem
                )
            destinations.append(destination)
        return sorted(destinations, key=lambda item: item.name.casefold())

    packets: list[tuple[Path, dict[str, Any]]] = []
    names: set[str] = set()
    destinations: list[Path] = []
    for case_path in case_paths:
        packet = inspect_corpus_case(
            normalized,
            case_path,
            max_index_files=max_index_files,
            index_checkpoint_directory=(
                checkpoint_root / case_path.stem
                if checkpoint_root is not None
                else None
            ),
            temporary_directory=temporary_directory,
        )
        destination = packet_destination(packet, case_path, names)
        destinations.append(destination)
        packets.append((destination, packet))

    moved: list[Path] = []
    with tempfile.TemporaryDirectory(
        dir=output.parent, prefix=f".{output.name}.inspect-"
    ) as staging_name:
        staging = Path(staging_name)
        staged: list[tuple[Path, Path]] = []
        for destination, packet in packets:
            temporary = staging / destination.name
            _write_json(packet, temporary, exclusive=True)
            staged.append((temporary, destination))
        try:
            output.mkdir(parents=True, exist_ok=True)
            for temporary, destination in staged:
                os.replace(temporary, destination)
                moved.append(destination)
        except Exception:
            for destination in moved:
                try:
                    destination.unlink()
                except OSError:
                    pass
            raise
    if prune_completed_checkpoints:
        for destination, packet in packets:
            case_path_value = str(packet.get("case", "")).strip()
            checkpoint_name = Path(case_path_value).stem if case_path_value else destination.stem
            _prune_completed_packet_checkpoint(
                destination, checkpoint_root, checkpoint_name=checkpoint_name
            )
    return destinations


def _review_packet_matches_case(
    packet: Mapping[str, Any], kind: str, case_path: Path
) -> bool:
    """Check immutable packet identity before reusing a resumed packet."""

    try:
        case = json.loads(case_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    if not isinstance(case, dict):
        return False
    normalized = _corpus_kind(kind)
    task_key = "task" if normalized == "understanding" else "prompt"
    packet_task = str(packet.get("task", "")).strip()
    case_task = str(case.get(task_key, "")).strip()
    packet_provenance = packet.get("provenance")
    case_provenance = case.get("provenance")
    if not isinstance(packet_provenance, dict) or not isinstance(case_provenance, dict):
        return False
    packet_case_path = str(packet.get("case", "")).strip()
    try:
        packet_case_resolved = Path(packet_case_path).resolve()
    except (OSError, RuntimeError):
        return False
    packet_dimensions = packet.get("dimensions")
    case_dimensions = case.get("dimensions")
    if not isinstance(packet_dimensions, list) or not isinstance(case_dimensions, list):
        return False
    normalized_packet_dimensions = [str(item).strip().lower() for item in packet_dimensions]
    normalized_case_dimensions = [str(item).strip().lower() for item in case_dimensions]
    return (
        packet.get("protocol") == "myagent-benchmark-review-packet-v1"
        and str(packet.get("kind", "")).strip().lower() == normalized
        and str(packet.get("name", "")).strip().casefold()
        == str(case.get("name", "")).strip().casefold()
        and packet_case_resolved == case_path.resolve()
        and str(packet.get("repository", "")).strip()
        == str(case.get("repository", "")).strip()
        and str(packet.get("base_ref", "")).strip().lower()
        == str(case.get("base_ref", "")).strip().lower()
        and packet_task == case_task
        and normalized_packet_dimensions == normalized_case_dimensions
        and str(packet_provenance.get("source", "")).strip().lower()
        == str(case_provenance.get("source", "")).strip().lower()
        and str(packet_provenance.get("reference", "")).strip().lower()
        == str(case_provenance.get("reference", "")).strip().lower()
    )


def write_review_plan_template(
    kind: str,
    case_directory: str | Path,
    path: str | Path,
    *,
    additional_case_directories: Sequence[str | Path] = (),
    ground_truth_directory: str | Path | None = None,
    coding_evidence_directory: str | Path | None = None,
    review_packet_directory: str | Path | None = None,
    additional_review_packet_directories: Sequence[str | Path] = (),
    allow_incomplete_candidate: bool = False,
) -> Path:
    """Create an explicitly incomplete review plan for captured cases.

    The plan only removes path/name bookkeeping. Reviewer identity, notes, and
    evidence files remain empty or absent, so review-batch still fails closed
    until an independent reviewer supplies real evidence.
    """

    normalized = _corpus_kind(kind)
    if normalized == "understanding" and coding_evidence_directory is not None:
        raise ConfigError("--coding-evidence-directory is only valid for coding review plans")
    if normalized == "coding" and ground_truth_directory is not None:
        raise ConfigError("--ground-truth-directory is only valid for understanding review plans")
    sources = [Path(case_directory).resolve()]
    sources.extend(Path(value).resolve() for value in additional_case_directories)
    for source in sources:
        if not source.is_dir():
            raise ConfigError(f"Benchmark case directory does not exist: {source}")
    output = Path(path).resolve()
    if output.exists():
        raise ConfigError(f"Benchmark review plan already exists: {output}")
    case_paths = sorted(
        (case_path for source in sources for case_path in source.glob("*.json")),
        key=lambda item: (item.name.casefold(), str(item).casefold()),
    )
    if not case_paths:
        joined = ", ".join(str(source) for source in sources)
        raise ConfigError(f"Benchmark case directories contain no JSON cases: {joined}")

    truth_root = None
    coding_evidence_root = None
    if normalized == "understanding":
        truth_root = (
            Path(ground_truth_directory).resolve()
            if ground_truth_directory is not None
            else output.parent / "ground-truth"
        )
    else:
        coding_evidence_root = (
            Path(coding_evidence_directory).resolve()
            if coding_evidence_directory is not None
            else output.parent / "coding-evidence"
        )
    packet_roots: list[Path] = []
    if review_packet_directory is not None:
        packet_roots.append(Path(review_packet_directory).resolve())
    packet_roots.extend(
        Path(value).resolve() for value in additional_review_packet_directories
    )
    for packet_root in packet_roots:
        if not packet_root.is_dir():
            raise ConfigError(f"Review packet directory does not exist: {packet_root}")
    names: set[str] = set()
    entries: list[dict[str, Any]] = []
    navigation_only_incomplete = False
    for case_path in case_paths:
        try:
            case = json.loads(case_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Cannot load benchmark case {case_path}: {exc}") from exc
        if not isinstance(case, dict):
            raise ConfigError(f"Benchmark case must be a JSON object: {case_path}")
        name = str(case.get("name", "")).strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
            raise ConfigError(f"Benchmark case name is not safe: {name!r}")
        if name.casefold() in names:
            raise ConfigError(f"Benchmark case name is duplicated: {name}")
        names.add(name.casefold())
        entry = {
            "case": _plan_path(case_path, output.parent),
            "reviewer": "",
            "notes": "",
            "output": f"{name}.json",
        }
        if _candidate_baseline_confirmation_required(case):
            entry["confirm_candidate_baseline"] = False
            entry["baseline_evidence"] = _plan_path(
                output.parent / "baseline-evidence" / f"{name}.json",
                output.parent,
            )
        if truth_root is not None:
            entry["ground_truth"] = _plan_path(
                truth_root / f"{name}.json", output.parent
            )
        if coding_evidence_root is not None:
            entry["coding_evidence"] = _plan_path(
                coding_evidence_root / f"{name}.json", output.parent
            )
        if packet_roots:
            packet_candidates = [
                packet_root / f"{name}.json"
                for packet_root in packet_roots
                if (packet_root / f"{name}.json").is_file()
            ]
            if not packet_candidates:
                locations = ", ".join(str(root) for root in packet_roots)
                raise ConfigError(
                    f"Review packet does not exist for {name}: searched {locations}"
                )
            if len(packet_candidates) > 1:
                raise ConfigError(
                    f"Review packet is duplicated for {name}: "
                    + ", ".join(str(path) for path in packet_candidates)
                )
            packet_path = packet_candidates[0]
            packet_audit = audit_review_packet(packet_path)
            if not packet_audit["passed"] and not (
                allow_incomplete_candidate
                and packet_audit.get("navigation_passed") is True
            ):
                raise ConfigError(
                    f"Review packet failed evidence audit: {packet_path}: "
                    + "; ".join(packet_audit["blockers"])
                )
            packet_navigation_only = packet_audit.get("passed") is not True
            navigation_only_incomplete = navigation_only_incomplete or packet_navigation_only
            entry["review_packet"] = _plan_path(packet_path, output.parent)
            entry["packet_audit_passed"] = packet_audit.get("passed") is True
            entry["packet_audit_blockers"] = list(packet_audit.get("blockers", []))
            entry["navigation_only_incomplete"] = packet_navigation_only
        entries.append(entry)

    _write_json(
        {
            "protocol": "myagent-benchmark-review-plan-v1",
            "kind": normalized,
            "status": "incomplete",
            "navigation_only_incomplete": navigation_only_incomplete,
            "instructions": (
                "An independent reviewer must fill reviewer and notes"
                + (
                    " and create every referenced ground_truth file."
                    if truth_root
                    else " and independently author every referenced coding_evidence file and hidden fixture."
                )
            ),
            "cases": entries,
        },
        output,
        exclusive=True,
    )
    return output


def bind_review_plan_packets(
    kind: str,
    plan_path: str | Path,
    output_path: str | Path,
    *,
    review_packet_directory: str | Path,
    additional_review_packet_directories: Sequence[str | Path] = (),
    allow_incomplete_candidate: bool = False,
) -> Path:
    """Copy a review plan while binding each case to an audited packet.

    Older plans may have been created before packet binding was introduced.
    This upgrade preserves reviewer/evidence fields and writes a new plan only
    after every case has exactly one strict, identity-matching packet.  It does
    not alter the source plan or create evidence.
    """

    normalized = _corpus_kind(kind)
    source = Path(plan_path).resolve()
    output = Path(output_path).resolve()
    if output.exists() or output.with_suffix(output.suffix + ".tmp").exists():
        raise ConfigError(f"Benchmark review plan already exists: {output}")
    source_digest = _path_digest(source)
    if source_digest is None:
        raise ConfigError(f"Benchmark review plan is not a readable file: {source}")
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load review plan {source}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("Benchmark review plan must be a JSON object")
    if raw.get("protocol") != "myagent-benchmark-review-plan-v1":
        raise ConfigError("Unsupported benchmark review plan protocol")
    if str(raw.get("kind", "")).strip().lower() != normalized:
        raise ConfigError("Review plan kind does not match requested kind")
    entries = raw.get("cases")
    if not isinstance(entries, list) or not entries:
        raise ConfigError("Benchmark review plan must contain a non-empty cases array")

    roots = [Path(review_packet_directory).resolve()]
    roots.extend(Path(value).resolve() for value in additional_review_packet_directories)
    for root in roots:
        if not root.is_dir():
            raise ConfigError(f"Review packet directory does not exist: {root}")

    upgraded: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    navigation_only_incomplete = False
    for index, entry in enumerate(entries, 1):
        if not isinstance(entry, dict):
            raise ConfigError(f"Benchmark review plan entry {index} must be an object")
        raw_case = str(entry.get("case", entry.get("path", ""))).strip()
        if not raw_case:
            raise ConfigError(f"Benchmark review plan entry {index} requires case")
        case_value = Path(raw_case)
        case_path = (
            case_value if case_value.is_absolute() else source.parent / case_value
        ).resolve()
        try:
            case = json.loads(case_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Cannot load benchmark case {case_path}: {exc}") from exc
        if not isinstance(case, dict):
            raise ConfigError(f"Benchmark case must be a JSON object: {case_path}")
        name = str(case.get("name", "")).strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
            raise ConfigError(f"Benchmark case name is not safe: {name!r}")
        if name.casefold() in seen_names:
            raise ConfigError(f"Benchmark case name is duplicated: {name}")
        seen_names.add(name.casefold())

        candidates = [root / f"{name}.json" for root in roots if (root / f"{name}.json").is_file()]
        if not candidates:
            raise ConfigError(
                f"Review packet does not exist for {name}: "
                + ", ".join(str(root) for root in roots)
            )
        if len(candidates) > 1:
            raise ConfigError(
                f"Review packet is duplicated for {name}: "
                + ", ".join(str(path) for path in candidates)
            )
        packet_path = candidates[0].resolve()
        packet_digest = _path_digest(packet_path)
        if packet_digest is None:
            raise ConfigError(f"Review packet is not readable: {packet_path}")
        packet_audit = audit_review_packet(packet_path)
        try:
            packet = json.loads(packet_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Cannot load review packet {packet_path}: {exc}") from exc
        if not isinstance(packet, dict):
            raise ConfigError(f"Review packet must be an object: {packet_path}")
        if _path_digest(packet_path) != packet_digest:
            raise ConfigError(f"Review packet changed during binding: {packet_path}")
        if str(packet.get("name", "")).casefold() != name.casefold():
            raise ConfigError(f"Review packet name does not match case {name}")
        if str(packet.get("kind", "")).strip().lower() != normalized:
            raise ConfigError(f"Review packet kind does not match case {name}")
        packet_case = Path(str(packet.get("case", ""))).resolve()
        if packet_case != case_path:
            raise ConfigError(f"Review packet case does not match case {name}")
        packet_repository = Path(str(packet.get("repository", ""))).resolve()
        case_repository = _case_repository(case, case_path.parent)
        if packet_repository != case_repository:
            raise ConfigError(f"Review packet repository does not match case {name}")
        for candidate_path, label in (
            (packet_path, "Review packet"),
            (output, "Review plan output"),
        ):
            try:
                candidate_path.relative_to(case_repository)
            except ValueError:
                pass
            else:
                raise ConfigError(
                    f"{label} must be outside the benchmark repository for {name}"
                )
        if str(packet.get("base_ref", "")) != str(case.get("base_ref", "")):
            raise ConfigError(f"Review packet base_ref does not match case {name}")
        if packet_audit.get("passed") is not True and not (
            allow_incomplete_candidate
            and packet_audit.get("navigation_passed") is True
        ):
            raise ConfigError(
                f"Review packet failed evidence audit: {packet_path}: "
                + "; ".join(str(item) for item in packet_audit.get("blockers", [])[:8])
            )
        if packet_audit.get("passed") is not True:
            navigation_only_incomplete = True

        copied = dict(entry)
        copied["case"] = _plan_path(case_path, output.parent)
        copied.pop("path", None)
        for evidence_key in ("ground_truth", "coding_evidence", "baseline_evidence"):
            evidence_value = str(entry.get(evidence_key, "")).strip()
            if not evidence_value:
                continue
            evidence_candidate = Path(evidence_value)
            evidence_path = (
                evidence_candidate
                if evidence_candidate.is_absolute()
                else source.parent / evidence_candidate
            ).resolve()
            copied[evidence_key] = _plan_path(evidence_path, output.parent)
        if _candidate_baseline_confirmation_required(case):
            # Legacy plans predate the content-bound baseline protocol. Add a
            # deterministic external path during migration, but do not create
            # the evidence file or mark the confirmation complete.
            if not str(copied.get("baseline_evidence", "")).strip():
                copied["baseline_evidence"] = _plan_path(
                    output.parent / "baseline-evidence" / f"{name}.json",
                    output.parent,
                )
            copied.setdefault("confirm_candidate_baseline", False)
        copied["review_packet"] = _plan_path(packet_path, output.parent)
        copied["packet_audit_passed"] = packet_audit.get("passed") is True
        copied["packet_audit_blockers"] = list(packet_audit.get("blockers", []))
        copied["navigation_only_incomplete"] = packet_audit.get("passed") is not True
        upgraded.append(copied)

    if _path_digest(source) != source_digest:
        raise ConfigError("Benchmark review plan changed during packet binding")
    upgraded_plan = dict(raw)
    upgraded_plan["cases"] = upgraded
    upgraded_plan["status"] = "incomplete"
    upgraded_plan["navigation_only_incomplete"] = navigation_only_incomplete
    upgraded_plan["packet_binding"] = {
        "protocol": "myagent-review-plan-packet-binding-v1",
        "source_plan": str(source),
        "source_plan_sha256": source_digest,
        "packet_directories": [str(root) for root in roots],
        "packet_count": len(upgraded),
        "ground_truth_created": False,
        "mutated_source": False,
        "navigation_only_incomplete": navigation_only_incomplete,
    }
    _write_json(upgraded_plan, output, exclusive=True)
    return output


def write_review_evidence_templates(
    kind: str,
    plan_path: str | Path,
) -> list[Path]:
    """Create explicitly incomplete evidence manifests from a review plan.

    This only removes JSON schema bookkeeping. It never derives expectations
    from a repository or provenance commit, and every generated file keeps
    ``human_verified=false`` with empty evidence arrays. Coding output is
    JSON bookkeeping only; executable evaluator files are never generated.
    """

    normalized = _corpus_kind(kind)
    plan_file = Path(plan_path).resolve()
    try:
        raw = json.loads(plan_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load review plan {plan_file}: {exc}") from exc
    entries = raw.get("cases") if isinstance(raw, dict) else raw
    if not isinstance(entries, list) or not entries:
        raise ConfigError("Benchmark review plan must contain a non-empty cases array")
    if isinstance(raw, dict):
        protocol = str(raw.get("protocol", "")).strip()
        if protocol and protocol != "myagent-benchmark-review-plan-v1":
            raise ConfigError("Unsupported benchmark review plan protocol")
        declared_kind = str(raw.get("kind", "")).strip().lower()
        if declared_kind and declared_kind != normalized:
            raise ConfigError(f"Review plan kind does not match {normalized}")

    planned: list[tuple[Path, dict[str, Any], str]] = []
    ordered_outputs: list[Path] = []
    seen: set[Path] = set()
    for index, entry in enumerate(entries, 1):
        if not isinstance(entry, dict):
            raise ConfigError(f"Benchmark review plan entry {index} must be an object")
        raw_case = str(entry.get("case", entry.get("path", ""))).strip()
        if not raw_case:
            raise ConfigError(f"Benchmark review plan entry {index} requires case")
        case_value = Path(raw_case)
        case_path = (
            case_value if case_value.is_absolute() else plan_file.parent / case_value
        ).resolve()
        try:
            case = json.loads(case_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Cannot load benchmark case {case_path}: {exc}") from exc
        if not isinstance(case, dict):
            raise ConfigError(f"Benchmark case must be a JSON object: {case_path}")
        repository = _case_repository(case, case_path.parent)
        evidence_key = "ground_truth" if normalized == "understanding" else "coding_evidence"
        evidence_label = "Ground-truth" if normalized == "understanding" else "Coding-evidence"
        template_specs: list[tuple[str, str, dict[str, Any]]] = [
            (
                evidence_key,
                evidence_label,
                (
                    _understanding_ground_truth_template(
                        IntentRouter().analyze(str(case.get("task", "")))
                    )
                    if normalized == "understanding"
                    else _coding_evidence_template()
                ),
            )
        ]
        if _candidate_baseline_confirmation_required(case):
            template_specs.append(
                (
                    "baseline_evidence",
                    "Candidate-baseline-evidence",
                    _candidate_baseline_evidence_template(case),
                )
            )
        for evidence_key, evidence_label, payload in template_specs:
            evidence_value = str(entry.get(evidence_key, "")).strip()
            if not evidence_value:
                raise ConfigError(
                    f"Benchmark review plan entry {index} requires {evidence_key} path"
                )
            candidate_path = Path(evidence_value)
            destination_reference = (
                candidate_path
                if candidate_path.is_absolute()
                else plan_file.parent / candidate_path
            )
            if destination_reference.is_symlink():
                raise ConfigError(
                    f"{evidence_label} template already exists as a symlink: {destination_reference}"
                )
            destination = destination_reference.resolve()
            if destination.suffix.casefold() != ".json":
                raise ConfigError(
                    f"{evidence_label} template must use a .json filename: {destination}"
                )
            if destination in seen:
                raise ConfigError(
                    f"{evidence_label} template path is duplicated: {destination}"
                )
            seen.add(destination)
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            if os.path.lexists(str(temporary)):
                raise ConfigError(f"{evidence_label} temporary output already exists: {temporary}")
            try:
                destination.relative_to(repository)
            except ValueError:
                pass
            else:
                raise ConfigError(
                    f"{evidence_label} templates must be outside every benchmark repository"
                )
            ordered_outputs.append(destination)
            if destination.is_symlink():
                raise ConfigError(
                    f"{evidence_label} template already exists as a symlink: {destination}"
                )
            if destination.exists():
                # Re-running the command is safe only when the existing file is
                # byte-independent but semantically identical to the generated
                # unverified skeleton. A reviewed or tampered file must remain
                # visible and fail closed rather than being overwritten.
                try:
                    existing = json.loads(destination.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise ConfigError(
                        f"{evidence_label} template already exists with invalid content: {destination}"
                    ) from exc
                existing_json = json.dumps(
                    existing, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                )
                payload_json = json.dumps(
                    payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                )
                if existing_json != payload_json:
                    raise ConfigError(
                        f"{evidence_label} template already exists with different content: {destination}"
                    )
                continue
            planned.append((destination, payload, evidence_label))

    temporary_paths: list[Path] = []
    moved: list[Path] = []
    created_directories: set[Path] = set()
    try:
        for destination, payload, _evidence_label in planned:
            missing: list[Path] = []
            parent = destination.parent
            while not parent.exists():
                missing.append(parent)
                if parent == parent.parent:
                    break
                parent = parent.parent
            destination.parent.mkdir(parents=True, exist_ok=True)
            created_directories.update(missing)
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            _write_json(payload, temporary, exclusive=True)
            temporary_paths.append(temporary)
        for temporary, (destination, _payload, _label) in zip(temporary_paths, planned):
            os.replace(temporary, destination)
            moved.append(destination)
    except Exception:
        for path in [*temporary_paths, *moved]:
            try:
                path.unlink()
            except OSError:
                pass
        for directory in sorted(created_directories, key=lambda item: len(item.parts), reverse=True):
            try:
                directory.rmdir()
            except OSError:
                pass
        raise
    return ordered_outputs


def audit_review_plan(
    kind: str,
    path: str | Path,
    *,
    require_complete: bool = False,
    allow_incomplete_candidate: bool = False,
) -> dict[str, Any]:
    """Validate complete independent-review evidence without writing cases.

    Candidate navigation mode tolerates only a packet whose strict audit is
    blocked by incomplete static index coverage. It never changes case
    readiness or promotes candidate evidence.
    """

    normalized = _corpus_kind(kind)
    plan_file = Path(path).resolve()
    try:
        raw = json.loads(plan_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load review plan {plan_file}: {exc}") from exc
    entries = raw.get("cases") if isinstance(raw, dict) else raw
    if not isinstance(entries, list) or not entries:
        raise ConfigError("Benchmark review plan must contain a non-empty cases array")

    plan_blockers: list[str] = []
    declared_navigation_only: bool | None = None
    if isinstance(raw, dict):
        protocol = str(raw.get("protocol", "")).strip()
        if protocol and protocol != "myagent-benchmark-review-plan-v1":
            plan_blockers.append("unsupported review plan protocol")
        declared_kind = str(raw.get("kind", "")).strip().lower()
        if declared_kind and declared_kind != normalized:
            plan_blockers.append("review plan kind does not match requested kind")
        if "navigation_only_incomplete" in raw:
            if not isinstance(raw.get("navigation_only_incomplete"), bool):
                plan_blockers.append("review plan navigation_only_incomplete must be boolean")
            else:
                declared_navigation_only = raw.get("navigation_only_incomplete")

    case_results: list[dict[str, Any]] = []
    names: set[str] = set()
    outputs: set[str] = set()
    actual_navigation_only = False
    for index, entry in enumerate(entries, 1):
        blockers: list[str] = []
        name = f"entry-{index}"
        case: dict[str, Any] | None = None
        case_path: Path | None = None
        packet_summary: dict[str, Any] = {}
        if not isinstance(entry, dict):
            blockers.append("entry must be an object")
        else:
            raw_case = str(entry.get("case", entry.get("path", ""))).strip()
            if not raw_case:
                blockers.append("case path is required")
            else:
                candidate = Path(raw_case)
                case_path = (
                    candidate if candidate.is_absolute() else plan_file.parent / candidate
                ).resolve()
                try:
                    case = json.loads(case_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    blockers.append(f"cannot load case: {exc}")
                    case = None
                if isinstance(case, dict):
                    name = str(case.get("name", "")).strip() or name
                    if name.casefold() in names:
                        blockers.append("case name is duplicated in the plan")
                    names.add(name.casefold())
                    output_name = str(entry.get("output", f"{name}.json")).strip()
                    if (
                        Path(output_name).name != output_name
                        or not re.fullmatch(
                            r"[A-Za-z0-9][A-Za-z0-9._-]*\.json", output_name
                        )
                    ):
                        blockers.append("output must be a safe JSON filename")
                    elif output_name.casefold() in outputs:
                        blockers.append("output filename is duplicated in the plan")
                    outputs.add(output_name.casefold())
                    truth_value = entry.get("ground_truth")
                    truth_path = None
                    if truth_value:
                        candidate_truth = Path(str(truth_value))
                        truth_path = (
                            candidate_truth
                            if candidate_truth.is_absolute()
                            else plan_file.parent / candidate_truth
                        ).resolve()
                    coding_evidence_value = entry.get("coding_evidence")
                    coding_evidence_path = None
                    if coding_evidence_value:
                        candidate_evidence = Path(str(coding_evidence_value))
                        coding_evidence_path = (
                            candidate_evidence
                            if candidate_evidence.is_absolute()
                            else plan_file.parent / candidate_evidence
                        ).resolve()
                    baseline_evidence_value = entry.get("baseline_evidence")
                    baseline_evidence_path = None
                    if baseline_evidence_value:
                        candidate_baseline_evidence = Path(str(baseline_evidence_value))
                        baseline_evidence_path = (
                            candidate_baseline_evidence
                            if candidate_baseline_evidence.is_absolute()
                            else plan_file.parent / candidate_baseline_evidence
                        ).resolve()
                    reviewer = str(entry.get("reviewer", "")).strip()
                    notes = str(entry.get("notes", "")).strip()
                    if not reviewer:
                        blockers.append("reviewer is required")
                    elif reviewer.casefold() == str(
                        case.get("prepared_by", "")
                    ).strip().casefold():
                        blockers.append("reviewer must differ from prepared_by")
                    if not notes:
                        blockers.append("review notes are required")
                    confirm_candidate_baseline = (
                        entry.get("confirm_candidate_baseline") is True
                    )
                    if (
                        _candidate_baseline_confirmation_required(case)
                        and not confirm_candidate_baseline
                    ):
                        blockers.append(
                            "candidate baseline requires confirm_candidate_baseline=true"
                        )
                    if _candidate_baseline_confirmation_required(case):
                        if baseline_evidence_path is None:
                            blockers.append("candidate baseline_evidence path is required")
                        elif not baseline_evidence_path.is_file():
                            blockers.append("candidate baseline_evidence file does not exist")
                    elif baseline_evidence_path is not None:
                        blockers.append(
                            "baseline_evidence is only valid for a candidate-backed case"
                        )
                    if normalized == "understanding":
                        if truth_path is None:
                            blockers.append("ground_truth path is required")
                        elif not truth_path.is_file():
                            blockers.append("ground_truth file does not exist")
                    else:
                        if coding_evidence_path is None:
                            blockers.append("coding_evidence path is required")
                        elif not coding_evidence_path.is_file():
                            blockers.append("coding_evidence file does not exist")
                    packet_value = entry.get("review_packet")
                    if packet_value:
                        packet_candidate = Path(str(packet_value))
                        packet_path = (
                            packet_candidate
                            if packet_candidate.is_absolute()
                            else plan_file.parent / packet_candidate
                        ).resolve()
                        if not packet_path.is_file():
                            blockers.append("review_packet file does not exist")
                        else:
                            packet_audit = audit_review_packet(packet_path)
                            packet_navigation_only = packet_audit.get("passed") is not True
                            actual_navigation_only = actual_navigation_only or packet_navigation_only
                            packet_summary = {
                                "passed": packet_audit.get("passed") is True,
                                "blockers": list(packet_audit.get("blockers", [])),
                                "navigation_passed": packet_audit.get("navigation_passed") is True,
                                "navigation_only_incomplete": packet_navigation_only,
                            }
                            if not packet_audit["passed"]:
                                if not (
                                    allow_incomplete_candidate
                                    and packet_audit.get("navigation_passed") is True
                                ):
                                    blockers.append(
                                        "review_packet evidence audit failed: "
                                        + "; ".join(packet_audit["blockers"][:6])
                                    )
                            if packet_audit["name"].casefold() != name.casefold():
                                blockers.append("review_packet name does not match case")
                            if packet_audit.get("kind") != normalized:
                                blockers.append("review_packet kind does not match case")
                            if "packet_audit_passed" in entry and not isinstance(entry.get("packet_audit_passed"), bool):
                                blockers.append("packet_audit_passed must be boolean")
                            elif "packet_audit_passed" in entry and entry.get("packet_audit_passed") != (
                                packet_audit.get("passed") is True
                            ):
                                blockers.append("packet_audit_passed does not match review_packet")
                            if "packet_audit_blockers" in entry:
                                declared_packet_blockers = entry.get("packet_audit_blockers")
                                if not isinstance(declared_packet_blockers, list):
                                    blockers.append("packet_audit_blockers must be an array")
                                elif declared_packet_blockers != list(packet_audit.get("blockers", [])):
                                    blockers.append("packet_audit_blockers does not match review_packet")
                            if "navigation_only_incomplete" in entry:
                                if not isinstance(entry.get("navigation_only_incomplete"), bool):
                                    blockers.append("navigation_only_incomplete must be boolean")
                                elif entry.get("navigation_only_incomplete") != packet_navigation_only:
                                    blockers.append("navigation_only_incomplete does not match review_packet")
                    elif any(
                        key in entry
                        for key in ("packet_audit_passed", "packet_audit_blockers", "navigation_only_incomplete")
                    ):
                        blockers.append("packet audit metadata requires review_packet")
                    evidence_available = bool(
                        truth_path is not None and truth_path.is_file()
                        if normalized == "understanding"
                        else coding_evidence_path is not None
                        and coding_evidence_path.is_file()
                    )
                    if evidence_available:
                        audit_reviewer = reviewer
                        prepared_by = str(case.get("prepared_by", "")).strip()
                        if (
                            not audit_reviewer
                            or audit_reviewer.casefold() == prepared_by.casefold()
                        ):
                            audit_reviewer = "review-plan-audit-placeholder"
                            if audit_reviewer.casefold() == prepared_by.casefold():
                                audit_reviewer += "-2"
                        audit_notes = notes or (
                            "Audit-only placeholder; independent review notes remain required."
                        )
                        try:
                            _apply_review_to_case(
                                normalized,
                                case,
                                reviewer=audit_reviewer,
                                notes=audit_notes,
                                ground_truth=truth_path,
                                coding_evidence=coding_evidence_path,
                                baseline_evidence=baseline_evidence_path,
                                confirm_candidate_baseline=confirm_candidate_baseline,
                                allow_unverified_evidence=True,
                                case_directory=case_path.parent,
                            )
                        except ConfigError as exc:
                            blockers.append(str(exc))
                        else:
                            blockers.extend(
                                _review_candidate_evidence_blockers(
                                    normalized,
                                    case,
                                    case_path,
                                )
                            )
                elif case is not None:
                    blockers.append("case must be a JSON object")
        case_results.append(
            {
                "index": index,
                "name": name,
                "case": str(case_path) if case_path is not None else "",
                "ready": not blockers,
                "blockers": blockers,
                "packet_audit": packet_summary,
                "checklist": _review_checklist_summary(case) if isinstance(case, dict) else _review_checklist_summary({}),
                "task_analysis_review": (
                    _task_analysis_review_summary(case)
                    if isinstance(case, dict)
                    else _task_analysis_review_summary({})
                ),
            }
        )

    ready_cases = sum(1 for item in case_results if item["ready"])
    if declared_navigation_only is not None and declared_navigation_only != actual_navigation_only:
        plan_blockers.append("review plan navigation_only_incomplete does not match review packets")
    binding = raw.get("packet_binding") if isinstance(raw, dict) else None
    if isinstance(binding, dict) and "navigation_only_incomplete" in binding:
        if not isinstance(binding.get("navigation_only_incomplete"), bool):
            plan_blockers.append("packet_binding.navigation_only_incomplete must be boolean")
        elif binding.get("navigation_only_incomplete") != actual_navigation_only:
            plan_blockers.append("packet_binding.navigation_only_incomplete does not match review packets")
    result = {
        "protocol": "myagent-benchmark-review-plan-audit-v1",
        "kind": normalized,
        "plan": str(plan_file),
        "cases": len(case_results),
        "ready_cases": ready_cases,
        "blocked_cases": len(case_results) - ready_cases,
        "plan_blockers": plan_blockers,
        "navigation_only_incomplete": actual_navigation_only,
        "case_results": case_results,
        "complete": not plan_blockers and ready_cases == len(case_results),
        "mutated": False,
    }
    if require_complete and not result["complete"]:
        reasons = [*plan_blockers]
        reasons.extend(
            f"{item['name']}: {reason}"
            for item in case_results
            for reason in item["blockers"]
        )
        raise ConfigError(
            "Benchmark review plan is incomplete: " + "; ".join(reasons[:12])
        )
    return result


def review_plan_progress(
    kind: str,
    path: str | Path,
    *,
    case_name: str | None = None,
    allow_incomplete_candidate: bool = False,
) -> dict[str, Any]:
    """Render a read-only, reviewer-facing progress view for a review plan.

    ``audit_review_plan`` is intentionally the single source of truth for
    readiness.  This helper only turns its per-case blockers and checklist
    counters into deterministic next actions so a reviewer can resume work
    from a terminal without editing the plan or manufacturing evidence.  An
    exact ``case_name`` can limit the view to one case for large plans.
    """

    normalized = _corpus_kind(kind)
    audit = audit_review_plan(
        normalized,
        path,
        allow_incomplete_candidate=allow_incomplete_candidate,
    )
    plan_file = Path(path).resolve()

    # The plan audit intentionally stops at the first missing review metadata
    # for a case.  That keeps the audit fail-closed, but it used to hide an
    # equally important fact from the reviewer: the referenced evidence file
    # may still be a static candidate draft.  Read the plan/evidence metadata
    # separately so the terminal handoff can name that required replacement
    # without mutating or trusting it.
    evidence_by_case: dict[str, str] = {}
    try:
        raw_plan = json.loads(plan_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raw_plan = {}
    raw_entries = raw_plan.get("cases") if isinstance(raw_plan, dict) else None
    if isinstance(raw_entries, list):
        for entry in raw_entries:
            if not isinstance(entry, dict):
                continue
            raw_case = str(entry.get("case", entry.get("path", ""))).strip()
            if not raw_case:
                continue
            case_value = Path(raw_case)
            case_path = (
                case_value if case_value.is_absolute() else plan_file.parent / case_value
            ).resolve()
            evidence_key = "ground_truth" if normalized == "understanding" else "coding_evidence"
            raw_evidence = str(entry.get(evidence_key, "")).strip()
            if raw_evidence:
                evidence_value = Path(raw_evidence)
                evidence_path = (
                    evidence_value
                    if evidence_value.is_absolute()
                    else plan_file.parent / evidence_value
                ).resolve()
                evidence_by_case[str(case_path).casefold()] = str(evidence_path)

    def evidence_status(case_result: dict[str, Any]) -> str:
        case_value = str(case_result.get("case", "")).strip()
        evidence_path_value = evidence_by_case.get(case_value.casefold())
        if not evidence_path_value:
            return "missing"
        evidence_path = Path(evidence_path_value)
        if not evidence_path.is_file():
            return "missing"
        try:
            evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return "invalid"
        if not isinstance(evidence, dict):
            return "invalid"
        nested = evidence.get("ground_truth")
        if isinstance(nested, dict):
            evidence = nested
        if normalized == "understanding":
            candidate_marked = (
                evidence.get("static_candidate_only") is True
                or isinstance(evidence.get("static_candidate_source"), dict)
                or isinstance(evidence.get("candidate_fields"), dict)
                or isinstance(evidence.get("candidate_navigation_evidence"), list)
            )
            return "candidate" if candidate_marked or evidence.get("human_verified") is not True else "verified"
        candidate_marked = evidence.get("human_verified") is not True
        return "candidate" if candidate_marked else "verified"

    def coding_evidence_summary(case_result: dict[str, Any]) -> dict[str, Any]:
        empty = {
            "present": False,
            "valid_json": False,
            "human_verified": False,
            "acceptance_scenarios": 0,
            "evaluation_count": 0,
            "calibrated_evaluation_count": 0,
            "purposes": [],
        }
        case_value = str(case_result.get("case", "")).strip()
        evidence_path_value = evidence_by_case.get(case_value.casefold())
        if not evidence_path_value:
            return empty
        evidence_path = Path(evidence_path_value)
        if not evidence_path.is_file():
            return empty
        summary = dict(empty)
        summary["present"] = True
        try:
            payload = json.loads(evidence_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return summary
        if not isinstance(payload, dict):
            return summary
        summary["valid_json"] = True
        summary["human_verified"] = payload.get("human_verified") is True
        scenarios = payload.get("acceptance_scenarios")
        if isinstance(scenarios, list):
            summary["acceptance_scenarios"] = sum(
                1 for item in scenarios if isinstance(item, str) and item.strip()
            )
        evaluation = payload.get("evaluation")
        if isinstance(evaluation, list):
            valid_evaluation = [item for item in evaluation if isinstance(item, dict)]
            summary["evaluation_count"] = len(valid_evaluation)
            summary["calibrated_evaluation_count"] = sum(
                1
                for item in valid_evaluation
                if isinstance(item.get("calibration"), dict)
                and item["calibration"].get("protocol")
                == CODING_EVALUATOR_CALIBRATION_PROTOCOL
            )
            summary["purposes"] = sorted(
                {
                    str(item.get("purpose", "")).strip().lower()
                    for item in valid_evaluation
                    if str(item.get("purpose", "")).strip().lower()
                    in {"acceptance", "regression"}
                }
            )
        return summary

    def action_for_blocker(blocker: str) -> str:
        value = blocker.casefold()
        if "reviewer is required" in value:
            return "assign_independent_reviewer"
        if "review notes are required" in value:
            return "record_independent_review_notes"
        if "baseline_evidence" in value or "baseline_review.evidence_source" in value:
            return "provide_candidate_baseline_evidence"
        if "candidate baseline" in value:
            return "confirm_candidate_baseline"
        if "review_packet" in value:
            return "repair_review_packet"
        if normalized == "understanding" and (
            "ground_truth" in value or "ground truth" in value
        ):
            return "provide_external_ground_truth"
        if normalized == "coding" and "coding_evidence" in value:
            return "provide_hidden_evaluator_manifest"
        if normalized == "coding" and "calibration" in value:
            return "calibrate_hidden_evaluators"
        return "resolve_review_blocker"

    cases: list[dict[str, Any]] = []
    for item in audit.get("case_results", []):
        if not isinstance(item, dict):
            continue
        blockers = [
            str(value).strip()
            for value in item.get("blockers", [])
            if str(value).strip()
        ]
        checklist = item.get("checklist")
        checklist_value = dict(checklist) if isinstance(checklist, dict) else {}
        task_analysis_review = item.get("task_analysis_review")
        task_analysis_value = (
            dict(task_analysis_review)
            if isinstance(task_analysis_review, dict)
            else {}
        )
        coding_evidence_value = (
            coding_evidence_summary(item) if normalized == "coding" else {}
        )
        actions: list[str] = []
        for blocker in blockers:
            action = action_for_blocker(blocker)
            if action not in actions:
                actions.append(action)
        evidence_state = evidence_status(item)
        if evidence_state in {"missing", "invalid", "candidate"}:
            evidence_action = (
                "provide_external_ground_truth"
                if normalized == "understanding"
                else "provide_hidden_evaluator_manifest"
            )
            if evidence_action not in actions:
                actions.append(evidence_action)
        if normalized == "coding" and coding_evidence_value:
            coding_actions: list[str] = []
            if coding_evidence_value.get("acceptance_scenarios", 0) < 1:
                coding_actions.append("record_acceptance_scenario")
            purposes = set(coding_evidence_value.get("purposes", []))
            if "acceptance" not in purposes:
                coding_actions.append("record_hidden_acceptance_evaluator")
            if "regression" not in purposes:
                coding_actions.append("record_hidden_regression_evaluator")
            malformed_evaluator = any(
                (
                    "fixture" in blocker.casefold()
                    or blocker.casefold().startswith("evaluation ")
                    or "coding evidence" in blocker.casefold()
                )
                and "both acceptance and regression" not in blocker.casefold()
                for blocker in blockers
            )
            if (
                not coding_actions
                and coding_evidence_value.get("human_verified") is not True
            ):
                coding_actions.append(
                    "repair_hidden_evaluator_manifest"
                    if malformed_evaluator
                    else "finalize_hidden_evaluator_manifest"
                )
            if coding_actions:
                actions = [
                    action
                    for action in actions
                    if action
                    not in {
                        "provide_hidden_evaluator_manifest",
                        "resolve_review_blocker",
                    }
                ]
                metadata_actions = {
                    "assign_independent_reviewer",
                    "record_independent_review_notes",
                    "provide_candidate_baseline_evidence",
                    "confirm_candidate_baseline",
                }
                insertion = 0
                while insertion < len(actions) and actions[insertion] in metadata_actions:
                    insertion += 1
                for action in reversed(coding_actions):
                    if action not in actions:
                        actions.insert(insertion, action)
        if checklist_value and checklist_value.get("complete") is not True:
            if checklist_value.get("pending", 0) or checklist_value.get("missing_evidence", 0):
                if "complete_review_checklist" not in actions:
                    actions.append("complete_review_checklist")
        if task_analysis_value.get("required") and task_analysis_value.get("complete") is not True:
            if (
                task_analysis_value.get("invalid", 0)
                or task_analysis_value.get("missing_dimensions")
                or task_analysis_value.get("missing_evidence", 0)
            ):
                action = "repair_task_analysis_review" if task_analysis_value.get("invalid", 0) else "complete_task_analysis_review"
                if action not in actions:
                    actions.append(action)
        if not actions and item.get("ready") is True:
            actions.append("ready_for_review_batch")
        cases.append(
            {
                "index": item.get("index"),
                "name": str(item.get("name", "")).strip(),
                "ready": bool(item.get("ready") is True),
                "blockers": blockers,
                "actions": actions,
                "checklist": checklist_value,
                "task_analysis_review": task_analysis_value,
                "coding_evidence": coding_evidence_value,
                "evidence_status": evidence_state,
                "packet_audit": dict(item.get("packet_audit", {})),
            }
        )

    if case_name is not None:
        requested_name = str(case_name).strip()
        if not requested_name:
            raise ConfigError("Review progress case name must not be empty")
        matching = [item for item in cases if item["name"] == requested_name]
        if not matching:
            available = ", ".join(item["name"] for item in cases[:8])
            suffix = f"; available: {available}" if available else ""
            raise ConfigError(
                f"Review progress case was not found: {requested_name}{suffix}"
            )
        cases = matching

    plan_complete = bool(audit.get("complete") is True)
    plan_blockers = list(audit.get("plan_blockers", []))
    selected_complete = not plan_blockers and bool(cases) and all(item["ready"] for item in cases)
    blocked = [item for item in cases if not item["ready"]]
    next_case = blocked[0] if blocked else (cases[0] if cases else None)
    next_action = (
        next_case["actions"][0]
        if isinstance(next_case, dict) and next_case.get("actions")
        else None
    )
    if plan_blockers:
        next_action = "repair_review_plan"
    result = {
        "protocol": "myagent-benchmark-review-progress-v1",
        "kind": normalized,
        "plan": str(plan_file),
        "cases": len(cases),
        "ready_cases": sum(1 for item in cases if item["ready"]),
        "blocked_cases": len(blocked),
        # ``complete`` retains the whole-plan meaning for compatibility.  The
        # selected status is separate so a filtered view cannot confuse a
        # ready case with a fully reviewed plan.
        "complete": plan_complete,
        "plan_complete": plan_complete,
        "selected_complete": selected_complete,
        "case_filter": str(case_name).strip() if case_name is not None else None,
        "next_case": next_case["name"] if isinstance(next_case, dict) else None,
        "next_action": next_action,
        "plan_blockers": plan_blockers,
        "allow_incomplete_candidate": bool(allow_incomplete_candidate),
        "navigation_only_incomplete": audit.get("navigation_only_incomplete") is True,
        "cases_detail": cases,
        "mutated": False,
    }
    if not result["complete"] and not cases:
        result["next_action"] = "repair_review_plan"
    return result


def record_review_workspace_metadata(
    workspace_directory: str | Path,
    *,
    case_name: str,
    reviewer: str,
    notes: str,
    baseline_evidence: str | Path | None = None,
    confirm_candidate_baseline: bool = False,
) -> dict[str, Any]:
    """Atomically record reviewer metadata for one editable workspace case.

    This command deliberately changes only the reviewer plan.  Ground Truth,
    coding evaluators, and ``human_verified`` remain reviewer-authored inputs;
    the workspace audit is run before and after the update so a broken or
    rebinding workspace cannot be used as a shortcut around the evidence gate.
    """

    root = Path(workspace_directory).resolve()
    requested_name = str(case_name).strip()
    reviewer_name = str(reviewer).strip()
    review_notes = str(notes).strip()
    if not requested_name:
        raise ConfigError("Review workspace case name must not be empty")
    if not reviewer_name:
        raise ConfigError("Review workspace reviewer must not be empty")
    if not review_notes:
        raise ConfigError("Review workspace notes must not be empty")

    before = audit_review_workspace(root)
    if before.get("integrity_passed") is not True:
        reasons = [str(item) for item in before.get("blockers", []) if str(item)]
        raise ConfigError(
            "Review workspace integrity is not valid: "
            + "; ".join(reasons[:8])
        )
    manifest_path = root / "workspace-manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load review workspace manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ConfigError("Review workspace manifest must be an object")
    editable_value = str(manifest.get("editable_plan", "")).strip()
    editable_plan = (root / editable_value).resolve() if editable_value else None
    if editable_plan is None or not editable_plan.is_file():
        raise ConfigError("Review workspace editable plan is missing")
    try:
        raw_plan = json.loads(editable_plan.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load editable review plan {editable_plan}: {exc}") from exc
    if not isinstance(raw_plan, dict) or not isinstance(raw_plan.get("cases"), list):
        raise ConfigError("Editable review plan must contain a cases array")
    matches: list[tuple[int, dict[str, Any], dict[str, Any], Path]] = []
    for index, entry in enumerate(raw_plan["cases"]):
        if not isinstance(entry, dict):
            continue
        case_value = str(entry.get("case", "")).strip()
        case_path = Path(case_value)
        if not case_path.is_absolute():
            case_path = (editable_plan.parent / case_path).resolve()
        try:
            case_payload = json.loads(case_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Cannot load review workspace case {case_path}: {exc}") from exc
        if not isinstance(case_payload, dict):
            raise ConfigError(f"Review workspace case must be an object: {case_path}")
        if str(case_payload.get("name", "")).strip().casefold() == requested_name.casefold():
            matches.append((index, entry, case_payload, case_path))
    if not matches:
        raise ConfigError(f"Review workspace case was not found: {requested_name}")
    if len(matches) != 1:
        raise ConfigError(f"Review workspace case is duplicated: {requested_name}")

    index, entry, case_payload, matched_case_path = matches[0]
    canonical_name = str(case_payload.get("name", "")).strip()
    prepared_by = str(case_payload.get("prepared_by", "")).strip()
    if prepared_by and prepared_by.casefold() == reviewer_name.casefold():
        raise ConfigError("Review workspace reviewer must differ from prepared_by")
    candidate_required = _candidate_baseline_confirmation_required(case_payload)
    if candidate_required and not confirm_candidate_baseline:
        raise ConfigError(
            "candidate baseline requires --confirm-candidate-baseline after checking "
            "the issue, PR, and pre-fix reproduction"
        )
    if candidate_required and baseline_evidence is None:
        raise ConfigError(
            "candidate baseline requires --baseline-evidence with a hash-bound "
            "pre-fix reproduction"
        )
    if not candidate_required and (
        confirm_candidate_baseline or baseline_evidence is not None
    ):
        raise ConfigError(
            "--confirm-candidate-baseline and --baseline-evidence are only valid for "
            "a candidate-backed case"
        )

    baseline_evidence_path: Path | None = None
    if candidate_required and baseline_evidence is not None:
        supplied = Path(baseline_evidence)
        baseline_evidence_path = (
            supplied if supplied.is_absolute() else root / supplied
        ).resolve()
        bound_value = str(entry.get("baseline_evidence", "")).strip()
        if bound_value:
            bound_path = Path(bound_value)
            bound_path = (
                bound_path if bound_path.is_absolute() else editable_plan.parent / bound_path
            ).resolve()
            if bound_path != baseline_evidence_path:
                raise ConfigError(
                    "--baseline-evidence must match the candidate evidence path bound "
                    "in the review workspace"
                )
        repository = _case_repository(case_payload, matched_case_path.parent)
        _load_candidate_baseline_evidence(
            baseline_evidence_path,
            case=case_payload,
            reviewer=reviewer_name,
            repository=repository,
        )

    updated = dict(entry)
    updated["reviewer"] = reviewer_name
    updated["notes"] = review_notes
    updated["reviewed_at"] = date.today().isoformat()
    if candidate_required:
        updated["confirm_candidate_baseline"] = True
        assert baseline_evidence_path is not None
        try:
            stored_baseline_path = baseline_evidence_path.relative_to(editable_plan.parent)
        except ValueError:
            updated["baseline_evidence"] = str(baseline_evidence_path)
        else:
            updated["baseline_evidence"] = stored_baseline_path.as_posix()
    else:
        updated.pop("confirm_candidate_baseline", None)
        updated.pop("baseline_evidence", None)
    raw_plan["cases"][index] = updated
    _write_json(raw_plan, editable_plan)

    after = audit_review_workspace(root)
    matching_blockers = [
        str(item)
        for item in after.get("review_blockers", [])
        if str(item).startswith(f"{canonical_name}:")
    ]
    return {
        "workspace": str(root),
        "case": canonical_name,
        "reviewer": reviewer_name,
        "reviewed_at": updated["reviewed_at"],
        "candidate_baseline_confirmed": candidate_required,
        "baseline_evidence": (
            str(baseline_evidence_path) if baseline_evidence_path is not None else None
        ),
        "baseline_evidence_sha256": (
            _path_digest(baseline_evidence_path)
            if baseline_evidence_path is not None
            else None
        ),
        "evidence_written": False,
        "human_verified_written": False,
        "ready": bool(after.get("integrity_passed") is True and not matching_blockers),
        "remaining_case_blockers": matching_blockers,
        "audit": after,
    }


def capture_review_workspace_candidate_baseline(
    workspace_directory: str | Path,
    *,
    case_name: str,
    reviewer: str,
    program: str,
    arguments: Sequence[str] = (),
    expected_exit_code: int | None = None,
    expected_behavior: str,
    observed_behavior: str,
    issue_checked: bool = False,
    fix_checked: bool = False,
    reproduced: bool = False,
    timeout_seconds: int = 300,
    temporary_directory: str | Path | None = None,
) -> dict[str, Any]:
    """Run and record a candidate case's pre-fix reproduction.

    The command is executed from a disposable checkout materialized from the
    case's pinned ``base_ref``.  The source repository and reviewer workspace
    case remain untouched except for the external baseline manifest and its
    command-output artifact.  This helper deliberately does not set
    ``baseline_review.confirmed`` or any human-verification field: a reviewer
    must still inspect the issue/fix and explicitly confirm the evidence with
    ``record-review-metadata``.  ``temporary_directory`` can place the
    disposable checkout on a volume with sufficient free space; it is never
    used for evidence output.
    """

    root = Path(workspace_directory).resolve()
    requested_name = str(case_name).strip()
    reviewer_name = str(reviewer).strip()
    command_program = str(program).strip()
    command_args = tuple(str(value) for value in arguments)
    expected_text = str(expected_behavior).strip()
    observed_text = str(observed_behavior).strip()
    if not requested_name:
        raise ConfigError("Review workspace case name must not be empty")
    if not reviewer_name:
        raise ConfigError("Baseline capture reviewer must not be empty")
    if not command_program:
        raise ConfigError("Baseline capture program must not be empty")
    if not expected_text or not observed_text:
        raise ConfigError(
            "Baseline capture requires expected and observed behavior descriptions"
        )
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, int)
        or timeout_seconds < 1
        or timeout_seconds > 86_400
    ):
        raise ConfigError("Baseline capture timeout_seconds must be between 1 and 86400")
    if expected_exit_code is not None and (
        isinstance(expected_exit_code, bool) or not isinstance(expected_exit_code, int)
    ):
        raise ConfigError("Baseline capture expected_exit_code must be an integer")
    if not isinstance(issue_checked, bool) or not isinstance(fix_checked, bool):
        raise ConfigError("Baseline capture issue_checked and fix_checked must be booleans")
    if not isinstance(reproduced, bool):
        raise ConfigError("Baseline capture reproduced must be a boolean")

    before = audit_review_workspace(root)
    if before.get("integrity_passed") is not True:
        reasons = [str(item) for item in before.get("blockers", []) if str(item)]
        raise ConfigError(
            "Review workspace integrity is not valid: " + "; ".join(reasons[:8])
        )
    if str(before.get("kind", "")).strip().lower() not in {"understanding", "coding"}:
        raise ConfigError("Baseline capture requires an Understanding or Coding review workspace")

    manifest_path = root / "workspace-manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load review workspace manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ConfigError("Review workspace manifest must be an object")
    editable_value = str(manifest.get("editable_plan", "")).strip()
    editable_plan = (root / editable_value).resolve() if editable_value else None
    if editable_plan is None or not editable_plan.is_file():
        raise ConfigError("Review workspace editable plan is missing")
    try:
        plan = json.loads(editable_plan.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load editable review plan {editable_plan}: {exc}") from exc
    entries = plan.get("cases") if isinstance(plan, dict) else None
    if not isinstance(entries, list):
        raise ConfigError("Editable review plan must contain a cases array")

    matches: list[tuple[dict[str, Any], dict[str, Any], Path]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        raw_case = str(entry.get("case", "")).strip()
        if not raw_case:
            continue
        case_path = Path(raw_case)
        if not case_path.is_absolute():
            case_path = (editable_plan.parent / case_path).resolve()
        try:
            case_payload = json.loads(case_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Cannot load review workspace case {case_path}: {exc}") from exc
        if not isinstance(case_payload, dict):
            raise ConfigError(f"Review workspace case must be an object: {case_path}")
        if str(case_payload.get("name", "")).strip().casefold() == requested_name.casefold():
            matches.append((entry, case_payload, case_path))
    if not matches:
        raise ConfigError(f"Review workspace case was not found: {requested_name}")
    if len(matches) != 1:
        raise ConfigError(f"Review workspace case is duplicated: {requested_name}")
    entry, case_payload, case_path = matches[0]
    if not _candidate_baseline_confirmation_required(case_payload):
        raise ConfigError("Baseline capture requires a candidate-backed case")
    baseline_value = str(entry.get("baseline_evidence", "")).strip()
    if not baseline_value:
        raise ConfigError("Review workspace baseline evidence path is missing")
    baseline_path = Path(baseline_value)
    if not baseline_path.is_absolute():
        baseline_path = (editable_plan.parent / baseline_path).resolve()
    try:
        baseline_path.relative_to(root)
    except ValueError as exc:
        raise ConfigError("Baseline evidence path escapes the review workspace") from exc
    if not baseline_path.is_file():
        raise ConfigError(f"Baseline evidence manifest is missing: {baseline_path}")
    plan_digest = _path_digest(editable_plan)
    case_digest = _path_digest(case_path)
    baseline_digest = _path_digest(baseline_path)
    if not plan_digest or not case_digest or not baseline_digest:
        raise ConfigError("Baseline capture inputs must be readable and hashable")
    repository = _case_repository(case_payload, case_path.parent)
    # A repository outside the workspace is expected.  It must still be a
    # real directory and the pinned base commit must be a full SHA.
    if not repository.is_dir():
        raise ConfigError(f"Benchmark repository does not exist: {repository}")
    temporary_root_parent = _prepare_review_temporary_directory(
        temporary_directory, [repository]
    )
    try:
        baseline_path.relative_to(repository)
    except ValueError:
        pass
    else:
        raise ConfigError("Baseline evidence manifest must be outside the benchmark repository")
    base_ref = pinned_commit_sha(case_payload.get("base_ref"), "case.base_ref")
    candidate_source = case_payload.get("candidate_source")
    if not isinstance(candidate_source, Mapping):
        raise ConfigError("Candidate baseline case source is invalid")
    repository_markers = {
        str(repository).casefold(),
        repository.as_posix().casefold(),
        str(repository).replace("\\", "/").casefold(),
    }
    for argument in command_args:
        # Explicit argv avoids shell injection, but an argument can still hand
        # the reproduction command an absolute path back to the live source
        # repository. Reject both a bare path and common ``--option=PATH``
        # forms before the command is started.
        folded_argument = argument.casefold()
        if any(marker and marker in folded_argument for marker in repository_markers):
            raise ConfigError(
                "Baseline reproduction arguments must not reference the live benchmark repository"
            )
        candidates = [argument]
        if "=" in argument:
            candidates.append(argument.split("=", 1)[1])
        for candidate in candidates:
            if not candidate or candidate.startswith("-") and "=" not in candidate:
                continue
            try:
                possible_path = Path(candidate).expanduser()
            except (OSError, ValueError):
                continue
            if not possible_path.is_absolute():
                continue
            try:
                possible_path.resolve().relative_to(repository)
            except ValueError:
                continue
            raise ConfigError(
                "Baseline reproduction arguments must not reference the live benchmark repository"
            )
    existing = json.loads(baseline_path.read_text(encoding="utf-8"))
    if not isinstance(existing, dict):
        raise ConfigError("Baseline evidence manifest must be an object")
    existing_reviewer = str(existing.get("reviewer", "")).strip()
    if existing_reviewer and existing_reviewer.casefold() != reviewer_name.casefold():
        raise ConfigError("Baseline evidence is already bound to a different reviewer")
    existing_reproduction = existing.get("pre_fix_reproduction")
    if isinstance(existing_reproduction, Mapping) and existing_reproduction.get("artifacts"):
        raise ConfigError("Baseline evidence already contains a captured artifact; review it before recapturing")
    if isinstance(existing_reproduction, Mapping) and existing_reproduction.get("reproduced") is True:
        raise ConfigError("Baseline evidence already records a reproduction; review it before recapturing")
    issue_checked = issue_checked or existing.get("issue_checked") is True
    fix_checked = fix_checked or existing.get("fix_checked") is True

    git_executable = resolve_executable("git", excluded_roots=(repository,))
    if git_executable is None:
        raise ConfigError("Git executable is unavailable for baseline capture")
    taskkill_executable = resolve_executable("taskkill", excluded_roots=(repository,))
    environment = sanitized_environment()
    _preflight_review_storage(
        git=git_executable,
        repository=repository,
        base_ref=base_ref,
        env=environment,
        temporary_root=temporary_root_parent,
    )
    temporary_root = Path(
        tempfile.mkdtemp(
            prefix="myagent-baseline-capture-",
            dir=(str(temporary_root_parent) if temporary_root_parent is not None else None),
        )
    )
    worktree = temporary_root / "worktree"
    worktree_method: str | None = None
    result = None
    try:
        worktree_method = materialize_pinned_worktree(
            git=git_executable,
            repository=repository,
            base_ref=base_ref,
            destination=worktree,
            env=environment,
        )
        spec = ProcessSpec(
            name=f"baseline-{requested_name}",
            program=command_program,
            args=command_args,
            timeout_seconds=timeout_seconds,
            purpose="baseline_reproduction",
        )
        result = _run_process(
            spec,
            worktree,
            {"workspace": str(worktree)},
            environment=environment,
            excluded_roots=(repository, worktree),
            taskkill_executable=taskkill_executable,
        )
    finally:
        cleanup_pinned_worktree(
            git=git_executable,
            repository=repository,
            destination=worktree,
            method=worktree_method,
            env=environment,
        )
        shutil.rmtree(temporary_root, ignore_errors=True)
    assert result is not None
    if expected_exit_code is not None and result.exit_code != expected_exit_code:
        raise ConfigError(
            "Baseline reproduction exit code did not match the expected value: "
            f"expected {expected_exit_code}, observed {result.exit_code}"
        )
    if reproduced and result.exit_code is None:
        raise ConfigError("A reproduced baseline must have a concrete process exit code")

    artifact_directory = baseline_path.parent / "artifacts"
    artifact_path = artifact_directory / f"{requested_name}-command-output.txt"
    if artifact_path.exists():
        raise ConfigError(f"Baseline output artifact already exists: {artifact_path}")
    if (
        _path_digest(editable_plan) != plan_digest
        or _path_digest(case_path) != case_digest
        or _path_digest(baseline_path) != baseline_digest
    ):
        raise ConfigError(
            "Review workspace inputs changed during baseline capture; discard the run and retry"
        )
    artifact_directory.mkdir(parents=True, exist_ok=True)
    artifact_temporary: Path | None = None
    try:
        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{artifact_path.name}.",
            suffix=".tmp",
            dir=str(artifact_directory),
        )
        artifact_temporary = Path(temporary_name)
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(result.output)
        os.replace(artifact_temporary, artifact_path)
        artifact_temporary = None
    finally:
        if artifact_temporary is not None:
            try:
                artifact_temporary.unlink()
            except OSError:
                pass
    artifact_digest = _path_digest(artifact_path)
    if artifact_digest is None:
        raise ConfigError(f"Unable to hash baseline output artifact: {artifact_path}")
    try:
        artifact_relative = artifact_path.relative_to(baseline_path.parent).as_posix()
    except ValueError as exc:
        raise ConfigError("Baseline output artifact must remain beside the evidence manifest") from exc

    updated = dict(existing)
    updated.update(
        {
            "protocol": CANDIDATE_BASELINE_EVIDENCE_PROTOCOL,
            "case": str(case_payload.get("name", "")).strip(),
            "base_ref": base_ref,
            "reviewer": reviewer_name,
            "reviewed_at": date.today().isoformat(),
            "issue": str(candidate_source.get("issue", "")).strip(),
            "fix_reference": _candidate_fix_reference(candidate_source),
            "issue_checked": issue_checked,
            "fix_checked": fix_checked,
            "capture": {
                "protocol": "myagent-candidate-baseline-capture-v1",
                "worktree_method": worktree_method,
                "expected_exit_code": expected_exit_code,
                "observed_exit_code": result.exit_code,
                "observed_passed": result.passed,
                "captured_at": date.today().isoformat(),
            },
            "pre_fix_reproduction": {
                "reproduced": reproduced,
                "command": [command_program, *command_args],
                "exit_code": result.exit_code,
                "expected_behavior": expected_text,
                "observed_behavior": observed_text,
                "artifacts": [
                    {
                        "kind": "command_output",
                        "path": artifact_relative,
                        "sha256": artifact_digest,
                    }
                ],
            },
        }
    )
    _write_json(updated, baseline_path)
    return {
        "workspace": str(root),
        "case": str(case_payload.get("name", "")).strip(),
        "baseline_evidence": str(baseline_path),
        "artifact": str(artifact_path),
        "artifact_sha256": artifact_digest,
        "base_ref": base_ref,
        "command": [command_program, *command_args],
        "exit_code": result.exit_code,
        "observed_passed": result.passed,
        "reproduced": reproduced,
        "human_verified_written": False,
        "baseline_confirmed": False,
        "audit": audit_review_workspace(root),
    }


def write_review_workspace_candidate_baseline_capture_plan(
    workspace_directory: str | Path,
    output_path: str | Path,
    *,
    reviewer: str = "",
) -> Path:
    """Write an unfilled per-case baseline capture specification.

    The generated file is a navigation aid for a human reviewer.  It contains
    case identities and immutable workspace bindings, while command, behavior,
    reproduction, and review fields remain empty or false.  It therefore cannot
    be consumed as evidence until the reviewer supplies those fields and the
    batch capture command records real output artifacts.
    """

    root = Path(workspace_directory).resolve()
    destination = Path(output_path).resolve()
    reviewer_name = str(reviewer).strip()
    if destination.exists():
        raise ConfigError(f"Baseline capture plan already exists: {destination}")
    audit = audit_review_workspace(root)
    if audit.get("integrity_passed") is not True:
        reasons = [str(item) for item in audit.get("blockers", []) if str(item)]
        raise ConfigError("Review workspace integrity is not valid: " + "; ".join(reasons[:8]))
    if str(audit.get("kind", "")).strip().lower() not in {"understanding", "coding"}:
        raise ConfigError("Baseline capture plan requires an Understanding or Coding review workspace")
    manifest_path = root / "workspace-manifest.json"
    try:
        workspace_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load review workspace manifest {manifest_path}: {exc}") from exc
    if not isinstance(workspace_manifest, dict):
        raise ConfigError("Review workspace manifest must be an object")
    editable_value = str(workspace_manifest.get("editable_plan", "")).strip()
    editable_plan = (root / editable_value).resolve() if editable_value else None
    if editable_plan is None or not editable_plan.is_file():
        raise ConfigError("Review workspace editable plan is missing")
    try:
        plan = json.loads(editable_plan.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load editable review plan {editable_plan}: {exc}") from exc
    entries = plan.get("cases") if isinstance(plan, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ConfigError("Editable review plan must contain a non-empty cases array")
    cases: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ConfigError("Editable review plan contains an invalid case entry")
        case_value = str(entry.get("case", "")).strip()
        case_path = Path(case_value)
        if not case_path.is_absolute():
            case_path = (editable_plan.parent / case_path).resolve()
        try:
            case = json.loads(case_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Cannot load review workspace case {case_path}: {exc}") from exc
        if not isinstance(case, dict):
            raise ConfigError(f"Review workspace case must be an object: {case_path}")
        name = str(case.get("name", "")).strip()
        if not name:
            raise ConfigError(f"Review workspace case has no name: {case_path}")
        if name.casefold() in seen:
            raise ConfigError(f"Review workspace case is duplicated: {name}")
        seen.add(name.casefold())
        if not _candidate_baseline_confirmation_required(case):
            raise ConfigError(f"Baseline capture plan requires a candidate-backed case: {name}")
        repository = _case_repository(case, case_path.parent)
        if not repository.is_dir():
            raise ConfigError(f"Benchmark repository does not exist for {name}: {repository}")
        try:
            destination.relative_to(repository)
        except ValueError:
            pass
        else:
            raise ConfigError(f"Baseline capture plan must remain outside benchmark repository: {destination}")
        cases.append(
            {
                "case_name": name,
                "reviewer": reviewer_name,
                "program": "",
                "arguments": [],
                "expected_exit_code": None,
                "expected_behavior": "",
                "observed_behavior": "",
                "issue_checked": False,
                "fix_checked": False,
                "reproduced": False,
                "timeout_seconds": 300,
            }
        )
    plan_digest = _path_digest(editable_plan)
    manifest_digest = _path_digest(manifest_path)
    if not plan_digest or not manifest_digest:
        raise ConfigError("Review workspace bindings must be readable and hashable")
    payload = {
        "protocol": CANDIDATE_BASELINE_CAPTURE_PLAN_PROTOCOL,
        "workspace": str(root),
        "kind": str(audit.get("kind", "")).strip().lower(),
        "workspace_manifest_sha256": manifest_digest,
        "editable_plan": str(editable_plan),
        "editable_plan_sha256": plan_digest,
        "human_verified_written": False,
        "baseline_confirmed": False,
        "captures": cases,
    }
    _write_json(payload, destination, exclusive=True)
    return destination


def audit_review_workspace_candidate_baseline_capture_plan(
    workspace_directory: str | Path,
    specification_path: str | Path,
    *,
    require_complete: bool = False,
) -> dict[str, Any]:
    """Audit a candidate baseline capture plan without executing commands.

    The capture plan is reviewer input, not evidence.  This read-only audit
    checks its immutable workspace bindings and reports missing per-case
    command/behavior fields before ``capture-review-baseline-batch`` can
    start a subprocess.  It deliberately does not inspect a command's
    output, set confirmation flags, or mark a case reproduced.
    """

    root = Path(workspace_directory).resolve()
    specification = Path(specification_path).resolve()
    blockers: list[str] = []
    case_results: list[dict[str, Any]] = []
    payload: Mapping[str, Any] | None = None

    if not root.is_dir():
        raise ConfigError(f"Review workspace directory does not exist: {root}")
    if not specification.is_file():
        raise ConfigError(f"Baseline capture specification does not exist: {specification}")
    try:
        loaded = json.loads(specification.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load baseline capture specification {specification}: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ConfigError("Baseline capture specification must be a JSON object")
    payload = loaded
    if payload.get("protocol") != CANDIDATE_BASELINE_CAPTURE_PLAN_PROTOCOL:
        blockers.append("unsupported baseline capture plan protocol")

    workspace_audit = audit_review_workspace(root)
    if workspace_audit.get("integrity_passed") is not True:
        blockers.extend(
            f"workspace: {value}"
            for value in workspace_audit.get("blockers", [])
            if str(value).strip()
        )
    expected_kind = str(workspace_audit.get("kind", "")).strip().lower()
    declared_kind = str(payload.get("kind", "")).strip().lower()
    if declared_kind != expected_kind:
        blockers.append("capture plan kind does not match the review workspace")
    if str(payload.get("workspace", "")).strip() != str(root):
        blockers.append("capture plan workspace binding does not match the review workspace")

    manifest_path = root / "workspace-manifest.json"
    editable_plan: Path | None = None
    manifest_digest = _path_digest(manifest_path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        manifest = None
    if isinstance(manifest, dict):
        editable_value = str(manifest.get("editable_plan", "")).strip()
        if editable_value:
            editable_plan = (root / editable_value).resolve()
    if str(payload.get("workspace_manifest_sha256", "")).strip().lower() != str(manifest_digest or "").lower():
        blockers.append("capture plan workspace manifest hash is stale or invalid")
    declared_editable = str(payload.get("editable_plan", "")).strip()
    editable_digest = _path_digest(editable_plan) if editable_plan is not None else None
    if editable_plan is None or not editable_plan.is_file():
        blockers.append("review workspace editable plan is missing")
    elif declared_editable and Path(declared_editable).resolve() != editable_plan:
        blockers.append("capture plan editable plan binding does not match the workspace")
    if str(payload.get("editable_plan_sha256", "")).strip().lower() != str(editable_digest or "").lower():
        blockers.append("capture plan editable plan hash is stale or invalid")

    raw_captures = payload.get("captures")
    if not isinstance(raw_captures, list) or not raw_captures:
        blockers.append("capture plan captures must be a non-empty array")
        raw_captures = []

    seen: set[str] = set()
    workspace_case_names: set[str] = set()
    if editable_plan is not None and editable_plan.is_file():
        try:
            editable_payload = json.loads(editable_plan.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            editable_payload = None
        if isinstance(editable_payload, Mapping):
            entries = editable_payload.get("cases")
            if isinstance(entries, list):
                for entry in entries:
                    if not isinstance(entry, Mapping):
                        continue
                    case_value = str(entry.get("case", "")).strip()
                    if not case_value:
                        continue
                    case_path = Path(case_value)
                    if not case_path.is_absolute():
                        case_path = (editable_plan.parent / case_path).resolve()
                    try:
                        case_payload = json.loads(case_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        continue
                    if isinstance(case_payload, Mapping):
                        case_name = str(case_payload.get("name", "")).strip()
                        if case_name:
                            workspace_case_names.add(case_name.casefold())
    if payload.get("human_verified_written") is True:
        blockers.append("capture plan must not claim human_verified_written=true")
    if payload.get("baseline_confirmed") is True:
        blockers.append("capture plan must not claim baseline_confirmed=true")

    for index, raw in enumerate(raw_captures, start=1):
        case_blockers: list[str] = []
        if not isinstance(raw, Mapping):
            case_results.append({"index": index, "case_name": "", "ready": False, "blockers": ["capture entry must be an object"]})
            continue
        case_name = str(raw.get("case_name", raw.get("case", ""))).strip()
        if not case_name:
            case_blockers.append("case_name is required")
        elif case_name.casefold() in seen:
            case_blockers.append("case_name is duplicated")
        else:
            seen.add(case_name.casefold())
            if workspace_case_names and case_name.casefold() not in workspace_case_names:
                case_blockers.append("case_name is not present in the review workspace")
        reviewer = str(raw.get("reviewer", "")).strip()
        program = str(raw.get("program", "")).strip()
        if not reviewer:
            case_blockers.append("reviewer is required")
        if not program:
            case_blockers.append("program is required")
        arguments = raw.get("arguments", raw.get("args", []))
        if isinstance(arguments, (str, bytes, bytearray)) or not isinstance(arguments, Sequence):
            case_blockers.append("arguments must be an array")
        expected_exit_code = raw.get("expected_exit_code")
        if expected_exit_code is not None and (
            isinstance(expected_exit_code, bool) or not isinstance(expected_exit_code, int)
        ):
            case_blockers.append("expected_exit_code must be an integer or null")
        for field in ("expected_behavior", "observed_behavior"):
            if not str(raw.get(field, "")).strip():
                case_blockers.append(f"{field} is required")
        timeout_value = raw.get("timeout_seconds", 300)
        if isinstance(timeout_value, bool) or not isinstance(timeout_value, int) or not 1 <= timeout_value <= 86_400:
            case_blockers.append("timeout_seconds must be between 1 and 86400")
        for field in ("issue_checked", "fix_checked", "reproduced"):
            if not isinstance(raw.get(field, False), bool):
                case_blockers.append(f"{field} must be a boolean")
        case_results.append(
            {
                "index": index,
                "case_name": case_name,
                "ready": not case_blockers,
                "blockers": case_blockers,
                "has_program": bool(program),
                "argument_count": len(arguments) if isinstance(arguments, Sequence) and not isinstance(arguments, (str, bytes, bytearray)) else 0,
                "reproduced": raw.get("reproduced") is True,
            }
        )

    ready_cases = sum(1 for item in case_results if item.get("ready") is True)
    complete = not blockers and bool(case_results) and ready_cases == len(case_results)
    result = {
        "protocol": "myagent-candidate-baseline-capture-plan-audit-v1",
        "workspace": str(root),
        "specification": str(specification),
        "kind": expected_kind,
        "capture_plan_sha256": _path_digest(specification),
        "workspace_manifest_sha256": manifest_digest,
        "editable_plan_sha256": editable_digest,
        "cases": len(case_results),
        "ready_cases": ready_cases,
        "blocked_cases": len(case_results) - ready_cases,
        "complete": complete,
        "blockers": list(dict.fromkeys(blockers)),
        "case_results": case_results,
        "human_verified_written": payload.get("human_verified_written") is True,
        "baseline_confirmed": payload.get("baseline_confirmed") is True,
        "mutated": False,
    }
    if require_complete and not complete:
        reasons = [*result["blockers"]]
        reasons.extend(
            f"{item.get('case_name', '')}: {reason}"
            for item in case_results
            for reason in item.get("blockers", [])
        )
        raise ConfigError("Baseline capture plan is incomplete: " + "; ".join(reasons[:16]))
    return result


def capture_review_workspace_candidate_baseline_batch(
    workspace_directory: str | Path,
    specifications: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    *,
    status_path: str | Path | None = None,
    resume: bool = False,
    fail_fast: bool = False,
    temporary_directory: str | Path | None = None,
) -> dict[str, Any]:
    """Capture several candidate baselines with a durable, resumable ledger.

    ``specifications`` is intentionally explicit: every case supplies its own
    reviewer, executable, argv, and expected behavior.  The helper writes the
    ledger atomically after each case, records failures without inventing
    evidence, and hashes every completed baseline manifest and output artifact.
    A resumed run accepts the ledger only when the workspace and immutable
    specification hash still match.  Completed cases are skipped after their
    hashes are checked; failed cases are retried.  ``temporary_directory`` is
    shared by each disposable checkout and must be outside every benchmark
    repository.
    """

    root = Path(workspace_directory).resolve()
    capture_plan_payload: Mapping[str, Any] | None = None
    raw_specifications: Any = specifications
    if isinstance(specifications, Mapping):
        capture_plan_payload = specifications
        raw_specifications = specifications.get("captures")
    if not isinstance(raw_specifications, Sequence) or isinstance(
        raw_specifications, (str, bytes, bytearray)
    ):
        raise ConfigError("Baseline capture specifications must be a sequence")

    normalized: list[dict[str, Any]] = []
    specification_errors: list[str] = []
    seen_names: set[str] = set()
    for index, raw in enumerate(raw_specifications):
        if not isinstance(raw, Mapping):
            raise ConfigError(f"Baseline capture specification {index + 1} must be an object")
        case_value = raw.get("case_name", raw.get("case"))
        case_name = str(case_value or "").strip()
        if not case_name:
            raise ConfigError(f"Baseline capture specification {index + 1} has no case name")
        folded = case_name.casefold()
        if folded in seen_names:
            raise ConfigError(f"Baseline capture case is duplicated: {case_name}")
        seen_names.add(folded)
        raw_args = raw.get("arguments", raw.get("args", ()))
        if raw_args is None:
            raw_args = ()
        if isinstance(raw_args, (str, bytes, bytearray)) or not isinstance(
            raw_args, Sequence
        ):
            raise ConfigError(f"Baseline capture arguments for {case_name} must be an array")
        expected_exit_code = raw.get("expected_exit_code")
        if expected_exit_code is not None and (
            isinstance(expected_exit_code, bool) or not isinstance(expected_exit_code, int)
        ):
            raise ConfigError(f"Baseline capture expected_exit_code for {case_name} must be an integer")
        normalized.append(
            {
                "case_name": case_name,
                "reviewer": str(raw.get("reviewer", "")).strip(),
                "program": str(raw.get("program", "")).strip(),
                "arguments": [str(value) for value in raw_args],
                "expected_exit_code": expected_exit_code,
                "expected_behavior": str(raw.get("expected_behavior", "")).strip(),
                "observed_behavior": str(raw.get("observed_behavior", "")).strip(),
                "issue_checked": raw.get("issue_checked", False),
                "fix_checked": raw.get("fix_checked", False),
                "reproduced": raw.get("reproduced", False),
                "timeout_seconds": raw.get("timeout_seconds", 300),
            }
        )
        prepared = normalized[-1]
        if not prepared["reviewer"]:
            specification_errors.append(
                f"Baseline capture reviewer must not be empty: {case_name}"
            )
        if not prepared["program"]:
            specification_errors.append(
                f"Baseline capture program must not be empty: {case_name}"
            )
        if not prepared["expected_behavior"] or not prepared["observed_behavior"]:
            specification_errors.append(
                f"Baseline capture requires expected and observed behavior descriptions: {case_name}"
            )
        timeout_value = prepared["timeout_seconds"]
        if (
            isinstance(timeout_value, bool)
            or not isinstance(timeout_value, int)
            or timeout_value < 1
            or timeout_value > 86_400
        ):
            specification_errors.append(
                f"Baseline capture timeout_seconds must be between 1 and 86400: {case_name}"
            )
        for field in ("issue_checked", "fix_checked", "reproduced"):
            if not isinstance(prepared[field], bool):
                specification_errors.append(
                    f"Baseline capture {field} must be a boolean: {case_name}"
                )
    if not normalized:
        raise ConfigError("Baseline capture batch must contain at least one specification")
    if specification_errors:
        raise ConfigError(
            "Baseline capture specification validation failed: "
            + "; ".join(specification_errors[:32])
        )

    before = audit_review_workspace(root)
    if before.get("integrity_passed") is not True:
        reasons = [str(item) for item in before.get("blockers", []) if str(item)]
        raise ConfigError(
            "Review workspace integrity is not valid: " + "; ".join(reasons[:8])
        )
    if str(before.get("kind", "")).strip().lower() not in {"understanding", "coding"}:
        raise ConfigError("Baseline capture requires an Understanding or Coding review workspace")

    # Resolve every requested case before the first subprocess starts.  A
    # batch must not leave early artifacts merely because a later case has a
    # missing candidate source, repository, or evidence binding.
    workspace_manifest_path = root / "workspace-manifest.json"
    try:
        workspace_manifest = json.loads(workspace_manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(
            f"Cannot load review workspace manifest {workspace_manifest_path}: {exc}"
        ) from exc
    if not isinstance(workspace_manifest, dict):
        raise ConfigError("Review workspace manifest must be an object")
    editable_value = str(workspace_manifest.get("editable_plan", "")).strip()
    editable_plan = (root / editable_value).resolve() if editable_value else None
    if editable_plan is None or not editable_plan.is_file():
        raise ConfigError("Review workspace editable plan is missing")
    try:
        editable_payload = json.loads(editable_plan.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load editable review plan {editable_plan}: {exc}") from exc
    entries = editable_payload.get("cases") if isinstance(editable_payload, dict) else None
    if not isinstance(entries, list):
        raise ConfigError("Editable review plan must contain a cases array")
    case_index: dict[str, tuple[dict[str, Any], dict[str, Any], Path]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        raw_case = str(entry.get("case", "")).strip()
        if not raw_case:
            continue
        case_path = Path(raw_case)
        if not case_path.is_absolute():
            case_path = (editable_plan.parent / case_path).resolve()
        try:
            case_payload = json.loads(case_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Cannot load review workspace case {case_path}: {exc}") from exc
        if not isinstance(case_payload, dict):
            raise ConfigError(f"Review workspace case must be an object: {case_path}")
        canonical_name = str(case_payload.get("name", "")).strip()
        if not canonical_name:
            raise ConfigError(f"Review workspace case has no name: {case_path}")
        folded_name = canonical_name.casefold()
        if folded_name in case_index:
            raise ConfigError(f"Review workspace case is duplicated: {canonical_name}")
        case_index[folded_name] = (entry, case_payload, case_path)
    plan_digest = _path_digest(editable_plan)
    manifest_digest = _path_digest(workspace_manifest_path)
    if plan_digest is None or manifest_digest is None:
        raise ConfigError("Editable review plan must be readable and hashable")
    capture_plan_digest: str | None = None
    if capture_plan_payload is not None:
        if capture_plan_payload.get("protocol") != CANDIDATE_BASELINE_CAPTURE_PLAN_PROTOCOL:
            raise ConfigError("Baseline capture plan protocol is unsupported")
        capture_plan_digest = hashlib.sha256(
            json.dumps(
                capture_plan_payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        bound_workspace = str(capture_plan_payload.get("workspace", "")).strip()
        if bound_workspace != str(root):
            raise ConfigError("Baseline capture plan belongs to a different workspace")
        if str(capture_plan_payload.get("workspace_manifest_sha256", "")).strip() != manifest_digest:
            raise ConfigError("Baseline capture plan workspace manifest hash is stale or invalid")
        bound_editable_plan = str(capture_plan_payload.get("editable_plan", "")).strip()
        if bound_editable_plan:
            if Path(bound_editable_plan).resolve() != editable_plan:
                raise ConfigError("Baseline capture plan editable plan binding does not match the workspace")
        if str(capture_plan_payload.get("editable_plan_sha256", "")).strip() != plan_digest:
            raise ConfigError("Baseline capture plan editable plan hash is stale or invalid")
    preflight: dict[str, dict[str, Any]] = {}
    repositories: list[Path] = []
    storage_checks: list[tuple[Path, str]] = []
    for spec in normalized:
        case_name = spec["case_name"]
        found = case_index.get(case_name.casefold())
        if found is None:
            raise ConfigError(f"Review workspace case was not found: {case_name}")
        entry, case_payload, case_path = found
        if not _candidate_baseline_confirmation_required(case_payload):
            raise ConfigError(f"Baseline capture requires a candidate-backed case: {case_name}")
        baseline_value = str(entry.get("baseline_evidence", "")).strip()
        if not baseline_value:
            raise ConfigError(f"Review workspace baseline evidence path is missing: {case_name}")
        baseline_path = Path(baseline_value)
        if not baseline_path.is_absolute():
            baseline_path = (editable_plan.parent / baseline_path).resolve()
        try:
            baseline_path.relative_to(root)
        except ValueError as exc:
            raise ConfigError(f"Baseline evidence path escapes the review workspace: {case_name}") from exc
        if not baseline_path.is_file():
            raise ConfigError(f"Baseline evidence manifest is missing: {baseline_path}")
        repository = _case_repository(case_payload, case_path.parent)
        if not repository.is_dir():
            raise ConfigError(f"Benchmark repository does not exist for {case_name}: {repository}")
        try:
            baseline_path.relative_to(repository)
        except ValueError:
            pass
        else:
            raise ConfigError(f"Baseline evidence manifest is inside the benchmark repository: {case_name}")
        if repository not in repositories:
            repositories.append(repository)
        base_ref = pinned_commit_sha(case_payload.get("base_ref"), f"{case_name}.base_ref")
        storage_check = (repository, base_ref)
        if storage_check not in storage_checks:
            storage_checks.append(storage_check)
        if not isinstance(case_payload.get("candidate_source"), Mapping):
            raise ConfigError(f"Candidate baseline case source is invalid: {case_name}")
        preflight[case_name.casefold()] = {
            "case": case_path,
            "baseline": baseline_path,
            "repository": repository,
            "base_ref": base_ref,
            "case_sha256": _path_digest(case_path),
            "artifact": baseline_path.parent / "artifacts" / f"{case_name}-command-output.txt",
        }
        if preflight[case_name.casefold()]["case_sha256"] is None:
            raise ConfigError(f"Review workspace case must be readable and hashable: {case_name}")

    temporary_root_parent = _prepare_review_temporary_directory(
        temporary_directory, repositories
    )
    git_executable = resolve_executable("git", excluded_roots=repositories)
    if git_executable is None:
        raise ConfigError("Git executable is unavailable for baseline capture")
    environment = sanitized_environment()
    for repository, base_ref in storage_checks:
        _preflight_review_storage(
            git=git_executable,
            repository=repository,
            base_ref=base_ref,
            env=environment,
            temporary_root=temporary_root_parent,
        )

    ledger_path = (
        (root / "baseline-capture-status.json")
        if status_path is None
        else Path(status_path).resolve()
    )
    try:
        ledger_path.relative_to(root)
    except ValueError as exc:
        raise ConfigError("Baseline capture status path must remain inside the review workspace") from exc

    specification_digest = hashlib.sha256(
        json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()

    if resume:
        if not ledger_path.is_file():
            raise ConfigError(f"Cannot resume missing baseline capture status: {ledger_path}")
        try:
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Cannot load baseline capture status {ledger_path}: {exc}") from exc
        if not isinstance(ledger, dict):
            raise ConfigError("Baseline capture status must be an object")
        if ledger.get("protocol") != CANDIDATE_BASELINE_CAPTURE_BATCH_PROTOCOL:
            raise ConfigError("Baseline capture status protocol is unsupported")
        if str(ledger.get("workspace", "")).strip() != str(root):
            raise ConfigError("Baseline capture status belongs to a different workspace")
        if str(ledger.get("specification_sha256", "")).strip() != specification_digest:
            raise ConfigError("Baseline capture specifications changed; start a new batch")
        recorded_plan_digest = str(ledger.get("capture_plan_sha256", "")).strip()
        if recorded_plan_digest != (capture_plan_digest or ""):
            raise ConfigError("Baseline capture plan binding changed; start a new batch")
        ledger_cases = ledger.get("cases")
        if not isinstance(ledger_cases, list) or len(ledger_cases) != len(normalized):
            raise ConfigError("Baseline capture status cases do not match the specification")
        for item, spec in zip(ledger_cases, normalized):
            if not isinstance(item, dict) or str(item.get("case_name", "")).casefold() != spec["case_name"].casefold():
                raise ConfigError("Baseline capture status case order or identity changed")
    else:
        if ledger_path.exists():
            raise ConfigError(
                f"Baseline capture status already exists: {ledger_path}; use --resume or choose another status path"
            )
        existing_artifacts = [
            str(preflight[spec["case_name"].casefold()]["artifact"])
            for spec in normalized
            if preflight[spec["case_name"].casefold()]["artifact"].exists()
        ]
        if existing_artifacts:
            raise ConfigError(
                "Baseline output artifacts already exist before batch start: "
                + "; ".join(existing_artifacts[:8])
            )
        ledger = {
            "protocol": CANDIDATE_BASELINE_CAPTURE_BATCH_PROTOCOL,
            "workspace": str(root),
            "kind": str(before.get("kind", "")).strip().lower(),
            "specification_sha256": specification_digest,
            "capture_plan_sha256": capture_plan_digest,
            "editable_plan_sha256": plan_digest,
            "case_input_sha256": {
                spec["case_name"]: preflight[spec["case_name"].casefold()]["case_sha256"]
                for spec in normalized
            },
            "cases": [
                {
                    "case_name": item["case_name"],
                    "status": "pending",
                    "attempts": 0,
                    "artifact_sha256": None,
                    "baseline_evidence_sha256": None,
                }
                for item in normalized
            ],
            "failed_cases": [],
            "completed_cases": [],
            "human_verified_written": False,
            "baseline_confirmed": False,
            "complete": False,
        }
        _write_json(ledger, ledger_path, exclusive=True)

    if str(ledger.get("editable_plan_sha256", "")).strip() != plan_digest:
        raise ConfigError("Review workspace editable plan changed; start a new baseline capture batch")
    recorded_case_hashes = ledger.get("case_input_sha256")
    if not isinstance(recorded_case_hashes, Mapping):
        raise ConfigError("Baseline capture status is missing case input hashes")
    for spec in normalized:
        case_name = spec["case_name"]
        current_hash = preflight[case_name.casefold()]["case_sha256"]
        if recorded_case_hashes.get(case_name) != current_hash:
            raise ConfigError(f"Review workspace case changed; start a new baseline capture batch: {case_name}")
        item = next(
            (candidate for candidate in ledger["cases"] if isinstance(candidate, dict)
             and str(candidate.get("case_name", "")).casefold() == case_name.casefold()),
            None,
        )
        if item is None:
            raise ConfigError(f"Baseline capture status is missing case: {case_name}")
        if preflight[case_name.casefold()]["artifact"].exists() and item.get("status") != "completed":
            raise ConfigError(
                f"Baseline output artifact already exists for an incomplete case: {preflight[case_name.casefold()]['artifact']}"
            )

    def persist() -> None:
        _write_json(ledger, ledger_path)

    for index, spec in enumerate(normalized):
        item = ledger["cases"][index]
        if item.get("status") == "completed":
            artifact_value = str(item.get("artifact", "")).strip()
            baseline_value = str(item.get("baseline_evidence", "")).strip()
            artifact = Path(artifact_value) if artifact_value else None
            baseline = Path(baseline_value) if baseline_value else None
            if artifact is None or baseline is None or not artifact.is_file() or not baseline.is_file():
                raise ConfigError(
                    f"Baseline capture status hash audit failed for {spec['case_name']}: artifact or manifest is missing"
                )
            artifact_hash = _path_digest(artifact)
            baseline_hash = _path_digest(baseline)
            if artifact_hash != item.get("artifact_sha256") or baseline_hash != item.get("baseline_evidence_sha256"):
                raise ConfigError(
                    f"Baseline capture status hash audit failed for {spec['case_name']}"
                )
            continue

        item["status"] = "running"
        item["attempts"] = int(item.get("attempts", 0) or 0) + 1
        item.pop("error", None)
        persist()
        try:
            result = capture_review_workspace_candidate_baseline(
                root,
                case_name=spec["case_name"],
                reviewer=spec["reviewer"],
                program=spec["program"],
                arguments=spec["arguments"],
                expected_exit_code=spec["expected_exit_code"],
                expected_behavior=spec["expected_behavior"],
                observed_behavior=spec["observed_behavior"],
                issue_checked=spec["issue_checked"],
                fix_checked=spec["fix_checked"],
                reproduced=spec["reproduced"],
                timeout_seconds=spec["timeout_seconds"],
                temporary_directory=temporary_root_parent,
            )
            artifact = Path(str(result.get("artifact", ""))).resolve()
            baseline = Path(str(result.get("baseline_evidence", ""))).resolve()
            artifact_hash = _path_digest(artifact)
            baseline_hash = _path_digest(baseline)
            if not artifact_hash or not baseline_hash:
                raise ConfigError(
                    f"Baseline capture produced unhasheable evidence for {spec['case_name']}"
                )
            item.update(
                {
                    "status": "completed",
                    "artifact": str(artifact),
                    "baseline_evidence": str(baseline),
                    "artifact_sha256": artifact_hash,
                    "baseline_evidence_sha256": baseline_hash,
                    "result": {
                        key: result.get(key)
                        for key in (
                            "case",
                            "base_ref",
                            "command",
                            "exit_code",
                            "observed_passed",
                            "reproduced",
                            "human_verified_written",
                            "baseline_confirmed",
                        )
                    },
                }
            )
        except Exception as exc:
            item["status"] = "failed"
            item["error"] = f"{type(exc).__name__}: {exc}"
            persist()
            if fail_fast:
                break
        persist()

    completed = [
        str(item.get("case_name", ""))
        for item in ledger["cases"]
        if item.get("status") == "completed"
    ]
    failed = [
        {
            "case_name": str(item.get("case_name", "")),
            "error": str(item.get("error", "Baseline capture failed")),
        }
        for item in ledger["cases"]
        if item.get("status") == "failed"
    ]
    pending = [
        str(item.get("case_name", ""))
        for item in ledger["cases"]
        if item.get("status") not in {"completed", "failed"}
    ]
    ledger["completed_cases"] = completed
    ledger["failed_cases"] = failed
    ledger["complete"] = len(completed) == len(normalized)
    ledger["human_verified_written"] = False
    ledger["baseline_confirmed"] = False
    persist()
    return {
        "protocol": CANDIDATE_BASELINE_CAPTURE_BATCH_PROTOCOL,
        "workspace": str(root),
        "status": str(ledger_path),
        "specification_sha256": specification_digest,
        "capture_plan_sha256": capture_plan_digest,
        "completed_cases": completed,
        "failed_cases": failed,
        "pending_cases": pending,
        "complete": bool(ledger["complete"]),
        "human_verified_written": False,
        "baseline_confirmed": False,
        "resumed": bool(resume),
    }


def _coding_review_workspace_case(
    workspace_directory: str | Path,
    case_name: str,
) -> tuple[
    Path,
    Path,
    dict[str, Any],
    dict[str, Any],
    Path,
    Path,
    dict[str, Any],
]:
    """Load one integrity-checked Coding review-workspace case."""

    root = Path(workspace_directory).resolve()
    requested_name = str(case_name).strip()
    if not requested_name:
        raise ConfigError("Review workspace case name must not be empty")
    workspace_audit = audit_review_workspace(root)
    if workspace_audit.get("integrity_passed") is not True:
        reasons = [str(item) for item in workspace_audit.get("blockers", []) if str(item)]
        raise ConfigError(
            "Review workspace integrity is not valid: " + "; ".join(reasons[:8])
        )
    if str(workspace_audit.get("kind", "")).strip().lower() != "coding":
        raise ConfigError("Coding evidence recording requires a coding review workspace")

    manifest_path = root / "workspace-manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load review workspace manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ConfigError("Review workspace manifest must be an object")
    editable_value = str(manifest.get("editable_plan", "")).strip()
    editable_plan = (root / editable_value).resolve() if editable_value else None
    if editable_plan is None or not editable_plan.is_file():
        raise ConfigError("Review workspace editable plan is missing")
    try:
        raw_plan = json.loads(editable_plan.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load editable review plan {editable_plan}: {exc}") from exc
    entries = raw_plan.get("cases") if isinstance(raw_plan, dict) else None
    if not isinstance(entries, list):
        raise ConfigError("Editable review plan must contain a cases array")

    matches: list[tuple[dict[str, Any], dict[str, Any], Path]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        case_value = str(entry.get("case", "")).strip()
        case_path = Path(case_value)
        if not case_path.is_absolute():
            case_path = (editable_plan.parent / case_path).resolve()
        try:
            case_payload = json.loads(case_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Cannot load review workspace case {case_path}: {exc}") from exc
        if not isinstance(case_payload, dict):
            raise ConfigError(f"Review workspace case must be an object: {case_path}")
        if str(case_payload.get("name", "")).strip().casefold() == requested_name.casefold():
            matches.append((entry, case_payload, case_path))
    if not matches:
        raise ConfigError(f"Review workspace case was not found: {requested_name}")
    if len(matches) != 1:
        raise ConfigError(f"Review workspace case is duplicated: {requested_name}")

    entry, case_payload, case_path = matches[0]
    reviewer = str(entry.get("reviewer", "")).strip()
    notes = str(entry.get("notes", "")).strip()
    if not reviewer or not notes:
        raise ConfigError("Record review metadata before recording coding evidence")
    evidence_value = str(entry.get("coding_evidence", "")).strip()
    if not evidence_value:
        raise ConfigError("Coding review workspace evidence path is missing")
    evidence_path = Path(evidence_value)
    if not evidence_path.is_absolute():
        evidence_path = (editable_plan.parent / evidence_path).resolve()
    try:
        evidence_path.relative_to(root)
    except ValueError as exc:
        raise ConfigError("Coding review evidence path escapes the workspace") from exc
    if not evidence_path.is_file():
        raise ConfigError(f"Coding review evidence is missing: {evidence_path}")
    try:
        evidence_payload = json.loads(evidence_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load coding review evidence {evidence_path}: {exc}") from exc
    if not isinstance(evidence_payload, dict):
        raise ConfigError("Coding review evidence must be an object")
    return (
        root,
        editable_plan,
        entry,
        case_payload,
        case_path,
        evidence_path,
        evidence_payload,
    )


def _coding_workspace_case_result(root: Path, case_name: str) -> tuple[dict[str, Any], list[str]]:
    audit = audit_review_workspace(root)
    blockers = [
        str(item)
        for item in audit.get("review_blockers", [])
        if str(item).startswith(f"{case_name}:")
    ]
    return audit, blockers


def record_review_workspace_coding_scenario(
    workspace_directory: str | Path,
    *,
    case_name: str,
    scenario: str,
) -> dict[str, Any]:
    """Append one independently authored user-visible acceptance scenario."""

    scenario_text = str(scenario).strip()
    if not scenario_text:
        raise ConfigError("Coding acceptance scenario must not be empty")
    (
        root,
        _editable_plan,
        _entry,
        case_payload,
        _case_path,
        evidence_path,
        evidence_payload,
    ) = _coding_review_workspace_case(workspace_directory, case_name)
    if evidence_payload.get("human_verified") is True:
        raise ConfigError("Finalized coding evidence cannot be modified")
    scenarios = evidence_payload.get("acceptance_scenarios")
    if not isinstance(scenarios, list):
        raise ConfigError("Coding evidence acceptance_scenarios must be an array")
    if any(
        isinstance(item, str) and item.strip().casefold() == scenario_text.casefold()
        for item in scenarios
    ):
        raise ConfigError("Coding acceptance scenario is already recorded")
    evidence_payload["acceptance_scenarios"] = [*scenarios, scenario_text]
    _write_json(evidence_payload, evidence_path)

    canonical_name = str(case_payload.get("name", "")).strip()
    audit, blockers = _coding_workspace_case_result(root, canonical_name)
    return {
        "workspace": str(root),
        "case": canonical_name,
        "scenario": scenario_text,
        "scenario_count": len(evidence_payload["acceptance_scenarios"]),
        "human_verified_written": False,
        "ready": bool(audit.get("integrity_passed") is True and not blockers),
        "remaining_case_blockers": blockers,
        "audit": audit,
    }


def record_review_workspace_coding_evaluation(
    workspace_directory: str | Path,
    *,
    case_name: str,
    name: str,
    purpose: str,
    fixture: str | Path,
    program: str,
    arguments: Sequence[str] = (),
    timeout_seconds: int = 300,
) -> dict[str, Any]:
    """Bind one reviewer-authored hidden evaluator without executing it."""

    evaluation_name = str(name).strip()
    normalized_purpose = str(purpose).strip().lower()
    command_program = str(program).strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", evaluation_name):
        raise ConfigError("Coding evaluation name must be a safe non-empty identifier")
    if normalized_purpose not in {"acceptance", "regression"}:
        raise ConfigError("Coding evaluation purpose must be acceptance or regression")
    if not command_program:
        raise ConfigError("Coding evaluation program must not be empty")
    if timeout_seconds < 1:
        raise ConfigError("Coding evaluation timeout_seconds must be positive")

    (
        root,
        _editable_plan,
        _entry,
        case_payload,
        case_path,
        evidence_path,
        evidence_payload,
    ) = _coding_review_workspace_case(workspace_directory, case_name)
    if evidence_payload.get("human_verified") is True:
        raise ConfigError("Finalized coding evidence cannot be modified")
    evaluation = evidence_payload.get("evaluation")
    if not isinstance(evaluation, list):
        raise ConfigError("Coding evidence evaluation must be an array")
    if any(
        isinstance(item, dict)
        and str(item.get("name", "")).strip().casefold() == evaluation_name.casefold()
        for item in evaluation
    ):
        raise ConfigError(f"Coding evaluation name is already recorded: {evaluation_name}")

    supplied_fixture = Path(fixture)
    fixture_path = (
        supplied_fixture if supplied_fixture.is_absolute() else root / supplied_fixture
    ).resolve()
    fixture_digest = _path_digest(fixture_path)
    if fixture_digest is None:
        raise ConfigError(f"Coding evaluation fixture does not exist or is unreadable: {fixture_path}")
    repository = _case_repository(case_payload, case_path.parent)
    try:
        fixture_path.relative_to(repository)
    except ValueError:
        pass
    else:
        raise ConfigError("Coding evaluation fixture must be outside the benchmark repository")
    for index, existing in enumerate(evaluation, 1):
        if not isinstance(existing, dict):
            continue
        existing_value = str(existing.get("fixture", "")).strip()
        if not existing_value:
            continue
        existing_path = Path(existing_value)
        if not existing_path.is_absolute():
            existing_path = evidence_path.parent / existing_path
        if existing_path.resolve() == fixture_path:
            raise ConfigError(f"Coding evaluation fixture is already bound at evaluation {index}")

    try:
        stored_fixture = fixture_path.relative_to(evidence_path.parent).as_posix()
    except ValueError:
        stored_fixture = str(fixture_path)
    command_args = [str(item) for item in arguments]
    command_candidates = [command_program, *command_args]
    fixture_referenced = False
    for part in command_candidates:
        value = str(part).strip()
        if not value or value.startswith("-"):
            continue
        candidate = Path(value)
        candidate = (
            candidate if candidate.is_absolute() else evidence_path.parent / candidate
        ).resolve()
        if candidate == fixture_path:
            fixture_referenced = True
            break
    if not fixture_referenced:
        command_args.append(stored_fixture)
    item = {
        "name": evaluation_name,
        "purpose": normalized_purpose,
        "visibility": "hidden",
        "fixture": stored_fixture,
        "fixture_sha256": fixture_digest,
        "program": command_program,
        "args": command_args,
        "timeout_seconds": int(timeout_seconds),
    }
    ProcessSpec.from_dict(
        item,
        f"coding evaluation {evaluation_name}",
        manifest_directory=evidence_path.parent,
    )
    evidence_payload["evaluation"] = [*evaluation, item]
    _write_json(evidence_payload, evidence_path)

    canonical_name = str(case_payload.get("name", "")).strip()
    audit, blockers = _coding_workspace_case_result(root, canonical_name)
    return {
        "workspace": str(root),
        "case": canonical_name,
        "evaluation": item,
        "fixture": str(fixture_path),
        "fixture_sha256": fixture_digest,
        "executed": False,
        "human_verified_written": False,
        "ready": bool(audit.get("integrity_passed") is True and not blockers),
        "remaining_case_blockers": blockers,
        "audit": audit,
    }


def calibrate_review_workspace_coding_evaluator(
    workspace_directory: str | Path,
    *,
    case_name: str,
    evaluation_name: str,
) -> dict[str, Any]:
    """Run one hidden evaluator against the immutable pre-fix baseline.

    Calibration executes in a disposable checkout materialized from the case's
    pinned ``base_ref``.  The evaluator fixture stays outside that checkout;
    only its hash, the base SHA, exit status, and a digest of combined output
    are written back to the reviewer workspace.  Acceptance evaluators must
    fail on the baseline and regression evaluators must pass.
    """

    requested_evaluation = str(evaluation_name).strip()
    if not requested_evaluation:
        raise ConfigError("Coding evaluation name must not be empty")
    (
        root,
        _editable_plan,
        _entry,
        case_payload,
        case_path,
        evidence_path,
        evidence_payload,
    ) = _coding_review_workspace_case(workspace_directory, case_name)
    if evidence_payload.get("human_verified") is True:
        raise ConfigError("Finalized coding evidence cannot be modified")
    evaluation = evidence_payload.get("evaluation")
    if not isinstance(evaluation, list):
        raise ConfigError("Coding evidence evaluation must be an array")
    matches = [
        item
        for item in evaluation
        if isinstance(item, dict)
        and str(item.get("name", "")).strip().casefold()
        == requested_evaluation.casefold()
    ]
    if len(matches) != 1:
        raise ConfigError(
            f"Expected one coding evaluation named {requested_evaluation!r}"
        )
    item = matches[0]
    if isinstance(item.get("calibration"), dict):
        raise ConfigError(f"Coding evaluation is already calibrated: {requested_evaluation}")
    purpose = str(item.get("purpose", "")).strip().lower()
    if purpose not in {"acceptance", "regression"}:
        raise ConfigError("Coding evaluation purpose must be acceptance or regression")
    fixture_value = str(item.get("fixture", "")).strip()
    if not fixture_value:
        raise ConfigError("Coding evaluation fixture is required before calibration")
    fixture_path = Path(fixture_value)
    fixture_path = (
        fixture_path if fixture_path.is_absolute() else evidence_path.parent / fixture_path
    ).resolve()
    fixture_digest = _path_digest(fixture_path)
    declared_digest = str(item.get("fixture_sha256", "")).strip().lower()
    if fixture_digest is None or fixture_digest != declared_digest:
        raise ConfigError("Coding evaluation fixture hash does not match before calibration")

    repository = _case_repository(case_payload, case_path.parent)
    base_ref = pinned_commit_sha(case_payload.get("base_ref"), "case.base_ref")
    git_executable = resolve_executable("git", excluded_roots=(repository,))
    if git_executable is None:
        raise ConfigError("Git executable is unavailable for evaluator calibration")
    taskkill_executable = resolve_executable(
        "taskkill", excluded_roots=(repository,)
    )
    environment = sanitized_environment()
    temporary_root = Path(tempfile.mkdtemp(prefix="myagent-evaluator-calibration-"))
    worktree = temporary_root / "worktree"
    worktree_method: str | None = None
    try:
        worktree_method = materialize_pinned_worktree(
            git=git_executable,
            repository=repository,
            base_ref=base_ref,
            destination=worktree,
            env=environment,
        )
        args = [str(value) for value in item.get("args", [])]
        command_parts = [str(item.get("program", "")), *args]
        def resolve_fixture_reference(value: str) -> str:
            if not value.strip() or value.lstrip().startswith("-"):
                return value
            candidate = Path(value)
            candidate = (
                candidate
                if candidate.is_absolute()
                else evidence_path.parent / candidate
            ).resolve()
            return str(fixture_path) if candidate == fixture_path else value

        command_parts = [resolve_fixture_reference(value) for value in command_parts]
        spec_payload = dict(item)
        spec_payload["program"] = command_parts[0]
        spec_payload["args"] = command_parts[1:]
        spec_payload["fixture"] = str(fixture_path)
        spec = ProcessSpec.from_dict(
            spec_payload,
            f"coding evaluation {requested_evaluation}",
            manifest_directory=evidence_path.parent,
        )
        result = _run_process(
            spec,
            worktree,
            {"workspace": str(worktree)},
            environment=environment,
            excluded_roots=(repository, worktree),
            taskkill_executable=taskkill_executable,
        )
        # The evaluator lives outside the disposable baseline checkout and is
        # therefore exposed to a time-of-check/time-of-use race.  Bind the
        # calibration only when the exact bytes that were validated before the
        # run are still present after it completes.  A changed fixture must
        # never be represented as evidence for the old digest.
        post_run_fixture_digest = _path_digest(fixture_path)
        if post_run_fixture_digest != fixture_digest:
            raise ConfigError(
                "Coding evaluation fixture changed during baseline calibration; "
                "discard the run and re-author the evaluator"
            )
    finally:
        cleanup_pinned_worktree(
            git=git_executable,
            repository=repository,
            destination=worktree,
            method=worktree_method,
            env=environment,
        )
        shutil.rmtree(temporary_root, ignore_errors=True)

    expected_passed = purpose == "regression"
    if result.passed is not expected_passed:
        raise ConfigError(
            f"Coding evaluation {requested_evaluation!r} did not calibrate on the pinned "
            f"baseline: expected {'pass' if expected_passed else 'fail'}, "
            f"got {'pass' if result.passed else 'fail'}"
        )
    item["calibration"] = {
        "protocol": CODING_EVALUATOR_CALIBRATION_PROTOCOL,
        "base_ref": base_ref,
        "fixture_sha256": fixture_digest,
        "expected_passed": expected_passed,
        "observed_passed": result.passed,
        "exit_code": result.exit_code,
        "output_sha256": hashlib.sha256(result.output.encode("utf-8")).hexdigest(),
        "output_length": len(result.output),
        "calibrated_at": date.today().isoformat(),
    }
    _write_json(evidence_payload, evidence_path)
    canonical_name = str(case_payload.get("name", "")).strip()
    audit, blockers = _coding_workspace_case_result(root, canonical_name)
    return {
        "workspace": str(root),
        "case": canonical_name,
        "evaluation": str(item.get("name", "")).strip(),
        "base_ref": base_ref,
        "expected_passed": expected_passed,
        "observed_passed": result.passed,
        "exit_code": result.exit_code,
        "output_sha256": item["calibration"]["output_sha256"],
        "human_verified_written": False,
        "ready": bool(audit.get("integrity_passed") is True and not blockers),
        "remaining_case_blockers": blockers,
        "audit": audit,
    }


def verify_review_workspace_coding_evaluator_fix(
    workspace_directory: str | Path,
    *,
    case_name: str,
    evaluation_name: str,
) -> dict[str, Any]:
    """Run a calibrated hidden evaluator on the known correct fix commit.

    The case provenance reference is the independently captured fix commit,
    not a mutable branch or the agent's working tree.  Both acceptance and
    regression evaluators must pass on that commit.  As with base calibration,
    only bounded hashes and exit metadata are persisted; evaluator output is
    never copied into the review workspace.
    """

    requested_evaluation = str(evaluation_name).strip()
    if not requested_evaluation:
        raise ConfigError("Coding evaluation name must not be empty")
    (
        root,
        _editable_plan,
        _entry,
        case_payload,
        case_path,
        evidence_path,
        evidence_payload,
    ) = _coding_review_workspace_case(workspace_directory, case_name)
    if evidence_payload.get("human_verified") is True:
        raise ConfigError("Finalized coding evidence cannot be modified")
    evaluation = evidence_payload.get("evaluation")
    if not isinstance(evaluation, list):
        raise ConfigError("Coding evidence evaluation must be an array")
    matches = [
        item
        for item in evaluation
        if isinstance(item, dict)
        and str(item.get("name", "")).strip().casefold()
        == requested_evaluation.casefold()
    ]
    if len(matches) != 1:
        raise ConfigError(
            f"Expected one coding evaluation named {requested_evaluation!r}"
        )
    item = matches[0]
    calibration = item.get("calibration")
    if not isinstance(calibration, dict):
        raise ConfigError(
            "Run pinned-base calibration before verifying the known fix commit"
        )
    if isinstance(calibration.get("fix_verification"), dict):
        raise ConfigError(
            f"Coding evaluation fix is already verified: {requested_evaluation}"
        )
    fixture_value = str(item.get("fixture", "")).strip()
    if not fixture_value:
        raise ConfigError("Coding evaluation fixture is required before verification")
    fixture_candidate = Path(fixture_value)
    fixture_path = (
        fixture_candidate
        if fixture_candidate.is_absolute()
        else evidence_path.parent / fixture_candidate
    ).resolve()
    fixture_digest = _path_digest(fixture_path)
    declared_digest = str(item.get("fixture_sha256", "")).strip().lower()
    if fixture_digest is None or fixture_digest != declared_digest:
        raise ConfigError("Coding evaluation fixture hash does not match before verification")

    provenance = case_payload.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ConfigError(
            "Coding case provenance.reference is required for known-fix verification"
        )
    base_ref = pinned_commit_sha(case_payload.get("base_ref"), "case.base_ref")
    fix_ref = pinned_commit_sha(
        provenance.get("reference"), "case.provenance.reference"
    )
    if fix_ref == base_ref:
        raise ConfigError("Known fix commit must differ from the pinned base commit")

    repository = _case_repository(case_payload, case_path.parent)
    git_executable = resolve_executable("git", excluded_roots=(repository,))
    if git_executable is None:
        raise ConfigError("Git executable is unavailable for fix verification")
    taskkill_executable = resolve_executable(
        "taskkill", excluded_roots=(repository,)
    )
    environment = sanitized_environment()
    temporary_root = Path(tempfile.mkdtemp(prefix="myagent-evaluator-fix-"))
    worktree = temporary_root / "worktree"
    worktree_method: str | None = None
    try:
        worktree_method = materialize_pinned_worktree(
            git=git_executable,
            repository=repository,
            base_ref=fix_ref,
            destination=worktree,
            env=environment,
        )
        args = [str(value) for value in item.get("args", [])]
        command_parts = [str(item.get("program", "")), *args]

        def resolve_fixture_reference(value: str) -> str:
            if not value.strip() or value.lstrip().startswith("-"):
                return value
            candidate = Path(value)
            candidate = (
                candidate
                if candidate.is_absolute()
                else evidence_path.parent / candidate
            ).resolve()
            return str(fixture_path) if candidate == fixture_path else value

        command_parts = [resolve_fixture_reference(value) for value in command_parts]
        spec_payload = dict(item)
        spec_payload["program"] = command_parts[0]
        spec_payload["args"] = command_parts[1:]
        spec_payload["fixture"] = str(fixture_path)
        spec = ProcessSpec.from_dict(
            spec_payload,
            f"coding evaluation {requested_evaluation}",
            manifest_directory=evidence_path.parent,
        )
        result = _run_process(
            spec,
            worktree,
            {"workspace": str(worktree)},
            environment=environment,
            excluded_roots=(repository, worktree),
            taskkill_executable=taskkill_executable,
        )
        post_run_fixture_digest = _path_digest(fixture_path)
        if post_run_fixture_digest != fixture_digest:
            raise ConfigError(
                "Coding evaluation fixture changed during known-fix verification; "
                "discard the run and re-author the evaluator"
            )
    finally:
        cleanup_pinned_worktree(
            git=git_executable,
            repository=repository,
            destination=worktree,
            method=worktree_method,
            env=environment,
        )
        shutil.rmtree(temporary_root, ignore_errors=True)

    if not result.passed:
        raise ConfigError(
            f"Coding evaluation {requested_evaluation!r} did not pass on the known "
            f"fix commit {fix_ref}"
        )
    item["calibration"]["fix_verification"] = {
        "protocol": CODING_EVALUATOR_FIX_VERIFICATION_PROTOCOL,
        "fix_ref": fix_ref,
        "fixture_sha256": fixture_digest,
        "expected_passed": True,
        "observed_passed": result.passed,
        "exit_code": result.exit_code,
        "output_sha256": hashlib.sha256(result.output.encode("utf-8")).hexdigest(),
        "output_length": len(result.output),
        "verified_at": date.today().isoformat(),
    }
    _write_json(evidence_payload, evidence_path)
    canonical_name = str(case_payload.get("name", "")).strip()
    audit, blockers = _coding_workspace_case_result(root, canonical_name)
    return {
        "workspace": str(root),
        "case": canonical_name,
        "evaluation": str(item.get("name", "")).strip(),
        "fix_ref": fix_ref,
        "expected_passed": True,
        "observed_passed": result.passed,
        "exit_code": result.exit_code,
        "output_sha256": item["calibration"]["fix_verification"]["output_sha256"],
        "human_verified_written": False,
        "ready": bool(audit.get("integrity_passed") is True and not blockers),
        "remaining_case_blockers": blockers,
        "audit": audit,
    }


def finalize_review_workspace_coding_evidence(
    workspace_directory: str | Path,
    *,
    case_name: str,
    attest_independent: bool,
) -> dict[str, Any]:
    """Finalize a complete hidden-evaluator manifest after reviewer attestation."""

    if not attest_independent:
        raise ConfigError(
            "Coding evidence finalization requires --attest-independent from the reviewer"
        )
    (
        root,
        editable_plan,
        entry,
        case_payload,
        case_path,
        evidence_path,
        evidence_payload,
    ) = _coding_review_workspace_case(workspace_directory, case_name)
    if evidence_payload.get("human_verified") is True:
        raise ConfigError("Coding evidence is already finalized")
    reviewer = str(entry.get("reviewer", "")).strip()
    notes = str(entry.get("notes", "")).strip()
    candidate = dict(evidence_payload)
    candidate["human_verified"] = True
    candidate["review_attestation"] = {
        "protocol": CODING_REVIEW_ATTESTATION_PROTOCOL,
        "reviewer": reviewer,
        "reviewed_at": str(entry.get("reviewed_at", "")).strip() or date.today().isoformat(),
        "statement": (
            "The reviewer independently authored or checked the hidden acceptance and "
            "regression evaluators against the pinned pre-fix behavior."
        ),
    }

    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            suffix=".json",
            prefix=f".{evidence_path.stem}.attestation-",
            dir=evidence_path.parent,
            delete=False,
        ) as handle:
            json.dump(candidate, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            temporary = Path(handle.name)
        reviewed_case = dict(case_payload)
        baseline_value = str(entry.get("baseline_evidence", "")).strip()
        baseline_path = None
        if baseline_value:
            baseline_candidate = Path(baseline_value)
            baseline_path = (
                baseline_candidate
                if baseline_candidate.is_absolute()
                else editable_plan.parent / baseline_candidate
            ).resolve()
        _apply_review_to_case(
            "coding",
            reviewed_case,
            reviewer=reviewer,
            notes=notes,
            ground_truth=None,
            coding_evidence=temporary,
            baseline_evidence=baseline_path,
            confirm_candidate_baseline=entry.get("confirm_candidate_baseline") is True,
            case_directory=case_path.parent,
        )
        blockers = _review_candidate_evidence_blockers(
            "coding", reviewed_case, case_path
        )
        if blockers:
            raise ConfigError(
                "Coding evidence cannot be finalized: " + "; ".join(blockers[:12])
            )
    finally:
        if temporary is not None:
            try:
                temporary.unlink()
            except OSError:
                pass

    _write_json(candidate, evidence_path)
    canonical_name = str(case_payload.get("name", "")).strip()
    audit, blockers = _coding_workspace_case_result(root, canonical_name)
    if audit.get("integrity_passed") is not True:
        evidence_payload["human_verified"] = False
        evidence_payload.pop("review_attestation", None)
        _write_json(evidence_payload, evidence_path)
        raise ConfigError("Coding evidence finalization broke workspace integrity")
    return {
        "workspace": str(root),
        "case": canonical_name,
        "reviewer": reviewer,
        "attestation_protocol": CODING_REVIEW_ATTESTATION_PROTOCOL,
        "human_verified_written": True,
        "ready": not blockers,
        "remaining_case_blockers": blockers,
        "audit": audit,
    }


def _record_review_workspace_duty(
    workspace_directory: str | Path,
    *,
    case_name: str,
    duty: str,
    status: str,
    evidence: Sequence[str],
    note: str = "",
    section: str,
) -> dict[str, Any]:
    """Record one independently supplied Understanding review duty.

    This is a narrow editing helper for the reviewer workspace. It accepts
    only externally auditable evidence references and updates the selected
    checklist or Task Analyzer review entry in the workspace evidence file. It
    never fills truth fields, changes ``human_verified``, or bypasses the
    workspace audit.
    """

    root = Path(workspace_directory).resolve()
    requested_name = str(case_name).strip()
    requested_duty = str(duty).strip()
    normalized_status = str(status).strip().lower()
    review_note = str(note).strip()
    if not requested_name:
        raise ConfigError("Review workspace case name must not be empty")
    if not requested_duty:
        raise ConfigError("Review duty must not be empty")
    if normalized_status not in {"covered", "not_applicable"}:
        raise ConfigError("Review duty status must be covered or not_applicable")
    evidence_refs = [str(item).strip() for item in evidence]
    if not evidence_refs or any(not item for item in evidence_refs):
        raise ConfigError("Review duty requires at least one evidence reference")
    invalid_refs = [item for item in evidence_refs if not _valid_human_evidence_reference(item)]
    if invalid_refs:
        raise ConfigError(
            "Review duty evidence must identify external auditable sources: "
            + ", ".join(invalid_refs[:4])
        )
    if normalized_status == "not_applicable" and not review_note:
        raise ConfigError("Review duty not_applicable requires --note")

    normalized_section = str(section).strip().lower()
    section_config = {
        "checklist": {
            "field": "review_checklist",
            "protocol": "myagent-review-checklist-v1",
            "identity": "id",
            "label": "Review checklist duty",
        },
        "task_analysis": {
            "field": "task_analysis_review",
            "protocol": "myagent-task-analysis-review-v1",
            "identity": "dimension",
            "label": "Task analysis review dimension",
        },
    }.get(normalized_section)
    if section_config is None:
        raise ConfigError("Unsupported review workspace duty section")

    before = audit_review_workspace(root)
    if before.get("integrity_passed") is not True:
        reasons = [str(item) for item in before.get("blockers", []) if str(item)]
        raise ConfigError(
            "Review workspace integrity is not valid: " + "; ".join(reasons[:8])
        )
    if str(before.get("kind", "")).strip().lower() != "understanding":
        raise ConfigError("Review duty recording is only supported for understanding workspaces")

    manifest_path = root / "workspace-manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load review workspace manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ConfigError("Review workspace manifest must be an object")
    editable_value = str(manifest.get("editable_plan", "")).strip()
    editable_plan = (root / editable_value).resolve() if editable_value else None
    if editable_plan is None or not editable_plan.is_file():
        raise ConfigError("Review workspace editable plan is missing")
    try:
        raw_plan = json.loads(editable_plan.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load editable review plan {editable_plan}: {exc}") from exc
    if not isinstance(raw_plan, dict) or not isinstance(raw_plan.get("cases"), list):
        raise ConfigError("Editable review plan must contain a cases array")

    matches: list[tuple[int, dict[str, Any], dict[str, Any], Path]] = []
    for index, entry in enumerate(raw_plan["cases"]):
        if not isinstance(entry, dict):
            continue
        case_value = str(entry.get("case", "")).strip()
        case_path = Path(case_value)
        if not case_path.is_absolute():
            case_path = (editable_plan.parent / case_path).resolve()
        try:
            case_payload = json.loads(case_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Cannot load review workspace case {case_path}: {exc}") from exc
        if not isinstance(case_payload, dict):
            raise ConfigError(f"Review workspace case must be an object: {case_path}")
        if str(case_payload.get("name", "")).strip().casefold() == requested_name.casefold():
            matches.append((index, entry, case_payload, case_path))
    if not matches:
        raise ConfigError(f"Review workspace case was not found: {requested_name}")
    if len(matches) != 1:
        raise ConfigError(f"Review workspace case is duplicated: {requested_name}")

    _index, plan_entry, case_payload, _case_path = matches[0]
    reviewer = str(plan_entry.get("reviewer", "")).strip()
    if not reviewer:
        raise ConfigError("Record review metadata before recording review duties")
    evidence_value = str(plan_entry.get("ground_truth", "")).strip()
    if not evidence_value:
        raise ConfigError("Understanding review workspace ground_truth path is missing")
    evidence_path = Path(evidence_value)
    evidence_path = (
        evidence_path if evidence_path.is_absolute() else editable_plan.parent / evidence_path
    ).resolve()
    try:
        evidence_path.relative_to(root)
    except ValueError as exc:
        raise ConfigError("Review duty evidence path escapes the workspace") from exc
    if not evidence_path.is_file():
        raise ConfigError(f"Review workspace ground_truth evidence is missing: {evidence_path}")
    try:
        evidence_payload = json.loads(evidence_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load review workspace ground_truth {evidence_path}: {exc}") from exc
    if not isinstance(evidence_payload, dict):
        raise ConfigError("Review workspace ground_truth must be an object")
    if evidence_payload.get("human_verified") is True:
        raise ConfigError("Review duty helper cannot modify already human-verified evidence")
    protocol_field = (
        "review_checklist_protocol"
        if normalized_section == "checklist"
        else "task_analysis_review_protocol"
    )
    if evidence_payload.get(protocol_field) != section_config["protocol"]:
        raise ConfigError(
            "Review workspace ground_truth uses an unsupported "
            + ("checklist" if normalized_section == "checklist" else "Task Analyzer")
            + " review protocol"
        )
    duties = evidence_payload.get(section_config["field"])
    if not isinstance(duties, list):
        raise ConfigError(
            "Review workspace ground_truth "
            + str(section_config["field"])
            + " must be an array"
        )
    if normalized_section == "checklist":
        expected_duties = {item[0] for item in _REVIEW_CHECKLIST_DUTIES}
    else:
        task_analysis = IntentRouter().analyze(str(case_payload.get("task", "")))
        expected_duties = {
            str(item.get("dimension", "")).strip()
            for item in _task_analysis_review_obligations(task_analysis)
            if str(item.get("dimension", "")).strip()
        }
    if requested_duty not in expected_duties:
        raise ConfigError(
            f"{section_config['label']} was not found: {requested_duty}"
        )
    identity_key = str(section_config["identity"])
    duty_matches = [
        item for item in duties
        if isinstance(item, dict)
        and str(item.get(identity_key, "")).strip() == requested_duty
    ]
    if not duty_matches:
        raise ConfigError(f"{section_config['label']} was not found: {requested_duty}")
    if len(duty_matches) != 1:
        raise ConfigError(f"{section_config['label']} is duplicated: {requested_duty}")
    item = duty_matches[0]
    updated_status = item.get("status")
    updated_evidence = item.get("evidence")
    updated_note = str(item.get("note", "")).strip()
    item["status"] = normalized_status
    item["evidence"] = evidence_refs
    item["note"] = review_note
    if normalized_section == "checklist" and "missing_evidence" in item:
        item["missing_evidence"] = []
    _write_json(evidence_payload, evidence_path)

    after = audit_review_workspace(root)
    canonical_name = str(case_payload.get("name", "")).strip()
    matching_blockers = [
        str(value)
        for value in after.get("review_blockers", [])
        if str(value).startswith(f"{canonical_name}:")
    ]
    return {
        "workspace": str(root),
        "case": canonical_name,
        "section": normalized_section,
        "duty": requested_duty,
        "status": normalized_status,
        "evidence": evidence_refs,
        "note": review_note,
        "previous": {
            "status": updated_status,
            "evidence": updated_evidence,
            "note": updated_note,
        },
        "human_verified_written": False,
        "ready": bool(after.get("integrity_passed") is True and not matching_blockers),
        "remaining_case_blockers": matching_blockers,
        "audit": after,
    }


def record_review_workspace_checklist(
    workspace_directory: str | Path,
    *,
    case_name: str,
    duty: str,
    status: str,
    evidence: Sequence[str],
    note: str = "",
) -> dict[str, Any]:
    """Record one independently supplied Understanding checklist duty."""

    return _record_review_workspace_duty(
        workspace_directory,
        case_name=case_name,
        duty=duty,
        status=status,
        evidence=evidence,
        note=note,
        section="checklist",
    )


def record_review_workspace_task_analysis(
    workspace_directory: str | Path,
    *,
    case_name: str,
    dimension: str,
    status: str,
    evidence: Sequence[str],
    note: str = "",
) -> dict[str, Any]:
    """Record one independently supplied Task Analyzer review duty."""

    return _record_review_workspace_duty(
        workspace_directory,
        case_name=case_name,
        duty=dimension,
        status=status,
        evidence=evidence,
        note=note,
        section="task_analysis",
    )


def review_corpus_case(
    kind: str,
    path: str | Path,
    *,
    reviewer: str,
    notes: str,
    ground_truth: str | Path | None = None,
    coding_evidence: str | Path | None = None,
    baseline_evidence: str | Path | None = None,
    confirm_candidate_baseline: bool = False,
) -> dict[str, Any]:
    """Record an independent human review on one authored case.

    The review evidence must already contain the required understanding truth
    or hidden evaluators. The normal corpus audit still checks repository and
    corpus-wide release requirements before the case can be exported.
    """
    normalized = _corpus_kind(kind)
    case_path = Path(path).resolve()
    try:
        case = json.loads(case_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load benchmark case {case_path}: {exc}") from exc
    if not isinstance(case, dict):
        raise ConfigError("Benchmark case must be a JSON object")
    result = _apply_review_to_case(
        normalized,
        case,
        reviewer=reviewer,
        notes=notes,
        ground_truth=ground_truth,
        coding_evidence=coding_evidence,
        baseline_evidence=baseline_evidence,
        confirm_candidate_baseline=confirm_candidate_baseline,
        case_directory=case_path.parent,
    )
    evidence_blockers = _review_candidate_evidence_blockers(
        normalized,
        case,
        case_path,
    )
    if evidence_blockers:
        raise ConfigError(
            "Review evidence is incomplete: " + "; ".join(evidence_blockers)
        )
    _write_json(case, case_path)
    result["case"] = str(case_path)
    return result


def review_case_batch(
    kind: str,
    plan_path: str | Path,
    output_directory: str | Path,
) -> list[Path]:
    """Create reviewed case copies only after the complete batch validates.

    The plan is collection metadata, not ground truth. Each entry names an
    existing case, reviewer notes, and an external truth or coding-evidence
    JSON file. Originals are never overwritten.
    """
    normalized = _corpus_kind(kind)
    plan_file = Path(plan_path).resolve()
    audit_review_plan(normalized, plan_file, require_complete=True)
    try:
        raw = json.loads(plan_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load review plan {plan_file}: {exc}") from exc
    entries = raw.get("cases") if isinstance(raw, dict) else raw
    if not isinstance(entries, list) or not entries:
        raise ConfigError("Benchmark review plan must contain a non-empty cases array")
    plan_digest = _path_digest(plan_file)
    if plan_digest is None:
        raise ConfigError(f"Benchmark review plan is not a readable file: {plan_file}")
    plan_source = {
        "path": str(plan_file),
        "sha256": plan_digest,
        "captured_at": date.today().isoformat(),
    }
    output = Path(output_directory).resolve()
    prepared: list[tuple[Path, dict[str, Any], dict[str, Any]]] = []
    names: set[str] = set()
    destinations: set[Path] = set()
    for index, entry in enumerate(entries, 1):
        if not isinstance(entry, dict):
            raise ConfigError(f"Benchmark review plan entry {index} must be an object")
        raw_case = str(entry.get("case", entry.get("path", ""))).strip()
        if not raw_case:
            raise ConfigError(f"Benchmark review plan entry {index} requires case")
        case_path = Path(raw_case)
        case_path = (case_path if case_path.is_absolute() else plan_file.parent / case_path).resolve()
        try:
            case = json.loads(case_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Cannot load benchmark case {case_path}: {exc}") from exc
        if not isinstance(case, dict):
            raise ConfigError(f"Benchmark case must be a JSON object: {case_path}")
        name = str(case.get("name", "")).strip()
        if not name:
            raise ConfigError(f"Benchmark case name is required: {case_path}")
        if name.casefold() in names:
            raise ConfigError(f"Benchmark review plan case is duplicated: {name}")
        names.add(name.casefold())
        destination_name = str(entry.get("output", f"{name}.json")).strip()
        if (
            Path(destination_name).name != destination_name
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*\.json", destination_name)
        ):
            raise ConfigError(
                f"Benchmark review plan output must be a safe JSON filename: {destination_name!r}"
            )
        destination = output / destination_name
        if destination in destinations or destination.exists():
            raise ConfigError(f"Reviewed case output already exists: {destination}")
        destinations.add(destination)
        truth_value = entry.get("ground_truth")
        truth_path = None
        if truth_value:
            truth_path = Path(str(truth_value))
            truth_path = (truth_path if truth_path.is_absolute() else plan_file.parent / truth_path).resolve()
        evidence_value = entry.get("coding_evidence")
        evidence_path = None
        if evidence_value:
            evidence_path = Path(str(evidence_value))
            evidence_path = (
                evidence_path
                if evidence_path.is_absolute()
                else plan_file.parent / evidence_path
            ).resolve()
        baseline_evidence_value = entry.get("baseline_evidence")
        baseline_evidence_path = None
        if baseline_evidence_value:
            baseline_evidence_path = Path(str(baseline_evidence_value))
            baseline_evidence_path = (
                baseline_evidence_path
                if baseline_evidence_path.is_absolute()
                else plan_file.parent / baseline_evidence_path
            ).resolve()
        result = _apply_review_to_case(
            normalized,
            case,
            reviewer=entry.get("reviewer", ""),
            notes=entry.get("notes", ""),
            ground_truth=truth_path,
            coding_evidence=evidence_path,
            baseline_evidence=baseline_evidence_path,
            confirm_candidate_baseline=(
                entry.get("confirm_candidate_baseline") is True
            ),
            case_directory=case_path.parent,
        )
        evidence_blockers = _review_candidate_evidence_blockers(
            normalized,
            case,
            case_path,
        )
        if evidence_blockers:
            raise ConfigError(
                "Review evidence is incomplete: " + "; ".join(evidence_blockers)
            )
        case["review_plan_source"] = dict(plan_source)
        result["case"] = str(destination)
        prepared.append((destination, case, result))

    output.mkdir(parents=True, exist_ok=True)
    temporary_paths: list[Path] = []
    try:
        for destination, case, _result in prepared:
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            if temporary.exists():
                raise ConfigError(f"Reviewed case temporary output already exists: {temporary}")
            _write_json(case, temporary, exclusive=True)
            temporary_paths.append(temporary)
        for temporary, (destination, _case, _result) in zip(temporary_paths, prepared):
            os.replace(temporary, destination)
    except Exception:
        for temporary in temporary_paths:
            try:
                temporary.unlink()
            except OSError:
                pass
        raise
    return [destination for destination, _case, _result in prepared]


def _apply_review_to_case(
    normalized: str,
    case: dict[str, Any],
    *,
    reviewer: Any,
    notes: Any,
    ground_truth: str | Path | None,
    coding_evidence: str | Path | None,
    baseline_evidence: str | Path | None = None,
    confirm_candidate_baseline: bool = False,
    allow_unverified_evidence: bool = False,
    case_directory: Path | None = None,
) -> dict[str, Any]:
    reviewer_name = str(reviewer).strip()
    review_notes = str(notes).strip()
    prepared_by = str(case.get("prepared_by", "")).strip()
    if not reviewer_name:
        raise ConfigError("review-case requires a non-empty reviewer")
    if not review_notes:
        raise ConfigError("review-case requires non-empty review notes")
    if prepared_by and reviewer_name.casefold() == prepared_by.casefold():
        raise ConfigError("reviewer must differ from prepared_by")
    candidate_required = _candidate_baseline_confirmation_required(case)
    baseline_evidence_updated = False
    if candidate_required:
        if not confirm_candidate_baseline:
            raise ConfigError(
                "candidate baseline requires explicit confirmation after checking the issue, "
                "PR, and pre-fix reproduction"
            )
        if baseline_evidence is None:
            raise ConfigError(
                "candidate baseline requires --baseline-evidence with a hash-bound "
                "pre-fix reproduction"
            )
        baseline_evidence_path = Path(baseline_evidence).resolve()
        repository = _case_repository(case, case_directory or Path.cwd())
        baseline_payload = _load_candidate_baseline_evidence(
            baseline_evidence_path,
            case=case,
            reviewer=reviewer_name,
            repository=repository,
        )
        baseline_digest = _path_digest(baseline_evidence_path)
        if baseline_digest is None:
            raise ConfigError(
                f"Candidate baseline evidence is not a readable file: {baseline_evidence_path}"
            )
        case["baseline_review"] = {
            "confirmed": True,
            "reviewer": reviewer_name,
            "reviewed_at": str(baseline_payload.get("reviewed_at", "")).strip(),
            "notes": review_notes,
            "evidence_source": {
                "path": str(baseline_evidence_path),
                "sha256": baseline_digest,
                "captured_at": date.today().isoformat(),
            },
        }
        baseline_evidence_updated = True
    elif confirm_candidate_baseline or baseline_evidence is not None:
        raise ConfigError(
            "--confirm-candidate-baseline and --baseline-evidence are only valid for "
            "a candidate-backed case"
        )
    ground_truth_updated = False
    if normalized == "understanding":
        if ground_truth is None:
            raise ConfigError("review-case for understanding requires --ground-truth JSON")
        truth_path = Path(ground_truth).resolve()
        try:
            truth = json.loads(truth_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Cannot load ground truth {truth_path}: {exc}") from exc
        if not isinstance(truth, dict):
            raise ConfigError("Ground truth must be a JSON object")
        nested = truth.get("ground_truth")
        if isinstance(nested, dict):
            truth = nested
        truth = dict(truth)
        truth["human_verified"] = True
        case["ground_truth"] = truth
        truth_digest = _path_digest(truth_path)
        if truth_digest is None:
            raise ConfigError(f"Ground truth is not a readable file: {truth_path}")
        case["ground_truth_source"] = {
            "path": str(truth_path),
            "sha256": truth_digest,
            "captured_at": date.today().isoformat(),
        }
        ground_truth_updated = True
    coding_evidence_updated = False
    if normalized == "coding":
        if coding_evidence is None:
            raise ConfigError("review-case for coding requires --coding-evidence JSON")
        evidence_path = Path(coding_evidence).resolve()
        evidence = _load_coding_review_evidence(evidence_path)
        if (
            evidence.get("human_verified") is not True
            and not allow_unverified_evidence
        ):
            raise ConfigError("Coding evidence human_verified must be true")
        case["acceptance_scenarios"] = evidence["acceptance_scenarios"]
        case["evaluation"] = evidence["evaluation"]
        evidence_digest = _path_digest(evidence_path)
        if evidence_digest is None:
            raise ConfigError(f"Coding evidence is not a readable file: {evidence_path}")
        case["coding_evidence_source"] = {
            "path": str(evidence_path),
            "sha256": evidence_digest,
            "captured_at": date.today().isoformat(),
        }
        coding_evidence_updated = True
    case["human_review"] = {
        "reviewer": reviewer_name,
        "reviewed_at": date.today().isoformat(),
        "notes": review_notes,
    }
    if normalized == "coding":
        case["human_verified"] = (
            evidence.get("human_verified") is True
            if coding_evidence_updated
            else False
        )
    stored_truth = case.get("ground_truth")
    truth_verified = isinstance(stored_truth, dict) and stored_truth.get("human_verified") is True
    return {
        "name": str(case.get("name", "")).strip(),
        "kind": normalized,
        "reviewer": reviewer_name,
        "reviewed_at": case["human_review"]["reviewed_at"],
        "human_verified": bool(case.get("human_verified") is True or truth_verified),
        "ground_truth_updated": ground_truth_updated,
        "coding_evidence_updated": coding_evidence_updated,
        "baseline_evidence_updated": baseline_evidence_updated,
        "verified_for_release": False,
    }


def _load_coding_review_evidence(path: Path) -> dict[str, Any]:
    """Load coding evidence and bind relative fixture references to its file."""

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load coding evidence {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("Coding evidence must be a JSON object")
    scenarios = raw.get("acceptance_scenarios")
    evaluation = raw.get("evaluation")
    if not isinstance(scenarios, list):
        raise ConfigError("Coding evidence acceptance_scenarios must be an array")
    if not isinstance(evaluation, list):
        raise ConfigError("Coding evidence evaluation must be an array")

    normalized_evaluation: list[Any] = []
    for item in evaluation:
        if not isinstance(item, dict):
            normalized_evaluation.append(item)
            continue
        normalized_item = dict(item)
        fixture_value = str(item.get("fixture", "")).strip()
        if fixture_value:
            fixture_path = Path(fixture_value)
            fixture_path = (
                fixture_path
                if fixture_path.is_absolute()
                else path.parent / fixture_path
            ).resolve()
            normalized_item["fixture"] = str(fixture_path)
            for key in ("program",):
                part = str(item.get(key, "")).strip()
                if part and not part.startswith("-"):
                    candidate = Path(part)
                    candidate = (
                        candidate if candidate.is_absolute() else path.parent / candidate
                    ).resolve()
                    if candidate == fixture_path:
                        normalized_item[key] = str(fixture_path)
            args = item.get("args")
            if isinstance(args, list):
                normalized_args: list[Any] = []
                for arg in args:
                    part = str(arg).strip()
                    if part and not part.startswith("-"):
                        candidate = Path(part)
                        candidate = (
                            candidate
                            if candidate.is_absolute()
                            else path.parent / candidate
                        ).resolve()
                        if candidate == fixture_path:
                            normalized_args.append(str(fixture_path))
                            continue
                    normalized_args.append(arg)
                normalized_item["args"] = normalized_args
        normalized_evaluation.append(normalized_item)
    return {
        "human_verified": raw.get("human_verified") is True,
        "acceptance_scenarios": list(scenarios),
        "evaluation": normalized_evaluation,
    }


def _review_candidate_evidence_blockers(
    normalized: str,
    case: dict[str, Any],
    case_path: Path,
) -> list[str]:
    """Apply per-case evidence gates to an in-memory reviewed candidate."""

    blockers: list[str] = []
    label = str(case.get("name", "")).strip() or case_path.name
    repository = _case_repository(case, case_path.parent)
    _audit_candidate_baseline(
        case,
        blockers,
        corpus_directory=case_path.parent,
        repository=repository,
    )
    if normalized == "understanding":
        _audit_understanding_case(
            case,
            label,
            blockers,
            case_path.parent,
            repository,
            require_release_ready=True,
        )
    else:
        _audit_coding_case(
            case,
            label,
            blockers,
            case_path.parent,
            repository,
        )
    return blockers


def append_corpus_case(
    corpus_path: str | Path,
    case_path: str | Path,
    *,
    expected_kind: str | None = None,
) -> dict[str, Any]:
    """Atomically append one authored case and return the post-append audit."""
    corpus_file, corpus = _load_corpus(corpus_path)
    kind = _corpus_kind(corpus.get("kind"))
    if expected_kind is not None and _corpus_kind(expected_kind) != kind:
        raise ConfigError(
            f"Case kind {expected_kind!r} does not match corpus kind {kind!r}"
        )
    case_file = Path(case_path).resolve()
    try:
        case = json.loads(case_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load benchmark case {case_file}: {exc}") from exc
    if not isinstance(case, dict):
        raise ConfigError("Benchmark case must be a JSON object")
    name = str(case.get("name", "")).strip()
    if not name:
        raise ConfigError("Benchmark case name is required")
    cases = corpus.setdefault("cases", [])
    if not isinstance(cases, list) or any(not isinstance(item, dict) for item in cases):
        raise ConfigError("Benchmark corpus cases must be an array of objects")
    if any(str(item.get("name", "")).strip() == name for item in cases):
        raise ConfigError(f"Benchmark case name is already present: {name}")
    candidate = dict(corpus)
    candidate["cases"] = [*cases, case]
    with tempfile.NamedTemporaryFile(
        dir=corpus_file.parent,
        prefix=f".{corpus_file.name}.",
        suffix=".candidate",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
    _write_json(candidate, temporary)
    try:
        audit = audit_benchmark_corpus(temporary)
        appended_blockers = [
            item["reason"]
            for item in audit["case_blockers"]
            if item.get("case") == name
        ]
        if appended_blockers:
            raise ConfigError(
                f"Benchmark case {name!r} failed evidence audit: "
                + "; ".join(appended_blockers)
            )
        os.replace(temporary, corpus_file)
        # Re-audit the committed path so returned provenance and corpus hash
        # refer to the actual file, not the short-lived candidate pathname.
        audit = audit_benchmark_corpus(corpus_file)
    except Exception:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise
    return {
        "corpus": str(corpus_file),
        "case": name,
        "cases": len(candidate["cases"]),
        "audit": audit,
    }


def append_corpus_case_batch(
    corpus_path: str | Path,
    case_directory: str | Path,
) -> dict[str, Any]:
    """Atomically append every top-level JSON case from one directory."""
    corpus_file, corpus = _load_corpus(corpus_path)
    directory = Path(case_directory).resolve()
    if not directory.is_dir():
        raise ConfigError(f"Benchmark case directory does not exist: {directory}")
    case_files = sorted(directory.glob("*.json"), key=lambda path: path.name.casefold())
    if not case_files:
        raise ConfigError("Benchmark case directory contains no JSON case files")
    existing = corpus.get("cases", [])
    if not isinstance(existing, list) or any(not isinstance(item, dict) for item in existing):
        raise ConfigError("Benchmark corpus cases must be an array of objects")
    existing_names = {
        str(item.get("name", "")).strip().casefold() for item in existing
    }
    additions: list[dict[str, Any]] = []
    names: set[str] = set()
    for case_file in case_files:
        try:
            case = json.loads(case_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Cannot load benchmark case {case_file}: {exc}") from exc
        if not isinstance(case, dict):
            raise ConfigError(f"Benchmark case must be a JSON object: {case_file}")
        name = str(case.get("name", "")).strip()
        if not name:
            raise ConfigError(f"Benchmark case name is required: {case_file}")
        folded = name.casefold()
        if folded in existing_names or folded in names:
            raise ConfigError(f"Benchmark case name is already present or duplicated: {name}")
        names.add(folded)
        additions.append(case)
    candidate = dict(corpus)
    candidate["cases"] = [*existing, *additions]
    with tempfile.NamedTemporaryFile(
        dir=corpus_file.parent,
        prefix=f".{corpus_file.name}.",
        suffix=".candidate",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
    _write_json(candidate, temporary)
    try:
        audit = audit_benchmark_corpus(temporary)
        audit_blockers = [
            f"{item['case']}: {item['reason']}"
            for item in audit["case_blockers"]
        ]
        if audit_blockers:
            raise ConfigError(
                "Benchmark case batch failed evidence audit: "
                + "; ".join(audit_blockers[:20])
            )
        os.replace(temporary, corpus_file)
        audit = audit_benchmark_corpus(corpus_file)
    except Exception:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise
    return {
        "corpus": str(corpus_file),
        "added": [str(item.get("name", "")).strip() for item in additions],
        "added_count": len(additions),
        "cases": len(candidate["cases"]),
        "audit": audit,
    }


def merge_reviewed_corpus_case_batch(
    corpus_path: str | Path,
    case_directory: str | Path,
) -> dict[str, Any]:
    """Atomically merge independently reviewed cases into an existing corpus.

    New names are appended. A matching name may replace only an unverified
    case with the same immutable identity. Review-owned evidence is the only
    ordinary mutable surface; repository relocation is accepted solely when a
    retargeted capture plan proves lineage to the original plan and both Git
    repositories identify the same pinned tree and origin.
    """

    corpus_file, corpus = _load_corpus(corpus_path)
    kind = _corpus_kind(corpus.get("kind"))
    directory = Path(case_directory).resolve()
    if not directory.is_dir():
        raise ConfigError(f"Reviewed benchmark case directory does not exist: {directory}")
    case_files = sorted(directory.glob("*.json"), key=lambda path: path.name.casefold())
    if not case_files:
        raise ConfigError("Reviewed benchmark case directory contains no JSON case files")

    existing = corpus.get("cases", [])
    if not isinstance(existing, list) or any(not isinstance(item, dict) for item in existing):
        raise ConfigError("Benchmark corpus cases must be an array of objects")
    existing_by_name: dict[str, tuple[int, dict[str, Any]]] = {}
    for index, case in enumerate(existing):
        name = str(case.get("name", "")).strip()
        folded = name.casefold()
        if not name:
            raise ConfigError(f"Benchmark corpus case {index + 1} has no name")
        if folded in existing_by_name:
            raise ConfigError(f"Benchmark corpus case name is duplicated: {name}")
        existing_by_name[folded] = (index, case)

    merged_cases = list(existing)
    additions: list[str] = []
    replacements: list[str] = []
    incoming_names: set[str] = set()
    for case_file in case_files:
        try:
            case = json.loads(case_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Cannot load reviewed benchmark case {case_file}: {exc}") from exc
        if not isinstance(case, dict):
            raise ConfigError(f"Reviewed benchmark case must be a JSON object: {case_file}")
        name = str(case.get("name", "")).strip()
        if not name:
            raise ConfigError(f"Reviewed benchmark case name is required: {case_file}")
        folded = name.casefold()
        if folded in incoming_names:
            raise ConfigError(f"Reviewed benchmark case name is duplicated: {name}")
        incoming_names.add(folded)

        evidence_blockers = _review_candidate_evidence_blockers(kind, case, case_file)
        if evidence_blockers:
            raise ConfigError(
                f"Reviewed benchmark case {name!r} failed evidence audit: "
                + "; ".join(evidence_blockers)
            )

        current = existing_by_name.get(folded)
        if current is None:
            merged_cases.append(case)
            additions.append(name)
            continue
        index, original = current
        if _case_human_verified(kind, original):
            raise ConfigError(
                f"Benchmark case {name!r} is already human verified and cannot be replaced"
            )
        _assert_review_merge_identity(kind, original, case, name)
        merged_cases[index] = case
        replacements.append(name)

    candidate = dict(corpus)
    candidate["cases"] = merged_cases
    with tempfile.NamedTemporaryFile(
        dir=corpus_file.parent,
        prefix=f".{corpus_file.name}.",
        suffix=".candidate",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
    _write_json(candidate, temporary)
    try:
        audit = audit_benchmark_corpus(temporary)
        audit_blockers = [
            f"{item['case']}: {item['reason']}" for item in audit["case_blockers"]
        ]
        if audit_blockers:
            raise ConfigError(
                "Reviewed benchmark case merge failed final corpus audit: "
                + "; ".join(audit_blockers[:20])
            )
        os.replace(temporary, corpus_file)
        audit = audit_benchmark_corpus(corpus_file)
    except Exception:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise
    return {
        "corpus": str(corpus_file),
        "added": additions,
        "added_count": len(additions),
        "replaced": replacements,
        "replaced_count": len(replacements),
        "cases": len(merged_cases),
        "audit": audit,
    }


def _case_human_verified(kind: str, case: Mapping[str, Any]) -> bool:
    if kind == "coding":
        return case.get("human_verified") is True
    truth = case.get("ground_truth")
    return isinstance(truth, dict) and truth.get("human_verified") is True


def _assert_review_merge_identity(
    kind: str,
    original: Mapping[str, Any],
    reviewed: Mapping[str, Any],
    name: str,
) -> None:
    review_owned = {
        "baseline_review",
        "human_review",
        "review_plan_source",
        "ground_truth",
        "ground_truth_source",
    }
    if kind == "coding":
        review_owned = {
            "baseline_review",
            "human_review",
            "human_verified",
            "acceptance_scenarios",
            "evaluation",
            "coding_evidence_source",
            "review_plan_source",
        }
    original_identity = {
        key: value
        for key, value in original.items()
        if key not in review_owned | {"repository", "case_plan_source"}
    }
    reviewed_identity = {
        key: value
        for key, value in reviewed.items()
        if key not in review_owned | {"repository", "case_plan_source"}
    }
    changed = sorted(
        key
        for key in set(original_identity) | set(reviewed_identity)
        if original_identity.get(key) != reviewed_identity.get(key)
    )
    if changed:
        raise ConfigError(
            f"Reviewed benchmark case {name!r} changed immutable identity fields: "
            + ", ".join(changed)
        )

    repositories_match = original.get("repository") == reviewed.get("repository")
    plan_sources_match = original.get("case_plan_source") == reviewed.get("case_plan_source")
    if repositories_match and plan_sources_match:
        return
    if not _valid_retargeted_case_lineage(original, reviewed):
        changed_sources = []
        if not repositories_match:
            changed_sources.append("repository")
        if not plan_sources_match:
            changed_sources.append("case_plan_source")
        raise ConfigError(
            f"Reviewed benchmark case {name!r} changed immutable identity fields: "
            + ", ".join(changed_sources)
        )


def _valid_retargeted_case_lineage(
    original: Mapping[str, Any], reviewed: Mapping[str, Any]
) -> bool:
    old_source = original.get("case_plan_source")
    new_source = reviewed.get("case_plan_source")
    if not isinstance(old_source, dict) or not isinstance(new_source, dict):
        return False
    old_path = Path(str(old_source.get("path", ""))).resolve()
    old_digest = str(old_source.get("sha256", "")).strip().lower()
    new_path = Path(str(new_source.get("path", ""))).resolve()
    new_digest = str(new_source.get("sha256", "")).strip().lower()
    if _path_digest(old_path) != old_digest or _path_digest(new_path) != new_digest:
        return False
    try:
        retargeted_plan = json.loads(new_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    retarget = retargeted_plan.get("retarget") if isinstance(retargeted_plan, dict) else None
    if not isinstance(retarget, dict):
        return False
    if Path(str(retarget.get("source_plan", ""))).resolve() != old_path:
        return False
    if str(retarget.get("source_sha256", "")).strip().lower() != old_digest:
        return False

    old_repository = Path(str(original.get("repository", ""))).resolve()
    new_repository = Path(str(reviewed.get("repository", ""))).resolve()
    old_origin = _normalized_git_remote(_git_config_value(old_repository, "remote.origin.url"))
    new_origin = _normalized_git_remote(_git_config_value(new_repository, "remote.origin.url"))
    if not old_origin or old_origin != new_origin:
        return False
    commit = str(original.get("base_ref", "")).strip().lower()
    if commit != str(reviewed.get("base_ref", "")).strip().lower():
        return False
    old_tree = _git_tree_id(old_repository, commit)
    return bool(old_tree and old_tree == _git_tree_id(new_repository, commit))


def audit_benchmark_corpus(
    path: str | Path,
    *,
    require_release_ready: bool = False,
    require_claim_ready: bool = False,
) -> dict[str, Any]:
    corpus_path, value = _load_corpus(path)
    if value.get("example_only") is True:
        if require_release_ready or require_claim_ready:
            raise ConfigError(
                "Example-only benchmark corpora cannot be used for release or claim audits"
            )
    kind = _corpus_kind(value.get("kind"))
    raw_cases = value.get("cases", [])
    if not isinstance(raw_cases, list) or any(
        not isinstance(item, dict) for item in raw_cases
    ):
        raise ConfigError("Benchmark corpus cases must be an array of objects")
    blockers: list[dict[str, str]] = []
    names: set[str] = set()
    task_keys: set[tuple[str, str, str]] = set()
    provenance_keys: set[tuple[str, str]] = set()
    repositories: set[str] = set()
    repository_snapshots: set[str] = set()
    dimensions: set[str] = set()
    dimension_case_counts: dict[str, int] = {}
    understanding_metric_case_counts = {
        "state_flow": 0,
        "test_mapping": 0,
        "root_cause": 0,
        "cross_layer_path": 0,
        "behavioral_readback": 0,
    }
    ready_cases = 0
    release_ready_cases = 0
    release_dimension_case_counts: dict[str, int] = {}
    claim_metric_case_counts = dict.fromkeys(
        _UNDERSTANDING_PRIMARY_CLAIM_METRICS
        if kind == "understanding"
        else _CODING_PRIMARY_CLAIM_METRICS,
        0,
    )
    release_case_blockers: list[dict[str, str]] = []
    repository_commits: dict[str, set[str]] = {}
    completeness_cache: dict[tuple[str, str], tuple[int | None, str | None]] = {}
    for index, case in enumerate(raw_cases, 1):
        label = str(case.get("name", "")).strip() or f"case-{index}"
        case_blockers: list[str] = []
        if not str(case.get("name", "")).strip():
            case_blockers.append("name is required")
        elif label in names:
            case_blockers.append("case name is duplicated")
        names.add(label)
        repository = _case_repository(case, corpus_path.parent)
        repositories.add(str(repository))
        pinned_commit = _audit_pinned_commit(
            repository, case.get("base_ref"), case_blockers
        )
        repository_key = str(repository)
        repository_commits.setdefault(repository_key, set()).add(pinned_commit)
        tree_id = _git_tree_id(repository, pinned_commit)
        if tree_id:
            repository_snapshots.add(tree_id)
        if (
            repository.is_dir()
            and re.fullmatch(r"[0-9a-f]{40}", pinned_commit)
            and not any(
                reason.startswith("base_ref does not resolve")
                for reason in case_blockers
            )
        ):
            completeness_key = (repository_key, pinned_commit)
            if completeness_key not in completeness_cache:
                completeness_cache[completeness_key] = _git_missing_object_count(
                    repository, pinned_commit
                )
            missing_count, completeness_error = completeness_cache[completeness_key]
            if completeness_error:
                case_blockers.append(
                    "unable to verify complete pinned Git tree: " + completeness_error
                )
            elif missing_count:
                case_blockers.append(
                    "pinned Git tree is incomplete; "
                    f"{missing_count} reachable object(s) are missing"
                )
        task = str(case.get("task" if kind == "understanding" else "prompt", "")).strip()
        if not task:
            case_blockers.append("task prompt is required")
        task_key = (str(repository), pinned_commit, task)
        if task and task_key in task_keys:
            case_blockers.append("repository, commit, and task duplicate another case")
        task_keys.add(task_key)
        case_dimensions = _audit_dimensions(case.get("dimensions"), case_blockers)
        dimensions.update(case_dimensions)
        for dimension in case_dimensions:
            dimension_case_counts[dimension] = dimension_case_counts.get(dimension, 0) + 1
        provenance_key = _audit_provenance(case.get("provenance"), case_blockers)
        if provenance_key is not None:
            if provenance_key in provenance_keys:
                case_blockers.append("provenance source/reference duplicates another case")
            provenance_keys.add(provenance_key)
        _audit_human_review(
            case.get("human_review"), case.get("prepared_by"), case_blockers
        )
        _audit_candidate_baseline(
            case,
            case_blockers,
            corpus_directory=corpus_path.parent,
            repository=repository,
        )
        _audit_source_metadata(
            case.get("case_plan_source"),
            "case_plan_source",
            corpus_path.parent,
            repository,
            case_blockers,
        )
        _audit_repository_task_case_binding(
            case,
            case.get("case_plan_source"),
            corpus_path.parent,
            case_blockers,
            kind=kind,
        )
        _audit_source_metadata(
            case.get("review_plan_source"),
            "review_plan_source",
            corpus_path.parent,
            repository,
            case_blockers,
        )
        if kind == "understanding":
            _audit_understanding_case(
                case,
                label,
                case_blockers,
                corpus_path.parent,
                repository,
                require_release_ready=False,
            )
            # Release evidence is a strict superset of diagnostic evidence.
            # Repository, commit, provenance, and ordinary truth failures must
            # not disappear merely because the release-only truth audit uses a
            # separate blocker list.
            release_case_reasons = list(case_blockers)
            _audit_understanding_case(
                case,
                label,
                release_case_reasons,
                corpus_path.parent,
                repository,
                require_release_ready=True,
            )
            release_case_reasons = list(dict.fromkeys(release_case_reasons))
            try:
                truth = UnderstandingGroundTruth.from_dict(
                    case.get("ground_truth", {}), f"case {label}.ground_truth"
                )
            except ConfigError:
                pass
            else:
                understanding_metric_case_counts["state_flow"] += int(bool(truth.state_flow))
                understanding_metric_case_counts["test_mapping"] += int(bool(truth.tests))
                understanding_metric_case_counts["root_cause"] += int(bool(truth.root_cause_ids))
                understanding_metric_case_counts["cross_layer_path"] += int(
                    bool(truth.cross_layer_paths)
                )
                understanding_metric_case_counts["behavioral_readback"] += int(
                    bool(truth.behavioral_readbacks)
                )
        else:
            _audit_coding_case(
                case,
                label,
                case_blockers,
                corpus_path.parent,
                repository,
            )
            release_case_reasons = list(case_blockers)
            _audit_coding_evaluator_calibration(
                case,
                label,
                release_case_reasons,
            )
        if case_blockers:
            blockers.extend({"case": label, "reason": reason} for reason in case_blockers)
        else:
            ready_cases += 1
        if release_case_reasons:
            release_case_blockers.extend(
                {"case": label, "reason": reason}
                for reason in release_case_reasons
            )
        else:
            release_ready_cases += 1
            for dimension in case_dimensions:
                release_dimension_case_counts[dimension] = (
                    release_dimension_case_counts.get(dimension, 0) + 1
                )
            for metric in claim_metric_case_counts:
                if kind == "coding" or _understanding_claim_metric_applicable(
                    metric, truth
                ):
                    claim_metric_case_counts[metric] += 1
    if not raw_cases:
        blockers.append({"case": "<corpus>", "reason": "at least one case is required"})
    release_blockers: list[str] = []
    if len(raw_cases) < 20:
        release_blockers.append(f"requires at least 20 cases; found {len(raw_cases)}")
    if len(repositories) < 3:
        release_blockers.append(
            f"requires at least 3 repositories to reduce project overfitting; found {len(repositories)}"
        )
    if len(repository_snapshots) < 3:
        release_blockers.append(
            "requires at least 3 distinct Git trees; copied repositories do not count as independent projects"
        )
    if len(dimensions) < 5:
        release_blockers.append(
            f"requires at least 5 relationship dimensions; found {len(dimensions)}"
        )
    underrepresented = sorted(
        dimension
        for dimension in dimensions
        if dimension_case_counts.get(dimension, 0) < 3
    )
    if underrepresented:
        release_blockers.append(
            "each relationship dimension needs at least 3 independent cases; "
            + ", ".join(
                f"{dimension}={dimension_case_counts.get(dimension, 0)}"
                for dimension in underrepresented
            )
        )
    if kind == "understanding":
        unmeasured_metrics = {
            dimension: count
            for dimension, count in understanding_metric_case_counts.items()
            if count < 3
        }
        if unmeasured_metrics:
            release_blockers.append(
                "understanding release metrics need non-empty human ground truth in at least "
                "3 cases each; "
                + ", ".join(
                    f"{dimension}={count}"
                    for dimension, count in sorted(unmeasured_metrics.items())
                )
            )
    if release_ready_cases != len(raw_cases):
        release_blockers.append(
            "all cases must pass the release evidence audit; "
            f"ready {release_ready_cases}/{len(raw_cases)}"
        )
    release_ready = bool(raw_cases) and not release_blockers
    frontend_backend_cases = release_dimension_case_counts.get("frontend_backend", 0)
    claim_scope = (
        "coding"
        if kind == "coding"
        else "full_product"
        if frontend_backend_cases >= 3
        else "backend_only"
    )
    required_frontend_backend_cases = 3 if kind == "understanding" else 0
    claim_scope_coverage = {
        "frontend_backend_cases": frontend_backend_cases,
        "required_frontend_backend_cases": required_frontend_backend_cases,
        "satisfied": (
            kind == "coding"
            or frontend_backend_cases >= required_frontend_backend_cases
        ),
    }
    claim_scope_blockers: list[str] = []
    if kind == "understanding" and frontend_backend_cases < required_frontend_backend_cases:
        claim_scope_blockers.append(
            "full-product superiority claims require at least "
            f"{required_frontend_backend_cases} release-audited frontend_backend cases; "
            f"found {frontend_backend_cases}"
        )
    claim_metric_case_deficits = {
        metric: DEFAULT_MINIMUM_PRIMARY_OBSERVATIONS - count
        for metric, count in claim_metric_case_counts.items()
        if count < DEFAULT_MINIMUM_PRIMARY_OBSERVATIONS
    }
    claim_readiness = {
        "minimum_primary_observations": DEFAULT_MINIMUM_PRIMARY_OBSERVATIONS,
        "observation_unit": "release_ready_case",
        "primary_metric_case_counts": dict(sorted(claim_metric_case_counts.items())),
        "primary_metric_case_deficits": dict(sorted(claim_metric_case_deficits.items())),
        "claim_scope": claim_scope,
        "claim_scope_coverage": claim_scope_coverage,
        "claim_scope_blockers": claim_scope_blockers,
        "eligible_for_claim_assessment": (
            release_ready
            and not claim_metric_case_deficits
            and not claim_scope_blockers
        ),
    }
    readiness = {
        "cases_needed": max(0, 20 - len(raw_cases)),
        "repositories_needed": max(0, 3 - len(repositories)),
        "distinct_repository_trees_needed": max(
            0, 3 - len(repository_snapshots)
        ),
        "relationship_dimensions_needed": max(0, 5 - len(dimensions)),
        "dimension_case_deficits": {
            dimension: 3 - dimension_case_counts.get(dimension, 0)
            for dimension in underrepresented
        },
        "understanding_metric_case_deficits": (
            {
                dimension: 3 - count
                for dimension, count in understanding_metric_case_counts.items()
                if count < 3
            }
            if kind == "understanding"
            else {}
        ),
        "diagnostic_cases_blocked": len(raw_cases) - ready_cases,
        "release_cases_blocked": len(raw_cases) - release_ready_cases,
        "frontend_backend_cases_needed": max(
            0, required_frontend_backend_cases - frontend_backend_cases
        ),
    }
    next_actions: list[dict[str, Any]] = []
    if readiness["diagnostic_cases_blocked"]:
        next_actions.append(
            {
                "action": "fix_case_evidence",
                "count": readiness["diagnostic_cases_blocked"],
                "cases": sorted({item["case"] for item in blockers}),
            }
        )
    release_only_cases = sorted(
        {
            item["case"]
            for item in release_case_blockers
            if item not in blockers
        }
    )
    if release_only_cases:
        next_actions.append(
            {
                "action": "complete_release_evidence",
                "count": len(release_only_cases),
                "cases": release_only_cases,
            }
        )
    for field, action in (
        ("cases_needed", "capture_more_cases"),
        ("repositories_needed", "add_independent_repositories"),
        ("distinct_repository_trees_needed", "add_distinct_repository_trees"),
        ("relationship_dimensions_needed", "add_relationship_dimensions"),
    ):
        if readiness[field]:
            next_actions.append({"action": action, "count": readiness[field]})
    if readiness["dimension_case_deficits"]:
        next_actions.append(
            {
                "action": "increase_dimension_coverage",
                "dimensions": readiness["dimension_case_deficits"],
            }
        )
    if readiness["understanding_metric_case_deficits"]:
        next_actions.append(
            {
                "action": "add_measured_understanding_truth",
                "dimensions": readiness["understanding_metric_case_deficits"],
            }
        )
    if claim_metric_case_deficits:
        next_actions.append(
            {
                "action": "increase_primary_metric_claim_coverage",
                "metrics": claim_readiness["primary_metric_case_deficits"],
            }
        )
    if claim_scope_blockers:
        next_actions.append(
            {
                "action": "add_frontend_backend_cases",
                "count": readiness["frontend_backend_cases_needed"],
                "required": required_frontend_backend_cases,
                "found": frontend_backend_cases,
            }
        )
    next_commands = _benchmark_next_commands(
        kind,
        corpus_path,
        diagnostic_cases_blocked=readiness["diagnostic_cases_blocked"],
        release_cases_blocked=readiness["release_cases_blocked"],
        cases_needed=readiness["cases_needed"],
        incomplete_repositories=any(
            bool(missing_count)
            for missing_count, error in completeness_cache.values()
            if error is None
        ),
    )
    repository_diagnostics = [
        _git_repository_diagnostic(
            Path(repository),
            sorted(commit for commit in commits if re.fullmatch(r"[0-9a-f]{40}", commit)),
            completeness_cache,
        )
        for repository, commits in sorted(repository_commits.items())
    ]
    result = {
        "protocol": CORPUS_PROTOCOL,
        "kind": kind,
        "corpus": str(corpus_path),
        "cases": len(raw_cases),
        "ready_cases": ready_cases,
        "release_ready_cases": release_ready_cases,
        "repositories": len(repositories),
        "distinct_repository_trees": len(repository_snapshots),
        "dimensions": sorted(dimensions),
        "dimension_case_counts": {
            dimension: dimension_case_counts[dimension]
            for dimension in sorted(dimension_case_counts)
        },
        "release_dimension_case_counts": {
            dimension: release_dimension_case_counts[dimension]
            for dimension in sorted(release_dimension_case_counts)
        },
        "understanding_metric_case_counts": (
            dict(sorted(understanding_metric_case_counts.items()))
            if kind == "understanding"
            else {}
        ),
        "target_case_range": [20, 30],
        "case_blockers": blockers,
        "release_case_blockers": release_case_blockers,
        "release_blockers": release_blockers,
        "readiness": readiness,
        "claim_readiness": claim_readiness,
        "claim_scope": claim_scope,
        "claim_scope_coverage": claim_scope_coverage,
        "repository_diagnostics": repository_diagnostics,
        "next_actions": next_actions,
        "next_commands": next_commands,
        "release_ready": release_ready,
        "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
    }
    if require_claim_ready and not claim_readiness["eligible_for_claim_assessment"]:
        reasons = [
            item["reason"] for item in release_case_blockers[:5]
        ] + release_blockers
        if claim_metric_case_deficits:
            reasons.append(
                "primary metric observations below "
                f"{DEFAULT_MINIMUM_PRIMARY_OBSERVATIONS}: "
                + ", ".join(
                    f"{metric}={claim_metric_case_counts[metric]}"
                    for metric in sorted(claim_metric_case_deficits)
                )
            )
        reasons.extend(claim_scope_blockers)
        raise ConfigError(
            "Benchmark corpus is not claim ready: " + "; ".join(reasons)
        )
    if require_release_ready and not release_ready:
        reasons = [
            item["reason"] for item in release_case_blockers[:5]
        ] + release_blockers
        raise ConfigError("Benchmark corpus is not release ready: " + "; ".join(reasons))
    return result


def load_understanding_capture_cases(
    path: str | Path, *, require_release_ready: bool = False
) -> dict[str, Any]:
    """Load audited corpus cases for native read-only artifact capture."""

    corpus_path, corpus = _load_corpus(path)
    if _corpus_kind(corpus.get("kind")) != "understanding":
        raise ConfigError("Native understanding artifact capture requires an understanding corpus")
    audit = audit_benchmark_corpus(
        corpus_path, require_release_ready=require_release_ready
    )
    if audit["case_blockers"] or audit["ready_cases"] != audit["cases"]:
        raise ConfigError(
            "Understanding artifacts cannot be captured until every case passes "
            "the diagnostic evidence audit"
        )
    cases = []
    for item in corpus.get("cases", []):
        cases.append(
            {
                "name": str(item.get("name", "")).strip(),
                "repository": str(_case_repository(item, corpus_path.parent)),
                "base_ref": str(item.get("base_ref", "")).strip().lower(),
                "task": str(item.get("task", "")).strip(),
                "query": str(item.get("query", "")).strip(),
            }
        )
    return {
        "corpus": str(corpus_path),
        "corpus_sha256": audit["corpus_sha256"],
        "release_ready": audit["release_ready"],
        "cases": cases,
    }


def export_benchmark_corpus(
    corpus_path: str | Path,
    output_path: str | Path,
    *,
    comparison_track: str,
    system: str,
    model: str,
    runner_type: str,
    release_gate: bool = False,
    critic: bool = False,
    artifact_directory: str | Path | None = None,
    runner_program: str | None = None,
    runner_args: Sequence[str] = (),
    runner_timeout_seconds: int = 1800,
    post_completion_observation_window_seconds: int = 86400,
) -> Path:
    source_path, corpus = _load_corpus(corpus_path)
    kind = _corpus_kind(corpus.get("kind"))
    _validate_export_identity(kind, system, runner_type, critic)
    audit = audit_benchmark_corpus(corpus_path, require_release_ready=release_gate)
    if audit["case_blockers"] or audit["ready_cases"] != audit["cases"]:
        raise ConfigError(
            "Benchmark corpus cannot be exported until every case passes the evidence audit"
        )
    artifact_root = (
        Path(artifact_directory).resolve() if artifact_directory is not None else None
    )
    if runner_type.strip().lower() == "import":
        if kind != "understanding" or artifact_root is None:
            raise ConfigError(
                "Understanding import exports require an artifact directory"
            )
        if not artifact_root.is_dir():
            raise ConfigError(f"Artifact directory does not exist: {artifact_root}")
    elif artifact_root is not None:
        raise ConfigError(
            "artifact_directory is only valid for an understanding import runner"
        )
    cases = [
        _export_case(item, kind, source_path.parent, artifact_directory=artifact_root)
        for item in corpus.get("cases", [])
    ]
    corpus_evidence: dict[str, Any] = {
        "protocol": CORPUS_PROTOCOL,
        "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "source_cases": len(cases),
        "source_repositories": int(audit["repositories"]),
        "source_repository_trees": int(audit["distinct_repository_trees"]),
        "source_dimensions": list(audit["dimensions"]),
        "claim_scope": audit["claim_scope"],
        "claim_scope_coverage": audit["claim_scope_coverage"],
    }
    if kind == "understanding":
        corpus_evidence["ground_truth_source_cases"] = sum(
            1
            for item in corpus.get("cases", [])
            if isinstance(item.get("ground_truth_source"), dict)
        )
    manifest: dict[str, Any] = {
        "comparison_track": comparison_track,
        "system": system,
        "model": model,
        "release_gate": release_gate,
        "runner": _runner_manifest(
            kind,
            runner_type,
            model,
            critic,
            runner_program=runner_program,
            runner_args=runner_args,
            runner_timeout_seconds=runner_timeout_seconds,
        ),
        "cases": cases,
        "corpus_evidence": corpus_evidence,
    }
    if kind == "coding":
        manifest["post_completion_observation_window_seconds"] = (
            post_completion_observation_window_seconds
        )
    output = Path(output_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=output.parent,
        prefix=f".{output.name}.",
        suffix=".candidate",
        delete=False,
    ) as handle:
        candidate = Path(handle.name)
    _write_json(manifest, candidate)
    try:
        if kind == "understanding":
            UnderstandingBenchmarkManifest.load(candidate)
        else:
            BenchmarkManifest.load(candidate)
    except Exception:
        try:
            candidate.unlink()
        except OSError:
            pass
        raise
    os.replace(candidate, output)
    return output


def export_coding_benchmark_suite(
    corpus_path: str | Path,
    output_directory: str | Path,
    *,
    comparison_track: str,
    models: Mapping[str, str],
    release_gate: bool = False,
    critic: bool = False,
    post_completion_observation_window_seconds: int = 86400,
) -> dict[str, Path]:
    """Export one audited coding corpus for all three comparison systems.

    The manifests share the exact corpus digest and case mapping.  They are
    staged together so a failed export cannot leave a directory that looks
    like a complete three-way experiment.
    """

    normalized_track = str(comparison_track).strip().lower()
    if normalized_track != "product":
        raise ConfigError("Native Codex/Claude Code export-suite requires comparison_track=product")
    required = ("myagent", "codex", "claude-code")
    normalized_models: dict[str, str] = {}
    for system in required:
        model = str(models.get(system, "")).strip()
        if not model:
            raise ConfigError(f"export-suite requires a non-empty model for {system}")
        normalized_models[system] = model

    source_path, corpus = _load_corpus(corpus_path)
    if _corpus_kind(corpus.get("kind")) != "coding":
        raise ConfigError("export-suite currently supports coding corpora only")
    audit_benchmark_corpus(source_path, require_release_ready=release_gate)

    output = Path(output_directory).resolve()
    if output.exists():
        raise ConfigError(f"Benchmark suite output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    exported: dict[str, Path] = {}
    try:
        for system in required:
            target = staging / f"{system}.json"
            exported[system] = export_benchmark_corpus(
                source_path,
                target,
                comparison_track=normalized_track,
                system=system,
                model=normalized_models[system],
                runner_type=system,
                release_gate=release_gate,
                critic=critic if system == "myagent" else False,
                post_completion_observation_window_seconds=(
                    post_completion_observation_window_seconds
                ),
            )
        staging.rename(output)
    except Exception:
        import shutil

        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {system: output / f"{system}.json" for system in required}


def export_understanding_benchmark_suite(
    corpus_path: str | Path,
    output_directory: str | Path,
    *,
    comparison_track: str,
    models: Mapping[str, str],
    codex_artifacts: str | Path,
    claude_code_artifacts: str | Path,
    release_gate: bool = False,
    critic: bool = False,
) -> dict[str, Path]:
    """Export a fair understanding suite without manufacturing product artifacts.

    MyAgent runs through its native runner. Codex and Claude Code use import
    manifests that point to already captured ``<case-name>.json`` adapter
    outputs. Missing artifacts stop the whole export before any manifest is
    published.
    """

    normalized_track = str(comparison_track).strip().lower()
    if normalized_track != "product":
        raise ConfigError("Native Codex/Claude Code understanding suite requires comparison_track=product")
    required = ("myagent", "codex", "claude-code")
    normalized_models: dict[str, str] = {}
    for system in required:
        model = str(models.get(system, "")).strip()
        if not model:
            raise ConfigError(f"understanding export-suite requires a non-empty model for {system}")
        normalized_models[system] = model

    source_path, corpus = _load_corpus(corpus_path)
    if _corpus_kind(corpus.get("kind")) != "understanding":
        raise ConfigError("understanding export-suite requires an understanding corpus")
    audit_benchmark_corpus(source_path, require_release_ready=release_gate)
    raw_cases = corpus.get("cases", [])
    corpus_digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
    for system, directory in {
        "codex": Path(codex_artifacts).resolve(),
        "claude-code": Path(claude_code_artifacts).resolve(),
    }.items():
        if not directory.is_dir():
            raise ConfigError(f"{system} artifact directory does not exist: {directory}")
        batch_status = directory / "batch-status.json"
        if batch_status.exists():
            from myagent.benchmark_adapters import audit_understanding_artifact_batch

            audit_understanding_artifact_batch(
                directory,
                expected_system=system,
                expected_model=normalized_models[system],
                expected_corpus_sha256=corpus_digest,
                expected_cases=[str(item.get("name", "")).strip() for item in raw_cases],
            )
        for item in raw_cases:
            name = str(item.get("name", "")).strip()
            artifact = directory / f"{name}.json"
            if not artifact.is_file():
                raise ConfigError(
                    f"{system} artifact is missing for case {name!r}: {artifact}"
                )
            repository = _case_repository(item, source_path.parent)
            try:
                artifact.resolve().relative_to(repository)
            except ValueError:
                pass
            else:
                raise ConfigError(
                    f"{system} artifact for case {name!r} must be outside the benchmark repository"
                )

    output = Path(output_directory).resolve()
    if output.exists():
        raise ConfigError(f"Benchmark suite output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    exported: dict[str, Path] = {}
    try:
        exported["myagent"] = export_benchmark_corpus(
            source_path,
            staging / "myagent.json",
            comparison_track=normalized_track,
            system="myagent",
            model=normalized_models["myagent"],
            runner_type="myagent",
            release_gate=release_gate,
            critic=critic,
        )
        exported["codex"] = export_benchmark_corpus(
            source_path,
            staging / "codex.json",
            comparison_track=normalized_track,
            system="codex",
            model=normalized_models["codex"],
            runner_type="import",
            release_gate=release_gate,
            artifact_directory=Path(codex_artifacts).resolve(),
        )
        exported["claude-code"] = export_benchmark_corpus(
            source_path,
            staging / "claude-code.json",
            comparison_track=normalized_track,
            system="claude-code",
            model=normalized_models["claude-code"],
            runner_type="import",
            release_gate=release_gate,
            artifact_directory=Path(claude_code_artifacts).resolve(),
        )
        staging.rename(output)
    except Exception:
        import shutil

        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {system: output / f"{system}.json" for system in required}


def export_understanding_harness_suite(
    corpus_path: str | Path,
    output_directory: str | Path,
    *,
    model: str,
    hermes_program: str,
    hermes_args: Sequence[str],
    runner_timeout_seconds: int = 1800,
    release_gate: bool = False,
    critic: bool = False,
) -> dict[str, Path]:
    """Atomically export a shared-model MyAgent/Hermes understanding suite."""

    normalized_model = str(model).strip()
    if not normalized_model:
        raise ConfigError("understanding harness export requires a non-empty model")
    source_path, corpus = _load_corpus(corpus_path)
    if _corpus_kind(corpus.get("kind")) != "understanding":
        raise ConfigError("understanding harness export requires an understanding corpus")
    audit_benchmark_corpus(source_path, require_release_ready=release_gate)

    output = Path(output_directory).resolve()
    if output.exists():
        raise ConfigError(f"Benchmark suite output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    required = ("myagent", "hermes")
    try:
        export_benchmark_corpus(
            source_path,
            staging / "myagent.json",
            comparison_track="harness",
            system="myagent",
            model=normalized_model,
            runner_type="myagent",
            release_gate=release_gate,
            critic=critic,
        )
        export_benchmark_corpus(
            source_path,
            staging / "hermes.json",
            comparison_track="harness",
            system="hermes",
            model=normalized_model,
            runner_type="external",
            release_gate=release_gate,
            runner_program=hermes_program,
            runner_args=hermes_args,
            runner_timeout_seconds=runner_timeout_seconds,
        )
        staging.rename(output)
    except Exception:
        import shutil

        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {system: output / f"{system}.json" for system in required}


def audit_benchmark_suite(
    kind: str,
    directory: str | Path,
    *,
    require_release_ready: bool = False,
    require_claim_ready: bool = False,
) -> dict[str, Any]:
    """Validate a generated product or shared-model harness manifest suite."""

    normalized_kind = _corpus_kind(kind)
    root = Path(directory).resolve()
    if not root.is_dir():
        raise ConfigError(f"Benchmark suite directory does not exist: {root}")
    product_systems = ("myagent", "codex", "claude-code")
    harness_systems = ("myagent", "hermes")
    manifest_names = {
        path.stem for path in root.glob("*.json") if path.is_file()
    }
    if manifest_names == set(product_systems):
        expected = product_systems
        expected_track = "product"
    elif normalized_kind == "understanding" and manifest_names == set(harness_systems):
        expected = harness_systems
        expected_track = "harness"
    else:
        allowed = "myagent.json, codex.json, claude-code.json"
        if normalized_kind == "understanding":
            allowed += " or myagent.json, hermes.json"
        found = ", ".join(sorted(f"{name}.json" for name in manifest_names)) or "none"
        raise ConfigError(
            f"Benchmark suite must contain exactly {allowed}; found: {found}"
        )
    manifests: list[tuple[str, Any, Path]] = []
    for system in expected:
        path = root / f"{system}.json"
        try:
            manifest = (
                BenchmarkManifest.load(path)
                if normalized_kind == "coding"
                else UnderstandingBenchmarkManifest.load(path)
            )
        except ConfigError:
            raise
        if str(manifest.system).strip().lower() != system:
            raise ConfigError(
                f"Benchmark suite file {path.name} declares system={manifest.system!r}, expected {system!r}"
            )
        runner_type = str(manifest.runner.type).strip().lower()
        expected_runner = "myagent" if system == "myagent" else "external"
        if normalized_kind == "understanding" and expected_track == "product":
            expected_runner = "myagent" if system == "myagent" else "import"
        if runner_type != expected_runner:
            raise ConfigError(
                f"Benchmark suite {system}.json must use runner={expected_runner}, found {runner_type}"
            )
        manifests.append((system, manifest, path))

    tracks = {manifest.comparison_track for _system, manifest, _path in manifests}
    fingerprints = {manifest.suite_fingerprint() for _system, manifest, _path in manifests}
    release_values = {bool(manifest.release_gate) for _system, manifest, _path in manifests}
    if len(tracks) != 1 or len(fingerprints) != 1 or len(release_values) != 1:
        raise ConfigError(
            "Benchmark suite manifests must share comparison_track, suite_fingerprint, and release_gate"
        )
    if next(iter(tracks)) != expected_track:
        raise ConfigError(
            f"Benchmark suite topology requires comparison_track={expected_track}"
        )
    release_gate = next(iter(release_values))
    if require_release_ready and not release_gate:
        raise ConfigError("Benchmark suite is not marked release_gate=true")
    models = {str(manifest.model).strip() for _system, manifest, _path in manifests}
    if expected_track == "harness" and (len(models) != 1 or "" in models):
        raise ConfigError(
            "Understanding harness suite requires MyAgent and Hermes to use exactly the same model"
        )
    corpus_sources = {
        str((manifest.corpus_evidence or {}).get("source_sha256", ""))
        for _system, manifest, _path in manifests
    }
    if len(corpus_sources) != 1 or "" in corpus_sources:
        raise ConfigError("Benchmark suite manifests must share corpus source provenance")
    corpus_evidence = next(
        (
            manifest.corpus_evidence
            for _system, manifest, _path in manifests
            if isinstance(manifest.corpus_evidence, dict)
        ),
        None,
    )
    claim_metric_case_counts = {
        metric: 0
        for metric in (
            _CODING_PRIMARY_CLAIM_METRICS
            if normalized_kind == "coding"
            else _UNDERSTANDING_PRIMARY_CLAIM_METRICS
        )
    }
    if normalized_kind == "coding":
        # Every coding case produces one observation for every primary metric;
        # the manifest loader already enforces the release case minimum.
        case_count = len(manifests[0][1].cases)
        claim_metric_case_counts = {
            metric: case_count for metric in claim_metric_case_counts
        }
    else:
        # Keep this calculation identical to the corpus scorer. In particular,
        # an upstream-caller-only case is not an execution-path observation.
        cases = manifests[0][1].cases
        claim_metric_case_counts = {
            metric: sum(
                _understanding_claim_metric_applicable(metric, case.ground_truth)
                for case in cases
            )
            for metric in _UNDERSTANDING_PRIMARY_CLAIM_METRICS
        }
    claim_metric_case_deficits = {
        metric: DEFAULT_MINIMUM_PRIMARY_OBSERVATIONS - count
        for metric, count in claim_metric_case_counts.items()
        if count < DEFAULT_MINIMUM_PRIMARY_OBSERVATIONS
    }
    claim_scope = (
        str(corpus_evidence.get("claim_scope", "")).strip().lower()
        if isinstance(corpus_evidence, dict)
        else ""
    )
    claim_scope_coverage = (
        corpus_evidence.get("claim_scope_coverage")
        if isinstance(corpus_evidence, dict)
        else None
    )
    claim_scope_blockers: list[str] = []
    if normalized_kind == "understanding":
        if not isinstance(claim_scope_coverage, dict):
            claim_scope_blockers.append(
                "understanding suite is missing claim_scope_coverage provenance"
            )
        elif claim_scope != "full_product":
            claim_scope_blockers.append(
                "understanding superiority claims require full_product claim scope"
            )
        elif not bool(claim_scope_coverage.get("satisfied")):
            claim_scope_blockers.append(
                "understanding suite claim_scope_coverage is not satisfied"
            )
    claim_readiness = {
        "minimum_primary_observations": DEFAULT_MINIMUM_PRIMARY_OBSERVATIONS,
        "observation_unit": (
            "release_ready_case" if release_gate else "manifest_case"
        ),
        "primary_metric_case_counts": dict(sorted(claim_metric_case_counts.items())),
        "primary_metric_case_deficits": dict(sorted(claim_metric_case_deficits.items())),
        "claim_scope": claim_scope or None,
        "claim_scope_coverage": claim_scope_coverage,
        "claim_scope_blockers": claim_scope_blockers,
        "eligible_for_claim_assessment": bool(
            release_gate
            and not claim_metric_case_deficits
            and not claim_scope_blockers
        ),
    }
    if require_claim_ready and not claim_readiness["eligible_for_claim_assessment"]:
        reasons = list(claim_scope_blockers)
        if not release_gate:
            reasons.append("suite is not marked release_gate=true")
        if claim_metric_case_deficits:
            reasons.append(
                "primary metric observations below "
                f"{DEFAULT_MINIMUM_PRIMARY_OBSERVATIONS}: "
                + ", ".join(
                    f"{metric}={claim_metric_case_counts[metric]}"
                    for metric in sorted(claim_metric_case_deficits)
                )
            )
        raise ConfigError("Benchmark suite is not claim ready: " + "; ".join(reasons))
    return {
        "kind": normalized_kind,
        "directory": str(root),
        "systems": list(expected),
        "comparison_track": next(iter(tracks)),
        "suite_fingerprint": next(iter(fingerprints)),
        "release_gate": release_gate,
        "model": next(iter(models)) if len(models) == 1 else None,
        "corpus_source_sha256": next(iter(corpus_sources)),
        "claim_scope": (
            corpus_evidence.get("claim_scope")
            if isinstance(corpus_evidence, dict)
            else None
        ),
        "claim_scope_coverage": (
            corpus_evidence.get("claim_scope_coverage")
            if isinstance(corpus_evidence, dict)
            else None
        ),
        "claim_readiness": claim_readiness,
        "manifests": {system: str(path) for system, _manifest, path in manifests},
    }


def _understanding_claim_metric_applicable(
    metric: str, truth: UnderstandingGroundTruth
) -> bool:
    """Mirror the scorer's per-case applicability for primary claim metrics."""

    truth_fields = {
        "relationship_recall": "relationships",
        "critical_omission_rate": "critical_relationships",
        "execution_path_accuracy": "execution_paths",
        "state_flow_accuracy": "state_flow",
    }
    field = truth_fields.get(metric)
    if field is not None:
        return bool(getattr(truth, field))
    return metric == "unsupported_claim_rate"


def _audit_understanding_case(
    case: dict[str, Any],
    label: str,
    blockers: list[str],
    corpus_directory: Path,
    repository: Path,
    *,
    require_release_ready: bool = False,
) -> None:
    if not str(case.get("query", "")).strip():
        blockers.append("query is required")
    try:
        truth = UnderstandingGroundTruth.from_dict(
            case.get("ground_truth", {}), f"case {label}.ground_truth"
        )
    except ConfigError as exc:
        blockers.append(str(exc))
        return
    if not truth.human_verified:
        blockers.append("ground_truth.human_verified must be true")
    raw_truth = case.get("ground_truth")
    _require_review_checklist_for_captured_case(case, blockers)
    task_analysis_review_required = isinstance(raw_truth, dict) and (
        raw_truth.get("task_analysis_review_protocol")
        == "myagent-task-analysis-review-v1"
    )
    if task_analysis_review_required and "task_analysis_review" not in raw_truth:
        blockers.append(
            "task analysis review protocol requires ground_truth.task_analysis_review"
        )
    if task_analysis_review_required and isinstance(raw_truth, dict):
        _audit_task_analysis_ground_truth(
            IntentRouter().analyze(str(case.get("task", ""))),
            raw_truth.get("task_analysis_review"),
            blockers,
        )
    checklist_required = isinstance(raw_truth, dict) and (
        raw_truth.get("review_checklist_required") is True
        or raw_truth.get("review_checklist_protocol")
        == "myagent-review-checklist-v1"
    )
    if checklist_required and "review_checklist" not in raw_truth:
        blockers.append(
            "ground truth checklist protocol requires ground_truth.review_checklist"
        )
    if isinstance(raw_truth, dict) and "review_checklist" in raw_truth:
        _validate_authoring_instructions(raw_truth.get("authoring_instructions"), blockers)
        _audit_ground_truth_checklist(raw_truth["review_checklist"], blockers)
        _audit_authored_ground_truth(
            raw_truth,
            blockers,
            corpus_directory=corpus_directory,
            repository=repository,
        )
        _audit_ground_truth_candidate_stripping(raw_truth, blockers)
    if isinstance(raw_truth, dict) and (
        raw_truth.get("static_candidate_only") is True
        or isinstance(raw_truth.get("static_candidate_source"), dict)
        or isinstance(raw_truth.get("candidate_fields"), dict)
        or isinstance(raw_truth.get("candidate_navigation_evidence"), list)
    ):
        blockers.append(
            "ground truth contains static candidate markers; an independent reviewer must "
            "replace candidates and remove static_candidate_only metadata"
        )
    if not truth.critical_relationships_declared or not truth.critical_relationships:
        blockers.append("ground truth needs explicit non-empty critical_relationships")
    if not (
        truth.forward_execution_paths_declared
        and truth.forward_execution_paths
        or truth.upstream_callers_declared
        and truth.upstream_callers
    ):
        blockers.append(
            "ground truth needs an explicit non-empty forward_execution_paths or upstream_callers"
        )
    if require_release_ready:
        missing_domains = [
            name
            for name, declared in (
                ("symbols", truth.symbols_declared),
                ("relationships", truth.relationships_declared),
                ("tests", truth.tests_declared),
                ("root_cause_ids", truth.root_cause_ids_declared),
            )
            if not declared
        ]
        if missing_domains:
            blockers.append(
                "ground truth must explicitly declare exhaustive claim domains "
                "(empty arrays are allowed): " + ", ".join(missing_domains)
            )
    dimensions = {
        str(item).strip().lower()
        for item in case.get("dimensions", [])
        if str(item).strip()
    }
    dimension_truth = {
        "root_cause": bool(truth.root_cause_ids),
        "state_flow": bool(truth.state_flow),
        "test_mapping": bool(truth.tests),
    }
    relationship_types = {item.edge_type for item in truth.relationships}
    dimension_truth.update(
        {
            dimension: all(relationship_types & group for group in required_groups)
            for dimension, required_groups in _DIMENSION_RELATIONSHIP_REQUIREMENTS.items()
        }
    )
    for dimension in sorted(dimensions & dimension_truth.keys()):
        if not dimension_truth[dimension]:
            if dimension in _DIMENSION_RELATIONSHIP_REQUIREMENTS:
                required_groups = _DIMENSION_RELATIONSHIP_REQUIREMENTS[dimension]
                expected = " and ".join(
                    "one of " + ", ".join(sorted(group))
                    for group in required_groups
                    if not relationship_types & group
                )
                expected += " relationships"
            else:
                expected = f"non-empty ground_truth.{_DIMENSION_TRUTH_FIELDS[dimension]}"
            blockers.append(f"{dimension} dimension requires {expected}")
    if "cross_layer_path" in dimensions and not truth.cross_layer_paths:
        blockers.append(
            "cross_layer_path dimension requires non-empty ground_truth.cross_layer_paths"
        )
    if "behavioral_readback" in dimensions and not truth.behavioral_readbacks:
        blockers.append(
            "behavioral_readback dimension requires non-empty ground_truth.behavioral_readbacks"
        )
    source = case.get("ground_truth_source")
    if source is None and require_release_ready:
        blockers.append(
            "release understanding cases require ground_truth_source with an external annotation file"
        )
        return
    if source is not None:
        if not isinstance(source, dict):
            blockers.append("ground_truth_source must be an object")
        else:
            source_path = Path(str(source.get("path", "")).strip())
            if not source_path.is_absolute():
                source_path = (corpus_directory / source_path).resolve()
            else:
                source_path = source_path.resolve()
            digest = str(source.get("sha256", "")).strip().lower()
            try:
                source_path.relative_to(repository)
            except ValueError:
                pass
            else:
                blockers.append(
                    "ground_truth_source.path must be outside the benchmark repository"
                )
            if not source_path.is_file():
                blockers.append("ground_truth_source.path does not exist")
            elif not re.fullmatch(r"[0-9a-f]{64}", digest):
                blockers.append("ground_truth_source.sha256 must be a 64-character lowercase hex digest")
            else:
                actual = _path_digest(source_path)
                if actual != digest:
                    blockers.append("ground_truth_source.sha256 does not match source content")
                else:
                    _audit_ground_truth_source_content(
                        source_path,
                        case.get("ground_truth"),
                        blockers,
                    )
            _audit_date(
                str(source.get("captured_at", "")).strip(),
                "ground_truth_source.captured_at",
                blockers,
            )


def _audit_ground_truth_source_content(
    source_path: Path,
    case_ground_truth: Any,
    blockers: list[str],
) -> None:
    """Bind the external annotation file to the truth stored in the case.

    The source is allowed to be either the raw ground-truth object or an
    object wrapping it in ``ground_truth``.  ``human_verified`` is deliberately
    ignored because review tooling adds that assertion to the case after the
    source is authored.  All other fields must match canonically; a valid hash
    alone must not make an unrelated annotation file look independent.
    """
    try:
        source_value = json.loads(source_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        blockers.append(f"ground_truth_source JSON could not be read: {exc}")
        return
    if not isinstance(source_value, dict):
        blockers.append("ground_truth_source JSON must be an object")
        return
    wrapped = source_value.get("ground_truth")
    if wrapped is not None:
        if not isinstance(wrapped, dict):
            blockers.append("ground_truth_source.ground_truth must be an object")
            return
        source_value = wrapped
    if not isinstance(case_ground_truth, dict):
        blockers.append("case ground_truth must be an object when ground_truth_source is present")
        return
    source_normalized = dict(source_value)
    case_normalized = dict(case_ground_truth)
    source_normalized.pop("human_verified", None)
    case_normalized.pop("human_verified", None)
    source_json = json.dumps(
        source_normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    case_json = json.dumps(
        case_normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    if source_json != case_json:
        blockers.append(
            "ground_truth_source content does not match case ground_truth"
        )


def _audit_coding_case(
    case: dict[str, Any],
    label: str,
    blockers: list[str],
    corpus_directory: Path,
    repository: Path,
) -> None:
    evidence_source = case.get("coding_evidence_source")
    _audit_source_metadata(
        evidence_source,
        "coding_evidence_source",
        corpus_directory,
        repository,
        blockers,
    )
    if isinstance(evidence_source, dict):
        source_value = str(evidence_source.get("path", "")).strip()
        if source_value:
            source_path = Path(source_value)
            source_path = (
                source_path
                if source_path.is_absolute()
                else corpus_directory / source_path
            ).resolve()
            if source_path.is_file():
                try:
                    source_evidence = _load_coding_review_evidence(source_path)
                except ConfigError as exc:
                    blockers.append(str(exc))
                else:
                    expected = {
                        "human_verified": case.get("human_verified") is True,
                        "acceptance_scenarios": case.get("acceptance_scenarios"),
                        "evaluation": case.get("evaluation"),
                    }
                    if source_evidence != expected:
                        blockers.append(
                            "coding_evidence_source content does not match case evidence"
                        )
    if case.get("human_verified") is not True:
        blockers.append("human_verified must be true")
    scenarios = case.get("acceptance_scenarios", [])
    if not isinstance(scenarios, list) or not scenarios or any(
        not isinstance(item, str) or not item.strip() for item in scenarios
    ):
        blockers.append("acceptance_scenarios needs at least one non-empty scenario")
    raw_evaluation = case.get("evaluation", [])
    if not isinstance(raw_evaluation, list) or not raw_evaluation:
        blockers.append("evaluation needs acceptance and regression commands")
        return
    purposes: set[str] = set()
    for index, item in enumerate(raw_evaluation, 1):
        if not isinstance(item, dict):
            blockers.append(f"evaluation {index} must be an object")
            continue
        try:
            spec = ProcessSpec.from_dict(item, f"case {label} evaluation {index}")
        except (ConfigError, TypeError, ValueError) as exc:
            blockers.append(str(exc))
            continue
        purposes.add(spec.purpose)
        if str(item.get("visibility", "")).strip().lower() != "hidden":
            blockers.append(f"evaluation {index} visibility must be hidden")
        digest = str(item.get("fixture_sha256", "")).strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or digest == "0" * 64:
            blockers.append(
                f"evaluation {index} fixture_sha256 must be a non-placeholder "
                "64-character lowercase hex digest"
            )
        fixture_value = str(item.get("fixture", "")).strip()
        if not fixture_value:
            blockers.append(f"evaluation {index} fixture is required")
            continue
        fixture = Path(fixture_value)
        if not fixture.is_absolute():
            fixture = corpus_directory / fixture
        fixture = fixture.resolve()
        try:
            fixture.relative_to(repository)
        except ValueError:
            pass
        else:
            blockers.append(
                f"evaluation {index} hidden fixture must be outside the agent repository"
            )
        actual_digest = _path_digest(fixture)
        if actual_digest is None:
            blockers.append(f"evaluation {index} fixture does not exist or is unreadable")
        elif digest and actual_digest != digest:
            blockers.append(
                f"evaluation {index} fixture_sha256 does not match fixture content"
            )
        command_parts = [str(item.get("program", "")), *map(str, item.get("args", []))]
        if os.path.normcase(str(fixture)) not in {
            os.path.normcase(
                str(
                    (
                        Path(part)
                        if Path(part).is_absolute()
                        else corpus_directory / part
                    ).resolve()
                )
            )
            for part in command_parts
            if part.strip() and not part.startswith("-")
        }:
            blockers.append(
                f"evaluation {index} command must explicitly execute its declared hidden fixture"
            )
    if purposes != {"acceptance", "regression"}:
        blockers.append("evaluation must contain both acceptance and regression purposes")


def _audit_coding_evaluator_calibration(
    case: Mapping[str, Any],
    label: str,
    blockers: list[str],
) -> None:
    """Require hidden evaluators to be exercised on the pinned base commit.

    The ordinary case audit validates that fixtures are hidden, readable, and
    hash-bound.  Release evidence also needs an observation that the evaluator
    discriminates the pre-fix baseline: acceptance must fail and regression
    must pass.  Only the exit result and an output digest are persisted, so the
    hidden evaluator output is not exposed through the corpus.
    """

    # Older hand-authored corpora can still be inspected for diagnostics.  The
    # strict calibration gate applies to evidence-bound cases produced by the
    # independent review workflow, where the reviewer manifest is available to
    # bind this additional observation.
    if not isinstance(case.get("coding_evidence_source"), Mapping):
        return
    raw_evaluation = case.get("evaluation", [])
    if not isinstance(raw_evaluation, list):
        blockers.append("release coding evidence requires evaluator calibration")
        return
    base_ref = str(case.get("base_ref", "")).strip().lower()
    for index, raw_item in enumerate(raw_evaluation, 1):
        prefix = f"evaluation {index}"
        if not isinstance(raw_item, Mapping):
            blockers.append(f"{prefix} calibration is missing")
            continue
        purpose = str(raw_item.get("purpose", "")).strip().lower()
        calibration = raw_item.get("calibration")
        if not isinstance(calibration, Mapping):
            blockers.append(f"{prefix} requires pinned-base evaluator calibration")
            continue
        if calibration.get("protocol") != CODING_EVALUATOR_CALIBRATION_PROTOCOL:
            blockers.append(
                f"{prefix} calibration.protocol must be {CODING_EVALUATOR_CALIBRATION_PROTOCOL}"
            )
        if str(calibration.get("base_ref", "")).strip().lower() != base_ref:
            blockers.append(f"{prefix} calibration.base_ref does not match case base_ref")
        expected = calibration.get("expected_passed")
        observed = calibration.get("observed_passed")
        if not isinstance(expected, bool) or not isinstance(observed, bool):
            blockers.append(f"{prefix} calibration expected_passed/observed_passed must be boolean")
        else:
            required = purpose == "regression"
            if expected is not required:
                blockers.append(
                    f"{prefix} calibration expected_passed must be {str(required).lower()} "
                    f"for {purpose or 'unknown'} evaluator"
                )
            if observed is not expected:
                blockers.append(f"{prefix} calibration observed result does not match expected result")
        exit_code = calibration.get("exit_code")
        if not isinstance(exit_code, int) or isinstance(exit_code, bool):
            blockers.append(f"{prefix} calibration.exit_code must be an integer")
        elif isinstance(observed, bool) and (exit_code == 0) is not observed:
            blockers.append(f"{prefix} calibration.exit_code does not match observed result")
        output_digest = str(calibration.get("output_sha256", "")).strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", output_digest):
            blockers.append(f"{prefix} calibration.output_sha256 must be a 64-character lowercase hex digest")
        fixture_digest = str(raw_item.get("fixture_sha256", "")).strip().lower()
        if str(calibration.get("fixture_sha256", "")).strip().lower() != fixture_digest:
            blockers.append(f"{prefix} calibration.fixture_sha256 does not match evaluator fixture")
        _audit_date(
            str(calibration.get("calibrated_at", "")).strip(),
            f"{prefix}.calibration.calibrated_at",
            blockers,
        )
        fix_verification = calibration.get("fix_verification")
        if not isinstance(fix_verification, Mapping):
            blockers.append(
                f"{prefix} requires known-fix evaluator verification"
            )
            continue
        if (
            fix_verification.get("protocol")
            != CODING_EVALUATOR_FIX_VERIFICATION_PROTOCOL
        ):
            blockers.append(
                f"{prefix} calibration.fix_verification.protocol must be "
                f"{CODING_EVALUATOR_FIX_VERIFICATION_PROTOCOL}"
            )
        provenance = case.get("provenance")
        fix_ref = (
            provenance.get("reference")
            if isinstance(provenance, Mapping)
            else None
        )
        try:
            expected_fix_ref = pinned_commit_sha(
                fix_ref, "case.provenance.reference"
            )
        except ConfigError:
            expected_fix_ref = ""
        if str(fix_verification.get("fix_ref", "")).strip().lower() != expected_fix_ref:
            blockers.append(
                f"{prefix} calibration.fix_verification.fix_ref does not match case provenance"
            )
        fix_expected = fix_verification.get("expected_passed")
        fix_observed = fix_verification.get("observed_passed")
        if fix_expected is not True or fix_observed is not True:
            blockers.append(
                f"{prefix} known-fix verification must record expected and observed pass"
            )
        fix_exit_code = fix_verification.get("exit_code")
        if not isinstance(fix_exit_code, int) or isinstance(fix_exit_code, bool):
            blockers.append(
                f"{prefix} calibration.fix_verification.exit_code must be an integer"
            )
        elif fix_exit_code != 0:
            blockers.append(
                f"{prefix} calibration.fix_verification.exit_code must be zero"
            )
        fix_output_digest = str(
            fix_verification.get("output_sha256", "")
        ).strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", fix_output_digest):
            blockers.append(
                f"{prefix} calibration.fix_verification.output_sha256 must be a 64-character lowercase hex digest"
            )
        if (
            str(fix_verification.get("fixture_sha256", "")).strip().lower()
            != fixture_digest
        ):
            blockers.append(
                f"{prefix} calibration.fix_verification.fixture_sha256 does not match evaluator fixture"
            )
        _audit_date(
            str(fix_verification.get("verified_at", "")).strip(),
            f"{prefix}.calibration.fix_verification.verified_at",
            blockers,
        )


def _audit_dimensions(value: Any, blockers: list[str]) -> set[str]:
    if not isinstance(value, list) or not value:
        blockers.append("dimensions needs at least one corpus dimension")
        return set()
    dimensions = {str(item).strip().lower() for item in value if str(item).strip()}
    unsupported = sorted(dimensions - CORPUS_DIMENSIONS)
    if unsupported:
        blockers.append("unsupported dimensions: " + ", ".join(unsupported))
    return dimensions & CORPUS_DIMENSIONS


def _normalize_case_dimensions(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ConfigError(f"{label} must be a non-empty array")
    dimensions: list[str] = []
    for raw in value:
        if not isinstance(raw, str) or not raw.strip():
            raise ConfigError(f"{label} entries must be non-empty strings")
        dimension = raw.strip().lower()
        if dimension not in CORPUS_DIMENSIONS:
            raise ConfigError(
                f"{label} contains unsupported dimension {dimension!r}; expected one of: "
                + ", ".join(sorted(CORPUS_DIMENSIONS))
            )
        if dimension in dimensions:
            raise ConfigError(f"{label} contains duplicate dimension {dimension!r}")
        dimensions.append(dimension)
    return tuple(dimensions)


def _audit_provenance(
    value: Any, blockers: list[str]
) -> tuple[str, str] | None:
    if not isinstance(value, dict):
        blockers.append("provenance object is required")
        return None
    source = str(value.get("source", "")).strip().lower()
    reference = str(value.get("reference", "")).strip()
    captured_at = str(value.get("captured_at", "")).strip()
    if source not in PROVENANCE_SOURCES:
        blockers.append(
            "provenance.source must identify an issue, PR, commit, bug report, or reproduction"
        )
    if not reference:
        blockers.append("provenance.reference is required")
    _audit_date(captured_at, "provenance.captured_at", blockers)
    return (
        (source, reference.casefold())
        if source in PROVENANCE_SOURCES and reference
        else None
    )


def _audit_human_review(
    value: Any, prepared_by_value: Any, blockers: list[str]
) -> None:
    prepared_by = str(prepared_by_value or "").strip()
    if not prepared_by:
        blockers.append("prepared_by is required")
    if not isinstance(value, dict):
        blockers.append("human_review object is required")
        return
    reviewer = str(value.get("reviewer", "")).strip()
    if not reviewer:
        blockers.append("human_review.reviewer is required")
    elif prepared_by and reviewer.casefold() == prepared_by.casefold():
        blockers.append("human_review.reviewer must differ from prepared_by")
    if not str(value.get("notes", "")).strip():
        blockers.append("human_review.notes must describe the independent evidence checked")
    _audit_date(
        str(value.get("reviewed_at", "")).strip(),
        "human_review.reviewed_at",
        blockers,
    )


def _candidate_baseline_confirmation_required(case: Mapping[str, Any]) -> bool:
    candidate = case.get("candidate_source")
    return (
        isinstance(candidate, Mapping)
        and candidate.get("human_confirmation_required") is True
    )


def _candidate_fix_reference(candidate: Mapping[str, Any]) -> str:
    base_rule = str(candidate.get("base_rule", "")).strip()
    field = "fix_commit" if base_rule == REPOSITORY_DIRECT_COMMIT_BASE_RULE else "fix_pr"
    return str(candidate.get(field, "")).strip()


def _candidate_baseline_evidence_template(case: Mapping[str, Any]) -> dict[str, Any]:
    candidate = case.get("candidate_source")
    candidate = candidate if isinstance(candidate, Mapping) else {}
    return {
        "protocol": CANDIDATE_BASELINE_EVIDENCE_PROTOCOL,
        "case": str(case.get("name", "")).strip(),
        "base_ref": str(case.get("base_ref", "")).strip(),
        "reviewer": "",
        "reviewed_at": "",
        "issue": str(candidate.get("issue", "")).strip(),
        "fix_reference": _candidate_fix_reference(candidate),
        "issue_checked": False,
        "fix_checked": False,
        "pre_fix_reproduction": {
            "reproduced": False,
            "command": [],
            "exit_code": None,
            "expected_behavior": "",
            "observed_behavior": "",
            "artifacts": [],
        },
    }


def _audit_candidate_baseline_evidence_content(
    value: Any,
    *,
    source_path: Path,
    case: Mapping[str, Any],
    reviewer: str,
    repository: Path,
    blockers: list[str],
) -> None:
    label = "baseline_review.evidence_source"
    if not isinstance(value, Mapping):
        blockers.append(f"{label} JSON must be an object")
        return
    if value.get("protocol") != CANDIDATE_BASELINE_EVIDENCE_PROTOCOL:
        blockers.append(f"{label} uses an unsupported protocol")
    if str(value.get("case", "")).strip() != str(case.get("name", "")).strip():
        blockers.append(f"{label} case does not match the benchmark case")
    if str(value.get("base_ref", "")).strip().lower() != str(
        case.get("base_ref", "")
    ).strip().lower():
        blockers.append(f"{label} base_ref does not match the benchmark case")
    evidence_reviewer = str(value.get("reviewer", "")).strip()
    if not evidence_reviewer:
        blockers.append(f"{label} reviewer is required")
    elif reviewer and evidence_reviewer.casefold() != reviewer.casefold():
        blockers.append(f"{label} reviewer does not match baseline_review.reviewer")
    _audit_date(
        str(value.get("reviewed_at", "")).strip(),
        f"{label}.reviewed_at",
        blockers,
    )

    candidate = case.get("candidate_source")
    candidate = candidate if isinstance(candidate, Mapping) else {}
    if str(value.get("issue", "")).strip() != str(candidate.get("issue", "")).strip():
        blockers.append(f"{label} issue does not match candidate_source.issue")
    if str(value.get("fix_reference", "")).strip() != _candidate_fix_reference(candidate):
        blockers.append(f"{label} fix_reference does not match candidate_source")
    if value.get("issue_checked") is not True:
        blockers.append(f"{label} must record issue_checked=true")
    if value.get("fix_checked") is not True:
        blockers.append(f"{label} must record fix_checked=true")

    reproduction = value.get("pre_fix_reproduction")
    if not isinstance(reproduction, Mapping):
        blockers.append(f"{label}.pre_fix_reproduction must be an object")
        return
    if reproduction.get("reproduced") is not True:
        blockers.append(f"{label} must record a successful pre-fix reproduction")
    command = reproduction.get("command")
    if (
        not isinstance(command, list)
        or not command
        or any(not isinstance(part, str) or not part.strip() for part in command)
    ):
        blockers.append(f"{label}.pre_fix_reproduction.command must be a non-empty string array")
    exit_code = reproduction.get("exit_code")
    if isinstance(exit_code, bool) or not isinstance(exit_code, int):
        blockers.append(f"{label}.pre_fix_reproduction.exit_code must be an integer")
    for field in ("expected_behavior", "observed_behavior"):
        if not str(reproduction.get(field, "")).strip():
            blockers.append(f"{label}.pre_fix_reproduction.{field} is required")

    artifacts = reproduction.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        blockers.append(f"{label}.pre_fix_reproduction.artifacts must be a non-empty array")
        return
    seen_paths: set[Path] = set()
    for index, artifact in enumerate(artifacts, 1):
        artifact_label = f"{label}.pre_fix_reproduction.artifacts[{index}]"
        if not isinstance(artifact, Mapping):
            blockers.append(f"{artifact_label} must be an object")
            continue
        kind = str(artifact.get("kind", "")).strip()
        if kind not in CANDIDATE_BASELINE_ARTIFACT_KINDS:
            blockers.append(
                f"{artifact_label}.kind must be one of "
                + ", ".join(sorted(CANDIDATE_BASELINE_ARTIFACT_KINDS))
            )
        raw_path = str(artifact.get("path", "")).strip()
        if not raw_path:
            blockers.append(f"{artifact_label}.path is required")
            continue
        artifact_path = Path(raw_path)
        artifact_path = (
            artifact_path if artifact_path.is_absolute() else source_path.parent / artifact_path
        ).resolve()
        if artifact_path in seen_paths:
            blockers.append(f"{artifact_label}.path is duplicated")
        seen_paths.add(artifact_path)
        if artifact_path == source_path:
            blockers.append(f"{artifact_label}.path must not reference the evidence manifest")
        try:
            artifact_path.relative_to(repository)
        except ValueError:
            pass
        else:
            blockers.append(f"{artifact_label}.path must be outside the benchmark repository")
        digest = str(artifact.get("sha256", "")).strip().lower()
        if not artifact_path.is_file():
            blockers.append(f"{artifact_label}.path does not exist")
        elif not re.fullmatch(r"[0-9a-f]{64}", digest):
            blockers.append(f"{artifact_label}.sha256 must be a 64-character lowercase hex digest")
        elif _path_digest(artifact_path) != digest:
            blockers.append(f"{artifact_label}.sha256 does not match artifact content")


def _load_candidate_baseline_evidence(
    path: Path,
    *,
    case: Mapping[str, Any],
    reviewer: str,
    repository: Path,
) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load candidate baseline evidence {path}: {exc}") from exc
    blockers: list[str] = []
    try:
        path.relative_to(repository)
    except ValueError:
        pass
    else:
        blockers.append(
            "baseline_review.evidence_source.path must be outside the benchmark repository"
        )
    _audit_candidate_baseline_evidence_content(
        value,
        source_path=path,
        case=case,
        reviewer=reviewer,
        repository=repository,
        blockers=blockers,
    )
    if blockers:
        raise ConfigError("Candidate baseline evidence is invalid: " + "; ".join(blockers))
    return dict(value)


def _audit_candidate_baseline(
    case: Mapping[str, Any],
    blockers: list[str],
    *,
    corpus_directory: Path,
    repository: Path,
) -> None:
    candidate = case.get("candidate_source")
    baseline_review = case.get("baseline_review")
    if candidate is None:
        if baseline_review is not None:
            blockers.append("baseline_review requires candidate_source")
        return
    if not isinstance(candidate, Mapping):
        blockers.append("candidate_source must be an object")
        return
    if candidate.get("human_confirmation_required") is not True:
        blockers.append("candidate_source must require independent baseline confirmation")
    base_rule = str(candidate.get("base_rule", "")).strip()
    if base_rule not in REPOSITORY_BASE_RULES:
        blockers.append("candidate_source.base_rule is missing or unsupported")
    required_fields = (
        ("issue", "fix_commit", "commit_ref")
        if base_rule == REPOSITORY_DIRECT_COMMIT_BASE_RULE
        else ("issue", "fix_pr", "merge_ref", "head_ref")
    )
    for field in required_fields:
        if not str(candidate.get(field, "")).strip():
            blockers.append(f"candidate_source.{field} is required")
    forbidden_fields = (
        ("fix_pr", "merge_ref", "head_ref")
        if base_rule == REPOSITORY_DIRECT_COMMIT_BASE_RULE
        else ("fix_commit", "commit_ref")
    )
    for field in forbidden_fields:
        if str(candidate.get(field, "")).strip():
            blockers.append(
                f"candidate_source.{field} is not allowed for base rule {base_rule}"
            )
    if not isinstance(baseline_review, Mapping):
        blockers.append("candidate baseline requires baseline_review")
        return
    if baseline_review.get("confirmed") is not True:
        blockers.append("candidate baseline must be explicitly confirmed")
    reviewer = str(baseline_review.get("reviewer", "")).strip()
    human_review = case.get("human_review")
    human_reviewer = (
        str(human_review.get("reviewer", "")).strip()
        if isinstance(human_review, Mapping)
        else ""
    )
    if not reviewer:
        blockers.append("baseline_review.reviewer is required")
    elif human_reviewer and reviewer.casefold() != human_reviewer.casefold():
        blockers.append("baseline_review.reviewer must match human_review.reviewer")
    if not str(baseline_review.get("notes", "")).strip():
        blockers.append("baseline_review.notes must describe the baseline evidence checked")
    _audit_date(
        str(baseline_review.get("reviewed_at", "")).strip(),
        "baseline_review.reviewed_at",
        blockers,
    )
    evidence_source = baseline_review.get("evidence_source")
    if evidence_source is None:
        blockers.append("candidate baseline requires baseline_review.evidence_source")
        return
    source_blockers: list[str] = []
    _audit_source_metadata(
        evidence_source,
        "baseline_review.evidence_source",
        corpus_directory,
        repository,
        source_blockers,
    )
    blockers.extend(source_blockers)
    if source_blockers or not isinstance(evidence_source, Mapping):
        return
    source_path = Path(str(evidence_source.get("path", "")).strip())
    source_path = (
        source_path
        if source_path.is_absolute()
        else corpus_directory / source_path
    ).resolve()
    try:
        value = json.loads(source_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        blockers.append(f"baseline_review.evidence_source JSON could not be read: {exc}")
        return
    _audit_candidate_baseline_evidence_content(
        value,
        source_path=source_path,
        case=case,
        reviewer=reviewer,
        repository=repository,
        blockers=blockers,
    )


def _audit_repository_task_case_binding(
    case: Mapping[str, Any],
    source_metadata: Any,
    corpus_directory: Path,
    blockers: list[str],
    *,
    kind: str = "understanding",
) -> None:
    """Bind prepared PR candidates back to their hash-checked capture plan."""

    prepared_candidate = (
        str(case.get("prepared_by", "")).strip() == "repository-task-plan"
        or case.get("candidate_source") is not None
    )
    if not isinstance(source_metadata, Mapping):
        if prepared_candidate:
            blockers.append("repository task cases require case_plan_source")
        return
    source_path = Path(str(source_metadata.get("path", "")).strip())
    source_path = (
        source_path
        if source_path.is_absolute()
        else corpus_directory / source_path
    ).resolve()
    digest = str(source_metadata.get("sha256", "")).strip().lower()
    if not source_path.is_file() or _path_digest(source_path) != digest:
        return
    try:
        plan = json.loads(source_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return
    if not isinstance(plan, dict):
        return
    if plan.get("protocol") != "myagent-repository-task-capture-plan-v1":
        if prepared_candidate:
            blockers.append(
                "repository task case_plan_source uses an unsupported protocol"
            )
        return
    candidate_path = Path(str(plan.get("source_plan", "")).strip()).expanduser()
    if not candidate_path.is_absolute():
        candidate_path = source_path.parent / candidate_path
    candidate_path = candidate_path.resolve()
    candidate_digest = str(plan.get("source_sha256", "")).strip().lower()
    if (
        not candidate_path.is_file()
        or not re.fullmatch(r"[0-9a-f]{64}", candidate_digest)
        or _path_digest(candidate_path) != candidate_digest
    ):
        blockers.append("repository task candidate source plan changed or is missing")
        return
    entries = plan.get("cases")
    if not isinstance(entries, list):
        blockers.append("repository task capture plan has no cases array")
        return
    name = str(case.get("name", "")).strip()
    matches = [
        entry
        for entry in entries
        if isinstance(entry, dict) and str(entry.get("name", "")).strip() == name
    ]
    if len(matches) != 1:
        blockers.append(
            "repository task capture plan must contain exactly one matching case"
        )
        return
    planned = matches[0]
    planned_repository = Path(str(planned.get("repository", "")).strip()).resolve()
    case_repository = Path(str(case.get("repository", "")).strip()).resolve()
    if planned_repository != case_repository:
        blockers.append("case repository does not match repository task capture plan")
    for field in ("base_ref", "prepared_by"):
        if case.get(field) != planned.get(field):
            blockers.append(
                f"case {field} does not match repository task capture plan"
            )
    task_key = "task" if kind == "understanding" else "prompt"
    planned_task = planned.get(task_key, planned.get("task"))
    if case.get(task_key) != planned_task:
        blockers.append(f"case {task_key} does not match repository task capture plan")
    if kind == "understanding" and case.get("query") != planned.get("query"):
        blockers.append("case query does not match repository task capture plan")
    if list(case.get("dimensions", [])) != list(planned.get("dimensions", [])):
        blockers.append("case dimensions do not match repository task capture plan")
    if case.get("candidate_source") != planned.get("candidate_source"):
        blockers.append(
            "case candidate_source does not match repository task capture plan"
        )
    case_provenance = case.get("provenance")
    planned_provenance = planned.get("provenance")
    for field in ("source", "reference"):
        case_value = (
            case_provenance.get(field)
            if isinstance(case_provenance, Mapping)
            else None
        )
        planned_value = (
            planned_provenance.get(field)
            if isinstance(planned_provenance, Mapping)
            else None
        )
        if case_value != planned_value:
            blockers.append(
                f"case provenance.{field} does not match repository task capture plan"
            )


def _audit_date(raw: str, label: str, blockers: list[str]) -> None:
    try:
        parsed = date.fromisoformat(raw)
    except ValueError:
        blockers.append(f"{label} must be an ISO date")
        return
    if parsed > date.today():
        blockers.append(f"{label} cannot be in the future")


def _audit_source_metadata(
    value: Any,
    label: str,
    corpus_directory: Path,
    repository: Path,
    blockers: list[str],
) -> None:
    """Validate an optional external source file and its content digest."""
    if value is None:
        return
    if not isinstance(value, dict):
        blockers.append(f"{label} must be an object")
        return
    source_path = Path(str(value.get("path", "")).strip())
    if not source_path.is_absolute():
        source_path = (corpus_directory / source_path).resolve()
    else:
        source_path = source_path.resolve()
    digest = str(value.get("sha256", "")).strip().lower()
    try:
        source_path.relative_to(repository)
    except ValueError:
        pass
    else:
        blockers.append(f"{label}.path must be outside the benchmark repository")
    if not source_path.is_file():
        blockers.append(f"{label}.path does not exist")
    elif not re.fullmatch(r"[0-9a-f]{64}", digest):
        blockers.append(f"{label}.sha256 must be a 64-character lowercase hex digest")
    else:
        actual = _path_digest(source_path)
        if actual != digest:
            blockers.append(f"{label}.sha256 does not match source content")
    _audit_date(str(value.get("captured_at", "")).strip(), f"{label}.captured_at", blockers)


def _audit_pinned_commit(repository: Path, value: Any, blockers: list[str]) -> str:
    base_ref = str(value or "").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{40}", base_ref) or base_ref == "0" * 40:
        blockers.append("base_ref must be a full 40-character commit SHA, not HEAD or a branch")
        return base_ref
    if not repository.is_dir():
        blockers.append(f"repository does not exist: {repository}")
        return base_ref
    git = resolve_executable("git", excluded_roots=(repository,))
    if git is None:
        blockers.append("Git is unavailable outside the benchmark repository")
        return base_ref
    completed = subprocess.run(
        [git, "-C", str(repository), "rev-parse", "--verify", f"{base_ref}^{{commit}}"],
        cwd=repository,
        env=sanitized_environment(
            extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
        ),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=30,
        check=False,
    )
    resolved = completed.stdout.decode("ascii", errors="ignore").strip().lower()
    if completed.returncode != 0 or resolved != base_ref:
        blockers.append(
            "base_ref does not resolve to the declared commit in the local repository"
        )
    return base_ref


def _git_tree_id(repository: Path, commit: str) -> str:
    if not repository.is_dir() or not re.fullmatch(r"[0-9a-f]{40}", commit):
        return ""
    git = resolve_executable("git", excluded_roots=(repository,))
    if git is None:
        return ""
    completed = subprocess.run(
        [git, "-C", str(repository), "rev-parse", f"{commit}^{{tree}}"],
        cwd=repository,
        env=sanitized_environment(
            extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
        ),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=30,
        check=False,
    )
    value = completed.stdout.decode("ascii", errors="ignore").strip().lower()
    return (
        value
        if completed.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", value)
        else ""
    )


def _git_config_value(repository: Path, key: str, git: str | None = None) -> str | None:
    """Read one local Git config value without consulting or changing remotes."""

    if not repository.is_dir():
        return None
    resolved_git = git or resolve_executable("git", excluded_roots=(repository,))
    if resolved_git is None:
        return None
    try:
        completed = subprocess.run(
            [resolved_git, "-C", str(repository), "config", "--get", key],
            cwd=repository,
            env=sanitized_environment(
                extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    value = completed.stdout.decode("utf-8", errors="replace").strip()
    return value or None


def _normalized_git_remote(value: str | None) -> str:
    """Normalize benign URL spelling differences for repository identity checks."""

    normalized = str(value or "").strip().replace("\\", "/").rstrip("/")
    if normalized.lower().endswith(".git"):
        normalized = normalized[:-4]
    return normalized.casefold()


def _git_repository_diagnostic(
    repository: Path,
    commits: Sequence[str],
    completeness_cache: Mapping[tuple[str, str], tuple[int | None, str | None]],
) -> dict[str, Any]:
    """Describe benchmark repository readiness and a non-mutating recovery path.

    The diagnostic is deliberately advisory. It never fetches objects, changes
    Git config, creates a clone, or treats a partial repository as complete.
    """

    resolved = repository.resolve()
    result: dict[str, Any] = {
        "repository": str(resolved),
        "exists": resolved.is_dir(),
        "git_available": False,
        "origin": None,
        "promisor": None,
        "partial_clone_filter": None,
        "commits": [],
        "status": "missing" if not resolved.is_dir() else "unknown",
        "recovery_commands": [],
    }
    if not resolved.is_dir():
        return result
    git = resolve_executable("git", excluded_roots=(resolved,))
    if git is None:
        result["status"] = "git_unavailable"
        return result
    result["git_available"] = True
    result["origin"] = _git_config_value(resolved, "remote.origin.url", git)
    result["promisor"] = _git_config_value(resolved, "remote.origin.promisor", git)
    result["partial_clone_filter"] = _git_config_value(
        resolved, "remote.origin.partialclonefilter", git
    )
    statuses: list[str] = []
    incomplete_commit: str | None = None
    for commit in commits:
        missing_count, error = completeness_cache.get(
            (str(resolved), commit), (None, "not checked")
        )
        if error:
            commit_status = "unknown"
        elif missing_count:
            commit_status = "incomplete"
            incomplete_commit = incomplete_commit or commit
        else:
            commit_status = "complete"
        statuses.append(commit_status)
        result["commits"].append(
            {
                "base_ref": commit,
                "missing_objects": missing_count,
                "error": error,
                "status": commit_status,
            }
        )
    if "incomplete" in statuses:
        result["status"] = "incomplete"
    elif statuses and all(item == "complete" for item in statuses):
        result["status"] = "complete"
    elif statuses:
        result["status"] = "unknown"
    if incomplete_commit and result["origin"]:
        clone_target = "<FULL_CLONE_DIRECTORY>"
        result["recovery_commands"] = [
            {
                "command": (
                    "git clone --no-filter "
                    f"{_cmd_quote(str(result['origin']))} {_cmd_quote(clone_target)}"
                ),
                "purpose": "Create a separate complete clone; the source repository is not modified.",
                "copyable": False,
            },
            {
                "command": (
                    "git -C "
                    f"{_cmd_quote(clone_target)} checkout --detach "
                    f"{_cmd_quote(incomplete_commit)}"
                ),
                "purpose": "Pin the replacement clone to the benchmark commit before recapturing cases.",
                "copyable": False,
            },
        ]
    return result


def _git_missing_object_count(
    repository: Path, commit: str, git: str | None = None
) -> tuple[int | None, str | None]:
    """Return missing objects reachable from a pinned commit without fetching.

    A commit and its root tree may resolve in a partial clone while one or more
    blobs are still absent. Such a repository cannot support an offline review
    packet or a reproducible benchmark run, so callers must fail closed. The
    command is deliberately read-only and never invokes a remote fetch.
    """

    if not repository.is_dir() or not re.fullmatch(r"[0-9a-f]{40}", commit):
        return None, "repository or commit is invalid"
    resolved_git = git or resolve_executable("git", excluded_roots=(repository,))
    if resolved_git is None:
        return None, "Git is unavailable outside the benchmark repository"
    try:
        completed = subprocess.run(
            [resolved_git, "-C", str(repository), "rev-list", "--objects", "--missing=print", commit],
            cwd=repository,
            env=sanitized_environment(
                extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=GIT_OBJECT_COMPLETENESS_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, str(exc)
    if completed.returncode != 0:
        error = completed.stderr.decode("utf-8", errors="replace").strip()
        return None, error or "unable to inspect Git object completeness"
    missing = sum(
        1
        for line in completed.stdout.decode("utf-8", errors="replace").splitlines()
        if line.strip().startswith("?")
    )
    return missing, None


def _case_repository(case: dict[str, Any], directory: Path) -> Path:
    raw = str(case.get("repository", "")).strip()
    if not raw:
        return directory / "<missing-repository>"
    value = Path(raw)
    return (value if value.is_absolute() else directory / value).resolve()


def _export_case(
    value: dict[str, Any],
    kind: str,
    source_directory: Path,
    *,
    artifact_directory: Path | None = None,
) -> dict[str, Any]:
    ignored = {
        "dimensions",
        "baseline_review",
        "human_review",
        "prepared_by",
        "provenance",
        "ground_truth_source",
        "coding_evidence_source",
        "case_plan_source",
        "review_plan_source",
    }
    exported = json.loads(
        json.dumps({key: item for key, item in value.items() if key not in ignored})
    )
    exported["repository"] = str(_case_repository(value, source_directory))
    if kind == "understanding" and str(exported.get("artifact", "")).strip():
        artifact = Path(str(exported["artifact"]))
        exported["artifact"] = str(
            (artifact if artifact.is_absolute() else source_directory / artifact).resolve()
        )
    if kind == "understanding" and artifact_directory is not None:
        name = str(value.get("name", "")).strip()
        if not name:
            raise ConfigError("Understanding artifact export requires a case name")
        exported["artifact"] = str((artifact_directory / f"{name}.json").resolve())
    if kind == "coding":
        for evaluation in exported.get("evaluation", []):
            if not isinstance(evaluation, dict):
                continue
            fixture = Path(str(evaluation.get("fixture", "")))
            if str(fixture):
                evaluation["fixture"] = str(
                    (fixture if fixture.is_absolute() else source_directory / fixture).resolve()
                )
    audit_metadata = {
        key: value[key]
        for key in (
            "dimensions",
            "baseline_review",
            "prepared_by",
            "provenance",
            "human_review",
            "ground_truth_source",
            "coding_evidence_source",
            "case_plan_source",
            "review_plan_source",
        )
        if key in value
    }
    if kind == "understanding":
        ground_truth_source = audit_metadata.get("ground_truth_source")
        if isinstance(ground_truth_source, dict):
            source_path = Path(str(ground_truth_source.get("path", "")).strip())
            if not source_path.is_absolute():
                source_path = source_directory / source_path
            audit_metadata["ground_truth_source"] = {
                **ground_truth_source,
                "path": str(source_path.resolve()),
            }
    if audit_metadata:
        # Keep the independent authorship/review trail in the exported
        # manifest without feeding it to the agent as task content. The source
        # corpus SHA still binds this copy to the audited corpus file.
        exported["corpus_audit"] = audit_metadata
    return exported


def _runner_manifest(
    kind: str,
    runner_type: str,
    model: str,
    critic: bool,
    *,
    runner_program: str | None = None,
    runner_args: Sequence[str] = (),
    runner_timeout_seconds: int = 1800,
) -> dict[str, Any]:
    normalized = runner_type.strip().lower()
    if kind == "understanding":
        if normalized not in {"import", "index", "myagent", "external"}:
            raise ConfigError(
                "Understanding corpus runner must be import, index, myagent, or external"
            )
        if critic and normalized != "myagent":
            raise ConfigError("Understanding corpus --critic requires runner=myagent")
        if normalized == "external":
            program = str(runner_program or "").strip()
            if not program:
                raise ConfigError(
                    "Understanding external runner requires --runner-program"
                )
            args = tuple(str(item) for item in runner_args)
            required = {
                "workspace",
                "task",
                "query",
                "model",
                "base_ref",
                "result",
                "transcript",
            }
            placeholders = {
                match
                for argument in args
                for match in re.findall(r"\{([A-Za-z0-9_]+)\}", argument)
            }
            missing = sorted(required - placeholders)
            if missing:
                raise ConfigError(
                    "Understanding external runner args are missing placeholders: "
                    + ", ".join(missing)
                )
            if runner_timeout_seconds < 1:
                raise ConfigError("External runner timeout must be at least one second")
            return {
                "type": "external",
                "program": program,
                "args": list(args),
                "timeout_seconds": runner_timeout_seconds,
                "result_protocol": UNDERSTANDING_EXTERNAL_RUNNER_PROTOCOL,
            }
        if (
            runner_program is not None
            or runner_args
            or runner_timeout_seconds != 1800
        ):
            raise ConfigError(
                "External runner program/args/timeout are only valid for runner=external"
            )
        return {"type": normalized, **({"critic": True} if critic else {})}
    if runner_program is not None or runner_args or runner_timeout_seconds != 1800:
        raise ConfigError(
            "External runner program/args/timeout are only valid for an Understanding external runner"
        )
    if normalized == "myagent":
        return {"type": "myagent"}
    if normalized not in {"claude-code", "codex"}:
        raise ConfigError("Coding corpus runner must be myagent, codex, or claude-code")
    return {
        "type": "external",
        "program": "myagent",
        "args": [
            "benchmark-adapter",
            normalized,
            "--workspace",
            "{workspace}",
            "--prompt",
            "{prompt}",
            "--result",
            "{result}",
            "--transcript",
            "{transcript}",
            "--model",
            model,
        ],
        "timeout_seconds": 1800,
        "result_protocol": EXTERNAL_RUNNER_PROTOCOL,
    }


def _validate_export_identity(
    kind: str, system: str, runner_type: str, critic: bool
) -> None:
    normalized_system = system.strip().lower()
    normalized_runner = runner_type.strip().lower()
    if kind == "coding":
        expected = {
            "myagent": "myagent",
            "codex": "codex",
            "claude-code": "claude-code",
        }.get(normalized_runner)
        if expected is None:
            raise ConfigError(
                "Coding corpus export supports myagent, codex, or claude-code runners"
            )
        if normalized_system != expected:
            raise ConfigError(
                f"Coding corpus runner {normalized_runner} requires system={expected}"
            )
    elif normalized_runner == "myagent" and normalized_system != "myagent":
        raise ConfigError("Understanding corpus runner myagent requires system=myagent")
    elif normalized_runner == "external" and normalized_system != "hermes":
        raise ConfigError("Understanding corpus runner external requires system=hermes")
    if critic and not (kind == "understanding" and normalized_runner == "myagent"):
        raise ConfigError("Corpus --critic is only valid for understanding runner=myagent")


def _load_corpus(path: str | Path) -> tuple[Path, dict[str, Any]]:
    corpus_path = Path(path).resolve()
    try:
        value = json.loads(corpus_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load benchmark corpus {corpus_path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ConfigError("Benchmark corpus must be a JSON object")
    if value.get("protocol") != CORPUS_PROTOCOL:
        raise ConfigError(f"Benchmark corpus protocol must be {CORPUS_PROTOCOL}")
    return corpus_path, value


def _corpus_kind(value: Any) -> str:
    kind = str(value).strip().lower()
    if kind not in {"coding", "understanding"}:
        raise ConfigError("Benchmark corpus kind must be coding or understanding")
    return kind


def _cmd_quote(value: str) -> str:
    """Quote a value for a copyable Windows CMD command.

    These commands are guidance emitted by the audit, not commands executed by
    MyAgent. Keep placeholders visible so a reviewer cannot mistake a guessed
    path for an evidence source.
    """

    return '"' + str(value).replace('"', '""') + '"'


def _benchmark_next_commands(
    kind: str,
    corpus_path: Path,
    *,
    diagnostic_cases_blocked: int,
    release_cases_blocked: int,
    cases_needed: int,
    incomplete_repositories: bool,
) -> list[dict[str, Any]]:
    """Build an explicit CMD workflow for collecting missing evidence.

    Corpus audits intentionally never infer reviewer answers. They can still
    make the next safe human action concrete by returning a fixed sequence of
    commands with named placeholders for paths that only the reviewer knows.
    """

    commands: list[dict[str, Any]] = []

    def add(action: str, command: str, purpose: str) -> None:
        commands.append(
            {
                "action": action,
                "command": command,
                "purpose": purpose,
                "copyable": False,
            }
        )

    corpus = _cmd_quote(str(corpus_path))
    case_directory = (
        "<RECAPTURED_CASE_DIRECTORY>"
        if incomplete_repositories
        else "<CAPTURED_CASE_DIRECTORY>"
    )
    packet_directory = "<REVIEW_PACKET_DIRECTORY>"
    review_plan = "<REVIEW_PLAN_JSON>"
    review_evidence = "<GROUND_TRUTH_OR_CODING_EVIDENCE_DIRECTORY>"
    reviewed_directory = "<REVIEWED_CASE_DIRECTORY>"
    capture_plan = "<CAPTURE_PLAN_JSON>"

    if incomplete_repositories:
        retargeted_plan = "<RETARGETED_CAPTURE_PLAN_JSON>"
        add(
            "retarget_capture_plan",
            "myagent benchmark-corpus retarget-plan "
            f"{_cmd_quote(capture_plan)} {_cmd_quote(retargeted_plan)} "
            f"--from-root {_cmd_quote('<PARTIAL_REPOSITORY_ROOT>')} "
            f"--to-root {_cmd_quote('<FULL_CLONE_ROOT>')}",
            "After separately creating full clones, validate every pinned commit and write a new plan without changing the source plan.",
        )
        add(
            "recapture_cases",
            "myagent benchmark-corpus capture-batch "
            f"{kind} {_cmd_quote(retargeted_plan)} {_cmd_quote(case_directory)}",
            "Recapture fixed-commit cases from the validated full clones before independent review.",
        )

    if diagnostic_cases_blocked or release_cases_blocked:
        add(
            "inspect_cases",
            "myagent benchmark-corpus inspect-batch "
            f"{kind} {_cmd_quote(case_directory)} {_cmd_quote(packet_directory)}",
            "Create read-only reviewer packets from captured cases; this does not create ground truth.",
        )
        add(
            "audit_review_packets",
            "myagent benchmark-corpus audit-review-batch "
            f"{_cmd_quote(packet_directory)} --strict",
            "Validate every persisted review packet before an independent reviewer records decisions.",
        )
        evidence_option = (
            "--ground-truth-directory"
            if kind == "understanding"
            else "--coding-evidence-directory"
        )
        add(
            "init_review_plan",
            "myagent benchmark-corpus init-review-plan "
            f"{kind} {_cmd_quote(case_directory)} {_cmd_quote(review_plan)} "
            f"{evidence_option} {_cmd_quote(review_evidence)} "
            f"--review-packet-directory {_cmd_quote(packet_directory)}",
            "Create packet-bound one-to-one review bookkeeping while leaving every reviewer field incomplete.",
        )
        add(
            "init_review_evidence",
            "myagent benchmark-corpus init-review-evidence "
            f"{kind} {_cmd_quote(review_plan)}",
            "Create empty evidence templates only; a human must replace them with real evidence.",
        )
        add(
            "audit_review_plan",
            "myagent benchmark-corpus audit-review-plan "
            f"{kind} {_cmd_quote(review_plan)} --complete",
            "Fail closed until every case has independent, evidence-backed review input.",
        )
        add(
            "review_cases",
            "myagent benchmark-corpus review-batch "
            f"{kind} {_cmd_quote(review_plan)} {_cmd_quote(reviewed_directory)}",
            "Write reviewed copies only after the independent reviewer has completed the plan.",
        )
        add(
            "merge_reviewed_cases",
            "myagent benchmark-corpus merge-reviewed-batch "
            f"{corpus} {_cmd_quote(reviewed_directory)}",
            "Atomically replace matching unreviewed cases or add new reviewed cases, then rerun the complete corpus audit.",
        )

    if cases_needed:
        add(
            "capture_more_cases",
            "myagent benchmark-corpus capture-batch "
            f"{kind} {_cmd_quote(capture_plan)} {_cmd_quote(case_directory)}",
            "Capture additional clean, fixed-commit cases; captured metadata is still unverified.",
        )

    if commands or not cases_needed:
        add(
            "recheck_release_gate",
            "myagent benchmark-corpus audit " + corpus + " --release",
            "Recompute diagnostic and release readiness after human evidence work; no result is fabricated.",
        )
    return commands


def _write_json(value: dict[str, Any], path: Path, *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if path.is_symlink() or temporary.is_symlink():
        raise ConfigError(f"Refusing to write through symlink: {path}")
    if exclusive and (
        os.path.lexists(str(path)) or os.path.lexists(str(temporary))
    ):
        raise ConfigError(f"Benchmark corpus already exists: {path}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary, path)


def _path_digest(path: Path) -> str | None:
    digest = hashlib.sha256()
    try:
        if path.is_file():
            digest.update(path.read_bytes())
        elif path.is_dir():
            for item in sorted(
                candidate for candidate in path.rglob("*") if candidate.is_file()
            ):
                relative = item.relative_to(path).as_posix()
                digest.update(relative.encode("utf-8"))
                digest.update(b"\x00")
                digest.update(item.read_bytes())
                digest.update(b"\x00")
        else:
            return None
    except OSError:
        return None
    return digest.hexdigest()


def _understanding_case_template() -> dict[str, Any]:
    today = date.today().isoformat()
    return {
        "name": "replace-me",
        "repository": "C:\\absolute\\path\\to\\repository",
        "base_ref": "0" * 40,
        "task": "Trace one real user-visible behavior",
        "query": "Exact.entryPoint",
        "dimensions": [
            "execution_path",
            "state_flow",
            "test_mapping",
        ],
        "prepared_by": "ground-truth-author",
        "provenance": {
            "source": "issue",
            "reference": "issue-or-ticket-reference",
            "captured_at": today,
        },
        "human_review": {
            "reviewer": "independent-reviewer",
            "reviewed_at": today,
            "notes": "Describe how source, relationships, and tests were independently checked.",
        },
        "ground_truth": _understanding_ground_truth_template(
            IntentRouter().analyze("Trace one real user-visible behavior")
        ),
    }


def _understanding_ground_truth_template(
    task_analysis: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    task_review = (
        _task_analysis_ground_truth_template(task_analysis)
        if isinstance(task_analysis, Mapping)
        else []
    )
    return {
        "human_verified": False,
        "authoring_instructions": _ground_truth_authoring_instructions(
            task_analysis if isinstance(task_analysis, Mapping) else {}
        ),
        "task_analysis_review_protocol": "myagent-task-analysis-review-v1",
        "task_analysis_review": task_review,
        "review_checklist_protocol": "myagent-review-checklist-v1",
        "review_checklist": [
            {"id": duty, "status": "pending", "evidence": [], "note": ""}
            for duty, _description, _fields in _REVIEW_CHECKLIST_DUTIES
        ],
        "human_evidence_manifest": {
            "protocol": "myagent-human-evidence-manifest-v1",
            "entries": [],
        },
        "symbols": [],
        "relationships": [],
        "forward_execution_paths": [],
        "upstream_callers": [],
        "critical_relationships": [],
        "state_flow": [],
        "tests": [],
        "root_cause_ids": [],
        "cross_layer_paths": [],
        "behavioral_readbacks": [],
    }


def _ground_truth_authoring_instructions(
    task_analysis: Mapping[str, Any],
) -> dict[str, Any]:
    """Describe the human-only edits without supplying repository conclusions."""

    return {
        "protocol": "myagent-ground-truth-authoring-v1",
        "do_not_copy_candidate_fields": [
            "static_candidate_only",
            "static_candidate_source",
            "candidate_fields",
            "candidate_navigation_evidence",
        ],
        "required": {
            "human_verified": True,
            "independent_evidence": "Use issue/PR/reproduction and pinned baseline references.",
            "critical_relationships": "Select only relationships manually confirmed in source.",
            "directional_path": "Record at least one confirmed forward or upstream path.",
            "review_checklist": "Resolve all 16 duties as covered or justified not_applicable.",
        },
        "task_analysis_dimensions": [
            str(item.get("dimension", "")).strip()
            for item in _task_analysis_review_obligations(task_analysis)
            if str(item.get("dimension", "")).strip()
        ],
    }


def _validate_authoring_instructions(value: Any, blockers: list[str]) -> None:
    """Validate the non-evidentiary authoring contract when present."""

    if value is None:
        return
    if not isinstance(value, Mapping):
        blockers.append("ground_truth.authoring_instructions must be an object")
        return
    if value.get("protocol") != "myagent-ground-truth-authoring-v1":
        blockers.append("ground_truth.authoring_instructions has unsupported protocol")
    required = value.get("required")
    if not isinstance(required, Mapping):
        blockers.append("ground_truth.authoring_instructions.required must be an object")
    dimensions = value.get("task_analysis_dimensions")
    if not isinstance(dimensions, list) or any(not str(item).strip() for item in dimensions):
        blockers.append("ground_truth.authoring_instructions.task_analysis_dimensions must be a non-empty list")


def _coding_case_template() -> dict[str, Any]:
    today = date.today().isoformat()
    return {
        "name": "replace-me",
        "repository": "C:\\absolute\\path\\to\\repository",
        "base_ref": "0" * 40,
        "prompt": "Implement one real, independently reproduced behavior change",
        "mode": "deep",
        "trials": 3,
        "human_verified": False,
        "dimensions": ["execution_path", "state_flow", "test_mapping"],
        "prepared_by": "case-author",
        "provenance": {
            "source": "bug_report",
            "reference": "issue-or-ticket-reference",
            "captured_at": today,
        },
        "human_review": {
            "reviewer": "independent-reviewer",
            "reviewed_at": today,
            "notes": "Describe reproduction, expected behavior, and hidden regression evidence.",
        },
        "acceptance_scenarios": ["Reproduce the real user behavior and verify the expected result"],
        "evaluation": [
            {
                "name": "hidden-acceptance",
                "purpose": "acceptance",
                "visibility": "hidden",
                "fixture": "C:\\absolute\\path\\outside\\repository\\hidden_acceptance_test.py",
                "fixture_sha256": "0" * 64,
                "program": "C:\\absolute\\path\\to\\python.exe",
                "args": ["-m", "unittest", "hidden_acceptance_test.py"],
            },
            {
                "name": "hidden-regression",
                "purpose": "regression",
                "visibility": "hidden",
                "fixture": "C:\\absolute\\path\\outside\\repository\\hidden_regression_test.py",
                "fixture_sha256": "0" * 64,
                "program": "C:\\absolute\\path\\to\\python.exe",
                "args": ["-m", "unittest", "hidden_regression_test.py"],
            },
        ],
    }


def _coding_evidence_template() -> dict[str, Any]:
    return {
        "human_verified": False,
        "acceptance_scenarios": [],
        "evaluation": [],
    }

"""Source-bound independent impact decisions for unresolved graph edges.

An impact decision never resolves a symbol. It only permits a visible unknown
to remain within an exact, unchanged task and proposed change scope.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from myagent.workspace import Workspace, decode_text


BOUNDARY_REVIEW_PROTOCOL = "myagent-boundary-impact-review-v1"


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")).hexdigest()


def _records(value: Any) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def boundary_metadata(artifact: dict[str, Any]) -> dict[str, Any]:
    metadata = artifact.get("slice_metadata")
    if not isinstance(metadata, dict):
        evidence = artifact.get("evidence", {})
        metadata = evidence.get("task_slice", {}) if isinstance(evidence, dict) else {}
    return metadata if isinstance(metadata, dict) else {}


def _edge(value: dict[str, Any]) -> dict[str, Any]:
    return {
        "src_symbol": str(value.get("src_symbol", "")).strip(),
        "dst_symbol": str(value.get("dst_symbol", "")).strip(),
        "edge_type": str(value.get("edge_type", "")).upper().strip(),
        "file_path": str(value.get("file_path", "")).replace("\\", "/").strip(),
        "line": value.get("line"),
        "file_hash": str(value.get("file_hash", "")).lower().strip(),
        "provenance": str(value.get("provenance", "")).strip(),
    }


def _matches(endpoint: dict[str, Any], edge: dict[str, Any]) -> bool:
    return (
        bool(endpoint.get("source"))
        and endpoint.get("source") == edge.get("src_symbol")
        and str(endpoint.get("edge_type", "")).upper() == edge.get("edge_type")
        and endpoint.get("endpoint") in {edge.get("src_symbol"), edge.get("dst_symbol")}
        and (not endpoint.get("file_path") or str(endpoint["file_path"]).replace("\\", "/") == edge.get("file_path"))
        and (not endpoint.get("line") or endpoint["line"] == edge.get("line"))
    )


def collect_boundary_relationships(index: Any, graph: dict[str, Any]) -> list[dict[str, Any]]:
    """Retain excluded incoming ambiguity witnesses without traversing them."""
    metadata = graph.get("slice_metadata", {})
    endpoints = _records(metadata.get("ambiguous_endpoints", []))
    known = [_edge(item) for item in _records(graph.get("references", []))]
    result: dict[str, dict[str, Any]] = {}
    by_source: dict[str, list[dict[str, Any]]] = {}
    for endpoint in endpoints:
        if any(_matches(endpoint, item) for item in known):
            continue
        source = str(endpoint.get("source", "")).strip()
        if not source or index is None:
            continue
        if source not in by_source:
            by_source[source] = index.find_relationships(source, direction="outgoing", limit=2001)
        for raw in by_source[source]:
            witness = _edge(raw)
            if _matches(endpoint, witness):
                result[_digest(witness)] = witness
    return list(result.values())


def build_boundary_review(
    artifact: dict[str, Any], workspace: Workspace | None = None,
) -> dict[str, Any]:
    """Recompute every edge obligation; never accept model-supplied IDs/scope."""
    metadata = boundary_metadata(artifact)
    unresolved = artifact.get("unresolved_endpoints", [])
    ambiguous = metadata.get("ambiguous_endpoints", [])
    blockers: list[str] = []
    obligations: dict[str, dict[str, Any]] = {}
    if not isinstance(unresolved, list) or not isinstance(ambiguous, list):
        blockers.append("boundary review requires endpoint arrays")
    unresolved = unresolved if isinstance(unresolved, list) else []
    ambiguous = ambiguous if isinstance(ambiguous, list) else []
    pending = [item for item in unresolved if not isinstance(item, dict) or item.get("edge_type") not in {"UNRESOLVED_EVENT", "UNRESOLVED_STATE"}]
    pending.extend(ambiguous)
    if pending or metadata.get("ambiguous_endpoint_count"):
        for name, values in (("unresolved", unresolved), ("ambiguous", ambiguous)):
            count = metadata.get(name + "_endpoint_count")
            if type(count) is not int or count != len(values):
                blockers.append(f"boundary review {name} endpoint count does not match metadata")
        if metadata.get("unresolved_endpoints") != unresolved:
            blockers.append("boundary review unresolved endpoints do not match task-slice metadata")
        for name in ("truncated", "forward_truncated", "upstream_truncated", "ambiguous_anchor_count",
                     "unresolved_plan_symbol_count", "index_diagnostic_count", "index_diagnostics",
                     "continuation_token", "forward_continuation_token", "upstream_continuation_token"):
            if metadata.get(name):
                blockers.append(f"boundary impact review cannot dismiss {name}")
        coverage = metadata.get("index_coverage")
        if not isinstance(coverage, dict) or coverage.get("complete") is not True:
            blockers.append("boundary impact review requires complete index coverage")
        if not _records(artifact.get("change_intent")):
            blockers.append("boundary impact review requires controller-owned change_intent")
    witnesses = [_edge(item) for field in ("relationships", "boundary_relationships")
                 for item in _records(artifact.get(field, []))]
    snapshots: dict[str, tuple[str | None, int]] = {}
    for kind, values in (("unresolved", unresolved), ("ambiguous", ambiguous)):
        for endpoint in values:
            if isinstance(endpoint, dict) and endpoint.get("edge_type") in {"UNRESOLVED_EVENT", "UNRESOLVED_STATE"}:
                # Dynamic event/state boundaries retain their explicit typed
                # resolution protocol and are not ordinary relationship gaps.
                continue
            if not isinstance(endpoint, dict):
                blockers.append("boundary review endpoint must be an object")
                continue
            matches = {_digest(item): item for item in witnesses if _matches(endpoint, item)}
            if not matches:
                blockers.append("boundary review has no exact relationship witness: " + str(endpoint.get("endpoint", "")))
            candidates = endpoint.get("candidates", []) if kind == "ambiguous" else []
            if kind == "ambiguous" and (not isinstance(candidates, list) or len(candidates) < 2
                                         or any(not isinstance(item, str) or not item.strip() for item in candidates)):
                blockers.append("boundary review ambiguity requires its original candidates")
                candidates = []
            for witness in matches.values():
                line = witness["line"]
                if (type(line) is not int or line < 1 or not witness["file_path"]
                        or not witness["src_symbol"] or not witness["dst_symbol"]
                        or not witness["provenance"] or not re.fullmatch(r"[0-9a-f]{64}", witness["file_hash"])):
                    blockers.append("boundary review witness lacks exact source location/hash/provenance")
                    continue
                if workspace is not None:
                    path = witness["file_path"]
                    if path not in snapshots:
                        try:
                            snapshot = workspace.snapshot(path)
                            snapshots[path] = (snapshot.sha256, len(decode_text(snapshot.content or b"").splitlines()))
                        except Exception:
                            snapshots[path] = (None, 0)
                    current_hash, lines = snapshots[path]
                    if current_hash != witness["file_hash"] or line > lines:
                        blockers.append("boundary review witness is stale or its source line is unavailable: " + path)
                item = {"kind": kind, "endpoint": endpoint["endpoint"], "witness": witness,
                        "candidates": sorted(set(candidates)), "reason": str(endpoint.get("reason", ""))}
                identity = "boundary:" + _digest(item)
                obligations[identity] = {"id": identity, **item}
    # Mutable verdict/checklist fields are excluded so a successful review can
    # update readiness without invalidating the task and evidence it reviewed.
    scope = {key: artifact.get(key) for key in (
        "task", "symptom", "task_analysis", "change_intent", "initial_anchors", "affected_components",
        "supporting_components",
        "entry_points", "related_symbols", "relationships", "boundary_relationships", "graph_coverage",
        "critical_relationships", "root_cause_hypotheses", "invariants", "resolved_event_boundaries",
        "resolved_state_boundaries",
        "cross_layer_paths", "behavioral_flows", "unresolved_endpoints",
    )}
    scope["slice_metadata"] = metadata
    scope["evidence_manifest"] = artifact.get("exploration_coverage", {}).get("evidence_manifest") if isinstance(artifact.get("exploration_coverage"), dict) else None
    return {"protocol": BOUNDARY_REVIEW_PROTOCOL, "scope_sha256": _digest(scope),
            "change_intent": artifact.get("change_intent", []),
            "obligations": sorted(obligations.values(), key=lambda item: item["id"]),
            "blockers": list(dict.fromkeys(blockers))}


def critic_source_read_valid(call: dict[str, Any]) -> bool:
    """Validate exact range/hash metadata returned to the independent model."""
    evidence = call.get("evidence")
    arguments = call.get("arguments")
    if not isinstance(evidence, dict) or not isinstance(arguments, dict):
        return False
    start, end, total = (evidence.get(key) for key in ("start_line", "end_line", "total_lines"))
    requested_start = arguments.get("start_line", 1)
    requested_end = arguments.get("end_line")
    return (
        call.get("name") == "read_file" and evidence.get("purpose") == "read_file"
        and isinstance(arguments.get("path"), str)
        and arguments["path"].replace("\\", "/") == evidence.get("path")
        and all(type(value) is int for value in (start, end, total, requested_start))
        and (1 <= start <= end <= total or (start == 1 and end == 0 and total == 0))
        and start == requested_start
        and (requested_end is None or type(requested_end) is int)
        and end == (total if requested_end is None else min(requested_end, total))
        and bool(re.fullmatch(r"[0-9a-f]{64}", str(evidence.get("file_hash", ""))))
        and bool(re.fullmatch(r"[0-9a-f]{64}", str(evidence.get("content_sha256", ""))))
        and evidence.get("range_complete") is True
        and call.get("evidence_refs") == [f"critic-read:{evidence.get('path')}:{start}"]
    )


def boundary_review_errors(
    artifact: dict[str, Any], review: Any, workspace: Workspace | None = None,
) -> list[str]:
    """Replay the entire disposition set, including current source when available."""
    required = build_boundary_review(artifact, workspace)
    obligations = {item["id"]: item for item in required["obligations"]}
    envelope = review.get("boundary_review") if isinstance(review, dict) else None
    if not obligations and not required["blockers"] and envelope is None:
        return []
    errors = list(required["blockers"])
    if not isinstance(envelope, dict):
        return [*errors, "graph boundaries require independent per-edge impact review"]
    if envelope.get("protocol") != BOUNDARY_REVIEW_PROTOCOL or envelope.get("scope_sha256") != required["scope_sha256"]:
        errors.append("boundary review is not bound to the current task/change/evidence scope")
    if not isinstance(review, dict) or review.get("verdict") != "pass":
        errors.append("boundary impact decisions require a passing independent critic")
    assessments = envelope.get("assessments")
    if not isinstance(assessments, list):
        return [*errors, "boundary review assessments must be an array"]
    by_id: dict[str, dict[str, Any]] = {}
    for item in assessments:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or item["id"] in by_id:
            errors.append("boundary review contains malformed or duplicate decisions")
            continue
        by_id[item["id"]] = item
    if set(by_id) != set(obligations):
        errors.append("boundary review must assess every exact edge with no missing or extra IDs")
    usage = review.get("tool_usage", {}) if isinstance(review, dict) else {}
    calls = usage.get("calls", []) if isinstance(usage, dict) else []
    reads: dict[str, dict[str, Any]] = {}
    for call in calls if isinstance(calls, list) else []:
        if (not isinstance(call, dict) or not critic_source_read_valid(call)
                or call.get("complete") is not True or call.get("succeeded") is not True
                or call.get("response_truncated") is not False):
            continue
        evidence = call["evidence"]
        if workspace is not None:
            try:
                snapshot, content = workspace.read_text(evidence["path"], start_line=evidence["start_line"],
                                                        end_line=evidence["end_line"], max_bytes=256_000)
                if snapshot.sha256 != evidence["file_hash"] or _text_digest(content) != evidence["content_sha256"]:
                    continue
            except Exception:
                continue
        reads[call["evidence_refs"][0]] = evidence
    change_paths = {str(item.get("path", "")).replace("\\", "/") for item in _records(required["change_intent"])}
    critical = {(item.get("src_symbol"), item.get("dst_symbol"), str(item.get("edge_type", "")).upper())
                for item in _records(artifact.get("critical_relationships", []))}
    for identity, obligation in obligations.items():
        decision = by_id.get(identity, {})
        witness = obligation["witness"]
        if decision.get("impact") != "non_blocking":
            errors.append("boundary remains blocking: " + identity)
        if not isinstance(decision.get("rationale"), str) or not decision["rationale"].strip():
            errors.append("boundary decision needs a concrete task-specific rationale: " + identity)
        edge_identity = (witness["src_symbol"], witness["dst_symbol"], witness["edge_type"])
        if edge_identity in critical or any((src, candidate, kind) in critical for src, _dst, kind in (edge_identity,)
                                            for candidate in obligation["candidates"]):
            errors.append("critical behavioral relationship cannot remain unknown: " + identity)
        references = decision.get("evidence")
        source_reads = [reads[ref] for ref in references if isinstance(ref, str) and ref in reads] if isinstance(references, list) else []
        if not any(item["path"] == witness["file_path"] and item["file_hash"] == witness["file_hash"]
                   and item["start_line"] <= witness["line"] <= item["end_line"] for item in source_reads):
            errors.append("boundary decision lacks an independent complete read of its exact source location: " + identity)
        if not any(item["path"] in change_paths for item in source_reads):
            errors.append("boundary decision lacks an independent read of the proposed change scope: " + identity)
    return list(dict.fromkeys(errors))


def _text_digest(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def boundary_review_ready(artifact: dict[str, Any], workspace: Workspace) -> bool:
    required = build_boundary_review(artifact, workspace)
    return bool(required["obligations"]) and not required["blockers"]


def refresh_boundary_readiness(artifact: dict[str, Any], workspace: Workspace) -> bool:
    """Close only the bounded-exploration duty after full independent replay."""
    if not boundary_review_ready(artifact, workspace) or boundary_review_errors(artifact, artifact.get("critic_review"), workspace):
        return False
    for item in _records(artifact.get("checklist")):
        if item.get("name") == "task_slice_bounds":
            item["status"] = "covered"
            item["note"] = "Exact unresolved edges remain visible; independent current-source impact review passed."
    artifact["blocking_unknowns"] = [item for item in artifact.get("blocking_unknowns", []) if item != "task_slice_bounds"]
    required = [item for item in _records(artifact.get("checklist")) if item.get("required")]
    artifact["exploration_complete"] = all(item.get("status") in {"covered", "not_applicable"} for item in required)
    coverage = artifact.get("exploration_coverage")
    if isinstance(coverage, dict):
        covered = sum(item.get("status") == "covered" for item in required)
        ruled_out = sum(item.get("status") == "not_applicable" for item in required)
        coverage.update(required=len(required), covered=covered, not_applicable=ruled_out,
                        satisfied=covered + ruled_out, missing=len(required) - covered - ruled_out,
                        ratio=(covered + ruled_out) / len(required) if required else 1.0)
    return True

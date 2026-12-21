"""Shared evidence-purpose contracts for exploration tools and controllers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Sequence


PURPOSE_TO_DIMENSION = {
    "implementations": "alternative_implementations",
    "exceptions": "exception_paths",
    "async": "async_paths",
    "state": "state_reads_writes",
    "api": "frontend_api",
    "task_slice_bounds": "task_slice_bounds",
}

RELATIONSHIP_DIMENSION_PURPOSES = {
    "alternative_implementations": "implementations",
    "exception_paths": "exceptions",
    "async_paths": "async",
    "state_reads_writes": "state",
    "persistence": "persistence",
    "cache": "cache",
    "frontend_api": "api",
    "config": "config",
}

FORWARD_PATH_RELATIONSHIP_TYPES = frozenset(
    {
        "API_CALLS",
        "BINDS_EVENT",
        "CALLS",
        "CONSUMES",
        "HANDLES",
        "PUBLISHES",
        "RAISES",
        "ROUTES_TO",
        "ASYNC_CALLS",
    }
)
UPSTREAM_CALLER_RELATIONSHIP_TYPES = frozenset(
    {"API_CALLS", "BINDS_EVENT", "CALLS", "ROUTES_TO", "ASYNC_CALLS"}
)

RELATIONSHIP_EVIDENCE_PURPOSE_TYPES = {
    "references": None,
    "state": frozenset({"READS_STATE", "WRITES_STATE"}),
    "async": frozenset({"PUBLISHES", "CONSUMES", "ASYNC_CALLS"}),
    "persistence": frozenset({"READS_DB", "WRITES_DB"}),
    "cache": frozenset({"READS_CACHE", "WRITES_CACHE", "INVALIDATES_CACHE"}),
    "api": frozenset({"API_CALLS", "ROUTES_TO"}),
    "cross_layer_path": frozenset({"API_CALLS", "ROUTES_TO"}),
    "config": frozenset({"USES_CONFIG"}),
    "implementations": frozenset({"INHERITS", "IMPLEMENTS", "OVERRIDES"}),
    "exceptions": frozenset({"RAISES", "HANDLES"}),
}

# This version is persisted with independent critic evidence.  The raw graph
# result remains available for navigation, while these views bind each
# semantic duty to the exact raw relationship indexes that are allowed to
# prove it.  Keeping indexes instead of copying every edge keeps bounded tool
# responses small and makes replay deterministic.
RELATIONSHIP_VIEW_CONTRACT_VERSION = "relationship-views-v1"


def relationship_view_indexes(
    relationships: Sequence[Mapping[str, Any]],
    *,
    anchor: str = "",
    anchors: Sequence[str] = (),
    direction: str = "both",
    follow_runtime_flows: bool = False,
) -> dict[str, list[int]]:
    """Return indexes of raw edges that satisfy each evidence purpose.

    ``find_relationships`` supplies one anchor; ``task_slice`` may supply
    several.  Incoming/outgoing views are orientation-aware when an anchor is
    known.  A task slice only proves ``cross_layer_path`` when runtime-flow
    traversal was explicitly requested; a plain graph slice therefore cannot
    be relabeled as an ordered frontend/API path.
    """

    normalized_anchor = str(anchor).replace("\\", "/").strip().casefold()
    normalized_anchors = {
        str(item).replace("\\", "/").strip().casefold()
        for item in anchors
        if str(item).replace("\\", "/").strip()
    }
    if normalized_anchor:
        normalized_anchors.add(normalized_anchor)
    normalized_direction = str(direction).strip().casefold() or "both"
    result: dict[str, list[int]] = {}
    purpose_types: dict[str, frozenset[str] | None] = {
        "references": None,
        **RELATIONSHIP_EVIDENCE_PURPOSE_TYPES,
        "forward_execution_path": FORWARD_PATH_RELATIONSHIP_TYPES,
        "upstream_callers": UPSTREAM_CALLER_RELATIONSHIP_TYPES,
    }
    if not follow_runtime_flows:
        purpose_types["cross_layer_path"] = frozenset()

    def matches_outgoing(value: str, anchor_value: str) -> bool:
        return bool(value and anchor_value and (
            value == anchor_value or value.startswith(anchor_value + ".")
        ))

    def matches_incoming(value: str, anchor_value: str) -> bool:
        if not value or not anchor_value:
            return False
        short = anchor_value.rsplit(".", 1)[-1]
        # Mirror CodeIndex._incoming_relationship_match: a qualified target
        # accepts its canonical and short spellings; a short target accepts a
        # qualified suffix. This prevents a valid incoming caller from being
        # dropped merely because the index stored a short target spelling.
        return value in {anchor_value, short} or (
            short == anchor_value and value.endswith("." + short)
        )

    for purpose, allowed_types in purpose_types.items():
        indexes: list[int] = []
        for index, relationship in enumerate(relationships):
            if not isinstance(relationship, Mapping):
                continue
            edge_type = str(relationship.get("edge_type", "")).strip().upper()
            if allowed_types is not None and edge_type not in allowed_types:
                continue
            if purpose == "cross_layer_path" and not follow_runtime_flows:
                continue
            if purpose in {"forward_execution_path", "upstream_callers"}:
                src = str(relationship.get("src_symbol", "")).replace("\\", "/").strip().casefold()
                dst = str(relationship.get("dst_symbol", "")).replace("\\", "/").strip().casefold()
                outgoing = any(
                    matches_outgoing(src, anchor_value)
                    for anchor_value in normalized_anchors
                )
                incoming = any(
                    matches_incoming(dst, anchor_value)
                    for anchor_value in normalized_anchors
                )
                if normalized_anchors:
                    if purpose == "forward_execution_path":
                        if normalized_direction not in {"outgoing", "both"} or not outgoing:
                            continue
                    elif normalized_direction not in {"incoming", "both"} or not incoming:
                        continue
                elif purpose == "forward_execution_path" and normalized_direction not in {"outgoing", "both"}:
                    continue
                elif purpose == "upstream_callers" and normalized_direction not in {"incoming", "both"}:
                    continue
            indexes.append(index)
        result[purpose] = indexes
    return result

TOOL_EVIDENCE_DUTIES = {
    "find_relationships": frozenset(
        {
            *(
                PURPOSE_TO_DIMENSION.get(purpose, purpose)
                for purpose in RELATIONSHIP_EVIDENCE_PURPOSE_TYPES
                if purpose != "cross_layer_path"
            ),
            "forward_execution_path",
            "upstream_callers",
        }
    ),
    "find_references": frozenset({"references", "upstream_callers"}),
    "find_tests": frozenset({"tests"}),
    "task_slice": frozenset({"task_slice_bounds", "cross_layer_path"}),
}


def direct_tool_supports_duty(
    tool: str,
    dimension: str,
    arguments: Mapping[str, object],
) -> bool:
    if dimension not in TOOL_EVIDENCE_DUTIES.get(tool, frozenset()):
        return False
    if tool == "find_relationships":
        direction = str(arguments.get("direction", "")).strip().casefold()
        if dimension == "forward_execution_path" and direction not in {"outgoing", "both"}:
            return False
        if dimension == "upstream_callers" and direction not in {"incoming", "both"}:
            return False
    if tool == "task_slice" and dimension == "cross_layer_path":
        # ``task_slice`` always records its ordinary bounded slice, but it only
        # produces cross-layer evidence when it explicitly follows runtime
        # flows.  Keep this requirement in the shared contract so callers cannot
        # claim that a plain graph slice inspected an ordered frontend/API or
        # route path merely by assigning the purpose label.
        if arguments.get("follow_runtime_flows") is not True:
            return False
    return True

"""Shared normalization for bounded exploration-controller steps.

Exploration plans are persisted in artifacts and can outlive a client version.
Keeping compatibility normalization in one small module prevents the CLI and
runtime controller from interpreting the same artifact differently.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from typing import Any

from myagent.exploration_contracts import (
    PURPOSE_TO_DIMENSION as _PURPOSE_TO_DIMENSION,
    RELATIONSHIP_EVIDENCE_PURPOSE_TYPES as _RELATIONSHIP_EVIDENCE_PURPOSE_TYPES,
    RELATIONSHIP_DIMENSION_PURPOSES as _RELATIONSHIP_FALLBACK_PURPOSES,
    direct_tool_supports_duty,
)


EXPLORATION_TOOL_ALIASES = {
    "symbols": "find_symbol",
    "symbol": "find_symbol",
    "references": "find_references",
    "relationships": "find_relationships",
    "slice": "task_slice",
    "tests": "find_tests",
    "dependencies": "find_dependencies",
    "read": "read_file",
    "search_code": "search",
    "history": "git_history",
}

# Persisted exploration records are part of the Understanding Artifact's
# replay contract.  Keep the protocol and executable tool vocabulary in this
# shared module so the CLI, runtime controller, and strict artifact audit
# cannot silently drift apart.
DETERMINISTIC_EXPLORATION_PROTOCOL = "myagent-deterministic-exploration-v1"
DETERMINISTIC_EXPLORATION_TOOLS = frozenset(
    {
        "find_symbol",
        "find_references",
        "find_relationships",
        "task_slice",
        "find_tests",
        "find_dependencies",
        "search",
        "read_file",
        "git_history",
    }
)

EXPLORATION_ARGUMENT_KEYS = (
    "query",
    "symbol",
    "path",
    "paths",
    "direction",
    "anchors",
    "max_depth",
    "max_edges",
    "continuation_token",
    "follow_runtime_flows",
    "purpose",
    "max_count",
    "follow_renames",
    "start_line",
    "end_line",
    "page",
    "expected_sha256",
)

_REPOSITORY_PATH_SUFFIXES = frozenset(
    {
        ".astro", ".c", ".cc", ".conf", ".cpp", ".cs", ".css", ".dart",
        ".env", ".ex", ".exs", ".go", ".gradle", ".h", ".hpp", ".html",
        ".ini", ".java", ".js", ".jsx", ".json", ".jsonc", ".kt", ".kts",
        ".lock", ".m", ".md", ".mm", ".mod", ".php", ".properties", ".proto",
        ".py", ".r", ".rb", ".rs", ".scala", ".sh", ".sql", ".sum", ".svelte",
        ".swift", ".tf", ".toml", ".ts", ".tsx", ".txt", ".vue", ".xml",
        ".yaml", ".yml",
    }
)
_REPOSITORY_PATH_NAMES = frozenset(
    {"dockerfile", "gemfile", "justfile", "makefile", "procfile", "rakefile"}
)
_SYMBOL_ANCHOR_PATTERN = re.compile(
    r"^[A-Za-z_$][A-Za-z0-9_$]*(?:\.[A-Za-z_$][A-Za-z0-9_$]*)*$"
)


def _same_anchor_family(left: str, right: str) -> bool:
    left_owner, left_separator, _ = left.rpartition(".")
    right_owner, right_separator, _ = right.rpartition(".")
    return bool(left_separator and right_separator and left_owner == right_owner)


def _evidence_dimension_for_purpose(purpose: object) -> str:
    normalized = str(purpose or "").strip().casefold()
    return _PURPOSE_TO_DIMENSION.get(normalized, normalized)


def model_tool_probe_dimensions(tool: object, arguments: object) -> tuple[str, ...]:
    """Return investigation duties actually queried by one model tool call.

    This records attempt provenance, not proof that any duty was resolved.
    Candidate-only symbol lookups and non-investigative tools intentionally
    return no dimensions.
    """

    name = str(tool or "").strip()
    args = arguments if isinstance(arguments, dict) else {}
    dimensions: set[str] = set()
    if name == "read_file":
        dimensions.add("target_files")
    elif name == "search":
        purpose = str(args.get("purpose", "general")).strip().casefold()
        if purpose and purpose != "general":
            dimensions.add(_evidence_dimension_for_purpose(purpose))
    elif name == "find_references":
        dimensions.update(("references", "upstream_callers"))
    elif name == "find_relationships":
        direction = str(args.get("direction", "")).strip().casefold()
        if direction in {"incoming", "outgoing", "both"}:
            dimensions.update(
                _evidence_dimension_for_purpose(purpose)
                for purpose in _RELATIONSHIP_EVIDENCE_PURPOSE_TYPES
                if purpose != "cross_layer_path"
            )
            if direction in {"outgoing", "both"}:
                dimensions.add("forward_execution_path")
            if direction in {"incoming", "both"}:
                dimensions.add("upstream_callers")
    elif name == "task_slice":
        dimensions.add("task_slice_bounds")
        if args.get("follow_runtime_flows") is True:
            dimensions.add("cross_layer_path")
    elif name == "find_tests":
        dimensions.add("tests")
    elif name == "find_dependencies":
        dimensions.add("dependencies")
    elif name == "git_history":
        dimensions.add("git_history")
    return tuple(sorted(dimensions))


def _normalized_path(value: object) -> str:
    return str(value or "").replace("\\", "/").strip()


def _read_range(item: dict[str, Any], current_file_hashes: dict[str, str] | None) -> tuple[str, str, tuple[int, int] | None] | None:
    """Return a current, complete source range suitable for progress accounting."""
    if item.get("kind") != "file_read":
        return None
    metadata = item.get("metadata", {})
    if not isinstance(metadata, dict):
        return None
    path = _normalized_path(item.get("path"))
    file_hash = str(item.get("file_hash", "")).strip().lower()
    if (
        not path
        or not re.fullmatch(r"[0-9a-f]{64}", file_hash)
        or metadata.get("response_truncated") is True
        or any(metadata.get(key) is True for key in ("summary_only", "content_truncated"))
        or current_file_hashes is not None
        and current_file_hashes.get(path) != file_hash
    ):
        return None
    range_keys = ("start_line", "end_line", "total_lines")
    if any(key in metadata for key in range_keys):
        start, end, total = (metadata.get(key) for key in range_keys)
        if (
            metadata.get("response_truncated") is not False
            or not all(type(value) is int for value in (start, end, total))
        ):
            return None
        if start == 1 and end == total == 0:
            return path, file_hash, None
        if 1 <= start <= end <= total:
            return path, file_hash, (start, end)
        return None
    if metadata.get("complete") is True:
        return path, file_hash, None
    return None


def _step_dimensions(steps: object) -> dict[str, set[str]]:
    """Return canonical probe keys grouped by their missing dimension."""
    result: dict[str, set[str]] = {}
    if not isinstance(steps, list):
        return result
    for step in steps:
        normalized, diagnostic = normalize_exploration_step(step)
        if normalized is None or diagnostic is not None:
            continue
        dimension = " ".join(str(normalized.get("dimension", "")).split()).casefold()
        if not dimension:
            dimension = "unassigned"
        result.setdefault(dimension, set()).add(
            _progress_digest(
                {
                    "tool": normalized["tool"],
                    "arguments": normalized["arguments"],
                }
            )
        )
    return result


def _evidence_fingerprint(item: dict[str, Any]) -> str | None:
    """Hash only stable repository facts, excluding invocation identity."""
    kind = item.get("kind")
    metadata = item.get("metadata", {})
    if not isinstance(metadata, dict):
        return None
    if kind == "search":
        if (
            metadata.get("truncated") is True
            or metadata.get("scope_unreadable")
            or str(metadata.get("purpose", "")).strip().casefold() == "general"
        ):
            return None
        stable_metadata = {
            key: metadata.get(key)
            for key in (
                "purpose", "result_count", "symbol_refs", "relationship_refs",
                "file_hashes", "paths", "commits", "scope_sha256",
            )
            if key in metadata
        }
    elif kind == "file_read":
        current = _read_range(item, None)
        if current is None:
            return None
        path, file_hash, source_range = current
        stable_metadata = {
            key: metadata.get(key)
            for key in ("start_line", "end_line", "total_lines", "complete")
            if key in metadata
        }
        stable_metadata["source_range"] = source_range
        return _progress_digest(
            {"kind": kind, "path": path, "file_hash": file_hash, "metadata": stable_metadata}
        )
    else:
        return None
    return _progress_digest(
        {
            "kind": kind,
            "path": _normalized_path(item.get("path")),
            "file_hash": str(item.get("file_hash", "")).strip().lower(),
            "metadata": stable_metadata,
        }
    )


class ExplorationProgress:
    """Detect repeated investigation without treating repetition as evidence.

    IDs and timestamps change on every tool invocation. Progress instead
    counts distinct evidence and newly read, non-truncated source ranges.
    This is only a liveness guard; it never closes an unknown or permits edits.
    """

    def __init__(self, repeat_limit: int = 2) -> None:
        self.repeat_limit = repeat_limit
        self._snapshots: dict[str, dict[str, Any]] = {}

    def observe(
        self,
        stage: str,
        missing: Sequence[str],
        steps: object,
        evidence: Sequence[dict[str, Any]],
        *,
        scope: object = None,
        current_file_hashes: dict[str, str] | None = None,
        probe_attempts: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        blockers = sorted({" ".join(str(item).split()).casefold() for item in missing})
        dimensions = _step_dimensions(steps)
        probes = {probe for values in dimensions.values() for probe in values}
        signature = _progress_digest({
            "missing": blockers,
            "probes": sorted(probes),
            "scope": scope,
        })
        previous = self._snapshots.get(stage)
        previous = previous if isinstance(previous, dict) else None
        source_ranges = {
            key: ranges for key, ranges in (previous["source_ranges"].items() if previous else [])
            if current_file_hashes is None or current_file_hashes.get(key[0]) == key[1]
        }
        observed_ranges: dict[tuple[str, str], list[tuple[int, int]]] = {}
        evidence_keys: set[str] = set()
        dimension_evidence: dict[str, set[str]] = {}
        dimension_ranges: dict[tuple[str, str, str], list[tuple[int, int]]] = {}
        attempt_counts = dict(probe_attempts or {})

        def add_dimension_evidence(dimension: str, fingerprint: str | None) -> None:
            if not dimension or fingerprint is None:
                return
            dimension_evidence.setdefault(dimension, set()).add(fingerprint)

        for item in evidence:
            metadata = item.get("metadata", {})
            if not isinstance(metadata, dict):
                continue
            kind = item.get("kind")
            if kind == "file_read":
                read = _read_range(item, current_file_hashes)
                if read is None:
                    continue
                path, file_hash, source_range = read
                if source_range is not None:
                    observed_ranges.setdefault((path, file_hash), []).append(source_range)
                fingerprint = _evidence_fingerprint(item)
                recorded_dimension = " ".join(
                    str(metadata.get("exploration_dimension", "")).split()
                ).casefold()
                dimensions_for_read = {recorded_dimension or "target_files"}
                for dimension in dimensions_for_read:
                    # Interval reads are accounted for by line-union coverage;
                    # only globally unread lines are attributed to this duty.
                    if source_range is None:
                        add_dimension_evidence(dimension, fingerprint)
                    if source_range is not None:
                        prior_global = source_ranges.get((path, file_hash), [])
                        same_batch = observed_ranges.get((path, file_hash), [])
                        for new_range in _uncovered_source_ranges(
                            source_range, [*prior_global, *same_batch[:-1]]
                        ):
                            dimension_ranges.setdefault(
                                (dimension, path, file_hash), []
                            ).append(new_range)
                if source_range is None and fingerprint is not None:
                    evidence_keys.add(fingerprint)
            elif kind == "search":
                # ``find_symbol`` records purpose=general.  Those lookups are
                # candidate navigation only and must not keep an unresolved
                # relationship dimension alive forever.
                if (
                    metadata.get("truncated") is True
                    or metadata.get("scope_unreadable")
                    or str(metadata.get("purpose", "")).strip().casefold() == "general"
                ):
                    continue
                # Queries are navigation intent, not new repository facts.
                # Hash the returned symbol/relationship/file identities so a
                # model cannot evade the liveness guard by varying a query
                # while receiving the same empty or identical result set.
                fingerprint = _evidence_fingerprint(item)
                dimension = _evidence_dimension_for_purpose(metadata.get("purpose"))
                add_dimension_evidence(dimension, fingerprint)
            else:
                continue
            if kind != "file_read":
                fingerprint = _evidence_fingerprint(item)
                if fingerprint is not None:
                    evidence_keys.add(fingerprint)
        new_evidence = evidence_keys - previous["evidence"] if previous else evidence_keys
        new_source_lines = 0
        new_source_files = 0
        for key, ranges in observed_ranges.items():
            before = source_ranges.get(key, [])
            merged = _merge_source_ranges([*before, *ranges])
            added = sum(end - start + 1 for start, end in merged) - sum(
                end - start + 1 for start, end in before
            )
            new_source_lines += added
            new_source_files += int(added > 0)
            source_ranges[key] = merged
        new_evidence_count = len(new_evidence) + new_source_files
        repeated = bool(previous and previous["signature"] == signature and not new_evidence_count)
        repeat_count = previous["repeat_count"] + 1 if repeated else 0

        # Dimension-level progress is deliberately stricter than the legacy
        # aggregate guard.  A changed probe key without a changed repository
        # fact still counts as no progress for that duty, which catches a
        # model alternating between equivalent reads/searches.
        previous_dimension_evidence = previous.get("dimension_evidence", {}) if previous else {}
        previous_dimension_ranges = previous.get("dimension_ranges", {}) if previous else {}
        dimension_progress: dict[str, dict[str, Any]] = {}
        stalled_dimensions: list[str] = []
        strategy_switches: list[str] = []
        merged_dimension_ranges: dict[tuple[str, str, str], list[tuple[int, int]]] = {}
        for raw_key, ranges in previous_dimension_ranges.items():
            if not isinstance(raw_key, str) or not isinstance(ranges, list):
                continue
            parts = raw_key.split("\0", 2)
            if len(parts) != 3:
                continue
            merged_dimension_ranges[(parts[0], parts[1], parts[2])] = [
                tuple(item)
                for item in ranges
                if isinstance(item, (list, tuple)) and len(item) == 2
            ]
        for dimension in sorted(set(blockers) | set(dimensions)):
            current_evidence = dimension_evidence.get(dimension, set())
            prior_evidence = set(previous_dimension_evidence.get(dimension, []))
            new_dimension_evidence = current_evidence - prior_evidence
            new_dimension_lines = 0
            current_ranges: dict[str, list[tuple[int, int]]] = {}
            prior_ranges: dict[str, list[tuple[int, int]]] = {}
            for raw_key, ranges in previous_dimension_ranges.items():
                if not isinstance(raw_key, str) or not isinstance(ranges, list):
                    continue
                parts = raw_key.split("\0", 2)
                if len(parts) == 3 and parts[0] == dimension:
                    prior_ranges["\0".join(parts[1:])] = [
                        tuple(item) for item in ranges
                        if isinstance(item, (list, tuple)) and len(item) == 2
                    ]
            for key, ranges in dimension_ranges.items():
                if key[0] != dimension:
                    continue
                compact_key = "\0".join(key[1:])
                current_ranges[compact_key] = _merge_source_ranges(
                    [*prior_ranges.get(compact_key, []), *ranges]
                )
                before = prior_ranges.get(compact_key, [])
                new_dimension_lines += (
                    sum(end - start + 1 for start, end in current_ranges[compact_key])
                    - sum(end - start + 1 for start, end in before)
                )
                range_parts = compact_key.split("\0", 1)
                if len(range_parts) == 2:
                    merged_dimension_ranges[(dimension, range_parts[0], range_parts[1])] = current_ranges[compact_key]
            previous_dim = previous.get("dimensions", {}).get(dimension, {}) if previous else {}
            previous_no_progress = int(previous_dim.get("consecutive_no_progress", 0) or 0)
            dimension_new_count = len(new_dimension_evidence) + int(new_dimension_lines > 0)
            active_dimension = dimension in dimensions or bool(current_evidence) or bool(current_ranges)
            prior_attempts = previous.get("attempt_counts", {}).get(dimension, 0) if previous else 0
            new_attempts = max(0, attempt_counts.get(dimension, 0) - prior_attempts)
            attempted = probe_attempts is None or new_attempts > 0
            dimension_repeated = bool(previous and active_dimension and attempted and dimension_new_count == 0)
            dimension_no_progress = (
                previous_no_progress + 1 if dimension_repeated
                else 0 if dimension_new_count or not previous
                else previous_no_progress
            )
            probe_count = len(dimensions.get(dimension, set()))
            if dimension not in blockers:
                action = "covered"
            elif not active_dimension or not attempted and not dimension_new_count:
                action = "await_probe"
            elif dimension_no_progress >= self.repeat_limit:
                action = "fail_closed"
                stalled_dimensions.append(dimension)
            elif dimension_no_progress:
                action = "switch_probe_strategy"
                strategy_switches.append(dimension)
            else:
                action = "continue"
            dimension_progress[dimension] = {
                "dimension": dimension,
                "probe_count": probe_count,
                "attempt_receipt_count": attempt_counts.get(dimension, 0),
                "new_attempt_receipt_count": new_attempts,
                "new_evidence_count": dimension_new_count,
                "new_source_line_count": new_dimension_lines,
                "consecutive_no_progress": dimension_no_progress,
                "repeat_limit": self.repeat_limit,
                "no_progress": bool(dimension_repeated),
                "strategy": action,
                "missing": dimension in blockers,
            }

        serial_dimension_ranges = {
            "\0".join(key): list(ranges)
            for key, ranges in merged_dimension_ranges.items()
            if isinstance(key, tuple) and len(key) == 3
        }
        self._snapshots[stage] = {
            "signature": signature,
            "evidence": evidence_keys,
            "source_ranges": source_ranges,
            "repeat_count": repeat_count,
            "dimension_evidence": {
                key: sorted(value) for key, value in dimension_evidence.items()
            },
            "dimension_ranges": serial_dimension_ranges,
            "dimensions": dimension_progress,
            "attempt_counts": attempt_counts,
        }
        dimension_evidence_count = sum(
            len(value) for value in dimension_evidence.values()
        )
        return {
            "protocol": "myagent-exploration-progress-v1",
            "stage": stage,
            "signature": signature,
            "evidence_signature": _progress_digest({
                "evidence": sorted(evidence_keys),
                "source_ranges": [{"path": key[0], "file_hash": key[1], "ranges": ranges}
                                  for key, ranges in sorted(source_ranges.items())],
            }),
            "distinct_evidence_count": len(evidence_keys) + len(source_ranges),
            "new_evidence_count": new_evidence_count,
            "source_line_count": sum(end - start + 1 for ranges in source_ranges.values()
                                     for start, end in ranges),
            "new_source_line_count": new_source_lines,
            "consecutive_no_progress": repeat_count,
            "repeat_limit": self.repeat_limit,
            # A single exhausted duty must not stop a task while another
            # required duty is still producing distinct evidence or has not
            # received an executable probe.  Keep that duty blocking, but let
            # the controller finish the rest of the task relationship model.
            # Stop on per-duty exhaustion only once every unresolved duty has
            # independently reached the fail-closed strategy.  The aggregate
            # unchanged-snapshot guard remains as a final bound when no
            # dimension makes progress at all.
            "stalled": bool(
                blockers
                and (
                    repeat_count >= self.repeat_limit
                    or all(
                        dimension_progress.get(dimension, {}).get("strategy")
                        == "fail_closed"
                        for dimension in blockers
                    )
                )
            ),
            "missing": blockers,
            "probe_count": len(probes),
            "dimension_progress": dimension_progress,
            "no_progress_dimensions": [
                item for item in sorted(blockers)
                if dimension_progress.get(item, {}).get("no_progress")
            ],
            "stalled_dimensions": stalled_dimensions,
            "strategy_switches": strategy_switches,
            "dimension_evidence_count": dimension_evidence_count,
            "verified": False,
            "change_scope_authorized": False,
        }


def _merge_source_ranges(ranges: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _uncovered_source_ranges(
    source_range: tuple[int, int], covered: Sequence[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Return only the lines not already seen in the task's current snapshot."""
    start, end = source_range
    uncovered: list[tuple[int, int]] = []
    cursor = start
    for covered_start, covered_end in _merge_source_ranges(covered):
        if covered_end < cursor:
            continue
        if covered_start > end:
            break
        if covered_start > cursor:
            uncovered.append((cursor, min(end, covered_start - 1)))
        cursor = max(cursor, covered_end + 1)
        if cursor > end:
            break
    if cursor <= end:
        uncovered.append((cursor, end))
    return uncovered


def _progress_digest(value: Any) -> str:
    def stable(item: Any) -> Any:
        if isinstance(item, dict):
            return {
                key: stable(child) for key, child in item.items()
                if key not in {
                    "id", "created_at", "updated_at", "indexed_at", "refreshed_at",
                    "attempted_at", "response_chars",
                }
            }
        if isinstance(item, (list, tuple)):
            # Evidence refs, scope paths and proposed probes are sets for
            # liveness purposes. Reordering them must not reset the guard.
            return sorted((stable(child) for child in item), key=lambda child: json.dumps(child, sort_keys=True))
        return item
    encoded = json.dumps(stable(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def candidate_navigation_step_error(step: object) -> str | None:
    """Return a reason when a candidate navigation step is not qualifiable.

    Candidate navigation is deliberately narrower than ordinary deterministic
    exploration.  It may only resolve one semantic candidate through the
    indexed symbol lookup; allowing a candidate marker on a relationship or
    file probe would make the marker look like an authorization boundary.
    """

    if not isinstance(step, dict) or step.get("candidate_only") is not True:
        return "step is not marked candidate_only"
    if str(step.get("dimension", "")).strip() != "entry_points":
        return "candidate navigation must use the entry_points dimension"
    if str(step.get("tool", "")).strip() != "find_symbol":
        return "candidate navigation must use find_symbol"
    arguments = step.get("arguments")
    if not isinstance(arguments, dict):
        return "candidate navigation arguments must be an object"
    if not str(arguments.get("query", "")).strip():
        return "candidate navigation requires a non-empty symbol query"
    return None


def candidate_navigation_qualification(
    arguments: dict[str, Any], result: dict[str, Any]
) -> dict[str, Any]:
    """Summarize an indexed candidate lookup without promoting it to truth."""

    query = str(arguments.get("query", "")).strip()
    raw_symbols = result.get("symbols", [])
    symbols = raw_symbols if isinstance(raw_symbols, list) else []
    exact = [
        {
            key: item.get(key)
            for key in (
                "qualified_name",
                "file_path",
                "start_line",
                "end_line",
                "file_hash",
            )
            if key in item
        }
        for item in symbols
        if isinstance(item, dict)
        and str(item.get("qualified_name", "")).strip() == query
        and str(item.get("file_path", "")).strip()
        and isinstance(item.get("start_line"), int)
        and not isinstance(item.get("start_line"), bool)
        and int(item.get("start_line", 0)) >= 1
        and re.fullmatch(r"[0-9a-fA-F]{64}", str(item.get("file_hash", "")).strip())
    ]
    return {
        "query": query,
        "exact_match": bool(exact),
        "binding_valid": bool(exact),
        "symbols": exact[:8],
        "candidate_only": True,
        "authorization": "none",
        "status": "confirmed" if exact else "queried_unresolved",
    }


def normalize_exploration_step(
    step: object,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Normalize legacy aliases and top-level arguments.

    The first return value is the canonical step.  The second is a diagnostic
    for malformed steps; diagnostics are deliberately returned instead of
    raising so callers can preserve an auditable skipped-step record.
    """

    if not isinstance(step, dict):
        return None, {"status": "skipped", "reason": "step must be an object", "step": step}
    normalized = dict(step)
    raw_tool = str(step.get("tool", "")).strip()
    normalized["tool"] = EXPLORATION_TOOL_ALIASES.get(raw_tool, raw_tool)
    arguments = step.get("arguments")
    if "arguments" in step and not isinstance(arguments, dict):
        normalized["arguments"] = {}
        return normalized, {
            "status": "skipped",
            "reason": "step arguments must be an object",
            "dimension": str(step.get("dimension", "")),
            "tool": normalized["tool"],
            "arguments": arguments,
        }
    normalized_arguments = dict(arguments) if isinstance(arguments, dict) else {}
    for key in EXPLORATION_ARGUMENT_KEYS:
        if key in step and key not in normalized_arguments:
            normalized_arguments[key] = step[key]
    normalized["arguments"] = normalized_arguments
    if not normalized["tool"]:
        return normalized, {
            "status": "skipped",
            "reason": "step has no tool",
            "dimension": str(step.get("dimension", "")),
            "step": step,
        }
    return normalized, None


def strategy_switch_fallback_steps(
    steps: object,
    dimensions: Sequence[str],
    *,
    limit: int = 4,
    alternate_anchors: Sequence[str] = (),
    attempted_anchors: dict[str, set[str]] | None = None,
) -> list[dict[str, Any]]:
    """Build bounded read-only probes from exact anchors when a duty stalls.

    Semantic searches switch to their duty-specific adapter. A direct symbol
    adapter may rotate to another exact task anchor, but never to an inferred
    natural-language guess. Fallbacks never resolve a duty or grant writes.
    """
    if not isinstance(steps, list) or limit < 1:
        return []
    wanted = {" ".join(str(item).split()).casefold() for item in dimensions}
    exact_alternates = list(dict.fromkeys(
        str(item).strip()
        for item in alternate_anchors
        if _SYMBOL_ANCHOR_PATTERN.fullmatch(str(item).strip())
    ))
    attempted_anchors = attempted_anchors or {}
    fallbacks: list[dict[str, Any]] = []
    seen_dimensions: set[str] = set()
    for raw_step in steps:
        normalized, diagnostic = normalize_exploration_step(raw_step)
        if normalized is None or diagnostic is not None:
            continue
        dimension = " ".join(str(normalized.get("dimension", "")).split()).casefold()
        if dimension not in wanted or dimension in seen_dimensions:
            continue
        arguments = normalized.get("arguments", {})
        if not isinstance(arguments, dict):
            continue
        original_tool = str(normalized.get("tool", ""))
        original_arguments = dict(arguments)
        original_anchor = str(
            arguments.get("symbol", arguments.get("query", ""))
        ).strip()
        if original_tool == "task_slice":
            raw_anchors = arguments.get("anchors", [])
            original_anchor = (
                str(raw_anchors[0]).strip()
                if isinstance(raw_anchors, list) and raw_anchors
                else ""
            )
        prior_values = attempted_anchors.get(dimension, set())
        if isinstance(prior_values, str):
            prior_anchors = {prior_values.strip()} if prior_values.strip() else set()
        elif isinstance(prior_values, (set, frozenset, list, tuple)):
            prior_anchors = {
                str(item).strip() for item in prior_values if str(item).strip()
            }
        else:
            prior_anchors = set()
        candidate_anchor = next(
            (
                item for item in exact_alternates
                if item != original_anchor and item not in prior_anchors
            ),
            "",
        )

        if original_tool == "search":
            query = str(arguments.get("query", "")).strip()
            if not query:
                continue
            path_dimension = dimension in {"dependencies", "git_history"}
            normalized_query = query.replace("\\", "/")
            basename = normalized_query.rsplit("/", 1)[-1].casefold()
            suffix = "." + basename.rsplit(".", 1)[-1]
            looks_like_path = (
                "/" in normalized_query
                or suffix in _REPOSITORY_PATH_SUFFIXES
                or basename in _REPOSITORY_PATH_NAMES
            )
            if path_dimension:
                if not looks_like_path:
                    continue
            elif not _SYMBOL_ANCHOR_PATTERN.fullmatch(query):
                if not candidate_anchor:
                    continue
                query = candidate_anchor
            if dimension in _RELATIONSHIP_FALLBACK_PURPOSES:
                tool = "find_relationships"
                fallback_arguments = {"symbol": query, "direction": "both"}
                evidence_purpose = _RELATIONSHIP_FALLBACK_PURPOSES[dimension]
            elif dimension == "forward_execution_path":
                tool = "find_relationships"
                fallback_arguments = {"symbol": query, "direction": "outgoing"}
                evidence_purpose = dimension
            elif dimension == "upstream_callers":
                tool = "find_relationships"
                fallback_arguments = {"symbol": query, "direction": "incoming"}
                evidence_purpose = dimension
            elif dimension == "references":
                tool = "find_references"
                fallback_arguments = {"symbol": query}
                evidence_purpose = dimension
            elif dimension == "tests":
                tool = "find_tests"
                fallback_arguments = {"symbol": query}
                evidence_purpose = dimension
            elif dimension in {"dependencies", "git_history"}:
                tool = "find_dependencies" if dimension == "dependencies" else "git_history"
                fallback_arguments = (
                    {"path": query}
                    if dimension == "dependencies"
                    else {"paths": [query]}
                )
                evidence_purpose = dimension
            elif dimension in {"task_slice_bounds", "cross_layer_path"}:
                tool = "task_slice"
                fallback_arguments = {
                    "anchors": [query],
                    "direction": "both",
                    "follow_runtime_flows": dimension == "cross_layer_path",
                }
                evidence_purpose = dimension
            else:
                continue
            replaces_tool = original_tool
        elif original_tool in {
            "find_relationships", "find_references", "find_tests", "task_slice"
        } and candidate_anchor and direct_tool_supports_duty(
            original_tool, dimension, original_arguments
        ):
            direct_candidate = next(
                (
                    item for item in exact_alternates
                    if item != original_anchor
                    and item not in prior_anchors
                    and _same_anchor_family(original_anchor, item)
                ),
                "",
            )
            if not direct_candidate:
                continue
            tool = original_tool
            fallback_arguments = original_arguments
            if tool == "task_slice":
                fallback_arguments["anchors"] = [direct_candidate]
                fallback_arguments.pop("continuation_token", None)
            else:
                fallback_arguments["symbol"] = direct_candidate
            evidence_purpose = dimension
            replaces_tool = original_tool
        else:
            continue
        seen_dimensions.add(dimension)
        fallback_anchor = str(fallback_arguments.get("symbol", "")).strip()
        if not fallback_anchor:
            fallback_anchor = str(fallback_arguments.get("path", "")).strip()
        if not fallback_anchor:
            for key in ("anchors", "paths"):
                values = fallback_arguments.get(key)
                if isinstance(values, list) and values:
                    fallback_anchor = str(values[0]).strip()
                    if fallback_anchor:
                        break
        fallbacks.append(
            {
                "dimension": dimension,
                "tool": tool,
                "arguments": fallback_arguments,
                "replaces_tool": replaces_tool,
                "fallback_anchor": fallback_anchor,
                "rationale": (
                    "The previous probe did not advance this duty; use a bounded "
                    "read-only adapter or a different exact task anchor."
                ),
                "controller_strategy_fallback": True,
                "fallback_evidence_purpose": evidence_purpose,
            }
        )
        if len(fallbacks) >= limit:
            break
    return fallbacks

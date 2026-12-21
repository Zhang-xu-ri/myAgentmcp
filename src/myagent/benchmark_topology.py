"""Canonical system topologies for benchmark comparisons.

Suite exporters validate these sets before a run starts.  Keeping the same
check in the comparison layer prevents callers from bypassing suite auditing
by invoking a low-level comparison function directly.
"""

from __future__ import annotations

from collections.abc import Iterable

from myagent.errors import ConfigError


PRODUCT_COMPARISON_SYSTEMS = ("myagent", "codex", "claude-code")
HARNESS_COMPARISON_SYSTEMS = ("myagent", "hermes")


def validate_comparison_topology(
    comparison_track: str,
    systems: Iterable[str],
    *,
    benchmark: str,
) -> tuple[str, ...]:
    """Return normalized systems when they exactly match a supported track.

    A comparison is an evidence artifact, so accepting a partial or mixed
    system set is unsafe even when the caller does not request a release claim.
    """

    track = str(comparison_track).strip().lower()
    normalized = tuple(str(item).strip().lower() for item in systems)
    normalized_benchmark = str(benchmark).strip().lower()
    if track == "harness" and normalized_benchmark.startswith("coding"):
        raise ConfigError(
            "Coding benchmark does not define a Harness comparison; use the "
            "Product topology myagent, codex, claude-code"
        )
    expected = (
        PRODUCT_COMPARISON_SYSTEMS
        if track == "product"
        else HARNESS_COMPARISON_SYSTEMS
        if track == "harness"
        else ()
    )
    if not expected or set(normalized) != set(expected) or len(normalized) != len(expected):
        actual = ", ".join(normalized) or "<none>"
        required = ", ".join(expected) or "a supported comparison track"
        label = str(benchmark).strip().capitalize() or "Benchmark"
        raise ConfigError(
            f"{label} {track or '<missing>'} comparison requires exactly "
            f"{required}; received {actual}"
        )
    return normalized

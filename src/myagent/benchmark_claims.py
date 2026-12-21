from __future__ import annotations

import hashlib
import math
import random
from typing import Any, Mapping, Sequence


CLAIM_ASSESSMENT_METHOD = "paired-bootstrap-percentile-v4"
DEFAULT_MINIMUM_PRIMARY_OBSERVATIONS = 20


def assess_paired_superiority(
    *,
    systems: Mapping[str, Mapping[str, Sequence[float | None]]],
    metric_directions: Mapping[str, str],
    primary_metrics: Sequence[str],
    evidence_ready: bool,
    observation_unit: str = "case",
    within_unit_aggregation: str | None = None,
    minimum_primary_observations: int = DEFAULT_MINIMUM_PRIMARY_OBSERVATIONS,
    samples: int = 5_000,
) -> dict[str, Any]:
    """Assess whether paired benchmark evidence supports a MyAgent advantage.

    Positive values always mean that MyAgent is better. The assessment is
    deliberately conservative: every primary metric must have a
    confidence-supported improvement against every baseline, and no monitored
    metric may have a confidence-supported regression.
    """
    normalized_unit = str(observation_unit).strip().lower()
    if not normalized_unit:
        raise ValueError("observation_unit must be non-empty")
    normalized_aggregation = (
        str(within_unit_aggregation).strip().lower()
        if within_unit_aggregation is not None
        else None
    )
    if within_unit_aggregation is not None and not normalized_aggregation:
        raise ValueError("within_unit_aggregation must be non-empty when provided")
    if (
        not isinstance(minimum_primary_observations, int)
        or isinstance(minimum_primary_observations, bool)
        or minimum_primary_observations < 1
    ):
        raise ValueError("minimum_primary_observations must be a positive integer")
    if (
        not isinstance(samples, int)
        or isinstance(samples, bool)
        or samples < 1
    ):
        raise ValueError("samples must be a positive integer")
    normalized_directions: dict[str, str] = {}
    for raw_metric, raw_direction in metric_directions.items():
        metric = str(raw_metric).strip()
        direction = str(raw_direction).strip().lower()
        if not metric:
            raise ValueError("metric_directions contains an empty metric name")
        metric_key = metric.casefold()
        if metric_key in normalized_directions:
            raise ValueError(
                f"metric_directions contains duplicate metric after normalization: {metric}"
            )
        if direction not in {"higher", "lower"}:
            raise ValueError(
                f"metric direction for {metric!r} must be 'higher' or 'lower'"
            )
        normalized_directions[metric_key] = direction
    normalized_primary: list[str] = []
    for raw_metric in primary_metrics:
        metric = str(raw_metric).strip()
        if not metric:
            raise ValueError("primary_metrics contains an empty metric name")
        metric_key = metric.casefold()
        if metric_key in normalized_primary:
            raise ValueError(f"primary_metrics contains duplicate metric: {metric}")
        if metric_key not in normalized_directions:
            raise ValueError(
                f"primary metric {metric!r} is missing from metric_directions"
            )
        normalized_primary.append(metric_key)
    if not normalized_primary:
        raise ValueError("primary_metrics must contain at least one metric")
    normalized: dict[str, Mapping[str, Sequence[float]]] = {}
    for raw_name, rows in systems.items():
        name = str(raw_name).strip().casefold()
        if not name:
            raise ValueError("systems contains an empty system name")
        if name in normalized:
            raise ValueError(
                f"systems contains duplicate name after normalization: {raw_name}"
            )
        if not isinstance(rows, Mapping):
            raise ValueError("systems metric series must be mappings")
        normalized_rows: dict[str, Sequence[float | None]] = {}
        for raw_metric, values in rows.items():
            metric = str(raw_metric).strip()
            if not metric:
                raise ValueError("systems metric series contains an empty metric name")
            metric_key = metric.casefold()
            if metric_key in normalized_rows:
                raise ValueError(
                    "systems metric series contains duplicate metric after normalization: "
                    f"{metric}"
                )
            normalized_rows[metric_key] = values
        normalized[name] = normalized_rows
    myagent = normalized.get("myagent")
    if myagent is None:
        return _empty_assessment(
            evidence_ready=evidence_ready,
            status="no_myagent_report",
            reason="A distinct myagent report is required for a superiority claim.",
            observation_unit=normalized_unit,
            within_unit_aggregation=normalized_aggregation,
            minimum_primary_observations=minimum_primary_observations,
            samples=samples,
        )
    baselines = [name for name in normalized if name != "myagent"]
    if not baselines:
        return _empty_assessment(
            evidence_ready=evidence_ready,
            status="no_baseline_report",
            reason="At least one non-MyAgent baseline report is required.",
            observation_unit=normalized_unit,
            within_unit_aggregation=normalized_aggregation,
            minimum_primary_observations=minimum_primary_observations,
            samples=samples,
        )

    baseline_assessments: list[dict[str, Any]] = []
    primary = set(normalized_primary)
    for baseline_name in sorted(baselines):
        baseline = normalized[baseline_name]
        metrics: dict[str, Any] = {}
        for metric, direction in normalized_directions.items():
            try:
                candidate_raw = list(myagent.get(metric, ()))
                baseline_raw = list(baseline.get(metric, ()))
            except (TypeError, ValueError):
                continue
            if not candidate_raw or len(candidate_raw) != len(baseline_raw):
                continue
            if any(
                value is not None
                and (isinstance(value, bool) or not isinstance(value, (int, float)))
                for value in (*candidate_raw, *baseline_raw)
            ):
                continue
            paired: list[tuple[float, float]] = []
            invalid = False
            for candidate, reference in zip(candidate_raw, baseline_raw):
                if candidate is None or reference is None:
                    continue
                candidate_value = float(candidate)
                reference_value = float(reference)
                if not math.isfinite(candidate_value) or not math.isfinite(reference_value):
                    invalid = True
                    break
                paired.append((candidate_value, reference_value))
            if invalid or not paired:
                continue
            advantages = [
                (candidate - reference)
                if direction == "higher"
                else (reference - candidate)
                for candidate, reference in paired
            ]
            lower, upper = _paired_bootstrap_interval(
                advantages,
                samples=samples,
                seed_material=f"{baseline_name}:{metric}:{len(advantages)}",
            )
            outcome = (
                "insufficient_observations"
                if metric in primary and len(advantages) < minimum_primary_observations
                else "improved"
                if lower > 0.0
                else "regressed"
                if upper < 0.0
                else "inconclusive"
            )
            metrics[metric] = {
                "direction": "higher_is_better" if direction == "higher" else "lower_is_better",
                "paired_observations": len(advantages),
                "mean_advantage": _mean(advantages),
                "confidence_interval_95": [lower, upper],
                "outcome": outcome,
            }
        improvements = sorted(
            metric
            for metric, result in metrics.items()
            if metric in primary and result["outcome"] == "improved"
        )
        regressions = sorted(
            metric
            for metric, result in metrics.items()
            if result["outcome"] == "regressed"
        )
        missing_primary = sorted(metric for metric in primary if metric not in metrics)
        inconclusive_primary = sorted(
            metric
            for metric in primary
            if metric in metrics and metrics[metric]["outcome"] == "inconclusive"
        )
        insufficient_primary = sorted(
            metric
            for metric in primary
            if metric in metrics
            and metrics[metric]["outcome"] == "insufficient_observations"
        )
        supported = bool(primary) and not (
            regressions
            or missing_primary
            or inconclusive_primary
            or insufficient_primary
        )
        baseline_assessments.append(
            {
                "system": baseline_name,
                "supported": supported,
                "confidence_supported_primary_improvements": improvements,
                "confidence_supported_regressions": regressions,
                "missing_primary_metrics": missing_primary,
                "inconclusive_primary_metrics": inconclusive_primary,
                "insufficient_observation_primary_metrics": insufficient_primary,
                "metrics": metrics,
            }
        )

    directional_support = bool(baseline_assessments) and all(
        item["supported"] for item in baseline_assessments
    )
    superiority_supported = evidence_ready and directional_support
    if not evidence_ready:
        status = "insufficient_evidence"
        reason = (
            "Metric direction may be inspected, but the reports have not passed the release evidence gate."
        )
    elif superiority_supported:
        status = "supported"
        reason = (
            "Every primary metric has a confidence-supported improvement against "
            "every baseline, with no confidence-supported regression across the "
            "assessed metrics."
        )
    else:
        status = "not_supported"
        reason = (
            "The release evidence is comparable, but it does not support a conservative superiority claim."
        )
    return {
        "method": CLAIM_ASSESSMENT_METHOD,
        "confidence_level": 0.95,
        "bootstrap_samples": samples,
        "observation_unit": normalized_unit,
        "within_unit_aggregation": normalized_aggregation,
        "minimum_primary_observations": minimum_primary_observations,
        "evidence_ready": evidence_ready,
        "directional_support": directional_support,
        "superiority_supported": superiority_supported,
        "status": status,
        "reason": reason,
        "baselines": baseline_assessments,
    }


def _empty_assessment(
    *,
    evidence_ready: bool,
    status: str,
    reason: str,
    observation_unit: str,
    within_unit_aggregation: str | None,
    minimum_primary_observations: int,
    samples: int,
) -> dict[str, Any]:
    return {
        "method": CLAIM_ASSESSMENT_METHOD,
        "confidence_level": 0.95,
        "bootstrap_samples": samples,
        "observation_unit": observation_unit,
        "within_unit_aggregation": within_unit_aggregation,
        "minimum_primary_observations": minimum_primary_observations,
        "evidence_ready": evidence_ready,
        "directional_support": False,
        "superiority_supported": False,
        "status": status,
        "reason": reason,
        "baselines": [],
    }


def _paired_bootstrap_interval(
    values: Sequence[float], *, samples: int, seed_material: str
) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    normalized = [float(value) for value in values]
    if len(set(normalized)) == 1:
        return (normalized[0], normalized[0])
    seed = int.from_bytes(
        hashlib.sha256(seed_material.encode("utf-8")).digest()[:8], "big"
    )
    generator = random.Random(seed)
    count = len(normalized)
    means = sorted(
        sum(normalized[generator.randrange(count)] for _ in range(count)) / count
        for _sample in range(samples)
    )
    lower_index = max(0, math.floor(0.025 * (samples - 1)))
    upper_index = min(samples - 1, math.ceil(0.975 * (samples - 1)))
    return (means[lower_index], means[upper_index])


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0

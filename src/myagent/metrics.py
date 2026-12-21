from __future__ import annotations

from typing import Any, Iterable


def compute_coding_metrics(
    trials: Iterable[dict[str, Any]],
) -> dict[str, float | int | None]:
    """Aggregate V0.3 coding-quality metrics from trial records."""
    rows = list(trials)
    total = len(rows)
    if not total:
        return {
            "trials": 0,
            "first_pass_success_rate": 0.0,
            "final_success_rate": 0.0,
            "mean_repair_cycles": 0.0,
            "understanding_caused_failure_rate": 0.0,
            "regression_rate": 0.0,
            "requirement_coverage": 0.0,
            "change_scope_coverage": 0.0,
            "manual_acceptance_pending_rate": 0.0,
            "post_completion_defect_rate": None,
            "post_completion_observation_eligible_trials": 0,
            "post_completion_observed_trials": 0,
            "post_completion_defect_trials": 0,
            "post_completion_observation_coverage_rate": 0.0,
            "behavioral_scenario_audit_available_trials": 0,
            "behavioral_scenario_audit_pass_rate": 0.0,
            "behavioral_scenario_audit_failure_rate": 0.0,
            "behavioral_scenario_audit_availability_rate": 0.0,
        }

    def rate(name: str) -> float:
        return sum(bool(row.get(name)) for row in rows) / total

    failed_rows = [row for row in rows if not bool(row.get("final_success"))]
    understanding_failures = sum(
        bool(row.get("understanding_caused_failure")) for row in failed_rows
    )
    audit_rows = [
        row for row in rows
        if row.get("behavioral_scenario_audit_passed") in {True, False}
    ]
    audit_passed = sum(
        row.get("behavioral_scenario_audit_passed") is True for row in audit_rows
    )
    audit_failed = sum(
        row.get("behavioral_scenario_audit_passed") is False for row in audit_rows
    )
    observation_eligible = [
        row for row in rows
        if bool(row.get("post_completion_observation_eligible"))
    ]
    observed_rows = [
        row for row in observation_eligible
        if bool(row.get("post_completion_observation_complete"))
    ]
    observed_defects = sum(
        bool(row.get("post_completion_defect")) for row in observed_rows
    )
    return {
        "trials": total,
        "first_pass_success_rate": rate("first_pass_success"),
        "final_success_rate": rate("final_success"),
        "mean_repair_cycles": sum(float(row.get("repair_cycles", 0)) for row in rows) / total,
        "understanding_caused_failure_rate": (
            understanding_failures / len(failed_rows) if failed_rows else 0.0
        ),
        "regression_rate": rate("regression"),
        "requirement_coverage": sum(float(row.get("requirement_coverage", 0.0)) for row in rows) / total,
        "change_scope_coverage": sum(
            float(row.get("change_scope_coverage", 0.0)) for row in rows
        ) / total,
        "manual_acceptance_pending_rate": rate("manual_acceptance_pending"),
        # A trial with no completed follow-up is not evidence of zero defects.
        # Keep observation coverage visible and calculate the defect rate only
        # over trials whose required follow-up scenarios were all observed.
        "post_completion_defect_rate": (
            observed_defects / len(observed_rows) if observed_rows else None
        ),
        "post_completion_observation_eligible_trials": len(observation_eligible),
        "post_completion_observed_trials": len(observed_rows),
        "post_completion_defect_trials": observed_defects,
        "post_completion_observation_coverage_rate": (
            len(observed_rows) / len(observation_eligible)
            if observation_eligible else 0.0
        ),
        "behavioral_scenario_audit_available_trials": len(audit_rows),
        "behavioral_scenario_audit_pass_rate": (
            audit_passed / len(audit_rows) if audit_rows else 0.0
        ),
        "behavioral_scenario_audit_failure_rate": (
            audit_failed / len(audit_rows) if audit_rows else 0.0
        ),
        "behavioral_scenario_audit_availability_rate": len(audit_rows) / total,
    }

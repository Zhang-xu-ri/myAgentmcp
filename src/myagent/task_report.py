"""Build a bounded, replayable report for one persisted task.

The runtime keeps the authoritative data in SQLite and event records.  This
module is deliberately read-only: it composes those records into one stable
view without treating report generation as evidence that the task passed.
Raw command output, model messages, and patch text are withheld by default;
their digest and size remain available for audit and optional local replay.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any

from myagent.change_spec import (
    audit_contract_planning_sequence,
    validate_change_specification_binding,
    validate_implementation_plan_binding,
)
from myagent.scenarios import scenario_can_anchor_acceptance
from myagent.domain import ChangeSpecification, Plan
from myagent.storage import TaskStore


TASK_REPORT_PROTOCOL = "myagent-task-report-v1"
REQUIREMENT_TRACEABILITY_PROTOCOL = "myagent-requirement-traceability-v1"

_SECRET_KEY_PARTS = (
    "api_key",
    "apikey",
    "access_token",
    "auth_token",
    "authorization",
    "client_secret",
    "credential",
    "password",
    "private_key",
    "refresh_token",
    "secret",
)
_WITHHELD_KEY_PARTS = (
    "arguments",
    "content",
    "message",
    "messages",
    "output",
    "patch",
    "raw",
    "stderr",
    "stdout",
    "transcript",
    "tool_result",
)
_TOKEN_PATTERN = re.compile(r"(?i)(?:sk-[a-z0-9_-]{12,}|bearer\s+[a-z0-9._~+/=-]{12,})")


def build_task_report(
    store: TaskStore,
    task_id: str,
    *,
    include_events: bool = False,
    include_patches: bool = False,
) -> dict[str, Any]:
    """Return the complete bounded task lifecycle view.

    Every section is derived from persisted state.  The ``evidence_status``
    object intentionally distinguishes automated checks, manual acceptance,
    independent review, and fully verified status.
    """

    task = store.get_task(task_id)
    events = store.list_events(task_id)
    understanding = store.latest_understanding(task_id)
    change_specification = store.latest_change_specification(task_id)
    change_specifications = store.list_change_specifications(task_id)
    latest_plan = store.latest_plan(task_id)
    plan_records = store.list_plans(task_id)
    applied_plans = [plan.to_dict() for plan in store.applied_plans(task_id)]
    changesets = [
        _changeset_report(store, row, include_patch=include_patches)
        for row in store.list_changesets(task_id)
    ]
    verifications = [
        _verification_report(item) for item in store.list_verifications(task_id)
    ]
    raw_verifications = store.list_verifications(task_id)
    scenarios = [_safe_value(item) for item in store.behavioral_scenarios(task_id)]
    acceptance = store.acceptance_summary(task_id)
    acceptance_reviews = [
        _event_report(event, include_payload=include_events)
        for event in events
        if event.get("event_type") in {"llm_review_completed", "deterministic_review_passed"}
    ]
    failure_classifications = [
        _event_report(event, include_payload=include_events)
        for event in events
        if event.get("event_type") == "failure_classified"
    ]
    understanding_reviews = [
        _event_report(event, include_payload=include_events)
        for event in events
        if event.get("event_type") == "understanding_review_completed"
    ]
    reinvestigation_contracts = [
        _event_report(event, include_payload=include_events)
        for event in events
        if event.get("event_type") in {
            "understanding_reinvestigation_required",
            "acceptance_repair_required",
        }
    ]
    impact_report = _latest_payload(events, "impact_report_generated")

    report: dict[str, Any] = {
        "protocol": TASK_REPORT_PROTOCOL,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "task": _safe_value(task),
        "lifecycle": {
            "state": task.get("state"),
            "status": task.get("status"),
            "retries": int(task.get("retries", 0) or 0),
            "created_at": task.get("created_at"),
            "updated_at": task.get("updated_at"),
            "event_count": len(events),
        },
        "task_analysis": _latest_payload(events, "task_classified"),
        "exploration_progress": {
            "checkpoint_count": sum(
                event.get("event_type") == "exploration_checkpoint" for event in events
            ),
            "latest_checkpoint": _latest_payload(events, "exploration_checkpoint"),
            "stall_count": sum(
                event.get("event_type") == "exploration_stalled" for event in events
            ),
            "latest_stall": _latest_payload(events, "exploration_stalled"),
        },
        "understanding": _safe_value(understanding),
        "understanding_reviews": understanding_reviews,
        "change_specification": _safe_value(change_specification),
        "change_specifications": _safe_value(change_specifications),
        "impact_report": impact_report,
        "symbol_attribution": (
            impact_report.get("symbol_attribution", {})
            if isinstance(impact_report, dict)
            else {}
        ),
        "change_scope_audit": _latest_payload(events, "change_scope_audited"),
        "implementation": {
            "latest_plan": _safe_value(latest_plan.to_dict() if latest_plan else None),
            "applied_plans": _safe_value(applied_plans),
            "contract_planning": _safe_value(
                audit_contract_planning_sequence(
                    events,
                    change_specifications,
                    plan_records,
                )
            ),
            "change_specification_binding": _safe_value(
                _plan_binding_status(latest_plan, change_specification)
            ),
            "changesets": changesets,
            "applied_change_bundle": _safe_value(store.applied_change_bundle(task_id)),
        },
        "verification": {
            "runs": verifications,
            "latest_passed": verifications[-1]["passed"] if verifications else None,
        },
        "acceptance": {
            "summary": _safe_value(acceptance),
            "scenarios": scenarios,
            "reviews": acceptance_reviews,
        },
        "requirement_traceability": _safe_value(
            _build_requirement_traceability(
                change_specification,
                understanding,
                scenarios,
                acceptance,
                events,
                raw_verifications[-1] if raw_verifications else None,
            )
        ),
        "evidence_status": _evidence_status(
            acceptance,
            verifications,
            scenarios,
            acceptance_reviews,
        ),
        "evidence": _safe_value(store.list_evidence(task_id)),
        "post_completion_defects": _safe_value(
            store.list_post_completion_defects(task_id)
        ),
        "reinvestigation_contracts": reinvestigation_contracts,
        "model_usage": _safe_value(store.model_usage_summary(task_id)),
        "investigation_metrics": _safe_value(store.investigation_metrics(task_id)),
        "failure_classifications": failure_classifications,
        "replay": _replay_report(events, include_payload=include_events),
        "redaction": {
            "raw_model_messages": "withheld",
            "tool_arguments": "withheld",
            "command_output": "withheld_as_digest",
            "patch_text": "withheld_by_default",
            "credential_shaped_strings": "redacted",
        },
    }
    stable = dict(report)
    stable.pop("generated_at", None)
    report["report_sha256"] = _sha256_json(stable)
    return report


def render_task_report_markdown(report: dict[str, Any]) -> str:
    """Render the report as a review-friendly Markdown document."""

    task = report.get("task", {})
    lifecycle = report.get("lifecycle", {})
    status = report.get("evidence_status", {})
    implementation = report.get("implementation", {})
    verification = report.get("verification", {})
    acceptance = report.get("acceptance", {}).get("summary", {})
    investigation = report.get("investigation_metrics", {})
    investigation_tools = investigation.get("tools", {}) if isinstance(investigation, dict) else {}
    investigation_probes = investigation.get("controller_probes", {}) if isinstance(investigation, dict) else {}
    investigation_model_probes = investigation.get("model_probes", {}) if isinstance(investigation, dict) else {}
    investigation_context = (
        investigation.get("model_context", {})
        if isinstance(investigation, dict)
        else {}
    )
    investigation_recovery = investigation.get("format_recovery", {}) if isinstance(investigation, dict) else {}
    investigation_budgets = investigation.get("discovery_budgets", {}) if isinstance(investigation, dict) else {}
    model_read_file_budget = (
        investigation_budgets.get("model_read_file", {})
        if isinstance(investigation_budgets, dict)
        else {}
    )
    lines = [
        "# MyAgent Task Report",
        "",
        f"- Protocol: `{report.get('protocol', '')}`",
        f"- Task ID: `{task.get('id', '')}`",
        f"- State: `{lifecycle.get('state', '')}`",
        f"- Status: `{lifecycle.get('status', '')}`",
        f"- Report SHA-256: `{report.get('report_sha256', '')}`",
        "",
        "## Request",
        "",
        str(task.get("prompt", "")),
        "",
        "## Evidence Status",
        "",
        f"- Automated verification: `{status.get('automated', {}).get('status', 'pending')}`",
        f"- Manual acceptance: `{status.get('manual', {}).get('status', 'pending')}`",
        f"- Independent review: `{status.get('independent_review', {}).get('status', 'pending')}`",
        f"- Fully verified: `{status.get('fully_verified', False)}`",
        "",
        "## Implementation",
        "",
        f"- Changesets: `{len(implementation.get('changesets', []))}`",
        f"- Changed paths: `{len(implementation.get('applied_change_bundle', {}).get('paths', []))}`",
        f"- Verification runs: `{len(verification.get('runs', []))}`",
        f"- Acceptance status: `{acceptance.get('status', 'pending')}`",
        f"- Requirement traceability: `"
        f"{report.get('requirement_traceability', {}).get('summary', {}).get('verified', 0)} / "
        f"{report.get('requirement_traceability', {}).get('summary', {}).get('total', 0)} verified`",
        "",
        "## Investigation Metrics",
        "",
        f"- Wall-clock event span: `{investigation.get('wall_clock_seconds')}` seconds",
        f"- Tool calls: `{investigation_tools.get('completed_calls', 0)}` completed, "
        f"`{investigation_tools.get('failed_calls', 0)}` failed, "
        f"`{investigation_tools.get('skipped_calls', 0)}` skipped",
        f"- Model discovery `read_file`: `{model_read_file_budget.get('used_calls', 0)}` used, "
        f"`{model_read_file_budget.get('skipped_calls', 0)}` skipped, "
        f"limit `{model_read_file_budget.get('limit')}`, "
        f"remaining `{model_read_file_budget.get('remaining')}`",
        f"- Controller probes: `{investigation_probes.get('completed', 0)}` completed, "
        f"`{investigation_probes.get('failed', 0)}` failed",
        f"- Model probe receipts: `{investigation_model_probes.get('started', 0)}` started, "
        f"`{len(investigation_model_probes.get('by_dimension', {})) if isinstance(investigation_model_probes.get('by_dimension', {}), dict) else 0}` duties",
        f"- Model context: `{investigation_context.get('prepared_calls', 0)}` prepared calls, "
        f"max `{investigation_context.get('max_compacted_context_chars', 0)}` compacted chars, "
        f"`{investigation_context.get('compaction_count', 0)}` compactions, "
        f"`{investigation_context.get('omitted_source_message_count', 0)}` omitted source messages",
        f"- Format recoveries: `{investigation_recovery.get('plan_parse_failures', 0)}` plan parse, "
        f"`{investigation_recovery.get('diagnosis_rejections', 0)}` diagnosis rejection",
        f"- Unfinished model calls: `{len(investigation.get('unfinished_model_calls', []))}`",
    ]
    lines.extend(_render_affected_tests_markdown(report.get("impact_report", {})))
    lines.extend(["", "## Pending", ""])
    pending = status.get("pending", [])
    if pending:
        lines.extend(f"- {item}" for item in pending)
    else:
        lines.append("- None recorded")
    lines.extend(
        [
            "",
            "## Replay",
            "",
            f"- Events: `{report.get('replay', {}).get('event_count', 0)}`",
            f"- Payloads included: `{report.get('replay', {}).get('payloads_included', False)}`",
            "",
            "Raw model messages, command output, and patch text are withheld by default;",
            "the JSON report retains their digests where applicable.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_affected_tests_markdown(impact: Any) -> list[str]:
    if not isinstance(impact, dict):
        return []
    roles_by_path: dict[str, list[str]] = {}
    for field, role in (
        ("direct_tests", "direct"),
        ("path_tests", "path"),
        ("regression_tests", "regression"),
        ("tests", "affected"),
    ):
        paths = impact.get(field, [])
        if not isinstance(paths, list):
            continue
        for path in paths:
            if not isinstance(path, str) or not path.strip():
                continue
            roles = roles_by_path.setdefault(path, [])
            if role != "affected" or not roles:
                if role not in roles:
                    roles.append(role)
    if not roles_by_path:
        return []
    evidence = impact.get("test_selection_evidence", {})
    if not isinstance(evidence, dict):
        evidence = {}

    def cell(value: Any) -> str:
        return _redact_string(str(value)).replace("|", "\\|").replace("\r", " ").replace("\n", " ")

    lines = [
        "", "## Affected Tests", "",
        "Selection evidence explains why a test was selected; outcomes appear in the verification and acceptance records.",
        "", "| Test | Role | Selection evidence |", "| --- | --- | --- |",
    ]
    for path, roles in sorted(roles_by_path.items()):
        records = evidence.get(path, [])
        explanations: list[str] = []
        if isinstance(records, list):
            for record in records:
                if not isinstance(record, dict):
                    continue
                explanations.append(
                    f"{record.get('edge_type', '')}: "
                    f"{record.get('source_symbol', '')} -> {record.get('target_symbol', '')}; "
                    f"{record.get('file_path', '')}:{record.get('line', 0)}; "
                    f"root={record.get('traversal_root', '')}; "
                    f"selection={record.get('selection', '')}"
                )
        lines.append(
            f"| {cell(path)} | {cell(', '.join(roles))} | "
            f"{cell('; '.join(explanations) or 'Missing selection evidence')} |"
        )
    return lines


def _evidence_status(
    acceptance: dict[str, Any],
    verifications: list[dict[str, Any]],
    scenarios: list[Any],
    reviews: list[dict[str, Any]],
) -> dict[str, Any]:
    automated_passed = bool(verifications and verifications[-1].get("passed"))
    if not verifications:
        automated_status = "pending"
    elif automated_passed:
        automated_status = "passed"
    else:
        automated_status = "failed"
    manual_status = str(acceptance.get("status", "pending"))
    if acceptance.get("manual_acceptance_failed"):
        manual_status = "failed"
    elif acceptance.get("manual_acceptance_pending"):
        manual_status = "pending"
    elif acceptance.get("scenario_counts", {}).get("manual_passed", 0):
        manual_status = "passed"
    review_passed = bool(acceptance.get("acceptance_review_passed"))
    independent_status = "passed" if review_passed else "pending"
    if reviews and not review_passed:
        independent_status = "failed" if any(
            event.get("payload", {}).get("passed") is False
            for event in reviews
            if isinstance(event.get("payload"), dict)
        ) else "pending"
    pending: list[str] = []
    if automated_status != "passed":
        pending.append("automated verification")
    if acceptance.get("manual_acceptance_pending"):
        pending.extend(
            f"manual scenario: {item}"
            for item in acceptance.get("pending_scenario_ids", [])
        )
    if independent_status != "passed":
        pending.append("independent acceptance review")
    if acceptance.get("unresolved_post_completion_defects"):
        pending.append("unresolved post-completion defects")
    return {
        "automated": {
            "status": automated_status,
            "run_count": len(verifications),
        },
        "manual": {
            "status": manual_status,
            "scenario_count": len(scenarios),
        },
        "independent_review": {
            "status": independent_status,
            "review_count": len(reviews),
        },
        "fully_verified": acceptance.get("status") == "fully_verified",
        "pending": pending,
    }


def _build_requirement_traceability(
    change_specification: dict[str, Any] | None,
    understanding: dict[str, Any] | None,
    scenarios: list[Any],
    acceptance: dict[str, Any],
    events: list[dict[str, Any]],
    verification: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a conservative, per-obligation acceptance trace.

    The Change Specification is the contract between understanding and
    implementation.  A passing scenario proves exercised behavior, but it is
    not independent acceptance by itself; the latter must be supplied by a
    persisted reviewer coverage row.  Keeping those states separate prevents
    a report from turning a green unit test into a completed user requirement.
    """

    specification = (
        change_specification.get("specification", {})
        if isinstance(change_specification, dict)
        else {}
    )
    if not isinstance(specification, dict):
        specification = {}

    obligations: list[tuple[str, str]] = []
    for field, kind in (
        ("required_behaviors", "required_behavior"),
        ("preserved_invariants", "preserved_invariant"),
        ("verification_scenarios", "verification_scenario"),
    ):
        values = specification.get(field, [])
        if not isinstance(values, (list, tuple)):
            continue
        for value in values:
            text = str(value).strip()
            if text and (kind, text) not in obligations:
                obligations.append((kind, text))

    review_rows: dict[str, dict[str, Any]] = {}
    for event in events:
        if not isinstance(event, dict) or event.get("event_type") not in {
            "llm_review_completed",
            "deterministic_review_passed",
        }:
            continue
        payload = event.get("payload")
        if not isinstance(payload, dict):
            continue
        coverage = payload.get("requirement_coverage", [])
        if not isinstance(coverage, list):
            continue
        for row in coverage:
            if not isinstance(row, dict):
                continue
            requirement = str(row.get("requirement", "")).strip()
            if requirement:
                # Later review events are the authoritative state for the
                # same obligation, so overwrite earlier rows deterministically.
                review_rows[requirement] = dict(row)

    entries: list[dict[str, Any]] = []
    for kind, requirement in obligations:
        matches: list[dict[str, Any]] = []
        for scenario in scenarios:
            if not isinstance(scenario, dict):
                continue
            covers = scenario.get("covers", [])
            if isinstance(covers, (list, tuple)) and requirement in {
                str(item).strip() for item in covers
            }:
                matches.append(scenario)

        passed_scenarios = [
            item
            for item in matches
            if _scenario_passed_for_trace(item, verification=verification)
        ]
        review = review_rows.get(requirement)
        review_verified = bool(
            isinstance(review, dict)
            and str(review.get("status", "")).strip().lower() == "verified"
            and isinstance(review.get("evidence", []), list)
            and any(str(value).strip() for value in review.get("evidence", []))
        )
        if passed_scenarios and review_verified:
            status = "verified"
        elif not matches:
            status = "missing_scenario"
        elif not passed_scenarios:
            status = "scenario_pending"
        else:
            status = "scenario_passed_pending_review"

        scenario_evidence = [
            {
                "scenario_id": str(item.get("id", "")),
                "verification_status": str(item.get("verification_status", "")),
                "evidence_ref": str(item.get("evidence_ref", "")),
            }
            for item in passed_scenarios
        ]
        entries.append(
            {
                "kind": kind,
                "requirement": requirement,
                "status": status,
                "scenario_ids": [str(item.get("id", "")) for item in matches],
                "scenario_evidence": scenario_evidence,
                "review": (
                    {
                        "status": str(review.get("status", "")),
                        "evidence": [
                            str(value)
                            for value in review.get("evidence", [])
                            if str(value).strip()
                        ],
                    }
                    if isinstance(review, dict)
                    else None
                ),
            }
        )

    verified = sum(item["status"] == "verified" for item in entries)
    pending = sum(item["status"] != "verified" for item in entries)
    missing = sum(item["status"] == "missing_scenario" for item in entries)
    return {
        "protocol": REQUIREMENT_TRACEABILITY_PROTOCOL,
        "specification_id": (
            str(change_specification.get("id", ""))
            if isinstance(change_specification, dict)
            else ""
        ),
        "specification_version": (
            int(change_specification.get("version", 0) or 0)
            if isinstance(change_specification, dict)
            else 0
        ),
        "understanding_artifact_binding": _specification_binding_status(
            specification,
            understanding,
        ),
        "acceptance_review_passed": bool(
            acceptance.get("acceptance_review_passed") is True
        ),
        "entries": entries,
        "summary": {
            "total": len(entries),
            "verified": verified,
            "pending": pending,
            "missing_scenarios": missing,
            "coverage_ratio": verified / len(entries) if entries else 0.0,
        },
    }


def _specification_binding_status(
    specification: dict[str, Any],
    understanding: dict[str, Any] | None,
) -> dict[str, Any]:
    if not specification:
        return {"status": "missing_specification", "current": False, "errors": []}
    try:
        parsed = ChangeSpecification.from_dict(specification)
    except ValueError as exc:
        return {
            "status": "invalid_specification",
            "current": False,
            "errors": [str(exc)],
        }
    binding = parsed.understanding_artifact_binding
    if binding is None:
        return {
            "status": "unbound",
            "current": False,
            "errors": ["Change Specification is not bound to an Understanding Artifact"],
        }
    errors = validate_change_specification_binding(parsed, understanding)
    return {
        "status": "current" if not errors else "stale",
        "current": not errors,
        "binding": binding.to_dict(),
        "errors": list(errors),
    }


def _plan_binding_status(
    plan: Plan | None,
    specification_record: dict[str, Any] | None,
) -> dict[str, Any]:
    if plan is None:
        return {"status": "missing_plan", "current": False, "errors": []}
    binding = plan.change_specification_binding
    if specification_record is None:
        return {
            "status": "missing_specification",
            "current": False,
            "binding": binding.to_dict() if binding is not None else None,
            "errors": ["Current Change Specification is missing"],
        }
    if binding is None:
        return {
            "status": "unbound",
            "current": False,
            "errors": ["Implementation Plan is not bound to a Change Specification"],
        }
    errors = validate_implementation_plan_binding(plan, specification_record)
    return {
        "status": "current" if not errors else "stale",
        "current": not errors,
        "binding": binding.to_dict(),
        "errors": list(errors),
    }


def _scenario_passed_for_trace(
    scenario: dict[str, Any], *, verification: dict[str, Any] | None = None
) -> bool:
    # Keep requirement traceability on the same acceptance contract as the
    # reviewer.  A persisted ``verification_status=passed`` is not sufficient
    # for cross-layer/readback scenarios unless runtime evidence was recorded.
    return scenario_can_anchor_acceptance(
        scenario,
        require_manual_provenance=True,
        verification=verification,
        require_verification_binding=True,
    )


def _changeset_report(
    store: TaskStore, row: dict[str, Any], *, include_patch: bool
) -> dict[str, Any]:
    patch_text = str(row.get("patch_text", ""))
    files = store.changeset_files(str(row.get("id", "")))
    result: dict[str, Any] = {
        "id": row.get("id"),
        "status": row.get("status"),
        "changed_files": int(row.get("changed_files", 0) or 0),
        "additions": int(row.get("additions", 0) or 0),
        "deletions": int(row.get("deletions", 0) or 0),
        "created_at": row.get("created_at"),
        "updated_at": row.get("updated_at"),
        "error": _safe_value(row.get("error")),
        "patch": _blob_report(patch_text, include=include_patch),
        "files": _safe_value(files),
    }
    if include_patch:
        # Preserve a reviewable patch while still removing credential-shaped
        # strings if source code accidentally contains one.
        result["patch"]["text"] = _redact_string(patch_text)
    return result


def _verification_report(item: dict[str, Any]) -> dict[str, Any]:
    result = item.get("result", {})
    if not isinstance(result, dict):
        result = {}
    checks: list[dict[str, Any]] = []
    for raw in result.get("checks", []):
        if not isinstance(raw, dict):
            continue
        output = str(raw.get("output", ""))
        checks.append(
            {
                key: raw.get(key)
                for key in (
                    "name",
                    "passed",
                    "duration_seconds",
                    "exit_code",
                    "status",
                    "blocking",
                    "automated",
                )
            }
            | {"output": _blob_report(output, include=False)}
        )
    return {
        "id": item.get("id"),
        "changeset_id": item.get("changeset_id"),
        "passed": bool(item.get("passed")),
        "created_at": item.get("created_at"),
        "source_fingerprint": result.get("source_fingerprint", ""),
        "source_fingerprint_method": result.get("source_fingerprint_method", ""),
        "checks": checks,
    }


def _replay_report(events: list[dict[str, Any]], *, include_payload: bool) -> dict[str, Any]:
    rows = [_event_report(event, include_payload=include_payload) for event in events]
    counts: dict[str, int] = {}
    for event in events:
        kind = str(event.get("event_type", ""))
        counts[kind] = counts.get(kind, 0) + 1
    return {
        "protocol": "myagent-task-replay-v1",
        "event_count": len(events),
        "event_types": counts,
        "payloads_included": include_payload,
        "events": rows,
    }


def _event_report(event: dict[str, Any], *, include_payload: bool) -> dict[str, Any]:
    result: dict[str, Any] = {
        "sequence": event.get("sequence"),
        "event_type": event.get("event_type"),
        "created_at": event.get("created_at"),
    }
    if include_payload:
        result["payload"] = _safe_value(event.get("payload", {}))
    return result


def _latest_payload(events: list[dict[str, Any]], event_type: str) -> dict[str, Any]:
    for event in reversed(events):
        if event.get("event_type") == event_type:
            payload = event.get("payload")
            if isinstance(payload, dict):
                return _safe_value(payload)
    return {}


def _blob_report(value: str, *, include: bool) -> dict[str, Any]:
    encoded = value.encode("utf-8", errors="surrogatepass")
    result: dict[str, Any] = {
        "included": include,
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "bytes": len(encoded),
    }
    if not include and value:
        result["withheld"] = True
    return result


def _safe_value(value: Any) -> Any:
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key, item in value.items():
            name = str(key)
            normalized = name.casefold().replace("-", "_")
            if any(part in normalized for part in _SECRET_KEY_PARTS):
                result[name] = {"redacted": True}
            elif any(part in normalized for part in _WITHHELD_KEY_PARTS):
                if isinstance(item, (str, bytes)):
                    text = item.decode("utf-8", errors="replace") if isinstance(item, bytes) else item
                    result[name] = _blob_report(text, include=False)
                else:
                    result[name] = {"withheld": True}
            else:
                result[name] = _safe_value(item)
        return result
    if isinstance(value, list):
        return [_safe_value(item) for item in value]
    if isinstance(value, tuple):
        return [_safe_value(item) for item in value]
    if isinstance(value, str):
        return _redact_string(value)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)


def _sha256_json(value: Any) -> str:
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _redact_string(value: str) -> str:
    return _TOKEN_PATTERN.sub("<redacted-secret>", value)

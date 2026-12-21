from __future__ import annotations

import hashlib
import json
from typing import Any


STRUCTURED_FAILURE_PROTOCOL = "myagent-structured-failure-findings-v1"
STRUCTURED_FAILURE_FIELDS = (
    "missing_relationships",
    "alternative_paths",
    "required_investigation",
    "unsupported_claims",
)


def structured_failure_findings(value: Any) -> dict[str, list[str]]:
    """Return normalized, replayable project-model findings from a payload.

    The event ledger stores these fields separately from human-readable
    evidence so a benchmark replay does not have to infer semantics from
    wording or identifiers. Callers that accept model JSON validate the shape
    before persisting it; this helper only normalizes already trusted payloads.
    """

    result: dict[str, list[str]] = {}
    if not isinstance(value, dict):
        return result
    for field in STRUCTURED_FAILURE_FIELDS:
        raw = value.get(field, [])
        if isinstance(raw, str):
            values = [raw.strip()] if raw.strip() else []
        elif isinstance(raw, (list, tuple, set)):
            values = []
            seen: set[str] = set()
            for item in raw:
                text = str(item).strip()
                if text and text.casefold() not in seen:
                    values.append(text)
                    seen.add(text.casefold())
        else:
            values = []
        result[field] = values
    return result


def structured_failure_findings_event(value: Any) -> dict[str, Any]:
    """Build a versioned event fragment with a canonical consistency digest."""

    findings = structured_failure_findings(value)
    canonical = json.dumps(
        findings, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return {
        "structured_findings_protocol": STRUCTURED_FAILURE_PROTOCOL,
        "structured_findings": findings,
        "structured_findings_sha256": hashlib.sha256(canonical).hexdigest(),
    }


_UNDERSTANDING_FAILURE_SIGNALS = (
    "additional caller",
    "another caller",
    "missing caller",
    "additional consumer",
    "another consumer",
    "missing consumer",
    "unmodeled consumer",
    "unmodelled consumer",
    "alternative implementation",
    "missing implementation",
    "wrong execution path",
    "unmodeled path",
    "unmodelled path",
    "missing relationship",
    "alternative path",
    "required investigation",
    "unsupported claim",
    "missing state",
    "additional state",
    "another state",
    "unmodeled state",
    "unmodelled state",
    "missing async path",
    "additional async path",
    "another async path",
    "unmodeled async",
    "unmodelled async",
    "missing cache invalidation",
    "additional cache path",
    "another cache path",
    "unmodeled cache",
    "unmodelled cache",
    "missing persistence path",
    "additional persistence path",
    "missing frontend path",
    "missing backend path",
    "missing api path",
    "missing route",
    "missing test coverage",
    "missing test path",
    "incomplete scope",
    "invalid assumption",
    "wrong flow",
    "漏调用",
    "遗漏调用",
    "其他消费者",
    "遗漏消费者",
    "替代实现",
    "执行路径错误",
    "未建模路径",
    "遗漏状态",
    "遗漏异步路径",
    "遗漏缓存失效",
    "遗漏持久化路径",
    "遗漏前端路径",
    "遗漏后端路径",
    "遗漏接口路径",
    "遗漏路由",
    "遗漏测试覆盖",
    "缺失关系",
    "范围不完整",
    "错误假设",
)


def classify_failure(
    *,
    verification: dict[str, Any] | None = None,
    review: dict[str, Any] | None = None,
    environment_error: bool = False,
) -> str:
    """Classify a failed run for metrics and recovery routing."""
    if environment_error:
        return "environment_failure"
    if verification:
        failed_checks = [
            check for check in verification.get("checks", [])
            if isinstance(check, dict) and check.get("passed") is False
            and check.get("blocking", True) is not False
        ]
        for check in failed_checks:
            if _verification_environment_failure(check):
                return "environment_failure"
        # Verification can disprove the task model, but ordinary assertion or
        # syntax failures are implementation failures.  Require an explicit
        # relationship/scope discovery signal before invalidating the whole
        # Understanding Artifact.
        if any(
            _has_structured_understanding_findings(check)
            or any(
                token in _verification_failure_text(check)
                for token in _UNDERSTANDING_FAILURE_SIGNALS
            )
            for check in failed_checks
        ):
            return "understanding_failure"
    if review:
        declared = str(review.get("failure_classification") or "").strip().lower()
        text = _review_failure_text(review)
        source_audit = review.get("source_context_audit", {})
        source_incomplete = bool(
            isinstance(source_audit, dict)
            and source_audit
            and (
                source_audit.get("changed_paths_complete") is False
                or source_audit.get("required_paths_complete") is False
                or source_audit.get("required_context_paths_complete") is False
            )
        )
        reviewer_protocol_failure = any(
            str(issue.get("file", "")).strip() == "<reviewer>"
            for issue in review.get("issues", [])
            if isinstance(issue, dict)
        )
        if source_incomplete or reviewer_protocol_failure:
            return "environment_failure"
        has_understanding_evidence = _has_structured_understanding_findings(review) or any(
            token in text for token in _UNDERSTANDING_FAILURE_SIGNALS
        )
        if declared == "environment_failure":
            # An unsupported environment claim must never trigger another code
            # edit. Stop at the environment boundary even when the reviewer
            # failed to provide a recognizable diagnostic phrase.
            return "environment_failure"
        if has_understanding_evidence:
            return "understanding_failure"
    return "implementation_failure"


def _verification_environment_failure(check: Any) -> bool:
    """Recognize verifier-owned environment failures without masking app failures.

    Verification output is usually the combined stdout/stderr of the project
    command.  A project is allowed to print words such as ``unavailable`` or
    ``timeout`` as part of its own failed behavior, so those words alone are
    not enough to stop repair.  The verifier emits a missing exit code for
    launch, trust, and timeout failures; its canonical prefixes are also kept
    explicit so hand-built/legacy records remain auditable.
    """

    if not isinstance(check, dict):
        return False
    name = str(check.get("name", "")).strip().lower()
    output = str(check.get("output", "")).strip().lower()
    exit_code = check.get("exit_code")
    missing_exit_code = exit_code is None
    canonical_prefixes = (
        "cannot start command:",
        "cannot confirm project trust before running verification:",
        "refusing to run a verification command that did not come from a trusted project configuration",
        "timed out after ",
        "executable is unavailable outside the workspace:",
        "python runtime is unavailable",
        "git executable is unavailable outside the workspace",
    )
    if missing_exit_code and output.startswith(canonical_prefixes):
        return True
    if missing_exit_code and any(
        token in name + " " + output
        for token in ("timeout", "timed out", "unavailable", "cannot start", "trust")
    ):
        return True
    return False


def _review_failure_text(review: dict[str, Any]) -> str:
    values: list[str] = []
    for issue in review.get("issues", []):
        if isinstance(issue, dict):
            values.append(str(issue.get("reason", "")))
    for field in (
        "missing_behavior",
        "regressions",
        "unverified",
        "targeted_fixes",
        # These are structured reviewer findings, not merely prose. A missing
        # relationship or alternative path is evidence that the task model is
        # incomplete and must route back to investigation.
        "missing_relationships",
        "unsupported_claims",
        "alternative_paths",
        "required_investigation",
    ):
        raw = review.get(field, [])
        if isinstance(raw, list):
            if raw:
                values.append(field.replace("_", " "))
                values.extend(str(item) for item in raw)
        elif raw:
            values.extend((field.replace("_", " "), str(raw)))
    for item in review.get("requirement_coverage", []):
        if (
            isinstance(item, dict)
            and str(item.get("status", "")).strip().lower() != "verified"
        ):
            values.append(str(item.get("requirement", "")))
    return " ".join(values).lower()


def _verification_failure_text(check: dict[str, Any]) -> str:
    """Include structured verification findings in deterministic routing."""

    values = [str(check.get("name", "")), str(check.get("output", ""))]
    for field in (
        "missing_relationships",
        "alternative_paths",
        "required_investigation",
        "unsupported_claims",
    ):
        value = check.get(field)
        if isinstance(value, list):
            values.append(field.replace("_", " "))
            values.extend(str(item) for item in value)
        elif value:
            values.extend((field.replace("_", " "), str(value)))
    return " ".join(values).lower()


def _has_structured_understanding_findings(value: dict[str, Any]) -> bool:
    """Return true when a reviewer/verifier supplied a non-empty model-gap field."""

    for field in (
        "missing_relationships",
        "alternative_paths",
        "required_investigation",
        "unsupported_claims",
    ):
        raw = value.get(field)
        if isinstance(raw, (list, tuple, set)) and any(str(item).strip() for item in raw):
            return True
        if isinstance(raw, str) and raw.strip():
            return True
    return False

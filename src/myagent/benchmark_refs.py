from __future__ import annotations

import re
from typing import Any, Hashable

from myagent.errors import ConfigError


CLAIM_SCOPES = frozenset({"coding", "full_product", "backend_only"})


def pinned_commit_sha(value: Any, label: str = "base_ref") -> str:
    """Return a normalized, immutable Git commit identifier."""
    commit = str(value or "").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or commit == "0" * 40:
        raise ConfigError(
            f"{label} must be a full non-zero 40-character commit SHA, "
            "not HEAD, a branch, or a short SHA"
        )
    return commit


def normalize_corpus_evidence(value: Any, label: str = "corpus_evidence") -> dict[str, Any] | None:
    """Validate optional corpus provenance carried by an exported manifest."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ConfigError(f"{label} must be an object")
    protocol = str(value.get("protocol", "")).strip()
    if protocol != "myagent-benchmark-corpus-v1":
        raise ConfigError(
            f"{label}.protocol must be myagent-benchmark-corpus-v1"
        )
    digest = str(value.get("source_sha256", "")).strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", digest) or digest == "0" * 64:
        raise ConfigError(
            f"{label}.source_sha256 must be a non-zero 64-character lowercase hex digest"
        )
    try:
        source_cases = int(value.get("source_cases", 0))
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{label}.source_cases must be a positive integer") from exc
    if source_cases < 1:
        raise ConfigError(f"{label}.source_cases must be a positive integer")
    normalized = {
        "protocol": protocol,
        "source_sha256": digest,
        "source_cases": source_cases,
    }
    if "claim_scope" in value:
        claim_scope = str(value["claim_scope"]).strip().lower()
        if claim_scope not in CLAIM_SCOPES:
            raise ConfigError(
                f"{label}.claim_scope must be one of: "
                + ", ".join(sorted(CLAIM_SCOPES))
            )
        normalized["claim_scope"] = claim_scope
    if "claim_scope_coverage" in value:
        coverage = value["claim_scope_coverage"]
        if not isinstance(coverage, dict):
            raise ConfigError(f"{label}.claim_scope_coverage must be an object")
        try:
            frontend_backend_cases = int(coverage.get("frontend_backend_cases", 0))
            required = int(coverage.get("required_frontend_backend_cases", 0))
        except (TypeError, ValueError) as exc:
            raise ConfigError(
                f"{label}.claim_scope_coverage counts must be integers"
            ) from exc
        if frontend_backend_cases < 0 or required < 0:
            raise ConfigError(
                f"{label}.claim_scope_coverage counts must be non-negative"
            )
        satisfied = coverage.get("satisfied", False)
        if not isinstance(satisfied, bool):
            raise ConfigError(
                f"{label}.claim_scope_coverage.satisfied must be boolean"
            )
        normalized["claim_scope_coverage"] = {
            "frontend_backend_cases": frontend_backend_cases,
            "required_frontend_backend_cases": required,
            "satisfied": satisfied,
        }
        if satisfied != (frontend_backend_cases >= required):
            raise ConfigError(
                f"{label}.claim_scope_coverage.satisfied does not match its counts"
            )
    if "ground_truth_source_cases" in value:
        try:
            ground_truth_source_cases = int(value["ground_truth_source_cases"])
        except (TypeError, ValueError) as exc:
            raise ConfigError(
                f"{label}.ground_truth_source_cases must be a non-negative integer"
            ) from exc
        if ground_truth_source_cases < 0 or ground_truth_source_cases > source_cases:
            raise ConfigError(
                f"{label}.ground_truth_source_cases must be between 0 and source_cases"
            )
        normalized["ground_truth_source_cases"] = ground_truth_source_cases
    for key in ("source_repositories", "source_repository_trees"):
        if key in value:
            try:
                count = int(value[key])
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"{label}.{key} must be a positive integer") from exc
            if count < 1:
                raise ConfigError(f"{label}.{key} must be a positive integer")
            normalized[key] = count
    if "source_dimensions" in value:
        dimensions = value["source_dimensions"]
        if not isinstance(dimensions, list) or any(
            not isinstance(item, str) or not item.strip() for item in dimensions
        ):
            raise ConfigError(f"{label}.source_dimensions must be an array of names")
        normalized["source_dimensions"] = sorted(set(item.strip().lower() for item in dimensions))
    return normalized


def corpus_evidence_matches(value: Any, expected_cases: int) -> bool:
    try:
        evidence = normalize_corpus_evidence(value)
    except ConfigError:
        return False
    return evidence is not None and evidence["source_cases"] == expected_cases


def corpus_evidence_release_shape_matches(value: Any, expected_cases: int) -> bool:
    """Require the diversity metadata emitted by a release corpus export."""
    try:
        evidence = normalize_corpus_evidence(value)
    except ConfigError:
        return False
    if evidence is None or evidence.get("source_cases") != expected_cases:
        return False
    return (
        int(evidence.get("source_repositories", 0)) >= 3
        and int(evidence.get("source_repository_trees", 0)) >= 3
        and len(evidence.get("source_dimensions", [])) >= 5
    )


def corpus_evidence_sets_match(values: list[Any]) -> bool:
    """Return true only when all reports carry identical normalized provenance."""
    try:
        normalized = [normalize_corpus_evidence(value) for value in values]
    except ConfigError:
        return False
    return bool(normalized) and all(item == normalized[0] for item in normalized[1:])


def result_base_ref_map(
    results: Any, *, include_trial: bool
) -> dict[Hashable, str] | None:
    """Return strict per-result Git baselines, or None for non-release evidence."""
    if not isinstance(results, list) or not results:
        return None
    references: dict[Hashable, str] = {}
    for item in results:
        if not isinstance(item, dict):
            return None
        case = str(item.get("case", "")).strip()
        if not case:
            return None
        key: Hashable = case
        if include_trial:
            trial_value = item.get("trial")
            if isinstance(trial_value, bool):
                return None
            try:
                trial = int(trial_value)
            except (TypeError, ValueError):
                return None
            if trial < 1:
                return None
            key = (case, trial)
        raw_ref = item.get("base_ref")
        if not isinstance(raw_ref, str) or raw_ref != raw_ref.strip().lower():
            return None
        try:
            base_ref = pinned_commit_sha(raw_ref, "result.base_ref")
        except ConfigError:
            return None
        if key in references:
            return None
        references[key] = base_ref
    return references


def result_commit_map(results: Any, *, include_trial: bool) -> dict[Hashable, str] | None:
    """Return strict per-result effective commits when reports provide them.

    A base-ref map proves that systems started from the same tree. Release
    comparisons also require a complete evaluated-commit map, so a report
    cannot silently compare different post-change repository states.
    """
    if not isinstance(results, list) or not results:
        return None
    commits: dict[Hashable, str] = {}
    for item in results:
        if not isinstance(item, dict):
            return None
        case = str(item.get("case", "")).strip()
        if not case:
            return None
        key: Hashable = case
        if include_trial:
            trial = item.get("trial")
            if isinstance(trial, bool) or not isinstance(trial, int) or trial < 1:
                return None
            key = (case, trial)
        commit = item.get("commit", item.get("evaluated_commit"))
        if commit is None:
            return None
        if not isinstance(commit, str) or commit != commit.strip().lower():
            return None
        try:
            commits[key] = pinned_commit_sha(commit, "result.commit")
        except ConfigError:
            return None
        if len(commits) != (len(set(commits))):
            return None
    return commits

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from myagent.domain import (
    CHANGE_SPECIFICATION_BINDING_PROTOCOL,
    CONTRACT_PLANNING_PROTOCOL,
    UNDERSTANDING_ARTIFACT_BINDING_PROTOCOL,
    ChangeSpecification,
    ChangeTarget,
    Plan,
)
from myagent.scenarios import (
    behavioral_readback_verification_target,
    cross_layer_verification_target,
)


ACTUAL_CHANGE_SCOPE_AUDIT_PROTOCOL = "myagent-actual-change-scope-audit-v1"
ACTUAL_CHANGE_ATTRIBUTION_BUNDLE_PROTOCOL = (
    "myagent-actual-change-attribution-bundle-v1"
)


def understanding_artifact_sha256(artifact: dict[str, Any]) -> str:
    canonical = json.dumps(
        artifact,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def change_specification_sha256(
    specification: ChangeSpecification | dict[str, Any],
) -> str:
    payload = (
        specification.to_dict()
        if isinstance(specification, ChangeSpecification)
        else specification
    )
    if not isinstance(payload, dict):
        raise ValueError("Change Specification content must be an object")
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def implementation_plan_sha256(plan: Plan | dict[str, Any]) -> str:
    payload = plan.to_dict() if isinstance(plan, Plan) else dict(plan)
    payload.pop("change_specification_binding", None)
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def change_specification_binding(
    specification_record: dict[str, Any],
) -> dict[str, Any]:
    specification = specification_record.get("specification")
    specification_id = str(specification_record.get("id", "")).strip()
    raw_version = specification_record.get("version", 0)
    if isinstance(raw_version, bool):
        raise ValueError("Change Specification version must be a positive integer")
    try:
        specification_version = int(raw_version)
    except (TypeError, ValueError) as exc:
        raise ValueError("Change Specification version must be a positive integer") from exc
    if not isinstance(specification, dict):
        raise ValueError("Change Specification record is missing specification content")
    if not specification_id:
        raise ValueError("Change Specification record is missing its specification id")
    if specification_version < 1:
        raise ValueError("Change Specification version must be a positive integer")
    return {
        "protocol": CHANGE_SPECIFICATION_BINDING_PROTOCOL,
        "specification_id": specification_id,
        "specification_version": specification_version,
        "specification_sha256": change_specification_sha256(specification),
    }


def bind_implementation_plan(
    plan: Plan,
    specification_record: dict[str, Any],
) -> Plan:
    raw = plan.to_dict()
    raw["change_specification_binding"] = change_specification_binding(
        specification_record
    )
    return Plan.from_dict(raw)


def validate_implementation_plan_binding(
    plan: Plan,
    specification_record: dict[str, Any] | None,
    *,
    specification: ChangeSpecification | None = None,
    required: bool = True,
) -> tuple[str, ...]:
    binding = plan.change_specification_binding
    if specification_record is None:
        return (
            ("current Change Specification is missing",)
            if required or binding is not None
            else ()
        )
    if binding is None:
        return (
            ("Implementation Plan is not bound to a Change Specification",)
            if required
            else ()
        )
    try:
        expected = change_specification_binding(specification_record)
    except ValueError as exc:
        return (str(exc),)
    actual = binding.to_dict()
    errors: list[str] = []
    for field_name in (
        "protocol",
        "specification_id",
        "specification_version",
        "specification_sha256",
    ):
        if actual[field_name] != expected[field_name]:
            errors.append(
                "Implementation Plan Change Specification binding has stale or "
                f"mismatched {field_name}"
            )
    if (
        specification is not None
        and change_specification_sha256(specification)
        != expected["specification_sha256"]
    ):
        errors.append(
            "provided Change Specification does not match the persisted specification"
        )
    return tuple(errors)


def understanding_artifact_binding(
    understanding_record: dict[str, Any],
) -> dict[str, Any]:
    artifact = understanding_record.get("artifact")
    artifact_id = str(understanding_record.get("id", "")).strip()
    try:
        artifact_version = int(understanding_record.get("version", 0))
    except (TypeError, ValueError) as exc:
        raise ValueError("Understanding Artifact version must be a positive integer") from exc
    if not isinstance(artifact, dict):
        raise ValueError("Understanding Artifact record is missing artifact content")
    if not artifact_id:
        raise ValueError("Understanding Artifact record is missing its artifact id")
    if artifact_version < 1:
        raise ValueError("Understanding Artifact version must be a positive integer")
    return {
        "protocol": UNDERSTANDING_ARTIFACT_BINDING_PROTOCOL,
        "artifact_id": artifact_id,
        "artifact_version": artifact_version,
        "artifact_sha256": understanding_artifact_sha256(artifact),
    }


def bind_change_specification(
    specification: ChangeSpecification,
    understanding_record: dict[str, Any],
) -> ChangeSpecification:
    raw = specification.to_dict()
    raw["understanding_artifact_binding"] = understanding_artifact_binding(
        understanding_record
    )
    return ChangeSpecification.from_dict(raw)


def validate_change_specification_binding(
    specification: ChangeSpecification,
    understanding_record: dict[str, Any] | None,
    *,
    required: bool = True,
) -> tuple[str, ...]:
    binding = specification.understanding_artifact_binding
    if understanding_record is None:
        return (
            ("current Understanding Artifact is missing",)
            if required or binding is not None
            else ()
        )
    if binding is None:
        return (
            ("Change Specification is not bound to an Understanding Artifact",)
            if required
            else ()
        )
    try:
        expected = understanding_artifact_binding(understanding_record)
    except ValueError as exc:
        return (str(exc),)
    actual = binding.to_dict()
    errors: list[str] = []
    for field_name in (
        "protocol",
        "artifact_id",
        "artifact_version",
        "artifact_sha256",
    ):
        if actual[field_name] != expected[field_name]:
            errors.append(
                "Change Specification Understanding Artifact binding has stale or "
                f"mismatched {field_name}"
            )
    return tuple(errors)


_STRICT_SPECIFICATION_FIELDS = (
    "objective",
    "must_change",
    "may_change",
    "must_not_change",
    "required_behaviors",
    "preserved_invariants",
    "verification_scenarios",
    "temporary_verification_tests",
)


def build_change_specification_from_understanding(
    understanding: dict[str, Any],
    candidate: dict[str, Any] | None,
    *,
    previous_specification: ChangeSpecification | None = None,
    previous_plan: Plan | None = None,
    understanding_record: dict[str, Any] | None = None,
    allow_temporary_tests: bool = True,
) -> ChangeSpecification:
    """Build the implementation contract before an Implementation Plan exists."""

    if not isinstance(candidate, dict):
        raise ValueError("Change Specification response must be a JSON object")
    unexpected_fields = sorted(
        set(candidate)
        - {*_STRICT_SPECIFICATION_FIELDS, "understanding_artifact_binding"}
    )
    if unexpected_fields:
        raise ValueError(
            "strict Change Specification contains unsupported fields: "
            + ", ".join(unexpected_fields)
        )
    missing_fields = [
        field_name
        for field_name in _STRICT_SPECIFICATION_FIELDS
        if field_name not in candidate
    ]
    if missing_fields:
        raise ValueError(
            "strict Change Specification is missing explicit fields: "
            + ", ".join(missing_fields)
        )
    raw = dict(candidate)
    raw.pop("understanding_artifact_binding", None)
    source_task = str(understanding.get("task", "")).strip()
    if not source_task:
        raise ValueError("Verified Understanding is missing the original task")

    supplied_behaviors = list(raw.get("required_behaviors", []))
    if source_task.casefold() not in {
        str(item).strip().casefold()
        for item in supplied_behaviors
        if str(item).strip()
    }:
        supplied_behaviors.append(source_task)
    raw["required_behaviors"] = supplied_behaviors

    artifact_invariants = (
        list(understanding.get("invariants", []))
        if isinstance(understanding.get("invariants", []), (list, tuple))
        else []
    )
    supplied_invariants = list(raw.get("preserved_invariants", []))
    normalized_invariants = {
        str(item).strip().casefold()
        for item in supplied_invariants
        if str(item).strip()
    }
    for invariant in artifact_invariants:
        text = str(invariant).strip()
        if text and text.casefold() not in normalized_invariants:
            supplied_invariants.append(text)
            normalized_invariants.add(text.casefold())
    raw["preserved_invariants"] = supplied_invariants

    specification = ChangeSpecification.from_dict(raw)
    if (previous_specification is None) != (previous_plan is None):
        raise ValueError(
            "repair contract preservation requires both previous_specification and previous_plan"
        )
    if previous_specification is not None and previous_plan is not None:
        specification = preserve_pre_plan_repair_contract(
            specification,
            previous_specification,
            previous_plan,
        )
    if understanding_record is not None:
        record_artifact = understanding_record.get("artifact")
        if not isinstance(record_artifact, dict):
            raise ValueError("Understanding Artifact record is missing artifact content")
        if understanding_artifact_sha256(record_artifact) != understanding_artifact_sha256(
            understanding
        ):
            raise ValueError(
                "Change Specification was derived from content that does not match the "
                "persisted Understanding Artifact"
            )
        specification = bind_change_specification(specification, understanding_record)
    errors = validate_change_specification_contract(
        specification,
        understanding,
        allow_temporary_tests=allow_temporary_tests,
        require_explicit_scope=True,
    )
    if errors:
        raise ValueError("; ".join(errors))
    return specification


def preserve_pre_plan_repair_contract(
    specification: ChangeSpecification,
    previous_specification: ChangeSpecification,
    previous_plan: Plan,
) -> ChangeSpecification:
    """Preserve prior repair obligations without consulting a new plan."""

    if specification.objective != previous_specification.objective:
        raise ValueError("repair change specification cannot replace the original objective")

    def merge_text(previous: tuple[str, ...], current: tuple[str, ...]) -> list[str]:
        result: list[str] = []
        seen: set[str] = set()
        for item in (*previous, *current):
            normalized = item.casefold()
            if normalized not in seen:
                result.append(item)
                seen.add(normalized)
        return result

    raw = specification.to_dict()
    raw["required_behaviors"] = merge_text(
        previous_specification.required_behaviors,
        specification.required_behaviors,
    )
    raw["preserved_invariants"] = merge_text(
        previous_specification.preserved_invariants,
        specification.preserved_invariants,
    )
    raw["verification_scenarios"] = merge_text(
        previous_specification.verification_scenarios,
        specification.verification_scenarios,
    )

    temporary_tests = {
        item.name: item.to_dict()
        for item in previous_specification.temporary_verification_tests
    }
    for item in specification.temporary_verification_tests:
        payload = item.to_dict()
        existing = temporary_tests.get(item.name)
        if existing is not None and existing != payload:
            raise ValueError(
                f"repair cannot redefine temporary verification test: {item.name}"
            )
        temporary_tests[item.name] = payload
    raw["temporary_verification_tests"] = list(temporary_tests.values())

    current_scope = specification_scope(specification)
    previous_scope = specification_scope(previous_specification, previous_plan)
    may_change = list(raw["may_change"])
    existing_may_paths = {
        str(item.get("path", "")).replace("\\", "/")
        for item in may_change
        if isinstance(item, dict) and item.get("path")
    }
    for path in sorted(
        set(previous_scope["allowed_paths"]) - set(current_scope["allowed_paths"])
    ):
        if path not in existing_may_paths:
            may_change.append(
                {
                    "path": path,
                    "reason": "Previously applied change remains in cumulative task scope",
                }
            )
            existing_may_paths.add(path)
    raw["may_change"] = may_change

    must_not_change = list(raw["must_not_change"])
    previous_forbidden = {
        (target.path, target.symbol): target
        for target in previous_specification.must_not_change
    }
    for item in must_not_change:
        if not isinstance(item, dict):
            continue
        previous = previous_forbidden.get((item.get("path"), item.get("symbol")))
        if previous is None:
            continue
        current_evidence = item.get("evidence", [])
        if not isinstance(current_evidence, (list, tuple)):
            current_evidence = []
        item["evidence"] = list(dict.fromkeys([*previous.evidence, *current_evidence]))
    existing_forbidden = {
        (item.get("path"), item.get("symbol"))
        for item in must_not_change
        if isinstance(item, dict)
    }
    for target in previous_specification.must_not_change:
        identity = (target.path, target.symbol)
        if identity not in existing_forbidden:
            must_not_change.append(
                {
                    "path": target.path,
                    "symbol": target.symbol,
                    "reason": target.reason,
                    "evidence": list(target.evidence),
                }
            )
            existing_forbidden.add(identity)
    raw["must_not_change"] = must_not_change
    return ChangeSpecification.from_dict(raw)


def build_change_specification(
    plan: Plan,
    understanding: dict[str, Any] | None = None,
    candidate: dict[str, Any] | None = None,
    *,
    previous_specification: ChangeSpecification | None = None,
    previous_plan: Plan | None = None,
    understanding_record: dict[str, Any] | None = None,
) -> ChangeSpecification:
    """Normalize a model contract, filling safe defaults from verified context.

    The runtime does not require an additional model call: older models that only
    return a plan still receive a complete specification derived from that plan.
    """
    understanding = understanding or {}
    raw = dict(candidate or {})
    # This identity is runtime-owned. Model output cannot select or reuse an
    # Understanding Artifact binding.
    raw.pop("understanding_artifact_binding", None)
    source_task = str(understanding.get("task", "")).strip()
    raw.setdefault("objective", source_task or plan.summary)
    raw.setdefault(
        "must_change",
        [
            {
                **({"symbol": change.symbols[0]} if len(change.symbols) == 1 else {}),
                "path": change.path,
                "reason": change.reason,
            }
            for change in plan.intended_changes
        ],
    )
    planned_paths = {change.path.replace("\\", "/") for change in plan.intended_changes}
    affected = [
        path
        for path in _component_paths(understanding.get("affected_components", []))
        if path not in planned_paths
    ]
    raw.setdefault(
        "may_change",
        [
            {
                "path": path,
                "reason": "Related component discovered by the verified task relationship graph",
            }
            for path in dict.fromkeys(affected)
        ],
    )
    raw.setdefault(
        "must_not_change",
        [],
    )
    if "required_behaviors" not in raw:
        raw["required_behaviors"] = [source_task or plan.summary]
    elif source_task and isinstance(raw.get("required_behaviors"), (list, tuple)):
        # A model-authored summary may accidentally narrow a multi-part user
        # request. Preserve its useful granular requirements, but retain the
        # original task as an immutable catch-all acceptance obligation.
        supplied = list(raw["required_behaviors"])
        if source_task.casefold() not in {
            str(item).strip().casefold() for item in supplied if str(item).strip()
        }:
            supplied.append(source_task)
        raw["required_behaviors"] = supplied
    artifact_invariants = (
        list(understanding.get("invariants", []))
        if isinstance(understanding.get("invariants", []), (list, tuple))
        else []
    )
    if "preserved_invariants" not in raw:
        raw["preserved_invariants"] = artifact_invariants
    elif isinstance(raw.get("preserved_invariants"), (list, tuple)):
        supplied_invariants = list(raw["preserved_invariants"])
        normalized_invariants = {
            str(item).strip().casefold()
            for item in supplied_invariants
            if str(item).strip()
        }
        for invariant in artifact_invariants:
            text = str(invariant).strip()
            if text and text.casefold() not in normalized_invariants:
                supplied_invariants.append(text)
                normalized_invariants.add(text.casefold())
        raw["preserved_invariants"] = supplied_invariants
    raw.setdefault(
        "verification_scenarios",
        list(plan.verification) or [f"Verify the requested behavior: {plan.summary}"],
    )
    raw.setdefault("temporary_verification_tests", [])
    specification = ChangeSpecification.from_dict(raw)
    if (previous_specification is None) != (previous_plan is None):
        raise ValueError(
            "repair contract preservation requires both previous_specification and previous_plan"
        )
    if previous_specification is not None and previous_plan is not None:
        specification = preserve_repair_contract(
            specification,
            plan,
            previous_specification,
            previous_plan,
        )
    if understanding_record is not None:
        record_artifact = understanding_record.get("artifact")
        if not isinstance(record_artifact, dict):
            raise ValueError("Understanding Artifact record is missing artifact content")
        if understanding_artifact_sha256(record_artifact) != understanding_artifact_sha256(
            understanding
        ):
            raise ValueError(
                "Change Specification was derived from content that does not match the "
                "persisted Understanding Artifact"
            )
        specification = bind_change_specification(specification, understanding_record)
    errors = validate_change_specification(specification, plan, understanding)
    if errors:
        raise ValueError("; ".join(errors))
    return specification


def preserve_repair_contract(
    specification: ChangeSpecification,
    plan: Plan,
    previous_specification: ChangeSpecification,
    previous_plan: Plan,
) -> ChangeSpecification:
    """Keep prior acceptance obligations while allowing a targeted repair patch."""

    if specification.objective != previous_specification.objective:
        raise ValueError("repair change specification cannot replace the original objective")

    def merge_text(
        previous: tuple[str, ...], current: tuple[str, ...]
    ) -> list[str]:
        result: list[str] = []
        seen: set[str] = set()
        for item in (*previous, *current):
            normalized = item.casefold()
            if normalized not in seen:
                result.append(item)
                seen.add(normalized)
        return result

    raw = specification.to_dict()
    raw["required_behaviors"] = merge_text(
        previous_specification.required_behaviors,
        specification.required_behaviors,
    )
    raw["preserved_invariants"] = merge_text(
        previous_specification.preserved_invariants,
        specification.preserved_invariants,
    )
    raw["verification_scenarios"] = merge_text(
        previous_specification.verification_scenarios,
        specification.verification_scenarios,
    )

    temporary_tests = {
        item.name: item.to_dict() for item in previous_specification.temporary_verification_tests
    }
    for item in specification.temporary_verification_tests:
        payload = item.to_dict()
        existing = temporary_tests.get(item.name)
        if existing is not None and existing != payload:
            raise ValueError(
                f"repair cannot redefine temporary verification test: {item.name}"
            )
        temporary_tests[item.name] = payload
    raw["temporary_verification_tests"] = list(temporary_tests.values())

    current_scope = specification_scope(specification, plan)
    previous_scope = specification_scope(previous_specification, previous_plan)
    may_change = list(raw["may_change"])
    for path in sorted(
        set(previous_scope["allowed_paths"]) - set(current_scope["allowed_paths"])
    ):
        may_change.append(
            {
                "path": path,
                "reason": "Previously applied change remains in cumulative task scope",
            }
        )
    raw["may_change"] = may_change

    must_not_change = list(raw["must_not_change"])
    previous_forbidden = {
        (target.path, target.symbol): target
        for target in previous_specification.must_not_change
    }
    for item in must_not_change:
        if not isinstance(item, dict):
            continue
        previous = previous_forbidden.get((item.get("path"), item.get("symbol")))
        if previous is None:
            continue
        current_evidence = item.get("evidence", [])
        if not isinstance(current_evidence, (list, tuple)):
            current_evidence = []
        item["evidence"] = list(dict.fromkeys([*previous.evidence, *current_evidence]))
    current_forbidden = set(current_scope["forbidden_paths"])
    for target in previous_specification.must_not_change:
        identity = (target.path, target.symbol)
        existing_identities = {
            (item.get("path"), item.get("symbol"))
            for item in must_not_change
            if isinstance(item, dict)
        }
        if identity not in existing_identities:
            must_not_change.append(
                {
                    "path": target.path,
                    "symbol": target.symbol,
                    "reason": target.reason,
                    "evidence": list(target.evidence),
                }
            )
    for path in sorted(
        set(previous_scope["forbidden_paths"]) - current_forbidden
    ):
        if not any(
            isinstance(item, dict) and item.get("path") == path
            for item in must_not_change
        ):
            must_not_change.append(
                {
                    "path": path,
                    "reason": "Preserved from the original Change Specification",
                    "evidence": [path],
                }
            )
    raw["must_not_change"] = must_not_change
    return ChangeSpecification.from_dict(raw)


def validate_change_specification_contract(
    specification: ChangeSpecification,
    understanding: dict[str, Any] | None = None,
    *,
    allow_temporary_tests: bool = True,
    require_explicit_scope: bool = False,
    require_must_not_change_evidence: bool | None = None,
) -> tuple[str, ...]:
    """Validate a Change Specification without relying on an implementation plan."""

    errors: list[str] = []
    if require_must_not_change_evidence is None:
        # Strict contract planning and release replay must prove why a related
        # component is excluded. Compatibility-mode callers intentionally keep
        # the historical reason-only behavior.
        require_must_not_change_evidence = require_explicit_scope
    scope = specification_scope(specification)
    required_paths = set(scope["required_paths"])
    allowed_paths = set(scope["allowed_paths"])
    forbidden_paths = set(scope["forbidden_paths"])
    if require_explicit_scope and not specification.must_change:
        errors.append("must_change cannot be empty in strict contract planning")
    for path in sorted(allowed_paths & forbidden_paths):
        errors.append(
            f"path is classified as both changeable and must_not_change: {path}"
        )

    if understanding is not None:
        source_task = str(understanding.get("task", "")).strip()
        if source_task and specification.objective != source_task:
            errors.append(
                "change_specification.objective must exactly match the original task"
            )
        artifact_symbols = _understanding_symbols(understanding)
        if artifact_symbols:
            for field_name in ("must_change", "may_change", "must_not_change"):
                for target in getattr(specification, field_name):
                    if target.symbol and not _symbol_resolves(
                        target.symbol, artifact_symbols
                    ):
                        errors.append(
                            f"{field_name} symbol is not present in Understanding Artifact: "
                            + target.symbol
                        )
        if require_explicit_scope:
            related = set(
                _component_paths(understanding.get("affected_components", []))
            )
            tests = {
                str(item.get("file_path", item.get("path", ""))).replace("\\", "/")
                if isinstance(item, dict)
                else str(item).replace("\\", "/")
                for item in understanding.get("tests", [])
            }
            tests.discard("")
            for path in sorted(
                (related - tests) - allowed_paths - forbidden_paths
            ):
                errors.append(
                    "related non-test path is not classified by Change Specification: "
                    + path
                )
        if require_must_not_change_evidence:
            errors.extend(
                must_not_change_evidence_errors(specification, understanding)
            )

    if not specification.required_behaviors:
        errors.append("required_behaviors cannot be empty")
    if not specification.verification_scenarios:
        errors.append("verification_scenarios cannot be empty")
    if len(specification.temporary_verification_tests) > 3:
        errors.append("temporary_verification_tests cannot contain more than 3 tests")
    if specification.temporary_verification_tests and not allow_temporary_tests:
        errors.append("temporary_verification_tests are disabled by project policy")
    test_names = [item.name for item in specification.temporary_verification_tests]
    if len(test_names) != len(set(test_names)):
        errors.append("temporary_verification_tests names must be unique")
    coverage_contract = {
        *specification.required_behaviors,
        *specification.preserved_invariants,
        *specification.verification_scenarios,
    }
    api_routes = _understanding_api_routes(understanding or {})
    allowed_verification_targets = _understanding_verification_targets(
        understanding or {}
    )
    for item in specification.temporary_verification_tests:
        allowed_coverage = coverage_contract | (api_routes if item.kind == "api" else set())
        unknown_coverage = sorted(set(item.covers) - allowed_coverage)
        if unknown_coverage:
            errors.append(
                f"temporary verification test {item.name} covers undeclared behavior: "
                + ", ".join(unknown_coverage)
            )
        if item.kind == "api" and not (set(item.covers) & api_routes):
            errors.append(
                f"temporary API test {item.name} must cover an API route from the Understanding Artifact"
            )
        unknown_targets = sorted(set(item.targets) - allowed_verification_targets)
        if unknown_targets:
            errors.append(
                f"temporary verification test {item.name} declares unknown verification target: "
                + ", ".join(unknown_targets)
            )
    return tuple(errors)


def must_not_change_evidence_errors(
    specification: ChangeSpecification,
    understanding: dict[str, Any],
) -> tuple[str, ...]:
    """Verify forbidden targets are grounded in the current Understanding Artifact.

    A free-form reason is useful for humans but cannot establish that a model
    excluded a real caller, consumer, or state boundary. Evidence therefore
    has to identify the target path/symbol itself, or an indexed relationship
    whose endpoint is the target. This function is deliberately deterministic
    so release replay can recompute it from persisted artifacts.
    """

    artifact_paths = _understanding_paths(understanding)
    artifact_symbols = _understanding_symbols(understanding)
    artifact_relationships = _understanding_relationships(understanding)
    errors: list[str] = []
    for index, target in enumerate(specification.must_not_change, 1):
        label = f"must_not_change[{index}]"
        evidence = tuple(item.strip() for item in target.evidence if item.strip())
        if not evidence:
            errors.append(f"{label} requires evidence bound to the Understanding Artifact")
            continue

        if target.path:
            path = target.path.replace("\\", "/").strip()
            if path not in artifact_paths:
                errors.append(
                    f"{label} path is not present in Understanding Artifact: {path}"
                )
            elif not any(_path_evidence_matches(item, path) for item in evidence):
                errors.append(
                    f"{label} evidence does not identify target path: {path}"
                )

        if target.symbol:
            symbol = target.symbol.strip()
            if not _symbol_resolves(symbol, artifact_symbols):
                errors.append(
                    f"{label} symbol is not present in Understanding Artifact: {symbol}"
                )
            elif not any(
                _symbol_evidence_matches(item, symbol, artifact_symbols, artifact_relationships)
                for item in evidence
            ):
                errors.append(
                    f"{label} evidence does not identify target symbol or relationship endpoint: "
                    + symbol
                )
    return tuple(errors)


def _understanding_paths(value: dict[str, Any]) -> set[str]:
    """Collect repository paths represented by the artifact's graph records."""

    paths: set[str] = set()
    # ``path`` is overloaded by root-cause IDs, API routes, and other prose
    # records. Only these source-bearing buckets are allowed to authorize a
    # forbidden path target.
    source_fields = ("affected_components", "files", "file_nodes", "tests")
    for field_name in source_fields:
        field_value = value.get(field_name, [])
        paths.update(_component_paths(field_value))
        stack: list[Any] = [field_value]
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                keys = ("file_path", "path") if field_name in {
                    "affected_components", "files", "file_nodes", "tests"
                } else ("file_path",)
                for key in keys:
                    candidate = str(item.get(key, "")).replace("\\", "/").strip()
                    if candidate and not candidate.startswith(("http://", "https://")):
                        paths.add(candidate)
                stack.extend(item.values())
            elif isinstance(item, (list, tuple)):
                stack.extend(item)
    return paths


def _understanding_relationships(value: dict[str, Any]) -> set[tuple[str, str, str]]:
    """Collect every persisted relationship identity, including nested chains."""

    relationships: set[tuple[str, str, str]] = set()
    stack: list[Any] = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            src = str(item.get("src_symbol", "")).strip()
            dst = str(item.get("dst_symbol", "")).strip()
            edge = str(item.get("edge_type", "")).strip().upper()
            if src and dst and edge:
                relationships.add((src, dst, edge))
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return relationships


def _path_evidence_matches(evidence: str, path: str) -> bool:
    candidate = evidence.replace("\\", "/").strip()
    normalized = path.replace("\\", "/").strip()
    return candidate == normalized or candidate.startswith(normalized + ":")


def _symbol_evidence_matches(
    evidence: str,
    target: str,
    artifact_symbols: set[str],
    artifact_relationships: set[tuple[str, str, str]],
) -> bool:
    candidate = evidence.strip()
    if _symbol_resolves(candidate, artifact_symbols) and (
        _symbol_scope_matches(target, candidate)
        or _symbol_scope_matches(candidate, target)
    ):
        return True
    match = re.match(
        r"^\s*(?P<src>.+?)\s*-\[(?P<edge>[A-Za-z0-9_]+)\]->\s*(?P<dst>.+?)\s*$",
        candidate,
    )
    if match is None:
        return False
    src = match.group("src").strip()
    edge = match.group("edge").upper()
    dst = match.group("dst").strip()
    if (src, dst, edge) not in artifact_relationships:
        return False
    return _symbol_scope_matches(target, src) or _symbol_scope_matches(target, dst)


def validate_change_specification(
    specification: ChangeSpecification,
    plan: Plan,
    understanding: dict[str, Any] | None = None,
    *,
    allow_temporary_tests: bool = True,
) -> tuple[str, ...]:
    """Require the plan to be fully classified by the implementation contract."""
    planned_paths = {change.path.replace("\\", "/") for change in plan.intended_changes}
    planned_symbols = {
        symbol
        for change in plan.intended_changes
        for symbol in change.symbols
    }
    scope = specification_scope(specification, plan)
    required_paths = set(scope["required_paths"])
    allowed_paths = set(scope["allowed_paths"])
    forbidden_paths = set(scope["forbidden_paths"])
    errors = list(
        validate_change_specification_contract(
            specification,
            understanding,
            allow_temporary_tests=allow_temporary_tests,
        )
    )
    for path in sorted(required_paths - planned_paths):
        errors.append(f"must_change path is absent from intended_changes: {path}")
    for path in sorted(planned_paths - allowed_paths):
        errors.append(f"planned path is not classified as must_change or may_change: {path}")
    for path in sorted(planned_paths & forbidden_paths):
        errors.append(f"planned path is classified as must_not_change: {path}")
    for target in specification.must_change:
        if target.symbol and target.symbol not in planned_symbols:
            errors.append(
                f"must_change symbol is absent from intended_changes symbols: {target.symbol}"
            )
    # Every non-test component discovered by the task relationship graph must
    # be explicitly classified.  Leaving a related file out of the contract
    # is precisely how a first patch silently misses a caller, consumer, cache
    # adapter, or alternate implementation.  The default contract classifies
    # these as may_change; a model that intentionally excludes one must put it
    # in must_not_change with a reason.
    if understanding is not None:
        scope_audit = infer_change_scope(plan, understanding, specification)
        for path in scope_audit["unclassified_related_paths"]:
            errors.append(
                "related non-test path is not classified by Change Specification: " + path
            )
    return tuple(errors)


def _understanding_verification_targets(
    understanding: dict[str, Any],
) -> set[str]:
    targets: set[str] = set()
    for candidate in understanding.get("cross_layer_paths", []):
        if isinstance(candidate, dict) and candidate.get("relationship_chain"):
            expected = cross_layer_verification_target(candidate)
            if candidate.get("verification_target") == expected:
                targets.add(expected)
    for flow in understanding.get("behavioral_flows", []):
        if isinstance(flow, dict):
            expected = behavioral_readback_verification_target(flow)
            if flow.get("verification_target") == expected:
                targets.add(expected)
    return targets


def specification_scope(
    specification: ChangeSpecification,
    plan: Plan | None = None,
) -> dict[str, list[str]]:
    mapping = _symbol_path_mapping(plan)

    def paths(targets: tuple[ChangeTarget, ...]) -> set[str]:
        result = _target_paths(targets)
        for target in targets:
            if target.symbol:
                result.update(mapping.get(target.symbol, ()))
        return result

    return {
        "required_paths": sorted(paths(specification.must_change)),
        "allowed_paths": sorted(
            paths(specification.must_change) | paths(specification.may_change)
        ),
        "forbidden_paths": sorted(paths(specification.must_not_change)),
    }


def audit_actual_change_scope(
    attribution: dict[str, Any],
    plan: Plan,
    specification: ChangeSpecification,
) -> dict[str, Any]:
    """Compare diff-derived symbols with the exact implementation contract."""

    files = attribution.get("files", [])
    if not isinstance(files, list):
        files = []
    actual_by_path = {
        str(item.get("path", "")).replace("\\", "/"): [
            str(symbol).strip()
            for symbol in item.get("actual_symbols", [])
            if str(symbol).strip()
        ]
        for item in files
        if isinstance(item, dict) and str(item.get("path", "")).strip()
    }
    declared_by_path = {
        change.path.replace("\\", "/"): list(
            dict.fromkeys(str(symbol).strip() for symbol in change.symbols if str(symbol).strip())
        )
        for change in plan.intended_changes
    }
    plan_symbol_paths = {
        symbol: {
            change.path.replace("\\", "/")
            for change in plan.intended_changes
            if any(_symbol_scope_matches(symbol, candidate) for candidate in change.symbols)
        }
        for symbol in {
            str(candidate).strip()
            for change in plan.intended_changes
            for candidate in change.symbols
            if str(candidate).strip()
        }
    }

    def target_paths(target: ChangeTarget) -> set[str]:
        if target.path:
            return {target.path.replace("\\", "/")}
        if not target.symbol:
            return set()
        return {
            path
            for symbol, paths in plan_symbol_paths.items()
            if _symbol_scope_matches(target.symbol, symbol)
            or _symbol_scope_matches(symbol, target.symbol)
            for path in paths
        }

    allowed_by_path = {path: list(symbols) for path, symbols in declared_by_path.items()}
    for target in (*specification.must_change, *specification.may_change):
        if not target.symbol:
            continue
        for path in target_paths(target):
            allowed_by_path.setdefault(path, [])
            if target.symbol not in allowed_by_path[path]:
                allowed_by_path[path].append(target.symbol)

    forbidden_hits: list[dict[str, str]] = []
    for target in specification.must_not_change:
        if not target.symbol:
            continue
        paths = target_paths(target) or set(actual_by_path)
        for path in sorted(paths):
            for actual in actual_by_path.get(path, []):
                if _symbol_scope_matches(target.symbol, actual):
                    forbidden_hits.append(
                        {"path": path, "symbol": actual, "forbidden_by": target.symbol}
                    )

    undeclared: list[dict[str, str]] = []
    for path, actual_symbols in sorted(actual_by_path.items()):
        allowed = allowed_by_path.get(path, [])
        if not allowed:
            # An explicit path-only contract authorizes that file at path
            # granularity. The report preserves that weaker scope instead of
            # pretending the model named a symbol it did not name.
            continue
        for actual in actual_symbols:
            if not any(_symbol_scope_matches(symbol, actual) for symbol in allowed):
                undeclared.append({"path": path, "symbol": actual})

    required_symbols: list[dict[str, str | None]] = []
    missing_required: list[dict[str, str | None]] = []
    for target in specification.must_change:
        if not target.symbol:
            continue
        paths = target_paths(target)
        record = {
            "path": target.path.replace("\\", "/") if target.path else None,
            "symbol": target.symbol,
        }
        required_symbols.append(record)
        candidates = (
            [symbol for path in paths for symbol in actual_by_path.get(path, [])]
            if paths
            else [symbol for values in actual_by_path.values() for symbol in values]
        )
        if not any(_symbol_scope_matches(target.symbol, actual) for actual in candidates):
            missing_required.append(record)

    untouched_declared: list[dict[str, str]] = []
    for path, declared in sorted(declared_by_path.items()):
        actual = actual_by_path.get(path, [])
        for symbol in declared:
            if not any(_symbol_scope_matches(symbol, candidate) for candidate in actual):
                untouched_declared.append({"path": path, "symbol": symbol})

    unverifiable_symbol_scopes = sorted(
        path
        for path, declared in declared_by_path.items()
        if declared
        and any(
            isinstance(item, dict)
            and str(item.get("path", "")).replace("\\", "/") == path
            and item.get("granularity") != "symbol"
            for item in files
        )
    )
    complete = attribution.get("complete") is True
    contract_satisfied = bool(
        complete
        and not undeclared
        and not forbidden_hits
        and not missing_required
        and not unverifiable_symbol_scopes
    )
    result = dict(attribution)
    result.update(
        {
            "scope_audit_protocol": ACTUAL_CHANGE_SCOPE_AUDIT_PROTOCOL,
            "implementation_plan_sha256": implementation_plan_sha256(plan),
            "change_specification_sha256": change_specification_sha256(specification),
            "declared_symbols_by_path": declared_by_path,
            "allowed_symbols_by_path": allowed_by_path,
            "required_symbols": required_symbols,
            "actual_changed_symbols": list(
                dict.fromkeys(
                    symbol for values in actual_by_path.values() for symbol in values
                )
            ),
            "undeclared_changed_symbols": undeclared,
            "forbidden_changed_symbols": forbidden_hits,
            "missing_required_symbols": missing_required,
            "untouched_declared_symbols": untouched_declared,
            "unverifiable_symbol_scopes": unverifiable_symbol_scopes,
            "contract_satisfied": contract_satisfied,
        }
    )
    return result


def combine_actual_change_attributions(
    attributions: list[dict[str, Any]],
    active_changeset_ids: list[str],
) -> dict[str, Any]:
    """Build the cumulative attribution for the changesets still applied."""

    active = [str(item) for item in active_changeset_ids if str(item).strip()]
    by_changeset: dict[str, list[dict[str, Any]]] = {}
    for attribution in attributions:
        if not isinstance(attribution, dict):
            continue
        changeset_id = str(attribution.get("changeset_id", "")).strip()
        if changeset_id in active:
            by_changeset.setdefault(changeset_id, []).append(attribution)
    duplicate_ids = sorted(
        changeset_id
        for changeset_id, records in by_changeset.items()
        if len(records) != 1
    )
    selected = [
        by_changeset[changeset_id][0]
        for changeset_id in active
        if len(by_changeset.get(changeset_id, [])) == 1
    ]
    missing_ids = [
        changeset_id for changeset_id in active if changeset_id not in by_changeset
    ]

    def unique_records(field: str) -> list[Any]:
        result: list[Any] = []
        seen: set[str] = set()
        for record in selected:
            values = record.get(field, [])
            if not isinstance(values, list):
                continue
            for value in values:
                identity = json.dumps(
                    value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                )
                if identity not in seen:
                    seen.add(identity)
                    result.append(value)
        return result

    actual_symbols = list(
        dict.fromkeys(
            str(symbol)
            for record in selected
            for symbol in record.get("actual_changed_symbols", [])
            if str(symbol).strip()
        )
    )
    complete = bool(active) and not missing_ids and not duplicate_ids and all(
        record.get("complete") is True for record in selected
    )
    contract_satisfied = bool(
        complete
        and all(record.get("contract_satisfied") is True for record in selected)
    )
    return {
        "protocol": ACTUAL_CHANGE_ATTRIBUTION_BUNDLE_PROTOCOL,
        "active_changeset_ids": active,
        "changesets": selected,
        "missing_changeset_ids": missing_ids,
        "duplicate_changeset_ids": duplicate_ids,
        "actual_changed_symbols": actual_symbols,
        "undeclared_changed_symbols": unique_records(
            "undeclared_changed_symbols"
        ),
        "forbidden_changed_symbols": unique_records(
            "forbidden_changed_symbols"
        ),
        "missing_required_symbols": unique_records("missing_required_symbols"),
        "unverifiable_symbol_scopes": sorted(
            {
                str(path)
                for record in selected
                for path in record.get("unverifiable_symbol_scopes", [])
                if str(path).strip()
            }
        ),
        "complete": complete,
        "contract_satisfied": contract_satisfied,
    }


def _symbol_scope_matches(declared: str, actual: str) -> bool:
    expected = str(declared).strip()
    candidate = str(actual).strip()
    if not expected or not candidate:
        return False
    if expected == candidate:
        return True
    return any(candidate.endswith(separator + expected) for separator in (".", "::", "#"))


def infer_change_scope(
    plan: Plan,
    understanding: dict[str, Any],
    specification: ChangeSpecification,
) -> dict[str, Any]:
    planned = {change.path.replace("\\", "/") for change in plan.intended_changes}
    related = set(_component_paths(understanding.get("affected_components", [])))
    tests = {
        str(item.get("file_path", item.get("path", ""))).replace("\\", "/")
        if isinstance(item, dict)
        else str(item).replace("\\", "/")
        for item in understanding.get("tests", [])
    }
    tests.discard("")
    scope = specification_scope(specification, plan)
    return {
        **scope,
        "planned_paths": sorted(planned),
        "related_non_test_paths": sorted((related - tests) - planned),
        "related_test_paths": sorted(related & tests),
        "unclassified_related_paths": sorted(
            (related - tests) - set(scope["allowed_paths"]) - set(scope["forbidden_paths"])
        ),
    }


def _component_paths(value: Any) -> tuple[str, ...]:
    """Normalize artifact component entries emitted by old and new models."""
    if not isinstance(value, (list, tuple, set)):
        return ()
    result: list[str] = []
    for item in value:
        if isinstance(item, dict):
            candidate = item.get("file_path", item.get("path", ""))
        else:
            candidate = item
        path = str(candidate).replace("\\", "/").strip()
        if path and path not in result:
            result.append(path)
    return tuple(result)


def _understanding_symbols(value: dict[str, Any]) -> set[str]:
    symbols: set[str] = set()
    for field in (
        "entry_points", "related_symbols", "execution_paths", "state_reads",
        "forward_execution_paths", "upstream_callers",
        "critical_relationships",
        # A file node is a navigation anchor, not a symbol definition.  Keep
        # it in the evidence set so a file-only understanding cannot silently
        # authorize an invented symbol target.
        "file_nodes",
        "state_writes", "async_paths", "exception_paths", "external_effects",
        "api_paths", "database", "cache", "config", "implementations",
        "relationships",
    ):
        records = value.get(field, [])
        if not isinstance(records, list):
            continue
        for item in records:
            if isinstance(item, dict):
                for key in ("qualified_name", "src_symbol", "dst_symbol"):
                    candidate = str(item.get(key, "")).strip()
                    if candidate:
                        symbols.add(candidate)
            elif field == "related_symbols":
                candidate = str(item).strip()
                if candidate:
                    symbols.add(candidate)
    return symbols


def _understanding_api_routes(value: dict[str, Any]) -> set[str]:
    routes: set[str] = set()
    records = value.get("api_paths", [])
    if isinstance(records, dict):
        records = [records]
    if not isinstance(records, list):
        return routes
    for item in records:
        if not isinstance(item, dict):
            candidate = str(item).strip()
        elif str(item.get("route", "")).strip():
            candidate = str(item["route"]).strip()
        elif str(item.get("edge_type", "")).upper() == "API_CALLS":
            candidate = str(item.get("dst_symbol", "")).strip()
        elif str(item.get("edge_type", "")).upper() == "ROUTES_TO":
            candidate = str(item.get("src_symbol", "")).strip()
        else:
            candidate = ""
        if candidate:
            routes.add(candidate)
    return routes


def _symbol_resolves(symbol: str, anchors: set[str]) -> bool:
    normalized = symbol.strip()
    return normalized in anchors or any(
        anchor.endswith("." + normalized) for anchor in anchors
    )


def audit_contract_planning_sequence(
    events: list[dict[str, Any]],
    specification_records: list[dict[str, Any]],
    plan_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Reconstruct whether each specification was persisted before its plan was generated."""

    specifications: dict[tuple[str, int], dict[str, Any]] = {}
    for record in specification_records:
        try:
            identity = change_specification_binding(record)
        except (TypeError, ValueError):
            continue
        specifications[
            (
                str(identity["specification_id"]),
                int(identity["specification_version"]),
            )
        ] = record

    def sequence(event: dict[str, Any]) -> int:
        value = event.get("sequence", 0)
        return int(value) if isinstance(value, int) and not isinstance(value, bool) else 0

    def matching_events(event_type: str) -> list[dict[str, Any]]:
        return [
            event
            for event in events
            if event.get("event_type") == event_type and sequence(event) > 0
        ]

    understanding_events = matching_events("understanding_evaluated")
    specification_generated_events = matching_events(
        "change_specification_generated"
    )
    specification_saved_events = matching_events("change_specification_saved")
    plan_generated_events = matching_events("implementation_plan_generated")
    plan_saved_events = matching_events("plan_saved")
    entries: list[dict[str, Any]] = []

    for record in plan_records:
        blockers: list[str] = []
        plan_id = str(record.get("id", "")).strip()
        raw_version = record.get("version", 0)
        try:
            plan_version = int(raw_version)
            plan = Plan.from_dict(record.get("plan", {}))
        except (TypeError, ValueError):
            entries.append(
                {
                    "plan_id": plan_id,
                    "plan_version": raw_version,
                    "passed": False,
                    "blockers": ["Implementation Plan record is invalid"],
                }
            )
            continue
        binding = plan.change_specification_binding
        if not plan_id or plan_version < 1:
            blockers.append("Implementation Plan identity is invalid")
        if binding is None:
            blockers.append("Implementation Plan is not bound to a Change Specification")
            specification_identity: dict[str, Any] = {}
            specification_record = None
        else:
            specification_identity = binding.to_dict()
            specification_record = specifications.get(
                (binding.specification_id, binding.specification_version)
            )
            if specification_record is None:
                blockers.append(
                    "Implementation Plan binding does not resolve to specification history"
                )

        plan_saved = next(
            (
                event
                for event in reversed(plan_saved_events)
                if str(event.get("payload", {}).get("plan_id", "")) == plan_id
                and event.get("payload", {}).get("version") == plan_version
            ),
            None,
        )
        if plan_saved is None:
            blockers.append("plan_saved event is missing")
        plan_saved_sequence = sequence(plan_saved or {})
        plan_digest = implementation_plan_sha256(plan)
        plan_generated = next(
            (
                event
                for event in reversed(plan_generated_events)
                if sequence(event) < plan_saved_sequence
                and event.get("payload", {}).get("protocol")
                == CONTRACT_PLANNING_PROTOCOL
                and event.get("payload", {}).get("source")
                == "isolated_model_call"
                and event.get("payload", {}).get("implementation_plan_sha256")
                == plan_digest
                and event.get("payload", {}).get("change_specification_binding")
                == specification_identity
            ),
            None,
        )
        if plan_generated is None:
            blockers.append("isolated implementation-plan generation event is missing")
        plan_generated_sequence = sequence(plan_generated or {})

        specification_saved = None
        specification_generated = None
        understanding_event = None
        specification_saved_sequence = 0
        specification_generated_sequence = 0
        understanding_sequence = 0
        understanding_binding: dict[str, Any] = {}
        if specification_record is not None:
            specification_saved = next(
                (
                    event
                    for event in reversed(specification_saved_events)
                    if str(event.get("payload", {}).get("specification_id", ""))
                    == str(specification_record.get("id", ""))
                    and event.get("payload", {}).get("version")
                    == specification_record.get("version")
                ),
                None,
            )
            if specification_saved is None:
                blockers.append("change_specification_saved event is missing")
            specification_saved_sequence = sequence(specification_saved or {})
            specification_digest = ""
            try:
                parsed_specification = ChangeSpecification.from_dict(
                    specification_record.get("specification", {})
                )
                if parsed_specification.understanding_artifact_binding is not None:
                    understanding_binding = (
                        parsed_specification.understanding_artifact_binding.to_dict()
                    )
                specification_digest = change_specification_sha256(
                    specification_record.get("specification", {})
                )
            except (TypeError, ValueError):
                blockers.append("Change Specification record is invalid")
            specification_generated = next(
                (
                    event
                    for event in reversed(specification_generated_events)
                    if sequence(event) < specification_saved_sequence
                    and event.get("payload", {}).get("protocol")
                    == CONTRACT_PLANNING_PROTOCOL
                    and event.get("payload", {}).get("source")
                    == "isolated_model_call"
                    and event.get("payload", {}).get("specification_sha256")
                    == specification_digest
                    and event.get("payload", {}).get(
                        "understanding_artifact_binding"
                    )
                    == understanding_binding
                ),
                None,
            )
            if specification_generated is None:
                blockers.append("isolated change-specification generation event is missing")
            specification_generated_sequence = sequence(
                specification_generated or {}
            )
            artifact_id = str(understanding_binding.get("artifact_id", ""))
            understanding_event = next(
                (
                    event
                    for event in reversed(understanding_events)
                    if sequence(event) < specification_generated_sequence
                    and str(event.get("payload", {}).get("artifact_id", ""))
                    == artifact_id
                    and event.get("payload", {}).get("verified") is True
                ),
                None,
            )
            if understanding_event is None:
                blockers.append("verified Understanding Artifact event is missing")
            understanding_sequence = sequence(understanding_event or {})

        stage_sequences = {
            "understanding_verified": understanding_sequence,
            "change_specification_generated": specification_generated_sequence,
            "change_specification_persisted": specification_saved_sequence,
            "implementation_plan_generated": plan_generated_sequence,
            "implementation_plan_persisted": plan_saved_sequence,
        }
        ordered = list(stage_sequences.values())
        if any(value < 1 for value in ordered) or ordered != sorted(ordered) or len(
            set(ordered)
        ) != len(ordered):
            blockers.append(
                "contract planning stages are missing, duplicated, or out of order"
            )
        entries.append(
            {
                "plan_id": plan_id,
                "plan_version": plan_version,
                "implementation_plan_sha256": plan_digest,
                "change_specification_binding": specification_identity,
                "understanding_artifact_binding": understanding_binding,
                "stage_sequences": stage_sequences,
                "passed": not blockers,
                "blockers": blockers,
            }
        )

    passed = bool(entries) and all(entry.get("passed") is True for entry in entries)
    return {
        "protocol": CONTRACT_PLANNING_PROTOCOL,
        "passed": passed,
        "status": "separate" if passed else ("missing" if not entries else "invalid"),
        "entries": entries,
        "blockers": [
            f"plan {entry.get('plan_id') or '<missing>'}: {blocker}"
            for entry in entries
            for blocker in entry.get("blockers", [])
        ]
        or ([] if entries else ["No Implementation Plan records were available"]),
    }


def _target_paths(targets: tuple[ChangeTarget, ...]) -> set[str]:
    return {
        target.path.replace("\\", "/")
        for target in targets
        if target.path is not None
    }


def _symbol_path_mapping(plan: Plan | None) -> dict[str, set[str]]:
    mapping: dict[str, set[str]] = {}
    if plan is None:
        return mapping
    for change in plan.intended_changes:
        path = change.path.replace("\\", "/")
        for symbol in change.symbols:
            mapping.setdefault(symbol, set()).add(path)
    return mapping


def specification_prompt(specification: ChangeSpecification) -> str:
    return (
        "Change Specification (implementation contract):\n"
        + json.dumps(specification.to_dict(), ensure_ascii=False)
    )

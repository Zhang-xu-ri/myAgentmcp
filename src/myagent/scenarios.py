from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from typing import Any, Iterable

from myagent.domain import TemporaryVerificationTest


BEHAVIORAL_SCENARIO_AUDIT_PROTOCOL = "myagent-behavioral-scenario-audit-v2"
BEHAVIORAL_SCENARIO_RESULT_PROTOCOL = "myagent-behavioral-scenario-result-v1"
# Kept here (rather than importing verification.py) so the shared acceptance
# predicate can validate runtime receipts without introducing an import cycle.
TEMPORARY_VERIFICATION_PROTOCOL = "myagent-temporary-verification-v3"

# Cross-layer candidates are deterministic, bounded evidence.  These limits
# are part of the artifact/replay contract: callers may provide fewer
# candidates, but an imported artifact cannot force scenario generation or
# write/readback pairing to traverse an unbounded graph.
MAX_CROSS_LAYER_PATHS = 16
MAX_CROSS_LAYER_CHAIN_LENGTH = 8
MAX_BEHAVIORAL_FLOWS = 6
# A change specification can contain model-authored requirements, invariants,
# configured checks, affected tests, and graph-derived paths at the same time.
# Keep the complete scenario contract bounded as well; dropping the tail would
# silently remove acceptance obligations, so overflow is represented by a
# blocking sentinel and rejected by the audit below.
MAX_BEHAVIORAL_SCENARIOS = 64


_SCENARIO_OUTCOME_FIELDS = frozenset(
    {
        "status",
        "result_note",
        "evidence_ref",
        "result_sequence",
        "manual_result",
        "result_ignored",
        "runtime_verified",
        "result_provenance",
        "result_generation_sequence",
        "result_scenario_sha256",
    }
)


def behavioral_scenario_sha256(scenario: dict[str, Any]) -> str:
    """Return the identity of a generated scenario contract.

    Outcome fields are deliberately excluded.  This lets the event log bind a
    human result to the exact generated scenario while keeping the result itself
    out of the identity that is being verified.
    """

    contract = {
        str(key): value
        for key, value in scenario.items()
        if str(key) not in _SCENARIO_OUTCOME_FIELDS
    }
    encoded = json.dumps(
        contract,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def generate_behavioral_scenarios(
    *,
    task: str,
    understanding: dict[str, Any] | None = None,
    impact_report: dict[str, Any] | None = None,
    configured: Iterable[str] = (),
    required_behaviors: Iterable[str] = (),
    preserved_invariants: Iterable[str] = (),
    temporary_tests: Iterable[TemporaryVerificationTest] = (),
    max_scenarios: int = MAX_BEHAVIORAL_SCENARIOS,
) -> list[dict[str, Any]]:
    """Create executable/manual acceptance scenarios from the discovered graph."""
    understanding = understanding or {}
    impact_report = impact_report or {}
    scenarios: list[dict[str, Any]] = []
    generation_limit = _bounded_limit(
        max_scenarios,
        default=MAX_BEHAVIORAL_SCENARIOS,
        maximum=MAX_BEHAVIORAL_SCENARIOS,
    )
    if generation_limit < 1:
        raise ValueError("max_scenarios must be at least 1")

    def bounded_input(values: Iterable[Any]) -> tuple[list[Any], bool]:
        """Read at most one item past the protocol bound from an input iterable."""

        items: list[Any] = []
        iterator = iter(values)
        for _ in range(generation_limit + 1):
            try:
                items.append(next(iterator))
            except StopIteration:
                return items, False
        return items[:generation_limit], True

    required_values, required_overflow = bounded_input(required_behaviors)
    invariant_values, invariant_overflow = bounded_input(preserved_invariants)
    configured_values, configured_overflow = bounded_input(configured)
    temporary_tests, temporary_overflow = bounded_input(temporary_tests)
    generation_truncated = any(
        (required_overflow, invariant_overflow, configured_overflow, temporary_overflow)
    )

    def add_scenario(scenario: dict[str, Any]) -> None:
        """Append one contract item without allowing an unbounded list."""

        nonlocal generation_truncated
        if len(scenarios) >= generation_limit:
            generation_truncated = True
            return
        scenarios.append(scenario)

    contract_anchors = _contract_anchors(understanding, impact_report)
    temporarily_covered = {
        covered
        for temporary_test in temporary_tests
        for covered in temporary_test.covers
    }
    for behavior in required_values:
        behavior = str(behavior).strip()
        if behavior and behavior not in temporarily_covered:
            scenario = {
                "id": f"S{len(scenarios)+1}",
                "kind": "requirement",
                "scenario": (
                    "Exercise the changed behavior and confirm this required outcome: "
                    + behavior
                ),
                "covers": [behavior],
                "expected_outcome": behavior,
                "automatable": False,
            }
            if contract_anchors:
                scenario["anchors"] = contract_anchors
            add_scenario(scenario)
    for invariant in invariant_values:
        invariant = str(invariant).strip()
        if invariant and invariant not in temporarily_covered:
            scenario = {
                "id": f"S{len(scenarios)+1}",
                "kind": "invariant",
                "scenario": "Exercise the changed behavior and verify this invariant remains true: "
                + invariant,
                "covers": [invariant],
                "expected_outcome": invariant,
                "automatable": False,
            }
            if contract_anchors:
                scenario["anchors"] = contract_anchors
            add_scenario(scenario)
    for index, text in enumerate(configured_values, 1):
        text = str(text).strip()
        if text:
            scenario = {
                "id": f"S{len(scenarios)+1}",
                "kind": "configured",
                "scenario": text,
                "covers": [text],
                "expected_outcome": text,
                "automatable": False,
            }
            if contract_anchors:
                scenario["anchors"] = contract_anchors
            add_scenario(scenario)
    for temporary_test in temporary_tests:
        add_scenario(
            {
                "id": f"S{len(scenarios)+1}",
                "kind": (
                    "temporary_api_test"
                    if temporary_test.kind == "api"
                    else "temporary_test"
                ),
                "scenario": (
                    f"Run temporary verification test {temporary_test.name}: "
                    + "; ".join(temporary_test.covers)
                ),
                "temporary_test_name": temporary_test.name,
                "covers": list(temporary_test.covers),
                "expected_outcome": "; ".join(temporary_test.covers),
                "automatable": True,
            }
        )
    forward_edges = _scenario_flow_edges(understanding)
    chains = _forward_paths(forward_edges, understanding.get("entry_points", []))
    for chain_edges in chains:
        chain = [_flow_source(chain_edges[0])] + [
            _flow_destination(edge) for edge in chain_edges
        ]
        add_scenario(
            {
                "id": f"S{len(scenarios)+1}",
                "kind": "execution_path",
                "scenario": (
                    "Exercise the indexed forward-path candidate "
                    + " -> ".join(chain)
                    + " and verify each transition and final user-visible result."
                ),
                "relationship_chain": chain_edges,
                "evidence": chain_edges,
                "expected_outcome": "Every indexed transition and the final user-visible result remain correct.",
                "automatable": False,
            }
        )
    # The Understanding Artifact is the contract shared by planning,
    # verification, and acceptance.  Re-deriving cross-layer paths from a
    # possibly reduced input graph here can silently drop candidates that were
    # already discovered and persisted (for example an imported artifact that
    # intentionally contains only ``cross_layer_paths``).  Reuse the persisted
    # candidates when present; the artifact audit has already checked their
    # continuity and deterministic verification targets.  Older artifacts that
    # do not carry the field retain the bounded derivation fallback.
    cross_layer_candidates = _bounded_persisted_cross_layer_candidates(
        understanding,
        max_paths=MAX_CROSS_LAYER_PATHS,
    )
    for cross_layer in cross_layer_candidates:
        raw_chain = cross_layer.get("relationship_chain")
        chain_edges = (
            raw_chain[:MAX_CROSS_LAYER_CHAIN_LENGTH]
            if isinstance(raw_chain, list)
            else []
        )
        chain = (
            [_flow_source(chain_edges[0])]
            + [_flow_destination(edge) for edge in chain_edges]
            if chain_edges and all(isinstance(edge, dict) for edge in chain_edges)
            else ["<unresolved candidate>"]
        )
        add_scenario(
            {
                "id": f"S{len(scenarios)+1}",
                "kind": "cross_layer_execution",
                "scenario": (
                    "Exercise the static cross-layer candidate "
                    + " -> ".join(chain)
                    + " and verify every declared layer transition and final observable result."
                ),
                **cross_layer,
                # Keep oversized imported candidates bounded during replay.
                # The marker is audited below so truncation cannot be mistaken
                # for a complete executable contract.
                "relationship_chain": chain_edges,
                "evidence": chain_edges,
                "expected_outcome": (
                    "Each indexed cross-layer transition is confirmed at runtime, "
                    "and the final user-visible result and side effects are correct."
                ),
                "automatable": False,
            }
        )
    for behavioral_flow in build_behavioral_flows(understanding):
        observation_route = _path_route(behavioral_flow["observation_path"])
        resource = behavioral_flow["shared_resource"]
        route_text = f" through {observation_route}" if observation_route else ""
        add_scenario(
            {
                "id": f"S{len(scenarios)+1}",
                "kind": "behavioral_readback",
                "scenario": (
                    "Perform the indexed action path, then execute the indexed readback path"
                    + route_text
                    + f" and confirm resource {resource} exposes the resulting user-visible state."
                ),
                **behavioral_flow,
                "evidence": [
                    *behavioral_flow["action_path"]["relationship_chain"],
                    *behavioral_flow["observation_path"]["relationship_chain"],
                ],
                "anchors": _flow_anchors(behavioral_flow),
                "expected_outcome": (
                    f"The readback{route_text} observes the state written for {resource}, "
                    "with no stale cache or alternate-path result."
                ),
                "automatable": False,
            }
        )
    paths = list(understanding.get("api_paths", []))
    if isinstance(paths, dict):
        paths = [paths]
    for item in paths[:8]:
        route = _api_route(item)
        if route:
            add_scenario(
                {
                    "id": f"S{len(scenarios)+1}",
                    "kind": "api",
                    "scenario": f"Call endpoint {route} and verify the response and persisted side effects.",
                    "route": route,
                    "expected_outcome": "The response and persisted side effects match the declared API contract.",
                    "automatable": False,
                }
            )
    for edge in list(understanding.get("async_paths", []))[:6]:
        text = _edge_description(edge)
        add_scenario(
            {
                "id": f"S{len(scenarios)+1}",
                "kind": "event",
                "scenario": f"Trigger the event path ({text}) and verify the consumer reaches the expected state.",
                "evidence": edge if isinstance(edge, dict) else None,
                "expected_outcome": "The indexed consumer reaches its expected state.",
                "automatable": False,
            }
        )
    for edge in list(understanding.get("external_effects", []))[:6]:
        if not isinstance(edge, dict):
            continue
        edge_type = str(edge.get("edge_type", ""))
        if edge_type not in {
            "READS_DB", "WRITES_DB", "READS_CACHE", "WRITES_CACHE",
            "INVALIDATES_CACHE", "USES_CONFIG",
        }:
            continue
        text = _edge_description(edge)
        add_scenario(
            {
                "id": f"S{len(scenarios)+1}",
                "kind": "side_effect",
                "scenario": f"Exercise the requested behavior and verify side effect {text} remains correct.",
                "evidence": edge,
                "expected_outcome": f"The indexed side effect remains correct: {text}.",
                "automatable": False,
            }
        )
    covered_relationships = scenario_relationship_identities(scenarios)
    for edge in _relationship_edges(understanding.get("critical_relationships", [])):
        identity = _relationship_identity(edge)
        if identity is None or identity in covered_relationships:
            continue
        text = _edge_description(edge)
        add_scenario(
            {
                "id": f"S{len(scenarios)+1}",
                "kind": "execution_path",
                "scenario": (
                    "Exercise the verified critical relationship ("
                    + text
                    + ") and confirm its downstream behavior and observable result."
                ),
                "relationship_chain": [edge],
                "evidence": [edge],
                "critical_relationship": True,
                "expected_outcome": (
                    "The critical indexed transition and its observable behavior remain correct."
                ),
                "automatable": False,
            }
        )
        covered_relationships.add(identity)
    for path, roles in _affected_test_roles(impact_report):
        role_text = ", ".join(roles)
        scenario = {
            "id": f"S{len(scenarios)+1}",
            "kind": "test",
            "scenario": (
                f"Run the {role_text} affected test path in {path} and confirm "
                "the regression remains fixed."
            ),
            "path": path,
            "test_roles": list(roles),
            "expected_outcome": (
                "The selected affected test passes and the regression remains fixed "
                f"for its {role_text} coverage."
            ),
            "automatable": True,
        }
        # Preserve the exact graph edge (or explicit stem fallback) that
        # caused selection.  This lets an independent reviewer distinguish a
        # relationship-driven test from a conventional filename fallback.
        evidence = impact_report.get("test_selection_evidence", {})
        if isinstance(evidence, dict):
            selected = evidence.get(path)
            if isinstance(selected, list) and selected:
                scenario["selection_evidence"] = deepcopy(selected)
        add_scenario(scenario)
    # Keep unresolved dynamic event targets visible without treating them as
    # executable relationship edges. They are blocking investigation items.
    for endpoint in _unresolved_endpoints(understanding, impact_report):
        description = _unresolved_endpoint_description(endpoint)
        boundary_kind = "state" if str(endpoint.get("edge_type", "")).upper() == "UNRESOLVED_STATE" else "event"
        add_scenario(
            {
                "id": f"S{len(scenarios)+1}",
                "kind": "unresolved_boundary",
                "scenario": (
                    f"Resolve the unresolved {boundary_kind} boundary "
                    + description
                    + " before relying on the indexed behavior path."
                ),
                "evidence": [endpoint],
                "expected_outcome": (
                    f"The {boundary_kind} target is explicitly identified and the affected "
                    "behavior can be verified end to end."
                ),
                "blocking": True,
                "automatable": False,
            }
        )
    if generation_truncated:
        # Keep a deterministic, auditable marker instead of silently dropping
        # required behaviors or graph paths after the bound.
        marker = {
            "id": f"S{generation_limit}",
            "kind": "scenario_generation_truncated",
            "scenario": (
                "Behavioral scenario generation exceeded the bounded contract limit; "
                "regenerate with a smaller change specification before verification."
            ),
            "expected_outcome": "All acceptance obligations are represented by bounded scenarios.",
            "blocking": True,
            "automatable": False,
            "generation_limit": generation_limit,
        }
        scenarios = scenarios[: max(0, generation_limit - 1)] + [marker]
    if not scenarios:
        add_scenario(
            {
                "id": "S1",
                "kind": "manual",
                "scenario": f"Reproduce the requested behavior for: {task}; verify the expected result and no unrelated changes.",
                "expected_outcome": "The requested result is observed without unrelated changes.",
                "automatable": False,
            }
        )
    return scenarios


def _affected_test_roles(
    impact_report: dict[str, Any],
) -> list[tuple[str, tuple[str, ...]]]:
    """Retain graph-derived test roles when tests become behavioral scenarios."""

    role_fields = (
        ("direct_tests", "direct"),
        ("path_tests", "path"),
        ("regression_tests", "regression"),
    )
    roles_by_path: dict[str, set[str]] = {}
    for field, role in role_fields:
        values = impact_report.get(field, [])
        if not isinstance(values, (list, tuple, set)):
            continue
        for value in values:
            path = str(value).replace("\\", "/").strip()
            if path:
                roles_by_path.setdefault(path, set()).add(role)
    raw_tests = impact_report.get("tests", [])
    if isinstance(raw_tests, (list, tuple, set)):
        for value in raw_tests:
            path = str(value).replace("\\", "/").strip()
            if path:
                # The aggregate list is a compatibility fallback. Preserve
                # explicit graph-derived roles when they are available.
                roles_by_path.setdefault(path, set())
                if not roles_by_path[path]:
                    roles_by_path[path].add("affected")
    ordered_roles = {"direct": 0, "path": 1, "regression": 2, "affected": 3}
    result: list[tuple[str, tuple[str, ...]]] = []
    for path in sorted(roles_by_path, key=str.casefold):
        roles = tuple(sorted(roles_by_path[path], key=lambda item: ordered_roles.get(item, 99)))
        result.append((path, roles))
    return result


def build_cross_layer_candidates(
    understanding: dict[str, Any], *, max_paths: int = 8
) -> list[dict[str, Any]]:
    """Expose bounded, deterministic cross-layer paths to every pipeline stage."""
    max_paths = _bounded_limit(max_paths, default=8, maximum=MAX_CROSS_LAYER_PATHS)
    if max_paths < 1:
        return []
    edges = _scenario_flow_edges(understanding)
    candidates: list[dict[str, Any]] = []
    search_limit = max(32, max_paths * 8)
    starts = _cross_layer_starts(edges, understanding.get("entry_points", []))
    for chain_edges in _forward_paths(
        edges, starts, max_paths=search_limit, prioritize_cross_layer=True
    ):
        metadata = _cross_layer_metadata(chain_edges)
        if metadata is None:
            continue
        candidates.append(
            {
                **metadata,
                "relationship_chain": chain_edges,
                "evidence": chain_edges,
                "static_candidate": True,
                "runtime_verified": False,
                "verification_target": cross_layer_verification_target(
                    {"relationship_chain": chain_edges}
                ),
            }
        )
    candidates.sort(key=_cross_layer_rank, reverse=True)
    return candidates[:max_paths]


def build_behavioral_flows(
    understanding: dict[str, Any], *, max_flows: int = 6
) -> list[dict[str, Any]]:
    """Pair an indexed mutation path with an indexed user-visible readback path."""
    max_flows = _bounded_limit(
        max_flows, default=MAX_BEHAVIORAL_FLOWS, maximum=MAX_BEHAVIORAL_FLOWS
    )
    if max_flows < 1:
        return []
    candidates = _bounded_persisted_cross_layer_candidates(
        understanding,
        max_paths=MAX_CROSS_LAYER_PATHS,
    )
    writes: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = []
    reads: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        chain = candidate.get("relationship_chain", [])
        if not isinstance(chain, list):
            continue
        for edge in chain[:MAX_CROSS_LAYER_CHAIN_LENGTH]:
            if not isinstance(edge, dict):
                continue
            edge_type = str(edge.get("edge_type", "")).upper()
            resource = _normalized_effect_resource(_flow_destination(edge))
            domain = _effect_domain(edge_type)
            if not resource or not domain:
                continue
            record = (domain, resource, candidate, edge)
            if edge_type in _MUTATION_EFFECT_TYPES:
                writes.append(record)
            elif edge_type in _READBACK_EFFECT_TYPES:
                reads.append(record)
    flows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, tuple[Any, ...], tuple[Any, ...]]] = set()
    for write_domain, resource, action_path, write_edge in writes:
        for read_domain, read_resource, observation_path, read_edge in reads:
            if write_domain != read_domain or resource != read_resource:
                continue
            action_identity = _chain_identity(action_path.get("relationship_chain", []))
            observation_identity = _chain_identity(
                observation_path.get("relationship_chain", [])
            )
            if action_identity == observation_identity:
                continue
            key = (write_domain, resource, action_identity, observation_identity)
            if key in seen:
                continue
            seen.add(key)
            flow = {
                    "flow_kind": "write_then_readback",
                    "effect_domain": write_domain,
                    "shared_resource": _flow_destination(write_edge),
                    "action_effect": write_edge,
                    "readback_effect": read_edge,
                    "action_path": action_path,
                    "observation_path": observation_path,
                    "static_candidate": True,
                    "runtime_verified": False,
                    "verification_requirement": "end_to_end_runtime_verification_required",
                }
            flow["verification_target"] = behavioral_readback_verification_target(flow)
            flows.append(flow)
    flows.sort(key=_behavioral_flow_rank, reverse=True)
    # Several handlers/initializers can touch one resource. Cover each
    # resource before spending the bounded budget on more paths to the same
    # resource, while keeping backend workflows ahead of local frontend state.
    selected: list[dict[str, Any]] = []
    for cross_boundary in (True, False):
        tier = [flow for flow in flows
                if bool(_behavioral_flow_rank(flow)[0]) == cross_boundary]
        represented: set[tuple[str, str]] = set()
        deferred = []
        for flow in tier:
            resource_key = (
                str(flow.get("effect_domain", "")),
                _normalized_effect_resource(str(flow.get("shared_resource", ""))),
            )
            if resource_key in represented:
                deferred.append(flow)
            else:
                selected.append(flow)
                represented.add(resource_key)
        selected.extend(deferred)
    return selected[:max_flows]


def _bounded_limit(value: Any, *, default: int, maximum: int) -> int:
    """Normalize an internal enumeration limit without accepting unbounded input."""

    if isinstance(value, bool):
        return default
    try:
        normalized = int(value)
    except (TypeError, ValueError):
        return default
    if normalized < 0:
        return normalized
    return min(normalized, maximum)


def _bounded_persisted_cross_layer_candidates(
    understanding: dict[str, Any], *, max_paths: int
) -> list[dict[str, Any]]:
    """Read persisted candidates with a hard replay bound.

    A candidate whose chain exceeds the bound is retained in truncated form
    and marked so the scenario/artifact audit can fail closed.  This preserves
    the useful prefix for diagnostics while preventing a malformed artifact
    from driving unbounded hashing, path pairing, or scenario generation.
    """

    raw_candidates = understanding.get("cross_layer_paths")
    if not isinstance(raw_candidates, list) or not raw_candidates:
        return build_cross_layer_candidates(understanding, max_paths=max_paths)
    bounded: list[dict[str, Any]] = []
    for raw in raw_candidates[:max_paths]:
        if not isinstance(raw, dict):
            continue
        candidate = dict(raw)
        chain = raw.get("relationship_chain")
        if isinstance(chain, list) and len(chain) > MAX_CROSS_LAYER_CHAIN_LENGTH:
            candidate["relationship_chain"] = chain[:MAX_CROSS_LAYER_CHAIN_LENGTH]
            candidate["evidence"] = candidate["relationship_chain"]
            candidate["candidate_truncated"] = True
        bounded.append(candidate)
    return bounded


def audit_behavioral_scenarios(
    scenarios: Iterable[dict[str, Any]],
    *,
    required_behaviors: Iterable[str] = (),
    preserved_invariants: Iterable[str] = (),
    verification_scenarios: Iterable[str] = (),
    require_grounded_contract: bool = False,
    understanding: dict[str, Any] | None = None,
    impact_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Audit scenario structure, grounding, and explicit contract coverage."""
    blockers: list[str] = []
    warnings: list[str] = []
    normalized: list[dict[str, Any]] = []
    scenario_overflow = False
    for item in scenarios:
        if len(normalized) >= MAX_BEHAVIORAL_SCENARIOS:
            scenario_overflow = True
            break
        normalized.append(item)
    if scenario_overflow:
        blockers.append(
            "behavioral scenario list exceeds the bounded limit "
            f"({MAX_BEHAVIORAL_SCENARIOS})"
        )
    ids: set[str] = set()
    covered: set[str] = set()
    grounded_covered: set[str] = set()
    repository_anchors = _repository_anchors(understanding, impact_report)
    if isinstance(understanding, dict):
        persisted_candidates = understanding.get("cross_layer_paths")
        if isinstance(persisted_candidates, list) and len(persisted_candidates) > MAX_CROSS_LAYER_PATHS:
            blockers.append(
                "understanding.cross_layer_paths exceeds the bounded replay limit "
                f"({MAX_CROSS_LAYER_PATHS})"
            )
        persisted_flows = understanding.get("behavioral_flows")
        if isinstance(persisted_flows, list) and len(persisted_flows) > MAX_BEHAVIORAL_FLOWS:
            blockers.append(
                "understanding.behavioral_flows exceeds the bounded replay limit "
                f"({MAX_BEHAVIORAL_FLOWS})"
            )
    critical_relationships = {
        identity
        for edge in _relationship_edges(
            (understanding or {}).get("critical_relationships", [])
        )
        if (identity := _relationship_identity(edge)) is not None
    }
    affected_test_roles = dict(_affected_test_roles(impact_report or {}))
    scenario_test_paths: set[str] = set()
    known_kinds = {
        "api", "behavioral_readback", "configured", "cross_layer_execution", "event", "execution_path", "invariant", "manual", "requirement",
        "scenario_generation_truncated", "side_effect", "temporary_api_test", "temporary_test", "test", "unresolved_boundary",
    }
    grounded_kinds = {
        "api", "behavioral_readback", "cross_layer_execution", "event", "execution_path", "side_effect", "temporary_api_test",
        "temporary_test", "test",
    }
    for index, scenario in enumerate(normalized, 1):
        label = f"scenario[{index}]"
        if not isinstance(scenario, dict):
            blockers.append(f"{label} must be an object")
            continue
        scenario_id = str(scenario.get("id", "")).strip()
        if not re.fullmatch(r"S[1-9][0-9]*", scenario_id):
            blockers.append(f"{label} needs an id like S1")
        elif scenario_id in ids:
            blockers.append(f"duplicate scenario id: {scenario_id}")
        else:
            ids.add(scenario_id)
        kind = str(scenario.get("kind", "")).strip().lower()
        if kind == "scenario_generation_truncated":
            blockers.append(
                f"{scenario_id or label} records bounded scenario-generation overflow"
            )
            continue
        if kind == "test":
            scenario_test_paths.add(
                str(scenario.get("path", "")).replace("\\", "/").strip()
            )
        if kind not in known_kinds:
            blockers.append(f"{scenario_id or label} has unsupported kind: {kind or '<empty>'}")
        if kind == "test" and "test_roles" in scenario:
            raw_roles = scenario.get("test_roles")
            valid_roles = {"direct", "path", "regression", "affected"}
            if (
                not isinstance(raw_roles, list)
                or not raw_roles
                or any(str(item).strip() not in valid_roles for item in raw_roles)
                or len({str(item).strip() for item in raw_roles}) != len(raw_roles)
            ):
                blockers.append(
                    f"{scenario_id or label}.test_roles must be a unique non-empty role array"
                )
            elif isinstance(impact_report, dict) and impact_report:
                expected_roles = affected_test_roles.get(
                    str(scenario.get("path", "")).replace("\\", "/").strip()
                )
                actual_roles = tuple(str(item).strip() for item in raw_roles)
                if expected_roles is None:
                    blockers.append(
                        f"{scenario_id or label}.test_roles path is not in the affected-test graph"
                    )
                elif actual_roles != expected_roles:
                    blockers.append(
                        f"{scenario_id or label}.test_roles do not match the affected-test graph"
                    )
        if kind == "test" and isinstance(impact_report, dict) and impact_report:
            # A generated affected-test scenario may carry the exact graph
            # edge (or explicit path fallback) that selected it.  When the
            # impact report has this provenance, require the scenario to
            # preserve it; otherwise a model could silently replace a graph
            # selection with a plausible-looking filename explanation.
            path_value = str(scenario.get("path", "")).replace("\\", "/").strip()
            evidence_map = impact_report.get("test_selection_evidence")
            if isinstance(evidence_map, dict) and path_value in evidence_map:
                expected_evidence = evidence_map.get(path_value)
                actual_evidence = scenario.get("selection_evidence")
                if (
                    not isinstance(expected_evidence, list)
                    or not expected_evidence
                    or not all(isinstance(item, dict) for item in expected_evidence)
                ):
                    blockers.append(
                        f"{scenario_id or label} has malformed affected-test evidence"
                    )
                elif not isinstance(actual_evidence, list) or not actual_evidence:
                    blockers.append(
                        f"{scenario_id or label} omitted affected-test selection evidence"
                    )
                elif actual_evidence != expected_evidence:
                    blockers.append(
                        f"{scenario_id or label}.selection_evidence does not match the affected-test graph"
                    )
        if kind == "unresolved_boundary":
            evidence = scenario.get("evidence")
            expected_boundary_label = "UNRESOLVED_EVENT"
            if isinstance(evidence, list) and any(
                isinstance(item, dict) and str(item.get("edge_type", "")).strip().upper() == "UNRESOLVED_STATE"
                for item in evidence
            ):
                expected_boundary_label = "UNRESOLVED_STATE"
            if (
                scenario.get("blocking") is not True
                or not isinstance(evidence, list)
                or not any(
                    isinstance(item, dict)
                    and str(item.get("endpoint", "")).strip()
                    and str(item.get("edge_type", "")).strip().upper()
                    in {"UNRESOLVED_EVENT", "UNRESOLVED_STATE"}
                    for item in evidence
                )
            ):
                blockers.append(
                    f"{scenario_id or label} unresolved boundary lacks a structured {expected_boundary_label} evidence record"
                )
            blockers.append(
                f"{scenario_id or label} is blocked by an unresolved "
                + ("event boundary" if expected_boundary_label == "UNRESOLVED_EVENT" else "state boundary")
            )
        text = str(scenario.get("scenario", "")).strip()
        if not text:
            blockers.append(f"{scenario_id or label} has no executable scenario text")
        elif _is_placeholder_scenario(text):
            blockers.append(f"{scenario_id or label} is too vague to verify: {text}")
        expected = str(scenario.get("expected_outcome", "")).strip()
        if not expected and not _contains_observable_oracle(text):
            warnings.append(
                f"{scenario_id or label} does not state an observable expected outcome"
            )
        item_coverage = scenario.get("covers", [])
        if isinstance(item_coverage, list):
            normalized_coverage = {
                str(item).strip() for item in item_coverage if str(item).strip()
            }
            covered.update(normalized_coverage)
            if _has_scenario_anchor(scenario, kind):
                grounded_covered.update(normalized_coverage)
        elif "covers" in scenario:
            blockers.append(f"{scenario_id or label}.covers must be an array")
        if kind in grounded_kinds and not _has_scenario_anchor(scenario, kind):
            blockers.append(f"{scenario_id or label} has no repository or verification anchor")
        if kind == "cross_layer_execution":
            _audit_cross_layer_scenario(scenario, label, blockers, warnings)
        if kind == "behavioral_readback":
            _audit_behavioral_readback(scenario, label, blockers)
        if require_grounded_contract:
            unresolved_anchors = _unresolved_scenario_anchors(
                scenario, repository_anchors
            )
            if unresolved_anchors:
                blockers.append(
                    f"{scenario_id or label} has unresolved repository anchors: "
                    + ", ".join(unresolved_anchors)
                )
        if scenario.get("automatable") is True and kind not in {
            "temporary_api_test", "temporary_test", "test",
        }:
            blockers.append(
                f"{scenario_id or label} claims automation without an executable test binding"
            )

    def bounded_contract(values: Iterable[str]) -> tuple[list[str], bool]:
        items: list[str] = []
        iterator = iter(values)
        for _ in range(MAX_BEHAVIORAL_SCENARIOS + 1):
            try:
                items.append(str(next(iterator)).strip())
            except StopIteration:
                return items, False
        return items[:MAX_BEHAVIORAL_SCENARIOS], True

    bounded_required, required_overflow = bounded_contract(required_behaviors)
    bounded_invariants, invariant_overflow = bounded_contract(preserved_invariants)
    bounded_verification, verification_overflow = bounded_contract(verification_scenarios)
    if any((required_overflow, invariant_overflow, verification_overflow)):
        blockers.append(
            "behavioral contract inputs exceed the bounded scenario limit "
            f"({MAX_BEHAVIORAL_SCENARIOS})"
        )
    contract = {
        item
        for item in (*bounded_required, *bounded_invariants, *bounded_verification)
        if item
    }
    missing_contract = sorted(contract - covered)
    for item in missing_contract:
        blockers.append("no behavioral scenario covers contract item: " + item)
    ungrounded_contract = sorted((contract & covered) - grounded_covered)
    if require_grounded_contract:
        for item in ungrounded_contract:
            blockers.append(
                "contract item is covered only by scenarios without a repository or verification anchor: "
                + item
            )
    elif ungrounded_contract:
        warnings.extend(
            "contract item lacks a repository or verification anchor: " + item
            for item in ungrounded_contract
        )
    covered_relationships = scenario_relationship_identities(normalized)
    missing_affected_tests = sorted(set(affected_test_roles) - scenario_test_paths)
    for test_path in missing_affected_tests:
        blockers.append("no behavioral scenario covers affected test: " + test_path)
    missing_critical = sorted(critical_relationships - covered_relationships)
    covered_critical = sorted(critical_relationships & covered_relationships)
    critical_records = [
        {"src_symbol": source, "dst_symbol": destination, "edge_type": edge_type}
        for source, destination, edge_type in sorted(critical_relationships)
    ]
    covered_critical_records = [
        {"src_symbol": source, "dst_symbol": destination, "edge_type": edge_type}
        for source, destination, edge_type in covered_critical
    ]
    missing_critical_records = [
        {"src_symbol": source, "dst_symbol": destination, "edge_type": edge_type}
        for source, destination, edge_type in missing_critical
    ]
    for source, destination, edge_type in missing_critical:
        blockers.append(
            "no behavioral scenario covers critical relationship: "
            f"{source} -[{edge_type}]-> {destination}"
        )
    score = max(0, 100 - 20 * len(blockers) - 5 * len(warnings))
    return {
        "protocol": BEHAVIORAL_SCENARIO_AUDIT_PROTOCOL,
        "passed": not blockers,
        "score": score,
        "scenario_count": len(normalized),
        "contract_items": sorted(contract),
        "covered_contract_items": sorted(contract & covered),
        "grounded_contract_items": sorted(contract & grounded_covered),
        "ungrounded_contract_items": ungrounded_contract,
        "grounded_contract_required": require_grounded_contract,
        "missing_contract_items": missing_contract,
        "critical_relationship_count": len(critical_relationships),
        "covered_critical_relationship_count": len(covered_critical),
        "critical_relationships": critical_records,
        "covered_critical_relationships": covered_critical_records,
        "missing_critical_relationships": missing_critical_records,
        "affected_test_count": len(affected_test_roles),
        "covered_affected_test_count": len(set(affected_test_roles) & scenario_test_paths),
        "missing_affected_tests": missing_affected_tests,
        "unresolved_boundary_count": sum(
            1
            for scenario in normalized
            if isinstance(scenario, dict)
            and str(scenario.get("kind", "")).strip().casefold()
            == "unresolved_boundary"
        ),
        "blockers": blockers,
        "warnings": warnings,
    }


def _has_scenario_anchor(scenario: dict[str, Any], kind: str) -> bool:
    if kind in {"temporary_api_test", "temporary_test"}:
        return bool(str(scenario.get("temporary_test_name", "")).strip())
    if kind == "test":
        return bool(str(scenario.get("path", "")).strip())
    if kind == "api":
        return bool(str(scenario.get("route", "")).strip())
    return bool(
        scenario.get("evidence")
        or scenario.get("relationship_chain")
        or scenario.get("anchors")
    )


_CROSS_LAYER_NAMES = (
    "frontend",
    "api_client",
    "route",
    "controller",
    "service",
    "database",
    "cache",
    "event",
    "state",
)

_MUTATION_EFFECT_TYPES = {
    "INVALIDATES_CACHE",
    "WRITES_CACHE",
    "WRITES_DB",
    "WRITES_STATE",
}
_READBACK_EFFECT_TYPES = {"READS_CACHE", "READS_DB", "READS_STATE"}


def _cross_layer_metadata(chain_edges: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Classify an indexed chain without inventing missing runtime facts."""
    if not chain_edges:
        return None
    nodes = [_flow_source(chain_edges[0])] + [_flow_destination(edge) for edge in chain_edges]
    layers = [_classify_flow_layer(node, chain_edges, index) for index, node in enumerate(nodes)]
    present = [layer for layer in layers if layer != "unknown"]
    frontend_state = (
        layers[0] == "frontend"
        and layers[-1] == "state"
        and all(layer in {"frontend", "state", "event"} for layer in layers)
        and any(
            str(edge.get("file_path", "")).casefold().endswith(".vue")
            for edge in chain_edges
        )
        and any(str(edge.get("edge_type", "")) in {"READS_STATE", "WRITES_STATE"}
                for edge in chain_edges)
    )
    # Require a meaningful cross-boundary chain. A single backend call is an
    # ordinary execution path, not evidence of a frontend-to-backend workflow.
    if len(set(present)) < 2:
        return None
    if not any(layer in {"frontend", "api_client"} for layer in layers):
        return None
    if not frontend_state and not any(layer in {"route", "controller", "service", "database", "cache", "event"} for layer in layers):
        return None
    relationship_chain = [
        {
            "src_symbol": _flow_source(edge),
            "dst_symbol": _flow_destination(edge),
            "edge_type": str(edge.get("edge_type", "")),
        }
        for edge in chain_edges
    ]
    anchors = [
        {"kind": "symbol", "value": node}
        for node in nodes
        if node
    ]
    transitions = [
        f"{layers[index]}->{layers[index + 1]}"
        for index in range(len(layers) - 1)
        if layers[index] != "unknown" and layers[index + 1] != "unknown"
    ]
    missing_layers = [] if frontend_state else _missing_cross_layer_requirements(layers)
    complete = not missing_layers and all(layer != "unknown" for layer in layers)
    return {
        "chain_kind": (
            "frontend_state" if frontend_state
            else "frontend_to_backend" if layers[0] in {"frontend", "api_client"}
            else "cross_layer"
        ),
        "layers": layers,
        "completeness": "complete" if complete else "partial",
        "missing_layers": missing_layers,
        "verification_requirement": (
            "runtime_verification_required" if complete else "needs_manual_verification"
        ),
        "evidence": relationship_chain,
        "anchors": anchors,
        "transitions": transitions,
    }


def _cross_layer_starts(
    edges: list[dict[str, Any]], entry_points: Any
) -> list[dict[str, str]]:
    values: list[str] = []
    if isinstance(entry_points, list):
        for item in entry_points:
            value = (
                str(item.get("qualified_name", "")).strip()
                if isinstance(item, dict)
                else str(item).strip()
            )
            # Cross-layer candidates must begin at a user/API boundary. A
            # backend or configuration entry point can still have ordinary
            # execution paths, but allowing it here lets token names such as
            # ``_default_api_key_env`` masquerade as an API client and join
            # unrelated exception/benchmark branches.
            if value and _classify_flow_layer(value, edges, 0) in {
                "frontend",
                "api_client",
            }:
                values.append(value)
    for edge in edges:
        source = _flow_source(edge)
        edge_type = str(edge.get("edge_type", "")).upper()
        if _classify_flow_layer(source, edges, 0) == "frontend" or (
            edge_type == "API_CALLS"
            and _classify_flow_layer(source, edges, 0) == "api_client"
        ):
            values.append(source)
    return [
        {"qualified_name": value}
        for value in dict.fromkeys(values)
    ]


def _effect_domain(edge_type: str) -> str:
    if edge_type in {"READS_DB", "WRITES_DB"}:
        return "database"
    if edge_type in {"READS_CACHE", "WRITES_CACHE", "INVALIDATES_CACHE"}:
        return "cache"
    if edge_type in {"READS_STATE", "WRITES_STATE"}:
        return "state"
    return ""


def _normalized_effect_resource(value: str) -> str:
    return str(value).strip().strip("'\"").casefold()


def _path_route(candidate: dict[str, Any]) -> str:
    for edge in candidate.get("relationship_chain", []):
        if not isinstance(edge, dict):
            continue
        route = _api_route(edge)
        if route:
            return route
    return ""


def _flow_anchors(flow: dict[str, Any]) -> list[dict[str, str]]:
    values: list[str] = []
    for path_name in ("action_path", "observation_path"):
        path = flow.get(path_name, {})
        if not isinstance(path, dict):
            continue
        for edge in path.get("relationship_chain", []):
            if not isinstance(edge, dict):
                continue
            values.extend((_flow_source(edge), _flow_destination(edge)))
    return [
        {"kind": "symbol", "value": value}
        for value in dict.fromkeys(item for item in values if item)
    ]


def _behavioral_flow_rank(flow: dict[str, Any]) -> tuple[int, int, int, int, int]:
    action = flow.get("action_path", {})
    observation = flow.get("observation_path", {})
    return (
        int(action.get("chain_kind") != "frontend_state" or observation.get("chain_kind") != "frontend_state"),
        int(action.get("completeness") == "complete")
        + int(observation.get("completeness") == "complete"),
        int(bool(_path_route(observation))),
        # A read inside count++ precedes its write; it is not a page readback.
        # Prefer the actual template consumer when the candidate budget binds.
        int(
            str(flow.get("readback_effect", {}).get("provenance", "")).endswith(":template-state")
            or any(
                str(edge.get("provenance", "")).endswith(":template-computed-execution")
                for edge in observation.get("relationship_chain", [])
                if isinstance(edge, dict)
            )
        ),
        len(action.get("relationship_chain", []))
        + len(observation.get("relationship_chain", [])),
    )


def _classify_flow_layer(node: str, edges: list[dict[str, Any]], index: int) -> str:
    value = str(node).strip()
    lowered = value.casefold()
    edge_types = {
        str(edge.get("edge_type", "")).upper()
        for edge in edges
        if _flow_source(edge) == value or _flow_destination(edge) == value
    }
    # Test names commonly describe the layer they exercise, and private
    # helpers commonly describe the value they return.  Neither is evidence
    # that the symbol itself belongs to that layer.  Explicit indexed
    # relationships below remain authoritative for these symbols.
    lexical_classification_allowed = not (
        _looks_like_test_symbol(value) or _looks_like_private_helper(value)
    )
    # A Vue component does not need "view" or "component" in its symbol
    # name. The indexed source file proves the frontend boundary; the state
    # destination itself is not a frontend symbol merely because its edge
    # occurs in that file.
    if any(
        str(edge.get("src_symbol", "")) == value
        and _flow_source(edge) == value
        and str(edge.get("file_path", "")).casefold().endswith(".vue")
        for edge in edges
    ):
        return "frontend"
    # Qualified state definitions can contain their composable's useFoo name.
    # An explicit state destination is stronger evidence than that spelling.
    if any(
        _flow_destination(edge) == value
        and str(edge.get("edge_type", "")).upper() in {"READS_STATE", "WRITES_STATE"}
        for edge in edges
    ):
        return "state"
    if lexical_classification_allowed and (
        re.search(
            r"(^|[./:_-])(vue|react|component|frontend|ui|view|page|widget)([./:_-]|$)",
            lowered,
        )
        or re.search(r"(^|[./:_-])use[A-Z]", value)
    ):
        return "frontend"
    if re.search(r"^(GET|POST|PUT|PATCH|DELETE)\s+", value, re.I) or re.search(r"(^|[./:_-])route([./:_-]|$)", lowered):
        return "route"
    if "API_CALLS" in edge_types or (
        lexical_classification_allowed
        and re.search(
            r"(^|[./:_-])(api|client|fetch|axios|http)([./:_-]|$)", lowered
        )
    ):
        return "api_client"
    if lexical_classification_allowed and re.search(
        r"(controller|handler|endpoint)", lowered
    ):
        return "controller"
    if lexical_classification_allowed and re.search(
        r"(service|usecase|use_case)", lowered
    ):
        return "service"
    if edge_types & {"READS_STATE", "WRITES_STATE"}:
        return "state"
    if edge_types & {"READS_DB", "WRITES_DB"} or (
        lexical_classification_allowed
        and any(
            token in lowered
            for token in (
                "database",
                "db.",
                "repo",
                "repository",
                "sql",
                "postgres",
                "mysql",
            )
        )
    ):
        return "database"
    if edge_types & {"READS_CACHE", "WRITES_CACHE", "INVALIDATES_CACHE"} or (
        lexical_classification_allowed
        and any(token in lowered for token in ("cache", "redis", "memcache"))
    ):
        return "cache"
    if edge_types & {
        "PUBLISHES",
        "CONSUMES",
        "ASYNC_CALLS",
        "HANDLES",
        "BINDS_EVENT",
        "RAISES",
    } or (
        lexical_classification_allowed
        and any(
            token in lowered
            for token in (
                "event",
                "consumer",
                "listener",
                "subscriber",
                "message",
                "async",
                "await",
                "promise",
            )
        )
    ):
        return "event"
    return "unknown"


def _looks_like_test_symbol(value: str) -> bool:
    normalized = value.replace("\\", "/")
    segments = [item for item in re.split(r"[./:]", normalized) if item]
    return any(
        segment.casefold() in {"test", "tests", "__tests__"}
        or segment.casefold().startswith("test_")
        or segment.casefold().endswith("_test")
        for segment in segments
    )


def _looks_like_private_helper(value: str) -> bool:
    leaf = re.split(r"[./:]", value)[-1]
    return leaf.startswith("_") and not leaf.startswith("__")


def _missing_cross_layer_requirements(layers: list[str]) -> list[str]:
    present = set(layers)
    missing: list[str] = []
    if "frontend" not in present:
        missing.append("frontend")
    if "api_client" not in present:
        missing.append("api_client")
    if "route" not in present:
        missing.append("route")
    if not present.intersection({"controller", "service"}):
        missing.append("backend_handler")
    if not present.intersection({"database", "cache", "event", "state"}):
        missing.append("terminal_effect")
    return missing


def _audit_cross_layer_scenario(
    scenario: dict[str, Any], label: str, blockers: list[str], warnings: list[str]
) -> None:
    chain_kind = str(scenario.get("chain_kind", "")).strip()
    layers = scenario.get("layers")
    completeness = str(scenario.get("completeness", "")).strip()
    missing_layers = scenario.get("missing_layers")
    verification_requirement = str(
        scenario.get("verification_requirement", "")
    ).strip()
    if not chain_kind:
        blockers.append(f"{label} cross-layer scenario has no chain_kind")
    if not isinstance(layers, list) or len(layers) < 2:
        blockers.append(f"{label} cross-layer scenario needs an ordered layers array")
    elif any(not str(layer).strip() for layer in layers):
        blockers.append(f"{label} cross-layer scenario contains an empty layer")
    if completeness not in {"complete", "partial"}:
        blockers.append(f"{label} cross-layer scenario has invalid completeness")
    if not isinstance(missing_layers, list):
        blockers.append(f"{label} cross-layer scenario needs a missing_layers array")
    elif completeness == "complete" and missing_layers:
        blockers.append(f"{label} complete cross-layer scenario still has missing layers")
    elif completeness == "partial" and not missing_layers:
        blockers.append(f"{label} partial cross-layer scenario must identify missing layers")
    expected_status = (
        "runtime_verification_required" if completeness == "complete" else "needs_manual_verification"
    )
    if verification_requirement != expected_status:
        blockers.append(
            f"{label} cross-layer scenario has inconsistent verification_requirement"
        )
    if scenario.get("static_candidate") is not True:
        blockers.append(f"{label} cross-layer scenario must be marked static_candidate")
    if scenario.get("runtime_verified") is not False:
        warnings.append(f"{label} cross-layer scenario must remain runtime-unverified until exercised")
    chain = scenario.get("relationship_chain")
    target_is_bounded = True
    if not isinstance(chain, list) or not chain:
        blockers.append(f"{label} cross-layer scenario has no relationship chain")
    else:
        if len(chain) > MAX_CROSS_LAYER_CHAIN_LENGTH:
            target_is_bounded = False
            blockers.append(
                f"{label} cross-layer relationship chain exceeds the bounded limit "
                f"({MAX_CROSS_LAYER_CHAIN_LENGTH})"
            )
        if scenario.get("candidate_truncated") is True:
            target_is_bounded = False
            blockers.append(
                f"{label} cross-layer candidate was truncated during replay"
            )
        if target_is_bounded:
            expected_target = cross_layer_verification_target(scenario)
            if scenario.get("verification_target") != expected_target:
                blockers.append(f"{label} cross-layer verification_target is missing or invalid")


def _audit_behavioral_readback(
    scenario: dict[str, Any], label: str, blockers: list[str]
) -> None:
    if scenario.get("flow_kind") != "write_then_readback":
        blockers.append(f"{label} behavioral readback has invalid flow_kind")
    if str(scenario.get("effect_domain", "")) not in {"database", "cache", "state"}:
        blockers.append(f"{label} behavioral readback has invalid effect_domain")
    if not str(scenario.get("shared_resource", "")).strip():
        blockers.append(f"{label} behavioral readback has no shared_resource")
    target_is_bounded = True
    for field in ("action_path", "observation_path"):
        path = scenario.get(field)
        chain = path.get("relationship_chain") if isinstance(path, dict) else None
        if not isinstance(path, dict) or not chain:
            target_is_bounded = False
            blockers.append(f"{label} behavioral readback needs {field}.relationship_chain")
        elif len(chain) > MAX_CROSS_LAYER_CHAIN_LENGTH:
            target_is_bounded = False
            blockers.append(
                f"{label} behavioral readback {field} exceeds the bounded chain limit "
                f"({MAX_CROSS_LAYER_CHAIN_LENGTH})"
            )
        elif path.get("candidate_truncated") is True:
            target_is_bounded = False
            blockers.append(
                f"{label} behavioral readback {field} was truncated during replay"
            )
    if scenario.get("static_candidate") is not True:
        blockers.append(f"{label} behavioral readback must be a static_candidate")
    if scenario.get("runtime_verified") is not False:
        blockers.append(f"{label} behavioral readback cannot claim runtime verification")
    if scenario.get("verification_requirement") != "end_to_end_runtime_verification_required":
        blockers.append(f"{label} behavioral readback has invalid verification_requirement")
    if target_is_bounded:
        expected_target = behavioral_readback_verification_target(scenario)
        if scenario.get("verification_target") != expected_target:
            blockers.append(f"{label} behavioral readback verification_target is missing or invalid")


def cross_layer_verification_target(candidate: dict[str, Any]) -> str:
    """Return the stable machine identity for one directed relationship chain."""
    payload = {"relationship_chain": _canonical_relationship_chain(candidate)}
    return "cross-layer:sha256:" + _verification_target_digest(payload)


def behavioral_readback_verification_target(flow: dict[str, Any]) -> str:
    """Bind a write/readback target to both paths and their shared effect."""
    action_path = flow.get("action_path", {})
    observation_path = flow.get("observation_path", {})
    payload = {
        "action_path": _canonical_relationship_chain(action_path),
        "effect_domain": str(flow.get("effect_domain", "")).strip().casefold(),
        "observation_path": _canonical_relationship_chain(observation_path),
        "shared_resource": _normalized_effect_resource(
            str(flow.get("shared_resource", ""))
        ),
    }
    return "behavioral-readback:sha256:" + _verification_target_digest(payload)


def _canonical_relationship_chain(candidate: Any) -> list[dict[str, str]]:
    chain = candidate.get("relationship_chain", []) if isinstance(candidate, dict) else []
    if not isinstance(chain, list):
        return []
    return [
        {
            "source": _flow_source(edge).strip(),
            "destination": _flow_destination(edge).strip(),
            "edge_type": str(edge.get("edge_type", "")).strip().upper(),
            "flow_direction": (
                "dst_to_src"
                if str(edge.get("flow_direction", "")).strip() == "dst_to_src"
                else "src_to_dst"
            ),
        }
        for edge in chain
        if isinstance(edge, dict)
    ]


def _verification_target_digest(payload: dict[str, Any]) -> str:
    canonical = json.dumps(
        payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _contract_anchors(
    understanding: dict[str, Any], impact_report: dict[str, Any]
) -> list[dict[str, str]]:
    """Return bounded repository anchors for declared behavioral contracts."""
    anchors: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(kind: str, value: Any) -> None:
        normalized = str(value).strip().replace("\\", "/")
        key = (kind, normalized)
        if normalized and key not in seen and len(anchors) < 12:
            seen.add(key)
            anchors.append({"kind": kind, "value": normalized})

    entry_points = understanding.get("entry_points", [])
    if isinstance(entry_points, list):
        for item in entry_points:
            if isinstance(item, dict):
                add("symbol", item.get("qualified_name", ""))
            else:
                add("symbol", item)
    api_paths = understanding.get("api_paths", [])
    if isinstance(api_paths, list):
        for item in api_paths:
            add("route", _api_route(item))
    affected = understanding.get("affected_components", [])
    if isinstance(affected, list):
        for item in affected:
            if isinstance(item, dict):
                add("path", item.get("file_path", item.get("path", "")))
            else:
                add("path", item)
    supporting = understanding.get("supporting_components", [])
    if isinstance(supporting, list):
        for item in supporting:
            if isinstance(item, dict):
                add("path", item.get("file_path", item.get("path", "")))
            else:
                add("path", item)
    tests = impact_report.get("tests", [])
    if isinstance(tests, list):
        for path in tests:
            add("test", path)
    return anchors


def _unresolved_endpoints(
    understanding: dict[str, Any], impact_report: dict[str, Any]
) -> list[dict[str, Any]]:
    """Merge unresolved graph/impact records without inventing executable edges."""
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, int]] = set()
    for source in (understanding, impact_report):
        values = source.get("unresolved_endpoints", []) if isinstance(source, dict) else []
        if not isinstance(values, list):
            continue
        for value in values:
            if not isinstance(value, dict):
                value = {"endpoint": str(value)}
            identity = (
                str(value.get("file_path", "")).replace("\\", "/"),
                str(value.get("endpoint", "")),
                str(value.get("edge_type", "")),
                int(value.get("line", 0) or 0),
            )
            if identity in seen:
                continue
            seen.add(identity)
            records.append(dict(value))
    resolved_event_keys = {
        (
            str(value.get("file_path", "")).replace("\\", "/"),
            str(value.get("endpoint", "")),
            int(value.get("line", 0) or 0),
        )
        for value in (understanding.get("resolved_event_boundaries", []) or [])
        if isinstance(value, dict)
    }
    resolved_state_keys = {
        (
            str(value.get("file_path", "")).replace("\\", "/"),
            str(value.get("endpoint", "")),
            int(value.get("line", 0) or 0),
        )
        for value in (understanding.get("resolved_state_boundaries", []) or [])
        if isinstance(value, dict)
    }
    return [
        value for value in records
        if (
            str(value.get("file_path", "")).replace("\\", "/"),
            str(value.get("endpoint", "")),
            int(value.get("line", 0) or 0),
        ) not in (
            resolved_state_keys if str(value.get("edge_type", "")).upper() == "UNRESOLVED_STATE"
            else resolved_event_keys
        )
    ]


def _unresolved_endpoint_description(endpoint: dict[str, Any]) -> str:
    file_path = str(endpoint.get("file_path", "")).strip()
    line = int(endpoint.get("line", 0) or 0)
    target = str(endpoint.get("endpoint", "")).strip() or "<dynamic target>"
    if file_path and line:
        return f"{target} in {file_path}:{line}"
    if file_path:
        return f"{target} in {file_path}"
    return target


def _repository_anchors(
    understanding: dict[str, Any] | None,
    impact_report: dict[str, Any] | None,
) -> set[tuple[str, str]]:
    """Normalize deterministic artifact/impact anchors for scenario audits."""
    anchors: set[tuple[str, str]] = set()

    def add(kind: str, value: Any) -> None:
        normalized = str(value).strip().replace("\\", "/").casefold()
        if normalized:
            anchors.add((kind, normalized))

    artifact = understanding if isinstance(understanding, dict) else {}
    for item in artifact.get("affected_components", []):
        value = item.get("file_path", item.get("path", "")) if isinstance(item, dict) else item
        add("path", value)
    for item in artifact.get("supporting_components", []):
        value = item.get("file_path", item.get("path", "")) if isinstance(item, dict) else item
        add("path", value)
    for field in (
        "entry_points", "related_symbols", "semantic_nodes", "execution_paths",
        "forward_execution_paths", "upstream_callers", "critical_relationships",
        "state_reads", "state_writes", "async_paths", "exception_paths",
        "external_effects", "api_paths", "database", "cache", "config",
        "implementations", "relationships", "cross_layer_paths",
        "behavioral_flows",
    ):
        values = artifact.get(field, [])
        if not isinstance(values, list):
            continue
        for item in values:
            if field in {"relationships", "cross_layer_paths", "behavioral_flows"}:
                # These artifact records may nest their evidence under a
                # relationship_chain, action/observation path, or effect
                # record.  Walk only the structured record itself so an
                # imported artifact that keeps just its persisted candidates
                # still has resolvable anchors during release auditing.
                stack: list[Any] = [item]
                while stack:
                    nested = stack.pop()
                    if isinstance(nested, dict):
                        for key in ("qualified_name", "src_symbol", "dst_symbol"):
                            add("symbol", nested.get(key, ""))
                        source = str(nested.get("src_symbol", "")).strip().casefold()
                        destination = str(nested.get("dst_symbol", "")).strip().casefold()
                        edge_type = str(nested.get("edge_type", "")).strip().casefold()
                        if source and destination and edge_type:
                            anchors.add(
                                (
                                    "relationship",
                                    f"{source} -[{edge_type}]-> {destination}",
                                )
                            )
                        stack.extend(
                            value
                            for key, value in nested.items()
                            if key
                            in {
                                "relationship_chain",
                                "evidence",
                                "action_path",
                                "observation_path",
                                "action_effect",
                                "readback_effect",
                            }
                        )
                    elif isinstance(nested, list):
                        stack.extend(nested)
                continue
            if not isinstance(item, dict):
                add("symbol", item)
                continue
            for key in ("qualified_name", "src_symbol", "dst_symbol"):
                add("symbol", item.get(key, ""))
            if field == "api_paths":
                add("route", _api_route(item))
            source = str(item.get("src_symbol", "")).strip().casefold()
            destination = str(item.get("dst_symbol", "")).strip().casefold()
            edge_type = str(item.get("edge_type", "")).strip().casefold()
            if source and destination and edge_type:
                anchors.add(("relationship", f"{source} -[{edge_type}]-> {destination}"))
    impact = impact_report if isinstance(impact_report, dict) else {}
    for path in impact.get("tests", []):
        add("test", path)
        add("path", path)
    return anchors


def _unresolved_scenario_anchors(
    scenario: dict[str, Any], repository_anchors: set[tuple[str, str]]
) -> list[str]:
    raw = scenario.get("anchors", [])
    anchors: list[tuple[str, str]] = []
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                return [str(item).strip() or "<empty>"]
            kind = str(item.get("kind", "")).strip().casefold()
            value = str(item.get("value", "")).strip().replace("\\", "/").casefold()
            if not kind or not value:
                return [str(item)]
            anchors.append((kind, value))
    elif raw:
        return [str(raw)]

    unresolved: list[str] = []
    for kind, value in anchors:
        if (kind, value) in repository_anchors:
            continue
        # A symbol can be supplied by a relationship endpoint regardless of
        # whether the scenario labelled it `symbol` or `relationship`.
        if kind == "symbol" and ("symbol", value) in repository_anchors:
            continue
        unresolved.append(f"{kind}:{value}")
    return unresolved


def _is_placeholder_scenario(text: str) -> bool:
    normalized = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", text.casefold()).strip()
    return normalized in {
        "check", "check it", "run test", "run tests", "smoke", "smoke test",
        "test", "test it", "verify", "verify it", "检查", "测试", "验证",
    }


def _contains_observable_oracle(text: str) -> bool:
    normalized = text.casefold()
    return any(
        token in normalized
        for token in (
            "assert", "confirm", "expect", "observe", "remain", "response", "result",
            "state", "verify", "确认", "保持", "响应", "结果", "状态", "验证",
        )
    )


def _api_route(value: Any) -> str:
    if not isinstance(value, dict):
        return str(value).strip()
    explicit = str(value.get("route", "")).strip()
    if explicit:
        return explicit
    edge_type = str(value.get("edge_type", "")).upper()
    if edge_type == "API_CALLS":
        return str(value.get("dst_symbol", "")).strip()
    if edge_type == "ROUTES_TO":
        return str(value.get("src_symbol", "")).strip()
    return ""


def _edge_description(value: Any) -> str:
    if not isinstance(value, dict):
        return str(value).strip()
    edge_type = str(value.get("edge_type", "relationship")).strip()
    source = str(value.get("src_symbol", "")).strip()
    destination = str(value.get("dst_symbol", "")).strip()
    if source and destination:
        return f"{source} -[{edge_type}]-> {destination}"
    return edge_type


def _relationship_edges(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict) and item.get("src_symbol") and item.get("dst_symbol")]


def _relationship_identity(edge: dict[str, Any]) -> tuple[str, str, str] | None:
    source = str(edge.get("src_symbol", "")).strip()
    destination = str(edge.get("dst_symbol", "")).strip()
    edge_type = str(edge.get("edge_type", "")).strip().upper()
    if not source or not destination or not edge_type:
        return None
    return source, destination, edge_type


def scenario_relationship_identities(
    scenarios: Iterable[dict[str, Any]],
) -> set[tuple[str, str, str]]:
    identities: set[tuple[str, str, str]] = set()
    for scenario in scenarios:
        if not isinstance(scenario, dict):
            continue
        sources = [scenario.get("relationship_chain", []), scenario.get("evidence", [])]
        for value in sources:
            values = value if isinstance(value, list) else [value]
            for edge in values:
                if not isinstance(edge, dict):
                    continue
                identity = _relationship_identity(edge)
                if identity is not None:
                    identities.add(identity)
    return identities


def scenario_can_anchor_acceptance(
    scenario: dict[str, Any], *, require_manual_provenance: bool = False,
    verification: Any = None, require_verification_binding: bool = False,
) -> bool:
    """Return whether persisted scenario evidence proves an exercised behavior."""

    if str(scenario.get("kind", "")).strip().casefold() == "unresolved_boundary":
        return False
    verification_status = str(
        scenario.get("verification_status", "")
    ).strip().casefold()
    automated_passed = verification_status == "passed"
    manual_passed = (
        verification_status == "manual"
        and str(scenario.get("status", "")).strip().casefold() == "passed"
        and scenario.get("manual_result") is True
    )
    if manual_passed and require_manual_provenance:
        manual_passed = (
            scenario.get("result_provenance") == BEHAVIORAL_SCENARIO_RESULT_PROTOCOL
            and isinstance(scenario.get("result_generation_sequence"), int)
            and not isinstance(scenario.get("result_generation_sequence"), bool)
            and scenario.get("result_scenario_sha256")
            == behavioral_scenario_sha256(scenario)
        )
    if not automated_passed and not manual_passed:
        return False
    if str(scenario.get("kind", "")).strip().casefold() not in {
        "cross_layer_execution",
        "behavioral_readback",
    }:
        return True
    if automated_passed and not _automated_runtime_receipt_is_bound(
        scenario,
        verification=verification,
        require_verification_binding=require_verification_binding,
    ):
        return False
    return (
        scenario.get("runtime_verified") is True
        and bool(str(scenario.get("evidence_ref", "")).strip())
    )


def _automated_runtime_receipt_is_bound(
    scenario: dict[str, Any], *, verification: Any = None,
    require_verification_binding: bool = False,
) -> bool:
    """Validate the receipt shape emitted by the temporary-test verifier.

    ``runtime_verified`` and a free-form evidence URL are status claims, not
    provenance.  Automated cross-layer/readback scenarios must carry the
    exact probe manifest and a task/changeset-bound evidence reference so
    stale or hand-authored records cannot anchor acceptance.
    """

    name = str(scenario.get("temporary_test_name", "")).strip()
    digest = str(scenario.get("temporary_test_sha256", "")).strip().lower()
    task_id = str(scenario.get("verification_task_id", "")).strip()
    changeset_id = str(scenario.get("verification_changeset_id", "")).strip()
    if (
        not re.fullmatch(r"[A-Za-z0-9_-]+", name)
        or not re.fullmatch(r"[0-9a-f]{64}", digest)
        or not task_id
        or "/" in task_id
        or not changeset_id
        or "/" in changeset_id
    ):
        return False
    evidence_ref = str(scenario.get("evidence_ref", "")).strip()
    match = re.fullmatch(
        r"myagent://verification/([^/?]+)/([^/?]+)/temporary-test/"
        r"([A-Za-z0-9_-]+)\?sha256=([0-9a-f]{64})",
        evidence_ref,
    )
    if (
        match is None
        or match.group(1) != task_id
        or match.group(2) != changeset_id
        or match.group(3) != name
        or match.group(4) != digest
    ):
        return False
    manifest = scenario.get("temporary_test_manifest")
    if not isinstance(manifest, dict):
        return False
    targets = manifest.get("targets")
    covers = manifest.get("covers")
    if not bool(
        manifest.get("protocol") == TEMPORARY_VERIFICATION_PROTOCOL
        and manifest.get("name") == name
        and manifest.get("source_sha256") == digest
        and manifest.get("language") in {"python", "javascript"}
        and manifest.get("kind") in {"behavior", "api", "browser"}
        and not (
            manifest.get("kind") == "browser"
            and manifest.get("language") != "javascript"
        )
        and isinstance(covers, list)
        and bool(covers)
        and all(isinstance(item, str) and item.strip() for item in covers)
        and isinstance(targets, list)
        and all(
            isinstance(item, str)
            and re.fullmatch(r"(?:cross-layer|behavioral-readback):sha256:[0-9a-f]{64}", item)
            for item in targets
        )
        and len(targets) == len(set(targets))
    ):
        return False
    if verification is None:
        # Direct callers can still ask for the structural predicate. Persisted
        # acceptance consumers pass the verification record and therefore
        # enforce the run-id/check-output binding below.
        return not require_verification_binding
    return _verification_manifest_matches(
        scenario, verification, task_id=task_id, changeset_id=changeset_id
    )


def _verification_manifest_matches(
    scenario: dict[str, Any], verification: Any, *, task_id: str, changeset_id: str
) -> bool:
    """Match a scenario receipt against the persisted/observed check output."""

    record = verification if isinstance(verification, dict) else {}
    result = record.get("result") if isinstance(record.get("result"), dict) else record
    record_run_id = str(
        record.get("id")
        or record.get("run_id")
        or record.get("verification_run_id")
        or result.get("verification_run_id", "")
        or getattr(verification, "verification_run_id", "")
    ).strip()
    record_task_id = str(
        record.get("task_id")
        or record.get("verification_task_id")
        or result.get("verification_task_id", "")
        or getattr(verification, "verification_task_id", "")
    ).strip()
    record_changeset_id = str(
        record.get("changeset_id")
        or record.get("verification_changeset_id")
        or result.get("verification_changeset_id", "")
        or getattr(verification, "verification_changeset_id", "")
    ).strip()
    if not isinstance(verification, dict):
        record_task_id = str(
            getattr(verification, "verification_task_id", "")
        ).strip()
        record_changeset_id = str(
            getattr(verification, "verification_changeset_id", "")
        ).strip()
    scenario_run_id = str(scenario.get("verification_run_id", "")).strip()
    if (
        not scenario_run_id
        or scenario_run_id != record_run_id
        or record_task_id != task_id
        or record_changeset_id != changeset_id
    ):
        return False
    raw_checks = result.get("checks") if isinstance(result, dict) else None
    if not isinstance(raw_checks, list):
        raw_checks = getattr(verification, "checks", ())
    expected_name = f"temporary-test:{scenario.get('temporary_test_name', '')}"
    for raw in raw_checks:
        if isinstance(raw, dict):
            name = str(raw.get("name", ""))
            passed = raw.get("passed") is True
            automated = raw.get("automated") is True
            status = raw.get("status") == "passed"
            output = str(raw.get("output", ""))
            emitted = raw.get("temporary_test_manifest")
        else:
            name = str(getattr(raw, "name", ""))
            passed = getattr(raw, "passed", False) is True
            automated = getattr(raw, "automated", False) is True
            status = getattr(raw, "status", "") == "passed"
            output = str(getattr(raw, "output", ""))
            emitted = None
        if name != expected_name or not (passed and automated and status):
            continue
        if emitted is None:
            manifest_line = [
                line[len("temporary_test_manifest=") :]
                for line in output.splitlines()
                if line.startswith("temporary_test_manifest=")
            ]
            if len(manifest_line) != 1:
                continue
            try:
                emitted = json.loads(manifest_line[0])
            except (TypeError, ValueError):
                continue
        if emitted != scenario.get("temporary_test_manifest"):
            continue
        if isinstance(verification, dict):
            if record.get("passed") is False or (
                isinstance(record.get("result"), dict)
                and record["result"].get("passed") is not True
            ):
                continue
            observed_task = str(record.get("task_id", "")).strip()
            observed_changeset = str(record.get("changeset_id", "")).strip()
            if observed_task != task_id:
                continue
            if observed_changeset != changeset_id:
                continue
        else:
            if getattr(verification, "passed", False) is not True:
                continue
        if (
            record_task_id != task_id or record_changeset_id != changeset_id
        ):
            continue
        target = str(scenario.get("verification_target", "")).strip()
        if target and target not in scenario["temporary_test_manifest"].get("targets", []):
            continue
        return True
    return False


def _chain_identity(edges: Any) -> tuple[tuple[str, str, str, str], ...]:
    if not isinstance(edges, list):
        return ()
    return tuple(
        (
            _flow_source(edge),
            _flow_destination(edge),
            str(edge.get("edge_type", "")).upper(),
            str(edge.get("flow_direction", "")),
        )
        for edge in edges
        if isinstance(edge, dict)
    )


def _cross_layer_rank(candidate: dict[str, Any]) -> tuple[int, int, int, int, int]:
    edges = candidate.get("relationship_chain", [])
    edge_types = {
        str(edge.get("edge_type", "")).upper()
        for edge in edges
        if isinstance(edge, dict)
    }
    explicit_terminal = bool(
        edge_types.intersection(
            {
                "INVALIDATES_CACHE",
                "PUBLISHES",
                "READS_CACHE",
                "READS_DB",
                "READS_STATE",
                "WRITES_CACHE",
                "WRITES_DB",
                "WRITES_STATE",
            }
        )
    )
    layers = candidate.get("layers", [])
    return (
        # Local UI readback is useful evidence, but must not displace a
        # discovered API/backend path within the bounded candidate budget.
        int(candidate.get("chain_kind") != "frontend_state"),
        1 if candidate.get("completeness") == "complete" else 0,
        1 if explicit_terminal else 0,
        len(set(layers)) if isinstance(layers, list) else 0,
        len(edges) if isinstance(edges, list) else 0,
    )


_SCENARIO_EDGE_TYPES = {
    "ASYNC_CALLS",
    "API_CALLS",
    "BINDS_EVENT",
    "CALLS",
    "CONSUMES",
    "HANDLES",
    "INVALIDATES_CACHE",
    "PUBLISHES",
    "RAISES",
    "READS_CACHE",
    "READS_DB",
    "ROUTES_TO",
    "USES_CONFIG",
    "WRITES_CACHE",
    "WRITES_DB",
    "READS_STATE",
    "WRITES_STATE",
}


def _scenario_flow_edges(understanding: dict[str, Any]) -> list[dict[str, Any]]:
    """Combine directional execution edges with explicitly indexed effects.

    Persistence/cache/config edges are intentionally excluded from the
    directional *caller* fields in the Understanding Artifact, but they are
    still valid terminal transitions for behavioral verification. Keeping the
    merge here prevents a scenario from claiming a database/cache layer solely
    from a symbol name.
    """
    sources: list[Any] = [
        understanding.get("relationships", []),
        understanding.get("forward_execution_paths", []),
        understanding.get("external_effects", []),
        understanding.get("config", []),
        understanding.get("state_reads", []),
        understanding.get("state_writes", []),
    ]
    directional_edges = {
        (
            str(edge.get("src_symbol", "")),
            str(edge.get("dst_symbol", "")),
            str(edge.get("edge_type", "")).upper(),
        ): edge
        for edge in _relationship_edges(understanding.get("forward_execution_paths", []))
        if edge.get("flow_direction") == "dst_to_src"
        and str(edge.get("edge_type", "")).upper() in {"CONSUMES", "HANDLES"}
    }
    edges: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for value in sources:
        for edge in _relationship_edges(value):
            edge_type = str(edge.get("edge_type", "")).upper()
            if edge_type not in _SCENARIO_EDGE_TYPES:
                continue
            # Raw destructured spellings are retained as source evidence. Only
            # their separately proven qualified edges describe execution.
            if ":destructured-reference" in str(edge.get("provenance", "")):
                continue
            # A graph ownership edge and its directional view are one fact.
            # Prefer the runtime-flow orientation without rewriting evidence.
            edge = directional_edges.get(
                (str(edge.get("src_symbol", "")), str(edge.get("dst_symbol", "")), edge_type),
                edge,
            )
            key = (
                _flow_source(edge),
                _flow_destination(edge),
                edge_type,
                str(edge.get("flow_direction", "")),
            )
            if key in seen:
                continue
            seen.add(key)
            edges.append(edge)
    return edges


def _forward_paths(
    edges: list[dict[str, Any]],
    entry_points: Any,
    *,
    max_length: int = 8,
    max_paths: int = 4,
    prioritize_cross_layer: bool = False,
) -> list[list[dict[str, Any]]]:
    """Enumerate a small set of concrete forward candidates without graph explosion."""
    if not edges or max_length < 1 or max_paths < 1:
        return []
    outgoing: dict[str, list[dict[str, Any]]] = {}
    for edge in edges:
        outgoing.setdefault(_flow_source(edge), []).append(edge)
    for candidates in outgoing.values():
        candidates.sort(
            key=lambda edge: (
                str(edge.get("edge_type", "")),
                _flow_destination(edge),
                int(edge.get("line", 0) or 0),
            )
        )
    starts = [
        str(item.get("qualified_name", "")).strip()
        for item in (entry_points if isinstance(entry_points, list) else [])
        if isinstance(item, dict) and item.get("qualified_name")
    ]
    if not starts:
        # Cross-layer enumeration is intentionally boundary-seeded. Falling
        # back to every graph source would turn an unrelated backend/config
        # edge into a fake UI/API workflow when no frontend or API_CALLS
        # boundary was indexed.
        if prioritize_cross_layer:
            return []
        starts = list(dict.fromkeys(_flow_source(edge) for edge in edges))
    paths: list[list[dict[str, Any]]] = []
    seen_paths: set[tuple[tuple[str, str, str], ...]] = set()

    def visit(current: str, nodes: set[str], path: list[dict[str, Any]]) -> None:
        if len(paths) >= max_paths:
            return
        sources = _matching_sources(current, outgoing)
        candidates = [
            edge
            for source in sources
            for edge in outgoing.get(source, [])
            if _flow_destination(edge) not in nodes
        ]
        if not candidates or len(path) >= max_length:
            if path:
                key = tuple(
                    (
                        _flow_source(edge),
                        _flow_destination(edge),
                        str(edge.get("edge_type", "")),
                    )
                    for edge in path
                )
                if key not in seen_paths:
                    seen_paths.add(key)
                    paths.append(list(path))
            return
        if prioritize_cross_layer:
            candidates.sort(
                key=lambda edge: _cross_layer_edge_priority(edge, edges),
                reverse=True,
            )
        for edge in candidates:
            destination = _flow_destination(edge)
            visit(destination, nodes | {destination}, [*path, edge])

    for start in starts:
        visit(start, {start}, [])
        if len(paths) >= max_paths:
            break
    return paths


def _cross_layer_edge_priority(
    edge: dict[str, Any], all_edges: list[dict[str, Any]]
) -> tuple[int, int, int, str]:
    """Prefer edges likely to cross a user-visible boundary.

    This only changes candidate enumeration order. It never invents a relation
    or upgrades a static candidate to runtime truth.
    """
    edge_type = str(edge.get("edge_type", "")).upper()
    destination = _flow_destination(edge)
    layer = _classify_flow_layer(destination, all_edges, 0)
    type_score = {
        "API_CALLS": 100,
        "ROUTES_TO": 95,
        "PUBLISHES": 90,
        "CONSUMES": 88,
        "HANDLES": 86,
        "WRITES_DB": 84,
        "READS_DB": 84,
        "INVALIDATES_CACHE": 82,
        "WRITES_CACHE": 81,
        "READS_CACHE": 81,
        "WRITES_STATE": 80,
        "READS_STATE": 80,
        "CALLS": 40,
        "ASYNC_CALLS": 78,
    }.get(edge_type, 10)
    layer_score = {
        "api_client": 20,
        "route": 19,
        "controller": 18,
        "service": 17,
        "event": 16,
        "database": 15,
        "cache": 15,
        "state": 14,
    }.get(layer, 0)
    return (type_score, layer_score, len(destination), destination)


def _matching_sources(
    destination: str, outgoing: dict[str, list[dict[str, Any]]]
) -> list[str]:
    """Resolve a graph endpoint to one unambiguous qualified source."""
    if destination in outgoing:
        return [destination]
    short_name = destination.rsplit(".", 1)[-1]
    matches = [
        source
        for source in outgoing
        if source.rsplit(".", 1)[-1] == short_name
        and not ("." in destination and "." in source)
    ]
    return matches if len(matches) == 1 else []


def _flow_source(edge: dict[str, Any]) -> str:
    if edge.get("flow_direction") == "dst_to_src":
        return str(edge.get("dst_symbol", ""))
    return str(edge.get("src_symbol", ""))


def _flow_destination(edge: dict[str, Any]) -> str:
    if edge.get("flow_direction") == "dst_to_src":
        return str(edge.get("src_symbol", ""))
    return str(edge.get("dst_symbol", ""))


def _forward_chain(
    edges: list[dict[str, Any]], entry_points: Any, *, max_length: int = 8
) -> list[str]:
    """Build a conservative connected chain from indexed directed candidates.

    This is deliberately labelled a candidate path. Relationship indexes do not
    prove runtime ordering, so disconnected or ambiguous edges are not joined.
    """
    paths = _forward_paths(edges, entry_points, max_length=max_length, max_paths=1)
    if not paths:
        return []
    path = paths[0]
    return [_flow_source(path[0])] + [_flow_destination(edge) for edge in path]

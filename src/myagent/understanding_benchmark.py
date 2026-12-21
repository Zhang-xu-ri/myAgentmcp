from __future__ import annotations

import json
import hashlib
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any, Iterable

from myagent.code_index import CodeIndex, TASK_SLICE_RELATIONSHIP_ORDER_VERSION
from myagent.benchmark_refs import (
    corpus_evidence_matches,
    corpus_evidence_release_shape_matches,
    corpus_evidence_sets_match,
    normalize_corpus_evidence,
    pinned_commit_sha,
    result_base_ref_map,
    result_commit_map,
)
from myagent.benchmark_git import cleanup_pinned_worktree, materialize_pinned_worktree
from myagent.benchmark_claims import assess_paired_superiority
from myagent.benchmark_topology import validate_comparison_topology
from myagent.benchmark import ProcessResult, ProcessSpec, _run_process
from myagent.benchmark_adapters import (
    UNDERSTANDING_ADAPTER_PROTOCOL,
    extract_understanding_artifact,
    extract_tool_trace,
    load_json_events,
)
from myagent.config import DEFAULT_PROTECTED_PATHS, AgentConfig
from myagent.domain import ModelResponse, RuntimeState, TaskMode
from myagent.errors import ConfigError
from myagent.models import (
    ModelProvider,
    UsageTrackingProvider,
    canonical_model_endpoint,
    normalize_model_base_url,
)
from myagent.processes import resolve_executable, sanitized_environment
from myagent.runtime import AgentRuntime
from myagent.understanding import (
    audit_understanding_artifact,
    build_understanding_artifact,
    understanding_review_evidence_valid,
)
from myagent.user_config import load_effective_config
from myagent.workspace import Workspace


EXECUTION_EDGE_TYPES = {
    "API_CALLS",
    "BINDS_EVENT",
    "CALLS",
    "CONSUMES",
    "HANDLES",
    "PUBLISHES",
    "ASYNC_CALLS",
    "RAISES",
    "ROUTES_TO",
}
STATE_EDGE_TYPES = {"READS_STATE", "WRITES_STATE"}
_READBACK_ACTION_TYPES = {
    "INVALIDATES_CACHE": "cache",
    "WRITES_CACHE": "cache",
    "WRITES_DB": "database",
    "WRITES_STATE": "state",
}
_READBACK_OBSERVATION_TYPES = {
    "READS_CACHE": "cache",
    "READS_DB": "database",
    "READS_STATE": "state",
}
# Bump the protocol when scorer semantics or strict verified-artifact
# admissibility changes so old reports cannot be compared under a different
# evidence contract.
UNDERSTANDING_METRIC_DEFINITION_VERSION = "understanding-v0.27"
UNDERSTANDING_EXTERNAL_RUNNER_PROTOCOL = "myagent-understanding-external-v1"
UNDERSTANDING_EXTERNAL_EVIDENCE_PROTOCOL = (
    "myagent-understanding-external-evidence-v1"
)

_UNDERSTANDING_CLAIM_DIRECTIONS = {
    "symbol_recall": "higher",
    "relationship_recall": "higher",
    "critical_relationship_recall": "higher",
    "critical_omission_rate": "lower",
    "execution_path_accuracy": "higher",
    "forward_path_recall": "higher",
    "upstream_caller_recall": "higher",
    "state_flow_accuracy": "higher",
    "test_mapping_accuracy": "higher",
    "root_cause_accuracy": "higher",
    "cross_layer_path_recall": "higher",
    "cross_layer_path_accuracy": "higher",
    "behavioral_readback_recall": "higher",
    "behavioral_readback_accuracy": "higher",
    "unsupported_relationship_claim_rate": "lower",
    "unsupported_symbol_claim_rate": "lower",
    "unsupported_test_claim_rate": "lower",
    "unsupported_root_cause_claim_rate": "lower",
    "unsupported_claim_rate": "lower",
}
_UNDERSTANDING_PRIMARY_CLAIM_METRICS = (
    "relationship_recall",
    "critical_omission_rate",
    "execution_path_accuracy",
    "state_flow_accuracy",
    "unsupported_claim_rate",
)
_RECALL_APPLICABILITY_COUNTS = {
    "symbol_recall": "expected_symbols",
    "relationship_recall": "expected_relationships",
    "critical_relationship_recall": "expected_critical_relationships",
    "critical_omission_rate": "expected_critical_relationships",
    "forward_path_recall": "expected_forward_paths",
    "upstream_caller_recall": "expected_upstream_callers",
    "execution_path_accuracy": "expected_execution_paths",
    "state_flow_accuracy": "expected_state_flow",
    "test_mapping_accuracy": "expected_tests",
    "root_cause_accuracy": "expected_root_causes",
    "cross_layer_path_recall": "expected_cross_layer_paths",
    "cross_layer_path_accuracy": "expected_cross_layer_paths",
    "behavioral_readback_recall": "expected_behavioral_readbacks",
    "behavioral_readback_accuracy": "expected_behavioral_readbacks",
}

# Backward-compatible private name for benchmark extensions written before the
# tracker moved into the shared model-provider module.
_UsageTrackingProvider = UsageTrackingProvider


@dataclass(frozen=True, order=True)
class RelationshipTruth:
    src_symbol: str
    dst_symbol: str
    edge_type: str

    @classmethod
    def from_dict(cls, value: dict[str, Any], label: str) -> "RelationshipTruth":
        source = str(value.get("src_symbol", "")).strip()
        destination = str(value.get("dst_symbol", "")).strip()
        edge_type = str(value.get("edge_type", "")).strip().upper()
        if not source or not destination or not edge_type:
            raise ConfigError(
                f"{label} needs src_symbol, dst_symbol, and edge_type"
            )
        return cls(source, destination, edge_type)


PathTruth = tuple[RelationshipTruth, ...]


@dataclass(frozen=True)
class BehavioralReadbackTruth:
    resource: str
    action: RelationshipTruth
    readback: RelationshipTruth

    @classmethod
    def from_dict(cls, value: dict[str, Any], label: str) -> "BehavioralReadbackTruth":
        if not isinstance(value, dict):
            raise ConfigError(f"{label} must be an object")
        resource = str(value.get("shared_resource", value.get("resource", ""))).strip()
        action = RelationshipTruth.from_dict(value.get("action_effect", {}), f"{label}.action_effect")
        readback = RelationshipTruth.from_dict(value.get("readback_effect", {}), f"{label}.readback_effect")
        if not resource:
            raise ConfigError(f"{label} needs shared_resource")
        action_domain = _READBACK_ACTION_TYPES.get(action.edge_type)
        readback_domain = _READBACK_OBSERVATION_TYPES.get(readback.edge_type)
        if action_domain is None:
            raise ConfigError(
                f"{label}.action_effect must be a DB/cache/state mutation edge"
            )
        if readback_domain is None:
            raise ConfigError(
                f"{label}.readback_effect must be a DB/cache/state read edge"
            )
        if action_domain != readback_domain:
            raise ConfigError(
                f"{label} action and readback effects must use the same effect domain"
            )
        if not _same_resource_symbol(resource, action.dst_symbol):
            raise ConfigError(
                f"{label}.action_effect must target shared_resource {resource!r}"
            )
        if not _same_resource_symbol(resource, readback.dst_symbol):
            raise ConfigError(
                f"{label}.readback_effect must target shared_resource {resource!r}"
            )
        return cls(resource, action, readback)


@dataclass(frozen=True)
class UnderstandingGroundTruth:
    symbols: frozenset[str]
    relationships: frozenset[RelationshipTruth]
    execution_paths: frozenset[RelationshipTruth]
    state_flow: frozenset[RelationshipTruth]
    tests: frozenset[str]
    root_cause_ids: frozenset[str] = frozenset()
    human_verified: bool = False
    # Direction-specific relationship truth.  These default to the legacy
    # execution_paths/empty-upstream semantics so older manifests remain valid.
    forward_execution_paths: frozenset[RelationshipTruth] = frozenset()
    upstream_callers: frozenset[RelationshipTruth] = frozenset()
    critical_relationships: frozenset[RelationshipTruth] = frozenset()
    forward_execution_paths_declared: bool = False
    upstream_callers_declared: bool = False
    critical_relationships_declared: bool = False
    symbols_declared: bool = False
    relationships_declared: bool = False
    tests_declared: bool = False
    root_cause_ids_declared: bool = False
    cross_layer_paths: frozenset[PathTruth] = frozenset()
    behavioral_readbacks: frozenset[BehavioralReadbackTruth] = frozenset()

    @classmethod
    def from_dict(cls, value: dict[str, Any], label: str) -> "UnderstandingGroundTruth":
        if not isinstance(value, dict):
            raise ConfigError(f"{label} must be an object")
        relationships = _relationship_set(value.get("relationships", []), f"{label}.relationships")
        has_execution = "execution_paths" in value
        execution = _relationship_set(
            value.get("execution_paths", []), f"{label}.execution_paths"
        )
        has_forward = "forward_execution_paths" in value
        forward = _relationship_set(
            value.get("forward_execution_paths", []),
            f"{label}.forward_execution_paths",
        )
        upstream = _relationship_set(
            value.get("upstream_callers", []), f"{label}.upstream_callers"
        )
        has_upstream = "upstream_callers" in value
        has_critical = "critical_relationships" in value
        critical = _relationship_set(
            value.get("critical_relationships", []),
            f"{label}.critical_relationships",
        )
        state_flow = _relationship_set(value.get("state_flow", []), f"{label}.state_flow")
        cross_layer_paths = _path_truth_set(
            value.get("cross_layer_paths", []), f"{label}.cross_layer_paths"
        )
        behavioral_readbacks = _behavioral_readback_truth_set(
            value.get("behavioral_readbacks", value.get("behavioral_flows", [])),
            f"{label}.behavioral_readbacks",
        )
        # Structured path/readback annotations are also relationship truth.
        # Keeping them only in their specialised dimensions would make the
        # aggregate relationship metric silently under-count the manually
        # verified graph whenever an annotator omitted a duplicate edge from
        # ``relationships``.
        structured_relationships = frozenset(
            edge
            for path in cross_layer_paths
            for edge in path
        ) | frozenset(
            edge
            for readback in behavioral_readbacks
            for edge in (readback.action, readback.readback)
        )
        inferred_execution = frozenset(
            item
            for item in relationships | structured_relationships
            if item.edge_type in EXECUTION_EDGE_TYPES and item not in upstream
        )
        # A new manifest may provide only the directional field; an old
        # manifest may provide only execution_paths. Preserve explicit empty
        # arrays, while deriving only genuinely missing fields.
        if not has_execution:
            execution = forward if has_forward else inferred_execution
        if not has_forward:
            forward = execution if has_execution else inferred_execution
        relationships = (
            relationships
            | execution
            | forward
            | upstream
            | state_flow
            | structured_relationships
        )
        if not has_critical:
            critical = relationships
        else:
            # Critical edges are still relationship truth and must therefore
            # participate in unsupported-claim checks and symbol discovery.
            relationships = relationships | critical
        result = cls(
            symbols=_string_set(value.get("symbols", []), f"{label}.symbols"),
            relationships=relationships,
            execution_paths=execution,
            state_flow=state_flow or frozenset(
                item for item in relationships if item.edge_type in STATE_EDGE_TYPES
            ),
            tests=_string_set(value.get("tests", []), f"{label}.tests"),
            root_cause_ids=_string_set(
                value.get("root_cause_ids", []), f"{label}.root_cause_ids"
            ),
            human_verified=bool(value.get("human_verified", False)),
            forward_execution_paths=forward,
            upstream_callers=upstream,
            critical_relationships=critical,
            forward_execution_paths_declared=has_forward,
            upstream_callers_declared=has_upstream,
            critical_relationships_declared=has_critical,
            symbols_declared="symbols" in value,
            relationships_declared="relationships" in value,
            tests_declared="tests" in value,
            root_cause_ids_declared="root_cause_ids" in value,
            cross_layer_paths=cross_layer_paths,
            behavioral_readbacks=behavioral_readbacks,
        )
        if not (
            result.symbols
            or result.relationships
            or result.tests
            or result.root_cause_ids
        ):
            raise ConfigError(f"{label} must contain manually verified expectations")
        if "human_verified" in value and not isinstance(value["human_verified"], bool):
            raise ConfigError(f"{label}.human_verified must be true or false")
        return result


def _missing_claim_truth_domains(truth: UnderstandingGroundTruth) -> list[str]:
    return [
        name
        for name, declared in (
            ("symbols", truth.symbols_declared),
            ("relationships", truth.relationships_declared),
            ("tests", truth.tests_declared),
            ("root_cause_ids", truth.root_cause_ids_declared),
        )
        if not declared
    ]


@dataclass(frozen=True)
class UnderstandingBenchmarkRunnerConfig:
    type: str
    critic: bool = False
    command: ProcessSpec | None = None
    result_protocol: str | None = None

    @classmethod
    def from_dict(cls, value: Any) -> "UnderstandingBenchmarkRunnerConfig":
        if not isinstance(value, dict):
            raise ConfigError("Understanding benchmark runner must be an object")
        runner_type = str(value.get("type", "")).strip().lower()
        if runner_type not in {"index", "myagent", "import", "external"}:
            raise ConfigError(
                "Understanding benchmark runner.type must be index, myagent, import, or external"
            )
        critic = value.get("critic", False)
        if not isinstance(critic, bool):
            raise ConfigError("Understanding benchmark runner.critic must be true or false")
        if critic and runner_type != "myagent":
            raise ConfigError("Understanding benchmark runner.critic is only valid for myagent")
        command = (
            ProcessSpec.from_dict(value, "runner")
            if runner_type == "external"
            else None
        )
        raw_protocol = value.get("result_protocol")
        result_protocol = (
            str(raw_protocol).strip() if raw_protocol is not None else None
        )
        if result_protocol and result_protocol != UNDERSTANDING_EXTERNAL_RUNNER_PROTOCOL:
            raise ConfigError(
                "Understanding runner.result_protocol must be "
                f"{UNDERSTANDING_EXTERNAL_RUNNER_PROTOCOL}"
            )
        if runner_type != "external" and result_protocol is not None:
            raise ConfigError(
                "Understanding runner.result_protocol is only valid for external runners"
            )
        return cls(runner_type, critic, command, result_protocol)


@dataclass(frozen=True)
class UnderstandingBenchmarkCase:
    name: str
    repository: Path
    base_ref: str
    task: str
    query: str
    ground_truth: UnderstandingGroundTruth
    artifact: Path | None = None

    @classmethod
    def from_dict(
        cls, value: dict[str, Any], manifest_directory: Path
    ) -> "UnderstandingBenchmarkCase":
        name = str(value.get("name", "")).strip()
        task = str(value.get("task", "")).strip()
        query = str(value.get("query", "")).strip()
        if not name or not task or not query:
            raise ConfigError("Every understanding benchmark case needs name, task, and query")
        repository = Path(str(value.get("repository", "")))
        if not repository.is_absolute():
            repository = manifest_directory / repository
        artifact_value = str(value.get("artifact", "")).strip()
        artifact = Path(artifact_value) if artifact_value else None
        if artifact is not None and not artifact.is_absolute():
            artifact = manifest_directory / artifact
        return cls(
            name=name,
            repository=repository.resolve(),
            base_ref=pinned_commit_sha(
                value.get("base_ref"), f"Understanding benchmark case {name}.base_ref"
            ),
            task=task,
            query=query,
            ground_truth=UnderstandingGroundTruth.from_dict(
                value.get("ground_truth", {}), f"case {name}.ground_truth"
            ),
            artifact=artifact.resolve() if artifact is not None else None,
        )


@dataclass(frozen=True)
class UnderstandingBenchmarkManifest:
    comparison_track: str
    system: str
    model: str
    runner: UnderstandingBenchmarkRunnerConfig
    cases: tuple[UnderstandingBenchmarkCase, ...]
    release_gate: bool = False
    corpus_evidence: dict[str, Any] | None = None

    @classmethod
    def load(cls, path: str | Path) -> "UnderstandingBenchmarkManifest":
        manifest_path = Path(path).resolve()
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(
                f"Cannot load understanding benchmark manifest {manifest_path}: {exc}"
            ) from exc
        if not isinstance(raw, dict):
            raise ConfigError("Understanding benchmark manifest must be a JSON object")
        comparison_track = str(raw.get("comparison_track", "")).strip().lower()
        if comparison_track not in {"harness", "product"}:
            raise ConfigError(
                "Understanding benchmark comparison_track must be harness or product"
            )
        system = str(raw.get("system", "")).strip().lower()
        if system not in {"myagent", "claude-code", "codex", "hermes"}:
            raise ConfigError(
                "Understanding benchmark system must be myagent, claude-code, codex, or hermes"
            )
        model = str(raw.get("model", "")).strip()
        if not model:
            raise ConfigError("Understanding benchmark model is required")
        release_gate = raw.get("release_gate", False)
        if not isinstance(release_gate, bool):
            raise ConfigError("Understanding benchmark release_gate must be true or false")
        corpus_evidence = normalize_corpus_evidence(raw.get("corpus_evidence"))
        runner = UnderstandingBenchmarkRunnerConfig.from_dict(raw.get("runner"))
        if runner.type == "myagent" and system != "myagent":
            raise ConfigError("runner.type myagent requires system=myagent")
        if runner.type == "external" and system != "hermes":
            raise ConfigError(
                "Understanding runner.type external currently requires system=hermes"
            )
        if release_gate and system == "hermes" and runner.type == "import":
            raise ConfigError(
                "Hermes understanding imports are diagnostic only; release comparison "
                "requires a replayable Hermes transcript and verified shared-model endpoint"
            )
        if (
            release_gate
            and runner.type == "external"
            and runner.result_protocol != UNDERSTANDING_EXTERNAL_RUNNER_PROTOCOL
        ):
            raise ConfigError(
                "Understanding release external runner requires result_protocol="
                f"{UNDERSTANDING_EXTERNAL_RUNNER_PROTOCOL}"
            )
        raw_cases = raw.get("cases", [])
        if not isinstance(raw_cases, list):
            raise ConfigError("Understanding benchmark cases must be an array")
        if any(not isinstance(item, dict) for item in raw_cases):
            raise ConfigError("Every understanding benchmark case must be an object")
        cases = tuple(
            UnderstandingBenchmarkCase.from_dict(item, manifest_path.parent)
            for item in raw_cases
        )
        if not cases:
            raise ConfigError("Understanding benchmark manifest contains no cases")
        names = [case.name for case in cases]
        if len(names) != len(set(names)):
            raise ConfigError("Understanding benchmark case names must be unique")
        fingerprints = [
            (case.repository, case.base_ref, case.task, case.query)
            for case in cases
        ]
        if len(fingerprints) != len(set(fingerprints)):
            raise ConfigError(
                "Understanding benchmark cases must be unique tasks, not duplicated rows"
            )
        if release_gate and any(not case.ground_truth.human_verified for case in cases):
            raise ConfigError(
                "release_gate requires human_verified=true for every ground-truth case"
            )
        if release_gate and len(cases) < 20:
            raise ConfigError(
                "Understanding benchmark release_gate requires at least 20 real cases; "
                f"received {len(cases)}"
            )
        if release_gate and runner.type == "myagent" and not runner.critic:
            raise ConfigError(
                "Understanding benchmark release_gate requires runner.critic=true "
                "for the MyAgent full investigation runner"
            )
        if release_gate:
            for raw_case, case in zip(raw_cases, cases):
                truth = case.ground_truth
                if (
                    not truth.critical_relationships_declared
                    or not truth.critical_relationships
                ):
                    raise ConfigError(
                        "release_gate requires every ground-truth case to explicitly "
                        "declare at least one critical_relationships edge; "
                        f"case {case.name!r} is incomplete"
                    )
                has_directional_truth = (
                    truth.forward_execution_paths_declared
                    and bool(truth.forward_execution_paths)
                ) or (
                    truth.upstream_callers_declared
                    and bool(truth.upstream_callers)
                )
                if not has_directional_truth:
                    raise ConfigError(
                        "release_gate requires every ground-truth case to explicitly "
                        "declare at least one forward_execution_paths or upstream_callers "
                        f"edge; case {case.name!r} is incomplete"
                    )
            cross_layer_cases = sum(
                bool(case.ground_truth.cross_layer_paths) for case in cases
            )
            readback_cases = sum(
                bool(case.ground_truth.behavioral_readbacks) for case in cases
            )
            if cross_layer_cases < 3:
                raise ConfigError(
                    "release_gate requires cross_layer_paths ground truth in at least 3 cases; "
                    f"found {cross_layer_cases}"
                )
            if readback_cases < 3:
                raise ConfigError(
                    "release_gate requires behavioral_readbacks ground truth in at least 3 cases; "
                    f"found {readback_cases}"
                )
            metric_truth_counts = {
                "state_flow": sum(bool(case.ground_truth.state_flow) for case in cases),
                "tests": sum(bool(case.ground_truth.tests) for case in cases),
                "root_cause_ids": sum(
                    bool(case.ground_truth.root_cause_ids) for case in cases
                ),
            }
            for field, count in metric_truth_counts.items():
                if count < 3:
                    raise ConfigError(
                        "release_gate requires non-empty "
                        f"{field} ground truth in at least 3 cases; found {count}"
                    )
            for raw_case, case in zip(raw_cases, cases):
                missing_domains = _missing_claim_truth_domains(case.ground_truth)
                if missing_domains:
                    raise ConfigError(
                        "release_gate requires every ground-truth case to explicitly "
                        "declare exhaustive claim domains (empty arrays are allowed); "
                        f"case {case.name!r} is missing: {', '.join(missing_domains)}"
                    )
                _validate_release_ground_truth_provenance(
                    raw_case, manifest_path.parent
                )
            if corpus_evidence is None:
                raise ConfigError(
                    "Understanding benchmark release_gate requires corpus_evidence "
                    "from an audited corpus export"
                )
            if corpus_evidence["source_cases"] != len(cases):
                raise ConfigError(
                    "Understanding corpus_evidence.source_cases must match the manifest case count"
                )
            if corpus_evidence.get("ground_truth_source_cases") != len(cases):
                raise ConfigError(
                    "Understanding corpus_evidence.ground_truth_source_cases must match the manifest case count"
                )
            if not corpus_evidence_release_shape_matches(corpus_evidence, len(cases)):
                raise ConfigError(
                    "Understanding corpus_evidence must record external ground truth for every case and at least 3 repositories, 3 Git trees, and 5 dimensions"
                )
        if runner.type == "import" and any(case.artifact is None for case in cases):
            raise ConfigError("Every import runner case needs an artifact path")
        return cls(
            comparison_track,
            system,
            model,
            runner,
            cases,
            release_gate,
            corpus_evidence,
        )

    def suite_fingerprint(self) -> str:
        payload = []
        for case in self.cases:
            truth = case.ground_truth
            payload.append(
                {
                    "name": case.name,
                    "repository": str(case.repository),
                    "base_ref": case.base_ref,
                    "task": case.task,
                    "query": case.query,
                    "ground_truth": {
                        "symbols": sorted(truth.symbols),
                        "relationships": [
                            {
                                "src_symbol": item.src_symbol,
                                "dst_symbol": item.dst_symbol,
                                "edge_type": item.edge_type,
                            }
                            for item in sorted(truth.relationships)
                        ],
                        "execution_paths": [
                            {
                                "src_symbol": item.src_symbol,
                                "dst_symbol": item.dst_symbol,
                                "edge_type": item.edge_type,
                            }
                            for item in sorted(truth.execution_paths)
                        ],
                        "forward_execution_paths": [
                            {
                                "src_symbol": item.src_symbol,
                                "dst_symbol": item.dst_symbol,
                                "edge_type": item.edge_type,
                            }
                            for item in sorted(truth.forward_execution_paths)
                        ],
                        "upstream_callers": [
                            {
                                "src_symbol": item.src_symbol,
                                "dst_symbol": item.dst_symbol,
                                "edge_type": item.edge_type,
                            }
                            for item in sorted(truth.upstream_callers)
                        ],
                        "critical_relationships": [
                            {
                                "src_symbol": item.src_symbol,
                                "dst_symbol": item.dst_symbol,
                                "edge_type": item.edge_type,
                            }
                            for item in sorted(truth.critical_relationships)
                        ],
                        "state_flow": [
                            {
                                "src_symbol": item.src_symbol,
                                "dst_symbol": item.dst_symbol,
                                "edge_type": item.edge_type,
                            }
                            for item in sorted(truth.state_flow)
                        ],
                        "tests": sorted(truth.tests),
                        "root_cause_ids": sorted(truth.root_cause_ids),
                        "cross_layer_paths": [
                            {
                                "relationship_chain": [
                                    {
                                        "src_symbol": edge.src_symbol,
                                        "dst_symbol": edge.dst_symbol,
                                        "edge_type": edge.edge_type,
                                    }
                                    for edge in path
                                ]
                            }
                            for path in sorted(truth.cross_layer_paths)
                        ],
                        "behavioral_readbacks": [
                            {
                                "shared_resource": item.resource,
                                "action_effect": {
                                    "src_symbol": item.action.src_symbol,
                                    "dst_symbol": item.action.dst_symbol,
                                    "edge_type": item.action.edge_type,
                                },
                                "readback_effect": {
                                    "src_symbol": item.readback.src_symbol,
                                    "dst_symbol": item.readback.dst_symbol,
                                    "edge_type": item.readback.edge_type,
                                },
                            }
                            for item in sorted(truth.behavioral_readbacks, key=lambda value: (
                                value.resource, value.action, value.readback
                            ))
                        ],
                    },
                }
            )
        if self.corpus_evidence is not None:
            payload.append({"corpus_evidence": self.corpus_evidence})
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class UnderstandingBenchmarkRunner:
    def __init__(
        self,
        manifest: UnderstandingBenchmarkManifest,
        provider: ModelProvider | None = None,
        *,
        reviewer_provider: ModelProvider | None = None,
        require_distinct_reviewer: bool = False,
        validate_only: bool = False,
        allow_external_credentials: bool = False,
    ) -> None:
        self.manifest = manifest
        self.allow_external_credentials = allow_external_credentials
        self.require_distinct_reviewer = require_distinct_reviewer
        if (
            not validate_only
            and manifest.runner.type == "myagent"
            and manifest.runner.critic
        ):
            if manifest.comparison_track == "harness":
                if require_distinct_reviewer:
                    raise ConfigError(
                        "Harness benchmark requires the reviewer and executor to use the same model identity"
                    )
                executor_identity = _model_provider_identity(provider, manifest.model)
                supplied_reviewer_identity = _model_provider_identity(
                    reviewer_provider,
                    _provider_model_name(reviewer_provider),
                )
                if (
                    reviewer_provider is not None
                    and supplied_reviewer_identity != executor_identity
                ):
                    raise ConfigError(
                        "Harness benchmark requires the reviewer and executor to use the same model identity"
                    )
                if reviewer_provider is None:
                    reviewer_provider = provider
            elif reviewer_provider is None:
                reviewer_provider = provider
            executor_identity = _model_provider_identity(provider, manifest.model)
            reviewer_identity = _model_provider_identity(
                reviewer_provider,
                _provider_model_name(reviewer_provider),
            )
            if manifest.release_gate:
                if manifest.comparison_track == "product":
                    if not require_distinct_reviewer:
                        raise ConfigError(
                            "Product release benchmark requires review.require_distinct_model=true"
                        )
                    if (
                        executor_identity is None
                        or reviewer_identity is None
                        or executor_identity == reviewer_identity
                    ):
                        raise ConfigError(
                            "Product release benchmark requires a distinct reviewer provider, endpoint, or model"
                        )
                elif executor_identity is None or reviewer_identity != executor_identity:
                    raise ConfigError(
                        "Harness release benchmark requires the reviewer and executor to use the same model and endpoint"
                    )
        self.executor_identity = _model_provider_identity(provider, manifest.model)
        self.reviewer_identity = _model_provider_identity(
            reviewer_provider,
            _provider_model_name(reviewer_provider),
        )
        self.endpoint_configuration_sha256 = _provider_endpoint_configuration_sha256(
            provider
        )
        self.reviewer_endpoint_configuration_sha256 = (
            _provider_endpoint_configuration_sha256(reviewer_provider)
        )
        self.provider = (
            UsageTrackingProvider(_PinnedBenchmarkProvider(provider, manifest.model))
            if provider is not None
            else None
        )
        self.reviewer_provider = (
            UsageTrackingProvider(
                _PinnedBenchmarkProvider(
                    reviewer_provider,
                    _provider_model_name(reviewer_provider) or manifest.model,
                )
            )
            if reviewer_provider is not None
            else None
        )
        if manifest.runner.type == "myagent" and self.provider is None and not validate_only:
            raise ConfigError("The myagent understanding runner requires a model provider")
        self.git_executable = resolve_executable(
            "git", excluded_roots=tuple(case.repository for case in manifest.cases)
        )
        self.taskkill_executable = resolve_executable(
            "taskkill", excluded_roots=tuple(case.repository for case in manifest.cases)
        )

    def run(self, *, output_path: str | Path | None = None) -> dict[str, Any]:
        if self.manifest.runner.type == "external" and output_path is None:
            raise ConfigError(
                "External understanding runner requires output_path so transcript evidence persists"
            )
        report_path = Path(output_path).resolve() if output_path is not None else None
        evidence_directory = (
            report_path.parent / f"{report_path.stem}.evidence"
            if report_path is not None and self.manifest.runner.type == "external"
            else None
        )
        started = time.time()
        results = [
            self._run_case(case, evidence_directory=evidence_directory)
            for case in self.manifest.cases
        ]
        endpoint_configuration_sha256 = self.endpoint_configuration_sha256
        if self.manifest.runner.type == "external":
            fingerprints = {
                str(item.get("external_runner_evidence", {}).get(
                    "endpoint_configuration_sha256", ""
                )).strip().lower()
                for item in results
                if isinstance(item.get("external_runner_evidence"), dict)
            }
            endpoint_configuration_sha256 = (
                next(iter(fingerprints))
                if len(fingerprints) == 1 and "" not in fingerprints
                else None
            )
        command_fingerprints = {
            str(item.get("external_runner_evidence", {}).get(
                "runner_command_sha256", ""
            )).strip().lower()
            for item in results
            if isinstance(item.get("external_runner_evidence"), dict)
        }
        runner_command_sha256 = (
            next(iter(command_fingerprints))
            if len(command_fingerprints) == 1 and "" not in command_fingerprints
            else None
        )
        return {
            "benchmark": "understanding",
            "comparison_track": self.manifest.comparison_track,
            "system": self.manifest.system,
            "model": self.manifest.model,
            "release_gate": self.manifest.release_gate,
            "corpus_evidence": self.manifest.corpus_evidence,
            "suite_fingerprint": self.manifest.suite_fingerprint(),
            "metric_definition_version": UNDERSTANDING_METRIC_DEFINITION_VERSION,
            "runner": {
                "type": self.manifest.runner.type,
                "critic": self.manifest.runner.critic,
                "configuration": {
                    "executor_model": (
                        self.manifest.model
                        if self.manifest.runner.type == "myagent"
                        else None
                    ),
                    "reviewer_model": (
                        self.reviewer_identity[2]
                        if self.reviewer_identity is not None
                        else None
                    ),
                    "executor_provider": (
                        self.executor_identity[0]
                        if self.executor_identity is not None
                        else None
                    ),
                    "executor_endpoint_configuration_sha256": (
                        self.executor_identity[1]
                        if self.executor_identity is not None
                        else None
                    ),
                    "reviewer_provider": (
                        self.reviewer_identity[0]
                        if self.reviewer_identity is not None
                        else None
                    ),
                    "reviewer_endpoint_configuration_sha256": (
                        self.reviewer_identity[1]
                        if self.reviewer_identity is not None
                        else None
                    ),
                    "reviewer_same_model_identity": (
                        self.executor_identity == self.reviewer_identity
                        if self.executor_identity is not None
                        and self.reviewer_identity is not None
                        else None
                    ),
                    "distinct_reviewer_model_required": self.require_distinct_reviewer,
                    "adaptive_model_routing": False,
                    "endpoint_configuration_sha256": endpoint_configuration_sha256,
                    "external_result_protocol": self.manifest.runner.result_protocol,
                    "runner_command_sha256": runner_command_sha256,
                },
                "policy": _benchmark_policy_snapshot(
                    critic=self.manifest.runner.critic,
                    release_gate=self.manifest.release_gate,
                ),
            },
            "started_at_unix": started,
            "duration_seconds": time.time() - started,
            "cases": len(results),
            "aggregate": _aggregate_metrics(results),
            "results": results,
        }

    def validate(self) -> list[dict[str, Any]]:
        """Validate repositories, baselines, and imported artifacts only."""
        for case in self.manifest.cases:
            self._validate_case(case)
        return [
            {
                "name": case.name,
                "repository": str(case.repository),
                "base_ref": case.base_ref,
                "artifact": str(case.artifact) if case.artifact else None,
            }
            for case in self.manifest.cases
        ]

    def _run_case(
        self,
        case: UnderstandingBenchmarkCase,
        *,
        evidence_directory: Path | None = None,
    ) -> dict[str, Any]:
        case_started = time.monotonic()
        temporary_root = Path(tempfile.mkdtemp(prefix="myagent-understanding-benchmark-"))
        worktree = temporary_root / "worktree"
        worktree_method: str | None = None
        try:
            self._validate_case(case)
            assert self.git_executable is not None
            worktree_method = materialize_pinned_worktree(
                git=self.git_executable,
                repository=case.repository,
                base_ref=case.base_ref,
                destination=worktree,
                env=_benchmark_environment(),
            )
            usage_before = self.provider.usage_snapshot() if self.provider else {}
            reviewer_usage_before = (
                self.reviewer_provider.usage_snapshot()
                if self.reviewer_provider
                else {}
            )
            imported_payload = (
                self._load_import_payload(case)
                if self.manifest.runner.type == "import"
                else None
            )
            external_payload = (
                self._run_external_case(
                    case,
                    worktree,
                    temporary_root,
                    evidence_directory=evidence_directory,
                )
                if self.manifest.runner.type == "external"
                else None
            )
            artifact = (
                dict(external_payload["understanding"])
                if external_payload is not None
                else self._produce_artifact(
                    case, worktree, imported_payload=imported_payload
                )
            )
            artifact_source_sha256 = (
                _file_sha256(case.artifact)
                if self.manifest.runner.type == "import" and case.artifact is not None
                else None
            )
            metrics = score_understanding_artifact(artifact, case.ground_truth)
            if self.provider is not None:
                metrics.update(self.provider.usage_since(usage_before))
            if self.reviewer_provider is not None:
                reviewer_usage = self.reviewer_provider.usage_since(
                    reviewer_usage_before
                )
                for key in ("model_calls", "prompt_tokens", "completion_tokens"):
                    metrics[key] = metrics.get(key, 0) + reviewer_usage[key]
            adapter_evidence = None
            case_duration = time.monotonic() - case_started
            if imported_payload is not None:
                adapter_evidence = _import_adapter_evidence(
                    imported_payload, case.artifact
                )
                metrics.update(
                    {
                        "model_calls": adapter_evidence["model_calls"],
                        "prompt_tokens": adapter_evidence["prompt_tokens"],
                        "completion_tokens": adapter_evidence["completion_tokens"],
                    }
                )
                case_duration = adapter_evidence["duration_seconds"]
            external_evidence = None
            if external_payload is not None:
                external_evidence = external_payload["evidence"]
                metrics.update(external_payload["usage"])
                case_duration = float(external_evidence["duration_seconds"])
            return {
                "case": case.name,
                "base_ref": case.base_ref,
                "passed": all(
                    metrics[key] == 1.0
                    for key in (
                        "symbol_recall",
                        "relationship_recall",
                        "critical_relationship_recall",
                        "execution_path_accuracy",
                        "forward_path_recall",
                        "upstream_caller_recall",
                        "state_flow_accuracy",
                        "cross_layer_path_recall",
                        "cross_layer_path_accuracy",
                        "behavioral_readback_recall",
                        "behavioral_readback_accuracy",
                        "test_mapping_accuracy",
                        "root_cause_accuracy",
                    )
                )
                and metrics["unsupported_claim_rate"] == 0.0
                and metrics["critical_omission_rate"] == 0.0
                and metrics.get("unresolved_boundary_audit_passed", True),
                "duration_seconds": case_duration,
                "metrics": metrics,
                "artifact": artifact,
                "artifact_sha256": _artifact_sha256(artifact),
                "artifact_origin": (
                    "import-file"
                    if self.manifest.runner.type == "import"
                    else "external-runtime"
                    if self.manifest.runner.type == "external"
                    else f"{self.manifest.runner.type}-runtime"
                ),
                "artifact_source": (
                    str(case.artifact) if self.manifest.runner.type == "import" else None
                ),
                "artifact_source_sha256": artifact_source_sha256,
                # Keep the field present for schema stability.  Legacy raw
                # imports have no product telemetry and therefore use null;
                # release-gated native imports still reject that form.
                "artifact_adapter_evidence": adapter_evidence,
                "external_runner_evidence": external_evidence,
            }
        except Exception as exc:
            return {
                "case": case.name,
                "base_ref": case.base_ref,
                "passed": False,
                "duration_seconds": time.monotonic() - case_started,
                "error": str(exc),
                "metrics": {},
                "artifact_adapter_evidence": None,
                "external_runner_evidence": None,
            }
        finally:
            cleanup_pinned_worktree(
                git=self.git_executable,
                repository=case.repository,
                destination=worktree,
                method=worktree_method,
                env=_benchmark_environment(),
            )
            shutil.rmtree(temporary_root, ignore_errors=True)

    def _run_external_case(
        self,
        case: UnderstandingBenchmarkCase,
        worktree: Path,
        temporary_root: Path,
        *,
        evidence_directory: Path | None,
    ) -> dict[str, Any]:
        command = self.manifest.runner.command
        if command is None or evidence_directory is None:
            raise ConfigError("External understanding runner is missing command evidence paths")
        evidence_directory.mkdir(parents=True, exist_ok=True)
        identity = hashlib.sha256(case.name.encode("utf-8")).hexdigest()[:12]
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", case.name).strip(".-")[:80]
        safe_name = safe_name or "case"
        result_path = temporary_root / "external-understanding-result.json"
        transcript_path = evidence_directory / f"hermes-{safe_name}-{identity}.jsonl"
        transcript_path.unlink(missing_ok=True)
        task_sha256 = hashlib.sha256(case.task.encode("utf-8")).hexdigest()
        query_sha256 = hashlib.sha256(case.query.encode("utf-8")).hexdigest()
        runner_command_sha256 = _external_runner_command_sha256(
            command, excluded_roots=(case.repository, worktree)
        )
        process = _run_process(
            command,
            worktree,
            {
                "workspace": str(worktree),
                "task": case.task,
                "query": case.query,
                "model": self.manifest.model,
                "base_ref": case.base_ref,
                "result": str(result_path),
                "transcript": str(transcript_path),
            },
            environment=(
                sanitized_environment(strip_sensitive=False)
                if self.allow_external_credentials
                else _benchmark_environment()
            ),
            excluded_roots=(case.repository, worktree),
            taskkill_executable=self.taskkill_executable,
        )
        if not process.passed:
            raise ConfigError(
                "External understanding runner failed: "
                + (process.output.strip() or f"exit_code={process.exit_code}")
            )
        _require_pristine_external_worktree(
            worktree, self.git_executable, expected_base_ref=case.base_ref
        )
        return _load_external_understanding_result(
            result_path,
            transcript_path=transcript_path,
            process=process,
            expected_system=self.manifest.system,
            expected_model=self.manifest.model,
            expected_base_ref=case.base_ref,
            expected_task_sha256=task_sha256,
            expected_query_sha256=query_sha256,
            expected_runner_command_sha256=runner_command_sha256,
        )

    def _produce_artifact(
        self,
        case: UnderstandingBenchmarkCase,
        worktree: Path,
        *,
        imported_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.manifest.runner.type == "import":
            assert case.artifact is not None
            value = imported_payload or self._load_import_payload(case)
            nested = value.get("understanding")
            artifact = nested if isinstance(nested, dict) else value
            return dict(artifact)

        if self.manifest.runner.type == "myagent":
            assert self.provider is not None
            config = load_effective_config(worktree, include_project_config=False)
            config = _benchmark_runtime_config(
                config,
                critic=self.manifest.runner.critic,
                release_gate=self.manifest.release_gate,
                expected_model=self.manifest.model,
                executor_model_config=_provider_model_config(self.provider),
                reviewer_model_config=_provider_model_config(self.reviewer_provider),
                comparison_track=self.manifest.comparison_track,
                require_distinct_reviewer=self.require_distinct_reviewer,
            )
            reviewer = (
                self.reviewer_provider
                if self.manifest.runner.critic
                else None
            )
            runtime = AgentRuntime(
                config,
                self.provider,
                reviewer_provider=reviewer,
            )
            try:
                result = runtime.run(
                    case.task,
                    TaskMode.BOUNDED,
                    investigation_only=True,
                )
                if result.state != RuntimeState.COMPLETE:
                    raise ConfigError(result.message)
                latest = runtime.store.latest_understanding(result.task_id)
                if latest is None:
                    raise ConfigError("MyAgent investigation produced no Understanding Artifact")
                artifact = dict(latest["artifact"])
                _require_verified_benchmark_artifact(
                    artifact,
                    strict=self.manifest.runner.critic or self.manifest.release_gate,
                )
                return artifact
            finally:
                runtime.close()

        storage = worktree / ".agent"
        storage.mkdir(exist_ok=True)
        workspace = Workspace(worktree, DEFAULT_PROTECTED_PATHS)
        index = CodeIndex(
            storage / "understanding-benchmark.db",
            workspace,
            max_file_bytes=1_000_000,
        )
        try:
            return build_understanding_artifact(
                case.task, index, workspace, query=case.query
            )
        finally:
                index.close()

    def _load_import_payload(self, case: UnderstandingBenchmarkCase) -> dict[str, Any]:
        assert case.artifact is not None
        try:
            value = json.loads(case.artifact.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(
                f"Cannot load imported artifact {case.artifact}: {exc}"
            ) from exc
        if not isinstance(value, dict):
            raise ConfigError(f"Imported artifact must be an object: {case.artifact}")
        return value

    def _validate_case(self, case: UnderstandingBenchmarkCase) -> None:
        if not case.repository.is_dir():
            raise ConfigError(f"Benchmark repository does not exist: {case.repository}")
        if self.git_executable is None:
            raise ConfigError("Git executable is unavailable outside benchmark repositories")
        if case.artifact is not None and not case.artifact.is_file():
            raise ConfigError(f"Imported artifact does not exist: {case.artifact}")
        if self.manifest.runner.type == "external":
            command = self.manifest.runner.command
            if command is None:
                raise ConfigError("External understanding runner requires a command")
            placeholders = {
                match
                for argument in command.args
                for match in re.findall(r"\{([A-Za-z0-9_]+)\}", argument)
            }
            required = {
                "workspace",
                "task",
                "query",
                "model",
                "base_ref",
                "result",
                "transcript",
            }
            missing = sorted(required - placeholders)
            if missing:
                raise ConfigError(
                    "External understanding runner command is missing placeholders: "
                    + ", ".join(missing)
                )
            if resolve_executable(
                command.program,
                excluded_roots=(case.repository,),
            ) is None:
                raise ConfigError(
                    "External understanding runner executable is unavailable outside "
                    f"the benchmark repository: {command.program}"
                )
        completed = subprocess.run(
            [
                self.git_executable,
                "-C",
                str(case.repository),
                "rev-parse",
                "--verify",
                f"{case.base_ref}^{{commit}}",
            ],
            cwd=case.repository,
            env=_benchmark_environment(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
            check=False,
        )
        resolved = completed.stdout.decode("ascii", errors="ignore").strip().lower()
        if completed.returncode != 0 or resolved != case.base_ref:
            raise ConfigError(f"Invalid base_ref {case.base_ref!r} for {case.repository}")


def _load_external_understanding_result(
    result_path: Path,
    *,
    transcript_path: Path,
    process: ProcessResult,
    expected_system: str,
    expected_model: str,
    expected_base_ref: str,
    expected_task_sha256: str,
    expected_query_sha256: str,
    expected_runner_command_sha256: str,
) -> dict[str, Any]:
    try:
        value = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(
            f"External understanding runner did not produce a valid result file: {exc}"
        ) from exc
    if not isinstance(value, dict):
        raise ConfigError("External understanding result must be a JSON object")
    expected = {
        "protocol": UNDERSTANDING_EXTERNAL_RUNNER_PROTOCOL,
        "system": expected_system,
        "model": expected_model,
        "base_ref": expected_base_ref,
        "task_sha256": expected_task_sha256,
        "query_sha256": expected_query_sha256,
    }
    for field, expected_value in expected.items():
        actual = str(value.get(field, "")).strip()
        if field in {"system", "base_ref", "task_sha256", "query_sha256"}:
            actual = actual.lower()
        if actual != expected_value:
            raise ConfigError(
                "External understanding result identity mismatch: "
                f"{field} expected={expected_value!r}, reported={actual!r}"
            )
    endpoint_fingerprint = str(
        value.get("endpoint_configuration_sha256", "")
    ).strip().lower()
    if not _is_sha256(endpoint_fingerprint):
        raise ConfigError(
            "External understanding result requires endpoint_configuration_sha256"
        )
    artifact = value.get("understanding")
    if not isinstance(artifact, dict):
        raise ConfigError("External understanding result requires an understanding object")
    usage = {
        key: _external_nonnegative_int(value, key)
        for key in ("model_calls", "prompt_tokens", "completion_tokens")
    }
    evidence = value.get("adapter_evidence")
    if not isinstance(evidence, dict):
        raise ConfigError("External understanding result requires adapter_evidence")
    if evidence.get("protocol") != UNDERSTANDING_EXTERNAL_EVIDENCE_PROTOCOL:
        raise ConfigError(
            "External understanding adapter_evidence.protocol must be "
            f"{UNDERSTANDING_EXTERNAL_EVIDENCE_PROTOCOL}"
        )
    if evidence.get("read_only") is not True:
        raise ConfigError("External understanding runner must declare read_only=true")
    declared_transcript = Path(str(evidence.get("transcript", "")))
    if not declared_transcript.is_absolute():
        declared_transcript = result_path.parent / declared_transcript
    if os.path.normcase(str(declared_transcript.resolve())) != os.path.normcase(
        str(transcript_path.resolve())
    ):
        raise ConfigError(
            "External understanding transcript is not the path assigned by the runner"
        )
    expected_digest = str(evidence.get("transcript_sha256", "")).strip().lower()
    if not _is_sha256(expected_digest) or _file_sha256(transcript_path) != expected_digest:
        raise ConfigError("External understanding transcript SHA-256 does not match")
    events, invalid_lines = load_json_events(transcript_path)
    if invalid_lines != 0 or int(evidence.get("invalid_json_lines", -1)) != 0:
        raise ConfigError("External understanding transcript contains invalid JSON lines")
    if not events or int(evidence.get("event_count", -1)) != len(events):
        raise ConfigError("External understanding transcript event_count does not match")
    _replay_external_understanding_transcript(
        events,
        artifact=artifact,
        expected_system=expected_system,
        expected_model=expected_model,
        expected_base_ref=expected_base_ref,
        expected_task_sha256=expected_task_sha256,
        expected_query_sha256=expected_query_sha256,
        endpoint_fingerprint=endpoint_fingerprint,
    )
    normalized_evidence = {
        "protocol": UNDERSTANDING_EXTERNAL_EVIDENCE_PROTOCOL,
        "read_only": True,
        "endpoint_configuration_sha256": endpoint_fingerprint,
        "task_sha256": expected_task_sha256,
        "query_sha256": expected_query_sha256,
        "runner_command_sha256": expected_runner_command_sha256,
        "transcript": str(transcript_path.resolve()),
        "transcript_sha256": expected_digest,
        "event_count": len(events),
        "invalid_json_lines": 0,
        "duration_seconds": process.duration_seconds,
        "runner_process": asdict(process),
    }
    return {
        "understanding": artifact,
        "usage": usage,
        "evidence": normalized_evidence,
    }


def _replay_external_understanding_transcript(
    events: list[dict[str, Any]],
    *,
    artifact: dict[str, Any],
    expected_system: str,
    expected_model: str,
    expected_base_ref: str,
    expected_task_sha256: str,
    expected_query_sha256: str,
    endpoint_fingerprint: str,
) -> None:
    metadata_events = [item for item in events if item.get("type") == "run_metadata"]
    metadata = metadata_events[0] if len(metadata_events) == 1 else None
    expected_metadata = {
        "system": expected_system,
        "model": expected_model,
        "base_ref": expected_base_ref,
        "task_sha256": expected_task_sha256,
        "query_sha256": expected_query_sha256,
        "endpoint_configuration_sha256": endpoint_fingerprint,
    }
    if events[0] is not metadata or not isinstance(metadata, dict) or any(
        str(metadata.get(key, "")).strip().lower()
        != (value.lower() if key != "model" else value)
        for key, value in expected_metadata.items()
    ):
        raise ConfigError(
            "External understanding transcript metadata is missing or misbound"
        )
    tool_calls: dict[str, tuple[int, str]] = {}
    tool_results: set[str] = set()
    for index, item in enumerate(events[1:-1], start=1):
        event_type = item.get("type")
        if event_type not in {"tool_call", "tool_result"}:
            continue
        call_id = str(item.get("call_id", "")).strip()
        tool_name = str(item.get("name", "")).strip()
        if not call_id or not tool_name:
            raise ConfigError(
                "External understanding tool evidence requires call_id and name"
            )
        if event_type == "tool_call":
            if call_id in tool_calls or call_id in tool_results:
                raise ConfigError(
                    "External understanding transcript contains a duplicate call_id"
                )
            tool_calls[call_id] = (index, tool_name)
            continue
        call = tool_calls.get(call_id)
        if call is None or call_id in tool_results or call[0] >= index:
            raise ConfigError(
                "External understanding tool_result is not paired with a prior tool_call"
            )
        if call[1] != tool_name:
            raise ConfigError(
                "External understanding tool_result name does not match its tool_call"
            )
        tool_results.add(call_id)
    if not tool_calls or set(tool_calls) != tool_results:
        raise ConfigError(
            "External understanding transcript must pair every tool_call with one tool_result"
        )
    result_events = [
        item for item in events if item.get("type") == "understanding_result"
    ]
    if (
        len(result_events) != 1
        or events[-1] is not result_events[0]
        or result_events[0].get("understanding") != artifact
    ):
        raise ConfigError(
            "External understanding transcript does not replay the scored artifact"
        )


def _external_nonnegative_int(value: dict[str, Any], key: str) -> int:
    result = value.get(key)
    if not isinstance(result, int) or isinstance(result, bool) or result < 0:
        raise ConfigError(
            f"External understanding result {key} must be a non-negative integer"
        )
    return result


def _external_runner_command_sha256(
    command: ProcessSpec, *, excluded_roots: tuple[Path, ...]
) -> str:
    resolved = resolve_executable(command.program, excluded_roots=excluded_roots)
    if resolved is None:
        raise ConfigError(
            "External understanding runner executable cannot be fingerprinted: "
            f"{command.program}"
        )
    file_inputs: list[dict[str, str]] = []
    for argument in command.args:
        if "{" in argument or "}" in argument:
            continue
        candidate = Path(argument)
        if not candidate.is_absolute() or not candidate.is_file():
            continue
        file_inputs.append(
            {
                "argument": argument,
                "sha256": _file_sha256(candidate.resolve()),
            }
        )
    payload = {
        "program_sha256": _file_sha256(Path(resolved)),
        "args": list(command.args),
        "file_inputs": file_inputs,
    }
    encoded = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_pristine_external_worktree(
    worktree: Path,
    git_executable: str | None,
    *,
    expected_base_ref: str,
) -> None:
    if git_executable is None:
        raise ConfigError("Git is unavailable for external runner integrity checks")
    environment = _benchmark_environment()
    commands = (
        ("status", "--porcelain", "--untracked-files=all"),
        ("ls-files", "--others", "--ignored", "--exclude-standard", "-z"),
    )
    for command in commands:
        completed = subprocess.run(
            [git_executable, "-C", str(worktree), *command],
            cwd=worktree,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
            check=False,
        )
        if completed.returncode != 0:
            raise ConfigError(
                completed.stderr.decode("utf-8", errors="replace").strip()
                or "Cannot verify external understanding worktree integrity"
            )
        if completed.stdout:
            raise ConfigError(
                "External understanding runner modified or created workspace files"
            )
    head = subprocess.run(
        [git_executable, "-C", str(worktree), "rev-parse", "HEAD"],
        cwd=worktree,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30,
        check=False,
    )
    actual = head.stdout.decode("ascii", errors="ignore").strip().lower()
    if head.returncode != 0 or actual != expected_base_ref:
        raise ConfigError("External understanding runner changed the pinned Git baseline")


def _provider_endpoint_configuration_sha256(
    provider: ModelProvider | None,
) -> str | None:
    current: Any = provider
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        config = getattr(current, "config", None)
        base_url = getattr(config, "base_url", None)
        if isinstance(base_url, str) and base_url.strip():
            try:
                normalized = canonical_model_endpoint(base_url)
            except ValueError:
                return None
            return hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        current = getattr(current, "provider", None)
    return None


def _provider_model_config(provider: ModelProvider | None) -> Any | None:
    current: Any = provider
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        config = getattr(current, "config", None)
        if config is not None and all(
            hasattr(config, name) for name in ("provider", "base_url", "model")
        ):
            return config
        current = getattr(current, "provider", None)
    return None


def _provider_model_name(provider: ModelProvider | None) -> str | None:
    current: Any = provider
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        selected = getattr(current, "selected_model", None)
        if isinstance(selected, str) and selected.strip():
            return selected.strip()
        current = getattr(current, "provider", None)
    config = _provider_model_config(provider)
    model = getattr(config, "model", None)
    return str(model).strip() if isinstance(model, str) and model.strip() else None


def _model_provider_identity(
    provider: ModelProvider | None,
    model: str | None,
) -> tuple[str, str, str] | None:
    config = _provider_model_config(provider)
    endpoint_sha256 = _provider_endpoint_configuration_sha256(provider)
    provider_name = getattr(config, "provider", None)
    selected_model = model or _provider_model_name(provider)
    if (
        not isinstance(provider_name, str)
        or not provider_name.strip()
        or not _is_sha256(endpoint_sha256)
        or not isinstance(selected_model, str)
        or not selected_model.strip()
    ):
        return None
    return provider_name.strip(), endpoint_sha256, selected_model.strip()


def _benchmark_runtime_config(
    config: AgentConfig,
    *,
    critic: bool,
    release_gate: bool,
    expected_model: str | None = None,
    executor_model_config: Any | None = None,
    reviewer_model_config: Any | None = None,
    comparison_track: str = "harness",
    require_distinct_reviewer: bool = False,
) -> AgentConfig:
    """Apply benchmark policy to the isolated MyAgent runtime.

    A manifest asking for an independent critic must exercise the same strict
    semantic duties as a release run. Otherwise the benchmark would count a
    critic call while allowing the primary investigator to skip the task-type
    checklist that the product claims to enforce.
    """
    pinned_model = expected_model or config.models.model
    reviewer_model = (
        getattr(reviewer_model_config, "model", None)
        or pinned_model
    )
    models = replace(config.models, model=pinned_model, review_model=None)
    if executor_model_config is not None:
        models = replace(
            models,
            provider=executor_model_config.provider,
            base_url=executor_model_config.base_url,
            model=pinned_model,
            api_key_env=executor_model_config.api_key_env,
            ca_bundle=executor_model_config.ca_bundle,
            timeout_seconds=executor_model_config.timeout_seconds,
        )
    config = replace(
        config,
        models=replace(
            models,
            fast_model=None,
            bounded_model=None,
            deep_model=None,
        ),
        review=replace(
            config.review,
            model=reviewer_model if critic else None,
            require_distinct_model=(
                bool(release_gate and comparison_track == "product")
                or require_distinct_reviewer
            ),
        ),
    )
    if not critic and not release_gate:
        # The manifest's critic flag is an experimental variable. Production
        # defaults must not silently turn the baseline runner into a critic run
        # or require a reviewer that this runner intentionally does not create.
        return replace(
            config,
            review=replace(
                config.review,
                enabled=False,
                require_independent_tool_query=False,
            ),
            release=replace(config.release, enabled=False),
            strict_task_analysis=False,
            require_independent_critic=False,
        )
    review = config.review
    if critic:
        review = replace(
            review,
            enabled=True,
            require_independent_tool_query=True,
        )
    return replace(
        config,
        review=review,
        release=replace(
            config.release,
            enabled=bool(config.release.enabled or release_gate),
        ),
        strict_task_analysis=bool(
            config.strict_task_analysis or critic or release_gate
        ),
        require_independent_critic=bool(
            config.require_independent_critic or critic
        ),
    )


class _PinnedBenchmarkProvider(ModelProvider):
    """Prevent task-mode routing from changing the manifest model identity."""

    def __init__(self, provider: ModelProvider, expected_model: str) -> None:
        selected = getattr(provider, "selected_model", None)
        if selected is not None and str(selected) != expected_model:
            raise ConfigError(
                "Understanding benchmark provider model does not match the manifest: "
                f"manifest={expected_model!r}, provider={str(selected)!r}"
            )
        self.provider = provider
        self.expected_model = expected_model

    @property
    def selected_model(self) -> str:
        return self.expected_model

    def select_mode(self, mode: str) -> str:
        if mode not in {"fast", "bounded", "deep"}:
            raise ValueError("mode must be fast, bounded, or deep")
        return self.expected_model

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelResponse:
        return self.provider.complete(messages, tools)


def _require_verified_benchmark_artifact(
    artifact: dict[str, Any], *, strict: bool
) -> None:
    """Fail closed when a release/critic run did not reach Verified Understanding."""
    if not strict:
        return
    if artifact.get("verified") is not True:
        raise ConfigError(
            "Release/critic understanding benchmark requires a verified artifact"
        )
    if artifact.get("critic_verdict") != "pass":
        raise ConfigError(
            "Release/critic understanding benchmark requires critic_verdict=pass"
        )


def _benchmark_policy_snapshot(
    *,
    critic: bool,
    release_gate: bool,
) -> dict[str, bool]:
    return {
        "strict_task_analysis": bool(critic or release_gate),
        "independent_critic_required": bool(critic),
        "independent_tool_query_required": bool(critic),
        "directional_relationship_query_required": bool(release_gate and critic),
    }


def score_understanding_artifact(
    artifact: dict[str, Any], ground_truth: UnderstandingGroundTruth
) -> dict[str, Any]:
    boundary_audit = _audit_event_boundaries(artifact)
    predicted_relationships = _canonicalize_alias_relationships(
        _artifact_relationships_from_artifact(artifact), ground_truth.relationships
    )
    explicit_predicted_symbols = {
        str(item.get("qualified_name", ""))
        for item in [
            *artifact.get("definitions", []),
            *artifact.get("entry_points", []),
            *artifact.get("related_symbols", []),
            # Semantic nodes are first-class graph symbols for state, event,
            # database, cache, and configuration relationships.  Omitting
            # them here would make the scorer disagree with the artifact's
            # own graph and systematically under-report relevant-symbol
            # recall for cross-layer tasks.
            *artifact.get("semantic_nodes", []),
        ]
        if isinstance(item, dict) and item.get("qualified_name")
    }
    predicted_symbols = set(explicit_predicted_symbols)
    predicted_symbols.update(
        str(item.get("qualified_name", ""))
        for item in artifact.get("file_nodes", [])
        if isinstance(item, dict) and item.get("qualified_name")
    )
    predicted_symbols.update(
        endpoint
        for relationship in predicted_relationships
        for endpoint in (relationship.src_symbol, relationship.dst_symbol)
        if endpoint
    )
    if "forward_execution_paths" in artifact:
        # New artifacts make the directional field authoritative, including
        # an explicit empty list.
        execution_source = artifact["forward_execution_paths"]
    elif artifact.get("execution_paths"):
        execution_source = artifact["execution_paths"]
    else:
        # Preserve the legacy scorer for artifacts that only expose structured
        # relationship fields such as api_paths/state_writes.
        execution_source = predicted_relationships
    raw_execution_candidates = (
        _artifact_relationships(execution_source)
        if not isinstance(execution_source, frozenset)
        else execution_source
    )
    execution_candidates = _canonicalize_alias_relationships(
        raw_execution_candidates, ground_truth.execution_paths
    )
    predicted_execution = frozenset(
        item for item in execution_candidates if item.edge_type in EXECUTION_EDGE_TYPES
    )
    if "forward_execution_paths" in artifact:
        forward_source = artifact["forward_execution_paths"]
    elif artifact.get("execution_paths"):
        forward_source = artifact["execution_paths"]
    else:
        forward_source = predicted_relationships
    raw_forward_candidates = (
        _artifact_relationships(forward_source)
        if not isinstance(forward_source, frozenset)
        else forward_source
    )
    forward_candidates = _canonicalize_alias_relationships(
        raw_forward_candidates, ground_truth.forward_execution_paths
    )
    predicted_forward = frozenset(
        item for item in forward_candidates if item.edge_type in EXECUTION_EDGE_TYPES
    )
    predicted_upstream = _canonicalize_alias_relationships(
        _artifact_relationships(artifact.get("upstream_callers", [])),
        ground_truth.upstream_callers,
    )
    predicted_state = frozenset(
        item
        for item in predicted_relationships
        if item.edge_type in STATE_EDGE_TYPES
    )
    predicted_tests = frozenset(_artifact_test_path(item) for item in artifact.get("tests", []))
    predicted_root_causes = _artifact_root_cause_ids(
        artifact.get("root_cause_hypotheses", [])
    )
    predicted_cross_layer = _artifact_path_truths(artifact.get("cross_layer_paths", []))
    expected_cross_layer = ground_truth.cross_layer_paths
    predicted_cross_layer = _canonicalize_paths(predicted_cross_layer, expected_cross_layer)
    predicted_readbacks = _artifact_behavioral_readbacks(
        # ``behavioral_flows`` is the current artifact spelling.  Keep the
        # older ``behavioral_readbacks`` spelling valid for imported/native
        # results so the specialised metric agrees with relationship claims.
        artifact.get("behavioral_flows", artifact.get("behavioral_readbacks", []))
    )
    expected_readbacks = ground_truth.behavioral_readbacks
    predicted_readbacks = _canonicalize_readbacks(predicted_readbacks, expected_readbacks)
    unsupported = predicted_relationships - ground_truth.relationships
    supported_symbols = set(ground_truth.symbols)
    supported_symbols.update(
        endpoint
        for relationship in ground_truth.relationships
        for endpoint in (relationship.src_symbol, relationship.dst_symbol)
        if endpoint
    )
    unsupported_symbols = _unsupported_symbol_claims(
        explicit_predicted_symbols, supported_symbols
    )
    unsupported_tests = predicted_tests - ground_truth.tests
    unsupported_root_causes = predicted_root_causes - ground_truth.root_cause_ids
    unsupported_relationship_rate = _unsupported_rate(
        unsupported, predicted_relationships
    )
    unsupported_symbol_rate = _unsupported_rate(
        unsupported_symbols, explicit_predicted_symbols
    )
    unsupported_test_rate = _unsupported_rate(unsupported_tests, predicted_tests)
    unsupported_root_cause_rate = _unsupported_rate(
        unsupported_root_causes, predicted_root_causes
    )
    missing_relationships = ground_truth.relationships - predicted_relationships
    missing_critical = ground_truth.critical_relationships - predicted_relationships
    missing_forward = ground_truth.forward_execution_paths - predicted_forward
    missing_upstream = ground_truth.upstream_callers - predicted_upstream
    critical_recall = _recall(
        ground_truth.critical_relationships, predicted_relationships
    )
    return {
        "symbol_recall": _recall(ground_truth.symbols, predicted_symbols),
        "relationship_recall": _recall(
            ground_truth.relationships, predicted_relationships
        ),
        "critical_relationship_recall": critical_recall,
        "critical_omission_rate": 1.0 - critical_recall,
        "execution_path_accuracy": _jaccard(
            ground_truth.execution_paths, predicted_execution
        ),
        "forward_path_recall": _recall(
            ground_truth.forward_execution_paths, predicted_forward
        ),
        "upstream_caller_recall": _recall(
            ground_truth.upstream_callers, predicted_upstream
        ),
        "state_flow_accuracy": _jaccard(ground_truth.state_flow, predicted_state),
        "test_mapping_accuracy": _jaccard(ground_truth.tests, predicted_tests),
        "root_cause_accuracy": _jaccard(
            ground_truth.root_cause_ids, predicted_root_causes
        ),
        "cross_layer_path_recall": _recall(expected_cross_layer, predicted_cross_layer),
        "cross_layer_path_accuracy": _jaccard(
            expected_cross_layer, predicted_cross_layer
        ),
        "behavioral_readback_recall": _recall(expected_readbacks, predicted_readbacks),
        "behavioral_readback_accuracy": _jaccard(
            expected_readbacks, predicted_readbacks
        ),
        "unsupported_relationship_claim_rate": unsupported_relationship_rate,
        "unsupported_symbol_claim_rate": unsupported_symbol_rate,
        "unsupported_test_claim_rate": unsupported_test_rate,
        "unsupported_root_cause_claim_rate": unsupported_root_cause_rate,
        "unsupported_claim_rate": max(
            unsupported_relationship_rate,
            unsupported_symbol_rate,
            unsupported_test_rate,
            unsupported_root_cause_rate,
        ),
        "expected_symbols": len(ground_truth.symbols),
        "predicted_symbols": len(predicted_symbols),
        "expected_relationships": len(ground_truth.relationships),
        "predicted_relationships": len(predicted_relationships),
        "unsupported_relationships": len(unsupported),
        "missing_relationships": _relationship_dicts(missing_relationships),
        "unsupported_relationship_claims": _relationship_dicts(unsupported),
        "unsupported_symbols": sorted(unsupported_symbols),
        "unsupported_test_mappings": sorted(unsupported_tests),
        "unsupported_root_causes": sorted(unsupported_root_causes),
        "expected_critical_relationships": len(ground_truth.critical_relationships),
        "expected_execution_paths": len(ground_truth.execution_paths),
        "missing_critical_relationship_count": len(missing_critical),
        "missing_critical_relationships": _relationship_dicts(missing_critical),
        "expected_forward_paths": len(ground_truth.forward_execution_paths),
        "predicted_forward_paths": len(predicted_forward),
        "missing_forward_paths": _relationship_dicts(missing_forward),
        "expected_upstream_callers": len(ground_truth.upstream_callers),
        "predicted_upstream_callers": len(predicted_upstream),
        "missing_upstream_callers": _relationship_dicts(missing_upstream),
        "expected_root_causes": len(ground_truth.root_cause_ids),
        "expected_state_flow": len(ground_truth.state_flow),
        "expected_tests": len(ground_truth.tests),
        "predicted_root_causes": len(predicted_root_causes),
        "expected_cross_layer_paths": len(expected_cross_layer),
        "predicted_cross_layer_paths": len(predicted_cross_layer),
        "expected_behavioral_readbacks": len(expected_readbacks),
        "predicted_behavioral_readbacks": len(predicted_readbacks),
        "model_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "unresolved_endpoint_count": boundary_audit["unresolved_endpoint_count"],
        "resolved_event_boundary_count": boundary_audit["resolved_event_boundary_count"],
        "resolved_state_boundary_count": boundary_audit.get("resolved_state_boundary_count", 0),
        "unresolved_boundary_audit_passed": boundary_audit["passed"],
        "unresolved_boundary_audit_errors": boundary_audit["errors"],
    }


def _audit_event_boundaries(artifact: dict[str, Any]) -> dict[str, Any]:
    """Validate dynamic event-boundary claims without trusting model prose.

    Legacy artifacts omit both fields and remain readable. Once either field is
    present, the records must be structured and every resolution must identify
    an indexed unresolved endpoint exactly. This mirrors the runtime gate while
    keeping benchmark scoring independent from a live workspace.
    """
    unresolved = artifact.get("unresolved_endpoints", [])
    resolved = artifact.get("resolved_event_boundaries", [])
    resolved_state = artifact.get("resolved_state_boundaries", [])
    errors: list[str] = []
    if not isinstance(unresolved, list):
        errors.append("unresolved_endpoints must be an array")
        unresolved = []
    if not isinstance(resolved, list):
        errors.append("resolved_event_boundaries must be an array")
        resolved = []
    if not isinstance(resolved_state, list):
        errors.append("resolved_state_boundaries must be an array")
        resolved_state = []

    def identity(value: Any) -> tuple[str, str, int] | None:
        if not isinstance(value, dict):
            return None
        endpoint = str(value.get("endpoint", "")).strip()
        file_path = str(value.get("file_path", "")).replace("\\", "/").strip()
        try:
            line = int(value.get("line", 0))
        except (TypeError, ValueError):
            line = 0
        return (endpoint, file_path, line) if endpoint and file_path and line > 0 else None

    unresolved_ids: set[tuple[str, str, int]] = set()
    unresolved_state_ids: set[tuple[str, str, int]] = set()
    for index, item in enumerate(unresolved, 1):
        current = identity(item)
        if current is None:
            errors.append(f"unresolved_endpoints[{index}] needs endpoint, file_path, and positive line")
            continue
        edge_type = str(item.get("edge_type", "")).strip().upper() if isinstance(item, dict) else ""
        if edge_type not in {"UNRESOLVED_EVENT", "UNRESOLVED_STATE"}:
            errors.append(f"unresolved_endpoints[{index}] must use edge_type=UNRESOLVED_EVENT or UNRESOLVED_STATE")
            continue
        (unresolved_state_ids if edge_type == "UNRESOLVED_STATE" else unresolved_ids).add(current)

    resolved_ids: set[tuple[str, str, int]] = set()
    symbols: set[str] = set()
    for field in (
        "entry_points", "related_symbols", "semantic_nodes", "relationships",
        "execution_paths", "forward_execution_paths", "upstream_callers",
    ):
        values = artifact.get(field, [])
        if not isinstance(values, list):
            continue
        for value in values:
            if not isinstance(value, dict):
                continue
            for key in ("qualified_name", "src_symbol", "dst_symbol"):
                candidate = str(value.get(key, "")).strip()
                if candidate:
                    symbols.add(candidate)
    evidence_paths = {
        current[1] for current in unresolved_ids | unresolved_state_ids
    }
    evidence_paths.update(
        str(
            item.get("file_path", item.get("path", ""))
            if isinstance(item, dict)
            else item
        ).replace("\\", "/").strip()
        for item in artifact.get("affected_components", [])
        if str(
            item.get("file_path", item.get("path", ""))
            if isinstance(item, dict)
            else item
        ).strip()
    )
    evidence_paths.update(
        str(
            item.get("file_path", item.get("path", ""))
            if isinstance(item, dict)
            else item
        ).replace("\\", "/").strip()
        for item in artifact.get("supporting_components", [])
        if str(
            item.get("file_path", item.get("path", ""))
            if isinstance(item, dict)
            else item
        ).strip()
    )
    for index, item in enumerate(resolved, 1):
        current = identity(item)
        label = f"resolved_event_boundaries[{index}]"
        if current is None:
            errors.append(f"{label} needs endpoint, file_path, and positive line")
            continue
        if current in resolved_ids:
            errors.append(f"{label} duplicates an earlier resolution")
        resolved_ids.add(current)
        if current not in unresolved_ids:
            errors.append(f"{label} does not match an indexed unresolved endpoint")
        if not str(item.get("resolution", "")).strip():
            errors.append(f"{label} needs a non-empty resolution")
        evidence = item.get("evidence", [])
        if not isinstance(evidence, list) or not any(str(value).strip() for value in evidence):
            errors.append(f"{label} needs evidence")
            continue
        valid_evidence = False
        for raw in evidence:
            reference = str(raw).strip()
            if not reference:
                continue
            if _benchmark_symbol_reference_resolves(reference, symbols):
                valid_evidence = True
                break
            match = re.fullmatch(r"(.+):(\d+)", reference)
            if match and match.group(1).replace("\\", "/").strip() in evidence_paths:
                valid_evidence = int(match.group(2)) > 0
                if valid_evidence:
                    break
        if not valid_evidence:
            errors.append(f"{label} evidence must resolve to an indexed symbol or path:line")

    remaining = unresolved_ids - resolved_ids
    resolved_state_ids: set[tuple[str, str, int]] = set()
    for index, item in enumerate(resolved_state, 1):
        current = identity(item)
        label = f"resolved_state_boundaries[{index}]"
        if current is None:
            errors.append(f"{label} needs endpoint, file_path, and positive line")
            continue
        if current in resolved_state_ids:
            errors.append(f"{label} duplicates an earlier resolution")
        resolved_state_ids.add(current)
        if current not in unresolved_state_ids:
            errors.append(f"{label} does not match an indexed unresolved state endpoint")
        if not str(item.get("resolution", "")).strip():
            errors.append(f"{label} needs a non-empty resolution")
        evidence = item.get("evidence", [])
        if not isinstance(evidence, list) or not any(str(value).strip() for value in evidence):
            errors.append(f"{label} needs evidence")
            continue
        valid_evidence = False
        for raw in evidence:
            reference = str(raw).strip()
            if _benchmark_symbol_reference_resolves(reference, symbols):
                valid_evidence = True
                break
            match = re.fullmatch(r"(.+):(\d+)", reference)
            if match and match.group(1).replace("\\", "/").strip() in evidence_paths and int(match.group(2)) > 0:
                valid_evidence = True
                break
        if not valid_evidence:
            errors.append(f"{label} evidence must resolve to an indexed symbol or path:line")
    remaining_state = unresolved_state_ids - resolved_state_ids
    if remaining:
        errors.append("understanding contains unresolved event boundaries")
    if remaining_state:
        errors.append("understanding contains unresolved state boundaries")
    return {
        "passed": not errors,
        "unresolved_endpoint_count": len(unresolved_ids) + len(unresolved_state_ids),
        "resolved_event_boundary_count": len(resolved_ids),
        "resolved_state_boundary_count": len(resolved_state_ids),
        "remaining_unresolved_endpoint_count": len(remaining) + len(remaining_state),
        "errors": errors,
    }


def _benchmark_symbol_reference_resolves(reference: str, symbols: set[str]) -> bool:
    if reference in symbols:
        return True
    if not reference or "." in reference:
        return False
    return sum(symbol.rsplit(".", 1)[-1] == reference for symbol in symbols) == 1


def write_understanding_benchmark_result(
    result: dict[str, Any], output_path: str | Path
) -> Path:
    path = Path(output_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary, path)
    return path


def compare_understanding_benchmark_results(
    report_paths: Iterable[str | Path], *, release_claim: bool = False
) -> dict[str, Any]:
    paths = [Path(item).resolve() for item in report_paths]
    if len(paths) < 2:
        raise ConfigError("Understanding benchmark comparison requires at least two reports")
    loaded: list[tuple[Path, dict[str, Any]]] = []
    for path in paths:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Cannot load understanding benchmark result {path}: {exc}") from exc
        if not isinstance(value, dict) or value.get("benchmark") != "understanding":
            raise ConfigError(f"Not an understanding benchmark result: {path}")
        loaded.append((path, value))
    tracks = {
        str(value.get("comparison_track", "")).strip().lower()
        for _path, value in loaded
    }
    if len(tracks) != 1 or "" in tracks or next(iter(tracks), "") not in {
        "harness",
        "product",
    }:
        raise ConfigError("Understanding reports must use the same comparison_track")
    track = next(iter(tracks))
    fingerprints = {str(value.get("suite_fingerprint", "")) for _path, value in loaded}
    if len(fingerprints) != 1 or "" in fingerprints:
        raise ConfigError(
            "Understanding reports must contain the same suite_fingerprint"
        )
    metric_versions = {
        str(value.get("metric_definition_version", "")) for _path, value in loaded
    }
    if len(metric_versions) != 1 or "" in metric_versions:
        raise ConfigError(
            "Understanding reports must use the same metric_definition_version"
        )
    models = {str(value.get("model", "")).strip() for _path, value in loaded}
    if track == "harness" and (len(models) != 1 or "" in models):
        raise ConfigError("Harness understanding reports must use exactly the same model")
    systems = [str(value.get("system", "")).strip().lower() for _path, value in loaded]
    if (
        any(item not in {"myagent", "claude-code", "codex", "hermes", "other"}
            for item in systems)
        or len(systems) != len(set(systems))
    ):
        raise ConfigError("Understanding comparison requires distinct, named systems")
    validate_comparison_topology(track, systems, benchmark="understanding benchmark")
    case_sets: list[set[str]] = []
    for path, value in loaded:
        if not isinstance(value.get("results"), list) or any(
            not isinstance(item, dict) for item in value["results"]
        ):
            raise ConfigError(
                f"Understanding report results must contain only objects: {path}"
            )
        case_sets.append(
            {str(item.get("case", "")) for item in value["results"]}
        )
        result_cases = [
            str(item.get("case", "")).strip()
            for item in value.get("results", [])
        ]
        if any(not item for item in result_cases) or len(result_cases) != len(set(result_cases)):
            raise ConfigError(
                f"Understanding report results must contain one non-empty row per case: {path}"
            )
    if any(items != case_sets[0] for items in case_sets[1:]):
        raise ConfigError("Understanding reports must contain the same case set")
    base_ref_maps = [
        result_base_ref_map(value.get("results"), include_trial=False)
        for _path, value in loaded
    ]
    result_baselines_verified = (
        all(item is not None for item in base_ref_maps)
        and all(item == base_ref_maps[0] for item in base_ref_maps[1:])
    )
    commit_maps = [result_commit_map(value.get("results"), include_trial=False) for _path, value in loaded]
    result_commits_verified = (
        all(item is not None for item in commit_maps)
        and all(item == commit_maps[0] for item in commit_maps[1:])
    ) if any(commit_maps) else False
    endpoint_fingerprint_values = [
        str(value.get("runner", {}).get("configuration", {}).get(
            "endpoint_configuration_sha256", ""
        )).strip().lower()
        if isinstance(value.get("runner"), dict)
        and isinstance(value["runner"].get("configuration"), dict)
        else ""
        for _path, value in loaded
    ]
    endpoint_fingerprints = set(endpoint_fingerprint_values)
    endpoint_configurations_verified = (
        track != "harness"
        or (
            len(endpoint_fingerprints) == 1
            and "" not in endpoint_fingerprints
            and all(_is_sha256(item) for item in endpoint_fingerprint_values)
        )
    )
    release_ready = (
        len(case_sets[0]) >= 20
        and not (track == "harness" and any(
            system in {"codex", "claude-code"} for system in systems
        ))
        and all(value.get("release_gate") is True for _path, value in loaded)
        and all(_understanding_report_identity_valid(value) for _path, value in loaded)
        and next(iter(metric_versions)) == UNDERSTANDING_METRIC_DEFINITION_VERSION
        and all(
            _release_understanding_runner_valid(value, report_path=path)
            for path, value in loaded
        )
        and all(
            _understanding_report_aggregate_valid(value)
            for _path, value in loaded
        )
        and all(
            _understanding_corpus_evidence_valid(
                value.get("corpus_evidence"), len(case_sets[index])
            )
            for index, (_path, value) in enumerate(loaded)
        )
        and corpus_evidence_sets_match(
            [value.get("corpus_evidence") for _path, value in loaded]
        )
        and result_baselines_verified
        and result_commits_verified
        and endpoint_configurations_verified
        and all(
            _understanding_applicability_map(value)
            == _understanding_applicability_map(loaded[0][1])
            for _path, value in loaded[1:]
        )
    )
    corpus_evidence = next(
        (
            value.get("corpus_evidence")
            for _path, value in loaded
            if isinstance(value.get("corpus_evidence"), dict)
        ),
        None,
    )
    claim_scope = (
        str(corpus_evidence.get("claim_scope", "")).strip().lower()
        if isinstance(corpus_evidence, dict)
        else ""
    )
    scope_coverage = (
        corpus_evidence.get("claim_scope_coverage")
        if isinstance(corpus_evidence, dict)
        else None
    )
    full_product_scope_ready = (
        claim_scope == "full_product"
        and isinstance(scope_coverage, dict)
        and bool(scope_coverage.get("satisfied"))
    )
    if release_claim and track == "harness" and not endpoint_configurations_verified:
        raise ConfigError(
            "Release understanding comparison on the Harness track requires every "
            "report to use the same verified model endpoint configuration"
        )
    if release_claim and not release_ready:
        raise ConfigError(
            "Release understanding comparison requires current release-gated reports "
            "with at least 20 cases, audited corpus provenance, and identical "
            "per-result Git baselines"
        )
    claim_systems = {
        str(value.get("system", "")).strip().lower(): _result_metric_series(
            value.get("results", []), _UNDERSTANDING_CLAIM_DIRECTIONS
        )
        for _path, value in loaded
    }
    claim_assessment = assess_paired_superiority(
        systems=claim_systems,
        metric_directions=_UNDERSTANDING_CLAIM_DIRECTIONS,
        primary_metrics=_UNDERSTANDING_PRIMARY_CLAIM_METRICS,
        evidence_ready=release_ready and full_product_scope_ready,
        observation_unit="case",
    )
    return {
        "benchmark": "understanding",
        "comparison_track": track,
        "model": next(iter(models)) if track == "harness" else None,
        "input_reports": [
            {
                "path": str(path),
                "sha256": _file_sha256(path),
                "system": str(value.get("system", "")).strip().lower(),
                "model": value.get("model"),
            }
            for path, value in loaded
        ],
        "suite_fingerprint": next(iter(fingerprints)),
        "corpus_evidence": corpus_evidence,
        "claim_scope": claim_scope or None,
        "claim_scope_coverage": scope_coverage,
        "full_product_scope_ready": full_product_scope_ready,
        "metric_definition_version": next(iter(metric_versions)),
        "cases": len(case_sets[0]),
        "result_baselines_verified": result_baselines_verified,
        "result_commits_verified": result_commits_verified,
        "endpoint_configurations_verified": endpoint_configurations_verified,
        "release_ready": release_ready,
        "claim_assessment": claim_assessment,
        "systems": [
            {
                "system": value["system"],
                "model": value.get("model"),
                "report": str(path),
                "aggregate": value.get("aggregate", {}),
            }
            for path, value in loaded
        ],
    }


def _understanding_report_identity_valid(report: dict[str, Any]) -> bool:
    model = str(report.get("model", "")).strip()
    system = str(report.get("system", "")).strip().lower()
    fingerprint = str(report.get("suite_fingerprint", "")).strip()
    return bool(model and system and fingerprint)


def _understanding_corpus_evidence_valid(
    value: Any, expected_cases: int
) -> bool:
    """Require the external ground-truth provenance on release reports too."""
    if not corpus_evidence_matches(value, expected_cases):
        return False
    return (
        isinstance(value, dict)
        and value.get("ground_truth_source_cases") == expected_cases
        and corpus_evidence_release_shape_matches(value, expected_cases)
    )


def _validate_release_ground_truth_provenance(
    case: dict[str, Any], manifest_directory: Path
) -> None:
    """Recheck exported human-review and external truth bindings at load time."""
    audit = case.get("corpus_audit")
    if not isinstance(audit, dict):
        raise ConfigError(
            "release_gate requires corpus_audit with independent ground-truth provenance"
        )

    prepared_by = str(audit.get("prepared_by", "")).strip()
    human_review = audit.get("human_review")
    if not isinstance(human_review, dict):
        raise ConfigError("release_gate requires corpus_audit.human_review")
    reviewer = str(human_review.get("reviewer", "")).strip()
    notes = str(human_review.get("notes", "")).strip()
    reviewed_at = str(human_review.get("reviewed_at", "")).strip()
    try:
        date.fromisoformat(reviewed_at)
    except ValueError as exc:
        raise ConfigError(
            "release_gate requires a valid corpus_audit.human_review.reviewed_at"
        ) from exc
    if not reviewer or not prepared_by or reviewer.casefold() == prepared_by.casefold():
        raise ConfigError(
            "release_gate requires a corpus_audit reviewer distinct from prepared_by"
        )
    if not notes:
        raise ConfigError("release_gate requires corpus_audit.human_review.notes")

    source = audit.get("ground_truth_source")
    if not isinstance(source, dict):
        raise ConfigError(
            "release_gate requires corpus_audit.ground_truth_source for every case"
        )
    source_path = Path(str(source.get("path", "")).strip())
    if not source_path.is_absolute():
        source_path = manifest_directory / source_path
    source_path = source_path.resolve()
    repository_path = Path(str(case.get("repository", "")).strip())
    if not repository_path.is_absolute():
        repository_path = manifest_directory / repository_path
    repository_path = repository_path.resolve()
    try:
        source_path.relative_to(repository_path)
    except ValueError:
        pass
    else:
        raise ConfigError(
            "release_gate ground-truth source must be outside the benchmark repository"
        )
    expected_digest = str(source.get("sha256", "")).strip().lower()
    if not _is_sha256(expected_digest) or not source_path.is_file():
        raise ConfigError(
            "release_gate requires an existing external ground-truth source and SHA-256"
        )
    try:
        date.fromisoformat(str(source.get("captured_at", "")).strip())
    except ValueError as exc:
        raise ConfigError(
            "release_gate requires a valid ground-truth source captured_at date"
        ) from exc
    try:
        actual_digest = _file_sha256(source_path)
    except OSError as exc:
        raise ConfigError(
            f"release_gate ground-truth source cannot be read: {source_path}"
        ) from exc
    if actual_digest != expected_digest:
        raise ConfigError("release_gate ground-truth source SHA-256 does not match")
    try:
        source_value = json.loads(source_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ConfigError(
            f"release_gate ground-truth source is not valid JSON: {source_path}"
        ) from exc
    if not isinstance(source_value, dict):
        raise ConfigError("release_gate ground-truth source must be a JSON object")
    wrapped = source_value.get("ground_truth")
    if wrapped is not None:
        if not isinstance(wrapped, dict):
            raise ConfigError(
                "release_gate ground-truth source.ground_truth must be an object"
            )
        source_value = wrapped
    case_truth = case.get("ground_truth")
    if not isinstance(case_truth, dict):
        raise ConfigError("release_gate case ground_truth must be an object")
    source_truth = dict(source_value)
    case_truth = dict(case_truth)
    source_truth.pop("human_verified", None)
    case_truth.pop("human_verified", None)
    if json.dumps(source_truth, ensure_ascii=False, sort_keys=True, separators=(",", ":")) != json.dumps(
        case_truth, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ):
        raise ConfigError(
            "release_gate external ground-truth source does not match case ground_truth"
        )


def _understanding_report_aggregate_valid(report: dict[str, Any]) -> bool:
    """Reject a cached aggregate that disagrees with per-case metrics.

    Release evidence must contain a populated aggregate and complete per-case
    metrics. Legacy diagnostic reports may still be compared outside the
    release gate, but cannot become release-ready without measured results.
    """
    stored = report.get("aggregate")
    if stored in (None, {}):
        return False
    if not isinstance(stored, dict):
        return False
    results = report.get("results")
    if not isinstance(results, list) or not results:
        return False
    if any(not isinstance(item, dict) for item in results):
        return False
    if any(not isinstance(item.get("metrics"), dict) for item in results):
        return False
    if any(
        not _understanding_case_metrics_valid(item["metrics"])
        for item in results
    ):
        return False
    expected = _aggregate_metrics(results)
    return all(
        name in stored and _metric_value_matches(stored[name], value)
        for name, value in expected.items()
    )


def _understanding_applicability_map(
    report: dict[str, Any],
) -> dict[str, tuple[str, ...]]:
    result: dict[str, list[str]] = {
        metric: [] for metric in _RECALL_APPLICABILITY_COUNTS
    }
    rows = report.get("results", [])
    if not isinstance(rows, list):
        return {metric: () for metric in result}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("metrics"), dict):
            continue
        case = str(row.get("case", "")).strip()
        if not case:
            continue
        metrics = row["metrics"]
        for metric in result:
            if _metric_is_applicable(metrics, metric):
                result[metric].append(case)
    return {metric: tuple(sorted(cases)) for metric, cases in result.items()}


def _understanding_case_metrics_valid(metrics: dict[str, Any]) -> bool:
    return all(
        name in metrics
        and isinstance(metrics[name], (int, float))
        and not isinstance(metrics[name], bool)
        and math.isfinite(float(metrics[name]))
        and 0.0 <= float(metrics[name]) <= 1.0
        for name in _UNDERSTANDING_CLAIM_DIRECTIONS
    )


def _metric_value_matches(actual: Any, expected: Any) -> bool:
    if isinstance(actual, bool) or not isinstance(actual, (int, float)):
        return False
    if isinstance(expected, bool) or not isinstance(expected, (int, float)):
        return False
    actual_value = float(actual)
    expected_value = float(expected)
    return math.isfinite(actual_value) and math.isclose(
        actual_value, expected_value, rel_tol=1e-9, abs_tol=1e-9
    )


def _release_understanding_runner_valid(
    report: dict[str, Any], *, report_path: Path | None = None
) -> bool:
    """Require auditable runner policy before a superiority comparison."""
    runner = report.get("runner")
    if not isinstance(runner, dict):
        return False
    system = str(report.get("system", "")).strip().lower()
    if (
        str(report.get("comparison_track", "")).strip().lower() == "harness"
        and system in {"codex", "claude-code"}
    ):
        return False
    if system == "myagent":
        policy = runner.get("policy")
        configuration = runner.get("configuration")
        if not isinstance(policy, dict):
            return False
        if not isinstance(configuration, dict):
            return False
        executor_identity = (
            configuration.get("executor_provider"),
            configuration.get("executor_endpoint_configuration_sha256"),
            configuration.get("executor_model"),
        )
        reviewer_identity = (
            configuration.get("reviewer_provider"),
            configuration.get("reviewer_endpoint_configuration_sha256"),
            configuration.get("reviewer_model"),
        )
        if not all(
            isinstance(item, str) and item.strip()
            for item in (executor_identity[0], executor_identity[2], reviewer_identity[0], reviewer_identity[2])
        ) or not _is_sha256(executor_identity[1]) or not _is_sha256(
            reviewer_identity[1]
        ):
            return False
        same_identity = executor_identity == reviewer_identity
        distinct_required = configuration.get("distinct_reviewer_model_required")
        if configuration.get("reviewer_same_model_identity") is not same_identity:
            return False
        comparison_track = str(report.get("comparison_track", "")).strip().lower()
        if comparison_track == "harness":
            if same_identity is not True or distinct_required is not False:
                return False
        elif report.get("release_gate") is True:
            if same_identity is not False or distinct_required is not True:
                return False
        return (
            runner.get("type") == "myagent"
            and runner.get("critic") is True
            and configuration.get("executor_model") == report.get("model")
            and configuration.get("adaptive_model_routing") is False
            and policy.get("strict_task_analysis") is True
            and policy.get("independent_critic_required") is True
            and policy.get("independent_tool_query_required") is True
            and policy.get("directional_relationship_query_required") is True
            and _understanding_report_artifacts_valid(
                report,
                require_source=False,
                require_verified_understanding=bool(report.get("release_gate") is True),
            )
        )
    if system == "hermes":
        configuration = runner.get("configuration")
        endpoint_fingerprint = (
            configuration.get("endpoint_configuration_sha256")
            if isinstance(configuration, dict)
            else None
        )
        return (
            runner.get("type") == "external"
            and isinstance(configuration, dict)
            and configuration.get("external_result_protocol")
            == UNDERSTANDING_EXTERNAL_RUNNER_PROTOCOL
            and configuration.get("adaptive_model_routing") is False
            and _is_sha256(endpoint_fingerprint)
            and _is_sha256(configuration.get("runner_command_sha256"))
            and _external_understanding_report_valid(
                report,
                report_path=report_path,
                endpoint_fingerprint=str(endpoint_fingerprint),
                runner_command_sha256=str(configuration["runner_command_sha256"]),
            )
        )
    return (
        runner.get("type") == "import"
        and _understanding_report_artifacts_valid(
            report, require_source=True, require_verified_understanding=False
        )
    )


def _external_understanding_report_valid(
    report: dict[str, Any],
    *,
    report_path: Path | None,
    endpoint_fingerprint: str,
    runner_command_sha256: str,
) -> bool:
    results = report.get("results")
    if not isinstance(results, list) or not results:
        return False
    for result in results:
        if not isinstance(result, dict) or result.get("artifact_origin") != "external-runtime":
            return False
        artifact = result.get("artifact")
        if (
            not isinstance(artifact, dict)
            or not _is_sha256(result.get("artifact_sha256"))
            or result.get("artifact_sha256") != _artifact_sha256(artifact)
        ):
            return False
        if not _task_slice_provenance_valid(artifact):
            return False
        if not _event_boundary_result_valid(result):
            return False
        evidence = result.get("external_runner_evidence")
        if not isinstance(evidence, dict):
            return False
        if (
            evidence.get("protocol") != UNDERSTANDING_EXTERNAL_EVIDENCE_PROTOCOL
            or evidence.get("read_only") is not True
            or evidence.get("endpoint_configuration_sha256") != endpoint_fingerprint
            or evidence.get("runner_command_sha256") != runner_command_sha256
            or not _is_sha256(evidence.get("task_sha256"))
            or not _is_sha256(evidence.get("query_sha256"))
            or evidence.get("invalid_json_lines") != 0
        ):
            return False
        transcript_value = str(evidence.get("transcript", "")).strip()
        transcript = Path(transcript_value)
        if not transcript.is_absolute():
            if report_path is None:
                return False
            transcript = report_path.parent / transcript
        transcript = transcript.resolve()
        try:
            if _file_sha256(transcript) != evidence.get("transcript_sha256"):
                return False
            events, invalid_lines = load_json_events(transcript)
            if invalid_lines != 0 or len(events) != evidence.get("event_count"):
                return False
            _replay_external_understanding_transcript(
                events,
                artifact=artifact,
                expected_system=str(report.get("system", "")).strip().lower(),
                expected_model=str(report.get("model", "")).strip(),
                expected_base_ref=str(result.get("base_ref", "")).strip().lower(),
                expected_task_sha256=str(evidence.get("task_sha256", "")),
                expected_query_sha256=str(evidence.get("query_sha256", "")),
                endpoint_fingerprint=endpoint_fingerprint,
            )
        except (ConfigError, OSError, TypeError, ValueError):
            return False
    return True


def _understanding_report_artifacts_valid(
    report: dict[str, Any],
    *,
    require_source: bool,
    require_verified_understanding: bool = False,
) -> bool:
    """Validate per-case artifact provenance before a release comparison.

    The suite fingerprint proves that all runners saw the same task and commit;
    these fields prove which concrete understanding output was scored. Imported
    native-product artifacts additionally need the digest of the file supplied to
    the import runner.
    """
    results = report.get("results")
    if not isinstance(results, list) or not results:
        return False
    for result in results:
        if not isinstance(result, dict):
            return False
        if not _is_sha256(result.get("artifact_sha256")):
            return False
        artifact = result.get("artifact")
        if not isinstance(artifact, dict) or result.get("artifact_sha256") != _artifact_sha256(
            artifact
        ):
            return False
        if not _task_slice_provenance_valid(artifact):
            return False
        if not _event_boundary_result_valid(result):
            return False
        if require_verified_understanding and not _verified_understanding_artifact_valid(
            artifact
        ):
            return False
        origin = str(result.get("artifact_origin", "")).strip()
        if require_source:
            if origin != "import-file" or not _is_sha256(
                result.get("artifact_source_sha256")
            ):
                return False
        elif origin not in {"myagent-runtime", "index-runtime"}:
            return False
        source_path = result.get("artifact_source")
        if require_source and (not isinstance(source_path, str) or not source_path.strip()):
            return False
        if source_path is not None:
            if not isinstance(source_path, str) or not source_path.strip():
                return False
            try:
                resolved_source = Path(source_path).resolve()
                if _file_sha256(resolved_source) != str(
                    result.get("artifact_source_sha256", "")
                ).strip().lower():
                    return False
                source_value = json.loads(resolved_source.read_text(encoding="utf-8"))
                if not isinstance(source_value, dict):
                    return False
                nested = source_value.get("understanding")
                source_artifact = nested if isinstance(nested, dict) else source_value
                if source_artifact != artifact:
                    return False
                if require_source and not _native_product_source_valid(
                    source_value,
                    source_path=resolved_source,
                    expected_system=str(report.get("system", "")).strip().lower(),
                    expected_model=str(report.get("model", "")).strip(),
                    expected_base_ref=str(result.get("base_ref", "")).strip().lower(),
                    expected_artifact=artifact,
                ):
                    return False
                source_evidence = source_value.get("adapter_evidence")
                expected_telemetry = _adapter_telemetry_snapshot(
                    source_evidence, required=False
                )
                if expected_telemetry is not None and result.get(
                    "artifact_adapter_evidence"
                ) != expected_telemetry:
                    return False
            except (ConfigError, OSError, json.JSONDecodeError):
                return False
    return True


def _verified_understanding_artifact_valid(artifact: dict[str, Any]) -> bool:
    """Recompute the strict MyAgent Understanding contract for release reports."""
    # Pre-v0.2 diagnostic fixtures used a minimal relationship-only artifact and
    # never claimed Verified Understanding. Keep those fixtures readable; any
    # artifact that makes the claim is fully re-audited below.
    if "verified" not in artifact and "critic_verdict" not in artifact:
        return True
    if (
        artifact.get("verified") is not True
        or str(artifact.get("critic_verdict", "")).strip().lower() != "pass"
        or not isinstance(artifact.get("critic_review"), dict)
    ):
        return False
    audit = audit_understanding_artifact(
        artifact,
        allow_blocking_unknowns=False,
        require_bug_root_cause=True,
        require_critical_relationships=True,
        require_evidence_metadata=True,
        require_symptom=True,
        require_behavioral_readback=True,
        require_exploration_evidence=True,
        require_evidence_manifest=True,
        workspace=None,
        require_current_evidence=False,
        require_candidate_review=True,
    )
    if audit.get("passed") is not True:
        return False
    review = artifact["critic_review"]
    return understanding_review_evidence_valid(
        artifact,
        review,
        require_tool_query=True,
        require_directional_relationship_query=True,
        require_source_context_audit=True,
        required_reinvestigation=(),
    )


def _task_slice_provenance_valid(artifact: dict[str, Any]) -> bool:
    """Validate persisted task-slice query semantics when an artifact records them.

    Older diagnostic artifacts may not have the metadata at all.  Once a
    producer emits any of the new provenance fields, however, accepting a
    partial or contradictory record would make relationship recall and
    continuation evidence impossible to reproduce, so release validation
    fails closed.
    """
    evidence = artifact.get("evidence")
    if not isinstance(evidence, dict):
        return True
    metadata = evidence.get("task_slice")
    if not isinstance(metadata, dict):
        return True
    provenance_keys = {
        "relationship_order",
        "continuation_protocol",
        "direction",
        "follow_runtime_flows",
        "forward_direction",
        "forward_follow_runtime_flows",
        "upstream_direction",
        "upstream_follow_runtime_flows",
    }
    if not provenance_keys.intersection(metadata):
        return True
    if metadata.get("relationship_order") != TASK_SLICE_RELATIONSHIP_ORDER_VERSION:
        return False
    if metadata.get("continuation_protocol") != "task-slice-continuation-v3":
        return False
    if (
        "traversal_strategy" in metadata
        and metadata.get("traversal_strategy") != "directional-union-v1"
    ):
        return False
    if metadata.get("direction") not in {"both", "incoming", "outgoing"}:
        return False
    if metadata.get("forward_direction") != "outgoing":
        return False
    if metadata.get("upstream_direction") != "incoming":
        return False
    for key in (
        "follow_runtime_flows",
        "forward_follow_runtime_flows",
        "upstream_follow_runtime_flows",
    ):
        if not isinstance(metadata.get(key), bool):
            return False
    return True


def _event_boundary_result_valid(result: dict[str, Any]) -> bool:
    """Bind release metrics to the deterministic dynamic-boundary audit."""
    artifact = result.get("artifact")
    metrics = result.get("metrics")
    if not isinstance(artifact, dict):
        return False
    # Low-level provenance callers used by diagnostic/legacy policy checks may
    # intentionally omit scored metrics. Release reports are still required to
    # carry them by _understanding_report_aggregate_valid.
    if metrics is None:
        return True
    if not isinstance(metrics, dict):
        return False
    audit = _audit_event_boundaries(artifact)
    if metrics.get("unresolved_endpoint_count") != audit["unresolved_endpoint_count"]:
        return False
    if metrics.get("resolved_event_boundary_count") != audit["resolved_event_boundary_count"]:
        return False
    if metrics.get("resolved_state_boundary_count", 0) != audit.get("resolved_state_boundary_count", 0):
        return False
    if metrics.get("unresolved_boundary_audit_passed") is not audit["passed"]:
        return False
    errors = metrics.get("unresolved_boundary_audit_errors")
    return isinstance(errors, list) and errors == audit["errors"]


def _native_product_source_valid(
    value: dict[str, Any],
    *,
    source_path: Path,
    expected_system: str,
    expected_model: str,
    expected_base_ref: str,
    expected_artifact: dict[str, Any],
) -> bool:
    """Bind a release import to the native product's raw JSONL transcript."""

    if value.get("protocol") != UNDERSTANDING_ADAPTER_PROTOCOL:
        return False
    if str(value.get("system", "")).strip().lower() != expected_system:
        return False
    if str(value.get("model", "")).strip() != expected_model:
        return False
    if str(value.get("base_ref", "")).strip().lower() != expected_base_ref:
        return False
    evidence = value.get("adapter_evidence")
    if not isinstance(evidence, dict):
        return False
    if evidence.get("profile") != "clean-native-v1":
        return False
    try:
        _adapter_telemetry_snapshot(evidence, required=True)
    except (ConfigError, TypeError, ValueError):
        return False
    if str(evidence.get("adapter", "")).strip().lower() != (
        f"myagent-{expected_system}-understanding"
    ):
        return False
    command = evidence.get("command")
    if not isinstance(command, list) or not command or any(
        not isinstance(item, str) for item in command
    ):
        return False
    if evidence.get("read_only") is not True or evidence.get("timed_out") is not False:
        return False
    # A read-only invocation is only release-grade when the wrapper also
    # proves that the repository remained clean and on the pinned commit after
    # the native process exited.
    if (
        evidence.get("workspace_unchanged") is not True
        or str(evidence.get("post_base_ref", "")).strip().lower()
        != expected_base_ref
    ):
        return False
    if evidence.get("exit_code") != 0 or not str(evidence.get("cli_version", "")).strip():
        return False
    transcript_value = str(evidence.get("transcript", "")).strip()
    if not transcript_value or not _is_sha256(evidence.get("transcript_sha256")):
        return False
    transcript = Path(transcript_value)
    if not transcript.is_absolute():
        transcript = source_path.parent / transcript
    transcript = transcript.resolve()
    try:
        if _file_sha256(transcript) != str(evidence["transcript_sha256"]).strip().lower():
            return False
        events, invalid_lines = load_json_events(transcript)
        if invalid_lines != int(evidence.get("invalid_json_lines", -1)):
            return False
        if len(events) != int(evidence.get("event_count", -1)):
            return False
        if extract_understanding_artifact(events, expected_system) != expected_artifact:
            return False
        trace = extract_tool_trace(events)
        expected_trace = evidence.get("tool_trace")
        expected_trace_digest = str(evidence.get("tool_trace_sha256", "")).strip().lower()
        if (
            evidence.get("tool_trace_protocol") != "native-tool-trace-v1"
            or not isinstance(expected_trace, list)
            or not expected_trace
            or not _is_sha256(expected_trace_digest)
        ):
            return False
        canonical = json.dumps(
            trace, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        if hashlib.sha256(canonical).hexdigest() != expected_trace_digest:
            return False
        if trace != expected_trace:
            return False
        if any(
            item.get("read_only_violation") is True
            for item in trace
            if isinstance(item, dict)
        ):
            return False
        return True
    except (ConfigError, OSError, TypeError, ValueError):
        return False


def _is_sha256(value: Any) -> bool:
    return bool(
        isinstance(value, str)
        and re.fullmatch(r"[0-9a-f]{64}", value.strip().lower())
    )


def _adapter_telemetry_snapshot(
    evidence: Any, *, required: bool
) -> dict[str, int | float] | None:
    """Return immutable product timing/usage fields for an import result.

    Older hand-authored import fixtures predate telemetry and remain usable for
    diagnostics.  Native adapter output includes all four fields, and partial
    telemetry is rejected rather than silently treating missing values as zero.
    """

    if not isinstance(evidence, dict):
        if required:
            raise ConfigError("Imported adapter evidence must be an object")
        return None
    names = ("duration_seconds", "model_calls", "prompt_tokens", "completion_tokens")
    present = [name in evidence for name in names]
    if not any(present):
        if required:
            raise ConfigError("Imported adapter evidence is missing telemetry")
        return None
    if not all(present):
        raise ConfigError("Imported adapter evidence has incomplete telemetry")

    duration = evidence["duration_seconds"]
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        raise ConfigError("Imported adapter duration_seconds must be numeric")
    duration_value = float(duration)
    if not math.isfinite(duration_value) or duration_value < 0.0:
        raise ConfigError("Imported adapter duration_seconds must be finite and non-negative")

    values: dict[str, int | float] = {"duration_seconds": duration_value}
    for name in ("model_calls", "prompt_tokens", "completion_tokens"):
        value = evidence[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ConfigError(f"Imported adapter {name} must be a non-negative integer")
        values[name] = value
    return values


def _import_adapter_evidence(
    payload: dict[str, Any], artifact_path: Path | None
) -> dict[str, int | float] | None:
    """Extract telemetry from a native wrapper while preserving legacy imports."""

    evidence = payload.get("adapter_evidence")
    snapshot = _adapter_telemetry_snapshot(evidence, required=False)
    if snapshot is None:
        return None
    return snapshot


def _artifact_sha256(artifact: dict[str, Any]) -> str:
    encoded = json.dumps(
        artifact,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path | None) -> str:
    if path is None:
        raise ConfigError("Artifact source path is required for imported benchmark output")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relationship_set(value: Any, label: str) -> frozenset[RelationshipTruth]:
    if not isinstance(value, list):
        raise ConfigError(f"{label} must be an array")
    if any(not isinstance(item, dict) for item in value):
        raise ConfigError(f"Every item in {label} must be an object")
    return frozenset(
        RelationshipTruth.from_dict(item, label)
        for item in value
    )


def _path_truth_set(value: Any, label: str) -> frozenset[PathTruth]:
    if not isinstance(value, list):
        raise ConfigError(f"{label} must be an array")
    paths: set[PathTruth] = set()
    for index, item in enumerate(value, 1):
        raw = item.get("relationship_chain", item.get("path", item)) if isinstance(item, dict) else item
        if not isinstance(raw, list) or not raw:
            raise ConfigError(f"{label}[{index}] must contain a non-empty relationship_chain")
        edges = tuple(
            RelationshipTruth.from_dict(edge, f"{label}[{index}].relationship_chain")
            for edge in raw
        )
        for edge_index, (left, right) in enumerate(zip(edges, edges[1:]), 1):
            if not _path_link_matches(left.dst_symbol, right.src_symbol, edges):
                raise ConfigError(
                    f"{label}[{index}] is disconnected between relationship_chain"
                    f"[{edge_index}] destination {left.dst_symbol!r} and "
                    f"relationship_chain[{edge_index + 1}] source {right.src_symbol!r}"
                )
        paths.add(edges)
    return frozenset(paths)


def _path_link_matches(
    destination: str,
    source: str,
    path: Iterable[RelationshipTruth],
) -> bool:
    if destination == source:
        return True
    if not _same_symbol_alias(destination, source):
        return False
    matching_sources = {
        edge.src_symbol
        for edge in path
        if _same_symbol_alias(destination, edge.src_symbol)
    }
    return matching_sources == {source}


def _same_resource_symbol(resource: str, endpoint: str) -> bool:
    return resource == endpoint or _same_symbol_alias(resource, endpoint)


def _behavioral_readback_truth_set(
    value: Any, label: str
) -> frozenset[BehavioralReadbackTruth]:
    if not isinstance(value, list):
        raise ConfigError(f"{label} must be an array")
    result: set[BehavioralReadbackTruth] = set()
    for index, item in enumerate(value, 1):
        if not isinstance(item, dict):
            raise ConfigError(f"{label}[{index}] must be an object")
        result.add(BehavioralReadbackTruth.from_dict(item, f"{label}[{index}]"))
    return frozenset(result)


def _string_set(value: Any, label: str) -> frozenset[str]:
    if not isinstance(value, list):
        raise ConfigError(f"{label} must be an array")
    return frozenset(str(item).strip() for item in value if str(item).strip())


def _artifact_relationships(value: Any) -> frozenset[RelationshipTruth]:
    if not isinstance(value, list):
        return frozenset()
    return frozenset(
        RelationshipTruth(
            str(item.get("src_symbol", "")),
            str(item.get("dst_symbol", "")),
            str(item.get("edge_type", "")).upper(),
        )
        for item in value
        if isinstance(item, dict)
        and item.get("src_symbol")
        and item.get("dst_symbol")
        and item.get("edge_type")
    )


def _relationship_dicts(
    relationships: Iterable[RelationshipTruth],
) -> list[dict[str, str]]:
    return [
        {
            "src_symbol": item.src_symbol,
            "dst_symbol": item.dst_symbol,
            "edge_type": item.edge_type,
        }
        for item in sorted(relationships)
    ]


def _artifact_relationships_from_artifact(
    artifact: dict[str, Any],
) -> frozenset[RelationshipTruth]:
    fields = (
        "execution_paths",
        "forward_execution_paths",
        "upstream_callers",
        "state_reads",
        "state_writes",
        "async_paths",
        "exception_paths",
        "external_effects",
        "api_paths",
        "database",
        "cache",
        "config",
        "implementations",
        "relationships",
        # Reviewer-selected critical edges are still relationship claims.
        "critical_relationships",
    )
    relationships: set[RelationshipTruth] = set()
    for field in fields:
        relationships.update(_artifact_relationships(artifact.get(field, [])))
    raw_paths = artifact.get("cross_layer_paths", [])
    if isinstance(raw_paths, list):
        for item in raw_paths:
            if not isinstance(item, dict):
                continue
            raw_chain = item.get("relationship_chain", item.get("path", []))
            relationships.update(_artifact_relationships(raw_chain))
    for readback in _artifact_behavioral_readbacks(
        artifact.get("behavioral_flows", artifact.get("behavioral_readbacks", []))
    ):
        relationships.update((readback.action, readback.readback))
    return frozenset(relationships)


def _artifact_path_truths(value: Any) -> frozenset[PathTruth]:
    if not isinstance(value, list):
        return frozenset()
    result: set[PathTruth] = set()
    for item in value:
        if not isinstance(item, dict):
            continue
        raw = item.get("relationship_chain", item.get("path", []))
        if not isinstance(raw, list) or not raw:
            continue
        try:
            edges = tuple(
                RelationshipTruth.from_dict(
                    edge, "artifact.cross_layer_paths.relationship_chain"
                )
                for edge in raw
                if isinstance(edge, dict)
            )
        except ConfigError:
            continue
        if len(edges) != len(raw):
            continue
        result.add(edges)
    return frozenset(result)


def _artifact_behavioral_readbacks(value: Any) -> frozenset[BehavioralReadbackTruth]:
    if not isinstance(value, list):
        return frozenset()
    result: set[BehavioralReadbackTruth] = set()
    for item in value:
        if not isinstance(item, dict):
            continue
        action = item.get("action_effect")
        readback = item.get("readback_effect")
        resource = str(item.get("shared_resource", "")).strip()
        if not isinstance(action, dict) or not isinstance(readback, dict) or not resource:
            continue
        try:
            result.add(
                BehavioralReadbackTruth(
                    resource,
                    RelationshipTruth.from_dict(action, "behavioral_flows.action_effect"),
                    RelationshipTruth.from_dict(readback, "behavioral_flows.readback_effect"),
                )
            )
        except ConfigError:
            continue
    return frozenset(result)


def _canonicalize_paths(
    predicted: Iterable[PathTruth], expected: Iterable[PathTruth]
) -> frozenset[PathTruth]:
    expected_set = frozenset(expected)
    result: set[PathTruth] = set()
    for path in predicted:
        if path in expected_set:
            result.add(path)
            continue
        matches: list[PathTruth] = []
        for candidate in expected_set:
            if len(candidate) != len(path):
                continue
            normalized = tuple(
                _canonicalize_alias_relationships((edge,), (truth,))
                for edge, truth in zip(path, candidate)
            )
            if all(edge_set and next(iter(edge_set)) == truth for edge_set, truth in zip(normalized, candidate)):
                matches.append(candidate)
        result.add(matches[0] if len(matches) == 1 else path)
    return frozenset(result)


def _canonicalize_readbacks(
    predicted: Iterable[BehavioralReadbackTruth],
    expected: Iterable[BehavioralReadbackTruth],
) -> frozenset[BehavioralReadbackTruth]:
    expected_set = frozenset(expected)
    result: set[BehavioralReadbackTruth] = set()
    for item in predicted:
        matches = [
            truth
            for truth in expected_set
            if item.resource.casefold() == truth.resource.casefold()
            and _canonicalize_alias_relationships((item.action,), (truth.action,)) == frozenset({truth.action})
            and _canonicalize_alias_relationships((item.readback,), (truth.readback,)) == frozenset({truth.readback})
        ]
        result.add(matches[0] if len(matches) == 1 else item)
    return frozenset(result)


def _canonicalize_alias_relationships(
    predicted: Iterable[RelationshipTruth],
    expected: Iterable[RelationshipTruth],
) -> frozenset[RelationshipTruth]:
    """Collapse one-to-one short/qualified aliases for benchmark scoring.

    Indexers intentionally retain source-spelled edges (for compatibility) and
    may add a module-qualified edge for an imported alias. Those two records
    represent one call when the source and edge type match and exactly one
    expected relationship differs only by a qualified suffix. Ambiguous
    matches are never collapsed, so this normalization cannot hide a genuine
    unsupported relationship or merge two implementations.
    """
    expected_set = frozenset(expected)
    result: set[RelationshipTruth] = set()
    for relationship in predicted:
        exact = relationship in expected_set
        candidates = [
            item
            for item in expected_set
            if item.src_symbol == relationship.src_symbol
            and item.edge_type == relationship.edge_type
            and _same_symbol_alias(item.dst_symbol, relationship.dst_symbol)
        ]
        if exact:
            result.add(relationship)
        elif len(candidates) == 1:
            result.add(candidates[0])
        else:
            result.add(relationship)
    return frozenset(result)


def _same_symbol_alias(left: str, right: str) -> bool:
    """Return true only for a short name and its unique qualified suffix."""
    left = str(left).strip()
    right = str(right).strip()
    if not left or not right or left == right:
        return left == right
    if "." in left and "." not in right:
        return left.rsplit(".", 1)[-1] == right
    if "." in right and "." not in left:
        return right.rsplit(".", 1)[-1] == left
    return False


def _unsupported_symbol_claims(
    predicted: Iterable[str], supported: Iterable[str]
) -> frozenset[str]:
    """Reject ambiguous short-name claims while accepting one exact alias."""

    supported_set = {str(item).strip() for item in supported if str(item).strip()}
    unsupported: set[str] = set()
    for raw_claim in predicted:
        claim = str(raw_claim).strip()
        if not claim or claim in supported_set:
            continue
        aliases = {
            candidate
            for candidate in supported_set
            if _same_symbol_alias(claim, candidate)
        }
        if len(aliases) != 1:
            unsupported.add(claim)
    return frozenset(unsupported)


def _artifact_test_path(value: Any) -> str:
    if isinstance(value, dict):
        return str(value.get("file_path", value.get("path", ""))).replace("\\", "/").strip()
    return str(value).replace("\\", "/").strip()


def _artifact_root_cause_ids(value: Any) -> frozenset[str]:
    if not isinstance(value, list):
        return frozenset()
    result: set[str] = set()
    for item in value:
        if isinstance(item, dict):
            claim_id = str(item.get("id", "")).strip()
        else:
            claim_id = str(item).strip()
        if claim_id:
            result.add(claim_id)
    return frozenset(result)


def _recall(expected: Iterable[Any], predicted: Iterable[Any]) -> float:
    expected_set = set(expected)
    if not expected_set:
        return 1.0
    return len(expected_set & set(predicted)) / len(expected_set)


def _jaccard(expected: Iterable[Any], predicted: Iterable[Any]) -> float:
    expected_set = set(expected)
    predicted_set = set(predicted)
    union = expected_set | predicted_set
    return len(expected_set & predicted_set) / len(union) if union else 1.0


def _unsupported_rate(
    unsupported: Iterable[Any], predicted: Iterable[Any]
) -> float:
    predicted_set = set(predicted)
    return len(set(unsupported)) / len(predicted_set) if predicted_set else 0.0


def _aggregate_metrics(results: list[dict[str, Any]]) -> dict[str, float | int]:
    completed = [item for item in results if item.get("metrics")]
    metric_names = (
        "symbol_recall",
        "relationship_recall",
        "critical_relationship_recall",
        "critical_omission_rate",
        "execution_path_accuracy",
        "forward_path_recall",
        "upstream_caller_recall",
        "state_flow_accuracy",
        "cross_layer_path_recall",
        "cross_layer_path_accuracy",
        "behavioral_readback_recall",
        "behavioral_readback_accuracy",
        "test_mapping_accuracy",
        "root_cause_accuracy",
        "unsupported_relationship_claim_rate",
        "unsupported_symbol_claim_rate",
        "unsupported_test_claim_rate",
        "unsupported_root_cause_claim_rate",
        "unsupported_claim_rate",
    )
    aggregate: dict[str, float | int] = {
        "completed_cases": len(completed),
        "passed_cases": sum(bool(item.get("passed")) for item in results),
        "model_calls": sum(
            int(item["metrics"].get("model_calls", 0)) for item in completed
        ),
        "prompt_tokens": sum(
            int(item["metrics"].get("prompt_tokens", 0)) for item in completed
        ),
        "completion_tokens": sum(
            int(item["metrics"].get("completion_tokens", 0)) for item in completed
        ),
    }
    for name in metric_names:
        default = (
            1.0
            if name in {"critical_relationship_recall"}
            else 0.0
        )
        applicable = [
            item
            for item in completed
            if _metric_is_applicable(item["metrics"], name)
        ]
        aggregate[name] = (
            sum(float(item["metrics"].get(name, default)) for item in applicable)
            / len(applicable)
            if applicable
            else (
                0.0
                if completed and name == "critical_omission_rate"
                else 1.0
                if completed and name in _RECALL_APPLICABILITY_COUNTS
                else default
            )
        )
        if name in _RECALL_APPLICABILITY_COUNTS:
            aggregate[f"{name}_applicable_cases"] = len(applicable)
    aggregate["mean_duration_seconds"] = (
        sum(float(item["duration_seconds"]) for item in results) / len(results)
        if results
        else 0.0
    )
    return aggregate


def _result_metric_series(
    results: Any, metric_directions: dict[str, str]
) -> dict[str, list[float]]:
    """Extract paired per-case metrics without trusting stale aggregates."""
    series = {name: [] for name in metric_directions}
    if not isinstance(results, list):
        return series
    rows_by_case: dict[str, dict[str, float]] = {}
    for result in results:
        if not isinstance(result, dict) or not isinstance(result.get("metrics"), dict):
            continue
        metrics = result["metrics"]
        values: dict[str, float] = {}
        valid = True
        for name in metric_directions:
            value = metrics.get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                valid = False
                break
            if _metric_is_applicable(metrics, name):
                values[name] = float(value)
        if not valid:
            continue
        case = str(result.get("case", "")).strip()
        if case:
            rows_by_case[case] = values
    for case in sorted(rows_by_case):
        for name, value in rows_by_case[case].items():
            series[name].append(value)
    return series


def _metric_is_applicable(metrics: dict[str, Any], metric: str) -> bool:
    count_name = _RECALL_APPLICABILITY_COUNTS.get(metric)
    if count_name is None or count_name not in metrics:
        return True
    value = metrics[count_name]
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) > 0.0
    )


def _benchmark_environment() -> dict[str, str]:
    return sanitized_environment(
        extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
    )

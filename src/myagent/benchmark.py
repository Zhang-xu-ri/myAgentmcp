from __future__ import annotations

import json
import hashlib
import math
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Sequence
from urllib.parse import urlparse

from myagent.benchmark_refs import (
    corpus_evidence_matches,
    corpus_evidence_release_shape_matches,
    corpus_evidence_sets_match,
    normalize_corpus_evidence,
    pinned_commit_sha,
    result_base_ref_map,
    result_commit_map,
)
from myagent.acceptance_pages import PROTOCOL as ACCEPTANCE_PAGES_PROTOCOL, staged_delivery_valid
from myagent.benchmark_git import cleanup_pinned_worktree, materialize_pinned_worktree
from myagent.benchmark_claims import assess_paired_superiority
from myagent.benchmark_topology import validate_comparison_topology
from myagent.change_spec import (
    audit_actual_change_scope,
    audit_contract_planning_sequence,
    change_specification_binding,
    change_specification_sha256,
    combine_actual_change_attributions,
    infer_change_scope,
    implementation_plan_sha256,
    must_not_change_evidence_errors,
    specification_scope,
    understanding_artifact_binding,
    understanding_artifact_sha256,
)
from myagent.config import AgentConfig
from myagent.domain import (
    CONTRACT_PLANNING_PROTOCOL,
    SOURCE_FINGERPRINT_METHOD,
    ChangeSpecification,
    Plan,
    RuntimeState,
    TaskMode,
)
from myagent.errors import AgentError, ConfigError
from myagent.failure import (
    STRUCTURED_FAILURE_PROTOCOL,
    STRUCTURED_FAILURE_FIELDS,
    classify_failure,
)
from myagent.metrics import compute_coding_metrics
from myagent.models import (
    ModelProvider,
    OpenAICompatibleProvider,
    UsageTrackingProvider,
    canonical_model_endpoint,
    provider_for_config,
    reviewer_config_for,
)
from myagent.processes import resolve_executable, sanitized_environment
from myagent.review import acceptance_tool_usage_blockers, review_repair_obligations
from myagent.runtime import AgentRuntime
from myagent.scenarios import (
    BEHAVIORAL_SCENARIO_AUDIT_PROTOCOL,
    audit_behavioral_scenarios,
    behavioral_readback_verification_target,
    cross_layer_verification_target,
    scenario_can_anchor_acceptance,
    scenario_relationship_identities,
)
from myagent.understanding import (
    audit_understanding_artifact,
    critic_reinvestigation_obligations,
    reinvestigation_evidence_boundaries,
    reinvestigation_evidence_errors,
    understanding_review_evidence_valid,
)
from myagent.trust import is_project_config_trusted
from myagent.user_config import load_effective_config, load_user_config
from myagent.verification import (
    TEMPORARY_VERIFICATION_PROTOCOL,
    temporary_probe_has_nonliteral_assertion,
    temporary_test_evidence_ref,
)


CODING_METRIC_DEFINITION_VERSION = "v0.3.55"
EXTERNAL_RUNNER_PROTOCOL = "myagent-benchmark-v1"
EXTERNAL_REPAIR_CYCLE_METHOD = "failed-verification-followed-by-edit-v1"
CODING_ADAPTER_PROTOCOL = "myagent-coding-adapter-v2"
MYAGENT_REPAIR_CYCLE_METHOD = "failed-verification-or-review-followed-by-edit-v1"
REQUIREMENT_COVERAGE_METHOD = "shared-acceptance-evidence-v1"
POST_COMPLETION_OBSERVATION_PROTOCOL = "myagent-post-completion-observation-v1"

_CODING_CLAIM_DIRECTIONS = {
    "first_pass_success_rate": "higher",
    "final_success_rate": "higher",
    "mean_repair_cycles": "lower",
    # Diagnostic rather than primary: this rate is only defined over failed
    # trials, but a significant increase is still a monitored regression.
    "understanding_caused_failure_rate": "lower",
    "regression_rate": "lower",
    "requirement_coverage": "higher",
    "change_scope_coverage": "higher",
    "post_completion_defect_rate": "lower",
    "post_completion_observation_coverage_rate": "higher",
}

_CONTRACT_PLANNING_EVENT_FIELDS = {
    "understanding_evaluated": ("artifact_id", "version", "verified"),
    "change_specification_generated": (
        "protocol",
        "source",
        "understanding_artifact_binding",
        "specification_sha256",
    ),
    "change_specification_saved": (
        "specification_id",
        "version",
        "understanding_artifact_binding",
    ),
    "implementation_plan_generated": (
        "protocol",
        "source",
        "change_specification_binding",
        "implementation_plan_sha256",
    ),
    "plan_saved": ("plan_id", "version", "change_specification_binding"),
}


def _contract_planning_event_evidence(
    events: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep only the persisted identities needed to replay contract planning."""

    result: list[dict[str, Any]] = []
    for event in events:
        event_type = str(event.get("event_type", ""))
        allowed_fields = _CONTRACT_PLANNING_EVENT_FIELDS.get(event_type)
        if allowed_fields is None:
            continue
        payload = event.get("payload", {})
        if not isinstance(payload, dict):
            payload = {}
        result.append(
            {
                "sequence": event.get("sequence"),
                "event_type": event_type,
                "payload": {
                    field: payload[field]
                    for field in allowed_fields
                    if field in payload
                },
            }
        )
    return result
_CODING_PRIMARY_CLAIM_METRICS = (
    "first_pass_success_rate",
    "final_success_rate",
    "mean_repair_cycles",
    "regression_rate",
    "post_completion_defect_rate",
)


@dataclass(frozen=True)
class ProcessSpec:
    name: str
    program: str
    args: tuple[str, ...] = ()
    timeout_seconds: int = 300
    purpose: str = "acceptance"
    visibility: str | None = None
    fixture_sha256: str | None = None
    fixture: str | None = None

    @classmethod
    def from_dict(
        cls,
        value: dict[str, Any],
        label: str,
        *,
        manifest_directory: Path | None = None,
    ) -> "ProcessSpec":
        program = str(value.get("program", "")).strip()
        if not program:
            raise ConfigError(f"{label}.program is required")
        purpose = str(value.get("purpose", "acceptance")).strip().lower()
        if purpose not in {"acceptance", "regression"}:
            raise ConfigError(f"{label}.purpose must be acceptance or regression")
        raw_visibility = value.get("visibility")
        visibility = (
            str(raw_visibility).strip().lower()
            if raw_visibility is not None
            else None
        )
        if visibility not in {None, "hidden", "public"}:
            raise ConfigError(f"{label}.visibility must be hidden or public")
        raw_digest = value.get("fixture_sha256")
        fixture_sha256 = (
            str(raw_digest).strip().lower() if raw_digest is not None else None
        )
        if fixture_sha256 is not None and not re.fullmatch(
            r"[0-9a-f]{64}", fixture_sha256
        ):
            raise ConfigError(
                f"{label}.fixture_sha256 must be 64 lowercase hexadecimal characters"
            )
        raw_fixture = value.get("fixture")
        fixture = str(raw_fixture).strip() if raw_fixture is not None else None
        if fixture == "":
            fixture = None
        if fixture and manifest_directory is not None:
            fixture_path = Path(fixture)
            fixture = str(
                (
                    fixture_path
                    if fixture_path.is_absolute()
                    else manifest_directory / fixture_path
                ).resolve()
            )
        raw_args = value.get("args", [])
        if not isinstance(raw_args, list):
            raise ConfigError(f"{label}.args must be an array")
        return cls(
            name=str(value.get("name", program)),
            program=program,
            args=tuple(str(arg) for arg in raw_args),
            timeout_seconds=max(1, int(value.get("timeout_seconds", 300))),
            purpose=purpose,
            visibility=visibility,
            fixture_sha256=fixture_sha256,
            fixture=fixture,
        )


@dataclass(frozen=True)
class RunnerSpec:
    type: str
    command: ProcessSpec | None = None
    result_protocol: str | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RunnerSpec":
        runner_type = str(value.get("type", "myagent")).lower()
        if runner_type not in {"myagent", "external"}:
            raise ConfigError("runner.type must be myagent or external")
        command = ProcessSpec.from_dict(value, "runner") if runner_type == "external" else None
        raw_protocol = value.get("result_protocol")
        result_protocol = (
            str(raw_protocol).strip() if raw_protocol is not None else None
        )
        if result_protocol and result_protocol != EXTERNAL_RUNNER_PROTOCOL:
            raise ConfigError(
                f"runner.result_protocol must be {EXTERNAL_RUNNER_PROTOCOL}"
            )
        if runner_type != "external" and result_protocol is not None:
            raise ConfigError("runner.result_protocol is only valid for external runners")
        return cls(runner_type, command, result_protocol)


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    repository: Path
    base_ref: str
    prompt: str
    mode: str
    trials: int
    evaluation: tuple[ProcessSpec, ...]
    human_verified: bool = False
    acceptance_scenarios: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, value: dict[str, Any], manifest_directory: Path) -> "BenchmarkCase":
        repository = Path(str(value.get("repository", "")))
        if not repository.is_absolute():
            repository = manifest_directory / repository
        name = str(value.get("name", "")).strip()
        prompt = str(value.get("prompt", "")).strip()
        if not name or not prompt:
            raise ConfigError("Every benchmark case needs name and prompt")
        mode = str(value.get("mode", "bounded"))
        if mode not in {"auto", *[item.value for item in TaskMode]}:
            raise ConfigError(f"Invalid benchmark mode: {mode}")
        evaluation = tuple(
            ProcessSpec.from_dict(
                item,
                f"case {name} evaluation",
                manifest_directory=manifest_directory,
            )
            for item in value.get("evaluation", [])
        )
        if not evaluation:
            raise ConfigError(f"Benchmark case {name} requires at least one evaluation command")
        human_verified = value.get("human_verified", False)
        if not isinstance(human_verified, bool):
            raise ConfigError(f"Benchmark case {name}.human_verified must be true or false")
        raw_acceptance = value.get("acceptance_scenarios", [])
        if not isinstance(raw_acceptance, list) or any(
            not isinstance(item, str) or not item.strip()
            for item in raw_acceptance
        ):
            raise ConfigError(
                f"Benchmark case {name}.acceptance_scenarios must be an array "
                "of non-empty strings"
            )
        acceptance_scenarios = tuple(item.strip() for item in raw_acceptance)
        if len(acceptance_scenarios) != len(set(acceptance_scenarios)):
            raise ConfigError(
                f"Benchmark case {name}.acceptance_scenarios must be unique"
            )
        return cls(
            name=name,
            repository=repository.resolve(),
            base_ref=pinned_commit_sha(
                value.get("base_ref"), f"Benchmark case {name}.base_ref"
            ),
            prompt=prompt,
            mode=mode,
            trials=max(1, int(value.get("trials", 1))),
            evaluation=evaluation,
            human_verified=human_verified,
            acceptance_scenarios=acceptance_scenarios,
        )


@dataclass(frozen=True)
class BenchmarkManifest:
    runner: RunnerSpec
    cases: tuple[BenchmarkCase, ...]
    comparison_track: str = "harness"
    system: str = "myagent"
    model: str = "unspecified"
    release_gate: bool = False
    corpus_evidence: dict[str, Any] | None = None
    post_completion_observation_window_seconds: int | None = None

    @classmethod
    def load(cls, path: str | Path) -> "BenchmarkManifest":
        manifest_path = Path(path).resolve()
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Cannot load benchmark manifest {manifest_path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigError("Benchmark manifest must be a JSON object")
        comparison_track = str(raw.get("comparison_track", "harness")).strip().lower()
        if comparison_track not in {"harness", "product"}:
            raise ConfigError("Benchmark comparison_track must be harness or product")
        system = str(raw.get("system", "myagent")).strip().lower()
        if system not in {"myagent", "claude-code", "codex", "hermes", "other"}:
            raise ConfigError(
                "Benchmark system must be myagent, claude-code, codex, hermes, or other"
            )
        model = str(raw.get("model", "unspecified")).strip() or "unspecified"
        release_gate = raw.get("release_gate", False)
        if not isinstance(release_gate, bool):
            raise ConfigError("Benchmark release_gate must be true or false")
        observation_window = raw.get("post_completion_observation_window_seconds")
        if observation_window is not None and (
            not isinstance(observation_window, int)
            or isinstance(observation_window, bool)
            or observation_window < 1
        ):
            raise ConfigError(
                "Benchmark post_completion_observation_window_seconds must be a positive integer"
            )
        corpus_evidence = normalize_corpus_evidence(raw.get("corpus_evidence"))
        runner = RunnerSpec.from_dict(raw.get("runner", {}))
        if runner.type == "myagent" and system != "myagent":
            raise ConfigError("runner.type myagent requires system=myagent")
        cases = tuple(
            BenchmarkCase.from_dict(item, manifest_path.parent) for item in raw.get("cases", [])
        )
        if not cases:
            raise ConfigError("Benchmark manifest contains no cases")
        names = [case.name for case in cases]
        if len(names) != len(set(names)):
            raise ConfigError("Benchmark case names must be unique")
        fingerprints = [
            (case.repository, case.base_ref, case.prompt, case.mode)
            for case in cases
        ]
        if len(fingerprints) != len(set(fingerprints)):
            raise ConfigError("Benchmark cases must be unique tasks, not duplicated rows")
        if release_gate and len(cases) < 20:
            raise ConfigError(
                "Benchmark release_gate requires at least 20 real cases; "
                f"received {len(cases)}"
            )
        if release_gate and any(not case.human_verified for case in cases):
            raise ConfigError(
                "Benchmark release_gate requires human_verified=true for every coding case"
            )
        if release_gate and (
            any(key not in raw for key in ("comparison_track", "system", "model"))
            or model == "unspecified"
        ):
            raise ConfigError(
                "Benchmark release_gate requires explicit comparison_track, system, and model"
            )
        if release_gate and runner.type == "external" and not runner.result_protocol:
            raise ConfigError(
                "Benchmark release_gate requires external runners to use "
                f"result_protocol={EXTERNAL_RUNNER_PROTOCOL}"
            )
        if release_gate:
            for case in cases:
                purposes = {item.purpose for item in case.evaluation}
                if "acceptance" not in purposes or "regression" not in purposes:
                    raise ConfigError(
                        "Benchmark release_gate requires every coding case to include "
                        "both acceptance and regression evaluation commands; "
                        f"case {case.name!r} is incomplete"
                    )
                if not case.acceptance_scenarios:
                    raise ConfigError(
                        "Benchmark release_gate requires every coding case to declare "
                        "at least one shared acceptance_scenarios item; "
                        f"case {case.name!r} is incomplete"
                    )
                if any(
                    evaluation.visibility != "hidden"
                    or evaluation.fixture_sha256 is None
                    or evaluation.fixture_sha256 == "0" * 64
                    for evaluation in case.evaluation
                ):
                    raise ConfigError(
                        "Benchmark release_gate requires every evaluation command to declare "
                        "visibility=hidden and a non-placeholder fixture_sha256; "
                        f"case {case.name!r} is incomplete"
                    )
                for evaluation in case.evaluation:
                    _validate_release_fixture(
                        evaluation,
                        case_repository=case.repository,
                        manifest_directory=manifest_path.parent,
                        case_name=case.name,
                        verify_digest=False,
                    )
            if corpus_evidence is None:
                raise ConfigError(
                    "Benchmark release_gate requires corpus_evidence from an audited corpus export"
                )
            if corpus_evidence["source_cases"] != len(cases):
                raise ConfigError(
                    "Benchmark corpus_evidence.source_cases must match the manifest case count"
                )
            if not corpus_evidence_release_shape_matches(corpus_evidence, len(cases)):
                raise ConfigError(
                    "Benchmark corpus_evidence must record at least 3 repositories, 3 Git trees, and 5 dimensions"
                )
            if observation_window is None:
                raise ConfigError(
                    "Benchmark release_gate requires a fixed "
                    "post_completion_observation_window_seconds"
                )
        return cls(
            runner,
            cases,
            comparison_track,
            system,
            model,
            release_gate,
            corpus_evidence,
            observation_window,
        )

    def suite_fingerprint(self) -> str:
        payload = [
            {
                "name": case.name,
                "repository": str(case.repository),
                "base_ref": case.base_ref,
                "prompt": case.prompt,
                "mode": case.mode,
                "trials": case.trials,
                "evaluation": [
                    {
                        key: value
                        for key, value in asdict(spec).items()
                        if key != "fixture"
                    }
                    for spec in case.evaluation
                ],
                "acceptance_scenarios": list(case.acceptance_scenarios),
            }
            for case in self.cases
        ]
        if self.corpus_evidence is not None:
            payload.append({"corpus_evidence": self.corpus_evidence})
        payload.append(
            {
                "post_completion_observation_window_seconds": (
                    self.post_completion_observation_window_seconds
                )
            }
        )
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _validate_release_fixture(
    spec: ProcessSpec,
    *,
    case_repository: Path,
    manifest_directory: Path,
    case_name: str,
    verify_digest: bool = True,
) -> None:
    fixture_value = spec.fixture
    if not fixture_value:
        raise ConfigError(
            "Benchmark release_gate requires every hidden evaluation to declare "
            f"fixture: case {case_name!r}, evaluation {spec.name!r}"
        )
    fixture = Path(fixture_value)
    fixture = (
        fixture if fixture.is_absolute() else manifest_directory / fixture
    ).resolve()
    try:
        fixture.relative_to(case_repository.resolve())
    except ValueError:
        pass
    else:
        raise ConfigError(
            "Benchmark release_gate hidden evaluation fixtures must be outside "
            f"the agent repository: case {case_name!r}, evaluation {spec.name!r}"
        )
    actual_digest = _path_digest(fixture)
    if actual_digest is None:
        raise ConfigError(
            "Benchmark release_gate hidden evaluation fixture does not exist or "
            f"is unreadable: {fixture}"
        )
    if verify_digest and actual_digest != spec.fixture_sha256:
        raise ConfigError(
            "Benchmark release_gate hidden evaluation fixture_sha256 does not "
            f"match fixture content: {fixture}"
        )
    target = os.path.normcase(str(fixture))
    referenced = False
    for part in (spec.program, *spec.args):
        if not str(part).strip() or str(part).startswith("-"):
            continue
        candidate = Path(str(part))
        candidate = (
            candidate if candidate.is_absolute() else manifest_directory / candidate
        ).resolve()
        if os.path.normcase(str(candidate)) == target:
            referenced = True
            break
    if not referenced:
        raise ConfigError(
            "Benchmark release_gate hidden evaluation command must explicitly "
            f"execute its fixture: case {case_name!r}, evaluation {spec.name!r}"
        )


def _path_digest(path: Path) -> str | None:
    digest = hashlib.sha256()
    try:
        if path.is_file():
            digest.update(path.read_bytes())
        elif path.is_dir():
            for item in sorted(
                candidate for candidate in path.rglob("*") if candidate.is_file()
            ):
                digest.update(item.relative_to(path).as_posix().encode("utf-8"))
                digest.update(b"\x00")
                digest.update(item.read_bytes())
                digest.update(b"\x00")
        else:
            return None
    except OSError:
        return None
    return digest.hexdigest()


@dataclass(frozen=True)
class ProcessResult:
    name: str
    passed: bool
    exit_code: int | None
    duration_seconds: float
    output: str
    purpose: str = "acceptance"
    visibility: str | None = None
    fixture_sha256: str | None = None


def _pending_runtime_scenario_ids(
    scenarios: Any, verification_checks: Any, verification_evidence: Any = None
) -> list[str]:
    automated_scenarios_recorded = isinstance(verification_checks, list) and any(
        isinstance(check, dict)
        and check.get("name") == "behavioral-scenarios-automated"
        and check.get("automated") is True
        and check.get("status") in {"passed", "failed"}
        for check in verification_checks
    )
    return [
        str(scenario["id"])
        for scenario in (scenarios if isinstance(scenarios, list) else [])
        if isinstance(scenario, dict)
        and scenario.get("id")
        and not (
            automated_scenarios_recorded
            and scenario_can_anchor_acceptance(
                scenario,
                verification=verification_evidence,
                require_verification_binding=True,
            )
        )
    ]


class BenchmarkRunner:
    def __init__(
        self,
        manifest: BenchmarkManifest,
        *,
        allow_external_credentials: bool = False,
    ) -> None:
        self.manifest = manifest
        self.allow_external_credentials = allow_external_credentials
        excluded_roots = tuple(case.repository for case in manifest.cases)
        self.git_executable = resolve_executable("git", excluded_roots=excluded_roots)
        self.taskkill_executable = resolve_executable(
            "taskkill", excluded_roots=excluded_roots
        )
        self.model_key_env = load_user_config().models.api_key_env

    def command_preview(self, *, resolve_executables: bool = True) -> list[dict[str, Any]]:
        preview: list[dict[str, Any]] = []
        for case in self.manifest.cases:
            values = {
                "prompt": case.prompt,
                "workspace": "<temporary-worktree>",
                "mode": case.mode,
                "result": "<runner-result-json>",
                "transcript": "<persistent-runner-transcript-jsonl>",
            }
            if self.manifest.runner.type == "external":
                assert self.manifest.runner.command is not None
                preview.append(
                    self._preview_command(
                        case,
                        "runner",
                        self.manifest.runner.command,
                        values,
                        resolve_executables=resolve_executables,
                    )
                )
            for evaluation in case.evaluation:
                preview.append(
                    self._preview_command(
                        case, "evaluation", evaluation, values,
                        resolve_executables=resolve_executables,
                    )
                )
        return preview

    def validate(self) -> list[dict[str, Any]]:
        """Validate repositories, baselines, and executables without running cases."""
        for case in self.manifest.cases:
            self._validate_repository(case)
        return self.command_preview(resolve_executables=True)

    @staticmethod
    def _preview_command(
        case: BenchmarkCase,
        kind: str,
        spec: ProcessSpec,
        values: dict[str, str],
        *,
        resolve_executables: bool = True,
    ) -> dict[str, Any]:
        args = tuple(_format_argument(arg, values) for arg in spec.args)
        program = _format_argument(spec.program, values)
        argv = (
            _resolve_process_argv(spec, values, (case.repository,))
            if resolve_executables
            else (program, *args)
        )
        return {
            "case": case.name,
            "base_ref": case.base_ref,
            "kind": kind,
            "name": spec.name,
            "purpose": spec.purpose if kind == "evaluation" else None,
            "argv": list(argv),
        }

    def run(self, *, output_path: str | Path | None = None) -> dict[str, Any]:
        started = time.time()
        results: list[dict[str, Any]] = []
        report_path = Path(output_path).resolve() if output_path is not None else None
        if (
            self.manifest.release_gate
            and self.manifest.runner.type == "external"
            and report_path is None
        ):
            raise ConfigError(
                "External release benchmarks require output_path so raw transcripts persist"
            )
        evidence_directory = (
            report_path.with_suffix(report_path.suffix + ".evidence")
            if report_path is not None and self.manifest.runner.type == "external"
            else None
        )
        for case in self.manifest.cases:
            self._validate_repository(case)
            for trial in range(1, case.trials + 1):
                results.append(
                    self._run_trial(
                        case,
                        trial,
                        evidence_directory=evidence_directory,
                        report_directory=(report_path.parent if report_path is not None else None),
                    )
                )
        passed = sum(bool(item["passed"]) for item in results)
        return {
            "runner": self.manifest.runner.type,
            "runner_protocol": self.manifest.runner.result_protocol,
            "comparison_track": self.manifest.comparison_track,
            "system": self.manifest.system,
            "model": self.manifest.model,
            "release_gate": self.manifest.release_gate,
            "corpus_evidence": self.manifest.corpus_evidence,
            "suite_fingerprint": self.manifest.suite_fingerprint(),
            "metric_definition_version": CODING_METRIC_DEFINITION_VERSION,
            "post_completion_observation_window_seconds": (
                self.manifest.post_completion_observation_window_seconds
            ),
            "started_at_unix": started,
            "duration_seconds": time.time() - started,
            "evidence_directory": (
                _relative_or_absolute_path(evidence_directory, report_path.parent)
                if evidence_directory is not None and report_path is not None
                else None
            ),
            "trials": len(results),
            "passed": passed,
            "pass_rate": passed / len(results),
            "coding_metrics": compute_coding_metrics(
                [_trial_metric_row(item) for item in results]
            ),
            "results": results,
        }

    def _run_trial(
        self,
        case: BenchmarkCase,
        trial: int,
        *,
        evidence_directory: Path | None,
        report_directory: Path | None,
    ) -> dict[str, Any]:
        temporary_root = Path(tempfile.mkdtemp(prefix="myagent-benchmark-"))
        worktree = temporary_root / "worktree"
        worktree_method: str | None = None
        task_result: dict[str, Any] = {}
        agent_completed_at: float | None = None
        trial_started = time.monotonic()
        try:
            if self.git_executable is None:
                raise ConfigError("Git executable is unavailable outside benchmark repositories")
            worktree_method = materialize_pinned_worktree(
                git=self.git_executable,
                repository=case.repository,
                base_ref=case.base_ref,
                destination=worktree,
                env=self._internal_environment(),
            )
            if self.manifest.runner.type == "myagent":
                task_result = self._run_myagent(
                    case,
                    worktree,
                    expected_model=self.manifest.model,
                    comparison_track=self.manifest.comparison_track,
                    release_gate=self.manifest.release_gate,
                )
                if task_result.get("state") in {
                    RuntimeState.COMPLETE.value,
                    RuntimeState.ACCEPTANCE_PENDING.value,
                }:
                    agent_completed_at = time.time()
            else:
                assert self.manifest.runner.command is not None
                runner_result_path = temporary_root / "runner-result.json"
                transcript_target = (
                    evidence_directory
                    / _benchmark_evidence_filename(
                        self.manifest.system, case.name, trial
                    )
                    if evidence_directory is not None
                    else temporary_root / "runner-transcript.jsonl"
                )
                try:
                    transcript_target.unlink(missing_ok=True)
                except OSError as exc:
                    raise ConfigError(
                        f"Cannot replace stale benchmark transcript {transcript_target}: {exc}"
                    ) from exc
                external = _run_process(
                    self.manifest.runner.command,
                    worktree,
                    {
                        "prompt": case.prompt,
                        "workspace": str(worktree),
                        "mode": case.mode,
                        "result": str(runner_result_path),
                        "transcript": str(transcript_target),
                    },
                    environment=self._runner_environment(),
                    excluded_roots=(case.repository, worktree),
                    taskkill_executable=self.taskkill_executable,
                )
                task_result = (
                    _load_external_runner_result(
                        runner_result_path,
                        external,
                        expected_system=self.manifest.system,
                        expected_model=self.manifest.model,
                        expected_base_ref=case.base_ref,
                        expected_prompt=case.prompt,
                    )
                    if self.manifest.runner.result_protocol
                    else {
                        "state": "complete" if external.passed else "blocked",
                        "runner_process": asdict(external),
                    }
                )
                if task_result.get("state") in {
                    RuntimeState.COMPLETE.value,
                    RuntimeState.ACCEPTANCE_PENDING.value,
                }:
                    agent_completed_at = time.time()
                if self.manifest.runner.result_protocol:
                    _persist_external_runner_transcript(
                        task_result,
                        runner_result_path=runner_result_path,
                        destination=transcript_target,
                        report_directory=report_directory,
                        required=self.manifest.release_gate,
                    )
            _attach_case_acceptance(
                task_result,
                case.acceptance_scenarios,
                authoritative=self.manifest.release_gate,
            )

            evaluations = [
                _run_process(
                    spec,
                    worktree,
                    {"workspace": str(worktree)},
                    environment=self._internal_environment(),
                    excluded_roots=(case.repository, worktree),
                    taskkill_executable=self.taskkill_executable,
                )
                for spec in case.evaluation
            ]
            diff_metrics = _git_diff_metrics(
                worktree,
                self.git_executable,
                self._internal_environment(),
            )
            evaluated_commit = _git_resolve_commit(
                worktree, self.git_executable, self._internal_environment()
            )
            agent_passed = task_result.get("state") in {
                RuntimeState.COMPLETE.value,
                RuntimeState.ACCEPTANCE_PENDING.value,
            }
            automated_passed = agent_passed and all(item.passed for item in evaluations)
            manual_pending = bool(task_result.get("manual_acceptance_pending"))
            manual_failed = bool(task_result.get("manual_acceptance_failed"))
            passed = automated_passed and not manual_pending and not manual_failed
            finished_at = time.time()
            task_result["post_completion_observation_window_seconds"] = (
                self.manifest.post_completion_observation_window_seconds
            )
            trial_result = {
                "case": case.name,
                "base_ref": case.base_ref,
                "evaluated_commit": evaluated_commit,
                "prompt_sha256": hashlib.sha256(
                    case.prompt.encode("utf-8")
                ).hexdigest(),
                "trial": trial,
                "passed": passed,
                "automated_passed": automated_passed,
                "finished_at_unix": finished_at,
                "agent_completed_at_unix": agent_completed_at,
                "duration_seconds": time.monotonic() - trial_started,
                "task": task_result,
                "evaluation": [asdict(item) for item in evaluations],
                "diff": diff_metrics,
                "failure_classification": (
                    None
                    if passed or (automated_passed and manual_pending and not manual_failed)
                    else _classify_trial_failure(
                        agent_passed=agent_passed,
                        task_result=task_result,
                        evaluations=evaluations,
                    )
                ),
            }
            _refresh_benchmark_requirement_coverage(trial_result)
            if "repair_cycles" in task_result:
                task_result["first_pass_success"] = _trial_metric_row(trial_result)[
                    "first_pass_success"
                ]
            return trial_result
        except Exception as exc:
            finished_at = time.time()
            task_result["post_completion_observation_window_seconds"] = (
                self.manifest.post_completion_observation_window_seconds
            )
            return {
                "case": case.name,
                "base_ref": case.base_ref,
                "prompt_sha256": hashlib.sha256(
                    case.prompt.encode("utf-8")
                ).hexdigest(),
                "trial": trial,
                "passed": False,
                "automated_passed": False,
                "finished_at_unix": finished_at,
                "agent_completed_at_unix": agent_completed_at,
                "duration_seconds": time.monotonic() - trial_started,
                "error": str(exc),
                "task": task_result,
                "evaluation": [],
                "diff": {},
                "failure_classification": classify_failure(environment_error=True),
            }
        finally:
            cleanup_pinned_worktree(
                git=self.git_executable,
                repository=case.repository,
                destination=worktree,
                method=worktree_method,
                env=self._internal_environment(),
            )
            shutil.rmtree(temporary_root, ignore_errors=True)

    def _internal_environment(self) -> dict[str, str]:
        extra_names = (self.model_key_env,) if self.model_key_env else ()
        return sanitized_environment(
            extra_names,
            extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"),
        )

    def _runner_environment(self) -> dict[str, str]:
        if self.allow_external_credentials:
            return sanitized_environment(strip_sensitive=False)
        return self._internal_environment()

    @staticmethod
    def _run_myagent(
        case: BenchmarkCase,
        worktree: Path,
        *,
        expected_model: str,
        comparison_track: str,
        release_gate: bool,
    ) -> dict[str, Any]:
        config = load_effective_config(worktree)
        actual_model, reviewer_model = _validate_benchmark_agent_configuration(
            config,
            expected_model=expected_model,
            comparison_track=comparison_track,
            release_gate=release_gate,
        )
        config = _coding_benchmark_runtime_config(
            config,
            release_gate=release_gate,
        )
        reviewer_model = (
            (
                config.review.model
                or config.models.review_model
                or config.models.model
            )
            if config.review.enabled
            else None
        )
        executor_provider = UsageTrackingProvider(_benchmark_provider(config.models))
        raw_reviewer_provider = _benchmark_reviewer_provider(config)
        reviewer_provider = (
            UsageTrackingProvider(raw_reviewer_provider)
            if raw_reviewer_provider is not None
            else None
        )
        runtime = AgentRuntime(
            config,
            executor_provider,
            reviewer_provider=reviewer_provider,
            verification_trust_root=case.repository,
        )
        try:
            result = runtime.run(
                case.prompt,
                None if case.mode == "auto" else TaskMode(case.mode),
            )
            events = runtime.store.list_events(result.task_id)
            usage_breakdown = {
                "executor": executor_provider.usage_snapshot(),
                "reviewer": (
                    reviewer_provider.usage_snapshot()
                    if reviewer_provider is not None
                    else _empty_usage_metrics()
                ),
            }
            usage = _sum_usage_metrics(usage_breakdown.values())
            task = runtime.store.get_task(result.task_id)
            classification_events = _failure_classification_events(events)
            review_events = [
                event.get("payload", {})
                for event in events
                if event.get("event_type") == "llm_review_completed"
            ]
            understanding_review_events = [
                event.get("payload", {})
                for event in events
                if event.get("event_type") == "understanding_review_completed"
            ]
            latest_review = review_events[-1] if review_events else {}
            latest_understanding_review = (
                understanding_review_events[-1]
                if understanding_review_events
                else {}
            )
            acceptance_repair_contracts = [
                event.get("payload", {})
                for event in events
                if event.get("event_type") == "acceptance_repair_required"
            ]
            acceptance_repair_resolutions = [
                event.get("payload", {})
                for event in events
                if event.get("event_type") == "acceptance_repair_resolved"
            ]
            understanding_reinvestigation_contracts = [
                event.get("payload", {})
                for event in events
                if event.get("event_type")
                == "understanding_reinvestigation_required"
            ]
            understanding_reinvestigation_resolutions = [
                event.get("payload", {})
                for event in events
                if event.get("event_type")
                == "understanding_reinvestigation_resolved"
            ]
            repair_cycle_evidence = _myagent_repair_cycle_evidence(events)
            runtime_configuration_events = [
                event.get("payload", {})
                for event in events
                if event.get("event_type") == "runtime_configuration"
            ]
            runtime_configuration = (
                runtime_configuration_events[-1]
                if runtime_configuration_events
                else {}
            )
            understanding_record = runtime.store.latest_understanding(result.task_id)
            understanding_artifact = (
                understanding_record.get("artifact", {})
                if isinstance(understanding_record, dict)
                else {}
            )
            try:
                understanding_artifact_identity = (
                    understanding_artifact_binding(understanding_record)
                    if isinstance(understanding_record, dict)
                    else {}
                )
            except ValueError:
                # Legacy/non-release runner doubles may expose only artifact
                # content. Preserve diagnostic reports; release validation
                # below still requires the complete persisted identity.
                understanding_artifact_identity = {}
            specification_record = runtime.store.latest_change_specification(
                result.task_id
            )
            change_specification = (
                specification_record.get("specification", {})
                if isinstance(specification_record, dict)
                else {}
            )
            try:
                change_specification_identity = (
                    change_specification_binding(specification_record)
                    if isinstance(specification_record, dict)
                    else {}
                )
            except ValueError:
                change_specification_identity = {}
            specification_history_loader = getattr(
                runtime.store, "list_change_specifications", None
            )
            if callable(specification_history_loader):
                change_specifications = specification_history_loader(result.task_id)
            elif isinstance(specification_record, dict):
                change_specifications = [specification_record]
            else:
                change_specifications = []
            implementation_plan = runtime.store.latest_plan(result.task_id)
            implementation_plans = runtime.store.applied_plans(result.task_id)
            applied_plan_records_loader = getattr(
                runtime.store, "applied_plan_records", None
            )
            implementation_plan_records = (
                applied_plan_records_loader(result.task_id)
                if callable(applied_plan_records_loader)
                else []
            )
            contract_planning_events = _contract_planning_event_evidence(events)
            contract_planning = audit_contract_planning_sequence(
                contract_planning_events,
                change_specifications,
                implementation_plan_records,
            )
            verification_runs = runtime.store.list_verifications(result.task_id)
            latest_verification = verification_runs[-1] if verification_runs else {}
            verification_payload = latest_verification.get("result", {})
            verification_checks = (
                verification_payload.get("checks", [])
                if isinstance(verification_payload, dict)
                else []
            )
            manual_checks = [
                item
                for item in verification_checks
                if isinstance(item, dict) and item.get("automated") is False
            ]
            coverage = latest_review.get("requirement_coverage", [])
            coverage_ratio = _coverage_ratio(coverage)
            scenario_events = [
                event.get("payload", {})
                for event in events
                if event.get("event_type") == "behavioral_scenarios_generated"
            ]
            scenario_audit_events = [
                event.get("payload", {})
                for event in events
                if event.get("event_type") == "behavioral_scenarios_audited"
            ]
            impact_events = [
                event.get("payload", {})
                for event in events
                if event.get("event_type") == "impact_report_generated"
            ]
            scope_events = [
                event.get("payload", {})
                for event in events
                if event.get("event_type") == "change_scope_audited"
            ]
            scope_audit = scope_events[-1] if scope_events else {}
            scenarios = scenario_events[-1].get("scenarios", []) if scenario_events else []
            manual_scenario_ids = _pending_runtime_scenario_ids(
                scenarios, verification_checks, latest_verification
            )
            applied_changeset_evidence = _applied_changeset_evidence(
                runtime.store, result.task_id
            )
            latest_impact = impact_events[-1] if impact_events else {}
            return {
                "task_id": result.task_id,
                "state": result.state.value,
                "mode": result.mode.value,
                "retries": task["retries"],
                "repair_cycles": len(repair_cycle_evidence),
                "repair_cycle_method": MYAGENT_REPAIR_CYCLE_METHOD,
                "repair_cycle_evidence": repair_cycle_evidence,
                "message": result.message,
                "usage": usage,
                "usage_breakdown": usage_breakdown,
                "agent_configuration": {
                    "executor_model": actual_model,
                    "executor_provider": config.models.provider,
                    "executor_endpoint": config.models.base_url,
                    "review_enabled": bool(config.review.enabled),
                    "reviewer_model": reviewer_model,
                    "reviewer_provider": runtime_configuration.get(
                        "reviewer", {}
                    ).get("provider"),
                    "reviewer_endpoint": runtime_configuration.get(
                        "reviewer", {}
                    ).get("base_url"),
                    "reviewer_same_model_identity": runtime_configuration.get(
                        "reviewer", {}
                    ).get("same_model_identity"),
                    "distinct_reviewer_model_required": bool(
                        config.review.require_distinct_model
                    ),
                    "release_profile": bool(config.release.enabled),
                    "strict_task_analysis": bool(config.strict_task_analysis),
                    "independent_critic_required": bool(
                        config.require_independent_critic
                    ),
                    "require_independent_tool_query": bool(
                        config.review.require_independent_tool_query
                    ),
                    "directional_relationship_query": bool(
                        runtime_configuration.get("reviewer", {}).get(
                            "directional_relationship_query"
                        )
                    ),
                },
                "failure_classification": (
                    classification_events[-1]["classification"]
                    if result.state == RuntimeState.BLOCKED and classification_events
                    else None
                ),
                "failure_classification_protocol": STRUCTURED_FAILURE_PROTOCOL,
                "failure_classification_events": classification_events,
                "automated_verification_passed": bool(
                    verification_payload.get("passed")
                )
                if isinstance(verification_payload, dict)
                else False,
                "verification_evidence": _verification_run_evidence(
                    latest_verification
                ),
                "manual_acceptance_pending": bool(manual_checks),
                "manual_acceptance_checks": manual_checks,
                "manual_acceptance_scenario_ids": manual_scenario_ids,
                "agent_requirement_coverage": coverage_ratio,
                "acceptance_review": latest_review,
                "acceptance_model_events": [event for event in events
                    if event.get("event_type") == "model_call_completed"
                    and event.get("payload", {}).get("phase") == "acceptance_reviewer"
                    and event.get("payload", {}).get("call_audit", {}).get("delivery")],
                "acceptance_repair_contracts": acceptance_repair_contracts,
                "acceptance_repair_resolutions": acceptance_repair_resolutions,
                "understanding_reinvestigation_contracts": (
                    understanding_reinvestigation_contracts
                ),
                "understanding_reinvestigation_resolutions": (
                    understanding_reinvestigation_resolutions
                ),
                "understanding_review": latest_understanding_review,
                "understanding_review_passed": (
                    str(latest_understanding_review.get("verdict", "")).lower()
                    == "pass"
                    if latest_understanding_review
                    else None
                ),
                "verified_critical_relationships": (
                    understanding_artifact.get("critical_relationships", [])
                    if isinstance(understanding_artifact, dict)
                    else []
                ),
                "understanding_artifact": understanding_artifact,
                "understanding_artifact_identity": understanding_artifact_identity,
                "change_specification": change_specification,
                "change_specification_identity": change_specification_identity,
                "change_specifications": change_specifications,
                "implementation_plan": (
                    implementation_plan.to_dict()
                    if isinstance(implementation_plan, Plan)
                    else {}
                ),
                "implementation_plans": [
                    plan.to_dict() for plan in implementation_plans
                ],
                "implementation_plan_records": implementation_plan_records,
                "contract_planning_events": contract_planning_events,
                "contract_planning": contract_planning,
                "behavioral_scenarios": scenarios,
                "behavioral_scenario_audit": (
                    scenario_audit_events[-1] if scenario_audit_events else {}
                ),
                "impact_report": latest_impact,
                "symbol_attribution": (
                    latest_impact.get("symbol_attribution", {})
                    if isinstance(latest_impact, dict)
                    else {}
                ),
                "applied_changesets": applied_changeset_evidence,
                "change_scope_audit": scope_audit,
                "change_scope_coverage": _change_scope_coverage(scope_audit),
                "post_completion_defects": runtime.store.count_post_completion_defects(result.task_id),
            }
        finally:
            runtime.close()

    def _validate_repository(self, case: BenchmarkCase) -> None:
        if not case.repository.is_dir():
            raise ConfigError(f"Benchmark repository does not exist: {case.repository}")
        if self.git_executable is None:
            raise ConfigError("Git executable is unavailable outside benchmark repositories")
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
            env=self._internal_environment(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
            check=False,
        )
        resolved = completed.stdout.decode("ascii", errors="ignore").strip().lower()
        if completed.returncode != 0 or resolved != case.base_ref:
            raise ConfigError(f"Invalid base_ref {case.base_ref!r} for {case.repository}")
        project_config = case.repository / ".agent.toml"
        if (
            self.manifest.runner.type == "myagent"
            and project_config.exists()
            and not is_project_config_trusted(case.repository)
        ):
            raise ConfigError(
                "Benchmark repository configuration is not trusted. Review it, then run "
                f"'myagent --project {case.repository} trust'."
            )
        if self.manifest.runner.type == "myagent":
            config = load_effective_config(case.repository)
            _validate_benchmark_agent_configuration(
                config,
                expected_model=self.manifest.model,
                comparison_track=self.manifest.comparison_track,
                release_gate=self.manifest.release_gate,
            )
            _validate_benchmark_model_credentials(config)
        if self.manifest.release_gate:
            for evaluation in case.evaluation:
                _validate_release_fixture(
                    evaluation,
                    case_repository=case.repository,
                    manifest_directory=case.repository,
                    case_name=case.name,
                    verify_digest=True,
                )


def write_benchmark_result(result: dict[str, Any], output_path: str | Path) -> Path:
    path = Path(output_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    os.replace(temporary, path)
    return path


def update_benchmark_acceptance(
    report_path: str | Path,
    *,
    case: str,
    trial: int,
    scenario_id: str | None = None,
    passed: bool | None = None,
    note: str = "",
    defect: str | None = None,
    source: str = "manual",
    severity: str = "medium",
    reviewed_by: str = "",
    evidence_ref: str = "",
) -> dict[str, Any]:
    """Persist delayed human acceptance evidence into a benchmark report."""
    path = Path(report_path).resolve()
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load benchmark result {path}: {exc}") from exc
    if not isinstance(report, dict) or not isinstance(report.get("results"), list):
        raise ConfigError("Benchmark result must contain a results array")
    matches = [
        item for item in report["results"]
        if isinstance(item, dict)
        and str(item.get("case")) == case
        and int(item.get("trial", 0)) == trial
    ]
    if len(matches) != 1:
        raise ConfigError(f"Expected one benchmark trial for {case!r} trial {trial}")
    result = matches[0]
    task = result.setdefault("task", {})
    if not isinstance(task, dict):
        raise ConfigError("Benchmark trial task must be an object")
    automated_passed = result.get("automated_passed")
    if _agent_declared_completion(result):
        was_completed = True
        if (
            report.get("metric_definition_version")
            == CODING_METRIC_DEFINITION_VERSION
            and not _finite_timestamp(result.get("agent_completed_at_unix"))
        ):
            raise ConfigError("Completed trial has no valid agent completion timestamp")
    elif task.get("state") == RuntimeState.BLOCKED.value:
        was_completed = False
    elif isinstance(automated_passed, bool):
        was_completed = automated_passed
    else:
        # Legacy reports did not distinguish an automated completion from a
        # trial that was still waiting for manual acceptance.  Preserve that
        # interpretation when updating an old report; current runner output
        # always carries the explicit field.
        was_completed = bool(
            result.get("passed") is True
            and not task.get("manual_acceptance_pending")
            and not task.get("manual_acceptance_failed")
        )
        result["automated_passed"] = was_completed
    if scenario_id is None and passed is not None:
        raise ConfigError(
            "A scenario result requires scenario_id so acceptance is bound to a behavior"
        )
    acceptance_history = task.setdefault("acceptance_evidence", [])
    if not isinstance(acceptance_history, list):
        raise ConfigError("acceptance_evidence must be an array")
    scenario: dict[str, Any] | None = None
    if scenario_id is not None:
        if passed is None:
            raise ConfigError("A scenario result requires passed=true or false")
        scenarios = task.get("behavioral_scenarios", [])
        if not isinstance(scenarios, list):
            raise ConfigError("behavioral_scenarios must be an array")
        scenario = next(
            (
                item for item in scenarios
                if isinstance(item, dict) and str(item.get("id")) == scenario_id
            ),
            None,
        )
        if scenario is None:
            raise ConfigError(f"Unknown benchmark scenario: {scenario_id}")
        verification_status = str(
            scenario.get("verification_status", "")
        ).strip().lower()
        # Delayed human acceptance must never rewrite an automated result as
        # if it were a manual observation.  New runtime reports always carry
        # this field; an explicit non-manual value is therefore a hard
        # boundary.  Legacy external reports may omit it and remain usable in
        # compatibility mode, while release reports are fail-closed below.
        if verification_status and verification_status != "manual":
            raise ConfigError(
                "Only scenarios with verification_status=manual can receive "
                "benchmark acceptance results"
            )
        if report.get("release_gate") is True and verification_status != "manual":
            raise ConfigError(
                "Release benchmark acceptance requires explicit "
                "verification_status=manual"
            )
        scenario["manual_result"] = "passed" if passed else "failed"
        scenario["manual_note"] = note.strip()
    automatic_defect = (
        (note.strip() or str(scenario.get("scenario", "")).strip())
        if scenario is not None and passed is False and defect is None
        else None
    )
    defect_summary = defect if defect is not None else automatic_defect
    if report.get("release_gate") is True and (
        not reviewed_by.strip() or not evidence_ref.strip()
    ):
        raise ConfigError(
            "Release benchmark acceptance requires reviewed_by and evidence_ref"
        )
    if defect_summary is not None and not was_completed and scenario is None:
        raise ConfigError(
            "A standalone post-completion defect requires a trial that already passed"
        )
    if defect_summary is not None and was_completed:
        summary = defect_summary.strip()
        if not summary:
            raise ConfigError("defect summary cannot be empty")
        if source not in {"manual", "frontend", "api", "integration", "production"}:
            raise ConfigError("unsupported defect source")
        if severity not in {"low", "medium", "high", "critical"}:
            raise ConfigError("unsupported defect severity")
        defects = task.setdefault("post_completion_defect_records", [])
        if not isinstance(defects, list):
            raise ConfigError("post_completion_defect_records must be an array")
        existing = next(
            (
                item for item in defects
                if isinstance(item, dict)
                and scenario_id is not None
                and str(item.get("scenario_id", "")) == scenario_id
                and str(item.get("summary", "")).strip() == summary
            ),
            None,
        )
        if existing is None:
            defects.append(
                {
                    "summary": summary,
                    "source": source,
                    "severity": severity,
                    "resolved": False,
                    "scenario_id": scenario_id,
                }
            )
        else:
            existing["summary"] = summary
            existing["source"] = source
            existing["severity"] = severity
            existing["resolved"] = False
    elif scenario_id is not None and passed is True:
        defects = task.get("post_completion_defect_records", [])
        if isinstance(defects, list):
            for item in defects:
                if (
                    isinstance(item, dict)
                    and str(item.get("scenario_id", "")) == scenario_id
                ):
                    item["resolved"] = True
    acceptance_history.append(
        {
            "scenario_id": scenario_id,
            "result": (
                "passed" if passed is True else "failed" if passed is False else None
            ),
            "note": note.strip(),
            "defect": defect_summary.strip() if defect_summary is not None else None,
            "source": source if defect_summary is not None else "manual",
            "severity": severity if defect_summary is not None else None,
            "reviewed_by": reviewed_by.strip(),
            "evidence_ref": evidence_ref.strip(),
            "recorded_at_unix": time.time(),
            "post_completion": was_completed,
        }
    )
    scenarios = task.get("behavioral_scenarios", [])
    configured_pending = task.get("manual_acceptance_scenario_ids")
    pending_ids = (
        {str(item) for item in configured_pending}
        if isinstance(configured_pending, list)
        else {
            str(item.get("id")) for item in scenarios
            if isinstance(item, dict) and item.get("id")
        }
    )
    pending = [
        item for item in scenarios
        if isinstance(item, dict)
        and str(item.get("id")) in pending_ids
        and item.get("manual_result") not in {"passed", "failed"}
    ]
    failed = [
        item for item in scenarios
        if isinstance(item, dict)
        and str(item.get("id")) in pending_ids
        and item.get("manual_result") == "failed"
    ]
    task["manual_acceptance_pending"] = bool(pending)
    task["manual_acceptance_failed"] = bool(failed)
    defect_records = task.setdefault("post_completion_defect_records", [])
    if not isinstance(defect_records, list):
        raise ConfigError("post_completion_defect_records must be an array")
    task["post_completion_defects"] = len(defect_records)
    task["unresolved_post_completion_defects"] = sum(
        isinstance(item, dict) and not bool(item.get("resolved"))
        for item in defect_records
    )
    _refresh_benchmark_requirement_coverage(result)
    automated_passed = bool(result.get("automated_passed", result.get("passed")))
    result["automated_passed"] = automated_passed
    result["passed"] = bool(
        automated_passed
        and not task["manual_acceptance_pending"]
        and not task["manual_acceptance_failed"]
    )
    if result["passed"] or (
        automated_passed and task["manual_acceptance_pending"]
    ):
        result["failure_classification"] = None
    elif automated_passed or task["manual_acceptance_failed"]:
        result["failure_classification"] = "implementation_failure"
    task["first_pass_success"] = _trial_metric_row(result)["first_pass_success"]
    report_results = [item for item in report["results"] if isinstance(item, dict)]
    report["trials"] = len(report_results)
    report["passed"] = sum(bool(item.get("passed")) for item in report_results)
    report["pass_rate"] = (
        report["passed"] / report["trials"] if report["trials"] else 0.0
    )
    report["coding_metrics"] = compute_coding_metrics(
        [_trial_metric_row(item) for item in report_results]
    )
    write_benchmark_result(report, path)
    return {
        "report": str(path),
        "case": case,
        "trial": trial,
        "manual_acceptance_pending": task["manual_acceptance_pending"],
        "manual_acceptance_failed": task["manual_acceptance_failed"],
        "post_completion_defects": task["post_completion_defects"],
        "unresolved_post_completion_defects": task["unresolved_post_completion_defects"],
        "coding_metrics": report["coding_metrics"],
    }


def record_post_completion_observation(
    report_path: str | Path,
    *,
    case: str,
    trial: int,
    scenario_id: str,
    reviewed_by: str,
    evidence_ref: str,
    source: str = "manual",
) -> dict[str, Any]:
    """Record that one shared user-path scenario was observed after completion."""
    path = Path(report_path).resolve()
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load benchmark result {path}: {exc}") from exc
    if not isinstance(report, dict) or not isinstance(report.get("results"), list):
        raise ConfigError("Benchmark result must contain a results array")
    if report.get("metric_definition_version") != CODING_METRIC_DEFINITION_VERSION:
        raise ConfigError("Post-completion observations require a current metric report")
    window_seconds = report.get("post_completion_observation_window_seconds")
    if (
        not isinstance(window_seconds, int)
        or isinstance(window_seconds, bool)
        or window_seconds < 1
    ):
        raise ConfigError(
            "The benchmark manifest must declare a fixed post-completion observation window"
        )
    matches = [
        item for item in report["results"]
        if isinstance(item, dict)
        and str(item.get("case")) == case
        and int(item.get("trial", 0)) == trial
    ]
    if len(matches) != 1:
        raise ConfigError(f"Expected one benchmark trial for {case!r} trial {trial}")
    result = matches[0]
    task = result.get("task")
    if not isinstance(task, dict):
        raise ConfigError("Benchmark trial task must be an object")
    if not _agent_declared_completion(result):
        raise ConfigError("Post-completion observation requires an Agent-completed trial")
    completed_at = result.get("agent_completed_at_unix")
    if not _finite_timestamp(completed_at):
        raise ConfigError("Benchmark trial has no valid agent completion timestamp")
    required_ids = task.get("manual_acceptance_scenario_ids")
    if not isinstance(required_ids, list) or scenario_id not in {
        str(item) for item in required_ids
    }:
        raise ConfigError("Observation scenario is not part of the shared acceptance contract")
    scenarios = task.get("behavioral_scenarios")
    scenario = next(
        (
            item for item in scenarios
            if isinstance(item, dict) and str(item.get("id")) == scenario_id
        ),
        None,
    ) if isinstance(scenarios, list) else None
    if not isinstance(scenario, dict) or scenario.get("manual_result") not in {
        "passed", "failed"
    }:
        raise ConfigError("Record manual acceptance for the scenario before post-completion observation")
    history = task.get("acceptance_evidence")
    if not isinstance(history, list) or not any(
        isinstance(item, dict)
        and str(item.get("scenario_id", "")) == scenario_id
        and item.get("result") == scenario.get("manual_result")
        and _acceptance_observation_evidence_valid(item)
        for item in history
    ):
        raise ConfigError("Post-completion observation requires recorded manual acceptance evidence")
    if not reviewed_by.strip() or not evidence_ref.strip():
        raise ConfigError("Post-completion observation requires reviewed_by and evidence_ref")
    if source not in {"manual", "frontend", "api", "integration", "production"}:
        raise ConfigError("unsupported observation source")
    observations = task.setdefault("post_completion_observations", [])
    if not isinstance(observations, list):
        raise ConfigError("post_completion_observations must be an array")
    if any(
        isinstance(item, dict) and str(item.get("scenario_id", "")) == scenario_id
        for item in observations
    ):
        raise ConfigError(f"Scenario {scenario_id!r} already has a post-completion observation")
    recorded_at = time.time()
    started_at = recorded_at - window_seconds
    if started_at < float(completed_at):
        raise ConfigError(
            "The declared post-completion observation window has not elapsed since agent completion"
        )
    task["post_completion_observation_window_seconds"] = window_seconds
    observations.append(
        {
            "protocol": POST_COMPLETION_OBSERVATION_PROTOCOL,
            "scenario_id": scenario_id,
            "window_seconds": window_seconds,
            "window_started_at_unix": started_at,
            "window_ended_at_unix": recorded_at,
            "reviewed_by": reviewed_by.strip(),
            "evidence_ref": evidence_ref.strip(),
            "source": source,
            "recorded_at_unix": recorded_at,
        }
    )
    results = [item for item in report["results"] if isinstance(item, dict)]
    report["coding_metrics"] = compute_coding_metrics(
        [_trial_metric_row(item) for item in results]
    )
    write_benchmark_result(report, path)
    return {
        "report": str(path),
        "case": case,
        "trial": trial,
        "scenario_id": scenario_id,
        "observation_complete": _post_completion_observation_state(result)[1],
        "coding_metrics": report["coding_metrics"],
    }


def compare_benchmark_results(
    report_paths: Sequence[str | Path], *, release_claim: bool = False
) -> dict[str, Any]:
    """Compare coding reports only when their experimental setup is compatible."""
    if len(report_paths) < 2:
        raise ConfigError("Benchmark comparison requires at least two reports")
    loaded: list[tuple[Path, dict[str, Any]]] = []
    for raw_path in report_paths:
        path = Path(raw_path).resolve()
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Cannot load benchmark result {path}: {exc}") from exc
        if not isinstance(value, dict) or not isinstance(value.get("results"), list):
            raise ConfigError(f"Benchmark result must contain a results array: {path}")
        loaded.append((path, value))
    tracks = {
        str(value.get("comparison_track", "")).strip().lower()
        for _path, value in loaded
    }
    if len(tracks) != 1 or "" in tracks or next(iter(tracks), "") not in {
        "harness",
        "product",
    }:
        raise ConfigError("Benchmark reports must use the same comparison_track")
    track = next(iter(tracks))
    fingerprints = {str(value.get("suite_fingerprint", "")) for _path, value in loaded}
    if len(fingerprints) != 1 or "" in fingerprints:
        raise ConfigError(
            "Benchmark reports must contain the same suite_fingerprint; rerun with one identical case/evaluation suite"
        )
    metric_versions = {
        str(value.get("metric_definition_version", "")) for _path, value in loaded
    }
    if len(metric_versions) != 1 or "" in metric_versions:
        raise ConfigError("Benchmark reports must use the same metric_definition_version")
    models = {str(value.get("model", "")).strip() for _path, value in loaded}
    if track == "harness" and (len(models) != 1 or "" in models):
        raise ConfigError("Harness benchmark reports must use exactly the same model")
    systems = [str(value.get("system", "")).strip().lower() for _path, value in loaded]
    if (
        any(system not in {"myagent", "claude-code", "codex", "hermes", "other"}
            for system in systems)
        or len(systems) != len(set(systems))
    ):
        raise ConfigError("Benchmark comparison requires distinct, named systems")
    validate_comparison_topology(track, systems, benchmark="coding benchmark")
    for path, value in loaded:
        if not isinstance(value.get("results"), list) or any(
            not isinstance(item, dict) for item in value["results"]
        ):
            raise ConfigError(
                f"Coding report results must contain only objects: {path}"
            )
    trial_sets = [
        _coding_report_trial_set(value, path)
        for path, value in loaded
    ]
    if any(items != trial_sets[0] for items in trial_sets[1:]):
        raise ConfigError("Benchmark reports must contain the same case and trial set")
    base_ref_maps = [
        result_base_ref_map(value["results"], include_trial=True)
        for _path, value in loaded
    ]
    result_baselines_verified = (
        all(item is not None for item in base_ref_maps)
        and all(item == base_ref_maps[0] for item in base_ref_maps[1:])
    )
    commit_maps = [result_commit_map(value["results"], include_trial=True) for _path, value in loaded]
    result_commits_verified = (
        all(item is not None for item in commit_maps)
        and all(item == commit_maps[0] for item in commit_maps[1:])
    ) if any(commit_maps) else False
    observation_windows = [
        value.get("post_completion_observation_window_seconds")
        for _path, value in loaded
    ]
    observation_windows_match = bool(observation_windows) and all(
        isinstance(item, int)
        and not isinstance(item, bool)
        and item > 0
        for item in observation_windows
    ) and len(set(observation_windows)) == 1
    release_ready = (
        len({case for case, _trial in trial_sets[0]}) >= 20
        and not (track == "harness" and any(
            system in {"codex", "claude-code"} for system in systems
        ))
        and all(bool(value.get("release_gate")) for _path, value in loaded)
        and observation_windows_match
        and next(iter(metric_versions)) == CODING_METRIC_DEFINITION_VERSION
        and all(
            _report_runner_evidence_valid(value, report_path=path)
            for path, value in loaded
        )
        and all(_report_evaluation_evidence_valid(value) for _path, value in loaded)
        and _shared_evaluation_identity_valid([value for _path, value in loaded])
        and all(
            _report_requirement_coverage_valid(value)
            for _path, value in loaded
        )
        and all(
            _report_coding_aggregate_valid(value)
            for _path, value in loaded
        )
        and all(
            corpus_evidence_release_shape_matches(
                value.get("corpus_evidence"),
                len({case for case, _trial in trial_sets[index]}),
            )
            for index, (_path, value) in enumerate(loaded)
        )
        and corpus_evidence_sets_match(
            [value.get("corpus_evidence") for _path, value in loaded]
        )
        and all(
            _report_acceptance_resolved(value)
            for _path, value in loaded
        )
        and result_baselines_verified
        and result_commits_verified
    )
    if release_claim and not release_ready:
        raise ConfigError(
            "Release comparison requires current release-gated reports with at least "
            "20 cases, audited corpus provenance, auditable runner metadata, and "
            "completed shared manual acceptance and shared requirement-coverage evidence, "
            "with identical per-result Git baselines"
        )
    claim_systems = {
        str(value.get("system", "")).strip().lower(): _coding_result_metric_series(
            value.get("results", [])
        )
        for _path, value in loaded
    }
    claim_assessment = assess_paired_superiority(
        systems=claim_systems,
        metric_directions=_CODING_CLAIM_DIRECTIONS,
        primary_metrics=_CODING_PRIMARY_CLAIM_METRICS,
        evidence_ready=release_ready,
        observation_unit="case",
        within_unit_aggregation="arithmetic_mean_across_trials",
    )
    rows = []
    for path, value in loaded:
        result_rows = [item for item in value["results"] if isinstance(item, dict)]
        metrics = compute_coding_metrics(
            [_trial_metric_row(item) for item in result_rows]
        )
        rows.append(
            {
            "system": str(value["system"]).strip().lower(),
                "model": value.get("model"),
                "report": str(path),
                "pass_rate": (
                    sum(bool(item.get("passed")) for item in result_rows) / len(result_rows)
                    if result_rows
                    else 0.0
                ),
                "coding_metrics": metrics,
            }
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
    claim_scope_coverage = (
        corpus_evidence.get("claim_scope_coverage")
        if isinstance(corpus_evidence, dict)
        else None
    )
    return {
        "benchmark": "coding",
        "comparison_track": track,
        "model": next(iter(models)) if track == "harness" else None,
        "input_reports": [
            {
                "path": str(path),
                "sha256": _path_digest(path),
                "system": str(value.get("system", "")).strip().lower(),
                "model": value.get("model"),
            }
            for path, value in loaded
        ],
        "suite_fingerprint": next(iter(fingerprints)),
        "corpus_evidence": corpus_evidence,
        "claim_scope": claim_scope or None,
        "claim_scope_coverage": claim_scope_coverage,
        "metric_definition_version": next(iter(metric_versions)),
        "cases": len({case for case, _trial in trial_sets[0]}),
        "trials": len(trial_sets[0]),
        "result_baselines_verified": result_baselines_verified,
        "result_commits_verified": result_commits_verified,
        "release_ready": release_ready,
        "claim_assessment": claim_assessment,
        "systems": rows,
    }


def _coding_report_trial_set(
    report: dict[str, Any], path: Path
) -> set[tuple[str, int]]:
    """Validate and normalize the pairing key before comparing reports."""
    rows = report.get("results")
    if not isinstance(rows, list):
        raise ConfigError(f"Coding report results must be an array: {path}")
    keys: list[tuple[str, int]] = []
    for item in rows:
        case = str(item.get("case", "")).strip()
        trial = item.get("trial")
        if (
            not case
            or not isinstance(trial, int)
            or isinstance(trial, bool)
            or trial < 1
        ):
            raise ConfigError(
                f"Coding report results must contain one non-empty row per case/trial: {path}"
            )
        keys.append((case, trial))
    if len(keys) != len(set(keys)):
        raise ConfigError(
            f"Coding report results must contain one non-empty row per case/trial: {path}"
        )
    return set(keys)


def _report_evaluation_evidence_valid(report: dict[str, Any]) -> bool:
    """Require a complete acceptance/regression record for completed trials.

    A blocked runner may legitimately stop before evaluation starts; a completed
    runner cannot replace a missing regression check with a hand-written
    acceptance-only row.
    """
    results = report.get("results")
    if not isinstance(results, list) or not results:
        return False
    for result in results:
        if not isinstance(result, dict):
            return False
        if (
            report.get("release_gate") is True
            and report.get("metric_definition_version")
            == CODING_METRIC_DEFINITION_VERSION
            and not isinstance(
            result.get("automated_passed"), bool
            )
        ):
            return False
        task = result.get("task")
        if not isinstance(task, dict):
            return False
        evaluation = result.get("evaluation")
        if not isinstance(evaluation, list):
            return False
        release_evidence = report.get("release_gate") is True
        if not evaluation:
            if task.get("state") == RuntimeState.BLOCKED.value:
                if release_evidence:
                    if (
                        report.get("metric_definition_version")
                        == CODING_METRIC_DEFINITION_VERSION
                        and result.get("automated_passed") is not False
                    ):
                        return False
                    if result.get("passed") is not False:
                        return False
                    if (
                        report.get("metric_definition_version")
                        == CODING_METRIC_DEFINITION_VERSION
                        and result.get("agent_completed_at_unix") is not None
                    ):
                        return False
                    if result.get(
                        "failure_classification"
                    ) != _expected_report_failure_classification(
                        task=task,
                        evaluation=(),
                        agent_passed=False,
                        automated_passed=False,
                    ):
                        return False
                continue
            return False
        metadata_declared = release_evidence or any(
            isinstance(item, dict)
            and ("visibility" in item or "fixture_sha256" in item)
            for item in evaluation
        )
        names: set[str] = set()
        purposes: set[str] = set()
        for item in evaluation:
            if not isinstance(item, dict):
                return False
            name = str(item.get("name", "")).strip()
            purpose = str(item.get("purpose", "")).strip().lower()
            if not name or name in names or purpose not in {"acceptance", "regression"}:
                return False
            if not isinstance(item.get("passed"), bool):
                return False
            if metadata_declared and (
                item.get("visibility") != "hidden"
                or not isinstance(item.get("fixture_sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", item["fixture_sha256"])
                or item["fixture_sha256"] == "0" * 64
            ):
                return False
            if release_evidence:
                exit_code = item.get("exit_code")
                duration = item.get("duration_seconds")
                if (
                    not isinstance(exit_code, int)
                    or isinstance(exit_code, bool)
                    or isinstance(duration, bool)
                    or not isinstance(duration, (int, float))
                    or not math.isfinite(float(duration))
                    or float(duration) < 0.0
                    or item["passed"] != (exit_code == 0)
                ):
                    return False
            if "exit_code" in item and item["exit_code"] is not None and (
                not isinstance(item["exit_code"], int)
                or isinstance(item["exit_code"], bool)
            ):
                return False
            if "duration_seconds" in item:
                duration = item["duration_seconds"]
                if (
                    isinstance(duration, bool)
                    or not isinstance(duration, (int, float))
                    or not math.isfinite(float(duration))
                    or float(duration) < 0.0
                ):
                    return False
            names.add(name)
            purposes.add(purpose)
        if (
            release_evidence
            or task.get("state") == RuntimeState.COMPLETE.value
        ) and purposes != {"acceptance", "regression"}:
            return False
        if release_evidence:
            if not isinstance(result.get("passed"), bool):
                return False
            agent_passed = task.get("state") in {
                RuntimeState.COMPLETE.value,
                RuntimeState.ACCEPTANCE_PENDING.value,
            }
            if (
                report.get("metric_definition_version")
                == CODING_METRIC_DEFINITION_VERSION
                and agent_passed != _finite_timestamp(
                    result.get("agent_completed_at_unix")
                )
            ):
                return False
            automated_passed = agent_passed and all(
                bool(item.get("passed")) for item in evaluation
            )
            if (
                report.get("metric_definition_version")
                == CODING_METRIC_DEFINITION_VERSION
                and result.get("automated_passed") is not automated_passed
            ):
                return False
            expected_passed = (
                automated_passed
                and not bool(task.get("manual_acceptance_pending"))
                and not bool(task.get("manual_acceptance_failed"))
            )
            if result["passed"] is not expected_passed:
                return False
            if result.get("failure_classification") != _expected_report_failure_classification(
                task=task,
                evaluation=evaluation,
                agent_passed=agent_passed,
                automated_passed=automated_passed,
            ):
                return False
    return True


def _expected_report_failure_classification(
    *,
    task: dict[str, Any],
    evaluation: Sequence[dict[str, Any]],
    agent_passed: bool,
    automated_passed: bool,
) -> str | None:
    manual_pending = bool(task.get("manual_acceptance_pending"))
    manual_failed = bool(task.get("manual_acceptance_failed"))
    if automated_passed and manual_pending and not manual_failed:
        return None
    if automated_passed and not manual_failed:
        return None
    if not agent_passed:
        declared = str(task.get("failure_classification") or "").strip().lower()
        if declared in {
            "implementation_failure",
            "understanding_failure",
            "environment_failure",
        }:
            return declared
        return classify_failure(environment_error=bool(task.get("error")))
    if manual_failed:
        return "implementation_failure"
    failed_evaluations = [item for item in evaluation if item.get("passed") is False]
    return classify_failure(verification={"checks": failed_evaluations})


def _shared_evaluation_identity_valid(reports: Sequence[dict[str, Any]]) -> bool:
    """Require the same hidden checks wherever a trial reached evaluation.

    Blocked trials may stop before evaluation, so absence is not a different
    evaluator. Outcomes and worktree-specific command paths are not identity.
    """
    identities: dict[tuple[str, int], frozenset[tuple[str, str, str, str]]] = {}
    for report in reports:
        for row in report.get("results", []):
            evaluation = row.get("evaluation", [])
            if not evaluation:
                continue
            key = (str(row.get("case", "")).strip(), row.get("trial"))
            identity = frozenset(
                (
                    str(check.get("name", "")).strip(),
                    str(check.get("purpose", "")).strip().lower(),
                    str(check.get("visibility", "")),
                    str(check.get("fixture_sha256", "")),
                )
                for check in evaluation
            )
            if key in identities and identities[key] != identity:
                return False
            identities[key] = identity
    return True


def _report_coding_aggregate_valid(report: dict[str, Any]) -> bool:
    """Reject stale top-level coding metrics when a report provides them."""
    results = report.get("results")
    if not isinstance(results, list) or not results:
        return False
    rows = [item for item in results if isinstance(item, dict)]
    if len(rows) != len(results):
        return False
    try:
        expected = compute_coding_metrics([_trial_metric_row(item) for item in rows])
    except (TypeError, ValueError, KeyError):
        return False
    if "trials" in report and report["trials"] != len(rows):
        return False
    if "passed" in report:
        passed = report["passed"]
        if not isinstance(passed, int) or isinstance(passed, bool) or passed != sum(
            bool(item.get("passed")) for item in rows
        ):
            return False
    if "pass_rate" in report and not _metric_value_matches(
        report["pass_rate"],
        sum(bool(item.get("passed")) for item in rows) / len(rows),
    ):
        return False
    stored = report.get("coding_metrics")
    if stored is None:
        return True
    if not isinstance(stored, dict):
        return False
    return all(
        name in stored and _metric_value_matches(stored[name], value)
        for name, value in expected.items()
    )


def _metric_value_matches(actual: Any, expected: Any) -> bool:
    if actual is None or expected is None:
        return actual is None and expected is None
    if isinstance(actual, bool) or not isinstance(actual, (int, float)):
        return False
    if isinstance(expected, bool) or not isinstance(expected, (int, float)):
        return False
    actual_value = float(actual)
    expected_value = float(expected)
    return math.isfinite(actual_value) and math.isclose(
        actual_value, expected_value, rel_tol=1e-9, abs_tol=1e-9
    )


def _coding_result_metric_series(
    results: Any,
) -> dict[str, list[float | None]]:
    """Build one paired sample per case after averaging that case's trials.

    Trials are repeated measurements of one task, not independent benchmark
    cases. Treating every trial as an independent bootstrap observation would
    let repeated runs of a few cases create artificial statistical confidence.
    """
    names = tuple(_CODING_CLAIM_DIRECTIONS)
    series: dict[str, list[float | None]] = {name: [] for name in names}
    if not isinstance(results, list):
        return series
    rows_by_case: dict[str, list[dict[str, float]]] = {}
    for result in results:
        if not isinstance(result, dict):
            continue
        row = _trial_metric_row(result)
        values = {
            "first_pass_success_rate": 1.0 if row["first_pass_success"] else 0.0,
            "final_success_rate": 1.0 if row["final_success"] else 0.0,
            "mean_repair_cycles": float(row["repair_cycles"]),
            "_final_success": 1.0 if row["final_success"] else 0.0,
            "_understanding_caused_failure": (
                1.0 if row["understanding_caused_failure"] else 0.0
            ),
            "regression_rate": 1.0 if row["regression"] else 0.0,
            "requirement_coverage": float(row["requirement_coverage"]),
            "change_scope_coverage": float(row["change_scope_coverage"]),
            "post_completion_defect_rate": (
                1.0 if row["post_completion_defect"] else 0.0
            ),
            "post_completion_observation_coverage_rate": (
                1.0 if row["post_completion_observation_complete"] else 0.0
            ),
            "_post_completion_observation_eligible": (
                1.0 if row["post_completion_observation_eligible"] else 0.0
            ),
            "_post_completion_observation_complete": (
                1.0 if row["post_completion_observation_complete"] else 0.0
            ),
            "_post_completion_defect": (
                1.0 if row["post_completion_defect"] else 0.0
            ),
        }
        case = str(result.get("case", "")).strip()
        trial = int(result.get("trial", 0) or 0)
        if case and trial > 0:
            rows_by_case.setdefault(case, []).append(values)
    for case in sorted(rows_by_case):
        trial_values = rows_by_case[case]
        for name in names:
            if name == "understanding_caused_failure_rate":
                failed = [
                    item for item in trial_values if not item["_final_success"]
                ]
                value = (
                    sum(item["_understanding_caused_failure"] for item in failed)
                    / len(failed)
                    if failed
                    else 0.0
                )
            elif name == "post_completion_defect_rate":
                observed = [
                    item for item in trial_values
                    if item["_post_completion_observation_complete"]
                ]
                value = (
                    sum(item["_post_completion_defect"] for item in observed)
                    / len(observed)
                    if observed else None
                )
            elif name == "post_completion_observation_coverage_rate":
                eligible = [
                    item for item in trial_values
                    if item["_post_completion_observation_eligible"]
                ]
                value = (
                    sum(item["_post_completion_observation_complete"] for item in eligible)
                    / len(eligible)
                    if eligible else 0.0
                )
            else:
                value = sum(item[name] for item in trial_values) / len(trial_values)
            series[name].append(value)
    return series


def _myagent_repair_cycle_evidence(
    events: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Count only post-edit verification/review failures followed by a new edit.

    ``tasks.retries`` is a safety budget and also increments for understanding
    restarts. It is not, by itself, the article's repair-cycle metric. The
    benchmark metric records a cycle only when an initial changeset has been
    applied, a verification/review failure is classified, and a later
    changeset is applied.
    """
    first_edit_seen = False
    pending_failure: dict[str, Any] | None = None
    evidence: list[dict[str, Any]] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        event_type = str(event.get("event_type", "")).strip()
        sequence = event.get("sequence")
        payload = event.get("payload", {})
        if not isinstance(payload, dict):
            payload = {}
        if event_type == "changeset_applied":
            changeset_id = str(payload.get("changeset_id", "")).strip()
            if first_edit_seen and pending_failure is not None and changeset_id:
                evidence.append(
                    {
                        "failure_sequence": pending_failure.get("sequence"),
                        "failure_phase": pending_failure.get("phase"),
                        "failure_classification": pending_failure.get("classification"),
                        "repair_edit_sequence": sequence,
                        "repair_changeset_id": changeset_id,
                    }
                )
            first_edit_seen = True
            pending_failure = None
            continue
        if event_type != "failure_classified" or not first_edit_seen:
            continue
        phase = str(payload.get("phase", "")).strip().lower()
        classification = str(payload.get("classification", "")).strip().lower()
        if phase in {
            "verification",
            "review",
            "post_manual_acceptance_review",
        } and classification in {
            "implementation_failure", "understanding_failure"
        }:
            pending_failure = {
                "sequence": sequence,
                "phase": phase,
                "classification": classification,
            }
    return evidence


def _failure_classification_events(
    events: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Preserve the runtime classification decisions and their replay evidence."""

    result: list[dict[str, Any]] = []
    for event in events:
        if (
            not isinstance(event, dict)
            or event.get("event_type") != "failure_classified"
        ):
            continue
        payload = event.get("payload")
        if not isinstance(payload, dict):
            continue
        result.append({"sequence": event.get("sequence"), **payload})
    return result


def _temporary_test_manifest_from_output(output: str) -> dict[str, Any] | None:
    prefix = "temporary_test_manifest="
    matches = [line[len(prefix):] for line in output.splitlines() if line.startswith(prefix)]
    if len(matches) != 1:
        return None
    try:
        value = json.loads(matches[0])
    except (json.JSONDecodeError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def _verification_run_evidence(record: Any) -> dict[str, Any]:
    """Expose replayable check provenance without publishing raw command output."""

    if not isinstance(record, dict):
        return {}
    result = record.get("result")
    if not isinstance(result, dict):
        return {}
    raw_checks = result.get("checks")
    if not isinstance(raw_checks, list):
        return {}
    checks: list[dict[str, Any]] = []
    for raw in raw_checks:
        if not isinstance(raw, dict):
            continue
        output = str(raw.get("output", ""))
        item = {
            "name": str(raw.get("name", "")),
            "passed": raw.get("passed"),
            "status": str(raw.get("status", "")),
            "blocking": raw.get("blocking"),
            "automated": raw.get("automated"),
            "output_sha256": hashlib.sha256(output.encode("utf-8")).hexdigest(),
        }
        manifest = _temporary_test_manifest_from_output(output)
        if manifest is not None:
            item["temporary_test_manifest"] = manifest
        checks.append(item)
    return {
        "run_id": str(record.get("id", "")),
        "task_id": str(record.get("task_id", "")),
        "changeset_id": str(record.get("changeset_id", "")),
        "recorded_passed": bool(record.get("passed")),
        "passed": result.get("passed"),
        "source_fingerprint": str(result.get("source_fingerprint", "")),
        "source_fingerprint_method": str(
            result.get("source_fingerprint_method", "")
        ),
        "check_count": len(checks),
        "checks": checks,
    }


def _applied_changeset_evidence(store: Any, task_id: str) -> list[dict[str, Any]]:
    """Expose content hashes needed to audit diff-derived symbol attribution."""

    applied_loader = getattr(store, "applied_changesets", None)
    files_loader = getattr(store, "changeset_files", None)
    if not callable(applied_loader) or not callable(files_loader):
        return []
    evidence: list[dict[str, Any]] = []
    for row in applied_loader(task_id):
        changeset_id = str(row.get("id", ""))
        files = [
            {
                "path": str(item.get("path", "")).replace("\\", "/"),
                "pre_sha256": (
                    str(item.get("pre_hash")) if item.get("pre_hash") else None
                ),
                "post_sha256": (
                    str(item.get("post_hash")) if item.get("post_hash") else None
                ),
            }
            for item in files_loader(changeset_id)
        ]
        evidence.append(
            {
                "changeset_id": changeset_id,
                "permit_id": str(row.get("permit_id", "")),
                "patch_sha256": hashlib.sha256(
                    str(row.get("patch_text", "")).encode("utf-8")
                ).hexdigest(),
                "paths": sorted(item["path"] for item in files),
                "files": files,
                "additions": int(row.get("additions", 0) or 0),
                "deletions": int(row.get("deletions", 0) or 0),
            }
        )
    return evidence


def _classify_trial_failure(
    *,
    agent_passed: bool,
    task_result: dict[str, Any],
    evaluations: Sequence[ProcessResult],
) -> str:
    """Classify the terminal failure, excluding repaired historical failures."""
    if not agent_passed:
        declared = str(task_result.get("failure_classification") or "").strip().lower()
        if declared in {
            "implementation_failure",
            "understanding_failure",
            "environment_failure",
        }:
            return declared
        return classify_failure(environment_error=bool(task_result.get("error")))
    failed_evaluations = [asdict(item) for item in evaluations if not item.passed]
    if failed_evaluations:
        return classify_failure(verification={"checks": failed_evaluations})
    return "implementation_failure"


def _agent_declared_completion(result: dict[str, Any]) -> bool:
    task = result.get("task")
    return bool(
        isinstance(task, dict)
        and task.get("state") in {
            RuntimeState.COMPLETE.value,
            RuntimeState.ACCEPTANCE_PENDING.value,
        }
    )


def _post_completion_observation_state(result: dict[str, Any]) -> tuple[bool, bool]:
    task = result.get("task")
    if not isinstance(task, dict) or not _agent_declared_completion(result):
        return False, False
    required_ids = task.get("manual_acceptance_scenario_ids")
    if (
        not isinstance(required_ids, list)
        or not required_ids
        or any(not isinstance(item, str) or not item.strip() for item in required_ids)
        or len(required_ids) != len(set(required_ids))
    ):
        return True, False
    completed_at = result.get("agent_completed_at_unix")
    window_seconds = task.get("post_completion_observation_window_seconds")
    if (
        not _finite_timestamp(completed_at)
        or not isinstance(window_seconds, int)
        or isinstance(window_seconds, bool)
        or window_seconds < 1
    ):
        return True, False
    scenarios = task.get("behavioral_scenarios")
    if not isinstance(scenarios, list):
        return True, False
    scenario_results = {
        str(item.get("id")): item.get("manual_result")
        for item in scenarios
        if isinstance(item, dict) and item.get("id") is not None
    }
    history = task.get("acceptance_evidence")
    observations = task.get("post_completion_observations")
    if not isinstance(history, list) or not isinstance(observations, list):
        return True, False
    observed_ids: set[str] = set()
    for observation in observations:
        if not isinstance(observation, dict):
            return True, False
        scenario_id = observation.get("scenario_id")
        if (
            observation.get("protocol") != POST_COMPLETION_OBSERVATION_PROTOCOL
            or not isinstance(scenario_id, str)
            or scenario_id not in required_ids
            or scenario_id in observed_ids
            or scenario_results.get(scenario_id) not in {"passed", "failed"}
            or observation.get("window_seconds") != window_seconds
            or not isinstance(observation.get("window_seconds"), int)
            or isinstance(observation.get("window_seconds"), bool)
            or observation.get("source")
            not in {"manual", "frontend", "api", "integration", "production"}
            or any(
                not isinstance(observation.get(field), str)
                or not observation[field].strip()
                for field in ("reviewed_by", "evidence_ref")
            )
        ):
            return True, False
        started_at = observation.get("window_started_at_unix")
        ended_at = observation.get("window_ended_at_unix")
        recorded_at = observation.get("recorded_at_unix")
        if (
            not _finite_timestamp(started_at)
            or not _finite_timestamp(ended_at)
            or not _finite_timestamp(recorded_at)
            or started_at < completed_at
            or ended_at <= started_at
            or not math.isclose(
                ended_at - started_at,
                float(window_seconds),
                rel_tol=0.0,
                abs_tol=0.01,
            )
            or recorded_at < ended_at
            or ended_at > time.time() + 1.0
        ):
            return True, False
        if not any(
            isinstance(item, dict)
            and str(item.get("scenario_id", "")) == scenario_id
            and item.get("result") == scenario_results[scenario_id]
            and _acceptance_observation_evidence_valid(item)
            for item in history
        ):
            return True, False
        observed_ids.add(scenario_id)
    return True, set(required_ids).issubset(observed_ids)


def _trial_metric_row(result: dict[str, Any]) -> dict[str, Any]:
    passed = bool(result.get("passed"))
    task = result.get("task") or {}
    evaluation = result.get("evaluation") or []
    classification = result.get("failure_classification")
    retries = int(task.get("retries", 0) or 0)
    repair_cycles = int(task.get("repair_cycles", retries) or 0)
    manual_pending = bool(task.get("manual_acceptance_pending", False))
    manual_failed = bool(task.get("manual_acceptance_failed", False))
    post_completion_defect = bool(
        task.get("post_completion_defects", 0)
        or task.get("post_completion_defect_records")
    )
    observation_eligible, observation_complete = _post_completion_observation_state(
        result
    )
    acceptance_failure_seen = any(
        isinstance(item, dict) and item.get("result") == "failed"
        for item in task.get("acceptance_evidence", [])
    )
    scenario_audit = (
        result.get("behavioral_scenario_audit")
        or task.get("behavioral_scenario_audit")
        or {}
    )
    return {
        # First-pass success starts at the first formal implementation. A
        # pre-edit understanding restart may consume the runtime retry budget,
        # but it is not a code repair and must not penalize this metric.
        "first_pass_success": bool(
            passed
            and repair_cycles == 0
            and not manual_pending
            and not manual_failed
            and not post_completion_defect
            and not acceptance_failure_seen
        ),
        "final_success": bool(passed and not manual_pending and not manual_failed),
        "repair_cycles": repair_cycles,
        "understanding_caused_failure": classification == "understanding_failure",
        "regression": any(
            str(item.get("purpose", "acceptance")).lower() == "regression"
            and not bool(item.get("passed"))
            for item in evaluation
            if isinstance(item, dict)
        ),
        "requirement_coverage": float(
            result.get("task", {}).get("requirement_coverage", 0.0)
        ),
        "change_scope_coverage": float(
            result.get("task", {}).get("change_scope_coverage", 0.0)
        ),
        "manual_acceptance_pending": manual_pending,
        "post_completion_defect": post_completion_defect,
        "post_completion_observation_eligible": observation_eligible,
        "post_completion_observation_complete": observation_complete,
        "behavioral_scenario_audit_passed": (
            bool(scenario_audit.get("passed"))
            if isinstance(scenario_audit, dict) and "passed" in scenario_audit
            else None
        ),
    }


def _load_external_runner_result(
    path: Path,
    process: ProcessResult,
    *,
    expected_system: str,
    expected_model: str,
    expected_base_ref: str | None = None,
    expected_prompt: str | None = None,
) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(
            f"External runner did not produce a valid result protocol file: {exc}"
        ) from exc
    if not isinstance(value, dict):
        raise ConfigError("External runner result protocol must be a JSON object")
    if value.get("protocol") != EXTERNAL_RUNNER_PROTOCOL:
        raise ConfigError(
            f"External runner result protocol must be {EXTERNAL_RUNNER_PROTOCOL}"
        )
    reported_system = str(value.get("system", "")).strip().lower()
    reported_model = str(value.get("model", "")).strip()
    if reported_system != expected_system:
        raise ConfigError(
            "External runner reported a different system identity: "
            f"expected={expected_system!r}, reported={reported_system!r}"
        )
    if reported_model != expected_model:
        raise ConfigError(
            "External runner reported a different model identity: "
            f"expected={expected_model!r}, reported={reported_model!r}"
        )
    reported_base_ref = str(value.get("base_ref", "")).strip().lower()
    if reported_base_ref and (
        not re.fullmatch(r"[0-9a-f]{40}", reported_base_ref)
        or (expected_base_ref is not None and reported_base_ref != expected_base_ref)
    ):
        raise ConfigError(
            "External runner reported a different Git baseline: "
            f"expected={expected_base_ref!r}, reported={reported_base_ref!r}"
        )
    prompt_sha256 = (
        hashlib.sha256(expected_prompt.encode("utf-8")).hexdigest()
        if expected_prompt is not None
        else None
    )
    state = str(value.get("state", "")).strip().lower()
    if state not in {
        RuntimeState.COMPLETE.value,
        RuntimeState.ACCEPTANCE_PENDING.value,
        RuntimeState.BLOCKED.value,
    }:
        raise ConfigError(
            "External runner result state must be complete, acceptance_pending, or blocked"
        )
    if state == RuntimeState.COMPLETE.value and not process.passed:
        raise ConfigError(
            "External runner cannot report complete when its process exits unsuccessfully"
        )
    repair_cycles = _required_nonnegative_int(value, "repair_cycles")
    usage = {
        name: _required_nonnegative_int(value, name)
        for name in ("model_calls", "prompt_tokens", "completion_tokens")
    }
    failure_classification = value.get("failure_classification")
    if failure_classification is not None:
        failure_classification = str(failure_classification).strip().lower()
        if failure_classification not in {
            "implementation_failure",
            "understanding_failure",
            "environment_failure",
        }:
            raise ConfigError(
                "External runner failure_classification is invalid"
            )
        if failure_classification == "understanding_failure":
            raise ConfigError(
                "External runners cannot self-report understanding_failure; "
                "use shared evaluator evidence so the benchmark can classify it deterministically"
            )
    return {
        "state": state,
        "retries": repair_cycles,
        "repair_cycles": repair_cycles,
        "usage": usage,
        "runner_process": asdict(process),
        "external_runner_protocol": EXTERNAL_RUNNER_PROTOCOL,
        "reported_system": reported_system,
        "reported_base_ref": reported_base_ref or None,
        "prompt_sha256": prompt_sha256,
        "agent_configuration": {"executor_model": reported_model},
        "failure_classification": failure_classification,
        "external_runner_evidence": (
            value.get("adapter_evidence")
            if isinstance(value.get("adapter_evidence"), dict)
            else {}
        ),
    }


def _persist_external_runner_transcript(
    task: dict[str, Any],
    *,
    runner_result_path: Path,
    destination: Path,
    report_directory: Path | None,
    required: bool,
) -> None:
    """Copy raw native-runner evidence out of the disposable worktree run."""

    evidence = task.get("external_runner_evidence")
    if not isinstance(evidence, dict):
        if required:
            raise ConfigError("External release runner did not provide adapter evidence")
        return
    if required and (
        evidence.get("protocol") != CODING_ADAPTER_PROTOCOL
        or evidence.get("read_only") is not False
        or not re.fullmatch(
            r"[0-9a-f]{40}", str(task.get("reported_base_ref", ""))
        )
        or evidence.get("base_ref") != task.get("reported_base_ref")
        or evidence.get("prompt_sha256") != task.get("prompt_sha256")
    ):
        raise ConfigError(
            "External release runner adapter evidence is not bound to the task and baseline"
        )
    transcript_value = str(evidence.get("transcript", "")).strip()
    expected_digest = str(evidence.get("transcript_sha256", "")).strip().lower()
    if not transcript_value or not re.fullmatch(r"[0-9a-f]{64}", expected_digest):
        if required:
            raise ConfigError(
                "External release runner must provide a raw transcript path and SHA-256"
            )
        return
    source = Path(transcript_value)
    if not source.is_absolute():
        source = runner_result_path.parent / source
    source = source.resolve()
    actual_digest = _path_digest(source)
    if actual_digest != expected_digest:
        raise ConfigError("External runner transcript SHA-256 does not match its evidence")
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if os.path.normcase(str(source)) != os.path.normcase(str(destination)):
        shutil.copyfile(source, destination)
    copied_digest = _path_digest(destination)
    if copied_digest != expected_digest:
        raise ConfigError("Persisted external runner transcript failed SHA-256 verification")
    evidence["transcript"] = (
        _relative_or_absolute_path(destination, report_directory)
        if report_directory is not None
        else str(destination)
    )


def _benchmark_evidence_filename(system: str, case: str, trial: int) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", case).strip(".-")[:80] or "case"
    identity = hashlib.sha256(case.encode("utf-8")).hexdigest()[:12]
    return f"{system}-{stem}-{identity}-trial-{trial}.jsonl"


def _relative_or_absolute_path(path: Path, directory: Path) -> str:
    try:
        return os.path.relpath(path, directory)
    except ValueError:
        return str(path)


def _required_nonnegative_int(value: dict[str, Any], key: str) -> int:
    result = value.get(key)
    if not isinstance(result, int) or isinstance(result, bool) or result < 0:
        raise ConfigError(f"External runner result {key} must be a non-negative integer")
    return result


def _attach_case_acceptance(
    task: dict[str, Any],
    acceptance_scenarios: Sequence[str],
    *,
    authoritative: bool,
) -> None:
    if not acceptance_scenarios:
        return
    existing_scenarios = task.get("behavioral_scenarios", [])
    scenarios = (
        list(existing_scenarios)
        if isinstance(existing_scenarios, list)
        else []
    )
    existing_pending = task.get("manual_acceptance_scenario_ids", [])
    pending_ids = (
        [str(item) for item in existing_pending]
        if isinstance(existing_pending, list)
        else []
    )
    if authoritative and pending_ids:
        task["agent_manual_acceptance_scenario_ids"] = pending_ids
        pending_ids = []
    used_ids = {
        str(item.get("id"))
        for item in scenarios
        if isinstance(item, dict) and item.get("id")
    }
    for index, text in enumerate(acceptance_scenarios, 1):
        scenario_id = f"B{index}"
        while scenario_id in used_ids:
            scenario_id = "B" + scenario_id
        used_ids.add(scenario_id)
        scenarios.append(
            {
                "id": scenario_id,
                "kind": "benchmark_acceptance",
                "scenario": text,
                "automatable": False,
                "verification_status": "manual",
                "source": "benchmark_manifest",
            }
        )
        pending_ids.append(scenario_id)
    task["behavioral_scenarios"] = scenarios
    task["manual_acceptance_scenario_ids"] = list(dict.fromkeys(pending_ids))
    task["manual_acceptance_pending"] = bool(pending_ids)


def _report_acceptance_resolved(report: dict[str, Any]) -> bool:
    results = report.get("results", [])
    if not isinstance(results, list) or not results:
        return False
    for result in results:
        if not isinstance(result, dict):
            return False
        task = result.get("task")
        if not isinstance(task, dict):
            return False
        strict_release = (
            report.get("release_gate") is True
            and report.get("metric_definition_version")
            == CODING_METRIC_DEFINITION_VERSION
        )
        if strict_release and task.get("state") == RuntimeState.BLOCKED.value:
            defects = task.get("post_completion_defect_records", [])
            observations = task.get("post_completion_observations", [])
            if (
                result.get("passed") is not False
                or result.get("automated_passed") is not False
                or (
                    report.get("metric_definition_version")
                    == CODING_METRIC_DEFINITION_VERSION
                    and result.get("agent_completed_at_unix") is not None
                )
                or (defects not in (None, []) and defects != [])
                or (observations not in (None, []) and observations != [])
                or task.get("post_completion_defects", 0) not in (0, None)
                or task.get("unresolved_post_completion_defects", 0) not in (0, None)
            ):
                return False
            continue
        if task.get("manual_acceptance_pending") is not False:
            return False
        pending_ids = task.get("manual_acceptance_scenario_ids")
        scenarios = task.get("behavioral_scenarios")
        if not isinstance(pending_ids, list) or not pending_ids:
            return False
        if not isinstance(scenarios, list):
            return False
        scenario_records = {
            str(item.get("id")): item
            for item in scenarios
            if isinstance(item, dict) and item.get("id")
        }
        acceptance_history = task.get("acceptance_evidence")
        if report.get("release_gate") is True and not isinstance(
            acceptance_history, list
        ):
            return False
        completed_at = result.get("agent_completed_at_unix")
        strict_completion_evidence = (
            report.get("release_gate") is True
            and report.get("metric_definition_version")
            == CODING_METRIC_DEFINITION_VERSION
        )
        if strict_completion_evidence:
            evaluation = result.get("evaluation")
            if not isinstance(evaluation, list) or any(
                not isinstance(item, dict)
                or not isinstance(item.get("passed"), bool)
                for item in evaluation
            ):
                return False
            agent_completed = _agent_declared_completion(result)
            if agent_completed and not evaluation:
                return False
            if agent_completed != _finite_timestamp(completed_at):
                return False
            automated_passed = agent_completed and all(
                item["passed"] for item in evaluation
            )
            if result.get("automated_passed") is not automated_passed:
                return False
            completed_trial = agent_completed
        else:
            completed_trial = result.get("automated_passed") is True
        if (
            not strict_completion_evidence
            and report.get("release_gate") is True
            and completed_trial
            and not _finite_timestamp(completed_at)
        ):
            return False
        manual_results: list[str] = []
        for scenario_id in pending_ids:
            scenario = scenario_records.get(str(scenario_id))
            if not isinstance(scenario, dict):
                return False
            if scenario.get("source") != "benchmark_manifest":
                return False
            if report.get("release_gate") is True and scenario.get(
                "verification_status"
            ) != "manual":
                return False
            if scenario.get("manual_result") not in {"passed", "failed"}:
                return False
            manual_results.append(str(scenario["manual_result"]))
            if report.get("release_gate") is True:
                matching_history = [
                    item
                    for item in acceptance_history
                    if isinstance(item, dict)
                    and str(item.get("scenario_id", "")) == str(scenario_id)
                    and item.get("result") == scenario.get("manual_result")
                    and _acceptance_observation_evidence_valid(item)
                    and (
                        not completed_trial
                        or (
                            item.get("post_completion") is True
                            and item["recorded_at_unix"] >= completed_at
                        )
                    )
                ]
                if not matching_history:
                    return False
        if report.get("release_gate") is True and task.get(
            "manual_acceptance_failed"
        ) is not any(result == "failed" for result in manual_results):
            return False
        if (
            report.get("release_gate") is True
            and report.get("metric_definition_version")
            == CODING_METRIC_DEFINITION_VERSION
            and not _post_completion_defect_evidence_valid(
            result,
            task,
            observation_window_seconds=report.get(
                "post_completion_observation_window_seconds"
            ),
            )
        ):
            return False
    return True


def _acceptance_observation_evidence_valid(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    recorded_at = item.get("recorded_at_unix")
    return bool(
        _finite_timestamp(recorded_at)
        and recorded_at <= time.time() + 1.0
        and all(
            isinstance(item.get(field), str) and item[field].strip()
            for field in ("reviewed_by", "evidence_ref")
        )
    )


def _finite_timestamp(value: Any) -> bool:
    return bool(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def _post_completion_defect_evidence_valid(
    result: dict[str, Any],
    task: dict[str, Any],
    *,
    observation_window_seconds: Any,
) -> bool:
    records = task.get("post_completion_defect_records")
    history = task.get("acceptance_evidence")
    observations = task.get("post_completion_observations")
    if (
        not isinstance(observation_window_seconds, int)
        or isinstance(observation_window_seconds, bool)
        or observation_window_seconds < 1
        or task.get("post_completion_observation_window_seconds")
        != observation_window_seconds
        or not isinstance(observations, list)
    ):
        return False
    if not isinstance(records, list) or not isinstance(history, list):
        return False
    if any(not _acceptance_observation_evidence_valid(item) for item in history):
        return False
    if any(not isinstance(item, dict) for item in records):
        return False
    if _agent_declared_completion(result):
        eligible, complete = _post_completion_observation_state(result)
        if not eligible or not complete:
            return False
    elif observations or records:
        return False
    observed_windows: dict[str, list[tuple[float, float]]] = {}
    required_ids = task.get("manual_acceptance_scenario_ids")
    if not isinstance(required_ids, list):
        return False
    valid_scenarios = {str(item) for item in required_ids}
    for observation in observations:
        if not isinstance(observation, dict):
            return False
        scenario_id = observation.get("scenario_id")
        start = observation.get("window_started_at_unix")
        end = observation.get("window_ended_at_unix")
        recorded_at = observation.get("recorded_at_unix")
        if (
            scenario_id not in valid_scenarios
            or observation.get("protocol") != POST_COMPLETION_OBSERVATION_PROTOCOL
            or observation.get("window_seconds") != observation_window_seconds
            or not _finite_timestamp(start)
            or not _finite_timestamp(end)
            or not _finite_timestamp(recorded_at)
            or end <= start
            or not math.isclose(
                end - start,
                float(observation_window_seconds),
                rel_tol=0.0,
                abs_tol=0.01,
            )
            or recorded_at < end
            or end > time.time() + 1.0
            or not isinstance(observation.get("reviewed_by"), str)
            or not observation["reviewed_by"].strip()
            or not isinstance(observation.get("evidence_ref"), str)
            or not observation["evidence_ref"].strip()
            or observation.get("source")
            not in {"manual", "frontend", "api", "integration", "production"}
        ):
            return False
        observed_windows.setdefault(str(scenario_id), []).append((float(start), float(end)))
    for record in records:
        if (
            not str(record.get("summary", "")).strip()
            or record.get("source")
            not in {"manual", "frontend", "api", "integration", "production"}
            or record.get("severity") not in {"low", "medium", "high", "critical"}
            or not isinstance(record.get("resolved"), bool)
        ):
            return False
        scenario_id = record.get("scenario_id")
        if scenario_id is None or not str(scenario_id).strip():
            return False
        matching_defect_history = [
            item
            for item in history
            if isinstance(item, dict)
            and item.get("post_completion") is True
            and str(item.get("defect", "")).strip()
            == str(record.get("summary", "")).strip()
            and item.get("scenario_id") == scenario_id
        ]
        if not matching_defect_history:
            return False
        if not any(
            start <= float(item["recorded_at_unix"]) <= end
            for item in matching_defect_history
            for start, end in observed_windows.get(str(scenario_id), [])
        ):
            return False
    if any(
        not isinstance(item, dict) or not isinstance(item.get("post_completion"), bool)
        for item in history
    ):
        return False
    for item in history:
        defect = item.get("defect")
        if (
            item.get("post_completion") is not True
            or not isinstance(defect, str)
            or not defect.strip()
        ):
            continue
        if not any(
            str(record.get("summary", "")).strip()
            == defect.strip()
            and record.get("scenario_id") == item.get("scenario_id")
            for record in records
        ):
            return False
    total = task.get("post_completion_defects")
    unresolved = task.get("unresolved_post_completion_defects")
    return bool(
        isinstance(total, int)
        and not isinstance(total, bool)
        and total == len(records)
        and isinstance(unresolved, int)
        and not isinstance(unresolved, bool)
        and unresolved
        == sum(record.get("resolved") is False for record in records)
    )


def _failure_classification_evidence_valid(task: dict[str, Any]) -> bool:
    """Replay classification events and bind repair cycles to those decisions."""

    events = task.get("failure_classification_events")
    if not isinstance(events, list):
        return False
    valid_classifications = {
        "implementation_failure",
        "understanding_failure",
        "environment_failure",
    }
    valid_phases = {
        "diagnose",
        "verification",
        "review",
        "post_manual_acceptance_review",
    }
    task_protocol = task.get("failure_classification_protocol")
    if task_protocol not in {None, STRUCTURED_FAILURE_PROTOCOL}:
        return False
    require_structured_events = task_protocol == STRUCTURED_FAILURE_PROTOCOL
    by_sequence: dict[int, dict[str, Any]] = {}
    previous_sequence = 0
    for event in events:
        if not isinstance(event, dict):
            return False
        sequence = event.get("sequence")
        phase = str(event.get("phase", "")).strip().lower()
        classification = str(event.get("classification", "")).strip().lower()
        evidence = event.get("evidence")
        structured_findings = event.get("structured_findings")
        structured_protocol = event.get("structured_findings_protocol")
        structured_digest = event.get("structured_findings_sha256")
        structured_metadata_present = any(
            key in event
            for key in (
                "structured_findings",
                "structured_findings_protocol",
                "structured_findings_sha256",
            )
        )
        if require_structured_events and not structured_metadata_present:
            return False
        if structured_metadata_present:
            if (
                structured_protocol != STRUCTURED_FAILURE_PROTOCOL
                or not isinstance(structured_digest, str)
                or not re.fullmatch(r"[0-9a-f]{64}", structured_digest)
                or not isinstance(structured_findings, dict)
                or set(structured_findings) != set(STRUCTURED_FAILURE_FIELDS)
                or any(
                    not isinstance(structured_findings[field], list)
                    or any(
                        not isinstance(item, str) or not item.strip()
                        for item in structured_findings[field]
                    )
                    for field in STRUCTURED_FAILURE_FIELDS
                )
            ):
                return False
            canonical_findings = json.dumps(
                structured_findings,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            if hashlib.sha256(canonical_findings).hexdigest() != structured_digest:
                return False
        if (
            not isinstance(sequence, int)
            or isinstance(sequence, bool)
            or sequence <= previous_sequence
            or phase not in valid_phases
            or classification not in valid_classifications
            or not isinstance(evidence, list)
            or not evidence
        ):
            return False
        previous_sequence = sequence
        if phase == "verification":
            checks: list[dict[str, Any]] = []
            for finding in evidence:
                if (
                    not isinstance(finding, dict)
                    or not str(finding.get("check", "")).strip()
                    or not isinstance(finding.get("passed"), bool)
                    or not isinstance(finding.get("output"), str)
                ):
                    return False
                checks.append(
                    {
                        "name": str(finding["check"]),
                        "passed": finding["passed"],
                        "output": finding["output"],
                    }
                )
            if structured_metadata_present and checks:
                # Verification evidence is persisted as failed checks, while
                # structured model-gap findings are persisted once per event.
                # Attach the aggregate to the first failed check for replay;
                # classify_failure only needs one concrete structured finding.
                checks[0].update(structured_findings)
            replayed = classify_failure(verification={"checks": checks})
        else:
            if any(not isinstance(finding, str) or not finding.strip() for finding in evidence):
                return False
            declared = str(
                event.get("declared_classification") or classification
            ).strip().lower()
            if declared not in valid_classifications:
                return False
            replayed = classify_failure(
                review={
                    "failure_classification": declared,
                    "issues": [
                        {"file": "<classification-evidence>", "reason": finding}
                        for finding in evidence
                    ],
                    **(structured_findings if structured_metadata_present else {}),
                }
            )
        if replayed != classification:
            return False
        by_sequence[sequence] = event

    repair_evidence = task.get("repair_cycle_evidence")
    if not isinstance(repair_evidence, list):
        return False
    for repair in repair_evidence:
        if not isinstance(repair, dict):
            return False
        classified = by_sequence.get(repair.get("failure_sequence"))
        if (
            classified is None
            or classified.get("phase") != repair.get("failure_phase")
            or classified.get("classification")
            != repair.get("failure_classification")
        ):
            return False

    terminal = task.get("failure_classification")
    if task.get("state") == RuntimeState.BLOCKED.value and events:
        return terminal == events[-1]["classification"]
    return terminal is None


def _report_runner_evidence_valid(
    report: dict[str, Any], *, report_path: Path | None = None
) -> bool:
    runner = report.get("runner")
    system = str(report.get("system", "")).strip().lower()
    track = str(report.get("comparison_track", "")).strip().lower()
    if track == "harness" and system in {"codex", "claude-code"}:
        return False
    model = str(report.get("model", "")).strip()
    results = report.get("results")
    if not isinstance(results, list) or not results or not system or not model:
        return False
    if runner == "myagent" and system != "myagent":
        return False
    if runner not in {"myagent", "external"}:
        return False
    if runner == "external" and report.get("runner_protocol") != EXTERNAL_RUNNER_PROTOCOL:
        return False
    transcript_paths: set[str] = set()
    for result in results:
        if not isinstance(result, dict):
            return False
        task = result.get("task")
        if not isinstance(task, dict):
            return False
        if task.get("state") not in {
            RuntimeState.COMPLETE.value,
            RuntimeState.ACCEPTANCE_PENDING.value,
            RuntimeState.BLOCKED.value,
        }:
            return False
        retries = task.get("retries")
        if not isinstance(retries, int) or isinstance(retries, bool) or retries < 0:
            return False
        configuration = task.get("agent_configuration")
        if not isinstance(configuration, dict):
            return False
        if str(configuration.get("executor_model", "")).strip() != model:
            return False
        if runner == "myagent" and report.get("release_gate") is True:
            required_policy_flags = (
                "review_enabled",
                "release_profile",
                "strict_task_analysis",
                "independent_critic_required",
                "require_independent_tool_query",
                "directional_relationship_query",
            )
            if (
                any(configuration.get(key) is not True for key in required_policy_flags)
                or not str(configuration.get("reviewer_model", "")).strip()
            ):
                return False
            same_model_identity = configuration.get(
                "reviewer_same_model_identity"
            )
            executor_identity = (
                configuration.get("executor_provider"),
                configuration.get("executor_endpoint"),
                configuration.get("executor_model"),
            )
            reviewer_identity = (
                configuration.get("reviewer_provider"),
                configuration.get("reviewer_endpoint"),
                configuration.get("reviewer_model"),
            )
            distinct_model_required = configuration.get(
                "distinct_reviewer_model_required"
            )
            if not all(isinstance(item, str) and item for item in executor_identity):
                return False
            if not all(isinstance(item, str) and item for item in reviewer_identity):
                return False
            try:
                executor_identity = (
                    executor_identity[0].strip().casefold(),
                    canonical_model_endpoint(executor_identity[1]),
                    executor_identity[2].strip(),
                )
                reviewer_identity = (
                    reviewer_identity[0].strip().casefold(),
                    canonical_model_endpoint(reviewer_identity[1]),
                    reviewer_identity[2].strip(),
                )
            except ValueError:
                return False
            if not all(executor_identity) or not all(reviewer_identity):
                return False
            if same_model_identity is not (executor_identity == reviewer_identity):
                return False
            if report.get("comparison_track") == "harness":
                if same_model_identity is not True:
                    return False
            elif (
                same_model_identity is not False
                or distinct_model_required is not True
            ):
                return False
            if task.get("state") == RuntimeState.COMPLETE.value and (
                task.get("understanding_review_passed") is not True
                or not isinstance(task.get("acceptance_review"), dict)
                or task["acceptance_review"].get("passed") is not True
                or not _myagent_completed_pipeline_evidence_valid(
                    task,
                    result.get("prompt_sha256"),
                    require_manual_provenance=bool(report.get("release_gate") is True),
                )
            ):
                return False
            repair_cycles = task.get("repair_cycles")
            repair_evidence = task.get("repair_cycle_evidence")
            if (
                task.get("repair_cycle_method") != MYAGENT_REPAIR_CYCLE_METHOD
                or not isinstance(repair_cycles, int)
                or isinstance(repair_cycles, bool)
                or repair_cycles < 0
                or repair_cycles > retries
                or not isinstance(repair_evidence, list)
                or len(repair_evidence) != repair_cycles
            ):
                return False
            if not _failure_classification_evidence_valid(task):
                return False
            for item in repair_evidence:
                if not isinstance(item, dict):
                    return False
                failure_sequence = item.get("failure_sequence")
                repair_edit_sequence = item.get("repair_edit_sequence")
                if (
                    not isinstance(failure_sequence, int)
                    or isinstance(failure_sequence, bool)
                    or not isinstance(repair_edit_sequence, int)
                    or isinstance(repair_edit_sequence, bool)
                    or repair_edit_sequence <= failure_sequence
                ):
                    return False
                if str(item.get("failure_phase", "")).strip().lower() not in {
                    "verification",
                    "review",
                    "post_manual_acceptance_review",
                }:
                    return False
                if str(item.get("failure_classification", "")).strip().lower() not in {
                    "implementation_failure",
                    "understanding_failure",
                }:
                    return False
                if not str(item.get("repair_changeset_id", "")).strip():
                    return False
        if runner == "external" and (
            task.get("external_runner_protocol") != EXTERNAL_RUNNER_PROTOCOL
            or str(task.get("reported_system", "")).strip().lower() != system
        ):
            return False
        if runner == "external":
            evidence = task.get("external_runner_evidence")
            if not isinstance(evidence, dict):
                return False
            digest = str(evidence.get("transcript_sha256", ""))
            repair_evidence = evidence.get("repair_cycles")
            repair_cycles = task.get("repair_cycles")
            invalid_json_lines = evidence.get("invalid_json_lines")
            if (
                evidence.get("repair_cycle_method")
                != EXTERNAL_REPAIR_CYCLE_METHOD
                or not re.fullmatch(r"[0-9a-f]{64}", digest)
                or not isinstance(repair_cycles, int)
                or isinstance(repair_cycles, bool)
                or repair_cycles < 0
                or repair_cycles != retries
                or not isinstance(repair_evidence, list)
                or len(repair_evidence) != repair_cycles
                or evidence.get("usage_source") in {None, "", "unavailable"}
                or evidence.get("model_call_source") in {None, ""}
                or not isinstance(invalid_json_lines, int)
                or isinstance(invalid_json_lines, bool)
                or invalid_json_lines != 0
            ):
                return False
            for item in repair_evidence:
                if not isinstance(item, dict):
                    return False
                failed_event = item.get("failed_verification_event")
                repair_event = item.get("repair_edit_event")
                if (
                    not isinstance(failed_event, int)
                    or isinstance(failed_event, bool)
                    or not isinstance(repair_event, int)
                    or isinstance(repair_event, bool)
                    or repair_event <= failed_event
                    or not str(item.get("failed_command", "")).strip()
                ):
                    return False
            if report.get("release_gate") is True and not _external_transcript_evidence_valid(
                result,
                task,
                evidence,
                report_path=report_path,
                system=system,
            ):
                return False
            if report.get("release_gate") is True:
                transcript_path = _external_transcript_path(evidence, report_path)
                if transcript_path is None or transcript_path in transcript_paths:
                    return False
                transcript_paths.add(transcript_path)
        usage = task.get("usage")
        if not isinstance(usage, dict) or any(
            not isinstance(usage.get(key), int)
            or isinstance(usage.get(key), bool)
            or usage.get(key) < 0
            for key in ("model_calls", "prompt_tokens", "completion_tokens")
        ):
            return False
        if runner == "myagent" and not _usage_breakdown_valid(
            task.get("usage_breakdown"), usage
        ):
            return False
    return True


def _external_transcript_evidence_valid(
    result: dict[str, Any],
    task: dict[str, Any],
    evidence: dict[str, Any],
    *,
    report_path: Path | None,
    system: str,
) -> bool:
    """Replay native JSONL so release metrics are derived from raw evidence."""

    if evidence.get("protocol") != CODING_ADAPTER_PROTOCOL:
        return False
    transcript_path = _external_transcript_path(evidence, report_path)
    if transcript_path is None:
        return False
    transcript = Path(transcript_path)
    expected_digest = str(evidence.get("transcript_sha256", "")).strip().lower()
    if _path_digest(transcript.resolve()) != expected_digest:
        return False
    try:
        from myagent.benchmark_adapters import (
            count_repair_cycles,
            extract_model_calls,
            extract_usage,
            load_json_events,
        )

        events, invalid_lines = load_json_events(transcript)
        usage, usage_source = extract_usage(events, system)
        model_calls, model_call_source = extract_model_calls(events, system)
        repair_cycles, repair_evidence = count_repair_cycles(events)
    except (OSError, ValueError, TypeError):
        return False
    declared_usage = task.get("usage")
    result_base_ref = str(result.get("base_ref", "")).strip().lower()
    return bool(
        events
        and invalid_lines == 0
        and evidence.get("invalid_json_lines") == invalid_lines
        and evidence.get("event_count") == len(events)
        and evidence.get("usage_source") == usage_source
        and evidence.get("model_call_source") == model_call_source
        and evidence.get("repair_cycles") == repair_evidence
        and task.get("repair_cycles") == repair_cycles
        and task.get("reported_base_ref") == result_base_ref
        and evidence.get("base_ref") == result_base_ref
        and evidence.get("read_only") is False
        and evidence.get("profile") == "clean-native-v1"
        and re.fullmatch(
            r"[0-9a-f]{64}", str(evidence.get("prompt_sha256", ""))
        )
        and evidence.get("prompt_sha256") == task.get("prompt_sha256")
        and evidence.get("prompt_sha256") == result.get("prompt_sha256")
        and isinstance(declared_usage, dict)
        and declared_usage.get("model_calls") == model_calls
        and declared_usage.get("prompt_tokens") == usage[0]
        and declared_usage.get("completion_tokens") == usage[1]
    )


def _external_transcript_path(
    evidence: dict[str, Any], report_path: Path | None
) -> str | None:
    value = str(evidence.get("transcript", "")).strip()
    if not value or report_path is None:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = report_path.resolve().parent / path
    return os.path.normcase(str(path.resolve()))


def _benchmark_requirement_coverage(result: dict[str, Any]) -> dict[str, Any]:
    """Compute system-neutral coverage from shared hidden and manual acceptance."""
    checks: list[dict[str, str]] = []
    evaluation = result.get("evaluation", [])
    if isinstance(evaluation, list):
        for index, item in enumerate(evaluation, 1):
            if (
                isinstance(item, dict)
                and str(item.get("purpose", "acceptance")).strip().lower()
                == "acceptance"
            ):
                checks.append(
                    {
                        "kind": "hidden_acceptance_evaluation",
                        "id": f"evaluation:{index}:{str(item.get('name', '')).strip()}",
                        "result": "passed" if bool(item.get("passed")) else "failed",
                    }
                )
    task = result.get("task", {})
    scenarios = task.get("behavioral_scenarios", []) if isinstance(task, dict) else []
    if isinstance(scenarios, list):
        for item in scenarios:
            if not isinstance(item, dict) or item.get("source") != "benchmark_manifest":
                continue
            manual_result = str(item.get("manual_result", "")).strip().lower()
            checks.append(
                {
                    "kind": "shared_acceptance_scenario",
                    "id": "scenario:" + str(item.get("id", "")).strip(),
                    "result": (
                        manual_result
                        if manual_result in {"passed", "failed"}
                        else "pending"
                    ),
                }
            )
    passed = sum(item["result"] == "passed" for item in checks)
    total = len(checks)
    return {
        "method": REQUIREMENT_COVERAGE_METHOD,
        "passed": passed,
        "total": total,
        "coverage": passed / total if total else 0.0,
        "checks": checks,
    }


def _refresh_benchmark_requirement_coverage(result: dict[str, Any]) -> None:
    task = result.get("task")
    if not isinstance(task, dict):
        return
    evidence = _benchmark_requirement_coverage(result)
    if evidence["total"] < 1:
        return
    task["requirement_coverage"] = evidence["coverage"]
    task["requirement_coverage_evidence"] = evidence


def _report_requirement_coverage_valid(report: dict[str, Any]) -> bool:
    results = report.get("results")
    if not isinstance(results, list) or not results:
        return False
    for result in results:
        if not isinstance(result, dict):
            return False
        task = result.get("task")
        if not isinstance(task, dict):
            return False
        expected = _benchmark_requirement_coverage(result)
        if expected["total"] < 1:
            return False
        check_ids = [str(item.get("id", "")).strip() for item in expected["checks"]]
        if any(not item for item in check_ids) or len(check_ids) != len(set(check_ids)):
            return False
        if task.get("requirement_coverage_evidence") != expected:
            return False
        coverage = task.get("requirement_coverage")
        if (
            not isinstance(coverage, (int, float))
            or isinstance(coverage, bool)
            or not math.isfinite(float(coverage))
            or not 0.0 <= float(coverage) <= 1.0
            or float(coverage) != expected["coverage"]
        ):
            return False
    return True


def _verification_evidence_valid(task: dict[str, Any]) -> bool:
    evidence = task.get("verification_evidence")
    if not isinstance(evidence, dict):
        return False
    checks = evidence.get("checks")
    if (
        not str(evidence.get("run_id", "")).strip()
        or not str(evidence.get("task_id", "")).strip()
        or str(evidence.get("task_id", "")).strip()
        != str(task.get("task_id", "")).strip()
        or not str(evidence.get("changeset_id", "")).strip()
        or evidence.get("recorded_passed") is not True
        or evidence.get("passed") is not True
        or not re.fullmatch(
            r"[0-9a-f]{64}", str(evidence.get("source_fingerprint", ""))
        )
        or evidence.get("source_fingerprint_method") != SOURCE_FINGERPRINT_METHOD
        or not isinstance(checks, list)
        or not checks
        or evidence.get("check_count") != len(checks)
    ):
        return False
    integrity_passed = False
    for check in checks:
        if not isinstance(check, dict):
            return False
        name = str(check.get("name", "")).strip()
        passed = check.get("passed")
        status = str(check.get("status", "")).strip()
        if (
            not name
            or not isinstance(passed, bool)
            or status not in {"passed", "failed", "manual", "skipped"}
            or not isinstance(check.get("blocking"), bool)
            or not isinstance(check.get("automated"), bool)
            or not re.fullmatch(
                r"[0-9a-f]{64}", str(check.get("output_sha256", ""))
            )
        ):
            return False
        manifest = check.get("temporary_test_manifest")
        if manifest is not None and not _temporary_test_manifest_valid(manifest):
            return False
        if name.startswith("temporary-test:") and (
            manifest is None
            or str(manifest.get("name", "")) != name[len("temporary-test:"):]
        ):
            return False
        if name == "workspace-integrity" and passed and check.get("automated") is True:
            integrity_passed = True
    if not integrity_passed:
        return False
    if evidence["passed"] is not all(
        check["passed"] for check in checks if check["blocking"]
    ):
        return False
    return _automated_runtime_evidence_valid(task, evidence)


def _temporary_test_manifest_valid(value: Any) -> bool:
    targets = value.get("targets") if isinstance(value, dict) else None
    return bool(
        isinstance(value, dict)
        and value.get("protocol") == TEMPORARY_VERIFICATION_PROTOCOL
        and re.fullmatch(r"[A-Za-z0-9_-]+", str(value.get("name", "")))
        and value.get("language") in {"python", "javascript"}
        and value.get("kind") in {"behavior", "api", "browser"}
        and not (
            value.get("kind") == "browser" and value.get("language") != "javascript"
        )
        and re.fullmatch(r"[0-9a-f]{64}", str(value.get("source_sha256", "")))
        and isinstance(value.get("covers"), list)
        and bool(value["covers"])
        and all(str(item).strip() for item in value["covers"])
        and isinstance(targets, list)
        and all(isinstance(item, str) for item in targets)
        and len(targets) == len(set(targets))
        and all(
            re.fullmatch(
                r"(?:cross-layer|behavioral-readback):sha256:[0-9a-f]{64}",
                str(item),
            )
            for item in targets
        )
    )


def _automated_runtime_evidence_valid(
    task: dict[str, Any], verification: dict[str, Any]
) -> bool:
    scenarios = task.get("behavioral_scenarios")
    specification = task.get("change_specification")
    if not isinstance(scenarios, list) or not isinstance(specification, dict):
        return False
    raw_tests = specification.get("temporary_verification_tests")
    if not isinstance(raw_tests, list):
        return False
    tests: dict[str, dict[str, Any]] = {}
    for item in raw_tests:
        if not isinstance(item, dict):
            return False
        name = str(item.get("name", "")).strip()
        if not name or name in tests:
            return False
        tests[name] = item
    checks = verification.get("checks", [])
    temporary_checks: dict[str, dict[str, Any]] = {}
    for check in checks:
        if not isinstance(check, dict):
            return False
        check_name = str(check.get("name", ""))
        if not check_name.startswith("temporary-test:"):
            continue
        test_name = check_name[len("temporary-test:"):]
        if not test_name or test_name in temporary_checks:
            return False
        temporary_checks[test_name] = check
    for scenario in scenarios:
        if not isinstance(scenario, dict):
            return False
        kind = str(scenario.get("kind", "")).strip().casefold()
        status = str(scenario.get("verification_status", "")).strip().casefold()
        if kind not in {"cross_layer_execution", "behavioral_readback"} or status != "passed":
            continue
        if (
            not str(scenario.get("verification_run_id", "")).strip()
            or str(scenario.get("verification_run_id", "")).strip()
            != str(verification.get("run_id", "")).strip()
        ):
            return False
        name = str(scenario.get("temporary_test_name", "")).strip()
        digest = str(scenario.get("temporary_test_sha256", "")).strip()
        test = tests.get(name)
        check = temporary_checks.get(name)
        if not name or test is None or check is None:
            return False
        source = str(test.get("source", ""))
        covers = test.get("covers")
        targets = test.get("targets")
        if (
            not source
            or not temporary_probe_has_nonliteral_assertion(
                source, language=str(test.get("language", "python"))
            )
            or not isinstance(covers, list)
            or not covers
            or not isinstance(targets, list)
            or digest != hashlib.sha256(source.encode("utf-8")).hexdigest()
        ):
            return False
        verification_target = str(scenario.get("verification_target", "")).strip()
        expected_target = (
            cross_layer_verification_target(scenario)
            if kind == "cross_layer_execution"
            else behavioral_readback_verification_target(scenario)
        )
        if (
            verification_target != expected_target
            or verification_target not in targets
        ):
            return False
        contract = {
            str(item).strip()
            for field in (
                "required_behaviors",
                "preserved_invariants",
                "verification_scenarios",
            )
            for item in specification.get(field, [])
            if str(item).strip()
        }
        contract.update(_benchmark_api_routes(task.get("understanding_artifact")))
        if not contract.intersection(str(item).strip() for item in covers):
            return False
        expected_manifest = {
            "protocol": TEMPORARY_VERIFICATION_PROTOCOL,
            "name": name,
            "language": str(test.get("language", "")).strip(),
            "kind": str(test.get("kind", "behavior")).strip(),
            "source_sha256": digest,
            "covers": covers,
            "targets": targets,
        }
        if (
            check.get("passed") is not True
            or check.get("automated") is not True
            or check.get("status") != "passed"
            or check.get("temporary_test_manifest") != expected_manifest
            or scenario.get("evidence_ref")
            != temporary_test_evidence_ref(
                str(task.get("task_id", "")),
                str(verification.get("changeset_id", "")),
                name,
                digest,
            )
        ):
            return False
    return True


def _benchmark_api_routes(value: Any) -> set[str]:
    if not isinstance(value, dict):
        return set()
    records = value.get("api_paths", [])
    if not isinstance(records, list):
        return set()
    routes: set[str] = set()
    for record in records:
        if isinstance(record, str):
            route = record.strip()
        elif isinstance(record, dict):
            route = str(record.get("route", "")).strip()
            if not route:
                method = str(record.get("method", "")).strip().upper()
                path = str(record.get("path", "")).strip()
                route = f"{method} {path}".strip() if method and path else ""
        else:
            route = ""
        if route:
            routes.add(route)
    return routes


def _myagent_completed_pipeline_evidence_valid(
    task: dict[str, Any],
    prompt_sha256: Any,
    *,
    require_manual_provenance: bool = False,
) -> bool:
    if task.get("automated_verification_passed") is not True:
        return False
    if not _verification_evidence_valid(task):
        return False
    if not _verified_understanding_evidence_valid(
        task,
        prompt_sha256,
        require_fresh_epoch=require_manual_provenance,
    ):
        return False
    if not _change_specification_understanding_binding_valid(task):
        return False
    if not _implementation_plan_change_specification_binding_valid(task):
        return False
    if not _contract_planning_evidence_valid(task):
        return False
    impact = task.get("impact_report")
    if not isinstance(impact, dict) or any(
        not isinstance(impact.get(key), list)
        for key in (
            "changed_symbols",
            "changed_paths",
            "tests",
            "direct_tests",
            "path_tests",
            "regression_tests",
            "traversed_relationships",
            "ambiguous_endpoints",
        )
    ) or not isinstance(impact.get("truncated"), bool):
        return False
    selection_evidence = impact.get("test_selection_evidence")
    if selection_evidence is not None or require_manual_provenance:
        if not isinstance(selection_evidence, dict):
            return False
        for test_path, records in selection_evidence.items():
            if not isinstance(test_path, str) or not test_path.strip():
                return False
            if not isinstance(records, list) or not records:
                return False
            for record in records:
                if not isinstance(record, dict):
                    return False
                if str(record.get("edge_type", "")).strip() not in {
                    "TESTS", "IMPORTS", "PATH_HEURISTIC"
                }:
                    return False
                if not isinstance(record.get("line", 0), int) or isinstance(
                    record.get("line"), bool
                ) or int(record.get("line", 0)) < 0:
                    return False
                if not str(record.get("selection", "")).strip():
                    return False
        if set(selection_evidence) - set(str(item) for item in impact.get("tests", [])):
            return False
        if require_manual_provenance and set(selection_evidence) != set(
            str(item) for item in impact["tests"]
        ):
            return False
    if impact["truncated"] is not False or impact["ambiguous_endpoints"]:
        return False
    if not _actual_change_attribution_evidence_valid(task, impact):
        return False
    if not _acceptance_source_context_evidence_valid(
        task.get("acceptance_review"), impact["changed_paths"], task.get("acceptance_model_events"),
        task.get("verification_evidence"), task.get("verification_scenarios", ())
    ):
        return False
    scope = task.get("change_scope_audit")
    if not isinstance(scope, dict) or any(
        not isinstance(scope.get(key), list)
        for key in (
            "required_paths",
            "allowed_paths",
            "forbidden_paths",
            "planned_paths",
            "related_non_test_paths",
            "related_test_paths",
            "unclassified_related_paths",
        )
    ):
        return False
    if scope["unclassified_related_paths"]:
        return False
    coverage = task.get("change_scope_coverage")
    if (
        not isinstance(coverage, (int, float))
        or isinstance(coverage, bool)
        or float(coverage) != _change_scope_coverage(scope)
    ):
        return False
    if not _change_scope_contract_valid(task, scope, impact):
        return False
    audit = task.get("behavioral_scenario_audit")
    if not isinstance(audit, dict):
        return False
    contract = audit.get("contract_items")
    grounded = audit.get("grounded_contract_items")
    specification_contract = _change_specification_contract(
        task.get("change_specification"), prompt_sha256
    )
    scenarios = task.get("behavioral_scenarios")
    runtime_scenarios = [
        item
        for item in scenarios
        if isinstance(item, dict) and item.get("source") != "benchmark_manifest"
    ] if isinstance(scenarios, list) else []
    affected_test_scenarios = [
        item for item in runtime_scenarios
        if str(item.get("kind", "")).strip().casefold() == "test"
    ]
    if require_manual_provenance and any(
        "test_roles" not in item for item in affected_test_scenarios
    ):
        return False
    # Replay the persisted scenarios against the complete impact report.  A
    # saved green audit cannot conceal an omitted test or replaced selection
    # evidence when a benchmark report is read back for release comparison.
    replayed_scenario_audit = audit_behavioral_scenarios(
        affected_test_scenarios,
        impact_report=impact,
    )
    if not replayed_scenario_audit["passed"]:
        return False
    for field in (
        "affected_test_count", "covered_affected_test_count", "missing_affected_tests"
    ):
        if audit.get(field) != replayed_scenario_audit[field]:
            return False
        if field.endswith("_count") and (
            not isinstance(audit.get(field), int)
            or isinstance(audit.get(field), bool)
        ):
            return False
    critical = _canonical_relationship_records(audit.get("critical_relationships"))
    verified_critical = _canonical_relationship_records(
        task.get("verified_critical_relationships")
    )
    reported_covered = _canonical_relationship_records(
        audit.get("covered_critical_relationships")
    )
    reported_missing = _canonical_relationship_records(
        audit.get("missing_critical_relationships")
    )
    scenario_relationships = scenario_relationship_identities(runtime_scenarios)
    expected_covered = sorted(set(critical or ()) & scenario_relationships)
    expected_missing = sorted(set(critical or ()) - scenario_relationships)
    if (
        audit.get("protocol") != BEHAVIORAL_SCENARIO_AUDIT_PROTOCOL
        or audit.get("passed") is not True
        or audit.get("grounded_contract_required") is not True
        or not isinstance(audit.get("scenario_count"), int)
        or isinstance(audit.get("scenario_count"), bool)
        or audit["scenario_count"] != len(runtime_scenarios)
        or audit["scenario_count"] < 1
        or not isinstance(contract, list)
        or not contract
        or specification_contract is None
        or contract != specification_contract
        or not isinstance(grounded, list)
        or grounded != specification_contract
        or audit.get("covered_contract_items") != specification_contract
        or audit.get("ungrounded_contract_items") != []
        or audit.get("missing_contract_items") != []
        or audit.get("blockers") != []
        or critical is None
        or verified_critical is None
        or critical != verified_critical
        or reported_covered is None
        or reported_missing is None
        or audit.get("critical_relationship_count") != len(critical)
        or audit.get("covered_critical_relationship_count") != len(expected_covered)
        or reported_covered != expected_covered
        or reported_missing != expected_missing
        or expected_missing
    ):
        return False
    if not _acceptance_contract_evidence_valid(
        task.get("acceptance_review"),
        contract,
        runtime_scenarios,
        require_manual_provenance=require_manual_provenance,
        verification_evidence=task.get("verification_evidence"),
    ):
        return False
    if not _acceptance_repair_evidence_valid(task):
        return False
    return bool(runtime_scenarios) and all(
        scenario_can_anchor_acceptance(
            item,
            require_manual_provenance=require_manual_provenance,
            verification=task.get("verification_evidence"),
            require_verification_binding=True,
        )
        for item in runtime_scenarios
    )


def _change_specification_contract(
    value: Any, prompt_sha256: Any
) -> list[str] | None:
    """Bind release scenario coverage to the task's persisted implementation contract."""

    if not isinstance(value, dict):
        return None
    objective = str(value.get("objective", "")).strip()
    prompt_digest = str(prompt_sha256).strip().lower()
    if (
        not objective
        or not re.fullmatch(r"[0-9a-f]{64}", prompt_digest)
        or hashlib.sha256(objective.encode("utf-8")).hexdigest() != prompt_digest
    ):
        return None
    fields: dict[str, list[str]] = {}
    for field in (
        "required_behaviors",
        "preserved_invariants",
        "verification_scenarios",
    ):
        raw = value.get(field)
        if not isinstance(raw, list):
            return None
        normalized = [str(item).strip() for item in raw]
        if any(not item for item in normalized):
            return None
        fields[field] = normalized
    if not fields["required_behaviors"] or not fields["verification_scenarios"]:
        return None
    if objective.casefold() not in {
        item.casefold() for item in fields["required_behaviors"]
    }:
        return None
    for field in ("must_change", "may_change", "must_not_change"):
        if not isinstance(value.get(field), list):
            return None
    temporary_tests = value.get("temporary_verification_tests")
    if not isinstance(temporary_tests, list):
        return None
    return sorted(
        {
            item
            for field in fields.values()
            for item in field
        }
    )


def _change_specification_understanding_binding_valid(
    task: dict[str, Any],
) -> bool:
    artifact = task.get("understanding_artifact")
    identity = task.get("understanding_artifact_identity")
    raw_specification = task.get("change_specification")
    if (
        not isinstance(artifact, dict)
        or not isinstance(identity, dict)
        or not isinstance(raw_specification, dict)
    ):
        return False
    try:
        specification = ChangeSpecification.from_dict(raw_specification)
    except (TypeError, ValueError):
        return False
    binding = specification.understanding_artifact_binding
    if binding is None:
        return False
    expected = binding.to_dict()
    return bool(
        identity == expected
        and expected.get("artifact_id")
        and isinstance(expected.get("artifact_version"), int)
        and not isinstance(expected.get("artifact_version"), bool)
        and int(expected["artifact_version"]) > 0
        and expected.get("artifact_sha256")
        == understanding_artifact_sha256(artifact)
    )


def _implementation_plan_change_specification_binding_valid(
    task: dict[str, Any],
) -> bool:
    raw_specification = task.get("change_specification")
    identity = task.get("change_specification_identity")
    history = task.get("change_specifications")
    raw_plan = task.get("implementation_plan")
    raw_plans = task.get("implementation_plans")
    if (
        not isinstance(raw_specification, dict)
        or not isinstance(identity, dict)
        or not isinstance(history, list)
        or not history
        or not isinstance(raw_plan, dict)
        or not isinstance(raw_plans, list)
        or not raw_plans
    ):
        return False
    records_by_identity: dict[tuple[str, int], dict[str, Any]] = {}
    versions: list[int] = []
    try:
        for record in history:
            if not isinstance(record, dict):
                return False
            binding = change_specification_binding(record)
            key = (
                str(binding["specification_id"]),
                int(binding["specification_version"]),
            )
            if key in records_by_identity:
                return False
            records_by_identity[key] = binding
            versions.append(key[1])
        plan = Plan.from_dict(raw_plan)
        plans = [Plan.from_dict(value) for value in raw_plans]
    except (TypeError, ValueError):
        return False
    if versions != sorted(versions) or len(versions) != len(set(versions)):
        return False
    latest_record = history[-1]
    latest_expected = change_specification_binding(latest_record)
    if (
        identity != latest_expected
        or latest_record.get("specification") != raw_specification
        or identity.get("specification_sha256")
        != change_specification_sha256(raw_specification)
    ):
        return False

    def binding_resolves(candidate: Plan) -> bool:
        binding = candidate.change_specification_binding
        if binding is None:
            return False
        value = binding.to_dict()
        key = (
            str(value.get("specification_id", "")),
            int(value.get("specification_version", 0)),
        )
        return records_by_identity.get(key) == value

    return bool(
        plan.change_specification_binding is not None
        and plan.change_specification_binding.to_dict() == identity
        and all(binding_resolves(candidate) for candidate in plans)
    )


def _contract_planning_evidence_valid(task: dict[str, Any]) -> bool:
    audit = task.get("contract_planning")
    events = task.get("contract_planning_events")
    specification_records = task.get("change_specifications")
    plan_records = task.get("implementation_plan_records")
    raw_plan = task.get("implementation_plan")
    raw_plans = task.get("implementation_plans")
    raw_specification = task.get("change_specification")
    identity = task.get("change_specification_identity")
    if (
        not isinstance(audit, dict)
        or not isinstance(events, list)
        or not events
        or not isinstance(specification_records, list)
        or not specification_records
        or not isinstance(plan_records, list)
        or not plan_records
        or not isinstance(raw_plan, dict)
        or not isinstance(raw_plans, list)
        or not raw_plans
        or not isinstance(raw_specification, dict)
        or not isinstance(identity, dict)
    ):
        return False
    event_sequences: list[int] = []
    for event in events:
        if not isinstance(event, dict):
            return False
        sequence = event.get("sequence")
        event_type = event.get("event_type")
        payload = event.get("payload")
        allowed_fields = _CONTRACT_PLANNING_EVENT_FIELDS.get(str(event_type))
        if (
            not isinstance(sequence, int)
            or isinstance(sequence, bool)
            or sequence < 1
            or allowed_fields is None
            or not isinstance(payload, dict)
            or not set(payload).issubset(allowed_fields)
        ):
            return False
        event_sequences.append(sequence)
    if event_sequences != sorted(event_sequences) or len(event_sequences) != len(
        set(event_sequences)
    ):
        return False

    record_versions: list[int] = []
    record_ids: list[str] = []
    try:
        plans = [Plan.from_dict(value) for value in raw_plans]
        latest = Plan.from_dict(raw_plan)
        record_plans: list[Plan] = []
        for record in plan_records:
            if not isinstance(record, dict) or not isinstance(record.get("plan"), dict):
                return False
            plan_id = str(record.get("id", "")).strip()
            version = record.get("version")
            if (
                not plan_id
                or not isinstance(version, int)
                or isinstance(version, bool)
                or version < 1
            ):
                return False
            record_ids.append(plan_id)
            record_versions.append(version)
            record_plans.append(Plan.from_dict(record["plan"]))
    except (TypeError, ValueError):
        return False
    if (
        len(record_plans) != len(plans)
        or record_plans != plans
        or [record["plan"] for record in plan_records] != raw_plans
        or record_versions != sorted(record_versions)
        or len(record_versions) != len(set(record_versions))
        or len(record_ids) != len(set(record_ids))
        or plans[-1] != latest
    ):
        return False
    specification_digest = change_specification_sha256(raw_specification)
    if identity.get("specification_sha256") != specification_digest:
        return False
    recomputed = audit_contract_planning_sequence(
        events,
        specification_records,
        plan_records,
    )
    return bool(
        audit == recomputed
        and recomputed.get("protocol") == CONTRACT_PLANNING_PROTOCOL
        and recomputed.get("passed") is True
        and recomputed.get("status") == "separate"
        and recomputed.get("blockers") == []
    )


def _change_scope_contract_valid(
    task: dict[str, Any],
    scope: dict[str, Any],
    impact: dict[str, Any],
) -> bool:
    """Recompute plan/specification scope instead of trusting report fields."""

    raw_plan = task.get("implementation_plan")
    raw_plans = task.get("implementation_plans")
    raw_specification = task.get("change_specification")
    understanding = task.get("understanding_artifact")
    if (
        not isinstance(raw_plan, dict)
        or not isinstance(raw_plans, list)
        or not raw_plans
        or not isinstance(raw_specification, dict)
        or not isinstance(understanding, dict)
    ):
        return False
    try:
        plan = Plan.from_dict(raw_plan)
        plans = [Plan.from_dict(value) for value in raw_plans]
        specification = ChangeSpecification.from_dict(raw_specification)
    except (TypeError, ValueError):
        return False
    if plans[-1] != plan:
        return False
    # Release replay must not trust a reason-only exclusion. Recompute the
    # evidence binding from the persisted Understanding Artifact and the exact
    # serialized Change Specification.
    if must_not_change_evidence_errors(specification, understanding):
        return False
    expected = specification_scope(specification, plan)
    expected_audit = infer_change_scope(plan, understanding, specification)
    planned_paths = sorted(
        {change.path.replace("\\", "/") for change in plan.intended_changes}
    )
    cumulative_planned_paths = {
        change.path.replace("\\", "/")
        for applied_plan in plans
        for change in applied_plan.intended_changes
    }
    if scope != expected_audit or scope.get("planned_paths") != planned_paths:
        return False
    changed_paths = impact.get("changed_paths")
    if not isinstance(changed_paths, list):
        return False
    canonical_changed_paths = sorted(
        {str(path).replace("\\", "/") for path in changed_paths}
    )
    if changed_paths != canonical_changed_paths:
        return False
    changed = set(changed_paths)
    return (
        set(expected["required_paths"]).issubset(changed)
        and changed.issubset(cumulative_planned_paths)
        and changed.issubset(set(expected["allowed_paths"]))
        and changed.isdisjoint(expected["forbidden_paths"])
    )


def _actual_change_attribution_evidence_valid(
    task: dict[str, Any], impact: dict[str, Any]
) -> bool:
    """Recompute symbol-scope audits from raw line attribution and hashes."""

    bundle = impact.get("symbol_attribution")
    changesets = task.get("applied_changesets")
    if (
        not isinstance(bundle, dict)
        or task.get("symbol_attribution") != bundle
        or not isinstance(changesets, list)
        or not changesets
        or bundle.get("protocol")
        != "myagent-actual-change-attribution-bundle-v1"
        or bundle.get("complete") is not True
        or bundle.get("contract_satisfied") is not True
    ):
        return False
    changeset_ids = [
        str(item.get("changeset_id", ""))
        for item in changesets
        if isinstance(item, dict)
    ]
    if (
        not all(changeset_ids)
        or len(changeset_ids) != len(set(changeset_ids))
        or bundle.get("active_changeset_ids") != changeset_ids
    ):
        return False
    records = bundle.get("changesets")
    if not isinstance(records, list) or len(records) != len(changesets):
        return False

    raw_plans = task.get("implementation_plans")
    specification_records = task.get("change_specifications")
    if not isinstance(raw_plans, list) or not isinstance(specification_records, list):
        return False
    try:
        plans = [Plan.from_dict(item) for item in raw_plans]
        specifications = [
            ChangeSpecification.from_dict(item.get("specification", {}))
            for item in specification_records
            if isinstance(item, dict)
        ]
    except (TypeError, ValueError):
        return False
    plans_by_digest = {
        implementation_plan_sha256(plan): plan for plan in plans
    }
    specifications_by_digest = {
        change_specification_sha256(specification): specification
        for specification in specifications
    }
    changesets_by_id = {
        str(item.get("changeset_id", "")): item
        for item in changesets
        if isinstance(item, dict)
    }
    for record in records:
        if (
            not isinstance(record, dict)
            or record.get("protocol") != "myagent-changed-symbol-attribution-v1"
            or record.get("scope_audit_protocol")
            != "myagent-actual-change-scope-audit-v1"
        ):
            return False
        changeset = changesets_by_id.get(str(record.get("changeset_id", "")))
        plan = plans_by_digest.get(str(record.get("implementation_plan_sha256", "")))
        specification = specifications_by_digest.get(
            str(record.get("change_specification_sha256", ""))
        )
        if changeset is None or plan is None or specification is None:
            return False
        if record.get("patch_sha256") != changeset.get("patch_sha256"):
            return False
        files = record.get("files")
        expected_files = changeset.get("files")
        if not isinstance(files, list) or not isinstance(expected_files, list):
            return False
        expected_by_path = {
            str(item.get("path", "")): item
            for item in expected_files
            if isinstance(item, dict)
        }
        if sorted(str(item.get("path", "")) for item in files) != changeset.get("paths"):
            return False
        for file_record in files:
            if not isinstance(file_record, dict):
                return False
            expected_file = expected_by_path.get(str(file_record.get("path", "")))
            if expected_file is None or any(
                file_record.get(field) != expected_file.get(field)
                for field in ("pre_sha256", "post_sha256")
            ):
                return False
            if not _changed_line_attribution_shape_valid(file_record):
                return False
        if (
            sum(len(item.get("old_changed_lines", [])) for item in files)
            != changeset.get("deletions")
            or sum(len(item.get("new_changed_lines", [])) for item in files)
            != changeset.get("additions")
        ):
            return False
        if audit_actual_change_scope(record, plan, specification) != record:
            return False
    recomputed = combine_actual_change_attributions(records, changeset_ids)
    changed_paths = sorted(
        {
            str(path)
            for changeset in changesets
            if isinstance(changeset, dict)
            for path in changeset.get("paths", [])
        }
    )
    return bool(
        recomputed == bundle
        and impact.get("changed_symbols") == bundle.get("actual_changed_symbols")
        and impact.get("changed_paths") == changed_paths
    )


def _changed_line_attribution_shape_valid(file_record: dict[str, Any]) -> bool:
    old_lines = file_record.get("old_changed_lines")
    new_lines = file_record.get("new_changed_lines")
    if (
        not _canonical_positive_lines(old_lines)
        or not _canonical_positive_lines(new_lines)
        or not old_lines and not new_lines
    ):
        return False
    for side, changed in (("before", old_lines), ("after", new_lines)):
        records = file_record.get(f"{side}_line_attribution")
        unassigned = file_record.get(
            "unattributed_old_lines" if side == "before" else "unattributed_new_lines"
        )
        ambiguous = file_record.get(
            "ambiguous_old_lines" if side == "before" else "ambiguous_new_lines"
        )
        if not isinstance(records, list) or not isinstance(unassigned, list) or not isinstance(ambiguous, list):
            return False
        assigned_lines = [
            item.get("line") for item in records if isinstance(item, dict)
        ]
        if sorted(assigned_lines + unassigned) != changed:
            return False
        if file_record.get("complete") is True and (unassigned or ambiguous):
            return False
        for item in records:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("symbols"), list)
                or item.get("source")
                not in {"smallest_containing_declaration", "path_scope"}
            ):
                return False
    line_symbols = list(
        dict.fromkeys(
            str(symbol)
            for field in ("before_line_attribution", "after_line_attribution")
            for item in file_record.get(field, [])
            if isinstance(item, dict)
            for symbol in item.get("symbols", [])
            if str(symbol).strip()
        )
    )
    if file_record.get("actual_symbols") != line_symbols:
        return False
    diagnostics = file_record.get("index_diagnostics")
    if not isinstance(diagnostics, list) or diagnostics:
        return False
    indexable = file_record.get("indexable")
    if indexable is True:
        pre_hash = file_record.get("pre_sha256")
        post_hash = file_record.get("post_sha256")
        if (
            file_record.get("granularity") != "symbol"
            or file_record.get("pre_index_sha256")
            != ([] if pre_hash is None else [pre_hash])
            or file_record.get("post_index_sha256") != [post_hash]
            or file_record.get("pre_index_matches_source") is not True
            or file_record.get("post_index_matches_source") is not True
        ):
            return False
    elif indexable is False:
        if (
            file_record.get("granularity") != "path"
            or file_record.get("actual_symbols") != []
            or file_record.get("pre_index_sha256") != []
            or file_record.get("post_index_sha256") != []
        ):
            return False
    else:
        return False
    if file_record.get("complete") is not True:
        return False
    return True


def _canonical_positive_lines(value: Any) -> bool:
    return bool(
        isinstance(value, list)
        and value == sorted(set(value))
        and all(isinstance(item, int) and not isinstance(item, bool) and item > 0 for item in value)
    ) if value else isinstance(value, list)


def _verified_understanding_evidence_valid(
    task: dict[str, Any],
    prompt_sha256: Any,
    *,
    require_fresh_epoch: bool = False,
) -> bool:
    """Re-audit the complete Verified Understanding and its critic evidence."""

    artifact = task.get("understanding_artifact")
    review = task.get("understanding_review")
    if not isinstance(artifact, dict) or not isinstance(review, dict):
        return False
    prompt_digest = str(prompt_sha256).strip().lower()
    objective = str(artifact.get("task", "")).strip()
    if (
        not objective
        or not re.fullmatch(r"[0-9a-f]{64}", prompt_digest)
        or hashlib.sha256(objective.encode("utf-8")).hexdigest() != prompt_digest
        or artifact.get("verified") is not True
        or str(artifact.get("critic_verdict", "")).strip().lower() != "pass"
        or artifact.get("critic_review") != review
        or task.get("understanding_review_passed") is not True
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
        require_candidate_review=True,
    )
    reinvestigation_obligations = _understanding_reinvestigation_evidence(
        task,
        review,
        require_fresh_epoch=require_fresh_epoch,
    )
    review_valid = understanding_review_evidence_valid(
        artifact,
        review,
        require_tool_query=True,
        require_directional_relationship_query=True,
        require_source_context_audit=True,
        required_reinvestigation=reinvestigation_obligations or (),
    )
    return (
        reinvestigation_obligations is not None
        and audit.get("passed") is True
        and review_valid
    )


def _understanding_reinvestigation_evidence(
    task: dict[str, Any],
    final_review: dict[str, Any],
    *,
    require_fresh_epoch: bool = False,
) -> tuple[str, ...] | None:
    """Recompute every counterexample that a rebuilt understanding had to close."""

    contracts = task.get("understanding_reinvestigation_contracts")
    resolutions = task.get("understanding_reinvestigation_resolutions")
    if not isinstance(contracts, list) or not isinstance(resolutions, list):
        return None
    cumulative: list[str] = []
    seen: set[str] = set()
    prefixes: dict[int, list[str]] = {}
    freshness_epoch_protocol = require_fresh_epoch or any(
        isinstance(contract, dict) and "prior_evidence_ids" in contract
        for contract in contracts
    )
    for index, contract in enumerate(contracts, 1):
        if (
            not isinstance(contract, dict)
            or contract.get("protocol") != "understanding-reinvestigation/v1"
            or contract.get("attempt") != index
            or contract.get("source")
            not in {"verification", "acceptance_review", "diagnosis", "critic_review"}
            or not isinstance(contract.get("evidence"), dict)
        ):
            return None
        source = contract["source"]
        evidence = contract["evidence"]
        if freshness_epoch_protocol and "prior_evidence_ids" not in contract:
            return None
        if "prior_evidence_ids" in contract:
            prior_evidence_ids = contract.get("prior_evidence_ids")
            if (
                not isinstance(prior_evidence_ids, list)
                or any(
                    not isinstance(value, str) or not value or value != value.strip()
                    for value in prior_evidence_ids
                )
                or len(set(prior_evidence_ids)) != len(prior_evidence_ids)
            ):
                # A release report that drops the pre-failure evidence
                # boundary cannot prove that its later search was genuinely
                # new, regardless of which layer discovered the failure.
                return None
        if source in {"acceptance_review", "critic_review"}:
            review = evidence.get("review")
            if not isinstance(review, dict):
                return None
            expected = list(
                review_repair_obligations((review,))
                if source == "acceptance_review"
                else critic_reinvestigation_obligations(review)
            )
            if source == "critic_review" and not expected:
                return None
        elif source == "verification":
            verification = evidence.get("verification")
            if not isinstance(verification, dict):
                return None
            expected = _benchmark_verification_reinvestigation_obligations(
                verification
            )
        else:
            diagnosis = evidence.get("diagnosis")
            repair_contracts = evidence.get("acceptance_repair_contracts", [])
            if (
                not isinstance(diagnosis, dict)
                or not isinstance(diagnosis.get("evidence"), list)
                or diagnosis.get("classification") != "understanding_failure"
                or not isinstance(repair_contracts, list)
            ):
                return None
            expected = [
                str(item).strip()
                for item in diagnosis["evidence"]
                if str(item).strip()
            ]
            expected.extend(review_repair_obligations(repair_contracts))
            expected = list(dict.fromkeys(expected))
        if not expected:
            expected = [
                "Rebuild and independently verify the task relationship model invalidated by the failed implementation"
            ]
        if contract.get("obligations") != expected:
            return None
        for item in expected:
            key = item.casefold()
            if key not in seen:
                cumulative.append(item)
                seen.add(key)
        prefixes[index] = list(cumulative)

    if not contracts:
        if resolutions or final_review.get("reinvestigation_assessment", []) != []:
            return None
        return ()
    if not resolutions:
        return None
    for resolution in resolutions:
        if (
            not isinstance(resolution, dict)
            or resolution.get("protocol") != "understanding-reinvestigation/v1"
            or not isinstance(resolution.get("contract_count"), int)
            or isinstance(resolution.get("contract_count"), bool)
            or resolution["contract_count"] not in prefixes
            or resolution.get("obligations")
            != prefixes[resolution["contract_count"]]
            or not isinstance(resolution.get("understanding_artifact"), dict)
            or not isinstance(resolution.get("critic_review"), dict)
        ):
            return None
        resolution_artifact = resolution["understanding_artifact"]
        if (
            resolution_artifact.get("critic_review")
            != resolution["critic_review"]
            or resolution_artifact.get("critic_verdict") != "pass"
            or resolution_artifact.get("verified") is not True
        ):
            return None
        if reinvestigation_evidence_errors(
            resolution_artifact,
            required_obligations=prefixes[resolution["contract_count"]],
            expected_boundaries=(
                reinvestigation_evidence_boundaries(
                    contracts[:resolution["contract_count"]]
                )
                if freshness_epoch_protocol
                else {}
            ),
        ):
            return None
        if not understanding_review_evidence_valid(
            resolution_artifact,
            resolution["critic_review"],
            require_tool_query=False,
            require_directional_relationship_query=False,
            require_source_context_audit=True,
            required_reinvestigation=prefixes[resolution["contract_count"]],
        ):
            return None
    latest = resolutions[-1]
    if (
        latest.get("contract_count") != len(contracts)
        or latest.get("critic_review") != final_review
        or latest.get("understanding_artifact")
        != task.get("understanding_artifact")
    ):
        return None
    return tuple(cumulative)


def _benchmark_verification_reinvestigation_obligations(
    verification: dict[str, Any],
) -> list[str]:
    checks = verification.get("checks", [])
    if not isinstance(checks, list):
        return []
    result: list[str] = []
    for check in checks:
        if not isinstance(check, dict) or check.get("passed") is True:
            continue
        finding = str(check.get("output", "")).strip() or str(
            check.get("name", "")
        ).strip()
        if finding and finding not in result:
            result.append(finding)
    return result


def _acceptance_contract_evidence_valid(
    review: Any,
    contract_items: Any,
    scenarios: Sequence[dict[str, Any]],
    *,
    require_manual_provenance: bool = False,
    verification_evidence: Any = None,
) -> bool:
    """Recompute whether final acceptance is behavior-backed per contract item."""

    if not isinstance(review, dict) or review.get("passed") is not True:
        return False
    if (
        str(review.get("severity", "")).strip().lower() != "none"
        or review.get("issues") != []
        or review.get("missing_behavior") != []
        or review.get("regressions") != []
        or review.get("unverified") != []
        or review.get("targeted_fixes") != []
        or review.get("failure_classification") is not None
    ):
        return False
    if not isinstance(contract_items, list) or not contract_items:
        return False
    required: dict[str, str] = {}
    for item in contract_items:
        text = str(item).strip()
        key = text.casefold()
        if not text or key in required:
            return False
        required[key] = text

    accepted_scenarios: dict[str, set[str]] = {}
    seen_scenario_ids: set[str] = set()
    for scenario in scenarios:
        scenario_id = str(scenario.get("id", "")).strip().casefold()
        if not scenario_id or scenario_id in seen_scenario_ids:
            return False
        seen_scenario_ids.add(scenario_id)
        if not scenario_can_anchor_acceptance(
            scenario,
            require_manual_provenance=require_manual_provenance,
            verification=verification_evidence,
            require_verification_binding=True,
        ):
            continue
        covers = scenario.get("covers")
        if not isinstance(covers, list):
            return False
        accepted_scenarios[scenario_id] = {
            str(item).strip().casefold()
            for item in covers
            if str(item).strip()
        }

    coverage = review.get("requirement_coverage")
    if not isinstance(coverage, list):
        return False
    covered_requirements: dict[str, dict[str, Any]] = {}
    for item in coverage:
        if not isinstance(item, dict) or item.get("status") != "verified":
            return False
        requirement = str(item.get("requirement", "")).strip()
        key = requirement.casefold()
        evidence = item.get("evidence")
        if not requirement or key in covered_requirements or not isinstance(evidence, list):
            return False
        if not evidence or any(not str(value).strip() for value in evidence):
            return False
        covered_requirements[key] = item

    if not set(required).issubset(covered_requirements):
        return False
    for key in required:
        evidence = covered_requirements[key]["evidence"]
        scenario_ids = {
            str(value).strip().casefold().split(":", 1)[1]
            for value in evidence
            if str(value).strip().casefold().startswith("scenario:")
            and ":" in str(value)
        }
        if not any(
            key in accepted_scenarios.get(scenario_id, set())
            for scenario_id in scenario_ids
        ):
            return False
    return True


def _acceptance_repair_evidence_valid(task: dict[str, Any]) -> bool:
    """Bind every historical reviewer rejection to the final pass payload."""

    contracts = task.get("acceptance_repair_contracts")
    resolutions = task.get("acceptance_repair_resolutions")
    repair_evidence = task.get("repair_cycle_evidence")
    final_review = task.get("acceptance_review")
    if (
        not isinstance(contracts, list)
        or not isinstance(resolutions, list)
        or not isinstance(repair_evidence, list)
        or not isinstance(final_review, dict)
    ):
        return False
    review_repairs = [
        item
        for item in repair_evidence
        if isinstance(item, dict)
        and str(item.get("failure_phase", "")).strip().lower() == "review"
        and str(item.get("failure_classification", "")).strip().lower()
        == "implementation_failure"
    ]
    if len(contracts) != len(review_repairs):
        return False
    if not contracts:
        return resolutions == []

    cumulative: list[str] = []
    seen: set[str] = set()
    for index, contract in enumerate(contracts, 1):
        if (
            not isinstance(contract, dict)
            or contract.get("protocol") != "acceptance-review-repair/v1"
            or contract.get("attempt") != index
            or contract.get("classification") != "implementation_failure"
            or not isinstance(contract.get("review"), dict)
            or contract["review"].get("passed") is not False
            or contract["review"].get("failure_classification")
            != "implementation_failure"
        ):
            return False
        expected = list(review_repair_obligations((contract["review"],)))
        if not expected or contract.get("obligations") != expected:
            return False
        for item in expected:
            key = item.casefold()
            if key not in seen:
                cumulative.append(item)
                seen.add(key)

    if len(resolutions) != 1:
        return False
    resolution = resolutions[0]
    if (
        not isinstance(resolution, dict)
        or resolution.get("contract_protocol") != "acceptance-review-repair/v1"
        or resolution.get("contract_count") != len(contracts)
        or resolution.get("obligations") != cumulative
        or resolution.get("review") != final_review
    ):
        return False

    coverage = final_review.get("requirement_coverage")
    if not isinstance(coverage, list):
        return False
    verified: dict[str, dict[str, Any]] = {}
    for item in coverage:
        if not isinstance(item, dict):
            return False
        requirement = str(item.get("requirement", "")).strip()
        if requirement:
            verified[requirement.casefold()] = item
    return all(
        obligation.casefold() in verified
        and verified[obligation.casefold()].get("status") == "verified"
        and isinstance(verified[obligation.casefold()].get("evidence"), list)
        and bool(verified[obligation.casefold()]["evidence"])
        for obligation in cumulative
    )


def _canonical_relationship_records(
    value: Any,
) -> list[tuple[str, str, str]] | None:
    if not isinstance(value, list):
        return None
    result: list[tuple[str, str, str]] = []
    for item in value:
        if not isinstance(item, dict):
            return None
        source = str(item.get("src_symbol", "")).strip()
        destination = str(item.get("dst_symbol", "")).strip()
        edge_type = str(item.get("edge_type", "")).strip().upper()
        if not source or not destination or not edge_type:
            return None
        identity = (source, destination, edge_type)
        if identity in result:
            return None
        result.append(identity)
    return sorted(result)


def _acceptance_source_context_evidence_valid(
    review: Any,
    expected_changed_paths: Sequence[str],
    model_events: Any = None,
    verification_evidence: Any = None,
    scenarios: Sequence[dict[str, Any]] = (),
) -> bool:
    if not isinstance(review, dict):
        return False
    # New acceptance reviews persist the same structured read-only evidence
    # contract as the independent understanding critic.  Keep old reports
    # readable when this field is absent, but fail closed whenever a newer
    # packet includes a malformed or tampered tool receipt.
    if "tool_usage" in review and acceptance_tool_usage_blockers(review.get("tool_usage")):
        return False
    audit = review.get("source_context_audit")
    if not isinstance(audit, dict):
        return False
    budget = audit.get("budget_chars")
    used = audit.get("used_chars")
    if (
        not isinstance(budget, int)
        or isinstance(budget, bool)
        or budget <= 0
        or not isinstance(used, int)
        or isinstance(used, bool)
        or used < 0
        or used > budget
        or audit.get("changed_paths_complete") is not True
    ):
        return False

    required = _canonical_evidence_paths(audit.get("required_changed_paths"))
    included = _canonical_evidence_paths(audit.get("included_paths"))
    expected = _canonical_evidence_paths(list(expected_changed_paths))
    if required is None or included is None or expected is None:
        return False
    required_set = set(required)
    included_set = set(included)
    if required_set != set(expected) or not required_set.issubset(included_set):
        return False
    if "delivery" in audit:
        if (not isinstance(audit["delivery"], dict)
                or audit["delivery"].get("protocol") != ACCEPTANCE_PAGES_PROTOCOL
                or not staged_delivery_valid(audit, model_events, review, verification_evidence, scenarios)):
            return False
    elif model_events:
        return False

    omitted = audit.get("omitted_sources")
    if not isinstance(omitted, list):
        return False
    omitted_paths: list[str] = []
    for item in omitted:
        if not isinstance(item, dict) or set(item) != {"path", "reason"}:
            return False
        path = _canonical_evidence_paths([item.get("path")])
        reason = item.get("reason")
        if (
            path is None
            or not isinstance(reason, str)
            or not reason.strip()
            or reason != reason.strip()
        ):
            return False
        omitted_paths.extend(path)
    if len(omitted_paths) != len(set(omitted_paths)):
        return False
    omitted_set = set(omitted_paths)
    return not required_set.intersection(omitted_set) and not included_set.intersection(
        omitted_set
    )


def _canonical_evidence_paths(value: Any) -> tuple[str, ...] | None:
    if not isinstance(value, list):
        return None
    paths: list[str] = []
    for item in value:
        if not isinstance(item, str):
            return None
        path = item.strip()
        parts = path.split("/")
        if (
            not path
            or path != item
            or "\\" in path
            or path.startswith("/")
            or re.match(r"^[A-Za-z]:", path)
            or any(part in {"", ".", ".."} for part in parts)
            or path in paths
        ):
            return None
        paths.append(path)
    return tuple(paths)


def _coverage_ratio(value: Any) -> float:
    if not isinstance(value, list) or not value:
        return 0.0
    verified = sum(
        isinstance(item, dict) and str(item.get("status", "")).lower() == "verified"
        for item in value
    )
    return verified / len(value)


def _benchmark_reviewer_provider(
    config: AgentConfig,
) -> ModelProvider | None:
    if not config.review.enabled:
        return None
    reviewer_config = replace(
        reviewer_config_for(config.models),
        model=(
            config.review.model
            or config.models.review_model
            or config.models.model
        ),
    )
    return _benchmark_provider(reviewer_config)


def _benchmark_provider(model_config: Any) -> ModelProvider:
    """Build a provider while keeping the legacy OpenAI test seam intact."""

    if getattr(model_config, "provider", "openai-compatible") == "openai-compatible":
        return OpenAICompatibleProvider(model_config)
    return provider_for_config(model_config)


def _coding_benchmark_runtime_config(
    config: AgentConfig,
    *,
    release_gate: bool,
) -> AgentConfig:
    """Disable adaptive routing and force review for release-grade trials."""
    config = replace(
        config,
        models=replace(
            config.models,
            fast_model=None,
            bounded_model=None,
            deep_model=None,
        ),
    )
    if not release_gate:
        return config
    return replace(
        config,
        review=replace(
            config.review,
            enabled=True,
            require_independent_tool_query=True,
        ),
        release=replace(config.release, enabled=True),
        strict_task_analysis=True,
        require_independent_critic=True,
    )


def _validate_benchmark_agent_configuration(
    config: AgentConfig,
    *,
    expected_model: str,
    comparison_track: str,
    release_gate: bool = False,
) -> tuple[str, str | None]:
    actual_model = config.models.model
    if expected_model != actual_model:
        raise ConfigError(
            "Benchmark manifest model does not match the configured MyAgent model: "
            f"manifest={expected_model!r}, configured={actual_model!r}"
        )
    reviewer_config = replace(
        reviewer_config_for(config.models),
        model=(
            config.review.model
            or config.models.review_model
            or actual_model
        ),
    )
    reviewer_model = reviewer_config.model if config.review.enabled else None
    reviewer_base_url = canonical_model_endpoint(reviewer_config.base_url)
    executor_base_url = canonical_model_endpoint(config.models.base_url)
    reviewer_provider = reviewer_config.provider.strip().casefold()
    executor_provider = config.models.provider.strip().casefold()
    if comparison_track == "harness" and config.review.require_distinct_model:
        raise ConfigError(
            "Harness benchmark requires the reviewer and executor to use the same model identity"
        )
    if release_gate and comparison_track == "product":
        if not config.review.enabled or not config.review.require_distinct_model:
            raise ConfigError(
                "Product release benchmark requires review.require_distinct_model=true"
            )
        if (
            reviewer_model == actual_model
            and reviewer_provider == executor_provider
            and reviewer_base_url == executor_base_url
        ):
            raise ConfigError(
                "Product release benchmark requires a distinct reviewer provider, endpoint, or model"
            )
    if (
        comparison_track == "harness"
        and reviewer_model is not None
        and (
            reviewer_model != actual_model
            or reviewer_provider != executor_provider
            or reviewer_base_url != executor_base_url
        )
    ):
        raise ConfigError(
            "Harness benchmark requires the independent reviewer to use the same model "
            "and endpoint as the executor: "
            f"executor={actual_model!r}@{config.models.base_url!r}, "
            f"reviewer={reviewer_model!r}@{reviewer_base_url!r}"
        )
    return actual_model, reviewer_model


def _validate_benchmark_model_credentials(config: AgentConfig) -> None:
    """Fail before the first case when a remote benchmark endpoint lacks a key."""

    required: list[tuple[str, str]] = []
    if _requires_remote_credential(config.models.base_url) and not config.models.api_key:
        required.append(("executor", config.models.api_key_env))
    if config.review.enabled:
        reviewer = reviewer_config_for(config.models)
        if _requires_remote_credential(reviewer.base_url) and not reviewer.api_key:
            required.append(("reviewer", reviewer.api_key_env))
    if required:
        details = ", ".join(f"{role} key env {name}" for role, name in required)
        raise ConfigError(
            "Benchmark requires credentials before model calls for non-loopback endpoints: "
            + details
        )


def _requires_remote_credential(base_url: str) -> bool:
    parsed = urlparse(str(base_url).strip())
    hostname = (parsed.hostname or "").rstrip(".").lower()
    if hostname in {"localhost", "127.0.0.1", "::1"}:
        return False
    try:
        import ipaddress

        if hostname and ipaddress.ip_address(hostname).is_loopback:
            return False
    except ValueError:
        pass
    return True


def _change_scope_coverage(value: Any) -> float:
    """Return the fraction of related non-test paths classified by the spec."""
    if not isinstance(value, dict):
        return 0.0
    related = value.get("related_non_test_paths", [])
    unclassified = value.get("unclassified_related_paths", [])
    if not isinstance(related, list) or not isinstance(unclassified, list):
        return 0.0
    if not related:
        return 1.0
    unresolved = {str(item).replace("\\", "/") for item in unclassified}
    classified = max(
        0,
        len(
            [
                item
                for item in related
                if str(item).replace("\\", "/") not in unresolved
            ]
        ),
    )
    return min(1.0, classified / len(related))


def _run_process(
    spec: ProcessSpec,
    cwd: Path,
    values: dict[str, str],
    *,
    environment: dict[str, str],
    excluded_roots: Sequence[Path],
    taskkill_executable: str | None,
) -> ProcessResult:
    started = time.monotonic()
    try:
        argv = _resolve_process_argv(spec, values, excluded_roots)
    except ConfigError as exc:
        return ProcessResult(
            spec.name,
            False,
            None,
            time.monotonic() - started,
            str(exc),
            spec.purpose,
            spec.visibility,
            spec.fixture_sha256,
        )
    popen_kwargs: dict[str, object] = {}
    if os.name == "nt":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True
    try:
        process = subprocess.Popen(
            argv,
            cwd=cwd,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **popen_kwargs,
        )
        try:
            stdout, stderr = process.communicate(timeout=spec.timeout_seconds)
        except subprocess.TimeoutExpired:
            _terminate_process_tree(process, taskkill_executable, environment)
            stdout, stderr = process.communicate()
            output = _decode_process_output(stdout, stderr)
            return ProcessResult(
                spec.name, False, None, time.monotonic() - started,
                f"Timed out after {spec.timeout_seconds}s\n{output}"[:100_000],
                spec.purpose,
                spec.visibility,
                spec.fixture_sha256,
            )
    except OSError as exc:
        return ProcessResult(
            spec.name,
            False,
            None,
            time.monotonic() - started,
            str(exc),
            spec.purpose,
            spec.visibility,
            spec.fixture_sha256,
        )
    return ProcessResult(
        spec.name,
        process.returncode == 0,
        process.returncode,
        time.monotonic() - started,
        _decode_process_output(stdout, stderr)[:100_000],
        spec.purpose,
        spec.visibility,
        spec.fixture_sha256,
    )


def _format_argument(value: str, replacements: dict[str, str]) -> str:
    result = value
    for key, replacement in replacements.items():
        result = result.replace("{" + key + "}", replacement)
    return result


def _resolve_process_argv(
    spec: ProcessSpec,
    values: dict[str, str],
    excluded_roots: Sequence[Path],
) -> tuple[str, ...]:
    args = tuple(_format_argument(arg, values) for arg in spec.args)
    program = _format_argument(spec.program, values)
    resolved = resolve_executable(program, excluded_roots=excluded_roots)
    if resolved is None:
        raise ConfigError(
            f"Executable for {spec.name!r} is unavailable outside benchmark repositories: {program}"
        )
    return (resolved, *args)


def _terminate_process_tree(
    process: subprocess.Popen[bytes],
    taskkill_executable: str | None,
    environment: dict[str, str],
) -> None:
    if os.name == "nt" and taskkill_executable:
        subprocess.run(
            [taskkill_executable, "/PID", str(process.pid), "/T", "/F"],
            cwd=Path(taskkill_executable).parent,
            env=environment,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
    elif os.name == "nt":
        process.kill()
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _decode_process_output(stdout: bytes, stderr: bytes) -> str:
    def decode(value: bytes) -> str:
        for encoding in ("utf-8", "gb18030"):
            try:
                return value.decode(encoding)
            except UnicodeDecodeError:
                continue
        return value.decode("utf-8", errors="replace")

    output = decode(stdout).rstrip()
    error = decode(stderr).rstrip()
    return f"{output}\n{error}".strip()


def _git_diff_metrics(
    worktree: Path,
    git_executable: str,
    environment: dict[str, str],
) -> dict[str, int]:
    completed = subprocess.run(
        [git_executable, "diff", "--numstat", "--"],
        cwd=worktree,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=30,
        check=False,
    )
    files = additions = deletions = 0
    for line in completed.stdout.decode("utf-8", errors="replace").splitlines():
        parts = line.split("\t", 2)
        if len(parts) != 3:
            continue
        files += 1
        if parts[0].isdigit():
            additions += int(parts[0])
        if parts[1].isdigit():
            deletions += int(parts[1])
    untracked_result = subprocess.run(
        [git_executable, "ls-files", "--others", "--exclude-standard", "-z"],
        cwd=worktree,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=30,
        check=False,
    )
    untracked_paths = [
        item.decode("utf-8", errors="replace")
        for item in untracked_result.stdout.split(b"\x00")
        if item
    ]
    for relative_path in untracked_paths:
        try:
            content = (worktree / relative_path).read_bytes()
        except OSError:
            continue
        if b"\x00" not in content:
            additions += content.count(b"\n") + int(bool(content) and not content.endswith(b"\n"))
    return {
        "files": files + len(untracked_paths),
        "tracked_files": files,
        "untracked_files": len(untracked_paths),
        "additions": additions,
        "deletions": deletions,
    }


def _git_resolve_commit(repository: Path, git: str, env: dict[str, str]) -> str:
    """Resolve the evaluated worktree HEAD to a canonical full commit SHA."""
    completed = subprocess.run(
        [git, "rev-parse", "HEAD^{commit}"],
        cwd=repository,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode != 0:
        raise ConfigError("Cannot resolve evaluated benchmark worktree commit")
    return pinned_commit_sha(
        completed.stdout.decode("ascii", errors="ignore").strip().lower(),
        "evaluated_commit",
    )


def _usage_metrics(events: Sequence[dict[str, Any]]) -> dict[str, int]:
    calls = prompt_tokens = completion_tokens = 0
    for event in events:
        if event["event_type"] != "model_call_completed":
            continue
        calls += 1
        usage = event.get("payload", {}).get("usage", {})
        prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens += int(usage.get("completion_tokens", 0) or 0)
    return {
        "model_calls": calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }


def _empty_usage_metrics() -> dict[str, int]:
    return {"model_calls": 0, "prompt_tokens": 0, "completion_tokens": 0}


def _sum_usage_metrics(values: Iterable[dict[str, int]]) -> dict[str, int]:
    total = _empty_usage_metrics()
    for value in values:
        for key in total:
            total[key] += int(value.get(key, 0))
    return total


def _usage_breakdown_valid(value: Any, total: dict[str, int]) -> bool:
    if not isinstance(value, dict) or set(value) != {"executor", "reviewer"}:
        return False
    parts: list[dict[str, int]] = []
    for name in ("executor", "reviewer"):
        part = value.get(name)
        if not isinstance(part, dict) or any(
            not isinstance(part.get(key), int)
            or isinstance(part.get(key), bool)
            or part.get(key) < 0
            for key in _empty_usage_metrics()
        ):
            return False
        parts.append(part)
    return _sum_usage_metrics(parts) == total

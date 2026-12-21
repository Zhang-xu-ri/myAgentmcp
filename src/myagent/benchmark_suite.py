from __future__ import annotations

import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from myagent.benchmark import (
    BenchmarkManifest,
    BenchmarkRunner,
    compare_benchmark_results,
    write_benchmark_result,
)
from myagent.benchmark_corpus import audit_benchmark_suite
from myagent.benchmark_adapters import benchmark_adapter_status
from myagent.benchmark_topology import (
    HARNESS_COMPARISON_SYSTEMS,
    PRODUCT_COMPARISON_SYSTEMS,
)
from myagent.errors import ConfigError
from myagent.understanding_benchmark import (
    UnderstandingBenchmarkManifest,
    UnderstandingBenchmarkRunner,
    compare_understanding_benchmark_results,
    write_understanding_benchmark_result,
)


PRODUCT_SUITE_SYSTEMS = PRODUCT_COMPARISON_SYSTEMS
HARNESS_SUITE_SYSTEMS = HARNESS_COMPARISON_SYSTEMS
# Kept as an alias for callers that imported the original Product topology.
SUITE_SYSTEMS = PRODUCT_SUITE_SYSTEMS
SUITE_STATUS_SCHEMA_VERSION = 3


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _failure_text(exc: BaseException) -> str:
    return str(exc).strip() or type(exc).__name__


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _suite_systems(audit: dict[str, Any]) -> tuple[str, ...]:
    systems = audit.get("systems")
    if isinstance(systems, list) and systems and all(
        isinstance(item, str) and item.strip() for item in systems
    ):
        normalized = tuple(str(item).strip().lower() for item in systems)
        if normalized in {PRODUCT_SUITE_SYSTEMS, HARNESS_SUITE_SYSTEMS}:
            return normalized
        raise ConfigError("Benchmark suite audit returned an unsupported system topology")
    # Compatibility for callers/tests that mock the pre-topology audit shape.
    return PRODUCT_SUITE_SYSTEMS


def _suite_identity(audit: dict[str, Any]) -> dict[str, Any]:
    manifests = audit.get("manifests")
    systems = _suite_systems(audit)
    manifest_sha256 = (
        {
            system: _file_sha256(Path(str(manifests[system])).resolve())
            for system in systems
        }
        if isinstance(manifests, dict)
        and all(system in manifests for system in systems)
        else {}
    )
    return {
        "systems": list(systems),
        "comparison_track": audit.get("comparison_track"),
        "suite_fingerprint": audit.get("suite_fingerprint"),
        "corpus_source_sha256": audit.get("corpus_source_sha256"),
        "release_gate": audit.get("release_gate"),
        "manifest_sha256": manifest_sha256,
    }


def _write_suite_status(path: Path, status: dict[str, Any]) -> None:
    """Persist suite lifecycle state atomically for interrupted real runs."""

    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(status, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    temporary.replace(path)


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load {label} {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ConfigError(f"{label.capitalize()} must be a JSON object: {path}")
    return value


def audit_benchmark_suite_run(
    kind: str,
    output_directory: str | Path,
    *,
    require_complete: bool = False,
) -> dict[str, Any]:
    """Validate that suite lifecycle state matches its reports and comparison."""

    benchmark = str(kind).strip().lower()
    if benchmark not in {"coding", "understanding"}:
        raise ConfigError("Benchmark suite run kind must be coding or understanding")
    output_root = Path(output_directory).resolve()
    status_path = output_root / "suite-status.json"
    status = _load_json_object(status_path, "benchmark suite status")
    schema_version = status.get("schema_version")
    if schema_version not in {2, SUITE_STATUS_SCHEMA_VERSION}:
        raise ConfigError("Benchmark suite status uses an unsupported schema version")
    if status.get("benchmark") != benchmark:
        raise ConfigError("Benchmark suite status kind does not match the requested kind")
    if Path(str(status.get("output_directory", ""))).resolve() != output_root:
        raise ConfigError("Benchmark suite status output directory does not match its location")
    run_id = str(status.get("suite_run_id", "")).strip()
    if not run_id:
        raise ConfigError("Benchmark suite status is missing suite_run_id")
    outcome = str(status.get("status", "")).strip().lower()
    allowed_outcomes = {
        "running", "preflight_failed", "partial", "comparison_failed", "complete"
    }
    if outcome not in allowed_outcomes:
        raise ConfigError(f"Benchmark suite status has an invalid outcome: {outcome!r}")
    systems = status.get("systems")
    declared_systems = status.get("suite_systems")
    if isinstance(declared_systems, list) and declared_systems:
        suite_systems = tuple(str(item).strip().lower() for item in declared_systems)
    elif schema_version == 2:
        suite_systems = PRODUCT_SUITE_SYSTEMS
    elif isinstance(systems, dict):
        suite_systems = tuple(str(item).strip().lower() for item in systems)
    else:
        suite_systems = ()
    if suite_systems not in {PRODUCT_SUITE_SYSTEMS, HARNESS_SUITE_SYSTEMS}:
        raise ConfigError("Benchmark suite status contains an unsupported system topology")
    if not isinstance(systems, dict) or set(systems) != set(suite_systems):
        raise ConfigError("Benchmark suite status systems do not match the suite topology")
    reports = status.get("reports")
    if not isinstance(reports, dict) or any(system not in suite_systems for system in reports):
        raise ConfigError("Benchmark suite status reports must be keyed by suite system")

    verified_reports: dict[str, str] = {}
    for system in suite_systems:
        system_status = systems[system]
        if not isinstance(system_status, dict):
            raise ConfigError(f"Benchmark suite system status must be an object: {system}")
        state = str(system_status.get("status", "")).strip().lower()
        if state == "completed":
            expected = output_root / f"{system}.json"
            recorded = Path(str(system_status.get("report", ""))).resolve()
            listed = Path(str(reports.get(system, ""))).resolve()
            if recorded != expected or listed != expected or not expected.is_file():
                raise ConfigError(f"Completed suite report is missing or misbound: {system}")
            report = _load_json_object(expected, f"{system} benchmark report")
            if str(report.get("system", "")).strip().lower() != system:
                raise ConfigError(f"Suite report system identity does not match: {system}")
            if str(report.get("suite_run_id", "")).strip() != run_id:
                raise ConfigError(f"Suite report run identity does not match: {system}")
            if system_status.get("report_sha256") != _file_sha256(expected):
                raise ConfigError(f"Suite report digest does not match: {system}")
            verified_reports[system] = str(expected)
        else:
            if system in reports:
                raise ConfigError(f"Incomplete suite system cannot declare a report: {system}")
            if (output_root / f"{system}.json").exists():
                raise ConfigError(f"Incomplete suite system has an unbound report: {system}")

    comparison_path = output_root / "comparison.json"
    comparison_verified = False
    if outcome == "complete":
        if set(verified_reports) != set(suite_systems):
            raise ConfigError("Complete suite status requires all suite systems to finish")
        recorded_comparison = Path(str(status.get("comparison", ""))).resolve()
        if recorded_comparison != comparison_path or not comparison_path.is_file():
            raise ConfigError("Complete suite status is missing its bound comparison")
        stored_comparison = _load_json_object(comparison_path, "benchmark comparison")
        if str(stored_comparison.get("suite_run_id", "")).strip() != run_id:
            raise ConfigError("Suite comparison run identity does not match")
        if status.get("comparison_sha256") != _file_sha256(comparison_path):
            raise ConfigError("Suite comparison digest does not match")
        report_paths = tuple(verified_reports[system] for system in suite_systems)
        if benchmark == "coding":
            expected_comparison = compare_benchmark_results(
                report_paths, release_claim=bool(status.get("release_claim"))
            )
        else:
            expected_comparison = compare_understanding_benchmark_results(
                report_paths, release_claim=bool(status.get("release_claim"))
            )
        expected_comparison["suite_run_id"] = run_id
        if stored_comparison != expected_comparison:
            raise ConfigError("Stored suite comparison does not match recomputed reports")
        comparison_verified = True
    elif comparison_path.exists():
        raise ConfigError("Incomplete suite run must not contain a comparison report")

    complete = outcome == "complete" and comparison_verified
    if require_complete and not complete:
        raise ConfigError(f"Benchmark suite run is not complete: {outcome}")
    return {
        "benchmark": benchmark,
        "output_directory": str(output_root),
        "status": outcome,
        "complete": complete,
        "comparison_verified": comparison_verified,
        "completed_systems": list(verified_reports),
        "systems": list(suite_systems),
        "reports": verified_reports,
        "run_settings": dict(status.get("run_settings", {}))
        if isinstance(status.get("run_settings", {}), dict)
        else {},
        "error": status.get("error"),
    }


def _new_suite_status(
    benchmark: str,
    suite_root: Path,
    output_root: Path,
    *,
    release_claim: bool,
    audit: dict[str, Any],
    systems: tuple[str, ...],
    run_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": SUITE_STATUS_SCHEMA_VERSION,
        "suite_run_id": uuid4().hex,
        "benchmark": benchmark,
        "suite_systems": list(systems),
        "status": "running",
        "release_claim": release_claim,
        "run_settings": dict(run_settings or {}),
        "suite_directory": str(suite_root),
        "output_directory": str(output_root),
        "audit_release_ready": audit.get("release_ready"),
        "suite_identity": _suite_identity(audit),
        "started_at": _utc_now(),
        "finished_at": None,
        "resume_attempts": 0,
        "systems": {system: {"status": "pending"} for system in systems},
        "reports": {},
        "error": None,
    }


def _finish_suite_status(
    status: dict[str, Any],
    path: Path,
    *,
    outcome: str,
    error: str | None = None,
) -> None:
    status["status"] = outcome
    status["finished_at"] = _utc_now()
    status["error"] = error
    _write_suite_status(path, status)


def _resume_suite_status(
    benchmark: str,
    suite_root: Path,
    output_root: Path,
    *,
    release_claim: bool,
    audit: dict[str, Any],
    run_settings: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, str], set[str]]:
    checked = audit_benchmark_suite_run(benchmark, output_root)
    if checked["status"] not in {"preflight_failed", "partial", "comparison_failed"}:
        raise ConfigError(
            "Benchmark suite resume requires preflight_failed, partial, or "
            f"comparison_failed status; found {checked['status']!r}"
        )
    status_path = output_root / "suite-status.json"
    status = _load_json_object(status_path, "benchmark suite status")
    if Path(str(status.get("suite_directory", ""))).resolve() != suite_root:
        raise ConfigError("Benchmark suite resume directory does not match the original suite")
    if bool(status.get("release_claim")) != bool(release_claim):
        raise ConfigError("Benchmark suite resume release setting does not match the original run")
    expected_settings = dict(run_settings or {})
    stored_settings_value = status.get("run_settings", {})
    if not isinstance(stored_settings_value, dict):
        raise ConfigError("Benchmark suite status run_settings must be an object")
    stored_settings = dict(stored_settings_value)
    completed = set(checked["completed_systems"])
    # A resumed Understanding suite may legitimately omit the provider after
    # the MyAgent report has already completed.  The remaining native product
    # runs do not use the reviewer, but the original policy remains preserved
    # in suite-status.json.  Compare the settings that are available without
    # weakening policy when MyAgent still needs to run.
    stored_settings_for_compare = dict(stored_settings)
    if (
        benchmark == "understanding"
        and "myagent" in completed
        and "require_distinct_reviewer" not in expected_settings
    ):
        stored_settings_for_compare.pop("require_distinct_reviewer", None)
    # v2 Understanding statuses predate external-credential binding and used
    # an empty settings object; treat the explicit default as equivalent.
    if (
        expected_settings == {"allow_external_credentials": False}
        and stored_settings_for_compare == {}
    ):
        stored_settings_for_compare = expected_settings
    if (
        benchmark == "understanding"
        and status.get("schema_version") == 2
        and set(expected_settings) == {
            "allow_external_credentials",
            "require_distinct_reviewer",
        }
        and stored_settings_for_compare == {}
    ):
        stored_settings_for_compare = expected_settings
    if stored_settings_for_compare != expected_settings:
        raise ConfigError("Benchmark suite resume settings do not match the original run")
    expected_identity = _suite_identity(audit)
    if not expected_identity["manifest_sha256"]:
        raise ConfigError("Benchmark suite audit did not provide manifest identity")
    stored_identity = status.get("suite_identity")
    comparable_identity = expected_identity
    if status.get("schema_version") == 2:
        comparable_identity = {
            key: value for key, value in expected_identity.items() if key != "systems"
        }
    if stored_identity != comparable_identity:
        raise ConfigError("Benchmark suite identity changed since the interrupted run")
    reports = {
        system: str((output_root / f"{system}.json").resolve())
        for system in tuple(expected_identity["systems"])
        if system in completed
    }
    attempts = status.get("resume_attempts", 0)
    if not isinstance(attempts, int) or isinstance(attempts, bool) or attempts < 0:
        raise ConfigError("Benchmark suite resume_attempts is invalid")
    status["status"] = "running"
    status["schema_version"] = SUITE_STATUS_SCHEMA_VERSION
    status["suite_systems"] = list(expected_identity["systems"])
    status["suite_identity"] = expected_identity
    status["finished_at"] = None
    status["error"] = None
    status["resume_attempts"] = attempts + 1
    status["resumed_at"] = _utc_now()
    suite_systems = tuple(str(item) for item in status.get("suite_systems", PRODUCT_SUITE_SYSTEMS))
    for system in suite_systems:
        if system not in completed:
            status["systems"][system] = {"status": "pending"}
    status["reports"] = dict(reports)
    status.pop("comparison", None)
    status.pop("comparison_sha256", None)
    _write_suite_status(status_path, status)
    return status, reports, completed


def run_coding_benchmark_suite(
    suite_directory: str | Path,
    output_directory: str | Path,
    *,
    release_claim: bool = False,
    allow_external_credentials: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Run the audited MyAgent/Codex/Claude Code coding suite.

    All manifests are loaded and validated before the first runner starts.
    Reports already written remain on disk if a later product fails; the
    returned failure is explicit and no synthetic report is created for it.
    """

    audit = audit_benchmark_suite(
        "coding",
        suite_directory,
        require_release_ready=release_claim,
        require_claim_ready=release_claim,
    )
    suite_systems = _suite_systems(audit)
    suite_root = Path(suite_directory).resolve()
    output_root = Path(output_directory).resolve()
    if output_root.exists() and not output_root.is_dir():
        raise ConfigError(f"Benchmark suite output is not a directory: {output_root}")
    if resume and not output_root.is_dir():
        raise ConfigError(f"Benchmark suite resume directory does not exist: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    status_path = output_root / "suite-status.json"
    if resume:
        status, reports, completed = _resume_suite_status(
            "coding",
            suite_root,
            output_root,
            release_claim=release_claim,
            audit=audit,
            run_settings={"allow_external_credentials": allow_external_credentials},
        )
    else:
        stale = [
            output_root / f"{system}.json"
            for system in suite_systems
        ] + [output_root / "comparison.json", status_path]
        existing = [path for path in stale if path.exists()]
        if existing:
            raise ConfigError(
                "Benchmark suite output contains existing report files; choose a new directory: "
                + ", ".join(str(path) for path in existing)
            )
        status = _new_suite_status(
            "coding",
            suite_root,
            output_root,
            release_claim=release_claim,
            audit=audit,
            systems=suite_systems,
            run_settings={"allow_external_credentials": allow_external_credentials},
        )
        reports = {}
        completed = set()
        _write_suite_status(status_path, status)

    manifests: dict[str, BenchmarkManifest] = {}
    current_system: str | None = None
    try:
        for system in suite_systems:
            current_system = system
            manifest_path = suite_root / f"{system}.json"
            manifest = BenchmarkManifest.load(manifest_path)
            # Validate every repository, executable, and hidden fixture before any
            # product is allowed to spend tokens.
            BenchmarkRunner(
                manifest, allow_external_credentials=allow_external_credentials
            ).validate()
            if (
                str(getattr(manifest, "system", "")).strip().lower()
                in {"codex", "claude-code"}
                and str(getattr(getattr(manifest, "runner", None), "type", "")).strip().lower()
                == "external"
            ):
                adapter_status = benchmark_adapter_status(str(manifest.system))
                if not adapter_status.get("ready"):
                    authentication = adapter_status.get("authentication", {})
                    reason = authentication.get("reason") or "native adapter unavailable"
                    raise ConfigError(
                        f"{manifest.system} benchmark preflight failed: {reason}"
                    )
            manifests[system] = manifest
            if system not in completed:
                status["systems"][system] = {"status": "preflight_passed"}
            _write_suite_status(status_path, status)
    except (Exception, KeyboardInterrupt) as exc:
        error = _failure_text(exc)
        if current_system is not None and current_system not in completed:
            status["systems"][current_system] = {
                "status": "preflight_failed",
                "error": error,
            }
        for system in suite_systems:
            if status["systems"][system]["status"] == "pending":
                status["systems"][system] = {"status": "not_started"}
        _finish_suite_status(
            status,
            status_path,
            outcome="partial" if reports else "preflight_failed",
            error=error,
        )
        raise

    current_system = None
    try:
        for system in suite_systems:
            if system in completed:
                continue
            current_system = system
            report_path = output_root / f"{system}.json"
            runner = BenchmarkRunner(
                manifests[system],
                allow_external_credentials=allow_external_credentials,
            )
            result = runner.run(output_path=report_path)
            result["suite_run_id"] = status["suite_run_id"]
            write_benchmark_result(result, report_path)
            reports[system] = str(report_path)
            status["systems"][system] = {
                "status": "completed",
                "report": str(report_path),
                "report_sha256": _file_sha256(report_path),
            }
            status["reports"] = dict(reports)
            _write_suite_status(status_path, status)
    except (Exception, KeyboardInterrupt) as exc:
        error = _failure_text(exc)
        if current_system is not None:
            status["systems"][current_system] = {
                "status": "failed",
                "error": error,
            }
        _finish_suite_status(status, status_path, outcome="partial", error=error)
        raise

    try:
        comparison = compare_benchmark_results(
            tuple(reports[system] for system in suite_systems),
            release_claim=release_claim,
        )
        comparison["suite_run_id"] = status["suite_run_id"]
        comparison_path = output_root / "comparison.json"
        _write_suite_status(comparison_path, comparison)
    except (Exception, KeyboardInterrupt) as exc:
        _finish_suite_status(
            status,
            status_path,
            outcome="comparison_failed",
            error=_failure_text(exc),
        )
        raise
    status["comparison"] = str(comparison_path)
    status["comparison_sha256"] = _file_sha256(comparison_path)
    _finish_suite_status(status, status_path, outcome="complete")
    return {
        "suite": audit,
        "reports": reports,
        "comparison": str(comparison_path),
        "claim_assessment": comparison.get("claim_assessment"),
        "status": str(status_path),
    }


def run_understanding_benchmark_suite(
    suite_directory: str | Path,
    output_directory: str | Path,
    *,
    provider: Any = None,
    reviewer_provider: Any = None,
    require_distinct_reviewer: bool = False,
    release_claim: bool = False,
    allow_external_credentials: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Run an audited Product or shared-model Harness understanding suite.

    The MyAgent manifest uses the supplied model provider; native-product
    manifests use imported, transcript-bound artifacts and therefore do not
    receive a provider. Every case and artifact is validated before a model
    call is allowed.
    """

    audit = audit_benchmark_suite(
        "understanding",
        suite_directory,
        require_release_ready=release_claim,
        require_claim_ready=release_claim,
    )
    suite_systems = _suite_systems(audit)
    suite_root = Path(suite_directory).resolve()
    output_root = Path(output_directory).resolve()
    if output_root.exists() and not output_root.is_dir():
        raise ConfigError(f"Benchmark suite output is not a directory: {output_root}")
    if resume and not output_root.is_dir():
        raise ConfigError(f"Benchmark suite resume directory does not exist: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    status_path = output_root / "suite-status.json"
    if resume:
        status, reports, completed = _resume_suite_status(
            "understanding",
            suite_root,
            output_root,
            release_claim=release_claim,
            audit=audit,
            run_settings={
                "allow_external_credentials": allow_external_credentials,
                "require_distinct_reviewer": require_distinct_reviewer,
            },
        )
    else:
        stale = [
            output_root / f"{system}.json"
            for system in suite_systems
        ] + [output_root / "comparison.json", status_path]
        existing = [path for path in stale if path.exists()]
        if existing:
            raise ConfigError(
                "Benchmark suite output contains existing report files; choose a new directory: "
                + ", ".join(str(path) for path in existing)
            )
        status = _new_suite_status(
            "understanding", suite_root, output_root,
            release_claim=release_claim, audit=audit, systems=suite_systems,
            run_settings={
                "allow_external_credentials": allow_external_credentials,
                "require_distinct_reviewer": require_distinct_reviewer,
            },
        )
        reports = {}
        completed = set()
        _write_suite_status(status_path, status)

    manifests: dict[str, UnderstandingBenchmarkManifest] = {}
    current_system: str | None = None
    try:
        for system in suite_systems:
            current_system = system
            manifest = UnderstandingBenchmarkManifest.load(suite_root / f"{system}.json")
            validation_kwargs: dict[str, Any] = {
                "provider": None,
                "validate_only": True,
            }
            if allow_external_credentials:
                validation_kwargs["allow_external_credentials"] = True
            UnderstandingBenchmarkRunner(manifest, **validation_kwargs).validate()
            manifests[system] = manifest
            if system not in completed:
                status["systems"][system] = {"status": "preflight_passed"}
            _write_suite_status(status_path, status)
    except (Exception, KeyboardInterrupt) as exc:
        error = _failure_text(exc)
        if current_system is not None and current_system not in completed:
            status["systems"][current_system] = {
                "status": "preflight_failed",
                "error": error,
            }
        for system in suite_systems:
            if status["systems"][system]["status"] == "pending":
                status["systems"][system] = {"status": "not_started"}
        _finish_suite_status(
            status,
            status_path,
            outcome="partial" if reports else "preflight_failed",
            error=error,
        )
        raise
    if provider is None and "myagent" not in completed:
        status["systems"]["myagent"] = {
            "status": "preflight_failed",
            "error": "Understanding suite requires a provider for the MyAgent manifest",
        }
        _finish_suite_status(
            status,
            status_path,
            outcome="partial" if reports else "preflight_failed",
            error="Understanding suite requires a provider for the MyAgent manifest",
        )
        raise ConfigError("Understanding suite requires a provider for the MyAgent manifest")

    current_system = None
    try:
        for system in suite_systems:
            if system in completed:
                continue
            current_system = system
            report_path = output_root / f"{system}.json"
            runner_kwargs: dict[str, Any] = {
                "provider": provider if system == "myagent" else None,
            }
            if allow_external_credentials:
                runner_kwargs["allow_external_credentials"] = True
            if system == "myagent" and (
                reviewer_provider is not None or require_distinct_reviewer
            ):
                runner_kwargs.update(
                    {
                        "reviewer_provider": reviewer_provider,
                        "require_distinct_reviewer": require_distinct_reviewer,
                    }
                )
            runner = UnderstandingBenchmarkRunner(
                manifests[system], **runner_kwargs
            )
            result = (
                runner.run(output_path=report_path)
                if system == "hermes"
                else runner.run()
            )
            result["suite_run_id"] = status["suite_run_id"]
            write_understanding_benchmark_result(result, report_path)
            reports[system] = str(report_path)
            status["systems"][system] = {
                "status": "completed",
                "report": str(report_path),
                "report_sha256": _file_sha256(report_path),
            }
            status["reports"] = dict(reports)
            _write_suite_status(status_path, status)
    except (Exception, KeyboardInterrupt) as exc:
        error = _failure_text(exc)
        if current_system is not None:
            status["systems"][current_system] = {
                "status": "failed",
                "error": error,
            }
        _finish_suite_status(status, status_path, outcome="partial", error=error)
        raise

    try:
        comparison = compare_understanding_benchmark_results(
            tuple(reports[system] for system in suite_systems),
            release_claim=release_claim,
        )
        comparison["suite_run_id"] = status["suite_run_id"]
        comparison_path = output_root / "comparison.json"
        _write_suite_status(comparison_path, comparison)
    except (Exception, KeyboardInterrupt) as exc:
        _finish_suite_status(
            status,
            status_path,
            outcome="comparison_failed",
            error=_failure_text(exc),
        )
        raise
    status["comparison"] = str(comparison_path)
    status["comparison_sha256"] = _file_sha256(comparison_path)
    _finish_suite_status(status, status_path, outcome="complete")
    return {
        "suite": audit,
        "reports": reports,
        "comparison": str(comparison_path),
        "claim_assessment": comparison.get("claim_assessment"),
        "status": str(status_path),
    }

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import signal
import subprocess
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

from myagent.config import AgentConfig, VerificationCommand
from myagent.domain import (
    SOURCE_FINGERPRINT_METHOD,
    CheckResult,
    TemporaryVerificationTest,
    VerificationSummary,
)
from myagent.errors import ConfigError
from myagent.platforms import PYTHON_UNAVAILABLE_MESSAGE, resolve_python_command
from myagent.processes import resolve_executable, sanitized_environment
from myagent.relationship_inference import _mask_javascript_non_code
from myagent.scenarios import TEMPORARY_VERIFICATION_PROTOCOL
from myagent.storage import TaskStore
from myagent.trust import project_config_digest, project_trust_status
from myagent.workspace import Workspace, decode_text


TEMPORARY_VERIFICATION_PROTOCOL = "myagent-temporary-verification-v3"
_PLAYWRIGHT_CONFIG_NAMES = (
    "playwright.config.ts",
    "playwright.config.js",
    "playwright.config.mjs",
    "playwright.config.cjs",
)

# The reporter runs in Node's parent process. Test stdout is never parsed as
# evidence, and the file-level success Node emits for an empty/early-exit file
# does not count as an executed test.
_NODE_EXECUTION_REPORTER = r"""
import { writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
const executionPath = __EXECUTION_PATH__;
const normalizePath = (value) => {
  const path = resolve(String(value)).replaceAll('\\', '/');
  return process.platform === 'win32' ? path.toLowerCase() : path;
};
export default async function* (events) {
  const record = { collected: 0, executed: 0, completed: false, files: Object.create(null) };
  const names = { tests: 'tests', pass: 'passed', fail: 'failed',
                  cancelled: 'cancelled', skipped: 'skipped', todo: 'todo' };
  let plan = false;
  for await (const { type, data } of events) {
    const filePath = data.file ? normalizePath(data.file) : null;
    const file = filePath && data.line === 1 && data.name &&
      normalizePath(data.name) === filePath;
    const fileRecord = filePath
      ? (record.files[filePath] ||= { collected: 0, executed: 0 })
      : null;
    if (type === 'test:enqueue' && data.type === 'test' && !file) {
      record.collected++;
      if (fileRecord) fileRecord.collected++;
    }
    if ((type === 'test:pass' || type === 'test:fail') &&
        data.details?.type === 'test' && !file) {
      record.executed++;
      if (fileRecord) fileRecord.executed++;
    }
    if (type === 'test:plan' && data.nesting === 0 && !data.file) plan = true;
    if (type === 'test:diagnostic' && data.nesting === 0) {
      const match = /^(tests|pass|fail|cancelled|skipped|todo) (\d+)$/.exec(data.message);
      if (match) record[names[match[1]]] = Number(match[2]);
    }
    if (type === 'test:stdout' || type === 'test:stderr') yield data.message;
  }
  record.completed = plan;
  writeFileSync(executionPath, JSON.stringify(record), 'utf8');
}
"""


class VerificationPipeline:
    def __init__(
        self,
        config: AgentConfig,
        workspace: Workspace,
        store: TaskStore,
        trust_root: str | Path | None = None,
    ) -> None:
        self.config = config
        self.workspace = workspace
        self.store = store
        self.trust_root = Path(trust_root).resolve() if trust_root is not None else workspace.root
        self.git_executable = resolve_executable("git", excluded_roots=(workspace.root,))
        self.taskkill_executable = resolve_executable(
            "taskkill", excluded_roots=(workspace.root,)
        )

    def run(
        self,
        task_id: str,
        changeset_id: str,
        changed_paths: Sequence[str],
        behavioral_scenarios: Sequence[dict[str, Any]] = (),
        affected_test_paths: Sequence[str] = (),
        temporary_tests: Sequence[TemporaryVerificationTest] = (),
    ) -> VerificationSummary:
        before = self._workspace_integrity()
        checks: list[CheckResult] = []
        python_paths = [path for path in changed_paths if path.lower().endswith(".py")]
        if python_paths:
            checks.append(self._python_syntax(python_paths))
        if all(check.passed for check in checks if check.blocking):
            for command in self.config.verification_commands:
                result = self._run_command(command)
                if _is_pytest_command(command) and result.exit_code == 5:
                    result = CheckResult(
                        result.name,
                        False,
                        result.output
                        + "\nPytest collected no tests; affected behavior remains pending",
                        result.duration_seconds,
                        result.exit_code,
                        "manual",
                        blocking=False,
                        automated=False,
                    )
                checks.append(result)
                if not result.passed and result.blocking:
                    break
        selected_test_results: dict[str, CheckResult] = {}
        if all(check.passed for check in checks if check.blocking) and affected_test_paths:
            for selected, covered_paths in self._run_selected_tests(affected_test_paths):
                checks.append(selected)
                for covered_path in covered_paths:
                    selected_test_results[covered_path] = selected
                if selected.blocking and not selected.passed:
                    break
        temporary_results: dict[str, CheckResult] = {}
        if all(check.passed for check in checks if check.blocking):
            for temporary_test in temporary_tests:
                result = (
                    self._run_temporary_python_test(temporary_test)
                    if self.config.verification_allow_temporary_tests
                    and temporary_test.language == "python"
                    else self._run_temporary_javascript_test(temporary_test)
                    if self.config.verification_allow_temporary_tests
                    and temporary_test.language == "javascript"
                    else CheckResult(
                        f"temporary-test:{temporary_test.name}",
                        False,
                        "Temporary verification tests are disabled by project policy",
                        status="manual",
                        blocking=False,
                        automated=False,
                    )
                )
                checks.append(result)
                temporary_results[temporary_test.name] = result
                if not result.passed:
                    break
        if not checks:
            checks.append(CheckResult("no-configured-checks", True, "No applicable checks configured"))
        manual_scenarios: list[dict[str, Any]] = []
        automated_scenarios: list[dict[str, Any]] = []
        failed_automated_scenarios: list[dict[str, Any]] = []
        covered_status: dict[str, str] = {}
        covered_temporary_tests: dict[str, list[TemporaryVerificationTest]] = {}
        target_status: dict[str, str] = {}
        targeted_temporary_tests: dict[str, list[TemporaryVerificationTest]] = {}
        for temporary_test in temporary_tests:
            result = temporary_results.get(temporary_test.name)
            if result is None:
                continue
            for covered in temporary_test.covers:
                covered_temporary_tests.setdefault(covered, []).append(temporary_test)
                current = covered_status.get(covered, "passed")
                status = (
                    "manual"
                    if not result.automated
                    else "passed" if result.passed else "failed"
                )
                covered_status[covered] = (
                    "failed"
                    if "failed" in {current, status}
                    else "manual" if "manual" in {current, status}
                    else "passed"
                )
            for verification_target in temporary_test.targets:
                targeted_temporary_tests.setdefault(
                    verification_target, []
                ).append(temporary_test)
                current = target_status.get(verification_target, "passed")
                status = (
                    "manual"
                    if not result.automated
                    else "passed" if result.passed else "failed"
                )
                target_status[verification_target] = (
                    "failed"
                    if "failed" in {current, status}
                    else "manual" if "manual" in {current, status}
                    else "passed"
                )
        selected_paths = {
            str(path).replace("\\", "/")
            for path in affected_test_paths
            if str(path).strip()
        }
        passed_selected_paths = {
            path
            for path, result in selected_test_results.items()
            if result.passed and result.automated
        }
        changed_path_set = {
            str(path).replace("\\", "/")
            for path in changed_paths
            if str(path).strip()
        }
        for scenario in behavioral_scenarios:
            if not isinstance(scenario, dict):
                manual_scenarios.append({"scenario": str(scenario)})
                continue
            requires_runtime_evidence = str(scenario.get("kind", "")).strip().lower() in {
                "cross_layer_execution", "behavioral_readback"
            }
            if requires_runtime_evidence:
                # A retry must not inherit evidence from a previous verification run.
                scenario["runtime_verified"] = False
                scenario.pop("evidence_ref", None)
                scenario.pop("temporary_test_sha256", None)
            path = str(scenario.get("path", "")).replace("\\", "/")
            temporary_name = str(scenario.get("temporary_test_name", ""))
            temporary_result = temporary_results.get(temporary_name)
            verification_target = str(
                scenario.get("verification_target", "")
            ).strip()
            if verification_target in target_status:
                coverage_key = verification_target
                covered_result = target_status[verification_target]
                matched_tests = targeted_temporary_tests.get(
                    verification_target, []
                )
            else:
                coverage_key = str(scenario.get("route", "")).strip()
                if coverage_key not in covered_status:
                    coverage_key = str(scenario.get("scenario", ""))
                covered_result = covered_status.get(coverage_key)
                matched_tests = covered_temporary_tests.get(coverage_key, [])
            if temporary_result is not None:
                if not temporary_result.automated:
                    scenario["verification_status"] = "manual"
                    manual_scenarios.append(scenario)
                    continue
                matched_test = next(
                    item for item in temporary_tests if item.name == temporary_name
                )
                if requires_runtime_evidence and not _temporary_test_covers_runtime_scenario(
                    scenario, matched_test
                ):
                    scenario["verification_status"] = "manual"
                    manual_scenarios.append(scenario)
                    continue
                if requires_runtime_evidence and temporary_result.passed and not temporary_probe_has_nonliteral_assertion(
                    matched_test.source, language=matched_test.language
                ):
                    scenario["verification_status"] = "manual"
                    manual_scenarios.append(scenario)
                    continue
                effective_status = "passed" if temporary_result.passed else "failed"
                if requires_runtime_evidence and verification_target:
                    # A target may be exercised by more than one probe.  The
                    # explicitly named probe cannot hide a failed sibling.
                    effective_status = target_status.get(
                        verification_target, effective_status
                    )
                if effective_status == "manual":
                    scenario["verification_status"] = "manual"
                    manual_scenarios.append(scenario)
                    continue
                scenario["verification_status"] = effective_status
                scenario["temporary_test_sha256"] = _source_digest(
                    matched_test.source
                )
                if effective_status == "passed":
                    _record_temporary_runtime_evidence(
                        scenario,
                        task_id=task_id,
                        changeset_id=changeset_id,
                        temporary_test=matched_test,
                    )
                target = (
                    automated_scenarios
                    if temporary_result.passed
                    else failed_automated_scenarios
                )
                target.append(scenario)
            elif covered_result is not None:
                matching_runtime_test = next(
                    (
                        item for item in matched_tests
                        if _temporary_test_covers_runtime_scenario(scenario, item)
                        and (
                            covered_result != "passed"
                            or temporary_probe_has_nonliteral_assertion(
                                item.source, language=item.language
                            )
                        )
                    ),
                    None,
                ) if requires_runtime_evidence else None
                if requires_runtime_evidence and matching_runtime_test is None:
                    scenario["verification_status"] = "manual"
                    manual_scenarios.append(scenario)
                    continue
                scenario["verification_status"] = covered_result
                if covered_result == "manual":
                    manual_scenarios.append(scenario)
                    continue
                if covered_result == "passed" and matching_runtime_test is not None:
                    _record_temporary_runtime_evidence(
                        scenario,
                        task_id=task_id,
                        changeset_id=changeset_id,
                        temporary_test=matching_runtime_test,
                    )
                target = (
                    automated_scenarios
                    if covered_result == "passed"
                    else failed_automated_scenarios
                )
                target.append(scenario)
            elif (
                str(scenario.get("kind", "")).lower() == "test"
                and path in selected_paths
                and path in selected_test_results
                and selected_test_results[path].automated
                and selected_test_results[path].passed
            ):
                scenario["verification_status"] = "passed"
                automated_scenarios.append(scenario)
            elif (
                str(scenario.get("kind", "")).lower() == "test"
                and path in selected_paths
                and path in selected_test_results
                and selected_test_results[path].automated
                and not selected_test_results[path].passed
            ):
                scenario["verification_status"] = "failed"
                failed_automated_scenarios.append(scenario)
            elif passed_selected_paths and _scenario_is_covered_by_selected_tests(
                scenario,
                passed_selected_paths=passed_selected_paths,
                changed_paths=changed_path_set,
            ):
                # A generated contract item is executable when its repository
                # anchor or relationship evidence is part of an affected test
                # run that completed successfully. Keep the receipt explicit
                # so acceptance can distinguish test-runner evidence from a
                # model-authored status claim.
                scenario["verification_status"] = "passed"
                scenario["verification_evidence"] = {
                    "protocol": "myagent-selected-test-evidence-v1",
                    "check": "affected-tests",
                    "paths": sorted(passed_selected_paths),
                }
                automated_scenarios.append(scenario)
            else:
                scenario["verification_status"] = "manual"
                manual_scenarios.append(scenario)
        if manual_scenarios:
            checks.append(
                CheckResult(
                    "behavioral-scenarios",
                    False,
                    "Manual acceptance required; scenarios were not automatically executed: "
                    + "; ".join(
                        str(item.get("scenario", "")) for item in manual_scenarios
                    ),
                    status="manual",
                    blocking=False,
                    automated=False,
                )
            )
        if automated_scenarios or failed_automated_scenarios:
            passed_text = "; ".join(
                str(item.get("scenario", "")) for item in automated_scenarios
            )
            failed_text = "; ".join(
                str(item.get("scenario", ""))
                for item in failed_automated_scenarios
            )
            output_parts = []
            if passed_text:
                output_parts.append("Passed automated scenarios: " + passed_text)
            if failed_text:
                output_parts.append("Failed automated scenarios: " + failed_text)
            checks.append(
                CheckResult(
                    "behavioral-scenarios-automated",
                    not failed_automated_scenarios,
                    "\n".join(output_parts),
                    status="failed" if failed_automated_scenarios else "passed",
                    blocking=True,
                    automated=True,
                )
            )
        after = self._workspace_integrity()
        checks.append(_integrity_result(before, after))
        summary = VerificationSummary(
            all(check.passed for check in checks if check.blocking),
            tuple(checks),
            self.source_fingerprint(),
            SOURCE_FINGERPRINT_METHOD,
        )
        run_id = self.store.record_verification(
            task_id, changeset_id, summary.passed, summary.to_dict()
        )
        summary = replace(
            summary,
            verification_run_id=run_id,
            verification_task_id=task_id,
            verification_changeset_id=changeset_id or "",
        )
        for scenario in behavioral_scenarios:
            if isinstance(scenario, dict):
                scenario["verification_run_id"] = run_id
        return summary

    def _run_temporary_python_test(
        self, temporary_test: TemporaryVerificationTest
    ) -> CheckResult:
        """Require every collected probe to execute successfully.

        unittest treats skips and expected failures as a successful suite.
        Neither proves that a temporary behavioral probe exercised its target.
        """
        digest = _source_digest(temporary_test.source)
        with tempfile.TemporaryDirectory(prefix="myagent-verification-") as directory:
            path = Path(directory) / f"test_{temporary_test.name}.py"
            execution_path = Path(directory) / "execution.json"
            path.write_text(temporary_test.source, encoding="utf-8", newline="\n")
            bootstrap = (
                "import importlib.util, json, pathlib, sys, unittest; "
                "path = pathlib.Path(sys.argv[1]); "
                "spec = importlib.util.spec_from_file_location('myagent_temporary_test', path); "
                "module = importlib.util.module_from_spec(spec); "
                "spec.loader.exec_module(module); "
                "suite = unittest.defaultTestLoader.loadTestsFromModule(module); "
                "count = suite.countTestCases(); "
                "print(f'temporary_test_cases={count}'); "
                "result = unittest.TextTestRunner(verbosity=2).run(suite) if count else None; "
                "ran = result.testsRun if result is not None else 0; "
                "skipped = len(result.skipped) if result is not None else 0; "
                "expected_failures = len(result.expectedFailures) if result is not None else 0; "
                "unexpected_successes = len(result.unexpectedSuccesses) if result is not None else 0; "
                "print(f'temporary_test_run_cases={ran}'); "
                "print(f'temporary_test_skipped={skipped}'); "
                "print(f'temporary_test_expected_failures={expected_failures}'); "
                "print(f'temporary_test_unexpected_successes={unexpected_successes}'); "
                "complete = result is not None and result.wasSuccessful() "
                "and ran == count and not skipped and not expected_failures "
                "and not unexpected_successes; "
                "execution = dict(collected=count, executed=ran, skipped=skipped, "
                "expected_failures=expected_failures, unexpected_successes=unexpected_successes, "
                "failures=len(result.failures) if result is not None else 0, "
                "errors=len(result.errors) if result is not None else 0); "
                "pathlib.Path(sys.argv[2]).write_text(json.dumps(execution), encoding='utf-8'); "
                "print(f'temporary_test_execution_complete={str(complete).lower()}'); "
                "raise SystemExit(0 if complete else 2)"
            )
            result = self._run_command(
                VerificationCommand(
                    f"temporary-test:{temporary_test.name}",
                    "{python}",
                    ("-B", "-c", bootstrap, str(path), str(execution_path)),
                    self.config.runtime.command_timeout_seconds,
                ),
                cwd=Path(directory),
                environment=self._temporary_test_environment(),
            )
            try:
                execution = json.loads(execution_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                execution = None
            counts = (
                "collected", "executed", "skipped", "expected_failures",
                "unexpected_successes", "failures", "errors",
            )
            execution_complete = bool(
                isinstance(execution, dict)
                and all(type(execution.get(key)) is int and execution[key] >= 0 for key in counts)
                and execution["collected"] > 0
                and execution["executed"] == execution["collected"]
                and all(execution[key] == 0 for key in counts[2:])
            )
        manifest = json.dumps(
            {
                "protocol": TEMPORARY_VERIFICATION_PROTOCOL,
                "name": temporary_test.name,
                "language": temporary_test.language,
                "kind": temporary_test.kind,
                "source_sha256": digest,
                "covers": list(temporary_test.covers),
                "targets": list(temporary_test.targets),
            },
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        metadata = (
            f"temporary_test_language=python\n"
            f"temporary_test_kind={temporary_test.kind}\n"
            f"temporary_test_sha256={digest}\n"
            f"covers={'; '.join(temporary_test.covers)}\n"
            f"targets={'; '.join(temporary_test.targets)}\n"
            f"temporary_test_manifest={manifest}\n"
            f"temporary_test_execution_complete={str(execution_complete).lower()}"
        )
        if not execution_complete:
            metadata += "\nTemporary probe did not finish all collected tests successfully"
        output = metadata + ("\n" + result.output if result.output else "")
        passed = result.passed and execution_complete
        return CheckResult(
            result.name,
            passed,
            output[:100_000],
            result.duration_seconds,
            result.exit_code,
            "passed" if passed else "failed",
            result.blocking,
            result.automated,
        )

    def _run_temporary_javascript_test(
        self, temporary_test: TemporaryVerificationTest
    ) -> CheckResult:
        """Run a Node or Playwright test from a short-lived source file.

        Node probes are briefly placed at the workspace root so ESM relative
        imports and package resolution use the repository's normal boundary.
        Playwright specs are placed inside its configured ``testDir`` for the
        same reason. Both probe files are removed before workspace integrity is
        checked; browser output and execution records remain outside the repo.
        """

        digest = _source_digest(temporary_test.source)
        manifest = json.dumps(
            {
                "protocol": TEMPORARY_VERIFICATION_PROTOCOL,
                "name": temporary_test.name,
                "language": temporary_test.language,
                "kind": temporary_test.kind,
                "source_sha256": digest,
                "covers": list(temporary_test.covers),
                "targets": list(temporary_test.targets),
            },
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        metadata = (
            "temporary_test_language=javascript\n"
            f"temporary_test_kind={temporary_test.kind}\n"
            f"temporary_test_sha256={digest}\n"
            f"covers={'; '.join(temporary_test.covers)}\n"
            f"targets={'; '.join(temporary_test.targets)}\n"
            f"temporary_test_manifest={manifest}"
        )
        if temporary_test.kind == "browser":
            test_directory, directory_reason = _playwright_test_directory(
                self.workspace.root
            )
            if test_directory is None:
                return CheckResult(
                    f"temporary-test:{temporary_test.name}",
                    False,
                    metadata
                    + "\nplaywright_test_directory=unresolved"
                    + f"\nplaywright_test_directory_reason={directory_reason}",
                    status="manual",
                    blocking=False,
                    automated=False,
                )
            output_directory = tempfile.TemporaryDirectory(
                prefix="myagent-playwright-"
            )
            path: Path | None = None
            try:
                descriptor, raw_path = tempfile.mkstemp(
                    prefix="myagent-verification-",
                    suffix=".spec.js",
                    dir=test_directory,
                    text=True,
                )
                os.close(descriptor)
                path = Path(raw_path)
                path.write_text(
                    temporary_test.source, encoding="utf-8", newline="\n"
                )
                command = VerificationCommand(
                    f"temporary-test:{temporary_test.name}",
                    "npx",
                    (
                        "--no-install",
                        "playwright",
                        "test",
                        str(path),
                        "--reporter=json",
                        "--output",
                        str(Path(output_directory.name) / "playwright-output"),
                    ),
                    self.config.runtime.command_timeout_seconds,
                )
                result = self._run_command(
                    command,
                    cwd=self.workspace.root,
                    environment=self._temporary_test_environment(),
                )
                report = _parse_json_report(result.output)
                execution_complete, execution_stats = _playwright_execution_complete(
                    report, expected_file=path.name
                )
            finally:
                if path is not None:
                    path.unlink(missing_ok=True)
                output_directory.cleanup()
        else:
            with tempfile.TemporaryDirectory(
                prefix="myagent-verification-"
            ) as directory:
                execution_path = Path(directory) / "execution.json"
                reporter_path = Path(directory) / "execution-reporter.mjs"
                reporter_path.write_text(
                    _NODE_EXECUTION_REPORTER.replace(
                        "__EXECUTION_PATH__", json.dumps(str(execution_path))
                    ),
                    encoding="utf-8", newline="\n",
                )
                node_test_path: Path | None = None
                try:
                    descriptor, raw_path = tempfile.mkstemp(
                        prefix=".myagent-verification-",
                        suffix=".test.mjs",
                        dir=self.workspace.root,
                        text=True,
                    )
                    os.close(descriptor)
                    node_test_path = Path(raw_path)
                    node_test_path.write_text(
                        temporary_test.source, encoding="utf-8", newline="\n"
                    )
                    command = VerificationCommand(
                        f"temporary-test:{temporary_test.name}",
                        "node",
                        (
                            "--test",
                            f"--test-reporter={reporter_path.as_uri()}",
                            str(node_test_path),
                        ),
                        self.config.runtime.command_timeout_seconds,
                    )
                    result = self._run_command(
                        command,
                        cwd=self.workspace.root,
                        environment=self._temporary_test_environment(),
                    )
                    execution_complete, execution_stats = _node_test_execution_complete(
                        _read_execution_record(execution_path)
                    )
                finally:
                    if node_test_path is not None:
                        node_test_path.unlink(missing_ok=True)
        if temporary_test.kind == "browser":
            metadata += (
                f"\nplaywright_test_directory={test_directory}"
                f"\nplaywright_test_directory_reason={directory_reason}"
            )
        metadata += (
            f"\ntemporary_test_execution_complete={str(execution_complete).lower()}"
            + "\n"
            + "\n".join(
                f"temporary_test_{key}={value}"
                for key, value in sorted(execution_stats.items())
            )
        )
        if not execution_complete:
            metadata += "\nTemporary JavaScript probe did not collect and pass every test"
        output = metadata + ("\n" + result.output if result.output else "")
        passed = result.passed and execution_complete
        return CheckResult(
            result.name,
            passed,
            output[:100_000],
            result.duration_seconds,
            result.exit_code,
            "passed" if passed else "failed",
            result.blocking,
            result.automated,
        )

    def _run_selected_tests(
        self, paths: Sequence[str]
    ) -> list[tuple[CheckResult, tuple[str, ...]]]:
        selected = tuple(
            dict.fromkeys(
                str(path).replace("\\", "/")
                for path in paths
                if str(path).strip()
            )
        )
        if not selected:
            return []
        templates = self._test_command_templates()
        results: list[tuple[CheckResult, tuple[str, ...]]] = []
        covered: set[str] = set()
        for family, command, base_args in templates:
            compatible = tuple(
                path
                for path in selected
                if path not in covered and _test_path_family(path) == family
            )
            if not compatible:
                continue
            args = _selected_test_args(family, command.program, base_args, compatible)
            output_suffix = ""
            if _is_native_node_test_command(family, command):
                with tempfile.TemporaryDirectory(
                    prefix="myagent-selected-tests-"
                ) as directory:
                    execution_path = Path(directory) / "execution.json"
                    reporter_path = Path(directory) / "execution-reporter.mjs"
                    reporter_path.write_text(
                        _NODE_EXECUTION_REPORTER.replace(
                            "__EXECUTION_PATH__", json.dumps(str(execution_path))
                        ),
                        encoding="utf-8",
                        newline="\n",
                    )
                    args_with_reporter = list(args)
                    selected_normalized = {
                        path.replace("\\", "/") for path in compatible
                    }
                    insert_at = next(
                        (
                            index
                            for index, value in enumerate(args_with_reporter)
                            if value.replace("\\", "/") in selected_normalized
                        ),
                        len(args_with_reporter),
                    )
                    args_with_reporter.insert(
                        insert_at,
                        f"--test-reporter={reporter_path.as_uri()}",
                    )
                    result = self._run_command(
                        VerificationCommand(
                            "affected-tests",
                            command.program,
                            tuple(args_with_reporter),
                            command.timeout_seconds,
                        )
                    )
                    result, output_suffix = self._node_selected_test_result(
                        result,
                        _read_execution_record(execution_path),
                        compatible,
                    )
            else:
                result = self._run_command(
                    VerificationCommand(
                        "affected-tests",
                        command.program,
                        args,
                        command.timeout_seconds,
                    ),
                    environment=self._selected_test_environment(command),
                )
                if _is_pytest_command(command) and result.exit_code == 5:
                    result = CheckResult(
                        result.name,
                        False,
                        result.output
                        + "\nPytest collected no selected tests; affected behavior remains pending",
                        result.duration_seconds,
                        result.exit_code,
                        "manual",
                        blocking=False,
                        automated=False,
                    )
            output = (
                f"runner={command.name}\nselected_paths={'; '.join(compatible)}"
                + ("\n" + result.output if result.output else "")
                + output_suffix
            )
            results.append(
                (
                    CheckResult(
                        result.name,
                        result.passed,
                        output[:100_000],
                        result.duration_seconds,
                        result.exit_code,
                        result.status,
                        result.blocking,
                        result.automated,
                    ),
                    compatible,
                )
            )
            covered.update(compatible)
            if result.blocking and not result.passed:
                break
        unmatched = tuple(path for path in selected if path not in covered)
        if unmatched:
            results.append(
                (
                    CheckResult(
                        "affected-tests",
                        False,
                        "Selected affected tests (manual/configured runner required): "
                        + ", ".join(unmatched),
                        status="manual",
                        blocking=False,
                        automated=False,
                    ),
                    unmatched,
                )
            )
        return results

    def _node_selected_test_result(
        self,
        result: CheckResult,
        record: Any,
        selected: tuple[str, ...],
    ) -> tuple[CheckResult, str]:
        """Require reporter evidence from the single selected-test execution."""

        completed, stats = _node_test_execution_complete(record)
        expected = len(selected)
        report_written = isinstance(record, dict) and record.get("completed") is True
        file_stats = _node_selected_file_counts(record, selected, self.workspace.root)
        selected_files_complete = all(
            item["collected"] > 0 and item["executed"] > 0
            for item in file_stats.values()
        )
        successful = result.passed and completed and selected_files_complete
        suffix = (
            "\nselected_test_execution_protocol=myagent-selected-test-execution-v1"
            + f"\nselected_test_collected={stats['collected']}"
            + f"\nselected_test_executed={stats['executed']}"
            + f"\nselected_test_expected_paths={expected}"
            + f"\nselected_test_report_complete={str(completed).lower()}"
            + "\nselected_test_file_counts="
            + json.dumps(file_stats, sort_keys=True)
        )
        if not successful:
            missing_file_tests = report_written and result.passed and not selected_files_complete
            message = (
                "Selected Node test file collected or executed zero tests"
                if missing_file_tests
                else "Selected Node test execution report was missing or incomplete"
            )
            return (
                CheckResult(
                    result.name, False, result.output + "\n" + message,
                    result.duration_seconds, result.exit_code,
                    "manual" if missing_file_tests else "failed",
                    blocking=not missing_file_tests,
                    automated=not missing_file_tests,
                ),
                suffix,
            )
        return (
            CheckResult(
                result.name, True, result.output,
                result.duration_seconds, result.exit_code, "passed",
                result.blocking, result.automated,
            ),
            suffix,
        )

    def _test_command_templates(
        self,
    ) -> list[tuple[str, VerificationCommand, tuple[str, ...]]]:
        templates: list[tuple[str, VerificationCommand, tuple[str, ...]]] = []
        seen_families: set[str] = set()
        for command in self.config.verification_commands:
            family = _test_command_family(command)
            if family is None or family in seen_families:
                continue
            seen_families.add(family)
            templates.append((family, command, tuple(command.args)))
        return templates

    def run_configured(self) -> VerificationSummary:
        before = self._workspace_integrity()
        checks: list[CheckResult] = []
        for command in self.config.verification_commands:
            result = self._run_command(command)
            checks.append(result)
            if not result.passed:
                break
        if not checks:
            checks.append(CheckResult("no-configured-checks", True, "No checks configured"))
        after = self._workspace_integrity()
        checks.append(_integrity_result(before, after))
        return VerificationSummary(
            all(check.passed for check in checks),
            tuple(checks),
            self.source_fingerprint(),
            SOURCE_FINGERPRINT_METHOD,
        )

    def source_fingerprint(self) -> str:
        """Hash Git-visible source without mutable protected runtime state."""

        return self._workspace_integrity(include_protected=False)[0]

    def _workspace_integrity(
        self, *, include_protected: bool = True
    ) -> tuple[str, str]:
        if self.git_executable is None:
            unavailable = "Git executable is unavailable outside the workspace"
            return hashlib.sha256(unavailable.encode()).hexdigest(), unavailable
        git_environment = sanitized_environment(
            extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
        )
        diff = subprocess.run(
            [self.git_executable, "diff", "--binary", "--no-ext-diff", "HEAD", "--"],
            cwd=self.workspace.root,
            env=git_environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=60,
            check=False,
        )
        if diff.returncode != 0:
            diff = subprocess.run(
                [self.git_executable, "diff", "--binary", "--no-ext-diff", "--"],
                cwd=self.workspace.root,
                env=git_environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=60,
                check=False,
            )
        untracked = subprocess.run(
            [self.git_executable, "ls-files", "--others", "--exclude-standard", "-z"],
            cwd=self.workspace.root,
            env=git_environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=60,
            check=False,
        )
        digest = hashlib.sha256(diff.stdout)
        visible_untracked: list[str] = []
        for raw_path in sorted(item for item in untracked.stdout.split(b"\x00") if item):
            path = raw_path.decode("utf-8", errors="surrogateescape").replace("\\", "/")
            if self.workspace.is_protected(path):
                continue
            visible_untracked.append(path)
            digest.update(path.encode("utf-8", errors="surrogateescape"))
            try:
                digest.update((self.workspace.root / path).read_bytes())
            except OSError:
                digest.update(b"<unreadable>")
        if include_protected:
            digest.update(b"\x00protected-state\x00")
            digest.update(self._protected_workspace_digest())
        status = subprocess.run(
            [self.git_executable, "status", "--short", "--untracked-files=all"],
            cwd=self.workspace.root,
            env=git_environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=60,
            check=False,
        )
        status_text = decode_text(status.stdout, self.config.runtime.encoding_fallbacks)
        return digest.hexdigest(), status_text

    def _protected_workspace_digest(self) -> bytes:
        digest = hashlib.sha256()
        pending = [self.workspace.root]
        while pending:
            directory = pending.pop()
            try:
                entries = sorted(os.scandir(directory), key=lambda item: item.name)
            except OSError as exc:
                relative = directory.relative_to(self.workspace.root).as_posix()
                digest.update(f"unreadable-directory:{relative}:{exc}".encode("utf-8"))
                continue
            for entry in entries:
                path = Path(entry.path)
                relative = path.relative_to(self.workspace.root).as_posix()
                if relative == ".git" or relative.startswith(".git/"):
                    continue
                try:
                    is_directory = entry.is_dir(follow_symlinks=False)
                    is_file = entry.is_file(follow_symlinks=False)
                    is_link = entry.is_symlink()
                except OSError as exc:
                    digest.update(f"unreadable-entry:{relative}:{exc}".encode("utf-8"))
                    continue
                if self.workspace.is_protected(relative):
                    kind = "link" if is_link else "directory" if is_directory else "file"
                    digest.update(f"{kind}:{relative}\x00".encode("utf-8"))
                    if is_link:
                        try:
                            digest.update(os.readlink(path).encode("utf-8", errors="surrogateescape"))
                        except OSError:
                            digest.update(b"<unreadable-link>")
                    elif is_file:
                        try:
                            with path.open("rb") as handle:
                                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                                    digest.update(chunk)
                        except OSError:
                            digest.update(b"<unreadable-file>")
                if is_directory:
                    pending.append(path)
        return digest.digest()

    def _python_syntax(self, paths: Sequence[str]) -> CheckResult:
        started = time.monotonic()
        errors: list[str] = []
        for rel in paths:
            try:
                snapshot = self.workspace.snapshot(rel)
                source = decode_text(snapshot.content or b"", self.config.runtime.encoding_fallbacks)
                compile(source, rel, "exec")
            except Exception as exc:
                errors.append(f"{rel}: {exc}")
        return CheckResult(
            "python-syntax",
            not errors,
            "\n".join(errors) if errors else f"Compiled {len(paths)} Python file(s)",
            time.monotonic() - started,
            1 if errors else 0,
        )

    def _run_command(
        self,
        command: VerificationCommand,
        *,
        cwd: Path | None = None,
        environment: dict[str, str] | None = None,
    ) -> CheckResult:
        timeout = command.timeout_seconds or self.config.runtime.command_timeout_seconds
        started = time.monotonic()
        trust_error = self._verification_trust_error()
        if trust_error is not None:
            return CheckResult(
                command.name,
                False,
                trust_error,
                time.monotonic() - started,
                None,
            )
        program = self._resolve_program(command.program)
        if program is None:
            detail = (
                PYTHON_UNAVAILABLE_MESSAGE
                if command.program == "{python}"
                else f"executable is unavailable outside the workspace: {command.program}"
            )
            return CheckResult(
                command.name,
                False,
                f"Cannot start command: {detail}",
                time.monotonic() - started,
                None,
            )
        popen_kwargs: dict[str, object] = {}
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            popen_kwargs["start_new_session"] = True
        try:
            process = subprocess.Popen(
                [*program, *command.args],
                cwd=cwd or self.workspace.root,
                env=environment or self._verification_environment(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                **popen_kwargs,
            )
            try:
                stdout, stderr = process.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                self._terminate_tree(process)
                stdout, stderr = process.communicate()
                output = _combined_output(stdout, stderr, self.config.runtime.encoding_fallbacks)
                return CheckResult(
                    command.name,
                    False,
                    f"Timed out after {timeout}s\n{output}"[:100_000],
                    time.monotonic() - started,
                    None,
                )
        except OSError as exc:
            return CheckResult(
                command.name,
                False,
                f"Cannot start command: {exc}",
                time.monotonic() - started,
                None,
            )
        output = _combined_output(stdout, stderr, self.config.runtime.encoding_fallbacks)
        return CheckResult(
            command.name,
            process.returncode == 0,
            output[:100_000],
            time.monotonic() - started,
            process.returncode,
        )

    def _resolve_program(self, program: str) -> tuple[str, ...] | None:
        if program == "{python}":
            return resolve_python_command(
                self.config.runtime.python,
                excluded_root=self.workspace.root,
            )
        resolved = resolve_executable(program, excluded_roots=(self.workspace.root,))
        return (resolved,) if resolved else None

    def _verification_environment(self) -> dict[str, str]:
        return sanitized_environment(
            (self.config.models.api_key_env,),
            overrides={"PYTHONDONTWRITEBYTECODE": "1"},
        )

    def _selected_test_environment(
        self, command: VerificationCommand
    ) -> dict[str, str]:
        """Carry safe environment setup from inline test wrappers to reruns."""

        environment = self._verification_environment()
        args = tuple(str(item) for item in command.args)
        inline_index = next(
            (index for index, value in enumerate(args) if value in {"-c", "--command"}),
            None,
        )
        source = args[inline_index + 1] if inline_index is not None and inline_index + 1 < len(args) else ""
        if "PYTEST_DISABLE_PLUGIN_AUTOLOAD" in source:
            environment["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        return environment

    def _temporary_test_environment(self) -> dict[str, str]:
        environment = self._verification_environment()
        import_paths = [str(self.workspace.root)]
        source_root = self.workspace.root / "src"
        if source_root.is_dir():
            import_paths.append(str(source_root))
        existing = environment.get("PYTHONPATH", "").strip()
        if existing:
            import_paths.append(existing)
        environment["PYTHONPATH"] = os.pathsep.join(import_paths)
        node_modules = self.workspace.root / "node_modules"
        if node_modules.is_dir():
            node_paths = [str(node_modules)]
            existing_node = environment.get("NODE_PATH", "").strip()
            if existing_node:
                node_paths.append(existing_node)
            environment["NODE_PATH"] = os.pathsep.join(node_paths)
        return environment

    def _verification_trust_error(self) -> str | None:
        loaded_digest = self.config.project_config_sha256
        if not loaded_digest:
            return "Refusing to run a verification command that did not come from a trusted project configuration"
        try:
            workspace_digest = project_config_digest(self.workspace.root)
            status = project_trust_status(self.trust_root)
        except ConfigError as exc:
            return f"Cannot confirm project trust before running verification: {exc}"
        if (
            workspace_digest != loaded_digest
            or not status["trusted"]
            or status["config_sha256"] != loaded_digest
        ):
            return (
                "Refusing to run verification because this workspace and its current "
                ".agent.toml have not been trusted"
            )
        return None

    def _terminate_tree(self, process: subprocess.Popen[bytes]) -> None:
        if os.name == "nt" and self.taskkill_executable:
            subprocess.run(
                [self.taskkill_executable, "/PID", str(process.pid), "/T", "/F"],
                cwd=Path(self.taskkill_executable).parent,
                env=sanitized_environment(),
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


def _playwright_test_directory(
    workspace_root: Path,
) -> tuple[Path | None, str]:
    """Resolve a safe static Playwright ``testDir`` for a temporary spec.

    The config is JavaScript/TypeScript, so executing it just to discover a
    directory would give project code arbitrary authority. A small lexical
    scanner accepts only a quoted literal and rejects dynamic expressions or
    paths that escape the workspace.
    """

    root = workspace_root.resolve()
    config_path = next(
        (root / name for name in _PLAYWRIGHT_CONFIG_NAMES if (root / name).is_file()),
        None,
    )
    if config_path is None:
        return root, "no Playwright config found; using workspace root"
    try:
        source = config_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        return None, f"cannot read {config_path.name}: {exc}"

    state, value = _scan_static_test_dir(source)
    if state == "absent":
        return root, f"{config_path.name} has no testDir; using workspace root"
    if state == "dynamic":
        return None, f"{config_path.name} testDir is dynamic; refusing to guess"
    assert value is not None
    if not value or "\x00" in value:
        return None, f"{config_path.name} testDir is empty or invalid"
    candidate = (config_path.parent / value).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return None, f"{config_path.name} testDir escapes the workspace"
    if not candidate.is_dir():
        return None, f"{config_path.name} testDir does not exist: {value}"
    return candidate, f"static testDir from {config_path.name}"


def _scan_static_test_dir(source: str) -> tuple[str, str | None]:
    """Return ``(state, value)`` where state is absent, static, or dynamic."""

    index = 0
    length = len(source)
    static_value: str | None = None
    while index < length:
        character = source[index]
        if character in {"'", '"'}:
            end, quoted = _read_javascript_string(source, index)
            if end is not None and quoted == "testDir":
                cursor = end
                while cursor < length and source[cursor].isspace():
                    cursor += 1
                if cursor < length and source[cursor] == ":":
                    cursor += 1
                    while cursor < length and source[cursor].isspace():
                        cursor += 1
                    if cursor >= length or source[cursor] not in {"'", '"'}:
                        return "dynamic", None
                    value_end, value = _read_javascript_string(source, cursor)
                    if value_end is None:
                        return "dynamic", None
                    if static_value is not None and static_value != value:
                        return "dynamic", None
                    static_value = value
                    index = value_end
                    continue
            index = end if end is not None else length
            continue
        if character == "`":
            index = _skip_javascript_string(source, index)
            continue
        if character == "/" and index + 1 < length:
            if source[index + 1] == "/":
                index = source.find("\n", index + 2)
                if index < 0:
                    break
                continue
            if source[index + 1] == "*":
                end = source.find("*/", index + 2)
                if end < 0:
                    break
                index = end + 2
                continue
        if character.isalpha() or character in "_$":
            start = index
            index += 1
            while index < length and (source[index].isalnum() or source[index] in "_$"):
                index += 1
            if source[start:index] != "testDir":
                continue
            cursor = index
            while cursor < length and source[cursor].isspace():
                cursor += 1
            if cursor >= length or source[cursor] != ":":
                continue
            cursor += 1
            while cursor < length and source[cursor].isspace():
                cursor += 1
            if cursor >= length:
                return "dynamic", None
            if source[cursor] not in {"'", '"'}:
                return "dynamic", None
            end, value = _read_javascript_string(source, cursor)
            if end is None:
                return "dynamic", None
            if static_value is not None and static_value != value:
                return "dynamic", None
            static_value = value
            index = end
            continue
        index += 1
    return ("static", static_value) if static_value is not None else ("absent", None)


def _skip_javascript_string(source: str, start: int) -> int:
    quote = source[start]
    index = start + 1
    while index < len(source):
        if source[index] == "\\":
            index += 2
            continue
        if source[index] == quote:
            return index + 1
        index += 1
    return len(source)


def _read_javascript_string(source: str, start: int) -> tuple[int | None, str]:
    quote = source[start]
    value: list[str] = []
    index = start + 1
    while index < len(source):
        character = source[index]
        if character == "\\":
            if index + 1 >= len(source):
                return None, ""
            escaped = source[index + 1]
            escapes = {"n": "\n", "r": "\r", "t": "\t"}
            value.append(escapes.get(escaped, escaped))
            index += 2
            continue
        if character == quote:
            return index + 1, "".join(value)
        if character in {"\r", "\n"}:
            return None, ""
        value.append(character)
        index += 1
    return None, ""


_PYTHON_TEST_SUFFIXES = frozenset({".py"})
_NODE_TEST_SUFFIXES = frozenset({".cjs", ".js", ".jsx", ".mjs", ".ts", ".tsx", ".vue"})


def _test_path_family(path: str) -> str | None:
    suffix = Path(path).suffix.lower()
    if suffix in _PYTHON_TEST_SUFFIXES:
        return "python"
    if suffix in _NODE_TEST_SUFFIXES:
        return "node"
    return None


def _is_pytest_command(command: VerificationCommand) -> bool:
    args = tuple(str(item).strip().casefold() for item in command.args)
    program = Path(command.program).name.casefold()
    return (
        "pytest" in program
        or any(
            arg in {"-c", "--command"}
            and index + 1 < len(args)
            and "pytest" in args[index + 1]
            for index, arg in enumerate(args)
        )
        or any(
            arg == "-m" and index + 1 < len(args) and args[index + 1] == "pytest"
            for index, arg in enumerate(args)
        )
    )


def _is_native_node_test_command(
    family: str, command: VerificationCommand
) -> bool:
    program = Path(command.program).name.casefold()
    args = tuple(str(item).strip().casefold() for item in command.args)
    return family == "node" and program in {"node", "node.exe"} and "--test" in args


def _test_command_family(command: VerificationCommand) -> str | None:
    args = tuple(str(item).strip().lower() for item in command.args)
    for index, arg in enumerate(args[:-1]):
        if arg == "-m" and args[index + 1] in {"pytest", "unittest"}:
            return "python"
    program = Path(command.program).name.lower()
    # A project often wraps pytest in ``python -c`` to set environment flags.
    # The placeholder is resolved only when the process starts, so recognize
    # both the placeholder and concrete Python launchers here.
    if program in {"{python}", "python", "python.exe", "py", "py.exe"}:
        inline_index = next(
            (index for index, arg in enumerate(args) if arg in {"-c", "--command"}),
            None,
        )
        if inline_index is not None and "pytest" in " ".join(args[inline_index + 1 :]):
            return "python"
    if "pytest" in program or program in {"pytest", "pytest.exe"}:
        return "python"
    if program in {"jest", "jest.cmd", "jest.exe", "mocha", "mocha.cmd", "mocha.exe", "vitest", "vitest.cmd", "vitest.exe"}:
        return "node"
    if program in {"node", "node.exe"} and "--test" in args:
        return "node"
    if program in {"npx", "npx.cmd", "pnpx", "pnpx.cmd"} and args:
        if args[0] in {"jest", "mocha", "vitest"}:
            return "node"
    if program in {
        "bun", "bun.exe", "npm", "npm.cmd", "npm.exe", "pnpm", "pnpm.cmd",
        "pnpm.exe", "yarn", "yarn.cmd", "yarn.exe",
    }:
        if args and (
            args[0] == "test"
            or args[0].startswith("test:")
            or len(args) >= 2
            and args[0] == "run"
            and (args[1] == "test" or args[1].startswith("test:"))
        ):
            return "node"
    return None


def _selected_test_args(
    family: str,
    program: str,
    args: tuple[str, ...],
    selected: tuple[str, ...],
) -> tuple[str, ...]:
    if family == "python":
        inline_index = next(
            (index for index, value in enumerate(args) if value in {"-c", "--command"}),
            None,
        )
        if inline_index is not None:
            source = args[inline_index + 1] if inline_index + 1 < len(args) else ""
            pytest_args = _inline_pytest_args(source)
            # Preserve interpreter flags before ``-c`` and run selected files
            # through pytest's normal module entry point. This avoids rewriting
            # arbitrary project source while retaining literal options such as
            # ``-q`` from pytest.main([...]).
            return (*args[:inline_index], "-m", "pytest", *pytest_args, *selected)
    if family == "python" and "-m" in args:
        module_index = args.index("-m")
        module = args[module_index + 1] if module_index + 1 < len(args) else ""
        if module.lower() == "unittest":
            return tuple(args[:module_index]) + ("-m", "unittest", *selected)
    program_name = Path(program).name.lower()
    if program_name in {
        "bun", "bun.exe", "npm", "npm.cmd", "npm.exe", "pnpm", "pnpm.cmd",
        "pnpm.exe", "yarn", "yarn.cmd", "yarn.exe",
    } and "--" not in args:
        return (*args, "--", *selected)
    return (*args, *selected)


def _inline_pytest_args(source: str) -> tuple[str, ...]:
    """Extract literal ``pytest.main([...])`` options from an inline command."""

    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return ()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != "main" or not node.args:
            continue
        try:
            value = ast.literal_eval(node.args[0])
        except (ValueError, TypeError):
            continue
        if isinstance(value, (list, tuple)) and all(
            isinstance(item, str) for item in value
        ):
            return tuple(value)
    return ()


def _scenario_is_covered_by_selected_tests(
    scenario: dict[str, Any],
    *,
    passed_selected_paths: set[str],
    changed_paths: set[str],
) -> bool:
    """Bind generated non-interactive scenarios to a passing test receipt."""

    kind = str(scenario.get("kind", "")).strip().casefold()
    if kind in {
        "manual",
        "unresolved_boundary",
        "cross_layer_execution",
        "behavioral_readback",
        "api",
        "event",
        "side_effect",
        "temporary_test",
        "temporary_api_test",
    }:
        return False
    anchors = scenario.get("anchors", [])
    anchor_paths: set[str] = set()
    if isinstance(anchors, list):
        for anchor in anchors:
            if not isinstance(anchor, dict):
                continue
            if str(anchor.get("kind", "")).casefold() in {"path", "test"}:
                value = str(anchor.get("value", "")).replace("\\", "/").strip()
                if value:
                    anchor_paths.add(value)
    if anchor_paths & passed_selected_paths:
        return True
    for value in (scenario.get("evidence"), scenario.get("relationship_chain")):
        edges = value if isinstance(value, list) else [value]
        for edge in edges:
            if not isinstance(edge, dict):
                continue
            edge_path = str(edge.get("file_path", "")).replace("\\", "/").strip()
            if edge_path and (edge_path in passed_selected_paths or edge_path in changed_paths):
                return True
    return False


def _combined_output(stdout: bytes, stderr: bytes, encodings: tuple[str, ...]) -> str:
    output = decode_text(stdout, encodings)
    error = decode_text(stderr, encodings)
    if output and error:
        return output.rstrip() + "\n" + error.rstrip()
    return (output or error).rstrip()


def _source_digest(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _read_execution_record(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _parse_json_report(output: str) -> Any:
    """Extract Playwright's single JSON reporter document from stdout."""
    text = output or ""
    decoder = json.JSONDecoder()
    report = None
    index = 0
    while index < len(text):
        start = text.find("{", index)
        if start < 0:
            break
        try:
            value, end = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            index = start + 1
            continue
        if isinstance(value, dict) and isinstance(value.get("suites"), list):
            # The official reporter writes its document after test output. Keep
            # the last complete candidate so ordinary runner diagnostics or a
            # test's earlier JSON log cannot be mistaken for the final report.
            report = value
        # Skip the complete object, including all nested objects, so a nested
        # suite cannot replace the top-level report we just selected.
        index = start + end
    return report


def _node_test_execution_complete(record: Any) -> tuple[bool, dict[str, int]]:
    """Require runner-owned counts and real tests, excluding file wrappers."""
    keys = ("tests", "collected", "executed", "passed", "failed", "cancelled", "skipped", "todo")
    if not isinstance(record, dict) or not all(
        type(record.get(key)) is int and record[key] >= 0 for key in keys
    ):
        return False, {key: 0 for key in keys}
    stats = {key: record[key] for key in keys}
    complete = bool(
        record.get("completed") is True
        and stats["tests"] > 0
        and stats["collected"] == stats["executed"] == stats["tests"]
        and stats["passed"] == stats["tests"]
        and all(stats[key] == 0 for key in ("failed", "cancelled", "skipped", "todo"))
    )
    return complete, stats


def _node_selected_file_counts(
    record: Any, selected: Sequence[str], workspace_root: Path
) -> dict[str, dict[str, int]]:
    files = record.get("files") if isinstance(record, dict) else None
    if not isinstance(files, dict):
        files = {}
    result: dict[str, dict[str, int]] = {}
    for selected_path in selected:
        candidate = Path(selected_path)
        if not candidate.is_absolute():
            candidate = workspace_root / candidate
        key = os.path.normcase(str(candidate.resolve())).replace("\\", "/")
        counts = files.get(key)
        if not isinstance(counts, dict):
            counts = {}
        result[selected_path] = {
            "collected": counts.get("collected", 0)
            if type(counts.get("collected", 0)) is int else 0,
            "executed": counts.get("executed", 0)
            if type(counts.get("executed", 0)) is int else 0,
        }
    return result


def _playwright_execution_complete(
    report: Any, *, expected_file: str
) -> tuple[bool, dict[str, int]]:
    """Validate the complete JSON report, including retries and expected status."""
    stats = {
        "tests": 0, "probe_tests": 0, "passed": 0,
        "failed": 0, "skipped": 0, "incomplete": 0,
    }
    if not isinstance(report, dict) or not isinstance(report.get("suites"), list):
        return False, stats

    def visit(suites: list[Any], inherited_file: str | None = None) -> None:
        for suite in suites:
            if not isinstance(suite, dict):
                stats["incomplete"] += 1
                continue
            specs = suite.get("specs", [])
            children = suite.get("suites", [])
            suite_file = suite.get("file") if isinstance(suite.get("file"), str) else inherited_file
            if not isinstance(specs, list) or not isinstance(children, list):
                stats["incomplete"] += 1
                continue
            for spec in specs:
                if not isinstance(spec, dict) or not isinstance(spec.get("tests"), list) or not spec["tests"]:
                    stats["incomplete"] += 1
                    continue
                for test in spec["tests"]:
                    spec_file = spec.get("file") if isinstance(spec.get("file"), str) else suite_file
                    if isinstance(spec_file, str) and Path(spec_file).name == expected_file:
                        stats["probe_tests"] += 1
                    check_test(test)
            visit(children, suite_file)

    def check_test(test: Any) -> None:
        stats["tests"] += 1
        if not isinstance(test, dict) or not isinstance(test.get("results"), list) or not test["results"]:
            stats["incomplete"] += 1
            return
        results = test["results"]
        statuses = [item.get("status") if isinstance(item, dict) else None for item in results]
        if any(status in ("skipped", "pending", "todo") for status in statuses):
            stats["skipped"] += 1
        elif test.get("expectedStatus") != "passed" or any(
            status in ("failed", "timedOut", "interrupted") for status in statuses
        ):
            stats["failed"] += 1
        elif all(status == "passed" for status in statuses) and all(
            not item.get("error") and not item.get("errors") for item in results
        ) and test.get("status") == "expected":
            stats["passed"] += 1
        else:
            stats["incomplete"] += 1

    visit(report["suites"])
    complete = bool(
        stats["tests"] > 0
        and stats["probe_tests"] > 0
        and stats["passed"] == stats["tests"]
        and not stats["failed"]
        and not stats["skipped"]
        and not stats["incomplete"]
        and report.get("errors") == []
    )
    return complete, stats


def temporary_test_evidence_ref(
    task_id: str,
    changeset_id: str,
    test_name: str,
    source_sha256: str,
) -> str:
    return (
        f"myagent://verification/{task_id}/{changeset_id}/"
        f"temporary-test/{test_name}?sha256={source_sha256}"
    )


def temporary_probe_has_nonliteral_assertion(
    source: str, *, language: str = "python"
) -> bool:
    """Exclude literal-only probes; source inspection still needs an independent reviewer."""
    if language == "javascript":
        return _javascript_probe_has_nonliteral_assertion(source)
    if language != "python":
        return False
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or not node.name.startswith("test_"):
            continue
        runtime_names: set[str] = set()
        assignments = [
            item
            for item in ast.walk(node)
            if isinstance(item, (ast.Assign, ast.AnnAssign, ast.NamedExpr))
        ]
        for _pass in range(len(assignments) + 1):
            changed = False
            for assignment in assignments:
                value = assignment.value
                if not _expression_uses_runtime_value(value, runtime_names):
                    continue
                targets = (
                    assignment.targets
                    if isinstance(assignment, ast.Assign)
                    else (assignment.target,)
                )
                for target in targets:
                    if (
                        isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id == "self"
                    ):
                        name = f"self.{target.attr}"
                        if name not in runtime_names:
                            runtime_names.add(name)
                            changed = True
                    for candidate in ast.walk(target):
                        if (
                            isinstance(candidate, ast.Name)
                            and candidate.id != "self"
                            and candidate.id not in runtime_names
                        ):
                            runtime_names.add(candidate.id)
                            changed = True
            if not changed:
                break
        for descendant in ast.walk(node):
            if isinstance(descendant, ast.Assert):
                expressions = (descendant.test,)
            elif (
                isinstance(descendant, ast.Call)
                and isinstance(descendant.func, ast.Attribute)
                and isinstance(descendant.func.value, ast.Name)
                and descendant.func.value.id == "self"
                and descendant.func.attr.startswith("assert")
            ):
                expressions = _unittest_assertion_values(descendant)
            else:
                continue
            if any(_expression_uses_runtime_value(item, runtime_names) for item in expressions):
                return True
    return False


_UNITTEST_ASSERTION_PARAMETERS = {
    "assertTrue": ("expr",), "assertFalse": ("expr",),
    "assertIsNone": ("obj",), "assertIsNotNone": ("obj",),
    **{
        name: ("first", "second") for name in (
            "assertEqual", "assertNotEqual", "assertAlmostEqual", "assertNotAlmostEqual",
            "assertGreater", "assertGreaterEqual", "assertLess", "assertLessEqual",
            "assertCountEqual",
        )
    },
    "assertIs": ("expr1", "expr2"), "assertIsNot": ("expr1", "expr2"),
    "assertIn": ("member", "container"), "assertNotIn": ("member", "container"),
    "assertIsInstance": ("obj", "cls"), "assertNotIsInstance": ("obj", "cls"),
    "assertRegex": ("text", "expected_regex"),
    "assertNotRegex": ("text", "unexpected_regex"),
    "assertListEqual": ("list1", "list2"), "assertTupleEqual": ("tuple1", "tuple2"),
    "assertSetEqual": ("set1", "set2"), "assertDictEqual": ("d1", "d2"),
    "assertSequenceEqual": ("seq1", "seq2"),
    "assertMultiLineEqual": ("first", "second"),
}


def _unittest_assertion_values(call: ast.Call) -> tuple[ast.AST, ...]:
    """Keep assertion operands, excluding messages and comparison options."""
    assert isinstance(call.func, ast.Attribute)
    parameters = _UNITTEST_ASSERTION_PARAMETERS.get(call.func.attr, ())
    return tuple(call.args[:len(parameters)]) + tuple(
        keyword.value for keyword in call.keywords if keyword.arg in parameters
    )


def _javascript_probe_has_nonliteral_assertion(source: str) -> bool:
    """Conservatively require a runtime value to reach a JS assertion.

    A familiar assertion must use an observed response or an observation call.
    Comments, strings, bare response-like names and assertion messages cannot
    substitute for that value. The independent reviewer must still assess
    whether the probe actually tests the user path.
    """

    source = _mask_javascript_non_code(source)
    if not re.search(r"\b(?:test|it|describe)\s*\(", source):
        return False
    observation_call = (
        r"\b(?:fetch|request|page|browser|context|response|client)"
        r"\s*(?:\.\s*[A-Za-z_$][\w$]*\s*)*\("
    )
    runtime_names = set(
        re.findall(
            r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:await\s+)?"
            + observation_call,
            source,
        )
    )
    assertion_pattern = re.compile(
        r"(?P<expect>\bexpect)\s*\(|"
        r"\b(?:assert|t)\s*\.\s*"
        r"(?P<assert>strictEqual|deepStrictEqual|equal|ok)\s*\(",
    )
    for match in assertion_pattern.finditer(source):
        operand_count = 1 if match.group("expect") or match.group("assert") == "ok" else 2
        for expression in _javascript_assertion_values(source, match.end() - 1, operand_count):
            if any(re.search(rf"\b{re.escape(name)}\b", expression) for name in runtime_names):
                return True
            if re.search(observation_call, expression):
                return True
    return False


def _javascript_assertion_values(source: str, opening: int, count: int) -> tuple[str, ...]:
    """Extract assertion operands from masked code without consuming its message."""
    matching = {"(": ")", "[": "]", "{": "}"}
    stack: list[str] = []
    operands: list[str] = []
    start = opening + 1
    for cursor in range(start, len(source)):
        character = source[cursor]
        if character in matching:
            stack.append(matching[character])
        elif character in matching.values():
            if not stack:
                if character != ")":
                    return ()
                operands.append(source[start:cursor].strip())
                return tuple(operands[:count])
            if stack.pop() != character:
                return ()
        elif character == "," and not stack:
            operands.append(source[start:cursor].strip())
            if len(operands) >= count:
                return tuple(operands)
            start = cursor + 1
    return ()


def _expression_uses_runtime_value(node: ast.AST, runtime_names: set[str]) -> bool:
    for value in ast.walk(node):
        if isinstance(value, ast.Call) and _call_uses_runtime_value(value, runtime_names):
            return True
        if isinstance(value, ast.Name) and value.id in runtime_names:
            return True
        if (
            isinstance(value, ast.Attribute)
            and isinstance(value.value, ast.Name)
            and value.value.id == "self"
            and f"self.{value.attr}" in runtime_names
        ):
            return True
    return False


_PURE_LITERAL_CALLS = frozenset(
    {
        "abs", "bool", "dict", "float", "int", "len", "list", "max",
        "min", "repr", "set", "sorted", "str", "sum", "tuple",
    }
)


def _call_uses_runtime_value(call: ast.Call, runtime_names: set[str]) -> bool:
    """Accept calls as runtime evidence only when they are not pure literals.

    A bare domain call such as ``read_status()`` is a reasonable runtime
    observation.  Conversely, ``len([1, 2])`` or ``str(1)`` is only a
    deterministic constant calculation and must not authorize a cross-layer
    acceptance claim.  Calls receiving a previously observed variable or
    runtime object remain valid evidence.
    """
    if (
        isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "self"
        and call.func.attr.startswith("assert")
    ):
        return False
    if isinstance(call.func, ast.Name) and call.func.id in _PURE_LITERAL_CALLS:
        return any(
            _expression_uses_runtime_value(argument, runtime_names)
            for argument in (*call.args, *(item.value for item in call.keywords))
        )
    receiver = call.func.value if isinstance(call.func, ast.Attribute) else None
    arguments = (*call.args, *(item.value for item in call.keywords))
    if (
        receiver is not None
        and _literal_expression(receiver)
        and all(_literal_expression(argument) for argument in arguments)
    ):
        return False
    if isinstance(receiver, ast.Name) and receiver.id in runtime_names:
        return True
    if (
        isinstance(receiver, ast.Attribute)
        and isinstance(receiver.value, ast.Name)
        and receiver.value.id == "self"
        and f"self.{receiver.attr}" in runtime_names
    ):
        return True
    if any(
        _expression_uses_runtime_value(argument, runtime_names)
        for argument in arguments
    ):
        return True
    return True


def _literal_expression(node: ast.AST) -> bool:
    try:
        ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False
    return True


def _temporary_test_covers_runtime_scenario(
    scenario: dict[str, Any], temporary_test: TemporaryVerificationTest
) -> bool:
    verification_target = str(scenario.get("verification_target", "")).strip()
    if verification_target:
        return verification_target in temporary_test.targets
    exact_targets = {
        str(scenario.get("route", "")).strip(),
        str(scenario.get("scenario", "")).strip(),
    }
    exact_targets.discard("")
    return bool(exact_targets.intersection(temporary_test.covers))


def _record_temporary_runtime_evidence(
    scenario: dict[str, Any],
    *,
    task_id: str,
    changeset_id: str,
    temporary_test: TemporaryVerificationTest,
) -> None:
    kind = str(scenario.get("kind", "")).strip().casefold()
    if kind not in {"cross_layer_execution", "behavioral_readback"}:
        return
    if not _temporary_test_covers_runtime_scenario(scenario, temporary_test):
        return
    digest = _source_digest(temporary_test.source)
    scenario["runtime_verified"] = True
    scenario["temporary_test_name"] = temporary_test.name
    scenario["temporary_test_sha256"] = digest
    scenario["verification_task_id"] = task_id
    scenario["verification_changeset_id"] = changeset_id
    scenario["temporary_test_manifest"] = {
        "protocol": TEMPORARY_VERIFICATION_PROTOCOL,
        "name": temporary_test.name,
        "language": temporary_test.language,
        "kind": temporary_test.kind,
        "source_sha256": digest,
        "covers": list(temporary_test.covers),
        "targets": list(temporary_test.targets),
    }
    scenario["evidence_ref"] = temporary_test_evidence_ref(
        task_id,
        changeset_id,
        temporary_test.name,
        digest,
    )


def _integrity_result(before: tuple[str, str], after: tuple[str, str]) -> CheckResult:
    if before[0] == after[0]:
        return CheckResult("workspace-integrity", True, "Verification did not mutate the Git workspace")
    output = "Workspace changed while verification commands ran.\nBefore:\n" + before[1]
    output += "\nAfter:\n" + after[1]
    return CheckResult("workspace-integrity", False, output[:100_000], exit_code=1)

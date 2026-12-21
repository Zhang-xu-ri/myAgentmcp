from __future__ import annotations

import hashlib
import json
import re
import os
import re
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence
from uuid import uuid4

from myagent.benchmark import (
    CODING_ADAPTER_PROTOCOL,
    EXTERNAL_REPAIR_CYCLE_METHOD,
    EXTERNAL_RUNNER_PROTOCOL,
)
from myagent.errors import ConfigError
from myagent.processes import resolve_executable, sanitized_environment


REPAIR_CYCLE_METHOD = EXTERNAL_REPAIR_CYCLE_METHOD
UNDERSTANDING_ADAPTER_PROTOCOL = "myagent-understanding-adapter-v2"
CLEAN_NATIVE_PROFILE = "clean-native-v1"
UNDERSTANDING_BATCH_PROTOCOL = "myagent-understanding-capture-batch-v1"
_EDIT_TOOLS = {"edit", "multiedit", "notebookedit", "write"}
_SHELL_TOOLS = {"bash", "shell", "shellcommand", "terminal"}
_VERIFICATION_PATTERN = re.compile(
    r"(?:^|[\\/\s;&|])(?:"
    r"pytest|unittest|jest|vitest|mocha|ava|playwright|cypress|"
    r"npm\s+(?:run\s+)?(?:test|build|lint)(?::[\w.-]+)?|"
    r"pnpm\s+(?:run\s+)?(?:test|build|lint)(?::[\w.-]+)?|"
    r"yarn\s+(?:run\s+)?(?:test|build|lint)(?::[\w.-]+)?|"
    r"bun\s+(?:test|run\s+(?:test|build|lint)(?::[\w.-]+)?)|"
    r"cargo\s+(?:test|check|clippy)|go\s+(?:test|vet)|"
    r"mvn(?:w)?\s+(?:test|verify)|gradlew?(?:\.bat)?\s+(?:test|check|build)|"
    r"dotnet\s+(?:test|build)|tsc|eslint|ruff|mypy|pyright|"
    r"tox|nox|ctest|make\s+(?:test|check|lint)|"
    r"(?:uv|poetry)\s+run\s+(?:pytest|python\s+-m\s+(?:pytest|unittest))|"
    r"python(?:\.exe)?\s+-m\s+(?:pytest|unittest|compileall)|"
    r"py\s+-\d+(?:\.\d+)?\s+-m\s+(?:pytest|unittest|compileall)"
    r")(?:\s|$)",
    re.IGNORECASE,
)
_MUTATING_COMMAND_PATTERN = re.compile(
    r"(?:^|[\s;&|])(?:"
    r"rm|del|erase|rmdir|move|copy|ren|mv|cp|touch|mkdir|"
    r"git\s+(?:checkout|reset|clean|apply|commit|merge|rebase)|"
    r"(?:npm|pnpm|yarn|bun|pip|uv|poetry|cargo)\s+(?:install|add|remove|uninstall)|"
    r"(?:set-content|out-file|remove-item|new-item)"
    r")(?:[\s;&|]|$)|(?:>>?|\s2>)",
    re.IGNORECASE,
)


def benchmark_adapter_status(
    system: str,
    *,
    executable: str | None = None,
    excluded_root: str | Path | None = None,
) -> dict[str, Any]:
    normalized_system = system.strip().lower()
    if normalized_system not in {"codex", "claude-code"}:
        raise ConfigError("Benchmark adapter system must be codex or claude-code")
    executable_name = executable or ("codex" if normalized_system == "codex" else "claude")
    exclusions = (Path(excluded_root).resolve(),) if excluded_root is not None else ()
    resolved = resolve_executable(executable_name, excluded_roots=exclusions)
    version_root = Path(resolved).resolve().parent if resolved else Path.cwd()
    authentication = (
        _authentication_status(normalized_system, resolved, version_root)
        if resolved
        else {
            "checked": False,
            "ready": False,
            "method": None,
            "exit_code": None,
            "reason": "executable unavailable",
        }
    )
    return {
        "system": normalized_system,
        "ready": resolved is not None and authentication["ready"],
        "executable": resolved,
        "version": _executable_version(resolved, version_root) if resolved else None,
        "authentication": authentication,
        "result_protocol": EXTERNAL_RUNNER_PROTOCOL,
        "repair_cycle_method": REPAIR_CYCLE_METHOD,
        "profile": CLEAN_NATIVE_PROFILE,
        "notes": [
            "Doctor checks executable discovery, version, and local CLI authentication; it does not invoke a model.",
            "Benchmark runs may require --allow-runner-credentials on the parent benchmark command.",
        ],
        "runner_args": [
            "benchmark-adapter",
            normalized_system,
            "--workspace",
            "{workspace}",
            "--prompt",
            "{prompt}",
            "--result",
            "{result}",
            "--transcript",
            "{transcript}",
            "--model",
            "<exact-model-id>",
        ],
    }


def _authentication_status(
    system: str,
    executable: str | None,
    cwd: Path,
) -> dict[str, Any]:
    """Check native CLI authentication without starting an agent/model run."""

    if not executable:
        return {
            "checked": False,
            "ready": False,
            "method": None,
            "exit_code": None,
            "reason": "executable unavailable",
        }
    if system == "codex":
        command = (executable, "login", "status")
        method = "codex login status"
    elif system == "claude-code":
        command = (executable, "auth", "status", "--json")
        method = "claude auth status --json"
    else:
        raise ConfigError(f"Unsupported native adapter authentication system: {system}")
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            env=sanitized_environment(strip_sensitive=False),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "checked": True,
            "ready": False,
            "method": method,
            "exit_code": None,
            "reason": type(exc).__name__,
        }
    output = completed.stdout.decode("utf-8", errors="replace")
    if system == "codex":
        ready = completed.returncode == 0
    else:
        try:
            payload = json.loads(output)
        except json.JSONDecodeError:
            payload = None
        ready = completed.returncode == 0 and isinstance(payload, dict) and payload.get("loggedIn") is True
    return {
        "checked": True,
        "ready": ready,
        "method": method,
        "exit_code": completed.returncode,
        "reason": None if ready else "authentication unavailable",
    }


def run_benchmark_adapter(
    system: str,
    *,
    workspace: str | Path,
    prompt: str,
    result_path: str | Path,
    model: str,
    executable: str | None = None,
    transcript_path: str | Path | None = None,
    timeout_seconds: int = 1800,
    permission_mode: str = "acceptEdits",
) -> dict[str, Any]:
    normalized_system = system.strip().lower()
    if normalized_system not in {"codex", "claude-code"}:
        raise ConfigError("Benchmark adapter system must be codex or claude-code")
    root = Path(workspace).resolve()
    if not root.is_dir():
        raise ConfigError(f"Benchmark adapter workspace does not exist: {root}")
    prompt = prompt.strip()
    model = model.strip()
    if not prompt or not model:
        raise ConfigError("Benchmark adapter requires non-empty prompt and model values")
    output_path = Path(result_path).resolve()
    transcript = (
        Path(transcript_path).resolve()
        if transcript_path is not None
        else output_path.with_name(f"{output_path.stem}.{normalized_system}.jsonl")
    )
    _require_outside_workspace(output_path, root, "result")
    _require_outside_workspace(transcript, root, "transcript")
    if transcript == output_path:
        raise ConfigError("Benchmark adapter result and transcript paths must differ")
    base_ref = _workspace_git_snapshot(root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    transcript.parent.mkdir(parents=True, exist_ok=True)
    stderr_path = transcript.with_suffix(transcript.suffix + ".stderr.log")
    executable_name = executable or ("codex" if normalized_system == "codex" else "claude")
    resolved = resolve_executable(executable_name, excluded_roots=(root,))
    if resolved is None:
        raise ConfigError(
            f"{normalized_system} benchmark adapter cannot find executable: {executable_name}"
        )
    command = _adapter_command(
        normalized_system,
        resolved,
        root,
        prompt,
        model,
        permission_mode,
    )
    cli_version = _executable_version(resolved, root)
    started = time.monotonic()
    return_code, timed_out = _run_adapter_process(
        command,
        root,
        transcript,
        stderr_path,
        timeout_seconds=max(1, timeout_seconds),
    )
    duration = time.monotonic() - started
    events, invalid_lines = load_json_events(transcript)
    usage, usage_source = extract_usage(events, normalized_system)
    model_calls, model_call_source = extract_model_calls(events, normalized_system)
    repair_cycles, repair_evidence = count_repair_cycles(events)
    evidence_complete = return_code == 0 and not timed_out and bool(events) and invalid_lines == 0
    payload: dict[str, Any] = {
        "protocol": EXTERNAL_RUNNER_PROTOCOL,
        "system": normalized_system,
        "model": model,
        "base_ref": base_ref,
        "state": "complete" if evidence_complete else "blocked",
        "repair_cycles": repair_cycles,
        "model_calls": model_calls,
        "prompt_tokens": usage[0],
        "completion_tokens": usage[1],
        "failure_classification": (
            None if evidence_complete else "environment_failure"
        ),
        "adapter_evidence": {
            "protocol": CODING_ADAPTER_PROTOCOL,
            "profile": CLEAN_NATIVE_PROFILE,
            "adapter": f"myagent-{normalized_system}",
            "cli_version": cli_version,
            "command": _redacted_command(command, prompt),
            "read_only": False,
            "base_ref": base_ref,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "duration_seconds": duration,
            "exit_code": return_code,
            "timed_out": timed_out,
            "event_count": len(events),
            "invalid_json_lines": invalid_lines,
            "transcript": _relative_or_absolute(transcript, output_path.parent),
            "transcript_sha256": _file_digest(transcript),
            "repair_cycle_method": REPAIR_CYCLE_METHOD,
            "repair_cycles": repair_evidence,
            "usage_source": usage_source,
            "model_call_source": model_call_source,
            "stderr_tail": _text_tail(stderr_path, 4000),
        },
    }
    _write_json(payload, output_path)
    return payload


def run_understanding_benchmark_adapter(
    system: str,
    *,
    workspace: str | Path,
    task: str,
    query: str,
    result_path: str | Path,
    model: str,
    executable: str | None = None,
    transcript_path: str | Path | None = None,
    timeout_seconds: int = 1800,
) -> dict[str, Any]:
    """Run a native product in read-only mode and preserve its raw evidence."""

    normalized_system = system.strip().lower()
    if normalized_system not in {"codex", "claude-code"}:
        raise ConfigError("Understanding adapter system must be codex or claude-code")
    root = Path(workspace).resolve()
    if not root.is_dir():
        raise ConfigError(f"Understanding adapter workspace does not exist: {root}")
    task = task.strip()
    query = query.strip() or task
    model = model.strip()
    if not task or not model:
        raise ConfigError("Understanding adapter requires non-empty task and model values")
    output_path = Path(result_path).resolve()
    transcript = (
        Path(transcript_path).resolve()
        if transcript_path is not None
        else output_path.with_name(f"{output_path.stem}.{normalized_system}.jsonl")
    )
    _require_outside_workspace(output_path, root, "result")
    _require_outside_workspace(transcript, root, "transcript")
    base_ref = _workspace_git_snapshot(root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    transcript.parent.mkdir(parents=True, exist_ok=True)
    stderr_path = transcript.with_suffix(transcript.suffix + ".stderr.log")
    executable_name = executable or ("codex" if normalized_system == "codex" else "claude")
    resolved = resolve_executable(executable_name, excluded_roots=(root,))
    if resolved is None:
        raise ConfigError(
            f"{normalized_system} understanding adapter cannot find executable: {executable_name}"
        )
    prompt = _understanding_prompt(task, query, base_ref)
    command = _adapter_command(
        normalized_system,
        resolved,
        root,
        prompt,
        model,
        "plan",
        read_only=True,
    )
    cli_version = _executable_version(resolved, root)
    started = time.monotonic()
    return_code, timed_out = _run_adapter_process(
        command,
        root,
        transcript,
        stderr_path,
        timeout_seconds=max(1, timeout_seconds),
    )
    duration = time.monotonic() - started
    # The native process is explicitly launched in read-only/plan mode, but the
    # CLI and any child process remain outside our control. Re-check the
    # repository after it exits so a write, ignored file, or HEAD move cannot be
    # accepted merely because the transcript looks valid.
    try:
        post_base_ref = _workspace_git_snapshot(root)
    except ConfigError as exc:
        raise ConfigError(
            f"{normalized_system} understanding adapter violated the read-only "
            f"workspace contract: {exc}"
        ) from exc
    if post_base_ref != base_ref:
        raise ConfigError(
            f"{normalized_system} understanding adapter changed the workspace "
            f"HEAD from {base_ref} to {post_base_ref}"
        )
    events, invalid_lines = load_json_events(transcript)
    if return_code != 0 or timed_out or not events or invalid_lines != 0:
        raise ConfigError(
            f"{normalized_system} understanding adapter failed with exit code "
            f"{return_code} (invalid_json_lines={invalid_lines}); inspect {stderr_path}"
        )
    artifact = extract_understanding_artifact(events, normalized_system)
    tool_trace = extract_tool_trace(events)
    usage, usage_source = extract_usage(events, normalized_system)
    model_calls, model_call_source = extract_model_calls(events, normalized_system)
    payload = {
        "protocol": UNDERSTANDING_ADAPTER_PROTOCOL,
        "system": normalized_system,
        "model": model,
        "base_ref": base_ref,
        "understanding": artifact,
        "adapter_evidence": {
            "profile": CLEAN_NATIVE_PROFILE,
            "adapter": f"myagent-{normalized_system}-understanding",
            "cli_version": cli_version,
            "command": _redacted_command(command, prompt),
            "read_only": True,
            "post_base_ref": post_base_ref,
            "workspace_unchanged": True,
            "duration_seconds": duration,
            "exit_code": return_code,
            "timed_out": timed_out,
            "event_count": len(events),
            "invalid_json_lines": invalid_lines,
            "transcript": _relative_or_absolute(transcript, output_path.parent),
            "transcript_sha256": _file_digest(transcript),
            "stderr_tail": _text_tail(stderr_path, 4000),
            "model_calls": model_calls,
            "model_call_source": model_call_source,
            "prompt_tokens": usage[0],
            "completion_tokens": usage[1],
            "usage_source": usage_source,
            "tool_trace": tool_trace,
            "tool_trace_protocol": "native-tool-trace-v1",
            "tool_trace_sha256": _canonical_sha256(tool_trace),
        },
    }
    _write_json(payload, output_path)
    return payload


def capture_understanding_artifact_batch(
    system: str,
    *,
    corpus_path: str | Path,
    output_directory: str | Path,
    model: str,
    executable: str | None = None,
    timeout_seconds: int = 1800,
    require_release_ready: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Capture native read-only artifacts for every audited corpus case."""

    from myagent.benchmark_corpus import load_understanding_capture_cases

    normalized_system = system.strip().lower()
    if normalized_system not in {"codex", "claude-code"}:
        raise ConfigError("Understanding batch system must be codex or claude-code")
    model = model.strip()
    if not model:
        raise ConfigError("Understanding artifact batch requires a non-empty model")
    corpus = load_understanding_capture_cases(
        corpus_path, require_release_ready=require_release_ready
    )
    cases = corpus["cases"]
    if any(item["name"].casefold() == "batch-status" for item in cases):
        raise ConfigError("Understanding corpus case name 'batch-status' is reserved")
    output_root = Path(output_directory).resolve()
    if output_root.exists() and not resume:
        raise ConfigError(
            f"Understanding artifact output directory already exists: {output_root}"
        )
    if resume and not output_root.is_dir():
        raise ConfigError(
            f"Understanding artifact resume directory does not exist: {output_root}"
        )
    repositories = tuple(Path(item["repository"]).resolve() for item in cases)
    executable_name = executable or ("codex" if normalized_system == "codex" else "claude")
    resolved = resolve_executable(executable_name, excluded_roots=repositories)
    if resolved is None:
        raise ConfigError(
            f"{normalized_system} understanding adapter cannot find executable: {executable_name}"
        )
    status_path = output_root / "batch-status.json"
    if resume:
        status = _load_understanding_batch_status(status_path)
        _validate_understanding_batch_identity(
            status,
            expected_system=normalized_system,
            expected_model=model,
            expected_corpus_sha256=corpus["corpus_sha256"],
            expected_cases=[item["name"] for item in cases],
        )
        if status.get("status") != "partial":
            raise ConfigError(
                "Understanding artifact resume requires batch status partial; "
                f"found {status.get('status')!r}"
            )
        if any(
            not isinstance(item, dict)
            or item.get("status") not in {"pending", "failed", "completed"}
            for item in status["cases"].values()
        ):
            raise ConfigError("Understanding artifact batch contains invalid case status")
        expected_refs = {item["name"]: item["base_ref"] for item in cases}
        if any(
            status["cases"][name].get("base_ref") != expected_refs[name]
            for name in expected_refs
        ):
            raise ConfigError("Understanding artifact batch case baseline does not match corpus")
        completed_names = {
            name
            for name, item in status["cases"].items()
            if isinstance(item, dict) and item.get("status") == "completed"
        }
        if status.get("completed") != len(completed_names):
            raise ConfigError("Understanding artifact batch completed count is inconsistent")
        for name in completed_names:
            _validate_completed_understanding_batch_case(
                output_root, normalized_system, name, status["cases"][name]
            )
    else:
        completed_names = set()
        status = {}
    pending = [item for item in cases if item["name"] not in completed_names]
    if not pending:
        raise ConfigError("Understanding artifact batch has no incomplete cases to resume")
    repository_by_name = {
        item["name"]: repository for item, repository in zip(cases, repositories)
    }
    for item in pending:
        repository = repository_by_name[item["name"]]
        result_path = output_root / f"{item['name']}.json"
        transcript_path = output_root / f"{item['name']}.{normalized_system}.jsonl"
        _require_outside_workspace(result_path, repository, "result")
        _require_outside_workspace(transcript_path, repository, "transcript")
        actual_ref = _workspace_git_snapshot(repository)
        if actual_ref != item["base_ref"]:
            raise ConfigError(
                f"Understanding case {item['name']!r} expects {item['base_ref']} "
                f"but workspace HEAD is {actual_ref}"
            )

    if resume:
        status["status"] = "running"
        status["finished_at"] = None
        status["error"] = None
        status["resume_attempts"] = int(status.get("resume_attempts", 0)) + 1
        status["resumed_at"] = datetime.now(timezone.utc).isoformat()
        status["executable"] = resolved
        status["cli_version"] = _executable_version(resolved, output_root.parent)
        for item in pending:
            status["cases"][item["name"]] = {
                "status": "pending",
                "base_ref": item["base_ref"],
            }
        status["completed"] = len(completed_names)
    else:
        output_root.mkdir(parents=True)
        status = {
            "protocol": UNDERSTANDING_BATCH_PROTOCOL,
            "batch_id": uuid4().hex,
            "status": "running",
            "system": normalized_system,
            "model": model,
            "corpus": corpus["corpus"],
            "corpus_sha256": corpus["corpus_sha256"],
            "release_ready": corpus["release_ready"],
            "executable": resolved,
            "cli_version": _executable_version(resolved, output_root.parent),
            "started_at": datetime.now(timezone.utc).isoformat(),
            "finished_at": None,
            "resume_attempts": 0,
            "cases": {
                item["name"]: {"status": "pending", "base_ref": item["base_ref"]}
                for item in cases
            },
            "completed": 0,
            "error": None,
        }
    _write_json(status, status_path)
    current_name = ""
    try:
        for item in pending:
            current_name = item["name"]
            result_path = output_root / f"{current_name}.json"
            transcript_path = output_root / f"{current_name}.{normalized_system}.jsonl"
            payload = run_understanding_benchmark_adapter(
                normalized_system,
                workspace=item["repository"],
                task=item["task"],
                query=item["query"],
                result_path=result_path,
                model=model,
                executable=resolved,
                transcript_path=transcript_path,
                timeout_seconds=timeout_seconds,
            )
            if payload.get("base_ref") != item["base_ref"]:
                raise ConfigError(
                    f"Understanding artifact baseline changed during capture: {current_name}"
                )
            status["cases"][current_name] = {
                "status": "completed",
                "base_ref": item["base_ref"],
                "artifact": str(result_path),
                "artifact_sha256": _file_digest(result_path),
                "transcript": str(transcript_path),
                "transcript_sha256": _file_digest(transcript_path),
            }
            status["completed"] += 1
            _write_json(status, status_path)
    except (Exception, KeyboardInterrupt) as exc:
        error = str(exc).strip() or type(exc).__name__
        if current_name:
            status["cases"][current_name] = {
                "status": "failed",
                "base_ref": status["cases"][current_name].get("base_ref"),
                "error": error,
            }
        status["status"] = "partial"
        status["finished_at"] = datetime.now(timezone.utc).isoformat()
        status["error"] = error
        _write_json(status, status_path)
        raise
    status["status"] = "complete"
    status["finished_at"] = datetime.now(timezone.utc).isoformat()
    _write_json(status, status_path)
    return {
        "status": str(status_path),
        "system": normalized_system,
        "model": model,
        "cases": len(cases),
        "completed": status["completed"],
        "output_directory": str(output_root),
    }


def _load_understanding_batch_status(status_path: Path) -> dict[str, Any]:
    try:
        status = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load understanding batch status {status_path}: {exc}") from exc
    if not isinstance(status, dict) or status.get("protocol") != UNDERSTANDING_BATCH_PROTOCOL:
        raise ConfigError("Understanding artifact batch status has an invalid protocol")
    return status


def _validate_understanding_batch_identity(
    status: dict[str, Any],
    *,
    expected_system: str,
    expected_model: str,
    expected_corpus_sha256: str,
    expected_cases: Sequence[str],
) -> tuple[str, list[str]]:
    system = str(expected_system).strip().lower()
    model = str(expected_model).strip()
    if str(status.get("system", "")).strip().lower() != system:
        raise ConfigError("Understanding artifact batch system does not match suite export")
    if str(status.get("model", "")).strip() != model:
        raise ConfigError("Understanding artifact batch model does not match suite export")
    if status.get("corpus_sha256") != expected_corpus_sha256:
        raise ConfigError("Understanding artifact batch corpus digest does not match suite export")
    cases = status.get("cases")
    if not str(status.get("batch_id", "")).strip():
        raise ConfigError("Understanding artifact batch is missing batch_id")
    expected = list(expected_cases)
    if not isinstance(cases, dict) or set(cases) != set(expected):
        raise ConfigError("Understanding artifact batch case set does not match suite export")
    return system, expected


def _validate_completed_understanding_batch_case(
    root: Path, system: str, name: str, item: Any
) -> None:
    if not isinstance(item, dict) or item.get("status") != "completed":
        raise ConfigError(f"Understanding artifact batch case is not complete: {name}")
    artifact = root / f"{name}.json"
    transcript = root / f"{name}.{system}.jsonl"
    if Path(str(item.get("artifact", ""))).resolve() != artifact:
        raise ConfigError(f"Understanding batch artifact path does not match: {name}")
    if Path(str(item.get("transcript", ""))).resolve() != transcript:
        raise ConfigError(f"Understanding batch transcript path does not match: {name}")
    if item.get("artifact_sha256") != _file_digest(artifact):
        raise ConfigError(f"Understanding batch artifact digest does not match: {name}")
    if item.get("transcript_sha256") != _file_digest(transcript):
        raise ConfigError(f"Understanding batch transcript digest does not match: {name}")


def audit_understanding_artifact_batch(
    directory: str | Path,
    *,
    expected_system: str,
    expected_model: str,
    expected_corpus_sha256: str,
    expected_cases: Sequence[str],
) -> dict[str, Any]:
    """Bind a completed native capture batch to suite export inputs."""

    root = Path(directory).resolve()
    status_path = root / "batch-status.json"
    status = _load_understanding_batch_status(status_path)
    if status.get("status") != "complete":
        raise ConfigError(
            f"Understanding artifact batch is not complete: {status.get('status')!r}"
        )
    system, expected = _validate_understanding_batch_identity(
        status,
        expected_system=expected_system,
        expected_model=expected_model,
        expected_corpus_sha256=expected_corpus_sha256,
        expected_cases=expected_cases,
    )
    if status.get("completed") != len(expected):
        raise ConfigError("Understanding artifact batch completed count is inconsistent")
    for name in expected:
        _validate_completed_understanding_batch_case(
            root, system, name, status["cases"][name]
        )
    return {
        "status": "complete",
        "system": system,
        "model": str(status["model"]).strip(),
        "cases": len(expected),
        "batch_id": status.get("batch_id"),
        "status_path": str(status_path),
    }


def _adapter_command(
    system: str,
    executable: str,
    workspace: Path,
    prompt: str,
    model: str,
    permission_mode: str,
    *,
    read_only: bool = False,
) -> tuple[str, ...]:
    if system == "codex":
        return (
            executable,
            "-a",
            "never",
            "exec",
            "--json",
            "--ephemeral",
            "--ignore-user-config",
            "--color",
            "never",
            "--sandbox",
            "read-only" if read_only else "workspace-write",
            "--cd",
            str(workspace),
            "--model",
            model,
            prompt,
        )
    if permission_mode not in {
        "acceptEdits",
        "auto",
        "default",
        "dontAsk",
        "plan",
    }:
        raise ConfigError("Unsupported Claude Code permission mode")
    return (
        executable,
        "-p",
        "--output-format",
        "stream-json",
        "--verbose",
        "--no-session-persistence",
        "--bare",
        "--safe-mode",
        "--model",
        model,
        "--permission-mode",
        "plan" if read_only else permission_mode,
        prompt,
    )


def _run_adapter_process(
    command: Sequence[str],
    cwd: Path,
    transcript_path: Path,
    stderr_path: Path,
    *,
    timeout_seconds: int,
) -> tuple[int | None, bool]:
    popen_kwargs: dict[str, object] = {}
    if os.name == "nt":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True
    with transcript_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        try:
            process = subprocess.Popen(
                command,
                cwd=cwd,
                # Keep the user's credentials available for an explicitly invoked
                # native CLI, but strip process-control variables that can redirect
                # Git/Python/Node resolution or inject unrelated configuration.
                env=sanitized_environment(strip_sensitive=False),
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                **popen_kwargs,
            )
        except OSError as exc:
            raise ConfigError(f"Cannot start benchmark adapter process: {exc}") from exc
        try:
            return process.wait(timeout=timeout_seconds), False
        except subprocess.TimeoutExpired:
            _terminate_process(process)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            return process.returncode, True


def _terminate_process(process: subprocess.Popen[bytes]) -> None:
    if os.name == "nt":
        taskkill = resolve_executable("taskkill")
        if taskkill:
            subprocess.run(
                [taskkill, "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
            return
        process.kill()
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        return


def load_json_events(path: str | Path) -> tuple[list[dict[str, Any]], int]:
    events: list[dict[str, Any]] = []
    invalid = 0
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return events, invalid
    for line in lines:
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            invalid += 1
            continue
        if isinstance(value, dict):
            events.append(value)
        else:
            invalid += 1
    return events, invalid


def extract_understanding_artifact(
    events: Sequence[dict[str, Any]], system: str
) -> dict[str, Any]:
    """Extract the last structured understanding object from native JSONL."""

    candidates: list[str] = []
    normalized_system = system.strip().lower()
    for event in events:
        if _event_type(event) == "result":
            value = event.get("result")
            if isinstance(value, str) and value.strip():
                candidates.append(value)
        item = event.get("item")
        if isinstance(item, dict) and str(item.get("type", "")).lower() == "agent_message":
            for key in ("text", "content"):
                value = item.get(key)
                if isinstance(value, str) and value.strip():
                    candidates.append(value)
        message = event.get("message")
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                candidates.append(content)
            elif isinstance(content, list):
                text_parts = [
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict)
                    and str(part.get("type", "")).lower() == "text"
                    and str(part.get("text", "")).strip()
                ]
                if text_parts:
                    candidates.append("\n".join(text_parts))
    for candidate in reversed(candidates):
        try:
            value = _parse_json_object(candidate)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
        nested = value.get("understanding")
        artifact = nested if isinstance(nested, dict) else value
        if _looks_like_understanding_artifact(artifact):
            return dict(artifact)
    raise ConfigError("Native product transcript contains no structured Understanding Artifact")


def _parse_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if not stripped:
        raise ValueError("no JSON object")
    decoder = json.JSONDecoder()
    candidates: list[tuple[int, int, dict[str, Any]]] = []

    def collect(value_text: str, offset: int = 0) -> None:
        for match in re.finditer(r"\{", value_text):
            try:
                value, _end = decoder.raw_decode(value_text[match.start() :])
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            if not isinstance(value, dict):
                continue
            score = sum(
                weight
                for key, weight in {
                    "task": 12,
                    "symptom": 8,
                    "entry_points": 10,
                    "relationships": 12,
                    "execution_paths": 10,
                    "state_reads": 8,
                    "state_writes": 8,
                    "tests": 8,
                    "root_cause_hypotheses": 8,
                    "affected_components": 8,
                    "unresolved_endpoints": 4,
                    "resolved_event_boundaries": 4,
                    "resolved_state_boundaries": 4,
                }.items()
                if key in value
            )
            candidates.append((score, offset + match.start(), value))

    fenced = list(re.finditer(r"```(?:json)?\s*\n?(.*?)```", stripped, flags=re.IGNORECASE | re.DOTALL))
    for block in fenced:
        collect(block.group(1), block.start(1))
    collect(stripped)
    if not candidates:
        raise ValueError("no JSON object")
    _score, _position, value = max(candidates, key=lambda item: (item[0], -item[1]))
    return value


def _looks_like_understanding_artifact(value: dict[str, Any]) -> bool:
    return bool(
        set(value)
        & {
            "task",
            "symptom",
            "entry_points",
            "relationships",
            "execution_paths",
            "state_reads",
            "state_writes",
            "tests",
            "root_cause_hypotheses",
            "affected_components",
            "unresolved_endpoints",
            "resolved_event_boundaries",
            "resolved_state_boundaries",
        }
    )


def _understanding_prompt(task: str, query: str, base_ref: str) -> str:
    return (
        "Work read-only. Do not edit files. Investigate the repository deeply and return "
        "exactly one JSON object, without Markdown, describing the task-related program slice. "
        "Use these fields: task, symptom, entry_points, related_symbols, relationships, "
        "execution_paths, forward_execution_paths, upstream_callers, state_reads, state_writes, "
        "external_effects, implementations, async_paths, exception_paths, api_paths, database, "
        "cache, config, tests, root_cause_hypotheses, invariants, affected_components, "
        "supporting_components, unknowns, "
        "unresolved_endpoints, resolved_event_boundaries, resolved_state_boundaries, "
        "cross_layer_paths, behavioral_flows, and evidence. For cross_layer_paths return ordered "
        "relationship_chain arrays. For behavioral_flows return write_then_readback objects with "
        "shared_resource, action_effect, readback_effect, action_path, and observation_path. "
        "Relationship records must contain src_symbol, dst_symbol, and edge_type; "
        "symbol records should contain qualified_name and file_path when known. Do not invent "
        "relationships. affected_components lists files allowed to change; supporting_components "
        "lists read-only files that may be used as causal or boundary evidence and never grants "
        "write permission. Every claim must include an evidence entry naming the read-only "
        "tool/query or source path and line used to establish it; prose assurances are not evidence.\n"
        f"Pinned commit: {base_ref}\nTask: {task}\nInitial query: {query}"
    )


def _workspace_git_snapshot(root: Path) -> str:
    git = resolve_executable("git", excluded_roots=(root,))
    if git is None:
        raise ConfigError("Git is unavailable outside the benchmark workspace")
    environment = sanitized_environment(
        extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
    )
    status = subprocess.run(
        [git, "-C", str(root), "status", "--porcelain", "--untracked-files=all"],
        cwd=root,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30,
        check=False,
    )
    if status.returncode != 0:
        raise ConfigError(
            status.stderr.decode("utf-8", errors="replace").strip()
            or "Unable to inspect understanding benchmark workspace"
        )
    if status.stdout.strip():
        raise ConfigError("Understanding adapter requires a clean Git workspace")
    ignored = subprocess.run(
        [
            git,
            "-C",
            str(root),
            "ls-files",
            "--others",
            "--ignored",
            "--exclude-standard",
            "-z",
        ],
        cwd=root,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30,
        check=False,
    )
    if ignored.returncode != 0:
        raise ConfigError(
            ignored.stderr.decode("utf-8", errors="replace").strip()
            or "Unable to inspect ignored benchmark workspace files"
        )
    if ignored.stdout:
        raise ConfigError(
            "Understanding adapter requires a pristine worktree without ignored files"
        )
    commit = subprocess.run(
        [git, "-C", str(root), "rev-parse", "HEAD"],
        cwd=root,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30,
        check=False,
    )
    value = commit.stdout.decode("ascii", errors="ignore").strip().lower()
    if commit.returncode != 0 or not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ConfigError("Understanding adapter cannot resolve a full Git HEAD commit")
    return value


def _require_outside_workspace(path: Path, root: Path, label: str) -> None:
    try:
        path.relative_to(root)
    except ValueError:
        return
    raise ConfigError(f"Benchmark adapter {label} must be outside the benchmark workspace")


def _relative_or_absolute(path: Path, directory: Path) -> str:
    try:
        return os.path.relpath(path, directory)
    except ValueError:
        return str(path)


def extract_usage(
    events: Sequence[dict[str, Any]], system: str
) -> tuple[tuple[int, int], str]:
    candidates: list[tuple[int, int]] = []
    for event in events:
        event_type = _event_type(event)
        if event_type not in {"result", "turn.completed", "turn_completed"}:
            continue
        usage = _find_usage(event)
        if usage is not None:
            candidates.append(usage)
    if not candidates:
        for event in events:
            usage = _find_usage(event)
            if usage is not None:
                candidates.append(usage)
    if not candidates:
        return (0, 0), "unavailable"
    if system == "claude-code":
        return candidates[-1], "terminal-result-usage"
    return (
        sum(item[0] for item in candidates),
        sum(item[1] for item in candidates),
    ), "completed-turn-usage"


def extract_model_calls(
    events: Sequence[dict[str, Any]], system: str
) -> tuple[int, str]:
    if system == "claude-code":
        for event in reversed(events):
            turns = event.get("num_turns")
            if isinstance(turns, int) and not isinstance(turns, bool) and turns >= 0:
                return turns, "claude-result-num-turns"
    messages = sum(
        _event_type(event) in {"assistant", "agent_message"}
        or _codex_item_type(event) == "agent_message"
        for event in events
    )
    return int(messages), "estimated-assistant-message-events"


def count_repair_cycles(
    events: Sequence[dict[str, Any]],
) -> tuple[int, list[dict[str, Any]]]:
    seen_edit = False
    pending_failure: dict[str, Any] | None = None
    evidence: list[dict[str, Any]] = []
    shell_commands: dict[str, str] = {}
    for index, event in enumerate(events):
        edit, failures = _event_facts(event, shell_commands)
        if seen_edit and failures and pending_failure is None:
            pending_failure = {"event": index, "command": failures[0][:500]}
        if edit:
            if pending_failure is not None:
                evidence.append(
                    {
                        "failed_verification_event": pending_failure["event"],
                        "failed_command": pending_failure["command"],
                        "repair_edit_event": index,
                    }
                )
                pending_failure = None
            seen_edit = True
    return len(evidence), evidence


def _event_facts(
    event: dict[str, Any], shell_commands: dict[str, str]
) -> tuple[bool, list[str]]:
    edit = _codex_item_type(event) == "file_change"
    failures: list[str] = []
    item = event.get("item")
    if isinstance(item, dict) and str(item.get("type", "")).lower() == "command_execution":
        command = _command_text(item)
        exit_code = item.get("exit_code")
        status = str(item.get("status", "")).lower()
        if _is_verification_command(command) and (
            (isinstance(exit_code, int) and exit_code != 0)
            or status in {"failed", "error"}
        ):
            failures.append(command)
    for value in _walk(event):
        if not isinstance(value, dict):
            continue
        value_type = str(value.get("type", "")).lower()
        if value_type == "tool_use":
            name = str(value.get("name", "")).lower()
            tool_id = str(value.get("id", ""))
            if name in _EDIT_TOOLS:
                edit = True
            if name in _SHELL_TOOLS and tool_id:
                shell_commands[tool_id] = _command_text(value.get("input", {}))
        elif value_type == "tool_result":
            tool_id = str(value.get("tool_use_id", value.get("toolUseId", "")))
            command = shell_commands.get(tool_id, "")
            if command and _is_verification_command(command) and _tool_result_failed(value):
                failures.append(command)
    return edit, list(dict.fromkeys(failures))


def extract_tool_trace(events: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize native read-only tool activity for transcript replay."""
    trace: list[dict[str, Any]] = []
    pending_tools: set[str] = set()
    for index, event in enumerate(events):
        item = event.get("item")
        if isinstance(item, dict) and str(item.get("type", "")).lower() == "command_execution":
            command = _command_text(item)
            exit_code = item.get("exit_code")
            status = str(item.get("status", ""))
            trace.append({
                "event": index,
                "kind": "command",
                "command": command[:500],
                "exit_code": exit_code,
                "status": status[:80],
                "read_only_violation": _looks_mutating_command(command),
                "success": (
                    exit_code == 0 if isinstance(exit_code, int)
                    else status.lower() not in {"failed", "error"}
                ),
            })
        if _codex_item_type(event) == "file_change":
            trace.append({"event": index, "kind": "write_attempt", "read_only_violation": True})
        for value in _walk(event):
            if not isinstance(value, dict):
                continue
            value_type = str(value.get("type", "")).lower()
            if value_type == "tool_use":
                name = str(value.get("name", "")).strip().lower()
                tool_id = str(value.get("id", "")).strip()
                if not name:
                    continue
                raw_input = value.get("input", {})
                selected: dict[str, Any] = {}
                if isinstance(raw_input, dict):
                    for key in (
                        "query", "symbol", "direction", "path", "paths", "glob",
                        "purpose", "command", "cmd", "anchors",
                    ):
                        if key in raw_input:
                            raw = raw_input[key]
                            selected[key] = raw if isinstance(raw, (str, int, float, bool, list)) else str(raw)
                if isinstance(selected.get("command"), str):
                    selected["command"] = selected["command"][:500]
                trace.append({
                    "event": index,
                    "kind": "tool_call",
                    "name": name,
                    "id": tool_id,
                    "input": selected,
                })
                if tool_id:
                    pending_tools.add(tool_id)
            elif value_type == "tool_result":
                tool_id = str(value.get("tool_use_id", value.get("toolUseId", ""))).strip()
                if tool_id and tool_id in pending_tools:
                    trace.append({
                        "event": index,
                        "kind": "tool_result",
                        "id": tool_id,
                        "success": not _tool_result_failed(value),
                    })
                    pending_tools.discard(tool_id)
    return trace


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _looks_mutating_command(command: str) -> bool:
    """Conservatively flag common shell writes in a supposedly read-only run."""
    return bool(_MUTATING_COMMAND_PATTERN.search(str(command or "")))


def _tool_result_failed(value: dict[str, Any]) -> bool:
    if value.get("is_error") is True or value.get("isError") is True:
        return True
    content = value.get("content", "")
    text = json.dumps(content, ensure_ascii=False) if not isinstance(content, str) else content
    match = re.search(r"(?:exit[_ ]code|status)\D{0,8}(-?\d+)", text, re.IGNORECASE)
    return bool(match and int(match.group(1)) != 0)


def _is_verification_command(command: str) -> bool:
    return bool(command and _VERIFICATION_PATTERN.search(command))


def _command_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if not isinstance(value, dict):
        return ""
    command = value.get("command", value.get("cmd", ""))
    if isinstance(command, list):
        return " ".join(str(item) for item in command)
    return str(command)


def _event_type(event: dict[str, Any]) -> str:
    value = str(event.get("type", "")).lower()
    if value:
        return value
    payload = event.get("payload")
    return str(payload.get("type", "")).lower() if isinstance(payload, dict) else ""


def _codex_item_type(event: dict[str, Any]) -> str:
    item = event.get("item")
    if isinstance(item, dict):
        return str(item.get("type", "")).lower()
    payload = event.get("payload")
    if isinstance(payload, dict) and isinstance(payload.get("item"), dict):
        return str(payload["item"].get("type", "")).lower()
    return ""


def _find_usage(value: Any) -> tuple[int, int] | None:
    for item in _walk(value):
        if not isinstance(item, dict):
            continue
        prompt = _first_nonnegative_int(item, "prompt_tokens", "input_tokens")
        completion = _first_nonnegative_int(item, "completion_tokens", "output_tokens")
        if prompt is not None or completion is not None:
            return prompt or 0, completion or 0
    return None


def _first_nonnegative_int(value: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        item = value.get(key)
        if isinstance(item, int) and not isinstance(item, bool) and item >= 0:
            return item
    return None


def _walk(value: Any) -> Iterable[Any]:
    pending = [value]
    while pending:
        current = pending.pop()
        yield current
        if isinstance(current, dict):
            pending.extend(reversed(list(current.values())))
        elif isinstance(current, list):
            pending.extend(reversed(current))


def _executable_version(executable: str | None, cwd: Path) -> str:
    if not executable:
        return "unavailable"
    try:
        completed = subprocess.run(
            [executable, "--version"],
            cwd=cwd,
            env=sanitized_environment(strip_sensitive=False),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unavailable"
    return completed.stdout.decode("utf-8", errors="replace").strip()[:500] or "unavailable"


def _redacted_command(command: Sequence[str], prompt: str) -> list[str]:
    return ["<prompt>" if item == prompt else item for item in command]


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return ""
    return digest.hexdigest()


def _text_tail(path: Path, limit: int) -> str:
    try:
        data = path.read_bytes()
    except OSError:
        return ""
    return data[-limit:].decode("utf-8", errors="replace")


def _write_json(value: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary, path)

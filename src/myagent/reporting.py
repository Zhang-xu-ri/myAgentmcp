from __future__ import annotations

import json
import subprocess
from pathlib import Path

from myagent.config import AgentConfig
from myagent.processes import resolve_executable, sanitized_environment
from myagent.storage import TaskStore, ensure_safe_storage_path
from myagent.workspace import Workspace, decode_text


class BlockedReportWriter:
    def __init__(self, config: AgentConfig, store: TaskStore) -> None:
        self.config = config
        self.store = store

    def write(self, task_id: str, reason: str) -> Path:
        task = self.store.get_task(task_id)
        changes = self.store.applied_change_bundle(task_id)
        verifications = self.store.list_verifications(task_id)
        diff = self._git_diff()
        storage_root = self.store.database_path.parent
        report_directory = storage_root / "sessions" / task_id
        ensure_safe_storage_path(
            report_directory,
            self.config.project_root,
            storage_root,
            allow_external=self.store.allow_external_storage,
        )
        report_directory.mkdir(parents=True, exist_ok=True)
        path = report_directory / "blocked-report.md"
        ensure_safe_storage_path(
            path,
            self.config.project_root,
            storage_root,
            allow_external=self.store.allow_external_storage,
        )
        content = "\n".join(
            [
                "# Blocked task report",
                "",
                f"Task ID: `{task_id}`",
                f"Mode: `{task['mode']}`",
                f"Retries: `{task['retries']}`",
                "",
                "## Task",
                "",
                task["prompt"],
                "",
                "## Failure",
                "",
                reason,
                "",
                "## Agent changes",
                "",
                f"Changesets: `{len(changes['changeset_ids'])}`",
                f"Changed paths: `{', '.join(changes['paths']) or 'none'}`",
                f"Patch volume: `+{changes['additions']} -{changes['deletions']}`",
                "",
                "## Verification history",
                "",
                "```json",
                json.dumps(verifications, ensure_ascii=False, indent=2),
                "```",
                "",
                "## Current workspace diff",
                "",
                "This Git workspace diff excludes protected paths and may include other changes that predate the task.",
                "",
                "```diff",
                diff[:200_000],
                "```",
                "",
            ]
        )
        path.write_text(content, encoding="utf-8", newline="\n")
        self.store.append_event(task_id, "blocked_report_written", {"path": str(path)})
        return path

    def _git_diff(self) -> str:
        workspace = Workspace(self.config.project_root, self.config.protected_paths)
        git_executable = resolve_executable(
            "git", excluded_roots=(self.config.project_root,)
        )
        if git_executable is None:
            return "<git diff failed: Git executable is unavailable outside the workspace>"
        git_environment = sanitized_environment(
            extra_prefixes=("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
        )
        names = subprocess.run(
            [git_executable, "diff", "--no-ext-diff", "--name-only", "-z", "--", "."],
            cwd=self.config.project_root,
            env=git_environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=min(self.config.runtime.command_timeout_seconds, 60),
            check=False,
        )
        if names.returncode != 0:
            return "<git diff failed: " + decode_text(
                names.stderr, self.config.runtime.encoding_fallbacks
            ) + ">"
        visible_paths = []
        for raw_path in names.stdout.split(b"\x00"):
            if not raw_path:
                continue
            path = decode_text(raw_path, self.config.runtime.encoding_fallbacks).replace("\\", "/")
            if not workspace.is_protected(path):
                visible_paths.append(path)
        if not visible_paths:
            return ""
        completed = subprocess.run(
            [
                git_executable,
                "diff",
                "--no-ext-diff",
                "--",
                *(f":(top,literal){path}" for path in visible_paths),
            ],
            cwd=self.config.project_root,
            env=git_environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=min(self.config.runtime.command_timeout_seconds, 60),
            check=False,
        )
        if completed.returncode != 0:
            return "<git diff failed: " + decode_text(
                completed.stderr, self.config.runtime.encoding_fallbacks
            ) + ">"
        return decode_text(completed.stdout, self.config.runtime.encoding_fallbacks)

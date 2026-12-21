from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

from myagent.config import AgentConfig
from myagent.change_spec import (
    specification_scope,
    validate_implementation_plan_binding,
)
from myagent.domain import ChangeSpecification, EvidenceKind, GateDecision, Plan, TaskMode
from myagent.errors import PolicyError
from myagent.storage import TaskStore
from myagent.workspace import Workspace, decode_text


class EvidenceGate:
    def __init__(self, config: AgentConfig, store: TaskStore, workspace: Workspace) -> None:
        self.config = config
        self.store = store
        self.workspace = workspace

    def evaluate_and_issue(
        self,
        task_id: str,
        plan_id: str,
        plan: Plan,
        mode: TaskMode,
        *,
        visible_reads: tuple[dict[str, Any], ...] | None = None,
        delivered_reads: tuple[dict[str, Any], ...] | None = None,
        change_specification: ChangeSpecification | None = None,
    ) -> GateDecision:
        missing: list[str] = []
        evidence = self.store.list_evidence(task_id)
        allowed_paths: list[str] = []
        base_hashes: dict[str, str | None] = {}
        staged_paths: list[str] = []

        if change_specification is not None:
            specification_record = self.store.latest_change_specification(task_id)
            binding_errors = validate_implementation_plan_binding(
                plan,
                specification_record,
                specification=change_specification,
            )
            missing.extend(binding_errors)

        if len(plan.intended_changes) > self.config.safety.max_changed_files:
            missing.append(
                f"plan exceeds max_changed_files={self.config.safety.max_changed_files}"
            )

        for change in plan.intended_changes:
            try:
                rel, _ = self.workspace.require_writable(change.path)
            except PolicyError as exc:
                missing.append(str(exc))
                continue
            if rel in allowed_paths:
                missing.append(f"duplicate normalized path: {rel}")
                continue
            allowed_paths.append(rel)
            snapshot = self.workspace.snapshot(rel, allow_missing=True)
            base_hashes[rel] = snapshot.sha256

            if change.operation == "modify":
                if not snapshot.exists:
                    missing.append(f"planned modify target does not exist: {rel}")
                    continue
                reads = [
                    item
                    for item in evidence
                    if item["kind"] == EvidenceKind.FILE_READ.value
                    and item["path"] == rel
                ]
                if not reads:
                    missing.append(f"target file has not been read completely: {rel}")
                else:
                    current_reads = [
                        item for item in reads if item["file_hash"] == snapshot.sha256
                    ]
                    if self._reads_cover_file(current_reads):
                        if visible_reads is None or self._reads_cover_file(
                            [
                                item
                                for item in visible_reads
                                if item.get("path") == rel
                                and item.get("file_hash") == snapshot.sha256
                            ]
                        ):
                            continue
                        saved_deliveries = {item["id"]: item for item in evidence
                                            if item.get("kind") == EvidenceKind.SOURCE_DELIVERY.value}
                        completed_calls = {event["payload"].get("model_call_id")
                                           for event in self.store.list_events(task_id)
                                           if event["event_type"] == "model_call_completed"
                                           and event["payload"].get("phase") == "executor"}
                        delivered = [saved_deliveries[item["id"]] for item in (delivered_reads or ())
                                     if item.get("id") in saved_deliveries
                                     and saved_deliveries[item["id"]].get("path") == rel
                                     and saved_deliveries[item["id"]].get("file_hash") == snapshot.sha256
                                     and saved_deliveries[item["id"]].get("metadata", {}).get("model_call_id") in completed_calls
                                     and saved_deliveries[item["id"]].get("metadata", {}).get("protocol") == "myagent-source-delivery-v1"
                                     and saved_deliveries[item["id"]].get("metadata", {}).get("successful_request") is True]
                        # Staged delivery proves input coverage, never understanding.
                        # Runtime still audits/reviews understanding and PatchEngine
                        # checks every old hunk line against the next call's context.
                        if change_specification is not None and self._reads_cover_file(delivered):
                            staged_paths.append(rel)
                            continue
                        missing.append(
                            f"target file content is not in the current model context: {rel}"
                        )
                    elif not current_reads:
                        missing.append(f"file evidence is stale: {rel}")
                    else:
                        missing.append(f"target file has not been read completely: {rel}")
            elif snapshot.exists:
                missing.append(f"planned create target already exists: {rel}")

        current_searches = [
            item
            for item in evidence
            if item["kind"] == EvidenceKind.SEARCH.value
            and self._search_is_current(item)
            and item.get("metadata", {}).get("truncated") is not True
        ]
        purposes = {item.get("metadata", {}).get("purpose") for item in current_searches}
        if mode in {TaskMode.BOUNDED, TaskMode.DEEP}:
            if "references" not in purposes:
                missing.append("related references have not been searched")
            if "tests" not in purposes:
                missing.append("relevant tests have not been searched")
        if mode == TaskMode.DEEP and "dependencies" not in purposes:
            missing.append("direct dependencies have not been inspected")

        if not any(
            item["kind"] == EvidenceKind.PROJECT_RULES.value and self._rules_are_current(item)
            for item in evidence
        ):
            missing.append("project rules have not been loaded")

        if missing:
            self.store.append_event(task_id, "evidence_gate_rejected", {"missing": missing})
            return GateDecision(False, tuple(missing))

        expires_at = (
            datetime.now(timezone.utc) + timedelta(seconds=self.config.safety.permit_ttl_seconds)
        ).isoformat()
        scope = (
            specification_scope(change_specification, plan)
            if change_specification is not None
            else {"required_paths": allowed_paths, "forbidden_paths": []}
        )
        permit_id = self.store.issue_permit(
            task_id,
            plan_id,
            allowed_paths,
            base_hashes,
            self.config.safety.max_changed_files,
            self.config.safety.max_changed_lines,
            expires_at,
            scope["required_paths"],
            scope["forbidden_paths"],
        )
        if staged_paths:
            self.store.append_event(task_id, "staged_source_context_authorized", {
                "protocol": "myagent-staged-edit-context-v1", "paths": staged_paths,
                "permit_id": permit_id, "understanding_verified_by_delivery": False,
                "patch_requires_visible_old_ranges": True,
            })
        return GateDecision(True, permit_id=permit_id)

    def _search_is_current(self, item: dict[str, Any]) -> bool:
        file_hashes = item.get("metadata", {}).get("file_hashes", {})
        if not isinstance(file_hashes, dict):
            return False
        for path, expected_hash in file_hashes.items():
            try:
                if self.workspace.hash_file(path) != expected_hash:
                    return False
            except PolicyError:
                return False
        return True

    @staticmethod
    def _reads_cover_file(reads: list[dict[str, Any]]) -> bool:
        ranges: list[tuple[int, int, int]] = []
        for item in reads:
            metadata = item.get("metadata", {})
            if not isinstance(metadata, dict) or metadata.get("response_truncated") is True:
                continue
            if metadata.get("complete") is True:
                return True
            start = metadata.get("start_line")
            end = metadata.get("end_line")
            total = metadata.get("total_lines")
            if not all(isinstance(value, int) and not isinstance(value, bool) for value in (start, end, total)):
                continue
            if start < 1 or end < start or total < 0:
                continue
            ranges.append((start, end, total))
        if not ranges:
            return False
        total_lines = ranges[0][2]
        if any(total != total_lines for _start, _end, total in ranges):
            return False
        next_line = 1
        for start, end, _total in sorted(ranges):
            if start > next_line:
                return False
            next_line = max(next_line, end + 1)
            if next_line > total_lines:
                return True
        return total_lines == 0

    def _rules_are_current(self, item: dict[str, Any]) -> bool:
        files = item.get("metadata", {}).get("files", [])
        if not isinstance(files, list):
            return False
        for rule in files:
            if not isinstance(rule, dict) or not rule.get("path"):
                return False
            try:
                if self.workspace.hash_file(str(rule["path"])) != rule.get("hash"):
                    return False
            except PolicyError:
                return False
        return True


def load_project_rules(
    task_id: str,
    store: TaskStore,
    workspace: Workspace,
    *,
    max_guidance_chars: int = 60_000,
) -> dict[str, Any]:
    loaded: list[dict[str, str]] = []
    guidance: list[dict[str, str]] = []
    for relative_path in ("AGENTS.md", ".agent.toml"):
        try:
            snapshot = workspace.snapshot(relative_path)
        except PolicyError:
            continue
        loaded.append({"path": snapshot.path, "hash": snapshot.sha256 or ""})
        if relative_path == "AGENTS.md":
            content = decode_text(snapshot.content or b"")
            if len(content) > max_guidance_chars:
                raise PolicyError(
                    f"Project guidance exceeds {max_guidance_chars} characters: AGENTS.md"
                )
            guidance.append({"path": snapshot.path, "content": content})
    store.record_evidence(
        task_id,
        EvidenceKind.PROJECT_RULES,
        "Runtime loaded project-level rules before exploration",
        metadata={"files": loaded},
    )
    return {"files": loaded, "guidance": guidance}

from __future__ import annotations

import json
import os
import sqlite3
import stat
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

from myagent.change_spec import (
    bind_implementation_plan,
    bind_change_specification,
    validate_change_specification_binding,
    validate_implementation_plan_binding,
)
from myagent.domain import ChangeSpecification, EvidenceKind, Plan, RuntimeState, TaskMode
from myagent.errors import PolicyError, StateError
from myagent.scenarios import (
    BEHAVIORAL_SCENARIO_RESULT_PROTOCOL,
    behavioral_scenario_sha256,
    scenario_can_anchor_acceptance,
)
from myagent.workspace import FileSnapshot


SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    prompt TEXT NOT NULL,
    mode TEXT NOT NULL,
    state TEXT NOT NULL,
    status TEXT NOT NULL,
    retries INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL REFERENCES tasks(id),
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_task ON events(task_id, sequence);

CREATE TABLE IF NOT EXISTS evidence (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES tasks(id),
    kind TEXT NOT NULL,
    path TEXT,
    file_hash TEXT,
    reason TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_evidence_task ON evidence(task_id, kind, path);

CREATE TABLE IF NOT EXISTS plans (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES tasks(id),
    version INTEGER NOT NULL,
    plan_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(task_id, version)
);

CREATE TABLE IF NOT EXISTS write_permits (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES tasks(id),
    plan_id TEXT NOT NULL REFERENCES plans(id),
    allowed_paths_json TEXT NOT NULL,
    required_paths_json TEXT NOT NULL DEFAULT '[]',
    forbidden_paths_json TEXT NOT NULL DEFAULT '[]',
    base_hashes_json TEXT NOT NULL,
    max_files INTEGER NOT NULL,
    max_lines INTEGER NOT NULL,
    expires_at TEXT NOT NULL,
    consumed_at TEXT,
    revoked_at TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS changesets (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES tasks(id),
    permit_id TEXT NOT NULL REFERENCES write_permits(id),
    patch_text TEXT NOT NULL,
    changed_files INTEGER NOT NULL,
    additions INTEGER NOT NULL,
    deletions INTEGER NOT NULL,
    status TEXT NOT NULL,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_changesets_task ON changesets(task_id, created_at);

CREATE TABLE IF NOT EXISTS file_versions (
    changeset_id TEXT NOT NULL REFERENCES changesets(id),
    path TEXT NOT NULL,
    existed_before INTEGER NOT NULL,
    pre_hash TEXT,
    post_hash TEXT,
    pre_content BLOB,
    pre_mode INTEGER,
    PRIMARY KEY(changeset_id, path)
);

CREATE TABLE IF NOT EXISTS verification_runs (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES tasks(id),
    changeset_id TEXT,
    passed INTEGER NOT NULL,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_verification_task ON verification_runs(task_id, created_at);

CREATE TABLE IF NOT EXISTS understanding_artifacts (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES tasks(id),
    version INTEGER NOT NULL,
    verified INTEGER NOT NULL,
    artifact_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(task_id, version)
);
CREATE INDEX IF NOT EXISTS idx_understanding_task
ON understanding_artifacts(task_id, version);

CREATE TABLE IF NOT EXISTS change_specifications (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES tasks(id),
    version INTEGER NOT NULL,
    specification_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(task_id, version)
);
CREATE INDEX IF NOT EXISTS idx_change_spec_task
ON change_specifications(task_id, version);

CREATE TABLE IF NOT EXISTS experiences (
    id TEXT PRIMARY KEY,
    task_id TEXT REFERENCES tasks(id),
    outcome TEXT NOT NULL,
    summary TEXT NOT NULL,
    paths_json TEXT NOT NULL,
    symbols_json TEXT NOT NULL,
    failure TEXT,
    resolution TEXT,
    confidence REAL NOT NULL,
    human_modified INTEGER NOT NULL DEFAULT 0,
    path_hashes_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_experiences_created ON experiences(created_at);

CREATE TABLE IF NOT EXISTS project_facts (
    id TEXT PRIMARY KEY,
    task_id TEXT REFERENCES tasks(id),
    fact_type TEXT NOT NULL,
    subject TEXT NOT NULL,
    predicate TEXT NOT NULL,
    object TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    path_hashes_json TEXT NOT NULL DEFAULT '{}',
    derivation_version TEXT NOT NULL DEFAULT '',
    understanding_version INTEGER NOT NULL DEFAULT 0,
    confidence REAL NOT NULL,
    created_at TEXT NOT NULL,
    invalidated_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_project_facts_lookup
ON project_facts(subject, predicate, object, created_at);
CREATE INDEX IF NOT EXISTS idx_project_facts_task
ON project_facts(task_id, created_at);

CREATE TABLE IF NOT EXISTS post_completion_defects (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES tasks(id),
    scenario_id TEXT,
    summary TEXT NOT NULL,
    source TEXT NOT NULL,
    severity TEXT NOT NULL,
    resolved INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_post_completion_defects_task
ON post_completion_defects(task_id, created_at);
"""


class TaskStore:
    def __init__(
        self,
        database_path: str | Path,
        *,
        project_root: str | Path | None = None,
        storage_root: str | Path | None = None,
        allow_external_storage: bool = False,
    ) -> None:
        self.database_path = Path(database_path)
        self.allow_external_storage = bool(allow_external_storage)
        selected_storage_root = (
            Path(storage_root) if storage_root is not None else self.database_path.parent
        )
        selected_project_root = (
            Path(project_root) if project_root is not None else selected_storage_root
        )
        self.project_root = selected_project_root.resolve()
        self._guard_database_paths(
            selected_project_root,
            selected_storage_root,
            allow_external_storage=allow_external_storage,
        )
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._guard_database_paths(
            selected_project_root,
            selected_storage_root,
            allow_external_storage=allow_external_storage,
        )
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(self.database_path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._connection.execute("PRAGMA busy_timeout = 5000")
        self._connection.execute("PRAGMA journal_mode = WAL")
        # Keep long indexing runs from growing an unbounded WAL file.  A
        # bounded journal is especially important on Windows workstations
        # where the project and its SQLite sidecar share a small system disk.
        self._connection.execute("PRAGMA wal_autocheckpoint = 1000")
        self._connection.execute("PRAGMA journal_size_limit = 67108864")
        self._connection.execute("PRAGMA synchronous = NORMAL")
        self._connection.executescript(SCHEMA)
        self._migrate_schema()
        self._connection.commit()

    def _migrate_schema(self) -> None:
        columns = {
            str(row["name"])
            for row in self._connection.execute("PRAGMA table_info(write_permits)")
        }
        if "required_paths_json" not in columns:
            self._connection.execute(
                "ALTER TABLE write_permits ADD COLUMN required_paths_json TEXT NOT NULL DEFAULT '[]'"
            )
        if "forbidden_paths_json" not in columns:
            self._connection.execute(
                "ALTER TABLE write_permits ADD COLUMN forbidden_paths_json TEXT NOT NULL DEFAULT '[]'"
            )
        defect_columns = {
            str(row["name"])
            for row in self._connection.execute("PRAGMA table_info(post_completion_defects)")
        }
        if "scenario_id" not in defect_columns:
            self._connection.execute(
                "ALTER TABLE post_completion_defects ADD COLUMN scenario_id TEXT"
            )
        self._connection.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_post_completion_defect_scenario "
            "ON post_completion_defects(task_id, scenario_id) WHERE scenario_id IS NOT NULL"
        )
        experience_columns = {
            str(row["name"])
            for row in self._connection.execute("PRAGMA table_info(experiences)")
        }
        if "path_hashes_json" not in experience_columns:
            self._connection.execute(
                "ALTER TABLE experiences ADD COLUMN path_hashes_json TEXT NOT NULL DEFAULT '{}'"
            )
        fact_columns = {
            str(row["name"])
            for row in self._connection.execute("PRAGMA table_info(project_facts)")
        }
        if "derivation_version" not in fact_columns:
            self._connection.execute(
                "ALTER TABLE project_facts ADD COLUMN derivation_version "
                "TEXT NOT NULL DEFAULT ''"
            )
        if "understanding_version" not in fact_columns:
            self._connection.execute(
                "ALTER TABLE project_facts ADD COLUMN understanding_version "
                "INTEGER NOT NULL DEFAULT 0"
            )

    def _guard_database_paths(
        self,
        project_root: Path,
        storage_root: Path,
        *,
        allow_external_storage: bool = False,
    ) -> None:
        for path in (
            self.database_path,
            Path(str(self.database_path) + "-journal"),
            Path(str(self.database_path) + "-wal"),
            Path(str(self.database_path) + "-shm"),
        ):
            ensure_safe_storage_path(
                path,
                project_root,
                storage_root,
                allow_external=allow_external_storage,
            )

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                yield self._connection
            except Exception:
                self._connection.rollback()
                raise
            else:
                self._connection.commit()

    def create_task(self, prompt: str, mode: TaskMode) -> str:
        task_id = str(uuid.uuid4())
        now = _now()
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO tasks(id, prompt, mode, state, status, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (task_id, prompt, mode.value, RuntimeState.CREATED.value, "active", now, now),
            )
            self._insert_event(connection, task_id, "task_created", {"mode": mode.value}, now)
        return task_id

    def get_task(self, task_id: str) -> dict[str, Any]:
        row = self._connection.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if row is None:
            raise StateError(f"Unknown task: {task_id}")
        return dict(row)

    def list_tasks(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            "SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(row) for row in rows]

    def transition(
        self,
        task_id: str,
        expected: RuntimeState,
        target: RuntimeState,
        payload: dict[str, Any] | None = None,
    ) -> None:
        now = _now()
        terminal = target in {RuntimeState.COMPLETE, RuntimeState.BLOCKED, RuntimeState.STOPPED}
        status = (
            target.value
            if terminal
            else "pending"
            if target == RuntimeState.ACCEPTANCE_PENDING
            else "active"
        )
        with self.transaction() as connection:
            cursor = connection.execute(
                "UPDATE tasks SET state = ?, status = ?, updated_at = ? WHERE id = ? AND state = ?",
                (target.value, status, now, task_id, expected.value),
            )
            if cursor.rowcount != 1:
                row = connection.execute("SELECT state FROM tasks WHERE id = ?", (task_id,)).fetchone()
                actual = row["state"] if row else "missing"
                raise StateError(
                    f"Invalid transition for {task_id}: expected {expected.value}, found {actual}"
                )
            event_payload = {"from": expected.value, "to": target.value}
            event_payload.update(payload or {})
            self._insert_event(connection, task_id, "state_transition", event_payload, now)

    def append_event(self, task_id: str, event_type: str, payload: dict[str, Any]) -> None:
        with self.transaction() as connection:
            self._insert_event(connection, task_id, event_type, payload, _now())

    def list_events(self, task_id: str) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            "SELECT * FROM events WHERE task_id = ? ORDER BY sequence", (task_id,)
        ).fetchall()
        return [_json_row(row, "payload_json") for row in rows]

    def model_usage_summary(self, task_id: str) -> dict[str, Any]:
        """Aggregate auditable model usage without inventing unavailable tokens."""
        self.get_task(task_id)
        total = _empty_model_usage()
        by_phase: dict[str, dict[str, Any]] = {}
        by_model: dict[str, dict[str, Any]] = {}
        for event in self.list_events(task_id):
            event_type = str(event.get("event_type", ""))
            if event_type not in {"model_call_completed", "model_call_failed"}:
                continue
            payload = event.get("payload", {})
            if not isinstance(payload, dict):
                continue
            phase = str(payload.get("phase", "unknown")).strip() or "unknown"
            provider = str(payload.get("provider", "unknown")).strip() or "unknown"
            model = str(payload.get("model", "unknown")).strip() or "unknown"
            phase_usage = by_phase.setdefault(phase, _empty_model_usage())
            model_key = f"{provider}:{model}"
            model_usage = by_model.setdefault(
                model_key,
                {**_empty_model_usage(), "provider": provider, "model": model},
            )
            for aggregate in (total, phase_usage, model_usage):
                _add_model_usage_event(aggregate, event_type, payload)
        total["total_tokens"] = total["prompt_tokens"] + total["completion_tokens"]
        for aggregate in (*by_phase.values(), *by_model.values()):
            aggregate["total_tokens"] = (
                aggregate["prompt_tokens"] + aggregate["completion_tokens"]
            )
        return {
            "task_id": task_id,
            **total,
            "by_phase": by_phase,
            "by_model": by_model,
        }

    def investigation_metrics(self, task_id: str) -> dict[str, Any]:
        """Summarize investigation cost, progress, and incomplete requests.

        This is deliberately derived only from persisted events/evidence.  It
        provides a comparable diagnostic profile for a fixed task without
        treating latency or evidence volume as a correctness score.
        """

        self.get_task(task_id)
        events = self.list_events(task_id)
        evidence = self.list_evidence(task_id)
        event_counts: dict[str, int] = {}
        tool_counts: dict[str, dict[str, Any]] = {}
        tools = {
            "completed_calls": 0,
            "failed_calls": 0,
            "skipped_calls": 0,
            "latency_ms": 0.0,
            "latency_unavailable_calls": 0,
            "by_tool": tool_counts,
        }
        index = {
            "refresh_calls": 0,
            "failed_refreshes": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "latency_ms": 0.0,
            "latency_unavailable_calls": 0,
            "incomplete_refreshes": 0,
        }
        probes = {
            "started": 0,
            "completed": 0,
            "failed": 0,
            "skipped": 0,
            "latency_ms": 0.0,
            "latency_unavailable_calls": 0,
        }
        model_probes = {
            "started": 0,
            "by_tool": {},
            "by_dimension": {},
        }
        context = {
            "prepared_calls": 0,
            "raw_context_chars": 0,
            "compacted_context_chars": 0,
            "max_raw_context_chars": 0,
            "max_compacted_context_chars": 0,
            "compaction_count": 0,
            "source_message_count": 0,
            "omitted_source_message_count": 0,
            "by_phase": {},
        }
        format_recovery = {
            "plan_parse_failures": 0,
            "discovery_plan_parse_failures": 0,
            "diagnosis_rejections": 0,
            "synthesis_failures": 0,
            "error_kinds": {},
        }
        # ``read_file`` has a separate model-facing discovery quota.  Keep
        # this aggregate distinct from the total tool budget so a report can
        # show whether a model spent its bounded source-reading allowance,
        # while controller-owned relationship probes remain outside it.
        discovery_read_file_limit: int | None = None
        discovery_read_file_used = 0
        discovery_read_file_skipped = 0
        discovery_read_file_last_used = 0
        unfinished: list[dict[str, Any]] = []
        checkpoint_count = 0
        latest_checkpoint: dict[str, Any] | None = None

        def add_latency(target: dict[str, Any], value: Any) -> None:
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
                target["latency_ms"] += float(value)
            else:
                target["latency_unavailable_calls"] += 1

        def add_tool_event(tool_name: str, status: str, payload: dict[str, Any]) -> None:
            row = tool_counts.setdefault(
                tool_name,
                {
                    "completed_calls": 0,
                    "failed_calls": 0,
                    "skipped_calls": 0,
                    "latency_ms": 0.0,
                    "latency_unavailable_calls": 0,
                },
            )
            key = f"{status}_calls"
            row[key] += 1
            if status == "completed":
                tools["completed_calls"] += 1
            elif status == "failed":
                tools["failed_calls"] += 1
            else:
                tools["skipped_calls"] += 1
            if status in {"completed", "failed"}:
                add_latency(tools, payload.get("latency_ms"))
                add_latency(row, payload.get("latency_ms"))

        def add_context_event(payload: dict[str, Any]) -> None:
            """Aggregate prompt-size diagnostics without retaining prompt text."""

            context["prepared_calls"] += 1
            raw = payload.get("raw_context_chars")
            compacted = payload.get("compacted_context_chars")
            source_messages = payload.get("source_message_count")
            omitted_source_messages = payload.get("omitted_source_message_count")
            if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
                context["raw_context_chars"] += raw
                context["max_raw_context_chars"] = max(
                    context["max_raw_context_chars"], raw
                )
            if isinstance(compacted, int) and not isinstance(compacted, bool) and compacted >= 0:
                context["compacted_context_chars"] += compacted
                context["max_compacted_context_chars"] = max(
                    context["max_compacted_context_chars"], compacted
                )
            if payload.get("compaction_applied") is True:
                context["compaction_count"] += 1
            if (
                isinstance(source_messages, int)
                and not isinstance(source_messages, bool)
                and source_messages >= 0
            ):
                context["source_message_count"] += source_messages
            if (
                isinstance(omitted_source_messages, int)
                and not isinstance(omitted_source_messages, bool)
                and omitted_source_messages >= 0
            ):
                context["omitted_source_message_count"] += omitted_source_messages

            phase = str(payload.get("phase", "unknown")).strip() or "unknown"
            phase_row = context["by_phase"].setdefault(
                phase,
                {
                    "prepared_calls": 0,
                    "raw_context_chars": 0,
                    "compacted_context_chars": 0,
                    "max_raw_context_chars": 0,
                    "max_compacted_context_chars": 0,
                    "compaction_count": 0,
                    "omitted_source_message_count": 0,
                },
            )
            phase_row["prepared_calls"] += 1
            if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
                phase_row["raw_context_chars"] += raw
                phase_row["max_raw_context_chars"] = max(
                    phase_row["max_raw_context_chars"], raw
                )
            if isinstance(compacted, int) and not isinstance(compacted, bool) and compacted >= 0:
                phase_row["compacted_context_chars"] += compacted
                phase_row["max_compacted_context_chars"] = max(
                    phase_row["max_compacted_context_chars"], compacted
                )
            if payload.get("compaction_applied") is True:
                phase_row["compaction_count"] += 1
            if (
                isinstance(omitted_source_messages, int)
                and not isinstance(omitted_source_messages, bool)
                and omitted_source_messages >= 0
            ):
                phase_row["omitted_source_message_count"] += omitted_source_messages

        for event in events:
            event_type = str(event.get("event_type", ""))
            event_counts[event_type] = event_counts.get(event_type, 0) + 1
            payload = event.get("payload")
            if not isinstance(payload, dict):
                payload = {}
            if event_type == "runtime_configuration":
                configured_limit = payload.get("discovery_read_file_limit")
                if (
                    isinstance(configured_limit, int)
                    and not isinstance(configured_limit, bool)
                    and configured_limit > 0
                ):
                    discovery_read_file_limit = configured_limit
            elif event_type == "model_context_prepared":
                add_context_event(payload)
            elif event_type == "tool_completed":
                tool_name = str(payload.get("tool", "unknown")).strip() or "unknown"
                add_tool_event(tool_name, "completed", payload)
                if (
                    tool_name == "read_file"
                    and str(payload.get("state", "")).strip() == RuntimeState.DISCOVER.value
                    and str(payload.get("source", "model")).strip() != "controller"
                ):
                    discovery_read_file_used += 1
                    discovery_read_file_last_used = discovery_read_file_used
                summary = payload.get("result_summary")
                refresh = summary.get("index_refresh") if isinstance(summary, dict) else None
                if isinstance(refresh, dict):
                    index["refresh_calls"] += 1
                    if refresh.get("cache_hit") is True:
                        index["cache_hits"] += 1
                    else:
                        index["cache_misses"] += 1
                    add_latency(index, refresh.get("refresh_latency_ms"))
                    coverage = refresh.get("coverage")
                    if isinstance(coverage, dict) and coverage.get("complete") is False:
                        index["incomplete_refreshes"] += 1
            elif event_type == "index_refresh_completed":
                index["refresh_calls"] += 1
                if payload.get("cache_hit") is True:
                    index["cache_hits"] += 1
                else:
                    index["cache_misses"] += 1
                add_latency(index, payload.get("refresh_latency_ms"))
                coverage = payload.get("coverage")
                if isinstance(coverage, dict) and coverage.get("complete") is False:
                    index["incomplete_refreshes"] += 1
            elif event_type == "index_refresh_failed":
                index["refresh_calls"] += 1
                index["failed_refreshes"] += 1
                add_latency(index, payload.get("refresh_latency_ms"))
            elif event_type == "tool_failed":
                add_tool_event(str(payload.get("tool", "unknown")).strip() or "unknown", "failed", payload)
            elif event_type in {
                "tool_skipped_repeated",
                "tool_skipped_discovery_budget",
                "tool_skipped_discovery_read_budget",
            }:
                add_tool_event(str(payload.get("tool", "unknown")).strip() or "unknown", "skipped", payload)
                if event_type == "tool_skipped_discovery_read_budget" and str(
                    payload.get("tool", "")
                ).strip() == "read_file":
                    discovery_read_file_skipped += 1
                    observed_used = payload.get("read_file_calls")
                    if (
                        isinstance(observed_used, int)
                        and not isinstance(observed_used, bool)
                        and observed_used >= 0
                    ):
                        discovery_read_file_last_used = max(
                            discovery_read_file_last_used, observed_used
                        )
                    observed_limit = payload.get("limit")
                    if (
                        discovery_read_file_limit is None
                        and isinstance(observed_limit, int)
                        and not isinstance(observed_limit, bool)
                        and observed_limit > 0
                    ):
                        discovery_read_file_limit = observed_limit
            elif event_type == "controller_probe_started":
                probes["started"] += 1
            elif event_type == "controller_probe_completed":
                probes["completed"] += 1
                add_latency(probes, payload.get("latency_ms"))
            elif event_type == "controller_probe_failed":
                probes["failed"] += 1
                add_latency(probes, payload.get("latency_ms"))
            elif event_type == "controller_probe_skipped":
                probes["skipped"] += 1
            elif event_type == "model_probe_started":
                model_probes["started"] += 1
                tool_name = str(payload.get("tool", "unknown")).strip() or "unknown"
                by_tool = model_probes["by_tool"]
                by_tool[tool_name] = by_tool.get(tool_name, 0) + 1
                dimensions = payload.get("dimensions", [])
                if isinstance(dimensions, (list, tuple)):
                    by_dimension = model_probes["by_dimension"]
                    for raw_dimension in dimensions:
                        dimension = str(raw_dimension or "").strip().casefold()
                        if dimension:
                            by_dimension[dimension] = by_dimension.get(dimension, 0) + 1
            elif event_type == "plan_parse_failed":
                format_recovery["plan_parse_failures"] += 1
                kind = str(payload.get("error_kind", "unknown")).strip() or "unknown"
                kinds = format_recovery["error_kinds"]
                kinds[kind] = kinds.get(kind, 0) + 1
            elif event_type == "discovery_plan_parse_failed":
                format_recovery["discovery_plan_parse_failures"] += 1
            elif event_type == "plan_diagnosis_rejected":
                format_recovery["diagnosis_rejections"] += 1
            elif event_type == "discovery_synthesis_failed":
                format_recovery["synthesis_failures"] += 1
            elif event_type == "model_call_failed":
                unfinished.append(
                    {
                        "sequence": event.get("sequence"),
                        "phase": str(payload.get("phase", "unknown")),
                        "model": str(payload.get("model", "unknown")),
                    }
                )
            elif event_type == "exploration_checkpoint":
                checkpoint_count += 1
                latest_checkpoint = {
                    "sequence": event.get("sequence"),
                    "model_turns": payload.get("model_turns"),
                    "discovery_tool_rounds": payload.get("discovery_tool_rounds"),
                    "missing_count": len(payload.get("missing", []))
                    if isinstance(payload.get("missing"), list)
                    else None,
                }

        wall_clock_seconds: float | None = None
        timestamps = [
            event.get("created_at")
            for event in events
            if isinstance(event.get("created_at"), str)
        ]
        if len(timestamps) >= 2:
            try:
                start = datetime.fromisoformat(timestamps[0])
                end = datetime.fromisoformat(timestamps[-1])
                wall_clock_seconds = max(0.0, (end - start).total_seconds())
            except (TypeError, ValueError):
                wall_clock_seconds = None
        by_kind: dict[str, int] = {}
        for item in evidence:
            kind = str(item.get("kind", "unknown"))
            by_kind[kind] = by_kind.get(kind, 0) + 1
        discovery_read_file_remaining = (
            max(discovery_read_file_limit - discovery_read_file_last_used, 0)
            if discovery_read_file_limit is not None
            else None
        )
        return {
            "protocol": "myagent-investigation-metrics-v2",
            "task_id": task_id,
            "event_counts": event_counts,
            "wall_clock_seconds": wall_clock_seconds,
            "model_usage": self.model_usage_summary(task_id),
            "tools": tools,
            "index": index,
            "controller_probes": probes,
            "model_probes": model_probes,
            "model_context": context,
            "discovery_budgets": {
                "model_read_file": {
                    "limit": discovery_read_file_limit,
                    "used_calls": discovery_read_file_used,
                    "skipped_calls": discovery_read_file_skipped,
                    "last_used": discovery_read_file_last_used,
                    "remaining": discovery_read_file_remaining,
                }
            },
            "format_recovery": format_recovery,
            "unfinished_model_calls": unfinished,
            "exploration": {
                "checkpoint_count": checkpoint_count,
                "latest_checkpoint": latest_checkpoint,
            },
            "evidence": {
                "total": len(evidence),
                "by_kind": by_kind,
            },
        }

    def behavioral_scenarios(self, task_id: str) -> list[dict[str, Any]]:
        """Return the latest generated scenarios with their recorded outcomes."""
        self.get_task(task_id)
        events = self.list_events(task_id)
        generated = [
            event
            for event in events
            if event.get("event_type") == "behavioral_scenarios_generated"
        ]
        if not generated:
            return []
        latest_generation = generated[-1]
        generation_sequence = int(latest_generation.get("sequence", 0) or 0)
        generation_payload = latest_generation.get("payload", {})
        scenarios = (
            generation_payload.get("scenarios", [])
            if isinstance(generation_payload, dict)
            else []
        )
        if not isinstance(scenarios, list):
            return []
        verifications = self.list_verifications(task_id)
        latest_verification = verifications[-1] if verifications else None
        outcomes: dict[str, dict[str, Any]] = {}
        for event in events:
            if event.get("event_type") != "behavioral_scenario_result":
                continue
            # Scenario IDs are local to one generated verification contract.
            # A repair commonly emits S1/S2 again, but evidence recorded for
            # the prior source state must never carry over to the new code.
            if int(event.get("sequence", 0) or 0) <= generation_sequence:
                continue
            payload = event.get("payload", {})
            scenario_id = str(payload.get("scenario_id", "")).strip()
            if scenario_id:
                outcomes[scenario_id] = {
                    **payload,
                    "sequence": event.get("sequence"),
                }
        result: list[dict[str, Any]] = []
        for item in scenarios:
            if not isinstance(item, dict):
                continue
            scenario = dict(item)
            scenario_id = str(scenario.get("id", "")).strip()
            outcome = outcomes.get(scenario_id)
            # The generated scenario is the provenance boundary.  An outcome
            # event can only alter status when the scenario explicitly says
            # that it is a manual check.  Automated statuses are immutable
            # verification evidence, and missing/invalid metadata is pending
            # rather than evidence that can reach fully_verified.
            verification_status = str(
                scenario.get("verification_status", "")
            ).strip().lower()
            kind = str(scenario.get("kind", "")).strip().lower()
            requires_runtime_evidence = kind in {
                "cross_layer_execution",
                "behavioral_readback",
            }
            result_binding_valid = bool(
                outcome
                and outcome.get("result_protocol")
                == BEHAVIORAL_SCENARIO_RESULT_PROTOCOL
                and isinstance(outcome.get("generation_sequence"), int)
                and not isinstance(outcome.get("generation_sequence"), bool)
                and outcome.get("generation_sequence") == generation_sequence
                and isinstance(outcome.get("scenario_sha256"), str)
                and outcome.get("scenario_sha256")
                == behavioral_scenario_sha256(scenario)
            )
            outcome_has_evidence = bool(
                outcome and str(outcome.get("evidence_ref", "")).strip()
            )
            # Historical results without this binding cannot certify the current contract.
            outcome_is_admissible = bool(
                outcome
                and result_binding_valid
                and (not requires_runtime_evidence or outcome_has_evidence)
                and (
                    outcome.get("passed") is True
                    or outcome.get("passed") is False
                )
            )
            outcome_passed = (
                outcome is not None and outcome.get("passed") is True
            )
            outcome_failed = (
                outcome is not None and outcome.get("passed") is False
            )
            if verification_status == "manual" and outcome_is_admissible and (
                outcome_passed or outcome_failed
            ):
                scenario["status"] = "passed" if outcome_passed else "failed"
            elif verification_status in {"passed", "failed"}:
                # A generated cross-layer/readback status is only executable
                # evidence when the verifier recorded the runtime receipt.
                # Keep malformed or legacy ``passed`` records pending instead
                # of letting acceptance_summary treat them as exercised.
                if (
                    verification_status == "passed"
                    and requires_runtime_evidence
                    and (
                        scenario.get("runtime_verified") is not True
                        or not str(scenario.get("evidence_ref", "")).strip()
                        or not scenario_can_anchor_acceptance(
                            scenario,
                            verification=latest_verification,
                            require_verification_binding=True,
                        )
                    )
                ):
                    scenario["status"] = "pending"
                else:
                    scenario["status"] = verification_status
            else:
                scenario["status"] = "pending"
            if outcome:
                scenario["result_note"] = str(outcome.get("note", ""))
                scenario["evidence_ref"] = str(outcome.get("evidence_ref", "")).strip()
                scenario["result_sequence"] = outcome.get("sequence")
                # Preserve the provenance boundary when reconstructing state
                # from the event log.  An outcome event alone is not proof of
                # human acceptance; only an explicitly manual scenario may
                # expose it as such to benchmark and defect accounting.
                scenario["manual_result"] = bool(
                    verification_status == "manual" and outcome_is_admissible
                )
                if result_binding_valid:
                    scenario["result_provenance"] = BEHAVIORAL_SCENARIO_RESULT_PROTOCOL
                    scenario["result_generation_sequence"] = outcome.get(
                        "generation_sequence"
                    )
                    scenario["result_scenario_sha256"] = outcome.get(
                        "scenario_sha256"
                    )
                if verification_status != "manual" or not outcome_is_admissible:
                    scenario["result_ignored"] = True
                if (
                    verification_status == "manual"
                    and requires_runtime_evidence
                ):
                    scenario["runtime_verified"] = bool(
                        outcome_is_admissible and outcome_passed
                    )
            result.append(scenario)
        return result

    def acceptance_summary(self, task_id: str) -> dict[str, Any]:
        """Return a user-facing distinction between automated and human acceptance.

        A browser, frontend, or other non-automatable scenario can keep a task in
        ACCEPTANCE_PENDING after automated checks pass.  Even after all manual
        scenarios pass, the task remains pending until the independent final
        reviewer consumes that evidence.  Keep these distinctions derived from
        persisted events so status and benchmark consumers cannot call it fully
        verified early.
        """
        task = self.get_task(task_id)
        scenarios = self.behavioral_scenarios(task_id)
        events = self.list_events(task_id)
        verifications = self.list_verifications(task_id)
        latest_verification_failed = bool(verifications and not verifications[-1]["passed"])
        acceptance_boundary = max(
            (
                int(event.get("sequence", 0) or 0)
                for event in events
                if event.get("event_type") in {
                    "behavioral_scenarios_generated",
                    "behavioral_scenario_result",
                    "verification_completed",
                }
            ),
            default=0,
        )
        acceptance_reviews = [
            event
            for event in events
            if int(event.get("sequence", 0) or 0) > acceptance_boundary
            and event.get("event_type") in {
                "deterministic_review_passed", "llm_review_completed"
            }
        ]
        latest_review = acceptance_reviews[-1] if acceptance_reviews else None
        acceptance_review_passed = bool(
            latest_review
            and (
                latest_review["event_type"] == "deterministic_review_passed"
                or (
                    isinstance(latest_review.get("payload"), dict)
                    and latest_review["payload"].get("passed") is True
                )
            )
        )
        pending_ids: list[str] = []
        passed_ids: list[str] = []
        failed_ids: list[str] = []
        automated_passed_ids: list[str] = []
        automated_failed_ids: list[str] = []
        manual_passed_ids: list[str] = []
        manual_failed_ids: list[str] = []
        for scenario in scenarios:
            scenario_id = str(scenario.get("id", "")).strip()
            status = str(scenario.get("status", "pending")).strip().lower()
            verification_status = str(
                scenario.get("verification_status", "")
            ).strip().lower()
            is_manual_result = bool(scenario.get("manual_result")) and (
                verification_status == "manual"
            )
            if status == "pending":
                pending_ids.append(scenario_id)
            elif status == "passed":
                passed_ids.append(scenario_id)
                if is_manual_result or verification_status == "manual":
                    manual_passed_ids.append(scenario_id)
                else:
                    automated_passed_ids.append(scenario_id)
            elif status == "failed":
                failed_ids.append(scenario_id)
                if is_manual_result:
                    manual_failed_ids.append(scenario_id)
                else:
                    automated_failed_ids.append(scenario_id)
        defects = self.list_post_completion_defects(task_id)
        unresolved_defects = [item for item in defects if not bool(item.get("resolved"))]
        automated_verification_passed = not automated_failed_ids and not latest_verification_failed
        if manual_failed_ids or unresolved_defects:
            state = "manual_acceptance_failed"
        elif pending_ids:
            state = "manual_acceptance_pending"
        elif not automated_verification_passed:
            state = "automated_verification_failed"
        elif scenarios and task["state"] == RuntimeState.ACCEPTANCE_PENDING.value:
            state = "awaiting_acceptance_review"
        elif (
            scenarios
            and task["state"] == RuntimeState.COMPLETE.value
            and acceptance_review_passed
        ):
            state = "fully_verified"
        elif scenarios and task["state"] == RuntimeState.COMPLETE.value:
            state = "acceptance_evidence_missing"
        elif scenarios and task["state"] in {
            RuntimeState.BLOCKED.value,
            RuntimeState.STOPPED.value,
        }:
            state = "acceptance_blocked"
        elif scenarios:
            state = "acceptance_incomplete"
        else:
            state = "automated_verification_passed"
        return {
            "task_state": task["state"],
            "status": state,
            "automated_verification_passed": automated_verification_passed,
            "acceptance_review_passed": acceptance_review_passed,
            "manual_acceptance_pending": bool(pending_ids),
            "manual_acceptance_failed": bool(manual_failed_ids),
            "post_completion_defects": len(defects),
            "unresolved_post_completion_defects": len(unresolved_defects),
            "scenario_counts": {
                "total": len(scenarios),
                "passed": len(passed_ids),
                "failed": len(failed_ids),
                "pending": len(pending_ids),
                "automated_passed": len(automated_passed_ids),
                "automated_failed": len(automated_failed_ids),
                "manual_passed": len(manual_passed_ids),
                "manual_failed": len(manual_failed_ids),
            },
            "pending_scenario_ids": pending_ids,
            "manual_failed_scenario_ids": manual_failed_ids,
            "unresolved_defect_ids": [str(item.get("id", "")) for item in unresolved_defects],
        }

    def record_behavioral_scenario_result(
        self,
        task_id: str,
        scenario_id: str,
        *,
        passed: bool,
        note: str = "",
        evidence_ref: str = "",
    ) -> None:
        task = self.get_task(task_id)
        if task["state"] not in {
            RuntimeState.COMPLETE.value,
            RuntimeState.ACCEPTANCE_PENDING.value,
        }:
            raise StateError(
                "Behavioral scenario results can only be recorded after verification"
            )
        scenario_id = str(scenario_id).strip()
        note = str(note).strip()
        if not scenario_id:
            raise ValueError("scenario_id cannot be empty")
        if not isinstance(passed, bool):
            raise ValueError("passed must be a boolean")
        scenarios = self.behavioral_scenarios(task_id)
        scenario = next(
            (item for item in scenarios if str(item.get("id", "")) == scenario_id),
            None,
        )
        if scenario is None:
            raise StateError(f"Unknown behavioral scenario: {scenario_id}")
        verification_status = str(
            scenario.get("verification_status", "")
        ).strip().lower()
        # Human acceptance is evidence, not a way to rewrite an automated
        # result.  Require the generator to explicitly classify the scenario
        # as manual; missing metadata is fail-closed rather than implicitly
        # trusted.
        if verification_status != "manual":
            raise StateError(
                "Only behavioral scenarios explicitly marked verification_status=manual "
                "can receive manual acceptance results"
            )
        evidence_ref = str(evidence_ref).strip()
        if str(scenario.get("kind", "")).strip().lower() in {
            "cross_layer_execution",
            "behavioral_readback",
        } and not evidence_ref:
            raise StateError(
                "Cross-layer and behavioral readback outcomes require an evidence_ref"
            )
        scenario_sha256 = behavioral_scenario_sha256(scenario)
        with self.transaction() as connection:
            self._insert_event(
                connection,
                task_id,
                "behavioral_scenario_result",
                {
                    "scenario_id": scenario_id,
                    "passed": bool(passed),
                    "note": note,
                    "evidence_ref": evidence_ref,
                    "result_protocol": BEHAVIORAL_SCENARIO_RESULT_PROTOCOL,
                    "generation_sequence": max(
                        (
                            int(event.get("sequence", 0) or 0)
                            for event in self.list_events(task_id)
                            if event.get("event_type")
                            == "behavioral_scenarios_generated"
                        ),
                        default=0,
                    ),
                    "scenario_sha256": scenario_sha256,
                },
                _now(),
            )
            if not passed and task["state"] == RuntimeState.COMPLETE.value:
                summary = note or str(scenario.get("scenario", "")).strip()
                if not summary:
                    summary = f"Behavioral scenario {scenario_id} failed"
                defect_id = str(uuid.uuid4())
                source = _scenario_defect_source(scenario)
                cursor = connection.execute(
                    "INSERT OR IGNORE INTO post_completion_defects"
                    "(id, task_id, scenario_id, summary, source, severity, resolved, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (defect_id, task_id, scenario_id, summary, source, "high", 0, _now()),
                )
                if cursor.rowcount == 1:
                    self._insert_event(
                        connection,
                        task_id,
                        "post_completion_defect_recorded",
                        {
                            "defect_id": defect_id,
                            "scenario_id": scenario_id,
                            "source": source,
                            "severity": "high",
                            "resolved": False,
                        },
                        _now(),
                    )
            else:
                cursor = connection.execute(
                    "UPDATE post_completion_defects SET resolved = 1 "
                    "WHERE task_id = ? AND scenario_id = ? AND resolved = 0",
                    (task_id, scenario_id),
                )
                if cursor.rowcount:
                    self._insert_event(
                        connection,
                        task_id,
                        "post_completion_defect_resolved",
                        {
                            "scenario_id": scenario_id,
                            "resolution": "behavioral scenario passed",
                        },
                        _now(),
                    )
        if task["state"] == RuntimeState.ACCEPTANCE_PENDING.value and not passed:
            self.transition(
                task_id,
                RuntimeState.ACCEPTANCE_PENDING,
                RuntimeState.BLOCKED,
                {
                    "reason": "Behavioral acceptance scenario failed",
                    "scenario_id": scenario_id,
                    "acceptance": "manual scenario failed; implementation must be revisited",
                },
            )

    def increment_retries(self, task_id: str) -> int:
        with self.transaction() as connection:
            connection.execute(
                "UPDATE tasks SET retries = retries + 1, updated_at = ? WHERE id = ?",
                (_now(), task_id),
            )
            row = connection.execute("SELECT retries FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if row is None:
                raise StateError(f"Unknown task: {task_id}")
            return int(row["retries"])

    def record_evidence(
        self,
        task_id: str,
        kind: EvidenceKind,
        reason: str,
        *,
        path: str | None = None,
        file_hash: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        evidence_id = str(uuid.uuid4())
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO evidence(id, task_id, kind, path, file_hash, reason, metadata_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    evidence_id,
                    task_id,
                    kind.value,
                    path,
                    file_hash,
                    reason,
                    _json(metadata or {}),
                    _now(),
                ),
            )
        return evidence_id

    def list_evidence(self, task_id: str) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            "SELECT * FROM evidence WHERE task_id = ? ORDER BY created_at", (task_id,)
        ).fetchall()
        return [_json_row(row, "metadata_json") for row in rows]

    def save_plan(self, task_id: str, plan: Plan) -> str:
        plan_id = str(uuid.uuid4())
        with self.transaction() as connection:
            specification_record = self._latest_change_specification_record(
                connection, task_id
            )
            stored_plan = plan
            if specification_record is not None:
                if plan.change_specification_binding is not None:
                    binding_errors = validate_implementation_plan_binding(
                        plan,
                        specification_record,
                    )
                    if binding_errors:
                        raise StateError("; ".join(binding_errors))
                stored_plan = bind_implementation_plan(plan, specification_record)
            elif plan.change_specification_binding is not None:
                raise StateError(
                    "Implementation Plan is bound to an unavailable Change Specification"
                )
            row = connection.execute(
                "SELECT COALESCE(MAX(version), 0) + 1 AS version FROM plans WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            version = int(row["version"])
            connection.execute(
                "INSERT INTO plans(id, task_id, version, plan_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (plan_id, task_id, version, _json(stored_plan.to_dict()), _now()),
            )
            self._insert_event(
                connection,
                task_id,
                "plan_saved",
                {
                    "plan_id": plan_id,
                    "version": version,
                    "change_specification_binding": (
                        stored_plan.change_specification_binding.to_dict()
                        if stored_plan.change_specification_binding is not None
                        else None
                    ),
                },
                _now(),
            )
        return plan_id

    def save_understanding(self, task_id: str, artifact: dict[str, Any]) -> str:
        artifact_id = str(uuid.uuid4())
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT COALESCE(MAX(version), 0) + 1 AS version "
                "FROM understanding_artifacts WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            version = int(row["version"])
            connection.execute(
                "INSERT INTO understanding_artifacts"
                "(id, task_id, version, verified, artifact_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    artifact_id,
                    task_id,
                    version,
                    int(bool(artifact.get("verified"))),
                    _json(artifact),
                    _now(),
                ),
            )
            self._insert_event(
                connection,
                task_id,
                "understanding_evaluated",
                {
                    "artifact_id": artifact_id,
                    "version": version,
                    "verified": bool(artifact.get("verified")),
                    "unknowns": list(artifact.get("unknowns", [])),
                    "blocking_unknowns": list(
                        artifact.get("blocking_unknowns", artifact.get("unknowns", []))
                    ),
                },
                _now(),
            )
        return artifact_id

    def latest_understanding(self, task_id: str) -> dict[str, Any] | None:
        row = self._connection.execute(
            "SELECT id, version, verified, artifact_json, created_at "
            "FROM understanding_artifacts WHERE task_id = ? "
            "ORDER BY version DESC LIMIT 1",
            (task_id,),
        ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["verified"] = bool(result["verified"])
        result["artifact"] = json.loads(result.pop("artifact_json"))
        return result

    def invalidate_understanding(self, task_id: str, reason: str) -> str | None:
        latest = self.latest_understanding(task_id)
        if latest is None:
            return None
        artifact = dict(latest["artifact"])
        artifact["verified"] = False
        artifact["verification_note"] = f"Invalidated after {reason}"
        unknowns = list(artifact.get("unknowns", []))
        if reason not in unknowns:
            unknowns.append(reason)
        artifact["unknowns"] = unknowns
        return self.save_understanding(task_id, artifact)

    def save_change_specification(self, task_id: str, specification: dict[str, Any]) -> str:
        """Persist the implementation contract alongside the understanding artifact."""
        specification_id = str(uuid.uuid4())
        with self.transaction() as connection:
            parsed_specification = ChangeSpecification.from_dict(specification)
            understanding_row = connection.execute(
                "SELECT id, version, verified, artifact_json, created_at "
                "FROM understanding_artifacts WHERE task_id = ? "
                "ORDER BY version DESC LIMIT 1",
                (task_id,),
            ).fetchone()
            understanding_binding: dict[str, Any] | None = None
            if understanding_row is not None:
                understanding_record = dict(understanding_row)
                understanding_record["verified"] = bool(
                    understanding_record["verified"]
                )
                understanding_record["artifact"] = json.loads(
                    understanding_record.pop("artifact_json")
                )
                if parsed_specification.understanding_artifact_binding is not None:
                    binding_errors = validate_change_specification_binding(
                        parsed_specification,
                        understanding_record,
                    )
                    if binding_errors:
                        raise StateError("; ".join(binding_errors))
                parsed_specification = bind_change_specification(
                    parsed_specification,
                    understanding_record,
                )
                understanding_binding = (
                    parsed_specification.understanding_artifact_binding.to_dict()
                    if parsed_specification.understanding_artifact_binding is not None
                    else None
                )
            elif parsed_specification.understanding_artifact_binding is not None:
                raise StateError(
                    "Change Specification is bound to an unavailable Understanding Artifact"
                )
            row = connection.execute(
                "SELECT COALESCE(MAX(version), 0) + 1 AS version "
                "FROM change_specifications WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            version = int(row["version"])
            connection.execute(
                "INSERT INTO change_specifications"
                "(id, task_id, version, specification_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (
                    specification_id,
                    task_id,
                    version,
                    _json(parsed_specification.to_dict()),
                    _now(),
                ),
            )
            self._insert_event(
                connection,
                task_id,
                "change_specification_saved",
                {
                    "specification_id": specification_id,
                    "version": version,
                    "understanding_artifact_binding": understanding_binding,
                },
                _now(),
            )
        return specification_id

    def latest_change_specification(self, task_id: str) -> dict[str, Any] | None:
        row = self._connection.execute(
            "SELECT id, version, specification_json, created_at "
            "FROM change_specifications WHERE task_id = ? "
            "ORDER BY version DESC LIMIT 1",
            (task_id,),
        ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["specification"] = json.loads(result.pop("specification_json"))
        return result

    def list_change_specifications(self, task_id: str) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            "SELECT id, version, specification_json, created_at "
            "FROM change_specifications WHERE task_id = ? ORDER BY version",
            (task_id,),
        ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["specification"] = json.loads(item.pop("specification_json"))
            result.append(item)
        return result

    def load_plan(self, plan_id: str) -> Plan:
        row = self._connection.execute("SELECT plan_json FROM plans WHERE id = ?", (plan_id,)).fetchone()
        if row is None:
            raise StateError(f"Unknown plan: {plan_id}")
        return Plan.from_dict(json.loads(row["plan_json"]))

    def latest_plan(self, task_id: str) -> Plan | None:
        row = self._connection.execute(
            "SELECT plan_json FROM plans WHERE task_id = ? ORDER BY version DESC LIMIT 1",
            (task_id,),
        ).fetchone()
        return Plan.from_dict(json.loads(row["plan_json"])) if row else None

    def list_plans(self, task_id: str) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            "SELECT id, version, plan_json, created_at FROM plans "
            "WHERE task_id = ? ORDER BY version",
            (task_id,),
        ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["plan"] = json.loads(item.pop("plan_json"))
            result.append(item)
        return result

    def applied_plans(self, task_id: str) -> list[Plan]:
        """Return only plans that produced currently applied changesets."""

        return [
            Plan.from_dict(record["plan"])
            for record in self.applied_plan_records(task_id)
        ]

    def applied_plan_records(self, task_id: str) -> list[dict[str, Any]]:
        """Return persisted identities for plans with currently applied changesets."""

        rows = self._connection.execute(
            "SELECT DISTINCT p.id, p.version, p.plan_json, p.created_at "
            "FROM plans p "
            "JOIN write_permits w ON w.plan_id = p.id "
            "JOIN changesets c ON c.permit_id = w.id "
            "WHERE p.task_id = ? AND c.status = 'applied' "
            "ORDER BY p.version",
            (task_id,),
        ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["plan"] = json.loads(item.pop("plan_json"))
            result.append(item)
        return result

    def issue_permit(
        self,
        task_id: str,
        plan_id: str,
        allowed_paths: Sequence[str],
        base_hashes: dict[str, str | None],
        max_files: int,
        max_lines: int,
        expires_at: str,
        required_paths: Sequence[str] = (),
        forbidden_paths: Sequence[str] = (),
    ) -> str:
        permit_id = str(uuid.uuid4())
        with self.transaction() as connection:
            binding_errors = self._plan_specification_binding_errors(
                connection,
                task_id,
                plan_id,
            )
            if binding_errors:
                raise PolicyError("; ".join(binding_errors))
            connection.execute(
                "INSERT INTO write_permits(id, task_id, plan_id, allowed_paths_json, required_paths_json, "
                "forbidden_paths_json, base_hashes_json, max_files, max_lines, expires_at, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    permit_id,
                    task_id,
                    plan_id,
                    _json(list(allowed_paths)),
                    _json(list(required_paths)),
                    _json(list(forbidden_paths)),
                    _json(base_hashes),
                    max_files,
                    max_lines,
                    expires_at,
                    _now(),
                ),
            )
            self._insert_event(
                connection,
                task_id,
                "write_permit_issued",
                {
                    "permit_id": permit_id,
                    "paths": list(allowed_paths),
                    "required_paths": list(required_paths),
                    "forbidden_paths": list(forbidden_paths),
                    "expires_at": expires_at,
                },
                _now(),
            )
        return permit_id

    def get_permit(self, permit_id: str) -> dict[str, Any]:
        row = self._connection.execute(
            "SELECT * FROM write_permits WHERE id = ?", (permit_id,)
        ).fetchone()
        if row is None:
            raise PolicyError(f"Unknown write permit: {permit_id}")
        result = dict(row)
        result["allowed_paths"] = json.loads(result.pop("allowed_paths_json"))
        result["required_paths"] = json.loads(result.pop("required_paths_json"))
        result["forbidden_paths"] = json.loads(result.pop("forbidden_paths_json"))
        result["base_hashes"] = json.loads(result.pop("base_hashes_json"))
        return result

    def prepare_changeset(
        self,
        task_id: str,
        permit_id: str,
        patch_text: str,
        snapshots: Sequence[FileSnapshot],
        additions: int,
        deletions: int,
    ) -> str:
        changeset_id = str(uuid.uuid4())
        now = _now()
        with self.transaction() as connection:
            permit = connection.execute(
                "SELECT * FROM write_permits WHERE id = ? AND task_id = ?",
                (permit_id, task_id),
            ).fetchone()
            if permit is None:
                raise PolicyError("Write permit does not belong to this task")
            if permit["consumed_at"] or permit["revoked_at"]:
                raise PolicyError("Write permit has already been consumed or revoked")
            if permit["expires_at"] <= now:
                raise PolicyError("Write permit has expired")
            binding_errors = self._plan_specification_binding_errors(
                connection,
                task_id,
                str(permit["plan_id"]),
            )
            if binding_errors:
                raise PolicyError(
                    "Write permit is stale because its Implementation Plan is not bound "
                    "to the current Change Specification: "
                    + "; ".join(binding_errors)
                )
            connection.execute(
                "UPDATE write_permits SET consumed_at = ? WHERE id = ?", (now, permit_id)
            )
            connection.execute(
                "INSERT INTO changesets(id, task_id, permit_id, patch_text, changed_files, additions, "
                "deletions, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    changeset_id,
                    task_id,
                    permit_id,
                    patch_text,
                    len(snapshots),
                    additions,
                    deletions,
                    "prepared",
                    now,
                    now,
                ),
            )
            connection.executemany(
                "INSERT INTO file_versions(changeset_id, path, existed_before, pre_hash, pre_content, pre_mode) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        changeset_id,
                        snapshot.path,
                        int(snapshot.exists),
                        snapshot.sha256,
                        snapshot.content,
                        snapshot.mode,
                    )
                    for snapshot in snapshots
                ],
            )
            self._insert_event(
                connection,
                task_id,
                "changeset_prepared",
                {"changeset_id": changeset_id, "permit_id": permit_id},
                now,
            )
        return changeset_id

    @staticmethod
    def _latest_change_specification_record(
        connection: sqlite3.Connection,
        task_id: str,
    ) -> dict[str, Any] | None:
        row = connection.execute(
            "SELECT id, version, specification_json, created_at "
            "FROM change_specifications WHERE task_id = ? "
            "ORDER BY version DESC LIMIT 1",
            (task_id,),
        ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["specification"] = json.loads(result.pop("specification_json"))
        return result

    @classmethod
    def _plan_specification_binding_errors(
        cls,
        connection: sqlite3.Connection,
        task_id: str,
        plan_id: str,
    ) -> tuple[str, ...]:
        plan_row = connection.execute(
            "SELECT task_id, plan_json FROM plans WHERE id = ?",
            (plan_id,),
        ).fetchone()
        if plan_row is None:
            return ("Write permit references an unknown Implementation Plan",)
        if str(plan_row["task_id"]) != task_id:
            return ("Implementation Plan belongs to another task",)
        try:
            plan = Plan.from_dict(json.loads(plan_row["plan_json"]))
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            return (f"Implementation Plan is invalid: {exc}",)
        specification_record = cls._latest_change_specification_record(
            connection, task_id
        )
        return validate_implementation_plan_binding(
            plan,
            specification_record,
            required=specification_record is not None,
        )

    def mark_changeset_applied(self, changeset_id: str, post_hashes: dict[str, str]) -> None:
        now = _now()
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT task_id FROM changesets WHERE id = ? AND status = 'prepared'", (changeset_id,)
            ).fetchone()
            if row is None:
                raise StateError(f"Changeset is not prepared: {changeset_id}")
            for path, post_hash in post_hashes.items():
                connection.execute(
                    "UPDATE file_versions SET post_hash = ? WHERE changeset_id = ? AND path = ?",
                    (post_hash, changeset_id, path),
                )
            connection.execute(
                "UPDATE changesets SET status = 'applied', updated_at = ? WHERE id = ?",
                (now, changeset_id),
            )
            self._insert_event(
                connection,
                row["task_id"],
                "changeset_applied",
                {"changeset_id": changeset_id, "paths": list(post_hashes)},
                now,
            )

    def mark_changeset_failed(self, changeset_id: str, error: str) -> None:
        with self.transaction() as connection:
            connection.execute(
                "UPDATE changesets SET status = 'failed', error = ?, updated_at = ? WHERE id = ?",
                (error, _now(), changeset_id),
            )

    def latest_applied_changeset(self, task_id: str) -> dict[str, Any] | None:
        row = self._connection.execute(
            "SELECT * FROM changesets WHERE task_id = ? AND status = 'applied' "
            "ORDER BY created_at DESC LIMIT 1",
            (task_id,),
        ).fetchone()
        return dict(row) if row else None

    def applied_changesets(self, task_id: str) -> list[dict[str, Any]]:
        """Return active changesets in application order.

        ``rowid`` is used as a deterministic tie-breaker because several
        changesets can share the same timestamp on fast local repair loops.
        """
        rows = self._connection.execute(
            "SELECT * FROM changesets WHERE task_id = ? AND status = 'applied' "
            "ORDER BY created_at, rowid",
            (task_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def changeset_files(self, changeset_id: str) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            "SELECT * FROM file_versions WHERE changeset_id = ? ORDER BY path", (changeset_id,)
        ).fetchall()
        return [dict(row) for row in rows]

    def mark_changeset_undone(self, changeset_id: str) -> None:
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT task_id FROM changesets WHERE id = ? AND status = 'applied'", (changeset_id,)
            ).fetchone()
            if row is None:
                raise StateError(f"Changeset is not applied: {changeset_id}")
            connection.execute(
                "UPDATE changesets SET status = 'undone', updated_at = ? WHERE id = ?",
                (_now(), changeset_id),
            )
            self._insert_event(
                connection,
                row["task_id"],
                "changeset_undone",
                {"changeset_id": changeset_id},
                _now(),
            )

    def list_changesets(self, task_id: str) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            "SELECT * FROM changesets WHERE task_id = ? ORDER BY created_at", (task_id,)
        ).fetchall()
        return [dict(row) for row in rows]

    def applied_change_bundle(self, task_id: str) -> dict[str, Any]:
        changesets = self._connection.execute(
            "SELECT * FROM changesets WHERE task_id = ? AND status = 'applied' "
            "ORDER BY created_at, rowid",
            (task_id,),
        ).fetchall()
        paths: set[str] = set()
        patch_parts: list[str] = []
        additions = 0
        deletions = 0
        ids: list[str] = []
        for row in changesets:
            ids.append(row["id"])
            additions += int(row["additions"])
            deletions += int(row["deletions"])
            patch_parts.append(row["patch_text"])
            file_rows = self._connection.execute(
                "SELECT path FROM file_versions WHERE changeset_id = ?", (row["id"],)
            ).fetchall()
            paths.update(item["path"] for item in file_rows)
        return {
            "changeset_ids": ids,
            "paths": sorted(paths),
            "patch_sequence": "\n".join(patch_parts),
            "additions": additions,
            "deletions": deletions,
        }

    def record_verification(
        self,
        task_id: str,
        changeset_id: str | None,
        passed: bool,
        result: dict[str, Any],
    ) -> str:
        run_id = str(uuid.uuid4())
        result = {**result, "verification_run_id": run_id}
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO verification_runs(id, task_id, changeset_id, passed, result_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, task_id, changeset_id, int(passed), _json(result), _now()),
            )
            self._insert_event(
                connection,
                task_id,
                "verification_completed",
                {"run_id": run_id, "passed": passed},
                _now(),
            )
        return run_id

    def list_verifications(self, task_id: str) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            "SELECT * FROM verification_runs WHERE task_id = ? ORDER BY created_at, rowid",
            (task_id,),
        ).fetchall()
        return [_json_row(row, "result_json") for row in rows]

    def record_post_completion_defect(
        self,
        task_id: str,
        summary: str,
        *,
        source: str = "manual",
        severity: str = "medium",
        resolved: bool = False,
    ) -> str:
        task = self.get_task(task_id)
        if task["state"] != RuntimeState.COMPLETE.value:
            raise StateError(
                "Post-completion defects can only be recorded after a task reaches complete"
            )
        summary = str(summary).strip()
        source = str(source).strip().lower()
        severity = str(severity).strip().lower()
        if not summary:
            raise ValueError("defect summary cannot be empty")
        if source not in {"manual", "frontend", "api", "integration", "production"}:
            raise ValueError("unsupported defect source")
        if severity not in {"low", "medium", "high", "critical"}:
            raise ValueError("unsupported defect severity")
        defect_id = str(uuid.uuid4())
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO post_completion_defects"
                "(id, task_id, summary, source, severity, resolved, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (defect_id, task_id, summary, source, severity, int(resolved), _now()),
            )
            self._insert_event(
                connection,
                task_id,
                "post_completion_defect_recorded",
                {
                    "defect_id": defect_id,
                    "source": source,
                    "severity": severity,
                    "resolved": resolved,
                },
                _now(),
            )
        return defect_id

    def resolve_post_completion_defect(
        self,
        task_id: str,
        defect_id: str,
        resolution: str,
    ) -> None:
        """Mark a previously reported manual defect resolved after repair.

        Resolution is an explicit lifecycle event.  It does not by itself make
        the task fully verified; the normal acceptance summary and review gates
        still decide whether the task can be trusted again.
        """
        task = self.get_task(task_id)
        if task["state"] != RuntimeState.COMPLETE.value:
            raise StateError(
                "Post-completion defects can only be resolved after a task reaches complete"
            )
        defect_id = str(defect_id).strip()
        resolution = str(resolution).strip()
        if not defect_id:
            raise ValueError("defect_id cannot be empty")
        if not resolution:
            raise ValueError("resolution cannot be empty")
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT resolved FROM post_completion_defects "
                "WHERE id = ? AND task_id = ?",
                (defect_id, task_id),
            ).fetchone()
            if row is None:
                raise StateError(f"Unknown post-completion defect: {defect_id}")
            if bool(row["resolved"]):
                return
            connection.execute(
                "UPDATE post_completion_defects SET resolved = 1 "
                "WHERE id = ? AND task_id = ?",
                (defect_id, task_id),
            )
            self._insert_event(
                connection,
                task_id,
                "post_completion_defect_resolved",
                {
                    "defect_id": defect_id,
                    "resolution": resolution,
                },
                _now(),
            )

    def list_post_completion_defects(self, task_id: str) -> list[dict[str, Any]]:
        self.get_task(task_id)
        rows = self._connection.execute(
            "SELECT * FROM post_completion_defects WHERE task_id = ? ORDER BY created_at",
            (task_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def count_post_completion_defects(self, task_id: str | None = None) -> int:
        if task_id is None:
            row = self._connection.execute(
                "SELECT COUNT(*) AS count FROM post_completion_defects"
            ).fetchone()
        else:
            row = self._connection.execute(
                "SELECT COUNT(*) AS count FROM post_completion_defects WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        return int(row["count"])

    def has_unresolved_post_completion_defect(self, task_id: str) -> bool:
        """Return whether a completed task has a defect still disproving its result.

        This small query is used by project memory retrieval.  A task that was
        later shown to be wrong must not continue to seed future investigations
        until every recorded defect has been resolved.
        """
        self.get_task(task_id)
        row = self._connection.execute(
            "SELECT 1 FROM post_completion_defects "
            "WHERE task_id = ? AND resolved = 0 LIMIT 1",
            (task_id,),
        ).fetchone()
        return row is not None

    def record_experience(
        self,
        *,
        task_id: str | None,
        outcome: str,
        summary: str,
        paths: Sequence[str] = (),
        symbols: Sequence[str] = (),
        failure: str | None = None,
        resolution: str | None = None,
        confidence: float,
        human_modified: bool = False,
        path_hashes: dict[str, str | None] | None = None,
    ) -> str:
        experience_id = str(uuid.uuid4())
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO experiences(id, task_id, outcome, summary, paths_json, symbols_json, "
                "failure, resolution, confidence, human_modified, path_hashes_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    experience_id,
                    task_id,
                    outcome,
                    summary,
                    _json(list(paths)),
                    _json(list(symbols)),
                    failure,
                    resolution,
                    float(confidence),
                    int(human_modified),
                    _json(path_hashes or {}),
                    _now(),
                ),
            )
            if task_id:
                self._insert_event(
                    connection,
                    task_id,
                    "experience_recorded",
                    {
                        "experience_id": experience_id,
                        "outcome": outcome,
                        "confidence": confidence,
                        "human_modified": human_modified,
                    },
                    _now(),
                )
        return experience_id

    def record_project_fact(
        self,
        *,
        task_id: str | None,
        fact_type: str,
        subject: str,
        predicate: str,
        object_: str,
        evidence: dict[str, Any] | list[dict[str, Any]],
        path_hashes: dict[str, str] | None = None,
        derivation_version: str = "",
        understanding_version: int = 0,
        confidence: float = 0.7,
    ) -> str:
        fact_id = str(uuid.uuid4())
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO project_facts(id, task_id, fact_type, subject, predicate, object, "
                "evidence_json, path_hashes_json, derivation_version, understanding_version, "
                "confidence, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    fact_id,
                    task_id,
                    str(fact_type),
                    str(subject),
                    str(predicate),
                    str(object_),
                    _json(evidence),
                    _json(path_hashes or {}),
                    str(derivation_version),
                    int(understanding_version),
                    float(confidence),
                    _now(),
                ),
            )
            if task_id:
                self._insert_event(
                    connection,
                    task_id,
                    "project_fact_recorded",
                    {"fact_id": fact_id, "subject": subject, "predicate": predicate, "object": object_},
                    _now(),
                )
        return fact_id

    def list_project_facts(self, limit: int = 500) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            "SELECT * FROM project_facts WHERE invalidated_at IS NULL "
            "ORDER BY confidence DESC, created_at DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["evidence"] = json.loads(item.pop("evidence_json"))
            item["path_hashes"] = json.loads(item.pop("path_hashes_json", "{}"))
            results.append(item)
        return results

    def invalidate_project_fact(self, fact_id: str) -> None:
        with self.transaction() as connection:
            connection.execute(
                "UPDATE project_facts SET invalidated_at = ? WHERE id = ?",
                (_now(), fact_id),
            )

    def list_experiences(self, limit: int = 500) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            "SELECT * FROM experiences ORDER BY human_modified DESC, confidence DESC, created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["paths"] = json.loads(item.pop("paths_json"))
            item["symbols"] = json.loads(item.pop("symbols_json"))
            item["path_hashes"] = json.loads(item.pop("path_hashes_json", "{}"))
            item["human_modified"] = bool(item["human_modified"])
            results.append(item)
        return results

    @staticmethod
    def _insert_event(
        connection: sqlite3.Connection,
        task_id: str,
        event_type: str,
        payload: dict[str, Any],
        created_at: str,
    ) -> None:
        connection.execute(
            "INSERT INTO events(task_id, event_type, payload_json, created_at) VALUES (?, ?, ?, ?)",
            (task_id, event_type, _json(payload), created_at),
        )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _empty_model_usage() -> dict[str, Any]:
    return {
        "calls": 0,
        "completed_calls": 0,
        "failed_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "prompt_cache_hit_tokens": 0,
        "prompt_cache_miss_tokens": 0,
        "reasoning_tokens": 0,
        "prompt_cache_hit_tokens_unavailable_calls": 0,
        "prompt_cache_miss_tokens_unavailable_calls": 0,
        "reasoning_tokens_unavailable_calls": 0,
        "latency_ms": 0.0,
        "usage_unavailable_calls": 0,
        "latency_unavailable_calls": 0,
        "cache_hits": 0,
    }


def _add_model_usage_event(
    aggregate: dict[str, Any], event_type: str, payload: dict[str, Any]
) -> None:
    aggregate["calls"] += 1
    if event_type == "model_call_completed":
        aggregate["completed_calls"] += 1
    else:
        aggregate["failed_calls"] += 1
    usage = payload.get("usage", {})
    cache_hit_tokens: int | None = None
    cache_miss_tokens: int | None = None
    reasoning_tokens: int | None = None
    if isinstance(usage, dict):
        aggregate["prompt_tokens"] += _nonnegative_int(usage.get("prompt_tokens"))
        aggregate["completion_tokens"] += _nonnegative_int(
            usage.get("completion_tokens")
        )
        prompt_details = usage.get("prompt_tokens_details")
        completion_details = usage.get("completion_tokens_details")
        input_details = usage.get("input_tokens_details")
        output_details = usage.get("output_tokens_details")
        if not isinstance(prompt_details, dict):
            prompt_details = {}
        if not isinstance(completion_details, dict):
            completion_details = {}
        if not isinstance(input_details, dict):
            input_details = {}
        if not isinstance(output_details, dict):
            output_details = {}
        # These fields describe subsets of the existing token totals. Alias
        # values must not be added twice, and an explicit zero is authoritative.
        # Missing provider details remain unavailable; do not derive billed
        # misses or reasoning output from the overall input/output count.
        cache_hit_tokens = _reported_token_count(
            usage.get("prompt_cache_hit_tokens"),
            usage.get("cached_tokens"),
            prompt_details.get("cached_tokens"),
            input_details.get("cached_tokens"),
            usage.get("cache_read_input_tokens"),
        )
        cache_miss_tokens = _reported_token_count(
            usage.get("prompt_cache_miss_tokens"),
            usage.get("cache_miss_tokens"),
        )
        reasoning_tokens = _reported_token_count(
            usage.get("reasoning_tokens"),
            completion_details.get("reasoning_tokens"),
            output_details.get("reasoning_tokens"),
        )
    for field, value in (
        ("prompt_cache_hit_tokens", cache_hit_tokens),
        ("prompt_cache_miss_tokens", cache_miss_tokens),
        ("reasoning_tokens", reasoning_tokens),
    ):
        if value is None:
            aggregate[field + "_unavailable_calls"] += 1
        else:
            aggregate[field] += value
    if payload.get("usage_source") != "provider_response":
        aggregate["usage_unavailable_calls"] += 1
    latency = payload.get("latency_ms")
    if (
        isinstance(latency, (int, float))
        and not isinstance(latency, bool)
        and latency >= 0
    ):
        aggregate["latency_ms"] += float(latency)
    else:
        aggregate["latency_unavailable_calls"] += 1
    if payload.get("cache_hit") is True or (cache_hit_tokens or 0) > 0:
        aggregate["cache_hits"] += 1


def _nonnegative_int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _reported_token_count(*values: Any) -> int | None:
    for value in values:
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def _scenario_defect_source(scenario: dict[str, Any]) -> str:
    kind = str(scenario.get("kind", "")).strip().lower()
    return {
        "api": "api",
        "test": "integration",
        "event": "integration",
    }.get(kind, "manual")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _json_row(row: sqlite3.Row, field: str) -> dict[str, Any]:
    result = dict(row)
    result[field.removesuffix("_json")] = json.loads(result.pop(field))
    return result


def ensure_safe_storage_path(
    target: str | Path,
    project_root: str | Path,
    storage_root: str | Path,
    *,
    allow_external: bool = False,
) -> Path:
    """Reject storage paths that escape through symlinks or Windows reparse points."""

    project = Path(os.path.abspath(project_root))
    storage = Path(os.path.abspath(storage_root))
    candidate = Path(os.path.abspath(target))
    if not allow_external:
        _require_lexically_within(storage, project, "storage directory")
    _require_lexically_within(candidate, storage, "storage path")

    current = storage
    _reject_link_or_reparse(project)
    _reject_link_or_reparse(current)
    relative = Path(os.path.relpath(candidate, storage))
    for part in relative.parts:
        current /= part
        _reject_link_or_reparse(current)

    resolved_project = project.resolve(strict=False)
    resolved_storage = storage.resolve(strict=False)
    resolved_candidate = candidate.resolve(strict=False)
    if not allow_external:
        _require_lexically_within(resolved_storage, resolved_project, "resolved storage directory")
    _require_lexically_within(resolved_candidate, resolved_storage, "resolved storage path")
    return candidate


def _require_lexically_within(candidate: Path, root: Path, label: str) -> None:
    try:
        common = os.path.commonpath((str(candidate), str(root)))
    except ValueError as exc:
        raise PolicyError(f"Unsafe {label}: {candidate}") from exc
    if os.path.normcase(common) != os.path.normcase(str(root)):
        raise PolicyError(f"Unsafe {label} outside {root}: {candidate}")


def _reject_link_or_reparse(path: Path) -> None:
    try:
        metadata = os.lstat(path)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise PolicyError(f"Cannot inspect storage path {path}: {exc}") from exc
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    file_attributes = int(getattr(metadata, "st_file_attributes", 0))
    if stat.S_ISLNK(metadata.st_mode) or file_attributes & reparse_flag:
        raise PolicyError(f"Storage path cannot contain a symlink or reparse point: {path}")
    if stat.S_ISREG(metadata.st_mode) and metadata.st_nlink > 1:
        raise PolicyError(f"Storage path cannot contain a hard-linked file: {path}")

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Sequence

from myagent.domain import Plan, RuntimeState
from myagent.errors import StateError
from myagent.index_records import CODE_INDEX_DERIVATION_VERSION
from myagent.storage import TaskStore


class ExperienceStore:
    def __init__(self, store: TaskStore) -> None:
        self.store = store
        self.project_root = Path(getattr(store, "project_root", ".")).resolve()

    def retrieve(
        self,
        query: str = "",
        *,
        paths: Sequence[str] = (),
        symbols: Sequence[str] = (),
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        requested_paths = {path.lower().replace("\\", "/") for path in paths}
        requested_symbols = {symbol.lower() for symbol in symbols}
        tokens = _tokens(query)
        ranked: list[tuple[float, dict[str, Any]]] = []
        unresolved_tasks: set[str] = set()
        checked_tasks: set[str] = set()
        for item in self.store.list_experiences():
            if not self._is_fresh(item):
                continue
            task_id = str(item.get("task_id") or "").strip()
            if task_id and task_id not in checked_tasks:
                checked_tasks.add(task_id)
                if self.store.has_unresolved_post_completion_defect(task_id):
                    unresolved_tasks.add(task_id)
            if task_id and task_id in unresolved_tasks:
                continue
            score = 0.0
            item_paths = {str(path).lower().replace("\\", "/") for path in item["paths"]}
            item_symbols = {str(symbol).lower() for symbol in item["symbols"]}
            score += 100.0 * len(requested_symbols & item_symbols)
            score += 60.0 * len(requested_paths & item_paths)
            score += 15.0 * sum(
                any(path.startswith(parent.rsplit("/", 1)[0] + "/") for path in item_paths)
                for parent in requested_paths
                if "/" in parent
            )
            haystack = " ".join(
                str(value or "")
                for value in (item["summary"], item["failure"], item["resolution"])
            ).lower()
            score += 2.0 * sum(token in haystack for token in tokens)
            if item["human_modified"]:
                score += 20.0
            score *= max(0.1, float(item["confidence"]))
            if score > 0:
                ranked.append((score, item))
        ranked.sort(key=lambda pair: (pair[0], pair[1]["created_at"]), reverse=True)
        return [dict(item, retrieval_score=score) for score, item in ranked[:limit]]

    def _is_fresh(self, item: dict[str, Any]) -> bool:
        """Reject experience records whose source files changed after recording.

        Legacy records have no hashes and remain available as explicitly weaker
        advisory memory. Fresh records are fail-closed when a tracked file is
        missing, unreadable, or no longer matches its recorded digest.
        """
        raw_hashes = item.get("path_hashes", {})
        if not isinstance(raw_hashes, dict) or not raw_hashes:
            return True
        for raw_path, expected in raw_hashes.items():
            path = str(raw_path).replace("\\", "/").strip()
            if not path or not isinstance(expected, str) or not expected:
                return False
            candidate = (self.project_root / path).resolve(strict=False)
            try:
                candidate.relative_to(self.project_root)
            except ValueError:
                return False
            try:
                actual = hashlib.sha256(candidate.read_bytes()).hexdigest()
            except (OSError, ValueError):
                return False
            if actual != expected:
                return False
        return True

    def record_verified(self, task_id: str, plan: Plan) -> str:
        task = self.store.get_task(task_id)
        if task["state"] != RuntimeState.COMPLETE.value:
            raise StateError("Verified experience requires a completed task")
        manual_summary = self.store.acceptance_summary(task_id)
        if not manual_summary["acceptance_review_passed"] or (
            manual_summary["scenario_counts"]["total"]
            and manual_summary["status"] != "fully_verified"
        ):
            raise StateError("Verified experience requires completed acceptance review")
        paths, symbols = _plan_coordinates(plan)
        path_hashes = self._path_hashes(paths)
        resolution = "The planned change passed the configured verification pipeline and review."
        return self.store.record_experience(
            task_id=task_id,
            outcome="verified",
            summary=plan.summary,
            paths=paths,
            symbols=symbols,
            resolution=resolution,
            confidence=0.75,
            path_hashes=path_hashes,
        )

    def record_blocked(self, task_id: str, reason: str) -> str:
        plan = self.store.latest_plan(task_id)
        paths, symbols = _plan_coordinates(plan) if plan else ((), ())
        path_hashes = self._path_hashes(paths)
        summary = plan.summary if plan else self.store.get_task(task_id)["prompt"]
        return self.store.record_experience(
            task_id=task_id,
            outcome="blocked",
            summary=summary,
            paths=paths,
            symbols=symbols,
            failure=reason,
            confidence=0.25,
            path_hashes=path_hashes,
        )

    def record_human_lesson(self, task_id: str, lesson: str) -> str:
        plan = self.store.latest_plan(task_id)
        paths, symbols = _plan_coordinates(plan) if plan else ((), ())
        path_hashes = self._path_hashes(paths)
        summary = plan.summary if plan else self.store.get_task(task_id)["prompt"]
        return self.store.record_experience(
            task_id=task_id,
            outcome="human_correction",
            summary=summary,
            paths=paths,
            symbols=symbols,
            resolution=lesson,
            confidence=0.95,
            human_modified=True,
            path_hashes=path_hashes,
        )

    def _path_hashes(self, paths: Sequence[str]) -> dict[str, str]:
        """Capture only repository-relative regular files as memory anchors."""
        result: dict[str, str] = {}
        for raw_path in paths:
            relative = str(raw_path).replace("\\", "/").strip().strip("/")
            if not relative or relative in result:
                continue
            candidate = (self.project_root / relative).resolve(strict=False)
            try:
                candidate.relative_to(self.project_root)
                content = candidate.read_bytes()
            except (OSError, ValueError):
                continue
            result[relative] = hashlib.sha256(content).hexdigest()
        return result


class ProjectFactStore:
    """Small, hash-bound store for stable relationship facts.

    Facts are advisory navigation hints. They are only extracted from a verified
    Understanding Artifact and never participate in permission or readiness gates.
    """

    def __init__(self, store: TaskStore) -> None:
        self.store = store
        self.project_root = Path(getattr(store, "project_root", ".")).resolve()

    def record_from_artifact(self, task_id: str, artifact: dict[str, Any]) -> list[str]:
        if not isinstance(artifact, dict) or not artifact.get("verified"):
            return []
        audit = artifact.get("artifact_audit")
        if isinstance(audit, dict) and audit.get("passed") is False:
            return []
        relationships = artifact.get("critical_relationships")
        if not isinstance(relationships, list):
            return []
        latest_understanding = self.store.latest_understanding(task_id)
        if latest_understanding is not None:
            if not latest_understanding.get("verified"):
                return []
            if latest_understanding.get("artifact") != artifact:
                return []
            understanding_version = int(latest_understanding.get("version", 0) or 0)
        else:
            # Keep direct callers and pre-version databases compatible. Runtime
            # persistence always saves the verified artifact before this method,
            # so new facts receive a positive version binding.
            understanding_version = 0
        created: list[str] = []
        seen: set[tuple[str, str, str]] = set()
        for relation in relationships:
            if not isinstance(relation, dict):
                continue
            subject = str(relation.get("src_symbol", "")).strip()
            predicate = str(relation.get("edge_type", "")).strip().upper()
            object_ = str(relation.get("dst_symbol", "")).strip()
            key = (subject, predicate, object_)
            if not subject or not predicate or not object_ or key in seen:
                continue
            seen.add(key)
            if any(
                item.get("task_id") == task_id
                and item.get("subject") == subject
                and item.get("predicate") == predicate
                and item.get("object") == object_
                and int(item.get("understanding_version", 0) or 0)
                == understanding_version
                for item in self.store.list_project_facts(limit=1000)
            ):
                continue
            paths = _relation_paths(relation)
            if not paths:
                paths = _relation_paths_from_symbols(artifact, subject, object_)
            hashes = self._path_hashes(paths)
            if paths and not hashes:
                # A source-bearing relation without a current in-repository file
                # cannot be freshness-bound, so it is unsafe to persist.
                continue
            # Indexed relationships normally carry a file_path. A fact without a
            # source anchor remains visible only as low-confidence advisory data.
            confidence = 0.75 if hashes else 0.35
            created.append(
                self.store.record_project_fact(
                    task_id=task_id,
                    fact_type="relationship",
                    subject=subject,
                    predicate=predicate,
                    object_=object_,
                    evidence=relation,
                    path_hashes=hashes,
                    derivation_version=CODE_INDEX_DERIVATION_VERSION,
                    understanding_version=understanding_version,
                    confidence=confidence,
                )
            )
        return created

    def retrieve(
        self,
        query: str = "",
        *,
        subject: str = "",
        predicate: str = "",
        object_: str = "",
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        tokens = _tokens(query)
        ranked: list[tuple[float, dict[str, Any]]] = []
        unresolved_tasks: set[str] = set()
        checked_tasks: set[str] = set()
        current_understanding: dict[str, int | None] = {}
        for item in self.store.list_project_facts(limit=1000):
            if not self._is_fresh(item):
                continue
            task_id = str(item.get("task_id") or "").strip()
            understanding_version = int(item.get("understanding_version", 0) or 0)
            if task_id and understanding_version > 0:
                if task_id not in current_understanding:
                    latest = self.store.latest_understanding(task_id)
                    current_understanding[task_id] = (
                        int(latest.get("version", 0) or 0)
                        if latest and latest.get("verified")
                        else None
                    )
                if current_understanding[task_id] != understanding_version:
                    continue
            if task_id and task_id not in checked_tasks:
                checked_tasks.add(task_id)
                if self.store.has_unresolved_post_completion_defect(task_id):
                    unresolved_tasks.add(task_id)
            if task_id and task_id in unresolved_tasks:
                continue
            if subject and subject.lower() not in item["subject"].lower():
                continue
            if predicate and predicate.upper() != str(item["predicate"]).upper():
                continue
            if object_ and object_.lower() not in item["object"].lower():
                continue
            haystack = " ".join(
                (str(item.get("subject", "")), str(item.get("predicate", "")),
                 str(item.get("object", "")))
            ).lower()
            score = float(item.get("confidence", 0.1))
            score += 2.0 * sum(token in haystack for token in tokens)
            if query and score <= float(item.get("confidence", 0.1)):
                continue
            ranked.append((score, item))
        ranked.sort(key=lambda pair: (pair[0], pair[1]["created_at"]), reverse=True)
        return [dict(item, retrieval_score=score) for score, item in ranked[: max(0, int(limit))]]

    def _is_fresh(self, item: dict[str, Any]) -> bool:
        if item.get("derivation_version") != CODE_INDEX_DERIVATION_VERSION:
            return False
        raw_hashes = item.get("path_hashes", {})
        if not isinstance(raw_hashes, dict):
            return False
        for raw_path, expected in raw_hashes.items():
            relative = str(raw_path).replace("\\", "/").strip().strip("/")
            if not relative or not isinstance(expected, str) or not expected:
                return False
            candidate = (self.project_root / relative).resolve(strict=False)
            try:
                candidate.relative_to(self.project_root)
                actual = hashlib.sha256(candidate.read_bytes()).hexdigest()
            except (OSError, ValueError):
                return False
            if actual != expected:
                return False
        return True

    def _path_hashes(self, paths: Sequence[str]) -> dict[str, str]:
        result: dict[str, str] = {}
        for raw_path in paths:
            relative = str(raw_path).replace("\\", "/").strip().strip("/")
            if not relative or relative in result:
                continue
            candidate = (self.project_root / relative).resolve(strict=False)
            try:
                candidate.relative_to(self.project_root)
                result[relative] = hashlib.sha256(candidate.read_bytes()).hexdigest()
            except (OSError, ValueError):
                continue
        return result


def _relation_paths(relation: dict[str, Any]) -> tuple[str, ...]:
    return tuple(
        str(relation[key]).replace("\\", "/")
        for key in ("file_path", "src_file_path", "dst_file_path", "path")
        if str(relation.get(key, "")).strip()
    )


def _relation_paths_from_symbols(artifact: dict[str, Any], *symbols: str) -> tuple[str, ...]:
    wanted = {str(symbol) for symbol in symbols}
    paths: list[str] = []
    nodes = artifact.get("semantic_nodes", [])
    if isinstance(nodes, list):
        for node in nodes:
            if isinstance(node, dict) and str(node.get("qualified_name", "")) in wanted:
                path = str(node.get("file_path", "")).strip()
                if path:
                    paths.append(path)
    return tuple(paths)


def _plan_coordinates(plan: Plan) -> tuple[tuple[str, ...], tuple[str, ...]]:
    paths = tuple(change.path for change in plan.intended_changes)
    symbols = tuple(symbol for change in plan.intended_changes for symbol in change.symbols)
    return paths, symbols


def _tokens(value: str) -> set[str]:
    lowered = value.lower()
    words = set(re.findall(r"[a-z_][a-z0-9_.]{2,}", lowered))
    chinese_runs = re.findall(r"[\u4e00-\u9fff]{2,}", lowered)
    for run in chinese_runs:
        words.update(run[index : index + 2] for index in range(len(run) - 1))
    return words

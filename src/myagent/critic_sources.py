"""Source delivery and replay contract for independent understanding reviews."""
from __future__ import annotations

import hashlib
import json
import posixpath
import re
from typing import Any, Iterable, Sequence

from myagent.boundary_review import build_boundary_review, critic_source_read_valid
from myagent.errors import PolicyError
from myagent.workspace import FileSnapshot, Workspace, decode_text

CRITIC_SOURCE_CONTEXT_PROTOCOL = "myagent-understanding-critic-source-context-v2"
_EMPTY_DIGEST = hashlib.sha256(b"").hexdigest()


def critic_source_scope_sha256(artifact: dict[str, Any]) -> str:
    # Reuse the task/change/evidence scope already bound by boundary review.
    # Mutable verdicts and readiness flags are excluded from that contract.
    return build_boundary_review(artifact)["scope_sha256"]


def _path(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("source path must be a non-empty string")
    normalized = posixpath.normpath(value.replace("\\", "/").strip())
    if normalized in {".", ".."} or normalized.startswith(("/", "../")) or ":" in normalized:
        raise ValueError("source path must remain repository-relative")
    return normalized


def _created_paths(artifact: dict[str, Any]) -> set[str]:
    return {
        _path(item["path"])
        for item in artifact.get("change_intent", [])
        if isinstance(item, dict) and item.get("operation") == "create" and item.get("path")
    }


def _snapshot(workspace: Workspace, path: str, created: set[str]) -> FileSnapshot:
    if path in created:
        workspace.require_writable(path)
    else:
        workspace.require_readable(path)
    return workspace.snapshot(path, allow_missing=path in created)


def _identity(snapshot: FileSnapshot) -> dict[str, Any]:
    return {
        "path": snapshot.path,
        "sha256": snapshot.sha256,
        "source_state": "present" if snapshot.exists else "absent",
        "total_lines": len(decode_text(snapshot.content or b"").splitlines()),
    }


def _omission(
    workspace: Workspace, path: str, created: set[str], reason: str,
) -> dict[str, Any]:
    try:
        identity = _identity(_snapshot(workspace, path, created))
    except (OSError, PolicyError, UnicodeError):
        identity = {"path": path, "sha256": None, "source_state": "unavailable", "total_lines": None}
    return {**identity, "reason": reason}


def build_critic_source_context(
    artifact: dict[str, Any], workspace: Workspace, max_context_chars: int,
    expected_paths: Iterable[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return bounded whole-line pages and a revision-bound source inventory."""
    records: list[dict[str, Any]] = []
    pages: list[dict[str, Any]] = []
    omitted: list[dict[str, Any]] = []
    paths = sorted({_path(path) for path in expected_paths})
    remaining = max(0, max_context_chars)
    created = _created_paths(artifact)
    for path in paths:
        if remaining <= 1_200:
            omitted.append(_omission(workspace, path, created, "critic source context budget exhausted"))
            continue
        try:
            snapshot = _snapshot(workspace, path, created) if path in created else None
            if snapshot is not None and not snapshot.exists:
                content, returned_end = "", 0
            else:
                snapshot, content, returned_end = workspace.read_text_page(
                    path, max_bytes=256_000, max_chars=remaining - 1_200,
                )
        except (OSError, PolicyError, UnicodeError) as exc:
            omitted.append(_omission(workspace, path, created, str(exc)))
            continue
        identity = _identity(snapshot)
        complete = returned_end == identity["total_lines"]
        record = {
            **identity,
            "start_line": 1,
            "end_line": returned_end,
            "requested_end_line": None,
            "range_complete": complete,
            "response_truncated": not complete,
            "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            "context_role": "complete_source" if complete else "navigation",
            "payload_visible": True,
            "evidence_ref": f"critic-bootstrap:{snapshot.path}:1",
        }
        records.append({**record, "content": content})
        pages.append(record)
        remaining -= len(json.dumps(records[-1], ensure_ascii=False))
        remaining -= len(json.dumps(record, ensure_ascii=False))
    audit = {
        "protocol": CRITIC_SOURCE_CONTEXT_PROTOCOL,
        "scope_sha256": critic_source_scope_sha256(artifact),
        "required_paths": paths,
        "pages": pages,
        "omitted": omitted,
        "complete": not omitted and all(page["range_complete"] for page in pages),
        "payload_complete": not omitted,
    }
    return records, audit


def mark_critic_source_visibility(audit: dict[str, Any], bounded_payload: str) -> None:
    """Record actual visibility after request compaction."""
    payload = json.loads(bounded_payload)
    visible = {
        item.get("path")
        for item in payload.get("relevant_sources", [])
        if isinstance(item, dict) and item.get("payload_visible") is True and "content" in item
    }
    for page in audit["pages"]:
        page["payload_visible"] = page["path"] in visible
    audit["payload_complete"] = not audit["omitted"] and all(
        page["payload_visible"] for page in audit["pages"]
    )
    audit["complete"] = audit["payload_complete"] and all(
        page["range_complete"] for page in audit["pages"]
    )


def _review_ranges(
    artifact: dict[str, Any], path: str, total_lines: int,
) -> list[tuple[int, int]]:
    ranges: set[tuple[int, int]] = set()
    for field in ("entry_points", "critical_relationships"):
        for item in artifact.get(field, []):
            if not isinstance(item, dict) or not item.get("file_path"):
                continue
            if _path(item["file_path"]) != path:
                continue
            first = item.get("start_line", item.get("line"))
            last = item.get("end_line", first)
            if type(first) is int and type(last) is int and 1 <= first <= last <= total_lines:
                ranges.add((first, last))
    return sorted(ranges) or ([(1, total_lines)] if total_lines else [])


def _digest_valid(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def critic_source_call_record_valid(call: dict[str, Any]) -> bool:
    """Keep honest incomplete attempts readable without counting them as proof."""
    evidence, arguments = call.get("evidence"), call.get("arguments")
    if not isinstance(evidence, dict) or not isinstance(arguments, dict):
        return False
    first, last, total = (evidence.get(key) for key in ("start_line", "end_line", "total_lines"))
    requested_first, requested_last = arguments.get("start_line", 1), arguments.get("end_line")
    if (call.get("name") != "read_file" or evidence.get("purpose") != "read_file"
            or not isinstance(arguments.get("path"), str)
            or arguments["path"].replace("\\", "/") != evidence.get("path")
            or not all(type(value) is int for value in (first, last, total, requested_first))
            or first < 1 or total < 0 or first != requested_first
            or (requested_last is not None and (type(requested_last) is not int or requested_last < first))
            or not _digest_valid(evidence.get("file_hash"))
            or not _digest_valid(evidence.get("content_sha256"))
            or type(evidence.get("range_complete")) is not bool
            or call.get("evidence_refs") != [f"critic-read:{evidence.get('path')}:{first}"]):
        return False
    expected_end = min(requested_last if requested_last is not None else total, total)
    no_lines = last == first - 1
    if not (no_lines or 1 <= first <= last <= expected_end):
        return False
    complete = (first == 1 and total == 0) or (first <= total and last >= expected_end)
    if (evidence["range_complete"] != complete
            or (no_lines and evidence["content_sha256"] != _EMPTY_DIGEST)
            or (not complete and call.get("complete") is not False)):
        return False
    if "requested_end_line" in evidence and evidence["requested_end_line"] != requested_last:
        return False
    if "response_truncated" in evidence and evidence["response_truncated"] != (not complete):
        return False
    return True


def _inventory(
    audit: Any, artifact: dict[str, Any], expected_paths: Iterable[str],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Reject missing, duplicate, malformed, or contradictory ledger entries."""
    if not isinstance(audit, dict) or audit.get("protocol") != CRITIC_SOURCE_CONTEXT_PROTOCOL:
        raise ValueError("source context protocol is missing or unsupported")
    if audit.get("scope_sha256") != critic_source_scope_sha256(artifact):
        raise ValueError("source context is not bound to this task/change/evidence scope")
    expected = sorted({_path(path) for path in expected_paths})
    if audit.get("required_paths") != expected:
        raise ValueError("source context must cover every exact affected and supporting path")
    if not isinstance(audit.get("pages"), list) or not isinstance(audit.get("omitted"), list):
        raise ValueError("source context pages and omissions must be arrays")
    created = _created_paths(artifact)
    sources: dict[str, dict[str, Any]] = {}
    pages: dict[str, dict[str, Any]] = {}
    for is_page, entries in ((True, audit["pages"]), (False, audit["omitted"])):
        for item in entries:
            if not isinstance(item, dict):
                raise ValueError("source context contains a malformed entry")
            path = _path(item.get("path"))
            if item["path"] != path or path not in expected or path in sources:
                raise ValueError("source context contains an unexpected or duplicate path")
            state, total, digest = (item.get(key) for key in ("source_state", "total_lines", "sha256"))
            if state == "present":
                if not _digest_valid(digest) or type(total) is not int or total < 0:
                    raise ValueError(f"{path}: source revision or line count is invalid")
            elif state == "absent":
                if path not in created or digest is not None or type(total) is not int or total != 0:
                    raise ValueError(f"{path}: absent source must be an explicit planned creation")
            elif state == "unavailable" and not is_page:
                if digest is not None or total is not None:
                    raise ValueError(f"{path}: unavailable source cannot assert a revision")
            else:
                raise ValueError(f"{path}: source state is invalid")
            if is_page:
                first, last = item.get("start_line"), item.get("end_line")
                if (type(first) is not int or first != 1 or type(last) is not int
                        or not 0 <= last <= total or item.get("requested_end_line") is not None
                        or "requested_end_line" not in item or not _digest_valid(item.get("content_sha256"))
                        or type(item.get("payload_visible")) is not bool
                        or type(item.get("range_complete")) is not bool
                        or type(item.get("response_truncated")) is not bool
                        or item["range_complete"] != (last == total)
                        or item["response_truncated"] != (last != total)
                        or item.get("context_role") != ("complete_source" if last == total else "navigation")
                        or item.get("evidence_ref") != f"critic-bootstrap:{path}:1"
                        or (last == 0 and item["content_sha256"] != _EMPTY_DIGEST)):
                    raise ValueError(f"{path}: source page range or completeness is invalid")
                pages[path] = item
            elif not isinstance(item.get("reason"), str) or not item["reason"].strip():
                raise ValueError(f"{path}: omission needs a reason")
            sources[path] = item
    if sorted(sources) != expected:
        raise ValueError("source context has missing paths")
    payload_complete = not audit["omitted"] and all(page["payload_visible"] for page in pages.values())
    complete = payload_complete and all(page["range_complete"] for page in pages.values())
    if (type(audit.get("payload_complete")) is not bool or audit["payload_complete"] != payload_complete
            or type(audit.get("complete")) is not bool or audit["complete"] != complete):
        raise ValueError("source context completeness contradicts its ledger")
    return sources, pages


def critic_source_context_blockers(
    audit: Any, tool_trace: Sequence[dict[str, Any]], artifact: dict[str, Any],
    expected_paths: Iterable[str], workspace: Workspace | None = None,
) -> list[str]:
    """Recompute the same source inspection contract online and during replay.

    Offline replay binds reads to the captured source revisions. A workspace
    additionally proves the current bytes and page fingerprints.
    """
    try:
        sources, pages = _inventory(audit, artifact, expected_paths)
        created = _created_paths(artifact)
        blockers: list[str] = []
        for path, source in sources.items():
            if source["source_state"] == "unavailable":
                blockers.append(f"{path}: source unavailable")
                continue
            lines: list[str] | None = None
            if workspace is not None:
                try:
                    snapshot = _snapshot(workspace, path, created)
                except (OSError, PolicyError, UnicodeError) as exc:
                    blockers.append(f"{path}: source unavailable ({exc})")
                    continue
                lines = decode_text(snapshot.content or b"").splitlines()
                if (_identity(snapshot) != {key: source[key] for key in (
                        "path", "sha256", "source_state", "total_lines")}):
                    blockers.append(f"{path}: source changed during review")
                    continue
            page = pages.get(path)
            if page and lines is not None:
                content = "\n".join(f"{number}: {line}" for number, line in enumerate(lines[:page["end_line"]], 1))
                if hashlib.sha256(content.encode("utf-8")).hexdigest() != page["content_sha256"]:
                    blockers.append(f"{path}: bootstrap content fingerprint differs from source")
                    continue
            if page and page["range_complete"] and page["payload_visible"]:
                continue
            if source["source_state"] == "absent":
                blockers.append(f"{path}: planned creation absence was not delivered")
                continue
            total = source["total_lines"]
            intervals: list[tuple[int, int]] = []
            for call in tool_trace:
                if (not isinstance(call, dict) or call.get("succeeded") is not True
                        or call.get("complete") is not True or call.get("response_truncated") is not False
                        or not critic_source_read_valid(call)):
                    continue
                evidence = call["evidence"]
                if (evidence["path"] != path or evidence["file_hash"] != source["sha256"]
                        or evidence["total_lines"] != total
                        or evidence.get("response_truncated") is not False
                        or "requested_end_line" not in evidence
                        or evidence["requested_end_line"] != call["arguments"].get("end_line")):
                    continue
                first, last = evidence["start_line"], evidence["end_line"]
                if lines is not None:
                    content = "\n".join(
                        f"{number}: {line}"
                        for number, line in enumerate(lines[first - 1:last], first)
                    )
                    if hashlib.sha256(content.encode("utf-8")).hexdigest() != evidence["content_sha256"]:
                        continue
                intervals.append((first, last))
            for first, last in _review_ranges(artifact, path, total):
                next_line = first
                for read_first, read_last in sorted(intervals):
                    if read_first > next_line:
                        break
                    if read_last >= next_line:
                        next_line = read_last + 1
                    if next_line > last:
                        break
                if next_line <= last:
                    blockers.append(f"{path}:{next_line}-{last}")
            if total == 0 and (1, 0) not in intervals:
                blockers.append(f"{path}: empty source was not independently read")
        return blockers
    except (KeyError, TypeError, ValueError):
        return ["source context ledger is malformed, incomplete, or not bound to this task"]

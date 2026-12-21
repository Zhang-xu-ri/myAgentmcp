from __future__ import annotations

import hashlib
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from myagent.errors import PatchError, PolicyError, SourceContextError, StaleEvidenceError, UndoConflictError
from myagent.storage import TaskStore
from myagent.workspace import FileSnapshot, Workspace, current_read_intervals, uncovered_line_ranges


HUNK_HEADER = re.compile(
    r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: .*)?$"
)


@dataclass(frozen=True)
class HunkLine:
    kind: str
    text: str


@dataclass(frozen=True)
class Hunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: tuple[HunkLine, ...]


@dataclass(frozen=True)
class FilePatch:
    old_path: str
    new_path: str
    hunks: tuple[Hunk, ...]

    @property
    def is_create(self) -> bool:
        return self.old_path == "/dev/null"

    @property
    def is_delete(self) -> bool:
        return self.new_path == "/dev/null"

    @property
    def path(self) -> str:
        return self.new_path if self.is_create else self.old_path

    @property
    def additions(self) -> int:
        return sum(line.kind == "+" for hunk in self.hunks for line in hunk.lines)

    @property
    def deletions(self) -> int:
        return sum(line.kind == "-" for hunk in self.hunks for line in hunk.lines)


@dataclass(frozen=True)
class PatchResult:
    changeset_id: str
    paths: tuple[str, ...]
    additions: int
    deletions: int


@dataclass(frozen=True)
class TextDocument:
    lines: tuple[str, ...]
    encoding: str
    newline: str
    final_newline: bool

    @classmethod
    def from_bytes(cls, content: bytes, encodings: Sequence[str]) -> "TextDocument":
        encoding = _detect_encoding(content, encodings)
        try:
            text = content.decode(encoding)
        except UnicodeDecodeError as exc:
            raise PatchError(f"Cannot decode target file using configured encodings: {exc}") from exc
        newline = "\r\n" if content.count(b"\r\n") >= max(1, content.count(b"\n") // 2) else "\n"
        final_newline = text.endswith(("\n", "\r"))
        return cls(tuple(text.splitlines()), encoding, newline, final_newline)

    @classmethod
    def empty(cls) -> "TextDocument":
        return cls((), "utf-8", "\n", True)

    def encode_lines(self, lines: Sequence[str]) -> bytes:
        text = self.newline.join(lines)
        if lines and self.final_newline:
            text += self.newline
        return text.encode(self.encoding)


class PatchEngine:
    def __init__(
        self,
        workspace: Workspace,
        store: TaskStore,
        encodings: tuple[str, ...] = ("utf-8", "gb18030"),
    ) -> None:
        self.workspace = workspace
        self.store = store
        self.encodings = encodings

    def apply(self, task_id: str, permit_id: str, patch_text: str, *,
              visible_reads: tuple[dict[str, Any], ...] | None = None) -> PatchResult:
        file_patches = parse_unified_diff(patch_text)
        permit = self.store.get_permit(permit_id)
        if permit["task_id"] != task_id:
            raise PolicyError("Write permit belongs to another task")
        if permit["consumed_at"] or permit["revoked_at"]:
            raise PolicyError("Write permit has already been consumed or revoked")
        if visible_reads is None and any(
            event["event_type"] == "staged_source_context_authorized"
            and event["payload"].get("permit_id") == permit_id
            for event in self.store.list_events(task_id)
        ):
            # A staged permit can never be used without the actual next
            # request's source ranges, including through a direct broker call.
            visible_reads = ()

        additions = sum(item.additions for item in file_patches)
        deletions = sum(item.deletions for item in file_patches)
        if len(file_patches) > int(permit["max_files"]):
            raise PolicyError(f"Patch exceeds max_files={permit['max_files']}")
        if additions + deletions > int(permit["max_lines"]):
            raise PolicyError(f"Patch exceeds max_lines={permit['max_lines']}")

        allowed = set(permit["allowed_paths"])
        required = set(permit.get("required_paths", ()))
        forbidden = set(permit.get("forbidden_paths", ()))
        base_hashes: dict[str, str | None] = permit["base_hashes"]
        snapshots: list[FileSnapshot] = []
        outputs: dict[str, bytes] = {}
        seen: set[str] = set()

        for file_patch in file_patches:
            if file_patch.is_delete:
                raise PolicyError("File deletion requires a separate reviewed operation")
            if not file_patch.is_create and file_patch.old_path != file_patch.new_path:
                raise PolicyError("File rename is not supported by V0.1")
            rel, path = self.workspace.require_writable(file_patch.path)
            if rel in seen:
                raise PatchError(f"Patch contains the same file more than once: {rel}")
            seen.add(rel)
            if rel not in allowed:
                raise PolicyError(f"Patch path is outside the write permit: {rel}")
            if rel in forbidden:
                raise PolicyError(f"Patch path is forbidden by the Change Specification: {rel}")

            snapshot = self.workspace.snapshot(rel, allow_missing=True)
            expected_hash = base_hashes.get(rel)
            if snapshot.sha256 != expected_hash:
                raise StaleEvidenceError(
                    f"PLAN_STALE for {rel}: expected {expected_hash}, found {snapshot.sha256}"
                )
            if file_patch.is_create and snapshot.exists:
                raise PatchError(f"Cannot create existing file: {rel}")
            if not file_patch.is_create and not snapshot.exists:
                raise PatchError(f"Cannot modify missing file: {rel}")

            document = (
                TextDocument.empty()
                if file_patch.is_create
                else TextDocument.from_bytes(snapshot.content or b"", self.encodings)
            )
            if visible_reads is not None and not file_patch.is_create:
                total = len(document.lines)
                intervals = current_read_intervals(visible_reads, rel, snapshot.sha256, total)
                required_reads = []
                for hunk in file_patch.hunks:
                    if hunk.old_count:
                        first, last = hunk.old_start, hunk.old_start + hunk.old_count - 1
                    else:
                        # Insertion needs both neighboring old lines where they
                        # exist, including insertion at the start/end of a file.
                        first, last = max(1, hunk.old_start), min(total, hunk.old_start + 1)
                    if not total:
                        empty_seen = any(read.get("path") == rel and read.get("file_hash") == snapshot.sha256
                                         and read.get("metadata", {}).get("total_lines") == 0
                                         and read.get("metadata", {}).get("complete") is True
                                         and read.get("metadata", {}).get("response_truncated") is not True
                                         for read in visible_reads)
                        gaps = [] if empty_seen else [(1, 1)]
                    else:
                        gaps = uncovered_line_ranges(first, last, intervals)
                    required_reads.extend({"path": rel, "start_line": start, "end_line": end,
                                           "page": True, "expected_sha256": snapshot.sha256}
                                          for start, end in gaps)
                if required_reads:
                    raise SourceContextError(required_reads)
            new_lines = _apply_hunks(document.lines, file_patch.hunks, rel)
            snapshots.append(snapshot)
            outputs[rel] = document.encode_lines(new_lines)

        if not outputs:
            raise PatchError("Patch does not change any files")
        missing_required = sorted(required - set(outputs))
        if missing_required:
            raise PolicyError(
                "Patch omits Change Specification must_change paths: "
                + ", ".join(missing_required)
            )

        changeset_id = self.store.prepare_changeset(
            task_id,
            permit_id,
            patch_text,
            snapshots,
            additions,
            deletions,
        )
        written: list[str] = []
        try:
            for rel, content in outputs.items():
                _, path = self.workspace.require_writable(rel)
                snapshot = next(item for item in snapshots if item.path == rel)
                if not path.parent.exists():
                    raise PatchError(f"Parent directory does not exist: {path.parent}")
                _atomic_write(path, content, snapshot.mode)
                written.append(rel)
            post_hashes = {rel: hashlib.sha256(content).hexdigest() for rel, content in outputs.items()}
            self.store.mark_changeset_applied(changeset_id, post_hashes)
        except Exception as exc:
            rollback_errors = self._rollback_written(written, snapshots, outputs)
            detail = str(exc)
            if rollback_errors:
                detail += "; rollback errors: " + "; ".join(rollback_errors)
            self.store.mark_changeset_failed(changeset_id, detail)
            if isinstance(exc, (PatchError, PolicyError)):
                raise
            raise PatchError(detail) from exc

        return PatchResult(changeset_id, tuple(outputs), additions, deletions)

    def undo_latest(self, task_id: str) -> str:
        changeset = self.store.latest_applied_changeset(task_id)
        if changeset is None:
            raise UndoConflictError("No applied changeset is available to undo")
        versions = self.store.changeset_files(changeset["id"])
        conflicts: list[str] = []
        for version in versions:
            current = self.workspace.snapshot(version["path"], allow_missing=True)
            if current.sha256 != version["post_hash"]:
                conflicts.append(version["path"])
        if conflicts:
            raise UndoConflictError(
                "Undo refused because files changed after the agent patch: " + ", ".join(conflicts)
            )

        for version in versions:
            rel, path = self.workspace.require_writable(version["path"])
            if version["existed_before"]:
                _atomic_write(path, version["pre_content"] or b"", version["pre_mode"])
            elif path.exists():
                path.unlink()
        self.store.mark_changeset_undone(changeset["id"])
        return changeset["id"]

    def audit_applied_changes(self, task_id: str) -> dict[str, object]:
        """Check current files and continuity for every active task changeset."""

        changesets = self.store.applied_changesets(task_id)
        expected_hashes: dict[str, str | None] = {}
        conflicts: list[dict[str, str | None]] = []
        for changeset in reversed(changesets):
            for version in self.store.changeset_files(changeset["id"]):
                path = str(version["path"])
                expected_post = version.get("post_hash")
                if path in expected_hashes:
                    actual = expected_hashes[path]
                    source = "changeset_chain"
                else:
                    try:
                        actual = self.workspace.snapshot(
                            path, allow_missing=True
                        ).sha256
                        source = "workspace"
                    except PolicyError as exc:
                        actual = None
                        source = f"workspace_error:{exc}"
                if not expected_post or actual != expected_post:
                    conflicts.append(
                        {
                            "path": path,
                            "source": source,
                            "expected_sha256": (
                                str(expected_post)
                                if expected_post is not None
                                else None
                            ),
                            "actual_sha256": (
                                str(actual) if actual is not None else None
                            ),
                        }
                    )
                expected_hashes[path] = version.get("pre_hash")
        return {
            "fresh": bool(changesets) and not conflicts,
            "changeset_ids": [str(item["id"]) for item in changesets],
            "checked_paths": sorted(expected_hashes),
            "conflicts": conflicts,
        }

    def undo_all_applied(self, task_id: str) -> tuple[str, ...]:
        """Undo every still-applied changeset for a task, newest first.

        Understanding failure invalidates the implementation contract that
        authorized the whole repair sequence, not merely its most recent diff.
        All post-hash and inter-changeset continuity checks therefore run
        before the first file is restored, preventing a known conflict from
        leaving a partially rolled-back task.
        """
        changesets = self.store.applied_changesets(task_id)
        if not changesets:
            raise UndoConflictError("No applied changeset is available to undo")
        newest_first = list(reversed(changesets))
        versions_by_changeset = {
            item["id"]: self.store.changeset_files(item["id"])
            for item in newest_first
        }
        expected_hashes: dict[str, str | None] = {}
        conflicts: list[str] = []
        for changeset in newest_first:
            for version in versions_by_changeset[changeset["id"]]:
                path = version["path"]
                current_hash = expected_hashes.get(path)
                if path not in expected_hashes:
                    current_hash = self.workspace.snapshot(
                        path, allow_missing=True
                    ).sha256
                if current_hash != version["post_hash"]:
                    conflicts.append(path)
                    continue
                expected_hashes[path] = version["pre_hash"]
        if conflicts:
            raise UndoConflictError(
                "Undo refused because files changed after the agent patch or the "
                "changeset chain is inconsistent: " + ", ".join(sorted(set(conflicts)))
            )

        undone: list[str] = []
        for changeset in newest_first:
            versions = versions_by_changeset[changeset["id"]]
            for version in versions:
                _rel, path = self.workspace.require_writable(version["path"])
                if version["existed_before"]:
                    _atomic_write(path, version["pre_content"] or b"", version["pre_mode"])
                elif path.exists():
                    path.unlink()
            self.store.mark_changeset_undone(changeset["id"])
            undone.append(changeset["id"])
        return tuple(undone)

    def _rollback_written(
        self,
        written: Sequence[str],
        snapshots: Sequence[FileSnapshot],
        outputs: dict[str, bytes],
    ) -> list[str]:
        errors: list[str] = []
        by_path = {item.path: item for item in snapshots}
        for rel in reversed(written):
            try:
                _, path = self.workspace.require_writable(rel)
                current = self.workspace.snapshot(rel, allow_missing=True)
                output_hash = hashlib.sha256(outputs[rel]).hexdigest()
                if current.sha256 != output_hash:
                    errors.append(f"{rel} changed concurrently; automatic rollback skipped")
                    continue
                original = by_path[rel]
                if original.exists:
                    _atomic_write(path, original.content or b"", original.mode)
                elif path.exists():
                    path.unlink()
            except Exception as exc:  # Best effort after a failed multi-file write.
                errors.append(f"{rel}: {exc}")
        return errors


def parse_unified_diff(patch_text: str) -> tuple[FilePatch, ...]:
    lines = patch_text.splitlines()
    file_patches: list[FilePatch] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith(("diff --git ", "index ", "new file mode ", "old mode ", "new mode ")):
            index += 1
            continue
        if not line.startswith("--- "):
            if line.strip():
                raise PatchError(f"Unexpected patch line before file header: {line[:80]}")
            index += 1
            continue
        old_path = _patch_path(line[4:])
        index += 1
        if index >= len(lines) or not lines[index].startswith("+++ "):
            raise PatchError("Missing +++ file header")
        new_path = _patch_path(lines[index][4:])
        index += 1
        hunks: list[Hunk] = []
        while index < len(lines) and not lines[index].startswith(("--- ", "diff --git ")):
            if not lines[index].startswith("@@ "):
                if lines[index].startswith(("index ", "new file mode ")) or not lines[index].strip():
                    index += 1
                    continue
                raise PatchError(f"Expected hunk header, found: {lines[index][:80]}")
            match = HUNK_HEADER.match(lines[index])
            if not match:
                raise PatchError(f"Invalid hunk header: {lines[index]}")
            old_start = int(match.group(1))
            old_count = int(match.group(2) or "1")
            new_start = int(match.group(3))
            new_count = int(match.group(4) or "1")
            index += 1
            hunk_lines: list[HunkLine] = []
            actual_old = 0
            actual_new = 0
            while index < len(lines) and (actual_old < old_count or actual_new < new_count):
                body = lines[index]
                if body.startswith("\\ No newline at end of file"):
                    index += 1
                    continue
                if not body or body[0] not in {" ", "+", "-"}:
                    raise PatchError(f"Invalid hunk line: {body[:80]}")
                item = HunkLine(body[0], body[1:])
                next_old = actual_old + int(item.kind in {" ", "-"})
                next_new = actual_new + int(item.kind in {" ", "+"})
                if next_old > old_count or next_new > new_count:
                    raise PatchError("Hunk body exceeds the line counts declared by its header")
                hunk_lines.append(item)
                actual_old = next_old
                actual_new = next_new
                index += 1
            if index < len(lines) and lines[index].startswith("\\ No newline at end of file"):
                index += 1
            if actual_old != old_count or actual_new != new_count:
                raise PatchError(
                    f"Hunk count mismatch: header -{old_count}/+{new_count}, "
                    f"body -{actual_old}/+{actual_new}"
                )
            hunks.append(Hunk(old_start, old_count, new_start, new_count, tuple(hunk_lines)))
        if not hunks:
            raise PatchError(f"Patch has no hunks for {new_path}")
        file_patches.append(FilePatch(old_path, new_path, tuple(hunks)))
    if not file_patches:
        raise PatchError("No unified diff file headers found")
    return tuple(file_patches)


def _patch_path(header_value: str) -> str:
    value = header_value.split("\t", 1)[0].strip()
    if value == "/dev/null":
        return value
    if value.startswith(("a/", "b/")):
        value = value[2:]
    if not value:
        raise PatchError("Patch path is empty")
    return value.replace("\\", "/")


def _apply_hunks(original: Sequence[str], hunks: Sequence[Hunk], path: str) -> tuple[str, ...]:
    output: list[str] = []
    source_index = 0
    for hunk in hunks:
        target_index = 0 if hunk.old_start == 0 else hunk.old_start - 1
        if target_index < source_index or target_index > len(original):
            raise PatchError(f"Invalid or overlapping hunk position in {path}")
        output.extend(original[source_index:target_index])
        source_index = target_index
        for item in hunk.lines:
            if item.kind in {" ", "-"}:
                if source_index >= len(original) or original[source_index] != item.text:
                    found = original[source_index] if source_index < len(original) else "<EOF>"
                    raise PatchError(
                        f"Patch context mismatch in {path} at source line {source_index + 1}: "
                        f"expected {item.text!r}, found {found!r}"
                    )
                if item.kind == " ":
                    output.append(item.text)
                source_index += 1
            else:
                output.append(item.text)
    output.extend(original[source_index:])
    return tuple(output)


def _detect_encoding(content: bytes, encodings: Sequence[str]) -> str:
    if content.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    candidates = tuple(dict.fromkeys(("utf-8", *encodings, "gb18030")))
    for encoding in candidates:
        try:
            content.decode(encoding)
            return encoding
        except (UnicodeDecodeError, LookupError):
            continue
    raise PatchError("Target file is not valid UTF-8 or GB18030 text")


def _atomic_write(path: Path, content: bytes, mode: int | None) -> None:
    file_descriptor, temporary_name = tempfile.mkstemp(prefix=".myagent-", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(temporary_path, mode)
        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

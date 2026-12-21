from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import stat
import threading
from dataclasses import dataclass
from pathlib import Path

from myagent.errors import PolicyError
from myagent.windows_file_path import normalized_path as normalized_windows_path, opened_file_path


SEARCH_SCOPE_FILE_LIMIT = 10_000
_HASH_BUFFERS = threading.local()


@dataclass(frozen=True)
class FileSnapshot:
    path: str
    exists: bool
    sha256: str | None
    content: bytes | None
    mode: int | None


class Workspace:
    def __init__(self, root: str | Path, protected_patterns: tuple[str, ...] = ()) -> None:
        self.root = Path(root).resolve()
        self.protected_patterns = tuple(pattern.replace("\\", "/") for pattern in protected_patterns)
        self._windows_hash_root = normalized_windows_path(str(self.root)) if os.name == 'nt' else ''

    def resolve(self, relative_path: str, *, allow_missing: bool = False) -> tuple[str, Path]:
        if not relative_path or "\x00" in relative_path:
            raise PolicyError("Path is empty or contains a NUL byte")
        candidate = Path(relative_path)
        if candidate.is_absolute():
            raise PolicyError("Tools accept repository-relative paths only")
        resolved = (self.root / candidate).resolve(strict=False)
        try:
            common = os.path.commonpath((str(self.root), str(resolved)))
        except ValueError as exc:
            raise PolicyError(f"Path is outside the workspace: {relative_path}") from exc
        if os.path.normcase(common) != os.path.normcase(str(self.root)):
            raise PolicyError(f"Path is outside the workspace: {relative_path}")
        if not allow_missing and not resolved.exists():
            raise PolicyError(f"Path does not exist: {relative_path}")
        rel = resolved.relative_to(self.root).as_posix()
        return rel, resolved

    def is_protected(self, relative_path: str) -> bool:
        normalized = relative_path.replace("\\", "/").strip("/")
        parts = normalized.split("/") if normalized else []
        candidates = tuple("/".join(parts[:index]) for index in range(1, len(parts) + 1))
        if os.name == "nt":
            candidates = tuple(candidate.lower() for candidate in candidates)
            patterns = (pattern.lower() for pattern in self.protected_patterns)
        else:
            patterns = iter(self.protected_patterns)
        return any(
            fnmatch.fnmatchcase(candidate, pattern)
            for pattern in patterns
            for candidate in candidates
        )

    def require_readable(self, relative_path: str) -> tuple[str, Path]:
        rel, path = self.resolve(relative_path)
        if self.is_protected(rel):
            raise PolicyError(f"Protected path cannot be read by the model: {rel}")
        return rel, path

    def require_writable(self, relative_path: str) -> tuple[str, Path]:
        rel, path = self.resolve(relative_path, allow_missing=True)
        if self.is_protected(rel):
            raise PolicyError(f"Protected path cannot be modified: {rel}")
        return rel, path

    def snapshot(self, relative_path: str, *, allow_missing: bool = False) -> FileSnapshot:
        rel, path = self.resolve(relative_path, allow_missing=allow_missing)
        if not path.exists():
            return FileSnapshot(rel, False, None, None, None)
        if not path.is_file():
            raise PolicyError(f"Expected a regular file: {rel}")
        content = path.read_bytes()
        return FileSnapshot(
            rel,
            True,
            hashlib.sha256(content).hexdigest(),
            content,
            stat.S_IMODE(path.stat().st_mode),
        )

    def hash_file(self, relative_path: str, *, allow_missing: bool = False) -> str | None:
        if os.name == 'nt':
            return self._hash_windows_file(relative_path, allow_missing=allow_missing)
        # Resolve confinement once, then inspect the file once. resolve()'s
        # default existence check followed by exists()/is_file() used to issue
        # three redundant metadata requests per source during strict checks.
        rel, path = self.resolve(relative_path, allow_missing=True)
        try:
            metadata = path.stat()
        except FileNotFoundError:
            if allow_missing:
                return None
            raise PolicyError(f"Path does not exist: {rel}") from None
        if not stat.S_ISREG(metadata.st_mode):
            raise PolicyError(f"Expected a regular file: {rel}")
        with path.open("rb") as handle:
            return self._hash_handle(handle)

    def _hash_windows_file(self, relative_path: str, *, allow_missing: bool) -> str | None:
        if not relative_path or "\x00" in relative_path:
            raise PolicyError("Path is empty or contains a NUL byte")
        candidate = Path(relative_path)
        if candidate.is_absolute():
            raise PolicyError("Tools accept repository-relative paths only")
        path = self.root / candidate
        lexical = normalized_windows_path(os.path.abspath(path))

        def confined(value: str) -> bool:
            return value == self._windows_hash_root or value.startswith(self._windows_hash_root.rstrip('\\') + '\\')

        if not confined(lexical):
            raise PolicyError(f"Path is outside the workspace: {relative_path}")
        try:
            handle = path.open('rb')
        except OSError:
            # Preserve missing/directory semantics, including dangling links
            # that resolve outside the workspace. The normal path opens once.
            rel, resolved = self.resolve(relative_path, allow_missing=True)
            try:
                metadata = resolved.stat()
            except FileNotFoundError:
                if allow_missing:
                    return None
                raise PolicyError(f"Path does not exist: {rel}") from None
            if not stat.S_ISREG(metadata.st_mode):
                raise PolicyError(f"Expected a regular file: {rel}")
            raise
        with handle:
            # Validate the final target of this exact handle before reading.
            # A link/junction swap cannot redirect a later second open.
            if not confined(opened_file_path(handle.fileno())):
                raise PolicyError(f"Path is outside the workspace: {relative_path}")
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise PolicyError(f"Expected a regular file: {relative_path}")
            return self._hash_handle(handle)

    @staticmethod
    def _hash_handle(handle) -> str:
        # Reuse one small read buffer per worker across files. Repeated 1 MiB
        # read() allocations dominated the small-file part of Windows scans.
        # Every call still reads current bytes; no timestamp/hash cache.
        if not hasattr(_HASH_BUFFERS, "buffer"):
            _HASH_BUFFERS.buffer = bytearray(64 * 1024)
        buffer = _HASH_BUFFERS.buffer
        view = memoryview(buffer)
        digest = hashlib.sha256()
        while size := handle.readinto(buffer):
            digest.update(view[:size])
        return digest.hexdigest()

    def read_text(
        self,
        relative_path: str,
        *,
        start_line: int = 1,
        end_line: int | None = None,
        max_bytes: int = 256_000,
        encodings: tuple[str, ...] = ("utf-8", "gb18030"),
    ) -> tuple[FileSnapshot, str]:
        rel, _ = self.require_readable(relative_path)
        snapshot = self.snapshot(rel)
        assert snapshot.content is not None
        text = decode_text(snapshot.content, encodings)
        lines = text.splitlines()
        if start_line < 1:
            raise PolicyError("start_line must be at least 1")
        if end_line is not None and end_line < start_line:
            raise PolicyError("end_line must be greater than or equal to start_line")
        selected = lines[start_line - 1 : end_line]
        numbered = "\n".join(f"{number}: {line}" for number, line in enumerate(selected, start_line))
        encoded_size = len(numbered.encode("utf-8"))
        if len(snapshot.content) > max_bytes and end_line is None and start_line == 1:
            total_lines = len(lines)
            hint_end = min(total_lines, max(1, min(160, total_lines)))
            raise PolicyError(
                f"File exceeds read limit of {max_bytes} bytes: {snapshot.path} "
                f"(size={len(snapshot.content)} bytes, total_lines={total_lines}). "
                "Read it in explicit ranges, for example "
                f"read_file(path=\"{snapshot.path}\", start_line=1, end_line={hint_end}), "
                f"then continue at start_line={hint_end + 1}."
            )
        # Preserve the broker's existing response-level truncation behavior for
        # files whose raw bytes fit the read budget but whose line-numbered
        # representation is larger. A raw oversized file must use explicit
        # ranges, and each such range must fit the budget itself.
        if len(snapshot.content) > max_bytes and encoded_size > max_bytes:
            raise PolicyError(
                f"Requested line range {start_line}-{end_line or len(lines)} for {snapshot.path} "
                f"exceeds read limit of {max_bytes} bytes ({encoded_size} bytes). "
                "Use a smaller end_line or a later start_line."
            )
        return snapshot, numbered

    def read_text_page(
        self,
        relative_path: str,
        *,
        start_line: int = 1,
        end_line: int | None = None,
        max_bytes: int = 256_000,
        max_chars: int = 256_000,
        encodings: tuple[str, ...] = ("utf-8", "gb18030"),
    ) -> tuple[FileSnapshot, str, int]:
        """Return one whole-line page within both byte and JSON string budgets.

        The snapshot owns the hash and content together. A page never claims
        that omitted lines were read, including when a single line cannot fit.
        """
        rel, _ = self.require_readable(relative_path)
        snapshot = self.snapshot(rel)
        lines = decode_text(snapshot.content or b"", encodings).splitlines()
        if start_line < 1:
            raise PolicyError("start_line must be at least 1")
        if end_line is not None and end_line < start_line:
            raise PolicyError("end_line must be greater than or equal to start_line")
        stop = min(end_line if end_line is not None else len(lines), len(lines))
        selected: list[str] = []
        used_bytes = used_chars = 0
        returned_end = start_line - 1
        for number in range(start_line, stop + 1):
            numbered = f"{number}: {lines[number - 1]}"
            byte_cost = len(numbered.encode("utf-8")) + bool(selected)
            # Newlines, quotes and backslashes expand when JSON-serialized.
            char_cost = len(json.dumps(numbered, ensure_ascii=False)) - 2 + 2 * bool(selected)
            if used_bytes + byte_cost > max_bytes or used_chars + char_cost > max_chars:
                if not selected:
                    raise PolicyError(
                        f"Line {number} of {snapshot.path} cannot fit a bounded read page; "
                        "no complete line was returned."
                    )
                break
            selected.append(numbered)
            used_bytes += byte_cost
            used_chars += char_cost
            returned_end = number
        return snapshot, "\n".join(selected), returned_end

    def iter_files(self, *, raise_on_error: bool = False) -> list[str]:
        """List visible workspace files, optionally failing on traversal errors."""

        files: list[str] = []

        def raise_walk_error(error: OSError) -> None:
            raise error

        walk_options = {"onerror": raise_walk_error} if raise_on_error else {}
        for current_root, directories, names in os.walk(self.root, **walk_options):
            current = Path(current_root)
            directories[:] = [
                name
                for name in directories
                if not self.is_protected((current / name).relative_to(self.root).as_posix())
            ]
            for name in names:
                rel = (current / name).relative_to(self.root).as_posix()
                if not self.is_protected(rel):
                    files.append(rel)
        return sorted(files)


def current_read_intervals(reads, path: str, file_hash: str, total_lines: int) -> list[tuple[int, int]]:
    """Select actual nontruncated ranges from this exact source revision."""
    intervals = []
    for read in reads:
        if read.get("path") != path or read.get("file_hash") != file_hash:
            continue
        metadata = read.get("metadata", {})
        if not isinstance(metadata, dict) or metadata.get("response_truncated") is True:
            continue
        first, last, total = (metadata.get(key) for key in ("start_line", "end_line", "total_lines"))
        if (all(type(value) is int for value in (first, last, total))
            and total == total_lines and 1 <= first <= last <= total):
            intervals.append((first, last))
    return intervals


def uncovered_line_ranges(first: int, last: int, intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    missing = []
    cursor = first
    for start, end in sorted(intervals):
        if end < cursor:
            continue
        if start > last:
            break
        if start > cursor:
            missing.append((cursor, min(last, start - 1)))
        cursor = max(cursor, end + 1)
        if cursor > last:
            break
    if cursor <= last:
        missing.append((cursor, last))
    return missing


def search_scope_snapshot(
    workspace: Workspace,
    glob: str | None = None,
    *,
    limit: int = SEARCH_SCOPE_FILE_LIMIT,
) -> dict[str, object]:
    """Return a bounded, content-bound fingerprint of a search scope."""
    candidates = [
        path for path in workspace.iter_files()
        if not glob or Path(path).match(str(glob))
    ]
    scope_truncated = len(candidates) > limit
    selected = candidates[:limit]
    file_hashes: dict[str, str] = {}
    unreadable: list[str] = []
    for path in selected:
        try:
            digest = workspace.hash_file(path)
        except (OSError, PolicyError):
            digest = None
        if digest:
            file_hashes[path] = digest
        else:
            unreadable.append(path)
    entries = [
        {"path": path, "sha256": file_hashes.get(path)}
        for path in selected
    ]
    payload = json.dumps(
        entries,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return {
        "scope_file_hashes": file_hashes,
        "scope_sha256": hashlib.sha256(payload).hexdigest(),
        "scope_truncated": scope_truncated,
        "scope_unreadable": unreadable,
    }


def decode_text(content: bytes, encodings: tuple[str, ...] = ("utf-8", "gb18030")) -> str:
    candidates = ("utf-8-sig",) + tuple(encoding for encoding in encodings if encoding != "utf-8")
    for encoding in candidates:
        try:
            return content.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    return content.decode("utf-8", errors="replace")

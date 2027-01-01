from __future__ import annotations

import hashlib
import inspect
import os
import sqlite3
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from myagent.code_index import CodeIndex
from myagent.errors import PolicyError
from myagent.memory import ExperienceStore, ProjectFactStore
from myagent.storage import TaskStore, ensure_safe_storage_path
from myagent.workspace import Workspace

from .guards import FreshnessGuard


DEFAULT_PROTECTED = (".git", ".git/**", ".agent", ".agent/**")


def source_workspace(root):
    """Use one explicit discovery policy for the server and its index worker."""
    workspace = Workspace(root, DEFAULT_PROTECTED)
    config = workspace.root / '.myagentignore'
    if not config.exists():
        return workspace
    relative, file = workspace.require_readable(config.name)
    if relative != config.name or config.is_symlink() or not file.is_file() or file.stat().st_size > 32768:
        raise ValueError('Expected a regular .myagentignore file up to 32 KiB')
    patterns = []
    for line in file.read_text(encoding='utf-8-sig').splitlines():
        pattern = line.strip().replace('\\', '/').strip('/')
        if not pattern or pattern.startswith('#'):
            continue
        if pattern.startswith('!') or '..' in pattern.split('/') or len(pattern) > 512 or len(patterns) >= 128:
            raise ValueError('Use up to 128 repository-relative exclusions without negation in .myagentignore')
        patterns.append(pattern)
    return Workspace(root, (*DEFAULT_PROTECTED, *patterns))


class Engine:
    """Own the long-lived read-only engine connections for one workspace."""

    def __init__(
        self,
        workspace_root: str | Path,
        database: str | Path | None = None,
        data_root: str | Path | None = None,
        task_file: str | Path | None = None,
    ) -> None:
        from .task_requirements import TaskRequirements
        self.task_requirements = TaskRequirements(task_file) if task_file is not None else None
        from .parser_setup import configure_parsers
        configure_parsers()
        if "deadline" not in inspect.signature(CodeIndex.affected_tests).parameters:
            raise RuntimeError(
                "RUNTIME_MISMATCH: an older myagent engine was loaded from "
                f"{inspect.getfile(CodeIndex)}. Start myagent_mcp in a fresh "
                "process or install myagent-mcp in an isolated virtual environment."
            )
        # Initialize optional resources before constructing the engine so a
        # startup failure cannot be masked by cleanup of an absent store.
        self.store: TaskStore | None = None
        self.index: Any | None = None
        self._code_executor: ThreadPoolExecutor | None = None
        self.task_lock = threading.RLock()
        self._closed = False
        self.workspace_root = Path(workspace_root).resolve()
        self.workspace = source_workspace(self.workspace_root)
        self.code_lock = threading.RLock()
        # Current-file reads share source verification, not SQLite state. They
        # must not queue behind an unrelated multi-hop graph operation.
        self.source_lock = threading.RLock()
        self.python_declarations = OrderedDict()
        # Deep affected-test results are kept briefly so continuation pages
        # never re-run a multi-hop traversal. The cache is process-local by
        # design: tokens are valid only while this MCP server is alive.
        self.continuation_lock = threading.RLock()
        self.preview_lock = threading.Lock()
        self.preview_best = OrderedDict()
        self.continuation_results: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
        self.continuation_ttl_seconds = 600.0
        self.continuation_max_entries = 8
        self.continuation_tokens: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
        self.continuation_token_max_entries = 64
        # Critical patch-review obligations are process-local and bound to
        # the exact HEAD/source bytes. Candidate delivery rechecks them.
        self.patch_review_gates: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.affected_job_lock = threading.RLock()
        self.affected_job_executor: ThreadPoolExecutor | None = None
        self.affected_jobs: OrderedDict[str, tuple[float, Future[Any]]] = OrderedDict()
        self.affected_job_ttl_seconds = 900.0
        self.affected_job_max_entries = 4
        configured_data_root = data_root or os.environ.get("MYAGENT_MCP_DATA_ROOT")
        if database is None:
            cache = os.environ.get('LOCALAPPDATA' if os.name == 'nt' else 'XDG_CACHE_HOME')
            base = Path(cache) if cache and Path(cache).is_absolute() else Path.home() / '.cache'
            configured_data_root = configured_data_root or base / 'myagent-mcp'
            identity = os.path.normcase(str(self.workspace_root)).encode('utf8', 'surrogatepass')
            database = Path(os.path.abspath(configured_data_root)) / hashlib.sha256(identity).hexdigest() / 'agent.db'
            if database.resolve().is_relative_to(self.workspace_root):
                raise PolicyError('Choose a --data-root outside the workspace for the default cache')
        self.data_root = (
            Path(os.path.abspath(configured_data_root))
            if configured_data_root
            else self.workspace_root
        )
        self._external_storage = False
        requested_database = Path(database)
        if not requested_database.is_absolute():
            requested_database = self.workspace_root / requested_database
        requested_database = Path(os.path.abspath(requested_database))
        try:
            ensure_safe_storage_path(
                requested_database,
                self.workspace_root,
                self.workspace_root,
                allow_external=False,
            )
        except PolicyError:
            # Explicit databases outside the repository are allowed only below
            # the configured data root. Validate before creating any directory.
            ensure_safe_storage_path(
                requested_database,
                self.workspace_root,
                self.data_root,
                allow_external=True,
            )
            self._external_storage = True
        self.database = requested_database.resolve()
        self.database.parent.mkdir(parents=True, exist_ok=True)
        storage_root = self.data_root if self._external_storage else self.workspace_root
        for suffix in ("", "-journal", "-wal", "-shm"):
            ensure_safe_storage_path(
                Path(str(self.database) + suffix),
                self.workspace_root,
                storage_root,
                allow_external=self._external_storage,
            )
        ensure_safe_storage_path(
            self.database,
            self.workspace_root,
            storage_root,
            allow_external=self._external_storage,
        )
        self._code_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="myagent-code-index"
        )
        try:
            self.index = _SerializedCodeIndex(
                self._code_executor,
                self.database,
                self.workspace,
                1_000_000,
                tree_sitter_cache=self.database.parent / "index" / "tree-sitter",
                allow_external_storage=self._external_storage,
            )
        except Exception:
            self._code_executor.shutdown(wait=True, cancel_futures=True)
            self._code_executor = None
            raise
        try:
            self.store = TaskStore(
                self.database,
                project_root=self.workspace_root,
                storage_root=self.database.parent,
                allow_external_storage=self._external_storage,
            )
        except Exception:
            self.index.close()
            self.index = None
            self._code_executor.shutdown(wait=True, cancel_futures=True)
            self._code_executor = None
            raise
        # TaskStore already owns a re-entrant lock for its shared SQLite
        # connection. Expose the same lock to the MCP facade so read and
        # write tools are serialized when FastMCP uses worker threads.
        self.task_lock = self.store._lock
        self.memory_store = ExperienceStore(self.store)
        self.fact_store = ProjectFactStore(self.store)
        from .initial_index import InitialIndexBuild
        self.initial_index = InitialIndexBuild(self)
        self.guard = FreshnessGuard(self.index, build_status=self.initial_index.status)
        self.affected_job_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="myagent-affected-tests"
        )

    def start_background_index(self, *, max_files: int = 1000, budget_seconds: float = 15.0) -> bool:
        return self.initial_index.start(max_files=max_files, budget_seconds=budget_seconds)

    def index_build_status(self) -> dict[str, Any]:
        return self.initial_index.status()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.initial_index.close()
        with self.preview_lock:
            self.preview_best.clear()
        if self.affected_job_executor is not None:
            self.affected_job_executor.shutdown(wait=True, cancel_futures=True)
            self.affected_job_executor = None
        with self.code_lock:
            with self.task_lock:
                if self.store is not None:
                    self.store.close()
                    self.store = None
                if self.index is not None:
                    self.index.close()
                    self.index = None
                if self._code_executor is not None:
                    self._code_executor.shutdown(wait=True, cancel_futures=True)
                    self._code_executor = None

    def check(self) -> dict[str, Any]:
        with self.code_lock:
            return self.guard.check()

    def get_continuation(self, key: str) -> dict[str, Any] | None:
        now = time.monotonic()
        with self.continuation_lock:
            expired = [
                item_key for item_key, (expires, _value)
                in self.continuation_results.items()
                if expires <= now
            ]
            for item_key in expired:
                self.continuation_results.pop(item_key, None)
            item = self.continuation_results.get(key)
            if item is None:
                return None
            self.continuation_results.move_to_end(key)
            return item[1]

    def put_continuation(self, key: str, value: dict[str, Any]) -> None:
        with self.continuation_lock:
            self.continuation_results[key] = (
                time.monotonic() + self.continuation_ttl_seconds,
                value,
            )
            self.continuation_results.move_to_end(key)
            while len(self.continuation_results) > self.continuation_max_entries:
                self.continuation_results.popitem(last=False)

    def issue_continuation_token(self, state: dict[str, Any], *, prefix: str = 'h1.') -> str:
        import copy

        token = prefix + uuid.uuid4().hex
        now = time.monotonic()
        with self.continuation_lock:
            for key, (expires, _value) in list(self.continuation_tokens.items()):
                if expires <= now:
                    self.continuation_tokens.pop(key, None)
            self.continuation_tokens[token] = (
                now + self.continuation_ttl_seconds, copy.deepcopy(state),
            )
            while len(self.continuation_tokens) > self.continuation_token_max_entries:
                self.continuation_tokens.popitem(last=False)
        return token

    def get_continuation_token(self, token: str) -> dict[str, Any] | None:
        import copy

        now = time.monotonic()
        with self.continuation_lock:
            entry = self.continuation_tokens.get(token)
            if entry is None:
                return None
            expires, state = entry
            if expires <= now:
                self.continuation_tokens.pop(token, None)
                return None
            self.continuation_tokens.move_to_end(token)
            return copy.deepcopy(state)

    def submit_affected_job(self, operation: Any) -> str:
        now = time.monotonic()
        with self.affected_job_lock:
            expired = [
                job_id
                for job_id, (expires, future) in self.affected_jobs.items()
                if expires <= now and future.done()
            ]
            for job_id in expired:
                self.affected_jobs.pop(job_id, None)
            while len(self.affected_jobs) >= self.affected_job_max_entries:
                evictable = next(
                    (
                        job_id
                        for job_id, (_expires, future) in self.affected_jobs.items()
                        if future.done()
                    ),
                    None,
                )
                if evictable is None:
                    raise RuntimeError("affected-tests job capacity is full")
                self.affected_jobs.pop(evictable, None)
            job_id = uuid.uuid4().hex
            future = self.affected_job_executor.submit(operation)
            self.affected_jobs[job_id] = (
                now + self.affected_job_ttl_seconds,
                future,
            )
            return job_id

    def get_affected_job(self, job_id: str, wait_seconds: float = 0.0) -> tuple[str, Any] | None:
        now = time.monotonic()
        with self.affected_job_lock:
            item = self.affected_jobs.get(job_id)
            if item is None:
                return None
            expires, future = item
            if expires <= now and future.done():
                self.affected_jobs.pop(job_id, None)
                return None
            self.affected_jobs.move_to_end(job_id)
        # Never hold the job registry lock while waiting: other submissions
        # and status requests must remain independent of this long poll.
        if not future.done() and wait_seconds > 0:
            try:
                future.result(timeout=wait_seconds)
            except TimeoutError:
                pass
        if not future.done():
            return ("running" if future.running() else "queued", None)
        return "completed", future.result()


class _SerializedCodeIndex:
    """Run every SQLite-backed CodeIndex operation on its owner thread."""

    def __init__(self, executor: ThreadPoolExecutor, *args: Any, **kwargs: Any) -> None:
        object.__setattr__(self, "_executor", executor)
        object.__setattr__(self, "_index", executor.submit(CodeIndex, *args, **kwargs).result())
        # Runtime configuration is fixed after construction and its analyzers
        # create request-local parsers. Reading this reference touches no SQL.
        object.__setattr__(self, "_tree_sitter", self._index.tree_sitter)

    def refresh_resumable(self, *, max_files=None):
        from .resumable_index import build_lock, refresh_resumable
        def refresh():
            index = self._index
            with build_lock(index.database_path, index.workspace.root, index.database_path.parent):
                return refresh_resumable(index, max_files=max_files)
        return self._executor.submit(refresh).result()

    def _reference_navigation(self, symbol: str, *, deadline: float, path: str | None = None) -> dict[str, Any]:
        """Interrupt optional SQL discovery on its owner thread, retaining prior rows.

        This bounds SQLite execution, not operating-system IO stalls. The
        handler is request-local and must never affect subsequent tool calls.
        Public reference queries retain their existing contract.
        """
        def query():
            index = self._index
            result = {'references': [], 'candidates': [], 'truncated': False,
                      'budget_exceeded': False}
            expired = lambda: time.monotonic() >= deadline
            index._connection.set_progress_handler(expired, 1000)
            try:
                if path is not None:
                    if path.endswith('.rs'):
                        from .outgoing_navigation import declaration_windows
                        result['outgoing_windows'] = declaration_windows(index, symbol, path, deadline)
                    from .reference_walk import walk_references
                    walk_references(index, symbol, path, deadline=deadline, result=result)
                    return result
                for name in ('find_references', 'find_reference_candidates'):
                    if expired():
                        result.update(truncated=True, budget_exceeded=True)
                        break
                    if name == 'find_references':
                        rows = index.find_references(symbol, limit=64)
                        result['references'] = rows
                        result['truncated'] |= len(rows) >= 64
                    else:
                        candidates = index.find_reference_candidates(symbol, limit=32)
                        result['candidates'] = candidates['candidates']
                        result['truncated'] |= candidates['truncated']
            except sqlite3.OperationalError as exc:
                if getattr(exc, 'sqlite_errorcode', None) != sqlite3.SQLITE_INTERRUPT or not expired():
                    raise
                result.update(truncated=True, budget_exceeded=True)
            finally:
                index._connection.set_progress_handler(None, 0)
            return result
        return self._executor.submit(query).result()

    def __getattr__(self, name: str) -> Any:
        if name == 'tree_sitter':
            return self._tree_sitter
        value = self._executor.submit(lambda: getattr(self._index, name)).result()
        if not callable(value):
            return value

        def invoke(*args: Any, **kwargs: Any) -> Any:
            return self._executor.submit(
                lambda: getattr(self._index, name)(*args, **kwargs)
            ).result()

        return invoke

    def __setattr__(self, name: str, value: Any) -> None:
        if name in {"_executor", "_index", "_tree_sitter"}:
            object.__setattr__(self, name, value)
            return
        self._executor.submit(setattr, self._index, name, value).result()
        if name == 'tree_sitter':
            object.__setattr__(self, '_tree_sitter', value)

"""Bound the initial build in a separate process, leaving query threads free."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

from myagent.processes import sanitized_environment
from .resumable_index import build_lock, checkpoint_path, checkpoint_progress


class InitialIndexBuild:
    def __init__(self, engine):
        self.engine = engine
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.thread = None
        self.process = None
        self.started = None
        self.finished = None
        self.state = 'idle'
        self.error = None
        self.coverage = None
        self.progress = None

    def status(self):
        # No SQLite/query-executor calls: polling must never join the build.
        with self.lock:
            return {'state': self.state, 'automatic': self.started is not None,
                    'coverage': dict(self.coverage) if self.coverage else None,
                    'elapsed_seconds': (round((self.finished or time.monotonic()) - self.started, 3)
                                        if self.started is not None else None),
                    'max_files': getattr(self, 'max_files', None),
                    'budget_seconds': getattr(self, 'budget_seconds', None),
                    'resume_progress': self.progress,
                    **({'error': self.error} if self.error else {})}

    def start(self, *, max_files=1000, budget_seconds=15.0):
        if isinstance(max_files, bool) or not isinstance(max_files, int) or not 1 <= max_files <= 1000:
            raise ValueError('initial index max_files must be between 1 and 1000')
        if isinstance(budget_seconds, bool) or not isinstance(budget_seconds, (int, float)) or not 0 < budget_seconds <= 60:
            raise ValueError('initial index budget_seconds must be between 0 and 60')
        with self.lock:
            if self.thread is not None or self.engine._closed:
                return False
            self.coverage = self.engine.index.index_coverage()
            resumable = self.coverage.get('resumable') and checkpoint_path(self.engine.database).is_file()
            if self.coverage.get('complete') or (self.coverage.get('status') != 'not_run' and not resumable):
                return False
            self.max_files, self.budget_seconds = max_files, budget_seconds
            self.started = time.monotonic()
            self.state = 'running'
            self.thread = threading.Thread(target=self._run, name='myagent-initial-index', daemon=True)
            self.thread.start()
            return True

    def _command(self):
        # Pin this distribution, including an editable checkout. Do not import
        # modules from the user's repository or inherit its PYTHONPATH.
        root = str(Path(__file__).resolve().parent.parent)
        bootstrap = ('import sys; sys.path.insert(0, ' + repr(root) + '); '
                     'from myagent_mcp.initial_index import worker; worker()')
        return [sys.executable, '-I', '-c', bootstrap, str(self.engine.workspace_root),
                str(self.engine.database), str(self.engine.data_root), str(self.max_files),
                str(self.budget_seconds)]

    def _run(self):
        state, error, coverage = 'failed', None, self.coverage
        try:
            with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
                process = subprocess.Popen(self._command(), stdin=subprocess.DEVNULL,
                    stdout=output, stderr=errors, cwd=sys.prefix,
                    env=sanitized_environment(),
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                with self.lock:
                    self.process = process
                deadline = self.started + self.budget_seconds
                while process.poll() is None:
                    if self.cancel.is_set() or time.monotonic() >= deadline:
                        state = 'cancelled' if self.cancel.is_set() else 'timed_out'
                        process.kill()
                        break
                    self.cancel.wait(min(0.05, max(0, deadline - time.monotonic())))
                process.wait()
                if state not in ('cancelled', 'timed_out'):
                    if process.returncode == 124:
                        state = 'timed_out'
                    elif process.returncode != 0:
                        error = f'Initial index worker exited with code {process.returncode}'
                        errors.seek(0, os.SEEK_END)
                        errors.seek(max(0, errors.tell() - 1000))
                        error += ': ' + errors.read(1000).decode('utf-8', errors='replace')
                    else:
                        output.seek(0)
                        result = json.loads(output.read(65537))
                        coverage = result['coverage']
                        # Publish the worker's exact fingerprint, never a
                        # possibly newer third-party rebuild's fingerprint.
                        with self.engine.code_lock:
                            if self.cancel.is_set():
                                state = 'cancelled'
                            else:
                                self.engine.guard.baseline_fingerprint = result['index_fingerprint']
                                state = 'complete' if coverage.get('complete') else 'partial'
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'[:500]
        finally:
            if self.process is not None and self.process.poll() is None:
                self.process.kill()
                self.process.wait()
            try:
                progress = checkpoint_progress(self.engine.database)
            except (OSError, ValueError) as exc:
                progress = None
                error = error or f'Checkpoint unavailable: {exc}'[:500]
            with self.lock:
                self.state, self.error, self.coverage = state, error, coverage
                self.progress = progress
                self.finished = time.monotonic()

    def close(self):
        self.cancel.set()
        if self.thread is not None:
            self.thread.join()


def worker():
    """One writer, one bounded refresh. A hard exit rolls back open SQLite work."""
    workspace, database, data_root, max_files, budget_seconds = sys.argv[1:]
    # This watchdog also bounds an orphan if the client/server disappears.
    watchdog = threading.Timer(float(budget_seconds), lambda: os._exit(124))
    watchdog.daemon = True
    watchdog.start()
    from .engine import DEFAULT_PROTECTED
    from .parser_setup import configure_parsers
    from myagent.code_index import CodeIndex
    from myagent.workspace import Workspace
    root, db = Path(workspace), Path(database)
    # The worker owns this lock until exit; explicit --resume uses the same lock.
    with build_lock(db, root, Path(data_root)):
        configure_parsers()
        index = CodeIndex(db, Workspace(root, DEFAULT_PROTECTED), 1_000_000,
                          tree_sitter_cache=db.parent / 'index' / 'tree-sitter',
                          allow_external_storage=True)
        try:
            # Another server may have finished while we waited for the lock.
            coverage = index.index_coverage()
            if coverage.get('status') == 'not_run' or (not coverage.get('complete') and
                    coverage.get('resumable') and checkpoint_path(db).is_file()):
                from .resumable_index import refresh_resumable
                refresh_resumable(index, max_files=int(max_files))
            print(json.dumps({'coverage': index.index_coverage(),
                              'index_fingerprint': index.index_fingerprint()}), flush=True)
        finally:
            index.close()
    watchdog.cancel()

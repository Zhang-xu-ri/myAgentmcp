"""Bind the existing L4 checkpoints to actual source bytes before reusing them."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
from contextlib import contextmanager

from myagent.code_index import CODE_INDEX_DERIVATION_VERSION, _load_index_checkpoint
from myagent.javascript_paths import JavaScriptPathAliases
from myagent.storage import ensure_safe_storage_path


def checkpoint_path(database):
    database = Path(database)
    return database.with_name(database.name + '.resume.json')


@contextmanager
def build_lock(database, root, data_root):
    db = Path(database)
    lock_path = db.with_name(db.name + '.initial-index.lock')
    for path in (lock_path, db, *(Path(str(db) + suffix) for suffix in ('-wal', '-shm', '-journal'))):
        ensure_safe_storage_path(path, root, data_root, allow_external=True)
    with open(lock_path, 'a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            if lock.tell() == 0:
                lock.write(b'0')
                lock.flush()
            while True:
                lock.seek(0)
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.05)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def checkpoint_progress(database):
    path = checkpoint_path(database)
    if not path.is_file():
        return None
    # Checkpoints contain paths and hashes, not source. Keep polling bounded.
    if path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError('index checkpoint exceeds 16 MiB')
    state = _load_index_checkpoint(path)
    return {'completed_file_count': len(state.get('completed_paths', [])),
            'context_file_count': state.get('context_cursor', 0),
            'derived_edges_pending': bool(state.get('derived_edges_pending')),
            'checkpoint': str(path)}


class _BoundWorkspace:
    def __init__(self, workspace, hashes):
        self.original, self.hashes = workspace, hashes

    def __getattr__(self, name):
        return getattr(self.original, name)

    def snapshot(self, path, **kwargs):
        snapshot = self.original.snapshot(path, **kwargs)
        if snapshot.exists and (snapshot.path not in self.hashes or
                                snapshot.sha256 != self.hashes[snapshot.path]):
            raise ValueError(f'source changed during resumable indexing: {snapshot.path}')
        return snapshot


def refresh_resumable(index, *, max_files=None):
    if max_files is not None and (isinstance(max_files, bool) or not isinstance(max_files, int) or max_files < 1):
        raise ValueError('max_files must be a positive integer or None')
    workspace = index.workspace
    checkpoint = checkpoint_path(index.database_path)
    for path in (checkpoint, checkpoint.with_name('.' + checkpoint.name + '.tmp')):
        ensure_safe_storage_path(path, workspace.root, index.database_path.parent, allow_external=True)
    paths = index._iter_indexable_workspace_paths()
    artifacts = {index.database_path, checkpoint, checkpoint.with_name('.' + checkpoint.name + '.tmp'),
                 Path(str(index.database_path) + '.initial-index.lock'),
                 *(Path(str(index.database_path) + suffix) for suffix in ('-wal', '-shm', '-journal'))}
    paths = [path for path in paths if workspace.root / path not in artifacts and
             not (workspace.root / path).is_relative_to(index.tree_sitter.cache_root)]
    aliases = JavaScriptPathAliases(workspace, paths, index.max_file_bytes, workspace_discovered=True)
    # Hash source/config bytes, not unrelated binaries/documents. Include all
    # discovered path names because module resolution also depends on existence.
    sources = [path for path in paths if Path(path).suffix.lower() in index.EXTENSIONS
               or path in aliases.configs]
    hashes = {path: workspace.hash_file(path) for path in sources}
    identity = {'paths': paths, 'hashes': hashes, 'aliases': aliases.digest,
                'version': CODE_INDEX_DERIVATION_VERSION, 'max_file_bytes': index.max_file_bytes,
                'analyzers': {language: index.tree_sitter.preferred_analyzer(language)
                              for language in sorted(set(index.EXTENSIONS.values()))}}
    snapshot_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if checkpoint.exists():
        state = _load_index_checkpoint(checkpoint)
        if state.get('snapshot_id') != snapshot_id:
            # Only discard our queue, never source or task data. Existing rows
            # are rechecked by refresh; unchanged files need no reparsing.
            checkpoint.unlink()
    coverage = index.index_coverage()
    coverage.update(status='building', complete=False, resumable=True)
    index._store_index_coverage(coverage)
    index._connection.commit()
    # Check every actual read against this pass's binding as well; cached
    # context must not be combined with freshly changed source bytes.
    index.workspace = _BoundWorkspace(workspace, hashes)
    try:
        result = index.refresh(max_files=max_files, checkpoint_path=checkpoint, snapshot_id=snapshot_id)
    finally:
        index.workspace = workspace
    result['resume_progress'] = checkpoint_progress(index.database_path)
    return result

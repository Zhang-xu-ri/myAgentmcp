"""Copy installed Node packages beside disposable source, without source links."""
from hashlib import sha256
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import json
import os
from pathlib import Path
import stat
import time

MARKER = '.myagent-node-dependencies.json'
MAX_FILES = 40000
MAX_BYTES = 512 * 1024 * 1024
_PREPARATION = ContextVar('myagent_dependency_preparation', default=None)


@contextmanager
def dependency_preparation_budget():
    """One bounded setup allowance shared by nested fixed-check plans."""
    state = _PREPARATION.get()
    token = None
    if state is None:
        state = {'seconds': 0.0}
        token = _PREPARATION.set(state)
    start = min(120.0, state['seconds'])
    try:
        yield lambda: min(120.0, state['seconds']) - start
    finally:
        if token is not None:
            _PREPARATION.reset(token)


def _measure_preparation(operation):
    @wraps(operation)
    def measured(*args, **kwargs):
        started = time.monotonic()
        try:
            return operation(*args, **kwargs)
        finally:
            state = _PREPARATION.get()
            if state is not None:
                state['seconds'] += time.monotonic() - started
    return measured


def _files(root, packages=None):
    root_info = root.lstat()
    if (not stat.S_ISDIR(root_info.st_mode) or stat.S_ISLNK(root_info.st_mode)
            or getattr(root_info, 'st_file_attributes', 0) & 0x400):
        raise ValueError('Node dependency root must be a regular installed directory')
    paths, size = [], 0
    for directory, dirs, files in os.walk(root, followlinks=False):
        for name in [*dirs, *files]:
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            if packages is not None and not any(relative == p or relative.startswith(p + '/')
                                                or p.startswith(relative + '/') for p in packages):
                if name in dirs:
                    dirs.remove(name)
                continue
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode):
                if not path.resolve().is_relative_to(root):
                    raise ValueError('Node dependency link leaves the installed tree: ' + str(path))
            elif getattr(info, 'st_file_attributes', 0) & 0x400:
                raise ValueError('Node dependency copy cannot follow a junction: ' + str(path))
            elif stat.S_ISDIR(info.st_mode):
                continue
            elif not stat.S_ISREG(info.st_mode):
                raise ValueError('Node dependency copy contains a special file')
            size += info.st_size
            paths.append(path.relative_to(root))
            if len(paths) > MAX_FILES or size > MAX_BYTES:
                raise ValueError('Installed Node dependency copy exceeds 40000 files or 512 MiB')
    return sorted(paths), size


@_measure_preparation
def _digest(root, destination=None, packages=None):
    from .contract_verification import _SnapshotReader
    paths, size = _files(root, packages)
    reader = _SnapshotReader(max_bytes=MAX_BYTES)

    def inspect(relative):
        path = root / relative
        target = destination / relative if destination is not None else None
        if target is not None:
            target.parent.mkdir(parents=True, exist_ok=True)
        if path.is_symlink():
            linked = path.resolve().relative_to(root)
            content = 'link:' + linked.as_posix()
            if target is not None:
                target.symlink_to(os.path.relpath(destination / linked, target.parent),
                                  target_is_directory=path.is_dir())
        else:
            content = reader.digest(path, target)
            if target is not None and os.name != 'nt':
                target.chmod(stat.S_IMODE(path.stat().st_mode))
        return relative.as_posix(), content

    entries = reader.collect(paths, inspect)
    digest = sha256()
    for relative, content in sorted(entries.items()):
        digest.update(relative.encode('utf-8') + b'\0' + content.encode() + b'\n')
    return {'files': len(paths), 'bytes': size, 'sha256': digest.hexdigest()}


def dependency_parent(parent):
    parent = Path(parent)
    return next((p for p in (parent, *parent.parents)
                 if (p / MARKER).is_file() and (p / 'node_modules').is_dir()), parent)


def stage_node_dependencies(source_root, destination_parent, *, cache_parent=None):
    """One independent install serves sibling current/baseline source trees.

    No installer runs, and writes never pass through to the original install.
    A nested verification can inherit only a copied install bearing our
    checksum marker; unrelated ancestor node_modules directories are not used.
    """
    source_root = Path(source_root)
    parent = dependency_parent(cache_parent) if cache_parent is not None else Path(destination_parent)
    source = source_root / 'node_modules'
    measured = None
    if not source.exists():
        inherited = next((p for p in source_root.parents
                          if (p / MARKER).is_file() and (p / 'node_modules').is_dir()), None)
        if inherited is None:
            return None
        marker, source = inherited / MARKER, inherited / 'node_modules'
        expected = json.loads(marker.read_text(encoding='utf-8'))
        measured = _digest(source)
        if measured != {k: expected[k] for k in ('files', 'bytes', 'sha256')}:
            raise ValueError('Inherited Node dependency copy changed')
    if source.is_symlink() or getattr(source.lstat(), 'st_file_attributes', 0) & 0x400:
        raise ValueError('Node dependency root must be a regular installed directory')
    destination = parent / 'node_modules'
    from .node_dependency_selection import selected_packages
    packages = selected_packages(source_root, source)
    if destination.exists():
        marker = parent / MARKER
        expected = json.loads(marker.read_text(encoding='utf-8')) if marker.is_file() else None
        selection = expected.get('packages') if expected else None
        if selection is not None and (packages is None or not set(packages) <= set(selection)):
            raise ValueError('New check needs additional Node packages; prepare fresh verification state with the whole check plan')
        measured = measured if measured is not None else _digest(source, packages=selection)
        snapshot = {k: expected[k] for k in ('files', 'bytes', 'sha256')} if expected else None
        if (measured != snapshot or source != destination and _digest(destination) != snapshot):
            raise ValueError('Installed Node dependencies changed; use a fresh verification state')
        return expected
    destination.mkdir()
    # Capture copied bytes, not original timestamps or links. Later checks
    # reject any dependency writes made by either baseline or candidate.
    copied = {**_digest(source, destination, packages=packages), 'packages': packages}
    (parent / MARKER).write_text(json.dumps(copied), encoding='utf-8')
    return copied


def check_node_dependencies(parent, expected):
    if expected is not None and _digest(Path(parent) / 'node_modules') != {
            k: expected[k] for k in ('files', 'bytes', 'sha256')}:
        raise ValueError('Check modified its disposable Node dependency copy')

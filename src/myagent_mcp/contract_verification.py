"""Explicit language-neutral compatibility and requirement checks through CLI or MCP.

A spec supplies an argv command, one probe file, and optional explicitly declared
baseline/current changes. The command emits {"observations": [{"id": ..., "value": ...}]}.
Default probes run in disposable HEAD/current snapshots; requirement mode runs
current code only against every declared target. Receipts remain separate.
A pass applies only to these observations, never to all repository behavior.
"""
from __future__ import annotations

import hashlib
from io import StringIO
from itertools import product
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
import uuid
from copy import deepcopy
from typing import Any

from myagent.errors import PolicyError
from myagent.storage import ensure_safe_storage_path
from myagent.workspace import Workspace

MAX_BYTES = 128 * 1024 * 1024
MAX_FILES = 20_000
MAX_OUTPUT = 256_000
RECEIPT = 'contract-verification.json'
REQUIREMENTS_RECEIPT = 'requirements-verification.json'
INPUT_HISTORY = 'requirements-input-history.json'
MAX_INPUT_HISTORY_RUNS = 8
MAX_INPUT_HISTORY_BYTES = 1_500_000
MAX_CANDIDATE_CHECK_BATCHES = 8
_RECEIPT_LOCK = threading.RLock()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _hash(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _git(workspace: Workspace, *args: str) -> bytes:
    return subprocess.check_output(
        ['git', '-C', str(workspace.root), *args], stdin=subprocess.DEVNULL,
        stderr=subprocess.PIPE, timeout=10,
        env={**os.environ, 'GIT_OPTIONAL_LOCKS': '0', 'GIT_TERMINAL_PROMPT': '0'},
    )


class _SnapshotReader:
    """One bounded byte budget across the readers of a single fresh snapshot."""

    def __init__(self, *, max_bytes=None):
        self.total = 0
        self.max_bytes = MAX_BYTES if max_bytes is None else max_bytes
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.buffers = threading.local()

    def digest(self, path, target=None) -> str:
        if not hasattr(self.buffers, 'value'):
            self.buffers.value = bytearray(64 * 1024)
        view = memoryview(self.buffers.value)
        digest = hashlib.sha256()
        # Read every byte; no timestamp cache or source hardlinks. Checking
        # actual bytes also catches files that grow after metadata inspection.
        with open(path, 'rb') as stream, (open(target, 'wb') if target is not None else nullcontext()) as output:
            while not self.stopped.is_set():
                size = stream.readinto(self.buffers.value)
                if not size:
                    break
                with self.lock:
                    self.total += size
                    if self.total > self.max_bytes:
                        raise ValueError('Source snapshot grew beyond its byte budget')
                digest.update(view[:size])
                if output is not None:
                    output.write(view[:size])
        if self.stopped.is_set():
            raise ValueError('Snapshot verification stopped after a reader failure')
        return digest.hexdigest()

    def collect(self, paths, operation) -> dict[str, str]:
        def read(path):
            try:
                if self.stopped.is_set():
                    raise ValueError('Snapshot verification stopped after a reader failure')
                return operation(path)
            except Exception:
                self.stopped.set()
                raise

        if len(paths) < 64:
            return dict(item for path in paths if (item := read(path)) is not None)
        result = {}
        workers = 8 if os.name == 'nt' and len(paths) >= 512 else 4
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='myagent-verify-hash') as pool:
            for start in range(0, len(paths), 64):
                result.update(item for item in pool.map(read, paths[start:start + 64]) if item is not None)
        return result


def _snapshot(workspace: Workspace, destination: Path | None = None, *, node_dependency_parent=None) -> dict[str, str]:
    """Hash actual tracked and nonignored untracked files, with bounded storage."""
    paths = sorted(set(_git(workspace, 'ls-files', '--cached', '--others', '--exclude-standard', '-z').decode('utf-8').split('\0')) - {''})
    if len(paths) > MAX_FILES:
        raise ValueError(f'Source snapshot exceeds {MAX_FILES} files')
    reader = _SnapshotReader()
    # Git gives us repository-relative paths. Resolve each file through
    # Workspace.resolve() used to repeat Windows parent resolution hundreds of
    # times per snapshot. Validate each parent once, then read the exact
    # confined path while still rejecting links, reparse points and specials.
    safe_directories: set[Path] = {workspace.root}
    directory_lock = threading.Lock()

    def direct_path(relative: str) -> Path:
        path = Path(relative)
        if (path.is_absolute() or path.root or path.drive or '\x00' in relative or '\\' in relative
                or any(part in ('', '.', '..') for part in path.parts)):
            raise ValueError(f'Invalid repository-relative snapshot path: {relative}')
        absolute = workspace.root.joinpath(*path.parts)
        parents = list(absolute.parents)
        parents.reverse()
        for parent in parents:
            if parent in safe_directories:
                continue
            with directory_lock:
                if parent in safe_directories:
                    continue
                try:
                    metadata = parent.lstat()
                except FileNotFoundError:
                    continue
                if (not stat.S_ISDIR(metadata.st_mode) or stat.S_ISLNK(metadata.st_mode)
                        or getattr(metadata, 'st_file_attributes', 0) & 0x400):
                    raise ValueError(f'Source snapshot cannot traverse a link or special directory: {relative}')
                safe_directories.add(parent)
        return absolute

    def copy_file(relative):
        if workspace.is_protected(relative):
            return None
        absolute = direct_path(relative)
        try:
            metadata = absolute.lstat()
        except FileNotFoundError:  # A tracked deletion is absent from the current snapshot.
            return None
        if (not stat.S_ISREG(metadata.st_mode) or stat.S_ISLNK(metadata.st_mode)
                or getattr(metadata, 'st_file_attributes', 0) & 0x400):
            raise ValueError(f'Source snapshot cannot represent a link, submodule or special file: {relative}')
        if metadata.st_size > MAX_BYTES:
            raise ValueError('Source snapshot exceeds 128 MiB; use a smaller repository checkout')
        target = None
        if destination is not None:
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
        digest = reader.digest(absolute, target)
        if target is not None:
            target.chmod(stat.S_IMODE(metadata.st_mode))
        return relative, digest

    manifest = reader.collect(paths, copy_file)
    if destination is not None and not any(path.startswith('node_modules/') for path in manifest):
        from .node_dependencies import stage_node_dependencies
        stage_node_dependencies(workspace.root, destination.parent, cache_parent=node_dependency_parent)
    return manifest


def _head_snapshot(workspace: Workspace, head: str, target: Path) -> dict[str, str]:
    """Read committed blobs directly; archive attributes must not rewrite evidence."""
    entries = []
    destinations = set()
    text_links = None
    total = 0
    for entry in _git(workspace, 'ls-tree', '-rlz', head).split(b'\0'):
        if not entry:
            continue
        metadata, name = entry.split(b'\t', 1)
        relative = name.decode('utf-8')
        if workspace.is_protected(relative):
            continue
        mode, kind, object_id, size = metadata.split()
        if mode == b'120000' and kind == b'blob':
            if text_links is None:
                text_links = _git(workspace, 'config', '--bool', '--default', 'true', '--get', 'core.symlinks').strip() == b'false'
            if not text_links:
                raise ValueError(f'HEAD snapshot cannot represent a link or submodule: {relative}')
        elif mode not in {b'100644', b'100755'} or kind != b'blob':
            raise ValueError(f'HEAD snapshot cannot represent a link or submodule: {relative}')
        path = Path(relative)
        if path.is_absolute() or path.drive or path.root or '..' in path.parts or '\\' in relative or path in destinations:
            raise ValueError('Invalid committed source path')
        destinations.add(path)
        total += int(size)
        entries.append((relative, mode, object_id, int(size)))
        if total > MAX_BYTES or len(entries) > MAX_FILES:
            raise ValueError('HEAD snapshot exceeds file/byte budget')
    if len(entries) < 256:
        return _write_head_blobs(workspace, target, entries)
    # Each reader owns its Git pipe. Distribute disjoint files, never share
    # a temporary checkout between probes or buffer an entire tree in memory.
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix='myagent-verify-git') as pool:
        jobs = [pool.submit(_write_head_blobs, workspace, target, entries[i::4]) for i in range(4)]
        hashes = {key:value for job in jobs for key,value in job.result().items()}
    return {entry[0]:hashes[entry[0]] for entry in entries}


def _write_head_blobs(workspace, target, entries):
    manifest = {}
    process = subprocess.Popen(
        ['git', '-C', str(workspace.root), 'cat-file', '--batch'],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    try:
        for relative, mode, object_id, size in entries:
            process.stdin.write(object_id + b'\n')
            process.stdin.flush()
            header = process.stdout.readline().split()
            if header != [object_id, b'blob', str(size).encode()]:
                raise ValueError('Unexpected committed blob header')
            blob = process.stdout.read(size)
            if len(blob) != size or process.stdout.read(1) != b'\n':
                raise ValueError('Incomplete committed blob')
            if mode == b'120000':
                # Git with core.symlinks=false checks out the blob as literal text.
                # Never resolve the target encoded in it or create an actual link.
                current = workspace.root
                for part in Path(relative).parts:
                    current = current / part
                    info = current.lstat()
                    if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                        raise ValueError(f'Source snapshot cannot traverse a link: {relative}')
                if (not stat.S_ISREG(info.st_mode) or info.st_size != size
                        or workspace.hash_file(relative) != _hash(blob)):
                    raise ValueError(f'Git link text differs from the committed blob: {relative}')
                mode = b'100644'
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(blob)
            destination.chmod(int(mode, 8) & 0o777)
            manifest[relative] = _hash(blob)
        process.stdin.close()
        if process.wait(timeout=10):
            raise ValueError('Git could not read the committed source snapshot')
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
        process.stdin.close()
        process.stdout.close()
    return manifest


def _file_hashes(root: Path) -> dict[str, str]:
    paths = []
    declared_bytes = 0
    directories = [root]
    while directories:
        with os.scandir(directories.pop()) as entries:
            for entry in entries:
                metadata = entry.stat(follow_symlinks=False)
                if stat.S_ISLNK(metadata.st_mode) or getattr(metadata, 'st_file_attributes', 0) & 0x400:
                    raise ValueError('Probe created a link in its source snapshot')
                if stat.S_ISDIR(metadata.st_mode):
                    directories.append(Path(entry.path))
                    continue
                if not stat.S_ISREG(metadata.st_mode):
                    raise ValueError('Probe created a special file in its source snapshot')
                declared_bytes += metadata.st_size
                if declared_bytes > MAX_BYTES or len(paths) >= MAX_FILES:
                    raise ValueError('Probe snapshot exceeded budget')
                paths.append(entry.path)
    reader = _SnapshotReader()

    def digest_file(path):
        return Path(path).relative_to(root).as_posix(), reader.digest(path)

    return reader.collect(paths, digest_file)


def _snapshot_changes(expected, actual):
    """Report bounded file witnesses without exempting generated artifacts."""
    counts = {'added': 0, 'modified': 0, 'deleted': 0}
    items = []
    for path in sorted(expected.keys() | actual.keys()):
        before, after = expected.get(path), actual.get(path)
        if before == after:
            continue
        kind = 'added' if before is None else 'deleted' if after is None else 'modified'
        counts[kind] += 1
        if len(items) < 8:
            items.append({'path': path[:400], 'path_truncated': len(path) > 400,
                          'kind': kind, 'before_sha256': before, 'after_sha256': after})
    return {'counts': counts, 'items': items, 'omitted': sum(counts.values()) - len(items),
            'guidance': 'The check changed its disposable source tree. Generated caches/build outputs '
                        'also count as additions; disable or redirect them in the project check configuration. '
                        'Do not ignore source changes or weaken original assertions.'}


def _observations(stdout: bytes, *, max_observations: int = 128, max_id_chars: int = 160) -> dict[str, Any]:
    def invalid_constant(value: str):
        raise ValueError(f'Nonfinite JSON value: {value}')

    payload = json.loads(stdout.decode('utf-8'), parse_constant=invalid_constant)
    rows = payload.get('observations') if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not 1 <= len(rows) <= max_observations:
        raise ValueError(f'Probe must emit between 1 and {max_observations} observations')
    result = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {'id', 'value'}:
            raise ValueError('Each observation must contain exactly id and value')
        name = row['id']
        if not isinstance(name, str) or not 1 <= len(name) <= max_id_chars or name in result:
            raise ValueError('Observation IDs must be nonempty, bounded and unique')
        _json(row['value'])  # Validate stable JSON types before comparing.
        result[name] = row['value']
    return result


def _probe_diagnostics(payload, observations, *, priority_ids=()):
    """Keep optional caller-reported detail separate from compared observations."""
    if 'diagnostics' not in payload:
        return None
    rows = payload['diagnostics']
    result = {'items': [], 'omitted': 0, 'invalid': 0,
              'scope': 'Caller-reported probe diagnostics, not verified execution traces or assertions. '
                       'Never included in equality checks or pass/fail decisions.'}
    if not isinstance(rows, list):
        return {**result, 'invalid': 1}
    preferred, fallback, valid = [], [], 0
    priority_ids = set(priority_ids)
    for row in rows:
        if (not isinstance(row, dict) or set(row) != {'id', 'value'}
                or not isinstance(row['id'], str) or row['id'] not in observations):
            result['invalid'] += 1
        else:
            valid += 1
            selected = preferred if row['id'] in priority_ids else fallback
            if len(selected) < 8:
                selected.append(row)
    result['items'] = [{'id': row['id'], 'value': _bounded_value(row['value'])}
                       for row in (preferred + fallback)[:8]]
    result['omitted'] = valid - len(result['items'])
    if priority_ids:
        result['selection'] = 'differing_observations_first'
    return result


def _run(command: list[str], root: Path, probe: Path, logs: Path, timeout: float, *,
         max_observations: int = 128, max_id_chars: int = 160, output_prefix: str | None = None,
         diagnostic_expected: dict | None = None) -> dict:
    argv = [part.replace('{probe}', str(probe)).replace('{workspace}', str(root)) for part in command]
    python_paths = [str(root)]
    if (root / 'src').is_dir():
        python_paths.append(str(root / 'src'))
    env = {**_probe_environment(), 'PYTHONPATH': os.pathsep.join(python_paths), 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONIOENCODING': 'utf-8'}
    env.pop('PYTHONHOME', None)
    # With a restricted PATH, Windows Node otherwise falls back to a relative
    # `undefined/temp` under the source tree. Each run owns its scratch space.
    if _private_windows_temp(env):
        scratch = tempfile.mkdtemp(prefix='probe-',dir=logs.parent)
        env.update(TEMP=scratch,TMP=scratch)
    started = time.monotonic()
    reason = None
    with logs.with_suffix('.out').open('wb') as out, logs.with_suffix('.err').open('wb') as err:
        process = subprocess.Popen(argv, cwd=root, env=env, stdin=subprocess.DEVNULL,
                                   stdout=out, stderr=err, start_new_session=os.name != 'nt')
        while process.poll() is None:
            if time.monotonic() - started > timeout:
                reason = 'timeout'
            elif sum(logs.with_suffix(s).stat().st_size for s in ('.out', '.err')) > MAX_OUTPUT:
                reason = 'output_limit'
            if reason:
                if os.name == 'nt':
                    subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
                else:
                    import signal
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
                break
            time.sleep(0.02)
    result = {'exit_code': process.returncode, 'latency_ms': round((time.monotonic() - started) * 1000),
              'error': reason, 'observations': {}}
    size = sum(logs.with_suffix(suffix).stat().st_size for suffix in ('.out', '.err'))
    if size > MAX_OUTPUT:
        result['error'] = 'output_limit'
    elif process.returncode:
        result['error'] = reason or 'command_failed'
    elif not reason:
        try:
            stdout = logs.with_suffix('.out').read_bytes()
            if output_prefix is not None:
                prefix = output_prefix.encode('utf-8')
                records = [line[len(prefix):] for line in stdout.split(b'\n') if line.startswith(prefix)]
                if len(records) != 1:
                    raise ValueError('Generated checks must emit exactly one result record')
                result['stdout_log_bytes'] = max(0, len(stdout) - len(prefix) - len(records[0]) - 1)
                stdout = records[0]
            result['observations'] = _observations(stdout,
                                                  max_observations=max_observations, max_id_chars=max_id_chars)
            differing = [name for name, value in result['observations'].items()
                         if diagnostic_expected is not None and name in diagnostic_expected
                         and _json(value) != _json(diagnostic_expected[name])]
            diagnostics = _probe_diagnostics(json.loads(stdout.decode('utf-8')), result['observations'],
                                             priority_ids=differing)
            if diagnostics is not None:
                result['probe_diagnostics'] = diagnostics
            if output_prefix is not None:
                result['input_trace'] = json.loads(stdout.decode('utf-8')).get('input_trace')
                result['predicate_trace'] = json.loads(stdout.decode('utf-8')).get('predicate_trace')
        except (ValueError, TypeError, RecursionError) as exc:
            result['error'] = f'invalid_observations: {exc}'
            if output_prefix is None:
                result['output_guidance'] = (
                    'The entire stdout must be one JSON object with a nonempty observations array '
                    'of {id,value} entries and unique IDs. No partial output was accepted. '
                    'If imports, the tested function or a test runner print logs, capture or redirect '
                    'those logs to stderr before printing the single final JSON object. For Python '
                    'in-process calls use contextlib.redirect_stdout(sys.stderr); subprocess output '
                    'needs its own capture. Keep the original cases and expectations; this is an '
                    'output protocol failure, not a behavioral verdict.'
                )
    with logs.with_suffix('.err').open('rb') as stream:
        stderr = stream.read(MAX_OUTPUT + 1)
    if output_prefix is not None and len(stderr) <= MAX_OUTPUT:
        marker = (output_prefix + 'stage:').encode('utf-8')
        ordinary, stage = [], None
        for line in stderr.splitlines(keepends=True):
            if line.startswith(marker) and len(line) <= 2048:
                try:
                    value = json.loads(line[len(marker):])
                    if (isinstance(value, dict) and set(value) == {'phase', 'check_id'}
                            and isinstance(value['phase'], str)
                            and value['phase'] in {'capture_before', 'action', 'capture_after', 'predicate', 'after_action', 'result'}
                            and (value['check_id'] is None or isinstance(value['check_id'], str) and len(value['check_id']) <= 160)):
                        stage = value
                        continue
                except (ValueError, UnicodeError, RecursionError):
                    pass
            ordinary.append(line)
        stderr = b''.join(ordinary)
        if stage is not None and result['error']:
            result['execution_stage'] = {**stage,
                'scope': 'Last emitted check stage only; not proof of the cause or of completed checks.'}
    if len(stderr) > 2000:
        # The final exception/collection error is often below a long traceback.
        # Keep the same content budget while exposing both ends, never parse
        # omitted log bytes as observations or treat the excerpt as a full log.
        result['stderr_excerpt'] = (stderr[:1000].decode('utf-8', errors='replace') +
            '\n... [stderr middle omitted] ...\n' + stderr[-1000:].decode('utf-8', errors='replace'))
        result['stderr_omitted_bytes'] = len(stderr) - 2000
    else:
        result['stderr_excerpt'] = stderr.decode('utf-8', errors='replace')
    return result


def _storage(engine, name: str) -> Path:
    return ensure_safe_storage_path(engine.database.parent / name, engine.workspace_root,
                                    engine.database.parent, allow_external=engine._external_storage)


def _coverage_matrix(spec: dict, targets: dict) -> dict | None:
    """Validate caller labels; they are not instrumented input/branch coverage."""
    matrix = spec.get('coverage_matrix')
    if matrix is None:
        return None
    if (spec.get('mode') != 'requirements' or not isinstance(matrix, dict)
            or set(matrix) != {'axes', 'cases'}):
        raise ValueError('coverage_matrix requires requirements mode and exactly axes/cases')
    axes, cases = matrix['axes'], matrix['cases']
    label = lambda value: isinstance(value, str) and 1 <= len(value) <= 48 and bool(value.strip())
    if (not isinstance(axes, dict) or not 1 <= len(axes) <= 4
            or any(not label(key) or not isinstance(values, list) or not 1 <= len(values) <= 16
                   or any(not label(value) for value in values) or len(set(values)) != len(values)
                   for key, values in axes.items())):
        raise ValueError('coverage_matrix axes need 1–4 names, each with 1–16 unique bounded string labels')
    if math.prod(map(len, axes.values())) > 128:
        raise ValueError('coverage_matrix exceeds 128 combinations')
    if not isinstance(cases, dict) or len(cases) > 128:
        raise ValueError('coverage_matrix cases must map at most 128 expected observation IDs to axis labels')
    coordinates = {}
    for name, values in cases.items():
        if (name not in targets or not isinstance(values, dict) or values.keys() != axes.keys()
                or any(values[key] not in axes[key] for key in axes)):
            raise ValueError('Each coverage case needs a declared requirement observation ID and one valid label per axis')
        coordinate = tuple(values[key] for key in axes)
        if coordinate in coordinates:
            raise ValueError('coverage_matrix cannot assign multiple case IDs to the same combination')
        coordinates[coordinate] = name
    return {'axes': axes, 'coordinates': coordinates}


def _coverage_result(matrix: dict | None, observed: dict, passed: set[str]) -> dict:
    if matrix is None:
        return {'status': 'not_declared', 'instrumented': False}
    axes, coordinates = matrix['axes'], matrix['coordinates']
    missing = [dict(zip(axes, values)) for values in product(*axes.values())
               if coordinates.get(values) not in observed]
    return {'status': 'incomplete' if missing else 'complete',
            'scope': 'caller_declared_matrix_only', 'instrumented': False,
            'interpretation': 'Counts declared labels with emitted observation IDs, not executed branches or proof of input coverage.',
            'axes': axes, 'combinations': math.prod(map(len, axes.values())),
            'observed_combinations': sum(name in observed for name in coordinates.values()),
            'passing_combinations': sum(name in passed for name in coordinates.values()),
            'missing_combination_count': len(missing), 'missing_combinations': missing[:8],
            'missing_combinations_truncated': len(missing) > 8}


def _requirement_relations(spec: dict, targets: dict) -> dict:
    relations = spec.get('expected_relations', {})
    if (not isinstance(relations, dict) or len(relations) + len(targets) > 128
            or any(not isinstance(name, str) or not 1 <= len(name) <= 160 for name in relations)
            or relations.keys() & targets.keys()):
        raise ValueError('expected_relations and expected_current need unique, disjoint IDs, at most 128 combined')
    if relations and spec.get('mode') != 'requirements':
        raise ValueError('expected_relations requires requirements mode')
    for rule in relations.values():
        if (not isinstance(rule, dict) or set(rule) != {'relation', 'requirement'}
                or rule['relation'] not in ('equal', 'prefix', 'preserves')
                or not isinstance(rule['requirement'], str) or not rule['requirement'].strip()
                or len(rule['requirement']) > 2000):
            raise ValueError('Each expected_relations rule needs relation=equal|prefix|preserves and a 1–2000 character requirement quote')
    return relations


def _preservation_changes(before: Any, after: Any, *, exact=False, limit=16) -> dict:
    """Locate changed JSON fields. Preservation permits additions, exact comparison reports them."""
    pending, violations, count, checked = [('', before, after, None)], [], 0, 0

    def changed(path, reason, old, new=None):
        nonlocal count
        count += 1
        if len(violations) < limit:
            violations.append({'json_pointer': path[:600], 'pointer_truncated': len(path) > 600,
                'reason': reason, **({'before': _bounded_value(old)} if reason not in {'added_key', 'added_item'} else {}),
                **({'after': _bounded_value(new)} if reason not in {'missing_key', 'missing_item'} else {})})

    while pending and checked < 20_000:
        path, old, new, missing = pending.pop()
        checked += 1
        if missing:
            changed(path, missing, old, new)
        elif isinstance(old, dict):
            if not isinstance(new, dict):
                changed(path, 'type_changed', old, new)
                continue
            if exact:
                for key in new:
                    if key not in old:
                        child = path + '/' + key.replace('~', '~0').replace('/', '~1')
                        pending.append((child, None, new[key], 'added_key'))
            for key in reversed(list(old)):
                child = path + '/' + key.replace('~', '~0').replace('/', '~1')
                pending.append((child, old[key], new.get(key), 'missing_key' if key not in new else None))
        elif isinstance(old, list):
            if not isinstance(new, list):
                changed(path, 'type_changed', old, new)
                continue
            if exact:
                for i in range(len(new) - 1, len(old) - 1, -1):
                    pending.append((path + '/' + str(i), None, new[i], 'added_item'))
            for i in range(len(old) - 1, -1, -1):
                pending.append((path + '/' + str(i), old[i], new[i] if i < len(new) else None,
                                'missing_item' if i >= len(new) else None))
        elif _json(old) != _json(new):
            changed(path, 'value_changed', old, new)
    return {'complete': not pending, 'nodes_checked': checked, 'violation_count': count,
            'violations': violations, 'violations_truncated': bool(pending) or count > len(violations),
            'scope': 'exact JSON fields' if exact else 'old JSON values only; new object keys and array appends allowed'}


def _preservation_target_error(relation: str, value: Any) -> str | None:
    if (relation == 'preserves' and isinstance(value, dict) and 'before' in value
            and not isinstance(value['before'], (dict, list))):
        return ('preserves requires an existing object or array before action_source, not a boolean predicate '
                'or scalar. Select the object itself (for example result), not result.state === "fail". '
                'Use equal for a scalar field; check absent-state creation separately with a boolean check.')
    return None


def _comparison_review(receipt: dict) -> dict | None:
    """Explain exact failed comparisons without changing or narrowing their contract."""
    if receipt.get('mode') != 'compare_head' or receipt.get('status') not in {'passed', 'failed'}:
        return None
    failed = [row for row in receipt.get('differences', []) if row.get('matches_declared_change') is False]
    if not failed:
        return None
    declared, targets = receipt.get('expected_changes', {}), receipt.get('expected_current', {})
    items, used = [], 0
    for row in failed[:3]:
        name, before, after = row['id'], row['baseline'], row['current']
        expected = targets[name] if name in targets else declared[name]['current'] if name in declared else before
        baseline_match = _json(before) == _json(declared[name]['baseline']) if name in declared else None
        current_match = _json(after) == _json(expected)
        if baseline_match is not False and not any(isinstance(value, (dict, list)) for value in (expected, after)):
            continue  # Scalar differences already fit in the ordinary receipt; do not repeat them.
        item = {'id': name, 'baseline_matches_declared': baseline_match,
                'current_matches_required': current_match,
                'current_comparison': 'required_current' if name in targets or name in declared else 'HEAD'}
        if baseline_match is False:
            item['baseline_field_changes'] = _preservation_changes(declared[name]['baseline'], before, exact=True, limit=2)
            item['baseline_field_changes']['value_roles'] = {'before': 'caller-declared baseline', 'after': 'executed HEAD output'}
        if not current_match:
            item['current_field_changes'] = _preservation_changes(expected, after, exact=True, limit=2)
            item['current_field_changes']['value_roles'] = {'before': 'required current output', 'after': 'executed current output'}
        if isinstance(before, dict) and isinstance(after, dict):
            agreements = []
            for key in list(before)[:64]:
                value = before[key]
                if (key in after and not isinstance(value, (dict, list)) and len(key) <= 120
                        and len(_json(value)) <= 120 and _json(value) == _json(after[key])):
                    agreements.append({'json_pointer': '/' + key.replace('~', '~0').replace('/', '~1'), 'value': value})
                    if len(agreements) == 3:
                        break
            if agreements:
                item['unchanged_top_level_scalar_sample'] = agreements
        size = len(_json(item).encode('utf-8'))
        if used + size > 12_000:
            break
        items.append(item)
        used += size
    if not items:
        return None
    return {'items': items, 'failed_observations': len(failed), 'omitted_observations': len(failed) - len(items),
            'instruction': 'Each mismatch is still a failed exact comparison. A declared-baseline mismatch concerns '
                'the probe expectation: editing current production code cannot change executed HEAD output. '
                'Compare the reported JSON paths with the original task before choosing a repair. Equal sampled '
                'fields do not excuse other differences or establish complete behavior. Do not delete failed '
                'checks, narrow observations or substitute current output merely to obtain a pass. No task '
                'alignment or permission to ignore an error field is inferred.'}


def _validated_preservation_receipt(receipt: dict) -> dict:
    """Reclassify legacy scalar snapshots without changing their saved evidence."""
    invalid, differences, pending = [], [], []
    for row in receipt.get('differences', []):
        error = _preservation_target_error(row.get('required_relation'), row.get('current'))
        if error:
            row = {key: value for key, value in row.items() if key != 'preservation'}
            row.update(error=error, matches_requirement=False, matches_declared_change=False)
            invalid.append({'id': row['id'], 'reason': error})
        differences.append(row)
    for row in receipt.get('pending_preservation_checks', []):
        error = _preservation_target_error(row.get('check', {}).get('relation'), row.get('observation'))
        if error:
            invalid.append({'id': row['check']['id'], 'reason': error,
                            'replay_check': row['replay_check'], 'classification': 'invalid_check_not_a_code_failure'})
        else:
            pending.append(row)
    if not invalid:
        return receipt
    result = {**receipt, 'differences': differences, 'pending_preservation_checks': pending,
              'invalid_preservation_checks': invalid[:16]}
    if receipt.get('status') in {'passed', 'failed', 'incomplete'}:
        result.update(status='incomplete', reason='invalid_relation_observation')
    return result


def _requirement_difference(name: str, value: Any, targets: dict, relations: dict) -> dict:
    row = {'id': name, 'current': value, 'comparison': 'declared_requirement; baseline_not_executed'}
    if name not in relations:
        passed = _json(value) == _json(targets[name])
        row['required_current'] = targets[name]
    else:
        rule = relations[name]
        row.update(required_relation=rule['relation'], requirement=rule['requirement'],
                   comparison='caller_probe_before_after; baseline_not_executed',
                   requirement_origin='caller_quote; task_alignment_not_independently_verified')
        valid = isinstance(value, dict) and set(value) == {'before', 'after'}
        if valid and rule['relation'] == 'prefix':
            valid = isinstance(value['before'], list) and isinstance(value['after'], list)
        if not valid:
            passed = False
            row['error'] = 'relation needs exactly before/after values; prefix requires two arrays'
        elif error := _preservation_target_error(rule['relation'], value):
            passed = False
            row['error'] = error
        elif rule['relation'] == 'equal':
            passed = _json(value['before']) == _json(value['after'])
        elif rule['relation'] == 'preserves':
            changes = _preservation_changes(value['before'], value['after'])
            row['preservation'] = changes
            passed = changes['complete'] and changes['violation_count'] == 0
            if not changes['complete']:
                row['error'] = 'Preservation comparison exceeded its 20000-node budget'
        else:
            passed = _json(value['before']) == _json(value['after'][:len(value['before'])])
    return {**row, 'matches_requirement': passed, 'matches_declared_change': passed}


def verify_contract(engine, spec_path: str, *, timeout_seconds: float = 20.0, invocation: str = 'local_cli') -> dict:
    """Run the existing file-based local CLI contract."""
    workspace = engine.workspace
    spec_relative, spec_absolute = workspace.require_readable(spec_path)
    if spec_absolute.stat().st_size > 64_000:
        raise ValueError('Verification spec exceeds 64 KiB')
    spec_bytes = spec_absolute.read_bytes()
    spec = json.loads(spec_bytes)
    if not isinstance(spec, dict) or set(spec) - {'command', 'probe', 'expected_changes', 'expected_current', 'expected_relations', 'mode', 'coverage_matrix'}:
        raise ValueError('Spec supports command, probe, expected_changes, expected_current, expected_relations, mode and coverage_matrix only')
    probe_relative, probe_absolute = workspace.require_readable(spec.get('probe', ''))
    if probe_absolute.stat().st_size > 64_000:
        raise ValueError('Probe exceeds 64 KiB')
    probe_bytes = probe_absolute.read_bytes()
    if (_git(workspace, 'ls-files', '-z', '--', probe_relative)
            or _git(workspace, 'ls-tree', '-z', 'HEAD', '--', probe_relative)):
        raise ValueError('Use a separate untracked probe; replacing tracked source would change the baseline')
    return _execute(engine, spec, probe_bytes, probe_relative, timeout_seconds, {
        'invocation': invocation, 'spec_path': spec_relative, 'spec_sha256': _hash(spec_bytes),
        'probe_path': probe_relative},
        lambda: spec_absolute.read_bytes() == spec_bytes and probe_absolute.read_bytes() == probe_bytes)


def _probe_relative(suffix):
    # Go main packages cannot live beside library files; go run ignores underscore-prefixed files.
    name = f'__myagent_probe_{uuid.uuid4().hex}'
    return f'{name}/main.go' if suffix == '.go' else name + suffix


def _probe_suffix(command, value) -> str:
    supported = {'.py', '.js', '.cjs', '.mjs', '.rb', '.sh', '.php', '.lua', '.pl', '.r', '.jl', '.sql', '.go'}
    if value is not None:
        if isinstance(value, str) and value:
            normalized = '.' + value.removeprefix('.').lower()
            if normalized in supported:
                return normalized
        raise ValueError('Unsupported probe_suffix; use ' + ', '.join(sorted(supported)) + ' (leading dot optional)')
    executable = (command[0].replace('\\', '/').rsplit('/', 1)[-1].lower().removesuffix('.exe')
                  if isinstance(command, list) and command and isinstance(command[0], str) else '')
    if re.fullmatch(r'(?:python|pypy)(?:\d+(?:\.\d+)*)?|py', executable):
        return '.py'
    if executable == 'go' and len(command) > 1 and command[1] == 'run':
        return '.go'
    inferred = {'node': '.mjs', 'nodejs': '.mjs', 'bun': '.mjs', 'deno': '.mjs',
                'ruby': '.rb', 'bash': '.sh', 'sh': '.sh', 'zsh': '.sh', 'php': '.php',
                'lua': '.lua', 'perl': '.pl', 'rscript': '.r', 'julia': '.jl'}
    if executable in inferred:
        return inferred[executable]
    raise ValueError('Cannot infer probe_suffix from command; supply a supported extension such as .py, .mjs or .cjs')


def _validate_probe_command(command):
    if (not isinstance(command, list) or not 2 <= len(command) <= 32
            or any(not isinstance(arg, str) or not arg or len(arg) > 4000 for arg in command)
            or not any('{probe}' in arg for arg in command[1:])):
        raise ValueError('command must be an argv array containing {probe}, without a shell wrapper; '
                         'keep runtime loader/import flags and replace the original test script path with {probe}')
    executable = command[0].replace('\\', '/').rsplit('/', 1)[-1].lower().removesuffix('.exe')
    index = next(i for i, arg in enumerate(command) if '{probe}' in arg)
    options = command[1:index + 1]
    node = executable in {'node', 'nodejs', 'bun'}
    python = bool(re.fullmatch(r'(?:python|pypy)(?:\d+(?:\.\d+)*)?|py', executable))
    forbidden = {'-e', '--eval', '-p', '--print', '--input-type'} if node else {'-c'} if python else set()
    short = ('-e', '-p') if node else ('-c',) if python else ()
    if any(arg.split('=', 1)[0] in forbidden or any(arg.startswith(flag) for flag in short) for arg in options):
        raise ValueError('{probe} is a generated SCRIPT FILE PATH, not inline code. Remove -e/--eval/-p/--print/'
            '--input-type (Node) or -c (Python); keep loader/import flags and use [runtime, flags, "{probe}"]. '
            'Put imports and fixtures in probe_source, production calls in action_source.')


def _inline_probe_arguments(command, mode, checks, action_source, expectations):
    """Resolve an explicit interpreter shorthand and report format conflicts together."""
    if isinstance(command, list) and len(command) == 1 and isinstance(command[0], str):
        executable = command[0].replace('\\', '/').rsplit('/', 1)[-1].lower().removesuffix('.exe')
        if (re.fullmatch(r'(?:python|pypy)(?:\d+(?:\.\d+)*)?|py', executable)
                or executable in {'node', 'nodejs'}):
            command = [command[0], '{probe}']
    errors = []
    try:
        _validate_probe_command(command)
    except ValueError as exc:
        errors.append(str(exc))
    if action_source is not None and checks is None:
        errors.append('action_source requires checks with mode=requirements. For compare_head put the entire '
                      'script (setup, calls and observations JSON) in probe_source and omit action_source.')
    if checks is not None and (mode != 'requirements' or any(value is not None for value in expectations)):
        errors.append('checks requires mode=requirements and replaces all expected_* arguments; '
                      'keep the task-derived assertions unchanged.')
    if errors:
        raise ValueError(' '.join(errors))
    return command


def _saved_check(engine, replay_check):
    """Resolve immutable check inputs with the same task/revision binding for both callers."""
    previous = _read_requirements_receipt(engine)
    if (previous.get('workspace') != str(engine.workspace.root)
            or previous.get('baseline_commit') != _git(engine.workspace, 'rev-parse', 'HEAD').decode().strip()
            or previous.get('task_binding') != (engine.task_requirements.binding() if engine.task_requirements else None)):
        raise ValueError('No saved check for this workspace and HEAD and attached task')
    saved = next((row for row in previous.get('pending_preservation_checks', [])
                  if row['replay_check'] == replay_check), None)
    for batch in _saved_batches(previous):
        if batch['replay_check'] == replay_check:
            saved = batch
            break
    last_batch_passed = (previous.get('status') == 'passed' and previous.get('check_inputs')
                         and previous.get('requirement_checks'))
    if saved is None and (_failed_predicates(previous) or last_batch_passed):
        saved = {'arguments': _batch_arguments(previous)}
    if saved is None or _hash(_json(saved['arguments']).encode()) != replay_check:
        raise ValueError('Check is missing or its saved inputs changed')
    return previous, saved


def verify_behavior(engine, command: list[str] | None = None, probe_source: str | None = None, *, expected_changes=None,
                    expected_current=None, probe_suffix: str | None = None, timeout_seconds: float = 20.0,
                    mode: str = 'compare_head', coverage_matrix: dict | None = None,
                    spec_path: str | None = None, expected_relations: dict | None = None, checks=None,
                    action_source: str | None = None, replay_check: str | None = None,
                    proposed_edit=None, _auto_replay: bool = True, _proposal=None, _trace_focus=(), _include_check_inputs=False,
                    _replay_pending=False, required_observation_ids=None, _pinned_node_suite=False, _frozen_tests=None) -> dict:
    """Execute identical inline probe bytes without writing into the user's checkout."""
    maximum = 60 if _pinned_node_suite and mode == 'command_exit' else 30
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or not math.isfinite(timeout_seconds) or not 0.1 <= timeout_seconds <= maximum:
        raise ValueError(f'timeout_seconds must be between 0.1 and {maximum} per command')
    if required_observation_ids is not None and (mode != 'compare_head' or replay_check or spec_path
            or not isinstance(required_observation_ids, list) or not 1 <= len(required_observation_ids) <= 128
            or any(not isinstance(key, str) or not 1 <= len(key) <= 160 for key in required_observation_ids)
            or len(set(required_observation_ids)) != len(required_observation_ids)):
        raise ValueError('Fixed comparison requires 1–128 distinct expected observation IDs')
    if isinstance(replay_check, str) and replay_check.startswith('finish1.'):
        if (_proposal is not None or proposed_edit is not None or any(value is not None for value in
                (command, probe_source, expected_changes, expected_current, probe_suffix, coverage_matrix,
                 spec_path, expected_relations, checks, action_source))):
            raise ValueError('Candidate finalization accepts only replay_check and timeout_seconds')
        return _finish_retained_candidate(engine, replay_check, timeout_seconds)
    if isinstance(replay_check, str) and replay_check.startswith(('candidate1.', 'check1.')):
        if (_proposal is not None or any(value is not None for value in
                (command, probe_source, expected_changes, expected_current, probe_suffix, coverage_matrix,
                 spec_path, expected_relations, checks, action_source))):
            raise ValueError('Candidate replay accepts only replay_check, proposed_edit and timeout_seconds')
        if replay_check.startswith('check1.'):
            if not re.fullmatch(r'check1\.[a-f0-9]{32}', replay_check):
                raise ValueError('Invalid prepared check reference')
            saved = engine.get_continuation_token(replay_check)
            if saved is None:
                raise ValueError('Prepared check expired or belongs to another server; execute the original check again')
            return _execute_saved_candidate_check(engine, replay_check, saved['binding'], saved['identity'],
                                                 saved['entry'], proposed_edit, timeout_seconds)
        return _replay_candidate_check(engine, replay_check, proposed_edit, timeout_seconds)
    inherited_runtime = None
    if proposed_edit is not None:
        proposed_edit = _resolve_checked_proposal(engine, proposed_edit)
        if (mode not in {'compare_head', 'requirements', 'command_exit'} or replay_check is not None or spec_path is not None or _proposal is not None
                or not isinstance(proposed_edit, dict)
                or set(proposed_edit) not in ({'path', 'edits'}, {'path', 'replay_check', 'draft_sha256'})):
            raise ValueError('proposed_edit requires an inline probe and {path, edits} or a retained draft reference')
        path = proposed_edit['path']
        edits = proposed_edit.get('edits')
        if 'draft_sha256' in proposed_edit:
            edits = [_retained_draft(engine, proposed_edit['replay_check'], path, proposed_edit['draft_sha256'])[0]]
            if command is None:
                _, saved = _saved_check(engine, proposed_edit['replay_check'])
                command = list(saved['arguments']['command'])
                if probe_suffix is None:
                    probe_suffix = saved['arguments']['probe_suffix']
                inherited_runtime = {'source': 'retained_check', 'replay_check': proposed_edit['replay_check'],
                                     'command': command, 'probe_suffix': probe_suffix}
        _proposal = (path, edits)
        _validate_edits(*_proposal)
    if replay_check is not None:
        if (not isinstance(replay_check, str) or not re.fullmatch(r'[a-f0-9]{64}', replay_check)
                or any(value is not None for value in (command, probe_source, expected_changes, expected_current,
                    probe_suffix, coverage_matrix, spec_path, expected_relations, checks, action_source))
                or mode not in {'requirements', 'compare_head'}):
            raise ValueError('replay_check replaces all inline/spec arguments; only timeout_seconds may override it')
        previous, saved = _saved_check(engine, replay_check)
        result = verify_behavior(engine, **saved['arguments'], timeout_seconds=timeout_seconds,
                                 _auto_replay=False, _proposal=_proposal,
                                 _trace_focus=_trace_focus or saved.get('failed_ids', ()), _replay_pending=_replay_pending)
        if _proposal is not None and result['status'] == 'incomplete' and result.get('next_action'):
            result['next_action']['replay_check'] = replay_check
        requested_batch_complete = (result['status'] in {'failed', 'passed'} or
            result['status'] == 'incomplete' and result.get('submitted_check_status') == 'passed'
            and result.get('reason') == 'original_candidate_checks_not_rechecked')
        if _proposal is not None and requested_batch_complete:
            _compare_preview(result, previous, saved, replay_check)
            # A complete requirements execution verifies the exact observation IDs.
            # Peer previews can be compared even without observations for the unedited base.
            _retain_preview(engine, replay_check, previous['baseline_commit'], *_proposal, result)
            input_groups = result.get('candidate_input_coverage', {}).get('groups', [])
            has_unobserved = any(group.get('unobserved_combinations', {}).get('groups')
                                 or group.get('pairs_not_observed_together') for group in input_groups)
            if (result.get('candidate_order_checks') or has_unobserved) and result.get('probe_candidate'):
                args = saved['arguments']
                result['additional_check'] = {'tool':'verify_behavior', 'mode':'requirements',
                    'command':args['command'], 'probe_suffix':args['probe_suffix'],
                    'proposed_edit':result['probe_candidate'],
                    'instruction':'candidate_input_coverage lists sampled values never combined; candidate_order_checks '
                                  'contains static inspection cues only. For a task-valid missing combination, supply '
                                  'probe_source, action_source and checks bound to the original task clause. This checks the candidate '
                                  'without replacing the pinned public batch or the workspace receipt.'}
            if result['status'] == 'failed':
                result['next_action'] = {
                    'tool': 'preview_repair', 'replay_check': replay_check, 'path': _proposal[0],
                    'instruction': 'Revise the retained best draft or the latest submitted draft using its returned hash. '
                                   'Keep passing controls and the saved predicates fixed. Start with a failed observation.',
                }
            elif (result['status'] == 'incomplete' and any(
                    row.get('status') == 'failed'
                    for row in result.get('pending_checks_replayed', {}).get('batches', []))):
                result['next_action'] = {
                    'tool':'preview_repair', 'replay_check':replay_check, 'path':_proposal[0],
                    **({'draft_sha256':result['candidate_sha256']} if result.get('probe_candidate') else {}),
                    'instruction':'Repair the submitted candidate using the failed counterexamples in '
                        'pending_checks_replayed; then preview the revised edits with this same pinned batch. '
                        'For a retained function, use edits=[{draft_sha256,changes:[{before,after}]}]. '
                        'The historical check already FAILED on these bytes; repeating them is not the next repair step. '
                        'Keep the original assertions and passing controls.'}
        if _proposal is not None and _include_check_inputs and result['status'] in {'failed', 'incomplete'}:
            arguments = saved['arguments']
            result['public_fixture'] = {}
            for source in ('probe_source', 'action_source'):
                text = arguments.get(source) or ''
                result['public_fixture'][source] = text[:4096]
                result['public_fixture'][source + '_truncated'] = len(text) > 4096
            failed_ids = set(result['failed_ids'])
            stopped_ids = {run.get('execution_stage', {}).get('check_id')
                           for run in result.get('execution_failures', [])}
            checks = sorted(arguments['checks'], key=lambda c: c['id'] not in failed_ids | stopped_ids)
            result['public_predicates'] = _public_predicates(checks)
        return result
    if spec_path is not None:
        if (not isinstance(spec_path, str) or not 1 <= len(spec_path) <= 4000
                or command is not None or probe_source is not None or expected_changes is not None
                or expected_current is not None or coverage_matrix is not None or expected_relations is not None or checks is not None or action_source is not None
                or mode != 'compare_head' or probe_suffix not in (None, '.py')):
            raise ValueError('spec_path replaces inline arguments; only timeout_seconds can override a file spec')
        return verify_contract(engine, spec_path, timeout_seconds=timeout_seconds, invocation='mcp_file')
    command = _inline_probe_arguments(command, mode, checks, action_source,
                                      (expected_current, expected_changes, expected_relations))
    check_rows = None
    output_prefix = None
    check_inputs = None
    input_hints = None
    task = engine.task_requirements
    task_binding = task.binding() if task else None
    witnesses = None
    if checks is not None:
        from .requirement_checks import compile_checks, check_input_hints
        from .task_requirements import resolve_requirement_checks
        checks, selected_requirements = resolve_requirement_checks(checks, task)
        probe_suffix = _probe_suffix(command, probe_suffix)
        # Optional strings may arrive as "" from tool clients. Canonicalize
        # before saving replay inputs; relation checks still require a real action.
        if action_source == '':
            action_source = None
        check_inputs = {'mode': 'requirements', 'command': command, 'probe_source': probe_source or '',
                        'probe_suffix': probe_suffix, 'action_source': action_source}
        probe_source, expected_current, check_rows, expected_relations, output_prefix = compile_checks(
            command, probe_suffix, probe_source, checks, action_source, trace_runtime=engine.index.tree_sitter,
            trace_source_root=engine.workspace_root, trace_focus=_trace_focus)
        input_hints = check_input_hints(check_inputs['probe_source'], action_source, check_rows,
                                       probe_suffix, engine.index.tree_sitter)
        if task:
            witnesses = task.witnesses(check_rows)
            witnesses.update(selected_requirements)
    # compile_checks has already capped caller-authored setup, action and checks
    # at 48 KB. Generated diagnostics grow with the number of failing controls.
    if check_rows is not None and len(probe_source.encode('utf-8')) > 256_000:
        raise ValueError('Compiled requirement probe exceeds the 256000-byte execution budget')
    if not isinstance(probe_source, str) or not probe_source.strip() or (
            check_rows is None and len(probe_source.encode('utf-8')) > 64_000):
        raise ValueError('probe_source must contain 1 to 64000 UTF-8 bytes')
    probe_suffix = _probe_suffix(command, probe_suffix)
    spec = {'command': command, 'expected_changes': expected_changes if expected_changes is not None else {}, 'mode': mode}
    if expected_current is not None:
        spec['expected_current'] = expected_current
    if coverage_matrix is not None:
        spec['coverage_matrix'] = coverage_matrix
    if expected_relations is not None:
        spec['expected_relations'] = expected_relations
    if required_observation_ids is not None:
        spec['required_observation_ids'] = required_observation_ids
    if _frozen_tests:
        spec['_frozen_tests'] = _frozen_tests
    spec_bytes = _json(spec).encode()
    if len(spec_bytes) > 64_000:
        raise ValueError('Inline command and expected changes exceed 64 KiB')
    relative = _probe_relative(probe_suffix)
    result = _execute(engine, spec, probe_source.encode('utf-8'), relative, timeout_seconds,
        {'invocation': 'mcp_inline', 'spec_path': None, 'probe_path': None,
         'spec_sha256': _hash(spec_bytes), 'inline_spec': spec, 'inline_probe': probe_source,
         **({'task_binding': task_binding, 'requirement_sources': witnesses} if task else {}),
         **({'requirement_checks': check_rows, 'check_output_prefix': output_prefix,
             'check_inputs': check_inputs, 'check_input_hints': input_hints} if check_rows is not None else {})}, lambda: True,
        proposal=_proposal, expected_candidate=(proposed_edit or {}).get('draft_sha256'), replay_pending=_replay_pending)
    if inherited_runtime is not None:
        result['execution_runtime'] = inherited_runtime
    if _auto_replay and result.get('submitted_check_status', result['status']) == 'passed':
        changed_failures = [row for row in result.get('unresolved_preservation_checks', [])
                            if row['observed_source_sha256'] != result.get('source_snapshot_sha256')]
        if changed_failures:
            # One original probe only. Its saved setup/action/check/quote are
            # replayed by the existing validated path, and it becomes the latest
            # real receipt. Do not combine different-source observations into a
            # synthetic pass. Later unresolved checks keep the result incomplete.
            summary = {key: result[key] for key in ('run_id', 'source_snapshot_sha256', 'observations_checked') if key in result}
            summary['status'] = 'passed'
            try:
                replay = verify_behavior(engine, replay_check=changed_failures[0]['replay_check'],
                                         timeout_seconds=timeout_seconds, _auto_replay=False)
            except (ValueError, OSError, PolicyError, subprocess.SubprocessError) as exc:
                result['automatic_replay'] = {'status': 'incomplete', 'reason': str(exc)[:500]}
                return result
            same_source = replay.get('source_snapshot_sha256') == result.get('source_snapshot_sha256')
            replay['automatic_replay'] = {'status': 'executed', 'replay_check': changed_failures[0]['replay_check'],
                'submitted_checks': summary, 'same_source': same_source,
                'instruction': 'This is the original failed check, replayed unchanged after the submitted checks passed. '
                    'Its receipt is now the latest one. It does not establish that other task requirements hold.'}
            replay['total_latency_ms'] = result.get('total_latency_ms', 0) + replay.get('total_latency_ms', 0)
            if not same_source:
                replay['status'] = 'stale'
                replay.pop('verification_plan', None)
                replay['reason'] = 'source_changed_between_submitted_checks_and_automatic_replay'
                if 'task_check_evidence' in replay:
                    replay['task_check_evidence']['receipt_status'] = 'stale'
                    replay['task_check_evidence']['summary'] = 'Source changed between executions; current combined verification is stale.'
                if 'probe_inputs' in replay:
                    replay['probe_inputs']['receipt_status'] = 'stale'
                if 'argument_observations' in replay:
                    replay['argument_observations']['receipt_status'] = 'stale'
                if 'input_history' in replay:
                    replay['input_history']['receipt_status'] = 'stale'
                _refresh_preservation_followup(replay)
            return replay
    return result


def _read_requirements_receipt(engine):
    path = _storage(engine, REQUIREMENTS_RECEIPT)
    if not path.exists():
        return {}
    if path.stat().st_size > 8_000_000:
        raise ValueError('Verification receipt exceeds size budget')
    result = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(result, dict):
        raise ValueError('Invalid requirements receipt')
    return _validated_preservation_receipt(result)


def _input_history_identity(receipt: dict) -> dict:
    """Bind sampled-call history to the exact code/runtime/task context."""
    return {key: receipt.get(key) for key in (
        'workspace', 'baseline_commit', 'source_snapshot_sha256', 'task_binding',
        'mode', 'command', 'executable_sha256', 'environment_sha256')}


def _windows_tool_directory(part):
    """Use one on-disk spelling without folding distinct case-sensitive directories."""
    if not re.match(r'^[A-Za-z]:[\\/]', part):
        return part
    try:
        resolved = str(Path(part).resolve(strict=True))
        if (os.path.normcase(resolved) != os.path.normcase(part) or not os.path.isdir(part)
                or not os.path.samefile(resolved, part)):
            return part
        # Keep the host's SystemRoot spelling for checks generated by the CLI.
        root = os.environ.get('SYSTEMROOT')
        if root and resolved.lower().startswith(root.lower() + '\\'):
            host = root + resolved[len(root):]
            if os.path.samefile(host, part):
                return host
        return resolved
    except (OSError, ValueError, RuntimeError):
        return part


def _probe_environment():
    # Host opt-in for self-contained probes shared with a separate stdio server.
    path = os.environ.get('MYAGENT_PROBE_PATH')
    raw = os.environ.get('MYAGENT_PROBE_ENV_JSON')
    if path is None:
        if raw is not None:
            raise ValueError('MYAGENT_PROBE_ENV_JSON requires MYAGENT_PROBE_PATH')
        return os.environ
    if not all(os.path.isabs(part) for part in path.split(os.pathsep)):
        raise ValueError('MYAGENT_PROBE_PATH requires absolute tool directories')
    if os.name == 'nt':
        # The child process must receive the same PATH that we fingerprint.
        path = os.pathsep.join(_windows_tool_directory(part) for part in path.split(os.pathsep))
    # Rustup's cargo/rustc shims need these locations after PATH is narrowed to
    # the host-selected tool directory. Preserve only toolchain selectors and
    # caches; arbitrary host variables remain excluded unless explicitly
    # supplied through the probe environment file.
    preserved = ('SYSTEMROOT', 'WINDIR', 'RUSTUP_HOME', 'CARGO_HOME', 'RUSTUP_TOOLCHAIN')
    environment = {'PATH': path, **{key: os.environ[key] for key in preserved if key in os.environ}}
    # The Windows stdio client forwards SYSTEMROOT but may omit WINDIR.
    # Fill the missing alias in both the actual child environment and its hash.
    if os.name == 'nt' and environment.get('SYSTEMROOT'):
        environment.setdefault('WINDIR', environment['SYSTEMROOT'])
    if raw is not None:
        if len(raw.encode('utf-8')) > 16384:
            raise ValueError('Probe environment exceeds 16 KiB')
        def unique_pairs(pairs):
            result, seen = {}, set()
            for key, value in pairs:
                if key.upper() in seen:
                    raise ValueError('Probe environment contains duplicate variable names')
                result[key] = value
                seen.add(key.upper())
            return result
        overrides = json.loads(raw, object_pairs_hook=unique_pairs)
        reserved = {'PATH', 'SYSTEMROOT', 'WINDIR', 'PYTHONPATH', 'PYTHONHOME',
                    'PYTHONDONTWRITEBYTECODE', 'PYTHONIOENCODING', 'MYAGENT_PROBE_PATH', 'MYAGENT_PROBE_ENV_JSON'}
        if (not isinstance(overrides, dict) or len(overrides) > 32
                or any(not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,119}', key)
                       or key.upper() in reserved or not isinstance(value, str)
                       or '\x00' in value or len(value) > 4000 for key, value in overrides.items())):
            raise ValueError('Probe environment requires at most 32 string variables; reserved names are not allowed')
        environment.update(overrides)
    return environment


def _private_windows_temp(env):
    return os.name=='nt' and 'MYAGENT_PROBE_PATH' in os.environ and not any(
        value and key.upper() in ('TEMP','TMP') for key,value in env.items())


def _history_environment_hash() -> str:
    # These four variables are replaced/removed by _run. Hash inherited values
    # only; never persist environment contents (which may include credentials).
    env = _probe_environment()
    identity = {key: value for key, value in env.items() if key.upper() not in
        {'PYTHONPATH', 'PYTHONDONTWRITEBYTECODE', 'PYTHONIOENCODING', 'PYTHONHOME'}}
    if _private_windows_temp(env):
        identity[':temp-policy'] = 'isolated-per-run-v1'
    return _hash(_json(identity).encode())


def _input_history_eligible(receipt: dict) -> bool:
    run = receipt.get('runs', {}).get('current', {})
    return (receipt.get('mode') == 'requirements' and receipt.get('status') in {'passed', 'failed', 'incomplete'}
            and bool(receipt.get('source_snapshot_sha256')) and bool(receipt.get('environment_sha256'))
            and run.get('exit_code') == 0 and not run.get('error')
            and isinstance(run.get('input_trace'), dict))


def _read_input_history(engine, receipt: dict) -> tuple[list[dict], bool]:
    """Load only bounded, source/runtime/task-bound sampled-call traces."""
    path = _storage(engine, INPUT_HISTORY)
    try:
        if not path.exists():
            return [], False
        if path.stat().st_size > MAX_INPUT_HISTORY_BYTES:
            return [], True
        payload = json.loads(path.read_text(encoding='utf-8'))
        if (not isinstance(payload, dict) or payload.get('version') != 1
                or payload.get('identity') != _input_history_identity(receipt)):
            return [], False
        entries = payload['entries']
        from .probe_inputs import valid_input_trace
        if (not isinstance(entries, list) or len(entries) > MAX_INPUT_HISTORY_RUNS
                or any(not isinstance(row, dict) or not isinstance(row.get('run_id'), str)
                    or not isinstance(row.get('probe_sha256'), str) or not valid_input_trace(row.get('trace'))
                    for row in entries)):
            return [], True
        return [row for row in entries if row['run_id'] != receipt['run_id']], bool(payload.get('truncated'))
    except (OSError, ValueError, KeyError, TypeError):
        return [], True


def _record_input_evidence(engine, receipt: dict, source_root) -> None:
    """Only observed inputs accumulate; check outcomes remain per invocation."""
    from .probe_inputs import input_evidence, valid_input_trace
    trace = receipt.get('runs', {}).get('current', {}).get('input_trace')
    inputs = input_evidence(trace, source_root=source_root, runtime=engine.index.tree_sitter,
                            current_run_id=receipt['run_id'])
    if inputs is None:
        return
    receipt['probe_inputs'] = inputs
    if not _input_history_eligible(receipt) or not valid_input_trace(trace):
        return
    path = _storage(engine, INPUT_HISTORY)
    identity = _input_history_identity(receipt)
    with _RECEIPT_LOCK:
        entries, truncated = _read_input_history(engine, receipt)
        recorded = bool(trace.get('calls'))
        if recorded:
            entries.append({'run_id': receipt['run_id'], 'probe_sha256': receipt.get('probe_sha256'), 'trace': trace})
        if len(entries) > MAX_INPUT_HISTORY_RUNS:
            entries = entries[-MAX_INPUT_HISTORY_RUNS:]
            truncated = True
        while entries:
            payload = {'version': 1, 'identity': identity, 'entries': entries, 'truncated': truncated}
            encoded = _json(payload).encode('utf-8')
            if len(encoded) <= MAX_INPUT_HISTORY_BYTES:
                break
            entries.pop(0)
            truncated = True
        if not entries:
            receipt['input_history'] = {'recorded': False, 'runs_included': 0, 'history_truncated': truncated}
            return
        history = [row for row in entries if row['run_id'] != receipt['run_id']]
        if history:
            inputs = input_evidence(trace, source_root=source_root, runtime=engine.index.tree_sitter,
                                    history=history, current_run_id=receipt['run_id'])
        receipt['probe_inputs'] = inputs
        receipt['input_history'] = {
            'recorded': recorded, 'receipt_status': receipt['status'], 'runs_included': len(entries),
            'run_ids': [row['run_id'] for row in entries], 'history_truncated': truncated,
            'scope': 'Sampled inputs across retained runs with equal workspace, HEAD, source, task, command, '
                     'executable and inherited-environment hashes; external dependencies are not fingerprinted. '
                     'No outcomes or requirement coverage are combined. Missing pairs describe retained calls only.',
            'max_runs': MAX_INPUT_HISTORY_RUNS,
        }
        tmp = path.with_name(path.name + '.' + receipt['run_id'] + '.tmp')
        tmp.write_bytes(encoded)
        tmp.replace(path)


def _failed_predicates(receipt):
    return (receipt.get('status') == 'failed' and receipt.get('check_inputs')
            and receipt.get('requirement_checks') and not any('relation' in c for c in receipt['requirement_checks']))


def _batch_arguments(receipt):
    originals = []
    for check in receipt['requirement_checks']:
        original = dict(check)
        source = receipt.get('requirement_sources', {}).get(check['id'])
        if source:
            original.pop('requirement')
            original['requirement_id'] = source['claim_id']
        originals.append(original)
    arguments = {**receipt['check_inputs'], 'checks': originals}
    if 'coverage_matrix' in receipt['inline_spec']:
        arguments['coverage_matrix'] = receipt['inline_spec']['coverage_matrix']
    return arguments


def _saved_batches(receipt):
    first = receipt.get('saved_failed_batch')
    return [first, *receipt.get('queued_failed_batches', [])] if first else []


def _resolve_checked_proposal(engine, proposed_edit):
    if not isinstance(proposed_edit, dict) or set(proposed_edit) != {'path', 'checked_edit'}:
        return proposed_edit
    token = proposed_edit['checked_edit']
    checked = engine.get_continuation_token(token) if isinstance(token, str) and token.startswith('edit1.') else None
    if not checked or checked['path'] != proposed_edit['path']:
        raise ValueError('Checked edit is unavailable; inspect the new candidate again')
    _, file = engine.workspace.require_readable(checked['path'])
    with file.open('rb') as stream:
        source = stream.read(1024 * 1024 + 1)
    if len(source) > 1024 * 1024 or _hash(source) != checked['source_sha256']:
        raise ValueError('Source changed after check_repair_edits; inspect the current file again')
    return {'path':checked['path'], 'edits':checked['edits']}


def _candidate_history_binding(binding):
    """Checks of the same source share obligations across compiler/runtimes."""
    return {key: binding.get(key) for key in (
        'workspace', 'baseline_commit', 'task_binding', 'source_snapshot_sha256',
        'environment_sha256')}


def _replay_candidate_check(engine, reference, proposed_edit, timeout_seconds):
    """Replay exact saved apparatus; only the proposed production edit can change."""
    requested_reference = reference
    if re.fullmatch(r'candidate1\.[a-f0-9]{32}', reference):
        saved = engine.get_continuation_token(reference)
        if saved is None or not isinstance(saved.get('candidate_replay_reference'), str):
            raise ValueError('Candidate replay reference expired or belongs to another server. '
                             'No checks executed; obtain a new reference using the original unchanged check.')
        reference = saved['candidate_replay_reference']
    match = re.fullmatch(r'candidate1\.([a-f0-9]{64})\.([a-f0-9]{64})', reference)
    if match is None:
        raise ValueError('Invalid candidate replay reference')
    file = _storage(engine, 'candidate-check-history.json')
    with _RECEIPT_LOCK:
        if not file.exists() or file.stat().st_size > 2_000_000:
            raise ValueError('Candidate check history is unavailable or exceeds budget')
        history = json.loads(file.read_text(encoding='utf8'))
    identity, key = match.groups()
    binding = history.get('binding')
    entry = history.get('batches', {}).get(key)
    if history.get('identity') != identity or not binding or not entry:
        raise ValueError('Candidate check is unavailable for this source/task/runtime. Copy the latest '
            'returned replay reference exactly; do not invent or shorten it. If the original unchanged '
            'probe/expectations are available, rerun those with the intended proposed_edit and no replay_check '
            'to obtain a current result. This rejection did not execute or validate the proposed candidate.')
    # Bind the replay to the reviewed inputs even if local history changed in place.
    arguments = entry['arguments']
    inputs = {k:v for k,v in arguments.items() if k != 'timeout_seconds'}
    if key not in {_hash(_json([entry['path'], args]).encode()) for args in (inputs, arguments)}:
        raise ValueError('Saved candidate check inputs changed since the original verification')
    result = _execute_saved_candidate_check(engine, reference, binding, identity, entry, proposed_edit, timeout_seconds)
    result['replayed_check']['reference'] = requested_reference
    return result


def _execute_saved_candidate_check(engine, reference, binding, identity, entry, proposed_edit, timeout_seconds):
    """Both failed-history and prepared checks share the exact freshness gate."""
    binding = entry.get('binding', binding)
    arguments = entry['arguments']
    executable = arguments.get('python') if entry.get('tool') == 'verify_tests' else arguments['command'][0]
    executable = shutil.which(executable, path=_probe_environment().get('PATH'))
    task = engine.task_requirements
    if task:
        task.fresh()
    current = {'workspace': str(engine.workspace_root),
               'baseline_commit': _git(engine.workspace, 'rev-parse', '--verify', 'HEAD').decode().strip(),
               'task_binding': task.binding() if task else None,
               'source_snapshot_sha256': _hash(_json(_snapshot(engine.workspace)).encode()),
               'environment_sha256': _history_environment_hash(),
               'executable_sha256': _hash(Path(executable).read_bytes()) if executable else None}
    if current != binding or identity not in {
            _hash(_json(_candidate_history_binding(current)).encode()),
            _hash(_json(current).encode())}:  # Prepared references from the previous format.
        raise ValueError('Candidate replay is stale: source, task or runtime changed')
    if not isinstance(proposed_edit, dict) or proposed_edit.get('path') != entry['path']:
        raise ValueError('Candidate replay requires proposed_edit for the original production path')
    proposed_edit = _resolve_checked_proposal(engine, proposed_edit)
    from .candidate_revision import resolve_revision
    proposed_edit = resolve_revision(engine, reference, proposed_edit)
    arguments = {**arguments, 'timeout_seconds':timeout_seconds, 'proposed_edit':proposed_edit}
    if entry.get('tool') == 'verify_tests':
        from .test_verification import verify_tests
        result = verify_tests(engine, **arguments)
    else:
        result = verify_behavior(engine, **arguments, _auto_replay=False)
    observed_source = result.get('base_sha256', result.get('source_snapshot_sha256'))
    if observed_source is not None and observed_source != binding['source_snapshot_sha256']:
        result.update(status='stale', reason='source_changed_between_replay_validation_and_execution')
    result['replayed_check'] = {'reference':reference, 'tool':entry.get('tool','verify_behavior'),
                              'apparatus': 'original saved inputs and expectations, unchanged'}
    return result


def _finish_candidate_checks(engine, receipt, result, proposal, *, replay_pending=False):
    """Replay a few saved batches without asking the model to copy each call."""
    if receipt.get('candidate_predicate_changes'):
        result['candidate_predicate_changes'] = deepcopy(receipt['candidate_predicate_changes'])
    original = deepcopy(result)
    _retain_candidate_failures(engine, receipt, result, proposal)
    deadline = time.monotonic() + min(15.0, receipt.get('timeout_seconds', 20.0))
    replays, seen = [], set()
    while (replay_pending and len(replays) < MAX_CANDIDATE_CHECK_BATCHES and time.monotonic() < deadline
           and result.get('submitted_check_status') == 'passed'
           and result.get('reason') == 'original_candidate_checks_not_rechecked'):
        action = result.get('next_action', {})
        args = action.get('arguments', {})
        reference = args.get('replay_check')
        if action.get('tool') != 'verify_behavior' or not reference or reference in seen:
            break
        seen.add(reference)
        remaining = deadline - time.monotonic()
        if remaining < 0.2:
            break
        try:
            # Two phases can execute; setup/snapshot work is not interruptible.
            replay = _replay_candidate_check(engine, reference,
                {'path':proposal[0], 'edits':proposal[1]}, min(30.0, remaining / 2))
        except (ValueError, OSError, PolicyError) as exc:
            replays.append({'reference':reference, 'status':'incomplete', 'error':str(exc)[:600]})
            break
        snapshot = replay.get('candidate_snapshot_sha256', replay.get('candidate_sha256'))
        item = {key:deepcopy(replay[key]) for key in (
            'status', 'submitted_check_status', 'reason', 'checks_executed', 'observations_checked',
            'failed_ids', 'counterexamples', 'differences', 'omitted_differences',
            'execution_failures', 'pickle_state_checks', 'exception_checks', 'restore_checks', 'mapping_checks', 'input_state_checks', 'passing_controls', 'mismatch_write_sites',
            'candidate_diagnostics', 'candidate_progress', 'related_passing_controls', 'checker_exit_code') if key in replay}
        item.update(reference=reference, candidate_snapshot_sha256=snapshot)
        replays.append(item)
        if snapshot != receipt.get('candidate_snapshot_sha256', receipt.get('candidate_sha256')):
            item.update(status='incomplete', reason='replayed_candidate_does_not_match')
            break
        # Recompute the first receipt's status against updated history. Never
        # substitute the last batch's counts/scope for those originally requested.
        result.clear()
        result.update(deepcopy(original))
        _retain_candidate_failures(engine, receipt, result, proposal)
        if replay.get('submitted_check_status', replay['status']) != 'passed':
            if replay.get('reason') == 'mypy_execution_incomplete':
                result.update(next_action=replay['next_action'], checker_exit_code=replay['checker_exit_code'])
                result.pop('revise_candidate', None)
            if replay.get('status') == 'failed' and result.get('next_action'):
                result['next_action']['instruction'] = (
                    'The saved check was just executed and FAILED on this exact candidate. '
                    'Inspect pending_checks_replayed for the counterexample and repair the candidate before '
                    'replaying this unchanged check. Repeating the same candidate is not a repair.')
            break
    if replays:
        result['pending_checks_replayed'] = {'batches':replays,
            'scope':'Original saved checks on this exact candidate; inputs and predicates unchanged.',
            'limits':f'Up to {MAX_CANDIDATE_CHECK_BATCHES} extra batches, 15s scheduling budget; subprocess timeouts share remaining budget. '
                     'Snapshot/setup work may overrun; unfinished history remains incomplete.'}
    from .candidate_delivery import attach_delivery
    from .node_execution import execution_summary
    if witness := execution_summary(receipt):
        result['node_execution'] = witness
    attach_delivery(engine, receipt, proposal, result)


def _candidate_visit(outcomes):
    return {'candidate_snapshot_sha256': outcomes['candidate_snapshot_sha256'],
            'failed_ids_sha256': _hash(_json(outcomes['failed_ids']).encode()),
            'failed_count': len(outcomes['failed_ids']),
            'observations_sha256': outcomes.get('observations_sha256')}


def _retain_candidate_failures(engine, receipt, result, proposal):
    """A different check cannot clear a failed or uncompleted candidate batch."""
    if receipt['status'] not in {'passed', 'failed', 'incomplete'}:
        return
    if receipt['status'] == 'incomplete' and not (
            receipt.get('source_snapshot_sha256') and receipt.get('candidate_file_sha256') and
            (receipt.get('candidate_snapshot_sha256') or receipt.get('candidate_sha256'))):
        # Invalid edits or preparation failures without candidate identity cannot
        # be bound to a deliverable. Executed-but-incomplete checks can and must.
        return
    tool = 'verify_behavior'
    if receipt.get('check_inputs'):
        arguments = _batch_arguments(receipt)
        failed = [row['id'] for row in receipt['differences'] if row.get('matches_requirement') is False]
    elif receipt.get('mode') == 'requirements' and receipt.get('inline_probe'):
        # Raw JSON observations are obligations too. A later pytest pass must
        # not clear a failed or incomplete inline expected_current/relations run.
        arguments = {key: receipt['inline_spec'][key] for key in
                     ('command', 'expected_current', 'expected_relations', 'coverage_matrix')
                     if key in receipt['inline_spec']}
        arguments.update(mode='requirements', probe_source=receipt['inline_probe'],
                         probe_suffix=receipt['probe_suffix'])
        failed = [row['id'] for row in receipt['differences'] if row.get('matches_requirement') is False]
    elif receipt.get('mode') in {'compare_head', 'command_exit'} and receipt.get('inline_probe'):
        arguments = {key: receipt['inline_spec'][key] for key in
                     ('command', 'expected_changes', 'expected_current', 'required_observation_ids', '_frozen_tests') if key in receipt['inline_spec']}
        arguments.update(mode=receipt['mode'], probe_source=receipt['inline_probe'],
                         probe_suffix=receipt['probe_suffix'])
        failed = [row['id'] for row in receipt['differences'] if row.get('matches_declared_change') is False]
    elif receipt.get('protocol') == 'myagent-test-verification-v1':
        tool = 'verify_tests'
        arguments = {'python': receipt['command'][0], 'test_selectors': receipt['test_selectors'],
                     'pytest_args': receipt['pytest_args']}
        # Keep legacy compatibility batch identities unchanged across upgrades.
        if receipt.get('mode') == 'repair':
            arguments['mode'] = 'repair'
        failed = [node for check in receipt['checks'] for node in check['failures']]
        for report in ('mapping_checks','input_state_checks'):
            if receipt.get(report, {}).get('status') in {'failed', 'incomplete'}:
                failed.append(report)
        for option, report in (('check_pickle_state', 'pickle_state_checks'), ('check_exceptions', 'exception_checks'),
                               ('restore_contract', 'restore_checks'), ('auto_target', 'wrapper_identity')):
            if receipt.get(option):
                arguments[option] = receipt[option]
            if receipt.get(report, {}).get('status') in {'failed', 'incomplete'}:
                failed.append(report)
    else:
        return
    arguments['timeout_seconds'] = receipt.get('timeout_seconds', 20.0)
    candidate = receipt.get('candidate_snapshot_sha256', receipt.get('candidate_sha256'))
    binding = {key: receipt.get(key) for key in (
        'workspace', 'baseline_commit', 'task_binding', 'source_snapshot_sha256',
        'environment_sha256', 'executable_sha256')}
    shared_binding = _candidate_history_binding(binding)
    identity = _hash(_json(shared_binding).encode())
    token = _hash(_json([proposal[0], {k:v for k,v in arguments.items() if k != 'timeout_seconds'}]).encode())
    file = _storage(engine, 'candidate-check-history.json')
    with _RECEIPT_LOCK:
        history = {}
        if file.exists():
            if file.stat().st_size > 2_000_000:
                raise ValueError('Candidate check history exceeds size budget')
            history = json.loads(file.read_text(encoding='utf8'))
        old_binding = history.get('binding') or binding
        legacy_identity = _hash(_json({**old_binding, 'path': proposal[0]}).encode())
        if history.get('identity') == legacy_identity:
            history['identity'] = _hash(_json(old_binding).encode())
            history['batches'] = {_hash(_json([proposal[0], entry['arguments']]).encode()):
                {**entry, 'path': proposal[0], 'last_status': 'failed',
                 'last_checked_candidate': entry['candidate_sha256']}
                for entry in history['batches'].values()}
        if (history.get('identity') == _hash(_json(old_binding).encode())
                and _candidate_history_binding(old_binding) == shared_binding):
            # Preserve each old batch's runtime pin before replacing the shared
            # header. A new runtime must not erase an existing failed check.
            for entry in history['batches'].values():
                entry.setdefault('binding', old_binding)
            history['identity'] = identity
        if history.get('identity') != identity:
            history = {'identity': identity, 'batches': {}, 'overflow': False}
        history['binding'] = shared_binding
        batches = history['batches']
        if tool == 'verify_tests' and receipt.get('mode') == 'repair' and receipt['status'] == 'passed':
            # Explicit repair permits observed HEAD failures, while preserving
            # the exact original assertions, runtime and optional state checks.
            # Requiring the former HEAD-green premise again is impossible.
            apparatus = {key: value for key, value in arguments.items() if key not in {'mode', 'timeout_seconds'}}
            retired = []
            for old_key, entry in list(batches.items()):
                old_args = entry['arguments']
                old_pin = entry.get('binding', {})
                if (entry.get('tool') == 'verify_tests' and entry['path'] == proposal[0]
                        and not {'mapping_checks','input_state_checks'}.intersection(entry.get('failed_ids', ()))
                        and old_args.get('mode', 'compatibility') == 'compatibility'
                        and {key: value for key, value in old_args.items() if key not in {'mode', 'timeout_seconds'}} == apparatus
                        and _candidate_history_binding(old_pin) == shared_binding
                        and old_pin.get('executable_sha256') == binding.get('executable_sha256')):
                    retired.append({'check_sha256': old_key, 'arguments': old_args,
                                    'prior_status': entry['last_status'], 'resolved_by': token,
                                    'candidate_snapshot_sha256': candidate})
                    if token not in batches:
                        batches[token] = {**entry, 'arguments': arguments, 'binding': binding}
                    del batches[old_key]
            if retired:
                history['baseline_mode_transitions'] = [*history.get('baseline_mode_transitions', []), *retired][-8:]
                transition = {'from': 'compatibility', 'to': 'repair', 'checks': [row['check_sha256'] for row in retired],
                    'scope': 'Caller explicitly selected repair; identical original assertions and runtime passed on '
                             'this candidate. HEAD is not asserted green. Other failed checks remain obligations.'}
                receipt['baseline_mode_transition'] = result['baseline_mode_transition'] = transition
        # Compare observed outcomes only within the same saved apparatus and
        # stable baseline. A smaller failure count alone can hide new regressions.
        outcomes = None
        if receipt.get('mode') == 'compare_head' and receipt['status'] in {'passed', 'failed'}:
            baseline = receipt.get('runs', {}).get('baseline', {}).get('observations')
            current = receipt.get('runs', {}).get('current', {}).get('observations')
            if (isinstance(baseline, dict) and isinstance(current, dict)
                    and baseline.keys() == current.keys()
                    and receipt.get('observations_checked') == len(baseline)):
                outcomes = {'baseline_sha256': _hash(_json(baseline).encode()),
                            'observations_sha256': _hash(_json(current).encode()),
                            'checked': len(baseline), 'failed_ids': sorted(set(failed)),
                            'candidate_snapshot_sha256': candidate}
                # A captured reference runs the original probe on both snapshots.
                # Evaluate the earlier equality requirement on those exact observations.
                if (receipt['status'] == 'passed' and receipt.get('baseline_executed') and baseline
                        and arguments.get('expected_current') and not arguments.get('expected_changes')
                        and _json(arguments['expected_current']) == _json(baseline) == _json(current)):
                    original = {k:v for k,v in arguments.items() if k not in ('expected_current','timeout_seconds')}
                    original_id = _hash(_json([proposal[0], original]).encode())
                    previous = batches.get(original_id)
                    if (previous and previous.get('binding') == binding and previous.get('tool') == tool
                            and previous.get('path') == proposal[0]
                            and _json({k:v for k,v in previous['arguments'].items() if k != 'timeout_seconds'})
                                == _json(original)):
                        previous.update(last_status='passed', last_checked_candidate=candidate)
                        result['head_equality_checked'] = {'check_sha256': original_id,
                            'observations_checked': len(baseline), 'candidate_snapshot_sha256': candidate}
        # A passing starting candidate is a useful comparison too. Keep these
        # bounded observations separate from failed-check replay obligations.
        comparisons = history.setdefault('comparison_outcomes', {})
        previous = comparisons.get(token) or batches.get(token, {}).get('outcomes')
        recent = []
        if outcomes and previous and previous['baseline_sha256'] == outcomes['baseline_sha256']:
            recent = list(previous.get('recent_candidates') or [_candidate_visit(previous)])
            before_ids, after_ids = set(previous['failed_ids']), set(outcomes['failed_ids'])
            progress = {'previous_candidate_snapshot_sha256': previous['candidate_snapshot_sha256'],
                        'current_candidate_snapshot_sha256': candidate,
                        'same_candidate': previous['candidate_snapshot_sha256'] == candidate,
                        'checks': outcomes['checked'],
                        'previous_passed': outcomes['checked'] - len(before_ids),
                        'current_passed': outcomes['checked'] - len(after_ids)}
            for label, identifiers in (('new_failures', after_ids - before_ids),
                                       ('resolved_failures', before_ids - after_ids),
                                       ('still_failing', before_ids & after_ids)):
                progress[label] = sorted(identifiers)[:8]
                progress[label + '_omitted'] = max(0, len(identifiers) - 8)
            progress['scope'] = ('Same saved check batch and identical observed HEAD values; selected inputs only. '
                                 'Outcome changes are observations, not proof of their cause or deterministic behavior.')
            progress['instruction'] = ('Inspect new_failures before broadening the edit. Keep resolved cases and '
                                       'passing controls, then replay this unchanged batch on the revised candidate.')
            revisited = next((entry for entry in recent
                              if entry['candidate_snapshot_sha256'] == candidate), None)
            if revisited:
                same_failures = revisited['failed_ids_sha256'] == _candidate_visit(outcomes)['failed_ids_sha256']
                progress['revisited_candidate'] = {
                    'prior_passed': outcomes['checked'] - revisited['failed_count'],
                    'same_failed_checks': same_failures,
                    'same_observed_outputs': (revisited['observations_sha256'] == outcomes['observations_sha256']
                                              if revisited.get('observations_sha256') else None),
                    'history_limit': 8,
                    'scope': 'These exact candidate bytes were already checked in the recent history for this batch and baseline. '
                             'This run executed again; no cached verdict was substituted.'}
                if same_failures and after_ids:
                    progress['instruction'] = (
                        'This exact candidate failed the same check IDs earlier. The lower failure count compared '
                        'with the immediately previous edit is a return to an already failing version. '
                        'Inspect the failing input and candidate source before changing code again; '
                        'read saved_check_inputs if the check definition is needed. Keep the original checks.')
            result['candidate_progress'] = progress
        if outcomes:
            recent = [entry for entry in recent if entry['candidate_snapshot_sha256'] != candidate]
            outcomes['recent_candidates'] = [*recent[-7:], _candidate_visit(outcomes)]
        if receipt['status'] == 'passed' and token in batches:
            batches[token].update(last_status='passed', last_checked_candidate=candidate, binding=binding)
        elif receipt['status'] in {'failed', 'incomplete'} and (token in batches or len(batches) < MAX_CANDIDATE_CHECK_BATCHES):
            if receipt['status'] == 'incomplete':
                # Incomplete execution is not a new assertion failure count,
                # and cannot erase a previously observed failed assertion.
                failed = batches.get(token, {}).get('failed_ids', [])
            batches[token] = {'arguments': arguments, 'failed_ids': failed, 'path': proposal[0],
                              'tool': tool, 'binding': binding,
                              'candidate_sha256': candidate,
                              'last_status': receipt['status'], 'last_checked_candidate': candidate}
            if (receipt['status'] == 'incomplete' and
                    any(run.get('error') == 'timeout' for run in receipt.get('runs', {}).values())):
                batches[token]['timed_out'] = True
        elif receipt['status'] in {'failed', 'incomplete'}:
            history['overflow'] = True
        if outcomes and token in batches:
            batches[token]['outcomes'] = outcomes
        if outcomes:
            comparisons.pop(token, None)
            comparisons[token] = outcomes
            while len(comparisons) > 8:
                comparisons.pop(next(iter(comparisons)))
        serialized = _json(history)
        if len(serialized.encode('utf8')) > 2_000_000:
            raise ValueError('Candidate check history exceeds size budget')
        pending = _storage(engine, 'candidate-check-history-' + uuid.uuid4().hex + '.pending')
        pending.write_text(serialized, encoding='utf8')
        pending.replace(file)
    pending_batches = {key: value for key, value in batches.items() if value['path'] == proposal[0]
                       and (value['last_status'] != 'passed' or
                            value['last_checked_candidate'] != candidate)}
    unresolved = {key: value for key, value in pending_batches.items() if key != token}
    # Current failed checks are already shown as counterexamples; keep the
    # history visible as well when there are no other outstanding batches.
    if not unresolved and receipt['status'] in {'failed', 'incomplete'}:
        unresolved = pending_batches
    if unresolved or history['overflow']:
        result['candidate_check_history'] = {
            'pending_batches': len(pending_batches), 'overflow': history['overflow'],
            'candidate_hash_scope': 'source_snapshot', 'current_candidate_snapshot_sha256': candidate,
            'batches': [{'check_sha256': key, 'failed_ids': entry['failed_ids'][:8],
                        'failed_ids_omitted': max(0, len(entry['failed_ids']) - 8),
                        'observed_candidate_sha256': entry['candidate_sha256'],
                        'last_check_status': entry['last_status'],
                        'same_candidate': entry['candidate_sha256'] == candidate}
                       for key, entry in list(unresolved.items())[:4]],
            'scope': 'Historical failed or incomplete checks on proposed edits for the same path, base source, task and environment, across runtimes. Each saved batch pins its own executable. A passing batch applies only to its exact candidate bytes. Incomplete execution is not an assertion failure count; unresolved history is not proof of a current defect.',
        }
        if receipt['status'] == 'passed':
            result.update(status='incomplete', submitted_check_status='passed',
                          reason='original_candidate_checks_not_rechecked')
        if unresolved:
            key, first = next(iter(unresolved.items()))
            result['next_action'] = {'tool': 'verify_behavior',
                'arguments': {'replay_check': f'candidate1.{identity}.{key}',
                              'proposed_edit': {'path': proposal[0], 'edits': proposal[1]}},
                'instruction': 'Pass this replay_check with the repaired proposed_edit (or checked_proposal) to execute '
                               'the saved inputs and expectations unchanged. Do not rewrite the probe. If submitted_check_status '
                               'is passed, replay the outstanding check before changing code again. A replacement check '
                               'cannot certify the repair.'}
            from .candidate_revision import attach_revision
            attach_revision(engine, receipt, proposal, result)
    from .candidate_response import retain_check_inputs
    check_inputs = retain_check_inputs(engine, tool, arguments, binding, proposal[0])
    if check_inputs:
        result['saved_check_inputs'] = check_inputs
    if receipt['status'] == 'passed' and len(_json(arguments).encode('utf8')) <= 64_000:
        # Reusable apparatus, not another historical failure or approval. A future
        # candidate still executes all pinned checks and existing history gates.
        reference = engine.issue_continuation_token({
            'binding':binding, 'identity':identity,
            'entry':{'arguments':arguments, 'tool':tool, 'path':proposal[0]},
        }, prefix='check1.')
        result['prepared_check'] = {
            'tool':'preview_repair', 'arguments':{'replay_check':reference, 'path':proposal[0]},
            'expires_in_seconds':engine.continuation_ttl_seconds,
            'scope':'The selected batch executed successfully; this is reusable apparatus, not a verdict on future edits.',
            'instruction':'Add edits against the unchanged source to these arguments. The server reruns the exact '
                          'saved command, probe/selectors and expectations. Do not resend or rewrite them. '
                          'Process-local and expiring; source, task and runtime must still match.'}
        if check_inputs:
            result['prepared_check']['saved_check_inputs'] = check_inputs
            result['prepared_check']['instruction'] += (
                ' Before writing the first candidate, read saved_check_inputs.uri if the original '
                'check definitions have not already been supplied. Reading does not execute checks '
                'or establish complete requirement coverage.')


def _retain_preservation_failures(engine, receipt):
    """A replacement predicate cannot erase an earlier executed relation failure."""
    previous = _read_requirements_receipt(engine)
    same_task = (previous.get('workspace') == receipt['workspace']
                 and previous.get('baseline_commit') == receipt['baseline_commit']
                 and previous.get('task_binding') == receipt.get('task_binding'))
    pending = {row['replay_check']: row for row in previous.get('pending_preservation_checks', [])} if same_task else {}
    overflow = previous.get('preservation_history_overflow', False) if same_task else False
    rows = {row['id']: row for row in receipt.get('differences', [])}
    if receipt['status'] in {'passed', 'failed', 'incomplete'} and receipt.get('check_inputs'):
        for check in receipt['requirement_checks']:
            row = rows.get(check['id'])
            if 'relation' not in check or not row or row.get('error'):
                continue
            arguments = {**receipt['check_inputs'], 'checks': [check]}
            key = _hash(_json(arguments).encode())
            if row['matches_requirement']:
                pending.pop(key, None)
            elif key in pending or len(pending) < 8:
                conflicts = [c for c in receipt.get('check_conflicts', {}).get('conflicts', [])
                             if c['preservation_check_id'] == check['id']]
                earlier = pending.get(key, {})
                pending[key] = {'replay_check': key, 'arguments': arguments, 'check': check,
                    'requirement_source': receipt.get('requirement_sources', {}).get(check['id']),
                    'observed_run_id': receipt['run_id'], 'observed_source_sha256': receipt['source_snapshot_sha256'],
                    'observation': _bounded_value(row['current']), 'preservation': row.get('preservation'),
                    'declaration_conflicts': conflicts or earlier.get('declaration_conflicts', []),
                    'declaration_conflicts_run_id': receipt['run_id'] if conflicts else earlier.get('declaration_conflicts_run_id')}
            else:
                overflow = True
    receipt['pending_preservation_checks'] = list(pending.values())
    receipt['preservation_history_overflow'] = overflow
    batches = {b['replay_check']: b for b in _saved_batches(previous)} if same_task else {}
    # Import the outstanding failure from a pre-queue receipt on its first update.
    if same_task and previous.get('task_binding') and previous.get('status') == 'failed':
        _update_failed_batches(batches, previous)
    _update_failed_batches(batches, receipt)
    if batches:
        first, *queue = batches.values()
        receipt['saved_failed_batch'] = first
        if queue:
            receipt['queued_failed_batches'] = queue
    _retain_required_relations(previous, receipt, same_task)


def _update_failed_batches(batches, receipt):
    checks = receipt.get('requirement_checks', [])
    if receipt.get('check_inputs') and checks:
        rows = {row['id']: row for row in receipt.get('differences', [])}
        arguments = _batch_arguments(receipt)
        key = _hash(_json(arguments).encode())
        failed = [c for c in checks if rows.get(c['id'], {}).get('matches_requirement') is False
                  and not rows[c['id']].get('error') and not (
                      isinstance(rows[c['id']].get('current'), dict) and 'check_error' in rows[c['id']]['current'])]
        same_batch = key in batches
        mixed_failure = any('relation' in c for c in failed) and any('relation' not in c for c in failed)
        # A passing control is part of the public contract too. Dropping it
        # permits a no-op repair to preserve state by skipping the required write.
        preserve_with_control = (bool(receipt.get('task_binding'))
            and any('relation' in c for c in failed)
            and any('relation' not in c and rows.get(c['id'], {}).get('matches_requirement') is True
                    for c in checks))
        # A literal assertion can be weakened just as easily as a snapshot.
        # Keep the original task-bound reproduction when a later assertion passes.
        predicate_failure = bool(receipt.get('task_binding') and any('relation' not in c for c in failed))
        if same_batch and receipt['status'] == 'passed':
            del batches[key]
        elif (same_batch and failed) or mixed_failure or preserve_with_control or predicate_failure:
            entry = {'replay_check': key, 'arguments': arguments, 'failed_ids': [c['id'] for c in failed],
                     'observed_passed_ids': [c['id'] for c in checks
                         if rows.get(c['id'], {}).get('matches_requirement') is True],
                     'preservation_tokens': [_hash(_json({**receipt['check_inputs'], 'checks': [c]}).encode())
                                             for c in failed if 'relation' in c],
                     'check_count': len(checks), 'observed_run_id': receipt['run_id'],
                     'observed_source_sha256': receipt['source_snapshot_sha256'],
                     'observed_environment_sha256': receipt['environment_sha256'],
                     'observed_executable_sha256': receipt['executable_sha256']}
            from .predicate_observations import failed_field_samples
            samples = failed_field_samples(receipt.get('runs', {}).get('current', {}), entry['failed_ids'])
            if samples:
                entry['observed_field_samples'] = samples
            if same_batch or len(batches) < 4:
                batches[key] = entry
            else:
                receipt['batch_replay_limit_reached'] = True


def _retain_required_relations(previous, receipt, same_task):
    # An exact task clause previously checked with a relation must not quietly
    # become "verified" through only a literal predicate on a later invocation.
    # Keep check kinds, not executable expressions: inputs/variable names may
    # differ and the tool cannot infer when an old invariant applies to them.
    if receipt.get('task_binding'):
        required = {(row['claim_id'], row['relation']) for row in
                    previous.get('required_preservation_relations', [])} if same_task else set()
        for record in ([previous, receipt] if same_task else [receipt]):
            sources = record.get('requirement_sources', {})
            outcomes = {row['id']: row for row in record.get('differences', [])}
            for check in record.get('requirement_checks', []):
                outcome = outcomes.get(check['id'])
                source = sources.get(check['id'])
                if check.get('relation') and source and outcome and not outcome.get('error'):
                    required.add((source['claim_id'], check['relation']))
        receipt['required_preservation_relations'] = [
            {'claim_id': claim, 'relation': relation} for claim, relation in sorted(required)[:32]]
        receipt['preservation_contract_overflow'] = (len(required) > 32
            or same_task and previous.get('preservation_contract_overflow', False))


def _compare_preview(result, previous, saved, token):
    """Compare only a fully observed, identical check batch on the unedited snapshot."""
    ids = [check['id'] for check in saved['arguments']['checks']]
    baseline_run = None
    if previous.get('check_inputs') and previous.get('requirement_checks') and (
        previous.get('source_snapshot_sha256') == result['base_sha256']
        and previous.get('environment_sha256') == result['environment_sha256']
        and previous.get('executable_sha256') == result['executable_sha256']
        and _hash(_json(_batch_arguments(previous)).encode()) == token
    ):
        if previous.get('status') not in {'passed', 'failed'}:
            return
        outcomes = {row['id']: row.get('matches_requirement') for row in previous['differences']}
        baseline_run = previous.get('runs', {}).get('current')
    elif (saved.get('observed_source_sha256') == result['base_sha256']
          and saved.get('observed_environment_sha256') == result['environment_sha256']
          and saved.get('observed_executable_sha256') == result['executable_sha256']):
        outcomes = {name: True for name in saved.get('observed_passed_ids', [])}
        outcomes.update(dict.fromkeys(saved.get('failed_ids', []), False))
    else:
        return
    if (set(outcomes) != set(ids) or any(type(value) is not bool for value in outcomes.values())
            or result['checks_executed'] != len(ids) or result['failed_count'] != len(result['failed_ids'])):
        return
    failed = set(result['failed_ids'])
    result['check_delta'] = {
        'previously_passing_now_failed': [key for key in ids if outcomes[key] and key in failed],
        'previously_failing_now_passed': [key for key in ids if not outcomes[key] and key not in failed],
        'still_failed': [key for key in ids if not outcomes[key] and key in failed],
        'preserved_pass_count': sum(outcomes[key] and key not in failed for key in ids),
    }
    regressed = result['check_delta']['previously_passing_now_failed']
    if baseline_run and regressed:
        from .predicate_observations import failed_field_samples
        base = {(s['check_id'], s['field']): s for s in failed_field_samples(baseline_run, regressed)}
        readings = []
        for sample in result.get('observed_field_samples', []):
            prior = base.get((sample['check_id'], sample['field']))
            if (prior and prior['before_action'] == sample['before_action']
                    and prior['after_action'] != sample['after_action']):
                readings.append({'check_id': sample['check_id'], 'field': sample['field'],
                    'before_action': sample['before_action'], 'original_after_action': prior['after_action'],
                    'proposed_after_action': sample['after_action']})
        if readings:
            result['regression_field_samples'] = readings


def _retained_draft(engine, token, path, digest):
    with engine.preview_lock:
        parents = []
        for key, (best, submitted) in engine.preview_best.items():
            if key[0] != token or key[2] != path or not key[3]:
                continue
            if best['candidate_sha256'] == digest:
                parents.append((best['edits'][0], best['failed_ids']))
            elif submitted and submitted[0] == digest:
                parents.append((submitted[1], submitted[2]))
    if len(parents) != 1:
        raise ValueError('Draft is missing or ambiguous in this session. Use the current retained hash or submit original-source edits.')
    return parents[0]


def preview_repair(engine, replay_check, path, edits, timeout_seconds=20, include_check_inputs=True, replay_pending=True):
    if isinstance(replay_check, str) and replay_check.startswith('required1.'):
        from .required_preview import preview_required_checks
        return preview_required_checks(engine,replay_check,path,edits,timeout_seconds)
    if isinstance(replay_check,list):
        from .check_group import preview_group
        return preview_group(engine,replay_check,path,edits,timeout_seconds,include_check_inputs)
    if isinstance(replay_check, str) and replay_check.startswith(('candidate1.', 'check1.')):
        # Compatibility/pytest history already pins the complete apparatus.
        # Reuse that validator rather than accepting another probe or assertion.
        return verify_behavior(engine, replay_check=replay_check,
                               proposed_edit={'path':path, 'edits':edits}, timeout_seconds=timeout_seconds)
    if not isinstance(replay_check, str) or not re.fullmatch(r'[a-f0-9]{64}', replay_check):
        raise ValueError('Supply the replay_check from the saved check batch')
    revision = edits[0] if isinstance(edits, list) and len(edits) == 1 and isinstance(edits[0], dict) else {}
    focus = ()
    if 'draft_sha256' in revision:
        changes = revision.get('changes')
        if (set(revision) != {'draft_sha256', 'changes'} or not isinstance(changes, list) or not changes
                or any(not isinstance(change, dict) or set(change) != {'before', 'after'} for change in changes)):
            raise ValueError('A draft revision needs draft_sha256 and exact before/after changes within its function body')
        _validate_edits(path, changes)
        parent, focus = _retained_draft(engine, replay_check, path, revision['draft_sha256'])
        body = _edited_bytes(parent['body'].encode('utf-8'), changes).decode('utf-8')
        edits = [{**parent, 'body': body}]
    _validate_edits(path, edits)
    result = verify_behavior(engine, replay_check=replay_check, timeout_seconds=timeout_seconds,
                             _proposal=(path, edits), _include_check_inputs=include_check_inputs, _trace_focus=focus,
                             _replay_pending=replay_pending)
    if 'draft_sha256' in revision and result['status'] == 'passed':
        result['verified_edits'] = edits
    if (result['status'] == 'incomplete' and result.get('submitted_check_status') == 'passed'
            and result.get('reason') == 'original_candidate_checks_not_rechecked'
            and not any(row.get('status') == 'failed'
                        for row in result.get('pending_checks_replayed', {}).get('batches', []))):
        _, saved = _saved_check(engine, replay_check)
        reference = engine.issue_continuation_token({
            'replay_check':replay_check, 'path':path, 'edits':edits,
            'base_sha256':result['base_sha256'], 'candidate_sha256':result['candidate_sha256'],
            'environment_sha256':result['environment_sha256'],
            'executable_sha256':result['executable_sha256'], 'command':saved['arguments']['command'],
        }, prefix='finish1.')
        action = {'tool':'verify_behavior', 'arguments':{'replay_check':reference},
            'candidate_sha256':result['candidate_sha256'],
            'expires_in_seconds':engine.continuation_ttl_seconds,
            'instruction':'Finish verification of these exact saved candidate bytes before delivery. '
                'This executes the pinned batch and bounded pending checks without resending code or assertions. '
                'The host may call it after the model finishes. Process-local; not a verified candidate resource. '
                'If it returns failure, repair; if checks remain pending, follow its new finish_candidate action. '
                'Only a passed result with verified_candidate supplies deliverable code.'}
        result['finish_candidate'] = action
        result['next_action'] = action
    return result


def _finish_retained_candidate(engine, reference, timeout_seconds):
    if not re.fullmatch(r'finish1\.[a-f0-9]{32}', reference):
        raise ValueError('Invalid candidate finalization reference')
    saved = engine.get_continuation_token(reference)
    if saved is None:
        raise ValueError('Candidate finalization expired or belongs to another server; preview again')
    if engine.task_requirements:
        engine.task_requirements.fresh()
    _saved_check(engine, saved['replay_check'])  # Includes workspace, HEAD, task and original-check binding.
    executable = shutil.which(saved['command'][0], path=_probe_environment().get('PATH'))
    if (_hash(_json(_snapshot(engine.workspace)).encode()) != saved['base_sha256']
            or _history_environment_hash() != saved['environment_sha256']
            or not executable or _hash(Path(executable).read_bytes()) != saved['executable_sha256']):
        raise ValueError('Candidate finalization is stale: source or runtime changed')
    result = preview_repair(engine, saved['replay_check'], saved['path'], saved['edits'],
                            timeout_seconds, replay_pending=True)
    if result.get('candidate_sha256') != saved['candidate_sha256']:
        result.update(status='incomplete', reason='finalized_candidate_does_not_match')
        for key in ('verified_candidate', 'verified_edits', 'finish_candidate', 'next_action'):
            result.pop(key, None)
    result['finalized_candidate_sha256'] = saved['candidate_sha256']
    return result


def retained_draft_context(engine, replay_check, path, draft_sha256, *, line=1, max_chars=12000,
                           symbol=None, max_related=4, budget_seconds=2.0):
    """Read a source-bound in-session candidate without changing the workspace."""
    if (type(line) is not int or line < 1 or type(max_chars) is not int or not 500 <= max_chars <= 24000
            or not isinstance(replay_check, str) or not re.fullmatch(r'(?:[a-f0-9]{64}|revision1\.[a-f0-9]{32})', replay_check)
            or not isinstance(draft_sha256, str) or not re.fullmatch(r'[a-f0-9]{64}', draft_sha256)):
        raise ValueError('Supply both draft hashes, line >= 1 and max_chars between 500 and 24000')
    if type(max_related) is not int or not 0 <= max_related <= 8:
        raise ValueError('max_related must be between 0 and 8')
    if (isinstance(budget_seconds, bool) or not isinstance(budget_seconds, (int, float))
            or not math.isfinite(budget_seconds) or not 0.1 <= budget_seconds <= 5):
        raise ValueError('budget_seconds must be between 0.1 and 5')
    deadline = time.monotonic() + budget_seconds
    normalized, file = engine.workspace.require_readable(path)
    if replay_check.startswith('revision1.'):
        from .candidate_revision import revision_state, revision_bytes
        saved = revision_state(engine, replay_check, normalized)
        if draft_sha256 != saved['candidate_file_sha256']:
            raise ValueError('Candidate hash differs from this revision reference')
        original, candidate = revision_bytes(engine, saved)
        edit = {'source_sha256': saved['source_sha256'],
                'symbol': symbol or saved['edits'][0].get('symbol')}
        failed = saved.get('failed_ids', [])
    else:
        edit, failed = _retained_draft(engine, replay_check, normalized, draft_sha256)
        if symbol and symbol not in {edit['symbol'], edit['symbol'].rsplit('.', 1)[-1]}:
            raise ValueError('The requested symbol differs from this retained draft; use line to read its helpers')
        with file.open('rb') as stream:
            original = stream.read(1024 * 1024 + 1)
        if len(original) > 1024 * 1024:
            raise ValueError('Candidate source exceeds 1 MiB')
        candidate = _edited_bytes(original, [edit], path=normalized, runtime=engine.index.tree_sitter)
    target = None
    if symbol:
        from .patch_scope import _bodies, _unique_body
        name, _, end_byte, first_line = _unique_body(_bodies(candidate, normalized, engine.index.tree_sitter), edit['symbol'])
        target = {'symbol': name, 'start_line': first_line, 'end_line': candidate.count(b'\n', 0, end_byte) + 1}
        if line == 1:
            line = first_line
        if not target['start_line'] <= line <= target['end_line']:
            raise ValueError('Requested line is outside the candidate symbol; omit symbol for a file-range read')
    lines = candidate.decode('utf8').replace('\r\n', '\n').split('\n')
    if lines[-1] == '':
        lines.pop()
    if line > len(lines):
        raise ValueError('Requested line is beyond the candidate source')
    range_end = min(target['end_line'], len(lines)) if target else len(lines)
    evidence = None
    evidence_chars = 0
    if max_related and max_chars >= 1500 and edit.get('symbol'):
        from .patch_scope import _bodies, _unique_body
        from .test_evidence import review_test_evidence
        try:
            _, _, _, original_line = _unique_body(_bodies(original, normalized, engine.index.tree_sitter), edit['symbol'])
        except ValueError:
            original_line = None  # A candidate may introduce a new declaration.
        evidence = review_test_evidence(engine, [{'file_path': normalized, 'line': original_line}] if original_line else [],
            budget_seconds=max(0.0, min(0.8, deadline - time.monotonic())),
            max_chars=min(3000, max_chars // 3), limit=min(max_related, 3))
        evidence['source_kind'] = 'current_workspace'
        # These excerpts belong to the unedited tests and source, never to
        # the candidate. All source text shares the caller's original budget.
        evidence_chars = sum(len(s['text']) + 1 for s in evidence['snippets'])
    text, size = [], 0
    for number in range(line, range_end + 1):
        value = f'{number}: {lines[number - 1]}'
        if size + len(value) + 1 > max_chars - evidence_chars:
            break
        text.append(value)
        size += len(value) + 1
    if not text:
        raise ValueError('The requested source line exceeds max_chars; increase the budget or use native ranged reading')
    digest = _hash(candidate)
    snippet = {'file_path': normalized, 'line': line, 'end_line': line + len(text) - 1,
               'file_hash': digest, 'text': '\n'.join(text), 'source_kind':'proposed_candidate',
               'provenance':'retained-candidate-source',
               'range_truncated': line + len(text) <= range_end}
    if _hash(file.read_bytes()) != edit['source_sha256']:
        raise ValueError('Source changed while reading the candidate; preview again')
    result = {'path': normalized, 'source_kind':'proposed_candidate', 'draft_sha256':draft_sha256,
        'base_source_sha256':edit['source_sha256'], 'snippets':[snippet] if text else [],
        'checks_replayed': False, 'saved_failed_ids':list(failed),
        'scope':'Saved checks are historical results, not revalidated against current dependencies. '
                'Line numbers and file_hash refer to this candidate file, not the workspace file.'}
    if target:
        result['target_coverage'] = {**target, 'complete': line <= target['start_line'] and snippet['end_line'] >= target['end_line']}
    if snippet['range_truncated']:
        result['next'] = {'tool':'code_context', 'path':normalized, 'line':line + len(text),
            'replay_check':replay_check, 'draft_sha256':draft_sha256, 'max_chars':24000, 'max_related':0}
        if target:
            result['next']['symbol'] = symbol
            result['target_coverage']['next'] = dict(result['next'])
    if evidence is not None:
        result['test_evidence'] = evidence
    result['source_chars_returned'] = size + evidence_chars
    if engine.task_requirements:
        result['task_requirements'] = engine.task_requirements.summary()
    from .state_effects import candidate_order_checks
    order = candidate_order_checks(candidate, normalized, edit['symbol'], engine.index.tree_sitter, digest) if edit.get('symbol') else None
    if order:
        result['candidate_order_checks'] = order
    result['latency_ms'] = round((time.monotonic() - (deadline - budget_seconds)) * 1000, 3)
    result['budget_exceeded'] = time.monotonic() >= deadline
    return result


def _retain_preview(engine, token, head, path, edits, result):
    """Rank complete executions on the same pinned inputs. Keep at most four local drafts."""
    target = edits[0].get('symbol')
    key = (token, head, path, target, result['base_sha256'], result['environment_sha256'], result['executable_sha256'])
    failures = result['failed_ids']
    with engine.preview_lock:
        best, _ = engine.preview_best.get(key, (None, None))
        if best and best['candidate_sha256'] == result['candidate_sha256'] and set(best['failed_ids']) != set(failures):
            del engine.preview_best[key]
            result['revision_hint'] = 'The same candidate produced different outcomes. Recheck the public probe.'
            return
        if best is None or set(failures) < set(best['failed_ids']):
            best = deepcopy({'candidate_sha256': result['candidate_sha256'], 'edits': edits,
                             'failed_ids': failures, 'counterexamples': result.get('counterexamples', []),
                             'observed_field_samples': result.get('observed_field_samples', [])})
        submitted = None
        if target and best['candidate_sha256'] != result['candidate_sha256']:
            submitted = (result['candidate_sha256'], deepcopy(edits[0]), list(failures))
        engine.preview_best[key] = best, submitted
        if target:
            result['probe_candidate'] = {'path': path, 'replay_check': token, 'draft_sha256': result['candidate_sha256']}
            result['inspect_candidate'] = {'tool':'code_context', **result['probe_candidate'],
                'arguments':{**result['probe_candidate'], 'symbol':target},
                'instruction':'Copy arguments to read the exact submitted function. '
                              'Omit symbol and specify line for another range in this candidate. '
                              'Ordinary code_context reads the unedited workspace.'}
        engine.preview_best.move_to_end(key)
        if len(engine.preview_best) > 4:
            engine.preview_best.popitem(last=False)
        needs_revision = bool(failures) or result['status'] == 'incomplete'
        if needs_revision and target:
            result['revise_draft'] = {'draft_sha256': best['candidate_sha256'],
                'usage': 'Use edits=[{draft_sha256,changes:[{before,after}]}] for a small correction within this retained function. '
                         'The same check batch runs on the composed edits. On pass, apply verified_edits to the original source.'}
        if needs_revision and best['candidate_sha256'] != result['candidate_sha256']:
            result['best_public_draft'] = deepcopy(best)
            if target:
                result['revise_submitted_draft'] = {
                    'draft_sha256': result['candidate_sha256'],
                    'usage': 'To keep the latest fixes and repair its regressions, use this hash with '
                             'edits=[{draft_sha256,changes:[{before,after}]}]. '
                             'This submitted draft expires after the next completed preview; the best draft remains available.'}
            previous = set(best['failed_ids'])
            result['draft_delta'] = {'newly_failing': [name for name in failures if name not in previous],
                                     'newly_passing': [name for name in best['failed_ids'] if name not in failures]}
            result['revision_hint'] = ('The retained draft keeps the previously passing controls. '
                'Either carry newly_passing fixes into that draft or correct newly_failing checks in the latest submitted draft. '
                'Use the matching hash and rerun the same pinned batch; neither choice changes the required outcomes.')


def _validate_edits(path, edits):
    if not isinstance(path, str) or not isinstance(edits, list) or not 1 <= len(edits) <= 32:
        raise ValueError('Supply a repository file and 1-32 exact edits')
    if isinstance(edits[0], dict) and 'insert_before_line' in edits[0]:
        edit = edits[0]
        if (len(edits) != 1 or set(edit) != {'insert_before_line', 'source_sha256', 'insert'}
                or type(edit['insert_before_line']) is not int or edit['insert_before_line'] < 1
                or not isinstance(edit['source_sha256'], str) or not re.fullmatch(r'[a-f0-9]{64}', edit['source_sha256'])
                or not isinstance(edit['insert'], str) or not edit['insert'].strip()
                or len(_json(edit).encode()) > 64000):
            raise ValueError('Supply a single insert_before_line, source_sha256 and nonempty insert within 64 KiB')
        return
    if isinstance(edits[0], dict) and 'symbol' in edits[0]:
        edit = edits[0]
        if (len(edits) != 1 or set(edit) != {'symbol', 'source_sha256', 'body'}
                or not isinstance(edit['symbol'], str) or not 1 <= len(edit['symbol'].strip()) <= 500
                or not isinstance(edit['source_sha256'], str) or not re.fullmatch(r'[a-f0-9]{64}', edit['source_sha256'])
                or not isinstance(edit['body'], str) or len(_json(edit).encode()) > 64000):
            raise ValueError('Supply one symbol, source_sha256 and complete body within 64 KiB')
        return
    if isinstance(edits[0], dict) and 'start_line' in edits[0]:
        fields = {'start_line', 'end_line', 'source_sha256', 'after'}
        for edit in edits:
            if (not isinstance(edit, dict) or set(edit) != fields or not isinstance(edit['after'], str)
                    or type(edit['start_line']) is not int or type(edit['end_line']) is not int
                    or not 1 <= edit['start_line'] <= edit['end_line'] or not isinstance(edit['source_sha256'], str)
                    or not re.fullmatch(r'[a-f0-9]{64}', edit['source_sha256'])):
                raise ValueError('Supply inclusive original line ranges, source_sha256 and replacement text')
        if len(_json(edits).encode()) > 64000:
            raise ValueError('Proposed line edits exceed 64 KiB')
        return
    if any(not isinstance(e, dict) or set(e) != {'before', 'after'} or not isinstance(e['before'], str)
           or not e['before'] or not isinstance(e['after'], str) for e in edits) or len(_json(edits).encode()) > 64000:
        raise ValueError('Each edit needs before/after strings, within 64 KiB total')


def _stage_proposal(directory, manifest, path, edits, runtime=None, *, inspection=None):
    # Only literal keys from the verified manifest can reach filesystem I/O.
    if path not in manifest:
        raise ValueError('Candidate file is absent from this source snapshot')
    file = directory / path
    if file.stat().st_size > 1024 * 1024:
        raise ValueError('Proposed edits support text files up to 1 MiB')
    before = file.read_bytes()
    data = _edited_bytes(before, edits, path=path, runtime=runtime)
    if inspection is not None:
        from .nullable_access import candidate_nullable_accesses
        nullable = candidate_nullable_accesses(before, data, path)
        if nullable:
            inspection['candidate_nullable_accesses'] = nullable
        from .predicate_changes import candidate_predicates
        report = candidate_predicates(before, data, path, runtime)
        if report:
            inspection['candidate_predicate_changes'] = report
    file.write_bytes(data)
    return _hash(data)


def _edited_bytes(data, edits, *, path=None, runtime=None):
    if 'insert_before_line' in edits[0]:
        edit = edits[0]
        if edit['source_sha256'] != _hash(data):
            raise ValueError('Insertion refers to different source bytes')
        lines = StringIO(data.decode('utf-8'), newline='').readlines()
        index = edit['insert_before_line'] - 1
        if not 0 <= index < len(lines):
            raise ValueError('Insertion is outside the source file')
        original = lines[index]
        ending = original[len(original.rstrip('\r\n')):] or ('\r\n' if b'\r\n' in data else '\n')
        block = edit['insert'].replace('\r\n','\n').replace('\r','\n').rstrip(' \t\n')
        if block.split('\n')[-1].rstrip() == original.rstrip():
            raise ValueError('Insertion repeats the preserved line. Submit new lines only.')
        lines.insert(index, block.replace('\n',ending) + ending)
        return ''.join(lines).encode('utf-8')
    if 'symbol' in edits[0]:
        from .patch_scope import replace_body
        edit = edits[0]
        if edit['source_sha256'] != _hash(data):
            raise ValueError('Body edit refers to different source bytes')
        return replace_body(data, path, edit['symbol'], edit['body'], runtime)
    if 'start_line' in edits[0]:
        digest = _hash(data)
        # Use parser line numbers while preserving original line terminators.
        lines = StringIO(data.decode('utf-8'), newline='').readlines()
        boundary = len(lines) + 1
        for edit in sorted(edits, key=lambda row: row['start_line'], reverse=True):
            start, end = edit['start_line'], edit['end_line']
            if edit['source_sha256'] != digest:
                raise ValueError('Line edit refers to different source bytes')
            if end >= boundary:
                raise ValueError('Line edit is outside the file or overlaps another range')
            last = lines[end-1]
            ending = last[len(last.rstrip('\r\n')):]
            separator = ending or ('\r\n' if b'\r\n' in data else '\n')
            after = edit['after'].replace('\r\n', '\n').replace('\n', separator)
            lines[start-1:end] = [after + ending] if after else []
            boundary = start
        return ''.join(lines).encode('utf-8')
    crlf = b'\r\n' in data and b'\n' not in data.replace(b'\r\n', b'')
    text = data.decode('utf-8')
    if crlf:
        text = text.replace('\r\n', '\n')
    for index, edit in enumerate(edits, 1):
        before, after = (edit[k].replace('\r\n', '\n') if crlf else edit[k] for k in ('before', 'after'))
        matches = text.count(before)
        if matches != 1:
            guidance = (' Ordinary preview_repair edits target the unchanged workspace; previous proposals were not applied. '
                        'To change a retained candidate, use the returned revise_candidate.arguments with candidate_revision '
                        'and changes. Otherwise reread code_context and submit edits against that workspace source.'
                        if path is not None else '')
            raise ValueError(f'Edit {index}: before span must match exactly once; found {matches} after the preceding edits' + guidance)
        text = text.replace(before, after, 1)
    return (text.replace('\n', '\r\n') if crlf else text).encode('utf-8')


def check_repair_edits(engine, path, edits):
    _validate_edits(path, edits)
    relative, file = engine.workspace.require_readable(path)
    with file.open('rb') as stream:
        data = stream.read(1024 * 1024 + 1)
    if len(data) > 1024 * 1024:
        raise ValueError('Proposed edits support text files up to 1 MiB')
    candidate = _edited_bytes(data, edits, path=relative, runtime=engine.index.tree_sitter)
    from .predicate_changes import javascript_conditions, predicate_changes
    from difflib import SequenceMatcher
    from .test_evidence import review_test_evidence
    changes = [op for op in SequenceMatcher(None, data.splitlines(), candidate.splitlines()).get_opcodes()
               if op[0] != 'equal']
    compatibility = javascript_conditions(data, candidate, str(relative), changes, engine.index.tree_sitter)
    if compatibility is None:
        compatibility = predicate_changes(data, candidate, str(relative))
    locations = [{'file_path': str(relative), 'line': op[1] + 1} for op in changes[:4]]
    tests = review_test_evidence(engine, locations, budget_seconds=0.5) if locations else None
    if _hash(file.read_bytes()) != _hash(data):
        raise ValueError('Source changed during edit inspection; read current source and retry')
    source_hash, candidate_hash = _hash(data), _hash(candidate)
    from .nullable_access import candidate_nullable_accesses
    nullable = candidate_nullable_accesses(data, candidate, str(relative))
    checked = {}
    if str(relative).endswith('.py'):
        ref = engine.issue_continuation_token({'path':str(relative), 'edits':edits, 'source_sha256':source_hash,
                                               'candidate_sha256':candidate_hash}, prefix='edit1.')
        checked = {'checked_proposal':{'path':str(relative),'checked_edit':ref}}
    return {'file_path': str(relative), 'source_sha256': source_hash, 'candidate_sha256': candidate_hash, **checked,
            'edit_count': len(edits), 'changed': candidate != data, 'checks_executed': 0, 'applicable': True,
            'predicate_changes': compatibility,
            **({'candidate_nullable_accesses': nullable} if nullable else {}),
            **({'test_evidence': tests} if tests and tests.get('snippets') else {}),
            **({'next_action': {'tool': 'verify_behavior', 'mode': 'compare_head',
                'proposed_edit': {'path': str(relative), 'edits': edits},
                'probe_output': {'observations': [{'id': 'unchanged_call', 'value': 'replace with actual JSON output'}]},
                'instruction': 'Supply the runtime command and an observation probe. Declare required changed outputs; all other observations must retain their HEAD values. Include unchanged callers for the changed choices.'}}
               if any(compatibility.get(key) for key in ('changes', 'before', 'candidate')) else {})}


def _comparison_expectations(spec):
    declared = spec.get('expected_changes', {})
    if not isinstance(declared, dict) or len(declared) > 128:
        raise ValueError('expected_changes must map observation IDs to baseline/current values')
    for name, pair in declared.items():
        if not isinstance(name, str) or not isinstance(pair, dict) or set(pair) != {'baseline', 'current'}:
            raise ValueError('Each expected change requires explicit baseline and current values')
        _json(pair)
    expected_current = spec.get('expected_current', {})
    if (not isinstance(expected_current, dict) or len(expected_current) > 128
            or any(not isinstance(name, str) or not 1 <= len(name) <= 160 for name in expected_current)
            or declared.keys() & expected_current.keys()):
        raise ValueError('expected_current maps unique observation IDs to required current JSON values; do not overlap expected_changes')
    _json(expected_current)
    return declared, expected_current


def _execute(engine, spec, probe_bytes, probe_relative, timeout_seconds, identity, inputs_unchanged, *, proposal=None, expected_candidate=None, replay_pending=False, baseline_only=False) -> dict:
    started = time.monotonic()
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or not math.isfinite(timeout_seconds) or not 0.1 <= timeout_seconds <= 120:
        raise ValueError('timeout_seconds must be between 0.1 and 120 per command')
    workspace = engine.workspace
    if _git(workspace, 'rev-parse', '--show-prefix').strip():
        raise ValueError('Run verification with the Git repository root as workspace')
    command = spec.get('command')
    _validate_probe_command(command)
    executable = shutil.which(command[0], path=_probe_environment().get('PATH'))
    if not executable:
        raise ValueError('Command executable was not found')
    executable_path = Path(executable).resolve()
    if executable_path.is_relative_to(workspace.root):
        raise ValueError('Use an interpreter/toolchain outside the compared repository')
    command = [str(executable_path), *command[1:]]
    declared, expected_current = _comparison_expectations(spec)
    mode = spec.get('mode', 'compare_head')
    if baseline_only and (mode != 'compare_head' or proposal is not None):
        raise ValueError('Baseline preflight requires a HEAD comparison without candidate edits')
    if not isinstance(mode, str) or mode not in {'compare_head', 'requirements', 'command_exit'}:
        raise ValueError('mode must be compare_head, requirements or internal command_exit')
    if mode == 'command_exit' and (expected_current != {'build_exit': 0} or declared
            or spec.get('coverage_matrix') or spec.get('expected_relations')
            or identity.get('invocation') != 'mcp_inline'):
        raise ValueError('command_exit only checks the selected command exit code against zero')
    task = engine.task_requirements
    if task:
        task.fresh()
        identity = {**identity, 'task_binding': task.binding(),
                    **({'task_clause_catalog': task.clauses} if mode == 'requirements' else {})}
        if mode == 'requirements' and not identity.get('requirement_sources'):
            raise ValueError('Attached task requirements need checks with complete exact requirement quotes; low-level expectations cannot establish task provenance')
    relations = _requirement_relations(spec, expected_current)
    targets = {**expected_current, **relations}
    if mode == 'requirements' and (not targets or declared):
        raise ValueError('requirements mode needs expected_current or expected_relations and cannot use expected_changes')
    matrix = _coverage_matrix(spec, targets)
    if proposal is not None:
        from .candidate_syntax import candidate_syntax_failure
        rejected = candidate_syntax_failure(engine, *proposal)
        if rejected:
            return rejected
    head = _git(workspace, 'rev-parse', '--verify', 'HEAD').decode().strip()
    receipt = {
        'protocol': 'myagent-contract-verification-v1', 'run_id': str(uuid.uuid4()),
        'status': 'incomplete', 'baseline_commit': head, 'workspace': str(workspace.root),
        **identity, 'probe_sha256': _hash(probe_bytes),
        'command': command, 'executable_sha256': _hash(executable_path.read_bytes()),
        'environment_sha256': _history_environment_hash(),
        'mode': mode, 'baseline_executed': False, 'timeout_seconds': float(timeout_seconds),
        'probe_suffix': Path(probe_relative).suffix,
        'scope': ('command_exit_only' if mode == 'command_exit' else
                  'declared_requirements_only' if mode == 'requirements' else 'declared_observations_only'),
        'exhaustive': False, 'differences': [],
        'runtime_dependencies': 'not_fingerprinted; receipt describes the runtime at execution, not current dependency freshness',
        'expected_changes': declared, 'created_unix': time.time(),
        'expected_current': expected_current, 'expected_relations': relations,
        'coverage': _coverage_result(matrix, {}, set()),
        'interpretation': ('Selected command exit zero on current/candidate only; HEAD is a revision anchor, not executed. '
                          'This establishes neither behavior compatibility nor complete task coverage.'
                          if mode == 'command_exit' else
                          'Current outputs checked against caller-declared requirements; HEAD is only the source revision anchor, '
                           'not an executed behavioral reference. Passing does not establish compatibility or complete requirements coverage.'
                          if mode == 'requirements' else
                          'Observed differences under this probe/runtime. Passing does not prove all repository behavior or test coverage.'),
    }
    temporary_root = _storage(engine, 'contract-checks')
    temporary_root.mkdir(exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix='run-', dir=temporary_root) as temp:
            staging = Path(temp)
            current, baseline = staging / 'current', staging / 'baseline'
            current.mkdir()
            from .node_dependencies import MARKER, check_node_dependencies, dependency_parent
            dependency_root = dependency_parent(temporary_root.parent)
            manifest = _snapshot(workspace, current, node_dependency_parent=dependency_root)
            dependency_marker = dependency_root / MARKER
            dependencies = (json.loads(dependency_marker.read_text(encoding='utf-8'))
                            if dependency_marker.is_file() else None)
            if dependencies is not None:
                receipt['node_dependency_snapshot'] = {**dependencies,
                    'scope': 'Independent installed-package copy shared by this run; original dependencies are not modified. No packages were installed.'}
            receipt['source_manifest'] = manifest
            receipt['source_snapshot_sha256'] = _hash(_json(manifest).encode())
            expected_snapshots = {'current': dict(manifest)}
            if proposal is not None:
                expected_snapshots['current'][proposal[0]] = _stage_proposal(current, manifest, *proposal,
                    runtime=engine.index.tree_sitter, inspection=receipt)
                receipt['candidate_file_sha256'] = expected_snapshots['current'][proposal[0]]
                if proposal[1][0].get('symbol'):
                    candidate_source = (current / proposal[0]).read_bytes()
                    if mode == 'requirements':
                        from .state_effects import candidate_order_checks
                        order_checks = candidate_order_checks(candidate_source, proposal[0], proposal[1][0]['symbol'],
                            engine.index.tree_sitter, expected_snapshots['current'][proposal[0]])
                        if order_checks:
                            receipt['candidate_order_checks'] = order_checks
                receipt['candidate_sha256'] = _hash(_json(expected_snapshots['current']).encode())
                if expected_candidate is not None and receipt['candidate_sha256'] != expected_candidate:
                    raise ValueError('Retained candidate snapshot has changed. Preview against the current workspace first.')
            directories = [] if baseline_only else [('current', current)]
            if mode == 'compare_head':
                baseline.mkdir()
                expected_snapshots['baseline'] = _head_snapshot(workspace, head, baseline)
                if not baseline_only and spec.get('_frozen_tests'):
                    from .test_verification import freeze_tests
                    frozen = freeze_tests(baseline, current, expected_snapshots['baseline'],
                                          expected_snapshots['current'], spec['_frozen_tests'],
                                          candidate=proposal[0] if proposal else None)
                    receipt['frozen_test_snapshot_sha256'] = _hash(_json(frozen).encode())
                directories.insert(0, ('baseline', baseline))
            # Match the original-test runner's host-pinned version input. It is
            # measurement apparatus, not an editable part of the candidate.
            from .test_verification import _version_input
            python_probe = receipt['probe_suffix'] == '.py'
            version_input = _version_input(workspace, head) if python_probe else None
            if version_input:
                relative, raw = version_input
                digest = _hash(raw)
                if relative == probe_relative or any(relative in snapshot for snapshot in expected_snapshots.values()):
                    raise ValueError('Generated version input overlaps a snapshot source or probe')
                for label, directory in directories:
                    with (directory / relative).open('xb') as stream:
                        stream.write(raw)
                    expected_snapshots[label][relative] = digest
                receipt['generated_version'] = {'path':relative, 'sha256':digest}
            # The probe is the shared measurement apparatus, not a source change.
            for _, directory in directories:
                path = directory / probe_relative
                if identity['invocation'] == 'mcp_inline' and path.exists():
                    raise ValueError('Generated probe name conflicts with repository source')
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(probe_bytes)
            for expected_snapshot in expected_snapshots.values():
                expected_snapshot[probe_relative] = receipt['probe_sha256']
            outcomes = {}
            for label, directory in directories:
                diagnostic_expected = None
                if label == 'current':
                    diagnostic_expected = {**outcomes.get('baseline', {}).get('observations', {}),
                                           **{name: pair['current'] for name, pair in declared.items()},
                                           **expected_current}
                outcomes[label] = _run(command, directory, directory / probe_relative,
                                       staging / label, float(timeout_seconds), output_prefix=receipt.get('check_output_prefix'),
                                       diagnostic_expected=diagnostic_expected)
                if label == 'baseline':
                    receipt['baseline_executed'] = True
                # Copying already hashed every source byte; compare the entire tree after
                # execution against that manifest, including additions and deletions.
                observed_snapshot = _file_hashes(directory)
                if observed_snapshot != expected_snapshots[label]:
                    outcomes[label]['error'] = 'probe_modified_source_snapshot'
                    outcomes[label]['source_changes'] = _snapshot_changes(expected_snapshots[label], observed_snapshot)
                try:
                    check_node_dependencies(dependency_root, dependencies)
                except (OSError, ValueError) as exc:
                    outcomes[label]['error'] = 'probe_modified_dependency_snapshot'
                    outcomes[label]['dependency_error'] = str(exc)
                    break
            state_details = {}
            if mode == 'compare_head' and not declared and not expected_current and b'def field_hashes(sample):' in probe_bytes:
                from .call_capture import _REPEAT_METHOD, _REPEAT_REPORT, summarize_repeat_fields
                if probe_bytes.endswith(_REPEAT_REPORT.encode()) and _REPEAT_METHOD.encode() in probe_bytes:
                    state_details = summarize_repeat_fields(outcomes['baseline']['observations'],
                                                            outcomes.get('current', {}).get('observations', {}))
            receipt['runs'] = outcomes
            if any(outcome['error'] for outcome in outcomes.values()):
                receipt['reason'] = 'probe_execution_incomplete'
            elif baseline_only:
                before = outcomes['baseline']['observations']
                required_ids = spec.get('required_observation_ids')
                if required_ids is not None and set(required_ids) != before.keys():
                    receipt['reason'] = 'fixed_observation_ids_mismatch'
                elif missing := (declared.keys() | expected_current.keys()) - before.keys():
                    receipt['reason'] = 'missing_baseline_observation: ' + min(missing)
                elif mismatched := [key for key, pair in declared.items() if _json(before[key]) != _json(pair['baseline'])]:
                    receipt['reason'] = 'declared_baseline_mismatch: ' + mismatched[0]
                else:
                    receipt['status'] = 'ready'
            elif mode == 'command_exit':
                after = outcomes['current']['observations']
                if after.keys() != expected_current.keys():
                    receipt['reason'] = 'command_exit_observation_missing_or_extra'
                else:
                    passed = type(after['build_exit']) is int and after['build_exit'] == 0
                    receipt['differences'] = [{'id': 'build_exit', 'current': after['build_exit'],
                        'matches_declared_change': passed,
                        'comparison': 'required_exit_code; baseline_not_executed'}]
                    receipt['observations_checked'] = 1
                    receipt['observation_ids'] = ['build_exit']
                    receipt['status'] = 'passed' if passed else 'failed'
                    if not passed:
                        from .build_verification import classify_build_failure
                        classify_build_failure(receipt, outcomes['current'])
            elif mode == 'requirements':
                after = outcomes['current']['observations']
                if after.keys() != targets.keys():
                    receipt['reason'] = 'requirement_ids_mismatch'
                    receipt['missing_observation_ids'] = sorted(targets.keys() - after.keys())
                    receipt['undeclared_observation_ids'] = sorted(after.keys() - targets.keys())
                else:
                    receipt['differences'] = [_requirement_difference(name, value, expected_current, relations)
                                              for name, value in after.items()]
                    auto_captured = {row['id'] for row in receipt.get('requirement_checks', []) if 'relation' in row}
                    declared_checks = {row['id'] for row in receipt.get('requirement_checks', [])}
                    for difference in receipt['differences']:
                        if difference['id'] in receipt.get('requirement_sources', {}):
                            difference['requirement_source'] = receipt['requirement_sources'][difference['id']]
                            difference['requirement_origin'] = 'host_task_exact_quote; predicate_alignment_not_verified'
                        if (difference['id'] in declared_checks and isinstance(difference['current'], dict)
                                and 'check_error' in difference['current']):
                            difference['error'] = 'requirement_check_execution_error'
                        if difference['id'] in auto_captured:
                            difference['comparison'] = 'tool_captured_before_after; baseline_not_executed'
                            difference['capture_scope'] = 'JSON snapshots around caller-defined action; selected fields only'
                    receipt['observations_checked'] = len(after)
                    receipt['observation_ids'] = list(after)
                    receipt['status'] = 'passed' if all(row['matches_requirement'] for row in receipt['differences']) else 'failed'
                    if any(row.get('error') for row in receipt['differences']):
                        receipt['status'] = 'incomplete'
                        receipt['reason'] = ('requirement_check_execution_error' if any(
                            row.get('error') == 'requirement_check_execution_error' for row in receipt['differences'])
                            else 'invalid_relation_observation')
                receipt['coverage'] = _coverage_result(matrix, after,
                    {row['id'] for row in receipt['differences'] if row['matches_requirement']})
                if receipt['status'] == 'passed' and receipt['coverage']['status'] == 'incomplete':
                    receipt['status'] = 'incomplete'
                    receipt['reason'] = 'declared_combinations_missing'
            else:
                before, after = (outcomes[label]['observations'] for label in ('baseline', 'current'))
                required_ids = spec.get('required_observation_ids')
                if required_ids is not None and (set(required_ids) != before.keys() or set(required_ids) != after.keys()):
                    receipt['reason'] = 'fixed_observation_ids_mismatch'
                    receipt['missing_observation_ids'] = sorted(set(required_ids) - (before.keys() & after.keys()))
                    receipt['unexpected_observation_ids'] = sorted((before.keys() | after.keys()) - set(required_ids))
                elif before.keys() != after.keys() or not (declared.keys() | expected_current.keys()) <= before.keys():
                    receipt['reason'] = 'observation_ids_changed_or_expected_id_missing'
                else:
                    for name in before:
                        expected = declared.get(name)
                        equal = _json(before[name]) == _json(after[name])
                        intended = (expected is not None and _json(before[name]) == _json(expected['baseline'])
                                    and _json(after[name]) == _json(expected['current']))
                        current_requirement = name in expected_current
                        if current_requirement:
                            intended = _json(after[name]) == _json(expected_current[name])
                        if not equal or expected is not None or current_requirement:
                            row = {'id': name, 'baseline': before[name], 'current': after[name],
                                   'matches_declared_change': intended}
                            if name in state_details:
                                row.update(state_details[name])
                            if current_requirement:
                                row['comparison'] = 'required_current_value; baseline_observed'
                            receipt['differences'].append(row)
                            if not intended and (expected is not None or current_requirement):
                                receipt.setdefault('expectation_mismatches', []).append({
                                    'id': name, 'reason': 'literal_JSON_value_does_not_match',
                                    'required_current': expected_current[name] if current_requirement else expected['current'],
                                    'instruction': 'Supply the actual required JSON output, not prose. Use expected_current when no exact baseline value is required; other observations must remain equal.'})
                    receipt['observations_checked'] = len(before)
                    receipt['observation_ids'] = list(before)
                    receipt['status'] = 'failed' if any(not row['matches_declared_change'] for row in receipt['differences']) else 'passed'
            if (_snapshot(workspace) != manifest
                    or _git(workspace, 'rev-parse', 'HEAD').decode().strip() != head
                    or not inputs_unchanged()
                    or (python_probe and _version_input(workspace, head) != version_input)
                    or _history_environment_hash() != receipt['environment_sha256']
                    or _hash(executable_path.read_bytes()) != receipt['executable_sha256']):
                receipt['status'] = 'stale'
                receipt['reason'] = 'workspace_changed_during_verification'
            if task:
                task.fresh()
            if baseline_only:
                return receipt
            if proposal is None:
                _record_input_evidence(engine, receipt, current)
            elif receipt['status'] in {'passed', 'failed'}:
                from .probe_inputs import input_evidence
                inputs = input_evidence(receipt.get('runs', {}).get('current', {}).get('input_trace'),
                    source_root=current, runtime=engine.index.tree_sitter, current_run_id=receipt['run_id'], group_pairs=True)
                if inputs:
                    groups = []
                    for group in inputs['groups'][:2]:
                        groups.append({key: group[key] for key in ('module', 'export', 'calls_recorded',
                            'partial_calls', 'unobserved_combinations', 'same_object_gaps') if key in group})
                        examples = group['pairs_not_observed_together']
                        groups[-1]['pairs_not_observed_together'] = examples[:2]
                        groups[-1]['pairs_omitted'] = group['pairs_omitted'] + max(0, len(examples) - 2)
                        groups[-1]['source'] = {key: group['source_dimensions'][key] for key in
                            ('file_path', 'file_hash', 'line', 'status') if key in group['source_dimensions']}
                    receipt['candidate_input_coverage'] = {key: inputs[key] for key in
                        ('status', 'runtime_observed', 'omitted_calls', 'sites_truncated', 'interpretation')}
                    receipt['candidate_input_coverage'].update(groups=groups, exhaustive=False,
                        source_kind='proposed_candidate', history_runs=0,
                        groups_omitted=inputs.get('groups_omitted', 0) + max(0, len(inputs['groups']) - len(groups)))
    except (OSError, ValueError, PolicyError, subprocess.SubprocessError) as exc:
        receipt['reason'] = f'{type(exc).__name__}: {exc}'
        receipt['status'] = 'incomplete'
    if baseline_only:
        return receipt
    if proposal is not None:
        rows = receipt['differences']
        if mode in {'compare_head', 'command_exit'}:
            differences = []
            for row in sorted(rows, key=lambda entry: entry['matches_declared_change'])[:16]:
                current = row['current']
                detail = {**row, 'current': _bounded_value(current)}
                if 'baseline' in row:
                    detail['baseline'] = _bounded_value(row['baseline'])
                name = row['id']
                expected = expected_current.get(name, declared.get(name, {}).get('current', row.get('baseline')))
                if name in expected_current or name in declared:
                    detail['required_current'] = _bounded_value(expected)
                if name in declared:
                    detail['required_baseline'] = _bounded_value(declared[name]['baseline'])
                if not row['matches_declared_change'] and len(differences) < 4 and isinstance(expected, (list, dict)):
                    detail['field_comparison'] = 'required_current_vs_candidate' if name in expected_current or name in declared else 'head_vs_candidate'
                    detail['field_changes'] = _preservation_changes(expected, current, exact=True, limit=4)
                    detail['field_changes']['value_roles'] = {'before': 'expected output', 'after': 'observed candidate output'}
                differences.append(detail)
            sites = None
            if receipt['status'] == 'failed' and proposal[1][0].get('symbol'):
                from .state_effects import mismatch_write_sites
                sites = mismatch_write_sites(candidate_source, proposal[0], proposal[1][0]['symbol'],
                    engine.index.tree_sitter, expected_snapshots['current'][proposal[0]], differences)
            result = {'status': receipt['status'], 'reason': receipt.get('reason'),
                    'scope': 'command_exit_only' if mode == 'command_exit' else 'proposed_edits_vs_head',
                    'mode': mode,
                    **({'mismatch_write_sites':sites} if sites else {}),
                    'path': proposal[0], 'baseline_commit': head, 'baseline_executed': receipt['baseline_executed'],
                    'base_sha256': receipt.get('source_snapshot_sha256'), 'candidate_sha256': receipt.get('candidate_sha256'),
                    'candidate_hash_scope': 'source_snapshot',
                    'candidate_file_sha256': receipt.get('candidate_file_sha256'),
                    'observations_checked': receipt.get('observations_checked', 0), 'exhaustive': False,
                    'differences': differences, 'omitted_differences': max(0, len(rows) - len(differences))}
            if receipt.get('reason') == 'fixed_observation_ids_mismatch':
                for key in ('missing_observation_ids', 'unexpected_observation_ids'):
                    result[key] = receipt[key]
            if review := _comparison_review(receipt):
                result['comparison_review'] = review
            # Candidate detail helps explain a counterexample without exposing
            # baseline implementation internals or treating traces as assertions.
            diagnostics = receipt.get('runs', {}).get('current', {}).get('probe_diagnostics')
            if diagnostics is not None:
                diagnostics = deepcopy(diagnostics)
                # Unchanged observations are absent from differences. Derive
                # their verdict from the completed comparison, never from the
                # caller's diagnostic text or the bounded public difference list.
                verdicts = {row['id']: row['matches_declared_change'] for row in rows}
                before = receipt.get('runs', {}).get('baseline', {}).get('observations', {})
                after = receipt.get('runs', {}).get('current', {}).get('observations', {})
                for item in diagnostics['items']:
                    name = item['id']
                    verdict = None
                    if receipt['status'] in {'passed', 'failed'} and name in after:
                        if mode == 'command_exit':
                            verdict = verdicts.get(name)
                        elif name in before:
                            verdict = verdicts.get(name, _json(before[name]) == _json(after[name]))
                    item['observation_status'] = ('passed' if verdict is True else
                                                  'failed' if verdict is False else 'unverified')
                result['candidate_diagnostics'] = diagnostics
            if receipt['status'] == 'failed' and mode == 'compare_head':
                before = receipt['runs']['baseline']['observations']
                after = receipt['runs']['current']['observations']
                controls = [name for name in before if name not in declared and name not in expected_current
                            and name in after and _json(before[name]) == _json(after[name])]
                # Sample across probe order so controls do not all come from the
                # first parameter group. These are observed equalities, not coverage.
                selected = sorted({i * (len(controls) - 1) // 2 for i in range(3)}) if controls else []
                result['passing_controls'] = [{'id':controls[i], 'value':_bounded_value(after[controls[i]]),
                                              'comparison':'equal_HEAD_and_candidate'} for i in selected]
                result['passing_controls_omitted'] = len(controls) - len(selected)
                from .counterexample_controls import related_passing_controls
                paired = related_passing_controls(before, after, controls, rows)
                if paired:
                    result['related_passing_controls'] = paired
            if receipt['status'] == 'incomplete':
                result['execution_failures'] = [
                    {'run': label, **{key: run[key] for key in
                        ('error', 'exit_code', 'latency_ms', 'stderr_excerpt', 'execution_stage', 'output_guidance', 'source_changes') if key in run}}
                    for label, run in receipt.get('runs', {}).items() if run.get('error')
                ]
            _finish_candidate_checks(engine, receipt, result, proposal, replay_pending=replay_pending)
            if 'checker_exit_code' in receipt:
                result.update(checker_exit_code=receipt['checker_exit_code'], next_action=receipt['next_action'])
                result.pop('revise_candidate', None)
            return result
        failed = [r['id'] for r in rows if not r.get('matches_requirement')]
        result = {'status': receipt['status'], 'reason': receipt.get('reason'), 'scope': 'proposed_edits_only',
                **({'generated_version':receipt['generated_version']} if receipt.get('generated_version') else {}),
                'path': proposal[0], 'base_sha256': receipt.get('source_snapshot_sha256'),
                'environment_sha256': receipt['environment_sha256'], 'executable_sha256': receipt['executable_sha256'],
                'candidate_sha256': receipt.get('candidate_sha256'), 'checks_executed': len(rows),
                'candidate_hash_scope': 'source_snapshot',
                'candidate_file_sha256': receipt.get('candidate_file_sha256'),
                'failed_count': len(failed), 'failed_ids': failed, 'exhaustive': False}
        if receipt['status'] in {'passed', 'failed'} and receipt.get('candidate_order_checks'):
            result['candidate_order_checks'] = receipt['candidate_order_checks']
        if receipt.get('candidate_input_coverage'):
            result['candidate_input_coverage'] = receipt['candidate_input_coverage']
        if receipt['status'] == 'incomplete':
            result['execution_failures'] = [
                {'run': label, **{key: run[key] for key in ('error', 'exit_code', 'latency_ms', 'stderr_excerpt', 'execution_stage', 'output_guidance', 'source_changes')
                                 if key in run}}
                for label, run in receipt.get('runs', {}).items() if run.get('error')]
            result['next_action'] = {'tool': 'preview_repair', 'path': proposal[0],
                'instruction': 'Correct the candidate execution error and replay the pinned checks. '
                               'Incomplete execution establishes no pass or behavioral failure count.'}
        if receipt['status'] == 'failed':
            from .predicate_observations import failed_field_samples
            from .prose import preservation_verdict
            declarations = {check['id']: check for check in receipt.get('requirement_checks', [])}
            examples = []
            # Keep observed changes to existing values visible within the example budget.
            for row in sorted(rows, key=lambda entry: entry.get('required_relation') is None):
                if row['matches_requirement'] or len(examples) == 6:
                    continue
                check = declarations.get(row['id'], {})
                example = {'id': row['id'], **{key: _bounded_value(check[key]) for key in
                    ('expression', 'requirement_id', 'relation') if key in check},
                    **{key: _bounded_value(row[key]) for key in
                    ('current', 'required_current', 'required_relation') if key in row}}
                if row.get('requirement_source'):
                    example['requirement_source'] = row['requirement_source']
                elif check.get('requirement'):
                    example['requirement'] = _bounded_value(check['requirement'])
                changes = row.get('preservation')
                if changes:
                    # A long appended error can put the changed state outside the excerpt.
                    example['preservation'] = {key: changes[key] for key in ('complete', 'violation_count')}
                    example['preservation']['violations'] = changes['violations'][:2]
                    example['preservation']['truncated'] = changes['violations_truncated'] or changes['violation_count'] > 2
                    if check.get('relation') == 'preserves':
                        verdicts = [preservation_verdict(issue) for issue in changes['violations'][:2]]
                        example['predicate_verdicts'] = [text for text in verdicts if text]
                examples.append(example)
            result['counterexamples'] = examples
            result['counterexamples_omitted'] = len(failed) - len(examples)
            result['observed_field_samples'] = failed_field_samples(receipt.get('runs', {}).get('current', {}), [r['id'] for r in examples])
        from .prose import candidate_review_focus
        _finish_candidate_checks(engine, receipt, result, proposal, replay_pending=replay_pending)
        focus = candidate_review_focus(result)
        if focus:
            return {'status': result['status'], 'review_focus': focus, **result}
        return result
    from .predicate_observations import predicate_evidence
    predicates = predicate_evidence(receipt.get('runs', {}).get('current', {}).get('predicate_trace'), receipt)
    if predicates is not None:
        receipt['predicate_observations'] = predicates
    from .argument_observations import argument_evidence
    arguments = argument_evidence(receipt.get('runs', {}).get('current', {}).get('predicate_trace'), receipt)
    if arguments is not None:
        receipt['argument_observations'] = arguments
    from .check_conflicts import check_conflicts
    conflicts = check_conflicts(receipt, engine.index.tree_sitter)
    if conflicts is not None:
        receipt['check_conflicts'] = conflicts
    receipt['total_latency_ms'] = round((time.monotonic() - started) * 1000)
    receipt_name = ('build-verification.json' if mode == 'command_exit' else
                    REQUIREMENTS_RECEIPT if mode == 'requirements' else RECEIPT)
    path = _storage(engine, receipt_name)
    pending = _storage(engine, f'{receipt_name}.{receipt["run_id"]}.tmp')
    with _RECEIPT_LOCK:
        if mode == 'requirements':
            _retain_preservation_failures(engine, receipt)
        _workspace_comparison_history(engine, receipt)
        pending.write_text(_json(receipt), encoding='utf-8')
        pending.replace(path)
    return _public(receipt)


def _workspace_comparison_history(engine, receipt, *, read_only=False):
    from .comparison_history import binding, retain, summary
    history_file = _storage(engine, 'workspace-comparison-history.json')
    try:
        history = {}
        if history_file.exists():
            if history_file.stat().st_size > 100_000:
                raise ValueError('Workspace comparison history exceeds budget')
            history = json.loads(history_file.read_text(encoding='utf-8'))
            if not isinstance(history, dict) or not isinstance(history.get('batches'), dict):
                raise ValueError('Invalid workspace comparison history')
        else:
            # Migrate the last failed legacy receipt instead of erasing it on upgrade.
            old_path = _storage(engine, RECEIPT)
            if old_path.exists():
                if old_path.stat().st_size > 8_000_000:
                    raise ValueError('Legacy comparison receipt exceeds budget')
                old = json.loads(old_path.read_text(encoding='utf-8'))
                if binding(old) == binding(receipt):
                    history = retain({}, old)
        if not read_only:
            history = retain(history, receipt)
            encoded = _json(history)
            if len(encoded.encode('utf-8')) > 100_000:
                raise ValueError('Workspace comparison history exceeds budget')
            pending = _storage(engine, 'workspace-comparison-history-' + uuid.uuid4().hex + '.tmp')
            pending.write_text(encoded, encoding='utf-8')
            pending.replace(history_file)
        receipt.pop('comparison_history', None)
        if public := summary(history, receipt):
            receipt['comparison_history'] = public
    except (OSError, ValueError, TypeError, KeyError) as exc:
        receipt['comparison_history'] = {'status': 'history_unavailable', 'all_checks_passed': False,
            'task_completion': 'unknown', 'reason': type(exc).__name__,
            'instruction': 'The current batch verdict is retained, but prior comparison coverage is unknown. '
                'Do not claim all checks passed. Recover the recorded history before assessing it.'}


def _refresh_preservation_followup(result: dict) -> None:
    """Distinguish executed failures from evidence that needs a fresh replay."""
    pending = result.get('unresolved_preservation_checks', [])
    if not pending and not result.get('preservation_history_overflow'):
        return
    fresh = result.get('status') in {'passed', 'failed', 'incomplete'}
    for row in pending:
        same_source = (fresh and bool(result.get('source_snapshot_sha256'))
                       and row.get('observed_source_sha256') == result['source_snapshot_sha256'])
        row['observation_scope'] = ('current_execution' if same_source and result.get('run_id')
            and row.get('observed_run_id') == result['run_id'] else 'earlier_execution_same_source'
            if same_source else 'historical_requires_replay')
    current = [row for row in pending if row['observation_scope'] == 'current_execution']
    same_source = [row for row in pending if row['observation_scope'] == 'earlier_execution_same_source']
    selected = (current or same_source or pending)
    observed = bool(current or same_source)
    if current:
        status = 'current_execution_failure'
        instruction = 'The latest execution failed the declared preservation check on this source snapshot. '
    elif same_source:
        status = 'earlier_failure_same_source'
        instruction = ('An earlier execution failed this check on the same source snapshot. '
                       'It was not re-executed by the latest submitted checks. ')
    else:
        status = 'historical_requires_replay'
        instruction = ('The saved failure is historical; current source/runtime validity is not established. '
                       'Replay the saved check unchanged before attributing that failure to current code. ')
    instruction += ('Read the failed field values with the original task clause. A different passing predicate '
        'does not clear this failure. If the declaration follows the clause, repair the implementation and replay '
        'the original check; otherwise explain the exact clause/declaration disagreement as unresolved. '
        'A repeated failure is not a successful repair. These are caller-declared checks, not inferred business rules.')
    action = ({'tool': 'verify_behavior', 'mode': 'requirements', 'replay_check': selected[0]['replay_check'],
               'stage': 'reconcile_then_repair_and_replay' if observed else 'replay_on_current_source',
               'instruction': instruction} if selected else None)
    result['preservation_followup'] = {
        'status': status, 'current_source_verified': False,
        'failure_observed_on_source_snapshot': observed,
        'current_execution_check_ids': [row['check']['id'] for row in current],
        'earlier_same_source_check_ids': [row['check']['id'] for row in same_source],
        'historical_check_ids': [row['check']['id'] for row in pending
                                 if row['observation_scope'] == 'historical_requires_replay'],
        'instruction': instruction,
        'scope': 'Tracked source snapshot and saved execution identity; external dependencies are not fingerprinted. '
                 'At most 8 failed checks retained; preservation_history_overflow reports missing history.',
        'next_action': action,
    }
    batch = result.get('failed_batch_replay', {})
    if action and action['replay_check'] in batch.get('preservation_tokens', []):
        action['replay_check'] = batch['replay_check']
        if observed:
            action['instruction'] = ('Review the recorded failures, repair the code, then replay the complete original '
                                     'batch with this token. Keep every original predicate and snapshot.')
    # Preserve more specific setup-error or missing-check actions.
    previous = result.get('next_action')
    if not previous or previous.get('replay_check'):
        result['next_action'] = action


def _public_predicates(checks):
    predicates = []
    remaining = 8192
    for check in checks:
        predicate = {key: check[key] for key in ('id', 'expression', 'relation', 'requirement_id') if key in check}
        remaining -= len(_json(predicate).encode('utf-8'))
        if remaining < 0:
            break
        predicates.append(predicate)
    return {'checks': predicates, 'omitted': len(checks) - len(predicates)}


def _public(receipt: dict, *, repair_sources=False) -> dict:
    from .task_requirements import task_check_evidence
    receipt = _validated_preservation_receipt(receipt)
    result = {key: value for key, value in receipt.items() if key not in {'source_manifest', 'runs', 'inline_probe', 'inline_spec',
              'check_output_prefix', 'check_inputs', 'check_input_hints', 'pending_preservation_checks', 'task_clause_catalog', 'saved_failed_batch', 'queued_failed_batches'}}
    # File-set verification reuses current-snapshot checks, without a single
    # proposed_edit. Preserve the same bounded execution witnesses on this
    # path instead of discarding why a command was incomplete.
    failures = [
        {'run': label, **{key: run[key] for key in
            ('error', 'exit_code', 'latency_ms', 'stderr_excerpt', 'execution_stage', 'output_guidance', 'source_changes')
            if key in run}}
        for label, run in receipt.get('runs', {}).items() if run.get('error')]
    if failures:
        result['execution_failures'] = failures
    diagnostics = receipt.get('runs', {}).get('current', {}).get('probe_diagnostics')
    if diagnostics is not None:
        result['command_diagnostics'] = diagnostics
    from .node_execution import execution_summary
    if witness := execution_summary(receipt):
        result['node_execution'] = witness
    if batch := receipt.get('saved_failed_batch'):
        result['failed_batch_replay'] = {k: v for k, v in batch.items() if k not in {'arguments', 'observed_passed_ids'}}
        # Older receipts kept the raw trace but did not store samples in the batch.
        if 'observed_field_samples' not in batch and batch.get('observed_run_id') == receipt.get('run_id') and receipt.get('run_id'):
            from .predicate_observations import failed_field_samples
            samples = failed_field_samples(receipt.get('runs', {}).get('current', {}), batch['failed_ids'])
            if samples:
                result['failed_batch_replay']['observed_field_samples'] = samples
        arguments = batch['arguments']
        # Keep the triggering call beside its failed assertions, even after
        # another invocation replaces the most recent check declarations.
        action = arguments.get('action_source') or ''
        setup = arguments.get('probe_source') or ''
        failures = [c for c in arguments['checks'] if c['id'] in batch['failed_ids']]
        setup_limit, action_limit = (4096, 4096) if repair_sources else (1000, 600)
        result['failed_batch_replay']['reproduction'] = {
            **({'setup_source': setup[:setup_limit], 'setup_truncated': len(setup) > setup_limit} if setup else {}),
            'action_source': action[:action_limit], 'action_truncated': len(action) > action_limit,
            'failed_checks': [{**{k: c[k] for k in ('id', 'requirement_id', 'relation') if k in c},
                               'expression': c['expression'][:200], 'expression_truncated': len(c['expression']) > 200}
                              for c in failures[:6]],
            'omitted_failed_checks': max(0, len(failures) - 6),
        }
        result['failed_batch_replay']['scope'] = 'Last observed failures in this batch. Replay all original checks together after repair.'
        if repair_sources:
            # Keep passing predicates beside failures when a client revises a candidate.
            result['failed_batch_replay']['public_predicates'] = _public_predicates(arguments['checks'])
        passed_ids = batch.get('observed_passed_ids')
        if passed_ids is None and batch.get('observed_run_id') and batch['observed_run_id'] == receipt.get('run_id'):
            passed_ids = [row['id'] for row in receipt.get('differences', []) if row.get('matches_requirement') is True]
        if passed_ids:
            result['failed_batch_replay']['passing_controls'] = {
                'ids': passed_ids[:16], 'omitted': max(0, len(passed_ids) - 16),
                'instruction': 'These checks passed in the same saved run. Make a focused edit for the failed checks. '
                    'Replay the entire batch to verify the repair and detect regressions in previously passing behavior.'}
        if queue := receipt.get('queued_failed_batches'):
            result['failed_batch_replay']['additional_batches'] = [
                {k: b[k] for k in ('replay_check', 'failed_ids', 'check_count')} for b in queue]
        if result['status'] == 'passed':
            result.update(status='incomplete', submitted_check_status='passed', reason='original_failed_batch_not_rechecked')
            result['next_action'] = {'tool': 'verify_behavior', 'replay_check': batch['replay_check'],
                'instruction': 'Rerun the saved batch with its original inputs and checks.'}
    task_evidence = task_check_evidence({**receipt, 'status': result['status']})
    if task_evidence is not None:
        result = {'task_check_evidence': task_evidence, **result}
    if receipt.get('predicate_observations', {}).get('changes'):
        result = {'status': receipt['status'], 'predicate_observations': receipt['predicate_observations'], **result}
    if receipt.get('check_conflicts'):
        result = {'status': receipt['status'], 'check_conflicts': receipt['check_conflicts'], **result}
    sensitivity = [{**row, 'module': group['module'], 'export': group['export']}
                   for group in receipt.get('probe_inputs', {}).get('groups', [])
                   for row in group.get('input_sensitivity', [])]
    if sensitivity:
        result = {'status': receipt['status'], 'input_sensitivity': {'items': sensitivity[:8],
            'omitted': max(0, len(sensitivity) - 8) + sum(g.get('input_sensitivity_omitted', 0)
                for g in receipt.get('probe_inputs', {}).get('groups', [])), 'exhaustive': False,
            'receipt_status': receipt['status'], 'scope': 'sampled action-call inputs and lexical source writes; not branch execution'}, **result}
    pending = receipt.get('pending_preservation_checks', [])
    if pending or receipt.get('preservation_history_overflow'):
        result['submitted_check_status'] = receipt['status']
        if receipt['status'] == 'passed':
            result['status'] = 'incomplete'
            result['reason'] = 'unresolved_prior_preservation_checks'
            if task_evidence is not None:
                task_evidence = task_check_evidence({**receipt, 'status': 'incomplete'})
                task_evidence['submitted_check_status'] = 'passed'
                result['task_check_evidence'] = task_evidence
        result['unresolved_preservation_checks'] = [{key: value for key, value in row.items() if key != 'arguments'} for row in pending]
        _refresh_preservation_followup(result)
        result = {'status': result['status'], 'submitted_check_status': receipt['status'],
                  'next_action': result['next_action'], **result}
    if receipt.get('invalid_preservation_checks'):
        result['next_action'] = {
            'tool': 'verify_behavior', 'mode': 'requirements',
            'instruction': 'Fix the invalid preservation target, keeping the original task clause and fixtures. '
                'Select the existing object/array itself with relation=preserves; use equal for a scalar field. '
                'A boolean predicate cannot establish that existing fields were retained. '
                'These invalid checks are not code-failure evidence and must not be replayed unchanged.',
            'invalid_checks': receipt['invalid_preservation_checks'],
        }
    if receipt.get('required_preservation_relations') or receipt.get('preservation_contract_overflow'):
        sources = receipt.get('requirement_sources', {})
        outcomes = {row['id']: row for row in receipt.get('differences', [])}
        quoted = {source['claim_id'] for source in sources.values()}
        observed = {(sources[check['id']]['claim_id'], check.get('relation'))
                    for check in receipt.get('requirement_checks', []) if check['id'] in sources
                    and check['id'] in outcomes and not outcomes[check['id']].get('error')}
        clauses = {row['claim_id']: row for row in receipt.get('task_clause_catalog', [])}
        missing = [{**row, 'requirement_source': clauses.get(row['claim_id'])}
                   for row in receipt.get('required_preservation_relations', [])
                   if row['claim_id'] in quoted and (row['claim_id'], row['relation']) not in observed]
        if missing or receipt.get('preservation_contract_overflow'):
            result['omitted_preservation_checks'] = missing[:8]
            result['omitted_preservation_check_count'] = len(missing)
            if result['status'] == 'passed':
                result.update(status='incomplete', submitted_check_status='passed',
                              reason='previously_declared_preservation_check_omitted')
                if task_evidence is not None:
                    result['task_check_evidence'] = task_check_evidence({**receipt, 'status': 'incomplete'})
                result['next_action'] = {
                    'tool': 'verify_behavior', 'mode': 'requirements',
                    'instruction': 'These same exact task clauses were previously checked with automatic preservation '
                        'relations. This invocation quotes them but omits those check kinds. Keep the current cases and '
                        'include applicable existing-state snapshots alongside required-change/absent-state predicates. '
                        'Choose targets from this setup; earlier expressions are not automatically applied to new inputs. '
                        'If preservation is conditional, include the relevant cases or explain why the prior declaration '
                        'does not apply. Predicate passes alone do not resolve this omission. '
                        'This tracks check kinds, not semantic equivalence, full coverage or a code-failure verdict.',
                    'missing_checks': missing[:8],
                }
    result['source_files_checked'] = len(receipt.get('source_manifest', {}))
    result['runs'] = {label: {key: value for key, value in row.items() if key not in {'observations', 'input_trace', 'predicate_trace'}}
                      for label, row in receipt.get('runs', {}).items()}
    differences = receipt.get('differences', [])
    unresolved = [row['id'] for row in differences if not row.get('matches_declared_change')]
    result['unresolved_observation_ids'] = unresolved[:16]
    result['unresolved_observation_count'] = len(unresolved)
    result['unresolved_observation_ids_truncated'] = len(unresolved) > 16
    if 'requirement_checks' in receipt:
        checks = sorted(receipt['requirement_checks'], key=lambda row: row['id'] not in unresolved)
        result['requirement_checks'] = [{**row, 'expression': row['expression'][:240],
            'expression_truncated': len(row['expression']) > 240,
            'expression_sha256': _hash(row['expression'].encode())} for row in checks[:16]]
        result['requirement_check_count'] = len(checks)
        result['requirement_checks_truncated'] = len(checks) > 16
        result['check_scope'] = 'caller-declared predicates; execution does not prove that all task clauses are represented'
        errors = [{'id': row['id'], **row['current']} for row in differences
                  if isinstance(row.get('current'), dict) and 'check_error' in row['current']]
        if errors:
            result['check_errors'] = errors[:16]
            before_errors = [row for row in errors if row.get('phase') == 'before_action']
            if before_errors:
                result['next_action'] = {
                    'tool': 'verify_behavior', 'mode': 'requirements',
                    'reason': 'preservation_snapshot_unavailable_before_action',
                    'check_ids': [row['id'] for row in before_errors],
                    'retain_check_ids': [row['id'] for row in receipt['requirement_checks']],
                    'instruction': 'The preservation target could not be captured BEFORE action_source. '
                        'Initialize the selected object and its required existing fields in probe_source; '
                        'keep the real production mutation in action_source. Use JSON-compatible fixture values. '
                        'Retain the whole check set, original task clauses and expected behavior when correcting the setup. '
                        'Do not delete failed checks or move the mutation into setup to obtain a pass. '
                        'This is a probe setup/capture error, not a production bug or a failed preservation comparison. '
                        'For creation from an absent value, use a separate output predicate instead of snapshotting an absent object.',
                }
            if receipt.get('check_input_hints'):
                result['check_input_hints'] = receipt['check_input_hints']
            result['next'] = ('Correct the named expression/setup errors and rerun the same task requirements. '
                'Expressions use variables actually declared in probe_source/action_source; examples do not create a variable named value, and printed JSON does not create stdout. '
                'Use relation only to preserve a JSON projection around action_source; omit relation for boolean predicates. '
                'A check error is not a passed requirement.')
    # Spend the response budget on actual violations before declared/passing changes.
    differences = sorted(differences, key=lambda row: bool(row.get('matches_declared_change')))
    result['difference_count'] = len(differences)
    result['differences'] = [
        {key: _bounded_value(value) if key in {'baseline', 'current', 'required_current'} else value
         for key, value in row.items()} for row in differences[:16]
    ]
    result['differences_truncated'] = len(differences) > 16
    declared = receipt.get('expected_changes', {})
    result['expected_changes'] = {
        name: {label: _bounded_value(value) for label, value in pair.items()}
        for name, pair in list(declared.items())[:16]
    }
    result['expected_change_count'] = len(declared)
    result['expected_changes_truncated'] = len(declared) > 16
    targets = receipt.get('expected_current', {})
    result['expected_current'] = {name: _bounded_value(value) for name, value in list(targets.items())[:16]}
    result['expected_current_count'] = len(targets)
    result['expected_current_truncated'] = len(targets) > 16
    relations = receipt.get('expected_relations', {})
    result['expected_relations'] = dict(list(relations.items())[:16])
    result['expected_relation_count'] = len(relations)
    result['expected_relations_truncated'] = len(relations) > 16
    if 'expectation_mismatches' in receipt:
        result['expectation_mismatches'] = [{**item, 'required_current': _bounded_value(item['required_current'])}
                                           for item in receipt['expectation_mismatches'][:16]]
    if review := _comparison_review(receipt):
        result['comparison_review'] = review
    from .verification_plan import execution_verification_plan
    if receipt.get('status') == 'passed' and receipt.get('check_inputs') and receipt.get('requirement_checks'):
        result['passing_batch_replay'] = {'tool': 'preview_repair',
            'replay_check': _hash(_json(_batch_arguments(receipt)).encode()),
            'check_count': len(receipt['requirement_checks']),
            'instruction': 'Replay these passing controls on proposed edits before accepting them.'}
    if not result.get('next_action') and _failed_predicates(receipt):
        result['next_action'] = {'tool': 'verify_behavior', 'replay_check': _hash(_json(_batch_arguments(receipt)).encode()),
            'instruction': 'Compare the failed assertions with the task. After editing, pass only replay_check to '
                'rerun the original inputs and all checks. This token refers to the latest requirements execution.'}
    feedback = execution_verification_plan(result)
    if feedback is not None:
        result['verification_plan'] = feedback
    if result.get('comparison_history'):
        result = {'status': result['status'], 'comparison_history': result['comparison_history'], **result}
    return result


def _bounded_value(value: Any) -> Any:
    encoded = _json(value).encode('utf-8')
    if len(encoded) <= 600:
        return value
    return {'value_omitted': True, 'bytes': len(encoded), 'sha256': _hash(encoded),
            'excerpt': encoded[:300].decode('utf-8', errors='replace')}


def verification_status(engine, *, mode: str = 'compare_head', source_witnesses=None, repair_sources=False) -> dict:
    from .task_requirements import task_check_evidence
    if not isinstance(mode, str) or mode not in {'compare_head', 'requirements'}:
        raise ValueError('mode must be compare_head or requirements')
    path = _storage(engine, REQUIREMENTS_RECEIPT if mode == 'requirements' else RECEIPT)
    if not path.exists():
        return {'status': 'not_run', 'mode': mode,
                'scope': 'declared_requirements_only' if mode == 'requirements' else 'declared_observations_only', 'exhaustive': False,
                'next': ('Call verify_behavior(mode="requirements") with checks derived from the task. '
                         'For preservation, set up an existing value, call production code in action_source, '
                         'and check the original scalar with equal or existing object with preserves.'
                         if mode == 'requirements' else
                         'Call verify_behavior with identical HEAD/current probe code, or use the local verify-contract CLI.')}
    if path.stat().st_size > 8_000_000:
        raise ValueError('Verification receipt exceeds size budget')
    receipt = json.loads(path.read_text(encoding='utf-8'))
    with _RECEIPT_LOCK:
        _workspace_comparison_history(engine, receipt, read_only=True)
    result = _public(receipt, repair_sources=repair_sources)
    binding = 'probe_or_spec'
    try:
        workspace = engine.workspace
        if receipt.get('invocation') == 'mcp_inline':
            inputs_fresh = (_hash(_json(receipt['inline_spec']).encode()) == receipt['spec_sha256']
                            and _hash(receipt['inline_probe'].encode()) == receipt['probe_sha256'])
        else:
            _, spec = workspace.require_readable(receipt['spec_path'])
            _, probe = workspace.require_readable(receipt['probe_path'])
            inputs_fresh = (_hash(spec.read_bytes()) == receipt['spec_sha256']
                            and _hash(probe.read_bytes()) == receipt['probe_sha256'])
        def version_matches():
            if not receipt.get('generated_version'):
                return True
            from .test_verification import _version_input
            version = _version_input(workspace, receipt['baseline_commit'])
            return bool(version and receipt['generated_version'] == {
                'path': version[0], 'sha256': _hash(version[1])})

        # Stop at the first differing binding. Report only its name, never
        # environment contents. Cheap identity checks precede the source scan.
        checks = (
            ('workspace', lambda: receipt['workspace'] == str(workspace.root)),
            ('head', lambda: _git(workspace, 'rev-parse', 'HEAD').decode().strip() == receipt['baseline_commit']),
            ('task', lambda: receipt.get('task_binding') == (engine.task_requirements.binding() if engine.task_requirements else None)),
            ('probe_or_spec', lambda: inputs_fresh),
            ('environment', lambda: not receipt.get('environment_sha256') or receipt['environment_sha256'] == _history_environment_hash()),
            ('generated_version', version_matches),
            ('source', lambda: _snapshot(workspace) == receipt['source_manifest']),
            ('executable', lambda: _hash(Path(receipt['command'][0]).read_bytes()) == receipt['executable_sha256']),
        )
        for binding, matches in checks:
            if not matches():
                fresh = False
                break
        else:
            fresh = True
    except (OSError, ValueError, KeyError, PolicyError, subprocess.SubprocessError):
        fresh = False
    if not fresh:
        result['recorded_status'] = result['status']
        result['status'] = 'stale'
        result.pop('verification_plan', None)
        result['reason'] = 'source_probe_spec_or_executable_changed'
        result['first_unverified_binding'] = binding
        for row in result.get('comparison_history', {}).get('items', []):
            row['observation_scope'] = 'historical_requires_recheck'
        if 'task_check_evidence' in result:
            result['task_check_evidence'] = task_check_evidence({**receipt, 'status': 'stale'})
        if 'probe_inputs' in result:
            result['probe_inputs']['receipt_status'] = 'stale'
        if 'input_sensitivity' in result:
            result['input_sensitivity']['receipt_status'] = 'stale'
        if 'argument_observations' in result:
            result['argument_observations']['receipt_status'] = 'stale'
        if 'input_history' in result:
            result['input_history']['receipt_status'] = 'stale'
        _refresh_preservation_followup(result)
        # The environment check precedes the source check. Even when every
        # snapshot passed, a sibling predicate may have left a replayable batch.
        batch = result.get('failed_batch_replay')
        if binding == 'environment' and batch and not result.get('unresolved_preservation_checks'):
            result['next_action'] = {'tool': 'verify_behavior', 'mode': 'requirements',
                'stage': 'replay_on_current_source', 'replay_check': batch['replay_check'],
                'instruction': 'Replay the original batch unchanged in the current runtime. Its failures are historical.'}
    result['record_origin'] = 'local_execution_receipt; local files are trusted, not cryptographically attested'
    if source_witnesses is not None:
        manifest = receipt.get('source_manifest', {})
        result['source_witnesses_match'] = fresh and bool(source_witnesses) and all(
            digest and manifest.get(path) == digest for path, digest in source_witnesses)
        batch = receipt.get('saved_failed_batch') or {}
        if (result['source_witnesses_match'] and result['status'] == 'failed' and receipt.get('run_id')
                and batch.get('observed_run_id') == receipt['run_id']):
            from .predicate_observations import same_fixture_controls
            result['same_fixture_controls'] = same_fixture_controls(receipt, batch)
    return result

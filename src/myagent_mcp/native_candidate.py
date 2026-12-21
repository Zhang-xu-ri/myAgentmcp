"""Read native edits from a host-owned work copy, verify against original facts."""
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path
import subprocess


def prepare_workspace(engine, destination):
    from .contract_verification import _snapshot, _git
    from myagent.workspace import Workspace
    destination = Path(destination).resolve()
    destination.mkdir()
    dependency_parent = (engine.database.parent if engine.database.parent in destination.parents
                         else destination.parent)
    manifest = _snapshot(engine.workspace, destination, node_dependency_parent=dependency_parent)
    # Independent Git metadata: client commands cannot change the original index.
    for args in (['init', '-q'], ['add', '-f', '--all'],
                 ['-c', 'user.name=myagent', '-c', 'user.email=local@example.invalid',
                  '-c', 'commit.gpgsign=false', 'commit', '-qm', 'Repair starting snapshot']):
        subprocess.run(['git', '-C', str(destination), *args], check=True,
                       capture_output=True, timeout=30)
    scratch = Workspace(destination, engine.workspace.protected_patterns)
    if _snapshot(scratch) != manifest or _snapshot(engine.workspace) != manifest:
        raise ValueError('Source changed while preparing native repair workspace')
    return {'path': str(destination), 'head': _git(scratch, 'rev-parse', 'HEAD').decode().strip()}


def read_candidate(engine, binding, target):
    return read_candidates(engine, binding, [target])[target]


def read_candidates(engine, binding, targets):
    """Capture one bounded file set; reject writes outside that exact set."""
    from .contract_verification import _snapshot, _git
    from myagent.workspace import Workspace
    from .engine import DEFAULT_PROTECTED
    if (not isinstance(targets, (list, tuple)) or not 1 <= len(targets) <= 8
            or any(not isinstance(path, str) or not path for path in targets)
            or len(set(targets)) != len(targets)):
        raise ValueError('Native repair needs 1 to 8 distinct source paths')
    root = Path(binding['path'])
    if not root.is_dir() or root.resolve() != root:
        raise ValueError('Native repair workspace expired or moved')
    scratch = Workspace(root, DEFAULT_PROTECTED)
    if _git(scratch, 'rev-parse', 'HEAD').decode().strip() != binding['head']:
        raise ValueError('Native repair workspace history changed')
    original, current = _snapshot(engine.workspace), _snapshot(scratch)
    differences = {p for p in original.keys() | current.keys() if original.get(p) != current.get(p)}
    if differences - set(targets):
        raise ValueError('Native repair changed files outside target: ' + ', '.join(sorted(differences - set(targets))[:5]))
    candidates = {}
    for target in targets:
        relative, file = scratch.require_readable(target)
        if relative != target:
            raise ValueError('Native repair requires canonical source paths')
        with file.open('rb') as stream:
            candidate = stream.read(1024 * 1024 + 1)
        if len(candidate) > 1024 * 1024 or sha256(candidate).hexdigest() != current.get(target):
            raise ValueError('Native candidate changed during capture or exceeds 1 MiB')
        candidates[target] = candidate
    # The first file must still describe the same capture after reading the last.
    if _snapshot(scratch) != current or _snapshot(engine.workspace) != original:
        raise ValueError('Native source changed during file-set capture')
    return candidates


def candidate_edits(source, candidate, path):
    from .contract_verification import _validate_edits, _edited_bytes
    before, after = source.decode('utf8'), candidate.decode('utf8')
    old, new = before.splitlines(keepends=True), after.splitlines(keepends=True)
    groups = list(SequenceMatcher(None, old, new).get_grouped_opcodes(3))
    edits = [{'before': ''.join(old[g[0][1]:g[-1][2]]),
              'after': ''.join(new[g[0][3]:g[-1][4]])} for g in groups]
    if not edits or len(edits) > 32 or any(not e['before'] or before.count(e['before']) != 1 for e in edits):
        edits = [{'before': before, 'after': after}]
    _validate_edits(path, edits)
    if _edited_bytes(source, edits) != candidate:
        raise ValueError('Native candidate cannot be represented exactly within existing edit/line-ending limits')
    return edits

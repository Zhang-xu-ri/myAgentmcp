from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path
from typing import Mapping

from myagent.errors import ConfigError


def materialize_pinned_worktree(
    *,
    git: str,
    repository: Path,
    base_ref: str,
    destination: Path,
    env: Mapping[str, str],
    timeout: int = 120,
) -> str:
    """Fetch only the pinned commit and its ancestors into a private checkout.

    Linked worktrees and ordinary clones expose post-baseline Git objects to
    the tested agent. A private fetch keeps the source repository untouched and
    prevents future fix commits from becoming visible in the benchmark copy.
    """

    destination = destination.resolve()
    repository = repository.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir()
    initialized = _run_git(git, destination, ("init", "-q"), env, timeout)
    if initialized.returncode != 0:
        _remove_disposable(destination)
        detail = initialized.stderr.strip() or "git init failed"
        raise ConfigError(f"Unable to initialize isolated benchmark checkout: {detail}")
    fetched = _run_git(
        git,
        destination,
        (
            "-c", "protocol.file.allow=always", "fetch", "--no-tags",
            "--no-write-fetch-head", "--no-auto-gc", "--no-recurse-submodules",
            repository.as_uri(), base_ref,
        ),
        env,
        timeout,
    )
    if fetched.returncode != 0:
        _remove_disposable(destination)
        detail = fetched.stderr.strip() or "git fetch failed"
        raise ConfigError(f"Unable to fetch isolated benchmark baseline: {detail}")
    checkout = _run_git(
        git,
        destination,
        ("checkout", "--detach", base_ref),
        env,
        timeout,
    )
    if checkout.returncode != 0:
        _remove_disposable(destination)
        detail = checkout.stderr.strip() or "git checkout failed"
        raise ConfigError(f"Unable to select pinned benchmark commit: {detail}")
    resolved = _run_git(git, destination, ("rev-parse", "HEAD"), env, timeout)
    resolved_sha = resolved.stdout.decode("utf-8", errors="replace").strip().lower()
    if resolved.returncode != 0 or resolved_sha != base_ref.lower():
        _remove_disposable(destination)
        raise ConfigError("Isolated benchmark checkout did not resolve to the pinned base commit")
    return "git-isolated-fetch"


def cleanup_pinned_worktree(
    *,
    git: str | None,
    repository: Path,
    destination: Path,
    method: str | None,
    env: Mapping[str, str],
    timeout: int = 120,
) -> None:
    """Remove a checkout created by :func:`materialize_pinned_worktree`."""

    _remove_disposable(destination)


def _run_git(
    git: str,
    cwd: Path,
    arguments: tuple[str, ...],
    env: Mapping[str, str],
    timeout: int,
) -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run(
            [git, "-C", str(cwd), *arguments],
            cwd=cwd,
            env=dict(env),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return subprocess.CompletedProcess(
            [git, "-C", str(cwd), *arguments],
            1,
            b"",
            str(exc).encode("utf-8", errors="replace"),
        )


def _remove_disposable(path: Path) -> None:
    if path.exists() or path.is_symlink():
        def _clear_readonly(func, target, _exc_info):
            try:
                os.chmod(target, stat.S_IWRITE | stat.S_IREAD)
                func(target)
            except OSError:
                pass

        shutil.rmtree(path, onerror=_clear_readonly)

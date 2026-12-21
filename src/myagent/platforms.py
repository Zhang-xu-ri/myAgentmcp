from __future__ import annotations

import locale
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from myagent.config import AgentConfig
from myagent.processes import resolve_executable, sanitized_environment


PYTHON_UNAVAILABLE_MESSAGE = (
    "Python is unavailable for configured {python} verification commands; set runtime.python "
    "to a Python executable or add python/python3 to PATH (Windows also supports the py launcher)"
)


@dataclass(frozen=True)
class ExecutableInfo:
    path: str | None
    version: str | None


@dataclass(frozen=True)
class PlatformInfo:
    system: str
    release: str
    machine: str
    cpu_count: int
    preferred_encoding: str
    python: ExecutableInfo
    node: ExecutableInfo
    git: ExecutableInfo
    ripgrep: ExecutableInfo
    powershell: ExecutableInfo
    wsl: ExecutableInfo

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def probe_platform(
    configured_python: str | None = None,
    *,
    excluded_root: str | Path | None = None,
) -> PlatformInfo:
    exclusions = (excluded_root,) if excluded_root is not None else ()
    python_command = resolve_python_command(configured_python, excluded_root=excluded_root)
    shell_path = resolve_executable("pwsh", excluded_roots=exclusions) or resolve_executable(
        "powershell", excluded_roots=exclusions
    )
    return PlatformInfo(
        system=platform.system(),
        release=platform.release(),
        machine=platform.machine(),
        cpu_count=os.cpu_count() or 1,
        preferred_encoding=locale.getpreferredencoding(False),
        python=(
            _probe(python_command[0], *python_command[1:], "--version")
            if python_command
            else ExecutableInfo(None, None)
        ),
        node=_probe(resolve_executable("node", excluded_roots=exclusions), "--version"),
        git=_probe(resolve_executable("git", excluded_roots=exclusions), "--version"),
        ripgrep=_probe(resolve_executable("rg", excluded_roots=exclusions), "--version"),
        powershell=(
            _probe(shell_path, "--version")
            if shell_path and Path(shell_path).name.lower() == "pwsh.exe"
            else _probe(shell_path, "-NoProfile", "-Command", "$PSVersionTable.PSVersion.ToString()")
        ),
        wsl=_probe(resolve_executable("wsl", excluded_roots=exclusions), "--version"),
    )


def assess_platform(info: PlatformInfo, config: AgentConfig, is_git: bool) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    notes: list[str] = []

    python_version = _version_tuple(info.python.version)
    python_required = any(
        command.program == "{python}" for command in config.verification_commands
    )
    if not info.python.path or not python_version:
        if python_required:
            errors.append(PYTHON_UNAVAILABLE_MESSAGE)
        else:
            notes.append(
                "External Python is unavailable; the agent core is unaffected, but {python} "
                "verification commands require runtime.python"
            )
    if not info.git.path:
        errors.append("Git is unavailable")
    if config.safety.require_git and not is_git:
        errors.append("Project is not a Git worktree")
    if not info.ripgrep.path:
        warnings.append("ripgrep is unavailable; search will use the slower literal Python fallback")
    if info.cpu_count <= 4:
        notes.append("Low-core CPU detected; keep max_workers<=2 and index_workers=1")
    node_version = _version_tuple(info.node.version)
    if node_version and node_version < (18, 0):
        notes.append("Node.js is older than 18; the agent core is unaffected, but modern target projects may fail verification")
    if info.preferred_encoding.lower().replace("-", "") not in {"utf8", "utf8sig"}:
        notes.append(
            f"Non-UTF-8 console encoding detected ({info.preferred_encoding}); configured fallbacks will be used"
        )
    if config.models.model == "configure-me":
        warnings.append("Model name is not configured; run 'myagent configure'")
    if not config.models.base_url:
        errors.append("Model endpoint is empty")
    if config.runtime.max_workers > max(2, info.cpu_count):
        warnings.append("runtime.max_workers exceeds the detected CPU count")

    storage_parent = config.storage_path
    while not storage_parent.exists() and storage_parent != storage_parent.parent:
        storage_parent = storage_parent.parent
    try:
        free_bytes = shutil.disk_usage(storage_parent).free
    except OSError:
        free_bytes = None
    if free_bytes is not None and free_bytes < 2 * 1024**3:
        warnings.append("Storage volume has less than 2 GiB free")

    return {
        "ready": not errors,
        "errors": errors,
        "warnings": warnings,
        "notes": notes,
        "storage_path": str(config.storage_path),
        "storage_free_bytes": free_bytes,
    }


def resolve_python_command(
    configured_python: str | None = None,
    *,
    excluded_root: str | Path | None = None,
) -> tuple[str, ...] | None:
    """Resolve a Python command without mistaking a frozen agent for Python."""
    if configured_python:
        if _is_frozen_executable(configured_python):
            return None
        if Path(configured_python).is_absolute() or any(
            separator in configured_python for separator in ("/", "\\")
        ):
            return (configured_python,)
        found = resolve_executable(
            configured_python,
            excluded_roots=((excluded_root,) if excluded_root is not None else ()),
        )
        return (found,) if found else None

    for name in ("python", "python3"):
        found = resolve_executable(
            name,
            excluded_roots=((excluded_root,) if excluded_root is not None else ()),
        )
        if found and not _is_frozen_executable(found):
            return (found,)

    # A console-script launcher may be executed by a valid interpreter that is
    # deliberately not on PATH (common for embedded/Anaconda installations).
    # Prefer that interpreter over a present-but-unconfigured Windows py.exe.
    if not getattr(sys, "frozen", False) and sys.executable:
        return (sys.executable,)

    if os.name == "nt":
        for candidate in _conventional_windows_python_paths():
            if candidate.is_file() and not _is_frozen_executable(str(candidate)):
                return (str(candidate),)
        launcher = resolve_executable(
            "py",
            excluded_roots=((excluded_root,) if excluded_root is not None else ()),
        )
        if launcher and not _is_frozen_executable(launcher):
            return (launcher, "-3")

    return None


def _conventional_windows_python_paths() -> tuple[Path, ...]:
    """Return bounded, non-recursive Python locations used on managed PCs."""

    candidates: list[Path] = []
    configured = os.environ.get("MYAGENT_CONDA_PYTHON")
    if configured:
        candidates.append(Path(configured))
    for variable, directory in (
        ("LOCALAPPDATA", "anaconda3"),
        ("LOCALAPPDATA", "miniconda3"),
        ("ProgramData", "anaconda3"),
        ("ProgramData", "miniconda3"),
    ):
        parent = os.environ.get(variable)
        if parent:
            candidates.append(Path(parent) / directory / "python.exe")
    candidates.append(Path(r"C:\tan\Anaconda3\python.exe"))
    return tuple(candidates)


def _is_frozen_executable(candidate: str) -> bool:
    if not _is_pyinstaller_bundle() or not sys.executable:
        return False
    try:
        return os.path.normcase(os.path.abspath(candidate)) == os.path.normcase(
            os.path.abspath(sys.executable)
        )
    except (OSError, ValueError):
        return candidate == sys.executable


def _is_pyinstaller_bundle() -> bool:
    # Windows console-script launchers may set sys.frozen too. _MEIPASS is the
    # PyInstaller extraction/bundle marker used by the standalone distribution.
    return bool(getattr(sys, "frozen", False) and getattr(sys, "_MEIPASS", None))


def _probe(path: str | None, *version_args: str) -> ExecutableInfo:
    if not path:
        return ExecutableInfo(None, None)
    try:
        completed = subprocess.run(
            [path, *version_args],
            cwd=Path(path).resolve().parent,
            env=sanitized_environment(
                overrides={"PYTHONNOUSERSITE": "1", "PYTHONSAFEPATH": "1"}
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=5,
            check=False,
        )
        version = _decode(completed.stdout).splitlines()[0] if completed.stdout else None
    except (OSError, subprocess.SubprocessError):
        version = None
    return ExecutableInfo(path, version)


def _decode(value: bytes) -> str:
    if value.startswith((b"\xff\xfe", b"\xfe\xff")) or (
        value and value.count(b"\x00") > len(value) // 4
    ):
        try:
            return value.decode("utf-16") if value.startswith((b"\xff\xfe", b"\xfe\xff")) else value.decode("utf-16-le")
        except UnicodeDecodeError:
            pass
    for encoding in ("utf-8", locale.getpreferredencoding(False), "gb18030"):
        try:
            return value.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    return value.decode("utf-8", errors="replace")


def _version_tuple(value: str | None) -> tuple[int, int] | None:
    if not value:
        return None
    match = re.search(r"(\d+)\.(\d+)", value)
    return (int(match.group(1)), int(match.group(2))) if match else None

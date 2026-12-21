from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from pathlib import Path


SENSITIVE_ENV_NAMES = frozenset(
    {
        "ANTHROPIC_API_KEY",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SECURITY_TOKEN",
        "AWS_SESSION_TOKEN",
        "AWS_WEB_IDENTITY_TOKEN_FILE",
        "AZURE_CLIENT_SECRET",
        "AZURE_FEDERATED_TOKEN_FILE",
        "AZURE_OPENAI_API_KEY",
        "COHERE_API_KEY",
        "DEEPSEEK_API_KEY",
        "GEMINI_API_KEY",
        "GH_ENTERPRISE_TOKEN",
        "GH_TOKEN",
        "GITHUB_ENTERPRISE_TOKEN",
        "GITHUB_TOKEN",
        "GOOGLE_API_KEY",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "GROQ_API_KEY",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "MISTRAL_API_KEY",
        "NPM_TOKEN",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "PYPI_API_TOKEN",
        "TOGETHER_API_KEY",
        "XAI_API_KEY",
    }
)

INTERNAL_PROCESS_ENV_NAMES = frozenset(
    {
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_CONFIG",
        "GIT_CONFIG_COUNT",
        "GIT_CONFIG_GLOBAL",
        "GIT_CONFIG_NOSYSTEM",
        "GIT_CONFIG_PARAMETERS",
        "GIT_CONFIG_SYSTEM",
        "GIT_DIR",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_WORK_TREE",
        "NODE_OPTIONS",
        "NODE_PATH",
        "PYTHONHOME",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "RIPGREP_CONFIG_PATH",
    }
)


def sanitized_environment(
    extra_names: Iterable[str] = (),
    *,
    extra_prefixes: Iterable[str] = (),
    strip_sensitive: bool = True,
    strip_internal_controls: bool = True,
    environ: Mapping[str, str] | None = None,
    overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    source = os.environ if environ is None else environ
    blocked = {
        name.casefold()
        for name in (
            *(SENSITIVE_ENV_NAMES if strip_sensitive else ()),
            *(INTERNAL_PROCESS_ENV_NAMES if strip_internal_controls else ()),
            *extra_names,
        )
        if name
    }
    prefixes = tuple(prefix.casefold() for prefix in extra_prefixes if prefix)
    result = {
        name: value
        for name, value in source.items()
        if name.casefold() not in blocked
        and not any(name.casefold().startswith(prefix) for prefix in prefixes)
    }
    result.update(overrides or {})
    return result


def resolve_executable(
    program: str,
    *,
    excluded_roots: Iterable[str | Path] = (),
    environ: Mapping[str, str] | None = None,
) -> str | None:
    """Resolve a PATH executable without searching the current directory."""

    value = program.strip()
    if not value or "\x00" in value:
        return None
    source = os.environ if environ is None else environ
    exclusions = tuple(Path(root).resolve(strict=False) for root in excluded_roots)
    direct = Path(value)
    if direct.is_absolute():
        return _usable_executable(direct, exclusions)
    if "/" in value or "\\" in value:
        return None

    if os.name == "nt":
        path_separator = ";"
        extensions = tuple(
            item.lower()
            for item in source.get("PATHEXT", ".COM;.EXE;.BAT;.CMD").split(";")
            if item
        )
        suffixes = ("",) if direct.suffix.lower() in extensions else extensions
    else:
        path_separator = ":"
        suffixes = ("",)

    for raw_directory in source.get("PATH", "").split(path_separator):
        raw_directory = raw_directory.strip().strip('"')
        if not raw_directory:
            continue
        directory = Path(raw_directory).expanduser()
        for suffix in suffixes:
            resolved = _usable_executable(directory / f"{value}{suffix}", exclusions)
            if resolved is not None:
                return resolved
    return None


def _usable_executable(candidate: Path, exclusions: tuple[Path, ...]) -> str | None:
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    if not resolved.is_file():
        return None
    if os.name != "nt" and not os.access(resolved, os.X_OK):
        return None
    if any(_is_within(resolved, root) for root in exclusions):
        return None
    return str(resolved)


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False

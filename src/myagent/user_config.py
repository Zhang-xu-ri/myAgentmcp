from __future__ import annotations

import copy
import errno
import hashlib
import json
import os
import shutil
import tempfile
import time
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Mapping

from myagent.config import AgentConfig, ModelConfig
from myagent.errors import ConfigError


USER_CONFIG_FILENAME = "config.toml"
_MODEL_KEYS = {item.name for item in fields(ModelConfig)}


@dataclass(frozen=True)
class UserModelConfig:
    """Optional user-level model values.

    ``None`` means that the user did not configure the field. API key material is
    deliberately absent; providers resolve it from ``api_key_env`` at runtime.
    """

    provider: str | None = None
    base_url: str | None = None
    model: str | None = None
    fast_model: str | None = None
    bounded_model: str | None = None
    deep_model: str | None = None
    review_model: str | None = None
    review_provider: str | None = None
    review_base_url: str | None = None
    review_api_key_env: str | None = None
    api_key_env: str | None = None
    ca_bundle: str | None = None
    timeout_seconds: int | None = None

    def as_dict(self) -> dict[str, str | int]:
        return {
            item.name: value
            for item in fields(self)
            if (value := getattr(self, item.name)) is not None
        }


@dataclass(frozen=True)
class UserConfig:
    models: UserModelConfig = UserModelConfig()


def user_config_directory(
    *,
    environ: Mapping[str, str] | None = None,
    platform: str | None = None,
    home: str | Path | None = None,
) -> Path:
    """Return the platform-specific MyAgent user configuration directory."""

    env = os.environ if environ is None else environ
    platform_name = os.name if platform is None else platform
    home_path = Path.home() if home is None else Path(home)
    # A managed workstation may make both roaming and local application data
    # unavailable.  An explicit override gives installations with a writable
    # company data drive a stable location and must never silently fall back to
    # a temporary directory when it is invalid.
    state_override = env.get("MYAGENT_STATE_DIR", "").strip()
    if state_override:
        override = Path(os.path.expandvars(state_override)).expanduser()
        if not override.is_absolute():
            override = Path.cwd() / override
        override = override.resolve()
        if not _is_writable_directory(override):
            raise ConfigError(
                "MYAGENT_STATE_DIR is not writable: "
                f"{override}. Choose a writable directory and set it in CMD, "
                "for example: set \\\"MYAGENT_STATE_DIR=D:\\MyAgentState\\\""
            )
        return override
    if platform_name == "nt":
        appdata = env.get("APPDATA", "").strip()
        base = Path(appdata) if appdata else home_path / "AppData" / "Roaming"
        standard = base / "MyAgent"
        # Managed Windows workstations can expose APPDATA but deny writes to it.
        # Keep the normal location when it is usable, otherwise share the same
        # local fallback used by the CMD installer. Explicit arguments remain
        # deterministic for callers that are inspecting a hypothetical layout.
        if environ is None and platform is None and home is None:
            if _is_writable_directory(standard):
                return standard
            local_app_data = env.get("LOCALAPPDATA", "").strip()
            if local_app_data:
                fallback = Path(local_app_data) / "MyAgent"
                if _is_writable_directory(fallback):
                    return fallback
            temporary_fallback = Path(tempfile.gettempdir()) / "MyAgent"
            if _is_writable_directory(temporary_fallback):
                return temporary_fallback
        return standard

    xdg_config_home = env.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg_config_home) if xdg_config_home else home_path / ".config"
    return base / "myagent"


def _is_writable_directory(path: Path) -> bool:
    """Probe directory creation without leaving a file behind.

    Avoid ``tempfile.mkstemp`` here. Some managed Windows installations use an
    embedded Python runtime whose temporary-name generator can block while
    probing a denied roaming profile. Direct exclusive creation fails quickly
    with the actual permission error and keeps this startup check bounded.
    """

    probe: Path | None = None
    try:
        path.mkdir(parents=True, exist_ok=True)
        stem = f".myagent-write-probe-{os.getpid()}-{time.monotonic_ns()}"
        for attempt in range(4):
            candidate = path / f"{stem}-{attempt}"
            try:
                descriptor = os.open(
                    str(candidate),
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                )
            except FileExistsError:
                continue
            try:
                os.write(descriptor, b"probe")
            finally:
                os.close(descriptor)
            probe = candidate
            return True
        return False
    except OSError:
        return False
    finally:
        if probe is not None:
            try:
                probe.unlink(missing_ok=True)
            except OSError:
                pass


def user_config_path(
    *,
    environ: Mapping[str, str] | None = None,
    platform: str | None = None,
    home: str | Path | None = None,
) -> Path:
    return user_config_directory(environ=environ, platform=platform, home=home) / USER_CONFIG_FILENAME


def load_user_config(path: str | Path | None = None) -> UserConfig:
    """Load user settings, returning an empty configuration when no file exists."""

    config_path = user_config_path() if path is None else Path(path)
    if not config_path.exists():
        return UserConfig()
    try:
        with config_path.open("rb") as handle:
            raw = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Cannot load user configuration {config_path}: {exc}") from exc

    models_raw = raw.get("models", {})
    if not isinstance(models_raw, dict):
        raise ConfigError("User configuration [models] must be a table")
    unknown = set(models_raw) - _MODEL_KEYS
    if "api_key" in unknown:
        raise ConfigError(
            "User configuration must not contain models.api_key; set models.api_key_env instead"
        )
    if unknown:
        names = ", ".join(sorted(str(name) for name in unknown))
        raise ConfigError(f"Unsupported user model setting(s): {names}")

    return UserConfig(
        models=UserModelConfig(
            provider=_optional_nonempty_string(models_raw, "provider"),
            base_url=_optional_nonempty_string(models_raw, "base_url", strip_trailing_slash=True),
            model=_optional_nonempty_string(models_raw, "model"),
            fast_model=_optional_nonempty_string(models_raw, "fast_model"),
            bounded_model=_optional_nonempty_string(models_raw, "bounded_model"),
            deep_model=_optional_nonempty_string(models_raw, "deep_model"),
            review_model=_optional_nonempty_string(models_raw, "review_model"),
            review_provider=_optional_nonempty_string(models_raw, "review_provider"),
            review_base_url=_optional_nonempty_string(
                models_raw, "review_base_url", strip_trailing_slash=True
            ),
            review_api_key_env=_optional_nonempty_string(
                models_raw, "review_api_key_env"
            ),
            api_key_env=_optional_nonempty_string(models_raw, "api_key_env"),
            ca_bundle=_optional_nonempty_string(models_raw, "ca_bundle"),
            timeout_seconds=_optional_positive_int(models_raw, "timeout_seconds"),
        )
    )


def write_user_config(config: UserConfig, path: str | Path | None = None) -> Path:
    """Atomically persist non-secret user model settings as TOML."""

    config_path = user_config_path() if path is None else Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# MyAgent user-level model configuration.",
        "# API keys are read from the environment named by api_key_env or review_api_key_env.",
        "# timeout_seconds bounds total request/response time and idle socket reads.",
        "[models]",
    ]
    for item in fields(UserModelConfig):
        value = getattr(config.models, item.name)
        if value is None:
            continue
        if item.name == "timeout_seconds":
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ConfigError("models.timeout_seconds must be a positive integer")
            serialized = str(value)
        else:
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(f"models.{item.name} must be a non-empty string")
            serialized = json.dumps(value.strip(), ensure_ascii=False)
        lines.append(f"{item.name} = {serialized}")
    content = "\n".join(lines) + "\n"

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="\n",
            dir=config_path.parent,
            prefix=f".{config_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            handle.write(content)
            temporary_path = Path(handle.name)
        _replace_user_config(temporary_path, config_path)
    except OSError as exc:
        raise ConfigError(f"Cannot write user configuration {config_path}: {exc}") from exc
    finally:
        if temporary_path is not None and temporary_path.exists():
            try:
                temporary_path.unlink()
            except OSError:
                pass
    return config_path


def _replace_user_config(temporary_path: Path, config_path: Path) -> None:
    """Commit a staged config across managed Windows storage providers."""

    try:
        os.replace(temporary_path, config_path)
        return
    except OSError as exc:
        if not _is_cross_device_error(exc):
            raise

    # Some redirected profile directories reject rename even when both paths
    # share a parent. Preserve the old config because the copy fallback is not
    # atomic and can otherwise leave a partial file after an I/O failure.
    if config_path.is_symlink():
        raise OSError(f"Refusing cross-device fallback for symbolic link: {config_path}")
    if config_path.exists() and not config_path.is_file():
        raise OSError(f"User configuration target is not a regular file: {config_path}")

    backup_path: Path | None = None
    try:
        if config_path.exists():
            with tempfile.NamedTemporaryFile(
                "wb",
                dir=config_path.parent,
                prefix=f".{config_path.name}.backup-",
                suffix=".tmp",
                delete=False,
            ) as handle:
                backup_path = Path(handle.name)
            shutil.copyfile(config_path, backup_path)
        try:
            shutil.copyfile(temporary_path, config_path)
        except Exception:
            if backup_path is not None and backup_path.exists():
                shutil.copyfile(backup_path, config_path)
            elif config_path.exists() and not config_path.is_symlink():
                config_path.unlink()
            raise
    finally:
        if backup_path is not None:
            backup_path.unlink(missing_ok=True)


def _is_cross_device_error(error: OSError) -> bool:
    return getattr(error, "winerror", None) == 17 or error.errno == errno.EXDEV


def merge_user_models(
    project_config: Mapping[str, Any],
    user_models: UserModelConfig,
) -> dict[str, Any]:
    """Apply only user-owned model settings to a project configuration.

    Repository files are untrusted input and cannot select a provider, endpoint,
    credential environment variable, model, CA bundle, or request timeout.
    """

    merged = copy.deepcopy(dict(project_config))
    user_values = user_models.as_dict()
    merged.pop("models", None)
    if user_values:
        merged["models"] = copy.deepcopy(user_values)
    return merged


def load_effective_config(
    project_root: str | Path,
    *,
    user_config: UserConfig | None = None,
    user_config_file: str | Path | None = None,
    include_project_config: bool = True,
    include_project_index_config: bool = False,
) -> AgentConfig:
    """Load defaults, optional user models, and optional project overrides.

    ``include_project_index_config`` is a narrow read-only escape hatch for
    commands such as ``understand``.  It allows task-index sizing and priority
    settings from an untrusted repository without enabling any other project
    policy (model endpoints, verification commands, storage, or protection
    rules).  A fully trusted project configuration still takes the normal
    ``include_project_config`` path.
    """

    if user_config is not None and user_config_file is not None:
        raise ConfigError("Pass either user_config or user_config_file, not both")
    root = Path(project_root).resolve()
    if user_config is None:
        selected_path = user_config_path() if user_config_file is None else Path(user_config_file)
        selected_user_config = load_user_config(selected_path)
    else:
        selected_user_config = user_config
    project_path = root / ".agent.toml"
    project_raw: dict[str, Any] = {}
    project_digest: str | None = None
    if include_project_config and project_path.exists():
        try:
            content = project_path.read_bytes()
            project_raw = tomllib.loads(content.decode("utf-8"))
            project_digest = hashlib.sha256(content).hexdigest()
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
            raise ConfigError(f"Cannot load {project_path}: {exc}") from exc
    elif include_project_index_config and project_path.exists():
        try:
            content = project_path.read_bytes()
            parsed = tomllib.loads(content.decode("utf-8"))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
            raise ConfigError(f"Cannot load {project_path}: {exc}") from exc
        index_raw = parsed.get("index", {})
        if not isinstance(index_raw, dict):
            raise ConfigError(f"{project_path} [index] must be a table")
        # Do not carry the project digest for a partial, untrusted load.  The
        # resulting config is intentionally not eligible for trust-sensitive
        # operations; it only supplies bounded read-only index policy.
        project_raw = {"index": copy.deepcopy(index_raw)}
    merged = merge_user_models(project_raw, selected_user_config.models)
    return AgentConfig.from_dict(
        root,
        merged,
        project_config_sha256=project_digest,
    )


def _optional_nonempty_string(
    raw: Mapping[str, Any], key: str, *, strip_trailing_slash: bool = False
) -> str | None:
    if key not in raw:
        return None
    value = raw[key]
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"models.{key} must be a non-empty string")
    result = value.strip()
    if strip_trailing_slash:
        result = result.rstrip("/")
        if not result:
            raise ConfigError(f"models.{key} must be a non-empty URL")
    return result


def _optional_positive_int(raw: Mapping[str, Any], key: str) -> int | None:
    if key not in raw:
        return None
    value = raw[key]
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"models.{key} must be a positive integer")
    return value

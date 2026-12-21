from __future__ import annotations

import hashlib
import os
import stat
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from myagent.errors import ConfigError


DEFAULT_PROTECTED_PATHS = (
    ".git",
    ".git/**",
    ".agent",
    ".agent/**",
    ".agent.toml",
    "AGENTS.md",
    "logs",
    "logs/**",
    "data",
    "data/**",
    ".env",
    ".env.*",
    "*.env",
    "*.env.*",
)

# Verification runs execute the target project's complete test command.  The
# embedded Cinema 4D Python used on managed Windows workstations is routinely
# slower than a standalone CPython install, so a five-minute default can mark
# a successful suite as a timeout.  Projects can still override this per
# command or through runtime.command_timeout_seconds.
DEFAULT_COMMAND_TIMEOUT_SECONDS = 900

DEFAULT_MODEL_BASE_URLS = {
    "openai-compatible": "http://127.0.0.1:8000/v1",
    "anthropic": "https://api.anthropic.com",
    "openai-responses": "https://api.openai.com/v1",
}
DEFAULT_MODEL_API_KEY_ENVS = {
    "openai-compatible": "MYAGENT_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai-responses": "OPENAI_API_KEY",
}


DEFAULT_CONFIG = """[runtime]
shell = "auto"
max_workers = 2
index_workers = 1
command_timeout_seconds = 900
encoding_fallbacks = ["utf-8", "gb18030"]
max_tool_output_chars = 60000
max_context_chars = 240000
# Discovery keeps a smaller rolling context so repeated repository probes do
# not consume the provider's entire prompt window. EDIT retains max_context_chars.
discovery_context_chars = 128000
# Recheck investigation coverage before the model's first plan.
discovery_checkpoint_interval = 4
# Bound model-issued read-only calls during discovery.  When this budget is
# reached, the runtime disables tools for a synthesis turn; unresolved duties
# remain blocking and must be investigated explicitly on a later run.
discovery_tool_call_limit = 64
# Keep source reading from consuming the whole discovery window. Controller
# scheduled pages are separately audited and do not use this model-read quota.
discovery_read_file_limit = 32
# Bound provider output during ordinary discovery turns. This includes hidden
# reasoning tokens reported by compatible gateways, so it prevents one call
# from consuming the whole wall-clock budget.
discovery_output_tokens = 12000
# Candidate-plan synthesis gets a slightly larger bound while remaining finite.
discovery_synthesis_output_tokens = 16000

[safety]
max_changed_files = 8
max_changed_lines = 300
max_retries = 3
permit_ttl_seconds = 900
require_git = true

[protected]
paths = [".git", ".git/**", ".agent", ".agent/**", ".agent.toml", "AGENTS.md", "logs", "logs/**", "data", "data/**", ".env", ".env.*", "*.env", "*.env.*"]

[verification]
allow_temporary_tests = false
commands = []

[review]
enabled = true
model = ""
max_context_chars = 60000
require_independent_tool_query = true
require_distinct_model = false

[index]
enabled = true
max_file_bytes = 1000000
# Optional task-start budget. Omit (or set to 0) to keep the compatibility
# behavior of a complete refresh before the first model call.
initial_max_files = 0
initial_priority_path_limit = 32

[understanding]
strict_task_analysis = true
require_independent_critic = true

[release]
enabled = false

[storage]
directory = ".agent"
"""


@dataclass(frozen=True)
class RuntimeConfig:
    shell: str = "auto"
    python: str | None = None
    max_workers: int = 2
    index_workers: int = 1
    command_timeout_seconds: int = DEFAULT_COMMAND_TIMEOUT_SECONDS
    encoding_fallbacks: tuple[str, ...] = ("utf-8", "gb18030")
    max_tool_output_chars: int = 60_000
    max_context_chars: int = 240_000
    discovery_context_chars: int = 128_000
    discovery_checkpoint_interval: int = 4
    discovery_tool_call_limit: int = 64
    discovery_read_file_limit: int = 32
    discovery_output_tokens: int = 12_000
    discovery_synthesis_output_tokens: int = 16_000


@dataclass(frozen=True)
class ModelConfig:
    provider: str = "openai-compatible"
    base_url: str = "http://127.0.0.1:8000/v1"
    model: str = "configure-me"
    fast_model: str | None = None
    bounded_model: str | None = None
    deep_model: str | None = None
    review_model: str | None = None
    review_provider: str | None = None
    review_base_url: str | None = None
    review_api_key_env: str | None = None
    api_key_env: str = "MYAGENT_API_KEY"
    ca_bundle: str | None = None
    timeout_seconds: int = 120

    @property
    def api_key(self) -> str | None:
        return os.environ.get(self.api_key_env)


@dataclass(frozen=True)
class SafetyConfig:
    max_changed_files: int = 8
    max_changed_lines: int = 300
    max_retries: int = 3
    permit_ttl_seconds: int = 900
    require_git: bool = True


@dataclass(frozen=True)
class VerificationCommand:
    name: str
    program: str
    args: tuple[str, ...] = ()
    timeout_seconds: int | None = None


@dataclass(frozen=True)
class ReviewConfig:
    enabled: bool = True
    model: str | None = None
    max_context_chars: int = 60_000
    require_independent_tool_query: bool = True
    require_distinct_model: bool = False


@dataclass(frozen=True)
class ReleaseConfig:
    """Opt-in fail-closed policy for release-quality runs."""

    enabled: bool = False


@dataclass(frozen=True)
class IndexConfig:
    enabled: bool = True
    max_file_bytes: int = 1_000_000
    # ``None`` preserves the pre-budget behavior. When set, runtime initial
    # indexing selects task-priority files first and records incomplete
    # coverage instead of presenting a partial graph as complete.
    initial_max_files: int | None = None
    initial_priority_path_limit: int = 32


@dataclass(frozen=True)
class AgentConfig:
    project_root: Path
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    protected_paths: tuple[str, ...] = DEFAULT_PROTECTED_PATHS
    verification_commands: tuple[VerificationCommand, ...] = ()
    verification_allow_temporary_tests: bool = False
    review: ReviewConfig = field(default_factory=ReviewConfig)
    release: ReleaseConfig = field(default_factory=ReleaseConfig)
    index: IndexConfig = field(default_factory=IndexConfig)
    strict_task_analysis: bool = True
    require_independent_critic: bool = True
    storage_directory: Path = Path(".agent")
    project_config_sha256: str | None = None

    @property
    def storage_path(self) -> Path:
        return self.project_root / self.storage_directory

    @classmethod
    def load(cls, project_root: str | Path) -> "AgentConfig":
        root = Path(project_root).resolve()
        path = root / ".agent.toml"
        if not path.exists():
            raise ConfigError(f"Missing configuration: {path}")
        try:
            content = path.read_bytes()
            raw = tomllib.loads(content.decode("utf-8"))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
            raise ConfigError(f"Cannot load {path}: {exc}") from exc
        raw.pop("models", None)
        return cls.from_dict(
            root,
            raw,
            project_config_sha256=hashlib.sha256(content).hexdigest(),
        )

    @classmethod
    def from_dict(
        cls,
        root: Path,
        raw: dict[str, Any],
        *,
        project_config_sha256: str | None = None,
    ) -> "AgentConfig":
        runtime_raw = raw.get("runtime", {})
        model_raw = raw.get("models", {})
        safety_raw = raw.get("safety", {})
        protected_raw = raw.get("protected", {})
        verification_raw = raw.get("verification", {})
        review_raw = raw.get("review", {})
        index_raw = raw.get("index", {})
        understanding_raw = raw.get("understanding", {})
        release_raw = raw.get("release", {})
        storage_raw = raw.get("storage", {})

        runtime = RuntimeConfig(
            shell=str(runtime_raw.get("shell", "auto")),
            python=_optional_string(runtime_raw.get("python")),
            max_workers=_positive_int(runtime_raw.get("max_workers", 2), "runtime.max_workers"),
            index_workers=_positive_int(runtime_raw.get("index_workers", 1), "runtime.index_workers"),
            command_timeout_seconds=_positive_int(
                runtime_raw.get("command_timeout_seconds", DEFAULT_COMMAND_TIMEOUT_SECONDS),
                "runtime.command_timeout_seconds",
            ),
            encoding_fallbacks=tuple(runtime_raw.get("encoding_fallbacks", ["utf-8", "gb18030"])),
            max_tool_output_chars=_positive_int(
                runtime_raw.get("max_tool_output_chars", 60_000),
                "runtime.max_tool_output_chars",
            ),
            max_context_chars=_positive_int(
                runtime_raw.get("max_context_chars", 240_000),
                "runtime.max_context_chars",
            ),
            discovery_context_chars=_positive_int(
                runtime_raw.get("discovery_context_chars", 128_000),
                "runtime.discovery_context_chars",
            ),
            discovery_checkpoint_interval=_positive_int(
                runtime_raw.get("discovery_checkpoint_interval", 4),
                "runtime.discovery_checkpoint_interval",
            ),
            discovery_tool_call_limit=_positive_int(
                runtime_raw.get("discovery_tool_call_limit", 64),
                "runtime.discovery_tool_call_limit",
            ),
            discovery_read_file_limit=_positive_int(
                runtime_raw.get("discovery_read_file_limit", 32),
                "runtime.discovery_read_file_limit",
            ),
            discovery_output_tokens=_positive_int(
                runtime_raw.get("discovery_output_tokens", 12_000),
                "runtime.discovery_output_tokens",
            ),
            discovery_synthesis_output_tokens=_positive_int(
                runtime_raw.get("discovery_synthesis_output_tokens", 16_000),
                "runtime.discovery_synthesis_output_tokens",
            ),
        )
        provider_name = str(model_raw.get("provider", "openai-compatible"))
        models = ModelConfig(
            provider=provider_name,
            base_url=str(
                model_raw.get(
                    "base_url",
                    DEFAULT_MODEL_BASE_URLS.get(
                        provider_name, DEFAULT_MODEL_BASE_URLS["openai-compatible"]
                    ),
                )
            ).rstrip("/"),
            model=str(model_raw.get("model", "configure-me")),
            fast_model=_optional_string(model_raw.get("fast_model")),
            bounded_model=_optional_string(model_raw.get("bounded_model")),
            deep_model=_optional_string(model_raw.get("deep_model")),
            review_model=_optional_string(model_raw.get("review_model")),
            review_provider=_optional_string(model_raw.get("review_provider")),
            review_base_url=_optional_string(model_raw.get("review_base_url")),
            review_api_key_env=_optional_string(model_raw.get("review_api_key_env")),
            api_key_env=str(
                model_raw.get(
                    "api_key_env",
                    DEFAULT_MODEL_API_KEY_ENVS.get(
                        provider_name, DEFAULT_MODEL_API_KEY_ENVS["openai-compatible"]
                    ),
                )
            ),
            ca_bundle=_optional_string(model_raw.get("ca_bundle")),
            timeout_seconds=_positive_int(model_raw.get("timeout_seconds", 120), "models.timeout_seconds"),
        )
        safety = SafetyConfig(
            max_changed_files=_positive_int(
                safety_raw.get("max_changed_files", 8), "safety.max_changed_files"
            ),
            max_changed_lines=_positive_int(
                safety_raw.get("max_changed_lines", 300), "safety.max_changed_lines"
            ),
            max_retries=_positive_int(safety_raw.get("max_retries", 3), "safety.max_retries"),
            permit_ttl_seconds=_positive_int(
                safety_raw.get("permit_ttl_seconds", 900), "safety.permit_ttl_seconds"
            ),
            require_git=bool(safety_raw.get("require_git", True)),
        )
        review = ReviewConfig(
            enabled=bool(review_raw.get("enabled", True)),
            model=_optional_string(review_raw.get("model")),
            max_context_chars=_positive_int(
                review_raw.get("max_context_chars", 60_000), "review.max_context_chars"
            ),
            require_independent_tool_query=bool(
                review_raw.get("require_independent_tool_query", True)
            ),
            require_distinct_model=bool(
                review_raw.get("require_distinct_model", False)
            ),
        )
        release = ReleaseConfig(enabled=bool(release_raw.get("enabled", False)))
        if release.enabled:
            # A release profile is deliberately opinionated: it cannot silently
            # fall back to deterministic-only review, an unverified artifact,
            # or the executor model reviewing its own release-quality result.
            review = ReviewConfig(
                enabled=True,
                model=review.model,
                max_context_chars=review.max_context_chars,
                require_independent_tool_query=True,
                require_distinct_model=True,
            )
        initial_max_files_raw = index_raw.get("initial_max_files", 0)
        if initial_max_files_raw in (None, 0, "0"):
            initial_max_files: int | None = None
        else:
            initial_max_files = _positive_int(
                initial_max_files_raw, "index.initial_max_files"
            )
        index_config = IndexConfig(
            enabled=bool(index_raw.get("enabled", True)),
            max_file_bytes=_positive_int(
                index_raw.get("max_file_bytes", 1_000_000), "index.max_file_bytes"
            ),
            initial_max_files=initial_max_files,
            initial_priority_path_limit=_positive_int(
                index_raw.get("initial_priority_path_limit", 32),
                "index.initial_priority_path_limit",
            ),
        )

        commands: list[VerificationCommand] = []
        for command_index, item in enumerate(verification_raw.get("commands", [])):
            if not isinstance(item, dict):
                raise ConfigError(f"verification.commands[{command_index}] must be an inline table")
            program = str(item.get("program", "")).strip()
            if not program:
                raise ConfigError(f"verification.commands[{command_index}].program is required")
            commands.append(
                VerificationCommand(
                    name=str(item.get("name", program)),
                    program=program,
                    args=tuple(str(arg) for arg in item.get("args", [])),
                    timeout_seconds=(
                        _positive_int(
                            item["timeout_seconds"],
                            f"verification.commands[{command_index}].timeout_seconds",
                        )
                        if "timeout_seconds" in item
                        else None
                    ),
                )
            )

        storage_directory = _repository_storage_directory(
            root, storage_raw.get("directory", ".agent")
        )
        configured_protected = protected_raw.get("paths", ())
        if not isinstance(configured_protected, (list, tuple)) or any(
            not isinstance(item, str) or not item.strip() for item in configured_protected
        ):
            raise ConfigError("protected.paths must be an array of non-empty strings")
        storage_pattern = storage_directory.as_posix()
        protected_paths = tuple(
            dict.fromkeys(
                (
                    *DEFAULT_PROTECTED_PATHS,
                    *(item.strip().replace("\\", "/") for item in configured_protected),
                    storage_pattern,
                    f"{storage_pattern}/**",
                )
            )
        )

        return cls(
            project_root=root,
            runtime=runtime,
            models=models,
            safety=safety,
            protected_paths=protected_paths,
            verification_commands=tuple(commands),
            verification_allow_temporary_tests=bool(
                verification_raw.get("allow_temporary_tests", False)
            ),
            review=review,
            release=release,
            index=index_config,
            strict_task_analysis=(
                release.enabled
                or bool(understanding_raw.get("strict_task_analysis", True))
            ),
            require_independent_critic=(
                release.enabled
                or bool(understanding_raw.get("require_independent_critic", True))
            ),
            storage_directory=storage_directory,
            project_config_sha256=project_config_sha256,
        )


def write_default_config(project_root: str | Path) -> Path:
    root = Path(project_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / ".agent.toml"
    _reject_unsafe_config_target(root / ".gitignore")
    if os.path.lexists(path):
        raise ConfigError(f"Configuration already exists: {path}")
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(DEFAULT_CONFIG)
    except OSError as exc:
        raise ConfigError(f"Cannot create configuration {path}: {exc}") from exc
    _ensure_agent_ignored(root)
    return path


def _positive_int(value: Any, name: str) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name} must be an integer") from exc
    if result <= 0:
        raise ConfigError(f"{name} must be positive")
    return result


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    result = str(value).strip()
    return result or None


def _repository_storage_directory(root: Path, value: Any) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError("storage.directory must be a non-empty path")
    candidate = Path(value.strip())
    resolved = candidate.resolve(strict=False) if candidate.is_absolute() else (root / candidate).resolve(strict=False)
    try:
        relative = resolved.relative_to(root)
    except ValueError as exc:
        raise ConfigError("storage.directory must stay inside the project root") from exc
    if relative == Path("."):
        raise ConfigError("storage.directory must be a subdirectory of the project root")
    return Path(relative.as_posix())


def _ensure_agent_ignored(root: Path) -> None:
    path = root / ".gitignore"
    metadata = _reject_unsafe_config_target(path)
    try:
        existing = path.read_text(encoding="utf-8") if path.exists() else ""
    except UnicodeDecodeError:
        return
    except OSError as exc:
        raise ConfigError(f"Cannot read {path}: {exc}") from exc
    normalized = {line.strip() for line in existing.splitlines()}
    if normalized & {".agent", ".agent/", "/.agent/"}:
        return
    separator = "" if not existing or existing.endswith(("\n", "\r")) else "\n"
    content = existing + separator + ".agent/\n"
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="\n",
            dir=root,
            prefix=".gitignore.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            handle.write(content)
            temporary_path = Path(handle.name)
        if metadata is not None:
            temporary_path.chmod(stat.S_IMODE(metadata.st_mode))
        _reject_unsafe_config_target(path)
        os.replace(temporary_path, path)
        temporary_path = None
    except OSError as exc:
        raise ConfigError(f"Cannot update {path}: {exc}") from exc
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except OSError:
                pass


def _reject_unsafe_config_target(path: Path) -> os.stat_result | None:
    try:
        metadata = os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ConfigError(f"Cannot inspect {path}: {exc}") from exc
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    attributes = int(getattr(metadata, "st_file_attributes", 0))
    if stat.S_ISLNK(metadata.st_mode) or attributes & reparse_flag:
        raise ConfigError(f"Refusing to update linked configuration path: {path}")
    if stat.S_ISREG(metadata.st_mode) and metadata.st_nlink > 1:
        raise ConfigError(f"Refusing to update hard-linked configuration path: {path}")
    if not stat.S_ISREG(metadata.st_mode):
        raise ConfigError(f"Configuration path is not a regular file: {path}")
    return metadata

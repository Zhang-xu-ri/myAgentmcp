from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path

from myagent.config import ModelConfig
from myagent.errors import ConfigError, ProviderError
from myagent.models import (
    provider_for_config,
    normalize_model_base_url,
    resolve_ca_bundle_path,
    reviewer_config_for,
)
from myagent.user_config import (
    UserConfig,
    UserModelConfig,
    load_user_config,
    user_config_path,
    write_user_config,
)


SUPPORTED_PROVIDERS = ("openai-compatible", "anthropic", "openai-responses")
DEFAULT_PROVIDER_BASE_URLS = {
    "openai-compatible": ModelConfig().base_url,
    "anthropic": "https://api.anthropic.com",
    "openai-responses": "https://api.openai.com/v1",
}
DEFAULT_PROVIDER_API_KEY_ENVS = {
    "openai-compatible": "MYAGENT_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai-responses": "OPENAI_API_KEY",
}
_ENVIRONMENT_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def configure_user_model(
    *,
    provider: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    fast_model: str | None = None,
    bounded_model: str | None = None,
    deep_model: str | None = None,
    review_model: str | None = None,
    review_provider: str | None = None,
    review_base_url: str | None = None,
    review_api_key_env: str | None = None,
    api_key_env: str | None = None,
    ca_bundle: str | None = None,
    timeout_seconds: int | None = None,
    interactive: bool = True,
    test_connection: bool = True,
    config_file: str | Path | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    connection_tester: Callable[[ModelConfig], str] | None = None,
) -> Path:
    """Create or update the user-level model profile.

    API key material is never requested or written. The profile stores only the
    name of the environment variable that the provider should read.
    """

    path = user_config_path() if config_file is None else Path(config_file)
    existing = load_user_config(path).models
    defaults = ModelConfig()

    values: dict[str, str | int | None] = {
        "provider": provider if provider is not None else existing.provider,
        "base_url": base_url if base_url is not None else existing.base_url,
        "model": model if model is not None else existing.model,
        "fast_model": fast_model if fast_model is not None else existing.fast_model,
        "bounded_model": (
            bounded_model if bounded_model is not None else existing.bounded_model
        ),
        "deep_model": deep_model if deep_model is not None else existing.deep_model,
        "review_model": review_model if review_model is not None else existing.review_model,
        "review_provider": (
            review_provider if review_provider is not None else existing.review_provider
        ),
        "review_base_url": (
            review_base_url if review_base_url is not None else existing.review_base_url
        ),
        "review_api_key_env": (
            review_api_key_env
            if review_api_key_env is not None
            else existing.review_api_key_env
        ),
        "api_key_env": api_key_env if api_key_env is not None else existing.api_key_env,
        "ca_bundle": ca_bundle if ca_bundle is not None else existing.ca_bundle,
        "timeout_seconds": (
            timeout_seconds if timeout_seconds is not None else existing.timeout_seconds
        ),
    }

    # A provider switch must not silently retain the previous provider's
    # endpoint.  For example, changing an existing local OpenAI-compatible
    # profile to Anthropic without passing ``--base-url`` should select
    # ``https://api.anthropic.com`` rather than posting Messages requests to
    # the old local gateway.  An explicitly supplied base URL always wins.
    previous_provider = str(existing.provider or defaults.provider).strip()
    selected_provider = str(values["provider"] or defaults.provider).strip()
    provider_changed = provider is not None and selected_provider != previous_provider
    if provider_changed and base_url is None:
        values["base_url"] = _default_base_url(selected_provider)
    if provider_changed and api_key_env is None:
        values["api_key_env"] = _default_api_key_env(selected_provider)
    previous_review_provider = str(existing.review_provider or previous_provider).strip()
    selected_review_provider = str(values["review_provider"] or selected_provider).strip()
    review_provider_changed = (
        review_provider is not None
        and selected_review_provider != previous_review_provider
    )
    if review_provider_changed and review_base_url is None:
        values["review_base_url"] = _default_base_url(selected_review_provider)
    if review_provider_changed and review_api_key_env is None:
        values["review_api_key_env"] = _default_api_key_env(
            selected_review_provider
        )

    if interactive:
        output_fn("MyAgent model setup")
        values["provider"] = _ask(
            "Provider", str(values["provider"] or defaults.provider), input_fn
        )
        interactive_provider = str(values["provider"]).strip()
        provider_default_url = _default_base_url(interactive_provider)
        if interactive_provider != previous_provider:
            values["base_url"] = provider_default_url
            if api_key_env is None:
                values["api_key_env"] = _default_api_key_env(interactive_provider)
        values["base_url"] = _ask(
            "API base URL", str(values["base_url"] or provider_default_url), input_fn
        )
        values["model"] = _ask(
            "Model name",
            None if values["model"] in {None, defaults.model} else str(values["model"]),
            input_fn,
        )
        values["api_key_env"] = _ask(
            "API key environment variable",
            str(values["api_key_env"] or _default_api_key_env(interactive_provider)),
            input_fn,
        )
        values["ca_bundle"] = _ask(
            "CA bundle path (optional)",
            str(values["ca_bundle"]) if values["ca_bundle"] else None,
            input_fn,
            required=False,
        ) or None
        timeout_value = _ask(
            "Request timeout in seconds",
            str(values["timeout_seconds"] or defaults.timeout_seconds),
            input_fn,
        )
        try:
            values["timeout_seconds"] = int(timeout_value)
        except ValueError as exc:
            raise ConfigError("models.timeout_seconds must be a positive integer") from exc

    selected = _validated_model_config(values)
    saved = write_user_config(
        UserConfig(
            UserModelConfig(
                provider=selected.provider,
                base_url=selected.base_url,
                model=selected.model,
                fast_model=selected.fast_model,
                bounded_model=selected.bounded_model,
                deep_model=selected.deep_model,
                review_model=selected.review_model,
                review_provider=selected.review_provider,
                review_base_url=selected.review_base_url,
                review_api_key_env=selected.review_api_key_env,
                api_key_env=selected.api_key_env,
                ca_bundle=selected.ca_bundle,
                timeout_seconds=selected.timeout_seconds,
            )
        ),
        path,
    )
    output_fn(f"Saved model configuration to {saved}")

    if not os.environ.get(selected.api_key_env):
        output_fn(
            f"Note: {selected.api_key_env} is not set in this terminal. "
            "Endpoints that require authentication will reject requests."
        )
    if test_connection:
        tester = connection_tester or test_model_connection
        try:
            detail = tester(selected)
        except ProviderError as exc:
            raise ConfigError(
                f"Configuration was saved, but the model connection test failed: {exc}"
            ) from exc
        output_fn(f"Model connection succeeded: {detail}")
        if (
            selected.review_provider
            or selected.review_base_url
            or selected.review_api_key_env
            or selected.review_model
        ):
            reviewer = reviewer_config_for(selected)
            try:
                review_detail = tester(reviewer)
            except ProviderError as exc:
                raise ConfigError(
                    "Executor connection succeeded, but reviewer connection test "
                    f"failed: {exc}"
                ) from exc
            output_fn(f"Reviewer model connection succeeded: {review_detail}")
    return saved


def configuration_status(config_file: str | Path | None = None) -> dict[str, object]:
    path = user_config_path() if config_file is None else Path(config_file)
    user = load_user_config(path).models
    key_name = user.api_key_env or _default_api_key_env(
        user.provider or ModelConfig().provider
    )
    effective_review_provider = (
        user.review_provider or user.provider or ModelConfig().provider
    )
    executor_provider = user.provider or ModelConfig().provider
    effective_review_base_url = user.review_base_url or (
        user.base_url
        if effective_review_provider == executor_provider and user.base_url
        else _default_base_url(effective_review_provider)
    )
    effective_review_api_key_env = user.review_api_key_env or (
        user.api_key_env
        if effective_review_provider == executor_provider and user.api_key_env
        else _default_api_key_env(effective_review_provider)
    )
    return {
        "path": str(path),
        "exists": path.exists(),
        "provider": user.provider,
        "base_url": user.base_url,
        "model": user.model,
        "fast_model": user.fast_model,
        "bounded_model": user.bounded_model,
        "deep_model": user.deep_model,
        "review_model": user.review_model,
        "review_provider": user.review_provider,
        "review_base_url": user.review_base_url,
        "review_api_key_env": user.review_api_key_env,
        "effective_review_provider": effective_review_provider,
        "effective_review_base_url": effective_review_base_url,
        "effective_review_model": user.review_model or user.model,
        "effective_review_api_key_env": effective_review_api_key_env,
        "review_api_key_available": bool(
            os.environ.get(effective_review_api_key_env)
        ),
        "api_key_env": key_name,
        "api_key_available": bool(os.environ.get(key_name)),
        "ca_bundle": user.ca_bundle,
        "timeout_seconds": user.timeout_seconds,
    }


def is_model_configured(config: ModelConfig) -> bool:
    return bool(config.base_url.strip()) and config.model.strip() not in {"", "configure-me"}


def test_model_connection(config: ModelConfig) -> str:
    if config.provider not in SUPPORTED_PROVIDERS:
        raise ProviderError(f"Unsupported model provider: {config.provider}")
    response = provider_for_config(config).complete(
        [
            {"role": "system", "content": "This is a connection test."},
            {"role": "user", "content": "Reply with OK."},
        ],
        [],
    )
    return f"{config.model} returned a valid response ({len(response.content)} characters)"


def _ask(
    label: str,
    default: str | None,
    input_fn: Callable[[str], str],
    *,
    required: bool = True,
) -> str:
    suffix = f" [{default}]" if default is not None else ""
    value = input_fn(f"{label}{suffix}: ").strip()
    result = value or default or ""
    if required and not result:
        raise ConfigError(f"{label} is required")
    return result


def _validated_model_config(values: dict[str, str | int | None]) -> ModelConfig:
    provider = str(values["provider"] or ModelConfig().provider).strip()
    if provider not in SUPPORTED_PROVIDERS:
        raise ConfigError(
            f"Unsupported provider {provider!r}; supported: {', '.join(SUPPORTED_PROVIDERS)}"
        )

    try:
        provider_default_url = _default_base_url(provider)
        base_url = normalize_model_base_url(
            str(values["base_url"] or provider_default_url)
        )
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc

    model = str(values["model"] or "").strip()
    if not model or model == "configure-me":
        raise ConfigError("Model name is required")

    key_name = str(values["api_key_env"] or _default_api_key_env(provider)).strip()
    if not _ENVIRONMENT_NAME.fullmatch(key_name):
        raise ConfigError("models.api_key_env must be a portable environment variable name")

    raw_timeout = values["timeout_seconds"] or ModelConfig().timeout_seconds
    if isinstance(raw_timeout, bool):
        raise ConfigError("models.timeout_seconds must be a positive integer")
    try:
        timeout = int(raw_timeout)
    except (TypeError, ValueError) as exc:
        raise ConfigError("models.timeout_seconds must be a positive integer") from exc
    if timeout <= 0:
        raise ConfigError("models.timeout_seconds must be a positive integer")

    try:
        ca_bundle_value = resolve_ca_bundle_path(
            str(values["ca_bundle"]) if values["ca_bundle"] else None
        )
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    return ModelConfig(
        provider=provider,
        base_url=base_url,
        model=model,
        fast_model=_optional_model_name(values, "fast_model"),
        bounded_model=_optional_model_name(values, "bounded_model"),
        deep_model=_optional_model_name(values, "deep_model"),
        review_model=_optional_model_name(values, "review_model"),
        review_provider=_optional_provider(values),
        review_base_url=_optional_review_base_url(values, provider),
        review_api_key_env=_optional_review_api_key_env(values, provider),
        api_key_env=key_name,
        ca_bundle=ca_bundle_value,
        timeout_seconds=timeout,
    )


def _default_base_url(provider: str) -> str:
    try:
        return DEFAULT_PROVIDER_BASE_URLS[provider]
    except KeyError as exc:
        raise ConfigError(
            f"Unsupported provider {provider!r}; supported: {', '.join(SUPPORTED_PROVIDERS)}"
        ) from exc


def _default_api_key_env(provider: str) -> str:
    try:
        return DEFAULT_PROVIDER_API_KEY_ENVS[provider]
    except KeyError as exc:
        raise ConfigError(
            f"Unsupported provider {provider!r}; supported: {', '.join(SUPPORTED_PROVIDERS)}"
        ) from exc


def _optional_model_name(
    values: dict[str, str | int | None], key: str
) -> str | None:
    value = values.get(key)
    if value is None:
        return None
    normalized = str(value).strip()
    if not normalized or normalized == "configure-me":
        raise ConfigError(f"models.{key} must be a non-empty model name")
    return normalized


def _optional_provider(values: dict[str, str | int | None]) -> str | None:
    value = values.get("review_provider")
    if value is None:
        return None
    normalized = str(value).strip()
    if not normalized:
        return None
    if normalized not in SUPPORTED_PROVIDERS:
        raise ConfigError(
            f"Unsupported reviewer provider {normalized!r}; supported: "
            f"{', '.join(SUPPORTED_PROVIDERS)}"
        )
    return normalized


def _optional_review_base_url(
    values: dict[str, str | int | None], executor_provider: str
) -> str | None:
    provider = str(values.get("review_provider") or executor_provider).strip()
    raw = values.get("review_base_url")
    if raw is None and provider == executor_provider:
        return None
    value = str(raw or _default_base_url(provider)).strip()
    try:
        return normalize_model_base_url(value)
    except ValueError as exc:
        raise ConfigError(f"Invalid reviewer base URL: {exc}") from exc


def _optional_review_api_key_env(
    values: dict[str, str | int | None], executor_provider: str
) -> str | None:
    provider = str(values.get("review_provider") or executor_provider).strip()
    raw = values.get("review_api_key_env")
    if raw is None and provider == executor_provider:
        return None
    value = str(raw or _default_api_key_env(provider)).strip()
    if not _ENVIRONMENT_NAME.fullmatch(value):
        raise ConfigError(
            "models.review_api_key_env must be a portable environment variable name"
        )
    return value

from __future__ import annotations

import ipaddress
import http.client
import json
import os
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import replace
from pathlib import Path
from typing import Any

from myagent.config import (
    DEFAULT_MODEL_API_KEY_ENVS,
    DEFAULT_MODEL_BASE_URLS,
    ModelConfig,
)
from myagent.domain import ModelResponse, ToolCall
from myagent.errors import ProviderError
from myagent.http_transport import ResponseTooLarge, iter_response_chunks


MAX_MODEL_RESPONSE_BYTES = 4 * 1024 * 1024
MODEL_TRANSPORT_RETRIES = 2


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            "Model endpoint redirects are disabled",
            headers,
            fp,
        )


def normalize_model_base_url(value: str) -> str:
    """Validate and normalize an OpenAI-compatible API base URL."""

    base_url = value.strip().rstrip("/")
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("models.base_url must be an http:// or https:// URL")
    try:
        hostname = parsed.hostname
        parsed.port
    except ValueError as exc:
        raise ValueError(f"models.base_url is invalid: {exc}") from exc
    if not hostname:
        raise ValueError("models.base_url must include a hostname")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("models.base_url must not contain user credentials")
    if parsed.query:
        raise ValueError("models.base_url must not contain a query string")
    if parsed.fragment:
        raise ValueError("models.base_url must not contain a fragment")
    if parsed.scheme == "http" and not _is_loopback_host(hostname):
        raise ValueError("models.base_url may use http:// only for a loopback host")
    return base_url


def canonical_model_endpoint(value: str) -> str:
    """Return a stable endpoint identity without changing request routing.

    Endpoint identity is used by independence gates and evidence receipts. URL
    hostnames are case-insensitive and default ports are redundant, while the
    path remains case-sensitive. This canonical form therefore treats only
    semantically equivalent spellings as the same endpoint.
    """

    base_url = normalize_model_base_url(value)
    parsed = urllib.parse.urlsplit(base_url)
    hostname = (parsed.hostname or "").rstrip(".").casefold()
    try:
        ip_address = ipaddress.ip_address(hostname)
    except ValueError:
        hostname = hostname.encode("idna").decode("ascii")
    else:
        hostname = ip_address.compressed.casefold()
        if ip_address.version == 6:
            hostname = f"[{hostname}]"
    port = parsed.port
    if (parsed.scheme.casefold(), port) in {("http", 80), ("https", 443)}:
        port = None
    netloc = hostname if port is None else f"{hostname}:{port}"
    path = parsed.path.rstrip("/")
    return urllib.parse.urlunsplit(
        (parsed.scheme.casefold(), netloc, path, "", "")
    )


def resolve_ca_bundle_path(value: str | None) -> str | None:
    """Expand a CA bundle path and return a validated absolute file path."""

    if value is None:
        return None
    raw = value.strip()
    if not raw:
        return None
    expanded = os.path.expandvars(os.path.expanduser(raw))
    try:
        path = Path(expanded).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"models.ca_bundle is not a readable file: {expanded}") from exc
    if not path.is_file():
        raise ValueError(f"models.ca_bundle is not a readable file: {path}")
    return str(path)


def _is_loopback_host(hostname: str) -> bool:
    normalized = hostname.rstrip(".").lower()
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


class ModelProvider(ABC):
    def set_output_budget(self, max_tokens: int | None) -> None:
        """Set a per-request output ceiling when the provider supports it."""

        return None

    def set_reasoning_effort(self, effort: str | None) -> None:
        """Set a request-scoped reasoning hint when the provider supports it."""

        return None

    @abstractmethod
    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelResponse:
        raise NotImplementedError


class UsageTrackingProvider(ModelProvider):
    """Track completed model calls and normalize common token-usage fields."""

    _USAGE_KEYS = ("model_calls", "prompt_tokens", "completion_tokens")

    def __init__(self, provider: ModelProvider) -> None:
        self.provider = provider
        self._usage = {key: 0 for key in self._USAGE_KEYS}

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelResponse:
        response = self.provider.complete(messages, tools)
        self._usage["model_calls"] += 1
        self._usage["prompt_tokens"] += _usage_int(
            response.usage, "prompt_tokens", "input_tokens"
        )
        self._usage["completion_tokens"] += _usage_int(
            response.usage, "completion_tokens", "output_tokens"
        )
        return response

    def set_output_budget(self, max_tokens: int | None) -> None:
        setter = getattr(self.provider, "set_output_budget", None)
        if callable(setter):
            setter(max_tokens)

    def set_reasoning_effort(self, effort: str | None) -> None:
        setter = getattr(self.provider, "set_reasoning_effort", None)
        if callable(setter):
            setter(effort)

    @property
    def selected_model(self) -> str | None:
        selected = getattr(self.provider, "selected_model", None)
        return str(selected) if selected else None

    def select_mode(self, mode: str) -> str | None:
        selector = getattr(self.provider, "select_mode", None)
        if not callable(selector):
            return self.selected_model
        return str(selector(mode))

    def usage_snapshot(self) -> dict[str, int]:
        return dict(self._usage)

    def usage_since(self, snapshot: dict[str, int]) -> dict[str, int]:
        return {
            key: self._usage[key] - int(snapshot.get(key, 0))
            for key in self._USAGE_KEYS
        }


def _usage_int(usage: dict[str, Any], *keys: str) -> int:
    for key in keys:
        value = usage.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return 0


class OpenAICompatibleProvider(ModelProvider):
    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self._selected_model = config.model
        self._output_budget: int | None = None
        self._reasoning_effort: str | None = None

    def set_output_budget(self, max_tokens: int | None) -> None:
        if max_tokens is not None and (
            isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1
        ):
            raise ValueError("max_tokens must be a positive integer or None")
        self._output_budget = max_tokens

    def set_reasoning_effort(self, effort: str | None) -> None:
        if effort is not None and effort not in {"low", "medium", "high"}:
            raise ValueError("reasoning effort must be low, medium, high, or None")
        self._reasoning_effort = effort

    @property
    def selected_model(self) -> str:
        return self._selected_model

    def select_mode(self, mode: str) -> str:
        """Select an optional user-configured model for one task mode."""
        if mode not in {"fast", "bounded", "deep"}:
            raise ValueError("mode must be fast, bounded, or deep")
        candidate = getattr(self.config, f"{mode}_model", None)
        self._selected_model = str(candidate or self.config.model)
        return self._selected_model

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelResponse:
        if self._selected_model == "configure-me":
            raise ProviderError("Run 'myagent configure' before starting a task")
        payload: dict[str, Any] = {
            "model": self._selected_model,
            "messages": messages,
            "temperature": 0,
        }
        if self._output_budget is not None:
            payload["max_tokens"] = self._output_budget
        if self._reasoning_effort is not None:
            payload["reasoning_effort"] = self._reasoning_effort
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        api_key = self.config.api_key
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            base_url = normalize_model_base_url(self.config.base_url)
            ca_bundle = resolve_ca_bundle_path(self.config.ca_bundle)
            request = urllib.request.Request(
                f"{base_url}/chat/completions",
                data=body,
                headers=headers,
                method="POST",
            )
            context = ssl.create_default_context(cafile=ca_bundle)
            opener = urllib.request.build_opener(
                urllib.request.HTTPSHandler(context=context),
                _NoRedirectHandler(),
            )
        except (OSError, ValueError) as exc:
            raise ProviderError(f"Cannot prepare model connection: {exc}") from exc
        for attempt in range(MODEL_TRANSPORT_RETRIES + 1):
            try:
                request_started = time.monotonic()
                with opener.open(request, timeout=self.config.timeout_seconds) as response:
                    raw = b"".join(iter_response_chunks(
                        response,
                        deadline=request_started + self.config.timeout_seconds,
                        max_bytes=MAX_MODEL_RESPONSE_BYTES,
                    ))
                break
            except ResponseTooLarge as exc:
                raise ProviderError(
                    f"Model endpoint response exceeds {MAX_MODEL_RESPONSE_BYTES} bytes"
                ) from exc
            except urllib.error.HTTPError as exc:
                detail = exc.read(4096).decode("utf-8", errors="replace")
                raise ProviderError(f"Model endpoint returned HTTP {exc.code}: {detail}") from exc
            except TimeoutError as exc:
                # A complete response timeout is bounded and expensive; retrying
                # it would multiply the user's wait without improving safety.
                raise ProviderError(f"Cannot reach model endpoint: {exc}") from exc
            except (
                urllib.error.URLError,
                OSError,
                http.client.HTTPException,
                ValueError,
            ) as exc:
                if attempt < MODEL_TRANSPORT_RETRIES:
                    time.sleep(0.25 * (2 ** attempt))
                    continue
                raise ProviderError(f"Cannot reach model endpoint: {exc}") from exc
        else:
            raise ProviderError("Cannot reach model endpoint: transport retry budget exhausted")
        try:
            result = json.loads(raw)
            if not isinstance(result, dict):
                raise TypeError("response is not an object")
            choices = result.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                raise TypeError("choices is not a non-empty object array")
            message = choices[0].get("message")
            if not isinstance(message, dict):
                raise TypeError("message is not an object")
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError("Model endpoint returned an invalid chat completion response") from exc

        tool_calls: list[ToolCall] = []
        raw_tool_calls = message.get("tool_calls") or []
        if not isinstance(raw_tool_calls, list):
            raise ProviderError("Model endpoint returned an invalid chat completion response")
        for item in raw_tool_calls:
            try:
                arguments = json.loads(item["function"].get("arguments", "{}"))
                if not isinstance(arguments, dict):
                    raise TypeError("tool arguments are not an object")
                tool_calls.append(
                    ToolCall(str(item["id"]), str(item["function"]["name"]), arguments)
                )
            except (AttributeError, json.JSONDecodeError, KeyError, TypeError) as exc:
                raise ProviderError("Model returned an invalid tool call") from exc
        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise ProviderError("Model endpoint returned an invalid chat completion response")
        reasoning_content = message.get("reasoning_content")
        if reasoning_content is not None and not isinstance(reasoning_content, str):
            raise ProviderError("Model endpoint returned invalid reasoning_content")
        usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
        return ModelResponse(
            content=content or "",
            tool_calls=tuple(tool_calls),
            usage=usage,
            reasoning_content=reasoning_content,
        )


class AnthropicProvider(ModelProvider):
    """Native Anthropic Messages API provider.

    The runtime deliberately exposes one provider-neutral message/tool shape.
    This adapter translates that shape to Anthropic's content blocks and turns
    ``tool_use`` blocks back into the runtime's :class:`ToolCall` records.  No
    SDK is required, which keeps the frozen/company Python installation path
    working and gives the same redirect, TLS, and response-size guarantees as
    the OpenAI-compatible adapter.
    """

    _VERSION = "2023-06-01"

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self._selected_model = config.model
        self._output_budget: int | None = None

    def set_output_budget(self, max_tokens: int | None) -> None:
        if max_tokens is not None and (
            isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1
        ):
            raise ValueError("max_tokens must be a positive integer or None")
        self._output_budget = max_tokens

    @property
    def selected_model(self) -> str:
        return self._selected_model

    def select_mode(self, mode: str) -> str:
        if mode not in {"fast", "bounded", "deep"}:
            raise ValueError("mode must be fast, bounded, or deep")
        candidate = getattr(self.config, f"{mode}_model", None)
        self._selected_model = str(candidate or self.config.model)
        return self._selected_model

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelResponse:
        if self._selected_model == "configure-me":
            raise ProviderError("Run 'myagent configure' before starting a task")
        system, converted_messages = _anthropic_messages(messages)
        payload: dict[str, Any] = {
            "model": self._selected_model,
            # Anthropic requires an explicit max_tokens value.  This is only a
            # safety ceiling; the agent's own context and retry limits remain
            # the authoritative workflow controls.
            "max_tokens": self._output_budget or 32_000,
            "messages": converted_messages,
            "temperature": 0,
        }
        if system:
            payload["system"] = system
        if tools:
            payload["tools"] = _anthropic_tools(tools)
            payload["tool_choice"] = {"type": "auto"}
        result = _post_json(
            self.config,
            "/v1/messages",
            payload,
            headers={
                "x-api-key": self.config.api_key or "",
                "anthropic-version": self._VERSION,
            },
        )
        return _parse_anthropic_response(result)


class OpenAIResponsesProvider(ModelProvider):
    """Native OpenAI Responses API provider.

    Responses uses explicit ``function_call``/``function_call_output`` items
    instead of Chat Completions' ``tool_calls``/``tool`` messages.  The
    conversion is kept at this boundary so the runtime and its audit trail do
    not need provider-specific branches.
    """

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self._selected_model = config.model
        self._output_budget: int | None = None

    def set_output_budget(self, max_tokens: int | None) -> None:
        if max_tokens is not None and (
            isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1
        ):
            raise ValueError("max_tokens must be a positive integer or None")
        self._output_budget = max_tokens

    @property
    def selected_model(self) -> str:
        return self._selected_model

    def select_mode(self, mode: str) -> str:
        if mode not in {"fast", "bounded", "deep"}:
            raise ValueError("mode must be fast, bounded, or deep")
        candidate = getattr(self.config, f"{mode}_model", None)
        self._selected_model = str(candidate or self.config.model)
        return self._selected_model

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelResponse:
        if self._selected_model == "configure-me":
            raise ProviderError("Run 'myagent configure' before starting a task")
        instructions, converted_input = _responses_input(messages)
        payload: dict[str, Any] = {
            "model": self._selected_model,
            "input": converted_input,
        }
        if self._output_budget is not None:
            payload["max_output_tokens"] = self._output_budget
        if instructions:
            payload["instructions"] = instructions
        if tools:
            payload["tools"] = _responses_tools(tools)
        result = _post_json(self.config, "/responses", payload)
        return _parse_responses_response(result)


def provider_for_config(config: ModelConfig) -> ModelProvider:
    """Construct the configured provider without leaking protocol details."""

    providers: dict[str, type[ModelProvider]] = {
        "openai-compatible": OpenAICompatibleProvider,
        "anthropic": AnthropicProvider,
        "openai-responses": OpenAIResponsesProvider,
    }
    provider_type = providers.get(config.provider)
    if provider_type is None:
        raise ProviderError(f"Unsupported model provider: {config.provider}")
    return provider_type(config)


def reviewer_config_for(executor: ModelConfig) -> ModelConfig:
    """Build reviewer settings from user-owned overrides, defaulting to executor."""

    provider = executor.review_provider or executor.provider
    same_provider = provider == executor.provider
    return replace(
        executor,
        provider=provider,
        base_url=(
            executor.review_base_url
            or (
                executor.base_url
                if same_provider
                else DEFAULT_MODEL_BASE_URLS.get(
                    provider, DEFAULT_MODEL_BASE_URLS["openai-compatible"]
                )
            )
        ),
        model=executor.review_model or executor.model,
        fast_model=None,
        bounded_model=None,
        deep_model=None,
        review_model=None,
        review_provider=None,
        review_base_url=None,
        review_api_key_env=None,
        api_key_env=(
            executor.review_api_key_env
            or (
                executor.api_key_env
                if same_provider
                else DEFAULT_MODEL_API_KEY_ENVS.get(
                    provider, DEFAULT_MODEL_API_KEY_ENVS["openai-compatible"]
                )
            )
        ),
    )


def _post_json(
    config: ModelConfig,
    path: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """POST a bounded JSON request using the shared transport policy."""

    try:
        base_url = normalize_model_base_url(config.base_url)
        ca_bundle = resolve_ca_bundle_path(config.ca_bundle)
        request_headers = {"Content-Type": "application/json"}
        request_headers.update(headers or {})
        if config.api_key and "x-api-key" not in {
            key.lower() for key in request_headers
        } and "authorization" not in {
            key.lower() for key in request_headers
        }:
            request_headers["Authorization"] = f"Bearer {config.api_key}"
        # An empty API key is intentionally omitted.  Local gateways may not
        # require credentials, while native providers still receive their
        # protocol-specific header when a key is configured.
        request_headers = {
            key: value
            for key, value in request_headers.items()
            if value != ""
        }
        request = urllib.request.Request(
            f"{base_url}{path}",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=request_headers,
            method="POST",
        )
        context = ssl.create_default_context(cafile=ca_bundle)
        opener = urllib.request.build_opener(
            urllib.request.HTTPSHandler(context=context),
            _NoRedirectHandler(),
        )
    except (OSError, ValueError) as exc:
        raise ProviderError(f"Cannot prepare model connection: {exc}") from exc
    try:
        request_started = time.monotonic()
        with opener.open(request, timeout=config.timeout_seconds) as response:
            raw = b"".join(iter_response_chunks(
                response,
                deadline=request_started + config.timeout_seconds,
                max_bytes=MAX_MODEL_RESPONSE_BYTES,
            ))
    except ResponseTooLarge as exc:
        raise ProviderError(
            f"Model endpoint response exceeds {MAX_MODEL_RESPONSE_BYTES} bytes"
        ) from exc
    except urllib.error.HTTPError as exc:
        detail = exc.read(4096).decode("utf-8", errors="replace")
        raise ProviderError(f"Model endpoint returned HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ProviderError(f"Cannot reach model endpoint: {exc}") from exc
    try:
        result = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ProviderError("Model endpoint returned invalid JSON") from exc
    if not isinstance(result, dict):
        raise ProviderError("Model endpoint returned a non-object JSON response")
    return result


def _anthropic_messages(
    messages: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    systems: list[str] = []
    converted: list[dict[str, Any]] = []
    for message in messages:
        role = str(message.get("role", "user"))
        if role == "system":
            content = message.get("content")
            if content:
                systems.append(str(content))
            continue
        if role == "tool":
            content = message.get("content", "")
            block = {
                "type": "tool_result",
                "tool_use_id": str(message.get("tool_call_id", "")),
                "content": str(content),
            }
            _append_anthropic_message(converted, "user", [block])
            continue
        if role == "assistant" and isinstance(message.get("tool_calls"), list):
            blocks: list[dict[str, Any]] = []
            if message.get("content"):
                blocks.append({"type": "text", "text": str(message["content"])})
            for call in message["tool_calls"]:
                if not isinstance(call, dict):
                    raise ProviderError("Model conversation contains an invalid tool call")
                function = call.get("function")
                if not isinstance(function, dict):
                    raise ProviderError("Model conversation contains an invalid tool call")
                try:
                    arguments = json.loads(str(function.get("arguments", "{}")))
                except json.JSONDecodeError as exc:
                    raise ProviderError("Model conversation contains invalid tool arguments") from exc
                if not isinstance(arguments, dict):
                    raise ProviderError("Model conversation contains invalid tool arguments")
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": str(call.get("id", "")),
                        "name": str(function.get("name", "")),
                        "input": arguments,
                    }
                )
            _append_anthropic_message(converted, "assistant", blocks)
            continue
        content = message.get("content")
        blocks = content if isinstance(content, list) else str(content or "")
        _append_anthropic_message(converted, "assistant" if role == "assistant" else "user", blocks)
    return "\n\n".join(systems), converted


def _append_anthropic_message(
    messages: list[dict[str, Any]], role: str, content: Any
) -> None:
    """Merge adjacent same-role records, as required by Messages API."""

    if messages and messages[-1].get("role") == role:
        previous = messages[-1].get("content")
        if isinstance(previous, list):
            previous.extend(content if isinstance(content, list) else [{"type": "text", "text": content}])
        else:
            previous_text = str(previous or "")
            next_text = str(content or "")
            messages[-1]["content"] = previous_text + ("\n\n" if previous_text and next_text else "") + next_text
        return
    if isinstance(content, list):
        messages.append({"role": role, "content": content})
    else:
        messages.append({"role": role, "content": content})


def _anthropic_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for item in tools:
        function = item.get("function") if isinstance(item, dict) else None
        if not isinstance(function, dict):
            raise ProviderError("Model request contains an invalid tool definition")
        result.append(
            {
                "name": str(function.get("name", "")),
                "description": str(function.get("description", "")),
                "input_schema": function.get("parameters", {"type": "object"}),
            }
        )
    return result


def _parse_anthropic_response(result: dict[str, Any]) -> ModelResponse:
    content = result.get("content")
    if not isinstance(content, list):
        raise ProviderError("Anthropic endpoint returned an invalid message response")
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    for block in content:
        if not isinstance(block, dict):
            raise ProviderError("Anthropic endpoint returned an invalid content block")
        block_type = block.get("type")
        if block_type == "text":
            if not isinstance(block.get("text"), str):
                raise ProviderError("Anthropic endpoint returned invalid text content")
            text_parts.append(block["text"])
        elif block_type == "tool_use":
            arguments = block.get("input")
            if not isinstance(arguments, dict):
                raise ProviderError("Anthropic endpoint returned invalid tool arguments")
            tool_calls.append(ToolCall(str(block.get("id", "")), str(block.get("name", "")), arguments))
        else:
            # Thinking/citation blocks are not executable tool calls.  Ignore
            # unknown blocks rather than presenting their internal structure as
            # assistant text.
            continue
    usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
    return ModelResponse(content="".join(text_parts), tool_calls=tuple(tool_calls), usage=usage)


def _responses_input(
    messages: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    instructions: list[str] = []
    converted: list[dict[str, Any]] = []
    for message in messages:
        role = str(message.get("role", "user"))
        if role == "system":
            if message.get("content"):
                instructions.append(str(message["content"]))
            continue
        if role == "tool":
            converted.append(
                {
                    "type": "function_call_output",
                    "call_id": str(message.get("tool_call_id", "")),
                    "output": str(message.get("content", "")),
                }
            )
            continue
        if role == "assistant" and isinstance(message.get("tool_calls"), list):
            for call in message["tool_calls"]:
                function = call.get("function") if isinstance(call, dict) else None
                if not isinstance(function, dict):
                    raise ProviderError("Model conversation contains an invalid tool call")
                arguments = str(function.get("arguments", "{}"))
                try:
                    json.loads(arguments)
                except json.JSONDecodeError as exc:
                    raise ProviderError("Model conversation contains invalid tool arguments") from exc
                converted.append(
                    {
                        "type": "function_call",
                        "call_id": str(call.get("id", "")),
                        "name": str(function.get("name", "")),
                        "arguments": arguments,
                    }
                )
            if message.get("content"):
                converted.append({"role": "assistant", "content": str(message["content"])})
            continue
        converted.append({"role": "assistant" if role == "assistant" else "user", "content": message.get("content", "")})
    return "\n\n".join(instructions), converted


def _responses_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for item in tools:
        function = item.get("function") if isinstance(item, dict) else None
        if not isinstance(function, dict):
            raise ProviderError("Model request contains an invalid tool definition")
        result.append(
            {
                "type": "function",
                "name": str(function.get("name", "")),
                "description": str(function.get("description", "")),
                "parameters": function.get("parameters", {"type": "object"}),
            }
        )
    return result


def _parse_responses_response(result: dict[str, Any]) -> ModelResponse:
    output = result.get("output")
    if not isinstance(output, list):
        raise ProviderError("OpenAI Responses endpoint returned an invalid response")
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    top_level_text = result.get("output_text")
    for item in output:
        if not isinstance(item, dict):
            raise ProviderError("OpenAI Responses endpoint returned an invalid output item")
        item_type = item.get("type")
        if item_type == "function_call":
            arguments = item.get("arguments", "{}")
            if not isinstance(arguments, str):
                raise ProviderError("OpenAI Responses endpoint returned invalid tool arguments")
            try:
                parsed = json.loads(arguments)
            except json.JSONDecodeError as exc:
                raise ProviderError("OpenAI Responses endpoint returned invalid tool arguments") from exc
            if not isinstance(parsed, dict):
                raise ProviderError("OpenAI Responses endpoint returned invalid tool arguments")
            tool_calls.append(ToolCall(str(item.get("call_id", "")), str(item.get("name", "")), parsed))
        elif item_type == "message":
            blocks = item.get("content")
            if not isinstance(blocks, list):
                continue
            for block in blocks:
                if not isinstance(block, dict):
                    continue
                if block.get("type") in {"output_text", "text"} and isinstance(block.get("text"), str):
                    text_parts.append(block["text"])
    # Responses commonly repeats the assistant text in both ``output_text``
    # and the message content blocks. Prefer the structured blocks when they
    # are present so a normal answer is never shown twice.
    if not text_parts and isinstance(top_level_text, str):
        text_parts.append(top_level_text)
    usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
    return ModelResponse(content="".join(text_parts), tool_calls=tuple(tool_calls), usage=usage)

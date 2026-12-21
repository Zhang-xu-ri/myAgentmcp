"""Local protocol gateway for fair, same-model benchmark runs.

The gateway deliberately has a small, dependency-free surface.  MyAgent and
DeepSeek speak OpenAI Chat Completions, while native Codex and Claude Code
integrations commonly expect Responses and Anthropic Messages respectively.
This module translates those wire formats without persisting prompts,
responses, or credentials.
"""

from __future__ import annotations

import json
import os
import secrets
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Mapping
from urllib.parse import urlsplit

from myagent.errors import ConfigError
from myagent.http_transport import ResponseTooLarge, iter_response_chunks


MAX_GATEWAY_RESPONSE_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True)
class GatewayConfig:
    upstream_url: str = "https://api.deepseek.com"
    api_key_env: str = "DEEPSEEK_API_KEY"
    model: str | None = None
    host: str = "127.0.0.1"
    port: int = 8000
    timeout_seconds: int = 120
    allow_http: bool = False

    def validate(self) -> "GatewayConfig":
        base = self.upstream_url.rstrip("/")
        parsed = urlsplit(base)
        if parsed.scheme not in {"https", "http"} or not parsed.netloc:
            raise ConfigError("Gateway upstream URL must be an absolute HTTP(S) URL")
        if parsed.username or parsed.password:
            raise ConfigError("Gateway upstream URL must not contain credentials")
        if parsed.scheme == "http" and not self.allow_http:
            raise ConfigError("Gateway refuses an HTTP upstream unless --allow-http is set")
        if not self.api_key_env or not self.api_key_env.replace("_", "a").isalnum():
            raise ConfigError("Gateway API-key environment variable name is invalid")
        if not 1 <= int(self.port) <= 65535:
            raise ConfigError("Gateway port must be between 1 and 65535")
        if self.host not in {"127.0.0.1", "localhost", "::1"}:
            raise ConfigError("Gateway only permits a loopback listen address")
        if int(self.timeout_seconds) <= 0:
            raise ConfigError("Gateway timeout must be positive")
        return self


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "".join(parts)
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _chat_tools(tools: Any) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    if not isinstance(tools, list):
        return result
    for tool in tools:
        if not isinstance(tool, Mapping):
            continue
        if tool.get("type") == "function" and isinstance(tool.get("function"), Mapping):
            fn = dict(tool["function"])
        elif tool.get("type") == "function":
            fn = {key: tool[key] for key in ("name", "description", "parameters") if key in tool}
        else:
            continue
        if isinstance(fn.get("parameters"), Mapping):
            fn["parameters"] = dict(fn["parameters"])
        result.append({"type": "function", "function": fn})
    return result


def _responses_tools(tools: Any) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    if not isinstance(tools, list):
        return result
    for tool in tools:
        if not isinstance(tool, Mapping):
            continue
        if tool.get("type") == "function" and isinstance(tool.get("function"), Mapping):
            fn = tool["function"]
        else:
            fn = tool
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        item: dict[str, Any] = {"type": "function", "name": name}
        if isinstance(fn.get("description"), str):
            item["description"] = fn["description"]
        if isinstance(fn.get("parameters"), Mapping):
            item["parameters"] = dict(fn["parameters"])
        result.append(item)
    return result


def _anthropic_tools(tools: Any) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    if not isinstance(tools, list):
        return result
    for tool in tools:
        if not isinstance(tool, Mapping):
            continue
        if tool.get("type") == "function" and isinstance(tool.get("function"), Mapping):
            fn = tool["function"]
        else:
            fn = tool
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        item: dict[str, Any] = {"name": name}
        if isinstance(fn.get("description"), str):
            item["description"] = fn["description"]
        schema = fn.get("parameters", fn.get("input_schema"))
        item["input_schema"] = dict(schema) if isinstance(schema, Mapping) else {
            "type": "object",
            "properties": {},
        }
        result.append(item)
    return result


def _anthropic_to_chat_tools(tools: Any) -> list[dict[str, Any]]:
    """Convert Anthropic ``input_schema`` tools to Chat tool definitions."""
    result: list[dict[str, Any]] = []
    if not isinstance(tools, list):
        return result
    for tool in tools:
        if not isinstance(tool, Mapping) or not isinstance(tool.get("name"), str):
            continue
        function: dict[str, Any] = {"name": tool["name"]}
        if isinstance(tool.get("description"), str):
            function["description"] = tool["description"]
        schema = tool.get("input_schema", tool.get("parameters"))
        function["parameters"] = dict(schema) if isinstance(schema, Mapping) else {
            "type": "object",
            "properties": {},
        }
        result.append({"type": "function", "function": function})
    return result


def _responses_content(content: Any) -> Any:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return _text(content)
    return _text(content)


def _responses_input(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    instructions = payload.get("instructions")
    if instructions:
        messages.append({"role": "system", "content": _text(instructions)})
    raw_input = payload.get("input", "")
    if isinstance(raw_input, str):
        return [*messages, {"role": "user", "content": raw_input}]
    if not isinstance(raw_input, list):
        return [*messages, {"role": "user", "content": _text(raw_input)}]
    for item in raw_input:
        if isinstance(item, str):
            messages.append({"role": "user", "content": item})
            continue
        if not isinstance(item, Mapping):
            continue
        item_type = item.get("type")
        if item_type == "function_call_output":
            messages.append({
                "role": "tool",
                "tool_call_id": str(item.get("call_id", "")),
                "content": _text(item.get("output")),
            })
            continue
        if item_type == "function_call":
            args = item.get("arguments", "{}")
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
            call = {
                    "id": str(item.get("call_id") or item.get("id") or secrets.token_hex(8)),
                    "type": "function",
                    "function": {"name": str(item.get("name", "")), "arguments": args},
                }
            if messages and messages[-1]["role"] == "assistant":
                messages[-1].setdefault("tool_calls", []).append(call)
            else:
                messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
            continue
        role = str(item.get("role", "user"))
        if role == "developer":
            role = "system"
        if role not in {"system", "user", "assistant", "tool"}:
            role = "user"
        message: dict[str, Any] = {"role": role, "content": _responses_content(item.get("content", ""))}
        if isinstance(item.get("tool_calls"), list):
            message["tool_calls"] = item["tool_calls"]
        if item.get("tool_call_id") is not None:
            message["tool_call_id"] = str(item["tool_call_id"])
        if role == "assistant" and messages and messages[-1]["role"] == "assistant":
            messages[-1]["content"] = _text(messages[-1].get("content")) + _text(message["content"])
            if "tool_calls" in message:
                messages[-1].setdefault("tool_calls", []).extend(message["tool_calls"])
        else:
            messages.append(message)
    return messages


def _anthropic_messages(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if payload.get("system"):
        messages.append({"role": "system", "content": _text(payload["system"])})
    raw_messages = payload.get("messages", [])
    if not isinstance(raw_messages, list):
        return messages
    for raw in raw_messages:
        if not isinstance(raw, Mapping):
            continue
        role = str(raw.get("role", "user"))
        content = raw.get("content", "")
        blocks = content if isinstance(content, list) else [content]
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        tool_messages: list[dict[str, Any]] = []
        for block in blocks:
            if isinstance(block, str):
                text_parts.append(block)
                continue
            if not isinstance(block, Mapping):
                continue
            block_type = block.get("type")
            if block_type == "text":
                text_parts.append(_text(block.get("text")))
            elif block_type == "tool_use":
                arguments = block.get("input", {})
                tool_calls.append({
                    "id": str(block.get("id", secrets.token_hex(8))),
                    "type": "function",
                    "function": {
                        "name": str(block.get("name", "")),
                        "arguments": json.dumps(arguments, ensure_ascii=False, separators=(",", ":")),
                    },
                })
            elif block_type == "tool_result":
                tool_messages.append({
                    "role": "tool",
                    "tool_call_id": str(block.get("tool_use_id", "")),
                    "content": _text(block.get("content")),
                })
        if tool_messages:
            messages.extend(tool_messages)
        else:
            message: dict[str, Any] = {"role": role, "content": "".join(text_parts)}
            if tool_calls:
                message["tool_calls"] = tool_calls
            messages.append(message)
    return messages


def request_to_chat(protocol: str, payload: Mapping[str, Any], model: str | None = None) -> dict[str, Any]:
    """Convert one supported inbound request to Chat Completions JSON."""
    normalized = protocol.lower()
    if normalized == "chat":
        result = dict(payload)
    elif normalized == "responses":
        result = {"messages": _responses_input(payload)}
        result["tools"] = _chat_tools(payload.get("tools"))
        if "max_output_tokens" in payload:
            result["max_tokens"] = payload["max_output_tokens"]
        for key in ("temperature", "top_p", "stream", "reasoning_effort"):
            if key in payload:
                result[key] = payload[key]
    elif normalized == "anthropic":
        result = {"messages": _anthropic_messages(payload)}
        result["tools"] = _anthropic_to_chat_tools(payload.get("tools"))
        for key in ("max_tokens", "temperature", "top_p", "stream", "reasoning_effort"):
            if key in payload:
                result[key] = payload[key]
    else:
        raise ConfigError(f"Unsupported gateway protocol: {protocol}")
    if model:
        result["model"] = model
    result["stream"] = False
    return result


def _chat_usage(usage: Mapping[str, Any] | None) -> dict[str, int]:
    if not isinstance(usage, Mapping):
        return {}
    prompt = usage.get("prompt_tokens", usage.get("input_tokens", 0))
    completion = usage.get("completion_tokens", usage.get("output_tokens", 0))
    total = usage.get("total_tokens", int(prompt or 0) + int(completion or 0))
    return {"input_tokens": int(prompt or 0), "output_tokens": int(completion or 0), "total_tokens": int(total or 0)}


def chat_to_protocol(protocol: str, result: Mapping[str, Any], model: str) -> dict[str, Any]:
    """Convert a Chat Completions response to the requested wire format."""
    normalized = protocol.lower()
    if normalized == "chat":
        return dict(result)
    choices = result.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], Mapping) else {}
    message = choice.get("message") if isinstance(choice, Mapping) else {}
    message = message if isinstance(message, Mapping) else {}
    content = _text(message.get("content"))
    raw_tool_calls = message.get("tool_calls") if isinstance(message.get("tool_calls"), list) else []
    usage = _chat_usage(result.get("usage") if isinstance(result.get("usage"), Mapping) else None)
    response_id = str(result.get("id") or f"resp_{secrets.token_hex(12)}")
    if normalized == "responses":
        output: list[dict[str, Any]] = []
        if content:
            output.append({"type": "message", "id": f"msg_{secrets.token_hex(8)}", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": content, "annotations": []}]})
        for item in raw_tool_calls:
            if not isinstance(item, Mapping) or not isinstance(item.get("function"), Mapping):
                continue
            fn = item["function"]
            output.append({"type": "function_call", "id": str(item.get("id", secrets.token_hex(8))), "call_id": str(item.get("id", secrets.token_hex(8))), "name": str(fn.get("name", "")), "arguments": str(fn.get("arguments", "{}")), "status": "completed"})
        return {"id": response_id, "object": "response", "status": "completed", "model": model, "output": output, "output_text": content, "usage": usage}
    if normalized == "anthropic":
        blocks: list[dict[str, Any]] = []
        if content:
            blocks.append({"type": "text", "text": content})
        for item in raw_tool_calls:
            if not isinstance(item, Mapping) or not isinstance(item.get("function"), Mapping):
                continue
            fn = item["function"]
            try:
                arguments = json.loads(str(fn.get("arguments", "{}")))
            except json.JSONDecodeError:
                arguments = {}
            blocks.append({"type": "tool_use", "id": str(item.get("id", secrets.token_hex(8))), "name": str(fn.get("name", "")), "input": arguments})
        stop_reason = "tool_use" if raw_tool_calls else "end_turn"
        return {"id": response_id, "type": "message", "role": "assistant", "model": model, "content": blocks, "stop_reason": stop_reason, "stop_sequence": None, "usage": {"input_tokens": usage.get("input_tokens", 0), "output_tokens": usage.get("output_tokens", 0)}}
    raise ConfigError(f"Unsupported gateway protocol: {protocol}")


def _protocol_for_path(path: str) -> str | None:
    # ``BaseHTTPRequestHandler.path`` includes the query string. Anthropic's
    # client commonly adds beta/query parameters to ``/v1/messages``; route
    # using only the parsed path so those parameters cannot turn a valid call
    # into a misleading 404.
    normalized = urlsplit(path).path.rstrip("/")
    if normalized.endswith("/chat/completions"):
        return "chat"
    if normalized.endswith("/responses"):
        return "responses"
    if normalized.endswith("/messages"):
        return "anthropic"
    return None


class _GatewayHandler(BaseHTTPRequestHandler):
    server: "_GatewayServer"

    def log_message(self, _format: str, *_args: Any) -> None:
        # Never log request paths with query strings, prompts, or credentials.
        return

    def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _start_pending_response(self, stream: bool) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def _send_sse(
        self, events: list[tuple[str | None, Any]], *, done: bool = False,
        response_started: bool = False,
    ) -> None:
        if not response_started:
            self._start_pending_response(True)
        for event, payload in events:
            if event:
                self.wfile.write(f"event: {event}\n".encode("utf-8"))
            data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
        if done:
            self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def _send_failure(
        self, status: int, payload: Mapping[str, Any], *, protocol: str,
        stream: bool, response_started: bool,
    ) -> None:
        if not response_started:
            self._send_json(status, payload)
        elif not stream:
            # Leading JSON whitespace is legal. Once it has been forwarded,
            # the HTTP status is fixed; terminate with an error object rather
            # than a second HTTP response or a fabricated completion.
            self.wfile.write(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
            self.wfile.flush()
        else:
            error = payload["error"]
            if protocol == "responses":
                event = ("error", {"type": "error", "code": error["type"],
                                   "message": error["message"], "param": None})
            elif protocol == "anthropic":
                event = ("error", {"type": "error", "error": error})
            else:
                event = (None, payload)
            self._send_sse([event], response_started=True)

    def do_GET(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path.rstrip("/")
        if path == "/healthz":
            self._send_json(200, {"status": "ok", "protocols": ["chat", "responses", "anthropic"]})
        elif path in {"/v1/models", "/models"}:
            model = self.server.config.model or "configured-model"
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": model,
                            "object": "model",
                            "owned_by": "gateway",
                        }
                    ],
                },
            )
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        protocol = _protocol_for_path(self.path)
        if protocol is None:
            self._send_json(404, {"error": "unsupported endpoint"})
            return
        response_started = False
        stream = False
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 32 * 1024 * 1024:
                raise ValueError("invalid request size")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, Mapping):
                raise ValueError("request must be a JSON object")
            stream = bool(payload.get("stream"))
            cfg = self.server.config.validate()
            key = os.environ.get(cfg.api_key_env, "")
            if not key:
                raise ConfigError(f"Set the upstream key in environment variable {cfg.api_key_env}")
            chat_payload = request_to_chat(protocol, payload, cfg.model)
            upstream = cfg.upstream_url.rstrip("/") + "/chat/completions"
            request = urllib.request.Request(
                upstream,
                data=json.dumps(chat_payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
                method="POST",
            )
            request_started = time.monotonic()
            with urllib.request.urlopen(request, timeout=cfg.timeout_seconds) as response:
                chunks: list[bytes] = []
                size = 0
                for chunk in iter_response_chunks(
                    response,
                    deadline=request_started + cfg.timeout_seconds,
                    max_bytes=MAX_GATEWAY_RESPONSE_BYTES,
                ):
                    if not chunks and not chunk.strip(b" \t\r\n"):
                        # DeepSeek may send JSON whitespace while generating a
                        # non-streaming response. Forward that actual upstream
                        # activity immediately so downstream idle timers do not
                        # expire while the upstream socket remains active.
                        if not response_started:
                            response_started = True
                            self._start_pending_response(stream)
                        self.wfile.write(b": keep-alive\n\n" if stream else b" ")
                        self.wfile.flush()
                        continue
                    size += len(chunk)
                    chunks.append(chunk)
                result = json.loads(b"".join(chunks).decode("utf-8"))
            if not isinstance(result, Mapping):
                raise ValueError("upstream response must be a JSON object")
            if "error" in result:
                error = result["error"]
                message = str(error.get("message", "upstream returned an error")) if isinstance(error, Mapping) else str(error)
                self._send_failure(502, {"error": {"message": message, "type": "upstream_error"}},
                                   protocol=protocol, stream=stream, response_started=response_started)
                return
            choices = result.get("choices")
            if (
                not isinstance(choices, list) or not choices
                or not isinstance(choices[0], Mapping)
                or not isinstance(choices[0].get("message"), Mapping)
            ):
                raise ValueError("upstream response must contain a chat completion message")
            model = str(chat_payload.get("model", ""))
            converted = chat_to_protocol(protocol, result, model)
            if stream:
                self._send_sse(
                    _stream_events(protocol, result, converted, model),
                    done=protocol == "chat",
                    response_started=response_started,
                )
            elif response_started:
                self.wfile.write(json.dumps(converted, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
                self.wfile.flush()
            else:
                self._send_json(200, converted)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            # The downstream client has left; close the upstream context and
            # do not try to write another response to its closed socket.
            return
        except urllib.error.HTTPError as exc:
            detail = exc.read(4096).decode("utf-8", errors="replace")
            self._send_failure(exc.code, {"error": {"message": detail, "type": "upstream_error"}},
                               protocol=protocol, stream=stream, response_started=response_started)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            self._send_failure(502, {"error": {"message": str(exc), "type": "upstream_unreachable"}},
                               protocol=protocol, stream=stream, response_started=response_started)
        except (ConfigError, ResponseTooLarge, ValueError, json.JSONDecodeError) as exc:
            self._send_failure(400, {"error": {"message": str(exc), "type": "gateway_error"}},
                               protocol=protocol, stream=stream, response_started=response_started)


def _stream_events(
    protocol: str,
    chat_result: Mapping[str, Any],
    converted: Mapping[str, Any],
    model: str,
) -> list[tuple[str | None, Any]]:
    """Return one-shot SSE events that preserve each native protocol shape.

    The upstream request is non-streaming; only a complete, parsed result is
    converted into content/tool events. Pending upstream keepalives use SSE
    comments and failures use error events, without partial transcript items.
    """
    normalized = protocol.lower()
    choices = chat_result.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], Mapping) else {}
    message = choice.get("message") if isinstance(choice, Mapping) else {}
    message = message if isinstance(message, Mapping) else {}
    content = _text(message.get("content"))
    tool_calls = message.get("tool_calls") if isinstance(message.get("tool_calls"), list) else []
    if normalized == "chat":
        delta: dict[str, Any] = {"role": "assistant"}
        if content:
            delta["content"] = content
        if tool_calls:
            delta["tool_calls"] = tool_calls
        return [
            (None, {
                "id": str(chat_result.get("id", f"chatcmpl_{secrets.token_hex(8)}")),
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": choice.get("finish_reason") if isinstance(choice, Mapping) else "stop"}],
            }),
        ]
    if normalized == "responses":
        response = dict(converted)
        response["status"] = "in_progress"
        response["output"] = []
        events: list[tuple[str | None, Any]] = [("response.created", {"type": "response.created", "response": response})]
        for index, item in enumerate(converted.get("output", []) if isinstance(converted.get("output"), list) else []):
            if not isinstance(item, Mapping):
                continue
            added = dict(item)
            added["status"] = "in_progress"
            if item.get("type") == "message":
                added["content"] = []
            elif item.get("type") == "function_call":
                added["arguments"] = ""
            events.append(("response.output_item.added", {"type": "response.output_item.added", "output_index": index, "item": added}))
            item_id = str(item.get("id", ""))
            if item.get("type") == "message":
                part = {"type": "output_text", "text": "", "annotations": []}
                common = {"item_id": item_id, "output_index": index, "content_index": 0}
                events.append(("response.content_part.added", {"type": "response.content_part.added", **common, "part": part}))
                events.append(("response.output_text.delta", {"type": "response.output_text.delta", **common, "delta": content}))
                events.append(("response.output_text.done", {"type": "response.output_text.done", **common, "text": content}))
                events.append(("response.content_part.done", {"type": "response.content_part.done", **common, "part": {**part, "text": content}}))
            elif item.get("type") == "function_call":
                common = {"item_id": item_id, "output_index": index}
                arguments = str(item.get("arguments", "{}"))
                events.append(("response.function_call_arguments.delta", {"type": "response.function_call_arguments.delta", **common, "delta": arguments}))
                events.append(("response.function_call_arguments.done", {"type": "response.function_call_arguments.done", **common, "arguments": arguments}))
            events.append(("response.output_item.done", {"type": "response.output_item.done", "output_index": index, "item": dict(item)}))
        events.append(("response.completed", {"type": "response.completed", "response": dict(converted)}))
        return events
    if normalized == "anthropic":
        message = dict(converted)
        blocks = message.get("content") if isinstance(message.get("content"), list) else []
        events = [("message_start", {"type": "message_start", "message": {**message, "content": [], "stop_reason": None}})]
        for index, block in enumerate(blocks):
            if not isinstance(block, Mapping):
                continue
            block_copy = dict(block)
            block_type = block_copy.get("type")
            if block_type == "text":
                block_copy.pop("text", None)
                events.append(("content_block_start", {"type": "content_block_start", "index": index, "content_block": {"type": "text", "text": ""}}))
                events.append(("content_block_delta", {"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": _text(block.get("text"))}}))
            elif block_type == "tool_use":
                arguments = block_copy.pop("input", {})
                block_copy["input"] = {}
                events.append(("content_block_start", {"type": "content_block_start", "index": index, "content_block": block_copy}))
                events.append(("content_block_delta", {"type": "content_block_delta", "index": index, "delta": {"type": "input_json_delta", "partial_json": json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))}}))
            else:
                events.append(("content_block_start", {"type": "content_block_start", "index": index, "content_block": block_copy}))
            events.append(("content_block_stop", {"type": "content_block_stop", "index": index}))
        usage = message.get("usage") if isinstance(message.get("usage"), Mapping) else {}
        events.append(("message_delta", {"type": "message_delta", "delta": {"stop_reason": message.get("stop_reason", "end_turn"), "stop_sequence": None}, "usage": usage}))
        events.append(("message_stop", {"type": "message_stop"}))
        return events
    raise ConfigError(f"Unsupported gateway protocol: {protocol}")


class _GatewayServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], config: GatewayConfig):
        super().__init__(address, _GatewayHandler)
        self.config = config


def serve_gateway(config: GatewayConfig) -> None:
    """Run the local gateway until interrupted."""
    config.validate()
    server = _GatewayServer((config.host, config.port), config)
    try:
        print(f"MyAgent protocol gateway listening on http://{config.host}:{config.port}", flush=True)
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()

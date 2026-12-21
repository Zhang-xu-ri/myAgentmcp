from __future__ import annotations

"""Conservative NestJS event-emitter decorator extraction.

``@OnEvent('name')`` is a common NestJS event boundary.  It is useful for a
task relationship graph only when the event name is a literal and the
decorator is attached to a concrete class method.  This module never imports
or executes Nest code and keeps dynamic decorator arguments unresolved.
"""

from dataclasses import dataclass
import re
from typing import Mapping

from myagent.nestjs_modules import _mask_non_code, _matching


@dataclass(frozen=True)
class NestEventHandler:
    class_name: str
    method_name: str
    event_name: str
    file_path: str
    file_hash: str
    line: int


_IDENTIFIER = r"[A-Za-z_$][\w$]*"
_CLASS = re.compile(rf"\bclass\s+({_IDENTIFIER})\b")
_DECORATOR_CALL = re.compile(r"@OnEvent\s*\((?P<body>[^)]*)\)", re.DOTALL)
_METHOD = re.compile(
    rf"(?:(?:public|private|protected|static|async|readonly|override|get|set|abstract)\s+)*"
    rf"(?P<name>{_IDENTIFIER})\s*(?:<[^>{{}}]*>\s*)?\([^;{{}}]*\)"
    rf"(?:\s*:\s*[^{{}}]+)?\s*\{{"
)
_LITERAL = re.compile(r"^\s*(['\"])(?P<event>[^'\"]+)\1\s*$", re.DOTALL)


def _line(source: str, offset: int) -> int:
    return source.count("\n", 0, offset) + 1


def extract_nest_event_handlers(
    sources: Mapping[str, tuple[str, str]],
) -> tuple[tuple[NestEventHandler, ...], dict[str, tuple[str, ...]]]:
    """Extract literal ``@OnEvent`` method handlers from TypeScript files."""

    handlers: list[NestEventHandler] = []
    diagnostics: dict[str, list[str]] = {}
    for path, (source, file_hash) in sorted(sources.items()):
        masked = _mask_non_code(source)
        for class_match in _CLASS.finditer(masked):
            open_brace = masked.find("{", class_match.end())
            if open_brace < 0:
                continue
            close_brace = _matching(masked, open_brace, "{", "}")
            if close_brace is None:
                diagnostics.setdefault(path, []).append(
                    f"class {class_match.group(1)} has an unbalanced body"
                )
                continue
            class_name = class_match.group(1)
            for decorator in _DECORATOR_CALL.finditer(masked, open_brace + 1, close_brace):
                # The broader scan is intentionally bounded to the class body;
                # a non-literal argument is an investigation boundary.
                # ``masked`` intentionally removes string payloads; recover
                # the literal from the original source using the same offsets.
                literal = _LITERAL.fullmatch(
                    source[decorator.start("body") : decorator.end("body")]
                )
                if literal is None:
                    diagnostics.setdefault(path, []).append(
                        f"class {class_name} has a dynamic or unsupported OnEvent decorator"
                    )
                    continue
                method = _METHOD.search(masked, decorator.end(), close_brace)
                if method is None:
                    diagnostics.setdefault(path, []).append(
                        f"class {class_name} OnEvent decorator is not attached to a method"
                    )
                    continue
                handlers.append(
                    NestEventHandler(
                        class_name=class_name,
                        method_name=method.group("name"),
                        event_name=literal.group("event"),
                        file_path=path,
                        file_hash=file_hash,
                        line=_line(source, decorator.start()),
                    )
                )
    return (
        tuple(dict.fromkeys(handlers)),
        {
            path: tuple(dict.fromkeys(messages))
            for path, messages in diagnostics.items()
        },
    )

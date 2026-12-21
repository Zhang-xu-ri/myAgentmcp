from __future__ import annotations

"""Conservative static handling for NestJS application-wide route prefixes.

NestJS controller decorators are parsed by the language analyzers at the file
level.  The application bootstrap can then change the public URL of every
controller with ``app.setGlobalPrefix('api')``.  This module intentionally only
materializes that relationship when the prefix is a literal and unambiguous;
it never imports or executes the indexed project.
"""

from dataclasses import dataclass
import re
from typing import Mapping

from myagent.relationship_inference import join_api_paths


@dataclass(frozen=True)
class NestGlobalPrefix:
    path: str
    file_path: str
    file_hash: str
    line: int


_IDENTIFIER_RE = re.compile(r"[A-Za-z_$][\w$]*")
_CONTROLLER_DECORATOR_RE = re.compile(
    r"^\s*@(?:[A-Za-z_$][\w$]*\.)?Controller\s*\(", re.IGNORECASE
)


def has_nest_controller_decorator(source: str) -> bool:
    """Detect a real line-start controller decorator, ignoring comments."""

    in_block_comment = False
    for raw_line in source.splitlines():
        line = raw_line
        if in_block_comment:
            end = line.find("*/")
            if end < 0:
                continue
            line = line[end + 2:]
            in_block_comment = False
        while "/*" in line:
            start = line.find("/*")
            end = line.find("*/", start + 2)
            if end < 0:
                line = line[:start]
                in_block_comment = True
                break
            line = line[:start] + line[end + 2:]
        line = line.split("//", 1)[0]
        if _CONTROLLER_DECORATOR_RE.search(line):
            return True
    return False


def _prefix_calls(source: str) -> tuple[tuple[int, str | None], ...]:
    """Scan code tokens without treating comments or string payloads as code."""

    results: list[tuple[int, str | None]] = []
    index = 0
    line = 1
    length = len(source)
    while index < length:
        character = source[index]
        if character == "\n":
            line += 1
            index += 1
            continue
        if source.startswith("//", index):
            newline = source.find("\n", index + 2)
            if newline < 0:
                break
            index = newline
            continue
        if source.startswith("/*", index):
            end = source.find("*/", index + 2)
            if end < 0:
                break
            line += source[index:end + 2].count("\n")
            index = end + 2
            continue
        if character in {"'", '"', "`"}:
            quote = character
            index += 1
            while index < length:
                if source[index] == "\\":
                    index += 2
                    continue
                if source[index] == quote:
                    index += 1
                    break
                if source[index] == "\n":
                    line += 1
                index += 1
            continue
        match = _IDENTIFIER_RE.match(source, index)
        if not match:
            index += 1
            continue
        name = match.group(0)
        if name.casefold() != "setglobalprefix":
            index = match.end()
            continue
        cursor = match.end()
        while cursor < length and source[cursor].isspace():
            if source[cursor] == "\n":
                line += 1
            cursor += 1
        if cursor >= length or source[cursor] != "(":
            index = match.end()
            continue
        cursor += 1
        while cursor < length and source[cursor].isspace():
            if source[cursor] == "\n":
                line += 1
            cursor += 1
        call_line = line
        if cursor >= length or source[cursor] not in {"'", '"'}:
            results.append((call_line, None))
            index = match.end()
            continue
        quote = source[cursor]
        cursor += 1
        value_start = cursor
        escaped = False
        while cursor < length:
            current = source[cursor]
            if escaped:
                escaped = False
            elif current == "\\":
                escaped = True
            elif current == quote:
                break
            elif current == "\n":
                line += 1
            cursor += 1
        if cursor >= length or source[cursor] != quote:
            results.append((call_line, None))
            index = match.end()
            continue
        value = source[value_start:cursor]
        cursor += 1
        while cursor < length and source[cursor].isspace():
            if source[cursor] == "\n":
                line += 1
            cursor += 1
        if cursor >= length or source[cursor] != ")":
            # Options such as ``exclude`` alter the effective route set and
            # are intentionally left for investigation instead of guessed.
            results.append((call_line, None))
        else:
            results.append((call_line, value))
        index = cursor + 1 if cursor < length else length
    return tuple(results)


def nest_global_prefixes(
    sources: Mapping[str, tuple[str, str]],
) -> tuple[tuple[NestGlobalPrefix, ...], dict[str, tuple[str, ...]]]:
    """Return literal NestJS global prefixes and fail-closed diagnostics.

    A source file may contain several calls (for example, a bootstrap test).
    Those are only usable when they all agree on the same literal.  Any
    dynamic call is an investigation boundary, and an agreeing literal does
    not hide a dynamic call in another file.
    """

    candidates: list[NestGlobalPrefix] = []
    diagnostics: dict[str, list[str]] = {}
    for path, value in sorted(sources.items()):
        source, file_hash = value
        for line_number, value_text in _prefix_calls(source):
            if value_text is None:
                diagnostics.setdefault(path, []).append(
                    "setGlobalPrefix has a non-literal or unsupported argument"
                )
                continue
            candidates.append(
                NestGlobalPrefix(
                    path=join_api_paths("", value_text),
                    file_path=path,
                    file_hash=file_hash,
                    line=line_number,
                )
            )

    distinct = {item.path for item in candidates}
    if len(distinct) > 1:
        for item in candidates:
            diagnostics.setdefault(item.file_path, []).append(
                "multiple conflicting literal NestJS global prefixes are ambiguous"
            )
        return (), {path: tuple(dict.fromkeys(messages)) for path, messages in diagnostics.items()}
    if any(messages for messages in diagnostics.values()):
        return (), {path: tuple(dict.fromkeys(messages)) for path, messages in diagnostics.items()}
    return tuple(candidates), {path: tuple(dict.fromkeys(messages)) for path, messages in diagnostics.items()}


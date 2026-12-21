from __future__ import annotations

"""Conservative static extraction of NestJS ``@Module`` registrations.

Nest's module graph is expressed in decorator metadata rather than ordinary
calls.  This module extracts only literal arrays of identifiers and leaves
dynamic metadata as an explicit investigation diagnostic.  It never imports
or executes the indexed project.
"""

from dataclasses import dataclass
import re
from typing import Mapping


@dataclass(frozen=True)
class NestModuleRegistration:
    module_name: str
    target_name: str
    category: str
    file_path: str
    file_hash: str
    line: int


@dataclass(frozen=True)
class NestModuleMetadata:
    module_name: str
    file_path: str
    file_hash: str
    line: int
    registrations: tuple[NestModuleRegistration, ...]


_IDENTIFIER = r"[A-Za-z_$][\w$]*"
_MODULE_DECORATOR = re.compile(rf"@\s*Module\s*\(", re.IGNORECASE)
_CLASS_DECLARATION = re.compile(
    rf"\b(?:export\s+)?(?:default\s+)?class\s+({_IDENTIFIER})\b"
)
_PROPERTY = re.compile(rf"\b(imports|controllers|providers|exports)\s*:")
_IDENTIFIER_PATH = re.compile(rf"^{_IDENTIFIER}(?:\s*\.\s*{_IDENTIFIER})*$")


def _mask_non_code(source: str) -> str:
    """Mask comments and string payloads while preserving line/column offsets."""

    result = list(source)
    index = 0
    quote = ""
    escaped = False
    length = len(source)
    while index < length:
        char = source[index]
        if quote:
            if char == "\n":
                result[index] = "\n"
            else:
                result[index] = " "
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
            index += 1
            continue
        if char in {"'", '"', "`"}:
            quote = char
            result[index] = " "
            index += 1
            continue
        if char == "/" and index + 1 < length:
            next_char = source[index + 1]
            if next_char == "/":
                result[index] = result[index + 1] = " "
                index += 2
                while index < length and source[index] != "\n":
                    result[index] = " "
                    index += 1
                continue
            if next_char == "*":
                result[index] = result[index + 1] = " "
                index += 2
                while index < length:
                    result[index] = "\n" if source[index] == "\n" else " "
                    if (
                        source[index] == "*"
                        and index + 1 < length
                        and source[index + 1] == "/"
                    ):
                        result[index + 1] = " "
                        index += 2
                        break
                    index += 1
                continue
        index += 1
    return "".join(result)


def _matching(masked: str, start: int, opening: str, closing: str) -> int | None:
    depth = 0
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack: list[str] = []
    for index in range(start, len(masked)):
        char = masked[index]
        if char in pairs:
            stack.append(char)
        elif char in pairs.values():
            if not stack or pairs[stack[-1]] != char:
                return None
            opening_char = stack.pop()
            if index == start:
                return index if opening_char == opening else None
            if not stack and opening_char == opening and char == closing:
                return index
    return None


def _line(source: str, offset: int) -> int:
    return source.count("\n", 0, offset) + 1


def _top_level_properties(masked: str, body_start: int, body_end: int):
    """Yield metadata properties whose key is at the decorator object level."""

    depth = 0
    index = body_start + 1
    while index < body_end:
        char = masked[index]
        if char in "([{":
            depth += 1
            index += 1
            continue
        if char in ")]}":
            depth = max(0, depth - 1)
            index += 1
            continue
        if depth == 0:
            match = _PROPERTY.match(masked, index)
            if match:
                yield match
                index = match.end()
                continue
        index += 1


def _split_array_items(masked: str, start: int, end: int) -> tuple[tuple[int, int], ...]:
    items: list[tuple[int, int]] = []
    item_start = start + 1
    stack: list[str] = []
    pairs = {"(": ")", "[": "]", "{": "}"}
    for index in range(start + 1, end):
        char = masked[index]
        if char in pairs:
            stack.append(char)
        elif char in pairs.values() and stack and pairs[stack[-1]] == char:
            stack.pop()
        elif char == "," and not stack:
            if masked[item_start:index].strip():
                items.append((item_start, index))
            item_start = index + 1
    if masked[item_start:end].strip():
        items.append((item_start, end))
    return tuple(items)


def extract_nest_modules(
    sources: Mapping[str, tuple[str, str]],
) -> tuple[tuple[NestModuleMetadata, ...], dict[str, tuple[str, ...]]]:
    """Extract literal Nest module registrations and fail-closed diagnostics."""

    metadata: list[NestModuleMetadata] = []
    diagnostics: dict[str, list[str]] = {}
    for path, (source, file_hash) in sorted(sources.items()):
        masked = _mask_non_code(source)
        for decorator in _MODULE_DECORATOR.finditer(masked):
            registrations: list[NestModuleRegistration] = []
            open_paren = masked.find("(", decorator.start(), decorator.end())
            close_paren = _matching(masked, open_paren, "(", ")") if open_paren >= 0 else None
            if close_paren is None:
                diagnostics.setdefault(path, []).append("@Module metadata has unbalanced parentheses")
                continue
            object_start = masked.find("{", open_paren + 1, close_paren)
            if object_start < 0:
                diagnostics.setdefault(path, []).append("@Module metadata is not a static object")
                continue
            object_end = _matching(masked, object_start, "{", "}")
            if object_end is None or object_end > close_paren:
                diagnostics.setdefault(path, []).append("@Module metadata has an unbalanced object")
                continue
            class_match = _CLASS_DECLARATION.search(masked, close_paren + 1)
            if class_match is None or class_match.start() > min(len(masked), close_paren + 5000):
                diagnostics.setdefault(path, []).append("@Module decorator is not followed by a class declaration")
                continue
            module_name = class_match.group(1)
            module_line = _line(source, class_match.start())
            matched_properties: set[str] = set()
            for property_match in _top_level_properties(masked, object_start, object_end):
                category = property_match.group(1).lower()
                matched_properties.add(category)
                value_start = property_match.end()
                while value_start < object_end and masked[value_start].isspace():
                    value_start += 1
                if value_start >= object_end or masked[value_start] != "[":
                    diagnostics.setdefault(path, []).append(
                        f"@Module {category} metadata is dynamic or not an array"
                    )
                    continue
                value_end = _matching(masked, value_start, "[", "]")
                if value_end is None or value_end > object_end:
                    diagnostics.setdefault(path, []).append(
                        f"@Module {category} metadata has an unbalanced array"
                    )
                    continue
                for item_start, item_end in _split_array_items(masked, value_start, value_end):
                    target_name = masked[item_start:item_end].strip()
                    target_name = re.sub(r"\s*\.\s*", ".", target_name)
                    if not _IDENTIFIER_PATH.fullmatch(target_name):
                        diagnostics.setdefault(path, []).append(
                            f"@Module {category} entry is dynamic or unsupported"
                        )
                        continue
                    registrations.append(
                        NestModuleRegistration(
                            module_name=module_name,
                            target_name=target_name,
                            category=category,
                            file_path=path,
                            file_hash=file_hash,
                            line=_line(source, item_start),
                        )
                    )
            # Shorthand metadata such as ``@Module({ controllers })`` is a
            # variable lookup, not a literal array. Keep it visible as an
            # investigation boundary instead of silently treating the module
            # as having no registrations.
            object_text = masked[object_start + 1 : object_end]
            for category in ("imports", "controllers", "providers", "exports"):
                if category in matched_properties:
                    continue
                if re.search(rf"\b{category}\b", object_text):
                    diagnostics.setdefault(path, []).append(
                        f"@Module {category} metadata is dynamic or not an array"
                    )
            if registrations:
                metadata.append(
                    NestModuleMetadata(
                        module_name=registrations[0].module_name,
                        file_path=path,
                        file_hash=file_hash,
                        line=_line(source, decorator.start()),
                        registrations=tuple(registrations),
                    )
                )
    normalized = {
        path: tuple(dict.fromkeys(messages))
        for path, messages in diagnostics.items()
    }
    return tuple(metadata), normalized


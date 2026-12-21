from __future__ import annotations

"""Conservative NestJS constructor-injection relationship extraction.

Nest controllers and providers commonly call a dependency through a property
such as ``this.paymentService.confirm()``.  The language analyzers can see the
call syntax, but the property type is the evidence that binds it to the
cross-file service method.  This module extracts only explicit TypeScript
constructor/field annotations and never executes decorators or project code.
"""

from dataclasses import dataclass
import re
from typing import Mapping

from myagent.nestjs_modules import _mask_non_code, _matching


@dataclass(frozen=True)
class NestInjection:
    class_name: str
    property_name: str
    type_name: str
    file_path: str
    file_hash: str
    line: int


_IDENTIFIER = r"[A-Za-z_$][\w$]*"
_CLASS = re.compile(rf"\bclass\s+({_IDENTIFIER})\b")
_CONSTRUCTOR = re.compile(r"\bconstructor\s*\(")
_FIELD = re.compile(
    rf"(?:^|[;{{}}])\s*(?:(?:public|private|protected|readonly|declare|static|override)\s+)*"
    rf"(?P<name>{_IDENTIFIER})\s*[!?]?\s*:\s*(?P<type>[^;=,\n]+)"
)
_PARAM = re.compile(
    rf"(?P<name>{_IDENTIFIER})\s*[!?]?\s*:\s*(?P<type>[^=]+)"
)
_ASSIGNMENT = re.compile(
    rf"\bthis\s*\.\s*(?P<property>{_IDENTIFIER})\s*=\s*(?P<parameter>{_IDENTIFIER})\b"
)


def _line(source: str, offset: int) -> int:
    return source.count("\n", 0, offset) + 1


def _split_parameters(masked: str, start: int, end: int) -> tuple[tuple[int, int], ...]:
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


def _clean_type(value: str) -> str:
    value = value.strip()
    value = re.sub(r"\s+as\s+const\s*$", "", value)
    value = value.rstrip("?!")
    value = re.sub(r"\s*\[\s*\]\s*$", "", value)
    # Generic wrappers are not a proof of the wrapped runtime dependency.
    if "<" in value or "|" in value or "&" in value:
        return ""
    return re.sub(r"\s*\.\s*", ".", value)


def extract_nest_injections(
    sources: Mapping[str, tuple[str, str]],
) -> tuple[tuple[NestInjection, ...], dict[str, tuple[str, ...]]]:
    """Extract explicit class property/constructor parameter type bindings."""

    result: list[NestInjection] = []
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
            bindings: dict[str, tuple[str, int]] = {}
            body_start, body_end = open_brace + 1, close_brace
            body_text = masked[body_start:body_end]
            for field in _FIELD.finditer(body_text):
                property_name = field.group("name")
                type_name = _clean_type(field.group("type"))
                if type_name:
                    bindings[property_name] = (
                        type_name,
                        _line(source, body_start + field.start("type")),
                    )
            constructor = _CONSTRUCTOR.search(masked, body_start, body_end)
            if constructor is None:
                continue
            open_paren = masked.find("(", constructor.start(), constructor.end())
            close_paren = _matching(masked, open_paren, "(", ")")
            if close_paren is None or close_paren > body_end:
                diagnostics.setdefault(path, []).append(
                    f"class {class_name} constructor has unbalanced parameters"
                )
                continue
            parameter_types: dict[str, str] = {}
            for item_start, item_end in _split_parameters(masked, open_paren, close_paren):
                raw = source[item_start:item_end].strip()
                if not raw:
                    continue
                parameter_match = _PARAM.search(masked[item_start:item_end])
                if not parameter_match:
                    continue
                parameter_name = parameter_match.group("name")
                type_name = _clean_type(parameter_match.group("type"))
                if not type_name:
                    continue
                parameter_types[parameter_name] = type_name
                if re.match(
                    rf"^\s*(?:(?:public|private|protected|readonly|override)\s+)+{re.escape(parameter_name)}\b",
                    masked[item_start:item_end],
                ):
                    bindings[parameter_name] = (
                        type_name,
                        _line(source, item_start),
                    )
            constructor_body_start = masked.find("{", close_paren, body_end)
            if constructor_body_start < 0:
                continue
            constructor_body_end = _matching(masked, constructor_body_start, "{", "}")
            if constructor_body_end is None or constructor_body_end > body_end:
                diagnostics.setdefault(path, []).append(
                    f"class {class_name} constructor body has an unbalanced block"
                )
                continue
            constructor_body = masked[constructor_body_start:constructor_body_end]
            for assignment in _ASSIGNMENT.finditer(constructor_body):
                parameter = assignment.group("parameter")
                type_name = parameter_types.get(parameter)
                if not type_name:
                    continue
                bindings[assignment.group("property")] = (
                    type_name,
                    _line(source, constructor_body_start + assignment.start()),
                )
            for property_name, (type_name, line) in bindings.items():
                result.append(
                    NestInjection(
                        class_name=class_name,
                        property_name=property_name,
                        type_name=type_name,
                        file_path=path,
                        file_hash=file_hash,
                        line=line,
                    )
                )
    return (
        tuple(
            dict.fromkeys(
                result,
            )
        ),
        {
            path: tuple(dict.fromkeys(messages))
            for path, messages in diagnostics.items()
        },
    )


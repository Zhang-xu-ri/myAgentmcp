"""Locate Vue script regions and template expressions without native grammars.

Offsets refer to the original SFC. Template locals stay separate from script
bindings so a loop item or slot prop cannot masquerade as component state.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import html
from html.parser import HTMLParser
import re


@dataclass(frozen=True)
class TemplateExpression:
    expression: str
    line: int
    model: bool
    shadowed: frozenset[str]
    source_line_starts: tuple[int, ...] = ()
    event_attribute: str = ""
    attribute_line: int = 0
    attribute_column: int = 0
    component_tag: str = ""

    def line_at(self, offset: int) -> int:
        return self.line + bisect_right(self.source_line_starts, offset)


@dataclass(frozen=True)
class VueSource:
    script_code: str
    setup_code: str
    expressions: tuple[TemplateExpression, ...]
    component_tags: tuple[str, ...] = ()


def inline_event_handler_name(observation: TemplateExpression) -> str:
    event = re.sub(r"[^A-Za-z0-9_$]", "_", observation.event_attribute)
    return f"__vue_inline_event_{observation.attribute_line}_{observation.attribute_column}_{event}"


@dataclass(frozen=True)
class TemplateEventBody:
    code: str
    shadowed: frozenset[str]
    closure: bool
    mutated: frozenset[str]


def _mask_method_object_declarations(code: str) -> tuple[str, set[str]]:
    """Hide unevaluated methods in a narrowly proven object declaration.

    Only plain static method keys are accepted. Initializer calls, computed
    keys, spreads and other declarations stay visible and remain unsupported.
    """
    from myagent.code_index import _javascript_fallback_group_ends

    locals_: set[str] = set()
    ends = _javascript_fallback_group_ends(code)
    declaration = rf"\b(?:const|let|var)\s+({_IDENTIFIER})\s*=\s*\{{"
    while match := re.search(declaration, code):
        opening = match.end() - 1
        closing = ends.get(opening)
        if closing is None or not re.match(r"\s*(?:;|$)", code[closing + 1:]):
            break
        position = opening + 1
        methods = True
        while position < closing:
            while position < closing and code[position].isspace():
                position += 1
            if position == closing:
                break
            method = re.match(rf"(?:async\s+)?{_IDENTIFIER}\s*\(", code[position:closing])
            if method is None:
                methods = False
                break
            parameters_end = ends.get(position + method.end() - 1)
            if parameters_end is None:
                methods = False
                break
            body_start = parameters_end + 1
            while body_start < closing and code[body_start].isspace():
                body_start += 1
            body_end = ends.get(body_start)
            if code[body_start:body_start + 1] != "{" or body_end is None or body_end >= closing:
                methods = False
                break
            position = body_end + 1
            while position < closing and code[position].isspace():
                position += 1
            if position < closing:
                if code[position] != ",":
                    methods = False
                    break
                position += 1
        if not methods:
            break
        locals_.add(match.group(1))
        code = code[:match.start()] + re.sub(r"[^\n\r]", " ", code[match.start():closing + 1]) + code[closing + 1:]
    return code, locals_


def template_event_body(expression: str, shadowed: frozenset[str] = frozenset()) -> TemplateEventBody | None:
    """Expose a direct expression or one simple invoked-by-Vue arrow body.

    Masking keeps source offsets intact. Nested functions and unsupported
    parameter patterns remain unknown instead of borrowing setup bindings.
    """
    from myagent.code_index import _mask_vue_expression

    code = _mask_vue_expression(expression)
    if code is None or "*" in shadowed:
        return None
    locals_ = set(shadowed) | {"$event"}
    arrow = re.match(rf"\s*(?:async\s+)?({_IDENTIFIER}|\([^()]*\))\s*=>", code)
    if arrow:
        parameters = arrow.group(1).strip()
        if parameters.startswith("("):
            parameters = parameters[1:-1].strip()
        names = [name.strip() for name in parameters.split(",")] if parameters else []
        if any(not re.fullmatch(_IDENTIFIER, name) for name in names) or len(names) != len(set(names)):
            return None
        locals_.update(names)
        # Preserve physical and decoded-newline coordinates for evidence.
        code = re.sub(r"[^\n\r]", " ", code[:arrow.end()]) + code[arrow.end():]
    code, object_locals = _mask_method_object_declarations(code)
    locals_.update(object_locals)
    if re.search(r"=>|\b(?:function|class|const|let|var|catch|with)\b|\)\s*\{", code):
        return None
    mutated = {match.group(1) for match in re.finditer(
        rf"(?<![\w$.])({_IDENTIFIER})(?:\s*\.\s*{_IDENTIFIER})*\s*"
        r"(?:(?:\*\*|>>>|<<|>>|&&|\|\||\?\?|[+\-*/%&|^])=|=(?!=|>)|\+\+|--)", code,
    )}
    mutated.update(match.group(1) for match in re.finditer(rf"(?:\+\+|--)\s*({_IDENTIFIER})", code))
    return TemplateEventBody(code, frozenset(locals_), arrow is not None, frozenset(mutated))


def template_event_targets(expression: str, shadowed: frozenset[str] = frozenset()) -> tuple[str, ...]:
    from myagent.code_index import _explicit_event_call_targets

    body = template_event_body(expression, shadowed)
    if body is None:
        return ()
    # A closure returning a handler or a bound function never calls it.
    return tuple(target for target in _explicit_event_call_targets(body.code, allow_reference=not body.closure)
                 if target.partition(".")[0] not in body.shadowed | body.mutated)


_VOID_TAGS = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
    "meta", "param", "source", "track", "wbr",
})
_ATTRIBUTE = re.compile(
    r'''([^\s"'<>/=]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+)))?'''
)
_IDENTIFIER = r"[A-Za-z_$][\w$]*"


def _expression(
    source: str, line: int, model: bool, shadowed: frozenset[str],
    *, event_attribute: str = "", attribute_line: int = 0, attribute_column: int = 0,
    component_tag: str = "",
) -> TemplateExpression:
    # Decode each physical source line separately. An encoded newline such
    # as &#10; changes the expression, but must not change its evidence line.
    parts = [html.unescape(part) for part in source.split("\n")]
    line_starts: list[int] = []
    offset = 0
    for part in parts[:-1]:
        offset += len(part) + 1
        line_starts.append(offset)
    return TemplateExpression(
        "\n".join(parts), line, model, shadowed, tuple(line_starts),
        event_attribute, attribute_line, attribute_column, component_tag,
    )


def _local_names(pattern: str) -> frozenset[str]:
    pattern = pattern.strip()
    if re.fullmatch(_IDENTIFIER, pattern):
        return frozenset({pattern})
    if pattern.startswith("(") and pattern.endswith(")"):
        items = [part.strip() for part in pattern[1:-1].split(",")]
    elif pattern.startswith("{") and pattern.endswith("}"):
        items = []
        for part in pattern[1:-1].split(","):
            if not part.strip():
                continue
            pair = part.split(":")
            if len(pair) > 2 or not all(re.fullmatch(_IDENTIFIER, item.strip()) for item in pair):
                return frozenset({"*"})
            items.append(pair[-1].strip())
    else:
        return frozenset({"*"})
    if not items or not all(re.fullmatch(_IDENTIFIER, item) for item in items):
        return frozenset({"*"})
    return frozenset(items)


class _Scanner(HTMLParser):
    def __init__(self, source: str) -> None:
        super().__init__(convert_charrefs=False)
        self.source = source
        self.line_offsets = [0]
        self.line_offsets.extend(match.end() for match in re.finditer("\n", source))
        self.frames: list[tuple[str, frozenset[str], bool]] = []
        self.script_start: tuple[int, bool] | None = None
        self.scripts: list[tuple[int, int, bool]] = []
        self.expressions: list[TemplateExpression] = []
        self.component_tags: list[str] = []
        self.text_parts: list[str] = []
        self.text_line = 0

    def _offset(self) -> int:
        line, column = self.getpos()
        return self.line_offsets[line - 1] + column

    def _flush(self) -> None:
        if self.text_parts and self.frames and not self.frames[-1][2]:
            data = "".join(self.text_parts)
            for match in re.finditer(r"{{(.*?)}}", data, re.DOTALL):
                self.expressions.append(_expression(
                    match.group(1),
                    self.text_line + data.count("\n", 0, match.start(1)),
                    False, self.frames[-1][1],
                ))
        self.text_parts = []

    def _start(self, tag: str, attrs, *, closed: bool) -> None:
        self._flush()
        raw = self.get_starttag_text()
        if not self.frames:
            if tag == "script" and not closed:
                self.script_start = (self._offset() + len(raw), any(name == "setup" for name, _ in attrs))
            if tag != "template":
                return
        parent_shadowed = self.frames[-1][1] if self.frames else frozenset()
        pre = (self.frames[-1][2] if self.frames else False) or any(name == "v-pre" for name, _ in attrs)
        opening = re.match(r"<[\w:-]+", raw)
        if opening is None:
            return
        literal_tag = opening.group()[1:]
        if (not pre and ("-" in literal_tag or any(char.isupper() for char in literal_tag))
                and literal_tag.lower() != "component"):
            self.component_tags.append(literal_tag)
        attributes: list[tuple[str, str, int, int, int]] = []
        for match in _ATTRIBUTE.finditer(raw, opening.end()):
            value_group = next((i for i in (2, 3, 4) if match.group(i) is not None), None)
            if value_group is not None:
                prefix = raw[:match.start(1)]
                attributes.append((
                    match.group(1), match.group(value_group),
                    self.getpos()[0] + raw.count("\n", 0, match.start(value_group)),
                    self.getpos()[0] + prefix.count("\n"),
                    len(prefix.rsplit("\n", 1)[-1]) if "\n" in prefix else self.getpos()[1] + len(prefix),
                ))
        loop_shadowed = set(parent_shadowed)
        slot_shadowed: set[str] = set()
        for name, expression, line, _attribute_line, _attribute_column in attributes:
            if name == "v-for":
                loop = re.fullmatch(r"\s*(.*?)\s+(?:in|of)\s+(.+)\s*", expression, re.DOTALL)
                if loop:
                    if not pre:
                        self.expressions.append(_expression(
                            loop.group(2), line + expression.count("\n", 0, loop.start(2)),
                            False, parent_shadowed,
                        ))
                    loop_shadowed.update(_local_names(html.unescape(loop.group(1))))
                else:
                    loop_shadowed.add("*")
            elif name == "v-slot" or name.startswith(("v-slot:", "#")):
                slot_shadowed.update(_local_names(html.unescape(expression)))
        if not pre:
            for name, expression, line, attribute_line, attribute_column in attributes:
                model = name == "v-model" or name.startswith(("v-model.", "v-model:"))
                event = name.startswith(("@", "v-on:"))
                if model or event or name.startswith((":", "v-bind:")) or name in {
                    "v-bind", "v-if", "v-else-if", "v-show", "v-text", "v-html",
                }:
                    # Vue 3 evaluates v-if before v-for on the same element.
                    # Slot parameters belong to slot content, not the
                    # component's own prop expressions.
                    shadowed = parent_shadowed if name in {"v-if", "v-else-if"} else frozenset(loop_shadowed)
                    self.expressions.append(_expression(
                        expression, line, model, shadowed,
                        event_attribute=name if event else "",
                        attribute_line=attribute_line, attribute_column=attribute_column,
                        component_tag=opening.group()[1:],
                    ))
        literal_tag = opening.group()[1:]
        if not closed and not (tag in _VOID_TAGS and literal_tag == tag):
            self.frames.append((tag, frozenset(loop_shadowed | slot_shadowed), pre))

    def handle_starttag(self, tag: str, attrs) -> None:
        self._start(tag, attrs, closed=False)

    def handle_startendtag(self, tag: str, attrs) -> None:
        self._start(tag, attrs, closed=True)

    def handle_endtag(self, tag: str) -> None:
        self._flush()
        if tag == "script" and self.script_start is not None:
            start, setup = self.script_start
            self.scripts.append((start, self._offset(), setup))
            self.script_start = None
        for index in range(len(self.frames) - 1, -1, -1):
            if self.frames[index][0] == tag:
                del self.frames[index:]
                break

    def handle_data(self, data: str) -> None:
        if self.frames:
            if not self.text_parts:
                self.text_line = self.getpos()[0]
            self.text_parts.append(data)

    def handle_entityref(self, name: str) -> None:
        self.handle_data("&" + name + ";")

    def handle_charref(self, name: str) -> None:
        self.handle_data("&#" + name + ";")

    def handle_comment(self, data: str) -> None:
        self._flush()


def vue_source(source: str) -> VueSource:
    scanner = _Scanner(source)
    scanner.feed(source)
    scanner.close()
    scanner._flush()
    script = ["\n" if char == "\n" else " " for char in source]
    setup = list(script)
    for start, end, is_setup in scanner.scripts:
        script[start:end] = source[start:end]
        if is_setup:
            setup[start:end] = source[start:end]
    return VueSource(
        "".join(script), "".join(setup), tuple(scanner.expressions),
        tuple(scanner.component_tags),
    )

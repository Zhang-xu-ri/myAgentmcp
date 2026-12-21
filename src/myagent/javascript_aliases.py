from __future__ import annotations

from dataclasses import replace
import re
from typing import Mapping

from myagent.index_records import EdgeRecord, SymbolRecord


def vue_options_api_method_bindings(
    source: str,
    symbols: tuple[SymbolRecord, ...] | list[SymbolRecord],
    module: str,
    reference_targets: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return unambiguous Vue Options API template-handler bindings.

    A template handler such as ``@click=\"save\"`` is not a JavaScript lexical
    reference.  In an Options API component it can nevertheless refer to the
    method declared inside ``methods: { ... }``.  Only a statically bounded
    methods object and a direct method symbol in the same module are accepted;
    setup functions, dynamic keys, and duplicate method names stay unresolved.
    """

    masked = _mask_javascript_non_code(source)
    imported_targets = {
        str(name): str(target)
        for name, target in (reference_targets or {}).items()
        if str(name).strip() and str(target).strip()
    }
    candidates: dict[str, set[str]] = {}
    method_counts: dict[str, int] = {}
    property_targets: dict[str, set[str]] = {}
    property_counts: dict[str, int] = {}
    search_from = 0
    while True:
        match = re.search(r"\bmethods\s*:\s*\{", masked[search_from:])
        if match is None:
            break
        opening = search_from + match.end() - 1
        closing = _balanced_javascript_group_end(masked, opening)
        if closing is None:
            break
        block = masked[opening + 1 : closing]
        for method in re.finditer(
            r"(?:^|[;{},])\s*(?:async\s+|get\s+|set\s+)*"
            r"([A-Za-z_$][\w$]*)\s*\([^()]*\)\s*\{",
            block,
        ):
            name = method.group(1)
            candidates.setdefault(name, set())
            method_counts[name] = method_counts.get(name, 0) + 1
        # Vue also accepts a statically named function reference in the
        # options object, for example ``methods: { onPaid }`` or
        # ``methods: { onPaid: persistPayment }``.  Only inspect top-level
        # property segments; nested objects remain conservative evidence and
        # are handled by the existing duplicate method guard above.
        for segment in _top_level_object_segments(block):
            binding = _static_options_method_reference(segment)
            if binding is None:
                continue
            name, target_name = binding
            property_counts[name] = property_counts.get(name, 0) + 1
            property_targets.setdefault(name, set()).add(target_name)
        search_from = closing

    if not candidates and not property_targets:
        return {}
    prefix = f"{module}."
    bindings: dict[str, str] = {}
    for symbol in symbols:
        qualified = str(symbol.qualified_name)
        if (
            symbol.kind not in {"function", "method"}
            or not qualified.startswith(prefix)
        ):
            continue
        suffix = qualified[len(prefix) :]
        if "." in suffix or not re.fullmatch(r"[A-Za-z_$][\w$]*", suffix):
            continue
        if suffix in candidates:
            candidates[suffix].add(qualified)
    for name, target_names in property_targets.items():
        if property_counts.get(name, 0) != 1 or len(target_names) != 1:
            candidates.setdefault(name, set())
            method_counts[name] = max(method_counts.get(name, 0), 2)
            continue
        target_name = next(iter(target_names))
        target_qualified = imported_targets.get(target_name, f"{module}.{target_name}")
        if target_name in imported_targets:
            candidates.setdefault(name, set()).add(target_qualified)
            continue
        target_symbols = {
            str(symbol.qualified_name)
            for symbol in symbols
            if symbol.kind in {"function", "method"}
            and str(symbol.qualified_name) == target_qualified
        }
        if len(target_symbols) == 1:
            candidates.setdefault(name, set()).update(target_symbols)
        else:
            candidates.setdefault(name, set())
            method_counts[name] = max(method_counts.get(name, 0), 2)
    for name, targets in candidates.items():
        declaration_count = method_counts.get(name, 0) + property_counts.get(name, 0)
        if declaration_count != 1:
            bindings[name] = ""
        elif len(targets) == 1:
            bindings[name] = next(iter(targets))
        elif targets:
            # Duplicate declarations are intentionally authoritative shadowing.
            bindings[name] = ""
    return bindings


def _top_level_object_segments(block: str) -> tuple[str, ...]:
    """Split a masked object body without descending into nested values."""

    segments: list[str] = []
    start = 0
    stack: list[str] = []
    matching = {"{": "}", "(": ")", "[": "]"}
    inverse = {value: key for key, value in matching.items()}
    for index, character in enumerate(block):
        if character in matching:
            stack.append(character)
        elif character in inverse and stack and stack[-1] == inverse[character]:
            stack.pop()
        elif character in {",", ";"} and not stack:
            segment = block[start:index].strip()
            if segment:
                segments.append(segment)
            start = index + 1
    segment = block[start:].strip()
    if segment:
        segments.append(segment)
    return tuple(segments)


def _static_options_method_reference(segment: str) -> tuple[str, str] | None:
    """Return a static Options API key/reference pair, if fully explicit."""

    compact = segment.strip()
    if not compact or compact.startswith("..."):
        return None
    identifier = r"[A-Za-z_$][\w$]*"
    shorthand = re.fullmatch(rf"({identifier})", compact)
    if shorthand:
        return shorthand.group(1), shorthand.group(1)
    alias = re.fullmatch(rf"({identifier})\s*:\s*(?:async\s+)?({identifier})", compact)
    if alias:
        return alias.group(1), alias.group(2)
    named_function = re.fullmatch(
        rf"({identifier})\s*:\s*(?:async\s+)?function\s+({identifier})\s*\([^)]*\)\s*\{{.*\}}",
        compact,
        flags=re.DOTALL,
    )
    if named_function:
        return named_function.group(1), named_function.group(2)
    return None


def _balanced_javascript_group_end(source: str, start: int) -> int | None:
    if start >= len(source) or source[start] != "{":
        return None
    matching = {"{": "}", "(": ")", "[": "]"}
    stack: list[str] = []
    quote = ""
    escaped = False
    index = start
    while index < len(source):
        character = source[index]
        if quote:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == quote:
                quote = ""
            index += 1
            continue
        if character in {"'", '"', "`"}:
            quote = character
        elif character in matching:
            stack.append(character)
        elif character in matching.values():
            if not stack or matching[stack[-1]] != character:
                return None
            stack.pop()
            if not stack:
                return index
        index += 1
    return None


def _mask_javascript_non_code(source: str) -> str:
    """Blank comments and strings without consuming code on following lines."""

    line_terminators = "\r\n\u2028\u2029"
    result = list(source)
    quote = ""
    escaped = False
    block_comment = False
    line_comment = False
    index = 0
    while index < len(source):
        character = source[index]
        next_character = source[index + 1] if index + 1 < len(source) else ""
        if line_comment:
            if character in line_terminators:
                line_comment = False
            else:
                result[index] = " "
            index += 1
            continue
        if block_comment:
            if character == "*" and next_character == "/":
                result[index] = result[index + 1] = " "
                block_comment = False
                index += 2
                continue
            if character not in line_terminators:
                result[index] = " "
            index += 1
            continue
        if quote:
            if character not in line_terminators:
                result[index] = " "
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == quote:
                quote = ""
            index += 1
            continue
        if character in {"'", '"', "`"}:
            quote = character
            result[index] = " "
        elif character == "/" and next_character == "/":
            result[index] = result[index + 1] = " "
            line_comment = True
            index += 2
            continue
        elif character == "/" and next_character == "*":
            result[index] = result[index + 1] = " "
            block_comment = True
            index += 2
            continue
        index += 1
    return "".join(result)


def bound_reference_edges(
    edge: EdgeRecord,
    bindings: Mapping[str, str],
    *,
    unbound_destination: str | None = None,
) -> tuple[EdgeRecord, ...]:
    """Keep a local alias as evidence; traverse only its proven target.

    An empty binding records lexical shadowing or an unsupported return value.
    It is authoritative, including when an import or another repository symbol
    happens to have the same spelling.
    """
    root, separator, suffix = edge.dst_symbol.partition(".")
    if root not in bindings:
        return (replace(edge, dst_symbol=unbound_destination or edge.dst_symbol),)
    reference = replace(
        edge, provenance=f"{edge.provenance}:destructured-reference"
    )
    target = bindings[root]
    if not target:
        return (reference,)
    destination = f"{target}.{suffix}" if separator else target
    resolved = replace(
        edge,
        dst_symbol=destination,
        provenance=f"{edge.provenance}:destructured-binding:{edge.dst_symbol}",
    )
    return reference, resolved

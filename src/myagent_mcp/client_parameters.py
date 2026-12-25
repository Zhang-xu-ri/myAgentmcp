"""Bounded HTTP parameter witnesses from an already matched JS/TS call."""

import re
import time

from .javascript_flow import CALLABLES
from .javascript_parameters import _items, _walk


_MAX_FIELDS = 12
_MAX_EXPRESSION = 160
_MAX_PROPERTIES = 128
_REFERENCE = re.compile(r"[\w$]+(?:\.[\w$]+)*")
_SIMPLE = {"identifier", "shorthand_property_identifier", "string", "number", "true", "false", "null"}


def _span(node):
    return node.start_point.row + 1, node.end_point.row + 1


def _returned_argument(parent, owner):
    """A return in a different callback or before a finally is not a safe exit."""
    if parent.type != "arguments" or parent.parent.type != "call_expression":
        return False
    current = parent.parent.parent
    if current.type != "return_statement":
        return False
    while current != owner:
        if current.type in CALLABLES or current.type == "try_statement":
            return False
        current = current.parent
    return True


def _local_values(call, deadline, *, script_setup=False):
    """Only preceding block-scoped initializers in the current function."""
    node, blocks = call.parent, set()
    while node and node.type not in CALLABLES:
        if script_setup and node.type == "program":
            blocks.add(node)
            break
        if node.type == "statement_block":
            blocks.add(node)
        node = node.parent
    if not node or not blocks:
        return {}
    body = node if node.type == "program" else node.child_by_field_name("body")
    if not body:
        return {}

    values = {}
    for i, ref in enumerate(_walk(body)):
        if i >= 4096 or ref.named_child_count > 256 or time.monotonic() >= deadline:
            return {}
        if ref.start_byte >= call.end_byte:
            break
        if script_setup and ref.type == "call_expression" and ref.start_byte < call.start_byte and values:
            # A call to a hoisted helper may have changed a local object even
            # when its definition occurs after the Vue call being analyzed.
            values = {key: value for key, value in values.items()
                      if value.type in ("true", "false") and value.parent.parent.child(0).type == "const"}
        if ref.type not in ("identifier", "shorthand_property_identifier", "shorthand_property_identifier_pattern"):
            continue
        name = ref.text.decode()
        parent = ref.parent
        if parent.type == "variable_declarator" and parent.child_by_field_name("name") == ref:
            stmt = parent.parent
            value = parent.child_by_field_name("value")
            if (stmt.type == "lexical_declaration" and stmt.child(0).type in ("const", "let")
                    and stmt.parent in blocks and value and value.end_byte <= call.start_byte):
                values[name] = value
                continue
        if name not in values:
            continue
        if ref.start_byte >= call.start_byte:
            # A sibling argument can still mutate the object, e.g. params: edit(data).
            while parent != call:
                if parent.type == "unary_expression":
                    operator = parent.child_by_field_name("operator")
                    if not script_setup or not operator or operator.text != b"!":
                        break
                elif parent.type not in (
                    "arguments", "object", "pair", "member_expression", "template_substitution",
                    "template_string", "binary_expression", "parenthesized_expression",
                ):
                    break
                parent = parent.parent
            if parent == call:
                continue
        elif _returned_argument(parent, node):
            continue
        # Decline intervening uses, including writes, aliases and escapes.
        values.pop(name)
    return values


def _properties(obj, wanted=None):
    """Do not assert individual fields when spread or a computed key may override them."""
    if obj.named_child_count > _MAX_PROPERTIES:
        return None
    fields = {}
    for prop in _items(obj):
        if prop.type == "shorthand_property_identifier":
            name, value = prop.text.decode(), prop
        else:
            key = prop.child_by_field_name("key")
            if prop.type != "pair" or not key or key.type not in ("property_identifier", "string", "number"):
                return None
            name, value = key.text.decode(), prop.child_by_field_name("value")
            if key.type == "string":
                name = name[1:-1]
        if wanted is not None and name not in wanted:
            continue
        if value is None or name in fields or "\\" in name:
            return None
        fields[name] = value
    return fields


def _simple(node):
    return node.type in _SIMPLE or (
        node.type == "member_expression" and bool(_REFERENCE.fullmatch(node.text.decode()))
    )


def request_parameters(call, method, url, route, captures, query, deadline):
    """Return syntax evidence, not evaluated values or the final serialized payload."""
    params = {"body": [], "query": [], "path": []}
    # URL and method are already cited. Only ask for the additional argument
    # and initializer ranges, not unrelated headers or progress callbacks.
    spans = set()
    bindings = _local_values(call, deadline)

    def local(name, use):
        # Don't bind a reference from an earlier configuration to a new name
        # visible only at the call. Stop after one local object.
        if use.start_byte < call.start_byte or len(name) > _MAX_EXPRESSION:
            return None
        value = bindings.get(name)
        if value:
            spans.add(_span(value.parent))
        return value

    def add(group, name, expression, line, *, origin=None, unresolved=False, **extra):
        if len(params[group]) >= _MAX_FIELDS or (name and len(name) > _MAX_EXPRESSION):
            params["truncated"] = True
            return
        row = {"expression": expression[:_MAX_EXPRESSION], "line": line, **extra}
        if name is not None:
            row["name"] = name
        if origin:
            source = origin.text.decode()
            row.update(origin=source[:_MAX_EXPRESSION], origin_line=_span(origin)[0])
            unresolved |= not _simple(origin)
            if len(source) > _MAX_EXPRESSION:
                params["truncated"] = True
        if len(expression) > _MAX_EXPRESSION:
            params["truncated"] = True
            unresolved = True
        if unresolved:
            row["resolution"] = "unresolved"
        params[group].append(row)

    # Captures come from the same regex match that verified the route. Keep the
    # backend slot name separate from the expression used in the frontend.
    slots = re.findall(r"<[^>]+>|\{[^}]+\}", route)
    url_line = _span(url)[0]
    for slot, value in zip(slots, captures):
        key = slot[1:-1].rsplit(":", 1)[-1] if slot[0] == "<" else slot[1:-1].split(":", 1)[0]
        expression = value.strip("{}")
        add("path", key, expression, url_line, origin=local(expression, url))
    for part in query.split("&"):
        if not part:
            continue
        key, _, value = part.partition("=")
        variable = re.fullmatch(r"\{([\w$.]+)\}", value)
        if variable:
            value = variable[1]
        add("query", key, value, url_line, in_url=True, origin=local(value, url) if variable else None)

    def extract(group, arg):
        if arg is None or arg.type == "undefined":
            return
        spans.add(_span(arg.parent if arg.parent.type == "pair" else arg))
        expression = arg.text.decode()
        origin = local(expression, arg)
        obj = origin or arg
        fields = _properties(obj) if obj.type == "object" else None
        if fields is None:
            add(group, None, expression, _span(arg)[0], origin=origin,
                unresolved=obj.type not in ("number", "true", "false", "string", "null"))
            return
        for name, value in fields.items():
            if len(params[group]) >= _MAX_FIELDS or time.monotonic() >= deadline:
                params["truncated"] = True
                break
            text = value.text.decode()
            add(group, name, text, _span(value)[0], unresolved=not _simple(value),
                origin=local(text, value), **({"via": expression} if origin else {}))

    arguments = call.child_by_field_name("arguments")
    if arguments.named_child_count > 64 or time.monotonic() >= deadline:
        params["truncated"] = True
        return params, tuple(sorted(spans))
    args = _items(arguments)
    # Axios-style positional calls and object-config calls have different slots.
    positional = args[0] == url
    positional_body = positional and method in ("post", "put", "patch")
    if positional and len(args) > 1 and args[1].type == "spread_element":
        spans.add(_span(args[1]))
        params["unresolved_arguments"] = {"line": _span(args[1])[0]}
        return params, tuple(sorted(spans))
    if positional_body and len(args) > 1:
        extract("body", args[1])
    config_index = 2 if positional_body else int(positional)
    if len(args) > config_index:
        arg = args[config_index]
        config = arg
        if arg.type == "identifier":
            spans.add(_span(arg))
            config = local(arg.text.decode(), arg) or arg
        fields = _properties(config, {"data", "params"}) if config.type == "object" else None
        if fields is None:
            spans.add((_span(arg)[0], _span(arg)[0]))
            params["unresolved_config"] = {"line": _span(arg)[0]}
        else:
            extract("query", fields.get("params"))
            if not positional_body:
                extract("body", fields.get("data"))
    return params, tuple(sorted(spans))


def evidence_plan(packet, path, spans, deadline):
    """Check the source budget without consuming it or creating claims."""
    lines = packet.files[path][1]
    missing = []
    sources = {}
    remaining = min(packet.remaining, 1600)
    last = 0
    for start, end in spans:
        for n in range(max(start, last + 1), end + 1):
            last = n
            if n > len(lines) or time.monotonic() >= deadline:
                return None
            covered = next((s for s in packet.snippets
                            if s["file_path"] == path and s["line"] <= n <= s["end_line"]), None)
            if covered:
                sources[covered["claim_id"]] = None
                continue
            remaining -= len(f"{n}: {lines[n - 1]}") + 1
            if remaining < 0:
                return None
            if missing and missing[-1][1] + 1 == n:
                missing[-1][1] = n
            else:
                missing.append([n, n])
    return missing, sources


def evidence_sources(packet, path, source_id, spans, role, deadline):
    """Return additional claims, or None when the required ranges do not fit."""
    plan = evidence_plan(packet, path, spans, deadline)
    if plan is None:
        return None
    missing, sources = plan
    for start, end in missing:
        claim = packet.add(path, start, end, role=role)
        if not claim or not any(s["claim_id"] == claim and s["end_line"] >= end for s in packet.snippets):
            return None
        sources[claim] = None
    sources.pop(source_id, None)
    return list(sources)


def attach_parameters(packet, path, request, site, deadline):
    sources = evidence_sources(
        packet, path, request["source_id"], site.parameter_spans, "client_parameter", deadline,
    )
    if sources is None:
        request["parameters_truncated"] = True
        return
    if sources:
        request["parameter_source_ids"] = sources
    request["parameters"] = site.parameters

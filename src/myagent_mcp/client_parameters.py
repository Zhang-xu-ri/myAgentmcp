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


def _uncaptured(body, bindings, deadline, *, last_call=None):
    """A called local function can capture a binding even if declared after its use."""
    closure_end = 0
    for i, ref in enumerate(_walk(body)):
        if i >= 4096 or ref.named_child_count > 256 or time.monotonic() >= deadline:
            return {}
        if ref.type in CALLABLES:
            closure_end = max(closure_end, ref.end_byte)
        elif ref.start_byte < closure_end and ref.type in (
            "identifier", "shorthand_property_identifier", "shorthand_property_identifier_pattern",
        ):
            name = ref.text.decode()
            if name not in bindings:
                continue
            if last_call is not None:
                # Local initializers belong to a declarator in a block-scoped declaration.
                value = bindings[name]
                scope = value.parent.parent.parent
                if value.end_byte > last_call or not scope.start_byte <= ref.start_byte < scope.end_byte:
                    continue
            bindings.pop(name)
            if not bindings:
                break
    return bindings


def _local_values(call, deadline, *, script_setup=False):
    """Only preceding block-scoped initializers in the current function."""
    node, blocks, loop_start = call.parent, set(), None
    while node and node.type not in CALLABLES:
        if script_setup and node.type == "program":
            blocks.add(node)
            break
        if node.type == "statement_block":
            blocks.add(node)
        if loop_start is None and node.type in ("for_statement", "for_in_statement", "while_statement", "do_statement"):
            loop_start = node.start_byte
        node = node.parent
    if not node or not blocks:
        return {}
    body = node if node.type == "program" else node.child_by_field_name("body")
    if not body:
        return {}

    values = {}
    passed_objects = set()
    last_call = None
    for i, ref in enumerate(_walk(body)):
        if i >= 4096 or ref.named_child_count > 256 or time.monotonic() >= deadline:
            return {}
        if ref.start_byte >= call.end_byte:
            break
        # This includes calls in sibling arguments, evaluated before the callee runs.
        if values and ref.type in ("call_expression", "new_expression") and ref != call:
            last_call = ref.start_byte
        if ref.type not in ("identifier", "shorthand_property_identifier", "shorthand_property_identifier_pattern"):
            continue
        name = ref.text.decode()
        if name == "eval":
            return {}
        parent = ref.parent
        if parent.type == "variable_declarator" and parent.child_by_field_name("name") == ref:
            stmt = parent.parent
            value = parent.child_by_field_name("value")
            if (stmt.type == "lexical_declaration" and stmt.child(0).type in ("const", "let")
                    and stmt.parent in blocks and value and value.end_byte <= call.start_byte):
                # A later write in the loop can precede the next iteration's call.
                if loop_start is not None and value.start_byte < loop_start and not (
                    stmt.child(0).type == "const" and value.type in ("true", "false", "string", "number", "null")
                ):
                    values.pop(name, None)
                else:
                    values[name] = value
                continue
        if name not in values:
            continue
        if ref.start_byte >= call.start_byte:
            # The same object may reach a writable parameter directly or inside another argument.
            if script_setup and values[name].type == "object" and parent.type != "member_expression":
                if name in passed_objects:
                    values.pop(name)
                    continue
                passed_objects.add(name)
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
    if values and last_call is not None:
        return _uncaptured(body, values, deadline, last_call=last_call)
    return values


def _properties(obj, wanted=None, *, config=False):
    """Do not assert individual fields when spread or a computed key may override them."""
    if obj.named_child_count > _MAX_PROPERTIES:
        return None
    fields, spread = {}, False
    for prop in _items(obj):
        if config and prop.type == "spread_element":
            # Only explicit fields after the last spread have known values.
            fields.clear()
            spread = True
            continue
        if prop.type == "shorthand_property_identifier":
            name, value = prop.text.decode(), prop
        else:
            # Reading a different property may run a getter that changes this one.
            if prop.type == "method_definition" and any(c.type in ("get", "set") for c in prop.children):
                return None
            # Ignore unrelated callbacks such as onUploadProgress() in a request config.
            key = prop.child_by_field_name("name" if prop.type == "method_definition" else "key")
            if not key or key.type not in ("property_identifier", "string", "number"):
                return None
            name, value = key.text.decode(), prop.child_by_field_name("value")
            if key.type == "string":
                name = name[1:-1]
        if "\\" in name:
            return None
        if wanted is not None and name not in wanted:
            continue
        if value is None or name in fields:
            return None
        fields[name] = value
    if spread and (not wanted or not wanted.issubset(fields)):
        return None
    return fields


def _simple(node):
    return node.type in _SIMPLE or (
        node.type == "member_expression" and bool(_REFERENCE.fullmatch(node.text.decode()))
    )


def _config_index(method, positional):
    if not positional:
        return 0
    return 2 if method in ("post", "put", "patch") else 1


def request_parameters(call, method, url, route, captures, query, deadline, *, config=None):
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
    config_index = _config_index(method, positional)
    if positional and len(args) > 1 and args[1].type == "spread_element":
        spans.add(_span(args[1]))
        params["unresolved_arguments"] = {"line": _span(args[1])[0]}
        return params, tuple(sorted(spans))
    if config_index == 2 and len(args) > 1:
        extract("body", args[1])
    if len(args) > config_index:
        arg = args[config_index]
        if config is not None and config != arg:
            spans.add(_span(arg))
            spans.add(_span(config.parent))
        config = config or arg
        wanted = {"params"} if config_index == 2 else {"data", "params"}
        fields = _properties(config, wanted, config=True) if config.type == "object" else None
        if fields is None:
            spans.add((_span(arg)[0], _span(arg)[0]))
            params["unresolved_config"] = {"line": _span(arg)[0]}
        else:
            extract("query", fields.get("params"))
            if config_index != 2:
                extract("body", fields.get("data"))
    return params, tuple(sorted(spans))


def evidence_plan(packet, path, spans, deadline, *, reserved=0):
    """Check the source budget without consuming it or creating claims."""
    lines = packet.files[path][1]
    missing = []
    sources = {}
    budget = remaining = min(packet.remaining - reserved, 1600)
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
    return missing, sources, budget - remaining


def evidence_sources(packet, path, source_id, spans, role, deadline):
    """Return additional claims, or None when the required ranges do not fit."""
    plan = evidence_plan(packet, path, spans, deadline)
    if plan is None:
        return None
    missing, sources, _ = plan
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

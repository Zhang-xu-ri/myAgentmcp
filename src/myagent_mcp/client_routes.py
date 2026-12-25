"""Bounded HTTP request -> exported client -> Vue consumer navigation."""

import re
import time
from dataclasses import dataclass
from pathlib import PurePosixPath
from urllib.parse import urlsplit

from myagent.code_index import _vue_fallback_event_observations
from myagent.javascript_aliases import _mask_javascript_non_code
from myagent.path_classification import is_test_path
from myagent.relationship_inference import (
    HTTP_METHODS,
    _http_method_literal,
    _is_cache_receiver,
    _is_http_client,
    javascript_http_client_prefixes,
    javascript_import_targets,
)

from .client_arguments import BranchMatch, UsageEvidence, branch_plan, match_arguments
from .client_conditions import attach_conditions, request_conditions
from .client_parameters import attach_parameters, evidence_plan, request_parameters
from .javascript_callers import _module
from .javascript_flow import CALLABLES
from .javascript_parameters import _items, _walk
from .nearby_calls import _matches_module, _unshadowed
from .source_aliases import source_aliases


def _script(text):
    if "<script" not in text:
        return text
    chunks = list(re.finditer(r"<script\b[^>]*>(.*?)</script\s*>", text, re.DOTALL))
    if len(chunks) != 1:
        return ""
    return "\n" * text.count("\n", 0, chunks[0].start(1)) + chunks[0][1]


def _url_parts(expression, prefix=""):
    # Only literal fragments and simple variable segments. Do not evaluate JS.
    parts = []
    # A plus inside a quoted query value is not a concatenation operator.
    masked = _mask_javascript_non_code(expression) if "+" in expression else ""
    splits = [m.start() for m in re.finditer(r"\+", masked)]
    start = 0
    for end in [*splits, len(expression)]:
        term = expression[start:end].strip()
        start = end + 1
        if re.fullmatch(r"[\w$]+(?:\.[\w$]+)*", term):
            parts.append(term if term.isdecimal() else "{" + term + "}")
        elif len(term) >= 2 and term[0] in "'\"`" and term[-1] == term[0] and term[0] not in term[1:-1]:
            literal = term[1:-1]
            if term[0] == "`":
                literal = re.sub(r"\$\{\s*([\w$]+(?:\.[\w$]+)*)\s*\}", r"{\1}", literal)
                if "${" in literal:
                    return "", ""
            parts.append(literal)
        else:
            return "", ""
    path, _, query = "".join(parts).partition("#")[0].partition("?")
    path = path.rstrip("/")
    if "://" in path or path.startswith("//"):
        try:
            path = urlsplit(path).path
        except ValueError:
            return "", ""
    elif prefix and path:
        path = prefix.rstrip("/") + "/" + path.lstrip("/")
    return path, query


def _url(expression, prefix=""):
    return _url_parts(expression, prefix)[0]


def _route_shape(route):
    """Allow omitted API/version prefixes, never arbitrary suffixes or conflicting versions."""
    normalized = re.sub(r"<[^>]+>|\{[^}]+\}", "{}", route).strip("/")
    if not normalized or normalized == "{}":
        return None
    prefix = re.match(r"(?:api/)?(?:(v\d+)/)?", normalized)
    version = prefix[1] or r"v\d+"
    path = re.escape(normalized[prefix.end():]).replace(re.escape("{}"), r"(\{[\w$.]+\}|\d+)")
    return re.compile(r"/?(?:api/)?(?:" + version + "/)?" + path)


def _request_function(root, line, column, deadline):
    """Find the innermost function whose body contains the request."""
    # _requests supplies a one-based line and a zero-based UTF-8 byte column.
    row = line - 1
    node = root.named_descendant_for_point_range((row, column), (row, column + 1))
    while node and time.monotonic() < deadline:
        parent = node.parent
        if not parent or parent.type == "class_body":
            break
        if parent.type in CALLABLES:
            # Stop even for callbacks and default arguments, which cannot
            # establish a direct request in the outer wrapper's body.
            return parent if parent.child_by_field_name("body") == node else None
        node = parent
    return None


def _wrapper(packet, path, line, column, runtime, deadline):
    """Only direct methods of an exported object; nested objects do not count."""
    root = _module(packet, path, runtime, deadline)
    if not root:
        return None, None
    value = _request_function(root, line, column, deadline)
    if not value or value.type not in ("arrow_function", "function_expression"):
        return None, None
    pair = value.parent
    if not pair or pair.type != "pair" or pair.child_by_field_name("value") != value:
        return None, None
    key = pair.child_by_field_name("key")
    if not key or key.type != "property_identifier":
        return None, None
    for stmt in root.named_children:
        if stmt.type != "export_statement" or not stmt.start_point.row < line <= stmt.end_point.row + 1:
            continue
        decl = stmt.child_by_field_name("declaration")
        if not decl or decl.type != "lexical_declaration" or decl.children[0].type != "const":
            continue
        for var in decl.named_children:
            obj = var.child_by_field_name("value")
            name = var.child_by_field_name("name")
            if obj and obj.type == "object" and pair.parent == obj and name and name.type == "identifier":
                contract = _client_contract(root, value) if path.endswith((".ts", ".tsx")) else None
                return (name.text.decode(), name.start_point.row + 1, contract), key.text.decode()
    return None, None


def _client_contract(root, value):
    """One small local contract used in this exact wrapper, not a global same-name match."""
    names = {n.text for n in _walk(value) if n.type == "type_identifier"}
    if not names:
        return
    matches = []
    for stmt in root.named_children:
        decl = stmt.child_by_field_name("declaration") if stmt.type == "export_statement" else stmt
        if decl and decl.type in ("interface_declaration", "type_alias_declaration"):
            name = decl.child_by_field_name("name")
            if name and name.text in names:
                matches.append((name.text.decode(), stmt))
    if len(matches) == 1:
        symbol, stmt = matches[0]
        if stmt.end_point.row - stmt.start_point.row <= 12 and stmt.end_byte - stmt.start_byte <= 800:
            return symbol, stmt.start_point.row + 1, stmt.end_point.row + 1


@dataclass(frozen=True)
class _RequestSite:
    receiver: str
    line: int
    column: int
    path_template: str
    url_line: int
    method_line: int
    evidence_end: int
    parameters: dict | None = None
    parameter_spans: tuple = ()
    conditions: tuple = ()
    condition_spans: tuple = ()
    condition_status: str = "unresolved"


def _vue_root(packet, path, script, runtime, deadline):
    if not runtime or not runtime.can_parse("typescript") or time.monotonic() >= deadline:
        return
    try:
        if path not in packet.js_binding_trees:
            source = script.encode("utf8")
            if len(source) > 256000 or source.count(b"\n") > 6000:
                return
            packet.js_binding_trees[path] = runtime._package.get_parser("typescript").parse(source)
        root = packet.js_binding_trees[path].root_node
    except (ValueError, RuntimeError, OSError, AttributeError, ImportError):
        return
    if not root.has_error:
        return root


def _client_name(name):
    name = name.lower().lstrip("$")
    return _is_http_client([name]) and not _is_cache_receiver(name)


def _client_bindings(path, script, root, deadline):
    """Map clients to their base paths. None excludes a known non-HTTP binding."""
    targets = javascript_import_targets(path, script) if "import" in script or "require" in script else {}
    clients = {}
    for local, target in targets.items():
        # Parent directories like src/api/ are not evidence for ./cache.
        leaf = re.split(r"[./]", target.removesuffix(".default"))[-1]
        known = _client_name(leaf) or (_client_name(local) and not _is_cache_receiver(leaf.lower()))
        clients[local] = "" if known else None
    if root and (".create" in script or ".extend" in script):
        clients.update(javascript_http_client_prefixes(script))
    if not root:
        return clients
    for stmt in root.named_children:
        if time.monotonic() >= deadline:
            break
        decl = stmt.child_by_field_name("declaration") if stmt.type == "export_statement" else stmt
        if not decl or decl.type not in ("lexical_declaration", "variable_declaration"):
            continue
        for var in decl.named_children:
            name, value = var.child_by_field_name("name"), var.child_by_field_name("value")
            if not name or name.type != "identifier" or not value:
                continue
            local = name.text.decode()
            if value.type == "object":
                clients[local] = None
            elif value.type == "new_expression":
                ctor = value.child_by_field_name("constructor")
                clients[local] = "" if ctor and _client_name(ctor.text.decode()) else None
            elif value.type == "call_expression":
                fn = value.child_by_field_name("function")
                if fn and fn.text == b"axios.create":
                    clients.setdefault(local, "")
    return clients


def _config_fields(config, method):
    """Only accept an explicit top-level URL and verb with no ambiguous overrides."""
    fields = {}
    for prop in _items(config):
        key = prop.child_by_field_name("key")
        if not key or key.type not in ("property_identifier", "string"):
            if prop.type == "shorthand_property_identifier" and prop.text not in (b"method", b"url", b"baseURL"):
                continue
            return
        name = key.text.decode().strip("'\"")
        if name in ("method", "url", "baseURL"):
            if name in fields or prop.type != "pair":
                return
            fields[name] = prop.child_by_field_name("value")
    verb, url = fields.get("method"), fields.get("url")
    if verb and url and _http_method_literal(verb.text.decode()) == method:
        return url, verb, fields.get("baseURL")


def _syntax_requests(root, method, bindings, shape, deadline, *, parameter_route=None):
    visible = {}
    verb_name = method.encode()
    for call in _walk(root):
        if time.monotonic() >= deadline:
            return
        if call.type != "call_expression":
            continue
        fn = call.child_by_field_name("function")
        args = call.child_by_field_name("arguments")
        if not fn or not args or args.type != "arguments":
            continue
        prop = fn.child_by_field_name("property")
        if prop and prop.text not in (verb_name, b"request"):
            continue
        obj = fn.child_by_field_name("object") if prop else fn
        if not obj or obj.type not in ("identifier", "member_expression"):
            continue
        receiver = obj.text.decode().rsplit(".", 1)[-1]
        prefix = "" if _client_name(receiver) else None
        if obj.type == "identifier":
            prefix = bindings.get(receiver, prefix)
        if prefix is None:
            continue
        first = next((a for a in args.named_children if a.type != "comment"), None)
        if not first:
            continue
        base = None
        if prop and prop.text == verb_name:
            url, verb = first, prop
        elif first.type == "object" and (not prop or prop.text == b"request"):
            fields = _config_fields(first, method)
            if not fields:
                continue
            url, verb, base = fields
            if base:
                if base.type not in ("string", "template_string"):
                    continue
                prefix = _url(base.text.decode())
        else:
            continue
        if url.end_byte - url.start_byte > 1024:
            continue
        template, query = _url_parts(url.text.decode(), prefix)
        matched = shape.fullmatch(template)
        if not matched:
            continue
        # A same-name parameter in a sibling function must not hide this import.
        line, column = call.start_point.row + 1, call.start_point.column
        if obj.type == "identifier":
            scope = _request_function(root, line, column, deadline)
            if scope:
                key = (scope.id, receiver)
                if key not in visible:
                    visible[key] = bool(_unshadowed(scope, {obj.text: True}, deadline))
                if not visible[key]:
                    continue
        parameters, spans = None, ()
        conditions, condition_spans, status = (), (), "unresolved"
        if parameter_route is not None:
            parameters, spans = request_parameters(
                call, method, url, parameter_route, matched.groups(), query, deadline,
            )
            conditions, condition_spans, status = request_conditions(call, deadline)
        yield _RequestSite(
            receiver, line, column, template, url.start_point.row + 1, verb.start_point.row + 1,
            max(url.end_point.row, verb.end_point.row, base.end_point.row if base else 0) + 1,
            parameters, spans, conditions, condition_spans, status,
        )


def _lexical_requests(script, masked, method, bindings, shape, deadline):
    """Retain single-line evidence when a complete syntax tree is unavailable."""
    match_call = re.compile(
        r"\b([\w$]+)\." + re.escape(method) + r"(?:<[^\n]{1,160}>)?\s*\(\s*([^,\n)]{1,360})"
    )
    for i, line in enumerate(script.split("\n"), 1):
        if time.monotonic() >= deadline:
            return
        for call in match_call.finditer(line):
            if not masked[i - 1][call.start() :].startswith(call[1] + "." + method):
                continue
            prefix = bindings.get(call[1], "" if _client_name(call[1]) else None)
            if prefix is not None and shape.fullmatch(template := _url(call[2], prefix)):
                yield _RequestSite(call[1], i, len(line[: call.start()].encode()), template, i, i, i)


def _requests(packet, files, method, route, deadline, runtime, *, with_evidence=False):
    """Keep the original five fields for callers that only need the binding."""
    method = method.lower()
    shape = _route_shape(route)
    if not shape or method not in HTTP_METHODS:
        return
    candidate = re.compile(r"\.\s*" + re.escape(method) + r"\b|\bmethod\b")
    for path in files:
        if time.monotonic() >= deadline:
            return
        source = packet.texts[path]
        if not candidate.search(source):
            continue
        if path.endswith(".vue"):
            script = _script(source)
            root = _vue_root(packet, path, script, runtime, deadline)
        else:
            script = source
            root = _module(packet, path, runtime, deadline)
        bindings = _client_bindings(path, script, root, deadline)
        masked = None
        if root:
            sites = _syntax_requests(
                root, method, bindings, shape, deadline, parameter_route=route if with_evidence else None,
            )
        else:
            masked = _mask_javascript_non_code(script).split("\n")
            sites = _lexical_requests(script, masked, method, bindings, shape, deadline)
        for site in sites:
            owner, key = _wrapper(packet, path, site.line, site.column, runtime, deadline)
            if not key and "export " not in script:
                if masked is None:
                    masked = _mask_javascript_non_code(script).split("\n")
                if bare := re.match(r"^\s*([\w$]+)\s*:", masked[site.line - 1]):
                    key = bare[1]
            hit = path, site.line, owner, key, site.receiver
            yield (*hit, site) if with_evidence else hit


def _imported(packet, path, script, api, symbol, runtime, deadline, scan):
    root = _vue_root(packet, path, script, runtime, deadline)
    if not root:
        return
    for stmt in root.named_children:
        if time.monotonic() >= deadline:
            return
        if stmt.type != "import_statement" or any(n.type == "type" for n in stmt.children):
            continue
        source = stmt.child_by_field_name("source")
        if not source:
            continue
        spec = source.text[1:-1].decode("utf8")
        for clause in stmt.named_children:
            if clause.type != "import_clause":
                continue
            for group in clause.named_children:
                for item in group.named_children:
                    if item.type != "import_specifier" or any(n.type == "type" for n in item.children):
                        continue
                    original = item.child_by_field_name("name")
                    if not original or original.text != symbol.encode("utf8"):
                        continue
                    local = (item.child_by_field_name("alias") or original).text
                    if not _unshadowed(root, {local: stmt}, deadline):
                        continue
                    if spec.startswith(("./", "../")):
                        if not _matches_module(packet, api, PurePosixPath(path), spec, deadline):
                            continue
                    else:
                        if path not in packet.alias_resolvers and len(packet.alias_resolvers) >= 8:
                            scan["client_alias_limit"] = True
                            return
                        resolver = source_aliases(packet, path, deadline, scan=scan)
                        if not resolver or resolver.resolve(path, spec) != api:
                            continue
                        packet.alias_configurations.update(resolver.used.get(path, ()))
                    return local.decode("utf8"), stmt.start_point.row + 1, stmt.end_point.row + 1


def _consumers(packet, files, api, owner, key, receiver, runtime, deadline, scan):
    for path in files:
        if time.monotonic() >= deadline:
            return
        if not path.endswith(".vue") or "." + key not in packet.texts[path]:
            continue
        script = _script(packet.texts[path])
        binding = None
        if owner:
            binding = _imported(packet, path, script, api, owner[0], runtime, deadline, scan)
            if not binding:
                continue
        elif "import " in script or "export " in packet.texts[api]:
            continue
        if binding:
            # _imported verified the local name and cached the script tree.
            root = packet.js_binding_trees[path].root_node
            for call in _walk(root):
                if time.monotonic() >= deadline:
                    return
                if call.type != "call_expression":
                    continue
                fn = call.child_by_field_name("function")
                args = call.child_by_field_name("arguments")
                if not fn or fn.type != "member_expression" or not args or args.type != "arguments":
                    continue
                obj, prop = fn.child_by_field_name("object"), fn.child_by_field_name("property")
                if (obj and obj.type == "identifier" and obj.text == binding[0].encode()
                        and prop and prop.text == key.encode()):
                    yield path, call.start_point.row + 1, binding, call
            continue
        use = re.compile(r"(?<![\w$.])" + re.escape(receiver + "." + key) + r"\s*\(")
        for line, text in enumerate(_mask_javascript_non_code(script).split("\n"), 1):
            if use.search(text):
                yield path, line, None, None


def _branch_consumers(packet, consumers, api, plan, request, deadline):
    """Prefer known matches within a bounded window, without dropping unknown calls."""
    deferred = []
    for path, line, binding, call in consumers:
        match = match_arguments(plan, call, deadline)
        if match.values and (evidence_plan(packet, path, match.spans, deadline) is None
                             or evidence_plan(packet, api, match.formal_spans, deadline) is None):
            match = BranchMatch("unknown", {})
        if match.status == "excluded":
            request["excluded_usage_count"] = request.get("excluded_usage_count", 0) + 1
            continue
        candidate = path, line, binding, call, match
        if plan and match.status == "unknown":
            deferred.append(candidate)
            if len(deferred) >= 16:
                yield from deferred
                deferred.clear()
        else:
            yield candidate
    yield from deferred


def _control(packet, path, line):
    if not path.endswith(".vue"):
        return
    lines = packet.files[path][1]
    for start in range(line, max(0, line - 18), -1):
        if start != line and lines[start - 1].startswith("}"):
            return
        fn = re.match(r"^(?:async\s+)?function\s+([\w$]+)\s*\(", lines[start - 1])
        if fn:
            for at, event, expr, complete in _vue_fallback_event_observations(packet.texts[path]):
                if complete and re.fullmatch(re.escape(fn[1]) + r"(?:\([^()]*\))?", expr.strip()):
                    return start, fn[1], at, event
            return


def _page_label(packet, path, intent):
    """Use a visible heading to distinguish a requested page from incidental consumers."""
    if not path.endswith(".vue"):
        return
    for i, line in enumerate(packet.files[path][1][:160], 1):
        if "<script" in line:
            break
        for title in re.findall(r"<h[1-6]\b[^>]*>([^<]{3,60})</h[1-6]>", line):
            if len(title.strip()) >= 3 and any(
                title.strip() in clause["quote"] for clause in intent["clauses"] if clause["hint"] == "change"
            ):
                return i


def _list_region(packet, path, heading):
    """A short, complete bound table after a requested heading is an extension clue."""
    lines = packet.files[path][1]
    for line in range(heading + 1, min(heading + 8, len(lines)) + 1):
        if re.search(r"<(?:h[1-6]|script)\b|</section>", lines[line - 1]):
            return
        table = re.search(r'<([\w-]+-table)\s+[^>]*:data=["\']([\w$]+)["\']', lines[line - 1])
        if not table:
            continue
        for end in range(line, min(line + 16, len(lines)) + 1):
            if f"</{table[1]}>" in lines[end - 1]:
                cost = sum(len(f"{i}: {lines[i - 1]}") + 1 for i in range(line, end + 1))
                if cost <= min(1500, packet.remaining // 4):
                    return packet.add(path, line, end, role="client_list_candidate")
                return
        return


def attach_client_evidence(packet, pending, deadline):
    """Preserve the budget for all request arguments before adding branch evidence."""
    requests = [item for item in pending if not isinstance(item, UsageEvidence)]
    for path, request, site in requests:
        if site.parameters is not None:
            attach_parameters(packet, path, request, site, deadline)
    for path, request, site in requests:
        attach_conditions(packet, path, request, site, deadline)
    for item in pending:
        if isinstance(item, UsageEvidence):
            item.attach(packet, deadline)


def collect_clients(
    packet, method, route, deadline, limit, cite, runtime, data, *, entry_source_id=None, parameter_queue=None,
):
    intent = data["intent"]
    files = [
        p for p in packet.files if p.endswith((".vue", ".ts", ".js", ".jsx", ".tsx")) and not is_test_path(p)
    ]
    shown = 0

    def show(kind, path, line, **meta):
        control = _control(packet, path, line)
        first = control[0] if control else line
        end = line if entry_source_id else line + 4
        if entry_source_id:
            meta["entry_source_id"] = entry_source_id
        if control:
            lines = packet.files[path][1]
            for pos in range(line, min(len(lines), line + 10) + 1):
                if re.fullmatch(r"};?\s*", lines[pos - 1]):
                    end = pos
                    break
                if pos > line and re.match(r"^(?:[\w<]|export\b)", lines[pos - 1]):
                    end = pos - 1
                    break
        end = max(end, meta.get("require_end", line))
        row = cite("impact", kind, path, first, end, at=line, identity_unverified=True, **meta)
        if row and (heading := _page_label(packet, path, intent)):
            label = packet.add(path, heading, heading, role="client_page_label")
            if label:
                row["heading_source_id"] = label
                region = _list_region(packet, path, heading)
                if region:
                    row["list_source_id"] = region
        button = None
        if row and control:
            _, handler, at, event = control
            button = cite(
                "impact",
                "client_control",
                path,
                max(1, at - 3),
                at + 2,
                at=at,
                handler=handler,
                event=event,
                caller_source_id=row["source_id"],
                identity_unverified=True,
            )
            if button:
                row["handler"] = handler
                if kind == "client_usage":
                    button.update(request_source_id=row["request_source_id"], request_line=row["request_line"],
                                  request_column=row["request_column"], branch_match=row["branch_match"])
                    if "column" in row:
                        button["usage_column"] = row["column"]
        return row, button

    pending = []
    requests = _requests(packet, files, method, route, deadline, runtime, with_evidence=True)
    for api, line, owner, key, receiver, site in requests:
        request, _ = show(
            "client_request", api, line, column=site.column, method=method, path_template=site.path_template,
            url_line=site.url_line, method_line=site.method_line, require_end=site.evidence_end,
            **({"member": key} if key else {}),
        )
        if not request:
            break
        pending.append((api, request, site))
        if owner and owner[2]:
            symbol, start, end = owner[2]
            cite(
                "design",
                "client_type_candidate",
                api,
                start,
                end,
                require_end=end,
                symbol=symbol,
                request_source_id=request["source_id"],
            )
        shown += 1
        if shown >= limit:
            break
        if not key:
            continue
        pages = sorted(
            (p for p in files if p.endswith(".vue") and "." + key in packet.texts[p]),
            key=lambda p: not _page_label(packet, p, intent),
        )
        plan = None
        if owner and site.conditions and evidence_plan(packet, api, site.condition_spans, deadline) is not None:
            root = packet.js_binding_trees[api].root_node
            plan = branch_plan(_request_function(root, line, site.column, deadline), site, deadline)
        consumers = _consumers(packet, pages, api, owner, key, receiver, runtime, deadline, data["scan"])
        for path, at, binding, call, match in _branch_consumers(packet, consumers, api, plan, request, deadline):
            # Two branches on a single line may share the same source snippet.
            meta = {
                "request_source_id": request["source_id"], "request_line": line, "request_column": site.column,
                "member": key, "basis": "lexical_only", "branch_match": "unknown",
            }
            if binding:
                exported = packet.add(api, owner[1], owner[1], role="client_export")
                imported = packet.add(path, binding[1], binding[2], role="client_import")
                if (
                    not exported
                    or not imported
                    or not any(
                        s["claim_id"] == imported and s["end_line"] >= binding[2] for s in packet.snippets
                    )
                ):
                    continue
                meta.update(
                    basis="named_import_candidate",
                    import_source_id=imported,
                    export_source_id=exported,
                    receiver=binding[0],
                    column=call.start_point.column,
                )
            usage, button = show("client_usage", path, at, **meta)
            if usage:
                if match.values:
                    pending.append(UsageEvidence(api, request, path, usage, button, match))
                shown += 1
            if shown >= limit:
                break
        if shown >= limit:
            break

    if parameter_queue is not None:
        parameter_queue.extend(pending)
    else:
        attach_client_evidence(packet, pending, deadline)

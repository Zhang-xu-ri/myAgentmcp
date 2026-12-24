"""Bounded HTTP request -> exported client -> Vue consumer navigation."""

import re
import time
from pathlib import PurePosixPath

from myagent.code_index import _vue_fallback_event_observations
from myagent.javascript_aliases import _mask_javascript_non_code
from myagent.path_classification import is_test_path

from .javascript_callers import _module
from .javascript_flow import CALLABLES
from .javascript_parameters import _walk
from .nearby_calls import _matches_module, _unshadowed
from .source_aliases import source_aliases


def _script(text):
    if "<script" not in text:
        return text
    chunks = list(re.finditer(r"<script\b[^>]*>(.*?)</script\s*>", text, re.DOTALL))
    if len(chunks) != 1:
        return ""
    return "\n" * text.count("\n", 0, chunks[0].start(1)) + chunks[0][1]


def _url(expression):
    # Only literal fragments and simple variable segments. Do not evaluate JS.
    parts = []
    for term in re.split(r"\s*\+\s*", expression.strip()):
        if re.fullmatch(r"[\w$]+(?:\.[\w$]+)*", term):
            parts.append("{}")
        elif len(term) >= 2 and term[0] in "'\"`" and term[-1] == term[0] and term[0] not in term[1:-1]:
            literal = term[1:-1]
            if term[0] == "`":
                literal = re.sub(r"\$\{[\w$.]+\}", "{}", literal)
            parts.append(literal)
        else:
            return ""
    return "".join(parts).split("?")[0].rstrip("/")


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


def _requests(packet, files, method, route, deadline, runtime):
    normalized = re.sub(r"<[^>]+>|\{[^}]+\}", "{}", route).strip("/")
    if not normalized or normalized == "{}":
        return
    # Only peel off conventional API/version prefixes. Keep the application scope
    # to avoid conflating e.g. /shop/loans/{}/confirm and /staff/loans/{}/confirm.
    suffix = "/" + re.sub(r"^(?:api/)?(?:v\d+/)?", "", normalized)
    shape = re.compile(re.escape(suffix).replace(re.escape("{}"), r"(?:\{\}|\d+)") + r"$")
    match_call = re.compile(
        r"\b([\w$]+)\." + re.escape(method) + r"(?:<[^\n]{1,160}>)?\s*\(\s*([^,\n)]{1,360})"
    )
    for path in files:
        if time.monotonic() >= deadline:
            return
        source = packet.texts[path]
        if "." + method not in source:
            continue
        script = _script(source) if path.endswith(".vue") else source
        masked = _mask_javascript_non_code(script).split("\n")
        for i, line in enumerate(script.split("\n"), 1):
            if time.monotonic() >= deadline:
                return
            for call in match_call.finditer(line):
                if not masked[i - 1][call.start() :].startswith(call[1] + "." + method):
                    continue
                if not shape.search(_url(call[2])):
                    continue
                owner, key = _wrapper(packet, path, i, len(line[: call.start()].encode()), runtime, deadline)
                if (
                    not key
                    and "export " not in script
                    and (bare := re.match(r"^\s*([\w$]+)\s*:", masked[i - 1]))
                ):
                    key = bare[1]
                yield path, i, owner, key, call[1]


def _imported(packet, path, script, api, symbol, runtime, deadline, scan):
    if not runtime or not runtime.can_parse("typescript"):
        return
    try:
        root = runtime._package.get_parser("typescript").parse(script.encode("utf8")).root_node
    except (ValueError, RuntimeError, OSError, AttributeError):
        return
    if root.has_error:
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
        name = binding[0] if binding else receiver
        use = re.compile(r"(?<![\w$.])" + re.escape(name + "." + key) + r"\s*\(")
        for line, text in enumerate(_mask_javascript_non_code(script).split("\n"), 1):
            if use.search(text):
                yield path, line, binding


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


def collect_clients(packet, method, route, deadline, limit, cite, runtime, data, *, entry_source_id=None):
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
        row = cite("impact", kind, path, first, end, at=line, identity_unverified=True, **meta)
        if row and (heading := _page_label(packet, path, intent)):
            label = packet.add(path, heading, heading, role="client_page_label")
            if label:
                row["heading_source_id"] = label
                region = _list_region(packet, path, heading)
                if region:
                    row["list_source_id"] = region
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
        return row

    for api, line, owner, key, receiver in _requests(packet, files, method, route, deadline, runtime):
        request = show("client_request", api, line, method=method, **({"member": key} if key else {}))
        if not request:
            break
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
        for path, at, binding in _consumers(
            packet, pages, api, owner, key, receiver, runtime, deadline, data["scan"]
        ):
            meta = {"request_source_id": request["source_id"], "member": key, "basis": "lexical_only"}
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
                )
            if show("client_usage", path, at, **meta):
                shown += 1
            if shown >= limit:
                return

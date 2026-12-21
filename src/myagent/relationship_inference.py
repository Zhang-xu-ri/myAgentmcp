from __future__ import annotations

import posixpath
import re
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit


HTTP_METHODS = {"delete", "get", "head", "options", "patch", "post", "put"}
_READ_DB_METHODS = {
    "all",
    "count",
    "execute",
    "fetch",
    "fetchall",
    "fetchone",
    "filter",
    "findfirst",
    "findmany",
    "find",
    "find_by_id",
    "findone",
    "find_one",
    "findunique",
    "get",
    "get_by_id",
    "list",
    "list_all",
    "load",
    "query",
    "read",
    "retrieve",
    "select",
}
_WRITE_DB_METHODS = {
    "add",
    "bulkcreate",
    "commit",
    "create",
    "delete",
    "execute",
    "insert",
    "save",
    "update",
    "upsert",
}
_READ_CACHE_METHODS = {"get", "get_many", "hget", "mget", "read"}
_WRITE_CACHE_METHODS = {"add", "hset", "put", "set", "setex", "write"}
_INVALIDATE_CACHE_METHODS = {"clear", "delete", "del", "evict", "invalidate", "remove", "unlink"}
_READ_QUERY_CACHE_METHODS = {
    "ensurequerydata",
    "fetchinfinitequery",
    "fetchquery",
    "getqueriesdata",
    "getquerydata",
    "prefetchinfinitequery",
    "prefetchquery",
}
_WRITE_QUERY_CACHE_METHODS = {"setqueriesdata", "setquerydata"}
_INVALIDATE_QUERY_CACHE_METHODS = {
    "cancelqueries",
    "clear",
    "invalidatequeries",
    "refetchqueries",
    "removequeries",
    "resetqueries",
}


@dataclass(frozen=True)
class InferredRelationship:
    destination: str
    edge_type: str
    confidence: float


def normalize_api_path(value: str) -> str:
    raw = _strip_literal(value).strip()
    if not raw:
        return ""
    if "://" in raw:
        parsed = urlsplit(raw)
        raw = parsed.path
    raw = raw.split("?", 1)[0].split("#", 1)[0]
    raw = re.sub(r"\$\{[^}]+\}", ":param", raw)
    raw = re.sub(r"\{[^}/]+\}", ":param", raw)
    raw = re.sub(r"<(?:[A-Za-z_]\w*(?:\([^<>]*\))?:)?[A-Za-z_]\w*>", ":param", raw)
    raw = re.sub(r":(?:[A-Za-z_$][\w$]*|param)", ":param", raw)
    raw = re.sub(
        r"(?<=/)(?:\d+|[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12})(?=/|$)",
        ":param",
        raw,
    )
    raw = re.sub(r"/+", "/", raw)
    if not raw.startswith("/"):
        raw = "/" + raw
    return raw.rstrip("/") or "/"


def join_api_paths(prefix: str, path: str) -> str:
    left = normalize_api_path(prefix) if prefix else ""
    right = normalize_api_path(path) if path else ""
    if not left:
        return right or "/"
    if not right or right == "/":
        return left
    return normalize_api_path(left.rstrip("/") + "/" + right.lstrip("/"))


def canonical_api_route(method: str, path: str) -> str:
    normalized = normalize_api_path(path)
    return f"{method.upper()} {normalized}" if normalized else ""


def route_from_call(
    callee: str,
    arguments: list[str],
    *,
    methods: list[str] | None = None,
) -> str:
    parts = [part for part in callee.lower().split(".") if part]
    if not parts or not arguments:
        return ""
    receiver = parts[-2] if len(parts) > 1 else ""
    operation = parts[-1]
    if operation == "route" and (
        receiver in {"app", "blueprint", "bp", "router", "server"}
        or receiver.endswith(("app", "blueprint", "router"))
    ):
        method = (methods or ["GET"])[0]
    elif operation in HTTP_METHODS and (
        receiver in {"app", "blueprint", "bp", "router", "server"}
        or receiver.endswith(("app", "blueprint", "router"))
    ):
        method = operation
    else:
        return ""
    return canonical_api_route(method, arguments[0])


def infer_call_relationships(
    callee: str,
    arguments: list[str],
    *,
    language: str,
    keyword_arguments: dict[str, str] | None = None,
    api_prefix: str = "",
) -> list[InferredRelationship]:
    del language  # Rules intentionally use the same vocabulary across analyzers.
    relationships: list[InferredRelationship] = []
    original_parts = [part for part in callee.split(".") if part]
    lowered = callee.lower()
    parts = [part.lower() for part in original_parts]
    operation = parts[-1] if parts else ""
    receiver = ".".join(parts[:-1])
    first = arguments[0] if arguments else ""

    api_route = _api_call_route(
        parts, arguments, keyword_arguments or {}, api_prefix=api_prefix
    )
    if api_route:
        relationships.append(InferredRelationship(api_route, "API_CALLS", 0.88))

    if _is_cache_receiver(receiver):
        destination = _literal_or_name(first) or receiver
        if operation in _READ_CACHE_METHODS:
            relationships.append(InferredRelationship(destination, "READS_CACHE", 0.82))
        elif operation in _WRITE_CACHE_METHODS:
            relationships.append(InferredRelationship(destination, "WRITES_CACHE", 0.82))
        elif operation in _INVALIDATE_CACHE_METHODS:
            relationships.append(InferredRelationship(destination, "INVALIDATES_CACHE", 0.86))
    elif _is_query_cache_receiver(receiver):
        destination = _query_cache_destination(first) or receiver
        if operation in _READ_QUERY_CACHE_METHODS:
            relationships.append(InferredRelationship(destination, "READS_CACHE", 0.84))
        elif operation in _WRITE_QUERY_CACHE_METHODS:
            relationships.append(InferredRelationship(destination, "WRITES_CACHE", 0.84))
        elif operation in _INVALIDATE_QUERY_CACHE_METHODS:
            relationships.append(InferredRelationship(destination, "INVALIDATES_CACHE", 0.88))

    db_relation = _database_relationship(original_parts, arguments)
    if db_relation is not None:
        relationships.append(db_relation)

    if lowered in {"os.getenv", "getenv"} or (
        operation == "get" and receiver.rsplit(".", 1)[-1] in {"config", "configuration"}
    ):
        destination = _literal_or_name(first)
        if destination:
            relationships.append(InferredRelationship(destination, "USES_CONFIG", 0.88))
    elif operation in {"useruntimeconfig", "useconfig"} or lowered in {
        "useruntimeconfig",
        "useconfig",
    }:
        relationships.append(InferredRelationship("runtime", "USES_CONFIG", 0.82))
    return _unique(relationships)


def infer_access_relationship(name: str) -> InferredRelationship | None:
    parts = [part for part in name.split(".") if part]
    lowered = [part.lower() for part in parts]
    if len(parts) >= 3 and lowered[:2] in (["process", "env"], ["import", "meta"]):
        if lowered[:2] == ["import", "meta"] and len(parts) >= 4 and lowered[2] == "env":
            return InferredRelationship(parts[3], "USES_CONFIG", 0.95)
        if lowered[:2] == ["process", "env"]:
            return InferredRelationship(parts[2], "USES_CONFIG", 0.95)
    if len(parts) >= 2 and lowered[0] in {"settings", "config", "configuration"}:
        return InferredRelationship(".".join(parts[1:]), "USES_CONFIG", 0.88)
    return None


def sql_table(statement: str) -> str:
    sql = _strip_literal(statement)
    match = re.search(
        r"\b(?:from|into|update|join)\s+([A-Za-z_][\w.]*)",
        sql,
        re.IGNORECASE,
    )
    return match.group(1) if match else ""


def _api_call_route(
    parts: list[str],
    arguments: list[str],
    keyword_arguments: dict[str, str],
    *,
    api_prefix: str = "",
) -> str:
    if not parts or (not arguments and not keyword_arguments):
        return ""
    operation = parts[-1]
    receiver = ".".join(parts[:-1])
    direct_fetch = operation in {
        "fetch",
        "$fetch",
        "usefetch",
        "ofetch",
        "ky",
        "got",
    } and receiver in {
        "",
        "globalthis",
        "window",
    }
    # ofetch/Nuxt clients created with ``$fetch.create`` are callable rather
    # than method-based (for example ``api('/orders')``).  Only apply this
    # rule when the caller supplied a statically proven client prefix; a
    # normal local function must never become an API edge by name alone.
    callable_fetch_client = bool(api_prefix) and not receiver and operation not in HTTP_METHODS
    if (direct_fetch or callable_fetch_client) and arguments:
        path = arguments[0] if _is_static_string(arguments[0]) else ""
        method = _fetch_method(arguments[1] if len(arguments) > 1 else "")
        inline_prefix = ""
        if len(arguments) > 1:
            inline_prefix = _config_literal(arguments[1], "prefixUrl", keep_quotes=True)
            if not inline_prefix:
                inline_prefix = _config_literal(
                    arguments[1], "baseURL", keep_quotes=True
                )
        route = canonical_api_route(method, path) if method and path else ""
        return _prefix_api_route(route, join_api_paths(api_prefix, inline_prefix))

    if operation == "axios" and not receiver:
        return _config_api_route(", ".join(arguments))

    if operation == "request" and (_is_http_client(parts[:-1]) or api_prefix):
        method_value = (
            arguments[0] if arguments else keyword_arguments.get("method", "")
        )
        path_value = (
            arguments[1] if len(arguments) >= 2 else keyword_arguments.get("url", "")
        )
        if method_value and path_value:
            method = _http_method_literal(method_value)
            path = path_value if _is_static_string(path_value) else ""
            route = canonical_api_route(method, path) if method and path else ""
            return _prefix_api_route(route, api_prefix)
        route = _config_api_route(arguments[0]) if arguments else ""
        return _prefix_api_route(route, api_prefix)

    method = ""
    if operation in HTTP_METHODS and (_is_http_client(parts[:-1]) or api_prefix):
        method = operation
    path = arguments[0] if arguments else keyword_arguments.get("url", "")
    if not method or not _is_static_string(path):
        return ""
    return canonical_api_route(method, join_api_paths(api_prefix, path))


def javascript_http_client_prefixes(source: str) -> dict[str, str]:
    """Return stable local HTTP-client base paths from static factory calls."""
    masked = _mask_javascript_non_code(source)
    factory = re.compile(
        r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*"
        r"(?:axios|ky|ofetch|got|\$fetch)\.(?:create|extend)\s*\(",
        re.IGNORECASE,
    )
    candidates: dict[str, str] = {}
    invalid: set[str] = set()
    for match in factory.finditer(masked):
        name = match.group(1)
        config = _first_javascript_call_argument(source, masked, match.end())
        prefix = _config_literal(config, "baseURL", keep_quotes=True)
        if not prefix:
            prefix = _config_literal(config, "prefixUrl", keep_quotes=True)
        normalized = normalize_api_path(prefix) if prefix else ""
        if not normalized:
            continue
        if name in candidates:
            invalid.add(name)
        else:
            candidates[name] = normalized
    for name in tuple(candidates):
        assignment_pattern = re.compile(
            rf"(?<![.\w$]){re.escape(name)}\s*(?<![=])=(?!=)"
        )
        mutation_pattern = re.compile(
            rf"\b{re.escape(name)}\s*\.\s*"
            rf"(?:defaults\s*\.\s*)?(?:baseurl|prefixurl)\s*(?<![=])=(?!=)",
            re.IGNORECASE,
        )
        if (
            name in invalid
            or len(assignment_pattern.findall(masked)) != 1
            or mutation_pattern.search(masked)
        ):
            candidates.pop(name, None)
    return candidates


def javascript_http_client_aliases(
    source: str, prefixes: Mapping[str, str]
) -> dict[str, str]:
    """Return stable aliases for proven callable HTTP clients."""

    masked = _mask_javascript_non_code(source)
    candidates: dict[str, str] = {}
    invalid: set[str] = set()
    declarations: dict[str, tuple[int, int]] = {}
    pattern = re.compile(
        r"\bconst\s+([A-Za-z_$][\w$]*)\s*=\s*"
        r"([A-Za-z_$][\w$]*)\s*(?=;|$|,)"
    )
    for match in pattern.finditer(masked):
        alias, client = match.group(1), match.group(2)
        if client not in prefixes or alias == client or alias in invalid:
            continue
        if alias in candidates:
            candidates.pop(alias, None)
            invalid.add(alias)
            continue
        candidates[alias] = prefixes[client]
        declarations[alias] = (match.start(), match.end())
    for alias in tuple(candidates):
        start, end = declarations[alias]
        assignments = list(
            re.finditer(
                rf"(?<![.\w$]){re.escape(alias)}\s*(?<![=])=(?!=)", masked
            )
        )
        if len(assignments) != 1 or not start <= assignments[0].start() < end:
            candidates.pop(alias, None)
    return candidates


def javascript_http_method_aliases(
    source: str, prefixes: Mapping[str, str]
) -> dict[str, str]:
    """Resolve module-level method aliases without guessing lexical identity.

    Only const bindings to proven client methods are accepted. Every other
    bare occurrence must be a direct call after the declaration. A parameter,
    local binding, reassignment, callback reference or unsupported use rejects
    the alias for the entire file; this deliberately favors precision over
    speculative per-scope resolution. Clients and aliases declared inside a
    function/block remain ordinary source evidence.
    """
    masked = _mask_javascript_non_code(source)
    opening = [i for i, char in enumerate(masked) if char == "{"]
    closing = [i for i, char in enumerate(masked) if char == "}"]

    def at_module(offset: int) -> bool:
        return bisect_left(opening, offset) == bisect_left(closing, offset)

    local_clients = {
        match.group(1): match.start()
        for match in re.finditer(
            r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*"
            r"(?:axios|ky|ofetch|got|\$fetch)\.(?:create|extend)\s*\(", masked
        )
    }
    candidates: dict[str, str] = {}
    invalid: set[str] = set()
    declarations: dict[str, tuple[int, int]] = {}

    def bind(alias: str, client: str, method: str, start: int, end: int) -> None:
        if (
            alias in invalid or client not in prefixes or method not in HTTP_METHODS
            or alias == client or not at_module(start)
            or (client in local_clients and local_clients[client] >= start)
            or (client in local_clients and not at_module(local_clients[client]))
        ):
            return
        if alias in candidates:
            candidates.pop(alias, None)
            invalid.add(alias)
            return
        candidates[alias] = f"{client}.{method}"
        declarations[alias] = (start, end)

    direct = re.compile(
        r"\bconst\s+([A-Za-z_$][\w$]*)\s*=\s*"
        r"([A-Za-z_$][\w$]*)\s*\.\s*([A-Za-z_$][\w$]*)\s*(?=;|$|,)"
    )
    for match in direct.finditer(masked):
        bind(match.group(1), match.group(2), match.group(3), match.start(), match.end())

    destructured = re.compile(
        r"\bconst\s*\{(?P<body>[^{}]*)\}\s*=\s*"
        r"(?P<client>[A-Za-z_$][\w$]*)\s*(?=;|$|,)"
    )
    for match in destructured.finditer(masked):
        client = match.group("client")
        if client not in prefixes or not at_module(match.start()):
            continue
        pairs: list[tuple[str, str]] = []
        for item in match.group("body").split(","):
            if not item.strip():
                continue
            pair = re.fullmatch(
                r"\s*([A-Za-z_$][\w$]*)(?:\s*:\s*([A-Za-z_$][\w$]*))?\s*", item
            )
            if pair is None:
                pairs = []
                break
            pairs.append((pair.group(1), pair.group(2) or pair.group(1)))
        for method, alias in pairs:
            bind(alias, client, method, match.start(), match.end())

    tokens: dict[str, list[re.Match[str]]] = {name: [] for name in candidates}
    for token in re.finditer(r"(?<![\w$])([A-Za-z_$][\w$]*)(?![\w$])", masked):
        if token.group(1) in tokens:
            tokens[token.group(1)].append(token)
    for alias in tuple(candidates):
        start, end = declarations[alias]
        for token in tokens[alias]:
            if start <= token.start() < end:
                continue
            before = masked[:token.start()].rstrip()
            if before.endswith("."):
                continue  # An object property is a different lexical binding.
            after = masked[token.end():].lstrip()
            if (
                token.start() < end or not after.startswith("(")
                or re.search(r"\b(?:function|class|new)\s*$", before)
                or re.match(r"\([^()]*\)\s*(?:=>|\{)", after)
            ):
                candidates.pop(alias, None)
                break
    return candidates


def javascript_import_targets(path: str, source: str) -> dict[str, str]:
    """Resolve conservative ESM/CommonJS bindings to qualified exports."""
    targets: dict[str, str] = {}
    invalid: set[str] = set()
    masked = _mask_javascript_non_code(source)

    def bind(local: str, target: str) -> None:
        if local in invalid:
            return
        if local in targets:
            targets.pop(local, None)
            invalid.add(local)
            return
        targets[local] = target

    pattern = re.compile(
        r"\bimport\s+(.+?)\s+from\s+(['\"])([^'\"]+)\2",
        re.DOTALL,
    )
    for match in pattern.finditer(source):
        if masked[match.start() : match.start() + 6] != "import":
            continue
        bindings = match.group(1).strip()
        module = _javascript_module_target(path, match.group(3))
        if not module:
            continue
        default_match = re.match(r"([A-Za-z_$][\w$]*)", bindings)
        if default_match and not bindings.startswith(("{", "*")):
            bind(default_match.group(1), f"{module}.default")
        named = re.search(r"\{([^}]*)\}", bindings, re.DOTALL)
        if named:
            for item in named.group(1).split(","):
                parts = re.split(r"\s+as\s+", item.strip(), maxsplit=1)
                if not parts or not parts[0].strip():
                    continue
                exported = parts[0].strip()
                local = parts[-1].strip()
                if re.fullmatch(r"[A-Za-z_$][\w$]*", local):
                    bind(local, f"{module}.{exported}")
        namespace = re.search(r"\*\s+as\s+([A-Za-z_$][\w$]*)", bindings)
        if namespace:
            bind(namespace.group(1), module)

    require_pattern = re.compile(
        r"\bconst\s+(\{[^}]*\}|[A-Za-z_$][\w$]*)\s*=\s*"
        r"require\s*\(\s*(['\"])([^'\"]+)\2\s*\)"
        r"(?:\s*\.\s*([A-Za-z_$][\w$]*))?(?!\s*\.)",
        re.DOTALL,
    )
    for match in require_pattern.finditer(source):
        if masked[match.start() : match.start() + 5] != "const":
            continue
        module = _javascript_module_target(path, match.group(3))
        if not module:
            continue
        binding = match.group(1).strip()
        selected_export = match.group(4)
        if not binding.startswith("{"):
            bind(binding, f"{module}.{selected_export or 'default'}")
            continue
        if selected_export:
            continue
        for item in binding[1:-1].split(","):
            parts = item.strip().split(":", maxsplit=1)
            exported = parts[0].strip() if parts else ""
            local = parts[-1].strip() if parts else ""
            if not re.fullmatch(r"[A-Za-z_$][\w$]*", exported):
                continue
            if re.fullmatch(r"[A-Za-z_$][\w$]*", local):
                bind(local, f"{module}.{exported}")
    return targets


def javascript_exported_http_client_prefixes(
    path: str, source: str
) -> dict[str, str]:
    """Bind proven local HTTP clients to explicit ESM/CommonJS exports."""
    local = javascript_http_client_prefixes(source)
    if not local:
        return {}
    module = _javascript_module_name(path)
    masked = _mask_javascript_non_code(source)
    exported: dict[str, str] = {}
    invalid: set[str] = set()

    def bind(export_name: str, local_name: str) -> None:
        prefix = local.get(local_name)
        if not prefix:
            return
        target = f"{module}.{export_name}"
        if target in exported:
            invalid.add(target)
        else:
            exported[target] = prefix

    for local_name in local:
        escaped = re.escape(local_name)
        if re.search(rf"\bexport\s+default\s+{escaped}\b", masked):
            bind("default", local_name)
        if re.search(
            rf"\bexport\s+(?:const|let|var)\s+{escaped}\b", masked
        ):
            bind(local_name, local_name)
        if re.search(rf"\bmodule\.exports\s*=\s*{escaped}\b", masked):
            bind("default", local_name)
        for match in re.finditer(
            rf"\bexports\.([A-Za-z_$][\w$]*)\s*=\s*{escaped}\b", masked
        ):
            bind(match.group(1), local_name)
    export_list = re.compile(r"\bexport\s*\{([^}]*)\}", re.DOTALL)
    for match in export_list.finditer(source):
        if masked[match.start() : match.start() + 6] != "export":
            continue
        for item in match.group(1).split(","):
            parts = re.split(r"\s+as\s+", item.strip(), maxsplit=1)
            if not parts or not parts[0].strip():
                continue
            local_name = parts[0].strip()
            export_name = parts[-1].strip()
            if re.fullmatch(r"[A-Za-z_$][\w$]*", export_name):
                bind(export_name, local_name)
    for target in invalid:
        exported.pop(target, None)
    return exported


def javascript_http_client_reexports(path: str, source: str) -> dict[str, str]:
    """Return explicit ESM re-export targets without guessing star exports."""
    module = _javascript_module_name(path)
    masked = _mask_javascript_non_code(source)
    reexports: dict[str, str] = {}
    invalid: set[str] = set()
    pattern = re.compile(
        r"\bexport\s*\{([^}]*)\}\s*from\s*(['\"])([^'\"]+)\2",
        re.DOTALL,
    )
    for match in pattern.finditer(source):
        if masked[match.start() : match.start() + 6] != "export":
            continue
        source_module = _javascript_module_target(path, match.group(3))
        if not source_module:
            continue
        for item in match.group(1).split(","):
            parts = re.split(r"\s+as\s+", item.strip(), maxsplit=1)
            imported_name = parts[0].strip() if parts else ""
            export_name = parts[-1].strip() if parts else ""
            if not re.fullmatch(r"[A-Za-z_$][\w$]*", imported_name):
                continue
            if not re.fullmatch(r"[A-Za-z_$][\w$]*", export_name):
                continue
            target = f"{module}.{export_name}"
            source_target = f"{source_module}.{imported_name}"
            if target in reexports:
                invalid.add(target)
            else:
                reexports[target] = source_target
    for target in invalid:
        reexports.pop(target, None)
    return reexports


def javascript_return_reexports(path: str, source: str) -> dict[str, str]:
    """Return explicit return aliases; an empty target records export ambiguity.

    Keeping ambiguity in the result lets the repository pass invalidate a
    conflicting local function too, rather than silently dropping one export.
    Star exports are deliberately not expanded.
    """
    module = javascript_module_name(path)
    masked = _mask_javascript_non_code(source)
    reexports: dict[str, str] = {}
    invalid: set[str] = set()
    local_exports = {
        f"{module}.{match.group(1)}"
        for match in re.finditer(
            r"\bexport\s+(?:(?:default|async)\s+)*(?:function|const|let|var|class)\s+([A-Za-z_$][\w$]*)",
            masked,
        )
    }
    if re.search(r"\bexport\s+default\b", masked):
        local_exports.add(f"{module}.default")
    pattern = re.compile(
        r"\bexport\s*\{([^}]*)\}\s*from\s*(['\"])([^'\"]+)\2",
        re.DOTALL,
    )
    for match in pattern.finditer(source):
        if masked[match.start() : match.start() + 6] != "export":
            continue
        source_module = javascript_module_target(path, match.group(3))
        if not source_module:
            continue
        for item in match.group(1).split(","):
            parts = re.split(r"\s+as\s+", item.strip(), maxsplit=1)
            imported_name = parts[0].strip() if parts else ""
            export_name = parts[-1].strip() if parts else ""
            if not re.fullmatch(r"[A-Za-z_$][\w$]*", imported_name):
                continue
            if not re.fullmatch(r"[A-Za-z_$][\w$]*", export_name):
                continue
            target = f"{module}.{export_name}"
            source_target = f"{source_module}.{imported_name}"
            if target in reexports or target in local_exports:
                invalid.add(target)
            else:
                reexports[target] = source_target
    for target in invalid:
        reexports[target] = ""
    return reexports


def javascript_imported_http_client_prefixes(
    path: str,
    source: str,
    exported_prefixes: dict[str, str],
) -> dict[str, str]:
    return {
        local: exported_prefixes[target]
        for local, target in javascript_import_targets(path, source).items()
        if target in exported_prefixes
    }


def _javascript_module_name(path: str) -> str:
    module_path = javascript_module_name(path)
    module_path = re.sub(r"(?:^|\.)index$", "", module_path)
    return module_path


def javascript_module_name(path: str) -> str:
    """Return the canonical dotted module identity for a JS/TS source file."""
    module_path = Path(path).as_posix()
    module_path = re.sub(r"\.d\.[A-Za-z0-9]+$", "", module_path)
    module_path = re.sub(r"\.[A-Za-z0-9]+$", "", module_path)
    return module_path.replace("/", ".").strip(".")


def javascript_module_target(path: str, source: str) -> str:
    """Normalize a JavaScript import specifier to the repository module name.

    Relative specifiers are resolved from the importing file and normalized in
    the same dotted form used by the code index. Bare package specifiers stay
    unchanged so external dependencies remain distinguishable from local
    modules. Paths that escape the repository-relative root are rejected.
    """
    source = source.strip()
    if not source:
        return ""
    if not source.startswith("."):
        from myagent.javascript_paths import resolve_javascript_path
        resolved = resolve_javascript_path(path, source)
        if resolved == "":
            return f"unresolved-alias:{source}"
        if resolved is not None:
            source = "./" + posixpath.relpath(resolved, posixpath.dirname(path) or ".")
    if not source.startswith("."):
        # Preserve package/builtin specifiers exactly (for example
        # ``vitest/node`` or ``node:fs``); these are not repository modules.
        return source
    parent_parts = [
        part
        for part in Path(path).parent.as_posix().split("/")
        if part not in {"", "."}
    ]
    resolved_parts = list(parent_parts)
    for part in source.replace("\\", "/").split("/"):
        if part in {"", "."}:
            continue
        if part == "..":
            if not resolved_parts:
                return ""
            resolved_parts.pop()
            continue
        resolved_parts.append(part)
    if not resolved_parts:
        return ""
    module_path = "/".join(resolved_parts)
    module_path = posixpath.normpath(module_path)
    module_path = re.sub(r"/index(?:\.[A-Za-z0-9]+)?$", "", module_path)
    module_path = re.sub(r"\.d\.[A-Za-z0-9]+$", "", module_path)
    module_path = re.sub(r"\.[A-Za-z0-9]+$", "", module_path)
    return re.sub(r"\.{2,}", ".", module_path.replace("/", ".")).strip(".")


def _javascript_module_target(path: str, source: str) -> str:
    """Backward-compatible private alias for the shared resolver."""
    return javascript_module_target(path, source)


def _prefix_api_route(route: str, prefix: str) -> str:
    if not route or not prefix:
        return route
    method, separator, path = route.partition(" ")
    if not separator:
        return ""
    return canonical_api_route(method, join_api_paths(prefix, path))


def _first_javascript_call_argument(
    source: str, masked: str, start: int
) -> str:
    depth = 0
    for index in range(start, len(masked)):
        character = masked[index]
        if character in "{[(":
            depth += 1
        elif character in "}])":
            if character == ")" and depth == 0:
                return source[start:index].strip()
            if depth:
                depth -= 1
        elif character == "," and depth == 0:
            return source[start:index].strip()
    return ""


_JAVASCRIPT_NON_CODE_START = re.compile(r"""['"`/]""")
_JAVASCRIPT_QUOTE_END = {
    quote: re.compile(r"\\[\s\S]|" + re.escape(quote))
    for quote in ("'", '"', "`")
}


def _mask_javascript_non_code(source: str) -> str:
    """Preserve the existing mask, skipping ordinary text in native scans."""
    parts: list[str] = []
    cursor = scan = 0
    while match := _JAVASCRIPT_NON_CODE_START.search(source, scan):
        start = match.start()
        character = source[start]
        if character == "/":
            if source.startswith("//", start):
                end = source.find("\n", start + 2)
                if end < 0:
                    end = len(source)
            elif source.startswith("/*", start):
                end = source.find("*/", start + 2)
                end = len(source) if end < 0 else end + 2
            else:
                scan = start + 1
                continue
        else:
            end = len(source)
            for token in _JAVASCRIPT_QUOTE_END[character].finditer(source, start + 1):
                if token.group() == character:
                    end = token.end()
                    break
        parts.append(source[cursor:start])
        # Match the old character positions exactly, including CRLF, escaped
        # newlines, templates and unterminated literals/comments. Only LF is
        # retained inside a masked span; ordinary source is copied verbatim.
        parts.append("\n".join(" " * len(line) for line in source[start:end].split("\n")))
        cursor = scan = end
    parts.append(source[cursor:])
    return "".join(parts)


def _fetch_method(options: str) -> str:
    if not options:
        return "GET"
    method = _config_literal(options, "method").lower()
    if method:
        return method if method in HTTP_METHODS else ""
    if not (options.strip().startswith("{") and options.strip().endswith("}")):
        return ""
    if _config_has_key(options, "method"):
        return ""
    return "GET"


def _is_http_client(parts: list[str]) -> bool:
    return any(
        token in {
            "api",
            "axios",
            "client",
            "http",
            "httpx",
            "request",
            "requests",
            "ky",
            "ofetch",
            "got",
            "superagent",
            "$fetch",
        }
        or token.endswith(("api", "client"))
        for token in parts
    )


def _http_method_literal(value: str) -> str:
    if not _is_static_string(value):
        return ""
    method = _strip_literal(value).strip().lower()
    return method if method in HTTP_METHODS else ""


def _config_api_route(config: str) -> str:
    method = _config_literal(config, "method").lower()
    if not method and not _config_has_key(config, "method"):
        method = "get"
    path = _config_literal(config, "url", keep_quotes=True)
    if method not in HTTP_METHODS or not path:
        return ""
    prefix = _config_literal(config, "baseURL", keep_quotes=True)
    if not prefix:
        prefix = _config_literal(config, "base_url", keep_quotes=True)
    return canonical_api_route(method, join_api_paths(prefix, path))


def _config_literal(config: str, key: str, *, keep_quotes: bool = False) -> str:
    match = _top_level_config_key(config, key)
    if match is None:
        return ""
    cursor = match.end()
    while cursor < len(config) and config[cursor].isspace():
        cursor += 1
    if cursor >= len(config) or config[cursor] not in {'"', "'", "`"}:
        return ""
    quote = config[cursor]
    start = cursor
    cursor += 1
    escaped = False
    while cursor < len(config):
        character = config[cursor]
        if escaped:
            escaped = False
        elif character == "\\":
            escaped = True
        elif character == quote:
            literal = config[start : cursor + 1]
            return literal if keep_quotes else literal[1:-1]
        cursor += 1
    return ""


def _config_has_key(config: str, key: str) -> bool:
    return _top_level_config_key(config, key) is not None


def _top_level_config_key(config: str, key: str) -> re.Match[str] | None:
    pattern = re.compile(
        rf"(?:['\"]{re.escape(key)}['\"]|\b{re.escape(key)}\b)\s*:",
        re.IGNORECASE,
    )
    for match in pattern.finditer(config):
        depth, inside_string = _nesting_state_at(config, match.start())
        if depth == 1 and not inside_string:
            return match
    return None


def _nesting_state_at(value: str, position: int) -> tuple[int, bool]:
    depth = 0
    quote = ""
    escaped = False
    for character in value[:position]:
        if quote:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == quote:
                quote = ""
            continue
        if character in {'"', "'", "`"}:
            quote = character
        elif character in "{[(":
            depth += 1
        elif character in "}])" and depth:
            depth -= 1
    return depth, bool(quote)


def _is_static_string(value: str) -> bool:
    value = value.strip()
    if len(value) >= 3 and value[0].lower() in {"b", "f", "r", "u"}:
        value = value[1:]
    return len(value) >= 2 and value[0] in {'"', "'", "`"} and value[-1] == value[0]


def _database_relationship(
    parts: list[str], arguments: list[str]
) -> InferredRelationship | None:
    if not parts:
        return None
    lowered_parts = [part.lower() for part in parts]
    operation = lowered_parts[-1]
    receiver_parts = parts[:-1]
    lowered_receiver_parts = lowered_parts[:-1]
    receiver = ".".join(receiver_parts)
    first = arguments[0] if arguments else ""

    if len(parts) >= 3 and lowered_parts[-2] == "objects":
        entity = parts[-3]
        if operation not in _READ_DB_METHODS | _WRITE_DB_METHODS:
            return None
        edge_type = "WRITES_DB" if operation in _WRITE_DB_METHODS else "READS_DB"
        return InferredRelationship(entity, edge_type, 0.84)
    if len(parts) >= 3 and "prisma" in lowered_parts[:-2]:
        entity = parts[-2]
        if operation not in _READ_DB_METHODS | _WRITE_DB_METHODS:
            return None
        edge_type = "WRITES_DB" if operation in _WRITE_DB_METHODS else "READS_DB"
        return InferredRelationship(entity, edge_type, 0.86)
    if _is_database_receiver(lowered_receiver_parts):
        table = sql_table(first)
        if operation in {"query", "execute", "fetch", "fetchall", "fetchone"}:
            statement = _strip_literal(first).lstrip().lower()
            edge_type = "WRITES_DB" if statement.startswith(("delete", "insert", "update", "merge")) else "READS_DB"
            return InferredRelationship(table or receiver, edge_type, 0.78)
        if operation in _WRITE_DB_METHODS:
            return InferredRelationship(_literal_or_name(first) or receiver, "WRITES_DB", 0.74)
        if operation in _READ_DB_METHODS:
            return InferredRelationship(_literal_or_name(first) or receiver, "READS_DB", 0.74)
    if receiver_parts and any(
        token.endswith("repo") or token.endswith("repository")
        for token in lowered_receiver_parts
    ):
        if operation in _WRITE_DB_METHODS:
            return InferredRelationship(_literal_or_name(first) or receiver, "WRITES_DB", 0.7)
        if operation in _READ_DB_METHODS:
            return InferredRelationship(_literal_or_name(first) or receiver, "READS_DB", 0.7)
    return None


def _is_cache_receiver(receiver: str) -> bool:
    # Repository code commonly wraps caches instead of calling a bare
    # ``cache``/``redis`` object.  Keep this deterministic and name-based, but
    # recognize the conventional prefixes/suffixes used by clients, stores,
    # managers, and per-domain caches (for example ``redis_client`` or
    # ``order_cache``).  The receiver is already lower-cased by the caller.
    markers = ("cache", "redis", "memcache", "memcached")
    return any(
        any(marker in token for marker in markers)
        for token in receiver.split(".")
        if token
    )


def _is_query_cache_receiver(receiver: str) -> bool:
    """Recognize statically named TanStack/React Query cache clients.

    Generic ``client`` receivers are intentionally excluded.  The explicit
    query-cache names provide enough evidence to connect query reads and
    invalidations without turning ordinary application clients into cache
    boundaries.
    """

    names = {"queryclient", "query_client", "query_cache", "querycache"}
    return any(token in names for token in receiver.split(".") if token)


def _query_cache_destination(value: str) -> str:
    """Return a bounded static query key from a React Query call argument."""

    raw = value.strip()
    if not raw:
        return ""
    # invalidateQueries({ queryKey: ['orders'] }) is the common object form.
    match = re.search(
        r"(?:['\"]?queryKey['\"]?)\s*:\s*(\[[^\]]*\]|['\"][^'\"]*['\"])",
        raw,
        re.IGNORECASE,
    )
    if match:
        return _literal_or_name(match.group(1))
    return _literal_or_name(raw)


def _is_database_receiver(parts: list[str]) -> bool:
    """Recognize conventional database wrapper names conservatively.

    The index must follow real persistence boundaries without treating every
    method that happens to be called ``query`` or ``save`` as a database. A
    receiver token with a storage marker is strong enough evidence for the
    existing operation-specific rules (``execute``, ``fetch``, ``save``, ...).
    """

    markers = {
        "db",
        "database",
        "sql",
        "orm",
        "session",
        "connection",
        "cursor",
        "transaction",
    }
    wrapper_words = {
        "client",
        "connection",
        "cursor",
        "engine",
        "manager",
        "pool",
        "repo",
        "repository",
        "session",
        "store",
        "transaction",
    }
    for token in parts:
        if not token:
            continue
        pieces = tuple(piece for piece in re.split(r"[_-]+", token) if piece)
        if token in markers:
            return True
        marker_pieces = tuple(piece for piece in pieces if piece in markers)
        non_marker_wrapper = any(
            piece in (wrapper_words - markers) for piece in pieces
        )
        if marker_pieces and (non_marker_wrapper or len(marker_pieces) >= 2):
            return True
        if any(
            token.startswith(marker)
            and token[len(marker) :].strip("_-") in wrapper_words
            for marker in markers
        ):
            return True
    return False


def _strip_literal(value: str) -> str:
    value = value.strip()
    if len(value) >= 3 and value[0].lower() in {"b", "f", "r", "u"}:
        value = value[1:]
    if len(value) >= 2 and value[0] in {'"', "'", "`"} and value[-1] == value[0]:
        return value[1:-1]
    return value


def _literal_or_name(value: str) -> str:
    value = _strip_literal(value).strip()
    return value


def _unique(
    relationships: list[InferredRelationship],
) -> list[InferredRelationship]:
    seen: set[tuple[str, str]] = set()
    result: list[InferredRelationship] = []
    for relationship in relationships:
        key = (relationship.destination, relationship.edge_type)
        if key not in seen:
            seen.add(key)
            result.append(relationship)
    return result

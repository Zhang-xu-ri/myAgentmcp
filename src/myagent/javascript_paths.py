"""Source-backed project aliases without evaluating project configuration.

The active resolver belongs to one index operation. ContextVar keeps native,
fallback and framework helpers on the same bindings without process-wide
state or rewriting the source text used as evidence.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
import json
import posixpath
import re

from myagent.errors import PolicyError
from myagent.javascript_aliases import _mask_javascript_non_code
from myagent.workspace import Workspace, decode_text


_ACTIVE: ContextVar[JavaScriptPathAliases | None] = ContextVar("javascript_path_aliases", default=None)
_VITE = re.compile(r"vite\.config\.(?:[cm]?[jt]s)$")
_TSCONFIG = re.compile(r"(?:ts|js)config(?:\.[\w.-]+)?\.json$")
_EXTENSIONS = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".cts", ".vue")


def is_alias_config(path: str) -> bool:
    name = posixpath.basename(path)
    return bool(_VITE.fullmatch(name) or _TSCONFIG.fullmatch(name))


def is_json_alias_config(path: str) -> bool:
    return bool(_TSCONFIG.fullmatch(posixpath.basename(path)))


def resolve_javascript_path(path: str, specifier: str) -> str | None:
    if specifier.startswith("."):
        return _inside(posixpath.dirname(path), specifier)
    resolver = _ACTIVE.get()
    return resolver.resolve(path, specifier) if resolver is not None else None


@contextmanager
def using_javascript_paths(resolver: JavaScriptPathAliases | None):
    token = _ACTIVE.set(resolver)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def _inside(base: str, value: str) -> str | None:
    if not value or re.search(r"[\\\x00?#:]", value) or value.startswith("/"):
        return None
    target = posixpath.normpath(posixpath.join(base, value))
    if target == ".." or target.startswith("../"):
        return None
    return target


@dataclass(frozen=True)
class _Rule:
    pattern: str
    targets: tuple[str, ...]
    wildcard: bool = False

    def suffix(self, specifier: str) -> str | None:
        if self.wildcard:
            before, after = self.pattern.split("*")
            if specifier.startswith(before) and specifier.endswith(after) and len(specifier) >= len(before) + len(after):
                return specifier[len(before):len(specifier) - len(after) if after else None]
        elif specifier == self.pattern:
            return ""
        elif self.pattern.endswith("/") and specifier.startswith(self.pattern):
            return specifier[len(self.pattern):]
        elif specifier.startswith(self.pattern + "/"):
            return specifier[len(self.pattern) + 1:]
        return None


@dataclass(frozen=True)
class _Config:
    path: str
    rules: tuple[_Rule, ...]
    dependencies: tuple[str, ...]
    base_url: str | None = None
    valid: bool = True
    paths_base: str | None = None


class JavaScriptPathAliases:
    def __init__(
        self,
        workspace: Workspace,
        paths: list[str],
        max_bytes: int,
        *,
        workspace_discovered: bool = False,
    ):
        self._workspace = workspace
        self._paths = set(paths)
        self._max_bytes = max_bytes
        self._workspace_discovered = workspace_discovered
        self._validated_available: set[str] = set()
        self._rejected_available: set[str] = set()
        self.sources: dict[str, tuple[str, str]] = {}
        self.available: set[str] = set()
        for path in paths:
            suffix = posixpath.splitext(path)[1].lower()
            if suffix not in _EXTENSIONS and suffix != ".json":
                continue
            normalized_path = path.replace("\\", "/")
            safe_discovered_path = (
                workspace_discovered
                and not normalized_path.startswith("/")
                and ".." not in normalized_path.split("/")
                and not workspace.is_protected(normalized_path)
            )
            if safe_discovered_path and suffix in _EXTENSIONS and not is_alias_config(path):
                self.available.add(path)
                continue
            try:
                _rel, absolute = workspace.require_readable(path)
                metadata = absolute.stat()
                if metadata.st_size > max_bytes:
                    continue
                if posixpath.splitext(path)[1] in _EXTENSIONS:
                    self.available.add(path)
                if is_alias_config(path):
                    snapshot = workspace.snapshot(path)
                    self.sources[path] = (decode_text(snapshot.content or b""), snapshot.sha256 or "")
            except (OSError, ValueError, PolicyError):
                continue
        self.configs: dict[str, _Config] = {}
        for path in paths:
            if is_alias_config(path):
                self._load(path, ())
        self.digest = hashlib.sha256(json.dumps({
            "configs": {path: self.sources.get(path, ("", "unavailable"))[1] for path in sorted(self.configs)},
            "available": sorted(self.available),
        }, sort_keys=True).encode()).hexdigest() if self.configs else ""
        self.used: dict[str, set[str]] = {}
        self._scope_cache: dict[str, tuple[_Config, ...]] = {}

    def _load(self, path: str, stack: tuple[str, ...]) -> _Config:
        if path in stack or len(stack) >= 20:
            return _Config(path, (), (path,), valid=False)
        if path in self.configs:
            return self.configs[path]
        # A relative extends may name any JSON file, not just tsconfig.*.json.
        if path not in self.sources and path in self._paths and path.endswith(".json"):
            try:
                _relative, absolute = self._workspace.require_readable(path)
                if absolute.stat().st_size <= self._max_bytes:
                    snapshot = self._workspace.snapshot(path)
                    self.sources[path] = (decode_text(snapshot.content or b""), snapshot.sha256 or "")
            except (OSError, ValueError, PolicyError):
                pass
        if path not in self.sources:
            config = _Config(path, (), (path,), valid=False)
        elif path.endswith(".json"):
            config = self._typescript(path, stack + (path,))
        else:
            config = _vite_config(path, self.sources[path][0])
        self.configs[path] = config
        return config

    def _typescript(self, path: str, stack: tuple[str, ...]) -> _Config:
        try:
            payload = _jsonc(self.sources[path][0])
            if not isinstance(payload, dict):
                raise ValueError("configuration must be an object")
            inherited = _Config(path, (), ())
            if "extends" in payload:
                parent = payload["extends"]
                if not isinstance(parent, str) or not parent.startswith("."):
                    raise ValueError("non-relative extends")
                target = _inside(posixpath.dirname(path), parent)
                if target is None:
                    raise ValueError("extends escapes repository")
                if not target.endswith(".json"):
                    target += ".json"
                inherited = self._load(target, stack)
                if not inherited.valid:
                    raise ValueError("unresolved extends")
            options = payload.get("compilerOptions", {})
            if not isinstance(options, dict):
                raise ValueError("compilerOptions must be an object")
            base = inherited.base_url
            if "baseUrl" in options:
                value = options["baseUrl"]
                base = _inside(posixpath.dirname(path), value) if isinstance(value, str) else None
                if base is None:
                    raise ValueError("unsupported baseUrl")
            rules = inherited.rules
            paths_base = inherited.paths_base
            if "baseUrl" in options and "paths" not in options and rules:
                assert base is not None and paths_base is not None
                rebased = []
                for rule in rules:
                    targets = tuple(_inside(base, posixpath.relpath(target, paths_base or ".")) for target in rule.targets)
                    if any(target is None for target in targets):
                        raise ValueError("inherited path escapes repository")
                    rebased.append(_Rule(rule.pattern, targets, rule.wildcard))
                rules, paths_base = tuple(rebased), base
            if "paths" in options:
                mappings = options["paths"]
                if not isinstance(mappings, dict):
                    raise ValueError("paths must be an object")
                collected = []
                for pattern, values in mappings.items():
                    if not pattern or pattern.count("*") > 1 or not isinstance(values, list) or not values:
                        raise ValueError("unsupported path mapping")
                    targets = []
                    for value in values:
                        if not isinstance(value, str) or value.count("*") > pattern.count("*"):
                            raise ValueError("unsupported path target")
                        target = _inside(base if base is not None else posixpath.dirname(path), value)
                        if target is None:
                            raise ValueError("path target escapes repository")
                        targets.append(target)
                    collected.append(_Rule(pattern, tuple(targets), "*" in pattern))
                # TypeScript chooses an exact key before the longest wildcard prefix.
                rules = tuple(sorted(collected, key=lambda rule: (
                    rule.wildcard, -len(rule.pattern.split("*")[0]), -len(rule.pattern),
                )))
                paths_base = base if base is not None else posixpath.dirname(path)
            return _Config(path, rules, tuple(sorted({path, *inherited.dependencies})), base, paths_base=paths_base)
        except (ValueError, TypeError, RecursionError):
            return _Config(path, (), (path,), valid=False)

    def _scopes(self, path: str) -> tuple[_Config, ...]:
        directory = posixpath.dirname(path)
        if directory in self._scope_cache:
            return self._scope_cache[directory]
        cache_key = directory
        selected: dict[str, _Config] = {}
        while True:
            local: dict[str, list[_Config]] = {}
            for config in self.configs.values():
                if posixpath.dirname(config.path) != directory:
                    continue
                name = posixpath.basename(config.path)
                kind = "vite" if _VITE.fullmatch(name) else "typescript" if name in {"tsconfig.json", "jsconfig.json"} else ""
                if kind and kind not in selected:
                    local.setdefault(kind, []).append(config)
            for kind, candidates in local.items():
                selected[kind] = candidates[0] if len(candidates) == 1 else _Config("", (), (), valid=False)
            if not directory:
                break
            directory = posixpath.dirname(directory)
        result = tuple(selected.values())
        self._scope_cache[cache_key] = result
        return result

    def resolve(self, path: str, specifier: str) -> str | None:
        if specifier.startswith((".", "/")) or re.search(r"[\\\x00?:]", specifier) or "#" in specifier[1:]:
            return None
        candidates: set[str] = set()
        dependencies: set[str] = set()
        matched = False
        unresolved = False
        for config in self._scopes(path):
            if not config.valid:
                return None
            selected = None
            config_matched = False
            for rule in config.rules:
                suffix = rule.suffix(specifier)
                # Exact TS path keys do not match arbitrary subpaths.
                if not rule.wildcard and config.path.endswith(".json") and specifier != rule.pattern:
                    suffix = None
                if suffix is None:
                    continue
                matched = True
                config_matched = True
                for target in rule.targets:
                    proposed = target.replace("*", suffix) if rule.wildcard else posixpath.join(target, suffix) if suffix else target
                    selected = self._file(proposed)
                    if selected is not None:
                        break
                break
            if selected is None and config.base_url is not None and not config_matched:
                target = _inside(config.base_url, specifier)
                selected = self._file(target) if target is not None else None
            if (config_matched and not selected) or selected == "":
                unresolved = True
            if selected:
                candidates.add(selected)
                dependencies.update(config.dependencies)
        if len(candidates) == 1 and not unresolved:
            self.used.setdefault(path, set()).update(dependencies)
            return next(iter(candidates))
        # A matching alias with no unique source must never fall back to a
        # coincidentally same-named repository module or function.
        return "" if matched or candidates or unresolved else None

    def _file(self, path: str) -> str | None:
        normalized = _inside("", path)
        if normalized is None:
            return None
        if self._is_available(normalized):
            return normalized
        candidates = {normalized + extension for extension in _EXTENSIONS}
        candidates.update(posixpath.join(normalized, "index" + extension) for extension in _EXTENSIONS)
        existing = {candidate for candidate in candidates if self._is_available(candidate)}
        if len(existing) > 1:
            return ""  # Ambiguity is different from a missing fallback candidate.
        return next(iter(existing)) if existing else None

    def _is_available(self, path: str) -> bool:
        if path not in self.available or path in self._rejected_available:
            return False
        if not self._workspace_discovered or path in self._validated_available:
            return True
        try:
            resolved, absolute = self._workspace.require_readable(path)
            valid = resolved == path and absolute.is_file() and absolute.stat().st_size <= self._max_bytes
        except (OSError, ValueError, PolicyError):
            valid = False
        if valid:
            self._validated_available.add(path)
        else:
            self._rejected_available.add(path)
            self.available.discard(path)
        return valid


def _jsonc(source: str):
    # Preserve strings while blanking comments, then remove trailing commas
    # only at code positions. JSON duplicate keys are rejected, not last-wins.
    mask = _mask_javascript_non_code(source)
    result = list(source)
    for match in re.finditer(r'"(?:\\.|[^"\\])*"|//[^\r\n]*|/\*[\s\S]*?\*/', source):
        if match.group().startswith("/"):
            result[match.start():match.end()] = ["\n" if c == "\n" else " " for c in match.group()]
    clean = "".join(result)
    clean = re.sub(r",(?=\s*[}\]])", lambda match: " " if mask[match.start()] == "," else ",", clean)

    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("duplicate JSON key")
            value[key] = item
        return value

    return json.loads(clean.lstrip("\ufeff"), object_pairs_hook=unique)


def _literal(value: str) -> str | None:
    value = value.strip()
    if re.fullmatch(r"(['\"])[^'\"\\\r\n]*\1", value):
        return value[1:-1]
    return None


def _without_comments(source: str) -> str:
    return re.sub(
        r'''"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`|//[^\r\n]*|/\*[\s\S]*?\*/''',
        lambda match: "".join("\n" if char == "\n" else " " for char in match.group()) if match.group().startswith("/") else match.group(),
        source,
    )


def _properties(source: str, start: int, *, array: bool = False, complete: bool = True) -> list[tuple[str, str]] | None:
    source = _without_comments(source)
    mask = _mask_javascript_non_code(source)
    opening, closing = ("[", "]") if array else ("{", "}")
    if mask[start:start + 1] != opening:
        return None
    stack = [closing]
    segments = []
    begin = start + 1
    pairs = {"{": "}", "[": "]", "(": ")"}
    for index in range(begin, len(mask)):
        char = mask[index]
        if char in pairs:
            stack.append(pairs[char])
        elif char in "}])":
            if not stack or char != stack.pop():
                return None
            if not stack:
                segments.append(source[begin:index])
                if complete and mask[index + 1:].strip():
                    return None
                break
        elif char == "," and len(stack) == 1:
            segments.append(source[begin:index])
            begin = index + 1
    else:
        return None
    result = []
    names = set()
    for segment in segments:
        # Config comments cannot create keys or values.
        segment = segment.strip()
        if not segment:
            continue
        if array:
            result.append(("", segment))
            continue
        match = re.match(r'''\s*([A-Za-z_$][\w$]*|'[^'\\]*'|"[^"\\]*")\s*:\s*''', segment)
        if not match:
            if re.fullmatch(r"[A-Za-z_$][\w$]*", segment):
                if segment in names:
                    return None
                names.add(segment)
                result.append((segment, segment))
                continue
            return None
        name = _literal(match.group(1)) if match.group(1)[0] in "'\"" else match.group(1)
        if name in names:
            return None
        names.add(name)
        result.append((name, segment[match.end():].strip()))
    return result


def _vite_config(path: str, source: str) -> _Config:
    from myagent.relationship_inference import javascript_import_targets

    mask = _mask_javascript_non_code(source)
    imports = javascript_import_targets(path, source)
    export_pattern = r"(?:\bexport\s+default\s+|\bmodule\.exports\s*=\s*)"
    export = re.search(export_pattern + r"(?:([A-Za-z_$][\w$]*)\s*\(\s*)?\{", mask)
    invalid = _Config(path, (), (path,), valid=False)
    if export is None or len(re.findall(export_pattern, mask)) != 1:
        return invalid
    if "module.exports" in export.group() and (_shadowed(mask, "module") or "module" in imports):
        return invalid
    wrapper = export.group(1)
    if wrapper and (imports.get(wrapper) != "vite.defineConfig" or _shadowed(mask, wrapper)):
        return invalid
    props = _properties(source, export.end() - 1, complete=False)
    if props is None:
        return invalid
    depth = 0
    for index in range(export.end() - 1, len(mask)):
        if mask[index] == "{":
            depth += 1
        elif mask[index] == "}":
            depth -= 1
            if depth == 0:
                if not re.fullmatch(r"\s*" + (r"\)\s*" if wrapper else "") + r";?\s*", mask[index + 1:]):
                    return invalid
                break
    root = dict(props)
    if "resolve" not in root:
        return _Config(path, (), (path,))
    resolve = root["resolve"]
    props = _properties(resolve, 0)
    if props is None:
        return invalid
    aliases = dict(props).get("alias")
    if aliases is None:
        return _Config(path, (), (path,))
    pairs = _properties(aliases, 0, array=aliases.startswith("["))
    if pairs is None:
        return invalid
    rules = []
    for key, value in pairs:
        if aliases.startswith("["):
            pair = _properties(value, 0)
            item = dict(pair) if pair is not None else {}
            key = _literal(item.get("find", ""))
            value = item.get("replacement", "")
        if not key or "*" in key:
            return invalid
        target = _vite_path(value, path, imports, mask)
        if target is None:
            return invalid
        rules.append(_Rule(key, (target,)))
    return _Config(path, tuple(rules), (path,))


def _shadowed(mask: str, name: str) -> bool:
    root = name.split(".")[0]
    return bool(re.search(rf"\b(?:const|let|var|function|class)\s+{re.escape(root)}\b|(?<![\w$.]){re.escape(root)}\s*=(?!=|>)", mask))


def _vite_path(value: str, path: str, imports: dict[str, str], mask: str) -> str | None:
    value = value.strip()
    template = re.fullmatch(r"`\$\{([\s\S]+)\}(/?)`", value)
    if template:
        value = template.group(1).strip()
    base = posixpath.dirname(path)
    resolved = re.fullmatch(r"([\w$.]+)\(\s*(import\.meta\.dirname|__dirname)\s*,\s*(['\"])([^'\"\\]*)\3\s*\)", value)
    if resolved:
        callee, directory, _quote, relative = resolved.groups()
        first, dot, tail = callee.partition(".")
        target = imports.get(first, "") + (dot + tail if dot else "")
        if target not in {"pathe.resolve", "path.resolve", "node:path.resolve", "path.default.resolve", "node:path.default.resolve"} or _shadowed(mask, first):
            return None
        if directory == "__dirname" and ("__dirname" in imports or _shadowed(mask, "__dirname")):
            return None
        return _inside(base, relative)
    url = re.fullmatch(r"([\w$]+)\(\s*new\s+URL\(\s*(['\"])([^'\"\\]*)\2\s*,\s*import\.meta\.url\s*\)\s*\)", value)
    if url and imports.get(url.group(1)) in {"url.fileURLToPath", "node:url.fileURLToPath"} and not _shadowed(mask, url.group(1)) and not _shadowed(mask, "URL") and "URL" not in imports:
        return _inside(base, url.group(3))
    return None

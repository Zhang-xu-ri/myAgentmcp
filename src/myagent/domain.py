from __future__ import annotations

import ast
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


SOURCE_FINGERPRINT_METHOD = "git-visible-workspace-sha256-v1"
UNDERSTANDING_ARTIFACT_BINDING_PROTOCOL = "myagent-understanding-artifact-binding-v1"
CHANGE_SPECIFICATION_BINDING_PROTOCOL = "myagent-change-specification-binding-v1"
CONTRACT_PLANNING_PROTOCOL = "myagent-contract-planning-v1"


class TaskMode(str, Enum):
    FAST = "fast"
    BOUNDED = "bounded"
    DEEP = "deep"


class RuntimeState(str, Enum):
    CREATED = "created"
    DISCOVER = "discover"
    PLAN = "plan"
    PREFLIGHT = "preflight"
    EDIT = "edit"
    VERIFY = "verify"
    REVIEW = "review"
    ACCEPTANCE_PENDING = "acceptance_pending"
    DIAGNOSE = "diagnose"
    COMPLETE = "complete"
    BLOCKED = "blocked"
    STOPPED = "stopped"


class EvidenceKind(str, Enum):
    FILE_READ = "file_read"
    SOURCE_DELIVERY = "source_delivery"
    SEARCH = "search"
    PROJECT_RULES = "project_rules"


@dataclass(frozen=True)
class ChangeSpecificationBinding:
    """Immutable identity of the Change Specification behind a plan."""

    protocol: str
    specification_id: str
    specification_version: int
    specification_sha256: str

    @classmethod
    def from_dict(cls, value: Any) -> "ChangeSpecificationBinding":
        if not isinstance(value, dict):
            raise ValueError(
                "implementation_plan.change_specification_binding must be an object"
            )
        protocol = str(value.get("protocol", "")).strip()
        specification_id = str(value.get("specification_id", "")).strip()
        digest = str(value.get("specification_sha256", "")).strip().lower()
        raw_version = value.get("specification_version", 0)
        if isinstance(raw_version, bool):
            raise ValueError(
                "implementation_plan.change_specification_binding.specification_version "
                "must be a positive integer"
            )
        try:
            version = int(raw_version)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "implementation_plan.change_specification_binding.specification_version "
                "must be a positive integer"
            ) from exc
        if protocol != CHANGE_SPECIFICATION_BINDING_PROTOCOL:
            raise ValueError(
                "implementation_plan.change_specification_binding.protocol is unsupported"
            )
        if not specification_id:
            raise ValueError(
                "implementation_plan.change_specification_binding.specification_id is required"
            )
        if version < 1:
            raise ValueError(
                "implementation_plan.change_specification_binding.specification_version "
                "must be a positive integer"
            )
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(
                "implementation_plan.change_specification_binding.specification_sha256 "
                "must be a SHA-256 digest"
            )
        return cls(protocol, specification_id, version, digest)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PlanChange:
    path: str
    reason: str
    operation: str = "modify"
    symbols: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "PlanChange":
        path = str(value.get("path", "")).strip()
        reason = str(value.get("reason", "")).strip()
        operation = str(value.get("operation", "modify")).strip().lower()
        symbols = tuple(str(item) for item in value.get("symbols", []))
        if not path or not reason:
            raise ValueError("Each intended change needs path and reason")
        if operation not in {"create", "modify"}:
            raise ValueError("V0.1 supports only create and modify operations")
        return cls(path=path, reason=reason, operation=operation, symbols=symbols)


@dataclass(frozen=True)
class Plan:
    summary: str
    steps: tuple[str, ...]
    intended_changes: tuple[PlanChange, ...]
    verification: tuple[str, ...] = ()
    change_specification_binding: ChangeSpecificationBinding | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Plan":
        summary = str(value.get("summary", "")).strip()
        steps = tuple(str(item).strip() for item in value.get("steps", []) if str(item).strip())
        changes = tuple(PlanChange.from_dict(item) for item in value.get("intended_changes", []))
        verification = tuple(
            str(item).strip() for item in value.get("verification", []) if str(item).strip()
        )
        raw_binding = value.get("change_specification_binding")
        if not summary or not steps or not changes:
            raise ValueError("Plan needs summary, steps, and intended_changes")
        paths = [change.path for change in changes]
        if len(paths) != len(set(paths)):
            raise ValueError("Plan contains duplicate intended paths")
        return cls(
            summary,
            steps,
            changes,
            verification,
            (
                ChangeSpecificationBinding.from_dict(raw_binding)
                if raw_binding is not None
                else None
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        if self.change_specification_binding is None:
            result.pop("change_specification_binding", None)
        return result


@dataclass(frozen=True)
class ChangeTarget:
    reason: str
    path: str | None = None
    symbol: str | None = None
    # Evidence is intentionally optional at the domain boundary so historical
    # compatibility-mode specifications can still be loaded. Strict contract
    # planning requires it for must_not_change targets and validates it against
    # the persisted Understanding Artifact.
    evidence: tuple[str, ...] = ()

    @classmethod
    def from_value(cls, value: Any, field_name: str) -> "ChangeTarget":
        if isinstance(value, str):
            path = value.strip()
            if not path:
                raise ValueError(f"change_specification.{field_name} contains an empty target")
            return cls(reason="Classified by the implementation contract", path=path)
        if not isinstance(value, dict):
            raise ValueError(
                f"change_specification.{field_name} targets must be strings or objects"
            )
        path_value = value.get("path")
        symbol_value = value.get("symbol")
        path = str(path_value).strip() if path_value is not None else None
        symbol = str(symbol_value).strip() if symbol_value is not None else None
        path = path or None
        symbol = symbol or None
        reason = str(value.get("reason", "")).strip()
        if not path and not symbol:
            raise ValueError(
                f"change_specification.{field_name} target needs path or symbol"
            )
        if not reason:
            raise ValueError(
                f"change_specification.{field_name} target needs reason"
            )
        raw_evidence = value.get("evidence", [])
        if raw_evidence is None:
            raw_evidence = []
        if not isinstance(raw_evidence, (list, tuple)):
            raise ValueError(
                f"change_specification.{field_name} target evidence must be an array"
            )
        evidence = tuple(
            str(item).strip() for item in raw_evidence if str(item).strip()
        )
        if len(evidence) != len(set(evidence)):
            raise ValueError(
                f"change_specification.{field_name} target evidence must be unique"
            )
        return cls(reason=reason, path=path, symbol=symbol, evidence=evidence)


@dataclass(frozen=True)
class TemporaryVerificationTest:
    """A model-authored probe executed without modifying existing project files."""

    name: str
    language: str
    source: str
    covers: tuple[str, ...]
    kind: str = "behavior"
    targets: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, value: Any) -> "TemporaryVerificationTest":
        if not isinstance(value, dict):
            raise ValueError("temporary_verification_tests entries must be objects")
        name = str(value.get("name", "")).strip()
        language = str(value.get("language", "")).strip().lower()
        kind = str(value.get("kind", "behavior")).strip().lower()
        source = str(value.get("source", ""))
        raw_covers = value.get("covers", [])
        raw_targets = value.get("targets", [])
        if not name or any(not (char.isalnum() or char in "-_") for char in name):
            raise ValueError(
                "temporary_verification_tests.name must use letters, digits, '-' or '_'"
            )
        if language not in {"python", "javascript"}:
            raise ValueError(
                "temporary_verification_tests.language must be python or javascript"
            )
        if kind not in {"behavior", "api", "browser"}:
            raise ValueError(
                "temporary_verification_tests.kind must be behavior, api, or browser"
            )
        if kind == "browser" and language != "javascript":
            raise ValueError(
                "temporary_verification_tests.kind=browser requires javascript"
            )
        if not source.strip() or "\x00" in source or len(source) > 20_000:
            raise ValueError(
                "temporary_verification_tests.source must contain 1-20000 characters without NUL"
            )
        source_tree = None
        if language == "python":
            try:
                source_tree = ast.parse(source)
            except SyntaxError as exc:
                raise ValueError(
                    f"temporary_verification_tests.source is invalid Python: {exc.msg}"
                ) from exc
        else:
            _validate_temporary_javascript_test(source, kind)
        if not isinstance(raw_covers, (list, tuple)):
            raise ValueError("temporary_verification_tests.covers must be an array")
        covers = tuple(str(item).strip() for item in raw_covers if str(item).strip())
        if not covers:
            raise ValueError("temporary_verification_tests.covers cannot be empty")
        if len(covers) != len(set(covers)):
            raise ValueError("temporary_verification_tests.covers must be unique")
        if not isinstance(raw_targets, (list, tuple)):
            raise ValueError("temporary_verification_tests.targets must be an array")
        targets = tuple(str(item).strip() for item in raw_targets if str(item).strip())
        if len(targets) > 16:
            raise ValueError("temporary_verification_tests.targets cannot contain more than 16 targets")
        if len(targets) != len(set(targets)):
            raise ValueError("temporary_verification_tests.targets must be unique")
        target_pattern = re.compile(
            r"(?:cross-layer|behavioral-readback):sha256:[0-9a-f]{64}"
        )
        if any(target_pattern.fullmatch(target) is None for target in targets):
            raise ValueError(
                "temporary_verification_tests.targets contain an invalid verification target"
            )
        if kind == "api" and language == "python":
            assert source_tree is not None
            _validate_temporary_api_test(source_tree, covers)
        elif kind == "api":
            _validate_temporary_javascript_api_test(source, covers)
        return cls(name, language, source, covers, kind, targets)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_temporary_api_test(
    source_tree: ast.AST, covers: tuple[str, ...]
) -> None:
    forbidden_roots = {
        "aiohttp",
        "http.client",
        "httpx",
        "requests",
        "socket",
        "subprocess",
        "urllib",
        "uvicorn",
    }
    imported: set[str] = set()
    imported_bindings: set[str] = set()
    client_bindings: set[str] = set()
    for node in ast.walk(source_tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
            imported_bindings.update(
                alias.asname or alias.name.split(".", 1)[0] for alias in node.names
            )
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
            imported_bindings.update(alias.asname or alias.name for alias in node.names)
            if node.module in {
                "django.test",
                "fastapi.testclient",
                "rest_framework.test",
                "starlette.testclient",
            }:
                client_bindings.update(
                    alias.asname or alias.name
                    for alias in node.names
                    if alias.name in {"APIClient", "Client", "TestClient"}
                )
    forbidden = sorted(
        name
        for name in imported
        if any(name == root or name.startswith(root + ".") for root in forbidden_roots)
    )
    if forbidden:
        raise ValueError(
            "temporary API tests cannot import external network/server/process modules: "
            + ", ".join(forbidden)
        )
    client_instances: set[str] = set()
    in_process_client = False
    for node in ast.walk(source_tree):
        if not isinstance(node, ast.Call) or not _is_client_constructor(
            node, imported_bindings, client_bindings
        ):
            continue
        in_process_client = True
        parent_assignment = next(
            (
                assignment
                for assignment in ast.walk(source_tree)
                if isinstance(assignment, (ast.Assign, ast.AnnAssign))
                and assignment.value is node
            ),
            None,
        )
        if isinstance(parent_assignment, ast.Assign):
            client_instances.update(
                target.id
                for target in parent_assignment.targets
                if isinstance(target, ast.Name)
            )
        elif isinstance(parent_assignment, ast.AnnAssign) and isinstance(
            parent_assignment.target, ast.Name
        ):
            client_instances.add(parent_assignment.target.id)
    if not in_process_client:
        raise ValueError(
            "temporary API tests must construct a supported in-process framework test client"
        )
    requests: set[tuple[str, str]] = set()
    for node in ast.walk(source_tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr.lower()
            in {"delete", "get", "head", "options", "patch", "post", "put"}
            and _is_client_expression(
                node.func.value,
                imported_bindings,
                client_bindings,
                client_instances,
            )
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            requests.add((node.func.attr.upper(), node.args[0].value))
    declared_routes = [item for item in covers if _split_api_route(item) is not None]
    if not declared_routes:
        raise ValueError(
            "temporary API tests must declare at least one METHOD /path covers entry"
        )
    missing_requests = [
        route
        for route in declared_routes
        if not any(_api_request_matches(route, request) for request in requests)
    ]
    if missing_requests:
        raise ValueError(
            "temporary API test source does not call its declared route(s): "
            + ", ".join(missing_requests)
        )


def _validate_temporary_javascript_test(source: str, kind: str) -> None:
    """Validate the small, dependency-neutral contract for Node probes.

    JavaScript has no standard parser in the runtime dependency set.  The
    checks are intentionally conservative: execution is still the authority,
    but a source file without a test declaration or assertion must not be
    presented as behavioral evidence.
    """

    if not re.search(r"\b(?:test|it|describe)\s*\(", source):
        raise ValueError(
            "temporary javascript tests must declare a test, it, or describe block"
        )
    lowered = source.casefold()
    forbidden_modules = {
        "axios",
        "child_process",
        "dgram",
        "got",
        "http",
        "https",
        "node:child_process",
        "node:dgram",
        "node:http",
        "node:https",
        "node:net",
        "node:tls",
        "net",
        "node-fetch",
        "request",
        "superagent",
        "tls",
        "undici",
    }
    imported_modules = {
        item.casefold()
        for item in re.findall(
            r"(?:from\s+|require\s*\(\s*)['\"]([^'\"]+)['\"]", source
        )
    }
    forbidden = sorted(
        module
        for module in imported_modules
        if module in forbidden_modules
        or module.rsplit("/", 1)[-1] in forbidden_modules
    )
    if forbidden:
        raise ValueError(
            "temporary javascript tests cannot import external network or process modules: "
            + ", ".join(forbidden)
        )
    urls = re.findall(r"https?://[^'\"` )]+", source, flags=re.IGNORECASE)
    non_local_urls = [
        url
        for url in urls
        if not re.match(
            r"https?://(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?(?:/|$)",
            url,
            flags=re.IGNORECASE,
        )
    ]
    if non_local_urls:
        raise ValueError(
            "temporary javascript tests may only use localhost URLs: "
            + ", ".join(non_local_urls)
        )
    if kind == "browser":
        if "playwright" not in lowered and "page." not in lowered:
            raise ValueError(
                "browser temporary tests must use Playwright or a page object"
            )
        if not re.search(r"\b(?:expect|assert|strictEqual|deepStrictEqual|toHave)\b", source):
            raise ValueError(
                "browser temporary tests must contain an assertion"
            )
    elif not re.search(
        r"\b(?:assert|expect|strictEqual|deepStrictEqual|equal|ok|toBe|toEqual)\b",
        source,
    ):
        raise ValueError("temporary javascript tests must contain an assertion")


def _validate_temporary_javascript_api_test(
    source: str, covers: tuple[str, ...]
) -> None:
    declared_routes = [item for item in covers if _split_api_route(item) is not None]
    if not declared_routes:
        raise ValueError(
            "temporary API tests must declare at least one METHOD /path covers entry"
        )
    requests = _javascript_api_requests(source)
    missing_requests = [
        route
        for route in declared_routes
        if not any(_api_request_matches(route, request) for request in requests)
    ]
    if missing_requests:
        raise ValueError(
            "temporary javascript API test source does not call its declared route(s): "
            + ", ".join(missing_requests)
        )


def _javascript_api_requests(source: str) -> set[tuple[str, str]]:
    """Extract conservative static HTTP calls from a JavaScript probe."""

    requests: set[tuple[str, str]] = set()
    # Common in-process clients: fetch('/x'), client.post('/x'), and
    # page.request.get('/x'). This deliberately ignores dynamic URL values.
    direct_pattern = re.compile(
        r"\b(?:request|client|api|http|axios)(?:\s*\.\s*"
        r"(?P<method>delete|get|head|options|patch|post|put))?\s*\(\s*"
        r"[`\"'](?P<path>/[^`\"']*)[`\"']",
        re.IGNORECASE,
    )
    for match in direct_pattern.finditer(source):
        method = (match.group("method") or "get").upper()
        requests.add((method, match.group("path")))

    # fetch('/x', { method: 'POST' }) is common in frontend code. Bind the
    # method only within the same call's bounded argument window.
    fetch_pattern = re.compile(
        r"\bfetch\s*\(\s*[`\"'](?P<path>/[^`\"']*)[`\"']"
        r"(?P<options>.{0,500}?)(?:\)|;)",
        re.IGNORECASE | re.DOTALL,
    )
    for match in fetch_pattern.finditer(source):
        method_match = re.search(
            r"\bmethod\s*:\s*[`\"'](?P<method>delete|get|head|options|patch|post|put)[`\"']",
            match.group("options"),
            re.IGNORECASE,
        )
        method = method_match.group("method").upper() if method_match else "GET"
        requests.add((method, match.group("path")))

    # Axios-style object configuration with static method and url fields.
    axios_pattern = re.compile(
        r"\baxios(?:\s*\.\s*request)?\s*\(\s*\{(?P<body>.{0,700}?)\}\s*\)",
        re.IGNORECASE | re.DOTALL,
    )
    for match in axios_pattern.finditer(source):
        body = match.group("body")
        path_match = re.search(
            r"\b(?:url|path)\s*:\s*[`\"'](?P<path>/[^`\"']*)[`\"']",
            body,
            re.IGNORECASE,
        )
        if not path_match:
            continue
        method_match = re.search(
            r"\bmethod\s*:\s*[`\"'](?P<method>delete|get|head|options|patch|post|put)[`\"']",
            body,
            re.IGNORECASE,
        )
        method = method_match.group("method").upper() if method_match else "GET"
        requests.add((method, path_match.group("path")))
    return requests


def _is_client_constructor(
    call: ast.Call,
    imported_bindings: set[str],
    client_bindings: set[str],
) -> bool:
    if isinstance(call.func, ast.Name):
        return call.func.id in client_bindings
    return (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "test_client"
        and _attribute_root_name(call.func.value) in imported_bindings
    )


def _is_client_expression(
    value: ast.AST,
    imported_bindings: set[str],
    client_bindings: set[str],
    client_instances: set[str],
) -> bool:
    if isinstance(value, ast.Name):
        return value.id in client_instances
    return isinstance(value, ast.Call) and _is_client_constructor(
        value, imported_bindings, client_bindings
    )


def _attribute_root_name(value: ast.AST) -> str:
    while isinstance(value, ast.Attribute):
        value = value.value
    return value.id if isinstance(value, ast.Name) else ""


def _split_api_route(value: str) -> tuple[str, str] | None:
    parts = value.strip().split(maxsplit=1)
    if (
        len(parts) != 2
        or parts[0].upper()
        not in {"DELETE", "GET", "HEAD", "OPTIONS", "PATCH", "POST", "PUT"}
        or not parts[1].startswith("/")
    ):
        return None
    return parts[0].upper(), parts[1].split("?", 1)[0]


def _api_request_matches(declared: str, request: tuple[str, str]) -> bool:
    parsed = _split_api_route(declared)
    if parsed is None or parsed[0] != request[0]:
        return False
    expected = parsed[1].strip("/").split("/")
    actual = request[1].split("?", 1)[0].strip("/").split("/")
    if len(expected) != len(actual):
        return False
    return all(
        bool(actual_part)
        if expected_part.startswith(":")
        or (expected_part.startswith("{") and expected_part.endswith("}"))
        else expected_part == actual_part
        for expected_part, actual_part in zip(expected, actual)
    )


@dataclass(frozen=True)
class UnderstandingArtifactBinding:
    """Immutable identity of the Understanding Artifact behind a specification."""

    protocol: str
    artifact_id: str
    artifact_version: int
    artifact_sha256: str

    @classmethod
    def from_dict(cls, value: Any) -> "UnderstandingArtifactBinding":
        if not isinstance(value, dict):
            raise ValueError(
                "change_specification.understanding_artifact_binding must be an object"
            )
        protocol = str(value.get("protocol", "")).strip()
        artifact_id = str(value.get("artifact_id", "")).strip()
        digest = str(value.get("artifact_sha256", "")).strip().lower()
        try:
            version = int(value.get("artifact_version", 0))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "change_specification.understanding_artifact_binding.artifact_version "
                "must be a positive integer"
            ) from exc
        if protocol != UNDERSTANDING_ARTIFACT_BINDING_PROTOCOL:
            raise ValueError(
                "change_specification.understanding_artifact_binding.protocol is unsupported"
            )
        if not artifact_id:
            raise ValueError(
                "change_specification.understanding_artifact_binding.artifact_id is required"
            )
        if version < 1:
            raise ValueError(
                "change_specification.understanding_artifact_binding.artifact_version "
                "must be a positive integer"
            )
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(
                "change_specification.understanding_artifact_binding.artifact_sha256 "
                "must be a SHA-256 digest"
            )
        return cls(protocol, artifact_id, version, digest)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ChangeSpecification:
    """A machine-checkable contract between investigation and implementation."""

    objective: str
    must_change: tuple[ChangeTarget, ...] = ()
    may_change: tuple[ChangeTarget, ...] = ()
    must_not_change: tuple[ChangeTarget, ...] = ()
    required_behaviors: tuple[str, ...] = ()
    preserved_invariants: tuple[str, ...] = ()
    verification_scenarios: tuple[str, ...] = ()
    temporary_verification_tests: tuple[TemporaryVerificationTest, ...] = ()
    understanding_artifact_binding: UnderstandingArtifactBinding | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ChangeSpecification":
        if not isinstance(value, dict):
            raise ValueError("change_specification must be an object")
        objective = str(value.get("objective", "")).strip()
        if not objective:
            raise ValueError("change_specification.objective is required")

        def text_items(name: str) -> tuple[str, ...]:
            raw = value.get(name, [])
            if raw is None:
                return ()
            if not isinstance(raw, (list, tuple)):
                raise ValueError(f"change_specification.{name} must be an array")
            return tuple(str(item).strip() for item in raw if str(item).strip())

        def targets(name: str) -> tuple[ChangeTarget, ...]:
            raw = value.get(name, [])
            if raw is None:
                return ()
            if not isinstance(raw, (list, tuple)):
                raise ValueError(f"change_specification.{name} must be an array")
            parsed = tuple(ChangeTarget.from_value(item, name) for item in raw)
            identities = [(item.path, item.symbol) for item in parsed]
            if len(identities) != len(set(identities)):
                raise ValueError(f"change_specification.{name} contains duplicate targets")
            return parsed

        raw_temporary_tests = value.get("temporary_verification_tests", [])
        if raw_temporary_tests is None:
            raw_temporary_tests = []
        if not isinstance(raw_temporary_tests, (list, tuple)):
            raise ValueError(
                "change_specification.temporary_verification_tests must be an array"
            )
        raw_binding = value.get("understanding_artifact_binding")
        result = cls(
            objective=objective,
            must_change=targets("must_change"),
            may_change=targets("may_change"),
            must_not_change=targets("must_not_change"),
            required_behaviors=text_items("required_behaviors"),
            preserved_invariants=text_items("preserved_invariants"),
            verification_scenarios=text_items("verification_scenarios"),
            temporary_verification_tests=tuple(
                TemporaryVerificationTest.from_dict(item)
                for item in raw_temporary_tests
            ),
            understanding_artifact_binding=(
                UnderstandingArtifactBinding.from_dict(raw_binding)
                if raw_binding is not None
                else None
            ),
        )
        classifications: dict[tuple[str | None, str | None], str] = {}
        for name in ("must_change", "may_change", "must_not_change"):
            for target in getattr(result, name):
                identity = (target.path, target.symbol)
                previous = classifications.get(identity)
                if previous is not None:
                    raise ValueError(
                        f"change target {identity} is classified as both {previous} and {name}"
                    )
                classifications[identity] = name
        return result

    def to_dict(self) -> dict[str, Any]:
        def target_dict(item: ChangeTarget) -> dict[str, Any]:
            result: dict[str, Any] = {
                "reason": item.reason,
                "path": item.path,
                "symbol": item.symbol,
            }
            # Omit an empty field so legacy compatibility-mode hashes and
            # serialized records remain byte-for-byte stable.
            if item.evidence:
                result["evidence"] = list(item.evidence)
            return result

        result: dict[str, Any] = {
            "objective": self.objective,
            "must_change": [target_dict(item) for item in self.must_change],
            "may_change": [target_dict(item) for item in self.may_change],
            "must_not_change": [target_dict(item) for item in self.must_not_change],
            "required_behaviors": list(self.required_behaviors),
            "preserved_invariants": list(self.preserved_invariants),
            "verification_scenarios": list(self.verification_scenarios),
            "temporary_verification_tests": [
                item.to_dict() for item in self.temporary_verification_tests
            ],
        }
        if self.understanding_artifact_binding is not None:
            result["understanding_artifact_binding"] = (
                self.understanding_artifact_binding.to_dict()
            )
        return result


@dataclass(frozen=True)
class GateDecision:
    allowed: bool
    missing: tuple[str, ...] = ()
    permit_id: str | None = None


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ModelResponse:
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    usage: dict[str, Any] = field(default_factory=dict)
    # Some OpenAI-compatible thinking models (including DeepSeek) require the
    # provider's reasoning trace to be echoed on the next assistant turn. Keep
    # it separate from visible content so the runtime can replay the exact
    # protocol field without exposing it as user-facing text.
    reasoning_content: str | None = field(default=None, repr=False)
    # Local observer metadata; never sent back to the model as an API field.
    call_audit: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    output: str = ""
    duration_seconds: float = 0.0
    exit_code: int | None = None
    status: str = ""
    blocking: bool = True
    automated: bool = True

    def __post_init__(self) -> None:
        if not self.status:
            object.__setattr__(self, "status", "passed" if self.passed else "failed")
        elif self.status not in {"passed", "failed", "manual", "skipped"}:
            raise ValueError(f"Unsupported verification check status: {self.status}")


@dataclass(frozen=True)
class VerificationSummary:
    passed: bool
    checks: tuple[CheckResult, ...]
    source_fingerprint: str = ""
    source_fingerprint_method: str = ""
    verification_run_id: str = ""
    verification_task_id: str = ""
    verification_changeset_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": [asdict(check) for check in self.checks],
            "source_fingerprint": self.source_fingerprint,
            "source_fingerprint_method": self.source_fingerprint_method,
            "verification_run_id": self.verification_run_id,
            "verification_task_id": self.verification_task_id,
            "verification_changeset_id": self.verification_changeset_id,
        }

    def to_model_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": [
                {
                    "name": check.name,
                    "passed": check.passed,
                    "status": check.status,
                    "blocking": check.blocking,
                    "automated": check.automated,
                    "duration_seconds": check.duration_seconds,
                    "exit_code": check.exit_code,
                    "output_withheld": bool(check.output),
                }
                for check in self.checks
            ],
            "source_fingerprint": self.source_fingerprint,
            "source_fingerprint_method": self.source_fingerprint_method,
        }

    @property
    def manual_checks(self) -> tuple[CheckResult, ...]:
        return tuple(check for check in self.checks if not check.automated)

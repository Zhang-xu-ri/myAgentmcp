from __future__ import annotations

from collections.abc import Iterable
from typing import Any

DEFAULT_PROVENANCE_BUDGET = 64
HARD_PROVENANCE_LIMIT = 256


def invoke(function: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
    try:
        return function(*args, **kwargs)
    except (ValueError, KeyError, TypeError) as exc:
        return fail("INVALID_ARGUMENT", str(exc))
    except Exception as exc:
        return fail("SERVER_ERROR", f"{exc.__class__.__name__}: {exc}")



def _provenance_meta(
    provenance: Iterable[dict[str, Any]],
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    items = list(provenance)
    result = {
        "budget": DEFAULT_PROVENANCE_BUDGET,
        "total": len(items),
        "returned": len(items),
        "omitted": 0,
        "truncated": False,
    }
    if metadata:
        result.update(metadata)
    return result


def ok(
    data: Any,
    provenance: Iterable[dict[str, Any]] = (),
    *,
    provenance_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the stable MCP response envelope used by every service."""

    items = list(provenance)
    result = {
        "data": data,
        "provenance": items,
        "error": None,
    }
    meta = _provenance_meta(items, provenance_meta)
    # Keep the original three-key envelope for ordinary small responses. The
    # metadata extension is emitted exactly when a caller must know evidence
    # was dropped by the budget.
    if meta.get("truncated"):
        result["provenance_meta"] = meta
    return result


def fail(
    code: str,
    message: str,
    *,
    provenance: Iterable[dict[str, Any]] = (),
    details: Any = None,
    provenance_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    error: dict[str, Any] = {"code": str(code), "message": str(message)}
    if details is not None:
        error["details"] = details
    items = list(provenance)
    return {
        "data": None,
        "provenance": items,
        "error": error,
    }


def provenance_bundle(
    value: Any,
    *,
    budget: int = DEFAULT_PROVENANCE_BUDGET,
    hard_limit: int = HARD_PROVENANCE_LIMIT,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract source witnesses without inventing locations.

    Engine rows use ``file_path``/``line`` for edges and
    ``file_path``/``start_line`` for symbols.  Other records are retained as
    explicit storage provenance rather than being presented as source facts.
    """

    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
        raise ValueError("provenance budget must be a positive integer")
    if isinstance(hard_limit, bool) or not isinstance(hard_limit, int) or hard_limit < budget:
        raise ValueError("provenance hard limit must be at least the budget")

    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    by_marker: dict[str, dict[str, Any]] = {}
    total = 0

    def visit(item: Any, *, claims_only: bool) -> None:
        nonlocal total
        if isinstance(item, dict):
            path = item.get("file_path") or item.get("path")
            line = item.get("line")
            start_line = item.get("start_line")
            end_line = item.get("end_line")
            source = item.get("provenance")
            has_claim = bool(item.get("claim_id"))
            if path and (line is not None or start_line is not None or source) and (
                not claims_only or has_claim
            ):
                witness: dict[str, Any] = {"path": str(path)}
                if line is not None:
                    witness["line"] = int(line)
                if start_line is not None:
                    witness["start_line"] = int(start_line)
                if end_line is not None:
                    witness["end_line"] = int(end_line)
                if source:
                    witness["source"] = str(source)
                marker = repr(sorted(witness.items()))
                if marker not in seen:
                    seen.add(marker)
                    total += 1
                    if len(result) < min(budget, hard_limit):
                        claim_id = item.get("claim_id")
                        if claim_id:
                            witness["id"] = str(claim_id)
                            witness["ids"] = [str(claim_id)]
                        result.append(witness)
                        by_marker[marker] = witness
                elif item.get("claim_id") and marker in by_marker:
                    witness_entry = by_marker[marker]
                    claim_ids = witness_entry.setdefault("ids", [])
                    claim_id = str(item["claim_id"])
                    if claim_id not in claim_ids:
                        claim_ids.append(claim_id)
            for child in item.values():
                visit(child, claims_only=claims_only)
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child, claims_only=claims_only)

    # If the result has claim identifiers, only claims that the model can cite
    # consume the evidence budget. Raw diagnostic rows must not crowd them out.
    visit(value, claims_only=True)
    # Runtime dependency chains are explicitly conditional navigation, not
    # unique call claims. Their registry/import witnesses are cited in prose
    # and still need grounding when the response also has ordinary claims.
    if isinstance(value, dict) and isinstance(value.get('runtime_dependencies'), dict):
        visit(value['runtime_dependencies'].get('candidates', []), claims_only=False)
    if not total:
        visit(value, claims_only=False)
    omitted = max(0, total - len(result))
    return result, {
        "budget": budget,
        "hard_limit": hard_limit,
        "total": total,
        "returned": len(result),
        "omitted": omitted,
        "truncated": omitted > 0,
    }


def provenance_from(value: Any) -> list[dict[str, Any]]:
    """Backward-compatible bounded provenance list helper."""

    return provenance_bundle(value)[0]

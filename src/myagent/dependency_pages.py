"""Hash-bound paging for dependency probes and their evidence replay."""
from __future__ import annotations

import base64
import hashlib
import json
from typing import Any, Sequence


DEPENDENCY_PAGE_PROTOCOL = "myagent-dependency-page-v1"
DEPENDENCY_PAGE_SIZE = 100
DEPENDENCY_REF_KEYS = (
    "src_symbol", "dst_symbol", "edge_type", "file_path", "line", "file_hash",
)


def dependency_snapshot_digest(
    path: str, file_hash: str, derivation: str, relationships: Sequence[dict[str, Any]],
) -> str:
    payload = {
        "path": path, "file_hash": file_hash, "derivation_version": derivation,
        "relationships": [
            {key: item.get(key) for key in DEPENDENCY_REF_KEYS}
            for item in relationships
        ],
    }
    return hashlib.sha256(json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()


def dependency_continuation(
    path: str, snapshot: str, offset: int, page_size: int = DEPENDENCY_PAGE_SIZE,
) -> str:
    payload = {
        "protocol": DEPENDENCY_PAGE_PROTOCOL, "path": path,
        "snapshot_sha256": snapshot, "offset": offset, "page_size": page_size,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def decode_dependency_continuation(token: str) -> dict[str, Any]:
    try:
        if not isinstance(token, str) or not token or len(token) > 4096:
            raise ValueError("oversized token")
        raw = base64.b64decode(token + "=" * (-len(token) % 4), altchars=b"-_", validate=True)
        payload = json.loads(raw)
        if (
            not isinstance(payload, dict)
            or payload.get("protocol") != DEPENDENCY_PAGE_PROTOCOL
            or type(payload.get("offset")) is not int
            or payload["offset"] < DEPENDENCY_PAGE_SIZE
            or payload["offset"] % DEPENDENCY_PAGE_SIZE
            or type(payload.get("page_size")) is not int
            or payload["page_size"] != DEPENDENCY_PAGE_SIZE
            or not isinstance(payload.get("path"), str)
            or not payload["path"]
            or not isinstance(payload.get("snapshot_sha256"), str)
            or len(payload["snapshot_sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in payload["snapshot_sha256"])
        ):
            raise ValueError("invalid fields")
        return payload
    except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
        raise ValueError("invalid dependency continuation token") from exc


def combine_dependency_pages(
    metadata: Sequence[dict[str, Any]], *, path: str, file_hash: str, derivation: str,
) -> dict[str, Any] | None:
    """Require contiguous pages from zero and verify the complete content digest.

    A final page by itself never proves completeness. Partial valid prefixes
    only produce a continuation; they do not authorize the dependencies duty.
    """
    if not isinstance(metadata, (list, tuple)):
        return None
    groups: dict[str, dict[int, dict[str, Any]]] = {}
    for item in metadata:
        if not isinstance(item, dict):
            continue
        page = item.get("dependency_page")
        if not isinstance(page, dict) or page.get("protocol") != DEPENDENCY_PAGE_PROTOCOL:
            continue
        if (
            item.get("purpose") != "dependencies" or item.get("query") != path
            or not isinstance(item.get("file_hashes"), dict)
            or item["file_hashes"].get(path) != file_hash
            or page.get("derivation_version") != derivation
            or item.get("index_diagnostics")
            or item.get("scope_truncated") or item.get("scope_unreadable")
        ):
            continue
        snapshot = page.get("snapshot_sha256")
        offset, total, count = (page.get(key) for key in ("offset", "total_count", "returned_count"))
        refs = item.get("relationship_refs")
        if (
            not isinstance(snapshot, str) or len(snapshot) != 64
            or any(c not in "0123456789abcdef" for c in snapshot)
            or any(type(n) is not int for n in (offset, total, count))
            or offset < 0 or total < offset or count < 0
            or (offset > 0 and offset >= total)
            or offset % DEPENDENCY_PAGE_SIZE
            or type(page.get("page_size")) is not int
            or page["page_size"] != DEPENDENCY_PAGE_SIZE
            or count != min(DEPENDENCY_PAGE_SIZE, total - offset)
            or not isinstance(refs, list) or len(refs) != count
            or type(item.get("result_count")) is not int
            or item["result_count"] != count
            or type(item.get("truncated")) is not bool
            or item["truncated"] != (offset + count < total)
            or page.get("has_more") is not item["truncated"]
            or any(
                not isinstance(ref, dict) or ref.get("file_path") != path
                or ref.get("file_hash") != file_hash
                or not isinstance(ref.get("edge_type"), str)
                or ref["edge_type"] not in {"IMPORTS", "DEPENDS_ON"}
                or not isinstance(ref.get("src_symbol"), str) or not ref["src_symbol"]
                or not isinstance(ref.get("dst_symbol"), str) or not ref["dst_symbol"]
                or type(ref.get("line")) is not int or ref["line"] < 1
                for ref in refs
            )
        ):
            continue
        expected_token = dependency_continuation(path, snapshot, offset + count) if item["truncated"] else None
        if item.get("continuation_token") != expected_token:
            continue
        groups.setdefault(snapshot, {})[offset] = item

    partial = None
    # Prefer a complete chain; otherwise resume the newest valid prefix.
    for snapshot, pages in reversed(list(groups.items())):
        offset = 0
        refs: list[dict[str, Any]] = []
        chain = []
        while offset in pages:
            item = pages[offset]
            page = item["dependency_page"]
            if chain and page["total_count"] != chain[0]["dependency_page"]["total_count"]:
                break
            chain.append(item)
            refs.extend(item["relationship_refs"])
            if not item["truncated"]:
                if dependency_snapshot_digest(path, file_hash, derivation, refs) == snapshot:
                    return {"complete": True, "pages": chain, "relationship_refs": refs,
                            "snapshot_sha256": snapshot, "continuation_token": None}
                break
            offset += page["returned_count"]
            partial = partial or {
                "complete": False, "pages": list(chain), "relationship_refs": list(refs),
                "snapshot_sha256": snapshot, "continuation_token": item["continuation_token"],
            }
            if partial["snapshot_sha256"] == snapshot:
                partial.update(pages=list(chain), relationship_refs=list(refs),
                               continuation_token=item["continuation_token"])
    return partial

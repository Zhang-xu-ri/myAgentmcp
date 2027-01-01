from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
import re
import time
import uuid
import zlib
from itertools import zip_longest
from pathlib import Path
from typing import Any, Callable, Sequence

from myagent.task_report import build_task_report
from myagent.path_classification import is_test_path
from myagent.symbol_identity import canonical_symbol_candidates, is_source_scope_anchor
from myagent.errors import PolicyError

from .engine import Engine
from .envelope import fail, ok, provenance_bundle
from .guards import StaleIndexError
from .prose import affected_tests_summary


DEEP_DEFAULT_MAX_NODES = 300
DEEP_MAX_NODES = 300
DEEP_DEFAULT_BUDGET_SECONDS = 30.0
DEEP_MAX_BUDGET_SECONDS = 60.0
STREAM_PROTOCOL = "affected-tests-stream-v1"

# These limits are for the model-facing response, not for the audit work done
# by the index.  Keeping them separate lets the engine retain aggregate counts
# while MCP clients receive a small, predictable first page.
DEEP_MODEL_RELATION_SAMPLE = 16
DEEP_MODEL_CANDIDATE_SAMPLE = 16
DEEP_MODEL_EXCLUDED_EVIDENCE = 8
DEEP_MODEL_EVIDENCE_PER_TEST = 1
DEEP_MODEL_EVIDENCE_TESTS = 64
DEEP_PAGE_CANDIDATE_BYTES = 8000
_CALL_RELATION_TYPES = frozenset({"CALLS", "ASYNC_CALLS", "API_CALLS", "TESTS"})
ResolutionCache = dict[tuple[str, bool], str]


def _stream_token(state: dict[str, Any]) -> str:
    payload = json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    envelope = {"protocol": STREAM_PROTOCOL, "digest": digest, "state": state}
    raw = json.dumps(envelope, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    # The token is copied by an LLM between tool calls. Compression keeps it
    # short without dropping the digest/integrity check or making it opaque to
    # older server code that still accepts the uncompressed form.
    return "z1." + base64.urlsafe_b64encode(zlib.compress(raw, level=9)).decode("ascii").rstrip("=")


def _decode_stream_token(token: str) -> dict[str, Any]:
    try:
        if not isinstance(token, str) or not token or len(token) > 16_384:
            raise ValueError
        compressed = str(token).startswith("z1.")
        encoded = str(token)[3:] if compressed else str(token)
        padded = encoded + "=" * (-len(encoded) % 4)
        raw = base64.urlsafe_b64decode(padded.encode("ascii"))
        if compressed:
            raw = zlib.decompress(raw)
        envelope = json.loads(raw.decode("utf-8"))
        if envelope.get("protocol") != STREAM_PROTOCOL:
            raise ValueError
        state = envelope.get("state")
        if not isinstance(state, dict):
            raise ValueError
        payload = json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if envelope.get("digest") != hashlib.sha256(payload.encode("utf-8")).hexdigest():
            raise ValueError
        required = {"index_fingerprint", "changed_symbols", "changed_paths", "max_nodes", "budget_seconds"}
        if not required <= set(state):
            raise ValueError
        if not isinstance(state["index_fingerprint"], str) or not state["index_fingerprint"]:
            raise ValueError
        if not isinstance(state["changed_symbols"], list) or not all(
            isinstance(item, str) for item in state["changed_symbols"]
        ):
            raise ValueError
        if not isinstance(state["changed_paths"], list) or not all(
            isinstance(item, str) for item in state["changed_paths"]
        ):
            raise ValueError
        if len(state["changed_symbols"]) > 100 or len(state["changed_paths"]) > 100:
            raise ValueError
        if (
            isinstance(state["max_nodes"], bool)
            or not isinstance(state["max_nodes"], int)
            or not 1 <= state["max_nodes"] <= DEEP_MAX_NODES
        ):
            raise ValueError
        if (
            isinstance(state["budget_seconds"], bool)
            or not isinstance(state["budget_seconds"], (int, float))
            or not math.isfinite(float(state["budget_seconds"]))
            or not 0 < float(state["budget_seconds"]) <= DEEP_MAX_BUDGET_SECONDS
        ):
            raise ValueError
        if "page_offset" in state and (
            isinstance(state["page_offset"], bool)
            or not isinstance(state["page_offset"], int)
            or state["page_offset"] < 0
        ):
            raise ValueError
        if "page_size" in state and (
            isinstance(state["page_size"], bool)
            or not isinstance(state["page_size"], int)
            or not 1 <= state["page_size"] <= 256
        ):
            raise ValueError
        if "root_digest" in state and (
            not isinstance(state["root_digest"], str) or not state["root_digest"]
        ):
            raise ValueError
        if "strict_freshness" in state and not isinstance(state["strict_freshness"], bool):
            raise ValueError
        return state
    except (ValueError, TypeError, KeyError, json.JSONDecodeError, UnicodeError, zlib.error) as exc:
        raise ValueError("invalid affected-tests continuation token; copy the token exactly or request a new preview") from exc


def _stream_cache_key(token: str) -> str:
    return hashlib.sha256(str(token).encode("utf-8")).hexdigest()


def _limit(value: int, *, name: str, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return min(value, maximum)


def _bounded_text(value: str, *, name: str, maximum: int = 1000) -> str:
    text = str(value).strip()
    if not text:
        raise ValueError(f"{name} must not be empty")
    if len(text) > maximum:
        raise ValueError(f"{name} exceeds the {maximum}-character limit")
    return text


def _as_seq(value: Any, *, name: str) -> tuple[Any, ...]:
    """Normalize MCP sequence arguments without treating strings as iterables."""

    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, (list, tuple)):
        return tuple(value)
    raise ValueError(f"{name} must be a string, list, tuple, or null")


def _resolution_bucket(value: Any) -> str:
    """Expose the stable three-way resolution contract to MCP clients."""

    return "unique" if value == "unique" else "multi" if value == "ambiguous" else "none"


def _envelope(engine: Engine, operation: Callable[[], Any], *, source: str) -> dict[str, Any]:
    try:
        data = operation()
        provenance, meta = provenance_bundle(data)
        provenance.append({"source": source})
        return ok(data, provenance, provenance_meta=meta)
    except (ValueError, KeyError, TypeError) as exc:
        return fail("INVALID_ARGUMENT", str(exc))
    except Exception as exc:  # MCP must return a parseable envelope on engine errors.
        return fail("ENGINE_ERROR", f"{exc.__class__.__name__}: {exc}")


def _index_context(engine: Engine, guard: dict[str, Any]) -> dict[str, Any]:
    """Attach compact language/coverage calibration to code responses."""

    summary = engine.index.language_summary()
    languages: dict[str, Any] = {}
    for language, value in summary.get("languages", {}).items():
        if not isinstance(value, dict):
            continue
        languages[str(language)] = {
            "files": int(value.get("files", 0) or 0),
            "analyzers": dict(value.get("analyzers", {})),
        }
    return {
        "coverage_complete": bool(guard.get("coverage_complete", False)),
        **({'workspace_exclusions': list(engine.workspace.protected_patterns[4:])}
           if len(getattr(engine.workspace, 'protected_patterns', ())) > 4 else {}),
        "freshness_scope": guard.get("freshness_scope", "workspace"),
        "languages": languages,
        "diagnostic_count": int(summary.get("diagnostic_count", 0) or 0),
        "interpretation": (
            "Use line-backed unique claims as evidence. Regex/bounded analyzers "
            "produce candidates and are not complete compiler-resolved graphs."
        ),
    }


def guarded_code_intel(engine: Engine, operation: Callable[[], Any], *, allow_oversize=False) -> dict[str, Any]:
    try:
        started = time.monotonic()
        with engine.code_lock:
            try:
                guard = engine.check()
            except StaleIndexError as exc:
                if not allow_oversize or not exc.details.get('index_coverage', {}).get('skipped_file_count'):
                    raise
                guard = engine.guard.check(allow_oversize=True)
            data = operation()
            if isinstance(data, dict):
                if guard.get('excluded_oversize'):
                    data.update(exhaustive=False, excluded_oversize=guard['excluded_oversize'],
                                coverage_warning='Indexed files only. Missing matches do not establish absence; resolution is within the covered subset.')
                data.setdefault("index_context", _index_context(engine, guard))
                # Keep the freshness contract at the top level as well as in
                # index_context. MCP clients commonly inspect only the
                # structured data envelope and must not infer scope from a
                # missing/null field on direct deep responses or pages.
                data.setdefault("coverage_complete", bool(guard.get("coverage_complete")))
                data.setdefault("freshness_scope", guard.get("freshness_scope", "workspace"))
                data.setdefault(
                    "workspace_changes_unverified",
                    bool(guard.get("workspace_changes_unverified", False)),
                )
                provenance, meta = provenance_bundle(data)
            provenance.append(
                {"source": "code_index", "index_fingerprint": guard["index_fingerprint"]}
            )
            if isinstance(data, dict) and data.get("query_mode") == "deep":
                total_latency = round((time.monotonic() - started) * 1000, 3)
                data["operation_latency_ms"] = data.get("latency_ms", total_latency)
                data["total_latency_ms"] = total_latency
            return ok(data, provenance, provenance_meta=meta)
    except StaleIndexError as exc:
        return fail("STALE_INDEX", str(exc), details=exc.details)
    except (ValueError, KeyError, TypeError) as exc:
        return fail("INVALID_ARGUMENT", str(exc))
    except Exception as exc:  # MCP must return a parseable envelope on engine errors.
        return fail("ENGINE_ERROR", f"{exc.__class__.__name__}: {exc}")


def guarded_task(engine: Engine, operation: Callable[[], Any]) -> dict[str, Any]:
    """Guard task and experience operations without requiring a code index."""

    with engine.task_lock:
        return _envelope(engine, operation, source="task_store")


def guarded_preview(
    engine: Engine,
    operation: Callable[[dict[str, Any]], Any],
    *,
    budget_seconds: float,
    paths: Sequence[str] | None = None,
    strict_freshness: bool = False,
) -> dict[str, Any]:
    """Run an explicitly non-exhaustive query against complete or partial data."""

    try:
        started = time.monotonic()
        with engine.code_lock:
            guard = engine.guard.check(
                # Strict preview is a full freshness contract, including
                # complete index coverage. Only interactive non-strict
                # preview may expose explicitly marked partial navigation.
                allow_partial=not strict_freshness,
                # A symbol-only preview has no safe file scope. It is still
                # allowed as navigation evidence, but explicitly marks the
                # whole workspace unverified instead of paying a full hash
                # scan before the first response.
                paths=None if strict_freshness else list(paths or ()),
            )
            guard["_preview_deadline"] = started + budget_seconds
            guard["_guard_latency_ms"] = round((time.monotonic() - started) * 1000, 3)
            data = operation(guard)
            total_latency_ms = round((time.monotonic() - started) * 1000, 3)
            if isinstance(data, dict):
                data.setdefault("index_context", _index_context(engine, guard))
                operation_latency_ms = data.get("latency_ms")
                data["operation_latency_ms"] = operation_latency_ms
                data["guard_latency_ms"] = guard["_guard_latency_ms"]
                data["latency_ms"] = total_latency_ms
                if total_latency_ms > budget_seconds * 1000:
                    data["preview_complete"] = False
                    data["budget_exceeded"] = True
                    data["model_summary"] = str(data.get("model_summary", "")) + (
                        " Preview processing exceeded the requested budget; "
                        "treat this as an incomplete response."
                    )
            provenance, meta = provenance_bundle(data)
            provenance.append(
                {"source": "code_index_preview", "index_fingerprint": guard["index_fingerprint"]}
            )
            return ok(data, provenance, provenance_meta=meta)
    except StaleIndexError as exc:
        return fail("STALE_INDEX", str(exc), details=exc.details)
    except (ValueError, KeyError, TypeError) as exc:
        return fail("INVALID_ARGUMENT", str(exc))
    except Exception as exc:
        return fail("ENGINE_ERROR", f"{exc.__class__.__name__}: {exc}")


def _decorate_relationships(
    engine: Engine,
    rows: Sequence[dict[str, Any]],
    *,
    claim_prefix: str = "R",
    claim_start: int = 1,
    deadline: float | None = None,
    resolution_cache: ResolutionCache | None = None,
    query_symbol: str | None = None,
) -> list[dict[str, Any]]:
    decorated: list[dict[str, Any]] = []
    for index, raw in enumerate(rows, start=claim_start):
        row = dict(raw)
        if ":local-parameter" in str(row.get("provenance", "")):
            row.pop("claim_id", None)
            row["dst_resolution"] = "local_parameter"
            row["resolution"] = "none"
            decorated.append(row)
            continue
        source = str(row.get("src_symbol", ""))
        if (query_symbol and "." in query_symbol
                and source != query_symbol and not source.startswith(query_symbol + ".")
                and row.get("dst_symbol") != query_symbol):
            row.pop("claim_id", None)
            row["dst_resolution"] = "query_target_unverified"
            row["resolution"] = "none"
            decorated.append(row)
            continue
        if deadline is not None and time.monotonic() >= deadline:
            row["dst_resolution"] = "unresolved"
            row["resolution"] = "none"
            row["resolution_budget_exceeded"] = True
            decorated.append(row)
            continue
        row["dst_resolution"] = _classify_destination(
            engine, str(row.get("dst_symbol", "")), cache=resolution_cache,
            require_callable=row.get("edge_type") in _CALL_RELATION_TYPES,
        )
        row["resolution"] = _resolution_bucket(row["dst_resolution"])
        if row["dst_resolution"] == "unique" and row.get("file_path") and int(row.get("line", 0) or 0) > 0:
            row["claim_id"] = f"{claim_prefix}{index}"
        decorated.append(row)
    return decorated


def _classify_destination(
    engine: Engine,
    destination: str,
    *,
    cache: ResolutionCache | None = None,
    require_callable: bool = False,
) -> str:
    normalized = str(destination).strip()
    if not normalized:
        return "unresolved"
    cache_key = (normalized, require_callable)
    if cache is not None and cache_key in cache:
        return cache[cache_key]
    candidates = engine.index.find_exact_symbols(normalized, limit=500)
    exact = canonical_symbol_candidates([
        row for row in candidates
        if str(row.get("qualified_name", "")).strip() == normalized
    ])
    if len(exact) == 1 and len(candidates) < 500:
        result = "unique"
    elif len(exact) > 1 or (len(exact) == 1 and len(candidates) >= 500):
        result = "ambiguous"
    elif "." not in normalized and not normalized.startswith("<"):
        result = "not_qualified"
    else:
        result = "unresolved"
    callable_result = result
    if result == "unique" and (
        str(exact[0].get("provenance", "")).startswith("semantic-derived:")
        or exact[0].get("kind") in {"state", "config", "event", "cache", "database"}
    ):
        callable_result = "non_callable_target"
    if cache is not None and len(cache) <= 4094:
        # Both facts come from the same lookup. Preverified anchors remain
        # usable after a traversal deadline without another database query.
        cache[(normalized, False)] = result
        cache[(normalized, True)] = callable_result
    return callable_result if require_callable else result


def _relationship_projection(
    rows: Sequence[dict[str, Any]],
    *,
    maximum: int = 64,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    claims = [
        row for row in rows
        if row.get("dst_resolution") == "unique" and row.get("claim_id")
    ]
    excluded = [row for row in rows if row not in claims]
    counts: dict[str, int] = {}
    for row in excluded:
        reason = str(row.get("dst_resolution", "unresolved"))
        if reason == "unique":
            reason = "missing_witness"
        counts[reason] = counts.get(reason, 0) + 1
    if len(claims) > maximum:
        counts["claim_budget"] = counts.get("claim_budget", 0) + len(claims) - maximum
    return claims[:maximum], excluded[:32], counts


def _compact_relation_row(row: Any) -> dict[str, Any]:
    """Keep only fields needed to inspect a bounded relation candidate."""

    if not isinstance(row, dict):
        return {}
    allowed = (
        "src_symbol", "dst_symbol", "edge_type", "file_path", "line",
        "dst_resolution", "resolution", "claim_id", "provenance",
    )
    return {
        key: row[key]
        for key in allowed
        if key in row and isinstance(row[key], (str, int, float, bool))
    }


def _compact_evidence_record(record: Any) -> dict[str, Any]:
    """Project verbose engine evidence into a model-sized claim row."""

    if not isinstance(record, dict):
        return {}
    allowed = (
        "selection", "evidence_class", "source_symbol", "target_symbol",
        "edge_type", "file_path", "line", "dst_resolution", "resolution",
        "claim_id", "traversal_root",
    )
    return {
        key: record[key]
        for key in allowed
        if key in record and isinstance(record[key], (str, int, float, bool))
    }


def _bound_result_list(
    result: dict[str, Any],
    field: str,
    *,
    maximum: int,
) -> None:
    value = result.get(field)
    if not isinstance(value, list):
        return
    result[f"{field}_total"] = len(value)
    result[f"{field}_truncated"] = len(value) > maximum
    result[field] = value[:maximum]


def _compact_diagnostic_list(
    result: dict[str, Any],
    field: str,
    *,
    maximum: int = 8,
) -> None:
    """Keep ambiguity diagnostics useful without returning index-sized candidate arrays."""

    value = result.get(field)
    if not isinstance(value, list):
        return
    result[f"{field}_total"] = max(
        len(value), int(result.get(f"{field}_total", 0) or 0)
    )
    if field == "navigation_ambiguities":
        result[f"{field}_total"] = max(
            result[f"{field}_total"],
            int(result.get("navigation_ambiguity_count", 0) or 0),
        )
    compact: list[dict[str, Any]] = []
    for row in value[:maximum]:
        if not isinstance(row, dict):
            continue
        item = {
            key: row[key]
            for key in ("endpoint", "source", "file_path", "line", "edge_type", "reason")
            if key in row and isinstance(row[key], (str, int, float, bool))
        }
        candidates = row.get("candidates")
        if isinstance(candidates, list):
            item["candidate_sample_count"] = len(candidates)
        compact.append(item)
    result[field] = compact
    result[f"{field}_truncated"] = bool(
        result.get(f"{field}_truncated") or len(value) > len(compact)
    )


def find_symbols(engine: Engine, query: str, limit: int = 50, *, mode: str = 'indexed',
                 path_prefix: str | None = None, max_files: int = 400,
                 budget_seconds: float = 2.0,
                 additional_queries: Sequence[str] | None = None,
                 paths: Sequence[str] | None = None, _declaration_scan: bool = False, _python_hits=None,
                 _catalog=False) -> dict[str, Any]:
    normalized = _bounded_text(query, name="query")
    raw_extra = _as_seq(additional_queries, name='additional_queries')
    if len(raw_extra) > 3 or not all(isinstance(item, str) for item in raw_extra):
        raise ValueError('additional_queries accepts at most three string names')
    names = tuple(_bounded_text(item, name='additional_queries', maximum=120) for item in raw_extra)
    extra = tuple(dict.fromkeys(item for item in names if item != normalized))
    raw_paths = _as_seq(paths, name='paths')
    if len(raw_paths) > 4 or not all(isinstance(item, str) for item in raw_paths):
        raise ValueError('paths accepts at most four source file paths')
    scoped_paths = tuple(dict.fromkeys(_bounded_text(item, name='paths', maximum=500).replace('\\', '/')
                                      for item in raw_paths))
    if scoped_paths and path_prefix is not None:
        raise ValueError('paths and path_prefix are mutually exclusive')
    bounded = _limit(limit, name="limit", maximum=500)
    if mode == 'auto':
        if not scoped_paths and engine.index_build_status()['state'] in ('idle','partial','complete'):
            result = find_symbols(engine, normalized, bounded, mode='indexed', path_prefix=path_prefix, additional_queries=extra)
            if not result.get('error') and result['data'].get('symbols'):
                return result
            if result.get('error') and result['error']['code'] != 'STALE_INDEX':
                return result
        mode = 'source'
    if mode not in ('indexed', 'source'):
        raise ValueError('mode must be indexed or source')
    if mode == 'indexed':
        if scoped_paths:
            raise ValueError('paths require mode="source"')
        prefix = None
        path_is_directory = True
        if path_prefix is not None:
            # Reuse source discovery's path policy so indexed and source
            # modes agree on repository-relative files, directories and
            # excluded/symlinked scopes.
            from .source_symbols import _scope
            prefix, root = _scope(engine.workspace, _bounded_text(
                path_prefix, name='path_prefix', maximum=500
            ).replace('\\', '/'))
            path_is_directory = root.is_dir()
        def indexed_lookup() -> dict[str, Any]:
            queries = (normalized, *extra)
            pools: list[list[dict[str, Any]]] = []
            seen: set[tuple[Any, ...]] = set()
            coverage: dict[str, int] = {}
            deferred_state_rows = 0
            for name in queries:
                matches = engine.index.find_symbols(
                    name,
                    limit=bounded,
                    path_prefix=prefix,
                    path_is_directory=path_is_directory,
                )
                coverage[name] = len(matches)
                declarations = [row for row in matches if row.get('kind') != 'state']
                if declarations:
                    deferred_state_rows += len(matches) - len(declarations)
                    matches = declarations
                pool: list[dict[str, Any]] = []
                for row in matches:
                    identity = (row.get('id'), row.get('file_path'), row.get('start_line'), row.get('qualified_name'))
                    if identity not in seen:
                        seen.add(identity)
                        pool.append(row)
                pools.append(pool)
            # Preserve evidence for every explicit spelling before filling the
            # remaining bounded slots from the first query. This prevents a
            # broad spelling from starving a second requested declaration.
            rows: list[dict[str, Any]] = []
            for offset in range(max((len(pool) for pool in pools), default=0)):
                for pool in pools:
                    if offset < len(pool):
                        rows.append(pool[offset])
                        if len(rows) >= bounded:
                            break
                if len(rows) >= bounded:
                    break
            return {
                "query": normalized,
                **({"additional_queries": list(extra)} if extra else {}),
                **({"path_prefix": prefix} if prefix is not None else {}),
                "symbols": rows[:bounded],
                **({"query_coverage": coverage} if extra else {}),
                **({"state_rows_deferred": deferred_state_rows} if deferred_state_rows else {}),
            }
        return guarded_code_intel(
            engine,
            indexed_lookup,
            allow_oversize=True,
        )
    if not isinstance(query, str) or (path_prefix is not None and not isinstance(path_prefix, str)):
        raise ValueError('source query and path_prefix must be strings')
    files = _limit(max_files, name='max_files', maximum=4096 if _declaration_scan else 1000)
    if (isinstance(budget_seconds, bool) or not isinstance(budget_seconds, (int, float))
            or not 0.1 <= budget_seconds <= 5):
        raise ValueError('budget_seconds must be between 0.1 and 5')
    prefix = _bounded_text(path_prefix, name='path_prefix', maximum=500).replace('\\', '/') if path_prefix is not None else None
    from .source_symbols import source_symbols
    started = time.monotonic()
    try:
        data = source_symbols(engine, normalized, limit=bounded, path_prefix=prefix,
                              max_files=files, deadline=started + float(budget_seconds),
                              additional_queries=extra, paths=scoped_paths, declaration_scan=_declaration_scan,
                              python_hits=_python_hits, catalog=_catalog)
        data['latency_ms'] = round((time.monotonic() - started) * 1000, 3)
        if data.get('query_mode') == 'source_catalog':
            return ok(data, [{'source':'current_source'}])
        provenance, meta = provenance_bundle(data)
        provenance.append({'source': 'current_source'})
        return ok(data, provenance, provenance_meta=meta)
    except StaleIndexError as exc:
        return fail('SOURCE_CHANGED', str(exc), details=exc.details)
    except (ValueError, PolicyError) as exc:
        return fail('INVALID_ARGUMENT', str(exc))
    except Exception as exc:
        return fail('ENGINE_ERROR', f'{exc.__class__.__name__}: {exc}')


def find_references(engine: Engine, symbol: str, limit: int = 100, *, mode='auto', budget_seconds=4.0) -> dict[str, Any]:
    normalized = _bounded_text(symbol, name="symbol")
    bounded = _limit(limit, name="limit", maximum=1000)
    if mode not in ('source', 'auto', 'indexed') or not 0.1 <= budget_seconds <= 10:
        raise ValueError('Expected auto, source or indexed and 0.1–10 seconds')
    from .retrieval import source_references
    if mode == 'source' or (mode == 'auto' and engine.index_build_status()['state'] == 'running'):
        return source_references(engine, normalized, bounded, budget_seconds)
    def run() -> dict[str, Any]:
        all_rows = _decorate_relationships(
            engine, engine.index.find_references(normalized, limit=bounded), query_symbol=normalized
        )
        references, excluded, counts = _relationship_projection(all_rows)
        from .prose import relation_summary
        data: dict[str, Any] = {
            "symbol": normalized,
            "references": references,
            "references_total": len(all_rows),
            "references_truncated": len(references) < len(all_rows),
            "excluded_relationships": excluded,
            "excluded_relationship_counts": counts,
        }
        # Raw receiver-qualified spellings are absent from exact incoming-edge
        # lookup. Surface them separately without inventing a binding to query.
        remaining = max(0, bounded - len(all_rows))
        navigation = engine.index.find_reference_candidates(normalized, limit=min(32, remaining))
        candidates = []
        for raw in navigation["candidates"]:
            row = _compact_relation_row(raw)
            row.update(file_hash=raw.get("file_hash"), resolution="none",
                       binding_verified=False, navigation_only=True,
                       reason="receiver_spelling_only; query_target_unverified")
            candidates.append(row)
        from .reference_values import reference_values
        source = reference_values(engine.workspace, normalized,
                                  [*navigation["candidates"], *all_rows],
                                  limit=min(32, remaining) - len(candidates))
        candidates.extend(source.pop("candidates"))
        data.update(candidates=candidates, candidate_sample_count=len(candidates),
                    candidates_truncated=navigation["truncated"] or source["truncated"],
                    candidate_search_skipped=remaining == 0,
                    member_value_search=source,
                    exhaustive=False,
                    candidate_scope="Indexed receiver spellings and bounded Python member-value loads in sampled files. Inspect receiver source; these are not proven references to the requested declaration.")
        data["model_summary"] = relation_summary(data)
        return data
    result = guarded_code_intel(engine, run, allow_oversize=True)
    if mode == 'auto' and ((result.get('error') or {}).get('code') == 'STALE_INDEX' or
                           (not result.get('error') and not result['data']['references_total'])):
        fallback = source_references(engine, normalized, bounded, budget_seconds)
        if fallback.get('data'):
            fallback['data']['graph_status'] = 'unavailable' if result.get('error') else 'no_indexed_edges'
        return fallback
    return result


def relationships(
    engine: Engine,
    symbol: str,
    limit: int = 200,
    direction: str = "both",
) -> dict[str, Any]:
    normalized = _bounded_text(symbol, name="symbol")
    bounded = _limit(limit, name="limit", maximum=1000)
    def run() -> dict[str, Any]:
        all_rows = _decorate_relationships(
            engine, engine.index.find_relationships(normalized, limit=bounded, direction=direction),
            query_symbol=normalized,
        )
        primary, excluded, counts = _relationship_projection(all_rows)
        from .prose import relation_summary
        result = {
            "symbol": normalized,
            "relationships": primary,
            "relationships_total": len(all_rows),
            "relationships_truncated": len(primary) < len(all_rows),
            "excluded_relationships": excluded,
            "excluded_relationship_counts": counts,
        }
        result["model_summary"] = relation_summary(result)
        return result
    return guarded_code_intel(engine, run, allow_oversize=True)


def impact(engine: Engine, symbol: str | Sequence[str]) -> dict[str, Any]:
    batched = not isinstance(symbol, str)
    values = _as_seq(symbol, name="symbol")
    if not values or len(values) > 8:
        raise ValueError("symbol must contain between 1 and 8 symbols")
    normalized = tuple(dict.fromkeys(_bounded_text(item, name="symbol") for item in values))

    def project(name: str, position: int, cache: ResolutionCache) -> dict[str, Any]:
        result = engine.index.impact(name)
        all_rows = _decorate_relationships(
            engine, result.get("references", []),
            claim_prefix=f"I{position}R" if batched else "R",
            resolution_cache=cache,
            query_symbol=name,
        )
        refs, excluded, counts = _relationship_projection(
            all_rows, maximum=max(1, 64 // len(normalized)) if batched else 64,
        )
        if batched:
            refs = [_compact_relation_row(row) for row in refs]
            excluded = [_compact_relation_row(row) for row in excluded[:8]]
        result["references"] = refs
        result["references_total"] = len(all_rows)
        result["references_truncated"] = len(refs) < len(all_rows)
        result["excluded_relationships"] = excluded
        result["excluded_relationship_counts"] = counts
        if batched:
            result["excluded_relationships_total"] = sum(counts.values())
            result["excluded_relationships_truncated"] = sum(counts.values()) > len(excluded)
            result["exhaustive"] = False
        from .source_contracts import source_contracts
        result['source_contracts'] = source_contracts(
            engine.workspace, result.get('definitions', []), limit=max(1, 12 // len(normalized)),
            claim_prefix=f'I{position}C' if batched else 'C',
        )
        if batched:
            # The full files/tests arrays are broad lexical candidates and
            # duplicate the dedicated affected_tests query. Keep a small
            # deterministic sample plus counts so batch impact remains useful
            # without consuming the model context on repeated path strings.
            for field in ('files', 'tests'):
                values = result.get(field)
                if isinstance(values, list) and len(values) > 12:
                    result[f'{field}_total'] = len(values)
                    result[f'{field}_truncated'] = True
                    result[field] = values[:12]
        from .prose import relation_summary
        result["model_summary"] = relation_summary(
            {"symbol": name, "references": refs, "excluded_relationships": excluded}
        )
        if result['source_contracts']['constraints']:
            witnesses = ', '.join(
                f"[{row['claim_id']}] {row['parameter']}={row['value_source']} ({row['file_path']}:{row['line']})"
                for row in result['source_contracts']['constraints'][:4]
            )
            result['model_summary'] += '\nExisting source constraints: ' + witnesses
        return result

    def run() -> dict[str, Any]:
        cache: ResolutionCache = {}
        if not batched:
            return project(normalized[0], 1, cache)
        return {
            "query_mode": "batch-impact",
            "items": [project(name, position, cache) for position, name in enumerate(normalized, 1)],
            "item_count": len(normalized),
            "exhaustive": False,
        }
    return guarded_code_intel(engine, run, allow_oversize=True)


def _normalize_affected_tests_request(
    changed_symbols: Sequence[str] | str | None,
    changed_paths: Sequence[str] | str | None,
    max_nodes: int,
    budget_seconds: float,
) -> tuple[tuple[str, ...], tuple[str, ...], int, float]:
    symbol_values = _as_seq(changed_symbols, name="changed_symbols")
    path_values = _as_seq(changed_paths, name="changed_paths")
    if len(symbol_values) > 100 or len(path_values) > 100:
        raise ValueError("changed_symbols and changed_paths accept at most 100 items each")
    bounded_nodes = _limit(max_nodes, name="max_nodes", maximum=DEEP_MAX_NODES)
    if (
        isinstance(budget_seconds, bool)
        or not isinstance(budget_seconds, (int, float))
        or not math.isfinite(float(budget_seconds))
        or budget_seconds <= 0
    ):
        raise ValueError("budget_seconds must be a positive number")
    bounded_budget = min(float(budget_seconds), DEEP_MAX_BUDGET_SECONDS)
    symbols = tuple(_bounded_text(item, name="changed_symbol") for item in symbol_values)
    paths = tuple(
        _bounded_text(item, name="changed_path", maximum=500).replace("\\", "/")
        for item in path_values
    )
    if not symbols and not paths:
        raise ValueError("provide changed_paths (preferred) or changed_symbols")
    return symbols, paths, bounded_nodes, bounded_budget


def affected_tests(
    engine: Engine,
    changed_symbols: Sequence[str] | str | None = (),
    changed_paths: Sequence[str] | str | None = (),
    max_nodes: int = DEEP_DEFAULT_MAX_NODES,
    budget_seconds: float = DEEP_DEFAULT_BUDGET_SECONDS,
) -> dict[str, Any]:
    """Return the first candidate page with its available source witnesses."""
    started = time.monotonic()
    symbols, paths, nodes, budget = _normalize_affected_tests_request(
        changed_symbols, changed_paths, max_nodes, budget_seconds
    )
    result = _affected_tests_result(engine, symbols, paths, nodes, budget)
    if result.get('error'):
        return result
    fingerprint = next(item['index_fingerprint'] for item in result['provenance']
                       if item.get('index_fingerprint'))
    root_key = uuid.uuid4().hex
    state = {
        'protocol': STREAM_PROTOCOL, 'index_fingerprint': fingerprint,
        'changed_symbols': list(symbols), 'changed_paths': list(paths),
        'max_nodes': nodes, 'budget_seconds': budget, 'strict_freshness': True,
        'root_digest': root_key, 'page_offset': 0, 'token_version': 1,
    }
    engine.put_continuation(root_key, result)
    page = _affected_tests_page(engine, result, state, result['data'],
                                DEEP_MODEL_EVIDENCE_TESTS, include_diagnostics=True)
    if page.get('data') is not None:
        page['data']['total_latency_ms'] = round((time.monotonic() - started) * 1000, 3)
    return page


def _affected_tests_result(
    engine: Engine,
    changed_symbols: Sequence[str] | str | None = (),
    changed_paths: Sequence[str] | str | None = (),
    max_nodes: int = DEEP_DEFAULT_MAX_NODES,
    budget_seconds: float = DEEP_DEFAULT_BUDGET_SECONDS,
) -> dict[str, Any]:
    symbols, paths, bounded_nodes, bounded_budget = _normalize_affected_tests_request(
        changed_symbols, changed_paths, max_nodes, budget_seconds
    )
    def run() -> dict[str, Any]:
        started = time.monotonic()
        deadline = started + bounded_budget
        warnings: list[dict[str, str]] = []
        if bounded_nodes < DEEP_MAX_NODES:
            warnings.append({
                "code": "LOW_NODE_BUDGET",
                "message": "max_nodes below 300 can omit multi-hop test candidates; an empty result is not proof of no impact.",
            })
        if symbols and not paths:
            warnings.append({
                "code": "SYMBOL_ONLY_SCOPE",
                "message": "Prefer changed_paths with production source files. Symbol-only queries can miss module-level import evidence.",
            })
        if any(is_test_path(path) for path in paths):
            warnings.append({
                "code": "TEST_PATH_INPUT",
                "message": "Input paths include test files; their selection is not independent test discovery and must not be scored as such.",
            })
        # When paths and symbols are both supplied, the L4 API otherwise uses
        # only symbols to seed the walk. Resolve file scopes here so a hint
        # such as ModelField cannot silently suppress the source-file anchors.
        anchors = list(symbols)
        anchor_preparation_truncated = False
        anchor_set_bounded = False
        if paths:
            file_rows: list[dict[str, Any]] = []
            # Page source symbols instead of treating the first 200 rows as
            # the file's complete scope. Keep the cap explicit and separate
            # from deadline truncation so callers can distinguish the two.
            anchor_scan_limit = max(512, bounded_nodes * 4)
            source_paths = sorted(set(paths))
            per_path_limit = max(1, math.ceil(anchor_scan_limit / len(source_paths)))
            for path in source_paths:
                if time.monotonic() >= deadline:
                    anchor_preparation_truncated = True
                    break
                offset = 0
                path_count = 0
                while path_count < per_path_limit:
                    if time.monotonic() >= deadline:
                        anchor_preparation_truncated = True
                        break
                    page_limit = min(200, per_path_limit - path_count)
                    page = engine.index.find_symbols_in_file_page(
                        path, limit=page_limit, offset=offset
                    )
                    if not page:
                        break
                    file_rows.extend(page)
                    offset += len(page)
                    path_count += len(page)
                    if len(page) < page_limit:
                        break
                if path_count >= per_path_limit:
                    anchor_set_bounded |= bool(
                        engine.index.find_symbols_in_file_page(path, limit=1, offset=offset)
                    )
                if anchor_preparation_truncated:
                    break
            scopes = [
                str(row["qualified_name"]) for row in file_rows
                if row.get("qualified_name") and row.get("kind") in {"file", "module"}
            ]
            declarations = [
                str(row["qualified_name"]) for row in file_rows
                if is_source_scope_anchor(row)
            ]
            anchors = list(dict.fromkeys([*scopes, *declarations, *symbols]))
        if anchor_preparation_truncated:
            warnings.append({
                "code": "ANCHOR_PREPARATION_TRUNCATED",
                "message": "Some source-file anchors were not collected within the file/time budget; source scope is incomplete.",
            })
        if anchor_set_bounded:
            warnings.append({
                "code": "ANCHOR_SET_BOUNDED",
                "message": "The source contains more indexed symbols than the bounded anchor scan; callable symbols are prioritized and the remaining scope is not exhaustive.",
            })
        if len(anchors) > bounded_nodes:
            warnings.append({
                "code": "ANCHORS_EXCEED_NODE_BUDGET",
                "message": "Initial anchors exceed max_nodes; even initial source scope may be truncated before multi-hop traversal.",
            })
        # Reserve a bounded slice of the total budget for unique-resolution,
        # evidence projection, and envelope construction after the graph walk.
        # Without this reserve, a traversal that consumes the whole budget can
        # return on time but leave every edge unclassified and unusable as a
        # claim.
        # Large source scopes are dominated by broad framework fan-out. Keep a
        # larger reserve for projection and return a useful bounded answer
        # sooner; small/symbol-focused queries retain the original 20% split.
        large_scope = len(anchors) >= 24
        postprocess_budget = (
            min(8.0, bounded_budget * 0.4)
            if large_scope
            else min(5.0, bounded_budget * 0.2)
        )
        traversal_deadline = started + bounded_budget - postprocess_budget
        # Runtime registrations are a separate module-dependency proof class.
        # Read them before a graph operation can overrun its cooperative time
        # slice, and keep their execution condition out of unique call claims.
        runtime_dependencies = engine.index.runtime_dependency_candidates(
            paths, deadline=min(traversal_deadline, time.monotonic() + min(3.0, bounded_budget * 0.3)),
        ) if paths and bounded_budget > 0.001 else None
        # JS/TS package registrations are a separate, conditional evidence
        # path. Once that path has produced several bounded candidates, a full
        # repository BFS mostly walks framework hubs and spends the remaining
        # budget resolving ambiguous endpoints. Keep a short graph sample for
        # extra direct/path evidence, but do not make the model wait 20+ seconds
        # for low-signal multi-hop expansion. The result remains explicitly
        # non-exhaustive and carries the reason below.
        runtime_heavy_short_circuit = bool(
            runtime_dependencies
            and len(runtime_dependencies.get('candidates', [])) >= 4
            and paths
            and all(Path(path).suffix.casefold() in {'.js', '.jsx', '.ts', '.tsx', '.vue', '.mjs', '.cjs', '.mts', '.cts'}
                    for path in paths)
        )
        graph_deadline = traversal_deadline
        if runtime_heavy_short_circuit:
            graph_deadline = min(traversal_deadline, time.monotonic() + min(4.0, max(1.0, bounded_budget * 0.2)))
        # Verify a small anchor set while the request still has time. A single
        # engine operation can overrun its cooperative deadline; already
        # verified identities remain usable afterwards under the same guard
        # and index lock. Never infer uniqueness from membership in anchors.
        resolution_cache: ResolutionCache = {}
        anchor_resolution_deadline = min(
            traversal_deadline, time.monotonic() + min(0.5, bounded_budget * 0.1)
        )
        for anchor in anchors[:128]:
            if bounded_budget <= 0.001 or time.monotonic() >= anchor_resolution_deadline:
                break
            _classify_destination(engine, anchor, cache=resolution_cache)
        # A request whose budget is already below the scheduling/clock
        # resolution cannot safely start a graph walk.  Without this explicit
        # floor, monotonic clock jitter can make an expired request slip into
        # the engine and consume work after its caller's deadline.
        traversal_budget_remaining = traversal_deadline - time.monotonic()
        if bounded_budget <= 0.001 or traversal_budget_remaining <= 0:
            result: dict[str, Any] = {
                "changed_symbols": anchors, "changed_paths": list(paths),
                "tests": [], "direct_tests": [], "path_tests": [],
                "regression_tests": [], "test_selection_evidence": {},
                "traversed_relationships": [], "truncated": True,
                "deadline_exceeded": True,
            }
        else:
            result = dict(
                engine.index.affected_tests(
                    changed_symbols=tuple(anchors),
                    changed_paths=paths,
                    max_nodes=bounded_nodes,
                    deadline=graph_deadline,
                )
            )
        result["max_nodes"] = bounded_nodes
        if runtime_dependencies is not None:
            result['runtime_dependencies'] = runtime_dependencies
            runtime_paths = [item['test_path'] for item in runtime_dependencies.get('candidates', [])]
            for field in ('tests', 'path_tests'):
                result[field] = sorted(set(result.get(field, [])) | set(runtime_paths))
        result["requested_symbols"] = list(symbols)
        result["anchor_strategy"] = "source_paths_first" if paths else "symbols_only"
        result["initial_anchor_count"] = len(anchors)
        result["warnings"] = warnings
        result["anchor_preparation_truncated"] = anchor_preparation_truncated
        result["anchor_set_bounded"] = anchor_set_bounded
        result["graph_deadline_shortened"] = runtime_heavy_short_circuit
        result["graph_budget_seconds"] = round(max(0.0, graph_deadline - started), 6)
        if runtime_heavy_short_circuit:
            warnings.append({
                "code": "RUNTIME_DEPENDENCY_GRAPH_SLICE",
                "message": "Conditional JS/TS runtime candidates were found; broad multi-hop graph expansion was limited to a short sample. Follow evidence and use task_slice for deliberate deep exploration.",
            })
        if large_scope:
            warnings.append({
                "code": "LARGE_REPO_TIME_SLICE",
                "message": "Large source scope uses a shorter multi-hop time slice so the MCP response stays interactive; the bounded result is not exhaustive.",
            })
        if result.get("direct_heavy_short_circuit"):
            warnings.append({
                "code": "DIRECT_HEAVY_SHORT_CIRCUIT",
                "message": "A large complete direct-test witness set was found; broad multi-hop expansion is limited to a small bounded slice to avoid low-signal fan-out. Use task_slice for deliberate deep exploration.",
            })
        if result.get('direct_scan_budget_exceeded'):
            warnings.append({
                'code': 'DIRECT_SCAN_TIME_SLICE',
                'message': 'The initial direct scan used its bounded time share; remaining time was reserved for multi-hop traversal. Direct candidates may be incomplete.',
            })
        if result.get("direct_heavy_fanout_truncated"):
            warnings.append({
                "code": "DIRECT_HEAVY_FANOUT_BOUNDED",
                "message": "A small multi-hop sample was retained, then broad fan-out was stopped after its bounded slice; path candidates may remain undiscovered.",
            })
        result["budget_seconds"] = bounded_budget
        result["traversal_budget_seconds"] = round(
            bounded_budget - postprocess_budget, 6
        )
        result["deadline_exceeded"] = bool(result.get("deadline_exceeded"))
        for field, maximum in (
            ("tests", 256),
            ("direct_tests", 256),
            ("path_tests", 256),
            ("regression_tests", 256),
            ("ambiguous_endpoints", 8),
            ("unresolved_endpoints", 64),
            ("navigation_ambiguities", 8),
        ):
            _bound_result_list(result, field, maximum=maximum)
        for field in ("ambiguous_endpoints", "unresolved_endpoints", "navigation_ambiguities"):
            _compact_diagnostic_list(result, field)
        raw_traversed = result.get("traversed_relationships", [])
        projection_deadline = min(
            deadline,
            time.monotonic() + postprocess_budget,
        )
        # Test-selection proofs take priority over the general relationship
        # sample. Otherwise noisy traversal rows can consume the entire
        # projection budget and erase an already discovered direct witness.
        claim_counter = 0
        package_claim_ids: dict[tuple[str, int, str], str] = {}
        classified_evidence = 0
        evidence = result.get("test_selection_evidence", {})
        evidence_values = evidence.values() if isinstance(evidence, dict) else ()
        evidence_resolution_budget_exceeded = False
        record_lists = [
            sorted(
                records,
                key=lambda record: (
                    0 if record.get("resolution_method") == "package_consumer_harness" else
                    1 if record.get("selection") == "direct" else 2,
                ),
            )
            for records in evidence_values
            if isinstance(records, list)
        ]
        # Integration-harness witnesses are often the only exact edge for a
        # playground test. Put those test lists ahead of broad path candidates
        # so the bounded claim budget cannot hide the strongest package-level
        # evidence behind dozens of unrelated callers.
        record_lists.sort(
            key=lambda records: 0
            if any(
                isinstance(record, dict)
                and record.get("resolution_method") == "package_consumer_harness"
                for record in records
            )
            else 1
        )
        # Give every test a first witness before a single chatty test consumes
        # the bounded resolution budget. Candidate recall without a usable proof is not
        # a successful model-facing result.
        for evidence_round in zip_longest(*record_lists):
            for record in evidence_round:
                if not isinstance(record, dict) or not record.get("target_symbol"):
                    continue
                target = str(record["target_symbol"]).strip()
                callable_target = record.get("edge_type") in _CALL_RELATION_TYPES
                if (target, callable_target) not in resolution_cache and (
                    evidence_resolution_budget_exceeded
                    or time.monotonic() >= projection_deadline
                ):
                    evidence_resolution_budget_exceeded = True
                    record["dst_resolution"] = "unresolved"
                    record["resolution"] = "none"
                    continue
                if classified_evidence >= 256:
                    record["dst_resolution"] = "projection_budget"
                    record["resolution"] = "none"
                    continue
                classified_evidence += 1
                resolution_row = dict(record)
                resolution_row["dst_symbol"] = record["target_symbol"]
                record["dst_resolution"] = _classify_destination(
                    engine,
                    str(resolution_row["dst_symbol"]),
                    cache=resolution_cache,
                    require_callable=callable_target,
                )
                record["resolution"] = _resolution_bucket(record["dst_resolution"])
                if (
                    record["dst_resolution"] == "unique"
                    and int(record.get("line", 0) or 0) > 0
                    and record.get("resolution_method") == "package_consumer_harness"
                ):
                    # Package-level integration witnesses are a separate,
                    # bounded proof class. They must not consume the 64
                    # direct/path relationship claims and hide a direct test.
                    package_key = (
                        str(record.get("file_path", "")),
                        int(record.get("line", 0) or 0),
                        str(record.get("target_symbol", "")),
                    )
                    record["claim_id"] = package_claim_ids.setdefault(
                        package_key, f"P{len(package_claim_ids) + 1}"
                    )
                elif (
                    record["dst_resolution"] == "unique"
                    and int(record.get("line", 0) or 0) > 0
                    and claim_counter < 256
                ):
                    claim_counter += 1
                    record["claim_id"] = f"T{claim_counter}"
                elif (
                    record["dst_resolution"] == "unique"
                    and int(record.get("line", 0) or 0) > 0
                ):
                    record["dst_resolution"] = "claim_budget"
                    record["resolution"] = "none"
        projection_limit = 256
        all_traversed = _decorate_relationships(
            engine,
            raw_traversed[:projection_limit],
            deadline=projection_deadline,
            resolution_cache=resolution_cache,
        )
        resolution_budget_exceeded = any(
            bool(row.get("resolution_budget_exceeded")) for row in all_traversed
        )
        exposed_traversed, excluded_traversed, excluded_counts = _relationship_projection(all_traversed)
        result["traversed_relationships_total"] = len(raw_traversed)
        result["traversed_relationships_truncated"] = len(exposed_traversed) < len(raw_traversed)
        if len(raw_traversed) > projection_limit:
            excluded_counts["projection_budget"] = len(raw_traversed) - projection_limit
        result["traversed_relationships"] = [
            _compact_relation_row(row) for row in exposed_traversed[:DEEP_MODEL_RELATION_SAMPLE]
        ]
        result["excluded_relationships"] = [
            _compact_relation_row(row)
            for row in excluded_traversed[:DEEP_MODEL_CANDIDATE_SAMPLE]
        ]
        result["excluded_relationship_counts"] = excluded_counts
        evidence_map = result.get("test_selection_evidence", {})
        evidence_total = len(evidence_map) if isinstance(evidence_map, dict) else 0
        all_evidence_values = evidence_map.values() if isinstance(evidence_map, dict) else ()
        strong_test_total = sum(
            1 for records in all_evidence_values
            if isinstance(records, list) and any(
                isinstance(record, dict)
                and record.get("evidence_class") != "package_consumer"
                and record.get("selection") in {"direct", "path"}
                and record.get("dst_resolution") == "unique"
                and record.get("claim_id")
                for record in records
            )
        )
        all_evidence_values = evidence_map.values() if isinstance(evidence_map, dict) else ()
        integration_test_total = sum(
            1 for records in all_evidence_values
            if isinstance(records, list) and any(
                isinstance(record, dict)
                and record.get("evidence_class") == "package_consumer"
                and record.get("dst_resolution") == "unique"
                and record.get("claim_id")
                for record in records
            )
        )
        all_evidence_values = evidence_map.values() if isinstance(evidence_map, dict) else ()
        weak_regression_total = sum(
            1 for records in all_evidence_values
            if isinstance(records, list) and any(
                isinstance(record, dict) and record.get("selection") == "regression"
                for record in records
            )
        )
        from .test_evidence import _companion_paths
        companion_paths = set(_companion_paths(paths))

        def evidence_priority(item: tuple[str, Any]) -> tuple[int, bool, bool, str]:
            records = item[1] if isinstance(item[1], list) else []
            ranks: list[int] = []
            for record in records:
                if not isinstance(record, dict):
                    continue
                if record.get("dst_resolution") == "unique" and record.get("claim_id"):
                    selection = record.get("selection")
                    ranks.append(0 if selection == "direct" else 1 if selection == "path" else 2)
                elif record.get("selection") == "regression":
                    ranks.append(3)
                else:
                    ranks.append(4)
            # Names only break ties between candidates already selected by the graph.
            path = str(item[0])
            return min(ranks, default=4), path not in companion_paths, not is_test_path(Path(path).name), path

        ordered_evidence = (
            sorted(evidence_map.items(), key=evidence_priority)
            if isinstance(evidence_map, dict) else []
        )
        # Retain one compact witness per selected test in the server cache.
        # The page renderer applies the output budget; trimming here would
        # irreversibly lose proofs before later pages could request them.
        selected_tests = set(result.get('tests', []))
        bounded_evidence = {path: records for path, records in ordered_evidence if path in selected_tests}
        result["test_selection_evidence_total"] = evidence_total
        result["test_selection_evidence_truncated"] = evidence_total > len(bounded_evidence)
        result["test_selection_evidence"] = bounded_evidence
        excluded_test_evidence: list[dict[str, Any]] = []
        excluded_test_evidence_counts: dict[str, int] = {}
        for test_path, records in list(bounded_evidence.items()):
            if not isinstance(records, list):
                continue
            integration = [
                record for record in records
                if record.get("evidence_class") == "package_consumer"
                and record.get("dst_resolution") == "unique"
                and record.get("claim_id")
            ]
            strong = [
                record for record in records
                if record.get("evidence_class") != "package_consumer"
                and record.get("dst_resolution") == "unique"
                and record.get("claim_id")
            ]
            weak = [
                record for record in records
                if record.get("selection") == "regression"
            ]
            accepted = {id(record) for record in strong + integration + weak}
            for record in records:
                if id(record) in accepted:
                    continue
                reason = str(record.get("dst_resolution", "unresolved"))
                excluded_test_evidence_counts[reason] = (
                    excluded_test_evidence_counts.get(reason, 0) + 1
                )
                if len(excluded_test_evidence) < DEEP_MODEL_EXCLUDED_EVIDENCE:
                    excluded_test_evidence.append(
                        {"test_path": test_path, **_compact_evidence_record(record)}
                    )
            result["test_selection_evidence"][test_path] = [
                _compact_evidence_record(record)
                for record in (strong + integration + weak)[:DEEP_MODEL_EVIDENCE_PER_TEST]
            ]
        if evidence_resolution_budget_exceeded:
            resolution_budget_exceeded = True
        if resolution_budget_exceeded:
            result["deadline_exceeded"] = True
        result["resolution_budget_exceeded"] = resolution_budget_exceeded
        result["excluded_test_evidence"] = excluded_test_evidence
        result["excluded_test_evidence_counts"] = excluded_test_evidence_counts
        result["candidates"] = [
            _compact_relation_row(row)
            for row in excluded_traversed[:DEEP_MODEL_CANDIDATE_SAMPLE]
        ]
        result["candidates_total"] = max(
            0, result["traversed_relationships_total"] - len(exposed_traversed)
        )
        result["candidates_truncated"] = (
            result["candidates_total"] > len(result["candidates"])
        )
        result["query_mode"] = "deep"
        result["latency_ms"] = round((time.monotonic() - started) * 1000, 3)
        truncation_reasons: list[str] = []
        if runtime_dependencies and runtime_dependencies.get('truncated'):
            truncation_reasons.append('runtime_dependency_budget')
        if result.get("truncated"):
            truncation_reasons.append("engine_traversal_or_unresolved_endpoint")
        if result.get("direct_heavy_short_circuit"):
            truncation_reasons.append("direct_heavy_short_circuit")
        if result.get("direct_heavy_fanout_truncated"):
            truncation_reasons.append("direct_heavy_fanout_budget")
        if result.get("traversed_relationships_truncated"):
            truncation_reasons.append("model_relationship_budget")
        if result.get("test_selection_evidence_truncated"):
            truncation_reasons.append("test_evidence_budget")
        if result.get("ambiguous_endpoints"):
            truncation_reasons.append("ambiguous_endpoint")
        if result.get("unresolved_endpoints"):
            truncation_reasons.append("unresolved_endpoint")
        if result.get("navigation_ambiguities"):
            truncation_reasons.append("navigation_ambiguity")
        if result.get("deadline_exceeded"):
            truncation_reasons.append("time_budget")
            warnings.append({
                "code": "TIME_BUDGET_EXHAUSTED",
                "message": "The traversal or resolution time budget was exhausted; undiscovered tests may remain even with max_nodes=300.",
            })
        if anchor_preparation_truncated:
            truncation_reasons.append("anchor_preparation_budget")
        if anchor_set_bounded:
            truncation_reasons.append("anchor_set_budget")
        result["truncation"] = {
            "truncated": bool(truncation_reasons),
            "reasons": truncation_reasons,
        }
        # Bounded static candidates are never an exhaustive should-run set,
        # even if this particular walk drained its queue without truncation.
        result["exhaustive"] = False
        result["counts"] = {
            "conditional_runtime_candidates": len((runtime_dependencies or {}).get('candidates', [])),
            "caller_witnesses": sum(
                1 for row in exposed_traversed
                if str(row.get("edge_type", "")).upper()
                in {"CALLS", "REFERENCES", "API_CALLS", "ASYNC_CALLS"}
                and row.get("dst_resolution") == "unique"
                and int(row.get("line", 0) or 0) > 0
            ),
            "strong_tests": sum(
                1 for _ in range(strong_test_total)
            ),
            "integration_tests": sum(
                1 for _ in range(integration_test_total)
            ),
            "weak_regression_candidates": sum(
                1 for _ in range(weak_regression_total)
            ),
        }
        result["model_summary"] = affected_tests_summary(result, max_items=6)
        result["model_payload"] = {
            "bounded": True,
            "relation_sample": len(result.get("traversed_relationships", [])),
            "candidate_sample": len(result.get("candidates", [])),
            "evidence_test_sample": len(result.get("test_selection_evidence", {})),
            "evidence_per_test": DEEP_MODEL_EVIDENCE_PER_TEST,
            "provenance_budget": 64,
            "note": "Counts describe the bounded engine result; arrays are model-facing samples.",
        }
        return result

    return guarded_code_intel(engine, run)


def affected_tests_submit(
    engine: Engine,
    changed_symbols: Sequence[str] | str | None = (),
    changed_paths: Sequence[str] | str | None = (),
    max_nodes: int = DEEP_DEFAULT_MAX_NODES,
    budget_seconds: float = DEEP_DEFAULT_BUDGET_SECONDS,
) -> dict[str, Any]:
    """Queue one bounded deep query and return immediately with a job id."""

    symbols, paths, bounded_nodes, bounded_budget = _normalize_affected_tests_request(
        changed_symbols, changed_paths, max_nodes, budget_seconds
    )
    try:
        job_id = engine.submit_affected_job(
            lambda: affected_tests(
                engine,
                changed_symbols=symbols,
                changed_paths=paths,
                max_nodes=bounded_nodes,
                budget_seconds=bounded_budget,
            )
        )
    except RuntimeError as exc:
        return fail("JOB_CAPACITY", str(exc))
    return ok(
        {
            "job_id": job_id,
            "status": "queued",
            "poll_tool": "affected_tests_job_status",
            "exhaustive": False,
            "max_nodes": bounded_nodes,
            "budget_seconds": bounded_budget,
        },
        [{"source": "code_index_job_queue"}],
    )


def affected_tests_job_status(engine: Engine, job_id: str, wait_seconds: float = 5.0) -> dict[str, Any]:
    normalized = _bounded_text(job_id, name="job_id", maximum=64)
    if isinstance(wait_seconds, bool) or not isinstance(wait_seconds, (int, float)) or not math.isfinite(wait_seconds) or not 0 <= wait_seconds <= 10:
        raise ValueError('wait_seconds must be a finite number between 0 and 10')
    try:
        item = engine.get_affected_job(normalized, wait_seconds=float(wait_seconds))
    except Exception as exc:
        return fail("ENGINE_ERROR", f"{exc.__class__.__name__}: {exc}")
    if item is None:
        return fail(
            "JOB_NOT_FOUND",
            "affected-tests job is unknown or expired; submit a new job",
            details={"job_id": normalized},
        )
    status, result = item
    if status != "completed":
        return ok(
            {"job_id": normalized, "status": status, "poll_tool": "affected_tests_job_status",
             "result_pending": True, "next": "Poll again; pending is not an empty test result."},
            [{"source": "code_index_job_queue"}],
        )
    if not isinstance(result, dict):
        return fail("ENGINE_ERROR", "affected-tests job returned an invalid result")
    return ok(
        {"job_id": normalized, "status": "completed", "result": result},
        [{"source": "code_index_job_queue"}],
    )


def code_context(
    engine: Engine, path: str, line: int = 1, symbol: str | None = None,
    max_chars: int = 12000, max_related: int = 4, budget_seconds: float = 2.0,
    mode: str = 'auto', expected_source_sha256: str | None = None,
    *, include_tests: bool = True, additional_symbols: Sequence[str] | str | None = None,
    test_question: str | None = None, include_method_callers: bool = False, implementation_chain: bool = False,
    implementation_question: str | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    if not isinstance(include_tests, bool):
        raise ValueError('include_tests must be a boolean')
    task = engine.task_requirements
    task_context = task.summary() if task else None
    normalized = _bounded_text(path, name="path", maximum=500).replace('\\', '/')
    normalized, _ = engine.workspace.require_readable(normalized)
    if isinstance(line, bool) or not isinstance(line, int) or line < 1:
        raise ValueError('line must be a positive integer')
    bounded_chars = _limit(max_chars, name='max_chars', maximum=24000)
    if bounded_chars < 500:
        raise ValueError('max_chars must be at least 500')
    if isinstance(max_related, bool) or not isinstance(max_related, int) or not 0 <= max_related <= 8:
        raise ValueError('max_related must be between 0 and 8')
    if isinstance(budget_seconds, bool) or not isinstance(budget_seconds, (int, float)) or not 0.1 <= budget_seconds <= 5:
        raise ValueError('budget_seconds must be between 0.1 and 5')
    if mode not in ('auto', 'indexed', 'source', 'range'):
        raise ValueError('mode must be auto, indexed, source, or range')
    if expected_source_sha256 is not None and (not isinstance(expected_source_sha256, str)
            or not re.fullmatch(r'[0-9a-f]{64}', expected_source_sha256)):
        raise ValueError('expected_source_sha256 must be a lowercase SHA-256 hash')
    normalized_symbol = _bounded_text(symbol, name='symbol') if symbol is not None else None
    extra = _as_seq(additional_symbols, name='additional_symbols')
    if len(extra) > 3:
        raise ValueError('additional_symbols accepts at most 3 names')
    requested_symbols = tuple(dict.fromkeys([normalized_symbol, *(
        _bounded_text(item, name='additional_symbol') for item in extra)])) if extra else ()
    if extra and (normalized_symbol is None or mode not in ('auto', 'source')):
        raise ValueError('additional_symbols requires symbol and source or auto mode')
    if mode == 'range' and normalized_symbol is not None:
        raise ValueError('range mode reads consecutive lines; omit symbol')
    from .code_context import build_code_context, build_source_context, build_range_context
    fallback = None
    if not extra and mode not in ('source', 'range'):
        def indexed_read():
            return guarded_preview(
                engine, lambda guard: build_code_context(
                    engine, normalized, line=line, symbol=normalized_symbol, max_chars=bounded_chars,
                    max_related=max_related, guard=guard, expected_source_sha256=expected_source_sha256,
                    include_tests=include_tests),
                budget_seconds=float(budget_seconds), paths=[normalized],
            )
        if mode == 'auto':
            if engine.code_lock.acquire(blocking=False):
                try:
                    indexed = indexed_read()
                finally:
                    engine.code_lock.release()
            else:
                indexed = fail('INDEX_BUSY', 'Indexed graph work is running; reading current source without graph claims.')
        else:
            indexed = indexed_read()
        error = indexed.get('error')
        if error and error.get('details', {}).get('reason') == 'SOURCE_CHANGED_BETWEEN_READS':
            return fail('SOURCE_CHANGED', error['message'], details=error['details'])
        # A concurrent edit is a failed read, not permission to hide the race
        # by silently retrying. Discard *all* graph data on ordinary fallback.
        if not error:
            if mode == 'indexed' or indexed['data'].get('requested_source_indexed'):
                if task_context:
                    task.fresh()
                    indexed['data']['task_requirements'] = task_context
                return indexed
            fallback = {'code': 'DECLARATION_NOT_INDEXED',
                        'message': 'Requested declaration is absent from the index; using current-file analysis.'}
        elif (mode == 'indexed' or error['code'] not in {'STALE_INDEX', 'INDEX_BUSY'} or
              error.get('details', {}).get('reason') == 'SOURCE_CHANGED_DURING_READ'):
            return indexed
        else:
            fallback = {'code': error.get('details', {}).get('reason', error['code']),
                        'message': error['message'][:300]}
    try:
        with engine.source_lock:
            if extra:
                from .source_batch import build_source_batch
                data = build_source_batch(engine, normalized, requested_symbols, line=line,
                    max_chars=bounded_chars, deadline=started + float(budget_seconds),
                    expected_source_sha256=expected_source_sha256)
            elif mode == 'range':
                data = build_range_context(engine, normalized, line=line, max_chars=bounded_chars,
                                          deadline=started + float(budget_seconds),
                                          expected_source_sha256=expected_source_sha256)
            else:
                data = build_source_context(
                    engine, normalized, line=line, symbol=normalized_symbol, max_chars=bounded_chars,
                    max_related=max_related, deadline=started + float(budget_seconds),
                    expected_source_sha256=expected_source_sha256, include_tests=include_tests,
                    test_question=test_question, include_method_callers=include_method_callers,
                    implementation_chain=implementation_chain, implementation_question=implementation_question)
            if task_context:
                task.fresh()
                data = {'task_requirements': task_context, **data}
            if fallback:
                data['index_fallback'] = fallback
            data['latency_ms'] = round((time.monotonic() - started) * 1000, 3)
            provenance, meta = provenance_bundle(data)
            provenance.append({'source': 'current_source'})
            return ok(data, provenance, provenance_meta=meta)
    except StaleIndexError as exc:
        return fail('SOURCE_CHANGED', str(exc), details=exc.details)
    except (ValueError, KeyError, TypeError) as exc:
        return fail('INVALID_ARGUMENT', str(exc))
    except Exception as exc:
        return fail('ENGINE_ERROR', f'{exc.__class__.__name__}: {exc}')


def task_slice(
    engine: Engine,
    anchors: Sequence[str] | str | None,
    max_depth: int = 3,
    max_edges: int = 500,
    direction: str = "both",
    follow_runtime_flows: bool = False,
    max_pages: int = 4,
) -> dict[str, Any]:
    anchors = _as_seq(anchors, name="anchors")
    if not anchors or len(anchors) > 100:
        raise ValueError("anchors must contain between 1 and 100 items")
    normalized_anchors = tuple(_bounded_text(item, name="anchor") for item in anchors)
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0:
        raise ValueError("max_depth must be a non-negative integer")
    bounded_depth = min(max_depth, 8)
    bounded_edges = _limit(max_edges, name="max_edges", maximum=5000)
    bounded_pages = _limit(max_pages, name="max_pages", maximum=8)
    return guarded_code_intel(
        engine,
        lambda: engine.index.task_slice_pages(
            normalized_anchors,
            max_depth=bounded_depth,
            max_edges=bounded_edges,
            direction=direction,
            follow_runtime_flows=follow_runtime_flows,
            max_pages=bounded_pages,
        ),
    )


def status(engine: Engine, task_id: str | None = None, limit: int = 20) -> dict[str, Any]:
    bounded = _limit(limit, name="limit", maximum=100)
    normalized = _bounded_text(task_id, name="task_id", maximum=200) if task_id else None
    return guarded_task(
        engine,
        lambda: engine.store.get_task(normalized) if normalized else {"tasks": engine.store.list_tasks(bounded)},
    )


def context(engine: Engine, task_id: str) -> dict[str, Any]:
    normalized = _bounded_text(task_id, name="task_id", maximum=200)
    return guarded_task(
        engine,
        lambda: {
            "task_id": normalized,
            "investigation": engine.store.investigation_metrics(normalized),
            "model_usage": engine.store.model_usage_summary(normalized),
        },
    )


def task_report(engine: Engine, task_id: str, include_events: bool = False) -> dict[str, Any]:
    normalized = _bounded_text(task_id, name="task_id", maximum=200)
    return guarded_task(
        engine,
        lambda: build_task_report(engine.store, normalized, include_events=include_events),
    )


def memory(
    engine: Engine,
    query: str = "",
    paths: Sequence[str] | str | None = (),
    symbols: Sequence[str] | str | None = (),
    limit: int = 10,
) -> dict[str, Any]:
    paths = _as_seq(paths, name="paths")
    symbols = _as_seq(symbols, name="symbols")
    bounded = _limit(limit, name="limit", maximum=100)
    normalized_query = str(query).strip()
    if len(normalized_query) > 1000:
        raise ValueError("query exceeds the 1000-character limit")
    if len(paths) > 100 or len(symbols) > 100:
        raise ValueError("paths and symbols accept at most 100 items each")
    normalized_paths = tuple(
        _bounded_text(item, name="path", maximum=500) for item in paths if str(item).strip()
    )
    normalized_symbols = tuple(
        _bounded_text(item, name="symbol", maximum=500) for item in symbols if str(item).strip()
    )
    def run() -> dict[str, Any]:
        return {
            "experiences": engine.memory_store.retrieve(normalized_query, paths=normalized_paths, symbols=normalized_symbols, limit=bounded),
            "facts": engine.fact_store.retrieve(normalized_query, limit=bounded),
        }

    return guarded_task(engine, run)


def learn(engine: Engine, task_id: str, lesson: str) -> dict[str, Any]:
    normalized_task = _bounded_text(task_id, name="task_id", maximum=200)
    normalized_lesson = _bounded_text(lesson, name="lesson", maximum=8000)
    def run() -> dict[str, Any]:
        experience_id = engine.memory_store.record_human_lesson(normalized_task, normalized_lesson)
        return {"experience_id": experience_id, "task_id": normalized_task, "lesson": normalized_lesson}

    return guarded_task(engine, run)


def review_patch_contract(
    engine: Engine,
    changed_paths: Sequence[str] | str | None = (),
    limit: int = 64,
    allowed_function_bodies=None,
) -> dict[str, Any]:
    """Review current uncommitted changes for removed input contracts."""

    paths = _as_seq(changed_paths, name="changed_paths")
    if not paths or len(paths) > 20:
        raise ValueError("changed_paths must contain between 1 and 20 items")
    normalized = tuple(
        _bounded_text(item, name="changed_path", maximum=500).replace('\\', '/')
        for item in paths
    )
    bounded = _limit(limit, name="limit", maximum=128)
    from .source_contracts import review_patch_contract as review
    # This is an explicit post-edit review. It must remain callable when the
    # graph is stale; the result is diff evidence and carries no graph claims.
    def operation():
        from .contract_verification import verification_status as read_verification
        from .test_evidence import review_test_evidence
        from .baseline_assertions import baseline_test_evidence
        from .test_verification import test_verification_status
        from .verification_plan import patch_verification_plan
        from .state_effects import review_state_effects
        from .patch_scope import review_edit_scope
        result = review(engine.workspace, normalized, limit=bounded)
        result['edit_scope'] = review_edit_scope(engine, allowed_function_bodies)
        result['state_effects'] = review_state_effects(engine, result.get('changed_source_locations', []))
        result['test_evidence'] = review_test_evidence(engine, result.get('changed_source_locations', []))
        result['baseline_test_evidence'] = baseline_test_evidence(engine, result)
        if result['test_evidence']['candidates']:
            result['recommended_checks'].append(
                'Inspect the returned current test assertions, including output contracts; run relevant tests '
                'before declaring completion. These lexical candidates are not an exhaustive affected-test list.')
        result['behavioral_verification'] = read_verification(engine)
        result['requirements_verification'] = read_verification(engine, mode='requirements')
        result['test_verification'] = test_verification_status(engine)
        plan = patch_verification_plan(result)
        gate = dict(plan.get('delivery_gate') or {})
        source_hashes = {}
        for path in result.get('changed_files', []):
            try:
                _, source_file = engine.workspace.require_readable(path)
                source_hashes[path] = hashlib.sha256(source_file.read_bytes()).hexdigest()
            except (OSError, ValueError, PolicyError):
                continue
        gate.update({
            'baseline_commit': result.get('baseline_commit'),
            'patch_sha256': result.get('patch_sha256'),
            'changed_files': list(result.get('changed_files') or normalized),
            'source_hashes': source_hashes,
        })
        # Candidate verification runs later in this same MCP process. Retain
        # only the small delivery contract, never the full source/test packet.
        with engine.task_lock:
            engine.patch_review_gates.clear()
            engine.patch_review_gates[gate['baseline_commit'] or 'unknown'] = gate
        if engine.task_requirements:
            result['task_requirements'] = engine.task_requirements.summary()
        if plan['checks']:
            result['recommended_checks'] = list(dict.fromkeys(
                f"Run {check['test_selector']} for the assertion linked in {check['id']}."
                for check in plan['checks'])) + result['recommended_checks']
        # Put the actionable source/test link before generic diff diagnostics.
        return {'verification_plan': plan, **result}

    return _envelope(engine, operation, source="patch_diff")


def verification_status(engine: Engine, mode: str = 'compare_head') -> dict[str, Any]:
    from .contract_verification import verification_status as read_verification
    return _envelope(engine, lambda: read_verification(engine, mode=mode), source='local_verification_receipt')


def verify_build(engine: Engine, command, timeout_seconds: float = 20.0, proposed_edit=None, execution_targets=None):
    from .build_verification import verify_build as execute
    return _envelope(engine, lambda: execute(engine, command, timeout_seconds=timeout_seconds,
                     proposed_edit=proposed_edit, execution_targets=execution_targets), source='executed_build_command')


def verify_tests(engine: Engine, python: str, test_selectors=None, pytest_args=None, timeout_seconds: float = 20.0,
                 proposed_edit=None, mode: str = 'compatibility', check_pickle_state: bool = False,
                 check_exceptions: bool = False, restore_contract=None, target=None):
    from .test_verification import verify_tests as execute

    def run():
        selected, pinned = test_selectors, None
        if target is not None:
            from .patch_scope import _normalize
            from .pytest_discovery import discover
            from .contract_verification import _git
            scope, = _normalize(engine.workspace, [target])
            path, symbol = scope['path'], scope['symbol']
            engine.workspace.require_readable(path)
            if not path.endswith('.py') or not all(part.isidentifier() for part in symbol.split('.')):
                raise ValueError('Use a Python file and function or qualified method name')
            if proposed_edit is not None and (not isinstance(proposed_edit, dict) or proposed_edit.get('path') != path):
                raise ValueError('Verification target and proposed_edit must use the same path')
            if selected is None:
                head, selected = discover(engine.workspace, path, symbol)
            else:
                head = _git(engine.workspace, 'rev-parse', '--verify', 'HEAD').decode().strip()
            pinned = dict(scope, head=head)
        elif selected is None:
            raise ValueError('Supply test_selectors or a Python target with path and symbol')
        return execute(engine, python, selected, pytest_args=pytest_args, auto_target=pinned,
                       timeout_seconds=timeout_seconds, proposed_edit=proposed_edit, mode=mode,
                       check_pickle_state=check_pickle_state, check_exceptions=check_exceptions,
                       restore_contract=restore_contract)
    return _envelope(engine, run, source='executed_original_tests')


def verify_behavior(engine: Engine, command=None, probe_source: str | None = None, expected_changes=None,
                    probe_suffix: str | None = None, timeout_seconds: float = 20.0, expected_current=None, mode: str = 'compare_head',
                    coverage_matrix=None, spec_path: str | None = None, expected_relations=None, checks=None, action_source: str | None = None,
                    replay_check: str | None = None, proposed_edit=None):
    from .contract_verification import verify_behavior as execute
    return _envelope(engine, lambda: execute(engine, command, probe_source, expected_changes=expected_changes,
                     expected_current=expected_current, probe_suffix=probe_suffix, timeout_seconds=timeout_seconds,
                     mode=mode, coverage_matrix=coverage_matrix, spec_path=spec_path,
                     expected_relations=expected_relations, checks=checks, action_source=action_source,
                     replay_check=replay_check, proposed_edit=proposed_edit), source='executed_behavior_verification')


def check_repair_edits(engine: Engine, path, edits):
    from .contract_verification import check_repair_edits as inspect_edits
    return _envelope(engine, lambda: inspect_edits(engine, path, edits), source='current_source')


def preview_repair(engine: Engine, replay_check, path, edits, timeout_seconds, include_check_inputs=True, replay_pending=True):
    from .contract_verification import preview_repair as execute
    return _envelope(engine, lambda: execute(engine, replay_check, path, edits, timeout_seconds, include_check_inputs, replay_pending),
                     source='executed_candidate_check')


def retained_draft_context(engine, replay_check, path, draft_sha256, line, max_chars, symbol,
                           max_related=4, budget_seconds=2.0):
    from .contract_verification import retained_draft_context as read
    return _envelope(engine, lambda: read(engine, replay_check, path, draft_sha256,
                     line=line, max_chars=max_chars, symbol=symbol,
                     max_related=max_related, budget_seconds=budget_seconds), source='proposed_candidate_source')


def _preview_runtime_dependencies(
    engine: Engine, paths: Sequence[str], *, deadline: float,
) -> dict[str, Any]:
    """Project a small runtime-import sample with fresh chain witnesses.

    Preview checks only the requested source files. The optional runtime
    probe can reach other files, so each exposed import/registration witness
    must be independently hashed during this call. Neither a cached graph
    row nor a previous request establishes freshness here.
    """

    runtime = engine.index.runtime_dependency_candidates(paths, deadline=deadline, limit=4)
    verified: list[dict[str, Any]] = []
    hashes: dict[str, str | None] = {}
    for candidate in runtime.get("candidates", []):
        witnesses = [
            witness
            for step in candidate.get("chain", [])
            for witness in (step, step.get("registration"))
            if isinstance(witness, dict)
        ]
        if not witnesses:
            runtime["truncated"] = True
            continue
        complete = True
        for witness in witnesses:
            path = str(witness.get("file_path") or "")
            expected = str(witness.get("file_hash") or "")
            if not path or not expected or int(witness.get("line") or 0) <= 0:
                complete = False
                runtime["truncated"] = True
                break
            if path not in hashes:
                if time.monotonic() >= deadline:
                    complete = False
                    runtime["truncated"] = True
                    break
                try:
                    engine.workspace.require_readable(path)
                    hashes[path] = engine.workspace.hash_file(path)
                except (OSError, ValueError, PolicyError) as exc:
                    raise StaleIndexError(
                        "runtime preview witness is missing or unreadable; rebuild the index",
                        {"path": path, "freshness_scope": "runtime_witnesses"},
                    ) from exc
            if hashes[path] != expected:
                raise StaleIndexError(
                    "runtime preview witness changed; rebuild the index",
                    {"path": path, "freshness_scope": "runtime_witnesses"},
                )
        if complete:
            verified.append(candidate)
    runtime["candidates"] = verified
    runtime["witness_hashes_verified"] = True
    runtime["verified_file_count"] = len(hashes)
    return runtime


def _preview_test_imports(engine: Engine, paths: Sequence[str], *, deadline: float) -> dict[str, Any]:
    navigation = engine.index.test_import_candidates(paths, deadline=deadline, limit=4)
    verified = []
    hashes: dict[str, str | None] = {}
    for candidate in navigation['candidates']:
        complete = True
        for witness in candidate.get('witnesses', []):
            path, expected = witness.get('file_path'), witness.get('file_hash')
            if not path or not expected or int(witness.get('line') or 0) <= 0:
                complete = False
                break
            if path not in hashes:
                if time.monotonic() >= deadline:
                    complete = False
                    break
                try:
                    engine.workspace.require_readable(path)
                    hashes[path] = engine.workspace.hash_file(path)
                except (OSError, ValueError, PolicyError) as exc:
                    raise StaleIndexError('test import witness is missing or unreadable; rebuild the index',
                                          {'path': path, 'freshness_scope': 'test_import_witnesses'}) from exc
            if hashes[path] != expected:
                raise StaleIndexError('test import witness changed; rebuild the index',
                                      {'path': path, 'freshness_scope': 'test_import_witnesses'})
        if complete and candidate.get('witnesses'):
            verified.append(candidate)
        else:
            navigation['truncated'] = True
    navigation['candidates'] = verified
    navigation['witness_hashes_verified'] = True
    return navigation


def _preview_test_assertion_witnesses(
    engine: Engine,
    imports: dict[str, Any] | None,
    symbols: Sequence[str],
    *,
    deadline: float,
) -> dict[str, Any]:
    """Read a few literal test lines after an import witness is hash-checked.

    These are source witnesses, not executed tests or resolved call claims.
    They let a preview answer an obvious changed-test question without forcing
    a full multi-hop traversal merely to enumerate broad importers.
    """

    if not imports or not imports.get('candidates'):
        return {'candidates': [], 'exhaustive': False, 'truncated': False}
    needles = tuple(dict.fromkeys(
        str(symbol).rsplit('.', 1)[-1].casefold()
        for symbol in symbols if str(symbol).strip()
    ))
    witnesses: list[dict[str, Any]] = []
    for candidate in imports.get('candidates', [])[:4]:
        if time.monotonic() >= deadline:
            return {'candidates': witnesses, 'exhaustive': False, 'truncated': True}
        path = str(candidate.get('test_path') or '')
        if not path:
            continue
        try:
            _, absolute = engine.workspace.require_readable(path)
            raw = absolute.read_bytes()
            if len(raw) > 256_000:
                continue
            expected = next(
                (str(row.get('file_hash')) for row in candidate.get('witnesses', [])
                 if row.get('file_path') == path and row.get('file_hash')),
                None,
            )
            digest = hashlib.sha256(raw).hexdigest()
            if expected and digest != expected:
                raise StaleIndexError(
                    'test assertion witness changed; rebuild the index',
                    {'path': path, 'freshness_scope': 'test_import_witnesses'},
                )
            lines = raw.decode('utf-8-sig').splitlines()
        except UnicodeDecodeError:
            continue
        matches = []
        for number, text in enumerate(lines, 1):
            folded = text.casefold()
            if not any(needle and needle in folded for needle in needles):
                continue
            if not any(token in folded for token in ('def test', 'assert', 'frozendict', 'copy(')):
                continue
            matches.append({
                'file_path': path,
                'line': number,
                'file_hash': digest,
                'text': text[:240],
                'provenance': 'current-test-source',
            })
            if len(matches) >= 6:
                break
        if matches:
            witnesses.append({
                'test_path': path,
                'matches': matches,
                'scope': 'Literal source matches only; assertions were not executed and call/import binding remains unverified.',
            })
    return {
        'candidates': witnesses,
        'exhaustive': False,
        'truncated': len(imports.get('candidates', [])) > 4,
        'scope': 'Hash-verified test source witnesses selected from bounded import candidates; not coverage proof.',
    }


def affected_tests_preview(
    engine: Engine,
    changed_symbols: Sequence[str] | str | None = (),
    changed_paths: Sequence[str] | str | None = (),
    max_edges: int = 500,
    budget_seconds: float = 2.0,
    strict_freshness: bool = False,
) -> dict[str, Any]:
    """Preview one-hop facts and optional conditional runtime imports, without deep BFS."""

    if not isinstance(strict_freshness, bool):
        raise ValueError("strict_freshness must be a boolean")
    changed_symbols = _as_seq(changed_symbols, name="changed_symbols")
    changed_paths = _as_seq(changed_paths, name="changed_paths")
    bounded_edges = _limit(max_edges, name="max_edges", maximum=1000)
    if (
        isinstance(budget_seconds, bool)
        or not isinstance(budget_seconds, (int, float))
        or not math.isfinite(float(budget_seconds))
        or budget_seconds <= 0
    ):
        raise ValueError("budget_seconds must be a positive number")
    budget = min(float(budget_seconds), 2.0)
    symbols = tuple(_bounded_text(item, name="changed_symbol") for item in changed_symbols)
    paths = tuple(
        _bounded_text(item, name="changed_path", maximum=500).replace("\\", "/")
        for item in changed_paths
    )

    def run(guard: dict[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        deadline = float(guard.get("_preview_deadline", started + budget))
        # Reserve at most a quarter of the preview for source-root/import
        # navigation. These witnesses cannot be promoted to call-graph facts.
        test_imports = _preview_test_imports(
            engine, paths, deadline=min(deadline, started + budget * 0.25),
        ) if paths and time.monotonic() < deadline else None
        test_assertions = _preview_test_assertion_witnesses(
            engine, test_imports, symbols,
            deadline=min(deadline, started + budget * 0.5),
        )
        # The preview uses the same source-path-first contract as deep: hints
        # must not consume all 16 slots before source-file scope is considered.
        anchors: list[str] = []
        # Source files can contain hundreds of local state/parameter rows.
        # Querying short names such as ``loading`` turns the incoming LIKE
        # lookup into a full scan in very large JavaScript graphs. Keep the
        # preview's first page focused on module and declaration identities;
        # deep affected-tests retains the broader anchor preparation.
        preview_path_anchor_limit = 8
        preferred_kinds = {"file", "module", "class", "function", "method"}
        for path in paths:
            if len(anchors) >= preview_path_anchor_limit:
                break
            file_rows = engine.index.find_symbols_in_file(path, limit=200)
            file_rows = sorted(
                file_rows,
                key=lambda row: row.get("kind") not in {"file", "module"},
            )
            for row in file_rows:
                name = str(row.get("qualified_name", "")).strip()
                kind = str(row.get("kind", "")).strip().lower()
                if kind not in preferred_kinds:
                    continue
                if kind not in {"file", "module"} and "." not in name:
                    continue
                if name and name not in anchors:
                    anchors.append(name)
                    if len(anchors) >= preview_path_anchor_limit:
                        break
        focused: list[str] = []
        for symbol in symbols[:8]:
            if paths and time.monotonic() < deadline and any(
                str(row.get('qualified_name', '')) == symbol and row.get('file_path') in paths
                for row in engine.index.find_exact_symbols(symbol, limit=500)
            ):
                focused.append(symbol)
        for symbol in symbols:
            if len(anchors) >= 16:
                break
            if symbol not in anchors:
                anchors.append(symbol)
        raw_rows: list[dict[str, Any]] = []
        seen_edges: set[tuple[str, str, str, str, int]] = set()
        timed_out = False
        # Keep declared file scope, but spend the small query budget on exact
        # hints verified to belong to those files before broad module fan-out.
        for anchor in dict.fromkeys([*focused, *anchors]):
            if time.monotonic() >= deadline:
                timed_out = True
                break
            for raw in engine.index.find_relationships(
                anchor,
                limit=min(100, bounded_edges - len(raw_rows)),
                direction="both",
                prioritize=True,
            ):
                if len(raw_rows) >= bounded_edges:
                    timed_out = True
                    break
                identity = (
                    str(raw.get("src_symbol", "")), str(raw.get("dst_symbol", "")),
                    str(raw.get("edge_type", "")), str(raw.get("file_path", "")),
                    int(raw.get("line", 0) or 0),
                )
                if identity in seen_edges:
                    continue
                seen_edges.add(identity)
                raw_rows.append(raw)
                if len(raw_rows) >= bounded_edges:
                    timed_out = True
                    break
                if time.monotonic() >= deadline:
                    timed_out = True
                    break
            if timed_out:
                break
        # Destination resolution can be substantially more expensive than
        # the indexed relationship lookup in large JavaScript graphs. Respect
        # the preview deadline here so a first page never turns into an
        # unbounded proof-resolution pass.
        all_rows = _decorate_relationships(engine, raw_rows, deadline=deadline)
        rows, excluded, excluded_counts = _relationship_projection(all_rows, maximum=16)
        excluded_total = sum(excluded_counts.values())
        # Preview diagnostics are a sample, not an invitation to copy the
        # unresolved graph into the client's context. Keep identities and
        # witnesses while omitting database IDs and repeated source hashes.
        rows = [_compact_relation_row(row) for row in rows]
        excluded = [_compact_relation_row(row) for row in excluded[:8]]
        direct_tests = sorted({
            str(row.get("file_path", ""))
            for row in all_rows
            if str(row.get("edge_type", "")).upper() == "TESTS"
            and str(row.get("file_path", ""))
            and row.get("dst_resolution") == "unique"
            and int(row.get("line", 0) or 0) > 0
        })
        # A normal one-hop call graph cannot join runtime module aliases.
        # If it produced no direct tests, spend only the remaining preview
        # budget on the existing bounded runtime-import query, not deep BFS.
        runtime_dependencies = None
        if paths and not direct_tests and time.monotonic() < deadline:
            runtime_dependencies = _preview_runtime_dependencies(engine, paths, deadline=deadline)
        from .prose import runtime_dependency_summary
        model_summary = (
            f"Preview: {len(rows)} one-hop relationship witnesses and "
            f"{len(direct_tests)} direct test candidates were found for "
            f"{len(anchors)} anchor(s). This is not a complete impact result; "
            "request deep evidence only if this response is insufficient."
        )
        runtime_summary = runtime_dependency_summary(runtime_dependencies or {}, max_items=4)
        if runtime_summary:
            model_summary += "\n" + runtime_summary
        if test_imports and test_imports['candidates']:
            model_summary += (f"\n{len(test_imports['candidates'])} test file(s) have matching Python import "
                              "witnesses. Inspect test_import_candidates; import bindings and test coverage "
                              "are unverified, not resolved affected-test claims.")
        if test_assertions.get('candidates'):
            model_summary += (f"\n{len(test_assertions['candidates'])} import candidate(s) also contain literal "
                              "target/test assertion lines. Use test_assertion_witnesses before requesting deep traversal; "
                              "these lines are unexecuted source evidence.")
        relationship_sample = rows
        excluded_sample = excluded
        relationship_sample_deferred = 0
        if test_assertions.get('candidates'):
            # Once a preview has concrete test-line witnesses, broad
            # unresolved edge diagnostics are redundant with the separate
            # impact call and only inflate model context.
            relationship_sample = rows[:4]
            excluded_sample = []
            relationship_sample_deferred = max(0, len(rows) - len(relationship_sample)) + len(excluded)
            model_summary += (
                f"\n{relationship_sample_deferred} broad relationship diagnostics are deferred because "
                "the preview already contains test-line witnesses; request deep only for missing multi-hop evidence."
            )
            if test_imports and test_imports.get('candidates'):
                # Assertion witnesses retain the hash-bound source lines. Keep
                # only the import candidate identity/binding status here to
                # avoid repeating full import witnesses and verbose conditions.
                test_imports = {
                    **test_imports,
                    'candidates': [
                        {
                            key: candidate.get(key)
                            for key in ('test_path', 'source_path', 'resolution', 'binding_verified')
                            if key in candidate
                        }
                        for candidate in test_imports['candidates']
                    ],
                    'witnesses_deferred_to': 'test_assertion_witnesses',
                }
        elapsed_ms = round((time.monotonic() - started) * 1000, 3)
        coverage = guard.get("index_coverage", {})
        mismatches = guard.get("workspace_source_mismatches", {})
        unverified_paths = sorted(
            set(mismatches.get("added", []))
            | set(coverage.get("deferred_file_sample", []))
        )
        unverified_total = max(
            len(mismatches.get("added", [])),
            int(coverage.get("deferred_file_count", 0) or 0),
        ) + int(coverage.get("skipped_file_count", 0) or 0)
        coverage_complete = bool(guard.get("coverage_complete"))
        continuation_token = (
            engine.issue_continuation_token({
                "index_fingerprint": guard["index_fingerprint"],
                "changed_symbols": list(symbols),
                "changed_paths": list(paths),
                "max_nodes": DEEP_DEFAULT_MAX_NODES,
                "budget_seconds": DEEP_DEFAULT_BUDGET_SECONDS,
                "strict_freshness": strict_freshness,
            })
            if coverage_complete
            else None
        )
        return {
            "query_mode": "preview",
            "changed_symbols": list(symbols),
            "changed_paths": list(paths),
            "anchors": anchors,
            "focus_symbols": focused,
            "anchor_strategy": "source_paths_first" if paths else "symbols_only",
            "relationships": relationship_sample,
            "relationships_total": len(all_rows),
            "relationships_truncated": len(relationship_sample) < len(all_rows),
            "relationship_diagnostics_deferred": relationship_sample_deferred,
            "excluded_relationships": excluded_sample,
            "excluded_relationship_counts": excluded_counts,
            "excluded_relationships_total": excluded_total,
            "excluded_relationships_truncated": excluded_total > len(excluded),
            "direct_test_candidates": direct_tests,
            "test_import_candidates": test_imports,
            "test_assertion_witnesses": test_assertions,
            "runtime_dependencies": runtime_dependencies,
            "hit_counts": {
                "relationship_witnesses": len(all_rows),
                "unique_relationship_witnesses": len(rows),
                "direct_test_candidates": len(direct_tests),
                "conditional_runtime_candidates": len((runtime_dependencies or {}).get("candidates", [])),
                "import_navigation_candidates": len((test_imports or {}).get('candidates', [])),
            },
            "preview_complete": (
                not timed_out
                and len(all_rows) < bounded_edges
                and len(rows) == len(all_rows)
                and not (runtime_dependencies or {}).get("truncated", False)
                and not (test_imports or {}).get('truncated', False)
            ),
            "exhaustive": False,
            # Deep continuation requires a complete index. Partial preview
            # evidence remains useful for navigation, but must not advertise
            # a next action that the fail-closed deep guard will reject.
            "has_more": coverage_complete,
            "continuation_available": coverage_complete,
            "continuation_blocked_reason": (
                None if coverage_complete else "index_coverage_incomplete"
            ),
            "continuation_token": continuation_token,
            "next": "affected_tests_continue" if coverage_complete else None,
            "preview_only": not coverage_complete,
            "coverage_complete": coverage_complete,
            "freshness_scope": guard.get("freshness_scope", "workspace"),
            "workspace_changes_unverified": bool(
                guard.get("workspace_changes_unverified", False)
            ),
            "strict_freshness": strict_freshness,
            "deferred_file_count": int(coverage.get("deferred_file_count", 0) or 0),
            "unverified_paths": unverified_paths[:128],
            "unverified_paths_total": unverified_total,
            "unverified_paths_truncated": unverified_total > len(unverified_paths[:128]),
            "skipped_file_count": int(coverage.get("skipped_file_count", 0) or 0),
            "latency_ms": elapsed_ms,
            "model_summary": model_summary,
        }

    return guarded_preview(
        engine,
        run,
        budget_seconds=budget,
        paths=paths,
        strict_freshness=bool(strict_freshness),
    )


def investigate_change_packet(
    engine: Engine,
    *,
    requirement: str | None = None,
    changed_paths: Sequence[str] | str | None = (),
    changed_symbols: Sequence[str] | str | None = (),
    source_path: str | None = None,
    source_symbol: str | None = None,
    max_chars: int = 12000,
    max_related: int = 2,
    budget_seconds: float = 5.0,
    response_detail: str = 'full',
) -> dict[str, Any]:
    """Compose checked source and graph sections under one cooperative budget."""
    if response_detail not in ('full', 'focus'):
        raise ValueError('response_detail must be full or focus')
    path_values = _as_seq(changed_paths, name='changed_paths')
    symbol_values = _as_seq(changed_symbols, name='changed_symbols')
    if len(path_values) > 8 or len(symbol_values) > 8:
        raise ValueError('changed_paths and changed_symbols accept at most 8 items each')
    paths = tuple(_bounded_text(item, name='changed_path', maximum=500).replace('\\', '/')
                  for item in path_values)
    symbols = tuple(_bounded_text(item, name='changed_symbol')
                    for item in symbol_values)
    source_path = (_bounded_text(source_path, name='source_path', maximum=500).replace('\\', '/')
                   if source_path is not None else (paths[0] if paths else None))
    source_symbol = (_bounded_text(source_symbol, name='source_symbol')
                     if source_symbol is not None else (symbols[0] if symbols else None))
    if requirement is not None:
        if not isinstance(requirement, str):
            raise ValueError('requirement must be text')
        paths = tuple(dict.fromkeys(p for p in (source_path, *paths) if p))
        symbols = tuple(dict.fromkeys(s for s in (source_symbol, *symbols) if s))
        requirement = _bounded_text(requirement, name='requirement', maximum=2000)
    elif not paths and not symbols:
        raise ValueError('provide changed_paths or changed_symbols')
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or not 500 <= max_chars <= 24000:
        raise ValueError('max_chars must be between 500 and 24000')
    if isinstance(max_related, bool) or not isinstance(max_related, int) or not 0 <= max_related <= 8:
        raise ValueError('max_related must be between 0 and 8')
    if (isinstance(budget_seconds, bool) or not isinstance(budget_seconds, (int, float))
            or not math.isfinite(float(budget_seconds)) or not 0.5 <= budget_seconds <= 10):
        raise ValueError('budget_seconds must be between 0.5 and 10')
    started = time.monotonic()
    deadline = started + float(budget_seconds)
    if requirement is not None:
        from .investigation import investigate
        try:
            data = investigate(engine,requirement,paths,symbols,max_chars,max_related,deadline,response_detail=='full')
            if data.get('next_read') and data.get('completion_site'):
                from .generation import complete_discovery
                from .required_preview import attach_readonly_examples
                complete_discovery(engine, data, max_chars, max_related, deadline)
                attach_readonly_examples(engine, data)
            if max_related and data.get('next_read'):
                if not getattr(engine,'read_only_session',False) and data.get('investigation',{}).get('task') in ('repair','change'):
                    from .verification_plan import investigation_verification
                    investigation_verification(data,engine.workspace)
                from .prompt_references import supplement_current
                target = data['next_read']['arguments']
                supplement_current(engine, data, target['symbol'], target['path'], seconds=deadline-time.monotonic(),
                                   chars=max_chars-sum(len(s['text']) for s in data['sources'].values()))
        except (StaleIndexError, OSError, PolicyError):
            return fail('SOURCE_CHANGED', 'Change evidence became unavailable; restart discovery.')
        data['elapsed_ms'] = round((time.monotonic()-started)*1000, 3)
        provenance, meta = provenance_bundle({'sources': data['sources']})
        return ok(data, provenance, provenance_meta=meta)
    sections: dict[str, Any] = {}
    sources: dict[str, Any] = {}
    versions: dict[str, str] = {}

    def run_section(operation, *, graph=False):
        remaining = deadline - time.monotonic()
        if remaining < 0.1:
            return fail('PACKET_BUDGET_EXHAUSTED', 'Shared packet budget exhausted; this section was not queried.')
        if graph and not engine.code_lock.acquire(blocking=False):
            return fail('INDEX_BUSY', 'Graph work is running; retry this section separately after the job completes.')
        try:
            return operation(remaining)
        except (ValueError, TypeError, KeyError, PolicyError) as exc:
            return fail('INVALID_ARGUMENT', str(exc))
        except OSError as exc:
            return fail('SOURCE_READ_ERROR', str(exc))
        finally:
            if graph:
                engine.code_lock.release()

    if source_path:
        sections['source'] = run_section(lambda remaining: code_context(
            engine, source_path, symbol=source_symbol, max_chars=max_chars,
            max_related=max_related, budget_seconds=min(remaining, 5.0),
            mode='source', include_tests=True,
            include_method_callers=response_detail == 'focus' and len(symbols) <= 1,
        ))
    else:
        sections['source'] = fail('NOT_REQUESTED', 'No source_path was supplied.')
    raw_source = sections['source'].get('data') or {}
    if not sections['source'].get('error'):
        from .response_view import answer_context
        sections['source'] = answer_context(sections['source'], engine.workspace)
    resolved = raw_source.get('target_symbol')
    query = resolved or source_symbol
    focused = response_detail == 'focus' and resolved and len(symbols) <= 1
    if not focused:
        sections['symbols'] = (run_section(lambda remaining: find_symbols(
            engine, query, limit=8, mode='source', path_prefix=source_path,
            budget_seconds=min(remaining, 5.0),
        )) if query else fail('NOT_REQUESTED', 'No declaration was selected; provide source_symbol for symbol lookup.'))
    # A file-selected declaration can have a source-root prefix (src.pkg.fn).
    # Do not redirect unrelated change anchors to the selected declaration.
    anchors = tuple(dict.fromkeys(resolved if resolved and resolved.endswith('.' + name) else name
                                  for name in symbols))
    impact_symbols = anchors if len(anchors) > 1 else (anchors[0] if anchors else query)
    sections['impact'] = (run_section(lambda remaining: impact(engine, impact_symbols), graph=True)
        if symbols or query else fail('NOT_REQUESTED', 'No declaration was selected; use affected_tests for the changed file scope.'))
    sections['affected_tests'] = run_section(lambda remaining: affected_tests_preview(
        engine, changed_symbols=anchors, changed_paths=paths, max_edges=300,
        budget_seconds=min(remaining, 2.0), strict_freshness=False,
    ), graph=True)

    def collect_versions(value):
        if isinstance(value, dict):
            path, digest = value.get('file_path') or value.get('path'), value.get('file_hash')
            if path and digest:
                if path in versions and versions[path] != digest:
                    raise StaleIndexError('File versions differ across packet sections', {'path': path})
                versions[path] = digest
            for child in value.values():
                collect_versions(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                collect_versions(child)

    try:
        for name, section in sections.items():
            if section.get('error'):
                if section['error']['code'] == 'SOURCE_CHANGED':
                    return fail('SOURCE_CHANGED', 'Source changed during packet assembly; restart the request.',
                                details={'section': name, 'cause': section['error']})
                continue
            collect_versions(section.get('data'))
            data = section['data']
            local_sources = data.pop('sources', {})
            if local_sources:
                sources.update({key: value for key, value in local_sources.items() if key not in sources})
                data['source_ids'] = list(local_sources)
                data.pop('citation_format', None)
        from .generation import generation_contract
        contract = generation_contract(engine.workspace, sections, raw_source, sources,
            deadline=deadline, max_chars=min(3000, max_chars // 3) if max_related else 0)
        collect_versions(sources)
        if focused:
            from .generation import focus_sections
            focus_sections(sections)
        # Recheck displayed file versions after all later graph/source work.
        # Graph guards remain per-section; this is not an atomic repo snapshot.
        with engine.source_lock:
            for path, expected in versions.items():
                if engine.workspace.hash_file(path, allow_missing=True) != expected:
                    raise StaleIndexError('Source changed before packet return', {'path': path})
    except (StaleIndexError, OSError, PolicyError, ValueError) as exc:
        return fail('SOURCE_CHANGED', str(exc), details=getattr(exc, 'details', None))

    elapsed = time.monotonic() - started
    data = {
        'changed_paths': list(paths), 'changed_symbols': list(symbols),
        'source_path': source_path, 'source_symbol': source_symbol,
        'sections': sections, 'sources': sources, 'elapsed_ms': round(elapsed * 1000, 3),
        'budget_seconds': budget_seconds, 'deadline_exceeded': elapsed >= budget_seconds,
        'response_detail': 'focus' if focused else 'full', 'generation_contract': contract,
        'exhaustive': False,
        'incomplete_sections': [name for name, value in sections.items() if value.get('error')],
        'source_text_format': 'numbered-lines',
        'citation_format': 'Cite [source_id:start-end] using the shared sources map; relationship claim IDs are local to their section.',
        'scope': 'Per-section evidence, never exhaustive or an atomic repository snapshot. Displayed file hashes are rechecked before return. The shared deadline is cooperative; an in-flight guard/query can overrun it. Inspect section errors and continuations.',
    }
    # Graph claims retain their own provenance/ID scope in each section.
    provenance, meta = provenance_bundle({'sources': sources})
    return ok(data, provenance, provenance_meta=meta)


def affected_tests_continue(
    engine: Engine,
    continuation_token: str,
    max_nodes: int | None = None,
    budget_seconds: float | None = None,
    page_size: int = 64,
) -> dict[str, Any]:
    """Continue a preview with a separately bounded, paged deep query.

    The first call performs the deep traversal once and caches its bounded
    result for this server process. Later calls page that immutable result and
    recheck freshness, without repeating the graph walk. The token is integrity-
    checked and bound to the index fingerprint and original paths.
    """

    started = time.monotonic()
    if isinstance(continuation_token, str) and continuation_token.startswith('h1.'):
        state = engine.get_continuation_token(continuation_token)
        if state is None:
            return fail(
                'CONTINUATION_EXPIRED',
                'continuation token is unknown, expired, or belongs to another server; request a new preview and copy its token exactly',
            )
    else:
        state = _decode_stream_token(continuation_token)
    token_max_nodes = int(state["max_nodes"])
    token_budget_seconds = float(state["budget_seconds"])
    if max_nodes is not None and max_nodes != token_max_nodes:
        raise ValueError("continuation max_nodes must match the preview request")
    if budget_seconds is not None and float(budget_seconds) != token_budget_seconds:
        raise ValueError("continuation budget_seconds must match the preview request")
    max_nodes = token_max_nodes
    budget_seconds = token_budget_seconds
    bounded_page_size = _limit(page_size, name="page_size", maximum=256)
    token_page_size = state.get("page_size")
    if token_page_size is not None and int(state.get("page_offset", 0) or 0) > 0:
        if bounded_page_size != int(token_page_size):
            raise ValueError("continuation page_size must match the original page")
    root_key = str(state.get("root_digest") or _stream_cache_key(continuation_token))
    page_offset = int(state.get("page_offset", 0) or 0)
    cached = engine.get_continuation(root_key)
    if cached is not None or page_offset:
        # Cached proofs still depend on current whole-workspace bytes. A
        # first preview-to-deep call instead gets the same full check inside
        # _affected_tests_result; running both checks just hashes twice.
        try:
            with engine.code_lock:
                freshness = engine.guard.check()
        except StaleIndexError as exc:
            return fail("STALE_INDEX", str(exc), details=exc.details)
        current_fingerprint = str(freshness["index_fingerprint"])
        if current_fingerprint != str(state["index_fingerprint"]):
            return fail(
                "STALE_CONTINUATION",
                "affected-tests continuation belongs to a different index snapshot",
                details={
                    "token_index_fingerprint": state["index_fingerprint"],
                    "current_index_fingerprint": current_fingerprint,
                },
            )
        if cached is None:
            return fail(
                "CONTINUATION_EXPIRED",
                "affected-tests continuation result expired; run affected_tests_preview again",
                details={"root_digest": root_key},
            )
    else:
        result = _affected_tests_result(
            engine,
            changed_symbols=state["changed_symbols"],
            changed_paths=state["changed_paths"],
            max_nodes=max_nodes,
            budget_seconds=budget_seconds,
        )
        if result.get("error") is not None:
            return result
        current = next(
            (
                item.get("index_fingerprint")
                for item in result.get("provenance", [])
                if isinstance(item, dict) and item.get("index_fingerprint")
            ),
            None,
        )
        if current != state["index_fingerprint"]:
            return fail(
                "STALE_CONTINUATION",
                "affected-tests continuation belongs to a different index snapshot",
                details={
                    "token_index_fingerprint": state["index_fingerprint"],
                    "current_index_fingerprint": current,
                },
            )
        # These are the scope/coverage fields attached by the deep service's
        # actual full guard, not the preview's weaker freshness declaration.
        # Direct affected_tests pages use this same checked result metadata.
        freshness = result.get("data") or {}
        # Deep always verified the whole workspace. Preserve that stronger
        # contract even when its originating preview only checked input paths.
        state['strict_freshness'] = True
        cached = {
            "data": copy.deepcopy(result.get("data") or {}),
            "provenance": copy.deepcopy(result.get("provenance") or []),
            "provenance_meta": copy.deepcopy(result.get("provenance_meta")),
            "strict_freshness": True,
        }
        engine.put_continuation(root_key, cached)
    state = {**state, 'root_digest': root_key, 'strict_freshness': True}
    page = _affected_tests_page(engine, cached, state, freshness, bounded_page_size)
    if page.get('data') is not None:
        page['data']['total_latency_ms'] = round((time.monotonic() - started) * 1000, 3)
    return page


def _candidate_page_fields(source_data, page_tests):
    """Keep candidate membership and every available witness on the same page."""
    selected = set(page_tests)
    fields = {'tests': list(page_tests)}
    for field in ('direct_tests', 'path_tests', 'regression_tests'):
        members = set(source_data.get(field, ()))
        fields[field] = [path for path in page_tests if path in members]
    evidence = source_data.get('test_selection_evidence')
    if isinstance(evidence, dict):
        fields['test_selection_evidence'] = {
            path: rows for path, rows in evidence.items() if path in selected}
    fields['tests_without_returned_evidence'] = [
        path for path in page_tests if not fields.get('test_selection_evidence', {}).get(path)]
    runtime = source_data.get('runtime_dependencies')
    if isinstance(runtime, dict):
        fields['runtime_dependencies'] = {
            **runtime, 'candidates': [row for row in runtime.get('candidates', ())
                                     if row.get('test_path') in selected]}
    return fields


def _affected_tests_page(
    engine: Engine, cached: dict[str, Any], state: dict[str, Any],
    freshness: dict[str, Any], bounded_page_size: int, *, include_diagnostics: bool = False,
) -> dict[str, Any]:
    """Project tests and their own witnesses together, without repeating the walk."""
    root_key = str(state['root_digest'])
    page_offset = int(state.get('page_offset', 0) or 0)
    max_nodes = int(state['max_nodes'])
    budget_seconds = float(state['budget_seconds'])
    source_data = cached.get("data") if isinstance(cached, dict) else None
    if not isinstance(source_data, dict):
        return fail("CONTINUATION_EXPIRED", "affected-tests continuation has no cached result")

    # The evidence map is already ranked by direct/path proof strength.
    # Keep that order across every page; append unproven candidates last.
    selected = list(source_data.get('tests') or [])
    selected_set = set(selected)
    all_tests = list(dict.fromkeys(
        [path for path in source_data.get('test_selection_evidence', {}) if path in selected_set] + selected
    ))
    page_tests = all_tests[page_offset:page_offset + bounded_page_size]
    # A count cap alone does not bound long paths or rich runtime witnesses.
    # Page the cached result by bytes too, never discard a candidate's evidence.
    # One oversized candidate is returned intact, explicitly flagged, so the
    # cursor always advances instead of yielding an empty infinite page.
    candidate_fields = _candidate_page_fields(source_data, [])
    candidate_bytes = len(json.dumps(candidate_fields, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))
    for count in range(1, len(page_tests) + 1):
        proposed = _candidate_page_fields(source_data, page_tests[:count])
        proposed_bytes = len(json.dumps(proposed, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))
        if count > 1 and proposed_bytes > DEEP_PAGE_CANDIDATE_BYTES:
            page_tests = page_tests[:count - 1]
            break
        candidate_fields, candidate_bytes = proposed, proposed_bytes
    # Do not copy the complete deep response into every page.  Large projects
    # can have thousands of candidate tests and diagnostic rows; repeating the
    # invariant arrays defeats the purpose of continuation paging.
    stable_fields = (
        "changed_symbols", "changed_paths", "requested_symbols", "anchor_strategy",
        "initial_anchor_count", "max_nodes", "budget_seconds",
        "traversal_budget_seconds", "anchor_preparation_truncated", "warnings",
        "ambiguous_endpoints", "unresolved_endpoints", "navigation_ambiguities",
        "excluded_relationship_counts", "excluded_test_evidence_counts",
        "test_selection_evidence_total", "test_selection_evidence_truncated",
        "traversed_relationships_total", "traversed_relationships_truncated",
        "candidates_total", "candidates_truncated", "resolution_budget_exceeded",
        "deadline_exceeded", "truncated", "truncation", "counts", "exhaustive",
        "coverage_complete", "query_mode", "latency_ms", "operation_latency_ms",
        "total_latency_ms", "model_payload",
    )
    data = {
        key: copy.deepcopy(source_data[key])
        for key in (source_data if include_diagnostics else stable_fields)
        if key in source_data
    }
    data["coverage_complete"] = bool(
        source_data.get("coverage_complete", freshness.get("coverage_complete", False))
    )
    data["strict_freshness"] = bool(state.get("strict_freshness", False))
    data["freshness_scope"] = freshness.get(
        "freshness_scope",
        "workspace" if data["strict_freshness"] else "requested_paths",
    )
    data["workspace_changes_unverified"] = bool(
        freshness.get("workspace_changes_unverified", False)
    )
    for field in ("tests", "direct_tests", "path_tests", "regression_tests"):
        values = list(source_data.get(field) or [])
        data[f"{field}_total"] = len(values)
    data.update(copy.deepcopy(candidate_fields))
    next_offset = page_offset + len(page_tests)
    has_more = next_offset < len(all_tests)
    next_token = None
    if has_more:
        next_state = {
            "protocol": STREAM_PROTOCOL,
            "index_fingerprint": state["index_fingerprint"],
            "changed_symbols": list(state["changed_symbols"]),
            "changed_paths": list(state["changed_paths"]),
            # Preserve the caller's freshness contract across every page.
            # Dropping this flag would silently downgrade a strict preview to
            # requested-path freshness on the next continuation call.
            "strict_freshness": bool(state.get("strict_freshness", False)),
            "max_nodes": max_nodes,
            "budget_seconds": float(budget_seconds),
            "root_digest": root_key,
            "page_offset": next_offset,
            "page_size": bounded_page_size,
            "token_version": 1,
        }
        next_token = engine.issue_continuation_token(next_state)
    data["has_more"] = has_more
    data["continuation_token"] = next_token
    data["stream_phase"] = "deep-page"
    data["stream_page"] = {
        "offset": page_offset,
        "page_size": bounded_page_size,
        "returned_tests": len(page_tests),
        "candidate_bytes": candidate_bytes,
        "candidate_byte_budget": DEEP_PAGE_CANDIDATE_BYTES,
        "candidate_byte_budget_exceeded": candidate_bytes > DEEP_PAGE_CANDIDATE_BYTES,
        "total_tests": len(all_tests),
        "has_more": has_more,
    }
    data["model_summary"] = affected_tests_summary(data, max_items=8)
    data['model_payload'] = {
        **data.get('model_payload', {}),
        'evidence_test_sample': len(data.get('test_selection_evidence', {})),
        'note': 'This page contains its own witnesses. Follow continuation_token for remaining bounded candidates; pagination does not make traversal exhaustive.',
    }
    data['query_total_latency_ms'] = source_data.get('total_latency_ms')
    # Cached provenance belongs to the full result and can omit later tests.
    # Rebuild it from this page, giving its test witnesses first priority.
    provenance, meta = provenance_bundle({
        'test_selection_evidence': data.get('test_selection_evidence', {}),
        'runtime_dependencies': data.get('runtime_dependencies'),
        'page': data,
    })
    provenance.append({'source': 'code_index', 'index_fingerprint': state['index_fingerprint']})
    return ok(
        data,
        provenance,
        provenance_meta=meta,
    )


def verify_change_intent(
    engine: Engine,
    symbol: str,
    intent: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Supply bounded navigation for an intended change, never certify feasibility."""
    normalized_symbol = _bounded_text(symbol, name="symbol")
    normalized_intent = _bounded_text(intent, name="intent", maximum=50)
    checks = {
        "add_parameter": "Inspect parameter position, defaults and existing positional/keyword callers.",
        "remove_parameter": "Inspect callers supplying the removed parameter and forwarded arguments.",
        "rename_symbol": "Inspect callers, imports and exports using the old spelling.",
        "change_return_type": "Inspect consumers of the return value, serialization and public type declarations.",
    }
    if normalized_intent not in checks:
        raise ValueError("intent must be one of " + ", ".join(sorted(checks)))
    if details is not None and not isinstance(details, dict):
        raise ValueError("details must be a dictionary or null")
    if details is not None and len(json.dumps(details, allow_nan=False)) > 4000:
        raise ValueError("details must be bounded JSON")

    def run() -> dict[str, Any]:
        definitions = engine.index.find_exact_symbols(normalized_symbol, limit=100)
        identities = canonical_symbol_candidates(definitions)
        unique = len(identities) == 1 and len(definitions) < 100
        result = {
            "symbol": normalized_symbol, "intent": normalized_intent,
            "feasible": None, "compatibility_risk": "unknown", "exhaustive": False,
            "resolution": "unique" if unique else "multi" if definitions else "none",
            "definitions": definitions[:8], "must_sync_files": [],
            "files_to_inspect": [], "should_verify_tests": [],
            "risks": [], "reference_count": 0, "test_relationship_count": 0,
            "recommended_check": checks[normalized_intent],
            "caveats": [
                "Static navigation cannot establish feasibility, compatibility or required edits.",
                "Caller-supplied details, including a default value, are not verified source facts.",
                "No candidates is not evidence of no impact; verify behavior after editing.",
            ],
        }
        if not unique:
            result["reason"] = "ambiguous_symbol" if definitions else "symbol_not_found"
            return result
        raw = engine.index.find_relationships(normalized_symbol, limit=200, direction="incoming")
        incoming = [row for row in raw if row.get("edge_type") != "DEFINES"]
        rows = _decorate_relationships(engine, incoming)
        for row in rows:
            if row.get("dst_symbol") != normalized_symbol:
                row.pop("claim_id", None)
                row["resolution"] = "none"
                row["dst_resolution"] = "query_target_unverified"
        claims, unresolved, counts = _relationship_projection(rows, maximum=32)
        result["references_truncated"] = len(raw) >= 200 or len(claims) < len(incoming)
        result["reference_count"] = len(incoming)
        result["test_relationship_count"] = sum(row.get("edge_type") == "TESTS" for row in claims)
        result["unresolved_candidates"] = [_compact_relation_row(row) for row in unresolved[:8]]
        result["excluded_relationship_counts"] = counts
        for row in claims:
            witness = _compact_relation_row(row)
            result["files_to_inspect"].append(witness)
            if row.get("edge_type") == "TESTS" and is_test_path(str(row.get("file_path", ""))):
                result["should_verify_tests"].append(witness)
        return result

    return guarded_code_intel(engine, run)


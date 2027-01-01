"""Bounded, request-local line evidence independent of the AST candidate budget."""

import time
from collections import Counter, defaultdict
from itertools import zip_longest

from myagent.errors import PolicyError

from .envelope import fail, ok, provenance_bundle
from .guards import StaleIndexError


class SearchHits:
    def __init__(self):
        self.by_term = defaultdict(list)
        self.counts = Counter()
        self.versions = {}
        self.searched = defaultdict(set)
        self.incomplete = False

    def register(self, terms):
        for term in terms:
            if term:
                self.counts.setdefault(term.casefold(), 0)

    def observe(self, path, text, digest, terms, deadline):
        if self.versions.setdefault(path, digest) != digest:
            raise StaleIndexError("File changed between search passes", {"path": path})
        terms = tuple(
            dict.fromkeys(t.casefold() for t in terms if t and t.casefold() not in self.searched[path])
        )
        if not terms:
            return
        self.register(terms)
        self.searched[path].update(terms)
        folded_text = text.casefold()
        terms = [term for term in terms if term in folded_text]
        if not terms:
            return
        for i, line in enumerate(text.replace("\r\n", "\n").replace("\r", "\n").split("\n"), 1):
            if i % 128 == 1 and time.monotonic() >= deadline:
                self.incomplete = True
                break
            folded = line.casefold()
            for term in terms:
                pos = folded.find(term)
                if pos < 0:
                    continue
                self.counts[term] += 1
                if len(self.by_term[term]) < 256:
                    left = max(0, pos - 60)
                    self.by_term[term].append((path, i, line[left : left + 180].strip()))

    def attach(self, engine, data, requirement, max_chars):
        if not self.counts and not self.incomplete:
            return
        rows = {}
        terms = list(self.by_term)
        for batch in zip_longest(*self.by_term.values()):
            for term, hit in zip(terms, batch, strict=True):
                if hit is None:
                    continue
                path, line, text = hit
                if (path, line) not in rows and len(rows) >= 4096:
                    self.incomplete = True
                    continue
                row = rows.setdefault(
                    (path, line), {"file_path": path, "line": line, "text": text, "terms": []}
                )
                row["terms"].append(term)
        retained = Counter(term for row in rows.values() for term in row["terms"])
        groups = {term: {"observed": n, "retained": retained[term]} for term, n in self.counts.items()}
        truncated = self.incomplete or any(v["observed"] > v["retained"] for v in groups.values())
        state = {
            "requirement": requirement,
            "rows": list(rows.values()),
            "hashes": {path: self.versions[path] for path, _ in rows},
            "offset": 0,
            "truncated": truncated,
            "groups": groups,
        }
        data["discovery"] = page(engine, state, limit=min(8, max(1, max_chars // 600)))


def page(engine, state, limit=32):
    start = state["offset"]
    rows = state["rows"][start : start + limit]
    end = start + len(rows)
    hashes = {r["file_path"]: state["hashes"][r["file_path"]] for r in rows}
    for path, digest in hashes.items():
        if engine.workspace.hash_file(path, allow_missing=True) != digest:
            raise StaleIndexError("Search result changed", {"path": path})
    result = {
        "kind": "literal_lines",
        "identity_verified": False,
        "groups": state["groups"],
        "offset": start,
        "retained_lines": len(state["rows"]),
        "returned": len(rows),
        "remaining": len(state["rows"]) - end,
        "retention_limited": state["truncated"],
        "has_more": False,
        "hits": rows,
        "file_hashes": hashes,
    }
    if result["remaining"] and hasattr(engine, "issue_continuation_token"):
        # Store the snapshot once. Only the offset changes between pages.
        key = state.get("snapshot") or engine.issue_continuation_token(state, prefix="lines1.")
        token = f"{key}:{end}"
        result.update(
            has_more=True,
            next={
                "tool": "investigate_change_packet",
                "arguments": {"requirement": state["requirement"], "cursor": token},
            },
        )
    return result


def next_hits(engine, requirement, cursor):
    key, _, offset = cursor.partition(":")
    state = engine.get_continuation_token(key) if key.startswith("lines1.") else None
    if (
        not state
        or state["requirement"] != requirement
        or not offset.isdecimal()
        or len(offset) > 5
        or not 0 < int(offset) < len(state["rows"])
    ):
        return fail("INVALID_ARGUMENT", "Use the exact next.arguments of the same investigation.")
    state.update(snapshot=key, offset=int(offset))
    try:
        data = page(engine, state)
    except (StaleIndexError, OSError, PolicyError):
        return fail("SOURCE_CHANGED", "Search evidence changed. Restart investigation.")
    sources, meta = provenance_bundle(data["hits"])
    return ok({"query_mode": "literal_page", "discovery": data}, sources, provenance_meta=meta)

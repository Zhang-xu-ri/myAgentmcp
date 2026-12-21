"""Bounded source reads with shared citations, without an agent loop."""
from __future__ import annotations

import time
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator
from myagent.errors import PolicyError

from . import services
from .envelope import fail, ok, provenance_bundle
from .response_view import answer_context


class SourceRead(BaseModel):
    model_config = ConfigDict(extra='forbid')

    path: Annotated[str, Field(strict=True, min_length=1, max_length=500)]
    symbol: Annotated[str, Field(strict=True, min_length=1, max_length=500)] | None = None
    line: Annotated[int, Field(strict=True, ge=1)] = 1
    max_chars: Annotated[int, Field(strict=True, ge=500, le=4000)] = 2000
    max_related: Annotated[int, Field(strict=True, ge=0, le=4)] = 0
    include_tests: Annotated[bool, Field(strict=True)] = False
    mode: Literal['auto', 'indexed', 'source', 'range'] = 'auto'
    budget_seconds: Annotated[float, Field(strict=True, ge=0.1, le=5, allow_inf_nan=False)] = 1.0
    expected_source_sha256: Annotated[str, Field(strict=True, pattern=r'^[a-f0-9]{64}$')] | None = None

    @model_validator(mode='after')
    def readable_selection(self):
        if not self.path.strip():
            raise ValueError('path must contain non-whitespace text')
        if self.mode == 'range' and self.symbol is not None:
            raise ValueError('range mode reads consecutive lines; omit symbol')
        return self


SourceReads = Annotated[list[SourceRead], Field(min_length=1, max_length=6)]
_READS = TypeAdapter(SourceReads)
_BUDGET = TypeAdapter(Annotated[float, Field(strict=True, ge=0.1, le=5, allow_inf_nan=False)])
_CHARS = TypeAdapter(Annotated[int, Field(strict=True, ge=500, le=12000)])


def read_context_batch(engine, queries, budget_seconds=4.0, max_source_chars=12000):
    """Return individually interpreted excerpts; recheck all versions at return.

    The shared time budget is cooperative. A single read may overrun it, but
    another read never starts with less than its 100 ms minimum remaining.
    """
    queries = _READS.validate_python(queries)
    budget_seconds = _BUDGET.validate_python(budget_seconds)
    max_source_chars = _CHARS.validate_python(max_source_chars)
    started = time.monotonic()
    deadline = started + budget_seconds
    sources, versions, results, formats = {}, {}, [], []
    source_chars = 0

    for index, query in enumerate(queries):
        requested = query.model_dump(exclude_none=True)
        remaining = deadline - time.monotonic()
        chars_left = max_source_chars - source_chars
        if remaining < 0.1 or chars_left < 500:
            reason = 'time_budget' if remaining < 0.1 else 'source_text_budget'
            results.append({'index': index, 'query': requested,
                            'error': {'code': 'BATCH_BUDGET_EXHAUSTED', 'reason': reason},
                            'retry_query': requested})
            continue
        try:
            response = services.code_context(
                engine, query.path, line=query.line, symbol=query.symbol,
                max_chars=min(query.max_chars, chars_left), max_related=query.max_related,
                budget_seconds=min(query.budget_seconds, remaining), mode=query.mode,
                expected_source_sha256=query.expected_source_sha256, include_tests=query.include_tests)
        except (ValueError, TypeError, KeyError, PolicyError) as exc:
            response = fail('INVALID_ARGUMENT', str(exc))
        except OSError as exc:
            response = fail('SOURCE_READ_ERROR', str(exc))
        if response.get('error'):
            if response['error']['code'] == 'SOURCE_CHANGED':
                return fail('SOURCE_CHANGED', 'Source changed while assembling the batch; restart the reads.',
                            details={'query_index': index, 'cause': response['error']})
            results.append({'index': index, 'query': requested, 'error': response['error']})
            continue
        response = answer_context(response, engine.workspace)
        data = response['data']
        local_sources = data.get('sources', {})
        # A source ID includes file/hash/range. Two IDs for the same file with
        # different hashes must never be delivered together as current facts.
        for label, source in local_sources.items():
            path, digest = source['file_path'], source['file_hash']
            if path in versions and versions[path] != digest:
                return fail('SOURCE_CHANGED', 'A file changed between batch reads; restart the batch.',
                            details={'path': path, 'query_index': index})
            versions[path] = digest
            if label not in sources:
                sources[label] = source
                source_chars += len(source.get('text', ''))
            elif sources[label] != source:
                # Identical file-version excerpts can carry different read
                # roles. Keep each interpretation instead of overwriting one.
                contexts = sources[label].setdefault('batch_contexts', [])
                context = {k: v for k, v in source.items() if k not in {
                    'text', 'file_path', 'file_hash', 'line', 'end_line', 'citation', 'file_citation'}}
                if context not in contexts:
                    contexts.append(context)
        citation_format = data.get('citation_format', '')
        if citation_format and citation_format not in formats:
            formats.append(citation_format)
        results.append({'index': index, 'query': requested, 'source_ids': list(local_sources),
                        'data': {key: value for key, value in data.items()
                                 if key not in {'sources', 'citation_format', 'source_text_format'}}})

    # Each read checks its own witnesses; an earlier file can still change
    # while a later read runs. Do not register mixed/stale citations at return.
    with engine.source_lock:
        for path, expected in versions.items():
            try:
                actual = engine.workspace.hash_file(path, allow_missing=True)
            except (OSError, PolicyError):
                actual = None
            if actual != expected:
                return fail('SOURCE_CHANGED', 'A batch source changed before return; restart the batch.',
                            details={'path': path})
    provenance, metadata = provenance_bundle({'sources': sources})
    elapsed = time.monotonic() - started
    return ok({'results': results, 'sources': sources, 'count': len(results),
               'completed': sum('data' in row for row in results),
               'source_text_format': 'numbered-lines', 'citation_format': ' '.join(formats),
               'source_chars_returned': source_chars, 'max_source_chars': max_source_chars,
               'elapsed_ms': round(elapsed * 1000, 3), 'budget_seconds': budget_seconds,
               'deadline_exceeded': elapsed >= budget_seconds,
               'scope': 'Bounded excerpts, not an atomic repository snapshot or exhaustive coverage. '
                        'Read each result data for coverage, navigation limits and next continuations; '
                        'shared excerpts may have multiple batch_contexts. Unread queries carry retry_query.'},
              provenance, provenance_meta=metadata)

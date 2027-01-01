from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from myagent.errors import PolicyError


class StaleIndexError(RuntimeError):
    def __init__(self, message: str, details: dict[str, Any]) -> None:
        super().__init__(message)
        self.details = details


def _mismatch_sample(mismatches: dict[str, list]) -> dict[str, Any]:
    return {
        'workspace_source_mismatches': {key: values[:5] for key, values in mismatches.items()},
        'workspace_source_mismatch_counts': {key: len(values) for key, values in mismatches.items()},
        'workspace_source_mismatches_truncated': any(len(values) > 5 for values in mismatches.values()),
    }


@dataclass
class FreshnessGuard:
    """Fail closed when the graph no longer describes the workspace bytes."""

    index: Any
    build_status: Callable[[], dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        self.baseline_fingerprint = str(self.index.index_fingerprint())

    def check(
        self,
        *,
        allow_partial: bool = False,
        allow_oversize: bool = False,
        paths: list[str] | tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        build = self.build_status() if self.build_status else None
        if build and build['state'] not in ('idle', 'complete', 'partial'):
            running = build['state'] == 'running'
            raise StaleIndexError(
                'initial index is not ready; source-mode tools remain available',
                {'reason': 'INDEX_NOT_READY', 'index_build': build,
                 'retry_without_refresh': running,
                 'next': ('Read myagent://index/status; use code_context meanwhile.' if running else
                          'Run myagent-mcp index --workspace <repo> --resume, then restart this server.'),
                 **({'retry_after_seconds': 2} if running else {})},
            )
        derivation = self.index.index_derivation_status()
        if not derivation['compatible']:
            raise StaleIndexError(
                'index derivation version is outdated; rebuild before using this engine',
                {'index_derivation': derivation},
            )
        current = str(self.index.index_fingerprint())
        coverage = self.index.index_coverage()
        size_only = (
            allow_oversize and paths is None and not coverage.get('complete')
            and coverage.get('status') == 'incomplete' and coverage.get('skipped_file_count', 0) > 0
            and coverage.get('deferred_file_count', 0) in (0, coverage['skipped_file_count'])
            and not any(coverage.get(k) for k in ('budget_exhausted',
                'priority_paths_missing', 'priority_paths_deferred'))
        )
        if coverage.get('status') in ('not_run', 'building') or (not coverage.get('complete') and not (allow_partial or size_only)):
            raise StaleIndexError(
                'index is not ready; use source/patch tools or build the index before indexed queries',
                {'reason': 'INDEX_NOT_READY', 'index_coverage': coverage, 'index_fingerprint': current,
                 'available_without_index': ['source_question', 'find_symbols', 'find_references',
                                             'investigate_change_packet', 'code_context', 'review_patch_contract',
                                             'verification_status', 'status', 'context', 'task_report', 'memory', 'learn'],
                 'retry_without_refresh': False},
            )
        scoped = paths is not None
        mismatches = self.index.workspace_source_mismatches(paths=paths)
        changed = {key: value for key, value in mismatches.items() if value}
        if size_only:
            missing = mismatches.get('added', [])
            try:
                ceiling = self.index.max_file_bytes
                workspace = self.index.workspace
                verified = (len(missing) == coverage['skipped_file_count']
                            and all(workspace.require_readable(p)[1].stat().st_size > ceiling for p in missing))
            except (OSError, ValueError, RuntimeError, PolicyError):
                verified = False
            if not verified or set(changed) != {'added'}:
                raise StaleIndexError('The missing files are not solely current oversized exclusions',
                                      _mismatch_sample(mismatches))
        # A partial index necessarily reports deferred files as ``added``
        # because those files are absent from the graph. Preview callers may
        # proceed with an explicit unverified-path warning; changed, removed,
        # or unreadable indexed files still fail closed.
        partial_added_only = (
            (allow_partial or size_only)
            and not bool(coverage.get("complete"))
            and not any(mismatches.get(key) for key in ("removed", "changed", "unreadable"))
        )
        if changed and not partial_added_only:
            raise StaleIndexError(
                "indexed source does not match the current workspace; rebuild the index",
                {
                    "index_fingerprint": current,
                    "baseline_fingerprint": self.baseline_fingerprint,
                    **_mismatch_sample(mismatches),
                },
            )
        if current != self.baseline_fingerprint:
            raise StaleIndexError(
                "index changed while this MCP server was running; restart or rebuild it",
                {
                    "index_fingerprint": current,
                    "baseline_fingerprint": self.baseline_fingerprint,
                },
            )
        return {
            **({'excluded_oversize': {'count': len(missing), 'sample': missing[:5],
                 'max_file_bytes': ceiling}} if size_only else {}),
            "index_fingerprint": current,
            "index_coverage": coverage,
            "workspace_source_mismatches": mismatches,
            "preview_only": not bool(coverage.get("complete")),
            "coverage_complete": bool(coverage.get("complete")),
            "freshness_scope": (
                "requested_paths" if paths else "none"
            ) if scoped else "workspace",
            "workspace_changes_unverified": scoped,
        }

"""Bounded source-mode adapter for the existing project alias resolver."""
from __future__ import annotations

import posixpath
import time

from myagent.errors import PolicyError
from myagent.javascript_paths import JavaScriptPathAliases, _inside, _jsonc

_CONFIG_NAMES = ('tsconfig.json', 'jsconfig.json', 'vite.config.ts', 'vite.config.js',
                 'vite.config.mts', 'vite.config.mjs', 'vite.config.cts', 'vite.config.cjs')
_MAX_CONFIGS = 8
_MAX_CONFIG_BYTES = 32_000


class _SourceAliases(JavaScriptPathAliases):
    """Probe only filenames named by a mapping; do not enumerate the repository."""
    def _file(self, path):
        selected = super()._file(path)
        # An unfinished probe set cannot establish that a target is unique.
        return '' if time.monotonic() >= self._source_deadline else selected

    def _is_available(self, path):
        if path not in self._source_available:
            if time.monotonic() >= self._source_deadline:
                return False
            try:
                normalized, absolute = self._workspace.require_readable(path)
                found = normalized == path and absolute.is_file() and absolute.stat().st_size <= 256_000
            except (OSError, ValueError, PolicyError):
                found = False
            self._source_available[path] = found
        return self._source_available[path]


def source_aliases(packet, path, deadline, *, scan=None):
    """Use nearest ancestor configs and their local extends, with fixed budgets."""
    if path in packet.alias_resolvers:
        return packet.alias_resolvers[path]
    packet.alias_resolvers[path] = None
    directories = []
    directory = posixpath.dirname(path)
    while True:
        directories.append(directory)
        if not directory:
            break
        if len(directories) >= 16:
            return None
        directory = posixpath.dirname(directory)
    pending = [posixpath.join(directory, name) for directory in directories for name in _CONFIG_NAMES]
    seen, configs = set(), []
    while pending:
        if time.monotonic() >= deadline:
            return None
        candidate = pending.pop(0)
        if candidate in seen:
            continue
        seen.add(candidate)
        try:
            _, absolute = packet.workspace.require_readable(candidate)
            if not absolute.is_file():
                continue
            size = absolute.stat().st_size
            if len(configs) >= _MAX_CONFIGS or size > _MAX_CONFIG_BYTES:
                return None
            if scan is not None and candidate not in packet.files:
                if len(packet.files) >= 400 or scan['bytes'] + size > 6_000_000:
                    scan['stopped_reason'] = 'source_budget'
                    return None
                scan['bytes'] += size
            packet.read(candidate)
        except (OSError, ValueError, PolicyError):
            continue
        configs.append(candidate)
        if candidate.endswith('.json'):
            try:
                payload = _jsonc(packet.texts[candidate])
            except (ValueError, TypeError, RecursionError):
                continue  # The existing resolver rejects the invalid scope.
            parent = payload.get('extends') if isinstance(payload, dict) else None
            if isinstance(parent, str) and parent.startswith('.'):
                target = _inside(posixpath.dirname(candidate), parent)
                if target:
                    pending.append(target if target.endswith('.json') else target + '.json')
    if not configs or time.monotonic() >= deadline:
        return None
    resolver = _SourceAliases(packet.workspace, configs, _MAX_CONFIG_BYTES)
    resolver._source_available = {}
    resolver._source_deadline = deadline
    # Constructor snapshots are independent reads. Do not mix changed configs
    # with the packet's source witnesses.
    for config, (_, digest) in resolver.sources.items():
        packet.read(config, digest)
    packet.alias_resolvers[path] = resolver
    return resolver


def alias_evidence(packet, path, resolver):
    configs = []
    for config in sorted(resolver.used.get(path, ())):
        digest, _ = packet.read(config, resolver.sources[config][1])
        packet.alias_configurations.add(config)
        configs.append({'file_path':config, 'line':1, 'file_hash':digest})
    return {'status':'used' if configs else 'no_resolved_alias', 'configurations':configs,
            'scope':'Bounded ancestor configuration and local extends; source navigation only. '
                    'Compiler project selection and runtime module identity are not verified.'}


def add_alias_witnesses(packet):
    remaining = min(2400, packet.remaining // 2)
    for path in sorted(packet.alias_configurations):
        digest, lines = packet.files[path]
        before = packet.remaining
        claim = packet.add(path, 1, len(lines), role='path_alias_config', max_chars=remaining,
                           expected_hash=digest)
        remaining -= before - packet.remaining
        if claim:
            row = next(row for row in packet.snippets if row['claim_id'] == claim)
            row['navigation_only'] = True
            if row['range_truncated']:
                row['next'] = {'tool':'code_context', 'path':path, 'line':row['end_line']+1,
                               'mode':'range', 'max_related':0, 'expected_source_sha256':digest}

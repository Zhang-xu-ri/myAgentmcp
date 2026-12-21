"""Bounded same-name implementation navigation for placeholder completion."""
from __future__ import annotations

import os
from pathlib import Path
import re
import stat
import time

from myagent.code_index import CodeIndex
from myagent.errors import PolicyError
from .code_context import SourcePacket, _analyze_packet_file, _select_target, _verified_span
from .guards import StaleIndexError
from .source_flow import source_flow


def enrich_completion_context(engine, envelope, *, max_chars, max_related, deadline):
    """Share bounded completion discovery between ordinary tool calls and prompts."""
    if envelope.get('error') or not max_related:
        return envelope
    data = envelope['data']
    site = data.get('syntax_flow', {}).get('completion_site')
    if not site:
        return envelope
    from .envelope import fail, ok, provenance_bundle
    used = sum(len(row.get('text', '')) + 1 for row in data.get('snippets', []))
    allowance = max(0, min(4000, max_chars-used))
    remaining_seconds = max(0.0, min(0.75, deadline-time.monotonic()))
    projected = {**data, 'completion_site': site, 'snippets':list(data['snippets'])}
    try:
        if allowance and remaining_seconds and data['path'].endswith('.py'):
            from .response_view import add_python_module_context
            add_python_module_context(engine.workspace, projected, allowance)
            used = sum(len(row.get('text', '')) + 1 for row in projected['snippets'])
            allowance = max(0, min(4000, max_chars-used))
            remaining_seconds = max(0.0, min(remaining_seconds, deadline-time.monotonic()))
        report = preload_completion_examples(engine, projected, max_chars=allowance,
            budget_seconds=remaining_seconds, max_candidates=min(2, max_related))
    except StaleIndexError as exc:
        return fail('SOURCE_CHANGED', str(exc), details=exc.details)
    report['shared_context_budget'] = True
    report['search_performed'] = report['files_read'] > 0
    if allowance == 0 or remaining_seconds == 0:
        report['search_truncated'] = True
        report['stopped_reason'] = 'shared_text_budget' if allowance == 0 else 'shared_time_budget'
    result = {**data, 'snippets': projected['snippets'], 'implementation_examples': report}
    if 'omitted' in projected:
        result['omitted'] = projected['omitted']
    result['source_chars_returned'] = used + report.get('source_chars', 0)
    result['budget_exceeded'] = bool(data.get('budget_exceeded')) or time.monotonic() >= deadline
    provenance, meta = provenance_bundle(result)
    return ok(result, provenance, provenance_meta=meta)


def _paths(workspace, target_path, deadline, report):
    ignored = {name.casefold() for name in CodeIndex.IGNORED_DIRECTORIES}
    paths = []
    directories = 0
    for root, dirs, files in os.walk(workspace.root):
        directories += 1
        if time.monotonic() >= deadline or directories > 160:
            report['search_truncated'] = True
            break
        kept = []
        for name in sorted(dirs):
            relative = (Path(root)/name).relative_to(workspace.root).as_posix()
            if name.startswith('.') or name.casefold() in ignored or workspace.is_protected(relative):
                continue
            try:
                attrs = (Path(root)/name).lstat()
            except OSError:
                continue
            if stat.S_ISLNK(attrs.st_mode) or getattr(attrs, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0):
                continue
            kept.append(name)
        dirs[:] = kept
        for name in sorted(files):
            if time.monotonic() >= deadline or len(paths) >= 2000:
                report['search_truncated'] = True
                return paths
            relative = (Path(root)/name).relative_to(workspace.root).as_posix()
            if (not name.startswith('.') and relative != target_path
                    and Path(name).suffix in CodeIndex.EXTENSIONS and not workspace.is_protected(relative)):
                paths.append(relative)
    return paths


def _peer_mentions(packet, target, declarations):
    """Explicit module.Class spellings in the enclosing Python class, including comments."""
    path = target['file_path']
    if target['kind'] != 'method' or not path.endswith('.py'):
        return {}
    owner = target['qualified_name'].rsplit('.', 1)[0]
    parents = [r for r in declarations if r['kind'] == 'class' and r['qualified_name'] == owner
               and r['start_line'] <= target['start_line'] <= r['end_line'] and _verified_span(r)]
    if len(parents) != 1:
        return {}
    digest, lines = packet.files[path]
    references = {}
    for line in range(parents[0]['start_line'], parents[0]['end_line'] + 1):
        for match in re.finditer(r'\b([a-z_]\w*)\.([A-Z]\w*)\b', lines[line-1]):
            references.setdefault(match.groups(), {'file_path': path, 'line': line, 'file_hash': digest,
                                                   'spelling': match.group()})
            if len(references) >= 32:
                return references
    return references


def preload_completion_examples(engine, data, *, max_chars=4000, max_candidates=2,
                                budget_seconds=0.75, max_files=120, max_bytes=4_000_000):
    """Current repository declarations only; no history, index or expected outputs."""
    started = time.monotonic()
    deadline = started + budget_seconds
    report = {'candidates': [], 'files_read': 0, 'bytes_read': 0, 'search_truncated': False,
              'exhaustive': False, 'executed': False, 'budget_seconds': budget_seconds,
              'max_source_chars': max_chars,
              'scope': 'Same-name declarations in other current files, not proven equivalents. Compare signatures, '
                       'helper contracts and version-specific behavior before reuse; selected tests may omit those differences.'}
    if not data.get('completion_site') or max_chars <= 0 or max_candidates <= 0 or budget_seconds <= 0:
        return report
    path = data['completion_site']['path'] if 'path' in data['completion_site'] else data['path']
    packet = SourcePacket(engine.workspace, max_chars=max_chars)
    declarations, _, analysis = _analyze_packet_file(engine, packet, path, deadline)
    target = _select_target(declarations, 1, data['target_symbol'])
    if not target or not _verified_span(target):
        return report
    language = analysis['language']
    name = target['name']
    owner = target['qualified_name'].split('.')[-2] if target['kind'] == 'method' else None
    mentions = _peer_mentions(packet, target, declarations)
    peer_modules = {module for module, _ in mentions}
    signature = packet.files[path][1][target['start_line']-1].strip()
    peers = []
    paths = _paths(engine.workspace, path, deadline, report)
    paths.sort(key=lambda p: (Path(p).stem.lstrip('_') != Path(path).stem.lstrip('_'), p))
    for candidate in paths:
        if len(report['candidates']) >= max_candidates or packet.remaining <= 0:
            report['search_truncated'] = True
            break
        if time.monotonic() >= deadline or report['files_read'] >= max_files or report['bytes_read'] >= max_bytes:
            report['search_truncated'] = True
            break
        if CodeIndex.EXTENSIONS.get(Path(candidate).suffix) != language:
            continue
        try:
            _, absolute = engine.workspace.require_readable(candidate)
            size = absolute.stat().st_size
            if size > 256_000 or size > max_bytes-report['bytes_read']:
                report['search_truncated'] = True
                continue
            packet.read(candidate)
        except (OSError, PolicyError, ValueError):
            continue
        report['files_read'] += 1
        report['bytes_read'] += len(packet.texts[candidate].encode('utf8'))
        if name not in packet.texts[candidate]:
            continue
        if (owner and language == 'python' and owner not in packet.texts[candidate]
                and Path(candidate).stem not in peer_modules):
            continue
        rows, _, _ = _analyze_packet_file(engine, packet, candidate, deadline)
        matches = []
        for row in rows:
            if row['name'] != name or row['kind'] != target['kind'] or not _verified_span(row):
                continue
            if owner is None or row['qualified_name'].split('.')[-2] == owner:
                matches.append(row)
            elif (mentions and Path(candidate).parent == Path(path).parent and signature.endswith(':')
                  and signature == packet.files[candidate][1][row['start_line']-1].strip()):
                mention = mentions.get((Path(candidate).stem, row['qualified_name'].split('.')[-2]))
                if mention:
                    peers.append((row, mention))
        for row in matches:
            if time.monotonic() >= deadline or len(report['candidates']) >= max_candidates:
                report['search_truncated'] = True
                break
            _append_example(engine, packet, report, row, deadline)
    if not report['candidates'] and len(peers) == 1 and time.monotonic() < deadline:
        row, mention = peers[0]
        _append_example(engine, packet, report, row, deadline, mention)
    # Recheck all returned witnesses, not every unrelated search input.
    existing = data.get('snippets', [])
    for witness, digest in {(s['file_path'], s['file_hash']) for s in existing + packet.snippets}:
        if engine.workspace.hash_file(witness, allow_missing=True) != digest:
            raise StaleIndexError('source changed during completion example search', {'path': witness})
    used = {s['claim_id'] for s in existing}
    for snippet in packet.snippets:
        old = snippet['claim_id']
        index = len(used)+1
        while f'S{index}' in used:
            index += 1
        snippet['claim_id'] = f'S{index}'
        used.add(snippet['claim_id'])
        for candidate in report['candidates']:
            if candidate['snippet_id'] == old and candidate['file_path'] == snippet['file_path']:
                candidate['snippet_id'] = snippet['claim_id']
    data['snippets'] = existing + packet.snippets
    report.update(source_chars=max_chars-packet.remaining, latency_ms=round((time.monotonic()-started)*1000, 1),
                  budget_exceeded=time.monotonic() >= deadline)
    data['implementation_examples'] = report
    return report


def _append_example(engine, packet, report, row, deadline, mention=None):
    path, digest = row['file_path'], packet.files[row['file_path']][0]
    flow = source_flow(packet.texts[path], path, digest, row, focus=row['start_line'], deadline=deadline,
                       max_chars=500, tree_sitter=engine.index.tree_sitter)
    if flow.get('completion_site') or time.monotonic() >= deadline:
        return
    ref = packet.add(path, row['start_line'], row['end_line'], expected_hash=digest,
                     role='referenced_peer_method' if mention else 'same_name_implementation_candidate',
                     metadata={'symbol': row['qualified_name'], 'navigation_only': True,
                               'identity_unverified': True, 'body_extent_verified': True})
    if not ref:
        return
    snippet = next(s for s in packet.snippets if s['claim_id'] == ref)
    example = {'file_path': path, 'symbol': row['qualified_name'], 'line': row['start_line'],
               'end_line': row['end_line'], 'file_hash': digest, 'body_complete': not snippet['range_truncated'],
               'snippet_id': ref, 'next': {'tool': 'code_context', 'path': path, 'symbol': row['qualified_name'],
                                          'mode': 'source', 'expected_source_sha256': digest}}
    if mention:
        example.update(owner_mention=mention, scope='Different class; matching header and textual reference only.')
    report['candidates'].append(example)

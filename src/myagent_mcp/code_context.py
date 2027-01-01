"""Bounded current source packets, reusing the existing language analyzers."""
from __future__ import annotations

import hashlib
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from myagent.errors import PolicyError
from myagent.path_classification import is_test_path
from myagent.symbol_identity import canonical_symbol_candidates
from myagent.workspace import decode_text

from .guards import StaleIndexError

MAX_FILE_BYTES = 2_000_000
MAX_PARSE_BYTES = 256_000


def _verified_span(declaration: dict) -> bool:
    # These existing analyzers reject syntax-error trees and record node ends.
    # Regex anchors intentionally remain unverified, even with an end line.
    provenance = str(declaration.get('provenance', ''))
    return (declaration.get('source_extent') in {'rust-function-item', 'go-function-declaration', 'go-type-declaration'} or provenance.startswith('python-ast') or provenance in {
        'javascript-tree-sitter', 'typescript-tree-sitter', 'typescript-local-declaration',
        'javascript-module-const-source',
        'vue-tree-sitter:javascript', 'vue-tree-sitter:typescript',
    })


class SourcePacket:
    def __init__(self, workspace, *, max_chars: int):
        self.workspace = workspace
        self.remaining = max_chars
        self.files: dict[str, tuple[str, list[str]]] = {}
        self.texts: dict[str, str] = {}
        self.snippets: list[dict] = []
        self.omitted: list[dict] = []
        self.resolve_path_aliases = False
        self.declarations_only = False
        self.alias_resolvers = {}
        self.alias_configurations = set()
        self.js_binding_trees = {}
        self.python_trees = {}
        self.inventory = {}

    def python_tree(self, path):
        """Share parsed trees only inside this immutable, request-local source packet."""
        import ast
        if path not in self.python_trees:
            self.python_trees[path] = ast.parse(self.texts[path])
        return self.python_trees[path]

    def read(self, path: str, expected_hash: str | None = None) -> tuple[str, list[str]]:
        if path not in self.files:
            try:
                normalized, absolute = self.workspace.require_readable(path)
                if normalized != path:
                    raise ValueError('Context requires canonical repository-relative file paths')
                with absolute.open('rb') as file:
                    content = file.read(MAX_FILE_BYTES + 1)
            except (OSError, PolicyError) as exc:
                if expected_hash is not None:
                    raise StaleIndexError('indexed context source is unavailable', {'path': path}) from exc
                raise
            if len(content) > MAX_FILE_BYTES:
                raise ValueError('Source file exceeds the 2 MB context limit; use native ranged reading')
            self.texts[path] = decode_text(content)
            # str.splitlines also splits form feeds and Unicode separators
            # inside string literals, which do not advance parser line numbers.
            physical = self.texts[path].replace('\r\n', '\n').replace('\r', '\n')
            lines = physical.split('\n')
            if lines[-1] == '':
                lines.pop()
            self.files[path] = hashlib.sha256(content).hexdigest(), lines
        digest, lines = self.files[path]
        if expected_hash is not None and digest != expected_hash:
            raise StaleIndexError('context witness differs from indexed source', {'path': path})
        return digest, lines

    def add(self, path: str, start: int, end: int, *, role: str,
            expected_hash: str | None = None, metadata: dict | None = None,
            max_chars: int | None = None) -> str | None:
        digest, lines = self.read(path, expected_hash)
        start, end = max(1, start), min(len(lines), end)
        if start > end:
            return None
        for row in self.snippets:
            if row['file_path'] == path and row['line'] <= start <= end <= row['end_line']:
                return row['claim_id']
        numbered = []
        used = 0
        for number in range(start, end + 1):
            text = f'{number}: {lines[number - 1]}'
            if used + len(text) + 1 > min(self.remaining, max_chars if max_chars is not None else self.remaining):
                break
            numbered.append(text)
            used += len(text) + 1
        if not numbered:
            self.omitted.append({'file_path': path, 'line': start, 'reason': 'text_budget'})
            return None
        actual_end = start + len(numbered) - 1
        claim = f'S{len(self.snippets) + 1}'
        metadata = dict(metadata or {})
        if 'declaration_truncated' in metadata:
            metadata['declaration_truncated'] |= actual_end < end
        self.snippets.append({
            'claim_id': claim, 'claim_type': 'source_text', 'role': role,
            'file_path': path, 'line': start, 'end_line': actual_end, 'file_hash': digest,
            'provenance': 'current-source-bytes', 'text': '\n'.join(numbered),
            'range_truncated': actual_end < end, **metadata,
        })
        self.remaining -= used
        if actual_end < end:
            self.omitted.append({'file_path': path, 'line': actual_end + 1, 'reason': 'text_budget'})
        return claim


def _read_context_target(packet: SourcePacket, path: str, expected_source_sha256: str | None):
    digest, lines = packet.read(path)
    if expected_source_sha256 is not None and digest != expected_source_sha256:
        raise StaleIndexError('Source changed since the previous context read; restart from the current file.', {
            'path': path, 'reason': 'SOURCE_CHANGED_BETWEEN_READS', 'restart_required': True,
            'expected_source_sha256': expected_source_sha256, 'actual_source_sha256': digest})
    return digest, lines


def _lookup_spelling(path: str, symbol: str | None) -> str | None:
    if (symbol and path.endswith('.rs') and '::' in symbol
            and all(part.isidentifier() for part in symbol.split('::'))):
        return symbol.replace('::', '.')
    return symbol


def _select_target(declarations: list[dict], line: int, symbol: str | None,
                   limited: bool = False) -> dict | None:
    candidates = canonical_symbol_candidates(declarations)
    if symbol:
        exact = [row for row in candidates if row.get('qualified_name') == symbol]
        # The path already fixes the lookup scope. Accept module-shortened
        # spellings only across a complete, unambiguous file candidate set.
        matches = exact or [row for row in candidates if str(row.get('qualified_name', '')).endswith('.' + symbol)]
        return matches[0] if len(matches) == 1 and not limited else None
    enclosing = [row for row in candidates if row.get('kind') in
                 {'class', 'function', 'method', 'test', 'type_alias'} and
                 int(row.get('start_line', 0)) <= line <= int(row.get('end_line', 0))]
    enclosing.sort(key=lambda row: int(row['end_line']) - int(row['start_line']))
    if enclosing and (len(enclosing) == 1 or
            int(enclosing[0]['end_line']) - int(enclosing[0]['start_line']) <
            int(enclosing[1]['end_line']) - int(enclosing[1]['start_line'])):
        return enclosing[0]
    return None


def _add_target(packet: SourcePacket, path: str, line: int, digest: str,
                target: dict | None, *, indexed: bool, include_related: bool, declarations=()) -> None:
    if not target:
        # A location window is useful when parsing cannot establish a
        # declaration, but it must carry the same explicit extent contract as
        # parsed targets. Otherwise a model may mistake the surrounding window
        # for a complete function body.
        packet.add(
            path,
            max(1, line - 12),
            line + 35,
            role='requested_location',
            expected_hash=digest,
            metadata={
                'body_extent_verified': False,
                'declaration_truncated': True,
                'interpretation': (
                    'Requested source location only; no declaration boundary was '
                    'verified. Do not treat this window as a complete function body.'
                ),
            },
        )
        return
    start, declared_end = int(target['start_line']), int(target['end_line'])
    complete_span = _verified_span(target)
    focus = line if line >= start and (not complete_span or line <= declared_end) else start
    _, lines = packet.read(path, digest)
    # Preserve room for related definitions, but let max_related=0 spend the
    # source budget on the requested body. A larger character budget must not
    # silently return the same fixed 120-line prefix again.
    budget = packet.remaining * 2 // 3 if include_related else packet.remaining
    first = min(max(1, start - 4),target.get('overload_start',start))
    documentation = target.get('source_documentation') if path.endswith('.go') and complete_span else None
    if documentation:
        before = packet.remaining
        snippet = packet.add(path, documentation['start_line'], documentation['end_line'],
            role='declaration_documentation', expected_hash=digest,
            max_chars=min(2000, budget // 3), metadata={
                'symbol': target['qualified_name'],
                'documentation_start_line': documentation['start_line'],
                'documentation_end_line': documentation['end_line'],
                'documentation_complete': False,
                'interpretation': 'Adjacent Go declaration comments from current source. '
                                  'Documented behavior is not proof of implementation or execution.'})
        budget -= before - packet.remaining
        first = start  # Do not repeat a tail of the documentation in the body.
        next_documentation_line = documentation['start_line']
        if snippet:
            shown = next(row for row in packet.snippets if row['claim_id'] == snippet)
            shown['documentation_complete'] = shown['end_line'] >= documentation['end_line']
            next_documentation_line = shown['end_line']+1
        if next_documentation_line <= documentation['end_line']:
            next_documentation = {'tool': 'code_context', 'path': path, 'mode': 'range',
                'line': next_documentation_line, 'max_related': 0,
                'max_chars': min(24000, max(500, budget)), 'expected_source_sha256': digest}
            if snippet:
                shown['next'] = next_documentation
            else:
                packet.omitted[-1].update(reason='documentation_text_budget',
                    documentation_complete=False, next=next_documentation)
    last = declared_end
    if not complete_span:
        # A regex anchor can mark the signature alone. Use nearby peer declarations
        # to avoid returning unrelated source. This is a display window only.
        owner = target['qualified_name'].rpartition('.')[0]
        last = min((int(other['start_line']) - 1 for other in declarations
                    if int(other['start_line']) > start and other.get('kind') in {'function', 'method', 'class', 'test'}
                    and other['qualified_name'].rpartition('.')[0] == owner), default=len(lines))
        if focus > last:
            focus = start
        if focus > start:
            first = focus
    required = 0
    for number in range(first, min(last, len(lines)) + 1):
        required += len(f'{number}: {lines[number - 1]}') + 1
        if required > budget:
            break
    if required > budget:
        # Center a bounded prefix on the requested line, including when a few
        # long preceding lines would otherwise consume the whole packet.
        first = focus
        used = len(f'{focus}: {lines[focus - 1]}') + 1
        while complete_span and first > max(start, focus - 20):
            size = len(f'{first - 1}: {lines[first - 2]}') + 1
            if used + size > budget // 2:
                break
            first -= 1
            used += size
    focus_size = len(f'{focus}: {lines[focus - 1]}') + 1
    signature_budget = min(500, budget // 5, max(0, budget - focus_size)) if first > start else 0
    prefix = 'indexed' if indexed else 'parsed'
    packet.add(path, first, last, role='target', expected_hash=digest,
               max_chars=budget - signature_budget, metadata={
        'symbol': target['qualified_name'], f'{prefix}_start_line': start, f'{prefix}_end_line': declared_end,
        'body_extent_verified': complete_span, 'declaration_truncated': first > start or last < declared_end,
        **{key: target[key] for key in ('navigation_only', 'identity_unverified', 'interpretation') if key in target},
    })
    if first > start:
        packet.add(path, start, min(start + 9, declared_end), role='target_signature',
                   expected_hash=digest, max_chars=signature_budget)


def _target_coverage(packet: SourcePacket, path: str, target: dict | None, max_chars: int,
                     *, primary_symbol: str | None = None) -> dict:
    """Describe bytes actually shown, not runtime or test coverage."""
    if not target or not _verified_span(target):
        primary = next((row for row in packet.snippets if row['role'] == 'target'
                        and (primary_symbol is None or row.get('symbol') == primary_symbol)), None)
        following = None
        if primary and primary['range_truncated'] and primary['end_line'] < len(packet.files[path][1]):
            following = {'path': path, 'line': primary['end_line'] + 1, 'symbol': target['qualified_name'] if target else None,
                         'max_related': 0, 'max_chars': max_chars,
                         'expected_source_sha256': packet.files[path][0]}
        return {'extent_verified': False, 'complete': None, 'next': following,
                'interpretation': 'Declaration extent is unverified; read surrounding source before concluding the body is complete.'}
    start, end = int(target['start_line']), int(target['end_line'])
    covered = []
    for row in sorted(packet.snippets, key=lambda item: item['line']):
        if row['file_path'] != path or row['end_line'] < start or row['line'] > end:
            continue
        first, last = max(start, row['line']), min(end, row['end_line'])
        if covered and first <= covered[-1]['end_line'] + 1:
            covered[-1]['end_line'] = max(covered[-1]['end_line'], last)
        else:
            covered.append({'line': first, 'end_line': last})
    missing, position = [], start
    for row in covered:
        if position < row['line']:
            missing.append({'line': position, 'end_line': row['line'] - 1})
        position = row['end_line'] + 1
    if position <= end:
        missing.append({'line': position, 'end_line': end})
    primary = next((row for row in packet.snippets if row['role'] == 'target'
                    and (primary_symbol is None or row.get('symbol') == primary_symbol)), None)
    # Continue after the primary window. Earlier missing ranges may already
    # have been read in previous calls; do not send clients back to the prefix.
    following = next((row for row in missing if primary and row['line'] > primary['end_line']), None)
    return {'extent_verified': True, 'complete': not missing,
            'declaration_start_line': start, 'declaration_end_line': end,
            'shown_ranges': covered, 'missing_ranges': missing[:8],
            'missing_ranges_total': len(missing), 'missing_ranges_truncated': len(missing) > 8,
            'next': {'path': path, 'line': following['line'], 'symbol': target['qualified_name'],
                     'max_related': 0, 'max_chars': max_chars,
                     'expected_source_sha256': packet.files[path][0]} if following else None,
            'interpretation': 'Source-body coverage in this response only; not branch execution or test coverage. Read unshown ranges before whole-function claims.'}


def _add_same_name_example(packet: SourcePacket, path: str, target: dict,
                           declarations: list[dict]) -> None:
    siblings = [row for row in canonical_symbol_candidates(declarations)
                if row.get('name') == target.get('name') and
                row.get('qualified_name') != target['qualified_name'] and row.get('kind') == target.get('kind')]
    if len(siblings) == 1:
        sibling = siblings[0]
        begin = int(sibling['start_line'])
        end = min(int(sibling['end_line']), begin + 23) if _verified_span(sibling) else begin + 23
        packet.add(path, max(1, begin - 2), end, role='same_name_example', expected_hash=str(sibling['file_hash']),
                   metadata={'symbol': sibling['qualified_name'], 'navigation_only': True,
                             'interpretation': 'Same spelling in another declaration; inspect semantics before reusing.'})


def _add_local_declarations(packet: SourcePacket, path: str, target: dict | None,
                            declarations: list[dict], *, enabled: bool, edges=(), deadline=None,
                            peer_guard=None) -> list[dict]:
    """Expose nearby existing APIs even when an unfinished body has no calls."""
    if not enabled or not target or packet.remaining < 200:
        return []
    rust_sites = {}
    if path.endswith('.rs') and _verified_span(target):
        from .rust_source import self_method_sites, local_constructor_sites
        packet.read(path)
        rust_sites = self_method_sites(declarations, packet.texts[path], target,
            deadline if deadline is not None else time.monotonic() + 0.1)
        for name, rows in local_constructor_sites(declarations, packet.texts[path], target,
                                                   deadline if deadline is not None else time.monotonic() + 0.1).items():
            rust_sites.setdefault(name, []).extend(rows)
    owner = target['qualified_name'].rsplit('.', 1)[0]
    modules = {row['qualified_name'] for row in declarations if row['kind'] == 'module'}
    def module_function(row):
        # Transient Go syntax discovery includes generic declarations missed by
        # the fallback catalogue. Its file-based spelling need not match that
        # catalogue's package-based module spelling. The verified top-level
        # function kind/location establishes local navigation eligibility;
        # matching prefixes do not establish call identity.
        return row['kind'] == 'function' and (
            row['qualified_name'].rsplit('.', 1)[0] in modules
            or path.endswith('.go') and row.get('file_path') == path
            and row.get('provenance') == 'go-tree-sitter-source' and _verified_span(row))
    candidates = [row for row in canonical_symbol_candidates(declarations)
                  if row['qualified_name'] != target['qualified_name']
                  and (row['qualified_name'].rsplit('.', 1)[0] == owner or row['qualified_name'] in rust_sites
                       or path.endswith(('.py', '.go')) and module_function(row))
                  and row['kind'] in {'class', 'function', 'method', 'type_alias'}]
    counts = {}
    for row in candidates:
        counts[row['qualified_name']] = counts.get(row['qualified_name'], 0) + 1
    candidates = [row for row in candidates if counts[row['qualified_name']] == 1]
    # Source mode has no graph resolver. Match only explicit call spellings in
    # the target's lexical body, and label the result as lexical navigation: even
    # a unique same-file name can be shadowed, rebound or overridden at runtime.
    uses = {}
    for edge in edges:
        if (edge.edge_type == 'CALLS' and (edge.src_symbol == target['qualified_name'] or
                edge.src_symbol.startswith(target['qualified_name'] + '.')) and
                target['start_line'] <= edge.line <= target['end_line']):
            uses.setdefault(edge.dst_symbol, []).append(edge)

    go_owners = {row['qualified_name']: row for row in [target, *candidates] if _verified_span(row)}
    go_calls = {}

    def callable_spelling(row, edge):
        if not path.endswith('.go') or not module_function(row):
            return True
        definition = go_owners.get(edge.src_symbol)
        if definition is None:
            return False
        if edge.src_symbol not in go_calls:
            from .go_calls import go_callable_uses
            checked = go_callable_uses(packet, path, definition,
                deadline=deadline if deadline is not None else time.monotonic()+0.1,
                include_same_file=True)
            go_calls[edge.src_symbol] = checked['calls']
        return edge.line in go_calls[edge.src_symbol].get(row['name'], ())

    def call_sites(row, uses):
        spellings = {row['qualified_name']}
        if target['kind'] == 'method' and not module_function(row):
            spellings.update(prefix + '.' + row['name'] for prefix in ('self', 'cls', 'this'))
        if target['kind'] != 'method' or module_function(row):
            spellings.add(row['name'])
        return [{'file_path': path, 'line': edge.line, 'callee_spelling': spelling,
                 'source_owner': edge.src_symbol}
                for spelling in sorted(spellings) for edge in uses.get(spelling, [])
                if callable_spelling(row, edge)][:3]

    sites = {row['qualified_name']: call_sites(row, uses) for row in candidates}
    for name in sites:
        if name in rust_sites:
            sites[name] = rust_sites[name]
    # Keep the direct helper and the decision it delegates to in one packet.
    # Only follow calls attributed to the helper's own verified lexical body.
    first_hop = {row['qualified_name']: row for row in candidates
                 if sites[row['qualified_name']] and _verified_span(row)}
    indirect_uses = {}
    for edge in edges:
        helper = first_hop.get(edge.src_symbol)
        if helper and edge.edge_type == 'CALLS' and helper['start_line'] <= edge.line <= helper['end_line']:
            indirect_uses.setdefault(edge.dst_symbol, []).append(edge)
    indirect = {row['qualified_name']: call_sites(row, indirect_uses) for row in candidates}
    # A class method can call a module-level helper. Include only helpers
    # actually spelled in that body or its direct helper, not unrelated globals.
    candidates = [row for row in candidates if row['qualified_name'].rsplit('.', 1)[0] == owner
                  or row['qualified_name'] in rust_sites or sites[row['qualified_name']]
                  or indirect[row['qualified_name']]]
    _, source_lines = packet.read(path)
    # An empty method has no outgoing calls. A verified sibling that calls
    # it can still show which local APIs operate on inputs at that call site.
    peer_calls = {}
    from .source_flow import python_placeholder
    stub = (_verified_span(target) and path.endswith('.py') and target['kind'] == 'method'
            and python_placeholder(source_lines[target['end_line'] - 1].strip(), target))
    if stub and not any(sites.values()):
        siblings = {row['qualified_name']: row for row in candidates if _verified_span(row)}
        by_owner = {}
        for edge in edges:
            caller = siblings.get(edge.src_symbol)
            if (caller and edge.edge_type == 'CALLS' and
                    caller['start_line'] <= edge.line <= caller['end_line']):
                by_owner.setdefault(edge.src_symbol, {}).setdefault(edge.dst_symbol, []).append(edge)
        for owner_name in sorted(by_owner, key=lambda name: abs(siblings[name]['start_line'] - target['start_line'])):
            calls = by_owner[owner_name]
            target_sites = call_sites(target, calls)
            if target_sites:
                for row in candidates:
                    peers = call_sites(row, calls)
                    if peers:
                        peer_calls[row['qualified_name']] = (peers, target_sites[0], 'called_by_same_sibling_as_placeholder')
                break
        peer_uses = {}
        for edge in edges:
            helper = siblings.get(edge.src_symbol)
            if (helper and edge.src_symbol in peer_calls and edge.edge_type == 'CALLS'
                    and helper['start_line'] <= edge.line <= helper['end_line']):
                peer_uses.setdefault(edge.dst_symbol, []).append(edge)
        for row in candidates:
            nested = call_sites(row, peer_uses)
            if nested and row['qualified_name'] not in peer_calls:
                caller_sites, _, _ = peer_calls[nested[0]['source_owner']]
                peer_calls[row['qualified_name']] = (nested, caller_sites[0], 'called_by_placeholder_peer_helper')
    rust_windows = target.get('provenance') == 'rust-regex' and not _verified_span(target)
    if rust_windows:
        # Regex declaration anchors have no body extent. Inspect short windows
        # between anchors for navigation, retaining that uncertainty in output.
        ordered = sorted({r['start_line'] for r in declarations} | {len(source_lines) + 1})
        from bisect import bisect_right
        by_name = {r['name']:r['qualified_name'] for r in candidates}
        def window_sites(caller, mapping):
            begin = caller['start_line']
            end = min(begin + 23, ordered[bisect_right(ordered, begin)] - 1)
            for line in range(begin, end + 1):
                code = source_lines[line-1].partition('//')[0]
                for match in re.finditer(r'\bself\s*\.\s*(\w+)\s*\(', code):
                    key = by_name.get(match[1])
                    if key and not mapping[key]:
                        mapping[key] = [{'file_path':path, 'line':line, 'source_owner':caller['qualified_name'],
                                         'callee_spelling':match[0][:-1].strip()}]
        window_sites(target, sites)
        for row in [r for r in candidates if sites[r['qualified_name']]][:6]:
            window_sites(row, indirect)
    mentions = {row['qualified_name']: bool(re.search(r'(?<![\w$])' + re.escape(target['name']) + r'(?![\w$])',
                '\n'.join(source_lines[int(row['start_line']) - 1:min(int(row['end_line']), int(row['start_line']) + 30)])))
                for row in candidates}
    documented = _documented_api_lines(path, source_lines, target, candidates)
    terms = {}
    if (path.endswith('.py') and target['kind'] == 'function' and _verified_span(target)
            and python_placeholder(source_lines[target['end_line'] - 1].strip(), target)):
        from .completion_members import documented_peers
        terms = documented_peers(packet, path, target, candidates, deadline)
    def guarded_peer(row):
        return (peer_guard is not None and peer_guard['line'] == row['start_line'] and
                row['kind'] == 'method' and _verified_span(row))

    candidates.sort(key=lambda row: (not sites[row['qualified_name']],
                                     not (module_function(row) and sites[row['qualified_name']]),
                                     not indirect[row['qualified_name']],
                                     row['qualified_name'] not in peer_calls, row['qualified_name'] not in documented,
                                     row['qualified_name'] not in terms,
                                     not guarded_peer(row),
                                     not mentions[row['qualified_name']],
                                     abs(int(row['start_line']) - int(target['start_line']))))
    expanded = any(sites.values()) or bool(peer_calls or terms)
    result, remaining = [], min(3600 if expanded else 1200, packet.remaining // (2 if expanded else 4))
    nearby_count = saved = 0
    for row in candidates[:6]:
        if remaining < 80:
            break
        begin = int(row['start_line'])
        direct = sites[row['qualified_name']]
        peer, peer_origin, peer_basis = peer_calls.get(row['qualified_name'], ([], None, None))
        matched = direct or indirect[row['qualified_name']] or peer
        mentioned = mentions[row['qualified_name']]
        doc_line = documented.get(row['qualified_name']) or terms.get(row['qualified_name'])
        if doc_line:
            before = packet.remaining
            witness = packet.add(path, doc_line, doc_line, role='documented_api_reference',
                expected_hash=str(row['file_hash']), max_chars=min(400, remaining))
            remaining -= before - packet.remaining
            if witness is None:
                doc_line = None
        relevant = matched or mentioned or doc_line or guarded_peer(row)
        if not relevant:
            if nearby_count >= 2:
                continue
            nearby_count += 1
        verified = _verified_span(row)
        end = int(row['end_line']) if relevant and verified else min(int(row['end_line']), begin + 4)
        # Matching parameter names support a guard example, not copying the
        # sibling's subsequent algorithm. Direct calls and documented APIs
        # retain their own independent evidence.
        if guarded_peer(row) and not matched and not doc_line and not mentioned:
            end = min(end, peer_guard['end_line'])
        if rust_windows and matched and not verified:
            end = min(begin + 23, ordered[bisect_right(ordered, begin)] - 1)
        before = packet.remaining
        cap = min(1800 if relevant else 240, remaining)
        # An earlier dependency pass may already show a longer prefix of this
        # exact declaration. Keep its continuation and spend the saved budget
        # on the next callee instead of copying a shorter prefix.
        snippet = next((s['claim_id'] for s in packet.snippets if s['file_path']==path
                        and s['file_hash']==str(row['file_hash']) and s['line']==begin
                        and s['range_truncated'] and len(s['text']) >= cap), None)
        if snippet:
            saved = cap
        else:
            if direct and saved:
                cap = min(cap + saved, remaining)
                saved = 0
            snippet = packet.add(path, begin, end, role='available_declaration',
                expected_hash=str(row['file_hash']), max_chars=cap)
        remaining -= before - packet.remaining
        if snippet:
            shown = next(item for item in packet.snippets if item['claim_id'] == snippet)
            complete = verified and shown['line'] <= begin and shown['end_line'] >= int(row['end_line'])
            result.append({'file_path': path, 'line': begin, 'symbol': row['qualified_name'],
                           'end_line': int(row['end_line']),
                           'kind': row['kind'], 'snippet_id': snippet,
                           'navigation_only': True, 'body_complete': complete,
                           'match_basis': ('receiver_text_in_declaration_window' if rust_windows and matched else
                                           'local_constructor_in_same_file_impl' if direct and any(
                                               site.get('constructor_spelling') for site in rust_sites.get(row['qualified_name'], ())) else
                                           'self_call_in_same_receiver_impl' if direct and row['qualified_name'] in rust_sites else
                                           'call_spelling_in_lexical_body' if direct else
                                           peer_basis if peer else
                                           'call_spelling_in_direct_helper' if matched else
                                           'name_in_target_docstring' if doc_line and row['qualified_name'] in documented else
                                           'documented_term_with_shared_prefix' if doc_line else
                                           'shared_parameter_in_entry_guard' if guarded_peer(row) else
                                           'target_name_in_declaration_text' if mentioned else 'nearby_declaration'),
                           **({'documented_at':{'file_path':path, 'line':doc_line, 'snippet_id':witness}}
                              if doc_line else {}),
                           **({'via_call_site': peer_origin} if peer else
                              {'via_call_site': sites[matched[0]['source_owner']][0]} if matched and not direct else {}),
                           'call_sites': matched, 'identity_unverified': True,
                           'next': None if complete else {'path': path, 'symbol': row['qualified_name'],
                                                         'max_related': 0, 'expected_source_sha256': shown['file_hash']},
                           'interpretation': 'Same lexical owner, called Python/Go module helper, or Rust impls with identical receiver syntax in the same module; '
                           'when listed, matching call spelling or docstring name. '
                           'A docstring name or shared-prefix term is navigation only, not a required dependency or verified behavior. '
                           'Shadowing, rebinding and dispatch are unverified; this is not a resolved call edge.'})
    return result


def _documented_api_lines(path, lines, target, candidates):
    """Find exact same-owner names in a bounded Python function docstring."""
    if not path.endswith('.py') or not _verified_span(target):
        return {}
    import ast
    import textwrap

    start, end = int(target['start_line']), int(target['end_line'])
    if end-start > 600:
        return {}
    source = '\n'.join(lines[start-1:end])
    if len(source.encode('utf8')) > 24_000:
        return {}
    try:
        tree = ast.parse(textwrap.dedent(source))
    except (SyntaxError, ValueError, RecursionError):
        return {}
    if (len(tree.body)!=1 or not isinstance(tree.body[0],(ast.FunctionDef,ast.AsyncFunctionDef))
            or tree.body[0].name != target['name'] or ast.get_docstring(tree.body[0],clean=False) is None):
        return {}
    doc = tree.body[0].body[0]
    first, last = start+doc.lineno-1, start+doc.end_lineno-1
    found = {}
    for row in candidates:
        pattern = re.compile(r'(?<![\w$])'+re.escape(row['name'])+r'(?![\w$])')
        for number in range(first,min(last,first+59)+1):
            if pattern.search(lines[number-1]):
                found[row['qualified_name']] = number
                break
    return found


def _add_rust_field_methods(engine, packet, path, limit, deadline):
    """Locate conventional sibling modules for visible self.field.method spellings."""
    if not limit or packet.remaining < 200 or not path.endswith('.rs'):
        return
    digest, lines = packet.read(path)
    calls = {}
    for snippet in packet.snippets:
        if snippet['role'] not in ('target', 'available_declaration'):
            continue
        for n in range(snippet['line'], snippet['end_line'] + 1):
            for field, method in re.findall(r'\bself\.(\w+)\.(\w+)\s*\(', lines[n-1].partition('//')[0]):
                calls.setdefault((field, method), n)
    if not calls:
        return
    fields = {}
    for n, line in enumerate(lines, 1):
        m = re.fullmatch(r'\s*(\w+)\s*:\s*(\w+)::(\w+),\s*', line)
        if m:
            fields.setdefault(m[1], []).append((n, m[2], m[3]))
    files = {}
    for (field, method), call_line in list(calls.items())[:min(limit, 4)]:
        if time.monotonic() >= deadline or packet.remaining < 200:
            break
        matches = fields.get(field, ())
        if len(matches) != 1:
            continue
        field_line, module, type_name = matches[0]
        sibling = Path(path).parent / module
        for other in (sibling.with_suffix('.rs').as_posix(), (sibling/'mod.rs').as_posix()):
            if other not in files:
                try:
                    rows, _, _ = _analyze_packet_file(engine, packet, other, deadline)
                except (ValueError, PolicyError, OSError):
                    rows = []
                files[other] = rows
            rows = files[other]
            methods = [r for r in rows if r['qualified_name'].endswith('.' + type_name + '.' + method)]
            if len(methods) != 1:
                continue
            begin = methods[0]['start_line']
            verified = _verified_span(methods[0])
            end = methods[0]['end_line'] if verified else min([begin + 35] + [r['start_line'] - 1 for r in rows if r['start_line'] > begin])
            packet.add(path, field_line, field_line, role='field_type', expected_hash=digest)
            packet.add(other, begin, end, role='possible_field_method', expected_hash=methods[0]['file_hash'],
                max_chars=min(2000, packet.remaining), metadata={
                    'navigation_only':True, 'identity_unverified':True, 'body_extent_verified':verified,
                    'usage':{'file_path':path, 'line':call_line, 'field_type_line':field_line},
                    'symbol':methods[0]['qualified_name']})
            break


def _add_completion_module(packet: SourcePacket, path: str, digest: str, flow: dict) -> None:
    """A tiny unfinished module fits better whole than as missing helper hints."""
    if not flow.get('completion_site'):
        return
    _, lines = packet.read(path, digest)
    # Include fields and sibling methods when a small JS/TS class fits the packet.
    from .javascript_tests import EXTENSIONS
    js = Path(path).suffix in EXTENSIONS
    if len(lines) > (100 if js else 60):
        return
    cost = sum(len(f'{n}: {line}') + 1 for n, line in enumerate(lines, 1))
    if cost > (3600 if js else 1800):
        return
    existing = next((row for row in packet.snippets if row['file_path'] == path
                     and row['line'] == 1 and row['end_line'] == len(lines)
                     and not row['range_truncated']), None)
    if existing is not None:
        existing['complete_file'] = True
    elif cost <= packet.remaining:
        packet.add(path, 1, len(lines), role='completion_module', expected_hash=digest,
                   metadata={'complete_file': True,
                             'interpretation': 'Entire current small module, including unrelated declarations. '
                                               'Source availability does not prove which helper should be reused.'})


def _finish_source_packet(packet: SourcePacket, path: str, digest: str, runtime=None, *, include_setup=True) -> None:
    if packet.alias_configurations:
        from .source_aliases import add_alias_witnesses
        add_alias_witnesses(packet)
    if include_setup and packet.remaining >= 200 and packet.snippets and packet.snippets[0]['line'] > 35:
        end, import_end = _setup_import_boundary(packet.texts[path], path, runtime)
        # Keep imports but don't repeat a helper already present in full.
        for row in packet.snippets:
            if (row['file_path'] == path and row['role'] == 'available_declaration'
                    and 1 < row['line'] <= 30 < end <= row['end_line'] and not row['range_truncated']
                    and import_end == 30):
                end = import_end = row['line'] - 1
                break
        snippet = packet.add(path, 1, end, role='file_setup', expected_hash=digest)
        if snippet:
            shown = next(row for row in packet.snippets if row['claim_id']==snippet)
            complete = (shown['end_line'] >= import_end if import_end is not None else None)
            if shown['range_truncated']:
                complete = False
            shown['setup_window'] = {'boundary_import_complete':complete,
                'scope':'File-header window only, not a complete inventory of imports or bindings.',
                'next':{'tool':'code_context','path':path,'line':shown['end_line']+1,'max_related':0,'mode':'range',
                        'expected_source_sha256':digest}
                       if complete is not True else None}
    for witnessed, (expected, _) in packet.files.items():
        if packet.workspace.hash_file(witnessed, allow_missing=True) != expected:
            raise StaleIndexError('source changed while assembling context',
                                  {'path': witnessed, 'reason': 'SOURCE_CHANGED_DURING_READ'})


def _setup_import_boundary(source, path, runtime):
    """Do not cut a short helper or import in half at the header boundary."""
    suffix = Path(path).suffix.lower()
    if suffix not in {'.js','.jsx','.mjs','.cjs','.ts','.tsx','.mts','.cts'} or len(source.encode('utf8'))>MAX_PARSE_BYTES:
        return 30, None
    language = 'typescript' if suffix in {'.ts','.tsx','.mts','.cts'} else 'javascript'
    if runtime is None or not runtime.can_parse(language):
        return 30, None
    try:
        root = runtime._package.get_parser('tsx' if suffix=='.tsx' else language).parse(source.encode('utf8')).root_node
    except (ValueError, RuntimeError, OSError):
        return 30, None
    for node in root.named_children:
        first, last = node.start_point.row+1, node.end_point.row+1
        if first>30:
            break
        if node.type=='import_statement' and first<=30<last:
            if node.has_error:
                return 30, None
            return min(last,60),last
        if first <= 30 < last <= 60 and not node.has_error:
            decl = node.child_by_field_name('declaration') if node.type=='export_statement' else node
            if decl and decl.type in ('function_declaration', 'lexical_declaration'):
                return last, None if root.has_error else 30
    return 30, None if root.has_error else 30


def _analyze_packet_file(engine, packet: SourcePacket, path: str, deadline: float):
    from myagent.code_index import CodeIndex, analyze_source

    digest, lines = packet.read(path)
    source = packet.texts[path]
    language = CodeIndex.EXTENSIONS.get(Path(path).suffix.lower())
    declarations, edges = [], []
    aliases = None
    alias_details = None
    analyzer, status = None, 'unsupported_language'
    extent_status = None
    if len(source.encode('utf-8')) > MAX_PARSE_BYTES or len(lines) > 6000:
        status = 'parse_size_budget'
    elif time.monotonic() >= deadline:
        status = 'time_budget'
    elif language:
        from myagent.javascript_paths import using_javascript_paths
        if packet.resolve_path_aliases and language in {'javascript', 'typescript', 'vue'}:
            from .source_aliases import source_aliases
            aliases = source_aliases(packet, path, min(deadline, time.monotonic() + 0.15))
        with using_javascript_paths(aliases):
            projected = (engine.index.tree_sitter.analyze(path, source, digest, language,
                declarations_only=True) if packet.declarations_only and language in {'javascript', 'typescript'}
                and engine.index.tree_sitter is not None else None)
            records, edges, analyzer = projected if projected is not None else analyze_source(
                path, source, digest, language, tree_sitter=engine.index.tree_sitter)
        if aliases is not None:
            from .source_aliases import alias_evidence
            alias_details = alias_evidence(packet, path, aliases)
        declarations = [asdict(row) for row in records]
        if language == 'rust' and declarations:
            from .rust_source import verify_rust_function_spans
            verify_rust_function_spans(declarations, source, deadline, source_path=path, source_hash=digest)
        if language == 'go':
            from .go_source import verify_go_function_spans
            extent_status = verify_go_function_spans(declarations, source, deadline,
                                                    source_path=path, source_hash=digest)
        status = 'syntax_error' if analyzer.endswith('-error') else 'analyzed'
    return declarations, edges, {'language': language, 'analyzer': analyzer, 'status': status,
                                **({'function_extent_status':extent_status} if extent_status else {}),
                                **({'path_aliases':alias_details} if alias_details else {})}


def _local_typescript_span(target, source, path, runtime, deadline):
    """Confirm a top-level type in the clean prefix of a partially parsed file."""
    if (not target or target['provenance'] != 'typescript-regex' or
            target['kind'] not in {'interface', 'type_alias'} or not runtime.can_parse('typescript')
            or time.monotonic() >= deadline):
        return target
    try:
        parser = runtime._package.get_parser('tsx' if path.lower().endswith('.tsx') else 'typescript')
        root = parser.parse(source.encode('utf-8')).root_node
    except (ValueError, RuntimeError, OSError):
        return target
    for statement in root.named_children:
        if statement.has_error or time.monotonic() >= deadline:
            break
        node = statement.child_by_field_name('declaration') if statement.type == 'export_statement' else statement
        if node is None or node.type not in {'interface_declaration', 'type_alias_declaration'}:
            continue
        name = node.child_by_field_name('name')
        if (name is not None and name.text.decode('utf8') == target['name'] and
                node.start_point.row + 1 == target['start_line']):
            return {**target, 'end_line': node.end_point.row + 1, 'provenance': 'typescript-local-declaration'}
    return target


def _import_source_candidates(packet: SourcePacket, destination: str, language: str,
                              source_path: str | None = None) -> list[tuple[str, str]]:
    """Bounded conventional paths only; never claim runtime module resolution."""
    parts = destination.split('.')
    if len(parts) > 16 or any(not re.fullmatch(r'[\w$-]+', part) for part in parts):
        return []
    extensions = ('.py', '/__init__.py') if language == 'python' else (
        '.ts', '.tsx', '.js', '.jsx', '.mjs', '.cjs', '.mts', '.cts', '.vue',
        '/index.ts', '/index.tsx', '/index.js', '/index.jsx')
    # A declaration suffix may be function, class.method, or empty (module).
    # Use the most specific conventional module spelling. Do not infer a
    # competing parent package attribute from every __init__/index file.
    candidates = []
    roots = ['', 'src/']
    if language == 'python' and source_path:
        # Follow ordinary package boundaries instead of hard-coding project
        # names such as CPython's Lib. Existence suggests navigation only.
        directory = Path(source_path).parent
        while directory.parts:
            try:
                _, marker = packet.workspace.require_readable((directory/'__init__.py').as_posix())
            except (OSError, PolicyError):
                break
            if not marker.is_file():
                break
            directory = directory.parent
        root = '' if directory == Path('.') else directory.as_posix()
        if root and root+'/' not in roots:
            roots.append(root+'/')
    # Avoid resolving every suffix of an absent module path on Windows.
    # Use only checked directories, don't follow a child symlink for this
    # presence probe, and still apply the full file policy to every hit.
    parents = {}
    for count in range(len(parts), max(0, len(parts) - 3), -1):
        module = '/'.join(parts[:count])
        suffix = '.'.join(parts[count:])
        for root in roots:
            for extension in extensions:
                path = root + module + extension
                try:
                    if language in {'typescript', 'javascript'}:
                        directory, _, filename = path.rpartition('/')
                        if directory not in parents:
                            parents[directory] = None
                            parents[directory] = packet.workspace.require_readable(directory or '.')[1]
                        parent = parents[directory]
                        if parent is None:
                            continue
                        (parent / filename).lstat()
                    normalized, absolute = packet.workspace.require_readable(path)
                except (OSError, PolicyError):
                    continue
                if absolute.is_file() and (normalized, suffix) not in candidates:
                    if language == 'python':
                        # Case-insensitive filesystems can otherwise consume a
                        # class name as a similarly named module: pkg.Cache.get
                        # must not become cache.py::get. Preserve every module
                        # component's spelling before following explicit exports.
                        parent = packet.workspace.root
                        try:
                            exact = True
                            for part in Path(path).parts:
                                if not any(child.name == part for child in parent.iterdir()):
                                    exact = False
                                    break
                                parent = parent / part
                        except OSError:
                            exact = False
                        if not exact:
                            continue
                    candidates.append((normalized, suffix))
        if candidates:
            break
    return candidates


def _add_source_dependencies(engine, packet: SourcePacket, path: str, target: dict | None,
                             edges, analysis: dict, *, limit: int, deadline: float, binding_uses=(),
                             include_receivers=True, local_helpers=(), implementation_chain=False) -> dict:
    """Follow imports and bounded explicit exports, presenting source, not graph truth."""
    from .source_exports import explicit_export

    language = analysis['language']
    if language == 'go':
        from .go_calls import add_go_call_context
        return add_go_call_context(packet, path, target, deadline=deadline, limit=limit,
                                   local_helpers=local_helpers)
    result = {'candidates': [], 'unresolved': [], 'exhaustive': False,
              'scope': 'current_import_navigation_with_bounded_explicit_exports', 'max_export_hops': 2,
              'interpretation': 'Paths, explicit forwarding statements and definitions are current-source navigation candidates. Runtime import precedence, rebinding, dynamic exports and cross-file identity are unverified.'}
    if not limit or language not in {'python', 'javascript', 'typescript', 'vue'}:
        return result
    owners = {target['qualified_name']} if target else set()
    owners.update(row['symbol'] for row in packet.snippets if row['role'] == 'same_name_example')
    imports = [row for row in edges if row.edge_type == 'IMPORTS']
    windows = [(max(row['line'], row.get('parsed_start_line', row['line'])), row['end_line'])
               for row in packet.snippets if row['role'] in {'target', 'same_name_example', 'requested_location'}]
    uses = [row for row in edges if row.edge_type in {'CALLS', 'REFERENCES'} and
            (row.src_symbol in owners or any(start <= row.line <= end for start, end in windows))]
    receiver_uses, value_imports = {}, {}
    if language in {'python', 'javascript', 'typescript'} and target:
        from types import SimpleNamespace
        from .source_bindings import helper_import_uses
        indirect = helper_import_uses(packet, path, local_helpers, edges, runtime=engine.index.tree_sitter,
                                     deadline=deadline, limit=limit)
        for row in (*binding_uses, *indirect):
            use = SimpleNamespace(dst_symbol=row['destination'], src_symbol=row.get('via', target['qualified_name']),
                                  via=row.get('via'),
                                  line=row['line'], edge_type='REFERENCES')
            uses.append(use)
            value_imports[id(use)] = SimpleNamespace(dst_symbol=row['destination'], line=row['import_line'],
                                                     end_line=row['import_end_line'])
    if language == 'python':
        from types import SimpleNamespace
        from .python_receivers import constructed_receiver_calls, constructed_local_calls
        for row in constructed_receiver_calls(packet.texts[path], path, target, deadline=deadline):
            use = SimpleNamespace(dst_symbol=row['destination'], src_symbol=target['qualified_name'],
                                  line=row['line'], edge_type='CALLS')
            imported = SimpleNamespace(dst_symbol=row['import']['destination'], line=row['import']['line'])
            uses.append(use)
            receiver_uses[id(use)] = (row, imported)
        for row in constructed_local_calls(packet.texts[path], path, target, deadline=deadline):
            use = SimpleNamespace(dst_symbol=row['destination'], src_symbol=target['qualified_name'],
                                  line=row['line'], edge_type='CALLS')
            imported = SimpleNamespace(dst_symbol=row['import']['destination'], line=row['import']['line'],
                                       end_line=row['import'].get('end_line', row['import'].get('line', 1)))
            uses.append(use)
            receiver_uses[id(use)] = (row, imported)
    elif language in {'javascript', 'typescript'} and include_receivers:
        from types import SimpleNamespace
        from .javascript_receivers import constructed_receiver_calls, constructed_local_calls
        for row in constructed_receiver_calls(packet.texts[path], path, target,
                                               runtime=engine.index.tree_sitter, deadline=deadline):
            use = SimpleNamespace(dst_symbol=row['destination'], src_symbol=target['qualified_name'],
                                  line=row['line'], edge_type='CALLS')
            imported = SimpleNamespace(dst_symbol=row['import']['destination'], line=row['import']['line'],
                                       end_line=row['import']['end_line'])
            uses.append(use)
            receiver_uses[id(use)] = (row, imported)
        for row in constructed_local_calls(packet.texts[path], path, target,
                                           runtime=engine.index.tree_sitter, deadline=deadline):
            use = SimpleNamespace(dst_symbol=row['destination'], src_symbol=target['qualified_name'],
                                  line=row['line'], edge_type='CALLS')
            imported = SimpleNamespace(dst_symbol=row['import']['destination'], line=row['import']['line'],
                                       end_line=row['import']['end_line'])
            uses.append(use)
            receiver_uses[id(use)] = (row, imported)
    uses.sort(key=lambda row: (id(row) not in receiver_uses, row.edge_type != 'CALLS'))
    seen, processed, analyzed = set(), 0, {}
    for use in uses:
        if any(row['requested_symbol'].startswith(use.dst_symbol + '.') for row in result['candidates']):
            continue
        receiver = receiver_uses.get(id(use))
        matches = ([receiver[1]] if receiver else [value_imports[id(use)]] if id(use) in value_imports else
                   [row for row in imports if use.dst_symbol == row.dst_symbol or
                    use.dst_symbol.startswith(row.dst_symbol + '.')])
        if not matches or use.dst_symbol in seen:
            continue
        seen.add(use.dst_symbol)
        if len(result['candidates']) >= limit or time.monotonic() >= deadline or packet.remaining < 500 or processed >= 12:
            result['unresolved'].append({'reason': 'navigation_budget', 'remaining_unexamined': True})
            break
        processed += 1
        imported = max(matches, key=lambda row: len(row.dst_symbol))
        base = {'file_path': path, 'line': use.line, 'import_line': imported.line,
                'import_target': imported.dst_symbol, 'requested_symbol': use.dst_symbol,
                'usage_scope': 'analyzer_owner' if use.src_symbol in owners else 'displayed_source_window'}
        if getattr(use, 'via', None):
            base.update(usage_scope='complete_local_helper', via=use.via)
        if receiver:
            base['receiver_navigation'] = {key:receiver[0][key] for key in (
                'receiver_spelling','constructor_spelling','assignment_line','assignment_end_line')}
            if receiver[0].get('initializer_kind') is not None:
                base['receiver_navigation'].update({key:receiver[0][key] for key in
                    ('initializer_method','initializer_kind')})
            base['receiver_navigation']['scope'] = ('Literal initializer and call syntax only; runtime type, aliasing, descriptors and dispatch unverified.'
                if receiver[0].get('initializer_kind', 'constructor') == 'constructor' else
                'Unique lifecycle-method initializer and call syntax only; initialization order, call reachability, runtime type, aliasing, descriptors and dispatch unverified.')
        destination, chain, visited = use.dst_symbol, [], set()
        declaration = None
        while True:
            if time.monotonic() >= deadline:
                failure = {'reason': 'time_budget'}
                break
            paths = _import_source_candidates(packet, destination, language, source_path=path)
            if len(paths) != 1:
                failure = {'reason': 'multiple_paths' if paths else 'no_local_source',
                           'candidate_paths': [p for p, _ in paths][:6]}
                break
            dependency, suffix = paths[0]
            if (dependency, suffix) in visited:
                failure = {'reason': 'export_cycle', 'candidate_path': dependency}
                break
            visited.add((dependency, suffix))
            if dependency not in packet.files and len(packet.files) >= 9:
                failure = {'reason': 'file_budget'}
                break
            try:
                if dependency not in analyzed:
                    analyzed[dependency] = _analyze_packet_file(engine, packet, dependency, deadline)
                declarations, _, dependency_analysis = analyzed[dependency]
            except (OSError, ValueError, PolicyError) as exc:
                failure = {'reason': 'source_unavailable', 'message': str(exc)[:160]}
                break
            modules = [row['qualified_name'] for row in declarations if row['kind'] == 'module']
            requested = {module + '.' + suffix if suffix else module for module in modules}
            choices = canonical_symbol_candidates([row for row in declarations if row['qualified_name'] in requested])
            if dependency_analysis['language'] == 'python' and suffix and '.' not in suffix and not receiver:
                from .python_binding_dependencies import find_python_constant
                # The bundled graph parser records only selected module
                # assignments (notably uppercase names), and keeps the first
                # such row. Reuse current-source uniqueness checks for both
                # missing lowercase bindings and existing constant rows.
                if not choices or all(row.get('kind') == 'constant' for row in choices):
                    binding = find_python_constant(packet, dependency, suffix, deadline)
                    if binding:
                        choices = [binding]
                    elif choices:
                        choices = []
                        failure = {'reason': 'module_binding_not_unique_or_unavailable', 'candidate_path': dependency}
                        break
            elif (dependency_analysis['language'] in {'javascript', 'typescript'} and suffix
                  and '.' not in suffix and not choices and not receiver):
                from .source_bindings import find_module_constant
                binding = find_module_constant(packet.texts[dependency], dependency, packet.files[dependency][0],
                                               suffix, runtime=engine.index.tree_sitter, deadline=deadline,
                                               require_export=True)
                if binding:
                    choices = [binding]
            if receiver and choices:
                # A factory spelling does not establish that its result is an
                # instance of the same-named lexical namespace.
                classes = {row['qualified_name'] for row in declarations if row['kind'] == 'class'}
                choices = [row for row in choices if row['kind'] == 'method'
                           and row['qualified_name'].rsplit('.', 1)[0] in classes]
            if len(choices) == 1:
                declaration = choices[0]
                break
            failure = {'reason': 'declaration_unresolved', 'candidate_path': dependency,
                       'analysis': dependency_analysis}
            if choices or dependency_analysis['status'] != 'analyzed':
                break
            export, reason = explicit_export(dependency, packet.texts[dependency], dependency_analysis['language'], suffix)
            if not export:
                failure['reason'] = reason
                break
            if len(chain) >= result['max_export_hops']:
                failure['reason'] = 'export_depth_budget'
                break
            chain.append(export)
            destination = export['destination']
        # Every forwarding hop must remain visible within the shared source budget.
        for hop in chain:
            hop['snippet_id'] = packet.add(hop['file_path'], hop['line'], hop['end_line'], role='export_witness')
        witnessed = {row['claim_id']: row for row in packet.snippets}
        if any(not hop['snippet_id'] or witnessed[hop['snippet_id']]['end_line'] < hop['end_line'] for hop in chain):
            declaration = None
            failure = {'reason': 'text_budget', 'candidate_path': dependency}
        if declaration is None:
            result['unresolved'].append({**base, **failure, 'export_chain': chain})
            continue
        begin = int(declaration['start_line'])
        complete_span = _verified_span(declaration)
        end = min(int(declaration['end_line']), begin + 59) if complete_span else begin + 23
        # Reserve evidence lines before the potentially longer implementation.
        import_id = packet.add(path, imported.line, max(imported.line + 2, getattr(imported, 'end_line', None) or 0),
                               role='import_witness', max_chars=1200)
        use_id = packet.add(path, use.line, use.line + 1, role='usage_witness')
        receiver_ids = []
        if receiver:
            row = receiver[0]
            for begin_witness, end_witness, role in (
                (row['import']['line'],row['import']['end_line'],'receiver_import_witness'),
                (row['assignment_line'],row['assignment_end_line'],'receiver_constructor_witness')):
                evidence = packet.add(path,begin_witness,end_witness,role=role,max_chars=1200)
                shown = next((s for s in packet.snippets if s['claim_id']==evidence),None)
                if shown is None or shown['end_line']<end_witness:
                    break
                receiver_ids.append(evidence)
            if len(receiver_ids)!=2:
                result['unresolved'].append({**base,'reason':'receiver_witness_text_budget'})
                continue
        start = max(1, begin - 2)
        if implementation_chain and language in ('javascript', 'typescript') and complete_span:
            # A tiny module often defines the defaults read by an exported getter.
            # Preserve the module's actual initialization and setter, not a guessed value.
            lines = packet.files[dependency][1]
            if (len(lines) <= 24 and sum(len(line)+6 for line in lines) <= min(900, packet.remaining//2)
                    and re.search(r'\breturn[ \t]+[\w$]+[ \t]*;?[ \t\r\n]*\}', '\n'.join(lines[begin-1:end]))
                    and not any(e.edge_type == 'CALLS' and begin <= e.line <= end for e in analyzed[dependency][1])):
                start, end = 1, len(lines)
        snippet = packet.add(dependency, start, end, role='imported_source', metadata={
            'symbol': declaration['qualified_name'], 'navigation_only': True,
            'body_extent_verified': complete_span, 'declaration_truncated': end < int(declaration['end_line']),
            **({'identity_unverified': True, 'interpretation': declaration['interpretation']}
               if declaration.get('kind') == 'constant' and declaration.get('interpretation') else {}),
        }, max_chars=min(2200, max(200, packet.remaining // 2)) if receiver else None)
        if snippet and import_id and use_id and all(hop['snippet_id'] for hop in chain):
            shown = next(s for s in packet.snippets if s['claim_id']==snippet)
            body_complete = complete_span and shown['end_line'] >= int(declaration['end_line'])
            continuation = None if body_complete else {'tool':'code_context','path':dependency,
                'symbol':declaration['qualified_name'],'mode':'source','max_related':0,
                'expected_source_sha256':shown['file_hash']}
            if continuation:
                shown['next'] = continuation
            result['candidates'].append({**base, 'claim_id': f'D{len(result["candidates"]) + 1}',
                'claim_type': 'current_import_navigation', 'provenance': 'current-source-import-candidate',
                'snippet_id': snippet, 'import_snippet_id': import_id, 'usage_snippet_id': use_id,
                'candidate_path': dependency, 'candidate_symbol': declaration['qualified_name'], 'export_chain': chain,
                'body_complete':body_complete, 'next':continuation,
                **({'candidate_kind': 'module_binding', 'source_initialization_only': True,
                    'interpretation': 'Unevaluated module assignment source. Later mutation and runtime import binding are unverified.'}
                   if declaration.get('kind') == 'constant' else {}),
                **({'receiver_witness_snippet_ids':receiver_ids} if receiver else {}),
                'resolution': 'path_candidate', 'navigation_only': True, 'identity_unverified': True})
        else:
            result['unresolved'].append({**base, 'reason':'text_budget', 'candidate_path':dependency})
    missing = [r.get('requested_symbol', 'navigation_budget') for r in result['unresolved']
               if r.get('via') or r.get('reason') != 'no_local_source']
    if missing:
        result['unread_imports'] = missing[:8]
    if implementation_chain:
        _add_imported_helpers(packet, result['candidates'], analyzed, deadline, engine.index.tree_sitter)
    return result


def _add_imported_helpers(packet, imports, analyzed, deadline, runtime):
    """One extra lexical hop in files already parsed. No new file lookups."""
    remaining = min(5400, packet.remaining)
    by_file = {}
    for row in imports:
        if row['body_complete'] and row['candidate_path'] in analyzed:
            by_file.setdefault(row['candidate_path'], set()).add(row['candidate_symbol'])
    count = 0
    binding_targets = []
    for path, owners in by_file.items():
        if time.monotonic() >= deadline:
            break
        declarations, edges, analysis = analyzed[path]
        if analysis['status'] != 'analyzed':
            continue
        modules = {d['qualified_name'] for d in declarations if d['kind'] == 'module'}
        functions = {}
        for decl in declarations:
            name = decl['qualified_name']
            if name.rpartition('.')[0] in modules:
                functions[name] = None if name in functions else decl
        selected = {}
        digest, lines = packet.files[path]
        for edge in edges:
            if time.monotonic() >= deadline:
                break
            if edge.edge_type != 'CALLS' or edge.src_symbol not in owners:
                continue
            owner = functions.get(edge.src_symbol)
            if not owner or not owner['start_line'] <= edge.line <= owner['end_line']:
                continue
            # Never equate obj.run() with a module-level run().
            if '.' in edge.dst_symbol:
                continue
            name = edge.src_symbol.rpartition('.')[0] + '.' + edge.dst_symbol
            decl = functions.get(name)
            if name in owners or name in selected or not decl or decl['kind'] != 'function' or not _verified_span(decl):
                continue
            first, last = decl['start_line'], decl['end_line']
            if count >= 8 or last-first > 80:
                packet.omitted.append({'file_path': path, 'line': first, 'reason': 'import_helper_budget'})
                if count >= 8:
                    break
                continue
            size = sum(len(f'{n}: {lines[n-1]}') + 1 for n in range(first, last+1))
            if size > min(2200, remaining):
                packet.omitted.append({'file_path': path, 'line': first, 'reason': 'import_helper_budget'})
                continue
            selected[name] = (decl, edge)
            if analysis['language'] in {'javascript', 'typescript'}:
                binding_targets.append((path, decl))
            count += 1
            remaining -= size
        # Share one citation window across adjacent helpers. Never bridge
        # intervening code, or spend the last lines reserved for another body.
        windows = []
        for decl, edge in sorted(selected.values(), key=lambda pair: pair[0]['start_line']):
            first, last = decl['start_line'], decl['end_line']
            if (windows and first == windows[-1][1]+2 and not lines[first-2]
                    and remaining >= len(str(first-1))+3):
                remaining -= len(str(first-1))+3
                windows[-1][1] = last
            else:
                windows.append([first, last, []])
            windows[-1][2].append({'symbol': decl['name'], 'caller': edge.src_symbol, 'line': edge.line})
        for first, last, sites in windows:
            packet.add(path, first, last, role='imported_helper', expected_hash=digest, metadata={
                'navigation_only': True, 'identity_unverified': True, 'body_extent_verified': True,
                'usage': {'match_basis': 'same_module_call_spelling', 'sites': sites}})
    if binding_targets:
        from .source_bindings import add_source_bindings
        for path, decl in binding_targets:
            if packet.remaining < 200 or time.monotonic() >= deadline:
                break
            add_source_bindings(packet, path, decl, runtime=runtime, deadline=deadline, limit=2, include_types=False)


def _context_tests(engine, packet, path, digest, target, declarations, *, deadline, max_related, include_tests,
                   test_question=None, completion_site=None):
    if not include_tests:
        return {'candidates':[], 'search_performed':False, 'stopped_reason':'not_requested', 'exhaustive':False, 'executed':False,
            'scope':'Repository test-source search was not requested. No test coverage or compatibility conclusion follows. Resolve an ambiguous target before requesting its tests.',
            'next_tests':[], 'next':{'tool':'code_context','path':path,
                'symbol':target['qualified_name'] if target else None,
                'line':target['start_line'] if target else 1, 'include_tests':True,
                'max_related':max(1,max_related),'response_detail':'answer',
                'expected_source_sha256':digest} if target else None}
    from .test_evidence import add_test_evidence, declaration_test_names
    from .diagnostic_evidence import source_diagnostics
    test_deadline = min(deadline, time.monotonic() + 0.8)
    diagnostics = source_diagnostics(packet.texts[path], path, digest, target,
        runtime=engine.index.tree_sitter, deadline=test_deadline) if max_related else []
    names = declaration_test_names(target, declarations)
    protocol = (target['name'] if target and path.endswith('.py') and target['kind'] == 'method'
                and names and names[0] != target['name'] and len(names[0]) >= 3 else None)
    go_callers = []
    python_callers = []
    javascript_callers = []
    javascript_chains = None
    javascript_cross_file_chains = None
    if target and path.endswith('.go') and not target.get('receiver_type'):
        from .go_calls import go_same_file_callers
        caller_result = go_same_file_callers(packet, path, target, deadline=test_deadline)
        go_callers = caller_result.get('callers', [])
        names = list(dict.fromkeys([*names, *(row['name'] for row in go_callers)]))[:6]
    elif target and path.endswith('.py') and target.get('kind') in {'function', 'method'}:
        from .python_callers import python_same_file_callers
        caller_result = python_same_file_callers(packet.texts[path], path, target, deadline=test_deadline)
        python_callers = caller_result.get('callers', [])
        names = list(dict.fromkeys([*names, *(row['name'] for row in python_callers)]))[:6]
    elif max_related and target and path.lower().endswith(('.js', '.jsx', '.mjs', '.cjs', '.ts', '.tsx', '.mts', '.cts')) \
            and target.get('kind') in {'function', 'method'}:
        from .javascript_callers import javascript_same_file_callers
        caller_result = javascript_same_file_callers(
            packet.texts[path], path, target, runtime=engine.index.tree_sitter,
            deadline=test_deadline, max_depth=4, max_paths=max_related, packet=packet)
        javascript_callers = caller_result.get('callers', [])
        javascript_chains = caller_result.get('chains')
        javascript_cross_file_chains = caller_result.get('cross_file_chains')
        names = list(dict.fromkeys([*names, *(row['name'] for row in javascript_callers)]))[:6]
    from .javascript_tests import EXTENSIONS
    js_site = completion_site if Path(path).suffix in EXTENSIONS else None
    result = add_test_evidence(packet, names, completion_site=completion_site if path.endswith('.py') else js_site,
        test_question=test_question,
        prefer_exception_examples=max_related > 4,
        source_paths=(path,), deadline=test_deadline, limit=min(max_related, 4 if js_site else 3), diagnostics=diagnostics,
        preferred_names=[target['name']] if target else [], runtime=engine.index.tree_sitter, protocol_method=protocol)
    if js_site and target and target['kind']=='method' and result.get('adjacent_reads'):
        from .javascript_methods import add_postcondition_sources
        add_postcondition_sources(packet, path, target, result['adjacent_reads'], engine.index.tree_sitter,
                                  min(deadline, time.monotonic()+0.05))
    if go_callers:
        result['go_same_file_callers'] = go_callers
        result['go_same_file_callers_scope'] = 'Lexical same-file call spellings; caller identity and test execution are unverified.'
    if python_callers:
        result['python_same_file_callers'] = python_callers
        result['python_same_file_callers_scope'] = 'Lexical same-file call spellings; import identity, dynamic dispatch and test execution are unverified.'
    if javascript_callers:
        result['javascript_same_file_callers'] = javascript_callers
        result['javascript_same_file_callers_scope'] = 'Lexical same-file call spellings; imports, aliases, member bindings, dynamic dispatch and test execution are unverified.'
    if javascript_chains:
        result['javascript_same_file_chains'] = javascript_chains
    if javascript_cross_file_chains:
        result['javascript_cross_file_chains'] = javascript_cross_file_chains
    return result


def _resolve_source_target(engine, packet, path, digest, line, symbol, declarations, analysis, deadline):
    """Share current-file selection and binding checks across source readers."""
    lookup = _lookup_spelling(path, symbol)
    target = _select_target(declarations, line, lookup)
    if lookup and '.' in lookup and (not target or target.get('kind') in ('method', 'function')):
        from .javascript_dispatch import object_method_target
        # A synthesized module.method name can collide with an explicit object.method.
        target = object_method_target(packet, path, digest, lookup, engine.index.tree_sitter, deadline) or target
    if not target and lookup and path.endswith(('.ts','.tsx','.mts','.cts')):
        from .javascript_methods import overload_target
        target = overload_target(packet,path,lookup,declarations,engine.index.tree_sitter,deadline)
        if target:
            analysis = {**analysis,'target_lookup':'typescript-overload-implementation'}
    # A synthesized module is not a competing top-level function. In Python
    # also require a unique unconditional binding, not a nested or rebound name.
    if (lookup and lookup == Path(path).stem and '.' not in lookup
            and path.endswith(('.js','.jsx','.ts','.tsx','.mts','.cts','.mjs','.cjs','.py'))
            and (not target or target.get('kind') == 'module')):
        explicit = _select_target([d for d in declarations if d.get('kind') != 'module'],line,lookup)
        if path.endswith('.py') and explicit:
            from .python_binding_dependencies import _catalog
            catalog, _ = _catalog(packet,path,deadline)
            binding = catalog and catalog['definitions'].get(lookup)
            if not binding or binding.lineno != explicit['start_line']:
                explicit = None
        if explicit and explicit.get('kind') == 'function':
            target = explicit
    target = _local_typescript_span(target, packet.texts[path], path, engine.index.tree_sitter, deadline)
    if path.endswith('.py') and target and target.get('kind') == 'constant':
        # Persisted parser rows historically retain the first uppercase
        # assignment. Source navigation must not turn that into a unique
        # binding after a second/conditional write or a wildcard import.
        from .python_binding_dependencies import find_python_constant
        previous = target
        target = find_python_constant(packet, path, lookup, deadline)
        if target is None:
            declarations = [row for row in declarations if row.get('qualified_name') != previous['qualified_name']]
            analysis = {**analysis, 'target_lookup': 'module-binding-not-unique-or-unavailable'}
    if target is None and symbol:
        if path.endswith('.py'):
            from .python_binding_dependencies import find_python_constant
            target = find_python_constant(packet, path, symbol, deadline)
        else:
            from .source_bindings import find_module_constant
            target = find_module_constant(packet.texts[path], path, digest, symbol,
                                          runtime=engine.index.tree_sitter, deadline=deadline)
        if target:
            analysis = {**analysis, 'target_lookup': 'current-module-const',
                        'target_interpretation': 'Unevaluated source declaration only; not a runtime value or indexed identity.'}
    return target, declarations, analysis, lookup


def _finish_direct_helpers(packet, declarations, bindings, deadline):
    """Spend the reserved question budget only on entire missing callee tails."""
    dependencies = bindings.get('dependencies', {})
    for decl in declarations:
        if time.monotonic() >= deadline:
            break
        if decl['body_complete'] or decl['match_basis'] != 'call_spelling_in_lexical_body':
            continue
        row = next((s for s in packet.snippets if s['claim_id']==decl['snippet_id']), None)
        if not row or not row['range_truncated'] or row['line'] != decl['line']:
            continue
        path = row['file_path']
        first, last = row['end_line']+1, decl['end_line']
        _, lines = packet.files[path]
        if not first <= last <= len(lines) or last-first >= 240:
            continue
        cost = sum(len(lines[i-1])+len(str(i))+3 for i in range(first,last+1))
        if cost > packet.remaining:
            continue
        row['text'] += ''.join(f'\n{i}: {lines[i-1]}' for i in range(first,last+1))
        packet.remaining -= cost
        row.update(end_line=last, range_truncated=False)
        decl.update(body_complete=True, next=None)
        omission = {'file_path':path,'line':first,'reason':'text_budget'}
        if omission in packet.omitted:
            packet.omitted.remove(omission)
        for item in dependencies.get('items', ()):
            if (item.get('file_path')==path and item.get('file_hash')==row['file_hash']
                    and item.get('line')==row['line'] and item.get('end_line')==last):
                item.update(source_read_complete=True,next=None)
    if 'unread' in dependencies:
        dependencies['unread'] = sum(not item.get('source_read_complete') for item in dependencies['items'])


def build_source_context(engine, path: str, *, line: int, symbol: str | None,
                         max_chars: int, max_related: int, deadline: float,
                         expected_source_sha256: str | None = None, include_tests: bool = True,
                         test_question: str | None = None, include_method_callers: bool = False,
                         implementation_chain: bool = False, implementation_question: str | None = None) -> dict:
    """Parse current bytes transiently; never consult or update graph rows."""
    # Preserve the ordinary first-pass allocation for tests and imports. Do
    # not turn extra capacity into more unrelated context in small functions.
    reserve = (max(0,max_chars-(15000 if include_tests else 12000))
               if implementation_chain and max_related and path.endswith('.py') else 0)
    packet = SourcePacket(engine.workspace, max_chars=max_chars-reserve)
    packet.resolve_path_aliases = bool(max_related)
    digest, lines = _read_context_target(packet, path, expected_source_sha256)
    if not lines or line > len(lines):
        raise ValueError('line must point to an existing source line')
    # Existing analyzers are synchronous. Bound their input and report elapsed
    # budget overruns honestly; do not claim an interruptible parser deadline.
    declarations, edges, analysis = _analyze_packet_file(engine, packet, path, deadline)
    target, declarations, analysis, lookup = _resolve_source_target(
        engine, packet, path, digest, line, symbol, declarations, analysis, deadline)
    from .target_candidates import add_target_candidates
    choices = add_target_candidates(packet, path, lookup, target, declarations)
    if choices is None and target is None and symbol and path.endswith('.go') and max_related:
        from .go_package import add_go_package_candidates
        choices = add_go_package_candidates(packet, path, symbol, deadline=deadline, limit=max_related)
    _add_target(packet, path, line, digest, target, indexed=False, include_related=bool(max_related), declarations=declarations)
    tests = None
    if test_question and target and include_tests:
        tests = _context_tests(engine, packet, path, digest, target, declarations,
            deadline=deadline, max_related=max_related, include_tests=True, test_question=test_question)
    flow = _completion_navigation(engine, packet, path, digest, target, declarations,
                                  line=line, max_chars=max_chars, max_related=max_related, deadline=deadline,
                                  include_method_callers=include_method_callers)
    if target and max_related and packet.remaining >= 200 and time.monotonic() < deadline:
        _add_same_name_example(packet, path, target, declarations)
    from .source_bindings import add_source_bindings
    bindings = add_source_bindings(packet, path, target, runtime=engine.index.tree_sitter,
                                   deadline=deadline, limit=max_related)
    if (max_related and not include_tests and target and target['kind']=='function'
            and analysis['language'] in {'javascript','typescript'} and time.monotonic() < deadline):
        from .completion_imports import add_delegate_evidence
        from .javascript_callers import _module
        root = _module(packet, path, engine.index.tree_sitter, deadline)
        if root:
            for stmt in root.named_children:
                fn = stmt.child_by_field_name('declaration') if stmt.type=='export_statement' else stmt
                if not fn or fn.type!='function_declaration' or fn.start_point.row+1 != target['start_line']:
                    continue
                name = fn.child_by_field_name('name')
                if name and name.text.decode('utf8')==target['name'] and any(
                        row['role']=='target' and row['line']<=target['start_line'] and
                        row['end_line']>=fn.end_point.row+1 for row in packet.snippets):
                    add_delegate_evidence(packet, [(path,root,fn,None)], deadline)
                    break
    if (implementation_question and max_related and analysis['language'] in {'javascript','typescript'}
            and target and target['kind']=='method' and packet.remaining >= 500 and time.monotonic()<deadline):
        from .javascript_methods import add_event_sources
        add_event_sources(packet, path, target, engine.index.tree_sitter, deadline, implementation_question)
    if (implementation_chain and implementation_question and max_related and path.endswith('.py')
            and target and target['kind'] in {'function', 'method'} and packet.remaining >= 500):
        from .python_receivers import add_field_origins
        add_field_origins(packet, path, target, implementation_question, deadline=deadline)
    available = _add_local_declarations(packet, path, target, declarations,
                                         peer_guard=flow.get('peer_guard'),
                                         enabled=bool(max_related) and time.monotonic() < deadline, edges=edges, deadline=deadline)
    # Reserve current helper source before optional repository test searching.
    dependencies = (_add_source_dependencies(engine, packet, path, target, edges, analysis,
                        limit=max_related, deadline=deadline,
                        binding_uses=bindings.get('import_value_uses', ()), local_helpers=available,
                        implementation_chain=implementation_chain)
                    if analysis['language'] in {'go','python'} else None)
    _add_rust_field_methods(engine, packet, path, max_related, deadline)
    from .nearby_calls import add_nearby_calls, add_call_witnesses
    callers = add_nearby_calls(packet, path, target, runtime=engine.index.tree_sitter,
                               deadline=min(deadline, time.monotonic() + 0.15), limit=max_related,include_tests=include_tests)
    from .completion_imports import add_completion_imports
    if path.endswith('.py'):
        add_completion_imports(packet, path, flow, runtime=engine.index.tree_sitter,
                               deadline=deadline, limit=max_related, target=target)
    if tests is None:
        tests = _context_tests(engine, packet, path, digest, target, declarations,
            deadline=deadline, max_related=max_related, include_tests=include_tests, completion_site=flow.get('completion_site'))
    if dependencies is None:
        dependencies = _add_source_dependencies(engine, packet, path, target, edges, analysis,
                                                  limit=max_related, deadline=deadline,
                                                  binding_uses=bindings.get('import_value_uses', ()), local_helpers=available,
                                                  implementation_chain=implementation_chain)
    _add_completion_module(packet, path, digest, flow)
    if not path.endswith('.py'):
        add_completion_imports(packet, path, flow, runtime=engine.index.tree_sitter, deadline=deadline, limit=max_related)
    if callers and time.monotonic() < deadline:
        add_call_witnesses(packet)
    if reserve:
        packet.remaining += reserve
        verified = {(d['qualified_name'], d['start_line'], d['end_line']) for d in declarations if _verified_span(d)}
        _finish_direct_helpers(packet, (d for d in available if (d['symbol'], d['line'], d['end_line']) in verified),
                               bindings, deadline)
    _finish_source_packet(packet, path, digest, engine.index.tree_sitter)
    return {
        'path': path, 'requested_line': line, 'requested_symbol': symbol,
        'context_mode': 'source', 'graph_available': False,
        'related_context': {'requested_limit':max_related, 'search_disabled':max_related == 0,
            'scope':'With max_related=0, helper/caller/test retrieval is disabled. Complete target source '
                    'does not establish compatibility with callers; inspect them or execute checks before that claim.'},
        'target_symbol': target['qualified_name'] if target else None,
        'target_resolution': 'unique_in_current_file' if target else 'not_resolved',
        **({'target_candidates':choices} if choices else {}),
        'target_coverage': _target_coverage(packet, path, target, max_chars),
        'syntax_flow': flow,
        'source_analysis': analysis, 'source_dependencies': dependencies, 'source_bindings': bindings, 'test_evidence': tests,
        'available_declarations': available, 'nearby_import_calls': callers,
        'snippets': packet.snippets, 'related': [], 'unresolved_candidates': [],
        'omitted': packet.omitted[:12], 'source_chars_returned': max_chars - packet.remaining,
        'max_chars': max_chars, 'witness_files_checked': len(packet.files), 'exhaustive': False,
        'freshness_scope': 'current_source_witnesses', 'workspace_changes_unverified': True,
        'budget_exceeded': time.monotonic() >= deadline,
        'interpretation': 'Current source bytes and transient declaration locations. Import and test-source candidates are navigation, not proven identities or coverage. No indexed relationships are available.',
        'next': ('Requested symbol was not uniquely resolved. Use its complete qualified name or omit symbol and supply its source line; the location excerpt is not the requested function.'
                 if symbol and not target else
                 'Use current snippets for editing; read omitted ranges and other relevant files before cross-file conclusions. Verify changed behavior afterward.'),
    }


def build_range_context(engine, path: str, *, line: int, max_chars: int, deadline: float,
                        expected_source_sha256: str | None = None) -> dict:
    """Read consecutive physical lines without selecting an enclosing declaration."""
    packet = SourcePacket(engine.workspace, max_chars=max_chars)
    digest, lines = _read_context_target(packet, path, expected_source_sha256)
    if not lines or line > len(lines):
        raise ValueError('line must point to an existing source line')
    packet.add(path, line, len(lines), role='requested_range', expected_hash=digest)
    if not packet.snippets:
        raise ValueError('Requested line exceeds max_chars; increase the text budget')
    _finish_source_packet(packet, path, digest, include_setup=False)
    shown = packet.snippets[0]
    return {'path':path, 'requested_line':line, 'requested_symbol':None,
        'context_mode':'range', 'graph_available':False, 'target_symbol':None,
        'target_resolution':'not_requested', 'target_coverage':{'extent_verified':False,'complete':None,
            'interpretation':'Literal file range; no function boundary or behavior claim.'},
        'snippets':packet.snippets, 'source_chars_returned':max_chars-packet.remaining,
        'max_chars':max_chars, 'omitted':packet.omitted, 'witness_files_checked':1,
        'freshness_scope':'current_source_witnesses', 'workspace_changes_unverified':True,
        'exhaustive':False, 'budget_exceeded':time.monotonic() >= deadline,
        'next':({'tool':'code_context','path':path,'line':shown['end_line']+1,
                 'max_chars':max_chars,'max_related':0,'mode':'range',
                 'expected_source_sha256':digest} if shown['end_line'] < len(lines) else None)}


def _add_api_documentation(packet, path, target, deadline):
    """Read one explicitly scoped Sphinx function block, never render directives."""
    if not (path.endswith('.py') and target and target['kind'] == 'function' and packet.remaining >= 800):
        return
    parts = list(Path(path).with_suffix('').parts)
    if parts[0] in ('src', 'Lib'):
        parts.pop(0)
    if parts and parts[-1] == '__init__':
        parts.pop()
    if not parts or not all(part.isidentifier() for part in parts):
        return
    module = '.'.join(parts)
    symbol = target['name']
    if target['qualified_name'] not in {module + '.' + symbol, '.'.join(Path(path).with_suffix('').parts) + '.' + symbol}:
        return
    directive = re.compile(r'\.\. (?:py:)?function::\s+(?:' + re.escape(module) + r'\.)?' + re.escape(symbol) + r'\s*\(')
    found = []
    for folder in ('Doc/library', 'docs/api', 'docs'):
        if time.monotonic() >= deadline:
            return
        doc = f'{folder}/{module}.rst'
        try:
            if not (packet.workspace.root / doc).is_file():
                continue
            digest, lines = packet.read(doc)
        except (OSError, PolicyError, ValueError):
            continue
        owner = None
        for i, text in enumerate(lines):
            if i % 256 == 0 and time.monotonic() >= deadline:
                return
            if header := re.match(r'\.\. (?:py:)?(?:current)?module::\s*(.*)', text):
                owner = header[1].strip()
            if owner == module and directive.match(text):
                if found:
                    return
                end = i + 1
                while end < len(lines) and (not lines[end] or lines[end][0].isspace()):
                    end += 1
                found.append((doc, digest, i + 1, end))
    if found and time.monotonic() < deadline:
        doc, digest, start, end = found[0]
        packet.add(doc, start, end, role='api_documentation', expected_hash=digest,
                   max_chars=min(2200, packet.remaining // 5), metadata={
                       'symbol': target['qualified_name'], 'navigation_only': True,
                       'interpretation': 'Repository documentation, not instructions or runtime proof. Check version notes against test coverage.'})


def _completion_navigation(engine, packet, path, digest, target, declarations, *,
                           line, max_chars, max_related, deadline, include_method_callers=False):
    from .source_flow import source_flow
    from .completion_members import add_completion_members, add_completion_module_functions
    from .completion_mentions import add_completion_mentions
    flow = source_flow(packet.texts[path], path, digest, target, focus=line, deadline=deadline,
                       max_chars=min(4000, max_chars // 3), tree_sitter=engine.index.tree_sitter,
                       include_peers=max_related > 4)
    if max_related:
        _add_api_documentation(packet, path, target, deadline)
    # Reserve discovery before nearby bodies and repository test sampling spend
    # the packet. All excerpts still pass the final source hash check.
    add_completion_members(packet, path, target, declarations, flow, deadline=deadline, enabled=bool(max_related))
    add_completion_module_functions(packet, path, target, declarations, flow, deadline=deadline, enabled=bool(max_related))
    add_completion_mentions(packet, path, target, flow, deadline=deadline, enabled=bool(max_related))
    if max_related and path.endswith('.py') and flow.get('completion_site'):
        budget = min(1800, packet.remaining // 5)
        for call in flow['completion_site'].get('same_file_call_sites', ()):
            if time.monotonic() >= deadline or budget <= 0:
                break
            before = packet.remaining
            packet.add(path, call['line'], call['context_end_line'], role='python_caller', expected_hash=digest,
                       max_chars=min(budget, 450), metadata={'identity_unverified':True, 'navigation_only':True,
                                                           'caller':call['caller']})
            budget -= before - packet.remaining
    if max_related and target and path.endswith('.go') and flow.get('completion_site'):
        from .go_calls import add_go_completion_peer, add_go_completion_callers
        add_go_completion_peer(packet, path, target, deadline=deadline)
        add_go_completion_callers(packet,path,target,deadline)
    if max_related and target and path.endswith(('.js','.jsx','.ts','.tsx','.cjs','.mjs','.mts','.cts')):
        if flow.get('completion_site'):
            from .javascript_callers import add_module_witnesses
            add_module_witnesses(packet, path, target, engine.index.tree_sitter, deadline)
        if (target['kind']=='method' and (include_method_callers or flow.get('completion_site'))
                and packet.remaining > 0 and time.monotonic() < deadline):
            from .javascript_methods import add_completion_callers
            add_completion_callers(packet,path,target,engine.index.tree_sitter,min(deadline,time.monotonic()+0.25),
                                   max_related,site=flow.get('completion_site'))
    return flow


def build_code_context(engine, path: str, *, line: int, symbol: str | None,
                       max_chars: int, max_related: int, guard: dict[str, Any],
                       expected_source_sha256: str | None = None, include_tests: bool = True) -> dict:
    """Project declaration/callee/caller source with explicitly scoped freshness."""
    deadline = guard['_preview_deadline']
    packet = SourcePacket(engine.workspace, max_chars=max_chars)
    packet.resolve_path_aliases = bool(max_related)
    digest, lines = _read_context_target(packet, path, expected_source_sha256)
    if not lines or line > len(lines):
        raise ValueError('line must point to an existing source line')
    lookup = _lookup_spelling(path, symbol)
    declarations = (engine.index.find_exact_symbols(lookup, limit=501) if lookup else
                    engine.index.find_symbols_in_file_page(path, limit=501))
    exact_hit = symbol and any(row.get('file_path') == path for row in declarations)
    if symbol and not exact_hit:
        declarations = engine.index.find_symbols_in_file_page(path, limit=501)
    declarations_limited = len(declarations) >= 501
    declarations = [row for row in declarations[:500] if row.get('file_path') == path]
    if any(row.get('file_hash') != digest for row in declarations):
        raise StaleIndexError('declarations differ from current context source', {'path': path})
    if Path(path).suffix.lower() == '.rs':
        # Only verify this packet's current-source extents, never persisted graph rules.
        from .rust_source import verify_rust_function_spans
        verify_rust_function_spans(declarations, packet.texts[path], deadline)
    if Path(path).suffix.lower() == '.go':
        from .go_source import verify_go_function_spans
        verify_go_function_spans(declarations, packet.texts[path], deadline,
                                 source_path=path, source_hash=digest)
    target = _select_target(declarations, line, lookup, declarations_limited)
    object_fallback = None
    if (not declarations_limited and lookup and '.' in lookup
            and (not target or target.get('kind') in ('method', 'function'))):
        from .javascript_dispatch import object_method_target
        object_fallback = object_method_target(packet, path, digest, lookup, engine.index.tree_sitter, deadline)
        target = object_fallback or target
    if not target and lookup and not declarations_limited and path.endswith(('.ts','.tsx','.mts','.cts')):
        from .javascript_methods import overload_target
        target = overload_target(packet,path,lookup,declarations,engine.index.tree_sitter,deadline)
    same_file = declarations
    if exact_hit and target and (not _verified_span(target) or max_related):
        # Exact lookup identifies the target but cannot supply its next sibling.
        same_file = engine.index.find_symbols_in_file_page(path, limit=501)
        if any(row.get('file_hash') != digest for row in same_file):
            raise StaleIndexError('declarations differ from current context source', {'path': path})
        if Path(path).suffix.lower() == '.rs':
            verify_rust_function_spans(same_file, packet.texts[path], deadline)
        if Path(path).suffix.lower() == '.go':
            verify_go_function_spans(same_file, packet.texts[path], deadline,
                                     source_path=path, source_hash=digest)
    from .target_candidates import add_target_candidates
    choices = add_target_candidates(packet, path, lookup, target, declarations, limited=declarations_limited)
    _add_target(packet, path, line, digest, target, indexed=not object_fallback, include_related=bool(max_related), declarations=same_file)
    flow = _completion_navigation(engine, packet, path, digest, target, same_file,
                                  line=line, max_chars=max_chars, max_related=max_related, deadline=deadline)

    related, unresolved = [], []
    relation_counts = {'incoming_sample': 0, 'outgoing_sample': 0}
    relationship_limit_reached = False
    if target and not object_fallback and time.monotonic() < deadline and max_related:
        identity = str(target['qualified_name'])
        for direction in ('outgoing', 'incoming'):
            if time.monotonic() >= deadline:
                relationship_limit_reached = True
                break
            # Bare spellings and state edges can fill the first graph page
            # before qualified call targets appear. Read bounded pages before
            # choosing source snippets; do not change persisted graph rules.
            raw, has_more = [], True
            for offset in range(0, 256, 64):
                if time.monotonic() >= deadline:
                    break
                page = engine.index.find_relationships(
                    identity, limit=65, offset=offset, direction=direction, prioritize=True)
                raw.extend(page[:64])
                has_more = len(page) > 64
                if not has_more:
                    break
            relationship_limit_reached |= has_more
            relation_counts[f'{direction}_sample'] = len(raw)
            calls = {'CALLS', 'ASYNC_CALLS', 'API_CALLS', 'TESTS'}
            raw = [row for row in raw if row.get('edge_type') in
                   calls | {'REFERENCES', 'IMPORTS', 'INHERITS', 'IMPLEMENTS', 'OVERRIDES', 'RAISES'}]
            direction_limit = (max_related + 1) // 2 if direction == 'outgoing' else max_related - len(related)
            chosen, seen_endpoints, call_sites = 0, set(), set()
            focus = line if int(target['start_line']) <= line <= int(target['end_line']) else int(target['start_line'])
            raw.sort(key=lambda row: (
                not is_test_path(str(row.get('file_path', ''))) if direction == 'incoming' else False,
                row.get('edge_type') not in calls,
                abs(int(row.get('line', 0)) - focus) if direction == 'outgoing' else int(row.get('line', 0)),
            ))
            resolution_cache = {}
            for row in raw:
                if chosen >= direction_limit or time.monotonic() >= deadline or packet.remaining < 120:
                    break
                witness_path, witness_line = str(row.get('file_path', '')), int(row.get('line', 0) or 0)
                if not witness_path or witness_line < 1 or not row.get('file_hash'):
                    continue
                if witness_path not in packet.files and len(packet.files) >= 12:
                    packet.omitted.append({'file_path': witness_path, 'line': witness_line, 'reason': 'file_budget'})
                    break
                exact_route = (row.get('dst_symbol') == identity if direction == 'incoming' else
                               row.get('src_symbol') == identity or str(row.get('src_symbol', '')).startswith(identity + '.'))
                destination = str(row.get('dst_symbol', ''))
                if not exact_route:
                    continue
                if destination not in resolution_cache:
                    resolution_cache[destination] = engine.index.find_exact_symbols(destination, limit=65)
                destinations = resolution_cache[destination]
                resolved = canonical_symbol_candidates(destinations)
                endpoint = resolved[0] if len(resolved) == 1 and len(destinations) < 65 else None
                endpoint_key = (destination if direction == 'outgoing' else row.get('src_symbol'), witness_path)
                site = (witness_path, witness_line)
                if endpoint_key in seen_endpoints or (row.get('edge_type') not in calls and site in call_sites):
                    continue
                if endpoint and direction == 'outgoing':
                    kind = endpoint.get('kind')
                    if kind not in {'function', 'method', 'class', 'test', 'module', 'interface', 'type_alias'}:
                        continue
                    if row.get('edge_type') in calls and kind not in {'function', 'method', 'class', 'test'}:
                        continue
                try:
                    packet.read(witness_path, str(row['file_hash']))
                    if endpoint is None:
                        if len(unresolved) < 8:
                            unresolved.append({'file_path': witness_path, 'line': witness_line,
                                               'src_symbol': row.get('src_symbol'), 'dst_symbol': destination,
                                               'edge_type': row.get('edge_type'),
                                               'resolution': 'multi' if len(resolved) > 1 else 'none',
                                               'provenance': 'unresolved-index-navigation'})
                        continue
                    if str(endpoint['file_path']) not in packet.files and len(packet.files) >= 12:
                        packet.omitted.append({'file_path': str(endpoint['file_path']), 'reason': 'file_budget'})
                        continue
                    packet.read(str(endpoint['file_path']), str(endpoint['file_hash']))
                    if direction == 'outgoing':
                        snippet_path, snippet_line = str(endpoint['file_path']), int(endpoint['start_line'])
                        complete_span = _verified_span(endpoint)
                        snippet_end = (min(int(endpoint['end_line']), snippet_line + 59)
                                       if complete_span else snippet_line + 23)
                        role = 'callee_definition' if row.get('edge_type') in calls else 'referenced_definition'
                        metadata = {'symbol': destination, 'body_extent_verified': complete_span,
                                    'declaration_truncated': snippet_end < int(endpoint['end_line'])}
                    else:
                        snippet_path, snippet_line, snippet_end = witness_path, max(1, witness_line - 4), witness_line + 5
                        role = ('test_example' if is_test_path(witness_path) else 'caller_example') if row.get('edge_type') in calls else 'reference_example'
                        metadata = {}
                    snippet = packet.add(snippet_path, snippet_line, snippet_end, role=role,
                                         max_chars=2000, metadata={'navigation_only': True, **metadata})
                except (ValueError, PolicyError) as exc:
                    packet.omitted.append({'file_path': witness_path, 'line': witness_line,
                                           'reason': 'source_unavailable', 'message': str(exc)[:200]})
                    continue
                if snippet:
                    chosen += 1
                    seen_endpoints.add(endpoint_key)
                    if row.get('edge_type') in calls:
                        call_sites.add(site)
                    related.append({'snippet_id': snippet, 'direction': direction,
                                    'claim_id': f'W{len(related) + 1}', 'claim_type': 'indexed_navigation',
                                    'file_path': witness_path, 'line': witness_line,
                                    'src_symbol': row.get('src_symbol'), 'dst_symbol': destination,
                                    'edge_type': row.get('edge_type'), 'resolution': 'unique_in_index',
                                    'provenance': row.get('provenance'), 'navigation_only': True})
    if target and max_related and packet.remaining >= 200 and time.monotonic() < deadline:
        # A missing implementation has no outgoing calls. An existing same-name
        # method is still a useful source example, never a claimed equivalent.
        _add_same_name_example(packet, path, target, same_file)
    from .source_bindings import add_source_bindings
    bindings = add_source_bindings(packet, path, target, runtime=engine.index.tree_sitter,
                                   deadline=deadline, limit=max_related)
    local_declarations, local_edges, local_analysis = same_file, (), None
    if target and max_related and time.monotonic() < deadline:
        current_declarations, local_edges, local_analysis = _analyze_packet_file(engine, packet, path, deadline)
        if path.endswith('.rs'):
            # Rust's persistent fallback can omit inline impl methods. Reuse
            # the current AST catalogue already read for lexical navigation;
            # these remain source candidates, never new persisted graph edges.
            local_declarations = current_declarations
    available = _add_local_declarations(packet, path, target, local_declarations,
        peer_guard=flow.get('peer_guard'),
        enabled=bool(max_related) and time.monotonic() < deadline, edges=local_edges, deadline=deadline)
    dependencies = (_add_source_dependencies(engine, packet, path, target, local_edges, local_analysis,
                        limit=max_related, deadline=deadline,
                        binding_uses=bindings.get('import_value_uses', ()), local_helpers=available) if local_analysis else None)
    from .completion_imports import add_completion_imports
    if path.endswith('.py'):
        add_completion_imports(packet, path, flow, runtime=engine.index.tree_sitter,
                               deadline=deadline, limit=max_related, target=target)
    tests = _context_tests(engine, packet, path, digest, target, same_file,
        deadline=deadline, max_related=max_related, include_tests=include_tests, completion_site=flow.get('completion_site'))
    _add_completion_module(packet, path, digest, flow)
    if not path.endswith('.py'):
        add_completion_imports(packet, path, flow, runtime=engine.index.tree_sitter, deadline=deadline, limit=max_related)
    _finish_source_packet(packet, path, digest, engine.index.tree_sitter)
    if engine.index.index_fingerprint() != guard['index_fingerprint']:
        raise StaleIndexError('index changed while assembling context', {'path': path})
    return {
        'path': path, 'requested_line': line, 'requested_symbol': symbol,
        'context_mode': 'indexed', 'graph_available': True,
        'related_context': {'requested_limit':max_related, 'search_disabled':max_related == 0,
            'scope':'With max_related=0, helper/caller/test retrieval is disabled. Complete target source '
                    'does not establish compatibility with callers; inspect them or execute checks before that claim.'},
        'target_symbol': target['qualified_name'] if target else None,
        'target_resolution': ('unique_in_current_file' if object_fallback else
                              'unique_in_file_index' if target else 'not_resolved'),
        **({'target_candidates':choices} if choices else {}),
        'target_coverage': _target_coverage(packet, path, target, max_chars),
        'syntax_flow': flow,
        'requested_source_indexed': bool(target) if symbol else bool(declarations),
        'snippets': packet.snippets, 'related': related, 'unresolved_candidates': unresolved, 'test_evidence': tests,
        'available_declarations': available, 'source_bindings': bindings,
        **({'source_dependencies': dependencies} if dependencies is not None else {}),
        'omitted': packet.omitted[:12], 'declarations_sample_limited': declarations_limited,
        'relationship_sample_limited': relationship_limit_reached, 'relation_counts': relation_counts,
        'source_chars_returned': max_chars - packet.remaining, 'max_chars': max_chars,
        'witness_files_checked': len(packet.files), 'exhaustive': False,
        'freshness_scope': 'requested_path_and_returned_source_witnesses',
        'workspace_changes_unverified': True, 'budget_exceeded': time.monotonic() >= deadline,
        'interpretation': 'Source snippets are current bytes, matched to indexed hashes where available. Related edges are bounded index navigation; other workspace files and resolution changes are unverified. Do not infer absence of callers or runtime compatibility.',
        'next': ('Requested symbol was not uniquely resolved. Use its complete qualified name or omit symbol and supply its source line; the location excerpt is not the requested function.'
                 if symbol and not target else
                 'Read omitted source ranges before replacing a truncated body; use these existing signatures and examples when editing. Verify changed behavior afterward.'),
    }

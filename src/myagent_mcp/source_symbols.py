"""Bounded declaration navigation from current bytes, without graph identities."""
from __future__ import annotations

from collections import Counter
import heapq
import os
from pathlib import Path
import re
import stat
import time

from myagent.code_index import CodeIndex
from myagent.errors import PolicyError
from .code_context import SourcePacket, _analyze_packet_file, _verified_span
from .guards import StaleIndexError


SHORT_DECLARATION_CHARS = 1600
SHORT_DECLARATION_LINES = 40
SHORT_DECLARATIONS = 2


def _declarations(engine, packet, path, deadline):
    # Called under source_lock after reading current bytes. Never cache discovery,
    # failed parses, time limits, or mutable source packets.
    cache = engine.python_declarations if path.endswith('.py') else None
    key = (path, packet.files[path][0])
    with engine.source_lock:
        if cache is not None and key in cache and time.monotonic()<deadline:
            cache.move_to_end(key)
            return cache[key]
        rows, _, analysis = _analyze_packet_file(engine, packet, path, deadline)
        if cache is not None and analysis['status']=='analyzed' and len(rows)<=256:
            cache[key] = rows, analysis
            if len(cache)>32:
                cache.popitem(last=False)
        return rows, analysis


def _add_literal_context(packet, path, queries, deadline):
    """Show nearby uses of undeclared names in one explicitly requested file."""
    names = [name for name in queries if re.fullmatch(r'[\w$]+(?:\.[\w$]+)*', name)]
    if not names:
        return
    pattern = re.compile(r'(?<![\w$])(?:' + '|'.join(map(re.escape, names)) + r')(?![\w$])')
    _, lines = packet.files[path]
    ranges = []
    for number, line in enumerate(lines, 1):
        if time.monotonic() >= deadline:
            return
        if not pattern.search(line):
            continue
        start, end = max(1, number - 12), min(len(lines), number + 24)
        if ranges and start <= ranges[-1][1] + 1 and end - ranges[-1][0] < 120:
            ranges[-1][1] = end
        elif len(ranges) < 4:
            ranges.append([start, end, number])
        else:
            break
    for index, (start, end, hit) in enumerate(ranges):
        # Never spend the entire excerpt on preceding lines and omit the match.
        budget = packet.remaining // (len(ranges) - index)
        if sum(len(lines[i-1]) + len(str(i)) + 3 for i in range(start, hit+1)) > budget:
            start = hit
        packet.add(path, start, end, role='literal_context', max_chars=budget,
                   metadata={'navigation_only': True, 'identity_unverified': True,
                             'interpretation': 'Text occurrence, possibly a comment, string or unrelated binding.'})


def _directory_priority(parent, name, relative):
    deferred, outside_source, depth, _ = parent
    deferred = deferred or name in {'test', 'tests', 'testing', 'spec', 'specs', '__tests__',
        'benches', 'benchmarks', 'examples', 'docs', 'doc', 'fixtures', '__fixtures__',
        '__snapshots__', 'testdata', 'template', 'templates'} or name.startswith('template-')
    outside_source = outside_source and name not in {'src', 'lib', 'pkg', 'app', 'internal'}
    return deferred, outside_source, depth+1, relative


def _paths(workspace, root, deadline, scan, *, go_module=False):
    """Stream entries; never materialize an unbounded workspace file list."""
    if root.is_file():
        if time.monotonic() >= deadline:
            scan['stopped_reason'] = 'time_budget'
            return
        scan['entries_seen'] += 1
        yield root.relative_to(workspace.root).as_posix(), root.stat().st_size
        return
    prefix = root.relative_to(workspace.root).as_posix()
    pending = [((False, True, 0, '' if prefix == '.' else prefix), root)]
    ignored = {name.casefold() for name in CodeIndex.IGNORED_DIRECTORIES}
    while pending:
        if time.monotonic() >= deadline:
            scan['stopped_reason'] = 'time_budget'
            return
        priority, folder = heapq.heappop(pending)
        prefix = priority[3] + '/' if priority[3] else ''
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    if time.monotonic() >= deadline or scan['entries_seen'] >= 20000:
                        scan['stopped_reason'] = 'time_or_entry_budget'
                        return
                    scan['entries_seen'] += 1
                    relative = prefix + entry.name
                    if workspace.is_protected(relative):
                        continue
                    try:
                        attrs = entry.stat(follow_symlinks=False)
                        if (stat.S_ISLNK(attrs.st_mode) or getattr(attrs, 'st_file_attributes', 0)
                                & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)):
                            continue
                        if stat.S_ISDIR(attrs.st_mode):
                            name = entry.name.casefold()
                            if go_module and (name in {'vendor', 'testdata'} or name.startswith('_')
                                              or os.path.isfile(os.path.join(entry.path, 'go.mod'))):
                                continue
                            if not (name.startswith('.') or name in ignored or name.endswith('.egg-info')):
                                heapq.heappush(pending, (_directory_priority(priority, name, relative), entry.path))
                        elif stat.S_ISREG(attrs.st_mode) and Path(entry.name).suffix.lower() in CodeIndex.EXTENSIONS:
                            if go_module:
                                yield relative, attrs.st_size, attrs.st_mtime_ns
                            else:
                                yield relative, attrs.st_size
                    except OSError:
                        scan['unreadable_entries'] += 1
        except OSError:
            scan['unreadable_entries'] += 1
        # A single global queue lets sibling packages reach their source before
        # an earlier package's templates/tests consume the complete file budget.
        # Deferred ancestry survives nested src/ directories. Nothing is excluded
        # by this ranking; the original entry/time/file limits still apply.


def _scope(workspace, path_prefix):
    if path_prefix is None or path_prefix == '.':
        prefix, root = '.', workspace.root
    else:
        prefix, root = workspace.require_readable(path_prefix)
        # require_readable resolves paths. Check the spelling as well so an
        # explicit scope cannot bypass discovery's no-symlink/reparse policy.
        spelled = workspace.root
        for part in Path(path_prefix).parts:
            spelled = spelled / part
            attrs = spelled.lstat()
            if (stat.S_ISLNK(attrs.st_mode) or getattr(attrs, 'st_file_attributes', 0)
                    & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)):
                raise ValueError('path_prefix cannot traverse symlinks or reparse points')
        if not root.is_dir() and not (root.is_file() and root.suffix.lower() in CodeIndex.EXTENSIONS):
            raise ValueError('path_prefix must be a repository-relative source file or directory')
    # An explicit prefix must not bypass the normal excluded-tree policy.
    if any(part.startswith('.') or part.casefold() in CodeIndex.IGNORED_DIRECTORIES
           or part.casefold().endswith('.egg-info') for part in Path(prefix).parts if part != '.'):
        raise ValueError('path_prefix is excluded from source discovery')
    return prefix, root


def _screen_text(workspace, entry, *, snapshot=False):
    """Only for entries yielded by _paths. Never accept unchecked caller input."""
    from myagent.workspace import decode_text
    from myagent.windows_file_path import opened_file_path, normalized_path

    path, size = entry
    if os.name == 'nt':
        absolute = workspace.root / path
    else:
        canonical, absolute = workspace.require_readable(path)
        if canonical != path:
            return None
    with absolute.open('rb') as handle:
        # Recheck the opened handle, including parent junction swaps.
        if os.name == 'nt' and opened_file_path(handle.fileno()) != normalized_path(str(absolute)):
            return None
        raw = handle.read(size + 1)
    if len(raw) != size:
        return None
    if snapshot:
        import hashlib
        return decode_text(raw), hashlib.sha256(raw).hexdigest()
    return decode_text(raw)


def _screen_entries(workspace, entries, leaf, deadline, scan, max_files, *, byte_limit=8_000_000, owner=None):
    """Screen small files in bounded batches. Only candidates need full source packets."""
    from concurrent.futures import ThreadPoolExecutor

    def screen(entry):
        path, size = entry
        if time.monotonic() >= deadline:
            return None
        try:
            text = _screen_text(workspace, entry)
            if text is None:
                return None
            folded = text.casefold()
            # A Python qualifier can come from a module path or an enclosing declaration.
            possible = not owner or not path.endswith('.py') or owner in folded or owner in path.casefold()
            return possible and leaf in folded, len(text.encode('utf8'))
        except (OSError, PolicyError, ValueError):
            return None

    scan['screened_files'] = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        while True:
            batch, size = [], 0
            for entry in entries:
                if entry[1] > 256000:
                    yield entry  # retain the normal size omission
                    continue
                if (scan['files_read'] + len(batch) >= max_files or
                        scan['decoded_utf8_bytes'] + size + entry[1] > byte_limit):
                    scan['stopped_reason'] = 'file_or_byte_budget'
                    break
                size += entry[1]
                batch.append(entry)
                if len(batch) == 64:
                    break
            if not batch:
                return
            # Finish the batch before parsing any hits. Worker lifetime and I/O
            # stay bounded even if the caller stops consuming the iterator.
            results = list(pool.map(screen, batch))
            for entry, result in zip(batch, results):
                if time.monotonic() >= deadline:
                    scan['stopped_reason'] = 'time_budget'
                    return
                if result is None:
                    scan['unreadable_entries'] += 1
                    scan['files_read'] += 1
                    scan['decoded_utf8_bytes'] += entry[1]
                elif result[0] or result[1] > 256000:
                    yield entry
                else:
                    scan['screened_files'] += 1
                    scan['files_read'] += 1
                    scan['decoded_utf8_bytes'] += result[1]
                if scan['decoded_utf8_bytes'] > byte_limit:
                    scan['stopped_reason'] = 'byte_budget'
                    return
            if scan['stopped_reason']:
                return


def source_symbols(engine, query, *, limit, path_prefix, max_files, deadline, additional_queries=(), paths=(), catalog=False,
                   declaration_scan=False, python_hits=None):
    workspace = engine.workspace
    prefix, root = _scope(workspace, path_prefix)
    scopes = list(dict.fromkeys(_scope(workspace, path) for path in paths)) if paths else [(prefix, root)]
    single_file = len(scopes) == 1 and scopes[0][1].is_file()
    if paths and any(not file.is_file() for _, file in scopes):
        raise ValueError('paths accepts source files only, not directories')
    scope_paths = list(dict.fromkeys(path for path, _ in scopes)) if paths else []
    packet = SourcePacket(workspace, max_chars=6000)
    packet.declarations_only = True
    scan = {'entries_seen': 0, 'files_read': 0, 'decoded_utf8_bytes': 0, 'files_analyzed': 0,
            'unreadable_entries': 0, 'stopped_reason': None}
    statuses = Counter()
    symbols, omitted, ranked = [], [], []
    observed_matches = 0
    queries = (query, *additional_queries)
    pools = [[] for _ in queries]
    observed_by_query = Counter()
    pool_limit = (2000 if catalog else 50) // len(queries)
    def matches_query(row, spelling):
        needle = spelling.casefold()
        return needle in row['name'].casefold() or needle in row['qualified_name'].casefold()

    def rank_for(row, spelling):
        name, qualified = row['name'], row['qualified_name']
        needle = spelling.casefold()
        tier = (0 if qualified == spelling else 1 if name == spelling else
                2 if qualified.casefold() == needle else 3 if name.casefold() == needle else
                4 if qualified.casefold().endswith('.' + needle) else 5)
        return tier, row['kind'] not in ('function','method','api_route','class'), row['file_path'], row['start_line'], qualified

    def rank(row):
        return min(rank_for(row, spelling) for spelling in queries)

    def retain(matches):
        # Divide the existing 50-row pool; duplicates of the first spelling
        # cannot evict all evidence for the other requested names.
        for index, spelling in enumerate(queries):
            selected = [row for row in matches if matches_query(row, spelling)]
            observed_by_query[spelling] += len(selected)
            choices = sorted([*pools[index], *selected], key=lambda row: rank_for(row, spelling))
            if scope_paths:
                # One high-fanout file must not consume every candidate for
                # another explicitly requested side of a comparison.
                per_file = max(1, pool_limit // len(scope_paths))
                by_file = [[row for row in choices if row['file_path'] == path][:per_file]
                           for path in scope_paths]
                choices = [rows[offset] for offset in range(max(map(len, by_file), default=0))
                           for rows in by_file if offset < len(rows)]
            pools[index] = choices[:pool_limit]
        result, seen = [], set()
        for offset in range(max(map(len, pools), default=0)):
            for pool in pools:
                if offset < len(pool):
                    row = pool[offset]
                    key = (row['file_path'], row['start_line'], row['qualified_name'])
                    if key not in seen:
                        seen.add(key)
                        result.append(row)
        return result
    # Qualified names include a synthetic module prefix absent from the file.
    leaves = [spelling.replace('::', '.').rsplit('.', 1)[-1].casefold() for spelling in queries]
    reserve = min(0.5, max(0.0, deadline-time.monotonic()) * 0.2) if additional_queries else 0.0
    scan_deadline = deadline-reserve
    if additional_queries:
        scan['evidence_reserve_seconds'] = round(reserve, 4)
    entries = (entry for _, scope_root in scopes
               for entry in _paths(workspace, scope_root, scan_deadline, scan))
    if declaration_scan and not additional_queries and not paths and not path_prefix:
        owner = query.rpartition('.')[0].rpartition('.')[2].casefold() if python_hits is None else ''
        entries = _screen_entries(workspace, entries, leaves[0], scan_deadline, scan, max_files, owner=owner)
    elif not paths and not single_file:
        from .retrieval import search
        now = time.monotonic()
        entries = search(workspace, entries, dict.fromkeys(leaves, 1), now+(scan_deadline-now)*0.65,
                         scan, limit=max_files)
    searched_paths = set()
    for path, size in entries:
        if time.monotonic() >= scan_deadline:
            scan['stopped_reason'] = 'analysis_budget'
            break
        if scan['files_read'] >= max_files or scan['decoded_utf8_bytes'] + size > 8_000_000:
            scan['stopped_reason'] = 'file_or_byte_budget'
            break
        if size > 256000 and not (catalog and path.endswith('.py')):
            statuses['file_size_budget'] += 1
            continue
        scan['files_read'] += 1
        try:
            digest, _ = packet.read(path)
            searched_paths.add(path)
            # Recheck the actual read size, not just enumeration-time metadata.
            actual = len(packet.texts[path].encode('utf-8'))
            scan['decoded_utf8_bytes'] += actual
            if (actual > 256000 and not (catalog and path.endswith('.py'))) or scan['decoded_utf8_bytes'] > 8_000_000:
                statuses['file_size_budget'] += 1
                if scan['decoded_utf8_bytes'] > 8_000_000:
                    scan['stopped_reason'] = 'byte_budget'
                    break
                continue
            text_lower = packet.texts[path].casefold()
            if not any(leaf in text_lower for leaf in leaves):
                continue
            if python_hits is not None and path.endswith('.py') and len(python_hits) < 32:
                python_hits[path] = digest
            if catalog and path.endswith('.py') and (not single_file or actual > 256000):
                from .retrieval import python_declarations
                declarations, analysis = python_declarations(path, packet.texts[path])
            else:
                declarations, analysis = _declarations(engine, packet, path, scan_deadline)
            scan['files_analyzed'] += 1
            statuses[analysis['status']] += 1
            if analysis['status'] != 'analyzed':
                if len(omitted) < 8:
                    omitted.append({'file_path': path, 'reason': analysis['status']})
                continue
            matches = [row for row in declarations if row['kind'] != 'module' and
                       any(matches_query(row, spelling) for spelling in queries)]
            if analysis['language'] == 'python' and not (catalog and not single_file):
                # Graph declarations omit many lowercase assignments. Reuse
                # code_context's bounded, unevaluated uniqueness checks rather
                # than reporting an empty lookup for a readable definition.
                from .python_binding_dependencies import find_python_constant
                for spelling in queries:
                    if any(row['name'] == spelling or row['qualified_name'] == spelling for row in matches):
                        continue
                    binding = find_python_constant(packet, path, spelling, deadline)
                    if binding is not None and not any(
                            row['qualified_name'] == binding['qualified_name'] for row in matches):
                        matches.append(binding)
            observed_matches += len(matches)
            if declaration_scan:
                scan['exact_matches'] = scan.get('exact_matches',0) + sum(
                    query in (row['name'],row['qualified_name']) for row in matches)
                if '.' in query:
                    scan['qualified_matches'] = scan.get('qualified_matches',0) + sum(
                        row['qualified_name'] == query or row['qualified_name'].endswith('.'+query)
                        for row in matches)
            ranked = retain([{**row, 'language': analysis['language']} for row in matches])
            if single_file and not matches:
                _add_literal_context(packet, path, queries, deadline)
        except (OSError, PolicyError, ValueError) as exc:
            scan['unreadable_entries'] += 1
            if len(omitted) < 8:
                omitted.append({'file_path': path, 'reason': type(exc).__name__})
        finally:
            # Retain only files needed by the bounded ranked pool. In particular,
            # early fuzzy matches must not consume the return limit or text budget
            # before a later exact declaration has been examined.
            retained = {row['file_path'] for row in ranked}
            retained.update(row['file_path'] for row in packet.snippets)
            for cached in list(packet.files):
                if cached not in retained:
                    packet.files.pop(cached, None)
                    packet.texts.pop(cached, None)
                    getattr(packet, '_python_binding_catalogs', {}).pop(cached, None)
    if catalog:
        scan['parse_errors'] = sum(count for status,count in statuses.items() if status != 'analyzed')
        scan['analysis_status_counts'] = dict(statuses)
        if observed_matches > min(2, limit):
            from .retrieval import catalog_page
            compact = [(r['file_path'],r['start_line'],r['name'],r['kind'],packet.files[r['file_path']][0]) for r in ranked]
            return catalog_page(engine,query,compact,scan,observed_matches,limit)
    text_omitted, expanded = 0, 0
    # Explicit multi-name source discovery deserves one complete short
    # declaration per requested spelling, while retaining the original two
    # declaration limit for ordinary searches. The shared 6000-char packet and
    # the outer 18KB MCP projection remain the hard bounds.
    short_declaration_limit = min(4, max(SHORT_DECLARATIONS, len(queries))) if additional_queries else SHORT_DECLARATIONS
    # Explicit multi-query prompts name the declarations to compare. Give
    # each one a larger bounded span before falling back to navigation-only;
    # the shared 6000-character packet remains the aggregate cap.
    declaration_char_limit = 3200 if additional_queries else SHORT_DECLARATION_CHARS
    declaration_line_limit = 64 if additional_queries else SHORT_DECLARATION_LINES
    if additional_queries and (scope_paths or root.is_file()):
        # Every numbered source line costs at least four characters. For an
        # explicitly selected file, let the actual text budget decide whether
        # a complete declaration fits, including functions with short lines.
        declaration_line_limit = declaration_char_limit // 4
    binding_targets = []
    for row in ranked[:min(limit, 50)]:
        path, digest = row['file_path'], packet.files[row['file_path']][0]
        start, end = row['start_line'], row['end_line']
        verified = _verified_span(row)
        # In an explicit batch, rank a declaration against the spelling that
        # actually matched it. Using only the primary query would demote an
        # exact additional query (for example the second method in a batch)
        # and incorrectly return only its three-line navigation excerpt.
        best_rank = min((rank_for(row, spelling)[0] for spelling in queries
                         if matches_query(row, spelling)), default=rank(row)[0])
        expand = (verified and best_rank <= 4 and row['kind'] in {'function', 'method', 'test', 'constant'}
                  and expanded < short_declaration_limit and 0 <= end - start < declaration_line_limit)
        if expand:
            lines = packet.files[path][1]
            chars = sum(len(f'{number}: {lines[number-1]}') + 1 for number in range(start, end + 1))
            expand = chars <= min(declaration_char_limit, packet.remaining)
        first = start
        documentation = row.get('source_documentation') if row['language'] == 'go' and verified else None
        if expand and documentation:
            doc_start = documentation['start_line']
            if 1 <= doc_start < start and documentation['end_line'] == start - 1:
                chars = sum(len(f'{number}: {lines[number-1]}') + 1 for number in range(doc_start, end + 1))
                if end - doc_start < declaration_line_limit and chars <= min(declaration_char_limit, packet.remaining):
                    first = doc_start
        claim = packet.add(path, first, end if expand else min(end, start + 2),
                           role='declaration_source' if expand else 'declaration_navigation', expected_hash=digest,
                           metadata={'navigation_only': True, 'identity_unverified': True,
                                     'body_extent_verified': verified})
        if claim is None:
            text_omitted += 1
            continue
        excerpt = next(s for s in packet.snippets if s['claim_id'] == claim)
        complete = verified and excerpt['line'] <= start and excerpt['end_line'] >= end
        expanded += int(expand and complete)
        symbols.append({key: row[key] for key in ('name', 'qualified_name', 'kind',
                        'file_path', 'start_line', 'end_line', 'provenance', 'language')})
        symbols[-1].update(file_hash=digest, snippet_id=claim, navigation_only=True,
            identity_unverified=True, declaration_syntax_verified=verified,
            declaration_read_complete=complete,
            name_match='exact' if any(row['name'] == spelling or row['qualified_name'] == spelling for spelling in queries) else
                       'case_insensitive_exact' if rank(row)[0] <= 3 else 'substring',
            next={'tool': 'code_context', 'path': path, 'line': row['start_line'],
                  'mode': 'source', 'expected_source_sha256': digest})
        if documentation:
            doc_complete = (excerpt['line'] <= documentation['start_line']
                            and excerpt['end_line'] >= documentation['end_line'])
            symbols[-1]['source_documentation'] = {**documentation, 'read_complete': doc_complete,
                'next': None if doc_complete else {'tool': 'code_context', 'path': path,
                    'line': documentation['start_line'], 'mode': 'range', 'max_related': 0,
                    'expected_source_sha256': digest}}
        if additional_queries:
            symbols[-1]['matched_queries'] = [spelling for spelling in queries if matches_query(row, spelling)]
        if row['provenance'] == 'python-ast-module-binding':
            # Line-only target selection uses graph declarations, which omit
            # this assignment. Preserve the spelling for the AST fallback.
            symbols[-1]['next']['symbol'] = row['qualified_name']
        if expand and complete and row['language'] in {'python', 'javascript', 'typescript', 'go'}:
            binding_targets.append((symbols[-1], row))
    # A same-file batch is usually a compact declaration comparison; keep its
    # source bodies together and defer helper expansion to an explicit follow-up.
    # A cross-file batch needs each file's direct premises (for example a
    # module constant used by the selected function) to remain understandable
    # in one request. Both paths stay within the shared packet and reply
    # budgets; this only chooses whether optional binding expansion is spent.
    binding_expansion_deferred = bool(additional_queries and
                                      len({row['file_path'] for row in symbols}) <= 1)
    if binding_expansion_deferred:
        binding_targets.clear()
    # Spend remaining evidence space after declaration selection. Reuse the
    # normal current-source dependency checks; never execute an initializer.
    for symbol, target in binding_targets:
        if target['language'] == 'go':
            from .discovery_imports import add_go_discovery_helpers
            symbol['binding_dependencies'] = add_go_discovery_helpers(engine, packet, target['file_path'],
                target, deadline=deadline)
            continue
        if target['language'] in {'javascript', 'typescript'}:
            from .discovery_imports import add_discovery_imports
            symbol['binding_dependencies'] = add_discovery_imports(engine, packet, target['file_path'],
                target, deadline=deadline)
            continue
        from .python_binding_dependencies import add_python_dependencies
        deps = add_python_dependencies(packet, target['file_path'], target, deadline=deadline,
            limit=2, visible_ranges=[(target['start_line'], target['end_line'])], max_chars=1000)
        symbol['binding_dependencies'] = {key: deps[key] for key in ('status', 'omitted', 'exhaustive')}
        symbol['binding_dependencies']['items'] = [
            {key: item[key] for key in ('name', 'line', 'end_line', 'status', 'depth', 'via',
                'source_read_complete', 'external_import', 'next') if key in item}
            for item in deps['items']]
    witnessed = {row['file_path'] for row in packet.snippets}
    for cached in list(packet.files):
        if cached not in witnessed:
            packet.files.pop(cached, None)
            packet.texts.pop(cached, None)
    # Hash-check supplied witnesses only. Source mode makes no repository-wide
    # freshness or completeness claim, including for no-match responses.
    for path, (expected, _) in packet.files.items():
        if workspace.hash_file(path, allow_missing=True) != expected:
            raise StaleIndexError('source changed during symbol discovery',
                                  {'path': path, 'reason': 'SOURCE_CHANGED_DURING_READ'})
    from .response_view import answer_context
    view = answer_context({'data': {'snippets': packet.snippets}, 'provenance': [], 'error': None},
                          workspace, compact=False)['data']
    for row in symbols:
        claim = row.pop('snippet_id')
        snippet = next(s for s in packet.snippets if s['claim_id'] == claim)
        row['source_id'] = next(key for key, value in view['sources'].items()
            if value['file_path'] == snippet['file_path'] and value['line'] == snippet['line']
            and value['end_line'] == snippet['end_line'])
        for item in row.get('binding_dependencies', {}).get('items', []):
            if 'snippet_ids' in item:
                excerpts = {s['claim_id']: s for s in packet.snippets}
                item['source_ids'] = list(dict.fromkeys(key for claim in item.pop('snippet_ids')
                    for key, source in view['sources'].items()
                    if source['file_path'] == excerpts[claim]['file_path']
                    and source['line'] == excerpts[claim]['line'] and source['end_line'] == excerpts[claim]['end_line']))
                continue
            item['source_ids'] = [key for key, source in view['sources'].items()
                if source['file_path'] == row['file_path'] and 'line' in item
                and source['line'] <= item['end_line'] and source['end_line'] >= item['line']]
    retry = None
    unanswered = [spelling for spelling in queries if not any(matches_query(row, spelling) for row in symbols)]
    if (unanswered and scan['files_read'] >= max_files and max_files < 1000
            and scan['stopped_reason'] == 'file_or_byte_budget'):
        retry = {'tool': 'find_symbols', 'query': unanswered[0], 'mode': 'source', 'limit': limit,
                 'max_files': min(1000, max(400, max_files * 4)), 'budget_seconds': 5.0}
        if len(unanswered) > 1:
            retry['additional_queries'] = unanswered[1:]
        if prefix != '.':
            retry['path_prefix'] = prefix
        if paths:
            retry['paths'] = scope_paths
    return {'query': query, 'query_mode': 'source', 'symbols': symbols, 'sources': view['sources'],
            'binding_expansion_deferred': binding_expansion_deferred,
            **({'path_coverage': [
                {'path': path, 'returned': sum(row['file_path'] == path for row in symbols),
                 'searched': path in searched_paths, 'exhaustive': False} for path in scope_paths]} if paths else {}),
            **({'queries': list(queries), 'query_coverage': [
                {'query': spelling, 'observed_matches': observed_by_query[spelling],
                 'returned': sum(matches_query(row, spelling) for row in symbols),
                 'exhaustive': False} for spelling in queries]} if additional_queries else {}),
            **({'next': retry, 'next_reason': 'Unanswered spellings remain at the file budget; widen those same queries, not their meaning. '
                'max_files counts searched files, not returned matches; continuation restores at least the normal 400-file budget.'}
               if retry is not None else {}),
            'citation_format': view['citation_format'], 'graph_available': False, 'exhaustive': False,
            'freshness_scope': 'current_source_witnesses', 'workspace_changes_unverified': True,
            'presentation': {'requested_limit': limit, 'returned': len(symbols),
                             'observed_matches': observed_matches, 'omitted_observed': observed_matches - len(symbols),
                             'ranked_pool_limit': pool_limit*len(queries), 'pool_truncated': any(observed_by_query[q] > pool_limit for q in queries),
                             'short_declarations_read': expanded,
                             'text_omitted': text_omitted, 'ranking': 'exact qualified/name before case-insensitive exact and substring'},
            'search': {**scan, 'path_prefix': None if paths else prefix,
                       **({'paths': scope_paths} if paths else {}),
                       'scope_kind': 'file_set' if paths else 'file' if root.is_file() else 'directory',
                       'max_files': max_files,
                       'analysis_status_counts': dict(statuses), 'omitted': omitted,
                       'traversal_finished': scan['stopped_reason'] is None,
                       'traversal_order': 'global directory priority: implementation, other, then test/docs/templates ancestry; shallow siblings first; root files first'},
            'budget_exceeded': time.monotonic() >= deadline,
            'interpretation': 'Literal case-insensitive declaration name/qualified-name search in bounded current source. '
                'Excluded trees and symlinks are not searched; gitignore is not interpreted. Regex parsers produce '
                'unverified candidates. Duplicate declarations/overloads remain separate; no graph identity or '
                'repository-wide absence is established. Exact Python module assignment lookups also use bounded '
                'unevaluated AST uniqueness checks. At most two exact short declarations include their analyzed '
                'span (40 lines/1600 numbered characters for ordinary searches; explicit multi-query source prompts may use up to 64 lines/3200 characters per target within the shared packet). declaration_read_complete covers that span only, '
                'not imports, external decorators, callers or runtime behavior. Short Python matches may include '
                'same-file binding_dependencies; short JS/TS matches may include bounded module const and named '
                'value-import helper witnesses; short Go matches may include bounded same-file and same-package '
                'helper source candidates. source_read_complete means definition text read, not runtime '
                'values or upstream completeness. Follow unread next entries; ambiguous bindings remain unresolved. '
                'Use path_prefix for a source file or directory and code_context '
                'with the supplied line/hash to inspect a candidate. Time budget is cooperative, not a hard parse timeout.'}

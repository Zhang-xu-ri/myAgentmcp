"""Start a source question without requiring the user to locate its code."""
import json
import re
import time
from pathlib import Path

from myagent.errors import PolicyError


_IDENTIFIER = re.compile(r'(?<![A-Za-z0-9_$])([A-Za-z_$][A-Za-z0-9_$]*(?:\.[A-Za-z_$][A-Za-z0-9_$]*)*)(?![A-Za-z0-9_$])')
_SOURCE_PATH = re.compile(r'(?<![A-Za-z0-9_.-])((?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.(?:go|rs|py|ts|tsx|js|jsx|mjs|cjs|rb|java|cc|cpp|h))(?![A-Za-z0-9_-]|\.(?=[A-Za-z0-9_-]))')
_SOURCE_DIR = re.compile(r'(?<![A-Za-z0-9_.-])((?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+)(?:\s*(?:中的|的|之)\s*|\s+(?:in|at)\s+)')
_SOURCE_FILE = re.compile(r'(?<![A-Za-z0-9_.-])([A-Za-z0-9_.-]+\.(?:go|rs|py|ts|tsx|js|jsx|mjs|cjs|rb|java|cc|cpp|h))(?![A-Za-z0-9_-]|\.(?=[A-Za-z0-9_-]))')
_URL = re.compile(r'[A-Za-z][A-Za-z0-9+.-]*://[^\s`<>]+')

# Tool-contract words in a question describe how to inspect the repository;
# they are not declarations to search for. Keeping them out of the literal
# query pool prevents them from evicting actual source names from the bounded
# initial packet.
_TOOL_WORDS = frozenset({
    'code_context', 'additional_symbols', 'additional_queries', 'response_detail',
    'max_chars', 'max_related', 'include_tests', 'expected_source_sha256',
    'target_coverage', 'targets', 'find_symbols', 'source', 'answer', 'compact',
    'full', 'auto', 'indexed', 'true', 'false',
})


def _without_urls(text):
    # Preserve offsets. A URI is neither a local path hint nor a dotted API.
    return _URL.sub(lambda match: ' ' * len(match[0]), text)


def _source_mentions(question):
    """Locate literal source spellings, including a bare repository filename."""
    normalized = _without_urls(question.replace('\\', '/'))
    mentions = [(match.start(1), match.end(1), match.group(1)) for match in _SOURCE_PATH.finditer(normalized)]
    covered = [(start, end) for start, end, _ in mentions]
    for directory in _SOURCE_DIR.finditer(normalized):
        if _SOURCE_FILE.fullmatch(directory.group(1).rsplit('/', 1)[-1]):
            continue
        following = normalized[directory.end():directory.end() + 80]
        file_match = _SOURCE_FILE.search(following)
        if file_match:
            end = directory.end() + file_match.end()
            mentions.append((directory.start(), end, directory.group(1) + '/' + file_match.group(1)))
            covered.append((directory.start(), end))
    for match in _SOURCE_FILE.finditer(normalized):
        if not any(start <= match.start(1) and match.end(1) <= end for start, end in covered):
            mentions.append((match.start(1), match.end(1), match.group(1)))
    return sorted(mentions)


def _question_paths(engine, question):
    """Resolve bounded literal mentions without silently choosing an alias."""
    spellings = list(dict.fromkeys(spelling for _, _, spelling in _source_mentions(question)))
    matches, paths = [], []
    for spelling in spellings[:4]:
        found = []
        # A real exact path takes precedence over inferred layout prefixes.
        for candidate in [spelling, 'src/' + spelling, 'crates/' + spelling, 'packages/' + spelling]:
            try:
                relative, absolute = engine.workspace.require_readable(candidate)
            except (OSError, PolicyError, ValueError):
                continue
            if str(relative).replace('\\', '/') == candidate.replace('\\', '/') and absolute.is_file():
                found.append(str(relative).replace('\\', '/'))
                if candidate == spelling:
                    break
        matches.append({'spelling': spelling, 'paths': found,
                        'status': 'ambiguous' if len(found) > 1 else 'resolved' if found else 'unavailable'})
        paths.extend(found)
    paths = list(dict.fromkeys(paths))
    ambiguous = any(row['status'] == 'ambiguous' for row in matches)
    return paths[:4], {'status': 'ambiguous' if ambiguous else 'multiple' if len(paths) > 1 else
                      'unique' if paths else 'unavailable' if spellings else 'not_mentioned',
                      'mentions': matches, 'omitted_mentions': max(0, len(spellings)-4),
                      'omitted_paths': max(0, len(paths)-4)}


def _field_module(workspace, question, deadline):
    """Resolve a named Python module only after a complete, unambiguous path scan."""
    match = re.search(r'(?<![\w./])`?([A-Za-z_]\w*)`?\s*(?:模块\s*)?(?:里的?|中的?|的)\s*`?([A-Za-z_]\w*)`?',
                      question, re.ASCII)
    if not match or match[1] == match[2]:
        return None
    from .source_focus import eligible
    from .source_symbols import _paths
    scan = {'entries_seen': 0, 'unreadable_entries': 0, 'stopped_reason': None}
    filename = match[1] + '.py'
    candidate = None
    for path, _ in _paths(workspace, workspace.root, deadline, scan):
        if Path(path).name == filename and eligible(path):
            if candidate is not None:
                return None
            candidate = path
    if candidate and not scan['stopped_reason'] and not scan['unreadable_entries']:
        return candidate, match[2]


def _initial_discovery(engine, question, path, symbol=None, *, paths=(), declaration_scan=False, python_hits=None,
                       budget_seconds=5):
    # Use a literal spelling supplied by the user, not a guessed semantic
    # translation or a model call. Ordinary words remain a normal discovery task.
    # Dotted filenames are paths, not qualified declarations. Mask their spans
    # before collecting names; preserve offsets for literal backtick checks.
    identifiers = list(_without_urls(question))
    normalized = _without_urls(question.replace('\\', '/'))
    for pattern in (_SOURCE_PATH, _SOURCE_FILE):
        for match in pattern.finditer(normalized):
            start, end = match.span(1)
            identifiers[start:end] = ' ' * (end-start)
    masked = ''.join(identifiers)
    if question and not (path or paths or symbol or declaration_scan or _source_mentions(question)):
        started = time.monotonic()
        target = _field_module(engine.workspace, masked, started + min(1.2, budget_seconds * 0.4))
        if target:
            from .source_focus import field_evidence
            module, field = target
            try:
                content = field_evidence(engine.workspace, [field], [module], started + budget_seconds,
                    inspect_fields=True, prefer_writes=bool(re.search(r'赋值|写入|更新', masked)))
            except (PolicyError, OSError, ValueError):
                content = None
            if content and content.get('field_syntax'):
                return content
        budget_seconds = max(0.1, budget_seconds - (time.monotonic() - started))
    def call_spelling(match):
        # Literal name(...) syntax, not natural-language intent or binding.
        # Exclude Go slice conversions and path tails such as []byte(...).
        return ((match.start() == 0 or masked[match.start()-1] not in ']/\\')
                and re.match(r'[ \t]*\(', question[match.end():]) is not None)

    matches = [match for match in _IDENTIFIER.finditer(masked)
        if len(match[1]) <= 120 and ('.' in match[1] or '_' in match[1] or re.search(r'[a-z][A-Z]', match[1])
            or call_spelling(match)
            or (match.start() > 0 and question[match.start()-1] == '`'
                and match.end() < len(question) and question[match.end()] == '`'))]
    # An explicitly qualified spelling such as Result.Int must not lose to
    # an incidental mixed-case token such as NaN. This ranks literal syntax;
    # it does not claim to interpret arbitrary natural-language exclusions.
    matches.sort(key=lambda match: (0 if '.' in match[1] else 1 if call_spelling(match) else 2, match.start()))
    literal_names = [match[1] for match in matches
                     if match[1].casefold() not in _TOOL_WORDS]
    # A hint names a search, not a proven declaration. Read current source for
    # it just as for literal question names; preserve all ambiguous results.
    hint = symbol.strip() if symbol is not None else ''
    queries = list(dict.fromkeys(([hint] if hint and len(hint) <= 120 else []) + literal_names))[:4]
    field_question = path and path.endswith('.py') and not paths and not declaration_scan and re.search(
        r'条件|字段|赋值|写入|读取|传入|取值|更新|\b(?:field|assigned|assignment|written|writes?|set|passed)\b',
        masked, re.IGNORECASE)
    if field_question:
        # A single-word field can be a real identifier, even without snake/camel case.
        chinese = re.search('[一-鿿]', masked)
        plain = [m[1] for m in _IDENTIFIER.finditer(masked) if len(m[1]) <= 100 and
                 m[1].isidentifier() and m[1].casefold() not in _TOOL_WORDS and
                 (chinese or masked[max(0, m.start()-1):m.start()] == '`'
                  or re.search(r'\b(?:field|is|was)\s+$',masked[max(0,m.start()-32):m.start()],re.IGNORECASE))]
        queries = list(dict.fromkeys([*queries, *plain]))[:8]
    if not queries:
        return None
    query = queries[0]
    if path and not paths and not declaration_scan and question:
        from .source_focus import eligible, field_evidence

        # A module name can qualify every declaration. Search the other named
        # fields in the actual file before falling back to declaration navigation.
        writes = re.search(r'赋值|写入|更新|\b(?:assigned|assignment|written|writes?|set)\b', masked, re.IGNORECASE)
        qualified_field = writes or re.search(r'字段|条件|\bfield\b', masked, re.IGNORECASE)
        fields = [q for q in queries if q != Path(path).stem and
                  ((q.isidentifier() and ('_' in q or field_question)) or
                   (field_question and qualified_field and all(s.isidentifier() for s in q.split('.'))))]
        if fields and eligible(path):
            try:
                evidence = field_evidence(engine.workspace, fields, [path], time.monotonic()+min(0.8, budget_seconds),
                                          inspect_fields=bool(field_question), prefer_writes=bool(writes))
            except (PolicyError, OSError, ValueError):
                evidence = None
            if evidence and (evidence.get('field_syntax') or not any(s.get('symbol') in fields for s in evidence['sites'])):
                return evidence
    # A single located implementation can use the existing bounded dependency
    # reader directly. Don't turn comparisons or caller queries into a guess.
    want_tests = bool(re.search(r'测试|用例|断言|\b(?:tests?|specs?|assertions?)\b', masked, re.I))
    implementation = (len(queries) == 1 and not paths and not declaration_scan
            and (want_tests or re.search(r'如何|怎样|怎么|为什么|调用链|依赖|执行流程|'
                          r'\b(?:how|why|call chain|dependencies|control flow)\b', masked, re.I)))
    def read_implementation(path, seconds, digest=None):
        from .function_prompt import implementation_budget, workspace_context
        packet = workspace_context(engine, path, symbol=query, mode='source',
                                   response_detail='answer', include_tests=want_tests,
                                   test_question=question if want_tests else None,
                                   max_chars=implementation_budget(path,want_tests),
                                   budget_seconds=min(2, seconds), expected_source_sha256=digest,
                                   implementation_chain=True, implementation_question=question)
        if (packet.get('error') or {}).get('code') == 'SOURCE_CHANGED':
            return {'query': query, 'sources': {}, 'initial_discovery_error': packet['error'],
                    'exhaustive': False}
        context = packet.get('data') or {}
        if context.get('target_resolution') == 'unique_in_current_file' and context.get('sources'):
            return {**context, 'query': query, 'query_mode': 'implementation_context'}
    if path and implementation:
        if context := read_implementation(path, budget_seconds):
            return context
    from .services import find_symbols
    # This is a server-side prompt provider, not a find_symbols MCP reply.
    # Applying the MCP tool's dual content/structuredContent wire budget here
    # duplicated the same JSON and dropped the fourth requested declaration
    # before the model saw it. Keep the service's own bounded source scan
    # (query/file/time/text limits), but retain its single prompt payload.
    deadline = time.monotonic() + budget_seconds
    envelope = find_symbols(engine, query, mode='source',
        path_prefix=path, limit=4, max_files=4096 if declaration_scan else 400, budget_seconds=budget_seconds,
        **({'_declaration_scan':True} if declaration_scan else {}),
        **({'_python_hits':python_hits} if python_hits is not None else {}),
        **({'paths': paths} if paths else {}),
        **({'additional_queries': queries[1:]} if len(queries) > 1 else {}))
    # Initial failure is visible navigation state, never fabricated evidence.
    if envelope['error']:
        return {'sources': {}, 'query': query, 'query_mode': 'source',
            **({'queries': queries} if len(queries) > 1 else {}),
            'initial_discovery_error': envelope['error'], 'exhaustive': False}
    initial = envelope['data']
    if not path and not paths and not declaration_scan and question and not initial.get('symbols'):
        fields = [q for q in queries if q.isidentifier() and '_' in q]
        if fields and deadline-time.monotonic() > 0.2:
            from .source_focus import field_evidence
            if evidence := field_evidence(engine.workspace, fields, (), deadline):
                return evidence
    if implementation and not path and deadline - time.monotonic() >= 0.25:
        from .source_answer import searched_function
        row = searched_function(initial, query)
        if row and row['language'] in ('javascript', 'typescript') and row['kind'] in ('function', 'method'):
            if context := read_implementation(row['file_path'], deadline-time.monotonic(), row['file_hash']):
                return {**context, 'search': initial['search']}
    return initial


def _named_file_evidence(workspace, paths):
    from myagent.code_index import CodeIndex
    from .code_context import SourcePacket
    from .response_view import answer_context

    packet = SourcePacket(workspace, max_chars=12_000)
    per_file = min(6000, packet.remaining // len(paths))
    for path in paths:
        if Path(path).suffix.lower() not in CodeIndex.EXTENSIONS:
            continue
        try:
            _, absolute = workspace.require_readable(path)
            if absolute.stat().st_size > 6000:
                packet.omitted.append({'file_path': path, 'reason': 'file_size_budget'})
                continue
            _, lines = packet.read(path)
            packet.add(path, 1, len(lines), role='requested_file', max_chars=per_file)
        except (OSError, ValueError, PolicyError):
            packet.omitted.append({'file_path': path, 'reason': 'unavailable'})
    return answer_context({'data': {'snippets': packet.snippets, 'omitted': packet.omitted},
                           'error': None, 'provenance': []}, workspace, compact=False)['data']


def _lookup_request(question, symbol):
    from .source_answer import source_intent
    if len(question) > 500:
        return None, None
    if symbol is not None:
        return symbol, source_intent(question, symbol)
    names = dict.fromkeys(_IDENTIFIER.findall(question))
    if len(names) > 8:
        return None, None
    for name in names:
        if len(name) <= 120 and (intent := source_intent(question, name, require_name=True)):
            return name, intent
    return None, None


def source_question(engine, question, path=None, symbol=None, cursor=None):
    """Serve the same checked evidence to clients that only discover tools."""
    from .source_answer import LocalAnswer
    from .envelope import fail, ok, provenance_bundle
    request = {'question':question,'path':path,'symbol':symbol}
    if (cursor is None and isinstance(question,str) and len(question.encode('utf8')) <= 64000
            and (symbol is None or isinstance(symbol,str) and symbol.strip() and len(symbol)<=1000)
            and (path is None or isinstance(path,str) and path.strip() and len(path)<=500)):
        from .workflow_search import workflow, workflow_terms
        terms = workflow_terms(question,symbol)
        if terms:
            if len(question)<=2000:
                from .services import investigate_change_packet
                return investigate_change_packet(engine,requirement=question,source_path=path,source_symbol=symbol)
            result = workflow(engine,question,terms,[path] if path else [])
            if result is not None:
                return result
    page = 0
    if isinstance(cursor, str) and cursor.startswith('sites1.'):
        from .parameter_flow import caller_page
        from .guards import StaleIndexError
        token, _, number = cursor.rpartition('.')
        state = engine.get_continuation_token(token) if re.fullmatch(r'sites1\.[a-f0-9]{32}', token) else None
        if (not state or state['request'] != request or not re.fullmatch('[1-9][0-9]?',number)
                or int(number)*8 >= len(state['batch']['calls'])):
            return fail('INVALID_ARGUMENT','Caller page expired or does not match this question.')
        try:
            result = caller_page(engine, state['batch'], int(number))
        except (OSError, PolicyError, StaleIndexError, ValueError):
            return fail('SOURCE_CHANGED', 'Source changed during the question. Read it again.')
        if not result:
            return fail('SOURCE_UNAVAILABLE','Cannot cite the requested page within the source budget.')
        data = dict(result.evidence)
        data['answer'] = data.pop('answer_markers')
        data['status'] = 'local_answer'
    elif cursor is not None:
        state = engine.get_continuation_token(cursor) if isinstance(cursor,str) and cursor.startswith('calls1.') else None
        if not state or state['request'] != request:
            return fail('INVALID_ARGUMENT','Caller page expired or belongs to a different question. Restart the query.')
        data, page = state['data'], state['page']
    elif isinstance(result := repository_question(engine, **request, allow_local=True, paged=True), LocalAnswer):
        data = dict(result.evidence)
        data['answer'] = data.pop('answer_markers', result.text)
        data['status'] = 'local_answer'
    else:
        _, separator, raw = result.rpartition('\nSource evidence:\n')
        if not separator:
            return fail('SOURCE_UNAVAILABLE', 'No source evidence packet was available')
        data = json.loads(raw)
        if (data.get('initial_discovery_error') or {}).get('code') == 'SOURCE_CHANGED':
            return fail('SOURCE_CHANGED', 'Source changed during the question. Read it again.')
        data['status'] = 'evidence_only' if data.get('sources') else 'needs_lookup'
        if data.get('field_syntax') and data.get('answer'):
            data['status'] = 'local_answer'
        sites = data.get('sites', []) if data.get('query_mode') == 'content' else data.get('symbols', [])
        owners = {(r.get('symbol') or r.get('name'), r.get('file_path') or data['sources'].get(r.get('source_id'), {}).get('file_path')) for r in sites}
        if len(owners) == 1 and data.get('sources'):
            from .prompt_references import supplement_current
            supplement_current(engine, data, *next(iter(owners)), seconds=0.28, chars=2200)
    sources = data.get('sources', {})
    versions = {(s['file_path'],s['file_hash']) for s in sources.values()}
    if cursor is None and '_site_batch' in data:
        versions.update(data['_site_batch']['hashes'].items())
    for path, digest in versions:
        try:
            current = engine.workspace.hash_file(path)
        except (OSError, PolicyError):
            current = None
        if current != digest:
            return fail('SOURCE_CHANGED', 'Source changed during the question. Read it again.')
    if batch := data.pop('_site_batch', None):
        lookup = data['caller_lookup']
        if lookup['has_more']:
            if cursor is None:
                token = engine.issue_continuation_token({'request':request,'batch':batch},prefix='sites1.')
            data['next'] = {'tool':'source_question','arguments':dict(request,cursor=f"{token}.{lookup['page']}")}
    if pages := data.get('_caller_pages'):
        if page+1 < len(pages):
            token = engine.issue_continuation_token({'request':request,'data':data,'page':page+1},prefix='calls1.')
            data['next'] = {'tool':'source_question','arguments':dict(request,cursor=token)}
        data.pop('_caller_pages')
        data['answer'] = pages[page]
        used = set(re.findall(r'\[(S[0-9a-f]{16}):',data['answer']))
        data['sources'] = sources = {key:row for key,row in sources.items() if key in used}
        lookup = data['caller_lookup']
        total = lookup['sites']
        lookup.update(page=page+1,sites=min(8,total-page*8),observed_sites=total,has_more=page+1<len(pages))
    data.update(exhaustive=False, model_calls=0)
    witnesses, meta = provenance_bundle(sources)
    return ok(data, witnesses, provenance_meta=meta)


def _caller_clause(question, symbol):
    """Recognize a single caller question embedded in a broader request."""
    from .parameter_flow import parameter_subject
    if len(question)>2000:
        return None
    found = set()
    for part in re.split(r'[。？?！!，,；;\n]',question):
        subject = parameter_subject(part,symbol)
        if subject and subject[1] is None:
            found.add(subject)
    if len(found)==1:
        return found.pop()


def repository_question(engine, question, *, path=None, symbol=None, allow_local=False, paged=False):
    if not isinstance(question, str) or not question.strip() or len(question.encode('utf-8')) > 64000:
        raise ValueError('question must contain nonempty text of at most 64 KiB')
    if symbol is not None and (not isinstance(symbol, str) or not symbol.strip() or len(symbol) > 1000):
        raise ValueError('symbol hint must be a nonempty string of at most 1000 characters')
    if path is not None:
        if not isinstance(path, str) or len(path) > 500:
            raise ValueError('path hint must be a repository-relative source file')
        path, absolute = engine.workspace.require_readable(path)
        if not absolute.is_file():
            raise ValueError('path hint must be a source file, not a directory')
    if allow_local and len(question)<=500:
        coverage = re.fullmatch(r'\s*(?:请问\s*)?哪些测试(?:覆盖|执行到|进入)了?\s*`?([a-zA-Z_]\w*(?:\.\w+)*)`?(?:\(\))?[？?。]?\s*', question)
        state = re.fullmatch(r'\s*(?:请问\s*)?`?([a-zA-Z_]\w*(?:\.\w+)*)`?(?:\(\))?\s*会(?:不会)?(?:原地)?修改输入(?:参数)?吗?[？?。]?\s*', question)
        if (match := coverage or state) and symbol in (None,match[1]) and (not path or path.endswith('.py')):
            from .paired_tests import observed_tests
            if answer := observed_tests(engine, path, match[1], input_state=bool(state)):
                return answer
        write = re.fullmatch(r'\s*(?:请问\s*)?(?:哪些(?:函数|方法)|谁)会?给\s*`?([a-zA-Z_][a-zA-Z_0-9]{0,119})`?\s*赋值[？?。]?\s*', question)
        if write and symbol in (None,write[1]) and (not path or path.endswith('.py')):
            from .source_answer import attribute_assignments
            if answer := attribute_assignments(engine,path,write[1]):
                return answer
    name, intent = _lookup_request(question, symbol)
    from .parameter_flow import parameter_prompt, parameter_subject
    subject = parameter_subject(question, symbol) if not intent else None
    from .javascript_parameters import order_subject, flow_prompt
    from .javascript_tests import EXTENSIONS
    order = order_subject(question, symbol) if not (subject or intent) else None
    from .paired_tests import option_lookup, exception_subject, observed_exceptions
    exception_name = exception_subject(question, symbol)
    if allow_local and path and exception_name:
        if answer := observed_exceptions(engine, path, exception_name, question):
            return answer
    if path and (intent or subject or exception_name or (order and path.endswith(tuple(EXTENSIONS))) or (symbol and option_lookup(question))):
        from .function_prompt import function_question
        return function_question(engine, path, name if intent else subject[0] if subject else exception_name or order or symbol,
                                 question, allow_local=allow_local, paged=paged)
    paths, resolution = ([path], {'status': 'explicit_hint'}) if path else _question_paths(engine, question)
    discovered_path = paths[0] if len(paths) == 1 else None
    compound = _caller_clause(question,symbol) if not intent and not subject and len(paths)<=1 else None
    if compound:
        subject = compound
    discovery = {'status': 'not_started', 'path_hint': discovered_path,
                 'path_candidates': paths, 'path_resolution': resolution,
                 'symbol_hint': symbol, 'source_read': False}
    data = {'sources': {}, 'discovery': discovery, 'exhaustive': False}
    focused = name if intent else subject[0] if subject and (compound or resolution['status']=='not_mentioned') else None
    focused = focused or exception_name or (order if not paths else None)
    python_hits = {} if subject and focused else None
    initial = _initial_discovery(engine, '' if focused else question, discovered_path, focused or symbol,
                                 python_hits=python_hits,
                                 budget_seconds=1 if exception_name else 5,
                                 paths=paths if len(paths) > 1 else (), declaration_scan=bool(focused and not paths))
    if exception_name and allow_local and initial:
        from .paired_tests import exception_candidates
        if found := exception_candidates(engine, initial, exception_name, question):
            return found
    if order and focused == order:
        from .source_answer import searched_function
        row = searched_function(initial,order)
        if row and row['file_path'].endswith(tuple(EXTENSIONS)):
            if prompt := flow_prompt(engine,question,row['file_path'],(order,None),row,allow_local=False,order=True):
                return prompt
    if subject and focused:
        from .source_answer import searched_function
        row = searched_function(initial, focused, direct_calls=True)
        if (not row and initial and initial.get('search', {}).get('stopped_reason') == 'file_or_byte_budget'
                and not any(s['name'] == focused and not s['file_path'].endswith('.go')
                            for s in initial.get('symbols', []))):
            from .go_calls import module_function
            row = module_function(engine, focused)
            if not row and not initial.get('search', {}).get('exact_matches'):
                from .javascript_callers import source_directory_function
                row = source_directory_function(engine, focused)
        if row:
            prompt = parameter_prompt(engine, question, row['file_path'], subject, candidate=row,
                                      allow_local=allow_local and not compound, python_hits=python_hits,
                                      paged=paged and not compound, compound=bool(compound))
            if prompt:
                return prompt
    if intent and not paths:
        from .source_answer import searched_declaration
        from .function_prompt import declaration_reply
        evidence = searched_declaration(engine, initial, name, intent)
        if evidence:
            evidence.update(exhaustive=False, discovery={**discovery, 'status':'bounded_declaration',
                'source_read':True, 'initial_query':name, 'model_calls':0, 'search':initial['search']})
            return declaration_reply(engine, evidence, question, name, intent, allow_local=allow_local, scanned=True)
    if initial is not None:
        status = ('bounded_implementation' if initial.get('query_mode') == 'implementation_context'
                  else 'bounded_content' if initial.get('query_mode') == 'content'
                  else 'bounded_literal_search')
        data = {**initial, 'discovery': {**discovery, 'status': status,
            'source_read': bool(initial['sources']),
            'initial_query': initial['query'], 'model_calls': 0,
            'query_selection': 'symbol_hint_then_qualified_literal_then_call_spelling_then_styled_literal',
            **({'initial_queries': initial['queries']} if 'queries' in initial else {})}}
    elif paths:
        data.update(_named_file_evidence(engine.workspace, paths))
        discovery.update(status='bounded_file_read', source_read=bool(data['sources']), model_calls=0)
    instruction = (
        'Read-only current-source question. Use the supplied evidence first; its hashes, ranges, '
        'declaration_read_complete and binding status describe exactly what was read. Do not edit, execute, '
        'install, network, or ask routine filename/index questions. A path/symbol is navigation, not proof. '
        'If a needed fact is absent, use find_symbols(mode="source") or code_context and follow its exact '
        'hash-bound next; an empty bounded search is not absence. Keep ambiguous matches separate. '
        'For two or more known declarations in one file, make one code_context(response_detail="answer") '
        'call with symbol plus additional_symbols, inspect every targets entry, and use separate calls only '
        'for another file or a target continuation. Headers, lexical edges and navigation_only helpers do not '
        'prove runtime binding, tests, execution, or repository completeness. Cite only returned source markers; '
        'state any remaining evidence limit. When multiple known files or symbols need reading, prefer one '
        'bounded code_context_batch call over serial code_context calls; keep each query max_chars within 500..4000, '
        'then inspect every result. Keep the answer focused.\n'
    )
    if data['sources']:
        instruction += 'Inspect the supplied numbered source before reading more.\n'
        if data.get('query_mode') == 'implementation_context':
            from .function_prompt import IMPLEMENTATION_REVIEW
            instruction += IMPLEMENTATION_REVIEW + '\n'
    else:
        instruction += 'No initial source evidence is available yet; locate the relevant current source with bounded tools.\n'
    return (instruction + 'Question:\n' + question +
            '\nSource evidence:\n' + json.dumps(data, ensure_ascii=False, separators=(',', ':')))

"""Answer narrow pytest source lookups using two matching parameter tables."""
import ast
from hashlib import sha256
from pathlib import Path
import re

from .answer_rendering import render_answer_citations


from .source_answer import LocalAnswer


def observed_tests(engine, path, symbol, *, input_state=False):
    """Cite only sampled pytest nodes that entered a target in a still-current run."""
    from myagent.errors import PolicyError
    from .code_context import SourcePacket
    from .response_view import answer_context
    from .test_verification import test_verification_status, _selected_test_sources
    try:
        receipt = test_verification_status(engine)
        target = receipt.get('auto_target') or {}
        if (receipt['status'] != 'passed' or target.get('symbol') != symbol
                or path and path != target.get('path')):
            return None
        path = target['path']
        execution = receipt['changed_callable_execution']
        hits = [t for t in execution['targets'] if t['file_path']==path and t['symbol']==symbol
                and t['source_kind']=='current_workspace' and t['entered'] and t['observed_test_count']>0]
        if len(hits) != 1 or execution['status'] != 'observed':
            return None
        hit, = hits
        packet = SourcePacket(engine.workspace, max_chars=6500)
        if packet.read(path)[0] != hit['file_hash']:
            return None
        packet.add(path, hit['line'], hit['line'], role='target')
        files = hit['test_source_hashes']
        for file, frozen in files.items():
            _, location = engine.workspace.require_readable(file)
            if location.stat().st_size > 512000:
                return None
            digest, _ = packet.read(file)
            if digest != frozen and sha256(location.read_bytes().replace(b'\r\n', b'\n')).hexdigest() != frozen:
                return None
        samples = receipt.get('input_state_checks', {}).get('samples', []) if input_state else []
        if input_state and not samples:
            return None
        selectors = [s['selector'] for s in samples] if input_state else hit['test_node_samples']
        tests = _selected_test_sources(engine.workspace_root, files, selectors)
        for selector, test in tests.items():
            file, _, name = selector.partition('::')
            if re.fullmatch(r'\w+(?:::\w+)*', name):
                packet.add(file, test['line'], test['end_line'], role='observed_test', metadata={'test_selector':selector})
    except (OSError, PolicyError, KeyError, ValueError, TypeError):
        return None
    data = answer_context({'data':{'path':path,'snippets':packet.snippets},'error':None},
                          engine.workspace,compact=False)['data']
    sources = data['sources']
    rows = [f"- `{r['test_selector'].partition('::')[2]}` {r['citation']}" for r in sources.values() if r.get('test_selector')]
    if not rows:
        return None
    text = (f"上次通过的验证中，以下测试实际进入了 `{symbol}` {next(iter(sources.values()))['citation']}。"
            '仅列记录中的样本，不代表分支或行为全覆盖。本次未重跑。\n\n' + '\n'.join(rows))
    if input_state:
        citations = {r['test_selector']:r['citation'] for r in sources.values() if r.get('test_selector')}
        if any(s['selector'] not in citations or not s['parameter'].isidentifier()
               or s['kind'] not in ('dict','list','set','object','mapping') for s in samples):
            return None
        rows = []
        for s in samples:
            change = '内容发生变化' if s['changed'] else '内容不变'
            transient = '，执行过程中曾发生变化' if s.get('intermediate_changed') else ''
            identity = '返回了原对象' if s['returned_input'] else '未返回原对象'
            rows.append(f"- `{s['parameter']}`（{s['kind']}）：{change}{transient}，{identity}。{citations[s['selector']]}")
        text = (f"上次验证 `{symbol}` 时，比较了调用前后的输入。{next(iter(sources.values()))['citation']}\n\n"
                + '\n'.join(rows) + '\n\n仅限上述样本（包含受限的内置容器或对象字段），不能排除中途写入后还原、未采样对象或其他输入的副作用。本次未重跑。')
    rendered, report = render_answer_citations(text, sources, engine.workspace, require_supplied_ranges=True)
    if report['status'] != 'rejected':
        data.update(answer_markers=text, prior_test_run=receipt['run_id'], record_origin=receipt['record_origin'],
                    executed=False, exhaustive=False)
        return LocalAnswer(rendered, {(s['file_path'],s['file_hash']) for s in sources.values()}, data)


def exception_subject(question, symbol):
    if len(question) > 240:
        return None
    name = r'`?([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)`?'
    text = question.strip().rstrip('？?。').strip()
    match = (re.fullmatch(r'(?:请问)?哪些测试(?:检查|验证|覆盖)\s*' + name + r'\s*(?:的|抛出的)异常(?:类型|消息)?', text)
             or re.fullmatch(r'(?i:which tests check exceptions for) ' + name, text))
    if match and (not symbol or symbol == match[1]):
        return match[1]


def exception_candidates(engine, initial, symbol, question):
    """Use all matching file names as test search hints, without selecting an implementation."""
    import time
    from .code_context import SourcePacket
    from .response_view import answer_context, _context_snippets
    from .test_evidence import add_test_evidence
    paths = [r['file_path'] for r in initial.get('symbols', [])
             if r.get('declaration_syntax_verified') and r['file_path'].endswith('.py')
             and (r['qualified_name'] == symbol or r['qualified_name'].endswith('.' + symbol))]
    if not paths:
        return None
    if len(paths) == 1:
        if answer := observed_exceptions(engine, paths[0], symbol, question):
            return answer
    names = [symbol.rsplit('.', 1)[-1]]
    packet = SourcePacket(engine.workspace, max_chars=8000)
    tests = add_test_evidence(packet, names, source_paths=paths, deadline=time.monotonic()+0.8,
                              preferred_names=names, prefer_exception_examples=True, test_question=question)
    rows = _context_snippets({'snippets':packet.snippets, 'test_evidence':tests})
    data = answer_context({'data':{'snippets':rows},'error':None}, engine.workspace, compact=False)['data']
    return exception_answer(engine, data, symbol, question, paths=paths)


def exception_answer(engine, data, symbol, question, *, paths=()):
    """Report lexical pytest/unittest constraints, never runtime binding."""
    if data.get('target_resolution') not in (None, 'unique_in_current_file') or data.get('budget_exceeded'):
        return None
    english = question.strip().lower().startswith('which tests')
    sources, findings, imports = {}, [], {}
    modules = {_module_name(p) for p in paths or [data.get('path')] if p} - {None}
    owner, _, short = symbol.rpartition('.')
    for key, row in data['sources'].items():
        if row['role'] != 'related_test_source' or row.get('range_truncated'):
            continue
        header = re.match(r'\d+:\s*(?:async )?def (test\w*)\(', row['text'])
        if not header:
            continue
        for test in row.get('test_context', []):
            for check in (*test.get('unittest_assertions', ()), *test.get('pytest_assertions', ())):
                if not row['line'] <= check['line'] <= check['end_line'] <= row['end_line']:
                    continue
                expr = check['observed_expression']
                if check.get('context_call'):
                    expr = f"{check['context_call']} → {expr}"
                if not expr.isprintable() or any(token in expr for token in ('`', '[S', '](')):
                    continue
                name = check.get('callback_name')
                if not name:
                    continue
                file = row['file_path']
                if owner and modules and name == short:
                    if file not in imports:
                        imports[file] = _test_imports(engine, row)
                    binding = _method_origin(engine, imports[file], row, check, modules, owner)
                    if binding is False:
                        continue
                    if binding:
                        module, witness, assignment = binding
                        sources[witness['citation'][1:].partition(':')[0]] = witness
                        label = 'constructed here' if english else '对象创建位置'
                        findings.append(f"- `{module}.{owner}` {witness['citation']} {label} [{key}:{assignment.lineno}-{assignment.end_lineno}]")
                elif not owner and modules and check in test.get('pytest_assertions', ()) and re.match(
                        re.escape(name) + r'\s*\(', check.get('context_call', '')):
                    if file not in imports:
                        imports[file] = _exception_import(engine, row, modules, symbol)
                    binding = imports[file]
                    if binding and binding[0] == name and binding[1]['end_line'] < row['line']:
                        _, witness, module = binding
                        sources[witness['citation'][1:].partition(':')[0]] = witness
                        label = 'Imported from' if english else '导入自'
                        findings.append(f"- `{name}` {label} `{module}.{symbol}` {witness['citation']}")
                    elif name != symbol or binding is not None:
                        continue
                elif name != symbol.rsplit('.', 1)[-1]:
                    continue
                sources[key] = row
                regex = check.get('message_check', '').startswith('regex_search')
                kind = ('type and regex' if regex else 'type only') if english else ('类型和正则匹配' if regex else '仅异常类型')
                findings.append(f"- `{header[1]}` [{key}:{row['line']}-{row['line']}] ({kind}) `{expr}` [{key}:{check['line']}-{check['end_line']}]")
    if not findings:
        return None
    intro = (f'Test assertions found by name or direct import for `{symbol}`.' if english else
             f'按名称或直接导入找到以下与 `{symbol}` 相关的测试断言。')
    scope = ('Limited source scan. Tests were not run. Runtime binding, exact messages and exception chains remain unverified.'
             if english else '仅核对了部分源码，未执行测试。运行时绑定、完整消息和异常链仍待验证。')
    text = intro + '\n\n' + '\n'.join(dict.fromkeys(findings)) + '\n\n' + scope
    rendered, report = render_answer_citations(text, sources, engine.workspace, require_supplied_ranges=True)
    if report['status'] == 'rejected':
        raise ValueError('Test assertion source changed or could not be verified')
    return LocalAnswer(rendered, {(s['file_path'],s['file_hash']) for s in sources.values()},
                       {'sources':sources, 'answer_markers':text, 'executed':False, 'exhaustive':False})


def observed_exceptions(engine, path, symbol, question):
    """Only cite original test bytes still present in a matching workspace."""
    from .test_verification import test_verification_status
    from .response_view import answer_context
    try:
        receipt = test_verification_status(engine, exception_target=(path,symbol))
    except (ValueError, OSError, KeyError, TypeError):
        return None
    if receipt['status'] != 'passed':
        return None
    english = question.strip().lower().startswith('which tests')
    snippets, files = [], {}
    for site in receipt['exception_checks']['target_sites']:
        file = site['test'].partition('::')[0]
        if file not in files:
            _, location = engine.workspace.require_readable(file)
            if location.stat().st_size > 512000:
                return None
            raw = location.read_bytes()
            digest = sha256(raw).hexdigest()
            if digest != site['file_hash'] and sha256(raw.replace(b'\r\n', b'\n')).hexdigest() != site['file_hash']:
                return None
            files[file] = digest, raw.decode('utf-8-sig').splitlines()
        digest, lines = files[file]
        start, end = site['line'], site['call_line']
        if not 1 <= start <= end <= min(len(lines),start + 6):
            continue
        text = '\n'.join(f'{i}: {lines[i-1]}' for i in range(start,end+1))
        if len(text) > 700:
            continue
        snippets.append(dict(file_path=file,file_hash=digest,role='observed_exception',
                             line=start,end_line=end,text=text,test_selector=site['test'],executed=True))
    if not snippets:
        return None
    sources = answer_context({'data':{'snippets':snippets},'error':None},engine.workspace,compact=False)['data']['sources']
    intro = (f'In the last matching test run, these assertions caught exceptions through `{symbol}`. Selected assertions only.' if english else
             f'上次验证时，以下断言捕获的异常经过了 `{symbol}`。已核对当前源码，仅列出观测到的断言。')
    rows = []
    for source in sources.values():
        test = source['test_selector'].partition('::')[2].partition('[')[0]
        excerpt = ' '.join(line.partition(': ')[2].strip() for line in source['text'].splitlines())
        if not re.fullmatch(r'[\w:]+',test) or not excerpt.isprintable() or any(t in excerpt for t in ('`','[S','](')):
            continue
        rows.append(f"- `{test}` {source['citation']} `{excerpt}`")
    if not rows:
        return None
    text = intro + '\n\n' + '\n'.join(rows)
    rendered, report = render_answer_citations(text, sources, engine.workspace, require_supplied_ranges=True)
    if report['status'] == 'rejected':
        return None
    return LocalAnswer(rendered, {(s['file_path'],s['file_hash']) for s in sources.values()},
                       {'sources':sources, 'answer_markers':text, 'executed':False, 'exhaustive':False, 'path':path,
                        'prior_test_run':receipt['run_id'], 'record_origin':receipt['record_origin']})


def option_lookup(question):
    if not question or len(question) > 200:
        return None
    match = re.fullmatch(
        r'(?:请)?(?:哪些|哪两个|哪两项)(?:原有|原)?测试(?:分别)?(?:证明|说明|覆盖|验证)?'
        r'(?:(?P<subject>[\w ]{1,40})在)?默认(?:情况下|时)?(?:被)?(?:接受|通过|成功)[、，, ]+'
        r'(?:开启|启用)\s*`?([a-zA-Z_]\w*)`?\s*(?:时|后)?(?:被)?(?:拒绝|抛出异常|报错|失败)'
        r'[？?。]?(?:列出(?:两个)?测试名(?P<locations>并引用(?:断言或)?调用位置)?。?)?', question.strip())
    if match:
        return match[2], match['subject'] in (None, '同一输入', '相同输入', '输入'), bool(match['locations'])


def _unique(tree, name, owner):
    # Reject uncertain bindings, including assignments inside conditional blocks.
    for node in ast.walk(tree):
        if node is owner:
            continue
        if isinstance(node, ast.alias):
            if node.name == '*' or (node.asname or node.name.split('.')[0]) == name:
                return False
        elif isinstance(node, ast.Name) and node.id == name and not isinstance(node.ctx, ast.Load):
            return False
        elif isinstance(node, ast.arg) and node.arg == name:
            return False
        elif getattr(node, 'name', None) == name or getattr(node, 'rest', None) == name:
            return False
    return True


def _binding(tree, module, name):
    found = [(node, a) for node in tree.body if isinstance(node, ast.ImportFrom)
             and not node.level and node.module == module for a in node.names if a.name == name]
    pytest = [(node, a) for node in tree.body if isinstance(node, ast.Import)
              for a in node.names if a.name == 'pytest' and not a.asname]
    if len(found) == len(pytest) == 1:
        node, item = found[0]
        alias = item.asname or name
        if _unique(tree, alias, item) and _unique(tree, 'pytest', pytest[0][1]):
            return alias, (pytest[0][0], node)


def _module_name(path):
    parts = list(Path(path).with_suffix('').parts)
    if parts and parts[0] in ('src','Lib'):
        parts.pop(0)
    if parts and parts[-1] == '__init__':
        parts.pop()
    if parts and all(p.isidentifier() for p in parts):
        return '.'.join(parts)


def _test_imports(engine, row):
    from .pytest_discovery import _imports
    _, path = engine.workspace.require_readable(row['file_path'])
    if path.stat().st_size > 512000:
        return None
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != row['file_hash']:
        raise ValueError('Test file changed while checking the import')
    try:
        text = raw.decode('utf-8-sig')
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return None
    return tree, text.splitlines(), _imports(tree)


def _method_origin(engine, parsed, row, check, modules, owner):
    """Resolve a simple receiver in the same test, rejecting conflicting assignments."""
    from .pytest_discovery import _construction, _locals
    if not parsed:
        return None
    match = re.match(r'([A-Za-z_]\w*)\.', check.get('context_call', ''))
    if not match:
        return None
    tree, lines, aliases = parsed
    fn = next((node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
               and node.lineno == row['line']), None)
    if not fn:
        return None
    receiver = match[1]
    local = _locals(fn)
    if not local[receiver]:
        return None
    if local[receiver] != 1:
        return False
    stmt = next((s for s in fn.body if isinstance(s, ast.Assign) and len(s.targets) == 1
                 and isinstance(s.targets[0], ast.Name) and s.targets[0].id == receiver
                 and s.end_lineno < check['line'] and isinstance(s.value, ast.Call)), None)
    if not stmt:
        return False
    origin, node = _construction(stmt.value, aliases, local)
    if not origin or origin not in {m + '.' + owner for m in modules} or node.end_lineno >= row['line']:
        return False
    witness = _import_witness(engine, row, lines, node)
    return (origin.removesuffix('.' + owner), witness, stmt) if witness else False


def _exception_import(engine, row, modules, name):
    """Return an import witness, False for conflicting imports, None for spelling only."""
    parsed = _test_imports(engine, row)
    if not parsed:
        return None
    tree, lines, _ = parsed
    candidates = {n.module for n in tree.body if isinstance(n, ast.ImportFrom) and not n.level
                  and n.module in modules and any(a.name == name for a in n.names)}
    if len(candidates) != 1:
        return False if candidates or any(isinstance(n, ast.ImportFrom) and any(
            (a.asname or a.name) == name for a in n.names) for n in tree.body) else None
    module, = candidates
    binding = _binding(tree, module, name)
    if not binding:
        return False
    alias, (_, node) = binding
    witness = _import_witness(engine, row, lines, node)
    return (alias, witness, module) if witness else None


def _import_witness(engine, row, lines, node):
    from .response_view import answer_context
    excerpt = '\n'.join(f'{i}: {lines[i-1]}' for i in range(node.lineno, node.end_lineno+1))
    if len(excerpt) > 2000:
        return None
    snippet = dict(file_path=row['file_path'], file_hash=row['file_hash'], role='test_import',
                   line=node.lineno, end_line=node.end_lineno, text=excerpt)
    packet = answer_context({'data':{'snippets':[snippet]}, 'error':None}, engine.workspace, compact=False)
    return next(iter(packet['data']['sources'].values()))


def _case(fn, alias, option):
    if (not fn.name.startswith('test_') or len(fn.decorator_list)!=1 or len(fn.body)!=1
            or fn.args.posonlyargs or fn.args.kwonlyargs or fn.args.vararg or fn.args.kwarg or fn.args.defaults
            or len(fn.args.args)!=1 or fn.args.args[0].arg in (alias,'pytest')):
        return None
    param = fn.args.args[0].arg
    dec = fn.decorator_list[0]
    if (not isinstance(dec,ast.Call) or ast.unparse(dec.func)!='pytest.mark.parametrize'
            or len(dec.args)!=2 or dec.keywords or getattr(dec.args[0],'value',None)!=param
            or not isinstance(dec.args[1],(ast.List,ast.Tuple)) or not 1<=len(dec.args[1].elts)<=16
            or not all(isinstance(x,ast.Constant) and isinstance(x.value,str) and len(x.value)<=250
                       for x in dec.args[1].elts)):
        return None
    statement = fn.body[0]
    error = None
    if isinstance(statement,ast.With) and len(statement.items)==len(statement.body)==1:
        context = statement.items[0].context_expr
        if (not isinstance(context,ast.Call) or ast.unparse(context.func)!='pytest.raises'
                or len(context.args)!=1 or not isinstance(context.args[0],ast.Name)
                or context.keywords or statement.items[0].optional_vars):
            return None
        error, statement = context.args[0].id, statement.body[0]
    call = statement.value if isinstance(statement,ast.Expr) else None
    if (not isinstance(call,ast.Call) or not isinstance(call.func,ast.Name) or call.func.id!=alias
            or len(call.args)!=1 or not isinstance(call.args[0],ast.Name) or call.args[0].id!=param):
        return None
    if error:
        if (len(call.keywords)!=1 or call.keywords[0].arg!=option or
                not isinstance(call.keywords[0].value, ast.Constant) or call.keywords[0].value.value is not True):
            return None
    elif call.keywords:
        return None
    return tuple(x.value for x in dec.args[1].elts), error, call.lineno


def pair_packet(engine, data, symbol, lookup, *, allow_local):
    """Select one witnessed pair, retaining read tools for domain interpretation."""
    from .response_view import answer_context
    path = data['path']
    coverage = data.get('target_coverage') or {}
    if (not path.endswith('.py') or not symbol.isidentifier() or data.get('budget_exceeded')
            or data.get('target_resolution') != 'unique_in_current_file'
            or not coverage.get('extent_verified') or not coverage.get('complete')):
        return None
    option, structural, cite_calls = lookup
    module = _module_name(path)
    if not module:
        return None
    files, pairs = {}, {}
    default = None
    for key, row in data['sources'].items():
        if row.get('role') not in ('target','related_test_source'):
            continue
        if row.get('range_truncated') or row.get('next'):
            return None
        file = row['file_path']
        if file not in files:
            _, location = engine.workspace.require_readable(file)
            if len(files) >= 5 or location.stat().st_size > 512000:
                return None
            raw = location.read_bytes()
            try:
                source = raw.decode('utf-8-sig')
                files[file] = ast.parse(source), source.splitlines(), sha256(raw).hexdigest()
            except (SyntaxError,ValueError,RecursionError):
                return None
        tree, lines, digest = files[file]
        if digest != row['file_hash']:
            raise ValueError('Source changed while checking test declarations')
        if row['role']=='target' and file==path:
            matches = [f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name==symbol]
            if len(matches)!=1 or matches[0].decorator_list or not _unique(tree, symbol, matches[0]):
                return None
            fn = matches[0]
            positional = fn.args.posonlyargs + fn.args.args
            if (not row['line'] <= fn.lineno <= fn.end_lineno <= row['end_line']
                    or not positional or len(positional) - len(fn.args.defaults) > 1
                    or None in fn.args.kw_defaults):
                return None
            for arg,value in zip(fn.args.kwonlyargs,fn.args.kw_defaults):
                if arg.arg==option and isinstance(value,ast.Constant) and value.value is False:
                    default = f'[{key}:{arg.lineno}-{value.end_lineno}]'
                    target = row
            continue
        if row['role'] != 'related_test_source' or not file.endswith('.py'):
            continue
        binding = _binding(tree, module, symbol)
        if not binding:
            continue
        alias, imports = binding
        for fn in tree.body:
            if not isinstance(fn,ast.FunctionDef) or not fn.decorator_list:
                continue
            first = fn.decorator_list[0].lineno
            if not row['line'] <= first <= fn.end_lineno <= row['end_line']:
                continue
            case = _case(fn,alias,option)
            if case:
                if not _unique(tree, fn.name, fn) or any(n.lineno >= first for n in imports):
                    return None
                inputs, exc, call_line = case
                group = pairs.setdefault((file,inputs),{})
                group[fn.name] = (exc, row, imports, call_line)
    candidates = [group for group in pairs.values() if len(group)==2
                  and sum(item[0] is not None for item in group.values())==1]
    if not default or len(candidates)!=1:
        return None
    group, = candidates
    normal, strict = sorted(group, key=lambda name: group[name][0] is not None)
    error, test, imports, _ = group[strict]
    file = test['file_path']
    lines = files[file][1]
    snippets = [target, group[normal][1], test]
    for node in imports:
        text = '\n'.join(f'{i}: {lines[i-1]}' for i in range(node.lineno, node.end_lineno+1))
        if len(text) > 2000:
            return None
        snippets.append(dict(file_path=file, file_hash=test['file_hash'], role='test_import',
                             line=node.lineno, end_line=node.end_lineno, text=text))
    selected = {k:data[k] for k in ('path','target_symbol','target_resolution','target_coverage','question_context')}
    selected['snippets'] = snippets
    result = answer_context({'data': selected, 'error': None}, engine.workspace, compact=False)['data']
    result['question_context'] = dict(test_search_requested=True, binding_intent=False,
        scope='Two matching pytest examples from bounded search. Source only, not executed or exhaustive.')
    if data.get('unread_imports'):
        result['unread_imports'] = data['unread_imports']
    if cite_calls:
        for name, (_, row, _, line) in group.items():
            key = row['citation'][1:].partition(':')[0]
            result['sources'][key]['paired_call'] = {'name': name, 'line': line}
    if not (structural and allow_local):
        return result
    text = (f'两项测试使用相同的参数表。`{option}` 默认是 `False` {default}。\n\n'
            f"1. `{normal}` 省略该参数，预期正常返回 {group[normal][1]['citation']}。\n"
            f"2. `{strict}` 传入 `{option}=True`，预期抛出 `{error}` {test['citation']}。\n\n"
            '依据为测试源码，本次未执行测试。')
    sources = result['sources']
    rendered, report = render_answer_citations(text, sources, engine.workspace, require_supplied_ranges=True)
    if report['status']=='rejected':
        raise ValueError('Paired test source changed or its citation could not be verified')
    result['answer_markers'] = text
    return LocalAnswer(rendered, {(s['file_path'], s['file_hash']) for s in sources.values()}, result)


def locations_only(data):
    """A two-example location question does not require the implementation's import graph."""
    if data.get('target_resolution') != 'unique_in_current_file' or not data.get('sources'):
        return False
    sources = data['sources'].values()
    tests = [s for s in sources if s['role'] == 'related_test_source']
    return (len(tests) == 2 and sum(s['role'] == 'test_import' for s in sources) == 2
            and all(s.get('paired_call') and s['line'] <= s['paired_call']['line'] <= s['end_line'] for s in tests))

"""Answer exact local declaration requests without starting a model client."""
import re
from dataclasses import dataclass


INPUT_MUTATION = r'(?:还|也)?(?:会不会|是否会?|会)(?:原地|直接)?(?:修改|改动|改变)(?:传入的?)?(?:输入|参数|实参)(?:值|对象)?吗?'
_JS = ('.ts', '.tsx', '.mts', '.cts', '.js', '.jsx', '.cjs', '.mjs')


@dataclass
class LocalAnswer:
    text: str
    hashes: set[tuple[str, str]]
    evidence: dict


def source_intent(question, symbol, *, require_name=False):
    if not question or not symbol or not re.fullmatch(r'[\w$]+(?:(?:::|\.)[\w$]+)*', symbol):
        return None
    query = question.strip().rstrip('？?。').strip()
    name = rf'(?:`{re.escape(symbol)}`|{re.escape(symbol)})'
    subject = name if require_name else rf'(?:{name}|这个函数|该函数|这个方法|该方法)'
    english = name if require_name else rf'(?:{name}|this function)'
    if re.fullmatch(rf'(?:请问\s*)?{subject}\s*有哪些断言', query):
        return 'assertions'
    if re.fullmatch(rf'(?:请问\s*)?{subject}\s*会?抛出哪些异常', query):
        return ('raises', None)
    if raised := re.fullmatch(rf'(?:请问\s*)?{subject}\s*(?:在什么情况下|何时|什么时候)会?抛出\s*`?([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)`?', query):
        return ('raises', raised[1])
    if re.fullmatch(rf'(?:请问\s*)?{subject}\s*(?:会)?(?:修改|写入|更新)(?:了)?哪些(?:状态|实例属性|字段)', query):
        return 'field_writes'
    if re.fullmatch(rf'(?:请问\s*)?{subject}\s*{INPUT_MUTATION}', query):
        return 'input_mutation'
    attr = r'`?(?:self\.)?([A-Za-z_][A-Za-z_0-9]*)`?'
    owner = rf'(?:请问\s*)?{name}\s*(?:类\s*)?(?:中|里|的)?\s*'
    sites = (re.fullmatch(owner + attr + r'\s*在哪些方法中?被?(?:修改|写入|更新)', query)
             or re.fullmatch(owner + r'哪些方法会?(?:修改|写入|更新)\s*' + attr, query))
    if sites:
        return ('field_sites', sites[1])
    field = re.fullmatch(rf'(?:请问\s*)?{subject}\s*(?:会不会|是否会?|会)(?:直接)?(?:修改|改动|改变|更新|写入)'
                         r'\s*`?(?:self\.)?([A-Za-z_][A-Za-z_0-9]*)`?\s*吗?', query)
    if field:
        return ('field', field[1])
    if (re.fullmatch(rf'(?:请问\s*)?{subject}\s*(?:的定义在哪(?:里)?|在哪(?:里)?定义(?:的)?|定义在哪(?:里)?|在第几行)', query)
            or re.fullmatch(rf'(?i:where is) {english} (?i:defined)', query)):
        return 'location'
    if (re.fullmatch(rf'(?:请)?(?:显示|查看|给出|列出|贴出)\s*{subject}\s*的?源码', query)
            or re.fullmatch(rf'(?i:show (?:the )?source (?:of|for)) {english}', query)):
        return 'source'
    if (re.fullmatch(rf'(?:请问|请?(?:显示|查看|给出|列出))?\s*{subject}\s*的?签名(?:是什么)?', query)
            or re.fullmatch(rf'(?i:(?:show|what is) (?:the )?signature (?:of|for)) {english}', query)):
        return 'signature'
    prefix = rf'{subject}(?![a-zA-Z0-9_$])\s*(?:的|中)?\s*'
    if not require_name:
        prefix = rf'(?:{prefix})?'
    parameter_prefix = rf'(?:请问\s*)?{prefix}(?:参数\s*)?`?([a-zA-Z_][a-zA-Z0-9_]*)`?\s*'
    forwarding = re.fullmatch(parameter_prefix + r'(?:参数\s*)?(?:的?默认值(?:是什么|是多少)?[，,？? ]+\s*)?'
                              r'(?:被)?(?:直接)?(?:传|转发|传递)给(?:了)?(?:谁|哪个函数|哪些函数)', query)
    if forwarding:
        return ('forwarding', forwarding[1])
    parameter = re.fullmatch(
        parameter_prefix + r'(?:的)?'
        r'(?:默认值(?:是什么|是多少)?(?:[，,？? ]+\s*(?:可以|能否|能)按位置传(?:入|参)?吗?)?'
        r'|(?:可以|能否|能)按位置传(?:入|参)?吗?|(?:是否)?只能(?:用|按)?关键字传(?:入|参)?吗?)', query)
    if parameter:
        return ('parameter', parameter[1])
    return None


def searched_function(initial, symbol, *, direct_calls=False, class_only=False):
    """Resolve one declaration only within the finished literal scan."""
    if not initial or initial.get('initial_discovery_error'):
        return None
    scan, view = initial['search'], initial['presentation']
    if (initial['budget_exceeded'] or not scan['traversal_finished'] or scan['stopped_reason']
            or scan['unreadable_entries'] or scan['omitted'] or view['pool_truncated']
            or view['text_omitted']
            or set(scan['analysis_status_counts']) - {'analyzed'}):
        return None
    matches = [row for row in initial['symbols'] if symbol in (row['name'], row['qualified_name'])
               or ('.' in symbol and row['file_path'].endswith(_JS if direct_calls else ('.py', *_JS))
                   and row['qualified_name'].endswith('.' + symbol))]
    # A TS overload set can nominate a file, never a binding. The method
    # reader still requires signatures followed by exactly one implementation.
    if (direct_calls and 1<len(matches)==scan.get('qualified_matches' if '.' in symbol else 'exact_matches')
            and len({(r['file_path'],r['qualified_name'],r['file_hash']) for r in matches})==1
            and all(r['kind']=='method' and r['language']=='typescript' and r['declaration_syntax_verified'] for r in matches)):
        lines = sorted(r['start_line'] for r in matches)
        return dict(matches[0],start_line=lines[-1],signature_lines=lines[:-1])
    # Only separate methods for direct calls, never for general symbol lookups.
    if (direct_calls and len(matches) > 1 and len(matches) == scan.get('exact_matches')
            and all(r['kind'] in ('function','method') and r['declaration_syntax_verified'] for r in matches)):
        functions = [r for r in matches if r['kind'] == 'function']
        if len(functions)==len(matches) and all(r.get('language')=='python' for r in functions):
            from myagent.symbol_identity import canonical_symbol_candidates, IMPLEMENTATION
            candidates = canonical_symbol_candidates(functions)
            if len(candidates)==1 and candidates[0].get('provenance')==IMPLEMENTATION:
                return candidates[0]  # _module_function rechecks the binding and exact source span.
        if (len(functions)==len(matches) and len({r['file_path'] for r in functions})==len(functions)>1
                and all(r.get('language') in ('javascript','typescript') for r in functions)):
            return dict(functions[0], same_name_functions=functions)
        if len(functions) != 1:
            return None
        fn, = functions
        if fn['file_path'].endswith('.go') and len({r['file_path'] for r in matches}) == 1:
            return dict(fn, excluded_methods=len(matches)-1)
        methods = [r for r in matches if r['kind'] == 'method']
        declarations = ('.d.ts','.d.mts','.d.cts')
        if (fn.get('language') in ('javascript','typescript') and not fn['file_path'].endswith(declarations)
                and len(methods)<=4 and all(r.get('language') in ('javascript','typescript') for r in methods)):
            return dict(fn, declaration_methods=methods)
    if view['omitted_observed'] and scan.get('qualified_matches' if '.' in symbol else 'exact_matches') != 1:
        return None
    if len(matches) != 1 or not matches[0]['declaration_syntax_verified']:
        return None
    row, = matches
    if row['kind'] not in (('class',) if class_only else ('function', 'method', 'test')):
        return None
    return row


def searched_declaration(engine, initial, symbol, intent):
    class_only = isinstance(intent, tuple) and intent[0]=='field_sites'
    row = searched_function(initial, symbol, class_only=class_only)
    partial = False
    if (not row and initial and (class_only or '.' in symbol and _body_lookup(intent))
            and initial.get('search', {}).get('stopped_reason') == 'file_or_byte_budget'):
        view = initial['presentation']
        matches = [r for r in initial['symbols'] if r['qualified_name'] == symbol
                   or (r['name']==symbol if class_only else r['qualified_name'].endswith('.' + symbol))]
        unambiguous = (initial['search'].get('exact_matches')==1 if class_only else
                       not view['omitted_observed'] or initial['search'].get('qualified_matches')==1)
        if (len(matches) == 1 and not view['pool_truncated'] and unambiguous
                and not view['text_omitted'] and matches[0]['file_path'].endswith(('.py', *_JS))
                and matches[0]['declaration_syntax_verified'] and matches[0]['kind'] == ('class' if class_only else 'method')):
            row, partial = matches[0], True
    if not row:
        return None
    data = declaration_evidence(engine, row['file_path'], symbol, intent)
    if data:
        witness = next(s for s in data['sources'].values() if s['role'] == 'target')
        if (witness['file_hash'] != row['file_hash'] or witness['file_path'] != row['file_path']
                or witness['line'] != row['start_line']):
            raise ValueError('Source changed between discovery and declaration read')
        if partial:
            kind = '类定义' if class_only else '方法'
            data['answer_markers'] = (f"仅依据 `{row['file_path']}` 中的{kind}。搜索达到文件或字节上限，"
                                      '未排除其他文件中的同名实现。\n' + data['answer_markers'])
    return data


def _signature(lines, symbol):
    """Find a Python header boundary without executing annotations or defaults."""
    import ast, io, tokenize
    code = [line.partition(': ')[2] for line in lines]
    try:
        depth = 0
        for token in tokenize.generate_tokens(io.StringIO('\n'.join(code)).readline):
            if token.type != tokenize.OP:
                continue
            if token.string in ('(', '[', '{'):
                depth += 1
            elif token.string in (')', ']', '}'):
                depth -= 1
            elif token.string == ':' and depth == 0:
                end, column = token.end
                header = '\n'.join([*code[:end-1], code[end-1][:column]])
                tree = ast.parse(header.lstrip() + ' pass')
                if (len(tree.body) == 1 and isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef))
                        and tree.body[0].name == symbol.rsplit('.',1)[-1]):
                    return end, header
                break
    except (SyntaxError, ValueError, tokenize.TokenError, RecursionError):
        pass
    return None


def _parameter(header, name):
    """Describe the declaration without resolving or evaluating default expressions."""
    import ast
    try:
        fn = ast.parse(header.lstrip() + ' pass').body[0]
        return parameter_info(fn.args, header.lstrip(), name)
    except (SyntaxError, ValueError, RecursionError):
        return None


def parameter_info(args, source, name):
    import ast
    positional = args.posonlyargs + args.args
    defaults = [None] * (len(positional) - len(args.defaults)) + args.defaults
    for arg, value in zip(positional + args.kwonlyargs, defaults + args.kw_defaults):
        if arg.arg != name:
            continue
        mode = ('仅限位置参数' if arg in args.posonlyargs else
                '仅限关键字参数' if arg in args.kwonlyargs else '可按位置或关键字传入')
        expression = ast.get_source_segment(source, value) if value is not None else None
        if value is not None and (not expression or '`' in expression or '\n' in expression):
            return None
        return {'name': name, 'mode': mode, 'default_expression': expression}


def _javascript_signature(engine, row, coverage, symbol, lines):
    """Only a single top-level named function with a complete, visible header."""
    from hashlib import sha256
    path, file = engine.workspace.require_readable(row['file_path'])
    parser = engine.index.tree_sitter
    language = 'typescript' if path.endswith(('.ts', '.tsx', '.mts', '.cts')) else 'javascript'
    if not parser.can_parse(language) or file.stat().st_size > 1_048_576:
        return None
    raw = file.read_bytes()
    if sha256(raw).hexdigest() != row['file_hash']:
        raise ValueError('Source changed while reading signature')
    try:
        root = parser._package.get_parser('tsx' if path.endswith('.tsx') else language).parse(raw).root_node
    except (ValueError, RuntimeError, OSError):
        return None
    if root.has_error:
        return None
    matches = []
    for statement in root.named_children:
        node = statement.child_by_field_name('declaration') if statement.type == 'export_statement' else statement
        if node is None:
            continue
        name = node.child_by_field_name('name')
        if name and name.text.decode('utf8') == symbol:
            matches.append((statement, node))
    if len(matches) != 1:
        return None
    statement, node = matches[0]
    if node.type not in ('function_declaration', 'generator_function_declaration'):
        return None
    body = node.child_by_field_name('body')
    if (not body or statement.start_point.row + 1 != coverage['declaration_start_line']
            or body.end_point.row + 1 != coverage['declaration_end_line']):
        return None
    header = raw[statement.start_byte:body.start_byte].decode('utf8').replace('\r\n', '\n').rstrip()
    shown = '\n'.join(line.partition(': ')[2] for line in lines).lstrip()
    if not header or not shown.startswith(header):
        return None
    return header.count('\n') + 1, header, node


def _python_function(lines):
    import ast
    code = '\n'.join(line.partition(': ')[2] for line in lines)
    try:
        indented = code.startswith((' ', '\t'))
        tree = ast.parse(('if True:\n' if indented else '') + code)
        fn, = tree.body[0].body if indented else tree.body
    except (SyntaxError, ValueError, RecursionError):
        return None
    if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    return fn


def _body_lookup(intent):
    return intent in ('assertions', 'field_writes') or (isinstance(intent, tuple) and intent[0] in ('raises', 'field'))


def _js_body_facts(data, first, last, intent):
    """Project only direct statements of the selected declaration from the existing syntax walk."""
    flow = data.get('syntax_flow') or {}
    if flow.get('status') != 'analyzed' or flow.get('facts_omitted'):
        return []
    facts = []
    writes = intent == 'field_writes'
    kinds = {'write','collection_call'} if writes else {'throw'}
    for row in flow['facts']:
        if row['kind'] not in kinds or row['owner'] != flow.get('function_owner'):
            continue
        if row['within_truncated'] or row['value']['truncated']:
            return []
        value = row['value']['source'] or ''
        if row['kind'] == 'collection_call':
            text = '调用 ' + value
        elif writes:
            target = row['target']
            if target['truncated']:
                return []
            text = f"{target['source']} {row['operator']} {value}".strip() if value else f"更新 {target['source']}"
        else:
            if intent[1] and (row.get('constructor', {}).get('truncated') or
                              row.get('constructor', {}).get('source') != intent[1]):
                continue
            text = 'throw ' + value
        guards = []
        for frame in row['within']:
            if frame['kind'] not in ('if_statement', 'ternary_expression') or frame['condition']['truncated']:
                return []
            condition = frame['condition']['source']
            guards.append('!(' + condition + ')' if frame['arm'] == 'alternative' else condition)
        start = row['within'][0]['line'] if guards else row['line']
        end = row.get('end_line', row['line'])
        text = ' → '.join([*guards, text])
        if not first <= start <= end <= last or len(text) > 480:
            return []
        facts.append((start-first, end-first, text))
    return facts if len(facts) <= 8 else []


def _field_operation(node, field):
    """Match the same receiver operations for method and whole-class answers."""
    import ast
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        target = node.func.value
        action = '调用'
    elif isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(node.ctx, (ast.Store, ast.Del)):
        target = node.value if isinstance(node, ast.Subscript) else node
        action = '删除' if isinstance(node.ctx, ast.Del) else '写入'
    else:
        return None
    if (isinstance(target, ast.Attribute) and (not field or target.attr == field)
            and isinstance(target.value, ast.Name) and target.value.id == 'self'):
        return action


def _binding_name(node):
    import ast
    if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
        return node.id
    if isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name
    if isinstance(node, ast.MatchMapping):
        return node.rest
    if isinstance(node, ast.alias):
        return node.asname or node.name.split('.')[0]


def _local_field_sites(fn, field):
    """Cite a local assignment together with the later operation, without inferring object identity."""
    import ast
    from collections import Counter
    bindings = Counter(_binding_name(n) for stmt in fn.body for n in ast.walk(stmt))
    if bindings['self']:
        return None
    if any(isinstance(n,(ast.Global,ast.Nonlocal)) for n in ast.walk(fn)):
        return []
    sites = []
    def bind(names, dest, value, line):
        if not isinstance(dest,ast.Name) or bindings[dest.id]!=1:
            return
        key = dest.id
        if (isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name)
                and value.value.id=='self' and (not field or value.attr==field)):
            names[key] = (line, f'{key} = self.{value.attr}')
            return
        # A helper return may be a fresh object. Never attribute it to a named field.
        if (not field and isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                and isinstance(value.func.value, ast.Name) and value.func.value.id=='self'):
            names[key] = (line, f'{key} = self.{value.func.attr}(...)')
            return
        if isinstance(value, ast.Subscript):
            source = value.value
        elif (isinstance(value,ast.Call) and isinstance(value.func,ast.Attribute)
              and value.func.attr=='get' and len(value.args)==1 and not value.keywords):
            source = value.func.value
        else:
            return
        if isinstance(source,ast.Name) and source.id in names:
            start, trace = names[source.id]
            if len(trace)<250:
                names[key] = (start, f'{trace} → {key} = {ast.unparse(value)}')

    def block(statements, names):
        names = names.copy()
        for stmt in statements:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(stmt, ast.AnnAssign) and stmt.value is None:
                continue
            if isinstance(stmt, ast.Assign) and len(stmt.targets)==1 and isinstance(stmt.targets[0], ast.Name):
                bind(names,stmt.targets[0],stmt.value,stmt.lineno)
            if isinstance(stmt,ast.If):
                test = stmt.test.left if isinstance(stmt.test,ast.Compare) else stmt.test
                if isinstance(test,ast.NamedExpr):
                    bind(names,test.target,test.value,test.lineno)
            if isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                block(stmt.body, names)
                block(stmt.orelse, names)
                continue
            if not names or not isinstance(stmt, (ast.Assign,ast.AnnAssign,ast.AugAssign,ast.Delete,ast.Expr)):
                continue
            for target in (stmt.targets if isinstance(stmt,(ast.Assign,ast.Delete)) else
                           [stmt.value] if isinstance(stmt,ast.Expr) else [stmt.target]):
                if isinstance(target, ast.Call) and isinstance(target.func, ast.Attribute):
                    base, op = target.func.value, '调用 '+ast.unparse(target.func)+'(...)'
                elif isinstance(target,(ast.Attribute,ast.Subscript)):
                    base = target.value
                    op = ('删除 ' if isinstance(target.ctx, ast.Del) else '写入 ')+ast.unparse(target)
                else:
                    continue
                while isinstance(base, (ast.Attribute,ast.Subscript)):
                    base = base.value
                if isinstance(base,ast.Name) and base.id in names:
                    start, trace = names[base.id]
                    sites.append((start,target.end_lineno,'局部引用 '+trace+' → '+op))
    try:
        block(fn.body, {})
    except RecursionError:
        return None
    return sites


def _body_facts(lines, intent):
    """Read lexical statements in this function only, with their enclosing if conditions."""
    import ast
    fn = _python_function(lines)
    if not fn:
        return None
    field = intent[1] if isinstance(intent, tuple) and intent[0] == 'field' else None
    state_query = field or intent == 'field_writes'
    if state_query:
        params = fn.args.posonlyargs + fn.args.args
        if not params or params[0].arg != 'self':
            return None
        indirect = _local_field_sites(fn, field)
        if indirect is None:
            return None
    if field:
        # A negative answer requires a complete, unambiguous receiver scan.
        def receiver_attr(node):
            return (isinstance(node, ast.Attribute) and node.attr == field
                    and isinstance(node.value, ast.Name) and node.value.id == 'self')

        reads = []
        for stmt in fn.body:
            for node in ast.walk(stmt):
                if receiver_attr(node) and isinstance(node.ctx, ast.Load):
                    reads.append(node)
                if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda))
                        or isinstance(node, ast.Name) and node.id in ('setattr', 'delattr', 'vars', 'exec')
                        or isinstance(node, ast.Attribute) and node.attr in ('__dict__', '__setattr__', '__delattr__', 'setattr', 'delattr')):
                    return None
    facts, calls = [], []
    offset = 2 if lines[0].partition(': ')[2].startswith((' ', '\t')) else 1
    def block(statements, guards):
        for stmt in statements:
            visit(stmt, guards)
            if (isinstance(stmt, ast.If) and not stmt.orelse and
                    isinstance(stmt.body[-1], (ast.Return, ast.Raise))):
                guards = (*guards, (stmt.lineno, f'未进入提前退出分支 ({ast.unparse(stmt.test)})'))

    def visit(node, guards=()):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        if isinstance(node, ast.AnnAssign) and node.value is None:
            return
        if isinstance(node, ast.If):
            if state_query:
                visit(node.test, guards)
            for branch, condition in ((node.body, node.test), (node.orelse, ast.UnaryOp(ast.Not(), node.test))):
                if branch:
                    block(branch, (*guards, (node.lineno, ast.unparse(condition))))
            return
        if isinstance(intent, tuple) and intent[0] == 'raises':
            requested = intent[1]
            match = isinstance(node, ast.Assert) and requested in (None, 'AssertionError')
            if isinstance(node, ast.Raise):
                exc = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
                match = requested is None or (exc is not None and ast.unparse(exc) == requested)
        elif intent == 'assertions':
            match = isinstance(node, ast.Assert)
        else:
            match = _field_operation(node, field)
        if match:
            start = (guards[0][0] if guards else node.lineno) - offset
            conditions = ' → '.join(expr for _, expr in guards)
            if match == '调用':
                text = f'调用 {ast.unparse(node.func)}(...)'
            else:
                text = (match + ' ' if state_query else '') + ast.unparse(node)
            rows = calls if match == '调用' else facts
            rows.append((start, node.end_lineno-offset, f'{conditions} → {text}' if conditions else text))
        for child in ast.iter_child_nodes(node):
            visit(child, guards)
    try:
        block(fn.body, ())
        no_writes = bool(field and not facts and not indirect)
        facts.extend(calls)
        if state_query:
            facts.extend((a-offset,b-offset,t) for a,b,t in indirect)
        if field and not facts:
            if not reads:
                return None
            node = reads[0]
            facts.append((node.lineno-offset, node.end_lineno-offset, f'读取 self.{field}'))
    except RecursionError:
        return None
    if len(facts) <= 8 and all(len(text) <= 320 for _,_,text in facts):
        return facts, no_writes


def direct_arguments(fn, parameter, *, include_node=False):
    import ast
    reads, calls = set(), {}
    for stmt in fn.body:
        for node in ast.walk(stmt):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda,
                                 ast.Import, ast.ImportFrom, ast.Match, ast.Global, ast.Nonlocal)):
                return None
            if isinstance(node, ast.ExceptHandler) and node.name == parameter:
                return None
            if isinstance(node, ast.Name) and node.id == parameter:
                if not isinstance(node.ctx, ast.Load):
                    return None
                reads.add(node)
            if not isinstance(node, ast.Call):
                continue
            args = [(arg, i) for i, arg in enumerate(node.args, 1)]
            args.extend((kw.value, kw.arg) for kw in node.keywords)
            for arg, slot in args:
                if not isinstance(arg, ast.Name) or arg.id != parameter:
                    continue
                if slot is None or any(isinstance(x, ast.Starred) for x in node.args):
                    return None
                parts, receiver = [], node.func
                while isinstance(receiver, ast.Attribute):
                    parts.append(receiver.attr)
                    receiver = receiver.value
                if not isinstance(receiver, ast.Name):
                    return None
                name = '.'.join([receiver.id, *reversed(parts)])
                calls[arg] = (node.lineno-fn.lineno, node.end_lineno-fn.lineno, name, slot)
                if include_node:
                    calls[arg] += (node,)
    if not reads or reads != calls.keys() or len(calls) > 6:
        return None
    return sorted(calls.values(), key=lambda item:item[0])


def attribute_assignments(engine, path, field):
    """Locate explicit Python assignments without assuming a common receiver type."""
    import ast
    import time
    from myagent.errors import PolicyError
    from .code_context import SourcePacket
    from .response_view import answer_context
    from .source_symbols import _paths, _scope, _screen_entries

    packet = SourcePacket(engine.workspace, max_chars=8000)
    scan = dict(entries_seen=0, files_read=0, decoded_utf8_bytes=0, unreadable_entries=0, stopped_reason=None)
    deadline = time.monotonic() + 1.5
    _, root = _scope(engine.workspace, path)
    entries = (e for e in _paths(engine.workspace,root,deadline,scan) if e[0].endswith('.py'))
    sites = []

    def collect(node, owner=None):
        if isinstance(node, (ast.FunctionDef,ast.AsyncFunctionDef)):
            owner = node
        elif isinstance(node, ast.ClassDef):
            owner = None
        elif isinstance(node, (ast.Assign,ast.AnnAssign,ast.AugAssign)):
            if owner and node.value is not None:
                targets = node.targets if isinstance(node,ast.Assign) else [node.target]
                for target in targets:
                    if (isinstance(target,ast.Attribute) and target.attr == field
                            and isinstance(target.value,ast.Name)):
                        sites.append((file,owner.name,owner.lineno,target.value.id,target.lineno,node.end_lineno))
            return
        for child in ast.iter_child_nodes(node):
            if isinstance(child,(ast.stmt,ast.ExceptHandler,ast.match_case)):
                collect(child,owner)

    for file, size in _screen_entries(engine.workspace,entries,field.casefold(),deadline,scan,4096):
        if size > 256000:
            continue
        scan['files_read'] += 1
        scan['decoded_utf8_bytes'] += size
        try:
            packet.read(file)
            text = packet.texts[file]
            if len(text.encode())<=256000 and field in text:
                collect(ast.parse(text))
        except (OSError, PolicyError, ValueError, SyntaxError, RecursionError):
            scan['unreadable_entries'] += 1
        if len(sites)>=16 or time.monotonic()>=deadline:
            break
    rows = []
    for file, name, line, receiver, start, end in sites[:16]:
        header = packet.add(file,line,line,role='caller_header',max_chars=500)
        statement = packet.add(file,start,end,role='statement',max_chars=1200)
        if header and statement and any(s['claim_id']==statement and s['end_line']>=end for s in packet.snippets):
            rows.append((name,receiver,header,statement))
    if not rows:
        return None
    data = answer_context({'data':{'snippets':packet.snippets},'error':None},engine.workspace,compact=False)['data']
    citations = {s['claim_id']:r['citation'] for s,r in zip(packet.snippets,data['sources'].values(),strict=True)}
    lines = [f'`{name}`{citations[header]} 给 `{receiver}.{field}` 赋值。{citations[statement]}'
             for name,receiver,header,statement in rows]
    lines.append('仅列本次找到的 Python 函数内直接属性赋值。未追踪动态写入，未确认同名属性属于同一类型。')
    data.update(answer_markers='\n'.join(lines),exhaustive=False)
    return LocalAnswer(render_declaration(engine,data,field,None),
        {(s['file_path'],s['file_hash']) for s in data['sources'].values()},data)


def _class_field_sites(engine, path, symbol, field):
    """Cite direct receiver writes and calls in one top-level class, without executing it."""
    import ast
    from .code_context import SourcePacket
    from .response_view import answer_context
    packet = SourcePacket(engine.workspace, max_chars=6000)
    packet.read(path)
    try:
        tree = ast.parse(packet.texts[path])
        owner, = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == symbol]
    except (SyntaxError, ValueError, RecursionError):
        return None
    packet.add(path, owner.lineno, owner.lineno, role='target', metadata={'symbol':symbol})
    findings = []
    for fn in owner.body:
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        params = fn.args.posonlyargs + fn.args.args
        if not params or params[0].arg != 'self':
            continue
        if any(isinstance(d, ast.Name) and d.id in ('staticmethod','classmethod') for d in fn.decorator_list):
            continue
        pending = list(fn.body)
        sites = _local_field_sites(fn,field)
        if sites is None or any(len(text)>320 for _,_,text in sites):
            return None
        while pending:
            node = pending.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(node, ast.AnnAssign) and node.value is None:
                continue
            pending.extend(ast.iter_child_nodes(node))
            action = _field_operation(node, field)
            if not action:
                continue
            if action == '调用':
                action = f'调用 `{node.func.attr}()`'
            else:
                action += '下标' if isinstance(node, ast.Subscript) else '字段'
            sites.append((node.lineno, node.end_lineno, action))
        if not sites:
            continue
        packet.add(path, fn.lineno, fn.lineno, role='method', metadata={'symbol':fn.name})
        for start, end, action in sorted(sites):
            if len(findings) >= 16:
                return None
            packet.add(path, start, end, role='statement', metadata={'symbol':fn.name})
            findings.append((fn.name, fn.lineno, action, start, end))
    if not findings or packet.omitted:
        return None
    data = {'path':path, 'target_symbol':symbol, 'snippets':packet.snippets}
    result = answer_context({'data':data, 'error':None, 'provenance':[]},engine.workspace,compact=False)['data']
    def citation(line, end):
        return next(s['citation'] for s in result['sources'].values() if s['line'] <= line <= end <= s['end_line'])
    summary = [f'`{symbol}` 中 `self.{field}` 的操作。局部引用仅表示源码赋值关系，未追踪动态属性、嵌套函数或继承。 '
               f'{citation(owner.lineno, owner.lineno)}']
    for prefix, title in (('', '直接写入或删除'), ('调用 ', '字段上的方法调用（是否改变内容取决于实际类型）'),
                          ('局部引用 ', '经局部变量访问（未确认运行时对象身份）')):
        group = [f for f in findings if (f[2].startswith(prefix) if prefix else f[2].startswith(('写入','删除')))]
        if not group:
            continue
        summary.append(title)
        for method, line, action, start, end in group:
            refs = dict.fromkeys([citation(line,line),citation(start,end)])
            summary.append(f'- `{method}` {action} ' + ' '.join(refs))
    result['answer_markers'] = '\n'.join(summary)
    return result


def declaration_evidence(engine, path, symbol, intent):
    from .services import code_context
    from .response_view import answer_context

    if isinstance(intent, tuple) and intent[0]=='field_sites':
        return _class_field_sites(engine, path, symbol, intent[1]) if path.endswith('.py') else None
    raises = isinstance(intent, tuple) and intent[0] == 'raises'
    field = intent[1] if isinstance(intent, tuple) and intent[0] == 'field' else None
    parameter = intent[1] if isinstance(intent, tuple) and not raises and not field else None
    forwarding = parameter and intent[0] == 'forwarding'
    mutation = intent == 'input_mutation'
    python = path.endswith('.py')
    body_lookup = _body_lookup(intent)
    if not python and (field or mutation or intent == 'assertions' or (body_lookup and not path.endswith(_JS))):
        return None
    if parameter or mutation:
        intent = 'signature'
    if intent == 'signature' and not path.endswith(('.py', *_JS)):
        return None
    full = forwarding or intent == 'source' or body_lookup
    response = code_context(engine, path, symbol=symbol, mode='source', max_related=0,
                            include_tests=False, max_chars=24000 if full else 3000)
    if response.get('error'):
        raise ValueError(response['error'])
    data = response['data']
    coverage = data.get('target_coverage') or {}
    if (data.get('target_resolution') != 'unique_in_current_file' or not coverage.get('extent_verified')
            or data.get('budget_exceeded') or (full and not coverage['complete'])):
        return None
    first = coverage['declaration_start_line']
    last = coverage['declaration_end_line'] if full else first
    for row in data['snippets']:
        if row['role'] != 'target' or not row['line'] <= first <= last <= row['end_line']:
            continue
        lines = row['text'].split('\n')[first-row['line']:coverage['declaration_end_line']-row['line']+1]
        if forwarding and python:
            fn = _python_function(lines)
            calls = direct_arguments(fn, parameter) if fn else None
            if not calls:
                return None
        if intent == 'signature':
            signature = (_signature(lines, symbol) if path.endswith('.py') else
                         _javascript_signature(engine, row, coverage, symbol, lines))
            if not signature:
                return None
            last = first + signature[0] - 1
            if parameter and not python:
                from .javascript_parameters import parameters, argument_sites
                items = parameters(signature[2])
                if parameter not in items:
                    return None
                identifier, js_parameter = items[parameter]
                if forwarding:
                    calls = argument_sites(signature[2], identifier, first)
                    if not calls:
                        return None
        if not forwarding:
            lines = lines[:last-first+1]
        if (len(lines) < last-first+1 or any(not line.startswith(f'{n}: ') for n,line in enumerate(lines,first))
                or any(not ch.isprintable() and ch != '\t' for line in lines for ch in line)):
            return None
        # Reissue a marker for the exact excerpt; never reuse an ID for a different span.
        snippet = {'file_path':row['file_path'], 'file_hash':row['file_hash'], 'line':first,
                   'end_line':last, 'role':'target', 'text':'\n'.join(lines[:last-first+1]), 'symbol':data['target_symbol']}
        selected = {k:data[k] for k in ('path','target_symbol','target_resolution')}
        selected['snippets'] = [snippet]
        if body_lookup:
            if python:
                parsed = _body_facts(lines, intent)
                if parsed is None:
                    return None
                facts, no_writes = parsed
            else:
                facts = _js_body_facts(data, first, last, intent)
                flow = data.get('syntax_flow') or {}
                # An empty projection can also mean an unsupported guard or a cut-off trace.
                no_writes = (intent == 'field_writes' and not facts and flow.get('status') == 'analyzed'
                             and not any(r['kind']=='collection_call' for r in flow['facts'])
                             and flow.get('file_hash') == row['file_hash'] and not flow.get('scan_stopped')
                             and flow.get('facts_omitted') == 0 and flow.get('no_assignment_syntax') is True)
            if not facts and not no_writes:
                return None
            for start, end in dict.fromkeys((a,b) for a,b,_ in facts):
                if start or first+end != last:
                    selected['snippets'].append({**snippet, 'role':'statement', 'line':first+start,
                        'end_line':first+end, 'text':'\n'.join(lines[start:end+1])})
        if forwarding:
            for start, end, _, _ in calls:
                if first+start == first and first+end == last:
                    continue
                selected['snippets'].append({**snippet, 'role':'argument', 'line':first+start,
                    'end_line':first+end, 'text':'\n'.join(lines[start:end+1])})
        result = answer_context({'data':selected,'error':None,'provenance':[]},engine.workspace,compact=False)['data']
        if body_lookup:
            citations = {(r['line'], r['end_line']):r['citation'] for r in result['sources'].values()}
            if any((first+a,first+b) not in citations for a,b,_ in facts):
                return None
            if raises:
                scope = '以下是匹配的显式异常语句。仅按源码拼写查找，未判断内部捕获或间接异常。'
                if not python:
                    scope += '只列当前函数体内的 throw，条件仅含包围它的分支。'
                elif any('assert ' in text for _,_,text in facts):
                    scope += '启用断言且条件为假时，assert 触发 AssertionError。'
            elif intent == 'assertions':
                scope = '启用断言时，执行到下列 assert 且条件为假会触发 AssertionError，仅列出显式断言。'
            elif field and no_writes:
                scope = f'在该方法体中未发现直接写入或删除 `self.{field}` 的语句。别名、调用或容器操作仍可能改变内容。'
            elif python:
                scope = '以下列出写入、删除及方法调用。调用效果取决于实际类型。局部引用只表示源码赋值关系，方法返回的对象可能是新对象。'
            elif no_writes:
                scope = '在所示函数体中未发现直接的属性或下标赋值、自增或自减。调用其他函数仍可能改变状态。'
            else:
                scope = '列出直接赋值、更新及 this 字段上的常见集合操作。调用效果取决于实际类型，条件仅含包围分支，未追踪别名或回调。'
            def inline(text):
                fence = '`' * (1 + max((len(r) for r in re.findall(r'`+', text)), default=0))
                return fence + text + fence
            result['answer_markers'] = '\n'.join([f'`{symbol}` {scope} {citations[first,last]}',
                *(f'- {inline(text)} {citations[first+a,first+b]}' for a,b,text in facts)])
        if forwarding:
            result['direct_arguments'] = [{'callee_spelling':callee,'argument':slot,'line':first+start,
                                           'end_line':first+end} for start,end,callee,slot in calls]
        if intent == 'signature':
            result['signature'] = signature[1]
            if mutation:
                import time
                from .code_context import SourcePacket
                from .parameter_flow import _module_function, immutable_inputs
                packet = SourcePacket(engine.workspace, max_chars=0)
                packet.read(path, row['file_hash'])
                fn = _module_function(packet, path, symbol, time.monotonic()+1)
                if not fn or fn.lineno != first or not (inputs := immutable_inputs(packet, path, fn)):
                    return None
                result['immutable_input_annotations'] = inputs
            if parameter:
                result['parameter'] = _parameter(signature[1], parameter) if python else js_parameter
                if not result['parameter']:
                    return None
        return result
    return None


def declaration_answer(engine, path, symbol, intent):
    data = declaration_evidence(engine, path, symbol, intent)
    if not data:
        return None
    return render_declaration(engine, data, symbol, intent)


def argument_notes(data):
    groups = {}
    for call in data.get('direct_arguments', []):
        witness = next(s for s in data['sources'].values() if s['line'] == call['line'] and s['end_line'] == call['end_line'])
        groups.setdefault((call['callee_spelling'],call['argument']), {})[witness['citation']] = None
    for (callee, arg), citations in groups.items():
        slot = f'第 {arg} 个位置参数' if isinstance(arg, int) else f'关键字参数 `{arg}`'
        yield f"源码将 `{data['parameter']['name']}` 传给 `{callee}` 的{slot}。{' '.join(citations)}"


def render_declaration(engine, data, symbol, intent):
    from .answer_rendering import render_answer_citations
    row = next(iter(data['sources'].values()))
    link = row['citation']
    if 'answer_markers' in data:
        text = data['answer_markers']
    elif intent == 'location':
        text = f'`{symbol}`: {link}'
    elif intent == 'input_mutation':
        from .parameter_flow import input_note
        text = f"调用 `{symbol}` 时，{input_note(data['immutable_input_annotations'])}{link}"
    elif parameter := data.get('parameter'):
        expr = parameter['default_expression']
        default = f'默认值表达式为 `{expr}`' if expr is not None else '没有默认值'
        if 'position' in parameter:
            if expr is not None:
                default += '，省略或传入 `undefined` 时使用该表达式'
            elif parameter.get('optional'):
                default = '标记为可选，没有显式默认值，省略时为 `undefined`'
            else:
                default = '没有显式默认值'
        text = f"`{symbol}` 的声明中，`{parameter['name']}` {parameter['mode']}，{default}。{link}"
        text = '\n'.join([text, *argument_notes(data)])
    else:
        text = link
    linked, report = render_answer_citations(text, data['sources'], engine.workspace, require_supplied_ranges=True)
    if report['status'] == 'rejected':
        raise ValueError('Source changed or declaration citation invalid; retry with current source')
    if 'answer_markers' in data or intent in ('location', 'input_mutation') or data.get('parameter'):
        return linked
    code = data.get('signature') or '\n'.join(line.partition(': ')[2] for line in row['text'].split('\n'))
    fence = '`' * max([3, *(len(run)+1 for run in re.findall(r'`+', code))])
    return f'{linked}\n{fence}\n{code}\n{fence}'

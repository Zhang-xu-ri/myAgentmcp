"""Bounded selection of pytest callers in the trusted HEAD snapshot."""
import ast
from collections import Counter
import shlex
import tomllib
from pathlib import Path
import subprocess

from .contract_verification import _git

_FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)


def _scope_nodes(scope):
    pending = list(scope.body)
    while pending:
        node = pending.pop()
        yield node
        if not isinstance(node, (*_FUNCTION, ast.ClassDef, ast.Lambda)):
            pending.extend(ast.iter_child_nodes(node))


def _bindings(scope):
    names = Counter()
    for node in _scope_nodes(scope):
        if isinstance(node, (*_FUNCTION, ast.ClassDef)):
            names[node.name] += 1
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names[node.id] += 1
        elif isinstance(node, ast.alias):
            names[node.asname or node.name.split('.')[0]] += 1
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            names[node.name] += 1
        elif isinstance(node, ast.MatchMapping) and node.rest:
            names[node.rest] += 1
    return names


def build_tools(workspace, head):
    if workspace.is_protected('pyproject.toml'):
        return {}
    try:
        blob = head + ':pyproject.toml'
        if int(_git(workspace,'cat-file','-s',blob)) > 256000:
            return {}
        config = tomllib.loads(_git(workspace,'cat-file','blob',blob).decode('utf-8-sig'))
        return config['tool'] if isinstance(config.get('tool'),dict) else {}
    except (ValueError,RecursionError,subprocess.CalledProcessError):
        return {}


def declared_plugins(workspace, head):
    """Preserve allowlisted -p pairs when the verification runner clears project addopts."""
    try:
        opts = build_tools(workspace,head).get('pytest',{}).get('ini_options',{}).get('addopts',[])
        if isinstance(opts,str):
            opts = shlex.split(opts)
    except (ValueError,AttributeError):
        return []
    if not isinstance(opts,list):
        return []
    return [item for flag,plugin in zip(opts,opts[1:]) if flag=='-p' and plugin in ('pytester','pytest_mock')
            for item in (flag,plugin)]


def raises_not_implemented(workspace, head, path, symbol):
    """Only an explicit stub in the pinned baseline permits red-to-green tests."""
    from .source_flow import python_placeholder
    blob = f'{head}:{path}'
    try:
        if int(_git(workspace, 'cat-file', '-s', blob)) > 1_048_576:
            return False
        source = _git(workspace, 'cat-file', 'blob', blob).decode('utf-8')
        scope = ast.parse(source)
        *owners, name = symbol.split('.')
        for owner in owners:
            classes = [n for n in scope.body if isinstance(n, ast.ClassDef) and n.name == owner]
            if len(classes) != 1 or classes[0].decorator_list or _bindings(scope)[owner] != 1:
                return False
            scope = classes[0]
        functions = [n for n in scope.body
                     if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name]
    except (SyntaxError, ValueError, RecursionError, subprocess.CalledProcessError):
        return False
    if len(functions) != 1 or functions[0].decorator_list or _bindings(scope)[name] != 1:
        return False
    fn = functions[0]
    statements = fn.body[1:] if ast.get_docstring(fn, clean=False) is not None else fn.body
    return (len(statements) == 1 and isinstance(statements[0], ast.Raise)
            and python_placeholder(ast.get_source_segment(source, statements[0]),
                {'name':name, 'qualified_name':symbol, 'kind':'method' if owners else 'function'}))


def _imports(tree):
    counts = _bindings(tree)
    if counts['*']:
        return {}
    aliases = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for item in node.names:
                base = item.name.split('.')[0]
                aliases[item.asname or base] = (item.name if item.asname else base, node)
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            for item in node.names:
                aliases[item.asname or item.name] = (node.module + '.' + item.name, node)
    return {k:v for k,v in aliases.items() if counts[k] == 1}


def _locals(fn):
    args = fn.args
    names = _bindings(fn)
    names.update(a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg) if a)
    return names


def _import_reference(attr, aliases, shadowed=()):
    parts = []
    while isinstance(attr, ast.Attribute):
        parts.append(attr.attr)
        attr = attr.value
    if isinstance(attr, ast.Name) and attr.id in aliases and attr.id not in shadowed:
        module, node = aliases[attr.id]
        return '.'.join([module, *reversed(parts)]), node
    return None, None


def _construction(call, aliases, shadowed):
    if not isinstance(call, ast.Call):
        return None, None
    name, node = _import_reference(call.func, aliases, shadowed)
    if name and name.endswith('.__new__'):
        owner = name.removesuffix('.__new__')
        if not call.args or _import_reference(call.args[0], aliases, shadowed)[0] != owner:
            return None, None
        return owner, node
    return name, node


def _method_routes(tree, symbol):
    """Candidate routes only. Runtime verification still requires entry to the target."""
    owner, _, method = symbol.rpartition('.')
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    counts = _bindings(tree)
    base = next((n for n in classes if n.name == owner), None)
    if not base or counts[owner] != 1 or base.decorator_list or base.keywords:
        return {}
    names = _bindings(base)
    if names[method] != 1 or not any(isinstance(n, _FUNCTION) and n.name == method for n in base.body):
        return {}
    entries = [method]
    for fn in base.body:
        if not isinstance(fn, _FUNCTION) or fn.name == method or fn.decorator_list or names[fn.name] != 1:
            continue
        args = fn.args.posonlyargs + fn.args.args
        if not args or args[0].arg != 'self' or _bindings(fn)['self']:
            continue
        if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == method
               and isinstance(n.func.value, ast.Name) and n.func.value.id == 'self' for n in _scope_nodes(fn)):
            entries.append(fn.name)
        if len(entries) >= 4:
            break
    routes = {name:{owner} for name in entries}
    for cls in classes:
        if (counts[cls.name] != 1 or cls.decorator_list or cls.keywords or len(cls.bases) != 1
                or not isinstance(cls.bases[0], ast.Name) or cls.bases[0].id != owner or cls.lineno <= base.lineno):
            continue
        overridden = _bindings(cls)
        for name in entries:
            if not overridden[name] and not overridden[method]:
                routes[name].add(cls.name)
    return routes


def function_routes(tree, symbol, *, navigation=False):
    """One hop from an unambiguous module function to same-module call sites."""
    counts = _bindings(tree)
    if counts['*'] or counts[symbol] != 1 or not any(
            isinstance(n, _FUNCTION) and n.name == symbol and not n.decorator_list for n in tree.body):
        return {}
    # Completion may show lexical calls in decorated classes and the single
    # implementation following overload stubs. Never expand test discovery.
    imports = _imports(tree) if navigation else {}
    routes = {}
    for scope in [tree, *(n for n in tree.body if isinstance(n, ast.ClassDef)
                         and counts[n.name] == 1 and (navigation or not n.decorator_list) and not n.keywords)]:
        names = counts.copy() if scope is tree else _bindings(scope)
        if navigation:
            for stub in scope.body:
                if (isinstance(stub, _FUNCTION) and len(stub.decorator_list)==1 and len(stub.body)==1
                        and isinstance(stub.body[0], ast.Expr) and isinstance(stub.body[0].value, ast.Constant)
                        and stub.body[0].value.value is Ellipsis and _import_reference(stub.decorator_list[0], imports)[0]
                        in ('typing.overload', 'typing_extensions.overload')):
                    names[stub.name] -= 1
        for fn in scope.body:
            if (not isinstance(fn, _FUNCTION) or fn.decorator_list or names[fn.name] != 1
                    or fn.name == symbol or _locals(fn)[symbol]):
                continue
            sites = sorted(((n.lineno, n.end_lineno, min(fn.end_lineno, n.end_lineno+3)) if navigation
                            else (n.lineno, n.end_lineno))
                           for n in _scope_nodes(fn) if isinstance(n, ast.Call)
                           and isinstance(n.func, ast.Name) and n.func.id == symbol)
            if sites:
                routes[fn.name if scope is tree else scope.name + '.' + fn.name] = sites[:6]
                if len(routes) == 4:
                    return routes
    return routes


def _head_tree(workspace, head, path):
    if workspace.is_protected(path):
        return None
    blob = f'{head}:{path}'
    try:
        if int(_git(workspace, 'cat-file', '-s', blob)) <= 512_000:
            return ast.parse(_git(workspace, 'cat-file', 'blob', blob))
    except (SyntaxError, ValueError, RecursionError, subprocess.CalledProcessError):
        pass
    return None


def _export_routes(workspace, head, path, module, routes):
    """Only explicit imports in the immediate package, never infer by spelling."""
    package, _, leaf = module.rpartition('.')
    if not package or Path(path).stem != leaf or not routes:
        return
    init = _head_tree(workspace, head, Path(path).with_name('__init__.py').as_posix())
    if not init or (counts := _bindings(init))['*']:
        return
    remaining = 4
    for node in init.body:
        if not isinstance(node, ast.ImportFrom) or (node.level, node.module) not in ((1, leaf), (0, module)):
            continue
        for item in node.names:
            name = item.asname or item.name
            if counts[name] == 1:
                for route in routes:
                    root, dot, method = route.partition('.')
                    if root == item.name:
                        yield package, name + dot + method
                        remaining -= 1
                        if not remaining:
                            return


def _callers(source, module, symbol, *, group_classes=False, exceptions=None, receivers=None, simple=None):
    tree = source if isinstance(source, ast.Module) else ast.parse(source)
    aliases = _imports(tree)

    def qualified(attr):
        return _import_reference(attr, aliases)[0]

    owner, _, method = symbol.rpartition('.')
    types = {module + '.' + name for name in receivers or (owner,)}

    def method_calls(fn, helpers, shadowed):
        bindings = _bindings(fn)

        def constructs(node):
            return _construction(node, aliases, shadowed)[0] in types

        local = {n.name:n for n in fn.body if isinstance(n, _FUNCTION)
                 and not n.decorator_list and bindings[n.name] == 1}
        forwarded = {}
        for name, inner in local.items():
            rebound = _bindings(inner)
            forwarded[name] = {c.func.value.id for c in _scope_nodes(inner) if isinstance(c, ast.Call)
                               and isinstance(c.func, ast.Attribute) and c.func.attr == method
                               and isinstance(c.func.value, ast.Name) and not rebound[c.func.value.id]}
        # Repeated assignments are acceptable only when all construct the same type.
        assigned = [(s.targets[0].id, s.end_lineno) for s in fn.body if isinstance(s, ast.Assign)
                    and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name) and constructs(s.value)]
        counts = Counter(name for name, _ in assigned)
        first = {name:line for name, line in reversed(assigned) if counts[name] == bindings[name]}

        def instance(expr):
            return constructs(expr) or (isinstance(expr, ast.Name) and expr.id in first and first[expr.id] < expr.lineno)

        def roundtrip(call):
            # Unpickling invokes __setstate__ implicitly. Only select a nested
            # loads(dumps(x)) with an identifiable instance or literal loop.
            if (method != '__setstate__' or not call.args or not isinstance(call.args[0], ast.Call)
                    or _import_reference(call.func, aliases, shadowed)[0] != 'pickle.loads'):
                return False
            dump = call.args[0]
            if not dump.args or _import_reference(dump.func, aliases, shadowed)[0] != 'pickle.dumps':
                return False
            obj = dump.args[0]
            if instance(obj):
                return True
            return isinstance(obj, ast.Name) and bindings[obj.id] == 1 and any(
                isinstance(loop, ast.For) and isinstance(loop.target, ast.Name) and loop.target.id == obj.id
                and isinstance(loop.iter, (ast.Tuple, ast.List)) and any(constructs(v) for v in loop.iter.elts)
                and any(call in ast.walk(stmt) for stmt in loop.body) for loop in fn.body)

        hits = set()
        for n in _scope_nodes(fn):
            if not isinstance(n, ast.Call):
                continue
            if _import_reference(n.func, aliases, shadowed)[0] == module + '.' + symbol or roundtrip(n):
                hits.add(n)
            elif isinstance(n.func, ast.Attribute):
                obj = n.func.value
                if n.func.attr == method and instance(obj):
                    hits.add(n)
                elif (n.func.attr in helpers and isinstance(obj, ast.Name) and obj.id == 'self'
                      and not bindings['self']):
                    hits.add(n)
            elif isinstance(n.func, ast.Name) and (inner := local.get(n.func.id)) and inner.lineno < n.lineno:
                if any(instance(arg) and param.arg in forwarded[inner.name]
                       for arg, param in zip(n.args, [*inner.args.posonlyargs, *inner.args.args])):
                    hits.add(n)
        return hits

    def checks_exception(stmt, hits, shadowed):
        return (isinstance(stmt,ast.With) and any(isinstance(item.context_expr,ast.Call)
                and _import_reference(item.context_expr.func, aliases, shadowed)[0]=='pytest.raises' for item in stmt.items)
                and any(n in hits for body in stmt.body for n in ast.walk(body)))

    for node in tree.body:
        methods = isinstance(node, ast.ClassDef) and node.name.startswith('Test')
        dedicated = (group_classes and methods and not node.bases and not node.decorator_list
                     and node.name[4:].replace('_', '').casefold() == symbol.replace('_', '').casefold())
        functions = [fn for fn in (node.body if methods else [node]) if isinstance(fn, _FUNCTION)]
        tests = [fn for fn in functions if fn.name.startswith('test_')]
        helpers = set()
        if owner and methods and group_classes:
            bindings = _bindings(node)
            helpers = {fn.name for fn in functions if not fn.name.startswith('test')
                       and not fn.decorator_list and bindings[fn.name] == 1 and method_calls(fn, (), _locals(fn))}
        callers = []
        for fn in tests:
            shadowed = _locals(fn)
            hits = method_calls(fn, helpers, shadowed) if owner else {
                n for n in _scope_nodes(fn)
                if isinstance(n, ast.Call) and _import_reference(n.func, aliases, shadowed)[0] == module + '.' + symbol}
            if hits:
                selector = (node.name + '::' if methods else '') + fn.name
                callers.append(selector)
                if (simple is not None and not fn.decorator_list and not fn.args.kwonlyargs
                        and len(fn.args.posonlyargs + fn.args.args) == int(methods)):
                    simple.add(selector)
                if exceptions is not None and any(checks_exception(stmt, hits, shadowed) for stmt in _scope_nodes(fn)):
                    exceptions.add(selector)
            else:
                dedicated = False
        # Keep a small, mostly related suite together when individual node IDs
        # would exceed the selector budget. The runner still requires actual entry.
        compact = (owner and methods and group_classes and 6 < len(callers)
                   and len(tests) <= min(24, 2 * len(callers)) and not node.decorator_list
                   and not node.keywords and [qualified(b) for b in node.bases] in ([], ['unittest.TestCase'])
                   and not any(fn.decorator_list or fn.name.startswith('test') and fn not in tests for fn in functions))
        if compact or dedicated and len(callers) > 1:
            yield node.name
        else:
            yield from callers


def discover(workspace, path, symbol):
    parts = list(Path(path).with_suffix('').parts)
    if parts and parts[0] in ('src', 'Lib'):
        parts.pop(0)
    if parts and parts[-1] == '__init__':
        parts.pop()
    if not path.endswith('.py') or not parts or not all(p.isidentifier() for p in [*parts, *symbol.split('.')]):
        raise ValueError('Automatic test discovery requires a Python function or qualified method')
    short = symbol.rsplit('.', 1)[-1]
    head = _git(workspace, 'rev-parse', '--verify', 'HEAD').decode().strip()
    module = '.'.join(parts)
    selected = _selectors(workspace, head, path, symbol, {(module, symbol): None})
    if not selected and symbol.count('.') <= 1 and (tree := _head_tree(workspace, head, path)):
        if '.' in symbol:
            methods = _method_routes(tree, symbol)
            if len(methods) > 1 or len(methods.get(short, {})) > 1:
                routes = {(module, symbol.removesuffix(short) + name): types for name, types in methods.items()}
                selected = _selectors(workspace, head, path, symbol, routes)
        elif callers := function_routes(tree, symbol):
            routes = {(module, name): None for name in callers}
            routes.update(dict.fromkeys(_export_routes(workspace, head, path, module, callers)))
            selected = _selectors(workspace, head, path, symbol, routes, indirect=True)
    if not selected:
        raise ValueError('No direct pytest callers found in bounded HEAD search; specify --from-tests')
    return head, selected


def _selectors(workspace, head, path, symbol, routes, *, indirect=False):
    short = symbol.rsplit('.', 1)[-1]
    names = dict.fromkeys(target.rsplit('.', 1)[-1] for _, target in routes)
    patterns = [arg for name in names for arg in ('-e', name)]
    if '__setstate__' in names:
        patterns.extend(['-e','pickle'])
    try:
        matches = _git(workspace, 'grep', '-lz', '-Fw', *patterns, head, '--',
                       'test_*.py', '*/test_*.py', '*_test.py')
    except subprocess.CalledProcessError as exc:
        if exc.returncode != 1:
            raise
        matches = b''
    paths = [entry.decode().removeprefix(head + ':') for entry in matches.split(b'\0') if entry]
    paths = [p for p in paths if not workspace.is_protected(p) and '::' not in p]
    stem = Path(path).stem.lstrip('_')
    paths.sort(key=lambda p: (Path(p).stem not in {f'test_{stem}', f'{stem}_test'}, p))
    named, related, direct = [], [], []
    standalone = set()
    exact = False
    prefix = 'test_' + short.lstrip('_')
    family = prefix.rsplit('_',1)[0] + '_' if prefix.count('_') >= 3 else None
    remaining = 4_000_000
    for test in paths[:24]:
        blob = f'{head}:{test}'
        size = int(_git(workspace, 'cat-file', '-s', blob))
        if size > min(512_000, remaining):
            continue
        remaining -= size
        try:
            source = ast.parse(_git(workspace, 'cat-file', 'blob', blob))
            exceptions = set()
            callers = {}
            simple = set() if indirect else None
            for (module, target), receivers in routes.items():
                callers.update(dict.fromkeys(_callers(source, module, target, group_classes=not indirect,
                                                      exceptions=exceptions, receivers=receivers, simple=simple)))
            if simple:
                standalone.update(test + '::' + node for node in simple)
            for node in callers:
                name = node.split('::')[-1]
                test_class = node.startswith('Test') and '::' not in node
                if test_class or name == prefix or name.startswith(prefix + '_'):
                    group = named
                    exact |= test_class or name == prefix
                elif family and name.startswith(family):
                    group = related
                elif node in exceptions:
                    group = related
                else:
                    group = direct
                group.append(test + '::' + node)
        except (SyntaxError, ValueError, RecursionError):
            continue
        if len(named) >= 6:
            break
    # A suffix match such as test_convert_empty covers a particular case.
    # Keep other direct callers in that file when there is no exact suite.
    if named and (not exact or '.' in symbol):
        files = {row.partition('::')[0] for row in named}
        related.extend(row for row in direct if row.partition('::')[0] in files)
    ranked = list(dict.fromkeys(named + related if named else related + direct))
    # Indirect routes can fan out to integration tests requiring extra fixtures.
    if standalone:
        return [row for row in ranked if row in standalone][:6] or ranked[:6]
    return ranked[:6]

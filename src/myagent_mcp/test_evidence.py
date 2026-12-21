"""Bounded current test source, independent of code-index availability."""
from __future__ import annotations

import ast
from collections import deque
from itertools import chain, islice
import hashlib
import os
from pathlib import Path
import re
import stat
import time

from myagent.code_index import CodeIndex
from myagent.errors import PolicyError
from myagent.path_classification import is_test_path
from myagent.workspace import decode_text
from .guards import StaleIndexError


def declaration_test_names(target: dict | None, declarations: list[dict]) -> list[str]:
    if not target:
        return []
    # Go methods are not lexically nested inside their receiver declaration.
    # The transient parser supplies its exact source spelling; in particular
    # short methods such as Do must not lose their only useful search anchor.
    if target.get('receiver_type') and target.get('source_extent') == 'go-function-declaration':
        return list(dict.fromkeys([target['name'], target['receiver_type']]))
    # Prefer the requested method's own spelling. The owning type remains a
    # fallback for indirect/protocol uses that do not mention the method.
    owners = [row for row in declarations if row['kind'] in {'class', 'interface'} and
              row['start_line'] <= target['start_line'] <= target['end_line'] <= row['end_line']]
    owners.sort(key=lambda row: row['end_line'] - row['start_line'])
    if owners and target['name'].startswith('__') and target['name'].endswith('__'):
        return [owners[0]['name']]
    return list(dict.fromkeys([target['name'], *([owners[0]['name']] if owners else [])]))


def _companion_paths(source_paths, *, implementation_prefixes=False):
    ignored = {part.casefold() for part in CodeIndex.IGNORED_DIRECTORIES}
    for source in islice(source_paths, 4):
        path = Path(source)
        if path.is_absolute() or any(part.startswith('.') or part.casefold() in ignored for part in path.parts):
            continue
        if path.suffix == '.py':
            names = [f'test_{path.stem}.py', f'{path.stem}_test.py']
            public = path.stem.lstrip('_')
            if public and public != path.stem:
                names.append(f'test_{public}.py')
            if implementation_prefixes and public.startswith('py_') and len(public) > 3:
                names.append(f'test_{public[3:]}.py')
        elif path.suffix in {'.js', '.jsx', '.ts', '.tsx'}:
            names = [f'{path.stem}.{kind}{path.suffix}' for kind in ('test', 'spec')]
        elif path.suffix == '.go':
            names = [f'{path.stem}_test.go']
        else:
            continue
        for parent in (path.parent, path.parent / 'test', path.parent / 'tests',
                       Path('tests'), Path('test'), Path('testing')):
            for name in names:
                yield (parent / name).as_posix()


def _derived_output_companions(source_paths, output_kinds):
    """Prioritize common public-output suites when changed declarations expose them."""
    names = []
    if 'schema' in output_kinds:
        names.extend(('test_json_schema.py', 'test_schema.py', 'test_schemas.py'))
    if 'serialization' in output_kinds:
        names.extend(('test_serialization.py', 'test_serialize.py', 'test_dump.py'))
    ignored = {part.casefold() for part in CodeIndex.IGNORED_DIRECTORIES}
    for source in islice(source_paths, 4):
        path = Path(source)
        if path.is_absolute() or any(part.startswith('.') or part.casefold() in ignored for part in path.parts):
            continue
        for parent in (Path('tests'), Path('test'), Path('testing'),
                       path.parent / 'tests', path.parent / 'test'):
            for name in names:
                yield (parent / name).as_posix()


def _test_paths(workspace, deadline: float, metadata: dict):
    ignored = {name.casefold() for name in CodeIndex.IGNORED_DIRECTORIES}
    directories_seen = 0
    # Search test drivers before their potentially large input/snapshot trees.
    # Deferred folders remain eligible within the same global scan budget.
    roots = deque([workspace.root])
    def walk():
        while roots:
            folder = roots.popleft()
            if time.monotonic() >= deadline:
                metadata['stopped_reason'] = 'time_or_directory_budget'
                return
            if folder != workspace.root and folder.resolve() != folder:
                continue
            yield from os.walk(folder, followlinks=False)
    for root, dirs, files in walk():
        directories_seen += 1
        if time.monotonic() >= deadline or directories_seen > 1000:
            metadata['stopped_reason'] = 'time_or_directory_budget'
            return
        kept = []
        for name in dirs:
            if name.startswith('.') or name.casefold() in ignored:
                continue
            absolute = Path(root) / name
            relative = absolute.relative_to(workspace.root).as_posix()
            try:
                attrs = absolute.lstat()
                if (stat.S_ISLNK(attrs.st_mode) or
                        getattr(attrs, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0) or
                        workspace.is_protected(relative)):
                    continue
            except OSError:
                continue
            if name.casefold() in {'fixtures', '__fixtures__', '__snapshots__', 'testdata'}:
                roots.append(absolute)
            else:
                kept.append(name)
        dirs[:] = sorted(kept, key=lambda name: (name.casefold() not in {'test', 'tests', 'testing', 'spec', 'specs', '__tests__'}, name))
        for name in sorted(files):
            relative = (Path(root) / name).relative_to(workspace.root).as_posix()
            if is_test_path(relative) and not workspace.is_protected(relative):
                yield relative


def _protocol_calls(functions, aliases, method, deadline):
    """Lexical receiver hints only; never resolve arbitrary dunder calls by name."""
    calls = {}
    for function in functions:
        if time.monotonic() >= deadline:
            break
        instances = {}
        for statement in function.body:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            for node in ast.walk(statement):
                if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                    instances.pop(node.id, None)
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute) or node.func.attr != method:
                    continue
                receiver = node.func.value
                if isinstance(receiver, ast.Name) and receiver.id in instances:
                    calls[node.lineno] = instances[receiver.id]
            if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
                continue
            target, value = statement.targets[0], statement.value
            if not isinstance(target, ast.Name) or not isinstance(value, ast.Call):
                continue
            ctor = value.func
            if isinstance(ctor, ast.Attribute) and ctor.attr == '__new__':
                if not value.args or not isinstance(value.args[0], ast.Name) or not isinstance(ctor.value, ast.Name) or value.args[0].id != ctor.value.id:
                    continue
                ctor = ctor.value
            if isinstance(ctor, ast.Name) and ctor.id in aliases:
                instances[target.id] = statement.lineno
    return calls


def _match_window(path: str, source: str, lines: list[str], names: list[str], *, preferred_names=(), protocol_method=None,
                  runtime=None, deadline=float('inf'), diagnostic_line=None, companion=False,
                  named_group_budget=0, companion_test_names=(), question_terms=(), prefer_exception_examples=False,
                  completion=False):
    """Find an observed use and a test span; naming never establishes identity."""
    if path.endswith('_test.go'):
        from .go_tests import go_test_window
        parsed, window = go_test_window(path, source, names, preferred_names=preferred_names,
                                        deadline=deadline)
        if parsed:
            return window
    from .javascript_tests import javascript_test_window
    parsed, window = javascript_test_window(path, source, names, preferred_names=preferred_names,
                                            runtime=runtime, deadline=deadline, named_group_budget=named_group_budget,
                                            completion=completion)
    if parsed:
        return window
    pattern = re.compile(r'(?<![\w$])(?:' + '|'.join(re.escape(name) for name in names) + r')(?![\w$])')
    functions, imports, parents = [], [], {}
    usages = {}
    alias_origins = {name: name for name in names}
    tree = None
    if Path(path).suffix == '.py':
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError, RecursionError):
            pass
    if tree is not None:
        aliases = set(names)
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                parents[child] = node
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                imports.append((node.lineno, node.end_lineno))
                aliases.update(alias.asname for alias in node.names if alias.asname and alias.name.rsplit('.', 1)[-1] in names)
                alias_origins.update({alias.asname: alias.name.rsplit('.', 1)[-1] for alias in node.names
                                      if alias.asname and alias.name.rsplit('.', 1)[-1] in names})
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith('test'):
                functions.append(node)
        pattern = re.compile(r'(?<![\w$])(?:' + '|'.join(re.escape(name) for name in sorted(aliases)) + r')(?![\w$])')
        for node in ast.walk(tree):
            spelling = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None
            if spelling in alias_origins:
                usages.setdefault(node.lineno, set()).add(alias_origins[spelling])
    calls = {}
    if tree is not None and names and protocol_method and protocol_method in source:
        owners = {name for name, original in alias_origins.items() if original == names[0]}
        calls = _protocol_calls(functions, owners, protocol_method, deadline)
    candidates = []
    for number, line in enumerate(lines, 1):
        if diagnostic_line is not None and (number != diagnostic_line or tree is None):
            continue
        if number not in calls and (not pattern.search(line) or any(start <= number <= end for start, end in imports)):
            continue
        if line.lstrip().startswith(('#', '//', 'from ', 'import ', '*')):
            continue
        matched = (usages.get(number, set()) if tree is not None else
                   {alias_origins[match.group()] for match in pattern.finditer(line)})
        if number in calls:
            matched = {names[0], protocol_method}
        if not matched and diagnostic_line is None:
            continue
        enclosing = [node for node in functions if node.lineno <= number <= node.end_lineno]
        function = min(enclosing, key=lambda node: node.end_lineno - node.lineno) if enclosing else None
        # Prefer an actual test use over a module import/data declaration.
        candidates.append((-1 if number in calls else 2 if preferred_names and not set(preferred_names).intersection(matched) else 0,
                           function is None, number, function, matched))
    named = {}
    if companion and diagnostic_line is None:
        for function in functions:
            if function.name not in companion_test_names:
                continue
            named[function] = {'line':function.lineno, 'end_line':function.lineno,
                'reason':'companion_test_name',
                'interpretation':'Test name matches the target after removing a shared module-name suffix. '
                    'Navigation only; no call binding or coverage has been established.'}
            candidates.append((1, False, function.lineno, function, set()))
    if not candidates:
        return None
    exact = {f'test_{name}' for name in preferred_names}
    # For a named option, also surface its default-case counterpart when the
    # two tests have the same explicit pytest parameter table.
    focused, tables = set(), {}
    if question_terms and tree is not None:
        for fn in dict.fromkeys(row[3] for row in candidates if row[3] is not None):
            if time.monotonic() >= deadline:
                break
            if any(isinstance(node, ast.Call) and
                   alias_origins.get(getattr(node.func, 'id', None) or getattr(node.func, 'attr', None)) in preferred_names
                   and any(kw.arg in question_terms for kw in node.keywords)
                   for node in islice(ast.walk(fn), 2048)):
                focused.add(fn)
            for d in fn.decorator_list:
                if (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == 'parametrize'
                        and d.end_lineno - d.lineno <= 20):
                    tables[fn] = tuple(lines[d.lineno-1:d.end_lineno])
    if not focused and question_terms and preferred_names and not completion:
        # Focus by test-name terms only within the existing requested-use tier.
        terms = {word.lower() for word in question_terms if len(word)>=4} - {'test','tests','with','from'}
        terms.difference_update(part for name in names for part in name.lower().split('_'))
        for tier, _, _, fn, _ in candidates:
            if tier == 0 and fn and terms.intersection(fn.name.lower().split('_')):
                focused.add(fn)
    matching = {tables[fn] for fn in focused if fn in tables}
    behavior, invoked = {}, []
    if question_terms and preferred_names and not calls and not completion and tree is not None:
        for fn in islice(dict.fromkeys(r[3] for r in candidates if r[0]==0 and r[3]),64):
            if time.monotonic() >= deadline:
                break
            # For factories, constructing the object and actually invoking it
            # are different contracts. Prefer tests showing the second step
            # and parameterized comparisons over mere name/export mentions.
            results = {stmt.targets[0].id for stmt in fn.body if isinstance(stmt,ast.Assign)
                       and len(stmt.targets)==1 and isinstance(stmt.targets[0],ast.Name)
                       and isinstance(stmt.value,ast.Call) and alias_origins.get(getattr(stmt.value.func,'id',None)
                           or getattr(stmt.value.func,'attr',None)) in preferred_names}
            if not results:
                continue
            if fn in tables and any(isinstance(s,ast.Assert) for s in fn.body):
                behavior[fn] = 0
            elif any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in results
                     for n in islice(ast.walk(fn),512)):
                behavior[fn] = 1
                if not fn.decorator_list and fn.end_lineno-fn.lineno < 24:
                    invoked.append(fn)
    def rank(value):
        indirect, outside, number, function, _ = value
        priority = 0 if function in focused else 1 if tables.get(function) in matching else 2
        return indirect, outside, priority, function is None or function.name not in exact, behavior.get(function,2), number

    ordered = sorted(candidates, key=rank)
    # A test module need not share the production filename. Keep a few further
    # explicit requested-name uses as backfill; the caller still prefers hits
    # from other files before these additional windows.
    multiple = companion or bool(calls) or bool(tree is not None and preferred_names
        and set(preferred_names).intersection(ordered[0][4]))
    # Several ordinary cases must not exhaust a companion-file preview before
    # an explicit exceptional-input case. Preserve the first anchor and the
    # requested-name/owner tiers; this is source diversity, not execution coverage.
    exception_selection = {}
    if multiple and tree is not None:
        unique, visited = [], set()
        for row in ordered:
            if row[3] not in visited:
                visited.add(row[3])
                unique.append(row)
        # Keep the first use and any question-specific examples. A callable
        # assertRaisesRegex names both the actual API and its expected wording.
        # Prefer that witness to another ordinary use in the same selection tier.
        if prefer_exception_examples and len(unique) > 3 and preferred_names and not focused and not calls:
            choices = []
            for row in unique[:64]:
                if time.monotonic() >= deadline:
                    break
                fn = row[3]
                if fn is None or row[:2] != (0, False):
                    continue
                for statement in fn.body[:64]:
                    example = _exception_target(statement)
                    if not example:
                        continue
                    kind, name = example
                    if alias_origins.get(name) in preferred_names:
                        choices.append((kind, row, statement))
            selected = [unique[0]]
            for kind, row, statement in sorted(choices, key=lambda c: c[0] not in ('assertRaisesRegex', 'pytest.raises.match')):
                if row not in selected:
                    selected.append(row)
                    exception_selection[row[3]] = {'line':statement.lineno, 'end_line':statement.end_lineno,
                                                   'syntax':kind + ('_context' if isinstance(statement, ast.With) else '_callable')}
                if len(selected) == 3:
                    break
            if exception_selection:
                ordered = unique = selected + [row for row in unique if row not in selected]
        if len(unique) > 3 and unique[0][3] is not None:
            def exceptional(function):
                if function is None:
                    return None
                for node in islice(ast.walk(function), 2048):
                    if isinstance(node, ast.Raise):
                        return {'line':node.lineno, 'end_line':node.end_lineno, 'syntax':'raise_statement'}
                    if (isinstance(node, ast.With) and any(isinstance(item.context_expr, ast.Call)
                            and isinstance(item.context_expr.func, ast.Attribute)
                            and item.context_expr.func.attr == 'raises' for item in node.items)):
                        return {'line':node.lineno, 'end_line':node.lineno, 'syntax':'raises_context_spelling'}
                return None
            # Existing exceptional source among the first three needs no reorder.
            if not exception_selection and not any(exceptional(row[3]) for row in unique[:3]):
                for row in unique[3:64]:
                    if time.monotonic() >= deadline:
                        break
                    if row[:2] != unique[0][:2]:
                        continue
                    witness = exceptional(row[3])
                    if witness:
                        unique.remove(row)
                        unique.insert(1, row)
                        ordered = unique
                        exception_selection[row[3]] = witness
                        break
    windows, seen_functions = [], set()
    for _, _, number, function, matched in ordered:
        if windows and not companion and number not in calls and not set(preferred_names).intersection(matched):
            continue
        if function in seen_functions:
            continue
        seen_functions.add(function)
        window = _python_or_text_window(path, source, lines, number, function, matched, parents)
        if function in focused or tables.get(function) in matching or behavior.get(function)==0:
            first = min((d.lineno for d in function.decorator_list), default=function.lineno)
            if number - first <= 32:
                window['start'] = first
        if number in calls:
            window['selection_context'] = {'reason':'protocol_receiver_spelling', 'line':number,
                'end_line':number, 'assignment_line':calls[number], 'method':protocol_method,
                'interpretation':'Local constructor spelling and method call; runtime identity unverified.'}
        if function in named and not matched:
            window['selection'] = 'companion_test_name'
            window['selection_context'] = named[function]
        witness = exception_selection.get(function)
        if witness and window['start'] <= witness['line'] <= witness['end_line'] <= window['end']:
            window['selection_context'] = {**witness, 'reason':'exception_syntax_diversity',
                'interpretation':'Explicit exception syntax in this test body or its local fixture. '
                                 'Not proof that the target raises, catches, or executes this path.'}
        windows.append(window)
        if not multiple or function is None or len(windows) == 3:
            break
    first, *additional = windows
    if additional:
        first['additional_windows'] = additional
    if completion and tree is not None and preferred_names and multiple:
        first['contract_examples'] = _contract_examples(ordered, seen_functions, preferred_names, alias_origins, deadline, path, parents)
    elif invoked and multiple:
        first['contract_examples'] = [(fn.lineno,fn.end_lineno,selector) for fn in invoked
            if fn not in seen_functions and (selector := _pytest_selector(path,fn,parents))][:3]
    for _, _, _, function, _ in ordered:
        if function is not None and not any(
                w['start'] <= function.lineno <= function.end_lineno <= w['end'] for w in windows):
            first['next_test'] = {'line': function.lineno, 'end_line': function.end_lineno,
                                  'test_name': function.name}
            break
    return first


def _contract_examples(ordered, shown, preferred, aliases, deadline, path, parents):
    """Later direct examples can constrain results that the first few calls never check."""
    seen = set(shown)
    choices = []
    for tier, _, _, fn, _ in ordered[:96]:
        if time.monotonic() >= deadline:
            break
        if tier != 0 or not fn or fn in seen:
            continue
        seen.add(fn)
        start = min([fn.lineno, *(d.lineno for d in fn.decorator_list)])
        if fn.end_lineno-start > 38:
            continue
        # Do not associate a nested fixture's calls with outer assertions.
        nodes = list(islice(ast.walk(fn), 512))
        if len(nodes)==512 or any(isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef,ast.Lambda))
                                   for n in nodes[1:]):
            continue
        def target_call(n):
            return (isinstance(n,ast.Call) and aliases.get(getattr(n.func,'id',None)
                    or getattr(n.func,'attr',None)) in preferred)
        if not any(target_call(n) for n in nodes):
            continue
        checks = [n for n in fn.body if isinstance(n,ast.Assert)]
        # A single assertion can specify the entire returned record. A
        # message-matching raises block is a contract even without `assert`.
        record = any(isinstance(c.test,ast.Compare) and len(c.test.ops)==1
                     and isinstance(c.test.ops[0],ast.Eq) and target_call(c.test.left)
                     and isinstance(c.test.comparators[0],(ast.Call,ast.Dict,ast.List,ast.Tuple)) for c in checks)
        message = any(isinstance(stmt,ast.With) and len(stmt.items)==1
                      and isinstance(ctx:=stmt.items[0].context_expr,ast.Call)
                      and isinstance(ctx.func,ast.Attribute) and ctx.func.attr=='raises'
                      and any(kw.arg=='match' for kw in ctx.keywords)
                      and any(target_call(n) for child in stmt.body for n in ast.walk(child)) for stmt in fn.body)
        if not checks and not message:
            continue
        literal = max((len(v.value) for c in checks if isinstance(c.test,ast.Compare)
                       for op,v in zip(c.test.ops,c.test.comparators) if isinstance(op,ast.Eq)
                       and isinstance(v,ast.Constant) and isinstance(v.value,str)),default=0)
        table = any(isinstance(d,ast.Call) and getattr(d.func,'attr',None)=='parametrize' for d in fn.decorator_list)
        if not (literal or table or message or record) and len(checks)<2:
            continue
        selector = _pytest_selector(path,fn,parents)
        if selector:
            shape = 0 if literal else 1 if table else 2 if message else 3 if record else 4
            choices.append((shape,-literal,-len(checks),start,fn.end_lineno,selector))
    # Take one per assertion shape before repeating a common case.
    shapes, preferred_rows, rest = set(), [], []
    for row in sorted(choices):
        (rest if row[0] in shapes else preferred_rows).append(row[3:])
        shapes.add(row[0])
    return (preferred_rows + rest)[:8]


def _parameter_sample(rows, names, expected_names):
    """Reserve two sample slots when a boolean switch alone changes the asserted result."""
    spread = sorted({n * (len(rows) - 1) // 7 for n in range(8)})
    columns = [name.strip() for name in names.split(',')]
    outputs = [i for i, name in enumerate(columns) if name in expected_names]
    if len(rows) <= 8 or len(outputs) != 1 or len(columns) > 8:
        return spread
    expected = outputs[0]
    seen = {}
    for i, row in enumerate(rows[:128]):
        if not isinstance(row, ast.Tuple) or len(row.elts) != len(columns) or row.end_lineno - row.lineno > 6:
            continue
        if not any(isinstance(node, ast.Constant) and type(node.value) is bool for node in row.elts):
            continue
        if sum(1 for _ in ast.walk(row)) > 96:
            continue
        spellings = tuple(ast.dump(node) for node in row.elts)
        for flag, node in enumerate(row.elts):
            if flag == expected or not isinstance(node, ast.Constant) or type(node.value) is not bool:
                continue
            key = (flag, tuple(s for j, s in enumerate(spellings) if j not in (expected, flag)))
            other = seen.get((key, not node.value))
            if other is not None and other[1] != spellings[expected]:
                selected = {other[0], i, spread[0], spread[-1]}
                # Fill the remaining slots across the table, retaining both endpoints.
                while len(selected) < 8:
                    selected.add(max((j for j in spread if j not in selected),
                                     key=lambda j: min(abs(j-k) for k in selected)))
                return sorted(selected)
            seen.setdefault((key, node.value), (i, spellings[expected]))
    return spread


def _parameter_setup_windows(values, function, parents):
    """Bounded lexical assignments used by parameter expressions; never evaluate."""
    names = {n.id for n in islice(ast.walk(values), 1024) if isinstance(n, ast.Name)}
    if not names:
        return []
    scopes = []
    node = parents.get(function)
    while isinstance(node, ast.ClassDef):
        scopes.append(node)
        node = parents.get(node)
    if isinstance(node, ast.Module):
        scopes.append(node)
    windows = []
    for scope in scopes:
        for statement in reversed(scope.body):
            if statement.end_lineno >= values.lineno:
                continue
            if isinstance(statement, ast.ImportFrom) and statement.level == 0 and statement.module:
                imported = {alias.asname or alias.name:alias.name for alias in statement.names
                            if alias.name != '*' and (alias.asname or alias.name) in names}
                if imported:
                    windows.append({'line':statement.lineno, 'end_line':statement.end_lineno,
                        'names':sorted(imported), 'scope_name':getattr(scope,'name','module'),
                        'import_module':statement.module, 'imported_names':imported})
                    if len(windows) == 3:
                        return windows
                continue
            if not isinstance(statement, (ast.Assign, ast.AnnAssign, ast.If)):
                continue
            pending, assigned = [statement], set()
            for _ in range(128):
                if not pending:
                    break
                item = pending.pop()
                if isinstance(item, (ast.Assign, ast.AnnAssign)):
                    targets = list(item.targets) if isinstance(item, ast.Assign) else [item.target]
                    while targets:
                        target = targets.pop()
                        if isinstance(target, ast.Name):
                            assigned.add(target.id)
                        elif isinstance(target, (ast.Tuple, ast.List)):
                            targets.extend(target.elts)
                        elif isinstance(target, ast.Starred):
                            targets.append(target.value)
                elif isinstance(item, ast.If):
                    pending.extend([*item.body, *item.orelse])
            matched = sorted(names & assigned)
            if matched:
                windows.append({'line':statement.lineno, 'end_line':statement.end_lineno,
                                'names':matched, 'scope_name':getattr(scope,'name','module')})
                if len(windows) == 3:
                    return windows
    return windows


def _parameter_arguments(decorator):
    """Read pytest's positional/keyword syntax without evaluating user code."""
    parameters = ('argnames', 'argvalues', 'indirect', 'ids', 'scope')
    supplied = dict(zip(parameters, decorator.args))
    if len(decorator.args) > len(parameters) or any(isinstance(arg, ast.Starred) for arg in decorator.args):
        return None, None
    for keyword in decorator.keywords:
        if keyword.arg is None:
            return None, None
        if keyword.arg in parameters:
            if keyword.arg in supplied:
                return None, None
            supplied[keyword.arg] = keyword.value
    node = supplied.get('argnames')
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        names = [part.strip() for part in node.value.split(',')]
    elif isinstance(node, (ast.Tuple, ast.List)) and all(
            isinstance(item, ast.Constant) and isinstance(item.value, str) for item in node.elts):
        names = [item.value for item in node.elts]
    else:
        return None, supplied.get('argvalues')
    if not names or len(names) > 32 or len(set(names)) != len(names) or not all(name.isidentifier() for name in names):
        return None, supplied.get('argvalues')
    return ','.join(names), supplied.get('argvalues')


def _exception_target(node):
    if isinstance(node, ast.Expr):
        call = node.value
    elif isinstance(node, ast.With) and len(node.items) == len(node.body) == 1:
        call = node.items[0].context_expr
    else:
        return None
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)):
        return None
    kind = call.func.attr
    if call.func.value.id == 'pytest' and kind == 'raises' and isinstance(node, ast.With):
        if any(kw.arg != 'match' or not isinstance(kw.value, ast.Constant)
               or not isinstance(kw.value.value, str) for kw in call.keywords):
            return None
        kind, index = ('pytest.raises.match' if call.keywords else 'pytest.raises'), 1
    elif call.func.value.id == 'self':
        index = {'assertRaises': 1, 'assertRaisesRegex': 2}.get(kind)
    else:
        return None
    if index is None or any(isinstance(arg, ast.Starred) for arg in call.args[:index]):
        return None
    if isinstance(node, ast.Expr) and len(call.args) > index:
        callback = call.args[index]
    elif isinstance(node, ast.With) and len(call.args) == index and isinstance(node.body[0], ast.Expr):
        body = node.body[0].value
        if not isinstance(body, ast.Call) or sum(isinstance(part, ast.Call) for part in ast.walk(body)) != 1:
            return None
        callback = body.func
    else:
        return None
    if isinstance(callback, (ast.Name, ast.Attribute)):
        return kind, callback.id if isinstance(callback, ast.Name) else callback.attr
    return None


def _unittest_expression(node):
    """Keep lexical assertion operands in source order; ignore custom failure messages."""
    if isinstance(node, ast.Expr):
        if _exception_target(node):
            return node.value
        call = node.value
        arity = {'assertEqual': 2, 'assertNotEqual': 2, 'assertIs': 2, 'assertIsNot': 2,
                 'assertTrue': 1, 'assertFalse': 1, 'assertIsNone': 1, 'assertIsNotNone': 1}
    elif isinstance(node, ast.With) and len(node.items) == 1:
        call = node.items[0].context_expr
        arity = {'assertRaises': 1, 'assertRaisesRegex': 2}
    else:
        return None
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name) and call.func.value.id == 'self'
            and call.func.attr in arity):
        return None
    size = arity[call.func.attr]
    if len(call.args) < size or any(isinstance(arg, ast.Starred) for arg in call.args):
        return None
    return ast.Call(func=call.func, args=call.args[:size], keywords=[])


def _pytest_selector(path, function, parents):
    enclosing = parents.get(function)
    classes = []
    while isinstance(enclosing, ast.ClassDef):
        classes.insert(0, enclosing.name)
        enclosing = parents.get(enclosing)
    # Nested helper functions are not pytest node IDs.
    if isinstance(enclosing, ast.Module):
        return '::'.join([path, *classes, function.name])


def _python_or_text_window(path, source, lines, number, function, matched, parents):
    start, end, selector = max(1, number - 4), min(len(lines), number + 55), None
    if function:
        start = function.lineno if number - function.lineno < 20 else start
        end = min(end, function.end_lineno)
        selector = _pytest_selector(path,function,parents)
    assertions = []
    compared_names = set()
    if function is not None:
        for node in ast.walk(function):
            if not isinstance(node, (ast.Assert, ast.Expr, ast.With)) or not start <= node.lineno <= end:
                continue
            owner = parents.get(node)
            while owner is not None and not isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef)):
                owner = parents.get(owner)
            if owner is not function:
                continue
            native = isinstance(node, ast.Assert)
            example = _exception_target(node)
            pytest_context = example and example[0].startswith('pytest.')
            if native:
                check = node.test
            elif pytest_context:
                check = node.items[0].context_expr
            else:
                check = _unittest_expression(node)
            if check is None:
                continue
            if (isinstance(check, ast.Compare) and len(check.ops) == 1
                    and isinstance(check.ops[0], ast.Eq)):
                compared_names.update(value.id for value in (check.left, check.comparators[0])
                                      if isinstance(value, ast.Name))
            # Project syntax only. Keys in comments or assertion messages do
            # not establish output requirements; inspect the test expression.
            keys = [{'key': key.value, 'line': key.lineno}
                    for item in ast.walk(check) if isinstance(item, ast.Dict)
                    for key in item.keys if isinstance(key, ast.Constant) and isinstance(key.value, str)]
            keys.extend({'key': item.slice.value, 'line': item.slice.lineno}
                        for item in ast.walk(check) if isinstance(item, ast.Subscript)
                        and isinstance(item.slice, ast.Constant) and isinstance(item.slice.value, str))
            observed = check.left if isinstance(check, ast.Compare) else check
            expression = (ast.get_source_segment(source, observed) or '') if native else ast.unparse(check)
            action = {}
            if isinstance(node, ast.With) and len(node.body) == 1 and isinstance(node.body[0], ast.Expr):
                body = node.body[0].value
                if isinstance(body, ast.Call) and sum(isinstance(n, ast.Call) for n in ast.walk(body)) == 1:
                    spelling = ast.get_source_segment(source, body)
                    if spelling and len(spelling) <= 180:
                        action = {'context_call': spelling, 'call_line': body.lineno}
            if example and (isinstance(node, ast.Expr) or action):
                action['callback_name'] = example[1]
            if pytest_context:
                action['pytest_syntax'] = example[0]
            elif not native:
                action['unittest_syntax'] = check.func.attr
            assertions.append({'line': node.lineno, 'end_line': node.end_lineno,
                               'observed_expression': expression[:180],
                               **(action if len(expression) <= 180 else {}),
                               'syntax_hash': hashlib.sha256(ast.dump(check).encode()).hexdigest(),
                               'keys': keys[:32]})
            if len(assertions) >= 6:
                break
    parameter_rows, parameter_tables, parameter_setup, parameter_expressions = [], [], [], []
    parameter_declarations = []
    decorators = [d for d in function.decorator_list if isinstance(d, ast.Call)
        and isinstance(d.func, ast.Attribute) and d.func.attr == 'parametrize'] if function else []
    if assertions:
        for decorator in decorators[:8]:
            names, values = _parameter_arguments(decorator)
            parameter_declarations.append({'line':decorator.lineno, 'end_line':decorator.end_lineno,
                                           'parameter_names':names})
            if names is None or values is None:
                continue
            parameter_setup.extend(_parameter_setup_windows(values, function, parents))
            # Keep ids/indirect/marks source visible; they can change collection
            # or fixture behavior. No generated product or direct binding is inferred.
            parameter_expressions.extend((k.value.lineno, k.value.end_lineno, names)
                                         for k in decorator.keywords if k.arg not in {'argnames', 'argvalues'})
            parameter_expressions.extend((arg.lineno, arg.end_lineno, names) for arg in decorator.args[2:])
            if not isinstance(values, (ast.Tuple, ast.List)) or not values.elts:
                if values.end_lineno - values.lineno <= 12:
                    parameter_expressions.append((values.lineno, values.end_lineno, names))
                continue
            rows = values.elts
            if 8 < len(rows) <= 48 and values.end_lineno - values.lineno <= 64:
                parameter_tables.append((values.lineno, values.end_lineno, names, len(rows)))
            for i in _parameter_sample(rows, names, compared_names):
                row = rows[i]
                parameter_rows.append((row.lineno, row.end_lineno, names))
    return {'match_line': number, 'start': start, 'end': end, 'assertions': assertions,
            'parameter_rows': parameter_rows, 'parameter_tables': parameter_tables, 'parameter_setup':parameter_setup,
            'parameter_expressions':parameter_expressions, 'parameter_declarations':parameter_declarations,
            'parameter_declarations_omitted':max(0, len(decorators)-len(parameter_declarations)),
            'matched_query_names': sorted(matched),
            'test_selector': selector, 'test_name': function.name if function else None,
            'declaration_truncated': function is None or start > function.lineno or end < function.end_lineno}


def add_test_evidence(packet, names: list[str], *, deadline: float, limit: int = 3,
                      max_files: int = 500, max_scan_bytes: int = 16_000_000,
                      preferred_names=(), runtime=None, diagnostics=(), source_paths=(),
                      derived_output_kinds=(), protocol_method=None, test_question=None,
                      prefer_exception_examples=False, completion_site=None) -> dict:
    """Include independently fresh test source under the packet's text budget."""
    names = list(dict.fromkeys(name for name in names if re.fullmatch(r'[\w$]{3,100}', name)))[:6]
    preferred = [name for name in preferred_names if name in names]
    question_terms = set(re.findall(r'[A-Za-z_]\w*', test_question or '', re.ASCII))
    if re.search(r'重复|去重|\b(?:de)?duplicat\w*',test_question or '',re.I):
        question_terms.update(('duplicate','duplicates','deduplicate','deduplicates','deduplication'))
    result = {'query_names': names, 'preferred_query_names': preferred,
              'candidates': [], 'files_scanned': 0, 'bytes_scanned': 0,
              # ``executed`` describes test runtime execution, not this
              # source search. Keep both facts explicit so a model cannot
              # mistake inspected test source for a passed test run.
              'search_performed': bool(names or diagnostics) and limit > 0,
              'stopped_reason': None, 'exhaustive': False, 'executed': False, 'next_tests': [],
              'next_parameters': [], 'parameter_declarations_omitted': 0,
              'interpretation': 'Current test source selected by identifier spelling, named import alias, or diagnostic text in a parsed assertion. Diagnostic text matches are fallback navigation, not proven calls or affected-test coverage. Symbol identity and runtime execution remain unverified. Expected expressions are source, not evaluated values. Run relevant tests and preserve their input and output assertions.'}
    if (not names and not diagnostics) or limit <= 0:
        result['stopped_reason'] = 'no_query_or_disabled'
        return result
    pattern = re.compile(r'(?<![\w$])(?:' + '|'.join(re.escape(name) for name in names) + r')(?![\w$])')
    primary_pattern = re.compile(r'(?<![\w$])(?:' + '|'.join(re.escape(name) for name in preferred) + r')(?![\w$])') if preferred else None
    primary, primary_backfill, fallback, diagnostic_fallback, next_tests = [], [], [], [], []
    exception_windows = []
    exception_query = prefer_exception_examples and any(word in (test_question or '').casefold()
        for word in ('异常', 'exception', 'raises', '错误消息', '报错'))
    import_budget = min(1800, packet.remaining // 4)
    companions = dict.fromkeys((*_derived_output_companions(source_paths, derived_output_kinds),
                                *_companion_paths(source_paths, implementation_prefixes=prefer_exception_examples)))
    companion_test_names = set()
    for source_path in islice(source_paths, 4):
        parts = Path(source_path).stem.lstrip('_').split('_')
        # Only a complete shared suffix of a module name may be removed.
        # E.g. record_schema in json_schema.py -> test_record. No substring
        # matching or arbitrary verb/suffix lists.
        for count in range(1, len(parts) + 1):
            suffix = '_' + '_'.join(parts[-count:])
            for name in preferred:
                if name.endswith(suffix):
                    short = name[:-len(suffix)]
                    if len(short) >= 3 and short.isidentifier():
                        companion_test_names.add('test_' + short)
    for path in chain(companions, (p for p in _test_paths(packet.workspace, deadline, result) if p not in companions)):
        if (time.monotonic() >= deadline or result['files_scanned'] >= max_files or
                result['bytes_scanned'] >= max_scan_bytes):
            result['stopped_reason'] = 'search_budget'
            break
        if len(exception_windows if exception_query else primary) >= limit or packet.remaining < 300:
            result['stopped_reason'] = 'result_or_text_budget'
            break
        try:
            if path in companions and (not is_test_path(path) or packet.workspace.is_protected(path)):
                continue
            normalized, absolute = packet.workspace.require_readable(path)
            attrs = absolute.stat()
            if normalized != path or not stat.S_ISREG(attrs.st_mode) or attrs.st_size > 1_000_000:
                continue
            allowance = min(1_000_000, max_scan_bytes - result['bytes_scanned'])
            with absolute.open('rb') as handle:
                content = handle.read(allowance + 1)
            result['files_scanned'] += 1
            result['bytes_scanned'] += len(content)
            if len(content) > allowance:
                result['stopped_reason'] = 'search_byte_budget'
                break
            source = decode_text(content)
            symbol_hit = bool(names) and bool(pattern.search(source))
            named_hit = path in companions and any(
                re.search(r'(?m)^\s*(?:async )?def ' + re.escape(name) + r'\s*\(', source)
                for name in companion_test_names)
            diagnostic_hits = [d for d in diagnostics if d['text'] in source]
            if not symbol_hit and not named_hit and not diagnostic_hits:
                continue
            lines = source.replace('\r\n', '\n').replace('\r', '\n').split('\n')
            digest = hashlib.sha256(content).hexdigest()
            window = None
            if named_hit or symbol_hit and not (primary_pattern and not primary_pattern.search(source) and len(fallback) >= limit):
                window = _match_window(path, source, lines, names, preferred_names=preferred, protocol_method=protocol_method,
                                       runtime=runtime, deadline=deadline, companion=path in companions,
                                       named_group_budget=min(5000, packet.remaining // 3),
                                       companion_test_names=companion_test_names, question_terms=question_terms,
                                       prefer_exception_examples=prefer_exception_examples,
                                       completion=completion_site is not None)
            if window:
                if window.get('next_test') and len(next_tests) < limit:
                    next_tests.append((path, digest, window['next_test']))
                for window_index, candidate_window in enumerate([window, *window.get('additional_windows', [])]):
                    matched = candidate_window['matched_query_names']
                    direct = protocol_method in matched if protocol_method else not preferred or set(preferred).intersection(matched)
                    destination = primary if direct else fallback
                    if candidate_window.get('selection') == 'companion_test_name':
                        destination = primary_backfill
                    if window_index and path not in companions and destination is primary:
                        destination = primary_backfill
                    if exception_query and any(a.get('callback_name') in preferred for a in candidate_window['assertions']):
                        destination = exception_windows
                    if len(destination) < limit:
                        destination.append((path, digest, candidate_window))
            if diagnostic_hits and len(diagnostic_fallback) < limit:
                from .diagnostic_evidence import diagnostic_assertion_windows
                for candidate_window in diagnostic_assertion_windows(path, source, diagnostic_hits,
                        runtime=runtime, deadline=deadline):
                    if len(diagnostic_fallback) < limit:
                        diagnostic_fallback.append((path, digest, candidate_window))
        except (OSError, ValueError, PolicyError):
            continue
    # Class-only hits never consume the slots before method hits have been
    # searched within the same time/file/byte budget. Keep only bounded windows.
    seen = set()
    for path, digest, window in exception_windows + primary + primary_backfill + fallback + diagnostic_fallback:
        if len(result['candidates']) >= limit:
            break
        # Two callbacks can share a displayed describe block while witnessing
        # different assertions. SourcePacket deduplicates the excerpt itself;
        # do not also erase the second test's structured evidence here.
        key = (path, window['start'], window['end'], window['match_line'])
        if key in seen:
            continue
        if packet.remaining < 300:
            result['stopped_reason'] = 'result_or_text_budget'
            break
        try:
            snippet = packet.add(path, window['start'], window['end'], role='related_test_source',
                    expected_hash=digest,
                    max_chars=max(2000, min(5000, window.get('group_context', {}).get('source_chars', 0))),
                    metadata={'test_name': window['test_name'], 'test_selector': window['test_selector'],
                              **({'go_test_name': window['go_test_name']} if window.get('go_test_name') else {}),
                              **({'group_context': window['group_context']} if window.get('group_context') else {}),
                              'declaration_truncated': window['declaration_truncated'], 'navigation_only': True})
            shown = next((row for row in packet.snippets if row['claim_id'] == snippet), None)
            if shown and shown['line'] <= window['match_line'] <= shown['end_line']:
                if window.get('go_test_name') and shown['end_line'] < window['end']:
                    shown['next'] = {'tool': 'code_context', 'path': path, 'line': shown['end_line'] + 1,
                                     'mode': 'range', 'max_related': 0, 'expected_source_sha256': digest}
                    next_tests.append((path, digest, {'line': shown['end_line'] + 1,
                                      'end_line': window['end'], 'test_name': window['test_name']}))
                selection_context = window.get('selection_context')
                if selection_context and not (shown['line'] <= selection_context['line'] <=
                                              selection_context['end_line'] <= shown['end_line']):
                    selection_context = None
                if selection_context:
                    shown['selection_context'] = selection_context
                assertions = [{**assertion, 'keys': [key for key in assertion['keys'] if key['line'] <= shown['end_line']],
                               'extent_complete': assertion['end_line'] <= shown['end_line']}
                              for assertion in window['assertions'] if assertion['line'] <= shown['end_line']
                              and (window.get('assertion_syntax') != 'native_javascript' or assertion['end_line'] <= shown['end_line'])]
                diagnostic_witnesses = []
                if window.get('selection') == 'diagnostic_text':
                    # The matching assertion and diagnostic source must both
                    # be displayed completely; a truncated prefix is no link.
                    if not any(row['line'] == window['match_line'] and row['extent_complete'] for row in assertions):
                        continue
                    for anchor in window['matched_diagnostics']:
                        anchor_id = packet.add(anchor['file_path'], anchor['line'], anchor['end_line'],
                            role='diagnostic_source', expected_hash=anchor['file_hash'], max_chars=600)
                        witness = next((row for row in packet.snippets if row['claim_id'] == anchor_id), None)
                        if witness and witness['line'] <= anchor['line'] <= anchor['end_line'] <= witness['end_line']:
                            diagnostic_witnesses.append({**anchor, 'snippet_id': anchor_id})
                    if not diagnostic_witnesses:
                        continue
                peer_source = {}
                if window.get('selection') == 'same_test_driver':
                    anchor = next((item for item in result['candidates'] if item['file_path'] == path
                        and item['line'] == window['peer_anchor_line'] and item['selection'] == 'diagnostic_text'), None)
                    if not anchor or not assertions:
                        continue
                    original = next(row for row in packet.snippets if row['claim_id'] == anchor['snippet_id'])
                    if not original['line'] <= window['driver_line'] <= original['end_line']:
                        continue
                    peer_source = {'same_driver': window['driver'], 'anchor_line': window['driver_line'],
                                   'anchor_snippet_id': anchor['snippet_id']}
                parameter_snippets = []
                for begin, end, names in window.get('parameter_expressions', []):
                    ref = packet.add(path, begin, end, role='test_parameter_expression', expected_hash=digest,
                        max_chars=500, metadata={'test_selector':window['test_selector'],
                        'parameter_names':names, 'executed':False,
                        'interpretation':'Unevaluated parameter expression; no generated cases or values inferred.'})
                    if ref:
                        parameter_snippets.append(ref)
                sampled_rows = window.get('parameter_rows', [])
                for begin, end, names, count in window.get('parameter_tables', []) if assertions else []:
                    _, source_lines = packet.read(path, expected_hash=digest)
                    cost = sum(len(f'{n}: {source_lines[n-1]}') + 1 for n in range(begin, end+1))
                    if cost <= min(2600, packet.remaining // 2):
                        ref = packet.add(path, begin, end, role='test_parameter_table', expected_hash=digest,
                                         max_chars=cost, metadata={'test_selector':window['test_selector'],
                                         'parameter_names':names, 'table_rows':count, 'executed':False})
                        if ref:
                            parameter_snippets.append(ref)
                            sampled_rows = [r for r in sampled_rows if not (r[2] == names and begin <= r[0] <= r[1] <= end)]
                for begin, end, names in sampled_rows:
                    ref = packet.add(path, begin, end, role='test_parameter_case', expected_hash=digest,
                                     max_chars=300, metadata={'test_selector':window['test_selector'],
                                                              'parameter_names':names,'executed':False})
                    if ref and ref not in parameter_snippets:
                        parameter_snippets.append(ref)
                for setup in window.get('parameter_setup', []) if parameter_snippets else []:
                    ref = packet.add(path, setup['line'], setup['end_line'], role='test_parameter_setup',
                        expected_hash=digest, max_chars=800,
                        metadata={'test_selector':window['test_selector'], 'binding_names':setup['names'],
                                  'lexical_scope':setup['scope_name'], 'executed':False,
                                  'interpretation':'Prior lexical assignment or import, including its conditions. Runtime value and binding identity are unverified.'})
                    if ref and ref not in parameter_snippets:
                        parameter_snippets.append(ref)
                    if ref and setup.get('import_module') and import_budget > 0:
                        from .parameter_imports import add_parameter_imports
                        added, used = add_parameter_imports(packet, source_paths, setup,
                            test_path=path, test_hash=digest, selector=window['test_selector'],
                            import_snippet=ref, deadline=deadline, budget=import_budget)
                        import_budget -= used
                        parameter_snippets.extend(item for item in added if item not in parameter_snippets)
                for declaration in window.get('parameter_declarations', []):
                    first, last = declaration['line'], declaration['end_line']
                    # Even a complete values table does not show the decorator's
                    # options or name binding. Expose a range read for missing source.
                    spans = sorted((r['line'], r['end_line']) for r in packet.snippets if r['file_path'] == path)
                    position = first
                    for begin, end in spans:
                        if begin <= position <= end:
                            position = end + 1
                    if position <= last:
                        result['next_parameters'].append({'file_path':path, 'file_hash':digest,
                            'line':position, 'end_line':last, 'test_selector':window['test_selector'],
                            'parameter_names':declaration['parameter_names'], 'navigation_only':True,
                            'next':{'tool':'code_context', 'path':path, 'line':position, 'mode':'range',
                                    'max_chars':4000, 'max_related':0, 'expected_source_sha256':digest}})
                result['parameter_declarations_omitted'] += window.get('parameter_declarations_omitted', 0)
                result['candidates'].append({'file_path': path, 'line': window['match_line'], **peer_source,
                    **({'selection_context':selection_context} if selection_context else {}),
                    'snippet_id': snippet, 'test_selector': window['test_selector'],
                    **({'go_test_name': window['go_test_name'], 'scope': window['scope']}
                       if window.get('go_test_name') else {}),
                    **({'parameter_snippets':parameter_snippets} if parameter_snippets else {}),
                    'assertions': assertions,
                    **({'assertion_syntax': window['assertion_syntax'], 'scope': window['scope']}
                       if 'assertion_syntax' in window else {}),
                    'matched_query_names': window['matched_query_names'],
                    'selection': window.get('selection') or ('requested_name' if set(preferred).intersection(window['matched_query_names']) else
                                  'owner_fallback' if preferred else 'query_name'),
                    **({'matched_diagnostics': diagnostic_witnesses} if diagnostic_witnesses else {}),
                    'resolution': 'lexical_candidate', 'identity_unverified': True, 'executed': False})
                seen.add(key)
        except StaleIndexError as exc:
            raise StaleIndexError('test source changed during search',
                                  {'path': path, 'reason': 'SOURCE_CHANGED_DURING_READ'}) from exc
        except (OSError, ValueError, PolicyError):
            continue
    if limit >= 3 and (completion_site is not None or test_question):
        budget = min(3200 if completion_site is not None else 1600,packet.remaining//3)
        role = 'completion_test_contract' if completion_site is not None else 'factory_invocation_test'
        for path,digest,window in primary:
            for first,last,selector in window.get('contract_examples', ()):
                if time.monotonic() >= deadline or budget < 100:
                    break
                _, lines = packet.read(path, expected_hash=digest)
                cost = sum(len(lines[i-1])+len(str(i))+3 for i in range(first,last+1))
                if cost <= budget:
                    packet.add(path,first,last,role=role,expected_hash=digest,
                               metadata={'navigation_only':True,'identity_unverified':True,'executed':False,
                                         'test_selector':selector,'test_context':[dict(file_path=path,line=first,
                                             test_selector=selector,executed=False,identity_unverified=True,
                                             resolution='lexical_candidate')]})
                    budget -= cost
    if completion_site is not None:
        observed = {}
        for path, digest, window in primary:
            for check in window.get('adjacent_checks', ()):
                if len(observed) >= 3 or time.monotonic() >= deadline:
                    break
                first, last = check['line'], check['end_line']
                if check['field'] in observed:
                    continue
                _, lines = packet.read(path, expected_hash=digest)
                if sum(len(lines[n-1])+len(str(n))+3 for n in range(first,last+1)) > min(500,packet.remaining):
                    continue
                # add() reuses a covering test window. Keep the assertion link
                # even when no separate excerpt was necessary.
                key = packet.add(path,first,last,role='adjacent_test_assertion',expected_hash=digest,
                                 metadata={'navigation_only':True,'identity_unverified':True,'executed':False,
                                           'interpretation':'Adjacent call and assertion on the same receiver spelling; no intervening await.'})
                if key:
                    observed[check['field']] = dict(file_path=path,line=first,end_line=last)
        if observed:
            result['adjacent_reads'] = observed
        budget = min(packet.remaining // 2, 1600)
        files = []
        for path, digest, window in primary:
            if not window.get('named_calls') or time.monotonic() >= deadline:
                continue
            rows = []
            for row in window['named_calls']:
                if any(s['file_path']==path and s['line']<=row['line']<=row['call_line']<=s['end_line']
                       for s in packet.snippets):
                    continue
                cost = len(row['title']) + len(row['driver']) + 20
                if cost > budget or len(rows) >= 4:
                    break
                rows.append(row)
                budget -= cost
                packet.remaining -= cost
            if rows:
                packet.read(path, expected_hash=digest)
                files.append(dict(file_path=path, file_hash=digest, cases=rows))
        if files:
            completion_site['test_titles'] = dict(files=files, executed=False, exhaustive=False,
                navigation_only=True, identity_unverified=True,
                scope='Other test titles with same-spelled calls. Inspect assertions before claiming behavior.')
    for path, digest, location in next_tests:
        if any(s['file_path'] == path and s['line'] <= location['line'] <= location['end_line'] <= s['end_line']
               for s in packet.snippets):
            continue
        # Navigation is witnessed source too: bind it to the same bytes and
        # include the file in the caller's final freshness check.
        packet.read(path, expected_hash=digest)
        result['next_tests'].append({'file_path': path, 'file_hash': digest, **location,
            'navigation_only': True, 'next': {'tool': 'code_context', 'path': path,
                'line': location['line'], 'max_related': 0, 'mode': 'source', 'expected_source_sha256':digest}})
    return result


def review_test_evidence(engine, locations: list[dict], *, budget_seconds: float = 1.0,
                         max_chars: int = 6000, limit: int = 3) -> dict:
    from .code_context import SourcePacket, _analyze_packet_file, _select_target, _verified_span
    from .diagnostic_evidence import source_diagnostics
    started = time.monotonic()
    deadline = started + budget_seconds
    packet = SourcePacket(engine.workspace, max_chars=max_chars)
    analyzed, names, anchors, preferred, diagnostics, diagnostic_scopes = {}, [], [], [], [], set()
    derived_output_kinds = set()
    for location in locations:
        path, line = location['file_path'], location['line']
        if is_test_path(path):
            continue
        if time.monotonic() >= deadline or (path not in analyzed and len(analyzed) >= 4) or len(names) >= 6:
            break
        try:
            if path not in analyzed:
                analyzed[path] = _analyze_packet_file(engine, packet, path, deadline)[0]
            declarations = analyzed[path]
            target = _select_target(declarations, line, None)
            if not target:
                continue
            source_lines = packet.texts[path].splitlines()
            declaration_text = '\n'.join(source_lines[target['start_line'] - 1:target['end_line']])
            if re.search(r'(?i)(?:json[_ ]?schema|schema_generator|__get_pydantic_core_schema__|\bschema\b)',
                         declaration_text):
                derived_output_kinds.add('schema')
            if re.search(r'(?i)(?:serializ|model_dump|to_json|dump_json)', declaration_text):
                derived_output_kinds.add('serialization')
            # A changed local helper is usually exercised through its enclosing
            # callable. Verified lexical containment supplies that search name;
            # it is still navigation, not a call-graph or runtime identity claim.
            enclosing = [row for row in declarations if _verified_span(target) and _verified_span(row)
                and row['kind'] in {'function', 'method', 'test'}
                and row['start_line'] <= target['start_line'] <= target['end_line'] <= row['end_line']
                and target['qualified_name'].startswith(row['qualified_name'] + '.')]
            outer = max(enclosing, key=lambda row: row['end_line'] - row['start_line']) if enclosing else target
            if outer['name'] not in preferred:
                preferred.append(outer['name'])
            scope_key = (path, outer['start_line'], outer['end_line'])
            if scope_key not in diagnostic_scopes and len(diagnostics) < 4:
                diagnostic_scopes.add(scope_key)
                diagnostics.extend(source_diagnostics(packet.texts[path], path, packet.files[path][0], outer,
                    runtime=engine.index.tree_sitter, deadline=deadline)[:4 - len(diagnostics)])
            for scope in ([outer, target] if outer is not target else [target]):
                for name in declaration_test_names(scope, declarations):
                    if name not in names and len(names) < 6:
                        names.append(name)
                        anchors.append({'file_path': path, 'line': scope['start_line'],
                                        'symbol': scope['qualified_name'], 'query_name': name,
                                        'file_hash': packet.files[path][0]})
        except (OSError, ValueError, PolicyError):
            continue
    result = add_test_evidence(packet, names, deadline=deadline, preferred_names=preferred, limit=limit,
                               runtime=engine.index.tree_sitter, diagnostics=diagnostics, source_paths=analyzed,
                               derived_output_kinds=derived_output_kinds)
    result['derived_output_kinds'] = sorted(derived_output_kinds)
    for path, (digest, _) in packet.files.items():
        if engine.workspace.hash_file(path, allow_missing=True) != digest:
            raise StaleIndexError('source changed while gathering test evidence', {'path': path})
    result.update(snippets=packet.snippets, query_anchors=anchors,
                  latency_ms=round((time.monotonic() - started) * 1000, 3),
                  budget_exceeded=time.monotonic() >= deadline)
    return result

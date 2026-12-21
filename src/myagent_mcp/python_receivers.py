"""Navigate literal instance-field construction without claiming runtime types."""
from __future__ import annotations

import ast
from collections import Counter
import re
import symtable
import time


def _field_value(node, field, definitions):
    """Return a literal assignment, or the value and binding of a known setter."""
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and node.value is not None:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for left in targets:
            if isinstance(left, ast.Attribute) and left.attr == field and isinstance(left.value, ast.Name):
                return left.value.id, node.value, None
    if not isinstance(node, ast.Call) or node.keywords:
        return
    if isinstance(node.func, ast.Name) and node.func.id == 'setattr' and len(node.args) == 3:
        receiver, key, value = node.args
        binding = None
    elif (isinstance(node.func, ast.Call) and len(node.func.args) == 1 and not node.func.keywords
          and isinstance(node.func.func, ast.Attribute) and node.func.func.attr == '__get__'
          and isinstance(node.func.func.value, ast.Name) and len(node.args) == 2):
        binding = definitions.get(node.func.func.value.id)
        if not (isinstance(binding, ast.Assign) and isinstance(binding.value, ast.Attribute)
                and binding.value.attr == '__setattr__' and isinstance(binding.value.value, ast.Name)
                and binding.value.value.id == 'object'):
            return
        receiver, (key, value) = node.func.args[0], node.args
    else:
        return
    if isinstance(receiver, ast.Name) and isinstance(key, ast.Constant) and key.value == field:
        return receiver.id, value, binding


def add_field_origins(packet, path, target, question, *, deadline):
    """Follow one explicitly requested field read, without a repository-wide scan."""
    from myagent.errors import PolicyError
    from .code_context import _import_source_candidates
    from .python_binding_dependencies import _catalog
    from .source_exports import explicit_export

    catalog, _ = _catalog(packet, path, deadline)
    if not catalog or time.monotonic() >= deadline:
        return
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    fn = next((n for n in catalog['nodes'] if isinstance(n, functions) and n.name == target['name']
               and n.lineno == target['start_line'] and n.end_lineno == target['end_line']), None)
    if not fn:
        return
    words = re.findall(r'[A-Za-z_]\w*', question[:2000], re.ASCII)
    requested = set(words)
    parents = catalog['parents']
    reads = {}
    for node in ast.walk(fn):
        if (isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) and node.attr in requested
                and isinstance(node.value, ast.Name) and getattr(parents[node], 'func', None) is not node
                and any(s['role'] == 'target' and s['line'] <= node.lineno <= s['end_line'] for s in packet.snippets)):
            scope = parents[node]
            while scope in parents and not isinstance(scope, functions + (ast.ClassDef, ast.Lambda)):
                scope = parents[scope]
            if scope is not fn:
                continue
            reads.setdefault((node.value.id, node.attr), node.lineno)
    # Spend the one-field budget on the last named field, never pick between receivers.
    fields = {field for _, field in reads}
    field = next((word for word in reversed(words) if word in fields), None)
    matches = [(name, line) for (name, key), line in reads.items() if key == field]
    if len(matches) != 1:
        return
    (receiver, line), = matches
    annotation = next((a.annotation for a in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)
                       if a.arg == receiver), None)
    owner, source, witness = None, path, None
    if receiver == 'self' and isinstance(parents[fn], ast.ClassDef):
        owner = parents[fn]
    elif isinstance(annotation, ast.Name):
        owner = catalog['definitions'].get(annotation.id)
        if isinstance(owner, ast.ImportFrom):
            witness, _ = explicit_export(path, packet.texts[path], 'python', annotation.id)
            if not witness or time.monotonic() >= deadline:
                return
            matches = _import_source_candidates(packet, witness['destination'], 'python', path)
            if len(matches) != 1:
                return
            source, name = matches[0]
            try:
                packet.read(source)
            except (OSError, ValueError, PolicyError):
                return
            catalog, _ = _catalog(packet, source, deadline)
            owner = catalog and catalog['definitions'].get(name)
        if not isinstance(owner, ast.ClassDef):
            return
    elif annotation is not None:
        return
    parents, definitions = catalog['parents'], catalog['definitions']
    sites = []
    for node in catalog['nodes']:
        if time.monotonic() >= deadline:
            return
        match = _field_value(node, field, definitions)
        if not match:
            continue
        name, value, binding = match
        parent = parents[node]
        while parent in parents and not isinstance(parent, functions + (ast.ClassDef,)):
            parent = parents[parent]
        if not isinstance(parent, functions) or parent is fn:
            continue
        if (owner and (parents[parent] is not owner or name != 'self')) or (not owner and name != receiver):
            continue
        helper = definitions.get(value.func.id) if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) else None
        sites.append((node, parent, binding, helper if isinstance(helper, functions) else None))
    if not sites:
        return
    floor = max(0, packet.remaining - 2400)
    basis = 'receiver_and_field_spelling_only'
    if owner:
        basis = 'enclosing_class' if receiver == 'self' else 'annotated_class'
    meta = dict(navigation_only=True, identity_unverified=True,
                usage=dict(match_basis=basis,
                           field=field, read_path=path, read_line=line))

    def show(file, first, last, role):
        if any(s['file_path'] == file and s['line'] <= first <= last <= s['end_line'] for s in packet.snippets):
            return True
        cost = sum(len(str(n)) + 3 + len(packet.files[file][1][n-1]) for n in range(first, last+1))
        if cost <= packet.remaining - floor and time.monotonic() < deadline:
            return packet.add(file, first, last, role=role, metadata=meta)
        packet.omitted.append({'file_path': file, 'line': first, 'reason': 'field_context_budget'})

    if witness and not show(path, witness['line'], witness['end_line'], 'import_witness'):
        return
    if owner and not show(source, owner.lineno, owner.lineno, 'field_owner'):
        return
    previous = {}
    for node, parent, binding, helper in sorted(sites, key=lambda s: (s[3] is None, s[0].lineno))[:6]:
        if binding and not show(source, binding.lineno, binding.end_lineno, 'setter_binding'):
            continue
        start, end = max(parent.lineno, node.lineno-3), min(parent.end_lineno, node.end_lineno+3)
        if node.lineno - parent.lineno <= 12:
            start = parent.lineno
        elif not show(source, parent.lineno, parent.lineno, 'field_writer_header'):
            continue
        if parent in previous and 0 < start - previous[parent] <= 20:
            start = previous[parent] + 1
        if not show(source, start, end, 'field_write_candidate'):
            continue
        previous[parent] = end
        if helper and helper.end_lineno - helper.lineno <= 40:
            show(source, helper.lineno, helper.end_lineno, 'field_value_helper')


def constructed_receiver_calls(source, path, target, *, deadline):
    """Return source chains: import -> self.field = C(...) -> self.field.method().

    Only one direct initializer assignment is accepted. Rebinding, factories,
    descriptors, inheritance and runtime dispatch are never inferred.
    """
    if (not target or not path.endswith('.py') or target.get('kind') != 'method'
            or len(source.encode('utf-8')) > 256_000 or time.monotonic() >= deadline):
        return []
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return []
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    owners = [(cls, fn) for cls in ast.walk(tree) if isinstance(cls, ast.ClassDef)
              for fn in cls.body if isinstance(fn, functions) and fn.name == target['name']
              and fn.lineno == target['start_line'] and fn.end_lineno == target['end_line']]
    if len(owners) != 1:
        return []
    cls, function = owners[0]
    initializers = [n for n in cls.body if isinstance(n, functions) and n.name == '__init__']
    if len(initializers) != 1:
        return []
    init = initializers[0]
    for fn in (init, function):
        args = [*fn.args.posonlyargs, *fn.args.args]
        if (not args or args[0].arg != 'self' or fn.decorator_list
                or any(isinstance(n, ast.Name) and n.id == 'self' and isinstance(n.ctx, (ast.Store, ast.Del))
                       for n in ast.walk(fn))):
            return []
    # Module import resolution already rejects stars, duplicate/conditional
    # imports and module rebinding. Do not execute import initialization.
    from .source_exports import _python_export

    def spelling(node):
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr); node = node.value
        return '.'.join([node.id, *reversed(parts)]) if isinstance(node, ast.Name) else None

    def field(node):
        return node.attr if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == 'self' else None

    assignments = {}
    for statement in init.body:
        if isinstance(statement, (ast.Assign, ast.AnnAssign)) and isinstance(statement.value, ast.Call):
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            name = field(targets[0]) if len(targets) == 1 else None
            constructor = spelling(statement.value.func)
            if name and constructor:
                assignments[name] = (statement, constructor)
    if not assignments:
        return []
    writes = {name:0 for name in assignments}
    dynamic = set()
    for node in ast.walk(cls):
        if time.monotonic() >= deadline:
            return []
        name = field(node)
        if name in writes and isinstance(node.ctx, (ast.Store, ast.Del)):
            writes[name] += 1
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in {'setattr', 'delattr'} and node.args
                and isinstance(node.args[0], ast.Name) and node.args[0].id == 'self'):
            attribute = node.args[1] if len(node.args) > 1 else None
            if isinstance(attribute, ast.Constant) and isinstance(attribute.value, str):
                dynamic.add(attribute.value)
            else:
                dynamic.update(assignments)
    exports = {}
    rows = []

    class Calls(ast.NodeVisitor):
        def visit_FunctionDef(self, node):
            pass
        visit_AsyncFunctionDef = visit_ClassDef = visit_Lambda = visit_FunctionDef

        def visit_Call(self, node):
            if time.monotonic() >= deadline or len(rows) >= 6:
                return
            if isinstance(node.func, ast.Attribute):
                name = field(node.func.value)
                if name in assignments and writes[name] == 1 and name not in dynamic:
                    statement, constructor = assignments[name]
                    alias, _, suffix = constructor.partition('.')
                    # An initializer-local binding shadows a module import.
                    local = any(n.arg == alias for n in ast.walk(init) if isinstance(n, ast.arg)) or any(
                        isinstance(n, ast.Name) and n.id == alias and isinstance(n.ctx, (ast.Store, ast.Del))
                        for n in ast.walk(init))
                    local |= any(isinstance(n, ast.alias) and (n.asname or n.name.split('.')[0]) == alias
                                 for n in ast.walk(init))
                    member = any(isinstance(n, functions) and n.name == name for n in cls.body)
                    if not local and not member:
                        if alias not in exports:
                            exports[alias] = _python_export(path, source, alias)
                        imports, ambiguous = exports[alias]
                        if not ambiguous and len(imports) == 1:
                            imported = imports[0]
                            owner = imported['destination'] + ('.'+suffix if suffix else '')
                            rows.append({'destination': owner+'.'+node.func.attr, 'owner':owner,
                                'import':imported, 'line':node.lineno,
                                'assignment_line':statement.lineno, 'assignment_end_line':statement.end_lineno,
                                'receiver_spelling':'self.'+name, 'constructor_spelling':constructor})
            self.generic_visit(node)

    visitor = Calls()
    for statement in function.body:
        visitor.visit(statement)
    return rows


def constructed_local_calls(source, path, target, *, deadline):
    """Find a direct, unshadowed local construction followed by a method use.

    This remains syntax navigation, not runtime dispatch proof. Calls in child
    scopes and conditional constructions cannot establish the local route.
    """
    if not target or not path.endswith('.py') or target.get('kind') not in {'function', 'method'}:
        return []
    if len(source.encode('utf-8')) > 256_000 or time.monotonic() >= deadline:
        return []
    try:
        tree = ast.parse(source)
        symbols = symtable.symtable(source, path, 'exec')
    except (SyntaxError, ValueError, RecursionError):
        return []
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    selected = [node for node in ast.walk(tree) if isinstance(node, functions)
                and node.name == target.get('name') and node.lineno == target.get('start_line')
                and node.end_lineno == target.get('end_line')]
    if len(selected) != 1:
        return []
    function = selected[0]
    scopes, pending = [], [symbols]
    while pending:
        scope = pending.pop()
        if scope.get_type() == 'function' and scope.get_name() == function.name and scope.get_lineno() == function.lineno:
            scopes.append(scope)
        pending.extend(scope.get_children())
    if len(scopes) != 1:
        return []
    scope = scopes[0]
    # Python's own symbol table accounts for parameters, local imports,
    # annotations and enclosing function bindings, including writes after use.
    def module_name(name):
        binding = scope.lookup(name)
        return binding.is_global() and not binding.is_assigned() and not binding.is_imported()

    nested = (*functions, ast.ClassDef, ast.Lambda, ast.ListComp,
              ast.SetComp, ast.DictComp, ast.GeneratorExp)
    nodes, pending, escaped = [], list(reversed(function.body)), set()
    while pending:
        if time.monotonic() >= deadline:
            return []
        node = pending.pop()
        nodes.append(node)
        if isinstance(node, nested):
            # A closure may write an outer binding; a comprehension's walrus
            # can also escape its implicit scope. Do not infer reaching values.
            for child in ast.walk(node):
                if isinstance(child, (ast.Nonlocal, ast.Global)):
                    escaped.update(child.names)
                elif isinstance(child, ast.NamedExpr) and isinstance(child.target, ast.Name):
                    escaped.add(child.target.id)
            continue
        pending.extend(reversed(list(ast.iter_child_nodes(node))))
    writes = Counter(n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)))
    for node in nodes:
        if isinstance(node, (*functions, ast.ClassDef)):
            writes[node.name] += 1
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            writes.update(a.asname or a.name.split('.')[0] for a in node.names)
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            writes[node.name] += 1
        elif isinstance(node, ast.MatchMapping) and node.rest:
            writes[node.rest] += 1
    variables = {}
    for node in function.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)):
            variable, alias = node.targets[0].id, node.value.func.id
            if (writes[variable] == 1 and variable not in escaped and alias not in escaped
                    and scope.lookup(variable).is_local() and module_name(alias)):
                variables[variable] = (alias, node)
    rows = []
    if not variables:
        return rows
    from .source_exports import _python_export
    exports = {}
    for node in nodes:
        if time.monotonic() >= deadline:
            break
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if not isinstance(node.func.value, ast.Name) or node.func.value.id not in variables:
            continue
        variable = node.func.value.id
        alias, declaration = variables[variable]
        if (node.lineno, node.col_offset) < (declaration.end_lineno, declaration.end_col_offset):
            continue
        if alias not in exports:
            exports[alias] = _python_export(path, source, alias)
        imported, ambiguous = exports[alias]
        if ambiguous or len(imported) != 1:
            continue
        record = imported[0]
        rows.append({'destination': record['destination'] + '.' + node.func.attr,
            'owner': record['destination'], 'import': record, 'line': node.lineno,
            'assignment_line': declaration.lineno, 'assignment_end_line': declaration.end_lineno,
            'receiver_spelling': variable, 'constructor_spelling': alias,
            'initializer_method': alias, 'initializer_kind': 'constructor',
            'language': 'python', 'scope': 'local_constructor_lexical_navigation',
            'identity_unverified': True})
        if len(rows) >= 6:
            break
    return rows

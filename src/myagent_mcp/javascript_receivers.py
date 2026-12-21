"""Source navigation for JS/TS instance fields, without runtime type inference."""
from __future__ import annotations

from pathlib import PurePosixPath
import posixpath
import re
import time

_CALLABLES = {'method_definition', 'function_declaration', 'function_expression',
              'generator_function_declaration', 'generator_function', 'arrow_function'}
_CLASSES = {'class_declaration', 'class'}
_IDENTIFIER = re.compile(r'[A-Za-z_$][\w$]*\Z')


def _text(source, node):
    return source[node.start_byte:node.end_byte].decode('utf-8') if node is not None else ''


def _module_destination(path, specifier, imported):
    if not specifier.startswith('.') or not _IDENTIFIER.fullmatch(imported):
        return None
    module = posixpath.normpath(str(PurePosixPath(path).parent / specifier))
    if module.startswith('../') or module == '..':
        return None
    suffix = PurePosixPath(module).suffix
    if suffix in {'.ts', '.tsx', '.js', '.jsx', '.mts', '.cts', '.mjs', '.cjs'}:
        module = module[:-len(suffix)]
    parts = module.split('/')
    # An explicit /index path is meaningful: do not silently rebase it.
    if not parts or any(not re.fullmatch(r'[\w$-]+', part) for part in parts):
        return None
    return '.'.join([*parts, imported])


def _member(node, source):
    if node is None or node.type != 'member_expression':
        return None
    obj, prop = (node.child_by_field_name(key) for key in ('object', 'property'))
    if obj is None or prop is None or obj.type != 'this' or prop.type != 'property_identifier':
        return None
    return _text(source, prop)


def constructed_receiver_calls(source, path, target, *, runtime, deadline):
    """Inspect one lexical class and retain a witnessed, unresolved source chain."""
    suffix = PurePosixPath(path).suffix.lower()
    language = 'typescript' if suffix in {'.ts', '.tsx', '.mts', '.cts'} else 'javascript'
    if (not target or target.get('kind') != 'method' or suffix not in
            {'.js', '.jsx', '.mjs', '.cjs', '.ts', '.tsx', '.mts', '.cts'}
            or runtime is None or not runtime.can_parse(language) or time.monotonic() >= deadline):
        return []
    encoded = source.encode('utf-8')
    if len(encoded) > 256_000 or source.count('\n') > 6000:
        return []
    try:
        tree = runtime._package.get_parser('tsx' if suffix == '.tsx' else language).parse(encoded)
    except Exception:
        return []
    if tree.root_node.has_error:
        return []
    visited = 0

    def nodes(root, *, skip_scopes=False):
        nonlocal visited
        stack = [root] if root is not None else []
        while stack:
            visited += 1
            if visited > 30000 or time.monotonic() >= deadline:
                raise TimeoutError
            node = stack.pop()
            yield node
            if skip_scopes and node != root and node.type in _CALLABLES | _CLASSES:
                continue
            stack.extend(reversed(node.named_children))

    def ordinary_method(node):
        return node.type == 'method_definition' and not any(
            child.type in {'static', 'get', 'set', 'decorator'} for child in node.children)

    try:
        matches = []
        for node in nodes(tree.root_node):
            if node.type not in _CLASSES:
                continue
            body = node.child_by_field_name('body')
            for method in body.named_children if body is not None else []:
                if (ordinary_method(method) and _text(encoded, method.child_by_field_name('name')) == target['name']
                        and method.start_point.row + 1 == target['start_line']
                        and method.end_point.row + 1 == target['end_line']):
                    matches.append((node, method))
        if len(matches) != 1:
            return []
        cls, function = matches[0]
        # Nested class captures and anonymous class expressions have another
        # lexical binding environment. Do not guess their imports.
        parent = cls.parent
        if parent is not None and parent.type == 'export_statement':
            parent = parent.parent
        if parent != tree.root_node:
            return []
        body = cls.child_by_field_name('body')
        members = body.named_children
        methods = [node for node in members if ordinary_method(node)]

        # Only top-level value imports. Duplicates and type-only imports cannot
        # establish a constructor candidate.
        imports = {}
        for statement in tree.root_node.named_children:
            if statement.type != 'import_statement' or any(c.type == 'type' for c in statement.children):
                continue
            string = next((c for c in statement.named_children if c.type == 'string'), None)
            specifier = _text(encoded, string)[1:-1]
            if not specifier.startswith('.') or '\\' in specifier:
                continue
            clause = next((c for c in statement.named_children if c.type == 'import_clause'), None)
            for item in clause.named_children if clause is not None else []:
                if item.type == 'identifier':
                    imports.setdefault(_text(encoded, item), []).append((specifier, 'default', statement))
                elif item.type == 'named_imports':
                    for entry in item.named_children:
                        if entry.type != 'import_specifier' or any(c.type == 'type' for c in entry.children):
                            continue
                        named, alias = (entry.child_by_field_name(k) for k in ('name', 'alias'))
                        imports.setdefault(_text(encoded, alias if alias is not None else named), []).append(
                            (specifier, _text(encoded, named), statement))

        def shadows(method, alias):
            # Conservative scope veto, including nested declarations.
            for node in nodes(method):
                bound = None
                if node.type in {'variable_declarator', 'function_declaration', 'class_declaration'}:
                    bound = node.child_by_field_name('name')
                elif node.type in {'required_parameter', 'optional_parameter', 'catch_clause'}:
                    bound = node.child_by_field_name('pattern') or node.child_by_field_name('parameter')
                elif node.type == 'formal_parameters':
                    if any(c.type == 'identifier' and _text(encoded,c) == alias for c in node.named_children):
                        return True
                if bound is not None and any(_text(encoded,n) == alias for n in nodes(bound)):
                    return True
            return False

        assignments = {}
        # Direct statement assignments only; conditional/nested initialization
        # does not establish a unique lifecycle initializer.
        for method in methods:
            method_body = method.child_by_field_name('body')
            for statement in method_body.named_children if method_body is not None else []:
                if statement.type != 'expression_statement' or len(statement.named_children) != 1:
                    continue
                node = statement.named_children[0]
                if node.type != 'assignment_expression':
                    continue
                field = _member(node.child_by_field_name('left'), encoded)
                right = node.child_by_field_name('right')
                constructor = right.child_by_field_name('constructor') if right is not None and right.type == 'new_expression' else None
                alias = _text(encoded, constructor)
                if field and constructor is not None and constructor.type == 'identifier':
                    assignments.setdefault(field, []).append((node, alias, method))
        assignments = {k:v[0] for k,v in assignments.items() if len(v)==1}
        selected_calls = []
        for call in nodes(function.child_by_field_name('body'), skip_scopes=True):
            if call.type == 'call_expression':
                fn = call.child_by_field_name('function')
                if fn is not None and fn.type == 'member_expression':
                    selected_calls.append((call,fn,_member(fn.child_by_field_name('object'),encoded)))
        fields = {field for _,_,field in selected_calls}
        assignments = {k:v for k,v in assignments.items() if k in fields}
        if not assignments:
            return []

        writes = {field:0 for field in assignments}
        blocked = set()

        def invalidate_write(left):
            field = _member(left, encoded)
            if field in writes:
                writes[field] += 1
                return
            if left is not None and left.type == 'subscript_expression':
                obj = left.child_by_field_name('object')
                if obj is not None and obj.type == 'this':
                    blocked.update(assignments)  # computed property key is not evaluated

        for method in [n for n in members if n.type == 'method_definition']:
            name = _text(encoded, method.child_by_field_name('name'))
            if name in writes:
                blocked.add(name)  # getter/setter/method collides with field
            if not ordinary_method(method):
                continue
            for node in nodes(method):
                if node.type in {'assignment_expression', 'augmented_assignment_expression'}:
                    invalidate_write(node.child_by_field_name('left'))
                elif node.type == 'update_expression':
                    invalidate_write(node.child_by_field_name('argument'))
                elif node.type == 'unary_expression' and _text(encoded,node).startswith('delete '):
                    argument = node.child_by_field_name('argument')
                    if argument is None:
                        argument = next((c for c in node.named_children),None)
                    field = _member(argument, encoded)
                    if field in writes:
                        blocked.add(field)
                    invalidate_write(argument)
                elif node.type == 'call_expression':
                    args = node.child_by_field_name('arguments')
                    callee = _text(encoded, node.child_by_field_name('function'))
                    if (callee in {'Object.assign','Object.defineProperty','Object.defineProperties',
                                   'Reflect.set','Reflect.deleteProperty','Reflect.defineProperty'} and args is not None
                            and any(c.type == 'this' for c in args.named_children)):
                        blocked.update(assignments)
        for node in members:
            if node.type in {'public_field_definition','field_definition'} and node.child_by_field_name('value') is not None:
                name = node.child_by_field_name('property') or node.child_by_field_name('name')
                blocked.add(_text(encoded,name))
        valid = {}
        for field, (assignment, alias, initializer) in assignments.items():
            if field in blocked or writes[field] != 1 or len(imports.get(alias,[])) != 1 or shadows(initializer,alias):
                continue
            rebound = False
            for node in nodes(tree.root_node, skip_scopes=True):
                binding = node.child_by_field_name('name') if node.type == 'variable_declarator' else (
                    node.child_by_field_name('left') if node.type in {'assignment_expression','augmented_assignment_expression'} else None)
                if binding is not None and _text(encoded,binding) == alias:
                    rebound = True
            if not rebound:
                valid[field] = (assignment,alias,initializer)

        rows = []
        for call,fn,field in selected_calls:
            method = fn.child_by_field_name('property')
            if field not in valid or method is None or method.type != 'property_identifier':
                continue
            assignment, alias, initializer = valid[field]
            init_name = _text(encoded,initializer.child_by_field_name('name'))
            if initializer == function:
                continue
            specifier, imported_name, import_node = imports[alias][0]
            destination = _module_destination(path,specifier,imported_name)
            if destination is None:
                continue
            rows.append({'destination':destination+'.'+_text(encoded,method), 'owner':destination,
                'import':{'destination':destination,'line':import_node.start_point.row+1,'end_line':import_node.end_point.row+1},
                'line':call.start_point.row+1,'assignment_line':assignment.start_point.row+1,
                'assignment_end_line':assignment.end_point.row+1,'receiver_spelling':'this.'+field,
                'constructor_spelling':alias,'initializer_method':init_name,
                'initializer_kind':'constructor' if init_name=='constructor' else 'lifecycle_method','language':language})
            if len(rows) >= 6:
                break
        return rows
    except TimeoutError:
        return []


def constructed_local_calls(source, path, target, *, runtime, deadline):
    """Find local ``const x = new Imported(); x.method()`` source routes.

    This is lexical navigation only: runtime class identity, alias rebinding,
    prototype mutation and dynamic dispatch remain unresolved.
    """
    suffix = PurePosixPath(path).suffix.lower()
    language = 'typescript' if suffix in {'.ts', '.tsx', '.mts', '.cts'} else 'javascript'
    if (not target or target.get('kind') not in {'function', 'method'} or suffix not in
            {'.js', '.jsx', '.mjs', '.cjs', '.ts', '.tsx', '.mts', '.cts'}
            or runtime is None or not runtime.can_parse(language) or time.monotonic() >= deadline):
        return []
    encoded = source.encode('utf-8')
    if len(encoded) > 256_000 or source.count('\n') > 6000:
        return []
    try:
        tree = runtime._package.get_parser('tsx' if suffix == '.tsx' else language).parse(encoded)
    except Exception:
        return []
    if tree.root_node.has_error:
        return []
    def text(node):
        return _text(encoded, node)
    def walk(root):
        stack = [root] if root is not None else []
        visited = 0
        while stack:
            visited += 1
            if visited > 30000 or time.monotonic() >= deadline:
                raise TimeoutError
            node = stack.pop()
            yield node
            if node is not root and node.type in _CALLABLES | _CLASSES:
                continue
            stack.extend(reversed(node.named_children))
    try:
        selected = []
        for node in walk(tree.root_node):
            if node.type not in _CALLABLES:
                continue
            name = node.child_by_field_name('name')
            if (text(name) == target.get('name') and node.start_point.row + 1 == target.get('start_line')
                    and node.end_point.row + 1 == target.get('end_line')):
                selected.append(node)
        if len(selected) != 1:
            return []
        function = selected[0]
        imports = {}
        for statement in tree.root_node.named_children:
            if statement.type != 'import_statement' or any(c.type == 'type' for c in statement.children):
                continue
            string = next((c for c in statement.named_children if c.type == 'string'), None)
            clause = next((c for c in statement.named_children if c.type == 'import_clause'), None)
            if string is None:
                continue
            specifier = text(string)[1:-1]
            for item in clause.named_children if clause is not None else []:
                if item.type == 'identifier':
                    imports.setdefault(text(item), []).append((specifier, 'default', statement))
                elif item.type == 'named_imports':
                    for entry in item.named_children:
                        if entry.type != 'import_specifier' or any(c.type == 'type' for c in entry.children):
                            continue
                        named, alias = entry.child_by_field_name('name'), entry.child_by_field_name('alias')
                        imports.setdefault(text(alias or named), []).append((specifier, text(named), statement))
        variables = {}
        body = function.child_by_field_name('body')
        for node in walk(body):
            if node.type != 'variable_declarator':
                continue
            name, value = node.child_by_field_name('name'), node.child_by_field_name('value')
            constructor = value.child_by_field_name('constructor') if value is not None and value.type == 'new_expression' else None
            if (name is not None and name.type == 'identifier' and constructor is not None
                    and constructor.type == 'identifier' and len(imports.get(text(constructor), ())) == 1):
                variables[text(name)] = (text(constructor), node)
        if not variables:
            return []
        rows = []
        for node in walk(body):
            if node.type != 'call_expression':
                continue
            fn = node.child_by_field_name('function')
            if fn is None or fn.type != 'member_expression':
                continue
            obj, method = fn.child_by_field_name('object'), fn.child_by_field_name('property')
            if (obj is None or obj.type != 'identifier' or method is None
                    or method.type != 'property_identifier' or text(obj) not in variables):
                continue
            alias, declaration = variables[text(obj)]
            specifier, imported, import_node = imports[alias][0]
            destination = _module_destination(path, specifier, imported)
            if destination is None:
                continue
            rows.append({'destination': destination + '.' + text(method), 'owner': destination,
                'import': {'destination': destination, 'line': import_node.start_point.row + 1,
                           'end_line': import_node.end_point.row + 1}, 'line': node.start_point.row + 1,
                'assignment_line': declaration.start_point.row + 1,
                'assignment_end_line': declaration.end_point.row + 1,
                'receiver_spelling': text(obj), 'constructor_spelling': alias,
                'initializer_method': alias, 'initializer_kind': 'constructor',
                'language': language, 'scope': 'local_constructor_lexical_navigation',
                'identity_unverified': True})
            if len(rows) >= 6:
                break
        return rows
    except TimeoutError:
        return []

"""Bounded module binding witnesses, independent of persisted graph parsing."""
from __future__ import annotations

from pathlib import PurePosixPath
import time

from .javascript_flow import CALLABLES


def find_module_constant(source, path, digest, symbol, *, runtime, deadline, require_export=False):
    """Locate one current module const; never evaluate it or add graph identities."""
    from myagent.relationship_inference import javascript_module_name

    suffix = PurePosixPath(path).suffix.lower()
    if not symbol or suffix not in {'.js', '.jsx', '.mjs', '.cjs', '.ts', '.tsx', '.mts', '.cts'}:
        return None
    encoded = source.encode('utf8')
    language = 'typescript' if suffix in {'.ts', '.tsx', '.mts', '.cts'} else 'javascript'
    if (len(encoded) > 256_000 or source.count('\n') > 6000 or time.monotonic() >= deadline
            or runtime is None or not runtime.can_parse(language)):
        return None
    module = javascript_module_name(path)
    name = symbol.rsplit('.', 1)[-1]
    qualified = module + '.' + name
    if symbol != qualified and not qualified.endswith('.' + symbol):
        return None
    try:
        root = runtime._package.get_parser('tsx' if suffix == '.tsx' else language).parse(encoded).root_node
    except (ValueError, RuntimeError, OSError):
        return None
    if root.has_error:
        return None

    def text(node):
        return encoded[node.start_byte:node.end_byte].decode('utf8') if node is not None else ''

    matches, declarations = [], 0
    for statement in root.named_children:
        if time.monotonic() >= deadline:
            return None
        node = statement.child_by_field_name('declaration') if statement.type == 'export_statement' else statement
        if node is None:
            continue
        if node.type in {'lexical_declaration', 'variable_declaration'}:
            for declaration in node.named_children:
                if declaration.type != 'variable_declarator':
                    continue
                binding = declaration.child_by_field_name('name')
                # Conservatively reject conflicting destructured bindings too.
                pending = [binding] if binding is not None else []
                while pending:
                    part = pending.pop()
                    if part.type in {'identifier', 'shorthand_property_identifier_pattern'} and text(part) == name:
                        declarations += 1
                    pending.extend(part.named_children)
                value = declaration.child_by_field_name('value')
                if (binding is not None and binding.type == 'identifier' and text(binding) == name
                        and text(node.child_by_field_name('kind')) == 'const' and value is not None
                        and value.type not in CALLABLES | {'class'}):
                    matches.append(statement)
        elif text(node.child_by_field_name('name')) == name:
            declarations += 1
        elif node.type == 'import_statement':
            # Import spellings are only a collision veto, not module resolution.
            pending = list(node.named_children)
            while pending:
                part = pending.pop()
                if part.type == 'identifier' and text(part) == name:
                    declarations += 1
                pending.extend(part.named_children)
    if len(matches) != 1 or declarations != 1 or time.monotonic() >= deadline:
        return None
    node = matches[0]
    if require_export and node.type != 'export_statement':
        return None
    return {'name': name, 'qualified_name': qualified, 'kind': 'constant', 'file_path': path,
            'start_line': node.start_point.row + 1, 'end_line': node.end_point.row + 1,
            'file_hash': digest, 'provenance': 'javascript-module-const-source',
            'navigation_only': True, 'identity_unverified': True,
            'interpretation': 'Unevaluated module const declaration, not a runtime value or indexed identity.'}


def helper_import_uses(packet, path, helpers, edges, *, runtime, deadline, limit):
    """Resolve only visible helper uses, never a nearby declaration or a partial body."""
    direct = [h for h in helpers if h['body_complete'] and h['kind'] == 'function'
              and h['match_basis'] in {'call_spelling_in_lexical_body', 'call_spelling_in_direct_helper',
                                       'documented_term_with_shared_prefix'}]
    for helper in direct[:min(2, limit)]:
        if packet.remaining < 800 or time.monotonic() >= deadline:
            break
        target = {'name':helper['symbol'].rsplit('.', 1)[-1], 'start_line':helper['line'],
                  'end_line':helper['end_line'], 'qualified_name':helper['symbol']}
        if path.endswith('.py'):
            yield from _python_helper_imports(packet, path, target, edges, deadline,
                constants=helper['match_basis']=='documented_term_with_shared_prefix')
        else:
            bindings = add_source_bindings(packet, path, target, runtime=runtime, deadline=deadline,
                                           limit=limit, include_types=False)
            for row in bindings.get('import_value_uses', ()):
                yield {**row, 'via':helper['symbol']}


def _python_helper_imports(packet, path, target, edges, deadline, *, constants=False):
    import ast
    from myagent.code_index import _python_import_from_target
    from .python_binding_dependencies import _catalog, _loads

    catalog, _ = _catalog(packet, path, deadline)
    if not catalog:
        return
    node = catalog['definitions'].get(target['name'])
    if (not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.end_lineno != target['end_line']
            or node.lineno < target['start_line'] or getattr(node, 'type_params', ())):
        return
    module = target['qualified_name'].rsplit('.', 1)[0]
    names = {}
    for name, lines in _loads(node, catalog).items():
        source = catalog['definitions'].get(name)
        if not isinstance(source, (ast.Import, ast.ImportFrom)):
            continue
        for alias in source.names:
            plain = isinstance(source, ast.Import)
            if (alias.asname or (alias.name.split('.')[0] if plain else alias.name)) != name:
                continue
            symbol = alias.name if plain else _python_import_from_target(module, source, alias.name)
            names[symbol] = (source, lines)
            if constants and not plain and alias.name.isupper():
                yield {'destination':symbol, 'line':min(lines), 'import_line':source.lineno,
                       'import_end_line':source.end_lineno, 'via':target['qualified_name']}
    for edge in edges:
        if edge.src_symbol != target['qualified_name'] or edge.edge_type != 'CALLS':
            continue
        for symbol, (source, lines) in names.items():
            if edge.line in lines and (edge.dst_symbol == symbol or edge.dst_symbol.startswith(symbol + '.')):
                yield {'destination':edge.dst_symbol, 'line':edge.line, 'import_line':source.lineno,
                       'import_end_line':source.end_lineno, 'via':target['qualified_name']}
                break


def add_source_bindings(packet, path, target, *, runtime, deadline, limit, include_types=True):
    result = {'candidates': [], 'status': 'unavailable', 'exhaustive': False,
              'interpretation': 'Same-file const declarations matching identifier spellings in the target. '
              'Initializers are unevaluated source, not runtime values or resolved identities; '
              'nested scopes and dynamic changes still require inspection.'}
    if not target:
        return {**result, 'status': 'disabled'}
    suffix = PurePosixPath(path).suffix.lower()
    if suffix == '.py':
        base = _python_bindings(packet, path, target, deadline=deadline, limit=limit) if limit else {**result, 'status': 'disabled'}
        from .python_binding_dependencies import add_python_dependencies
        base['dependencies'] = add_python_dependencies(packet, path, target, deadline=deadline, limit=limit)
        return base
    if not limit:
        return {**result, 'status': 'disabled'}
    if suffix == '.go':
        from .go_types import add_go_type_context
        return add_go_type_context(packet, path, target, deadline=deadline, limit=limit)
    if suffix not in {'.js', '.jsx', '.mjs', '.cjs', '.ts', '.tsx', '.mts', '.cts'}:
        return {**result, 'status': 'unsupported_language'}
    language = 'typescript' if suffix in {'.ts', '.tsx', '.mts', '.cts'} else 'javascript'
    source = packet.texts[path].encode('utf-8')
    if len(source) > 256_000:
        return {**result, 'status': 'parse_size_budget'}
    if time.monotonic() >= deadline:
        return {**result, 'status': 'time_budget'}
    if runtime is None or not runtime.can_parse(language):
        return {**result, 'status': 'parser_unavailable'}
    try:
        trees = packet.js_binding_trees
        if path not in trees:
            trees[path] = runtime._package.get_parser('tsx' if suffix == '.tsx' else language).parse(source)
        tree = trees[path]
    except Exception:
        return {**result, 'status': 'parser_error'}
    if tree.root_node.has_error:
        return {**result, 'status': 'syntax_error'}

    def text(node):
        return source[node.start_byte:node.end_byte].decode('utf-8') if node is not None else ''

    from myagent.relationship_inference import javascript_import_targets
    from myagent.javascript_paths import using_javascript_paths
    with using_javascript_paths(packet.alias_resolvers.get(path)):
        import_targets = javascript_import_targets(path, packet.texts[path])
    imported_names = {}
    for statement in tree.root_node.named_children:
        if statement.type != 'import_statement' or any(c.type == 'type' for c in statement.children):
            continue
        for clause in statement.named_children:
            if clause.type != 'import_clause':
                continue
            for group in clause.named_children:
                if group.type != 'named_imports':
                    continue
                for specifier in group.named_children:
                    if specifier.type != 'import_specifier' or any(c.type == 'type' for c in specifier.children):
                        continue
                    original, alias = (specifier.child_by_field_name(key) for key in ('name', 'alias'))
                    local = text(alias if alias is not None else original)
                    if local in import_targets:
                        imported_names.setdefault(local, []).append(statement)
    imported_names = {name: rows[0] for name, rows in imported_names.items() if len(rows) == 1}
    # The syntax parser does not necessarily reject duplicate lexical names.
    # Any competing module declaration vetoes the imported spelling.
    for statement in tree.root_node.named_children:
        node = statement.child_by_field_name('declaration') if statement.type == 'export_statement' else statement
        if node is None or node.type == 'import_statement':
            continue
        declarations = node.named_children if node.type in {'lexical_declaration', 'variable_declaration'} else [node]
        for declaration in declarations:
            binding = declaration.child_by_field_name('name')
            pending = [binding] if binding is not None else []
            while pending:
                current = pending.pop()
                if current.type in {'identifier', 'shorthand_property_identifier_pattern'}:
                    imported_names.pop(text(current), None)
                pending.extend(current.named_children)
    # Module scope only: no block, function, class, destructured or mutable
    # declarations. Repeated names are omitted instead of choosing a binding.
    definitions = {}
    for node in tree.root_node.named_children:
        if node.type == 'export_statement':
            node = node.child_by_field_name('declaration')
        if node is None or node.type != 'lexical_declaration' or text(node.child_by_field_name('kind')) != 'const':
            continue
        for declaration in node.named_children:
            if declaration.type != 'variable_declarator':
                continue
            name, value = declaration.child_by_field_name('name'), declaration.child_by_field_name('value')
            if name is not None and name.type == 'identifier' and value is not None:
                definitions.setdefault(text(name), []).append((node, value))
    definitions = {name: values[0] for name, values in definitions.items() if len(values) == 1
                   and values[0][1].type not in {'arrow_function', 'function_expression', 'generator_function', 'class'}}

    matches, pending, count = [], [tree.root_node], 0
    start, end = int(target['start_line']), int(target['end_line'])
    while pending:
        count += 1
        if count > 20000 or time.monotonic() >= deadline:
            # A partial walk might miss a shadowing declaration. Emit no candidates.
            return {**result, 'status': 'time_or_node_budget'}
        node = pending.pop()
        first, last = node.start_point.row + 1, node.end_point.row + 1
        if last < start or first > end:
            continue
        function = node.child_by_field_name('value') if node.type == 'variable_declarator' else node
        if function is not None and function.type in CALLABLES:
            name = node.child_by_field_name('name')
            if (text(name) == target['name'] and first == start and last == end
                    and not (node.type in CALLABLES and node.parent is not None
                             and node.parent.type == 'variable_declarator')):
                matches.append(function)
        pending.extend(node.named_children)
    if len(matches) != 1:
        return {**result, 'status': 'target_unresolved'}

    if language == 'typescript' and include_types:
        from .typescript_types import add_typescript_types
        result['type_context'] = add_typescript_types(packet,path,tree.root_node,matches[0],
                                                      deadline=deadline,limit=limit,runtime=runtime)

    uses, shadowed, pending = {}, set(), [matches[0]]
    while pending:
        count += 1
        if count > 20000 or time.monotonic() >= deadline:
            return {**result, 'status': 'time_or_node_budget'}
        node = pending.pop()
        first = node.start_point.row + 1
        if node.type in {'identifier', 'shorthand_property_identifier', 'shorthand_property_identifier_pattern'}:
            name = text(node)
            if name in definitions or name in imported_names:
                parent, declaring = node.parent, False
                while parent is not None and parent.type not in {'statement_block', 'program'}:
                    if parent.type in {'formal_parameters', 'required_parameter', 'optional_parameter', 'catch_clause'}:
                        declaring = True
                    binding = parent.child_by_field_name('name') if parent.type in {
                        'variable_declarator', 'function_declaration', 'class_declaration'} else None
                    if binding is not None and binding.start_byte <= node.start_byte < binding.end_byte:
                        declaring = True
                    if parent.type == 'arrow_function' and parent.child_by_field_name('parameter') == node:
                        declaring = True
                    parent = parent.parent
                type_only = False
                parent = node.parent
                while parent is not None and parent.type not in {'statement_block', 'program'}:
                    if parent.type in {'type_annotation', 'type_query', 'type_arguments', 'generic_type'}:
                        type_only = True
                        break
                    parent = parent.parent
                if declaring:
                    shadowed.add(name)
                elif not type_only:
                    uses.setdefault(name, set()).add(first)
        pending.extend(node.named_children)

    budget = min(1200, packet.remaining // 3)
    result['import_value_uses'] = [
        {'local_name': name, 'destination': import_targets[name], 'line': min(uses[name]),
         'import_line': imported_names[name].start_point.row + 1,
         'import_end_line': imported_names[name].end_point.row + 1}
        for name in sorted((uses.keys() & imported_names.keys()) - shadowed - definitions.keys(),
                           key=lambda n: (min(uses[n]), n))[:8]]
    for name in sorted((uses.keys() & definitions.keys()) - shadowed, key=lambda n: (min(uses[n]), n))[:min(limit, 4)]:
        node, _ = definitions[name]
        before = packet.remaining
        snippet = packet.add(path, node.start_point.row + 1, node.end_point.row + 1,
                             role='referenced_module_const', max_chars=min(500, budget))
        budget -= before - packet.remaining
        if not snippet:
            continue
        shown = next(row for row in packet.snippets if row['claim_id'] == snippet)
        complete = shown['end_line'] >= node.end_point.row + 1
        result['candidates'].append({'name': name, 'file_path': path, 'line': node.start_point.row + 1,
            'snippet_id': snippet, 'use_lines': sorted(uses[name])[:3], 'declaration_complete': complete,
            'navigation_only': True, 'identity_unverified': True,
            'next': None if complete else {'path': path, 'line': node.start_point.row + 1, 'max_related': 0}})
    return {**result, 'status': 'bounded', 'shadowed_names_omitted': len(shadowed)}


def _python_bindings(packet, path, target, *, deadline, limit):
    import ast
    import re

    result = {'candidates':[], 'status':'unavailable', 'exhaustive':False,
        'interpretation':'Module imports/assignments matching loaded names, or imports explicitly named in the target docstring. Source witnesses only; '
            'initializers are not evaluated, imports are not executed, runtime binding and mutations are unverified. '
            'Shadowed, repeated and conditional bindings are conservatively omitted.'}
    source = packet.texts[path]
    if len(source.encode('utf8')) > 256_000:
        return {**result,'status':'parse_size_budget'}
    if time.monotonic() >= deadline:
        return {**result,'status':'time_budget'}
    try:
        tree = ast.parse(source)
    except (SyntaxError, RecursionError, ValueError):
        return {**result,'status':'syntax_error'}
    # Complete bounded walk before choosing bindings: unseen stores can shadow a name.
    nodes, parents, pending = [], {}, [tree]
    while pending:
        if len(nodes) >= 20000 or time.monotonic() >= deadline:
            return {**result,'status':'time_or_node_budget'}
        node = pending.pop()
        nodes.append(node)
        children = list(ast.iter_child_nodes(node))
        parents.update((child, node) for child in children)
        pending.extend(children)
    matches = [node for node in nodes if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef))
        and node.name == target['name'] and target['start_line'] <= node.lineno
        and node.end_lineno == target['end_line']]
    if len(matches) != 1:
        return {**result,'status':'target_unresolved'}
    function = matches[0]
    # Methods do not capture their class namespace. They can read module names,
    # but a class inside a function can capture that function's local bindings.
    owner = parents[function]
    method = isinstance(owner, ast.ClassDef)
    scopes = [function]
    while isinstance(owner, ast.ClassDef):
        scopes.append(owner)
        owner = parents[owner]
    if owner is not tree:
        return {**result,'status':'nested_scope_unresolved'}
    if any(getattr(scope, 'type_params', ()) for scope in scopes):
        return {**result,'status':'type_parameter_scope_unresolved'}

    def bindings(node):
        if isinstance(node,ast.Name) and isinstance(node.ctx,(ast.Store,ast.Del)):
            return [node.id]
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            return [alias.asname or (alias.name.split('.')[0] if isinstance(node,ast.Import) else alias.name)
                    for alias in node.names]
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
            return [node.name]
        if isinstance(node,ast.arg):
            return [node.arg]
        if isinstance(node,ast.ExceptHandler) and node.name:
            return [node.name]
        if isinstance(node,(ast.MatchAs,ast.MatchStar)) and node.name:
            return [node.name]
        if isinstance(node,ast.MatchMapping) and node.rest:
            return [node.rest]
        return []

    definitions = {}
    for statement in tree.body:
        if isinstance(statement,(ast.Import,ast.ImportFrom)):
            for name in bindings(statement):
                definitions.setdefault(name,[]).append(statement)
        elif isinstance(statement,(ast.Assign,ast.AnnAssign)):
            targets = statement.targets if isinstance(statement,ast.Assign) else [statement.target]
            if statement.value is not None:
                for node in targets:
                    if isinstance(node,ast.Name):
                        definitions.setdefault(node.id,[]).append(statement)
    counts, pending = {}, list(tree.body)
    while pending:
        node = pending.pop()
        for name in bindings(node):
            counts[name] = counts.get(name,0)+1
        if not isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef,ast.Lambda)):
            pending.extend(ast.iter_child_nodes(node))
    if '*' in counts:
        return {**result,'status':'wildcard_import_unresolved'}
    definitions = {name:rows[0] for name,rows in definitions.items() if counts.get(name)==1 and len(rows)==1}
    used, shadowed = {}, set()
    for node in ast.walk(function):
        shadowed.update(bindings(node))
    if method:
        shadowed.add('__class__')  # The implicit class cell is not a module alias.
    # A method's decorators/defaults/annotations are evaluated in a different
    # scope from its body. Do not attribute their names to module bindings.
    body_nodes = (node for statement in function.body for node in ast.walk(statement)) if method else ast.walk(function)
    for node in body_nodes:
        if isinstance(node,ast.Name) and isinstance(node.ctx,ast.Load) and node.id in definitions:
            used.setdefault(node.id,set()).add(node.lineno)
    documented = {}
    docstring = ast.get_docstring(function, clean=False)
    if docstring is not None:
        doc = function.body[0]
        lines = packet.files[path][1]
        for name, binding in definitions.items():
            if not isinstance(binding, (ast.Import, ast.ImportFrom)) or name in shadowed or name in used:
                continue
            pattern = re.compile(r'(?<![\w$])' + re.escape(name) + r'(?![\w$])')
            if pattern.search(docstring):
                for number in range(doc.lineno, min(doc.end_lineno, doc.lineno + 59) + 1):
                    if pattern.search(lines[number - 1]):
                        documented[name] = number
                        break
    if time.monotonic() >= deadline:
        return {**result,'status':'time_budget'}
    names = sorted(used.keys()-shadowed,key=lambda name:(min(used[name]),name))
    names += sorted(documented, key=lambda name: (documented[name], name))
    budget = min(1200,packet.remaining//3)
    for name in names[:8]:
        node = definitions[name]
        context = {}
        if name in documented:
            before = packet.remaining
            witness = packet.add(path, documented[name], documented[name], role='documented_api_reference',
                                 max_chars=min(400, budget))
            budget -= before - packet.remaining
            if witness is None:
                continue
            context = {'documented_at': {'file_path': path, 'line': documented[name], 'snippet_id': witness},
                       'match_basis': 'name_in_target_docstring'}
        before = packet.remaining
        snippet = packet.add(path,node.lineno,node.end_lineno,
            role='documented_module_import' if context else 'referenced_module_binding',
            max_chars=min(1200,budget),metadata={'binding_names':[name],'lexical_scope':'module',
                'navigation_only':True,'identity_unverified':True,
                **context, 'interpretation':result['interpretation'] +
                    (' A documentation mention is not a required dependency or a proven runtime use.' if context else '')})
        budget -= before-packet.remaining
        if snippet:
            shown = next(row for row in packet.snippets if row['claim_id']==snippet)
            complete = shown['end_line'] >= node.end_lineno
            result['candidates'].append({'name':name,'file_path':path,'line':node.lineno,
                'snippet_id':snippet,'use_lines':sorted(used.get(name, ()))[:3], 'declaration_complete':complete,
                **context,
                'navigation_only':True,'identity_unverified':True,
                'next':None if complete else {'path':path,'line':node.lineno,'max_related':0}})
    return {**result,'status':'bounded','shadowed_names_omitted':len(set(used)&shadowed),
            'bindings_omitted':len(names)-len(result['candidates'])}

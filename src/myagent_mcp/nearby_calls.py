"""Bounded source navigation for Python and JS/TS imports and call sites."""
import ast
import hashlib
import os
import posixpath
import stat
import time
from itertools import islice
from pathlib import PurePosixPath

from myagent.errors import PolicyError
from myagent.workspace import decode_text


def _python_imports(tree, candidate, source_path, target_name, *, package=False):
    names = {}
    def matches(module, level=0):
        if not module or level > len(candidate.parent.parts):
            return False
        relative = PurePosixPath(*module)
        relative = relative/'__init__.py' if package else relative.with_suffix('.py')
        if level:
            return candidate.parents[level-1]/relative == source_path
        return source_path in (relative, 'src'/relative, 'Lib'/relative)

    for node in tree.body:
        if isinstance(node,ast.Import):
            for item in node.names:
                if matches(item.name.split('.')):
                    names[f'{item.asname or item.name}.{target_name}'] = node
        elif isinstance(node,ast.ImportFrom):
            module = node.module.split('.') if node.module else []
            for item in node.names:
                local = item.asname or item.name
                if item.name == target_name and matches(module,node.level):
                    names[local] = node
                elif item.name == (source_path.parent.name if package else source_path.stem) and matches([*module,item.name],node.level):
                    names[f'{local}.{target_name}'] = node
    return names


def _dotted_name(node):
    parts = []
    while isinstance(node,ast.Attribute) and len(parts)<16:
        parts.append(node.attr)
        node = node.value
    if isinstance(node,ast.Name):
        return '.'.join([node.id,*reversed(parts)])


def python_calls(packet, path, source_path, target_name, deadline, *, package=False):
    """Resolve direct call spellings in module functions and methods, ignoring shadowed names."""
    from .python_binding_dependencies import _catalog, _bound
    catalog, _ = _catalog(packet,path,deadline)
    if not catalog:
        return
    names = _python_imports(catalog['tree'],PurePosixPath(path),PurePosixPath(source_path),target_name,package=package)
    if path == source_path:
        names[target_name] = catalog['definitions'].get(target_name)
    names = {n:d for n,d in names.items() if d and catalog['definitions'].get(n.partition('.')[0])==d}
    if not names:
        return
    functions = (ast.FunctionDef,ast.AsyncFunctionDef)
    parents = catalog['parents']
    bindings = {}
    for node in catalog['nodes']:
        if isinstance(node,ast.Attribute) and isinstance(node.ctx,(ast.Store,ast.Del)):
            names.pop(_dotted_name(node),None)
    for call in reversed(catalog['nodes']):
        if time.monotonic() >= deadline:
            return
        if not isinstance(call,ast.Call) or (spelling := _dotted_name(call.func)) not in names:
            continue
        local = spelling.partition('.')[0]
        node, owner, blocked = call, None, False
        while node in parents:
            child, node = node, parents[node]
            if isinstance(node,(ast.Lambda,ast.ClassDef)) and not owner:
                blocked = True
                break
            if isinstance(node,functions):
                if child not in node.body:
                    blocked = True
                    break
                if node not in bindings:
                    bindings[node] = {name for n in ast.walk(node) for name in _bound(n)}
                if local in bindings[node]:
                    blocked = True
                    break
                owner = owner or node
            if isinstance(node,ast.comprehension) or (isinstance(node,(ast.ListComp,ast.DictComp,ast.SetComp,ast.GeneratorExp))
                    and any(local in _bound(n) for g in node.generators for n in ast.walk(g.target))):
                blocked = True
                break
        if not blocked and (owner or call.lineno > names[spelling].end_lineno):
            yield call, owner, names[spelling] if path != source_path else None, spelling


def _argument_setup(call):
    """Locate simple const initializers in enclosing blocks as navigation only."""
    args = call.child_by_field_name('arguments')
    if not args or args.named_child_count > 32:
        return {}
    slots, result = {}, {}
    for i, arg in enumerate((n for n in args.named_children if n.type!='comment'), 1):
        if arg.type == 'spread_element':
            break
        if arg.end_byte - arg.start_byte > 240:
            continue
        expression = arg.text.decode('utf8')
        if arg.type == 'arrow_function' and arg.start_point.row == arg.end_point.row:
            result[str(i)] = {'expression':expression, 'inline_arrow':True}
            continue
        if arg.type == 'member_expression':
            arg = arg.child_by_field_name('object')
            if arg and arg.type == 'this':
                result[str(i)] = {'expression':expression}
                continue
        if arg and arg.type == 'identifier':
            slots.setdefault(arg.text, []).append(str(i))
            result[str(i)] = {'expression':expression}
    scope = call.parent
    for _ in range(48):
        if not scope or not slots:
            break
        if scope.type in ('statement_block','program') and scope.named_child_count <= 128:
            for stmt in scope.named_children:
                if stmt.start_byte >= call.start_byte:
                    break
                if stmt.type != 'lexical_declaration' or stmt.child(0).type != 'const':
                    continue
                for binding in stmt.named_children:
                    name = binding.child_by_field_name('name')
                    if name and name.text in slots and stmt.end_point.row - stmt.start_point.row <= 3:
                        for slot in slots.pop(name.text):
                            result[slot]['setup'] = [stmt.start_point.row+1,stmt.end_point.row+1]
        scope = scope.parent
    return result


def _collection_reads(call, owner, deadline):
    """Find short sibling methods taking items from a directly passed this field."""
    if not owner or owner.type != 'method_definition' or owner.parent.type != 'class_body':
        return []
    args = call.child_by_field_name('arguments')
    if not args or args.named_child_count > 32 or owner.parent.named_child_count > 128:
        return []

    def field(node):
        if node and node.type == 'member_expression' and node.child_by_field_name('object').type == 'this':
            return node.child_by_field_name('property').text

    fields = {key for arg in args.named_children if (key := field(arg))}
    if not fields:
        return []
    static = any(c.type == 'static' for c in owner.children)
    reads = []
    remaining = 2048
    for method in owner.parent.named_children:
        if time.monotonic() >= deadline or len(reads) >= 2:
            break
        if (method.type != 'method_definition' or method == owner or method.end_byte-method.start_byte > 600
                or any(c.type == 'static' for c in method.children) != static):
            continue
        pending = [method.child_by_field_name('body')]
        while pending:
            remaining -= 1
            if not remaining or time.monotonic() >= deadline:
                return reads
            node = pending.pop()
            if not node or node.type in ('class_body','method_definition','arrow_function','function_expression',
                                         'function_declaration','generator_function','generator_function_declaration'):
                continue
            fn = node.child_by_field_name('function') if node.type == 'call_expression' else None
            if (fn and fn.type == 'member_expression' and fn.child_by_field_name('property').text in (b'shift',b'pop')
                    and field(fn.child_by_field_name('object')) in fields):
                reads.append([method.start_point.row+1, method.end_point.row+1])
                break
            pending.extend(node.named_children)
    return reads


def _function_export(packet, path, name, runtime):
    """Only credit an explicit export on the named function itself."""
    lang = 'tsx' if path.endswith('.tsx') else 'typescript' if path.endswith(('.ts','.mts','.cts')) else 'javascript'
    if not runtime or not runtime.can_parse('typescript' if lang=='tsx' else lang):
        return None
    packet.read(path)
    raw = packet.texts[path].encode('utf8')
    if len(raw) > 256000 or b'export' not in raw:
        return None
    tree = packet.js_binding_trees.get(path)
    if tree is None:
        tree = runtime._package.get_parser(lang).parse(raw)
    if tree.root_node.has_error:
        return None
    matches, defaults = [], 0
    for stmt in tree.root_node.named_children:
        if stmt.type != 'export_statement':
            continue
        default = any(child.type == 'default' for child in stmt.children)
        defaults += default
        fn = stmt.child_by_field_name('declaration')
        if (fn and fn.type in ('function_declaration','generator_function_declaration')
                and (identifier := fn.child_by_field_name('name')) and identifier.text == name):
            matches.append('default' if default else 'named')
    if len(matches) == 1 and defaults <= 1:
        return matches[0]


def _matches_module(packet, path, candidate, module, deadline):
    from .completion_imports import local_import_paths
    source = PurePosixPath(path)
    imported = posixpath.normpath(posixpath.join(str(candidate.parent), module))
    if imported == path:
        return True
    if imported == str(source.with_suffix('')):
        return local_import_paths(packet,str(candidate),module,deadline=deadline) == [path]
    # A TypeScript source may spell its relative import with the emitted JS
    # suffix. Never redirect an existing JS file or choose between TS and TSX.
    suffix = {'.ts':'.js','.tsx':'.js','.mts':'.mjs','.cts':'.cjs'}.get(source.suffix)
    if not suffix or imported != str(source.with_suffix(suffix)):
        return False
    peers = [imported]
    if suffix == '.js':
        peers.append(str(source.with_suffix('.tsx' if source.suffix=='.ts' else '.ts')))
    for peer in peers:
        try:
            relative, file = packet.workspace.resolve(peer, allow_missing=True)
            if relative != peer or packet.workspace.is_protected(peer) or file.exists() or file.is_symlink():
                return False
        except (OSError, PolicyError, ValueError):
            return False
    return True


def _unshadowed(root, names, deadline, *, declarations=()):
    """Conservatively drop locally rebound imports, including destructured parameters."""
    pending = [root]
    for _ in range(20000):
        if not pending or not names:
            return names
        if time.monotonic() >= deadline:
            break
        node = pending.pop()
        # `export {local as publicName}` reads the binding. Neither name in
        # that specifier creates a local variable. Export declarations, e.g.
        # `export const local`, still need the normal shadowing checks below.
        if node.type in ('import_statement', 'export_specifier') or node in declarations:
            continue
        if node.type == 'with_statement':
            return {}
        if node.type in ('identifier','type_identifier','shorthand_property_identifier_pattern') and node.text in names:
            parent = node.parent
            while parent and parent.type in ('object_pattern','array_pattern','rest_pattern','pair_pattern',
                                             'assignment_pattern','object_assignment_pattern'):
                parent = parent.parent
            if parent and (parent.type in ('required_parameter','optional_parameter','formal_parameters') or
                    parent.child_by_field_name('parameter') == node or
                    (parent.type in ('for_in_statement','assignment_expression','augmented_assignment_expression')
                     and parent.child_by_field_name('left') == node) or
                    ((field := parent.child_by_field_name('name')) and field.start_byte <= node.start_byte < field.end_byte)):
                names.pop(node.text)
        pending.extend(node.named_children)
    return {}


def add_call_witnesses(packet):
    """Keep import and sibling evidence available after call metadata is projected out."""
    calls = [s for s in packet.snippets if s.get('call_context', {}).get('call_complete')]
    for role in ('import_witness', 'collection_read'):
        for row in calls:
            context = row['call_context']
            spans = [context['import_lines']] if role == 'import_witness' else context.get('collection_reads', ())
            path = row['file_path']
            _, lines = packet.files[path]
            for start, end in spans:
                # Optional evidence must fit in full. Don't spend the remaining
                # budget on a partial import or a method without its return.
                if end > len(lines) or end-start > 64:
                    continue
                if sum(len(f'{n}: {lines[n-1]}')+1 for n in range(start,end+1)) <= min(800, packet.remaining):
                    packet.add(path, start, end, role=role, expected_hash=row['file_hash'],
                               metadata={'navigation_only':True, 'identity_unverified':True})


def _nearby_files(packet, source_path, extensions, target_name, default, deadline, *, children=False, include_tests=True, file_limit=16):
    from myagent.path_classification import is_test_path
    paths = set()
    directories = list(source_path.parents)[:1 if children else 2]
    for directory in directories:
        if time.monotonic() >= deadline:
            break
        try:
            with os.scandir(packet.workspace.root / directory) as entries:
                for entry in islice(entries, 96):
                    candidate = directory / entry.name
                    if (children and directory == source_path.parent and len(directories)<17
                            and not entry.name.startswith('.') and entry.name not in ('node_modules','dist','build','test','tests')
                            and not packet.workspace.is_protected(str(candidate)) and entry.is_dir(follow_symlinks=False)
                            and not getattr(entry.stat(follow_symlinks=False),'st_file_attributes',0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                        directories.append(candidate)
                    if (candidate != source_path and candidate.suffix in extensions and entry.is_file(follow_symlinks=False)
                            and (include_tests or not is_test_path(str(candidate)))):
                        paths.add(candidate)
        except OSError:
            continue
    for candidate in sorted(paths, key=lambda p: (p.stem != source_path.stem, str(p)))[:96 if children else file_limit]:
        if time.monotonic() >= deadline or packet.remaining < 350:
            break
        try:
            relative, absolute = packet.workspace.require_readable(str(candidate))
            if relative != str(candidate):
                continue
            with absolute.open('rb') as stream:
                content = stream.read(131073)
        except (PolicyError, OSError):
            continue
        if len(content) > 131072 or (target_name not in content and not (default and source_path.stem.encode() in content)):
            continue
        yield candidate, content


def _package_export(packet, source, name, deadline):
    """Only a unique, explicit, unchanged-name re-export in the immediate package."""
    from .python_binding_dependencies import _catalog
    init = source.with_name('__init__.py')
    if init == source or not source.parent.name or time.monotonic() >= deadline:
        return
    try:
        digest, lines = packet.read(str(init))
    except (PolicyError, OSError, ValueError):
        return
    if name not in packet.texts[str(init)]:
        return
    catalog, _ = _catalog(packet,str(init),deadline)
    node = catalog and catalog['definitions'].get(name)
    if not isinstance(node, ast.ImportFrom) or _python_imports(catalog['tree'], init, source, name).get(name) is not node:
        return
    if node.end_lineno-node.lineno > 12 or not any(a.name==name and (a.asname or name)==name for a in node.names):
        return
    size = sum(len(f'{i}: {lines[i-1]}')+1 for i in range(node.lineno,node.end_lineno+1))
    if size <= 500:
        return {'file_path':str(init),'line':node.lineno,'end_line':node.end_lineno,'file_hash':digest}


def _consumer_sites(call, parents):
    """Describe syntax, not inferred output types or exceptions raised by the target."""
    parent = parents.get(call)
    if isinstance(parent, ast.Return):
        yield {'kind':'returned','line':parent.lineno}
    elif isinstance(parent, ast.Assign) and len(parent.targets)==1:
        lhs = parent.targets[0]
        if isinstance(lhs,(ast.Tuple,ast.List)) and all(isinstance(x,ast.Name) for x in lhs.elts):
            yield {'kind':'unpacked','line':lhs.lineno,'items':len(lhs.elts)}
    elif isinstance(parent,ast.Attribute) and isinstance(parent.ctx,ast.Load):
        yield {'kind':'attribute_read','line':parent.end_lineno}
    elif isinstance(parent,ast.Subscript) and parent.value is call and isinstance(parent.ctx,ast.Load):
        yield {'kind':'indexed','line':parent.end_lineno}
    child = call
    for _ in range(12):
        node = parents.get(child)
        if not node or isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.Lambda,ast.ClassDef)):
            break
        if isinstance(node,ast.Try) and child in node.body:
            for handler in node.handlers[:2]:
                if handler.type and handler.type.end_lineno==handler.lineno:
                    yield {'kind':'enclosing_except','line':handler.lineno}
            break
        child = node


def _call_windows(packet, path, target, runtime, deadline, include_tests):
    source_path = PurePosixPath(path)
    extensions = ({'.py'} if source_path.suffix == '.py' else
                  {'.js', '.jsx', '.ts', '.tsx', '.mts', '.cts', '.mjs', '.cjs'})
    if source_path.suffix not in extensions:
        return
    target_name = target['name'].encode()
    export = _function_export(packet,path,target_name,runtime) if source_path.suffix != '.py' else None
    default = export == 'default'
    bridge = (_package_export(packet,source_path,target['name'],deadline)
              if source_path.suffix=='.py' and target.get('kind')=='function' else None)
    candidates = _nearby_files(packet,source_path,extensions,target_name,default,deadline,
                               include_tests=include_tests,file_limit=32)
    for candidate, content in candidates:
        if source_path.suffix == '.py':
            from .code_context import SourcePacket
            probe = SourcePacket(packet.workspace,max_chars=0)
            relative = str(candidate)
            probe.texts[relative] = decode_text(content).replace('\r\n','\n').replace('\r','\n')
            lines = probe.texts[relative].split('\n')
            def sites():
                for call in python_calls(probe,relative,path,target['name'],deadline):
                    yield (*call, None)
                if bridge and relative!=bridge['file_path']:
                    for call in python_calls(probe,relative,bridge['file_path'],target['name'],deadline,package=True):
                        yield (*call, bridge)
            for call, owner, imported, spelling, via in islice(sites(), 2):
                start, end = call.lineno, call.end_lineno
                context = {'call_line':start,'call_end_line':end,'import_lines':[imported.lineno,imported.end_lineno],
                           'local_name':spelling,'navigation_only':True}
                if via:
                    context['reexport'] = via
                sites_used = list(_consumer_sites(call,probe._python_binding_catalogs[relative][0]['parents']))
                if sites_used:
                    context['consumer_sites'] = sites_used
                if owner:
                    context['caller'] = {'name':owner.name,'line':owner.lineno,'end_line':owner.end_lineno}
                first, last = max(1, start-2), end+3
                budget = min(900, packet.remaining // 2)
                if owner:
                    first, last = max(first,owner.lineno), min(last,owner.end_lineno)
                    # Input construction and guard branches often precede a final
                    # return call. Keep short callers whole only when they fit.
                    if owner.end_lineno-owner.lineno < 40:
                        cost = sum(len(f'{i}: {lines[i-1]}')+1 for i in range(owner.lineno,owner.end_lineno+1))
                        if cost <= min(2000, packet.remaining // 3):
                            first, last, budget = owner.lineno, owner.end_lineno, cost
                yield relative, content, first, last, budget, context
            continue
        for node, imported in islice(javascript_import_sites(packet,path,candidate,content,target_name,default,runtime,deadline), 2):
            fn = node.child_by_field_name('function')
            start, end = node.start_point.row + 1, node.end_point.row + 1
            # Factory calls alone omit how the caller prepares arguments or
            # uses the result. Keep a bounded lexical window within its
            # callable, without claiming resolved types or runtime data flow.
            owner = node.parent
            while owner is not None and owner.type not in {
                'function_declaration','generator_function_declaration','function_expression',
                'generator_function','arrow_function','method_definition'}:
                owner = owner.parent
            first = max(owner.start_point.row + 1 if owner else 1, start - 8)
            last = min(owner.end_point.row + 1 if owner else content.count(b'\n') + 1, end + 10)
            budget = min(1200, packet.remaining // 2)
            lines = decode_text(content).replace('\r\n','\n').replace('\r','\n').split('\n')
            # Prior setup must not consume the space needed for the call.
            while first < start and sum(len(f'{n}: {lines[n-1]}') + 1 for n in range(first,start)) > budget // 4:
                first += 1
            reads = _collection_reads(node, owner, deadline)
            if reads and owner.end_point.row - owner.start_point.row < 32:
                begin, finish = owner.start_point.row+1, owner.end_point.row+1
                if sum(len(f'{n}: {lines[n-1]}')+1 for n in range(begin,finish+1)) <= budget:
                    first, last = begin, finish
            context = {'call_line':start, 'call_end_line':end, 'navigation_only':True,
                'local_name':fn.text.decode('utf8'), 'import_kind':'default' if default else 'named',
                'direct_export':bool(export),
                'import_lines':[imported.start_point.row+1, imported.end_point.row+1],
                'argument_setup_candidates':_argument_setup(node),
                'scope':'Bounded lexical source around an imported call, including argument setup and result uses '
                        'when nearby. Binding, execution and compatibility are unverified.'}
            if reads:
                context['collection_reads'] = reads
            if owner:
                context['caller'] = {'line':owner.start_point.row + 1, 'end_line':owner.end_point.row + 1,
                    'next':{'tool':'code_context','path':str(candidate),'line':owner.start_point.row + 1,
                            'mode':'source','max_related':0}}
                name = owner.child_by_field_name('name')
                if name and name.type in ('identifier','property_identifier') and name.start_point.row == owner.start_point.row:
                    context['caller']['name'] = name.text.decode('utf8')
            yield str(candidate), content, first, last, budget, context


def add_nearby_calls(packet, path, target, *, runtime, deadline, limit, include_tests=True):
    """Give the second slot to another file before repeating the first caller."""
    if not limit or not target or packet.remaining < 350:
        return []
    rows, fallback = [], None
    def emit(window):
        file, content, first, last, budget, context = window
        start, end = context['call_line'],context['call_end_line']
        via = context.get('reexport')
        if via:
            if packet.remaining < 850:
                return
            packet.add(via['file_path'],via['line'],via['end_line'],role='reexport_witness',
                       expected_hash=via['file_hash'],metadata={'navigation_only':True,'identity_unverified':True})
        snippet = packet.add(file, first, last, role='nearby_import_call',
            expected_hash=hashlib.sha256(content).hexdigest(), max_chars=budget,
            metadata={'call_context':context,'identity_unverified':True,'navigation_only':True})
        witness = next((s for s in packet.snippets if s['claim_id']==snippet), None)
        if witness and witness['line']<=start and witness['end_line']>=end:
            context['call_complete'] = True
            if 'consumer_sites' in context:
                context['consumer_sites'] = [s for s in context['consumer_sites']
                                             if witness['line']<=s['line']<=witness['end_line']]
            if witness.get('call_context') is not context:
                witness.setdefault('additional_calls', []).append(context)
            rows.append({'file_path':file,'line':start,'snippet_id':snippet,'identity_unverified':True})
        else:
            context.pop('consumer_sites',None)

    for window in _call_windows(packet,path,target,runtime,deadline,include_tests):
        if rows and rows[0]['file_path']==window[0]:
            fallback = window
            continue
        emit(window)
        if len(rows)>=min(limit,2):
            return rows
    if fallback:
        emit(fallback)
    return rows


def javascript_import_sites(packet,path,candidate,content,target_name,default,runtime,deadline):
    language = 'typescript' if candidate.suffix in {'.ts', '.tsx', '.mts', '.cts'} else 'javascript'
    if not runtime or not runtime.can_parse(language):
        return
    parser = runtime._package.get_parser('tsx' if candidate.suffix == '.tsx' else language)
    root = parser.parse(content).root_node
    if root.has_error:
        return
    names = javascript_import_names(packet,path,candidate,root,target_name,default,deadline)
    if not names:
        return
    pending = [root]
    while pending and time.monotonic() < deadline:
        node = pending.pop()
        fn = node.child_by_field_name('function') if node.type == 'call_expression' else None
        if fn and fn.text in names:
            yield node, names[fn.text]
        pending.extend(reversed(node.named_children))


def javascript_import_bindings(declaration):
    """Yield the exported name and exact local identifier for value imports."""
    if any(child.type == 'type' for child in declaration.children):
        return
    for clause in declaration.named_children:
        if clause.type != 'import_clause':
            continue
        for group in clause.named_children:
            if group.type == 'identifier':
                yield b'default', group
            elif group.type == 'named_imports':
                for binding in group.named_children:
                    original = binding.child_by_field_name('name')
                    if (binding.type == 'import_specifier' and original
                            and not any(child.type == 'type' for child in binding.children)):
                        yield original.text, binding.child_by_field_name('alias') or original


def javascript_import_names(packet,path,candidate,root,target_name,default,deadline):
    names = {}
    for declaration in root.named_children:
        if declaration.type != 'import_statement':
            continue
        spec = declaration.child_by_field_name('source')
        if spec is None:
            continue
        module = spec.text[1:-1].decode('utf-8', 'replace')
        if not module.startswith(('./','../')) or not _matches_module(packet,path,candidate,module,deadline):
            continue
        for exported, local in javascript_import_bindings(declaration):
            if exported == (b'default' if default else target_name):
                names[local.text] = declaration
    return _unshadowed(root,names,deadline) if names else {}

"""Bounded JavaScript/TypeScript caller navigation.

Explicit relative imports are navigation, not proof of runtime dispatch.
"""
from __future__ import annotations

import time

from .javascript_flow import CALLABLES


_EXTENSIONS = {'.js', '.jsx', '.mjs', '.cjs', '.ts', '.tsx', '.mts', '.cts'}
_DECLARATIONS = {'function_declaration', 'method_definition'}


def _module(packet, path, runtime, deadline):
    from pathlib import PurePosixPath
    suffix = PurePosixPath(path).suffix.lower()
    if suffix not in _EXTENSIONS or not runtime or time.monotonic() >= deadline:
        return None
    language = 'typescript' if suffix in {'.ts','.tsx','.mts','.cts'} else 'javascript'
    source = packet.texts[path].encode('utf8')
    if len(source) > 256000 or source.count(b'\n') > 6000 or not runtime.can_parse(language):
        return None
    try:
        if path not in packet.js_binding_trees:
            parser = runtime._package.get_parser('tsx' if suffix == '.tsx' else language)
            packet.js_binding_trees[path] = parser.parse(source)
        root = packet.js_binding_trees[path].root_node
    except (AttributeError, ImportError, ValueError, RuntimeError, OSError):
        return None
    if not root.has_error:
        return root


def _typed_maps(packet, path, target, root, deadline):
    """Show module maps keyed by a declared input type and one observed write."""
    from .javascript_parameters import _walk, _items
    from .nearby_calls import _unshadowed
    if not path.endswith(('.ts','.tsx','.mts','.cts')):
        return
    keys, maps = set(), {}
    for stmt in root.named_children:
        decl = stmt.child_by_field_name('declaration') if stmt.type=='export_statement' else stmt
        if time.monotonic() >= deadline:
            return
        if not decl:
            continue
        if (decl.type=='function_declaration' and stmt.start_point.row+1==target['start_line']
                and decl.child_by_field_name('name').text==target['name'].encode()):
            for arg in _items(decl.child_by_field_name('parameters')):
                annotation = arg.child_by_field_name('type')
                if annotation and len(parts:=_items(annotation))==1 and parts[0].type=='type_identifier':
                    keys.add(parts[0].text)
        if decl.type!='lexical_declaration' or decl.children[0].type!='const':
            continue
        for var in _items(decl):
            name, value = var.child_by_field_name('name'), var.child_by_field_name('value')
            if not name or name.type!='identifier' or not value or value.type!='new_expression':
                continue
            types = value.child_by_field_name('type_arguments')
            if (types and len(args:=_items(types))==2 and args[0].type=='type_identifier'
                    and value.child_by_field_name('constructor').text in (b'Map',b'WeakMap')):
                maps[name.text] = (args[0].text,stmt)
    wanted = {key:stmt for key,(typ,stmt) in maps.items() if typ in keys}
    if not wanted or len(wanted)>2:
        return
    digest, lines = packet.files[path]
    for i, node in enumerate(_walk(root)):
        if not wanted or i>=20000 or time.monotonic()>=deadline:
            return
        if node.type!='call_expression':
            continue
        fn = node.child_by_field_name('function')
        if not fn or fn.type!='member_expression' or fn.child_by_field_name('property').text!=b'set':
            continue
        obj = fn.child_by_field_name('object')
        if obj.type!='identifier' or obj.text not in wanted:
            continue
        # Verify the spelling is not rebound in the enclosing function.
        owner = node
        while owner.parent and owner.parent!=root:
            owner = owner.parent
        if not _unshadowed(owner,{obj.text:True},deadline):
            continue
        decl = wanted.pop(obj.text)
        spans = [(decl.start_point.row+1,decl.end_point.row+1,'typed_map_declaration'),
                 (node.start_point.row+1,node.end_point.row+1,'typed_map_write')]
        if sum(len(lines[n-1])+len(str(n))+3 for a,b,_ in spans for n in range(a,b+1))>min(500,packet.remaining):
            continue
        for first,last,role in spans:
            packet.add(path,first,last,role=role,expected_hash=digest,
                       metadata={'navigation_only':True,'identity_unverified':True})


def add_module_witnesses(packet, path, target, runtime, deadline):
    """Show relevant state and the module entry point for an unfinished helper."""
    root = _module(packet, path, runtime, deadline)
    if not root or packet.remaining < 450:
        return
    _typed_maps(packet,path,target,root,deadline)
    functions, exports = {}, []
    for stmt in root.named_children:
        if time.monotonic() >= deadline:
            return
        decl = stmt
        if stmt.type == 'export_statement':
            decl = stmt.child_by_field_name('declaration')
            if any(c.type == 'default' for c in stmt.children):
                value = decl.child_by_field_name('name') if decl else stmt.child_by_field_name('value')
                if value and value.type == 'identifier':
                    exports.append((value.text, stmt))
        elif stmt.type == 'expression_statement' and stmt.named_child_count == 1:
            expr = stmt.named_children[0]
            if expr.type == 'assignment_expression' and expr.child_by_field_name('left').text == b'module.exports':
                value = expr.child_by_field_name('right')
                exports.append((value.text if value.type == 'identifier' else None, stmt))
        if decl and decl.type == 'function_declaration':
            functions.setdefault(decl.child_by_field_name('name').text, []).append(decl)
    if len(exports) != 1:
        return
    name, stmt = exports[0]
    if not name or len(functions.get(name, ())) != 1 or name == target['name'].encode():
        return
    fn = functions[name][0]
    body = fn.child_by_field_name('body')
    if not body:
        return
    start, last = fn.start_point.row+1, body.start_point.row+1
    inline = stmt.start_byte <= fn.start_byte and fn.end_byte <= stmt.end_byte
    ranges = [(stmt.start_point.row+1 if inline else start, last, 'module_entry_signature')]
    if not inline:
        ranges.append((stmt.start_point.row+1,stmt.end_point.row+1,'module_export'))
    digest, lines = packet.files[path]
    if sum(len(lines[i-1])+len(str(i))+3 for a,b,_ in ranges for i in range(a,b+1)) > min(700,packet.remaining):
        return
    for first, end, role in ranges:
        packet.add(path, first, end, role=role, expected_hash=digest,
                   metadata={'navigation_only':True,'identity_unverified':True})


def source_directory_function(engine, name):
    """Look for one syntax candidate under conventional implementation roots."""
    from myagent.errors import PolicyError
    from .code_context import SourcePacket
    from .source_symbols import _paths, _scope, _screen_entries

    workspace = engine.workspace
    deadline = time.monotonic()+1.5
    roots = []
    for directory in ('lib','src'):
        try:
            # require_readable treats a missing path as a policy violation.
            (workspace.root / directory).lstat()
            _, root = _scope(workspace, directory)
            if root.is_dir():
                roots.append(root)
        except FileNotFoundError:
            continue
        except (OSError, PolicyError, ValueError):
            return None
    if not roots:
        return None
    scan = dict(entries_seen=0, files_read=0, decoded_utf8_bytes=0, unreadable_entries=0, stopped_reason=None)
    entries = ((path,size) for root in roots for path,size in _paths(workspace,root,deadline,scan)
               if path.endswith(tuple(_EXTENSIONS)) and size <= 256000)
    found = None
    for path, size in _screen_entries(workspace,entries,name.casefold(),deadline,scan,2048,byte_limit=16000000):
        packet = SourcePacket(workspace,max_chars=0)
        try:
            digest, _ = packet.read(path)
        except (OSError, PolicyError, ValueError):
            return None
        scan['files_read'] += 1
        scan['decoded_utf8_bytes'] += size
        tree = _module(packet,path,engine.index.tree_sitter,deadline)
        if tree is None:
            return None
        for stmt in tree.named_children:
            decl = stmt.child_by_field_name('declaration') if stmt.type=='export_statement' else stmt
            if not decl or decl.type!='function_declaration' or decl.child_by_field_name('name').text!=name.encode():
                continue
            if found or decl != stmt:
                return None
            found = dict(file_path=path,file_hash=digest,start_line=decl.start_point.row+1,
                         end_line=decl.end_point.row+1,source_directory_scan=True)
    if not scan['unreadable_entries'] and not scan['stopped_reason'] and time.monotonic()<deadline:
        return found


def _binding_scope(node):
    parent = node.parent
    while parent and parent.type in {'assignment_pattern', 'object_assignment_pattern', 'pair_pattern',
                                    'object_pattern', 'array_pattern', 'rest_pattern', 'parenthesized_expression'}:
        node, parent = parent, parent.parent
    if not parent:
        return None
    if parent.type in {'assignment_expression','augmented_assignment_expression','for_in_statement'}:
        if parent.child_by_field_name('left') == node:
            return 'global'
    if parent.type in {'update_expression','import_specifier','import_clause','namespace_import'}:
        return 'global'
    if (parent.type in {'formal_parameters','required_parameter','optional_parameter'}
            or parent.child_by_field_name('parameter') == node):
        return 'local'
    if parent.child_by_field_name('name') == node:
        return 'outer' if parent.type in {'function_declaration','generator_function_declaration'} else 'local'


def _imported_sites(packet, path, wanted, runtime, deadline):
    from hashlib import sha256
    from pathlib import PurePosixPath
    from .nearby_calls import _function_export, _nearby_files, javascript_import_sites
    export = _function_export(packet,path,wanted,runtime)
    if not export:
        return
    default = export == 'default'
    for file, content in _nearby_files(packet,PurePosixPath(path),_EXTENSIONS,wanted,default,deadline):
        digest = None
        for call, declaration in javascript_import_sites(packet,path,file,content,wanted,default,runtime,deadline):
            args = call.child_by_field_name('arguments')
            if not args or args.type != 'arguments':
                continue
            if not digest:
                digest = sha256(content).hexdigest()
                packet.read(str(file), digest)
            node, parents = call.parent, []
            while node:
                if node.type in CALLABLES:
                    parents.append(node)
                node = node.parent
            imported = (declaration.start_point.row+1, declaration.end_point.row+1)
            yield str(file),call,tuple(reversed(parents)),imported


def grouped_inbound(packet, rows, name, parameter, runtime, deadline, groups):
    """Separate homonyms by declaration file. Never bind across the groups."""
    from itertools import islice
    sites = []
    for row in rows:
        file = row['file_path']
        packet.read(file,row['file_hash'])
        match = local_inbound(packet,file,name,parameter,runtime,deadline,row,same_file=True)
        if not match:
            return None
        first,last,calls = match
        selected = list(islice(calls,513-len(sites)))
        if not selected or len(sites)+len(selected)>512:
            return None
        groups[file] = (first,last,len(selected))
        sites.extend(selected)
    return (*groups[rows[0]['file_path']][:2],sites)


def local_inbound(packet, path, name, parameter, runtime, deadline, candidate=None, *, same_file=False):
    """Direct uses of a module function. Exclude scopes containing conflicting bindings."""
    from .javascript_parameters import parameters, _items
    root = _module(packet, path, runtime, deadline)
    if root is None:
        return None
    wanted = name.encode('utf8')
    targets = []
    for stmt in root.named_children:
        decl = stmt.child_by_field_name('declaration') if stmt.type=='export_statement' else stmt
        if decl and decl.type=='function_declaration' and decl.child_by_field_name('name').text==wanted:
            targets.append((stmt,decl))
        # A function directly inside another function body is visible throughout
        # that body, including uses before its declaration, but not outside it.
        if candidate and decl and decl.type=='function_declaration':
            body = decl.child_by_field_name('body')
            for child in body.named_children:
                if child.type=='function_declaration' and child.child_by_field_name('name').text==wanted:
                    targets.append((child,child))
    if len(targets) != 1:
        return None
    statement, fn = targets[0]
    first = statement.start_point.row+1
    if candidate and (candidate['start_line'],candidate['end_line']) != (first,fn.end_point.row+1):
        return None
    enclosing = ()
    if statement.parent.type=='statement_block':
        root = statement.parent
        enclosing = (root.parent,)
    if parameter and parameter!='*':
        formal = parameters(fn).get(parameter)
        if not formal:
            return None
        slot = formal[1]['position']
    pending, calls, hidden = [(root, enclosing)], [], set()
    for _ in range(20000):
        if not pending:
            break
        node, owners = pending.pop()
        if time.monotonic() >= deadline or node.type == 'with_statement':
            return None
        if node.type in CALLABLES:
            owners += (node,)
        if node.type in {'identifier','shorthand_property_identifier_pattern','type_identifier'}:
            if b'\\' in node.text or node.text == b'eval':
                return None
            if node.text == wanted and node != fn.child_by_field_name('name'):
                scope = _binding_scope(node)
                if scope:
                    chain = owners[:-1] if scope == 'outer' else owners
                    if scope == 'global' or not chain:
                        return None
                    hidden.add(chain[-1].start_byte)
        if node.type == 'call_expression':
            callee = node.child_by_field_name('function')
            args = node.child_by_field_name('arguments')
            if callee and callee.type == 'identifier' and callee.text == wanted and args and args.type == 'arguments':
                calls.append((node,owners))
        pending.extend((c,owners) for c in reversed(node.named_children))
    if pending:
        return None

    def candidates():
        for call, owners in calls:
            if not any(o.start_byte in hidden for o in owners):
                yield path,call,owners,None
        if statement != fn and not same_file:
            yield from _imported_sites(packet,path,wanted,runtime,deadline)

    def sites():
        for file,call,owners,imported in candidates():
            owner, nested = None, False
            for parent in reversed(owners):
                label = parent.child_by_field_name('name')
                if not label and parent.parent.type == 'variable_declarator':
                    label = parent.parent.child_by_field_name('name')
                if label and label.type in ('identifier','property_identifier'):
                    owner = label
                    break
                nested = True
            detail = '（位于内嵌函数中）' if nested and owner else ''
            if parameter=='*':
                from .parameter_flow import explicit_arguments
                text = call.text.decode('utf8')
                if '\n' in text:
                    args = call.child_by_field_name('arguments')
                    # Join only between argument nodes. Preserve quoted strings and nested calls.
                    parts = [a.text.decode('utf8') for a in _items(args)]
                    if all(part.isprintable() for part in parts):
                        prefix = call.text[:args.start_byte-call.start_byte].decode('utf8')
                        text = prefix+'('+', '.join(parts)+')'
                detail += explicit_arguments(text)
            elif parameter:
                args = _items(call.child_by_field_name('arguments'))
                if len(args)<slot or any(n.type=='spread_element' for n in args[:slot]):
                    detail += '，此处无法确定该形参的显式实参'
                else:
                    expr = args[slot-1].text.decode('utf8')
                    detail += f'，第 {slot} 个位置实参'
                    if len(expr)>160 or not expr.isprintable() or any(s in expr for s in ('`','[S','](')):
                        detail += '见引用源码'
                    else:
                        detail += f'的表达式为 `{expr}`'
            spelling = call.child_by_field_name('function').text.decode('utf8')
            label = owner.text.decode('utf8') if owner else None
            header = owner or (owners[-1] if owners else None)
            yield (file,call.start_point.row+1,call.end_point.row+1,label,
                   header.start_point.row+1 if header else 0,spelling,detail,imported)
    if calls or (statement!=fn and parameter=='*'):
        return first, fn.child_by_field_name('body').start_point.row+1, sites()


def javascript_same_file_callers(source: str, path: str, target: dict, *, runtime, deadline: float):
    """Return bounded direct callers of a JS/TS target in the same file."""
    from pathlib import PurePosixPath

    if PurePosixPath(path).suffix.lower() not in _EXTENSIONS:
        return {'callers': [], 'status': 'disabled'}
    encoded = source.encode('utf-8')
    if (len(encoded) > 256_000 or source.count('\n') > 6_000
            or time.monotonic() >= deadline):
        return {'callers': [], 'status': 'parse_budget'}
    suffix = PurePosixPath(path).suffix.lower()
    language = 'typescript' if suffix in {'.ts', '.tsx', '.mts', '.cts'} else 'javascript'
    if runtime is None or not runtime.can_parse(language):
        return {'callers': [], 'status': 'parser_unavailable'}
    try:
        parser = runtime._package.get_parser('tsx' if suffix == '.tsx' else language)
        root = parser.parse(encoded).root_node
    except Exception:
        return {'callers': [], 'status': 'parser_unavailable'}
    if root.has_error:
        return {'callers': [], 'status': 'syntax_error'}

    def text(node):
        return encoded[node.start_byte:node.end_byte].decode('utf-8') if node is not None else ''

    def callable_name(node):
        if node.type in _DECLARATIONS:
            return text(node.child_by_field_name('name'))
        if node.type == 'variable_declarator':
            return text(node.child_by_field_name('name'))
        return ''

    def callable_body(node):
        if node.type in _DECLARATIONS:
            return node.child_by_field_name('body')
        value = node.child_by_field_name('value')
        return value.child_by_field_name('body') if value is not None else None

    def is_callable(node):
        if node.type in _DECLARATIONS:
            return callable_name(node) and callable_body(node) is not None
        if node.type == 'variable_declarator':
            value = node.child_by_field_name('value')
            return (value is not None and value.type in CALLABLES
                    and callable_name(node) and callable_body(node) is not None)
        return False

    target_name = target.get('name') if target else None
    target_start = int(target.get('start_line', -1)) if target else -1
    target_end = int(target.get('end_line', -1)) if target else -1
    declarations, pending, visited = [], [root], 0
    while pending:
        visited += 1
        if visited > 20_000 or time.monotonic() >= deadline:
            return {'callers': [], 'status': 'time_or_node_budget'}
        node = pending.pop()
        if is_callable(node):
            declarations.append(node)
        pending.extend(reversed(node.named_children))

    callers, wanted = [], target_name
    for declaration in declarations:
        if time.monotonic() >= deadline:
            return {'callers': callers, 'status': 'time_or_node_budget'}
        name = callable_name(declaration)
        body = callable_body(declaration)
        if not name or body is None:
            continue
        # Match the selected declaration by its indexed source span. A helper
        # and a public caller can share a spelling, so do not skip by name.
        if (declaration.start_point.row + 1 == target_start
                and declaration.end_point.row + 1 == target_end):
            continue
        stack, found, local_visited = [body], False, 0
        while stack:
            local_visited += 1
            if local_visited > 10_000 or time.monotonic() >= deadline:
                return {'callers': callers, 'status': 'time_or_node_budget'}
            node = stack.pop()
            if node.type == 'call_expression':
                function = node.child_by_field_name('function')
                if function is not None and function.type == 'identifier' and text(function) == wanted:
                    found = True
                    break
            stack.extend(reversed(node.named_children))
        if found:
            callers.append({'name': name, 'line': declaration.start_point.row + 1,
                            'end_line': declaration.end_point.row + 1, 'file_path': path,
                            'navigation_only': True, 'identity_unverified': True,
                            'call_spelling': wanted})
            if len(callers) >= 6:
                break
    return {'callers': callers, 'status': 'bounded'}

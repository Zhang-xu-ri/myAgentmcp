"""Bounded JavaScript/TypeScript caller navigation.

Explicit relative imports are navigation, not proof of runtime dispatch.
"""
from __future__ import annotations

import time
from collections import deque
from itertools import chain, islice

from .javascript_callbacks import _outer, _unwrap, async_steps, registration
from .javascript_dispatch import dispatch_calls, method_target
from .javascript_flow import CALLABLES


_EXTENSIONS = {'.js', '.jsx', '.mjs', '.cjs', '.ts', '.tsx', '.mts', '.cts'}
_FUNCTIONS = {'function_declaration', 'generator_function_declaration'}
_FIELDS = {'field_definition', 'public_field_definition'}
_SCOPES = CALLABLES | _FIELDS | {'program', 'statement_block', 'switch_body', 'catch_clause',
                                 'for_in_statement', 'for_statement', 'class_static_block', 'class'}


def _source_tree(source, path, runtime, deadline, trees=None):
    """Reuse the source packet's parse for the current file when available."""
    from pathlib import PurePosixPath
    suffix = PurePosixPath(path).suffix.lower()
    if suffix not in _EXTENSIONS:
        return None, 'disabled'
    raw = source.encode('utf8')
    if len(raw) > 256000 or raw.count(b'\n') > 6000 or time.monotonic() >= deadline:
        return None, 'parse_budget'
    language = 'typescript' if suffix in {'.ts','.tsx','.mts','.cts'} else 'javascript'
    tree = trees.get(path) if trees is not None else None
    if tree is not None:
        # Tree-sitter omits leading whitespace from root.text. Its newlines affect every call position.
        root = tree.root_node
        prefix = raw[:root.start_byte]
        if (prefix.strip() or root.start_point != (prefix.count(b'\n'), len(prefix.rpartition(b'\n')[2]))
                or root.text != raw[root.start_byte:]):
            tree = None
    if tree is None:
        if not runtime or not runtime.can_parse(language):
            return None, 'parser_unavailable'
        try:
            tree = runtime._package.get_parser('tsx' if suffix == '.tsx' else language).parse(raw)
        except (AttributeError, ImportError, ValueError, RuntimeError, OSError):
            return None, 'parser_unavailable'
        if trees is not None:
            trees[path] = tree
    if tree.root_node.has_error:
        return None, 'syntax_error'
    return tree.root_node, 'bounded'


def _module(packet, path, runtime, deadline):
    if not runtime:
        return None
    return _source_tree(packet.texts[path], path, runtime, deadline, packet.js_binding_trees)[0]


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


def _function_scope(scopes, call=None):
    for scope in reversed(scopes):
        if scope.type in CALLABLES or scope.type in ('program', 'class_static_block'):
            return scope
        if call is not None and scope.type in _FIELDS:
            # Instance values run at construction. Static values and computed keys run at class definition.
            value = scope.child_by_field_name('value')
            if value and call.start_byte >= value.start_byte and not any(c.type == 'static' for c in scope.children):
                return scope


def _var_scope(scopes):
    # A var reaches across blocks in the body, but not into parameter defaults.
    owner = _function_scope(scopes)
    return owner.child_by_field_name('body') or owner


def _binding_scope(ref, scopes):
    """Classify a matching identifier. Ignore property keys and default-value expressions."""
    node, parent = ref, ref.parent
    while parent.type in {'assignment_pattern', 'object_assignment_pattern', 'pair_pattern',
                          'object_pattern', 'array_pattern', 'rest_pattern', 'parenthesized_expression'}:
        if parent.type in ('assignment_pattern', 'object_assignment_pattern') and parent.child_by_field_name('left') != node:
            return None
        if parent.type == 'pair_pattern' and parent.child_by_field_name('value') != node:
            return None
        node, parent = parent, parent.parent
    kind = parent.type
    if kind in ('assignment_expression', 'augmented_assignment_expression', 'for_in_statement'):
        if parent.child_by_field_name('left') == node:
            keyword = parent.child_by_field_name('kind')
            if keyword:
                return _var_scope(scopes) if keyword.type == 'var' else scopes[-1]
            return 'write'
    elif kind == 'update_expression':
        return 'write'
    elif kind in ('import_specifier', 'import_clause', 'namespace_import'):
        # In "import {uploadFile as remote}" only remote is a local binding.
        alias = parent.child_by_field_name('alias')
        if alias and alias != node:
            return None
        return scopes[0]
    elif kind in ('required_parameter', 'optional_parameter'):
        if parent.child_by_field_name('pattern') == node and parent.parent.parent.type in CALLABLES:
            return parent.parent.parent
    elif kind == 'formal_parameters':
        if parent.parent.type in CALLABLES:
            return parent.parent
    elif parent.child_by_field_name('parameter') == node:
        return scopes[-1]
    elif parent.child_by_field_name('name') == node:
        if kind in _FUNCTIONS:
            return scopes[-2]
        if kind == 'variable_declarator' and parent.parent.type == 'variable_declaration':
            return _var_scope(scopes)
        if kind in ('variable_declarator', 'function_expression', 'generator_function',
                    'class', 'class_declaration', 'enum_declaration'):
            return scopes[-1]


def _declared_function(decl):
    if decl.type in _FUNCTIONS:
        return decl
    if decl.type == 'variable_declarator':
        fn = decl.child_by_field_name('value')
        if fn and fn.type in CALLABLES:
            return fn


def _target(ref, scope, candidate, exact=None):
    decl = ref.parent
    if ref == exact and decl.type in ('import_specifier', 'import_clause'):
        return decl, ref
    fn = _declared_function(decl)
    if not fn:
        return
    statement = decl if fn == decl else decl.parent
    if statement.parent.type == 'export_statement':
        statement = statement.parent
    if exact is not None:
        return (statement, fn) if fn == exact else None
    if candidate and candidate.get('kind') == 'method':
        return
    if candidate and candidate.get('start_line'):
        start, end = candidate.get('start_line'), candidate.get('end_line')
        if not any(n.start_point.row+1 == start and (not end or n.end_point.row+1 == end)
                   for n in (statement, decl, fn)):
            return
        column = candidate.get('start_column')
        if column is not None and not any(n.start_point.column == column for n in (statement, decl, fn, ref)):
            return
    elif scope.type != 'program':
        return
    return statement, fn


class _References(dict):
    """Per-file declarations shared by argument tracing and indirect calls."""

    def __init__(self):
        super().__init__()
        self._bindings = {}
        self.methods = {}
        self.calls = {}
        self.suspensions = {}
        self.dispatch_limited = False

    def bindings(self, name, deadline):
        """Resolve a spelling once against the scopes recorded in the original scan."""
        if name not in self._bindings:
            refs = self.get(name, ())
            declarations, uses, writes = {}, {}, set()
            for node, scopes in refs:
                if time.monotonic() >= deadline:
                    raise TimeoutError
                scope = _binding_scope(node, scopes)
                if scope == 'write':
                    writes.add(node)
                elif scope is not None:
                    declarations[scope] = node if scope not in declarations else None
            groups = {}
            for node, scopes in refs:
                if time.monotonic() >= deadline:
                    raise TimeoutError
                scope = next((s for s in reversed(scopes) if s in declarations), None)
                decl = declarations.get(scope)
                if decl is not None and node != decl:
                    owner = _function_scope(scopes)
                    # Call sites use None for module scope, including module-level guards.
                    if owner and owner.type == 'program':
                        owner = None
                    groups.setdefault(decl, []).append((node, owner, node in writes))
                    uses[node] = decl
            self._bindings[name] = uses, groups
        return self._bindings[name]


def _scan_references(root, deadline, *, wanted=None, outgoing=False):
    """One bounded walk. Omit wanted to reuse the same scan for several names."""
    pending, references = [(root, ())], _References()
    uncertain = False
    for _ in range(20000):
        if not pending:
            break
        if time.monotonic() >= deadline:
            return None
        node, scopes = pending.pop()
        kind = node.type
        if kind in _SCOPES:
            scopes += (node,)
        if kind == 'await_expression':
            # The awaited expression itself is evaluated before control is yielded.
            owner = _function_scope(scopes, node)
            references.suspensions[owner] = min(node.end_byte, references.suspensions.get(owner, node.end_byte))
        if outgoing and kind == 'call_expression':
            args = node.child_by_field_name('arguments')
            if args and args.type == 'arguments':
                references.calls.setdefault(_function_scope(scopes, node), []).append(node)
        if kind == 'with_statement':
            uncertain = True
        if kind in ('method_definition', 'pair') and node.parent.type == 'object':
            key = node.child_by_field_name('name' if kind == 'method_definition' else 'key')
            method = node if kind == 'method_definition' else _unwrap(node.child_by_field_name('value'))
            if (key and key.type in ('property_identifier', 'string')
                    and method and method.type in CALLABLES | {'identifier'}):
                spelling = key.text[1:-1] if key.type == 'string' else key.text
                references.methods.setdefault(spelling, []).append(method)
        if kind in ('identifier', 'shorthand_property_identifier_pattern', 'shorthand_property_identifier',
                    'type_identifier'):
            name = node.text
            if name == b'eval' or b'\\' in name:
                uncertain = True
            if wanted is None or name == wanted:
                references.setdefault(name, []).append((node, scopes))
            continue
        pending.extend((child, scopes) for child in reversed(node.named_children))
    if not pending:
        return references, uncertain


def _direct_calls(scan, wanted, candidate, deadline, *, exact=None, callbacks=None):
    """Resolve after collecting bindings, including declarations after calls."""
    if scan is None:
        return None, 'time_or_node_budget'
    references, uncertain = scan
    bindings, targets, calls, writes, arguments = {}, [], [], [], []
    for node, scopes in references.get(wanted, ()):
        if time.monotonic() >= deadline:
            return None, 'time_or_node_budget'
        parent = node.parent
        if parent.type == 'call_expression' and parent.child_by_field_name('function') == node:
            args = parent.child_by_field_name('arguments')
            if args and args.type == 'arguments':
                calls.append((parent, scopes))
            continue
        if callbacks is not None and node.type == 'identifier' and parent.type in (
            'arguments', 'parenthesized_expression', 'as_expression', 'satisfies_expression', 'non_null_expression'
        ):
            arguments.append((node, scopes))
        scope = _binding_scope(node, scopes)
        if scope == 'write':
            writes.append(scopes)
        elif scope is not None:
            bindings[scope] = node if scope not in bindings else None
            target = _target(node, scope, candidate, exact)
            if target:
                targets.append((scope, node, *target))
    if len(targets) != 1:
        return None, 'ambiguous_target' if targets else 'target_not_found'
    scope, ref, statement, fn = targets[0]

    def resolves_here(scopes):
        return next((s for s in reversed(scopes) if s in bindings), None) == scope

    uncertain |= bindings[scope] != ref or any(resolves_here(chain) for chain in writes)
    resolved = []
    for call, chain in calls:
        if time.monotonic() >= deadline:
            return None, 'time_or_node_budget'
        if resolves_here(chain):
            owner = _function_scope(chain, call)
            resolved.append((call, owner if owner.type != 'program' else None))
    receivers = {}
    for node, scopes in arguments:
        if time.monotonic() >= deadline:
            return None, 'time_or_node_budget'
        if resolves_here(scopes) and (edge := registration(node, scan, deadline, scopes, receivers)):
            callbacks.append(edge)
    return (statement, fn, resolved), 'candidate' if uncertain else 'lexical'


def _chain_calls(scan, wanted, candidate, deadline, *, exact=None, imported=None, target_only=False):
    """Resolve registrations against the same binding, separately from actual calls."""
    callbacks = []
    # A standalone qualified query can lack the declaration metadata supplied by code_context.
    direct = None
    if (scan and candidate and not exact and not candidate.get('kind') and
            (candidate.get('object_name') or '.' in (candidate.get('qualified_name') or ''))):
        direct = method_target(scan[0], wanted, candidate, exact)
        if not direct and (candidate.get('object_name') or wanted in scan[0].methods):
            return None, 'target_not_found'
    if direct:
        status = 'candidate' if scan[1] else 'lexical'
    else:
        # An imported receiver is not its method. Only follow an alias of that method.
        direct, status = _direct_calls(scan, wanted, candidate, deadline, exact=exact,
                                       callbacks=None if target_only or imported else callbacks)
    if not direct and status == 'target_not_found':
        direct = method_target(scan[0], wanted, candidate, exact)
        if direct:
            status = 'candidate' if scan[1] else 'lexical'
    if not direct:
        return None, status
    statement, fn, calls = direct
    # Resolve the body of {upload: send}, but only follow callers of this property.
    seed = statement if statement.type == 'pair' else fn
    if statement.type == 'pair' and fn.type == 'identifier':
        try:
            uses, groups = scan[0].bindings(fn.text, deadline)
        except TimeoutError:
            return None, 'time_or_node_budget'
        decl = uses.get(fn)
        if not decl or any(write for _, _, write in groups[decl]):
            return None, 'target_not_found'
        body = _declared_function(decl.parent)
        if not body:
            return None, 'target_not_found'
        direct = statement, body, calls
    if target_only:
        return direct, status
    alias_args = []
    try:
        calls, exports = dispatch_calls(scan[0], seed, deadline, imported=imported, callback_refs=alias_args)
    except TimeoutError:
        scan[0].dispatch_limited = True
        calls, exports = [], []
    if alias_args:
        receivers = {}
        for node in alias_args:
            if time.monotonic() >= deadline:
                scan[0].dispatch_limited = True
                break
            if edge := registration(node, scan, deadline, bindings=receivers):
                callbacks.append(edge)
        # Keep the two slots of then(success, failure) distinct and in source order.
        callbacks.sort(key=lambda edge: (edge[0].start_byte, edge[2]['position']))
    return (*direct, callbacks, calls, exports), status


def _caller_label(owner):
    if owner is None or owner.type not in CALLABLES:
        return None
    parent = owner.parent
    if parent.type == 'variable_declarator':
        name = parent.child_by_field_name('name')
    elif parent.type in _FIELDS and parent.child_by_field_name('value') == owner:
        # JavaScript names the field "property", TypeScript uses "name".
        name = parent.child_by_field_name('property') or parent.child_by_field_name('name')
    elif _outer(owner).parent.type == 'pair':
        name = _outer(owner).parent.child_by_field_name('key')
    else:
        name = owner.child_by_field_name('name')
    if name and name.type in ('identifier', 'property_identifier'):
        return name


def _class_boundary(owner):
    if owner is not None and owner.type not in CALLABLES:
        return 'instance_field' if owner.type in _FIELDS else 'class_static_block'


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
    """Use only statically resolved sites for argument evidence."""
    from .javascript_parameters import parameters, _items
    root = _module(packet, path, runtime, deadline)
    if root is None:
        return None
    wanted = name.encode('utf8')
    scan = _scan_references(root, deadline, wanted=wanted)
    direct, resolution = _direct_calls(scan, wanted, candidate, deadline)
    if resolution != 'lexical':
        return None
    statement, fn, calls = direct
    first = statement.start_point.row+1
    if parameter and parameter!='*':
        single = fn.child_by_field_name('parameter')
        if single and single.type == 'identifier' and single.text == parameter.encode('utf8'):
            slot = 1
        else:
            formal = parameters(fn).get(parameter)
            if not formal:
                return None
            slot = formal[1]['position']
    exported = statement.type == 'export_statement' and fn.type in _FUNCTIONS and not same_file

    def candidates():
        for call, owner in calls:
            yield path, call, owner, None
        if exported:
            for file, call, owners, imported in _imported_sites(packet, path, wanted, runtime, deadline):
                yield file, call, owners[-1] if owners else None, imported

    def sites():
        for file, call, parent, imported in candidates():
            owner = _caller_label(parent)
            detail = ''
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
            if boundary := _class_boundary(parent):
                label = f'<{boundary}>'
            header = owner or parent
            yield (file,call.start_point.row+1,call.end_point.row+1,label,
                   header.start_point.row+1 if header else 0,spelling,detail,imported)
    if calls or (exported and parameter=='*'):
        return first, fn.child_by_field_name('body').start_point.row+1, sites()


def _chain_caller(owner):
    """Only a declaration or a variable binding can be followed by its bare name."""
    if owner is None:
        return '<module>', 'module_scope'
    if boundary := _class_boundary(owner):
        return f'<{boundary}>', boundary
    label = _caller_label(owner)
    if not label:
        return '<anonymous>', 'anonymous_callback'
    name = label.text.decode('utf8')
    if owner.type in _FUNCTIONS or owner.parent.type == 'variable_declarator':
        return name, None
    if owner.type == 'method_definition' or _outer(owner).parent.type == 'pair' or owner.parent.type in _FIELDS:
        return name, 'member'
    return name, 'unbound_function'


def _anonymous_default(owner):
    """A directly exported function has an importable identity even without a local name."""
    value = owner
    while value.parent.type == 'parenthesized_expression':
        value = value.parent
    stmt = value.parent
    if (stmt.type == 'export_statement' and stmt.parent.type == 'program'
            and stmt.child_by_field_name('value') == value and any(c.type == 'default' for c in stmt.children)):
        return stmt


def _caller_chains(scan, path, name, target, cache, deadline, max_depth, max_paths, traces, *, imports=None):
    """Share exact lookups across paths, but detect cycles only on the active path."""
    from .javascript_arguments import _Flow

    flow = _Flow(imports.scans if imports else {path: scan}, deadline)
    paths, callback_paths, pending, imported = [], [], deque(), {}
    reasons = imports.reasons if imports else set()
    remaining = 256

    def visit(file, fn, ancestors, names, sites, steps, stop=None):
        nonlocal remaining
        remaining -= 1
        if remaining < 0:
            reasons.add('visit_limit')
            return False
        if time.monotonic() >= deadline:
            reasons.add('time_budget')
            if not sites:
                return False
            # An edge may have been resolved before another import exhausted the budget.
            stop = stop or 'time_budget'
        key = (file, fn)
        refs = imports.scans[file] if imports else scan
        remote, registrations, binding = (), [], 'lexical'
        if not stop:
            if key not in cache:
                cache[key] = _chain_calls(refs, names[0].encode('utf8'), None, deadline, exact=fn)
            local, binding = cache[key]
            if refs[0].dispatch_limited:
                reasons.add('dispatch_budget')
            if imports and local:
                if key not in imported:
                    calls, handlers = [], []
                    edges = imports.callers(file, local[0], names[0].encode('utf8'), objects=local[5])
                    for edge in edges:
                        # Dynamic keys may only become known after following the caller.
                        # Bound candidates by work left, and count paths after flow.enrich.
                        if len(calls) + len(handlers) >= remaining:
                            reasons.add('visit_limit')
                            break
                        if time.monotonic() >= deadline:
                            reasons.add('time_budget')
                            break
                        bucket = handlers if 'callback' in edge[-1] else calls
                        bucket.append(edge)
                    imported[key] = calls, handlers
                remote, handlers = imported[key]
                registrations.extend(handlers)
            if local:
                registrations.extend((file, call, owner, binding, {'callback': info})
                                     for call, owner, info in local[3][:remaining+1])
            if not local:
                stop = binding
            elif not local[2] and not remote and not local[4]:
                stop = 'no_caller_found' if imports else 'no_local_caller'
                if _chain_caller(fn)[1] == 'member':
                    stop = 'member'
            elif len(sites) >= max_depth:
                stop = 'depth_limit'
        elif stop in ('anonymous_callback', 'unbound_function'):
            inline = registration(fn, refs, deadline)
            if inline:
                call, owner, info = inline
                registrations.append((file, call, owner, binding, {'callback': info}))

        # Trace registration edges after direct calls so they cannot displace ordinary paths.
        via_callback = any('callback' in s for s in sites)
        if registrations and len(sites) < max_depth:
            pending.append((registrations, file, fn, ancestors, names, sites, steps, binding))
            if stop and (via_callback or not sites):
                return True
        elif registrations:
            reasons.add('depth_limit')
            if via_callback:
                stop = 'depth_limit'
        if stop:
            if stop in ('depth_limit', 'time_or_node_budget'):
                reasons.add(stop)
            if not sites:
                return False
            if imports and not any('import_line' in s for s in sites):
                return stop != 'time_budget'
            output = callback_paths if via_callback else paths
            row = {'functions': names, 'sites': sites, 'stop_reason': stop,
                   'resolution': 'candidate' if via_callback or stop == 'candidate' else 'lexical'}
            dispatch = any('dispatch' in s for s in sites)
            # A known different key must not consume one of the limited result slots.
            if dispatch and not flow.enrich(row, steps):
                return True
            if len(output) >= max_paths:
                reasons.add('path_limit')
                return False
            if modes := async_steps(steps, sites):
                row['async_steps'] = modes
            output.append(row)
            if not dispatch:
                traces.append((row, steps))
            return stop not in ('time_or_node_budget', 'time_budget')

        nearby = ((file, call, owner, binding, {}) for call, owner in local[2])
        indirect = ((file, call, owner, binding, {'dispatch': info}) for call, owner, info in local[4])
        return follow(chain(remote, nearby, indirect), file, fn, ancestors, names, sites, steps, binding)

    def follow(edges, file, fn, ancestors, names, sites, steps, binding):
        ancestors = (*ancestors, (file, fn))
        for source, call, owner, edge, evidence in edges:
            caller, reason = _chain_caller(owner)
            if reason == 'member' and _outer(owner).parent.type in ('object', 'pair'):
                reason = None
            site = {'line': call.start_point.row+1, 'column': call.start_point.column, **evidence}
            labels = names
            if imports:
                site['file_path'] = source
                if reason == 'anonymous_callback' and (stmt := _anonymous_default(owner)):
                    # Only the export can be referenced. Never look up a bare name in this file.
                    cache[(source, owner)] = ((stmt, owner, (), (), (), ()), 'lexical')
                    caller, reason = '<default>', None
                if names[0] == '<default>' and 'local_name' in evidence:
                    # A wrapper imports the anonymous function; the page imports the object.
                    wrapper = next((item for item in reversed(evidence.get('reexports', ()))
                                    if 'members' in item), evidence)
                    labels = [wrapper['local_name'], *names[1:]]
            if binding == 'candidate' or edge == 'candidate':
                reason = 'candidate'
            elif (source, owner) in ancestors:
                reason = 'cycle'
            step = (source, owner, call, file, fn)
            if not visit(source, owner, ancestors, [caller, *labels], [site, *sites], [step, *steps], reason):
                return False
        return True

    visit(path, target, (), [name], [], [])
    # A registration may itself be inside another callback. Visits share the original budget.
    while pending:
        if not follow(*pending.popleft()):
            break
    if time.monotonic() >= deadline:
        reasons.add('time_budget')
    return {'file_path': path, 'paths': paths, 'max_depth': max_depth,
            **({'callback_paths': callback_paths} if callback_paths else {}),
            'truncated': bool(reasons), 'truncated_reasons': sorted(reasons),
            'files_scanned': imports.files_scanned if imports else 1,
            'files_skipped': imports.files_skipped if imports else 0,
            'navigation_only': True, 'identity_unverified': True}


def javascript_same_file_callers(source: str, path: str, target: dict, *, runtime, deadline: float, trees=None,
                                 max_depth=1, max_paths=6, packet=None):
    """Immediate callers and outermost-first paths. A source packet enables separate import paths.

    Columns are zero-based UTF-8 byte offsets.
    """
    return javascript_call_chains(source, path, target, runtime=runtime, deadline=deadline, trees=trees,
                                  max_depth=max_depth, max_paths=max_paths, packet=packet)


def javascript_call_chains(source: str, path: str, target: dict, *, runtime, deadline: float, trees=None,
                           direction='incoming', max_depth=4, max_paths=6, packet=None):
    """Trace a named JS/TS declaration without running it. Supply a SourcePacket for imports.

    Pass target={'name': ...} with start_line/start_column to distinguish declarations.
    Incoming retains the original callers result. Outgoing reports immediate callees,
    chains (same file), cross_file_chains (imports), and unresolved call sites.
    Both returns each result under its direction. Paths always run caller to callee.
    Lines are one-based, columns are zero-based UTF-8 bytes, deadline is monotonic.
    """
    if direction not in ('incoming', 'outgoing', 'both'):
        raise ValueError('direction must be incoming, outgoing or both')
    if trees is None and packet is not None:
        trees = packet.js_binding_trees
    root, status = _source_tree(source, path, runtime, deadline, trees)
    direct = scan = None
    if root:
        status = 'target_not_found'
        if target and target.get('name'):
            scan = _scan_references(root, deadline, outgoing=direction != 'incoming')
            direct, status = _chain_calls(scan, target['name'].encode('utf8'), target, deadline,
                                          target_only=direction == 'outgoing')
    if direction != 'incoming':
        from .javascript_callees import outgoing_chains
        outgoing = outgoing_chains(path, target, root, scan, direct, status, runtime, packet, deadline,
                                   max_depth, max_paths)
        if direction == 'outgoing':
            return outgoing
    incoming = _incoming(path, target, root, scan, direct, status, runtime, packet, deadline, max_depth, max_paths)
    return incoming if direction == 'incoming' else {'incoming': incoming, 'outgoing': outgoing}


def _incoming(path, target, root, scan, direct, resolution, runtime, packet, deadline, max_depth, max_paths):
    trace = max_depth > 1 and max_paths > 0

    def incomplete(reason, callers=()):
        result = {'callers': list(callers), 'status': reason}
        if trace and reason in ('time_or_node_budget', 'parse_budget', 'parser_unavailable', 'syntax_error'):
            result['chains'] = {'file_path': path, 'paths': [], 'max_depth': min(max_depth, 8),
                                'truncated': True, 'truncated_reasons': [reason],
                                'files_scanned': int(bool(root)), 'files_skipped': int(not root),
                                'navigation_only': True, 'identity_unverified': True}
        return result

    if not direct:
        return incomplete(resolution)
    _, fn, calls = direct[:3]
    callers = {}
    sites = [(call, owner, None) for call, owner in calls]
    sites.extend(direct[4])
    for call, owner, dispatch in sites:
        if time.monotonic() >= deadline:
            return incomplete('time_or_node_budget', callers.values())
        if owner is None or owner == fn or owner in callers:
            continue
        label = _caller_label(owner)
        if not label:
            continue
        parent = owner.parent
        declaration = parent if parent.type == 'variable_declarator' or parent.type in _FIELDS else owner
        callers[owner] = {
            'name': label.text.decode('utf8'), 'file_path': path,
            'line': declaration.start_point.row+1, 'end_line': declaration.end_point.row+1,
            'call_line': call.start_point.row+1, 'call_column': call.start_point.column,
            'call_spelling': target['name'], 'basis': 'identifier_scope', 'resolution': resolution,
            'navigation_only': True, 'identity_unverified': True,
        }
        if dispatch:
            spelling = call.child_by_field_name('function').text.decode()[:160]
            certainty = 'candidate' if resolution == 'candidate' else dispatch['resolution']
            callers[owner].update(basis='dispatch', call_spelling=spelling, resolution=certainty,
                                  dispatch=dispatch)
        if len(callers) >= 6:
            break
    result = {'callers': list(callers.values()), 'status': 'bounded'}
    if trace:
        traces, scans = [], {path: scan}
        cache = {(path, fn): (direct, resolution)}
        depth, limit = min(max_depth, 8), min(max_paths, 8)
        if calls or direct[3] or direct[4] or scan[0].dispatch_limited:
            result['chains'] = _caller_chains(scan, path, target['name'], fn, cache, deadline, depth, limit, traces)
        if packet is not None:
            from .javascript_import_callers import ImportCallers
            cutoff = min(deadline, time.monotonic() + 0.25)
            imports = ImportCallers(packet, runtime, cutoff, path, scan)
            cross = _caller_chains(scan, path, target['name'], fn, cache, cutoff, depth, limit, traces, imports=imports)
            scans = imports.scans
            if cross['paths'] or cross.get('callback_paths') or cross['truncated']:
                result['cross_file_chains'] = cross
        if traces:
            from .javascript_arguments import attach_argument_flows
            attach_argument_flows(traces, scans, deadline)
    return result

"""Current-source Go helper navigation; no compiler binding or graph mutation."""
import os
import re
from itertools import islice
import time
from pathlib import PurePosixPath

from myagent.errors import PolicyError

from .go_package import add_go_package_candidates


def _go_root(packet, path, deadline):
    source = packet.texts[path].encode('utf8')
    if len(source) > 256000 or source.count(b'\n') > 6000 or time.monotonic() >= deadline:
        return None, 'parse_budget'
    roots = getattr(packet, '_go_call_roots', None)
    if roots is None:
        roots = packet._go_call_roots = {}
    root = roots.get(path)
    if root is None:
        try:
            from tree_sitter import Language, Parser
            import tree_sitter_go
            root = Parser(Language(tree_sitter_go.language())).parse(source).root_node
        except (ImportError, ValueError, RuntimeError, OSError):
            return None, 'parser_unavailable'
        roots[path] = root
    if root.has_error:
        return None, 'syntax_error'
    return root, 'bounded'


def go_callable_uses(packet, path, target, *, deadline, include_same_file=False):
    """Share bounded literal call/shadowing checks within this source packet."""
    root, status = _go_root(packet, path, deadline)
    if root is None:
        return {'calls':{}, 'status':status}
    selected = [node for node in root.named_children
                if node.type in {'function_declaration', 'method_declaration'}
                and node.start_point.row + 1 == target['start_line']
                and node.end_point.row + 1 == target['end_line']]
    if len(selected) != 1:
        return {'calls':{}, 'status':'target_unresolved'}
    # A same-file declaration is handled by local source context. Conservative
    # shadowing across the selected body avoids mistaking callbacks for helpers.
    shadowed, imports = set(), {}
    for node in root.named_children:
        if time.monotonic() >= deadline:
            return {'calls':{}, 'status':'time_or_node_budget'}
        name = node.child_by_field_name('name')
        if name is not None and not (include_same_file and node.type in {'function_declaration','method_declaration'}):
            shadowed.add(name.text.decode('utf8'))
        if node.type in {'var_declaration', 'const_declaration', 'type_declaration', 'import_declaration'}:
            pending = [node]
            while pending:
                current = pending.pop()
                if current.type == 'import_spec':
                    literal = current.child_by_field_name('path')
                    alias = current.child_by_field_name('name')
                    if literal is not None:
                        module = literal.text[1:-1].decode('utf8')
                        name = alias.text.decode('utf8') if alias else module.rsplit('/', 1)[-1]
                        if name not in {'.', '_'}:
                            imports[name] = None if name in imports else (module, current.start_point.row + 1)
                    continue
                shadowed.update(n.text.decode('utf8') for n in current.children_by_field_name('name'))
                pending.extend(current.named_children)
    calls, qualified = {}, {}
    pending, visited = [selected[0]], 0
    while pending:
        visited += 1
        if visited > 10000 or time.monotonic() >= deadline:
            return {'calls':{}, 'status':'time_or_node_budget'}
        node = pending.pop()
        if node.type in {'parameter_declaration', 'variadic_parameter_declaration', 'var_spec',
                         'const_spec', 'type_parameter_declaration', 'type_spec', 'type_alias'}:
            shadowed.update(n.text.decode('utf8') for n in node.children_by_field_name('name'))
        if node.type in {'short_var_declaration', 'range_clause'}:
            left = node.child_by_field_name('left')
            if left is not None:
                shadowed.update(n.text.decode('utf8') for n in left.named_children if n.type == 'identifier')
                if left.type == 'identifier':
                    shadowed.add(left.text.decode('utf8'))
        if node.type == 'call_expression':
            function = node.child_by_field_name('function')
            if function is not None and function.type == 'identifier':
                calls.setdefault(function.text.decode('utf8'), []).append(node.start_point.row + 1)
            elif function is not None and function.type == 'selector_expression':
                obj = function.child_by_field_name('operand')
                field = function.child_by_field_name('field')
                if obj is not None and obj.type == 'identifier' and field is not None:
                    name, member = obj.text.decode('utf8'), field.text.decode('utf8')
                    if imports.get(name) and member[:1].isupper():
                        qualified.setdefault(name, {}).setdefault(member, []).append(node.start_point.row + 1)
        pending.extend(reversed(node.named_children))
    wanted = {name:lines[:8] for name, lines in calls.items() if name not in shadowed and name not in imports}
    # Bound the number of spellings as well as the directory/file/text scan.
    wanted = dict(list(wanted.items())[:8])
    imported = [(name, *imports[name], sites) for name, sites in qualified.items() if name not in shadowed]
    return {'calls':wanted, 'imports':imported[:2], 'status':'bounded'}


def go_same_file_callers(packet, path, target, *, deadline):
    """Find bounded same-file callers of a Go function spelling.

    This is lexical navigation only: it does not resolve imports, function
    values, methods, or compiler bindings.
    """
    root, status = _go_root(packet,path,deadline)
    if root is None:
        return {'callers': [], 'status': status}
    wanted = target.get('name')
    callers, visited = [], 0
    for declaration in root.named_children:
        if declaration.type not in {'function_declaration', 'method_declaration'}:
            continue
        if (declaration.start_point.row + 1 == target.get('start_line') and
                declaration.end_point.row + 1 == target.get('end_line')):
            continue
        name = declaration.child_by_field_name('name')
        body = declaration.child_by_field_name('body')
        if name is None or body is None:
            continue
        pending, found = [body], False
        while pending:
            visited += 1
            if visited > 10000 or time.monotonic() >= deadline:
                return {'callers': callers, 'status': 'time_or_node_budget'}
            node = pending.pop()
            if node.type == 'call_expression':
                function = node.child_by_field_name('function')
                if function is not None and function.type == 'identifier' and function.text.decode('utf8') == wanted:
                    found = True
                    break
            pending.extend(reversed(node.named_children))
        if found:
            callers.append({'name': name.text.decode('utf8'), 'line': name.start_point.row + 1,
                            'file_path': path, 'navigation_only': True,
                            'identity_unverified': True, 'call_spelling': wanted})
            if len(callers) >= 4:
                break
    return {'callers': callers, 'status': 'bounded'}


def module_function(engine, name):
    """Find a free function in a bounded Go module scan after generic discovery ran out."""
    from .code_context import SourcePacket
    from .source_symbols import _paths, _scope, _screen_entries

    workspace = engine.workspace
    deadline = time.monotonic() + 4
    for directory in ('.', 'src'):
        try:
            _, root = _scope(workspace, directory)
            manifest = (PurePosixPath(directory) / 'go.mod').as_posix()
            if workspace.require_readable(manifest)[1].is_file():
                break
        except (OSError, PolicyError, ValueError):
            continue
    else:
        return None
    scan = dict(entries_seen=0, files_read=0, decoded_utf8_bytes=0, unreadable_entries=0, stopped_reason=None)
    # Cache only navigation misses for the last spelling. Re-enumerate the module
    # for additions and always re-read and parse candidates from current bytes.
    cached_name, misses = getattr(engine, '_go_screen_misses', (None, {}))
    screened = {}
    def entries():
        for path, size, stamp in _paths(workspace, root, deadline, scan, go_module=True):
            if (not path.endswith('.go') or path.endswith('_test.go') or size > 256000
                    or PurePosixPath(path).name.startswith(('.', '_'))):
                continue
            screened[path] = size, stamp
            if cached_name != name or misses.get(path) != (size, stamp):
                yield path, size

    found = None
    wanted = name.encode('utf8')
    for path, size in _screen_entries(workspace, entries(), name.casefold(), deadline, scan, 6400,
                                      byte_limit=64_000_000):
        del screened[path]
        scan['files_read'] += 1
        scan['decoded_utf8_bytes'] += size
        packet = SourcePacket(workspace, max_chars=0)
        try:
            digest, _ = packet.read(path)
        except (OSError, PolicyError, ValueError):
            return None
        tree, _ = _go_root(packet, path, deadline)
        if tree is None:
            return None
        for node in tree.named_children:
            if node.type == 'function_declaration' and node.child_by_field_name('name').text == wanted:
                if found:
                    return None
                found = dict(file_path=path, file_hash=digest, start_line=node.start_point.row+1,
                             end_line=node.end_point.row+1, module_scan=True)
    if not scan['stopped_reason'] and not scan['unreadable_entries'] and time.monotonic() < deadline:
        if found and len(screened) <= 6400:
            engine._go_screen_misses = name, screened
        return found


def _go_files(packet, path, name, deadline):
    """Parse siblings containing the spelling. Keep matching hashes in the source packet."""
    root, _ = _go_root(packet,path,deadline)
    if root is None:
        return
    def package(tree):
        return next((c.text for n in tree.named_children if n.type=='package_clause'
                     for c in n.named_children if c.type=='package_identifier'),None)
    pkg = package(root)
    if not pkg:
        return
    yield path, root
    parent = PurePosixPath(path).parent
    try:
        with os.scandir(packet.workspace.root / parent) as entries:
            siblings = [e.name for e in islice(entries,256) if e.name.endswith('.go')
                        and not e.name.startswith(('.', '_'))
                        and e.name!=PurePosixPath(path).name and e.is_file(follow_symlinks=False)]
    except OSError:
        return
    remaining = 2_000_000
    for leaf in sorted(siblings,key=lambda f:(f.endswith('_test.go'),f))[:64]:
        if time.monotonic()>=deadline or remaining<=0:
            break
        file = str(parent/leaf)
        try:
            canonical, source = packet.workspace.require_readable(file)
            if canonical!=file or source.stat().st_size>min(256000,remaining):
                continue
            already_read = file in packet.files
            packet.read(file)
        except (OSError,PolicyError,ValueError):
            continue
        remaining -= len(packet.texts[file].encode('utf8'))
        if name not in packet.texts[file]:
            if not already_read:
                del packet.files[file], packet.texts[file]
            continue
        tree, _ = _go_root(packet,file,deadline)
        if tree is not None and package(tree)==pkg:
            yield file, tree


def _unshadowed_calls(owner, wanted, deadline):
    """A binding in an enclosing function invalidates its nested sites too."""
    pending, calls, hidden = [(owner, ())], [], set()
    for _ in range(12000):
        if not pending:
            return [(call, bool(scopes)) for call, scopes in calls if hidden.isdisjoint(scopes)]
        if time.monotonic()>=deadline:
            break
        node, scopes = pending.pop()
        if node.type=='func_literal':
            scopes += (node.start_byte,)
        bound = False
        if node.type in {'parameter_declaration','variadic_parameter_declaration','var_spec','const_spec',
                         'type_spec','type_alias','type_parameter_declaration'}:
            bound = any(n.text==wanted for n in node.children_by_field_name('name'))
        elif node.type in {'short_var_declaration','range_clause','receive_statement','type_switch_statement'}:
            left = node.child_by_field_name('left') or node.child_by_field_name('alias')
            bound = left and (left.text==wanted or any(n.text==wanted for n in left.named_children))
        elif node.type=='call_expression':
            func = node.child_by_field_name('function')
            if func and func.type=='identifier' and func.text==wanted:
                calls.append((node, scopes))
        if bound:
            if not scopes:
                return []
            hidden.add(scopes[-1])
        pending.extend((child, scopes) for child in reversed(node.named_children))
    return []


def _import_conflict(tree, wanted):
    pending = [n for n in tree.named_children if n.type == 'import_declaration']
    while pending:
        node = pending.pop()
        if node.type != 'import_spec':
            pending.extend(node.named_children)
            continue
        alias = node.child_by_field_name('name')
        path = node.child_by_field_name('path')
        if (alias.text if alias else path.text[1:-1].split(b'/')[-1]) in (b'.', wanted):
            return True
    return False


def go_inbound(packet, path, name, parameter, deadline, candidate=None, *, methods=None):
    """Syntax evidence for a unique package-level function within the inspected files."""
    from .go_source import _receiver_type
    wanted = name.encode('utf8')
    files = list(_go_files(packet,path,name,deadline))
    definitions = [(file,n) for file,tree in files for n in tree.named_children
                   if n.type=='function_declaration' and n.child_by_field_name('name').text==wanted]
    if len(definitions)!=1 or definitions[0][0]!=path or time.monotonic()>=deadline:
        return None
    fn = definitions[0][1]
    body = fn.child_by_field_name('body')
    first = fn.start_point.row+1
    if not body or (candidate and (first,fn.end_point.row+1)!=(candidate['start_line'],candidate['end_line'])):
        return None
    params = [n for n in fn.child_by_field_name('parameters').named_children if n.type!='comment']
    names = [arg.text.decode('utf8') for p in params for arg in p.children_by_field_name('name')]
    variadic = bool(params and params[-1].type=='variadic_parameter_declaration')
    if parameter and parameter!='*' and (names.count(parameter)!=1 or parameter=='_' or (variadic and names[-1]==parameter)):
        return None
    slot = names.index(parameter) if parameter and parameter!='*' else None
    if methods is not None:
        for file, tree in files:
            for node in tree.named_children:
                if node.type != 'method_declaration' or node.child_by_field_name('name').text != wanted:
                    continue
                receiver, opening = _receiver_type(node), node.child_by_field_name('body')
                if receiver and opening and len(methods) < 3:
                    methods.append((file,node.start_point.row+1,opening.start_point.row+1,receiver))
        if candidate and len(methods) < candidate.get('excluded_methods',0):
            return None

    def sites():
        for file,tree in files:
            if _import_conflict(tree, wanted):
                continue
            for owner in tree.named_children:
                if time.monotonic()>=deadline:
                    return
                if owner.type not in {'function_declaration','method_declaration'} or wanted not in owner.text:
                    continue
                caller = owner.child_by_field_name('name')
                owner_name = caller.text.decode('utf8')
                if receiver := _receiver_type(owner):
                    owner_name = f'{receiver}.{owner_name}'
                for call, nested in _unshadowed_calls(owner,wanted,deadline):
                    detail = '（位于内嵌函数中）' if nested else ''
                    if parameter=='*':
                        from .parameter_flow import explicit_arguments
                        detail += explicit_arguments(call.text.decode('utf8'))
                    elif parameter:
                        args = [a for a in call.child_by_field_name('arguments').named_children if a.type!='comment']
                        if (len(args)<len(names)-int(variadic) or (not variadic and len(args)!=len(names))
                                or any(a.type=='variadic_argument' for a in args)):
                            continue
                        expr = args[slot].text.decode('utf8')
                        detail += f'，第 {slot+1} 个位置实参'
                        if (len(expr)>160 or not expr.isprintable() or '[S' in expr or '](' in expr
                                or '``' in expr):
                            detail += '见引用源码'
                        elif '`' in expr:
                            detail += f'的表达式为 `` {expr} ``'
                        else:
                            detail += f'的表达式为 `{expr}`'
                    yield (file,call.start_point.row+1,call.end_point.row+1,owner_name,
                           owner.start_point.row+1,name,detail,None)
    return first,body.start_point.row+1,sites()


def add_go_completion_callers(packet,path,target,deadline):
    if target.get('receiver_type') or packet.remaining<500:
        return
    found = go_inbound(packet,path,target['name'],None,min(deadline,time.monotonic()+0.3),target)
    if not found:
        return
    seen = set()
    for file,start,end,owner,header,_,detail,_ in found[2]:
        if (file,header) in seen or file.endswith('_test.go') or end-start>5:
            continue
        digest, lines = packet.files[file]
        left = max(header, start-5)
        budget = min(650, packet.remaining)
        while left <= start and sum(len(lines[i-1])+len(str(i))+3 for i in range(left,end+1)) > budget:
            left += 1
        if left > start:
            continue
        ref = packet.add(file,left,end+5,role='go_caller',expected_hash=digest,
                         max_chars=budget,metadata={'identity_unverified':True,'navigation_only':True,
                             'usage':{'caller':owner,'line':start,'nested':bool(detail)}})
        if ref:
            seen.add((file,header))
        if len(seen)>=3 or packet.remaining<500:
            break


def add_go_completion_peer(packet, path, target, *, deadline):
    """Inspect one analogous implementation, never infer calls from a stub."""
    if packet.remaining < 2400 or target.get('receiver_type'):
        return
    deadline = min(deadline, time.monotonic() + 0.15)
    if go_callable_uses(packet, path, target, deadline=deadline)['status'] != 'bounded':
        return
    nodes = packet._go_call_roots[path].named_children
    functions = [n for n in nodes if n.type == 'function_declaration' and n.child_by_field_name('body')]
    current = next((n for n in functions if n.start_point.row + 1 == target['start_line']), None)
    if current is None:
        return
    name = current.child_by_field_name('name').text.decode('utf8')
    prefix = re.match(r'[A-Za-z][a-z]+(?=[A-Z])', name)
    if not prefix:
        return
    parameters = current.child_by_field_name('parameters').text
    peers = []
    for node in functions:
        if time.monotonic() >= deadline:
            return
        other = node.child_by_field_name('name').text.decode('utf8')
        if (other != name and other.startswith(prefix[0]) and other[len(prefix[0]):][:1].isupper()
                and node.child_by_field_name('parameters').text == parameters
                and node.child_by_field_name('body').text != current.child_by_field_name('body').text):
            peers.append((node, other))
    if len(peers) != 1:
        return
    node, other = peers[0]
    first, last = node.start_point.row + 1, node.end_point.row + 1
    ref = packet.add(path, first, last, role='completion_peer', max_chars=1000,
        metadata={'symbol':other, 'navigation_only':True, 'identity_unverified':True,
                  'interpretation':'Same name prefix and parameters. Calls belong to this example, not the stub.'})
    if not ref or not any(s['claim_id'] == ref and s['end_line'] >= last for s in packet.snippets):
        return
    add_go_call_context(packet, path, {'name':other, 'start_line':first, 'end_line':last},
                        deadline=deadline, limit=1)


def _module_imports(packet, path, imports, deadline):
    if not imports:
        return
    for parent in PurePosixPath(path).parents:
        if time.monotonic() >= deadline:
            return
        manifest = (parent / 'go.mod').as_posix()
        try:
            if not (packet.workspace.root / manifest).is_file():
                continue
            _, lines = packet.read(manifest)
        except (OSError, ValueError, PolicyError):
            return
        modules = [(n, m[1]) for n, line in enumerate(lines[:128], 1)
                   if (m := re.fullmatch(r'\s*module\s+([\w./~-]+)\s*(?://.*)?', line))]
        if len(modules) != 1:
            return
        line, module = modules[0]
        prefix = '' if module == 'std' else module + '/'
        for alias, imported, location, calls in imports:
            if not imported.startswith(prefix):
                continue
            parts = imported[len(prefix):].split('/')
            if not all(re.fullmatch(r'[\w~-][\w.~-]*', part) for part in parts):
                continue
            directory = parent.joinpath(*parts)
            try:
                normalized, _ = packet.workspace.require_readable(directory.as_posix())
                if normalized != directory.as_posix() or any(
                        (packet.workspace.root / parent.joinpath(*parts[:i]) / 'go.mod').exists()
                        for i in range(1, len(parts)+1)):
                    continue
            except (OSError, PolicyError):
                continue
            yield (directory, alias, location), calls, manifest, line
        return


def _local_imports(packet, path, helpers, deadline):
    direct = [h for h in helpers if h['match_basis'] == 'call_spelling_in_lexical_body'
              and h['body_complete'] and h['kind'] == 'function']
    for helper in direct[:2]:
        row = next(s for s in packet.snippets if s['claim_id'] == helper['snippet_id'])
        if row['line'] != helper['line'] or time.monotonic() >= deadline:
            continue
        uses = go_callable_uses(packet, path, {'start_line':row['line'], 'end_line':row['end_line']},
                                deadline=deadline)
        yield from uses.get('imports', ())


def _local_delegate(packet, helper, deadline):
    """Inspect direct calls inside a shown cross-file helper; never expand the result again."""
    path = helper['file_path']
    uses = go_callable_uses(packet, path, {'start_line':helper['line'], 'end_line':helper['end_line']},
                            deadline=deadline, include_same_file=True)
    if not uses['calls']:
        return
    root = packet._go_call_roots[path]
    for node in root.named_children:
        if time.monotonic() >= deadline:
            break
        if node.type != 'function_declaration':
            continue
        name = node.child_by_field_name('name').text.decode('utf8')
        if name not in uses['calls'] or not node.child_by_field_name('body'):
            continue
        start, end = node.start_point.row + 1, node.end_point.row + 1
        if start == helper['line'] or any(s['file_path']==path and s['line']<=start<=end<=s['end_line']
                                         for s in packet.snippets):
            continue
        digest = packet.files[path][0]
        ref = packet.add(path, start, end, role='local_delegate_candidate', max_chars=2800,
            metadata={'symbol':name, 'navigation_only':True, 'identity_unverified':True,
                      'body_extent_verified':True, 'usage':{'file_path':path, 'line':uses['calls'][name][0],
                      'call_spelling':name, 'via':helper['symbol']}})
        if ref:
            row = packet.snippets[-1]
            if row['range_truncated']:
                row['next'] = {'path':path, 'line':start, 'mode':'source', 'max_related':0,
                               'expected_source_sha256':digest}
            return {'file_path':path, 'line':start, 'end_line':end, 'symbol':name, 'snippet_id':ref,
                    'kind':node.type, 'body_complete':not row['range_truncated'], 'next':row.get('next'),
                    'call_sites':uses['calls'][name], 'via':helper['symbol']}


def add_go_call_context(packet, path, target, *, deadline, limit, local_helpers=()):
    result = {'candidates':[], 'exhaustive':False, 'status':'disabled',
              'scope':'Bounded same-package function spelling candidates; call identity is unverified.'}
    if not target or not limit:
        return result
    uses = go_callable_uses(packet, path, target, deadline=deadline)
    if uses['status'] != 'bounded':
        return {**result, 'status':uses['status']}
    wanted = uses['calls']
    from .go_receivers import receiver_calls
    methods = receiver_calls(packet, path, target, deadline=deadline)
    imports = {}
    direct_members = set()
    for alias, module, line, calls in uses['imports']:
        imports[alias, module, line] = dict(calls)
        direct_members.update((alias, name) for name in calls)
    if packet.remaining >= 500:
        for alias, module, line, calls in _local_imports(packet, path, local_helpers, deadline):
            group = imports.setdefault((alias, module, line), {})
            for name, sites in calls.items():
                group.setdefault(name, sites)
    if not wanted and not methods and not imports:
        return {**result, 'status':'no_unshadowed_calls'}
    scanned = add_go_package_candidates(packet, path, None, deadline=deadline,
        limit=min(limit, 4), call_sites=wanted, method_calls=methods) or {
            'candidates': [], 'stopped_reason': 'bounded_scan', 'matching_declarations': 0,
            'omitted': 0, 'files_scanned': 0, 'bytes_scanned': 0}
    import_deadline = min(deadline, time.monotonic() + 0.15)
    direct = list(scanned['candidates'])
    missing = {(alias, member) for (alias, _, _), calls in imports.items() for member in calls}
    selected = [(*key, calls) for key, calls in imports.items()][:2]
    for imported, calls, manifest, line in _module_imports(packet, path, selected, import_deadline):
        slots = min(limit, 4) - len(scanned['candidates'])
        if slots <= 0 or packet.remaining < 500 or time.monotonic() >= import_deadline:
            break
        group = add_go_package_candidates(packet, path, None, deadline=import_deadline,
            limit=slots, call_sites=calls, imported=imported)
        for key in ('matching_declarations', 'omitted', 'files_scanned', 'bytes_scanned'):
            scanned[key] += group[key]
        if group['candidates']:
            for candidate in group['candidates']:
                member = (imported[1], candidate['symbol'])
                if candidate['body_complete']:
                    missing.discard(member)
                if member in direct_members:
                    direct.append(candidate)
            for file, n in ((manifest, line), (path, imported[2])):
                packet.add(file, n, n, role='go_import_witness', max_chars=400,
                           metadata={'navigation_only': True, 'identity_unverified': True})
            scanned['candidates'].extend(group['candidates'])
            scanned['scope'] = 'Bounded package and module-local import candidates. Build tags and binding unverified.'
    if missing:
        scanned['unread_imports'] = sorted(f'{alias}.{member}' for alias, member in missing)[:8]
    for helper in direct[:2]:
        if len(scanned['candidates']) >= min(limit, 4) or packet.remaining < 500 or time.monotonic() >= import_deadline:
            break
        if helper['body_complete'] and (delegate := _local_delegate(packet, helper, import_deadline)):
            scanned['candidates'].append(delegate)
            scanned['matching_declarations'] += 1
    # A helper body can copy fields whose shape is defined in its own file.
    # Supply bounded signature/type witnesses with it, rather than requiring
    # another model round merely to discover those same-file declarations.
    from .go_types import add_go_type_context
    for candidate in scanned['candidates'][:2]:
        if time.monotonic() >= deadline or packet.remaining < 240:
            break
        candidate['type_context'] = add_go_type_context(packet, candidate['file_path'],
            {'name':candidate['symbol'], 'start_line':candidate['line'], 'end_line':candidate['end_line']},
            deadline=deadline, limit=min(limit, 4))
    return {**result, **scanned, 'status':scanned['stopped_reason']}

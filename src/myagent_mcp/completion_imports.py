"""Bounded local import evidence around functions with missing body uses."""
import ast
from collections import Counter
from pathlib import PurePosixPath
import posixpath
import re
import time

from myagent.errors import PolicyError


EXTENSIONS = ('.ts', '.tsx', '.js', '.jsx', '.mjs', '.cjs', '.mts', '.cts')


def local_import_paths(packet, path, specifier, *, deadline, emitted=False):
    """Conventional relative source paths; multiple matches remain ambiguous."""
    if not specifier.startswith(('./','../')) or not re.fullmatch(r'[\w./-]+',specifier):
        return []
    base=posixpath.normpath(posixpath.join(str(PurePosixPath(path).parent),specifier))
    if base.startswith('../') or base=='..':
        return []
    suffix = PurePosixPath(base).suffix
    spellings=([base] if suffix in EXTENSIONS else
               [base+ext for ext in EXTENSIONS]+[base+'/index'+ext for ext in EXTENSIONS])
    if emitted:
        # Include declarations in collision checks even for value imports.
        alternatives = {'.js': ('.ts', '.tsx', '.d.ts'), '.mjs': ('.mts', '.d.mts'),
                        '.cjs': ('.cts', '.d.cts')}
        spellings.extend(base[:-len(suffix)] + ext for ext in alternatives.get(suffix, ()))
    candidates=[]
    for spelling in spellings:
        if time.monotonic()>=deadline:
            return []  # An incomplete search cannot establish uniqueness.
        try:
            normalized,absolute=packet.workspace.require_readable(spelling)
            if normalized==spelling and absolute.is_file():
                candidates.append(spelling)
        except (OSError,PolicyError,ValueError):
            continue
    return candidates if time.monotonic() < deadline else []


def _counterpart_calls(packet, path, fn, catalog):
    """Show one sync/async sibling with matching parameters, never assume parity."""
    from .python_binding_dependencies import _bound
    owner = catalog['parents'].get(fn)
    if not isinstance(owner, ast.ClassDef) or fn.decorator_list or fn.name.startswith('_'):
        return set()
    async_target = isinstance(fn, ast.AsyncFunctionDef)
    if async_target and not fn.name.startswith('a'):
        return set()
    name = fn.name[1:] if async_target else 'a'+fn.name
    matches = [n for n in owner.body if name in _bound(n)]
    if len(matches)!=1 or not isinstance(matches[0], ast.FunctionDef if async_target else ast.AsyncFunctionDef):
        return set()
    peer = matches[0]
    if any(name in _bound(n) for stmt in owner.body if stmt is not peer for n in ast.walk(stmt)):
        return set()
    if peer.decorator_list or ast.dump(fn.args)!=ast.dump(peer.args) or peer.end_lineno-peer.lineno>60:
        return set()
    statements = peer.body[1:] if ast.get_docstring(peer) is not None else peer.body
    if not statements or (len(statements)==1 and isinstance(statements[0], (ast.Pass,ast.Raise,ast.Expr))):
        return set()
    digest, lines = packet.files[path]
    size = sum(len(f'{i}: {lines[i-1]}')+1 for i in range(peer.lineno,peer.end_lineno+1))
    if size>min(2400,packet.remaining//3):
        return set()
    key = packet.add(path,peer.lineno,peer.end_lineno,role='sync_async_peer',expected_hash=digest,
                     metadata={'navigation_only':True,'identity_unverified':True})
    # SourcePacket can reuse a window already read as a nearby declaration.
    # Preserve its original role while promoting this specific match.
    witness = next(row for row in packet.snippets if row['claim_id']==key)
    witness['sync_async_peer'] = {'symbol':owner.name+'.'+name,'line':peer.lineno,
                                  'end_line':peer.end_lineno,'binding_verified':False}
    shadowed = {key for node in ast.walk(peer) for key in _bound(node)}
    return {node.func.id for node in ast.walk(peer) if isinstance(node,ast.Call)
            and isinstance(node.func,ast.Name) and node.func.id not in shadowed}


def _typed_adapter(packet, path, fn, catalog, deadline):
    """Find a unique input -> intermediate -> peer path by annotation syntax only."""
    from .python_binding_dependencies import _bound, _loads
    owner = catalog['parents'].get(fn)
    if not isinstance(owner, ast.ClassDef) or not fn.returns or packet.remaining < 3200:
        return set()

    def argument(node, index):
        args = node.args.posonlyargs + node.args.args
        return args[index].annotation if len(args) > index else None

    initial = argument(fn, 1)
    if not initial:
        return set()
    counts = Counter(name for stmt in owner.body for name in _bound(stmt))
    peers = {}
    for peer in owner.body:
        if (peer is fn or type(peer) is not type(fn) or counts[peer.name] != 1 or not peer.returns
                or ast.dump(peer.returns) != ast.dump(fn.returns)):
            continue
        mid = argument(peer, 1)
        if isinstance(mid, ast.Name) and mid.id not in {'str','bytes','int','float','bool','object','Any'}:
            peers.setdefault(mid.id, []).append(peer)
    if not peers:
        return set()
    matches = []
    for helper in catalog['definitions'].values():
        if time.monotonic() >= deadline:
            return set()
        if not isinstance(helper, ast.FunctionDef) or helper.decorator_list or not helper.returns:
            continue
        arg = argument(helper, 0)
        if not arg or ast.dump(arg) != ast.dump(initial):
            continue
        out = helper.returns
        if (isinstance(out, ast.Subscript) and isinstance(out.value, ast.Name)
                and out.value.id in ('tuple','Tuple') and isinstance(out.slice, ast.Tuple)):
            out = out.slice.elts[0] if out.slice.elts else None
        if isinstance(out, ast.Name):
            matches.extend((helper, peer) for peer in peers.get(out.id, ()))
    if len(matches) != 1:
        return set()
    helper, peer = matches[0]
    digest, lines = packet.files[path]
    doc = ast.get_docstring(helper, clean=False)
    end = helper.body[0].end_lineno if doc is not None else max(helper.lineno,helper.body[0].lineno-1)
    start = min([peer.lineno, *(d.lineno for d in peer.decorator_list)])
    if end-helper.lineno > 24 or peer.end_lineno-start > 80:
        return set()
    spans = [(helper.lineno,end,'adapter_input'),(start,peer.end_lineno,'adapter_peer')]
    size = sum(len(lines[i-1])+len(str(i))+3 for a,b,_ in spans for i in range(a,b+1))
    if size > min(4800,packet.remaining//2):
        return set()
    for a,b,role in spans:
        packet.add(path,a,b,role=role,expected_hash=digest,
                   metadata={'navigation_only':True,'identity_unverified':True,
                             'usage':'Matching annotations only; no calls or runtime binding inferred.'})
    return {node.func.id for node in ast.walk(peer) if isinstance(node,ast.Call)
            and isinstance(node.func,ast.Name)} & _loads(peer,catalog).keys()


def _import_guards(packet, dependency, node, imported, digest, budget, deadline):
    """Show guards for exceptions imported alongside a candidate helper, without walking nested scopes."""
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return
    available = {alias.name for alias in imported.names}
    pending = list(reversed(node.body))
    seen = set()
    while pending and len(seen) < 3 and budget >= 100 and time.monotonic() < deadline:
        part = pending.pop()
        if isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        pending.extend(reversed(list(ast.iter_child_nodes(part))))
        if not isinstance(part, ast.If) or not isinstance(part.body[-1], ast.Raise):
            continue
        raised = part.body[-1]
        exc = raised.exc.func if isinstance(raised.exc, ast.Call) else raised.exc
        if not isinstance(exc, ast.Name) or exc.id not in available or exc.id in seen:
            continue
        start, end = part.lineno, raised.end_lineno
        if end-start > 9:
            continue
        cost = sum(len(line)+len(str(i))+3 for i,line in enumerate(packet.files[dependency][1][start-1:end],start))
        if cost > min(600,budget,packet.remaining):
            continue
        before = packet.remaining
        packet.add(dependency,start,end,role='completion_import_guard',expected_hash=digest,
                   metadata={'symbol':node.name,'identity_unverified':True,'navigation_only':True})
        budget -= before-packet.remaining
        seen.add(exc.id)


def _python_import_apis(packet, path, target, *, deadline, limit):
    """Offer unused explicit imports as candidates, never required dependencies."""
    from .python_binding_dependencies import _catalog
    from .source_exports import _python_export
    from .code_context import _import_source_candidates
    if not target or not limit or packet.remaining < 600:
        return
    catalog, _ = _catalog(packet, path, deadline)
    if catalog is None:
        return
    functions = [node for node in catalog['nodes'] if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == target['name'] and node.lineno == target['start_line'] and node.end_lineno == target['end_line']]
    if len(functions) != 1:
        return
    statements = functions[0].body[1:] if ast.get_docstring(functions[0], clean=False) is not None else functions[0].body
    if len(statements) != 1:
        return
    stub = statements[0]
    exc = stub.exc if isinstance(stub, ast.Raise) else None
    error = exc.func if isinstance(exc, ast.Call) else exc
    missing_shape = isinstance(stub, ast.Pass) or (isinstance(stub, ast.Expr)
        and isinstance(stub.value, ast.Constant) and stub.value.value is Ellipsis)
    missing_shape |= isinstance(error, ast.Name) and error.id == 'NotImplementedError'
    if not missing_shape:
        return
    # This only selects source evidence; it does not widen completion_site or
    # authorize edits to deliberate abstract/error implementations.
    peer_calls = _counterpart_calls(packet,path,functions[0],catalog)
    adapter_calls = _typed_adapter(packet,path,functions[0],catalog,deadline)
    loaded = {node.id for node in catalog['nodes'] if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    imports = [(name, node) for name, node in catalog['definitions'].items()
               if isinstance(node, ast.ImportFrom) and (name not in loaded or name in peer_calls or name in adapter_calls)]
    # Competing exception classes on the same import line can crowd out
    # the helper that implements the requested operation. Keep both caps.
    operation = target['name'].lstrip('_').partition('_')[0]
    def priority(item):
        local, node = item
        shared = len(operation) >= 3 and local.lstrip('_').startswith(operation + '_')
        return local not in peer_calls, local not in adapter_calls, not shared, node.lineno, local
    imports.sort(key=priority)
    budget = min(2400, packet.remaining // 2)
    selected = attempted = 0
    for local, imported in imports:
        if selected >= min(2, limit) or attempted >= 8 or budget < 100 or time.monotonic() >= deadline:
            break
        attempted += 1
        exports, ambiguous = _python_export(path, packet.texts[path], local)
        if ambiguous or len(exports) != 1:
            continue
        paths = _import_source_candidates(packet, exports[0]['destination'], 'python', source_path=path)
        if len(paths) != 1 or '.' in paths[0][1] or not paths[0][1]:
            continue
        dependency, name = paths[0]
        if dependency == path or dependency not in packet.files and len(packet.files) >= 9:
            continue
        try:
            _, absolute = packet.workspace.require_readable(dependency)
            if absolute.stat().st_size > 256000:
                continue
            digest, _ = packet.read(dependency)
            definitions, _ = _catalog(packet, dependency, deadline)
        except (OSError, ValueError, PolicyError):
            continue
        declaration = definitions['definitions'].get(name) if definitions else None
        if not isinstance(declaration, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        members = [(name, declaration)]
        whole = (local in adapter_calls and declaration.end_lineno-declaration.lineno <= 65
                 and sum(len(line)+9 for line in packet.files[dependency][1][declaration.lineno-1:declaration.end_lineno]) <= budget-150)
        if isinstance(declaration, ast.ClassDef) and not whole:
            methods = [node for node in declaration.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
            counts = Counter(node.name for node in methods)
            members.extend((name+'.'+node.name, node) for node in methods
                if counts[node.name] == 1 and (not node.name.startswith('_') or node.name == '__init__'))
        before = packet.remaining
        witness = next((row['claim_id'] for row in packet.snippets if row['file_path']==path
            and row['file_hash']==packet.files[path][0] and row['line']<=imported.lineno
            and row['end_line']>=imported.end_lineno),None)
        if witness is None:
            witness = packet.add(path, imported.lineno, imported.end_lineno, role='import_witness',
                expected_hash=packet.files[path][0], max_chars=min(budget, 500))
        budget -= before-packet.remaining
        if not witness:
            continue
        selected += 1
        for symbol, node in members[:7]:
            if budget < 80 or time.monotonic() >= deadline:
                break
            # Show small definitions whole; otherwise provide actual header
            # lines and a hash-bound read action for the implementation.
            end = node.end_lineno if whole or node.end_lineno-node.lineno < 8 else max(node.lineno, node.body[0].lineno-1)
            complete = end == node.end_lineno
            start = min([node.lineno, *(decorator.lineno for decorator in node.decorator_list)])
            follow = {'tool':'code_context','path':dependency,'symbol':symbol,'line':node.lineno,
                'mode':'source','max_related':0,'expected_source_sha256':digest}
            context = {'symbol':symbol,'body_complete':complete,'navigation_only':True,
                'identity_unverified':True,'match_basis':('sync_async_peer_call' if local in peer_calls
                                                        else 'typed_adapter_peer_call' if local in adapter_calls
                                                        else 'unreferenced_named_local_import'),
                'next':None if complete else follow}
            existing = next((row for row in packet.snippets if row['file_path']==dependency
                and row['file_hash']==digest and row['line']<=start and row['end_line']>=end
                and row['role']=='completion_import_api'),None)
            if existing is not None:
                existing['declaration_context'].append(context)
                continue
            before = packet.remaining
            ref = packet.add(dependency,start,end,role='completion_import_api',expected_hash=digest,
                max_chars=budget if whole else min(budget,500),metadata={
                    'binding_names':[local], 'navigation_only':True, 'identity_unverified':True,
                    'import_context':{'file_path':path,'line':imported.lineno,'end_line':imported.end_lineno,
                        'file_hash':packet.files[path][0],'local_name':local,'imported_name':name,
                        'specifier':exports[0]['destination']},
                    'declaration_context':[context],
                    'interpretation':'Local declaration behind an explicit import, unused or called by a candidate '
                        'sibling. Candidate API, not a required dependency, proven runtime binding '
                        'or permission to replace an intentional error/abstract body. Strings/dynamic uses and '
                        'inherited methods are not analyzed. Read next for implementation behavior.'})
            budget -= before-packet.remaining
            if ref:
                snippet = next(row for row in packet.snippets if row['claim_id'] == ref)
                if snippet['end_line'] < node.end_lineno:
                    snippet['declaration_context'][0].update(body_complete=False,next=follow)
                    if node is declaration and len(imported.names)>1:
                        before = packet.remaining
                        _import_guards(packet,dependency,node,imported,digest,min(1100,budget-500),deadline)
                        budget -= before-packet.remaining


def _value_imports(root, deadline):
    """Prefer imports whose uses may have disappeared with the missing body."""
    bindings, used, fallback = [], set(), []
    for node in root.named_children:
        if node.type != 'import_statement':
            pending = [node]
            while pending:
                if time.monotonic() >= deadline:
                    return []
                item = pending.pop()
                if item.type in ('identifier', 'shorthand_property_identifier'):
                    used.add(item.text)
                pending.extend(item.named_children)
            continue
        clause = next((n for n in node.named_children if n.type == 'import_clause'), None)
        if clause is None:
            continue
        if any(child.type == 'type' for child in node.children):
            fallback.append((node, {}))
            continue
        before = len(bindings)
        for group in clause.named_children:
            if group.type == 'identifier':
                bindings.append((node, group.text, b'default'))
            elif group.type == 'named_imports':
                for spec in group.named_children:
                    name = spec.child_by_field_name('name')
                    if name and not any(c.type == 'type' for c in spec.children):
                        local = spec.child_by_field_name('alias') or name
                        bindings.append((node, local.text, name.text))
        if len(bindings) == before:
            fallback.append((node, {}))  # Preserve small namespace/type modules.
    counts = Counter(local for _, local, _ in bindings)
    grouped = {}
    for node, local, name in bindings:
        if counts[local] == 1:
            grouped.setdefault(node, {})[name] = local
    return sorted(grouped.items(), key=lambda pair: all(name in used for name in pair[1].values())) + fallback


def _export_windows(packet, dependency, names, runtime, deadline):
    """Read directly exported functions, including their adjacent API comments."""
    suffix = PurePosixPath(dependency).suffix
    language = 'tsx' if suffix == '.tsx' else 'typescript' if suffix in ('.ts', '.mts', '.cts') else 'javascript'
    if not names or time.monotonic() >= deadline:
        return
    try:
        root = runtime._package.get_parser(language).parse(packet.texts[dependency].encode('utf8')).root_node
    except (ValueError, RuntimeError, OSError):
        return
    if root.has_error:
        return
    functions, exports = {}, {}
    for node in root.named_children:
        if time.monotonic() >= deadline:
            return
        public = node.type == 'export_statement'
        decl = node.child_by_field_name('declaration') if public else node
        default = public and any(c.type == 'default' for c in node.children)
        if decl and decl.type == 'function_declaration':
            name = decl.child_by_field_name('name')
            if name:
                functions.setdefault(name.text, []).append(node)
                if public:
                    exports.setdefault(b'default' if default else name.text, []).append((name.text, node))
        elif default:
            value = node.child_by_field_name('value')
            exports.setdefault(b'default', []).append((value.text if value and value.type == 'identifier' else None, node))
    for name, local in names.items():
        matches = exports.get(name, [])
        if len(matches) != 1 or len(functions.get(matches[0][0], [])) != 1:
            continue
        symbol, export = matches[0]
        fn = functions[symbol][0]
        first, last = fn.start_point.row+1, fn.end_point.row+1
        comment = fn.prev_named_sibling
        while (comment and comment.type == 'comment' and comment.end_point.row+2 == first
               and fn.start_point.row - comment.start_point.row <= 12):
            first = comment.start_point.row+1
            comment = comment.prev_named_sibling
        if last-first <= 64:
            yield (first, last, export, local.decode('utf8'), symbol.decode('utf8'),
                   root, fn.child_by_field_name('declaration') or fn)


def add_delegate_evidence(packet, functions, deadline, *, completion=False):
    from .javascript_methods import delegated_methods, _name
    remaining = min(700 if completion else 3800, packet.remaining // 2)
    selected = 0
    for path, root, fn, witness in functions:
        if time.monotonic() >= deadline or remaining < 80 and not completion:
            break
        digest, lines = packet.files[path]
        for cls, method, declaration, call in delegated_methods(root, fn, deadline):
            first, last = method.start_point.row+1, method.end_point.row+1
            if any(s['file_path']==path and s['line']<=first and s['end_line']>=last
                                      for s in packet.snippets):
                continue
            size = sum(len(f'{n}: {lines[n-1]}')+1 for n in range(first, last+1)) if last-first<=60 else remaining+1
            symbol = _name(cls)+'.'+_name(method)
            if size > min(remaining, 2200):
                if completion:
                    # The client already has the path/hash and the calling function.
                    # One pinned continuation can recover its longer delegates.
                    witness.setdefault('next', {'tool':'code_context', 'path':path, 'symbol':_name(fn),
                        'mode':'source', 'response_detail':'answer', 'expected_source_sha256':digest})
                else:
                    packet.omitted.append({'file_path':path, 'line':first, 'reason':'delegate_budget'})
                continue
            packet.add(path, first, last, role='completion_delegate' if completion else 'delegated_method', expected_hash=digest,
                metadata={'navigation_only':True, 'identity_unverified':True,
                          'symbol':symbol,
                          'usage':{'constructor_line':declaration.start_point.row+1,
                                   'call_line':call.start_point.row+1, 'caller':_name(fn)}})
            remaining -= size
            selected += 1
            if selected == 4:
                return


def add_completion_imports(packet, path, flow, *, runtime, deadline, limit, target=None):
    if PurePosixPath(path).suffix.lower() == '.py':
        return _python_import_apis(packet,path,target,deadline=deadline,limit=limit)
    if not flow.get('completion_site') or not limit or packet.remaining < 600:
        return
    suffix = PurePosixPath(path).suffix.lower()
    if suffix not in EXTENSIONS or runtime is None:
        return
    language = 'typescript' if suffix in {'.ts', '.tsx', '.mts', '.cts'} else 'javascript'
    encoded = packet.texts[path].encode('utf8')
    if len(encoded) > 256000 or time.monotonic() >= deadline or not runtime.can_parse(language):
        return
    try:
        root = runtime._package.get_parser('tsx' if suffix == '.tsx' else language).parse(encoded).root_node
    except (ValueError, RuntimeError, OSError):
        return
    if root.has_error:
        return
    remaining = min(5000, packet.remaining // 2)
    selected, attempted, whole_modules = 0, 0, set()
    delegates = []
    for statement, names in _value_imports(root, deadline):
        if time.monotonic() >= deadline or selected >= min(4, limit) or attempted >= 8 or remaining < 50:
            break
        source = statement.child_by_field_name('source')
        if source is None or source.type != 'string':
            continue
        specifier = encoded[source.start_byte+1:source.end_byte-1].decode('utf8')
        if not specifier.startswith(('./', '../')) or not re.fullmatch(r'[\w./-]+', specifier):
            continue
        attempted += 1
        candidates = local_import_paths(packet, path, specifier, deadline=deadline,
                                        emitted=language == 'typescript' and bool(names))
        # These are conventional source paths, never runtime import precedence.
        if (len(candidates) != 1 or candidates[0] == path
                or candidates[0].endswith(('.d.ts', '.d.mts', '.d.cts'))):
            continue
        dependency = candidates[0]
        if dependency in whole_modules or (dependency not in packet.files and len(packet.files) >= 9):
            continue
        try:
            _, absolute = packet.workspace.require_readable(dependency)
            file_size = absolute.stat().st_size
            if file_size > 256000:
                continue
            digest, lines = packet.read(dependency)
        except (OSError, ValueError, PolicyError):
            continue
        if not lines:
            continue
        first, last = statement.start_point.row+1, statement.end_point.row+1
        source_lines = packet.files[path][1]
        import_cost = sum(len(f'{n}: {source_lines[n-1]}')+1 for n in range(first, last+1))
        cost = (sum(len(f'{n}: {line}')+1 for n, line in enumerate(lines, 1))
                if file_size <= 6000 and len(lines) <= 120 else remaining+1)
        if cost + import_cost > remaining:
            for start, end, export, local, name, module, fn in _export_windows(packet, dependency, names, runtime, deadline):
                if time.monotonic() >= deadline or selected >= min(4, limit):
                    break
                export_start, export_end = export.start_point.row+1, export.end_point.row+1
                if export_end-export_start > 4 and not (start <= export_start <= export_end <= end):
                    continue
                size = sum(len(f'{n}: {lines[n-1]}')+1 for n in range(start, end+1))
                if not (start <= export_start <= export_end <= end):
                    size += sum(len(f'{n}: {lines[n-1]}')+1 for n in range(export_start, export_end+1))
                if size > 2000 or size + import_cost > remaining:
                    continue
                before = packet.remaining
                packet.add(path, first, last, role='import_witness', expected_hash=packet.files[path][0])
                key = packet.add(dependency, start, end, role='completion_import_api', expected_hash=digest,
                    metadata={'navigation_only':True, 'identity_unverified':True,
                        'import_context':{'file_path':path, 'line':first, 'end_line':last,
                            'file_hash':packet.files[path][0], 'specifier':specifier, 'local_name':local},
                        'declaration_context':[{'symbol':name, 'body_complete':True, 'navigation_only':True,
                            'identity_unverified':True, 'match_basis':'explicit_function_export'}]})
                packet.add(dependency, export_start, export_end, role='export_witness', expected_hash=digest)
                if key:
                    witness = next(row for row in packet.snippets if row['claim_id']==key)
                    delegates.append((dependency, module, fn, witness))
                remaining -= before - packet.remaining
                selected += 1
            continue
        before = packet.remaining
        witness = packet.add(path, first, last, role='import_witness',
                             expected_hash=packet.files[path][0], max_chars=import_cost)
        if not witness:
            continue
        snippet = packet.add(dependency, 1, len(lines), role='completion_import_module',
            expected_hash=digest, max_chars=cost, metadata={
                'complete_file': True, 'navigation_only': True, 'identity_unverified': True,
                'import_context': {'file_path': path, 'line': first, 'end_line': last,
                    'file_hash': packet.files[path][0], 'specifier': specifier},
                'interpretation': 'Entire small local source candidate for this explicit import. '
                    'Includes unused APIs. Runtime resolution, binding identity and applicability to the '
                    'unfinished function are unverified. Imports are not executed or followed recursively.'})
        remaining -= before - packet.remaining
        if snippet:
            whole_modules.add(dependency)
            selected += 1
    if delegates:
        add_delegate_evidence(packet, delegates, deadline, completion=True)

"""Bounded type-declaration navigation using an already parsed TypeScript tree."""
import time
from pathlib import PurePosixPath

from myagent.errors import PolicyError


def _type_imports(root):
    imports={}
    for statement in root.named_children:
        if statement.type!='import_statement':
            continue
        source=statement.child_by_field_name('source')
        if source is None or source.type!='string':
            continue
        specifier=source.text.decode('utf8')[1:-1]
        for clause in statement.named_children:
            if clause.type!='import_clause':
                continue
            for names in clause.named_children:
                if names.type=='named_imports':
                    for item in names.named_children:
                        original=item.child_by_field_name('name')
                        alias=item.child_by_field_name('alias')
                        if original is not None:
                            local=(alias if alias is not None else original).text.decode('utf8')
                            imports.setdefault(local,[]).append((statement,specifier,original.text.decode('utf8')))
                elif names.type=='identifier':
                    # Count an unsupported default binding as a collision.
                    imports.setdefault(names.text.decode('utf8'),[]).append(None)
    return imports


def _type_paths(packet, path, specifier, deadline):
    """A relative JS spelling may name emitted TS. Never pick between siblings."""
    from .completion_imports import local_import_paths
    return local_import_paths(packet, path, specifier, deadline=deadline, emitted=True)


def _field_bounds(owner, deadline):
    """T extends API, value: T, factory: new () => T. Defaults are not bounds."""
    params = owner.child_by_field_name('type_parameters')
    if not params or params.named_child_count>16:
        return
    names = [p.child_by_field_name('name').text for p in params.named_children if p.type=='type_parameter']
    fields = {}
    for member in owner.child_by_field_name('body').named_children:
        if time.monotonic()>=deadline:
            return
        if member.type!='public_field_definition' or any(c.type=='static' for c in member.children):
            continue
        annotation = member.child_by_field_name('type')
        if not annotation or annotation.named_child_count!=1:
            continue
        value = annotation.named_child(0)
        if value.type=='constructor_type' and not value.child_by_field_name('type_parameters'):
            value = value.child_by_field_name('type')
        if value and value.type=='type_identifier' and value.text in names:
            fields.setdefault(value.text,[]).append(member)
    for param in params.named_children:
        constraint = param.child_by_field_name('constraint')
        if not constraint or constraint.named_child_count!=1:
            continue
        key = param.child_by_field_name('name').text
        node = constraint.named_child(0)
        if node.type=='generic_type':
            node = node.child_by_field_name('name')
        if (node and node.type=='type_identifier' and node.text not in names
                and names.count(key)==1 and key in fields):
            yield node.text.decode(), node.start_point.row+1, fields[key][:3]


def add_typescript_types(packet, path, root, function, *, deadline, limit, runtime=None):
    result = {'status':'bounded','candidates':[],'exhaustive':False,
        'interpretation':'Type spellings in signatures, enclosing implements clauses or generic instance field bounds, up to two declaration hops, and direct named relative imports. '
                         'Imported declarations are not recursively expanded or followed through reexports. '
                         'Navigation only; not compiler binding or type checking.'}
    if not limit:
        return {**result,'status':'disabled'}
    digest, _ = packet.read(path)
    definitions = {}
    for statement in root.named_children:
        if time.monotonic() >= deadline:
            return {**result,'status':'time_budget'}
        node = statement.child_by_field_name('declaration') if statement.type=='export_statement' else statement
        if node is None:
            continue
        name = node.child_by_field_name('name')
        if name is not None:
            definitions.setdefault(name.text.decode('utf8'),[]).append(node)
    count = 0
    imports=_type_imports(root)
    loaded={}
    attempted=set()

    def imported_type(name):
        entries=imports.get(name,[])
        if len(entries)!=1 or entries[0] is None or runtime is None:
            return None
        statement,specifier,remote=entries[0]
        if specifier not in loaded:
            if len(attempted)>=4 or len(packet.files)>=9 or time.monotonic()>=deadline:
                return None
            attempted.add(specifier)
            loaded[specifier]=None
            paths=_type_paths(packet,path,specifier,deadline)
            if len(paths)!=1 or paths[0]==path or PurePosixPath(paths[0]).suffix not in {'.ts','.tsx','.mts','.cts'}:
                return None
            dependency=paths[0]
            try:
                _,file=packet.workspace.require_readable(dependency)
                if file.stat().st_size>32000:
                    return None
                dep_hash,_=packet.read(dependency)
                content=packet.texts[dependency].encode('utf8')
                if len(content)>32000 or time.monotonic()>=deadline:
                    return None
                parsed=runtime._package.get_parser('tsx' if dependency.endswith('.tsx') else 'typescript').parse(content).root_node
                if parsed.has_error:
                    return None
            except (OSError,ValueError,RuntimeError,PolicyError):
                return None
            declarations={}
            for top in parsed.named_children:
                if time.monotonic()>=deadline:
                    return None
                node=top.child_by_field_name('declaration') if top.type=='export_statement' else top
                binding=node.child_by_field_name('name') if node is not None else None
                if binding is not None:
                    declarations.setdefault(binding.text.decode('utf8'),[]).append((node,top.type=='export_statement'))
            loaded[specifier]=(dependency,dep_hash,declarations)
        module=loaded[specifier]
        if module is None:
            return None
        dependency,dep_hash,declarations=module
        matches=declarations.get(remote,[])
        if len(matches)!=1 or not matches[0][1] or matches[0][0].type not in {'type_alias_declaration','interface_declaration'}:
            return None
        return matches[0][0],dependency,dep_hash,statement,specifier,remote

    def references(node, *, heritage=False):
        nonlocal count
        pending, nodes = [], []
        for child in node.named_children:
            if heritage:
                if child.type == 'class_heritage':
                    pending.extend(c for c in child.named_children if c.type == 'implements_clause')
                continue
            if child != node.child_by_field_name('name') and child != node.child_by_field_name('body'):
                pending.append(child)
        if node.type=='interface_declaration':
            body = node.child_by_field_name('body')
            if body is not None:
                pending.append(body)
        shadowed = set()
        ancestor = node
        while ancestor is not None and ancestor.type!='program':
            params = ancestor.child_by_field_name('type_parameters')
            if params:
                for parameter in params.named_children:
                    name = parameter.child_by_field_name('name')
                    if name:
                        shadowed.add(name.text.decode('utf8'))
            ancestor = ancestor.parent
        while pending:
            count += 1
            if count>12000 or time.monotonic()>=deadline:
                return None
            current = pending.pop()
            # Qualified/imported types and typeof values do not denote a
            # same-spelled local type. Never guess at namespace resolution.
            if current.type in {'nested_type_identifier','import_type','type_query'}:
                continue
            if current.type in {'type_parameter','infer_type','mapped_type_clause'}:
                name = current.child_by_field_name('name')
                if name:
                    shadowed.add(name.text.decode('utf8'))
                elif current.type=='infer_type':
                    shadowed.update(c.text.decode('utf8') for c in current.named_children if c.type=='type_identifier')
            if current.type=='type_identifier':
                nodes.append(current)
            pending.extend(reversed(current.named_children))
        return sorted({(n.text.decode('utf8'),n.start_point.row+1) for n in nodes
                       if n.text.decode('utf8') not in shadowed},key=lambda x:(x[1],x[0]))

    # A nested lexical scope may bind a local alias with the same spelling.
    ancestor = function.parent
    while ancestor is not None:
        if ancestor.type in {'statement_block','internal_module','module'}:
            return {**result,'status':'nested_scope_unresolved'}
        ancestor = ancestor.parent
    initial = references(function)
    if initial is None:
        return {**result,'status':'time_or_node_budget'}
    pending = [(name,line,0,'signature') for name,line in initial]
    bound_fields = {}
    # An implementation may only have primitive parameters. Its public API
    # can instead be declared by the enclosing class's implemented interface.
    if (function.type == 'method_definition' and function.parent.type == 'class_body'
            and function.parent.parent.type == 'class_declaration'
            and not any(c.type == 'static' for c in function.children)):
        owner = function.parent.parent
        inherited = references(owner, heritage=True)
        if inherited is None:
            return {**result,'status':'time_or_node_budget'}
        pending.extend((name,line,0,'class_heritage') for name,line in inherited)
        for name,line,fields in _field_bounds(owner,deadline):
            bound_fields[name,line] = fields
            pending.append((name,line,0,'field_bound'))
    seen = set()
    budget = min(2400,packet.remaining//3)
    while pending and len(result['candidates'])<min(limit,4) and budget>80:
        if time.monotonic()>=deadline:
            return {**result,'status':'time_budget'}
        name, line, depth, origin = pending.pop(0)
        if name in seen:
            continue
        seen.add(name)
        matches = definitions.get(name,[])
        imported=None
        if matches and name in imports:
            continue
        if not matches:
            imported=imported_type(name)
            if imported is None:
                continue
            node,definition_path,definition_hash,statement,specifier,remote=imported
        else:
            if len(matches)!=1 or matches[0].type not in {'type_alias_declaration','interface_declaration'}:
                continue
            node=matches[0]
            definition_path,definition_hash=path,digest
        if origin in ('class_heritage','field_bound') and depth == 0:
            before = packet.remaining
            witness = packet.add(path,line,line,role=origin,expected_hash=digest,max_chars=min(400,budget))
            budget -= before - packet.remaining
            if not witness or budget <= 80:
                continue
            if origin=='field_bound':
                shown_fields = []
                for field in bound_fields[name,line]:
                    first,last = field.start_point.row+1,field.end_point.row+1
                    if first!=last or budget<=80:
                        continue
                    before = packet.remaining
                    if packet.add(path,first,last,role='constrained_field',expected_hash=digest,max_chars=min(240,budget)):
                        shown_fields.append(first)
                    budget -= before - packet.remaining
                if not shown_fields or budget<=80:
                    continue
        import_context=None
        if imported:
            before=packet.remaining
            witness=packet.add(path,statement.start_point.row+1,statement.end_point.row+1,
                role='import_witness',expected_hash=digest,max_chars=min(400,budget))
            budget-=before-packet.remaining
            if not witness or budget<=80:
                continue
            import_snippet=next(s for s in packet.snippets if s['claim_id']==witness)
            if import_snippet['end_line'] < statement.end_point.row+1:
                continue  # Do not show a binding whose import clause is missing.
            import_context={'file_path':path,'line':statement.start_point.row+1,
                'end_line':statement.end_point.row+1,'file_hash':digest,'specifier':specifier,
                'imported_name':remote,'local_name':name,'snippet_id':witness}
        start,end = node.start_point.row+1,node.end_point.row+1
        before = packet.remaining
        snippet = packet.add(definition_path,start,end,role='referenced_imported_type' if imported else 'referenced_local_type',expected_hash=definition_hash,
                             max_chars=min(1400,budget))
        budget -= before-packet.remaining
        if not snippet:
            continue
        shown = next(s for s in packet.snippets if s['claim_id']==snippet)
        complete = shown['line']<=start and shown['end_line']>=end
        followup = None if complete else {'path':definition_path,'line':shown['end_line']+1,
            'mode':'range','max_related':0,'expected_source_sha256':definition_hash}
        context = {'name':name,'file_path':definition_path,'line':start,'end_line':end,
            'use_file_path':path,'use_line':line,'declaration_complete':complete,'navigation_only':True,
            'identity_unverified':True, 'origin':origin,
            **({'field_lines':shown_fields} if origin=='field_bound' and depth==0 else {}),
            'match_basis':'named_relative_type_import' if imported else 'type_spelling_in_local_type' if depth else 'type_spelling_in_'+origin,
            **({'import_context':import_context,'dependency_types_expanded':False} if imported else {}),
            'next':followup}
        shown.setdefault('type_context',[]).append(context)
        result['candidates'].append({**context,'snippet_id':snippet})
        if depth<1 and not imported and complete:
            nested = references(node)
            if nested is None:
                return {**result,'status':'time_or_node_budget'}
            pending.extend((child,use_line,depth+1,origin) for child,use_line in nested)
    result['pending_references'] = len({name for name, _, _, _ in pending if name not in seen})
    # Do not count builtins or unknown globals as dropped local declarations.
    resolved = {row['name'] for row in result['candidates']}
    result['unresolved_references'] = sum(name in imports or name in definitions for name in seen - resolved)
    return result

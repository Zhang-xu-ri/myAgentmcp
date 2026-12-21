"""Bounded source witnesses for map keys constructed by a typed consumer."""
from hashlib import sha256
from pathlib import PurePosixPath
import time

from .completion_imports import local_import_paths
from .javascript_callers import _module
from .javascript_methods import _classes, _fields, _groups, _methods, _name, _sites
from .javascript_parameters import _items, _walk, parameters
from .nearby_calls import _nearby_files, _unshadowed

_TS = {'.ts','.tsx','.mts','.cts'}


def _forwards(method, call):
    if method.type!='method_definition':
        return False
    body = _items(method.child_by_field_name('body'))
    args = _items(call.child_by_field_name('arguments'))
    params = parameters(method)
    return (len(body)==1 and body[0].type=='return_statement' and _items(body[0])==[call]
            and len(params)==len(args)==1 and args[0].type=='identifier'
            and args[0].text.decode() in params and params[args[0].text.decode()][1]['default_expression'] is None)


def _imports(packet, path, root, source, name, deadline):
    # Require a direct named type, including `import type` and directory indexes.
    for stmt in root.named_children:
        if stmt.type!='import_statement' or name.encode() not in stmt.text:
            continue
        spec = stmt.child_by_field_name('source')
        if not spec or local_import_paths(packet,path,spec.text[1:-1].decode(),deadline=deadline)!=[source]:
            continue
        for clause in _items(stmt):
            for group in _items(clause) if clause.type=='import_clause' else ():
                for binding in _items(group):
                    original = binding.child_by_field_name('name')
                    if binding.type=='import_specifier' and original and original.text.decode()==name:
                        yield (binding.child_by_field_name('alias') or original).text, stmt


def _annotations(cls):
    for member in _items(cls.child_by_field_name('body')):
        if not _name(member) or any(c.type=='static' for c in member.children):
            continue
        if member.type=='public_field_definition':
            yield _name(member),member,member.child_by_field_name('type')
        elif member.type=='method_definition' and any(c.type=='get' for c in member.children):
            yield _name(member),member,member.child_by_field_name('return_type')
        elif member.type=='method_definition' and _name(member)=='constructor':
            for param in _items(member.child_by_field_name('parameters')):
                ident = param.child_by_field_name('pattern')
                if (ident and ident.type=='identifier' and
                        any(c.type in ('accessibility_modifier','readonly') for c in param.children)):
                    yield ident.text.decode(),param,param.child_by_field_name('type')


def _typed_members(packet, source, name, needle, runtime, deadline, *, consumers=False):
    for file,content in _nearby_files(packet,PurePosixPath(source),_TS,needle,False,deadline,children=consumers):
        path = str(file)
        packet.read(path,sha256(content).hexdigest())
        tree = _module(packet,path,runtime,deadline)
        if not tree:
            continue
        for local,imp in _imports(packet,path,tree,source,name,deadline):
            for _,cls in _classes(tree):
                params = cls.child_by_field_name('type_parameters')
                if params and any(_name(p)==local.decode() for p in _items(params)):
                    continue
                for field,member,annotation in _annotations(cls):
                    if annotation and len(types:=_items(annotation))==1 and types[0].text==local:
                        yield path, cls, field, [(path,imp),(path,member)]


def _const(stmt):
    if stmt.type=='lexical_declaration' and stmt.child(0).type=='const' and len(_items(stmt))==1:
        binding = _items(stmt)[0]
        return _name(binding),binding.child_by_field_name('value')
    return None,None


def _template(call,owner,deadline):
    args = _items(call.child_by_field_name('arguments'))
    if len(args)!=1 or args[0].type!='identifier':
        return
    name = args[0].text
    scope = call.parent
    while scope and scope!=owner and time.monotonic()<deadline:
        if scope.type=='statement_block':
            definition = None
            for stmt in _items(scope):
                if stmt.start_byte<=call.start_byte<stmt.end_byte:
                    if not _unshadowed(stmt,{name:True},deadline):
                        return
                    if definition:
                        yield definition
                        return
                    break
                key,expr = _const(stmt)
                if key==name.decode():
                    if expr and expr.type=='template_string' and expr.end_byte-expr.start_byte<=240:
                        definition = stmt,expr
                    else:
                        return
                elif not _unshadowed(stmt,{name:True},deadline):
                    return
        scope = scope.parent


def _consumers(path,cls,receivers,leaf,deadline):
    if leaf not in cls.text:
        return
    yield from _sites(cls,leaf,receivers,deadline)
    for owner in _methods(cls):
        statements = _items(owner.child_by_field_name('body'))
        for i,stmt in enumerate(statements):
            if time.monotonic()>=deadline:
                return
            name,value = _const(stmt)
            if not value or value.text not in receivers or not name:
                continue
            receiver = name.encode()
            for method,call,spelling,arrow,_ in _sites(cls,leaf,{receiver:()},deadline):
                if method!=owner or call.start_byte<stmt.end_byte:
                    continue
                if any(_unshadowed(s,{receiver:True},deadline) for s in statements[i+1:]
                       if s.start_byte<=call.start_byte<s.end_byte):
                    yield method,call,spelling,arrow,receivers[value.text]+[(path,stmt)]


def _typed_calls(packet,file,wrapper,leaf,runtime,deadline,suffix=b''):
    """Follow a named import through at most two explicitly typed instance fields."""
    if any(c.type=='default' for c in wrapper.parent.children):
        return
    hosts = {}
    name = _name(wrapper)
    for src,host,prop,base in _typed_members(packet,file,name,name.encode(),runtime,deadline):
        hosts.setdefault((src,host),{})[b'this.'+prop.encode()+suffix] = base
    for (src,host),fields in hosts.items():
        for site in _consumers(src,host,fields,leaf,deadline):
            yield src,host,*site
        if host.parent.type!='export_statement' or any(c.type=='default' for c in host.parent.children):
            continue
        for dest,user,field,via in _typed_members(packet,src,_name(host),leaf,runtime,deadline,consumers=True):
            receivers = {b'this.'+field.encode()+key.removeprefix(b'this'):base+via for key,base in fields.items()}
            for site in _consumers(dest,user,receivers,leaf,deadline):
                yield dest,user,*site


def typed_callers(packet,path,stmt,cls,leaf,runtime,deadline):
    if PurePosixPath(path).suffix not in _TS or stmt.type!='export_statement':
        return
    for file,wrapper,fields in _groups(packet,path,stmt,cls,leaf,runtime,deadline,constructors=True):
        if file==path or wrapper.parent.type!='export_statement':
            continue
        for key,chain in fields.items():
            if len(chain)!=2:
                continue
            for *site,via in _typed_calls(packet,file,wrapper,leaf.encode(),runtime,deadline,key.removeprefix(b'this')):
                yield (*site,[(file,n) for n in chain]+via)
    yield from _typed_calls(packet,path,cls,leaf.encode(),runtime,deadline)


def map_reader(cls,deadline):
    if b'new Map' not in cls.text:
        return
    maps = _fields(cls,{b'Map':None})
    if len(maps)!=1:
        return
    readers = [m for m,c,*_ in _sites(cls,b'get',maps,deadline) if _forwards(m,c)]
    if len(readers)==1:
        return readers[0]


def _routes(packet,path,stmt,cls,runtime,deadline,reader):
    leaf = _name(reader)
    for file,wrapper,fields in _groups(packet,path,stmt,cls,leaf,runtime,deadline):
        if file==path or wrapper.parent.type!='export_statement':
            continue
        for method,call,_,_,chain in _sites(wrapper,leaf.encode(),fields,deadline):
            if len(chain)!=2 or not _forwards(method,call):
                continue
            prefix = [(path,reader),*((file,n) for n in (*chain,method))]
            for dest,_,owner,site,_,_,via in _typed_calls(packet,file,wrapper,_name(method).encode(),runtime,deadline):
                for key,expr in _template(site,owner,deadline):
                    yield prefix+via+[(dest,key),(dest,site)],expr


def _key_shape(expr):
    # A comparator may read left.id and right.id. Never erase the member
    # paths, literal segments or helper names when comparing its two keys.
    scope = expr.parent
    while scope and scope.type not in ('method_definition','arrow_function'):
        scope = scope.parent
    params = parameters(scope) if scope else {}
    aliases = {}
    shape, start = [], expr.start_byte
    for n in _walk(expr):
        if (n.type=='identifier' and n.text.decode() in params and n.parent.type=='member_expression'
                and n.parent.child_by_field_name('object')==n):
            shape.append(expr.text[start-expr.start_byte:n.start_byte-expr.start_byte])
            shape.append(aliases.setdefault(n.text,len(aliases)))
            start = n.end_byte
    shape.append(expr.text[start-expr.start_byte:])
    return shape


def add_key_witness(packet,path,stmt,cls,runtime,deadline,reader=None):
    if PurePosixPath(path).suffix not in _TS or packet.remaining<900:
        return
    reader = reader or map_reader(cls,deadline)
    if reader is None:
        return
    found = None
    for route,expr in _routes(packet,path,stmt,cls,runtime,deadline,reader):
        shape = _key_shape(expr)
        if found and shape!=found[1]:
            return
        found = found or (route,shape)
    if not found or time.monotonic()>=deadline:
        return
    spans = [(f,n.start_point.row+1,n.end_point.row+1) for f,n in found[0]]
    cost = sum(len(f'{i}: {packet.files[f][1][i-1]}')+1 for f,a,b in spans for i in range(a,b+1))
    if cost>min(packet.remaining//3,1500):
        return
    refs = [packet.add(f,a,b,role='map_key_witness',expected_hash=packet.files[f][0],
                       metadata={'identity_unverified':True,'navigation_only':True}) for f,a,b in spans]
    if all(refs):
        return found[0],refs


def key_answer(engine,packet,path,name,parameter,match,deadline):
    from .javascript_parameters import _render_route
    from .response_view import answer_context
    runtime = engine.index.tree_sitter
    stmt,cls,target = match
    result = add_key_witness(packet,path,stmt,cls,runtime,deadline,target)
    if not result or result[0][0][1]!=target or packet.omitted:
        return
    route,refs = result
    data = answer_context({'data':{'path':path,'snippets':packet.snippets},'error':None},
                          engine.workspace,compact=False)['data']
    sources = data['sources']
    markers = {row['claim_id']:src['citation'] for row,src in zip(packet.snippets,sources.values(),strict=True)}
    def cite(items):
        return ' '.join(markers[k] for k in dict.fromkeys(items))
    key,call = (node.text.decode() for _,node in route[-2:])
    if not key.isprintable() or not call.isprintable() or len(key)+len(call)>420:
        return
    for src in sources.values():
        src['parameter_flow_witness'] = True
    text = (f'找到一条候选传参路径：`` {key} `` → `{call}`。{cite(refs[-2:])}\n'
            f'按接收者的类型和导入，`{_name(route[3][1])}` 将这个键原样传给 `{name}` 的 `{parameter}` 参数。'
            f'{cite(refs[:4])}\n接收者依据：{cite(refs[4:-2])}\n')
    return _render_route(engine,data,sources,text)

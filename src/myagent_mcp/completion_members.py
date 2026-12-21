"""Bounded lexical method/module directories, without binding inference."""
from collections import Counter
import json
import time


def documented_peers(packet, path, target, candidates, deadline):
    """For a missing read_group, a documented 'item' can suggest read_item."""
    import ast
    import re
    from .python_binding_dependencies import _catalog

    prefix = re.match(r'_*[a-zA-Z]{3,}_', target['name'])
    if not prefix or deadline is None:
        return {}
    prefix = prefix.group()
    catalog, _ = _catalog(packet, path, deadline)
    if not catalog:
        return {}
    definitions = catalog['definitions']
    fn = definitions.get(target['name'])
    if (not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or fn.lineno != target['start_line']
            or fn.end_lineno != target['end_line'] or len(fn.body) != 2 or not ast.get_docstring(fn, clean=False)):
        return {}

    def first_arg(node):
        args = node.args.posonlyargs or node.args.args
        if args:
            try:
                return ast.dump(args[0])
            except RecursionError:
                return None

    signature = first_arg(fn)
    if not signature:
        return {}
    doc = fn.body[0]
    lines = packet.files[path][1]
    words = {}
    if len(doc.value.value) > 24000:
        return {}
    literal = set(re.findall(r'\b\w{3,}\b', doc.value.value))
    for line in range(doc.lineno, min(doc.end_lineno + 1, doc.lineno + 60)):
        if len(lines[line-1]) > 400:
            continue
        for word in literal.intersection(re.findall(r'\b\w{3,}\b', lines[line-1])):
            words.setdefault(word, line)
    found = {}
    for row in candidates:
        if time.monotonic() >= deadline:
            break
        name = row['name']
        if not name.startswith(prefix) or name[len(prefix):] not in words:
            continue
        peer = definitions.get(name)
        if (isinstance(peer, type(fn)) and peer.lineno == row['start_line'] and peer.end_lineno == row['end_line']
                and not peer.decorator_list and first_arg(peer) == signature):
            found[row['qualified_name']] = words[name[len(prefix):]]
    return found


def add_completion_members(packet, path, target, declarations, flow, *, deadline, enabled):
    site = flow.get('completion_site')
    if (not enabled or not site or not path.endswith('.py') or not target
            or target.get('kind') != 'method' or time.monotonic() >= deadline):
        return
    owner = target['qualified_name'].rsplit('.', 1)[0]
    members = [row for row in declarations if row.get('kind') == 'method'
        and row['qualified_name'].rsplit('.', 1)[0] == owner
        and row['qualified_name'] != target['qualified_name']
        and str(row.get('provenance', '')).startswith('python-ast')]
    _add_directory(packet, path, members, site, owner, 'owner_members', deadline=deadline)


def add_completion_module_functions(packet, path, target, declarations, flow, *, deadline, enabled):
    site = flow.get('completion_site')
    if not enabled or not site or not target or not path.endswith(('.py', '.go')) or time.monotonic() >= deadline:
        return
    _, lines = packet.read(path)
    # Existing AST declarations plus unindented source identify direct module
    # functions. Nested/conditional defs, methods and imports are not inferred.
    members = [row for row in declarations if row.get('kind') == 'function'
        and row['qualified_name'] != target['qualified_name']
        and 1 <= int(row['start_line']) <= len(lines)
        and ((path.endswith('.py')
              and str(row.get('provenance', '')).startswith('python-ast')
              and lines[int(row['start_line']) - 1].startswith(('def ', 'async def ')))
             or (path.endswith('.go') and row.get('source_extent') == 'go-function-declaration'
                 and not row.get('receiver_type')))]
    _add_directory(packet, path, members, site, path, 'module_functions', deadline=deadline)
    if path.endswith('.py') and 'module_functions' in site:
        _matching_returns(packet, path, target, site['module_functions'], deadline)


def _matching_returns(packet, path, target, directory, deadline):
    """Keep only signatures whose declared result occurs in the requested return type."""
    import ast, builtins
    from .source_answer import _signature
    _, lines = packet.files[path]
    def header(row):
        first = int(row['line'])
        result = _signature([f'{i}: {lines[i-1]}' for i in range(first,min(first+10,len(lines)+1))],row['name'])
        if result and len(result[1])<=320:
            fn = ast.parse(result[1].lstrip()+' pass').body[0]
            if isinstance(fn,ast.FunctionDef) and fn.returns:
                return result[1],fn.returns
    signature = header({'line':target['start_line'],'name':target['name']})
    if not signature:
        return
    names = {n.id for n in ast.walk(signature[1]) if isinstance(n,ast.Name) and n.id not in vars(builtins)}
    if not names:
        return
    matches = []
    for row in directory['members']:
        if len(matches)>=4 or time.monotonic()>=deadline:
            break
        item = header(row)
        if (item and isinstance(item[1],ast.Name) and item[1].id in names
                and len(item[0])+1 <= packet.remaining):
            matches.append({'line':row['line'],'header':item[0]})
            packet.remaining -= len(item[0])+1
    if matches:
        directory['matching_return_annotations'] = matches


def _add_directory(packet, path, members, site, owner, key, *, deadline, names_only=False):
    if not members:
        return
    module_level = key == 'module_functions'
    # Current-source Go discoveries and indexed rows may use different module
    # prefixes. A duplicate package function spelling is still ambiguous.
    identity = 'name' if module_level else 'qualified_name'
    counts = Counter(row[identity] for row in members)
    digest, lines = packet.read(path)
    rows, source_cost, encoded_cost = [], 0, 0
    compact = names_only or module_level or len(members) > 12
    budget = min(1600 if module_level else 4000 if compact else 1600, packet.remaining // 4)
    next_line = None
    for row in sorted(members, key=lambda member: member['start_line']):
        if time.monotonic() >= deadline or len(rows) == 128:
            next_line = int(row['start_line'])
            break
        if counts[row[identity]] != 1:
            continue
        line = int(row['start_line'])
        if not 1 <= line <= len(lines):
            continue
        first = lines[line - 1]
        # No generated signatures: even a multiline header is one verbatim line.
        go_function = (module_level and path.endswith('.go')
                       and row.get('source_extent') == 'go-function-declaration')
        if not names_only and not go_function and not first.lstrip().startswith(('def ', 'async def ')):
            continue
        item = {'name': row['name'], 'line': line}
        if not compact:
            item['source'] = first
        cost = len(f'{line}: {row["name"] if compact else first}') + 1
        encoded = len(json.dumps(item, ensure_ascii=False, separators=(',', ':')).encode('utf8'))
        if cost > 300 or source_cost + cost > budget or encoded_cost + encoded > (6000 if compact else 2400):
            next_line = line
            break
        rows.append(item)
        source_cost += cost
        encoded_cost += encoded
    if not rows:
        return
    # These exact source lines use the same packet budget and final file hash
    # validation as snippets; the directory does not reread or import the class.
    packet.remaining -= source_cost
    site[key] = {'file_path': path, 'file_hash': digest, 'owner': owner,
        'members': rows, 'omitted_declarations': len(members) - len(rows),
        'representation': 'name_and_line' if compact else 'first_signature_line',
        'signature_included': not compact,
        'next': {'tool': 'code_context', 'path': path, 'line': next_line,
                 'mode': 'range', 'max_related': 0, 'expected_source_sha256': digest} if next_line else None,
        'exhaustive': False, 'navigation_only': True, 'identity_unverified': True,
        'body_included': False, 'header_may_be_partial': True,
        'usage': ('Direct module function names and locations only; methods, imports, conditional and nested '
                  'declarations are excluded. Not required dependencies. ' if module_level else
                  'Names and locations in the same lexical class, not required dependencies. ') + 'Compact directories omit '
                 'signatures to include more members within the shared text budget. '
                 'Use code_context with this path, a relevant member line, mode=source and max_related=0 '
                 'to inspect its body before reuse. Decorators, complete signatures, inheritance, '
                 'runtime binding and applicability are not established by this directory.'}

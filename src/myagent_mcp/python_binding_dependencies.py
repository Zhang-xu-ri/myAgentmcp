"""Unevaluated, bounded Python module declarations behind displayed source."""
from __future__ import annotations

import ast
from collections import Counter, deque
from pathlib import PurePosixPath
import time


def _bound(node):
    if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
        return [node.id]
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return [a.asname or (a.name.split('.')[0] if isinstance(node, ast.Import) else a.name) for a in node.names]
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, ast.arg):
        return [node.arg]
    if isinstance(node, ast.ExceptHandler) and node.name:
        return [node.name]
    if isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
        return [node.name]
    if isinstance(node, ast.MatchMapping) and node.rest:
        return [node.rest]
    return []


def _catalog(packet, path, deadline):
    cached = getattr(packet, '_python_binding_catalogs', {})
    if path in cached:
        return cached[path]
    source = packet.texts[path]
    if len(source.encode('utf-8')) > 256000:
        return None, 'parse_size_budget'
    if time.monotonic() >= deadline:
        return None, 'time_budget'
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return None, 'syntax_error'
    parents, nodes, pending = {}, [], [tree]
    while pending:
        if len(nodes) >= 20000 or time.monotonic() >= deadline:
            return None, 'time_or_node_budget'
        node = pending.pop()
        nodes.append(node)
        children = list(ast.iter_child_nodes(node))
        parents.update((child, node) for child in children)
        pending.extend(children)
    definitions = {}
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = _bound(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [n.id for n in targets if isinstance(n, ast.Name)]
        else:
            names = []
        for name in names:
            definitions.setdefault(name, []).append(node)
    counts, pending = Counter(), list(tree.body)
    while pending:
        node = pending.pop()
        counts.update(_bound(node))
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            pending.extend(ast.iter_child_nodes(node))
    if counts['*']:
        return None, 'wildcard_import_unresolved'
    unique = {name: values[0] for name, values in definitions.items() if len(values) == 1 and counts[name] == 1}
    provenance = None
    for name, values in definitions.items():
        if (len(values)<2 or counts[name]!=len(values) or
                not all(isinstance(v,(ast.FunctionDef,ast.AsyncFunctionDef)) for v in values)):
            continue
        from myagent.symbol_identity import python_overload_provenance, OVERLOAD, IMPLEMENTATION
        if provenance is None:
            provenance = python_overload_provenance(tree)
        if (not values[-1].decorator_list and provenance.get(values[-1].lineno)==IMPLEMENTATION
                and all(provenance.get(v.lineno)==OVERLOAD for v in values[:-1])):
            unique[name] = values[-1]
    result = ({'tree': tree, 'nodes': nodes, 'parents': parents, 'definitions': unique, 'bound_names': set(counts),
               'ambiguous': set(definitions) - unique.keys()}, 'bounded')
    cached[path] = result
    packet._python_binding_catalogs = cached
    return result


def find_python_constant(packet, path, symbol, deadline):
    catalog, _ = _catalog(packet, path, deadline)
    if catalog is None:
        return None
    name = symbol.rsplit('.', 1)[-1]
    qualified = PurePosixPath(path).with_suffix('').as_posix().replace('/', '.') + '.' + name
    if symbol != name and symbol != qualified and not qualified.endswith('.' + symbol):
        return None
    node = catalog['definitions'].get(name)
    if not isinstance(node, (ast.Assign, ast.AnnAssign)):
        return None
    return {'name': name, 'qualified_name': qualified, 'kind': 'constant', 'file_path': path,
            'start_line': node.lineno, 'end_line': node.end_lineno, 'file_hash': packet.files[path][0],
            'provenance': 'python-ast-module-binding', 'navigation_only': True, 'identity_unverified': True,
            'interpretation': 'Unique unconditional module assignment syntax. Unevaluated source, not a runtime value or graph identity.'}


def _loads(node, catalog, *, visible=None):
    # Over-approximate shadowing rather than assigning a local spelling to a
    # module declaration. Closures/type parameters are not resolved here.
    shadowed = {name for child in ast.walk(node) for name in _bound(child)}
    parent = catalog['parents'].get(node)
    children = (child for statement in node.body for child in ast.walk(statement)) if (
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and isinstance(parent, ast.ClassDef)) else ast.walk(node)
    result = {}
    for child in children:
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load) and child.id not in shadowed:
            current, annotation = child, False
            while current in catalog['parents']:
                parent = catalog['parents'][current]
                if ((isinstance(parent, (ast.AnnAssign, ast.arg)) and parent.annotation is current)
                        or (isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)) and parent.returns is current)):
                    annotation = True
                    break
                current = parent
            if annotation:
                continue
            if visible is None or any(first <= child.lineno <= last for first, last in visible):
                result.setdefault(child.id, set()).add(child.lineno)
    return result


def add_python_dependencies(packet, path, target, *, deadline, limit, visible_ranges=None, max_chars=2400):
    result = {'status': 'unavailable', 'items': [], 'exhaustive': False, 'omitted': 0,
              'interpretation': 'Same-file value-name declarations behind displayed target source and bounded initializer/helper dependencies. '
                'source_read_complete covers definition text only, not its upstream dependencies, runtime value or call binding. '
                'Follow next for unread definitions relevant to the answer. Imports remain external and unverified. '
                'Type annotations and signature-only excerpts are not expanded. '
                'max_related=0 adds no dependency excerpts; it still reports unread locations.'}
    catalog, status = _catalog(packet, path, deadline)
    if catalog is None:
        return {**result, 'status': status}
    targets = [node for node in catalog['nodes'] if getattr(node, 'lineno', 0) >= target['start_line']
               and getattr(node, 'end_lineno', None) == target['end_line']
               and (getattr(node, 'name', None) == target['name'] or node is catalog['definitions'].get(target['name']))]
    if len(targets) != 1:
        return {**result, 'status': 'target_unresolved'}
    node = targets[0]
    owner = catalog['parents'][node]
    while owner is not catalog['tree']:
        if not isinstance(owner, ast.ClassDef) or getattr(owner, 'type_params', ()):
            return {**result, 'status': 'nested_scope_unresolved'}
        owner = catalog['parents'][owner]
    if getattr(node, 'type_params', ()):
        return {**result, 'status': 'type_parameter_scope_unresolved'}
    visible = (visible_ranges if visible_ranges is not None else
               [(s['line'], s['end_line']) for s in packet.snippets if s['file_path'] == path
                and s.get('role') == 'target'])
    used = _loads(node, catalog, visible=visible)
    definitions = catalog['definitions']
    pending = deque((name, 0, target['name'], sorted(lines)) for name, lines in sorted(used.items(), key=lambda item: (min(item[1]), item[0]))
                    if name in definitions or name in catalog['ambiguous'])
    seen, available = {target['name']}, []
    while pending:
        if time.monotonic() >= deadline:
            result.update(status='time_budget', omitted=len(pending))
            break
        name, depth, via, use_lines = pending.popleft()
        if name in seen:
            continue
        if len(available) >= 8:
            result['omitted'] += 1 + len(pending)
            break
        seen.add(name)
        declaration = definitions.get(name)
        if declaration is None:
            available.append({'name': name, 'status': 'ambiguous', 'via': via, 'use_lines': use_lines[:3]})
            continue
        deps = _loads(declaration, catalog) if not isinstance(declaration, (ast.Import, ast.ImportFrom)) else {}
        deps = {n: lines for n, lines in deps.items() if n in definitions or n in catalog['ambiguous']}
        available.append({'name': name, 'node': declaration, 'depth': depth, 'via': via,
                          'use_lines': use_lines[:3], 'upstream_names': list(deps)[:8]})
        if depth < 2:
            pending.extend((n, depth + 1, name, sorted(lines)) for n, lines in deps.items())
        elif deps:
            result['omitted'] += len(deps)
    digest = packet.files[path][0]
    module = PurePosixPath(path).with_suffix('').as_posix().replace('/', '.')
    budget = min(max_chars, packet.remaining // 2) if limit else 0
    added = 0
    for entry in available:
        declaration = entry.pop('node', None)
        if declaration is None:
            result['items'].append(entry)
            continue
        first, last = declaration.lineno, declaration.end_lineno
        def complete():
            cursor = first
            for start, stop in sorted((s['line'], s['end_line']) for s in packet.snippets if s['file_path'] == path):
                if start > cursor:
                    break
                cursor = max(cursor, stop + 1)
            return cursor > last
        if not complete() and budget > 0 and added < min(limit, 4):
            before = packet.remaining
            ref = packet.add(path, first, last, role='module_binding_dependency', expected_hash=digest,
                max_chars=budget, metadata={'binding_names': [entry['name']], 'navigation_only': True,
                                           'identity_unverified': True})
            budget -= before - packet.remaining
            added += bool(ref)
        is_import = isinstance(declaration, (ast.Import, ast.ImportFrom))
        followup = {'tool': 'code_context', 'path': path, 'line': first,
                    'mode': 'range' if is_import else 'source', 'max_chars': 6000,
                    'max_related': 0 if is_import else 4, 'include_tests': False,
                    'expected_source_sha256': digest}
        if not is_import:
            followup['symbol'] = module + '.' + entry['name']
        read = complete()
        result['items'].append({**entry, 'file_path': path, 'line': first, 'end_line': last,
            'file_hash': digest, 'source_read_complete': read, 'external_import': is_import,
            'navigation_only': True, 'identity_unverified': True, 'next': None if read else followup})
    result['unread'] = sum(not item.get('source_read_complete', False) for item in result['items'])
    return {**result, 'status': result['status'] if result['status'] == 'time_budget' else 'bounded'}

"""Unevaluated parameter constants imported from the already requested source file."""
import ast
from pathlib import PurePosixPath
import time


def add_parameter_imports(packet, source_paths, setup, *, test_path, test_hash,
                          selector, import_snippet, deadline, budget):
    witness = next(row for row in packet.snippets if row['claim_id'] == import_snippet)
    if not witness['line'] <= setup['line'] <= setup['end_line'] <= witness['end_line']:
        return [], 0
    candidates = []
    for path in list(source_paths)[:4]:
        if PurePosixPath(path).suffix != '.py':
            continue
        module = path[:-3].replace('/', '.')
        if module.endswith('.__init__'):
            module = module[:-9]
        spellings = {module, module[4:]} if module.startswith('src.') else {module}
        if setup['import_module'] in spellings:
            candidates.append(path)
    if len(set(candidates)) != 1 or time.monotonic() >= deadline:
        return [], 0
    path = candidates[0]
    digest, lines = packet.read(path)
    source = packet.texts[path]
    if len(source.encode('utf8')) > 256000:
        return [], 0
    try:
        tree = ast.parse(source)
    except (ValueError, SyntaxError, RecursionError):
        return [], 0
    wanted = set(setup['imported_names'].values())
    definitions, counts = {}, {}
    for statement in tree.body:
        if isinstance(statement, (ast.Assign, ast.AnnAssign)) and statement.value is not None:
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id in wanted:
                    definitions.setdefault(target.id, []).append(statement)
    pending, visits = list(tree.body), 0
    while pending:
        visits += 1
        if visits > 20000 or time.monotonic() >= deadline:
            return [], 0
        node = pending.pop()
        names = []
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names = [node.id]
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.asname or alias.name.split('.')[0] for alias in node.names]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = [node.name]
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names = [node.name]
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            names = [node.name]
        elif isinstance(node, ast.MatchMapping) and node.rest:
            names = [node.rest]
        for name in names:
            counts[name] = counts.get(name, 0) + 1
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            pending.extend(ast.iter_child_nodes(node))
    if '*' in counts:
        return [], 0
    start_budget = packet.remaining
    snippets = []
    for name in sorted(wanted)[:4]:
        nodes = definitions.get(name, [])
        if len(nodes) != 1 or counts.get(name) != 1 or time.monotonic() >= deadline:
            continue
        node = nodes[0]
        cost = sum(len(f'{line}: {lines[line-1]}') + 1 for line in range(node.lineno, node.end_lineno+1))
        if cost > min(budget - (start_budget - packet.remaining), packet.remaining):
            continue
        ref = packet.add(path, node.lineno, node.end_lineno, role='test_parameter_import',
            expected_hash=digest, max_chars=cost, metadata={
                'binding_names':[name], 'test_selector':selector, 'executed':False,
                'navigation_only':True, 'identity_unverified':True,
                'import_context':{'file_path':test_path, 'line':setup['line'], 'end_line':setup['end_line'],
                    'file_hash':test_hash, 'specifier':setup['import_module'], 'snippet_id':import_snippet},
                'interpretation':'Current assignment in the requested source module matching this test import. '
                    'Initializer and parameter expression are not executed; runtime import resolution, '
                    'rebinding and applicability to the unfinished function are unverified.'})
        if ref:
            snippets.append(ref)
    return snippets, start_budget - packet.remaining

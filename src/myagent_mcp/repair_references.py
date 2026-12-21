"""Reuse the bounded caller-source prefetch in the coding handoff."""
import ast
from hashlib import sha256
import re

from .response_view import answer_context
from .prompt_references import preload_references


def add_attribute_evidence(workspace, data):
    """Attach hash-matched initialization and defaulting examples to method evidence."""
    path = data['path']
    clauses = (data.get('task_requirements') or {}).get('clauses', [])
    if not path.endswith('.py'):
        return
    words = set(re.findall(r'\w+', ' '.join(row['quote'] for row in clauses).casefold()))
    expected = next((s['file_hash'] for s in data['snippets'] if s['file_path'] == path), None)
    _, file = workspace.require_readable(path)
    with file.open('rb') as stream:
        raw = stream.read(256001)
    if len(raw) > 256000 or sha256(raw).hexdigest() != expected:
        return
    try:
        source = raw.decode('utf-8-sig')
        tree = ast.parse(source)
    except (ValueError, SyntaxError, RecursionError):
        return
    lines = source.replace('\r\n', '\n').replace('\r', '\n').split('\n')
    target = (data.get('target_symbol') or '').split('.')
    if len(target) >= 2 and target[-1] != '__init__':
        owners = [cls for cls in ast.walk(tree) if isinstance(cls, ast.ClassDef) and cls.name == target[-2]
                  and any(isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name == target[-1]
                          for m in cls.body)]
        if len(owners) == 1:
            constructors = [m for m in owners[0].body if isinstance(m, ast.FunctionDef) and m.name == '__init__']
            if len(constructors) == 1:
                writes = _initializer_writes(constructors[0], lines)
                if writes:
                    data['initializer_writes'] = {'file_path': path, 'file_hash': expected, 'owner': target[-2],
                        'writes': writes, 'scope': 'Selected source lines in lexical order. Check initialization before '
                        'fallible calls and state on exceptional exits as well as success. Runtime paths are unverified.'}
    if not words:
        return
    examples = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.If) or not isinstance(node.body[0], ast.Assign):
            continue
        assignment = node.body[0]
        target = assignment.targets[0]
        if (len(assignment.targets) != 1 or not isinstance(target, ast.Attribute)
                or target.attr.casefold() not in words or assignment.end_lineno - node.lineno > 5):
            continue
        test = node.test
        terms = test.values if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And) else [test]
        if not any(isinstance(term, ast.Compare) and len(term.ops) == 1 and isinstance(term.ops[0], ast.Is)
                   and isinstance(term.comparators[0], ast.Constant) and term.comparators[0].value is None
                   and isinstance(term.left, ast.Attribute) and term.left.attr == target.attr
                   and ast.dump(term.left.value) == ast.dump(target.value) for term in terms):
            continue
        excerpt = '\n'.join(lines[node.lineno-1:assignment.end_lineno])
        if len(excerpt) <= 480:
            examples.append({'file_path': path, 'file_hash': expected, 'line': node.lineno,
                             'end_line': assignment.end_lineno, 'attribute': target.attr, 'text': excerpt})
        if len(examples) == 3:
            break
    if examples:
        data['attribute_defaults'] = examples


def _initializer_writes(method, lines):
    args = [*method.args.posonlyargs, *method.args.args]
    if not args:
        return []
    writes = []
    pending = list(reversed(method.body))
    while pending and len(writes) < 8:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        pending.extend(reversed(list(ast.iter_child_nodes(node))))
        if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
            continue
        target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
        if (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                and target.value.id == args[0].arg and node.end_lineno - node.lineno < 4):
            text = '\n'.join(lines[node.lineno-1:node.end_lineno])
            if len(text) <= 240:
                writes.append({'line': node.lineno, 'end_line': node.end_lineno, 'text': text})
    return sorted(writes, key=lambda row: row['line'])


def preload_repair_references(engine, data):
    # Build source identities from already-read snippets, without reading the
    # target again. The shared prefetch owns its usual guard/budgets/hash checks.
    original = answer_context({'data': data, 'error': None}, engine.workspace,
                              compact=False)['data']['sources']
    packet = {'path': data['path'], 'target_symbol': data.get('target_symbol'),
              'sources': dict(original)}
    result = preload_references(engine, packet)
    if result['status'] == 'source_changed':
        return result
    if result['status'] != 'bounded':
        return result
    # Keep one copy of each existing excerpt. Stable IDs attached to original
    # snippets let reference rows reuse them without duplicating source text.
    for snippet in data.get('snippets', ()):
        ids = [key for key, source in original.items()
               if source['file_path'] == snippet['file_path']
               and source['file_hash'] == snippet['file_hash']
               and source['line'] == snippet['line'] and source['end_line'] == snippet['end_line']]
        if len(ids) == 1:
            snippet['source_id'] = ids[0]
    result['sources'] = {key: source for key, source in packet['sources'].items()
                         if key not in original}
    result['source_lookup'] = 'sources entries or existing packet snippets matched by source_id'
    return result

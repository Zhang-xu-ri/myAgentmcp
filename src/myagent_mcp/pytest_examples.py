"""Bounded collection-time parameter witnesses embedded in the pytest subprocess."""

SERIAL_MARKERS = '''
class SerialMarkers:
    def pytest_configure(self, config):
        # Autoload is disabled. Keep the declared scheduling mark valid while
        # running serially, without suppressing unrelated collection warnings.
        path = getattr(config, 'inipath', None)
        if path is None or path.name != 'pyproject.toml':
            return
        try:
            import tomllib
        except ImportError:
            return
        import re
        with path.open('rb') as stream:
            groups = tomllib.load(stream).get('dependency-groups', {})
        if isinstance(groups, dict) and any(isinstance(dep, str) and
               re.match(r'(?i)^pytest[-_.]run[-_.]parallel(?![a-z0-9_.-])', dep)
               for group in groups.values() if isinstance(group, list) for dep in group):
            config.addinivalue_line('markers', 'thread_unsafe: requires serial execution')
'''

RUNNER_SUPPORT = '''
import ast
import functools
import pathlib

@functools.lru_cache(maxsize=2)
def declared_functions(relative):
    # This cache lives only in one disposable pytest subprocess. Reuse the
    # bounded source parse across functions, never across verification runs.
    path = pathlib.Path(relative)
    if path.is_absolute() or '..' in path.parts or path.suffix != '.py':
        return ()
    try:
        if path.stat().st_size > 256000: return ()
        with path.open('rb') as source:
            data = source.read(256001)
        if len(data) > 256000: return ()
        tree = ast.parse(data)
    except (ValueError, SyntaxError, OSError, RecursionError):
        return ()
    return tuple(n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))

@functools.lru_cache(maxsize=12)
def declared_rows(relative, line, test_name):
    functions = [n for n in declared_functions(relative)
                 if n.name == test_name and min([n.lineno, *[d.lineno for d in n.decorator_list]]) <= line <= n.lineno]
    if len(functions) != 1: return {}
    marks = [d for d in functions[0].decorator_list if isinstance(d, ast.Call) and
             isinstance(d.func, ast.Attribute) and d.func.attr == 'parametrize']
    if len(marks) != 1 or len(marks[0].args) != 2: return {}
    names, rows = marks[0].args
    if not (isinstance(names, ast.Constant) and type(names.value) is str
            and isinstance(rows, (ast.List, ast.Tuple))): return {}
    names = [name.strip() for name in names.value.split(',')]
    if len(names) > 8 or not all(name.isidentifier() for name in names): return {}
    table = {}
    for index, row in enumerate(rows.elts[:512]):
        nodes = [row] if len(names) == 1 else getattr(row, 'elts', [])
        if len(nodes) != len(names): continue
        try:
            values = [parameter_value(ast.literal_eval(node)) for node in nodes]
            labels = {name:ast.unparse(node) for name,node in zip(names,nodes)}
            if len(json.dumps(labels)) <= 1000:
                table[index] = (json.dumps(values), labels, row.lineno, row.end_lineno)
        except (TypeError, ValueError, SyntaxError, RecursionError):
            continue
    return table

def parameter_value(value, depth=0):
    # Never invoke user repr, iterators or serializers to describe a fixture.
    if value is Ellipsis: return {'python_literal': '...'}
    if value is None or type(value) in (bool, int, float, str):
        if type(value) is int and value.bit_length() > 256: raise ValueError()
        if type(value) is str and len(value) > 120: raise ValueError()
        if type(value) is float and not math.isfinite(value): raise ValueError()
        return value
    if depth >= 3 or type(value) not in (dict, list, tuple, set, frozenset) or len(value) > 8:
        raise ValueError()
    if type(value) is dict:
        return {'python_type':'dict', 'entries':[[parameter_value(k, depth+1), parameter_value(v, depth+1)]
                                                for k,v in value.items()]}
    values = [parameter_value(v, depth+1) for v in value]
    if type(value) in (set, frozenset): values.sort(key=lambda v: json.dumps(v, sort_keys=True))
    return {'python_type':type(value).__name__, 'items':values}

def collected_example(item):
    spec = getattr(item, 'callspec', None)
    if spec is None: return None
    rows = declared_rows(item.location[0], item.location[1]+1, getattr(item,'originalname',None))
    for index in set(spec.indices.values()):
        if index not in rows: continue
        encoded, labels, line, end = rows[index]
        if any(name not in spec.params or spec.indices.get(name) != index for name in labels): continue
        try:
            if json.dumps([parameter_value(spec.params[name]) for name in labels]) != encoded: continue
        except ValueError:
            continue
        return {'parameters':labels, 'file_path':pathlib.Path(item.location[0]).as_posix(), 'line':line, 'end_line':end,
                'selector': item.nodeid.split('[')[0], 'phase':'collection_before_test'}

def selected_examples(plugin):
    failed = [name for name in plugin.collected if plugin.rows.get(name) == 'failed']
    examples = {name:plugin.examples[name] for name in failed[:8] if name in plugin.examples}
    passed = [name for name in plugin.collected if plugin.rows.get(name) == 'passed' and name in plugin.examples]
    controls = []
    for name in failed[:8]:
        example = plugin.examples.get(name)
        if not example: continue
        def distance(other):
            left, right = example['parameters'], plugin.examples[other]['parameters']
            return sum(left.get(key) != right.get(key) for key in left.keys() | right.keys())
        peers = [p for p in passed if plugin.examples[p]['selector'] == example['selector']]
        if peers:
            control = min(peers, key=distance)
            if control not in controls: controls.append(control)
        if len(controls) >= 4: break
    examples.update({name:plugin.examples[name] for name in controls})
    return examples, set(controls)
'''

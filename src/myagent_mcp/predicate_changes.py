"""Bounded lexical witnesses for edits to decision conditions."""
import ast
import hashlib
import time
from collections import defaultdict
from pathlib import PurePath


def candidate_predicates(before, candidate, path, runtime=None):
    """Optional bounded source review of the exact staged bytes, never a verdict."""
    if max(len(before), len(candidate)) > 256000:
        return None
    if path.endswith('.py'):
        report = predicate_changes(before, candidate, path)
    elif PurePath(path).suffix.lower() in {'.js', '.mjs', '.cjs', '.jsx', '.ts', '.mts', '.cts', '.tsx'}:
        from difflib import SequenceMatcher
        old, new = before.splitlines(), candidate.splitlines()
        if max(len(old), len(new)) > 2000:
            return None
        changes = [op for op in SequenceMatcher(None, old, new).get_opcodes() if op[0] != 'equal']
        report = javascript_conditions(before, candidate, path, changes, runtime)
    else:
        return None
    if not report or not any(report.get(key) for key in ('changes', 'before', 'candidate')):
        return None
    return {**report, 'file_path':path, 'source_sha256':hashlib.sha256(before).hexdigest(),
            'candidate_file_sha256':hashlib.sha256(candidate).hexdigest(),
            'usage':'Source conditions changed between the pre-edit workspace and this candidate, not HEAD. '
                    'Inspect the listed choices/conditions in the reported bug and unchanged callers. '
                    'This is not a cause attribution or behavioral verdict; executed status covers only the submitted checks.'}


def javascript_conditions(before, candidate, path, opcodes, runtime):
    """Sample if conditions touching edited lines on each side independently."""
    suffix = PurePath(path).suffix.lower()
    language = {'.ts': 'typescript', '.mts': 'typescript', '.cts': 'typescript', '.tsx': 'tsx',
                '.js': 'javascript', '.mjs': 'javascript', '.cjs': 'javascript', '.jsx': 'javascript'}.get(suffix)
    if language is None:
        return None
    report = {'status': 'sampled', 'changes': [], 'before': [], 'candidate': [], 'executed': False, 'exhaustive': False,
              'scope': 'If conditions overlapping edited lines. Each side is sampled independently. '
                       'A shared line may also contain edits outside the condition.'}
    if max(len(before), len(candidate)) > 256000:
        return {**report, 'status': 'size_budget'}
    if not opcodes:
        return report
    if runtime is None or not runtime.can_parse('typescript' if language == 'tsx' else language):
        return {**report, 'status': 'parser_unavailable'}
    try:
        parser = runtime._package.get_parser(language)
    except (RuntimeError, ValueError, LookupError, OSError):
        return {**report, 'status': 'parser_unavailable'}
    deadline = time.monotonic() + 0.25
    for side, source, offset, kind in [('before', before, 1, 'workspace-bytes'),
                                       ('candidate', candidate, 3, 'candidate-bytes')]:
        # Changed lines are zero-based and half-open in SequenceMatcher.
        changed = {line for op in opcodes for line in range(op[offset], op[offset + 1])}
        if not changed:
            continue
        tree = parser.parse(source)
        if tree.root_node.has_error:
            return {**report, 'status': 'unparsed'}
        digest = hashlib.sha256(source).hexdigest()
        pending = [tree.root_node]
        while pending:
            if time.monotonic() >= deadline:
                return {**report, 'status': 'time_budget'}
            node = pending.pop()
            if node.type == 'if_statement':
                condition = node.child_by_field_name('condition')
                if condition is not None and condition.end_byte - condition.start_byte <= 480:
                    first, last = condition.start_point.row, condition.end_point.row
                    if any(n in changed for n in range(first, last + 1)):
                        report[side].append({'file_path': path, 'line': first + 1, 'end_line': last + 1,
                            'source': source[condition.start_byte:condition.end_byte].decode('utf8'),
                            'file_hash': digest, 'provenance': kind + ':' + digest})
                        if len(report[side]) == 4:
                            break
            pending.extend(reversed(node.named_children))
    return report


def predicate_changes(before: bytes, after: bytes, path: str) -> dict:
    result = {'status': 'unsupported_language', 'changes': [], 'exhaustive': False,
              'executed': False, 'scope': 'Python positive equality/membership syntax only; not runtime equivalence.'}
    if not path.endswith('.py'):
        return result
    deadline = time.monotonic() + 0.2

    def spelling(node):
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            base = spelling(node.value)
            return base + '.' + node.attr if base else None
        return None

    def choice(node):
        if isinstance(node, ast.Constant) and type(node.value) in (str, int, float, bool, type(None)):
            return ast.unparse(node)
        return spelling(node)

    def selection(node):
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            parts = [selection(child) for child in node.values]
            if parts and all(parts) and len({p[0] for p in parts}) == 1:
                return parts[0][0], set().union(*(p[1] for p in parts))
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            subject = spelling(node.left)
            op, rhs = node.ops[0], node.comparators[0]
            values = (rhs.elts if isinstance(op, ast.In) and isinstance(rhs, (ast.Tuple, ast.List, ast.Set))
                      else [rhs] if isinstance(op, (ast.Is, ast.Eq)) else [])
            labels = [choice(v) for v in values]
            if subject and labels and all(labels) and len(labels) <= 16:
                return subject, set(labels)
        return None

    def collect(source):
        tree = ast.parse(source)
        pending, found, count = [(tree, ())], defaultdict(list), 0
        while pending:
            count += 1
            if count > 30000 or time.monotonic() >= deadline:
                raise TimeoutError
            node, owner = pending.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                owner = (*owner, node.name)
            match = selection(node)
            if match:
                text = ast.get_source_segment(source, node) or ''
                if len(text) <= 1200 and all(len(v) <= 120 for v in match[1]):
                    found[(owner, match[0])].append((match[1], node.lineno, text))
                # Count the outer disjunction once, rather than each leaf.
                continue
            pending.extend((child, owner) for child in ast.iter_child_nodes(node))
        return found

    try:
        old = collect(before.decode('utf8'))
        new = collect(after.decode('utf8'))
    except (SyntaxError, ValueError, UnicodeError, RecursionError):
        return {**result, 'status': 'unparsed'}
    except TimeoutError:
        return {**result, 'status': 'budget_exceeded'}
    for key, left in old.items():
        right = new.get(key, [])
        if len(left) != 1 or len(right) != 1 or left[0][0] == right[0][0]:
            continue
        lvalues, lline, ltext = left[0]
        rvalues, rline, rtext = right[0]
        result['changes'].append({
            'owner': '.'.join(key[0]), 'subject': key[1],
            'added_choices': sorted(rvalues - lvalues), 'removed_choices': sorted(lvalues - rvalues),
            'before': {'file_path': path, 'line': lline, 'source': ltext,
                       'file_hash': hashlib.sha256(before).hexdigest(), 'source_kind': 'workspace_before_edit',
                       'provenance': 'workspace-bytes:' + hashlib.sha256(before).hexdigest()},
            'candidate': {'file_path': path, 'line': rline, 'source': rtext,
                          'file_hash': hashlib.sha256(after).hexdigest(), 'source_kind': 'proposed_candidate',
                          'provenance': 'candidate-bytes:' + hashlib.sha256(after).hexdigest()},
        })
        if len(result['changes']) >= 4:
            break
    return {**result, 'status': 'sampled',
            'interpretation': 'These predicates list different choices in the same lexical owner. This is not a verdict that the change is wrong. Check newly listed and removed choices both in the reported failure and in unchanged calling contexts. Preserve expected outputs from the task or a justified baseline; a passing reproduction alone does not establish compatibility.'}

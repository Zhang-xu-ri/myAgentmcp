"""Find incompatible literal predicates and preservation snapshots, without execution.

Only static paths and necessary equality conjuncts are understood. Aliases, calls,
dynamic keys and disjunction alternatives are not inferred. This checks the
caller's declarations, not the meaning or correctness of natural-language tasks.
"""
from __future__ import annotations

import ast
import json
import math


_MISSING = object()


def _parse(expression, suffix, runtime):
    if suffix == '.py':
        try:
            root = ast.parse(expression, mode='eval').body
        except (SyntaxError, ValueError, RecursionError):
            return None
        nodes = list(ast.walk(root))
        allowed = (ast.BoolOp, ast.And, ast.Or, ast.Compare, ast.Eq, ast.NotEq,
                   ast.Is, ast.IsNot, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
                   ast.UnaryOp, ast.Not, ast.USub, ast.UAdd, ast.Name,
                   ast.Load, ast.Subscript, ast.Constant)
        if len(nodes) > 1000 or any(not isinstance(n, allowed) for n in nodes):
            return None

        def path(n, depth=0):
            if depth > 8:
                return None
            if isinstance(n, ast.Name):
                return n.id, ()
            if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant):
                base = path(n.value, depth + 1)
                key = n.slice.value
                if base and type(key) in (str, int) and not (type(key) is int and key < 0):
                    return base[0], (*base[1], key)
            return None

        def literal(n):
            if isinstance(n, ast.Constant) and type(n.value) in (str, int, float, bool, type(None)):
                return n.value
            return _MISSING

        def terms(n):
            if isinstance(n, ast.BoolOp) and isinstance(n.op, ast.And):
                return [pair for child in n.values for pair in terms(child)]
            if isinstance(n, ast.Compare) and len(n.ops) == 1 and isinstance(n.ops[0], ast.Eq):
                return [(n.left, n.comparators[0]), (n.comparators[0], n.left)]
            return []
    else:
        if runtime is None or not runtime.can_parse('javascript'):
            return None
        raw = ('(' + expression + '\n)').encode('utf-8')
        root = runtime._package.get_parser('javascript').parse(raw).root_node
        stack, count = [root], 0
        allowed = {'program', 'expression_statement', 'parenthesized_expression',
                   'binary_expression', 'unary_expression', 'identifier', 'member_expression',
                   'subscript_expression', 'property_identifier', 'string', 'string_fragment',
                   'number', 'true', 'false', 'null'}
        while stack:
            node = stack.pop(); count += 1
            if count > 1000 or node.type not in allowed or node.has_error:
                return None
            if node.type == 'unary_expression':
                operator = node.child_by_field_name('operator')
                if operator is None or raw[operator.start_byte:operator.end_byte] != b'!':
                    return None
            stack.extend(node.named_children)
        text = lambda n: raw[n.start_byte:n.end_byte].decode('utf-8')

        def unwrap(n):
            while n.type in {'program', 'expression_statement', 'parenthesized_expression'} and len(n.named_children) == 1:
                n = n.named_children[0]
            return n

        def literal(n):
            n = unwrap(n)
            value = text(n)
            if n.type == 'string' and '\\' not in value:
                return value[1:-1]
            if n.type in {'number', 'true', 'false', 'null'}:
                try:
                    return json.loads(value)
                except ValueError:
                    pass
            return _MISSING

        def path(n, depth=0):
            n = unwrap(n)
            if depth > 8:
                return None
            if n.type == 'identifier':
                return text(n), ()
            if n.type in {'member_expression', 'subscript_expression'}:
                base = path(n.child_by_field_name('object'), depth + 1)
                prop = n.child_by_field_name('property') or n.child_by_field_name('index')
                key = text(prop) if prop.type == 'property_identifier' else literal(prop)
                if base and type(key) in (str, int) and not (type(key) is int and key < 0):
                    return base[0], (*base[1], key)
            return None

        def terms(n):
            n = unwrap(n)
            if n.type != 'binary_expression':
                return []
            op = text(n.child_by_field_name('operator'))
            left, right = n.child_by_field_name('left'), n.child_by_field_name('right')
            if op == '&&':
                return terms(left) + terms(right)
            return [(left, right), (right, left)] if op == '===' else []

    return path(root), [(p, value) for left, right in terms(root)
                        if (p := path(left)) is not None and (value := literal(right)) is not _MISSING]


def _at(value, keys):
    for key in keys:
        if type(value) is dict and type(key) is str and key in value:
            value = value[key]
        elif (type(value) is list and str(key).isdecimal() and str(int(key)) == str(key)
              and 0 <= int(key) < len(value)):
            value = value[int(key)]
        else:
            return _MISSING
    return value


def check_conflicts(receipt, runtime):
    inputs = receipt.get('check_inputs', {})
    if not inputs.get('action_source') or receipt.get('status') not in {'passed', 'failed'}:
        return None
    checks = receipt.get('requirement_checks', [])
    suffix = inputs.get('probe_suffix', '.py')
    parsed = {}
    for check in checks:
        try:
            parsed[check['id']] = _parse(check['expression'], suffix, runtime)
        except RecursionError:
            parsed[check['id']] = None
    outcomes = {r['id']: r for r in receipt.get('differences', [])}
    sources = receipt.get('requirement_sources', {})
    rows = []
    for preserve in checks:
        relation = preserve.get('relation')
        declaration = parsed[preserve['id']]
        outcome = outcomes.get(preserve['id'], {})
        snapshot = outcome.get('current')
        if (relation not in {'equal', 'prefix', 'preserves'} or not declaration or not declaration[0]
                or outcome.get('error') or not isinstance(snapshot, dict) or 'before' not in snapshot):
            continue
        base, prefix = declaration[0]
        for predicate in checks:
            if predicate.get('relation') or not parsed[predicate['id']] or outcomes.get(predicate['id'], {}).get('error'):
                continue
            for (root, keys), required in parsed[predicate['id']][1]:
                if root != base or keys[:len(prefix)] != prefix:
                    continue
                tail = keys[len(prefix):]
                old = _at(snapshot['before'], tail)
                if type(old) not in (str, int, float, bool, type(None)) or len(str(old)) > 240 or len(str(required)) > 240:
                    continue
                if any(type(v) is float and not math.isfinite(v) for v in (old, required)):
                    continue
                same = old == required
                if suffix != '.py' and (type(old) is bool) != (type(required) is bool):
                    same = False
                if same:
                    continue
                rows.append({'preservation_check_id': preserve['id'], 'predicate_check_id': predicate['id'],
                    'preservation_target': preserve['expression'][:240],
                    'json_pointer': ''.join('/' + str(k).replace('~', '~0').replace('/', '~1') for k in tail),
                    'preserved_value': old, 'predicate_requires': required,
                    'requirement_source': sources.get(preserve['id']),
                    'predicate_requirement_source': sources.get(predicate['id'])})
                if len(rows) == 8:
                    break
            if len(rows) == 8:
                break
        if len(rows) == 8:
            break
    if not rows:
        return None
    return {'status': 'incompatible_declared_checks', 'conflicts': rows, 'limit': 8,
        'exhaustive': False, 'scope': 'same invocation; static paths and required equality conjuncts; assumes side-effect-free checks',
        'instruction': 'These checks require different final values for the same existing field. '
            'A passing literal predicate does not cancel a preservation failure. Reconcile the predicate '
            'with the exact task clause before repairing or claiming success. This detects incompatible '
            'caller declarations; it does not choose which declaration matches the user requirement.'}

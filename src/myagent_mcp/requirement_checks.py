"""Compile caller-declared boolean checks into the existing probe protocol."""
from __future__ import annotations

import ast
import json
import re
import uuid
from typing import Literal
from typing_extensions import NotRequired, TypedDict
from pydantic import ConfigDict

MAX_REQUIREMENT_CHECKS = 64


class RequirementCheck(TypedDict):
    __pydantic_config__ = ConfigDict(extra='forbid')
    id: str
    requirement: NotRequired[str]
    requirement_id: NotRequired[str]
    expression: str
    relation: NotRequired[Literal['equal', 'prefix', 'preserves']]


def _validate_preservation_expression(row, suffix, runtime):
    """Reject definite predicates; runtime values still validate dynamic expressions."""
    relation = row.get('relation')
    if relation not in {'preserves', 'equal'}:
        return
    invalid = False
    if suffix == '.py':
        node = ast.parse(row['expression'], mode='eval').body
        def scalar(node):
            return (isinstance(node, (ast.Compare, ast.Constant))
                    or isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)
                    or isinstance(node, ast.BoolOp) and all(scalar(child) for child in node.values))
        def predicate(node):
            return (isinstance(node, ast.Compare)
                    or isinstance(node, ast.Constant) and type(node.value) is bool
                    or isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)
                    or isinstance(node, ast.BoolOp) and all(predicate(child) for child in node.values)
                    or isinstance(node, ast.IfExp) and predicate(node.body) and predicate(node.orelse))
        invalid = scalar(node) if relation == 'preserves' else predicate(node)
    elif runtime is not None and runtime.can_parse('javascript'):
        raw = ('(' + row['expression'] + '\n)').encode('utf-8')
        tree = runtime._package.get_parser('javascript').parse(raw)
        if tree.root_node.has_error:
            return  # The existing syntax validator reports malformed input.
        def unwrap(node):
            while node.type in {'program', 'expression_statement', 'parenthesized_expression'} and len(node.named_children) == 1:
                node = node.named_children[0]
            return node
        def scalar(node):
            node = unwrap(node)
            if node.type == 'binary_expression':
                operator = node.child_by_field_name('operator')
                op = raw[operator.start_byte:operator.end_byte] if operator is not None else b''
                if op in {b'&&', b'||', b'??'}:
                    return all(scalar(node.child_by_field_name(key)) for key in ('left', 'right'))
                return True  # Arithmetic, comparison and bitwise expressions produce scalars.
            return node.type in {'unary_expression', 'true', 'false', 'null', 'number', 'string', 'template_string'}
        def predicate(node):
            node = unwrap(node)
            if node.type == 'binary_expression':
                op = node.child_by_field_name('operator')
                op = raw[op.start_byte:op.end_byte] if op is not None else b''
                if op in {b'&&', b'||', b'??'}:
                    return all(predicate(node.child_by_field_name(key)) for key in ('left', 'right'))
                return op in {b'==', b'===', b'!=', b'!==', b'<', b'>', b'<=', b'>=', b'in', b'instanceof'}
            if node.type == 'unary_expression':
                op = node.child_by_field_name('operator')
                return op is not None and raw[op.start_byte:op.end_byte] == b'!'
            if node.type == 'ternary_expression':
                return all(predicate(node.child_by_field_name(key)) for key in ('consequence', 'alternative'))
            return node.type in {'true', 'false'}
        invalid = scalar(tree.root_node) if relation == 'preserves' else predicate(tree.root_node)
    if invalid:
        if relation == 'equal':
            raise ValueError(f"Check {row['id']!r}: relation=equal needs the actual value to preserve, "
                'not a boolean comparison/predicate. This expression would compare two truth values, not its input fields. '
                'Keep the other checks. For preservation select the actual field (including a boolean field) with equal, '
                'or the whole existing object with preserves, around the same action. '
                'For a required output use a boolean predicate WITHOUT relation. Choose from the original task; '
                'do not change the expectation merely to make the check pass.')
        raise ValueError(f"Check {row['id']!r}: relation=preserves needs the existing object/array itself, "
            'not a boolean predicate or scalar expression. Select the object from probe_source and quote '
            'the original preservation clause. Use equal for a scalar field; keep required changes as separate boolean checks.')


def _validate_preservation_action(action, suffix, runtime):
    """Reject provably inert snapshot intervals, without inferring call semantics."""
    inert = False
    if suffix == '.py':
        try:
            tree = ast.parse(action)
        except SyntaxError:
            return  # The syntax validator reports malformed actions.
        inert = all(isinstance(node, ast.Pass) or
                    isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                    for node in tree.body)
    elif runtime is not None and runtime.can_parse('javascript'):
        raw = action.encode('utf-8')
        tree = runtime._package.get_parser('javascript').parse(raw)
        if tree.root_node.has_error:
            return
        pending = [tree.root_node]
        inert = True
        while pending:
            node = pending.pop()
            if node.type in {'program', 'statement_block', 'expression_statement', 'parenthesized_expression'}:
                pending.extend(node.named_children)
            elif node.type in {'comment', 'empty_statement', 'number', 'string', 'true', 'false', 'null'}:
                continue
            elif node.type == 'unary_expression':
                operator = node.child_by_field_name('operator')
                argument = node.child_by_field_name('argument')
                if operator is None or argument is None or raw[operator.start_byte:operator.end_byte] != b'void':
                    inert = False
                    break
                pending.append(argument)  # void update(value) still executes the real call.
            else:
                inert = False
                break
    if inert:
        raise ValueError('Preservation checks require a real action_source; this action contains only no-op '
            'statements or constant expressions. Snapshots taken after a production call in probe_source '
            'cannot verify that call preserved existing values. Keep imports and input construction in '
            'probe_source; move the actual production call into action_source. Retain the original '
            'checks, inputs and task clauses; do not add a dummy call or change expected values to get a pass. '
            'A real call that leaves values unchanged is valid. This is an invalid check, not a production failure.')


def check_input_hints(setup, action, checks, suffix, runtime):
    """Validate syntax without executing setup; expose names, never guess replacements."""
    source = (setup or '') + '\n' + (action or '')
    names, members = set(), set()
    hints = {'status': 'parser_unavailable', 'identifiers': [], 'member_paths': [],
             'scope': 'bounded source syntax only; names may be uninitialized or inaccessible at runtime'}
    if suffix == '.py':
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            raise ValueError(f'probe_source/action_source has invalid Python syntax at line {exc.lineno}: {exc.msg}') from exc
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                names.update(alias.asname or alias.name.split('.')[0] for alias in node.names if alias.name != '*')
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names.update(target.id for target in targets if isinstance(target, ast.Name))
        pending = list(tree.body)
        visited = 0
        while pending and visited < 10000:
            node = pending.pop(); visited += 1
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(node, ast.Attribute):
                text = ast.unparse(node)
                if re.fullmatch(r'[A-Za-z_]\w*(?:\.[A-Za-z_]\w*){1,4}', text):
                    members.add(text)
            pending.extend(ast.iter_child_nodes(node))
    else:
        if runtime is None or not runtime.can_parse('javascript'):
            return hints
        parser = runtime._package.get_parser('javascript')
        for check in checks:
            text = 'async () => (\n' + check['expression'] + '\n)'
            if parser.parse(text.encode('utf-8')).root_node.has_error:
                raise ValueError(f"Check {check['id']!r} has invalid JavaScript expression syntax; fix its expression before execution")
        raw = source.encode('utf-8')
        tree = parser.parse(raw)
        if tree.root_node.has_error:
            raise ValueError('probe_source/action_source has invalid JavaScript syntax; setup and action must be complete code blocks')
        def text(node):
            return raw[node.start_byte:node.end_byte].decode('utf-8') if node is not None else ''
        for node in tree.root_node.named_children:
            if node.type in {'lexical_declaration', 'variable_declaration'}:
                for declaration in node.named_children:
                    name = declaration.child_by_field_name('name')
                    if name is not None and name.type == 'identifier':
                        names.add(text(name))
            elif node.type in {'function_declaration', 'generator_function_declaration', 'class_declaration'}:
                names.add(text(node.child_by_field_name('name')))
        pending = list(tree.root_node.named_children)
        visited = 0
        while pending and visited < 10000:
            node = pending.pop(); visited += 1
            if node.type in {'function_declaration', 'generator_function_declaration', 'function_expression',
                             'generator_function', 'arrow_function', 'class_declaration', 'method_definition'}:
                continue
            if node.type == 'return_statement':
                setup_lines = (setup or '').count('\n') + 1
                line = node.start_point.row + 1
                section = 'probe_source' if line <= setup_lines else 'action_source'
                if section == 'action_source':
                    line -= setup_lines
                raise ValueError(f'{section} line {line}: top-level return is invalid. '
                    'probe_source and action_source are module-level statements, not callbacks; '
                    'there is no implicit actual variable. Declare let actual in probe_source, assign '
                    'actual = ... in action_source, and read it in checks. Keep the original requirements '
                    'and expectations. This is invalid probe code; the candidate has not executed.')
            if node.type == 'member_expression':
                spelling = text(node)
                if re.fullmatch(r'[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*){1,4}', spelling):
                    members.add(spelling)
            pending.extend(node.named_children)
    members = {name for name in members if name.split('.')[0] in names}
    hints.update(status='syntax_checked', identifiers=sorted(names)[:24], member_paths=sorted(members)[:24],
                 truncated=bool(pending) or len(names) > 24 or len(members) > 24)
    return hints


def compile_checks(command, suffix, setup, checks, action=None, *, trace_runtime=None, trace_source_root=None, trace_focus=()):
    """No inference of correct behavior: callers supply clauses and predicates."""
    if not isinstance(checks, list) or not 1 <= len(checks) <= MAX_REQUIREMENT_CHECKS:
        raise ValueError(f'checks must contain 1 to {MAX_REQUIREMENT_CHECKS} requirement checks')
    rows, seen = [], set()
    for row in checks:
        if (not isinstance(row, dict) or not {'id', 'requirement', 'expression'} <= row.keys()
                or row.keys() - {'id', 'requirement', 'expression', 'relation'}):
            raise ValueError('Each check requires id, requirement, expression and optional relation')
        if 'relation' in row and row['relation'] not in ('equal', 'prefix', 'preserves'):
            raise ValueError('check.relation must be equal, prefix or preserves')
        for key, maximum in (('id', 160), ('requirement', 2000), ('expression', 3000)):
            if not isinstance(row[key], str) or not row[key].strip() or len(row[key]) > maximum or '\x00' in row[key]:
                raise ValueError(f'check.{key} must contain 1 to {maximum} characters without NUL')
        if row['id'] in seen:
            raise ValueError('check IDs must be unique')
        seen.add(row['id'])
        rows.append(dict(row))
    setup = '' if setup is None else setup
    if action is not None and (not isinstance(action, str) or not action.strip()):
        raise ValueError('action_source must be nonempty code when supplied')
    if any('relation' in row for row in rows) and action is None:
        raise ValueError('Preservation checks require action_source; setup must prepare inputs without calling the mutation. '
                         'For ordinary true/false output checks, omit relation instead.')
    action = action or ''
    if not isinstance(setup, str) or len((setup + action + json.dumps(rows)).encode('utf-8')) > 48_000:
        raise ValueError('Check setup and declarations exceed 48 KiB')
    # The receipt retains the clause text. The runtime evaluates only the predicate and relation.
    runtime_checks = [{k: v for k, v in row.items() if k != 'requirement'} for row in rows]
    executable = (command[0].replace('\\', '/').rsplit('/', 1)[-1].lower().removesuffix('.exe')
                  if isinstance(command, list) and command and isinstance(command[0], str) else '')
    python = suffix == '.py' and re.fullmatch(r'(?:python|pypy)(?:\d+(?:\.\d+)*)?|py', executable)
    javascript = suffix in {'.mjs', '.js', '.cjs'} and executable in {'node', 'nodejs', 'bun', 'deno'}
    if not python and not javascript:
        raise ValueError('checks supports Python or Node/Bun/Deno; other runtimes use explicit observations')
    for row in rows:
        try:
            _validate_preservation_expression(row, suffix, trace_runtime)
        except SyntaxError as exc:
            raise ValueError(f"Check {row['id']!r} must be a Python expression") from exc
    if any('relation' in row for row in rows):
        _validate_preservation_action(action, suffix, trace_runtime)
    prefix = '_myagent_checks_' + uuid.uuid4().hex
    output_prefix = '__MYAGENT_CHECK_RESULT_' + uuid.uuid4().hex + '__:'
    from .predicate_observations import observation_code
    fields_before, fields_after, fields_output = observation_code(
        rows, suffix, trace_runtime, prefix, enabled=bool(action), focus=trace_focus)
    trace_prelude = ''
    # An unpredictable internal name prevents accidental collisions with setup
    # variables. This is an execution adapter, not an adversarial-code sandbox.
    if python:
        for row in rows:
            try:
                ast.parse(row['expression'], mode='eval')
            except (SyntaxError, ValueError, RecursionError) as exc:
                raise ValueError(f"Check {row['id']!r} must be a Python expression") from exc
        before = '''
import json as PREFIX_json
import os as PREFIX_os
def PREFIX_mark(phase, check_id=None):
    PREFIX_os.write(2, (MARK_PREFIX + PREFIX_json.dumps({'phase': phase, 'check_id': check_id}) + '\\n').encode('utf-8'))
PREFIX_checks = CHECKS
PREFIX_before = {}
def PREFIX_capture(PREFIX_value):
    def PREFIX_validate(value):
        if value is None or type(value) in (str, bool, int, float): return
        if type(value) is list:
            for item in value: PREFIX_validate(item)
        elif type(value) is dict and all(type(key) is str for key in value):
            for item in value.values(): PREFIX_validate(item)
        else: raise TypeError('Preservation values must be JSON scalars, lists or string-keyed dicts')
    PREFIX_validate(PREFIX_value)
    return PREFIX_json.loads(PREFIX_json.dumps(PREFIX_value, allow_nan=False))
for PREFIX_check in PREFIX_checks:
    if 'relation' in PREFIX_check:
        PREFIX_mark('capture_before', PREFIX_check['id'])
        try:
            PREFIX_target = eval(PREFIX_check['expression'])
            PREFIX_before[PREFIX_check['id']] = {'value': PREFIX_capture(PREFIX_target), 'target': PREFIX_target}
        except Exception as PREFIX_error:
            PREFIX_before[PREFIX_check['id']] = {'check_error': type(PREFIX_error).__name__, 'message': str(PREFIX_error)[:500], 'phase': 'before_action'}
'''
        after = '''
PREFIX_rows = []
for PREFIX_check in PREFIX_checks:
    PREFIX_phase = 'after_action' if 'relation' in PREFIX_check else 'predicate'
    PREFIX_saved = PREFIX_before.get(PREFIX_check['id'], {})
    if 'check_error' in PREFIX_saved:
        PREFIX_rows.append({'id': PREFIX_check['id'], 'value': PREFIX_saved})
        continue
    try:
        PREFIX_mark(PREFIX_phase, PREFIX_check['id'])
        PREFIX_value = eval(compile(PREFIX_check['expression'], '<requirement:' + PREFIX_check['id'] + '>', 'eval'))
        if 'relation' in PREFIX_check:
            PREFIX_record_scope(PREFIX_check, PREFIX_value, 'after')
            PREFIX_saved = PREFIX_before[PREFIX_check['id']]
            PREFIX_value = ({'before': PREFIX_saved['value'], 'after': PREFIX_capture(PREFIX_value)}
                            if 'value' in PREFIX_saved else PREFIX_saved)
        elif type(PREFIX_value) is not bool:
            PREFIX_value = {'check_error': 'non_boolean_result', 'type': type(PREFIX_value).__name__, 'phase': 'predicate'}
    except Exception as PREFIX_error:
        PREFIX_value = {'check_error': type(PREFIX_error).__name__, 'message': str(PREFIX_error)[:500], 'phase': PREFIX_phase}
    PREFIX_rows.append({'id': PREFIX_check['id'], 'value': PREFIX_value})
PREFIX_mark('result')
print(OUTPUT_PREFIX + PREFIX_json.dumps({'observations': PREFIX_rows, 'predicate_trace': FIELDS_OUTPUT}, allow_nan=False))
'''
        body = (before.replace('MARK_PREFIX', repr(output_prefix + 'stage:')).replace('PREFIX', prefix).replace('CHECKS', repr(runtime_checks)) + '\n' + fields_before
                + f'\n{prefix}_mark("action")\n' + action + f'\n{prefix}_mark("capture_after")\n' + fields_after
                + after.replace('OUTPUT_PREFIX', repr(output_prefix)).replace('PREFIX', prefix).replace('FIELDS_OUTPUT', fields_output))
    else:
        from .probe_inputs import instrument_inputs
        setup, action, trace_prelude, trace_expression = instrument_inputs(
            setup, action, trace_runtime, prefix, source_root=trace_source_root)
        # Direct eval retains the setup's module lexical bindings. Promise
        # results are awaited; a thrown check does not skip the remaining IDs.
        before = '''
const PREFIX_checks = CHECKS;
const PREFIX_emitStage = console.error.bind(console);
function PREFIX_mark(phase, check_id = null) {
  PREFIX_emitStage(MARK_PREFIX + JSON.stringify({phase, check_id}));
}
const PREFIX_before = new Map();
function PREFIX_capture(value, ancestors = new Set()) {
  if (value === null || typeof value === 'string' || typeof value === 'boolean') return value;
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value !== 'object' || ancestors.has(value)) throw new TypeError('Preservation values must be finite, acyclic JSON');
  if (!Array.isArray(value) && Object.getPrototypeOf(value) !== Object.prototype && Object.getPrototypeOf(value) !== null)
    throw new TypeError('Preservation values must be plain JSON objects or arrays');
  if (Object.getOwnPropertySymbols(value).length) throw new TypeError('Symbol keys are not JSON');
  ancestors.add(value);
  const copy = Array.isArray(value) ? Array.from(value, item => PREFIX_capture(item, ancestors))
    : Object.fromEntries(Object.keys(value).map(key => [key, PREFIX_capture(value[key], ancestors)]));
  ancestors.delete(value);
  return copy;
}
for (const PREFIX_check of PREFIX_checks) {
  if (PREFIX_check.relation) {
    PREFIX_mark('capture_before', PREFIX_check.id);
    try {
      const target = eval('(' + PREFIX_check.expression + '\\n)');
      PREFIX_before.set(PREFIX_check.id, {value: PREFIX_capture(target), target});
    } catch (PREFIX_error) {
      PREFIX_before.set(PREFIX_check.id, {check_error: String(PREFIX_error?.name || 'Error'), message: String(PREFIX_error?.message || PREFIX_error).slice(0, 500), phase: 'before_action'});
    }
  }
}
'''
        after = '''
;(async () => {
  const PREFIX_rows = [];
  for (const PREFIX_check of PREFIX_checks) {
    let PREFIX_value;
    const PREFIX_phase = PREFIX_check.relation ? 'after_action' : 'predicate';
    const PREFIX_saved = PREFIX_before.get(PREFIX_check.id);
    if (PREFIX_saved && Object.hasOwn(PREFIX_saved, 'check_error')) {
      PREFIX_rows.push({id: PREFIX_check.id, value: PREFIX_saved});
      continue;
    }
    try {
      PREFIX_mark(PREFIX_phase, PREFIX_check.id);
      PREFIX_value = await eval('(\\n' + PREFIX_check.expression + '\\n)');
      if (PREFIX_check.relation) {
        PREFIX_record_scope(PREFIX_check, PREFIX_value, 'after');
        const saved = PREFIX_before.get(PREFIX_check.id);
        PREFIX_value = Object.hasOwn(saved, 'value') ? {before: saved.value, after: PREFIX_capture(PREFIX_value)} : saved;
      } else if (typeof PREFIX_value !== 'boolean')
        PREFIX_value = {check_error: 'non_boolean_result', type: typeof PREFIX_value, phase: 'predicate'};
    } catch (PREFIX_error) {
      PREFIX_value = {check_error: String(PREFIX_error?.name || 'Error'), message: String(PREFIX_error?.message || PREFIX_error).slice(0, 500), phase: PREFIX_phase};
    }
    PREFIX_rows.push({id: PREFIX_check.id, value: PREFIX_value});
  }
  PREFIX_mark('result');
  console.log(OUTPUT_PREFIX + JSON.stringify({observations: PREFIX_rows, input_trace: TRACE_EXPRESSION, predicate_trace: FIELDS_OUTPUT}));
})();
'''
        body = (before.replace('MARK_PREFIX', json.dumps(output_prefix + 'stage:')).replace('PREFIX', prefix).replace('CHECKS', json.dumps(runtime_checks, ensure_ascii=False))
                + '\n' + fields_before + f'\n{prefix}_mark("action");\n' + action + f'\n{prefix}_mark("capture_after");\n' + fields_after
                + after.replace('OUTPUT_PREFIX', json.dumps(output_prefix)).replace('PREFIX', prefix)
                    .replace('TRACE_EXPRESSION', trace_expression).replace('FIELDS_OUTPUT', fields_output))
    relations = {row['id']: {'relation': row['relation'], 'requirement': row['requirement']} for row in rows if 'relation' in row}
    return trace_prelude + setup + '\n' + body, {row['id']: True for row in rows if 'relation' not in row}, rows, relations, output_prefix

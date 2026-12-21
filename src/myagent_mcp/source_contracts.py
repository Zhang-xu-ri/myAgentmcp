"""Bounded source syntax for reviewing input constraints, not runtime claims."""
from __future__ import annotations

import ast
import hashlib
import math
import os
import re
import subprocess
from pathlib import PurePosixPath
from typing import Any

from myagent.workspace import decode_text
from myagent.errors import PolicyError
from .guards import StaleIndexError


_BOUNDARY_KEYWORDS = {
    'pattern', 'regex', 'ge', 'gt', 'le', 'lt', 'minimum', 'maximum',
    'min_length', 'max_length', 'min_items', 'max_items', 'strict',
    'allow_inf_nan', 'multiple_of',
}

_BOUNDARY_PATTERNS = (
    (re.compile(r'\b(?:pattern|regex)\s*='), 'input pattern'),
    (re.compile(r'\b(?:ge|gt|le|lt|min_length|max_length|min_items|max_items)\s*='), 'numeric/size bound'),
    (re.compile(r'\b(?:minimum|maximum|strict|multiple_of|allow_inf_nan)\s*='), 'input constraint'),
)


def _read_current_source(workspace: Any, path: str) -> str | None:
    """Read a changed source file when it still exists in the worktree."""

    try:
        _, absolute = workspace.require_readable(path)
        if absolute.stat().st_size > 2_000_000:
            return None
        snapshot = workspace.snapshot(path)
        return decode_text(snapshot.content or b'')
    except (OSError, ValueError, PolicyError):
        return None


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    if isinstance(node.func, ast.Name):
        return node.func.id
    return ''


def _constraint_syntax(source: str) -> list[dict]:
    """Identify constraint syntax within its lexical owner; no semantic equality claim."""
    rows = []

    class Visitor(ast.NodeVisitor):
        scope: tuple[str, ...] = ()

        def visit_ClassDef(self, node):
            self._scoped(node)

        def visit_FunctionDef(self, node):
            self._scoped(node)

        visit_AsyncFunctionDef = visit_FunctionDef

        def _scoped(self, node):
            previous = self.scope
            self.scope = (*previous, node.name)
            self.generic_visit(node)
            self.scope = previous

        def visit_Call(self, node):
            for keyword in node.keywords:
                if keyword.arg in _BOUNDARY_KEYWORDS:
                    rows.append({
                        'key': (self.scope, ast.dump(node.func), keyword.arg, ast.dump(keyword.value)),
                        'parameter': keyword.arg, 'line': keyword.value.lineno,
                        'call_start': node.lineno, 'call_end': node.end_lineno or node.lineno,
                        'owner': '.'.join(self.scope),
                        'value_source': (ast.get_source_segment(source, keyword.value) or '')[:240],
                    })
            self.generic_visit(node)

    Visitor().visit(ast.parse(source))
    return rows


def _retained_constraints(workspace, baseline: str, removed: list[dict]) -> tuple[list[dict], list[dict]]:
    """Pair unchanged syntax only within the same owner and with stable multiplicity."""
    from collections import Counter

    retained, remaining = [], []
    files = {}
    for row in removed:
        path = row['path']
        if path not in files:
            files[path] = None
            if PurePosixPath(path).suffix == '.py':
                current = _read_current_source(workspace, path)
                try:
                    # :./ is relative to -C, including subdirectory workspaces.
                    old = subprocess.check_output(
                        ['git', '--no-pager', '-C', str(workspace.root), 'show', f'{baseline}:./{path}'],
                        stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5,
                        env={**os.environ, 'GIT_TERMINAL_PROMPT': '0', 'GIT_OPTIONAL_LOCKS': '0'},
                    )
                    if current is not None and len(old) <= 2_000_000:
                        files[path] = _constraint_syntax(decode_text(old)), _constraint_syntax(current)
                except (OSError, ValueError, SyntaxError, RecursionError, subprocess.SubprocessError):
                    pass
        pair = files[path]
        if pair is None:
            remaining.append(row)
            continue
        old_rows, new_rows = pair
        old_counts = Counter(item['key'] for item in old_rows)
        new_counts = Counter(item['key'] for item in new_rows)
        labels = {
            'input pattern': {'pattern', 'regex'},
            'numeric/size bound': {'ge', 'gt', 'le', 'lt', 'min_length', 'max_length', 'min_items', 'max_items'},
            'input constraint': {'minimum', 'maximum', 'strict', 'multiple_of', 'allow_inf_nan'},
        }
        candidates = [item for item in old_rows if item['parameter'] in labels.get(row['kind'], set())
                      and item['line'] == row['baseline_line']]
        # Preserve exact AST witnesses for downstream links to test assertions.
        # A regex-only diff hit is insufficient to assert a parameter identity.
        row = {**row, 'constraint_syntax': [
            {'parameter': item['parameter'], 'owner': item['owner'],
             'value_source': item['value_source'], 'baseline_line': item['line']}
            for item in candidates]}
        if not candidates or any(old_counts[item['key']] != new_counts[item['key']] for item in candidates):
            remaining.append(row)
            continue
        retained.append({**row, 'classification': 'syntax_retained',
                         'mapping': 'same_owner_multiset_only',
                         'current_lines': sorted({item['line'] for candidate in candidates
                                                  for item in new_rows if item['key'] == candidate['key']}),
                         'interpretation': 'Same constraint expression, lexical owner and occurrence count. Listed lines are candidate occurrences, not unique pairings; execution order and behavioral equivalence remain unverified.'})
    return retained, remaining


def _numeric_boundary_probes(keyword: ast.keyword, source: str) -> list[dict[str, Any]]:
    """Suggest integer/string comparisons from literal bounds, without executing code.

    Satisfying a numeric bound says nothing about the whole validator: other
    constraints or intentional coercions may apply. Every expected outcome is
    a comparison with the baseline, never a fabricated acceptance assertion.
    """
    try:
        value = ast.literal_eval(keyword.value)
    except (ValueError, TypeError, SyntaxError, RecursionError):
        return []
    if type(value) not in (int, float) or (isinstance(value, float) and not math.isfinite(value)):
        return []
    if isinstance(value, int) and value.bit_length() > 256:
        return []
    if keyword.arg in {'ge', 'minimum'}:
        allowed = math.ceil(value)
        outside = allowed - 1
    elif keyword.arg == 'gt':
        outside = math.floor(value)
        allowed = outside + 1
    elif keyword.arg in {'le', 'maximum'}:
        allowed = math.floor(value)
        outside = allowed + 1
    elif keyword.arg == 'lt':
        outside = math.ceil(value)
        allowed = outside - 1
    else:
        return []
    probes = []
    for number, satisfied in ((outside, False), (allowed, True)):
        for typed_input in (str(number), number):
            probes.append({
                'input': typed_input,
                'input_type': 'str' if isinstance(typed_input, str) else 'int',
                'expected': 'compare_baseline',
                'numeric_constraint_satisfied': satisfied,
                'parameter': keyword.arg,
                'value_source': (ast.get_source_segment(source, keyword.value) or '')[:120],
            })
    return probes


def _string_numeric_bypass_risk(workspace: Any, removed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Find a common contract regression after removing a string schema bound.

    A union such as ``str_schema(pattern=...) | int_schema(ge=0)`` has two
    separate input routes. Replacing the patterned branch with ``str_schema()``
    can let numeric-looking strings take the string route and bypass the integer
    lower bound. This is a static risk signal; the exact probes remain required.
    """

    findings: list[dict[str, Any]] = []
    parsed: dict[str, tuple[str, ast.AST] | None] = {}
    seen: set[tuple[str, int, int]] = set()
    for row in removed:
        if row.get('kind') != 'input pattern':
            continue
        path = str(row.get('path') or '')
        if PurePosixPath(path).suffix != '.py':
            continue
        if path not in parsed:
            source = _read_current_source(workspace, path)
            try:
                parsed[path] = (source, ast.parse(source)) if source else None
            except (SyntaxError, RecursionError):
                parsed[path] = None
        if parsed[path] is None:
            continue
        source, tree = parsed[path]
        line = int(row.get('line') or 0)
        for union in ast.walk(tree):
            if not isinstance(union, ast.Call) or _call_name(union) != 'union_schema':
                continue
            choices = union.args[0] if union.args else next(
                (keyword.value for keyword in union.keywords if keyword.arg == 'choices'), None,
            )
            if not isinstance(choices, (ast.List, ast.Tuple)):
                continue
            # Only sibling schema calls in this literal union are related.
            # Other unions and nested functions must not lend their bounds.
            branches = [branch for branch in choices.elts if isinstance(branch, ast.Call)]
            strings = [
                branch for branch in branches
                if _call_name(branch) == 'str_schema' and not branch.args
                and all(keyword.arg in {'metadata', 'ref', 'serialization'} for keyword in branch.keywords)
                and branch.lineno <= line <= (branch.end_lineno or branch.lineno)
            ]
            bounds = [
                keyword for branch in branches if _call_name(branch) == 'int_schema'
                for keyword in branch.keywords
                if keyword.arg in {'ge', 'gt', 'le', 'lt', 'minimum', 'maximum'}
            ]
            if not strings or not bounds:
                continue
            marker = path, union.lineno, union.col_offset
            if marker in seen:
                continue
            seen.add(marker)
            findings.append({
                'code': 'STRING_NUMERIC_BOUNDARY_BYPASS', 'severity': 'critical',
                'path': path, 'line': strings[0].lineno,
                'removed_contract': row.get('text', ''),
                'current_shape': 'str_schema with no explicit validation constraint and bounded int_schema in the same union',
                'numeric_constraints': [{
                    'file_path': path, 'line': keyword.value.lineno,
                    'parameter': keyword.arg,
                    'value_source': (ast.get_source_segment(source, keyword.value) or '')[:120],
                } for keyword in bounds],
                'message': (
                    'The replacement may route numeric-looking strings through the string '
                    'branch and bypass numeric bounds. Compare both string and integer '
                    'inputs against the HEAD baseline before accepting this patch; '
                    'static syntax does not prove a regression or a successful repair.'
                ),
                'probe_inputs': [probe for keyword in bounds for probe in _numeric_boundary_probes(keyword, source)],
                'required_action': (
                    'Inspect the validator and compare the listed inputs with HEAD behavior. '
                    'A union may coerce string inputs through its numeric branch; the string '
                    'pattern is not necessarily the whole accepted domain. Compare accepted '
                    'coercions as well as rejected values, and check derived schema/serialization '
                    'outputs when their declarations change. Include signed strings with whitespace, '
                    'digit separators and bytes where supported. If only errors should change, '
                    'preserve the existing validator and translate its errors rather than recreate its parser. '
                    'For symbolic bounds, inspect their definitions before choosing values. '
                    'Retain the original input domain or document an intentional change; '
                    'a numeric bound alone does not establish complete acceptance behavior.'
                ),
                'repair_strategy': (
                    'If the requested change is only the malformed-string error, preserve the existing '
                    'str_schema pattern, int_schema bound and validator. Change the union error contract '
                    '(for example, custom_error_type/custom_error_message on union_schema) instead of '
                    'removing the string constraint or replacing the parser. Verify unknown-unit errors '
                    'and compare signed, whitespace, bytes and numeric boundaries against HEAD.'
                ),
            })
    return findings


def review_patch_contract(workspace, paths: tuple[str, ...], *, limit: int = 64) -> dict:
    """Review an uncommitted diff for removed input/validation boundaries.

    This deliberately uses ``git diff`` as a read-only patch source. It does
    not claim runtime behavior or compiler resolution; it catches the class of
    regression where a model removes a schema constraint to reach an error
    handler and silently broadens accepted inputs.
    """
    result = {
        'changed_paths': list(paths), 'changed_files': [], 'removed_contracts': [],
        'added_contracts': [], 'warnings': [], 'recommended_checks': [],
        'blocking_findings': [],
        'changed_source_locations': [],
        'patch_scope': 'HEAD_to_worktree_including_staged',
        'untracked_files_reviewed': False,
        'review_complete': False, 'risk_level': 'unknown',
        'syntax_scan_complete': False,
        'review_scope': 'input_constraint_syntax_only',
        'behavioral_verification': {'status': 'not_run', 'scope': 'declared_observations_only'},
        'exhaustive': False, 'truncated': False,
        'interpretation': (
            'Diff-level contract review. A removed source constraint is a high-risk '
            'signal, not proof of runtime behavior; run focused boundary probes and tests.'
        ),
    }
    if not paths:
        return result
    normalized_paths = []
    for path in paths:
        normalized, _ = workspace.resolve(path, allow_missing=True)
        if workspace.is_protected(normalized):
            raise ValueError(f'Protected path cannot be reviewed: {normalized}')
        normalized_paths.append(normalized)
    result['changed_paths'] = normalized_paths
    try:
        env = {**os.environ, 'GIT_TERMINAL_PROMPT': '0', 'GIT_PAGER': 'cat', 'GIT_OPTIONAL_LOCKS': '0'}
        baseline = subprocess.run(
            ['git', '-C', str(workspace.root), 'rev-parse', '--verify', 'HEAD'],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding='utf-8', timeout=8, env=env, check=False,
        )
        if baseline.returncode != 0:
            result['warnings'].append({
                'severity': 'error', 'code': 'PATCH_SOURCE_UNAVAILABLE',
                'message': 'A readable HEAD commit is required; review did not run.',
            })
            return result
        result['baseline_commit'] = baseline.stdout.strip()
        command = ['git', '-C', str(workspace.root), '--no-pager', 'diff',
                   '--no-color', '--no-ext-diff', '--no-textconv', '--no-renames', '--relative',
                   '--unified=3', result['baseline_commit'], '--', *normalized_paths]
        command[1:1] = ['--literal-pathspecs', '-c', 'core.quotepath=false']
        completed = subprocess.run(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, encoding='utf-8', check=False,
            timeout=8, env=env,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        result['warnings'].append({'severity': 'error', 'code': 'PATCH_SOURCE_UNAVAILABLE',
                                   'message': f'Could not read the uncommitted diff: {exc.__class__.__name__}.'})
        return result
    if completed.returncode != 0:
        result['warnings'].append({'severity': 'error', 'code': 'PATCH_SOURCE_UNAVAILABLE',
                                   'message': 'The workspace is not a readable Git checkout; review the changed files manually.'})
        return result
    current_file = None
    new_line = 0
    old_line = 0
    for raw in completed.stdout.splitlines():
        if raw.startswith('diff --git '):
            current_file = None
            continue
        if raw.startswith('--- a/'):
            # Git adds a tab delimiter after unquoted paths containing spaces.
            # It is a header separator, not part of the repository filename.
            current_file = raw[6:].split('\t', 1)[0].replace('\\', '/')
            continue
        if raw.startswith('+++ b/'):
            current_file = raw[6:].split('\t', 1)[0].replace('\\', '/')
            continue
        if raw.startswith('+++ /dev/null'):
            continue
        if raw.startswith('@@ '):
            match = re.search(r'^@@ -([0-9]+)(?:,[0-9]+)? \+([0-9]+)', raw)
            old_line, new_line = (int(match.group(1)), int(match.group(2))) if match else (0, 0)
            if current_file and current_file not in result['changed_files']:
                result['changed_files'].append(current_file)
            continue
        if current_file is None or raw.startswith('diff ') or raw.startswith('index '):
            continue
        marker = raw[:1]
        text = raw[1:] if marker in {'+', '-'} else raw
        if marker in {'+', '-'} and current_file and new_line > 0:
            location = {'file_path': current_file, 'line': new_line}
            if location not in result['changed_source_locations'] and len(result['changed_source_locations']) < 64:
                result['changed_source_locations'].append(location)
        if marker in {'+', ' '}:
            if marker == '+':
                for pattern, label in _BOUNDARY_PATTERNS:
                    if pattern.search(text):
                        if len(result['added_contracts']) >= limit:
                            result['truncated'] = True
                        else:
                            result['added_contracts'].append({'path': current_file, 'line': new_line,
                                                              'kind': label, 'text': text.strip()[:240]})
            if marker == ' ':
                new_line += 1
                old_line += 1
        if marker == '-':
            for pattern, label in _BOUNDARY_PATTERNS:
                if pattern.search(text):
                    if len(result['removed_contracts']) >= limit:
                        result['truncated'] = True
                    else:
                        result['removed_contracts'].append({'path': current_file, 'kind': label,
                                                            'line': new_line,
                                                            'baseline_line': old_line,
                                                            'text': text.strip()[:240]})
            old_line += 1
        if marker == '+':
            new_line += 1
    removed = result['removed_contracts']
    added = result['added_contracts']
    retained, removed = _retained_constraints(workspace, result['baseline_commit'], removed)
    result['retained_constraints'] = retained
    result['removed_contracts'] = removed
    result['blocking_findings'] = _string_numeric_bypass_risk(workspace, removed)
    if removed:
        result['warnings'].append({
            'severity': 'high', 'code': 'INPUT_CONSTRAINT_REMOVED',
            'message': 'The patch removes one or more input constraints. Verify malformed, boundary, and negative inputs before accepting the patch.',
        })
        result['recommended_checks'].extend(['compare malformed input behavior with HEAD',
                                             'compare inputs on both sides of each changed boundary with HEAD',
                                             'verify previously accepted valid inputs'])
    for finding in result['blocking_findings']:
        result['warnings'].append({
            'severity': finding['severity'],
            'code': finding['code'],
            'message': finding['message'],
        })
        result['recommended_checks'].extend(
            f"compare {probe['input']!r} ({probe['input_type']}) with HEAD; "
            f"{probe['parameter']}={probe['value_source']} satisfied={probe['numeric_constraint_satisfied']}"
            for probe in finding['probe_inputs']
        )
    if not removed and added:
        result['warnings'].append({
            'severity': 'info', 'code': 'INPUT_CONSTRAINT_ADDED',
            'message': 'The patch adds input constraints; verify previously accepted valid inputs and error precedence.',
        })
        result['recommended_checks'].append('existing valid inputs near the new boundary')
    if retained:
        result['warnings'].append({
            'severity': 'info', 'code': 'CONSTRAINT_SYNTAX_RETAINED',
            'message': 'Constraints remain in the same lexical owner. Their changed surroundings still require behavioral comparison.',
        })
    result['risk_level'] = (
        'critical' if result['blocking_findings'] else
        'high' if removed else 'info' if added else
        'unknown' if result['changed_files'] else 'none'
    )
    if result['risk_level'] == 'unknown' and result['changed_files']:
        result['warnings'].append({
            'severity': 'info', 'code': 'BEHAVIOR_NOT_ASSESSED',
            'message': 'No input-constraint finding in this scan. Conditions, state updates, '
            'output preservation and task requirements are not verified. HEAD may already contain the bug.',
        })
        result['recommended_checks'].append(
            'Execute the task requirements and relevant original tests. Use verify_behavior(mode="requirements") '
            'with explicit expected_current values when HEAD is not a known-correct reference; '
            'unchanged behavior against HEAD alone does not prove the bug is fixed.')
    result['review_complete'] = not result['truncated']
    result['syntax_scan_complete'] = result['review_complete']
    result['patch_sha256'] = hashlib.sha256(completed.stdout.encode('utf-8')).hexdigest()
    return result


def source_contracts(
    workspace, definitions: list[dict[str, Any]], *, limit: int = 12, claim_prefix: str = 'C',
) -> dict:
    result = {
        'constraints': [], 'exhaustive': False, 'truncated': False,
        'interpretation': (
            'Source-level constraint syntax, not proven runtime input/output behavior. '
            'Changing an error path can also change which inputs are accepted; '
            'check these existing boundaries when designing regression tests.'
        ),
    }
    grouped: dict[str, list[dict]] = {}
    for definition in definitions:
        path = str(definition.get('file_path') or '')
        if PurePosixPath(path).suffix == '.py' and definition.get('file_hash'):
            grouped.setdefault(path, []).append(definition)
    result['analyzer'] = 'python-ast-constraint-syntax' if grouped else 'unavailable'
    for path, spans in list(grouped.items())[:4]:
        _, absolute = workspace.require_readable(path)
        if absolute.stat().st_size > 1_000_000:
            result['truncated'] = True
            continue
        snapshot = workspace.snapshot(path)
        if any(snapshot.sha256 != row['file_hash'] for row in spans):
            raise StaleIndexError('source changed before constraint projection', {'path': path})
        source = decode_text(snapshot.content or b'')
        try:
            tree = ast.parse(source)
        except (SyntaxError, RecursionError):
            result['truncated'] = True
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not any(
                int(row.get('start_line') or 0) <= node.lineno <= int(row.get('end_line') or 0)
                for row in spans
            ):
                continue
            for keyword in node.keywords:
                if keyword.arg not in _BOUNDARY_KEYWORDS:
                    continue
                if len(result['constraints']) >= limit:
                    result['truncated'] = True
                    return result
                value = ast.get_source_segment(source, keyword.value) or ''
                callee = ast.get_source_segment(source, node.func) or ''
                result['constraints'].append({
                    'claim_id': f'{claim_prefix}{len(result["constraints"]) + 1}',
                    'claim_type': 'source_syntax',
                    'file_path': path, 'line': keyword.value.lineno,
                    'file_hash': snapshot.sha256, 'provenance': 'python-ast-constraint-syntax',
                    'callee': callee[:160], 'parameter': keyword.arg,
                    'value_source': value[:240], 'source_truncated': len(value) > 240 or len(callee) > 160,
                })
    result['truncated'] |= len(grouped) > 4
    return result

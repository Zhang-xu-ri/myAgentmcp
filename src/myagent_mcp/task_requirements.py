"""Exact task-text witnesses supplied by the host, separate from model predicates."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

from .requirement_checks import MAX_REQUIREMENT_CHECKS


class TaskRequirements:
    def __init__(self, path):
        self.path = Path(path).resolve(strict=True)
        self.raw = self._read()
        self.sha256 = hashlib.sha256(self.raw).hexdigest()
        self.clauses = []
        block, first, last, list_indent = [], 0, 0, None
        def append_block():
            if not block:
                return
            quote = ' '.join(block)
            if len(quote) > 2000:
                raise ValueError('Task file clauses must be at most 2000 characters; separate independent clauses')
            self.clauses.append({'claim_id': f'TASK{first}', 'file_path': str(self.path), 'line': first,
                                 'end_line': last, 'quote': quote, 'file_hash': self.sha256,
                                 'format': 'list_item' if list_indent is not None else 'paragraph'})
            if len(self.clauses) > 128:
                raise ValueError('Task file supports at most 128 clauses')
        for line, text in enumerate(self.raw.decode('utf-8-sig').splitlines(), 1):
            match = re.match(r'^\s*(?:[-*+]\s+|\d+[.)]\s+)', text)
            indent = len(text) - len(text.lstrip())
            # List continuations must be indented relative to their marker.
            # A following prose paragraph/command at the marker indentation
            # is a separate clause even without a blank line. Preserve all
            # text; do not guess natural-language clause boundaries.
            dedented = bool(text.strip() and list_indent is not None and indent <= list_indent)
            if match or not text.strip() or dedented:
                append_block()
                block = []
                list_indent = None
            if not text.strip():
                continue
            if not block:
                first = line
            if match:
                list_indent = indent
            last = line
            block.append(text[match.end():].strip() if match else text.strip())
        append_block()
        if not self.clauses:
            raise ValueError('Task file must contain nonempty UTF-8 task text')

    def _read(self):
        with self.path.open('rb') as stream:
            raw = stream.read(64_001)
        if len(raw) > 64_000:
            raise ValueError('Task file exceeds 64 KiB')
        return raw

    def fresh(self):
        try:
            same = self._read() == self.raw
        except (OSError, ValueError):
            same = False
        if not same:
            raise ValueError('STALE_TASK: host-supplied task file changed; restart with the intended task before verification')
        return True

    def binding(self):
        self.fresh()
        return {'file_path': str(self.path), 'sha256': self.sha256,
                'origin': 'host_supplied_task_text', 'semantic_alignment': 'not_inferred'}

    def summary(self, *, max_chars=8000):
        binding = self.binding()
        rows, used = [], 0
        for row in self.clauses:
            if used + len(row['quote']) > max_chars or len(rows) >= (128 if max_chars >= 64000 else 32):
                break
            rows.append(dict(row))
            used += len(row['quote'])
        return {**binding, 'clauses': rows, 'clause_count': len(self.clauses),
                'truncated': len(rows) != len(self.clauses), 'resource': 'myagent://task/requirements',
                'instruction': 'For each check, set requirement_id to a returned claim_id, or quote a COMPLETE clause '
                    'exactly in requirement; supply only one. IDs expand to the full unchanged host clause. '
                    'Quotes establish provenance only; whether the predicate implements the clause still requires reasoning.'}

    def witnesses(self, checks):
        self.fresh()
        normalize = lambda text: ' '.join(text.split())
        clauses = {normalize(row['quote']): row for row in self.clauses}
        result = {}
        for check in checks:
            witness = clauses.get(normalize(check['requirement']))
            if witness is None:
                raise ValueError(f"Check {check['id']!r}: requirement is not a complete exact clause from the attached task. "
                    'Use code_context.task_requirements or myagent://task/requirements; keep conditions and exceptions, not a paraphrase or fragment.')
            result[check['id']] = dict(witness)
        return result


def resolve_requirement_checks(checks, task=None):
    """Expand host clause references before compilation; persist full quotes for replay."""
    if not isinstance(checks, list) or not 1 <= len(checks) <= MAX_REQUIREMENT_CHECKS:
        raise ValueError(f'checks must contain 1 to {MAX_REQUIREMENT_CHECKS} requirement checks')
    if task:
        task.fresh()
    clauses = {row['claim_id']: row for row in task.clauses} if task else {}
    canonical, selected = [], {}
    for row in checks:
        if (not isinstance(row, dict) or not {'id', 'expression'} <= row.keys()
                or row.keys() - {'id', 'expression', 'requirement', 'requirement_id', 'relation'}):
            raise ValueError('Each check requires id, expression, exactly one of requirement/requirement_id, and optional relation')
        if ('requirement' in row) == ('requirement_id' in row):
            raise ValueError('Each check requires exactly one of requirement or requirement_id')
        expanded = dict(row)
        if 'requirement_id' in row:
            if task is None:
                raise ValueError('check.requirement_id requires an attached host task file')
            reference = row['requirement_id']
            if not isinstance(reference, str) or reference not in clauses:
                raise ValueError('Unknown check.requirement_id; use an exact claim_id from '
                                 'code_context.task_requirements or myagent://task/requirements')
            expanded.pop('requirement_id')
            expanded['requirement'] = clauses[reference]['quote']
            # Keep the chosen source location when two clauses have identical text.
            if isinstance(row['id'], str):
                selected[row['id']] = dict(clauses[reference])
        canonical.append(expanded)
    return canonical, selected


def task_check_evidence(receipt):
    """Report exactly which task text this invocation checked, without NLP inference."""
    clauses = receipt.get('task_clause_catalog', [])
    if not clauses:
        return None
    outcomes = {row['id']: row for row in receipt.get('differences', [])}
    checks = receipt.get('requirement_checks', [])
    sources = receipt.get('requirement_sources', {})
    checked, missing, snapshot_count = [], [], 0
    for clause in clauses:
        evidence = []
        for check in checks:
            if sources.get(check['id'], {}).get('claim_id') != clause['claim_id']:
                continue
            outcome = outcomes.get(check['id'], {})
            observed = bool(outcome) and not outcome.get('error')
            capture = observed and str(outcome.get('comparison', '')).startswith('tool_captured_before_after')
            snapshot_count += int(capture)
            evidence.append({'id': check['id'], 'recorded_result':
                ('passed' if outcome.get('matches_requirement') else 'failed') if observed else 'not_executed_or_error',
                'comparison': 'automatic_' + check['relation'] if capture else 'caller_boolean_predicate' if observed else 'none',
                'expression': check['expression'][:160], 'expression_truncated': len(check['expression']) > 160})
        row = {**clause, 'check_count': len(evidence), 'checks': evidence[:4],
               'checks_truncated': len(evidence) > 4,
               'semantic_alignment': 'not_verified'}
        (checked if evidence else missing).append(row)
    # List items first is a layout choice, not an assertion that every bullet is
    # an executable requirement. No clause is silently discarded from counts.
    missing.sort(key=lambda row: row.get('format') != 'list_item')
    checked.sort(key=lambda row: row.get('format') != 'list_item')
    shown, used = [], 0
    for row in [*missing, *checked]:
        size = len(row['quote']) + sum(len(check['expression']) for check in row['checks'])
        if used + size > 5000 or len(shown) >= 12:
            break
        shown.append(row)
        used += size
    unchecked_bullets = sum(row.get('format') == 'list_item' for row in missing)
    return {'receipt_status': receipt['status'], 'task_completion': 'not_established',
        'scope': 'this_invocation_only; earlier calls and external tests are not combined',
        'clause_count': len(clauses), 'clauses_with_declared_checks': len(checked),
        'clauses_without_checks': len(missing), 'list_items_without_checks': unchecked_bullets,
        'automatic_snapshot_checks_executed': snapshot_count,
        'clauses': shown, 'clauses_omitted': len(clauses) - len(shown),
        'summary': f"Submitted checks: {receipt['status']}. {len(missing)}/{len(clauses)} task clauses "
            f"have no check in this invocation ({unchecked_bullets} list items). "
            f"{snapshot_count} automatic before/after checks executed. Task completion is not established.",
        'instruction': 'Read the unrepresented clauses and the predicates actually executed. A true predicate quoting a clause '
            'does not establish that clause: expected literals can contradict preservation or omit conditions. '
            'When preservation is required, use an automatic relation on the existing object around action_source; '
            'a literal post-state check does not provide that evidence. Clauses may also be instructions requiring '
            'source review rather than executable assertions. Report how remaining clauses were checked; '
            'do not add irrelevant predicates merely to increase quote coverage.'}

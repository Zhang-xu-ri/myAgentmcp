"""Keep bounded HEAD assertion witnesses when a patch also changes its tests."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import time

from myagent.errors import PolicyError
from myagent.workspace import decode_text
from .guards import StaleIndexError
from .test_evidence import _match_window


def baseline_test_evidence(engine, review: dict, *, budget_seconds: float = 0.8) -> dict:
    baseline = review.get('baseline_commit')
    evidence = review.get('test_evidence', {})
    parameters = {syntax['parameter'] for row in review.get('removed_contracts', [])
                  for syntax in row.get('constraint_syntax', [])}
    result = {'candidates': [], 'snippets': [], 'exhaustive': False, 'executed': False,
              'baseline_commit': baseline, 'stopped_reason': None,
              'scope': 'HEAD assertions in up to three currently matched Python test files; deleted files and unmatched tests are outside this sample.'}
    if not baseline or not parameters:
        return result
    deadline = time.monotonic() + budget_seconds
    remaining = 2400
    env = {**os.environ, 'GIT_TERMINAL_PROMPT': '0', 'GIT_OPTIONAL_LOCKS': '0'}

    def git(*args):
        timeout = deadline - time.monotonic()
        if timeout <= 0:
            raise subprocess.TimeoutExpired('baseline assertions', budget_seconds)
        return subprocess.check_output(['git', '-C', str(engine.workspace.root), *args],
            stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout, env=env)

    for current in evidence.get('candidates', [])[:3]:
        path = current['file_path']
        if Path(path).suffix != '.py':
            continue
        try:
            engine.workspace.require_readable(path)
            object_name = f'{baseline}:./{path}'
            size = int(git('cat-file', '-s', object_name))
            if size > 1_000_000:
                result['stopped_reason'] = 'file_size_budget'
                continue
            content = git('show', object_name)
            source = decode_text(content)
            lines = source.replace('\r\n', '\n').replace('\r', '\n').split('\n')
            window = _match_window(path, source, lines, evidence.get('query_names', []),
                                   preferred_names=evidence.get('preferred_query_names', []))
            if window is None or not window['test_selector']:
                continue
            same_selector = current.get('test_selector') == window['test_selector']
            current_hashes = {row.get('syntax_hash') for row in current.get('assertions', [])} if same_selector else set()
            for assertion in window['assertions']:
                keys = [key for key in assertion['keys'] if key['key'] in parameters]
                if not keys:
                    continue
                shown = []
                for number in range(assertion['line'], assertion['end_line'] + 1):
                    text = f'{number}: {lines[number - 1]}'
                    if len(text) + 1 > remaining:
                        result['stopped_reason'] = 'text_budget'
                        break
                    shown.append(text)
                    remaining -= len(text) + 1
                end_line = assertion['line'] + len(shown) - 1
                keys = [key for key in keys if key['line'] <= end_line]
                if not keys:
                    continue
                claim = f"HB{len(result['snippets']) + 1}"
                provenance = f'git:{baseline}:./{path}'
                result['snippets'].append({'claim_id': claim, 'file_path': path, 'line': assertion['line'],
                    'end_line': end_line, 'text': '\n'.join(shown), 'file_hash': hashlib.sha256(content).hexdigest(),
                    'snapshot': 'HEAD', 'baseline_commit': baseline, 'provenance': provenance})
                result['candidates'].append({'file_path': path, 'snippet_id': claim,
                    'test_selector': window['test_selector'], 'matched_query_names': window['matched_query_names'],
                    'baseline_commit': baseline, 'provenance': provenance,
                    'current_assertion_status': 'same_syntax' if assertion['syntax_hash'] in current_hashes else 'not_observed_in_current_sample',
                    'assertions': [{**assertion, 'keys': keys, 'extent_complete': assertion['end_line'] <= end_line}]})
                if len(result['candidates']) >= 6:
                    result['stopped_reason'] = 'result_budget'
                    break
        except subprocess.TimeoutExpired:
            result['stopped_reason'] = 'time_budget'
            break
        except (OSError, ValueError, PolicyError, subprocess.CalledProcessError):
            result['stopped_reason'] = 'baseline_file_unavailable'
        if len(result['candidates']) >= 6 or remaining <= 0:
            break
    # The immutable baseline is pinned to a commit; the current comparison
    # must still match the source packet used to obtain its assertion hashes.
    for snippet in evidence.get('snippets', []):
        if engine.workspace.hash_file(snippet['file_path'], allow_missing=True) != snippet['file_hash']:
            raise StaleIndexError('test source changed while comparing HEAD assertions',
                                  {'path': snippet['file_path'], 'reason': 'SOURCE_CHANGED_DURING_READ'})
    return result

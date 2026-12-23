"""Explicit revisions of checked candidates, with the original checks pinned."""
from copy import deepcopy
from io import StringIO
import re


def attach_revision(engine, receipt, proposal, result):
    action = result.get('next_action') or {}
    reference = action.get('arguments', {}).get('replay_check', '')
    if not reference.startswith(('candidate1.', 'required1.')):
        return
    from .contract_verification import _json
    if len(_json(proposal[1]).encode('utf8')) > 64000:
        return
    path, edits = proposal
    digest = receipt.get('candidate_file_sha256', receipt.get('candidate_sha256'))
    source_hash = receipt.get('source_manifest', {}).get(path)
    if not all(isinstance(value, str) and re.fullmatch(r'[a-f0-9]{64}', value)
               for value in (source_hash, digest)):
        return  # A partial/legacy receipt cannot identify exact candidate bytes.
    failed_ids = [row['id'] for row in receipt.get('differences', [])
                  if row.get('matches_declared_change') is False or row.get('matches_requirement') is False]
    if receipt.get('protocol') == 'myagent-test-verification-v1':
        failed_ids = [node for check in receipt.get('checks', []) for node in check.get('failures', [])]
    token = engine.issue_continuation_token({
        'replay_check': reference, 'path': path, 'edits': deepcopy(edits),
        'source_sha256': source_hash, 'candidate_file_sha256': digest,
        'failed_ids': failed_ids,
    }, prefix='revision1.')
    arguments = {'path': path, 'replay_check': token, 'draft_sha256': digest}
    if edits[0].get('symbol'):
        arguments['symbol'] = edits[0]['symbol']
    elif edits[0].get('start_line'):
        arguments['line'] = edits[0]['start_line']
    elif edits[0].get('insert_before_line'):
        arguments['line'] = edits[0]['insert_before_line']
    result['inspect_candidate'] = {'tool': 'code_context', 'arguments': arguments,
        'instruction': 'Read the exact checked candidate source before revising. This uses its retained edits '
                       'and file hash; it neither changes the workspace nor reruns checks. '
                       'Add symbol or line to inspect a specific declaration in this candidate.'}
    result['revise_candidate'] = {
        'tool': 'preview_repair',
        'arguments': {'replay_check': reference, 'path': path,
                      'edits': [{'candidate_revision': token, 'changes': []}]},
        'candidate_file_sha256': digest,
        'expires_in_seconds': engine.continuation_ttl_seconds,
        'instruction': 'Fill changes with exact before/after edits against this submitted candidate. '
                       'The server reconstructs it and reruns the original saved checks. '
                       'Ordinary edits still target the unchanged workspace, not the candidate. '
                       'This reference is not a passing verdict and does not apply code.',
    }


def revision_state(engine, token, path):
    if not isinstance(token, str) or not re.fullmatch(r'revision1\.[a-f0-9]{32}', token):
        raise ValueError('Invalid candidate revision reference')
    saved = engine.get_continuation_token(token)
    if saved is None:
        raise ValueError('Candidate revision expired or belongs to another server; use original-source edits')
    if saved['path'] != path:
        raise ValueError('Candidate revision belongs to a different path or saved check')
    return saved


def revision_bytes(engine, saved):
    from .contract_verification import _edited_bytes, _hash
    _, file = engine.workspace.require_readable(saved['path'])
    with file.open('rb') as stream:
        source = stream.read(1024 * 1024 + 1)
    if len(source) > 1024 * 1024 or _hash(source) != saved['source_sha256']:
        raise ValueError('Candidate revision is stale: source changed')
    candidate = _edited_bytes(source, saved['edits'], path=saved['path'], runtime=engine.index.tree_sitter)
    if _hash(candidate) != saved['candidate_file_sha256']:
        raise ValueError('Candidate revision bytes differ from the checked candidate')
    return source, candidate


def resolve_revision(engine, reference, proposal):
    edits = proposal.get('edits')
    if not isinstance(edits, list) or not any(isinstance(e, dict) and 'candidate_revision' in e for e in edits):
        return proposal
    if len(edits) != 1 or set(edits[0]) != {'candidate_revision', 'changes'}:
        raise ValueError('Supply one candidate_revision and exact before/after changes')
    revision = edits[0]
    saved = revision_state(engine, revision['candidate_revision'], proposal['path'])
    if saved['replay_check'] != reference:
        raise ValueError('Candidate revision belongs to a different path or saved check')
    from .contract_verification import _edited_bytes, _validate_edits
    changes = revision['changes']
    _validate_edits(proposal['path'], changes)
    if any(set(e) != {'before', 'after'} for e in changes):
        raise ValueError('Candidate changes must use exact before/after strings')
    source, candidate = revision_bytes(engine, saved)
    revised = _edited_bytes(candidate, changes)
    # One original-source line replacement, computed linearly. Preserve all
    # unchanged bytes; do not stack candidate-relative edits onto old line ranges.
    before = StringIO(source.decode('utf8'), newline='').readlines()
    after = StringIO(revised.decode('utf8'), newline='').readlines()
    start = 0
    while start < min(len(before), len(after)) and before[start] == after[start]:
        start += 1
    if start == len(before) == len(after) and before:
        # Restoring the original implementation can be the valid repair.
        start = 0
    end, new_end = len(before), len(after)
    while end > start and new_end > start and before[end-1] == after[new_end-1]:
        end -= 1
        new_end -= 1
    # An insertion requires one original line as its replacement anchor.
    if end == start:
        if end < len(before):
            end += 1
            new_end += 1
        elif start:
            start -= 1
        else:
            raise ValueError('Candidate revision requires a nonempty original source')
    replacement = ''.join(after[start:new_end])
    ending = before[end-1][len(before[end-1].rstrip('\r\n')):]
    if ending and replacement.endswith(ending):
        replacement = replacement[:-len(ending)]
    composed = [{'start_line': start+1, 'end_line': end,
                 'source_sha256': saved['source_sha256'], 'after': replacement}]
    _validate_edits(proposal['path'], composed)
    if _edited_bytes(source, composed) != revised:
        raise ValueError('Revision cannot preserve exact bytes with bounded line edits; use original-source edits')
    return {'path': proposal['path'], 'edits': composed}

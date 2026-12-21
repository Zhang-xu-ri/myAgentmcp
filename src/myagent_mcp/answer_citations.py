"""Check final answer locations against supplied evidence and current source.

This validates addresses and source versions, never semantic entailment.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import unquote

from myagent.workspace import Workspace
from .code_context import SourcePacket

MAX_ANSWER_BYTES = 256_000
MAX_REFERENCES = 128
_MARKER = re.compile(r'\[(S[0-9A-Za-z]+):(\d+)(?:-(\d+))?\]')
_LINK = re.compile(r'\[((?:\\.|[^\[\]\\\n])+)\]\(<?([^\n<>]*?):(\d+)(?:-(\d+))?>?\)')


def source_evidence(prompt):
    """Use the final server-owned evidence block, not text inside the question."""
    _, separator, raw = prompt.rpartition('\nSource evidence:\n')
    if not separator:
        raise ValueError('Question prompt has no source evidence packet')
    data = json.loads(raw)
    if not isinstance(data, dict) or not isinstance(data.get('sources'), dict):
        raise ValueError('Question prompt has no source map')
    return data['sources']


def validate_answer(answer, sources, workspace, *, require_supplied_ranges=False):
    """Return bounded structural findings; no model call or answer rewriting."""
    if len(answer.encode('utf8')) > MAX_ANSWER_BYTES:
        raise ValueError('Answer exceeds the 256 KB citation-check limit')
    if not isinstance(sources, dict):
        raise ValueError('sources must be an evidence mapping')
    if not isinstance(workspace, Workspace):
        from .engine import DEFAULT_PROTECTED
        workspace = Workspace(workspace, DEFAULT_PROTECTED)
    packet = SourcePacket(workspace, max_chars=0)
    # JSON answers may escape brackets, slashes and newlines; inspect decoded
    # string values once, retaining plain Markdown support.
    try:
        parsed = json.loads(answer)
    except ValueError:
        texts = [answer]
    else:
        texts, pending = [], [parsed]
        while pending:
            value = pending.pop()
            if isinstance(value, str):
                texts.append(value)
            elif isinstance(value, dict):
                pending.extend(reversed(list(value.values())))
            elif isinstance(value, list):
                pending.extend(reversed(value))
    findings, checked, seen, versions = [], [], set(), {}
    known = {}
    intervals = {}
    for source in sources.values():
        if isinstance(source, dict) and source.get('source_kind') != 'proposed_candidate':
            path, digest = source.get('file_path'), source.get('file_hash')
            if path and digest:
                known.setdefault(path, set()).add(digest)
                if require_supplied_ranges:
                    intervals.setdefault(path, []).append((source['line'], source['end_line']))

    # Join only contiguous receipts. A range across an unread gap has no witness.
    for path, spans in intervals.items():
        merged = []
        for first, last in sorted(spans):
            if merged and first <= merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], max(merged[-1][1], last))
            else:
                merged.append((first, last))
        intervals[path] = merged

    def check_file(path, start, end, expected=None):
        if not 1 <= start <= end:
            raise ValueError('Invalid line interval')
        if path not in packet.files and (len(packet.files)>=32 or
                sum(len(t.encode('utf8')) for t in packet.texts.values())>=8_000_000):
            raise ValueError('Citation source budget exceeded; remaining files unverified')
        digest, lines = packet.read(path, expected)
        if end > len(lines):
            raise ValueError('Line interval exceeds the current file')
        if path in known and known[path] != {digest}:
            raise ValueError('Current file differs from supplied evidence')
        versions[path] = digest
        return digest

    def issue(reference, code, detail):
        findings.append({'reference':reference[:500], 'code':code, 'detail':detail[:350]})

    for text in texts:
        matches = [('source', m) for m in _MARKER.finditer(text)]
        matches.extend(('file', m) for m in _LINK.finditer(text))
        for kind, match in sorted(matches, key=lambda item:item[1].start()):
            reference = match.group(0)
            if reference in seen:
                continue
            if len(seen) >= MAX_REFERENCES:
                issue('', 'REFERENCE_LIMIT', 'More than 128 distinct references; remaining locations unverified')
                break
            seen.add(reference)
            try:
                if kind == 'source':
                    label, first, last = match.groups()
                    source = sources.get(label)
                    if source is None:
                        issue(reference,'UNKNOWN_SOURCE_ID','Copy an existing source marker; do not invent its identifier')
                        continue
                    start,end = int(first),int(last or first)
                    if source.get('source_kind') == 'proposed_candidate':
                        issue(reference,'UNSUPPORTED_DRAFT','A source question cannot verify unapplied draft citations')
                        continue
                    if not source['line'] <= start <= end <= source['end_line']:
                        issue(reference,'OUTSIDE_EXCERPT','Cited lines are outside this source marker\'s supplied excerpt')
                        continue
                    path = source['file_path']
                    digest = check_file(path,start,end,source['file_hash'])
                    scope='supplied_source_version'
                else:
                    label, destination, first, last = match.groups()
                    destination=unquote(destination)
                    # No remote URL, external path or traversal is read.
                    if Path(destination).is_absolute():
                        destination=Path(destination).resolve().relative_to(workspace.root).as_posix()
                    path, _ = workspace.require_readable(destination)
                    start,end = int(first),int(last or first)
                    labelled=re.fullmatch(r'(.+):(\d+)(?:-(\d+))?',label)
                    if labelled:
                        label_path,label_first,label_last=labelled.groups()
                        marker = _MARKER.fullmatch('['+label+']')
                        if marker:
                            source = sources.get(label_path)
                            if source is None:
                                issue(reference,'UNKNOWN_SOURCE_ID','Copy an existing source marker; do not invent its identifier')
                                continue
                            if source.get('source_kind') == 'proposed_candidate':
                                issue(reference,'UNSUPPORTED_DRAFT','A source question cannot verify unapplied draft citations')
                                continue
                            if not source['line'] <= int(label_first) <= int(label_last or label_first) <= source['end_line']:
                                issue(reference,'OUTSIDE_EXCERPT','Cited lines are outside this source marker\'s supplied excerpt')
                                continue
                            canonical,_=workspace.require_readable(source['file_path'])
                        else:
                            label_path=label_path.replace('\\[','[').replace('\\]',']').replace('\\\\','\\')
                            if Path(label_path).is_absolute():
                                label_path=Path(label_path).resolve().relative_to(workspace.root).as_posix()
                            canonical,_=workspace.require_readable(label_path)
                        if canonical!=path or int(label_first)!=start:
                            issue(reference,'LINK_LABEL_MISMATCH','Displayed file/start line differs from link destination')
                            continue
                        if last is not None and int(last)!=int(label_last or label_first):
                            issue(reference,'LINK_LABEL_MISMATCH','Displayed end line differs from link destination')
                            continue
                        end=int(label_last or label_first)
                    if require_supplied_ranges and not any(first <= start <= end <= last
                                                           for first, last in intervals.get(path, ())):
                        issue(reference,'OUTSIDE_EXCERPT','File link includes lines outside the supplied source excerpts')
                        continue
                    digest=check_file(path,start,end)
                    scope='supplied_source_version' if path in known else 'current_file_only'
                checked.append({'reference':reference[:500],'file_path':path,'line':start,'end_line':end,
                                'file_hash':digest,'scope':scope})
            except Exception as exc:
                issue(reference,'INVALID_SOURCE_LOCATION',str(exc))
        if len(seen)>=MAX_REFERENCES and findings and findings[-1]['code']=='REFERENCE_LIMIT':
            break
    if not seen:
        issue('','NO_CHECKABLE_REFERENCES','Answer has no supported [source_id:start-end] or Markdown file:line reference')
    # Detect edits during checking without scanning or hashing unrelated files.
    for path,digest in versions.items():
        try:
            current=workspace.hash_file(path)
        except Exception:
            current=None
        if current!=digest:
            issue(path,'SOURCE_CHANGED','Source changed while validating the answer')
    return {'status':'rejected' if findings else 'locations_checked',
            'references_checked':len(checked),'references':checked,'findings':findings,
            'claim_support_verified':False,'answer_completeness_verified':False,
            'scope':'Reference addresses and source freshness only. Existing lines do not prove the associated claim; '
                    'current_file_only locations were not bound to the initial evidence or observed client reads.'}

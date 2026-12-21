"""Let the host render checked source markers, without repairing bad answers."""
from copy import deepcopy
import json
import re

from .answer_citations import _LINK, _MARKER, validate_answer
from .response_view import _file_citation
from myagent.workspace import Workspace


MARKER_INSTRUCTION = (
    'For citations in this ask session, write [source_id:start-end] using a returned sources key '
    'and supporting lines inside that excerpt. Do not construct Markdown file links for those markers. '
    'The host validates source versions and ranges and renders clickable links after the answer. '
    'These checks do not prove that a line supports the associated claim.'
)

OUTPUT_SIZE_INSTRUCTION = (
    'Keep MCP tool inspection bounded: do not print several complete tool results through one exec output or '
    'dump full arrays with text(r). For multiple reads, call them separately or project only the needed source '
    'text, line ranges, and source IDs. Use max_chars<=6000 for a focused helper; follow its next continuation '
    'when the body is truncated. This avoids client output truncation without discarding server evidence.'
)


def marker_only_evidence(data):
    """Preserve facts and source identities; defer only file-link formatting."""
    if not isinstance(data, dict) or not data.get('sources'):
        return data
    result = deepcopy(data)
    for source in result['sources'].values():
        source.pop('file_citation', None)
    original = str(result.get('citation_format', ''))
    # Keep the semantic caveats (navigation-only binding, supporting ranges,
    # incomplete source coverage); replace only the file-link presentation.
    original = original.split(' If the client uses clickable file references,', 1)[0]
    result['citation_format'] = (original + ' ' + MARKER_INSTRUCTION).strip()
    return result


def _shorten_initial_ids(data, namespace=''):
    # Only shorten the initial packet. Later MCP receipts retain their full IDs.
    sources = data['sources']
    if namespace:
        aliases = {key: f'S{namespace}N{i}' for i, key in enumerate(sources, 1)}
    elif not all(re.fullmatch(r'S[0-9a-f]{16}', key) for key in sources):
        return
    else:
        for width in range(5, 18):
            aliases = {key: key[:width] for key in sources}
            if len(set(aliases.values())) == len(sources):
                break

    def relabel(value):
        if isinstance(value, list):
            for item in value:
                relabel(item)
        elif isinstance(value, dict):
            for field, item in value.items():
                if field == 'source_id' and isinstance(item, str):
                    value[field] = aliases.get(item, item)
                elif field in ('source_ids', 'witness_source_ids') and isinstance(item, list):
                    value[field] = [aliases.get(key, key) for key in item]
                else:
                    relabel(item)

    relabel(data)
    # Keep structured references in sync without modifying quoted repository text.
    for route in data.get('caller_lookup',{}).get('upstream_calls',()):
        for field in ('import_citation','call_citation'):
            marker = route[field]
            if match := _MARKER.fullmatch(marker):
                route[field] = '[' + aliases[match[1]] + marker[match.end(1):]
    data['sources'] = {aliases[key]: row for key, row in sources.items()}
    for key, row in data['sources'].items():
        row['citation'] = f"[{key}:{row['line']}-{row['end_line']}]"


def marker_only_prompt(prompt, *, namespace=''):
    prefix, separator, raw = prompt.rpartition('\nSource evidence:\n')
    if not separator:
        raise ValueError('Question prompt has no source evidence packet')
    data = json.loads(raw)
    projected = marker_only_evidence(data)
    if projected is data:
        return prompt
    _shorten_initial_ids(projected, namespace)
    return prefix + separator + json.dumps(projected, ensure_ascii=False, separators=(',', ':'))


def upstream_notes(routes, claims, sources, workspace):
    """Render omitted upstream source locations independently of the model's claims."""
    cited = [(sources[key]['file_path'],int(a),int(b or a)) for claim in claims
             for key,a,b in _MARKER.findall(claim) if key in sources]
    notes = []
    for route in routes:
        marker, imported = route['call_citation'], route['import_citation']
        key, first, last = _MARKER.fullmatch(marker).groups()
        row = sources[key]
        if any(file==row['file_path'] and a<=int(first)<=int(last)<=b for file,a,b in cited):
            continue
        line = row['text'].split('\n')[int(first)-row['line']].partition(': ')[2].strip()
        safe = len(line)<=160 and line.isprintable() and not any(c in line for c in ('`','[S',']('))
        excerpt = f'`{line}`' if safe and first==last else '调用位置'
        notes.append(f"`{route['wrapper']}` 的导入 {imported}，{excerpt} {marker}")
    if not notes:
        return ''
    text, report = render_answer_citations('\n'.join(notes),sources,workspace,require_supplied_ranges=True)
    if report['status']=='rejected':
        raise ValueError('Upstream source citations changed during the question')
    return '\n\n源码补充（上游调用，按导入语句定位）\n' + text


def render_answer_citations(answer, sources, workspace, *, require_supplied_ranges=False):
    """Reject the original errors first, then render valid bare source IDs.

    A supplied mismatched link is never retargeted. Only bare, checked markers
    gain destinations, generated from their registered file and start line.
    """
    report = validate_answer(answer, sources, workspace, require_supplied_ranges=require_supplied_ranges)
    if report['status'] == 'rejected':
        return answer, report
    if not isinstance(workspace, Workspace):
        from .engine import DEFAULT_PROTECTED
        workspace = Workspace(workspace, DEFAULT_PROTECTED)

    def render_text(text):
        link_spans = [(match.start(), match.end()) for match in _LINK.finditer(text)]

        def replace(match):
            if any(start <= match.start() < end for start, end in link_spans):
                return match.group(0)
            if text[match.end():].startswith('('):
                raise ValueError('Unsupported link attached to a source marker')
            label, start, end = match.groups()
            source = {**sources[label], 'line': int(start), 'end_line': int(end or start)}
            link = _file_citation(workspace, source)
            if not link:
                raise ValueError('Cannot render a current source citation')
            return link

        return _MARKER.sub(replace, text)

    try:
        parsed = json.loads(answer)
    except ValueError:
        rendered = render_text(answer)
    else:
        def render_value(value):
            if isinstance(value, str):
                return render_text(value)
            if isinstance(value, list):
                return [render_value(item) for item in value]
            if isinstance(value, dict):
                return {key: render_value(item) for key, item in value.items()}
            return value

        projected = render_value(parsed)
        rendered = json.dumps(projected, ensure_ascii=False) if projected != parsed else answer
    # Check the generated link syntax and recheck file versions after rendering.
    final = validate_answer(rendered, sources, workspace, require_supplied_ranges=require_supplied_ranges)
    return rendered, final

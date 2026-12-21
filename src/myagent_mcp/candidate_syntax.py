"""Cheap candidate syntax feedback before staging and executing a JS/TS probe."""
from hashlib import sha256
from pathlib import Path
import time


def candidate_syntax_failure(engine, path, edits):
    suffix = Path(path).suffix.lower()
    language = ('typescript' if suffix in {'.ts', '.tsx', '.mts', '.cts'} else
                'javascript' if suffix in {'.js', '.jsx', '.mjs', '.cjs'} else None)
    runtime = engine.index.tree_sitter
    if language is None or runtime is None or not runtime.can_parse(language):
        return None
    relative, absolute = engine.workspace.require_readable(path)
    with absolute.open('rb') as stream:
        original = stream.read(256001)
    if len(original) > 256000:
        return None
    from .contract_verification import _edited_bytes
    candidate = _edited_bytes(original, edits, path=relative, runtime=runtime)
    if len(candidate) > 256000:
        return None
    try:
        parser = runtime._package.get_parser('tsx' if suffix == '.tsx' else language)
        # Do not block dialects/source that this parser already cannot read.
        if parser.parse(original).root_node.has_error:
            return None
        root = parser.parse(candidate).root_node
    except (ValueError, RuntimeError, OSError):
        return None
    if not root.has_error:
        return None
    pending, errors, visited = [root], [], 0
    deadline = time.monotonic() + 0.1
    lines = candidate.decode('utf8').replace('\r\n', '\n').replace('\r', '\n').split('\n')
    while pending and len(errors) < 3 and visited < 512 and time.monotonic() < deadline:
        node = pending.pop()
        visited += 1
        if node.type == 'ERROR' or node.is_missing:
            line, column = node.start_point
            errors.append({'file_path': relative, 'line': line + 1, 'byte_column': column + 1,
                           'kind': 'missing ' + node.type if node.is_missing else 'unexpected_syntax',
                           'source_line': lines[line][:240] if line < len(lines) else '',
                           'source_line_truncated': line < len(lines) and len(lines[line]) > 240})
        else:
            pending.extend(reversed([child for child in node.children if child.has_error or child.is_missing]))
    if absolute.read_bytes() != original:
        raise ValueError('Source changed during candidate syntax inspection; read current source and retry')
    return {'status': 'incomplete', 'reason': 'candidate_syntax_error', 'path': relative,
            'source_sha256': sha256(original).hexdigest(),
            'candidate_file_sha256': sha256(candidate).hexdigest(),
            'checks_executed': 0, 'observations_checked': 0, 'baseline_executed': False,
            'syntax_precheck': {'parser': language + '-tree-sitter', 'baseline_source_parsed': True,
                'errors': errors, 'diagnostics_truncated': bool(pending),
                'source_kind': 'proposed_candidate', 'execution_started': False,
                'scope': 'New syntax errors under the installed parser; not compiler or behavioral verification.'},
            'repair_hint': 'Fix the candidate source at these file/line positions and resubmit the same check '
                           'with revised edits. Line numbers refer to the proposed file, not the original edit range. '
                           'Keep the original check and expectations. No code was applied or tests executed.'}

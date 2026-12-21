"""Bounded same-directory Go declaration navigation after a file-local miss."""
import os
from pathlib import PurePosixPath
import time

from myagent.errors import PolicyError


def add_go_package_candidates(packet, path, symbol, *, deadline, limit, call_sites=None, method_calls=None,
                              imported=None):
    result = {'candidates':[], 'matching_declarations':0, 'omitted':0,
        'declaration_sample_limited':True, 'files_scanned':0, 'bytes_scanned':0,
        'scope':'Same-spelled declarations in bounded non-test sibling Go files with the same package clause. '
                'The requested file still has no selected target. Qualified input is used as a spelling hint only. '
                'Build tags, platform selection and call binding are unverified; follow a relevant next location.'}
    if call_sites is not None:
        result['scope'] = ('Same-spelled top-level functions and methods matching declared receiver/field-type '
            'spellings in bounded non-test Go files with the same package clause. '
            'Call sites and explicit receiver/field declarations are lexical witnesses, not resolved call binding. '
            'Build tags and platform selection are unverified; inspect alternatives when relevant.')
    if not limit or not (symbol or call_sites or method_calls) or not path.endswith('.go'):
        return None
    deadline = min(deadline, time.monotonic() + 0.15)
    try:
        from tree_sitter import Language, Parser
        import tree_sitter_go
        parser = Parser(Language(tree_sitter_go.language()))
    except (ImportError, ValueError, RuntimeError, OSError):
        return {**result, 'stopped_reason':'parser_unavailable'}

    def parse(source):
        if len(source) > 256000 or source.count(b'\n') > 6000 or time.monotonic() >= deadline:
            return None, None
        root = parser.parse(source).root_node
        if root.has_error:
            return None, None
        package = next((child.text for n in root.named_children if n.type == 'package_clause'
                        for child in n.named_children if child.type == 'package_identifier'), None)
        return root, package

    current = getattr(packet, '_go_call_roots', {}).get(path)
    if current is not None and not current.has_error:
        # The call collector already parsed these immutable packet bytes.
        # Do not spend the sibling scan's short budget parsing them again.
        package = next((child.text for n in current.named_children if n.type == 'package_clause'
                        for child in n.named_children if child.type == 'package_identifier'), None)
    else:
        _, package = parse(packet.texts[path].encode('utf8'))
    if package is None:
        return {**result, 'stopped_reason':'source_package_unavailable'}
    _, absolute = packet.workspace.require_readable(path)
    directory, relative = absolute.parent, PurePosixPath(path).parent
    local_name = absolute.name
    if imported:
        relative, alias, import_line = imported
        package, local_name = relative.name.encode('utf8'), None
        result['scope'] = ('Module-local import path and package spelling only. Build tags, module overrides '
                           'and compiler binding are unverified.')
        try:
            normalized, directory = packet.workspace.require_readable(relative.as_posix())
            if normalized != relative.as_posix() or not directory.is_dir():
                return {**result, 'stopped_reason':'directory_unavailable'}
        except (OSError, PolicyError):
            return {**result, 'stopped_reason':'directory_unavailable'}
    names = []
    try:
        with os.scandir(directory) as entries:
            for count, entry in enumerate(entries):
                if count >= 128 or time.monotonic() >= deadline:
                    break
                if (entry.name.endswith('.go') and not entry.name.endswith('_test.go')
                        and entry.name != local_name and entry.is_file(follow_symlinks=False)):
                    names.append(entry.name)
    except OSError:
        return {**result, 'stopped_reason':'directory_unavailable'}
    wanted = call_sites if call_sites is not None else {symbol.rsplit('.', 1)[-1]: []}
    remaining = min(3200 if call_sites is not None else 1600, packet.remaining // 2)
    # A file's many local methods must not spend every result/text slot before
    # the explicitly typed cross-file delegate is inspected.
    candidates = sorted(names)[:24] + ([absolute.name] if method_calls else [])
    for name in candidates:
        if time.monotonic() >= deadline or result['bytes_scanned'] >= 512000 or remaining < 80:
            break
        candidate_path = (relative / name).as_posix()
        try:
            _, candidate = packet.workspace.require_readable(candidate_path)
            size = candidate.stat().st_size
            if size > 256000 or size + result['bytes_scanned'] > 512000:
                continue
            digest, _ = packet.read(candidate_path)
        except (OSError, ValueError, PolicyError):
            continue
        source = packet.texts[candidate_path].encode('utf8')
        result['files_scanned'] += 1
        result['bytes_scanned'] += len(source)
        root, other_package = (current, package) if name == local_name and current is not None else parse(source)
        if root is None or other_package != package:
            continue
        function_returns = {}
        for node in root.named_children:
            if node.type != 'function_declaration':
                continue
            fn = node.child_by_field_name('name')
            result_type = node.child_by_field_name('result')
            if fn is None or result_type is None:
                continue
            value = result_type
            while value is not None:
                if value.type == 'type_identifier':
                    function_returns[fn.text.decode('utf8')] = value.text.decode('utf8')
                    break
                if value.type == 'pointer_type' and len(value.named_children) == 1:
                    value = value.named_children[0]
                elif value.type == 'generic_type':
                    value = value.child_by_field_name('type')
                else:
                    break
        for node in root.named_children:
            nodes = node.named_children if node.type == 'type_declaration' else [node]
            for declaration in nodes:
                if declaration.type not in {'function_declaration','method_declaration','type_spec','type_alias'}:
                    continue
                named = declaration.child_by_field_name('name')
                spelling = named.text.decode('utf8') if named is not None else ''
                receiver_uses = None
                if call_sites is not None:
                    if declaration.type == 'method_declaration':
                        from .go_source import _receiver_type
                        receiver_uses = (method_calls or {}).get((_receiver_type(declaration), spelling))
                        if not receiver_uses:
                            receiver_type = _receiver_type(declaration)
                            for key, uses in (method_calls or {}).items():
                                if (isinstance(key, tuple) and len(key) == 2
                                        and str(key[0]).startswith('__constructor__:')
                                        and function_returns.get(str(key[0]).split(':', 1)[1]) == receiver_type
                                        and key[1] == spelling):
                                    receiver_uses = uses
                                    break
                        if not receiver_uses:
                            continue
                    elif declaration.type != 'function_declaration' or name == local_name:
                        continue
                if receiver_uses is None and spelling not in wanted:
                    continue
                result['matching_declarations'] += 1
                if len(result['candidates']) >= min(limit, 6) or time.monotonic() >= deadline:
                    continue
                start = declaration.start_point.row + 1
                followup = {'path':candidate_path, 'line':start, 'mode':'source',
                            'max_related':min(limit, 4), 'expected_source_sha256':digest}
                before = packet.remaining
                end = declaration.end_point.row + 1
                metadata = {'symbol':spelling, 'navigation_only':True, 'identity_unverified':True}
                witness_ids = []
                if call_sites is not None:
                    usage = receiver_uses[0] if receiver_uses else {
                        'line':wanted[spelling][0], 'call_spelling':spelling}
                    if imported:
                        usage.update(call_spelling=alias + '.' + spelling, import_line=import_line)
                    if receiver_uses:
                        for witness in usage['witnesses']:
                            before_witness = packet.remaining
                            ref = packet.add(witness['file_path'], witness['line'], witness['end_line'],
                                role='receiver_type_witness', expected_hash=witness['file_hash'],
                                max_chars=min(600,remaining), metadata={'navigation_only':True,'identity_unverified':True})
                            remaining -= before_witness - packet.remaining
                            shown_witness = next((r for r in packet.snippets if r['claim_id'] == ref), None)
                            if shown_witness is None or shown_witness['end_line'] < witness['end_line']:
                                break
                            witness_ids.append(ref)
                        if len(witness_ids) != len(usage['witnesses']):
                            continue
                        before = packet.remaining
                    metadata.update(body_extent_verified=True, interpretation=result['scope'],
                        usage={'file_path':path, **usage})
                else:
                    metadata['next'] = followup
                snippet = packet.add(candidate_path, start, end if call_sites is not None else min(start + 1, end),
                    role=('imported_call_candidate' if imported else
                          'same_package_call_candidate' if call_sites is not None else 'target_candidate'),
                    expected_hash=digest, max_chars=min(2800 if imported else 1600 if call_sites is not None else 320, remaining),
                    metadata=metadata)
                remaining -= before - packet.remaining
                if snippet:
                    shown = next(row for row in packet.snippets if row['claim_id'] == snippet)
                    complete = shown['line'] <= start and shown['end_line'] >= end
                    if call_sites is not None and not complete:
                        shown['next'] = followup
                    result['candidates'].append({'file_path':candidate_path, 'line':start, 'symbol':spelling,
                        'kind':declaration.type, 'snippet_id':snippet,
                        'next':None if call_sites is not None and complete else followup,
                        **({'end_line':end, 'body_complete':complete,
                            'call_sites':[row['line'] for row in receiver_uses] if receiver_uses else wanted[spelling],
                            **({'receiver_type_hint':receiver_uses[0]['receiver_type_hint'],
                                'receiver_witness_snippet_ids':witness_ids} if receiver_uses else {})}
                           if call_sites is not None else {})})
    result['omitted'] = result['matching_declarations'] - len(result['candidates'])
    result['stopped_reason'] = 'time_budget' if time.monotonic() >= deadline else 'bounded_scan'
    return result

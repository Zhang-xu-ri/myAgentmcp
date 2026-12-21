"""Transient Go declaration extents; never persisted graph or type evidence."""
from pathlib import PurePosixPath
import time


def _receiver_type(node):
    """Read a local nominal receiver spelling, never resolve its runtime type."""
    receiver = node.child_by_field_name('receiver')
    if receiver is None or len(receiver.named_children) != 1:
        return None
    value = receiver.named_children[0].child_by_field_name('type')
    while value is not None:
        if value.type == 'type_identifier':
            return value.text.decode('utf8')
        if value.type == 'pointer_type' and len(value.named_children) == 1:
            value = value.named_children[0]
        elif value.type == 'generic_type':
            value = value.child_by_field_name('type')
        else:
            return None
    return None


def _documentation_range(node, encoded, deadline):
    """Adjacent standalone comment tokens, never text inside strings/code."""
    first, current = None, node
    while (previous := current.prev_named_sibling) is not None and previous.type == 'comment':
        if time.monotonic() >= deadline:
            return None
        if previous.end_point.row + 1 != current.start_point.row:
            break
        line_start = encoded.rfind(b'\n', 0, previous.start_byte) + 1
        if encoded[line_start:previous.start_byte].strip(b' \t\r'):
            break  # A trailing comment belongs to the preceding declaration.
        first, current = previous, previous
    if first is not None:
        return {'start_line': first.start_point.row+1, 'end_line': node.start_point.row}
    return None


def verify_go_function_spans(declarations, source, deadline, *, source_path=None, source_hash=None):
    encoded = source.encode('utf8')
    if len(encoded) > 256000 or source.count('\n') > 6000:
        return 'parse_size_budget'
    if time.monotonic() >= deadline:
        return 'time_budget'
    try:
        from tree_sitter import Language, Parser
        import tree_sitter_go
        root = Parser(Language(tree_sitter_go.language())).parse(encoded).root_node
    except (ImportError, ValueError, RuntimeError, OSError):
        return 'parser_unavailable'
    if root.has_error:
        return 'syntax_error'
    spans = {}
    documentation = {}
    count = 0
    method_lines = set()
    type_locations = set()
    type_nodes = {}
    for node in root.named_children:
        if time.monotonic() >= deadline:
            return 'time_budget'
        if node.type == 'type_declaration':
            for spec in node.named_children:
                name = spec.child_by_field_name('name')
                if name is not None:
                    key = (spec.start_point.row + 1, name.text.decode('utf8'))
                    type_locations.add(key)
                    type_nodes.setdefault(key, []).append(spec)
        if node.type not in {'function_declaration', 'method_declaration'}:
            continue
        name = node.child_by_field_name('name')
        if name is None or node.child_by_field_name('body') is None:
            continue
        key = (node.start_point.row + 1, name.text.decode('utf8'))
        if node.type == 'method_declaration':
            method_lines.add(key[0])
        spans.setdefault(key, []).append(node)
        if comment := _documentation_range(node, encoded, deadline):
            documentation[key] = comment
        count += 1
        if count > 1000:
            return 'declaration_budget'
    if sum(len(nodes) for nodes in type_nodes.values()) + count > 1000:
        return 'declaration_budget'
    updates, discovered = [], []
    existing = {(row['start_line'], row['name']) for row in declarations}
    for row in declarations:
        nodes = spans.get((row['start_line'], row['name']), [])
        if len(nodes) == 1 and row['kind'] in {'function', 'method', 'test'} and row['provenance'] == 'go-regex':
            updates.append((row, nodes[0].end_point.row + 1, 'go-function-declaration',
                            _receiver_type(nodes[0])))
        nodes = type_nodes.get((row['start_line'], row['name']), [])
        if len(nodes) == 1 and row['kind'] in {'class', 'interface', 'type_alias'} and row['provenance'] == 'go-regex':
            updates.append((row, nodes[0].end_point.row + 1, 'go-type-declaration', None))
    if source_path and source_hash:
        module = PurePosixPath(source_path).with_suffix('').as_posix().replace('/', '.')
        for (start, name), nodes in spans.items():
            if (start, name) in existing:
                continue
            for node in nodes:
                method = node.type == 'method_declaration'
                # A source location distinguishes receivers without pretending to
                # resolve their generic arguments, aliases or runtime dispatch.
                owner = module + '.__receiver_L' + str(start) if method else module
                discovered.append({'name': name, 'qualified_name': owner + '.' + name,
                    'kind': 'method' if method else 'function', 'file_path': source_path,
                    'file_hash': source_hash, 'start_line': start, 'end_line': node.end_point.row + 1,
                    'provenance': 'go-tree-sitter-source', 'source_extent': 'go-function-declaration',
                    **({'receiver_type': _receiver_type(node)} if _receiver_type(node) else {}),
                    'navigation_only': True, 'identity_unverified': True,
                    'interpretation': 'Current Go declaration syntax only; receiver source locations '
                                      'are not resolved types. No build, type or execution proof.'})
        for (start, name), nodes in type_nodes.items():
            if (start, name) in existing:
                continue
            for node in nodes:
                discovered.append({'name':name, 'qualified_name':module + '.' + name,
                    'kind':'type_alias' if node.type == 'type_alias' else 'class',
                    'file_path':source_path, 'file_hash':source_hash, 'start_line':start,
                    'end_line':node.end_point.row + 1, 'provenance':'go-tree-sitter-source',
                    'source_extent':'go-type-declaration', 'navigation_only':True,
                    'identity_unverified':True,
                    'interpretation':'Current Go type declaration syntax only, not type checking or build selection.'})
    if time.monotonic() >= deadline:
        return 'time_budget'
    for row, end, extent, receiver in updates:
        row.update(end_line=end, source_extent=extent)
        if extent == 'go-function-declaration' and (comment := documentation.get((row['start_line'], row['name']))):
            row['source_documentation'] = comment
        if receiver:
            row['receiver_type'] = receiver
    # The fallback analyzer synthesizes receiver classes at method headers.
    # They are not type declarations and otherwise tie with one-line methods
    # during line lookup. Remove only these disproven transient locations.
    declarations[:] = [row for row in declarations if not (
        row['provenance'] == 'go-regex' and row['kind'] == 'class'
        and row['start_line'] in method_lines
        and (row['start_line'], row['name']) not in type_locations)]
    declarations.extend(discovered)
    for row in discovered:
        if row['source_extent'] == 'go-function-declaration' and (comment := documentation.get((row['start_line'], row['name']))):
            row['source_documentation'] = comment
    return 'verified_syntax'

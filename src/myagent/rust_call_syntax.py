"""Rust call expressions supplement the legacy index without expanding macros."""
from __future__ import annotations


def parse_calls(source: str):
    from tree_sitter import Language, Parser
    import tree_sitter_rust

    root = Parser(Language(tree_sitter_rust.language())).parse(source.encode('utf8')).root_node

    def spelling(node):
        while node.type in {'parenthesized_expression', 'generic_function'}:
            child = node.child_by_field_name('function')
            if child is None and len(node.named_children) == 1:
                child = node.named_children[0]
            if child is None:
                return None
            node = child
        if node.type in {'identifier', 'field_identifier', 'self', 'super', 'crate'}:
            return node.text.decode('utf8')
        if node.type == 'field_expression':
            value, field = node.child_by_field_name('value'), node.child_by_field_name('field')
            if value is not None and field is not None and field.type == 'field_identifier':
                return (spelling(value) or '<receiver>') + '.' + field.text.decode('utf8')
        if node.type == 'scoped_identifier':
            path, name = node.child_by_field_name('path'), node.child_by_field_name('name')
            prefix = spelling(path) if path is not None else None
            if prefix is not None and name is not None:
                return prefix + '::' + name.text.decode('utf8')
        return None

    by_line, pending = {}, [root]
    while pending:
        node = pending.pop()
        if node.type in {'macro_definition', 'macro_invocation', 'line_comment', 'block_comment',
                         'string_literal', 'raw_string_literal', 'char_literal'}:
            continue
        if node.type == 'call_expression':
            function = node.child_by_field_name('function')
            arguments = node.child_by_field_name('arguments')
            if (function is not None and arguments is not None
                    and not function.has_error and not arguments.has_error):
                name = spelling(function)
                if name:
                    args = [n.text.decode('utf8') for n in arguments.named_children
                            if n.type not in {'line_comment', 'block_comment'}]
                    by_line.setdefault(node.start_point.row + 1, []).append((name, args))
        pending.extend(reversed(node.named_children))
    return root, by_line

"""Go call spellings from syntax, without receiver/type or build resolution."""
from __future__ import annotations


def call_sites(source: str) -> dict[int, list[tuple[str, list[str]]]]:
    # This parser ships with the MCP runtime. Do not silently fall back to the
    # line regex under the same derivation version when it cannot be loaded.
    from tree_sitter import Language, Parser
    import tree_sitter_go

    tree = Parser(Language(tree_sitter_go.language())).parse(source.encode('utf-8'))

    def spelling(node):
        while node.type == 'parenthesized_expression' and len(node.named_children) == 1:
            node = node.named_children[0]
        if node.type in {'identifier', 'field_identifier'}:
            return node.text.decode('utf-8')
        if node.type == 'selector_expression':
            field = node.child_by_field_name('field')
            operand = node.child_by_field_name('operand')
            if field is not None and operand is not None:
                prefix = spelling(operand)
                return (prefix or '<receiver>') + '.' + field.text.decode('utf-8')
        # A computed receiver is not the same declaration as its method leaf.
        # Other callable expressions (including ambiguous conversions) are not
        # resolved to declarations by guessing a last identifier.
        return None

    by_line = {}
    pending = [tree.root_node]
    while pending:
        node = pending.pop()
        if node.type in {'comment', 'interpreted_string_literal', 'raw_string_literal', 'rune_literal'}:
            continue
        if node.type == 'call_expression':
            function = node.child_by_field_name('function')
            arguments = node.child_by_field_name('arguments')
            if (function is not None and arguments is not None
                    and not function.has_error and not arguments.has_error):
                name = spelling(function)
                if name:
                    args = [child.text.decode('utf-8') for child in arguments.named_children
                            if child.type != 'comment']
                    by_line.setdefault(node.start_point.row + 1, []).append((name, args))
        # Descending into arguments retains inner calls as well as their outer
        # calls. Recovery nodes cannot manufacture a call from a string/comment.
        pending.extend(reversed(node.named_children))
    return by_line

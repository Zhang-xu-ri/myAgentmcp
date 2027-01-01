"""Local JS/TS conditions shared by HTTP requests and function calls."""

import time

from .client_parameters import _span, evidence_sources
from .javascript_flow import CALLABLES
from .javascript_parameters import _items


_UNKNOWN = object()
_COMPLEX = {
    "try_statement", "catch_clause", "finally_clause", "switch_statement", "switch_case",
    "switch_default", "while_statement", "do_statement", "for_statement", "for_in_statement",
    "labeled_statement", "with_statement",
}
_SHORT_CIRCUIT = {b"&&": True, b"||": False, b"??": "nullish"}


def _exit(stmt, deadline, depth=0):
    """Return a definite exit node, None for normal flow, or an uncertain result."""
    if stmt is None:
        return None
    if depth >= 8 or time.monotonic() >= deadline:
        return _UNKNOWN
    if stmt.type in ("return_statement", "throw_statement"):
        return stmt
    if stmt.type in _COMPLEX or stmt.type in ("break_statement", "continue_statement"):
        return _UNKNOWN
    if stmt.type in ("statement_block", "else_clause"):
        if stmt.named_child_count > 48:
            return _UNKNOWN
        result = None
        for child in _items(stmt):
            outcome = _exit(child, deadline, depth + 1)
            if outcome is _UNKNOWN:
                result = _UNKNOWN
            elif outcome is not None:
                return outcome
        return result
    if stmt.type == "if_statement":
        # An exit on only some nested paths cannot exclude the entire outer arm.
        for field in ("consequence", "alternative"):
            if _exit(stmt.child_by_field_name(field), deadline, depth + 1) is not None:
                return _UNKNOWN
    # Never search expressions or declarations for a return in a callback.
    return None


def _optional_call(call):
    function = call.child_by_field_name("function")
    return bool(function and b"?." in function.text) or any(
        child.type in ("optional_chain", "?.") for child in call.children
    )


def call_conditions(call, deadline):
    """Pair each guard with its exact node, stopping at the nearest function."""
    guards, spans = [], set()
    incomplete = _optional_call(call)

    def record(test, expected, kind, *, exit_node=None):
        nonlocal incomplete
        if not test or len(guards) >= 8 or test.end_byte - test.start_byte > 640:
            incomplete = True
            return
        span = _span(test)
        while test.type == "parenthesized_expression":
            children = _items(test)
            if len(children) != 1:
                incomplete = True
                return
            test = children[0]
        # Match the physical lines used in SourcePacket on Windows and Unix.
        expression = test.text.decode().replace("\r\n", "\n")
        if len(expression) > 160:
            incomplete = True
            return
        row = {"expression": expression, "expected": expected, "kind": kind,
               "line": test.start_point.row + 1, "column": test.start_point.column}
        spans.add(span)
        if exit_node:
            line = exit_node.start_point.row + 1
            row.update(exit_line=line, exit_kind=exit_node.type.removesuffix("_statement"))
            spans.add((line, line))
        guards.append((row, test))

    node = call
    remaining = 96
    for _ in range(64):
        if time.monotonic() >= deadline:
            incomplete = True
            break
        parent = node.parent
        if not parent:
            break
        kind = parent.type
        if kind in CALLABLES:
            incomplete |= node != parent.child_by_field_name("body")
            break
        if kind == "class_body":
            incomplete = True
            break
        if kind in ("if_statement", "ternary_expression"):
            positive = node == parent.child_by_field_name("consequence")
            if positive or node == parent.child_by_field_name("alternative"):
                arm = "ternary" if kind == "ternary_expression" else ("if" if positive else "else")
                record(parent.child_by_field_name("condition"), positive, arm)
                if arm == "else":
                    spans.add((node.start_point.row + 1, node.start_point.row + 1))
        elif kind in ("binary_expression", "augmented_assignment_expression"):
            operator = parent.child_by_field_name("operator")
            if operator and node == parent.child_by_field_name("right"):
                op = operator.text.removesuffix(b"=")
                if op in _SHORT_CIRCUIT:
                    record(parent.child_by_field_name("left"), _SHORT_CIRCUIT[op], operator.text.decode())
        elif kind in ("statement_block", "program"):
            # A prior if with a returning arm is a sibling, not an ancestor.
            previous = node.prev_named_sibling
            while previous:
                if remaining <= 0 or time.monotonic() >= deadline:
                    incomplete = True
                    break
                remaining -= 1
                if previous.type == "if_statement":
                    yes = _exit(previous.child_by_field_name("consequence"), deadline)
                    alternative = previous.child_by_field_name("alternative")
                    no = _exit(alternative, deadline)
                    incomplete |= yes is _UNKNOWN or no is _UNKNOWN
                    exits_yes = yes is not None and yes is not _UNKNOWN
                    exits_no = no is not None and no is not _UNKNOWN
                    if exits_yes and exits_no:
                        incomplete = True
                        break
                    if exits_yes or exits_no:
                        record(previous.child_by_field_name("condition"), exits_no, "early_exit",
                               exit_node=yes if exits_yes else no)
                        if exits_no:
                            line = alternative.start_point.row + 1
                            spans.add((line, line))
                elif _exit(previous, deadline) is not None:
                    incomplete = True
                previous = previous.prev_named_sibling
        elif kind == "call_expression" and node.type == "arguments" and _optional_call(parent):
            incomplete = True
        elif kind in _COMPLEX or kind in ("assignment_pattern", "object_assignment_pattern"):
            incomplete = True
        node = parent
    else:
        incomplete = True

    if incomplete:
        status = "partial" if guards else "unresolved"
    else:
        status = "guarded" if guards else "no_guard_found"
    return tuple(reversed(guards)), tuple(sorted(spans)), status


def request_conditions(call, deadline):
    guards, spans, status = call_conditions(call, deadline)
    return tuple(row for row, _ in guards), spans, status


def attach_conditions(packet, path, request, site, deadline):
    """Avoid publishing an inferred guard without its test and exit witnesses."""
    sources = evidence_sources(
        packet, path, request["source_id"], site.condition_spans, "client_condition", deadline,
    )
    if sources is None:
        request.update(conditions=[], condition_status="unresolved", conditions_truncated=True)
        return
    if sources:
        request["condition_source_ids"] = sources
    request.update(conditions=list(site.conditions), condition_status=site.condition_status)

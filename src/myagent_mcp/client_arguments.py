"""Match Vue boolean arguments to the local guards of one exported HTTP wrapper."""

import time
from dataclasses import dataclass

from .client_parameters import _local_values, _properties, _span, evidence_sources
from .javascript_parameters import _items, _walk, parameters


@dataclass(frozen=True)
class BranchMatch:
    status: str
    values: dict
    spans: tuple = ()
    formal_spans: tuple = ()


def _test_node(function, condition):
    """Find the exact expression in the cached tree, including multiline UTF-8 tests."""
    start = condition["line"] - 1, condition["column"]
    lines = condition["expression"].split("\n")
    end_col = (start[1] if len(lines) == 1 else 0) + len(lines[-1].encode())
    node = function.named_descendant_for_point_range(start, (start[0] + len(lines) - 1, end_col))
    if node and node.text.decode().replace("\r\n", "\n") == condition["expression"]:
        return node


def _stable_formals(function, tests, deadline):
    """Reject rebinding, object writes and potential escapes before the tests."""
    single = function.child_by_field_name("parameter")
    if single and single.type == "identifier":
        slots = {single.text.decode(): (0, single)}
    else:
        formal = parameters(function)
        if any(meta["default_expression"] not in (None, "true", "false", "null") for _, meta in formal.values()):
            return {}
        slots = {name: (meta["position"] - 1, node) for name, (node, meta) in formal.items()}
    controls = {test for test, _ in tests}
    end = max(test.end_byte for test in controls)
    for index, ref in enumerate(_walk(function.child_by_field_name("body"))):
        if index >= 4096 or ref.named_child_count > 256 or time.monotonic() >= deadline:
            return {}
        if not slots or ref.start_byte >= end:
            break
        if ref.type not in ("identifier", "shorthand_property_identifier", "shorthand_property_identifier_pattern"):
            continue
        name = ref.text.decode()
        if name in ("eval", "arguments"):
            return {}
        if name not in slots:
            continue
        value, parent = ref, ref.parent
        # A field read used to build a payload is common before the guard.
        if parent.type == "member_expression" and parent.child_by_field_name("object") == ref:
            value, parent = parent, parent.parent
            if parent.type in ("pair", "variable_declarator", "template_substitution"):
                continue
        # Only permit operators on the way to a known test. An expression such
        # as 'const copy = opts || {}' outside a test can leak the original object.
        while value not in controls and parent.type in ("parenthesized_expression", "binary_expression",
                                                       "unary_expression", "non_null_expression"):
            if parent.type == "unary_expression" and parent.child_by_field_name("operator").text != b"!":
                break
            value, parent = parent, parent.parent
        if value not in controls:
            slots.pop(name)
    return slots


def branch_plan(function, site, deadline):
    """Bind positions once per HTTP request, independently of the number of callers."""
    if not function or site.condition_status != "guarded" or not site.conditions:
        return
    tests = [(_test_node(function, c), c["expected"]) for c in site.conditions]
    if any(node is None for node, _ in tests):
        return
    slots = _stable_formals(function, tests, deadline)
    if slots:
        return tests, slots


def _boolean(node, resolve, depth=0, *, truth_only=False):
    """Three-valued evaluation of a small, side-effect-free subset of JS."""
    if node is None or depth >= 12:
        return None
    kind = node.type
    if kind in ("true", "false"):
        return kind == "true"
    if kind in ("identifier", "member_expression", "shorthand_property_identifier"):
        return resolve(node)
    if kind == "parenthesized_expression" and node.named_child_count <= 8:
        children = _items(node)
        return _boolean(children[0], resolve, depth + 1, truth_only=truth_only) if len(children) == 1 else None
    operator = node.child_by_field_name("operator")
    if kind == "unary_expression" and operator and operator.text == b"!":
        value = _boolean(node.child_by_field_name("argument"), resolve, depth + 1, truth_only=True)
        return None if value is None else not value
    if kind != "binary_expression" or not operator or operator.text not in (b"&&", b"||", b"===", b"!=="):
        return None
    logical = operator.text in (b"&&", b"||")
    truth_only = logical and truth_only
    left = _boolean(node.child_by_field_name("left"), resolve, depth + 1, truth_only=truth_only)
    # JS short-circuit operators return an operand. In a strict comparison
    # 'unknown && false' can be falsy without being the Boolean false.
    stop = operator.text == b"||"
    if logical and left is stop:
        return left
    right = _boolean(node.child_by_field_name("right"), resolve, depth + 1, truth_only=truth_only)
    if logical:
        return right if left is not None or (truth_only and right is stop) else None
    if left is not None and right is not None:
        return (left == right) == (operator.text == b"===")


def match_arguments(plan, call, deadline):
    """Read only arguments that guard this route. Never execute JS or assume a missing field is false."""
    if not plan or not call or time.monotonic() >= deadline:
        return BranchMatch("unknown", {})
    tests, slots = plan
    arguments = call.child_by_field_name("arguments")
    if not arguments or arguments.named_child_count > 64:
        return BranchMatch("unknown", {})
    args = _items(arguments)
    values, spans, formal_spans = {}, set(), set()
    bindings = None

    def local(node):
        nonlocal bindings
        if node.start_byte < call.start_byte or node.type not in ("identifier", "shorthand_property_identifier"):
            return None
        if bindings is None:
            bindings = _local_values(call, deadline, script_setup=True)
        init = bindings.get(node.text.decode())
        if init:
            spans.add(_span(init.parent))
        return init

    def literal(ref):
        return _boolean(local(ref), lambda _: None)

    def resolve(ref):
        field = None
        if ref.type == "member_expression":
            key = ref.child_by_field_name("property")
            ref = ref.child_by_field_name("object")
            if not ref or ref.type != "identifier" or not key or key.type != "property_identifier":
                return None
            field = key.text.decode()
        name = ref.text.decode()
        if name not in slots:
            return None
        index, formal = slots[name]
        if index >= len(args) or any(arg.type == "spread_element" for arg in args[:index + 1]):
            return None
        arg = args[index]
        formal_spans.add(_span(formal))
        spans.add(_span(arg))
        if field:
            obj = local(arg) or arg
            if obj.type != "object":
                return None
            fields = _properties(obj, {field})
            if not fields or field not in fields:
                return None
            arg = fields[field]
            name += "." + field
        value = _boolean(arg, literal)
        if value is not None:
            values[name] = value
        return value

    status = "matched"
    for node, expected in tests:
        result = _boolean(node, resolve, truth_only=isinstance(expected, bool))
        if result is None:
            status = "unknown"
        elif result != expected:
            status = "excluded"
            break
    if time.monotonic() >= deadline or not values:
        return BranchMatch("unknown", {})
    return BranchMatch(status, values, tuple(sorted(spans)), tuple(sorted(formal_spans)))


@dataclass
class UsageEvidence:
    api: str
    request: dict
    path: str
    usage: dict
    button: dict | None
    match: BranchMatch

    def attach(self, packet, deadline):
        if self.request.get("condition_status") != "guarded" or not self.match.values:
            return
        formal = evidence_sources(packet, self.api, self.request["source_id"], self.match.formal_spans,
                                  "client_formal", deadline)
        if formal is None:
            return
        actual = evidence_sources(packet, self.path, self.usage["source_id"], self.match.spans,
                                  "client_argument", deadline)
        if actual is None:
            return
        self.usage.update(branch_match=self.match.status, argument_values=self.match.values)
        if formal or actual:
            self.usage["argument_source_ids"] = formal + actual
        if self.button:
            self.button["branch_match"] = self.match.status

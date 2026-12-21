"""Bounded JS/TS test syntax witnesses, never runtime coverage or identities."""
from __future__ import annotations

import hashlib
from pathlib import PurePosixPath
import re
import time

from .javascript_flow import CALLABLES

EXTENSIONS = {'.js', '.jsx', '.mjs', '.cjs', '.ts', '.tsx', '.mts', '.cts'}


def _linked_constructors(packet, path, tree, caller, runtime, deadline):
    """Match a default import directly or via one wrapper importing the caller."""
    from .nearby_calls import _matches_module, _unshadowed
    from .completion_imports import local_import_paths
    from myagent.errors import PolicyError

    def imports(root):
        for stmt in root.named_children:
            if time.monotonic() >= deadline:
                break
            if stmt.type != 'import_statement' or any(c.type == 'type' for c in stmt.children):
                continue
            src = stmt.child_by_field_name('source')
            clause = next((c for c in stmt.named_children if c.type == 'import_clause'), None)
            if src and clause and clause.named_child_count and clause.named_child(0).type == 'identifier':
                module = src.text[1:-1].decode()
                if module.startswith(('./','../')):
                    yield clause.named_child(0).text, module

    linked = {}
    for name, module in imports(tree):
        if _matches_module(packet,caller,PurePosixPath(path),module,deadline):
            linked[name] = True
            continue
        base = module.rsplit('.',1)[0] if module.endswith(('.js','.mjs','.cjs')) else module
        options = local_import_paths(packet,path,base,deadline=deadline)
        if len(options) != 1:
            continue
        wrapper, = options
        if not _matches_module(packet,wrapper,PurePosixPath(path),module,deadline):
            continue
        try:
            if packet.workspace.require_readable(wrapper)[1].stat().st_size > 128000:
                continue
            packet.read(wrapper)
        except (OSError, PolicyError, ValueError):
            continue
        lang = 'tsx' if wrapper.endswith('.tsx') else 'typescript' if wrapper.endswith(('.ts','.mts','.cts')) else 'javascript'
        if not runtime.can_parse('typescript' if lang=='tsx' else lang):
            continue
        root = runtime._package.get_parser(lang).parse(packet.texts[wrapper].encode()).root_node
        if not root.has_error and any(_matches_module(packet,caller,PurePosixPath(wrapper),child,deadline)
                                      for _,child in imports(root)):
            linked[name] = True
    return _unshadowed(tree,linked,deadline)


def collection_example(engine, snippets):
    """Look for an ordered result with repeated input keys in public test source."""
    from .code_context import SourcePacket
    from .test_evidence import _test_paths
    from myagent.errors import PolicyError
    from itertools import islice
    import re

    keys, callers = set(), set()
    for row in snippets:
        context = row.get('call_context', {})
        if not context.get('collection_reads') or not context.get('call_complete') or not context.get('direct_export'):
            continue
        callers.add(row['file_path'])
        for arg in context['argument_setup_candidates'].values():
            if arg.get('inline_arrow'):
                fields = re.findall(r'\.([\w$]+)',arg['expression'].partition('=>')[2])
                keys.update(k for k in fields if fields.count(k)>1)
    if not keys or len(callers)!=1:
        return None
    caller, = callers
    deadline = time.monotonic()+0.35
    for path in islice(_test_paths(engine.workspace, deadline, {}), 24):
        if time.monotonic() >= deadline:
            break
        if PurePosixPath(path).suffix not in EXTENSIONS:
            continue
        packet = SourcePacket(engine.workspace, max_chars=1600)
        try:
            relative, file = engine.workspace.require_readable(path)
            if relative != path or file.stat().st_size > 256000:
                continue
            digest, _ = packet.read(path)
        except (OSError, PolicyError, ValueError):
            continue
        source = packet.texts[path]
        if not any(key in source for key in keys):
            continue
        _, window = javascript_test_window(path,source,keys,preferred_names=(),runtime=engine.index.tree_sitter,
                                           deadline=deadline,repeated_inputs=(packet,caller))
        if not window:
            continue
        packet.add(path,window['start'],window['end'],role='repeated_input_test',expected_hash=digest,
                   metadata={'identity_unverified':True,'executed':False})
        if (packet.snippets and not packet.snippets[0]['range_truncated'] and all(
                engine.workspace.hash_file(p,allow_missing=True)==sha for p,(sha,_) in packet.files.items())):
            return packet.snippets[0]


def javascript_test_window(path, source, names, *, preferred_names, runtime, deadline, diagnostic_texts=(),
                           named_group_budget=0, repeated_inputs=False, completion=False):
    """Return (parser_used, window). Unsupported parsers keep lexical navigation."""
    suffix = PurePosixPath(path).suffix.lower()
    if suffix not in EXTENSIONS or runtime is None:
        return False, None
    language = 'typescript' if suffix in {'.ts', '.tsx', '.mts', '.cts'} else 'javascript'
    data = source.encode('utf-8')
    if len(data) > 256_000 or time.monotonic() >= deadline or not runtime.can_parse(language):
        return False, None
    try:
        tree = runtime._package.get_parser('tsx' if suffix == '.tsx' else language).parse(data)
    except Exception:
        return False, None
    if tree.root_node.has_error:
        return True, None

    def text(node):
        return data[node.start_byte:node.end_byte].decode('utf-8') if node is not None else ''

    def args(node):
        arguments = node.child_by_field_name('arguments')
        return [child for child in arguments.named_children if child.type != 'comment'] if arguments else []

    # A single bounded traversal supplies lexical callable ownership. Imports
    # are inspected separately; strings/comments cannot become symbol uses.
    pending, nodes, aliases = [(tree.root_node, None)], [], {name: name for name in names}
    while pending:
        if len(nodes) >= 20_000 or time.monotonic() >= deadline:
            return True, None
        node, owner = pending.pop()
        if node.type in {'comment', 'string', 'regex'}:
            continue
        if node.type == 'import_statement':
            parts = list(node.named_children)
            while parts:
                part = parts.pop()
                if part.type == 'import_specifier':
                    original = text(part.child_by_field_name('name'))
                    local = text(part.child_by_field_name('alias')) or original
                    if original in names:
                        aliases[local] = original
                parts.extend(part.named_children)
            continue
        nodes.append((node, owner))
        current = node if node.type in CALLABLES else owner
        pending.extend((child, current) for child in reversed(node.named_children))

    def test_callback(owner):
        if owner is None or owner.parent is None or owner.parent.type != 'arguments':
            return None
        call = owner.parent.parent
        if call is None or call.type != 'call_expression':
            return None
        function = text(call.child_by_field_name('function'))
        if function not in {'test', 'it', 'test.only', 'test.skip', 'test.todo', 'it.only', 'it.skip', 'it.todo'}:
            return None
        parameters = args(call)
        return text(parameters[0])[:160] if parameters and parameters[0].type == 'string' else '<dynamic test name>'

    uses, inputs = [], {}
    if repeated_inputs:
        packet, caller = repeated_inputs
        linked = _linked_constructors(packet,path,tree.root_node,caller,runtime,deadline)
        if not linked:
            return True, None
    for node, owner in nodes:
        if node.type not in {'identifier', 'property_identifier', 'shorthand_property_identifier'}:
            continue
        spelling = text(node)
        if spelling not in aliases:
            continue
        parent = node.parent
        if repeated_inputs:
            if (not parent or parent.type != 'pair' or parent.child_by_field_name('key') != node
                    or not test_callback(owner) or parent.parent.parent.type != 'arguments'):
                continue
            value = parent.child_by_field_name('value')
            call = parent.parent.parent.parent
            if not value or value.type not in ('number','string') or call.type != 'call_expression':
                continue
            fn = call.child_by_field_name('function')
            receiver = fn.child_by_field_name('object') if fn and fn.type=='member_expression' else None
            if not receiver or receiver.type!='identifier':
                continue
            block = owner.child_by_field_name('body')
            if not block or call.parent.type!='expression_statement' or call.parent.parent != block or block.named_child_count > 80:
                continue
            if not any(stmt.type=='lexical_declaration' and stmt.child(0).type=='const'
                       and stmt.end_byte < call.start_byte and binding.type=='variable_declarator'
                       and binding.child_by_field_name('name').text==receiver.text
                       and (init := binding.child_by_field_name('value')) and init.type=='new_expression'
                       and init.child_by_field_name('constructor').text in linked
                       for stmt in block.named_children for binding in stmt.named_children):
                continue
            key = (owner.start_byte, text(call.child_by_field_name('function')), spelling, text(value))
            first = inputs.setdefault(key, call.start_byte)
            if first != call.start_byte:
                uses.append((False,False,node.start_byte,node,owner,spelling))
            continue
        if (parent is not None and (parent.type in {'formal_parameters', 'required_parameter', 'optional_parameter', 'import_specifier'}
                or (parent.type in CALLABLES | {'variable_declarator', 'pair'}
                    and node in (parent.child_by_field_name('name'), parent.child_by_field_name('key'))))):
            continue
        matched = aliases[spelling]
        uses.append((bool(preferred_names) and matched not in preferred_names,
                     test_callback(owner) is None, node.start_byte, node, owner, matched))
    def assertion_parts(node):
        function = node.child_by_field_name('function')
        parameters = args(node)
        if function is None or function.type != 'member_expression':
            return None
        method = text(function.child_by_field_name('property'))
        base = function.child_by_field_name('object')
        modifiers = []
        while base is not None and base.type == 'member_expression':
            modifiers.insert(0, text(base.child_by_field_name('property')))
            base = base.child_by_field_name('object')
        if (base is not None and base.type == 'call_expression'
                and text(base.child_by_field_name('function')) in {'expect', 'expect.soft'} and args(base)):
            return args(base)[0], parameters[0] if parameters else None, 'expect_matcher', '.'.join([*modifiers, method])
        operator = text(function)
        if operator in {'assert.equal', 'assert.strictEqual', 'assert.deepEqual', 'assert.deepStrictEqual',
                        'assert.notEqual', 'assert.notStrictEqual', 'assert.notDeepEqual', 'assert.notDeepStrictEqual'} and len(parameters) >= 2:
            return parameters[0], parameters[1], 'node_assert', operator
        return None

    if diagnostic_texts:
        for node, owner in nodes:
            if time.monotonic() >= deadline:
                break
            if node.type != 'call_expression' or test_callback(owner) is None:
                continue
            parts = assertion_parts(node)
            if parts is None or parts[1] is None:
                continue
            fragments, pending_parts, visited = [], [parts[1]], 0
            while pending_parts:
                visited += 1
                if visited > 20000 or time.monotonic() >= deadline:
                    return True, None
                part = pending_parts.pop()
                if part.type in CALLABLES | {'comment', 'template_substitution'}:
                    continue
                if part.type == 'string_fragment':
                    fragments.append(text(part))
                pending_parts.extend(part.named_children)
            matched = [d for d in diagnostic_texts if any(d['text'] in fragment for fragment in fragments)]
            if matched:
                uses.append((True, False, node.start_byte, node, owner, matched))
    if not uses:
        return True, None
    def make_window(selected):
        _, _, _, use, owner, matched = selected
        number = use.start_point.row + 1
        owner_start = owner.start_point.row + 1 if owner else 1
        owner_end = owner.end_point.row + 1 if owner else source.count('\n') + 1
        start = owner_start if number - owner_start < 20 else max(owner_start, number - 4)
        end = min(owner_end, number + 55)
        # A test may call the API inside a promise callback or an IIFE. Show
        # its enclosing test when short, but keep assertion ownership lexical.
        enclosing = None
        if owner and not test_callback(owner):
            parent = owner.parent
            while parent and parent.end_byte-parent.start_byte <= 1800:
                if parent.type in CALLABLES and test_callback(parent):
                    first, last = parent.parent.parent.start_point.row+1, parent.parent.parent.end_point.row+1
                    if last-first <= 44:
                        start, end = first, last
                        enclosing = {'line':first,'end_line':last,'selection':'enclosing_test',
                                     'scope':'Outer test context only. Structured assertions belong to the nested callback.'}
                    break
                parent = parent.parent
        assertions = []
        for node, lexical_owner in nodes:
            if node.type != 'call_expression' or lexical_owner != owner:
                continue
            line, last = node.start_point.row + 1, node.end_point.row + 1
            if not start <= line <= last <= end:
                continue
            parts = assertion_parts(node)
            if parts is None:
                continue
            observed, expected, assertion_style, operator = parts
            expression, expectation = text(observed), text(expected) if expected is not None else None
            assertions.append({'line': line, 'end_line': last, 'observed_expression': expression[:180],
                'observed_expression_truncated': len(expression) > 180,
                'expected_expression': expectation[:240] if expectation is not None else None,
                'expected_expression_truncated': bool(expectation and len(expectation) > 240),
                'operator': operator[:100], 'assertion_style': assertion_style,
                'syntax_hash': hashlib.sha256(data[node.start_byte:node.end_byte]).hexdigest(), 'keys': [],
                'provenance': 'current-javascript-test-syntax', 'identity_unverified': True})
            if len(assertions) >= 6:
                break
        group_context = enclosing
        if test_callback(owner):
            # Keep a small enclosing test group intact. Sampling its first
            # three callbacks otherwise hides adjacent boundary cases, even
            # when the whole group fits in the existing excerpt budget.
            parent = owner.parent
            while parent is not None and parent.type not in CALLABLES:
                parent = parent.parent
            if parent is not None and parent.parent is not None and parent.parent.type == 'arguments':
                group = parent.parent.parent
                if (group is not None and group.type == 'call_expression'
                        and text(group.child_by_field_name('function')) in
                        {'describe', 'describe.only', 'describe.skip', 'suite', 'suite.only', 'suite.skip'}):
                    first, last = group.start_point.row + 1, group.end_point.row + 1
                    parameters = args(group)
                    title = text(parameters[0]) if parameters and parameters[0].type == 'string' else ''
                    exact_name = title[1:-1] in names if title else False
                    small = last - first < 60 and len(text(group)) <= 1400
                    cost = sum(len(f'{n}: {row}') + 1 for n, row in enumerate(
                        source.replace('\r\n', '\n').replace('\r', '\n').split('\n')[first-1:last], first))
                    named = exact_name and last - first < 120 and cost <= min(5000, named_group_budget)
                    if small or named:
                        start, end = first, last
                        group_context = {'line': start, 'end_line': end,
                            **({'selection': 'exact_target_suite_name', 'source_chars': cost} if named else {}),
                            'scope': 'Enclosing group source; extracted assertions still belong only to the selected callback.'}
        return {'match_line': number, 'start': start, 'end': end, 'assertions': assertions,
            **({'group_context': group_context} if group_context else {}),
            'matched_query_names': [] if isinstance(matched, list) else [matched],
            **({'selection': 'diagnostic_text', 'matched_diagnostics': matched} if isinstance(matched, list) else {}),
            'test_selector': None, 'test_name': test_callback(owner),
            'declaration_truncated': owner is None or start > owner_start or end < owner_end,
            'assertion_syntax': 'native_javascript', 'scope': 'same_lexical_callable; runtime_execution_unverified'}

    # A teardown call and the behavior under test often share a spelling.
    # Only promote a literal title when its own callback also calls the target.
    titles, adjacent = {}, {}
    if completion and preferred_names:
        for _, _, _, node, owner, matched in uses:
            if time.monotonic() >= deadline or len(titles) >= 12:
                break
            if not owner or owner.start_byte in titles or matched not in preferred_names:
                continue
            callee = node.parent if node.parent.type == 'member_expression' else node
            call = callee.parent
            if (not call or call.type != 'call_expression' or call.child_by_field_name('function') != callee
                    or (callee != node and callee.child_by_field_name('property') != node)):
                continue
            title = test_callback(owner)
            if (not title or title[0] not in "'\"" or len(title) >= 160
                    or not re.search(r'(?<![\w$])'+re.escape(matched)+r'(?![\w$])',title)):
                continue
            test = owner.parent.parent
            titles[owner.start_byte] = dict(title=title, line=args(test)[0].start_point.row+1,
                                            call_line=node.start_point.row+1, driver=text(test.child_by_field_name('function')))
            # Retain the *actual* statement sequence. An assertion after an
            # await, a nested callback, or another operation is not equivalent.
            if callee == node or call.parent.type != 'expression_statement' or call.parent.parent != owner.child_by_field_name('body'):
                continue
            receiver = callee.child_by_field_name('object')
            if receiver.type != 'identifier':
                continue
            statement = call.parent.next_named_sibling
            while statement and statement.type == 'comment':
                statement = statement.next_named_sibling
            if not statement or statement.type != 'expression_statement' or len(statement.named_children)!=1:
                continue
            check = statement.named_children[0]
            parts = assertion_parts(check) if check.type == 'call_expression' else None
            if (not parts or parts[0].type != 'member_expression'
                    or parts[0].child_by_field_name('object').text != receiver.text
                    or re.search(rb'\bawait\b', statement.text)):
                continue
            if parts[2] == 'expect_matcher' and any(s in parts[3].split('.') for s in ('resolves','rejects')):
                continue
            first, last = call.start_point.row+1, statement.end_point.row+1
            if last-first <= 6 and statement.end_byte-call.start_byte <= 420:
                adjacent[owner.start_byte] = dict(line=first, end_line=last, field=text(parts[0].child_by_field_name('property')))
    def rank(row):
        return (row[0], row[1], not (row[4] and row[4].start_byte in titles), row[2])

    windows, seen = [], set()
    for use in sorted(uses, key=rank):
        owner = use[4]
        key = owner.start_byte if owner is not None else -1
        if key in seen:
            continue
        seen.add(key)
        window = make_window(use)
        if repeated_inputs:
            if (not window['declaration_truncated'] and any(
                    a['line'] >= window['match_line'] and a['operator'] in
                    ('assert.deepEqual','assert.deepStrictEqual','toEqual','toStrictEqual')
                    and (a.get('expected_expression') or '').startswith('[') for a in window['assertions'])):
                return True, window
            if len(seen) >= 8 or time.monotonic() >= deadline:
                break
            continue
        windows.append(window)
        if len(windows) == 3 or time.monotonic() >= deadline:
            break
    if not windows:
        return True, None
    if diagnostic_texts and windows[0].get('selection') == 'diagnostic_text':
        # Return one contrasting test using the same awaited driver in the
        # same statement block. Callee spelling is only a navigation hint.
        anchor = min(uses, key=lambda row: row[:3])[4]
        def statement_block(owner):
            call = owner.parent.parent
            statement = call.parent
            return statement.parent if statement.type == 'expression_statement' else None

        block = statement_block(anchor)
        drivers = {}
        excluded = {row[4].start_byte for row in uses}
        for node, owner in nodes:
            if time.monotonic() >= deadline:
                break
            if node.type != 'call_expression' or node.parent.type != 'await_expression' or not test_callback(owner):
                continue
            fn = node.child_by_field_name('function')
            if fn is not None and fn.type == 'identifier' and block is not None and statement_block(owner) == block:
                drivers.setdefault(text(fn), []).append((node, owner))
        for calls in drivers.values():
            anchor_call = next((node for node, owner in calls if owner == anchor), None)
            if anchor_call is None:
                continue
            peer = next(((node, owner) for node, owner in calls if owner.start_byte not in excluded), None)
            if peer and time.monotonic() < deadline:
                node, owner = peer
                adjacent = make_window((True, False, node.start_byte, node, owner, []))
                if adjacent['assertions'] and windows[0]['start'] <= anchor_call.start_point.row + 1 <= windows[0]['end']:
                    adjacent.pop('matched_diagnostics')
                    adjacent.update(selection='same_test_driver', peer_anchor_line=windows[0]['match_line'],
                                    driver=text(node.child_by_field_name('function')), driver_line=anchor_call.start_point.row + 1)
                    windows.insert(1, adjacent)
                    break
    selected = windows[:3]
    next_test = None
    for use in sorted(uses, key=lambda row: row[:3]):
        owner = use[4]
        name = test_callback(owner)
        if name is None:
            continue
        first, last = owner.start_point.row + 1, owner.end_point.row + 1
        if not any(w['start'] <= first <= last <= w['end'] for w in selected):
            next_test = {'line': first, 'end_line': last, 'test_name': name}
            break
    return True, {**selected[0], 'additional_windows': selected[1:], 'next_test': next_test,
                  **({'adjacent_checks':list(adjacent.values())} if adjacent else {}),
                  **({'named_calls': list(titles.values())} if titles else {})}

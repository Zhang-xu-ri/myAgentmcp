"""Compare explicit function-body edit boundaries with HEAD, without an index."""
from __future__ import annotations

import ast
import hashlib
import os
from pathlib import Path
import re
import subprocess
import time
from typing_extensions import TypedDict

from myagent.errors import PolicyError


class FunctionBodyScope(TypedDict):
    path: str
    symbol: str


class _QualifiedBodies(list):
    """Keep lexical rows compatible with callers, with explicit source aliases."""
    def __init__(self):
        super().__init__()
        self.aliases = {}


def _git(root, *args):
    result = subprocess.run(
        ['git', '--literal-pathspecs', '-C', str(root), *args],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        timeout=8, env={**os.environ, 'GIT_OPTIONAL_LOCKS': '0', 'GIT_TERMINAL_PROMPT': '0'},
    )
    if result.returncode or len(result.stdout) > 1_000_000:
        raise ValueError('Git snapshot unavailable or exceeds the scope-review budget')
    return result.stdout


def _normalize(workspace, declarations):
    if not isinstance(declarations, (list, tuple)) or not 1 <= len(declarations) <= 16:
        raise ValueError('allowed_function_bodies must contain 1 to 16 {path, symbol} objects')
    rows = []
    for item in declarations:
        if not isinstance(item, dict) or set(item) != {'path', 'symbol'}:
            raise ValueError('Each allowed_function_bodies entry needs exactly path and symbol')
        if any(not isinstance(item[key], str) or not item[key].strip() or len(item[key]) > 500
               for key in ('path', 'symbol')):
            raise ValueError('Scope path and symbol must be nonempty strings of at most 500 characters')
        path, _ = workspace.resolve(item['path'], allow_missing=True)
        if workspace.is_protected(path):
            raise ValueError('Protected files cannot be declared editable')
        row = {'path': path, 'symbol': item['symbol']}
        if row not in rows:
            rows.append(row)
    return rows


def _statement_line(first, definition_line, lines):
    first_line = first.lineno
    if getattr(first, 'decorator_list', None):
        first_line = first.decorator_list[0].lineno
        while first_line > definition_line and not lines[first_line-1][first.col_offset:].startswith(b'@'):
            first_line -= 1
        if first_line == definition_line:
            raise ValueError('Cannot locate the start of the decorated statement')
    return first_line


def _bodies(source, path, runtime):
    """Verified lexical spans only; absent/ambiguous/unsupported is never a pass."""
    suffix = Path(path).suffix.lower()
    rows = _QualifiedBodies()
    if suffix == '.py':
        tree = ast.parse(source.decode('utf-8-sig'))
        if source.startswith(b'\xef\xbb\xbf'):
            raise ValueError('Python BOM scope offsets are not supported')
        lines = source.splitlines(keepends=True)
        offsets = [0]
        for line in lines:
            offsets.append(offsets[-1] + len(line))
        def walk(node, owners=()):
            scoped = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            name = (*owners, node.name) if scoped else owners
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                first, last = node.body[0], node.body[-1]
                first_line = _statement_line(first, node.lineno, lines)
                rows.append(('.'.join(name), offsets[first_line - 1] + first.col_offset,
                             offsets[last.end_lineno - 1] + last.end_col_offset, node.lineno))
            for child in ast.iter_child_nodes(node):
                walk(child, name)
        walk(tree)
        # Use the same proven typing identity as code_context. Overload stubs
        # are declarations, not alternate implementations to edit. Unproven
        # decorators and duplicate implementations must remain ambiguous.
        from myagent.symbol_identity import python_overload_provenance, OVERLOAD, IMPLEMENTATION
        provenance = python_overload_provenance(tree)
        families = {}
        for row in rows:
            families.setdefault(row[0], []).append(row)
        excluded = set()
        for members in families.values():
            marks = [provenance.get(row[3]) for row in members]
            if (marks.count(IMPLEMENTATION) == 1 and OVERLOAD in marks
                    and all(mark in {OVERLOAD, IMPLEMENTATION} for mark in marks)):
                excluded.update(row for row in members if provenance.get(row[3]) == OVERLOAD)
        rows[:] = [row for row in rows if row not in excluded]
    elif suffix == '.go':
        if len(source) > 1024 * 1024:
            raise ValueError('Go body edits support source files up to 1 MiB')
        try:
            from tree_sitter import Language, Parser
            import tree_sitter_go
            root = Parser(Language(tree_sitter_go.language())).parse(source).root_node
        except (ImportError, ValueError, RuntimeError, OSError) as exc:
            raise ValueError('A verified Go function-body parser is unavailable') from exc
        if root.has_error:
            raise ValueError('Go source has syntax errors; function boundaries are unverified')
        package = next((child.text.decode('utf8') for node in root.named_children
                        if node.type == 'package_clause' for child in node.named_children
                        if child.type == 'package_identifier'), '')
        directory = Path(path).parent.as_posix().strip('./').replace('/', '.')
        file_module = Path(path).with_suffix('').as_posix().replace('/', '.')
        package_module = '.'.join(part for part in (directory, package) if part)
        for node in root.named_children:
            if node.type not in {'function_declaration', 'method_declaration'}:
                continue
            name, body = node.child_by_field_name('name'), node.child_by_field_name('body')
            if name is None or body is None:
                continue
            spelling = name.text.decode('utf8')
            if node.type == 'method_declaration':
                receiver = node.child_by_field_name('receiver')
                parameters = receiver.named_children if receiver else []
                base = parameters[0].child_by_field_name('type') if len(parameters) == 1 else None
                if base is not None and base.type == 'pointer_type':
                    base = base.named_children[0]
                if base is not None and base.type == 'generic_type':
                    base = base.child_by_field_name('type')
                if base is None or base.type != 'type_identifier':
                    raise ValueError('Go receiver syntax cannot be located unambiguously')
                spelling = base.text.decode('utf8') + '.' + spelling
            row = (spelling, body.start_byte, body.end_byte, node.start_point.row + 1)
            rows.append(row)
            # Indexed Go names use directory.package; transient discoveries use
            # directory.filename. Both must refer to this same parsed body.
            aliases = {prefix + '.' + spelling for prefix in (file_module, package_module) if prefix}
            if node.type == 'method_declaration':
                aliases.add(file_module + '.__receiver_L' + str(row[3]) + '.' + name.text.decode('utf8'))
            for alias in aliases:
                rows.aliases.setdefault(alias, []).append(row)
    elif suffix == '.rs':
        # Rust completion already binds a placeholder to a tree-sitter span.
        # Reuse the same parser here so a body edit can be checked and replayed
        # by the candidate/verification path.  Regex rows are deliberately not
        # accepted: impl ownership and braces must come from the syntax tree.
        if len(source) > 1024 * 1024:
            raise ValueError('Rust body edits support source files up to 1 MiB')
        try:
            from tree_sitter import Language, Parser
            import tree_sitter_rust
            root = Parser(Language(tree_sitter_rust.language())).parse(source).root_node
        except (ImportError, ValueError, RuntimeError, OSError) as exc:
            raise ValueError('A verified Rust function-body parser is unavailable for this file') from exc
        if root.has_error:
            raise ValueError('Rust source has syntax errors; function boundaries are unverified')

        module = Path(path).with_suffix('').as_posix().replace('/', '.')
        alias_candidates = []

        def rust_path(value):
            normalized = re.sub(r'<.*>$', '', value.strip()).replace('::', '.')
            return normalized[6:] if normalized.startswith('crate.') else normalized

        pending = [(root, module, None)]
        while pending:
            node, scope, impl_info = pending.pop()
            next_scope = scope
            next_impl = impl_info
            if node.type == 'mod_item':
                name = node.child_by_field_name('name')
                body = node.child_by_field_name('body')
                if name is not None and body is not None:
                    next_scope = scope + '.' + name.text.decode('utf8')
            if node.type == 'impl_item':
                receiver = node.child_by_field_name('type')
                body = node.child_by_field_name('body')
                if receiver is not None and body is not None:
                    receiver_text = receiver.text.decode('utf8')
                    # Keep both the normalized full receiver path and its final
                    # component. The index can prove an imported/absolute path
                    # in some cases, while source-only navigation can only
                    # prove the local spelling.
                    receiver_full = rust_path(receiver_text)
                    receiver_name = receiver_full.rsplit('.', 1)[-1]
                    trait = node.child_by_field_name('trait')
                    trait_full = rust_path(trait.text.decode('utf8')) if trait is not None else None
                    trait_name = trait_full.rsplit('.', 1)[-1] if trait_full else None
                    next_impl = (scope + '.' + receiver_name, receiver_full,
                                 trait_name, trait_full)
            if node.type == 'function_item':
                name = node.child_by_field_name('name')
                body = node.child_by_field_name('body')
                if name is not None and body is not None:
                    spelling = name.text.decode('utf8')
                    if next_impl is None:
                        rows.append((scope + '.' + spelling, body.start_byte, body.end_byte,
                                     node.start_point.row + 1))
                    else:
                        owner, owner_full, trait, trait_full = next_impl
                        base = owner + ('.' + trait if trait else '')
                        row = (base + '.' + spelling, body.start_byte, body.end_byte,
                               node.start_point.row + 1)
                        rows.append(row)
                        owner_alias = scope + '.' + owner_full
                        aliases = {owner_alias + '.' + spelling}
                        if trait:
                            aliases.update({
                                owner + '.' + trait_full + '.' + spelling,
                                owner_alias + '.' + trait + '.' + spelling,
                                owner_alias + '.' + trait_full + '.' + spelling,
                            })
                        alias_candidates.extend((alias, row) for alias in aliases if alias != row[0])
            pending.extend((child, next_scope, next_impl) for child in reversed(node.named_children))
        direct_names = {row[0] for row in rows}
        for alias, row in alias_candidates:
            # An alias that collides with an actual declaration would make a
            # trait dispatch indistinguishable from an inherent method. Keep
            # both rows visible by refusing the alias rather than choosing one.
            if alias not in direct_names:
                rows.aliases.setdefault(alias, []).append(row)
    else:
        language = ('typescript' if suffix in {'.ts', '.tsx', '.mts', '.cts'} else
                    'javascript' if suffix in {'.js', '.jsx', '.mjs', '.cjs'} else None)
        if not language or runtime is None or not runtime.can_parse(language):
            raise ValueError('A verified function-body parser is unavailable for this file')
        parser = runtime._package.get_parser('tsx' if suffix == '.tsx' else language)
        tree = parser.parse(source)
        if tree.root_node.has_error:
            pending = [tree.root_node]
            details = []
            visited = 0
            while pending and len(details) < 3 and visited < 512:
                node = pending.pop()
                visited += 1
                if node.type == 'ERROR' or node.is_missing:
                    line, column = node.start_point
                    snippet = source[node.start_byte:min(node.end_byte, node.start_byte + 120)].decode('utf-8', errors='replace')
                    details.append(f'{path}:{line + 1}:{column + 1} (byte column): '
                                   f'{"missing " + node.type if node.is_missing else "unexpected syntax"} {snippet!r}')
                else:
                    pending.extend(reversed([child for child in node.children if child.has_error or child.is_missing]))
            raise ValueError('Source has syntax errors; function boundaries are unverified. ' + '; '.join(details))
        pending = [(tree.root_node, ())]
        while pending:
            node, owners = pending.pop()
            name = node.child_by_field_name('name')
            own = owners
            if node.type == 'variable_declarator':
                value = node.child_by_field_name('value')
                if (name is not None and name.type == 'identifier' and value is not None
                        and value.type in {'arrow_function', 'function_expression', 'generator_function'}):
                    own = (*owners, source[name.start_byte:name.end_byte].decode('utf-8'))
                    body = value.child_by_field_name('body')
                    if body is not None:
                        # Arrow expressions include their entire expression node.
                        # replace_body still requires an explicit { ... } block,
                        # so a return must be supplied deliberately by the caller.
                        rows.append(('.'.join(own), body.start_byte, body.end_byte, node.start_point.row + 1))
            elif node.type in {'function_declaration', 'generator_function_declaration', 'method_definition',
                             'class_declaration', 'abstract_class_declaration'} and name is not None:
                own = (*owners, source[name.start_byte:name.end_byte].decode('utf-8'))
                body = node.child_by_field_name('body')
                if body is not None and body.type == 'statement_block':
                    rows.append(('.'.join(own), body.start_byte, body.end_byte, node.start_point.row + 1))
            pending.extend((child, own) for child in node.named_children)
    if suffix not in {'.go', '.rs'}:
        if suffix == '.py':
            module = Path(path).with_suffix('').as_posix().replace('/', '.')
        else:
            from myagent.relationship_inference import javascript_module_name
            module = javascript_module_name(path)
        for row in rows:
            rows.aliases.setdefault(module + '.' + row[0], []).append(row)
    return rows


def _unique_body(rows, symbol):
    matches = [row for row in rows if row[0] == symbol or
               ('.' not in symbol and row[0].rsplit('.', 1)[-1] == symbol)]
    matches.extend(getattr(rows, 'aliases', {}).get(symbol, []))
    matches = list(dict.fromkeys(matches))
    if len(matches) != 1:
        raise ValueError(f'{symbol!r} has {len(matches)} matching function bodies; exactly one is required')
    return matches[0]


def _outside(source, path, symbols, runtime):
    rows, spans = _bodies(source, path, runtime), []
    for symbol in symbols:
        _, start, end, _ = _unique_body(rows, symbol)
        spans.append((start, end, symbol))
    spans.sort()
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        raise ValueError('Overlapping allowed bodies are ambiguous; declare only the outer body')
    parts, offset = [], 0
    for start, end, _ in spans:
        parts.append((offset, source[offset:start]))
        offset = end
    parts.append((offset, source[offset:]))
    return parts, {symbol: (start, end) for start, end, symbol in spans}


def _python_replacement_span(candidate, parsed, expected, indent):
    """AST spans omit comments; admit only indented trivia around owned statements."""
    start, end = expected
    first, last = parsed
    if not start <= first < last <= end:
        return False
    for left, right in ((start, first), (last, end)):
        offset = left
        for line in candidate[left:right].split(b'\n'):
            content = line.strip(b' \t\r')
            if content:
                if not content.startswith(b'#'):
                    return False
                comment = offset + line.index(b'#')
                beginning = candidate.rfind(b'\n', 0, comment) + 1
                # A trailing inline comment follows owned code. A comment-only
                # line must remain at least as indented as the replaced body.
                prefix = candidate[beginning:comment]
                if not prefix.strip(b' \t') and (not indent or len(prefix.expandtabs(8)) < indent):
                    return False
            offset += len(line) + 1
    return True


def _python_scope_gap(current, original, actual, offset, previous, following):
    """Keep protected gap bytes intact; permit only added trivia at body edges."""
    def extension(span, start, end):
        first, last = span
        line = current.rfind(b'\n', 0, first) + 1
        prefix = current[line:first]
        indent = len(prefix.expandtabs(8)) if not prefix.strip(b' \t') else 0
        return _python_replacement_span(current, span, (start, end), indent)

    position = actual.find(original)
    attempts = 0
    while position >= 0 and attempts < 32:
        after = position + len(original)
        left_ok = (position == 0 if previous is None else
                   extension(previous, previous[0], offset + position))
        right_ok = (after == len(actual) if following is None else
                    extension(following, offset + after, following[1]))
        if left_ok and right_ok:
            return True
        attempts += 1
        position = actual.find(original, position + 1)
    return False


def align_python_completion(body, indent):
    """Accept a standalone statement block only if indentation preserves every AST node."""
    import textwrap
    raw = body.strip('\r\n')
    if not raw or raw[0].isspace() or '\n' not in raw:
        return body
    try:
        statements = ast.parse(raw)
        if any(isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) for n in statements.body):
            return body
        aligned = textwrap.indent(raw, indent)
        wrapped = ast.parse('if True:\n' + aligned)
        # Indenting every line can silently change a multiline string.
        if len(wrapped.body) == 1 and ast.dump(statements) == ast.dump(ast.Module(
                body=wrapped.body[0].body, type_ignores=[])):
            return aligned
    except (SyntaxError, ValueError, RecursionError):
        pass
    return body


def _strip_method_header(source, start, replacement, suffix, runtime):
    """A standalone class method is not a module. Match only original declaration bytes."""
    if suffix not in {'.ts','.tsx','.mts','.cts','.js','.jsx','.mjs','.cjs'}:
        return replacement
    lang = 'tsx' if suffix=='.tsx' else 'typescript' if suffix in {'.ts','.mts','.cts'} else 'javascript'
    tree = runtime._package.get_parser(lang).parse(source)
    node = tree.root_node.descendant_for_byte_range(start,start+1)
    while node and node.type!='method_definition':
        node = node.parent
    if not node or node.parent.type!='class_body' or node.child_by_field_name('body').start_byte!=start:
        return replacement
    from .javascript_methods import _overloads
    headers = [source[node.start_byte:start].rstrip()]
    signatures = _overloads(node.parent.parent,node)
    if signatures:
        # TS method_signature nodes may exclude the terminating semicolon.
        headers.insert(0,source[signatures[0].start_byte:start].rstrip())
    supplied = replacement.strip()
    for header in headers:
        if supplied.startswith(header) and (block:=supplied[len(header):].lstrip()).startswith(b'{'):
            return block  # replace_body still checks the parsed extent of every supplied byte.
    return replacement


def replace_body(source, path, symbol, body, runtime):
    """Splice one parsed body, then verify that the same declaration owns every new byte."""
    try:
        _, bounds = _outside(source, path, [symbol], runtime)
        start, end = bounds[symbol]
        text = body.replace('\r\n', '\n').strip('\n')
        replacement = text.encode('utf-8')
        if Path(path).suffix.lower() == '.py':
            # start points at the first token. A body copied from the file
            # already includes the indentation that source[:start] supplies.
            line_start = max(source.rfind(b'\n', 0, start), source.rfind(b'\r', 0, start)) + 1
            indent = source[line_start:start]
            if indent and not indent.strip(b' \t') and '\n' in text and not text[0].isspace():
                from .source_flow import python_placeholder
                old = source[start:end].decode('utf8')
                target = {'name':symbol.rsplit('.', 1)[-1], 'qualified_name':symbol, 'kind':'method'}
                if python_placeholder(old.splitlines()[-1].strip(), target):
                    block = 'def stub():\n' + indent.decode('ascii') + old
                    definition = ast.parse(block).body[0]
                    prior = definition.body[1:] if ast.get_docstring(definition) is not None else definition.body
                    if len(prior) == 1 and python_placeholder(ast.get_source_segment(block, prior[0]), target):
                        replacement = align_python_completion(text, indent.decode('ascii')).encode('utf8')
            if indent and not indent.strip(b' \t') and replacement.startswith(indent):
                replacement = replacement[len(indent):]
        if b'\r\n' in source and b'\n' not in source.replace(b'\r\n', b''):
            replacement = replacement.replace(b'\n', b'\r\n')
        if not replacement.startswith(b'{'):
            replacement = _strip_method_header(source,start,replacement,Path(path).suffix.lower(),runtime)
        if Path(path).suffix.lower() != '.py' and not replacement.startswith(b'{'):
            if Path(path).suffix.lower() == '.go':
                raise ValueError('For Go supply the complete { ... } block, without the function signature')
            # A complete declaration is also usable if its header is byte-identical.
            try:
                _, supplied = _outside(replacement, path, [symbol], runtime)
            except ValueError as exc:
                raise ValueError(f'Submitted declaration (locations relative to that declaration): {exc}') from exc
            first, last = supplied[symbol]
            if not first or last != len(replacement) or not source[:start].endswith(replacement[:first]):
                raise ValueError('Supply the { ... } block or a declaration with the original signature')
            replacement = replacement[first:last]
        candidate = source[:start] + replacement + source[end:]
        _, proposed = _outside(candidate, path, [symbol], runtime)
        expected = (start, start + len(replacement))
        python = Path(path).suffix.lower() == '.py'
        indent_width = len(indent.expandtabs(8)) if python and not indent.strip(b' \t') else 0
        if (proposed[symbol] != expected and not (python and
                _python_replacement_span(candidate, proposed[symbol], expected, indent_width))):
            raise ValueError('Replacement must contain exactly the selected function body')
        if python:
            # The same implementation-only edit must retain documentation both
            # on a stub and on every subsequent revision of its implementation.
            _, _, _, definition_line = _unique_body(_bodies(source, path, runtime), symbol)
            def selected(text):
                return next(node for node in ast.walk(ast.parse(text.decode('utf-8')))
                            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.lineno == definition_line)
            definition = selected(source)
            if ast.get_docstring(definition, clean=False) is not None and ast.get_docstring(selected(candidate), clean=False) is None:
                if len(definition.body) > 1:
                    first = definition.body[1]
                    physical = source.splitlines(keepends=True)
                    line = _statement_line(first, definition_line, physical)
                    prefix = source[:sum(map(len, physical[:line-1])) + first.col_offset]
                else:
                    # A docstring can itself be the entire suite.
                    newline = b'\r\n' if b'\r\n' in source else b'\n'
                    prefix = source[:end] + (newline + indent if indent_width else b'; ')
                candidate = prefix + replacement + source[end:]
                _, preserved = _outside(candidate, path, [symbol], runtime)
                expected = (start, len(prefix)+len(replacement))
                if (preserved[symbol] != expected and not
                        _python_replacement_span(candidate, preserved[symbol], expected, indent_width)):
                    raise ValueError('Replacement extends beyond the documented function')
        return candidate
    except SyntaxError as exc:
        raise ValueError(f'Function body failed syntax validation: {path}:{exc.lineno}:{exc.offset}: {exc.msg}') from exc


def review_candidate_body_scope(engine, candidates, declarations):
    """Compare exact candidate bytes to current source, using the existing body parser."""
    allowed = _normalize(engine.workspace, declarations)
    paths = sorted({row['path'] for row in allowed} | set(candidates))
    if len(paths) > 8:
        raise ValueError('Candidate body scope supports at most eight source files')
    result = {'status': 'passed', 'allowed_function_bodies': allowed, 'files': [],
              'findings': [], 'unverified': [], 'behavior_verified': False,
              'basis': 'host_declared_bodies_against_current_source',
              'newline_normalization': 'CRLF_to_LF'}
    total = 0
    for path in paths:
        try:
            _, absolute = engine.workspace.require_readable(path)
            with absolute.open('rb') as stream:
                before = stream.read(512001)
            candidate = candidates.get(path, before)
            if not isinstance(candidate, bytes) or max(len(before), len(candidate)) > 512000:
                raise ValueError('Body scope requires source/candidate bytes of at most 512 KB per file')
            total += len(before) + len(candidate)
            if total > 8_000_000:
                raise ValueError('Body scope exceeds its 8 MB comparison budget')
            row = {'file_path': path, 'source_sha256': hashlib.sha256(before).hexdigest(),
                   'candidate_file_sha256': hashlib.sha256(candidate).hexdigest()}
            symbols = [item['symbol'] for item in allowed if item['path'] == path]
            if not symbols:
                if candidate != before:
                    result['findings'].append({'file_path': path, 'line': 1, 'code': 'OUTSIDE_ALLOWED_BODY'})
                continue
            old, old_order = _outside(before.replace(b'\r\n', b'\n'), path, symbols, engine.index.tree_sitter)
            current = candidate.replace(b'\r\n', b'\n')
            new, new_order = _outside(current, path, symbols, engine.index.tree_sitter)
            if list(old_order) != list(new_order):
                raise ValueError('Declared function order changed; outside-body spans cannot be paired')
            spans = list(new_order.values())
            same = True
            for gap, ((_, left), (offset, right)) in enumerate(zip(old, new)):
                if left == right or (Path(path).suffix.lower() == '.py' and _python_scope_gap(
                        current, left, right, offset, spans[gap-1] if gap else None,
                        spans[gap] if gap < len(spans) else None)):
                    continue
                same = False
                prefix = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)))
                result['findings'].append({'file_path': path, 'line': current[:offset+prefix].count(b'\n')+1,
                    'code': 'OUTSIDE_ALLOWED_BODY'})
            row['outside_bodies_unchanged'] = same
            result['files'].append(row)
        except (ValueError, OSError, SyntaxError, RuntimeError, RecursionError, PolicyError) as exc:
            result['unverified'].append({'file_path': path, 'reason': str(exc)[:300]})
    result['status'] = 'failed' if result['findings'] else 'unverified' if result['unverified'] else 'passed'
    result['findings_truncated'] = len(result['findings']) > 16
    result['findings'] = result['findings'][:16]
    return result


def review_edit_scope(engine, declarations=None):
    result = {'status': 'not_declared', 'basis': 'caller_declared_function_bodies; task_alignment_not_verified',
              'scope': 'all_HEAD_tracked_files_including_staged_changes',
              'untracked_and_new_files_reviewed': False, 'behavior_verified': False,
              'newline_normalization': 'CRLF_to_LF', 'findings': [], 'unverified': [], 'files': [],
              'interpretation': 'Checks edit locations only. The caller must declare the task-authorized scope. '
                  'New files and test adequacy are not reviewed. Python allows AST statement spans; '
                  'Existing comments outside those spans remain protected; added indented boundary comments '
                  'are allowed only beside a declared Python body. JS/TS supports named declarations/methods and '
                  'identifier-bound arrow/function expressions; Go supports named declarations/methods; Rust supports '
                  'tree-sitter-bound functions and inherent/trait methods; '
                  'Go receivers use Type.Method. Syntax and edit boundaries do not prove compilation or behavior.'}
    if declarations is None:
        return result
    allowed = _normalize(engine.workspace, declarations)
    result['allowed_function_bodies'] = allowed
    workspace, runtime = engine.workspace, engine.index.tree_sitter
    try:
        top = Path(os.fsdecode(_git(workspace.root, 'rev-parse', '--show-toplevel')).strip()).resolve()
        if top != workspace.root.resolve():
            raise ValueError('Scope review requires the repository root as workspace')
        head = _git(workspace.root, 'rev-parse', '--verify', 'HEAD').decode().strip()
        result['baseline_commit'] = head
        diff_args = ('diff', '--raw', '-z', '--no-abbrev', '--no-renames', '--no-ext-diff', '--no-textconv', head, '--')
        raw = _git(workspace.root, *diff_args)
        entries = raw.split(b'\0')[:-1]
        if len(entries) % 2 or len(entries) > 128:
            raise ValueError('Changed file count exceeds the 64-file scope budget or diff is unreadable')
        changes = {}
        for header, name in zip(entries[::2], entries[1::2]):
            old_mode, new_mode, _, _, status = header.decode('ascii').lstrip(':').split()
            if status != 'A':  # Scope is existing HEAD-tracked files, not newly authored tests.
                changes[os.fsdecode(name)] = (old_mode, new_mode, status)
        paths = sorted(set(changes) | {row['path'] for row in allowed})
        snapshots = {}
        condition_deadline = time.monotonic() + 1.5
        for path in paths:
            modes = changes.get(path)
            symbols = [row['symbol'] for row in allowed if row['path'] == path]
            if modes and (not symbols or modes[0] != modes[1] or modes[2] == 'D'):
                result['findings'].append({'file_path': path, 'line': 1, 'code': 'OUTSIDE_ALLOWED_BODY',
                    'reason': 'Tracked file changed outside declared files, was deleted, or changed file mode',
                    'git_status': modes[2]})
                continue
            try:
                _, absolute = workspace.require_readable(path)
                if absolute.stat().st_size > 512_000 or absolute.is_symlink():
                    raise ValueError('Source exceeds the 512 KB scope budget or is a symlink')
                before = _git(workspace.root, 'show', head + ':' + path)
                current = absolute.read_bytes()
                snapshots[path] = current
                if len(before) > 512_000:
                    raise ValueError('Baseline exceeds the 512 KB scope budget')
                row = {'file_path': path, 'line': 1, 'baseline_sha256': hashlib.sha256(before).hexdigest(),
                       'current_sha256': hashlib.sha256(current).hexdigest()}
                before, current = before.replace(b'\r\n', b'\n'), current.replace(b'\r\n', b'\n')
                old, old_order = _outside(before, path, symbols, runtime)
                new, new_order = _outside(current, path, symbols, runtime)
                if list(old_order) != list(new_order):
                    raise ValueError('Declared function order changed; cannot pair outside-body spans')
                if modes and Path(path).suffix.lower() != '.py':
                    from .state_effects import changed_write_conditions
                    row['write_condition_review'] = {symbol: changed_write_conditions(
                        before, current, path, symbol, (old_order[symbol], new_order[symbol]), runtime,
                        condition_deadline) for symbol in symbols}
                same = True
                spans = list(new_order.values())
                for gap, ((old_start, left), (new_start, right)) in enumerate(zip(old, new)):
                    if left == right:
                        continue
                    if Path(path).suffix.lower() == '.py' and _python_scope_gap(
                            current, left, right, new_start,
                            spans[gap-1] if gap else None,
                            spans[gap] if gap < len(spans) else None):
                        row['added_boundary_comments_allowed'] = True
                        continue
                    same = False
                    prefix = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)))
                    result['findings'].append({'file_path': path, 'line': current[:new_start + prefix].count(b'\n') + 1,
                        'baseline_line': before[:old_start + prefix].count(b'\n') + 1, 'code': 'OUTSIDE_ALLOWED_BODY',
                        'baseline_excerpt': left[prefix:prefix + 240].decode('utf-8', errors='replace'),
                        'current_excerpt': right[prefix:prefix + 240].decode('utf-8', errors='replace')})
                row['outside_bodies_unchanged'] = same
                result['files'].append(row)
            except (ValueError, OSError, SyntaxError, RuntimeError, RecursionError, PolicyError) as exc:
                result['unverified'].append({'file_path': path, 'line': 1, 'reason': str(exc)[:300]})
        if (_git(workspace.root, 'rev-parse', 'HEAD').decode().strip() != head
                or _git(workspace.root, *diff_args) != raw
                or any(workspace.require_readable(path)[1].read_bytes() != content for path, content in snapshots.items())):
            raise ValueError('Workspace changed during scope review; retry against a stable snapshot')
        result['status'] = 'failed' if result['findings'] else 'unverified' if result['unverified'] else 'passed'
    except (OSError, ValueError, PolicyError, subprocess.SubprocessError) as exc:
        result['status'] = 'failed' if result['findings'] else 'unverified'
        result['unverified'].append({'reason': str(exc)[:300]})
    result['findings_truncated'] = len(result['findings']) > 16
    result['findings'] = result['findings'][:16]
    return result

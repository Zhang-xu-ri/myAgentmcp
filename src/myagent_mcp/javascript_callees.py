"""Bounded JS/TS callees from current source. Follow explicit dependencies only."""
from collections import deque
import time

from myagent.errors import PolicyError

from . import javascript_callers as js
from .javascript_arguments import _Flow
from .javascript_callbacks import _outer, _unwrap, async_steps, registration
from .javascript_dispatch import _copied_before, _declarator, _fixed_key, _key, _local_copy, _table, _written
from .javascript_flow import CALLABLES
from .javascript_import_callers import ImportCallers, _export_counts, _named_exports
from .javascript_parameters import _items
from .nearby_calls import javascript_import_bindings


class _Unresolved(Exception):
    """An observed call has no unique statically callable destination."""


class _LimitReached(Exception):
    """Stop expansion while keeping previously emitted paths."""


def _import_binding(decl):
    stmt = decl.parent
    while stmt and stmt.type != 'import_statement':
        stmt = stmt.parent
    if stmt:
        for key, ref in javascript_import_bindings(stmt):
            if ref == decl:
                return stmt, key
    raise _Unresolved('unsupported_import')


def _exports(root):
    """Map public names to (statement, binding or expression, optional re-export name)."""
    exports = {}
    for stmt in root.named_children:
        if stmt.type != 'export_statement':
            continue
        default = any(c.type == 'default' for c in stmt.children)
        value = stmt.child_by_field_name('value')
        decl = stmt.child_by_field_name('declaration')
        if default and value:
            exports[b'default'] = stmt, value, None
        if decl:
            items = _items(decl) if decl.type in ('lexical_declaration', 'variable_declaration') else [decl]
            for item in items:
                name = item.child_by_field_name('name')
                if name and item.type in js._FUNCTIONS | {'variable_declarator'}:
                    exports[b'default' if default else name.text] = stmt, name, None
        for local, public in _named_exports(stmt):
            if stmt.child_by_field_name('source'):
                exports[public.text] = stmt, None, local
            else:
                exports[public.text] = stmt, public.parent.child_by_field_name('name'), None
    return exports


class _Forward:
    def __init__(self, path, root, scan, packet, runtime, deadline):
        self.deadline = deadline
        self.modules = ImportCallers(packet, runtime, deadline, path, scan)
        self.modules.roots[path] = root
        self.scans = self.modules.scans
        self.reasons = self.modules.reasons
        self.exports, self.paths, self.receivers, self.skipped = {}, {}, {}, {}
        self.unstable = {}
        self.remaining = 3_000_000
        self.visits = 256

    def check(self):
        if time.monotonic() >= self.deadline:
            self.reasons.add('time_budget')
            raise TimeoutError

    def load(self, file):
        if file in self.scans:
            return
        if file in self.skipped:
            raise _Unresolved(self.skipped[file])
        try:
            self._read(file)
        except _Unresolved as exc:
            self.skipped[file] = str(exc)
            raise

    def _read(self, file):
        modules = self.modules
        if len(self.scans) + len(self.skipped) >= 128:
            raise _Unresolved('file_budget')
        if self.remaining <= 0:
            raise _Unresolved('byte_budget')
        try:
            _, absolute = modules.packet.workspace.require_readable(file)
            size = absolute.stat().st_size
            if size > 256_000:
                raise _Unresolved('file_too_large')
            if size > self.remaining:
                raise _Unresolved('byte_budget')
            modules.packet.read(file)
        except (OSError, PolicyError, ValueError):
            raise _Unresolved('read_error') from None
        source = modules.packet.texts[file]
        self.remaining -= len(source.encode('utf8'))
        if self.remaining < 0:
            raise _Unresolved('byte_budget')
        root, status = js._source_tree(source, file, modules.runtime, self.deadline,
                                       modules.packet.js_binding_trees)
        if not root:
            raise _Unresolved(status)
        scan = js._scan_references(root, self.deadline, outgoing=True)
        if not scan:
            raise _Unresolved('time_or_node_budget')
        modules.roots[file], self.scans[file] = root, scan

    def imported(self, file, decl, site, member):
        stmt, key = _import_binding(decl)
        # Each binding has its own import and export locations. The outer site
        # always describes the caller, even when a later dependency is missing.
        binding = site
        if 'import_line' in site:
            binding = {'file_path': file}
            site.setdefault('binding_imports', []).append(binding)
        binding.update(import_line=stmt.start_point.row+1, local_name=decl.text.decode(),
                       export_name=key.decode(), specifier=stmt.child_by_field_name('source').text[1:-1].decode())
        if not self.modules.packet:
            raise _Unresolved('source_packet_required')
        seen = set()
        while True:
            self.check()
            module = stmt.child_by_field_name('source').text[1:-1].decode()
            if (file, module) not in self.paths:
                self.paths[file, module] = self.modules.module_paths(file, module)
            paths = self.paths[file, module]
            if len(paths) != 1:
                raise _Unresolved('ambiguous_module' if paths else 'unresolved_module')
            file = paths[0]
            if (file, key) in seen:
                raise _Unresolved('reexport_cycle')
            if len(seen) >= 32:
                raise _Unresolved('reexport_budget')
            seen.add((file, key))
            self.load(file)
            if file not in self.exports:
                root = self.modules.roots[file]
                self.exports[file] = _export_counts(root), _exports(root)
            counts, exports = self.exports[file]
            if counts[key] > 1:
                raise _Unresolved('ambiguous_export')
            if key not in exports:
                raise _Unresolved('export_not_found')
            stmt, value, forwarded = exports[key]
            line = stmt.start_point.row+1
            step = {'file_path': file, 'line': line, 'export_name': key.decode()}
            if forwarded is None:
                value = _unwrap(value)
                if value.type == 'identifier':
                    declaration = value.parent.type in js._FUNCTIONS | {'variable_declarator'}
                    value = self.binding(file, value, site, member, declaration=declaration)
                if value.parent.type not in ('import_specifier', 'import_clause'):
                    binding.update(export_file_path=file, export_line=line)
                    return file, value
                stmt, forwarded = _import_binding(value)
                step.update(import_line=stmt.start_point.row+1, local_name=value.text.decode())
            step.update(source_name=forwarded.decode(),
                        specifier=stmt.child_by_field_name('source').text[1:-1].decode())
            binding.setdefault('reexports', []).append(step)
            key = forwarded

    def binding(self, file, ref, site, member, *, declaration=False, copy=None):
        refs, uncertain = self.scans[file]
        uses, groups = refs.bindings(ref.text, self.deadline)
        decl = ref if declaration else uses.get(ref)
        if not decl:
            raise _Unresolved('unresolved_binding')
        # A callback registration remains a candidate even if the receiver is shared.
        if 'callback' not in site:
            copy = _local_copy(copy, decl)
        key = file, decl, member, copy
        if key not in self.unstable:
            self.unstable[key] = uncertain or self._changed(refs, groups.get(decl, ()), member, copy)
        if self.unstable[key]:
            site['resolution'] = 'candidate'
        return decl

    def _changed(self, refs, uses, member, copy):
        # A write through another name matters only if it can change this member.
        pending, aliases = list(uses), set()
        while pending:
            self.check()
            node, _, write = pending.pop()
            if write:
                return True
            if member is None:
                continue
            value = _outer(node)
            parent = value.parent
            if parent.type in ('export_statement', 'export_specifier'):
                continue
            if (alias := _declarator(value)) and alias.type == 'identifier':
                if alias not in aliases:
                    if len(aliases) >= 64:
                        return True
                    aliases.add(alias)
                    pending.extend(refs.bindings(alias.text, self.deadline)[1].get(alias, ()))
                continue
            if (parent.type not in ('subscript_expression', 'member_expression')
                    or parent.child_by_field_name('object') != value):
                return True
            access = _outer(parent)
            if _written(access) and not _copied_before(copy, access.parent.parent):
                field = _key(parent.child_by_field_name('property') or parent.child_by_field_name('index'))
                if field is None or field == member:
                    return True
        return False

    def resolve(self, file, expr, call, site):
        """Follow value bindings, never spelling alone. Aliases add no function depth."""
        key = copy = None
        for _ in range(16):
            self.check()
            expr = _unwrap(expr)
            if not expr:
                break
            if expr.type in CALLABLES and key is None:
                return file, expr
            if expr.type in ('member_expression', 'subscript_expression') and key is None:
                key = _key(expr.child_by_field_name('property') or expr.child_by_field_name('index'))
                if key is None:
                    key = _fixed_key(self.scans[file][0], call, self.deadline)
                if key is None:
                    raise _Unresolved('dynamic_key')
                alias = _declarator(expr)
                copy = alias.parent.parent if alias else None
                expr = expr.child_by_field_name('object')
                continue
            if expr.type not in ('identifier', 'shorthand_property_identifier'):
                break
            decl = self.binding(file, expr, site, key, copy=copy)
            if decl.parent.type in ('import_specifier', 'import_clause'):
                copy = None
                file, decl = self.imported(file, decl, site, key)
                if decl.type in CALLABLES and key is None:
                    return file, decl
            if decl.parent.type in js._FUNCTIONS and key is None:
                return file, decl.parent
            if decl.parent.type != 'variable_declarator':
                break
            expr = _unwrap(decl.parent.child_by_field_name('value'))
            if expr and expr.type == 'object' and key is not None:
                choices, unstable = _table(expr)
                if unstable or key not in choices:
                    raise _Unresolved('ambiguous_member' if unstable else 'unknown_member')
                for prop in _items(expr):
                    field = prop.child_by_field_name('key') or prop.child_by_field_name('name') or prop
                    if _key(field) == key:
                        expr = prop.child_by_field_name('value') if prop.type == 'pair' else prop
                        break
                site['dispatch'] = {'kind': 'member', 'keys': [key], 'resolution': site['resolution']}
                key = copy = None
        raise _Unresolved('unknown_callee')

    def edges(self, file, fn, call, unresolved):
        callee = call.child_by_field_name('function')
        spelling = callee.text.decode()[:160]
        base = {'file_path': file, 'line': call.start_point.row+1, 'column': call.start_point.column,
                'call_spelling': spelling}
        # A recognised registration is a possible callback, not a call to its handler.
        handlers = []
        args = call.child_by_field_name('arguments')
        if args.named_child_count <= 64:
            for arg in _items(args)[:2]:
                node = _unwrap(arg)
                if node and node.type in CALLABLES | {'identifier'}:
                    edge = registration(node, self.scans[file], self.deadline,
                                        bindings=self.receivers.setdefault(file, {}))
                    if edge:
                        handlers.append((node, {'callback': edge[2]}))
        for expr, extra in [(callee, {}), *handlers]:
            site = {**base, **extra, 'resolution': 'lexical'}
            try:
                dest, target = self.resolve(file, expr, call, site)
                if 'callback' in site and site['resolution'] == 'candidate':
                    raise _Unresolved('unstable_callback_binding')
            except _Unresolved as exc:
                reason = str(exc)
                if reason.endswith('_budget') or reason in ('syntax_error', 'parser_unavailable', 'read_error',
                                                            'file_too_large'):
                    self.reasons.add(reason)
                if handlers and not extra and reason in ('unknown_callee', 'unresolved_binding'):
                    continue
                if len(unresolved) < 32:
                    label = js._caller_label(fn)
                    unresolved.append({**site, 'owner': label.text.decode() if label else '<anonymous>',
                                       'resolution': 'unresolved', 'reason': reason})
                else:
                    self.reasons.add('unresolved_limit')
                continue
            label = js._caller_label(target)
            binding = site['binding_imports'][-1] if site.get('binding_imports') else site
            name = label.text.decode() if label else binding.get('local_name', '<anonymous>')
            site.update(target_file_path=dest, target_line=target.start_point.row+1,
                        target_column=target.start_point.column)
            yield name, site, (file, fn, call, dest, target)


def outgoing_chains(path, target, root, scan, direct, status, runtime, packet, deadline, max_depth, max_paths):
    deadline = min(deadline, time.monotonic()+0.25)
    nav = _Forward(path, root, scan, packet, runtime, deadline)
    flow = _Flow(nav.scans, deadline)
    depth, limit = max(0, min(max_depth, 8)), max(0, min(max_paths, 8))
    result = {'status': 'bounded' if direct else status, 'callees': [], 'unresolved': []}
    groups = {'chains': {'paths': []}}
    cache, pending = {}, deque()
    count = 0

    def emit(names, sites, steps, reason):
        nonlocal count
        if not steps:
            return
        callback = any('callback' in site for site in sites)
        row = {'functions': names, 'sites': sites, 'stop_reason': reason,
               'resolution': 'candidate' if callback or reason == 'candidate' else 'lexical'}
        if not flow.enrich(row, steps):
            return
        if count >= limit:
            nav.reasons.add('path_limit')
            raise _LimitReached
        for site in row['sites']:
            if 'callback' in site:
                site['resolution'] = 'candidate'
        if modes := async_steps(steps, sites):
            row['async_steps'] = modes
        group = 'cross_file_chains' if any('import_line' in site for site in sites) else 'chains'
        bucket = groups.setdefault(group, {'paths': []})
        bucket.setdefault('callback_paths' if callback else 'paths', []).append(row)
        count += 1

    def visit(file, fn, names, sites, steps, ancestors):
        nav.check()
        key = file, fn
        calls = nav.scans[file][0].calls.get(fn, ())
        if not calls:
            return emit(names, sites, steps, 'no_callee_found')
        if len(steps) >= depth:
            nav.reasons.add('depth_limit')
            return emit(names, sites, steps, 'depth_limit')
        found = False
        for call in calls:
            nav.check()
            nav.visits -= 1
            if nav.visits < 0:
                nav.reasons.add('visit_limit')
                emit(names, sites, steps, 'visit_limit')
                raise _LimitReached
            if call not in cache:
                cache[call] = list(nav.edges(file, fn, call, result['unresolved']))
            for name, site, step in cache[call]:
                dest, callee = step[-2:]
                if not steps and status == 'candidate':
                    site = {**site, 'resolution': 'candidate'}
                found = True
                if not steps and 'callback' not in site and len(result['callees']) < 8:
                    result['callees'].append({
                        'name': name, 'file_path': dest, 'line': site['target_line'],
                        'end_line': callee.end_point.row+1, 'call_line': site['line'], 'call_column': site['column'],
                        'call_spelling': site['call_spelling'], 'resolution': site['resolution'],
                        'navigation_only': True, 'identity_unverified': True,
                    })
                branch = [*names, name], [*sites, site], [*steps, step], (*ancestors, key)
                if 'callback' in site:
                    pending.append(branch)
                else:
                    follow(*branch)
        if not found:
            emit(names, sites, steps, 'unresolved_callee')

    def follow(names, sites, steps, ancestors):
        dest, callee = steps[-1][-2:]
        if sites[-1]['resolution'] == 'candidate':
            emit(names, sites, steps, 'candidate')
        elif (dest, callee) in ancestors:
            emit(names, sites, steps, 'cycle')
        else:
            visit(dest, callee, names, sites, steps, ancestors)

    if direct and depth > 0 and limit > 0:
        try:
            visit(path, direct[1], [target['name']], [], [], ())
            while pending:
                follow(*pending.popleft())
        except TimeoutError:
            nav.reasons.add('time_budget')
        except _LimitReached:
            pass
    elif direct:
        result['status'] = 'disabled'
    elif status in ('time_or_node_budget', 'parse_budget', 'syntax_error', 'parser_unavailable'):
        nav.reasons.add(status)
    if time.monotonic() >= deadline:
        nav.reasons.add('time_budget')
    for group in groups.values():
        group.update(file_path=path, max_depth=depth, truncated=bool(nav.reasons),
                     truncated_reasons=sorted(nav.reasons), files_scanned=len(nav.scans) if scan else 0,
                     files_skipped=len(nav.skipped), navigation_only=True, identity_unverified=True)
    return {**result, **groups}

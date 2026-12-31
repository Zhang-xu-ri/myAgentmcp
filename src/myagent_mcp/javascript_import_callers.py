"""Bounded, request-local lookup of explicit JS/TS imports for caller chains."""
from collections import Counter, deque
from pathlib import PurePosixPath
import posixpath
import time

from myagent.errors import PolicyError

from . import javascript_callers as js
from .completion_imports import local_import_paths
from .nearby_calls import javascript_import_bindings
from .source_aliases import source_aliases
from .source_symbols import _paths, _screen_text


def _named_exports(stmt):
    """Return explicit value bindings only. A star or a namespace is not a named forwarding edge."""
    if any(c.type == 'type' for c in stmt.children):
        return
    for clause in stmt.named_children:
        if clause.type != 'export_clause':
            continue
        for item in clause.named_children:
            if item.type == 'export_specifier' and not any(c.type == 'type' for c in item.children):
                local = item.child_by_field_name('name')
                if local:
                    yield local.text, item.child_by_field_name('alias') or local


def _exports(statement, name):
    """Public names of a local declaration or import, excluding exports from other modules."""
    if statement.parent.type != 'program':
        return {}
    result = {}
    for stmt in statement.parent.named_children:
        if stmt.type != 'export_statement' or stmt.child_by_field_name('source'):
            continue
        line = stmt.start_point.row+1
        default = any(c.type == 'default' for c in stmt.children)
        if stmt == statement:
            result[b'default' if default else name] = line
        value = stmt.child_by_field_name('value')
        if default and value and value.type == 'identifier' and value.text == name:
            result[b'default'] = line
        for local, public in _named_exports(stmt):
            if local == name:
                result[public.text] = line
    return result


def _export_counts(root):
    """A syntactically valid tree may still contain competing exports of one value."""
    counts = Counter()
    for stmt in root.named_children:
        if stmt.type != 'export_statement':
            continue
        if any(c.type == 'default' for c in stmt.children):
            counts[b'default'] += 1
            continue
        counts.update(public.text for _, public in _named_exports(stmt))
        decl = stmt.child_by_field_name('declaration')
        if not decl or decl.type in ('type_alias_declaration', 'interface_declaration'):
            continue
        for node in (decl.named_children if decl.type in ('lexical_declaration', 'variable_declaration') else [decl]):
            if name := node.child_by_field_name('name'):
                counts[name.text] += 1
    return counts


class ImportCallers:
    """Screen source once per request. Parse only plausible importers and reuse their scopes."""

    def __init__(self, packet, runtime, deadline, path, scan):
        self.packet, self.runtime, self.deadline = packet, runtime, deadline
        self.scans = {path: scan}
        self.sources = None
        self.roots = {}
        self.aliases = {}
        self.export_counts = {}
        self.reasons = set()
        self.files_scanned = self.files_skipped = 0

    def _sources(self):
        workspace = self.packet.workspace
        stats = dict(entries_seen=0, unreadable_entries=0, stopped_reason=None)
        # Interleave directories so a single large folder cannot consume the entire read budget.
        entries, counts = [], Counter()
        for file, size in _paths(workspace, workspace.root, self.deadline, stats):
            if posixpath.splitext(file)[1].lower() not in js._EXTENSIONS:
                continue
            # Count only known JS/TS files. A successful screen moves a file out of the skipped count.
            self.files_skipped += 1
            if size > 256000:
                self.reasons.add('file_too_large')
                continue
            if len(entries) >= 1024:
                self.reasons.add('candidate_budget')
                break
            folder = posixpath.dirname(file)
            entries.append((counts[folder], file, size))
            counts[folder] += 1
        sources, total = {}, 0
        for count, (_, file, size) in enumerate(sorted(entries), 1):
            total += size
            if count > 128:
                self.reasons.add('file_budget')
                break
            if total > 3000000:
                self.reasons.add('byte_budget')
                break
            if time.monotonic() >= self.deadline:
                self.reasons.add('time_budget')
                break
            try:
                text = self.packet.texts.get(file)
                if text is None:
                    text = _screen_text(workspace, (file, size))
            except (OSError, PolicyError, ValueError):
                text = None
            if text is None:
                self.reasons.add('read_error')
                continue
            self.files_scanned += 1
            self.files_skipped -= 1
            if 'import' in text or ('export' in text and 'from' in text):
                sources[file] = text
        if stats['stopped_reason']:
            self.reasons.add('time_budget' if time.monotonic() >= self.deadline else stats['stopped_reason'])
        if stats['unreadable_entries']:
            self.reasons.add('read_error')
        return sources

    def module_paths(self, file, module, spellings=None):
        """Resolve one import. Reverse lookup can first reject unrelated spellings."""
        if module in ('.', '..'):
            module += '/'
        if module.startswith(('./', '../')):
            base = posixpath.normpath(posixpath.join(posixpath.dirname(file), module))
            if spellings is not None and base not in spellings:
                return []
            if base == '.':
                module = posixpath.join(module, 'index')
            return local_import_paths(self.packet, file, module, deadline=self.deadline, emitted=True)
        if not self.packet.resolve_path_aliases:
            return []
        # Files in the same directory share the same nearest config and its extends.
        directory = posixpath.dirname(file)
        if directory not in self.aliases:
            if len(self.aliases) >= 8:
                self.reasons.add('alias_budget')
                return []
            self.aliases[directory] = source_aliases(self.packet, file, self.deadline)
        resolver = self.aliases[directory]
        path = resolver and resolver.resolve(file, module)
        if not path or (spellings is not None and path not in spellings):
            return []
        self.packet.alias_configurations.update(resolver.used.get(file, ()))
        return [path]

    def _imports(self, path, exports):
        if self.sources is None:
            self.sources = self._sources()
        source = PurePosixPath(path)
        spellings = {path, str(source.with_suffix(''))}
        emitted = {'.ts': '.js', '.tsx': '.js', '.mts': '.mjs', '.cts': '.cjs'}.get(source.suffix)
        if emitted:
            spellings.add(str(source.with_suffix(emitted)))
        if source.stem == 'index':
            spellings.add(str(source.parent))
        names = tuple(name.decode('utf8') for name in exports)
        # Directory imports usually name the folder, even when the exported function is anonymous.
        hint = source.parent.name if source.stem == 'index' else source.stem
        for file, text in sorted(self.sources.items(), key=lambda row: (hint not in row[1], row[0])):
            if time.monotonic() >= self.deadline:
                self.reasons.add('time_budget')
                return
            if file == path or ('default' not in names and not any(name in text for name in names)):
                continue
            if file not in self.roots:
                root, status = js._source_tree(text, file, self.runtime, self.deadline, self.packet.js_binding_trees)
                self.roots[file] = root
                if not root:
                    self.reasons.add('time_budget' if time.monotonic() >= self.deadline else status)
            root = self.roots[file]
            if not root:
                continue
            for stmt in root.named_children:
                if stmt.type not in ('import_statement', 'export_statement'):
                    continue
                spec = stmt.child_by_field_name('source')
                if not spec:
                    continue
                module = spec.text[1:-1].decode('utf8')
                if time.monotonic() >= self.deadline:
                    self.reasons.add('time_budget')
                    return
                items = _named_exports(stmt) if stmt.type == 'export_statement' else javascript_import_bindings(stmt)
                bindings = [(key, ref) for key, ref in items if key in exports]
                if not bindings or self.module_paths(file, module, spellings) != [path]:
                    continue
                try:
                    self.packet.read(file)
                except (OSError, PolicyError, ValueError):
                    self.reasons.add('read_error')
                    continue
                if self.packet.texts[file] != text:
                    self.reasons.add('source_changed')
                    continue
                for exported, ref in bindings:
                    yield file, exported, ref, stmt

    def _object_exports(self, objects, source_import=None):
        """Group properties of the same binding so one dynamic call remains one site."""
        grouped = {}
        for decl, key, table, unstable in objects:
            grouped.setdefault((decl, table), {})[key] = unstable
        for (decl, table), keys in grouped.items():
            if time.monotonic() >= self.deadline:
                self.reasons.add('time_budget')
                return
            if decl.parent.type in ('import_specifier', 'import_clause'):
                statement = source_import
            else:
                statement = decl.parent.parent
                if statement.parent.type == 'export_statement':
                    statement = statement.parent
            for public, line in _exports(statement, decl.text).items():
                yield public, line, (tuple(keys), table, tuple(k for k in keys if keys[k]))

    def callers(self, path, statement, name, *, objects=()):
        """Follow named module bindings without adding a function call for a re-export."""
        exports = _exports(statement, name)
        pending = deque()
        seen = {(path, key, None) for key in exports}
        if exports:
            pending.append((path, exports, [], 'lexical', None))
        for public, line, member in self._object_exports(objects):
            identity = path, public, member[0]
            if identity not in seen:
                seen.add(identity)
                pending.append((path, {public: line}, [], 'lexical', member))
        while pending:
            module, names, via, binding, member = pending.popleft()
            for file, key, ref, stmt in self._imports(module, names):
                if time.monotonic() >= self.deadline:
                    self.reasons.add('time_budget')
                    return
                line = stmt.start_point.row+1
                resolution = binding
                if stmt.type == 'export_statement':
                    forwarded = [(ref.text, line, member)]
                else:
                    if file not in self.scans:
                        self.scans[file] = js._scan_references(self.roots[file], self.deadline)
                    direct, status = js._chain_calls(self.scans[file], ref.text, None, self.deadline, exact=ref,
                                                     imported=member)
                    if not direct:
                        self.reasons.add('time_budget' if time.monotonic() >= self.deadline else status)
                        continue
                    if status == 'candidate':
                        resolution = status
                    details = {'import_line': line, 'local_name': ref.text.decode('utf8'),
                               'export_name': key.decode('utf8'), 'export_line': names[key]}
                    if via:
                        details['reexports'] = via
                    if self.scans[file][0].dispatch_limited:
                        self.reasons.add('dispatch_budget')
                    forwarded = []
                    if not member:
                        for call, owner in direct[2]:
                            yield file, call, owner, resolution, details
                        forwarded = [(public, at, None) for public, at in _exports(stmt, ref.text).items()]
                    for call, owner, callback in direct[3]:
                        yield file, call, owner, resolution, {**details, 'callback': callback}
                    for call, owner, dispatch in direct[4]:
                        yield file, call, owner, resolution, {**details, 'dispatch': dispatch}
                    # An imported function can become a property of a newly exported object.
                    # This changes the binding to follow, not the number of calls.
                    forwarded.extend(self._object_exports(direct[5], stmt))

                for public, export_line, next_member in forwarded:
                    identity = file, public, next_member[0] if next_member else None
                    if identity in seen:
                        continue
                    if file not in self.export_counts:
                        self.export_counts[file] = _export_counts(self.roots[file])
                    if self.export_counts[file][public] != 1:
                        self.reasons.add('ambiguous_export')
                        continue
                    if len(seen) >= 256:
                        self.reasons.add('reexport_budget')
                        return
                    seen.add(identity)
                    step = {'file_path': file, 'line': export_line, 'source_name': key.decode('utf8'),
                            'export_name': public.decode('utf8')}
                    if stmt.type == 'import_statement':
                        step.update(import_line=line, local_name=ref.text.decode('utf8'))
                        if next_member:
                            step['members'] = list(next_member[0])
                    pending.append((file, {public: names[key]}, [step, *via], resolution, next_member))

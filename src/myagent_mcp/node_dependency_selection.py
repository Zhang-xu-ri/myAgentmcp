"""Select installed package trees needed by fixed Node check commands."""
from contextlib import contextmanager
from contextvars import ContextVar
import json
from pathlib import Path
import re

COMMANDS = ContextVar('myagent_node_dependency_commands', default=())
IMPORTS = re.compile(r'''(?:\b(?:import|export)\s+(?:[^;\n]*?\s+from\s*)?|\b(?:require|import|import\.meta\.resolve)\s*\()\s*['"]([^'"]+)['"]''')
DYNAMIC = re.compile(r'''\b(?:require|import|import\.meta\.resolve)\s*\(\s*(?!['"\s])''')


@contextmanager
def dependency_commands(commands):
    outer = COMMANDS.get()
    token = COMMANDS.set(None if outer is None or commands is None else [*outer, *commands])
    try:
        yield
    finally:
        COMMANDS.reset(token)


def dependency_arguments(project, command):
    """Identify explicit Node arguments inside the project's installed packages."""
    if Path(command[0]).name.casefold() not in {'node', 'node.exe'}:
        return []
    installed = (project / 'node_modules').resolve()
    arguments = []
    for index, arg in enumerate(command[1:], 1):
        path = Path(arg)
        if path.is_absolute():
            if not path.is_relative_to(installed):
                continue
            relative = path.relative_to(installed)
        elif path.parts and path.parts[0] == 'node_modules':
            relative = Path(*path.parts[1:])
        else:
            continue
        if not relative.parts or '..' in relative.parts:
            raise ValueError('Node dependency argument must name a path inside the installed tree')
        arguments.append((index, relative.as_posix()))
    return arguments


def selected_packages(project, installed):
    commands = COMMANDS.get()
    if not commands or any(Path(c[0]).name.casefold() not in {'node', 'node.exe'} for c in commands):
        return None  # Unknown execution keeps the complete installed tree.
    if any(dependency_arguments(project, c) for c in commands):
        # Package executables can discover configuration/plugins without imports
        # in source files. Preserve the entire installed environment for them.
        return None
    names, pending, visited = set(), [], set()

    def package_name(specifier):
        if specifier.startswith(('node:', '.', '/', '#')):
            return None
        parts = specifier.split('/')
        return '/'.join(parts[:2]) if specifier.startswith('@') else parts[0]

    def reference(specifier, owner):
        if specifier.startswith('.'):
            target = owner / specifier
            candidates = [target, *(target.with_suffix(s) for s in ('.ts', '.tsx', '.js', '.mjs')),
                          *(target / ('index' + s) for s in ('.ts', '.tsx', '.js', '.mjs'))]
            for file in candidates:
                if file.is_file() and file.resolve().is_relative_to(project):
                    pending.append(file.resolve())
                    break
        else:
            name = package_name(specifier)
            if name:
                names.add(name)

    manifest = project / 'package.json'
    if manifest.is_file():
        names.update(json.loads(manifest.read_text(encoding='utf-8')).get('dependencies', {}))
    for command in commands:
        explicit_tests = False
        for index, arg in enumerate(command[1:], 1):
            if DYNAMIC.search(arg):
                return None
            for prefix in ('--import=', '--loader=', '--require='):
                if arg.startswith(prefix):
                    reference(arg[len(prefix):], project)
            if arg in {'--import', '--loader', '--require', '-r', '--experimental-loader'} and index + 1 < len(command):
                reference(command[index + 1], project)
            for specifier in IMPORTS.findall(arg):
                reference(specifier, project)
            file = Path(arg)
            if not file.is_absolute():
                file = project / file
            files = list(project.glob(arg))[:2001] if not Path(arg).is_absolute() and any(c in arg for c in '*?[') else [file]
            if len(files) > 2000:
                return None
            for file in files:
                if file.is_dir() and not arg.startswith('-'):
                    return None  # Directory-based discovery is not a literal import closure.
                if not file.is_file() or not file.resolve().is_relative_to(project):
                    continue
                explicit_tests = True
                if 'node_modules' in file.parts:
                    relative = file.relative_to(project / 'node_modules').as_posix()
                    names.add(package_name(relative))
                elif file.suffix in {'.js', '.mjs', '.cjs', '.ts', '.tsx', '.mts', '.cts'}:
                    pending.append(file.resolve())
        if '--test' in command and not explicit_tests:
            return None  # Node's implicit test discovery may load dev dependencies.
    while pending and len(visited) < 2000:
        file = pending.pop()
        if file in visited:
            continue
        visited.add(file)
        if file.stat().st_size > 2_000_000:
            return None
        text = file.read_text(encoding='utf-8-sig')
        if DYNAMIC.search(text):
            return None
        for specifier in IMPORTS.findall(text):
            reference(specifier, file.parent)
    if pending:
        return None
    packages, queue = set(), [(installed / name) for name in names if name]
    while queue:
        package = queue.pop()
        manifest = package / 'package.json'
        if not manifest.is_file():
            continue  # Includes Node builtins, absent optional deps and source aliases.
        package = package.resolve()
        if not package.is_relative_to(installed.resolve()):
            return None
        relative = package.relative_to(installed.resolve()).as_posix()
        if relative in packages:
            continue
        packages.add(relative)
        value = json.loads(manifest.read_text(encoding='utf-8'))
        deps = {*value.get('dependencies', {}), *value.get('optionalDependencies', {}), *value.get('peerDependencies', {})}
        for name in deps:
            for parent in (package, *package.parents):
                candidate = parent / 'node_modules' / name
                if (candidate / 'package.json').is_file():
                    queue.append(candidate)
                    break
                if parent == installed.parent:
                    break
    return sorted(packages)

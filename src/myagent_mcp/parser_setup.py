"""Install the existing native analyzers once per Python environment."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

from myagent.tree_sitter_support import (
    SUPPORTED_LANGUAGES, _BUNDLED_CACHE_ENV, _BUNDLED_MANIFEST,
    _bundled_cached_languages, _native_library_hashes, _load_language_pack, install_languages,
    _INSTALL_EXPANSIONS,
)

_REQUIRED_GRAMMARS = tuple(dict.fromkeys(
    grammar for language in SUPPORTED_LANGUAGES for grammar in _INSTALL_EXPANSIONS[language]))


def _missing_grammars(libraries):
    return [grammar for grammar in _REQUIRED_GRAMMARS if not any(
        Path(name).name.lower().startswith('tree_sitter_' + grammar + '.') for name in libraries)]


def parser_cache() -> Path:
    configured = os.environ.get(_BUNDLED_CACHE_ENV, '').strip()
    return Path(configured).expanduser().resolve() if configured else Path(sys.prefix) / 'share/myagent-mcp/parsers'


def configure_parsers() -> None:
    """Point the existing runtime at an installed bundle; never use the network."""
    cache = parser_cache()
    if (cache / _BUNDLED_MANIFEST).is_file():
        os.environ.setdefault(_BUNDLED_CACHE_ENV, str(cache))


def parser_status() -> dict:
    cache = parser_cache()
    available = _bundled_cached_languages(cache)
    dependency_available = _load_language_pack(required=False) is not None
    # A valid old three-language manifest can still lack the TSX grammar. It
    # must not advertise a completed install that the next query will mutate.
    missing = _missing_grammars(_native_library_hashes(cache))
    ready = dependency_available and set(SUPPORTED_LANGUAGES) <= available and not missing
    return {'cache': str(cache), 'ready': ready, 'dependency_available': dependency_available,
            'scope': 'Optional JS/TS/TSX/Vue native parsers only. Python uses the built-in AST.',
            'python_ready': True,
            'languages': {name: name in available for name in SUPPORTED_LANGUAGES},
            'required_grammars': list(_REQUIRED_GRAMMARS), 'missing_grammars': missing,
            'next': None if ready else 'myagent-mcp install-parsers'}


def install_parsers() -> dict:
    status = parser_status()
    if status['ready']:
        return {**status, 'downloaded': False}
    cache = parser_cache()
    installed = install_languages(cache, SUPPORTED_LANGUAGES)
    libraries = _native_library_hashes(cache)
    if missing := _missing_grammars(libraries):
        raise RuntimeError('Native parser installation omitted required grammars: ' + ', '.join(missing))
    manifest = cache / _BUNDLED_MANIFEST
    pending = manifest.with_suffix('.pending')
    pending.write_text(json.dumps({'version': 1, 'languages': list(SUPPORTED_LANGUAGES),
                                  'grammars': list(_REQUIRED_GRAMMARS),
                                  'libraries': libraries}, indent=2), encoding='utf-8')
    pending.replace(manifest)
    configure_parsers()
    return {**parser_status(), 'downloaded': True, 'installation': installed,
            'next_index_action': 'Refresh indexes previously built with regex to use the installed analyzers.'}

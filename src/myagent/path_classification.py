"""Conservative source-path classification shared by the analysis layers.

The indexer, tree-sitter adapter, and understanding graph all need the same
answer to one deceptively important question: is a source path a test path?
Keeping this heuristic in one module prevents a frontend spec file from being
treated as a production module by one layer and as test evidence by another.

This is intentionally a path-only heuristic.  It does not inspect file
contents and therefore must not be used as proof that a test exercises a
particular production symbol; that proof still comes from a ``TESTS`` edge or
an explicitly verified mapping.
"""

from __future__ import annotations

# Suffixes used by the source languages currently understood by CodeIndex.
# Keep the set explicit so adding a new source language does not silently make
# arbitrary data files look like tests.
_TEST_FILE_EXTENSIONS = frozenset(
    {
        ".c",
        ".cc",
        ".cjs",
        ".cp",
        ".cpp",
        ".cs",
        ".cxx",
        ".go",
        ".h",
        ".hh",
        ".hpp",
        ".hxx",
        ".java",
        ".js",
        ".jsx",
        ".rb",
        ".rake",
        ".php",
        ".php3",
        ".php4",
        ".php5",
        ".phtml",
        ".kt",
        ".kts",
        ".swift",
        ".scala",
        ".sc",
        ".dart",
        ".lua",
        ".sh",
        ".bash",
        ".zsh",
        ".fish",
        ".sql",
        ".ex",
        ".exs",
        ".erl",
        ".hrl",
        ".jl",
        ".r",
        ".pl",
        ".pm",
        ".groovy",
        ".gvy",
        ".m",
        ".mm",
        ".fs",
        ".fsx",
        ".vb",
        ".pas",
        ".pp",
        ".asm",
        ".s",
        ".svelte",
        ".html",
        ".htm",
        ".css",
        ".scss",
        ".less",
        ".mjs",
        ".mts",
        ".py",
        ".rs",
        ".ts",
        ".tsx",
        ".cts",
        ".vue",
    }
)
_TEST_DIRECTORY_NAMES = frozenset({"test", "tests", "__tests__", "spec", "specs"})
_TEST_FIXTURE_DIRECTORY_NAMES = frozenset({"testdata"})
_TEST_SUFFIXES = frozenset({"_test"})


def is_test_path(path: object) -> bool:
    """Return whether *path* follows a conventional test-file naming rule.

    The result is deliberately conservative for arbitrary files but includes
    the conventions used by Python, JS/TS/Vue, Go, Rust, C/C++, Java and C#:
    ``tests/``, ``__tests__/``, ``test_foo.py``, ``foo_test.go``,
    ``foo.test.ts`` and ``foo.spec.vue``.  Backslash and slash paths are
    normalized so the same rule works in Windows and POSIX workspaces.
    """

    normalized = str(path).replace("\\", "/").strip().casefold()
    if not normalized:
        return False
    name = normalized.rstrip("/").rsplit("/", 1)[-1]
    if not name:
        return False

    parts = tuple(part for part in normalized.strip("/").split("/") if part)
    directories = parts[:-1]
    # Go's conventional testdata directories contain fixtures, not test
    # entry points. Exclude them even when nested below ``tests/`` so source
    # fixtures cannot manufacture TESTS relationships from their own calls.
    if any(part in _TEST_FIXTURE_DIRECTORY_NAMES for part in directories):
        return False

    # Preserve the long-standing repository convention where any path below
    # a directory whose name begins with ``test`` (for example ``tester/``)
    # is treated as a test path by the index.  The segment-aware checks below
    # add ``__tests__`` and avoid depending on a particular separator.
    if "/test" in f"/{normalized}":
        return True
    if any(
        part in _TEST_DIRECTORY_NAMES or part.startswith("test")
        for part in directories
    ):
        return True
    if name.startswith("test_"):
        return True

    suffix = "." + name.rsplit(".", 1)[-1] if "." in name else ""
    stem = name[: -len(suffix)] if suffix else name
    if suffix not in _TEST_FILE_EXTENSIONS:
        return False
    if any(stem.endswith(marker) for marker in _TEST_SUFFIXES):
        return True
    # ``checkout.test.ts`` and ``checkout.spec.vue`` are common across the
    # frontend ecosystems.  Require a non-empty stem to avoid classifying a
    # bare ``.test.ts`` as a conventional test module.
    return bool(stem) and stem not in {".test", ".spec"} and (
        stem.endswith(".test") or stem.endswith(".spec")
    )

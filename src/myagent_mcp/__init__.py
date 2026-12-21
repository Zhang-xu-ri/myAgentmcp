"""MCP facade for the bundled deterministic code-intelligence engine."""

from pathlib import Path
import sys

# The repository historically shipped a separate ``myagent`` package. When a
# user runs the checkout (or an editable install) alongside that older package,
# Python may otherwise import the stale site-packages copy instead of the
# engine bundled with this MCP distribution. Put this distribution's sibling
# package first; a normal wheel install already resolves to the same directory.
_BUNDLED_SOURCE_ROOT = Path(__file__).resolve().parent.parent
if (_BUNDLED_SOURCE_ROOT / "myagent").is_dir():
    _bundled_text = str(_BUNDLED_SOURCE_ROOT)
    if _bundled_text in sys.path:
        sys.path.remove(_bundled_text)
    sys.path.insert(0, _bundled_text)

__version__ = "0.1.700b1"

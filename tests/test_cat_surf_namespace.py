"""``t1prep.cat_surf`` re-exports everything public the installed cat-surf has.

The wrapper's explicit import list went stale as cat-surf grew:
``vol_pbt_barrier_reference`` and 13 other public functions were missing, so
code that probed the wrapper concluded the installed cat-surf lacked them.
``cat_surf.__all__`` went stale the same way: with 1.2.12 the wrapper lacked
``vol_segment`` and 11 others, which README_python.md lists.  So the names are
compared with what is in the package, not with its ``__all__``.
"""

import re
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

cat_surf = pytest.importorskip("cat_surf")

_README = _ROOT / "README_python.md"


@pytest.fixture(scope="module")
def wrapper():
    import t1prep.cat_surf

    return t1prep.cat_surf


def _public_names():
    """The names cat_surf offers, without what it imports from elsewhere."""
    return [
        name for name in dir(cat_surf)
        if not name.startswith("_")
        and str(getattr(getattr(cat_surf, name), "__module__", None) or "cat_surf")
        .startswith("cat_surf")
    ]


def test_every_public_symbol_is_reexported(wrapper):
    names = _public_names()
    assert "vol_segment" in names       # not in __all__ of cat-surf 1.2.12
    missing = [n for n in names if not hasattr(wrapper, n)]
    assert not missing
    assert set(names) <= set(wrapper.__all__)


def test_reexports_are_the_same_objects(wrapper):
    for name in _public_names():
        assert getattr(wrapper, name) is getattr(cat_surf, name), name


def test_every_documented_function_is_there(wrapper):
    """The tables of README_python.md name functions the package has."""
    text = _README.read_text(encoding="utf-8")
    section = text.split("## CAT-Surface Interface", 1)[1].split("\n## ", 1)[0]
    functions, cli = section.split("### CLI Sub-module", 1)
    names = re.findall(r"^\| `(\w+)\(", functions, re.MULTILINE)
    commands = re.findall(r"^\| `(\w+)` \|", cli, re.MULTILINE)
    assert len(names) > 40 and len(commands) > 30
    assert not [n for n in names if not hasattr(wrapper, n)]
    assert not [n for n in commands if not hasattr(wrapper.cli, n)]

"""
Re-export of the ``cat_surf`` package through the ``t1prep`` namespace.

This module exists so that tools building on T1Prep (e.g. Nipype interfaces)
only need ``t1prep`` as a dependency and can access all CAT-Surface
functionality through a single, consistent namespace::

    import t1prep.cat_surf as cs
    v, fcs = cs.read_surface("path/to/surface.gii")

    from t1prep.cat_surf import cli
    cli.surf_reduce(...)

All public symbols from ``cat_surf`` and its ``cli`` sub-module are
available here with identical names and signatures.
"""

import os as _os
import sys as _sys

# ---------------------------------------------------------------------------
# Bootstrap: import the REAL installed cat_surf C-extension, not ourselves.
#
# When src/t1prep/ is on sys.path (e.g. because segment.py was run as a
# script, which causes Python to add its directory to sys.path[0]),
# 'import cat_surf' would resolve to this wrapper directory and trigger a
# circular import.  We temporarily remove every sys.path entry that points
# to our own parent (src/t1prep/) so importlib finds the installed package.
#
# Additionally, if we ourselves were loaded as top-level 'cat_surf' (rather
# than 't1prep.cat_surf'), sys.modules['cat_surf'] currently points at this
# partially-initialized wrapper — meaning the inner 'import cat_surf' below
# would short-circuit to us via sys.modules instead of searching sys.path.
# Pop the entry so the real package gets loaded; the import machinery will
# install the real module under 'cat_surf' on completion.
# ---------------------------------------------------------------------------
_loaded_as_top_level = (__name__ == "cat_surf")
if _loaded_as_top_level:
    _sys.modules.pop("cat_surf", None)

_our_parent = _os.path.realpath(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_popped: list = []
_i = 0
while _i < len(_sys.path):
    _entry = _sys.path[_i]
    if _entry and _os.path.realpath(_entry) == _our_parent:
        _sys.path.pop(_i)
        _popped.append((_i, _entry))
    else:
        _i += 1
try:
    import cat_surf as _cat_surf
    from cat_surf import cli  # noqa: F401 – re-exported as t1prep.cat_surf.cli
finally:
    for _idx, _entry in _popped:
        _sys.path.insert(_idx, _entry)
    del _i, _popped, _our_parent, _loaded_as_top_level

__version__ = _cat_surf.__version__

# Re-export every public name the installed package has.  Taken from what is
# there and not from ``cat_surf.__all__``, nor from a list kept here: both went
# stale whenever cat-surf added a function (``vol_segment`` and 11 others were
# missing with 1.2.12).  Left out is only what cat_surf itself imports from
# elsewhere, such as ``version`` of importlib.metadata.
__all__ = sorted(
    name for name in dir(_cat_surf)
    if not name.startswith("_")
    and (getattr(getattr(_cat_surf, name), "__module__", None) or "cat_surf").startswith("cat_surf")
)
globals().update({name: getattr(_cat_surf, name) for name in __all__})

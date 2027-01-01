"""Which surface files belong together, and what their names say.

An overlay carries no reference to its surface, a hemisphere none to the other
one and an inflated surface none to the folded one: names, folders and numbers
of vertices have to tell.  The reading itself is done by :mod:`surf_data`.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from vtkmodules.vtkCommonDataModel import vtkPolyData

from .. import templates
from .._names import BIDS_COLUMN, NameTable, name_file
from .surf_data import (
    _gifti_point_count, _gifti_scalar_count, _is_freesurfer_geometry,
    _is_scalars_only_gifti, map_volume_to_surface, read_annotation,
    read_gifti_mesh, split_combined_mesh,
)


# ---------- What a name says ----------

# Surface types that CAT12/FreeSurfer put in the second dot-token of a mesh
# file name (lh.central.subj.gii, mesh.inflated.freesurfer.gii, …).
MESH_TYPE_TOKENS = frozenset(
    {'central', 'pial', 'white', 'inflated', 'sphere', 'patch', 'mc', 'sqrtsulc'}
)

#: BIDS overlay file: ``<bname>_hemi-<L|R>[_key-value ...]_<suffix>.shape|label.gii``.
_BIDS_OVERLAY_RE = re.compile(
    r"^(?P<bname>.+?)_hemi-(?P<side>[LR])(?P<rest>.*)\.(?:shape|label)\.gii$",
    flags=re.IGNORECASE,
)

#: How a file name says which hemisphere it holds, left form and right form
HEMI_MARKERS = (('lh.', 'rh.'), ('_hemi-L_', '_hemi-R_'), ('left', 'right'))


def detect_naming_scheme(filename: str) -> bool:
    """
    Detect whether a filename uses BIDS naming convention.
    
    Args:
        filename: The filename to analyze
        
    Returns:
        bool: True if BIDS naming, False if FreeSurfer naming
    """
    # BIDS naming patterns
    bids_patterns = [
        '_hemi-L_', '_hemi-R_',  # hemisphere indicators
        '_space-',  # space indicators
        '_desc-',   # description indicators
        '_label-',  # label indicators
        '.surf.gii', '.shape.gii', '.label.gii'  # BIDS surface extensions
    ]
    
    # FreeSurfer naming patterns
    freesurfer_patterns = [
        'lh.', 'rh.',  # hemisphere prefixes
        '.central.', '.pial.', '.white.',  # surface types
        '.thickness.', '.pbt.',  # shape types
        '.annot'  # annotation files
    ]
    
    filename_lower = filename.lower()
    # Prefer FreeSurfer when both styles appear (e.g., lh.* files carrying _desc- tags)
    if any(p in filename_lower for p in freesurfer_patterns):
        return False
    if any(p in filename_lower for p in bids_patterns):
        return True
    # Default to FreeSurfer if no clear pattern found
    return False


def detect_overlay_kind(filename: str) -> Optional[str]:
    """Detect overlay kind such as 'thickness' or 'pbt' from filename."""
    name = Path(filename).name.lower()
    # Match the kind as a whole token so ``sub-01_hemi-L_thickness.shape.gii``
    # (the current BIDS form), ``_desc-thickness`` (the older one),
    # ``lh.thickness.subj`` and a bare ``lh.thickness`` all count.
    if re.search(r'(^|[._-])thickness([._-]|$)', name):
        return 'thickness'
    if re.search(r'(^|[._-])pbt([._-]|$)', name):
        return 'pbt'
    return None


def is_annotation_file(path) -> bool:
    """Whether *path* names a FreeSurfer annotation (regions, not values)."""
    return bool(path) and str(path).lower().endswith('.annot')


def _is_gifti_mesh_by_name(filename: str) -> bool:
    """Return True when the filename alone indicates a surface mesh file.

    Uses naming conventions instead of reading file contents, so it is fast
    and avoids the expensive I/O of :func:`is_gifti_mesh_file` for common
    FreeSurfer / CAT12 and BIDS mesh filenames.

    Recognised patterns
    -------------------
    * ``lh.central.<subject>.gii``, ``rh.pial.<subject>.gii``, etc.
      (``lh.``/``rh.`` prefix followed by a mesh-type token)
    * ``*.surf.gii``  (BIDS surface files)

    Args:
        filename: Path or basename to inspect.

    Returns:
        bool: True if the name suggests a mesh file.
    """
    name = Path(filename).name.lower()
    # BIDS surface files always end with .surf.gii
    if name.endswith('.surf.gii'):
        return True
    if not name.endswith('.gii'):
        return False
    stem = name[:-4]  # strip .gii
    parts = stem.split('.')
    # FreeSurfer / CAT12: lh.<mesh_type>[.<subject>]
    return len(parts) >= 2 and parts[0] in ('lh', 'rh') and parts[1] in MESH_TYPE_TOKENS


def _parse_mesh_combined_overlay(filename: str) -> Optional[Tuple[str, str]]:
    """Parse a 'mesh' combined-hemisphere overlay filename.

    Recognizes CAT12-style patterns where 'mesh' replaces 'lh'/'rh' to
    indicate combined LH+RH data:
        mesh.thickness.rest.gii
        s12.mesh.thickness.rest.gii   (with smoothing prefix)

    Args:
        filename: The overlay filename (basename or full path).

    Returns:
        (overlay_type, suffix) if the file is a combined-hemisphere overlay,
        None otherwise.  *suffix* contains the remaining dot-separated tokens
        after the overlay type (e.g. 'resampled_32k.HR075_MPRAGE').
    """
    name = Path(filename).name
    if name.lower().endswith('.gii'):
        name = name[:-4]
    parts = name.split('.')

    # Find the 'mesh' token
    mesh_idx = None
    for i, p in enumerate(parts):
        if p.lower() == 'mesh':
            mesh_idx = i
            break
    if mesh_idx is None:
        return None

    # After 'mesh' we expect an overlay-type token (not a mesh type)
    if mesh_idx + 1 >= len(parts):
        return None
    overlay_type = parts[mesh_idx + 1].lower()
    if overlay_type in MESH_TYPE_TOKENS:
        return None  # e.g. mesh.central.* is a mesh, not an overlay

    # Remaining tokens form the suffix
    suffix_parts = parts[mesh_idx + 2:]
    suffix = '.'.join(suffix_parts) if suffix_parts else ''
    return (overlay_type, suffix)


def is_combined_hemisphere_mesh(filename: str) -> bool:
    """True for a surface file name that holds both hemispheres.

    CAT12 replaces the ``lh``/``rh`` token with ``mesh`` for files covering
    both sides, e.g. ``mesh.central.Template_T1.gii`` or
    ``mesh.inflated.freesurfer.gii``.
    """
    parts = [p.lower() for p in Path(filename).name.split('.')]
    return any(
        p == 'mesh' and parts[i + 1] in MESH_TYPE_TOKENS
        for i, p in enumerate(parts[:-1])
    )


def is_spm_surface_overlay(filename: str) -> bool:
    """Check whether a file is a surface result of an SPM/CAT12 analysis.

    SPM stores surface-based analysis results as .gii/.dat pairs where:
    - The .gii file contains the GIFTI metadata referencing external binary data
    - The .dat file contains the actual scalar values
    - Data covers the template mesh the analysis was run on

    Three cues are accepted, in decreasing specificity:

    1. A known SPM result filename (``spmT_0001.gii``, ``con_0001.gii``, …).
    2. A ``.dat`` companion next to an ``SPM.mat``.
    3. Any non-mesh ``.gii`` inside a directory that holds an ``SPM.mat``.
       CAT12 writes its thresholded results there under free-form names such
       as ``logP_age_(polynomial_of_degree_3)_pFWE0.1_k0.gii``, which no
       naming rule can recognise.

    Results copied away from their ``SPM.mat`` are still recognised by
    :func:`is_overlay_file`, which falls back to the file content.

    Args:
        filename: Path to a potential SPM surface overlay file

    Returns:
        True if the file looks like a surface analysis result
    """
    p = Path(filename)
    if p.suffix.lower() != '.gii':
        return False
    # Known SPM analysis filename patterns
    spm_patterns = [
        r'^spmT_\d+\.gii$',     # T-statistic maps
        r'^spmF_\d+\.gii$',     # F-statistic maps
        r'^con_\d+\.gii$',      # Contrast images
        r'^ess_\d+\.gii$',      # Extra sum of squares
        r'^beta_\d+\.gii$',     # Beta (parameter) images
        r'^ResMS\.gii$',        # Residual mean square
        r'^RPV\.gii$',          # Resels per voxel
    ]
    name = p.name
    pattern_match = any(re.match(pat, name, re.IGNORECASE) for pat in spm_patterns)
    if pattern_match:
        return True
    # Any result file living next to an SPM.mat, provided it is not itself a
    # surface that happens to be stored in the analysis directory.
    if (p.parent / 'SPM.mat').exists() and not _is_gifti_mesh_by_name(name):
        if p.with_suffix('.dat').exists():
            return True
        return p.exists()
    return False


def is_overlay_file(filename: str) -> bool:
    """Heuristic check whether a path is an overlay (texture/label) rather than a mesh."""
    filename_only = Path(filename).name
    filename_lower = filename_only.lower()

    # FreeSurfer surfaces follow the lh.<kind> pattern of overlays too
    # (lh.orig, lh.smoothwm), but their magic number gives them away
    if _is_freesurfer_geometry(filename):
        return False

    # lh.kind.subject, or lh.kind without a subject
    parts = filename_lower.split('.')
    if len(parts) >= 2 and parts[0] in ('lh', 'rh') and parts[1] not in MESH_TYPE_TOKENS:
        return True

    # SPM surface analysis overlays
    if is_spm_surface_overlay(filename):
        return True

    # A .gii that holds values but no surface can only be an overlay
    if _is_scalars_only_gifti(filename):
        return True

    # Combined-hemisphere 'mesh.' overlays (e.g. s12.mesh.thickness.rest.gii)
    if _parse_mesh_combined_overlay(filename) is not None:
        return True

    overlay_patterns = [
        '.shape.gii', '.label.gii',  # BIDS: per-vertex values / labels by definition
        '_desc-thickness.', '_desc-pbt.',  # older BIDS shape names
        '.annot',  # FreeSurfer annotation
        '_label-',  # BIDS label files
        '.txt'  # Text overlays
    ]
    return any(p in filename_lower for p in overlay_patterns)


def discover_spm_overlays(directory: str) -> List[str]:
    """Find all SPM surface analysis overlay files in *directory*.

    Looks for known SPM result patterns (spmT_*.gii, spmF_*.gii,
    con_*.gii, beta_*.gii, etc.) in a directory that contains an
    SPM.mat file.  Returns a sorted list of absolute paths.

    Args:
        directory: Path to an SPM analysis directory.

    Returns:
        Sorted list of SPM overlay .gii files found in the directory.
    """
    d = Path(directory)
    if not d.is_dir():
        return []
    spm_mat = d / 'SPM.mat'
    if not spm_mat.exists():
        return []
    spm_patterns = [
        'spmT_*.gii', 'spmF_*.gii', 'con_*.gii',
        'ess_*.gii', 'beta_*.gii', 'ResMS.gii', 'RPV.gii',
    ]
    found: List[str] = []
    for pat in spm_patterns:
        found.extend(str(p) for p in sorted(d.glob(pat)))
    # Also include any other .gii files with a .dat companion
    for gii in sorted(d.glob('*.gii')):
        if str(gii) not in found and gii.with_suffix('.dat').exists():
            found.append(str(gii))
    return found


# ---------- The two hemispheres ----------
def hemisphere_of(filename) -> Optional[str]:
    """``'lh'`` or ``'rh'`` when the name names a hemisphere, else None.

    Covers the FreeSurfer/CAT12 (``lh.``), BIDS (``_hemi-L_``) and plain
    (``left``) conventions.
    """
    name = Path(filename).name
    for left, right in HEMI_MARKERS:
        if left in name:
            return 'lh'
        if right in name:
            return 'rh'
    return None


def _hemi_counterpart(path: Path) -> Optional[Path]:
    """Return the file of the other hemisphere, in either direction.

    Picking ``rh.central.subj.gii`` looks for ``lh.central.subj.gii`` just as
    the other way round; which side the given file is decides where the pair
    ends up (see :func:`read_mesh_pair`).  The returned path is not checked
    for existence, and files that name no hemisphere return None.
    """
    name = path.name
    for left, right in HEMI_MARKERS:
        if left in name:
            return path.with_name(name.replace(left, right))
        if right in name:
            return path.with_name(name.replace(right, left))
    return None


def order_by_hemisphere(filename, own, other):
    """Sort a pair of loaded objects into (left, right).

    *own* belongs to *filename* and *other* to its counterpart, so the name
    decides which of the two is the left hemisphere.
    """
    if other is None:
        return own, None
    if hemisphere_of(filename) == 'rh':
        return other, own
    return own, other


def split_hemispheres(poly: vtkPolyData, filename: str) -> Optional[Tuple[vtkPolyData, vtkPolyData]]:
    """Split a surface that stores LH and RH back to back, if it is one.

    Three cues are accepted: the CAT12 ``mesh.*`` naming of surfaces
    (``mesh.central.*``) and of overlays carrying their geometry
    (``s12.mesh.thickness.*``), and a vertex count of twice a shipped
    template.  The split is only used when the two halves are self-contained:
    a single hemisphere would lose every triangle crossing the split, which is
    how a false cue is detected.

    Returns:
        (poly_l, poly_r), or None when the surface is a single hemisphere.
    """
    n_total = poly.GetNumberOfPoints()
    half = n_total // 2
    if n_total < 2 or n_total % 2:
        return None
    if not (
        is_combined_hemisphere_mesh(filename)
        or _parse_mesh_combined_overlay(filename) is not None
        or half in TEMPLATE_HEMI_POINTS
    ):
        return None
    try:
        poly_l, poly_r = split_combined_mesh(poly, half)
    except ValueError:      # not made of triangles
        return None
    kept = poly_l.GetNumberOfPolys() + poly_r.GetNumberOfPolys()
    if poly_r.GetNumberOfPolys() == 0 or kept != poly.GetNumberOfPolys():
        return None
    return poly_l, poly_r


def read_mesh_pair(mesh_path: str) -> Tuple[vtkPolyData, Optional[vtkPolyData]]:
    """Load a surface together with the surface of the other hemisphere.

    The counterpart is either a sibling file (``lh.`` <-> ``rh.``, in either
    direction) or the second half of a combined ``mesh.*`` surface.  Without
    one, the right entry is None and only the left column of the montage is
    drawn.
    """
    poly = read_gifti_mesh(str(mesh_path))
    pair = split_hemispheres(poly, str(mesh_path))
    if pair is not None:
        return pair
    other = _hemi_counterpart(Path(mesh_path))
    if other is not None and other.exists():
        try:
            return order_by_hemisphere(mesh_path, poly, read_gifti_mesh(str(other)))
        except Exception as exc:
            print(f"Shown without the other hemisphere, {other} cannot be read: {exc}",
                  file=sys.stderr)
    return poly, None


def _mesh_point_capacity(mesh_path: Path) -> Tuple[int, int]:
    """Return (points of *mesh_path*, points of both hemispheres together).

    The second value equals the first when no opposite-hemisphere file exists,
    so a caller can simply test its scalar count against both numbers.
    """
    n_l = _gifti_point_count(str(mesh_path))
    if n_l <= 0:
        return (0, 0)
    other = _hemi_counterpart(mesh_path)
    n_r = _gifti_point_count(str(other)) if (other is not None and other.exists()) else 0
    return (n_l, n_l + n_r)


# ---------- The templates ----------

# Vertices per hemisphere of the shipped resampling templates.  Overlays that
# were resampled to one of these meshes can be matched by value count alone,
# which is the only reliable clue when the filename says nothing about the
# underlying surface (CAT12/SPM statistic folders, for example).
TEMPLATE_HEMI_POINTS = {
    4002: 'templates_surfaces_4k',
    32492: 'templates_surfaces_32k',
    163842: 'templates_surfaces_164k',
}

DEFAULT_TEMPLATE_DIR = 'templates_surfaces_32k'


def _get_template_surface_dir(n_points: Optional[int] = None) -> Path:
    """Return the directory holding the resampling template surfaces.

    They are downloaded on first use.  When that fails, the reason is printed
    and the directory lacks the files, which the callers check for.

    Args:
        n_points: Optional vertex count of the data to display.  Accepts either
            a per-hemisphere count (e.g. 32492) or a combined LH+RH count
            (e.g. 64984) and selects the matching template resolution.
            Without it, the 32k templates used by T1Prep are returned.

    Returns:
        Path to the ``templates_surfaces_*`` directory.
    """
    name = DEFAULT_TEMPLATE_DIR
    if n_points:
        for hemi_pts, dirname in TEMPLATE_HEMI_POINTS.items():
            if n_points in (hemi_pts, 2 * hemi_pts):
                name = dirname
    try:
        return templates.folder(name)
    except (RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return templates.root() / name


def _template_mesh_for_points(n_points: int, hemi: str = 'lh') -> Optional[Path]:
    """Return the template central surface matching *n_points*, if any.

    Args:
        n_points: Per-hemisphere or combined LH+RH vertex count.
        hemi: ``'lh'`` or ``'rh'``.

    Returns:
        Path to ``<hemi>.central.freesurfer.gii`` of the matching template
        resolution, or None when the count matches no shipped template.
    """
    if not n_points:
        return None
    for hemi_pts, dirname in TEMPLATE_HEMI_POINTS.items():
        if n_points in (hemi_pts, 2 * hemi_pts):
            cand = _get_template_surface_dir(n_points) / f'{hemi}.central.freesurfer.gii'
            return cand if cand.exists() else None
    return None


def available_surface_atlases() -> List[Tuple[str, str]]:
    """The surface atlases of T1Prep, as (name, left annot) pairs.

    Only the left file is listed; the right one is found from its name, the
    same way the hemispheres of a mesh are.  The files may still have to be
    downloaded (``templates.ensure``): a menu must not wait for that.
    """
    folder = templates.root() / 'atlases_surfaces_32k'
    return [(name[len('lh.'):-len('.annot')], str(folder / name))
            for name in templates.listing(folder.name)
            if name.startswith('lh.') and name.endswith('.annot')]


# ---------- The surface an overlay belongs to ----------
def _bids_overlay_to_mesh(overlay_path: Path) -> Optional[Path]:
    """Map a BIDS overlay to the midthickness surface it belongs to.

    ``sub-01_hemi-L_thickness.shape.gii`` -> ``sub-01_hemi-L_midthickness.surf.gii``,
    built from the same ``Names.tsv`` pattern the pipeline used to write it.
    The overlay's own ``_space-``/``_desc-`` entities are tried first, then
    the native surface.  Returns the first candidate that exists, else the
    native candidate (so a caller's later fallbacks still have a name to work
    with), or ``None`` when the name is not a BIDS overlay at all.
    """
    m = _BIDS_OVERLAY_RE.match(overlay_path.name)
    if not m:
        return None
    rest = m.group("rest") or ""
    space = next(iter(re.findall(r"(_space-[^_.]+)", rest)), "")
    desc = next(iter(re.findall(r"(_desc-[^_.]+)", rest)), "")
    names = NameTable(name_file)

    def _build(sp: str, de: str) -> Path:
        return overlay_path.parent / names.substitute(
            "Mid_surface", BIDS_COLUMN, bname=m.group("bname"),
            hemi=m.group("side").upper(), space=sp, desc=de)

    native = _build("", "")
    for candidate in (_build(space, desc), _build(space, ""), _build("", desc), native):
        if candidate.exists():
            return candidate
    return native


def _freesurfer_mesh_fallback(mesh_path: Path) -> Path:
    """The FreeSurfer surface to use when a derived central surface is missing.

    A FreeSurfer ``surf/`` folder has no ``lh.central.gii``, so an overlay
    such as ``lh.thickness`` is shown on the pial surface next to it
    (``lh.pial``, or a ``.gii`` export of it).  Returns *mesh_path* unchanged
    when it exists or no pial surface is found.
    """
    if mesh_path.exists():
        return mesh_path
    name = mesh_path.name
    stem = name[:-4] if name.lower().endswith('.gii') else name
    parts = stem.split('.')
    if len(parts) < 2 or parts[0] not in ('lh', 'rh') or parts[1] != 'central':
        return mesh_path
    for kind in ('pial', 'white'):
        base = '.'.join([parts[0], kind] + parts[2:])
        for cand in (mesh_path.with_name(base), mesh_path.with_name(base + '.gii')):
            if cand.exists():
                return cand
    return mesh_path


def _central_surface_name(name: str) -> Optional[str]:
    """``lh.thickness.sub.gii`` or ``lh.thickness.sub`` -> ``lh.central.sub.gii``.

    None for a name that is not of this kind, and for that of a surface.
    """
    if name.lower().endswith('.gii'):
        name = name[:-4]
    hemi, *tokens = [token for token in name.split('.') if token] or ['']
    if hemi.lower() not in ('lh', 'rh') or not tokens or tokens[0] in MESH_TYPE_TOKENS:
        return None
    return '.'.join([hemi.lower(), 'central', *tokens[1:], 'gii'])


def _annotation_mesh(path: Path) -> Optional[Path]:
    """The surface an annotation such as ``lh.aparc_DK40.freesurfer.sub.annot`` belongs to.

    The atlas part of the name can hold dots itself, so leading tokens are
    dropped until a central surface of that name exists next to the file
    (``lh.central.sub.gii``).  An atlas of the templates has none; it is shown
    on the template surface with its number of vertices.
    """
    parts = path.name[:-len('.annot')].split('.')
    if len(parts) < 2 or parts[0].lower() not in ('lh', 'rh'):
        return None
    hemi, tokens = parts[0].lower(), parts[1:]
    for start in range(1, len(tokens) + 1):      # tokens[0] is the atlas itself
        rest = '.'.join(tokens[start:])
        mesh = _freesurfer_mesh_fallback(
            path.parent / (f'{hemi}.central.{rest}.gii' if rest else f'{hemi}.central.gii'))
        if mesh.exists():
            return mesh
    try:
        count = len(read_annotation(str(path))[0])
    except RuntimeError:
        return None
    return _template_mesh_for_points(count, hemi)


def convert_filename_to_mesh(overlay_filename: str) -> str:
    """
    Convert an overlay filename to the corresponding mesh filename.
    
    Args:
        overlay_filename: The overlay file (e.g., thickness, pbt, etc.)
        
    Returns:
        str: The corresponding mesh filename
    """
    overlay_path = Path(overlay_filename)

    if is_annotation_file(overlay_filename):
        mesh = _annotation_mesh(overlay_path)
        if mesh is not None:
            return str(mesh)

    # SPM analysis overlays map to the template mesh they were computed on
    if is_spm_surface_overlay(overlay_filename):
        tpl = _template_mesh_for_points(_gifti_scalar_count(overlay_filename))
        if tpl is not None:
            return str(tpl)
        template_dir = _get_template_surface_dir()
        lh_template = template_dir / 'lh.central.freesurfer.gii'
        if lh_template.exists():
            return str(lh_template)

    # Combined-hemisphere 'mesh.' overlays
    # e.g. s12.mesh.thickness.resampled_32k.HR075_MPRAGE.gii
    #   -> try lh.central.<suffix>.gii, then progressively strip prefix tokens,
    #      then fall back to the 32k template mesh.
    parsed = _parse_mesh_combined_overlay(overlay_filename)
    if parsed is not None:
        _ov_type, suffix = parsed
        # Try exact suffix first, then progressively strip leading tokens
        # e.g. suffix = 'resampled_32k.HR075_MPRAGE'
        # try: lh.central.resampled_32k.HR075_MPRAGE.gii
        # try: lh.central.HR075_MPRAGE.gii
        suffix_tokens = suffix.split('.') if suffix else []
        for start_idx in range(len(suffix_tokens) + 1):
            sub_suffix = '.'.join(suffix_tokens[start_idx:])
            if sub_suffix:
                mesh_name = f"lh.central.{sub_suffix}.gii"
            else:
                mesh_name = "lh.central.gii"
            cand = overlay_path.parent / mesh_name
            if cand.exists():
                return str(cand)
        # Fall back to 32k template (resampled_32k data lives on this mesh)
        template_dir = _get_template_surface_dir()
        lh_template = template_dir / 'lh.central.freesurfer.gii'
        if lh_template.exists():
            return str(lh_template)

    # BIDS overlays: derive the midthickness surface from the producer's own
    # naming pattern.  (An earlier hand-rolled pattern here used Path.stem,
    # which leaves ``thickness.shape`` in the base name, and a
    # ``_space-..._desc-midthickness`` form the pipeline never wrote.)
    mesh_candidate: Optional[Path] = None
    if detect_naming_scheme(overlay_filename):
        mesh_candidate = _bids_overlay_to_mesh(overlay_path)

    # CAT12 and FreeSurfer names: the central surface, or what stands in for it
    if mesh_candidate is None:
        mesh_name = _central_surface_name(overlay_path.name)
        if mesh_name is not None:
            mesh_candidate = _freesurfer_mesh_fallback(overlay_path.parent / mesh_name)

    result = mesh_candidate or overlay_path
    # No usable surface from the name — statistic results (TFCE_*, logP_*, …)
    # follow no convention and may sit in a folder without any surface.  Their
    # value count still identifies the template they were computed on.
    if _gifti_point_count(str(result)) <= 0:
        tpl = _template_mesh_for_points(_gifti_scalar_count(str(overlay_path)))
        if tpl is not None:
            return str(tpl)
    return str(result)


# ---------- The other surfaces of a subject ----------

#: Surfaces the viewer offers to switch between, in the order they are shown.
#: A subset of the tokens above: 'mc' and 'sqrtsulc' name scalar files rather
#: than meshes, and sphere/pial/white add little next to these three.
SWITCHABLE_SURFACES = ('central', 'inflated', 'patch')

#: The folded surface of a FreeSurfer subject, which has no central one: it
#: takes the place of 'central' in the surface menu when that is missing.
FOLDED_FALLBACK = 'pial'

#: Surfaces that no longer lie where the brain is: a volume is read on the
#: folded surface they were made from, which has the same vertices
UNFOLDED_SURFACES = ('inflated', 'sphere', 'patch')


def sibling_file(path, token: str) -> Optional[Path]:
    """``lh.<token>.<rest>`` next to the surface *path*, if it exists.

    CAT12 names every file of a subject after the same pattern and only the
    type token differs (``lh.central.sub-01.gii``, ``lh.mc.sub-01``), so
    swapping that token finds the others.  Names without one return None.
    """
    path = Path(path)
    parts = path.name.split('.')
    for index, part in enumerate(parts):
        if part not in MESH_TYPE_TOKENS:
            continue
        candidate = list(parts)
        candidate[index] = token
        sibling = path.with_name('.'.join(candidate))
        return sibling if sibling.exists() else None
    return None


def map_volume_to_mesh(volume, mesh_path: str, sampling: str = 'crossing'
                       ) -> Tuple["np.ndarray", Optional["np.ndarray"]]:
    """Intensities of *volume* on the surface *mesh_path*, as (left, right).

    The pair follows :func:`read_mesh_pair`, so the values fit the surfaces
    the viewer shows for that file.  An inflated, spherical or flattened
    surface is read at the position of its folded (central) sibling: where it
    is drawn has nothing to do with the brain.
    """
    shown = read_mesh_pair(mesh_path)
    source = shown
    if any(part in UNFOLDED_SURFACES for part in Path(mesh_path).name.split('.')):
        central = (sibling_file(mesh_path, 'central')
                   or sibling_file(mesh_path, FOLDED_FALLBACK))
        if central is not None:
            folded = read_mesh_pair(str(central))
            if all((a is None) == (b is None) and
                   (a is None or a.GetNumberOfPoints() == b.GetNumberOfPoints())
                   for a, b in zip(folded, shown)):
                source = folded
    return tuple(None if poly is None
                 else map_volume_to_surface(volume, poly, sampling)
                 for poly in source)

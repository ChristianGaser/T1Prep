"""The options of CAT_SurfView: command line, presets and defaults file."""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from ..cli_help import ArgumentParser, RawTextHelpFormatter, add_hidden_aliases
from .colormaps import BIPOLAR, C1, C2, C3, COLORMAP_NAMES, COLORMAP_ORDER, FIRE, JET
from .surf_data import VOL2SURF_SAMPLING, is_gifti_mesh_file
from .surf_files import (
    _is_gifti_mesh_by_name, _parse_mesh_combined_overlay, convert_filename_to_mesh,
    is_overlay_file,
)


DEFAULT_WINDOW_SIZE = (1800, 800)

#: How many views a folded surface can be shown in (``--views``)
MONTAGE_VIEWS = (6, 4, 2)

#: Option sets selected with ``--preset``.  Keys are the command-line option
#: names, so a preset is written the way it would be typed; options given
#: explicitly on the command line keep precedence over the preset.
#: (Not called "style": Qt claims -style for its widget style.)
PRESETS = {
    1: {'c3': True, 'discrete': 16},
}

#: One-line description per preset, shown in the help
PRESET_HELP = {
    1: 'C3 colormap with 16 discrete levels',
}

#: The colormap options form one group: a preset must not override a colormap
#: the user asked for, whichever of the flags it was
_COLORMAP_FLAGS = ('fire', 'bipolar', 'c1', 'c2', 'c3')


@dataclass
class Options:
    """Everything the command line can ask for, in one object.

    Built by :func:`parse_args` and kept on the viewer as ``self.opts``, so a
    control-panel change and a command-line flag end up in the same place.
    """

    mesh_left: Optional[str]
    meshes: List[str] = None  # Multiple mesh files (for navigation when no overlay)
    overlay: Optional[str] = None
    overlays: List[str] = None  # Multiple overlays
    overlay_bkg: Optional[str] = None
    volume: Optional[str] = None  # 3D NIfTI shown in orthoview, mapped onto a bare surface
    range: Tuple[float, float] = (0.0, -1.0)
    range_bkg: Tuple[float, float] = (0.0, -1.0)
    clip: Tuple[float, float] = (0.0, -1.0)
    size: Tuple[int, int] = DEFAULT_WINDOW_SIZE
    title: Optional[str] = None
    output: Optional[str] = None
    fontsize: int = 0
    opacity: float = 0.8
    stats: bool = False  # legacy flag; if true and no title_mode set, implies 'stats'
    title_mode: str = 'shape'  # 'shape' | 'stats' | 'none'
    inverse: bool = False
    colorbar: bool = False
    discrete: int = 0
    log: bool = False
    white: bool = False
    panel: bool = False  # start with control dock hidden by default
    colormap: int = JET
    fix_scaling: bool = False  # Fix scaling across overlays
    free_zoom: bool = False    # Let the mouse change the zoom
    sampling: str = 'crossing'  # How a volume is mapped; see VOL2SURF_SAMPLING
    views: int = 6             # Views of the montage; see montage_layout()


# ---------- The defaults file ----------
def _parse_bool(s: str) -> bool:
    return str(s).strip().lower() in ('1','true','yes','on')


def _parse_floats_csv(s: str, n_expected: int = None) -> Tuple[float, ...]:
    parts = [p for p in re.split(r'[;,\s]+', str(s).strip()) if p]
    vals = tuple(float(p) for p in parts)
    if n_expected and len(vals) != n_expected:
        raise ValueError(f'Expected {n_expected} numbers, got {len(vals)}')
    return vals


def _cm_from_name(name: str) -> int:
    name = str(name).strip().upper()
    if name not in COLORMAP_NAMES:
        raise ValueError(f"expected one of {', '.join(COLORMAP_NAMES)}")
    return COLORMAP_ORDER[COLORMAP_NAMES.index(name)]


def _load_defaults_file(path: str) -> dict:
    """The ``key=value`` lines of a defaults file."""
    cfg = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if '=' in line and not line.startswith('#'):
                key, val = line.split('=', 1)
                cfg[key.strip()] = val.strip().strip('"\'')
    return cfg


#: What a defaults file can set: the option, and how its value is read
_DEFAULTS_KEYS = {
    'opacity': float,
    'discrete': int,
    'inverse': _parse_bool,
    'colorbar': _parse_bool,
    'fontsize': int,
    'panel': _parse_bool,
    'fix_scaling': _parse_bool,
    'white': _parse_bool,
    'log': _parse_bool,
    'title_mode': str,
    'range': lambda s: _parse_floats_csv(s, 2),
    'range_bkg': lambda s: _parse_floats_csv(s, 2),
    'clip': lambda s: _parse_floats_csv(s, 2),
    'size': lambda s: tuple(int(x) for x in _parse_floats_csv(s, 2)),
    'colormap': _cm_from_name,
}


def _options_from_cfg(cfg: dict) -> dict:
    """The option values of a defaults file; one that cannot be read is named and left out."""
    values = {}
    for key, read in _DEFAULTS_KEYS.items():
        if key in cfg:
            try:
                values[key] = read(cfg[key])
            except ValueError as exc:
                print(f"defaults file: {key}={cfg[key]} is not used: {exc}", file=sys.stderr)
    return values


# ---------- The command line ----------
def _build_parser() -> argparse.ArgumentParser:
    """The command-line interface of CAT_SurfView.

    Kept apart from :func:`parse_args`, which is about what the arguments
    then mean — the defaults file, the presets and which positional is a
    mesh and which an overlay.
    """
    p = ArgumentParser(
        prog='CAT_SurfView',
        description='Render LH/RH cortical surfaces with optional overlays (CAT_SurfView).',
        epilog=(
            'Examples:\n'
            '  CAT_SurfView lh.central.subj.gii                 surface mesh\n'
            '  CAT_SurfView lh.thickness.subj                   overlay (mesh found automatically)\n'
            '  CAT_SurfView lh.central.subj.gii --overlay lh.thickness.subj\n'
            '  CAT_SurfView sub-*/lh.thickness.*                many overlays, ←/→ to step through\n'
            '  CAT_SurfView --range 6 16 --clip -100 6 --colorbar stat/logP_*.gii\n'
            '  CAT_SurfView --preset 1 lh.thickness.subj        predefined settings\n'
            '  CAT_SurfView --output view.png lh.thickness.subj write a PNG and exit\n'
            '  CAT_SurfView lh.pial.subj.gii lh.white.subj.gii --volume mri/msubj.nii\n'
            '                                                   T1 intensities on each surface\n'
            '\n'
            'How the surface is determined:\n'
            '  An overlay does not reference its surface, so it is looked up in this order:\n'
            '    1. geometry stored inside the overlay file itself (CAT12 mesh.* and\n'
            '       statistic results usually carry it),\n'
            '    2. the mesh matching the overlay name (lh.thickness.subj -> lh.central.subj.gii,\n'
            '       sub-01_hemi-L_thickness.shape.gii -> sub-01_hemi-L_midthickness.surf.gii)\n'
            '       or a central/midthickness surface in the same folder; a FreeSurfer\n'
            '       folder without one uses lh.pial (lh.thickness -> lh.pial),\n'
            '    3. the number of values, matched against the 4k/32k/164k templates.\n'
            '  Step 3 is what makes free-form names work, e.g. CAT12/SPM statistic folders\n'
            '  (logP_*.gii, TFCE_*.gii), and it is re-run for every overlay, so files\n'
            '  from different folders, subjects or mesh resolutions can be mixed in one call.\n'
            '  The other hemisphere is added when its file sits next to the selected one —\n'
            '  lh./rh., left/right or _hemi-L_/_hemi-R_, in either direction — or when a mesh\n'
            '  (mesh.central.*) or overlay holds both hemispheres back to back.\n'
            '\n'
            'Keys:\n'
            '  ←/→ previous/next overlay (or mesh)   u/d/l/r rotate   o reset view\n'
            '  b flip dorsal views   w/s wireframe/shaded   g screenshot   h key help   q quit\n'
            '\n'
            'Batch use:\n'
            '  --output renders the view, writes the PNG and exits, so the viewer can be\n'
            '  called in a loop.  With several overlays the first one is written.\n'
        ),
        formatter_class=RawTextHelpFormatter,
    )
    # Accept one or more positional inputs. If more than one is given, treat all as overlays
    # and derive the mesh from the first overlay via naming rules.
    # Every option is spelled '--name'; the single-dash spellings this viewer
    # used before stay valid but are hidden from the help.  '-help' cannot be
    # an alias of '--help' because argparse would read it as '-h' with a
    # stray 'elp', so it is added as its own hidden action.
    add_hidden_aliases(p, '-help')
    p.add_argument(
        'inputs', nargs='*',
        help='Mesh and/or overlay files. Several overlays can be stepped through with ←/→.'
    )
    p.add_argument('--overlay','-overlay','-ov', dest='overlay', help='Overlay scalars (.gii, FreeSurfer morph, or text)')
    p.add_argument('--overlays','-overlays', dest='overlays', nargs='+', help='Multiple overlay files for navigation')
    p.add_argument('--bkg','-bkg', dest='overlay_bkg', help='Background scalars for curvature shading (.gii or text)')
    p.add_argument('--volume','-volume','-vol','--nifti', dest='volume',
                   help='3D NIfTI volume to show in a linked orthogonal slice window.\n'
                        'Clicking the surface moves the slices and vice versa.\n'
                        'Without an overlay, the intensities where each surface passes\n'
                        'through the volume are shown on it (one map per surface).')
    p.add_argument('--sampling', dest='sampling', choices=sorted(VOL2SURF_SAMPLING),
                   default='crossing',
                   help='How --volume is read onto a surface (CAT_Vol2Surf -maxabs):\n'
                        '  crossing = only where the surface passes through it\n'
                        '             (-start 0 -end 0 -steps 1; default)\n'
                        '  band     = largest value from -0.5 to 0.5 mm along the normal\n'
                        '             (-start -0.5 -end 0.5 -steps 7, the CAT_Vol2Surf defaults)')
    p.add_argument('--range','-range','-r', dest='range', nargs=2, type=float, default=[0.0, -1.0],
                   help='Overlay value range (min max); omit for auto-scaling.\n'
                        'Given explicitly, it also overrides the thickness/pbt presets.')
    p.add_argument('--range-bkg','-range-bkg','-rb', dest='range_bkg', nargs=2, type=float, default=[0.0, -1.0],
                   help='Background (curvature) value range (min max); omit for auto-scaling.')
    p.add_argument('--clip','-clip','-cl', dest='clip', nargs=2, type=float, default=[0.0, -1.0],
                   help='Hide values between min and max (min max); min == max disables it.\n'
                        'Bounds shared with --range are included, so "--range 6 16 --clip -100 6"\n'
                        'hides everything up to 6.')
    p.add_argument('--size','-size','-sz', dest='size', nargs=2, type=int, default=list(DEFAULT_WINDOW_SIZE), help='Window size in pixels (width height)')
    p.add_argument('--views', dest='views', type=int, choices=sorted(MONTAGE_VIEWS), default=6,
                   help='Views of the montage: 6 = lateral, medial and dorsal (default),\n'
                        '4 = lateral and medial, 2 = lateral only. The smaller sheets\n'
                        'suit a small picture (--size, --output).')
    p.add_argument('--title','-title', dest='title', help='Window/title string (overrides auto title)')
    p.add_argument('--output','-output','-save', dest='output',
                   help='Render to this PNG file and exit without user interaction (batch mode)')
    p.add_argument('--fontsize','-fontsize','-fs', dest='fontsize', type=int, default=0, help='Title/font size (0 = auto)')
    p.add_argument('--opacity','-opacity','-op', dest='opacity', type=float, default=0.8, help='Overlay opacity')
    p.add_argument('--stats','-stats', action='store_true', help='Deprecated: same as --title-mode stats when colorbar is shown')
    p.add_argument('--title-mode','-title-mode', dest='title_mode', choices=['shape','stats','none'], default='shape',
                   help='Colorbar title: shape (filename), stats, or none')
    p.add_argument('--inverse','-inverse', action='store_true', help='Invert the overlay colormap')
    p.add_argument('--colorbar','-colorbar','-cb', dest='colorbar', action='store_true',
                   help='Show the colorbar, as the packaged defaults file does\n'
                        '(only has an effect with an overlay)')
    p.add_argument('--no-colorbar', dest='colorbar', action='store_false', help='Leave the colorbar out')
    p.set_defaults(colorbar=False)
    p.add_argument('--discrete','-discrete','-dsc', dest='discrete', type=int, default=0,
                   help='Number of discrete color levels (0 = continuous)')
    p.add_argument('--log','-log', action='store_true',
                   help='Label the colorbar with p-values (-log10(p) overlay).\n'
                        'Applied automatically when the file name contains "log".')
    p.add_argument('--white','-white', action='store_true', help='Use a white background')
    # Control panel visibility (default: hidden)
    p.add_argument('--panel','-panel', dest='panel', action='store_true', help='Start with the control panel shown')
    p.add_argument('--no-panel','-no-panel', dest='panel', action='store_false', help='Start with the control panel hidden (default)')
    p.set_defaults(panel=False)
    # Colormap selection (default: jet)
    p.add_argument('--fire','-fire', action='store_true', help='Use the fire colormap')
    p.add_argument('--bipolar','-bipolar', action='store_true', help='Use the bipolar colormap')
    p.add_argument('--c1','-c1', action='store_true', help='Use custom colormap 1')
    p.add_argument('--c2','-c2', action='store_true', help='Use custom colormap 2')
    p.add_argument('--c3','-c3', action='store_true', help='Use custom colormap 3')
    p.add_argument('--preset','-preset', dest='preset', type=int, default=0, metavar='N',
                   help='Predefined settings:\n'
                        + '\n'.join(f'  {n} = {PRESET_HELP.get(n, "")}'
                                    for n in sorted(PRESETS))
                        + '\nOptions given explicitly take precedence.')
    p.add_argument('--free-zoom','-free-zoom', dest='free_zoom', action='store_true',
                   help='Allow zooming with the mouse or trackpad (off by default, '
                        'because a right-click then keeps the view zooming)')
    p.add_argument('--fix-scaling','-fix-scaling', dest='fix_scaling', action='store_true',
                   help='Keep the range of the first overlay for all following ones')
    # External defaults file for viewer settings (key=value lines)
    p.add_argument('--defaults','-defaults', dest='defaults', help='Path to a defaults file (key=value) to override built-in defaults')
    # Called without any argument: show the help instead of opening an empty window
    return p


def parse_args(argv: List[str]) -> Options:
    """Turn command-line arguments into :class:`Options`.

    Positional arguments may be meshes or overlays in any order — what a file
    holds is decided by its name and, where that is not enough, its contents.
    A defaults file and ``--preset`` fill in what was not given explicitly.
    """
    p = _build_parser()
    # Called with nothing at all: the synopsis says what the viewer takes,
    # '--help' then gives the full description
    p.exit_without_arguments(argv)
    a = p.parse_args(argv)

    # A defaults file and a preset change what the parser falls back on, so
    # anything given on the command line wins, whatever its value is
    try:
        cfg = _load_defaults_file(a.defaults or str(
            Path(__file__).resolve().parents[1] / 'data' / 'cat_surf_view_defaults.txt'))
    except OSError as exc:
        p.error(f"cannot read the defaults file: {exc}")
    p.set_defaults(**_options_from_cfg(cfg))
    if a.preset:
        preset = PRESETS.get(int(a.preset))
        if preset is None:
            p.error(f"Unknown --preset {a.preset}; available: "
                    f"{', '.join(str(n) for n in sorted(PRESETS))}")
        preset = dict(preset)
        if any(getattr(a, flag, False) for flag in _COLORMAP_FLAGS):
            for flag in _COLORMAP_FLAGS:
                preset.pop(flag, None)
        p.set_defaults(**preset)
    a = p.parse_args(argv)

    cm = getattr(a, 'colormap', JET)     # of a defaults file
    if a.fire: cm = FIRE
    if a.bipolar: cm = BIPOLAR
    if a.c1: cm = C1
    if a.c2: cm = C2
    if a.c3: cm = C3

    d = int(a.discrete)
    if d < 0 or d > 256:
        p.error("Parameter --discrete should be 0..256")

    def is_mesh(path: str) -> bool:
        """By the name, which is faster than reading every file, or else by the
        contents: FreeSurfer's lh.pial has no extension to go by."""
        return _is_gifti_mesh_by_name(path) or is_gifti_mesh_file(path)

    # What the files given without an option are
    meshes: List[str] = []
    overlays: List[str] = a.overlays or []
    overlay: Optional[str] = a.overlay
    mesh_left = ''
    if len(a.inputs) == 1:
        single = a.inputs[0]
        # A combined 'mesh.' overlay holds a surface as well, but is given for
        # its values
        if _parse_mesh_combined_overlay(single) is not None or (
                not is_mesh(single) and is_overlay_file(single)):
            overlay = single
            mesh_left = convert_filename_to_mesh(single)
        else:
            mesh_left = single
    elif a.inputs:
        meshes = [path for path in a.inputs if is_mesh(path)]
        # Everything else is an overlay, whatever its name, so that none is dropped
        overlays = [path for path in a.inputs if path not in meshes] or overlays
        mesh_left = meshes[0] if meshes else ''
    if overlays:
        overlay = None
    first = overlays[0] if overlays else overlay
    if first and not mesh_left:
        mesh_left = convert_filename_to_mesh(first)

    return Options(
        mesh_left=mesh_left,
        meshes=meshes,
        overlay=overlay,
        overlays=overlays,
        overlay_bkg=a.overlay_bkg,
        volume=a.volume,
        range=tuple(a.range),
        range_bkg=tuple(a.range_bkg),
        clip=tuple(a.clip),
        size=tuple(a.size),
        title=a.title,
        output=a.output,
        fontsize=a.fontsize,
        opacity=a.opacity,
        stats=a.stats,
        title_mode='stats' if a.stats else a.title_mode,
        inverse=a.inverse,
        colorbar=a.colorbar,
        discrete=d,
        log=a.log,
        white=a.white,
        panel=a.panel,
        colormap=cm,
        fix_scaling=a.fix_scaling,
        free_zoom=a.free_zoom,
        sampling=a.sampling,
        views=a.views,
    )

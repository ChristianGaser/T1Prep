"""The run of T1Prep: every image through segmentation and surfaces.

``scripts/T1Prep`` and ``t1prep-run`` both end here.  The bash script adds the
environment of a source checkout, the defaults file and ``--multi``, which
distributes the images over several processes::

    python -m t1prep.t1prep [options] file.nii.gz

API::

    from t1prep import run_t1prep
    run_t1prep("sub-01_T1w.nii.gz", out_dir="/results", bids=True)

An image goes through two stages, each in processes of its own:

1. ``t1prep.segment``: skull-stripping, segmentation, registration, volumes of
   regions
2. ``t1prep.surface_estimation``: surfaces, both hemispheres at once
"""
from __future__ import annotations

import argparse
import glob
import os
import platform
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, NamedTuple, Optional, Sequence, Union

# Command-line behaviour shared by every T1Prep tool: no argument prints the
# synopsis, --help the full description, and only "--" options are advertised.
from .cli_help import ArgumentParser
from ._telemetry import NO_TRACK_ENV, report_counts
from .launch.progress import format_duration
from .nn.backends import BACKEND_ENV, backend_names

VOLUME_ATLASES = "'neuromorphometrics', 'cobra'"
SURFACE_ATLASES = "'aparc_DK40.freesurfer','aparc_a2009s.freesurfer'"


# ---------------------------------------------------------------------------
# Atlas argument normalisation
# ---------------------------------------------------------------------------

def _as_atlas_str(arg: Optional[Union[str, Sequence[str]]]) -> str:
    """Normalise an atlas argument to a comma-separated string.

    Accepts either a plain string (passed through) or a sequence of atlas
    names.  Returns an empty string when *arg* is ``None`` or empty.
    """

    if arg is None:
        return ""
    if isinstance(arg, str):
        return arg
    items = [str(a) for a in arg if a is not None and str(a) != ""]
    return ", ".join(f"'{a}'" for a in items)


# ---------------------------------------------------------------------------
# Output-directory resolution  (Python port of t1prep_output_folder_from_input)
# ---------------------------------------------------------------------------

def _resolve_output_dirs(
    input_file: str,
    out_dir: Optional[str] = None,
    version: str = "",
    use_amap: bool = False,
) -> tuple:
    """Return *(outdir0, use_subfolder, bname)*.

    Mirrors ``t1prep_output_folder_from_input`` in ``scripts/T1Prep_utils.sh``.

    Parameters
    ----------
    input_file:
        Path to the input NIfTI file.
    out_dir:
        Optional override for the base output directory.
    version:
        T1Prep version string (a leading ``v`` is stripped).
    use_amap:
        When ``True``, inserts ``"Amap"`` into the BIDS derivatives folder name.

    Returns
    -------
    outdir0 : Path
        Resolved output directory for this subject.
    use_subfolder : bool
        ``True`` when non-BIDS CAT12-style subdirectories (``mri/``, ``surf/``,
        ``report/``, ``label/``) should be created inside *outdir0*.
    bname : str
        Stem of the input filename (no extension).
    """
    # Absolute, but symlinks not resolved, as in bash: a DataLad/git-annex
    # input is a link into .git/annex/objects/<hash>, and resolving it put
    # the results there, named after the hash.
    p = Path(os.path.abspath(input_file))
    bname = p.name.removesuffix(".nii.gz").removesuffix(".nii")

    add_str = "Amap" if use_amap else ""
    version_clean = version.removeprefix("v")

    dname = p.parent
    if dname.name == "anat":
        # BIDS dataset – place output in derivatives/
        use_subfolder = False
        sess_folder0 = dname.parent
        if sess_folder0.name.startswith("ses-"):
            sess_folder = sess_folder0.name
            subj_dir = sess_folder0.parent
        else:
            sess_folder = ""
            subj_dir = dname.parent
        subj_base = subj_dir.name
        dataset_root = subj_dir.parent

        base_dir = Path(os.path.abspath(out_dir)) if out_dir else dataset_root
        deriv = f"T1Prep{add_str}-v{version_clean}"
        if sess_folder:
            outdir0 = base_dir / "derivatives" / deriv / subj_base / sess_folder / "anat"
        else:
            outdir0 = base_dir / "derivatives" / deriv / subj_base / "anat"
    else:
        # Non-BIDS – CAT12-style subfolders under outdir0
        use_subfolder = True
        outdir0 = Path(os.path.abspath(out_dir)) if out_dir else dname

    return outdir0, use_subfolder, bname


def _already_processed(outdir0, bname: str, pattern: str, bids: bool) -> bool:
    """Whether ``--no-overwrite PATTERN`` finds this subject's results.

    CAT12 names: ``<outdir0>/<PATTERN><bname>*`` (e.g. ``surf/lh.thickness.``);
    BIDS names: ``<outdir0>/<bname without _T1w>*<PATTERN>*`` (e.g.
    ``label-GM_probseg``).  Mirrors ``already_processed`` in
    ``scripts/T1Prep_utils.sh``; *bname* and *PATTERN* are taken literally.
    """
    if bids:
        name = glob.escape(bname.removesuffix("_T1w")) + "*" + glob.escape(pattern) + "*"
    else:
        name = glob.escape(pattern + bname) + "*"
    return bool(glob.glob(os.path.join(glob.escape(str(outdir0)), name)))


# ---------------------------------------------------------------------------
# Settings of a run
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Options:
    """How the images are processed: the arguments of :func:`run_t1prep` of the
    same name, with presets and defaults applied (:func:`_decide`)."""

    out_dir: Optional[str] = None
    long_data: Optional[str] = None
    initial_surf: str = ""
    no_overwrite: Optional[str] = None
    pre_fwhm: float = 2.0
    median_filter: int = 1
    vessel: float = 1.0
    seed: int = 0
    atlas: str = ""
    atlas_surf: str = ""
    bids: bool = False
    gz: bool = False
    no_surf: bool = False
    no_seg: bool = False
    skullstrip_only: bool = False
    skip_skullstrip: bool = False
    no_sphere_reg: bool = False
    pial_white: bool = True
    no_correct_folding: bool = False
    no_mwp: bool = False
    wp: bool = False
    rp: bool = False
    p: bool = False
    csf: bool = False
    hemisphere: bool = False
    lesions: bool = False
    amap: bool = False
    unified_seg: bool = False
    fmriprep: bool = False
    save_h5: bool = False
    debug: bool = False
    verbose: bool = True
    show_steps: bool = False
    retry: bool = False
    track: bool = True
    nn_backend: Optional[str] = None


def _decide(*, fast: bool, no_retry: bool, no_atlas: bool, no_atlas_surf: bool,
            **given) -> Options:
    """Apply presets and defaults to the arguments of :func:`run_t1prep`.

    A preset changes the defaults.  What was given (not ``None``) counts.
    """
    long_data = given["long_data"]
    if long_data is not None and not os.path.isfile(long_data):
        raise ValueError(f"long_data {long_data} is not a file.")
    if given["nn_backend"] and given["nn_backend"] not in backend_names():
        raise ValueError(f"nn_backend {given['nn_backend']!r}: expected one of "
                         f"{', '.join(backend_names())}")

    default = dict(no_sphere_reg=False, pial_white=True, no_mwp=False, hemisphere=False,
                   atlas=VOLUME_ATLASES, atlas_surf=SURFACE_ATLASES)
    if fast:
        default.update(no_sphere_reg=True, pial_white=False, no_mwp=True,
                       atlas="", atlas_surf="")
    # After fast: fMRIPrep needs the spherical registration
    if given["fmriprep"]:
        default.update(no_sphere_reg=False, no_mwp=True, atlas="")
        given.update(bids=True, csf=True, p=True)
    given.update({name: value for name, value in default.items() if given[name] is None})
    if given["bids"]:
        given["gz"] = True              # BIDS derivatives are compressed

    if given["skullstrip_only"]:
        given.update(no_seg=False, no_surf=True)
    if given["no_seg"] and given["no_surf"]:
        raise ValueError("no_surf and no_seg cannot be used together.")

    for name, off in (("atlas", no_atlas), ("atlas_surf", no_atlas_surf)):
        given[name] = "" if off else _as_atlas_str(given[name])
    for name in ("out_dir", "long_data", "initial_surf"):
        given[name] = str(given[name]) if given[name] else ""
    given["retry"] = given["retry"] and not no_retry
    return Options(**given)


class Folders(NamedTuple):
    """Where the results of an image go."""

    mri: str
    surf: str
    report: str
    label: str


def _folders(outdir0: Path, use_subfolder: bool, bids: bool) -> Folders:
    """The folders of CAT12, or one for everything with BIDS."""
    if bids or not use_subfolder:
        return Folders(*4 * [str(outdir0)])
    return Folders(*(str(outdir0 / name) for name in Folders._fields))


# ---------------------------------------------------------------------------
# The processes of the two stages
# ---------------------------------------------------------------------------

def _segment_cmd(image: str, name: str, folders: Folders, opts: Options,
                 end_count: int = 0) -> List[str]:
    """The command of the segmentation.

    Args:
        image: The volume to segment.
        name: What the outputs are called after: the input file, also where
            ``long_data`` stands for it.  The surfaces look for that name.
        folders: Where the outputs go.
        opts: The settings.
        end_count: Number of steps of the progress bar.
    """
    flags = {
        "--amap": opts.amap, "--unified-seg": opts.unified_seg,
        "--mwp": not opts.no_mwp, "--wp": opts.wp, "--rp": opts.rp, "--p": opts.p,
        "--csf": opts.csf, "--lesions": opts.lesions,
        # the label maps of the hemispheres, which the surfaces start from
        "--surf": not opts.no_surf or opts.hemisphere,
        "--gz": opts.gz, "--bids": opts.bids, "--save-fmriprep": opts.fmriprep,
        "--save-h5": opts.save_h5, "--verbose": opts.verbose, "--debug": opts.debug,
        "--skullstrip-only": opts.skullstrip_only,
        "--skip-skullstrip": opts.skip_skullstrip,
    }
    return [
        sys.executable, "-m", "t1prep.segment",
        *(flag for flag, on in flags.items() if on),
        "--seed", str(opts.seed), "--vessel", str(opts.vessel),
        "--input", image, "--name", name, "--atlas", opts.atlas,
        "--mri-dir", folders.mri, "--report-dir", folders.report,
        "--label-dir", folders.label, "--count", str(end_count),
    ]


def _surface_cmd(name: str, side: str, folders: Folders, log: str, opts: Options,
                 steps: Sequence[int] = (0, 0)) -> List[str]:
    """The command of the surfaces of one hemisphere.

    Args:
        name: Base name of the label map and the outputs.
        side: ``left`` or ``right``.
        folders: Where the label map is, and where the outputs go.
        log: Its steps and their run times are added to this file.
        opts: The settings.
        steps: Where the progress bar starts, and its number of steps.
    """
    from ._names import _resolve_names_tsv
    from .templates import folder

    values = {
        "--bname": name, "--side": side,
        "--mri-dir": folders.mri, "--surf-dir": folders.surf, "--report-log": log,
        "--estimate-spherereg": not opts.no_sphere_reg,
        "--save-pial-white": opts.pial_white,
        "--correct-folding": not opts.no_correct_folding,
        "--pre-fwhm": opts.pre_fwhm, "--median-filter": opts.median_filter,
        "--vessel": opts.vessel > 0, "--amap": opts.amap,
        "--fmriprep": opts.fmriprep, "--debug": opts.debug, "--verbose": opts.show_steps,
        "--nii-ext": "nii.gz" if opts.gz else "nii", "--bids-naming": opts.bids,
        "--names-tsv": _resolve_names_tsv(), "--atlas-surf": opts.atlas_surf,
        "--surf-templates-dir": folder("templates_surfaces_32k"),
        "--atlas-templates-dir": folder("atlases_surfaces_32k"),
        "--fslr-templates-dir": folder("templates_surfaces_fsLR") if opts.fmriprep else "",
        "--initial-surface": opts.initial_surf,
        "--quiet": not opts.verbose,
        "--progress-start-count": steps[0], "--progress-end-count": steps[1],
    }
    return [sys.executable, "-m", "t1prep.surface_estimation",
            *(str(int(word) if isinstance(word, bool) else word)
              for pair in values.items() for word in pair)]


def _environment(opts: Options) -> dict:
    """The environment of the two stages."""
    env = os.environ.copy()
    # the package this file belongs to, also where another one is installed
    paths = [str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH", "")]
    env["PYTHONPATH"] = os.pathsep.join(path for path in paths if path)
    if not opts.track:
        env[NO_TRACK_ENV] = "1"         # segment.py reports a crash unless this is set
    if opts.nn_backend:
        env[BACKEND_ENV] = opts.nn_backend
    return env


def _run_segmentation(cmd: List[str], log: str, opts: Options) -> bool:
    """Run the segmentation; whether it succeeded.

    One of several jobs (not ``verbose``) shares the console with the others,
    so what it prints goes to the log of the image as well.
    """
    if opts.verbose:
        return subprocess.call(cmd, env=_environment(opts)) == 0
    with open(log, "a", encoding="utf-8") as file, subprocess.Popen(
            cmd, env=_environment(opts), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace") as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            file.write(line)
    return process.returncode == 0


def _run_surfaces(name: str, folders: Folders, log: str, opts: Options,
                  steps: Sequence[int]) -> bool:
    """Make the surfaces of both hemispheres at once; whether both succeeded."""
    hemispheres = [subprocess.Popen(_surface_cmd(name, side, folders, log, opts, steps),
                                    env=_environment(opts)) for side in ("left", "right")]
    return not any([process.wait() for process in hemispheres])


# ---------------------------------------------------------------------------
# One image
# ---------------------------------------------------------------------------

def _device() -> str:
    """The device the networks run on, asked in a process of its own: this
    one waits for the others and needs no torch in memory."""
    ask = "from t1prep._device import resolve_device; print(resolve_device().type)"
    done = subprocess.run([sys.executable, "-c", ask], env=_environment(Options()),
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    return done.stdout.strip() or "cpu"


def _begin_log(log: str, opts: Options) -> None:
    """Start the log of an image.  A run for the surfaces alone goes on with
    that of the segmentation: ``--multi`` makes them in two phases."""
    from . import __version__

    with open(log, "a" if opts.no_seg else "w", encoding="utf-8") as file:
        print(f"T1Prep version {__version__}", time.strftime("%c"), platform.system(),
              sep="\n", file=file)
        if not opts.no_seg:
            print(f"Use {_device()} for the networks", file=file)


def _steps(opts: Options) -> tuple:
    """Number of steps of the progress bar: ``(segmentation, surfaces)``."""
    volume = 0
    if not opts.no_seg:
        # STEPS of _segmentation.py; the unified segmentation strips no skull,
        # and its deformation is part of it
        volume = 1 if opts.skullstrip_only else 5 if opts.unified_seg else 7
    surface = 0
    if not opts.no_surf:
        # BAR_LABELS of surface_estimation.py and the thickness; with fMRIPrep
        # the registration to fsLR
        surface = (4 if opts.no_sphere_reg else 6 + opts.fmriprep) + opts.pial_white
    return volume, surface


def _remove_hemi_volumes(mri_dir: str, name: str, opts: Options) -> None:
    """Remove the label maps of the hemispheres, which were only the input of
    the surfaces.  Not in surface_estimation: each hemisphere reads the map of
    the other one, and a second attempt needs both."""
    from .utils import get_filenames

    for side in ("left", "right"):
        names = get_filenames(opts.bids, name, side, "", "", "nii.gz" if opts.gz else "nii")
        Path(mri_dir, names["Hemi_volume"]).unlink(missing_ok=True)


def _process_single(image: str, opts: Options) -> bool:
    """Process one image; whether it succeeded."""
    from . import __version__
    from .report import merge_surface_measures
    from .utils import get_filenames, progress_bar

    outdir0, use_subfolder, name = _resolve_output_dirs(image, opts.out_dir, __version__, opts.amap)
    folders = _folders(outdir0, use_subfolder, opts.bids)
    for folder in folders:
        if folder != folders.surf or not opts.no_surf or opts.bids:
            os.makedirs(folder, exist_ok=True)
    log = os.path.join(folders.report,
                       get_filenames(opts.bids, name, "", "", "", "")["Log_file"])
    _begin_log(log, opts)
    began = time.monotonic()

    volume_steps, surface_steps = _steps(opts)
    total = volume_steps + surface_steps + 1
    # t1prep-gui follows each stage on its own: a header names it, and its
    # steps count from zero.  The step that has started is the one shown, so
    # each stage ends with one more
    stages = opts.verbose and bool(os.environ.get("T1PREP_WEBUI"))

    def attempt(stage: str, run, *args) -> bool:
        """Run a stage, and once more with ``retry``."""
        for again in (False, True)[:1 + opts.retry]:
            if again:
                with open(log, "a", encoding="utf-8") as file:
                    print(f"Retrying {stage.lower()} of {image}...", file=file)
                print(f"{stage} failed: retrying {image}...")
            if run(*args):
                return True
        if opts.verbose:
            progress_bar(1, 1, f"{stage} failed", failed=True)
        print(f"Error in {image}", flush=True)
        return False

    if not opts.no_seg:
        if stages:
            print("Volume Segmentation", flush=True)
        end = volume_steps + 1 if stages else total
        cmd = _segment_cmd(opts.long_data or image, name, folders, opts, end)
        with open(log, "a", encoding="utf-8") as file:
            print(shlex.join(cmd), file=file)
        if opts.show_steps:
            print(shlex.join(cmd), flush=True)
        if not attempt("Segmentation", _run_segmentation, cmd, log, opts):
            return False
        if stages:
            progress_bar(end, end, "Volume segmentation finished")

    if not opts.no_surf:
        if stages:
            print("Surface Estimation", flush=True)
            volume_steps, total = 0, surface_steps + 1
        surfaces_began = time.monotonic()
        if not attempt("Surface estimation", _run_surfaces, name, folders, log, opts,
                       (volume_steps, total)):
            return False
        merge_surface_measures(folders.report, name)
        if not (opts.hemisphere or opts.debug):
            _remove_hemi_volumes(folders.mri, name, opts)
        with open(log, "a", encoding="utf-8") as file:
            print(f"\nExecution time surface pipeline: {time.monotonic() - surfaces_began:.0f}s",
                  f"Finished after {format_duration(time.monotonic() - began)}", sep="\n", file=file)

    if opts.verbose:
        progress_bar(total, total, "")
        print(f"Finished after {format_duration(time.monotonic() - began)}", flush=True)
    return True


def _run(images: List[str], opts: Options) -> tuple:
    """Process the images one after another: ``(processed, failed)``."""
    from . import __version__

    # The templates and atlases of the surfaces, downloaded on the first run:
    # before the minutes of segmentation rather than after them
    if not opts.no_surf:
        from .templates import prepare_template_files

        try:
            prepare_template_files("templates_surfaces_32k", "atlases_surfaces_32k",
                                   *(["templates_surfaces_fsLR"] if opts.fmriprep else []))
        except RuntimeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return len(images), len(images)

    processed = failed = 0
    began = time.monotonic()
    for number, image in enumerate(images, 1):
        if not os.path.isfile(image):
            print(f"ERROR: {image} not found", file=sys.stderr)
            processed, failed = processed + 1, failed + 1
            continue
        # Asked when it is the turn of an image: another job may have finished it
        if opts.no_overwrite:
            outdir0, _, name = _resolve_output_dirs(image, opts.out_dir, __version__, opts.amap)
            if _already_processed(outdir0, name, opts.no_overwrite, opts.bids):
                print(f"Skip processing of {image}", flush=True)
                continue
        if opts.verbose:
            print("-" * 58)
            print((f"{number}/{len(images)} " if len(images) > 1 else "") + f"Processing {image}",
                  flush=True)
        processed += 1
        failed += not _process_single(image, opts)
    if opts.verbose and processed > 1:
        print(f"T1Prep finished after {format_duration(time.monotonic() - began)}")
    return processed, failed


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_t1prep(
    inputs: Union[str, Sequence[str]],
    *,
    out_dir: Optional[Union[str, os.PathLike]] = None,
    long_data: Optional[Union[str, os.PathLike]] = None,
    initial_surf: Optional[Union[str, os.PathLike]] = None,
    no_overwrite: Optional[str] = None,
    # numeric / tuning options
    pre_fwhm: float = 2.0,
    median_filter: int = 1,
    vessel: float = 1.0,
    seed: int = 0,
    # atlas options
    atlas: Optional[Union[str, Sequence[str]]] = None,
    atlas_surf: Optional[Union[str, Sequence[str]]] = None,
    no_atlas: bool = False,
    no_atlas_surf: bool = False,
    # output format
    gz: bool = False,
    bids: bool = False,
    # pipeline stages
    no_surf: bool = False,
    no_seg: bool = False,
    skullstrip_only: bool = False,
    skip_skullstrip: bool = False,
    no_sphere_reg: Optional[bool] = None,
    # surface options
    pial_white: Optional[bool] = None,
    no_correct_folding: bool = False,
    # tissue maps
    no_mwp: Optional[bool] = None,
    wp: bool = False,
    rp: bool = False,
    p: bool = False,
    csf: bool = False,
    hemisphere: Optional[bool] = None,
    # extra outputs
    lesions: bool = False,
    amap: bool = False,
    unified_seg: bool = False,
    fmriprep: bool = False,
    save_h5: bool = False,
    # fast mode
    fast: bool = False,
    # misc
    debug: bool = False,
    verbose: bool = True,
    show_steps: bool = False,
    retry: bool = False,
    no_retry: bool = False,
    track: bool = True,
    nn_backend: Optional[str] = None,
) -> int:
    """Run the T1Prep pipeline for one or more input files.

    This is a pure-Python implementation that runs ``t1prep.segment`` and
    ``t1prep.surface_estimation`` (both as child processes) for each input
    file sequentially.  For batch parallelisation use
    ``scripts/T1Prep --multi N`` or dispatch :func:`run_t1prep` calls
    from multiple threads / processes at the caller's level.

    Parameters
    ----------
    inputs:
        One path or a sequence of paths to ``.nii`` / ``.nii.gz`` files.
    out_dir:
        Base output directory.  When ``None`` the output is placed next to
        the input (non-BIDS) or inside a BIDS derivatives folder (BIDS).
    long_data:
        File processed in place of the input -- the longitudinally realigned
        copy of it -- while output folders and names are derived from
        *inputs*, which must then be a single file.
    initial_surf:
        Path to an initial surface (skips Marching Cubes, longitudinal use).
    no_overwrite:
        Skip a subject whose results exist already: with CAT12 names a file
        ``<PATTERN><bname>*`` in its output folder (e.g.
        ``"surf/lh.thickness."``), with BIDS names ``<bname>*<PATTERN>*``
        (e.g. ``"label-GM_probseg"``).
    pre_fwhm:
        Pre-smoothing FWHM (mm) applied before Marching Cubes (default 2).
    median_filter:
        Number of median-filter passes to reduce topology artefacts (default 1).
    vessel:
        Blood vessels labelled as brain tissue become CSF; 0: they stay (default 1).
    seed:
        Random seed for reproducibility (default 0).
    atlas:
        Volumetric atlas or list of atlases for ROI estimation.
        Default: ``"'neuromorphometrics', 'cobra'"``.
    atlas_surf:
        Surface atlas or list of surface atlases.
        Default: ``"'aparc_DK40.freesurfer','aparc_a2009s.freesurfer'"``.
    no_atlas:
        Skip the volumetric atlases (the ROI volumes); *atlas* is then
        ignored.  The surface atlases are not affected.
    no_atlas_surf:
        Skip the surface atlases; *atlas_surf* is then ignored.
    gz:
        Write compressed (``.nii.gz``) outputs.
    bids:
        Use BIDS derivatives naming conventions; the volumes are then
        compressed (``gz``), as with ``T1Prep --bids``.
    no_surf:
        Skip cortical surface and thickness estimation.
    no_seg:
        Skip tissue segmentation.
    skullstrip_only:
        Run skull-stripping only and stop.
    skip_skullstrip:
        Assume input is already skull-stripped.
    no_sphere_reg:
        Skip spherical surface registration.
    pial_white:
        Estimate pial and white matter surfaces (default ``True``, with
        *fast* ``False``).
    no_correct_folding:
        Disable folding-based thickness correction.
    no_mwp:
        Do not save modulated warped tissue maps.
    wp:
        Save warped (non-modulated) tissue maps.
    rp:
        Save affine-registered tissue maps.
    p:
        Save native-space tissue maps.
    csf:
        Save CSF tissue maps in addition to GM/WM.
    hemisphere:
        Save hemispheric (lh/rh) partitions of the label map.  Surface
        estimation creates them as its input and removes them afterwards
        unless this or *debug* is set.
    lesions:
        Save WMH lesion maps (``p4``): the WMH probability inside the
        detected lesions, 0 elsewhere.
    amap:
        Refine the segmentation with CAT12's AMAP, which starts from the
        DeepMRIPrep segmentation (or the unified one with *unified_seg*).
    unified_seg:
        Skull-strip, register and segment with CAT-Surface's unified
        segmentation (SPM's model with six-class shooting templates) instead
        of the DeepMRIPrep and deepbet networks and the affine registration.
    fmriprep:
        Save fMRIPrep-compatible outputs (deformation fields, dseg, etc.),
        registered with the setting for fMRIPrep: every scheduled
        Gauss-Newton iteration and half of CAT12's regularisation, more
        accurate for moving data and labels but not meant for VBM.
    fast:
        Fast mode: no spherical registration, pial and white surfaces,
        modulated warped maps and atlases, unless they are asked for.  This
        preset and *fmriprep* change the defaults only.
    debug:
        Retain the temporary files of the surface pipeline.
    verbose:
        Print progress messages (default ``True``).  Without them, what the
        segmentation prints goes to the log of the image as well.
    show_steps:
        Print every step of the surfaces and its run time.
    retry:
        Retry a failed processing step once before reporting it as an error
        (default ``False``).
    no_retry:
        Deprecated. Retry is off by default; passing ``True`` still forces it
        off and overrides ``retry``.
    track:
        Report a crash of the segmentation to the T1Prep developers, with
        its exception type and code location only (default ``True``).
        ``False`` switches it off, as does ``T1PREP_NO_TRACK=1`` or
        ``DO_NOT_TRACK=1`` in the environment.
    nn_backend:
        Framework that runs the networks: ``"torch"``, ``"tinygrad"``
        (experimental) or ``"onnx"`` (ONNX Runtime, CPU only).
        Default: ``T1PREP_NN_BACKEND``, else torch.

    Returns
    -------
    int
        Number of files that failed to process (0 = all succeeded).
    """
    images = [inputs] if isinstance(inputs, (str, os.PathLike)) else inputs
    images = [str(image) for image in images]
    if not images:
        raise ValueError("No input files provided.")
    if long_data is not None and len(images) > 1:
        raise ValueError(f"long_data stands for one input file, but {len(images)} were given.")
    opts = _decide(
        out_dir=out_dir, long_data=long_data, initial_surf=initial_surf,
        no_overwrite=no_overwrite, pre_fwhm=pre_fwhm, median_filter=median_filter,
        vessel=vessel, seed=seed, atlas=atlas, atlas_surf=atlas_surf, no_atlas=no_atlas,
        no_atlas_surf=no_atlas_surf, gz=gz, bids=bids, no_surf=no_surf, no_seg=no_seg,
        skullstrip_only=skullstrip_only, skip_skullstrip=skip_skullstrip,
        no_sphere_reg=no_sphere_reg, pial_white=pial_white,
        no_correct_folding=no_correct_folding, no_mwp=no_mwp, wp=wp, rp=rp, p=p, csf=csf,
        hemisphere=hemisphere, lesions=lesions, amap=amap, unified_seg=unified_seg,
        fmriprep=fmriprep, save_h5=save_h5, fast=fast, debug=debug, verbose=verbose,
        show_steps=show_steps, retry=retry, no_retry=no_retry, track=track,
        nn_backend=nn_backend,
    )
    return _run(images, opts)[1]


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _build_parser() -> ArgumentParser:
    p = ArgumentParser(
        prog="t1prep-run",
        description=(
            "The run of T1Prep without its bash script: one image after another,\n"
            "no defaults file and no --multi.\n\n"
            "Preprocesses T1-weighted MRI data: skull-stripping, segmentation,\n"
            "cortical surface reconstruction, and atlas labelling."
        ),
    )

    # positional
    p.add_argument("inputs", nargs="+", metavar="FILE",
                   help="Input NIfTI file(s) (.nii or .nii.gz)")

    # output options
    g = p.add_argument_group("Save options")
    g.add_argument("--out-dir", metavar="DIR",
                   help="Base output directory")
    g.add_argument("--bids", action="store_true",
                   help="Use BIDS derivatives naming conventions "
                        "(implies --gz)")
    g.add_argument("--gz", action="store_true",
                   help="Write compressed .nii.gz outputs")
    g.add_argument("--no-overwrite", metavar="PATTERN",
                   help="Skip a subject whose results exist: <PATTERN><name>* "
                        "with CAT12 names (e.g. surf/lh.thickness.), "
                        "<name>*<PATTERN>* with BIDS names")
    g.add_argument("--no-surf", action="store_true",
                   help="Skip cortical surface estimation")
    g.add_argument("--no-seg", action="store_true",
                   help="Skip tissue segmentation")
    # None: not given, so that --fast and --fmriprep may decide
    g.add_argument("--no-sphere-reg", action="store_true", default=None,
                   help="Skip spherical surface registration")
    g.add_argument("--no-mwp", action="store_true", default=None,
                   help="Do not save modulated warped tissue maps")
    g.add_argument("--wp", action="store_true",
                   help="Save warped (non-modulated) tissue maps")
    g.add_argument("--rp", action="store_true",
                   help="Save affine-registered tissue maps")
    g.add_argument("--p", action="store_true",
                   help="Save native-space tissue maps")
    g.add_argument("--csf", action="store_true",
                   help="Include CSF in the native-space and affine-registered tissue maps")
    g.add_argument("--hemi", "--hemisphere", dest="hemisphere",
                   action="store_true", default=None,
                   help="Save hemispheric (lh/rh) partitions of the label map "
                        "(removed after the surfaces otherwise)")
    g.add_argument("--lesions", action="store_true",
                   help="Save WMH lesion maps")
    g.add_argument("--save-h5", action="store_true",
                   help="Also save the T1w<->MNI deformations as ANTs/ITK "
                        "composite .h5 files next to the NIfTI y_ field.")
    g.add_argument("--fmriprep", action="store_true",
                   help="Save fMRIPrep-compatible outputs")
    g.add_argument("--fast", action="store_true",
                   help="Fast mode: skip sphere reg, pial/white, MWP and atlases, "
                        "unless they are asked for")

    # skull-strip (mutually exclusive)
    ss = p.add_mutually_exclusive_group()
    ss.add_argument("--skullstrip-only", action="store_true",
                    help="Run skull-stripping only and stop")
    ss.add_argument("--skip-skullstrip", "--no-skullstrip",
                    dest="skip_skullstrip", action="store_true",
                    help="Skip skull-stripping (input already skull-stripped)")

    # atlas
    g2 = p.add_argument_group("Atlas options")
    g2.add_argument("--atlas", metavar="LIST",
                    help="Comma-separated volumetric atlas list "
                         "(default: 'neuromorphometrics', 'cobra')")
    g2.add_argument("--atlas-surf", metavar="LIST",
                    help="Comma-separated surface atlas list (default: "
                         "'aparc_DK40.freesurfer','aparc_a2009s.freesurfer')")
    g2.add_argument("--no-atlas", action="store_true",
                    help="Skip the volumetric atlases (ROI volumes)")
    g2.add_argument("--no-atlas-surf", action="store_true",
                    help="Skip the surface atlases")

    # expert / tuning
    g3 = p.add_argument_group("Expert options")
    g3.add_argument("--pre-fwhm", type=float, default=2.0, metavar="MM",
                    help="Pre-smoothing FWHM before Marching Cubes (default 2)")
    g3.add_argument("--median-filter", type=int, default=1, metavar="N",
                    help="Median-filter passes (default 1)")
    g3.add_argument("--vessel", type=float, default=1.0,
                    help="Blood vessels labelled as brain tissue become CSF; 0: they stay (default 1)")
    # As T1Prep spells it
    g3.add_argument("--no-vessel", "--no-vessels", dest="vessel",
                    action="store_const", const=0.0,
                    help="Keep blood vessels labelled as brain tissue (--vessel 0)")
    # PBT is the only method left; 3 is kept so existing command lines keep
    # working
    g3.add_argument("--thickness-method", type=int, choices=(3,),
                    help=argparse.SUPPRESS)
    g3.add_argument("--no-correct-folding", action="store_true",
                    help="Disable folding-based thickness correction")
    g3.add_argument("--pial-white", dest="pial_white", action="store_true",
                    default=None,
                    help="Estimate pial and white matter surfaces (default)")
    g3.add_argument("--no-pial-white", dest="pial_white",
                    action="store_false",
                    help="Skip pial and white matter surface estimation")
    g3.add_argument("--amap", action="store_true",
                    help="Refine the DeepMRIPrep segmentation with CAT12's AMAP")
    g3.add_argument("--unified-seg", action="store_true",
                    help="Skull-strip, register and segment with CAT-Surface's "
                         "unified segmentation instead of the DeepMRIPrep "
                         "networks")
    g3.add_argument("--nn-backend", metavar="NAME", choices=backend_names(),
                    help="Framework that runs the networks: torch, tinygrad "
                         "(experimental) or onnx (CPU only); default: "
                         "T1PREP_NN_BACKEND, else torch")
    g3.add_argument("--seed", type=int, default=0,
                    help="Random seed for reproducibility (default 0)")
    g3.add_argument("--long-data", metavar="FILE",
                    help="Process FILE (the longitudinally realigned copy of "
                         "the input) instead of the input, keeping the output "
                         "folders and names of the input; one input only")
    g3.add_argument("--initial-surface", "--initial-surf", dest="initial_surf",
                    metavar="FILE", default="",
                    help="Initial surface file for longitudinal processing")
    g3.add_argument("--retry", action="store_true",
                    help="Retry a failed processing step once (default: off)")
    g3.add_argument("--no-retry", action="store_true",
                    help=argparse.SUPPRESS)
    g3.add_argument("--no-track", dest="track", action="store_false",
                    help="Do not report a crash to the T1Prep developers "
                         "(only its type and code location are sent)")
    g3.add_argument("--debug", action="store_true",
                    help="Retain the temporary files of the surface pipeline")
    g3.add_argument("--verbose", dest="show_steps", action="store_true",
                    help="Print every step of the surfaces and its run time")
    g3.add_argument("--quiet", dest="verbose", action="store_false",
                    help="Suppress progress messages")
    # scripts/T1Prep reports how many images it processed, t1prep-run does not
    g3.add_argument("--count-images", action="store_true", help=argparse.SUPPRESS)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point: ``python -m t1prep.t1prep`` or the ``t1prep-run`` console script."""
    parser = _build_parser()
    argv = sys.argv[1:] if argv is None else list(argv)
    # Called with nothing at all: the synopsis says what the pipeline takes,
    # '--help' then gives the full description
    parser.exit_without_arguments(argv)
    args = vars(parser.parse_args(argv))
    images, count_images = args.pop("inputs"), args.pop("count_images")
    del args["thickness_method"]
    if args["long_data"] is not None and len(images) > 1:
        parser.error(f"--long-data stands for one input file, but {len(images)} were given")
    try:
        opts = _decide(**args)
    except ValueError as exc:
        parser.error(str(exc))
    processed, failed = _run(images, opts)
    if count_images and opts.track:
        report_counts(processed - failed, failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["run_t1prep"]


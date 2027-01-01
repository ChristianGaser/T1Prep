"""
t1prep.surface_estimation — cortical surfaces and thickness of one hemisphere.

The surfaces themselves come from one call, ``cat_surf.cli.surf_estimate``
(CAT-Surface's ``CAT_SurfEstimate``): projection-based thickness, marching
cubes and reduction, deformation, pial and white surfaces, folding correction,
the spherical map and its registration, the surface atlases and the quality
measures.  This module resolves the file names, reports the steps to the log
and the progress bar, and adds what is T1Prep's own: the extra outputs of
``--fmriprep`` and the sidecar the report is completed from.

Invocation
----------
This module is normally driven from the T1Prep bash script::

    python -m t1prep.surface_estimation \
        --bname SUB \
        --side left \
        --mri-dir mri \
        --surf-dir surf \
        --estimate-spherereg 1 \
        --save-pial-white 1 \
        --pre-fwhm 1.0 \
        --median-filter 2 \
        --vessel 1 \
        --amap 0 \
        --correct-folding 0 \
        --debug 0 \
        --multi 1 \
        --nii-ext nii.gz \
        --names-tsv /path/to/Names.tsv \
        --bids-naming 0 \
        --report-log /path/to/report.log \
        --surf-templates-dir /path/to/templates_surfaces_32k \
        --atlas-templates-dir /path/to/atlases_surfaces_32k \
        --atlas-surf "aparc_DK40,aparc_a2009s" \
        --initial-surface "" \
        --progress-bar /path/to/progress_bar_multi.sh \
        --progress-count-file /path/to/.count \
        --progress-end-count 12

The bash side updates a count file in lock-step with the progress
bar; this module increments the same file, so the bar works across the
two hemisphere processes.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import sys
import tempfile
import time
from contextlib import contextmanager
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# cat_surf imports
# ---------------------------------------------------------------------------
import cat_surf
from cat_surf import cli as cs_cli

from . import fslr, templates
from .bids_derivatives import write_sidecar
from .report import HIGH_FACTOR

# ---------------------------------------------------------------------------
# Shared utilities (NameTable and ProgressBar live in utils to avoid duplication)
# ---------------------------------------------------------------------------
from .utils import NameTable, ProgressBar


# ===========================================================================
# Names.tsv / ProgressBar: imported from utils — see utils.py
# ===========================================================================

# ===========================================================================
# Logging / step timing (mirrors run_cmd_log in utils.sh)
# ===========================================================================

def _setup_logger(report_log: Optional[str], show_steps: bool = False,
                  prefix: str = "") -> logging.Logger:
    """Log to the report log, and warnings to the console.

    Args:
        report_log: The log of the subject; every step and its run time go
            there.
        show_steps: Print the steps on the console as well (``T1Prep
            --verbose``), not only warnings.
        prefix: Put in front of each console line; the two hemispheres run
            at the same time and print into the same terminal.
    """
    log = logging.getLogger("t1prep.surface_estimation")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    if report_log:
        from pathlib import Path as _Path
        _Path(report_log).parent.mkdir(parents=True, exist_ok=True)
        h = logging.FileHandler(report_log, mode="a", encoding="utf-8")
        h.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(h)
    # Mirror to stderr for live monitoring.
    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(logging.Formatter(
        (prefix.replace("%", "%%") if show_steps else "") + "%(message)s"))
    sh.setLevel(logging.INFO if show_steps else logging.WARNING)
    log.addHandler(sh)
    return log


@contextmanager
def _no_output(target: Optional[int] = None):
    """Redirect both C-level stdout (fd 1) and stderr (fd 2) to /dev/null,
    or to the file descriptor *target*.

    Used to silence C-extension console output (e.g. "Euler
    characteristics…") when not running in verbose/debug mode.  Both
    file descriptors are suppressed because some extensions write to
    stderr rather than stdout; either one advancing the terminal cursor
    would break the \\r-based progress-bar overwrite.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        devnull = (os.open(os.devnull, os.O_WRONLY) if target is None
                   else os.dup(target))
        saved1 = os.dup(1)
        saved2 = os.dup(2)
    except OSError:
        yield
        return
    os.dup2(devnull, 1)
    os.dup2(devnull, 2)
    os.close(devnull)
    try:
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved1, 1)
        os.dup2(saved2, 2)
        os.close(saved1)
        os.close(saved2)


@contextmanager
def _run_step(log: logging.Logger, description: str, verbose: bool = False):
    """Mimic ``run_cmd_log`` — log description + runtime.

    When *verbose* is False the C-level stdout and stderr are redirected
    to /dev/null so that internal C-extension messages do not appear on
    the console and disrupt the progress bar.
    """
    log.info(description)
    t0 = time.monotonic()
    ctx = contextlib.nullcontext() if verbose else _no_output()
    try:
        with ctx:
            yield
    except Exception:
        log.exception("FAILED: %s", description)
        raise
    finally:
        runtime = int(time.monotonic() - t0)
        log.info("Execution time: %ds", runtime)


# ===========================================================================
# Steps of the surface chain
# ===========================================================================

#: Text of the progress bar for the steps of ``cs_cli.surf_estimate`` that
#: advance it, by the name the library gives them; ``end_count`` in
#: ``scripts/T1Prep`` counts them.  The thickness estimation is not among them:
#: it is announced before the call, which starts with the barrier reference of
#: the other hemisphere.
BAR_LABELS = {
    "marching cubes": "Extract surface",
    "deformation": "Refine central surface",
    "thickness on the surface": "Map thickness values",
    "pial and white surfaces": "Estimate pial and white surface",
    "spherical map": "Spherical inflation",
    "spherical registration": "Spherical registration",
}


class _ChainSteps:
    """Report the steps of ``cs_cli.surf_estimate``: its ``step`` callback.

    Every step and its run time go to the log, and those in
    :data:`BAR_LABELS` to the progress bar.  Used as a context manager around
    the call.  Unless *verbose*, what the C library prints is kept away from
    the console, where it would disrupt the progress bar, and shown only if
    the call fails: its error messages are not part of the exception.
    """

    def __init__(self, log: logging.Logger, bar: ProgressBar,
                 initial_surface: str = "", verbose: bool = False):
        self.log = log
        self.bar = bar
        self.initial_surface = initial_surface
        self.verbose = verbose
        self._output = None
        self._muted = None

    def _mute(self) -> None:
        if not self.verbose:
            self._muted = _no_output(self._output.fileno())
            self._muted.__enter__()

    def _unmute(self) -> None:
        if self._muted is not None:
            muted, self._muted = self._muted, None
            muted.__exit__(None, None, None)

    def __enter__(self) -> "_ChainSteps":
        self._output = tempfile.TemporaryFile()
        self._mute()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._unmute()
        with self._output as output:
            if exc is not None and isinstance(exc, Exception):
                output.seek(0)
                printed = output.read().decode("utf-8", "replace").splitlines()
                self.log.error("\n".join([f"FAILED: {exc}", *printed[-20:]]))

    def __call__(self, name: str, seconds: Optional[float]) -> None:
        self._unmute()
        try:
            if seconds is None:
                if name == "deformation" and self.initial_surface:
                    # takes the place of marching cubes
                    self.log.info("Use %s as initial surface",
                                  self.initial_surface)
                    self.bar.step("Use initial surface")
                self.log.info("%s", name[:1].upper() + name[1:])
                if name in BAR_LABELS:
                    self.bar.step(BAR_LABELS[name])
            else:
                self.log.info("Execution time: %ds", int(seconds))
        finally:
            self._mute()


# ===========================================================================
# FreeSurfer-style curvature
# ===========================================================================

def write_curv(surface_file: str, output_file: str, fwhm: float = 5.0) -> None:
    """Write FreeSurfer's ``curv`` of *surface_file*: mean curvature in mm^-1,
    positive in sulci, smoothed with a heat kernel of *fwhm* mm.

    That is curvtype 4 -- (k1+k2)/2 in radians -- and *not* curvtype 0, which
    is the same measure averaged over 3 mm and expressed in degrees, so ~190x
    larger.  The raw values are clipped to their 0.5-99.5 percentiles before
    smoothing: the white surface has vertices shared by only three or four
    nearly degenerate triangles, whose curvature reaches thousands (2537 for
    sub-01) and is still -69 after the 5 mm kernel.
    """
    v, f = cat_surf.read_surface(surface_file)
    curv = cat_surf.surf_curvature(v, f, curvtype=4, invert_values=True)
    curv = np.clip(curv, *np.percentile(curv, (0.5, 99.5)))
    cat_surf.write_values(output_file, cat_surf.smooth_heatkernel(v, f, curv, fwhm))


# ===========================================================================
# The main port
# ===========================================================================

def surface_estimation(
    *,
    bname: str,
    side: str,
    mri_dir: str,
    surf_dir: str,
    estimate_spherereg: int = 1,
    save_pial_white: int = 1,
    pre_fwhm: float = 1.0,
    median_filter: int = 0,
    vessel: int = 1,
    amap: int = 0,
    correct_folding: int = 0,
    debug: int = 0,
    multi: int = -1,
    nii_ext: str = "nii.gz",
    names_tsv: str,
    bids_naming: int = 0,
    report_log: Optional[str] = None,
    surf_templates_dir: str,
    atlas_templates_dir: str,
    fslr_templates_dir: str = "",
    atlas_surf: str = "",
    initial_surface: str = "",
    fmriprep: int = 0,
    progress_bar_script: Optional[str] = None,
    progress_count_file: Optional[str] = None,
    progress_end_count: int = 0,
    progress_start_count: int = 0,
    shared_barrier_ref: int = 1,
    show_steps: int = 0,
) -> int:
    """Make the surfaces of one hemisphere from its label map.

    With *show_steps* every step and its run time are printed on the console
    as they are written to the report log (``T1Prep --verbose``); the output
    of the C library stays with *debug*.

    Returns 0 on success and 1 without a label map; a step that fails raises.
    """
    log = _setup_logger(report_log, show_steps=bool(show_steps),
                        prefix="lh: " if side == "left" else "rh: ")

    # If mri_dir == surf_dir, the bash code uses "." for both; we cd into
    # that directory.  Otherwise both are relative paths under base_dir.
    if os.path.realpath(mri_dir) == os.path.realpath(surf_dir):
        base_dir = mri_dir
        mri_rel = "."
        surf_rel = "."
    else:
        base_dir = os.path.dirname(mri_dir)
        mri_rel = "mri"
        surf_rel = "surf"
    # a relative path is meant from where T1Prep was called
    if initial_surface:
        initial_surface = os.path.abspath(initial_surface)
    cwd_prev = os.getcwd()
    os.chdir(base_dir or ".")
    try:
        return _run(
            log=log, report_log=report_log,
            bname=bname, side=side,
            mri=mri_rel, surf=surf_rel,
            estimate_spherereg=estimate_spherereg,
            save_pial_white=save_pial_white,
            pre_fwhm=pre_fwhm, median_filter=median_filter,
            vessel=vessel, amap=amap,
            correct_folding=correct_folding, debug=debug, multi=multi,
            nii_ext=nii_ext, names_tsv=names_tsv,
            bids_naming=bids_naming,
            surf_templates_dir=surf_templates_dir,
            atlas_templates_dir=atlas_templates_dir,
            fslr_templates_dir=fslr_templates_dir,
            atlas_surf=atlas_surf,
            initial_surface=initial_surface,
            fmriprep=fmriprep,
            shared_barrier_ref=shared_barrier_ref,
            bar=ProgressBar(progress_bar_script, progress_end_count,
                            progress_count_file,
                            show=(multi != -2 and side == "left"),
                            start_count=progress_start_count),
        )
    finally:
        try:
            os.chdir(cwd_prev)
        except OSError as exc:
            # The starting directory need not be reachable for the current
            # user — a container WORKDIR owned by another uid is entered by
            # the runtime while still privileged, so the process starts there
            # but cannot return to it.  Surface estimation is finished by this
            # point; failing here would discard a completed result.
            log.warning(
                "Could not restore working directory %s: %s", cwd_prev, exc
            )


def _initial_surface_of(path: str, fshemi: str, hemi: str) -> str:
    """The initial surface of a hemisphere, from the name of the left one.

    Args:
        path: The surface given (``lh.`` or ``hemi-L`` in its name), or ``""``.
        fshemi: ``lh`` or ``rh``.
        hemi: ``L`` or ``R``.
    """
    folder, name = os.path.split(path)
    if "lh" in name:
        name = name.replace("lh", fshemi)
    else:
        name = name.replace("-L", f"-{hemi}")
    return os.path.join(folder, name)


def _run(*, log, report_log, bname, side, mri, surf, estimate_spherereg,
         save_pial_white, pre_fwhm, median_filter,
         vessel, amap, correct_folding, debug, multi, nii_ext,
         names_tsv, bids_naming, surf_templates_dir, atlas_templates_dir,
         fslr_templates_dir,
         atlas_surf, initial_surface, fmriprep, shared_barrier_ref,
         bar) -> int:

    # Hemisphere coding
    fshemi = "lh" if side == "left" else "rh"
    hemi = ("L" if side == "left" else "R") if bids_naming else fshemi
    name_columns = 2 if bids_naming else 1   # 0-indexed: row[1] CAT12, row[2] BIDS
    if bids_naming:
        name_columns = 2  # column index 2 == BIDS
    else:
        name_columns = 1  # column index 1 == CAT12

    names = NameTable(names_tsv)

    def f(code: str) -> str:
        return names.substitute(code, name_columns,
                                bname=bname, hemi=hemi,
                                nii_ext=nii_ext)

    # Symbolic filename codes used by the bash function
    codes = ("PBT_shape Area_shape Sulc_shape Curv_shape GMT_shape Mask_label "
             "Hemi_volume mT1_volume PPM_volume GMT_volume Mid_surface "
             "Pial_surface WM_surface Sphere_surface Spherereg_surface "
             "SphereregFsLR_surface SphereregMSM_surface "
             "Inflated_surface Intensity_Mid Intensity_Pial "
             "Intensity_WM").split()
    paths = {code: f(code) for code in codes}

    p = lambda d, c: os.path.join(d, paths[c])
    hemi_vol = p(mri, "Hemi_volume")
    if not os.path.exists(hemi_vol):
        log.warning("No hemisphere volume for %s — skipping (%s)",
                    side, hemi_vol)
        return 1

    # Freesurfer templates
    Fsavg = os.path.join(surf_templates_dir, f"{fshemi}.central.freesurfer.gii")
    Fsavgsphere = os.path.join(surf_templates_dir,
                               f"{fshemi}.sphere.freesurfer.gii")
    Fsavgmask = os.path.join(surf_templates_dir, f"{fshemi}.mask")

    verbose = bool(debug)

    # ---- Initial-surface hemisphere adaptation ----------------------------
    init_surf = _initial_surface_of(initial_surface, fshemi, hemi)
    if init_surf and not os.path.isfile(init_surf):
        message = (f"Initial surface {init_surf} of the {side} hemisphere not found: "
                   "the surface is made without it.")
        log.info(message)
        print(f"WARNING: {message}", file=sys.stderr)
        init_surf = ""

    # =====================================================================
    # Surfaces, thickness, sphere and atlases (CAT_SurfEstimate)
    # =====================================================================
    # Both hemispheres are gated by the mean of their reference thickness in
    # the sulcal barrier of PBT.  They run as concurrent processes, so each
    # estimates the reference of the other one as well; the estimate is
    # deterministic, which makes both arrive at the same mean.
    contra_vol = None
    if shared_barrier_ref:
        other_hemi = (("R" if side == "left" else "L") if bids_naming
                      else ("rh" if fshemi == "lh" else "lh"))
        contra_vol = os.path.join(mri, names.substitute(
            "Hemi_volume", name_columns, bname=bname, hemi=other_hemi,
            nii_ext=nii_ext))
        if not os.path.exists(contra_vol):
            log.info("No contralateral hemisphere: its barrier reference is "
                     "not shared")
            contra_vol = None

    outputs = {
        "central_file": p(surf, "Mid_surface"),
        "thickness_file": p(surf, "GMT_shape"),
        "pbt_file": p(surf, "PBT_shape"),
        "area_file": p(surf, "Area_shape"),
    }
    if save_pial_white:
        outputs.update(pial_file=p(surf, "Pial_surface"),
                       white_file=p(surf, "WM_surface"))
    if estimate_spherereg:
        # The shipped annots are named lh./rh., so the template lookup uses
        # ``fshemi``; ``hemi`` is L/R under --bids and only belongs in the
        # output filename.
        atlas_names = [a.strip().strip("'")
                       for a in (atlas_surf or "").split(",") if a.strip()]
        outputs.update(
            sphere_file=p(surf, "Sphere_surface"),
            sphere_reg_file=p(surf, "Spherereg_surface"),
            template_files=(Fsavg, Fsavgsphere),
            annots=[(os.path.join(atlas_templates_dir,
                                  f"{fshemi}.{atl}.annot"),
                     os.path.join(surf, names.substitute(
                         "ATLAS_label", name_columns, bname=bname, hemi=hemi,
                         atlas=atl, nii_ext=nii_ext)))
                    for atl in atlas_names],
        )
    if debug:
        outputs.update(gmt_file=p(mri, "GMT_volume"),
                       ppm_file=p(mri, "PPM_volume"))

    bar.step("Calculate thickness")
    with _ChainSteps(log, bar, init_surf, verbose=verbose) as steps:
        info = cs_cli.surf_estimate(
            hemi_vol, **outputs,
            contra_file=contra_vol,
            initial_surf_file=init_surf or None,
            pre_fwhm=pre_fwhm,
            median_filter=median_filter,
            # sets the thickness correction of PBT, which compensates the
            # border shift of the segmentation that made the label map
            amap=bool(amap),
            vessel=bool(vessel),
            pial_white=bool(save_pial_white),
            correct_folding=bool(correct_folding),
            step=steps,
            verbose=verbose,
        )

    if info["barrier_reference_shared"] is not None:
        log.info("Barrier reference %.3f mm, shared with the other hemisphere "
                 "%.3f mm", info["barrier_reference"],
                 info["barrier_reference_shared"])
    elif contra_vol is not None:
        log.warning("No barrier reference from %s: this hemisphere is gated "
                    "by its own", contra_vol)
    # Every later step keeps the handles, and the sphere folds around each.
    if info["euler"] != 2:
        log.warning("Central surface is not genus 0: Euler characteristic "
                    "%d (%d handles)", info["euler"], (2 - info["euler"]) // 2)

    registered = bool(estimate_spherereg) and not info["sphere_failed"]
    if info["sphere_failed"]:
        # The inflation can fail on a valid genus-0 surface that is no longer
        # brain-shaped, with gaps from a failed segmentation: the "sphere"
        # is folded back onto itself.  Such a sphere cannot be registered, and
        # everything that maps through the registration is left out.
        bar.step("Spherical registration (skipped)")
        log.warning("Spherical inflation failed, no spherical registration "
                    "for this hemisphere: the sphere covers itself %.2f times "
                    "with %.1f%% of its triangles flipped",
                    info["sphere_map"]["degree"],
                    100.0 * info["sphere_map"]["folded"])
        # files of an earlier run would not belong to this surface
        for code in ("SphereregFsLR_surface", "SphereregMSM_surface",
                     "Mask_label"):
            if os.path.exists(p(surf, code)):
                os.remove(p(surf, code))
                info["removed"].append(p(surf, code))
    elif info["sphere_folds_kept"]:
        log.warning("The sphere keeps folds that could not be removed")
    for stale in info["removed"]:
        log.warning("Removed %s of an earlier run", stale)

    # =====================================================================
    # Debug intensity mapping
    # =====================================================================
    if debug and os.path.exists(p(mri, "mT1_volume")):
        with _run_step(log, "CAT_Vol2Surf debug intensity mapping", verbose=verbose):
            for surf_name, out_key in [
                ("Mid_surface", "Intensity_Mid"),
                ("Pial_surface", "Intensity_Pial"),
                ("WM_surface", "Intensity_WM"),
            ]:
                if out_key != "Intensity_Mid" and not save_pial_white:
                    continue
                v, fcs = cat_surf.read_surface(p(surf, surf_name))
                values, _ = cat_surf.vol2surf(
                    p(mri, "mT1_volume"), v, fcs,
                    grid_start=0.0, grid_end=0.0, grid_steps=1,
                    map_func="mean",
                )
                cat_surf.write_values(p(surf, out_key), values)

    # =====================================================================
    # fMRIPrep additions (CAT_SurfCurvature + extra Surf2Sphere + mask
    # resampling) — fully in-process via cs_cli.
    # =====================================================================
    if fmriprep:
        with _run_step(log, "CAT_SurfCurvature (curvtype=11)", verbose=verbose):
            # fMRIPrep's ``sulc`` mirrors FreeSurfer's ?h.sulc: average
            # convexity in mm, positive in sulci.  That is curvtype 11 as
            # is (CAT_SurfCurvature <surf> <out> 11 0 0 0); before cat-surf
            # 1.1.1 it did not measure depth at all.  Against FreeSurfer's
            # own sulc for sub-01 this gives Spearman 0.94 on the central
            # surface, and 0.99 on recon-all's midthickness.
            cs_cli.surf_curvature(
                surface_file=p(surf, "Mid_surface"),
                output_values_file=p(surf, "Sulc_shape"),
                curvtype=11,
                fwhm=0.0,
                use_abs_values=False,
                invert_values=False,
            )
        with _run_step(log, "CAT_SurfCurvature (curvtype=4, invert)", verbose=verbose):
            # fMRIPrep's ``curv`` mirrors FreeSurfer's ?h.curv, which is the
            # curvature of the white surface (see write_curv); without one
            # (--no-pial, --fast) the central surface stands in.  Against
            # FreeSurfer's own curv for sub-01 (cortex, vertices matched in T1w
            # space) the white surface gives Spearman 0.95/0.94 (lh/rh), the
            # central one 0.94/0.92, and FreeSurfer's sulcal tail (95th
            # percentile +0.20 vs +0.21/+0.22; central +0.33/+0.35).  The gyral
            # tail is heavier (5th percentile -0.51 vs -0.32), as it is with
            # FreeSurfer's own estimator on this white surface: its gyral
            # crowns are sharper.
            curv_surface = p(surf, "WM_surface")
            if not os.path.isfile(curv_surface):
                curv_surface = p(surf, "Mid_surface")
            write_curv(curv_surface, p(surf, "Curv_shape"))
        with _run_step(log, "CAT_Surf2Sphere stop_at=2", verbose=verbose):
            # Stopping the inflation short of a sphere is how the inflated
            # surface is made -- it is *not* a midthickness any more (every
            # vertex moves ~42 mm), so it must not be written back over
            # Mid_surface, which fMRIPrep and the fsLR registration below both
            # need.  ``Inflated_surface`` is the output fMRIPrep expects.
            cs_cli.surf2sphere(
                surface_file=p(surf, "Mid_surface"),
                output_file=p(surf, "Inflated_surface"),
                stop_at=2,
                verbose=verbose,
            )
        # The cortex mask is resampled through the registration, so a
        # hemisphere whose inflation failed has none.
        if registered:
            with _run_step(log, "CAT_SurfResample -label Fsavgmask",
                           verbose=verbose):
                # Fsavgmask is a per-vertex label file (not .annot) -- routed
                # through the values resampler with label_interpolation=True.
                cs_cli.surf_resample(
                    surface_file_or_None=Fsavg,
                    sphere_file_or_None=Fsavgsphere,
                    target_sphere_file=p(surf, "Spherereg_surface"),
                    output_surface_file_or_None="NULL",
                    input_values_file=Fsavgmask,
                    output_values_file=p(surf, "Mask_label"),
                    label=True,
                )
            write_sidecar(
                p(surf, "Mask_label"),
                Type="ROI",
                Sources=[os.path.abspath(p(surf, "Mid_surface"))],
            )

        # fsLR spheres.  fMRIPrep skips both its own fsLR registration and
        # MSMSulc when it finds these, so they have to carry the exact BIDS
        # entities -- see t1prep.fslr for what each one is.
        if estimate_spherereg and not registered:
            bar.step("fsLR registration (skipped)")
        if registered:
            fslr_dir = fslr_templates_dir or str(
                templates.folder("templates_surfaces_fsLR")
            )
            with _run_step(log, "fsLR project-unproject", verbose=verbose):
                fslr.write_reg_sphere(
                    sphere_reg_file=p(surf, "Spherereg_surface"),
                    out_file=p(surf, "SphereregFsLR_surface"),
                    fslr_templates_dir=fslr_dir,
                    fsaverage_sphere_file=Fsavgsphere,
                    fshemi=fshemi,
                )
            bar.step("fsLR registration")
            with _run_step(log, "CAT_SurfSphericalDemon -> fsLR", verbose=verbose):
                fslr.write_msm_sphere(
                    mid_surface_file=p(surf, "Mid_surface"),
                    reg_sphere_file=p(surf, "SphereregFsLR_surface"),
                    out_file=p(surf, "SphereregMSM_surface"),
                    fslr_templates_dir=fslr_dir,
                    fshemi=fshemi,
                    sphere_file=p(surf, "Sphere_surface"),
                    verbose=verbose,
                )

    # =====================================================================
    # Surface QA: glued sulci and the shape of the thickness distribution
    # =====================================================================
    # Measured on the surface and thickness as shipped.  Written to a
    # per-hemisphere sidecar rather than straight into the report: the two
    # hemispheres run as concurrent subprocesses, and both resolve the same
    # ``Report_file`` (see t1prep.report.merge_surface_measures).  QA must
    # never fail the run.
    qa_record = {
        "hemi": fshemi,
        "report_file": f("Report_file"),
        "barrier_reference": info["barrier_reference"],
        "barrier_reference_shared": info["barrier_reference_shared"],
    }
    if info["sphere_failed"]:
        qa_record["sphere_map_degree"] = info["sphere_map"]["degree"]
        qa_record["sphere_map_folded"] = info["sphere_map"]["folded"]
    glued = info["glued_sulci"]
    if glued is not None:
        for key in ("glued_vertices", "glued_fraction", "n_vertices", "area"):
            qa_record[key] = glued[key]
        log.info("Glued sulci: %d of %d vertices (%.3f%%)",
                 glued["glued_vertices"], glued["n_vertices"],
                 100.0 * glued["glued_fraction"])
    shape = info["thickness_shape"]
    if shape is not None:
        for key in ("median", "upper_skewness", "high_fraction"):
            qa_record[f"thickness_{key}"] = shape[key]
        if shape["upper_skewness"] is not None:
            log.info("Thickness: median %.3f mm, upper skewness %.3f, "
                     "%.2f%% above %.1fx median",
                     shape["median"], shape["upper_skewness"],
                     100.0 * shape["high_fraction"], HIGH_FACTOR)
    try:
        report_dir = os.path.dirname(report_log) if report_log else surf
        os.makedirs(report_dir, exist_ok=True)
        sidecar = os.path.join(report_dir, f"{bname}_glued-{fshemi}.json")
        with open(sidecar, "w") as fh:
            json.dump(qa_record, fh, indent=2)
    except OSError as exc:
        log.warning("Surface QA sidecar not written: %s", exc)

    return 0


# ===========================================================================
# CLI entry
# ===========================================================================

def _parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--bname", required=True)
    ap.add_argument("--side", required=True, choices=("left", "right"))
    ap.add_argument("--mri-dir", required=True)
    ap.add_argument("--surf-dir", required=True)
    ap.add_argument("--estimate-spherereg", type=int, default=1)
    ap.add_argument("--save-pial-white", type=int, default=1)
    ap.add_argument("--pre-fwhm", type=float, default=1.0)
    ap.add_argument("--median-filter", type=int, default=2)
    ap.add_argument("--vessel", type=int, default=1)
    ap.add_argument("--amap", type=int, default=0)
    ap.add_argument("--correct-folding", type=int, default=0)
    ap.add_argument("--debug", type=int, default=0)
    ap.add_argument("--multi", type=int, default=-1)
    ap.add_argument("--nii-ext", default="nii.gz")
    ap.add_argument("--names-tsv", required=True)
    ap.add_argument("--bids-naming", type=int, default=0)
    ap.add_argument("--report-log", default=None)
    ap.add_argument("--surf-templates-dir", required=True)
    ap.add_argument("--atlas-templates-dir", required=True)
    ap.add_argument("--fslr-templates-dir", default="")
    ap.add_argument("--atlas-surf", default="")
    ap.add_argument("--initial-surface", default="")
    ap.add_argument("--fmriprep", type=int, default=0)
    ap.add_argument("--progress-bar", default=None,
                    dest="progress_bar_script")
    ap.add_argument("--progress-count-file", default=None)
    ap.add_argument("--progress-end-count", type=int, default=0)
    ap.add_argument("--progress-start-count", type=int, default=0)
    ap.add_argument("--verbose", dest="show_steps", type=int, default=0,
                    help="1: print every step and its run time on the "
                         "console as well (T1Prep --verbose)")
    ap.add_argument("--shared-barrier-ref", type=int, default=1,
                    help="Gate the sulcal barrier of both hemispheres with "
                         "their mean reference thickness (default 1)")
    # PBT is the only method left; 3 is kept for callers that still pass it
    ap.add_argument("--thickness-method", type=int, choices=(3,),
                    help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    del args.thickness_method
    return args


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    return surface_estimation(**vars(args))


if __name__ == "__main__":
    # Quiet logs for the pipeline step; never at import, where the filter
    # would silence the warnings of the whole host process
    import warnings

    warnings.filterwarnings("ignore")
    sys.exit(main())

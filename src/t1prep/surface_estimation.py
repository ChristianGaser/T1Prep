"""
t1prep.surface_estimation — cortical surfaces and thickness of one hemisphere.

The surfaces themselves come from one call, ``cat_surf.cli.surf_estimate``
(CAT-Surface's ``CAT_SurfEstimate``): projection-based thickness, marching
cubes and reduction, deformation, pial and white surfaces, folding correction,
the spherical map and its registration, the surface atlases and the quality
measures.  This module resolves the file names, reports the steps to the log
and the progress bar, and adds what is T1Prep's own: the extra outputs of
``--fmriprep`` and the sidecar the report is completed from.

``t1prep.t1prep`` runs it once for each hemisphere, both at the same time::

    python -m t1prep.surface_estimation --bname SUB --side left \
        --mri-dir mri --surf-dir surf --names-tsv Names.tsv \
        --surf-templates-dir templates_surfaces_32k \
        --atlas-templates-dir atlases_surfaces_32k [options]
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

import cat_surf
from cat_surf import cli as cs_cli

from . import fslr, templates
from .bids_derivatives import write_sidecar
from .report import HIGH_FACTOR
from .utils import BIDS_COLUMN, NameTable, ProgressBar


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


def _write_intensities(path, pial_white: bool) -> None:
    """Map the normalised T1w onto the surfaces (``--debug``)."""
    surfaces = {"Mid_surface": "Intensity_Mid"}
    if pial_white:
        surfaces.update(Pial_surface="Intensity_Pial", WM_surface="Intensity_WM")
    for surface, output in surfaces.items():
        v, f = cat_surf.read_surface(path(surface))
        values, _ = cat_surf.vol2surf(
            path("mT1_volume"), v, f,
            grid_start=0.0, grid_end=0.0, grid_steps=1,
            map_func="mean",
        )
        cat_surf.write_values(path(output), values)


# ===========================================================================
# What --fmriprep adds
# ===========================================================================

def _write_fmriprep_shapes(log: logging.Logger, path, verbose: bool) -> None:
    """Write ``sulc``, ``curv`` and the inflated surface as fMRIPrep has them."""
    with _run_step(log, "CAT_SurfCurvature (curvtype=11)", verbose=verbose):
        # fMRIPrep's ``sulc`` mirrors FreeSurfer's ?h.sulc: average
        # convexity in mm, positive in sulci.  That is curvtype 11 as
        # is (CAT_SurfCurvature <surf> <out> 11 0 0 0); before cat-surf
        # 1.1.1 it did not measure depth at all.  Against FreeSurfer's
        # own sulc for sub-01 this gives Spearman 0.94 on the central
        # surface, and 0.99 on recon-all's midthickness.
        cs_cli.surf_curvature(
            surface_file=path("Mid_surface"),
            output_values_file=path("Sulc_shape"),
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
        curv_surface = path("WM_surface")
        if not os.path.isfile(curv_surface):
            curv_surface = path("Mid_surface")
        write_curv(curv_surface, path("Curv_shape"))
    with _run_step(log, "CAT_Surf2Sphere stop_at=2", verbose=verbose):
        # Stopping the inflation short of a sphere is how the inflated
        # surface is made -- it is *not* a midthickness any more (every
        # vertex moves ~42 mm), so it must not be written back over
        # Mid_surface, which fMRIPrep and the fsLR registration below both
        # need.  ``Inflated_surface`` is the output fMRIPrep expects.
        cs_cli.surf2sphere(
            surface_file=path("Mid_surface"),
            output_file=path("Inflated_surface"),
            stop_at=2,
            verbose=verbose,
        )


def _write_through_registration(
    log: logging.Logger, bar: ProgressBar, path, template, fslr_dir: str,
    fshemi: str, verbose: bool,
) -> None:
    """Write the cortex mask and the fsLR spheres of a registered hemisphere.

    Args:
        log, bar: Where the steps are reported.
        path: Gives the file of a code of the name table.
        template: Gives the file of a template of this hemisphere.
        fslr_dir: Folder of the fsLR templates; empty: T1Prep's own.
        fshemi: ``"lh"`` or ``"rh"``.
        verbose: Show the output of the C library.
    """
    with _run_step(log, "CAT_SurfResample -label Fsavgmask", verbose=verbose):
        # The mask is a per-vertex label file (not .annot) -- routed
        # through the values resampler with label_interpolation=True.
        cs_cli.surf_resample(
            surface_file_or_None=template("central.freesurfer.gii"),
            sphere_file_or_None=template("sphere.freesurfer.gii"),
            target_sphere_file=path("Spherereg_surface"),
            output_surface_file_or_None="NULL",
            input_values_file=template("mask"),
            output_values_file=path("Mask_label"),
            label=True,
        )
    write_sidecar(
        path("Mask_label"),
        Type="ROI",
        Sources=[os.path.abspath(path("Mid_surface"))],
    )

    # fsLR spheres.  fMRIPrep skips both its own fsLR registration and
    # MSMSulc when it finds these, so they have to carry the exact BIDS
    # entities -- see t1prep.fslr for what each one is.
    fslr_dir = fslr_dir or str(templates.folder("templates_surfaces_fsLR"))
    with _run_step(log, "fsLR project-unproject", verbose=verbose):
        fslr.write_reg_sphere(
            sphere_reg_file=path("Spherereg_surface"),
            out_file=path("SphereregFsLR_surface"),
            fslr_templates_dir=fslr_dir,
            fsaverage_sphere_file=template("sphere.freesurfer.gii"),
            fshemi=fshemi,
        )
    bar.step("fsLR registration")
    with _run_step(log, "CAT_SurfSphericalDemon -> fsLR", verbose=verbose):
        fslr.write_msm_sphere(
            mid_surface_file=path("Mid_surface"),
            reg_sphere_file=path("SphereregFsLR_surface"),
            out_file=path("SphereregMSM_surface"),
            fslr_templates_dir=fslr_dir,
            fshemi=fshemi,
            sphere_file=path("Sphere_surface"),
            verbose=verbose,
        )


# ===========================================================================
# Surface QA: glued sulci and the shape of the thickness distribution
# ===========================================================================

def _write_qa(log: logging.Logger, info: dict, fshemi: str, report_file: str,
              sidecar: str) -> None:
    """Write the quality measures of a hemisphere to the file *sidecar*.

    Not straight into the report *report_file*: the two hemispheres run at the
    same time and share it (:func:`t1prep.report.merge_surface_measures`).  A
    file that cannot be written is a warning, not a failed run.
    """
    record = {
        "hemi": fshemi,
        "report_file": report_file,
        "barrier_reference": info["barrier_reference"],
        "barrier_reference_shared": info["barrier_reference_shared"],
    }
    if info["sphere_failed"]:
        record["sphere_map_degree"] = info["sphere_map"]["degree"]
        record["sphere_map_folded"] = info["sphere_map"]["folded"]
    glued = info["glued_sulci"]
    if glued is not None:
        for key in ("glued_vertices", "glued_fraction", "n_vertices", "area"):
            record[key] = glued[key]
        log.info("Glued sulci: %d of %d vertices (%.3f%%)",
                 glued["glued_vertices"], glued["n_vertices"],
                 100.0 * glued["glued_fraction"])
    shape = info["thickness_shape"]
    if shape is not None:
        for key in ("median", "upper_skewness", "high_fraction"):
            record[f"thickness_{key}"] = shape[key]
        if shape["upper_skewness"] is not None:
            log.info("Thickness: median %.3f mm, upper skewness %.3f, "
                     "%.2f%% above %.1fx median",
                     shape["median"], shape["upper_skewness"],
                     100.0 * shape["high_fraction"], HIGH_FACTOR)
    try:
        with open(sidecar, "w") as fh:
            json.dump(record, fh, indent=2)
    except OSError as exc:
        log.warning("Surface QA sidecar not written: %s", exc)


# ===========================================================================
# The surfaces of one hemisphere
# ===========================================================================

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


@contextmanager
def _working_in(folder: str, log: logging.Logger):
    """Work in *folder*, and return to the folder before.

    libCAT writes the name a surface is saved under into the file.  With names
    relative to the output folder it holds none of the folders above it.
    """
    previous = os.getcwd()
    os.chdir(folder or ".")
    try:
        yield
    finally:
        try:
            os.chdir(previous)
        except OSError as exc:
            # The starting directory need not be reachable for the current
            # user — a container WORKDIR owned by another uid is entered by
            # the runtime while still privileged, so the process starts there
            # but cannot return to it.  Surface estimation is finished by this
            # point; failing here would discard a completed result.
            log.warning(
                "Could not restore working directory %s: %s", previous, exc
            )


def surface_estimation(
    *,
    bname: str,
    side: str,
    mri_dir: str,
    surf_dir: str,
    estimate_spherereg: int = 1,
    save_pial_white: int = 1,
    pre_fwhm: float = 2.0,
    median_filter: int = 1,
    vessel: int = 1,
    amap: int = 0,
    correct_folding: int = 1,
    debug: int = 0,
    quiet: int = 0,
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
    progress_end_count: int = 0,
    progress_start_count: int = 0,
    show_steps: int = 0,
) -> int:
    """Make the surfaces of one hemisphere from its label map.

    With *show_steps* every step and its run time are printed on the console
    as they are written to the report log (``T1Prep --verbose``); the output
    of the C library stays with *debug*.

    Returns 0 on success and 1 without a label map; a step that fails raises.
    """
    # The templates are named lh/rh, the outputs of --bids L/R
    fshemi, other = ("lh", "rh") if side == "left" else ("rh", "lh")
    bids_hemi = {"lh": "L", "rh": "R"}
    verbose = bool(debug)
    log = _setup_logger(report_log, show_steps=bool(show_steps), prefix=f"{fshemi}: ")
    # both hemispheres take the same steps at the same time
    bar = ProgressBar(progress_end_count, progress_start_count,
                      show=side == "left" and not quiet)
    names = NameTable(names_tsv)
    report_dir = os.path.abspath(os.path.dirname(report_log) if report_log else surf_dir)
    if initial_surface:
        initial_surface = os.path.abspath(initial_surface)
    if os.path.realpath(mri_dir) == os.path.realpath(surf_dir):
        base_dir, mri, surf = mri_dir, ".", "."
    else:
        base_dir, mri, surf = os.path.dirname(mri_dir), "mri", "surf"

    def path(code: str, hemisphere: str = fshemi, atlas: str = "") -> str:
        """The file of a *code* of the name table, from *base_dir*."""
        return os.path.join(
            mri if code.endswith("_volume") else surf,
            names.substitute(code, BIDS_COLUMN if bids_naming else 1, bname=bname,
                             hemi=bids_hemi[hemisphere] if bids_naming else hemisphere,
                             atlas=atlas, nii_ext=nii_ext))

    def template(name: str) -> str:
        """The file of a surface template of this hemisphere."""
        return os.path.join(surf_templates_dir, f"{fshemi}.{name}")

    with _working_in(base_dir, log):
        hemi_vol = path("Hemi_volume")
        if not os.path.exists(hemi_vol):
            log.warning("No hemisphere volume for %s — skipping (%s)",
                        side, hemi_vol)
            return 1

        init_surf = _initial_surface_of(initial_surface, fshemi, bids_hemi[fshemi])
        if init_surf and not os.path.isfile(init_surf):
            message = (f"Initial surface {init_surf} of the {side} hemisphere not found: "
                       "the surface is made without it.")
            log.info(message)
            print(f"WARNING: {message}", file=sys.stderr)
            init_surf = ""

        # Both hemispheres are gated by the mean of their reference thickness in
        # the sulcal barrier of PBT.  They run as concurrent processes, so each
        # estimates the reference of the other one as well; the estimate is
        # deterministic, which makes both arrive at the same mean.
        contra_vol = path("Hemi_volume", other)
        if not os.path.exists(contra_vol):
            log.info("No contralateral hemisphere: its barrier reference is "
                     "not shared")
            contra_vol = None

        outputs = {
            "central_file": path("Mid_surface"),
            "thickness_file": path("GMT_shape"),
            "pbt_file": path("PBT_shape"),
            "area_file": path("Area_shape"),
        }
        if save_pial_white:
            outputs.update(pial_file=path("Pial_surface"),
                           white_file=path("WM_surface"))
        if estimate_spherereg:
            atlas_names = [a.strip().strip("'")
                           for a in (atlas_surf or "").split(",") if a.strip()]
            outputs.update(
                sphere_file=path("Sphere_surface"),
                sphere_reg_file=path("Spherereg_surface"),
                template_files=(template("central.freesurfer.gii"),
                                template("sphere.freesurfer.gii")),
                annots=[(os.path.join(atlas_templates_dir, f"{fshemi}.{atlas}.annot"),
                         path("ATLAS_label", atlas=atlas))
                        for atlas in atlas_names],
            )
        if debug:
            outputs.update(gmt_file=path("GMT_volume"),
                           ppm_file=path("PPM_volume"))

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
                if os.path.exists(path(code)):
                    os.remove(path(code))
                    info["removed"].append(path(code))
        elif info["sphere_folds_kept"]:
            log.warning("The sphere keeps folds that could not be removed")
        for stale in info["removed"]:
            log.warning("Removed %s of an earlier run", stale)

        if debug and os.path.exists(path("mT1_volume")):
            with _run_step(log, "CAT_Vol2Surf debug intensity mapping", verbose=verbose):
                _write_intensities(path, bool(save_pial_white))

        if fmriprep:
            _write_fmriprep_shapes(log, path, verbose)
            if estimate_spherereg and info["sphere_failed"]:
                bar.step("fsLR registration (skipped)")
            elif estimate_spherereg:
                _write_through_registration(
                    log, bar, path, template, fslr_templates_dir, fshemi, verbose)

        _write_qa(log, info, fshemi, os.path.basename(path("Report_file")),
                  os.path.join(report_dir, f"{bname}_glued-{fshemi}.json"))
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
    ap.add_argument("--pre-fwhm", type=float, default=2.0)
    ap.add_argument("--median-filter", type=int, default=1)
    ap.add_argument("--vessel", type=int, default=1)
    ap.add_argument("--amap", type=int, default=0)
    ap.add_argument("--correct-folding", type=int, default=1)
    ap.add_argument("--debug", type=int, default=0)
    ap.add_argument("--quiet", type=int, default=0, help="1: no progress bar")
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
    ap.add_argument("--progress-end-count", type=int, default=0)
    ap.add_argument("--progress-start-count", type=int, default=0)
    ap.add_argument("--verbose", dest="show_steps", type=int, default=0,
                    help="1: print every step and its run time on the "
                         "console as well (T1Prep --verbose)")
    return ap.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    return surface_estimation(**vars(args))


if __name__ == "__main__":
    # Quiet logs for the pipeline step; never at import, where the filter
    # would silence the warnings of the whole host process
    import warnings

    warnings.filterwarnings("ignore")
    sys.exit(main())

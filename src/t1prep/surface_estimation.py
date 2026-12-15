"""
t1prep.surface_estimation — Python port of the bash surface_estimation()
function from scripts/T1Prep, using the cat_surf in-process wrappers
instead of the CAT_* command-line binaries.

The function mirrors the bash original step-for-step.  Each former
``cmd="CAT_Foo …"; run_cmd_log "$cmd"`` block becomes a call to the
matching :mod:`cs_cli` shim, wrapped in :func:`_run_step` for
logging and timing parity with the bash side.

Invocation
----------
This module is normally driven from the T1Prep bash script::

    python -m t1prep.surface_estimation \
        --bname SUB \
        --side left \
        --mri-dir mri \
        --surf-dir surf \
        --estimate-spherereg 1 \
        --thickness-method 3 \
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
bar; the Python port increments the same file so the multi-process
bar across hemispheres still works without code changes in T1Prep.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import shutil
import sys
import time
from contextlib import contextmanager
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# cat_surf imports
# ---------------------------------------------------------------------------
import cat_surf
from cat_surf import cli as cs_cli

from . import fslr
from .bids_derivatives import write_sidecar

# ---------------------------------------------------------------------------
# Shared utilities (NameTable and ProgressBar live in utils to avoid duplication)
# ---------------------------------------------------------------------------
from .utils import NameTable, ProgressBar
from .glued_sulci import glued_sulci
from .thickness_qa import HIGH_FACTOR, thickness_shape
from .vessels import suppress_vessels_for_surface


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
def _no_output():
    """Redirect both C-level stdout (fd 1) and stderr (fd 2) to /dev/null.

    Used to silence C-extension console output (e.g. "Euler
    characteristics…") when not running in verbose/debug mode.  Both
    file descriptors are suppressed because some extensions write to
    stderr rather than stdout; either one advancing the terminal cursor
    would break the \\r-based progress-bar overwrite.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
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
# PBT input and the shared sulcal-barrier reference
# ===========================================================================

def _fix_self_intersect(vertices, faces, reference=None, verbose=False):
    """Repair self-intersections, retreating stubborn defects to *reference*.

    Local smoothing cannot separate two sheets that a deformation drove
    through each other -- the two sides of a thin gyral blade -- so those
    defects move part of the way back to the surface the deformation started
    from.  Falls back to the plain repair with a cat-surf that has no
    ``reference``.
    """
    if reference is None:
        return cat_surf.fix_self_intersect(vertices, faces, verbose=verbose)
    try:
        return cat_surf.fix_self_intersect(vertices, faces, verbose=verbose,
                                           reference=reference)
    except TypeError:
        return cat_surf.fix_self_intersect(vertices, faces, verbose=verbose)


def _inflate_to_sphere(vertices, faces, log, verbose=False):
    """Relaxed spherical map of the central surface, or None if there is none.

    The inflation of cat-surf can fail on a valid genus-0 surface: it folds the
    surface back onto itself, so the "sphere" covers a cap twice in opposite
    directions and about half of its triangles are flipped (seen on a
    lesion-masked, a motion-corrupted and an MP2RAGE scan).  From cat-surf
    1.2.4 on, ``surf_to_sphere`` checks the map and then makes the sphere
    again by flowing the surface to a sphere, which handles a brain with a
    large lesion cavity.  Only if that fails too -- seen on surfaces that are
    no longer brain-shaped, with gaps from a failed segmentation -- does it
    raise ``SphereMapError``, a ``RuntimeError``; such a sphere cannot be
    registered, and both methods are deterministic, so it is not retried.
    Older versions write the sphere, and the registration then runs on NaN.

    Any other ``RuntimeError`` is the fold removal of cat-surf <= 1.1.6, which
    aborts on the first patch around a handle (see the genus-0 check)
    instead of leaving its folds.  Folds are what the registration unfolds
    anyway, so the sphere keeps them rather than the hemisphere being lost.

    Returns:
        ``(sphere, failure)``: ``sphere`` is ``(vertices, faces)`` or None;
        ``failure`` is None, or a dict with the map degree and the share of
        flipped triangles of the failed sphere.
    """
    map_error = getattr(cat_surf, "SphereMapError", None)

    def failed(exc):
        log.warning("Spherical inflation failed, no spherical registration "
                    "for this hemisphere: %s", exc)
        return None, {"degree": getattr(exc, "degree", None),
                      "folded": getattr(exc, "folded", None)}

    try:
        return cat_surf.surf_to_sphere(vertices, faces, stop_at=6, relax=True,
                                       verbose=verbose), None
    except RuntimeError as exc:
        if map_error is not None and isinstance(exc, map_error):
            return failed(exc)
        log.warning("%s: the sphere keeps its folds", exc)
    try:
        return cat_surf.surf_to_sphere(vertices, faces, stop_at=6, relax=True,
                                       remove_folds=False,
                                       verbose=verbose), None
    except RuntimeError as exc:
        if map_error is not None and isinstance(exc, map_error):
            return failed(exc)
        raise


def _euler_characteristic(vertices, faces) -> int:
    """Euler characteristic of a closed triangle mesh: 2 for genus 0.

    Every edge of a closed mesh borders two triangles (E = 3F/2), so
    V - E + F = V - F/2, and every handle lowers it by 2.
    """
    return len(vertices) - len(faces) // 2


def _pbt_input(hemi_vol: str, vessel: int):
    """Load a hemisphere label map the way PBT receives it.

    Returns ``(img, vol, zooms)``.  With ``vessel`` the two vessel nets are
    applied in the order CAT12 uses: the connectivity test removes bright
    islands the region growing cannot reach; the divergence test then catches
    the tubular residue that is still attached to the cortex, which is what
    breaks PBT.
    """
    import nibabel as nib
    img = nib.load(hemi_vol)
    vol = img.get_fdata().astype(np.float32)
    zooms = img.header.get_zooms()[:3]
    if vessel:
        vol = cat_surf.vol_blood_vessel_correction(vol, voxelsize=zooms)
        vol = suppress_vessels_for_surface(vol, zooms, strength=float(vessel))
    return img, vol, zooms


def _pbt_kwargs(*, median_filter: int, amap: int, verbose: bool) -> dict:
    """Keywords of the PBT call.  The barrier reference is derived with the
    very same ones, so that it is the value a full run would derive."""
    return dict(
        n_avgs=5,
        n_median_filter=median_filter,
        median_subsample=2,
        range_val=0.45,
        sulcal_barrier=True,
        barrier_gmtfactor=1.2,
        barrier_gmtpct=90.0,
        barrier_q=0.7,
        barrier_ramp=0.5,
        oriented_filter=True,
        # Additive thickness correction in mm.  It compensates the
        # systematic border shift of the segmentation, so it depends on
        # which segmentation produced the label map.
        correct_thickness=0.0 if amap else -0.05,
        sulcal_width=5.0,
        pve_distance=False,
        verbose=verbose,
    )


def _barrier_references(*, own_vol, own_zooms, other_src: str, vessel: int,
                        pbt_kw: dict):
    """Sulcal-barrier references of this and the other hemisphere, in mm.

    The barrier gate is a multiple of a reference thickness estimated from the
    label map.  Estimated per hemisphere it differs by up to 9% between the
    two, mostly because they contain different amounts of fused sulci, so the
    hemisphere with more fusion would be gated by a looser criterion.  Gating
    both with the mean of the two references applies the same criterion to
    both; at a factor of 1.3 that reduced the mean |lh - rh| of the band
    thickness from 0.080 to 0.069 mm on 19 test subjects (at most 0.04 mm),
    leaving the mean thickness unchanged.

    The two hemispheres run as concurrent processes, so each simply estimates
    both references itself (about 20 s for the other one).  The estimate is
    deterministic, which makes both processes arrive at the same mean.

    Returns ``(own, other)``, with ``other`` ``None`` when the other label map
    does not exist, or ``None`` when the installed cat-surf cannot estimate a
    reference.
    """
    if not hasattr(cat_surf, "vol_pbt_barrier_reference"):
        return None
    own = cat_surf.vol_pbt_barrier_reference(own_vol, voxelsize=own_zooms,
                                             **pbt_kw)
    if not os.path.exists(other_src):
        return own, None
    _, other_vol, other_zooms = _pbt_input(other_src, vessel)
    other = cat_surf.vol_pbt_barrier_reference(other_vol,
                                               voxelsize=other_zooms, **pbt_kw)
    return own, other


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
    thickness_method: int = 3,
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
    """Port of ``surface_estimation()`` from T1Prep's bash script.

    With *show_steps* every step and its run time are printed on the console
    as they are written to the report log (``T1Prep --verbose``); the output
    of the C library stays with *debug*.

    Returns 0 on success, non-zero on failure (matching the bash
    function's ``return`` behaviour).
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
    cwd_prev = os.getcwd()
    os.chdir(base_dir or ".")
    try:
        return _run(
            log=log, report_log=report_log,
            bname=bname, side=side,
            mri=mri_rel, surf=surf_rel,
            estimate_spherereg=estimate_spherereg,
            thickness_method=thickness_method,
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


def _run(*, log, report_log, bname, side, mri, surf, estimate_spherereg,
         thickness_method, save_pial_white, pre_fwhm, median_filter,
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
             "Inflated_surface Intensity_Mid Intensity_Pial Intensity_WM "
             "Topochange_volume").split()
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
    init_surf = initial_surface or ""
    if init_surf:
        if "lh" in init_surf:
            adapted = names.substitute_path(init_surf, fshemi) \
                if hasattr(names, "substitute_path") \
                else init_surf.replace("lh", fshemi)
        elif "-L" in init_surf:
            adapted = init_surf.replace("-L", f"-{hemi}")
        else:
            adapted = init_surf
        if not os.path.isfile(adapted):
            log.info("Surface %s adapted for %s hemisphere not found "
                     "(tried: %s). Skip use of initial surface.",
                     init_surf, side, adapted)
            init_surf = ""
        else:
            init_surf = adapted
          
    # =====================================================================
    # 1) Thickness estimation (CAT_VolThicknessPbt)
    # =====================================================================
    bar.step("Calculate thickness")
    pbt_kw = _pbt_kwargs(median_filter=median_filter, amap=amap,
                         verbose=verbose)
    with _run_step(log, "Prepare PBT input (vessel correction)",
                   verbose=verbose):
        img, vol, zooms = _pbt_input(hemi_vol, vessel)

    # Both hemispheres are gated by the same reference thickness.
    barrier_refs = {}
    if shared_barrier_ref:
        other_hemi = (("R" if side == "left" else "L") if bids_naming
                      else ("rh" if fshemi == "lh" else "lh"))
        other_vol = os.path.join(mri, names.substitute(
            "Hemi_volume", name_columns, bname=bname, hemi=other_hemi,
            nii_ext=nii_ext))
        try:
            with _run_step(log, "Shared sulcal-barrier reference",
                           verbose=verbose):
                refs = _barrier_references(own_vol=vol, own_zooms=zooms,
                                           other_src=other_vol, vessel=vessel,
                                           pbt_kw=pbt_kw)
            if refs is None:
                log.info("Shared barrier reference needs cat-surf with "
                         "vol_pbt_barrier_reference; gating per hemisphere")
            elif refs[1] is None:
                barrier_refs = {"barrier_reference": refs[0]}
                log.info("Barrier reference %.3f mm (no contralateral "
                         "hemisphere)", refs[0])
            else:
                shared = 0.5 * (refs[0] + refs[1])
                pbt_kw["barrier_gmtref"] = shared
                barrier_refs = {"barrier_reference": refs[0],
                                "barrier_reference_shared": shared}
                log.info("Barrier reference %.3f mm, contralateral %.3f mm "
                         "-> shared %.3f mm", refs[0], refs[1], shared)
        except Exception as exc:   # never fail the run over the shared gate
            log.warning("Shared barrier reference skipped: %s", exc)

    with _run_step(log, f"CAT_VolThicknessPbt -> {p(mri, 'GMT_volume')}, "
                        f"{p(mri, 'PPM_volume')}", verbose=verbose):
        import nibabel as nib
        gmt, ppm, dcsf, dwm = cat_surf.vol_thickness_pbt(
            vol, voxelsize=zooms, **pbt_kw)

        def _save_like(arr, out_path, dtype=np.float32):
            nib.save(nib.Nifti1Image(arr.astype(dtype), img.affine,
                                     img.header),
                     out_path)
        _save_like(gmt, p(mri, "GMT_volume"))
        _save_like(ppm, p(mri, "PPM_volume"))

    if not os.path.exists(p(mri, "PPM_volume")):
        log.error("Surface estimation for %s hemisphere failed: "
                  "PPM volume not produced", side)
        return 1

    # =====================================================================
    # 2) Marching cubes or copy of initial surface
    # =====================================================================
    glued_sigma = None
    if init_surf:
        bar.step("Use initial surface")
        log.info("Use %s as initial surface", init_surf)
        shutil.copy(init_surf, p(surf, "Mid_surface"))
    else:
        bar.step("Extract surface")
        topochange = p(mri, "Topochange_volume") if debug else None
        # Note: change-map output (3rd positional arg of CAT_VolMarchingCubes)
        # is debug-only and currently not surfaced through cat_surf — skip.
        with _run_step(log, f"CAT_VolMarchingCubes -> "
                            f"{p(surf, 'Mid_surface')}", verbose=verbose):
            v, fcs = cat_surf.vol_marching_cubes(
                p(mri, "PPM_volume"),
                label=p(mri, "Hemi_volume"),
                threshold=0.5,
                pre_fwhm=pre_fwhm,
                iter_laplacian=50,
                n_median_filter=median_filter,
                strength_gyri_mask=0.1,
                strength_sulci=1.0,
                sulci_sheet_strength=1.0,
                sheet_offset=0.2,
                sulci_sigma_factor=0.75,
                sulci_skeleton=False,
                sulci_cutoff=0.2,
                verbose=verbose,
            )
            cat_surf.write_surface(p(surf, "Mid_surface"), v, fcs)
        # Up to cat-surf 1.1.6 the genus-0 correction can stop with handles
        # left (lh of 2 of 120 subjects in ds000228/ds005270) and says so only
        # in verbose mode.  Every later step keeps them, and the sphere folds
        # around each.
        euler = _euler_characteristic(v, fcs)
        if euler != 2:
            log.warning("Central surface is not genus 0: Euler characteristic "
                        "%d (%d handles)", euler, (2 - euler) // 2)
        if topochange:
            log.info("Topochange volume output skipped (not surfaced)")

        with _run_step(log, "CAT_SurfReduce ratio=0.25 aggr=7", verbose=verbose):
            v, fcs = cat_surf.read_surface(p(surf, "Mid_surface"))
            target = int(round(0.25 * fcs.shape[0]))
            v, fcs = cat_surf.reduce_mesh(
                v, fcs, target_faces=target,
                aggressiveness=7.0, preserve_sharp=True,
                verbose=verbose)
            cat_surf.write_surface(p(surf, "Mid_surface"), v, fcs)

    # =====================================================================
    # 3) Refine central surface with SurfDeform
    # =====================================================================
    bar.step("Refine central surface")
    with _run_step(log, "CAT_SurfDeform", verbose=verbose):
        v, fcs = cat_surf.read_surface(p(surf, "Mid_surface"))
        before_deform = v
        v, fcs = cat_surf.surf_deform(
            v, fcs, p(mri, "PPM_volume"),
            w1=0.1, w2=0.1, w3=1.0, sigma=0.2,
            isovalue=0.5, iterations=75,
            remove_intersect=True, verbose=verbose,
        )
        cat_surf.write_surface(p(surf, "Mid_surface"), v, fcs)

    # Self-intersection cleanup.  Topology preserving, so the vertex count of
    # the central surface is unchanged and later per-vertex data stays valid.
    with _run_step(log, "CAT_SurfFixSelfIntersect", verbose=verbose):
        v, fcs = cat_surf.read_surface(p(surf, "Mid_surface"))
        v, fcs = _fix_self_intersect(v, fcs, reference=before_deform,
                                     verbose=verbose)
        cat_surf.write_surface(p(surf, "Mid_surface"), v, fcs)

    # =====================================================================
    # 4) Map thickness values onto the surface (CAT_Vol2Surf)
    # =====================================================================
    bar.step("Map thickness values")
    with _run_step(log, "CAT_Vol2Surf -weighted-avg -start -0.4 -end 0.4 -steps 5", verbose=verbose):
        v, fcs = cat_surf.read_surface(p(surf, "Mid_surface"))
        values, _grid = cat_surf.vol2surf(
            p(mri, "GMT_volume"), v, fcs,
            grid_start=-0.4, grid_end=0.4, grid_steps=5,
            map_func="waverage",
        )
        cat_surf.write_values(p(surf, "PBT_shape"), values)

    if thickness_method == 3:
        shutil.copy(p(surf, "PBT_shape"), p(surf, "GMT_shape"))
    else:
        with _run_step(log, "CAT_SurfDistance -thickness -mean -max 6.0", verbose=verbose):
            cs_cli.surf_distance(
                p(surf, "Mid_surface"), None,
                p(surf, "GMT_shape"),
                thickness_file=p(surf, "PBT_shape"),
                mode="mean", max_dist=6.0,
                check_intersect=True, verbose=verbose,
            )

    # =====================================================================
    # 5) Pial + white surfaces (CAT_Surf2PialWhite) + central by averaging
    # =====================================================================
    if save_pial_white or thickness_method == 2:
        bar.step("Estimate pial and white surface")
        with _run_step(log, "CAT_Surf2PialWhite method=2 -remove_intersect",
                       verbose=verbose):
            v, fcs = cat_surf.read_surface(p(surf, "Mid_surface"))
            t = cat_surf.read_values(p(surf, "GMT_shape"))
            pv, pf, wv, wf = cat_surf.surf_to_pial_white(
                v, fcs, t, p(mri, "Hemi_volume"),
                w1=0.05, w2=0.05, w3=0.05, sigma=0.2,
                iterations=100,
                method=2, remove_intersect=True, verbose=verbose,
            )
            cat_surf.write_surface(p(surf, "Pial_surface"), pv, pf)
            cat_surf.write_surface(p(surf, "WM_surface"), wv, wf)
        with _run_step(log, "CAT_SurfAverage (pial+white -> central)", verbose=verbose):
            before_average = cat_surf.read_surface(p(surf, "Mid_surface"))[0]
            cs_cli.surf_average(
                p(surf, "Mid_surface"),
                p(surf, "Pial_surface"), p(surf, "WM_surface"),
            )

        # Averaging replaces the central surface that step 3 had already
        # cleaned, and the pial and white surfaces it averages are the most
        # self-intersected of the pipeline, so the result needs its own pass.
        # Topology preserving, so per-vertex data stays valid.  Note this
        # addresses intersections only: it does not reduce glued sulci, which
        # are contact without crossing (measured: it leaves a glued pial
        # surface bit-for-bit unchanged).
        with _run_step(log, "CAT_SurfFixSelfIntersect (post-average)",
                       verbose=verbose):
            v, fcs = cat_surf.read_surface(p(surf, "Mid_surface"))
            v, fcs = _fix_self_intersect(v, fcs, reference=before_average,
                                         verbose=verbose)
            cat_surf.write_surface(p(surf, "Mid_surface"), v, fcs)

    # =====================================================================
    # 6) Optional refined thickness via Tfs distance between pial and white
    # =====================================================================
    if thickness_method == 2:
        bar.step("Refine thickness")
        with _run_step(log, "CAT_SurfDistance pial vs white -max 6.0 -mean", verbose=verbose):
            v1, f1 = cat_surf.read_surface(p(surf, "Pial_surface"))
            v2, f2 = cat_surf.read_surface(p(surf, "WM_surface"))
            d, _ = cat_surf.point_distance_mean(v1, f1, v2, f2,
                                                symmetric=False,
                                                max_dist=6.0)
            cat_surf.write_values(p(surf, "GMT_shape"), d)

    # =====================================================================
    # 7) Folding-based thickness correction
    # =====================================================================
    if correct_folding:
        with _run_step(log, "CAT_SurfCorrectThicknessFolding -slope 1 -max 6", verbose=verbose):
            v, fcs = cat_surf.read_surface(p(surf, "Mid_surface"))
            t = cat_surf.read_values(p(surf, "GMT_shape"))
            t = cat_surf.correct_thickness_folding(
                v, fcs, t, slope=1.0, max_dist=6.0)
            cat_surf.write_values(p(surf, "GMT_shape"), t)

    # =====================================================================
    # 8) Debug intensity mapping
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
    # 9) Surface area
    # =====================================================================
    with _run_step(log, "CAT_SurfArea", verbose=verbose):
        v, fcs = cat_surf.read_surface(p(surf, "Mid_surface"))
        area, _total = cat_surf.get_area(v, fcs)
        cat_surf.write_values(p(surf, "Area_shape"), area)

    # =====================================================================
    # 10) Spherical inflation + Spherical Demons registration + atlas
    #     resampling
    # =====================================================================
    sphere_failure = None
    registered = False
    if estimate_spherereg:
        bar.step("Spherical inflation")
        with _run_step(log, "CAT_Surf2Sphere -relax stop_at=6",
                       verbose=verbose):
            # The inflation alone leaves the poles compressed and the medial
            # wall expanded, and the registration inherits that.  -relax
            # pulls the neighbour distances of the sphere towards those of
            # the central surface, as FreeSurfer's mris_sphere does.  On the
            # 20 Mindboggle-101 subjects in evaluation/ it raises the Dice of
            # the registration by 0.033 (LOO) and 0.039 (pairs), with every
            # subject better and the right middle/inferior temporal gyri
            # most (+0.23/+0.18), for ~9 s more per hemisphere.
            v, fcs = cat_surf.read_surface(p(surf, "Mid_surface"))
            sphere, sphere_failure = _inflate_to_sphere(v, fcs, log,
                                                        verbose=verbose)
            if sphere is not None:
                cat_surf.write_surface(p(surf, "Sphere_surface"), *sphere)

    atlas_names = [a.strip().strip("'") for a in (atlas_surf or "").split(",")
                   if a.strip()]
    atlas_files = [os.path.join(surf, names.substitute(
                       "ATLAS_label", name_columns, bname=bname, hemi=hemi,
                       atlas=atl, nii_ext=nii_ext)) for atl in atlas_names]

    if estimate_spherereg and sphere_failure is not None:
        # Everything below that maps through the registration is skipped;
        # files of an earlier run would not belong to this surface.
        bar.step("Spherical registration (skipped)")
        for stale in [p(surf, "Sphere_surface"), p(surf, "Spherereg_surface"),
                      p(surf, "SphereregFsLR_surface"),
                      p(surf, "SphereregMSM_surface"),
                      p(surf, "Mask_label")] + atlas_files:
            if os.path.exists(stale):
                log.warning("Removing %s of an earlier run", stale)
                os.remove(stale)
    elif estimate_spherereg:
        bar.step("Spherical registration")
        with _run_step(log, "CAT_SurfSphericalDemon -unfold", verbose=verbose):
            cs_cli.surf_spherical_demon(
                source_file=p(surf, "Mid_surface"),
                source_sphere_file=p(surf, "Sphere_surface"),
                target_file=Fsavg,
                target_sphere_file=Fsavgsphere,
                output_sphere_file=p(surf, "Spherereg_surface"),
                unfold=True,
                verbose=verbose,
            )
        registered = True

        # Atlas annot resampling — in-process via cs_cli.
        for atl, atlas_file in zip(atlas_names, atlas_files):
            # The shipped annots are named lh./rh., so the template lookup
            # uses ``fshemi``; ``hemi`` is L/R under --bids and only belongs in
            # the output filename.  Getting this wrong is not a caught error:
            # CAT-Surface exits the process from C when the file is missing.
            annot_in = os.path.join(atlas_templates_dir,
                                    f"{fshemi}.{atl}.annot")
            with _run_step(log, f"CAT_SurfResample -label {atl}", verbose=verbose):
                cs_cli.surf_resample_annot(
                    source_surface_file=Fsavg,
                    source_sphere_file=Fsavgsphere,
                    target_sphere_file=p(surf, "Spherereg_surface"),
                    annot_in_file=annot_in,
                    annot_out_file=atlas_file,
                )

    # =====================================================================
    # 11) fmriprep additions (CAT_SurfCurvature + extra Surf2Sphere + mask
    #     resampling) — fully in-process via cs_cli.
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
            fslr_dir = fslr_templates_dir or os.path.join(
                os.path.dirname(surf_templates_dir), "templates_surfaces_fsLR"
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
    # Measured on the surface and thickness as shipped, so the numbers
    # describe what the user actually gets.  Written to a per-hemisphere
    # sidecar rather than straight into the report: t1prep.py runs the two
    # hemispheres as concurrent subprocesses and both resolve the same
    # ``Report_file``.  Each measure is optional, and QA must never fail the
    # run.
    qa_record = {
        "hemi": fshemi,
        "report_file": f("Report_file"),
        "sulci_sigma_factor": glued_sigma,
    }
    qa_base = len(qa_record)
    qa_record.update(barrier_refs)
    if sphere_failure is not None:
        qa_record.update({
            "sphere_map_degree": sphere_failure["degree"],
            "sphere_map_folded": sphere_failure["folded"],
        })
    try:
        with _run_step(log, "Glued-sulcus QA", verbose=verbose):
            v_qa, f_qa = cat_surf.read_surface(p(surf, "Mid_surface"))
            measure = glued_sulci(v_qa, f_qa)
            qa_record.update({
                "glued_vertices": measure["glued_vertices"],
                "glued_fraction": measure["glued_fraction"],
                "n_vertices": measure["n_vertices"],
                "area": measure["area"],
            })
            log.info("Glued sulci: %d of %d vertices (%.3f%%)",
                     measure["glued_vertices"], measure["n_vertices"],
                     100.0 * measure["glued_fraction"])
    except Exception as exc:
        log.warning("Glued-sulcus QA skipped: %s", exc)

    try:
        with _run_step(log, "Thickness distribution QA", verbose=verbose):
            shape = thickness_shape(cat_surf.read_values(p(surf, "GMT_shape")))
            qa_record.update({
                "thickness_median": shape["median"],
                "thickness_upper_skewness": shape["upper_skewness"],
                "thickness_high_fraction": shape["high_fraction"],
            })
            if shape["upper_skewness"] is not None:
                log.info("Thickness: median %.3f mm, upper skewness %.3f, "
                         "%.2f%% above %.1fx median",
                         shape["median"], shape["upper_skewness"],
                         100.0 * shape["high_fraction"], HIGH_FACTOR)
    except Exception as exc:
        log.warning("Thickness distribution QA skipped: %s", exc)

    if len(qa_record) > qa_base:
        try:
            report_dir = os.path.dirname(report_log) if report_log else surf
            os.makedirs(report_dir, exist_ok=True)
            sidecar = os.path.join(report_dir, f"{bname}_glued-{fshemi}.json")
            with open(sidecar, "w") as fh:
                json.dump(qa_record, fh, indent=2)
        except OSError as exc:
            log.warning("Surface QA sidecar not written: %s", exc)

    # =====================================================================
    # Clean up
    # =====================================================================
    if not debug:
        for f_ in (p(mri, "GMT_volume"), p(mri, "PPM_volume")):
            if os.path.exists(f_):
                try:
                    os.remove(f_)
                except OSError:
                    pass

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
    ap.add_argument("--thickness-method", type=int, default=3)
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

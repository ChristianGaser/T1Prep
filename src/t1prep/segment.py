"""T1Prep volume pipeline (segmentation) CLI.

This module is primarily invoked by the bash pipeline in scripts/T1Prep.
It can also be run directly for debugging -- as a module, not as a file,
because it imports its neighbours relatively:

    python -m t1prep.segment --help

Typical usage (as done by scripts/T1Prep) provides output directories and
optionally atlas names:

    python -m t1prep.segment \
        --input sub-01_T1w.nii.gz --mri-dir out/mri --report-dir out/report --label-dir out/label \
        --atlas "'Neuromorphometrics','suit'" --bids
"""

import os
import sys
import warnings

# Suppress urllib3/LibreSSL warning before any transitive imports trigger it
warnings.filterwarnings("ignore", message="urllib3 v2 only supports OpenSSL")

if sys.platform == "darwin":
    # setdefault, not assignment: both are worth tuning per machine, and a 0.0
    # watermark (no ceiling at all) lets MPS allocate until the system swaps.
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # CPU fallback for MPS
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")  # more GPU memory

import cat_surf
import torch
import argparse
import warnings
import shutil
import fill_voids
import json
import random
import time
import subprocess
from dataclasses import dataclass
from typing import NamedTuple, Optional
import nibabel as nib
import torch.nn.functional as F
import numpy as np
import pandas as pd

# Import deep learning and image processing utilities
from torchreg.utils import INTERP_KWARGS
from pathlib import Path
from .report import write_t1prep_report
from .utils import box_close
from .qa import estimate_qa
from .transforms import (
    save_affine_itk_txt,
    save_deformation_h5,
    save_deformation_spm,
)
from .bids_derivatives import (
    write_dataset_description,
    write_sidecar,
)
from .utils import (
    nifti_to_tensor,
    reoriented_nifti,
    smart_round,
    remove_file,
    resample_and_save_nifti,
    get_resampled_header,
    lattice_transform,
    align_brain,
    centre_extent_volume,
    from_ras_storage,
    get_filenames,
    in_ras_storage,
    get_volume_native_space,
    progress_bar,
    to_ras_storage,
)
from ._atlas import get_atlas, resolve_template_file
from ._intensity import (
    apply_LAS,
    correct_bias_field,
    correct_label_map,
)
from ._lesions import handle_lesions
from ._partition import compute_euler_number, get_partition
from ._segment_utils import normalize_to_sum1
from .vessels import (
    apply_blood_vessel_correction,
    blood_vessel_prior,
    protected_regions,
)
from .nn.backends import get_backend
from .nn.models import prepare_model_files
from .templates import MNI_FOLDER, prepare_template_files
from .stages import Preprocess
from . import unified_seg
from ._telemetry import init_crash_reporting
from ._shoot import SHOOT_SETTINGS_FMRIPREP
from .nogm import run_segment_nogm_conventional
from .dura import remove_dura
from ._device import interpolate, resolve_device

ROOT_PATH = Path(__file__).resolve().parents[2]
TMP_PATH = ROOT_PATH / "tmp_models/"


def _progress_bar_script():
    """Locate ``progress_bar_multi.sh`` in both source-tree and installed layouts.

    Source-tree / editable installs keep it at ``<repo>/scripts/``; an installed
    venv ships it into ``<venv>/bin/`` via setuptools ``script-files`` (so
    ``parents[2]`` points into ``site-packages`` and the old ``ROOT_PATH/scripts``
    path does not exist).  Returns ``None`` when it cannot be found, so callers
    fall back to the pure-Python progress renderer rather than crashing.
    """
    candidates = (
        ROOT_PATH / "scripts" / "progress_bar_multi.sh",   # source tree / editable
        Path(sys.prefix) / "bin" / "progress_bar_multi.sh",  # installed venv bin
    )
    for c in candidates:
        if c.is_file():
            return c
    found = shutil.which("progress_bar_multi.sh")
    return Path(found) if found else None


def shell_progress(count, end_count, label, failed=0):
    # When invoked from the pure-Python API (t1prep.run_t1prep), end_count is
    # 0 because the bash orchestrator's pre-scan that computes the step total
    # was bypassed.  Skip the shell renderer in that case to avoid a divide
    # by zero in progress_bar_multi.sh and stay free of bash dependencies.
    if end_count <= 0:
        return progress_bar(count, end_count, label, failed=bool(failed))
    script = _progress_bar_script()
    if script is None:
        # Shell renderer unavailable — fall back to the Python progress bar.
        return progress_bar(count, end_count, label, failed=bool(failed))
    subprocess.run(
        [str(script), "1", "", str(count), str(end_count), label, "40", str(failed)],
        check=False)
    return count + 1

def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments for the segmentation pipeline."""

    parser = argparse.ArgumentParser(
        description="T1Prep volume pipeline: skull-stripping, segmentation and atlas ROI export.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, type=str, help="Input NIfTI image")
    parser.add_argument("--mri-dir", required=True, type=str, help="Output folder for MRI volumes")
    parser.add_argument("--report-dir", required=True, type=str, help="Output folder for reports/logs")
    parser.add_argument("--label-dir", required=True, type=str, help="Output folder for labels/aux outputs")
    parser.add_argument(
        "--atlas",
        type=str,
        default="",
        help=(
            "Atlases for ROI estimation (comma-separated). Examples: "
            "\"Neuromorphometrics,SUIT\" or \"'Neuromorphometrics','SUIT'\". "
            "Empty disables ROI export."
        ),
    )
    parser.add_argument(
        "--surf",
        action="store_true",
        help="Save partitioned segmentation maps for surface estimation.",
    )
    parser.add_argument(
        "--csf", action="store_true", help="Save also CSF segmentations."
    )
    parser.add_argument(
        "--mwp",
        action="store_true",
        help="Save modulated and warped segmentations.",
    )
    parser.add_argument(
        "--wp", action="store_true", help="Save warped segmentations."
    )
    parser.add_argument(
        "--p", action="store_true", help="Save native segmentations."
    )
    parser.add_argument(
        "--rp",
        action="store_true",
        help="Save affine registered segmentations.",
    )
    parser.add_argument(
        "--lesions", action="store_true", help="Save also WMH lesion maps (if available)."
    )
    parser.add_argument(
        "--save-h5",
        action="store_true",
        help=(
            "Save the T1w<->MNI deformations as ANTs/ITK composite HDF5 "
            "(.h5) files alongside the NIfTI y_ field, without switching the "
            "run to fMRIPrep output mode."
        ),
    )
    parser.add_argument(
        "--save-fmriprep",
        action="store_true",
        help=(
            "Save deformation fields as ANTs/ITK-compatible HDF5 (.h5) files "
            "in addition to the default NIfTI output."
        ),
    )
    parser.add_argument(
        "--bids", action="store_true", help="Use BIDS-like naming convention."
    )
    parser.add_argument(
        "--gz", action="store_true", help="Save compressed NIfTI outputs (.nii.gz)."
    )
    parser.add_argument(
        "--amap", action="store_true", help="Use AMAP segmentation."
    )
    parser.add_argument(
        "--unified-seg",
        action="store_true",
        help=(
            "Skull-strip, register and segment with the unified segmentation "
            "of cat_surf (SPM's model with six-class shooting templates) "
            "instead of deepbet's and deepmriprep's networks and the affine "
            "registration."
        ),
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Print progress output."
    )
    parser.add_argument(
        "--debug", action="store_true", help="Do not delete temporary files."
    )
    parser.add_argument(
        "--vessel",
        type=float,
        default=1.0,
        help="Use vessel removal",
    )

    skullstrip_group = parser.add_mutually_exclusive_group()
    skullstrip_group.add_argument(
        "--skullstrip-only",
        action="store_true",
        help=(
            "Only run skull stripping and save outputs to --mri-dir, then exit. "
            "Writes the skull-stripped volume and the brain mask."
        ),
    )
    skullstrip_group.add_argument(
        "--skip-skullstrip",
        action="store_true",
        help="Skip skull stripping (assume input is already skull-stripped).",
    )
    skullstrip_group.add_argument(
        "--no-skullstrip",
        action="store_true",
        dest="skip_skullstrip",
        help="Alias for --skip-skullstrip.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for random number generators",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=0,
        help="End count for progress bar",
    )
    return parser.parse_args()


def preprocess_input(t1: nib.Nifti1Image, no_gpu: bool, use_amap: bool):
    """Denoise and align the input volume and create the preprocessing object.

    Returns:
        Tuple ``(t1, t1_raw, prep, ras_affine)``.  ``t1`` is denoised and used
        for the whole pipeline; ``t1_raw`` shares its grid but keeps the
        original intensities and is only used for the image quality measures,
        which have to describe the acquisition rather than the denoised data
        (CAT12 reads the original file from disk for the same reason).
    """

    vol = t1.get_fdata().copy()
    vol = np.squeeze(vol)

    vol, affine_resamp, header_resamp, ras_affine = align_brain(
        vol, t1.affine, t1.header, np.eye(4), do_flip=0
    )
    t1 = nib.Nifti1Image(vol, affine_resamp, header_resamp)
    prep = Preprocess(no_gpu=no_gpu)

    # SANLM works on the stored voxel lattice: a flipped copy of the same scan
    # gave different values in 69% of the voxels.  Denoise in RAS storage
    # order and store back.
    denoised = from_ras_storage(
        cat_surf.vol_sanlm(to_ras_storage(t1.get_fdata().astype(np.float32), t1.affine)),
        t1.affine,
    )
    # Keep the un-denoised intensities on the same grid (float32 to halve the
    # extra memory) — only the quality measures use them.
    t1_raw = nib.Nifti1Image(vol.astype(np.float32), t1.affine, t1.header)
    t1 = nib.Nifti1Image(denoised, t1.affine, t1.header)

    return t1, t1_raw, prep, ras_affine


def skull_strip(
    prep: Preprocess,
    t1: nib.Nifti1Image,
    verbose: bool,
    count: int,
    end_count: int,
):
    """Run skull stripping and return brain and mask images."""

    if verbose:
        count = shell_progress(count, end_count, 
            "Skull-stripping              ")
    output = prep.run_bet(t1)
    return output["brain"], output["mask"], count


def mask_from_skullstripped(brain: nib.Nifti1Image) -> nib.Nifti1Image:
    """Create a brain mask from a (already) skull-stripped volume."""

    data = np.asarray(brain.get_fdata(), dtype=np.float32)
    mask = np.isfinite(data) & (data > 0)
    if not bool(mask.any()):
        mask = np.isfinite(data) & (data != 0)
    mask = box_close(mask, 2)
    try:
        mask = fill_voids.fill(mask)
    except Exception:
        pass
    return nib.Nifti1Image(mask.astype(np.uint8), brain.affine, brain.header)


def save_skullstrip_only_outputs(
    brain: nib.Nifti1Image,
    mask: Optional[nib.Nifti1Image],
    use_bids: bool,
    mri_dir: str,
    out_name: str,
    ext: str,
) -> None:
    """Save the skull-stripped image and the brain mask into the output folder.

    Args:
        brain: The skull-stripped image.
        mask: The brain mask on the grid of *brain*; saved as 0/1 in uint8.
            Up to 0.9.0 it was not saved at all, although the help of
            ``--skullstrip-only`` promised it.
        use_bids: Name the files by the BIDS convention.
        mri_dir: Output folder.
        out_name: Name of the subject.
        ext: ``nii`` or ``nii.gz``.
    """

    code_vars = get_filenames(use_bids, out_name, "", "", "", ext)
    skullstripped_name = code_vars.get("skullstripped_volume", "")
    os.makedirs(mri_dir, exist_ok=True)
    brain_path = f"{mri_dir}/{skullstripped_name}"
    nib.save(brain, brain_path)

    mask_name = code_vars.get("mask_volume", "")
    if mask is not None and mask_name:
        header = mask.header.copy()
        header.set_data_dtype(np.uint8)
        header.set_slope_inter(None, None)
        binary = (np.asanyarray(mask.dataobj) > 0).astype(np.uint8)
        nib.save(nib.Nifti1Image(binary, mask.affine, header),
                 f"{mri_dir}/{mask_name}")


def unified_segmentation(
    t1: nib.Nifti1Image,
    t1_raw: nib.Nifti1Image,
    working_grid: nib.Nifti1Image,
    skullstripped: bool,
    verbose: bool,
    debug: bool,
    count: int,
    end_count: int,
):
    """Unified segmentation on the working grid, with brain mask and skull-stripped image.

    Takes the place of skull-stripping, affine registration and segmentation
    (``--unified-seg``, :mod:`t1prep.unified_seg`): the affine comes from a
    first pass on the unfiltered scan, the segmentation from a second one on
    the denoised scan resampled onto the 0.5 mm working grid.  The
    skull-stripped image is cut from the denoised one, as deepbet's is.

    Returns:
        ``(brain, mask, affine, brain_large, p0_large, info, count)``: the
        skull-stripped image and its uint8 mask on the grid of *t1*, the
        affine as ``affine_register`` returns it, the corrected brain and the
        label map on the working grid, and the report entry.
    """
    if verbose:
        count = shell_progress(count, end_count,
            "Affine registration          ")

    def next_step(_name):
        nonlocal count
        if verbose:
            count = shell_progress(count, end_count,
                "Unified segmentation         ")

    seg = unified_seg.segment(
        t1, t1_raw, working_grid, verbose=bool(verbose and debug), on_step=next_step
    )

    if verbose:
        count = shell_progress(count, end_count,
            "Brain mask                   ")
    mask_large = unified_seg.brain_mask(seg.pop("prob"))
    mask = unified_seg.to_native(mask_large, seg)
    if skullstripped:
        # Zeros carry no data and take their prior, which is brain wherever
        # the template has brain: a tighter strip than that is kept.
        stripped = np.asanyarray(
            nib.as_closest_canonical(mask_from_skullstripped(t1)).dataobj) > 0
        mask &= stripped
        mask_large &= unified_seg.to_working_grid(stripped, seg)
    brain, mask_img = unified_seg.native_brain(t1, mask)
    affine, brain_large, p0_large = unified_seg.working_grid_maps(seg, mask_large)
    info = unified_seg.report_entry(seg["params"], seg["affine_params"], seg["world"])
    if info["shooting_qa"]:
        print(
            "Warning: the deformation of the unified segmentation may have run "
            f"away ({'; '.join(info['shooting_qa'])}): check the segmentation."
        )
    return brain, mask_img, affine, brain_large, p0_large, info, count


def affine_register(
    prep: Preprocess,
    brain: nib.Nifti1Image,
    mask: nib.Nifti1Image,
    verbose: bool,
    count: int,
    end_count: int,
):
    """Perform affine registration of the brain."""

    if verbose:
        count = shell_progress(count, end_count, 
            "Affine registration          ")
    output = prep.run_affine_register(brain, mask)
    return (
        output["affine"],
        output["brain_large"],
        output["mask_large"],
        output["affine_loss"],
        count,
    )


def run_amap_segmentation(
    p0_large: nib.Nifti1Image,
    brain_large: nib.Nifti1Image,
    mri_dir: str,
    out_name: str,
    ext: str,
    verbose: bool,
    debug: bool,
    vessel: float = 0.0,
    protect: np.ndarray = None,
    bv_prior: np.ndarray = None,
    device: str = "cpu",
):
    """Execute the AMAP segmentation pipeline."""

    if verbose:
        print("Running AMAP segmentation")

    p0_large, brain_large = correct_label_map(brain_large, p0_large)
    brain_large = apply_LAS(brain_large, p0_large, verbose=bool(verbose and debug))

    # Blood vessel correction runs between LAS and AMAP, as in CAT12
    # (cat_main.m l. 399-444), so AMAP is fitted on an image where vessels no
    # longer sit at WM intensity.  Correcting the labels afterwards cannot
    # recover the tissue peaks AMAP has already been biased by.
    if vessel > 0:
        brain_large, p0_large = apply_blood_vessel_correction(
            brain_large,
            p0_large,
            strength=vessel,
            protect=protect,
            bv_prior=bv_prior,
            device=device,
            verbose=bool(verbose and debug),
            mri_dir=mri_dir,
            out_name=out_name,
            ext=ext,
        )

    nib.save(brain_large, f"{mri_dir}/{out_name}_brain_large.{ext}")
    nib.save(p0_large, f"{mri_dir}/{out_name}_seg_large.{ext}")

    vol = brain_large.get_fdata().astype(np.float32)
    lab = np.round(p0_large.get_fdata()).astype(np.uint8)
    vx = brain_large.header.get_zooms()[:3]
    _prob, lab_pve, mean = cat_surf.vol_amap(
        vol,
        lab,
        voxelsize=vx,
        weight_mrf=0.0,
        # Amap() normalises this itself (`sub = ROUND(sub / mean_voxelsize)`,
        # CAT_Amap.c), so `sub` is a distance in mm and must not be divided by
        # the voxel size here as well -- that made the sampling grid twice as
        # coarse as intended at 0.5 mm.
        sub=64,
        use_multistep=True,
        pve=True,
        verbose=bool(verbose and debug),
    )

    # vol_amap binds Amap() directly and therefore returns the raw 5-class PVE
    # result.  The 5 -> 3 conversion that CAT_VolAmap and CAT12's cat_amap both
    # apply afterwards is Pve5(), which is not part of Amap(), so it is done
    # here.  Class codes (CAT_Amap.h): 1=CSF, 2=CSF/GM, 3=GM, 4=GM/WM, 5=WM.
    # Pure classes go to their own map; a mixture voxel is split by its
    # intensity between the two tissues it lies between, using the pure-class
    # means Amap estimated.  Note this follows Pve5 in deciding on the hard
    # label rather than mixing the class posteriors.
    #
    # `mean` follows the same 5-class order, so the pure-class means are at
    # indices 0, 2 and 4 -- which is how Pve5 itself reads them
    # (mean[CSFLABEL - 1], mean[GMLABEL - 1], mean[WMLABEL - 1]).  Taking
    # 0, 1, 2 instead picks up the CSF/GM mixture mean as GM and the GM mean
    # as WM, which collapses the GM/WM band below to pure WM.
    m_csf, m_gm, m_wm = (float(mean[0]), float(mean[2]), float(mean[4]))
    p_csf = np.zeros(vol.shape, np.float32)
    p_gm = np.zeros(vol.shape, np.float32)
    p_wm = np.zeros(vol.shape, np.float32)
    p_csf[lab_pve == 1] = 1.0
    p_gm[lab_pve == 3] = 1.0
    p_wm[lab_pve == 5] = 1.0
    sel = lab_pve == 2
    w = np.clip((vol[sel] - m_csf) / max(m_gm - m_csf, 1e-6), 0.0, 1.0)
    p_csf[sel], p_gm[sel] = 1.0 - w, w
    sel = lab_pve == 4
    w = np.clip((vol[sel] - m_gm) / max(m_wm - m_gm, 1e-6), 0.0, 1.0)
    p_gm[sel], p_wm[sel] = 1.0 - w, w
    nib.save(
        nib.Nifti1Image(p_gm, brain_large.affine, brain_large.header),
        f"{mri_dir}/{out_name}_brain_large_label-GM_probseg.{ext}",
    )
    nib.save(
        nib.Nifti1Image(p_wm, brain_large.affine, brain_large.header),
        f"{mri_dir}/{out_name}_brain_large_label-WM_probseg.{ext}",
    )
    nib.save(
        nib.Nifti1Image(p_csf, brain_large.affine, brain_large.header),
        f"{mri_dir}/{out_name}_brain_large_label-CSF_probseg.{ext}",
    )
    return brain_large, p0_large


def final_cleanup(
    mri_dir: str,
    out_name: str,
    ext: str,
    use_amap: bool,
    save_lesions: bool,
    debug: bool,
) -> None:
    """Remove temporary files generated during processing."""

    if (use_amap or save_lesions) and not debug:
        remove_file(f"{mri_dir}/{out_name}_brain_large.{ext}")
        remove_file(f"{mri_dir}/{out_name}_seg_large.{ext}")
        remove_file(f"{mri_dir}/{out_name}_brain_large_label-GM_probseg.{ext}")
        remove_file(f"{mri_dir}/{out_name}_brain_large_label-WM_probseg.{ext}")
        remove_file(f"{mri_dir}/{out_name}_brain_large_label-CSF_probseg.{ext}")


@dataclass(frozen=True)
class OutputOptions:
    """Where the volume pipeline writes to, and which optional outputs it saves."""

    t1_name: str
    mri_dir: str
    label_dir: str
    report_dir: str
    out_name: str
    ext: str
    use_bids: bool
    save_p: bool
    save_rp: bool
    save_wp: bool
    save_mwp: bool
    save_hemilabel: bool
    save_lesions: bool
    save_csf: bool
    save_fmriprep: bool
    save_h5: bool
    atlas_list: Optional[tuple]
    use_amap: bool = False
    debug: bool = False

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "OutputOptions":
        """Collect the output settings from :func:`parse_arguments`."""
        # Get atlas list (currently restricted to ROI estimation)
        atlas = tuple(x.strip(" '") for x in args.atlas.split(","))
        # Build atlas_list. Set atlas_list to None, if empty
        atlas_list = (
            tuple(f"{a}_volumes" for a in atlas)
            if any(atlas) and atlas != ("",)
            else None
        )
        out_name = os.path.basename(
            os.path.basename(args.input).replace(".nii", "")
        ).replace(".gz", "")
        return cls(
            t1_name=args.input,
            mri_dir=args.mri_dir,
            label_dir=args.label_dir,
            report_dir=args.report_dir,
            out_name=out_name,
            ext="nii.gz" if args.gz else "nii",
            use_bids=args.bids,
            save_p=args.p,
            save_rp=args.rp,
            save_wp=args.wp,
            save_mwp=args.mwp,
            save_hemilabel=args.surf,
            save_lesions=args.lesions,
            save_csf=args.csf,
            save_fmriprep=args.save_fmriprep,
            save_h5=args.save_h5,
            atlas_list=atlas_list,
            use_amap=bool(getattr(args, "amap", False)),
            debug=bool(getattr(args, "debug", False)),
        )

    @property
    def needs_warp(self) -> bool:
        """Whether any requested output needs the non-linear registration."""
        return (
            self.save_hemilabel
            or self.save_mwp
            or self.save_wp
            or self.save_fmriprep
            or self.atlas_list is not None
        )


class _OutputNames(NamedTuple):
    """``get_filenames`` tables for each space and hemisphere."""

    native: dict
    affine: dict
    warped: dict
    warped_modulated: dict
    left: dict
    right: dict


def _output_names(opts: OutputOptions) -> _OutputNames:
    """Look up the output file names for every space the pipeline writes in."""
    use_bids, out_name, ext = opts.use_bids, opts.out_name, opts.ext
    native = get_filenames(use_bids, out_name, "", "", "", ext)
    space_affine = native.get("Affine_space", "")
    if use_bids:
        affine = get_filenames(use_bids, out_name, "", "", space_affine, ext)
    else:
        affine = get_filenames(use_bids, out_name, "", "_affine", space_affine, ext)
    return _OutputNames(
        native=native,
        affine=affine,
        warped=get_filenames(
            use_bids, out_name, "", "", native.get("Warp_space", ""), ext
        ),
        warped_modulated=get_filenames(
            use_bids, out_name, "", "", native.get("Warp_modulated_space", ""), ext
        ),
        left=get_filenames(use_bids, out_name, "left", "", "", ext),
        right=get_filenames(use_bids, out_name, "right", "", "", ext),
    )


def _to_template_space(img: nib.Nifti1Image, warp_template: nib.Nifti1Image):
    """Downsample a working-grid map by 3 onto the warp template grid."""
    data = interpolate(
        nifti_to_tensor(img)[None, None], scale_factor=1 / 3, **INTERP_KWARGS
    )[0, 0]
    return reoriented_nifti(data, warp_template.affine, warp_template.header)


def _save_native_outputs(
    opts: OutputOptions,
    names: _OutputNames,
    t1: nib.Nifti1Image,
    p0_large: nib.Nifti1Image,
    p1_large: nib.Nifti1Image,
    p2_large: nib.Nifti1Image,
    p3_large: nib.Nifti1Image,
    wmh_large,
    discrepancy_large,
    brain_large: nib.Nifti1Image,
    mask: nib.Nifti1Image,
    grid_native,
) -> None:
    """Write the label, the bias-corrected T1w and the tissue maps in native space."""
    mri_dir = opts.mri_dir
    native = names.native

    def save(img, name, **kwargs):
        resample_and_save_nifti(
            img, grid_native, mask.affine, mask.header, f"{mri_dir}/{name}", **kwargs
        )

    label_name = native.get("Label_volume", "")
    mT1_name = native.get("mT1_volume", "")
    save(p0_large, label_name, clip=[0, 4])
    # ``desc-preproc_T1w`` keeps the skull under --fmriprep, matching what
    # fMRIPrep means by the name and what it coregisters BOLD against.  The
    # bias field is refitted on the whole head from the native label; the
    # spline is driven by the WM mask either way, so the tissue intensities
    # come out on the same scale as the skull-stripped image (WM at 1), and
    # scalp and skull are extrapolated rather than zeroed.
    full_head = None
    if opts.save_fmriprep:
        # Both images have to be in the same array order before the bias fit
        # can pair a voxel with its label, and the result has to go back into
        # the orientation the other native outputs are stored in -- which is
        # not RAS in general.  Writing a canonical array under ``mask.affine``
        # would flip it against its own affine.
        t1_canonical = nib.as_closest_canonical(t1)
        label_native = nib.as_closest_canonical(nib.load(f"{mri_dir}/{label_name}"))
        if np.allclose(t1_canonical.affine, label_native.affine, atol=1e-3) and (
            t1_canonical.shape[:3] == label_native.shape[:3]
        ):
            full_head = correct_bias_field(t1_canonical, label_native)
            # The native outputs share ``mask``'s uint8 header, which would
            # quantise a whole-head image whose scalp reaches ~5x the WM
            # intensity.  fMRIPrep stores this one as float32; so do we.
            header = mask.header.copy()
            header.set_data_dtype(np.float32)
            nib.save(
                reoriented_nifti(
                    full_head.get_fdata().astype(np.float32), mask.affine, header
                ),
                f"{mri_dir}/{mT1_name}",
            )
        else:
            print(
                "Warning: the input does not share the native output grid; "
                "writing a skull-stripped desc-preproc_T1w instead."
            )
    if full_head is None:
        save(brain_large, mT1_name)
    if opts.save_fmriprep:
        # The skull-stripped, bias-corrected brain that used to be written as
        # desc-preproc_T1w is still useful, so keep it under its own name.
        save(brain_large, native.get("skullstripped_volume", ""))

    if opts.save_p:
        save(p1_large, native.get("GM_volume", ""), clip=[0, 1])
        save(p2_large, native.get("WM_volume", ""), clip=[0, 1])
        if opts.save_csf:
            save(p3_large, native.get("CSF_volume", ""), clip=[0, 1])

    if opts.save_lesions and wmh_large is not None:
        save(wmh_large, native.get("WMH_volume", ""))
    # The label-minus-intensity discrepancy the lesion probability is read
    # from: a diagnostic, not a result, so it goes with the other debugging
    # output rather than with --lesions.
    if opts.debug and discrepancy_large is not None:
        save(discrepancy_large, native.get("Discrepance_volume", ""))


def _write_volume_report(
    opts: OutputOptions,
    names: _OutputNames,
    t1: nib.Nifti1Image,
    t1_raw,
    p0_large: nib.Nifti1Image,
    p1_large: nib.Nifti1Image,
    p2_large: nib.Nifti1Image,
    p3_large: nib.Nifti1Image,
    wmh_large,
    brain_large: nib.Nifti1Image,
    grid_native,
    wj_affine: pd.Series,
) -> None:
    """Write tissue volumes, mean intensities and image quality to the report."""
    with_lesions = opts.save_lesions and wmh_large is not None

    # Estimate raw volumes
    vol_gm = get_volume_native_space(p1_large, wj_affine[0])  # GM    (p1)
    vol_wm = get_volume_native_space(p2_large, wj_affine[0])  # WM    (p2)
    vol_csf = get_volume_native_space(p3_large, wj_affine[0])  # CSF   (p3)
    if with_lesions and opts.use_amap:
        # AMAP: the excess GM probability that was moved to WM
        vol_wmh = get_volume_native_space(wmh_large, wj_affine[0])
    elif with_lesions:
        # The map is a probability, and its sum underestimates the extent
        # (lesion voxels are individually ambiguous): the volume of the kept
        # lesions was unbiased on the simulated brains, the sum 4.7 ml short.
        kept = (np.asanyarray(wmh_large.dataobj) > 0).astype(np.float32)
        vol_wmh = get_volume_native_space(
            nib.Nifti1Image(kept, wmh_large.affine, wmh_large.header), wj_affine[0]
        )
    else:
        vol_wmh = 0

    # The WM map already holds the WMHs: deepmriprep labels them WM, and the
    # AMAP correction moves them there.  Adding ``vol_wmh`` on top counted
    # them twice (WM probability inside the lesions of a simulated brain:
    # 0.995-0.999), so the WMH volume is reported as the part of WM it is.
    vol_wm_incl = vol_wm

    # Absolute volumes
    # Order: CSF-GM-WM(incl.WMH)-WMH
    vol_CGW = [vol_csf, vol_gm, vol_wm_incl]

    # TIV contains CSF + GM + WM (incl. WMH)
    vol_tiv = vol_csf + vol_gm + vol_wm_incl

    # Compute relative volumes as fractions
    # Fractions w. r. t. TIV
    vol_rel_CGW = [v / vol_tiv for v in vol_CGW]  # CSF, GM, WM+WMH

    # Lesion load: WMH fraction w. r. t. WM (+WMH)
    wmh_rel_to_wm = vol_wmh / vol_wm_incl

    # Mean intensities per tissue class
    mean_CGW = []
    p0_round = np.round(p0_large.get_fdata(caching="unchanged"))  # rounded once
    brain_vals = brain_large.get_fdata(caching="unchanged")
    for label in (1, 2, 3):  # p0_large: 1=CSF, 2=GM, 3=WM
        mask_label = p0_round == label
        mean_CGW.append(brain_vals[mask_label].mean())
    del p0_round, brain_vals, mask_label

    # Estimate image quality measures at native acquisition resolution.
    # CAT12 reads the ORIGINAL file (varargin{2}); both branches that would use
    # processed data are permanently disabled with "if 0", because the measures
    # have to describe the acquisition, not the pipeline output.  We therefore
    # pass ``t1_raw`` — same grid as ``t1`` but before SANLM denoising, which
    # otherwise removes exactly the high-frequency component NCR measures and
    # compresses the rating scale (a 9 % noise scan would rate like a 1 % one).
    # The bias field is *not* removed here either: estimate_qa approximates and
    # divides it out itself (cat_vol_approx, cat_vol_qa201901x.m:293-298) and
    # reports its strength as ICR, which a pre-corrected input would void.
    t1_qa = t1_raw if t1_raw is not None else t1
    vx_vol_orig = np.array(t1_qa.header.get_zooms()[:3], dtype=np.float64)
    p0_native = F.grid_sample(
        nifti_to_tensor(p0_large)[None, None],
        grid_native,
        align_corners=INTERP_KWARGS["align_corners"],
    )[0, 0].numpy()
    # t1 has negative-diagonal affine after align_brain (do_flip=0); grid_native
    # produces p0_native in as_closest_canonical space (positive/RAS axes).
    # Must canonicalise t1 the same way so tissue masks align with intensities.
    t1_canonical = nib.as_closest_canonical(t1_qa).get_fdata().astype(np.float32)
    qa_result = estimate_qa(
        p0_native,
        t1_canonical,
        vx_vol_orig,
        vx_vol_orig,
    )

    # Prepare dictionary
    summary = {
        "vol_CGW": {
            "value": [smart_round(x) for x in vol_CGW],
            "desc": "Tissue volumes in mL (CSF, GM, WM incl. WMH)",
        },
        "vol_rel_CGW": {
            "value": [smart_round(x) for x in vol_rel_CGW],
            "desc": "Relative tissue volumes ([CSF, GM, WM incl. WMH]/TIV)",
        },
        "mean_CGW": {
            "value": [smart_round(x) for x in mean_CGW],
            "desc": "Mean intensity per tissue (p0 labels 1-3)",
        },
        "vol_tiv": {
            "value": smart_round(vol_tiv),
            "desc": "Total intracranial volume in mL (CSF+GM+WM incl. WMH)",
        },
    }

    if with_lesions:
        summary |= {
            "vol_WMH": {
                "value": vol_wmh,
                "desc": "WMH",
            },
            "WMH_rel_WM": {
                "value": smart_round(wmh_rel_to_wm),
                "desc": "WMH load relative to WM incl. WMH",
            },
        }

    # Write to JSON file
    summary |= qa_result
    report_name = names.native.get("Report_file", "")
    with open(f"{opts.report_dir}/{report_name}", "w") as f:
        json.dump(summary, f, indent=2)


def _save_atlas_rois(
    prep: Preprocess,
    opts: OutputOptions,
    names: _OutputNames,
    t1: nib.Nifti1Image,
    affine,
    warp_yx: nib.Nifti1Image,
    p1_large: nib.Nifti1Image,
    p2_large: nib.Nifti1Image,
    p3_large: nib.Nifti1Image,
    wj_affine: pd.Series,
) -> None:
    """Write the regional tissue volumes of all requested atlases to one JSON file."""
    output_atlas = prep.run_atlas_register(
        t1, affine, warp_yx, p1_large, p2_large, p3_large, opts.atlas_list, wj_affine
    )

    # Convert each DataFrame to a list of dicts:
    atlas_json = {
        key.removesuffix("_volumes"): df.to_dict(orient="records")
        for key, df in output_atlas.items()
    }

    # Write to a single JSON file:
    atlas_name = names.native.get("Atlas_ROI", "")
    with open(f"{opts.label_dir}/{atlas_name}", "w") as f:
        json.dump(atlas_json, f, indent=2)


def _save_warped_maps(opts: OutputOptions, names: _OutputNames, output_reg) -> None:
    """Write the warped (wp) and modulated warped (mwp) GM and WM maps.

    ``run_warp_register`` returns no warped CSF map, so ``--csf`` adds nothing
    here.
    """
    if opts.save_mwp:
        nib.save(
            output_reg["mwp1"],
            f"{opts.mri_dir}/{names.warped_modulated.get('GM_volume', '')}",
        )
        nib.save(
            output_reg["mwp2"],
            f"{opts.mri_dir}/{names.warped_modulated.get('WM_volume', '')}",
        )
    if opts.save_wp:
        nib.save(
            output_reg["wp1"], f"{opts.mri_dir}/{names.warped.get('GM_volume', '')}"
        )
        nib.save(
            output_reg["wp2"], f"{opts.mri_dir}/{names.warped.get('WM_volume', '')}"
        )


def _save_deformations(
    opts: OutputOptions,
    names: _OutputNames,
    warp_xy: nib.Nifti1Image,
    warp_yx: nib.Nifti1Image,
    affine,
    mask: nib.Nifti1Image,
) -> None:
    """Write the T1w<->MNI deformations: ITK composites and/or the SPM y_ field."""
    mri_dir = opts.mri_dir
    native = names.native

    if opts.save_fmriprep or opts.save_h5:
        # save deformation as fMRIPrep-compatible h5-file.  ``Def_h5_volume``
        # is the T1w-to-MNI direction (CAT12's ``y_``) and is built from
        # warp_xy, which maps template points back onto the subject;
        # ``invDef_h5_volume`` is the opposite direction, from warp_yx.
        def_h5_name = native.get("Def_h5_volume", "")
        save_deformation_h5(warp_xy, affine, mask, f"{mri_dir}/{def_h5_name}")
        invdef_h5_name = native.get("invDef_h5_volume", "")
        save_deformation_h5(
            warp_yx, affine, mask, f"{mri_dir}/{invdef_h5_name}", inverse=True
        )

        # The same pair retargeted at MNI152NLin6Asym, which fMRIPrep adds
        # to its normalisation targets for --cifti-output and would
        # otherwise spend a full ANTs registration computing.  The fixed
        # 2009cAsym<->6Asym warp is composed into the stored field, so
        # these stay two-element composites like the pair above.
        for code, disp_name, is_inverse in (
            ("Def6_h5_volume",
             "tpl-MNI152NLin6Asym_to-MNI152NLin2009cAsym_desc-disp_xfm", False),
            ("invDef6_h5_volume",
             "tpl-MNI152NLin2009cAsym_to-MNI152NLin6Asym_desc-disp_xfm", True),
        ):
            save_deformation_h5(
                warp_yx if is_inverse else warp_xy,
                affine,
                mask,
                f"{mri_dir}/{native.get(code, '')}",
                inverse=is_inverse,
                template_displacement=nib.load(resolve_template_file(disp_name, ".nii.gz")),
            )

    # save deformation as nifti-file
    if not opts.save_fmriprep:
        def_name = native.get("Def_volume", "")
        save_deformation_spm(warp_xy, affine, mask, f"{mri_dir}/{def_name}")


def _save_fmriprep_extras(
    opts: OutputOptions,
    names: _OutputNames,
    p0_large: nib.Nifti1Image,
    mask: nib.Nifti1Image,
    grid_native,
) -> None:
    """Write the fMRIPrep-only outputs: fsnative transforms, dseg, mask, sidecars."""
    mri_dir = opts.mri_dir
    native = names.native

    # T1w <-> fsnative.  T1Prep reconstructs its surfaces directly on
    # the preprocessed T1w grid and has no separate FreeSurfer
    # conformed space, so both directions are the identity.  (This is
    # not the MNI affine: that one lives in the composites above, and
    # is a normalised grid transform rather than a millimetre one.)
    affine_txt_name = native.get("Affine_txt_volume", "")
    save_affine_itk_txt(np.eye(4), f"{mri_dir}/{affine_txt_name}")
    invaffine_txt_name = native.get("invAffine_txt_volume", "")
    save_affine_itk_txt(np.eye(4), f"{mri_dir}/{invaffine_txt_name}")

    # Save dseg in native space and reorder tissue class intensities
    dseg_value = np.round(p0_large.get_fdata().copy())
    ind_CSF = dseg_value == 1
    ind_GM = dseg_value == 2
    ind_WM = dseg_value == 3
    dseg_value[ind_CSF] = 3
    dseg_value[ind_GM] = 1
    dseg_value[ind_WM] = 2
    # Labels are sampled at the nearest 0.5 mm voxel and saved as integers:
    # interpolated, 1 (CSF) and 3 (WM) met through 2 at the pial surface, and
    # the uint8 header scaled the values, so no voxel was exactly 1, 2 or 3
    # and the mask was never exactly 1 -- fMRIPrep compares them by value
    dseg_large = nib.Nifti1Image(dseg_value, p0_large.affine, p0_large.header)
    dseg_name = native.get("dseg_volume", "")
    resample_and_save_nifti(
        dseg_large,
        grid_native,
        mask.affine,
        mask.header,
        f"{mri_dir}/{dseg_name}",
        nearest=True,
        dtype=np.uint8,
    )

    # The brain mask: every labelled voxel
    mask_large = nib.Nifti1Image(
        (dseg_value > 0).astype(np.float32), p0_large.affine, p0_large.header
    )
    mask_name = native.get("mask_volume", "")
    resample_and_save_nifti(
        mask_large,
        grid_native,
        mask.affine,
        mask.header,
        f"{mri_dir}/{mask_name}",
        nearest=True,
        dtype=np.uint8,
    )

    # BIDS bookkeeping.  PyBIDS ignores a derivatives tree without a
    # dataset description, and the specification requires ``Type`` on
    # every mask, so without these fMRIPrep cannot see any of the
    # files above and recomputes them.
    raw_sources = [os.path.abspath(opts.t1_name)] if opts.t1_name else None
    write_dataset_description(mri_dir)
    write_sidecar(f"{mri_dir}/{mask_name}", Type="Brain", RawSources=raw_sources)
    write_sidecar(
        f"{mri_dir}/{native.get('mT1_volume', '')}",
        SkullStripped=False,
        RawSources=raw_sources,
    )
    write_sidecar(
        f"{mri_dir}/{native.get('skullstripped_volume', '')}",
        SkullStripped=True,
        RawSources=raw_sources,
    )


def _report_euler_numbers(report_path: str, lh: np.ndarray, rh: np.ndarray) -> None:
    """Add the hemispheres' Euler numbers at the GM/WM boundary to the report."""
    euler_lh = compute_euler_number(lh, threshold=2.5)
    euler_rh = compute_euler_number(rh, threshold=2.5)
    EC_abs = abs(euler_lh - 2) + abs(euler_rh - 2)

    if os.path.exists(report_path):
        with open(report_path, "r") as f:
            report_data = json.load(f)
    else:
        report_data = {}
    qa = report_data.setdefault("qualitymeasures", {})
    qa["euler_lh"] = {
        "value": euler_lh,
        "desc": (
            "Euler number of left hemisphere "
            "(ideal = 2; values closer to 2 indicate less topological defects)"
        ),
    }
    qa["euler_rh"] = {
        "value": euler_rh,
        "desc": (
            "Euler number of right hemisphere "
            "(ideal = 2; values closer to 2 indicate less topological defects)"
        ),
    }
    qa["EC_abs"] = {
        "value": EC_abs,
        "desc": (
            "Absolute Euler number for both hemispheres "
            "(absolute difference to ideal Euler number of 2; ideal = 0; "
            "larger values indicate more topological defects)"
        ),
    }
    with open(report_path, "w") as f:
        json.dump(report_data, f, indent=2)


def _save_hemispheres(
    opts: OutputOptions,
    names: _OutputNames,
    t1: nib.Nifti1Image,
    affine,
    p0_large: nib.Nifti1Image,
    warp_yx: nib.Nifti1Image,
    mask: nib.Nifti1Image,
    grid_native,
    grid_target_res,
    affine_resamp,
    header_resamp,
    device,
    verbose: bool,
    count: int,
    end_count: int,
) -> None:
    """Write the hemisphere label maps that surface extraction starts from.

    Also writes the fMRIPrep ribbon mask and adds the hemispheres' Euler
    numbers to the report.
    """
    mri_dir = opts.mri_dir

    if verbose:
        count = shell_progress(count, end_count,
            "Atlas creation               ")
    atlas = get_atlas(
        t1,
        affine,
        p0_large.header,
        p0_large.affine,
        "IBSR",
        warp_yx,
        device,
        is_label_atlas=True,
    )
    # Locates the cortex the fills in ``get_partition`` must spare;
    # IBSR has no cortical parcellation to do that with.
    guard_atlas = get_atlas(
        t1,
        affine,
        p0_large.header,
        p0_large.affine,
        "Neuromorphometrics",
        warp_yx,
        device,
        is_label_atlas=True,
    )

    lh, rh = get_partition(p0_large, atlas, guard_atlas)
    del guard_atlas

    if opts.save_fmriprep:
        # Get the ribbon mask using lh and rh and masking GM
        ribbon_value = lh + rh
        ribbon_value = (ribbon_value > 2.5) & (ribbon_value < 3.5)
        ribbon_large = nib.Nifti1Image(ribbon_value, p0_large.affine, p0_large.header)
        ribbon_name = names.native.get("ribbon_volume", "")
        resample_and_save_nifti(
            ribbon_large,
            grid_native,
            mask.affine,
            mask.header,
            f"{mri_dir}/{ribbon_name}",
            round=True,
            dtype=np.uint8,
        )
        write_sidecar(f"{mri_dir}/{ribbon_name}", Type="ROI")

    report_name = names.native.get("Report_file", "")
    _report_euler_numbers(f"{opts.report_dir}/{report_name}", lh, rh)

    if verbose:
        count = shell_progress(count, end_count,
            "Resampling                   ")

    # The hemisphere labels go onto a 0.5 mm grid from a 0.5 mm source,
    # so this is a pure reslice at matched resolution -- the case where
    # the trilinear kernel blurs most.  Surface extraction thresholds
    # these maps at the GM/WM level, and trilinear displaces that
    # boundary by ~61 um (median, against a quintic reference) against
    # ~17 um for the B-spline.  ``clip_overshoot`` removes the ringing
    # the spline introduces at the sharp label edges, keeping the values
    # inside the [1, 3] range ``get_partition`` produces.
    grid = grid_target_res() if callable(grid_target_res) else grid_target_res
    for hemi, side_names in ((lh, names.left), (rh, names.right)):
        resample_and_save_nifti(
            nib.Nifti1Image(hemi, p0_large.affine, p0_large.header),
            grid,
            affine_resamp,
            header_resamp,
            f"{mri_dir}/{side_names.get('Hemi_volume', '')}",
            True,
            True,
            bspline=True,
            clip_overshoot=True,
        )


def _target_res_grid(inv_affine, native, header_resamp, affine_resamp):
    """Sampling grid of the 0.5 mm lattice of :func:`get_resampled_header`.

    ``inv_affine`` takes normalised coordinates on the lattice of the scan
    (``native``) to those on the working grid.  The voxels of the 0.5 mm
    lattice first have to be placed on that of the scan, where their header
    puts them.
    """
    shape = [int(n) for n in header_resamp["dim"][1:4]]
    to_native = lattice_transform(
        affine_resamp, shape, native.affine, native.shape[:3]
    )
    return F.affine_grid(
        (inv_affine @ torch.from_numpy(to_native).float())[None, :3],
        [1, 3, *shape],
        align_corners=True,
    )


def save_results(
    prep: Preprocess,
    opts: OutputOptions,
    *,
    t1: nib.Nifti1Image,
    t1_raw,
    affine,
    p0_large: nib.Nifti1Image,
    p1_large: nib.Nifti1Image,
    p2_large: nib.Nifti1Image,
    p3_large: nib.Nifti1Image,
    wmh_large,
    discrepancy_large,
    brain_large: nib.Nifti1Image,
    mask: nib.Nifti1Image,
    grid_native,
    grid_target_res,
    affine_resamp,
    header_resamp,
    warp_template: nib.Nifti1Image,
    wj_affine: pd.Series,
    device,
    verbose: bool,
    count: int,
    end_count: int,
) -> None:
    """Save segmentation and atlas results to disk.

    ``wj_affine`` turns volumes on the 0.5 mm working grid into native ones
    and modulates the maps warped on the 1.5 mm template grid.

    Writes the affine-registered tissue maps, the native-space outputs and the
    volume/QA report.  If any requested output needs the non-linear
    registration (``opts.needs_warp``), it then runs the warp and writes the
    atlas ROI volumes, the warped maps, the deformation fields, the fMRIPrep
    extras and the hemisphere label maps.
    """
    names = _output_names(opts)

    # Get affine segmentations: saved as rp*, and the input of the warp
    p1_affine = p2_affine = p3_affine = None
    if opts.save_rp or opts.needs_warp:
        p1_affine = _to_template_space(p1_large, warp_template)
        p2_affine = _to_template_space(p2_large, warp_template)
        if opts.save_csf and opts.save_rp:
            p3_affine = _to_template_space(p3_large, warp_template)

    # Save affine registered data
    if opts.save_rp:
        nib.save(p1_affine, f"{opts.mri_dir}/{names.affine.get('GM_volume', '')}")
        nib.save(p2_affine, f"{opts.mri_dir}/{names.affine.get('WM_volume', '')}")
        if opts.save_csf:
            nib.save(
                p3_affine, f"{opts.mri_dir}/{names.affine.get('CSF_volume', '')}"
            )

    _save_native_outputs(
        opts, names, t1, p0_large, p1_large, p2_large, p3_large,
        wmh_large, discrepancy_large, brain_large, mask, grid_native,
    )
    _write_volume_report(
        opts, names, t1, t1_raw, p0_large, p1_large, p2_large, p3_large,
        wmh_large, brain_large, grid_native, wj_affine,
    )

    if not opts.needs_warp:
        return

    if verbose:
        count = shell_progress(count, end_count,
            "Geodesic shooting            ")
    # fMRIPrep moves data and labels with the deformation and does not
    # modulate with it: the setting with the better label accuracy
    shoot_options = SHOOT_SETTINGS_FMRIPREP if opts.save_fmriprep else {}
    output_reg = prep.run_warp_register(p1_affine, p2_affine, wj_affine, **shoot_options)
    warp_yx = output_reg["warp_yx"]
    warp_xy = output_reg["warp_xy"]

    if opts.atlas_list is not None:
        _save_atlas_rois(
            prep, opts, names, t1, affine, warp_yx,
            p1_large, p2_large, p3_large, wj_affine,
        )
    _save_warped_maps(opts, names, output_reg)
    _save_deformations(opts, names, warp_xy, warp_yx, affine, mask)
    if opts.save_fmriprep:
        _save_fmriprep_extras(opts, names, p0_large, mask, grid_native)

    # Save hemispheric partition for surface estimation
    if opts.save_hemilabel or opts.save_fmriprep:
        _save_hemispheres(
            opts, names, t1, affine, p0_large, warp_yx, mask, grid_native,
            grid_target_res, affine_resamp, header_resamp, device,
            verbose, count, end_count,
        )


def setup_determinism(seed: int) -> None:
    """Seed every generator and make PyTorch deterministic where it can be.

    Strict ``use_deterministic_algorithms(True)`` made CUDA runs abort: cuBLAS
    is only reproducible with a fixed workspace (``CUBLAS_WORKSPACE_CONFIG``,
    read at its first call), and the backward of ``grid_sample`` and
    ``interpolate`` -- torchreg's affine registration -- has no deterministic
    CUDA kernel and raises.  With ``warn_only`` every deterministic kernel is
    still chosen and those few ops warn instead.

    On the CPU, and on MPS with the registrations on the CPU (the default),
    the setting changes no output: IXI199 runs with and without it are
    byte-identical (torch 2.15).  It does cost time in two places, both
    undone here.  Linear interpolation on an accelerator goes through a slow
    decomposition, which :func:`_device.interpolate` avoids; only torchreg's
    own calls keep it, on MPS when ``T1PREP_DEVICE=mps`` asks for that.  And
    every ``torch.empty`` is first filled with NaN, which made the CPU
    segmentation ~15 s slower.  T1Prep reads no uninitialized memory -- the
    NaN would have reached the outputs -- so that fill is switched off.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.backends.cudnn.benchmark = False


def run_segment():
    """Run the full segmentation workflow."""

    args = parse_arguments()
    use_unified = args.unified_seg

    # An unknown or uninstalled network backend (--nn-backend), a cat-surf
    # without the unified segmentation (--unified-seg) or templates
    # that cannot be downloaded are a setting, not a crash: one line, before
    # any work and before crash reporting.  The unified segmentation runs no
    # network, so the backend does not matter.
    try:
        prepare_template_files(MNI_FOLDER)
        if use_unified:
            unified_seg.check_available()
        else:
            get_backend()
    except (ValueError, RuntimeError) as exc:
        sys.exit(f"ERROR: {exc}")

    setup_determinism(args.seed)

    # Output locations and the optional outputs to write
    opts = OutputOptions.from_args(args)
    t1_name = opts.t1_name
    mri_dir, out_name, ext = opts.mri_dir, opts.out_name, opts.ext

    # Processing options
    use_amap = args.amap
    vessel = args.vessel
    verbose = args.verbose
    debug = args.debug
    skullstrip_only = args.skullstrip_only
    skip_skullstrip = args.skip_skullstrip

    # Check for GPU support
    device, no_gpu = resolve_device()

    # Report a crash of this run, unless telemetry is switched off: the
    # exception type and code location only, no paths (see _telemetry)
    init_crash_reporting()

    # Set processing parameters
    target_res = np.array([0.5] * 3)  # Target resolution for resampling
    count = 1
    end_count = args.count

    # Track running time
    start = time.perf_counter()
    t1 = nib.load(t1_name)

    # Ensure required model files are available (--unified-seg runs no
    # network)
    if not use_unified:
        prepare_model_files()

    # Preprocess volume and create preprocess object
    t1, t1_raw, prep, ras_affine = preprocess_input(t1, no_gpu, use_amap)

    # Step 1: Skull-stripping (or skip).  With --unified-seg the brain mask
    # comes out of the unified segmentation, which also gives the affine
    # registration and the label map of steps 3 and 4.
    segmentation_info = None
    if use_unified:
        (brain, mask, affine, brain_large, p0_large, segmentation_info,
         count) = unified_segmentation(
            t1, t1_raw, prep.affine_template, skip_skullstrip, verbose, debug,
            count, end_count,
        )
    elif skip_skullstrip:
        if verbose:
            count = shell_progress(count, end_count,
                "Skull-stripping              ")
        brain = t1
        mask = mask_from_skullstripped(brain)
    else:
        brain, mask, count = skull_strip(prep, t1, verbose, count, end_count)

    if skullstrip_only:
        save_skullstrip_only_outputs(
            brain, mask, opts.use_bids, mri_dir, out_name, ext)
        return

    if not use_unified:
        # Step 2: Initial bias-correction that is beneficial for strong signal
        # inhomogeneities (i.e. 7T data).  The fit subsamples every 5th voxel and
        # median-filters with an even size, so it is run in RAS storage order as
        # well: otherwise the storage order of the scan changed the result.
        brain = in_ras_storage(brain, correct_bias_field)

        # Step 3: Affine registration
        affine, brain_large, mask_large, affine_loss, count = affine_register(
            prep, brain, mask, verbose, count, end_count
        )

    # Ensure that minimum of brain is not negative (which can happen after B-spline interpolation)
    brain_value = brain_large.get_fdata().copy()
    mask_value = box_close(brain_value > 0.0, 7)
    min_brain = np.min(brain_value)
    if min_brain < 0:
        brain_value -= min_brain
    brain_value[~mask_value] = 0
    brain_large = nib.Nifti1Image(brain_value, brain_large.affine, brain_large.header)
    del brain_value, mask_value  # the image owns the array now

    # Step 4: Segmentation
    if not use_unified:
        if verbose:
            count = shell_progress(
                count, end_count, "DeepMriPrep segmentation     ")
        output_seg = prep.run_segment_brain(brain_large, mask_large)
        p0_large = output_seg["p0_large"]
        del output_seg, mask_large

    # Due to B-spline interpolation we have to change values below zero
    p0_value = p0_large.get_fdata(caching="unchanged")  # no float64 cache
    if np.min(p0_value) < 0:
        p0_value[p0_value < 0] = 0
        p0_large = nib.Nifti1Image(p0_value, p0_large.affine, p0_large.header)

    mask_large_value = p0_value > 1E-3
    del p0_value
        
    # Prepare for resampling
    header_resamp, affine_resamp = get_resampled_header(
        brain.header, brain.affine, target_res
    )
    inv_affine = torch.linalg.inv(torch.from_numpy(affine.values).float())

    # ~1 GB for a 0.5 mm native grid and needed only by _save_hemispheres, so
    # it is built there, on demand, and freed right after.
    def grid_target_res():
        return _target_res_grid(inv_affine, brain, header_resamp, affine_resamp)
    shape = nib.as_closest_canonical(mask).shape
    grid_native = F.affine_grid(
        inv_affine[None, :3],
        [1, 3, *shape],
        align_corners=INTERP_KWARGS["align_corners"],
    )

    # Correct bias using label from deepmriprep
    brain_large = correct_bias_field(brain_large, p0_large)

    # Dura the skull-strip left outside the CSF.  It is cleared from the image,
    # the label and the mask the final label is cut with, before LAS, AMAP, the
    # vessel correction and nogm see it.  See t1prep.dura.
    brain_large, p0_large, dura_large = remove_dura(
        brain_large, p0_large, verbose=bool(verbose and debug)
    )
    if dura_large is not None:
        mask_large_value &= ~dura_large
        if debug:
            nib.save(
                nib.Nifti1Image(dura_large.astype(np.uint8), p0_large.affine),
                f"{mri_dir}/{out_name}_dura_large.{ext}",
            )
        del dura_large

    # Only the lesion / AMAP path reads the unrefined label
    p0_large_orig = p0_large if (use_amap or opts.save_lesions) else None

    # Regions the vessel correction must not touch, and the MRA-derived
    # spatial prior.  Both only depend on the grid, so they are built once
    # here and reused by the post-segmentation cleanup further down.
    if vessel > 0:
        protect = protected_regions(p0_large.affine, p0_large.shape, device)
        try:
            bv_prior = blood_vessel_prior(
                p0_large.affine, p0_large.shape, device=device
            )
        except (FileNotFoundError, OSError) as exc:
            if verbose:
                print(f"Blood vessel prior unavailable ({exc}); continuing without it")
            bv_prior = None
    else:
        protect, bv_prior = None, None

    if use_amap:
        if verbose:
            count = shell_progress(count, end_count,
                "Amap segmentation            ")
        brain_large, p0_large = run_amap_segmentation(
            p0_large,
            brain_large,
            mri_dir,
            out_name,
            ext,
            verbose,
            debug,
            vessel=vessel,
            protect=protect,
            bv_prior=bv_prior,
            device=device,
        )
    else:
        brain_large = apply_LAS(brain_large, p0_large, verbose=bool(verbose and debug))

        # The deepmriprep path derives p1/p2/p3 from p0_large in
        # run_segment_nogm_conventional below, so the correction has to land
        # before that call for the vessel removal to reach the tissue maps at
        # all.
        if vessel > 0:
            brain_large, p0_large = apply_blood_vessel_correction(
                brain_large,
                p0_large,
                strength=vessel,
                protect=protect,
                bv_prior=bv_prior,
                device=device,
                verbose=bool(verbose and debug),
                mri_dir=mri_dir,
                out_name=out_name,
                ext=ext,
            )

    protect = bv_prior = None  # not needed from here on

    if debug:
        nib.save(brain_large, f"{mri_dir}/{out_name}_brain_large_tmp.{ext}")
        nib.save(p0_large, f"{mri_dir}/{out_name}_seg_large.{ext}")

    # Hoisted above the segmentation branch: the default nogm rule needs
    # it to express its volumes in native space, and nothing here depends on
    # the tissue maps it is computed alongside.
    warp_template = prep.warp_template
    # Native volume per template volume.  The affine maps normalised
    # coordinates of the 0.5 mm affine template (align_corners: -1 and +1 are
    # the corner voxel centres).  deepmriprep's nifti_volume used the
    # edge-to-edge box instead: +0.3 to +1.8% on every absolute volume and
    # ROI, depending on the matrix size.  The working grid and the 1.5 mm
    # warp grid share their corner centres (_working_grid_template), so the
    # same factor converts the volumes on the working grid and modulates the
    # maps warped on the template grid.
    wj_affine = (
        np.linalg.det(affine.values)
        * centre_extent_volume(t1)
        / centre_extent_volume(prep.affine_template)
    )

    if use_amap:
        # Load Amap label
        p1_large = nib.load(f"{mri_dir}/{out_name}_brain_large_label-GM_probseg.{ext}")
        p2_large = nib.load(f"{mri_dir}/{out_name}_brain_large_label-WM_probseg.{ext}")
        p3_large = nib.load(f"{mri_dir}/{out_name}_brain_large_label-CSF_probseg.{ext}")
    else:
        # Atlas-and-geometry equivalent of deepmriprep's nogm model.  Measured
        # on a 0.5 mm subject: 5.5 s / 2.0 GB against 43.8 s / 5.6 GB, agreeing
        # with the model at Dice 0.74.  See t1prep.nogm.
        if verbose:
            count = shell_progress(
                count, end_count,
                    "Remove non-cortical GM"
            )
        # No device argument: the rule is numpy/scipy throughout and its
        # one torch op is a nearest-neighbour atlas sample, which an
        # accelerator would only round-trip.  MPS has no
        # ``grid_sampler_3d`` kernel, so routing it there additionally
        # depends on PYTORCH_ENABLE_MPS_FALLBACK to land back on the CPU.
        output_nogm = run_segment_nogm_conventional(
            p0_large,
            wj_affine=wj_affine,
            verbose=bool(verbose and debug),
        )

        # Load probability maps for GM, WM, CSF
        p1_large = output_nogm["p1_large"]
        p2_large = output_nogm["p2_large"]
        p3_large = output_nogm["p3_large"]

    if use_amap or opts.save_lesions:
        (
            p1_large,
            p2_large,
            p3_large,
            discrepancy_large,
            wmh_value,
            ind_wmh,
        ) = handle_lesions(
            t1,
            affine,
            brain_large,
            p0_large,
            p0_large_orig,
            p1_large,
            p2_large,
            p3_large,
            use_amap,
            device,
            full_discrepancy=debug,
        )
    else:
        discrepancy_large = None

    wj_affine = pd.Series([wj_affine])

    # Rebuild the label from the (possibly lesion-corrected) tissue maps.
    gm, wm, csf = normalize_to_sum1(
        p1_large.get_fdata(caching="unchanged"),
        p2_large.get_fdata(caching="unchanged"),
        p3_large.get_fdata(caching="unchanged"),
    )
    p0_large = nib.Nifti1Image(
        csf + 2 * gm + 3 * wm, p0_large.affine, p0_large.header
    )
    del gm, wm, csf

    # We have to apply the initial mask again to the label
    p0_value = p0_large.get_fdata().copy()
    p0_value[mask_large_value == 0] = 0
    p0_large = nib.Nifti1Image(p0_value, p0_large.affine, p0_large.header)
    del mask_large_value

    if use_amap or opts.save_lesions:
        p0_value = p0_large.get_fdata().copy()
        np.clip(p0_value, 0, 3, out=p0_value)
        p0_value[ind_wmh] += wmh_value[ind_wmh]
        np.clip(p0_value, 0, 4, out=p0_value)
        # These maps live on the working ("large") grid, so they keep that
        # grid's affine.  Stamping the native image resampled to ``target_res``
        # on them instead put ``p0_large`` ~180 mm off in world space, and
        # ``get_atlas`` places the atlas from exactly that affine -- the
        # hemisphere atlas then landed outside the volume, so ``get_partition``
        # returned empty hemispheres and the crop below had nothing to crop to.
        p0_affine, p0_header = p0_large.affine, p0_large.header
        p0_large = nib.Nifti1Image(p0_value, p0_affine, p0_header)
        wmh_large = nib.Nifti1Image(wmh_value, p0_affine, p0_header)
    else:
        wmh_large = None

    save_results(
        prep,
        opts,
        t1=t1,
        t1_raw=t1_raw,
        affine=affine,
        p0_large=p0_large,
        p1_large=p1_large,
        p2_large=p2_large,
        p3_large=p3_large,
        wmh_large=wmh_large,
        discrepancy_large=discrepancy_large,
        brain_large=brain_large,
        mask=mask,
        grid_native=grid_native,
        grid_target_res=grid_target_res,
        affine_resamp=affine_resamp,
        header_resamp=header_resamp,
        warp_template=warp_template,
        wj_affine=wj_affine,
        device=device,
        verbose=verbose,
        count=count,
        end_count=end_count,
    )

    final_cleanup(mri_dir, out_name, ext, use_amap, opts.save_lesions, debug)

    # Write to log file
    end = time.perf_counter()
    text = f"Execution time of volume pipeline: {end - start:.1f}s.\n"
    code_vars = get_filenames(opts.use_bids, out_name, "", "", "", ext)
    log_name = code_vars.get("Log_file", "")
    with open(f"{opts.report_dir}/{log_name}", "a") as f:
        f.write(text)

    write_t1prep_report(
        opts.report_dir, out_name, opts.use_bids, t1_name,
        segmentation=segmentation_info,
    )


if __name__ == "__main__":
    # Quiet logs for the pipeline step; never at import, where the filter
    # would silence the warnings of the whole host process
    warnings.filterwarnings("ignore")
    run_segment()

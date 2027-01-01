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

import argparse
import json
import random
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import cat_surf
import nibabel as nib
import numpy as np
import torch

from . import _segmentation as segmentation
from ._atlas import resolve_atlas
from ._telemetry import init_crash_reporting
from .bids_derivatives import write_dataset_description, write_sidecar
from .nn.backends import get_backend
from .nn.models import prepare_model_files
from .nn.networks import Networks
from .report import write_t1prep_report
from .templates import MNI_FOLDER, prepare_template_files
from .transforms import save_affine_itk_txt, save_deformation_h5, save_deformation_spm
from .utils import align_brain, get_filenames, progress_bar, smart_round

ROOT_PATH = Path(__file__).resolve().parents[2]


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
    parser.add_argument(
        "--name", type=str, default="",
        help="Name of the outputs. Default: that of the input without .nii or .nii.gz",
    )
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
            "Save the outputs fMRIPrep reads; the deformation fields are then "
            "ANTs/ITK-compatible HDF5 (.h5) files instead of NIfTI."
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
        "--debug", action="store_true", help="With --verbose, print what libCAT's stages do."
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


def load_scan(path: str) -> nib.Nifti1Image:
    """The scan at *path* as float32, with its axes in the order x, y, z."""
    image = nib.load(path)
    data, affine, header, _ = align_brain(
        np.squeeze(image.get_fdata(dtype=np.float32)), image.affine, image.header,
        np.eye(4), do_flip=0,
    )
    header.set_data_dtype(np.float32)
    return nib.Nifti1Image(segmentation.finite(data), affine, header)


def save_skullstrip_only_outputs(
    brain: nib.Nifti1Image,
    mask: nib.Nifti1Image,
    use_bids: bool,
    mri_dir: str,
    out_name: str,
    ext: str,
) -> None:
    """Save the skull-stripped image and the brain mask into the output folder.

    Args:
        brain: The skull-stripped image.
        mask: The brain mask on its grid, 0 and 1 in uint8.
        use_bids: Name the files by the BIDS convention.
        mri_dir: Output folder.
        out_name: Name of the subject.
        ext: ``nii`` or ``nii.gz``.
    """
    names = get_filenames(use_bids, out_name, "", "", "", ext)
    os.makedirs(mri_dir, exist_ok=True)
    nib.save(brain, f"{mri_dir}/{names['skullstripped_volume']}")
    nib.save(mask, f"{mri_dir}/{names['mask_volume']}")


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
    atlases: tuple

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "OutputOptions":
        """Collect the output settings from :func:`parse_arguments`."""
        out_name = args.name or re.sub(r"\.nii(\.gz)?$", "", os.path.basename(args.input))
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
            atlases=tuple(name for name in (x.strip(" '") for x in args.atlas.split(",")) if name),
        )

    @property
    def save_deformation(self) -> bool:
        """Whether an output lies in the space of the templates, or needs it."""
        return bool(
            self.save_hemilabel or self.save_mwp or self.save_wp or self.save_fmriprep
            or self.save_h5 or self.atlases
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


def _wm_level(image, label):
    """Median intensity where the label map says pure white matter (arrays)."""
    samples = image[np.abs(label - 3) < 0.1]
    if samples.size == 0:
        raise ValueError(
            "Cannot scale to WM = 1: the label map has no pure WM voxels"
        )
    level = float(np.median(samples))
    if not np.isfinite(level) or level <= 0:
        raise ValueError(
            "Cannot scale to WM = 1: WM intensity must be finite and positive"
        )
    return level


def _save_native_outputs(opts: OutputOptions, names: _OutputNames, seg) -> None:
    """Write the label, the normalised T1w and the tissue maps on the grid of the scan."""

    def save(image, code):
        nib.save(image, f"{opts.mri_dir}/{names.native[code]}")

    save(seg.image(seg.label), "Label_volume")
    if opts.save_fmriprep:
        # fMRIPrep's ``desc-preproc_T1w`` keeps the skull, and it coregisters
        # BOLD against it: the bias field goes on over scalp and skull, WM is
        # 1.  float32, because the scalp reaches ~5x the intensity of WM.
        head = seg.denoised * cat_surf.vol_bias_from_label(
            seg.denoised, seg.label, seg.t1.header.get_zooms()[:3]
        )
        save(seg.image(head / _wm_level(head, seg.label), np.float32), "mT1_volume")
        save(seg.image(seg.las), "skullstripped_volume")
    else:
        save(seg.image(seg.las), "mT1_volume")
    if opts.save_p:
        save(seg.fraction(0), "GM_volume")
        save(seg.fraction(1), "WM_volume")
        if opts.save_csf:
            save(seg.fraction(2), "CSF_volume")
    if opts.save_lesions:
        save(seg.image(seg.wmh), "WMH_volume")


#: What the report says about the measures of libCAT's ``CAT_ImageQA()``.
QUALITY = {
    "NCR": "Noise-to-Contrast Ratio (lower is better)",
    "ICR": "Inhomogeneity-to-Contrast Ratio (lower is better)",
    "contrastr": "Tissue contrast ratio (closer to 0.33 is better)",
    "res_RMS": "RMS voxel dimension in mm (lower is better)",
    "res_ECR": "Effective Contrast Resolution (lower is better)",
    "FEC": "Fast Euler Characteristic of the white matter (lower is better)",
    "IQR": "Image Quality Rating: NCR+res_RMS (1=excellent, 6=poor)",
    "SIQR": "Structural Image Quality Rating: NCR+res_RMS+res_ECR+FEC (1=excellent, 6=poor)",
}


def _measures(opts: OutputOptions, seg) -> tuple:
    """Tissue volumes and image quality, as the report has them.

    Returns:
        ``(subjectmeasures, qualitymeasures)``, each ``{name: {value, desc}}``.
    """
    volume = seg.info["volume_ml"]
    tiv = volume["TIV"]
    # The volume of WM holds the WMHs: they are labelled WM, also with AMAP
    csf_gm_wm = [volume[tissue] for tissue in ("CSF", "GM", "WM")]
    # the volume of the lesions, not the sum of their probability, which was
    # 4.7 ml short on the simulated brains
    wmh = seg.info["lesions"]["ml"] if opts.save_lesions else 0.0
    subject = {
        "vol_TIV": (smart_round(tiv), "Total intracranial volume in mL (CSF+GM+WM incl. WMH)"),
        "vol_abs_CGW": ([smart_round(v) for v in csf_gm_wm],
                        "Absolute tissue volumes in mL [CSF, GM, WM incl. WMH]"),
        "vol_rel_CGW": ([smart_round(v / tiv) for v in csf_gm_wm],
                        "Relative tissue volumes (fraction of TIV) [CSF, GM, WM incl. WMH]"),
        "vol_WMH": (wmh, "WMH volume in mL"),
        "vol_rel_WMH": (smart_round(wmh / volume["WM"]) if wmh else 0.0,
                        "WMH volume relative to WM (incl. WMH)"),
    }

    quality = {name: {**seg.info["quality"][name], "desc": QUALITY[name]} for name in QUALITY}
    if seg.lh is not None:
        # At the GM/WM boundary, before the correction of the topology
        euler = seg.info["partition"]["euler"]
        euler_desc = (
            "Euler number of {} hemisphere "
            "(ideal = 2; values closer to 2 indicate less topological defects)"
        ).format
        quality |= {
            "euler_lh": {"value": euler[0], "desc": euler_desc("left")},
            "euler_rh": {"value": euler[1], "desc": euler_desc("right")},
            "EC_abs": {
                "value": abs(euler[0] - 2) + abs(euler[1] - 2),
                "desc": (
                    "Absolute Euler number for both hemispheres "
                    "(absolute difference to ideal Euler number of 2; ideal = 0; "
                    "larger values indicate more topological defects)"
                ),
            },
        }
    return {name: {"value": value, "desc": desc} for name, (value, desc) in subject.items()}, quality


def _save_atlas_rois(opts: OutputOptions, names: _OutputNames, seg) -> None:
    """Write the regional tissue volumes of all requested atlases to one JSON file."""
    tables = {
        name: [
            {key: smart_round(v) if key.endswith("_cm3") else v for key, v in region.items()}
            for region in seg.region_volumes(resolve_atlas(name))
        ]
        for name in opts.atlases
    }
    with open(f"{opts.label_dir}/{names.native['Atlas_ROI']}", "w") as f:
        json.dump(tables, f, indent=2)


def _save_template_maps(opts: OutputOptions, names: _OutputNames, seg) -> None:
    """Write the tissue maps on the grid of the templates: rp, wp and mwp."""
    grid = segmentation.template(segmentation.TEMPLATES[0])

    def save(data, table, code, dtype):
        nib.save(
            segmentation.like(grid, data, dtype), f"{opts.mri_dir}/{table[code]}"
        )

    for tissue, code in enumerate(("GM_volume", "WM_volume", "CSF_volume")):
        if opts.save_rp and (tissue < 2 or opts.save_csf):
            save(seg.affine_map(tissue), names.affine, code, np.uint16)
        if opts.save_mwp and tissue < 2:
            save(seg.warped_map(tissue, True), names.warped_modulated, code, np.float32)
        if opts.save_wp and tissue < 2:
            save(seg.warped_map(tissue), names.warped, code, np.uint8)


def _save_deformations(opts: OutputOptions, names: _OutputNames, seg) -> None:
    """Write the T1w<->MNI deformations: ITK composites and/or the SPM y_ field."""

    def path(code):
        return f"{opts.mri_dir}/{names.native[code]}"

    if opts.save_fmriprep or opts.save_h5:
        # The same pair once more for MNI152NLin6Asym, which fMRIPrep needs
        # for --cifti-output and would otherwise spend a registration on: the
        # fixed warp between the two spaces is composed into the stored field
        there = "tpl-MNI152NLin6Asym_to-MNI152NLin2009cAsym_desc-disp_xfm"
        back = "tpl-MNI152NLin2009cAsym_to-MNI152NLin6Asym_desc-disp_xfm"
        for name, field, between in (
            ("Def", seg.deformation(), there),
            ("invDef", seg.inverse_deformation(), back),
        ):
            for code, warp in ((f"{name}_h5_volume", None), (f"{name}6_h5_volume", between)):
                save_deformation_h5(
                    *field, seg.linear, path(code), inverse=name == "invDef",
                    template_displacement=warp and segmentation.template(warp),
                )
    if not opts.save_fmriprep:
        save_deformation_spm(*seg.deformation(), path("Def_volume"))


def _save_fmriprep_extras(opts: OutputOptions, names: _OutputNames, seg) -> None:
    """Write the fMRIPrep-only outputs: fsnative transforms, dseg, masks, sidecars."""

    def path(code):
        return f"{opts.mri_dir}/{names.native[code]}"

    # T1w <-> fsnative is the identity: T1Prep makes its surfaces on the grid
    # of the T1w and has no conformed space of FreeSurfer's
    save_affine_itk_txt(np.eye(4), path("Affine_txt_volume"))
    save_affine_itk_txt(np.eye(4), path("invAffine_txt_volume"))

    # fMRIPrep numbers GM 1, WM 2 and CSF 3 and compares by value
    label = np.clip(np.round(seg.nearest_label()), 0, 3).astype(np.uint8)
    nib.save(seg.image(np.array([0, 3, 1, 2], dtype=np.uint8)[label]), path("dseg_volume"))
    nib.save(seg.image((label > 0).astype(np.uint8)), path("mask_volume"))
    if seg.lh is not None:
        nib.save(seg.image(seg.ribbon()), path("ribbon_volume"))
        write_sidecar(path("ribbon_volume"), Type="ROI")

    # PyBIDS ignores a derivatives tree without a dataset description, and the
    # specification requires ``Type`` on every mask
    sources = [os.path.abspath(opts.t1_name)] if opts.t1_name else None
    write_dataset_description(opts.mri_dir)
    write_sidecar(path("mask_volume"), Type="Brain", RawSources=sources)
    write_sidecar(path("mT1_volume"), SkullStripped=False, RawSources=sources)
    write_sidecar(path("skullstripped_volume"), SkullStripped=True, RawSources=sources)


def save_results(opts: OutputOptions, seg) -> None:
    """Write everything *opts* asks for of a :class:`t1prep._segmentation.Segmentation`."""
    names = _output_names(opts)
    _save_native_outputs(opts, names, seg)
    _save_template_maps(opts, names, seg)
    if opts.atlases:
        _save_atlas_rois(opts, names, seg)
    if opts.save_deformation:
        _save_deformations(opts, names, seg)
    if opts.save_fmriprep:
        _save_fmriprep_extras(opts, names, seg)
    if (opts.save_hemilabel or opts.save_fmriprep) and seg.lh is not None:
        for image, table in ((seg.lh, names.left), (seg.rh, names.right)):
            nib.save(image, f"{opts.mri_dir}/{table['Hemi_volume']}")


def setup_determinism(seed: int) -> None:
    """Seed every generator and make PyTorch deterministic where it can be.

    Strict ``use_deterministic_algorithms(True)`` made CUDA runs abort: cuBLAS
    is only reproducible with a fixed workspace (``CUBLAS_WORKSPACE_CONFIG``,
    read at its first call), and operations without a deterministic CUDA
    kernel raise.  With ``warn_only`` they warn instead, and every
    deterministic kernel is still chosen.

    On the CPU, and on MPS with the atlases placed on the CPU (the default),
    the setting changes no output: IXI199 runs with and without it are
    byte-identical (torch 2.15).  It does cost time in two places, both
    undone here.  Linear interpolation on an accelerator goes through a slow
    decomposition, which :func:`_device.interpolate` avoids.  And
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
    """Main function for the segmentation pipeline."""
    args = parse_arguments()

    # An unknown or uninstalled network backend (--nn-backend), an unknown atlas
    # or templates that cannot be downloaded are a setting, not a crash: one line, before
    # any work and before crash reporting.  The unified segmentation runs no
    # network, so the backend does not matter.
    opts = OutputOptions.from_args(args)
    try:
        prepare_template_files(MNI_FOLDER)
        segmentation.check_templates()
        for name in opts.atlases:
            resolve_atlas(name)
        if not args.unified_seg:
            get_backend()
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        sys.exit(f"ERROR: {exc}")

    setup_determinism(args.seed)

    # Report a crash of this run, unless telemetry is switched off: the
    # exception type and code location only, no paths (see _telemetry)
    init_crash_reporting()

    start = time.perf_counter()
    networks = None
    if not args.unified_seg:
        prepare_model_files()
        networks = Networks()
    count = 1

    def on_step(text):
        nonlocal count
        if args.verbose:
            count = shell_progress(count, args.count, text.ljust(29))

    t1 = load_scan(opts.t1_name)
    if args.skullstrip_only:
        on_step("Skull-stripping")
        images = segmentation.strip_skull(t1, networks, denoised=True)
        save_skullstrip_only_outputs(
            *images, opts.use_bids, opts.mri_dir, opts.out_name, opts.ext)
        return

    seg = segmentation.segment(
        t1,
        networks,
        amap=args.amap,
        lesions=args.lesions,
        vessels=args.vessel > 0,
        skullstripped=args.skip_skullstrip,
        fmriprep=args.save_fmriprep,
        on_step=on_step,
        verbose=args.verbose and args.debug,
    )
    save_results(opts, seg)

    text = f"Execution time of volume pipeline: {time.perf_counter() - start:.1f}s.\n"
    log_name = get_filenames(opts.use_bids, opts.out_name, "", "", "", opts.ext)["Log_file"]
    with open(f"{opts.report_dir}/{log_name}", "a") as f:
        f.write(text)
    write_t1prep_report(
        opts.report_dir, opts.out_name, opts.use_bids, opts.t1_name, *_measures(opts, seg),
        segmentation=seg.info,
    )
    if (opts.save_hemilabel or opts.save_fmriprep) and seg.lh is None:
        sys.exit(
            "ERROR: No two hemispheres were found, as after a hemispherectomy or with a very "
            "large lesion: tissue maps, volumes and report are written, but there can be no "
            "surfaces."
        )


if __name__ == "__main__":
    # Quiet logs for the pipeline step; never at import, where the filter
    # would silence the warnings of the whole host process
    warnings.filterwarnings("ignore")
    run_segment()

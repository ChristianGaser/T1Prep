from __future__ import annotations

import os
import subprocess
import nibabel as nib
import numpy as np

from cat_surf import vol_box_morph
from pathlib import Path
from typing import Optional
# The data folder and the name table live in a light module, for the
# launcher and the viewers; they stay available here under the same names.
from ._names import (  # noqa: F401
    DATA_PATH_T1PREP,
    ROOT_PATH,
    NameTable,
    _package_data_root,
    _resolve_names_tsv,
    name_file,
    output_bname,
)


def reoriented_nifti(array: np.ndarray, affine: np.ndarray, header) -> nib.Nifti1Image:
    """A RAS-ordered *array* stored back in the orientation of *affine* (deepbet, MIT).

    Results computed on the canonical grid are written with the input's own
    affine and header.
    """
    ornt_ras = [[0, 1], [1, 1], [2, 1]]
    ornt = nib.io_orientation(affine)
    ornt_inv = nib.orientations.ornt_transform(ornt_ras, ornt)
    out_header = header if isinstance(header, nib.Nifti1Header) else None
    return nib.Nifti1Image(nib.apply_orientation(array, ornt_inv), affine, out_header)

# ===========================================================================
# Progress-bar bridge (shared with surface_estimation)
# ===========================================================================

class ProgressBar:
    """Surface-estimation progress bridge with two backends.

    * **Bash backend** — when both ``bar_script`` and ``count_file`` are
      provided (the ``scripts/T1Prep`` orchestrator path), a shared count
      file synchronises updates between the two parallel hemisphere
      processes and the bash bar is invoked with the new total.
    * **Python backend** — when either piece of plumbing is missing (the
      pure-Python ``run_t1prep`` path), updates are routed through the
      in-process :func:`progress_bar` renderer so the user still sees
      step output.  The two hemispheres each run in their own subprocess;
      the caller ensures only one of them has ``show=True``.
    """

    def __init__(self, bar_script: Optional[str], end_count: int,
                 count_file: Optional[str], show: bool,
                 start_count: int = 0):
        self.bar_script = bar_script
        self.end_count = end_count
        # Always store an absolute path so os.chdir() in callers cannot
        # cause the file to resolve to a different location later.
        self.count_file = os.path.abspath(count_file) if count_file else None
        self._use_bash = bool(bar_script and count_file)
        self.show = bool(show)
        self._py_count = start_count
        if self.show and self._use_bash:
            # Unconditionally (re-)initialise the count file so that stale
            # values from previous runs never corrupt the percentage.
            Path(self.count_file).write_text(str(start_count))

    def step(self, label: str) -> None:
        if not self.show:
            return
        if self._use_bash:
            # Narrow Optional[str] -> str for the type checker; _use_bash
            # is only True when both are set.
            bar_script: str = self.bar_script  # type: ignore[assignment]
            count_file: str = self.count_file  # type: ignore[assignment]
            try:
                with open(count_file, "r+", encoding="utf-8") as fh:
                    cur = int(fh.read().strip() or "0") + 1
                    fh.seek(0)
                    fh.truncate()
                    fh.write(str(cur))
            except FileNotFoundError:
                cur = 1
                Path(count_file).write_text(str(cur))
            subprocess.run(
                [bar_script, "1", "", str(cur), str(self.end_count), label, "40"],
                check=False,
            )
        else:
            self._py_count += 1
            progress_bar(self._py_count, self.end_count, label)


codes = [
    "Hemi_volume",
    "mT1_volume",
    "GM_volume",
    "WM_volume",
    "CSF_volume",
    "WMH_volume",
    "Label_volume",
    "mask_volume",
    "dseg_volume",
    "ribbon_volume",
    "Affine_space",
    "Warp_space",
    "Warp_modulated_space",
    "Def_volume",
    "Def_h5_volume",
    "invDef_h5_volume",
    "Def6_h5_volume",
    "invDef6_h5_volume",
    "Affine_txt_volume",
    "invAffine_txt_volume",
    "Atlas_ROI",
    "Report_file",
    "Log_file",
    "skullstripped_volume",
]


#: Why these exist: a 26-connected dilation by ``n`` steps is a dilation with
#: a (2n+1)^3 box.  libCAT (``morph_box``, via ``cat_surf.vol_box_morph``) does
#: it with one sliding-window count per axis on up to four threads, so the cost
#: does not depend on ``n``: on T1Prep's 0.5 mm working grid (47M voxels) a
#: dilation takes ~18 ms where scipy's separable ``maximum_filter`` took
#: ~480 ms -- ~14 s per subject over the ~30 calls of a run -- and the erosion
#: beats ``binary_erosion`` by 13-24x.  Every result is bit-identical to the
#: ``binary_*`` call it replaces, borders included.  Any non-zero voxel counts
#: as foreground, and the result is boolean.


def box_dilate(mask, iterations: int = 1):
    """26-connected dilation, as ``binary_dilation(mask, box, iterations)``.

    Args:
        mask: 3-D array; non-zero voxels are foreground.
        iterations: Number of dilation steps.

    Returns:
        The dilated mask, bit-identical to the ``scipy.ndimage`` call.
    """
    return vol_box_morph(mask, "dilate", iterations)


def box_erode(mask, iterations: int = 1):
    """26-connected erosion, as ``binary_erosion(mask, box, iterations)``."""
    return vol_box_morph(mask, "erode", iterations)


def box_close(mask, iterations: int = 1):
    """26-connected closing, as ``binary_closing(mask, box, iterations)``."""
    return vol_box_morph(mask, "close", iterations)


def box_open(mask, iterations: int = 1):
    """26-connected opening, as ``binary_opening(mask, box, iterations)``."""
    return vol_box_morph(mask, "open", iterations)


def smart_round(x):
    """
    Rounds a number with an adaptive number of decimal places.

    Args:
        x (float or int): The number to round.

    Returns:
        float: The rounded number.
    """
    x = float(x)
    if abs(x) < 1:
        return round(x, 5)
    elif abs(x) < 10:
        return round(x, 3)
    else:
        return round(x, 2)


def load_namefile(filename):
    """
    Parses a two-column TSV name file into a dictionary.

    Args:
        filename (str): The path to the TSV file.

    Returns:
        dict: A dictionary mapping codes to name patterns.
    """
    name_dict = {}
    with open(filename) as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.strip().split(None, 2)
            while len(parts) < 3:
                parts.append("")
            code, col2, col3 = parts
            name_dict[code] = (col2, col3)
    return name_dict


def substitute_pattern(pattern, bname, side, desc, space, nii_ext):
    """
    Replaces placeholders in a pattern string with the provided values.

    Args:
        pattern (str): The pattern string with placeholders.
        bname (str): The base name.
        side (str): The hemisphere side ('lh' or 'rh').
        desc (str): The description.
        space (str): The space.
        nii_ext (str): The NIfTI file extension.

    Returns:
        str: The pattern string with placeholders replaced.
    """
    if not pattern:
        return ""
    result = pattern
    replacements = {
        "bname": bname,
        "side": side,
        "desc": desc,
        "space": space,
        "nii_ext": nii_ext,
    }
    for key, val in replacements.items():
        result = result.replace(f"{{{key}}}", val if val is not None else "")
    return result


def get_filenames(use_bids_naming, bname, side, desc, space, nii_ext):
    """
    Returns a mapping of output filenames based on the name table.

    Args:
        use_bids_naming (bool): Whether to use BIDS naming conventions.
        bname (str): The base name of the image; BIDS names drop its ``_T1w``.
        side (str): The hemisphere side ('left' or 'right').
        desc (str): The description.
        space (str): The space.
        nii_ext (str): The NIfTI file extension.

    Returns:
        dict: A dictionary mapping codes to filenames.
    """
    name_dict = load_namefile(name_file)

    # BIDS/naming logic
    if use_bids_naming:
        name_columns = 1  # 0=old, 1=new
        hemi = "L" if side == "left" else "R"
    else:
        name_columns = 0
        hemi = "lh" if side == "left" else "rh"

    code_vars = {}
    for code in codes:
        patterns = name_dict.get(code)
        if not patterns:
            continue
        if name_columns >= len(patterns):
            continue
        pattern = patterns[name_columns]
        if not pattern:
            continue
        value = substitute_pattern(
            pattern, output_bname(bname, use_bids_naming), hemi, desc, space, nii_ext)
        code_vars[code] = value

    return code_vars


def progress_bar(elapsed, total, name, *, width=40, failed=False):
    """
    Display a percentage progress bar with ETA.

    Mirrors the rendering of ``scripts/progress_bar_multi.sh`` so the
    in-process Python entry point produces visually consistent output
    without shelling out.  When ``total <= 0`` no bar is drawn and a plain
    step counter is printed instead, which keeps the function safe for
    callers that do not know the total step count up front.

    Args:
        elapsed (int): Current step (1-based).
        total (int): Total number of steps.  When <= 0, an indeterminate
            step counter is shown instead of a bar.
        name (str): Label printed next to the bar.
        width (int): Bar width in characters (default 40).
        failed (bool): Render the bar in red to signal a failure.

    Returns:
        int: ``elapsed + 1`` for convenient reassignment by the caller.
    """
    import sys
    import time
    import shutil

    if elapsed <= 1 or not hasattr(progress_bar, "_start_time"):
        progress_bar._start_time = time.time()

    is_tty = sys.stdout.isatty()

    if total <= 0:
        print(f"  [{elapsed}] {name.rstrip()}", flush=True)
        return elapsed + 1

    color = ("\033[31m" if failed else "\033[32m") if is_tty else ""
    reset = "\033[0m" if is_tty else ""

    percent = int(100 * elapsed / total)
    filled = int(width * elapsed / total)
    bar = "█" * filled + " " * (width - filled)

    eta = ""
    if 1 < elapsed < total:
        elapsed_time = time.time() - progress_bar._start_time
        if elapsed_time > 0:
            remaining_time = elapsed_time * (total - elapsed) / (elapsed - 1)
            h = int(remaining_time // 3600)
            m = int((remaining_time % 3600) // 60)
            s = int(remaining_time % 60)
            eta = f"ETA {h:02d}:{m:02d}:{s:02d}"

    label = name.rstrip()
    if is_tty:
        terminal_width = shutil.get_terminal_size(fallback=(80, 24)).columns
        available = max(1, terminal_width - 9)
        eta_width = min(12, max(0, available - 2))
        label_width = min(31, max(0, available - 1 - eta_width))
        bar_width = max(1, min(width, available - label_width - eta_width))
        label = label[:label_width]
        eta = eta[:eta_width]
        bar = "█" * int(bar_width * elapsed / total)
        bar += " " * (bar_width - len(bar))
        # Padded as in progress_bar_multi.sh and cleared to the end of the
        # line, so it covers the previous step's line.
        line = (
            f"[{color}{bar}{reset}] {percent:3d}% "
            f"{label:<{label_width}} {eta:<{eta_width}}\033[K"
        )
    else:
        line = f"[{bar}] {percent:3d}% {label} {eta}"
    print(line, end="\r" if is_tty else "\n", flush=True)

    if elapsed >= total:
        print()

    return elapsed + 1


def get_ras(aff, dim):
    """
    Determines the RAS axes order and directions for an affine matrix.

    Parameters:
    aff (numpy.ndarray): The affine transformation matrix.
    dim (int): The number of dimensions (e.g., 3 for 3D space).

    Returns:
    aff_ras: Index of the dominant axis.
    directions: Directon of the dominant axis (+1 or -1).
    """
    aff_inv = np.linalg.inv(aff)
    aff_ras = np.argmax(np.abs(aff_inv[:dim, :dim]), axis=1)
    directions = np.sign(aff_inv[np.arange(dim), aff_ras])

    return aff_ras, directions


def align_brain(data, aff, header, aff_ref, do_flip=1):
    """Align ``data`` to the orientation defined by ``aff_ref``.

    Parameters
    ----------
    data : ndarray
        Input image volume.
    aff : ndarray
        Affine matrix describing ``data``.
    header : nibabel.Nifti1Header
        NIfTI header to update.
    aff_ref : ndarray
        Reference affine defining the desired orientation.
    do_flip : int, optional
        If ``True`` (default) flip axes to match the reference orientation.

    Returns
    -------
    tuple
        ``(aligned_data, aff, header, ras_aff)`` where ``ras_aff`` describes the
        RAS orientation of the input volume.
    """

    dim = 3
    ras_aff, _ = get_ras(aff, dim)
    ras_ref, _ = get_ras(aff_ref, dim)

    # Step 1: Reorder the rotation-scaling part (3x3) to match reference axes
    reordered_aff = np.zeros_like(aff)

    for i, axis in enumerate(ras_ref):
        reordered_aff[:dim, i] = aff[:dim, np.where(ras_aff == axis)[0][0]]

    # Copy the translation vector
    reordered_aff[:dim, 3] = aff[:dim, 3]
    reordered_aff[3, :] = [0, 0, 0, 1]

    # Both forms, and with the qform the voxel sizes in pixdim, have to follow
    # the permuted axes.  Writing only srow and qoffset kept the input's qform
    # rotation and pixdim order: a sagittal scan came out with a PSR qform on
    # an RPS array and zooms (0.94, 0.94, 1.2) for (1.2, 0.94, 0.94), and ITK
    # -- ANTs, fMRIPrep -- reads that qform and misplaces the image.
    header.set_sform(reordered_aff, code=int(header["sform_code"]) or 1)
    header.set_qform(reordered_aff, code=int(header["qform_code"]) or 1)

    # Update the affine matrix after reordering
    aff = reordered_aff

    # Step 2: Transpose the data axes to match the reference
    align_ax = [np.where(ras_aff == axis)[0][0] for axis in ras_ref]
    aligned_data = np.transpose(data, axes=align_ax)

    # Step 5: Flip image axes if necessary
    if do_flip:
        dot_products = np.sum(aff[:dim, :dim] * aff_ref[:dim, :dim], axis=0)
        for i in range(dim):
            if dot_products[i] < 0:
                aligned_data = np.flip(aligned_data, axis=i)

    return aligned_data, aff, header, ras_aff

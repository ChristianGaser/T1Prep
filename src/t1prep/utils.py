from __future__ import annotations

import nibabel as nib
import numpy as np

# The data folder and the name table live in a light module, for the
# launcher and the viewers; they stay available here under the same names.
from ._names import (  # noqa: F401
    BIDS_COLUMN,
    DATA_PATH_T1PREP,
    NameTable,
    name_file,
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
    """The steps of a process that has a part of the bar: the surfaces go on
    where the segmentation ended."""

    def __init__(self, end_count: int, start_count: int = 0, show: bool = True):
        self.end_count = end_count
        self.count = start_count
        self.show = show

    def step(self, label: str) -> None:
        """Show that the next step has started."""
        if self.show:
            self.count = progress_bar(self.count + 1, self.end_count, label) - 1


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
    left, right = ("L", "R") if use_bids_naming else ("lh", "rh")
    hemi = left if side == "left" else right
    table = NameTable(name_file)
    return {
        code: table.substitute(code, BIDS_COLUMN if use_bids_naming else 1, bname=bname,
                               hemi=hemi, desc=desc, space=space, nii_ext=nii_ext)
        for code in table.codes()
        if code not in ("Name", "ATLAS_label")  # the header, and one file per atlas
    }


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

    # The first step of this process, which need not be that of the bar
    if elapsed <= 1 or not hasattr(progress_bar, "_start"):
        progress_bar._start = (elapsed, time.time())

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
    first, began = progress_bar._start
    if first < elapsed < total:
        elapsed_time = time.time() - began
        if elapsed_time > 0:
            remaining_time = elapsed_time * (total - elapsed) / (elapsed - first)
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
        If ``True`` (default) flip axes to match the reference orientation,
        otherwise only their order is changed.

    Returns
    -------
    tuple
        ``(aligned_data, aff, header, ras_aff)`` where ``ras_aff`` holds, for
        every axis of the input volume, the world axis it runs along.
    """
    orientation = nib.io_orientation(aff)
    transform = nib.orientations.ornt_transform(orientation, nib.io_orientation(aff_ref))
    if not do_flip:
        transform[:, 1] = 1
    aligned_aff = aff @ nib.orientations.inv_ornt_aff(transform, data.shape[:3])

    # Both forms, and with the qform the voxel sizes in pixdim, have to follow
    # the permuted axes.  Writing only srow and qoffset kept the input's qform
    # rotation and pixdim order: a sagittal scan came out with a PSR qform on
    # an RPS array and zooms (0.94, 0.94, 1.2) for (1.2, 0.94, 0.94), and ITK
    # -- ANTs, fMRIPrep -- reads that qform and misplaces the image.
    header.set_sform(aligned_aff, code=int(header["sform_code"]) or 1)
    header.set_qform(aligned_aff, code=int(header["qform_code"]) or 1)

    return (nib.apply_orientation(data, transform), aligned_aff, header,
            orientation[:, 0].astype(int))

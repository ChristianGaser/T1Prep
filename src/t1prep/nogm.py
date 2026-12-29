"""Tissue maps without non-cortical grey matter (the ``nogm`` step).

A voxel that is half white matter and half CSF has the intensity of grey matter,
so a segmentation calls the walls of the ventricles, the brainstem and the white
matter around the ventricles grey matter.  ``deepmriprep`` removes it with a
learned "no grey matter" network; T1Prep finds it by its surroundings, which
libCAT does (``cat_surf.vol_noncortical_gm``, ``CAT_NoncorticalGm.h`` has the
rule).  Against the mask of the network the Dice is 0.74, measured on one 0.5 mm
subject; neither of the two is ground truth.

Half of the grey matter found becomes white matter and half CSF, as in
deepmriprep.  That leaves the label map (CSF + 2 GM + 3 WM) as it is, so
surfaces and thickness do not depend on this step, only the tissue maps and
volumes do.
"""

from __future__ import annotations

import cat_surf
import nibabel as nib
import numpy as np

from ._atlas import resample_to, resolve_template_file

__all__ = ["noncortical_gm_mask", "one_hot_gm_wm_csf", "tissue_maps"]


def noncortical_gm_mask(p0_large) -> np.ndarray:
    """Grey matter of a label map that is a partial volume of WM and CSF.

    Args:
        p0_large: Label map in the space of the templates, as a NIfTI image.

    Returns:
        Boolean array with the shape of *p0_large*.
    """
    # through the affines: the atlas does not share the field of view of the
    # working grid
    atlas = resample_to(
        nib.load(resolve_template_file("Neuromorphometrics", ".nii.gz")),
        p0_large.affine,
        p0_large.shape[:3],
        nearest=True,
    )
    return cat_surf.vol_noncortical_gm(
        np.asanyarray(p0_large.dataobj, dtype=np.float32),
        np.round(atlas).astype(np.uint16),
        nib.affines.voxel_sizes(p0_large.affine),
    ).astype(bool)


def one_hot_gm_wm_csf(p0):
    """Tissue maps from a label map, matching ``deepmriprep.segment.one_hot``.

    Args:
        p0: Label map on the 0..3 scale.

    Returns:
        ``(gm, wm, csf)`` float32 arrays in ``[0, 1]``.
    """
    p0c = np.clip(p0, None, 3.0)
    out = []
    for centre in (2, 3, 1):  # GM, WM, CSF
        chan = np.zeros_like(p0c)
        sel = (p0c > centre - 1) & (p0c <= centre + 1)
        chan[sel] = 1.0 - np.abs(p0c[sel] - centre)
        out.append(chan)
    return tuple(out)


def tissue_maps(p0_large, verbose=False):
    """Maps of GM, WM and CSF of a label map, without non-cortical grey matter.

    Args:
        p0_large: Label map in the space of the templates, as a NIfTI image.
        verbose: Print the corrected volume.

    Returns:
        Three NIfTI images: GM, WM and CSF in ``[0, 1]``.
    """
    mask = noncortical_gm_mask(p0_large)
    if verbose:
        volume = mask.sum() * np.prod(nib.affines.voxel_sizes(p0_large.affine)) / 1000
        print(f"Non-cortical GM removed: {volume:.1f} cm^3")
    gm, wm, csf = one_hot_gm_wm_csf(np.asanyarray(p0_large.dataobj, dtype=np.float32))
    share = gm[mask] / 2.0
    wm[mask] += share
    csf[mask] += share
    gm[mask] = 0.0
    return tuple(
        nib.Nifti1Image(tissue, p0_large.affine, p0_large.header)
        for tissue in (gm, wm, csf)
    )

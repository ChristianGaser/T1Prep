"""Blood vessels the segmentation calls grey or white matter.

Arteries can be brighter than white matter, veins and the large sinuses are
often as bright as grey matter.  Where the label map calls them tissue, the
cortex beside them comes out too thick.  ``cat_surf.vol_vessels`` (libCAT's
``CAT_Vessels``, the option ``-vessels`` of ``CAT_VolSegment``) finds them from
an atlas of vessels in angiograms, the way to the white matter through the
tissue, the intensity and the label; how it was fitted and what it finds is
documented there.
"""

from __future__ import annotations

import cat_surf
import nibabel as nib
import numpy as np
import torch.nn.functional as F

from ._atlas import resolve_template_file
from ._device import interpolate
from ._shoot import shoot_register
from .utils import ALIGN_CORNERS, nifti_to_tensor, reoriented_nifti

__all__ = ["VESSEL_ATLAS", "remove_vessels", "vessel_atlas"]

#: How often there is a vessel at a place in the angiograms of ten people, on
#: the 1.5 mm template grid (CAT-Templates).
VESSEL_ATLAS = "cat_angiogram"


def vessel_atlas(label, to_template_grid):
    """The vessel atlas on the grid of a label map, through a non-linear registration.

    Placed by the affine registration alone the atlas is 3 to 4 mm off, which
    costs a quarter of the vessels.

    Args:
        label: Label map on the working grid: 0 background, 1 CSF, 2 GM, 3 WM.
        to_template_grid: Function that brings an image of the working grid
            onto the 1.5 mm template grid.

    Returns:
        A float32 array (0..1) in the voxel order of *label*.
    """
    atlas = nib.load(resolve_template_file(VESSEL_ATLAS, ".nii.gz"))
    value = np.asanyarray(label.dataobj, dtype=np.float32)
    gm, wm = (
        to_template_grid(nib.Nifti1Image(np.clip(tissue, 0, 1), label.affine))
        for tissue in (1 - np.abs(value - 2), value - 2)
    )
    warp_yx = shoot_register(gm, wm, 1.0)["warp_yx"]
    on_brain = F.grid_sample(
        nifti_to_tensor(atlas)[None, None],
        nifti_to_tensor(warp_yx)[None],
        align_corners=ALIGN_CORNERS,
    )
    shape = nib.as_closest_canonical(label).shape[:3]
    on_brain = interpolate(on_brain, size=shape, mode="trilinear", align_corners=ALIGN_CORNERS)
    return np.asarray(reoriented_nifti(on_brain[0, 0], label.affine, label.header).dataobj)


def remove_vessels(brain, label, atlas):
    """Turn vessels labelled as tissue into CSF.

    Args:
        brain: Image normalised by LAS (CSF 1/3, GM 2/3, WM 1).
        label: Label map on its grid: 0 background, 1 CSF, 2 GM, 3 WM.
        atlas: :func:`vessel_atlas` on that grid.

    Returns:
        ``(brain, label, ml)``: the two images with the intensity and the
        label of CSF in the vessels, and the volume that changed.
    """
    image = np.asanyarray(brain.dataobj, dtype=np.float32)
    tissue = np.asanyarray(label.dataobj, dtype=np.float32)
    mask, info = cat_surf.vol_vessels(image, tissue, atlas, brain.header.get_zooms()[:3])
    mask = mask > 0
    return (
        nib.Nifti1Image(
            np.where(mask, np.minimum(image, 1 / 3), image).astype(np.float32),
            brain.affine, brain.header,
        ),
        nib.Nifti1Image(np.where(mask, 1, tissue).astype(np.float32), label.affine, label.header),
        info["ml"],
    )

"""Remove dura mater that the skull-strip leaves outside the CSF.

deepbet keeps a thin rim of dura in many scans, heaviest over the vertex and
along the falx: one or two voxels as bright as grey matter on the outer side of
the subarachnoid CSF.  The label map calls almost all of it CSF, so grey matter
and the surfaces are not affected, but it stays in the brain mask, in the
bias-corrected image and in the CSF volume, and so in the TIV.

libCAT finds it by the order of the layers (``cat_surf.vol_dura_rim``,
``CAT_DuraRim()`` in ``CAT_Dura.h`` has the rule).  Measured on the working grid
of 18 test subjects (among them a 7T scan, an infant and three AD cases) with the
Python version of the rule, the step removes 8-142 ml from the mask, of which
2-40 ml is CSF by label and at most 0.21 ml is labelled GM or WM.
"""

from __future__ import annotations

import cat_surf
import nibabel as nib
import numpy as np

__all__ = ["remove_dura"]


def remove_dura(brain_large, p0_large, verbose=False):
    """Clear dura left outside the CSF from the brain image and the label.

    Args:
        brain_large: Bias-corrected brain on the working grid.
        p0_large: Label map on the same grid.
        verbose: Print the removed volume, or why nothing was looked for.

    Returns:
        ``(brain_large, p0_large, removed)`` -- the two images with the dura
        set to zero, and the boolean mask of what was removed (``None`` and
        the inputs unchanged if nothing was).
    """
    brain = np.array(brain_large.dataobj, dtype=np.float32)
    p0 = np.array(p0_large.dataobj, dtype=np.float32)
    rim, info = cat_surf.vol_dura_rim(
        brain, p0, nib.affines.voxel_sizes(p0_large.affine)
    )
    if verbose:
        levels = "CSF {:.2f}, GM {:.2f}, WM {:.2f}".format(*info["levels"])
        print(
            f"Dura removal skipped: too little contrast ({levels})"
            if info["skipped"]
            else f"Dura removal: {info['ml']:.1f} ml removed on the working grid ({levels})"
        )
    removed = rim.astype(bool)
    if not removed.any():
        return brain_large, p0_large, None
    brain[removed] = 0
    p0[removed] = 0
    return (
        nib.Nifti1Image(brain, brain_large.affine, brain_large.header),
        nib.Nifti1Image(p0, p0_large.affine, p0_large.header),
        removed,
    )

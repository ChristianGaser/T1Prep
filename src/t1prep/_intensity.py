"""Local adaptive segmentation (LAS)."""

import cat_surf
import nibabel as nib
import numpy as np

__all__ = ["apply_LAS", "scale_to_wm", "wm_level"]


def apply_LAS(t1, label, verbose=False, peaks=None, strength=1.0):
    """Map an image onto the scale of its tissues, with levels that vary over it.

    libCAT's local adaptive segmentation (``cat_surf.vol_las``, the tool
    ``CAT_VolLas``).

    Args:
        t1: The skull-stripped, bias-corrected image.
        label: A label map on its grid (CSF 1, GM 2, WM 3, partial volumes
            in between).
        verbose: Print the peaks and the levels.
        peaks: Intensity of pure CSF, GM and WM in *t1* where it is known,
            e.g. ``(None, gm, None)`` with the GM mean of the mixture of
            Gaussians the label map comes from; None, or an entry that is
            None: estimated from the image and the label map.  A given peak
            is where that tissue ends up; its level still varies over the
            image.
        strength: 1: the local levels of the tissues; 0: one level per tissue
            for the whole image, which keeps the contrast of lesions; in
            between: a blend.

    Returns:
        The image on the scale CSF 1/3, GM 2/3, WM 1.

    Raises:
        RuntimeError: CSF, GM and WM do not get brighter in this order.
    """
    if peaks is not None:
        if len(peaks) != 3:
            raise ValueError(
                "peaks must hold three values: CSF, GM and WM (None: estimate it)"
            )
        peaks = [0.0 if value is None else float(value) for value in peaks]
    las = cat_surf.vol_las(
        np.asanyarray(t1.dataobj, dtype=np.float32),
        np.asanyarray(label.dataobj, dtype=np.float32),
        t1.header.get_zooms()[:3],
        peaks=peaks,
        hold_peaks=True,
        strength=strength,
        verbose=verbose,
    )["las"]
    return nib.Nifti1Image(las, t1.affine, t1.header)


def wm_level(image, label):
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


def scale_to_wm(t1, label):
    """*t1* divided by its white matter level, for images LAS cannot normalise."""
    data = np.asanyarray(t1.dataobj, dtype=np.float32)
    level = wm_level(data, np.asanyarray(label.dataobj, dtype=np.float32))
    return nib.Nifti1Image(data / level, t1.affine, t1.header)

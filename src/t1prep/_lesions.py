"""White-matter hyperintensity detection and tissue-map correction."""

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import (
    find_objects,
    gaussian_filter,
    generate_binary_structure,
    median_filter,
)
from scipy.ndimage import label as label_image

from ._atlas import get_atlas, resolve_template_file
from .utils import box_close, box_dilate, box_erode

#: Calibration of the WMH probability:
#: ``logit p = a + b * hp + c * log(prior + WMH_PRIOR_EPS)``.  ``hp`` is the
#: lesion signal of :func:`lesion_signal` -- three times the intensity deficit
#: of the globally normalised image, so 1 is a fully GM-dark voxel -- minus its
#: local level in deep WM (:func:`_highpass`); ``prior`` is the WMH atlas.
#:
#: Fitted (logistic regression on the WMH fraction as soft target) on 14
#: mri_simulate renderings of one anatomy -- SNR 25/50, bias 0/45/90, WMH
#: none/grade 2/grade 4 -- with ``evaluation/tools/eval_phantom.py wmh`` as the
#: measure (``evaluation/tools/fit_wmh_calibration.py`` reproduces it).
#: Leaving out one WMH grade or one noise level moved the signal slope by less
#: than 10%, but the prior weight between 0.58 and 1.59.  One anatomy is thin
#: ground: refit when simulations of others are available.
#:
#: Before 0.7.6 ``p4`` was the signal itself -- about 0.15 inside the lesions
#: of the simulated brains -- so ``p4 > 0.5`` found nothing, and the lesion
#: mask behind it flagged ~19 ml of white matter in every lesion-free brain.
WMH_CALIBRATION = (-3.93, 20.581, 0.927)
WMH_PRIOR_EPS = 0.01

#: Width of the local level (Gaussian sigma, mm) and the largest signal that
#: may contribute to it.  Keeping lesion-strength signal out of the reference
#: stops a large confluent lesion from raising its own level and subtracting
#: itself (a plain clipped average erased the centre of lesions wider than
#: ~2 sigma).
WMH_HP_SIGMA_MM = 5.0
WMH_HP_REF_MAX = 0.2

#: A lesion is a 26-connected component of ``p > WMH_THRESHOLD`` of at least
#: ``WMH_MIN_LESION_MM3``.  On the simulations this finds 59% of the lesions
#: with a voxel precision of 0.83 and 1.2 ml of false volume per lesion-free
#: brain (up to 0.9.10, in the locally scaled image: 60%, 0.79 and 1.8 ml;
#: 0.7.5: 74%, 0.45 and 19 ml), and the kept volume is 0.5 ml below the true
#: WMH volume on average.  A single threshold, not hysteresis: growing
#: components from a low level merged up to 22 lesions into one.
WMH_THRESHOLD = 0.1
WMH_MIN_LESION_MM3 = 30.0


#: Deep grey nuclei, from the affinely placed Neuromorphometrics atlas: kept
#: out of the lesion search.  They are darker than WM, deepmriprep can call
#: their edge WM, and WMHs do not occur in them (what does -- lacunes,
#: perivascular spaces -- is not a WMH).
WMH_EXCLUDE_REGIONS = (
    "Pallidum", "Putamen", "Thalamus", "Caudate", "Accumbens", "Ventral DC",
    "Basal Forebrain",
)


def _deep_gm(t1, affine, p0_large, device):
    """Boolean mask of :data:`WMH_EXCLUDE_REGIONS` on the working grid."""
    atlas = get_atlas(
        t1, affine, p0_large.header, p0_large.affine, "Neuromorphometrics",
        None, device, is_label_atlas=True,
    )
    rois = pd.read_csv(resolve_template_file("Neuromorphometrics", ".csv"), sep=";")
    names = rois.ROIname.astype(str)
    ids = rois.ROIid[names.str.contains("|".join(WMH_EXCLUDE_REGIONS))].tolist()
    return np.isin(np.asanyarray(atlas.dataobj), ids)


def _median_in_band(volume, band):
    """3^3 median of ``volume``, computed only where ``band`` is True.

    The values inside ``band`` are what ``median_filter(volume, size=3)``
    gives, as long as the band includes one voxel of context around whatever
    is read afterwards; everything else keeps its unfiltered value.  Unlike
    :func:`t1prep.qa._median3` the input dtype is preserved, so the result is
    bit-identical to the full filter rather than its float32 rounding.
    """
    # C order: the flat indices below count that way, and ``ravel`` of any
    # other layout is a copy, which would lose the filtered values.
    volume = np.ascontiguousarray(volume)
    out = volume.copy()
    inner = np.array(band, dtype=bool)
    inner[[0, -1], :, :] = False
    inner[:, [0, -1], :] = False
    inner[:, :, [0, -1]] = False
    index = np.flatnonzero(inner)
    if index.size == 0:
        return out
    flat = volume.ravel()
    stride = np.array(
        [volume.shape[1] * volume.shape[2], volume.shape[2], 1], dtype=np.int64
    )
    offsets = np.array(
        [i * stride[0] + j * stride[1] + k * stride[2]
         for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
        dtype=np.int64,
    )
    chunk = max(1, int(4e6 // offsets.size))
    flat_out = out.ravel()
    for start in range(0, index.size, chunk):
        sel = index[start:start + chunk]
        flat_out[sel] = np.median(flat[sel[:, None] + offsets[None, :]], axis=1)
    return out


def _highpass(diff, candidates, zooms, sigma_mm=None, ref_max=None):
    """``diff`` minus its local level over the candidate WM.

    The level is a normalised Gaussian average (``sigma_mm``) over the
    candidates.  Without ``ref_max`` the signal is clipped to +-0.3 before
    averaging; with it, only voxels below ``ref_max`` contribute, so a large
    confluent lesion does not raise its own reference and subtract itself.
    Computed inside the candidates' bounding box.
    """
    sigma_mm = WMH_HP_SIGMA_MM if sigma_mm is None else sigma_mm
    out = np.zeros(np.shape(diff), dtype=np.float32)
    box = find_objects(candidates.astype(np.uint8))
    if not box:
        return out
    sig = [sigma_mm / float(z) for z in zooms]
    box = tuple(
        slice(max(b.start - int(3 * s) - 1, 0), b.stop + int(3 * s) + 1)
        for b, s in zip(box[0], sig)
    )
    d = np.asarray(diff, dtype=np.float32)[box]
    w = candidates[box].astype(np.float32)
    if ref_max is None:
        v = np.clip(d, -0.3, 0.3) * w
    else:
        w *= d < ref_max
        v = d * w
    level = gaussian_filter(v, sig, truncate=3.0)
    level /= np.maximum(gaussian_filter(w, sig, truncate=3.0), 1e-6)
    out[box] = d - level
    return out


def lesion_probability(hp, prior, candidates, calibration=None):
    """Calibrated probability that a voxel is a WMH (0 outside ``candidates``).

    Args:
        hp: High-passed lesion signal (see :func:`_highpass`), any shape.
        prior: WMH atlas on the same grid, scaled to a maximum of 1.
        candidates: Boolean mask of where lesions are looked for.
        calibration: ``(a, b, c)`` of the logistic model, default
            :data:`WMH_CALIBRATION`.

    Returns:
        ``float32`` array of probabilities in [0, 1].
    """
    a, b, c = WMH_CALIBRATION if calibration is None else calibration
    prob = np.zeros(np.shape(hp), dtype=np.float32)
    logit = (
        a
        + b * np.asarray(hp, dtype=np.float32)[candidates]
        + c * np.log(np.asarray(prior, dtype=np.float32)[candidates] + WMH_PRIOR_EPS)
    )
    prob[candidates] = 1.0 / (1.0 + np.exp(-np.clip(logit, -50, 50)))
    return prob


def select_lesions(prob, vx_vol, threshold=None, min_lesion_mm3=None):
    """Keep the lesions a probability map supports.

    A lesion is a 26-connected component of ``prob > threshold`` of at least
    ``min_lesion_mm3`` (defaults :data:`WMH_THRESHOLD`,
    :data:`WMH_MIN_LESION_MM3`).  Kept voxels keep their probability.

    Returns:
        ``(prob_kept, mask)``: the map with everything else set to 0, and the
        boolean mask of the kept lesions.
    """
    threshold = WMH_THRESHOLD if threshold is None else threshold
    min_lesion_mm3 = WMH_MIN_LESION_MM3 if min_lesion_mm3 is None else min_lesion_mm3
    lab, n = label_image(prob > threshold, structure=generate_binary_structure(3, 3))
    if n == 0:
        return np.zeros_like(prob), np.zeros(prob.shape, dtype=bool)
    size = np.bincount(lab.ravel(), minlength=n + 1) * vx_vol
    keep = size >= min_lesion_mm3
    keep[0] = False
    mask = keep[lab]
    return np.where(mask, prob, 0.0).astype(np.float32), mask


def lesion_signal(
    t1: nib.Nifti1Image,
    affine,
    brain_global: nib.Nifti1Image,
    p0_large: nib.Nifti1Image,
    device: torch.device,
    full_discrepancy: bool = False,
) -> dict:
    """The per-voxel evidence for WMHs, before any lesion is decided on.

    Args:
        t1: The scan, which places the atlas with *affine*.
        affine: Affine registration of the working grid.
        brain_global: The bias-corrected brain on one scale for the whole
            image (``apply_LAS(strength=0)``: WM = 1, GM = 2/3).  Not the
            image LAS has normalised locally: its white matter level follows
            a lesion and takes 40% of its contrast.
        p0_large: Label map of the networks or the unified segmentation,
            which call lesions white matter; before AMAP.
        device: Where the atlas is placed.
        full_discrepancy: See :func:`handle_lesions`.

    Returns:
        ``diff`` -- what the label says minus what the image shows, times
        three (``p0 - 3 m``), so that lesions in white matter are positive;
        ``prior`` -- the WMH atlas, scaled to a maximum of 1; ``candidates``
        -- deep WM away from GM, where lesions are looked for.
    """
    label = np.clip(np.asanyarray(p0_large.dataobj, dtype=np.float32), 0, 3)
    # Fill WM holes to close potential WMH lesions, then be conservative
    wm = box_erode(box_close(label >= 2.5, 3), 2)
    gm = (label >= 1.5) & (label < 2.5)
    candidates = box_erode(wm, 2) & ~box_dilate(gm, 2)

    # Median filter to remove noise.  Everything downstream reads the signal
    # inside ``candidates`` only (1.3% of the volume on a 0.5 mm grid), and a
    # 3^3 median needs one voxel of context, so filtering that band gives
    # identical values there for a fraction of the cost (3.4 s -> 0.2 s).
    diff = label - 3 * np.asanyarray(brain_global.dataobj, dtype=np.float32)
    if full_discrepancy:
        diff = median_filter(diff, size=3)
    else:
        diff = _median_in_band(diff, box_dilate(candidates, 1))
    diff = np.clip(diff, -1, 1)

    prior = get_atlas(
        t1,
        affine,
        p0_large.header,
        p0_large.affine,
        "cat_wmh",
        None,
        device,
        is_label_atlas=False,
    ).get_fdata()
    return {
        "diff": nib.Nifti1Image(diff, p0_large.affine, p0_large.header),
        "prior": prior / np.max(prior),
        "candidates": candidates,
    }


def handle_lesions(
    t1: nib.Nifti1Image,
    affine,
    brain_global: nib.Nifti1Image,
    p0_large: nib.Nifti1Image,
    device: torch.device,
    full_discrepancy: bool = False,
) -> tuple[nib.Nifti1Image, np.ndarray, np.ndarray]:
    """Detect white matter hyperintensities.

    The arguments are those of :func:`lesion_signal`.  ``full_discrepancy``
    filters the discrepancy map over the whole volume rather than only where it
    is read; pass it when the map is written out (``--debug``).

    Returns:
        ``(discrepancy, wmh_value, ind_wmh)``: the discrepancy between label
        and image, the probability of a lesion inside the lesions found (0
        elsewhere), and their boolean mask.
    """
    evidence = lesion_signal(
        t1, affine, brain_global, p0_large, device, full_discrepancy=full_discrepancy
    )
    zooms = p0_large.header.get_zooms()[:3]
    # The local level is taken over all candidates, as in the calibration
    # fit; only the probability leaves the deep grey nuclei out.
    hp = _highpass(
        np.asarray(evidence["diff"].dataobj),
        evidence["candidates"],
        zooms,
        ref_max=WMH_HP_REF_MAX,
    )
    candidates = evidence["candidates"] & ~_deep_gm(t1, affine, p0_large, device)
    prob = lesion_probability(hp, evidence["prior"], candidates)
    wmh_value, ind_wmh = select_lesions(prob, float(np.prod(zooms)))
    return evidence["diff"], wmh_value, ind_wmh


def lesions_to_wm(p1_large, p2_large, ind_wmh):
    """Give the grey matter AMAP finds in lesions back to white matter.

    AMAP knows intensities, and a lesion is as dark as grey matter.

    Args:
        p1_large, p2_large: Maps of GM and WM as NIfTI images.
        ind_wmh: Mask of the lesions.

    Returns:
        The two maps, as new images.
    """
    gm, wm = (np.array(image.dataobj, dtype=np.float32) for image in (p1_large, p2_large))
    wm[ind_wmh] += gm[ind_wmh]
    gm[ind_wmh] = 0
    return tuple(
        nib.Nifti1Image(tissue, image.affine, image.header)
        for tissue, image in ((gm, p1_large), (wm, p2_large))
    )

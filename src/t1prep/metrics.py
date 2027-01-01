"""Metrics utilities: Dice-based metrics for 2- or 3-class NIfTI label maps.

This module provides a function to compute Dice-based metrics between an integer
label ground truth and a test label map restricted to a mask and a selected set
of label values (e.g., [1, 2] or [1, 2, 3]).

Inputs may be file paths to NIfTI images or nibabel image objects. Voxel grids
do not have to agree: the world-space affine (``sform``/``qform``) of both
images is honoured and the prediction is resampled onto the ground-truth grid
whenever the geometries differ.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Sequence, Tuple, Union

import numpy as np
import nibabel as nib

NiftiLike = Union[str, "os.PathLike[str]", nib.Nifti1Image]

# Tolerance (in affine units, i.e. mm for NIfTI) below which two affines are
# considered identical and no resampling is performed.
DEFAULT_AFFINE_ATOL = 1e-3

logger = logging.getLogger(__name__)

__all__ = ["compute_dice_nifti", "dice_cli_main"]


def _as_image(img: NiftiLike) -> Any:
    """Return a loaded nibabel image for a path or an image object."""
    if isinstance(img, (str, os.PathLike)):
        return nib.load(os.fspath(img))
    if hasattr(img, "get_fdata") and hasattr(img, "affine"):
        return img
    raise TypeError(
        "Expected a file path or a nibabel image with 'get_fdata' and "
        f"'affine', got {type(img).__name__}"
    )


def _same_geometry(
    shape_a: Sequence[int],
    affine_a: np.ndarray,
    shape_b: Sequence[int],
    affine_b: np.ndarray,
    affine_atol: float = DEFAULT_AFFINE_ATOL,
) -> bool:
    """Return True when both images sample world space on the same voxel grid."""
    if tuple(shape_a[:3]) != tuple(shape_b[:3]):
        return False
    return bool(
        np.allclose(
            np.asarray(affine_a, dtype=float),
            np.asarray(affine_b, dtype=float),
            rtol=0.0,
            atol=affine_atol,
        )
    )


def _resample_to_grid(
    data: np.ndarray,
    src_affine: np.ndarray,
    ref_shape: Sequence[int],
    ref_affine: np.ndarray,
    order: int,
) -> np.ndarray:
    """Resample ``data`` onto the voxel grid described by ``ref_shape``/``ref_affine``.

    The mapping is derived from both affines, so translations, rotations,
    flips and voxel-size differences stored in the NIfTI headers are taken into
    account. Voxels falling outside the source field of view become 0
    (background).

    Parameters
    ----------
    data : np.ndarray
        Source image data (3D, or 4D with data channels in the trailing axes).
    src_affine : np.ndarray
        4x4 voxel-to-world affine of ``data``.
    ref_shape : Sequence[int]
        Spatial shape of the target grid (first three entries are used).
    ref_affine : np.ndarray
        4x4 voxel-to-world affine of the target grid.
    order : int
        Spline interpolation order; use 0 (nearest neighbour) for label maps
        and 1 (trilinear) for probability / partial-volume maps.
    """
    from scipy import ndimage  # local import: keeps module import lightweight

    # Target voxel -> world (ref_affine) -> source voxel (inv(src_affine))
    try:
        src_inv = np.linalg.inv(np.asarray(src_affine, dtype=float))
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "Cannot resample: the source affine is singular, so its "
            f"voxel-to-world mapping cannot be inverted:\n{np.asarray(src_affine)}"
        ) from exc
    mat = src_inv @ np.asarray(ref_affine, dtype=float)
    spatial = tuple(int(s) for s in ref_shape[:3])
    # scipy accepts a per-axis offset sequence even though its stub says float
    offset: Any = mat[:3, 3]

    def _warp(volume: np.ndarray) -> np.ndarray:
        return ndimage.affine_transform(
            volume,
            matrix=mat[:3, :3],
            offset=offset,
            output_shape=spatial,
            order=order,
            mode="constant",
            cval=0.0,
            prefilter=False,
        )

    src = np.asarray(data, dtype=float)
    if src.ndim <= 3:
        return _warp(src)

    # Resample each trailing channel (e.g. probability maps) independently
    flat = src.reshape(src.shape[:3] + (-1,))
    out = np.empty(spatial + (flat.shape[-1],), dtype=float)
    for channel in range(flat.shape[-1]):
        out[..., channel] = _warp(flat[..., channel])
    return out.reshape(spatial + src.shape[3:])


def _aligned_data(
    gt: NiftiLike, pred: NiftiLike, order: int, resample: bool, affine_atol: float
) -> Tuple[np.ndarray, np.ndarray]:
    """The data of both images on the voxel grid of ``gt``.

    Arguments and errors are those of :func:`compute_dice_nifti`; ``order`` is
    the interpolation order for :func:`_resample_to_grid`.
    """
    gt_img, pred_img = _as_image(gt), _as_image(pred)
    gt_data, pred_data = gt_img.get_fdata(), pred_img.get_fdata()

    if not _same_geometry(
        gt_data.shape, gt_img.affine, pred_data.shape, pred_img.affine, affine_atol
    ):
        if resample:
            pred_data = _resample_to_grid(
                pred_data, pred_img.affine, gt_data.shape, gt_img.affine, order=order
            )
            logger.warning(
                "Geometry mismatch between gt and pred: resampled pred "
                "(shape %s) onto the gt grid (shape %s) using the NIfTI affines "
                "with interpolation order %d.",
                tuple(int(s) for s in pred_img.shape[:3]),
                tuple(int(s) for s in gt_data.shape[:3]),
                order,
            )
        elif tuple(gt_data.shape[:3]) != tuple(pred_data.shape[:3]):
            raise ValueError(
                f"Shape mismatch: gt {gt_data.shape} vs pred {pred_data.shape}. "
                "Pass resample=True (CLI: drop --no-resample) to align pred to "
                "the gt grid via the NIfTI affines."
            )
        else:
            logger.warning(
                "gt and pred affines differ but resampling is disabled: "
                "comparing voxel-to-voxel and ignoring the NIfTI affines."
            )
    if gt_data.shape != pred_data.shape:
        raise ValueError(f"Shape mismatch: gt {gt_data.shape} vs pred {pred_data.shape}")
    return gt_data, pred_data


def compute_dice_nifti(
    gt: NiftiLike,
    pred: NiftiLike,
    *,
    round_labels: bool = True,
    resample: bool = True,
    affine_atol: float = DEFAULT_AFFINE_ATOL,
) -> Tuple[np.ndarray, Sequence[int], np.ndarray, float, float]:
    """Compute Dice-based metrics for 2- or 3-class integer labels from NIfTI images.

    Parameters
    ----------
    gt : str | nib.Nifti1Image
        Ground-truth label image (NIfTI). Integer labels (2 or 3 classes).
        Its voxel grid defines the reference space for the comparison.
    pred : str | nib.Nifti1Image
        Test/predicted label image (NIfTI). Integer labels (2 or 3 classes).
    round_labels : bool, optional
        When True (default), round both inputs to the nearest integer before
        computing Dice scores (original behaviour). When False, compute soft /
        continuous Dice using the unrounded arrays. In soft mode, per-class
        volumes and overlaps are derived from the continuous values, while the
        class set and confusion matrix still follow the rounded label indices.
    resample : bool, optional
        When True (default), ``pred`` is resampled onto the voxel grid of ``gt``
        whenever their world-space geometries differ (different shape, voxel
        size, orientation, rotation or translation in the NIfTI affine).
        Nearest-neighbour interpolation is used for label maps
        (``round_labels=True``), trilinear interpolation for probability /
        partial-volume maps (``round_labels=False``). When False, the two images
        are compared voxel-to-voxel, the affines are ignored and identical
        shapes are required.
    affine_atol : float, optional
        Absolute tolerance (mm) for treating two affines as identical. Affines
        differing by less than this are considered the same grid and no
        resampling is performed.

    Raises
    ------
    ValueError
        If the two images cannot be compared: shapes differ while
        ``resample=False``, or the non-spatial (channel) dimensions differ.

    Returns
    -------
    confusion : np.ndarray
        KxK confusion matrix with rows gt and columns pred, for K=len(labels).
    labels_order : Sequence[int]
        The label values corresponding to the rows/cols of ``confusion``.
    dice_per_label : np.ndarray
        Per-label Dice coefficients of length K, computed as
        2*TP / (2*TP + FP + FN) for each class.
    dice_weighted : float
        Volume-weighted Dice coefficient: sum_c w_c * Dice_c,
        where w_c is proportional to the number of gt voxels of class c.
    generalized_dice : float
        Generalized Dice coefficient using inverse-squared class volumes as
        weights. When ``round_labels`` is True, uses

            GDC = 2 * sum_c w_c * TP_c / sum_c w_c * (2*TP_c + FP_c + FN_c),

        with w_c = 1 / (V_c^2 + eps) and V_c = #gt voxels of class c. When
        ``round_labels`` is False, TP/FP/FN are replaced by continuous overlaps
        and volumes derived from the unrounded maps.

    Notes
    -----
    - All **non-zero** integer labels present in the ground truth ``gt`` are
        evaluated. The prediction ``pred`` does **not** control which labels are
        included, so missing classes in ``pred`` are treated as Dice = 0 rather
        than being silently ignored.
    - Dice-based metrics ignore true negatives (TN) by construction.
    - A brain mask is obtained from ``gt != 0`` (using raw values when
        ``round_labels`` is False); all voxels inside this mask contribute to
        the volumes, so a voxel that ``pred`` leaves out (0) is missing in its
        class.  What ``pred`` labels outside the mask does not count.
    - In soft mode, the memberships of a label map are clipped to [0, 1] to
        keep Dice values bounded.
    - Handles degenerate cases by returning NaN when denominators are zero or
        when there are no valid voxels after masking.
    """
    # Nearest neighbour for discrete labels, trilinear for soft maps
    y_true, y_pred = _aligned_data(gt, pred, 0 if round_labels else 1, resample, affine_atol)
    if round_labels:
        y_true, y_pred = np.rint(y_true), np.rint(y_pred)
    label_true = np.rint(y_true).astype(np.int64)
    label_pred = np.rint(y_pred).astype(np.int64)

    # The labels are those of gt without the background, and the voxels are
    # those gt does not call background
    channels = y_true.ndim > 3
    if channels:  # probability maps, one channel per label
        labels = np.arange(1, y_true.shape[-1] + 1)
        inside = np.any(y_true != 0, axis=-1)
        label_true = np.argmax(label_true, axis=-1) + 1
        label_pred = np.argmax(label_pred, axis=-1) + 1
    else:
        labels = np.unique(label_true)
        labels = labels[labels != 0]
        inside = label_true != 0
    label_true, label_pred = label_true[inside], label_pred[inside]
    y_true, y_pred = y_true[inside], y_pred[inside]

    # A voxel that pred gives no label of gt (0, or an unknown one) has no column
    # in the confusion matrix, but it is missing in its class all the same
    n = labels.size
    row, column = np.searchsorted(labels, label_true), np.searchsorted(labels, label_pred)
    found = np.isin(label_pred, labels)
    confusion = np.bincount(row[found] * n + column[found], minlength=n * n).reshape(n, n)

    # Per label: the overlap, what it is divided by, and the volume in gt and pred
    if round_labels:
        overlap = np.diag(confusion).astype(float)
        volume_true = np.bincount(row, minlength=n).astype(float)
        volume_pred = confusion.sum(axis=0).astype(float)
        size = volume_true + volume_pred
    else:
        if channels:
            part_true, part_pred = y_true.T, y_pred.T
        else:
            part_true, part_pred = (
                np.clip(np.where(label == labels[:, None], values, 0.0), 0.0, 1.0)
                for label, values in ((label_true, y_true), (label_pred, y_pred))
            )
        overlap = np.sum(part_true * part_pred, axis=1)
        volume_true, volume_pred = np.sum(part_true, axis=1), np.sum(part_pred, axis=1)
        size = np.sum(part_true * part_true + part_pred * part_pred, axis=1)

    with np.errstate(invalid="ignore"):  # 0 / 0 is NaN: the label is in neither
        dice = 2.0 * overlap / size

    dice_weighted = generalized_dice = float("nan")
    present = volume_true > 0
    if present.any():
        weights = volume_true[present] / volume_true[present].sum()
        dice_weighted = float(np.sum(weights * dice[present]))
        weights = np.where(present, 1.0 / (volume_true**2 + np.finfo(float).eps), 0.0)
        generalized_dice = float(
            2.0 * np.sum(weights * overlap) / np.sum(weights * (volume_true + volume_pred))
        )
    return confusion, labels.tolist(), dice, dice_weighted, generalized_dice


# ---------------------------------------------------------------------------
# CLI entry point (merged from dice.py)
# ---------------------------------------------------------------------------


def _parse_dice_args(argv=None):
    """Parse command-line arguments for Dice CLI."""
    import argparse
    import sys

    from .cli_help import ArgumentParser

    p = ArgumentParser(
        prog="dice.sh",
        description="Compute Dice-based metrics for NIfTI label maps (2-3 classes).",
    )
    p.add_argument("--gt", required=True, help="Ground truth NIfTI path")
    p.add_argument("--pred", required=True, help="Test/prediction NIfTI path")
    p.add_argument(
        "--soft",
        action="store_true",
        help=(
            "Use soft/continuous Dice without rounding labels. Applicable when "
            "inputs store probability/partial-volume values."
        ),
    )
    p.add_argument(
        "--resample",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Resample --pred onto the grid of --gt using the NIfTI affines when "
            "their shape, voxel size or orientation/rotation differs. With "
            "--no-resample the images are compared voxel-to-voxel, the affines "
            "are ignored and identical shapes are required."
        ),
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help=(
            "Print detailed output (labels, overall and per-label Dice metrics). "
            "If not set, prints a single CSV-like line with per-label Dice as a vector, "
            "followed by generalized_dice and dice_weighted."
        ),
    )
    p.add_argument("--save-conf", help="Optional path to save confusion matrix as CSV")
    # Called with nothing at all: the synopsis, as every T1Prep tool does
    p.exit_without_arguments(sys.argv[1:] if argv is None else argv)
    return p.parse_args(argv)


def dice_cli_main(argv=None) -> int:
    """CLI main function for computing Dice metrics.
    
    Returns 0 on success, non-zero on error.
    """
    import sys

    args = _parse_dice_args(argv)

    # Surface geometry notices (e.g. "pred resampled onto gt grid") on stderr
    # without polluting the metric line on stdout.
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO, format="%(levelname)s: %(message)s", stream=sys.stderr
        )

    conf, order, dice_per, dice_weighted, generalized_dice = compute_dice_nifti(
        args.gt, args.pred, round_labels=not args.soft, resample=args.resample
    )

    if args.verbose:
        if dice_per.size:
            for lab, kv in zip(order, dice_per):
                kv_str = "nan" if not np.isfinite(kv) else f"{kv:.6f}"
                print(f"dice_per[{lab}]: {kv_str}")
        print(f"generalized_dice: {generalized_dice:.6f}")
        print(f"dice_weighted:    {dice_weighted:.6f}")
    else:
        if dice_per.size:
            vec_str = ",".join(
                "nan" if not np.isfinite(kv) else f"{kv:.6f}" for kv in dice_per
            )
            print(f"{vec_str},{generalized_dice:.6f},{dice_weighted:.6f}")
        else:
            print(f"{generalized_dice:.6f},{dice_weighted:.6f}")

    if args.save_conf:
        try:
            np.savetxt(args.save_conf, conf.astype(int), fmt="%d", delimiter=",")
            print(f"confusion saved to: {args.save_conf}")
        except Exception as e:
            print(f"Failed to save confusion: {e}", file=sys.stderr)
            return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(dice_cli_main())

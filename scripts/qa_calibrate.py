#!/usr/bin/env python3
"""Check the marks of the quality measures on the BrainWeb Phantom.

libCAT's ``CAT_ImageQA()`` maps the value of every measure to a mark, 1 for the
best and 6 for the worst.  The limits are those of CAT12 (``cat_vol_qa.m``), set on
the BrainWeb Phantom (BWP): the same brain with simulated noise (``pn``, 1 to 9 %)
and intensity inhomogeneity (``rf``, 20 to 100 %).  This script fits a robust line
through a measure over the simulated level and prints the value at level 1 and at
level 6, where the marks should be 1 and 6 (``calc_limits_QA.m`` of CAT12), and the
marks they get.

Usage::

    # the images themselves, some seconds each: one label map does for all of them
    python scripts/qa_calibrate.py --label p0.nii.gz /path/to/BWP/*.nii.gz

    # or the reports of a processed set
    python scripts/qa_calibrate.py /path/to/BWP/report/*.json

The levels come from the file names (``BWPC_HC_T1_pn3_rf040pA_vx100x100x100``).
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from t1prep.cli_help import ArgumentParser  # noqa: E402

#: The measures, and the simulated factor each should follow.
MEASURES = {"NCR": "pn", "res_ECR": "pn", "ICR": "rf"}

_PATTERN = re.compile(r"pn(\d+)_rf(\d+)")


def robust_fit(x: np.ndarray, y: np.ndarray, tune: float = 4.685,
               iterations: int = 50) -> "tuple[float, float]":
    """Bisquare IRLS line fit (MATLAB's ``robustfit``): ``(intercept, slope)``."""
    design = np.vstack([np.ones_like(x), x]).T
    weights = np.ones_like(y)
    coef = np.zeros(2)
    for _ in range(iterations):
        root = np.sqrt(weights)
        new, *_ = np.linalg.lstsq(design * root[:, None], y * root, rcond=None)
        done = np.allclose(new, coef, rtol=1e-10, atol=1e-12)
        coef = new
        residual = y - design @ coef
        scale = np.median(np.abs(residual - np.median(residual))) / 0.6745
        if done or scale < 1e-12:
            break
        u = residual / (tune * scale)
        weights = np.where(np.abs(u) < 1, (1 - u**2) ** 2, 0.0)
    return float(coef[0]), float(coef[1])


def level(factor: str, value: int) -> float:
    """The simulated ``pn`` 1..9 or ``rf`` 20..100 as a level from 1 to 5."""
    return (value - 1) / 2 + 1 if factor == "pn" else (value - 20) / 20 + 1


def measure(path: Path, label) -> dict:
    """The quality of an image with the segmentation *label*, or that of a report."""
    if path.suffix == ".json":
        return json.loads(path.read_text())["qualitymeasures"]
    import nibabel as nib

    import cat_surf

    image = nib.load(path)
    if image.shape[:3] != label.shape:
        raise SystemExit(f"{path} and the label map differ in size: "
                         f"{image.shape} and {label.shape}")
    return cat_surf.vol_image_qa(image.get_fdata(dtype=np.float32),
                                 label.get_fdata(dtype=np.float32), image.affine)


def check(name: str, rows: list) -> None:
    """Fit *name* over the level of its factor and print the limits and the marks."""
    factor = MEASURES[name]
    points = [(level(factor, row[factor]), row[name]["value"], row[name]["mark"])
              for row in rows if row.get(name, {}).get("value") is not None]
    if len({point[0] for point in points}) < 3:
        print(f"{name:>8}: too few levels of {factor}")
        return
    x, value, mark = np.array(points, dtype=float).T
    (a, b), (c, d) = robust_fit(x, value), robust_fit(x, mark)
    r = np.corrcoef(x, value)[0, 1]
    print(f"{name:>8}: value {a + b:.4f} at level 1, {a + 6 * b:.4f} at 6 (r = {r:.3f}, "
          f"{len(x)} images); mark {c + d:.2f} and {c + 6 * d:.2f}")


def main(argv=None) -> None:
    """Command line."""
    parser = ArgumentParser(prog="qa_calibrate.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+", type=Path,
                        help="BWP images, or the reports of the processed ones")
    parser.add_argument("--label", help="label map of the images (0 background, 1 CSF, "
                                        "2 GM, 3 WM), on their grid")
    argv = sys.argv[1:] if argv is None else argv
    parser.exit_without_arguments(argv)
    args = parser.parse_args(argv)
    label = None
    if any(path.suffix != ".json" for path in args.files):
        if not args.label:
            parser.error("images need --label")
        import nibabel as nib

        label = nib.load(args.label)

    rows = []
    for path in args.files:
        found = _PATTERN.search(path.name)
        if not found:
            print(f"no level in the name, skipped: {path.name}")
            continue
        row = {"pn": int(found[1]), "rf": int(found[2]), **measure(path, label)}
        rows.append(row)
        print(f"{path.name}: " + ", ".join(
            f"{name} {row[name]['value']} (mark {row[name]['mark']})" for name in MEASURES
        ) + f", IQR {row['IQR']['value']}", flush=True)
    print("\nThe marks should be 1 at level 1 and 6 at level 6:")
    for name in MEASURES:
        check(name, rows)


if __name__ == "__main__":
    main()

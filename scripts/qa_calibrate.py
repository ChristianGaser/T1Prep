#!/usr/bin/env python3
"""Check the marks of the quality measures on the BrainWeb Phantom.

libCAT's ``CAT_ImageQA()`` maps the value of every measure to a mark, 1 for the
best and 6 for the worst.  The limits are those of CAT26, set on the BrainWeb
Phantom (BWP): the same brain with simulated noise (``pn``, 1 to 9 %) and intensity
inhomogeneity (``rf``, 20 to 100 %).  This script prints the marks at every simulated
level beside those CAT26 aims at, and the limits a robust line through the values
would give (``catQC/cat_tst_qa_bwpmaintest.m`` of CAT26, which also has other voxel
sizes).

Usage::

    # images and their label maps, some seconds each: p0<name>.nii belongs to <name>.nii
    python scripts/qa_calibrate.py /path/to/BWP/*.nii.gz /path/to/BWP/mri/p0*.nii

    # the same label map for all images
    python scripts/qa_calibrate.py --label truth.nii.gz /path/to/BWP/*.nii.gz

    # or the reports of a processed set
    python scripts/qa_calibrate.py /path/to/BWP/report/*.json

The levels come from the file names (``BWPC_HC_T1_pn3_rf040pA_vx100x100x100``).  A label
map of its own is what CAT26 and T1Prep rate an image with.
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

#: The simulated factor each measure follows, and the mark CAT26 aims at for a level of it.
MEASURES = {
    "NCR": ("pn", lambda pn: (pn - 1) / 2 + 1),
    "FEC": ("pn", lambda pn: (pn - 1) / 2 + 1),
    "ICR": ("rf", lambda rf: (rf - 20) / 40 + 1),
}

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


def stem(path: Path) -> str:
    """The name of an image without folder and extension."""
    return re.sub(r"\.nii(\.gz)?$", "", path.name)


def pair(files: list, label) -> list:
    """The images among *files*, each with its label map: ``(image, label map)``.

    A file called ``p0...`` is a label map, never an image.  If there are such files,
    also in *label* (a pattern for ``--label`` leaves all but the first among the
    images), every image needs its own; else *label* is that of all.
    """
    maps = [path for path in files if path.name.startswith("p0")]
    images = [path for path in files if path not in maps]
    if not maps:
        return [(path, label) for path in images]
    own = {stem(path)[2:]: path for path in [*maps, label] if path}
    alone = [path.name for path in images if stem(path) not in own]
    if alone:
        raise SystemExit(f"no label map p0{alone[0]} among the files"
                         + (f", nor for {len(alone) - 1} others" if alone[1:] else ""))
    return [(path, own[stem(path)]) for path in images]


def measure(path: Path, label) -> dict:
    """The quality of an image with its label map, or that of a report."""
    if path.suffix == ".json":
        return json.loads(path.read_text())["qualitymeasures"]
    import nibabel as nib

    import cat_surf

    image, label = nib.load(path), nib.load(label)
    if image.shape[:3] != label.shape or not np.allclose(image.affine, label.affine, atol=1e-2):
        raise SystemExit(f"{path} and its label map {label.get_filename()} are on different grids")
    return cat_surf.vol_image_qa(image.get_fdata(dtype=np.float32),
                                 label.get_fdata(dtype=np.float32), image.affine)


def check(name: str, rows: list) -> None:
    """Print the marks of *name* at every level of its factor, and the fitted limits."""
    factor, aim = MEASURES[name]
    points = [(row[factor], row[name]["value"], row[name]["mark"])
              for row in rows if row.get(name, {}).get("value") is not None]
    if not points:
        return
    level, value, mark = np.array(points, dtype=float).T
    levels = np.unique(level)
    print(f"{name}: " + ", ".join(
        f"{factor}{at:.0f} {mark[level == at].mean():.2f} ({aim(at):g})" for at in levels))
    if levels.size > 2:
        a, b = robust_fit(aim(level), value)
        print(f"     limits fitted to these images: {a + b:.4f} and {a + 6 * b:.4f} "
              f"(r = {np.corrcoef(level, value)[0, 1]:.3f}, {level.size} images)")


def main(argv=None) -> None:
    """Command line."""
    parser = ArgumentParser(prog="qa_calibrate.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+", type=Path,
                        help="BWP images and their label maps (p0<name of the image>), or the "
                             "reports of the processed images")
    parser.add_argument("--label", type=Path,
                        help="one label map for all images (0 background, 1 CSF, 2 GM, 3 WM), on "
                             "their grid")
    argv = sys.argv[1:] if argv is None else argv
    parser.exit_without_arguments(argv)
    args = parser.parse_args(argv)

    rows = []
    for path, label in pair(args.files, args.label):
        found = _PATTERN.search(path.name)
        if not found:
            print(f"no level in the name, skipped: {path.name}")
            continue
        if path.suffix != ".json" and label is None:
            parser.error("images need their label maps, or --label")
        row = {"pn": int(found[1]), "rf": int(found[2]), **measure(path, label)}
        rows.append(row)
        print(f"{path.name}: " + ", ".join(
            f"{name} {row[name]['value']} (mark {row[name]['mark']})"
            for name in MEASURES if name in row) + f", IQR {row['IQR']['value']}", flush=True)
    print("\nMean mark at every level, and in brackets the one CAT26 aims at:")
    for name in MEASURES:
        check(name, rows)


if __name__ == "__main__":
    main()

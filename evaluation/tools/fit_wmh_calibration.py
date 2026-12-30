#!/usr/bin/env python3
"""Refit the probability of white matter hyperintensities on simulated brains.

The weights and the operating point of libCAT's ``CAT_Lesions()`` (``W_CONST``,
``W_SIGNAL``, ``W_ATLAS``, ``MIN_PROB`` and ``MIN_VOLUME`` in
``Lib/CAT_Lesions.c`` of CAT-Surface) were fitted with this script on
mri_simulate renderings of one anatomy.  Rerun it when simulations of other
anatomies exist, and enter there what it prints.

``dump``  Segment every simulation and write the evidence the probability is
          computed from: the lesion signal where lesions are looked for, the WMH
          atlas and the deep grey nuclei.
``fit``   Logistic regression of the true WMH fraction on the signal and the log
          prior, validated on held-out WMH grades and noise levels, then a table
          of operating points (threshold x minimum size): lesions found, false
          clusters, voxel precision, false volume on WMH-free images, and the
          bias of the lesion volume.

    python evaluation/tools/fit_wmh_calibration.py dump --sims DIR --work DIR
    python evaluation/tools/fit_wmh_calibration.py fit --sims DIR --work DIR
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

_spec = importlib.util.spec_from_file_location(
    "eval_phantom", Path(__file__).with_name("eval_phantom.py")
)
ep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ep)

#: Offset of the prior in the logarithm
PRIOR_EPS = 0.01
#: Deep grey nuclei of Neuromorphometrics, where ``CAT_LesionsExclude()`` lets no
#: lesion be
DEEP_GM = (23, 30, 36, 37, 55, 56, 57, 58, 59, 60, 61, 62, 75, 76)


def dump_one(scan: Path, out: Path) -> None:
    """Segment one simulation and write its evidence on the grid of the scan."""
    import cat_surf
    import nibabel as nib
    from scipy.ndimage import affine_transform, map_coordinates

    from t1prep import _segmentation as segmentation
    from t1prep.nn.models import prepare_model_files
    from t1prep.nn.networks import Networks
    from t1prep.segment import load_scan

    prepare_model_files()
    t1 = load_scan(str(scan))
    vol_segment = cat_surf.vol_segment
    result = {}

    def keep(*args, **kw):
        result.update(vol_segment(*args, **{**kw, "corrected": True}))
        return result

    segmentation.cat_surf.vol_segment = keep
    # libCAT looks for lesions before it removes the vessels from the label map
    seg = segmentation.segment(t1, Networks(), lesions=True, vessels=False)

    # The signal of CAT_Lesions() on the grid it works on
    to_scan = np.linalg.inv(seg.to_grid)
    image = affine_transform(result["corrected"], to_scan[:3, :3], to_scan[:3, 3],
                             seg.grid_label.shape, order=1)
    label = np.clip(seg.grid_label, 0, 3)
    zooms = nib.affines.voxel_sizes(seg._grid_affine)
    image = cat_surf.vol_las(image, label, zooms, hold_peaks=True, strength=0.0)["las"]

    atlas = segmentation.template("cat_wmh")
    to_atlas = np.linalg.inv(atlas.affine) @ seg._template
    prior = np.asanyarray(atlas.dataobj, dtype=np.float32)
    at = np.moveaxis(np.nan_to_num(seg._iy) @ to_atlas[:3, :3].T + to_atlas[:3, 3], -1, 0)
    prior = map_coordinates(prior / prior.max(), at.astype(np.float32), order=1)
    del at
    regions = segmentation.template("Neuromorphometrics")
    regions = cat_surf.vol_partition_atlas_to_image(
        np.asanyarray(regions.dataobj), seg._iy, np.linalg.inv(regions.affine) @ seg._template
    )
    _, signal, _ = cat_surf.vol_lesions(image, label, prior, zooms)
    evidence = {
        "signal": np.nan_to_num(signal),
        "cand": np.isfinite(signal),
        "prior": prior,
        "deepgm": np.isin(regions, DEEP_GM),
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, data in evidence.items():
        data = affine_transform(data.astype(np.float32), seg.to_grid[:3, :3], seg.to_grid[:3, 3],
                                t1.shape, order=1)
        nib.save(seg.image(data, np.float32), str(out / f"feat_{name}.nii"))


def dump(sims: Path, work: Path, jobs: int) -> None:
    """:func:`dump_one` for every simulation, each in a process of its own."""

    def one(c):
        out = work / c["desc"]
        out.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, __file__, "_dump", str(c["t1"]), str(out / "feat")]
        with open(out / "segment.log", "w") as log:
            code = subprocess.run(
                cmd, stdout=log, stderr=subprocess.STDOUT, check=False
            ).returncode
        return c["desc"], code

    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        for desc, code in pool.map(one, ep.discover_sims(sims)):
            print(f"{desc}: {'ok' if code == 0 else f'exit {code}'}", flush=True)


def load(sims: Path, work: Path) -> list[dict]:
    """Features and truth of every dumped case, on the truth's grid (cropped)."""
    import nibabel as nib
    from scipy import ndimage as ndi

    cases = []
    for c in ep.discover_sims(sims):
        feat = work / c["desc"] / "feat"
        if not (feat / "feat_signal.nii").exists():
            continue
        gt = nib.load(str(c["gt"]))
        zooms = gt.header.get_zooms()[:3]

        def grid(name, feat=feat, gt=gt):
            return ep._on_grid(nib.load(str(feat / f"feat_{name}.nii")), gt)

        cand0 = grid("cand") > 0.5
        box = ndi.find_objects(cand0.astype(np.uint8))[0]
        box = tuple(slice(max(b.start - 8, 0), b.stop + 8) for b in box)
        label = np.asarray(gt.dataobj, np.float32)[box]
        cand0 = cand0[box]
        cases.append(
            {
                "desc": c["desc"],
                "vx": float(np.prod(zooms)),
                "label": label,
                "frac": np.clip(label - 3, 0, 1),
                "hp": grid("signal")[box],
                "prior": grid("prior")[box],
                "cand": cand0 & ~(grid("deepgm")[box] > 0.5),
            }
        )
    return cases


def design(c):
    m = c["cand"]
    return np.stack(
        [np.ones(m.sum()), c["hp"][m], np.log(c["prior"][m] + PRIOR_EPS)], 1
    )


def fit(cases: list[dict], n_neg: int = 300000) -> np.ndarray:
    """Logistic regression, soft targets, negatives subsampled and reweighted."""
    from scipy.optimize import minimize

    rng = np.random.default_rng(0)
    X, Y, W = [], [], []
    for c in cases:
        f, y = design(c), c["frac"][c["cand"]]
        pos, neg = np.flatnonzero(y > 0), np.flatnonzero(y == 0)
        take = rng.choice(neg, min(n_neg, neg.size), replace=False)
        X += [f[pos], f[take]]
        Y += [y[pos], y[take]]
        W += [np.ones(pos.size), np.full(take.size, neg.size / max(take.size, 1))]
    X, Y, W = np.concatenate(X), np.concatenate(Y), np.concatenate(W)

    def loss(beta):
        z = X @ beta
        p = 1.0 / (1.0 + np.exp(-z))
        value = (W * (np.logaddexp(0, z) - Y * z)).sum() / W.sum()
        return value, X.T @ (W * (p - Y)) / W.sum()

    return minimize(loss, np.array([-4.0, 20.0, 1.0]), jac=True, method="L-BFGS-B").x


def operating_point(cases, beta, threshold, min_mm3):
    """Lesions found, false clusters, precision, false and total volume."""
    from scipy import ndimage as ndi

    found = n = false = 0
    prec, clean, bias = [], [], []
    for c in cases:
        found_at = np.zeros(c["cand"].shape, bool)
        found_at[c["cand"]] = design(c) @ beta > np.log(threshold / (1 - threshold))
        lab, _ = ndi.label(found_at, structure=np.ones((3, 3, 3)))
        size = np.bincount(lab.ravel()) * c["vx"]
        size[0] = 0
        mask = (size >= min_mm3)[lab]
        comp, k = ndi.label(c["label"] > 3.5)
        lab, j = ndi.label(mask, structure=np.ones((3, 3, 3)))
        if j:
            false += int(
                j - (ndi.maximum(c["frac"] > 0, lab, np.arange(1, j + 1)) > 0).sum()
            )
        if k:
            n += k
            found += int((ndi.maximum(mask, comp, np.arange(1, k + 1)) > 0).sum())
            prec.append(((mask & (c["frac"] > 0)).sum()) / max(mask.sum(), 1))
            bias.append((mask.sum() - c["frac"].sum()) * c["vx"] / 1000)
        else:
            clean.append(mask.sum() * c["vx"] / 1000)
    return (
        found,
        n,
        false,
        np.mean(prec),
        np.mean(clean) if clean else np.nan,
        np.mean(bias),
    )


def _grade(desc: str) -> str:
    m = re.search(r"Wmh\d+", desc)
    return m.group(0) if m else ""


def _snr(desc: str) -> str:
    m = re.search(r"snr\d+", desc)
    return m.group(0) if m else ""


def run_fit(sims: Path, work: Path) -> None:
    cases = load(sims, work)
    print(f"{len(cases)} cases: {[c['desc'] for c in cases]}")
    for name, key in (("WMH grade", _grade), ("SNR", _snr)):
        for held in sorted({key(c["desc"]) for c in cases} - {""}):
            train = [c for c in cases if key(c["desc"]) != held]
            print(f"  held out {name} {held}: beta {np.round(fit(train), 3)}")
    beta = fit(cases)
    print(f"\nall cases: W_CONST, W_SIGNAL, W_ATLAS = {tuple(round(float(b), 3) for b in beta)}")
    print(
        "threshold  min mm3   found     false  precision  WMH-free ml  volume bias ml"
    )
    for threshold in (0.05, 0.1, 0.2, 0.3):
        for min_mm3 in (10, 30, 62.5):
            f, n, fp, pr, cl, vb = operating_point(cases, beta, threshold, min_mm3)
            print(
                f"   {threshold:4.2f}    {min_mm3:6.1f}  {f:4d}/{n:<4d} {fp:5d}"
                f"    {pr:5.2f}      {cl:6.2f}       {vb:+6.2f}"
            )


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["_dump"]:  # internal: one simulation, own process
        dump_one(Path(argv[1]), Path(argv[2]))
        return 0
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("dump", "fit"):
        p = sub.add_parser(name)
        p.add_argument(
            "--sims",
            type=Path,
            default=ep.DATA,
            help="mri_simulate folder (default: the repo's)",
        )
        p.add_argument("--work", type=Path, required=True, help="dump directory")
        if name == "dump":
            p.add_argument("--jobs", type=int, default=2, help="parallel segmentations")
    args = parser.parse_args(argv)
    if args.command == "dump":
        dump(args.sims, args.work, args.jobs)
    else:
        run_fit(args.sims, args.work)
    return 0


if __name__ == "__main__":
    sys.exit(main())

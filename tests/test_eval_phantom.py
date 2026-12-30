"""The arithmetic behind ``evaluation/tools/eval_phantom.py``.

The phantom evaluation itself is a manual, ~15-minute test.  What it reports
is only as good as these helpers, so they are checked here on synthetic
volumes whose answers are known in closed form.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from t1prep.utils import get_filenames  # noqa: E402

_PATH = _ROOT / "evaluation" / "tools" / "eval_phantom.py"
_spec = importlib.util.spec_from_file_location("eval_phantom", _PATH)
ep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ep)


def test_fractions_split_the_label_and_sum_to_one():
    label = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    f = ep.tissue_fractions(label)
    total = f["CSF"] + f["GM"] + f["WM"]
    np.testing.assert_allclose(total[2:], 1.0)  # inside the brain
    np.testing.assert_allclose(f["GM"][5], 0.5)  # 2.5 = half GM, half WM
    np.testing.assert_allclose(f["WM"][5], 0.5)
    np.testing.assert_allclose(f["WM"][-2:], 1.0)  # WMH counts as WM
    np.testing.assert_allclose(f["CSF"][1], 0.5)  # half CSF, half background


def test_soft_dice_bounds():
    a = np.array([0.2, 0.8, 1.0])
    assert ep.soft_dice(a, a) == pytest.approx(1.0)
    assert ep.soft_dice(a, np.zeros_like(a)) == pytest.approx(0.0)


def _pv_label(radius, shape=(64, 64, 64)):
    """WM ball of the given radius in GM, with partial volume at its edge."""
    grid = np.indices(shape) - (np.array(shape)[:, None, None, None] - 1) / 2.0
    dist = np.sqrt((grid**2).sum(0))
    return (2.0 + np.clip(radius - dist + 0.5, 0, 1)).astype(np.float32)


@pytest.mark.parametrize("grow", [0.0, 0.3, -0.3, 1.0, -1.0])
def test_boundary_shift_measures_the_displacement(grow):
    # The GM/WM surface (2.5) of the prediction lies ``grow`` voxels of
    # 0.5 mm outside the true one.  The curvature term is grow / radius.
    pytest.importorskip("skimage")
    zooms = (0.5, 0.5, 0.5)
    shift = ep.boundary_shift(_pv_label(20.0), _pv_label(20.0 + grow), 2.5, zooms)
    assert shift == pytest.approx(grow * 0.5, abs=0.06 * abs(grow) * 0.5 + 1e-9)


def test_local_noise_recovers_the_sd():
    rng = np.random.default_rng(0)
    img = 100 + rng.normal(0, 5, (48, 48, 48)).astype(np.float32)
    mask = np.zeros(img.shape, bool)
    mask[4:-4, 4:-4, 4:-4] = True
    assert ep.local_noise(img, mask) == pytest.approx(5.0, rel=0.03)


def test_lowfreq_cv_sees_a_bias_field_but_not_noise():
    rng = np.random.default_rng(1)
    mask = np.zeros((48, 48, 48), bool)
    mask[4:-4, 4:-4, 4:-4] = True
    flat = 100 + rng.normal(0, 5, mask.shape).astype(np.float32)
    ramp = flat * np.linspace(0.8, 1.2, 48)[:, None, None]
    zooms = (1.0, 1.0, 1.0)
    assert ep.lowfreq_cv(flat, mask, zooms) < 0.01
    assert ep.lowfreq_cv(ramp, mask, zooms) > 0.05


@pytest.mark.parametrize(
    "direction, value, expected",
    [
        ("higher", 0.95, "ok"),
        ("higher", 0.90, "REGRESSED"),
        ("higher", 0.99, "improved"),
        ("lower", 0.99, "REGRESSED"),
        ("lower", 0.90, "improved"),
        ("both", 0.90, "REGRESSED"),
        ("both", 0.99, "REGRESSED"),
        ("both", float("nan"), "REGRESSED"),
    ],
)
def test_compare_follows_the_direction(direction, value, expected):
    pin = {"value": 0.95, "tol": 0.01, "direction": direction}
    assert ep.compare(value, pin) == expected


def test_strict_turns_improvements_into_failures():
    pin = {"value": 0.95, "tol": 0.01, "direction": "higher"}
    assert ep.compare(0.99, pin, strict=True) == "REGRESSED"


def test_pins_take_the_larger_of_spread_and_floor():
    runs = [
        {"metrics": {"GM_dice": 0.930, "thick_r": 0.90}},
        {"metrics": {"GM_dice": 0.934, "thick_r": 0.90}},
    ]
    pins = ep.make_pins(runs)
    assert pins["GM_dice"]["value"] == pytest.approx(0.932)
    assert pins["GM_dice"]["tol"] == pytest.approx(3 * 0.004)  # spread wins
    assert pins["thick_r"]["tol"] == pytest.approx(0.01)  # floor wins
    assert "WM_dice" not in pins  # never measured


def test_every_metric_has_a_valid_direction():
    for name, (direction, abs_floor, rel_floor) in ep.METRICS.items():
        assert direction in ("higher", "lower", "both"), name
        assert abs_floor > 0 or rel_floor > 0, f"{name} needs a tolerance floor"


def test_hook_records_the_partition_masks(tmp_path):
    # The manual run loads the hook as sitecustomize into T1Prep's processes.
    # Here it follows a segmentation that returns two synthetic hemispheres,
    # with a deep nucleus to fill in each and a cerebellum to clear.
    import json
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    (tmp_path / "hook").mkdir()
    (tmp_path / "hook" / "sitecustomize.py").write_text(ep.HOOK)
    out = tmp_path / "out"
    code = """
import types
import nibabel as nib, numpy as np
import sitecustomize
from t1prep import _segmentation

shape = (88, 60, 64)
x, y, z = np.indices(shape)
side = x >= 44
r = np.sqrt((np.abs(x - 43.5) - 19)**2 + (y - 30)**2 + (z - 38)**2)
bridge = (np.abs(x - 43.5) < 8) & (np.abs(y - 30) < 4) & (np.abs(z - 38) < 4)
below = np.sqrt((x - 43.5)**2 + (y - 30)**2 + (z - 10)**2) < 8
p0 = np.select([(r < 14) | bridge, (r < 18) | below, r < 21], [3, 2, 1], 0).astype(np.float32)
p0[r < 4] = 2                                    # deep grey matter
atlas = np.where(p0 == 3, 2 + 39 * side, np.where(p0 == 2, 3 + 39 * side, 0))
atlas[r < 4] = (12 + 39 * side)[r < 4]
atlas[below] = (8 + 39 * side)[below]
image = nib.Nifti1Image(atlas.astype(np.uint8), np.eye(4))
none = nib.Nifti1Image(np.zeros(shape, np.uint8), np.eye(4))
_segmentation.template = lambda name: image if name == "IBSR" else none
half = nib.Nifti1Image(np.zeros([2 * n for n in shape], np.float32), np.diag([0.5, 0.5, 0.5, 1]))
seg = types.SimpleNamespace(
    grid_label=p0, _iy=np.stack([x, y, z], -1).astype(np.float32), _template=np.eye(4),
    _grid_affine=np.eye(4), to_grid=np.eye(4), t1=none, lh=half, rh=half)
sitecustomize._masks(_segmentation, seg)
assert _segmentation.segment.__module__ == "sitecustomize"
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(tmp_path / "hook"), str(root / "src"), *(p for p in sys.path if p)]
    )
    env["T1PREP_EVAL_GT_OUT"] = str(out)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    info = json.loads((out / "gt_hook.json").read_text())
    for side in ("lh", "rh"):
        assert info[side]["fill_voxels"] > 0
        assert info[side]["excluded_voxels"] > 0
        assert info[side]["fill_agreement"] == pytest.approx(1.0)
        for kind in ("fill", "excl"):
            assert (out / f"{side}.{kind}.mask.nii").exists()


def test_csf_errors_land_in_their_zone():
    # A 1 mm "head": WM ball, GM shell, 4 mm CSF shell, and a CSF ventricle
    # deep inside.  The prediction loses the outer 2 mm of CSF only, as an
    # over-tight brain mask would: the error belongs to the rim alone.
    shape = (96, 96, 96)
    grid = np.indices(shape) - 47.5
    r = np.sqrt((grid**2).sum(0))
    label = np.select([r <= 20, r <= 36, r <= 40], [3.0, 2.0, 1.0], 0.0)
    vent = np.sqrt(((grid - np.array([0, 0, 8])[:, None, None, None]) ** 2).sum(0)) <= 6
    label[vent] = 1.0
    pred = np.where(r > 38, 0.0, label)
    f = ep.tissue_fractions
    zones = ep.csf_by_zone(label, f(label)["CSF"], f(pred)["CSF"], (1.0, 1.0, 1.0))
    lost = (label[(r > 38)] == 1.0).sum() / 1000.0
    assert zones["csf_err_rim_ml"] == pytest.approx(
        -lost, abs=0.01
    )  # rounded to 0.01 ml
    assert zones["csf_err_ventricles_ml"] == 0
    assert zones["csf_err_sulci_ml"] == 0


def test_wmh_scores_see_through_a_mask_that_flags_everything():
    # Flagging all of white matter "finds" every lesion; precision and the
    # flagged volume are what expose it.
    shape = (40, 40, 40)
    label = np.full(shape, 3.0, np.float32)
    label[10:13, 10:13, 10:13] = 4.0  # one 27-voxel lesion
    exact = np.where(label > 3.5, 0.9, 0.0).astype(np.float32)
    everything = np.full(shape, 0.2, np.float32)
    good = ep.wmh_scores(label, exact, 1.0)
    bad = ep.wmh_scores(label, everything, 1.0)
    assert good["found"] == bad["found"] == 1
    assert good["precision"] == pytest.approx(1.0)
    assert bad["precision"] < 0.01
    assert bad["flagged_ml"] == pytest.approx(64.0)
    assert good["dice_t050"] == pytest.approx(1.0) and bad["dice_t050"] == 0


# ---------------------------------------------------------------------------
# Euler number (surface convention)
# ---------------------------------------------------------------------------


def _grid(n=41):
    z, y, x = np.mgrid[:n, :n, :n] - n // 2
    return x, y, z


def _ball(radius, shift=0):
    x, y, z = _grid()
    return (x - shift) ** 2 + y ** 2 + z ** 2 < radius ** 2


def _torus(big=10, small=4, shift=0):
    x, y, z = _grid()
    r = np.sqrt((x - shift) ** 2 + y ** 2)
    return (r - big) ** 2 + z ** 2 < small ** 2


@pytest.mark.parametrize(
    "shape, expected",
    [
        (lambda: _ball(12), 2),                               # sphere
        (lambda: _torus(), 0),                                # one handle
        (lambda: _torus(big=5, small=2, shift=-10)
         | _torus(big=5, small=2, shift=10), 0),              # two rings,
                                                              # 6 voxels apart
        (lambda: _ball(12) & ~_ball(5), 4),                   # enclosed cavity
        (lambda: _ball(6, shift=-10) | _ball(6, shift=10), 4),  # two components
    ],
    ids=["ball", "torus", "two-tori", "cavity", "two-balls"],
)
def test_euler_number_uses_the_surface_convention(shape, expected):
    vol = np.where(shape(), 3.0, 1.0)
    assert ep._euler_number(vol) == expected


def test_euler_number_of_a_double_torus():
    # Two rings that overlap in the middle make one genus-2 solid.
    double = _torus(big=8, small=3, shift=-8) | _torus(big=8, small=3, shift=8)
    assert ep._euler_number(np.where(double, 3.0, 1.0)) == -2


def test_a_missing_scikit_image_is_named_before_the_long_run(tmp_path, monkeypatch):
    monkeypatch.setattr(ep.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(ep, "run", lambda *args: pytest.fail("T1Prep was started"))
    with pytest.raises(SystemExit, match="scikit-image"):
        ep.main(["run", "--work", str(tmp_path)])


def test_the_wmh_outputs_are_looked_for_under_the_names_t1prep_gives_them(tmp_path):
    scan = "sub_desc-snr25Wmh2_T1w"
    for name in (scan, "sub_desc-Wmh2Clean_dseg"):
        (tmp_path / f"{name}.nii.gz").touch()
    case, = ep.discover_sims(tmp_path)
    assert (case["desc"], case["bname"]) == ("snr25Wmh2", scan)
    assert case["gt"].name == "sub_desc-Wmh2Clean_dseg.nii.gz"
    names = get_filenames(False, case["bname"], "", "", "", "nii")
    assert names["WMH_volume"] == f"p4{scan}.nii"

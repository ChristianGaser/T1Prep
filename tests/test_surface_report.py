"""Tests for the merge of the surface measures into the report.

Each hemisphere writes its measures (glued sulci, thickness distribution,
barrier reference, a failed spherical inflation) to a sidecar of its own;
``merge_surface_measures`` folds them into ``qualitymeasures``.
"""

import json

import pytest

# Allow running tests without installing the package (repo checkout / editable dev)
import sys as _sys
from pathlib import Path as _Path
_SRC = _Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in _sys.path:
    _sys.path.insert(0, str(_SRC))

from t1prep.report import HIGH_FACTOR, LOWER_CUT, merge_surface_measures


@pytest.fixture
def merge(tmp_path):
    """Merge the given sidecars into a report and return its measures."""

    def run(measures=None, **sidecars):
        report = tmp_path / "log_SUB01.json"
        report.write_text(json.dumps({"qualitymeasures": measures or {}}))
        for hemi, data in sidecars.items():
            (tmp_path / f"SUB01_glued-{hemi}.json").write_text(json.dumps(
                {"hemi": hemi, "report_file": report.name, **data}))
        merge_surface_measures(str(tmp_path), "SUB01")
        assert not list(tmp_path.glob("*_glued-*.json"))
        return json.loads(report.read_text())["qualitymeasures"]

    return run


def test_glued_sulci(merge):
    qa = merge({"euler_lh": {"value": 2}},
               lh={"glued_vertices": 5, "glued_fraction": 0.005},
               rh={"glued_vertices": 1, "glued_fraction": 0.0009})
    assert qa["glued_lh"]["value"] == pytest.approx(0.5)
    assert qa["glued_rh"]["value"] == pytest.approx(0.09)
    assert qa["euler_lh"] == {"value": 2}      # existing measures preserved


def test_without_sidecars_nothing_changes(merge):
    assert merge({"euler_lh": {"value": 2}}) == {"euler_lh": {"value": 2}}


def test_thickness_distribution(merge):
    qa = merge(lh={"thickness_median": 2.4, "thickness_upper_skewness": 0.45,
                   "thickness_high_fraction": 0.02},
               rh={"thickness_median": 2.3, "thickness_upper_skewness": 0.15,
                   "thickness_high_fraction": 0.005})
    assert qa["thickness_skew_lh"]["value"] == pytest.approx(0.45)
    assert qa["thickness_skew_rh"]["value"] == pytest.approx(0.15)
    assert qa["thickness_high_lh"]["value"] == pytest.approx(2.0)
    assert qa["thickness_high_rh"]["value"] == pytest.approx(0.5)
    assert qa["thickness_skew_asym"]["value"] == pytest.approx(0.30)


def test_a_sidecar_contributes_what_it_has(merge):
    """... and no asymmetry is reported for one side."""
    qa = merge(lh={"glued_fraction": 0.001, "barrier_reference": None},
               rh={"thickness_upper_skewness": 0.2,
                   "thickness_high_fraction": 0.01})
    assert set(qa) == {"glued_lh", "thickness_skew_rh", "thickness_high_rh"}


def test_barrier_reference(merge):
    qa = merge(lh={"barrier_reference": 2.6, "barrier_reference_shared": 2.5},
               rh={"barrier_reference": 2.4, "barrier_reference_shared": 2.5})
    assert qa["barrier_ref_lh"]["value"] == pytest.approx(2.6)
    assert qa["barrier_ref_rh"]["value"] == pytest.approx(2.4)
    assert qa["barrier_ref_shared"]["value"] == pytest.approx(2.5)


def test_barrier_reference_of_one_hemisphere(merge):
    qa = merge(lh={"barrier_reference": 2.6, "barrier_reference_shared": None})
    assert set(qa) == {"barrier_ref_lh"}


def test_failed_inflation(merge):
    qa = merge(lh={"sphere_map_degree": 0.0, "sphere_map_folded": 0.4887})
    assert qa["sphere_map_lh"]["value"] == 0.0
    assert "inflation" in qa["sphere_map_lh"]["desc"]
    assert "48.9%" in qa["sphere_map_lh"]["desc"]


def test_the_descriptions_name_the_limits_of_cat_surf():
    """The report states the limits, cat-surf applies them."""
    cat_surf = pytest.importorskip("cat_surf")
    if not hasattr(cat_surf, "thickness_shape"):
        pytest.skip("installed cat-surf has no thickness_shape")
    values = [LOWER_CUT - 0.01] * 3 + [LOWER_CUT, 2.0, 2.0, 2.0, 2.0,
                                       2.0 * HIGH_FACTOR - 0.01,
                                       2.0 * HIGH_FACTOR + 0.01]
    assert (cat_surf.thickness_shape(values)
            == cat_surf.thickness_shape(values, LOWER_CUT, HIGH_FACTOR))
    for cut, factor in ((LOWER_CUT + 0.01, HIGH_FACTOR),
                        (LOWER_CUT, HIGH_FACTOR + 0.02)):
        assert (cat_surf.thickness_shape(values)
                != cat_surf.thickness_shape(values, cut, factor))

"""Tests for the spherical inflation of a hemisphere and its failure.

``surf_to_sphere`` is replaced by stubs, so these tests only check what
``_inflate_to_sphere`` does with each outcome: a sphere, a failed inflation
(``SphereMapError`` from cat-surf 1.2.4 on), and the fold-removal abort of
cat-surf <= 1.1.6, which is retried without the fold removal.
"""

import logging

import pytest

# Allow running tests without installing the package (repo checkout / editable dev)
import sys as _sys
from pathlib import Path as _Path
_SRC = _Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in _sys.path:
    _sys.path.insert(0, str(_SRC))

se = pytest.importorskip("t1prep.surface_estimation")

SPHERE = ("vertices", "faces")
LOG = logging.getLogger("test_sphere_inflation")


class FakeSphereMapError(RuntimeError):
    """Stands in for cat_surf.SphereMapError, with its measures."""

    def __init__(self, message, degree=0.0, folded=0.45):
        super().__init__(message)
        self.degree = degree
        self.folded = folded


def _stub(monkeypatch, outcomes, map_error=FakeSphereMapError):
    """surf_to_sphere returning or raising *outcomes* in turn."""
    calls = []

    def fake(vertices, faces, **kw):
        calls.append(kw)
        outcome = outcomes[len(calls) - 1]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(se.cat_surf, "surf_to_sphere", fake)
    if map_error is None:
        monkeypatch.delattr(se.cat_surf, "SphereMapError", raising=False)
    else:
        monkeypatch.setattr(se.cat_surf, "SphereMapError", map_error,
                            raising=False)
    return calls


def test_sphere_is_returned(monkeypatch):
    calls = _stub(monkeypatch, [SPHERE])
    assert se._inflate_to_sphere(None, None, LOG) == (SPHERE, None)
    assert len(calls) == 1
    assert calls[0]["relax"] and calls[0]["stop_at"] == 6
    assert "remove_folds" not in calls[0]


def test_failed_inflation_is_not_retried(monkeypatch, caplog):
    calls = _stub(monkeypatch, [FakeSphereMapError("degree 0", 0.0, 0.49)])
    with caplog.at_level(logging.WARNING):
        sphere, failure = se._inflate_to_sphere(None, None, LOG)
    assert sphere is None
    assert failure == {"degree": 0.0, "folded": 0.49}
    # the inflation is deterministic: running it again cannot help
    assert len(calls) == 1
    assert "no spherical registration" in caplog.text


def test_fold_removal_abort_keeps_the_folds(monkeypatch):
    calls = _stub(monkeypatch, [RuntimeError("CAT_SphereRemoveFolds failed"),
                                SPHERE])
    assert se._inflate_to_sphere(None, None, LOG) == (SPHERE, None)
    assert len(calls) == 2
    assert calls[1]["remove_folds"] is False


def test_failed_inflation_found_on_the_retry(monkeypatch):
    calls = _stub(monkeypatch, [RuntimeError("CAT_SphereRemoveFolds failed"),
                                FakeSphereMapError("folded")])
    sphere, failure = se._inflate_to_sphere(None, None, LOG)
    assert sphere is None and failure["degree"] == 0.0
    assert len(calls) == 2


def test_old_cat_surf_retries_and_reraises(monkeypatch):
    # without SphereMapError every RuntimeError is the fold-removal abort;
    # one that the retry hits as well is not swallowed
    calls = _stub(monkeypatch, [RuntimeError("first"), RuntimeError("second")],
                  map_error=None)
    with pytest.raises(RuntimeError, match="second"):
        se._inflate_to_sphere(None, None, LOG)
    assert len(calls) == 2


def test_report_carries_the_failure(tmp_path):
    """The sidecar measures of a failed inflation reach the report."""
    import json

    from t1prep.report import merge_surface_measures

    report = tmp_path / "sub_report.json"
    report.write_text(json.dumps({"qualitymeasures": {}}))
    (tmp_path / "sub_glued-lh.json").write_text(json.dumps({
        "hemi": "lh", "report_file": report.name,
        "sphere_map_degree": 0.0, "sphere_map_folded": 0.4887,
    }))
    merge_surface_measures(str(tmp_path), "sub")
    qa = json.loads(report.read_text())["qualitymeasures"]
    assert qa["sphere_map_lh"]["value"] == 0.0
    assert "inflation" in qa["sphere_map_lh"]["desc"]

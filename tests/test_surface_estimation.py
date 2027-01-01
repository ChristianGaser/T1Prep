"""Tests for :mod:`t1prep.surface_estimation`.

The surfaces come from one call, ``cat_surf.cli.surf_estimate``.  Most tests
replace it by a stub and check what T1Prep makes of it: the files it asks for,
the settings it passes, the steps it reports and the sidecar it writes.  The
last one runs the real call on a small shell.
"""

import json
import logging
import os

import numpy as np
import pytest

# Allow running tests without installing the package (repo checkout / editable dev)
import sys as _sys
from pathlib import Path as _Path
_SRC = _Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in _sys.path:
    _sys.path.insert(0, str(_SRC))

from t1prep.utils import DATA_PATH_T1PREP

se = pytest.importorskip("t1prep.surface_estimation")

NAMES_TSV = DATA_PATH_T1PREP / "Names.tsv"

#: What the call returns for a hemisphere without any problem.
INFO = {
    "n_vertices": 1000, "euler": 2, "area_total": 900.0,
    "barrier_reference": 2.6, "barrier_reference_shared": 2.5,
    "glued_sulci": {"n_vertices": 1000, "glued_vertices": 5,
                    "glued_fraction": 0.005, "contact_pairs": 4,
                    "area": 900.0},
    "thickness_shape": {"n_vertices": 1000, "median": 2.4,
                        "upper_skewness": 0.2, "high_fraction": 0.01},
    "sphere_failed": False, "sphere_folds_kept": False,
    "sphere_map": {"degree": 1.0, "folded": 0.0, "coverage": 1.0,
                   "n_nonfinite": 0, "n_triangles": 1996},
    "removed": [],
}
FAILED_SPHERE = {
    "sphere_failed": True,
    "sphere_map": {"degree": 0.0, "folded": 0.4887, "coverage": 0.3,
                   "n_nonfinite": 0, "n_triangles": 1996},
}
#: The steps of the chain, in the order the library runs them.
STEPS = ["projection-based thickness", "marching cubes", "mesh reduction",
         "deformation", "thickness on the surface", "pial and white surfaces",
         "folding correction", "vertex area", "surface QA", "spherical map",
         "spherical registration"]


class Subject:
    """A subject folder with two label maps, and the stubbed call."""

    def __init__(self, tmp_path, monkeypatch):
        self.root = tmp_path
        for folder in ("mri", "surf", "report"):
            (tmp_path / folder).mkdir()
        for hemi in ("lh", "rh"):
            (tmp_path / "mri" / f"{hemi}.seg.SUB01.nii").write_bytes(b"")
        self.info = dict(INFO)
        self.steps = STEPS
        self.error = None
        self.calls = []
        self.labels = []
        monkeypatch.setattr(se.cs_cli, "surf_estimate", self.estimate,
                            raising=False)

        class Bar(se.ProgressBar):
            def step(bar, label):
                self.labels.append(label)

        monkeypatch.setattr(se, "ProgressBar", Bar)

    def estimate(self, label_file, step=None, **kwargs):
        self.calls.append((label_file, kwargs))
        for name in self.steps:
            step(name, None)
            os.write(1, b"C library: something about " + name.encode() + b"\n")
            if self.error is not None:
                raise self.error
            step(name, 1.9)
        return json.loads(json.dumps(self.info))

    def run(self, side="left", **settings):
        settings = {
            "bname": "SUB01", "mri_dir": str(self.root / "mri"),
            "surf_dir": str(self.root / "surf"), "nii_ext": "nii",
            "names_tsv": str(NAMES_TSV),
            "report_log": str(self.root / "report" / "SUB01.log"),
            "surf_templates_dir": "/templates",
            "atlas_templates_dir": "/atlases",
            "atlas_surf": "'aparc_DK40','aparc_a2009s'", **settings}
        return se.surface_estimation(side=side, **settings)

    @property
    def kwargs(self):
        (_, kwargs), = self.calls
        return kwargs

    @property
    def log(self):
        return (self.root / "report" / "SUB01.log").read_text()

    def sidecar(self, hemi="lh"):
        path = self.root / "report" / f"SUB01_glued-{hemi}.json"
        return json.loads(path.read_text())


@pytest.fixture
def subject(tmp_path, monkeypatch):
    return Subject(tmp_path, monkeypatch)


def test_files_of_a_full_run(subject):
    assert subject.run("right") == 0
    (label, kw), = subject.calls
    assert label == os.path.join("mri", "rh.seg.SUB01.nii")
    assert kw["contra_file"] == os.path.join("mri", "lh.seg.SUB01.nii")
    assert kw["central_file"] == os.path.join("surf", "rh.central.SUB01.gii")
    assert kw["thickness_file"] == os.path.join("surf", "rh.thickness.SUB01")
    assert kw["pbt_file"] == os.path.join("surf", "rh.pbt.SUB01")
    assert kw["area_file"] == os.path.join("surf", "rh.area.SUB01")
    assert "pial" in kw["pial_file"] and "white" in kw["white_file"]
    assert kw["template_files"] == ("/templates/rh.central.freesurfer.gii",
                                    "/templates/rh.sphere.freesurfer.gii")
    assert [a for a, _ in kw["annots"]] == ["/atlases/rh.aparc_DK40.annot",
                                            "/atlases/rh.aparc_a2009s.annot"]
    assert all(out.startswith(os.path.join("surf", "rh."))
               for _, out in kw["annots"])
    assert "gmt_file" not in kw and "ppm_file" not in kw
    assert kw["initial_surf_file"] is None


def test_bids_names_and_template_names(subject):
    """The outputs are named L/R, the templates lh./rh. in either case."""
    names = se.NameTable(str(NAMES_TSV))
    own, other = (names.substitute("Hemi_volume", 2, bname="SUB01", hemi=h,
                                   nii_ext="nii") for h in "LR")
    for name in (own, other):
        (subject.root / "mri" / name).write_bytes(b"")
    subject.run(bids_naming=1)
    (label, kw), = subject.calls
    assert label == os.path.join("mri", own)
    assert kw["contra_file"] == os.path.join("mri", other)
    for atlas, out in kw["annots"]:
        assert os.path.basename(atlas).startswith("lh.")
        assert "hemi-L" in out


def test_settings_are_passed_on(subject):
    subject.run(pre_fwhm=2.0, median_filter=1, amap=1, vessel=0,
                correct_folding=1, shared_barrier_ref=0, debug=1)
    kw = subject.kwargs
    assert kw["pre_fwhm"] == 2.0 and kw["median_filter"] == 1
    assert kw["amap"] is True and kw["vessel"] is False
    assert kw["correct_folding"] is True and kw["pial_white"] is True
    assert kw["contra_file"] is None and kw["verbose"] is True
    assert kw["gmt_file"] and kw["ppm_file"]          # kept with --debug


def test_without_registration_and_pial_white(subject):
    """What ``--fast`` asks for."""
    subject.steps = [s for s in STEPS if "spher" not in s and "pial" not in s]
    subject.run(estimate_spherereg=0, save_pial_white=0)
    kw = subject.kwargs
    assert not {"pial_file", "white_file", "sphere_file", "sphere_reg_file",
                "template_files", "annots"} & set(kw)
    assert kw["pial_white"] is False
    assert subject.labels == ["Calculate thickness", "Extract surface",
                              "Refine central surface", "Map thickness values"]


def test_missing_label_map(subject):
    (subject.root / "mri" / "lh.seg.SUB01.nii").unlink()
    assert subject.run() == 1
    assert not subject.calls


def test_missing_contralateral_hemisphere(subject):
    (subject.root / "mri" / "rh.seg.SUB01.nii").unlink()
    subject.info["barrier_reference_shared"] = None
    subject.run()
    assert subject.kwargs["contra_file"] is None
    assert subject.sidecar()["barrier_reference"] == 2.6
    assert subject.sidecar()["barrier_reference_shared"] is None


def test_progress_bar_and_log(subject):
    subject.run()
    # the number scripts/T1Prep works out for a run with everything
    assert subject.labels == [
        "Calculate thickness", "Extract surface", "Refine central surface",
        "Map thickness values", "Estimate pial and white surface",
        "Spherical inflation", "Spherical registration"]
    assert "Deformation\nExecution time: 1s\n" in subject.log
    assert subject.log.count("Execution time") == len(STEPS)
    assert "C library" not in subject.log


def test_initial_surface_replaces_marching_cubes(subject):
    subject.steps = [s for s in STEPS
                     if s not in ("marching cubes", "mesh reduction")]
    for hemi in ("lh", "rh"):
        (subject.root / f"{hemi}.start.gii").write_bytes(b"")
    subject.run("right", initial_surface=str(subject.root / "lh.start.gii"))
    # the surface is given for the left side and used for the own one
    assert subject.kwargs["initial_surf_file"].endswith("rh.start.gii")
    assert subject.labels[:3] == ["Calculate thickness", "Use initial surface",
                                  "Refine central surface"]
    assert len(subject.labels) == 7


def test_the_initial_surface_is_found_from_where_t1prep_was_called(subject, tmp_path, monkeypatch, capsys):
    """It was looked for after the change to the output folder, and "lh" was
    replaced in the whole path: /home/wilhelm became /home/wirhelm."""
    folder = tmp_path / "wilhelm"
    folder.mkdir()
    for hemi in ("lh", "rh"):
        (folder / f"{hemi}.central.tp1.gii").write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    for side, hemi in (("left", "lh"), ("right", "rh")):
        subject.run(side, initial_surface="wilhelm/lh.central.tp1.gii")
        assert subject.calls[-1][1]["initial_surf_file"] == str(folder / f"{hemi}.central.tp1.gii")
    assert "WARNING" not in capsys.readouterr().err

    subject.run(initial_surface="wilhelm/lh.central.tp2.gii")
    assert "lh.central.tp2.gii" in capsys.readouterr().err


def test_the_output_of_the_library_stays_off_the_console(subject, capfd):
    subject.run()
    out, err = capfd.readouterr()
    assert "C library" not in out + err


def test_the_output_of_the_library_with_debug(subject, capfd):
    subject.run(debug=1)
    out, _ = capfd.readouterr()
    assert out.count("C library") == len(STEPS)


def test_a_failed_step_shows_what_the_library_printed(subject, capfd):
    """The messages of the C library are not part of the exception."""
    subject.error = RuntimeError("the step 'marching cubes' failed")
    with pytest.raises(RuntimeError, match="marching cubes"):
        subject.run()
    expected = ("FAILED: the step 'marching cubes' failed\n"
                "C library: something about projection-based thickness")
    assert expected in subject.log
    assert expected in capfd.readouterr().err
    os.write(1, b"visible again\n")
    assert "visible again" in capfd.readouterr().out
    assert not (subject.root / "report" / "SUB01_glued-lh.json").exists()


def test_sidecar(subject):
    subject.run()
    assert subject.sidecar() == {
        "hemi": "lh", "report_file": "log_SUB01.json",
        "barrier_reference": 2.6, "barrier_reference_shared": 2.5,
        "glued_vertices": 5, "glued_fraction": 0.005, "n_vertices": 1000,
        "area": 900.0, "thickness_median": 2.4,
        "thickness_upper_skewness": 0.2, "thickness_high_fraction": 0.01}


def test_sidecar_without_the_measures(subject):
    subject.info.update(glued_sulci=None, thickness_shape=None)
    assert subject.run() == 0
    assert set(subject.sidecar()) == {"hemi", "report_file",
                                      "barrier_reference",
                                      "barrier_reference_shared"}


def test_handles_are_reported(subject):
    subject.info["euler"] = -2
    subject.run()
    assert "not genus 0: Euler characteristic -2 (2 handles)" in subject.log


def test_failed_inflation(subject):
    """No registration, and nothing of an earlier run that maps through one."""
    subject.info.update(FAILED_SPHERE)
    subject.steps = STEPS[:-1]
    names = se.NameTable(str(NAMES_TSV))
    stale = [subject.root / "surf" / names.substitute(
                 code, 1, bname="SUB01", hemi="lh", nii_ext="nii")
             for code in ("SphereregFsLR_surface", "SphereregMSM_surface",
                          "Mask_label")]
    for path in stale:
        path.write_bytes(b"")
    assert subject.run() == 0
    assert not any(path.exists() for path in stale)
    assert "no spherical registration" in subject.log
    assert subject.labels[-1] == "Spherical registration (skipped)"
    assert len(subject.labels) == 7
    assert subject.sidecar()["sphere_map_degree"] == 0.0
    assert subject.sidecar()["sphere_map_folded"] == 0.4887


def test_thickness_method_is_accepted_as_the_only_one(capsys):
    required = ["--bname", "a", "--side", "left", "--mri-dir", "m",
                "--surf-dir", "s", "--names-tsv", "n",
                "--surf-templates-dir", "t", "--atlas-templates-dir", "a"]
    args = se._parse_args(required + ["--thickness-method", "3"])
    assert not hasattr(args, "thickness_method")
    with pytest.raises(SystemExit):
        se._parse_args(required + ["--thickness-method", "1"])
    assert "--thickness-method" in capsys.readouterr().err


@pytest.mark.skipif(not hasattr(se.cat_surf, "surf_estimate"),
                    reason="installed cat-surf has no surf_estimate")
def test_the_real_chain_on_a_shell(tmp_path):
    """A small shell through the real call: the names of the steps are those
    the progress bar waits for, and the outputs are there."""
    nib = pytest.importorskip("nibabel")
    n = 56
    grid = np.indices((n, n, n)) - (n - 1) / 2.0
    radius = 0.5 * np.sqrt((grid ** 2).sum(axis=0))          # mm
    label = np.interp(radius, [7.0, 8.0, 10.5, 11.5], [3.0, 2.0, 2.0, 1.0])
    label[radius > 13.0] = 0.0
    (tmp_path / "mri").mkdir()
    (tmp_path / "surf").mkdir()
    affine = np.diag([0.5, 0.5, 0.5, 1.0])
    affine[:3, 3] = -0.25 * (n - 1)
    nib.save(nib.Nifti1Image(label.astype(np.float32), affine),
             tmp_path / "mri" / "lh.seg.SUB01.nii")

    seen = []
    log = logging.getLogger("test_surface_estimation")

    class Bar:
        def step(self, label):
            seen.append(label)

    with se._ChainSteps(log, Bar()) as steps:
        names = []

        def step(name, seconds):
            if seconds is None:
                names.append(name)
            steps(name, seconds)

        se.cs_cli.surf_estimate(
            str(tmp_path / "mri" / "lh.seg.SUB01.nii"),
            central_file=str(tmp_path / "surf" / "central.gii"), step=step)
    assert names == STEPS[:len(names)]
    assert seen == ["Extract surface", "Refine central surface",
                    "Map thickness values", "Estimate pial and white surface"]
    assert set(se.BAR_LABELS) <= set(STEPS)

    assert se.surface_estimation(
        bname="SUB01", side="left", mri_dir=str(tmp_path / "mri"),
        surf_dir=str(tmp_path / "surf"), estimate_spherereg=0, nii_ext="nii",
        names_tsv=str(NAMES_TSV), surf_templates_dir="",
        atlas_templates_dir="") == 0
    vertices, _ = se.cat_surf.read_surface(
        str(tmp_path / "surf" / "lh.central.SUB01.gii"))
    assert np.linalg.norm(vertices, axis=1).mean() == pytest.approx(9.2, abs=0.5)
    sidecar = json.loads(
        (tmp_path / "surf" / "SUB01_glued-lh.json").read_text())
    assert sidecar["n_vertices"] == len(vertices)

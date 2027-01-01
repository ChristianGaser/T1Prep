"""The Python orchestrator (t1prep-run, run_t1prep, Docker) behaves like bash.

Up to 0.8.0 ``t1prep.py`` resolved symlinks before naming outputs (on a
DataLad/git-annex dataset the results went to ``.git/annex/objects``, named
after the hash), ignored the presets of ``--fmriprep``, kept the atlases on
under ``--fast`` (the argparse defaults were strings, so the ``None`` checks
never fired), and its ``--no-overwrite`` globbed ``*PATTERN*`` over the whole
folder, so every subject was skipped once the first one was done.  Both bash
checks of ``--no-overwrite`` were wrong as well (one had the patterns
swapped, the other a stray ``/``).
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from t1prep import t1prep as orchestrator  # noqa: E402
from t1prep._names import NameTable, name_file  # noqa: E402
from t1prep.report import merge_surface_measures  # noqa: E402
from t1prep.utils import get_filenames  # noqa: E402

_UTILS = _ROOT / "scripts" / "T1Prep_utils.sh"


class _InATempDir(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)


class TestSymlinkedInputs(_InATempDir):
    def test_an_annexed_input_keeps_its_dataset_layout(self):
        objects = self.tmp / "ds" / ".git" / "annex" / "objects" / "Xk"
        objects.mkdir(parents=True)
        (objects / "MD5E-s1--abc.nii.gz").write_bytes(b"")
        anat = self.tmp / "ds" / "sub-01" / "anat"
        anat.mkdir(parents=True)
        link = anat / "sub-01_T1w.nii.gz"
        link.symlink_to(objects / "MD5E-s1--abc.nii.gz")

        outdir0, use_subfolder, bname = orchestrator._resolve_output_dirs(
            str(link), None, "0.8.0"
        )
        self.assertEqual(bname, "sub-01_T1w")
        self.assertFalse(use_subfolder)
        self.assertEqual(
            outdir0, self.tmp / "ds" / "derivatives" / "T1Prep-v0.8.0" / "sub-01" / "anat"
        )


class TestNoAtlasIsAboutTheVolumes(_InATempDir):
    """``--no-atlas`` skips the ROI volumes and leaves the surface atlases.

    That is what ``scripts/T1Prep`` does.  ``t1prep-run`` (and ``run_t1prep``,
    and with it Docker) emptied the surface atlas list as well, so the same
    option gave different results depending on the entry point.
    """

    def atlases(self, *argv):
        """The atlas lists the segmentation and the two hemispheres are given."""
        image = self.tmp / "x.nii"
        image.write_bytes(b"")
        started = []

        class Process:
            def __init__(self, command, **_kwargs):
                started.append(command)

            def wait(self):
                return 0

        def call(command, **_kwargs):
            started.append(command)
            return 0

        with mock.patch.object(orchestrator.subprocess, "call", call), \
                mock.patch.object(orchestrator.subprocess, "Popen", Process), \
                mock.patch("t1prep.report.merge_surface_measures"), \
                mock.patch.object(orchestrator, "_remove_hemi_volumes"):
            status = orchestrator.main(
                [str(image), "--out-dir", str(self.tmp / "out"), *argv])
        self.assertEqual(status, 0)
        self.assertEqual(len(started), 3)       # segmentation, left, right

        def value(command, flag):
            return command[command.index(flag) + 1]

        surface = {value(command, "--atlas-surf") for command in started[1:]}
        self.assertEqual(len(surface), 1)       # both hemispheres the same
        return value(started[0], "--atlas"), surface.pop()

    def test_by_default_both_kinds_are_computed(self):
        volume, surface = self.atlases()
        self.assertIn("neuromorphometrics", volume)
        self.assertIn("aparc_DK40.freesurfer", surface)

    def test_no_atlas_leaves_the_surface_atlases(self):
        volume, surface = self.atlases("--no-atlas")
        self.assertEqual(volume, "")
        self.assertIn("aparc_DK40.freesurfer", surface)

    def test_no_atlas_surf_leaves_the_volume_atlases(self):
        volume, surface = self.atlases("--no-atlas-surf")
        self.assertIn("neuromorphometrics", volume)
        self.assertEqual(surface, "")

    def test_both_switch_off_both(self):
        self.assertEqual(self.atlases("--no-atlas", "--no-atlas-surf"), ("", ""))

    def test_the_orchestrator_reads_the_two_options_the_same_way(self):
        show = ('source "$T1PREP" && parse_args "$@" && '
                'printf "%s\\n" "$atlas_vol" "$atlas_surf"')
        (self.tmp / "f.nii").write_bytes(b"")
        for argv, volumes, surfaces in ((["--no-atlas"], False, True),
                                        (["--no-atlas-surf"], True, False)):
            with self.subTest(option=argv):
                done = subprocess.run(
                    ["bash", "-c", show, "bash", *argv, "f.nii"],
                    capture_output=True, text=True, timeout=120, cwd=self.tmp,
                    env=dict(os.environ, T1PREP=str(_ROOT / "scripts" / "T1Prep")))
                self.assertEqual(done.returncode, 0, done.stderr)
                held_volume, held_surface = done.stdout.split("\n")[:2]
                self.assertEqual(bool(held_volume), volumes)
                self.assertEqual(bool(held_surface), surfaces)


class TestTheReportGetsTheSurfaceMeasures(_InATempDir):
    """Both orchestrators fold the surface measures into the report.

    Each hemisphere leaves its measures (glued sulci, thickness distribution,
    barrier reference) in a file of its own.  ``t1prep-run`` merged them into
    the report; ``scripts/T1Prep`` did not, so the canonical command wrote
    reports without them and left ``<name>_glued-lh.json`` and ``-rh.json``
    behind.
    """

    def lay_out(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        report = folder / "log_SUB01.json"
        report.write_text(json.dumps({"qualitymeasures": {"euler_lh": {"value": 2}}}))
        for hemi, glued, skew in (("lh", 0.005, 0.25), ("rh", 0.001, 0.10)):
            (folder / f"SUB01_glued-{hemi}.json").write_text(json.dumps({
                "hemi": hemi, "report_file": "log_SUB01.json",
                "glued_fraction": glued, "thickness_upper_skewness": skew,
                "thickness_high_fraction": 0.0003, "barrier_reference": 2.4,
                "barrier_reference_shared": 2.45,
            }))
        return report

    def bash_merge(self, folder, name="SUB01"):
        snippet = (f'source "{_UTILS}" >/dev/null 2>&1; python="$PY"; '
                   'merge_surface_report "$1" "$2"; echo "returned $?"')
        return subprocess.run(
            ["bash", "-c", snippet, "bash", str(folder), name],
            capture_output=True, text=True, timeout=120,
            env=dict(os.environ, PY=sys.executable, PYTHONPATH=os.pathsep.join(
                [str(_SRC)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])))

    def test_the_bash_orchestrator_merges_as_the_python_one_does(self):
        by_bash = self.lay_out(self.tmp / "a folder with 'quotes'")
        done = self.bash_merge(by_bash.parent)
        self.assertIn("returned 0", done.stdout, done.stderr)
        by_python = self.lay_out(self.tmp / "python")
        merge_surface_measures(str(by_python.parent), "SUB01")

        merged = json.loads(by_bash.read_text())["qualitymeasures"]
        self.assertEqual(merged, json.loads(by_python.read_text())["qualitymeasures"])
        self.assertEqual(merged["glued_lh"]["value"], 0.5)
        self.assertEqual(merged["thickness_skew_asym"]["value"], 0.15)
        self.assertEqual(merged["euler_lh"], {"value": 2})        # kept
        self.assertEqual(list(by_bash.parent.glob("*_glued-*.json")), [])

    def test_nothing_to_merge_is_not_an_error(self):
        empty = self.tmp / "empty"
        empty.mkdir()
        done = self.bash_merge(empty)
        self.assertIn("returned 0", done.stdout, done.stderr)

    def test_t1prep_merges_after_the_surfaces(self):
        text = (_ROOT / "scripts" / "T1Prep").read_text()
        surfaces = text.index('wait "$pid" || surf_status=1')
        self.assertIn('merge_surface_report "${report_dir}" "${bname}"', text[surfaces:])


class TestNoOverwriteLooksForThisSubject(_InATempDir):
    def bash(self, outdir0, bname, pattern, bids):
        snippet = f'source "{_UTILS}"; already_processed "$@" && echo yes || echo no'
        done = subprocess.run(
            ["bash", "-c", snippet, "bash", str(outdir0), bname, pattern, str(int(bids))],
            capture_output=True, text=True, timeout=120,
        )
        return done.stdout.strip() == "yes"

    def check(self, outdir0, bname, pattern, bids, expected):
        for how, found in (
            ("python", orchestrator._already_processed(outdir0, bname, pattern, bids)),
            ("bash", self.bash(outdir0, bname, pattern, bids)),
        ):
            with self.subTest(how=how, bname=bname):
                self.assertIs(found, expected)

    def test_cat12_names(self):
        (self.tmp / "surf").mkdir()
        (self.tmp / "surf" / "lh.thickness.subA").write_bytes(b"")
        self.check(self.tmp, "subA", "surf/lh.thickness.", False, True)
        self.check(self.tmp, "subB", "surf/lh.thickness.", False, False)

    def test_the_names_t1prep_writes_are_found(self):
        # CAT12 names used to lose the _T1w of the image, which the search for
        # them kept: --no-overwrite never skipped such an image
        for bids, pattern in ((False, "surf/lh.thickness."), (True, "hemi-L_thickness")):
            folder = self.tmp / f"bids{int(bids)}"
            name = NameTable(name_file).substitute(
                "GMT_shape", 2 if bids else 1, bname="sub-01_T1w", hemi="L" if bids else "lh")
            written = folder / ("" if bids else "surf") / name
            written.parent.mkdir(parents=True)
            written.write_bytes(b"")
            self.check(folder, "sub-01_T1w", pattern, bids, True)

    def test_bids_names(self):
        (self.tmp / "sub-01_label-GM_probseg.nii.gz").write_bytes(b"")
        self.check(self.tmp, "sub-01_T1w", "label-GM_probseg", True, True)
        self.check(self.tmp, "sub-02_T1w", "label-GM_probseg", True, False)


class TestOutputNames(unittest.TestCase):
    """bash, the surfaces (NameTable) and the volumes (get_filenames) name a
    file alike, and only BIDS names drop the ``_T1w`` of the image."""

    def test_every_name_of_the_table(self):
        table = NameTable(name_file)
        codes = [code for code in table.codes() if code != "Name"]
        for bids in (False, True):
            hemi = "L" if bids else "lh"
            done = subprocess.run(
                ["bash", "-c",
                 f'source "{_UTILS}"; name_file="$1"; use_bids_naming=$2; hemi=$3; '
                 'bname=sub-01_T1w; nii_ext=nii; shift 3; for code in "$@"; do '
                 'substitute_pattern "$(get_pattern "$code" $((use_bids_naming + 2)))" '
                 '"$hemi" "" "" ""; done',
                 "bash", str(name_file), str(int(bids)), hemi, *codes],
                capture_output=True, text=True, timeout=120)
            names = done.stdout.splitlines()
            self.assertEqual(len(names), len(codes), done.stderr)
            volumes = get_filenames(bids, "sub-01_T1w", "left", "", "", "nii")
            for code, by_bash in zip(codes, names):
                with self.subTest(bids=bids, code=code):
                    expected = table.substitute(code, 2 if bids else 1, bname="sub-01_T1w",
                                                hemi=hemi, nii_ext="nii")
                    self.assertEqual(by_bash, expected)
                    self.assertEqual(volumes.get(code, expected).replace("{atlas}", ""), expected)
                    if "{bname}" in table.pattern(code, 1):
                        self.assertEqual("sub-01_T1w" in by_bash, not bids)


class TestPresets(_InATempDir):
    def run_main(self, *argv):
        (self.tmp / "x.nii").write_bytes(b"")
        with mock.patch.object(orchestrator, "_process_single", return_value=0) as single:
            orchestrator.main([str(self.tmp / "x.nii"), *argv])
        return single.call_args.kwargs

    def test_fmriprep_switches_on_what_fmriprep_reads(self):
        kw = self.run_main("--fmriprep")
        self.assertTrue(kw["bids"] and kw["gz"] and kw["csf"] and kw["p"])
        self.assertFalse(kw["save_mwp"])
        self.assertFalse(kw["hemisphere"])
        self.assertEqual(kw["atlas"], "")

    def test_fast_switches_the_atlases_off(self):
        kw = self.run_main("--fast")
        self.assertEqual((kw["atlas"], kw["atlas_surf"]), ("", ""))

    def test_no_atlas_surf_leaves_the_volume_atlases(self):
        kw = self.run_main("--no-atlas-surf")
        self.assertEqual(kw["atlas_surf"], "")
        self.assertIn("neuromorphometrics", kw["atlas"])
        kw = self.run_main("--atlas-surf", "'aparc_HCP_MMP1'", "--no-atlas-surf")
        self.assertEqual(kw["atlas_surf"], "")

    def test_the_spellings_of_t1prep_are_understood(self):
        # T1Prep says --no-vessel and --initial-surface; t1prep-run only knew
        # --vessel 0 and --initial-surf
        self.assertEqual(self.run_main()["vessel"], 1.0)
        self.assertEqual(self.run_main("--no-vessel")["vessel"], 0.0)
        self.assertEqual(self.run_main("--vessel", "0.5")["vessel"], 0.5)
        for spelling in ("--initial-surface", "--initial-surf"):
            with self.subTest(spelling=spelling):
                self.assertEqual(self.run_main(spelling, "s.gii")["initial_surf"], "s.gii")

    def test_bids_names_come_compressed_as_from_t1prep(self):
        # scripts/T1Prep: --bids) use_bids_naming=1; nii_ext='nii.gz'
        self.assertFalse(self.run_main()["gz"])
        kw = self.run_main("--bids")
        self.assertTrue(kw["bids"] and kw["gz"])

    def test_an_explicit_atlas_survives_fast(self):
        kw = self.run_main("--fast", "--atlas", "'cobra'")
        self.assertEqual(kw["atlas"], "'cobra'")


class TestNetworkBackend(_InATempDir):
    """--nn-backend reaches segment.py as T1PREP_NN_BACKEND, as in bash, and
    a backend segment.py cannot run stops it with one line, not a crash."""

    def test_the_option_reaches_the_segmentation(self):
        (self.tmp / "x.nii").write_bytes(b"")
        with mock.patch.object(orchestrator, "_process_single", return_value=0) as single:
            orchestrator.main([str(self.tmp / "x.nii"), "--nn-backend", "tinygrad"])
        self.assertEqual(single.call_args.kwargs["nn_backend"], "tinygrad")
        env = orchestrator._segment_env(nn_backend="tinygrad")
        self.assertEqual(env[orchestrator.BACKEND_ENV], "tinygrad")

    def test_without_it_the_environment_decides(self):
        with mock.patch.dict(os.environ, {orchestrator.BACKEND_ENV: "tinygrad"}):
            env = orchestrator._segment_env()
        self.assertEqual(env[orchestrator.BACKEND_ENV], "tinygrad")

    def test_an_unknown_backend_is_refused(self):
        (self.tmp / "x.nii").write_bytes(b"")
        with self.assertRaises(SystemExit):
            orchestrator.main([str(self.tmp / "x.nii"), "--nn-backend", "jax"])
        with self.assertRaises(ValueError):
            orchestrator.run_t1prep(str(self.tmp / "x.nii"), nn_backend="jax")

    def test_segment_says_so_in_one_line(self):
        env = dict(os.environ, PYTHONPATH=str(_SRC), T1PREP_NN_BACKEND="jax",
                   T1PREP_NO_TRACK="1")
        done = subprocess.run(
            [sys.executable, "-m", "t1prep.segment", "--input", str(self.tmp / "x.nii"),
             "--mri-dir", str(self.tmp), "--report-dir", str(self.tmp),
             "--label-dir", str(self.tmp)],
            capture_output=True, text=True, timeout=300, env=env,
        )
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertIn("expected one of torch, tinygrad", done.stderr)
        self.assertNotIn("Traceback", done.stderr)


class TestLongData(_InATempDir):
    """--long-data is a file, as in bash.  It used to be searched as a folder,
    and a file silently fell back to the non-realigned input."""

    def setUp(self):
        super().setUp()
        for name in ("a.nii", "b.nii", "ra.nii"):
            (self.tmp / name).write_bytes(b"")

    def test_the_file_is_what_gets_segmented(self):
        with mock.patch.object(orchestrator.subprocess, "call", return_value=0) as call:
            rc = orchestrator._process_single(
                str(self.tmp / "a.nii"), out_dir=str(self.tmp / "out"),
                long_data=str(self.tmp / "ra.nii"), skullstrip_only=True,
            )
        self.assertEqual(rc, 0)
        cmd = call.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--input") + 1], str(self.tmp / "ra.nii"))
        # ... under the name of the input, which the surfaces look for
        self.assertEqual(cmd[cmd.index("--name") + 1], "a")

    def test_one_input_and_an_existing_file_only(self):
        with self.assertRaises(ValueError):
            orchestrator.run_t1prep([str(self.tmp / "a.nii"), str(self.tmp / "b.nii")],
                                    long_data=str(self.tmp / "ra.nii"))
        with self.assertRaises(ValueError):
            orchestrator.run_t1prep(str(self.tmp / "a.nii"), long_data=str(self.tmp))
        with self.assertRaises(SystemExit):
            orchestrator.main([str(self.tmp / "a.nii"), "--long-data",
                               str(self.tmp / "missing.nii")])


class TestNothingToDo(_InATempDir):
    """As in bash, where --skullstrip-only comes before --no-seg and --no-surf."""

    def test_neither_segmentation_nor_surfaces_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "no_surf and no_seg"):
            orchestrator.run_t1prep(str(self.tmp / "a.nii"), no_surf=True, no_seg=True)

    def test_the_skull_stripping_alone_makes_no_surfaces(self):
        (self.tmp / "a.nii").write_bytes(b"")
        with mock.patch.object(orchestrator, "_process_single", return_value=0) as run:
            orchestrator.run_t1prep(str(self.tmp / "a.nii"), skullstrip_only=True, no_seg=True)
        self.assertTrue(run.call_args.kwargs["estimate_seg"])
        self.assertFalse(run.call_args.kwargs["estimate_surf"])


class TestHemisphereMapsAfterTheSurfaces(_InATempDir):
    """The hemisphere label maps are the input of the surfaces and were left
    behind by every run.  They are kept only with --hemi or --debug, and
    after a failure."""

    def run_surfaces(self, names, *, surf_status=0, bids=False, **kw):
        """Run the surface stage with both hemispheres returning *surf_status*;
        return which of *names*, put into the mri folder first, still exist."""
        from t1prep import __version__

        t1 = self.tmp / "x.nii"
        t1.write_bytes(b"")
        out = self.tmp / "out"
        outdir0, use_subfolder, _ = orchestrator._resolve_output_dirs(
            str(t1), str(out), __version__
        )
        mri = outdir0 if (bids or not use_subfolder) else outdir0 / "mri"
        mri.mkdir(parents=True)
        for name in names:
            (mri / name).write_bytes(b"")
        proc = mock.Mock()
        proc.wait.return_value = surf_status
        with mock.patch.object(orchestrator.subprocess, "Popen", return_value=proc):
            orchestrator._process_single(
                str(t1), out_dir=str(out), estimate_seg=False,
                estimate_surf=True, bids=bids, verbose=False, **kw,
            )
        return [name for name in names if (mri / name).exists()]

    def test_removed_by_default(self):
        self.assertEqual(self.run_surfaces(["lh.seg.x.nii", "rh.seg.x.nii"]), [])

    def test_removed_with_bids_names(self):
        names = ["x_hemi-L_seg.nii.gz", "x_hemi-R_seg.nii.gz"]
        self.assertEqual(self.run_surfaces(names, bids=True, gz=True), [])

    def test_kept_with_hemi(self):
        names = ["lh.seg.x.nii", "rh.seg.x.nii"]
        self.assertEqual(self.run_surfaces(names, hemisphere=True), names)

    def test_kept_with_debug(self):
        names = ["lh.seg.x.nii", "rh.seg.x.nii"]
        self.assertEqual(self.run_surfaces(names, debug=True), names)

    def test_kept_when_the_surfaces_failed(self):
        names = ["lh.seg.x.nii", "rh.seg.x.nii"]
        self.assertEqual(self.run_surfaces(names, surf_status=1), names)


if __name__ == "__main__":
    unittest.main()

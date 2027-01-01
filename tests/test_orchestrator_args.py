"""How the bash orchestrator reads its command line and hands file names on.

Up to 0.8.0 ``scripts/T1Prep`` matched options by prefix (``--p*`` took
``--pial-white``, ``--profile`` and ``--python=...`` for "save native p
maps"; ``--out-dir=/r in.nii`` used the next word as the folder and lost the
input), sourced the word after any ``--defaults`` on the line (even when it was
another option's value), re-split the arguments it passed to the ``--multi``
jobs, and ran the segmentation and every ``parallelize`` job through ``eval``,
so a file name with ``$(...)`` in it was executed.
"""

import contextlib
import dataclasses
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
_T1PREP = _ROOT / "scripts" / "T1Prep"
_UTILS = _ROOT / "scripts" / "T1Prep_utils.sh"
_PARALLELIZE = _ROOT / "scripts" / "parallelize"

# Sourcing T1Prep defines its functions; main only runs when it is executed
_SHOW = (
    'source "$T1PREP" && parse_args "$@" && '
    'for v in save_p save_pial_white outdir multi python save_hemi '
    'save_lesions min_memory initial_surface atlas_surf seed long_data nn_backend; do '
    'printf "%s=%s\\n" "$v" "${!v}"; done && '
    'printf "file=%s\\n" "${ARRAY[@]}"'
)


class _InATempDir(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        (self.tmp / "f.nii").write_bytes(b"")

    def parse(self, *args, env=None, show=_SHOW):
        """Run parse_args on *args*; return (returncode, {var: value}, files)."""
        done = subprocess.run(
            ["bash", "-c", show, "bash", *args],
            capture_output=True, text=True, timeout=120, cwd=self.tmp,
            env=dict(os.environ, T1PREP=str(_T1PREP), **(env or {})),
        )
        values, files = {}, []
        for line in done.stdout.splitlines():
            key, _, value = line.partition("=")
            if key == "file":
                files.append(value)
            else:
                values[key] = value
        return done, values, files


class TestOptionsMatchExactly(_InATempDir):
    def test_pial_white_is_not_native_p_maps(self):
        _, v, _ = self.parse("--pial-white", "f.nii")
        self.assertEqual((v["save_pial_white"], v["save_p"]), ("1", "0"))

    def test_python_with_equals_sign(self):
        _, v, _ = self.parse("--python=/usr/bin/python3", "f.nii")
        self.assertEqual((v["python"], v["save_p"]), ("/usr/bin/python3", "0"))

    def test_value_after_equals_sign_keeps_the_input(self):
        _, v, files = self.parse("--out-dir=/r", "--multi=4", "f.nii")
        self.assertEqual((v["outdir"], v["multi"], files), ("/r", "4", ["f.nii"]))

    def test_no_atlas_surf_empties_the_surface_list(self):
        _, v, _ = self.parse("f.nii")
        self.assertIn("aparc_DK40.freesurfer", v["atlas_surf"])
        _, v, _ = self.parse("--no-atlas-surf", "f.nii")
        self.assertEqual(v["atlas_surf"], "")
        # The last word counts, as for every option
        _, v, _ = self.parse("--no-atlas-surf", "--atlas-surf", "'aparc_HCP_MMP1'", "f.nii")
        self.assertEqual(v["atlas_surf"], "'aparc_HCP_MMP1'")

    def test_unknown_option_is_an_error(self):
        done, _, _ = self.parse("--profile", "f.nii")
        self.assertEqual(done.returncode, 1)
        self.assertIn("Unrecognized option", done.stderr)

    def test_the_old_long_spellings_still_work(self):
        _, v, _ = self.parse("--hemisphere", "--lesion", "--min-mem", "8",
                             "--initial-surf", "s.gii", "f.nii")
        self.assertEqual(
            (v["save_hemi"], v["save_lesions"], v["min_memory"], v["initial_surface"]),
            ("1", "1", "8", "s.gii"),
        )


class TestTheDefaultsFile(_InATempDir):
    def test_a_value_reading_defaults_is_not_sourced(self):
        marker = self.tmp / "sourced"
        (self.tmp / "evil.sh").write_text(f'touch "{marker}"\n')
        self.parse("--atlas-surf", "--defaults", "evil.sh", "f.nii")
        self.assertFalse(marker.exists())

    def test_defaults_with_equals_sign(self):
        defaults = (_ROOT / "T1Prep_defaults.txt").read_text()
        (self.tmp / "my.txt").write_text(defaults + "\nseed=7\n")
        _, v, _ = self.parse("--defaults=my.txt", "f.nii")
        self.assertEqual(v["seed"], "7")


class TestNetworkBackend(_InATempDir):
    """--nn-backend over T1PREP_NN_BACKEND over nn_backend in the defaults
    file; the choice is exported for the Python steps and the --multi jobs."""

    def test_the_defaults_file(self):
        _, v, _ = self.parse("f.nii", env={"T1PREP_NN_BACKEND": ""})
        self.assertEqual(v["nn_backend"], "torch")

    def test_the_environment_overrides_the_defaults_file(self):
        _, v, _ = self.parse("f.nii", env={"T1PREP_NN_BACKEND": "tinygrad"})
        self.assertEqual(v["nn_backend"], "tinygrad")

    def test_the_option_overrides_both(self):
        _, v, _ = self.parse("--nn-backend", "torch", "f.nii",
                             env={"T1PREP_NN_BACKEND": "tinygrad"})
        self.assertEqual(v["nn_backend"], "torch")

    def test_it_is_exported(self):
        show = 'source "$T1PREP" && parse_args "$@" && printenv T1PREP_NN_BACKEND'
        done, _, _ = self.parse("--nn-backend=tinygrad", "f.nii", show=show)
        self.assertEqual(done.stdout.strip(), "tinygrad")


class TestLongData(_InATempDir):
    """--long-data names the file processed in place of the one input."""

    def setUp(self):
        super().setUp()
        (self.tmp / "r.nii").write_bytes(b"")
        (self.tmp / "g.nii").write_bytes(b"")

    def test_a_file_for_one_input(self):
        done, v, files = self.parse("--long-data", "r.nii", "f.nii")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual((v["long_data"], files), ("r.nii", ["f.nii"]))

    def test_anything_else_is_an_error(self):
        (self.tmp / "folder").mkdir()
        for args, message in (
            (("--long-data", "missing.nii", "f.nii"), "is not a file"),
            (("--long-data", "folder", "f.nii"), "is not a file"),
            (("--long-data", "r.nii", "f.nii", "g.nii"), "stands for one input"),
        ):
            with self.subTest(args=args):
                done, _, _ = self.parse(*args)
                self.assertEqual(done.returncode, 1)
                self.assertIn(message, done.stderr)


class TestMultiKeepsTheArguments(unittest.TestCase):
    def test_filter_arguments_returns_whole_words(self):
        snippet = (
            f'source "{_UTILS}"; ARRAY=(f.nii); '
            "filter_arguments --atlas \"'a', 'b'\" f.nii --out-dir '/x y'; "
            'printf "<%s>\\n" "${FILTERED_ARGS[@]}"'
        )
        done = subprocess.run(["bash", "-c", snippet], capture_output=True,
                              text=True, timeout=120)
        self.assertEqual(done.stdout.split("\n")[:4],
                         ["<--atlas>", "<'a', 'b'>", "<--out-dir>", "</x y>"])


class TestPresetsInTheDefaultsFile(_InATempDir):
    """``fast=1`` in the defaults file was never read, and ``fmriprep=1`` only
    switched the fsLR registration on.  Both now mean what the option means."""

    SHOWN = ("save_pial_white estimate_spherereg save_mwp save_hemi atlas_vol "
             "atlas_surf fmriprep use_bids_naming save_csf save_p nii_ext")

    def settings(self, *args, **changed):
        """What T1Prep would do, with *changed* written into a defaults file."""
        show = ('source "$T1PREP" && parse_args "$@" && for v in ' + self.SHOWN +
                '; do printf "%s=%s\\n" "$v" "${!v}"; done')
        if changed:
            text = (_ROOT / "T1Prep_defaults.txt").read_text()
            for variable, value in changed.items():
                self.assertIn(f"\n{variable}=0 ", text)
                text = text.replace(f"\n{variable}=0 ", f"\n{variable}={value} ")
            (self.tmp / "defaults.txt").write_text(text)
            args = ("--defaults", "defaults.txt", *args)
        done, values, _ = self.parse(*args, "f.nii", show=show)
        self.assertEqual(done.returncode, 0, done.stderr)
        return values

    def test_fast_in_the_file_is_the_option(self):
        by_option = self.settings("--fast")
        self.assertEqual(self.settings(fast=1), by_option)
        self.assertEqual((by_option["estimate_spherereg"], by_option["atlas_surf"]),
                         ("0", ""))
        self.assertNotEqual(self.settings(), by_option)

    def test_fmriprep_in_the_file_is_the_option(self):
        by_option = self.settings("--fmriprep")
        self.assertEqual(self.settings(fmriprep=1), by_option)
        self.assertEqual(
            (by_option["use_bids_naming"], by_option["save_p"], by_option["nii_ext"]),
            ("1", "1", "nii.gz"))

    def test_the_command_line_has_the_last_word(self):
        values = self.settings("--pial-white", fast=1)
        self.assertEqual((values["save_pial_white"], values["save_mwp"]), ("1", "0"))
        # ... also before the preset
        self.assertEqual(self.settings("--pial-white", "--fast"),
                         self.settings("--fast", "--pial-white"))

    def test_both_presets_keep_the_registration_fmriprep_needs(self):
        values = self.settings(fast=1, fmriprep=1)
        self.assertEqual((values["estimate_spherereg"], values["save_pial_white"]),
                         ("1", "0"))


class TestABatchFailsWhenEitherPhaseFails(_InATempDir):
    """With several images T1Prep runs the volumes of all, then the surfaces
    of all, each through ``parallelize``.  Its status was that of the surface
    phase alone."""

    def batch_status(self, seg, surf, *options):
        stubs = self.tmp / "stubs"
        stubs.mkdir(exist_ok=True)
        # Ends with $SURF_STATUS for the surface phase (--no-seg), else $SEG_STATUS
        (stubs / "parallelize").write_text(
            '#!/bin/sh\ncase "$*" in *--no-seg*) exit "$SURF_STATUS" ;; esac\n'
            'exit "$SEG_STATUS"\n')
        (stubs / "parallelize").chmod(0o755)
        (self.tmp / "g.nii").write_bytes(b"")
        run = ('source "$T1PREP" && parse_args "$@" && script_dir="$STUBS" && '
               '(process "$@") >/dev/null 2>&1; echo "status=$?"')
        done, values, _ = self.parse(
            "--multi", "2", *options, "f.nii", "g.nii", show=run,
            env={"STUBS": str(stubs), "SEG_STATUS": str(seg), "SURF_STATUS": str(surf)})
        self.assertIn("status", values, done.stdout + done.stderr)
        return int(values["status"])

    def test_the_status_of_both_phases_counts(self):
        self.assertEqual(self.batch_status(0, 0), 0)
        self.assertNotEqual(self.batch_status(0, 1), 0)
        # ... which is the case that was lost
        self.assertNotEqual(self.batch_status(1, 0), 0)

    def test_volumes_alone(self):
        self.assertEqual(self.batch_status(0, 1, "--no-surf"), 0)
        self.assertNotEqual(self.batch_status(1, 0, "--no-surf"), 0)


class TestVerbosePrintsTheSteps(_InATempDir):
    """``--verbose`` was parsed and then never read: it printed nothing."""

    def test_the_option_is_off_unless_given(self):
        show = 'source "$T1PREP" && parse_args "$@" && printf "verbose=%s\\n" "$verbose"'
        _, v, _ = self.parse("f.nii", show=show)
        self.assertEqual(v["verbose"], "0")
        _, v, _ = self.parse("--verbose", "f.nii", show=show)
        self.assertEqual(v["verbose"], "1")

    def test_the_surface_step_prints_its_steps_with_the_hemisphere(self):
        import contextlib
        import io
        import sys
        sys.path.insert(0, str(_ROOT / "src"))
        from t1prep import surface_estimation as surfaces

        def printed(**settings):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                log = surfaces._setup_logger(None, **settings)
                log.info("CAT_SurfDeform")
                log.warning("careful")
            return err.getvalue().splitlines()

        self.assertEqual(printed(), ["careful"])                   # as before
        self.assertEqual(printed(show_steps=True, prefix="rh: "),
                         ["rh: CAT_SurfDeform", "rh: careful"])
        parser_default = surfaces.surface_estimation.__kwdefaults__["show_steps"]
        self.assertEqual(parser_default, 0)


class TestParallelizeNeverRunsAFileName(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        # Runs in self.tmp, so the command substitution would create it there
        self.marker = self.tmp / "PWNED"
        self.evil = self.tmp / "x$(touch PWNED).nii"
        self.evil.write_bytes(b"")
        (self.tmp / "y.nii").write_bytes(b"")

    def run_parallelize(self, processes):
        return subprocess.run(
            [str(_PARALLELIZE), "--processes", str(processes),
             "--logdir", str(self.tmp), "--command", "printf '%s\\n'",
             str(self.evil), str(self.tmp / "y.nii")],
            capture_output=True, text=True, timeout=300, cwd=self.tmp,
        )

    def test_serially(self):
        done = self.run_parallelize(1)
        self.assertFalse(self.marker.exists())
        self.assertIn(str(self.evil), done.stdout)

    def test_in_parallel(self):
        self.run_parallelize(2)
        self.assertFalse(self.marker.exists())
        logs = "".join(p.read_text() for p in self.tmp.glob("parallelize_*.log"))
        self.assertIn(str(self.evil), logs)


class TestParallelizeReportsFailures(unittest.TestCase):
    """The exit status says whether every item succeeded.

    With one process ``parallelize`` runs the items one after the other, and
    that branch returned 0 whatever had happened: ``T1Prep --multi 1`` (and
    any batch on a machine whose memory allows one job only) exited 0 with
    failed images.  Only the branch for several processes named them.
    """

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.files = []
        for name in ("a", "bad one", "c"):
            path = self.tmp / f"{name}.nii"
            path.write_bytes(b"")
            self.files.append(str(path))
        self.step = self.tmp / "step.sh"
        self.step.write_text(
            '#!/bin/bash\ncase "$1" in *bad*) exit 3;; esac\ntouch "$1.done"\n')
        self.step.chmod(0o755)

    def run_parallelize(self, processes, files):
        return subprocess.run(
            [str(_PARALLELIZE), "--processes", str(processes),
             "--logdir", str(self.tmp), "--command", str(self.step), *files],
            capture_output=True, text=True, timeout=300, cwd=self.tmp,
        )

    def check_a_failure(self, processes):
        done = self.run_parallelize(processes, self.files)
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn("with 1 error(s)", done.stdout)
        listed = done.stdout.split("Failed items:", 1)[1]
        self.assertIn(self.files[1], listed)
        self.assertNotIn(self.files[0], listed)
        # The others were still processed
        self.assertTrue(Path(self.files[0] + ".done").exists())
        self.assertTrue(Path(self.files[2] + ".done").exists())

    def test_one_process(self):
        self.check_a_failure(1)

    def test_several_processes(self):
        self.check_a_failure(2)

    def test_success_is_still_zero(self):
        good = [self.files[0], self.files[2]]
        for processes in (1, 2):
            with self.subTest(processes=processes):
                done = self.run_parallelize(processes, good)
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                self.assertNotIn("Failed items", done.stdout)

    def test_a_killed_job_fails_and_does_not_hang(self):
        """Out of memory, the system kills the shell that works off a list:
        the progress bar waited for it for ever."""
        self.step.write_text('#!/bin/bash\n[[ "$1" == *bad* ]] && kill -9 $PPID\nexit 0\n')
        done = subprocess.run(
            [str(_PARALLELIZE), "--processes", "2", "--logdir", str(self.tmp),
             "--command", str(self.step), *self.files],
            capture_output=True, text=True, timeout=60, cwd=self.tmp)
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn(self.files[1], done.stdout.split("Failed items:", 1)[1])

    def test_it_needs_no_bc(self):
        """Without it there was no number of jobs; python:slim has none."""
        bin_dir = self.tmp / "bin"
        bin_dir.mkdir()
        (bin_dir / "bc").write_text("#!/bin/sh\nexit 127\n")
        (bin_dir / "bc").chmod(0o755)
        env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
        good = [self.files[0], self.files[2]]
        for options in (["--processes", "2"], ["--processes", "0.5"], ["--mem-limit", "1"]):
            with self.subTest(options=options):
                done = subprocess.run(
                    [str(_PARALLELIZE), *options, "--logdir", str(self.tmp),
                     "--command", str(self.step), *good],
                    capture_output=True, text=True, timeout=60, cwd=self.tmp, env=env)
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        done = subprocess.run(
            ["bash", "-c", 'source "$1" >/dev/null 2>&1; get_no_processes 1; echo "$NUM_JOBS"',
             "bash", str(_UTILS)], capture_output=True, text=True, timeout=60, env=env)
        self.assertGreaterEqual(int(done.stdout), 1)

    def test_a_number_of_jobs_or_a_share_of_the_cores(self):
        for processes in ("1.5", "two"):
            with self.subTest(processes=processes):
                done = self.run_parallelize(processes, self.files)
                self.assertEqual(done.returncode, 1)
                self.assertIn("--processes is a whole number", done.stderr)

    def test_the_test_option_runs_nothing(self):
        for processes in (1, 2):
            with self.subTest(processes=processes):
                done = subprocess.run(
                    [str(_PARALLELIZE), "--test", "--processes", str(processes),
                     "--command", str(self.step), *self.files],
                    capture_output=True, text=True, timeout=60, cwd=self.tmp)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertEqual(len(done.stdout.splitlines()), 3)
                self.assertEqual(list(self.tmp.glob("*.done")), [])


class TestT1PrepPassesEverySettingOn(_InATempDir):
    """``scripts/T1Prep`` and ``t1prep-run`` do the same with the same options."""

    def by_t1prep(self, *args, files=("f.nii",)):
        """The arguments T1Prep gives to ``t1prep.t1prep``, the files last."""
        python = self.tmp / "python"
        python.write_text('#!/bin/bash\nprintf "%s\\0" "${@:3}"; exit 1\n')
        python.chmod(0o755)
        run = ('source "$T1PREP" && parse_args "$@" && T1PREP_INSTALLED=1 && python="$STUB" && '
               'multi=0 && (process "$@"); echo "status=$?"')
        environment = dict(os.environ, T1PREP=str(_T1PREP), STUB=str(python))
        done = subprocess.run(["bash", "-c", run, "bash", *args, *files], capture_output=True,
                              text=True, timeout=120, cwd=self.tmp, env=environment)
        *passed, status = done.stdout.split("\0")
        self.assertEqual(status.strip(), "status=1", done.stdout + done.stderr)
        return passed

    def settings(self, args):
        """What ``t1prep-run`` makes of *args*, but for the backend, which
        T1Prep hands on in the environment."""
        from t1prep import t1prep as orchestrator

        given = vars(orchestrator._build_parser().parse_args(args))
        for name in ("inputs", "count_images", "thickness_method"):
            del given[name]
        return dataclasses.replace(orchestrator._decide(**given), nn_backend=None)

    def test_the_same_settings(self):
        (self.tmp / "s.gii").write_bytes(b"")
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.tmp)
        for args in ([], ["--bids"], ["--gz"], ["--fast"], ["--fmriprep"], ["--fast", "--fmriprep"],
                     ["--fast", "--hemi"], ["--hemi", "--fast"], ["--fast", "--atlas", "'suit'"],
                     ["--fmriprep", "--no-sphere-reg"], ["--no-atlas"], ["--no-atlas-surf"],
                     ["--atlas", "'suit'", "--atlas-surf", "'aparc_HCP_MMP1'"],
                     ["--no-surf"], ["--no-seg"], ["--skullstrip-only"],
                     ["--skullstrip-only", "--no-seg"], ["--skip-skullstrip"],
                     ["--no-sphere-reg"], ["--no-pial-white"], ["--no-correct-folding"],
                     ["--no-mwp", "--wp", "--rp", "--p", "--csf", "--hemi", "--lesions"],
                     ["--amap"], ["--unified-seg"], ["--save-h5"], ["--retry"], ["--debug"],
                     ["--verbose"], ["--no-vessel"], ["--pre-fwhm", "3", "--median-filter", "2"],
                     ["--seed", "7"], ["--out-dir", "a folder"], ["--no-overwrite", "surf/lh."],
                     ["--long-data", "f.nii", "--initial-surface", "s.gii"]):
            with self.subTest(args=args):
                self.assertEqual(self.settings(self.by_t1prep(*args)), self.settings([*args, "f.nii"]))

    def test_the_files(self):
        (self.tmp / "my scan.nii").write_bytes(b"")
        passed = self.by_t1prep(files=("f.nii", "my scan.nii"))
        self.assertEqual(passed[-2:], ["f.nii", "my scan.nii"])


class TestOneImage(unittest.TestCase):
    """What the two stages are called with, and the log of an image."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.log = self.tmp / "out" / "report" / "T1Preplog_my scan.txt"

    def process(self, failures=(), **settings):
        """Process ``my scan.nii``; whether it succeeded, the calls and the output."""
        from t1prep import t1prep as orchestrator

        image = self.tmp / "my scan.nii"
        image.write_bytes(b"")
        calls, failures = [], list(failures)
        popen = subprocess.Popen

        def start(cmd, **kwargs):
            calls.append(dict(zip(cmd[2:], cmd[3:])))
            stage = cmd[2]
            failed = stage in failures and not failures.remove(stage)
            return popen(["bash", "-c", f"echo a line of {stage}; exit {int(failed)}"], **kwargs)

        printed = io.StringIO()
        with mock.patch.object(orchestrator.subprocess, "Popen", start), \
                mock.patch.object(orchestrator, "_device", return_value="cpu"), \
                mock.patch("t1prep.report.merge_surface_measures"), \
                contextlib.redirect_stdout(printed):
            done = orchestrator._process_single(str(image), orchestrator.Options(
                out_dir=str(self.tmp / "out"), **{"verbose": False, **settings}))
        return done, calls, printed.getvalue()

    def test_a_name_with_a_space(self):
        done, (volume, *surfaces), _ = self.process()
        self.assertTrue(done)
        self.assertEqual(volume["--name"], "my scan")
        self.assertEqual([s["--bname"] for s in surfaces], ["my scan", "my scan"])
        self.assertEqual([s["--side"] for s in surfaces], ["left", "right"])
        self.assertEqual({s["--report-log"] for s in surfaces}, {str(self.log)})

    def test_the_surfaces_go_on_with_the_log_of_the_segmentation(self):
        self.process(no_surf=True)
        self.process(no_seg=True)
        self.assertIn("a line of t1prep.segment", self.log.read_text())
        # ... and a new segmentation begins a new one
        self.process(no_surf=True)
        self.assertEqual(self.log.read_text().count("T1Prep version"), 1)

    def test_a_failure_and_a_second_attempt(self):
        done, calls, printed = self.process(["t1prep.segment"])
        self.assertFalse(done)
        self.assertEqual(len(calls), 1)                 # no surfaces
        self.assertIn(f"Error in {self.tmp / 'my scan.nii'}", printed)
        done, calls, printed = self.process(["t1prep.segment", "t1prep.surface_estimation"],
                                            retry=True)
        self.assertTrue(done)
        self.assertEqual(len(calls), 2 + 4)
        self.assertNotIn("Error in", printed)
        self.assertEqual(self.log.read_text().count("Retrying"), 2)

    def test_what_the_launcher_follows(self):
        """A header for each stage, whose steps count from zero."""
        with mock.patch.dict(os.environ, {"T1PREP_WEBUI": "1"}):
            _, (volume, left, _), printed = self.process(verbose=True)
        self.assertEqual(volume["--count"], "8")
        self.assertEqual((left["--progress-start-count"], left["--progress-end-count"]), ("0", "8"))
        self.assertLess(printed.index("Volume Segmentation"), printed.index("Surface Estimation"))
        with mock.patch.dict(os.environ, {"T1PREP_WEBUI": ""}):
            _, (volume, left, _), printed = self.process(verbose=True)
        self.assertEqual(volume["--count"], "15")       # one bar for both
        self.assertEqual((left["--progress-start-count"], left["--progress-end-count"]), ("7", "15"))
        self.assertNotIn("Surface Estimation", printed)


if __name__ == "__main__":
    unittest.main()

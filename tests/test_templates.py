"""The templates and atlases: pinned by a manifest, downloaded and checked at first use.

They come from a CAT-Templates release, one archive per set of files, or from
a checkout of that repository beside a source checkout of T1Prep.  The
downloads here come from a local ``file://`` folder, so no test needs the
network.
"""

import hashlib
import io
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from t1prep import _atlas, templates  # noqa: E402
from t1prep.launch import options  # noqa: E402

_MNI = templates.MNI_FOLDER


def _tmpdir(case):
    tmp = tempfile.TemporaryDirectory()
    case.addCleanup(tmp.cleanup)
    return Path(tmp.name)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TestManifest(unittest.TestCase):
    """``data/templates.tsv``, the copy of the manifest of the pinned release."""

    def test_the_files_t1prep_asks_for_are_in_it(self):
        # by name in the code; a release that lost one would fail every run
        for folder, names in {
            _MNI: [*(f"Template_{k}_GS.nii.gz" for k in range(5)),
                   "Template_05mm_bet.nii.gz", "csf_TPM.nii.gz",
                   "cat_bloodvessels.nii.gz", "cat_wmh.nii.gz",
                   "IBSR.nii.gz", "IBSR.csv",
                   "Neuromorphometrics.nii.gz", "Neuromorphometrics.csv",
                   "tpl-MNI152NLin6Asym_to-MNI152NLin2009cAsym_desc-disp_xfm.nii.gz",
                   "tpl-MNI152NLin2009cAsym_to-MNI152NLin6Asym_desc-disp_xfm.nii.gz"],
            "templates_surfaces_32k": [f"{h}.{n}" for h in ("lh", "rh") for n in
                                       ("central.freesurfer.gii", "sphere.freesurfer.gii",
                                        "mask")],
            "templates_surfaces_fsLR": [f"{h}.{n}.gii" for h in ("lh", "rh") for n in
                                        ("sphere.fsLR", "sphere.fsLR_deformed",
                                         "midthickness.fsLR")],
        }.items():
            pinned = {f for a in templates.ARCHIVES.values() for f in a.files}
            for name in names:
                with self.subTest(file=name):
                    self.assertIn(f"{folder}/{name}", pinned)

    def test_no_file_is_in_two_archives(self):
        files = [f for a in templates.ARCHIVES.values() for f in a.files]
        self.assertEqual(len(files), len(set(files)))

    def test_the_release_names_the_download_and_the_cache_folder(self):
        self.assertRegex(templates.TEMPLATE_RELEASE, r"^\d{4}\.\d{2}(\.\d+)?$")
        self.assertTrue(templates._DEFAULT_TEMPLATE_URL.endswith(
            f"/CAT-Templates/releases/download/{templates.TEMPLATE_RELEASE}"))
        cache = _tmpdir(self)
        with (
            mock.patch.dict(os.environ),
            mock.patch.object(templates, "user_cache_dir", return_value=cache),
        ):
            os.environ.pop("T1PREP_TEMPLATE_DIR", None)
            self.assertEqual(templates._resolve_template_dir(),
                             cache / "templates" / templates.TEMPLATE_RELEASE)

    def test_T1PREP_TEMPLATE_DIR_is_taken_as_it_is(self):
        with mock.patch.dict(os.environ, {"T1PREP_TEMPLATE_DIR": "/opt/t1prep/templates"}):
            self.assertEqual(templates._resolve_template_dir(), Path("/opt/t1prep/templates"))
            self.assertIsNone(templates._find_checkout())

    @unittest.skipUnless(templates.CHECKOUT_DIR, "no CAT-Templates checkout beside this one")
    def test_the_checkout_beside_this_one_holds_the_pinned_files(self):
        # a source checkout runs with the files there: results that differ
        # from an installation's must not go unnoticed
        script = templates.CHECKOUT_DIR / "tools" / "make_release.py"
        done = subprocess.run([sys.executable, str(script), "--check",
                               str(templates.MANIFEST_FILE)], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)


class _WithARelease(unittest.TestCase):
    """A small release in a local folder and an installed T1Prep without files."""

    FILES = {
        "volumes.tar.gz": {f"{_MNI}/Template_4_GS.nii.gz": b"template 4",
                           f"{_MNI}/IBSR.nii.gz": b"labels",
                           f"{_MNI}/IBSR.csv": b"ROIid;ROIname\n",
                           f"{_MNI}/IBSR.txt": b"the IBSR atlas\n"},
        "surfaces.tar.gz": {"atlases_surfaces_32k/lh.dk.annot": b"left",
                            "atlases_surfaces_32k/rh.dk.annot": b"right"},
    }

    def setUp(self):
        self.release = _tmpdir(self)
        self.cache = _tmpdir(self) / "templates"
        self.pins = {name: self.pack(name, files) for name, files in self.FILES.items()}
        for attr, value in (
            ("ARCHIVES", self.pins),
            ("TEMPLATE_DIR", self.cache),
            ("TEMPLATE_URL", self.release.as_uri()),
            ("CHECKOUT_DIR", None),
        ):
            patcher = mock.patch.object(templates, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def pack(self, name, files, extra=()):
        with tarfile.open(self.release / name, "w:gz") as tar:
            for path, data in [("LICENSE", b"terms"), *files.items(), *extra]:
                info = tarfile.TarInfo(path)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        data = (self.release / name).read_bytes()
        return templates.Archive(_sha256(data), len(data), tuple(files))

    def leftovers(self):
        return sorted(p.name for p in self.cache.iterdir() if p.name.startswith(".download"))

    def no_download(self):
        return mock.patch.object(templates, "_fetch", side_effect=AssertionError)


class TestDownload(_WithARelease):
    def test_a_folder_is_downloaded_once(self):
        path = templates.folder("atlases_surfaces_32k", verbose=False)
        self.assertEqual(path, self.cache / "atlases_surfaces_32k")
        self.assertEqual((path / "rh.dk.annot").read_bytes(), b"right")
        self.assertEqual((self.cache / "LICENSE").read_bytes(), b"terms")
        self.assertEqual(self.leftovers(), [])
        self.assertFalse((self.cache / _MNI).exists())  # nobody asked for it
        with self.no_download():
            self.assertEqual(templates.folder("atlases_surfaces_32k"), path)

    def test_a_file_that_went_missing_is_downloaded_again(self):
        path = templates.folder("atlases_surfaces_32k", verbose=False)
        (path / "lh.dk.annot").unlink()
        templates.folder("atlases_surfaces_32k", verbose=False)
        self.assertEqual((path / "lh.dk.annot").read_bytes(), b"left")

    def test_a_foreign_archive_is_discarded(self):
        self.pack("surfaces.tar.gz", {"atlases_surfaces_32k/lh.dk.annot": b"foreign"})
        with self.assertRaisesRegex(RuntimeError, "is not the archive"):
            templates.folder("atlases_surfaces_32k", verbose=False)
        self.assertFalse((self.cache / "atlases_surfaces_32k").exists())
        self.assertEqual(self.leftovers(), [])

    def test_a_failed_download_says_how_to_get_the_files(self):
        (self.release / "volumes.tar.gz").unlink()
        with self.assertRaisesRegex(RuntimeError, "T1PREP_TEMPLATE_URL"):
            templates.folder(_MNI, verbose=False)

    def test_an_archive_without_a_listed_file_is_an_error(self):
        pin = self.pins["surfaces.tar.gz"]
        self.pins["surfaces.tar.gz"] = pin._replace(
            files=(*pin.files, "atlases_surfaces_32k/lh.new.annot"))
        with self.assertRaisesRegex(RuntimeError, "lh.new.annot"):
            templates.folder("atlases_surfaces_32k", verbose=False)

    def test_nothing_is_written_outside_the_folder(self):
        files = self.FILES["surfaces.tar.gz"]
        self.pins["surfaces.tar.gz"] = self.pack(
            "surfaces.tar.gz", files, [("../outside", b"x"), ("/tmp/outside.t1prep", b"x")])
        templates.folder("atlases_surfaces_32k", verbose=False)
        self.assertFalse((self.cache.parent / "outside").exists())
        self.assertFalse(Path("/tmp/outside.t1prep").exists())

    def test_an_unknown_folder_names_the_known_ones(self):
        with self.assertRaisesRegex(KeyError, "atlases_surfaces_32k"):
            templates.folder("templates_surfaces_99k")

    def test_everything_is_prepared(self):
        templates.prepare_template_files(verbose=False)
        for files in self.FILES.values():
            for path, data in files.items():
                self.assertEqual((self.cache / path).read_bytes(), data)

    def test_force_keeps_the_old_files_when_the_download_fails(self):
        templates.prepare_template_files(verbose=False)
        (self.release / "surfaces.tar.gz").unlink()
        with self.assertRaises(RuntimeError):
            templates.prepare_template_files(verbose=False, force=True)
        with self.no_download():
            templates.prepare_template_files()

    def test_the_bash_tools_get_the_path_alone_on_stdout(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            templates.main(["--folder", "atlases_surfaces_32k"])
        self.assertEqual(out.getvalue(), f"{self.cache / 'atlases_surfaces_32k'}\n")
        self.assertIn("Downloading surfaces.tar.gz", err.getvalue())

    def test_they_get_one_line_when_there_is_no_such_folder(self):
        with self.assertRaises(SystemExit) as stop:
            templates.main(["--folder", "templates_surfaces_99k"])
        self.assertRegex(stop.exception.code, "^ERROR: no folder templates_surfaces_99k")


class TestCheckout(_WithARelease):
    """A checkout of CAT-Templates beside the source checkout of T1Prep."""

    def setUp(self):
        super().setUp()
        self.github = _tmpdir(self).resolve()
        (self.github / "T1Prep" / "scripts").mkdir(parents=True)
        (self.github / "T1Prep" / "scripts" / "T1Prep").touch()
        self.beside = self.github / "CAT-Templates"
        for files in self.FILES.values():
            for path in files:
                (self.beside / path).parent.mkdir(parents=True, exist_ok=True)
                (self.beside / path).write_bytes(b"edited")
        module = self.github / "T1Prep" / "src" / "t1prep" / "templates.py"
        patcher = mock.patch.object(templates, "__file__", str(module))
        patcher.start()
        self.addCleanup(patcher.stop)
        environ = mock.patch.dict(os.environ)
        environ.start()
        self.addCleanup(environ.stop)
        os.environ.pop("T1PREP_TEMPLATE_DIR", None)

    def test_it_takes_the_place_of_the_download(self):
        self.assertEqual(templates._find_checkout(), self.beside)
        with mock.patch.object(templates, "CHECKOUT_DIR", self.beside), self.no_download():
            self.assertEqual(templates.folder(_MNI), self.beside / _MNI)
            templates.prepare_template_files(force=True)

    def test_one_that_lacks_a_file_is_not_used_and_says_so(self):
        (self.beside / _MNI / "IBSR.csv").unlink()
        err = io.StringIO()
        with redirect_stderr(err):
            self.assertIsNone(templates._find_checkout())
        self.assertIn("IBSR.csv", err.getvalue())

    def test_an_installed_t1prep_does_not_look_for_one(self):
        (self.github / "T1Prep" / "scripts" / "T1Prep").unlink()
        self.assertIsNone(templates._find_checkout())


class TestLookup(_WithARelease):
    def test_a_missing_template_is_downloaded(self):
        path = _atlas.resolve_template_file("Template_4_GS", ".nii.gz")
        self.assertEqual(path, str(self.cache / _MNI / "Template_4_GS.nii.gz"))
        self.assertEqual(Path(path).read_bytes(), b"template 4")

    def test_upper_and_lower_case_do_not_matter(self):
        self.assertEqual(_atlas.resolve_template_file("ibsr", ".csv"),
                         str(self.cache / _MNI / "IBSR.csv"))

    def test_an_atlas_the_user_added_is_found(self):
        (templates.folder(_MNI, verbose=False) / "mine.nii.gz").write_bytes(b"m")
        self.assertEqual(_atlas.resolve_template_file("mine", ".nii.gz"),
                         str(self.cache / _MNI / "mine.nii.gz"))

    def test_an_unknown_template_is_not_found_and_not_downloaded(self):
        with self.no_download(), self.assertRaises(FileNotFoundError):
            _atlas.resolve_template_file("no_such_atlas", ".nii.gz")

    def test_the_forms_offer_atlases_that_are_not_downloaded_yet(self):
        with self.no_download():
            self.assertEqual(options.list_atlas_names(), ["IBSR"])
            self.assertEqual(options.list_surface_atlas_names(), ["dk"])
            self.assertEqual(options.atlas_description("IBSR"), "")
        templates.folder(_MNI, verbose=False)
        self.assertEqual(options.atlas_description("IBSR"), "the IBSR atlas")

    def test_only_files_of_the_release_are_downloaded_by_path(self):
        chosen = self.cache / "atlases_surfaces_32k" / "lh.dk.annot"
        self.assertEqual(templates.ensure(str(chosen), verbose=False).read_bytes(), b"left")
        with self.no_download():
            templates.ensure("/data/lh.other.annot")


if __name__ == "__main__":
    unittest.main()

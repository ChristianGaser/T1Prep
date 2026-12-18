"""The shooting templates: kept out of the wheel, downloaded and checked at first use.

A source checkout holds ``Template_{0..4}_GS.nii.gz`` in its data folder; an
installed T1Prep fetches them from a GitHub release into the user cache.  The
downloads here come from a local ``file://`` folder, so no test needs the
network.
"""

import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from t1prep import _atlas, templates  # noqa: E402

_NAMES = sorted(templates.TEMPLATE_SHA256)


def _tmpdir(case):
    tmp = tempfile.TemporaryDirectory()
    case.addCleanup(tmp.cleanup)
    return Path(tmp.name)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TestRelease(unittest.TestCase):
    def test_the_checksums_are_those_of_the_source_tree(self):
        # changed templates without a new release would be refused as foreign
        # downloads -- or, worse, a new release would be checked against the
        # old files
        for name in _NAMES:
            data = (templates._SOURCE_DIR / name).read_bytes()
            self.assertEqual(_sha256(data), templates.TEMPLATE_SHA256[name], name)

    def test_all_five_levels_are_downloaded(self):
        self.assertEqual(_NAMES, [f"Template_{k}_GS.nii.gz" for k in range(5)])

    def test_the_release_names_the_download(self):
        self.assertTrue(
            templates._DEFAULT_TEMPLATE_URL.endswith(f"/download/{templates.TEMPLATE_RELEASE}")
        )

    def test_the_templates_live_in_a_cache_folder_named_after_the_release(self):
        cache = _tmpdir(self)
        with (
            mock.patch.dict(os.environ),
            mock.patch.object(templates, "user_cache_dir", return_value=cache),
        ):
            os.environ.pop("T1PREP_TEMPLATE_DIR", None)
            self.assertEqual(
                templates._resolve_template_dir(),
                cache / "templates" / templates.TEMPLATE_RELEASE,
            )

    def test_T1PREP_TEMPLATE_DIR_is_taken_as_it_is(self):
        with mock.patch.dict(os.environ, {"T1PREP_TEMPLATE_DIR": "/opt/t1prep/templates"}):
            self.assertEqual(templates._resolve_template_dir(), Path("/opt/t1prep/templates"))

    def test_the_wheel_leaves_them_out(self):
        text = (_SRC.parent / "pyproject.toml").read_text()
        self.assertIn('"data/templates_MNI152NLin2009cAsym/Template_?_GS.nii.gz"', text)


class TestDownload(unittest.TestCase):
    """Downloads from a local folder standing in for the release."""

    def setUp(self):
        self.release = _tmpdir(self)
        self.cache = _tmpdir(self) / "templates"
        self.data = {name: f"template {name}".encode() for name in _NAMES}
        for name, data in self.data.items():
            (self.release / name).write_bytes(data)
        for attr, value in (
            ("TEMPLATE_SHA256", {n: _sha256(d) for n, d in self.data.items()}),
            ("TEMPLATE_DIR", self.cache),
            ("TEMPLATE_URL", self.release.as_uri()),
            ("_SOURCE_DIR", _tmpdir(self)),  # an installed T1Prep: no templates of its own
        ):
            patcher = mock.patch.object(templates, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _leftovers(self):
        lock = ".t1prep_prepare.lock"
        return sorted(p.name for p in self.cache.iterdir() if p.name not in {*self.data, lock})

    def test_a_missing_template_is_downloaded_once(self):
        name = "Template_4_GS.nii.gz"
        path = templates.template_file(name, verbose=False)
        self.assertEqual(path, self.cache / name)
        self.assertEqual(path.read_bytes(), self.data[name])
        self.assertEqual(self._leftovers(), [])
        with mock.patch.object(templates, "_fetch", side_effect=AssertionError):
            self.assertEqual(templates.template_file(name, verbose=False), path)

    def test_a_foreign_file_is_discarded(self):
        name = "Template_0_GS.nii.gz"
        (self.release / name).write_bytes(b"something else")
        with self.assertRaisesRegex(RuntimeError, "not the template"):
            templates.template_file(name, verbose=False)
        self.assertFalse((self.cache / name).exists())
        self.assertEqual(self._leftovers(), [])

    def test_a_failed_download_says_how_to_get_the_templates(self):
        (self.release / "Template_1_GS.nii.gz").unlink()
        with self.assertRaisesRegex(RuntimeError, "T1PREP_TEMPLATE_URL"):
            templates.template_file("Template_1_GS.nii.gz", verbose=False)

    def test_only_the_shooting_templates_are_downloaded(self):
        with self.assertRaises(KeyError):
            templates.template_file("neuromorphometrics.nii.gz", verbose=False)

    def test_all_templates_are_prepared(self):
        templates.prepare_template_files(verbose=False)
        for name, data in self.data.items():
            self.assertEqual((self.cache / name).read_bytes(), data)

    def test_a_source_checkout_downloads_nothing(self):
        source = _tmpdir(self)
        for name in self.data:
            (source / name).write_bytes(b"own")
        with (
            mock.patch.object(templates, "_SOURCE_DIR", source),
            mock.patch.object(templates, "_fetch", side_effect=AssertionError),
        ):
            templates.prepare_template_files(verbose=False)
            templates.prepare_template_files(verbose=False, force=True)

    def test_force_keeps_the_old_file_when_the_download_fails(self):
        templates.prepare_template_files(verbose=False)
        (self.release / "Template_2_GS.nii.gz").unlink()
        with self.assertRaises(RuntimeError):
            templates.prepare_template_files(verbose=False, force=True)
        for name, data in self.data.items():
            self.assertEqual((self.cache / name).read_bytes(), data)


class TestResolver(unittest.TestCase):
    """``resolve_template_file`` downloads only what the data folder lacks."""

    def setUp(self):
        self.folder = _tmpdir(self)
        patcher = mock.patch.object(_atlas, "TEMPLATE_PATH_T1PREP", self.folder)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_template_in_the_data_folder_is_not_downloaded(self):
        (self.folder / "Template_4_GS.nii.gz").write_bytes(b"t")
        with mock.patch.object(templates, "template_file", side_effect=AssertionError):
            self.assertEqual(
                _atlas.resolve_template_file("Template_4_GS", ".nii.gz"),
                os.path.join(self.folder, "Template_4_GS.nii.gz"),
            )

    def test_a_missing_shooting_template_is_downloaded(self):
        cached = Path("/cache/Template_4_GS.nii.gz")
        with mock.patch.object(templates, "template_file", return_value=cached) as fetch:
            self.assertEqual(
                _atlas.resolve_template_file("Template_4_GS", ".nii.gz"), str(cached)
            )
        fetch.assert_called_once_with("Template_4_GS.nii.gz")

    def test_other_missing_templates_are_not_found(self):
        with mock.patch.object(templates, "template_file", side_effect=AssertionError):
            with self.assertRaises(FileNotFoundError):
                _atlas.resolve_template_file("neuromorphometrics", ".nii.gz")


if __name__ == "__main__":
    unittest.main()

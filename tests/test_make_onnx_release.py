"""``scripts/make_onnx_release.py``: the release with the networks as ONNX files."""

import hashlib
import importlib.util
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "make_onnx_release", ROOT / "scripts" / "make_onnx_release.py"
)
release = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(release)


class TestTheArchive(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.folder = self.tmp / release.FOLDER
        self.folder.mkdir()
        for name in ("b.onnx", "a.onnx", "LICENSE"):
            (self.folder / name).write_bytes(name.encode() * 100)

    def test_it_depends_on_the_files_alone(self):
        first, second = self.tmp / "1.tar.gz", self.tmp / "2.tar.gz"
        release.pack(self.folder, first)
        for path in self.folder.iterdir():
            path.touch()
            path.chmod(0o600)
        release.pack(self.folder, second)
        self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_the_manifest_holds_every_file_with_its_checksum(self):
        archive = self.tmp / "networks_onnx.tar.gz"
        release.pack(self.folder, archive)
        lines = [
            line.split("\t")
            for line in release.manifest(self.folder, archive).decode().splitlines()
        ]
        self.assertEqual(lines[0][0::3], ["archive", archive.name])
        self.assertEqual(lines[0][1], hashlib.sha256(archive.read_bytes()).hexdigest())
        with tarfile.open(archive) as tar:
            packed = {m.name: tar.extractfile(m).read() for m in tar.getmembers()}
        self.assertEqual([line[4] for line in lines[1:]], sorted(packed))
        for kind, sha256, size, name, path in lines[1:]:
            self.assertEqual((kind, name), ("file", archive.name))
            self.assertEqual(sha256, hashlib.sha256(packed[path]).hexdigest())
            self.assertEqual(int(size), len(packed[path]))


class TestTheTexts(unittest.TestCase):
    def test_the_license_is_that_of_the_networks(self):
        text = release.license_text((ROOT / "NOTICE").read_text(encoding="utf-8"))
        self.assertTrue(text.startswith("MIT License\n"))
        for owner in (
            "deepmriprep  Copyright (c) 2024",
            "deepbet      Copyright (c) 2023",
        ):
            self.assertIn(owner, text)
        self.assertIn("The above copyright notice and this permission notice", text)
        self.assertTrue(text.endswith("SOFTWARE.\n"))
        self.assertNotIn("Gaser", text)

    def test_the_readme_lists_every_network(self):
        try:
            import onnx  # noqa: F401
        except ImportError:
            self.skipTest("onnx not installed")
        from t1prep.nn.models import NETWORKS

        text = release.readme()
        for name in NETWORKS:
            self.assertIn(f"| `{name}.onnx` |", text)


class TestTheProgram(unittest.TestCase):
    def test_it_writes_the_three_files_of_the_release(self):
        """All of ``main()`` on every Python T1Prep supports, without the weights."""
        try:
            from t1prep.nn import onnx_graph
        except ImportError:
            self.skipTest("onnx not installed")

        def write_models(folder):
            folder.mkdir()
            (folder / "brain_extraction_model.onnx").write_bytes(b"network")

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            with mock.patch.object(onnx_graph, "write_models", write_models):
                with redirect_stdout(StringIO()):
                    self.assertEqual(release.main(["--out-dir", str(out)]), 0)
            self.assertEqual(
                sorted(path.name for path in out.iterdir()),
                ["networks.tsv", "networks_onnx.tar.gz", "notes.md"],
            )
            text = (out / "networks.tsv").read_bytes()
            self.assertNotIn(b"\r", text)
            self.assertEqual(
                [line.split(b"\t")[-1] for line in text.splitlines()],
                [
                    b"networks_onnx.tar.gz",
                    b"networks_onnx/LICENSE",
                    b"networks_onnx/README.md",
                    b"networks_onnx/brain_extraction_model.onnx",
                ],
            )
            notes = (out / "notes.md").read_text(encoding="utf-8")
            self.assertIn(hashlib.sha256(text).hexdigest(), notes)


if __name__ == "__main__":
    unittest.main()

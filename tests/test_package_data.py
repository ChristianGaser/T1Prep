"""What the wheel ships of ``src/t1prep/data``.

No folder: the network weights, the templates and the atlases are downloaded.
A folder that is added there without a word in ``pyproject.toml`` would work
in a source checkout and be missing from every installation, as the 164k
templates once were for months.
"""

import re
import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_DATA = _ROOT / "src" / "t1prep" / "data"
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

#: Left out of the wheel on purpose: the weights are downloaded on first use
#: (they would take the wheel over PyPI's size limit)
_NOT_SHIPPED = {"models"}


def shipped_patterns():
    """The ``data/...`` patterns of the package data in pyproject.toml."""
    text = (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    block = text[text.index("[tool.setuptools.package-data]"):]
    return re.findall(r'"data/([^"]+)"', block)


@unittest.skipUnless(_DATA.is_dir(), "no source tree")
class TestTheWheelShipsTheDataFiles(unittest.TestCase):
    def test_every_file_beside_the_downloaded_folders_is_shipped(self):
        files = [path for path in _DATA.rglob("*")
                 if path.is_file() and not path.name.startswith((".", "__init__"))
                 and not {"__pycache__", *_NOT_SHIPPED} & set(path.parts)]
        self.assertIn(_DATA / "templates.tsv", files)
        for path in files:
            with self.subTest(file=path.name):
                self.assertTrue(any(path.relative_to(_DATA).match(p)
                                    for p in shipped_patterns()))

    def test_the_viewer_s_template_folders_are_downloaded(self):
        from t1prep import templates
        from t1prep.gui import cat_surf_view

        for name in cat_surf_view.TEMPLATE_HEMI_POINTS.values():
            with self.subTest(folder=name):
                self.assertIn("lh.central.freesurfer.gii", templates.listing(name))


@unittest.skipUnless((_DATA / "models").is_dir(), "no model archives in this tree")
class TestOnlyTheNetworksInUseAreKept(unittest.TestCase):
    def test_no_archive_of_a_network_t1prep_does_not_run(self):
        # warp_model.pt (90 MB) and segmentation_nogm_model.pt stayed in the
        # repository long after shooting and the nogm rule had replaced them
        from t1prep.nn.models import NETWORKS

        archives = {path.stem for path in (_DATA / "models").glob("*.pt")}
        self.assertEqual(archives - set(NETWORKS), set())


class TestTheNoticeNamesWhatT1PrepIsBuiltOn(unittest.TestCase):
    """T1Prep redistributes deepmriprep's and deepbet's networks and a port of
    their code; their MIT licence asks for its notice to come along."""

    def test_both_packages_with_their_licence(self):
        notice = (_ROOT / "NOTICE").read_text(encoding="utf-8")
        for needed in ("deepmriprep", "deepbet", "MIT License",
                       "Medical Machine Learning Lab", "arXiv:2408.10656",
                       "The above copyright notice and this permission notice"):
            with self.subTest(needed=needed):
                self.assertIn(needed, notice)

    def test_the_readme_points_at_it(self):
        self.assertIn("(NOTICE)", (_ROOT / "README.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

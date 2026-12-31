"""``scripts/qa_calibrate.py``: which file is an image and which its label map."""

import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "qa_calibrate.py"
_spec = importlib.util.spec_from_file_location("qa_calibrate", _SCRIPT)
qa_calibrate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qa_calibrate)

IMAGES = [Path(f"BWP/T1_pn{pn}_rf020pA.nii.gz") for pn in (1, 5, 9)]
MAPS = [Path(f"BWP/mri/p0T1_pn{pn}_rf020pA.nii") for pn in (1, 5, 9)]


def test_every_image_gets_its_own_label_map():
    assert qa_calibrate.pair([*MAPS[::-1], *IMAGES], None) == list(zip(IMAGES, MAPS))


def test_a_pattern_for_label_leaves_no_label_map_among_the_images():
    """``--label p0*`` hands the first file to the option and the others to the images."""
    assert qa_calibrate.pair([*MAPS[1:], *IMAGES], MAPS[0]) == list(zip(IMAGES, MAPS))


def test_one_label_map_for_all():
    assert qa_calibrate.pair(IMAGES, MAPS[0]) == [(image, MAPS[0]) for image in IMAGES]


def test_a_missing_label_map_is_an_error():
    with pytest.raises(SystemExit, match="p0T1_pn9"):
        qa_calibrate.pair([*MAPS[:2], *IMAGES], None)


def test_the_levels_are_those_of_cat26():
    assert [qa_calibrate.MEASURES["NCR"][1](pn) for pn in (1, 5, 9)] == [1, 3, 5]
    assert [qa_calibrate.MEASURES["ICR"][1](rf) for rf in (20, 60, 100)] == [1, 2, 3]

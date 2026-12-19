"""The shooting templates, which an installed T1Prep downloads at first use.

``Template_{0..4}_GS.nii.gz`` are the five levels of the geodesic shooting
template, coarse to fine.  Each holds six classes: GM, WM, CSF, bone, soft
tissue and air.  The registration reads only GM and WM (:mod:`t1prep._shoot`);
``--unified-seg`` takes all six as its priors.  Together they take 44 MB, which
would bring the wheel within 5 MB of PyPI's 100 MB limit, so the wheel leaves
them out:

- a source checkout has them in ``data/templates_MNI152NLin2009cAsym``, like
  every other template;
- an installed T1Prep fetches them once from the GitHub release
  :data:`TEMPLATE_RELEASE` into :data:`TEMPLATE_DIR`, when
  :func:`t1prep._atlas.resolve_template_file` first asks for one, or ahead of
  time with ``t1prep-download-models``.

Each download is checked against :data:`TEMPLATE_SHA256` before it is moved
into place, so a broken or foreign file never passes for a template.

New templates are a new release: upload the five files as its assets, set
:data:`TEMPLATE_RELEASE` to its tag and :data:`TEMPLATE_SHA256` to their
checksums.  ``tests/test_templates.py`` holds the checksums against the files
of the source tree.  Publish that release before the code that pins it, with a
tag that does not start with ``v`` ("Publish to PyPI" builds those):
``make release`` stops unless ``scripts/check_release_assets.py`` downloads
every template as pinned.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

from ._download import download_with_progress, folder_lock, user_cache_dir
from ._names import DATA_PATH_T1PREP

__all__ = [
    "TEMPLATE_DIR",
    "TEMPLATE_RELEASE",
    "TEMPLATE_SHA256",
    "TEMPLATE_URL",
    "in_source_tree",
    "is_downloaded_template",
    "prepare_template_files",
    "template_file",
]

#: The GitHub release whose assets are the templates.  They are kept in a
#: folder named after it, so the templates of another release never mix
#: with them.
TEMPLATE_RELEASE: str = "templates-2026.12"

#: SHA-256 of every template the release holds.
TEMPLATE_SHA256: dict = {
    "Template_0_GS.nii.gz": "5e628536ba875b08057b89b630cbc59d12c40b09dec21c388a7881667cff1e25",
    "Template_1_GS.nii.gz": "9854fa2a02114177ca0c276eab78a99faea5b784466fa07ea830238854f77e81",
    "Template_2_GS.nii.gz": "47d1369905d4afc868f78853d21bb11669d6d0e6b83b9b64e5875df04f133d6b",
    "Template_3_GS.nii.gz": "2ca55887250ef7c11146b45d1ee69293eabed9bd39aaee059ad2725fd07ccac7",
    "Template_4_GS.nii.gz": "051bcbc78d91e4d3e4336424778b7ccd5ba9c47bbd313cd7534c661d05d366ee",
}


def _resolve_template_dir() -> Path:
    """Decide where T1Prep keeps the downloaded templates.

    ``T1PREP_TEMPLATE_DIR`` when set, otherwise a folder named after
    :data:`TEMPLATE_RELEASE` in the user cache, beside the network weights:
    ``~/Library/Caches/t1prep/templates/<release>`` on macOS,
    ``$XDG_CACHE_HOME/t1prep/templates/<release>`` or
    ``~/.cache/t1prep/templates/<release>`` on Linux,
    ``%LOCALAPPDATA%\\t1prep\\Cache\\templates\\<release>`` on Windows.
    """
    override = os.environ.get("T1PREP_TEMPLATE_DIR")
    if override:
        return Path(override)
    return user_cache_dir() / "templates" / TEMPLATE_RELEASE


#: Directory where the downloaded templates are kept.
TEMPLATE_DIR: Path = _resolve_template_dir()

#: The folder the templates are downloaded from: the release's assets.
#: ``T1PREP_TEMPLATE_URL`` replaces it, e.g. with a mirror or a local
#: ``file://`` folder.
_DEFAULT_TEMPLATE_URL = (
    "https://github.com/ChristianGaser/T1Prep/releases/download/" f"{TEMPLATE_RELEASE}"
)
TEMPLATE_URL: str = os.environ.get("T1PREP_TEMPLATE_URL", _DEFAULT_TEMPLATE_URL)


#: Where a source checkout holds the templates (``utils.TEMPLATE_PATH_T1PREP``,
#: looked up first); the wheel leaves them out.
_SOURCE_DIR = DATA_PATH_T1PREP / "templates_MNI152NLin2009cAsym"


def in_source_tree() -> bool:
    """Whether this T1Prep has every template in its own data folder (a source checkout)."""
    return all((_SOURCE_DIR / f).is_file() for f in TEMPLATE_SHA256)


def is_downloaded_template(filename: str) -> bool:
    """Whether *filename* (e.g. ``Template_4_GS.nii.gz``) is one of the downloaded templates."""
    return filename in TEMPLATE_SHA256


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _fetch(filename: str, verbose: bool) -> None:
    """Download *filename* into :data:`TEMPLATE_DIR`, checking it first."""
    url = f"{TEMPLATE_URL.rstrip('/')}/{filename}"
    if verbose:
        print(f"Downloading {filename} from:\n  {url}")
    # a folder in TEMPLATE_DIR, so the checked file is renamed, not copied
    with tempfile.TemporaryDirectory(dir=TEMPLATE_DIR, prefix=".download.") as tmp:
        part = Path(tmp) / filename
        try:
            download_with_progress(url, part)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to download the template {filename} from {url}: {exc}\n"
                "Check your internet connection, run t1prep-download-models where "
                "there is one, or set T1PREP_TEMPLATE_URL to another folder that "
                f"holds the templates of {TEMPLATE_RELEASE}."
            ) from exc
        digest = _sha256(part)
        if digest != TEMPLATE_SHA256[filename]:
            raise RuntimeError(
                f"The download of {filename} from {url} is not the template of "
                f"{TEMPLATE_RELEASE} (SHA-256 {digest}, expected "
                f"{TEMPLATE_SHA256[filename]}); it was discarded."
            )
        part.chmod(0o644)
        os.replace(part, TEMPLATE_DIR / filename)


def template_file(filename: str, verbose: bool = True) -> Path:
    """Path of the downloaded template *filename*, downloading it if it is missing.

    Args:
        filename: One of :data:`TEMPLATE_SHA256`, e.g. ``Template_4_GS.nii.gz``.
        verbose: Print what is downloaded.

    Raises:
        KeyError: *filename* is not one of the downloaded templates.
        RuntimeError: The download failed or brought another file.
    """
    if not is_downloaded_template(filename):
        raise KeyError(f"{filename} is not one of the templates T1Prep downloads")
    dest = TEMPLATE_DIR / filename
    if dest.is_file():
        return dest
    TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
    with folder_lock(TEMPLATE_DIR):
        if not dest.is_file():  # a run that held the lock may have fetched it
            _fetch(filename, verbose)
    return dest


def prepare_template_files(verbose: bool = True, force: bool = False) -> None:
    """Make sure every template is in :data:`TEMPLATE_DIR`, downloading what is missing.

    Nothing is done in a source checkout, whose own templates are used.

    Args:
        verbose: Print what is downloaded.
        force: Download every template again, even those already there.
    """
    if in_source_tree():
        return
    if not force:
        for filename in TEMPLATE_SHA256:
            template_file(filename, verbose)
        return
    # each file is replaced only once its successor has been checked
    TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
    with folder_lock(TEMPLATE_DIR):
        for filename in TEMPLATE_SHA256:
            _fetch(filename, verbose)

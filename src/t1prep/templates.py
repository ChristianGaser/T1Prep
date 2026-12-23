"""The templates and atlases, which T1Prep downloads from CAT-Templates.

They live in a repository of their own, shared with CAT-Surface
(https://github.com/ChristianGaser/CAT-Templates), and are not part of the
wheel.  A CAT-Templates release holds one archive per set of files, and T1Prep
downloads a set when something first asks for one of its files:

- ``shooting_templates``, ``atlases_volumes`` and ``templates_volumes``, which
  together make the folder ``templates_MNI152NLin2009cAsym``: every
  segmentation;
- ``templates_surfaces_32k`` and ``atlases_surfaces_32k``: every surface;
- ``templates_surfaces_fsLR``: ``--fmriprep``;
- ``templates_surfaces_4k`` and ``templates_surfaces_164k``: the viewer and
  the surface tools, for data on these meshes.

``t1prep-download-models`` fetches all of them ahead of time.

:data:`MANIFEST_FILE` pins the release: its tag, the SHA-256 of every archive
and the files in it.  An archive is unpacked only after its checksum has been
verified.  To move to another release, build it in CAT-Templates
(``tools/make_release.py``), publish it, and replace ``data/templates.tsv`` by
its ``templates.tsv``.  Publish first: ``make release`` stops unless
``scripts/check_release_assets.py`` finds every archive as pinned.

Where the files are looked for (:func:`root`), first match:

1. ``T1PREP_TEMPLATE_DIR``;
2. for a source checkout of T1Prep, a checkout of CAT-Templates beside it, so
   that a changed template is used without a release;
3. ``templates/<release>`` in the user cache, beside the network weights.

Standard library only (plus requests for the download itself), since the
launcher, the viewers and the bash tools ask here without needing torch.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Dict, List, NamedTuple, Optional, Tuple

from ._download import download_with_progress, folder_lock, user_cache_dir
from ._names import DATA_PATH_T1PREP

__all__ = [
    "ARCHIVES",
    "MANIFEST_FILE",
    "MNI_FOLDER",
    "TEMPLATE_DIR",
    "TEMPLATE_RELEASE",
    "TEMPLATE_URL",
    "ensure",
    "find",
    "folder",
    "listing",
    "prepare_template_files",
    "root",
]

#: The folder of the volumes: templates, priors and label atlases
MNI_FOLDER = "templates_MNI152NLin2009cAsym"

#: The manifest of the CAT-Templates release this T1Prep uses
MANIFEST_FILE: Path = DATA_PATH_T1PREP / "templates.tsv"


class Archive(NamedTuple):
    """One archive of the release."""

    sha256: str
    size: int  #: bytes
    files: Tuple[str, ...]  #: ``<folder>/<file>`` of everything it holds


def read_manifest(path: Path) -> Tuple[str, Dict[str, Archive]]:
    """Release tag and archives (by file name) of a ``templates.tsv``."""
    release = ""
    pins: Dict[str, Tuple[str, int]] = {}
    files: Dict[str, List[str]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        if fields[0] == "release":
            release = fields[1]
        elif fields[0] == "archive":
            pins[fields[3]] = (fields[1], int(fields[2]))
        elif fields[0] == "file":
            files.setdefault(fields[3], []).append(fields[4])
    return release, {
        name: Archive(sha256, size, tuple(files.get(name, ())))
        for name, (sha256, size) in pins.items()
    }


#: Tag of the CAT-Templates release, and its archives by file name
TEMPLATE_RELEASE, ARCHIVES = read_manifest(MANIFEST_FILE)

#: The folder the archives are downloaded from: the release's assets.
#: ``T1PREP_TEMPLATE_URL`` replaces it, e.g. with a mirror or a local
#: ``file://`` folder.
_DEFAULT_TEMPLATE_URL = (
    "https://github.com/ChristianGaser/CAT-Templates/releases/download/"
    f"{TEMPLATE_RELEASE}"
)
TEMPLATE_URL: str = os.environ.get("T1PREP_TEMPLATE_URL", _DEFAULT_TEMPLATE_URL)


def _resolve_template_dir() -> Path:
    """Decide where T1Prep keeps the downloaded files.

    ``T1PREP_TEMPLATE_DIR`` when set, otherwise a folder named after
    :data:`TEMPLATE_RELEASE` in the user cache, so that the files of another
    release never mix with them:
    ``~/Library/Caches/t1prep/templates/<release>`` on macOS,
    ``$XDG_CACHE_HOME/t1prep/templates/<release>`` or
    ``~/.cache/t1prep/templates/<release>`` on Linux,
    ``%LOCALAPPDATA%\\t1prep\\Cache\\templates\\<release>`` on Windows.
    """
    override = os.environ.get("T1PREP_TEMPLATE_DIR")
    if override:
        return Path(override)
    return user_cache_dir() / "templates" / TEMPLATE_RELEASE


#: Directory the archives are unpacked into, one folder per kind of file
TEMPLATE_DIR: Path = _resolve_template_dir()


def _absent(base: Path, names=None) -> List[str]:
    """The files of the archives *names* (default: all) that *base* lacks."""
    return [
        path
        for name in (ARCHIVES if names is None else names)
        for path in ARCHIVES[name].files
        if not (base / path).is_file()
    ]


def _find_checkout() -> Optional[Path]:
    """The checkout of CAT-Templates beside this source checkout, if any.

    It is used as it is, whatever its files hold: that is what makes a changed
    template testable.  One that lacks a file of the manifest is not used, and
    says so, since the files edited there would have no effect.
    """
    if os.environ.get("T1PREP_TEMPLATE_DIR"):
        return None
    repo = Path(__file__).resolve().parents[2]
    beside = repo.parent / "CAT-Templates"
    if not (repo / "scripts" / "T1Prep").is_file() or not (beside / MNI_FOLDER).is_dir():
        return None
    absent = _absent(beside)
    if absent:
        print(
            f"T1Prep: {beside} is not used, it lacks {absent[0]}"
            f"{f' and {len(absent) - 1} more' if len(absent) > 1 else ''} of "
            f"CAT-Templates {TEMPLATE_RELEASE}; using {TEMPLATE_DIR}",
            file=sys.stderr,
        )
        return None
    return beside


#: The CAT-Templates checkout that takes the place of a download, or None
CHECKOUT_DIR: Optional[Path] = _find_checkout()


def root() -> Path:
    """The directory that holds the template and atlas folders."""
    return CHECKOUT_DIR or TEMPLATE_DIR


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _unpack(archive: Path, dest: Path) -> List[str]:
    """Unpack the regular files of *archive* below *dest*; their names."""
    names = []
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            path = PurePosixPath(member.name)
            if not member.isfile() or path.is_absolute() or ".." in path.parts:
                continue
            target = dest / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, open(target, "wb") as out:
                shutil.copyfileobj(source, out)
            names.append(member.name)
    return names


def _fetch(name: str, verbose: bool) -> None:
    """Download the archive *name*, check it and put its files in place."""
    pin = ARCHIVES[name]
    url = f"{TEMPLATE_URL.rstrip('/')}/{name}"
    if verbose:
        print(f"Downloading {name} ({pin.size / 1e6:.0f} MB) from:\n  {url}")
    # a folder in TEMPLATE_DIR, so the checked files are renamed, not copied
    with tempfile.TemporaryDirectory(dir=TEMPLATE_DIR, prefix=".download.") as tmp:
        part = Path(tmp) / name
        try:
            download_with_progress(url, part)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to download {name} from {url}: {exc}\n"
                "Check your internet connection, run t1prep-download-models where "
                "there is one, or set T1PREP_TEMPLATE_URL to another folder that "
                f"holds the archives of CAT-Templates {TEMPLATE_RELEASE}."
            ) from exc
        digest = _sha256(part)
        if digest != pin.sha256:
            raise RuntimeError(
                f"The download of {name} from {url} is not the archive of "
                f"CAT-Templates {TEMPLATE_RELEASE} (SHA-256 {digest}, expected "
                f"{pin.sha256}); it was discarded."
            )
        unpacked = Path(tmp) / "files"
        for path in _unpack(part, unpacked):
            target = TEMPLATE_DIR / path
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(unpacked / path, target)
    absent = _absent(TEMPLATE_DIR, [name])
    if absent:
        raise RuntimeError(f"{name} does not hold {absent[0]}, which {MANIFEST_FILE} lists")


def _ensure_archives(names, verbose: bool = True, force: bool = False) -> None:
    """Make sure the files of the archives *names* are there, downloading them."""
    if CHECKOUT_DIR is not None:
        return
    for name in names:
        if not force and not _absent(TEMPLATE_DIR, [name]):
            continue
        TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
        with folder_lock(TEMPLATE_DIR):
            # a run that held the lock may have fetched it
            if force or _absent(TEMPLATE_DIR, [name]):
                _fetch(name, verbose)


def _archives_of(folder_name: str) -> List[str]:
    """The archives with files in the folder *folder_name*."""
    prefix = f"{folder_name}/"
    names = [n for n, a in ARCHIVES.items() if any(f.startswith(prefix) for f in a.files)]
    if not names:
        known = sorted({f.split("/")[0] for a in ARCHIVES.values() for f in a.files})
        raise KeyError(f"no folder {folder_name}; there are: {', '.join(known)}")
    return names


def folder(name: str, verbose: bool = True) -> Path:
    """Path of a template or atlas folder, downloading what is missing of it.

    Args:
        name: For example ``templates_surfaces_32k`` or :data:`MNI_FOLDER`.
        verbose: Print what is downloaded.

    Raises:
        KeyError: CAT-Templates has no such folder.
        RuntimeError: The download failed or brought another file.
    """
    _ensure_archives(_archives_of(name), verbose)
    return root() / name


def listing(folder_name: str) -> List[str]:
    """Names of the files in a folder, those not downloaded yet included.

    Nothing is downloaded: a menu can offer an atlas before it is there.
    Pass the path of the chosen file to :func:`ensure`.
    """
    prefix = f"{folder_name}/"
    names = {f[len(prefix):] for a in ARCHIVES.values() for f in a.files
             if f.startswith(prefix)}
    here = root() / folder_name
    if here.is_dir():  # also what a user or a checkout added
        names.update(p.name for p in here.iterdir() if not p.name.startswith("."))
    return sorted(names)


def ensure(path, verbose: bool = True) -> Path:
    """*path*, downloaded first if it is a missing file of the release.

    Any other path is returned as it is.
    """
    path = Path(path)
    if not path.exists():
        for name, archive in ARCHIVES.items():
            if any(TEMPLATE_DIR / f == path for f in archive.files):
                _ensure_archives([name], verbose)
    return path


def find(folder_name: str, filename: str, verbose: bool = True) -> Path:
    """Path of the file *filename* in a folder, downloading it if missing.

    An exact match goes first, then one that differs in upper and lower case
    only (``ibsr.csv`` for ``IBSR.csv``).

    Raises:
        FileNotFoundError: No such file.
        RuntimeError: The download failed or brought another file.
    """
    names = listing(folder_name)
    if filename not in names:
        lower = filename.lower()
        filename = next((n for n in names if n.lower() == lower), filename)
        if filename not in names:
            raise FileNotFoundError(
                f"Template file '{filename}' not found in {root() / folder_name}"
            )
    return ensure(root() / folder_name / filename, verbose)


def prepare_template_files(*folders: str, verbose: bool = True, force: bool = False) -> None:
    """Make sure the files of *folders* (default: all) are there.

    Nothing is downloaded where a CAT-Templates checkout is used.

    Args:
        *folders: Names as :func:`folder` takes them.
        verbose: Print what is downloaded.
        force: Download again even what is already there.
    """
    names = [n for f in folders for n in _archives_of(f)] if folders else list(ARCHIVES)
    _ensure_archives(names, verbose, force)


def main(argv=None) -> None:
    """``python -m t1prep.templates``: what the bash tools ask for a folder.

    Only the path goes to stdout; the progress of a download goes to stderr.
    """
    from .cli_help import ArgumentParser

    parser = ArgumentParser(
        prog="python -m t1prep.templates",
        description="Download the templates and atlases of T1Prep, or locate them.",
    )
    parser.add_argument("--all", action="store_true",
                        help="Download every template and atlas that is missing.")
    parser.add_argument("--folder", metavar="NAME",
                        help="Print the path of one folder, e.g. templates_surfaces_32k, "
                             "after downloading what is missing of it.")
    argv = sys.argv[1:] if argv is None else argv
    parser.exit_without_arguments(argv)
    args = parser.parse_args(argv)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            if args.all:
                prepare_template_files()
            path = folder(args.folder) if args.folder else root()
    except (KeyError, RuntimeError, OSError) as exc:
        sys.exit(f"ERROR: {exc.args[0] if isinstance(exc, KeyError) else exc}")
    print(path)


if __name__ == "__main__":
    main()

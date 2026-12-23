#!/usr/bin/env python3
"""Check that every file an installed T1Prep downloads is on GitHub as pinned.

The wheel leaves out what is too large for PyPI, and an installed T1Prep
downloads it at first use (or with t1prep-download-models) from GitHub
releases of their own:

  - the templates and atlases: the archives of the CAT-Templates release that
    src/t1prep/data/templates.tsv pins, each checked against its SHA-256;
  - the network weights: MODEL_ZIP_URL, from the release MODEL_RELEASE
    (src/t1prep/nn/models.py).

T1Prep 0.9.7 reached PyPI while its templates release did not exist, so every
pip-installed run failed and so did `docker build`.  This check runs before
`make release` bumps, commits or tags, and before "Publish to PyPI" builds.

It reads the pins of this checkout and fetches every URL the way the runtime
does (requests, redirects followed).  It passes when every URL answers HTTP 200
and the SHA-256 of every template archive is the pinned one; the model archive (~200 MB) is
asked for its status only.  T1PREP_TEMPLATE_URL and T1PREP_MODEL_ZIP_URL are
ignored: what counts is what a fresh install downloads.  Nothing is written to
disk.  It needs numpy and requests, like T1Prep itself.

Called without arguments it checks, like t1prep-download-models, whose
downloads it checks.  Exit status: 0 when every file is there, 1 otherwise.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import List, NamedTuple, Optional, Sequence

# The pins of this checkout, never those of an installed T1Prep
_SRC = Path(__file__).resolve().parents[1] / "src"
if not sys.path or sys.path[0] != str(_SRC):
    sys.path.insert(0, str(_SRC))

from t1prep.cli_help import ArgumentParser  # noqa: E402

__all__ = ["Problem", "ReleaseFile", "main", "problem", "release_files"]


class ReleaseFile(NamedTuple):
    """A file an installed T1Prep downloads."""

    release: str  #: the tag of the GitHub release that holds it
    pin: str  #: where that tag is set
    url: str
    sha256: Optional[str]  #: None: only the HTTP status is checked


class Problem(NamedTuple):
    """Why a :class:`ReleaseFile` cannot be downloaded as pinned."""

    kind: str  #: "status", "checksum" or "network"
    detail: str


#: What to do about each kind of problem
_ADVICE = {
    "status": (
        "Publish the release with these files as its assets (the assets of a "
        "draft release are not public), or correct the pin."
    ),
    "checksum": (
        "The release holds other files than the pinned ones: "
        "src/t1prep/data/templates.tsv has to be the templates.tsv that was "
        "built together with the uploaded archives (tools/make_release.py in "
        "CAT-Templates).  Copy it from there, or pin a new release."
    ),
    "network": "These could not be checked: look at the network and try again.",
}


def release_files() -> List[ReleaseFile]:
    """Every file a fresh install downloads, with the SHA-256 it is pinned to.

    Taken from the modules that download them, so the URLs are the ones the
    runtime builds, from their defaults rather than the environment's
    overrides.

    Raises:
        ImportError: numpy is missing (``t1prep.nn`` needs it), or ``t1prep``
            does not come from this checkout.
    """
    from t1prep import templates
    from t1prep.nn import models

    for module in (templates, models):
        if _SRC.resolve() not in Path(module.__file__).resolve().parents:
            raise ImportError(
                f"{module.__name__} comes from {module.__file__}, not from {_SRC}"
            )

    base = templates._DEFAULT_TEMPLATE_URL.rstrip("/")  # as templates._fetch joins
    files = [
        ReleaseFile(
            templates.TEMPLATE_RELEASE,
            "src/t1prep/data/templates.tsv",
            f"{base}/{name}",
            archive.sha256,
        )
        for name, archive in templates.ARCHIVES.items()
    ]
    files.append(
        ReleaseFile(
            models.MODEL_RELEASE,
            "MODEL_RELEASE in src/t1prep/nn/models.py",
            models._DEFAULT_MODEL_ZIP_URL,
            None,
        )
    )
    return files


def problem(url: str, sha256: Optional[str] = None) -> Optional[Problem]:
    """What keeps an installed T1Prep from downloading *url*, or None.

    Args:
        url: Fetched as the runtime fetches it, redirects followed.
        sha256: The pinned checksum of the file; None asks for the HTTP status
            only and stops before the body.
    """
    import requests

    from t1prep._download import DOWNLOAD_TIMEOUT, requests_verify

    digest = hashlib.sha256()
    try:
        with requests.get(
            url, stream=True, timeout=DOWNLOAD_TIMEOUT, verify=requests_verify()
        ) as response:
            if response.status_code != 200:
                return Problem(
                    "status",
                    f"HTTP {response.status_code} {response.reason or ''}".rstrip(),
                )
            if sha256 is None:
                return None
            for chunk in response.iter_content(chunk_size=1 << 20):
                digest.update(chunk)
    except requests.RequestException as exc:
        return Problem("network", f"no answer ({exc})")
    if digest.hexdigest() != sha256:
        return Problem(
            "checksum", f"SHA-256 {digest.hexdigest()} instead of the pinned {sha256}"
        )
    return None


def _report(failed: Sequence[tuple], total: int) -> None:
    """Tell on stderr which files are missing and what to do about them."""
    err = sys.stderr
    print(
        f"\nNot ready to release: {len(failed)} of {total} files an installed "
        "T1Prep downloads cannot be fetched as pinned.",
        file=err,
    )
    for release in dict.fromkeys(f.release for f, _ in failed):
        mine = [(f, p) for f, p in failed if f.release == release]
        print(f"  GitHub release {release} ({mine[0][0].pin}):", file=err)
        for f, p in mine:
            print(f"    {f.url.rsplit('/', 1)[-1]}: {p.detail}", file=err)
    for kind in dict.fromkeys(p.kind for _, p in failed):
        print(_ADVICE[kind], file=err)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Check every file of :func:`release_files`; 0 when all are there."""
    parser = ArgumentParser(
        prog="check_release_assets.py",
        description=__doc__,
    )
    parser.parse_args(argv)

    try:
        files = release_files()
        import requests  # noqa: F401 - the check needs it, say so up front
    except ImportError as exc:
        print(
            f"{parser.prog}: cannot check without T1Prep's requirements ({exc}).\n"
            "Run it with a Python that has numpy and requests, e.g. "
            "make release VERSION=x.y.z PYTHON=/path/to/python",
            file=sys.stderr,
        )
        return 1

    print("The files an installed T1Prep downloads:")
    failed = []
    for f in files:
        print(f"  {f.url} ... ", end="", flush=True)
        found = problem(f.url, f.sha256)
        if found is None:
            print("ok, SHA-256 as pinned" if f.sha256 else "ok", flush=True)
        else:
            print(found.detail, flush=True)
            failed.append((f, found))
    if failed:
        _report(failed, len(files))
        return 1
    print(f"All {len(files)} files are there.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Files T1Prep fetches after installation: the cache folder, a lock, a download.

Shared by the network weights (:mod:`t1prep.nn.models`) and the shooting
templates (:mod:`t1prep.templates`), which are both too large for the PyPI
wheel.  Standard library only, plus requests for HTTPS.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlretrieve

__all__ = [
    "DOWNLOAD_TIMEOUT",
    "download_with_progress",
    "folder_lock",
    "requests_verify",
    "user_cache_dir",
    "write_atomically",
]

#: Seconds requests waits for a connection or for the next bytes of a download.
DOWNLOAD_TIMEOUT = 60


def user_cache_dir() -> Path:
    """Platform-appropriate user cache base for T1Prep."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        return (
            (Path(base) if base else Path.home() / "AppData" / "Local")
            / "t1prep"
            / "Cache"
        )
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "t1prep"
    xdg = os.environ.get("XDG_CACHE_HOME")
    return Path(xdg) / "t1prep" if xdg else Path.home() / ".cache" / "t1prep"


def write_atomically(dest: Path, source) -> None:
    """Copy the file object *source* to *dest* through a temporary file beside it."""
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as out:
            if hasattr(os, "fchmod"):
                os.fchmod(out.fileno(), 0o644)
            shutil.copyfileobj(source, out)
        os.replace(tmp, dest)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


@contextmanager
def folder_lock(folder: Path):
    """Hold *folder*'s lock while its files are made.

    ``T1Prep --multi`` starts several runs at once; on a fresh install each
    would otherwise download the same files.  A no-op where ``fcntl`` is
    missing (Windows).
    """
    try:
        import fcntl
    except ImportError:
        yield
        return
    with open(Path(folder) / ".t1prep_prepare.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def requests_verify():
    """requests' ``verify`` argument: the environment's CA bundle, else certifi's.

    requests itself reads ``REQUESTS_CA_BUNDLE`` and ``CURL_CA_BUNDLE``, not
    ``SSL_CERT_FILE``, where OpenSSL users point theirs.
    """
    return (
        os.environ.get("REQUESTS_CA_BUNDLE")
        or os.environ.get("CURL_CA_BUNDLE")
        or os.environ.get("SSL_CERT_FILE")
        or True
    )


def download_with_progress(url: str, dest: Path) -> None:
    """Download *url* to *dest*, printing a simple progress indicator.

    Uses requests, which verifies against certifi's CA bundle: python.org's
    macOS Python ships an OpenSSL without one until its "Install
    Certificates.command" has run, so urllib fails there with
    CERTIFICATE_VERIFY_FAILED.
    """
    import requests

    def _report(downloaded: int, total_size: int) -> None:
        if total_size <= 0:
            print(
                f"\r  Downloaded {downloaded // 1_048_576} MB ...",
                end="",
                flush=True,
            )
        else:
            pct = min(100, int(100 * downloaded / total_size))
            bar = "#" * (pct // 2) + "-" * (50 - pct // 2)
            mb_done = downloaded // 1_048_576
            mb_total = total_size // 1_048_576
            print(
                f"\r  [{bar}] {pct:3d}% ({mb_done}/{mb_total} MB)", end="", flush=True
            )

    if urlsplit(url).scheme.lower() not in ("http", "https"):
        urlretrieve(
            url,
            dest,
            reporthook=lambda blocks, block_size, total: _report(
                blocks * block_size, total
            ),
        )
        print()
        return

    with requests.get(
        url, stream=True, timeout=DOWNLOAD_TIMEOUT, verify=requests_verify()
    ) as response:
        response.raise_for_status()
        total_size = int(response.headers.get("Content-Length", 0))
        downloaded = 0
        with open(dest, "wb") as out:
            for chunk in response.iter_content(chunk_size=1_048_576):
                out.write(chunk)
                downloaded += len(chunk)
                _report(downloaded, total_size)
    print()  # newline after progress bar

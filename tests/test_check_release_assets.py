"""The release preflight: the files an installed T1Prep downloads are on GitHub.

``scripts/check_release_assets.py`` runs before ``make release`` bumps, commits
or tags.  T1Prep 0.9.7 reached PyPI while ``templates-2026.12``, the release
its templates come from, did not exist: every pip-installed run failed in
``prepare_template_files``, and so did ``docker build``.

The files here are served from 127.0.0.1, so no test needs the network.
"""

import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from unittest import mock

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / "scripts" / "check_release_assets.py"
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from t1prep import templates  # noqa: E402
from t1prep.nn import models  # noqa: E402

_GITHUB = "https://github.com/ChristianGaser/"
_TEMPLATES = f"{_GITHUB}CAT-Templates/releases/download/"
_MODELS = f"{_GITHUB}T1Prep/releases/download/"


def _load_script():
    spec = importlib.util.spec_from_file_location("check_release_assets", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = _load_script()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _Server:
    """Serves *routes* on 127.0.0.1; any other path is a 404.

    A route is the body of a 200, ``("redirect", path)``, ``("status", code)``
    or ``("large", n_bytes)``, a body written in 1 MB pieces whose completion
    is recorded in :attr:`completed`.
    """

    def __init__(self, routes):
        self.routes = routes
        self.requests = []
        self.completed = {}
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.httpd.daemon_threads = True
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def _handler(server):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                server.requests.append(self.path)
                route = server.routes.get(self.path)
                if route is None:
                    self.send_error(404)
                    return
                kind = route[0] if isinstance(route, tuple) else "body"
                if kind == "redirect":
                    self.send_response(302)
                    self.send_header("Location", server.base + route[1])
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if kind == "status":
                    self.send_response(route[1])
                    self.send_header("Content-Length", "1")
                    self.end_headers()
                    self.wfile.write(b"x")
                    return
                size = route[1] if kind == "large" else len(route)
                self.send_response(200)
                self.send_header("Content-Length", str(size))
                self.end_headers()
                try:
                    if kind == "large":
                        piece = b"\0" * (1 << 20)
                        for _ in range(size >> 20):
                            self.wfile.write(piece)
                    else:
                        self.wfile.write(route)
                    self.wfile.flush()
                    server.completed[self.path] = True
                except OSError:  # EPIPE, ECONNRESET; EPROTOTYPE on macOS
                    server.completed[self.path] = False

            def log_message(self, *args):
                pass

        return Handler


class _WithAServer(unittest.TestCase):
    routes = {}

    def setUp(self):
        self.server = _Server(dict(self.routes))
        self.addCleanup(self.server.close)
        # requests asks a proxy for 127.0.0.1 too, unless told otherwise
        patcher = mock.patch.dict(
            os.environ,
            {"NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"},
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def url(self, path):
        return self.server.base + path


class TestProblem(_WithAServer):
    routes = {
        "/rel/a.nii.gz": b"template a",
        "/rel/b.nii.gz": ("redirect", "/cdn/b.nii.gz"),
        "/cdn/b.nii.gz": b"template b",
        "/rel/gone.nii.gz": ("redirect", "/cdn/gone.nii.gz"),
        "/rel/partial.zip": ("status", 206),
        "/rel/models.zip": ("large", 32 << 20),
    }

    def test_a_file_as_pinned_passes(self):
        self.assertIsNone(
            check.problem(self.url("/rel/a.nii.gz"), _sha256(b"template a"))
        )

    def test_redirects_are_followed(self):
        # GitHub answers a release download with a redirect to its CDN
        self.assertIsNone(
            check.problem(self.url("/rel/b.nii.gz"), _sha256(b"template b"))
        )
        self.assertEqual(self.server.requests, ["/rel/b.nii.gz", "/cdn/b.nii.gz"])

    def test_a_missing_file_fails_with_its_status(self):
        found = check.problem(self.url("/templates-1999.01/a.nii.gz"), _sha256(b"x"))
        self.assertEqual(found.kind, "status")
        self.assertIn("HTTP 404", found.detail)

    def test_a_redirect_to_nothing_fails(self):
        found = check.problem(self.url("/rel/gone.nii.gz"))
        self.assertEqual(found.kind, "status")
        self.assertIn("HTTP 404", found.detail)

    def test_only_200_passes(self):
        found = check.problem(self.url("/rel/partial.zip"))
        self.assertEqual(found.kind, "status")
        self.assertIn("HTTP 206", found.detail)

    def test_another_file_fails_its_checksum(self):
        pinned = _sha256(b"the template of the source tree")
        found = check.problem(self.url("/rel/a.nii.gz"), pinned)
        self.assertEqual(found.kind, "checksum")
        self.assertIn(_sha256(b"template a"), found.detail)
        self.assertIn(pinned, found.detail)

    def test_no_answer_is_a_problem(self):
        # a port nobody listens on: the check could not be made, so it fails
        with socket_closed() as port:
            found = check.problem(f"http://127.0.0.1:{port}/rel/a.nii.gz")
        self.assertEqual(found.kind, "network")

    def test_the_archive_is_asked_for_its_status_only(self):
        # the model archive takes ~200 MB: its body is never read
        self.assertIsNone(check.problem(self.url("/rel/models.zip")))
        for _ in range(100):
            if "/rel/models.zip" in self.server.completed:
                break
            threading.Event().wait(0.05)
        self.assertIs(self.server.completed.get("/rel/models.zip"), False)


class socket_closed:
    """A port on 127.0.0.1 that refuses connections."""

    def __enter__(self):
        import socket

        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.port = sock.getsockname()[1]
        sock.close()
        return self.port

    def __exit__(self, *exc):
        return False


class TestReleaseFiles(unittest.TestCase):
    def test_every_template_archive_and_the_model_archive(self):
        files = check.release_files()
        self.assertEqual(len(files), len(templates.ARCHIVES) + 1)
        for f, (name, pin) in zip(files, templates.ARCHIVES.items()):
            self.assertEqual(f.release, templates.TEMPLATE_RELEASE)
            self.assertEqual(f.url, f"{_TEMPLATES}{templates.TEMPLATE_RELEASE}/{name}")
            self.assertEqual(f.sha256, pin.sha256)
        archive = files[-1]
        self.assertEqual(archive.release, models.MODEL_RELEASE)
        self.assertEqual(
            archive.url, f"{_MODELS}{models.MODEL_RELEASE}/T1Prep_Models.zip"
        )
        self.assertIsNone(archive.sha256)

    def test_what_a_fresh_install_downloads_not_the_overrides(self):
        with (
            mock.patch.object(templates, "TEMPLATE_URL", "file:///mirror"),
            mock.patch.object(models, "MODEL_ZIP_URL", "file:///mirror/m.zip"),
        ):
            files = check.release_files()
        for f in files:
            self.assertTrue(f.url.startswith(_GITHUB), f.url)


class TestMain(_WithAServer):
    routes = {
        "/templates-2026.12/T_0.nii.gz": b"level 0",
        "/templates-2026.12/T_1.nii.gz": b"level 1",
        "/v0.2.0-beta/T1Prep_Models.zip": b"zip",
    }

    def files(self, release="templates-2026.12", pin_1=b"level 1"):
        pin = "src/t1prep/data/templates.tsv"
        return [
            check.ReleaseFile(
                release, pin, self.url(f"/{release}/T_0.nii.gz"), _sha256(b"level 0")
            ),
            check.ReleaseFile(
                release, pin, self.url(f"/{release}/T_1.nii.gz"), _sha256(pin_1)
            ),
            check.ReleaseFile(
                "v0.2.0-beta",
                "MODEL_RELEASE in src/t1prep/nn/models.py",
                self.url("/v0.2.0-beta/T1Prep_Models.zip"),
                None,
            ),
        ]

    def run_main(self, files):
        out, err = StringIO(), StringIO()
        with (
            mock.patch.object(check, "release_files", return_value=files),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            status = check.main([])
        return status, out.getvalue(), err.getvalue()

    def test_every_file_there_passes(self):
        status, out, err = self.run_main(self.files())
        self.assertEqual(status, 0, err)
        self.assertIn("All 3 files are there.", out)
        self.assertEqual(err, "")

    def test_a_missing_release_names_it_and_what_to_do(self):
        status, out, err = self.run_main(self.files(release="templates-1999.01"))
        self.assertEqual(status, 1)
        self.assertIn("2 of 3 files", err)
        self.assertIn(
            "GitHub release templates-1999.01 "
            "(src/t1prep/data/templates.tsv)",
            err,
        )
        self.assertIn("T_0.nii.gz: HTTP 404", err)
        self.assertIn("draft release", err)
        self.assertNotIn("v0.2.0-beta", err)

    def test_a_wrong_pin_says_so(self):
        status, out, err = self.run_main(self.files(pin_1=b"another level 1"))
        self.assertEqual(status, 1)
        self.assertIn("1 of 3 files", err)
        self.assertIn("T_1.nii.gz: SHA-256", err)
        self.assertIn("pin a new release", err)

    def test_without_the_requirements_it_stops(self):
        err = StringIO()
        with (
            mock.patch.object(
                check,
                "release_files",
                side_effect=ImportError("No module named 'numpy'"),
            ),
            redirect_stderr(err),
        ):
            self.assertEqual(check.main([]), 1)
        self.assertIn("numpy", err.getvalue())
        self.assertIn("PYTHON=", err.getvalue())


class TestCommandLine(unittest.TestCase):
    def run_script(self, *args):
        return subprocess.run(
            [sys.executable, str(_SCRIPT), *args],
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_help(self):
        result = self.run_script("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("templates.tsv", result.stdout)
        self.assertIn("--version", result.stdout)

    def test_version(self):
        result = self.run_script("--version")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(
            result.stdout.startswith("check_release_assets.py "), result.stdout
        )

    def test_an_unknown_option_points_at_help(self):
        result = self.run_script("--nonsense")
        self.assertEqual(result.returncode, 2)
        self.assertIn("--help", result.stderr)


@unittest.skipUnless(
    shutil.which("make")
    and shutil.which("git")
    and shutil.which("perl")
    and os.name == "posix",
    "make release needs make, git and perl",
)
class TestMakeRelease(_WithAServer):
    """``make release`` in a scratch repository whose pins point at the test server."""

    def setUp(self):
        super().setUp()
        self.fake = {name: f"archive {name}".encode() for name in templates.ARCHIVES}
        for name, data in self.fake.items():
            self.server.routes[f"/{templates.TEMPLATE_RELEASE}/{name}"] = data
        self.server.routes[f"/{models.MODEL_RELEASE}/T1Prep_Models.zip"] = b"zip"

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name) / "T1Prep"
        shutil.copytree(
            _SRC / "t1prep",
            self.repo / "src" / "t1prep",
            ignore=shutil.ignore_patterns("data", "__pycache__"),
        )
        (self.repo / "scripts").mkdir()
        shutil.copy2(_SCRIPT, self.repo / "scripts")
        shutil.copy2(_ROOT / "Makefile", self.repo)

        # the downloads come from the test server, and the pins are its files'
        self.edit(models.__file__, _MODELS, self.server.base + "/")
        self.edit(templates.__file__, _TEMPLATES, self.server.base + "/")
        (self.repo / "src" / "t1prep" / "data").mkdir()
        for path in (templates.MANIFEST_FILE, templates.MANIFEST_FILE.with_name("__init__.py")):
            shutil.copy2(path, self.repo / "src" / "t1prep" / "data")
        for name, data in self.fake.items():
            self.edit(
                templates.MANIFEST_FILE, templates.ARCHIVES[name].sha256, _sha256(data)
            )

        self.env = dict(
            os.environ,
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_CONFIG_NOSYSTEM="1",
            GIT_AUTHOR_NAME="test",
            GIT_AUTHOR_EMAIL="test@example.com",
            GIT_COMMITTER_NAME="test",
            GIT_COMMITTER_EMAIL="test@example.com",
        )
        for variable in ("MAKEFLAGS", "MAKELEVEL", "MFLAGS"):
            self.env.pop(variable, None)
        self.git("init", "-q", "-b", "main")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "base")

    def edit(self, module_file, old, new):
        path = self.repo / "src" / Path(module_file).resolve().relative_to(_SRC)
        text = path.read_text()
        self.assertEqual(text.count(old), 1, f"{old!r} in {path.name}")
        path.write_text(text.replace(old, new))

    def git(self, *args):
        return subprocess.run(
            ["git", *args],
            cwd=self.repo,
            env=self.env,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def make_release(self):
        return subprocess.run(
            ["make", "release", "VERSION=99.0.0", f"PYTHON={sys.executable}"],
            cwd=self.repo,
            env=self.env,
            capture_output=True,
            text=True,
            timeout=120,
        )

    def version(self):
        init = (self.repo / "src" / "t1prep" / "__init__.py").read_text()
        return next(
            line for line in init.splitlines() if line.startswith("__version__")
        )

    def test_a_missing_template_release_stops_before_the_bump(self):
        self.edit(
            templates.MANIFEST_FILE,
            f"release\t{templates.TEMPLATE_RELEASE}\n",
            "release\t1999.01\n",
        )
        self.git("commit", "-q", "-am", "pin a release that does not exist")
        head, version = self.git("rev-parse", "HEAD"), self.version()

        result = self.make_release()

        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("GitHub release 1999.01", result.stderr)
        self.assertIn("Nothing was bumped, committed or tagged.", result.stderr)
        self.assertEqual(self.git("rev-parse", "HEAD"), head)
        self.assertEqual(self.git("tag"), "")
        self.assertEqual(self.git("status", "--porcelain", "--untracked-files=no"), "")
        self.assertEqual(self.version(), version)

    def test_a_release_whose_files_are_there_is_tagged(self):
        result = self.make_release()

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        n_files = len(templates.ARCHIVES) + 1
        self.assertIn(f"All {n_files} files are there.", result.stdout)
        self.assertEqual(self.git("tag"), "v99.0.0")
        self.assertEqual(self.version(), '__version__ = "99.0.0"')


if __name__ == "__main__":
    unittest.main()

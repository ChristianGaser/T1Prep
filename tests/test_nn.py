"""Tests for :mod:`t1prep.nn`, T1Prep's network framework.

The weights format, the registries and the backend selection are tested on
synthetic data.  The central promise -- the torch backend reproduces
deepmriprep's TorchScript archives bit for bit -- is tested against the
archives themselves, on small inputs, wherever the archives are on disk (a
source checkout has them in ``src/t1prep/data/models``) and torch can still
run them (``torch.jit`` is gone since torch 2.16; the conversion itself does
not need it).  The tinygrad and onnx backends are compared with torch where
their frameworks are installed.
"""

import os
import pickle
import stat
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch  # noqa: E402

from t1prep import nn  # noqa: E402
from t1prep.nn import architectures, backends, convert, models  # noqa: E402
from t1prep.nn.weights import load_safetensors, save_safetensors  # noqa: E402

_ARCHIVES = [
    d
    for d in (_SRC / "t1prep" / "data" / "models", models._DEEPMRIPREP_MODELS)
    if d is not None and (d / "segmentation_patch_0_model.pt").is_file()
]
ARCHIVE_DIR = _ARCHIVES[0] if _ARCHIVES else None

#: torch < 2.16 can still run a TorchScript archive, the reference here.
HAVE_JIT = hasattr(torch.jit, "load")

try:
    import tinygrad  # noqa: F401

    HAVE_TINYGRAD = True
except ImportError:
    HAVE_TINYGRAD = False

try:
    import onnx  # noqa: F401
    import onnxruntime  # noqa: F401

    HAVE_ONNX = True
except ImportError:
    HAVE_ONNX = False


def _tmpdir(case):
    tmp = tempfile.TemporaryDirectory()
    case.addCleanup(tmp.cleanup)
    return Path(tmp.name)


class TestWeights(unittest.TestCase):
    def test_round_trip_keeps_values_dtypes_and_metadata(self):
        rng = np.random.default_rng(0)
        tensors = {
            "a.weight": rng.standard_normal((4, 2, 3, 3, 3)).astype(np.float32),
            "b": np.arange(5, dtype=np.int64),
            "c": np.array(True),
            "d": rng.standard_normal(3).astype(np.float16),
        }
        path = _tmpdir(self) / "w.safetensors"
        save_safetensors(path, tensors, {"arch": "unet3d", "n": 3})
        back, meta = load_safetensors(path)
        self.assertEqual(meta, {"arch": "unet3d", "n": "3"})
        self.assertEqual(set(back), set(tensors))
        for name, array in tensors.items():
            self.assertEqual(back[name].dtype, array.dtype)
            np.testing.assert_array_equal(back[name], array)

    def test_file_follows_the_format(self):
        path = _tmpdir(self) / "w.safetensors"
        save_safetensors(path, {"x": np.ones((2, 3), np.float32)})
        raw = path.read_bytes()
        size = int.from_bytes(raw[:8], "little")
        self.assertEqual(size % 8, 0)  # data 8-byte aligned
        self.assertEqual(raw[8:9], b"{")
        self.assertEqual(len(raw), 8 + size + 2 * 3 * 4)

    def test_file_is_readable_by_others(self):
        # mkstemp creates 0600; a Docker image converts as root, runs as a user
        old = os.umask(0o022)
        try:
            path = _tmpdir(self) / "w.safetensors"
            save_safetensors(path, {"x": np.zeros(1, np.float32)})
        finally:
            os.umask(old)
        self.assertTrue(path.stat().st_mode & stat.S_IROTH)

    def test_a_truncated_file_is_refused(self):
        path = _tmpdir(self) / "w.safetensors"
        save_safetensors(path, {"x": np.zeros(16, np.float32)})
        path.write_bytes(path.read_bytes()[:-4])
        with self.assertRaises(ValueError):
            load_safetensors(path)


class TestArchitectures(unittest.TestCase):
    def test_both_families_are_registered(self):
        self.assertEqual(
            set(architectures.architecture_names()), {"unet3d", "linknet3d"}
        )

    def test_the_weights_identify_their_architecture(self):
        coarse = {"0.inp.double_conv.0.weight": 0, "1.factor": 0}
        unet = architectures.get_architecture(None, coarse)
        self.assertEqual(unet.name, "unet3d")
        self.assertEqual(
            set(unet.canonical(coarse)), {"unet.inp.double_conv.0.weight", "act.factor"}
        )
        self.assertEqual(
            architectures.get_architecture(None, {"init.0.weight": 0}).name, "linknet3d"
        )

    def test_unknown_weights_and_names_are_refused(self):
        with self.assertRaises(ValueError):
            architectures.get_architecture(None, {"fc.weight": 0})
        with self.assertRaises(ValueError):
            architectures.get_architecture("resnet")


class TestBackendSelection(unittest.TestCase):
    def test_torch_is_the_default(self):
        with mock.patch.dict(os.environ, {nn.BACKEND_ENV: ""}):
            self.assertEqual(nn.backend_name(), "torch")
        self.assertEqual(nn.backend_names()[0], "torch")

    def test_the_environment_selects(self):
        with mock.patch.dict(os.environ, {nn.BACKEND_ENV: " TinyGrad "}):
            self.assertEqual(nn.backend_name(), "tinygrad")
        with (
            mock.patch.dict(os.environ, {nn.BACKEND_ENV: "jax"}),
            self.assertRaises(ValueError),
        ):
            nn.backend_name()

    def test_every_backend_implements_the_operation_table(self):
        self.assertIsInstance(nn.get_backend("torch"), nn.Backend)
        with self.assertRaises(TypeError):
            type("Partial", (nn.Backend,), {"name": "partial"})()

    @unittest.skipIf(HAVE_TINYGRAD, "tinygrad is installed")
    def test_a_missing_framework_says_how_to_install_it(self):
        with self.assertRaisesRegex(RuntimeError, "pip install"):
            backends.get_backend("tinygrad")


@unittest.skipIf(ARCHIVE_DIR is None, "deepmriprep's TorchScript archives not on disk")
class TestAgainstTheArchives(unittest.TestCase):
    """Each network as a file reproduces its TorchScript archive."""

    #: (network, input shape): the depth-4 UNet needs multiples of 16, the
    #: LinkNet multiples of 32
    CASES = (
        ("segmentation_patch_0_model", (1, 2, 32, 32, 32)),
        ("segmentation_model", (1, 1, 32, 48, 32)),
        ("brain_extraction_bbox_model", (1, 1, 64, 64, 64)),
    )

    def setUp(self):
        self.dir = _tmpdir(self)

    def _convert(self, name):
        path = self.dir / f"{name}.safetensors"
        convert.convert_model(ARCHIVE_DIR / f"{name}.pt", path)
        return path

    @staticmethod
    def _script(name):
        return torch.jit.load(str(ARCHIVE_DIR / f"{name}.pt"), map_location="cpu")

    def _input(self, shape):
        return torch.from_numpy(
            np.random.default_rng(1).random(shape, dtype=np.float32)
        )

    @unittest.skipUnless(HAVE_JIT, "this torch cannot run TorchScript archives")
    def test_every_archive_reads_like_torch_jit(self):
        for archive in sorted(ARCHIVE_DIR.glob("*.pt")):
            expected = self._script(archive.stem).state_dict()
            got = convert.read_torchscript(archive)
            self.assertEqual(list(got), list(expected), archive.name)
            for key, value in expected.items():
                self.assertEqual(got[key].dtype, value.numpy().dtype)
                np.testing.assert_array_equal(got[key], value.numpy())

    @unittest.skipUnless(HAVE_JIT, "this torch cannot run TorchScript archives")
    def test_torch_backend_is_bit_identical(self):
        for name, shape in self.CASES:
            archive, path = self._script(name).eval(), self._convert(name)
            x = self._input(shape)
            with torch.no_grad():
                expected = archive(x)
            got = nn.Network(path, "torch", "cpu")(x)
            self.assertTrue(torch.equal(got, expected), name)

    def test_numpy_in_gives_numpy_out(self):
        path = self._convert("segmentation_patch_0_model")
        x = self._input((1, 2, 32, 32, 32))
        net = nn.Network(path, "torch", "cpu")
        out = net(x.numpy())
        self.assertIsInstance(out, np.ndarray)
        np.testing.assert_array_equal(out, net(x).numpy())

    def test_a_state_dict_converts_like_the_archive(self):
        path = self._convert("segmentation_model")
        state = convert.read_torchscript(ARCHIVE_DIR / "segmentation_model.pt")
        pth = self.dir / "trained.pth"
        torch.save({k: torch.from_numpy(v) for k, v in state.items()}, pth)
        convert.convert_model(pth, self.dir / "trained.safetensors")
        a, meta_a = load_safetensors(path)
        b, meta_b = load_safetensors(self.dir / "trained.safetensors")
        self.assertEqual(meta_a["arch"], meta_b["arch"])
        self.assertEqual(set(a), set(b))
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])

    @unittest.skipUnless(HAVE_TINYGRAD, "tinygrad not installed")
    def test_tinygrad_backend_agrees_with_torch(self):
        for name, shape in self.CASES:
            path = self._convert(name)
            x = self._input(shape)
            ref = nn.Network(path, "torch", "cpu")(x)
            got = nn.Network(path, "tinygrad", "cpu")(x)
            self.assertEqual(got.shape, ref.shape)
            np.testing.assert_allclose(
                got.numpy(), ref.numpy(), atol=2e-3, err_msg=name
            )

    @unittest.skipUnless(HAVE_ONNX, "onnx and onnxruntime not installed")
    def test_onnx_backend_agrees_with_torch(self):
        """With torch in float64: on the LinkNet, torch's own float32 is
        further from it (7e-4) than ONNX Runtime is (2e-4)."""
        for name, shape in self.CASES:
            path = self._convert(name)
            x = self._input(shape)
            reference = nn.Network(path, "torch", "cpu")
            reference.weights = {k: w.double() for k, w in reference.weights.items()}
            ref = reference(x.double())
            network = nn.Network(path, "onnx", "cpu")
            got = network(x)
            self.assertIsInstance(got, torch.Tensor)
            self.assertEqual(got.shape, ref.shape)
            np.testing.assert_allclose(
                got.numpy(), ref.numpy(), atol=5e-4, err_msg=name
            )
            # numpy in, numpy out, also after the sessions were let go
            network.backend.release()
            self.assertEqual(network.weights.sessions, {})
            np.testing.assert_array_equal(network(x.numpy()), got.numpy())


@unittest.skipUnless(HAVE_ONNX, "onnx and onnxruntime not installed")
class TestOnnxBackend(unittest.TestCase):
    def test_instance_norm_is_accurate_on_a_whole_volume(self):
        """ONNX Runtime's own instance norm is not, which is why it is not used."""
        shape = (1, 1, 224, 256, 224)  # the coarse segmentation model's
        x = np.random.default_rng(0).random(shape, dtype=np.float32) ** 4 + 3
        backend = nn.get_backend("onnx")
        got = backend.run(lambda ops, w, x: ops.instance_norm(x), backend.load({}, "cpu"), x)
        exact = x.astype(np.float64)
        exact = (exact - exact.mean()) / np.sqrt(exact.var() + 1e-5)
        np.testing.assert_allclose(got, exact, atol=2e-5)

    @unittest.skipIf(ARCHIVE_DIR is None, "deepmriprep's TorchScript archives not on disk")
    def test_a_written_network_runs_without_t1prep(self):
        """The file holds the graph of the backend, at the stages' input shape."""
        import onnxruntime
        from t1prep.nn import onnx_graph

        name = "brain_extraction_bbox_model"
        tmp = _tmpdir(self)
        convert.convert_model(ARCHIVE_DIR / f"{name}.pt", tmp / f"{name}.safetensors")
        with (
            mock.patch.object(models, "MODEL_DIR", tmp),
            mock.patch.object(models, "prepare_model_files"),
        ):
            (path,) = onnx_graph.write_models(tmp / "onnx", [name])
        self.assertEqual(path, tmp / "onnx" / f"{name}.onnx")
        shape = models.INPUT_SHAPES[name]
        x = np.random.default_rng(0).random(shape, dtype=np.float32)
        session = onnxruntime.InferenceSession(
            str(path), providers=["CPUExecutionProvider"]
        )
        network = nn.Network(tmp / f"{name}.safetensors", "onnx")
        np.testing.assert_allclose(
            session.run(["y"], {"x": x})[0], network(x), atol=1e-6
        )
        self.assertEqual(set(models.INPUT_SHAPES), set(models.NETWORKS))

    def test_every_operation_is_recorded(self):
        """Operations and arithmetic, numbers and tensors on either side."""

        def forward(ops, w, x):
            y = ops.max_pool(ops.conv(x, w["a"], w["b"], stride=2, padding=1), 3, 2, 1)
            y = ops.conv_transpose(y, w["c"], stride=2, padding=1, output_padding=1)
            y = ops.cat(ops.relu(y), ops.sigmoid(1 - 2 * y) * w["s"] + 0.5)
            return ops.softmax(ops.instance_norm(y - 3))

        rng = np.random.default_rng(0)
        arrays = {
            "a": rng.standard_normal((4, 2, 3, 3, 3)).astype(np.float32),
            "b": rng.standard_normal(4).astype(np.float32),
            "c": rng.standard_normal((4, 3, 3, 3, 3)).astype(np.float32),
            "s": np.array([1.5], dtype=np.float32),
        }
        x = rng.standard_normal((1, 2, 16, 24, 32)).astype(np.float32)
        out = []
        for name in ("torch", "onnx"):
            backend = nn.get_backend(name)
            out.append(backend.run(forward, backend.load(arrays, "cpu"), x))
        np.testing.assert_allclose(out[1], out[0], atol=1e-5)


class TestConvert(unittest.TestCase):
    def test_coarse_keys_are_stored_canonically(self):
        state = {
            "0.inp.double_conv.0.weight": torch.ones(2, 1, 3, 3, 3),
            "1.factor": torch.ones(1),
        }
        path = _tmpdir(self) / "m.safetensors"
        convert.save_state_dict(state, path, source="x.pth")
        tensors, meta = load_safetensors(path)
        self.assertEqual(meta, {"arch": "unet3d", "source": "x.pth"})
        self.assertEqual(set(tensors), {"unet.inp.double_conv.0.weight", "act.factor"})

    def _archive(self, pickled: bytes) -> Path:
        path = _tmpdir(self) / "m.pt"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("m/data.pkl", pickled)
            archive.writestr("m/code/__torch__/m.py", "")
        return path

    def test_a_foreign_global_in_an_archive_is_refused(self):
        path = self._archive(b"\x80\x02cos\nsystem\nX\x04\x00\x00\x00trueR.")
        with self.assertRaisesRegex(pickle.UnpicklingError, "os.system"):
            convert.read_torchscript(path)

    def test_a_module_without_code_is_refused(self):
        root = b"\x80\x02c__torch__.m\nNet\n)\x81}b."
        with self.assertRaisesRegex(ValueError, "no TorchScript code"):
            convert.read_torchscript(self._archive(root))

    def test_a_tensor_may_not_reach_past_its_storage(self):
        storage = np.zeros(4, np.float32)
        for offset, size, stride in (
            (0, (5,), (1,)),
            (2, (2, 2), (2, 1)),
            (-1, (1,), (1,)),
        ):
            with self.assertRaises(pickle.UnpicklingError):
                convert._rebuild_tensor(storage, offset, size, stride)
        np.testing.assert_array_equal(
            convert._rebuild_tensor(np.arange(6, dtype=np.float32), 1, (2, 2), (1, 2)),
            [[1, 3], [2, 4]],
        )

    def test_the_command_line_shows_its_synopsis_without_arguments(self):
        with self.assertRaises(SystemExit) as stop, mock.patch("sys.stderr"):
            convert.main([])
        self.assertEqual(stop.exception.code, 1)


class TestModelDir(unittest.TestCase):
    def test_the_weights_live_in_a_cache_folder_named_after_the_release(self):
        cache = _tmpdir(self)
        with (
            mock.patch.dict(os.environ),
            mock.patch.object(models, "_user_cache_dir", return_value=cache),
        ):
            os.environ.pop("T1PREP_MODEL_DIR", None)
            self.assertEqual(
                models._resolve_model_dir(), cache / "models" / models.MODEL_RELEASE
            )

    def test_T1PREP_MODEL_DIR_is_taken_as_it_is(self):
        with mock.patch.dict(os.environ, {"T1PREP_MODEL_DIR": "/opt/t1prep/models"}):
            self.assertEqual(models._resolve_model_dir(), Path("/opt/t1prep/models"))

    def test_the_release_names_the_download(self):
        self.assertIn(f"/{models.MODEL_RELEASE}/", models._DEFAULT_MODEL_ZIP_URL)

    def test_earlier_folders_serve_only_their_own_release(self):
        cache, deepmriprep = _tmpdir(self), _tmpdir(self)
        with (
            mock.patch.object(models, "_user_cache_dir", return_value=cache),
            mock.patch.object(models, "_DEEPMRIPREP_MODELS", deepmriprep),
        ):
            self.assertEqual(
                models._legacy_model_dirs(), [deepmriprep, cache / "models"]
            )
            with mock.patch.object(models, "MODEL_RELEASE", "v9.9.9"):
                self.assertEqual(models._legacy_model_dirs(), [])


class TestModelFiles(unittest.TestCase):
    def setUp(self):
        self.dir = _tmpdir(self)
        for name, value in (("MODEL_DIR", self.dir), ("_DEV_MODEL_DIR", _tmpdir(self))):
            patcher = mock.patch.object(models, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(models, "_legacy_model_dirs", return_value=[])
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_one_file_per_network(self):
        self.assertEqual(len(models.NETWORKS), 21)
        self.assertEqual(
            models.model_path("segmentation_model"),
            self.dir / "segmentation_model.safetensors",
        )

    def test_nothing_is_fetched_when_everything_is_there(self):
        for name in models.MODEL_FILES:
            (self.dir / name).write_bytes(b"w")
        with mock.patch.object(models, "download_models", side_effect=AssertionError):
            models.prepare_model_files(verbose=False)

    @unittest.skipIf(
        ARCHIVE_DIR is None, "deepmriprep's TorchScript archives not on disk"
    )
    def test_archives_on_disk_are_converted_without_a_download(self):
        source = _tmpdir(self)
        (source / "segmentation_model.pt").symlink_to(
            ARCHIVE_DIR / "segmentation_model.pt"
        )
        with mock.patch.object(models, "_DEV_MODEL_DIR", source):
            models._convert_missing(verbose=False)
        made = sorted(p.name for p in self.dir.iterdir())
        self.assertEqual(made, ["segmentation_model.safetensors"])
        self.assertEqual(
            nn.Network(models.model_path("segmentation_model")).architecture.name,
            "unet3d",
        )

    @unittest.skipIf(
        ARCHIVE_DIR is None, "deepmriprep's TorchScript archives not on disk"
    )
    def test_an_earlier_model_folder_is_converted_without_a_download(self):
        earlier = _tmpdir(self)
        (earlier / "brain_extraction_model.pt").symlink_to(
            ARCHIVE_DIR / "brain_extraction_model.pt"
        )
        with mock.patch.object(models, "_legacy_model_dirs", return_value=[earlier]):
            models._convert_missing(verbose=False)
        made = sorted(p.name for p in self.dir.iterdir())
        self.assertEqual(made, ["brain_extraction_model.safetensors"])


class TestModelDownloads(unittest.TestCase):
    def setUp(self):
        self.dir = _tmpdir(self)

    def test_non_http_url_uses_urllib(self):
        source = self.dir / "models.zip"
        dest = self.dir / "download.zip"
        source.write_bytes(b"model archive")

        models._download_with_progress(source.as_uri(), dest)

        self.assertEqual(dest.read_bytes(), b"model archive")

    def test_ssl_cert_file_is_a_fallback_ca_bundle(self):
        response = mock.MagicMock()
        response.headers = {"Content-Length": "3"}
        response.iter_content.return_value = [b"zip"]
        response.__enter__.return_value = response
        with (
            mock.patch.dict(
                os.environ,
                {"SSL_CERT_FILE": "/custom/ca.pem"},
                clear=True,
            ),
            mock.patch("requests.get", return_value=response) as get,
        ):
            models._download_with_progress(
                "https://example.test/models.zip", self.dir / "m.zip"
            )

        self.assertEqual(get.call_args.kwargs["verify"], "/custom/ca.pem")

    def test_requests_ca_override_takes_precedence(self):
        for variable in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
            response = mock.MagicMock()
            response.headers = {"Content-Length": "0"}
            response.iter_content.return_value = []
            response.__enter__.return_value = response
            with (
                mock.patch.dict(
                    os.environ,
                    {
                        variable: "/requests/ca.pem",
                        "SSL_CERT_FILE": "/openssl/ca.pem",
                    },
                    clear=True,
                ),
                mock.patch("requests.get", return_value=response) as get,
            ):
                models._download_with_progress(
                    "https://example.test/models.zip", self.dir / "m.zip"
                )

            self.assertEqual(get.call_args.kwargs["verify"], "/requests/ca.pem")


if __name__ == "__main__":
    unittest.main()

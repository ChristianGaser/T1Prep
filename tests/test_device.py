import os
import sys
import unittest
from pathlib import Path

# Allow running tests without installing the package (repo checkout / editable dev)
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

try:
    import torch
except ImportError:  # pragma: no cover - torch is optional for the test env
    torch = None

if torch is not None:
    from t1prep import _device


@unittest.skipIf(torch is None, "PyTorch not installed")
class TestDeviceSelection(unittest.TestCase):
    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in ("T1PREP_DEVICE",)}
        for k in self._saved:
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_explicit_cpu_request(self):
        os.environ["T1PREP_DEVICE"] = "cpu"
        self.assertEqual(_device.resolve_device().type, "cpu")

    def test_unavailable_accelerator_falls_back_to_cpu(self):
        os.environ["T1PREP_DEVICE"] = "cuda"
        if not torch.cuda.is_available():
            self.assertEqual(_device.resolve_device().type, "cpu")


@unittest.skipIf(torch is None, "PyTorch not installed")
@unittest.skipIf(sys.platform == "win32", "flock is POSIX")
class TestGpuExclusive(unittest.TestCase):
    """``_device.gpu_exclusive``: one T1Prep process at a time on MPS.

    ``torch.mps.synchronize`` is replaced by a counter, so the lock is tested
    on any machine; a second open of the lock file stands in for another
    process (``flock`` locks of two open files exclude each other in one
    process as well).
    """

    def setUp(self):
        import tempfile
        from unittest import mock

        self._dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._dir.name, "mps.lock")
        self._saved = os.environ.get("T1PREP_MPS_LOCK")
        os.environ["T1PREP_MPS_LOCK"] = self.path
        patcher = mock.patch.object(torch.mps, "synchronize")
        self.synchronize = patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        if self._saved is None:
            os.environ.pop("T1PREP_MPS_LOCK", None)
        else:
            os.environ["T1PREP_MPS_LOCK"] = self._saved
        self._dir.cleanup()

    def held_elsewhere(self):
        """Whether another open file description cannot take the lock now."""
        import fcntl

        fd = os.open(self.path, os.O_RDONLY | os.O_CREAT)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        finally:
            os.close(fd)
        return False

    def test_other_devices_pass_through(self):
        for device in ("cpu", torch.device("cpu"), "cuda", None):
            with _device.gpu_exclusive(device):
                pass
        self.assertFalse(os.path.exists(self.path))
        self.synchronize.assert_not_called()

    def test_mps_holds_the_lock_until_the_gpu_is_done(self):
        with _device.gpu_exclusive("mps"):
            self.assertTrue(self.held_elsewhere())
            self.synchronize.assert_not_called()
        self.synchronize.assert_called_once()
        self.assertFalse(self.held_elsewhere())

    def test_sections_nest(self):
        with _device.gpu_exclusive(torch.device("mps")):
            with _device.gpu_exclusive("mps"):
                pass
            self.assertTrue(self.held_elsewhere())
            self.synchronize.assert_not_called()
        self.synchronize.assert_called_once()
        self.assertFalse(self.held_elsewhere())

    def test_an_error_releases_the_lock(self):
        with self.assertRaises(RuntimeError):
            with _device.gpu_exclusive("mps"):
                raise RuntimeError("boom")
        self.assertFalse(self.held_elsewhere())
        with _device.gpu_exclusive("mps"):  # the next section locks again
            self.assertTrue(self.held_elsewhere())

    def test_switched_off(self):
        os.environ["T1PREP_MPS_LOCK"] = "0"
        with _device.gpu_exclusive("mps"):
            pass
        self.assertFalse(os.path.exists(self.path))
        self.synchronize.assert_called_once()


if __name__ == "__main__":
    unittest.main()

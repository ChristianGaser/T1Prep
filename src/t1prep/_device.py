"""Compute-device selection.

:func:`resolve_device` is the accelerator T1Prep selected (CUDA, else MPS, else
the CPU; ``T1PREP_DEVICE`` overrides).  The networks run there
(:mod:`t1prep.nn`): measured on torch 2.13 the brain segmentation took 19.58 s
on the CPU and 3.59 s on MPS.  Everything else of the segmentation is libCAT's
and runs on the CPU.

MPS computes wrong results, silently, while another process uses the GPU:
the coarse segmentation network gave a different label map for the same
input in most passes (errors up to 2 on the 0..3 label scale), with no
exception, no message and nothing in the system log (torch 2.9.1 and 2.14,
M2 Ultra; tinygrad's own Metal kernels stayed exact under the same load).
Two T1Prep runs at a time -- ``--multi`` does that by default -- were enough.
Every step that computes on MPS therefore runs inside :func:`gpu_exclusive`,
which lets one T1Prep process at a time use the GPU.
"""

import os
import sys
import threading
from contextlib import contextmanager

import torch

__all__ = [
    "gpu_exclusive",
    "resolve_device",
]

#: Escape hatch: ``T1PREP_DEVICE=cpu`` forces the whole pipeline back onto the
#: CPU, which is the reference for comparing MPS output.
_DEVICE_ENV = "T1PREP_DEVICE"

#: The lock file :func:`gpu_exclusive` shares between processes.
#: ``T1PREP_MPS_LOCK`` names another file, or ``0`` switches the lock off.
_MPS_LOCK_ENV = "T1PREP_MPS_LOCK"
_MPS_LOCK_DEFAULT = "/tmp/t1prep-mps.lock"

#: Per-process state of :func:`gpu_exclusive`: sections nest, and only the
#: outermost one takes and releases the file lock.
_mps_guard = threading.RLock()
_mps_depth = 0
_mps_fd = None
_mps_warned = False


def resolve_device() -> torch.device:
    """Return the compute device.

    Honours ``T1PREP_DEVICE`` (``cpu``, ``mps``, ``cuda`` or ``auto``); with
    ``auto`` or unset, prefers CUDA, then MPS, then CPU.
    """
    requested = os.environ.get(_DEVICE_ENV, "auto").strip().lower()
    if requested in ("cpu", "mps", "cuda"):
        if requested == "cuda" and not torch.cuda.is_available():
            requested = "cpu"
        elif requested == "mps" and not torch.backends.mps.is_available():
            requested = "cpu"
        return torch.device(requested)

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _acquire_mps_lock():
    """Open the lock file and wait for it; ``None`` when there is no lock to take."""
    global _mps_warned
    path = os.environ.get(_MPS_LOCK_ENV, "").strip() or _MPS_LOCK_DEFAULT
    if path.lower() in ("0", "off", "no", "false"):
        return None
    import fcntl

    try:
        # Read-only is enough for flock, and it also opens a lock file that
        # another user's run created: the GPU is shared across users.
        fd = os.open(path, os.O_RDONLY | os.O_CREAT | os.O_NOFOLLOW, 0o666)
    except OSError as exc:
        if not _mps_warned:
            _mps_warned = True
            print(
                f"Warning: cannot open the GPU lock {path} ({exc}); another "
                "process using the GPU at the same time can change this run's "
                "results.",
                file=sys.stderr,
            )
        return None
    try:
        os.fchmod(fd, 0o666)
    except OSError:
        pass  # someone else's file: they set its mode
    fcntl.flock(fd, fcntl.LOCK_EX)
    return fd


@contextmanager
def gpu_exclusive(device):
    """Compute on *device* without another T1Prep process using the GPU.

    For MPS this takes an exclusive ``flock`` on a lock file every T1Prep
    process shares (``/tmp/t1prep-mps.lock``; ``T1PREP_MPS_LOCK`` names
    another, ``0`` switches it off), and waits until the GPU has finished
    this process's work before it lets go.  Sections nest; only the outermost
    one locks.  Other devices pass straight through.

    The lock protects a run only from other T1Prep processes.  Any other
    program computing on the GPU at the same time can still change the
    result.

    Everything that a section leaves on MPS must have been copied back by the
    time it ends: a later copy would run outside the lock.

    Args:
        device: The device the section computes on (``torch.device`` or its
            name).
    """
    global _mps_depth, _mps_fd
    if device is None or torch.device(device).type != "mps":
        yield
        return
    with _mps_guard:
        if _mps_depth == 0:
            _mps_fd = _acquire_mps_lock()
        _mps_depth += 1
        try:
            yield
        finally:
            _mps_depth -= 1
            if _mps_depth == 0:
                try:
                    torch.mps.synchronize()
                finally:
                    if _mps_fd is not None:
                        os.close(_mps_fd)  # closing releases the flock
                        _mps_fd = None

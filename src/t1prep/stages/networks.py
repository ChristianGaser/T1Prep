"""T1Prep's networks as libCAT's stages call them.

libCAT holds what happens before, between and after the networks
(``cat_surf.vol_brainnet_strip`` and ``vol_brainnet_segment``) and calls back to
have a network run.
"""

from __future__ import annotations

import numpy as np
import torch

from .._conv_chunk import chunked_conv3d
from .._device import resolve_device
from ..nn.backends import CPU_ONLY, backend_name
from ..nn.models import load_network

__all__ = ["Networks"]


class Networks:
    """Runs networks by name, on the selected backend and device.

    A network is loaded when it is first asked for: ``--unified-seg`` needs
    none, and the weights need not even be on disk then.

    Args:
        no_gpu: Run on the CPU even when an accelerator is available.
    """

    def __init__(self, no_gpu: bool = False):
        self._backend = backend_name()
        #: Where the networks compute.
        self.device = (
            torch.device("cpu")
            if no_gpu or self._backend in CPU_ONLY
            else resolve_device()[0]
        )
        self._networks: dict = {}

    def __call__(self, name: str, x: np.ndarray) -> np.ndarray:
        """The output of the network *name* for the tensor *x*, (1, C, D, H, W)."""
        if name not in self._networks:
            self._networks[name] = load_network(name, self._backend, self.device)
        # torch's CPU convolutions in slabs: unsplit, the widest layer asks for
        # a single buffer of 20.7 GB
        with chunked_conv3d():
            return self._networks[name](x)

    def release(self) -> None:
        """Return the backend's cached memory; the weights stay loaded."""
        for network in self._networks.values():
            network.backend.release()
            break  # one backend runs them all

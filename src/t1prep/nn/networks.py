"""T1Prep's networks as libCAT's stages call them.

libCAT holds what happens before, between and after the networks
(``cat_surf.vol_segment``, ``cat_surf.vol_brainnet_strip``) and calls back to
have a network run.
"""

from __future__ import annotations

import numpy as np
import torch

from .._conv_chunk import chunked_conv3d
from .._device import gpu_exclusive, resolve_device
from .backends import CPU_ONLY, backend_name
from .models import load_network

__all__ = ["Networks"]


class Networks:
    """Runs networks by name, on the selected backend and device.

    A network is loaded when it is first asked for.
    """

    def __init__(self):
        self._backend = backend_name()
        #: Where the networks compute.
        self.device = (
            torch.device("cpu") if self._backend in CPU_ONLY else resolve_device()[0]
        )
        self._networks: dict = {}

    def __call__(self, name: str, x: np.ndarray) -> np.ndarray:
        """The output of the network *name* for the tensor *x*, (1, C, D, H, W)."""
        # torch's CPU convolutions in slabs: unsplit, the widest layer asks for
        # a single buffer of 20.7 GB
        with gpu_exclusive(self.device), chunked_conv3d():
            if name not in self._networks:
                self._networks[name] = load_network(name, self._backend, self.device)
            return self._networks[name](x)

    def release(self) -> None:
        """Return the backend's cached memory; the weights stay loaded."""
        with gpu_exclusive(self.device):
            for network in self._networks.values():
                network.backend.release()
                break  # one backend runs them all

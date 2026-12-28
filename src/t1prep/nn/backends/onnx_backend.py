"""The ONNX Runtime backend: the networks on the CPU, faster than torch.

It does not compute operation by operation as the other backends do: the
first call of a network at an input shape records the architecture as an ONNX
graph (:mod:`t1prep.nn.onnx_graph`), and ONNX Runtime runs that graph from
then on.  Results differ from torch's in the last digits.

It runs on the CPU whatever device is asked for.  ONNX Runtime's GPU
providers are left out until their 3-D kernels have been checked: its own CPU
kernel for instance norm turned out too inaccurate for whole volumes.
"""

from __future__ import annotations

import weakref

import numpy as np
import onnxruntime
import torch

from . import Backend
from ..onnx_graph import build_model


class _Weights(dict):
    """A network's weights and the sessions that hold them, by input shape."""

    def __init__(self, arrays):
        super().__init__(arrays)
        self.sessions: dict = {}


class OnnxBackend(Backend):
    """Runs the architectures as graphs of ONNX Runtime, on the CPU."""

    name = "onnx"

    def __init__(self):
        self._loaded: list = []

    def load(self, arrays, device):
        weights = _Weights(arrays)
        self._loaded = [ref for ref in self._loaded if ref() is not None]
        self._loaded.append(weakref.ref(weights))
        return weights

    @staticmethod
    def _session(forward, weights, shape):
        options = onnxruntime.SessionOptions()
        # Every network has a session of its own, and a session's arena keeps
        # its peak: the 18 patch models would hold on to half a GB each.
        options.enable_cpu_mem_arena = False
        # As many threads as torch: ONNX Runtime's default is every core of the
        # machine, whatever a cluster job may use and OMP_NUM_THREADS says.
        # The count does not change the result.
        options.intra_op_num_threads = torch.get_num_threads()
        return onnxruntime.InferenceSession(
            build_model(forward, weights, shape).SerializeToString(),
            options,
            providers=["CPUExecutionProvider"],
        )

    def run(self, forward, weights, x):
        as_numpy = isinstance(x, np.ndarray)
        host = x if as_numpy else x.detach().cpu().numpy()
        key = (forward, host.shape)
        if key not in weights.sessions:
            weights.sessions[key] = self._session(forward, weights, host.shape)
        feed = {"x": np.ascontiguousarray(host, dtype=np.float32)}
        out = weights.sessions[key].run(["y"], feed)[0]
        return out if as_numpy else torch.from_numpy(out).to(x.device)

    def release(self):
        for ref in self._loaded:
            weights = ref()
            if weights is not None:
                weights.sessions.clear()

    # The forward pass is recorded by t1prep.nn.onnx_graph, never evaluated here.
    def _recorded(self, *args, **kwargs):
        raise NotImplementedError("the onnx backend runs whole networks, see run()")

    conv = conv_transpose = instance_norm = relu = max_pool = _recorded
    cat = sigmoid = softmax = _recorded

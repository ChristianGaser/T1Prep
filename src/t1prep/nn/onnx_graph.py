"""The architectures as ONNX graphs.

:func:`build_model` calls an architecture's forward pass once with a recorder
in place of a backend: every operation becomes an ONNX node.  The graph holds
the weights and has one input, ``x``, of a fixed shape, and one output, ``y``.
The ``onnx`` backend runs these graphs in memory; written to a file with
``onnx.save``, the same graph runs without Python, for example through ONNX
Runtime's C API.

Instance norm is not ONNX's ``InstanceNormalization``: ONNX Runtime's CPU
kernel for it (1.32) loses precision on whole volumes.  On the coarse
segmentation model (224x256x224) it moved the label by up to 0.28 and changed
6,959 rounded labels against a float64 run, where torch's float32 changed
one.  The mean is therefore taken one axis at a time, which keeps every sum
short: 9e-6 and no label.
"""

from __future__ import annotations

import numpy as np
from onnx import TensorProto, checker, helper, numpy_helper

__all__ = ["build_model"]

#: Old enough for every ONNX Runtime the ``onnx`` extra admits, and the last
#: opset whose ReduceMean takes its axes as an attribute.
OPSET, IR_VERSION = 17, 9


class _Value:
    """A tensor of the graph: its name, and the shape where it is known (weights)."""

    def __init__(self, recorder, name, shape=None):
        self._recorder, self.name, self.shape = recorder, name, shape

    def _binary(self, op, other, reverse=False):
        if not isinstance(other, _Value):
            other = self._recorder.constant(other)
        pair = (other, self) if reverse else (self, other)
        return self._recorder.node(op, *pair)

    def __add__(self, other):
        return self._binary("Add", other)

    def __radd__(self, other):
        return self._binary("Add", other, reverse=True)

    def __sub__(self, other):
        return self._binary("Sub", other)

    def __rsub__(self, other):
        return self._binary("Sub", other, reverse=True)

    def __mul__(self, other):
        return self._binary("Mul", other)

    def __rmul__(self, other):
        return self._binary("Mul", other, reverse=True)


class _Recorder:
    """The operations of :class:`~t1prep.nn.backends.Backend`, written down as nodes."""

    def __init__(self):
        self.nodes: list = []
        self.initializers: dict = {}

    def constant(self, value, name=None):
        """A weight, or a number of the forward pass, stored in the graph."""
        value = np.asarray(value, dtype=np.float32)
        name = name or f"const_{len(self.initializers)}"
        self.initializers[name] = value
        return _Value(self, name, value.shape)

    def node(self, op, *inputs, **attributes):
        """Append a node; optional inputs that are ``None`` are left out."""
        output = f"t{len(self.nodes)}"
        names = [v.name for v in inputs if v is not None]
        self.nodes.append(helper.make_node(op, names, [output], **attributes))
        return _Value(self, output)

    def conv(self, x, w, b=None, stride=1, padding=0):
        return self.node("Conv", x, w, b, strides=[stride] * 3, pads=[padding] * 6)

    def conv_transpose(self, x, w, b=None, stride=1, padding=0, output_padding=0):
        return self.node(
            "ConvTranspose",
            x,
            w,
            b,
            strides=[stride] * 3,
            pads=[padding] * 6,
            output_padding=[output_padding] * 3,
        )

    def _volume_mean(self, x):
        for axis in (4, 3, 2):
            x = self.node("ReduceMean", x, axes=[axis], keepdims=1)
        return x

    def instance_norm(self, x):
        centred = x - self._volume_mean(x)
        variance = self._volume_mean(centred * centred)
        return self.node("Div", centred, self.node("Sqrt", variance + 1e-5))

    def relu(self, x):
        return self.node("Relu", x)

    def max_pool(self, x, kernel, stride, padding):
        return self.node(
            "MaxPool",
            x,
            kernel_shape=[kernel] * 3,
            strides=[stride] * 3,
            pads=[padding] * 6,
        )

    def cat(self, a, b):
        return self.node("Concat", a, b, axis=1)

    def sigmoid(self, x):
        return self.node("Sigmoid", x)

    def softmax(self, x):
        return self.node("Softmax", x, axis=1)


def build_model(forward, weights: dict, shape):
    """The network *forward* with *weights* as an ONNX model.

    Args:
        forward: An architecture's forward pass, ``forward(ops, weights, x)``.
        weights: Its weights as numpy arrays, under the canonical names.
        shape: Shape ``(N, C, D, H, W)`` of the input ``x``.

    Returns:
        A checked ``onnx.ModelProto``.
    """
    recorder = _Recorder()
    values = {name: recorder.constant(w, name) for name, w in weights.items()}
    result = forward(recorder, values, _Value(recorder, "x"))
    recorder.nodes.append(helper.make_node("Identity", [result.name], ["y"]))
    used = {name for node in recorder.nodes for name in node.input}
    graph = helper.make_graph(
        recorder.nodes,
        "t1prep",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, list(shape))],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None] * 5)],
        [
            numpy_helper.from_array(
                np.ascontiguousarray(value).reshape(value.shape), name
            )
            for name, value in recorder.initializers.items()
            if name in used
        ],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", OPSET)], ir_version=IR_VERSION
    )
    checker.check_model(model)
    return model

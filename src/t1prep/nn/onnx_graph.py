"""The architectures as ONNX graphs.

:func:`build_model` calls an architecture's forward pass once with a recorder
in place of a backend: every operation becomes an ONNX node.  The graph holds
the weights and has one input, ``x``, of a fixed shape, and one output, ``y``.
The ``onnx`` backend runs these graphs in memory.  ``python -m
t1prep.nn.onnx_graph --out-dir DIR`` writes those of the shipped networks to
files, which run without Python: CAT-Surface's ``CAT_VolSkullstrip`` reads them.

Instance norm is not ONNX's ``InstanceNormalization``: ONNX Runtime's CPU
kernel for it (1.32) loses precision on whole volumes.  On the coarse
segmentation model (224x256x224) it moved the label by up to 0.28 and changed
6,959 rounded labels against a float64 run, where torch's float32 changed
one.  The mean is therefore taken one axis at a time, which keeps every sum
short: 9e-6 and no label.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from onnx import TensorProto, checker, helper, numpy_helper, save

__all__ = ["build_model", "write_models"]

#: Old enough for every ONNX Runtime the ``onnx`` extra admits, and the last
#: opset whose ReduceMean and ReduceMax take their axes as an attribute.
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

    def axes(self, values):
        """The axes of a reduction that takes them as an input."""
        name = f"axes_{'_'.join(map(str, values))}"
        self.initializers[name] = np.asarray(values, dtype=np.int64)
        return _Value(self, name)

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
        # ONNX Runtime transposes the volume for a Softmax over the channels,
        # which took half the time of the brain extraction network
        x = self.node("Exp", x - self.node("ReduceMax", x, axes=[1], keepdims=1))
        return self.node("Div", x, self.node("ReduceSum", x, self.axes([1])))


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


def write_models(out_dir, names=None) -> list:
    """Write shipped networks as ``<name>.onnx`` files into *out_dir*.

    The graphs are those the ``onnx`` backend runs, at the input shapes
    T1Prep's stages use.  The weights are prepared first if they are missing.

    Args:
        out_dir: Output folder, made if it does not exist.
        names: Networks of :data:`~t1prep.nn.models.NETWORKS`; default: all.

    Returns:
        The paths of the files.
    """
    from . import models
    from .architectures import get_architecture
    from .weights import load_safetensors

    models.prepare_model_files()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in names or models.NETWORKS:
        arrays, metadata = load_safetensors(models.model_path(name))
        architecture = get_architecture(metadata.get("arch"), arrays)
        model = build_model(
            architecture.forward,
            architecture.canonical(arrays),
            models.INPUT_SHAPES[name],
        )
        paths.append(out_dir / f"{name}.onnx")
        save(model, str(paths[-1]))
    return paths


def main(argv: list | None = None) -> int:
    """``python -m t1prep.nn.onnx_graph``: write the networks as ONNX files."""
    from ..cli_help import ArgumentParser
    from .models import NETWORKS

    argv = sys.argv[1:] if argv is None else argv
    parser = ArgumentParser(
        prog="python -m t1prep.nn.onnx_graph",
        description="Write T1Prep's networks as ONNX files (<network>.onnx), which run "
        "without Python, for example in CAT-Surface's CAT_VolSkullstrip.",
    )
    parser.add_argument("--out-dir", required=True, help="output folder")
    parser.add_argument(
        "--networks",
        nargs="+",
        choices=NETWORKS,
        metavar="NAME",
        help="networks to write, e.g. brain_extraction_model (default: all)",
    )
    parser.exit_without_arguments(argv)
    args = parser.parse_args(argv)
    for path in write_models(args.out_dir, args.networks):
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

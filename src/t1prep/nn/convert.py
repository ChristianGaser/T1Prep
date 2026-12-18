"""Turn trained torch models into T1Prep network files.

Two sources: deepmriprep's TorchScript archives (``.pt``), converted once
when T1Prep prepares its models, and the ``state_dict`` files
deepmriprep-train writes (``.pth``).  A retrained model should be exported
straight from its ``state_dict`` -- :func:`save_state_dict` in the training
script, or afterwards::

    python -m t1prep.nn.convert data/models/*.pth --out-dir models/

instead of being traced to TorchScript, which torch is retiring.  The keys
stay those of deepmriprep-train's modules; the architecture is inferred from
them and stored in the file.

The archives are read without ``torch.jit``, which torch 2.16 removed
(:func:`read_torchscript`): their weights are an ordinary pickle beside the
TorchScript code, and only the few globals such a pickle names are allowed.
"""

from __future__ import annotations

import collections
import pickle
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

from .architectures import architecture_names, get_architecture
from .weights import save_safetensors

__all__ = ["convert_model", "read_torchscript", "save_state_dict"]


def save_state_dict(state_dict, path, arch: str | None = None, **metadata) -> None:
    """Store a torch ``state_dict`` as one of T1Prep's network files.

    Args:
        state_dict: ``model.state_dict()`` of a registered architecture.
        path: Destination ``.safetensors`` file.
        arch: Architecture name; inferred from the keys when not given.
        **metadata: Extra strings for the file header (e.g. ``source``).
    """
    arrays = {
        k: v if isinstance(v, np.ndarray) else v.detach().cpu().contiguous().numpy()
        for k, v in state_dict.items()
    }
    architecture = get_architecture(arch, arrays)
    save_safetensors(
        path, architecture.canonical(arrays), {"arch": architecture.name, **metadata}
    )


#: The storage classes a TorchScript pickle names, and the dtypes they hold.
_STORAGE_DTYPES = {
    "DoubleStorage": "f8",
    "FloatStorage": "f4",
    "HalfStorage": "f2",
    "LongStorage": "i8",
    "IntStorage": "i4",
    "ShortStorage": "i2",
    "CharStorage": "i1",
    "ByteStorage": "u1",
    "BoolStorage": "?",
}


class _ScriptObject:
    """An object of a TorchScript class: its pickled attributes, nothing else."""

    qualname = ""

    def __setstate__(self, state):
        self.state = state


def _rebuild_tensor(storage, offset, size, stride, *_):
    """``torch._utils._rebuild_tensor_v2`` for NumPy: a strided view, copied.

    The bounds are checked first: ``as_strided`` would read any memory a
    corrupt or hostile archive pointed it at.
    """
    size, stride = tuple(int(n) for n in size), tuple(int(s) for s in stride)
    if len(size) != len(stride) or offset < 0 or any(s < 0 for s in stride):
        raise pickle.UnpicklingError("tensor with an invalid layout")
    if 0 in size:
        return np.zeros(size, storage.dtype.newbyteorder("="))
    if offset + sum((n - 1) * s for n, s in zip(size, stride)) >= storage.size:
        raise pickle.UnpicklingError("tensor reaches past its storage")
    view = np.lib.stride_tricks.as_strided(
        storage[offset:], size, tuple(s * storage.itemsize for s in stride)
    )
    return np.array(view, dtype=storage.dtype.newbyteorder("="))


class _ArchiveUnpickler(pickle.Unpickler):
    """Unpickles a TorchScript archive's ``data.pkl`` without torch."""

    def __init__(self, archive: zipfile.ZipFile, prefix: str, order: str):
        super().__init__(archive.open(f"{prefix}/data.pkl"))
        self._archive, self._prefix, self._order = archive, prefix, order
        self._classes, self._storages = {}, {}

    def find_class(self, module, name):
        if module == "__torch__" or module.startswith("__torch__."):
            qualname = f"{module}.{name}"
            if qualname not in self._classes:
                self._classes[qualname] = type(
                    name, (_ScriptObject,), {"qualname": qualname}
                )
            return self._classes[qualname]
        if module == "torch" and name in _STORAGE_DTYPES:
            return np.dtype(_STORAGE_DTYPES[name]).newbyteorder(self._order)
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _rebuild_tensor
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        raise pickle.UnpicklingError(f"not a TorchScript weight: {module}.{name}")

    def persistent_load(self, pid):
        if not (isinstance(pid, tuple) and len(pid) == 5 and pid[0] == "storage"):
            raise pickle.UnpicklingError(f"unknown persistent record {pid!r}")
        _, dtype, key, _location, numel = pid
        if not isinstance(dtype, np.dtype):
            raise pickle.UnpicklingError(f"unknown persistent record {pid!r}")
        if key not in self._storages:
            raw = self._archive.read(f"{self._prefix}/data/{key}")
            storage = np.frombuffer(raw, dtype=dtype)
            if storage.size != numel:
                raise pickle.UnpicklingError(f"storage {key} is not {numel} long")
            self._storages[key] = storage
        return self._storages[key]


def _slots(archive: zipfile.ZipFile, prefix: str, qualname: str):
    """``(parameters, buffers)`` a class's TorchScript code declares.

    ``None`` for a class that is not a module.  Every module class of an
    archive is written out in ``code/`` with the lists ``state_dict`` follows.
    """
    module, _, name = qualname.rpartition(".")
    try:
        source = archive.read(f"{prefix}/code/{module.replace('.', '/')}.py").decode()
    except KeyError:
        source = ""
    head = re.search(
        rf"^class {re.escape(name)}\((\w+)\):\n(.*\n.*)", source, re.MULTILINE
    )
    if head is None:
        raise ValueError(f"no TorchScript code for {qualname}")
    if head.group(1) != "Module":
        return None
    lists = re.fullmatch(
        r"  __parameters__ = \[(.*)\]\n  __buffers__ = \[(.*)\]", head.group(2)
    )
    if lists is None:
        raise ValueError(f"{qualname} declares no parameters and buffers")
    return tuple(re.findall(r'"([^"]*)"', lists.group(1))), tuple(
        re.findall(r'"([^"]*)"', lists.group(2))
    )


def read_torchscript(path) -> dict:
    """The ``state_dict`` of a TorchScript archive, as NumPy arrays.

    What ``torch.jit.load(path).state_dict()`` returned, without ``torch.jit``
    (gone since torch 2.16) and without running the archive's code: the
    module tree is unpickled with only tensors, storages and plain module
    objects allowed, and each module's parameters and buffers are those its
    TorchScript code declares.

    Args:
        path: ``.pt`` TorchScript archive.

    Returns:
        ``{dotted name: array}`` in ``state_dict`` order.
    """
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        roots = [
            n[: -len("/data.pkl")] for n in names if re.fullmatch(r"[^/]+/data\.pkl", n)
        ]
        if len(roots) != 1:
            raise ValueError(f"{path}: not a TorchScript archive")
        prefix = roots[0]
        order = "little"
        if f"{prefix}/byteorder" in names:
            order = archive.read(f"{prefix}/byteorder").decode().strip()
        if order not in ("little", "big"):
            raise ValueError(f"{path}: unknown byte order {order!r}")
        order = "<" if order == "little" else ">"
        root = _ArchiveUnpickler(archive, prefix, order).load()

        slots = {}
        state = {}

        def collect(obj, name):
            qualname = type(obj).qualname
            if qualname not in slots:
                slots[qualname] = _slots(archive, prefix, qualname)
            if slots[qualname] is None:
                return
            attributes = getattr(obj, "state", None)
            if not isinstance(attributes, dict):
                raise ValueError(f"{path}: {qualname} keeps no attribute table")
            params, buffers = slots[qualname]
            for key in (*params, *buffers):
                value = attributes.get(key)
                if value is None:
                    continue
                if not isinstance(value, np.ndarray):
                    raise ValueError(f"{path}: {name}{key} is not a tensor")
                state[f"{name}{key}"] = value
            for key, value in attributes.items():
                if isinstance(value, _ScriptObject):
                    collect(value, f"{name}{key}.")

        if not isinstance(root, _ScriptObject):
            raise ValueError(f"{path}: holds no TorchScript module")
        collect(root, "")
    return state


def _is_torchscript(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as archive:
            return any(
                n.endswith("/constants.pkl") or "/code/" in n
                for n in archive.namelist()
            )
    except zipfile.BadZipFile:
        return False


def convert_model(src, dst, arch: str | None = None) -> None:
    """Convert a TorchScript archive or a saved ``state_dict`` to a network file.

    Args:
        src: ``.pt`` TorchScript archive (as deepmriprep ships them) or a
            ``torch.save``'d ``state_dict`` (as deepmriprep-train writes them).
        dst: Destination ``.safetensors`` file.
        arch: Architecture name; inferred from the keys when not given.
    """
    src = Path(src)
    if _is_torchscript(src):
        state = read_torchscript(src)
    else:
        import torch

        state = torch.load(str(src), map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise TypeError(f"{src}: neither a TorchScript archive nor a state_dict")
    save_state_dict(state, dst, arch=arch, source=src.name)


def main(argv: list | None = None) -> int:
    """``python -m t1prep.nn.convert``: convert trained models to network files."""
    from ..cli_help import ArgumentParser

    argv = sys.argv[1:] if argv is None else argv
    parser = ArgumentParser(
        prog="python -m t1prep.nn.convert",
        description="Convert TorchScript archives or saved state_dicts (.pt, .pth) to "
        "T1Prep's safetensors network files, named like each input.",
    )
    parser.add_argument(
        "models", nargs="+", help="TorchScript archives or state_dict files"
    )
    parser.add_argument(
        "--out-dir", default=None, help="output directory (default: beside each input)"
    )
    parser.add_argument(
        "--arch",
        choices=architecture_names(),
        help="architecture (default: from the keys)",
    )
    parser.exit_without_arguments(argv)
    args = parser.parse_args(argv)
    for src in map(Path, args.models):
        dst = (
            Path(args.out_dir) if args.out_dir else src.parent
        ) / f"{src.stem}.safetensors"
        dst.parent.mkdir(parents=True, exist_ok=True)
        convert_model(src, dst, arch=args.arch)
        print(f"{src} -> {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

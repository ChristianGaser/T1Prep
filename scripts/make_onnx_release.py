#!/usr/bin/env python3
"""Build the files of a GitHub release with T1Prep's networks as ONNX files.

CAT-Surface runs the networks without Python (CAT_VolSegment -models,
CAT_VolSkullstrip) and so does CAT, whose users cannot export them with
``python -m t1prep.nn.onnx_graph``.  This script exports the 21 networks and
writes into --out-dir:

  networks_onnx.tar.gz  the folder networks_onnx/ with the networks, the license
                        of deepbet and deepmriprep, and a README.md
  networks.tsv          the SHA-256 of the archive and of every file in it, in
                        the format of the manifest of CAT-Templates
  notes.md              the text of the release

The networks come from the weights of this checkout (src/t1prep/nn/models.py).
The same weights give the same files byte for byte; the archive can differ with
the version of zlib.  Nothing is uploaded: create a release tagged
onnx-<YYYY.MM> with notes.md as its text and the other two files as its assets,
and mark it as a pre-release.  GitHub calls the newest other release the latest,
and scripts/install.sh installs T1Prep from the latest one.  The tag has no
leading "v", since "Publish to PyPI" builds those.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Optional, Sequence

# The networks of this checkout, never those of an installed T1Prep
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if not sys.path or sys.path[0] != str(_SRC):
    sys.path.insert(0, str(_SRC))

from t1prep.cli_help import ArgumentParser  # noqa: E402

__all__ = ["license_text", "main", "manifest", "pack", "readme"]

#: The folder inside the archive, and the archive without its extension.
FOLDER = "networks_onnx"

_README = """\
# T1Prep's networks as ONNX files

The 21 networks of [T1Prep](https://github.com/ChristianGaser/T1Prep), for programs that
run them without Python, such as CAT-Surface:

    CAT_VolSkullstrip -models {folder} -mask mask.nii sub.nii brain.nii
    CAT_VolSegment -models {folder} -label p0.nii sub.nii Template_0_GS_6class.nii

| File | From | Input `x` | Output `y` |
|------|------|-----------|------------|
{rows}

ONNX opset {opset}; ONNX Runtime 1.17 or newer runs them. All tensors are in single
precision, `(batch, channel, x, y, z)` with the axes towards right, anterior and superior.
The networks expect the image as CAT-Surface prepares it (`Lib/CAT_BrainNet.c`): cropped, resized and scaled in its own way for each of them.

The networks are those of [deepbet](https://github.com/wwu-mmll/deepbet) and
[deepmriprep](https://github.com/wwu-mmll/deepmriprep) by the Medical Machine Learning Lab,
University of Münster, under the MIT License (`LICENSE`); only the file format was changed.
Please cite:

> Fisch L. et al., "deepmriprep: Voxel-based Morphometry (VBM) Preprocessing via Deep
> Neural Networks", arXiv:2408.10656. https://doi.org/10.48550/arXiv.2408.10656
"""

_NOTES = """\
T1Prep's 21 networks as ONNX files, for programs that run them without Python:
[CAT-Surface](https://github.com/ChristianGaser/CAT-Surface) (`CAT_VolSkullstrip`,
`CAT_VolSegment -models`). **T1Prep itself does not need this release.**

CAT-Surface's script gets them and ONNX Runtime:
`CAT_DownloadTemplates --data-dir data networks_onnx onnxruntime`. By hand:

1. Unpack `networks_onnx.tar.gz` ({mb} MB).
2. Get the shared library of
   [ONNX Runtime](https://github.com/microsoft/onnxruntime/releases), version 1.17 or newer
   (1.17 to 1.23 for Macs with an Intel processor), and put it into the folder of the tools.
3. `CAT_VolSegment -models networks_onnx -label p0.nii sub.nii Template_0_GS_6class.nii`

`networks.tsv` holds the SHA-256 of the archive and of every file. Its own is
`{sha256}`.

The networks are those of [deepbet](https://github.com/wwu-mmll/deepbet) and
[deepmriprep](https://github.com/wwu-mmll/deepmriprep) by the Medical Machine Learning Lab,
University of Münster (MIT License, in the archive); only the file format was changed. Built
with `scripts/make_onnx_release.py`.
"""


def license_text(notice: str) -> str:
    """The MIT license of deepbet and deepmriprep, taken from T1Prep's NOTICE.

    Args:
        notice: The content of ``NOTICE``.

    Returns:
        Their copyright lines and the license, without T1Prep's own lines.
    """
    start = notice.index("Both are distributed under the MIT License:")
    end = notice.index("SOFTWARE.\n", start) + len("SOFTWARE.\n")
    body = notice[start:end].split("\n", 1)[1].strip("\n")
    lines = [line[2:] if line.startswith("  ") else line for line in body.split("\n")]
    return "MIT License\n\n" + "\n".join(lines) + "\n"


def readme() -> str:
    """The ``README.md`` of the archive: every network with its input and output."""
    from t1prep.nn.models import INPUT_SHAPES, NETWORKS
    from t1prep.nn.onnx_graph import OPSET

    rows = []
    for name in NETWORKS:
        shape = INPUT_SHAPES[name]
        bet = name.startswith("brain_extraction")
        out = (shape[0], 2 if bet else 1, *shape[2:])
        source = "deepbet" if bet else "deepmriprep"
        rows.append(
            f"| `{name}.onnx` | {source} | {' x '.join(map(str, shape))} "
            f"| {' x '.join(map(str, out))} |"
        )
    return _README.format(folder=FOLDER, rows="\n".join(rows), opset=OPSET)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _members(folder: Path) -> list:
    """The files of *folder*, sorted, as ``(path, name in the archive)``."""
    return [
        (path, f"{folder.name}/{path.relative_to(folder).as_posix()}")
        for path in sorted(p for p in folder.rglob("*") if p.is_file())
    ]


def pack(folder: Path, archive: Path) -> None:
    """Write *folder* into a ``.tar.gz`` that depends on nothing but its files.

    Names are sorted, and owners, permissions and times are fixed.
    """
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for path, name in _members(folder):
            info = tarfile.TarInfo(name)
            info.size, info.mode = path.stat().st_size, 0o644
            with open(path, "rb") as file:
                tar.addfile(info, file)
    with open(archive, "wb") as out:
        with gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as zipped:
            zipped.write(raw.getvalue())


def manifest(folder: Path, archive: Path) -> bytes:
    """The manifest: ``archive`` and ``file`` lines, as those of CAT-Templates.

    ``archive <sha256> <bytes> <name>`` and
    ``file <sha256> <bytes> <archive> <path>``, separated by tabs.
    """
    data = archive.read_bytes()
    lines = [("archive", _sha256(data), str(len(data)), archive.name)]
    for path, name in _members(folder):
        data = path.read_bytes()
        lines.append(("file", _sha256(data), str(len(data)), archive.name, name))
    # as bytes: line ends must not depend on the system, its checksum covers them
    return "".join("\t".join(line) + "\n" for line in lines).encode()


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Build the release files; 0 on success."""
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = ArgumentParser(
        prog="make_onnx_release.py",
        description="Build the files of a GitHub release with T1Prep's networks as "
        "ONNX files (for CAT-Surface and CAT): networks_onnx.tar.gz, networks.tsv "
        "and notes.md, the text of the release. Nothing is uploaded.",
    )
    parser.add_argument("--out-dir", required=True, help="output folder")
    parser.exit_without_arguments(argv)
    args = parser.parse_args(argv)

    from t1prep.nn.onnx_graph import write_models

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    archive = out / f"{FOLDER}.tar.gz"
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / FOLDER
        write_models(folder)
        (folder / "README.md").write_bytes(readme().encode())
        notice = (_ROOT / "NOTICE").read_text(encoding="utf-8")
        (folder / "LICENSE").write_bytes(license_text(notice).encode())
        pack(folder, archive)
        checksums = manifest(folder, archive)
    (out / "networks.tsv").write_bytes(checksums)
    sha256 = _sha256(checksums)
    size = archive.stat().st_size
    notes = _NOTES.format(mb=round(size / 1e6), sha256=sha256)
    (out / "notes.md").write_text(notes, encoding="utf-8")
    print(f"{archive}  {size / 1e6:.0f} MB")
    print(f"{out / 'networks.tsv'}  SHA-256 {sha256}")
    print(out / "notes.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())

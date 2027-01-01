[![Python 3.9 - 3.14](https://img.shields.io/badge/Python-3.9%20|%203.10%20|%203.11|%203.12|%203.13|%203.14-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg?logo=apache&logoColor=white)](https://github.com/ChristianGaser/T1Prep/blob/main/LICENSE)
[![Release](https://img.shields.io/github/v/release/ChristianGaser/T1Prep?display_name=tag&include_prereleases)](https://github.com/ChristianGaser/T1Prep/releases)

> **Note:** This project is still in development and may contain bugs.
> Please [report issues](https://github.com/ChristianGaser/T1Prep/issues) if you encounter problems.

# T1Prep: T1 PREProcessing Pipeline (aka PyCAT)

T1Prep is a Python pipeline for preprocessing and segmenting T1-weighted MRI data. It supports:

- Bias-field correction and denoising
- Brain extraction (skull stripping)
- Tissue segmentation (GM, WM, CSF)
- Cortical surface reconstruction and thickness estimation
- Non-linear spatial registration to MNI152 space (CAT12's geodesic shooting)
- Atlas-based ROI extraction
- White matter hyperintensity (WMH/lesion) detection
- BIDS derivatives output naming

Skull-stripping and tissue segmentation run the trained networks of
[DeepMriPrep](https://github.com/wwu-mmll/deepmriprep) and of its brain extraction
[deepbet](https://github.com/wwu-mmll/deepbet), which T1Prep builds on (Lukas Fisch et al.,
"deepmriprep: Voxel-based Morphometry (VBM) Preprocessing via Deep Neural Networks",
https://doi.org/10.48550/arXiv.2408.10656). T1Prep runs them with its own code; neither
package has to be installed.

Cortical surface reconstruction uses the [`cat-surf`](https://pypi.org/project/cat-surf/) Python package
(Python bindings to the CAT-Surface C library, shipped as pre-built wheels — no separate
CAT-Surface binaries have to be installed).

For full documentation, CLI usage, Docker instructions, and helper scripts see the
[GitHub repository](https://github.com/ChristianGaser/T1Prep).

---

## Installation

```bash
pip install T1Prep
pip install "T1Prep[tinygrad]"   # optional (Python 3.11+): tinygrad backend, T1Prep --nn-backend tinygrad
pip install "T1Prep[onnx]"       # optional: ONNX Runtime backend, faster on the CPU, T1Prep --nn-backend onnx
```

> **Multiple Python versions?** Install with the exact interpreter you will run
> T1Prep with, e.g. `python3.12 -m pip install T1Prep` (requires Python
> 3.9–3.14; on macOS prefer 3.10+, since a 3.9 install is pinned to PyTorch 2.8
> and runs slower). If the wrong interpreter is auto-detected, point T1Prep at
> the right one with `T1Prep --python /path/to/python …` or
> `export T1PREP_PYTHON=/path/to/python`. `pipx install T1Prep` or a dedicated
> venv avoids the ambiguity.

`pip install` places every entry point into the active environment's `bin/`
directory. With that directory on your `PATH` (e.g. an activated venv) the
following commands are available:

| Command | Role |
| --- | --- |
| `T1Prep` | main CLI — batch + parallel processing (`--multi`) |
| `PyCAT` | `T1Prep` under a second name; identical, only the banner differs |
| `t1prep-gui`, `T1Prep_gui` | desktop launcher: choose images, run, browse the results |
| `t1prep-run` | the pipeline without bash: one image after another, no `--multi`, no defaults file |
| `CAT_SurfView` | surface viewer |
| `CAT_VolView` | volume viewer (3 orthogonal slices) |
| `t1prep-make-apps` | macOS: build .app bundles for the viewers |
| `t1prep-download-models` | fetch model weights, templates and atlases |
| `t1prep-bbreg` | BOLD reference, head-motion correction and boundary-based BOLD-to-T1w registration for fMRIPrep to reuse |
| `CAT_PlotHistogram` | histograms of volumes, surfaces or text data |
| `CAT_PlotBoxplot` | box and violin plots of volumes, surfaces or text data |
| `CAT_VolDiff`, `CAT_VolSmooth_ui`, `CAT_SurfResampleMulti_ui`, `CAT_SurfParameters_ui`, `CAT_Surf2ROIMulti_ui`, `CAT_GrepJson` | command-line helpers for post-processing and reports |
| `process_longitudinal.sh`, `realign_longitudinal.sh`, `warp_longitudinal.sh`, `modulate_longitudinal.sh` | experimental longitudinal pipeline |

### Download model weights and templates

Model weights are not bundled in the wheel (about 250 MB once downloaded). Download them after installation:

```bash
t1prep-download-models
```

Models are stored in your user cache, in a folder named after the model release
(`~/Library/Caches/t1prep/models/<release>` on macOS, `~/.cache/t1prep/models/<release>`
on Linux; `T1PREP_MODEL_DIR` overrides it) and are downloaded
automatically on first pipeline use if this step is skipped.

The same command fetches the templates and atlases (98 MB) from a release of
[CAT-Templates](https://github.com/ChristianGaser/CAT-Templates) into
`templates/<release>` of the same cache
(`T1PREP_TEMPLATE_DIR` overrides the folder, `T1PREP_TEMPLATE_URL` the download
location). A machine without internet needs this step beforehand.

---

## Requirements

- Python 3.9–3.14 (3.10+ recommended). PyTorch 2.9+ (Python 3.10+) adds MPS
  kernels that give a measurable speed-up on Apple Silicon (2:39 min vs 3:02 min
  per subject); a Python 3.9 install is pinned to PyTorch 2.8 and falls back to
  the CPU for those kernels. On Linux/CUDA/CPU both stacks perform the same.
- ~250 MB disk space for model weights (downloaded separately, see above)
- For GPU acceleration: CUDA-capable GPU or Apple Silicon (MPS)

---

## Python API

```python
from t1prep import run_t1prep

# Single file — results saved next to input
run_t1prep("/data/sub-01_T1w.nii.gz")

# Single file, BIDS-compatible output
run_t1prep("/data/sub-01/ses-1/anat/sub-01_ses-1_T1w.nii.gz", bids=True)

# Batch processing with options
run_t1prep(
    ["/data/T1/sub-01.nii.gz", "/data/T1/sub-02.nii.gz"],
    out_dir="/results",
    atlas=["neuromorphometrics", "suit"],
    wp=True,           # save warped segmentations
    p=True,            # save native segmentations
    csf=True,          # save CSF segmentation
    lesions=True,      # save WMH lesion map
    gz=True,           # compress outputs (.nii.gz)
)
```

`run_t1prep` processes the files one after another; for parallel batches use
`T1Prep --multi N` or call it from several processes.

### Key parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `inputs` | `str` or `list[str]` | Input NIfTI file(s) (first argument) |
| `out_dir` | `str` | Output directory (default: same as input) |
| `atlas` | `list[str]` | Atlas names for ROI extraction |
| `no_surf` | `bool` | Skip cortical surface estimation (default: `False`) |
| `bids` | `bool` | Use BIDS derivatives naming (implies `gz`) |
| `gz` | `bool` | Save compressed NIfTI (`.nii.gz`) |
| `wp` | `bool` | Save warped (MNI space) segmentations |
| `p` | `bool` | Save native space segmentations |
| `csf` | `bool` | Save CSF segmentation |
| `lesions` | `bool` | Save WMH/lesion map |
| `amap` | `bool` | Refine the network segmentation with CAT12's AMAP |
| `unified_seg` | `bool` | Skull-strip, register and segment with CAT-Surface's unified segmentation instead of the networks (experimental) |
| `skullstrip_only` | `bool` | Only run skull stripping then exit |
| `skip_skullstrip` | `bool` | Skip skull stripping (pre-stripped input) |
| `track` | `bool` | Report a crash of the segmentation (default: `True`) |

---

## Output structure

**Non-BIDS** (default): subfolders `mri/`, `surf/`, `report/`, `label/` in the output directory,
with CAT12-compatible filenames (e.g., `mwp1sub-01.nii`, `lh.thickness.sub-01`).

**BIDS input** (the image lies in an `anat/` folder): the results go to
`<out_dir or dataset root>/derivatives/T1Prep-v<version>/sub-XX[/ses-YY]/anat/`.

`bids=True` names the files by the BIDS derivatives convention; for an image outside an
`anat/` folder they then go directly into the output directory, without the subfolders.

---

## Telemetry

Unless you opt out, T1Prep tells its developers how many files a run
processed and how many failed, and where in the code a segmentation crashed.
File names, paths, images and host names are never sent. `--no-track`,
`run_t1prep(..., track=False)`, or `T1PREP_NO_TRACK=1` / `DO_NOT_TRACK=1` in
the environment switch it off; details in
[docs/usage.md](https://github.com/ChristianGaser/T1Prep/blob/main/docs/usage.md#telemetry).

---

## Documentation

| Document | Covers |
|----------|--------|
| [Installation](https://github.com/ChristianGaser/T1Prep/blob/main/docs/installation.md) | pip, source checkout, WSL, manual install, Docker |
| [Usage](https://github.com/ChristianGaser/T1Prep/blob/main/docs/usage.md) | Options, output structure, naming, examples |
| [Viewers](https://github.com/ChristianGaser/T1Prep/blob/main/docs/viewers.md) | `CAT_SurfView` and `CAT_VolView`, interactive and batch |
| [Tools](https://github.com/ChristianGaser/T1Prep/blob/main/docs/tools.md) | Launcher, plot tools and the post-processing helpers |

---

## License

Distributed under the [Apache License 2.0](https://github.com/ChristianGaser/T1Prep/blob/main/LICENSE).
The templates and atlases it downloads have
[licenses of their own](https://github.com/ChristianGaser/CAT-Templates/blob/main/LICENSES.md),
some for non-commercial use only.

# Scripts

This directory contains the shell scripts behind the T1Prep command-line interface, environment helpers, processing utilities, and CAT surface/volume tools. `T1Prep`, `T1Prep_gui`, `dice.sh` and the longitudinal wrappers resolve the Python environment themselves: in a source checkout they use the project virtual environment (`env/`) when it exists and otherwise an interpreter that has T1Prep's requirements, and in a pip-installed tree they run in the environment pip installed into. The `CAT_*_ui` helpers and `CAT_VolDiff` use the `python3` on `PATH`; `run_with_env.sh` and `activate_env.sh` need `env/`.

> **Installed usage:** after `pip install` (or the bash bootstrapper), these
> entry points are placed into the environment's `bin/` directory — put that on
> your `PATH` and call them directly (`T1Prep`, `PyCAT`, `t1prep-gui`, `T1Prep_gui`, `t1prep-run`,
> `CAT_SurfView`, `CAT_VolView`, `CAT_PlotHistogram`, `CAT_PlotBoxplot`,
> `t1prep-download-models`, `t1prep-make-apps`, `t1prep-bbreg`, `CAT_VolDiff`,
> `CAT_GrepJson`, the `CAT_*_ui` helpers, `parallelize` and the longitudinal scripts). The
> `./scripts/<name>` form shown below is the source-tree/dev fallback; the
> `scripts/` folder itself does not need to be on `PATH`.

---

## Command-line conventions

The tools T1Prep ships answer the same way, with `CAT_VolView` as the template
(the bootstrap helpers `install.sh`, `activate_env.sh` and `run_with_env.sh` and
the dev scripts `qa_calibrate.py` and `mem_probe.py` do not; `install.sh` called
bare asks its questions and installs, and takes no option but `--help`; the release check
`check_release_assets.py` answers `--help` and `--version`, but called bare it
checks, like `t1prep-download-models`, whose downloads it checks):

| You type | You get |
|----------|---------|
| nothing at all | the synopsis — the command line plus an overview of the options |
| `--help` | the full description |
| `--version` | the T1Prep release the script belongs to |

Options are spelled with two dashes. Single-dash spellings some scripts used
before (`parallelize -p`, `CAT_VolDiff -s`, `CAT_SurfView -overlay`, `-h`,
`-v`) are still accepted so existing command lines keep working, but they are
no longer listed. The shared implementation is `print_usage` / `print_version`
in [`T1Prep_utils.sh`](#t1prep_utilssh) for the bash scripts and
`src/t1prep/cli_help.py` for the Python ones.

---

## Table of Contents

- [Command-line conventions](#command-line-conventions)
- [Main Pipeline](#main-pipeline)
- [Environment & Installation](#environment--installation)
- [Longitudinal Processing](#longitudinal-processing)
- [Evaluation](#evaluation)
- [CAT Surface & Volume Tools](#cat-surface--volume-tools)
- [Release](#release)
- [Internal Utilities](#internal-utilities)

---

## Main Pipeline

### `T1Prep`

The primary CLI entry point for the entire T1Prep pipeline. It performs preprocessing, segmentation, and cortical surface reconstruction on T1-weighted MRI images. The script itself sets up the environment of a source checkout, reads the defaults file and the options and distributes a batch over several jobs (`--multi`); each image is processed by the Python module `t1prep.t1prep`, which `t1prep-run` calls as well.

```bash
# Show all available options
T1Prep --help

# Process a single file
T1Prep --out-dir /tmp/out sub-01_T1w.nii.gz

# Batch process with automatic parallelization
T1Prep --multi -1 --out-dir /tmp/out *.nii.gz

# Segmentation only (no surface estimation)
T1Prep --no-surf sub-01_T1w.nii.gz

# Fast mode (no spherical registration, pial/white surfaces, modulated maps and atlases)
T1Prep --fast sub-01_T1w.nii.gz
```

**Key features:**
- Bias-field correction, skull-stripping, tissue segmentation, lesion detection
- Cortical surface reconstruction and thickness estimation
- Automatic parallelization across multiple files (`--multi`)
- Supports both CAT-style and BIDS derivatives naming (`--bids`)
- Configurable via `T1Prep_defaults.txt`

### `PyCAT`

A symbolic link to `T1Prep` — same script, same options, same behaviour. The only
difference is the startup banner: `logo()` in `T1Prep_utils.sh` checks
`basename "$0"` and prints the PyCAT wordmark instead of the T1Prep one.

```bash
PyCAT --out-dir /tmp/out sub-01_T1w.nii.gz   # identical to the T1Prep call above
```

`setuptools` dereferences the symlink at build time, so an installed environment
gets `bin/PyCAT` as a second copy of the orchestrator; the `$0` dispatch keeps
the banner correct either way.

### `T1Prep_gui`

Opens the T1Prep launcher (choose images and options, run the pipeline, browse
the results) from the source tree (installed: `t1prep-gui`, or under this
script's name `T1Prep_gui`). The arguments are those of `t1prep-gui`.

```bash
# Open the window
./scripts/T1Prep_gui

# With these images in the table
./scripts/T1Prep_gui sub-01_T1w.nii.gz sub-02_T1w.nii.gz

# Results into one folder instead of next to each image
./scripts/T1Prep_gui --out-dir /data/results /data/study/*.nii

# Browse the results of an earlier run
./scripts/T1Prep_gui /data/results
```

**Python discovery:** shared with the longitudinal wrappers
(`activate_t1prep_env` in `T1Prep_utils.sh`): `src/` goes first on
`PYTHONPATH`, `env/` is activated when it exists, otherwise the first
interpreter with T1Prep's requirements is used; `$T1PREP_PYTHON` overrides
both. The launcher's code comes from the checkout, but its jobs run the `T1Prep`
that comes first on `PATH` (the checkout's `scripts/T1Prep` only when there is
none), and the form starts from that T1Prep's defaults file.

---

## Environment & Installation

### `install.sh`

Bash bootstrapper that downloads a T1Prep release tarball from GitHub,
extracts it to a chosen directory, and runs `scripts/T1Prep --install`
to create a managed virtual environment.  Useful for users who want the
full source tree (development, the tests, the evaluation tools).

> **For most Python users, `pip install T1Prep` is simpler** — it pulls
> the same package from PyPI without a source checkout and handles
> versioning via standard pip specifiers.  Use `install.sh` only if you need
> the source tree: `pip install T1Prep` puts the same `T1Prep` orchestrator
> and helper scripts into the environment's `bin/`.

```bash
# Interactive installation
bash scripts/install.sh

# Without the prompts and without a terminal (CI, Docker): all three variables
T1PREP_VERSION=latest T1PREP_INSTALL_DIR=/opt/T1Prep T1PREP_PYTHON=python3.12 bash scripts/install.sh
```

**Environment overrides:**
- `REPO_OWNER` — GitHub owner (default: `ChristianGaser`)
- `REPO_NAME` — Repository name (default: `T1Prep`)
- `T1PREP_INSTALL_DIR` — Skip directory prompt
- `T1PREP_VERSION` — Skip version prompt (e.g., `v0.11.0` or `latest`)
- `T1PREP_PYTHON` — Skip the Python prompt (interpreter to install into, Python 3.9-3.14)

### `activate_env.sh`

Sources the T1Prep virtual environment. Intended to be **sourced** (not executed) in your current shell.

```bash
source scripts/activate_env.sh
```

### `run_with_env.sh`

Runs a Python script file with the project virtual environment (`env/`) activated; it stops when there is no `env/`. Modules that use relative imports, such as `t1prep.segment`, cannot be run as files: use `python -m` for those.

```bash
# Run a script of the checkout
./scripts/run_with_env.sh scripts/qa_calibrate.py /path/to/BWP/*.nii.gz /path/to/BWP/mri/p0*.nii

# Run the viewers from a source checkout
./scripts/run_with_env.sh src/t1prep/gui/cat_surf_view.py --help
./scripts/run_with_env.sh src/t1prep/gui/cat_vol_view.py --help
```

---

## Longitudinal Processing

### `process_longitudinal.sh`

Batch helper for longitudinal studies. Groups time-point scans by subject, runs inverse-consistent rigid realignment, optionally estimates the non-linear between-scan change, then invokes T1Prep on each time point.

`--long-model` selects the model, following CAT12's naming:

| model | what it does |
|---|---|
| `plasticity` (default) | Rigid realignment only. Assumes the anatomy itself is unchanged between scans; appropriate for short intervals. |
| `ageing` | Rigid realignment, then one small low-dimensional diffeomorphic deformation per time point towards an unbiased subject average, then Jacobian modulation into MNI (`mwmwp1r<name>`). Adds a few seconds per subject, and forces `--p` so the native segmentations exist. After the modulation, the warp stage's `<stem>_desc-longLogJacobian` and `<stem>_desc-longDisplacement` and the forced `p1`/`p2` maps are removed unless `--debug` is given, which also writes `longitudinal_average.nii[.gz]`. |
| `both` | Saves both models, as CAT12's "detect both models" option does: `mwmwp1r<name>` for ageing and `mwp1r<name>` for plasticity, using CAT12's own names. The `r` marks the realigned input, which keeps both distinct from T1Prep's cross-sectional `mwp1<name>` in the same folder. |

```bash
# Process time points for a single subject
./scripts/process_longitudinal.sh \
    --out-dir /path/to/output \
    /path/to/tp1.nii.gz /path/to/tp2.nii.gz

# Pass extra T1Prep options
./scripts/process_longitudinal.sh \
    --out-dir /path/to/output \
    --t1prep-arg "--no-surf" \
    /path/to/tp1.nii.gz /path/to/tp2.nii.gz

# Ageing model: also estimate the non-linear between-scan change
./scripts/process_longitudinal.sh \
    --out-dir /path/to/output \
    --long-model ageing \
    /path/to/tp1.nii.gz /path/to/tp2.nii.gz

# Dry run (show what would be executed)
./scripts/process_longitudinal.sh --dry-run /path/to/tp1.nii.gz /path/to/tp2.nii.gz
```

**Input modes:**
- **NIfTI files:** Treated as time points for a single subject
- **Text files:** Each file is a time-point list; each line is a subject

**Input layout:** the time points must sit in a plain folder. A BIDS `anat/`
layout is not yet supported by this pipeline: a subject with any time point in an
`anat/` folder is refused before its first step (the realigned copies would land on
top of the inputs, and T1Prep would be handed a directory as `--long-data`).

**Python discovery:** `process_longitudinal.sh` and the three wrappers below
call the tools sitting next to them, so the whole family stays on one version.
`T1Prep_utils.sh` resolves the layout and `activate_t1prep_env` picks the
interpreter: in a source checkout `src/` goes first on `PYTHONPATH` and `env/`
is activated *if it exists*, otherwise the interpreter T1Prep is installed into
is used (an explicit `$T1PREP_PYTHON` wins over both); in an installed tree the
environment pip installed into is already the right one. The T1Prep step itself is the exception -- it needs the managed venv
for its models and heavy dependencies, so a source checkout without `env/` is
reported before the first subject is realigned (`T1Prep --install` creates it).

### `realign_longitudinal.sh`

Wrapper around the Python module `t1prep.realign_longitudinal`. Performs inverse-consistent rigid realignment of longitudinal scans.

```bash
./scripts/realign_longitudinal.sh \
    --inputs scan1.nii.gz scan2.nii.gz \
    --out-dir /path/to/output

# With gradient-based sampling strategy
./scripts/realign_longitudinal.sh \
    --inputs scan1.nii.gz scan2.nii.gz \
    --out-dir /path/to/output \
    --sample-strategy gradient
```

### `warp_longitudinal.sh`

Wrapper around the Python module `t1prep.warp_longitudinal`. Estimates one
small, smooth, diffeomorphic deformation per time point towards an unbiased
subject average -- the non-linear half of CAT12's ageing model, and what
`process_longitudinal.sh --long-model ageing` calls. Run it on volumes that
`realign_longitudinal.sh` has already rigidly aligned.

```bash
./scripts/warp_longitudinal.sh \
    --inputs scan1.nii.gz scan2.nii.gz \
    --out-dir /path/to/output --save-template
```

Per time point it writes `<stem>_desc-longLogJacobian.nii[.gz]`, the log volume
ratio against the subject average -- the map longitudinal VBM runs statistics
on. `--save-displacement` adds the RAS displacement field in mm, and `--apply`
writes the time point resampled onto the average.

Key options: `--use-skullstrip` (estimate from brain-extracted copies, apply to
the originals -- on a real ADNI pair this cut the residual 4.3x and shrank the
driving mask from 44 % to 13 % of the volume), `--control-spacing` (12 mm;
larger is stiffer), `--regularisation` (0.05; 0 disables the membrane prior),
`--resolution` (1.5 mm working grid) and `--max-step-mm`.

### `modulate_longitudinal.sh`

Wrapper around `t1prep.modulate_longitudinal`. Turns the deformations above into
the modulated tissue maps a longitudinal VBM analysis is run on, following
CAT12's longitudinal models. The one deviation from CAT12 is that the subject
average is not segmented; its warp to MNI is stood in for by the mean of the
per-time-point `y_` fields.

Each time point keeps its **own segmentation** and gets its longitudinal
Jacobian applied on top, as CAT12's ageing model does -- so individual anatomy
stays visible. What is shared is the **spatial normalisation**: the mean of the
per-time-point `y_` fields, standing in for the average image's warp to MNI.
That matters on its own, since two independently estimated warps of the same
subject differ by more than the atrophy between the scans.

`--model plasticity` applies only the shared normalisation, writing
`mwp1r<name>`; `--model ageing` (default) adds the longitudinal deformation and
its Jacobian, writing `mwmwp1r<name>`. Both are CAT12's own names.

`--tissue-source shared` instead reuses one tissue map for every time point, so
they differ only by a smooth multiplier. Quieter, but a different estimator from
CAT12's, and it suppresses most of the signal.

```bash
# Let it resolve the filenames from T1Prep's naming table.  --mri-dirs hold
# T1Prep's outputs; --long-dirs hold the warp stage's fields, which the
# pipeline writes beside the realigned volumes (it runs before T1Prep).
./scripts/modulate_longitudinal.sh \
    --mri-dirs  out/mri out/mri \
    --long-dirs data/mri data/mri \
    --names tp1 tp2 \
    --out-dir out/mri [--model plasticity] [--tissue-class WM]
```

In BIDS naming the outputs carry `_desc-long`, with `-modulated` doubled for
the ageing model.

`--modulation nonlinear` divides the affine out to control for head size.

Requires T1Prep to have run with `--p` and `warp_longitudinal.sh` with
`--save-displacement`; `process_longitudinal.sh --long-model ageing` or `both`
arranges both.

---

## Evaluation

### `dice.sh`

Computes Dice-based similarity metrics between a ground truth and a predicted segmentation. Wraps the Python module `t1prep.dice`.

```bash
# Basic usage
./scripts/dice.sh --gt GT.nii.gz --pred PRED.nii.gz

# Soft Dice (for probability/partial-volume maps)
./scripts/dice.sh --gt GT.nii.gz --pred PRED.nii.gz --soft

# Verbose output (one line per label)
./scripts/dice.sh --gt GT.nii.gz --pred PRED.nii.gz --verbose

# Save confusion matrix
./scripts/dice.sh --gt GT.nii.gz --pred PRED.nii.gz --save-conf conf.csv

# Compare voxel-to-voxel, ignoring the NIfTI affines (same shape required)
./scripts/dice.sh --gt GT.nii.gz --pred PRED.nii.gz --no-resample

# Select the interpreter (same flag/env var as T1Prep)
./scripts/dice.sh --python python3.12 --gt GT.nii.gz --pred PRED.nii.gz
```

**Python discovery:** shared with the longitudinal wrappers (`activate_t1prep_env` in `T1Prep_utils.sh`) — `--python <FILE>` / `$T1PREP_PYTHON` override the auto-detected interpreter; in a source checkout the project venv (`env/`) is activated when it exists, otherwise the first interpreter with T1Prep's requirements is used. `t1prep.dice` is imported as part of the package in both layouts, and that import is the dependency check: it needs only numpy, nibabel and scipy (the package imports `cat_surf` and torch on first use), and an interpreter without them gets the missing module and the install command instead of a traceback.

**Output (default):** `[dice_label_1, dice_label_2, ...] generalized_dice, dice_weighted`

**Geometry:** the NIfTI affine (`sform`/`qform`) of both images is honoured. If `--pred` differs from `--gt` in shape, voxel size, orientation or rotation, it is resampled onto the grid of `--gt` — nearest neighbour for label maps, trilinear with `--soft` — and a note is written to stderr. Pass `--no-resample` to disable this and compare voxel-to-voxel.

### `eval_mindboggle.py` → moved

The Mindboggle-101 registration benchmark now lives in
[`evaluation/`](../evaluation/) together with the scripts for the tools it is
compared against (ANTs, CAT12, the affine baseline) and the results. See
[`evaluation/README.md`](../evaluation/README.md).

### `qa_calibrate.py`

Checks the marks of the image quality measures on the BrainWeb Phantom (BWP): the same brain with simulated noise (`pn`) and intensity inhomogeneity (`rf`). The measures and the limits of their marks are CAT-Surface's (`Lib/CAT_ImageQA.c`), which has them from CAT26. The script prints the mean mark at every level beside the one CAT26 aims at (`catQC/cat_tst_qa_bwpmaintest.m`): `pn` 1 to 9 are marks 1 to 5, `rf` 20 to 100 marks 1 to 3.

```bash
# images and their label maps, some seconds each: p0<name>.nii belongs to <name>.nii.gz
python scripts/qa_calibrate.py /data/BWP/BWPC_HC_T1_pn*_rf*.nii.gz /data/BWP/mri/p0*.nii

# the same label map for all images
python scripts/qa_calibrate.py --label truth.nii.gz /data/BWP/BWPC_HC_T1_pn*_rf*.nii.gz

# or the reports of a processed set
python scripts/qa_calibrate.py /data/BWP/report/*.json
```

The levels come from the file names (e.g. `BWPC_HC_T1_pn3_rf040pA_vx100x100x100`). CAT26 set the limits on images of 1 mm and with coarser voxels together. Coarser voxels hold less noise, so images of 1 mm alone get worse marks for noise than the levels say.

### `mem_probe.py`

Per-stage time and memory probe of the volume pipeline, a development tool: it runs `t1prep.segment` on an image and reports which stage drives the memory peak.

```bash
PYTHONPATH=src python scripts/mem_probe.py T1.nii.gz [--gpu] [segment.py options]
```

---

## CAT Surface & Volume Tools

These scripts wrap the CAT-Surface tools as the `cat-surf` Python package exposes them (`cat_surf.cli`, the package the main pipeline uses too) for post-processing tasks (surface parameters, resampling, ROI extraction, volume smoothing, volume differences). T1Prep ships no compiled binaries. They support batch processing with built-in parallelization via `parallelize`.

### `make_macos_apps.sh`

Builds macOS application bundles for the two viewers, so they can be started from the Dock,
Spotlight or Finder instead of a terminal. The script is a thin wrapper around the
installed `t1prep-make-apps` command (`src/t1prep/gui/make_apps.py`); it uses that entry
point when it is on `PATH`, otherwise the project venv, otherwise plain `python3` — the
implementation needs nothing but the standard library.

```bash
t1prep-make-apps                          # installed: /Applications or ~/Applications
./scripts/make_macos_apps.sh              # same, from a source checkout
t1prep-make-apps --out-dir ~/Desktop --bin-dir /path/to/env/bin --set-default
```

**They also appear on their own:** the first interactive start of `CAT_SurfView` or
`CAT_VolView` on macOS creates the bundles if none exist yet, so `pip install` plus one run
is enough. `T1PREP_NO_APPS=1` switches that off, and batch runs (`--screenshot`,
`--output`) never do it. There is no hook in `pip install` itself — wheels have no
post-install step, and files placed outside the environment could not be removed by
`pip uninstall`.

The bundles are thin: each one only launches the installed `CAT_SurfView` / `CAT_VolView`
entry point, so they follow every update of that installation (and stop working if it is
removed). Double-clicking an app asks for a file; dropping files on its icon, or *Open
With* in Finder, opens them directly. The T1Prep logo is used as icon when macOS can
render it.

**File types.** Finder routes documents by Uniform Type Identifier, not by extension, so
the bundles declare them: `CAT_VolView` imports the system type `gov.nih.nifti-1` (`.nii`)
and `CAT_SurfView` exports its own for `.gii` and `.annot`, which nothing else on macOS
declares. `.mnc` and `.mha/.mhd` are registered by extension only.

**`.nii.gz` is a special case:** macOS looks at the last extension only, so such a file is
a gzip archive (`org.gnu.gnu-zip-archive`). `CAT_VolView` registers for that type as an
*alternate* handler — it appears under *Open With* for `.nii.gz` without claiming every
`.gz` file on the system.

**Always open with the viewer.** Which app owns a type is a user setting. Either select a
file in Finder, press ⌘I, pick the app under *Open with* and click *Change All…* (once for
`.nii`, once for `.nii.gz`), or install [duti](https://github.com/moretension/duti)
(`brew install duti`) and re-run the script with `--set-default`, which sets the defaults for you.
The apps also have to live where Launch Services looks — `/Applications` or
`~/Applications`; the script registers them with `lsregister` either way.

**When an app does not start.** Finder throws away whatever the program prints, so the
bundle puts the reason in a dialog and the whole report in `~/Library/Logs/T1Prep/<name>.log`
— check there first. The bundles point at the interpreter and the package of the
environment they were built from, so re-run the script after moving or reinstalling that
environment.

### `CAT_SurfView` / `CAT_VolView`

The two viewers (PySide6/VTK) are installed as console scripts, not as wrappers in this
folder. From a source checkout they run through the environment wrapper:

```bash
scripts/run_with_env.sh src/t1prep/gui/cat_surf_view.py lh.central.gii
scripts/run_with_env.sh src/t1prep/gui/cat_vol_view.py T1.nii.gz
```

What they can do — overlays, atlases, cluster tables, montages, batch figures — is
documented in **[docs/viewers.md](../docs/viewers.md)**.

### `CAT_SurfParameters_ui`

Computes curvature-based surface parameters (curvature, fractal dimension, surface area, sulcus depth) from surface mesh files. Uses `cat_surf.cli.surf_curvature`, `surf_fractal_dimension`, `surf_area`, `surf_ratio` and `surf_sulcus_depth`.

```bash
./scripts/CAT_SurfParameters_ui [options] <surface_file> [<surface_file> ...]
```

- Automatically processes both hemispheres when given a `lh.*` file
- Supports GIfTI (`.gii`) and OBJ (`.obj`) input formats
- Output: text files or GIfTI (with `--gifti` flag)
- Without a measure option it computes gyrification (`--gy`, the absolute mean curvature)

### `CAT_SurfResampleMulti_ui`

Resamples surface data to a target sphere (default: 32k), with optional smoothing (via `cat_surf.cli.surf_resample_multi`).

```bash
# Resample and smooth (default FWHM=12)
./scripts/CAT_SurfResampleMulti_ui surf/lh.thickness.sub-01

# Custom smoothing kernel
./scripts/CAT_SurfResampleMulti_ui --fwhm 20 surf/lh.thickness.sub-01

# 4k mesh, into a folder of its own (created if missing)
./scripts/CAT_SurfResampleMulti_ui --res 4k --out resampled surf/lh.thickness.sub-01
```

- Input: left hemisphere value files as T1Prep names them, `lh.<measure>.<name>`;
  `lh.central.<name>.gii`, `lh.sphere.reg.<name>.gii` and the right hemisphere
  files are derived from that name and have to lie next to it
- Output: combined GIfTI with resampled LH (+RH) values

### `CAT_Surf2ROIMulti_ui`

Extracts ROI-wise values from surface data using atlas parcellations (via `cat_surf.cli.surf2roi_multi`).

```bash
# Default atlases (aparc_DK40, aparc_a2009s)
./scripts/CAT_Surf2ROIMulti_ui surf/lh.thickness.sub-01

# Custom atlas
./scripts/CAT_Surf2ROIMulti_ui --annot "'aparc_DK40.freesurfer'" surf/lh.thickness.sub-01
```

- Input: left hemisphere value files, `lh.<measure>.<name>` (sphere.reg and right hemisphere auto-derived)
- Output: one ROI table (JSON) per input file and atlas; for an input in a `surf` folder in the `label` folder next to it, otherwise next to the input, or in the folder given with `--out`
- Exit status (all `CAT_*_ui` helpers): 1 when a file could not be processed, 0 only when every output was written

### `CAT_VolSmooth_ui`

Smooths volumetric NIfTI data with a Gaussian kernel (via `cat_surf.cli.vol_smooth`).

```bash
# Default FWHM=6mm
./scripts/CAT_VolSmooth_ui volume.nii.gz

# Custom smoothing kernel
./scripts/CAT_VolSmooth_ui --fwhm 8 volume.nii.gz
```

### `CAT_VolDiff`

Voxel-wise difference of volumes, the volume counterpart of CAT12's
`cat_stat_diff.m` (via `cat_surf.cli.vol_calc`). Within a
subject the first image is the reference; every further image `j` gives
`image_j - image_1`, written next to `image_j` as `diff_<name>`.

```bash
# One subject: tp2 - tp1 and tp3 - tp1 -> diff_tp2.nii, diff_tp3.nii
./scripts/CAT_VolDiff tp1.nii tp2.nii tp3.nii

# Several subjects (--subject per subject), relative differences in percent
# (200*(i2-i1)/(i1+i2) -> diffrel_<name>) after global mean normalisation
./scripts/CAT_VolDiff --rel --glob --subject s1_tp1.nii s1_tp2.nii --subject s2_tp1.nii s2_tp2.nii
```

- Input: NIfTI volumes; the images of a subject must share one grid (no reslicing)
- Output: float32 `diff_*` / `diffrel_*` volumes

### `CAT_PlotHistogram`

Histogram of one or more volumes, surfaces or text files — the Python
counterpart of CAT12's `cat_plot_histogram.m`. Like the viewers it is
installed as a console script, not as a wrapper in this folder; from a source
checkout run it as a module:

```bash
CAT_PlotHistogram mwp1*.nii.gz                      # installed
python -m t1prep.plot_histogram mwp1*.nii.gz        # source checkout
```

The fitted curves, the palettes and the statistics it prints are documented in
**[docs/tools.md](../docs/tools.md)**.

### `CAT_PlotBoxplot`

Box and violin plots of the same inputs — the Python counterpart of CAT12's
`cat_plot_boxplot.m`. It is a console script too; from a source checkout run
it as a module:

```bash
CAT_PlotBoxplot --style violin lh.thickness.*                  # installed
python -m t1prep.plot_boxplot --style violin lh.thickness.*    # source checkout
```

The styles, the statistics and the outlier listing are documented in
**[docs/tools.md](../docs/tools.md)**.

### `CAT_GrepJson`

Extracts specific fields from T1Prep JSON report files (`report/log_<name>.json`, written during processing). Needs `jq`.

```bash
# Extract total intracranial volume
./scripts/CAT_GrepJson --field subjectmeasures.vol_TIV report/log_*.json

# Save output to file
./scripts/CAT_GrepJson --field subjectmeasures.vol_abs_CGW --out volumes.txt report/log_*.json
```

**Common field names:**
| Field | Description |
|-------|-------------|
| `subjectmeasures.vol_TIV` | Total intracranial volume |
| `subjectmeasures.vol_abs_CGW` | Absolute tissue volumes [CSF, GM, WM+WMH] |
| `subjectmeasures.vol_rel_CGW` | Relative volumes [CSF, GM, WM+WMH] / TIV |
| `subjectmeasures.vol_WMH` | WMH volume in mL |
| `subjectmeasures.vol_rel_WMH` | WMH volume relative to WM |
| `qualitymeasures` | All quality measures |

---

## Release

### `check_release_assets.py`

The release preflight. The wheel leaves out what is too large for PyPI, and an
installed T1Prep downloads it from GitHub releases of their own: the templates
and atlases (the archives of the [CAT-Templates](https://github.com/ChristianGaser/CAT-Templates)
release that `src/t1prep/data/templates.tsv` pins) and the network weights
(`MODEL_ZIP_URL`, from the release `MODEL_RELEASE` in
`src/t1prep/nn/models.py`). T1Prep 0.9.7 reached PyPI while its templates
release did not exist, so every pip-installed run failed, and so did `docker build`.

The script reads these pins from the checkout and fetches every URL the way
the runtime does (requests, redirects followed). It passes when each URL
answers HTTP 200 and each template archive's SHA-256 is the pinned one; the model
archive (~200 MB) is asked for its status only. `T1PREP_TEMPLATE_URL` and
`T1PREP_MODEL_ZIP_URL` are ignored, since what counts is what a fresh install
downloads.

```bash
make release VERSION=x.y.z              # runs it before it bumps, commits or tags
make release-check                      # the check alone
python scripts/check_release_assets.py  # the same, with this Python
```

It needs numpy and requests, like T1Prep. `make` takes the project venv `env/`
when there is one and `python3` otherwise; `PYTHON=/path/to/python` picks
another. "Publish to PyPI" runs the check before it builds as well, so a
release made in the GitHub web UI is checked too. Publish a templates or
weights release before the code that pins it. Weights are released in this
repository: tag them without a leading `v`, since "Publish to PyPI" builds for
`v` tags.

**Exit status:** 0 when every file is there; 1 otherwise, with each file that
is missing (its HTTP status) or different (its SHA-256) listed under its
release.

### `make_onnx_release.py`

Builds the files of a release with the 21 networks as ONNX files, which
[CAT-Surface](https://github.com/ChristianGaser/CAT-Surface) and CAT run without
Python (`CAT_VolSegment -models`, `CAT_VolSkullstrip`). T1Prep itself does not
download them.

```bash
python scripts/make_onnx_release.py --out-dir DIR   # needs pip install "T1Prep[onnx]"
```

It writes `networks_onnx.tar.gz` (networks, license, README), `networks.tsv` (the
SHA-256 of the archive and of every file, in the format of CAT-Templates) and
`notes.md` (the text of the release), and uploads nothing. Tag the release
`onnx-<YYYY.MM>`, without a leading `v`, and **mark it as a pre-release**:
`install.sh` installs T1Prep from what GitHub calls the latest release, and a
pre-release never is. Needed again only when the networks change
(`MODEL_RELEASE`) or `nn/onnx_graph.py` writes other graphs.

---

## Internal Utilities

These scripts are used internally by the pipeline and typically not called directly by users.

### `T1Prep_utils.sh`

Shared bash utility functions sourced by most other scripts. Provides:
- `print_usage` / `print_version` — The synopsis and the `--version` answer
  every tool shares (see [Command-line conventions](#command-line-conventions))
- `exit_if_empty` — Argument validation
- `check_python_cmd` / `check_python_module` / `check_python_libraries` — Python environment checks
- `activate_t1prep_env` — Interpreter and `PYTHONPATH` for the wrappers of a source checkout
- `run_t1prep_module` — What `realign_`, `warp_` and `modulate_longitudinal.sh` do: the synopsis, or the Python module with all arguments
- `has_python_libraries` / `install_python_libraries` — The source-tree environment `env/`: whether it has the libraries of `requirements.txt`, with a cat-surf as new as it asks for, and installing them and T1Prep into it
- `t1prep_output_folder_from_input` — Where the results of an input go, shared with `process_longitudinal.sh`
- `get_no_processes` — Number of jobs the memory allows
- `logo` — The banner (T1Prep or PyCAT)
- `check_files` — Input file validation
- `filter_arguments` — Argument filtering
- Text formatting constants (`BOLD`, `RED`, `GREEN`, etc.)

### `parallelize`

Generic job parallelization engine. Distributes a list of input files across multiple worker processes, monitors progress, and handles cleanup.

```bash
# Used internally by T1Prep and CAT_ scripts
./scripts/parallelize --processes 4 --command "command_to_run" file1.nii file2.nii ...
```

**Options:**
| Flag | Description |
|------|-------------|
| `--processes N` | Number of parallel jobs |
| `--mem-limit N` | Memory limit per job (GB) |
| `--logdir DIR` | Log directory |
| `--delay N` | Delay (seconds) between job starts |
| `--command CMD` | Command template to execute per file |
| `--bg` | Run in background |
| `--test` | Print the files that would be processed, without running |

**Exit status:** 0 when the command succeeded for every file, 1 when it failed
for at least one (also with a single process); the failed files are then
listed. With `--bg` the jobs are not waited for and the status is 0.

### `progress_bar_multi.sh`

Displays real-time progress bars with ETA for parallel jobs. Supports single-job and multi-job modes with per-job and overall progress tracking.

```bash
# Used internally by parallelize
./scripts/progress_bar_multi.sh <n_jobs> <progress_dir> [width] [label] [--multi]   # overall bar; --multi: one bar per job
./scripts/progress_bar_multi.sh 1 "" <current> <total> [label] [width] [failed]     # single job
```

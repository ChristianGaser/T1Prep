# AGENTS

## Overview
This repository contains **T1Prep**, a Python-based pipeline for preprocessing and segmenting T1-weighted MRI data. The project supports tasks such as bias-field correction, segmentation, lesion detection, cortical surface reconstruction, and integration with CAT12. The code lives in the `src` directory, source-tree/dev helper scripts are in `scripts/`, and the Qt launcher lives in `src/t1prep/gui/` on top of `src/t1prep/launch/`.

Entry points, installed into the environment's `bin/` (the canonical way to run T1Prep; `scripts/` is the source-tree/dev fallback and should not be put on `PATH`):

- `T1Prep`: the command line. Its bash script sets up the environment of a source checkout, reads the defaults file and the options, and distributes a batch (`--multi`); every image is processed by `t1prep.t1prep`
- `PyCAT`: the same script under a second name, with the PyCAT banner
- `t1prep-run`: `t1prep.t1prep` without the bash script, one image after another
- `t1prep-gui` (also `T1Prep_gui`): the launcher
- `CAT_SurfView`, `CAT_VolView`: the viewers
- `CAT_PlotHistogram`, `CAT_PlotBoxplot`, `t1prep-make-apps`, `t1prep-download-models`, `t1prep-bbreg`

What a coding agent needs at hand is in [CLAUDE.md](CLAUDE.md): how to split work, the key commands, and the table of the files to keep in sync.

## Project Structure

```
T1Prep/
├── src/
│   └── t1prep/
│       ├── __init__.py             # Package init; exports run_t1prep etc. on first use (no torch at import)
│       ├── t1prep.py               # The run: every image through both stages; run_t1prep(),
│       │                           # t1prep-run, and what scripts/T1Prep calls
│       ├── cli_help.py             # Shared CLI behaviour: synopsis, --help,
│       │                           # --version, "--" options (see below)
│       ├── segment.py              # Volume pipeline (python -m t1prep.segment): options,
│       │                           # outputs, report
│       ├── _segmentation.py        # The segmentation itself: one call of
│       │                           # cat_surf.vol_segment, and its result in the forms
│       │                           # the outputs need
│       ├── surface_estimation.py   # Surfaces and thickness per hemisphere: one call of
│       │                           # cat_surf.cli.surf_estimate, plus the --fmriprep
│       │                           # extras (python -m t1prep.surface_estimation)
│       ├── templates.py            # Templates and atlases of CAT-Templates: checked
│       │                           # download into the user cache at first use
│       ├── _download.py            # Cache folder, lock, download with progress (shared
│       │                           # with nn/models.py)
│       ├── _atlas.py               # Lookup of templates and atlases
│       ├── _device.py              # Device selection, the lock for work on MPS
│       ├── _conv_chunk.py          # Memory-bounded 3-D convolution (CPU inference)
│       ├── report.py               # JSON report writer
│       ├── bids_derivatives.py     # Sidecars and dataset description for --fmriprep
│       ├── fslr.py                 # Registration of the surfaces to fsLR (--fmriprep)
│       ├── bbreg.py                # BOLD-to-T1w boundary-based registration (t1prep-bbreg)
│       ├── cat_surf/               # Re-export of the cat-surf package as t1prep.cat_surf
│       ├── nn/                     # Neural networks (see "Neural Networks" below)
│       │   ├── weights.py          # safetensors <-> numpy, no framework
│       │   ├── backends/           # Backend base class + registry; torch, tinygrad, onnx
│       │   ├── architectures/      # Registry; unet3d (deepmriprep), linknet3d (deepbet)
│       │   ├── onnx_graph.py       # Architecture + weights -> ONNX model (onnx backend)
│       │   ├── network.py          # Network = architecture + weights + backend
│       │   ├── networks.py         # Networks: loads and runs them for libCAT, by name
│       │   ├── models.py           # The shipped networks: files, download, conversion
│       │   │                       # (t1prep-download-models, with templates.py)
│       │   └── convert.py          # TorchScript/state_dict -> safetensors (+ CLI)
│       ├── _telemetry.py           # Telemetry: opt-out, image counts, crash reports without paths
│       ├── transforms.py           # ITK .txt/.h5 transforms, SPM y_ deformations
│       ├── utils.py                # Shared utilities
│       ├── _names.py               # Data folder and Names.tsv table, without torch (launcher, viewers)
│       ├── metrics.py              # Dice/evaluation metrics + CLI
│       ├── dice.py                 # CLI wrapper for metrics (python -m t1prep.dice)
│       ├── plot_boxplot.py         # Box/violin plots of volumes/surfaces (CAT_PlotBoxplot)
│       ├── plot_histogram.py       # Histograms of volumes/surfaces (CAT_PlotHistogram)
│       ├── realign_longitudinal.py
│       ├── warp_longitudinal.py
│       ├── modulate_longitudinal.py
│       ├── data/                   # Default files, tables, logo
│       │   ├── Names.tsv                       # Output file names, CAT12 and BIDS
│       │   └── templates.tsv                   # Pins the CAT-Templates release: archives,
│       │                                       # files, SHA-256
│       ├── launch/                 # What the launcher knows that is not Qt (no VTK either)
│       │   ├── options.py          # Option table -> form and T1Prep arguments
│       │   ├── progress.py         # Phases, bars and per-image states of a run
│       │   ├── results.py          # Files of a subject, report measures, viewer calls
│       │   └── inputs.py           # Finding the images of a folder
│       ├── gui/                    # PySide6/VTK visualization tools
│       │   ├── launcher.py         # Desktop launcher (t1prep-gui): window, T1Prep and
│       │   │                       # viewer processes; imports no VTK
│       │   ├── launcher_widgets.py # Its table of images, options form, results panel
│       │   ├── theme.py            # Its colours and style sheet
│       │   ├── icons.py            # Its icons, drawn in code (no image files)
│       │   ├── cat_surf_view.py    # Surface viewer (CAT_SurfView): the window
│       │   ├── surf_options.py     # Its command line, presets and defaults file
│       │   ├── surf_files.py       # Which surface files belong together, by name and size
│       │   ├── surf_data.py        # Reading surfaces and values, areas, clusters, borders
│       │   ├── surf_dialogs.py     # Its cluster table and histogram
│       │   ├── cat_vol_view.py     # Orthogonal volume viewer (CAT_VolView),
│       │   │                       # also embedded in CAT_SurfView's --volume window
│       │   ├── vol_data.py         # Reading volumes, their space and values
│       │   ├── montage.py          # Its sheet of slices
│       │   ├── controls.py         # Overlay control panel shared by both viewers
│       │   ├── colormaps.py        # Colormaps and p-value colorbar labels
│       │   ├── vtk_widget.py       # The Qt widget VTK draws into
│       │   ├── viewer_common.py    # Event claiming, drop targets, help, screenshots
│       │   └── make_apps.py        # macOS .app bundles (t1prep-make-apps)
├── scripts/
│   ├── README.md                   # Comprehensive script documentation
│   ├── T1Prep                      # Main CLI entry point (bash; shipped to <venv>/bin)
│   ├── PyCAT -> T1Prep             # Symlink; same CLI, PyCAT banner (logo() switches on $0)
│   ├── T1Prep_gui                  # Launcher dev wrapper (installed: t1prep-gui, T1Prep_gui)
│   ├── activate_env.sh             # Source to activate the venv
│   ├── run_with_env.sh             # Run a Python script file with env/ (needs env/)
│   ├── make_macos_apps.sh          # macOS .app bundles (installed: t1prep-make-apps)
│   ├── install.sh                  # Bash bootstrapper: download release + set up venv
│   #                                 (alternative to `pip install T1Prep` from PyPI)
│   ├── dice.sh                     # Dice similarity metric wrapper
│   ├── qa_calibrate.py             # Check the QA marks on the BrainWeb Phantom
│   ├── mem_probe.py                # Per-stage time and memory probe of the volume pipeline (dev)
│   ├── check_release_assets.py     # Release preflight: the downloads of an install are on GitHub (make release)
│   ├── make_onnx_release.py        # Release files with the networks as ONNX files, for CAT-Surface and CAT
│   ├── process_longitudinal.sh     # Batch longitudinal processing
│   ├── realign_longitudinal.sh     # Longitudinal rigid realignment
│   ├── warp_longitudinal.sh       # Longitudinal low-dimensional non-linear registration
│   ├── modulate_longitudinal.sh   # Longitudinal Jacobian modulation (VBM maps)
│   ├── CAT_GrepJson                # Extract fields from JSON reports
│   ├── CAT_Surf2ROIMulti_ui        # Surface ROI extraction
│   ├── CAT_SurfParameters_ui       # Curvature-based surface parameters
│   ├── CAT_SurfResampleMulti_ui    # Surface resampling & smoothing
│   ├── CAT_VolSmooth_ui            # Volumetric Gaussian smoothing
│   ├── CAT_VolDiff                 # Volume differences (cat_stat_diff via CAT_VolCalc)
│   ├── parallelize                 # Generic job parallelization engine
│   ├── progress_bar_multi.sh       # Multi-job progress bars with ETA
│   └── T1Prep_utils.sh             # Shared bash utility functions (sourced; shipped to <venv>/bin)
├── evaluation/                     # Registration benchmark + simulated-phantom accuracy test
│   ├── tools/                      # eval_mindboggle.py, eval_phantom.py, fit_wmh_calibration.py + competing tools
│   ├── data/subset20.txt           # subjects used for the volume comparison
│   ├── data/phantom/               # 14 simulated T1w + ground-truth labels (mri_simulate)
│   ├── PHANTOM.md                  # phantom metrics, the thickness reference, pinning
│   └── results/                    # README.md (results), RESULTS_long.md, per-arm CSVs, phantom_pinned.json
├── tests/
│   ├── __init__.py
│   └── test_*.py                   # One module per topic, e.g. test_nn.py, test_segmentation.py,
│                                   # test_orchestrator_args.py, test_launch_options.py,
│                                   # test_launch_progress.py, test_launch_results.py,
│                                   # test_launcher_gui.py, test_source_install.py
├── Makefile                        # Build/dev tasks
├── requirements.txt                # pip dependencies
├── pyproject.toml                  # Package metadata and dependencies
├── README.md                       # Landing page: what it is, install, links
├── README_pypi.md                  # The page shown on PyPI
├── README_python.md                # Python API reference (run_t1prep, t1prep.cat_surf)
├── docs/
│   ├── installation.md             # pip, source checkout and its env/, WSL, manual, Docker
│   ├── usage.md                    # Running the pipeline: options, outputs, examples
│   ├── viewers.md                  # CAT_SurfView and CAT_VolView
│   └── tools.md                    # Launcher, plot tools and the post-processing helpers
├── Dockerfile                      # Container build
├── T1Prep_defaults.txt             # Default CLI options
├── CLAUDE.md                       # For coding agents: key commands, files to keep in sync
└── Agents.md                       # This file
```

## File Dependencies and Synchronization

Which files have to change together is listed once, in
[CLAUDE.md](CLAUDE.md#critical-files-to-keep-in-sync). Look there before you change an
option, a default, an entry point, a dependency, the version or a pinned release.

### Core File Relationships

```
scripts/T1Prep (bash: environment of a checkout, defaults file, options)
       |                        --multi: scripts/parallelize starts it again for every
       v calls                  image, first for the volumes, then for the surfaces
src/t1prep/t1prep.py (run_t1prep(), t1prep-run: one image after another)
       |
       v starts as processes of their own
src/t1prep/segment.py, then surface_estimation.py for both hemispheres at once
       |
       v load
templates and atlases of CAT-Templates (t1prep.templates; src/t1prep/data/templates.tsv pins the release)
       |
       v use
cat_surf (Python package: C-extension bindings to the CAT-Surface algorithms)

scripts/CAT_Surf*_ui, scripts/CAT_VolSmooth_ui, scripts/CAT_VolDiff (post-processing helpers)
       |
       v call
cat_surf.cli (Python equivalents of the CAT-Surface command-line tools, in the cat-surf package)

src/t1prep/gui/launcher.py (Qt launcher, `t1prep-gui`)
       |
       v starts as processes of their own
T1Prep, CAT_VolView (--headless for the pictures), CAT_SurfView

src/t1prep/launch/ (option table, run states, result files; no Qt, used by the launcher)
```

## Development Guidelines
- Use Python 3.9 or newer (supports 3.9-3.14).
- Keep functions small and well documented. Include docstrings for public functions.
- Prefer using the utilities provided in `src/t1prep/utils.py` (and related helpers in `src/t1prep/`) when possible.
- Check documentation of functions and add missing documentation.

The commands for running, testing and releasing T1Prep are in
[CLAUDE.md](CLAUDE.md#key-commands); the environment `env/` of a source checkout and the
scripts that use it are described in
[docs/installation.md](docs/installation.md#the-environment-of-a-source-checkout).

## When to Update the Documentation

The README is a landing page: overview, requirements, a one-line install and
links.  Everything else lives in `docs/`, so a change usually belongs there.

Which document a change belongs in is part of the table in
[CLAUDE.md](CLAUDE.md#critical-files-to-keep-in-sync).

**Always update the documentation when:**
1. Adding/removing/changing CLI options in `scripts/T1Prep`
2. Changing the Python API signature in `src/t1prep/t1prep.py`
3. Adding new features or capabilities
4. Changing installation requirements or process
5. Modifying output folder structure or naming conventions
6. Adding/removing dependencies
7. Changing Docker build or run instructions
8. Fixing important bugs that affect user workflow

**Sections to check:**
- **Options** (`docs/usage.md`): `scripts/T1Prep --help` is the full list. `docs/usage.md`
  explains the options that need more than its lines there; what it says must match
- **Python API** (`docs/usage.md`): Must match `run_t1prep()` signature
- **Installation** (`docs/installation.md`): PyPI path (`pip install T1Prep`)
  is primary; the bash bootstrapper (`scripts/install.sh`) is the secondary
  path for users who want the full source tree.  Keep both in sync.
- **Requirements** (`README.md`): Must match `requirements.txt` / `pyproject.toml`

## Command-Line Conventions

Every tool T1Prep ships — the `T1Prep`/`PyCAT` orchestrator, the viewers, the
`CAT_*_ui` wrappers, `CAT_VolDiff`, `parallelize`, the longitudinal scripts —
answers the same way, with `CAT_VolView` as the template:

| You type | You get |
|----------|---------|
| nothing at all | the synopsis — the command line plus an overview of the options — on stderr, exit 1 |
| `--help` | the full description, exit 0 |
| `--version` | `<tool> <T1PREP_VERSION>`, exit 0 |

Options are spelled `--like-this`. The single-dash spellings that predate this
(`CAT_SurfView -overlay`, `CAT_VolDiff -s`, `parallelize -p`, and `-h`/`-v`)
remain valid so existing command lines and scripts keep working; they are
simply no longer listed in the help. `t1prep-gui`, `t1prep-download-models` and
`t1prep-make-apps` (with its wrapper `scripts/make_macos_apps.sh`) are the deliberate exception to
the no-argument rule — called bare they do their job, because that job needs no input file: open
the window, fetch the weights, write the app bundles to /Applications or ~/Applications. So do not
call `t1prep-make-apps` bare just to see its options.

The behaviour lives in one place per language, so a new tool inherits it
rather than re-implementing it:

- **Python** — `src/t1prep/cli_help.py`. Build the parser with its
  `ArgumentParser` instead of `argparse.ArgumentParser`, and call
  `parser.exit_without_arguments(argv)` before `parse_args`. The class hides
  every single-dash spelling from the synopsis and the option list, adds
  `--version`, and makes a failed parse point at `--help`. Pass
  `RawTextHelpFormatter` from the same module for help strings that are
  hand-wrapped and already name their defaults.
- **Bash** — `print_usage` and `print_version` in `scripts/T1Prep_utils.sh`.
  Define a `usage()` that calls
  `print_usage "<synopsis>" "<option line>" …` — an empty argument separates
  groups — and keep the long text in `help()`. `parallelize` and
  `progress_bar_multi.sh` carry local copies of both on purpose: they are
  meant to run without sourcing `T1Prep_utils.sh`.

## Adding New CLI Options

When adding a new CLI option, update these files in order:

1. `scripts/T1Prep`
   - a `case` label in `parse_args()`, and the option in `takes_value()` if it takes a value
   - in `process()`, which passes every setting on: a row in the table of switches
     (`<variable> <option for 1> <option for 0>`), or a `cmd+=(...)` for a value
   - `usage()` and `help()`
2. `src/t1prep/t1prep.py`: the argument in `_build_parser()`, the parameter of
   `run_t1prep()` with its docstring, the field of `Options`, and its use in
   `_segment_cmd()` or `_surface_cmd()`. If a preset changes its default, the preset in
   `_decide()`, in `apply_fast_preset()` or `apply_fmriprep_preset()` of `scripts/T1Prep`,
   and `FAST_PRESET` in `src/t1prep/launch/options.py`
3. `src/t1prep/launch/options.py`: one `Option` in the table if the launcher should offer
   it; the form and the arguments follow from it
4. `T1Prep_defaults.txt`: the default value, if the option has a variable there
5. `docs/usage.md`, and the signature in `README_python.md`

Add the option to `test_the_same_settings` in `tests/test_orchestrator_args.py`: it checks
that `T1Prep` and `t1prep-run` make the same settings of it. `tests/test_launch_options.py`
holds the launcher's table against `parse_args()` and the defaults file.

Give the option a `--` spelling, list it in `usage()` as well as `help()`, and
keep any old single-dash spelling only as a hidden alias.

## Adding New Atlases

Templates and atlases live in [CAT-Templates](https://github.com/ChristianGaser/CAT-Templates).
T1Prep's source checkout uses a checkout of it that lies beside it instead of the download
(`t1prep.templates.root()`; not used, with a warning, if it lacks a file of `templates.tsv`), so
try a new atlas there first:

1. **Volume atlases** go in `templates_MNI152NLin2009cAsym/`
   - Add `<atlas_name>.nii.gz` (the atlas file)
   - Add `<atlas_name>.csv` (the ROI table, `;`-separated; the ROI volumes are read with it, and
     the launcher lists only atlases that have it)
   - Add `<atlas_name>.txt` (description shown as the atlas's tool tip in the launcher)

2. **Surface atlases** go in `atlases_surfaces_32k/`
   - Add `lh.<atlas_name>.annot` and `rh.<atlas_name>.annot`
   - Add `lh.<atlas_name>.txt` (description shown as the atlas's tool tip in the launcher)

3. Add its license to `LICENSES.md`, publish a CAT-Templates release (the steps are in its
   README) and replace `src/t1prep/data/templates.tsv` by the `templates.tsv` of that release.

## Neural Networks

`src/t1prep/nn/` holds the networks T1Prep runs: deepbet's LinkNet3d
(skull-strip) and deepmriprep's Unet3d (one coarse and 18 patch segmentation
models). Each architecture is written once, against the operation table of a
backend; the weights are safetensors files, made once from deepmriprep's
TorchScript archives (`models.prepare_model_files`) and kept in the user
cache, in a folder named after `models.MODEL_RELEASE`. The archives are read
without `torch.jit`, which torch 2.16 removed: `convert.read_torchscript`
unpickles only their weights (a handful of allowed globals) and takes each
module's parameters from its TorchScript code, giving the same `state_dict`
as `torch.jit.load` did (`tests/test_nn.py` checks it wherever torch still
has `torch.jit`). `T1PREP_NN_BACKEND`
(`torch`, default, `tinygrad` or `onnx`) selects the backend: `T1Prep --nn-backend`
and `nn_backend` in the defaults file set it, `t1prep-run`/`run_t1prep` pass
it to `segment.py`; the device follows `T1PREP_DEVICE`. The package
docstring (`nn/__init__.py`) is the map.

MPS computes wrong results, silently, while another process uses the GPU
(see `_device.py`). Every step that computes on MPS therefore runs inside
`_device.gpu_exclusive(device)`, a lock all T1Prep processes share, and
copies its results back to the CPU before the section ends. `nn/networks.py`
does. New code that moves tensors to a
device must do the same.

libCAT runs them: `cat_surf.vol_segment` is the whole segmentation, the function
behind CAT-Surface's `CAT_VolSegment` (`Lib/CAT_Segment.c`), and calls back a
function that evaluates a network (`nn/networks.py`). T1Prep and the CAT-Surface
tools so share one implementation of every stage: denoising, registration,
skull-strip, segmentation, bias correction, dura, blood vessels, LAS, AMAP,
lesions, geodesic shooting and the hemispheres. **A stage is changed in
CAT-Surface, not here.** What T1Prep adds is in `_segmentation.py` (templates,
settings of `--fmriprep`, the forms of the result) and `segment.py` (outputs,
report). The quality of the image and the volumes of atlas regions are libCAT's,
too. Neither imports deepmriprep nor deepbet. Keep the framework (`nn/`) free of
pipeline knowledge.

- **New backend**: subclass `nn.backends.Backend` in a new module of
  `nn/backends/` (implement `load` and `run`, and the operations of `Operations`) and add
  it to `_BACKENDS` there. Add a comparison against torch to `tests/test_nn.py`.
- **ONNX**: the `onnx` backend records an architecture as an ONNX graph
  (`nn/onnx_graph.py`) and runs it with ONNX Runtime on the CPU. Never use ONNX's
  `InstanceNormalization` there: ONNX Runtime's CPU kernel is too inaccurate on
  whole volumes (`tests/test_nn.py::TestOnnxBackend`). An operation added to
  `Operations` needs its node in the recorder as well. `python -m t1prep.nn.onnx_graph
  --out-dir DIR` writes the shipped networks as files, which CAT-Surface's
  `CAT_VolSkullstrip` and `CAT_VolSegment -models` run.
- **New architecture**: write `forward(ops, weights, x)` in a new module of
  `nn/architectures/`, decorate it with `@register(name, signature=...)`, and
  import it at the bottom of `architectures/__init__.py`. Use only the
  backend's operations and arithmetic.
- **Retrained model**: export the `state_dict` with
  `nn.convert.save_state_dict` (or `python -m t1prep.nn.convert model.pth`),
  not with `torch.jit.trace`, and give the file its name from `nn.models.NETWORKS`.
  Ship new weights as the asset of a new GitHub release (published before
  the code release, tag without a leading `v`), set
  `nn.models.MODEL_RELEASE` to its tag (installs then fetch them into a
  folder of their own instead of keeping the old weights, and stop
  converting deepmriprep's archives), and replace the archives in
  `src/t1prep/data/models`, which a source checkout converts before any
  download.
  New weights change every output: re-pin the phantom (`make phantom-pin`).
- **Invariant**: the torch backend must stay bit-identical to the archives
  on CPU and MPS (`tests/test_nn.py::TestAgainstTheArchives`). The code around
  the networks is held against deepbet's and deepmriprep's in CAT-Surface
  (`tests/test_brainnet.c`, references from `tests/brainnet_reference/`). A
  change that breaks either changes T1Prep's results.

## Ignore Rules
- Coding agents should treat any files or folders matched by `.gitignore` as out of scope (do not search, edit, or base decisions on them) unless the user explicitly asks to work with those ignored paths.

## Coding Style
- Follow [PEP 8](https://peps.python.org/pep-0008/) style.
- If available in your environment, format with `black` and verify with `black --check src scripts`.
- If available, lint with `flake8 --select=F src` (or `ruff check --select F src`): unused and undefined names. CI checks `src`, `scripts` and `evaluation` with ruff. The style classes are not enforced; `black` decides the layout of new code.
- Keep indentation at four spaces.
- Provide docstrings for all public functions and classes.
- Keep code clean and readable.
- **What libCAT has, T1Prep calls**: before writing a volume operation in Python, look for it
  in `cat_surf` (`vol_*`), e.g. `vol_box_morph` (dilation, erosion, opening and closing with
  a box: what scipy gives with `generate_binary_structure(3, 3)`, about 25 times faster),
  `vol_dilate_geodesic` (growth inside a region, about 20 times faster) and
  `vol_bspline_sample` (B-spline resampling). Python keeps what libCAT does not do, or
  what its method does better: longitudinal realignment (`realign_longitudinal.py`, a
  joint model of all time points; `CAT_VolRealign` is for head motion in fMRI series).
- Work on MPS needs a lock: see [Neural Networks](#neural-networks).

## Performance Optimization
- For compute-heavy voxel-wise operations, consider PyTorch or libCAT (`cat_surf`; numba was evaluated and rejected).
- Prefer clear, correct implementations first; optimize only when needed and measured.

## Commit Guidance
- Break up work into small, logically separate commits.
- Commit messages use the form `type: short summary` where `type` can be `feat`, `fix`, `docs`, `chore`, etc.
- Reference issues when relevant, e.g. `fix: handle missing atlas path (#12)`.
- Use short (<50 char) summaries and include a blank line before the body.
- Wrap body lines at 80 characters.

**Commit type examples:**
- `feat:` new feature
- `fix:` bug fix
- `docs:` documentation only
- `chore:` maintenance, dependencies
- `refactor:` code restructuring without behavior change
- `test:` adding or fixing tests

## Shell Scripts
- Validate scripts in `scripts/` with `shellcheck` (`-S error` must report nothing).
- Quick syntax check: `bash -n scripts/T1Prep`.

## Programmatic Checks
- Install dependencies via `pip install -r requirements.txt`.
- Run `python -m compileall src` to ensure files compile.
- Run `pytest` from the repository root before submitting (CI runs it on Python 3.9-3.14; the tests put `src/` on `sys.path` themselves).

## Pull Request Guidelines

When creating a PR:
1. Summarize the changes and link to relevant issues.
2. Mention any new dependencies or setup steps.
3. Ensure `python -m compileall src` completed without errors and describe the result in the PR body.
4. Run the linters before a PR is merged: `shellcheck` for the bash scripts and `flake8` (or `ruff`) for Python. The repository is clean at the levels the checklist names (shellcheck errors, the pyflakes class `F` of flake8); the style classes of flake8 (line length and the like) and shellcheck's warnings are not, so there the rule is to add none.

### PR Checklist

- [ ] `python -m compileall src` passes
- [ ] `shellcheck -S error scripts/*.sh scripts/T1Prep scripts/parallelize scripts/CAT_*_ui scripts/CAT_GrepJson` reports nothing, and no new warnings (for shell changes)
- [ ] `flake8 --select=F src` reports nothing (or `ruff check --select F src`)
- [ ] Dependencies synced between `requirements.txt` and `pyproject.toml`
- [ ] README.md updated if user-facing changes
- [ ] Docstrings added for new public functions

## Launcher Development

The Qt launcher (`t1prep-gui`) is the graphical front end of the pipeline.

**Key files:**
- `src/t1prep/launch/options.py` - the option table: labels, defaults, flags
- `src/t1prep/launch/progress.py` - phases, bars and per-image states of a run
- `src/t1prep/launch/results.py` - files of a subject, report measures, viewer calls
- `src/t1prep/launch/inputs.py` - finding the images of a folder
- `src/t1prep/gui/launcher.py` - the window, the T1Prep process, the viewer processes
- `src/t1prep/gui/launcher_widgets.py`, `theme.py`, `icons.py` - table, form, results panel, look (dark only), icons

**When modifying the launcher:**
- An option is one `Option` in the table; the form and the arguments follow from it
- Keep VTK and OpenGL out of it: the viewers draw, each in a process of its own
  (`tests/test_launcher_gui.py` fails when a VTK module gets imported)
- What is not Qt belongs in `src/t1prep/launch/`, where it is tested without a window
- For atlas selections, ensure `.txt` description files exist for the tool tips

## Testing

- Unit tests are in `tests/`
- Run with `pytest` from the repository root
- Test file naming: `test_<module>.py`

## Notes

These instructions are a starting point for contributors. Update this file as the project evolves.

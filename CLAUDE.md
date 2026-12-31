# CLAUDE.md – T1Prep Project

> For full contributor documentation see [Agents.md](Agents.md).

## Sub-Agent Routing Rules

- **Use sub-agents freely:** delegate self-contained work (exploration, research, porting or
  reviewing separate modules, long validation runs) to sub-agents, and run independent ones
  in parallel.
- **Dependencies:** a task that needs another task's output waits for it.
- **Reviews:** `security`, `performance` and `style` checks are independent and may run in
  parallel; merge their findings before changing code.
- **No shared state:** parallel agents never edit the same files or share a build directory --
  give each its own files (or a git worktree) and its own build/scratch directory.

## Background Execution Rules
 
Run in background automatically:
 
- Web research and documentation lookups
- Codebase exploration and analysis
- Security audits and performance profiling
- Any task where results aren't immediately needed
- Research or analysis tasks (not file modifications)
- Results aren't blocking your current work

## Overview

**T1Prep** is a Python-based pipeline for preprocessing and segmenting T1-weighted MRI data (bias-field correction, segmentation, lesion detection, cortical surface reconstruction, CAT12 integration). Code lives in `src/`, helper/dev scripts in `scripts/`, Qt launcher in `src/t1prep/gui/` on top of `src/t1prep/launch/`.

Entry points are installed into the environment's `bin/` (the canonical way to
run T1Prep): `T1Prep` (bash orchestrator), `PyCAT` (symlink to `T1Prep`; same
CLI, PyCAT startup banner), `t1prep-gui` (also `T1Prep_gui`), `t1prep-run` (Python
single-subject), `CAT_SurfView`, `CAT_VolView`, `CAT_PlotHistogram`, `CAT_PlotBoxplot`, `t1prep-make-apps`, `t1prep-download-models`, `t1prep-bbreg`. The
`scripts/` folder
is a source-tree/dev fallback and should not be put on `PATH`.

## Key Commands

```bash
# CLI (from <venv>/bin on PATH; or ./scripts/T1Prep in a source checkout)
T1Prep --help
T1Prep --out-dir /tmp/out file.nii.gz

# Python API
from t1prep import run_t1prep

# Desktop launcher (Qt): images, options, run, results
t1prep-gui


# Sanity check
python -m compileall src

# Release: the templates and model zip an install downloads must be on GitHub
# as pinned (scripts/check_release_assets.py), then bump, commit, tag
make release-check
make release VERSION=x.y.z

# Tests
pytest

# Voxel-wise volume differences to the first image (cat_stat_diff via CAT_VolCalc)
CAT_VolDiff [--rel] [--glob] tp1.nii.gz tp2.nii.gz

# Check the marks of the quality measures on the BrainWeb Phantom
python scripts/qa_calibrate.py /path/to/BWP/*.nii.gz /path/to/BWP/mri/p0*.nii

# Networks (src/t1prep/nn): backend per run, export (re)trained weights as safetensors
T1Prep --nn-backend tinygrad ...          # default torch (nn_backend in the defaults file, T1PREP_NN_BACKEND); tinygrad, onnx (CPU only): pip install 'T1Prep[tinygrad]' or 'T1Prep[onnx]'
python -m t1prep.nn.convert model.pth --out-dir DIR
python -m t1prep.nn.onnx_graph --out-dir DIR   # the networks as ONNX files, for CAT-Surface's CAT_VolSkullstrip and CAT_VolSegment -models
python scripts/make_onnx_release.py --out-dir DIR   # the files of their GitHub release (tag onnx-<YYYY.MM>, as a pre-release)

# Histogram of volumes, surfaces or text data (CAT12's cat_plot_histogram.m)
CAT_PlotHistogram [--dist kernel|gaussian_kde|none|normal|...] [--mean] [--ridgeline] [--save PREFIX] file...

# Box and violin plots of the same inputs (CAT12's cat_plot_boxplot.m)
CAT_PlotBoxplot [--style box|violin|violinbox|density|jitter] [--notch] [--columns] [--list-outliers] [--save FILE] file...

# Longitudinal: rigid realignment, then the low-dimensional ageing deformation
./scripts/process_longitudinal.sh --long-model ageing tp1.nii.gz tp2.nii.gz
./scripts/warp_longitudinal.sh --inputs tp1.nii.gz tp2.nii.gz --out-dir DIR
./scripts/modulate_longitudinal.sh --mri-dirs D1 D2 --names tp1 tp2 --out-dir DIR

# Score the spherical registration against the Mindboggle-101 manual labels
python evaluation/tools/eval_mindboggle.py project --mindboggle DIR... --t1prep DIR --work DIR
python evaluation/tools/eval_mindboggle.py dice --work DIR --protocol both

# Accuracy against the simulated phantom (manual, ~15 min): run, then check the pins
# (the make targets go through scripts/run_with_env.sh and need the project venv env/)
make phantom                     # = eval_phantom.py run + check in /tmp/T1Prep_phantom
make phantom-check PHANTOM_DIR=DIR
make phantom-pin                 # re-pin after an intended change (two devices, ~30 min)
make phantom-wmh                 # WMH over the 14 simulations in evaluation/data/phantom (~1 h)
python evaluation/tools/fit_wmh_calibration.py fit --work DIR  # refit the constants of CAT-Surface's Lib/CAT_Lesions.c (after dump)
```

## Environment

The wrapper scripts of a source checkout. `activate_env.sh` and `run_with_env.sh`
activate the project venv `env/` and stop when there is none (`scripts/T1Prep
--install` creates it); `T1Prep_gui`, `dice.sh` and the longitudinal wrappers also
work without it, on the first interpreter that has T1Prep's requirements
(`$T1PREP_PYTHON` picks one):

| Script | Purpose |
|--------|---------|
| `scripts/activate_env.sh` | Activate venv manually |
| `scripts/run_with_env.sh <script>` | Run a Python script file with `env/` (not modules with relative imports such as `t1prep.segment`: use `python -m`) |
| `scripts/run_with_env.sh src/t1prep/gui/cat_surf_view.py` | Surface viewer from a checkout (installed: `CAT_SurfView`) |
| `scripts/run_with_env.sh src/t1prep/gui/cat_vol_view.py` | Volume viewer from a checkout (installed: `CAT_VolView`) |
| `scripts/make_macos_apps.sh` | Build macOS `.app` bundles (installed: `t1prep-make-apps`) |
| `scripts/T1Prep_gui` | Launcher from a checkout (installed: `t1prep-gui`, `T1Prep_gui`) |

See [ENVIRONMENT_USAGE.md](ENVIRONMENT_USAGE.md) for details.

## Critical: Files to Keep in Sync

| When you change… | Also update… |
|------------------|--------------|
| `requirements.txt` | `pyproject.toml` → `[project.dependencies]` |
| `pyproject.toml` dependencies | `requirements.txt` |
| CLI options in `scripts/T1Prep` | `src/t1prep/t1prep.py`, `src/t1prep/launch/options.py` (the launcher's form; `tests/test_launch_options.py` holds it against `parse_args`), `T1Prep_defaults.txt`, `docs/usage.md` |
| `[project.scripts]` / `script-files` entry points in `pyproject.toml` | `README.md`, `README_pypi.md`, `docs/installation.md`, `docs/tools.md`, `scripts/README.md`, `scripts/install.sh`, `Agents.md`, `CLAUDE.md` |
| `src/t1prep/t1prep.py` API | `docs/usage.md` → Python API section, `README_python.md` → Signature, `README_pypi.md` → Key parameters |
| Scripts in `scripts/` (add/remove/rename) | `scripts/README.md`, `Agents.md` → Project Structure, `CLAUDE.md` |
| Viewer features or options | `docs/viewers.md` |
| The other GUI tools | `docs/tools.md` |
| Networks, backends or model files (`src/t1prep/nn/`) | `docs/usage.md` → Neural networks, `Agents.md` → Neural Networks; the torch backend must stay bit-identical to the archives (`tests/test_nn.py`) |
| A stage of the segmentation | It is libCAT's (`cat_surf.vol_segment`, `Lib/CAT_Segment.c`): change it in CAT-Surface, release it, then raise `cat-surf>=` in `requirements.txt` and `pyproject.toml`. T1Prep holds only options, outputs and report (`_segmentation.py`, `segment.py`) |
| Installation process | `docs/installation.md`, `README.md`, `README_pypi.md`, `scripts/install.sh` (bash bootstrapper is secondary to `pip install T1Prep`) |
| Docker configuration | `docs/installation.md`, `Dockerfile` |
| Supported Python range | `pyproject.toml` classifiers, `.github/workflows/tests.yml` matrix, `scripts/T1Prep_utils.sh`, `scripts/install.sh`, README badges, `docs/installation.md`, `Agents.md`; new Pythons also need cat-surf wheels (CAT-Surface `cat_surface_cython/pyproject.toml`) |
| Version number | `src/t1prep/__init__.py` is the single source of truth — `pyproject.toml` derives via `setuptools.dynamic`, `scripts/T1Prep_utils.sh` awks it. `make release VERSION=x.y.z` bumps, commits and tags it *before* the GitHub release is created ("Publish to PyPI" refuses a tag that differs from `__version__`; the Dockerfile pin follows a successful publish). It stops first unless every file an install downloads is on GitHub as pinned (`scripts/check_release_assets.py`, run by "Publish to PyPI" too). Also update README badges. |
| Templates or atlases | They live in [CAT-Templates](https://github.com/ChristianGaser/CAT-Templates), shared with CAT-Surface: change them there, build and publish a release (`tools/make_release.py`, its README has the steps), and only then replace `src/t1prep/data/templates.tsv`, which pins it, by the release's `templates.tsv`; `make release-check` confirms the downloads |
| `MODEL_RELEASE` (`src/t1prep/nn/models.py`) | Publish that GitHub release with its files as assets *before* the code release that pins it, tagged without a leading `v` ("Publish to PyPI" builds only `v` tags); `make release-check` confirms the downloads. Never delete `templates-2026.12`: T1Prep up to 0.9.7 downloads from it. New networks also need a new ONNX release for CAT-Surface (`scripts/make_onnx_release.py`): a pre-release, since `scripts/install.sh` installs the latest release |

## Command-Line Conventions

Every tool behaves the same way, with `CAT_VolView` as the template:

| You type | You get |
|----------|---------|
| nothing at all | the synopsis — the command line plus an overview of the options — on stderr, exit 1 |
| `--help` | the full description, exit 0 |
| `--version` | `<tool> <T1PREP_VERSION>`, exit 0 |

Options are spelled `--like-this`. Single-dash spellings that predate this
(`CAT_SurfView -overlay`, `CAT_VolDiff -s`, `parallelize -p`, `-h`, `-v`) stay
valid so existing command lines keep working, but they are hidden from the
help. Three tools are the deliberate exception to the no-argument rule:
`t1prep-gui`, `t1prep-download-models` and `t1prep-make-apps` do their job instead
of printing the synopsis (the last one writes app bundles to /Applications or
~/Applications, so do not call it bare to see its options).

The behaviour lives in one place per language — reuse it, do not re-implement:

- **Python** — `src/t1prep/cli_help.py`: use `ArgumentParser` from it instead
  of `argparse.ArgumentParser`, and call `parser.exit_without_arguments(argv)`
  before `parse_args`. It hides the single-dash spellings, adds `--version`,
  and points a failed parse at `--help`.
- **Bash** — `print_usage` and `print_version` in `scripts/T1Prep_utils.sh`:
  define a `usage()` that calls `print_usage "<synopsis>" "<option line>" …`,
  and leave the long text in `help()`. `parallelize` and
  `progress_bar_multi.sh` keep local copies on purpose — they stay standalone.

## Adding New CLI Options (order matters)

1. `scripts/T1Prep`
2. `src/t1prep/t1prep.py` → `run_t1prep()` parameters
3. `src/t1prep/launch/options.py` (one `Option` in the table; the launcher's form and its arguments follow)
4. `T1Prep_defaults.txt`
5. `docs/usage.md`

The option gets a `--` spelling, is listed in `usage()` as well as `help()`,
and keeps any old single-dash spelling only as a hidden alias.

## Adding New Atlases

In a checkout of CAT-Templates beside this one, which T1Prep then uses instead of the download
(`t1prep.templates.root()`; not used, with a warning, if it lacks a file of `templates.tsv`):

- **Volume atlases** → `templates_MNI152NLin2009cAsym/`: add `<name>.nii.gz` + `<name>.csv` (ROI table) + `<name>.txt`
- **Surface atlases** → `atlases_surfaces_32k/`: add `lh.<name>.annot`, `rh.<name>.annot` + `lh.<name>.txt`
- Both: add the license to its `LICENSES.md`, then release it (see the sync table)

## Coding Style

- Docstrings for all public functions and classes
- Format with `black`, lint with `flake8`/`ruff`, check shell scripts with `shellcheck`
- What libCAT has, T1Prep calls: look in `cat_surf` (`vol_*`) before writing a volume
  operation in Python. Python stays where its method can do more, such as
  `realign_longitudinal.py`
- For compute-heavy voxel-wise operations consider PyTorch or libCAT (`cat_surf`; numba was
  evaluated and rejected); optimize only after measuring
- Morphology on the working grid: `utils.box_dilate/box_erode/box_close/box_open` instead
  of `binary_dilation/erosion/closing/opening` with `generate_binary_structure(3, 3)`
  (libCAT `cat_surf.vol_box_morph`, cat-surf >= 1.0.32: ~25x, identical result).
  Region-constrained growth belongs in `cat_surf.vol_dilate_geodesic` (libCAT, 20x)
- B-spline resampling: `cat_surf.vol_bspline_sample`
- MPS work inside `_device.gpu_exclusive(device)`, results back on the CPU before it ends:
  MPS gives silently wrong results while another process uses the GPU (two T1Prep runs
  at once were enough); the lock lets one T1Prep process at a time on it
- Resizing: `_device.interpolate` instead of `F.interpolate` -- under the deterministic
  algorithms `segment.py` enables, torch runs linear modes on CUDA/MPS through a slow
  decomposition (50x on MPS); `tests/test_device.py` fails on a direct call

## Commit Conventions

```
type: short summary (<50 chars)

Body wrapped at 80 chars. Reference issues when relevant.
```

Types: `feat`, `fix`, `docs`, `chore`, `refactor`, `test`

## Ignore Rules

Treat `.gitignore`-matched files as out of scope — do not search, edit, or base decisions on them unless explicitly asked.

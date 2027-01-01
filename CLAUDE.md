# CLAUDE.md – T1Prep Project

> The contributor documentation is [Agents.md](Agents.md). Read the section there before you
> work on something it covers:
> [project structure](Agents.md#project-structure) and how the parts call each other,
> [command-line conventions](Agents.md#command-line-conventions),
> [adding an option](Agents.md#adding-new-cli-options) or [an atlas](Agents.md#adding-new-atlases),
> [neural networks](Agents.md#neural-networks) (also for any work on a GPU),
> [coding style](Agents.md#coding-style), [shell scripts](Agents.md#shell-scripts),
> [the launcher](Agents.md#launcher-development) and
> [documentation](Agents.md#when-to-update-the-documentation).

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

**T1Prep** is a Python-based pipeline for preprocessing and segmenting T1-weighted MRI data (bias-field correction, segmentation, lesion detection, cortical surface reconstruction, CAT12 integration). Code lives in `src/`, helper/dev scripts in `scripts/`, Qt launcher in `src/t1prep/gui/` on top of `src/t1prep/launch/`. The commands it installs are listed in [Agents.md](Agents.md#overview).

## Key Commands

```bash
# CLI (from <venv>/bin on PATH; or ./scripts/T1Prep in a source checkout).  In a checkout
# without env/, read usage() and help() in scripts/T1Prep instead: there --help ends with a
# Y/N prompt offering to build env/, and a run builds it (several GB) without asking
T1Prep --help
T1Prep --out-dir /tmp/out file.nii.gz

# Python API
from t1prep import run_t1prep

# Desktop launcher (Qt): images, options, run, results
t1prep-gui                       # in a checkout: ./scripts/T1Prep_gui

# A script file of the checkout with its environment env/, e.g. a viewer; modules with
# relative imports: PYTHONPATH=src python -m t1prep.segment
./scripts/run_with_env.sh src/t1prep/gui/cat_surf_view.py lh.central.gii

# Sanity check
python -m compileall src

# Release: the templates and model zip an install downloads must be on GitHub
# as pinned (scripts/check_release_assets.py), then bump, commit, tag
make release-check
make release VERSION=x.y.z

# Tests and the checks of CI and of a pull request (Agents.md: PR Checklist)
pytest
ruff check --select F src scripts scripts/CAT_VolDiff evaluation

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

## Critical: Files to Keep in Sync

| When you change... | Also update... |
|--------------------|----------------|
| `requirements.txt` | `pyproject.toml` -> `[project.dependencies]`, with the same versions |
| `pyproject.toml` dependencies | `requirements.txt` |
| CLI options in `scripts/T1Prep` | `src/t1prep/t1prep.py`, `src/t1prep/launch/options.py` (the launcher's form), `T1Prep_defaults.txt`, `docs/usage.md`; the steps are in [Agents.md](Agents.md#adding-new-cli-options). `tests/test_orchestrator_args.py` and `tests/test_launch_options.py` hold them against each other |
| Default values and presets | `T1Prep_defaults.txt`, `src/t1prep/t1prep.py`, `src/t1prep/launch/options.py` (same tests) |
| `src/t1prep/t1prep.py` API | `docs/usage.md` -> Python API, `README_python.md` -> Signature, `README_pypi.md` -> Key parameters |
| `[project.scripts]` / `script-files` entry points in `pyproject.toml` | `README.md`, `README_pypi.md`, `docs/installation.md`, `docs/tools.md`, `scripts/README.md`, `scripts/install.sh`, `Agents.md` -> Overview |
| Scripts in `scripts/` (add/remove/rename) | `scripts/README.md`, `Agents.md` -> Project Structure, the commands above |
| Modules in `src/t1prep/` (add/remove/rename) | `Agents.md` -> Project Structure, `README_python.md` -> Package Layout |
| Output structure, file names, examples | `docs/usage.md` |
| Viewer features or options | `docs/viewers.md` |
| The launcher and the other GUI and post-processing tools | `docs/tools.md` |
| What T1Prep *is*, or a new entry point | `README.md` as well: a landing page, the rest is in `docs/` |
| Networks, backends or model files (`src/t1prep/nn/`) | `docs/usage.md` -> Neural networks, `Agents.md` -> Neural Networks; the torch backend must stay bit-identical to the archives (`tests/test_nn.py`) |
| A stage of the segmentation | It is libCAT's (`cat_surf.vol_segment`, `Lib/CAT_Segment.c`): change it in CAT-Surface, release it, then raise `cat-surf>=` in `requirements.txt` and `pyproject.toml`. T1Prep holds only options, outputs and report (`_segmentation.py`, `segment.py`) |
| Installation process | `docs/installation.md`, `README.md` (the one-line quick start), `README_pypi.md`, `pyproject.toml`, `scripts/install.sh` (bash bootstrapper is secondary to `pip install T1Prep`) |
| Docker configuration | `docs/installation.md` -> Docker, `Dockerfile` |
| Supported Python range | `pyproject.toml` classifiers, `.github/workflows/tests.yml` matrix, `scripts/T1Prep_utils.sh`, `scripts/install.sh`, README badges, `docs/installation.md`, `Agents.md`; new Pythons also need cat-surf wheels (CAT-Surface `cat_surface_cython/pyproject.toml`) |
| Version number | `src/t1prep/__init__.py` is the single source of truth: `pyproject.toml` derives it via `setuptools.dynamic`, `scripts/T1Prep_utils.sh` awks it. `make release VERSION=x.y.z` bumps, commits and tags it *before* the GitHub release is created ("Publish to PyPI" refuses a tag that differs from `__version__`; the Dockerfile pin follows a successful publish). It stops first unless every file an install downloads is on GitHub as pinned (`scripts/check_release_assets.py`, run by "Publish to PyPI" too). Also update the versions in the examples of `docs/installation.md` and `scripts/README.md` |
| Templates or atlases | They live in [CAT-Templates](https://github.com/ChristianGaser/CAT-Templates), shared with CAT-Surface: change them there, build and publish a release (`tools/make_release.py`, its README has the steps), and only then replace `src/t1prep/data/templates.tsv`, which pins it, by the release's `templates.tsv`; `make release-check` confirms the downloads |
| `MODEL_RELEASE` (`src/t1prep/nn/models.py`) | Publish that GitHub release with its files as assets *before* the code release that pins it, tagged without a leading `v` ("Publish to PyPI" builds only `v` tags); `make release-check` confirms the downloads. Never delete `templates-2026.12`: T1Prep up to 0.9.7 downloads from it. New networks also need a new ONNX release for CAT-Surface (`scripts/make_onnx_release.py`): a pre-release, since `scripts/install.sh` installs the latest release |

## Commit Conventions

```
type: short summary (<50 chars)

Body wrapped at 80 chars. Reference issues when relevant.
```

Types: `feat`, `fix`, `docs`, `chore`, `refactor`, `test`

## Ignore Rules

Treat `.gitignore`-matched files as out of scope — do not search, edit, or base decisions on them unless explicitly asked.

# Installing T1Prep

T1Prep is a pure-Python package. Pick whichever route suits you: `pip` for an
existing Python, the bootstrapper for a self-contained source tree, WSL on
Windows, or Docker.

- [pip / PyPI](#pip--pypi-recommended-for-python-users)
- [Bash bootstrapper](#bash-bootstrapper-full-source-tree)
- [Windows via WSL](#windows-installation-via-wsl-recommended)
- [Manual installation](#manual-installation)
- [Docker](#docker)
- [The environment of a source checkout](#the-environment-of-a-source-checkout)

Once it is installed, see [usage.md](usage.md) for running it and
[viewers.md](viewers.md) for the viewers. Back to the [README](../README.md).

## Requirements

 [Python 3.9-3.14](https://www.python.org/downloads/) is required (3.10+ recommended). `pip install T1Prep` installs all necessary libraries; in a source checkout `scripts/T1Prep` creates the environment `env/` and installs them the first time it is run, or when called with the flag "--install".

> **Why prefer 3.10+?** Python 3.9 works, but PyTorch publishes no wheels for it after 2.8, so a 3.9 install is pinned to PyTorch 2.8. The GPU (MPS) kernels T1Prep relies on — `max_pool3d_with_indices`, `avg_pool3d` and `grid_sampler_3d` — only arrived in PyTorch 2.9; on 2.8 they silently fall back to the CPU. On Apple Silicon that is worth a measurable amount: one subject takes **3:02 min on Python 3.9 / PyTorch 2.8 versus 2:39 min on Python 3.12 / PyTorch 2.13**. On Linux/CUDA/CPU the two stacks perform the same, so 3.9 is a fine choice there.

---

## pip / PyPI (Recommended for Python users)

If you have Python 3.9–3.14 available (3.10+ recommended), install directly from PyPI:

```bash
# Latest release
python3 -m pip install T1Prep

# Pin a specific version (any PEP 440 spec)
python3 -m pip install "T1Prep==0.11.0"

# Optional: pipx keeps T1Prep isolated in its own venv
pipx install T1Prep

# Optional (Python 3.11+): tinygrad as a second backend for the networks
python3 -m pip install "T1Prep[tinygrad]"

# Optional: ONNX Runtime as a backend, faster than PyTorch on the CPU
python3 -m pip install "T1Prep[onnx]"
```

A backend is selected per run with `T1Prep --nn-backend tinygrad` or `onnx`
(or for every run with `nn_backend='tinygrad'` in the defaults file); see
[Neural networks](usage.md#neural-networks) for when each pays off.

> **Multiple Python versions?** Install with the *exact* interpreter you intend
> to run T1Prep with, e.g. `python3.12 -m pip install T1Prep` (T1Prep requires
> Python 3.9–3.14; a `pip` bound to a Python older than 3.9 will refuse to
> install). On macOS, prefer 3.10+ — a 3.9 install is pinned to PyTorch 2.8 and
> runs slower (see [Requirements](#requirements)).
> T1Prep first tries the interpreter it was installed into, then `python3.14`
> down to `python3.10`, `python3`, `python` and `python3.9` on your `PATH`, and
> keeps the first one that can import `t1prep`. If auto-detection picks the wrong one, point
> it explicitly — either per invocation (`T1Prep --python /path/to/python …`) or
> for the whole session (`export T1PREP_PYTHON=/path/to/python`). Using `pipx`
> or a dedicated venv sidesteps the ambiguity entirely.

Model weights are not bundled with the wheel. On the first run (or ahead of
time with `t1prep-download-models`) T1Prep fetches the TorchScript archives of
deepmriprep's networks from its GitHub release, unless an installed
deepmriprep or an earlier T1Prep already has them, and converts them once into
its own safetensors files (about 120 MB, plus 120 MB for downloaded archives).
They go to your user cache, into a folder named after the model release
(currently `v0.2.0-beta`): `~/Library/Caches/t1prep/models/<release>` on
macOS, `~/.cache/t1prep/models/<release>` on Linux (under `$XDG_CACHE_HOME`
when set), `%LOCALAPPDATA%\t1prep\Cache\models\<release>` on Windows. Every
environment shares that folder, and uninstalling T1Prep leaves it in place:
delete it to free the space. Weights an earlier version kept in deepmriprep's
model folder are no longer loaded from there; they are only read once, to
convert them. `T1PREP_MODEL_DIR` points T1Prep at a folder
of your choice, e.g. a shared one on a cluster.

The templates and atlases are not bundled either. They are kept in a repository
of their own, [CAT-Templates](https://github.com/ChristianGaser/CAT-Templates),
and each T1Prep version uses one release of it. A run downloads the sets it needs
(65 MB for the segmentation, 14 MB more for surfaces, 3 MB for `--fmriprep`),
`t1prep-download-models` all of them (98 MB), each archive checked against a
SHA-256, into a folder named after the release beside the weights:
`~/Library/Caches/t1prep/templates/<release>` on macOS,
`~/.cache/t1prep/templates/<release>` on Linux (under `$XDG_CACHE_HOME` when
set), `%LOCALAPPDATA%\t1prep\Cache\templates\<release>` on Windows.
`T1PREP_TEMPLATE_DIR` points T1Prep at a folder of your choice, and
`T1PREP_TEMPLATE_URL` at another folder to download from (a mirror, or a
`file://` folder). A first run therefore needs the network for the templates as
well as for the weights; on a machine without internet run
`t1prep-download-models` beforehand, or copy the files into
`T1PREP_TEMPLATE_DIR`. A source checkout of T1Prep uses a checkout of
CAT-Templates that lies beside it (`git clone https://github.com/ChristianGaser/CAT-Templates`)
instead of the download, so that a changed template takes effect at once.

The files have [licenses of their own](https://github.com/ChristianGaser/CAT-Templates/blob/main/LICENSES.md),
some for non-commercial use only.

Use it from Python:

```python
from t1prep import run_t1prep
run_t1prep("/path/to/sub-01_T1w.nii.gz")
```

…or from the command line. A `pip install` places every entry point into the
active environment's `bin/` directory, so once that directory is on your `PATH`
the following commands are available:

```bash
T1Prep file.nii.gz                              # main CLI (batch + parallel, --multi)
PyCAT  file.nii.gz                              # same thing, PyCAT banner
t1prep-run --out-dir out/ file.nii.gz           # the same, one image after another, without bash
t1prep-gui                                      # desktop launcher (also: T1Prep_gui)
CAT_SurfView lh.central.gii                     # surface viewer
CAT_VolView T1.nii.gz                           # volume viewer
CAT_PlotHistogram p1*.nii.gz                    # histograms of the inputs
CAT_PlotBoxplot p1*.nii.gz                      # box or violin plots of the inputs
t1prep-download-models                          # fetch the model weights and templates now
t1prep-make-apps                                # macOS: build the viewer .app bundles
t1prep-bbreg --help                             # BOLD-to-T1w registration for fMRIPrep
```

The bash helpers come with it as well: `CAT_VolDiff`, `CAT_VolSmooth_ui`,
`CAT_GrepJson`, the `CAT_Surf*_ui` helpers, `parallelize` and the four
longitudinal scripts (see [tools.md](tools.md) and [usage.md](usage.md)).

> The `T1Prep` command is the bash orchestrator (full features including
> `--multi` batch parallelism); `PyCAT` is the same script under a second name,
> identical in every respect but the startup banner; `t1prep-run` does the same without bash,
> one image after another: no `--multi` and no defaults file. Add the environment's `bin/` to `PATH` and you never need to
> call anything from the source `scripts/` folder.

What to do with them: [usage.md](usage.md) for the pipeline,
[viewers.md](viewers.md) for the viewers, [tools.md](tools.md) for the rest.

## Bash bootstrapper (full source tree)

To install everything (the package, all dependencies, and every entry point)
into a self-contained environment, use the bundled bootstrapper:

```bash
curl -fsSL https://raw.githubusercontent.com/ChristianGaser/T1Prep/refs/heads/main/scripts/install.sh | bash
```

It creates a virtualenv, installs T1Prep into it, and prints the `export PATH`
line to add its `bin/` directory to your shell. After that, run `T1Prep`,
`t1prep-gui`, etc. directly.

The installer will interactively prompt you to:
1. **Select a version**: Latest release, development (main branch), or choose from available releases
2. **Choose installation directory**: Current folder, temporary folder, or custom path
3. **Select a Python interpreter**: if several supported Pythons (3.9–3.14) are
   found, pick which one to install into (the newest is offered as the default;
   3.13 and 3.14 are only offered when they are your `python3` or `python`).
   If only one is found it is used automatically.

#### Non-Interactive Installation
Use environment variables to skip the interactive prompts. They have to be
set for `bash`, the command that runs the installer, not for `curl`:
```bash
# Install latest release to current directory
curl -fsSL https://raw.githubusercontent.com/ChristianGaser/T1Prep/refs/heads/main/scripts/install.sh \
  | T1PREP_VERSION=latest T1PREP_INSTALL_DIR="$PWD/T1Prep" bash

# Install specific version to custom directory
curl -fsSL https://raw.githubusercontent.com/ChristianGaser/T1Prep/refs/heads/main/scripts/install.sh \
  | T1PREP_VERSION=v0.11.0 T1PREP_INSTALL_DIR=/opt/T1Prep bash

# Pin the Python interpreter to install into (skips the Python prompt)
curl -fsSL https://raw.githubusercontent.com/ChristianGaser/T1Prep/refs/heads/main/scripts/install.sh \
  | T1PREP_VERSION=latest T1PREP_INSTALL_DIR="$PWD/T1Prep" T1PREP_PYTHON=python3.12 bash
```

Without `T1PREP_PYTHON` the installer still asks when it finds several
supported Pythons, and it asks before replacing an existing installation.
With all three variables set and no installation to replace it asks nothing
and needs no terminal, so it runs in CI or in a Dockerfile; it opens the
terminal only for a question it actually has. `install.sh --help` prints the
variables and installs nothing.

| Environment Variable | Description |
|---------------------|-------------|
| `T1PREP_VERSION` | Release tag (e.g., `v0.11.0`) or `latest` |
| `T1PREP_INSTALL_DIR` | Absolute path for installation |
| `T1PREP_PYTHON` | Python interpreter to install into (e.g., `python3.12` or an absolute path); must be Python 3.9–3.14 |

## Windows Installation via WSL (Recommended)

T1Prep requires a Linux environment to run. On Windows, we recommend using **Windows Subsystem for Linux (WSL)**, which provides a complete Linux environment with full compatibility.

#### WSL Requirements

| Windows Version | WSL Support |
|-----------------|-------------|
| Windows 11 (all versions) | WSL 2 ✓ |
| Windows 10 version 2004+ (Build 19041+) | WSL 2 ✓ |
| Windows 10 version 1903-1909 | WSL 2 (with manual kernel update) |
| Windows 10 version 1607-1903 | WSL 1 only |
| Windows Server 2019+ | WSL ✓ |

#### Installing WSL and T1Prep

1. **Install WSL** (run PowerShell as Administrator):
   ```powershell
   wsl --install
   ```
   This installs WSL 2 with Ubuntu by default. Restart your computer when prompted.

2. **Open Ubuntu** from the Start menu and complete the initial setup (create username/password).

3. **Install T1Prep** inside WSL (Ubuntu terminal):
   ```bash
   curl -fsSL https://raw.githubusercontent.com/ChristianGaser/T1Prep/main/scripts/install.sh | bash
   ```

4. **Access Windows files** from WSL at `/mnt/c/` (C: drive), `/mnt/d/` (D: drive), etc.:
   ```bash
   # Process a file from your Windows Documents folder
   T1Prep --out-dir /mnt/c/Users/YourName/T1Prep_output /mnt/c/Users/YourName/Documents/scan.nii.gz
   ```

#### Alternative: Docker on Windows

If you prefer not to install WSL directly, you can use Docker Desktop for Windows (which uses WSL 2 internally):

```powershell
docker run --rm -it -v C:\path\to\data:/data t1prep:latest --out-dir /data/out /data/file.nii.gz
```

See the [Docker](#docker) section for build instructions.

## Manual Installation

If you do not want pip to manage the environment for you (e.g. for an
offline or air-gapped setup), you can install the dependencies yourself.

**From PyPI into your own virtualenv:**
```bash
python3.12 -m venv env
source env/bin/activate         # or add env/bin to PATH
pip install T1Prep
```

**From a source checkout (developers):**
```bash
git clone https://github.com/ChristianGaser/T1Prep.git
cd T1Prep
python3.12 -m venv env
source env/bin/activate
pip install -e .                    # editable; tracks local edits
# – or –
pip install -r requirements.txt     # dependencies only (no T1Prep itself)
```

With `pip install -e .` the entry points (`T1Prep`, `PyCAT`, `t1prep-gui`, `T1Prep_gui`, `t1prep-run`,
`CAT_SurfView`, `CAT_VolView`, `CAT_PlotHistogram`, `CAT_PlotBoxplot`,
`t1prep-make-apps`, `t1prep-download-models`, `t1prep-bbreg`) are
placed in `env/bin`. Activating
the venv — or adding `env/bin` to your `PATH` — is all that is needed; the
source `scripts/` folder is only a dev fallback and should not be put on `PATH`.

**Source ZIP plus bash bootstrapper** (kept for parity with older docs):
```bash
unzip T1Prep_$version.zip -d your_installation_folder
./scripts/T1Prep --python python3.12 --install   # creates env/ and installs into it
export PATH="$PWD/env/bin:$PATH"                  # then use T1Prep, t1prep-gui, …
```
`--install` leaves an environment that is already complete as it is;
`--re-install` removes `env/` first and builds it again.

## Docker

A Dockerfile is provided that installs T1Prep from PyPI on top of a slim
Python 3.12 base image. No source checkout is needed — the image is a
pure-Python distribution with the model weights, templates and atlases baked
in at build time, so a container needs no network access on first run.

### Build

**The release pinned in the Dockerfile:**
```bash
curl -fsSL https://raw.githubusercontent.com/ChristianGaser/T1Prep/main/Dockerfile \
  | sudo docker build -t t1prep:latest -
```

**Pinned release:**

```bash
curl -fsSL https://raw.githubusercontent.com/ChristianGaser/T1Prep/main/Dockerfile \
  | sudo docker build \
  --build-arg T1PREP_VERSION=0.11.0 \
  -t t1prep:0.11.0 -
```

The `T1PREP_VERSION` build-arg accepts any PEP 440 version string (no
leading `v`) and is forwarded to `pip install "T1Prep==..."`. Left unset,
the build installs the release pinned in the Dockerfile (`ARG T1PREP_VERSION`,
bumped after each release that has reached PyPI); pass an empty value
(`--build-arg T1PREP_VERSION=`) to install whatever is latest on PyPI.

### Run

Mount your data directory into the container (replace /path/to/data with your folder):

```bash
docker run --rm -it \
  -v /path/to/data:/data \
  --user "$(id -u):$(id -g)" \
  -e HOME=/data \
  t1prep:latest \
  --out-dir /data/out /data/file.nii.gz
```

`--user` runs the container under your own account. It is **required whenever
your host uid is not 1000**: the image drops privileges to a built-in `t1prep`
user with uid 1000, while a bind mount keeps its ownership and permissions from
the host. A mismatched uid cannot traverse your data directory, and because the
resulting `stat` fails T1Prep reports the input as missing:

```text
ERROR: /data/file.nii.gz not found
```

Running as yourself also means the results written to `/data/out` belong to you
instead of to root.

`-e HOME=/data` belongs with it. Under `--user` the container's built-in home is
no longer writable, and several libraries write caches under `$HOME` during a
run. Pointing `HOME` at the mount keeps those writes on your own volume. The
model weights and templates themselves are already in the image, so they are
unaffected. In a variant built without the `t1prep-download-models` step they
are downloaded on first run into `T1PREP_MODEL_DIR` (`/opt/t1prep/models`) and
`T1PREP_TEMPLATE_DIR` (`/opt/t1prep/templates`), which then have to be writable
for the container user, e.g. a mounted volume.

Append `--gpus all` to `docker run` to enable GPU acceleration when available.

### Running other tools

The image's `ENTRYPOINT` is the pipeline without its bash script
(`python -m t1prep.t1prep`, the command `t1prep-run`), so every other tool is reached with
`--entrypoint`. A small shell wrapper keeps the mount and identity flags out of
the way:

```bash
t1() {
  local tool="$1"; shift
  docker run --rm -it \
    -v /path/to/data:/data \
    --user "$(id -u):$(id -g)" \
    -e HOME=/data -w /data \
    --entrypoint "$tool" t1prep:latest "$@"
}
```

`t1 ls /usr/local/bin` lists everything that is installed, and `t1 bash` opens a
shell inside the container.

**Batch processing.** The `T1Prep` bash orchestrator is the full CLI, including
the `--multi` parallelization and the defaults file, which the default entrypoint lacks:

```bash
t1 T1Prep --multi 4 --out-dir /data/out /data/sub-01.nii.gz /data/sub-02.nii.gz
```

`T1Prep` expects an expanded file list, and `--entrypoint` runs the tool
directly without a shell, so a wildcard is *not* expanded on either side of the
container boundary. Let the container's own shell do it:

```bash
t1 bash -c 'T1Prep --multi 4 --out-dir /data/out /data/sub-*.nii.gz'
```

**Longitudinal pipeline.** All four scripts are installed side by side in
`/usr/local/bin` and resolve each other from there:

```bash
t1 process_longitudinal.sh --long-model ageing /data/tp1.nii.gz /data/tp2.nii.gz
t1 warp_longitudinal.sh --inputs /data/tp1.nii.gz /data/tp2.nii.gz --out-dir /data/out
t1 modulate_longitudinal.sh --mri-dirs /data/D1 /data/D2 --names tp1 tp2 --out-dir /data/out
```

`CAT_VolDiff`, `CAT_PlotHistogram`, `CAT_PlotBoxplot`, `t1prep-bbreg`,
`CAT_GrepJson` and the `CAT_*_ui` helpers are reached the same way. The image
has no display, so the two plotters need `--save` there; without it they print
their table and draw nothing.

**The viewers and the launcher do not run in this image.** `CAT_SurfView`,
`CAT_VolView` and `t1prep-gui` are installed as console scripts, but the slim base image carries none of the
OpenGL and Qt platform libraries that PySide6 and VTK need, so the viewers fail
on a missing `libGL.so.1` and the launcher has no display to open a window on. For interactive work, install T1Prep natively on the
machine that has your display and point the viewers at the results.

To render batch figures inside a container instead — both viewers have
display-free modes, see [Viewers](viewers.md) — add the libraries to your own
image:

```dockerfile
RUN apt-get update && apt-get install -y --no-install-recommends \
      libgl1 libgl1-mesa-dri libglib2.0-0 libegl1 libxkbcommon0 \
      libdbus-1-3 libfontconfig1 libx11-6 libxext6 libxrender1 \
 && rm -rf /var/lib/apt/lists/*
```

and run with `-e QT_QPA_PLATFORM=offscreen`. `libgl1-mesa-dri` supplies the
software rasterizer; without it VTK has no way to render off-screen. Expect to
adjust the list — it is a starting point, not a verified minimum.

### Memory & performance

Make sure that the container has at least 10-16 GB of RAM available. If you are using Docker Desktop/WSL2, increase the VM memory in the settings if needed. If you receive an error message stating that there is no space left on the device: /tmp/, you can try the following:
If you obtain an error that no space is left on device: /tmp/ you can try that:
```bash
docker run --rm -it \
  --tmpfs /tmp:rw,exec,nosuid,nodev,size=16g \
  -v /path/to/data:/data \
  --user "$(id -u):$(id -g)" \
  -e HOME=/data \
  t1prep:latest \
  --out-dir /data/out /data/file.nii.gz
```

## The environment of a source checkout

After `pip install T1Prep` the commands lie in the `bin/` of your environment and
need nothing of this section. In a source checkout T1Prep has an environment of its
own, the folder `env/`. `./scripts/T1Prep` creates it the first time it is run, and
`./scripts/T1Prep --install` creates it and stops.

These scripts of the checkout find a Python by themselves:

| Script | Runs | With |
|--------|------|------|
| `scripts/T1Prep`, `scripts/PyCAT` | the pipeline | `env/`, which it creates |
| `scripts/T1Prep_gui` | the launcher (installed: `t1prep-gui`, `T1Prep_gui`) | `env/`, or the first interpreter that has T1Prep's requirements |
| `scripts/dice.sh`, `realign_longitudinal.sh`, `warp_longitudinal.sh`, `modulate_longitudinal.sh` | their Python module | the same |
| `scripts/process_longitudinal.sh` | the three above and the pipeline | `env/`: the pipeline needs it |
| `scripts/run_with_env.sh <script>` | a Python script file | `env/`; stops when there is none |
| `scripts/make_macos_apps.sh` | builds the macOS `.app` bundles (installed: `t1prep-make-apps`) | that command when it is on `PATH`, else `env/`, else `python3` |

`$T1PREP_PYTHON` picks another interpreter for the launcher, `dice.sh` and the
longitudinal scripts.

```bash
# The viewers and other script files of the checkout
./scripts/run_with_env.sh src/t1prep/gui/cat_surf_view.py lh.central.gii
./scripts/run_with_env.sh src/t1prep/gui/cat_vol_view.py T1.nii.gz
./scripts/run_with_env.sh scripts/qa_calibrate.py /path/to/BWP/*.nii.gz /path/to/BWP/mri/p0*.nii

# The launcher, also with images or a folder of results to browse
./scripts/T1Prep_gui sub-01_T1w.nii.gz
```

`run_with_env.sh` changes to the folder of the checkout, so give it absolute paths
for files that lie elsewhere. Modules with relative imports, such as
`t1prep.segment`, are no script files: run them with `python -m` in the activated
environment:

```bash
source scripts/activate_env.sh                 # or: source env/bin/activate
PYTHONPATH=src python -m t1prep.segment --help
python src/t1prep/gui/cat_surf_view.py --help
```

**Which T1Prep runs.** `env/` holds a copy of T1Prep, installed when it was created.
`T1Prep`, `T1Prep_gui`, `dice.sh` and the longitudinal scripts put `src/` of the
checkout before it, and the two viewers and `make_apps.py` started as files do so
too. Any other script that imports `t1prep` gets the copy, unless you set
`PYTHONPATH=src` as above. The jobs the launcher starts run the `T1Prep` that comes
first on `PATH`, and the one of the checkout only when there is none.

**When something is missing:**

| Message | What to do |
|---------|------------|
| `Virtual environment not found: .../env` | `./scripts/T1Prep --install` creates it |
| `ModuleNotFoundError`, e.g. `No module named 'PySide6'` | another Python is running: `which python` and `echo $VIRTUAL_ENV` should name `env/`. If they do, `pip install -r requirements.txt` adds what is missing |
| An error after a `git pull` | `env/` may be older than the checkout. Every run of `./scripts/T1Prep` updates it when its cat-surf is older than `requirements.txt` asks for; `--re-install` builds it anew |

On macOS the installation, `activate_env.sh` and `run_with_env.sh` also remove the
quarantine attribute from files in `env/`, so that Gatekeeper does not block them.

The scripts themselves are described in [scripts/README.md](../scripts/README.md).

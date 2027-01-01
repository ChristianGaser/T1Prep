# Using T1Prep

How to run the pipeline, what it writes and what the options mean. For
installation see [installation.md](installation.md); for the viewers and the
other tools see [viewers.md](viewers.md) and [tools.md](tools.md).

- [Usage](#usage)
- [Command-line conventions](#command-line-conventions)
- [Options](#options)
- [Python API](#python-api)
- [Output folder structure and naming](#output-folder-structure-and-naming-conventions)
- [Examples](#examples)
- [Longitudinal realignment](#longitudinal-realignment-experimental)
- [Longitudinal models](#longitudinal-models)
- [Input](#input)

Back to the [README](../README.md).

---

## Usage
```bash
T1Prep [options] file1.nii[.gz] file2.nii[.gz] ...
```

(`T1Prep` resolves from the environment's `bin/` once it is on your `PATH`; from
a source checkout without an install you can still run `./scripts/T1Prep`,
which builds its own environment `env/` on the first run.)

## Command-line conventions

Every T1Prep tool — `T1Prep`, `PyCAT`, the viewers `CAT_VolView` and
`CAT_SurfView`, `CAT_VolDiff`, the plotters `CAT_PlotHistogram` and
`CAT_PlotBoxplot`, the `CAT_*_ui` wrappers, `parallelize` and the longitudinal
scripts — answers the same way:

| You type | You get |
|----------|---------|
| nothing at all | the synopsis: the command line and an overview of the options |
| `--help` | the full description of every option, with examples |
| `--version` | the T1Prep version the tool belongs to |

Options are spelled with two dashes throughout. The single-dash spellings some
tools used before (`CAT_SurfView -overlay`, `CAT_VolDiff -s`, `parallelize -p`)
are still accepted so existing command lines and scripts keep working; they are
no longer listed in the help.

Three tools do a job rather than take a file, so calling them without an
argument runs that job instead of printing the synopsis: `t1prep-gui` opens the
launcher window, `t1prep-download-models` fetches the model weights, templates
and atlases, and `t1prep-make-apps` builds the macOS app bundles of the
viewers. All three still answer `--help`.

## Options
Call T1Prep without an argument for the overview, and with `--help` for the
full description of each option:
```bash
T1Prep            # synopsis
T1Prep --help     # every option, in full
```

The built-in settings are those of the defaults file (`T1Prep_defaults.txt`;
another one with `--defaults <FILE>`). The options on the command line are
applied on top of it. The two presets `--fast` and `--fmriprep` (in the file
`fast=1` and `fmriprep=1`) change the defaults: any other option counts,
before or after them. `T1Prep --fast --hemi` is fast and keeps the label maps
of the hemispheres.

With several images `T1Prep` exits with a non-zero status when any image
failed, in the volume or in the surface phase.

Skull-stripping modes:
- `--skullstrip-only`: run skull-stripping only and exit after writing the skull-stripped image and the brain mask (`mri/m<name>.nii`, `mri/mask<name>.nii`; with `--bids` `<name>_desc-skullstripped_T1w.nii.gz`, `<name>_desc-brain_mask.nii.gz`).
- `--no-skullstrip` / `--skip-skullstrip`: skip skull-stripping (assumes input is already skull-stripped).

Longitudinal / advanced flags:
- `--initial-surface <FILE>` (also `--initial-surf`): use an initial surface estimate for longitudinal processing.
- `--long-data <FILE>`: process `<FILE>`, the longitudinally realigned copy of the input (as `process_longitudinal.sh` passes it), instead of the input, while output folders and names still follow the input file. Takes exactly one input file.
- `--no-atlas`: skip the volume atlases, i.e. the ROI volumes (overrides the defaults file). The surface atlases are not affected.
- `--no-atlas-surf`: skip the surface atlases (overrides the defaults file).
  Given together with `--atlas` (or `--atlas-surf`), the last one counts in `T1Prep` and the `--no-…` option in `t1prep-run`.
- `--hemi`: keep the hemispheric partitions of the label map (`mri/lh.seg.*`, `mri/rh.seg.*`; with `--bids` `*_hemi-L_seg.*`, `*_hemi-R_seg.*`). Surface estimation creates them as its input and removes them afterwards unless `--hemi` or `--debug` is given; after a failed surface estimation they stay. To run the surfaces later with `--no-seg`, write them with `--no-surf --hemi` first.

Segmentation refinement:
- `--no-vessel`: keep blood vessels that the segmentation calls grey or white
  matter. By default they become CSF before AMAP and the surfaces: arteries,
  which can be brighter than white matter (at 7 T above all), veins and the
  large sinuses. The cortex beside them came out too thick otherwise. They are
  found from an atlas of vessels in angiograms, their distance to the white
  matter, intensity and label. In a person whose sinus
  is small on one side the outer rim of the cortex there can be lost as well.
  The option also switches off the correction before the thickness estimation.
- Non-cortical grey matter removal (always on, no flag). This step fixes a
  partial-volume artefact: a voxel that is half white matter and half CSF has
  grey-matter intensity, so the ventricle rims, the brain stem and the
  periventricular white matter come out of an intensity-driven segmentation
  labelled as grey matter. That grey matter is deleted and split evenly
  between white matter and CSF. T1Prep makes this decision from anatomy,
  following the strategy CAT12 uses in `cat_vol_partvol.m`: a
  Neuromorphometrics admission region where cortical grey matter cannot
  exist, and inside it a test for voxels whose neighbourhood holds both white
  matter and CSF but little grey matter.

  The rule replaces the DeepMRIPrep `nogm` UNet. Measured on one 0.5 mm
  subject the two masks agree at Dice 0.74 (12.3 vs 13.7 cm3 corrected). The
  step is skipped with `--amap`, which replaces the whole segmentation, and
  with `--unified-seg`, which tells such a voxel from grey matter by itself.

  This step cannot move the surfaces. Reassigning grey matter evenly to white
  matter and CSF leaves `p0 = csf + 2*gm + 3*wm` unchanged by construction, so
  the label map that drives surface reconstruction and cortical thickness
  does not depend on which voxels are removed -- full runs with the rule and
  with the model on the same subject produced bit-identical native `p0`. What
  does change is `p1`/`p2`/`p3`, and with them the modulated warped maps and
  the reported tissue volumes (0.05% between the two on that subject, with
  TIV unchanged).
- Dura removal (always on, no flag). In many scans the skull-strip keeps a
  thin rim of dura, heaviest over the vertex and along the falx, which shows
  as a bright line on the outside of the CSF in the bias-corrected image. After
  the first segmentation, voxels brighter than the CSF/GM midpoint that are
  separated from the cortex by CSF, and lie on its outer side, are removed
  from the brain mask together with what lies outside them; the CSF
  underneath is kept. The label calls this tissue CSF, so grey matter and the
  surfaces are not affected by it, but the CSF volume and TIV come out smaller:
  by 1.0% of TIV on IXI199, with grey matter changing by 0.12 ml, and by
  about 3% on an atrophied brain with a heavy rim. The step is skipped when
  the CSF/GM contrast is too weak to set the threshold from:
  (GM - CSF) / (WM - CSF) below 0.35, against 0.48-0.54 on the test data.
  Dura and the veins in it can also be as bright as white matter, at 7 T above
  all. Strips of them at the surface of the cerebrum that the segmentation calls
  white matter become CSF. This changes the label map and the surfaces, which
  would follow the skull there.
- Images without the usual contrast. If CSF, GM and WM do not get brighter in
  this order (infants, or a stripped scan whose CSF was set to zero), the local
  intensity normalisation and the removal of blood vessels are left out with a
  warning, and the image is only scaled to WM = 1; `--amap` and `--lesions`, which need that contrast, stop.
- Brains without two complete hemispheres (after a hemispherectomy, or with a
  very large lesion). Tissue maps, volumes and ROIs are written, but the run then
  stops with an error, as there are no two hemispheres to make surfaces of.

Deformation fields:

The non-linear registration to MNI152NLin2009cAsym is CAT12's optimised
geodesic shooting, ported to C in CAT-Surface: the
affine-registered GM and WM maps are registered onto the GM and WM of CAT12's
1.5 mm shooting templates (`Template_0..4_GS`) with CAT12's own setting, the
one for VBM. It replaces deepmriprep's warp network, which T1Prep used up to
0.8.1.
`--fmriprep` registers with a more flexible setting instead, every scheduled
Gauss-Newton iteration with half of CAT12's regularisation: it has the better
label accuracy in [the evaluation](../evaluation/results/README.md), but its
Jacobians vary more between subjects, which costs sensitivity in VBM of the
modulated maps; `--fmriprep` writes none.

- `--save-h5`: additionally save the T1w↔MNI152NLin2009cAsym deformations as
  ANTs/ITK composite HDF5 files (`y_*.h5`, `iy_*.h5`, and the same pair for
  MNI152NLin6Asym, `y6_*.h5`, `iy6_*.h5`), next to the NIfTI `y_` field. The composites are what `antsApplyTransforms` and `nitransforms`
  consume, and unlike `--fmriprep` this does not switch the run to fMRIPrep
  output mode.

  The NIfTI `y_*.nii` written by default is an SPM12-compatible deformation
  (5-D `[X, Y, Z, 1, 3]`, native millimetres, affine and non-linear stages
  composed), so it can be passed straight to SPM's *Normalise: Write*.

Robustness:
- `--retry`: retry a failed processing step once. By default, if segmentation or surface
  estimation fails for a subject it is reported as an error straight away.

Telemetry:
- `--no-track`: do not send telemetry (see [Telemetry](#telemetry)).

## Python API
You can also call the full pipeline from Python without shelling out manually:

```python
from t1prep import run_t1prep

# Single file, BIDS naming
run_t1prep("/data/sub-01/ses-1/anat/sub-01_ses-1_T1w.nii.gz", bids=True)

# Multiple files with options and logging
run_t1prep([
  "/data/T1/sub-01.nii.gz",
  "/data/T1/sub-02.nii.gz",
], out_dir="/results", atlas=["neuromorphometrics", "suit"],
   wp=True, p=True, csf=True, lesions=True, gz=True)
```

The files are processed one after another; for parallel batches use
`T1Prep --multi N`.

`track=False` switches off the crash report (see [Telemetry](#telemetry)),
`nn_backend="tinygrad"` runs the networks on tinygrad (see
[Neural networks](#neural-networks)), and `unified_seg=True` replaces them by
CAT-Surface's unified segmentation (see
[Unified segmentation](#unified-segmentation-experimental)).

Single steps are functions of cat-surf: the whole segmentation is
`cat_surf.vol_segment`, the unified segmentation `cat_surf.vol_unified_seg` and
the local intensity normalisation `cat_surf.vol_las`. T1Prep up to 0.10.0 had
`t1prep.unified_seg` and `t1prep.apply_LAS` for the last two.

## Telemetry
Unless you opt out, T1Prep reports two things to its developers (Sentry,
EU region):

- one event per `T1Prep` call (with `--multi`, one per file and processing
  step): the T1Prep version, the operating system and CPU architecture, and
  the number of files that succeeded and failed;
- a crash of the segmentation: the exception type and the module, function
  and line of each stack frame.

Nothing else is sent: no file names or paths, no images, no exception
messages (they usually contain the input path), no local variables, no
command line and no host name. Paths in neuroimaging routinely carry subject
identifiers, so they never leave the machine.

Any one of these switches telemetry off:

| Where | How |
|-------|-----|
| `T1Prep`, `t1prep-run` | `--no-track` |
| `t1prep-gui` | *Send anonymous usage statistics* switched off (Expert options) |
| Defaults file | `track=0` |
| Environment (every entry point, also Docker) | `T1PREP_NO_TRACK=1` or `DO_NOT_TRACK=1`, e.g. `docker run -e T1PREP_NO_TRACK=1 ...` |
| Python API | `run_t1prep(..., track=False)` |

## Neural networks
T1Prep runs the trained networks of [deepmriprep](https://github.com/wwu-mmll/deepmriprep)
(Fisch et al., https://doi.org/10.48550/arXiv.2408.10656): the two
skull-stripping models of deepbet, its brain extraction (bounding box and
brain), and deepmriprep's segmentation models (a coarse model and 18 patch
models). T1Prep holds the architectures itself (`t1prep.nn`) and keeps the
weights as safetensors files, converted once from deepmriprep's TorchScript
archives (see [Installation](installation.md)). What happens around the
networks - finding the head, cutting the volume into patches, blending them,
correcting the bias field from the label map of the first pass - is
CAT-Surface's port of deepbet's and deepmriprep's code
(`cat_surf.vol_brainnet_strip`, `vol_brainnet_segment`), the same C code that
the tools `CAT_VolSkullstrip` and `CAT_VolSegment -models` run without Python.
Neither deepbet nor deepmriprep has to be installed. deepmriprep's other two
networks are not used: the non-linear registration is geodesic shooting and
non-cortical grey matter is removed by rule (see above).

The affine registration to the templates is that of the unified segmentation
below, on the scan as it came. It is scaled by up to 12% for the networks,
which know brains of about 1.8 litres in template space. No output carries
this scale: volumes are corrected for it, and the affinely registered maps
(`rp1*`, `rp2*`) have the size of the templates.

The networks run on the GPU when there is one (CUDA, else Apple's MPS) and
on the CPU otherwise; `T1PREP_DEVICE=cpu`, `mps` or `cuda` forces a device
(`cpu` gives a reference run).

On Apple's MPS, results change without any error or warning while another
process computes on the GPU. Two T1Prep runs on the same Mac at the same
time, which `--multi` does by default, were enough: the networks then gave a
different label map in 8 of the 14 runs we checked. On IXI199 that changed
GM volume by up to 1.2%, WM by up to 1.1% and TIV by up to 18 ml. T1Prep
therefore lets one of its processes compute on MPS at a time: every MPS step
waits for a lock all T1Prep processes share (`/tmp/t1prep-mps.lock`). Parallel
runs then give the results of a single run. A run holds the lock while it
runs a network; its other steps keep running in parallel. The lock does not cover other programs: while another
program computes on the GPU (a second PyTorch job, for example), results can
still differ, and `T1PREP_DEVICE=cpu` keeps T1Prep off the GPU altogether.
`T1PREP_MPS_LOCK` names another lock file, or `0` switches the lock off.

`--nn-backend` selects the framework that runs them (`nn_backend` in the
defaults file, `nn_backend=` in the Python API, *Network backend* under Expert
in the launcher `t1prep-gui`). `T1PREP_NN_BACKEND` in the environment overrides the defaults file, and
the option overrides both:

| Backend | Install | Results | Use it |
|---------|---------|---------|--------|
| `torch` (default) | included | identical to deepmriprep's archives (CPU, MPS; last bits on CUDA) | always a safe choice |
| `tinygrad` | `pip install "T1Prep[tinygrad]"` (Python 3.11+) | differ in the last digits; volumes identical as reported | experimental; never without a GPU |
| `onnx` | `pip install "T1Prep[onnx]"` | differ in the last digits; volumes identical as reported | without a GPU |

On an M2 MacBook Air (IXI199, whole volume pipeline) tinygrad halved the
segmentation's memory peak (7.9 instead of 15.3 GB) and shortened it (14.3
instead of 19.2 s), but skull-stripping took 7.8 instead of 1.1 s, so the
run took 110 instead of 106 s and its overall peak, set by later stages, stayed
at 15 GB. Without a GPU, tinygrad's segmentation was about six times slower
than torch's.

`onnx` runs the networks with ONNX Runtime, always on the CPU, also where there
is a GPU. On four cores of a Xeon server (2.1 GHz) the segmentation took 38 and
41 s in two runs against torch's 146 and 162 s, at about the same memory peak
(4.0 and 4.3 GB). The input was the simulated HR075, masked with its label; 10 of
14.5 million labels differed, and the volumes of CSF, GM and WM agreed to
0.0001 ml. A whole run of one 1 mm scan of an adult took 216 instead of 301 s for
the volumes; the surfaces do not use the networks. It gave the same ROI volumes to
0.001 ml and the same mean thickness to 0.0001 mm. The speed has not been compared
on a Mac.

```bash
T1Prep --nn-backend onnx --out-dir out sub-01_T1w.nii.gz
```

A backend that is unknown or not installed stops the segmentation of each
file with a one-line error naming the fix.

The networks can also be written as ONNX files, which run without Python, for
example in CAT-Surface's `CAT_VolSkullstrip`:

```bash
python -m t1prep.nn.onnx_graph --out-dir onnx
```

A retrained network is exported with
`python -m t1prep.nn.convert model.pth --out-dir DIR` (a saved `state_dict`
or a TorchScript archive) and placed in the model folder
(`t1prep-download-models` prints it) under its name in
`t1prep.nn.models.NETWORKS`. The templates and atlases, a release of
[CAT-Templates](https://github.com/ChristianGaser/CAT-Templates), are
downloaded into a folder beside it, `templates/<release>` in the same user
cache; `T1PREP_TEMPLATE_DIR` replaces it and `T1PREP_TEMPLATE_URL` replaces the
folder they are downloaded from (a mirror, or a `file://` folder on a machine
without internet).

## Unified segmentation (experimental)
`--unified-seg` (`use_unified_seg=1` in the defaults file, `unified_seg=True`
in the Python API, *Unified segmentation* under Expert in `t1prep-gui`)
replaces the three steps that run deepbet's and DeepMriPrep's networks --
skull-stripping, affine registration and segmentation -- with the unified
segmentation of [CAT-Surface](https://github.com/ChristianGaser/CAT-Surface):
SPM's model, a mixture of Gaussians per tissue
class with a smooth bias field and tissue priors, whose priors are a series
of shooting templates of six classes (GM, WM, CSF, bone, soft tissue, air)
deformed onto the image by geodesic shooting. No network runs, and the
network weights are not needed.

It runs in two passes:

1. The affine registration to MNI152NLin2009cAsym, on the scan as it came
   (class-weighted, to the second template of the series), and the decision
   whether the scan is skull-stripped: if it holds data in fewer than half
   of the voxels where the registered templates have bone or soft tissue,
   it is registered a second time as a brain alone, and segmented with the
   brain classes alone where it holds data.
2. The segmentation, on the scan denoised by T1Prep's SANLM filter (at the
   resolution of the scan) and resampled onto the 0.5 mm grid on which the
   networks segment, with the parameters estimated on voxels 2 mm apart and
   a bias field of 45 mm FWHM fitted from coarse to fine, cat-surf's cleanup
   level 3, the intensity of pure grey matter as the middle of three
   estimates (or the one of the templates, where the two are too far apart,
   as in a hydrocephalus), and the MRF of the
   partial volume model weighted by the noise (a weight of 0 on the eight
   SANLM-filtered scans measured, so it did nothing there). cat-surf's own denoising
   (ORNLM, and noise added for the estimation) stays off: on the resampled
   scan both made the label less accurate on the phantom below. These are the
   settings of CAT-Surface's own tool `CAT_VolSegment`, which gives the same
   result.

The brain mask is where the posteriors of GM, WM and CSF add up to at least
0.5 (the largest component, its holes filled). Everything after the
segmentation runs as it does by default: the removal of dura and blood vessels,
LAS, the lesions, the shooting and the surfaces. The volumes of the tissues come
from the partial volume model, which tells a mixture of white matter and CSF from
grey matter; the rule for non-cortical grey matter is not needed. With `--amap`, AMAP starts from
the unified segmentation instead of the network's, as CAT12 starts it from
SPM's. The report records the method and what every stage did under
`software.segmentation`, as it does for the networks.

It needs the six-class shooting templates
`Template_{0..4}_GS.nii.gz` (GM, WM, CSF, bone, soft tissue, air; 42 MB, stored
as uint16). They are the same files the default registration reads, and are
downloaded on first use (see above). Tools that need the unified segmentation
without the rest of T1Prep call `cat_surf.vol_unified_seg`.

The measurements below were taken before the settings of the two passes
were last changed (cat-surf 1.1.9, T1Prep 0.9.x).

Measured on an M2 MacBook Air (volume pipeline only). On the simulated
HR075 with a known ground truth (`evaluation/data/phantom`, SNR 25, bias
field 45; its label comes from SPM12's unified segmentation, which favours
this model over the networks):

| Segmentation | Dice CSF/GM/WM | soft Dice CSF/GM/WM | label RMSE | Euler lh/rh |
|---|---|---|---|---|
| networks (default) | 0.834/0.930/0.955 | 0.798/0.886/0.930 | 0.266 | 146/218 |
| `--unified-seg` (0.5 mm) | 0.858/0.950/0.968 | 0.843/0.916/0.949 | 0.246 | 442/558 |
| unified at the resolution of the scan, label resampled | 0.871/0.945/0.963 | 0.836/0.906/0.943 | 0.247 | 402/460 |

On nine real scans (0.5-1.3 mm, 1.5-7 T, an averaged scan, a defaced
motion scan, an R1 map) the unified label agrees with the networks' at a
median Dice of 0.83/0.90/0.94 (CSF/GM/WM), the run takes 154 instead of 99 s
(median) and its memory peak is 2 GB lower (11.3 instead of 13.3 GB). Where
the scan is unusual they part: on the motion scan the networks draw a smooth
cortex with 808 ml GM, the unified segmentation a noisier one with 655 ml; on
the R1 map 874 against 764 ml.

The price of segmenting each 0.5 mm voxel on its own is topology: the
partial volume label follows the intensity of every voxel, and the
hemispheres' Euler numbers at the GM/WM boundary come out worse than the
networks' on seven of the nine scans (median |EC_lh - 2| + |EC_rh - 2| 548
against 260). With `--amap`, which classifies voxel by voxel as well, they are
of the same order with either start (IXI199: 320/428 from the unified
segmentation, 334/704 from the networks). A segmentation at the resolution of
the scan with its label resampled has fewer defects, but was less accurate
for GM and WM on the phantom (table).

The surfaces show it too. On IXI199 (central surfaces and thickness, no
spherical registration) the glued-sulci measure came out at 0.107/0.182
(lh/rh) against 0.030/0.056 with the networks, and the cortex 0.1 mm thicker
(mean 2.17 against 2.06 mm). With the label of the segmentation at the
resolution of the scan it was the same (0.134/0.130, 2.20 mm), so this comes
from the unified label itself, not from its resolution: it leaves less CSF in
narrow sulci than the networks do. The thickness correction of PBT is
calibrated for the networks' label (and set to zero for AMAP's), not for
this one.

## Output Folder Structure and Naming Conventions

T1Prep automatically determines output locations based on the input data structure:

1. **BIDS datasets**  
   If the input NIfTI is located in an `anat` folder:

`<dataset-root>/derivatives/T1Prep-v<version>/<sub-XXX>/<ses-YYY>/anat/`
   
- Subject (`sub-XXX`) and session (`ses-YYY`) are extracted from the path.
- If `--out-dir <DIR>` is specified, the BIDS substructure will still be created inside `<DIR>`.
- With `--amap` the folder is called `T1PrepAmap-v<version>`.

2. **Non-BIDS datasets**  
Results are written to **CAT12-style subfolders** (`mri/`, `surf/`, etc.) in:
   
`<input-folder>/<subfolder>/`

or in `<DIR>` if `--out-dir <DIR>` is specified.

3. **Naming Conventions**  
- **Default (CAT12)**: Uses classic names like `mri/p0<name>.nii` and `surf/lh.thickness.<name>`,
  where `<name>` is the name of the image, a `_T1w` at its end included (dropped up to version 0.9.8).
- **With `--bids`**: Uses BIDS derivatives naming without the `_T1w` of the image, e.g.:
  ```
  sub-01_ses-1_label-seg.nii.gz
  sub-01_ses-1_hemi-L_thickness.shape.gii
  ```
- All filename mappings for both modes are defined in `Names.tsv` and can be customized.   
   

## Output folders structure
Output folder structure depends on the input dataset type:
* BIDS datasets (if the upper-level folder of the input files is 'anat'):
    Results are placed in a BIDS-compatible derivatives folder,
    &lt;dataset-root&gt;/derivatives/T1Prep-v&lt;version&gt;/&lt;sub-XXX&gt;/&lt;ses-YYY&gt;/anat/
    (below &lt;DIR&gt; instead of the dataset root when --out-dir is given).
    Subject ('sub-XXX') and session ('ses-YYY') are auto-detected.
* Non-BIDS datasets:
    Results are placed in subfolders similar to CAT12 output
    (e.g., 'mri/', 'surf/', 'report/', 'label') inside the specified 
    output directory.

'--bids' changes the file names, and all files then go into one folder,
without 'mri/', 'surf/', 'report/' and 'label/'. The derivatives substructure
is built only for an input inside an 'anat' folder, with or without '--bids'.

## Quality measures

The JSON report in `report/` carries a `qualitymeasures` block. The quality of the image
is measured by CAT-Surface (`CAT_ImageQA()`) in the image as it came, with its label map,
as CAT12/CAT26 does (`cat_vol_qa201901x`), and rated with its marks: 1 is excellent, 6
very poor, and less than 1 better than the best image of the scale.

| Measure | Meaning |
|---------|---------|
| `NCR` | Noise over the contrast of the tissues. |
| `ICR` | Variation of the bias field over the contrast. |
| `contrastr` | Smallest step between two tissues as a share of the brightest one; best at 1/3. |
| `res_RMS` | Voxel size in mm. |
| `res_ECR` | Effective resolution: how blurred the border of white matter is, 0 if sharp. |
| `FEC` | Euler characteristic of the white matter in the image, for its size: motion and noise add handles. |
| `IQR` | Image quality rating: `NCR` and `res_RMS`, the worse one prevails; with a grade from A+ to F. |
| `SIQR` | Structural image quality rating: also `res_ECR` and `FEC`. |

Up to 0.10.1 T1Prep measured in Python, with a noise 20 to 40 % higher than that of CAT26,
without `FEC` and with limits and grades of its own: do not mix ratings of both in a
study.

Alongside the Euler numbers (`euler_lh`, `euler_rh`, `EC_abs`) it reports glued sulci, the
shape of the thickness distribution and the reference of the sulcal barrier.
The surface step takes them from CAT-Surface (`cat_surf.glued_sulci`,
`cat_surf.thickness_shape`) and writes them per hemisphere, and `T1Prep` as well
as `t1prep-run` merge them into the report once both hemispheres are done (up to
0.9.0 `T1Prep` left them in `report/<name>_glued-lh.json` and
`report/<name>_glued-rh.json`):

| Measure | Meaning |
|---------|---------|
| `euler_lh`, `euler_rh` | Euler number of the surface enclosing the white matter of each hemisphere label (FreeSurfer/CAT12 convention). Ideal 2; each handle lowers it by 2, each extra component or enclosed cavity raises it by 2. Reports written before September 2026 used the solid-volume convention (ideal 1), i.e. half these values. |
| `EC_abs` | `abs(euler_lh - 2) + abs(euler_rh - 2)`. Ideal 0; larger means more topological defects. |
| `glued_lh`, `glued_rh` | Percentage of central-surface vertices touching a facing patch of the same surface. Ideal 0; lower is better. |
| `thickness_skew_lh`, `thickness_skew_rh` | Skewness of the final thickness over vertices >= 1 mm. Higher means a longer upper tail. |
| `thickness_skew_asym` | Left minus right of the above. |
| `thickness_high_lh`, `thickness_high_rh` | Percentage of vertices thicker than 1.6x the median thickness of the hemisphere. |
| `barrier_ref_lh`, `barrier_ref_rh`, `barrier_ref_shared` | Reference thickness (mm) the sulcal-barrier gate of PBT is derived from, per hemisphere and their mean, which gates both. |
| `sphere_map_lh`, `sphere_map_rh` | Only where the spherical inflation failed: how often the sphere it produced covers itself (1 is right). Spherical registration, atlas labels and fsLR spheres of this hemisphere are then missing. |
| `unified_shooting` | Only with `--unified-seg`: 1 when the deformation of its tissue priors may have run away (check the segmentation), 0 without a sign of it. |

A glued (buried) sulcus is one whose two banks were never separated, so the
surface touches itself. This is *contact*, not a self-intersection — the
triangles need not cross — which is why it needs its own measure: surface
area barely moves even when the defect count changes many-fold.

Glued sulci originate upstream, in the distance map, so they are already
present in the raw marching-cubes output. The measure is reported; the
surface is not extracted again.

### Thickness distribution

Residual overestimation of thickness -- a glued sulcus the barrier did not
open, a thick patch in the insula -- stretches the upper tail of the thickness
histogram. Plain skewness does not show it: the medial wall and other
near-zero values dominate the lower tail, and over all vertices the skewness
was negative on every one of 38 test hemispheres. Leaving out the values below
1 mm turns it into an upper-tail measure that follows independent signs of
fused sulci even after controlling for the median thickness.

Read it with its limits in mind:

* It is a flag, not a threshold. On the test hemispheres it ranged from -0.36
  to 0.77 (median 0.22), and thick or young cortex reads higher.
* It catches clearly implausible values: +2.5 mm on 1% of the vertices moves
  it by about two between-subject standard deviations. +1.5 mm on 2% stays
  inside the normal spread.
* Overestimation spread over the whole hemisphere shifts the histogram rather
  than its tail and goes unnoticed; so does anything below 1% of the surface.
  It does not say where the values are.
* The two hemispheres of a subject agree closely (rank correlation 0.95; mean
  |lh - rh| 0.08, largest 0.19), so `thickness_skew_asym` is the most
  sensitive entry. Use `thickness_high_*` alongside it.

## Naming behaviour
* CAT12 style (default): Uses legacy folder and file names
  (e.g., 'mri/mwp1sub-01.nii', 'surf/lh.thickness.sub-01').
* BIDS style: Uses standardized derivatives names, including 
  subject/session identifiers, modality, and processing steps.

The complete mapping between internal outputs and both naming conventions
is stored in 'Names.tsv' and can be customized.

Examples:
Input: /data/study/sub-01/ses-1/anat/sub-01_ses-1_T1w.nii.gz
Default output (no --out-dir):
    /data/study/derivatives/T1Prep-v${version}/sub-01/ses-1/anat/
With --out-dir /results:
    /results/derivatives/T1Prep-v${version}/sub-01/ses-1/anat/

Input: /data/T1_images/subject01.nii.gz
Default output (no --out-dir):
    /data/T1_images/mri/
With --out-dir /results:
    /results/mri/

## Examples
```bash
  T1Prep --out-dir test_folder sTRIO*.nii
```
Process all files matching the pattern 'sTRIO*.nii'. Generate segmentation 
and surface maps, saving the results in the 'test_folder' directory.

```bash
  T1Prep --no-surf sTRIO*.nii
```
Process all files matching the pattern 'sTRIO*.nii', but skip surface 
creation. Only segmentation maps are generated and saved in the same 
directory as the input files.

```bash
  T1Prep --python python3.11 --no-overwrite "surf/lh.thickness." sTRIO*.nii
```
Process all files matching the pattern `'sTRIO*.nii'` and use python3.11. 
Skip a subject whose `surf/lh.thickness.<name>` already exists, and save new
results in the same directory as the input files. With BIDS names the pattern
is looked for after the subject's name instead, e.g.
`--no-overwrite label-GM_probseg` checks for `<name>*label-GM_probseg*`.

```bash
  T1Prep --lesions --no-sphere-reg sTRIO*.nii
```
Process all files matching the pattern `'sTRIO*.nii'`. Skip processing of 
spherical registration, but additionally save lesion map (named p4sTRIO*.nii, 
or `*_label-WMH_probseg.nii.gz` with `--bids`) in native space.

The lesion map holds the probability of a white matter hyperintensity inside
the detected lesions and 0 elsewhere; in the label map (`p0`) lesions read
`3 + p`.  A lesion is a connected region of `p > 0.1` of at least 30 mm³ in
deep white matter, outside the deep grey nuclei.  The WMH volume in the report
is the volume of these lesions (it is part of the WM volume, not added to it).
With `--amap` the lesions are the same, and grey matter AMAP finds in them goes
back to white matter.  How the map was calibrated and what it achieves on
simulated brains is described in `evaluation/PHANTOM.md`.

```bash
  T1Prep --amap sTRIO*.nii
```
Process all files matching the pattern `'sTRIO*.nii'` and enable AMAP segmentation.

```bash
  T1Prep --unified-seg --amap sTRIO*.nii
```
Segment with CAT-Surface's unified segmentation instead of the networks and
refine it with AMAP, as CAT12 does (see
[Unified segmentation](#unified-segmentation-experimental)).

```bash
  T1Prep --skullstrip-only --out-dir test_folder sTRIO*.nii
```
Only run skull-stripping and write the skull-stripped image and brain mask.

```bash
  T1Prep --skip-skullstrip --out-dir test_folder sTRIO*_brain.nii
```
Skip skull-stripping for already skull-stripped inputs.

```bash
  T1Prep --multi 8 --p --csf sTRIO*.nii
```
Process all files matching the pattern 'sTRIO*.nii'. Additionally save 
segmentations in native space, including CSF segmentation. The processing 
pipeline involves two stages of parallelization:

1. Segmentation (Python-based): Runs best with about 10-16 GB of memory per 
   process. The number of processes is automatically estimated based on 
   available memory to optimize resource usage.

2. Surface Extraction: This stage does not require significant memory and is
   fully distributed across all available processors or limited to the 
   defined number of processes using the "--multi" flag.

If "--multi" is set to a specific number (e.g., 8), the system still 
estimates memory-based constraints for segmentation parallelization. However,
the specified number of processes (e.g., 8) will be used for surface 
extraction, ensuring efficient parallelization across the two stages. The 
default setting is -1, which automatically estimates the number of
available processors.

## Using the results in fMRIPrep

With `--fmriprep`, T1Prep writes its results under the names sMRIPrep and
fMRIPrep look for in `--derivatives`, and they then skip the anatomical steps
those results replace: brain extraction, segmentation and spatial
normalization.  The normalization uses the registration setting for fMRIPrep,
which aligns anatomical labels better than T1Prep's default (see Deformation
fields above).  They skip FreeSurfer's surface reconstruction as well once
nipreps/smriprep#588 and the matching fMRIPrep change are released; until
then, `--fs-no-reconall` avoids it, at the price of the surface outputs.

`t1prep-bbreg` does the same for the BOLD runs.  Given the 4-D series, it
realigns the volumes with CAT-Surface, averages them into a reference and
registers that to T1Prep's white surfaces with boundary-based registration.
With `--fmriprep-dir` it writes the reference and the transform where fMRIPrep
reuses them, and with `--hmc` also the head-motion transforms; fMRIPrep then
skips its own reference, head-motion correction and coregistration.  Without
`--hmc`, fMRIPrep estimates head motion itself, against that reference.

```bash
  T1Prep --fmriprep sub-01/anat/sub-01_T1w.nii.gz
  A=derivatives/T1Prep-v<version>/sub-01/anat
  t1prep-bbreg --bold sub-01/func/sub-01_task-rest_bold.nii.gz \
    --t1w $A/sub-01_desc-preproc_T1w.nii.gz \
    --lh-white $A/sub-01_hemi-L_white.surf.gii --rh-white $A/sub-01_hemi-R_white.surf.gii \
    --lh-cortex-mask $A/sub-01_hemi-L_desc-cortex_mask.label.gii \
    --rh-cortex-mask $A/sub-01_hemi-R_desc-cortex_mask.label.gii \
    --lh-thickness $A/sub-01_hemi-L_thickness.shape.gii \
    --rh-thickness $A/sub-01_hemi-R_thickness.shape.gii \
    --gm-proj-frac 0.5 --contrast t2 --hmc --fmriprep-dir derivatives/T1Prep-v<version>
  fmriprep . derivatives/fmriprep participant --derivatives derivatives/T1Prep-v<version>
```
Run from the root of the BIDS dataset, once per BOLD run for `t1prep-bbreg`.

fMRIPrep's methods text leaves out the steps it reuses, so describe them
yourself, e.g.: "Each BOLD run was realigned with CAT-Surface's robust rigid
registration and averaged into a reference volume, which was co-registered to
the T1w with boundary-based registration to T1Prep's white-matter surfaces
(six degrees of freedom; `t1prep-bbreg`, T1Prep <version>)."

## Longitudinal realignment (experimental)

For rigid realignment of a series of NIfTI volumes, use the realignment helper:

```bash
realign_longitudinal.sh --help       # in a source checkout: ./scripts/realign_longitudinal.sh
```

New tuning flags in the Python realigner:
- `--max-fwhm-mm <FLOAT>`: maximum smoothing (FWHM, mm) for coarse alignment.
- `--no-intensity-scale`: disable SPM-like global intensity scaling.
- `--overlap-penalty-weight <FLOAT>`: penalize samples that fall outside the moving FOV.
- `--sample-strategy {grid,gradient}`: choose deterministic grid or edge-biased gradient sampling.
- `--grad-quantile <FLOAT>`: threshold for selecting high-gradient samples.

### Longitudinal models

`process_longitudinal.sh --long-model` selects how much of the
between-scan difference is modelled, following CAT12's naming:

- `plasticity` (default): rigid realignment only. The anatomy itself is assumed
  unchanged between scans, which is appropriate for short intervals.
- `ageing`: rigid realignment, then one small low-dimensional diffeomorphic
  deformation per time point towards an unbiased subject average.
- `both`: saves both models, as CAT12's "detect both models" option does —
  `mwmwp1r<name>` from the ageing model and `mwp1r<name>` from the plasticity
  one, using CAT12's own names. The `r` marks the realigned input CAT12
  processes, and borrowing it keeps both distinct from T1Prep's cross-sectional
  `mwp1<name>` in the same folder — which is a different map, normalised with
  each time point's *own* warp rather than the shared one.

The ageing model is a stationary velocity field stored on a coarse control
lattice (12 mm by default) and integrated by scaling and squaring, re-centred
on its mean across time points so no scan is the reference -- the non-linear
analogue of the SE(3) barycentre the rigid stage already uses. It follows
Ashburner & Ridgway (2013), which is what SPM's serial longitudinal
registration and CAT12's ageing model use; over the small deformations between
serial scans a velocity field and a true geodesic agree to high order, so
geodesic shooting would add cost without adding accuracy here.

Per time point it writes `<stem>_desc-longLogJacobian.nii[.gz]`: the per-voxel
log volume ratio against the subject average, which the Jacobian modulation
below turns into the maps longitudinal VBM runs statistics on (the pipeline then
removes it; see there). Note that the membrane prior shrinks the estimate towards
zero, so the map is better read as a spatial pattern than as a calibrated
absolute rate.

The deformations are estimated but **not** applied to what T1Prep then
processes: warping a time point onto the average would make its segmentation
and surfaces describe the average anatomy rather than that time point's own.
Pass `--warp-arg --apply` to also write the warped volumes.

Run the step on its own with:

```bash
warp_longitudinal.sh --help
```

At the 1.5 mm default working resolution this costs a few seconds per subject
(about 4.5 s for two time points, 14 s for five, on CPU); `--resolution 1.0`
raises that to roughly three minutes for a pair.

The pipeline passes `--use-skullstrip`, so the deformations are estimated from
brain-extracted copies and applied to the originals, as the rigid stage already
does. It matters: on a real ADNI pair, estimating from full heads let scalp,
skull and neck drive 44 % of the volume instead of 13 %, left a 4.3x larger
residual, and moved the resulting log-Jacobian enough that the two estimates
correlate only r = 0.87 inside the brain.

One gap against SPM's serial longitudinal registration remains: it estimates a
bias field jointly with the deformation, and this does not. A strong intensity
non-uniformity difference between scans is therefore not modelled, and the
robust intensity normalisation is all that stands against it.

#### Jacobian modulation

After every time point has been processed, `--long-model ageing` (and `both`)
modulates each tissue map by its longitudinal Jacobian and carries it to MNI --
the map a longitudinal VBM analysis is run on. Names are CAT12's own:
`mwmwp1r<name>.nii` for the ageing model and `mwp1r<name>.nii` for plasticity in
the legacy scheme (in BIDS, `_desc-long` with `-modulated` doubled for ageing).
The doubled marker records that the ageing maps really are modulated twice --
by the longitudinal Jacobian, then by the spatial normalisation -- and the `r`
is CAT12's marker for the realigned input, which keeps both distinct from the
*cross-sectional* `mwp1<name>.nii` T1Prep writes into the same folder.

Following CAT12's ageing model, each time point keeps its **own segmentation**
and has its longitudinal Jacobian applied on top, so individual anatomy stays
visible. What is shared across the series is the **spatial normalisation** — the
mean of the per-time-point `y_` fields, standing in for the average image's warp
to MNI, since the average is not segmented here. That sharing matters on its
own: on an ADNI pair the two independently estimated cross-sectional warps
differed by a median of 1.08 mm inside the brain, more than the atrophy between
the scans.

Validated against CAT12's own `mwmwp1r` output on that pair: the default
reproduces CAT12's GM change to 0.02 percentage points (−8.74 % vs −8.72 %) and
correlates with CAT12's difference map at r = 0.42.

`--modulate-arg --tissue-source --modulate-arg shared` instead reuses one tissue
map for every time point, so the contrast carries *only* the Jacobian. It is far
quieter — on a synthetic series a 0.7 % segmentation perturbation corrupted the
contrast by 3.3 % with per-time-point maps against 0.1 % with the shared one —
but it is a different estimator from CAT12's, the two time points then differ
only by a smooth multiplier so individual anatomy is no longer visible, and on
the ADNI pair it gave a tenth of CAT12's amplitude with no spatial agreement
(r = −0.02).

Modulation is volume preserving: the integral of a modulated map reproduces that
time point's native tissue volume. `--modulate-arg --modulation --modulate-arg
nonlinear` divides the affine out to control for head size, as CAT12's
non-linear-only modulation does.

`--long-model ageing` and `both` add `--p` to the T1Prep calls automatically,
since the modulation needs the native segmentations and they are off by default.
Once the modulation has run, what only fed it is removed: the warp stage's
`<stem>_desc-longLogJacobian` and `<stem>_desc-longDisplacement`, and the native
`p1`/`p2` maps unless you ask for them with `--t1prep-arg --p`. `--debug` keeps
all of them and also writes the subject average `longitudinal_average.nii[.gz]`
(into the working directory); a run that fails keeps them as well.

**Input layout.** The time points must sit in a plain folder. A BIDS `anat/`
layout is not yet supported by the longitudinal pipeline and is refused up
front: the realigned copies would land on top of the inputs, and T1Prep would be
handed a directory as `--long-data`.

Run the stage on its own with:

```bash
modulate_longitudinal.sh --help
```

## Input
T1-weighted MRI images in NIfTI format (extension nii/nii.gz).

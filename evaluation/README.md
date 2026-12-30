# Registration evaluation

Reproducible comparison of T1Prep's spatial registration against the tools it
would replace, on public data with manual ground truth.

Everything is scored by `tools/eval_mindboggle.py`, which implements one
protocol for every method: each subject's *manual* labels are carried into a
common space by the transform under test and compared there, so nothing but
the registration differs between arms.

Segmentation, bias correction, WMH and thickness accuracy are measured
separately, against a simulated brain with a known ground truth: see
[`PHANTOM.md`](PHANTOM.md) (`tools/eval_phantom.py`, a manual test).

## Protocols

Once every subject's manual labels sit in one common space, there are three
ways to turn them into a number.  `--protocol` picks one.

### `pairs` — no atlas at all

Dice between every two subjects' labels directly, over all 190 pairs of the
20-subject subset.  Nothing is estimated from the group, so this measures the
registration and only the registration.  It is what surface-registration
papers report, and it is the lowest of the three because there is no averaging
to smooth boundary error.

### `loo` — leave-one-out majority-vote atlas

The atlas is built and used per subject:

1. **Tally.**  At every vertex (or voxel) of the common space, count how many
   of the *N* subjects carry each of the 31 DKT labels there.
2. **Hold one out.**  For subject *i*, subtract that subject's own vote from
   the tally, so the atlas is built from the other *N−1* only.
3. **Vote.**  The label with the highest remaining count wins the vertex.
   "Unlabelled" is barred from winning, so medial-wall vertices cannot absorb
   a parcel.
4. **Score.**  Dice that predicted parcellation against subject *i*'s own
   manual labels, per region, per hemisphere.
5. Repeat for every subject.

In code that is one line — `left[labels[i], cols] -= 1` — and it is the whole
difference from the next protocol.

This mirrors how FreeSurfer-style atlas parcellation is validated, which is
why it is the number to compare against published atlas-based figures (and
against a Buckner40/DK40 result).  Note the labeller here is a plain
per-vertex majority vote: no intensity features, no spatial prior, no
smoothing.  That isolates the registration, but it also scores lower than a
trained classifier such as `mris_ca_label` would on the same alignment.

### `atlas` — the same, but including the subject

Identical except that step 2 is skipped: one atlas is built from all *N*
subjects and every subject is scored against it.  This is the more obvious
construction, and it is what `--protocol atlas` does — but each subject then
votes for the answer it is scored against, which flips exactly the split
vertices that discriminate between registrations.

**Measured on this data (N = 20):**

| arm | `loo` | `atlas` | inflation |
|---|---|---|---|
| T1Prep volume (geodesic shooting), default | 0.7421 | 0.7532 | **+0.0110** [+0.0108, +0.0112] |
| T1Prep volume (geodesic shooting), `--fmriprep` | 0.7696 | 0.7794 | **+0.0097** [+0.0096, +0.0098] |
| T1Prep ≤ 0.8.1 volume (deepmriprep's warp) | 0.7289 | 0.7404 | **+0.0115** [+0.0113, +0.0117] |
| T1Prep surface | 0.8488 | 0.8580 | **+0.0092** [+0.0090, +0.0094] |

That bias is as large as the differences between neighbouring methods here —
CAT12 is ahead of T1Prep's earlier deepmriprep warp by +0.0120 and of ANTs as
sMRIPrep runs it by +0.0116, under `loo`.
It inflates every arm by a similar amount, so it would not reorder them, but
it would make the absolute numbers incomparable with published leave-one-out
figures.  The effect is ~1/N of the vote, so it shrinks with larger cohorts
and grows sharply with smaller ones; it is not a constant that can be
subtracted.  `loo` is therefore the default.

<!---
Not shown, kept for later reading: T1Prep's surface registration without the
relaxed sphere (T1Prep <= 0.8.1).

| T1Prep surface, sphere without `-relax` | 0.8119 | 0.8241 | **+0.0122** [+0.0118, +0.0127] |

The inflation depends on the registration, too: with the relaxed sphere fewer
vertices are split between labels (winner below 75 % of the votes at 18.9 %
of the cortex instead of 24.5 %), so a subject's own vote flips fewer of
them, and `atlas` understates what the relaxation gains by ~0.003.
-->

See [`results/README.md`](results/README.md) for the numbers each protocol
produces, and `results/dice_boxplots.png` for the distributions behind them.

## Layout

| path | contents |
|------|----------|
| `data/subset20.txt` | the 20 subjects used for the volume comparison |
| `data/subset19_fs81.txt` | the 19 of those with FreeSurfer 8.1 output |
| `tools/` | the exact scripts used to run each competing method |
| `results/README.md` | the numbers, the protocol, and the caveats |
| `results/RESULTS_long.md` | the same with the derivations and side results |
| `results/*.csv` | per-region, per-comparison Dice for every arm |
| `data/phantom/` | 14 simulated T1w of one anatomy + their ground-truth labels, for [`PHANTOM.md`](PHANTOM.md) |
| `results/phantom_pinned.json` | the pinned scalars `eval_phantom.py check` compares with |
| `results/phantom_wmh_pinned.json` | the pinned WMH scores over the simulation set |

## Data

[Mindboggle-101](https://mindboggle.info/data.html) (Klein & Tourville 2012),
101 subjects with manually labelled cortex under the DKT protocol, CC-BY.
Download the per-cohort `*_volumes.tar.gz` (T1w plus label volumes) and
`SurfaceLabels_*.tar.gz` (labelled `.vtk` surfaces) archives.  `--mindboggle`
takes any number of roots and searches each for a directory named after the
subject, so the archives can stay split by kind:

```
mindboggle-101/
├── data/<subject>/        t1weighted.nii.gz, labels.DKT31.manual*.nii.gz
│                          plus the T1Prep outputs (mri/, surf/)
└── surfaces/<subject>/    ?h.labels.DKT31.manual.vtk
```

```bash
--mindboggle <mindboggle>/surfaces <mindboggle>/data
```

Both roots are needed for the surface route: the labels come from `surfaces/`
and `--reference-glob` finds `t1weighted.nii.gz` under `data/` to convert the
labelled surfaces out of FreeSurfer tkrRAS into scanner space.

The tools can score all 101 subjects; the comparisons in `results/` use the
stratified 20 in `data/subset20.txt` (4 per cohort, seed 20240903), because
ANTs (about 10 minutes per subject at 1 mm on eight threads) and CAT12 (5-15
minutes) are slow, and the surface comparison
with FreeSurfer the 19 of them in `data/subset19_fs81.txt`.

## Reproducing

### Surface arms

A plain T1Prep run does not write everything the surface comparison needs, and
`--fmriprep` is the wrong way to get it -- that flag also switches the run to
BIDS naming *and* to the registration setting for fMRIPrep, so the run would
no longer be the evaluated one.
Two helpers derive the missing pieces from a plain run instead:

```bash
tools/gen_sulc.py --t1prep <mb>/data                    # ?h.sulc (MSM input)
tools/gen_fslr_msm_spheres.py --t1prep <mb>/data \
    --subject-file data/subset20.txt                    # fsLR + msmsulc spheres; --fslr-only is ~40x faster
tools/run_newmsm.py --t1prep <mb>/data --work <work>/msm \
    --subject-file data/subset20.txt --jobs 4           # FSL newMSM
```

### FreeSurfer

FreeSurfer needs no T1Prep outputs at all -- its own surfaces and
`?h.sphere.reg` are the whole arm.  Two things differ from the other arms and
both are load-bearing:

* **`--reference-glob none`.** FreeSurfer's surfaces and Mindboggle's labelled
  surfaces are both in the tkrRAS of the same conformed volume, so the
  tkrRAS-to-scanner shift the other arms need would break this one (141 mm off
  on subjects whose `c_ras` is non-zero).
* **midthickness, not pial or white**, as the surface labels attach to -- see
  `prepare_fs_midthickness.py` for why, and `results/README.md` for what it
  costs to get wrong.

T1Prep is scored the same way, with its **central** surface (already a
midthickness) and `--reference-glob` pointing at any volume in the subject's
scanner space -- its surfaces are in scanner RAS, not tkrRAS.  A flat output
directory is addressed through `{subject}` in `--mesh-file`/`--sphere-file`;
an explicit `--subject-file` is then authoritative, since there are no
per-subject folders to scan.

```bash
tools/prepare_fs_midthickness.py --freesurfer <SUBJECTS_DIR> \
    --out <work>/fsmid --subject-file data/subset19_fs81.txt

tools/eval_mindboggle.py project --space fsaverage --out-space fs81 \
    --mindboggle <mb>/surfaces --t1prep <SUBJECTS_DIR> --work <work>/eval \
    --labels surface --subject-file data/subset19_fs81.txt \
    --mesh-file '<work>/fsmid/{subject}/{hemi}.mid.gii' \
    --sphere-file '<SUBJECTS_DIR>/{subject}/surf/{hemi}.sphere.reg' \
    --template-sphere '../../CAT-Templates/templates_surfaces_164k/{fshemi}.sphere.freesurfer.gii' \
    --reference-glob none
```

An external registration is scored by pointing at its sphere and its target:

```bash
tools/eval_mindboggle.py project --space fsLR --out-space newmsm \
    --sphere-file '<work>/msm/{subject}/{hemi}.sphere.reg.surf.gii' \
    --template-sphere 'tools/msm_data/{fshemi}.sphere.164k_fs_LR.gii' ...
```

```bash
# 1. process the cohort with T1Prep: its y_ is the default shooting arm
#    (T1Prep <= 0.8.1, which ran deepmriprep's warp network, gives that arm)
for s in <mindboggle>/data/*/; do
    T1Prep --out-dir "$s" "$s/t1weighted.nii.gz"
done

# 2. the competing methods (see tools/ for each)
tools/run_cat12.sh   <mindboggle>/data <work>/cat12
SP=<work>/ants MB=<mindboggle>/data ANTSPATH=<ants>/bin \
    tools/run_ants_batch.sh                 # antsRegistration, fMRIPrep config
tools/make_affine_baseline.py --mindboggle <mindboggle>/data \
    --reference <mindboggle>/data/<subj>/mri/y_*.nii --out <work>/affine
# other settings of T1Prep's shooting (the settings table), e.g. --fmriprep's
tools/run_volshoot.py prepare --mindboggle <mindboggle>/data --work <work>/vs \
    --subject-file data/subset20.txt --jobs 2
tools/run_volshoot.py shoot --work <work>/vs --arm fmriprep \
    --set regstr=1 --set reg_scale=0.5

# 3. score every arm through the same protocol
tools/eval_mindboggle.py project-volume --mindboggle <mindboggle>/data \
    --t1prep <mindboggle>/data --work <work>/eval --out-space t1prep
tools/eval_mindboggle.py dice --work <work>/eval --space t1prep \
    --protocol both --subject-file data/subset20.txt
```

Arms produced outside T1Prep are scored with `--preresampled`, which takes
label volumes already in the target space -- that is how any other tool's
normalisation can be dropped into the same comparison.

## Tools

| script | purpose |
|---|---|
| `eval_mindboggle.py` | the protocol: project labels, score LOO and pairwise Dice |
| `eval_phantom.py` | T1Prep against the simulated phantom: run, score, pin, check; `wmh` over a set of simulations |
| `fit_wmh_calibration.py` | refits the WMH probability of CAT-Surface's `CAT_Lesions()` on simulations (`dump`, `fit`) |
| `make_affine_baseline.py` | Mindboggle's affine labels on the evaluation grid |
| `run_ants_batch.sh` + `ants_fmriprep.sh` | `antsRegistration` with fMRIPrep's exact JSON; work folder, Mindboggle folder and ANTs are given as `SP`, `MB` and `ANTSPATH` in the environment |
| `run_ants_antspy.py` | ANTsPy arms: `--work DIR --mindboggle DIR <config>` (note: ANTsPy's default `SyN` uses `reg_iterations=(40,20,0)` — no iterations at the finest level) |
| `run_cat12.sh` | CAT12 geodesic shooting |
| `run_volshoot.py` | other settings of T1Prep's geodesic shooting on its own tissue maps, composed into `y_` |
| `gen_sulc.py` | `?h.sulc` from an existing run, without `--fmriprep` |
| `gen_fslr_msm_spheres.py` | fsLR and msmsulc spheres from an existing run |
| `build_newmsm.sh` | build FSL newMSM on macOS |
| `run_newmsm.py` | newMSM as sMRIPrep runs MSMSulc |
| `prepare_fs_midthickness.py` | midthickness from a FreeSurfer run, for label attachment |
| `plot_dice.py` | boxplots of the Dice distributions behind the means |
| `msm_data/` | sMRIPrep's MSM config and reference surfaces, verbatim |

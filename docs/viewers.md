# Viewers: CAT_SurfView and CAT_VolView

Two viewers ship with T1Prep and are installed as ordinary commands
(`pip install T1Prep` puts them in the environment's `bin/`):

| Command | Shows |
|---------|-------|
| `CAT_SurfView` | Cortical surfaces with overlays, atlases and a cluster table |
| `CAT_VolView` | Volumes as three orthogonal slices, with overlays and montages |

Both are built on PySide6 and VTK, both render without a display for batch use,
and both keep their display settings in a right-click menu. Neither needs
T1Prep output — they open any GIFTI surface or NIfTI volume, and
`CAT_SurfView` also reads FreeSurfer's binary surfaces (`lh.pial`, `lh.white`,
`lh.inflated`) and morph data (`lh.thickness`).

```bash
CAT_SurfView lh.central.gii            # a surface
CAT_VolView T1.nii.gz                  # three orthogonal slices
CAT_VolView T1.nii.gz p1T1.nii.gz      # up to 6 volumes, one window each, linked
```

Like every T1Prep tool, both print the synopsis when called without an
argument, the full description with `--help`, and the release with
`--version`; options are spelled with two dashes. `CAT_SurfView` also still
accepts its former single-dash spellings (`-overlay`, `-range`, `-preset`, …),
so older command lines keep working — see
[usage.md](usage.md#command-line-conventions).

- [Surface viewer](#surface-viewer)
- [Volume viewer](#volume-viewer)
- [Figures from a script](#figures-from-a-script)
- [macOS application bundles](#macos-application-bundles)
- [Keyboard reference](#keyboard-reference)

Back to the [README](../README.md).

---

## Surface viewer

`CAT_SurfView` shows both hemispheres as a six-view montage — lateral and
medial for each, dorsal in the middle — with an overlay on a shaded surface.
An overlay does not reference its surface, so the mesh is looked up from the
overlay's name in either scheme — `lh.thickness.sub-01` → `lh.central.sub-01.gii`,
or `sub-01_hemi-L_thickness.shape.gii` → `sub-01_hemi-L_midthickness.surf.gii`,
following the same `Names.tsv` the pipeline wrote it with — then by any
central/midthickness surface in the folder, then by value count against the
templates. A FreeSurfer `surf/` folder has no central surface, so there
`lh.thickness` is shown on `lh.pial` (or `lh.white` when that is missing too),
e.g. `CAT_SurfView ~/subjects/bert/surf/lh.thickness`. The second hemisphere is found from the file name (`lh.`↔`rh.`,
`left`↔`right`, `_hemi-L_`↔`_hemi-R_`), or split off a combined
`mesh.central.*` surface.

```bash
CAT_SurfView lh.thickness.sub-01                       # overlay; the mesh is found
CAT_SurfView lh.central.gii --overlay lh.logP.gii --clip -1.3 1.3 --colorbar
CAT_SurfView --output view.png lh.thickness.sub-01     # render a PNG and exit
CAT_SurfView --views 4 --size 700 520 --output small.png lh.thickness.sub-01
```

`--views` picks the sheet: 6 (the default) as described, 4 without the dorsal
views — lateral below, medial above, the two hemispheres side by side — and 2
with the lateral views alone. The smaller sheets fill the window, above the
colour bar, which makes them the choice for a small picture.

### What a click tells you

Clicking a vertex marks it and reports it in the status bar: hemisphere, vertex
number, millimetre position, the overlay value and — for a −log10(p) map — the
p-value it stands for. With an atlas selected, the region name is part of the
same line:

```
lh vertex 1000    (-8.0, -31.7, 7.9) mm    value 6    p 0.000001    aparc_DK40: superiortemporal
```

`m` jumps to the strongest vertex of the overlay, which is where you usually
want to look first in a statistical map.

### Atlases and their borders

The right-click menu lists the atlases shipped with T1Prep (Desikan-Killiany
DK40, Destrieux a2009s, HCP-MMP1 and four Schaefer parcellations) and can draw
the **region borders** on the surface, as `cat_surf_results` does. An atlas only
fits a surface with the same number of vertices — the 32k templates T1Prep works
with — and a mismatch is reported rather than drawn in the wrong place.

### Surface and underlay

Two independent choices in the menu:

- **Surface** — `central`, `inflated` or `patch` (the flattened map), taken from
  the sibling files of the one you opened; `pial` takes the place of a missing
  `central` (a FreeSurfer subject). Switching keeps the overlay.
- **Underlay** — mean curvature, sulcal depth, or nothing (an even grey). The
  shading always comes from the *folded* surface, so an inflated or flattened
  surface keeps its relief instead of turning blank.

The greys are spread over the middle 96% of the shading values, so the sulci
come out at the same brightness whatever surface is shown. Without an `mc` file
next to it the curvature is computed from the mesh, and a few nearly degenerate
triangles there reach a thousand times the curvature of the folds — scaled to
those, a surface came out an even, bright grey with no sulcal pattern left in
it, brighter or darker depending on the largest spike the mesh happened to
carry.

A flat patch is shown once per hemisphere, the two mirroring each other.

### Volume intensities on the surface

`--volume` (or **Volume › Open NIfTI…**) opens a volume in a linked slice window.
If the surface has no overlay, the volume's intensities where the surface
passes through it are also mapped onto the surface. This is a quick check of
where a pial or white surface was placed:

```bash
CAT_SurfView surf/?h.pial.sub-01.gii surf/?h.central.sub-01.gii \
             surf/?h.white.sub-01.gii --volume mri/msub-01.nii
```

- **One map per surface.** Every surface on the command line is mapped at its
  own vertices, and `←`/`→` steps through the maps, switching the surface with
  them. An `lh.`/`rh.` pair counts as one surface. The maps are named
  `<volume> on <surface>` in the title, the colorbar and the overlay list.
- **One colour scale.** All maps share a range, so the pial surface comes out
  darker than the white one instead of in the same colours.
- **Sampling.** `--sampling` (or **Volume › Sampling on the surface**) sets how
  the volume is read. Both choices use `CAT_Vol2Surf`'s default mapping
  function, the value of largest magnitude:

  | `--sampling` | Reads | `CAT_Vol2Surf` arguments |
  |--------------|-------|--------------------------|
  | `crossing` (default) | the one value where the surface crosses the volume | `-start 0 -end 0 -steps 1` |
  | `band` | the largest of 7 values from −0.5 to 0.5 mm along the normal | `-start -0.5 -end 0.5 -steps 7` (its defaults) |

  Changing the menu entry maps the volume again and keeps the current surface
  on screen.
- **Unfolded surfaces.** An inflated, spherical or flattened surface is read at
  the position of its `central` sibling (or `pial`, when there is no central
  one), since its own vertices are no longer
  inside the brain.
- **Existing overlays win.** An overlay (including a CAT12 `mesh.*` file that
  carries its own values) is never replaced. A new volume replaces the maps of
  the previous one.

The values are computed in memory by the CAT-Surface bindings, the same ones
the pipeline uses for its `intensity_*` maps, so no temporary file is written.
On a T1Prep output they match `lh.intensity_pial`, `lh.intensity_mid` and
`lh.intensity_white` (which T1Prep writes with `--debug`) exactly.

### Cluster table

For a thresholded map, **Clusters…** lists every suprathreshold region with its
peak value, p-value, hemisphere, millimetre coordinate, vertex count, area in
mm² and — with an atlas selected — the region the peak falls in. The threshold
and a minimum cluster size can be changed in the dialog, selecting a row marks
that peak on the surface, and **Save CSV…** writes the table for a paper.

### Colours

Range, clip window, colormap, opacity, inversion and discrete levels live in the
control panel (`Ctrl`/`Cmd+D`). The defaults follow `cat_surf_results`:

- two-sided data is scaled symmetrically, so both tails get the same colours;
- a −log10(p) map is rounded outwards to whole numbers;
- when nothing lies below the negative threshold the range **starts** at the
  threshold, so the whole colormap is spent on the values that are shown;
- changing the threshold moves the range with it.

An overlay comes with a colorbar; `--no-colorbar` leaves it out. For a
−log10(p) overlay it is labelled with the p-values it stands for (0.05, 0.01,
0.001, …) rather than raw numbers, and with `--discrete N` it shows the N
levels of the surface.

What the viewer starts with (colorbar, colormap, opacity, window size, …) is set
in `cat_surf_view_defaults.txt` in the `data` folder of the package;
`--defaults FILE` takes another file of that form instead. Options on the
command line win over it; a value in the file that cannot be read is named and
left out.

---

## Volume viewer

`CAT_VolView` shows three orthogonal slices in an SPM-like layout, in
neurological orientation, with the anatomical direction of each pane edge marked
(L/R/A/P/S/I). Intensities are real intensities: `scl_slope` and `scl_inter`
from the NIfTI header are applied.

```bash
CAT_VolView T1.nii.gz --overlay spmT_0001.nii.gz   # overlay, resampled if needed
CAT_VolView T1.nii.gz --contour p1T1.nii.gz        # segmentation outlined on the T1
CAT_VolView T1.nii.gz --contour p0T1.nii.gz --contour-level 1.5 2.5   # both borders of the grey matter
CAT_VolView wT1.nii.gz --atlas AAL3.nii.gz         # name the region at the cursor (atlas volume in the image's space)
CAT_VolView Template_4_GS.nii.gz,2                 # 4D image, opened at its second volume
```

NIfTI (`.nii`, `.nii.gz`, `.hdr`/`.img` pairs, Analyze 7.5), MINC and MetaImage
are read. A file that does not exist or cannot be read is named with
the reason (`does not exist`, a folder, no permission, empty, or the reader's
complaint such as `Bad NIfTI header`), and the call ends with status 1 before
any window opens. A doubled or missing suffix gets a suggestion:

```
$ CAT_VolView Template_4_GS.nii.gz.nii
[cat_vol_view] Cannot open Template_4_GS.nii.gz.nii: the file does not exist. Did you mean Template_4_GS.nii.gz?
```

### 4D images

A 4D image — a time series, the tissue classes of a template, the x, y and z of
a deformation field (`y_*.nii`) — opens at its first volume, and the
information panel shows the fourth dimension (`113 x 137 x 113 x 3`) and the
volume shown. The **volume** box in the status bar, or the `,` and `.` keys,
switch between the volumes; the box only appears for a 4D image. The display
window is set once for all volumes (the percentiles of all of them) and stays
when another one is shown, so the volumes of a series are compared on one
scale; the histogram shows the volume on screen.

As in SPM, `file.nii,N` names volume N, counted from one — on the command line,
for `--overlay` and `--contour` too (their volume cannot be changed in the
window). A script that needs a figure of each volume calls `CAT_VolView` once
per volume. All volumes are held in memory, so a long fMRI series takes as much
as the file holds uncompressed.

### Overlays and contours

An **overlay** or a **contour** only has to be *registered* to the image: a
different voxel grid is resampled through the millimetre space of the two
headers (nearest neighbour for overlays, so label maps and thresholded
statistics keep their values). That means an atlas, a template or a statistical
map can be shown on a native-space T1. Voxels the overlay has no value for stay
transparent.

Contours outline another volume on the slices — the fastest check of a
registration or a segmentation, as `CheckReg` does it. Several can be shown at
once, each in its own colour, with an editable level. The level is halfway
through the values of the volume unless `--contour-level` names it; with
several levels every `--contour` volume is outlined at each, so
`--contour-level 1.5 2.5` on a label map (`p0`: CSF 1, GM 2, WM 3) draws the
border of the grey matter towards the CSF and the one towards the white
matter. `--no-crosshair` leaves the crosshair out of a figure. Registration is what the
headers say it is: a volume they place outside the image is refused with the
reason, and one that is outlined only where the two overlap says so in the
status bar instead of leaving a slice mysteriously blank.

### Surfaces on the slices

Surfaces given on the command line, dropped on a window, or opened from
`CAT_SurfView` are cut by the three slice planes and drawn as outlines, one
colour per surface (red, green, blue, …) so the hemispheres — or a central and a
pial surface — can be told apart. There are six colours; further surfaces start
with red again.

Which colour went to which surface is printed on the command line, so an outline
on the slices can be traced back to the file it came from:

```
$ CAT_VolView T1.nii.gz lh.central.T1.gii rh.central.T1.gii
[cat_vol_view] Surface outlines on the slices:
[cat_vol_view]   red    lh.central.T1.gii
[cat_vol_view]   green  rh.central.T1.gii
```

A surface added later — dropped on a window, or opened from `CAT_SurfView` — is
reported the same way when it appears.

A surface that carries an overlay keeps the colours it has in the surface viewer:
the per-vertex values are drawn through the same colour table, range and clip
window, so a thickness or statistics map is read against the slices exactly as
against the surface. Where the table leaves values out — clipped, or missing
altogether — the plain colour of that surface shows through, the way the
background surface does in `CAT_SurfView`.

### Reading values and positions

The information panel in the free quadrant lists file name, dimensions (and the
volume shown of a 4D image), voxel size, orientation code, data type and
intensity range, plus the voxel index, mm
position and value under the cursor — and the region name when an atlas is
selected. The status bar repeats the position in **editable** mm and voxel
boxes, so a peak coordinate from a table can be typed in, with buttons for the
origin and the strongest voxel.

The display range starts at the 3rd to 97th percentile of the finite values (NaN
outside the mask of a statistical map and Inf are left out; `--percentile`,
`--no-percentile`, `--range-bkg` change it) and can be dragged over the
**intensity histogram** in the control panel; the two handles are the ends of the
window.

### Several volumes

Up to six volumes open one window each, tiled three per row and titled with the
directory they come from. Their cursors are linked — a click in one moves the
others to the same millimetre position — and what the context menu changes
applies to all of them.

### Zoom

The zoom belongs to the menu: dragging and scrolling do not change it, so the
wheel steps through slices instead. This is deliberate — a right-click opens the
menu and takes the mouse release with it, which otherwise leaves the view
zooming on every mouse move. Uncheck *Zoom → Lock zoom* (or start with
`--free-zoom`) to zoom with the mouse.

### Montage

**Montage…** opens a sheet of slices for a report figure: pick the orientation,
give start, step and stop in millimetres (as in `cat_vol_slice_overlay`) and the
number of columns and rows, or leave the layout on *auto*.

Contours and surface outlines are drawn on the sheet too: every slice carries
the lines the panes show on it, in the same colours, so a segmentation or the
central surfaces can be checked through the whole volume in one figure.

```bash
CAT_VolView T1.nii.gz lh.central.T1.gii rh.central.T1.gii --contour p0T1.nii.gz \
    --montage --orientation coronal --screenshot qc_montage.png
```

---

## Figures from a script

Both viewers render without opening a window, so the same figure can be produced
for a whole study.

```bash
# a montage of a statistical map, thresholded at p<0.05
CAT_VolView T1.nii.gz --montage --slices "25 30 40 80" --columns 4 \
    --overlay spmT_logP.nii.gz --threshold 0.05 --colormap FIRE --colorbar \
    --screenshot figure.png

# the surface equivalent
CAT_SurfView lh.central.gii --overlay lh.logP.gii --clip -1.3 1.3 \
    --colorbar --output figure_surface.png
```

`--slices` takes either a list of millimetre positions (`"25 30 40 80"`) or a
range (`"-40:10:60"` = start:step:stop); leave it out to cover the volume.
`--orientation` picks the plane, `--columns`/`--rows` the layout, `--no-labels`
drops the position labels and `--montage-size W H` sets the pixel size.

The overlay is coloured with `--range`, `--clip`, `--threshold P` (clips a
−log10(p) map at that p-value), `--colormap`, `--opacity`, `--inverse` and
`--discrete N`; the image underneath with `--range-bkg`. `--colorbar` labels a
−log10(p) overlay with p-values, exactly as `cat_surf_results` does.

`CAT_SurfView --output` and `CAT_VolView --screenshot` write a PNG and exit;
when the volume or the overlay cannot be read there is no picture and the exit
status is 1. It is 1 as well when the PNG cannot be written, and for
`CAT_SurfView` when the atlas or the `--volume` cannot be shown.
Neither puts anything on the screen on the way: no window, and on macOS no
icon in the Dock and no change of the keyboard focus, so a loop over a study
can run while you work. (`CAT_SurfView` draws through Qt and therefore still
needs a window system to be there, though nothing is shown in it.) Run
`CAT_VolView --help` or `CAT_SurfView --help` for the full list.

---

## macOS application bundles

`t1prep-make-apps` wraps both viewers as `.app` bundles for the Dock and Finder:
double-click to pick a file, or drop files onto the icon. The first interactive
start of either viewer creates them by itself, in `/Applications` or, when
that is not writable, in `~/Applications`; set
`T1PREP_NO_APPS=1` to prevent that.

The bundles declare the file types they can open, so *Open With* offers them in
Finder. `.nii` and `.gii` can be owned outright; `.nii.gz` is a gzip archive to
macOS, so the viewer can only be offered as an alternative for it. See
[scripts/README.md](../scripts/README.md#make_macos_appssh) for the details of
registering them as the default.

A double-clicked file is opened whether or not a viewer is already running: with
a window open, another volume joins it in a linked window and a surface is
outlined on its slices, as if it had been dropped there. Should a viewer fail to
start, the bundle reports the reason in a dialog and keeps the whole report in
`~/Library/Logs/T1Prep/`.

Rebuild the bundles with `t1prep-make-apps` after updating T1Prep, so they name
the interpreter of the current installation and the architectures it is built
for. Without those, macOS starts a bundle whose launcher is a script under
Rosetta on Apple silicon, where an arm64 build of VTK or of the T1Prep
extensions cannot be loaded and the viewer dies before its first window.

---

## Keyboard reference

Both viewers list their keys with `h`, and both offer everything else through a
right-click menu.

**CAT_SurfView**

| Key | Does |
|-----|------|
| `u` `d` `l` `r` | rotate up, down, left, right (shift: 1°, ctrl: 180°) |
| `b` / `o` | flip the view / reset it |
| `m` | go to the strongest vertex of the overlay |
| `←` `→` | step through overlays (or meshes) |
| `+` `-` | zoom in and out (the mouse does not zoom) |
| `g` | save a screenshot |
| `w` / `s` | wireframe / shaded |
| `Ctrl`/`Cmd+D` | show or hide the control panel |

**CAT_VolView**

| Key | Does |
|-----|------|
| arrows, `PgUp`/`PgDn` | step through slices (one, or ten) |
| `,` `.` | previous, next volume of a 4D image |
| `+` `-` `0` | zoom in, out, whole volume |
| `o` / `m` | go to the origin / to the strongest voxel |
| `c` `a` `i` `n` `p` | crosshair, orientation letters, information, raw voxels, panel |
| `s` | save a screenshot |

Dropping files on a window opens them: in `CAT_VolView` a volume opens in a
linked window, **shift** makes it the overlay and **alt** outlines it; in
`CAT_SurfView` a mesh replaces the surface, an overlay is displayed and an
`.annot` becomes the atlas.

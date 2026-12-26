"""Unified segmentation in place of deepbet, the affine fit and deepmriprep's networks.

``--unified-seg`` hands the first stages of the volume pipeline to
``cat_surf.vol_unified_seg`` (cat-surf >= 1.2.7): SPM's unified segmentation
-- a mixture of Gaussians per class, a smooth bias field and tissue priors --
whose priors, a series of shooting templates with six classes (GM, WM, CSF,
bone, soft tissue, air), are deformed onto the image by geodesic shooting.
The model covers the whole head, so it replaces three stages:

- the affine registration to MNI152NLin2009cAsym (deepmriprep's torchreg fit);
- the label map with partial volumes and the bias-corrected image
  (deepmriprep's segmentation networks and T1Prep's first bias correction);
- the brain mask, from the posteriors of GM, WM and CSF (deepbet's networks).

The segmentation is computed on the 0.5 mm working grid, where deepmriprep's
networks segment, not at the resolution of the scan.  That takes two passes:

1. The affine registration, on the unfiltered scan as it is, and the
   decision whether the scan is skull-stripped.  ``vol_unified_seg``
   registers first, on sampling lattices of its own, so the sampling and
   iteration settings of :data:`AFFINE_PASS` change nothing of the affine
   (it came out bit-identical); they only make the rest of this pass, which
   is discarded, as short as the library allows (10.5 s instead of 39.5 s on
   IXI199, the affine itself 2.7 s).  The options of the registration itself
   are named there.
2. The segmentation, on the scan denoised by T1Prep's initial SANLM filter
   and resampled onto the working grid through that affine (quadratic
   B-spline, as the affine registration resamples the brain), with the
   affine fixed: the label map, the corrected image and the posteriors come
   out on the working grid and are not resampled again.

The second pass runs with :data:`UNIFIED_SETTINGS`; everything else keeps
cat-surf's defaults (``cat_surf.vol_unified_seg_defaults()``).

A skull-stripped scan is recognised in the first pass, on the scan as it
came: where the registered templates have bone or soft tissue, it holds data
in few voxels.  The library then registers it a second time as a brain
alone, and the second pass segments it with the brain classes alone where
it holds data and none outside.  The second pass is told the decision
rather than making it again on the resampled scan.  Voxels without data in
the scan stay without data on the working grid: the B-spline runs out over a
voxel and a half beside the last voxel with data, and the SANLM filter
fills voxels at that edge as well, which on a stripped scan left a rim of
113 ml darker than CSF that pulled the intensities of the tissues with it.

The SANLM filter runs on the scan at its own resolution, before the
resampling, and neither of the library's filters runs (cat-surf denoises by
ORNLM by default and adds noise of 4% of white matter to the estimation;
both are off here).  On the resampled scan the
noise is no longer white: the library estimated it at 0.19% of the range on
IXI199 instead of 2.06%, its filter hardly filtered, and the GM/WM boundary
of the label map, which follows the intensity of every voxel through the
partial volume model, came out with two to three times the topology
defects (Euler numbers of the hemispheres 508/602 against 290/404 on
IXI199, 1644/1492 against 560/512 on HR075).  The parameters are then
estimated from the filtered image, which CAT-Surface found to narrow the
Gaussian of white matter; adding the scan's own noise back for the
estimation (``noise``) did not help: a better label RMSE on two of three
images, but more defects on two, and worse in every measure on the phantom
below.  Adding noise for the estimation, as cat-surf does by default
(``est_noise`` 0.04), was worse on that phantom (label RMSE 0.204 against
0.183, soft Dice of GM/WM 0.937/0.951 against 0.954/0.966) and gave more
topology defects; cat-surf's ORNLM filter in place of SANLM gave more defects
in six of eight images (HR075 6214 against 4681).

A segmentation at the resolution of the scan, its label map resampled
onto the working grid by B-spline, had fewer defects still (136/216 on
IXI199, 46/28 against 180/106 on ADNI_005), but on the simulated HR075 with
its known ground truth (``evaluation/data/phantom``, SNR 25, bias 45) GM and
WM were less accurate than at 0.5 mm: soft Dice 0.906/0.943 against
0.916/0.949 (the networks: 0.886/0.930); see ``docs/usage.md``.
"""

from __future__ import annotations

import os

import cat_surf
import fill_voids
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage

from ._atlas import resolve_template_file
from .utils import bspline_grid_sample, reoriented_nifti

#: The shooting templates the priors come from, coarse to fine: the series
#: the default registration shoots onto (:data:`t1prep._shoot.SHOOT_TEMPLATES`,
#: 1.5 mm, MNI152NLin2009cAsym), with six classes -- GM, WM, CSF, bone, soft
#: tissue and air.  The registration reads only GM and WM.
UNIFIED_TEMPLATES = tuple(f"Template_{k}_GS" for k in range(5))

#: Number of classes a template of :data:`UNIFIED_TEMPLATES` must hold.
N_CLASSES = 6

#: Lower bound of every prior, SPM's ``tiny``.  The templates keep GM and WM
#: as CAT12's shooting templates hold them, zeros included, and leave the
#: other classes zero where GM and WM fill a voxel; the library only adds
#: 1e-9 before the logarithm, so a zero would forbid the class there.
TEMPLATE_FLOOR = 1e-4

#: T1Prep's setting of the segmentation (the second pass).  Every option
#: whose default cat-surf has changed, or may change, is named here: T1Prep's
#: results must not move with the version of the library.
#:
#: - ``samp``, ``biasfwhm``: estimate the parameters on voxels 2 mm apart
#:   (cat-surf: 3 mm) and allow a bias field as fine as 45 mm FWHM (cat-surf:
#:   60 mm up to 1.2.6, 45 mm since).  It was 30 mm: on simulated scans of
#:   three brains that made the label map less accurate unless the field was
#:   strong and very local, and in one atrophic brain it added 38 ml of white
#:   matter.  20 mm was tested on one brain and worse still.
#: - ``bias_levels`` 2: the bias field is fitted from coarse to fine, first
#:   with knots four times as far apart as ``biasfwhm`` asks for, then twice,
#:   then at the final distance.  T1Prep 0.9.8 fitted the final field at once.
#:   On six simulated scans the label map got a little more accurate (RMSE
#:   0.163 -> 0.161); on 18 real scans the thickness is as far from CAT26's
#:   and FreeSurfer 8's as before.
#: - ``sanlm``, ``ornlm``, ``est_noise``: the image is denoised by T1Prep's
#:   initial SANLM filter before, at the resolution of the scan, so neither
#:   filter of the library runs, and no noise is added for the estimation
#:   (see the module notes).
#: - ``cleanup`` 3: SPM's light cleanup of the brain classes followed by
#:   CAT-SPM's ``cleanup_brain``.
#: - ``pve_gm_vote``: the intensity of pure grey matter is the middle one of
#:   three estimates, which corrects atrophic brains.
#: - ``pve_gm_tol`` 0.32: if that intensity still lies further than this from
#:   where the templates find grey matter (as a share of the way from CSF to
#:   white matter), theirs replaces it.  At 0.35, cat-surf's default up to
#:   1.2.6, a hydrocephalus with 0.348 was missed.  With the field from
#:   coarse to fine the vote corrects that scan already; the largest distance
#:   left among 19 scans is 0.18, on one with motion artefacts.
#: - ``pve_mrf`` -1: the Markov random field inside the partial volume model,
#:   with its weight from the noise of the image.  On the SANLM-filtered
#:   scans measured (eight) the weight came out 0, so it changed nothing
#:   there; it costs some 6 s and 28 bytes per voxel of the working grid.
#: - ``regstr`` 1: the shooting that deforms the priors runs every scheduled
#:   iteration instead of leaving a level early (cat-surf: 0.5).  With the
#:   early switch the template's CSF stayed in the narrow sulci of young
#:   brains, and 40-83 ml of their grey matter became CSF (9 of 60 adults of
#:   ds005270).  This is the deformation of the segmentation only; the one
#:   for VBM is :data:`t1prep._shoot.SHOOT_SETTINGS` and stays at 0.5.
#: - ``step_control``: a step of that shooting is kept only if it does not
#:   lower the penalised likelihood of the scan.  Without it, at ``regstr``
#:   1, the deformation of one NKI scan in 250 ran away (Jacobian
#:   determinants up to 1638) and 300 ml of its brain became bone and soft
#:   tissue; the template's soft tissue and grey matter have the same
#:   intensity there.  :func:`shooting_qa` flags such a run.
UNIFIED_SETTINGS = {"samp": 2.0, "biasfwhm": 45.0, "bias_levels": 2,
                    "sanlm": False, "ornlm": False, "est_noise": 0.0,
                    "cleanup": 3, "pve_gm_vote": True, "pve_gm_tol": 0.32,
                    "pve_mrf": -1.0, "regstr": 1.0, "step_control": True}

#: The first pass, of which only the affine and the decision whether the scan
#: is skull-stripped are kept (see the module notes).  ``nits`` below 5 is
#: refused by the library.  The registration is cat-surf's class-weighted one
#: on template 1 (``affine_weight``, ``tpl_affine``), from the unfiltered scan
#: (``ornlm`` off); ``skullstripped`` -1 lets the library find out whether
#: the scan holds a brain alone, which it then registers a second time.
AFFINE_PASS = {"sanlm": False, "ornlm": False, "samp": 8.0, "lowres": 6.0,
               "biasfwhm": 0.0, "tol": 1e-2, "nits": 10,
               "affine_weight": True, "tpl_affine": 1, "skullstripped": -1}

#: The first cat-surf release that knows every option above.
MIN_CAT_SURF = "1.2.7"

#: :func:`shooting_qa` flags a deformation of the priors with Jacobian
#: determinants above this (template volume per template volume): the
#: level at which CAT's hot-spot filter starts to correct the velocity.
SHOOTING_DET_MAX = 20.0

#: Posterior of the brain (GM + WM + CSF) at which a voxel joins the mask.
BRAIN_THRESHOLD = 0.5

#: 26-connectivity, as deepbet keeps its largest component.
_CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)


def _template_file(name: str, template_dir=None) -> str:
    """Path of a six-class template, in *template_dir* or T1Prep's template folder."""
    if template_dir is None:
        return resolve_template_file(name, ".nii.gz")
    path = os.path.join(os.fspath(template_dir), f"{name}.nii.gz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Template file '{name}.nii.gz' not found in {template_dir}")
    return path


def _unknown_options() -> list:
    """The options T1Prep passes that the installed cat-surf does not know.

    ``cat_surf.vol_unified_seg_defaults()`` lists every option of the
    library; an older cat-surf would refuse the call with a TypeError only
    after the first pass had started.
    """
    try:
        known = set(cat_surf.vol_unified_seg_defaults())
    except Exception:       # no such function, or not one that reports options
        return sorted({*AFFINE_PASS, *UNIFIED_SETTINGS})
    return sorted({*AFFINE_PASS, *UNIFIED_SETTINGS} - known)


def check_available(template_dir=None) -> None:
    """Raise if the unified segmentation cannot run: cat-surf too old, templates missing.

    Args:
        template_dir: Folder with the six-class templates; default: T1Prep's
            template folder.
    """
    unknown = _unknown_options() if hasattr(cat_surf, "vol_unified_seg") else []
    if not hasattr(cat_surf, "vol_unified_seg") or unknown:
        # a build that carries the right version can still lack an option (a
        # checkout between releases), so the options are named as well
        lacks = f" and does not know {', '.join(unknown)}" if unknown else ""
        raise RuntimeError(
            f"--unified-seg needs cat-surf >= {MIN_CAT_SURF}, but "
            f"{getattr(cat_surf, '__version__', 'an older version')} is installed{lacks}: "
            "pip install --upgrade cat-surf"
        )
    for name in UNIFIED_TEMPLATES:
        try:
            path = _template_file(name, template_dir)
        except FileNotFoundError:
            where = template_dir if template_dir is not None else "T1Prep's template folder"
            raise RuntimeError(
                f"The unified segmentation needs the six-class shooting templates, "
                f"but {name}.nii.gz is not in {where}."
            ) from None
        shape = nib.load(path).shape
        if len(shape) != 4 or shape[3] != N_CLASSES:
            # CAT12's own Template_*_GS hold GM, WM and the background
            raise RuntimeError(
                f"The unified segmentation needs shooting templates with {N_CLASSES} classes "
                f"(GM, WM, CSF, bone, soft tissue, air), but {path} has "
                f"{shape[3] if len(shape) == 4 else 1}."
            )


def unified_templates(template_dir=None):
    """Load the six-class shooting templates.

    Args:
        template_dir: Folder with ``Template_{0..4}_GS.nii.gz`` of six
            classes; default: T1Prep's template folder.

    Returns:
        The five templates as float32 arrays (X, Y, Z, 6) in their stored
        orientation, coarse to fine, and their voxel-to-world matrix.  Every
        class is raised to :data:`TEMPLATE_FLOOR` and the classes of every
        voxel renormalised to sum to one.
    """
    images = [nib.load(_template_file(name, template_dir)) for name in UNIFIED_TEMPLATES]
    templates = []
    for img in images:
        tpl = img.get_fdata(dtype=np.float32)
        if tpl.ndim != 4 or tpl.shape[3] != N_CLASSES:
            raise ValueError(f"{img.get_filename()}: expected {N_CLASSES} classes, got shape {tpl.shape}")
        np.maximum(tpl, np.float32(TEMPLATE_FLOOR), out=tpl)
        tpl /= tpl.sum(axis=-1, keepdims=True)
        templates.append(tpl)
    return templates, images[0].affine


def _voxels_from_grid(shape) -> np.ndarray:
    """4x4 matrix from ``grid_sample`` coordinates to voxel indices of a RAS array.

    ``grid_sample`` reads a (D, H, W) volume with the channels of its grid in
    reversed order -- the first one runs along W, the last axis -- and, with
    ``align_corners``, puts -1 and +1 on the centres of the corner voxels.
    """
    half = (np.asarray(shape[:3], dtype=np.float64) - 1.0) / 2.0
    matrix = np.eye(4)
    matrix[:3, :3] = 0.0
    for axis in range(3):
        matrix[axis, 2 - axis] = half[axis]
        matrix[axis, 3] = half[axis]
    return matrix


def grid_affine(world, image_mat, image_shape, grid_mat, grid_shape) -> np.ndarray:
    """The affine of deepmriprep's registration from a world-space mapping.

    Args:
        world: 4x4 mapping from image to template millimetres (SPM's
            ``Affine``, as ``vol_unified_seg`` returns it).
        image_mat, image_shape: Voxel-to-world matrix and shape of the image
            in RAS order.
        grid_mat, grid_shape: The same for the working grid, in template
            millimetres.

    Returns:
        The 4x4 matrix that maps the ``grid_sample`` coordinates of the
        working grid to those of the image (``align_corners=True``), which
        is what ``Preprocess.run_affine_register`` returns as ``affine``.
    """
    return (
        np.linalg.inv(_voxels_from_grid(image_shape))
        @ np.linalg.inv(np.asarray(image_mat, dtype=np.float64))
        @ np.linalg.inv(np.asarray(world, dtype=np.float64))
        @ np.asarray(grid_mat, dtype=np.float64)
        @ _voxels_from_grid(grid_shape)
    )


def _sampling_grid(affine: np.ndarray, shape) -> torch.Tensor:
    """``grid_sample`` positions of the voxels of a grid of *shape* under *affine*."""
    return F.affine_grid(
        torch.from_numpy(np.asarray(affine, dtype=np.float64)[None, :3]).float(),
        [1, 3, *shape[:3]],
        align_corners=True,
    )


def _on_grid_nearest(mask: np.ndarray, grid: torch.Tensor) -> np.ndarray:
    """A boolean volume at the positions of *grid*: the value of the nearest voxel.

    Positions outside the volume are False.
    """
    return F.grid_sample(
        torch.from_numpy(mask.astype(np.float32))[None, None],
        grid, mode="nearest", padding_mode="zeros", align_corners=True,
    )[0, 0].numpy() > 0.5


def affine_registration(data, mat, templates, template_mat, verbose=False):
    """The first pass: the affine registration of the scan to the templates.

    Args:
        data: The unfiltered scan in RAS order, float32.
        mat: Its voxel-to-world matrix.
        templates, template_mat: :func:`unified_templates`.
        verbose: Print what the library does.

    Returns:
        ``(world, params)``: the 4x4 mapping from scan to template
        millimetres and the library's summary of the pass.
    """
    result = cat_surf.vol_unified_seg(
        data, templates, mat, template_mat, prob=False, label=False,
        corrected=False, verbose=int(verbose), **AFFINE_PASS,
    )
    return np.asarray(result["params"]["affine"], dtype=np.float64), result["params"]


def _checked_world(world) -> np.ndarray:
    """A registration handed in by the caller, as a 4x4 float64 array, or an error."""
    world = np.asarray(world, dtype=np.float64)
    if world.shape != (4, 4) or not np.all(np.isfinite(world)):
        raise ValueError(f"world must be a finite 4x4 matrix, not one of shape {world.shape}")
    if not np.allclose(world[3], [0.0, 0.0, 0.0, 1.0]):
        raise ValueError("world must be an affine matrix: its last row is 0 0 0 1")
    if abs(np.linalg.det(world[:3, :3])) < 1e-6:
        raise ValueError("world is singular")
    return world


def default_working_grid() -> nib.Nifti1Image:
    """T1Prep's 0.5 mm working grid, on which the segmentation is computed.

    The grid of :attr:`t1prep.stages.preprocess.Preprocess.affine_template`:
    deepmriprep's affine template with the geometry of its content.  No
    network is loaded for it.
    """
    from .stages.preprocess import Preprocess

    return Preprocess(no_gpu=True).affine_template


def segment(t1: nib.Nifti1Image, t1_raw: nib.Nifti1Image,
            working_grid: nib.Nifti1Image = None, verbose: bool = False, on_step=None,
            template_dir=None, deformation: bool = False, world=None) -> dict:
    """Unified segmentation of the input on the 0.5 mm working grid.

    The scan goes in in RAS storage order: the lattices the affine and the
    parameters are estimated on follow the stored voxels, and a copy of the
    same scan in another storage order gave other results.

    Args:
        t1: The input denoised by T1Prep's SANLM filter: what is segmented.
        t1_raw: The input as it came, on the grid of *t1*: what the affine
            is estimated from.
        working_grid: The 0.5 mm working grid; default: :func:`default_working_grid`
            (``Preprocess.affine_template``).
        verbose: Print the stages and parameters of the fit.
        on_step: Called with ``"segmentation"`` between the two passes
            (progress reporting).
        template_dir: Folder with the six-class templates; default: T1Prep's
            template folder (see :func:`unified_templates`).
        deformation: Also return the deformation between the working grid
            and the templates, for callers that bring an atlas or another
            map of the template space onto the working grid.
        world: The affine registration of this scan, from scan to template
            millimetres, as :func:`affine_registration` returns it; the
            first pass is then skipped.  For a caller that needs the
            registration before it can choose the working grid, e.g. a grid
            along the axes of the scan, which has to be handed over in
            template millimetres; it would otherwise run twice.  Default:
            estimated here.

    Returns:
        A dict: ``affine`` (4x4, :func:`grid_affine`), ``prob`` (posteriors of
        the six classes times 255), ``label`` (0 background, 1 CSF, 2 GM,
        3 WM, with partial volumes) and ``corrected`` (the denoised,
        bias-corrected scan) on the RAS-ordered working grid, ``grid``
        (that grid as an image), ``world`` (scan to template millimetres),
        ``native_mat`` and ``native_shape`` (the RAS-ordered grid of the
        scan), ``params`` and ``affine_params`` (cat-surf's summaries of the
        two passes; ``affine_params`` is None when *world* was given).  With *deformation* also ``iy`` ((X, Y, Z, 3), for every
        voxel of the working grid the template voxel it maps to, 0-based and
        NaN where undefined), ``y`` (for every template voxel the voxel of
        the working grid it pulls from) with its Jacobian determinant
        ``jac``, and ``template_mat`` (voxel-to-world matrix of the
        templates).
    """
    check_available(template_dir)
    if working_grid is None:
        working_grid = default_working_grid()
    image = nib.as_closest_canonical(t1_raw)
    data = np.nan_to_num(image.get_fdata(dtype=np.float32))
    denoised = nib.as_closest_canonical(t1)
    if denoised.shape[:3] != image.shape[:3] or not np.allclose(denoised.affine, image.affine):
        raise ValueError("the denoised and the unfiltered input must share their grid")
    grid_img = nib.as_closest_canonical(working_grid)
    shape = grid_img.shape[:3]
    templates, template_mat = unified_templates(template_dir)

    if world is None:
        world, affine_params = affine_registration(
            data, image.affine, templates, template_mat, verbose=verbose
        )
        # the first pass has seen the whole scan and, for a brain alone,
        # registered it a second time: its decision holds for the second
        skullstripped = int(bool(affine_params.get("skullstripped", False)))
    else:
        world, affine_params = _checked_world(world), None
        skullstripped = -1      # the library decides, from the scan on the grid
    affine = grid_affine(world, image.affine, data.shape, grid_img.affine, shape)
    if on_step is not None:
        on_step("segmentation")

    # The denoised scan on the working grid.  Background that is exactly 0 in
    # the scan as it came (defaced, stripped or zero-filled) is 0 there, which
    # the library reads as no data.
    grid = _sampling_grid(affine, shape)
    has_data = _on_grid_nearest(data != 0, grid)
    del data
    data = np.nan_to_num(denoised.get_fdata(dtype=np.float32))
    on_grid = bspline_grid_sample(
        torch.from_numpy(data)[None, None],
        grid,
        align_corners=True,
        prefilter=True,
        mask_value=0,
    )[0, 0].numpy()
    # The spline runs out over a voxel and a half beside the last voxel with
    # data, and the SANLM filter fills voxels at that edge too.  For a
    # skull-stripped scan, where whatever holds data is brain, that rim was
    # 113 ml of CSF darker than CSF, which took the tissue intensities with
    # it (see the module notes).
    on_grid[~has_data] = 0.0
    del data, grid, has_data
    result = cat_surf.vol_unified_seg(
        on_grid,
        templates,
        grid_img.affine,
        template_mat,
        affine=np.eye(4),
        affine_mode="fixed",
        prob=True,
        label=True,
        corrected=True,
        deformation=bool(deformation),
        inverse=bool(deformation),
        verbose=int(verbose),
        skullstripped=skullstripped,
        **UNIFIED_SETTINGS,
    )
    del templates, on_grid
    extra = {}
    if deformation:
        extra = {"iy": result["iy"], "y": result["y"], "jac": result["jac"],
                 "template_mat": np.asarray(template_mat, dtype=np.float64)}
    return {
        **extra,
        "affine": affine,
        "prob": result["prob"],
        "label": result["label"],
        "corrected": result["corrected"],
        "grid": grid_img,
        "world": world,
        "native_mat": np.asarray(image.affine, dtype=np.float64),
        "native_shape": tuple(image.shape[:3]),
        "params": result["params"],
        "affine_params": affine_params,
    }


def _largest_filled(mask: np.ndarray) -> np.ndarray:
    """The largest 26-connected component of *mask*, its cavities filled."""
    labels, n = ndimage.label(mask, structure=_CONNECTIVITY)
    if n == 0:
        raise RuntimeError("the unified segmentation found no brain")
    if n > 1:
        mask = labels == np.bincount(labels[labels > 0]).argmax()
    return fill_voids.fill(mask)


def brain_mask(prob: np.ndarray, threshold: float = BRAIN_THRESHOLD) -> np.ndarray:
    """The brain: where GM, WM and CSF together reach *threshold*.

    Kept as deepbet keeps its mask: the largest 26-connected component, with
    the cavities inside it filled.

    Args:
        prob: (X, Y, Z, 6) posteriors times 255, GM, WM and CSF first.
        threshold: Posterior of the brain at which a voxel belongs to it.

    Returns:
        A boolean array on the grid of *prob*.
    """
    brain = prob[..., :3].sum(axis=-1, dtype=np.uint16)
    return _largest_filled(brain >= np.uint16(np.ceil(threshold * 255)))


def to_native(mask_large: np.ndarray, seg: dict) -> np.ndarray:
    """The brain mask of the working grid on the grid of the scan (RAS order)."""
    grid = _sampling_grid(np.linalg.inv(seg["affine"]), seg["native_shape"])
    sampled = F.grid_sample(
        torch.from_numpy(mask_large.astype(np.float32))[None, None],
        grid, mode="bilinear", align_corners=True,
    )[0, 0].numpy()
    return _largest_filled(sampled >= 0.5)


def to_working_grid(mask: np.ndarray, seg: dict) -> np.ndarray:
    """A mask on the grid of the scan (RAS order), on the working grid."""
    grid = _sampling_grid(seg["affine"], seg["grid"].shape)
    return F.grid_sample(
        torch.from_numpy(mask.astype(np.float32))[None, None],
        grid, mode="bilinear", align_corners=True,
    )[0, 0].numpy() >= 0.5


def native_brain(t1: nib.Nifti1Image, mask: np.ndarray):
    """The skull-stripped image and its mask, as the skull-stripping stage returns them.

    Args:
        t1: The denoised input.
        mask: Its brain mask in RAS order.

    Returns:
        ``(brain, mask)`` in the storage order, affine and header of *t1*;
        the mask as uint8.
    """
    data = nib.as_closest_canonical(t1).get_fdata(dtype=np.float32)
    data[~mask] = 0.0
    brain = reoriented_nifti(data, t1.affine, t1.header)
    mask_img = reoriented_nifti(mask.astype(np.uint8), t1.affine, t1.header)
    mask_img.header.set_data_dtype(np.uint8)
    return brain, mask_img


def working_grid_maps(seg: dict, mask_large: np.ndarray):
    """Hand the segmentation on in the form of deepmriprep's stages.

    Args:
        seg: Result of :func:`segment`.
        mask_large: The brain mask on the working grid.

    Returns:
        ``(affine, brain_large, p0_large)``: the affine as a 4x4 DataFrame and
        the corrected brain and the label map on the working grid, both cut
        to the mask.
    """
    grid_img = seg["grid"]
    brain = np.where(mask_large, np.nan_to_num(seg["corrected"]), 0.0).astype(np.float32)
    label = np.where(mask_large, seg["label"], 0.0).astype(np.float32)
    header_fp32 = grid_img.header.copy()
    header_fp32.set_data_dtype(np.float32)
    return (
        pd.DataFrame(seg["affine"]),
        reoriented_nifti(brain, grid_img.affine, header_fp32),
        reoriented_nifti(label, grid_img.affine, grid_img.header),
    )


def shooting_qa(params: dict) -> list:
    """Why the deformation of the priors is not to be trusted, if it is not.

    The segmentation deforms its priors by geodesic shooting, and where the
    intensities of the scan do not tell two classes of the templates apart
    the deformation can run away: the brain of the templates then expands
    over the head, and what it leaves behind becomes bone or soft tissue.
    cat-surf's step control (``step_control``) prevents that; before it the
    only guard was CAT's hot-spot filter, which does not stop it.  Signs of
    a run away, from cat-surf's summary of the shooting:

    - Jacobian determinants above :data:`SHOOTING_DET_MAX`,
    - folded voxels (a determinant of 0 or below),
    - corrections by the hot-spot filter, which steps in above the same
      level.

    Args:
        params: cat-surf's summary of the segmentation (second pass).

    Returns:
        The reasons, empty if there is none (also when cat-surf reports no
        shooting).
    """
    shooting = params.get("shooting") or {}
    det_max = shooting.get("det_max")
    det_min = shooting.get("det_min")
    hotspot = shooting.get("hotspot_corrections")
    reasons = []
    if det_max is not None and det_max > SHOOTING_DET_MAX:
        reasons.append(f"Jacobian determinants up to {det_max:.3g}")
    if det_min is not None and det_min <= 0:
        reasons.append(f"folded voxels (smallest Jacobian determinant {det_min:.3g})")
    if hotspot:
        reasons.append(f"{hotspot} corrections by the hot-spot filter")
    return reasons


def report_entry(params: dict, affine_params: dict = None, world=None) -> dict:
    """What the run report records of the unified segmentation.

    Args:
        params: cat-surf's summary of the segmentation (second pass).
        affine_params: Its summary of the affine registration (first pass).
        world: The affine from scan to template millimetres.  The volumes of
            the classes are cat-surf's, measured on the working grid in
            template space; they are scaled to the scan with it.  Bone, soft
            tissue and air are counted inside the box of the working grid
            only.

    Returns:
        The entry: method, templates, resolution, denoising, ``settings``
        (:data:`UNIFIED_SETTINGS`), ``skullstripped`` (whether the scan was
        segmented as a brain alone) with ``head_coverage`` (the share of the
        templates' bone and soft tissue in which the scan holds data, from
        the first pass), the mutual information of the affine registration,
        the log-likelihood, the estimated noise, the volumes of the classes
        in the scan, the shooting iterations, cat-surf's summary of the
        shooting (``shooting``: iterations, Jacobian determinants, hot-spot
        corrections and the steps the step control halved and undid; keys an
        older cat-surf does not report are None), the reasons of
        :func:`shooting_qa` (``shooting_qa``) and the run time.
    """
    shooting = params.get("shooting", {})
    affine_params = affine_params or {}
    scale = 1.0
    if world is not None:
        scale = 1.0 / abs(float(np.linalg.det(np.asarray(world, dtype=np.float64)[:3, :3])))
    volumes = [round(v * scale, 2) for v in params.get("volume_ml", [])]
    return {
        "method": "unified",
        "templates": UNIFIED_TEMPLATES[0].replace("_0_", "_<k>_"),
        "resolution_mm": 0.5,
        "denoising": "SANLM at the resolution of the scan, before resampling",
        "settings": dict(UNIFIED_SETTINGS),
        "skullstripped": params.get("skullstripped"),
        "head_coverage": affine_params.get("head_coverage"),
        "affine_mutual_information": affine_params.get("affine_mutual_information"),
        "log_likelihood": params.get("ll"),
        "noise_estimated": affine_params.get("noise_estimated"),
        "volume_native_ml": dict(zip(params.get("classes", []), volumes)),
        "shooting_iterations": shooting.get("iterations"),
        "shooting": {key: shooting.get(key) for key in (
            "iterations", "det_min", "det_max", "hotspot_corrections",
            "step_halvings", "steps_reverted")},
        "shooting_qa": shooting_qa(params),
        "time_s": (params.get("time_s", {}).get("total") or 0.0)
        + (affine_params.get("time_s", {}).get("total") or 0.0),
    }

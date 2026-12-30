"""The segmentation of a scan: libCAT's (``cat_surf.vol_segment``) in T1Prep's terms.

libCAT runs the whole chain, the same as its tool ``CAT_VolSegment``: denoising,
registration, skull-strip and segmentation by T1Prep's networks (or the unified
segmentation in their place), bias correction, removal of dura and blood
vessels, local normalisation, AMAP, white matter hyperintensities, the
deformation to the templates and the maps of the hemispheres.  This module hands
it the templates and atlases of CAT-Templates and the networks, and holds the
result (:class:`Segmentation`) with what T1Prep's outputs need of it.
"""

from __future__ import annotations

import cat_surf
import nibabel as nib
import numpy as np
from scipy.ndimage import (
    affine_transform,
    distance_transform_edt,
    map_coordinates,
    uniform_filter,
)

from ._atlas import resolve_template_file
from .utils import reoriented_nifti

#: The shooting templates for MNI152NLin2009cAsym, coarse to fine: GM, WM, CSF,
#: bone, soft tissue and air.
TEMPLATES = tuple(f"Template_{k}_GS" for k in range(5))

#: The atlases of ``cat_surf.vol_segment`` by its keywords.
ATLASES = {
    "atlas": "IBSR",
    "guard": "Neuromorphometrics",
    "vessels": "cat_angiogram",
    "lesions": "cat_wmh",
}

#: The deformation ``--fmriprep`` gets: every scheduled iteration with half of
#: CAT12's regularisation, the best label accuracy in T1Prep's evaluation
#: (+0.028 Dice over the default, CAT12's own setting, on Mindboggle-101).  Not
#: for VBM: its Jacobians vary more between subjects, which the modulated maps
#: inherit (in 60 children and 60 adults the mean T for age fell by 12 % and
#: 9 %).
DEFORM_FMRIPREP = {"deform_regstr": 1.0, "deform_reg_scale": 0.5}

#: The steps a run always goes through, as libCAT names them, and what the
#: progress bar says.  ``scripts/T1Prep`` counts them.
STEPS = {
    "affine registration": "Affine registration",
    "denoising": "Denoising",
    "skull-stripping": "Skull-stripping",
    "segmentation": "Segmentation",
    "deformation": "Geodesic shooting",
    "local normalisation": "Local normalisation",
    "hemispheres": "Hemispheres",
}


def template(name: str) -> nib.Nifti1Image:
    """The template or atlas *name* of CAT-Templates."""
    return nib.load(resolve_template_file(name, ".nii.gz"))


def check_templates() -> None:
    """Raise a RuntimeError if the templates are not those with six classes."""
    for name in TEMPLATES:
        shape = template(name).shape
        if len(shape) != 4 or shape[3] != 6:    # CAT12's own hold GM, WM and background
            raise RuntimeError(
                f"The segmentation needs shooting templates with 6 classes (GM, WM, CSF, bone, "
                f"soft tissue, air), but {name} has {shape[3] if len(shape) == 4 else 1}."
            )


def _shooting_templates() -> tuple:
    """The shooting templates and their affine, as ``cat_surf.vol_segment`` takes them."""
    images = [template(name) for name in TEMPLATES]
    return [np.asanyarray(t.dataobj, dtype=np.float32) for t in images], images[0].affine


def finite(data: np.ndarray) -> np.ndarray:
    """*data* with 0 where it is not finite, as in the background of a computed map."""
    return np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)


def strip_skull(t1: nib.Nifti1Image, networks, denoised: bool = False) -> tuple:
    """Skull-strip *t1*.

    Args:
        t1: The scan.
        networks: :class:`t1prep.nn.networks.Networks`, for deepbet's networks;
            None: by the unified segmentation.
        denoised: Denoise the scan first, and return it so.

    Returns:
        ``(brain, mask)``: the scan without what is not brain, and the mask as
        0 and 1 in uint8.
    """
    data = finite(np.asanyarray(t1.dataobj, dtype=np.float32))
    data = data[..., 0] if data.ndim == 4 else data
    if networks is None:
        result = cat_surf.vol_segment(
            data, t1.affine, *_shooting_templates(), denoised=denoised)
        data, mask = result.get("denoised", data), result["label"] >= 0.5
    else:
        if denoised:
            data = np.asanyarray(denoise(like(t1, data, np.float32)).dataobj)
        mask, _ = cat_surf.vol_brainnet_strip(data, t1.affine, networks)
        networks.release()
    return like(t1, data * mask, np.float32), like(t1, mask.astype(np.uint8), np.uint8)


def denoise(t1: nib.Nifti1Image) -> nib.Nifti1Image:
    """*t1* after the SANLM filter, which works on the voxels in RAS order."""
    ras = np.asanyarray(nib.as_closest_canonical(t1).dataobj, dtype=np.float32)
    header = t1.header.copy()
    header.set_data_dtype(np.float32)
    return reoriented_nifti(cat_surf.vol_sanlm(ras), t1.affine, header)


def segment(
    t1: nib.Nifti1Image,
    networks=None,
    amap: bool = False,
    lesions: bool = False,
    vessels: bool = True,
    skullstripped: bool = False,
    fmriprep: bool = False,
    on_step=None,
    verbose: bool = False,
) -> Segmentation:
    """Segment *t1*.

    Args:
        t1: The scan as it came.
        networks: :class:`t1prep.nn.networks.Networks`; None: the unified
            segmentation in their place.
        amap: Refine the label map with AMAP.
        lesions: Look for white matter hyperintensities also without AMAP, which
            always does.
        vessels: Turn blood vessels labelled as tissue into CSF.
        skullstripped: The scan holds a brain alone.
        fmriprep: Deform with :data:`DEFORM_FMRIPREP`, and keep the denoised
            scan with the whole head, which libCAT's bias-corrected image lacks
            after the networks.
        on_step: Called with the text of the progress bar at the begin of every
            step of :data:`STEPS`.
        verbose: Print what the stages do.

    Raises:
        RuntimeError: A stage failed, or AMAP or the lesions were asked for and
            the scan has no T1 contrast.
    """

    def step(name):
        if networks is not None:
            networks.release()      # what the step before left in the cache
        if on_step is not None and name in STEPS:
            on_step(STEPS[name])

    atlases = {
        keyword: (np.asanyarray(template(name).dataobj), template(name).affine)
        for keyword, name in ATLASES.items()
        if keyword != "vessels" or vessels
    }
    result = cat_surf.vol_segment(
        np.asanyarray(t1.dataobj, dtype=np.float32),
        t1.affine,
        *_shooting_templates(),
        **atlases,
        run=networks,
        skullstripped=1 if skullstripped else -1,
        amap=amap,
        wmh=amap or lesions,
        denoised=fmriprep,
        grid=True,
        step=step,
        verbose=int(verbose),
        **(DEFORM_FMRIPREP if fmriprep else {}),
    )
    return Segmentation(t1, result)


def like(image: nib.Nifti1Image, data: np.ndarray, dtype) -> nib.Nifti1Image:
    """*data* on the grid of *image*, with its header but for the type.

    Fractions saved as an integer *dtype* are scaled to its range.
    """
    header = image.header.copy()
    header.set_data_dtype(dtype)
    header.set_slope_inter(None, None)
    return nib.Nifti1Image(data, image.affine, header)


class Segmentation:
    """What libCAT made of a scan, and the forms T1Prep's outputs take it in.

    Attributes:
        t1: The scan.
        label, las, wmh, denoised: Maps on its grid, arrays as
            ``cat_surf.vol_segment`` describes them; None where not asked for.
        prob: The fractions of GM, WM and CSF there, times 255.
        lh, rh: Label maps of the hemispheres as images, in RAS order; None if
            the brain does not have two.
        info: The report of libCAT.
        grid_label, grid_prob: Label map and fractions on the 0.5 mm grid in
            template space the scan was segmented on.
        to_grid: 4x4 matrix from a voxel of the scan to one of that grid.
    """

    def __init__(self, t1, result):
        self.t1 = t1
        self.label = result["label"]
        self.las = result["las"]
        self.prob = result["prob"]
        self.wmh = result.get("wmh")
        self.denoised = result.get("denoised")
        self.info = result["info"]
        self.lh, self.rh = (
            nib.as_closest_canonical(nib.Nifti1Image(*result[side])) if side in result else None
            for side in ("lh", "rh")
        )
        self.grid_label = result["grid"]["label"]
        self.grid_prob = result["grid"]["prob"]
        self.to_grid = result["grid"]["from_image"]
        self._grid_affine = result["grid"]["affine"]
        self._iy = result["grid"]["iy"]
        self._y = result["y"]
        self._jac = result["jac"]
        self._template = template(TEMPLATES[0]).affine

    @property
    def linear(self) -> np.ndarray:
        """The affine registration: from millimetres of the templates to those of the scan."""
        return self.t1.affine @ np.linalg.inv(self._grid_affine @ self.to_grid)

    def image(self, data, dtype=np.uint8) -> nib.Nifti1Image:
        """*data* on the grid of the scan as an image, scaled to *dtype* when saved."""
        return like(self.t1, data, dtype)

    def fraction(self, tissue: int) -> nib.Nifti1Image:
        """The map of GM (0), WM (1) or CSF (2) on the grid of the scan."""
        image = like(self.t1, self.prob[..., tissue], np.uint8)
        image.header.set_slope_inter(1 / 255, 0)
        return image

    def nearest_label(self) -> np.ndarray:
        """The label map of the 0.5 mm grid at the voxels of the scan, not interpolated.

        Between CSF (1) and WM (3) an interpolated label passes through 2.
        """
        return affine_transform(
            self.grid_label, self.to_grid[:3, :3], self.to_grid[:3, 3], self.label.shape, order=0
        )

    def ribbon(self) -> np.ndarray:
        """Where either hemisphere has grey matter, on the grid of the scan."""
        out = np.zeros(self.label.shape, dtype=np.uint8)
        for side in (self.lh, self.rh):
            to_side = np.linalg.inv(side.affine) @ self.t1.affine
            label = affine_transform(
                np.asanyarray(side.dataobj), to_side[:3, :3], to_side[:3, 3], out.shape,
                order=1, cval=1.0,
            )
            out |= (label > 1.5) & (label < 2.5)
        return out

    def _for_templates(self, tissue: int) -> np.ndarray:
        """A fraction on the 0.5 mm grid, averaged over a voxel of the templates.

        Read at single points it came out noisier than the 1.5 mm voxels are.
        """
        return uniform_filter(self.grid_prob[..., tissue].astype(np.float32) / 255, 3)

    def affine_map(self, tissue: int) -> np.ndarray:
        """GM (0), WM (1) or CSF (2) on the grid of the templates through the affine alone."""
        to_grid = np.linalg.inv(self._grid_affine) @ self._template
        return affine_transform(
            self._for_templates(tissue), to_grid[:3, :3], to_grid[:3, 3], self._jac.shape,
            order=1, mode="nearest",
        )

    def warped_map(self, tissue: int, modulated: bool = False) -> np.ndarray:
        """GM (0) or WM (1) on the grid of the templates through the deformation.

        Modulated, a voxel holds the volume of the tissue in the scan per volume
        of the template (CAT12's ``mwp``).
        """
        at = self._y @ self.to_grid[:3, :3].T + self.to_grid[:3, 3]
        warped = map_coordinates(self._for_templates(tissue), np.moveaxis(at, -1, 0), order=1)
        if modulated:
            warped *= np.abs(self._jac) * abs(
                np.linalg.det(self.t1.affine[:3, :3]) / np.linalg.det(self._template[:3, :3])
            )
        return warped

    def deformation(self) -> tuple:
        """Where every voxel of the templates pulls from: ``(mm of the scan, affine)``."""
        return self._y @ self.t1.affine[:3, :3].T + self.t1.affine[:3, 3], self._template

    def inverse_deformation(self) -> tuple:
        """Where the voxels of the affinely registered scan lie in the templates.

        Returns:
            ``(mm of the templates, affine)`` on the box of the 0.5 mm grid at
            the voxels of the templates.  Positions no voxel of the templates
            maps to, nearly all within two voxels of the border, take the
            displacement of the nearest defined one: ITK needs a field without
            gaps.
        """
        size = np.asarray(self.grid_label.shape)
        shape = self._jac.shape
        step = (size - 1) / (np.asarray(shape) - 1)
        iy = np.stack(
            [affine_transform(self._iy[..., k], np.diag(step), 0, shape, order=1) for k in range(3)],
            axis=-1,
        )
        affine = self._grid_affine @ np.diag([*step, 1.0])
        mm = iy @ self._template[:3, :3].T + self._template[:3, 3]
        gap = ~np.isfinite(mm).all(axis=-1)
        if gap.any():
            own = np.moveaxis(np.indices(shape, dtype=np.float64), 0, -1)
            own = own @ affine[:3, :3].T + affine[:3, 3]
            nearest = distance_transform_edt(gap, return_distances=False, return_indices=True)
            nearest = tuple(axis[gap] for axis in nearest)
            mm[gap] = own[gap] + (mm - own)[nearest]
        return mm, affine

    def region_volumes(self, atlas: nib.Nifti1Image, ids) -> np.ndarray:
        """Volumes in ml of GM, WM, CSF and of the whole of each region of a label atlas.

        Args:
            atlas: The atlas in template space.
            ids: Labels of the regions; one the atlas lacks gets zeros.

        Returns:
            One row per id.
        """
        labels = cat_surf.vol_partition_atlas_to_image(
            np.asanyarray(atlas.dataobj), self._iy, np.linalg.inv(atlas.affine) @ self._template
        )
        n = max(int(labels.max()), int(np.max(ids))) + 1
        table = np.zeros((n, 4))
        for z in range(labels.shape[2]):
            here = labels[..., z].ravel()
            for k in range(3):
                table[:, k] += np.bincount(here, self.grid_prob[..., z, k].ravel(), n)
            table[:, 3] += np.bincount(here, minlength=n)
        table[:, :3] /= 255
        voxel = abs(np.linalg.det(self.t1.affine[:3, :3]) / np.linalg.det(self.to_grid[:3, :3]))
        return table[np.asarray(ids)] * voxel / 1000

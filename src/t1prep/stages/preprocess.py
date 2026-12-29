"""T1Prep's ``Preprocess``: deepmriprep's stages as one object.

=========================  ===================================================
``run_bet``                skull-strip (libCAT, with deepbet's networks)
``run_affine_register``    affine registration of the head (libCAT) and the
                           brain on the 0.5 mm working grid
``run_segment_brain``      bias field and label map (libCAT, with deepmriprep's
                           networks)
``run_warp_register``      geodesic shooting (:mod:`t1prep._shoot`, libCAT)
``run_atlas_register``     atlas labels in native space and ROI tissue volumes
=========================  ===================================================

The networks run on the device T1Prep selected, the atlases on
:func:`t1prep._device.stage_device`, everything else on the CPU.  ``segment.py``
drives the stages and everything T1Prep adds between them.
"""

from __future__ import annotations

import cat_surf
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .._atlas import (
    resolve_atlas,
    resolve_template_file,
    roi_table,
    roi_tissue_volumes,
    shape_from_to,
    warp_atlas,
)
from .._device import gpu_exclusive, interpolate, stage_device
from .._shoot import shoot_register
from ..unified_seg import (
    affine_registration,
    grid_affine,
    sampling_grid,
    unified_templates,
)
from ..utils import (
    ALIGN_CORNERS,
    bspline_grid_sample,
    nifti_to_tensor,
    reoriented_nifti,
    smart_round,
)
from .networks import Networks

__all__ = ["Preprocess"]

#: Bounds libCAT keeps the scale of a brain within; at one of them its mask or
#: the registration is wrong.
SCALE_RANGE = (0.88, 1.05)


def _working_grid_template(affine_template, warp_template):
    """deepmriprep's 0.5 mm affine template, with the geometry of its content.

    ``Template_05mm_bet`` is the 1.5 mm warp template upsampled three times
    with the corner voxel centres aligned, so its 339x411x339 voxels span the
    warp template's 168x204x168 mm between those centres -- not the
    169x205x169 mm deepmriprep's 0.5 mm header claims.  Registration, warp and
    ``_to_template_space`` work in normalised coordinates and follow the
    content, but millimetres read from that header were 0.6% too large:
    atlases and priors placed through the affine landed up to 1 mm off, and
    every voxel size handed to a filter or a size threshold was overstated.
    Volumes were right either way, because ``wj_affine`` divides by the same
    box.

    The returned image shares the file's data; only its affine and header
    change (voxel size 168/338, 204/410, 168/338 mm).
    """
    template = nib.as_closest_canonical(affine_template)
    warp = nib.as_closest_canonical(warp_template)
    first = warp.affine[:3, 3]
    last = warp.affine[:3, :3] @ (np.asarray(warp.shape[:3]) - 1.0) + first
    mat = np.eye(4)
    mat[:3, :3] = np.diag((last - first) / (np.asarray(template.shape[:3]) - 1.0))
    mat[:3, 3] = first
    return nib.Nifti1Image(template.dataobj, mat, template.header)


class Preprocess:
    """deepmriprep's stages as T1Prep runs them.

    Args:
        no_gpu: Keep every stage on the CPU.
        affine_template: The 0.5 mm working grid; default: deepmriprep's
            affine template with the geometry of its content.
        warp_template: The 1.5 mm template grid of the deformations
            (CAT12's ``Template_4_GS``).
    """

    def __init__(self, no_gpu: bool = False, affine_template=None, warp_template=None):
        if warp_template is None:
            warp_template = nib.load(resolve_template_file("Template_4_GS", ".nii.gz"))
        if affine_template is None:
            affine_template = _working_grid_template(
                nib.load(resolve_template_file("Template_05mm_bet", ".nii.gz")),
                warp_template,
            )
        self.affine_template = affine_template
        self.warp_template = warp_template
        self.device = torch.device("cpu") if no_gpu else stage_device()
        self.networks = Networks(no_gpu)

    def run_bet(self, t1):
        """Skull-strip *t1*: ``{"brain", "mask"}`` on its grid."""
        data = np.asanyarray(t1.dataobj, dtype=np.float32)
        data = data[..., 0] if data.ndim == 4 else data
        with gpu_exclusive(self.networks.device):
            mask, _ = cat_surf.vol_brainnet_strip(data, t1.affine, self.networks)
            self.networks.release()
        header = t1.header.copy()
        header.set_data_dtype(np.float32)
        brain = nib.Nifti1Image(
            np.where(mask, np.nan_to_num(data), 0), t1.affine, header
        )
        # every native output takes codes and units of its header from the mask
        header = t1.header.copy()
        header.set_data_dtype(np.uint8)
        header.set_slope_inter(1, 0)
        return {"brain": brain, "mask": nib.Nifti1Image(mask, t1.affine, header)}

    def run_affine_register(self, head, brain, mask):
        """Affine registration, and the brain on the working grid.

        libCAT registers the head as it came to the six-class templates, as the
        unified segmentation does, and scales the result until the brain has
        the size the segmentation networks were made for.

        Args:
            head: The scan before any filter, with or without its skull.
            brain, mask: The skull-stripped image and its mask, on that grid.

        Returns:
            ``{"affine", "brain_large", "mask_large"}``: the 4x4 matrix mapping
            the working grid's normalised coordinates into the input's, and the
            brain and its mask on the working grid.
        """
        head, brain, mask = (nib.as_closest_canonical(i) for i in (head, brain, mask))
        grid_image = self.affine_template
        inside = np.asanyarray(mask.dataobj) > 0
        world, _ = affine_registration(
            np.nan_to_num(head.get_fdata(dtype=np.float32)),
            head.affine,
            *unified_templates(),
        )
        world, scale = cat_surf.vol_brainnet_fit_size(inside, mask.affine, world)
        if not SCALE_RANGE[0] < scale < SCALE_RANGE[1]:
            print(
                "Warning: the size of the brain does not fit the registration: "
                "check the brain mask and the field of view."
            )
        affine = grid_affine(
            world, brain.affine, brain.shape, grid_image.affine, grid_image.shape
        )
        grid = sampling_grid(affine, grid_image.shape)
        brain_large = bspline_grid_sample(
            # one voxel that is not a number would spread through the spline
            torch.nan_to_num(nifti_to_tensor(brain))[None, None],
            grid,
            mask_value=0,
        )[0, 0]
        mask_large = F.grid_sample(
            torch.from_numpy(inside.astype(np.float32))[None, None],
            grid,
            align_corners=ALIGN_CORNERS,
            mode="bilinear",
        )[0, 0]
        header = grid_image.header.copy()
        header.set_data_dtype(np.float32)
        return {
            "affine": pd.DataFrame(affine),
            # the spline runs below 0 beside the brain
            "brain_large": reoriented_nifti(
                brain_large.clamp(min=0).numpy(), grid_image.affine, header
            ),
            "mask_large": reoriented_nifti(
                mask_large.numpy(), grid_image.affine, header
            ),
        }

    def run_segment_brain(self, brain_large, mask_large):
        """The label map and the bias-corrected brain: ``{"p0_large", "brain_large"}``.

        The networks see the brain corrected with the white matter the first of
        them has found, and their label map gives the final bias field.
        """
        with gpu_exclusive(self.networks.device):
            brain = np.asanyarray(brain_large.dataobj, dtype=np.float32)
            label, bias = cat_surf.vol_brainnet_segment(
                brain,
                brain_large.header.get_zooms()[:3],
                self.networks,
                mask=np.asanyarray(mask_large.dataobj) > 0,
                correct_bias=True,
            )
            self.networks.release()
        return {
            "p0_large": nib.Nifti1Image(label, brain_large.affine, brain_large.header),
            "brain_large": nib.Nifti1Image(
                brain * bias, brain_large.affine, brain_large.header
            ),
        }

    def run_warp_register(self, p1_affine, p2_affine, wj_affine, **options):
        """Non-linear registration by geodesic shooting, not deepmriprep's network.

        Returns the keys deepmriprep's warp returned and T1Prep reads, in the
        same convention (see :func:`t1prep._shoot.shoot_register`); *options*
        replace the shooting's settings.
        """
        return shoot_register(p1_affine, p2_affine, wj_affine, **options)

    def run_atlas_register(
        self, t1, affine, warp_yx, p1_large, p2_large, p3_large, atlas_list, wj_affine
    ):
        """Atlases and their ROI tissue volumes, for each name in *atlas_list*.

        ``<atlas>`` gives the atlas in native space, ``<atlas>_affine`` on the
        working grid, ``<atlas>_volumes`` a table of GM, WM, CSF and region
        volumes (cm^3, in native space through *wj_affine*).  An atlas is a
        name in T1Prep's template folder or the absolute path of a NIfTI with
        its region table beside it.
        """
        with gpu_exclusive(self.device):
            voxel_vol = np.prod(p1_large.affine[np.diag_indices(3)])
            p_large = [
                nifti_to_tensor(p).to(self.device)
                for p in (p1_large, p2_large, p3_large)
            ]
            inv_affine = torch.linalg.inv(
                torch.tensor(affine.values, dtype=torch.float32).to(self.device)
            )
            native_grid = F.affine_grid(
                inv_affine[None, :3], [1, 3, *t1.shape[:3]], align_corners=ALIGN_CORNERS
            )
            warp_yx = nib.as_closest_canonical(warp_yx)
            yx = nifti_to_tensor(warp_yx)[None].to(self.device)
            # one deformation per atlas resolution, shared by the atlases at it
            warps, out = {}, {}
            names = [
                a.rsplit("_", 1)[0] if a.endswith(("_affine", "_volumes")) else a
                for a in atlas_list
            ]
            for name in dict.fromkeys(names):
                atlas_path, csv_path = resolve_atlas(name)
                atlas = nib.as_closest_canonical(nib.load(atlas_path))
                template_ids = np.unique(np.asarray(atlas.dataobj)).astype(np.int64)
                header = atlas.header
                shape = tuple(shape_from_to(atlas, warp_yx))
                if shape not in warps:
                    scaled = interpolate(
                        yx.permute(0, 4, 1, 2, 3),
                        shape,
                        mode="trilinear",
                        align_corners=False,
                    )
                    warps[shape] = scaled.permute(0, 2, 3, 4, 1)
                atlas = warp_atlas(atlas, warps[shape], self.device)
                if f"{name}_affine" in atlas_list:
                    out[f"{name}_affine"] = atlas
                atlas_tensor = nifti_to_tensor(atlas).to(self.device)
                if f"{name}_volumes" in atlas_list:
                    # one row per label of the atlas, named from its table
                    rois = roi_table(csv_path, template_ids)
                    volumes = voxel_vol * roi_tissue_volumes(
                        atlas_tensor, *p_large, rois["ROIid"]
                    )
                    volumes *= wj_affine[0] / 1000
                    volumes = np.vectorize(smart_round)(volumes)
                    volumes = pd.DataFrame(
                        volumes,
                        columns=["gmv_cm3", "wmv_cm3", "csfv_cm3", "region_cm3"],
                    )
                    out[f"{name}_volumes"] = pd.concat([rois, volumes], axis=1)
                if name in atlas_list:
                    native = F.grid_sample(
                        atlas_tensor[None, None],
                        native_grid,
                        mode="nearest",
                        align_corners=ALIGN_CORNERS,
                    )
                    out[name] = reoriented_nifti(
                        native[0, 0].cpu().numpy(), t1.affine, header
                    )
            return out

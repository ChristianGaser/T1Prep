"""Registration of native cortical surfaces to fsLR space.

fMRIPrep expects two spheres per hemisphere in fsLR space and skips its own
work when it finds them:

``space-fsLR_desc-reg_sphere``
    The baseline registration.  sMRIPrep builds it with ``wb_command
    -surface-sphere-project-unproject``, which carries a sphere already
    registered to *fsaverage* through the fixed fsaverage-to-fsLR deformation.
    No optimisation is involved, and :func:`project_unproject` reproduces the
    Workbench result to within 0.01 mm.

``space-fsLR_desc-msmsulc_sphere``
    sMRIPrep refines the baseline with MSMSulc, a folding-driven spherical
    registration onto the fsLR group average.  :func:`write_msm_sphere`
    replaces it with CAT-Surface's Spherical Demons, run against the fsLR
    average midthickness.

See ``templates_surfaces_fsLR.md`` in CAT-Templates for the provenance of the
template surfaces both functions rely on.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np

__all__ = [
    "project_unproject",
    "rigid_align_sphere",
    "write_reg_sphere",
    "write_msm_sphere",
]


def project_unproject(sphere_in, sphere_faces, project_to, unproject_from, faces):
    """Carry a sphere through a fixed deformation between two spherical frames.

    Equivalent to ``wb_command -surface-sphere-project-unproject``: every
    vertex of ``sphere_in`` is located in ``project_to`` and re-expressed with
    the same barycentric weights in ``unproject_from``, which shares
    ``project_to``'s topology but lives in the destination frame.

    Args:
        sphere_in: ``(n, 3)`` sphere to carry over, in ``project_to``'s frame.
        sphere_faces: Its triangles.
        project_to: ``(m, 3)`` source-frame vertices of the deformation mesh.
        unproject_from: ``(m, 3)`` destination-frame vertices of that mesh.
        faces: ``(k, 3)`` triangles shared by both deformation meshes.

    Returns:
        ``(n, 3)`` vertices in the destination frame, on a sphere of the same
        radius as ``sphere_in``.
    """
    import cat_surf

    moved, _, _ = cat_surf.resample_to_sphere(
        unproject_from, faces, project_to, faces, sphere_in, sphere_faces
    )
    radius = np.linalg.norm(sphere_in, axis=1).mean()
    return moved / np.linalg.norm(moved, axis=1, keepdims=True) * radius


# ---------------------------------------------------------------------------
# Pipeline entry points
# ---------------------------------------------------------------------------


def rigid_align_sphere(sphere, target):
    """Rotate a sphere onto a target parameterisation of the same mesh.

    The rotation that best maps ``sphere`` onto ``target`` in the least-squares
    sense, from the orthogonal Procrustes solution.  This is the pre-alignment
    MSMSulc performs with ``wb_command -surface-affine-regression`` followed by
    ``-surface-modify-sphere``; restricting it to a rotation makes the
    reprojection unnecessary, since a rotation already maps the sphere onto
    itself.

    Args:
        sphere: ``(n, 3)`` vertices to rotate.
        target: ``(n, 3)`` vertices of the same mesh in the destination frame.

    Returns:
        ``(n, 3)`` rotated vertices, on ``sphere``'s own radius.
    """
    sphere = np.asarray(sphere, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    u, _, vt = np.linalg.svd(sphere.T @ target)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:  # forbid a reflection
        u[:, -1] *= -1
        rotation = u @ vt
    return sphere @ rotation


def _template(templates_dir: str, fshemi: str, name: str) -> str:
    path = os.path.join(templates_dir, f"{fshemi}.{name}.gii")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"fsLR template surface not found: {path}. It is part of "
            "CAT-Templates (t1prep.templates.folder('templates_surfaces_fsLR'))."
        )
    return path


def write_reg_sphere(
    sphere_reg_file: str,
    out_file: str,
    fslr_templates_dir: str,
    fsaverage_sphere_file: str,
    fshemi: str,
) -> None:
    """Write the ``space-fsLR_desc-reg`` sphere for one hemisphere.

    Args:
        sphere_reg_file: The subject's sphere registered to fsaverage
            (T1Prep's ``Spherereg_surface``).
        out_file: Destination ``.surf.gii``.
        fslr_templates_dir: Directory holding the fsLR template surfaces.
        fsaverage_sphere_file: The fsaverage sphere the deformation is defined
            on — T1Prep's own surface template, which shares its mesh with
            ``<fshemi>.sphere.fsLR_deformed.gii``.
        fshemi: ``"lh"`` or ``"rh"``.
    """
    import cat_surf

    sphere_reg, sphere_faces = cat_surf.read_surface(sphere_reg_file)
    fsaverage, faces = cat_surf.read_surface(fsaverage_sphere_file)
    deformed, _ = cat_surf.read_surface(
        _template(fslr_templates_dir, fshemi, "sphere.fsLR_deformed")
    )

    moved = project_unproject(sphere_reg, sphere_faces, fsaverage, deformed, faces)
    cat_surf.write_surface(out_file, moved.astype(np.float32), sphere_faces)


def write_msm_sphere(
    mid_surface_file: str,
    reg_sphere_file: str,
    out_file: str,
    fslr_templates_dir: str,
    fshemi: str,
    sphere_file: Optional[str] = None,
    verbose: bool = False,
) -> None:
    """Write the ``space-fsLR_desc-msmsulc`` sphere for one hemisphere.

    Stands in for sMRIPrep's MSMSulc step.  Spherical Demons registers the
    subject onto the fsLR average midthickness, driven by the depth-potential
    features CAT-Surface derives from the two anatomies — which play the role
    MSMSulc gives to sulcal depth.

    Following MSMSulc, the registration starts from the subject's *native*
    sphere rigidly rotated onto the fsLR frame, not from the non-linearly
    aligned ``desc-reg`` sphere.  Starting from ``desc-reg`` would compose this
    refinement on top of the fsaverage registration and inherit its areal
    distortion; from a rigid start the whole non-linear deformation is this
    one registration's, which is what keeps distortion comparable to MSMSulc's.

    Args:
        mid_surface_file: The subject's central (midthickness) surface.
        reg_sphere_file: The ``desc-reg`` sphere from :func:`write_reg_sphere`.
            Used as the target of the rigid pre-alignment, and as the starting
            point itself when ``sphere_file`` is not given.
        out_file: Destination ``.surf.gii``.
        fslr_templates_dir: Directory holding the fsLR template surfaces.
        fshemi: ``"lh"`` or ``"rh"``.
        sphere_file: The subject's native sphere.  Omit to refine
            ``reg_sphere_file`` directly instead of restarting from a rigid
            alignment.
        verbose: Forwarded to CAT-Surface.
    """
    import cat_surf
    from cat_surf import cli as cs_cli

    start_file = reg_sphere_file
    tmp_start = None
    if sphere_file:
        sphere, faces = cat_surf.read_surface(sphere_file)
        target, _ = cat_surf.read_surface(reg_sphere_file)
        rotated = rigid_align_sphere(sphere, target)
        # CAT-Surface works on files, so the rotated sphere needs one; it is
        # an intermediate and is removed once the registration has read it.
        tmp_start = f"{out_file}.rigid-init.gii"
        cat_surf.write_surface(tmp_start, rotated.astype(np.float32), faces)
        start_file = tmp_start

    try:
        cs_cli.surf_spherical_demon(
            source_file=mid_surface_file,
            source_sphere_file=start_file,
            target_file=_template(fslr_templates_dir, fshemi, "midthickness.fsLR"),
            target_sphere_file=_template(fslr_templates_dir, fshemi, "sphere.fsLR"),
            output_sphere_file=out_file,
            verbose=verbose,
        )
    finally:
        if tmp_start and os.path.exists(tmp_start):
            os.remove(tmp_start)

"""Hemisphere partition of the label map for surface extraction."""

import cat_surf
import numpy as np

__all__ = ["get_partition"]


def get_partition(p0_large, atlas, guard_atlas=None):
    """Partition a segmentation into left and right hemispheres.

    The deep grey nuclei and the ventricles are filled with white matter so
    that the white surface passes over them, and everything outside the
    hemisphere (cerebellum, brainstem, the other side) is set to CSF.  libCAT
    does it (``cat_surf.vol_partition``, the tool ``CAT_VolPartition``).

    Args:
        p0_large: PVE label map on the 0.5 mm working grid.  Values above 3
            (the WMHs the ``--lesions`` label adds) are treated as white
            matter.
        atlas: IBSR label volume on the same grid; drives the partition and
            seeds the fills.
        guard_atlas: Neuromorphometrics label volume on the same grid.  When
            given, no fill may write white matter into cortical or medial
            temporal grey matter.  Without it the fills are bounded by the
            IBSR cortex label alone, which misregistration defeats.

    Returns:
        ``(lh, rh, euler)``: the label maps in ``[1, 3]``, and the Euler
        numbers of the left and right surface at the GM/WM boundary (2 for a
        perfect hemisphere; each handle lowers it by 2, each further component
        or cavity raises it by 2).

    Raises:
        RuntimeError: The label map does not hold two connected hemispheres.
    """
    roles = cat_surf.vol_partition_roles_aseg(np.asanyarray(atlas.dataobj))
    if guard_atlas is not None:
        roles = cat_surf.vol_partition_roles_nmm(
            np.asanyarray(guard_atlas.dataobj), roles
        )
    # PBT expects the hemispheres in [1, 3]: WMHs are white matter to the surface
    label = np.clip(np.asanyarray(p0_large.dataobj, dtype=np.float32), 0, 3)
    parts = cat_surf.vol_partition(label, roles, p0_large.header.get_zooms()[:3])
    return parts["lh"], parts["rh"], parts["info"]["euler"]

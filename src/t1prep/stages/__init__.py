"""The image stages T1Prep took over from deepmriprep.

deepmriprep (Fisch et al., MIT licence) runs a subject through ``Preprocess``:
skull-strip, affine registration onto a 0.5 mm working grid, brain
segmentation, non-linear registration and atlas placement, each a step from
NIfTI images to NIfTI images.  T1Prep kept that shape; the work is done by libCAT
and, for the networks, by :mod:`t1prep.nn`:

``preprocess``
    :class:`Preprocess`, the stages as one object, as ``segment.py`` drives
    them.
``networks``
    :class:`~t1prep.stages.networks.Networks`, which runs a network when libCAT
    asks for it.
"""

from .preprocess import Preprocess

__all__ = ["Preprocess"]

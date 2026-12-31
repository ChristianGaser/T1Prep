"""Where the templates and atlases are."""

import os

from . import templates


def resolve_template_file(name: str, ext: str) -> str:
    """Return the full path of the volume template or atlas *name* + *ext*.

    Upper and lower case do not matter (``"ibsr"`` finds ``IBSR``).  A file
    that is not there yet is downloaded (:mod:`t1prep.templates`).

    Parameters
    ----------
    name:
        Base name without extension (e.g. ``"IBSR"`` or ``"neuromorphometrics"``).
    ext:
        File extension including the leading dot (e.g. ``".csv"`` or
        ``".nii.gz"``).

    Returns
    -------
    str
        Absolute path to the resolved file.

    Raises
    ------
    FileNotFoundError
        If there is no such template or atlas.
    RuntimeError
        If it had to be downloaded and could not be.
    """
    return str(templates.find(templates.MNI_FOLDER, f"{name}{ext}"))


def resolve_atlas(name: str) -> str:
    """The file of the label atlas *name*; its region table lies beside it.

    An existing absolute path is used as given; any other name is looked up in
    T1Prep's template folder, ignoring case.
    """
    if os.path.isabs(name) and os.path.exists(name):
        return name
    return resolve_template_file(name, ".nii.gz")

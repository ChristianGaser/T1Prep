"""Where the templates and atlases are, and the regions an atlas has."""

import os

import numpy as np
import pandas as pd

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


def resolve_atlas(name: str) -> tuple:
    """The label atlas *name* and its region table: ``(nifti_path, csv_path)``.

    An existing absolute path is used as given, with the table beside it
    (``atlas.nii.gz`` -> ``atlas.csv``); any other name is looked up in
    T1Prep's template folder, ignoring case.
    """
    if os.path.isabs(name) and os.path.exists(name):
        path = name
    else:
        path = resolve_template_file(name, ".nii.gz")
    stem = path[: -len(".nii.gz")] if path.endswith(".nii.gz") else os.path.splitext(path)[0]
    return path, stem + ".csv"


def roi_table(csv_path, template_ids) -> pd.DataFrame:
    """Return the ``ROIid``/``ROIname`` rows for the labels an atlas has.

    *template_ids* are the label ids of the atlas template (0 excluded).  CSV
    rows of ids the template lacks are dropped -- they can only ever be empty
    (Neuromorphometrics lists the vessels, 63/64; AAL3 seven retired ids) --
    and template ids without a CSV row are added as ``Region_<id>`` (SUIT
    29-34), so every label is reported exactly once.  Without a CSV every id
    gets such a name.
    """
    ids = np.unique(np.asarray(template_ids, dtype=np.int64))
    ids = ids[ids > 0]
    if csv_path and os.path.exists(csv_path):
        rois = pd.read_csv(csv_path, sep=";")[["ROIid", "ROIname"]]
        rois = rois[rois["ROIid"].isin(ids)]
    else:
        rois = pd.DataFrame({"ROIid": [], "ROIname": []})
    missing = np.setdiff1d(ids, rois["ROIid"].to_numpy(dtype=np.int64))
    if missing.size:
        rois = pd.concat(
            [rois, pd.DataFrame({"ROIid": missing,
                                 "ROIname": [f"Region_{i}" for i in missing]})],
            ignore_index=True,
        )
    rois["ROIid"] = rois["ROIid"].astype(np.int64)
    return rois.reset_index(drop=True)

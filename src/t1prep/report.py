"""T1Prep JSON report writer.

This module provides :func:`write_t1prep_report`, which assembles a
structured JSON report for a processed subject.  The report mirrors the
CAT12 XML-report layout (``filedata``, ``software``, ``subjectmeasures``,
``qualitymeasures``) and can be refreshed after each pipeline stage so that
quality measures are progressively filled in.
"""

import functools
import glob
import hashlib
import json
import os
import platform
import re
from datetime import datetime
from pathlib import Path

from .utils import get_filenames

#: What the measures of the thickness distribution are taken over: the lower
#: cut in mm leaves out the medial wall and other near-zero values, and
#: vertices beyond this multiple of the median count as implausibly thick.
#: The defaults of ``cat_surf.thickness_shape``, which computes them.
LOWER_CUT = 1.0
HIGH_FACTOR = 1.6

#: Distributions whose versions determine the numerical result of a run.
#: ``pyproject.toml`` only sets lower bounds, so two installs can differ here.
PROVENANCE_PACKAGES = (
    "numpy",
    "scipy",
    "nibabel",
    "torch",
    "tinygrad",
    "onnxruntime",
    "fill-voids",
    "cat-surf",
)


def _package_versions() -> dict:
    """Installed versions of :data:`PROVENANCE_PACKAGES` (``None`` if missing)."""
    import importlib.metadata as md

    versions = {}
    for name in PROVENANCE_PACKAGES:
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            versions[name] = None
    return versions


def _sha256(path: Path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


@functools.lru_cache(maxsize=1)
def model_provenance() -> dict:
    """Which network weights ran, where they were loaded from, on which backend.

    The weights are checked for presence by file name only, so the SHA-256 of
    every file and a fingerprint over all of them record the weights in use
    in each subject's report, together with the backend
    (``T1PREP_NN_BACKEND``), whose results differ slightly.  Hashed once per
    process (about 120 MB).
    """
    try:
        from .nn.models import MODEL_DIR, MODEL_FILES
    except Exception as exc:  # report must never fail because of provenance
        return {"error": f"model directory unavailable: {exc}"}

    files = {}
    for name in sorted(MODEL_FILES):
        path = Path(MODEL_DIR) / name
        files[name] = _sha256(path) if path.is_file() else None
    joined = "\n".join(f"{n}:{h}" for n, h in files.items())
    try:
        from .nn.backends import backend_name

        backend = backend_name()
    except Exception as exc:  # report must never fail because of provenance
        backend = f"unavailable: {exc}"
    return {
        "backend": backend,
        "dir": str(MODEL_DIR),
        "fingerprint": hashlib.sha256(joined.encode()).hexdigest(),
        "complete": all(files.values()),
        "sha256": files,
    }


#: Jacobian determinant of the deformation of the priors above which it may have
#: run away: where CAT's hot-spot filter starts to correct the velocity.
SHOOTING_DET_MAX = 20.0


def shooting_signs(shooting: dict) -> list:
    """Why the deformation of the priors is not to be trusted, if it is not.

    The unified segmentation deforms its priors by geodesic shooting, and where
    the intensities of the scan do not tell two classes of the templates apart
    the deformation can run away: the brain of the templates then expands over
    the head, and what it leaves behind becomes bone or soft tissue.  libCAT's
    step control prevents that; this looks for its signs.

    Args:
        shooting: libCAT's summary of the shooting.

    Returns:
        The signs, empty if there is none.
    """
    signs = []
    if shooting["det_max"] > SHOOTING_DET_MAX:
        signs.append(f"Jacobian determinants up to {shooting['det_max']:.3g}")
    if shooting["det_min"] <= 0:
        signs.append(f"folded voxels (smallest Jacobian determinant {shooting['det_min']:.3g})")
    if shooting["hotspot_corrections"]:
        signs.append(f"{shooting['hotspot_corrections']} corrections by the hot-spot filter")
    return signs


def write_t1prep_report(
    report_dir: str,
    out_name: str,
    use_bids: bool,
    input_fname: str,
    subjectmeasures: dict,
    qualitymeasures: dict,
    segmentation: dict = None,
) -> None:
    """Write the JSON report of the volume pipeline to the report directory.

    It mirrors the CAT12 XML-report structure with four top-level sections:
    ``filedata``, ``software``, ``subjectmeasures``, and ``qualitymeasures``.
    The surface pipeline adds its own measures (:func:`merge_surface_measures`).

    Args:
        report_dir: Directory where report files are written.
        out_name: Base name of the subject (no extension).
        use_bids: Whether to use BIDS-style output filenames.
        input_fname: Full path to the original input T1 file.
        subjectmeasures: Tissue volumes, ``{name: {value, desc}}``.
        qualitymeasures: Quality of the image and the segmentation, likewise.
        segmentation: libCAT's report of the segmentation
            (``cat_surf.vol_segment``).  Of the unified segmentation, whether
            the deformation of its priors may have run away becomes the quality
            measure ``unified_shooting`` (:func:`shooting_signs`).
    """
    names = get_filenames(use_bids, out_name, "", "", "", "")
    log_path = Path(report_dir) / names["Log_file"]

    # --- Parse T1Preplog for the version ---
    # Only the bash orchestrator writes that log; t1prep-run, the Python API
    # and Docker do not, so start from the running package and platform
    from . import __version__

    uname = platform.uname()
    t1prep_version = __version__
    system_str = f"{uname.system} {uname.release} {uname.machine}"

    if log_path.exists():
        with open(log_path, "r", errors="replace") as fh:
            log_text = fh.read()
        m = re.search(r"T1Prep version\s+(\S+)", log_text)
        if m:
            t1prep_version = m.group(1)
        m = re.search(r"\n(Darwin[^\n]*|Linux[^\n]*|Windows[^\n]*)\n", log_text)
        if m:
            system_str = m.group(1).strip()

    qualitymeasures = dict(qualitymeasures)
    segmentation = segmentation or {}
    networks = bool(segmentation.get("networks", {}).get("done", True))
    if not networks:
        signs = shooting_signs(segmentation["unified_seg"]["shooting"])
        if signs:
            print("Warning: the deformation of the unified segmentation may have run away "
                  f"({'; '.join(signs)}): check the segmentation.")
        qualitymeasures["unified_shooting"] = {
            "value": int(bool(signs)),
            "desc": (
                "Whether the deformation of the priors of the unified "
                "segmentation may have run away (1: check the segmentation) "
                "or shows no sign of it (0)" + (": " + "; ".join(signs) if signs else "")
            ),
        }

    report = {
        "filedata": {
            "path": str(Path(input_fname).parent),
            "bname": out_name,
            "fname": str(input_fname),
        },
        "software": {
            "version_t1prep": t1prep_version,
            "version_python": platform.python_version(),
            "date": datetime.now().strftime("%Y%m%d-%H%M%S"),
            "system": system_str,
            "versions": _package_versions(),
            "segmentation": {
                "method": "deepmriprep" if networks else "unified",
                **{key: value for key, value in segmentation.items() if key != "image"},
            },
            "models": model_provenance() if networks else None,
        },
        "subjectmeasures": subjectmeasures,
        "qualitymeasures": qualitymeasures,
    }

    with open(Path(report_dir) / names["Report_file"], "w") as fh:
        json.dump(report, fh, indent=2)


def merge_surface_measures(report_dir: str, bname: str) -> None:
    """Fold the per-hemisphere surface QA sidecars into the report JSON.

    The sidecars carry the glued-sulcus measure, the shape of the thickness
    distribution, the reference the sulcal-barrier gate of PBT was derived from
    and, where the spherical inflation failed, the degree of the sphere it
    produced.
    ``surface_estimation`` runs the two hemispheres as concurrent subprocesses
    that both resolve the same ``Report_file``, so each writes its own sidecar
    and the merge happens here, once both have finished.  Purely additive: a
    missing or unreadable sidecar, or a measure missing from it, leaves the
    report untouched.

    Both orchestrators call it once the surfaces of a subject are done:
    ``t1prep-run`` directly, ``scripts/T1Prep`` through
    ``merge_surface_report`` in ``T1Prep_utils.sh``.  Up to 0.9.0 only
    ``t1prep-run`` did, so a report written by ``T1Prep`` lacked these
    measures and the sidecars stayed behind.

    Args:
        report_dir: Folder of the report and the sidecars.
        bname: Name of the subject as the sidecars carry it.
    """
    sidecars = sorted(
        glob.glob(os.path.join(report_dir, f"{bname}_glued-*.json"))
    )
    if not sidecars:
        return
    entries = {}
    report_file = ""
    for path in sidecars:
        try:
            with open(path) as fh:
                data = json.load(fh)
            entries[data["hemi"]] = data
            report_file = data.get("report_file") or report_file
        except (OSError, ValueError, KeyError):
            continue
    report_path = os.path.join(report_dir, report_file) if report_file else ""
    if entries and report_path and os.path.exists(report_path):
        try:
            with open(report_path) as fh:
                report = json.load(fh)
            qa = report.setdefault("qualitymeasures", {})
            for hemi, data in entries.items():
                if data.get("glued_fraction") is not None:
                    qa[f"glued_{hemi}"] = {
                        "value": round(100.0 * data["glued_fraction"], 4),
                        "desc": (
                            "Percentage of central-surface vertices touching a "
                            "facing patch of the same surface (glued/buried "
                            "sulci; ideal = 0; lower is better)"
                        ),
                    }
                if data.get("thickness_upper_skewness") is not None:
                    qa[f"thickness_skew_{hemi}"] = {
                        "value": round(data["thickness_upper_skewness"], 4),
                        "desc": (
                            "Skewness of the cortical thickness over vertices "
                            f">= {LOWER_CUT:g} mm (medial wall excluded); a "
                            "long upper tail (higher value) points at "
                            "residual overestimation such as unopened glued "
                            "sulci"
                        ),
                    }
                if data.get("thickness_high_fraction") is not None:
                    qa[f"thickness_high_{hemi}"] = {
                        "value": round(100.0 * data["thickness_high_fraction"], 4),
                        "desc": (
                            f"Percentage of vertices thicker than {HIGH_FACTOR:g}x "
                            "the median thickness of this hemisphere"
                        ),
                    }
                if data.get("barrier_reference") is not None:
                    qa[f"barrier_ref_{hemi}"] = {
                        "value": round(data["barrier_reference"], 4),
                        "desc": (
                            "Reference thickness in mm the sulcal-barrier "
                            "gate of this hemisphere is derived from (trimmed "
                            "mean of dist_WM + dist_CSF in the cortical band)"
                        ),
                    }
                if data.get("sphere_map_degree") is not None:
                    qa[f"sphere_map_{hemi}"] = {
                        "value": round(data["sphere_map_degree"], 4),
                        "desc": (
                            "How often the sphere of the failed spherical "
                            "inflation covers itself (a spherical map covers "
                            "it once; "
                            f"{100.0 * (data.get('sphere_map_folded') or 0):.1f}"
                            "% of its triangles flipped): spherical "
                            "registration, atlas labels and fsLR spheres of "
                            "this hemisphere were skipped"
                        ),
                    }
                if data.get("barrier_reference_shared") is not None:
                    qa["barrier_ref_shared"] = {
                        "value": round(data["barrier_reference_shared"], 4),
                        "desc": (
                            "Mean of both hemisphere references; the barrier "
                            "gate of both hemispheres is barrier_gmtfactor "
                            "times this value"
                        ),
                    }
            skew = {h: d.get("thickness_upper_skewness")
                    for h, d in entries.items()}
            if skew.get("lh") is not None and skew.get("rh") is not None:
                # The two hemispheres of a subject agree closely (rank
                # correlation 0.95 on 38 test hemispheres), so their
                # difference is the most sensitive use of the measure.
                qa["thickness_skew_asym"] = {
                    "value": round(skew["lh"] - skew["rh"], 4),
                    "desc": (
                        "Left minus right thickness skewness; a large "
                        "difference points at residual overestimation in "
                        "one hemisphere"
                    ),
                }
            with open(report_path, "w") as fh:
                json.dump(report, fh, indent=2)
        except (OSError, ValueError):
            pass
    for path in sidecars:
        try:
            os.remove(path)
        except OSError:
            pass

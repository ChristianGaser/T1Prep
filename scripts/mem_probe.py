#!/usr/bin/env python
"""Per-stage time and memory probe for T1Prep's volume pipeline.

Wraps each stage of ``t1prep.segment.run_segment`` (and their sub-steps) with a
memory sampler so we can see which stage drives the peak. Memory is macOS's
phys_footprint where available -- what Activity Monitor shows, including
compressed and MPS memory, which RSS misses (a CPU run peaked at 10.2 GB
footprint against 4.9 GB max RSS) -- and RSS via ``ps`` elsewhere, plus
``resource.getrusage`` as a monotonic high-water cross-check.

Usage
-----
    PYTHONPATH=src python scripts/mem_probe.py T1.nii.gz [--gpu] [segment.py options]

Options the probe does not know (e.g. ``--amap``, ``--lesions``, ``--atlas``) are
passed on to segment.py.  ``--gpu`` uses the device T1Prep would pick
(``T1PREP_DEVICE``, default auto); without it everything runs on the CPU.

Without ``PYTHONPATH=src`` an installed t1prep is probed instead of the checkout.
"""

import argparse
import ctypes
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback

if sys.platform == "darwin":
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"  # CPU Fallback for MPS
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
# A probe run is not a T1Prep run: no telemetry.
os.environ.setdefault("T1PREP_NO_TRACK", "1")


# ---------------------------------------------------------------------------
# Memory sampling
# ---------------------------------------------------------------------------
class _RusageInfoV0(ctypes.Structure):
    """``struct rusage_info_v0`` from macOS's <sys/resource.h>."""

    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64)
        for name in (
            "ri_user_time",
            "ri_system_time",
            "ri_pkg_idle_wkups",
            "ri_interrupt_wkups",
            "ri_pageins",
            "ri_wired_size",
            "ri_resident_size",
            "ri_phys_footprint",
            "ri_proc_start_abstime",
            "ri_proc_exit_abstime",
        )
    ]


def _libproc():
    if sys.platform != "darwin":
        return None
    try:
        return ctypes.CDLL("/usr/lib/libproc.dylib")
    except OSError:
        return None


_LIBPROC = _libproc()
MEM_KIND = "footprint" if _LIBPROC else "RSS"


def _mem_bytes(pid):
    """Current phys_footprint (macOS) or resident set size in bytes."""
    if _LIBPROC:
        info = _RusageInfoV0()
        if _LIBPROC.proc_pid_rusage(pid, 0, ctypes.byref(info)) == 0:
            return info.ri_phys_footprint
        return 0
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(pid)], text=True
        ).strip()
        return int(out) * 1024
    except Exception:
        return 0


# Optional MPS memory reader, set in run_t1prep() when running on MPS.
MPS_READER = None


class Sampler(threading.Thread):
    """Background thread tracking global and per-stage peak RSS (and MPS)."""

    def __init__(self, interval=0.04):
        super().__init__(daemon=True)
        self.interval = interval
        self.pid = os.getpid()
        self._stop = threading.Event()
        self.stage = "startup"
        self.global_peak = 0
        self.stage_peaks = {}
        self.mps_global_peak = 0
        self.mps_stage_peaks = {}
        #: [peak, mps peak] of every wrap() call still running, so a stage's
        #: peak includes the sub-steps nested in it.
        self.windows = {}
        self.depth = 0

    def run(self):
        while not self._stop.is_set():
            rss = _mem_bytes(self.pid)
            if rss > self.global_peak:
                self.global_peak = rss
            if rss > self.stage_peaks.get(self.stage, 0):
                self.stage_peaks[self.stage] = rss
            mps = 0
            if MPS_READER is not None:
                mps = MPS_READER()
                if mps > self.mps_global_peak:
                    self.mps_global_peak = mps
                if mps > self.mps_stage_peaks.get(self.stage, 0):
                    self.mps_stage_peaks[self.stage] = mps
            for window in list(self.windows.values()):
                window[0] = max(window[0], rss)
                window[1] = max(window[1], mps)
            time.sleep(self.interval)

    def stop(self):
        self._stop.set()


GB = 1024**3
SAMPLER = Sampler()
ROWS = []


def _maxrss_bytes():
    """Peak RSS high-water mark. macOS reports bytes, Linux KB."""
    val = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return val if sys.platform == "darwin" else val * 1024


def wrap(obj, name, label):
    """Wrap bound method ``obj.name`` to record memory around the call."""
    orig = getattr(obj, name)

    def wrapped(*args, **kwargs):
        prev_stage = SAMPLER.stage
        SAMPLER.stage = label
        rss_before = _mem_bytes(os.getpid())
        maxrss_before = _maxrss_bytes()
        window = [rss_before, MPS_READER() if MPS_READER else 0]
        token = object()
        SAMPLER.windows[token] = window
        depth = SAMPLER.depth
        SAMPLER.depth += 1
        t0 = time.time()
        try:
            return orig(*args, **kwargs)
        finally:
            dt = time.time() - t0
            SAMPLER.depth -= 1
            del SAMPLER.windows[token]
            rss_after = _mem_bytes(os.getpid())
            stage_peak = max(window[0], rss_after)
            maxrss_after = _maxrss_bytes()
            mps_peak = window[1]
            ROWS.append(
                {
                    "stage": "  " * depth + label,
                    "start": t0,
                    "dt": dt,
                    "rss_before": rss_before,
                    "rss_after": rss_after,
                    "stage_peak": stage_peak,
                    "maxrss_delta": maxrss_after - maxrss_before,
                    "maxrss_after": maxrss_after,
                    "mps_peak": mps_peak,
                }
            )
            # Stream the row immediately so an OOM-kill still leaves data.
            print(
                f"[row] {label:<20} {dt:6.1f}s  peak={stage_peak / GB:5.2f}  "
                f"maxrss={maxrss_after / GB:5.2f}  mps={mps_peak / GB:5.2f} GB",
                flush=True,
            )
            SAMPLER.stage = prev_stage

    setattr(obj, name, wrapped)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def _fmt(b):
    return f"{b / GB:6.2f}"


def report():
    has_mps = SAMPLER.mps_global_peak > 0
    print("\n" + "=" * 100)
    print(
        f"PER-STAGE MEMORY (GB, {MEM_KIND})"
        + ("   [mps peak = torch.mps.driver_allocated]" if has_mps else "")
    )
    print("=" * 100)
    print(
        f"{'stage':<30}{'secs':>7}{'in':>9}{'out':>9}"
        f"{'stage peak':>12}{'maxrss':>9}{'mps peak':>10}"
    )
    print("-" * 100)
    # Nested stages finish first; list them in the order they started.
    for r in sorted(ROWS, key=lambda r: r.get("start", 0)):
        print(
            f"{r['stage']:<30}{r['dt']:>7.1f}{_fmt(r['rss_before']):>9}"
            f"{_fmt(r['rss_after']):>9}{_fmt(r['stage_peak']):>12}"
            f"{_fmt(r['maxrss_after']):>9}{_fmt(r.get('mps_peak', 0)):>10}"
        )
    print("-" * 100)
    print(
        f"{'GLOBAL PEAK':<30}{'':>7}{'':>9}{'':>9}"
        f"{_fmt(SAMPLER.global_peak):>12}{'':>9}{_fmt(SAMPLER.mps_global_peak):>10}"
    )
    if ROWS:
        key = "mps_peak" if has_mps else "stage_peak"
        # The innermost stage that reached the peak, not the run around it.
        top = max(
            ROWS,
            key=lambda r: (r.get(key, 0), len(r["stage"]) - len(r["stage"].lstrip())),
        )
        metric = "MPS" if has_mps else MEM_KIND
        print(
            f"\nPeak-driving stage ({metric}): {top['stage'].strip()}  "
            f"({_fmt(top.get(key, 0)).strip()} GB)"
        )
    print("=" * 100)


# ---------------------------------------------------------------------------
# T1Prep's own pipeline on a real T1
# ---------------------------------------------------------------------------
#: Stages of ``t1prep.segment.run_segment`` to time, by owner.  Module-level
#: functions are looked up as globals when they are called, so patching the
#: module is enough; the model methods are patched on the classes because the
#: instances are only built inside the run.
T1PREP_STAGES = (
    (
        "segment",
        (
            "preprocess_input",
            "skull_strip",
            "affine_register",
            "unified_segmentation",
            "remove_dura",
            "apply_LAS",
            "vessel_atlas",
            "remove_vessels",
            "run_amap_segmentation",
            "tissue_maps",
            "handle_lesions",
            "save_results",
            "_save_native_outputs",
            "_to_template_space",
            "_save_deformations",
            "_save_warped_maps",
            "_save_atlas_rois",
            "_save_hemispheres",
            "_save_fmriprep_extras",
            "_write_volume_report",
        ),
    ),
    (
        "Preprocess",
        (
            "run_segment_brain",
            "run_warp_register",
            "run_atlas_register",
        ),
    ),
)


def run_t1prep(args, extra):
    """Run ``segment.py`` on a real T1 with every stage of it wrapped."""
    import torch

    if not args.gpu:
        os.environ["T1PREP_DEVICE"] = "cpu"
    from t1prep import segment
    from t1prep._device import resolve_device

    device, _ = resolve_device()
    if device.type == "mps" and hasattr(torch.mps, "driver_allocated_memory"):
        global MPS_READER
        MPS_READER = torch.mps.driver_allocated_memory

    for owner_name, names in T1PREP_STAGES:
        owner = segment if owner_name == "segment" else getattr(segment, owner_name)
        for name in names:
            wrap(owner, name, name)
    wrap(segment, "run_segment", "run_segment")

    out_dir = args.out_dir or tempfile.mkdtemp(prefix="mem_probe_")
    dirs = [os.path.join(out_dir, d) for d in ("mri", "report", "label")]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    sys.argv = [
        "segment.py",
        "--input",
        args.input,
        "--mri-dir",
        dirs[0],
        "--report-dir",
        dirs[1],
        "--label-dir",
        dirs[2],
        *extra,
    ]
    print(
        f"Device: {device}   memory: {MEM_KIND}   segment.py {' '.join(sys.argv[1:])}",
        flush=True,
    )

    SAMPLER.start()
    try:
        segment.run_segment()
    except (Exception, SystemExit):
        print("\n[pipeline stopped early]\n" + traceback.format_exc())
    finally:
        SAMPLER.stop()
        time.sleep(0.1)
        report()
        if not args.out_dir:
            shutil.rmtree(out_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        epilog="Options not listed here are passed on to segment.py."
    )
    ap.add_argument("input", help="T1 NIfTI")
    ap.add_argument(
        "--gpu", action="store_true", help="allow CUDA/MPS (default: force CPU)"
    )
    ap.add_argument(
        "--out-dir",
        help="keep segment.py's outputs here "
        "(default: a temporary folder, removed afterwards)",
    )
    ap.add_argument(
        "--model-dir", help="folder of the networks (default: T1Prep's own)"
    )
    args, extra = ap.parse_known_args()

    # before torch and T1Prep are imported
    if not args.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if args.model_dir:
        os.environ["T1PREP_MODEL_DIR"] = args.model_dir
    run_t1prep(args, extra)


if __name__ == "__main__":
    main()

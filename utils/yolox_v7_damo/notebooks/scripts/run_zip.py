"""Zip + Google-Drive backup of the deliverable tree (notebook 05 zip/Drive cells).

`zip_to_drive()` is the same helper the notebook's SETUP cell used to define inline;
it now lives here so it is importable by both the notebook (Option A imports it) and
this script's `main()`. `main()` bundles `outputs/jesussebastian/` for the requested
option (B = baselines, C = optimizations) and copies the zip into Google Drive,
skipping the huge TensorRT/ONNX build artifacts.

Run from the Colab project root:
    python utils/notebooks/scripts/run_zip.py B      # baseline bundle  (default)
    python utils/notebooks/scripts/run_zip.py C      # optimization bundle
"""
from __future__ import annotations

import os
import shutil
import sys
import zipfile
from pathlib import Path


def _project_root() -> Path:
    env = os.environ.get("PROJECT_ROOT")
    if env and Path(env).exists():
        return Path(env)
    colab = Path("/content/project-dsai")
    if colab.exists():
        return colab
    return Path(__file__).resolve().parents[3]


PROJECT_ROOT = _project_root()
OWNER = "jesussebastian"
RESULTS_DIR = PROJECT_ROOT / "results" / "yolox_v7_damo"
OUTPUTS_ROOT = PROJECT_ROOT / "outputs" / OWNER

# TensorRT / ONNX build artifacts are huge binaries, never human-readable
# deliverables — always skipped from the bundle.
_SKIP_SUFFIXES = {".onnx", ".trt", ".ep", ".engine", ".plan"}

# Google-Drive mount point created by the notebook SETUP cell (drive.mount).
# It is a real FUSE filesystem, so it stays visible to `!python` subprocesses —
# which is how Option B/C invoke this script — even though the drive.mount()
# *API* only works from a live IPython kernel. We therefore copy straight into
# this directory and only fall back to drive.mount() when it is absent.
DRIVE_DIR = Path("/content/drive/MyDrive")


def _is_artifact(f: Path) -> bool:
    return f.suffix.lower() in _SKIP_SUFFIXES or ".onnx" in f.name.lower()


def _copy_to_mounted_drive(tmp_zip: Path, zip_name: str, summary: str) -> bool:
    """Copy the staged zip into an already-mounted Drive; return True on success.

    Subprocess-safe: it never calls google.colab (which needs the live IPython
    kernel and crashes a `!python` subprocess with "'NoneType' object has no
    attribute 'kernel'"). It just writes to the FUSE mount the SETUP cell made.
    """
    if not DRIVE_DIR.is_dir():
        return False
    dst = DRIVE_DIR / zip_name
    shutil.copy2(tmp_zip, dst)
    print(f"OK -- {summary} -> {dst}  ({dst.stat().st_size/1e6:.1f} MB)")
    return True


def zip_to_drive(zip_name, *, root=None, files=()):
    """Bundle deliverables into /tmp/<zip_name> and copy the zip into Google Drive.

    root  : a directory tree to include; arcnames stay relative to root.parent
            (e.g. root=OUTPUTS_ROOT -> 'jesussebastian/<model>/...').
    files : individual files to include; arcnames are relative to PROJECT_ROOT
            (e.g. 'results/yolo/<model>.json').
    TensorRT / ONNX build artifacts (*.onnx/.trt/.ep/.engine/.plan) are always
    skipped -- they are huge binaries, not human-readable deliverables.
    """
    items = []
    if root is not None:
        root = Path(root)
        if root.exists():
            items += [(f, f.relative_to(root.parent))
                      for f in sorted(root.rglob("*")) if f.is_file()]
        else:
            print(f"WARNING: {root} does not exist -- nothing from it to zip.")
    for f in files:
        f = Path(f)
        if f.is_file():
            try:
                arc = f.relative_to(PROJECT_ROOT)
            except ValueError:
                arc = Path(f.name)
            items.append((f, arc))

    tmp_zip = Path("/tmp") / zip_name
    n_written = n_skipped = 0
    with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for f, arc in items:
            if _is_artifact(f):
                n_skipped += 1
                continue
            zf.write(f, arc)
            n_written += 1

    summary = f"{n_written} files zipped ({n_skipped} build artifacts skipped)"
    # Fast path: Drive is normally already mounted by the SETUP cell, so a plain
    # filesystem copy works even from a `!python` subprocess (Option B/C).
    if _copy_to_mounted_drive(tmp_zip, zip_name, summary):
        return tmp_zip
    # Fallback: the fast path failed -> the Drive FUSE mount is absent or has gone
    # STALE. It can drop during a long subprocess job (e.g. run_optimizations), after
    # which `/content/drive/MyDrive` reads as missing even though Drive is "mounted".
    # force_remount=True RECOVERS a stale mount -- but drive.mount() only works from a
    # live IPython KERNEL; in a `!python` subprocess it raises "'NoneType' object has
    # no attribute 'kernel'" (caught below, local /tmp zip kept). This is exactly why
    # Option B/C now call run_zip.main() IN-KERNEL instead of via `!python`.
    try:
        from google.colab import drive  # noqa: PLC0415 — Colab-only, kernel-only
        drive.mount("/content/drive", force_remount=True)
        if _copy_to_mounted_drive(tmp_zip, zip_name, summary):
            return tmp_zip
        raise RuntimeError(f"{DRIVE_DIR} still absent after drive.mount(force_remount=True)")
    except Exception as e:  # noqa: BLE001
        print(f"WARNING -- Drive copy failed ({e}); kept local zip {tmp_zip}  "
              f"({tmp_zip.stat().st_size/1e6:.1f} MB); {summary}")
    return tmp_zip


def main(bundle: str = "B") -> int:
    bundle = bundle.upper()
    print("=" * 72)
    print(f"ZIP + DRIVE BACKUP — bundle '{bundle}'  (outputs/{OWNER}/)")
    print("=" * 72)

    if bundle == "B":
        # Fold the aggregated baseline CSV + log into the bundle root first.
        OUTPUTS_ROOT.mkdir(parents=True, exist_ok=True)
        for name in ("baseline_yolo_family.csv", "baseline_log.txt"):
            src = RESULTS_DIR / name
            if src.exists():
                shutil.copy2(src, OUTPUTS_ROOT / src.name)
                print(f"  folded {src.name} into bundle root")
        zip_to_drive(f"{OWNER}_yolo_B_baseline.zip", root=OUTPUTS_ROOT)
    elif bundle == "C":
        zip_to_drive(f"{OWNER}_yolo_C_optimized.zip", root=OUTPUTS_ROOT)
    else:
        print(f"unknown bundle {bundle!r}; expected 'B' or 'C'")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "B"))

"""models/onestage/setup.py
=========================
One-shot initialization for the one-stage dense detection pipeline.

Actions
-------
1. Install the pip dependencies listed in models/onestage/requirements.txt.
2. Create the per-family output directories under results/onestage/ and
   outputs/onestage/.
3. Download COCO val2017 (images + annotations) into datasets/coco/.

Usage
-----
    # everything (~1.1 GB COCO download the first time)
    python models/onestage/setup.py

    # skip COCO (if you already have it elsewhere)
    python models/onestage/setup.py --skip-coco

    # skip dependency install (if your env is already set up)
    python models/onestage/setup.py --skip-deps

    # custom COCO location (if shared across the team repo)
    python models/onestage/setup.py --coco-root /path/to/coco
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

# Resolve the repo root relative to this script's location.
HERE = Path(__file__).resolve().parent          # models/onestage/
REPO_ROOT = HERE.parent.parent                  # team repo root

REQUIREMENTS = HERE / "requirements.txt"

COCO_IMAGES_URL = "http://images.cocodataset.org/zips/val2017.zip"
COCO_ANN_URL    = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"


def _print(msg: str, level: int = 0) -> None:
    print("  " * level + msg, flush=True)


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    filename = url.rsplit("/", 1)[-1]
    _print(f"Downloading {filename} ...", 1)

    try:
        from tqdm import tqdm

        class _TqdmUpTo(tqdm):
            def update_to(self, b: int = 1, bsize: int = 1, tsize: int | None = None) -> None:
                if tsize is not None:
                    self.total = tsize
                self.update(b * bsize - self.n)

        with _TqdmUpTo(unit="B", unit_scale=True, miniters=1, desc=f"  {filename}") as t:
            urllib.request.urlretrieve(url, dest, reporthook=t.update_to)
    except ImportError:
        urllib.request.urlretrieve(url, dest)

    _print(f"-> {dest}", 1)


def _extract(zip_path: Path, target_dir: Path) -> None:
    _print(f"Extracting -> {target_dir}", 1)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)
    zip_path.unlink()


def install_dependencies() -> None:
    _print("--- Installing pip dependencies --------------------------------")
    if not REQUIREMENTS.exists():
        _print(f"requirements.txt not found at {REQUIREMENTS}; skipping.", 1)
        return
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(REQUIREMENTS)],
        text=True,
    )
    if result.returncode != 0:
        _print("pip install failed (see output above).", 1)
        sys.exit(1)
    _print("OK\n")


def create_output_dirs() -> None:
    _print("--- Creating output directories -------------------------------")
    for d in (
        REPO_ROOT / "results" / "onestage",
        REPO_ROOT / "outputs" / "onestage",
        REPO_ROOT / "docs"    / "onestage",
    ):
        d.mkdir(parents=True, exist_ok=True)
    _print("OK\n")


def download_coco(coco_root: Path) -> None:
    _print(f"--- COCO val2017 -> {coco_root} ---")
    coco_root.mkdir(parents=True, exist_ok=True)
    ann_file = coco_root / "annotations" / "instances_val2017.json"
    val_dir  = coco_root / "val2017"

    if ann_file.exists():
        _print("Annotations already present.", 1)
    else:
        z = coco_root / "annotations.zip"
        _download(COCO_ANN_URL, z)
        _extract(z, coco_root)

    if val_dir.exists() and any(val_dir.iterdir()):
        _print(f"val2017 images already present ({sum(1 for _ in val_dir.iterdir())} files).", 1)
    else:
        z = coco_root / "val2017.zip"
        _download(COCO_IMAGES_URL, z)
        _extract(z, coco_root)

    _print("OK\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Initialize the one-stage detection pipeline.")
    ap.add_argument("--skip-deps", action="store_true", help="Skip the pip dependency install.")
    ap.add_argument("--skip-coco", action="store_true", help="Skip the COCO val2017 download.")
    ap.add_argument("--coco-root", default=str(REPO_ROOT / "datasets" / "coco"),
                    help="Destination for COCO val2017 (default: datasets/coco at repo root).")
    args = ap.parse_args()

    print("=" * 64)
    print("  models/onestage  --  initialization script")
    print("=" * 64 + "\n")

    if not args.skip_deps:
        install_dependencies()
    create_output_dirs()
    if not args.skip_coco:
        download_coco(Path(args.coco_root))

    print("=" * 64)
    print("  Done. See models/onestage/README.md for the next steps.")
    print("=" * 64)


if __name__ == "__main__":
    main()

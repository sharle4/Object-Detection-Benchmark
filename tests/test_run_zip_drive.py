"""Regression test for the Option B/C Drive-copy bug in run_zip.zip_to_drive.

Bug: zip_to_drive() called google.colab.drive.mount() as the first step of the
copy. Option B/C invoke run_zip.py as a `!python` subprocess, which has no live
IPython kernel, so drive.mount() raised "'NoneType' object has no attribute
'kernel'" and the zip never reached Drive — even though the SETUP cell had
already mounted Drive at /content/drive (a FUSE mount visible to subprocesses).

These tests run with pure stdlib (no torch / no Colab) and assert the
subprocess-safe behaviour: copy into an already-mounted Drive directory without
touching google.colab, and fall back gracefully (keep the local zip) when Drive
is not mounted.
"""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "utils" / "notebooks" / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import run_zip  # noqa: E402


def _ensure_staging_dir() -> None:
    """zip_to_drive stages the zip in /tmp (correct on Colab/Linux). On Windows
    Path('/tmp') resolves to C:\\tmp; make sure it exists so the test exercises
    the Drive-copy logic, not a missing-staging-dir error."""
    Path("/tmp").mkdir(parents=True, exist_ok=True)


def _make_source_tree(base: Path) -> Path:
    """A tiny deliverable tree like outputs/jesussebastian/."""
    root = base / "jesussebastian"
    (root / "yolox_m" / "results").mkdir(parents=True)
    (root / "yolox_m" / "results" / "summary.csv").write_text("a,b\n1,2\n")
    (root / "_optimization_results").mkdir(parents=True)
    (root / "_optimization_results" / "optimization_summary.csv").write_text("m,ms\n")
    return root


def test_copies_to_already_mounted_drive_without_colab(tmp_path, monkeypatch):
    """When Drive is already mounted, the zip lands in DRIVE_DIR via a plain
    filesystem copy — no google.colab call (which would crash in a subprocess)."""
    _ensure_staging_dir()
    drive_dir = tmp_path / "drive" / "MyDrive"
    drive_dir.mkdir(parents=True)
    monkeypatch.setattr(run_zip, "DRIVE_DIR", drive_dir)

    # Make `from google.colab import drive` blow up if anything tries it, proving
    # the success path never touches the Colab API.
    monkeypatch.setitem(
        sys.modules, "google.colab",
        type(sys)("google.colab.boom"),  # a module with no `drive` attr
    )

    src = _make_source_tree(tmp_path / "src")
    run_zip.zip_to_drive("bundle_test.zip", root=src)

    assert (drive_dir / "bundle_test.zip").is_file(), \
        "zip was not copied into the already-mounted Drive directory"


def test_keeps_local_zip_when_drive_absent(tmp_path, monkeypatch):
    """No mounted Drive and no usable Colab API -> keep the local /tmp zip, no crash."""
    _ensure_staging_dir()
    monkeypatch.setattr(run_zip, "DRIVE_DIR", tmp_path / "nonexistent" / "MyDrive")

    src = _make_source_tree(tmp_path / "src")
    tmp_zip = run_zip.zip_to_drive("bundle_absent.zip", root=src)

    assert Path(tmp_zip).is_file(), "local fallback zip should still exist"
    assert not (tmp_path / "nonexistent" / "MyDrive").exists(), \
        "must not have created/copied into an unmounted Drive path"


if __name__ == "__main__":
    # Minimal no-pytest harness: emulate tmp_path + the two monkeypatch calls used.
    import tempfile
    import types

    class _MP:
        def __init__(self):
            self._undo = []

        def setattr(self, obj, name, val):
            old = getattr(obj, name)
            self._undo.append(lambda: setattr(obj, name, old))
            setattr(obj, name, val)

        def setitem(self, dct, key, val):
            had = key in dct
            old = dct.get(key)
            self._undo.append(
                lambda: (dct.__setitem__(key, old) if had else dct.pop(key, None)))
            dct[key] = val

        def undo(self):
            for fn in reversed(self._undo):
                fn()

    failures = 0
    for fn in (test_copies_to_already_mounted_drive_without_colab,
               test_keeps_local_zip_when_drive_absent):
        with tempfile.TemporaryDirectory() as d:
            mp = _MP()
            try:
                fn(Path(d), mp)
                print(f"PASS  {fn.__name__}")
            except Exception as e:  # noqa: BLE001
                failures += 1
                print(f"FAIL  {fn.__name__}: {type(e).__name__}: {e}")
            finally:
                mp.undo()
    sys.exit(1 if failures else 0)

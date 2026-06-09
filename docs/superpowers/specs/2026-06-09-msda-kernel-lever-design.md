# Technique #3 — MSDA CUDA kernel lever — design

**Date:** 2026-06-09
**Owner:** Antoine (P5 — DETR family + shared utils)
**Status:** approved (autonomous — user said proceed without asking), pre-plan

## Problem

Part 1 found Deformable-DETR's ~263 ms is dominated by `MultiScaleDeformableAttention`
(MSDA). HF's `DeformableDetrModel` runs a **pure-PyTorch MSDA fallback** unless its custom
CUDA kernel is JIT-compiled — which happens only when `ninja` is importable (and CUDA is
available) at the moment the kernel is first loaded. With the kernel, MSDA runs ~3× faster
(~90 ms vs 263 ms on a T4); **mAP is identical either way.** This is technique #3.

## Why #3 is NOT a build_config_model branch (the key design decision)

Unlike #1/#2/#4, the MSDA kernel is **global, lazy, build-time process state** — not a
per-instance transform you can toggle. Once HF loads (or fails to load) the kernel in a
process, *every* Deformable model in that process uses that path. So `+msda` cannot be a
`build_config_model` config: the matrix loads Deformable's `baseline` first, which locks the
MSDA path before any later `+msda` cell could change it — a `+msda` row would just duplicate
`baseline`. Putting it in `BASE_CONFIGS`/`PROFILED_CONFIGS` would therefore be **misleading**.

Instead #3 is a **session/process-level build gate**, measured by a dedicated verifier against
the Part-1 fallback number. This matches the project's documented stance: *report the fallback
(~263 ms, cross-team-comparable, no build) AND the kernel number (deployable).*

## Architecture

New lever module `optim/detr_acceleration/msda_kernel.py`:

- `ninja_available() -> bool` — `import ninja` works? (the gate HF checks).
- `ensure_ninja(*, quiet=True) -> bool` — pip-install ninja if missing; return availability.
  **Must run before the first Deformable import** (documented in the docstring + verifier).
  Invalidates importlib caches so a fresh install is seen.
- `kernel_is_active() -> Optional[bool]` — best-effort introspection of HF's deformable module
  global (set lazily on first MSDA forward): `True` kernel, `False` fallback, `None` if
  transformers isn't importable or the symbol is version-shifted. Call **after a forward**.

New verifier `optim/detr_acceleration/verify_msda.py`:

- Optional `--ensure-ninja` (install ninja first; warns it must precede the Deformable import,
  i.e. run in a fresh runtime).
- Loads `deformable_detr_r50`, runs the Part-1 protocol (50 warmup + 1000 iters), detects the
  active MSDA path, cross-references the Part-1 fallback mean from
  `results/distill/baseline_detr_family.csv`, and reports the kernel speedup + the
  fallback/deployable framing. Honest when the kernel isn't active (tells you to re-run with
  `--ensure-ninja` in a fresh runtime).

No changes to `op_configs` / `run_matrix` / `profile_ops` (see "Why #3 is NOT a branch").

## Components & boundaries

| Unit | Responsibility | Depends on | Tested |
|------|----------------|------------|--------|
| `ninja_available` | is ninja importable | stdlib | local (returns bool) |
| `ensure_ninja` | install ninja, report availability | pip subprocess | Colab |
| `kernel_is_active` | which MSDA path HF loaded | transformers (lazy, optional) | local (returns None, no raise) + Colab |
| `verify_msda.main` | load Deformable, bench, detect, report vs Part-1 | torch, utils, op_configs (lazy) | Colab |

## Testing strategy

- **Local (no torch/transformers):** `test_msda_kernel.py` — `ninja_available()` returns a
  `bool`; `kernel_is_active()` returns `None` (transformers absent) **without raising**. Plus
  `py_compile` on both modules.
- **Colab (T4):** `python -m optim.detr_acceleration.verify_msda --ensure-ninja` in a fresh
  runtime → kernel active, ~90 ms, ~3× vs the Part-1 fallback. Without ninja → fallback path
  reported, no speedup, guidance printed.

## Out of scope

- Integrating `+msda` into the matrix/harness configs (impossible to measure meaningfully in one
  process — see the design decision above).
- Forcing the fallback in a ninja-present session (fragile HF-internal monkeypatching across
  transformers versions). The fallback number is the Part-1 baseline; we cross-reference it.
- Technique #5 CUDA graphs (separate item).

## Risks

- **`kernel_is_active` is version-sensitive** (the HF module global path may differ across
  transformers releases). Mitigated: best-effort with try/except → `None`, and the verifier
  still reports the measured latency and the vs-fallback ratio regardless. mAP equality means
  there's no correctness risk from a wrong detection — only a cosmetic "unknown path" label.
- **`ensure_ninja` only helps in a fresh runtime** — if Deformable was already imported, the
  path is locked. The verifier prints this explicitly.

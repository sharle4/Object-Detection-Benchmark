# Technique #4 — torch.compile lever — design

**Date:** 2026-06-08
**Owner:** Antoine (P5 — DETR family + shared utils)
**Status:** approved, pre-plan

## Problem

Part 1 found that at batch-size 1 on a T4 the DETR family is **kernel-launch-bound** — many
small CUDA kernels, each with launch + Python dispatch overhead, on an otherwise idle GPU.
`torch.compile` with `mode="reduce-overhead"` fuses kernels and uses CUDA-graph capture to
collapse that launch overhead, which is exactly the bottleneck this lever targets.

This is technique #4 in the acceleration roadmap (after #1 conv+BN fold and #2 AMP FP16). It
must land as a tracked lever that plugs into both existing measurement tools — the whole-model
matrix (`run_matrix.py`) and the per-op delta harness (`profile_ops.py`) — via the shared
`op_configs.build_config_model` seam.

## Decisions (locked during brainstorming)

- **Configs:** two — `+compile` (`torch.compile(mode="reduce-overhead")` on the fp32 model) and
  `+compile+amp` (compile stacked under AMP autocast, reusing the existing `AutocastWrapper`).
  Mirrors how `+convbn`/`+amp`/`+convbn+amp` already stack.
- **Mode:** `reduce-overhead` (the roadmap's target — CUDA-graph capture for bs=1 launch overhead).
  `fullgraph=False` (HF DETR models have graph breaks; degrade gracefully, don't error).
  `dynamic=False` (input is static 640×640 bs=1).
- **Model scope:** attempt all 4 models. Deformable is the risky one (custom MSDA kernel + graph
  breaks); any hard failure is recorded in the `notes` column per the existing matrix/harness
  failure-tolerance and never aborts the run.
- **Correctness:** no hard equivalence assert (inductor reorders fp ops); validate via mAP like
  AMP — accept ≤0.3 drop, flag larger. `+compile` fp32 ≈ 0 drop expected; `+compile+amp` inherits
  AMP's small drop.
- **Local test bar:** `py_compile` (torch isn't installed locally and compile needs a GPU to be
  meaningful); correctness is Colab-verified via `verify_compile.py`.

## Architecture

New lever module `optim/detr_acceleration/torch_compile.py`:

```python
def compile_model(model, *, mode="reduce-overhead", fullgraph=False, dynamic=False):
    """Return torch.compile(model, mode=mode, fullgraph=fullgraph, dynamic=dynamic).

    Part 1 justification: bs=1 is kernel-launch-bound; reduce-overhead fuses kernels and
    captures CUDA graphs to remove launch overhead. fullgraph=False tolerates HF DETR
    graph breaks; dynamic=False since the benchmark input is static 640x640 bs=1.
    First call compiles (tens of seconds) — absorbed by the protocol's 50-iter warmup.
    """
```

Thin by design — the lever is the well-chosen `torch.compile` call + its documented rationale.
torch imported lazily inside the function (module stays import-light, consistent with the other
levers).

### Config branches (op_configs.build_config_model)

Add two branches, after the existing ones:

- `+compile` → `compile_model(m)`; precision `"fp32"`, optimization `"torch.compile reduce-overhead"`,
  notes describing fullgraph=False / dynamic=False / warmup-absorbs-compile.
- `+compile+amp` → `AutocastWrapper(compile_model(m), dtype=torch.float16)`; precision
  `"fp16-autocast"`, optimization `"torch.compile reduce-overhead + amp autocast"`.

`build_config_model` already imports `AutocastWrapper` lazily; add a lazy import of `compile_model`.

### Config lists

- `run_matrix.BASE_CONFIGS` += `"+compile"`, `"+compile+amp"`.
- `profile_ops.PROFILED_CONFIGS` += `"+compile"`, `"+compile+amp"`.

Both tools then exercise the new configs with no further change.

### Verifier

`optim/detr_acceleration/verify_compile.py` — same shape as `verify_amp.py`: per model, benchmark
baseline FP32 vs `+compile` vs `+compile+amp` with the Part 1 protocol (50 warmup absorbs compile,
1000 iters), and with `--map`, report each config's mAP vs the FP32 baseline (flag drop > 0.3).
Runnable as `python -m optim.detr_acceleration.verify_compile detr_r50 [--map]`.

## Harness interaction (the synergy)

The per-op harness tags leaf-module forwards with `record_function("optype::Cls")`. Under
`torch.compile`, inductor runs a fused graph that bypasses those Python module forwards, so the
leaf hooks largely don't fire and most device time lands in the **`fused/other`** row — exactly
the "best-effort op-type + flag fused" behavior the harness was designed for. The leaderboard will
read "+compile collapses Conv/BN/activation into a few fused kernels," which is the honest,
intended story (not a harness bug). The hooks may also trigger a recompile on compiled configs;
benign — it only inflates `fused/other`.

## Components & boundaries

| Unit | Responsibility | Depends on | Tested |
|------|----------------|------------|--------|
| `torch_compile.compile_model` | wrap a model with the chosen `torch.compile` config | torch (lazy) | py_compile + Colab |
| `op_configs` (+2 branches) | map `+compile`/`+compile+amp` → model | torch_compile, AutocastWrapper (lazy) | Colab + existing run_matrix test unaffected |
| `run_matrix` / `profile_ops` config lists | include the new configs | — | Colab |
| `verify_compile` | baseline vs compile vs compile+amp latency (+mAP) | torch, utils (lazy) | Colab |

## Testing strategy

- **Local:** `py_compile` all touched/new modules. `test_run_matrix.py` must still pass (the
  `BASE_CONFIGS` change is data-only; `make_row`/`write_csv`/`build_summary` untouched). The
  `BASE_CONFIGS`/`PROFILED_CONFIGS` additions are the only locally-observable change and are
  inert without torch.
- **Colab (T4):** `python -m optim.detr_acceleration.verify_compile detr_r50` — confirm `+compile`
  is faster than baseline (or records a clean failure for Deformable), and `+compile+amp` is the
  fastest. Then `run_matrix` + `profile_ops` pick up the new configs; confirm the matrix CSV gains
  the rows and the op-leaderboard shows a large `fused/other` for compiled configs. `--map` to
  validate accuracy.

## Out of scope

- Techniques #3 MSDA and #5 CUDA graphs (separate roadmap items; #5 partly overlaps with
  reduce-overhead's CUDA-graph capture — revisit after this lands).
- `max-autotune` mode (very slow to compile on Colab; `reduce-overhead` is the roadmap target).
- Charts specific to compile (the existing matrix/op-delta charts already render the new configs).

## Risks

- **Deformable + compile may hard-fail or not speed up** (custom MSDA kernel, graph breaks).
  Mitigated by `fullgraph=False` + the failure-tolerant `notes` column; never aborts the run.
- **Compile time inflates wall-clock** (~8 compilations across the matrix). Latency numbers are
  `cuda.Event` around the *warm* forward, so unaffected; only the run takes a few minutes longer.
- **reduce-overhead CUDA graphs require a stable input pointer** — satisfied by the fixed image
  reused every iter; flagged so a future change to dynamic inputs doesn't silently break it.

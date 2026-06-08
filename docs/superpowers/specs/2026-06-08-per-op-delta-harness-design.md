# Per-op acceleration-delta harness — design

**Date:** 2026-06-08
**Owner:** Antoine (P5 — DETR family + shared utils)
**Status:** approved, pre-plan

## Problem

`optim/detr_acceleration/run_matrix.py` measures **whole-model** latency deltas per
`(model × config)` — baseline / +convbn / +amp / +convbn+amp. That answers "how much
faster is the whole model" but not "**which operations** got faster, and by how much."

Part 1 profiling (in the untracked scratch notebook) already produces a per-op-type
breakdown (`backbone_ops.csv`: Conv2d / FrozenBatchNorm2d / ReLU / Linear / SDPA …) and
a per-submodule breakdown (`submodules.csv`) — but only for the **unmodified** model.

The goal of this work is to **fuse those two views**: run the per-op-type profiler *under
each optimization config* and report the **delta per op-type**, so we can see e.g. "AMP cut
Conv2d 1.6× but left FrozenBN unchanged; +convbn removed FrozenBN entirely." The end use is
to rank op-types by how much each technique speeds them up and combine the biggest wins with
what teammates (other detector families) found, toward a maximally-acceleratable model.

This spec covers **only the harness**, wired against the two *existing* techniques (convbn,
amp). The three queued techniques (#3 MSDA, #4 torch.compile, #5 CUDA graphs) are follow-on
specs; the harness is designed so each lands as **one branch** in a shared config builder and
is picked up automatically.

## Decisions (locked during brainstorming)

- **Granularity:** op-type (Conv2d, FrozenBatchNorm2d, ReLU, Linear, LayerNorm, SDPA/attention,
  MaxPool …) — `nn.Module` class granularity, matching Part 1's `backbone_ops.csv`.
- **Fusion handling:** best-effort op-type. Device time the profiler can attribute to a tagged
  op-type region is reported per op-type; anything not under a tag (fused kernels under
  torch.compile / CUDA graphs in the future) is bucketed into a single **`fused/other`** row
  and flagged. Honest about what each technique actually did.
- **Scope/sequencing:** harness first, proven against convbn + amp. #3/#4/#5 are later specs.
- **Output:** `op_deltas.csv` + a ranked **leaderboard markdown** (the combine-with-friends
  synthesis), matching the existing `run_matrix` CSV+MD convention.

## Architecture

New tracked module `optim/detr_acceleration/profile_ops.py`, runnable as:

```
python -m optim.detr_acceleration.profile_ops
python -m optim.detr_acceleration.profile_ops detr_r50 deformable_detr_r50
```

### Shared config builder (refactor)

`run_matrix._build_config_model(model_name, config, x)` maps a config string
(`baseline`/`+convbn`/`+amp`/`+convbn+amp`) → `(model, precision, optimization, notes)`. Extract
it into a new shared module `optim/detr_acceleration/op_configs.py` as
`build_config_model(...)`, and have `run_matrix` import it (no behavior change). `profile_ops`
imports the same builder. This makes "what `+amp` means" defined **once**; when #3/#4/#5 land,
each adds one branch here and both the whole-model matrix and the per-op harness see it.

- `op_configs.py` keeps torch/optim imports **lazy inside the function**, like `run_matrix`,
  so importing the module is torch-free.
- `run_matrix.BASE_CONFIGS` / `DEFAULT_MODELS` stay where they are (or move alongside the
  builder if cleaner — implementer's call, but `run_matrix`'s public behavior and its existing
  test must be unaffected).

### Measurement method (torch-dependent, lazy)

For one `(model, config)`:

1. Build the config model via `op_configs.build_config_model`. (Fresh model per config —
   +convbn folds weights in place, same constraint as `run_matrix`.)
2. **Tag leaf modules:** register forward pre/post hooks that open/close a
   `torch.profiler.record_function("optype::{ClassName}")` region around each leaf module's
   forward. Leaf = module with no children. The AutocastWrapper's inner model is the real
   model, so tagging walks `wrapped.model` when the config returns a wrapper.
3. Run `torch.profiler.profile(activities=[CPU,CUDA])` for a small fixed number of iters
   (e.g. 10 warmup + 30 profiled — tunable constant, hard-coded for cross-run comparability,
   no CLI flag) on the team's fixed image.
4. Aggregate `self_device_time` (with the ≥2.4 `self_cuda_time_total → self_device_time_total`
   shim from CLAUDE.md) **per op-type label**. Total measured device time minus the sum of
   labelled time → **`fused/other`**.
5. Return `{op_type: ms}` for that config.

### Delta computation (pure)

Profile `baseline` and each config, then diff per op-type:

- `delta_ms = baseline_ms − config_ms` (positive = saved time)
- `speedup = baseline_ms / config_ms` when both > 0
- op-types present in baseline but absent under a config (e.g. FrozenBN after +convbn) →
  `config_ms = 0`, marked **removed/folded** (speedup reported as `folded`, not ∞)
- `fused` flag set on the `fused/other` row and on any op-type whose attribution dropped
  because a config fused it away

### Artifacts (gitignored, `results/optim/`)

- `detr_acceleration_op_deltas.csv` — columns:
  `model, config, op_type, baseline_ms, config_ms, delta_ms, speedup, fused, notes`
- `detr_acceleration_op_leaderboard.md` — op-types ranked by speedup per config, across the
  four models; calls out the biggest win per technique and the removed/folded ops. This is the
  synthesis that feeds the cross-team "combine the most-acceleratable ops" goal.

## Components & boundaries

| Unit | Responsibility | Depends on | Tested |
|------|----------------|------------|--------|
| `op_configs.build_config_model` | config string → (model, precision, optimization, notes) | torch + technique modules (lazy) | via existing `run_matrix` behavior + Colab |
| `profile_ops` profiler path | tag leaves, run profiler, aggregate per op-type | torch.profiler (lazy) | Colab-verified |
| `aggregate_optypes` | profiler events → `{op_type: ms}` incl. `fused/other` | pure (takes parsed events) | local unit test |
| `diff_ops` | baseline + config dicts → per-op delta rows | pure | local unit test |
| `rank_leaderboard` | rows → ranked markdown | pure | local unit test |
| `write_csv` | rows → CSV (fixed column order) | pure (`csv`) | local unit test |

Pure helpers take already-parsed inputs (plain dicts/lists), so they run with **no torch** —
the local test bar, same pattern as `test_run_matrix.py`.

## Testing strategy

- **Local (no torch):** unit-test `aggregate_optypes` (incl. the `fused/other` residual and a
  removed-op case), `diff_ops` (speedup, folded, fused flags), `rank_leaderboard` ordering, and
  `write_csv` column order — in `optim/detr_acceleration/tests/test_profile_ops.py`.
- **Local syntax bar:** `py_compile` the torch-importing parts.
- **`run_matrix` regression:** its existing `test_run_matrix.py` must still pass after the
  `_build_config_model → op_configs` extraction (proves the refactor is behavior-preserving).
- **Colab:** run `python -m optim.detr_acceleration.profile_ops` on T4; confirm Conv2d/BN/ReLU
  rows appear, +convbn shows FrozenBN folded, +amp shows Conv2d/Linear speedups, and the
  `fused/other` residual is small for the eager configs.

## Out of scope

- Techniques #3 MSDA, #4 torch.compile, #5 CUDA graphs (follow-on specs; harness is built to
  absorb them via `op_configs`).
- Charts (CSV + leaderboard MD only this round).
- Submodule-granularity or raw-kernel deltas (op-type only, per the locked decision).
- mAP under each config (already covered by `run_matrix` / verifiers; this harness is latency-
  attribution only).

## Risks

- **Hook overhead skews per-op time.** record_function adds CPU overhead; per-op *device* time
  is the reported quantity and is comparatively robust, but absolute ms won't match `cuda.Event`
  wall time. Reported as profiler-time attribution (consistent with Part 1), not as the headline
  latency — `run_matrix` remains the headline latency source.
- **AutocastWrapper indirection.** Tagging must descend into `wrapped.model`; a forgotten unwrap
  would tag nothing and dump everything into `fused/other`. Covered by the Colab check that the
  +amp `fused/other` residual is small.
- **Deformable MSDA fallback vs kernel** changes which ops dominate; out of scope here but noted
  so the later #3 spec accounts for it.

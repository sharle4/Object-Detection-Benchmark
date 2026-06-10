# Techniques #5–#8 — selective AMP, cuDNN re-autotune, channels-last, superfast stack — design

**Date:** 2026-06-10
**Owner:** Antoine (P5 — DETR family + shared utils)
**Status:** approved (autonomous — user said implement all without asking), pre-plan

## Problem

The first Colab T4 run of `profile_ops` (per-op device-time deltas, recorded in CLAUDE.md
"Measured per-op findings") showed the existing whole-model configs are blunt instruments:

1. **Full `+amp` regresses the transformer head.** Backbone Conv2d wins big (detr 1.6×,
   deformable 2.05×) and Deformable's encoder Linear wins 3.07× (+32 ms), but the head
   Linear REGRESSES 0.50–0.67× (−4 to −12 ms) on detr/cond/dab — at bs=1 the decoder
   matmuls are too small for Tensor Cores to beat the FP16 cast overhead.
2. **`+convbn` only nets ~7 ms of its ~13.5 ms FrozenBN saving** because Conv2d *rises*
   ~3–6 ms post-fold — strongly suspected cuDNN picking a worse conv algo once folding
   changes the weights. `cudnn.benchmark=True` (fixed shapes) should re-autotune.
3. **No config combines each op-type's winner.** The data points to: convbn everywhere +
   AMP only where it wins (backbone, Deformable encoder) + `torch.compile` on the FP32
   head (kernel-launch-bound decoder) — the "super-fast" recipe.

Each fix is one technique = one lever module + one branch in `op_configs.build_config_model`
+ one entry in `run_matrix.BASE_CONFIGS` and `profile_ops.PROFILED_CONFIGS`, so both the
wall-clock matrix and the per-op delta harness measure it with zero extra wiring.

## Techniques and config names

| # | Config | What it does | Hypothesis it tests |
|---|--------|--------------|---------------------|
| #5 | `+amp-backbone` | autocast ONLY the backbone (and Deformable's encoder); head stays FP32 eager | keeps AMP's Conv2d/encoder-Linear wins, drops the −10 to −12 ms head-Linear regression |
| #6 | `+cudnnbench` | cudnn.benchmark scoped to the forward (control row, no fold) | benchmark-mode baseline gain on fixed shapes |
| #6 | `+convbn+cudnnbench` | fold, then benchmark-mode | recovers the ~6 ms post-fold Conv2d regression → convbn net toward ~13 ms |
| #7 | `+chlast+amp-backbone` | `.to(memory_format=channels_last)` + #5 | NHWC lets FP16 backbone convs hit Tensor Cores fully (Tier-3, +5–15% backbone claimed) |
| #8 | `+superfast` | convbn + #5 + compile(head, FP32) + cudnn-benchmark scope | the stacked per-op winners beat every single lever |

Also `+convbn+amp-backbone` as a cheap ablation row (superfast minus head-compile minus
cudnnbench) so the superfast attribution is readable.

**#7 is a judgment addition** (the user invited extras): the per-op data says the backbone
Conv2d is exactly where AMP wins, and channels-last is the layout that maximizes FP16 conv
Tensor-Core throughput; it is ~20 lines and rides the same seam. Recorded in CLAUDE.md.

**Numbering note:** CLAUDE.md previously reserved #5 for CUDA graphs and #6 for TensorRT.
Those move to #9/#10 in the on-disk CLAUDE.md update (untracked, not committed).

## Key design decisions

### Selective AMP: patch the submodule's forward in place (not a nested-disable wrapper)

Three options considered:

- **(A) chosen — in-place forward patch:** resolve the target submodule(s) by dotted path,
  replace `module.forward` with a closure that runs the original forward under
  `torch.autocast(cuda, fp16)` and then **casts all floating outputs back to FP32**
  (recursively over tensors / tuples / lists / dicts). The boundary cast is mandatory:
  without it the FP16 backbone features meet an FP32 head Linear → the documented
  `mat1 and mat2 must have the same dtype` failure.
- (B) whole-model `AutocastWrapper` + nested `autocast(enabled=False)` patches on the head:
  inverse scoping; touches many more modules (encoder+decoder+heads) and still needs
  boundary casts into the disabled regions.
- (C) enter/exit autocast via forward_pre/post hooks: same effect as (A) but splits one
  region across two hooks with hidden state; harder to reason about on exceptions.

(A) wins: smallest patched surface (1–2 containers), works because `build_config_model`
loads a **fresh model per config** (in-place mutation can't leak), and `profile_ops` needs
no unwrap changes — the returned model is the bare HF model, so leaf tagging shows exactly
the intended picture (backbone Conv2d FP16, head Linear untouched).

Scope resolution is a **pure helper** `scoped_module_paths(model_class_name)`:
class name contains `"Deformable"` → `["model.backbone", "model.encoder"]`; else
`["model.backbone"]` (all four HF variants expose `.model.backbone`). Path resolution is a
plain getattr-chain (`_resolve_module`) — torch-free, locally unit-testable on
SimpleNamespace doubles; a missing path raises with the available children listed, which the
harnesses record in `notes` (never fatal to the matrix).

### cudnn.benchmark: a forward-scoped wrapper, not a global toggle

`torch.backends.cudnn.benchmark` is process-global — set naively inside a config branch it
would leak into every subsequent matrix cell and corrupt the deltas (the same class of bug
as MSDA's global state, but cheaply toggleable). So #6 is `CudnnBenchmarkWrapper`: forward
saves the flag, sets `True`, runs, restores in `finally`. The autotune cache persists
process-wide but is **only consulted while the flag is on**, so other configs are untouched.
Autotuning happens on the first forwards per shape — absorbed by warmup (10 iters in
profile_ops, 50 in run_matrix).

### Superfast: composition of the per-op winners, per-model variant

`apply_superfast(model, *, sample_input)`:

1. `fuse_conv_frozen_bn` (exact, rtol=1e-3 gate as in `+convbn`),
2. selective autocast on `scoped_module_paths(...)` (backbone; + encoder on Deformable),
3. `compile_model(...)` (reduce-overhead, FP32) on the **head**: `model.encoder` +
   `model.decoder` for detr/cond/dab; **decoder only** for Deformable (its encoder is
   AMP-scoped — the 3.07× GEMM win — and `+compile+amp` already covers compiled-AMP there),
4. wrap in `CudnnBenchmarkWrapper` (recovers the post-fold conv algo, per #6).

Submodule compilation = assign `parent.sub = compile_model(sub)` (OptimizedModule is an
nn.Module; HF calls it with kwargs unchanged). `reduce-overhead` CUDA-graph capture on a
submodule receives a fresh input tensor each call — inductor's cudagraph wrapper copies
inputs into static buffers, so this is supported; if it fails on a model (Deformable's
decoder MSDA cross-attn is the risk), the harness records it in `notes` and moves on.
The head-compile plan (`superfast_plan(model_class_name) -> {amp: [...], compile: [...]}`)
is a pure, locally-tested helper.

In `profile_ops`, the compiled head's leaf regions vanish into `fused/other` (same known
artifact as `+compile`); the backbone rows stay attributable. Documented, expected.

### What stays out

- **#9 CUDA graphs (was #5):** still gated on #4's `run_matrix` numbers — `reduce-overhead`
  already captures CUDA graphs, so the marginal value is undecidable before the user's T4
  run. No code.
- **#10 TensorRT (was #6):** a separate deployment workstream (torch_tensorrt install,
  MSDA plugin gap, INT8 calibration); too heavy to bundle and unverifiable locally. No code.
- mAP inside `run_matrix` — unchanged; mAP validation stays in the per-technique verifiers
  (`--map`, accept ≤0.3 drop, flag larger; all new configs are lossy → no equivalence assert,
  except the convbn sub-step which keeps its scale-aware gate).

## Architecture

New lever modules (all torch-free at import; torch imported lazily inside functions so the
pure helpers stay locally testable; py_compile is the local bar for the torch paths):

- `optim/detr_acceleration/selective_amp.py` — `scoped_module_paths`, `_resolve_module`,
  `apply_selective_autocast(model, paths=None, dtype=fp16)` (+ `_cast_floats` boundary cast).
- `optim/detr_acceleration/cudnn_benchmark.py` — `wrap_cudnn_benchmark(model)` returning the
  flag-scoped wrapper (class created lazily to keep the import torch-free).
- `optim/detr_acceleration/channels_last.py` — `apply_channels_last(model)` (+ an input-side
  `.to(memory_format=channels_last)` in its forward wrapper so the fixed image is converted
  per call, ~1 MB copy, negligible).
- `optim/detr_acceleration/superfast.py` — `superfast_plan`, `apply_superfast`.

Wiring (one branch / one entry each, per the seam contract):

- `op_configs.py`: branches for `+amp-backbone`, `+cudnnbench`, `+convbn+cudnnbench`,
  `+convbn+amp-backbone`, `+chlast+amp-backbone`, `+superfast`; plus a torch-free
  `KNOWN_CONFIGS` list so a local test can assert `BASE_CONFIGS`/`PROFILED_CONFIGS` ⊆
  `KNOWN_CONFIGS` (drift guard).
- `run_matrix.py BASE_CONFIGS` → `[baseline, +convbn, +amp, +convbn+amp, +amp-backbone,
  +convbn+amp-backbone, +cudnnbench, +convbn+cudnnbench, +chlast+amp-backbone, +compile,
  +compile+amp, +superfast]`; backend column: `inductor` for `+compile*`, `mixed` for
  `+superfast`, else `eager`.
- `profile_ops.py PROFILED_CONFIGS` → same minus `baseline`.

Verifiers (existing per-technique pattern, Part-1 protocol, `--map` optional):

- `verify_amp_backbone.py` — baseline vs `+amp` vs `+amp-backbone`; prints the per-region
  dtype split so "head stayed FP32" is visible.
- `verify_cudnn_bench.py` — baseline, `+convbn`, `+cudnnbench`, `+convbn+cudnnbench`.
- `verify_superfast.py` — baseline, each single lever's config, `+superfast`; reports
  whether superfast beats the best single lever (the acceptance question).

## Components & boundaries

| Unit | Responsibility | Depends on | Tested |
|------|----------------|------------|--------|
| `scoped_module_paths` / `superfast_plan` | which submodules get AMP / compile per model class | nothing | local pytest |
| `_resolve_module` | dotted-path getattr chain w/ helpful error | nothing | local pytest |
| `apply_selective_autocast` | patch forwards w/ autocast + fp32 boundary cast | torch (lazy) | Colab verifier |
| `wrap_cudnn_benchmark` | flag-scoped benchmark mode | torch (lazy) | Colab verifier |
| `apply_channels_last` | NHWC model+input | torch (lazy) | Colab (matrix row) |
| `apply_superfast` | compose #1+#5+head-compile+#6 | the lever modules | Colab verifier |
| `build_config_model` branches | config string → built model | levers (lazy) | Colab; KNOWN_CONFIGS drift guard local |

## Testing strategy

- **Local (no torch, Python 3.14):** `test_selective_amp.py` (path mapping for all four HF
  class names incl. Deformable; `_resolve_module` on SimpleNamespace; error lists children),
  `test_superfast.py` (plan mapping), `test_op_configs.py` (KNOWN_CONFIGS ⊇ both tool lists,
  no duplicates). Existing local tests keep passing. `py_compile` over all new modules.
- **Colab (T4):** per-technique verifier runs + `profile_ops` + `run_matrix`; user runs and
  reports back after each lever lands. mAP via `--map` (≤0.3 drop accepted, larger flagged).

## Commit plan

1. spec + plan (force-add past gitignore),
2. #5 selective AMP (module + tests + verifier + wiring),
3. #6 cudnn benchmark (module + verifier + wiring),
4. #7 channels-last (module + wiring),
5. #8 superfast (module + tests + verifier + wiring),
6. notebook 05 sections (edited via a Python script, never a heredoc) + any doc touch-ups.

CLAUDE.md is updated on disk but never `git add`ed.

## Risks

- **HF module paths drift across variants** (`model.backbone` missing on some future
  variant): `_resolve_module` raises with the children listed; harness records in `notes`.
- **`reduce-overhead` on a submodule fails** (Deformable decoder MSDA): recorded per-cell,
  never aborts; fallback documented (`mode="default"` for the head, decided on T4 data).
- **cudnn autotune noise in profile_ops' 10-iter warmup:** first-shape autotune may not
  fully settle; run_matrix's 50-iter warmup is the headline source (as always — profiler
  attribution is not the headline number).
- **channels_last on non-conv parts is a no-op or slight overhead** — acceptable for a
  Tier-3 measure-anyway row; the config keeps #5's AMP scoping so the comparison vs
  `+amp-backbone` isolates the layout effect.

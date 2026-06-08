"""Per-op-type acceleration-delta harness for the DETR family.

Runs the per-op-type profiler (torch.profiler, leaf modules tagged with
record_function("optype::ClassName")) under each optimization config and
reports the device-time delta PER OP-TYPE vs the fp32 baseline:

  - which ops a technique actually speeds up (Conv2d under +amp),
  - which it removes (FrozenBatchNorm2d under +convbn -> "folded"),
  - device time it can't attribute to a tagged op-type -> a single
    `fused/other` row (this is how torch.compile / CUDA graphs will surface
    once they land; for the eager convbn/amp configs the residual is small).

Artifacts (gitignored, results/optim/):
  - detr_acceleration_op_deltas.csv  (one row per model x config x op_type)
  - detr_acceleration_op_leaderboard.md  (op-types ranked by speedup)

Pure helpers (aggregate_optypes / diff_ops / rank_leaderboard / write_op_csv)
are torch-free and unit-tested locally. torch + torch.profiler are imported
lazily inside the profiler path, which is Colab-verified.

Usage on Colab (after utils/*.py Export cells):
    python -m optim.detr_acceleration.profile_ops
    python -m optim.detr_acceleration.profile_ops detr_r50 deformable_detr_r50
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List, Tuple

OPTYPE_PREFIX = "optype::"
FUSED_LABEL = "fused/other"


def aggregate_optypes(
    records: List[Tuple[str, float]], total_device_ms: float
) -> Dict[str, float]:
    """Sum tagged leaf-region device times per op-type, plus a residual.

    `records` is [(label, inclusive_device_ms)] from the profiler. Only labels
    starting with "optype::" count; their class name is summed. The residual
    `fused/other` = total_device_ms - sum(tagged), floored at 0 (device time
    not under any tagged leaf region: top-level functional ops, or kernels a
    fusing backend merged away).
    """
    agg: Dict[str, float] = {}
    tagged = 0.0
    for label, ms in records:
        if not label.startswith(OPTYPE_PREFIX):
            continue
        op = label[len(OPTYPE_PREFIX):]
        agg[op] = agg.get(op, 0.0) + ms
        tagged += ms
    residual = total_device_ms - tagged
    agg[FUSED_LABEL] = residual if residual > 0 else 0.0
    return agg


OP_COLUMNS = [
    "model", "config", "op_type",
    "baseline_ms", "config_ms", "delta_ms", "speedup", "fused", "notes",
]


def diff_ops(
    model: str, config: str,
    baseline: Dict[str, float], config_agg: Dict[str, float],
) -> List[dict]:
    """Per-op-type delta rows for one config vs the baseline.

    speedup = baseline_ms / config_ms when both > 0; "folded" when the op
    existed at baseline but is gone under the config (config_ms == 0); ""
    otherwise. fused is True for the `fused/other` row.
    """
    op_types: List[str] = list(baseline.keys())
    for op in config_agg:
        if op not in baseline:
            op_types.append(op)

    rows: List[dict] = []
    for op in op_types:
        b = baseline.get(op, 0.0)
        c = config_agg.get(op, 0.0)
        if b > 0 and c > 0:
            speedup: object = round(b / c, 3)
        elif b > 0 and c == 0:
            speedup = "folded"
        else:
            speedup = ""
        rows.append({
            "model": model,
            "config": config,
            "op_type": op,
            "baseline_ms": round(b, 4),
            "config_ms": round(c, 4),
            "delta_ms": round(b - c, 4),
            "speedup": speedup,
            "fused": op == FUSED_LABEL,
            "notes": "",
        })
    return rows


def write_op_csv(rows: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=OP_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in OP_COLUMNS})


def rank_leaderboard(rows: List[dict]) -> str:
    """Markdown: per config, op-types ranked by speedup (numeric first, desc).

    The combine-with-friends synthesis - names the biggest per-op win of each
    technique and the ops it removed outright.
    """
    configs: List[str] = []
    for r in rows:
        if r["config"] not in configs:
            configs.append(r["config"])

    out: List[str] = [
        "# DETR Acceleration - Per-Op Speedup Leaderboard",
        "",
        "Per-op-type device-time deltas (torch.profiler self_device_time, "
        "baseline vs config). speedup = baseline_ms / config_ms; `folded` = op "
        "removed by the technique; `fused/other` = device time the profiler could "
        "not attribute to a tagged op-type (top-level functional ops, or kernels a "
        "fusing backend merged away).",
        "",
    ]

    def _key(r: dict) -> float:
        s = r["speedup"]
        return s if isinstance(s, (int, float)) else -1.0

    for config in configs:
        out.append(f"## {config}")
        crows = sorted(
            (r for r in rows if r["config"] == config), key=_key, reverse=True
        )
        for r in crows:
            s = r["speedup"]
            sp_txt = f"{s:.3f}x" if isinstance(s, (int, float)) else (s or "n/a")
            d = r["delta_ms"]
            delta_txt = f"{d:.2f}" if isinstance(d, (int, float)) else "n/a"
            out.append(
                f"- {r['model']} / {r['op_type']}: {sp_txt} "
                f"(saved {delta_txt} ms)"
            )
        out.append("")

    return "\n".join(out)


RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "optim"
PROFILED_CONFIGS = ["+convbn", "+amp", "+convbn+amp"]
PROFILE_WARMUP = 10
PROFILE_ITERS = 30


def _device_ms(evt, *, self_time: bool) -> float:
    """Device (CUDA) time in ms from a profiler event-average object.

    PyTorch >=2.4 renamed self_cuda_time_total -> self_device_time_total (and
    cuda_time_total -> device_time_total) with no back-compat alias. Try the
    new name first, fall back to the old. Values are microseconds.
    """
    names = (("self_device_time_total", "self_cuda_time_total") if self_time
             else ("device_time_total", "cuda_time_total"))
    for attr in names:
        v = getattr(evt, attr, None)
        if v is not None:
            return float(v) / 1000.0
    return 0.0


def _tag_leaves(model) -> list:
    """Bracket every leaf module's forward in a record_function("optype::Cls").

    Leaf modules don't nest, so their regions don't overlap and their inclusive
    device time partitions cleanly by op-type. Returns hook handles to remove.
    """
    import torch

    handles = []
    for _name, module in model.named_modules():
        if len(list(module.children())) > 0:
            continue  # leaf modules only
        cls = type(module).__name__
        ctx: dict = {}

        def _pre(_mod, _inp, _cls=cls, _ctx=ctx):
            rf = torch.profiler.record_function(f"{OPTYPE_PREFIX}{_cls}")
            rf.__enter__()
            _ctx["rf"] = rf

        def _post(_mod, _inp, _out, _ctx=ctx):
            rf = _ctx.pop("rf", None)
            if rf is not None:
                rf.__exit__(None, None, None)

        handles.append(module.register_forward_pre_hook(_pre))
        handles.append(module.register_forward_hook(_post))
    return handles


def profile_optypes(model, x) -> Tuple[List[Tuple[str, float]], float]:
    """Profile `model(x)` and return ([(optype-label, inclusive_ms)], total_ms).

    Per-inference (divides by PROFILE_ITERS). Tags the *inner* model when given
    an AutocastWrapper (its .model attribute) so the leaf hooks fire on the real
    modules, not the wrapper. total_ms is the sum of self device time over all
    events (the kernel total); inclusive per-region times feed aggregate_optypes.
    """
    import torch
    from torch.profiler import ProfilerActivity, profile
    from optim.detr_acceleration.amp_fp16 import AutocastWrapper

    inner = model.model if isinstance(model, AutocastWrapper) else model
    handles = _tag_leaves(inner)
    try:
        with torch.inference_mode():
            for _ in range(PROFILE_WARMUP):
                model(x)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(PROFILE_ITERS):
                    model(x)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
    finally:
        for h in handles:
            h.remove()

    evts = prof.key_averages()
    records = [
        (e.key, _device_ms(e, self_time=False) / PROFILE_ITERS)
        for e in evts if e.key.startswith(OPTYPE_PREFIX)
    ]
    total = sum(_device_ms(e, self_time=True) for e in evts) / PROFILE_ITERS
    return records, total


def _get_input(size: int = 640):
    """Fixed 640x640 input — the Part 1 / report protocol, matching run_matrix.

    Resizes the team's DETR-preprocessed fixed image (shortest side 800, i.e.
    ~800x1067) to size x size so the per-op profile is measured on the SAME
    input as the latency matrix (run_matrix._get_input). Latency is
    content-independent; the square resize reproduces the report's baseline.
    """
    import torch
    import torch.nn.functional as F

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        from utils.coco_loader import get_fixed_image

        x = get_fixed_image().to(dev)
        if tuple(x.shape[-2:]) != (size, size):
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        return x, f"get_fixed_image resized to {size}x{size} (report protocol)"
    except Exception as e:  # noqa: BLE001
        print(f"[input] get_fixed_image unavailable ({e!r}); random {size}x{size}")
        return torch.randn(1, 3, size, size, device=dev), f"random {size}x{size}"


def run(models: List[str]) -> List[dict]:
    from optim.detr_acceleration.op_configs import build_config_model

    x, src = _get_input()
    print(f"[input] {src}  shape={tuple(x.shape)}")

    rows: List[dict] = []
    for model_name in models:
        print(f"\n===== {model_name} =====")
        try:
            base_model = build_config_model(model_name, "baseline", x)[0]
            base_records, base_total = profile_optypes(base_model, x)
            base_agg = aggregate_optypes(base_records, base_total)
            print("  baseline ops: " + ", ".join(
                f"{k}={v:.2f}ms" for k, v in sorted(
                    base_agg.items(), key=lambda kv: -kv[1])[:5]))
        except Exception as e:  # noqa: BLE001 - no baseline -> skip this model
            import traceback
            traceback.print_exc()
            rows.append({
                "model": model_name, "config": "baseline", "op_type": FUSED_LABEL,
                "baseline_ms": "", "config_ms": "", "delta_ms": "", "speedup": "",
                "fused": True, "notes": f"FAILED baseline: {type(e).__name__}: {e}",
            })
            continue

        for config in PROFILED_CONFIGS:
            try:
                cfg_model = build_config_model(model_name, config, x)[0]
                cfg_records, cfg_total = profile_optypes(cfg_model, x)
                cfg_agg = aggregate_optypes(cfg_records, cfg_total)
                rows.extend(diff_ops(model_name, config, base_agg, cfg_agg))
                print(f"  {config:14s} ok ({len(cfg_agg)} op-types)")
            except Exception as e:  # noqa: BLE001 - record failure, continue
                import traceback
                traceback.print_exc()
                rows.append({
                    "model": model_name, "config": config, "op_type": FUSED_LABEL,
                    "baseline_ms": "", "config_ms": "", "delta_ms": "", "speedup": "",
                    "fused": True, "notes": f"FAILED: {type(e).__name__}: {e}",
                })
                print(f"  {config:14s} FAILED: {type(e).__name__}")
    return rows


def main(argv: List[str]) -> int:
    import torch

    if not torch.cuda.is_available():
        print("WARNING: no CUDA - device times are 0 / not comparable to Part 1.")
    from optim.detr_acceleration.op_configs import DEFAULT_MODELS

    models = argv[1:] or DEFAULT_MODELS
    rows = run(models)

    csv_path = RESULTS_DIR / "detr_acceleration_op_deltas.csv"
    md_path = RESULTS_DIR / "detr_acceleration_op_leaderboard.md"
    write_op_csv(rows, csv_path)
    md_path.write_text(rank_leaderboard(rows), encoding="utf-8")
    print(f"\nwrote {csv_path}\nwrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

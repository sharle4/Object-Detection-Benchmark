# ProjectDSAI2026_2

The RT-DETR family code and run instructions are in:

```bash
utils/rt-detr/README.md
```

Quick smoke test from the repository root:

```bash
python -m utils.rt-detr.benchmark --dry-run --models smoke --bench-iters 1 --warmup-iters 1 --skip-profiler --skip-map --skip-viz --no-zip --output-dir ./output/rt-detr_smoke
```

Backward-compatible benchmark wrappers remain under `benchmark/`.

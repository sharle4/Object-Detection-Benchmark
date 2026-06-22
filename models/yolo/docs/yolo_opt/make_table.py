"""
make_table.py — aggregate everything into a single recap.

Produces results/recap.md containing:
  Table 1 — per-op latency share for each cfg (from profile_ops outputs)
  Table 2 — mAP vs latency vs FPS for each (cfg, precision) (from benchmark.json)
  Table 3 — INT8 speed-up & accuracy delta vs FP32 baseline

Each table is also dumped as CSV under results/ so it can be reopened in Excel.
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import pandas as pd
from tabulate import tabulate

from models import MODEL_ZOO


def table_ops(profile_dir: Path) -> pd.DataFrame:
    """One row per cfg, one column per op bucket — values are % of CUDA time."""
    rows = []
    for cfg in MODEL_ZOO:
        f = profile_dir / f"{cfg}_ops.csv"
        if not f.exists(): continue
        df = pd.read_csv(f)
        total = df["cuda_us_per_iter"].sum()
        row = {"cfg": cfg, "total ms/iter": round(total/1000, 3)}
        for _, r in df.iterrows():
            row[r["op_bucket"]] = round(100 * r["cuda_us_per_iter"] / total, 1)
        rows.append(row)
    return pd.DataFrame(rows).fillna(0.0)


def table_bench(bench_json: Path) -> pd.DataFrame:
    data = json.loads(bench_json.read_text())
    rows = []
    for cfg, by_prec in data.items():
        for prec, r in by_prec.items():
            if "error" in r: continue
            rows.append({
                "cfg":        cfg,
                "precision":  prec,
                "median ms":  round(r["latency"]["ms_median"], 2),
                "p95 ms":     round(r["latency"]["ms_p95"], 2),
                "FPS":        round(r["latency"]["fps"], 1),
                "mAP50-95":   round(r["mAP50_95"], 4) if r["mAP50_95"] == r["mAP50_95"] else "—",
            })
    return pd.DataFrame(rows)


def table_speedup(bench: pd.DataFrame) -> pd.DataFrame:
    """For each cfg: speedup and mAP drop of int8r vs fp32."""
    rows = []
    for cfg in bench["cfg"].unique():
        sub = bench[bench["cfg"] == cfg].set_index("precision")
        if "fp32" not in sub.index: continue
        fp32 = sub.loc["fp32"]
        for p in ("fp16", "int8t", "int8r"):
            if p not in sub.index: continue
            r = sub.loc[p]
            speedup = fp32["median ms"] / r["median ms"]
            try:
                dmap = float(r["mAP50-95"]) - float(fp32["mAP50-95"])
                dmap = f"{dmap:+.4f}"
            except (TypeError, ValueError):
                dmap = "—"
            rows.append({
                "cfg": cfg, "precision": p,
                "speed-up vs fp32": f"{speedup:.2f}×",
                "ΔmAP vs fp32":     dmap,
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile-dir", default="results/profile")
    ap.add_argument("--bench-json",  default="results/benchmark.json")
    ap.add_argument("--out",         default="results/recap.md")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sections = []

    ops = table_ops(Path(args.profile_dir))
    if not ops.empty:
        ops.to_csv(out_path.with_name("recap_ops.csv"), index=False)
        sections.append("## Table 1 — per-op CUDA time share (%)\n\n" +
                        tabulate(ops, headers="keys", tablefmt="github", showindex=False))

    if Path(args.bench_json).exists():
        bench = table_bench(Path(args.bench_json))
        bench.to_csv(out_path.with_name("recap_bench.csv"), index=False)
        sections.append("## Table 2 — latency × accuracy\n\n" +
                        tabulate(bench, headers="keys", tablefmt="github", showindex=False))
        sp = table_speedup(bench)
        if not sp.empty:
            sp.to_csv(out_path.with_name("recap_speedup.csv"), index=False)
            sections.append("## Table 3 — INT8 / FP16 vs FP32 baseline\n\n" +
                            tabulate(sp, headers="keys", tablefmt="github", showindex=False))

    out_path.write_text("\n\n".join(sections) + "\n")
    print(f"-> {out_path}")
    for s in sections:
        print("\n" + s)

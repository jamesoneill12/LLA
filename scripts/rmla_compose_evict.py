#!/usr/bin/env python3
"""Long-context KV-memory COMPOSITION figure (R7 composition): rMLA (byte axis) × token eviction
(StreamingLLM/H2O, token axis). The two axes are orthogonal, so the cache cost multiplies:

    KV(L) = min(L, sink+window) · (teacher_bytes_per_token / rMLA_reduction)

This script derives the four curves — teacher / rMLA / evict / rMLA×evict — from the ALREADY
MEASURED teacher bytes/token in `bench_rmla.json` (no GPU, no model). The teacher curve is linear
(constant bytes/token), so we extrapolate past the measured 32k to the long-context regime where
eviction earns its keep. Output: a markdown table + JSON (+ optional S3), the data for Fig. R7.

The story the numbers tell:
  • teacher & rMLA grow O(L) (rMLA with 1/R the slope);
  • evict & rMLA×evict PLATEAU at a constant (budget tokens) once L>budget;
  • rMLA×evict is the lowest everywhere past the window — bounded AND R× below eviction alone.
Quality (does the kept set suffice?) is measured separately by the eviction eval; this figure is
the exact memory/capacity claim.

Usage:
  python -m scripts.rmla_compose_evict \
    --bench runs/bench_rmla.json \
    --sink 4 --window 1020 \
    --out runs/rmla_compose_evict.md
"""
import argparse
import json
import subprocess

from src.rmla.token_evict import StreamingKVEvictor, compose_kv_bytes


def load_bench(path):
    return json.load(open(path))


def human(nbytes):
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(nbytes) < 1024 or unit == "TiB":
            return f"{nbytes:.1f} {unit}"
        nbytes /= 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--sink", type=int, default=4)
    ap.add_argument("--window", type=int, default=1020, help="recent window (budget = sink+window)")
    ap.add_argument("--reductions", type=float, nargs="*", default=[4.0, 21.33],
                    help="rMLA reductions to show (default: 4x lossless point + 21x extreme)")
    ap.add_argument("--lengths", type=int, nargs="*",
                    default=[1024, 4096, 16384, 32768, 131072, 1048576],
                    help="context lengths (extrapolated past the measured teacher range)")
    ap.add_argument("--out", default="runs/rmla_compose_evict.md")
    ap.add_argument("--s3", default=None)
    args = ap.parse_args()

    bench = load_bench(args.bench)
    bpt = bench["teacher"][0]["kv_bytes_per_token"]      # constant (measured); 768 KiB/tok for Ouro
    for r in bench["teacher"]:
        assert abs(r["kv_bytes_per_token"] - bpt) < 1, "teacher bytes/token not constant?"
    ev = StreamingKVEvictor(sink=args.sink, window=args.window)
    budget = ev.budget

    rows = []
    for L in args.lengths:
        row = {"ctx_len": L,
               "teacher": compose_kv_bytes(bpt, L),
               "evict": compose_kv_bytes(bpt, L, evictor=ev),
               "rmla": {}, "rmla_evict": {}}
        for R in args.reductions:
            row["rmla"][R] = compose_kv_bytes(bpt, L, rmla_reduction=R)
            row["rmla_evict"][R] = compose_kv_bytes(bpt, L, rmla_reduction=R, evictor=ev)
        rows.append(row)

    Rs = args.reductions
    lines = [
        "# Long-context KV memory — rMLA × token eviction (composition, R7)",
        "",
        f"Teacher KV = **{human(bpt)}/token** (measured, `bench_rmla.json`). Eviction keeps "
        f"sink={args.sink} + window={args.window} = **{budget} tokens** (StreamingLLM/H2O). rMLA "
        f"reductions shown: {', '.join(f'{r:g}×' for r in Rs)}. Cache cost composes exactly: "
        "`min(L, sink+window) · bytes_per_token / R`.",
        "",
        "Total KV-cache size vs context length:",
        "",
        "| ctx L | teacher | evict | " + " | ".join(f"rMLA {r:g}×" for r in Rs)
        + " | " + " | ".join(f"rMLA {r:g}×+evict" for r in Rs) + " |",
        "|---|---|---|" + "---|" * (2 * len(Rs)),
    ]
    for row in rows:
        cells = [f"{row['ctx_len']:,}", human(row["teacher"]), human(row["evict"])]
        cells += [human(row["rmla"][r]) for r in Rs]
        cells += [human(row["rmla_evict"][r]) for r in Rs]
        lines.append("| " + " | ".join(cells) + " |")

    # headline: at the longest L, how much smaller is rMLA×evict than teacher / than each axis alone
    Lmax = rows[-1]; Rbest = min(Rs) if False else max(Rs)   # extreme reduction for the headline
    teacher_max, evict_max = Lmax["teacher"], Lmax["evict"]
    both_max = Lmax["rmla_evict"][Rbest]
    lines += [
        "",
        f"**At L={Lmax['ctx_len']:,}:** teacher needs {human(teacher_max)}; eviction alone caps it at "
        f"{human(evict_max)} (×{teacher_max/evict_max:.0f} vs teacher, but bounded only by tokens); "
        f"rMLA {Rbest:g}×+eviction caps it at **{human(both_max)}** — ×{teacher_max/both_max:.0f} vs "
        f"teacher and ×{evict_max/both_max:.1f} below eviction alone, the lowest plateau. rMLA shrinks "
        "the per-token cost; eviction bounds the token count; together the long-context cache is both "
        "**constant** (beyond the window) and **R× smaller** than eviction by itself.",
        "",
        "_These projections cover KV storage only. Measure answer quality with the eviction evaluation._",
    ]
    txt = "\n".join(lines) + "\n"

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w").write(txt)
    json_out = args.out.rsplit(".", 1)[0] + ".json"
    open(json_out, "w").write(json.dumps(
        {"bytes_per_token": bpt, "sink": args.sink, "window": args.window, "budget": budget,
         "reductions": Rs, "rows": rows}, indent=2))
    print(txt)
    print(f"[compose] wrote {args.out} + {json_out}")
    if args.s3:
        subprocess.run(["aws", "s3", "cp", args.out, args.s3])
        subprocess.run(["aws", "s3", "cp", json_out, args.s3.rsplit("/", 1)[0] + "/" + os.path.basename(json_out)])
        print(f"[compose] uploaded -> {args.s3}")


if __name__ == "__main__":
    main()

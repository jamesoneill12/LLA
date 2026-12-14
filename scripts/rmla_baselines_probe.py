"""Training-free baseline Pareto for rMLA (branch jon/rmla).

Reuses the KV capture from scripts/rmla_kv_probe.py and computes, on real prompt
tokens, the **reconstruction-error vs KV-cache-reduction** curve for every
*training-free* baseline, on its own compression axis:

  loop      : reuse-loop1, reuse-loopT, mean-loop, cross-loop SVD (sweep rank)
  precision : per-loop KV quantization (sweep bits)         [orthogonal]
  head      : GQA head-group mean (sweep g); MLA head-axis SVD (sweep d_c)
  layer     : CLA adjacent-layer mean (sweep stride s)

These are training-free LOWER BOUNDS per axis (the learned versions do better),
so they tell us which competitors are close and sharpen rMLA's rank choice
*before* any GPU training. cross-loop SVD here is rMLA's pre-training ceiling.

Same harmless one-shot-forward profile as rmla_kv_probe.py — run on the separate
box (or as a quick one-shot), not on the trace-gen GPUs under load.

Usage:
    uv run python scripts/rmla_baselines_probe.py \
        --n-prompts 16 --max-tokens 384 --device cuda:0 --mem-frac 0.2 \
        --out runs/baselines_probe.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.rmla_kv_probe import (  # noqa: E402
    KVRecorder, build_input_ids, fetch_prompts, log, subsample_keep,
)


# SVD/lstsq device — set from --svd-device in main(). These are the analysis
# bottleneck (per-head/per-loop SVDs over thousands of tokens); on CPU they thrash
# and leave the GPU idle, so we run them on the H200 (an N×2048 SVD is ms there).
_SVD_DEV = torch.device("cpu")


def relerr(recon: torch.Tensor, true: torch.Tensor) -> float:
    """Sum-over-loops relative L2 error, averaged implicitly by the ratio."""
    num = (recon - true).norm()
    den = true.norm().clamp_min(1e-12)
    return float(num / den)


def loop_baselines(stk: torch.Tensor) -> list[dict]:
    """stk: (T, N, head_dim) for one (layer, head). Loop-axis training-free methods."""
    stk = stk.to(_SVD_DEV)
    T, N, hd = stk.shape
    pts = []
    # reuse one loop / mean — fixed budget = 1 of T  -> reduction T
    for name, ref in [("reuse_loop1", stk[0]), ("reuse_loopT", stk[T - 1]),
                      ("mean_loop", stk.mean(0))]:
        recon = ref.unsqueeze(0).expand_as(stk)
        pts.append({"method": name, "axis": "loop", "reduction": float(T),
                    "relerr": relerr(recon, stk)})
    # cross-loop SVD: cache rank-r latent shared across loops -> reduction T*hd/r
    M = stk.permute(1, 0, 2).reshape(N, T * hd)
    mu = M.mean(0, keepdim=True)
    Mc = M - mu
    U, S, Vh = torch.linalg.svd(Mc, full_matrices=False)
    for r in [8, 16, 32, 64, 128, 192, 256]:
        if r >= T * hd:
            continue
        recon = (U[:, :r] * S[:r]) @ Vh[:r] + mu
        recon = recon.reshape(N, T, hd).permute(1, 0, 2)
        pts.append({"method": "crossloop_svd_notrain", "axis": "loop",
                    "reduction": float(T * hd) / r, "rank": r,
                    "relerr": relerr(recon, stk)})
    return pts


def quant_baseline(stk: torch.Tensor) -> list[dict]:
    """Per-loop absmax symmetric b-bit quantization. Precision axis."""
    stk = stk.to(_SVD_DEV)
    T, N, hd = stk.shape
    pts = []
    for bits in [8, 4, 3, 2]:
        qmax = 2 ** (bits - 1) - 1
        scale = stk.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-8) / qmax
        recon = (stk / scale).round().clamp(-qmax, qmax) * scale
        pts.append({"method": "kv_quant", "axis": "precision",
                    "reduction": 16.0 / bits, "bits": bits,
                    "relerr": relerr(recon, stk)})
    return pts


def head_baselines(stk_heads: torch.Tensor) -> list[dict]:
    """stk_heads: (T, N, H, head_dim) for one layer. Head-axis methods."""
    stk_heads = stk_heads.to(_SVD_DEV)
    T, N, H, hd = stk_heads.shape
    pts = []
    # GQA: group heads, replace each head by its group mean -> reduction H/g
    for g in [8, 4, 2, 1]:
        if H % g:
            continue
        grp = stk_heads.reshape(T, N, g, H // g, hd).mean(3, keepdim=True)
        recon = grp.expand(T, N, g, H // g, hd).reshape(T, N, H, hd)
        pts.append({"method": "gqa", "axis": "head", "reduction": float(H) / g,
                    "g": g, "relerr": relerr(recon, stk_heads)})
    # MLA head-axis: per loop, low-rank over (H*hd) -> cache d_c per loop
    flat = stk_heads.permute(0, 1, 2, 3).reshape(T, N, H * hd)
    for d_c in [128, 256, 512, 768]:
        if d_c >= H * hd:
            continue
        recon_loops = []
        for t in range(T):
            Mt = flat[t]
            mu = Mt.mean(0, keepdim=True)
            U, S, Vh = torch.linalg.svd(Mt - mu, full_matrices=False)
            recon_loops.append(((U[:, :d_c] * S[:d_c]) @ Vh[:d_c] + mu))
        recon = torch.stack(recon_loops).reshape(T, N, H, hd)
        pts.append({"method": "mla_head", "axis": "head",
                    "reduction": float(H * hd) / d_c, "d_c": d_c,
                    "relerr": relerr(recon, stk_heads)})
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B")
    ap.add_argument("--n-prompts", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--mem-frac", type=float, default=0.2)
    ap.add_argument("--k-pat", default=r"(k_proj|key_proj|Wk|w_k)$")
    ap.add_argument("--v-pat", default=r"(v_proj|value_proj|Wv|w_v)$")
    ap.add_argument("--prompts-file", default=None,
                    help="local {prompt,domain} JSONL (e.g. calib.jsonl)")
    ap.add_argument("--domain", default=None,
                    help="filter prompts-file to math|code|science|all (default all/balanced)")
    ap.add_argument("--max-analysis-tokens", type=int, default=4096,
                    help="cap tokens fed to the SVD analysis (bounds cost; 0=all)")
    ap.add_argument("--svd-device", default="cuda",
                    help="device for the per-head/per-loop SVDs (cuda recommended; cpu thrashes)")
    ap.add_argument("--out", default="runs/baselines_probe.json")
    args = ap.parse_args()

    global _SVD_DEV
    _SVD_DEV = torch.device(args.svd_device)

    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, dev.index or 0)

    from src.distillation.teacher import OuroTeacher
    log(f"[load] {args.model} on {dev} (mem_frac={args.mem_frac}) …")
    teacher = OuroTeacher(args.model, torch_dtype=torch.bfloat16, device_map=None)
    teacher.model.to(dev)
    sh = teacher.shape
    T, D = sh.num_recurrent_steps, sh.num_layers
    H = sh.num_key_value_heads or sh.num_attention_heads
    layers = teacher.layer_modules

    prompts = fetch_prompts(args.n_prompts, args.prompts_file, args.domain)
    log(f"[prompts] {len(prompts)} prompts (file={args.prompts_file or 'v5pool'} "
        f"domain={args.domain or 'all'})")
    input_ids, attn = build_input_ids(teacher.tokenizer, prompts, args.max_tokens, dev)
    rec = KVRecorder(layers, args.k_pat, args.v_pat)
    with torch.no_grad():
        teacher.model(input_ids, attention_mask=attn)
    rec.remove()
    k_grid, v_grid = rec.grid(rec.k_buf, T, D), rec.grid(rec.v_buf, T, D)
    hd = k_grid[0][0].shape[-1] // H
    B, S, _ = k_grid[0][0].shape
    cap = args.max_analysis_tokens or None
    keep = subsample_keep(attn, cap)
    n_analysis = int(keep.sum())
    log(f"[shape] T={T} D={D} H={H} head_dim={hd} real_tokens={int(attn.sum())} "
        f"analysis_tokens={n_analysis} (cap={cap})")

    def to_heads(grid):  # (T,D,N,H,hd) masked to real tokens
        out = []
        for d in range(D):
            stk = torch.stack([grid[t][d].reshape(B, S, H, hd) for t in range(T)], 0)
            out.append(stk.reshape(T, B * S, H, hd)[:, keep])
        return out

    K, V = to_heads(k_grid), to_heads(v_grid)

    def aggregate(tensor_layers, label):
        # per-layer/head loop+precision; per-layer head; layer-axis (CLA) across D
        agg: dict[tuple, dict] = {}
        cnt: dict[tuple, int] = {}

        def add(p):
            key = (p["method"], p.get("reduction"))
            a = agg.setdefault(key, {**p, "relerr": 0.0})
            a["relerr"] += p["relerr"]
            cnt[key] = cnt.get(key, 0) + 1

        for d in range(D):
            heads = tensor_layers[d]                      # (T,N,H,hd)
            for h in range(H):
                for p in loop_baselines(heads[:, :, h, :]):
                    add(p)
                for p in quant_baseline(heads[:, :, h, :]):
                    add(p)
            for p in head_baselines(heads):               # per layer (avgs heads)
                add(p)
        # CLA: share KV across s adjacent layers (mean) -> reduction s
        stackD = torch.stack(tensor_layers, 0)            # (D,T,N,H,hd)
        for s in [2, 3, 4]:
            if D % s:
                continue
            grp = stackD.reshape(D // s, s, T, *stackD.shape[2:]).mean(1, keepdim=True)
            recon = grp.expand(D // s, s, *stackD.shape[1:]).reshape(stackD.shape)
            agg[("cla", float(s))] = {"method": "cla", "axis": "layer",
                                      "reduction": float(s),
                                      "relerr": relerr(recon, stackD)}
            cnt[("cla", float(s))] = 1
        for key, a in agg.items():
            a["relerr"] /= cnt[key]
        pts = sorted(agg.values(), key=lambda p: (p["axis"], p["reduction"]))
        return pts

    result = {"model": args.model, "T": T, "D": D, "H": H, "head_dim": hd,
              "prompts_file": args.prompts_file, "domain": args.domain or "all",
              "n_prompts": len(prompts), "max_tokens": args.max_tokens,
              "real_tokens": int(attn.sum()), "analysis_tokens": n_analysis,
              "K": aggregate(K, "K"), "V": aggregate(V, "V")}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    for axisname in ["K", "V"]:
        log(f"\n=== {axisname}: training-free reduction × vs reconstruction relerr "
            f"(lower=better; same × = iso-cache) ===")
        for p in result[axisname]:
            extra = {k: v for k, v in p.items()
                     if k not in ("method", "axis", "reduction", "relerr")}
            log(f"  {p['axis']:9s} {p['method']:22s} "
                f"{p['reduction']:5.1f}x  relerr={p['relerr']:.3f}  {extra or ''}")
    log(f"\n[done] -> {args.out}")


if __name__ == "__main__":
    main()

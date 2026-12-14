#!/usr/bin/env python3
"""[superseded by scripts/rmla_serving_bench.py — kept for the July-2026 numbers] Decode steady-state capacity +
throughput: full reconstructed KV cache (teacher-equivalent, attention-only) vs the LLA latent store, at a fixed
long context, pushing batch to OOM. NOTE the teacher arm here is attention-only over random caches (no MLP /
embeddings / LM head); the latent arm now runs the real end-to-end decode step.

Serving decode is bound by the KV cache (memory + bandwidth). The teacher caches 2*T*hd scalars per
(token,head,layer); LLA caches only r_k+r_v (the latent, shared across loops) -> an EXACT
1/reduction smaller cache, so at fixed VRAM it fits ~reduction* more batch. We fabricate the cache
at (B, ctx) and time N decode steps for each path, sweeping B until OOM. Correctness of the latent
attention (chunked-K reconstruct + V-absorb == attention over fully reconstructed K/V) is asserted
first via RMLALatentDecoder.assert_matches_full.

Run: CUDA_VISIBLE_DEVICES=N uv run scripts/rmla_kv_capacity_bench.py --model ... --ckpt .../ckpt.pt
"""
import argparse, json, math, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--new", type=int, default=16, help="decode steps timed")
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--batches", type=int, nargs="*",
                    default=[1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512])
    ap.add_argument("--out", required=True)
    ap.add_argument("--s3", default=None)
    args = ap.parse_args()
    dev = "cuda"
    from src.distillation.teacher import OuroTeacher
    from src.rmla.swap import load_codecs_from_ckpt
    from src.rmla.latent_decode import RMLALatentDecoder
    print(f"[cap] loading {args.model} ...", flush=True)
    teacher = OuroTeacher(args.model, torch_dtype=torch.bfloat16, device_map=None)
    teacher.model.to(dev).eval()
    codecs, meta = load_codecs_from_ckpt(args.ckpt, dev)
    red = meta["summary"]["reduction_vs_teacher"]
    dec = RMLALatentDecoder(teacher, codecs, chunk=args.chunk)
    T, D, H, hd, rk, rv, L = dec.T, dec.D, dec.H, dec.hd, dec.rk, dec.rv, args.ctx
    err = dec.assert_matches_full(B=1, L=256, n=1)
    print(f"[cap] reduction={red:.2f}x  T={T} D={D} H={H} hd={hd} rk={rk} rv={rv} ctx={L} "
          f"| latent-attn correctness max-err={err:.4f}  (validated == full reconstruction)", flush=True)

    @torch.no_grad()
    def trial_full(B):
        # teacher-equivalent: T*D full K/V caches (B,H,L,hd)
        K = [torch.randn(B, H, L, hd, device=dev, dtype=torch.bfloat16) for _ in range(T * D)]
        V = [torch.randn(B, H, L, hd, device=dev, dtype=torch.bfloat16) for _ in range(T * D)]
        def step():
            acc = 0.0
            for i in range(T * D):
                q = torch.randn(B, H, 1, hd, device=dev, dtype=torch.bfloat16)
                o = torch.nn.functional.scaled_dot_product_attention(q, K[i], V[i])
                acc = acc + o.float().mean()
            return acc
        for _ in range(2): step()
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(args.new): step()
        torch.cuda.synchronize(); return time.time() - t0

    @torch.no_grad()
    def trial_latent(B):
        # REAL end-to-end decode steps over a fabricated latent store (2026-09 API: bench_alloc/bench_step)
        dec.bench_alloc(B, L, headroom=args.new + 2)
        for _ in range(2): dec.bench_step()
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(args.new): dec.bench_step()
        torch.cuda.synchronize(); return time.time() - t0

    def sweep(name, fn):
        best, rows = None, []
        for B in args.batches:
            dec.reset(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
            try:
                dt = fn(B)
            except torch.cuda.OutOfMemoryError:
                print(f"[cap] {name:>7} B={B:>4}: OOM", flush=True); torch.cuda.empty_cache(); break
            peak = torch.cuda.max_memory_allocated(dev) / 1e9
            tput = B * args.new / dt
            rows.append({"B": B, "tok_s": tput, "ms_per_step": 1000 * dt / args.new, "peak_gb": peak})
            print(f"[cap] {name:>7} B={B:>4}: {1000*dt/args.new:7.1f} ms/step  {tput:8.1f} tok/s  peak {peak:5.1f} GB", flush=True)
            best = (B, tput, peak)
        return best, rows

    full_best, full_rows = sweep("full", trial_full)
    latent_best, latent_rows = sweep("latent", trial_latent)
    res = {"model": args.model, "reduction": red, "ctx": L, "geom": {"T": T, "D": D, "H": H, "hd": hd, "rk": rk, "rv": rv},
           "latent_attn_max_err": err, "full": full_rows, "latent": latent_rows,
           "full_max_batch": full_best[0] if full_best else None,
           "latent_max_batch": latent_best[0] if latent_best else None}
    if full_best and latent_best:
        res["max_batch_gain"] = latent_best[0] / full_best[0]
        res["peak_tput_gain"] = latent_best[1] / full_best[1]
        print(f"[cap] MAX BATCH: full {full_best[0]} -> latent {latent_best[0]} "
              f"({latent_best[0]/full_best[0]:.1f}x)  |  PEAK tok/s: full {full_best[1]:.0f} -> "
              f"latent {latent_best[1]:.0f} ({latent_best[1]/full_best[1]:.1f}x)", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    if args.s3: subprocess.run(["aws", "s3", "cp", args.out, args.s3])
    print(f"[cap] wrote {args.out}", flush=True)


if __name__ == "__main__": main()

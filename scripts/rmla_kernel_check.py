"""Standalone compile + correctness + speed check for the fused LLA decode read (src/rmla/latent_kernel.py).
No model: random latents/codec tables; compares against a dense torch reference (reconstruct -> RoPE -> softmax).

    CUDA_VISIBLE_DEVICES=N uv run python scripts/rmla_kernel_check.py --B 32 --L 4096 --rk 96 --rv 160 --block 64
"""
from __future__ import annotations

import argparse
import math
import time

import torch


def reference(q, ck, cv, ukT, muk, cos, sin, pos, valid, L, scale):
    B, H, HD = q.shape
    K = torch.matmul(ck[:, :, :L].float(), ukT.float()) + muk[None, :, None, :].float()     # (B,H,L,HD)
    c = cos[pos[:, :L]].float()[:, None]; s = sin[pos[:, :L]].float()[:, None]
    half = HD // 2
    rot = torch.cat([-K[..., half:], K[..., :half]], -1)
    K = K * c + rot * s
    sc = torch.einsum("bhd,bhld->bhl", q.float(), K) * scale
    if valid is not None:
        sc = sc.masked_fill(~valid[:, None, :L], float("-inf"))
    m = sc.amax(-1)
    p = torch.exp(sc - m[..., None])
    l = p.sum(-1)
    acc = torch.einsum("bhl,bhlr->bhr", p, cv[:, :, :L].float())
    return m, l, acc


def merge(ms, ls, accs):
    M = ms.amax(-1)
    w = torch.exp(ms - M[..., None])
    return M, (ls * w).sum(-1), (accs * w[..., None]).sum(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=32)
    ap.add_argument("--H", type=int, default=16)
    ap.add_argument("--hd", type=int, default=128)
    ap.add_argument("--L", type=int, default=4096)
    ap.add_argument("--rk", type=int, default=96)
    ap.add_argument("--rv", type=int, default=160)
    ap.add_argument("--block", type=int, default=32)
    ap.add_argument("--pad", action="store_true")
    ap.add_argument("--warps", type=int, default=4)
    ap.add_argument("--stages", type=int, default=2)
    ap.add_argument("--programs", type=int, default=4096)
    ap.add_argument("--variant", type=int, default=1)
    ap.add_argument("--qm", type=int, default=16)
    args = ap.parse_args()
    from src.rmla.latent_kernel import lla_decode_read
    dev = "cuda"
    B, H, HD, L = args.B, args.H, args.hd, args.L
    cap = L + 8
    torch.manual_seed(0)
    q = torch.randn(B, H, HD, device=dev, dtype=torch.bfloat16)
    ck = (torch.randn(B, H, cap, args.rk, device=dev) * 0.5).to(torch.bfloat16)
    cv = torch.randn(B, H, cap, args.rv, device=dev).to(torch.bfloat16)
    ukT = (torch.randn(H, args.rk, HD, device=dev) * 0.1).to(torch.bfloat16)
    muk = (torch.randn(H, HD, device=dev) * 0.1).to(torch.bfloat16)
    inv = 1.0 / (1e6 ** (torch.arange(0, HD, 2, device=dev).float() / HD))
    f = torch.outer(torch.arange(cap, device=dev).float(), inv)
    emb = torch.cat([f, f], -1)
    cos, sin = emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)
    pos = torch.arange(cap, device=dev)[None].repeat(B, 1)
    valid = None
    if args.pad:
        valid = torch.ones(B, cap, dtype=torch.bool, device=dev)
        valid[1, :50] = False
        pos[1] = (pos[1] - 50).clamp_min(0)
    scale = HD ** -0.5
    ms, ls, accs = lla_decode_read(q, ck, cv, ukT, muk, cos, sin, pos, valid, L, scale, block_n=args.block, num_warps=args.warps, num_stages=args.stages, target_programs=args.programs, variant=args.variant, qm=args.qm)
    torch.cuda.synchronize()
    M, l, acc = merge(ms, ls, accs)
    Mr, lr, accr = reference(q, ck, cv, ukT, muk, cos, sin, pos, valid, L, scale)
    # compare normalized quantities (m differs by a constant offset convention only via l/acc rescale)
    out_k = acc / l[..., None]; out_r = accr / lr[..., None]
    lse_k = M + torch.log(l); lse_r = Mr + torch.log(lr)
    print(f"[kcheck] B={B} L={L} rk={args.rk} rv={args.rv} block={args.block} warps={args.warps} stages={args.stages} programs={args.programs} v={args.variant} pad={args.pad}: "
          f"|out-ref| max {(out_k-out_r).abs().max().item():.4e} (ref scale {out_r.abs().mean().item():.3f}) | "
          f"|lse-ref| max {(lse_k-lse_r).abs().max().item():.4e}", flush=True)

    def t(fn, n=20):
        fn(); torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize(); return 1000 * (time.perf_counter() - t0) / n
    ms_k = t(lambda: lla_decode_read(q, ck, cv, ukT, muk, cos, sin, pos, valid, L, scale, block_n=args.block, num_warps=args.warps, num_stages=args.stages, target_programs=args.programs, variant=args.variant, qm=args.qm))
    traffic = (ck[:, :, :L].numel() + cv[:, :, :L].numel()) * 2 / 2**30
    print(f"[kcheck] kernel read: {ms_k:.3f} ms  ({traffic:.2f} GiB latents -> {traffic/ms_k*1000:.0f} GiB/s effective)", flush=True)


if __name__ == "__main__":
    main()

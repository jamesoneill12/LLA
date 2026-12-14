#!/usr/bin/env python3
"""Fit the LLA-D (layer-level decoupled-RoPE) codec of the paper's serving table so it can be evaluated on
downstream tasks (the reviewer's "evaluate the exact Table-4 configuration" request).

Recipe mirrors train_rmla.py (teacher frozen; forward KL(teacher || swapped) + lambda_attn * relative
attention-output MSE; AdamW, linear warmup + cosine; held-out KL selection), with the swap replaced by the
decoupled attention of `src/rmla/decoupled_lla.py` (keys read in latent space, rotary branch, absorbed V).

    CUDA_VISIBLE_DEVICES=0 uv run scripts/rmla_llad_train.py --d-c 512 --d-r 64 --d-v 512 \
        --steps 1500 --batch 2 --accum 2 --out runs/llad_512_64_512
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

from scripts.rmla_kv_probe import build_input_ids, fetch_prompts  # noqa: E402
from scripts.train_rmla import kl_loss, kl_top1, stream_prompts  # noqa: E402
from src.distillation.teacher import OuroTeacher  # noqa: E402
from src.rmla.decoupled_lla import LLADCodec, LLADConfig, LLADSwap, load_llad_ckpt, save_llad_ckpt  # noqa: E402
from src.rmla.swap import _Recorder  # noqa: E402

ROOT = "runs"


def log(m):
    print(m, flush=True)


@torch.no_grad()
def capture_stacks_cpu(teacher, prompts, max_tokens, batch, max_total, dev):
    """Teacher pre-RoPE K/V per layer as CPU fp32 (N,H,T,hd) stacks over up to max_total real tokens."""
    sh = teacher.shape
    T, D = sh.num_recurrent_steps, sh.num_layers
    H = sh.num_key_value_heads or sh.num_attention_heads
    K = [[] for _ in range(D)]
    V = [[] for _ in range(D)]
    total = 0
    for i in range(0, len(prompts), batch):
        if total >= max_total:
            break
        ids, attn = build_input_ids(teacher.tokenizer, prompts[i:i + batch], max_tokens, dev)
        rec = _Recorder(teacher.layer_modules, r"(k_proj)$", r"(v_proj)$")
        try:
            teacher.model(ids, attention_mask=attn, use_cache=False)
        finally:
            rec.remove()
        kg, vg = rec.grid(rec.k_buf, T, D), rec.grid(rec.v_buf, T, D)
        B, S, proj = kg[0][0].shape
        hd = proj // H
        keep = attn.bool().reshape(-1)
        for d in range(D):
            ks = torch.stack([kg[t][d].reshape(B * S, H, hd)[keep] for t in range(T)], 2)   # (n,H,T,hd)
            vs = torch.stack([vg[t][d].reshape(B * S, H, hd)[keep] for t in range(T)], 2)
            K[d].append(ks.cpu()); V[d].append(vs.cpu())
        total += int(keep.sum())
        del rec, kg, vg
        log(f"[capture] +{int(keep.sum())} tokens (total {total})")
    K = [torch.cat(x, 0)[:max_total] for x in K]
    V = [torch.cat(x, 0)[:max_total] for x in V]
    return K, V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B")
    ap.add_argument("--d-c", type=int, default=512)
    ap.add_argument("--d-r", type=int, default=64)
    ap.add_argument("--d-v", type=int, default=512)
    ap.add_argument("--self-latents", action="store_true",
                    help="exposure-consistent objective: latents re-encoded from the swapped model's own K/V "
                         "(3 forwards/step); implies the streaming decoder's storage semantics")
    ap.add_argument("--warm-start", default=None, help="LLA-D ckpt (best.pt) to initialize the codecs from")
    ap.add_argument("--diag-true", action="store_true",
                    help="train under the SERVED semantics: own key/value true, all other positions via latents "
                         "(makes the single-pass streaming decoder exact)")
    ap.add_argument("--calib", default=f"{ROOT}/data/calib/calib.jsonl")
    ap.add_argument("--init-tokens", type=int, default=8192)
    ap.add_argument("--data", default=f"{ROOT}/data/finetune/finetune_prompts.jsonl")
    ap.add_argument("--eval-data", default=f"{ROOT}/data/eval/quality/heldout_kl_prompts.jsonl")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-min-frac", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--lambda-attn", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-n", type=int, default=32)
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--mem-frac", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--s3", default="")
    ap.add_argument("--resume", default="auto", choices=["auto", "never"])
    args = ap.parse_args()

    dev = torch.device("cuda")
    if args.mem_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, 0)
    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, "train.log"), "a")

    def L(m):
        log(m); logf.write(m + "\n"); logf.flush()

    def s3push(*names):
        if not args.s3:
            return
        for n in names:
            p = os.path.join(args.out, n)
            if os.path.exists(p):
                subprocess.run(["aws", "s3", "cp", p, f"{args.s3}/{n}"], capture_output=True)

    teacher = OuroTeacher(args.model, torch_dtype=torch.bfloat16, device_map=None)
    teacher.model.to(dev).eval()
    for p in teacher.model.parameters():
        p.requires_grad_(False)
    sh = teacher.shape
    T, D = sh.num_recurrent_steps, sh.num_layers
    H = sh.num_key_value_heads or sh.num_attention_heads
    hd = teacher.model.config.head_dim
    cfg = LLADConfig(T=T, H=H, head_dim=hd, d_c=args.d_c, d_r=args.d_r, d_v=args.d_v, diag_true=args.diag_true,
                     self_latents=args.self_latents)
    L(f"[llad] cfg {cfg} -> {cfg.units_per_token_per_layer} units/token/layer = {cfg.reduction_vs_teacher():.2f}x")

    # ── SVD init (cached) ────────────────────────────────────────────────────────────────────────────────
    init_path = os.path.join(args.out, "init.pt")
    codecs = [LLADCodec(cfg).to(dev) for _ in range(D)]
    if os.path.exists(init_path):
        sds = torch.load(init_path, map_location="cpu")
        for c, sd in zip(codecs, sds):
            c.load_state_dict(sd)
        L(f"[llad] loaded SVD init from {init_path}")
    else:
        prompts = fetch_prompts(10_000, args.calib, "all")
        t0 = time.time()
        K, V = capture_stacks_cpu(teacher, prompts, 512, 4, args.init_tokens, dev)
        diag = []
        for d in range(D):
            info = codecs[d].fit_svd(K[d].to(dev), V[d].to(dev), device=dev)
            diag.append(info)
            L(f"[llad] layer {d:02d} SVD: energy K {info['energy_k']:.3f} V {info['energy_v']:.3f} (N={info['n_tokens']})")
        del K, V
        torch.save([c.state_dict() for c in codecs], init_path)
        json.dump(diag, open(os.path.join(args.out, "init_diag.json"), "w"), indent=1)
        L(f"[llad] SVD init done in {time.time()-t0:.0f}s -> {init_path}")
    torch.cuda.empty_cache()
    if args.warm_start:
        ws = torch.load(args.warm_start, map_location="cpu")
        for c, sd in zip(codecs, ws["codecs"]):
            c.load_state_dict(sd)
        L(f"[llad] warm-started codecs from {args.warm_start} (kl {ws.get('kl')})")

    swap = LLADSwap(teacher, codecs, cfg)
    params = [p for c in codecs for p in c.parameters()]
    L(f"[llad] trainable params: {sum(p.numel() for p in params)/1e6:.1f}M")
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)

    def lr_factor(s):
        if s < args.warmup:
            return (s + 1) / max(1, args.warmup)
        prog = (s - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr_min_frac + (1 - args.lr_min_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)

    eval_prompts = fetch_prompts(args.eval_n, args.eval_data, "all")

    @torch.no_grad()
    def run_eval():
        kls, t1s = [], []
        for i in range(0, len(eval_prompts), args.batch):
            ids, attn = build_input_ids(teacher.tokenizer, eval_prompts[i:i + args.batch], args.max_tokens, dev)
            base, sw, keep, _, _ = swap.forward_pair(ids, attn)
            klm, _, t1 = kl_top1(base, sw, keep)
            kls.append(klm); t1s.append(t1)
        return sum(kls) / len(kls), sum(t1s) / len(t1s)

    start, best = 0, None
    ck_path = os.path.join(args.out, "ckpt.pt")
    if args.resume == "auto" and os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location="cpu")
        for c, sd in zip(codecs, ck["codecs"]):
            c.load_state_dict(sd)
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best = ck["step"], ck.get("best")
        L(f"[llad] resumed from step {start} (best KL {best})")

    def save(step, kl, name, extra=None):
        save_llad_ckpt(os.path.join(args.out, name), codecs, cfg,
                       {"step": step, "kl": kl, "best": best, "args": vars(args),
                        **({"opt": opt.state_dict(), "sched": sched.state_dict()} if name == "ckpt.pt" else {}),
                        **(extra or {})})

    if best is None:
        kl0, t10 = run_eval()
        best = kl0
        L(f"[llad] step 0 (SVD init) held-out KL={kl0:.4f} top1={t10:.3f}   (LLA 4x full-RoPE ref: 0.059)")
        save(0, kl0, "best.pt")
        json.dump({"step": 0, "kl": kl0, "top1": t10}, open(os.path.join(args.out, "eval.jsonl"), "a")); open(os.path.join(args.out, "eval.jsonl"), "a").write("\n")

    gen = stream_prompts(args.data)
    t_start = time.time()
    for step in range(start + 1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(args.accum):
            chunk = [next(gen) for _ in range(args.batch)]
            ids, attn = build_input_ids(teacher.tokenizer, chunk, args.max_tokens, dev)
            base, sw, keep, tatt, satt = swap.forward_pair(ids, attn, grad=True, record_attn=args.lambda_attn > 0)
            loss = kl_loss(base, sw, keep)
            if args.lambda_attn > 0:
                amse = 0.0
                for d in range(D):
                    for t in range(T):
                        to = tatt[(t, d)].reshape(-1, tatt[(t, d)].shape[-1])[keep].float()
                        ro = satt[(t, d)].reshape(-1, satt[(t, d)].shape[-1])[keep].float()
                        amse = amse + (ro - to).pow(2).sum(-1).mean() / to.pow(2).sum(-1).mean().clamp_min(1e-9)
                loss = loss + args.lambda_attn * amse / (T * D)
            (loss / args.accum).backward()
            tot += loss.item() / args.accum
            del base, sw, tatt, satt, loss
        torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        opt.step(); sched.step()
        if step % 10 == 0 or step == 1:
            tps = step * args.batch * args.accum * args.max_tokens / (time.time() - t_start)
            L(f"[llad] step {step}/{args.steps} loss={tot:.4f} lr={sched.get_last_lr()[0]:.2e} {tps:.0f} tok/s "
              f"peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB")
        if step % args.eval_every == 0 or step == args.steps:
            kl, t1 = run_eval()
            L(f"[llad] step {step} held-out KL={kl:.4f} top1={t1:.3f} (best {best:.4f})")
            with open(os.path.join(args.out, "eval.jsonl"), "a") as f:
                f.write(json.dumps({"step": step, "kl": kl, "top1": t1}) + "\n")
            if kl < best:
                best = kl
                save(step, kl, "best.pt")
            s3push("train.log", "eval.jsonl", "best.pt")
        if step % args.ckpt_every == 0 or step == args.steps:
            save(step, None, "ckpt.pt")
            s3push("ckpt.pt")
    kl, t1 = run_eval()
    summary = {"cfg": cfg.__dict__, "reduction": cfg.reduction_vs_teacher(), "steps": args.steps,
               "final_kl": kl, "final_top1": t1, "best_kl": best, "args": vars(args)}
    json.dump(summary, open(os.path.join(args.out, "train_summary.json"), "w"), indent=2)
    s3push("train_summary.json", "train.log", "eval.jsonl", "best.pt", "ckpt.pt")
    L(f"[llad] DONE final KL={kl:.4f} top1={t1:.3f} best={best:.4f}")
    L("LLAD_TRAIN_DONE")


if __name__ == "__main__":
    main()

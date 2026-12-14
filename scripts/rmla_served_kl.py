#!/usr/bin/env python3
"""Served-vs-oracle KL along a fixed continuation (teacher-forced), separating K/V-trajectory drift from sampling.

For N GSM8K questions, the continuation is the TEACHER's greedy solution (max --new tokens). Along that fixed
continuation we compare, per position, the next-token distribution of
  T  the teacher (reference),
  O  the oracle swap: latents encoded from the teacher's own K/V of the full sequence (the paper's protocol),
  S  the served/streaming latent-store decoder fed the same tokens one at a time: prompt latents from the oracle
     prefill, generated-token latents from the SWAPPED model's own K/V (what a real server stores).
Reported: KL(T||O), KL(T||S), KL(O||S) averaged over continuation positions, in position buckets (0-31 / 32-63 /
64-127) so compounding is visible, plus top-1 agreement. Full-RoPE LLA (--ckpt, decode passes 1/2) or LLA-D (--llad-ckpt).

    PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=3 uv run python scripts/rmla_served_kl.py --ckpt runs/rmla/ckpts/conv_rk96_rv160/ckpt.pt --n 16 --new 128 --out x.json
"""
from __future__ import annotations

import argparse
import json
import os

import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("HF_DATASETS_OFFLINE", "1")


def kl(p_logits, q_logits):
    lp = torch.log_softmax(p_logits.float(), -1); lq = torch.log_softmax(q_logits.float(), -1)
    return (lp.exp() * (lp - lq)).sum(-1)          # (n,)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B")
    ap.add_argument("--ckpt", default=None); ap.add_argument("--llad-ckpt", default=None)
    ap.add_argument("--decode-passes", type=int, default=2)
    ap.add_argument("--window", type=int, default=0, help="full-RoPE only: exact K/V for the most recent W tokens")
    ap.add_argument("--n", type=int, default=16); ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    dev = "cuda"
    from datasets import load_dataset
    from src.distillation.teacher import OuroTeacher
    teacher = OuroTeacher(args.model, torch_dtype=torch.bfloat16, device_map=None)
    teacher.model.to(dev).eval(); tok = teacher.tokenizer
    if args.llad_ckpt:
        from src.rmla.decoupled_lla import LLADLatentDecoder, LLADSwap, load_llad_ckpt
        codecs, meta = load_llad_ckpt(args.llad_ckpt, dev); cfg = codecs[0].cfg
        swap = LLADSwap(teacher, codecs, cfg)
        dec = LLADLatentDecoder(teacher, codecs, cfg, decode_passes=args.decode_passes)
        name = f"LLA-D {cfg.d_c}/{cfg.d_r}/{cfg.d_v} diag_true={cfg.diag_true} self_latents={cfg.self_latents}"
    else:
        from src.rmla.latent_decode import RMLALatentDecoder
        from src.rmla.swap import RMLASwap, load_codecs_from_ckpt
        codecs, meta = load_codecs_from_ckpt(args.ckpt, dev)
        from src.rmla.swap import load_lora_from_ckpt
        load_lora_from_ckpt(teacher.layer_modules, args.ckpt)
        swap = RMLASwap(teacher, codecs)
        dec = RMLALatentDecoder(teacher, codecs, prefill_passes=2, decode_passes=args.decode_passes, window=args.window)
        name = f"LLA {meta['summary']['reduction_vs_teacher']:.2f}x" + (f" +window{args.window}" if args.window else "")
    print(f"[served-kl] {name} decode_passes={args.decode_passes} n={args.n} new={args.new}", flush=True)
    ds = load_dataset("gsm8k", "main", split="test").select(range(args.n))
    buckets = [(0, 32), (32, 64), (64, args.new)]
    acc = {k: [] for k in ("TO", "TS", "OS")}; top = {k: [] for k in ("TO", "TS", "OS")}
    pos_all = {k: [] for k in ("TO", "TS", "OS")}
    with torch.no_grad():
        for i, ex in enumerate(ds):
            msgs = [{"role": "user", "content": ex["question"] + "\nLet's think step by step."}]
            ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(dev)
            if ids.dim() == 1: ids = ids.unsqueeze(0)
            S = ids.shape[1]
            cont = teacher.model.generate(ids, max_new_tokens=args.new, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)[:, S:]
            n = cont.shape[1]
            full = torch.cat([ids, cont], 1)
            T = teacher.model(full).logits[0, S - 1:S - 1 + n]                       # predicts cont[0..n-1]
            O = swap.logits(full)[0, S - 1:S - 1 + n]
            dec.reset(); dec.reserve(1, S + n + 1)
            lg, _ = dec.prefill(ids); rows = [lg[0, -1]]
            for k in range(n - 1):
                rows.append(dec.decode_step(cont[:, k:k + 1])[0, -1])
            Sv = torch.stack(rows, 0)
            for key, (a, b) in (("TO", (T, O)), ("TS", (T, Sv)), ("OS", (O, Sv))):
                d = kl(a, b); pos_all[key].append(d.cpu()); acc[key].append(d.mean().item())
                top[key].append((a.argmax(-1) == b.argmax(-1)).float().mean().item())
            print(f"[served-kl] ex{i} S={S} n={n} KL(T||O)={acc['TO'][-1]:.4f} KL(T||S)={acc['TS'][-1]:.4f} "
                  f"KL(O||S)={acc['OS'][-1]:.4f} top1 T/S={top['TS'][-1]:.3f}", flush=True)
    res = {"name": name, "decode_passes": args.decode_passes, "n": args.n, "new": args.new, "ckpt": args.ckpt or args.llad_ckpt,
           "window": args.window}
    for key in acc:
        cat = torch.cat([torch.nn.functional.pad(p, (0, args.new - p.numel()), value=float("nan")) for p in pos_all[key]], 0).view(len(acc[key]), args.new)
        res[key] = {"kl_mean": sum(acc[key]) / len(acc[key]), "top1": sum(top[key]) / len(top[key]),
                    "kl_by_bucket": {f"{a}-{b}": torch.nanmean(cat[:, a:b]).item() for a, b in buckets}}
    print("[served-kl] RESULT " + json.dumps(res), flush=True)
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)
    dec.close() if hasattr(dec, "close") else None


if __name__ == "__main__":
    main()

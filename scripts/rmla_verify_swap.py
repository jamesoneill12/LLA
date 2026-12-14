"""STEP 2 forward-swap verification (branch jon/rmla).

`rmla_init.py` proved the codec reconstructs the teacher's per-loop K_t/V_t at the
crossloop_svd_notrain ceiling (reconstruction relerr). This script answers the other
half of the STEP-2 acceptance: when we actually **run the model using the codec's
reconstructed K/V**, how much do the *logits* (and per-loop attention outputs) move?
That isolates how much work the STEP-3 fine-tune must do, and exercises the exact
K/V-swap the fine-tune will train through.

Method (two passes per batch, no training):
  1. Capture pass — forward the teacher with hooks recording every (loop t, layer d)
     pre-RoPE K_t/V_t (the KVRecorder), and the baseline logits.
  2. For each layer, encode the captured per-loop K/V with the loaded codec and
     decode back (encode→decode_all) → reconstructed K̂_t/V̂_t.
  3. Swap pass — forward again, but a replacement hook on each k_proj/v_proj returns
     the reconstructed K̂_t/V̂_t (real-token positions overwritten; pads untouched).
  4. Compare swap-pass logits to baseline: KL(teacher‖rMLA-svdinit), top-1 agreement
     — against the STEP-0 bf16 cache-vs-forward noise floor. Optionally per-loop
     attention-output cosine (R9 / Fig. 5) if --attn-cos.

Usage:
  CUDA_VISIBLE_DEVICES=0 uv run scripts/rmla_verify_swap.py \
      --init runs/init/rk128_rv192 \
      --n-prompts 16 --max-tokens 512 \
      --out runs/verify_swap_rk128_rv192.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.rmla_kv_probe import (  # noqa: E402
    KVRecorder, build_input_ids, fetch_prompts, log,
)
from src.rmla.latent_kv import CrossLoopLatentKV, LatentKVConfig  # noqa: E402


def load_codecs(init_dir: str, dev) -> tuple[list[CrossLoopLatentKV], dict]:
    summary = json.load(open(os.path.join(init_dir, "init_summary.json")))
    g = summary["geometry"]
    c = summary["config"]
    cfg = LatentKVConfig(T=g["T"], H=g["H"], head_dim=g["head_dim"],
                         r_k=c["r_k"], r_v=c["r_v"],
                         decoder=c.get("decoder", "linear"),
                         decoder_hidden=c.get("decoder_hidden", 0))
    codecs = []
    for d in range(g["D"]):
        m = CrossLoopLatentKV(cfg)
        m.load_state_dict(torch.load(os.path.join(init_dir, f"layer_{d:02d}.pt"),
                                     map_location="cpu"))
        codecs.append(m.to(dev).eval())
    return codecs, summary


def kl_top1(ref_logits, cmp_logits, keep_rows):
    """KL(softmax ref || softmax cmp) + top-1 agreement over kept rows (fp32)."""
    ref = ref_logits.reshape(-1, ref_logits.shape[-1])[keep_rows].float()
    cmp = cmp_logits.reshape(-1, cmp_logits.shape[-1])[keep_rows].float()
    rl, cl = torch.log_softmax(ref, -1), torch.log_softmax(cmp, -1)
    kl = (rl.exp() * (rl - cl)).sum(-1)
    agree = (ref.argmax(-1) == cmp.argmax(-1)).float()
    return float(kl.mean()), float(kl.max()), float(agree.mean())


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B")
    ap.add_argument("--init", default="runs/init/rk128_rv192")
    ap.add_argument("--n-prompts", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--mem-frac", type=float, default=0.9)
    ap.add_argument("--k-pat", default=r"(k_proj|key_proj|Wk|w_k)$")
    ap.add_argument("--v-pat", default=r"(v_proj|value_proj|Wv|w_v)$")
    ap.add_argument("--prompts-file", default="runs/data/eval/quality/heldout_kl_prompts.jsonl")
    ap.add_argument("--domain", default="all")
    ap.add_argument("--identity", action="store_true",
                    help="machinery self-test: feed captured K/V back verbatim (no codec); "
                         "KL should collapse to the bf16 floor, proving the swap is sound")
    ap.add_argument("--out", default="runs/verify_swap.json")
    args = ap.parse_args()

    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, dev.index or 0)

    from src.distillation.teacher import OuroTeacher
    log(f"[load] {args.model} + codecs from {args.init}")
    teacher = OuroTeacher(args.model, torch_dtype=torch.bfloat16, device_map=None)
    teacher.model.to(dev)
    codecs, summary = load_codecs(args.init, dev)
    sh = teacher.shape
    T, D = sh.num_recurrent_steps, sh.num_layers
    H = sh.num_key_value_heads or sh.num_attention_heads
    layers = teacher.layer_modules

    prompts = fetch_prompts(args.n_prompts, args.prompts_file, args.domain)
    log(f"[prompts] {len(prompts)} held-out prompts (domain={args.domain})")

    agg = {"kl_mean": [], "kl_max": [], "top1": []}
    for i in range(0, len(prompts), args.batch):
        chunk = prompts[i : i + args.batch]
        input_ids, attn = build_input_ids(teacher.tokenizer, chunk, args.max_tokens, dev)
        B, S = input_ids.shape
        keep = attn.bool().reshape(-1)

        # ── pass 1: capture K_t/V_t + baseline logits ────────────────────────
        rec = KVRecorder(layers, args.k_pat, args.v_pat)
        try:
            base_logits = teacher.model(input_ids, attention_mask=attn).logits
        finally:
            rec.remove()
        k_grid, v_grid = rec.grid(rec.k_buf, T, D), rec.grid(rec.v_buf, T, D)
        proj = k_grid[0][0].shape[-1]
        hd = proj // H

        # ── reconstruct K̂_t/V̂_t per (t,d) into full (B,S,proj) tensors ───────
        khat = {(t, d): None for t in range(T) for d in range(D)}
        vhat = {(t, d): None for t in range(T) for d in range(D)}
        keep_cpu = keep.cpu()
        if args.identity:
            # self-test: return captured outputs verbatim (no reconstruction)
            for d in range(D):
                for t in range(T):
                    khat[(t, d)] = k_grid[t][d].reshape(B, S, proj).to(dev)
                    vhat[(t, d)] = v_grid[t][d].reshape(B, S, proj).to(dev)
        else:
          for d in range(D):
            kc = codecs[d]
            ks = torch.stack([k_grid[t][d].reshape(B * S, H, hd)[keep_cpu] for t in range(T)], 0)
            vs = torch.stack([v_grid[t][d].reshape(B * S, H, hd)[keep_cpu] for t in range(T)], 0)
            ks = ks.permute(1, 2, 0, 3).to(dev)   # (N,H,T,hd)
            vs = vs.permute(1, 2, 0, 3).to(dev)
            krec, vrec = kc.reconstruct(ks, vs)   # (N,H,T,hd)
            for t in range(T):
                kf = k_grid[t][d].reshape(B * S, proj).clone().to(dev)
                vf = v_grid[t][d].reshape(B * S, proj).clone().to(dev)
                kf[keep] = krec[:, :, t, :].reshape(-1, proj).to(kf.dtype)
                vf[keep] = vrec[:, :, t, :].reshape(-1, proj).to(vf.dtype)
                khat[(t, d)] = kf.reshape(B, S, proj)
                vhat[(t, d)] = vf.reshape(B, S, proj)

        # ── pass 2: swap hooks return reconstructed K̂/V̂ per (loop,layer) ─────
        handles, counters = [], {}

        def mk_hook(store, d, axis):
            counters[(axis, d)] = 0
            def hook(module, inp, out):
                t = counters[(axis, d)]
                counters[(axis, d)] = t + 1
                rep = store[(t, d)]
                return rep.to(out.dtype)
            return hook

        for d in range(D):
            km = KVRecorder._find_one(layers[d], args.k_pat)
            vm = KVRecorder._find_one(layers[d], args.v_pat)
            handles.append(km.register_forward_hook(mk_hook(khat, d, "k")))
            handles.append(vm.register_forward_hook(mk_hook(vhat, d, "v")))
        try:
            swap_logits = teacher.model(input_ids, attention_mask=attn).logits
        finally:
            for h in handles:
                h.remove()

        klm, klx, t1 = kl_top1(base_logits, swap_logits, keep)
        agg["kl_mean"].append(klm); agg["kl_max"].append(klx); agg["top1"].append(t1)
        log(f"[swap] batch {i//args.batch}: KL mean/max={klm:.3e}/{klx:.3e} top1={t1:.4f}")

    n = len(agg["kl_mean"])
    result = {
        "model": args.model, "init": args.init,
        "config": summary["config"], "geometry": summary["geometry"],
        "reduction_vs_teacher": summary["reduction_vs_teacher"],
        "recon_relerr_K_layermean": summary["recon_relerr_K_layermean"],
        "recon_relerr_V_layermean": summary["recon_relerr_V_layermean"],
        "n_prompts": len(prompts),
        "swap_kl_mean": sum(agg["kl_mean"]) / n,
        "swap_kl_max": max(agg["kl_max"]),
        "swap_top1_agree": sum(agg["top1"]) / n,
        "note": "compare swap_kl to STEP-0 bf16 cache-vs-forward floor (~1e-3 mean); "
                "the gap = what the STEP-3 fine-tune must close.",
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(result, open(args.out, "w"), indent=2)
    log(f"\n[done] SVD-init forward-swap: KL(teacher‖rMLA)={result['swap_kl_mean']:.3e} "
        f"top1={result['swap_top1_agree']:.4f} at {result['reduction_vs_teacher']:.2f}x KV")
    log(f"  -> {args.out}")


if __name__ == "__main__":
    main()

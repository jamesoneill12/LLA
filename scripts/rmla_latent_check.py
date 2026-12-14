"""Validate the latent-store decoder (src/rmla/latent_decode.py) against the full-K̂ cached decoder.

(1) Correctness: teacher-forced per-step logits along a fixed continuation must agree between
      RMLALatentDecoder (persistent state = latents only) and RMLACachedDecoder (full reconstructed cache):
        a) latent decode_passes=2  vs  cached two-pass decode_step      (identical semantics -> ~exact)
        b) latent decode_passes=1  vs  cached two-pass decode_step      (diagonal un-reconstructed -> tiny gap)
        c) latent decode_passes=1  vs  cached decode_step_fast          (identical semantics -> ~exact)
      and the prompt logits after prefill must agree (prefill_passes=2 == cached prefill).
(2) Memory: the latent store must be exactly reduction-times smaller than the teacher's KV cache.

    PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=N uv run scripts/rmla_latent_check.py \
        --ckpt runs/ckpts/conv_rk96_rv160/ckpt.pt --new 24
"""
from __future__ import annotations

import argparse
import json

import torch


def _agree(a, b):
    top1 = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
    pa, pb = torch.softmax(a.float(), -1), torch.softmax(b.float(), -1)
    kl = (pa * (pa.clamp_min(1e-9).log() - pb.clamp_min(1e-9).log())).sum(-1).mean().item()
    return top1, kl


def _cache_bytes(cache):
    return sum(t.numel() * t.element_size() for t in (cache.key_cache + cache.value_cache)
               if isinstance(t, torch.Tensor))


@torch.no_grad()
def _tf_cached(dec, prompt, cont, fast):
    B, S = prompt.shape
    logits, cache = dec.prefill(prompt)
    rows = [logits[:, -1, :]]
    run_mask = torch.ones(B, S, dtype=torch.long, device=prompt.device)
    for k in range(cont.shape[1] - 1):
        pos = torch.full((B, 1), S + k, dtype=torch.long, device=prompt.device)
        run_mask = torch.cat([run_mask, torch.ones(B, 1, dtype=torch.long, device=prompt.device)], 1)
        step = dec.decode_step_fast if fast else dec.decode_step
        lg, cache = step(cont[:, k:k + 1], cache, position_ids=pos, attention_mask=run_mask)
        rows.append(lg[:, -1, :])
    return torch.cat(rows, 0), logits, cache


@torch.no_grad()
def _tf_latent(dec, prompt, cont):
    logits, _ = dec.prefill(prompt)
    rows = [logits[:, -1, :]]
    for k in range(cont.shape[1] - 1):
        lg = dec.decode_step(cont[:, k:k + 1])
        rows.append(lg[:, -1, :])
    return torch.cat(rows, 0), logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B")
    ap.add_argument("--new", type=int, default=24)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--prefill-chunk", type=int, default=64, help="small on purpose: exercises chunked prefill")
    ap.add_argument("--prompt", default="Question: What is 17 times 24? Let's think step by step.")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    from src.distillation.teacher import OuroTeacher
    from src.rmla.cached_decode import RMLACachedDecoder
    from src.rmla.latent_decode import RMLALatentDecoder
    from src.rmla.swap import load_codecs_from_ckpt

    teacher = OuroTeacher(args.model, torch_dtype=torch.bfloat16, device_map=None)
    teacher.model.to(device).eval()
    codecs, meta = load_codecs_from_ckpt(args.ckpt, device)
    red = meta["summary"]["reduction_vs_teacher"]
    tok = teacher.tokenizer
    ids = tok.apply_chat_template([{"role": "user", "content": args.prompt}], tokenize=True,
                                  add_generation_prompt=True, return_tensors="pt").to(device)
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    T, D = teacher.shape.num_recurrent_steps, teacher.shape.num_layers
    print(f"[latent] reduction={red:.2f}x T={T} D={D} prompt_tokens={ids.shape[1]} chunk={args.chunk} "
          f"prefill_chunk={args.prefill_chunk}", flush=True)

    cached = RMLACachedDecoder(teacher, codecs)
    cont = cached.generate(ids, max_new_tokens=args.new)                 # fixed continuation (two-pass)
    print(f"[latent] continuation: {tok.decode(cont[0].tolist())[:120]!r}", flush=True)

    two_rows, two_prompt, cache = _tf_cached(cached, ids, cont, fast=False)
    full_bytes = _cache_bytes(cache)
    fast_rows, _, _ = _tf_cached(cached, ids, cont, fast=True)
    res = {"reduction": red, "prompt_tokens": ids.shape[1], "new": args.new}

    lat2 = RMLALatentDecoder(teacher, codecs, chunk=args.chunk, prefill_chunk=args.prefill_chunk,
                             prefill_passes=2, decode_passes=2)
    err = lat2.assert_matches_full(B=1, L=200, n=3)
    print(f"[latent] unit gate: latent read vs full reconstruction max-err {err:.2e}", flush=True)
    lat2_rows, lat2_prompt = _tf_latent(lat2, ids, cont)
    lat_bytes = lat2.latent_cache_bytes()
    Lctx = lat2._store_len()
    t1, kl = _agree(lat2_rows, two_rows)
    tp, kp = _agree(lat2_prompt[0], two_prompt[0])
    print(f"[latent] (a) latent 2-pass vs cached 2-pass : top-1 {t1:.3f}  KL {kl:.6f}   | prompt logits "
          f"top-1 {tp:.3f} KL {kp:.6f}", flush=True)
    res["a_latent2_vs_cached2"] = {"top1": t1, "kl": kl, "prompt_top1": tp, "prompt_kl": kp}
    lat2.close()

    lat1 = RMLALatentDecoder(teacher, codecs, chunk=args.chunk, prefill_chunk=args.prefill_chunk,
                             prefill_passes=2, decode_passes=1)
    lat1_rows, _ = _tf_latent(lat1, ids, cont)
    t1b, klb = _agree(lat1_rows, two_rows)
    t1c, klc = _agree(lat1_rows, fast_rows)
    print(f"[latent] (b) latent 1-pass vs cached 2-pass : top-1 {t1b:.3f}  KL {klb:.6f}", flush=True)
    print(f"[latent] (c) latent 1-pass vs cached fast   : top-1 {t1c:.3f}  KL {klc:.6f}", flush=True)
    res["b_latent1_vs_cached2"] = {"top1": t1b, "kl": klb}
    res["c_latent1_vs_cachedfast"] = {"top1": t1c, "kl": klc}
    lat1.close()

    teacher_bytes = Lctx * T * 2 * lat2.H * lat2.hd * D * 2   # bf16 teacher cache at the same ctx
    print(f"[latent] ctx={Lctx}: latent store {lat_bytes/1e6:.2f} MB | full-K̂ cache {full_bytes/1e6:.2f} MB "
          f"| teacher-equivalent {teacher_bytes/1e6:.2f} MB -> {teacher_bytes/max(lat_bytes,1):.2f}x smaller "
          f"(codec reduction {red:.2f}x)", flush=True)
    res.update({"ctx": Lctx, "latent_bytes": lat_bytes, "full_cache_bytes": full_bytes,
                "teacher_bytes": teacher_bytes, "unit_gate_err": err})
    # KL is the decisive metric: top-1 can flip on near-ties (more often for lossy high-rho codecs) even
    # when the distributions agree to <1e-3 nats.
    ok = (res["a_latent2_vs_cached2"]["top1"] >= 0.95 and res["a_latent2_vs_cached2"]["kl"] < 1e-3
          and t1c >= 0.95 and klc < 1e-3 and abs(teacher_bytes / lat_bytes - red) < 1e-6)
    res["pass"] = ok
    print(f"[latent] {'PASS' if ok else 'FAIL'}", flush=True)
    if args.out:
        json.dump(res, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()

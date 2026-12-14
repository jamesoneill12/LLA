"""STEP 5 — rMLA efficiency sweep (branch jon/rmla). Produces the Fig-2 data.

The headline rMLA win is KV-cache MEMORY: the teacher caches 2·T·H·head_dim scalars
per token per layer (every loop's K and V); rMLA caches one latent per axis, (r_k+r_v)·H
per token per layer — an EXACT reduction set by the rank budget (the per-codec
`reduction_vs_teacher`). This script:

  1. measures the TEACHER empirically across context lengths — prefill KV-cache bytes
     (from the live cache tensors), peak GPU memory, TTFT, and cached decode ms/tok /
     throughput (the cache path proven correct in STEP 0);
  2. derives the rMLA KV-cache-bytes curve at each rank (teacher_bytes / reduction —
     exact) and the context-length reachable at the teacher's iso-memory budget;
  3. optionally times the rMLA cached decoder (`--rmla-ckpt`) for a realized ms/tok
     (NOTE: the validated decoder runs two forwards/token for exact RoPE reuse, so its
     latency is an upper bound, not the deployment-kernel figure — the memory/bytes
     curve, which IS deployment-exact, is the headline).

    PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=0 uv run scripts/bench_rmla.py \
        --lengths 256 512 1024 2048 4096 8192 \
        --out runs/bench_rmla.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import torch

REDUCTIONS = {"rk128_rv192": 3.20, "rk96_rv160": 4.00, "rk64_rv128": 5.33,
              "rk32_rv64": 10.67, "rk16_rv32": 21.33}


def _load(model_name, dtype, T, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.distillation.ouro_generate_patch import apply_ouro_generation_patch
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, trust_remote_code=True, torch_dtype=dtype, total_ut_steps=T)
    apply_ouro_generation_patch(model)
    model.to(device).eval()
    return model, tok


@torch.no_grad()
def _prefill(model, ids):
    return model(input_ids=ids, use_cache=True, exit_at_step=None,
                 exit_threshold=None, use_weighted_exit=False)


def _cache_bytes(past):
    nbytes = slots = 0
    for kc, vc in zip(past.key_cache, past.value_cache):
        for t in (kc, vc):
            if t is not None:
                nbytes += t.numel() * t.element_size()
                slots += 1
    return nbytes, slots


@torch.no_grad()
def bench_teacher(model, device, lengths, vocab, n_decode):
    rows = []
    for L in lengths:
        try:
            torch.cuda.reset_peak_memory_stats(device)
            ids = torch.randint(0, vocab, (1, L), device=device)
            torch.cuda.synchronize(); t0 = time.time()
            out = _prefill(model, ids)
            torch.cuda.synchronize(); ttft = time.time() - t0
            past = out.past_key_values
            nbytes, slots = _cache_bytes(past)
            # cached decode timing
            nxt = out.logits[:, -1, :].argmax(-1, keepdim=True)
            torch.cuda.synchronize(); t1 = time.time()
            for _ in range(n_decode):
                o = model(input_ids=nxt, past_key_values=past, use_cache=True,
                          exit_at_step=None, exit_threshold=None, use_weighted_exit=False)
                past = o.past_key_values
                nxt = o.logits[:, -1, :].argmax(-1, keepdim=True)
            torch.cuda.synchronize(); dt = time.time() - t1
            peak = torch.cuda.max_memory_allocated(device)
            rows.append({"ctx_len": L, "kv_bytes": nbytes, "kv_bytes_per_token": nbytes / L,
                         "n_cache_slots": slots, "ttft_s": ttft,
                         "decode_ms_per_tok": 1000 * dt / n_decode,
                         "decode_tok_per_s": n_decode / dt, "peak_mem_bytes": peak})
            print(f"[bench-teacher] ctx={L:>6}: {nbytes/1e6:.1f}MB cache "
                  f"({nbytes/L/1024:.1f} KiB/tok), TTFT {ttft*1e3:.0f}ms, "
                  f"{1000*dt/n_decode:.1f} ms/tok, peak {peak/1e9:.1f}GB", flush=True)
            del past, out
            torch.cuda.empty_cache()
        except RuntimeError as e:  # OOM at long ctx
            print(f"[bench-teacher] ctx={L}: {type(e).__name__}: {str(e)[:80]} (stop)", flush=True)
            torch.cuda.empty_cache()
            break
    return rows


@torch.no_grad()
def bench_rmla_decode(rmla_ckpt, model_name, device, ctx_len, n_decode):
    """Realized rMLA cached-decode ms/tok at `ctx_len`, both decode paths:
    single-pass (deployment: one forward/token) and two-pass (faithful upper bound)."""
    from src.distillation.teacher import OuroTeacher
    from src.rmla.cached_decode import RMLACachedDecoder
    from src.rmla.swap import load_codecs_from_ckpt
    teacher = OuroTeacher(model_name, torch_dtype=torch.bfloat16, device_map=None)
    teacher.model.to(device).eval()
    codecs, meta = load_codecs_from_ckpt(rmla_ckpt, device)
    dec = RMLACachedDecoder(teacher, codecs)
    vocab = teacher.model.config.vocab_size

    def _time(step_fn):
        ids = torch.randint(0, vocab, (1, ctx_len), device=device)
        logits, cache = dec.prefill(ids)
        cur = logits[:, -1, :].argmax(-1, keepdim=True)
        for _ in range(2):  # warmup (alloc / first-step overhead)
            lg, cache = step_fn(cur, cache); cur = lg[:, -1, :].argmax(-1, keepdim=True)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(n_decode):
            lg, cache = step_fn(cur, cache); cur = lg[:, -1, :].argmax(-1, keepdim=True)
        torch.cuda.synchronize()
        return 1000 * (time.time() - t0) / n_decode

    fast_ms = _time(dec.decode_step_fast)
    twopass_ms = _time(dec.decode_step)
    return {"ctx_len": ctx_len, "reduction": meta["summary"]["reduction_vs_teacher"],
            "decode_ms_per_tok_singlepass": fast_ms,
            "decode_ms_per_tok_twopass": twopass_ms,
            "note": "single-pass = deployment decoder (one forward/token); "
                    "two-pass = faithful verification upper bound"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B")
    ap.add_argument("--total-ut-steps", type=int, default=4)
    ap.add_argument("--lengths", type=int, nargs="*",
                    default=[256, 512, 1024, 2048, 4096, 8192, 16384, 32768])
    ap.add_argument("--n-decode", type=int, default=32)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--rmla-ckpt", default=None, help="optional: time the rMLA decoder at one ctx")
    ap.add_argument("--rmla-ctx", type=int, default=1024)
    ap.add_argument("--out", default="runs/bench_rmla.json")
    ap.add_argument("--s3", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dt = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    model, tok = _load(args.model, dt, args.total_ut_steps, device)

    teacher_rows = bench_teacher(model, device, args.lengths, model.config.vocab_size, args.n_decode)

    # rMLA analytic KV-cache curve per rank: bytes = teacher_bytes / reduction (exact).
    rmla_curve = {}
    for name, red in REDUCTIONS.items():
        rmla_curve[name] = [{"ctx_len": r["ctx_len"], "reduction": red,
                             "kv_bytes": r["kv_bytes"] / red,
                             "kv_bytes_per_token": r["kv_bytes_per_token"] / red}
                            for r in teacher_rows]

    rmla_decode = None
    if args.rmla_ckpt:
        del model; torch.cuda.empty_cache()
        rmla_decode = bench_rmla_decode(args.rmla_ckpt, args.model, device,
                                        args.rmla_ctx, args.n_decode)
        print(f"[bench-rmla] ctx={args.rmla_ctx} reduction={rmla_decode['reduction']:.2f}x: "
              f"single-pass {rmla_decode['decode_ms_per_tok_singlepass']:.1f} ms/tok, "
              f"two-pass {rmla_decode['decode_ms_per_tok_twopass']:.1f} ms/tok", flush=True)

    result = {"model": args.model, "total_ut_steps": args.total_ut_steps, "dtype": args.dtype,
              "teacher": teacher_rows, "rmla_kv_curve": rmla_curve,
              "reductions": REDUCTIONS, "rmla_decode": rmla_decode,
              "note": "rMLA KV-cache bytes are EXACT (latent size = (r_k+r_v)*H/token/layer); "
                      "the teacher curve is measured. iso-memory max context scales by `reduction`."}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(f"[bench-rmla] wrote {args.out}", flush=True)
    if args.s3:
        try:
            subprocess.run(["aws", "s3", "cp", args.out, args.s3], check=True, capture_output=True)
            print(f"[bench-rmla] uploaded -> {args.s3}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[bench-rmla] s3 upload failed: {e}", flush=True)


if __name__ == "__main__":
    main()

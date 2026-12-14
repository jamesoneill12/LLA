#!/usr/bin/env python3
"""Long-context passkey retrieval under LLA KV-cache compression (branch jon/rmla).

The paper claims a large *memory* reduction at long context (36 MiB @ 1M ctx) but has no
long-context *accuracy*. This probes exactly that: hide a random pass key at a controlled
depth in a long filler context and measure exact-retrieval accuracy vs context length, for
the teacher (no swap) and for LLA codecs via the capacity/latent cached decoder.

Faithful GENERATION is irrelevant here (the answer is ~5 tokens), so cost is prefill-
dominated (one forward) + a trivial decode — tractable to 64k (teacher prefill ~34GB/27s
measured). The rMLA cached decoder's two-pass prefill also captures per-position K/V, which
is heavier; we run per-length and record OOM rather than crashing so the reachable ceiling
is reported, never silently truncated.

Usage:
  python scripts/rmla_passkey.py --model ByteDance/Ouro-1.4B \
      --ckpt runs/ckpts/conv_rk96_rv160/ckpt.pt \
      --lengths 2048 4096 8192 16384 32768 --depths 0.25 0.5 0.75 --keys 5 \
      --out runs/passkey_rk96.json
  (omit --ckpt for the teacher baseline.)
"""
from __future__ import annotations
import argparse, json, re, sys, os
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.distillation.teacher import OuroTeacher  # noqa: E402

FILLER = ("The grass is green. The sky is blue. The sun is bright today. "
          "We go to the park to play. The birds sing in the trees. ")
PREFIX = "There is an important piece of information hidden inside the text that follows. Find it and remember it.\n\n"
SUFFIX = "\n\nWhat is the pass key? The pass key is"


def build_prompt(tok, target_len, depth_frac, key):
    """Filler padded to ~target_len tokens with the pass-key needle at depth_frac."""
    needle = f"\n\nThe pass key is {key}. Remember it. {key} is the pass key.\n\n"
    pre_tok = tok(PREFIX, add_special_tokens=False)["input_ids"]
    suf_tok = tok(SUFFIX, add_special_tokens=False)["input_ids"]
    ndl_tok = tok(needle, add_special_tokens=False)["input_ids"]
    budget = target_len - len(pre_tok) - len(suf_tok) - len(ndl_tok)
    if budget < 32:
        return None
    fill_tok = tok(FILLER, add_special_tokens=False)["input_ids"]
    reps = budget // len(fill_tok) + 1
    body = (fill_tok * reps)[:budget]
    cut = int(len(body) * depth_frac)
    ids = pre_tok + body[:cut] + ndl_tok + body[cut:] + suf_tok
    return ids


def extract_key(text):
    m = re.search(r"-?\d+", text)
    return m.group(0) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B")
    ap.add_argument("--ckpt", default=None, help="LLA codec ckpt; omit for teacher baseline")
    ap.add_argument("--init", default=None, help="inference-only codec init dir (kv_quant)")
    ap.add_argument("--llad-ckpt", default=None, help="LLA-D codec (scripts/rmla_llad_train.py best.pt)")
    ap.add_argument("--llad-decode-passes", type=int, default=2, choices=[1, 2])
    ap.add_argument("--lengths", type=int, nargs="+", default=[2048, 4096, 8192, 16384, 32768])
    ap.add_argument("--depths", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    ap.add_argument("--keys", type=int, default=5, help="distinct pass keys per (len,depth)")
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--s3", default=None)
    args = ap.parse_args()

    dev = torch.device(args.device)
    print(f"[passkey] loading {args.model} ...", flush=True)
    teacher = OuroTeacher(args.model, torch_dtype=torch.bfloat16, device_map=None)
    teacher.model.to(dev).eval()
    # Ouro's UniversalTransformerCache is broken under transformers>=4.54 until patched;
    # RMLACachedDecoder patches internally, but the teacher-generate path needs it too.
    from src.distillation.ouro_generate_patch import apply_ouro_generation_patch
    apply_ouro_generation_patch(teacher.model)
    tok = teacher.tokenizer
    # deterministic pass keys (5-digit), varied by index (Math.random is unavailable/irrelevant)
    keys = [10000 + (i * 7919) % 89999 for i in range(args.keys)]

    dec = None
    mode = "teacher"
    if getattr(args, "llad_ckpt", None):
        from src.rmla.decoupled_lla import LLADLatentDecoder, load_llad_ckpt
        codecs, meta = load_llad_ckpt(args.llad_ckpt, dev)
        red = meta["summary"]["reduction_vs_teacher"]
        dec = LLADLatentDecoder(teacher, codecs, codecs[0].cfg, decode_passes=args.llad_decode_passes)
        mode = f"LLA-D {red:.2f}x"
    elif args.ckpt or args.init:
        from src.rmla.swap import load_codecs_from_ckpt, load_codecs_from_init
        from src.rmla.cached_decode import RMLACachedDecoder
        if args.init:
            codecs, summary = load_codecs_from_init(args.init, dev)
            red = summary.get("reduction_vs_teacher")
        else:
            codecs, meta = load_codecs_from_ckpt(args.ckpt, dev)
            from src.rmla.swap import load_lora_from_ckpt
            load_lora_from_ckpt(teacher.layer_modules, args.ckpt)
            red = meta["summary"]["reduction_vs_teacher"]
        dec = RMLACachedDecoder(teacher, codecs)
        mode = f"LLA {red:.2f}x"
    print(f"[passkey] mode={mode}", flush=True)

    @torch.no_grad()
    def gen(ids):
        x = torch.tensor([ids], device=dev)
        if dec is None:
            am = torch.ones_like(x)
            out = teacher.model.generate(x, attention_mask=am, max_new_tokens=args.max_new,
                                         do_sample=False,
                                         pad_token_id=tok.eos_token_id or tok.pad_token_id)
            return tok.decode(out[0, x.shape[1]:], skip_special_tokens=True)
        g = dec.generate(x, max_new_tokens=args.max_new, do_sample=False,
                         eos_token_id=tok.eos_token_id, tokenizer=tok)
        return tok.decode(g[0], skip_special_tokens=True)

    rows = []
    for L in args.lengths:
        n_ok = n_tot = 0
        oom = False
        for key in keys:
            for d in args.depths:
                ids = build_prompt(tok, L, d, key)
                if ids is None:
                    continue
                try:
                    txt = gen(ids)
                except torch.cuda.OutOfMemoryError as e:
                    print(f"[passkey] L={L}: OOM ({str(e)[:60]}) -> stop", flush=True)
                    oom = True
                    torch.cuda.empty_cache()
                    break
                n_tot += 1
                if extract_key(txt) == str(key):
                    n_ok += 1
            if oom:
                break
        acc = (n_ok / n_tot) if n_tot else None
        rows.append({"ctx_len": L, "acc": acc, "n": n_tot, "oom": oom})
        print(f"[passkey] L={L:>6}: acc={acc if acc is None else round(acc,3)} (n={n_tot})"
              f"{' OOM' if oom else ''}", flush=True)
        if oom:
            break

    result = {"model": args.model, "mode": mode, "ckpt": args.ckpt, "init": args.init,
              "keys": keys, "depths": args.depths, "rows": rows}
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[passkey] wrote {args.out}", flush=True)
    if args.s3:
        import subprocess
        try:
            subprocess.run(["aws", "s3", "cp", args.out, args.s3], check=True, capture_output=True)
            print(f"[passkey] uploaded -> {args.s3}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[passkey] s3 upload failed: {e}", flush=True)


if __name__ == "__main__":
    main()

"""STEP 4-fix — generate teacher CoT completions for the rMLA finetune prompts.

The conversion fine-tune (`scripts/train_rmla.py`) distilled the codec on PROMPT tokens
only (`finetune_prompts.jsonl` + `add_generation_prompt=True`), so the generation regime
— reasoning steps, the answer span, and the EOS/stop decision — was never in the KL loss.
The codec's small reconstruction error is therefore uncorrected exactly where the model
operates at generation time, which is why held-out KL is tiny yet gsm8k collapses.

This script produces the missing supervision: the frozen teacher (unmodified Ouro) greedily
generates a full solution to EOS for each prompt. We save the full token sequence
[chat-templated prompt + teacher completion] plus the prompt boundary, so the
completion-aware trainer can distill KL over the COMPLETION tokens (teacher-rollout /
sequence-level distillation). The teacher is never tuned — only the codec — so this cannot
degrade Ouro; it only teaches the codec to track Ouro through generation.

Shardable across GPUs:
    CUDA_VISIBLE_DEVICES=k uv run scripts/rmla_gen_completions.py --shard k --num-shards 8 \
        --out runs/data/finetune/completions
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.distillation.teacher import OuroTeacher  # noqa: E402
from src.distillation.ouro_generate_patch import apply_ouro_generation_patch  # noqa: E402


def log(m: str) -> None:
    print(f"[gen-completions] {m}", flush=True)


def read_prompts(path: str):
    rows = []
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            r = json.loads(ln)
            if isinstance(r.get("prompt"), str) and r["prompt"].strip():
                rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B")
    ap.add_argument("--prompts", default="runs/data/finetune/finetune_prompts.jsonl")
    ap.add_argument("--out", default="runs/data/finetune/completions")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=640)
    ap.add_argument("--max-prompt-tokens", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    teacher = OuroTeacher(args.model, torch_dtype=torch.bfloat16, device_map=None)
    teacher.model.to(dev).eval()
    apply_ouro_generation_patch(teacher.model)
    tok = teacher.tokenizer
    eos = tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos

    rows = read_prompts(args.prompts)
    mine = [r for i, r in enumerate(rows) if i % args.num_shards == args.shard]
    log(f"shard {args.shard}/{args.num_shards}: {len(mine)} of {len(rows)} prompts")

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, f"shard_{args.shard:02d}.jsonl")
    # idempotent resume: skip prompts already written
    done = 0
    if os.path.exists(out_path):
        with open(out_path) as f:
            done = sum(1 for _ in f)
        log(f"resume: {done} already written, skipping")
    mine = mine[done:]

    t0 = time.time()
    with open(out_path, "a") as out:
        for i in range(0, len(mine), args.batch):
            chunk = mine[i:i + args.batch]
            # left-pad so generation positions align across the batch
            tok.padding_side = "left"
            enc = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}],
                                           tokenize=True, add_generation_prompt=True)[:args.max_prompt_tokens]
                   for r in chunk]
            maxlen = max(len(e) for e in enc)
            ids = torch.full((len(enc), maxlen), pad, dtype=torch.long)
            attn = torch.zeros((len(enc), maxlen), dtype=torch.long)
            for j, e in enumerate(enc):
                ids[j, maxlen - len(e):] = torch.tensor(e)
                attn[j, maxlen - len(e):] = 1
            ids, attn = ids.to(dev), attn.to(dev)

            with torch.no_grad():
                gen = teacher.model.generate(
                    input_ids=ids, attention_mask=attn,
                    max_new_tokens=args.max_new_tokens, do_sample=False,
                    eos_token_id=eos, pad_token_id=pad, use_cache=True)
            new = gen[:, maxlen:]  # generated continuation only

            for j, r in enumerate(chunk):
                comp = new[j].tolist()
                if eos in comp:
                    comp = comp[:comp.index(eos) + 1]  # keep the EOS, drop trailing pad
                rec = {"prompt": r["prompt"], "domain": r.get("domain"),
                       "prompt_ids": enc[j], "completion_ids": comp}
                out.write(json.dumps(rec) + "\n")
            out.flush()
            n = done + i + len(chunk)
            if (i // args.batch) % 5 == 0:
                rate = (i + len(chunk)) / max(1e-6, time.time() - t0)
                log(f"{n}/{done + len(mine)}  ({rate:.1f} prompt/s)  "
                    f"last_completion_len={len(comp)}")

    log(f"shard {args.shard} done -> {out_path}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

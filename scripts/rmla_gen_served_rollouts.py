#!/usr/bin/env python3
"""Student rollouts through the SERVED latent-store decoder (batched, greedy) for served on-policy fine-tuning.
Writes {prompt, prompt_ids, completion_ids} records compatible with train_rmla.py --completion-data.
    CUDA_VISIBLE_DEVICES=4 uv run python scripts/rmla_gen_served_rollouts.py --ckpt <codec ckpt> --out x.jsonl --limit 1200
"""
from __future__ import annotations
import argparse, json, os, torch
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("HF_DATASETS_OFFLINE", "1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B"); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prompts", default="runs/data/finetune/finetune_prompts_noboxed.jsonl")
    ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--max-prompt-tokens", type=int, default=768); ap.add_argument("--window", type=int, default=0)
    a = ap.parse_args(); dev = "cuda"
    from src.distillation.teacher import OuroTeacher
    from src.rmla.swap import load_codecs_from_ckpt, load_lora_from_ckpt
    from src.rmla.latent_decode import RMLALatentDecoder
    teacher = OuroTeacher(a.model, torch_dtype=torch.bfloat16, device_map=None); teacher.model.to(dev).eval()
    tok = teacher.tokenizer
    codecs, _ = load_codecs_from_ckpt(a.ckpt, dev); load_lora_from_ckpt(teacher.layer_modules, a.ckpt)
    dec = RMLALatentDecoder(teacher, codecs, prefill_passes=2, decode_passes=1, window=a.window)
    recs = [json.loads(l) for l in open(a.prompts)][:a.limit]
    encs = []
    for r in recs:
        ids = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=True, add_generation_prompt=True)
        encs.append((r["prompt"], ids[-a.max_prompt_tokens:]))
    encs.sort(key=lambda x: len(x[1]))                       # length-bucketed batches -> less padding
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos = tok.eos_token_id; n = 0
    with open(a.out, "w") as f, torch.no_grad():
        for s in range(0, len(encs), a.batch):
            chunk = encs[s:s + a.batch]; L = max(len(e[1]) for e in chunk)
            ids = torch.full((len(chunk), L), pad, dtype=torch.long, device=dev)
            attn = torch.zeros((len(chunk), L), dtype=torch.long, device=dev)
            for b, (_, e) in enumerate(chunk):
                ids[b, L - len(e):] = torch.tensor(e, device=dev); attn[b, L - len(e):] = 1
            gen = dec.generate(ids, attention_mask=attn, max_new_tokens=a.max_new, do_sample=False, eos_token_id=eos)
            for b, (ptxt, e) in enumerate(chunk):
                comp = gen[b].tolist()
                if eos in comp:
                    comp = comp[:comp.index(eos) + 1]
                f.write(json.dumps({"prompt": ptxt, "prompt_ids": e, "completion_ids": comp}) + "\n"); n += 1
            print(f"[served-rollouts] {n}/{len(encs)}", flush=True)
    dec.close(); print("SERVED_ROLLOUTS_DONE", flush=True)


if __name__ == "__main__":
    main()

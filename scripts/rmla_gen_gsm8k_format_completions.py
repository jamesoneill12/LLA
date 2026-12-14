#!/usr/bin/env python3
"""Teacher completions on GSM8K *train* questions in the evaluation's raw 5-shot format (lm-eval `gsm8k`:
"Question: ...\nAnswer: ..." exemplars, no chat template). Output records {prompt_ids, completion_ids, prompt} for
scripts/train_rmla.py --completion-data. The test split is never read.
    CUDA_VISIBLE_DEVICES=7 uv run python scripts/rmla_gen_gsm8k_format_completions.py --n 1200 --out .../gsm8k_train_fewshot.jsonl
"""
from __future__ import annotations
import argparse, json, os, random, torch
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("HF_DATASETS_OFFLINE", "1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B"); ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--shots", type=int, default=5); ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); dev = "cuda"
    from datasets import load_dataset
    from src.distillation.teacher import OuroTeacher
    from src.distillation.ouro_generate_patch import apply_ouro_generation_patch
    teacher = OuroTeacher(a.model, torch_dtype=torch.bfloat16, device_map=None); teacher.model.to(dev).eval()
    apply_ouro_generation_patch(teacher.model); tok = teacher.tokenizer; tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    train = load_dataset("gsm8k", "main", split="train")
    rng = random.Random(a.seed); idx = list(range(len(train))); rng.shuffle(idx)
    targets = idx[:a.n]; pool = idx[a.n:]
    def fmt(q, ans=None):
        return f"Question: {q}\nAnswer:" + (f" {ans}\n\n" if ans is not None else "")
    n_done = 0
    with open(a.out, "w") as f, torch.no_grad():
        for s in range(0, len(targets), a.batch):
            batch = targets[s:s + a.batch]; prompts = []
            for i in batch:
                shots = rng.sample(pool, a.shots)
                prompts.append("".join(fmt(train[j]["question"], train[j]["answer"]) for j in shots) + fmt(train[i]["question"]))
            enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
            out = teacher.model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
            for b, i in enumerate(batch):
                p_ids = enc.input_ids[b][enc.attention_mask[b].bool()].tolist()
                c_ids = out[b, enc.input_ids.shape[1]:].tolist()
                text = tok.decode(c_ids, skip_special_tokens=True)
                cut = text.find("\n\nQuestion:")           # stop at the next exemplar the model may hallucinate
                if cut >= 0:
                    text = text[:cut]
                    c_ids = tok(text, add_special_tokens=False).input_ids
                if tok.eos_token_id is not None and tok.eos_token_id in c_ids:
                    c_ids = c_ids[:c_ids.index(tok.eos_token_id) + 1]
                f.write(json.dumps({"prompt": prompts[b], "prompt_ids": p_ids, "completion_ids": c_ids,
                                    "has_answer": "####" in text}) + "\n"); n_done += 1
            print(f"[gsm8k-fmt] {n_done}/{len(targets)}", flush=True)
    print("GSM8K_FMT_DONE", flush=True)


if __name__ == "__main__":
    main()

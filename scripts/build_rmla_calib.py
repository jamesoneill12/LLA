#!/usr/bin/env python3
"""Split a local JSONL prompt pool into disjoint LLA datasets.

Records contain a prompt and optionally a source identifying the prompt domain.
Outputs include calibration, fine-tuning, held-out quality, and length-bucket
files plus a manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys

TOKENIZER = "ByteDance/Ouro-1.4B"
MODEL_MAX = 65536  # Ouro-1.4B max_position_embeddings

# lm-eval task list (mirrors scripts/eval_teacher_lm_eval.py — the teacher ceiling).
# rMLA is scored on the IDENTICAL tasks so the comparison is apples-to-apples.
EVAL_TASKS = [
    "arc_easy", "arc_challenge", "hellaswag", "piqa", "winogrande",
    "openbookqa", "gsm8k", "mathqa", "mmlu",
]
# generative reasoning suites (run via the existing eval_pipeline generative path)
EVAL_GEN_TASKS = ["gsm8k_cot", "math", "humaneval", "mbpp"]


def log(m: str) -> None:
    print(m, flush=True)


def domain_of(source: str) -> str:
    s = (source or "").lower()
    if "code" in s:
        return "code"
    if "science" in s:
        return "science"
    return "math"  # gsm8k / math / numina / openmath / acereason / ...


def phash(prompt: str) -> str:
    return hashlib.sha1(prompt.strip().encode("utf-8", "ignore")).hexdigest()


def read_prompt_pool(path: str) -> list[dict]:
    """Read prompt records from a local JSONL file."""
    recs: list[dict] = []
    with open(path, encoding="utf-8") as source:
        for ln in source:
            ln = ln.strip()
            if not ln:
                continue
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            prompt = None
            for k in ("prompt", "problem", "question", "text", "input"):
                if isinstance(r.get(k), str) and r[k].strip():
                    prompt = r[k].strip()
                    break
            if prompt is None:
                continue
            recs.append({"prompt": prompt, "source": r.get("source", "unknown"),
                         "domain": domain_of(r.get("source", ""))})
    log(f"[pool] parsed {len(recs)} prompts")
    return recs


def balanced_sample(recs: list[dict], n: int, rng: random.Random,
                    exclude: set[str]) -> list[dict]:
    """Domain-balanced sample of n prompts, excluding any prompt hash in `exclude`.
    Records the picked hashes back into `exclude` so splits stay disjoint."""
    by_dom: dict[str, list[dict]] = {}
    for r in recs:
        if phash(r["prompt"]) in exclude:
            continue
        by_dom.setdefault(r["domain"], []).append(r)
    doms = sorted(by_dom)
    per = max(1, n // max(1, len(doms)))
    out: list[dict] = []
    for d in doms:
        pool = by_dom[d]
        rng.shuffle(pool)
        take = pool[: min(per, len(pool))]
        out.extend(take)
    rng.shuffle(out)
    out = out[:n]
    for r in out:
        exclude.add(phash(r["prompt"]))
    return out


def build_efficiency(recs: list[dict], tok, buckets: list[int], per_bucket: int,
                     rng: random.Random) -> list[dict]:
    """Tokenise & concatenate prompt text to hit EXACT token-length buckets.

    Long buckets exceed a single reasoning prompt, so we greedily concatenate
    distinct prompts (newline-joined) until we pass the target, then truncate to
    the exact token count. This yields natural-text sequences of controlled
    length for latency/throughput/KV-memory curves vs context length.
    """
    rng.shuffle(recs)
    cursor = 0
    out: list[dict] = []
    for B in buckets:
        if B > MODEL_MAX:
            log(f"[eff] skip bucket {B} > model max {MODEL_MAX}")
            continue
        made = 0
        while made < per_bucket and cursor < len(recs):
            ids: list[int] = []
            while len(ids) < B and cursor < len(recs):
                txt = recs[cursor]["prompt"]
                cursor += 1
                ids.extend(tok(txt, add_special_tokens=False).input_ids + [tok.eos_token_id or 0])
            if len(ids) < B:
                break  # ran out of pool text for this (large) bucket
            ids = ids[:B]
            out.append({"bucket": B, "n_tokens": len(ids), "input_ids": ids})
            made += 1
        log(f"[eff] bucket {B}: built {made}/{per_bucket} sequences "
            f"(cursor={cursor}/{len(recs)})")
    return out


def write_jsonl(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    log(f"[write] {path}  ({len(rows)} rows)")


def dom_counts(rows: list[dict]) -> dict:
    c: dict[str, int] = {}
    for r in rows:
        c[r.get("domain", "?")] = c.get(r.get("domain", "?"), 0) + 1
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, help="Path to local JSONL prompt pool")
    ap.add_argument("--out", default="runs/data")
    ap.add_argument("--s3", default="")
    ap.add_argument("--calib", type=int, default=256)
    ap.add_argument("--finetune", type=int, default=4000)
    ap.add_argument("--eval-quality", type=int, default=1000)
    ap.add_argument("--eff-per-bucket", type=int, default=32)
    ap.add_argument("--buckets", default="256,512,1024,2048,4096,8192,16384,32768")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    buckets = [int(x) for x in args.buckets.split(",") if x]

    recs = read_prompt_pool(args.pool)
    if not recs:
        log("[fatal] no prompts read from pool"); sys.exit(1)

    # disjoint splits by prompt hash (calib & finetune & eval never overlap)
    used: set[str] = set()
    calib = balanced_sample(recs, args.calib, rng, used)
    finetune = balanced_sample(recs, args.finetune, rng, used)
    eval_q = balanced_sample(recs, args.eval_quality, rng, used)

    log("[tok] loading tokenizer for length-bucketing (CPU) …")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER, trust_remote_code=True)

    # efficiency set drawn from the EVAL pool remainder (disjoint from train splits)
    eval_hashes = {phash(r["prompt"]) for r in eval_q}
    remainder = [r for r in recs if phash(r["prompt"]) not in used or phash(r["prompt"]) in eval_hashes]
    efficiency = build_efficiency([dict(r) for r in remainder], tok, buckets,
                                  args.eff_per_bucket, rng)

    write_jsonl(f"{args.out}/calib/calib.jsonl", calib)
    write_jsonl(f"{args.out}/finetune/finetune_prompts.jsonl", finetune)
    write_jsonl(f"{args.out}/eval/quality/heldout_kl_prompts.jsonl", eval_q)
    write_jsonl(f"{args.out}/eval/efficiency/length_buckets.jsonl", efficiency)

    manifest = {
        "purpose": "rMLA cross-loop latent KV — calibration/finetune/eval suite",
        "pool_source": args.pool,
        "tokenizer": TOKENIZER,
        "model_max_position_embeddings": MODEL_MAX,
        "seed": args.seed,
        "splits": {
            "calib": {"n": len(calib), "domains": dom_counts(calib),
                      "use": "SVD-init covariance for W_down/W_up^(t)"},
            "finetune": {"n": len(finetune), "domains": dom_counts(finetune),
                         "use": "distillation fine-tune of latent projections "
                                "(teacher targets generated on GPU box)"},
            "eval_quality": {"n": len(eval_q), "domains": dom_counts(eval_q),
                             "use": "held-out KL/PPL vs teacher; disjoint from train"},
            "eval_efficiency": {
                "n": len(efficiency),
                "buckets": {str(B): sum(1 for r in efficiency if r["bucket"] == B)
                            for B in buckets},
                "use": "latency/throughput/KV-memory vs context length"},
        },
        "lm_eval_tasks": EVAL_TASKS,
        "lm_eval_generative_tasks": EVAL_GEN_TASKS,
        "disjoint_by": "sha1(prompt) — calib ∩ finetune ∩ eval_quality = ∅",
    }
    os.makedirs(args.out, exist_ok=True)
    with open(f"{args.out}/manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    log(f"[manifest] {args.out}/manifest.json")
    log(json.dumps(manifest["splits"], indent=2))

    if args.s3:
        log(f"[s3] syncing {args.out} -> {args.s3}")
        subprocess.run(["aws", "s3", "sync", args.out, args.s3], check=False)
        log("[s3] done")


if __name__ == "__main__":
    main()

"""On-policy STEP — generate the CODEC'S OWN completions (rMLA-on rollouts).

conv2 distilled the codec on the TEACHER's completion tokens (off-policy SeqKD):
the codec never saw its *own* drifted trajectory, so compounding KV-reconstruction
error over a self-generated chain is unsupervised — exactly the exposure-bias gap
that leaves gsm8k at ~0.5 while teacher-forced top1 is ~0.94.

This script rolls out completions with the codec SWAPPED IN — the same faithful
two-pass `RMLACachedDecoder` the generative eval uses — and saves
{prompt_ids, completion_ids}. Feeding these to `train_rmla.py --completion-data`
(warm-started from conv2) distills the frozen teacher's next-token distribution on
the codec's OWN visited states: the first on-policy / self-distillation round.

Teacher is never tuned — only the codec — so this cannot degrade Ouro; it teaches
the codec to track Ouro through ITS OWN generation. Mirrors rmla_gen_completions.py
(teacher rollouts) but swaps teacher.model.generate -> RMLACachedDecoder.generate.

  uv run scripts/rmla_gen_selfcompletions.py --ckpt <conv2_rk*/ckpt.pt> \
      --shard S --num-shards N --out <dir> [--limit K]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from src.distillation.teacher import OuroTeacher  # noqa: E402


def log(m: str) -> None:
    print(f"[selfgen] {m}", flush=True)


def read_prompts(path: str):
    rows = []
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B")
    ap.add_argument("--total-ut-steps", type=int, default=4)
    ap.add_argument("--ckpt", required=True, help="rMLA codec checkpoint (e.g. conv2_rk96_rv160/ckpt.pt)")
    ap.add_argument("--prompts", default="runs/data/finetune/finetune_prompts.jsonl")
    ap.add_argument("--out", required=True, help="output dir; writes shard_<NN>.jsonl")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--sample-round", type=int, default=0,
                    help="rollout round index for k>1 sampled passes over the SAME prompt "
                         "partition. Offsets the RNG seed (distinct trajectories per round) "
                         "and the output filename. round 0 keeps the legacy shard_NN.jsonl name.")
    ap.add_argument("--limit", type=int, default=0, help="cap prompts (0 = all); smoke uses a small value")
    ap.add_argument("--max-new-tokens", type=int, default=640)
    ap.add_argument("--max-prompt-tokens", type=int, default=1024)
    ap.add_argument("--do-sample", action="store_true", help="temperature sampling (diverse on-policy states)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--mem-frac", type=float, default=0.92)
    ap.add_argument("--k-pat", default=r"(k_proj|key_proj|Wk|w_k)$")
    ap.add_argument("--v-pat", default=r"(v_proj|value_proj|Wv|w_v)$")
    args = ap.parse_args()

    from src.rmla.swap import load_codecs_from_ckpt
    from src.rmla.cached_decode import RMLACachedDecoder

    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, dev.index or 0)

    log(f"loading teacher {args.model} (T={args.total_ut_steps}) ...")
    teacher = OuroTeacher(args.model, torch_dtype=torch.bfloat16, device_map=None)
    teacher.model.to(dev).eval()
    T = teacher.shape.num_recurrent_steps
    assert T == args.total_ut_steps, f"teacher T={T} != --total-ut-steps {args.total_ut_steps}"
    tok = teacher.tokenizer
    eos = tok.eos_token_id

    codecs, meta = load_codecs_from_ckpt(args.ckpt, dev)
    dec = RMLACachedDecoder(teacher, codecs, k_pat=args.k_pat, v_pat=args.v_pat)
    red = meta["summary"]["reduction_vs_teacher"]
    log(f"codec {args.ckpt}: step={meta['step']} train_kl={meta['kl']:.4f} reduction={red:.2f}x")

    rows = read_prompts(args.prompts)
    if args.limit:
        rows = rows[:args.limit]
    mine = [r for i, r in enumerate(rows) if i % args.num_shards == args.shard]
    if args.do_sample:
        # decorrelate across both shard (prompt partition) and round (repeat sample)
        torch.manual_seed(1234 + 1000 * args.sample_round + args.shard)
    log(f"shard {args.shard}/{args.num_shards} round {args.sample_round}: "
        f"{len(mine)} of {len(rows)} prompts "
        f"(do_sample={args.do_sample} temp={args.temperature})")

    os.makedirs(args.out, exist_ok=True)
    fname = (f"shard_{args.shard:02d}.jsonl" if args.sample_round == 0
             else f"shard_r{args.sample_round:02d}_{args.shard:02d}.jsonl")
    out_path = os.path.join(args.out, fname)
    done = 0
    if os.path.exists(out_path):
        with open(out_path) as f:
            done = sum(1 for _ in f)
        log(f"resume: {done} already written, skipping")
    mine = mine[done:]

    t0 = time.time()
    with open(out_path, "a") as out:
        for i, r in enumerate(mine):
            # rMLA decoder is batch-1 (streaming cache needs correct position ids).
            enc = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}],
                                          tokenize=True, add_generation_prompt=True)[:args.max_prompt_tokens]
            context = torch.tensor([enc], dtype=torch.long, device=dev)
            with torch.no_grad():
                gen = dec.generate(context, max_new_tokens=args.max_new_tokens,
                                   do_sample=args.do_sample, temperature=args.temperature,
                                   top_p=args.top_p, eos_token_id=eos,
                                   tokenizer=tok, stop_strings=None)
            comp = gen[0].tolist()  # completion only (decoder returns continuation)
            if eos in comp:
                comp = comp[:comp.index(eos) + 1]
            rec = {"prompt": r["prompt"], "domain": r.get("domain"),
                   "prompt_ids": enc, "completion_ids": comp}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            if i % 5 == 0:
                rate = (i + 1) / max(1e-6, time.time() - t0)
                eta = (len(mine) - i - 1) / max(1e-6, rate)
                log(f"{done + i + 1}/{done + len(mine)}  ({rate:.2f} prompt/s, ETA {eta/60:.0f} min)  "
                    f"last_comp_len={len(comp)}")
    log(f"shard {args.shard} done: {done + len(mine)} total in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()

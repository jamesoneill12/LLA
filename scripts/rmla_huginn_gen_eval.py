#!/usr/bin/env python3
"""Generative (GSM8K) accuracy for Huginn-3.5B under the LLA codec — the second-family rollout number
reviewers asked for next to the decoder-independent fidelity in Table 3.

Oracle re-forward decoding, the same protocol as the paper's Ouro accuracy results: at every generated
token the teacher's per-(step, layer) K/V of the whole sequence are captured, encoded/reconstructed
through the codec and injected into a second forward (rmla_huginn_lla.Huginn two-pass swap), so the
cache a token reads is always the codec's reconstruction. Greedy, batch 1, no KV cache (O(n^2)); the
teacher arm runs the same loop without injection. lm-eval supplies prompts, stop strings and scoring.

  CUDA_VISIBLE_DEVICES=7 uv run scripts/rmla_huginn_gen_eval.py --ckpt .../huginn_lla_rk64_rv128/svd_init.pt \
      --limit 200 --num-fewshot 5 --out <dir>/huginn_32x_gsm8k.json
"""
import argparse, json, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from rmla_huginn_lla import Huginn
from rmla_huginn_eval import load_codecs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tomg-group-umd/huginn-0125")
    ap.add_argument("--ckpt", default=None, help="Huginn LLA codec ckpt (svd_init.pt or best.pt); omit for teacher")
    ap.add_argument("--tasks", default="gsm8k")
    ap.add_argument("--num-fewshot", type=int, default=5)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--max-gen-toks", type=int, default=256)
    ap.add_argument("--steps-recur", type=int, default=32)
    ap.add_argument("--out", required=True)
    ap.add_argument("--s3", default=None)
    args = ap.parse_args()
    dev = "cuda"
    hug = Huginn(args.model)
    if args.ckpt:
        codecs, R, best = load_codecs(args.ckpt, dev)
    else:
        codecs, R, best = None, args.steps_recur, {}
    print(f"[hug-gen] {'teacher' if codecs is None else args.ckpt} R={R} tasks={args.tasks} "
          f"fewshot={args.num_fewshot} limit={args.limit}", flush=True)

    from lm_eval.models.huggingface import HFLM
    from lm_eval import simple_evaluate
    perf = {"requests": 0, "new_tokens": 0, "seconds": 0.0}

    @torch.no_grad()
    def next_logits(ids, am):
        if codecs is None:
            return hug.model(input_ids=ids, attention_mask=am, num_steps=int(R)).logits[:, -1]
        _, kc, vc = hug.capture(ids, am, R)
        recon = hug.reconstruct(codecs, kc, vc, R)
        return hug.swap_logits(ids, am, recon, R, grad_steps=0)[:, -1]

    class HugLM(HFLM):
        @torch.no_grad()
        def _model_call(self, inps, attn_mask=None, labels=None):
            inps = inps.to(dev)
            return next_logits_full(inps)

        @torch.no_grad()
        def _model_generate(self, context, max_length, stop, **generation_kwargs):
            ids = context.to(dev)
            am = generation_kwargs.get("attention_mask")
            am = torch.ones_like(ids) if am is None else am.to(dev)
            assert ids.shape[0] == 1, "batch-1 oracle decoding only"
            L0 = ids.shape[1]
            stops = [s for s in (stop or []) if s]
            t0 = time.time()
            for _ in range(max(0, max_length - L0)):
                nxt = next_logits(ids, am).argmax(-1, keepdim=True)
                ids = torch.cat([ids, nxt], 1)
                am = torch.cat([am, torch.ones_like(nxt)], 1)
                if nxt.item() == self.eot_token_id:
                    break
                if stops:
                    text = self.tokenizer.decode(ids[0, L0:], skip_special_tokens=False)
                    if any(s in text for s in stops):
                        break
            perf["requests"] += 1
            perf["new_tokens"] += ids.shape[1] - L0
            perf["seconds"] += time.time() - t0
            if perf["requests"] % 10 == 0:
                print(f"[hug-gen] {perf['requests']} requests, {perf['new_tokens']/perf['requests']:.0f} "
                      f"tok/req, {perf['seconds']/perf['requests']:.1f} s/req", flush=True)
            return ids

    @torch.no_grad()
    def next_logits_full(inps):
        am = torch.ones_like(inps)
        if codecs is None:
            return hug.model(input_ids=inps, attention_mask=am, num_steps=int(R)).logits
        _, kc, vc = hug.capture(inps, am, R)
        recon = hug.reconstruct(codecs, kc, vc, R)
        return hug.swap_logits(inps, am, recon, R, grad_steps=0)

    lm = HugLM(pretrained=hug.model, tokenizer=hug.tok, batch_size=1, device="cuda:0", max_length=4096)
    out = simple_evaluate(model=lm, tasks=args.tasks.split(","), num_fewshot=args.num_fewshot,
                          limit=args.limit, gen_kwargs=f"max_gen_toks={args.max_gen_toks}",
                          log_samples=True, bootstrap_iters=0)
    res = {"model": args.model, "ckpt": args.ckpt, "R": R, "best_fidelity": best, "limit": args.limit,
           "num_fewshot": args.num_fewshot, "results": out.get("results", {}), "perf": perf}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    samples = args.out.replace(".json", "_samples.jsonl")
    with open(samples, "w") as fh:
        for task, rows in out.get("samples", {}).items():
            for r in rows:
                fh.write(json.dumps({"task": task, "doc_id": r.get("doc_id"), "target": r.get("target"),
                                     "resps": r.get("resps"), "filtered_resps": r.get("filtered_resps"),
                                     "exact_match": r.get("exact_match")}) + "\n")
    print(f"[hug-gen] results={json.dumps(res['results'])} perf={perf}", flush=True)
    if args.s3:
        subprocess.run(["aws", "s3", "cp", args.out, args.s3])
        subprocess.run(["aws", "s3", "cp", samples, args.s3.replace(".json", "_samples.jsonl")])
    print(f"[hug-gen] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Downstream MC eval for Huginn-3.5B under the LLA codec — gives the second-family generality result
ACTUAL task retention, not just train-KL/top-1. MC loglikelihood is teacher-forced (no generation
decoder needed), so we reuse the trained-codec two-pass swap from rmla_huginn_lla.py: per logits call,
capture the teacher's per-(step,layer) K/V, reconstruct via the codec, inject, return logits. Teacher
(no --ckpt) runs the plain looped forward at the same recurrence depth. Decoder-independent + faithful.

Run: CUDA_VISIBLE_DEVICES=N uv run scripts/rmla_huginn_eval.py --ckpt .../huginn_lla_rk64_rv128/best.pt
"""
import argparse, json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from rmla_huginn_lla import Huginn
from src.rmla.latent_kv import LatentKVConfig, CrossLoopLatentKV

DEFAULT_R = 32


def load_codecs(ckpt_path, dev):
    ck = torch.load(ckpt_path, map_location=dev)
    g, c = ck["geometry"], ck["config"]
    codec = g.get("codec", "rmla")
    if codec == "rmla":
        cfg = LatentKVConfig(T=g["R"], H=g["H"], head_dim=g["hd"], r_k=c["r_k"], r_v=c["r_v"])
        mk = lambda: CrossLoopLatentKV(cfg)
    else:
        from src.rmla.baselines import BaselineConfig, HeadLatentKV, JointLoopHeadLatentKV
        if codec == "mla_head":
            bcfg = BaselineConfig(codec="mla_head", T=g["R"], H=g["H"], head_dim=g["hd"], d_c=g["d_c"])
            mk = lambda: HeadLatentKV(bcfg)
        else:
            bcfg = BaselineConfig(codec="rmla_x_mla_head", T=g["R"], H=g["H"], head_dim=g["hd"], d_joint=g["d_joint"])
            mk = lambda: JointLoopHeadLatentKV(bcfg)
    codecs = []
    for sd in ck["codecs"]:
        m = mk().to(dev, torch.bfloat16)
        m.load_state_dict(sd)
        codecs.append(m)
    return codecs, g["R"], ck.get("best", {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tomg-group-umd/huginn-0125")
    ap.add_argument("--ckpt", default=None, help="trained Huginn LLA codec ckpt; omit for teacher")
    ap.add_argument("--tasks", default="arc_easy,arc_challenge,hellaswag,winogrande,openbookqa,piqa,commonsense_qa")
    ap.add_argument("--num-fewshot", type=int, default=0)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps-recur", type=int, default=DEFAULT_R)
    ap.add_argument("--out", required=True)
    ap.add_argument("--s3", default=None)
    args = ap.parse_args()
    dev = "cuda"
    hug = Huginn(args.model)
    if args.ckpt:
        codecs, R, best = load_codecs(args.ckpt, dev)
    else:
        codecs, R, best = None, args.steps_recur, {}
    print(f"[hug-eval] {'teacher' if codecs is None else args.ckpt} R={R} tasks={args.tasks}", flush=True)

    from lm_eval.models.huggingface import HFLM
    from lm_eval import simple_evaluate

    class HugLM(HFLM):
        @torch.no_grad()
        def _model_call(self, inps, attn_mask=None, labels=None):
            inps = inps.to(dev)
            am = torch.ones_like(inps)
            if codecs is None:                       # teacher: plain looped forward at depth R
                return hug.model(input_ids=inps, attention_mask=am, num_steps=int(R)).logits
            _, kc, vc = hug.capture(inps, am, R)      # codec swap (two-pass, decoder-independent)
            recon = hug.reconstruct(codecs, kc, vc, R)
            return hug.swap_logits(inps, am, recon, R, grad_steps=0)

    lm = HugLM(pretrained=hug.model, tokenizer=hug.tok, batch_size=args.batch, device="cuda:0",
               max_length=2048)
    out = simple_evaluate(model=lm, tasks=args.tasks.split(","), num_fewshot=args.num_fewshot,
                          limit=args.limit, bootstrap_iters=0)

    def mc(r):
        for k in ("acc_norm,none", "acc,none", "acc_norm", "acc"):
            if k in r: return r[k]
        return None
    res = {"model": args.model, "ckpt": args.ckpt, "R": R, "best_fidelity": best,
           "limit": args.limit, "results": out.get("results", {}),
           "acc_by_task": {t: mc(out["results"][t]) for t in out.get("results", {})}}
    avg = [v for v in res["acc_by_task"].values() if v is not None]
    res["mc_avg"] = sum(avg) / len(avg) if avg else None
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    print(f"[hug-eval] acc_by_task={res['acc_by_task']}  mc_avg={res['mc_avg']}", flush=True)
    if args.s3:
        subprocess.run(["aws", "s3", "cp", args.out, args.s3])
    print(f"[hug-eval] wrote {args.out}", flush=True)


if __name__ == "__main__": main()

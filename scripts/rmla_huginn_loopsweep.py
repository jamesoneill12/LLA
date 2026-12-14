#!/usr/bin/env python3
"""Measure SVD codec fidelity and K/V structure across Huginn recurrence counts.

With r_k + r_v = 2 * head_dim, the latent store has the size of one recurrence
step's cache. At each recurrence count, measure the effective rank, the changes
between recurrence steps, and held-out KL and top-1 agreement with the teacher.

Run with `python -m scripts.rmla_huginn_loopsweep` from the repository root.
"""
import argparse, json, math, os, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn.functional as F

from rmla_huginn_lla import Huginn, kl_topk, load_prompts


def norm_effrank(mats):
    """Return normalized and raw mean effective ranks for a batch of matrices."""
    mats = mats.float()
    centered = mats - mats.mean(dim=1, keepdim=True)
    singular_values = torch.linalg.svdvals(centered)
    weights = singular_values / singular_values.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    entropy = -(weights * (weights + 1e-12).log()).sum(dim=-1)
    effective_rank = entropy.exp()
    normalized_rank = effective_rank / min(mats.shape[1], mats.shape[2])
    return normalized_rank.mean().item(), effective_rank.mean().item()


def mean_se(xs):
    n = len(xs)
    m = sum(xs) / n
    se = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n) if n > 1 else 0.0
    return m, se


def summarize(runs):
    per_prompt = [sum(v) / len(v) for v in zip(*runs)]
    m, se = mean_se(per_prompt)
    return {"mean": m, "se_prompts": se, "seed_means": [sum(r) / len(r) for r in runs], "per_prompt": per_prompt}


@torch.no_grad()
def structure(hug, prompts, R, max_tokens, tok_sub, cap=20000):
    ids, am = hug.enc(prompts, max_tokens)
    _, kc, vc = hug.capture(ids, am, R)
    S = ids.shape[1]
    idx = torch.linspace(0, S - 1, min(tok_sub, S), device=ids.device).long()
    capped = lambda m: m[::max(1, m.shape[0] // cap)][:cap]
    out = {}
    for name, capd in (("K", kc), ("V", vc)):
        layers = [torch.stack([x[:, idx].reshape(-1, hug.H, hug.hd) for x in capd[l]]).to("cpu", torch.float16)
                  for l in range(hug.D)]
        loop = torch.cat([p.permute(1, 2, 0, 3).reshape(-1, R, hug.hd) for p in layers], 0)
        head = torch.cat([p[r] for p in layers for r in (0, R // 2, R - 1)], 0)
        loop_norm, loop_raw = norm_effrank(capped(loop).to(hug.dev))
        head_norm, head_raw = norm_effrank(capped(head).to(hug.dev))
        stk = torch.cat([p.mean(2) for p in layers], 1).float().to(hug.dev)
        cos = F.cosine_similarity(stk, stk[R - 1:R].expand_as(stk), dim=-1).mean(1)
        step = ((stk[1:] - stk[:-1]).norm(dim=-1) / stk[:-1].norm(dim=-1).clamp_min(1e-9)).mean(1)
        out[name] = {"loop_effrank_norm": loop_norm, "loop_effrank_raw": loop_raw, "head_effrank_norm": head_norm,
                     "head_effrank_raw": head_raw, "cos_to_final": cos.tolist(), "step_delta": step.tolist()}
    return out


@torch.no_grad()
def fit_codecs(hug, train_p, R, args):
    from src.rmla.latent_kv import CrossLoopLatentKV, LatentKVConfig
    H, hd, D = hug.H, hug.hd, hug.D
    Kc = {l: [] for l in range(D)}
    Vc = {l: [] for l in range(D)}
    ntok = bi = 0
    while ntok < args.n_init and bi < len(train_p):
        ids, am = hug.enc(train_p[bi:bi + args.batch], args.seq)
        bi += args.batch
        _, kc, vc = hug.capture(ids, am, R)
        keep = am.bool().reshape(-1) if am is not None else torch.ones(ids.numel(), dtype=torch.bool)
        for l in range(D):
            for store, capd in ((Kc, kc), (Vc, vc)):
                x = torch.stack(capd[l], 0)
                B, S = x.shape[1], x.shape[2]
                store[l].append(x.permute(1, 2, 3, 0, 4).reshape(B * S, H, R, hd)[keep].to("cpu", torch.float32))
        ntok += int(keep.sum())
    codecs, diags = [], {"relerr_K": [], "relerr_V": [], "energy_K": [], "energy_V": []}
    for l in range(D):
        k = torch.cat(Kc.pop(l), 0)[:args.n_init]
        v = torch.cat(Vc.pop(l), 0)[:args.n_init]
        c = CrossLoopLatentKV(LatentKVConfig(T=R, H=H, head_dim=hd, r_k=args.r_k, r_v=args.r_v)).to(hug.dev)
        diag = c.fit_svd(k, v, device=hug.dev)
        for ax in ("k", "v"):
            diags[f"relerr_{ax.upper()}"].append(diag[ax]["recon_relerr_uncentered_mean"])
            diags[f"energy_{ax.upper()}"].append(diag[ax]["energy_captured_mean"])
        codecs.append(c.to(hug.dev, torch.float32))
        n_tok = k.shape[0]
        del k, v
    fit = {name: sum(vals) / D for name, vals in diags.items()}
    fit["n_tokens"] = n_tok
    return codecs, fit


@torch.no_grad()
def evaluate(hug, codecs, eval_p, R, args):
    out = {"kl": [], "top1": [], "exact_kl": [], "exact_top1": []}
    for j in range(0, len(eval_p), args.batch):
        ids, am = hug.enc(eval_p[j:j + args.batch], args.seq)
        if am is None:
            am = torch.ones_like(ids)
        tl, kc, vc = hug.capture(ids, am, R)
        sl = hug.swap_logits(ids, am, hug.reconstruct(codecs, kc, vc, R), R, grad_steps=0)
        kl, t1 = kl_topk(tl, sl, am)
        out["kl"].append(float(kl))
        out["top1"].append(float(t1))
        # the model's own K/V re-injected: what a second forward with a fresh random initial state costs by itself
        exact = {l: ([k.flatten(2) for k in kc[l]], [v.flatten(2) for v in vc[l]]) for l in range(hug.D)}
        fl = hug.swap_logits(ids, am, exact, R, grad_steps=0)
        kl, t1 = kl_topk(tl, fl, am)
        out["exact_kl"].append(float(kl))
        out["exact_top1"].append(float(t1))
    return out


def write(res, args):
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    if args.s3:
        subprocess.run(["aws", "s3", "cp", args.out, args.s3, "--only-show-errors"])


def run_sweep(hug, args):
    allp = load_prompts(args.prompts, 100000)
    eval_p, train_p = allp[-args.n_eval:], allp[:-args.n_eval]
    print(f"[sweep] {len(train_p)} train / {len(eval_p)} eval prompts; D={hug.D} H={hug.H} hd={hug.hd}", flush=True)
    res = {"model": args.model, "geometry": {"D": hug.D, "H": hug.H, "hd": hug.hd}, "config": vars(args),
           "torch": torch.__version__, "sweep": []}
    for R in args.recur:
        t0 = time.time()
        torch.manual_seed(args.seed)
        row = {"R": R, "rho": 2 * R * hug.hd / (args.r_k + args.r_v),
               "store_scalars_per_token_layer": (args.r_k + args.r_v) * hug.H,
               "cache_scalars_per_token_layer": 2 * R * hug.H * hug.hd}
        row["structure"] = structure(hug, allp[:args.n_struct], R, args.seq, args.tok_sub)
        codecs, row["svd_fit"] = fit_codecs(hug, train_p, R, args)
        runs = []
        for s in args.eval_seeds:
            torch.manual_seed(s)
            runs.append(evaluate(hug, codecs, eval_p, R, args))
        for key in ("kl", "top1", "exact_kl", "exact_top1"):
            row[key] = summarize([r[key] for r in runs])
        row["seconds"] = round(time.time() - t0, 1)
        del codecs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        res["sweep"].append(row)
        write(res, args)
        st = row["structure"]["K"]
        print(f"[sweep] R={R} rho={row['rho']:.1f}x  KL={row['kl']['mean']:.4f}+-{row['kl']['se_prompts']:.4f} "
              f"top1={row['top1']['mean']:.4f}  exact-KV KL={row['exact_kl']['mean']:.4f} "
              f"top1={row['exact_top1']['mean']:.4f}  loop effrank {st['loop_effrank_raw']:.2f}/{R} "
              f"(norm {st['loop_effrank_norm']:.3f}) head norm {st['head_effrank_norm']:.3f}  "
              f"relerr K {row['svd_fit']['relerr_K']:.3f} V {row['svd_fit']['relerr_V']:.3f}  "
              f"[{row['seconds']:.0f}s]", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tomg-group-umd/huginn-0125")
    ap.add_argument("--recur", type=int, nargs="+", default=[4, 8, 16, 32, 48, 64])
    ap.add_argument("--r-k", type=int, default=64)
    ap.add_argument("--r-v", type=int, default=128)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--n-init", type=int, default=3000)
    ap.add_argument("--n-eval", type=int, default=24)
    ap.add_argument("--n-struct", type=int, default=4)
    ap.add_argument("--tok-sub", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--prompts", default="runs/data/calib/calib.jsonl")
    ap.add_argument("--out", default="runs/huginn_loopsweep.json")
    ap.add_argument("--s3", default="")
    args = ap.parse_args()
    print(f"[sweep] loading {args.model} ...", flush=True)
    res = run_sweep(Huginn(args.model), args)
    print("[sweep] RESULT:", json.dumps({"sweep": [{k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "per_prompt"})
                                                    for k, v in row.items() if k != "structure"} for row in res["sweep"]]}), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""GENERALITY test for the LLA mechanism on a DIFFERENT looped-LM family: Huginn-3.5B
(tomg-group-umd/huginn-0125), a depth-recurrent transformer (prelude -> recurrent core_block x R ->
coda) from a different group, different arch (fused Wqkv, GQA-free, RMSNorm sandwich blocks), and
crucially MANY more loops than Ouro: we probe up to R=32 recurrence steps vs Ouro's T=4.

If LLA's mechanism is real and general, the SAME two things should hold here:
  (1) the loop (recurrence) axis of K/V is intrinsically LOW-RANK (normalized effective rank along
      the recurrence axis << along the head axis) -> the loop axis is the compressible one, even at
      32 loops; and
  (2) successive recurrence steps CONVERGE: cosine(K_r, K_R) -> 1 and the step-delta shrinks ->
      loops refine toward a fixed point rather than emitting independent content (the mechanistic
      reason the loop axis is low-rank).

We capture K/V by hooking each recurrent-block attention's fused Wqkv (split q,k,v via .chunks),
which fires once per (recurrence step, in-block layer); with num_steps=R each in-block layer's Wqkv
fires R times -> that's the loop axis. GPU-light (one forward, token-subsampled to CPU).

Run: CUDA_VISIBLE_DEVICES=0 uv run --with matplotlib scripts/rmla_why_huginn.py --steps 32
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn.functional as F


def norm_effrank(mats):
    """mats: (M, L, d) stack of M matrices over an axis of length L. Returns mean effective rank
    along the L axis, NORMALIZED by min(L,d) so axes of different length are comparable in [0,1]."""
    m = mats.float()
    m = m - m.mean(1, keepdim=True)
    S = torch.linalg.svdvals(m)                       # (M, min(L,d))
    s = S / S.sum(-1, keepdim=True).clamp_min(1e-12)
    ent = -(s * (s + 1e-12).log()).sum(-1)
    eff = ent.exp()                                   # (M,)
    return (eff / min(mats.shape[1], mats.shape[2])).mean().item(), eff.mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tomg-group-umd/huginn-0125")
    ap.add_argument("--steps", type=int, default=32, help="recurrence steps R (loop axis length)")
    ap.add_argument("--n-prompts", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--tok-sub", type=int, default=48, help="tokens subsampled per prompt (memory)")
    ap.add_argument("--prompts", default="runs/data/calib/calib.jsonl")
    ap.add_argument("--out", default="runs/rmla_why_huginn")
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"[huginn] loading {args.model} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True,
                                                 torch_dtype=torch.bfloat16).to("cuda").eval()
    core = model.transformer.core_block
    L = len(core)                                     # in-block layers (=4)
    a0 = core[0].attn
    n_kv, hd, n_head = a0.n_kv_heads, a0.head_dim, a0.n_head
    print(f"[huginn] core_block layers={L} n_head={n_head} n_kv={n_kv} hd={hd} steps={args.steps}", flush=True)

    # buffers: per in-block layer, a list (one entry per recurrence step) of (S_sub, n_kv, hd)
    capt = {l: {"k": [], "v": []} for l in range(L)}
    chunks = a0.chunks

    def mk_hook(l):
        def hook(mod, inp, out):
            B, S, _ = out.shape
            q, k, v = out.split(chunks, dim=2)
            s = min(args.tok_sub, S)
            idx = torch.linspace(0, S - 1, s, device=out.device).long()
            k = k.view(B, S, n_kv, hd)[:, idx].reshape(-1, n_kv, hd).to("cpu", torch.float16)
            v = v.view(B, S, n_kv, hd)[:, idx].reshape(-1, n_kv, hd).to("cpu", torch.float16)
            capt[l]["k"].append(k); capt[l]["v"].append(v)
        return hook

    handles = [core[l].attn.Wqkv.register_forward_hook(mk_hook(l)) for l in range(L)]

    prompts = [json.loads(x)["prompt"] for x in open(args.prompts) if x.strip()][:args.n_prompts]
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
              max_length=args.max_tokens).to("cuda")
    print(f"[huginn] forward with num_steps={args.steps} on {len(prompts)} prompts ...", flush=True)
    with torch.no_grad():
        model(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"),
              num_steps=int(args.steps))
    for h in handles: h.remove()

    # Each in-block layer fired exactly R=steps times (once per recurrence step). Verify + build the
    # loop stack: per layer, (R, M, n_kv, hd). M = subsampled tokens * batch.
    res = {"model": args.model, "steps": args.steps, "L": L, "n_head": n_head, "n_kv": n_kv, "hd": hd}
    loop_k = torch.stack(capt[0]["k"])  # (R, M, n_kv, hd) for layer 0 to size things
    R = loop_k.shape[0]
    assert R == args.steps, f"expected {args.steps} captures/layer, got {R}"

    # ---- (1) normalized effective rank: loop axis vs head axis ----
    # loop axis: matrices (R, hd) over recurrence, for each (layer, token, head). subsample for SVD.
    loop_mats, head_mats = [], []
    for l in range(L):
        ks = torch.stack(capt[l]["k"])               # (R, M, n_kv, hd)
        M = ks.shape[1]
        lm = ks.permute(1, 2, 0, 3).reshape(M * n_kv, R, hd)   # (M*n_kv, R, hd) loop axis
        loop_mats.append(lm)
        # head axis: matrices (n_kv, hd) per (token, step); take a few steps to balance count
        for r in (0, R // 2, R - 1):
            head_mats.append(ks[r])                  # (M, n_kv, hd)
    loop_mats = torch.cat(loop_mats, 0)
    head_mats = torch.cat(head_mats, 0)              # (sum M, n_kv, hd)
    cap = 20000
    if loop_mats.shape[0] > cap: loop_mats = loop_mats[::max(1, loop_mats.shape[0] // cap)][:cap]
    if head_mats.shape[0] > cap: head_mats = head_mats[::max(1, head_mats.shape[0] // cap)][:cap]
    loop_norm, loop_raw = norm_effrank(loop_mats.cuda())
    head_norm, head_raw = norm_effrank(head_mats.cuda())
    res["loop_effrank_norm"], res["loop_effrank_raw"] = loop_norm, loop_raw
    res["head_effrank_norm"], res["head_effrank_raw"] = head_norm, head_raw
    print(f"[huginn] LOOP-axis eff-rank: norm={loop_norm:.3f} raw={loop_raw:.2f}/{R}", flush=True)
    print(f"[huginn] HEAD-axis eff-rank: norm={head_norm:.3f} raw={head_raw:.2f}/{n_kv}", flush=True)
    print(f"[huginn] => loop axis {head_norm/max(loop_norm,1e-9):.1f}x more redundant than head axis", flush=True)

    # ---- (2) convergence across recurrence steps (K and V) ----
    for name in ("k", "v"):
        # pool layers: (R, sum_M, hd) by averaging over heads then concatenating tokens across layers
        stk = torch.cat([torch.stack(capt[l][name]).mean(2) for l in range(L)], 1).float().cuda()  # (R, N, hd)
        final = stk[R - 1:R]                          # (1,N,hd)
        cos = F.cosine_similarity(stk, final.expand_as(stk), dim=-1).mean(1)        # (R,)
        d = (stk[1:] - stk[:-1]).norm(dim=-1) / stk[:-1].norm(dim=-1).clamp_min(1e-9)
        step = d.mean(1)                              # (R-1,)
        res[name.upper()] = {"cos_to_final": cos.tolist(), "step_delta": step.tolist()}
        cl = cos.tolist(); print(f"[huginn] {name.upper()} cos(r,R): {cl[0]:.3f} .. {cl[R//2]:.3f} .. {cl[-2]:.3f} -> {cl[-1]:.3f}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out + ".json", "w"), indent=2)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
        for nm, c in (("K", "#2c7fb8"), ("V", "#e6550d")):
            ax[0].plot(range(1, R + 1), res[nm]["cos_to_final"], marker="o", ms=3, color=c, label=nm)
            ax[1].plot(range(2, R + 1), res[nm]["step_delta"], marker="o", ms=3, color=c, label=nm)
        ax[0].set_xlabel("recurrence step r"); ax[0].set_ylabel("cosine(K/V$_r$, K/V$_R$)")
        ax[0].set_title(f"Huginn-3.5B: recurrence converges (R={R})"); ax[0].grid(alpha=.3); ax[0].legend()
        ax[1].set_xlabel("recurrence step r"); ax[1].set_ylabel("relative change")
        ax[1].set_title("Each step changes K/V less (refinement)"); ax[1].grid(alpha=.3); ax[1].legend()
        fig.suptitle(f"LLA mechanism generalizes to Huginn-3.5B: loop eff-rank {loop_norm:.2f} vs head {head_norm:.2f} (normalized)", y=1.02)
        fig.tight_layout(); fig.savefig(args.out + ".png", bbox_inches="tight", dpi=140)
        print(f"[huginn] wrote {args.out}.png", flush=True)
    except Exception as e:
        print(f"[huginn] figure skipped: {e}")
    print("[huginn] done.", flush=True)


if __name__ == "__main__": main()

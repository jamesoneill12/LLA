#!/usr/bin/env python3
"""MINIMAL trained LLA proof-point on a SECOND looped-LM family: Huginn-3.5B
(tomg-group-umd/huginn-0125). Existence proof that the cross-loop latent KV codec (the SAME
architecture-agnostic `CrossLoopLatentKV` we use for Ouro) actually TRAINS and retains fidelity on
a different recurrent architecture with up to R=32 loops -- not just that the mechanism (loop
low-rank / convergence, see rmla_why_huginn.py) is present.

Self-contained (does NOT use the Ouro-coupled swap.py / cached_decode.py). Huginn uses a fused
`Wqkv` (q|k|v concatenated) inside `transformer.core_block` (4 layers) iterated R times; we:
  (1) CAPTURE per-(recurrence-step, core-layer) pre-RoPE K/V by hooking each core block's Wqkv and
      slicing k,v out of the fused output -> per-layer loop stacks (N, H, R, head_dim);
  (2) SVD-INIT one CrossLoopLatentKV per core layer (loop axis T = R), giving a huge cache
      reduction rho = 2*R*head_dim/(r_k+r_v) since R=32;
  (3) DISTILL by KL: two-pass swap -- pass 1 captures the teacher's per-step K/V (= teacher logits),
      reconstruct via the codecs, pass 2 re-runs Huginn with the reconstructed k/v injected into the
      Wqkv output (q untouched). Train with num_steps=(R-G, G): G grad steps (no checkpointing so the
      per-layer step counter in the inject-hook is reliable), forward still injects all R steps;
  (4) EVAL decoder-independent only (no generation, no cache patch): held-out train-KL + top-1
      agreement vs the uncompressed teacher, for SVD-init and the trained codec.

Run: CUDA_VISIBLE_DEVICES=0 uv run scripts/rmla_huginn_lla.py --steps 400 --r-k 32 --r-v 64
"""
import argparse, json, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn.functional as F
from contextlib import nullcontext


def load_prompts(path, n):
    return [json.loads(x)["prompt"] for x in open(path) if x.strip()][:n]


class Huginn:
    """Thin wrapper: geometry + the two-pass codec swap, specialised to Huginn's fused Wqkv."""
    def __init__(self, name, dev="cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        if self.tok.pad_token is None: self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            name, trust_remote_code=True, torch_dtype=torch.bfloat16).to(dev).eval()
        for p in self.model.parameters(): p.requires_grad = False
        self.dev = dev
        self.core = self.model.transformer.core_block
        self.D = len(self.core)
        a0 = self.core[0].attn
        self.H, self.hd, self.n_head = a0.n_kv_heads, a0.head_dim, a0.n_head
        self.chunks = a0.chunks                       # [n_embd, n_kv*hd, n_kv*hd]
        self.kslice = slice(self.chunks[0], self.chunks[0] + self.chunks[1])
        self.vslice = slice(self.chunks[0] + self.chunks[1], sum(self.chunks))

    def enc(self, prompts, max_tokens):
        e = self.tok(prompts, return_tensors="pt", padding=True, truncation=True,
                     max_length=max_tokens).to(self.dev)
        return e["input_ids"], e.get("attention_mask")

    @torch.no_grad()
    def capture(self, input_ids, attn, R):
        """Pass-1: run Huginn (num_steps=R) capturing per-core-layer pre-RoPE k,v across the R steps
        AND the teacher logits (no injection). Returns (logits, kcap, vcap) with kcap[l] a list of R
        tensors (B,S,H,hd)."""
        kcap = {l: [] for l in range(self.D)}; vcap = {l: [] for l in range(self.D)}

        def mk(l):
            def hook(mod, inp, out):
                B, S, _ = out.shape
                k = out[..., self.kslice].view(B, S, self.H, self.hd)
                v = out[..., self.vslice].view(B, S, self.H, self.hd)
                kcap[l].append(k.detach()); vcap[l].append(v.detach())
            return hook
        hs = [self.core[l].attn.Wqkv.register_forward_hook(mk(l)) for l in range(self.D)]
        try:
            out = self.model(input_ids=input_ids, attention_mask=attn, num_steps=int(R))
        finally:
            for h in hs: h.remove()
        return out.logits, kcap, vcap

    def reconstruct(self, codecs, kcap, vcap, R):
        """Per layer: stack the R captured (B,S,H,hd) -> (B,S,H,R,hd), codec.reconstruct -> same;
        return recon[l] = (rk, rv) each a list of R tensors (B,S,H*hd) ready to slot into Wqkv out."""
        recon = {}
        for l, c in enumerate(codecs):
            B, S, H, hd = kcap[l][0].shape
            ks = torch.stack(kcap[l], 0).permute(1, 2, 3, 0, 4).reshape(B * S, H, R, hd)
            vs = torch.stack(vcap[l], 0).permute(1, 2, 3, 0, 4).reshape(B * S, H, R, hd)
            _dt = next(c.parameters()).dtype                                       # codec-agnostic
            rk, rv = c.reconstruct(ks.to(_dt), vs.to(_dt))                          # (B*S,H,R,hd)
            rk = rk.reshape(B, S, H, R, hd); rv = rv.reshape(B, S, H, R, hd)
            recon[l] = ([rk[:, :, :, t].reshape(B, S, H * hd) for t in range(R)],
                        [rv[:, :, :, t].reshape(B, S, H * hd) for t in range(R)])
        return recon

    def swap_logits(self, input_ids, attn, recon, R, grad_steps):
        """Pass-2: re-run Huginn injecting recon k/v into each core Wqkv output (q kept). counter[l]
        tracks the recurrence step (reliable: no checkpointing, each hook fires once/step in order).
        grad_steps>0 -> last G steps carry gradient (num_steps=(R-G,G))."""
        counter = {l: 0 for l in range(self.D)}

        def mk(l):
            def hook(mod, inp, out):
                t = counter[l]; counter[l] = t + 1
                rk, rv = recon[l]
                out = out.clone()
                out[..., self.kslice] = rk[t].to(out.dtype)
                out[..., self.vslice] = rv[t].to(out.dtype)
                return out
            return hook
        hs = [self.core[l].attn.Wqkv.register_forward_hook(mk(l)) for l in range(self.D)]
        try:
            ns = (R - grad_steps, grad_steps) if grad_steps > 0 else int(R)
            ctx = nullcontext() if grad_steps > 0 else torch.no_grad()
            with ctx:
                out = self.model(input_ids=input_ids, attention_mask=attn, num_steps=ns)
        finally:
            for h in hs: h.remove()
        return out.logits


def kl_topk(teacher_logits, swap_logits, mask):
    """mean token KL(teacher||swap) and top-1 agreement over masked positions."""
    m = mask.bool().reshape(-1)
    tl = teacher_logits.reshape(-1, teacher_logits.shape[-1])[m].float()
    sl = swap_logits.reshape(-1, swap_logits.shape[-1])[m].float()
    pt = F.log_softmax(tl, -1)
    kl = F.kl_div(F.log_softmax(sl, -1), pt, reduction="none", log_target=True).sum(-1).mean()
    top1 = (tl.argmax(-1) == sl.argmax(-1)).float().mean()
    return kl, top1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tomg-group-umd/huginn-0125")
    ap.add_argument("--steps-recur", type=int, default=32, help="Huginn recurrence steps R (loop axis)")
    ap.add_argument("--r-k", type=int, default=32)
    ap.add_argument("--r-v", type=int, default=64)
    ap.add_argument("--codec", default="rmla", choices=["rmla", "mla_head", "joint"],
                    help="axis codec at MATCHED budget: rmla=LLA (loop, per head); "
                         "mla_head=per-loop across heads; joint=one latent across loops+heads+K/V")
    ap.add_argument("--steps", type=int, default=400, help="training steps")
    ap.add_argument("--grad-steps", type=int, default=8, help="recurrence steps carrying gradient")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-init", type=int, default=3000, help="tokens for SVD-init")
    ap.add_argument("--n-eval", type=int, default=24, help="held-out eval prompts")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--prompts", default="runs/data/calib/calib.jsonl")
    ap.add_argument("--out", default="runs/ckpts/huginn_lla")
    ap.add_argument("--s3", default=None)
    args = ap.parse_args()
    from src.rmla.latent_kv import LatentKVConfig, CrossLoopLatentKV
    os.makedirs(args.out, exist_ok=True)
    R = args.steps_recur
    print(f"[hlla] loading {args.model} ...", flush=True)
    hug = Huginn(args.model)
    H, hd, D = hug.H, hug.hd, hug.D
    reduction = 2 * R * hd / (args.r_k + args.r_v)
    print(f"[hlla] geometry D={D} H={H} hd={hd} R={R} | r_k={args.r_k} r_v={args.r_v} "
          f"-> cache reduction {reduction:.1f}x", flush=True)

    # ---- calib split: hold out last n-eval prompts ----
    allp = load_prompts(args.prompts, 100000)
    eval_p = allp[-args.n_eval:]; train_p = allp[:-args.n_eval]
    print(f"[hlla] {len(train_p)} train / {len(eval_p)} eval prompts", flush=True)

    # ---- (1) capture stacks for SVD-init ----
    print(f"[hlla] capturing ~{args.n_init} tokens for SVD-init ...", flush=True)
    Kc = {l: [] for l in range(D)}; Vc = {l: [] for l in range(D)}; ntok = 0
    bi = 0
    while ntok < args.n_init and bi < len(train_p):
        chunk = train_p[bi:bi + args.batch]; bi += args.batch
        ids, am = hug.enc(chunk, args.seq)
        _, kc, vc = hug.capture(ids, am, R)
        keep = (am.bool().reshape(-1) if am is not None else torch.ones(ids.numel(), dtype=torch.bool))
        for l in range(D):
            ks = torch.stack(kc[l], 0)               # (R,B,S,H,hd)
            Rr, B, S, _, _ = ks.shape
            ks = ks.permute(1, 2, 3, 0, 4).reshape(B * S, H, R, hd)[keep].to("cpu", torch.float32)
            vs = torch.stack(vc[l], 0).permute(1, 2, 3, 0, 4).reshape(B * S, H, R, hd)[keep].to("cpu", torch.float32)
            Kc[l].append(ks); Vc[l].append(vs)
        ntok += int(keep.sum())
    Kc = {l: torch.cat(Kc[l], 0)[:args.n_init] for l in range(D)}
    Vc = {l: torch.cat(Vc[l], 0)[:args.n_init] for l in range(D)}
    print(f"[hlla] captured {Kc[0].shape[0]} tokens/layer", flush=True)

    # ---- (2) build + SVD-init codecs ----
    budget = (args.r_k + args.r_v) * H           # LLA units/token/layer -> matched budget for baselines
    d_c = max(1, budget // R); d_joint = budget
    if args.codec == "rmla":
        cfg = LatentKVConfig(T=R, H=H, head_dim=hd, r_k=args.r_k, r_v=args.r_v)
        make = lambda: CrossLoopLatentKV(cfg)
    else:
        from src.rmla.baselines import BaselineConfig, HeadLatentKV, JointLoopHeadLatentKV
        if args.codec == "mla_head":
            bcfg = BaselineConfig(codec="mla_head", T=R, H=H, head_dim=hd, d_c=d_c)
            make = lambda: HeadLatentKV(bcfg)
        else:  # joint
            bcfg = BaselineConfig(codec="rmla_x_mla_head", T=R, H=H, head_dim=hd, d_joint=d_joint)
            make = lambda: JointLoopHeadLatentKV(bcfg)
    print(f"[hlla] codec={args.codec} budget={budget} (d_c={d_c}, d_joint={d_joint})", flush=True)
    codecs = [make().to(hug.dev) for _ in range(D)]
    relk, relv = [], []
    for l in range(D):
        diag = codecs[l].fit_svd(Kc[l], Vc[l], device=hug.dev)
        if "k" in diag:   # LLA reports per-axis rel-err; baselines report energy_captured_mean
            relk.append(diag["k"]["recon_relerr_uncentered_mean"]); relv.append(diag["v"]["recon_relerr_uncentered_mean"])
        codecs[l].to(hug.dev, torch.float32)
    if relk:
        print(f"[hlla] SVD-init recon rel-err: K {sum(relk)/D:.4f}  V {sum(relv)/D:.4f}", flush=True)
    del Kc, Vc

    # ---- eval helper (decoder-independent: held-out train-KL + top-1) ----
    @torch.no_grad()
    def evaluate():
        kls, t1s, nb = 0.0, 0.0, 0
        for j in range(0, len(eval_p), args.batch):
            ids, am = hug.enc(eval_p[j:j + args.batch], args.seq)
            if am is None: am = torch.ones_like(ids)
            tl, kc, vc = hug.capture(ids, am, R)
            recon = hug.reconstruct(codecs, kc, vc, R)
            sl = hug.swap_logits(ids, am, recon, R, grad_steps=0)
            kl, t1 = kl_topk(tl, sl, am); kls += float(kl); t1s += float(t1); nb += 1
        return kls / nb, t1s / nb

    kl0, t10 = evaluate()
    print(f"[hlla] SVD-init  held-out  train-KL={kl0:.4f}  top1={t10:.4f}", flush=True)

    # ---- (3) KL distillation ----
    params = [p for c in codecs for p in c.parameters()]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    best = {"kl": kl0, "top1": t10, "step": 0, "stage": "svd_init"}
    save = lambda tag: torch.save(
        {"config": vars(args), "geometry": {"D": D, "H": H, "hd": hd, "R": R,
                                            "codec": args.codec, "d_c": d_c, "d_joint": d_joint},
         "codecs": [c.state_dict() for c in codecs], "best": best},
        os.path.join(args.out, tag))
    save("svd_init.pt")
    t0 = time.time()
    for step in range(1, args.steps + 1):
        chunk = train_p[(step * args.batch) % max(1, len(train_p) - args.batch):][:args.batch]
        if len(chunk) < args.batch: chunk = train_p[:args.batch]
        ids, am = hug.enc(chunk, args.seq)
        if am is None: am = torch.ones_like(ids)
        tl, kc, vc = hug.capture(ids, am, R)             # no_grad teacher + capture
        recon = hug.reconstruct(codecs, kc, vc, R)       # differentiable (codec params)
        sl = hug.swap_logits(ids, am, recon, R, grad_steps=args.grad_steps)
        loss, _ = kl_topk(tl, sl, am)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
        if step % 20 == 0:
            print(f"[hlla] step {step}/{args.steps} KL={float(loss):.4f} "
                  f"({(time.time()-t0)/step:.2f}s/it)", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            kl, t1 = evaluate()
            print(f"[hlla] >>> eval step {step}: train-KL={kl:.4f} top1={t1:.4f} "
                  f"(svd-init {kl0:.4f}/{t10:.4f})", flush=True)
            if kl < best["kl"]:
                best = {"kl": kl, "top1": t1, "step": step, "stage": "trained"}
                save("best.pt")
        save("ckpt.pt")

    res = {"model": args.model, "geometry": {"D": D, "H": H, "hd": hd, "R": R},
           "r_k": args.r_k, "r_v": args.r_v, "cache_reduction_x": reduction,
           "svd_init_relerr_K": sum(relk) / D, "svd_init_relerr_V": sum(relv) / D,
           "svd_init": {"train_kl": kl0, "top1": t10},
           "trained_best": best, "train_steps": args.steps, "grad_steps": args.grad_steps}
    json.dump(res, open(os.path.join(args.out, "result.json"), "w"), indent=2)
    print("[hlla] RESULT:", json.dumps(res, indent=2), flush=True)
    for f in ("result.json", "best.pt", "svd_init.pt"):
        p = os.path.join(args.out, f)
        if os.path.exists(p):
            subprocess.run(["aws", "s3", "cp", p, f"{args.s3}/{f}"])
    print("[hlla] done; pushed to S3.", flush=True)


if __name__ == "__main__": main()

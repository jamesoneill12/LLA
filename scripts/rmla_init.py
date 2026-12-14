"""SVD-init for the rMLA cross-loop latent KV codec (STEP 2; branch jon/rmla).

Capture the teacher's pre-RoPE per-loop K_t / V_t on the calib set, then for each
physical layer fit a `CrossLoopLatentKV` by SVD of the stacked-loop matrix (on GPU).
No training — this is rMLA *minus* the fine-tune, i.e. the `crossloop_svd_notrain`
baseline and the starting point for `scripts/train_rmla.py`.

Writes, per layer, the fitted projections (down / up / mu for K and V) plus a
diagnostics JSON (per-layer reconstruction relerr + energy captured) to an init
directory, and optionally syncs to s3://…/rmla/init/<tag>/.

Acceptance (STEP 2): the per-layer reconstruction relerr should match the
`crossloop_svd_notrain` numbers from `scripts/rmla_baselines_probe.py` at the same
rank — confirming the codec reconstructs teacher K/V within tolerance before any
fine-tune.

Usage:
  CUDA_VISIBLE_DEVICES=0 uv run scripts/rmla_init.py \
      --r-k 64 --r-v 128 --n-prompts 255 --max-tokens 1024 --max-init-tokens 8192 \
      --out runs/init/rk64_rv128
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.rmla_kv_probe import (  # noqa: E402
    KVRecorder, build_input_ids, fetch_prompts, log,
)
from src.rmla.latent_kv import CrossLoopLatentKV, LatentKVConfig  # noqa: E402


@torch.no_grad()
def capture_layer_stacks(teacher, prompts, tok, *, max_tokens, batch, max_init_tokens,
                         k_pat, v_pat, dev):
    """Forward the calib prompts in batches; return per-layer K/V stacks
    (D lists of tensors (N, H, T, head_dim), float32 on CPU) up to max_init_tokens
    total real tokens. Balanced because the prompt order is domain round-robin."""
    sh = teacher.shape
    T, D = sh.num_recurrent_steps, sh.num_layers
    H = sh.num_key_value_heads or sh.num_attention_heads
    layers = teacher.layer_modules
    k_layers = [[] for _ in range(D)]
    v_layers = [[] for _ in range(D)]
    total = 0
    for i in range(0, len(prompts), batch):
        if total >= max_init_tokens:
            break
        chunk = prompts[i : i + batch]
        input_ids, attn = build_input_ids(tok, chunk, max_tokens, dev)
        rec = KVRecorder(layers, k_pat, v_pat)
        try:
            teacher.model(input_ids, attention_mask=attn)
        finally:
            rec.remove()
        k_grid, v_grid = rec.grid(rec.k_buf, T, D), rec.grid(rec.v_buf, T, D)
        B, S, proj = k_grid[0][0].shape
        hd = proj // H
        keep = attn.bool().reshape(-1).cpu()
        for d in range(D):
            for grid, store in ((k_grid, k_layers), (v_grid, v_layers)):
                stk = torch.stack([grid[t][d].reshape(B, S, H, hd) for t in range(T)], 0)
                # (T,B,S,H,hd) -> (N,H,T,hd) over real tokens
                stk = stk.reshape(T, B * S, H, hd)[:, keep].permute(1, 2, 0, 3).contiguous()
                store[d].append(stk)
        total += int(keep.sum())
        log(f"[capture] batch {i // batch}: +{int(keep.sum())} tokens (total {total})")
    # concat + cap
    K = [torch.cat(x, 0)[:max_init_tokens] for x in k_layers]
    V = [torch.cat(x, 0)[:max_init_tokens] for x in v_layers]
    return K, V, T, D, H, K[0].shape[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B")
    ap.add_argument("--codec", default="rmla",
                    choices=["rmla", "mla_head", "rmla_x_mla_head", "kv_quant", "cla", "reuse_loopT"],
                    help="rmla=loop-axis (default); mla_head/rmla_x_mla_head/kv_quant/cla = baselines")
    ap.add_argument("--r-k", type=int, default=64, help="rMLA: K latent dim per head")
    ap.add_argument("--r-v", type=int, default=128, help="rMLA: V latent dim per head")
    ap.add_argument("--d-c", type=int, default=0, help="mla_head: per-loop joint-KV latent dim")
    ap.add_argument("--d-joint", type=int, default=0, help="rmla_x_mla_head: shared latent dim")
    ap.add_argument("--bits", type=int, default=0, help="kv_quant: cached-scalar bit-width (8/4/3/2)")
    ap.add_argument("--cla-group", type=int, default=0, help="cla: layer-sharing group size s (reduction = s)")
    ap.add_argument("--endpoint", action="store_true",
                    help="E3 ablation: encoder reads only the final loop x_T (decoders per loop), same rank/budget")
    ap.add_argument("--init-mode", default="svd", choices=["svd", "random", "t1"],
                    help="rmla codec init for the R4 conversion-cost study: svd=teacher SVD prior "
                         "(default); random=random low-rank basis (no prior); t1=SVD fit on the "
                         "t=1 loop only (weak prior). svd-vs-random-vs-t1 measures the prior's value.")
    ap.add_argument("--n-prompts", type=int, default=255)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-init-tokens", type=int, default=8192,
                    help="cap real tokens used to fit the SVD (bounds memory/cost)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--mem-frac", type=float, default=0.9)
    ap.add_argument("--svd-device", default="cuda")
    ap.add_argument("--k-pat", default=r"(k_proj|key_proj|Wk|w_k)$")
    ap.add_argument("--v-pat", default=r"(v_proj|value_proj|Wv|w_v)$")
    ap.add_argument("--prompts-file", default="runs/data/calib/calib.jsonl")
    ap.add_argument("--domain", default="all")
    ap.add_argument("--out", default="runs/init/rk64_rv128")
    ap.add_argument("--s3", default="")
    args = ap.parse_args()

    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, dev.index or 0)

    from src.distillation.teacher import OuroTeacher
    log(f"[load] {args.model} on {dev} …")
    teacher = OuroTeacher(args.model, torch_dtype=torch.bfloat16, device_map=None)
    teacher.model.to(dev)

    prompts = fetch_prompts(args.n_prompts, args.prompts_file, args.domain)
    log(f"[prompts] {len(prompts)} calib prompts (domain={args.domain})")

    K, V, T, D, H, hd = capture_layer_stacks(
        teacher, prompts, teacher.tokenizer,
        max_tokens=args.max_tokens, batch=args.batch, max_init_tokens=args.max_init_tokens,
        k_pat=args.k_pat, v_pat=args.v_pat, dev=dev)
    N = K[0].shape[0]
    log(f"[capture] done: T={T} D={D} H={H} head_dim={hd}  N_tokens={N}")

    os.makedirs(args.out, exist_ok=True)

    if args.codec == "rmla":
        cfg = LatentKVConfig(T=T, H=H, head_dim=hd, r_k=args.r_k, r_v=args.r_v, endpoint=args.endpoint)
        log(f"[config] rmla r_k={cfg.r_k} r_v={cfg.r_v}  units={cfg.units_per_token_per_layer} "
            f"(teacher {T*2*H*hd}) -> {cfg.reduction_vs_teacher():.2f}x  init_mode={args.init_mode}")

        def _relerr_diag(m, kd, vd):
            kf = kd.to(args.svd_device, torch.float32); vf = vd.to(args.svd_device, torch.float32)
            kr, vr = m.reconstruct(kf, vf)
            rk = float((kr - kf).norm() / kf.norm().clamp_min(1e-9))
            rv = float((vr - vf).norm() / vf.norm().clamp_min(1e-9))
            return {"k": {"recon_relerr_uncentered_mean": rk},
                    "v": {"recon_relerr_uncentered_mean": rv}}

        diags = []
        for d in range(D):
            m = CrossLoopLatentKV(cfg).to(args.svd_device)
            if args.init_mode == "svd":
                diag = m.fit_svd(K[d], V[d], device=args.svd_device)
            elif args.init_mode == "t1":
                # weak prior: fit the SVD basis on the t=0 loop only (broadcast across loops),
                # i.e. the init "knows" loop-1 structure but not the later refinements.
                k1 = K[d][:, :, :1, :].expand(-1, -1, T, -1).contiguous()
                v1 = V[d][:, :, :1, :].expand(-1, -1, T, -1).contiguous()
                m.fit_svd(k1, v1, device=args.svd_device)
                diag = _relerr_diag(m, K[d], V[d])      # relerr vs the TRUE (all-loop) K/V
            else:  # random — no teacher prior; FT must learn the codec from scratch
                for ax in (m.k, m.v):
                    ax.down.data.normal_(0, ax.down.shape[-1] ** -0.5)
                    ax.up.data.normal_(0, ax.up.shape[-1] ** -0.5)
                    ax.mu.data.zero_()
                diag = _relerr_diag(m, K[d], V[d])
            diag["layer"] = d
            diags.append(diag)
            torch.save(m.cpu().state_dict(), os.path.join(args.out, f"layer_{d:02d}.pt"))
            log(f"[{args.init_mode}] layer {d:02d}: K relerr={diag['k']['recon_relerr_uncentered_mean']:.3f} "
                f"V relerr={diag['v']['recon_relerr_uncentered_mean']:.3f}")
        k_mean = sum(d["k"]["recon_relerr_uncentered_mean"] for d in diags) / D
        v_mean = sum(d["v"]["recon_relerr_uncentered_mean"] for d in diags) / D
        units, red = cfg.units_per_token_per_layer, cfg.reduction_vs_teacher()
        per_layer = diags
    elif args.codec == "cla":
        # CLA is cross-layer: each layer is a block leader (stores own K/V, identity codec) or a
        # follower (learns a per-(loop,head) map from its LEADER's K/V). reduction = group size.
        from src.rmla.baselines import BaselineConfig, build_codec, cla_leader_of
        s = args.cla_group
        assert s and s > 1, "cla needs --cla-group s>1"
        bcfg0 = BaselineConfig(codec="cla", T=T, H=H, head_dim=hd, cla_group=s)
        units, red = bcfg0.units_per_token_per_layer, bcfg0.reduction_vs_teacher()
        log(f"[config] cla group={s}  units={units} (teacher {T*2*H*hd}) -> {red:.2f}x "
            f"(leaders={(D + s - 1)//s}/{D} store KV)")
        per_layer, ks, vs = [], [], []
        for d in range(D):
            leader = cla_leader_of(d, s)
            is_leader = (d == leader)
            bcfg = BaselineConfig(codec="cla", T=T, H=H, head_dim=hd, cla_group=s,
                                  cla_is_leader=is_leader)
            m = build_codec(bcfg).to(args.svd_device)
            diag = m.fit_from_leader(K[leader], V[leader], K[d], V[d], device=args.svd_device)
            kr, vr = m.reconstruct(K[leader].to(args.svd_device, torch.float32),
                                   V[leader].to(args.svd_device, torch.float32))
            kref = K[d].to(kr); vref = V[d].to(vr)
            rk = float((kr - kref).norm() / kref.norm().clamp_min(1e-9))
            rv = float((vr - vref).norm() / vref.norm().clamp_min(1e-9))
            ks.append(rk); vs.append(rv)
            per_layer.append({"layer": d, "leader": leader, "is_leader": is_leader,
                              "energy_captured_mean": diag["energy_captured_mean"],
                              "relerr_K": rk, "relerr_V": rv})
            torch.save(m.cpu().state_dict(), os.path.join(args.out, f"layer_{d:02d}.pt"))
            log(f"[fit] layer {d:02d} ({'leader' if is_leader else f'->L{leader}'}): "
                f"K relerr={rk:.3f} V relerr={rv:.3f}")
        k_mean, v_mean = sum(ks) / D, sum(vs) / D
    else:
        from src.rmla.baselines import BaselineConfig, build_codec
        bcfg = BaselineConfig(codec=args.codec, T=T, H=H, head_dim=hd,
                              d_c=args.d_c, d_joint=args.d_joint, bits=args.bits)
        units, red = bcfg.units_per_token_per_layer, bcfg.reduction_vs_teacher()
        log(f"[config] {args.codec} d_c={args.d_c} d_joint={args.d_joint} bits={args.bits}  units={units} "
            f"(teacher {T*2*H*hd}) -> {red:.2f}x")
        per_layer, ks, vs = [], [], []
        for d in range(D):
            # fit_svd uses copy_ (keeps params on the module's device), so move the
            # codec onto the SVD device before fit+reconstruct, then back to CPU to save.
            m = build_codec(bcfg).to(args.svd_device)
            diag = m.fit_svd(K[d], V[d], device=args.svd_device)
            kr, vr = m.reconstruct(K[d].to(args.svd_device, torch.float32),
                                   V[d].to(args.svd_device, torch.float32))
            kref = K[d].to(kr); vref = V[d].to(vr)
            rk = float((kr - kref).norm() / kref.norm().clamp_min(1e-9))
            rv = float((vr - vref).norm() / vref.norm().clamp_min(1e-9))
            ks.append(rk); vs.append(rv)
            per_layer.append({"layer": d, "energy_captured_mean": diag["energy_captured_mean"],
                              "relerr_K": rk, "relerr_V": rv})
            torch.save(m.cpu().state_dict(), os.path.join(args.out, f"layer_{d:02d}.pt"))
            log(f"[fit] layer {d:02d}: K relerr={rk:.3f} V relerr={rv:.3f} E={diag['energy_captured_mean']:.3f}")
        k_mean, v_mean = sum(ks) / D, sum(vs) / D

    cfg_save = {**vars(args), "codec": args.codec}
    summary = {
        "model": args.model, "config": cfg_save,
        "geometry": {"T": T, "D": D, "H": H, "head_dim": hd},
        "n_init_tokens": N,
        "units_per_token_per_layer": units,
        "reduction_vs_teacher": red,
        "recon_relerr_K_layermean": k_mean,
        "recon_relerr_V_layermean": v_mean,
        "per_layer": per_layer,
    }
    with open(os.path.join(args.out, "init_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    log(f"\n[done] {args.codec} init written to {args.out}")
    log(f"  layer-mean reconstruction relerr: K={k_mean:.3f}  V={v_mean:.3f}  ({red:.2f}x KV)")

    if args.s3:
        log(f"[s3] syncing init -> {args.s3}")
        subprocess.run(["aws", "s3", "sync", args.out, args.s3], check=False)


if __name__ == "__main__":
    main()

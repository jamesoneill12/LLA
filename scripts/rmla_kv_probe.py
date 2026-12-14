"""rMLA cross-loop KV redundancy probe  (branch jon/rmla).

MEASUREMENT ONLY — no training, no weight changes. This script answers the
go/no-go question for the "cross-loop MLA" idea (see docs/rmla_idea.md):

  In a weight-tied looped LM (Ouro / Universal Transformer), the KV cache is
  indexed by (loop t, layer d, token). Are the per-loop keys/values
  K_1..K_T (and V_1..V_T) of the *same token/layer* low-rank enough that a
  single small latent c (up-projected per loop) can reconstruct them — i.e.
  is a ~T x KV-cache reduction achievable?

It captures K_t, V_t (PRE-RoPE content projections — the right object for an
MLA-style latent, since RoPE is a per-position rotation shared across loops)
for every (loop, layer) over a batch of real prompt tokens, then computes:

  1. SVD spectrum of the stacked-across-loops matrix  M in R^{N x (T*d_head)}
     per (layer, head): rank r needed for 90/95/99% energy, as a fraction of
     T*d_head  ->  the achievable cache compression.
  2. Diminishing-delta check: mean ||k_{t+1}-k_t|| / ||k_t|| per loop step
     -> validates the additive / progressive-code premise.
  3. "K_T in span(K_1..K_{T-1})": linear-regression R^2 of the last loop on
     the earlier ones -> how predictable later loops are.
  4. Crude no-learning baselines: reuse loop-1 (or loop-T) KV for ALL loops,
     report relative reconstruction error -> bounds the headroom before any
     latent is even learned.

K and V are analysed SEPARATELY (different statistics / roles).

Usage:
    uv run python scripts/rmla_kv_probe.py --discover         # print layer-0 submodule tree
    uv run python scripts/rmla_kv_probe.py --n-prompts 8 --max-tokens 256 \
        --device cuda:0 --mem-frac 0.2 \
        --out runs/kv_probe.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import torch

# repo root on path so `src...` imports resolve when run via uv
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def log(msg: str) -> None:
    print(msg, flush=True)


def _load_local_prompts(path: str, n: int, domain: str | None) -> list[str]:
    """Read a local {prompt, domain} JSONL (e.g. the calib set).

    domain in {math, code, science}: filter to that domain (preserve order).
    domain in {None, "all"}: round-robin interleave across the domains present so
    the returned slice of size n stays domain-balanced rather than taking one block.
    """
    by_dom: dict[str, list[str]] = {}
    order: list[str] = []
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            rec = json.loads(ln)
            p = rec.get("prompt")
            if not (isinstance(p, str) and p.strip()):
                continue
            dom = rec.get("domain", "unknown")
            by_dom.setdefault(dom, []).append(p.strip())
            order.append(dom)

    if domain and domain != "all":
        return by_dom.get(domain, [])[:n]
    # round-robin across domains for a balanced sample
    doms = sorted(by_dom)
    iters = {d: iter(by_dom[d]) for d in doms}
    out: list[str] = []
    while len(out) < n and iters:
        for d in list(iters):
            try:
                out.append(next(iters[d]))
            except StopIteration:
                del iters[d]
            if len(out) >= n:
                break
    return out


def fetch_prompts(n: int, prompts_file: str | None = None,
                  domain: str | None = None) -> list[str]:
    """Read up to n prompts from a local JSONL file."""
    if not prompts_file:
        raise ValueError("Supply a local prompts JSONL file.")
    prompts = _load_local_prompts(prompts_file, n, domain)
    if not prompts:
        raise ValueError(f"No prompts in {prompts_file} for domain={domain!r}.")
    return prompts


def build_input_ids(tok, prompts: list[str], max_tokens: int, device):
    """Chat-template each prompt (matching how the teacher is actually run),
    pad to a common length, return (input_ids, attention_mask)."""
    seqs = []
    for p in prompts:
        msgs = [{"role": "user", "content": p}]
        try:
            ids = tok.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True
            )
        except Exception:  # noqa: BLE001
            ids = tok(p).input_ids
        seqs.append(ids[:max_tokens])

    maxlen = max(len(s) for s in seqs)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    input_ids, attn = [], []
    for s in seqs:
        npad = maxlen - len(s)
        # left-pad so the real tokens align at the right (decoder convention)
        input_ids.append([pad_id] * npad + s)
        attn.append([0] * npad + [1] * len(s))
    return (
        torch.tensor(input_ids, device=device),
        torch.tensor(attn, device=device),
    )


# ── KV capture ────────────────────────────────────────────────────────────────


class KVRecorder:
    """Hooks the K and V projection submodule of each decoder layer.

    Each hooked module fires once per layer per loop in execution order, so the
    flat buffer reshapes to a (T, D) grid exactly like LoopHookRecorder.
    """

    def __init__(self, layers, k_pat: str, v_pat: str):
        self.k_buf: list[torch.Tensor] = []
        self.v_buf: list[torch.Tensor] = []
        self.handles = []
        self.k_mods, self.v_mods = [], []
        for li, layer in enumerate(layers):
            km = self._find_one(layer, k_pat)
            vm = self._find_one(layer, v_pat)
            self.k_mods.append(km)
            self.v_mods.append(vm)
            self.handles.append(km.register_forward_hook(self._mk(self.k_buf)))
            self.handles.append(vm.register_forward_hook(self._mk(self.v_buf)))

    @staticmethod
    def _find_one(layer, pat: str):
        matches = [(n, m) for n, m in layer.named_modules() if re.search(pat, n)]
        if not matches:
            raise RuntimeError(
                f"no submodule matching /{pat}/ in layer; "
                f"available: {[n for n, _ in layer.named_modules() if n]}"
            )
        # shortest name = closest to the projection itself
        matches.sort(key=lambda nm: len(nm[0]))
        return matches[0][1]

    @staticmethod
    def _mk(buf):
        def hook(module, args, output):
            t = output if isinstance(output, torch.Tensor) else output[0]
            buf.append(t.detach().to("cpu", torch.float32))
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def grid(self, buf, T, D):
        if len(buf) != T * D:
            raise RuntimeError(
                f"expected T*D={T*D} fires, got {len(buf)} "
                f"(early exit not disabled? wrong T/D?)"
            )
        return [[buf[t * D + d] for d in range(D)] for t in range(T)]


# ── analysis ────────────────────────────────────────────────────────────────

# Device for the per-head SVD / lstsq. These dominate the probe's runtime; on CPU
# they thrash (and leave the H200 idle), so default to GPU — an N×512 svdvals +
# an N×385 lstsq are milliseconds there. Set from --svd-device in main().
_SVD_DEV = torch.device("cpu")


def subsample_keep(attn_mask, max_tokens: int | None, seed: int = 0):
    """Flat boolean keep-mask of real (non-pad) positions, optionally subsampled
    to at most `max_tokens` of them (deterministic). The SVD spectrum / Δ-decay /
    R² are statistics over tokens; a few thousand tokens estimate them stably, so
    capping bounds the (CPU, O(N·d²)) SVD cost on long-context domains like code."""
    keep = attn_mask.bool().reshape(-1).cpu()
    if max_tokens is None:
        return keep
    idx = keep.nonzero(as_tuple=True)[0]
    if idx.numel() <= max_tokens:
        return keep
    g = torch.Generator().manual_seed(seed)
    pick = idx[torch.randperm(idx.numel(), generator=g)[:max_tokens]]
    out = torch.zeros_like(keep)
    out[pick] = True
    return out


def analyse_kv(grid, T, D, n_heads, head_dim, keep, label):
    """grid[t][d]: (B, S, n_heads*head_dim) pre-RoPE projection (float32, cpu).
    `keep`: flat boolean mask over (B*S) selecting the tokens to analyse.

    Returns per-layer stats aggregated over heads + a layer-mean summary.
    """
    B, S, _ = grid[0][0].shape
    # accept either a flat keep-mask (B*S,) or a 2D attention mask (B,S)
    keep = keep.bool().reshape(-1).cpu()

    per_layer = []
    for d in range(D):
        # stack loops -> (T, B, S, n_heads, head_dim)
        stk = torch.stack([grid[t][d].reshape(B, S, n_heads, head_dim) for t in range(T)], 0)
        # energy/spectrum/deltas aggregated across heads
        ev90 = ev95 = ev99 = 0.0
        delta = [0.0] * (T - 1)
        r2_last = 0.0
        reuse_first = 0.0
        reuse_last = 0.0
        for h in range(n_heads):
            # M: (N_tokens, T*head_dim) — stack of per-loop key/val for each token
            mh = stk[:, :, :, h, :].reshape(T, B * S, head_dim)[:, keep, :]  # (T, N, hd)
            mh = mh.to(_SVD_DEV)
            N = mh.shape[1]
            M = mh.permute(1, 0, 2).reshape(N, T * head_dim)  # (N, T*hd)
            M = M - M.mean(0, keepdim=True)
            # SVD spectrum
            try:
                sv = torch.linalg.svdvals(M)
            except Exception:  # noqa: BLE001
                sv = torch.linalg.svdvals(M.double()).float()
            energy = torch.cumsum(sv**2, 0) / (sv**2).sum().clamp_min(1e-12)
            full = T * head_dim
            ev90 += (int((energy < 0.90).sum()) + 1) / full
            ev95 += (int((energy < 0.95).sum()) + 1) / full
            ev99 += (int((energy < 0.99).sum()) + 1) / full
            # diminishing deltas: ||k_{t+1}-k_t|| / ||k_t||
            for t in range(T - 1):
                num = (mh[t + 1] - mh[t]).norm(dim=-1)
                den = mh[t].norm(dim=-1).clamp_min(1e-12)
                delta[t] += float((num / den).mean())
            # R^2 of last loop predicted from earlier loops (least squares)
            X = mh[: T - 1].permute(1, 0, 2).reshape(N, (T - 1) * head_dim)
            Y = mh[T - 1]  # (N, hd)
            Xc = torch.cat([X, torch.ones(N, 1, device=mh.device)], 1)
            try:
                sol = torch.linalg.lstsq(Xc, Y).solution
            except Exception:  # noqa: BLE001
                # CUDA lstsq (gels) needs full rank; fall back to normal equations
                XtX = Xc.T @ Xc
                XtX.diagonal().add_(1e-4 * XtX.diagonal().mean())
                sol = torch.linalg.solve(XtX, Xc.T @ Y)
            resid = Y - Xc @ sol
            ss_res = (resid**2).sum()
            ss_tot = ((Y - Y.mean(0)) ** 2).sum().clamp_min(1e-12)
            r2_last += float(1 - ss_res / ss_tot)
            # crude reuse baselines: relative recon error reusing one loop for all
            def rel_err(ref_idx):
                ref = mh[ref_idx]
                num = sum((mh[t] - ref).norm() for t in range(T))
                den = sum(mh[t].norm() for t in range(T)).clamp_min(1e-12)
                return float(num / den)
            reuse_first += rel_err(0)
            reuse_last += rel_err(T - 1)

        nh = float(n_heads)
        per_layer.append({
            "layer": d,
            "rank_frac_90": ev90 / nh,
            "rank_frac_95": ev95 / nh,
            "rank_frac_99": ev99 / nh,
            "delta_ratio_per_step": [x / nh for x in delta],
            "r2_last_from_earlier": r2_last / nh,
            "reuse_loop1_relerr": reuse_first / nh,
            "reuse_loopT_relerr": reuse_last / nh,
        })

    def mean(key):
        vals = [pl[key] for pl in per_layer]
        if isinstance(vals[0], list):
            return [sum(v[i] for v in vals) / len(vals) for i in range(len(vals[0]))]
        return sum(vals) / len(vals)

    summary = {
        "label": label,
        "rank_frac_90": mean("rank_frac_90"),
        "rank_frac_95": mean("rank_frac_95"),
        "rank_frac_99": mean("rank_frac_99"),
        "delta_ratio_per_step": mean("delta_ratio_per_step"),
        "r2_last_from_earlier": mean("r2_last_from_earlier"),
        "reuse_loop1_relerr": mean("reuse_loop1_relerr"),
        "reuse_loopT_relerr": mean("reuse_loopT_relerr"),
        "implied_cache_reduction_at95": 1.0 / max(mean("rank_frac_95"), 1e-6),
    }
    return summary, per_layer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B")
    ap.add_argument("--n-prompts", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--mem-frac", type=float, default=0.2,
                    help="cap process GPU memory as a fraction of total (safety vs trace-gen)")
    ap.add_argument("--discover", action="store_true",
                    help="just print layer-0 submodule tree and exit")
    ap.add_argument("--k-pat", default=r"(k_proj|key_proj|Wk|w_k)$")
    ap.add_argument("--v-pat", default=r"(v_proj|value_proj|Wv|w_v)$")
    ap.add_argument("--prompts-file", default=None,
                    help="local {prompt,domain} JSONL (e.g. calib.jsonl)")
    ap.add_argument("--domain", default=None,
                    help="filter prompts-file to math|code|science|all (default all/balanced)")
    ap.add_argument("--max-analysis-tokens", type=int, default=8192,
                    help="cap tokens fed to the SVD analysis (bounds cost; 0=all)")
    ap.add_argument("--svd-device", default="cuda",
                    help="device for the per-head SVD/lstsq (cuda recommended; cpu thrashes)")
    ap.add_argument("--out", default="runs/kv_probe.json")
    args = ap.parse_args()

    global _SVD_DEV
    _SVD_DEV = torch.device(args.svd_device)

    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, dev.index or 0)

    from src.distillation.teacher import OuroTeacher

    log(f"[load] {args.model} on {dev} (mem_frac={args.mem_frac}) …")
    teacher = OuroTeacher(args.model, torch_dtype=torch.bfloat16, device_map=None)
    teacher.model.to(dev)
    sh = teacher.shape
    T, D = sh.num_recurrent_steps, sh.num_layers
    n_heads = sh.num_key_value_heads or sh.num_attention_heads
    head_dim = sh.hidden_size // sh.num_attention_heads
    log(f"[shape] T={T} D={D} hidden={sh.hidden_size} "
        f"attn_heads={sh.num_attention_heads} kv_heads={sh.num_key_value_heads} "
        f"head_dim={head_dim}  notes={sh.notes}")

    layers = teacher.layer_modules
    if args.discover:
        log("\n[discover] layer-0 submodules (name : type):")
        for n, m in layers[0].named_modules():
            if n:
                shape = getattr(getattr(m, "weight", None), "shape", None)
                log(f"   {n:40s} {type(m).__name__:24s} {tuple(shape) if shape else ''}")
        return

    prompts = fetch_prompts(args.n_prompts, args.prompts_file, args.domain)
    log(f"[prompts] using {len(prompts)} prompts "
        f"(file={args.prompts_file or 'v5pool'} domain={args.domain or 'all'}); first 60 chars: "
        f"{[p[:60] for p in prompts[:3]]} …")
    input_ids, attn = build_input_ids(teacher.tokenizer, prompts, args.max_tokens, dev)
    log(f"[input] input_ids={tuple(input_ids.shape)} real_tokens={int(attn.sum())}")

    rec = KVRecorder(layers, args.k_pat, args.v_pat)
    log(f"[hooks] K mod=/{args.k_pat}/  V mod=/{args.v_pat}/  on {len(layers)} layers")
    try:
        with torch.no_grad():
            teacher.model(input_ids, attention_mask=attn)
    finally:
        rec.remove()

    k_grid = rec.grid(rec.k_buf, T, D)
    v_grid = rec.grid(rec.v_buf, T, D)
    proj_out = k_grid[0][0].shape[-1]
    log(f"[capture] k_proj out_dim={proj_out} -> inferred kv_heads*head_dim; "
        f"using n_heads={n_heads}, head_dim={proj_out // n_heads}")
    head_dim = proj_out // n_heads  # trust the actual projection width

    cap = args.max_analysis_tokens or None
    keep = subsample_keep(attn, cap)
    n_analysis = int(keep.sum())
    log(f"[analysis] using {n_analysis} of {int(attn.sum())} real tokens "
        f"(cap={cap}) for the SVD/Δ/R² statistics")
    k_sum, k_layers = analyse_kv(k_grid, T, D, n_heads, head_dim, keep, "K")
    v_sum, v_layers = analyse_kv(v_grid, T, D, n_heads, head_dim, keep, "V")

    result = {
        "model": args.model,
        "T": T, "D": D, "n_kv_heads": n_heads, "head_dim": head_dim,
        "prompts_file": args.prompts_file, "domain": args.domain or "all",
        "n_prompts": len(prompts), "max_tokens": args.max_tokens,
        "real_tokens": int(attn.sum()), "analysis_tokens": n_analysis,
        "K": {"summary": k_sum, "per_layer": k_layers},
        "V": {"summary": v_sum, "per_layer": v_layers},
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    # ── readable verdict ─────────────────────────────────────────────────────
    def report(s):
        log(f"\n=== {s['label']} (cross-loop, layer-mean over D={D}) ===")
        log(f"  rank fraction for 90/95/99% energy : "
            f"{s['rank_frac_90']:.3f} / {s['rank_frac_95']:.3f} / {s['rank_frac_99']:.3f}")
        log(f"    -> implied KV-cache reduction @95% : {s['implied_cache_reduction_at95']:.2f}x "
            f"(T={T} is the ceiling)")
        log(f"  delta ratio ||k_t+1-k_t||/||k_t||  : "
            f"{[round(x,3) for x in s['delta_ratio_per_step']]}  (want decreasing)")
        log(f"  R^2 last-loop from earlier loops   : {s['r2_last_from_earlier']:.3f}")
        log(f"  reuse-loop1 / reuse-loopT relerr   : "
            f"{s['reuse_loop1_relerr']:.3f} / {s['reuse_loopT_relerr']:.3f}")

    report(k_sum)
    report(v_sum)
    log(f"\n[done] full per-layer JSON -> {args.out}")


if __name__ == "__main__":
    main()

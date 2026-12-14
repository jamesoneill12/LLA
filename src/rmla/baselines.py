"""Iso-cache learned KV-compression baselines for the rMLA comparison (branch jon/rmla).

STEP 7: the decisive experiment. rMLA compresses the LOOP axis (one latent per
(token,layer,head) shared across the T loops). The competitors compress other axes at
the SAME cache budget; if rMLA only ties them, the loop-axis framing is decoration. Each
baseline is a drop-in codec with the IDENTICAL interface as `CrossLoopLatentKV`
(`reconstruct(k_loops, v_loops)` on (N,H,T,hd) → (N,H,T,hd), `fit_svd`, nn.Module), so
`scripts/train_rmla.py` trains it through the EXACT same recipe (KL + per-loop attn deep
supervision, same data) — only the codec architecture differs.

Implemented:
  - HeadLatentKV ("mla_head"): the critical competitor. Standard DeepSeek-MLA ported to the
    looped model: PER LOOP, a single low-rank latent shared across heads, jointly for K and
    V (one c_KV per loop, both up-projected from it). Keeps the loop axis uncompressed.
    Cache = T * d_c units/token/layer.  iso-cache: d_c = (r_k+r_v)*H / T.
  - JointLoopHeadLatentKV ("rmla_x_mla_head"): OUR 2D composition. ONE latent per
    (token,layer) shared across BOTH loops and heads (and K/V). Cache = d_joint.
    iso-cache: d_joint = (r_k+r_v)*H.

Both cache the PRE-RoPE content latent (RoPE is re-applied by the model after the swap, as
in src/rmla/swap.py). d_rope decoupling is folded into d_c (no separate path) — this if
anything FAVORS the head baseline (all budget is content latent), making the comparison
conservative for rMLA.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor


@dataclasses.dataclass(frozen=True)
class BaselineConfig:
    codec: str            # "mla_head" | "rmla_x_mla_head" | "kv_quant"
    T: int
    H: int
    head_dim: int
    d_c: int = 0          # mla_head: per-loop joint-KV latent
    d_joint: int = 0      # rmla_x_mla_head: single shared latent
    bits: int = 0         # kv_quant: cached-scalar precision (8/4/3/2); teacher = 16
    cla_group: int = 0    # cla: layer-sharing group size s (reduction = s)
    cla_is_leader: bool = False  # cla: this physical layer stores KV (vs reconstructs from leader)

    @property
    def units_per_token_per_layer(self) -> int:
        if self.codec == "reuse_loopT":
            # blunt loop-collapse baseline: cache ONE loop's K/V, reuse for all T → reduction T.
            return 2 * self.H * self.head_dim
        if self.codec == "mla_head":
            return self.T * self.d_c
        if self.codec == "rmla_x_mla_head":
            return self.d_joint
        if self.codec == "kv_quant":
            # precision axis: the unit COUNT is unchanged — the saving is in bits/unit.
            return self.T * 2 * self.H * self.head_dim
        if self.codec == "cla":
            # layer axis: leaders store full per-loop K/V, followers store nothing → the
            # group of `s` layers averages to (T*2*H*hd)/s units/token/layer.
            return max(1, round(self.T * 2 * self.H * self.head_dim / self.cla_group))
        raise ValueError(self.codec)

    def reduction_vs_teacher(self) -> float:
        if self.codec == "kv_quant":
            # bytes/token: teacher 16-bit vs quantized `bits`-bit, same unit count.
            return 16.0 / self.bits
        if self.codec == "cla":
            return float(self.cla_group)   # layer-sharing factor = reduction
        teacher = self.T * 2 * self.H * self.head_dim
        return teacher / self.units_per_token_per_layer


def _svd_lowrank(X: Tensor, r: int):
    """Top-r PCA of rows of X (N,D): returns (mu (D,), basis V_r (D,r)). fp32.
    If r exceeds the available singular vectors (rank <= min(N,D)), the basis is
    zero-padded to r columns (extra latent dims unused) so the param shape is exact —
    requires n_calib_tokens >= r for a non-degenerate fit (the init uses ~8192)."""
    mu = X.mean(0)
    U, S, Vh = torch.linalg.svd(X - mu, full_matrices=False)
    k = min(r, Vh.shape[0])
    Vr = Vh[:k].T.contiguous()                      # (D, k)
    if k < r:
        Vr = torch.cat([Vr, Vr.new_zeros(Vr.shape[0], r - k)], dim=1)
    energy = (S[:r] ** 2).sum() / (S ** 2).sum().clamp_min(1e-12)
    return mu, Vr, float(energy)


class HeadLatentKV(nn.Module):
    """mla_head: per-loop joint-K/V low-rank-across-heads latent. Cache T*d_c."""

    def __init__(self, cfg: BaselineConfig):
        super().__init__()
        self.cfg = cfg
        self.T, self.H, self.hd, self.dc = cfg.T, cfg.H, cfg.head_dim, cfg.d_c
        din = 2 * self.H * self.hd                  # [K|V] over all heads
        self.down = nn.Parameter(torch.zeros(self.T, din, self.dc))   # per-loop encode
        self.up = nn.Parameter(torch.zeros(self.T, din, self.dc))     # per-loop decode
        self.mu = nn.Parameter(torch.zeros(self.T, din))

    def _flat(self, ks, vs):   # (N,H,T,hd)->per-loop (T,N,2*H*hd)
        N = ks.shape[0]
        k = ks.permute(2, 0, 1, 3).reshape(self.T, N, self.H * self.hd)
        v = vs.permute(2, 0, 1, 3).reshape(self.T, N, self.H * self.hd)
        return torch.cat([k, v], dim=-1)            # (T,N,2*H*hd)

    def reconstruct(self, k_loops: Tensor, v_loops: Tensor):
        N = k_loops.shape[0]
        x = self._flat(k_loops, v_loops)            # (T,N,din)
        khat = torch.empty_like(k_loops); vhat = torch.empty_like(v_loops)
        Hhd = self.H * self.hd
        for t in range(self.T):
            c = (x[t] - self.mu[t]) @ self.down[t]          # (N,dc)
            xt = c @ self.up[t].T + self.mu[t]              # (N,din)
            kt, vt = xt[:, :Hhd], xt[:, Hhd:]
            khat[:, :, t, :] = kt.reshape(N, self.H, self.hd)
            vhat[:, :, t, :] = vt.reshape(N, self.H, self.hd)
        return khat, vhat

    @torch.no_grad()
    def fit_svd(self, k_stack: Tensor, v_stack: Tensor, *, device: Optional[str] = None):
        dev = torch.device(device) if device else k_stack.device
        x = self._flat(k_stack.to(dev, torch.float32), v_stack.to(dev, torch.float32))
        energies = []
        for t in range(self.T):
            mu, Vr, e = _svd_lowrank(x[t], self.dc)
            self.mu[t].copy_(mu.to(self.mu.dtype))
            self.down[t].copy_(Vr.to(self.down.dtype))
            self.up[t].copy_(Vr.to(self.up.dtype))
            energies.append(e)
        return {"energy_captured_mean": sum(energies) / self.T, "codec": "mla_head"}


class JointLoopHeadLatentKV(nn.Module):
    """rmla_x_mla_head: ONE latent shared across loops, heads, K/V. Cache d_joint."""

    def __init__(self, cfg: BaselineConfig):
        super().__init__()
        self.cfg = cfg
        self.T, self.H, self.hd, self.dj = cfg.T, cfg.H, cfg.head_dim, cfg.d_joint
        self.din = self.T * 2 * self.H * self.hd
        self.down = nn.Parameter(torch.zeros(self.din, self.dj))
        self.up = nn.Parameter(torch.zeros(self.din, self.dj))
        self.mu = nn.Parameter(torch.zeros(self.din))

    def _flat(self, ks, vs):   # (N,H,T,hd) -> (N, T*2*H*hd) canonical [t,{k,v},h,hd]
        N = ks.shape[0]
        k = ks.permute(0, 2, 1, 3)   # (N,T,H,hd)
        v = vs.permute(0, 2, 1, 3)
        x = torch.stack([k, v], dim=2)          # (N,T,2,H,hd)
        return x.reshape(N, self.din)

    def reconstruct(self, k_loops: Tensor, v_loops: Tensor):
        N = k_loops.shape[0]
        x = self._flat(k_loops, v_loops)
        c = (x - self.mu) @ self.down
        xr = (c @ self.up.T + self.mu).reshape(N, self.T, 2, self.H, self.hd)
        khat = xr[:, :, 0].permute(0, 2, 1, 3).contiguous()   # (N,H,T,hd)
        vhat = xr[:, :, 1].permute(0, 2, 1, 3).contiguous()
        return khat, vhat

    @torch.no_grad()
    def fit_svd(self, k_stack: Tensor, v_stack: Tensor, *, device: Optional[str] = None):
        dev = torch.device(device) if device else k_stack.device
        x = self._flat(k_stack.to(dev, torch.float32), v_stack.to(dev, torch.float32))
        mu, Vr, e = _svd_lowrank(x, self.dj)
        self.mu.copy_(mu.to(self.mu.dtype))
        self.down.copy_(Vr.to(self.down.dtype))
        self.up.copy_(Vr.to(self.up.dtype))
        return {"energy_captured_mean": e, "codec": "rmla_x_mla_head"}


class ReuseLoopKV(nn.Module):
    """reuse_loopT: the blunt zero-parameter loop-collapse baseline (Fable's reviewer-ask).

    Cache ONLY the final loop's per-(token,head) K/V and reuse it for every loop — no low-rank
    codec, no training, T× reduction for free. This is the "do the stupid thing" control for
    LLA: with cross-loop cosines of 0.8-1.0 one might hope reusing the endpoint suffices, but the
    early loops (loop-1 cosine-to-final 0.81 K / 0.58 V) differ, so this should degrade downstream
    while LLA's low-rank trajectory codec (same cache budget at T×) does not. Iso-budget with
    LLA-4× at T=4 (both cache 2·H·hd = (r_k+r_v)·H units/token/layer)."""

    def __init__(self, cfg: BaselineConfig):
        super().__init__()
        self.cfg = cfg

    def reconstruct(self, k_loops: Tensor, v_loops: Tensor):
        # broadcast the last loop (t=T-1) across all T loop slots.
        khat = k_loops[:, :, -1:, :].expand_as(k_loops).contiguous()
        vhat = v_loops[:, :, -1:, :].expand_as(v_loops).contiguous()
        return khat, vhat

    @torch.no_grad()
    def fit_svd(self, k_stack: Tensor, v_stack: Tensor, *, device: Optional[str] = None):
        # nothing to fit (training-free, zero-param).
        return {"energy_captured_mean": 1.0, "codec": "reuse_loopT"}


class QuantKV(nn.Module):
    """kv_quant: per-token symmetric absmax b-bit fake-quant of the pre-RoPE K/V.

    The strongest TRAINING-FREE competitor (KIVI/KVQuant family): it answers the
    reviewer's "why not just quantize the cache?" and composes with rMLA. INFERENCE-ONLY
    — no learned params, no fine-tune. The unit COUNT is the teacher's (T·2·H·hd); the
    saving is precision (16-bit → `bits`-bit ⇒ cache reduction 16/bits). The scale is
    per (token, loop, head) over head_dim, so it's online/causal-safe: each token is
    quantized from its OWN stats, never a calibration pass over future tokens. Quantizes
    the same pre-RoPE content the other codecs cache (RoPE re-applied after the swap),
    keeping the harness identical across methods."""

    def __init__(self, cfg: BaselineConfig):
        super().__init__()
        self.cfg = cfg
        self.bits = cfg.bits

    def _q(self, x: Tensor) -> Tensor:                  # (N,H,T,hd) -> fake-quantized
        qmax = 2 ** (self.bits - 1) - 1
        scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
        return (x / scale).round().clamp(-qmax, qmax) * scale

    def reconstruct(self, k_loops: Tensor, v_loops: Tensor):
        return self._q(k_loops), self._q(v_loops)

    @torch.no_grad()
    def fit_svd(self, k_stack: Tensor, v_stack: Tensor, *, device: Optional[str] = None):
        # nothing to fit (inference-only); "energy" is not meaningful for quant.
        return {"energy_captured_mean": 1.0, "codec": "kv_quant", "bits": self.bits}


class CrossLayerCLA(nn.Module):
    """cla: layer-axis KV sharing (Cross-Layer Attention, the published layer-axis analogue).

    Physical layers are grouped in contiguous blocks of `cla_group=s`; the block LEADER stores
    its full per-loop K/V, the s−1 FOLLOWERS store nothing and reconstruct their per-loop K/V
    from the LEADER's via a learned per-(loop,head) linear map (a fair *post-hoc* CLA: closed-form
    least-squares init from frozen-teacher K/V + KL distill, same regime as rMLA). Cache = one
    layer's K/V per group → reduction s.

    IMPORTANT — cross-layer contract: `reconstruct(k_in, v_in)` is fed, by the swap/train loop,
    the LEADER layer's K/V when this codec is a follower, or this layer's OWN K/V when it is a
    leader (leader_of[d] = (d // s) * s). The codec itself is leader/follower-agnostic about
    *where* the input came from — it only maps. Maps are per-head block-diagonal (hd×hd per head
    per loop): K̂[n,h,t] = K_leader[n,h,t] @ Wk[t,h] + bk[t,h]."""

    def __init__(self, cfg: BaselineConfig):
        super().__init__()
        self.cfg = cfg
        self.is_leader = cfg.cla_is_leader
        self.T, self.H, self.hd = cfg.T, cfg.H, cfg.head_dim
        if not self.is_leader:
            self.Wk = nn.Parameter(torch.zeros(self.T, self.H, self.hd, self.hd))
            self.Wv = nn.Parameter(torch.zeros(self.T, self.H, self.hd, self.hd))
            self.bk = nn.Parameter(torch.zeros(self.T, self.H, self.hd))
            self.bv = nn.Parameter(torch.zeros(self.T, self.H, self.hd))

    def _map(self, x, W, b):                    # x:(N,H,T,hd) W:(T,H,hd,hd) b:(T,H,hd)
        y = torch.einsum("nhtd,thde->nhte", x, W)
        return y + b.permute(1, 0, 2).unsqueeze(0)   # (1,H,T,hd)

    def reconstruct(self, k_in: Tensor, v_in: Tensor):
        if self.is_leader:
            return k_in, v_in                   # leader: store own K/V unchanged
        return self._map(k_in, self.Wk, self.bk), self._map(v_in, self.Wv, self.bv)

    @torch.no_grad()
    def fit_from_leader(self, leader_k: Tensor, leader_v: Tensor,
                        own_k: Tensor, own_v: Tensor, *, device: Optional[str] = None):
        """Least-squares init of the per-(loop,head) maps so leader K/V best reconstruct THIS
        layer's K/V on the calib set. Stacks are (N,H,T,hd). Leaders are a no-op (identity)."""
        if self.is_leader:
            return {"energy_captured_mean": 1.0, "codec": "cla", "role": "leader"}
        dev = torch.device(device) if device else leader_k.device
        rels = []
        for (W, b, src, tgt) in ((self.Wk, self.bk, leader_k, own_k),
                                 (self.Wv, self.bv, leader_v, own_v)):
            src = src.to(dev, torch.float32); tgt = tgt.to(dev, torch.float32)
            for t in range(self.T):
                for h in range(self.H):
                    X = src[:, h, t, :]; Y = tgt[:, h, t, :]      # (N,hd)
                    Xa = torch.cat([X, torch.ones_like(X[:, :1])], dim=1)  # bias col
                    sol = torch.linalg.lstsq(Xa, Y).solution             # (hd+1, hd)
                    W[t, h].copy_(sol[:-1].to(W.dtype))
                    b[t, h].copy_(sol[-1].to(b.dtype))
                    rels.append(float((Xa @ sol - Y).norm() / Y.norm().clamp_min(1e-9)))
        return {"energy_captured_mean": 1.0 - sum(rels) / len(rels),
                "codec": "cla", "role": "follower"}


def cla_leader_of(d: int, group: int) -> int:
    """Physical layer d's leader layer index (contiguous blocks of `group`)."""
    return (d // group) * group


def build_codec(cfg: BaselineConfig) -> nn.Module:
    return {"mla_head": HeadLatentKV,
            "rmla_x_mla_head": JointLoopHeadLatentKV,
            "kv_quant": QuantKV,
            "reuse_loopT": ReuseLoopKV,
            "cla": CrossLayerCLA}[cfg.codec](cfg)


def load_codecs(init_dir: str, dev):
    """Codec-aware loader (used by scripts/train_rmla.py). Dispatches on the
    `codec` field of init_summary.json: absent/"rmla" → CrossLoopLatentKV (loop-axis
    rMLA), else the matching baseline codec. Returns (codecs, summary)."""
    import json
    import os
    summary = json.load(open(os.path.join(init_dir, "init_summary.json")))
    g, c = summary["geometry"], summary["config"]
    codec = c.get("codec", "rmla")
    if codec == "rmla":
        from src.rmla.latent_kv import CrossLoopLatentKV, LatentKVConfig
        cfg = LatentKVConfig(T=g["T"], H=g["H"], head_dim=g["head_dim"],
                             r_k=c["r_k"], r_v=c["r_v"],
                             decoder=c.get("decoder", "linear"),
                             decoder_hidden=c.get("decoder_hidden", 0),
                             endpoint=bool(c.get("endpoint", False)))
        make = lambda: CrossLoopLatentKV(cfg)
    else:
        grp = c.get("cla_group", 0)
        def make(d=0):
            # CLA codec differs per layer (leader vs follower); others are layer-uniform.
            cfg = BaselineConfig(codec=codec, T=g["T"], H=g["H"], head_dim=g["head_dim"],
                                 d_c=c.get("d_c", 0), d_joint=c.get("d_joint", 0),
                                 bits=c.get("bits", 0), cla_group=grp,
                                 cla_is_leader=(codec == "cla" and d == cla_leader_of(d, grp)))
            return build_codec(cfg)
    codecs = []
    for d in range(g["D"]):
        m = make(d) if codec != "rmla" else make()
        m.load_state_dict(torch.load(os.path.join(init_dir, f"layer_{d:02d}.pt"),
                                     map_location="cpu"))
        codecs.append(m.to(dev))
    return codecs, summary


def iso_cache_budget(codec: str, units: int, T: int) -> dict:
    """Solve a baseline's knob so its units/token/layer == `units` (rMLA's)."""
    if codec == "mla_head":
        return {"d_c": max(1, round(units / T))}
    if codec == "rmla_x_mla_head":
        return {"d_joint": max(1, units)}
    raise ValueError(codec)


def quant_bits_for_reduction(reduction: float) -> int:
    """kv_quant knob: nearest integer bit-width for a target cache reduction (16/bits).
    The precision axis tops out near 2-bit, so it cannot reach the high reductions rank
    compression hits — that ceiling is exactly the comparison point."""
    return max(2, min(8, round(16.0 / reduction)))

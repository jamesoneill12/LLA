"""Cross-loop latent KV codec for the Ouro looped teacher (branch jon/rmla).

The teacher is a weight-tied Universal Transformer: one block of D layers applied
T times per token. Its KV cache is indexed by (loop t, layer d, token) — a T×
blow-up — because attention is recomputed every loop. But the per-loop keys/values
of a token are a *converging fixed-point iteration with shared weights*: K_t = W_k·h_t
where the projection W_k is identical across loops and only the hidden state h_t
changes (and converges). `scripts/rmla_kv_probe.py` measured that the stacked-loop
K (and V) of a token are strongly low-rank (K ~3× / V ~2× at 95% energy, all-domain).

rMLA exploits this: cache ONE small latent `c` per (token, layer, head) per axis,
shared across loops, and reconstruct each loop's K_t / V_t with a **per-loop
up-projection** W_up^(t). Separate latents for K and V (different compressibility),
with r_k < r_v. This module is the codec for ONE physical layer; the SVD-init
(`scripts/rmla_init.py`) fills it from captured teacher K_t/V_t, and the conversion
fine-tune (`scripts/train_rmla.py`) can untie / sharpen the projections.

Geometry / objects
-------------------
For one layer, one axis (K or V), per head h, per token, the teacher produces
T vectors of width `head_dim`. Stack them: x ∈ R^{T·head_dim}. We cache

    c = (x - mu) @ W_down          # encode  (latent, dim r ; shared across loops)

and reconstruct loop t with

    x̂_t = c @ W_up[t]ᵀ + mu_t       # decode  (per-loop up-projection, width head_dim)

At SVD-init the encode and decode bases are tied: W_down = V_r (top-r right
singular vectors of the centred stacked-loop matrix), and W_up[t] is the per-loop
slice V_r[t·head_dim:(t+1)·head_dim, :]. We store W_down and W_up as *separate*
parameters so the fine-tune can untie them; `fit_svd` initialises them tied.

RoPE: the latent is the **pre-RoPE content** projection (the right object for an
MLA-style latent). RoPE is a per-position rotation; in Ouro the position is the
same across loops, so the rotary phase is shared across loops and applied *after*
reconstruction — verified numerically in tests / rmla_init.

Cache cost: r scalars per (token, layer, head) per axis → units_per_token_per_layer
= (r_k + r_v)·H, matching `configs/rmla/baselines.yaml`. Teacher = T·2·H·head_dim.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor


@dataclasses.dataclass(frozen=True)
class LatentKVConfig:
    """Geometry + rank budget for the cross-loop latent codec (one layer)."""

    T: int                 # recurrent loops
    H: int                 # kv heads
    head_dim: int
    r_k: int               # K latent dim per head  (smaller — K compresses harder)
    r_v: int               # V latent dim per head
    separate_kv: bool = True
    progressive: bool = False   # per-loop residual rank schedule (R5 ablation; TODO)
    decoder: str = "linear"     # "linear" | "mlp2" (cache-neutral nonlinear decoder)
    decoder_hidden: int = 0     # mlp2 hidden width per head (0 = auto = 2*r)
    endpoint: bool = False      # E3 ablation: the ENCODER reads only the final loop's vector (x_T), decoders per loop

    def __post_init__(self):
        for name, r in (("r_k", self.r_k), ("r_v", self.r_v)):
            if not (1 <= r <= self.T * self.head_dim):
                raise ValueError(
                    f"{name}={r} out of range [1, T*head_dim={self.T * self.head_dim}]"
                )
        if self.decoder not in ("linear", "mlp2"):
            raise ValueError(f"decoder must be linear|mlp2, got {self.decoder}")
        if not self.separate_kv:
            raise NotImplementedError(
                "joint K/V latent is a STEP 6 ablation (R6); use separate_kv=True"
            )
        if self.progressive:
            raise NotImplementedError(
                "progressive per-loop rank is the R5 ablation; not in the SVD-init "
                "baseline. Use progressive=False (shared-latent stacked SVD)."
            )

    @property
    def units_per_token_per_layer(self) -> int:
        """Cached scalars per token for this layer (K+V, all heads). Compare to the
        teacher's T*2*H*head_dim."""
        return (self.r_k + self.r_v) * self.H

    def reduction_vs_teacher(self) -> float:
        teacher = self.T * 2 * self.H * self.head_dim
        return teacher / self.units_per_token_per_layer


class _AxisCodec(nn.Module):
    """One axis (K or V) of one layer: per-head down/up projections + per-loop mean.

    Parameters (per head, so a leading H dim):
      down : (H, T*head_dim, r)   encode  c = (x - mu) @ down
      up   : (H, T, head_dim, r)  decode  x̂_t = c @ up[:,t]ᵀ + mu_t
      mu   : (H, T, head_dim)     per-loop mean (centring)
    """

    def __init__(self, H: int, T: int, head_dim: int, r: int,
                 decoder: str = "linear", decoder_hidden: int = 0, endpoint: bool = False):
        super().__init__()
        self.H, self.T, self.head_dim, self.r = H, T, head_dim, r
        self.decoder = decoder
        self.endpoint = endpoint
        # endpoint ablation: zero the encoder rows of loops 0..T-2 (fixed mask, so training cannot re-open them)
        mask = torch.ones(T * head_dim, 1)
        if endpoint:
            mask[: (T - 1) * head_dim] = 0.0
        self.register_buffer("enc_mask", mask, persistent=False)
        self.down = nn.Parameter(torch.zeros(H, T * head_dim, r))
        self.up = nn.Parameter(torch.zeros(H, T, head_dim, r))
        self.mu = nn.Parameter(torch.zeros(H, T, head_dim))
        if decoder == "mlp2":
            # cache-neutral nonlinear decoder: a per-head 2-layer MLP that adds a
            # RESIDUAL correction to the linear decode. W2/b2 are zero-init so the
            # codec starts exactly at the linear SVD-init and training can only add
            # nonlinearity (the cache still stores only the latent c — no extra bytes).
            hid = decoder_hidden or (2 * r)
            self.dec_hidden = hid
            self.mlp_w1 = nn.Parameter(torch.empty(H, r, hid).normal_(0, r ** -0.5))
            self.mlp_b1 = nn.Parameter(torch.zeros(H, hid))
            self.mlp_w2 = nn.Parameter(torch.zeros(H, hid, T * head_dim))
            self.mlp_b2 = nn.Parameter(torch.zeros(H, T * head_dim))

    def _mlp_residual(self, c: Tensor) -> Tensor:
        """c: (..., H, r) -> residual (..., H, T, head_dim). Zero at init."""
        h = torch.einsum("...hr,hrk->...hk", c, self.mlp_w1) + self.mlp_b1
        h = torch.nn.functional.gelu(h)
        out = torch.einsum("...hk,hkd->...hd", h, self.mlp_w2) + self.mlp_b2
        return out.reshape(*out.shape[:-1], self.T, self.head_dim)

    def encode(self, loops: Tensor) -> Tensor:
        """loops: (..., H, T, head_dim) pre-RoPE per-loop vectors → latent (..., H, r)."""
        *lead, H, T, hd = loops.shape
        assert (H, T, hd) == (self.H, self.T, self.head_dim), \
            f"expected (...,{self.H},{self.T},{self.head_dim}), got {tuple(loops.shape)}"
        x = (loops - self.mu).reshape(*lead, H, T * hd)          # centre + flatten loops
        # per-head matmul: (...,H,T*hd) x (H,T*hd,r) -> (...,H,r)
        down = self.down * self.enc_mask if self.endpoint else self.down
        return torch.einsum("...hd,hdr->...hr", x, down)

    def decode_loop(self, c: Tensor, t: int) -> Tensor:
        """latent c: (..., H, r) → reconstructed loop-t vector (..., H, head_dim)."""
        # (...,H,r) x (H,hd,r) -> (...,H,hd)
        xt = torch.einsum("...hr,hdr->...hd", c, self.up[:, t]) + self.mu[:, t]
        if self.decoder == "mlp2":
            xt = xt + self._mlp_residual(c)[..., t, :]
        return xt

    def decode_all(self, c: Tensor) -> Tensor:
        """latent c: (..., H, r) → all loops (..., H, T, head_dim)."""
        xt = torch.einsum("...hr,htdr->...htd", c, self.up) + self.mu
        if self.decoder == "mlp2":
            xt = xt + self._mlp_residual(c)
        return xt

    @torch.no_grad()
    def fit_svd(self, stack: Tensor, *, device: Optional[str] = None) -> dict:
        """SVD-init from captured per-loop vectors.

        stack: (N, H, T, head_dim) — N tokens of pre-RoPE per-loop vectors for this
        layer/axis. Sets mu (per-loop mean), down = top-r right singular vectors of
        the centred stacked-loop matrix, up = the per-loop slices of that basis
        (encode/decode tied at init). Returns per-head diagnostics (energy captured,
        reconstruction relerr) so callers can compare to crossloop_svd_notrain.
        """
        dev = torch.device(device) if device else stack.device
        N, H, T, hd = stack.shape
        assert (H, T, hd) == (self.H, self.T, self.head_dim)
        energies, relerrs, relerrs_u = [], [], []
        for h in range(H):
            Xh = stack[:, h].reshape(N, T * hd).to(dev, torch.float32)   # (N, T*hd)
            mu_h = Xh.mean(0)                                            # (T*hd,)
            Xc = Xh - mu_h
            # economy SVD; Vh rows are right singular vectors
            U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
            Vr = Vh[: self.r].T                                         # (T*hd, r)
            if self.endpoint:
                # encoder sees only the final loop: SVD of the centred x_T slice (rank <= hd), decoders per loop by
                # least squares from that latent (the trained codec then learns both, at the same rank and budget)
                XT = Xc[:, (T - 1) * hd:]
                _, S_T, Vh_T = torch.linalg.svd(XT, full_matrices=False)
                rT = min(self.r, Vh_T.shape[0])
                D_T = torch.zeros(hd, self.r, device=Xc.device); D_T[:, :rT] = Vh_T[:rT].T
                Vr = torch.zeros(T * hd, self.r, device=Xc.device); Vr[(T - 1) * hd:] = D_T
                C = XT @ D_T                                              # (N, r) latents
                Ut = torch.linalg.pinv(C) @ Xc                              # (r, T*hd): Xc ~ C @ Ut (rank-deficient when r > hd)
                self.down[h].copy_(Vr.to(self.down.dtype))
                self.up[h].copy_(Ut.T.reshape(T, hd, self.r).to(self.up.dtype))
                self.mu[h].copy_(mu_h.reshape(T, hd).to(self.mu.dtype))
                recon = C @ Ut
                d = (recon - Xc).norm()
                energies.append(float(1 - (d / Xc.norm().clamp_min(1e-12)) ** 2))
                relerrs.append(float(d / Xc.norm().clamp_min(1e-12)))
                relerrs_u.append(float(d / Xh.norm().clamp_min(1e-12)))
                continue
            self.down[h].copy_(Vr.to(self.down.dtype))
            self.up[h].copy_(Vr.reshape(T, hd, self.r).to(self.up.dtype))
            self.mu[h].copy_(mu_h.reshape(T, hd).to(self.mu.dtype))
            # diagnostics. Two relerr conventions:
            #  - centred  : ||recon - Xc|| / ||Xc||   (= sqrt(1-energy); strict)
            #  - uncentred: ||recon_full - Xh|| / ||Xh||  (recon incl. mean vs original;
            #               this is what rmla_baselines_probe.py's crossloop_svd_notrain
            #               reports, so it's the STEP-2 acceptance comparison).
            e = (S[: self.r] ** 2).sum() / (S ** 2).sum().clamp_min(1e-12)
            recon = (Xc @ Vr) @ Vr.T
            d = (recon - Xc).norm()
            rel_c = d / Xc.norm().clamp_min(1e-12)
            rel_u = d / Xh.norm().clamp_min(1e-12)
            energies.append(float(e))
            relerrs.append(float(rel_c))
            relerrs_u.append(float(rel_u))
        return {
            "energy_captured_mean": sum(energies) / H,
            "recon_relerr_mean": sum(relerrs) / H,                 # centred
            "recon_relerr_uncentered_mean": sum(relerrs_u) / H,    # = probe convention
            "energy_captured_per_head": energies,
            "recon_relerr_per_head": relerrs,
        }


class CrossLoopLatentKV(nn.Module):
    """Cross-loop latent KV codec for ONE physical layer (separate K and V axes).

    Encode the teacher's per-loop K_t/V_t of a token into latents (c_k, c_v) to
    cache; reconstruct any loop's K_t/V_t from them. SVD-init via `fit_svd`.
    """

    def __init__(self, cfg: LatentKVConfig):
        super().__init__()
        self.cfg = cfg
        self.k = _AxisCodec(cfg.H, cfg.T, cfg.head_dim, cfg.r_k, cfg.decoder, cfg.decoder_hidden, cfg.endpoint)
        self.v = _AxisCodec(cfg.H, cfg.T, cfg.head_dim, cfg.r_v, cfg.decoder, cfg.decoder_hidden, cfg.endpoint)

    # ── encode / decode ──────────────────────────────────────────────────────
    def encode(self, k_loops: Tensor, v_loops: Tensor) -> tuple[Tensor, Tensor]:
        return self.k.encode(k_loops), self.v.encode(v_loops)

    def decode_loop(self, ck: Tensor, cv: Tensor, t: int) -> tuple[Tensor, Tensor]:
        return self.k.decode_loop(ck, t), self.v.decode_loop(cv, t)

    def reconstruct(self, k_loops: Tensor, v_loops: Tensor) -> tuple[Tensor, Tensor]:
        """Round-trip encode→decode_all (the thing the SVD-init reconstructs)."""
        ck, cv = self.encode(k_loops, v_loops)
        return self.k.decode_all(ck), self.v.decode_all(cv)

    # ── SVD-init ─────────────────────────────────────────────────────────────
    @torch.no_grad()
    def fit_svd(self, k_stack: Tensor, v_stack: Tensor, *, device: Optional[str] = None) -> dict:
        """SVD-init both axes from captured per-loop vectors (N, H, T, head_dim)."""
        return {
            "k": self.k.fit_svd(k_stack, device=device),
            "v": self.v.fit_svd(v_stack, device=device),
            "config": dataclasses.asdict(self.cfg),
        }

    # ── fidelity helpers (R6 / acceptance) ───────────────────────────────────
    @staticmethod
    def relerr(recon: Tensor, true: Tensor) -> float:
        with torch.no_grad():
            return float((recon - true).norm() / true.norm().clamp_min(1e-12))

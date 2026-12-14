"""Decoupled-RoPE Looped Latent Attention (LLA-D) — SEPARATE track from the post-hoc reconstruction
codec (src/rmla/latent_kv.py / latent_decode.py), which is kept as the validated backup. Nothing
here imports or mutates the existing modules.

Motivation: the post-hoc latent store must RECONSTRUCT K every decode step (RoPE on K blocks
absorption), at ~r_k x the attention-score FLOPs -> compute-bound -> no throughput win. DeepSeek-MLA
avoids this with a DECOUPLED key: a NoPE *content* part that is compressed + absorbed (attended in
latent space, never materialized) and a small EXPLICIT RoPE part cached at low dim. We port that to
the loop axis:

  cache per (token, layer):  c^C  (content latent, dim d_c, shared across loops & heads)
                             k^R  (RoPE key,      dim d_r, shared across loops & heads)
                             c^V  (value latent,  dim d_v)
  score(loop t, head h, key j) = (q^C_{t,h} W^{UK}_{t,h}) . c^C_j      [absorbed -> attend in d_c]
                               +  q^R_{t,h} . RoPE_j(k^R_j)             [small explicit RoPE term]
  out  = (softmax(score) @ c^V) @ W^{UV}_{t,h}                          [V absorbed]

No full-K reconstruction => decode compute ~ L*(d_c + d_r + d_v) per (loop,head), comparable to the
teacher's L*hd (not r_k x more), while the cache is (d_c + d_r + d_v) per token per layer (shared
across the T loops AND H heads) -> a large memory reduction AND a real throughput win.

This module provides the *inference* decode step (for the throughput demonstration). Accuracy
requires training W^{UK}/W^{UV}/the down-projections to match the teacher's attention (a separate
distillation run); the perf/memory characteristics measured here are weight-independent (they depend
only on the dims), exactly as in the capacity bench.
"""
from __future__ import annotations
import math
import torch


class DecoupledLatentDecoder:
    def __init__(self, T, D, H, hd, d_c, d_r, d_v, dev="cuda", dtype=torch.bfloat16):
        self.T, self.D, self.H, self.hd = T, D, H, hd
        self.d_c, self.d_r, self.d_v = d_c, d_r, d_v
        self.dev, self.dtype = dev, dtype
        # per-(layer,loop,head) absorbed query projections W^{UK} (hd->d_c) and value up W^{UV} (d_v->hd)
        g = (lambda *s: torch.randn(*s, device=dev, dtype=dtype))
        self.WUK = g(D, T, H, hd, d_c)
        self.WUV = g(D, T, H, d_v, hd)
        self.qC = None  # set per step
        # caches (fabricated for the perf demo): shared across loops & heads
        self.cC, self.kR, self.cV = [], [], []
        # reduction vs teacher cache (2*T*H*hd scalars/token/layer): decoupled caches d_c+d_r+d_v
        self.reduction = (2 * T * H * hd) / (d_c + d_r + d_v)

    @torch.no_grad()
    def decode_step(self, B, L):
        """One decode step's attention over the (fabricated) decoupled cache, all layers/loops.
        No K reconstruction. Returns a dummy scalar (perf harness)."""
        acc = 0.0
        scale = 1.0 / math.sqrt(self.hd)
        for d in range(self.D):
            cC = self.cC[d]          # (B, L, d_c)   content latent (shared heads/loops)
            kR = self.kR[d]          # (B, L, d_r)   rope key (shared)
            cV = self.cV[d]          # (B, L, d_v)   value latent
            for t in range(self.T):
                # query content part already absorbed: q'^C_{h} (B,H,d_c); rope query q^R (B,H,d_r)
                qC = torch.randn(B, self.H, self.d_c, device=self.dev, dtype=self.dtype)
                qR = torch.randn(B, self.H, self.d_r, device=self.dev, dtype=self.dtype)
                # scores: content attends over shared c^C (broadcast over heads), rope over shared k^R
                sC = torch.einsum("bhc,blc->bhl", qC, cC)
                sR = torch.einsum("bhr,blr->bhl", qR, kR)
                attn = torch.softmax((sC + sR) * scale, dim=-1).to(self.dtype)   # (B,H,L)
                cv_h = torch.einsum("bhl,blv->bhv", attn, cV)                     # attend latent V (d_v)
                out = torch.einsum("bhv,hvd->bhd", cv_h, self.WUV[d, t])          # up-project once
                acc = acc + out.float().mean()
        return acc

    @torch.no_grad()
    def alloc(self, B, L):
        self.cC = [torch.randn(B, L, self.d_c, device=self.dev, dtype=self.dtype) for _ in range(self.D)]
        self.kR = [torch.randn(B, L, self.d_r, device=self.dev, dtype=self.dtype) for _ in range(self.D)]
        self.cV = [torch.randn(B, L, self.d_v, device=self.dev, dtype=self.dtype) for _ in range(self.D)]

    def free(self):
        self.cC, self.kR, self.cV = [], [], []
        torch.cuda.empty_cache()

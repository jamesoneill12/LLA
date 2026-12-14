"""Trainable Decoupled-RoPE LLA codec (LLA-D) + partial-RoPE monkeypatch.

Quality track for the absorbed/decoupled compute path (docs/rmla_decoupled_poc.md proved the compute
win + exact equivalence). Here we make it TRAINABLE and measure fidelity to the teacher.

Design (MLA decoupled RoPE, ported to the loop axis):
  - Split head_dim into [NoPE content : d_nope] + [rotary : d_rope]. Partial RoPE rotates ONLY the
    last d_rope dims (monkeypatch of modeling_ouro.apply_rotary_pos_emb, gated by a global flag).
  - KEY codec caches, per (token, layer, head): a cross-loop CONTENT latent (dim r_k over the NoPE
    d_nope dims, shared across loops) + a raw ROPE branch (d_rope dims, shared across loops).
    reconstruct(loop t) = [ W_up_content^(t) c + mu_t  (d_nope) | rope_branch (d_rope) ].
  - VALUE codec = the usual cross-loop latent (values are never RoPE'd) — reuse LLA's V axis.
This produces a swap-compatible reconstruct(k_loops,v_loops)->(k̂,v̂); the swapped forward then applies
PARTIAL RoPE, so k̂'s content dims stay NoPE (absorbable) and only the rope branch carries position.
Fidelity is measured via the same logit-KL the SwapRunner/train_rmla use — and equals the absorbed
form's fidelity (absorption is exact, docs/rmla_decoupled_poc.md).
"""
from __future__ import annotations
from typing import Optional
import torch
from torch import nn, Tensor

# ---- global partial-RoPE state (0 = full RoPE / teacher; >0 = rotate only last d_rope dims) ----
_ROPE_DIMS = {"d_rope": 0}

def set_partial_rope(d_rope: int):
    _ROPE_DIMS["d_rope"] = int(d_rope)

def install_partial_rope():
    """Monkeypatch modeling_ouro.apply_rotary_pos_emb to rotate only the last _ROPE_DIMS['d_rope']
    dims when the flag is >0 (else full RoPE, i.e. the untouched teacher). Call AFTER the teacher is
    loaded (the transformers_modules namespace only exists post-load)."""
    import sys
    mo = next((m for n, m in sys.modules.items()
               if n.endswith("modeling_ouro") and hasattr(m, "apply_rotary_pos_emb")), None)
    if mo is None:
        raise RuntimeError("modeling_ouro not loaded — load the Ouro teacher before install_partial_rope()")
    if getattr(mo, "_lla_patched", False):
        return mo
    rotate_half = mo.rotate_half
    def partial_apply(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
        dr = _ROPE_DIMS["d_rope"]
        cos = cos.unsqueeze(unsqueeze_dim); sin = sin.unsqueeze(unsqueeze_dim)
        if dr <= 0 or dr >= q.shape[-1]:
            return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)
        n = q.shape[-1] - dr
        qn, qr = q[..., :n], q[..., n:]; kn, kr = k[..., :n], k[..., n:]
        cr, sr = cos[..., n:], sin[..., n:]
        def rot(x):  # rotate_half within the d_rope block (dr even)
            x1, x2 = x[..., : dr // 2], x[..., dr // 2:]
            return torch.cat((-x2, x1), dim=-1)
        qr = qr * cr + rot(qr) * sr; kr = kr * cr + rot(kr) * sr
        return torch.cat([qn, qr], -1), torch.cat([kn, kr], -1)
    mo._lla_orig_apply = mo.apply_rotary_pos_emb
    mo.apply_rotary_pos_emb = partial_apply
    mo._lla_patched = True
    return mo


class QueryAdapter(nn.Module):
    """MLA-style trainable query transform for one layer: a per-(query-head) head_dim x head_dim
    linear, init to identity, applied to the q_proj output BEFORE (partial) RoPE. Lets the frozen
    teacher query adapt to the NoPE-content/rotary split — the piece codec-only training can't fix."""
    def __init__(self, n_qheads, head_dim):
        super().__init__()
        self.Hq, self.hd = n_qheads, head_dim
        self.W = nn.Parameter(torch.eye(head_dim).unsqueeze(0).repeat(n_qheads, 1, 1))  # (Hq,hd,hd) = I

    def apply_to(self, q_flat: Tensor) -> Tensor:  # q_flat: (B,S,Hq*hd) -> same
        B, S, _ = q_flat.shape
        q = q_flat.view(B, S, self.Hq, self.hd)
        q = torch.einsum("bshd,hde->bshe", q, self.W.to(q.dtype))
        return q.reshape(B, S, self.Hq * self.hd)


def make_query_handle(layer, adapter, q_pat=r"(q_proj)$"):
    """Register a forward hook on the layer's q_proj that applies the query adapter to its output."""
    import re
    qm = next(m for n, m in layer.named_modules() if re.search(q_pat, n))
    def hook(module, inp, out):
        return adapter.apply_to(out)
    return qm.register_forward_hook(hook)


class DecoupledKVCodec(nn.Module):
    """Swap-compatible decoupled codec for one layer. reconstruct(k_loops,v_loops)->(k̂,v̂), shapes
    (N,H,T,hd). K̂ = [content_recon (d_nope) | rope_branch (d_rope)]; V̂ = cross-loop latent recon."""
    def __init__(self, H, T, head_dim, r_k, r_v, d_rope):
        super().__init__()
        self.H, self.T, self.hd, self.d_rope = H, T, head_dim, d_rope
        self.d_nope = head_dim - d_rope
        # content: cross-loop latent over the NoPE dims (per head): down (T*d_nope->r_k), up (T,d_nope,r_k), mu
        self.c_down = nn.Parameter(torch.zeros(H, T * self.d_nope, r_k))
        self.c_up = nn.Parameter(torch.zeros(H, T, self.d_nope, r_k))
        self.c_mu = nn.Parameter(torch.zeros(H, T, self.d_nope))
        self.rope = nn.Parameter(torch.zeros(H, d_rope))          # shared-across-loops raw rope branch
        # value: cross-loop latent over full head_dim (like LLA V)
        self.v_down = nn.Parameter(torch.zeros(H, T * head_dim, r_v))
        self.v_up = nn.Parameter(torch.zeros(H, T, head_dim, r_v))
        self.v_mu = nn.Parameter(torch.zeros(H, T, head_dim))

    def reconstruct(self, k_loops: Tensor, v_loops: Tensor):
        N, H, T, hd = k_loops.shape
        kc = k_loops[..., : self.d_nope]                              # (N,H,T,d_nope) content
        x = (kc - self.c_mu).permute(1, 0, 2, 3).reshape(H, N, T * self.d_nope)
        c = torch.einsum("hnx,hxr->hnr", x, self.c_down)             # (H,N,r_k)
        kc_hat = torch.einsum("hnr,htdr->hntd", c, self.c_up) + self.c_mu.unsqueeze(1)  # (H,N,T,d_nope)
        kc_hat = kc_hat.permute(1, 0, 2, 3)                          # (N,H,T,d_nope)
        rope = self.rope.view(1, H, 1, self.d_rope).expand(N, H, T, self.d_rope)
        khat = torch.cat([kc_hat, rope], dim=-1)                     # (N,H,T,hd)
        xv = (v_loops - self.v_mu).permute(1, 0, 2, 3).reshape(H, N, T * hd)
        cv = torch.einsum("hnx,hxr->hnr", xv, self.v_down)
        vhat = torch.einsum("hnr,htdr->hntd", cv, self.v_up) + self.v_mu.unsqueeze(1)
        vhat = vhat.permute(1, 0, 2, 3)
        return khat.to(k_loops.dtype), vhat.to(v_loops.dtype)

    @torch.no_grad()
    def fit_svd(self, k_stack: Tensor, v_stack: Tensor, *, device=None):
        from src.rmla.baselines import _svd_lowrank
        dev = device or k_stack.device
        k = k_stack.to(dev, torch.float32); v = v_stack.to(dev, torch.float32)
        H, T, hd = self.H, self.T, self.hd
        # content SVD over NoPE dims; rope branch = mean over loops of the rope dims
        for h in range(H):
            kc = k[:, h, :, : self.d_nope].reshape(-1 if False else k.shape[0], T * self.d_nope)
            mu, Vr, _ = _svd_lowrank(kc, self.c_down.shape[-1])
            self.c_down[h].copy_(Vr); self.c_up[h].copy_(Vr.reshape(T, self.d_nope, -1))
            self.c_mu[h].copy_(mu.reshape(T, self.d_nope))
            self.rope[h].copy_(k[:, h, :, self.d_nope:].mean(dim=(0, 1)))
            xv = v[:, h].reshape(k.shape[0], T * hd)
            muv, Vrv, _ = _svd_lowrank(xv, self.v_down.shape[-1])
            self.v_down[h].copy_(Vrv); self.v_up[h].copy_(Vrv.reshape(T, hd, -1))
            self.v_mu[h].copy_(muv.reshape(T, hd))
        return {"codec": "decoupled", "d_rope": self.d_rope}

"""LLA-D: layer-level decoupled-RoPE Looped Latent Attention — TRAINABLE codec + swap + latent-store decoder.

This is the codec geometry benchmarked in the paper's serving table (`scripts/rmla_decoupled_bench.py`,
`src/rmla/decoupled_latent.py`): ONE state per (token, layer), shared across all T loops and all H heads,
    c^C in R^{d_c}   NoPE content latent        (keys, absorbed: attention scores are taken in latent space)
    k^R in R^{d_r}   explicit rotary key         (RoPE'd at its own position, cached ROTATED)
    c^V in R^{d_v}   value latent                (absorbed: aggregate in latent space, up-project once)
cache = d_c + d_r + d_v scalars per token per layer (512+64+512 = 1088 -> 15.06x vs 2*T*H*hd = 16384).

Attention of loop t, head h, query token i (pre-RoPE query q, since the content path is NoPE) over key j:
    s_{t,h}(i,j) = (q A_{t,h}) . c^C_j  +  RoPE_i(q B_{t,h}) . RoPE_j(k^R_j)          (scaled by hd^-1/2)
    o_{t,h}(i)   = ( sum_j p_j c^V_j ) W^{UV}_{t,h}^T  +  (sum_j p_j) mu^V_{t,h}
where A_{t,h}: hd->d_c (the absorbed key up-projection), B_{t,h}: hd->d_r (rotary query map), W^{UV}_{t,h}:
d_v->hd. RoPE on the d_r-dim rotary branch uses d_r/2 of the model's own hd/2 frequencies (every other one).
Full K/V is never formed: keys are read in latent space, values are up-projected after aggregation. The
frozen teacher's weights are untouched; A, B, W^{UV} and the three down-maps are the only trained parameters.

Init (SVD, from teacher pre-RoPE K/V stacks): content = top-d_c PCA of the stacked (H,T,hd) key vector,
A_{t,h} = the (h,t) block of the basis (so at init q A c^C = q . K̂_{t,h} exactly, the LLA-2D-style content
reconstruction); values likewise with d_v; the rotary branch is initialized as the head/loop-average of d_r
selected key dims with B_{t,h} the matching coordinate selection.

Three consumers share the attention math (`LLADAttention.attend`):
  * `LLADSwap.logits`            teacher-forced (every attended key/value, incl. the diagonal, via latents):
                                  training objective + held-out KL + lm-eval loglikelihood.
  * `LLADLatentDecoder`          generation with a latents-only persistent store (chunked prefill, decode).
  * `scripts/rmla_llad_train.py` fits the codec (KL + attention-output matching, teacher frozen).
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
from contextlib import contextmanager

import torch
import torch.nn as nn
from torch import Tensor

IMPL_NAME = "lla_d"
_ACTIVE: dict = {"runner": None}
_REGISTERED: dict = {"done": False}
_NOROPE: dict = {"on": False, "cos": None, "sin": None}
_LLAD_KERNEL_OK: dict = {"ok": True, "err": None}


# ── model patches ────────────────────────────────────────────────────────────────────────────────────────
def install_norope_patch(model):
    """Wrap the model module's apply_rotary_pos_emb: when _NOROPE['on'], stash (cos, sin) and return q, k
    UNROTATED (the decoupled attention applies RoPE itself, only where it belongs). Idempotent."""
    mod = sys.modules[type(model).__module__]
    if getattr(mod, "_llad_norope_patched", False):
        return mod
    orig = mod.apply_rotary_pos_emb

    def patched(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
        if _NOROPE["on"]:
            _NOROPE["cos"], _NOROPE["sin"] = cos, sin
            return q, k
        return orig(q, k, cos, sin, position_ids, unsqueeze_dim)

    mod.apply_rotary_pos_emb = patched
    mod._llad_orig_apply_rotary = orig
    mod._llad_norope_patched = True
    return mod


def _dispatch(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    r = _ACTIVE["runner"]
    if r is None:
        raise RuntimeError("lla_d attention called outside an LLA-D runner context")
    return r._attention(module, query, key, value, scaling)


def _register_impl():
    if _REGISTERED["done"]:
        return
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    ALL_ATTENTION_FUNCTIONS.register(IMPL_NAME, _dispatch)
    ALL_MASK_ATTENTION_FUNCTIONS.register(IMPL_NAME, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    _REGISTERED["done"] = True


def _rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _rope(x, cos, sin):
    """x: (..., n, D) with cos/sin broadcastable (n, D) -> rotated x (rotate-half convention)."""
    return x * cos + _rotate_half(x) * sin


# ── codec ────────────────────────────────────────────────────────────────────────────────────────────────
@dataclasses.dataclass(frozen=True)
class LLADConfig:
    T: int
    H: int
    head_dim: int
    d_c: int = 512
    d_r: int = 64
    d_v: int = 512
    diag_true: bool = False     # trained/served with the true key/value on the diagonal (streaming-consistent)
    self_latents: bool = False  # trained on latents re-encoded from the swapped model's own trajectories

    @property
    def units_per_token_per_layer(self) -> int:
        return self.d_c + self.d_r + self.d_v

    def reduction_vs_teacher(self) -> float:
        return (2 * self.T * self.H * self.head_dim) / self.units_per_token_per_layer

    @property
    def rope_freqs(self) -> list[int]:
        """Indices (into the hd/2 RoPE frequencies) used by the d_r-dim rotary branch: every other one."""
        nf, want = self.head_dim // 2, self.d_r // 2
        step = max(1, nf // want)
        return list(range(0, nf, step))[:want]

    @property
    def rope_dims(self) -> list[int]:
        """The head_dim coordinates whose frequencies the rotary branch keeps, in rotate-half pair order."""
        f = self.rope_freqs
        nf = self.head_dim // 2
        return f + [i + nf for i in f]


class LLADCodec(nn.Module):
    """One layer's LLA-D codec (see module docstring)."""

    def __init__(self, cfg: LLADConfig):
        super().__init__()
        self.cfg = cfg
        T, H, hd = cfg.T, cfg.H, cfg.head_dim
        din = H * T * hd
        self.din = din
        self.mu_k = nn.Parameter(torch.zeros(din))
        self.Pc = nn.Parameter(torch.zeros(din, cfg.d_c))
        self.Pr = nn.Parameter(torch.zeros(din, cfg.d_r))
        self.mu_v = nn.Parameter(torch.zeros(din))
        self.Pv = nn.Parameter(torch.zeros(din, cfg.d_v))
        self.A = nn.Parameter(torch.zeros(T, H, hd, cfg.d_c))     # absorbed key up-proj (query side)
        self.Bq = nn.Parameter(torch.zeros(T, H, hd, cfg.d_r))    # rotary query map
        self.WUV = nn.Parameter(torch.zeros(T, H, hd, cfg.d_v))   # value up-proj (after aggregation)

    # stacks: (N, H, T, hd) pre-RoPE, canonical flat order [h, t, hd]
    def encode(self, k_stack: Tensor, v_stack: Tensor):
        N = k_stack.shape[0]
        xk = k_stack.reshape(N, self.din)
        xv = v_stack.reshape(N, self.din)
        cC = (xk - self.mu_k) @ self.Pc
        kR = xk @ self.Pr
        cV = (xv - self.mu_v) @ self.Pv
        return cC, kR, cV

    def mu_v_view(self):
        return self.mu_v.view(self.cfg.H, self.cfg.T, self.cfg.head_dim)

    @torch.no_grad()
    def fit_svd(self, k_stack: Tensor, v_stack: Tensor, *, device=None) -> dict:
        from src.rmla.baselines import _svd_lowrank
        cfg = self.cfg
        T, H, hd = cfg.T, cfg.H, cfg.head_dim
        dev = torch.device(device) if device else k_stack.device
        N = k_stack.shape[0]
        xk = k_stack.reshape(N, self.din).to(dev, torch.float32)
        xv = v_stack.reshape(N, self.din).to(dev, torch.float32)
        mu, Vr, ek = _svd_lowrank(xk, cfg.d_c)
        self.mu_k.copy_(mu); self.Pc.copy_(Vr)
        self.A.copy_(Vr.view(H, T, hd, cfg.d_c).permute(1, 0, 2, 3))
        muv, Vv, ev = _svd_lowrank(xv, cfg.d_v)
        self.mu_v.copy_(muv); self.Pv.copy_(Vv)
        self.WUV.copy_(Vv.view(H, T, hd, cfg.d_v).permute(1, 0, 2, 3))
        # rotary branch: k^R = mean over (h,t) of the selected key dims; q^R = the same coordinates of q
        dims = torch.tensor(cfg.rope_dims, device=dev)
        Pr = torch.zeros(H, T, hd, cfg.d_r, device=dev)
        Pr[:, :, dims, torch.arange(cfg.d_r, device=dev)] = 1.0 / (H * T)
        self.Pr.copy_(Pr.reshape(self.din, cfg.d_r))
        Bq = torch.zeros(hd, cfg.d_r, device=dev)
        Bq[dims, torch.arange(cfg.d_r, device=dev)] = 1.0
        self.Bq.copy_(Bq.expand(T, H, hd, cfg.d_r))
        return {"energy_k": ek, "energy_v": ev, "n_tokens": N}


def save_llad_ckpt(path, codecs, cfg: LLADConfig, extra: dict):
    torch.save({"config": dataclasses.asdict(cfg), "codecs": [c.state_dict() for c in codecs], **extra}, path)


def load_llad_ckpt(path, dev):
    ck = torch.load(path, map_location="cpu")
    cfg = LLADConfig(**ck["config"])
    codecs = []
    for sd in ck["codecs"]:
        m = LLADCodec(cfg)
        m.load_state_dict(sd)
        codecs.append(m.to(dev).float().eval())
    meta = {k: v for k, v in ck.items() if k not in ("codecs",)}
    meta["summary"] = {"reduction_vs_teacher": cfg.reduction_vs_teacher(), "config": ck["config"],
                       "geometry": {"T": cfg.T, "H": cfg.H, "head_dim": cfg.head_dim}}
    return codecs, meta


# ── shared attention math ────────────────────────────────────────────────────────────────────────────────
class LLADAttention:
    """Stateless helper: the decoupled attention read for one (layer, loop)."""

    def __init__(self, codecs, cfg: LLADConfig, dev, dtype=torch.bfloat16):
        self.codecs, self.cfg, self.dev, self.dtype = codecs, cfg, dev, dtype
        self.dims = torch.tensor(cfg.rope_dims, device=dev)

    def sub_cos_sin(self, cos, sin):
        """(..., hd) full RoPE tables -> (..., d_r) tables for the rotary branch."""
        return cos[..., self.dims], sin[..., self.dims]

    def params(self, d, t):
        c = self.codecs[d]
        return (c.A[t].to(self.dtype), c.Bq[t].to(self.dtype), c.WUV[t].to(self.dtype),
                c.mu_v_view()[:, t].to(self.dtype))                     # (H,hd,dc),(H,hd,dr),(H,hd,dv),(H,hd)

    def queries(self, q, d, t, cos_q, sin_q):
        """q: (B,H,n,hd) pre-RoPE -> absorbed content query (B,H,n,d_c) and rotated rotary query (B,H,n,d_r).
        cos_q/sin_q: (n,hd) full tables at the query positions."""
        A, Bq, _, _ = self.params(d, t)
        qC = torch.einsum("bhnd,hdc->bhnc", q.to(A.dtype), A)
        qR = torch.einsum("bhnd,hdr->bhnr", q.to(Bq.dtype), Bq)
        cs, sn = self.sub_cos_sin(cos_q, sin_q)                 # (n,dr) or (B,n,dr)
        cs, sn = cs[:, None] if cs.dim() == 3 else cs, sn[:, None] if sn.dim() == 3 else sn
        qR = _rope(qR, cs.to(qR.dtype), sn.to(qR.dtype))
        return qC, qR

    def attend(self, q, d, t, cos_q, sin_q, *, past=None, cur_lat=None, cur_true=None, pad_mask=None,
               scaling=None, chunk=2048, diag_true=None):
        """Returns (B,n,H,hd) attention output for loop t, layer d.

        q          : (B,H,n,hd) PRE-RoPE queries (positions are the last n positions of the context)
        cos_q/sin_q: (n,hd) full RoPE tables at the query positions
        past       : (cC (B,L,dc), kRr (B,L,dr) [already rotated], cV (B,L,dv)) latents of the L tokens
                     before the current chunk, read with an online softmax over `chunk`-sized tiles
        cur_lat    : (cC, kRr, cV) latents of the current chunk itself (B,n,·): attended causally
        cur_true   : (k_pre (B,H,n,hd), v (B,H,n,hd)) the chunk's true K/V: full-RoPE q.k, attended causally
                     (single-pass decode: exactly one of cur_lat / cur_true is used for the current chunk)
        pad_mask   : optional (B, L+n) bool, True = real token (left padding: pad slots are never attended;
                     a pad QUERY keeps its own diagonal so its softmax stays finite; output discarded downstream)
        cos_q/sin_q may also be per-row (B,n,hd).
        """
        B, H, n, hd = q.shape
        scale = scaling if scaling is not None else hd ** -0.5
        A, Bq, WUV, muV = self.params(d, t)
        qC, qR = self.queries(q, d, t, cos_q, sin_q)
        L = past[0].shape[1] if past is not None else 0
        causal = torch.ones(n, n, device=q.device, dtype=torch.bool).tril()
        if cur_true is None and cur_lat is None:
            # past-only read (decode pass 1): every score is in latent space; the token does not see itself
            assert L > 0, "past-only read needs a non-empty store"
            acc_lat = torch.zeros(B, H, n, self.cfg.d_v, device=q.device, dtype=torch.float32)
            m = torch.full((B, H, n, 1), -float("inf"), device=q.device, dtype=torch.float32)
            l = torch.zeros_like(m)
            cC, kRr, cV = past
            for s in range(0, L, chunk):
                e = min(s + chunk, L)
                s_c = (torch.einsum("bhnc,blc->bhnl", qC, cC[:, s:e].to(qC.dtype)).float()
                       + torch.einsum("bhnr,blr->bhnl", qR, kRr[:, s:e].to(qR.dtype)).float()) * scale
                if pad_mask is not None:
                    s_c = s_c.masked_fill(~pad_mask[:, None, None, s:e], float("-inf"))
                m_new = torch.maximum(m, s_c.amax(-1, keepdim=True))
                m_safe = torch.where(torch.isinf(m_new), torch.zeros_like(m_new), m_new)
                alpha = torch.exp(m - m_safe)
                p_c = torch.exp(s_c - m_safe)
                l = l * alpha + p_c.sum(-1, keepdim=True)
                acc_lat = acc_lat * alpha + torch.einsum("bhnl,blv->bhnv", p_c.to(cV.dtype), cV[:, s:e]).float()
                m = m_new
            out = torch.einsum("bhnv,hdv->bhnd", acc_lat.to(WUV.dtype), WUV).float() + l * muV[None, :, None, :].float()
            out = out / l
            return out.to(q.dtype).transpose(1, 2).contiguous()
        # ── current chunk scores
        if cur_true is not None:
            k_pre, v_cur = cur_true
            cq, sq = cos_q.to(self.dtype), sin_q.to(self.dtype)
            cq, sq = (cq[:, None], sq[:, None]) if cq.dim() == 3 else (cq[None, None], sq[None, None])
            qf = _rope(q.to(self.dtype), cq, sq)
            kf = _rope(k_pre.to(self.dtype), cq, sq)
            s_cur = torch.matmul(qf, kf.transpose(2, 3)).float() * scale
        else:
            cC_n, kR_n, cV_n = cur_lat
            s_cur = (torch.einsum("bhnc,bmc->bhnm", qC, cC_n.to(qC.dtype)).float()
                     + torch.einsum("bhnr,bmr->bhnm", qR, kR_n.to(qR.dtype)).float()) * scale
            if diag_true is not None:
                # served semantics: the token's OWN key/value are the true ones (full RoPE), everything else latent
                k_pre, v_cur = diag_true
                cq, sq = cos_q.to(self.dtype), sin_q.to(self.dtype)
                cq, sq = (cq[:, None], sq[:, None]) if cq.dim() == 3 else (cq[None, None], sq[None, None])
                qf = _rope(q.to(self.dtype), cq, sq)
                kf = _rope(k_pre.to(self.dtype), cq, sq)
                s_diag = (qf * kf).sum(-1).float() * scale                                      # (B,H,n)
                eye = torch.eye(n, device=q.device, dtype=torch.bool)
                s_cur = torch.where(eye[None, None], s_diag[..., None].expand_as(s_cur), s_cur)
        s_cur = s_cur.masked_fill(~causal, float("-inf"))
        if pad_mask is not None:
            keymask = pad_mask[:, None, None, L:] | torch.eye(n, device=q.device, dtype=torch.bool)[None, None]
            s_cur = s_cur.masked_fill(~keymask, float("-inf"))
        m = s_cur.amax(-1, keepdim=True)
        p_cur = torch.exp(s_cur - m)
        l = p_cur.sum(-1, keepdim=True)
        acc_true = None
        acc_lat = torch.zeros(B, H, n, self.cfg.d_v, device=q.device, dtype=torch.float32)
        l_lat = torch.zeros_like(l)
        if cur_true is not None:
            acc_true = torch.matmul(p_cur.to(v_cur.dtype), v_cur).float()
        elif diag_true is not None:
            eye = torch.eye(n, device=q.device, dtype=torch.bool)[None, None]
            p_off = p_cur.masked_fill(eye, 0.0)
            p_dg = (p_cur * eye).sum(-1, keepdim=True)                                              # (B,H,n,1)
            acc_lat = acc_lat + torch.einsum("bhnm,bmv->bhnv", p_off.to(cV_n.dtype), cV_n).float()
            l_lat = l_lat + p_off.sum(-1, keepdim=True)
            acc_true = p_dg * diag_true[1].float()                                                  # (B,H,n,hd)
        else:
            acc_lat = acc_lat + torch.einsum("bhnm,bmv->bhnv", p_cur.to(cV_n.dtype), cV_n).float()
            l_lat = l_lat + l
        # ── past store, tiled online softmax
        if L > 0:
            cC, kRr, cV = past
            for s in range(0, L, chunk):
                e = min(s + chunk, L)
                s_c = (torch.einsum("bhnc,blc->bhnl", qC, cC[:, s:e].to(qC.dtype)).float()
                       + torch.einsum("bhnr,blr->bhnl", qR, kRr[:, s:e].to(qR.dtype)).float()) * scale
                if pad_mask is not None:
                    s_c = s_c.masked_fill(~pad_mask[:, None, None, s:e], float("-inf"))
                m_new = torch.maximum(m, s_c.amax(-1, keepdim=True))
                alpha = torch.exp(m - m_new)
                p_c = torch.exp(s_c - m_new)
                pc_sum = p_c.sum(-1, keepdim=True)
                l = l * alpha + pc_sum
                l_lat = l_lat * alpha + pc_sum
                acc_lat = acc_lat * alpha + torch.einsum("bhnl,blv->bhnv", p_c.to(cV.dtype), cV[:, s:e]).float()
                if acc_true is not None:
                    acc_true = acc_true * alpha
                m = m_new
        out = torch.einsum("bhnv,hdv->bhnd", acc_lat.to(WUV.dtype), WUV).float() + l_lat * muV[None, :, None, :].float()
        if acc_true is not None:
            out = out + acc_true
        out = out / l
        return out.to(q.dtype).transpose(1, 2).contiguous()


# ── runner base: run the frozen model with the lla_d attention ───────────────────────────────────────────
class _LLADRunnerBase:
    def __init__(self, teacher, codecs, cfg: LLADConfig, *, chunk=2048, use_kernel=True):
        self.teacher, self.model, self.codecs, self.cfg = teacher, teacher.model, codecs, cfg
        self.use_kernel = use_kernel
        sh = teacher.shape
        self.T, self.D = sh.num_recurrent_steps, sh.num_layers
        self.H, self.hd = cfg.H, cfg.head_dim
        if self.model.config.num_attention_heads != self.H:
            raise NotImplementedError("GQA not supported")
        self.dev = next(codecs[0].parameters()).device
        self.mdtype = next(self.model.parameters()).dtype
        self.attn = LLADAttention(codecs, cfg, self.dev, self.mdtype)
        self.chunk = chunk
        self.rotary_emb = self.model.model.rotary_emb
        install_norope_patch(self.model)
        _register_impl()
        from src.distillation.ouro_generate_patch import apply_ouro_generation_patch
        apply_ouro_generation_patch(self.model)
        self._tcount = [0] * self.D
        self._kbuf, self._vbuf = None, None
        self._mode = None

    @contextmanager
    def _ctx(self, mode: dict, capture: bool):
        cfg = self.model.config
        prev_impl, prev_r, prev_on = cfg._attn_implementation, _ACTIVE["runner"], _NOROPE["on"]
        cfg._attn_implementation = IMPL_NAME
        _ACTIVE["runner"] = self
        _NOROPE["on"] = True
        self._tcount = [0] * self.D
        self._mode = mode
        self._kbuf = [None] * (self.T * self.D) if capture else None
        self._vbuf = [None] * (self.T * self.D) if capture else None
        try:
            yield
        finally:
            cfg._attn_implementation = prev_impl
            _ACTIVE["runner"] = prev_r
            _NOROPE["on"] = prev_on
            self._mode = None

    def _attention(self, module, query, key, value, scaling):
        """query/key are PRE-RoPE (norope patch); cos/sin for the current positions were stashed."""
        d = module.layer_idx
        t = self._tcount[d]
        self._tcount[d] = t + 1
        if self._kbuf is not None:
            self._kbuf[t * self.D + d] = key
            self._vbuf[t * self.D + d] = value
        cos, sin = _NOROPE["cos"], _NOROPE["sin"]                    # (B or 1, n, hd) per-row positions
        if cos.shape[0] == 1:
            cos, sin = cos[0], sin[0]
        mode = self._mode
        past = mode["past"](d) if mode.get("past") else None
        cur_lat = mode["cur_lat"](d) if mode.get("cur_lat") else None
        if cur_lat is None and mode.get("cur_partial") and self._kbuf is not None:
            cur_lat = self._partial_latent(d, t, key, value)
        cur_true = (key, value) if (mode.get("cur_true") or (past is None and cur_lat is None)) else None
        if past is not None and query.shape[2] == 1 and self.use_kernel and _LLAD_KERNEL_OK["ok"] and query.is_cuda:
            out = self._attend_kernel(query, d, t, cos, sin, past, cur_lat, cur_true, mode.get("pad_mask"), scaling)
            if out is not None:
                return out, None
        out = self.attn.attend(query, d, t, cos, sin, past=past, cur_lat=cur_lat, cur_true=cur_true,
                               pad_mask=mode.get("pad_mask"), scaling=scaling, chunk=self.chunk,
                               diag_true=((key, value) if (mode.get("diag_true") and cur_lat is not None) else None))
        return out, None

    @torch.no_grad()
    def _attend_kernel(self, q, d, t, cos_q, sin_q, past, cur_lat, cur_true, pad_mask, scaling):
        """Decode read (n=1): past via the fused LLA-D Triton kernel (store read once for all heads), diagonal
        term in torch (true K/V with full RoPE, or the token's own latents), merged in fp32."""
        try:
            from src.rmla.latent_kernel import llad_decode_read
            B, H, n, hd = q.shape
            scale = scaling if scaling is not None else hd ** -0.5
            cC, kRr, cV = past
            L = cC.shape[1]
            A, Bq, WUV, muV = self.attn.params(d, t)
            qC, qR = self.attn.queries(q, d, t, cos_q, sin_q)                    # (B,H,1,dc),(B,H,1,dr)
            valid = None
            if pad_mask is not None and not bool(pad_mask[:, :L].all()):
                valid = pad_mask[:, :L].contiguous()
            ms, ls, accs = llad_decode_read(qC[:, :, 0].to(cC.dtype), qR[:, :, 0].to(kRr.dtype), cC, kRr, cV, valid, L, scale)
        except Exception as e:   # noqa: BLE001
            _LLAD_KERNEL_OK["ok"] = False
            _LLAD_KERNEL_OK["err"] = repr(e)
            return None
        # diagonal (current token) score/value; None -> past-only read
        if cur_true is None and cur_lat is None:
            M = ms.amax(-1)
            w = torch.exp(ms - M[..., None])
            l_lat = (ls * w).sum(-1)
            acc_lat = (accs * w[..., None]).sum(2)
            out = torch.einsum("bhv,hdv->bhd", acc_lat.to(WUV.dtype), WUV).float() + l_lat[..., None] * muV[None].float()
            out = out / l_lat[..., None]
            return out.to(q.dtype)[:, :, None, :].transpose(1, 2).contiguous()
        if cur_true is not None:
            k_pre, v_cur = cur_true
            cq, sq = cos_q.to(self.attn.dtype), sin_q.to(self.attn.dtype)
            cq, sq = (cq[:, None], sq[:, None]) if cq.dim() == 3 else (cq[None, None], sq[None, None])
            qf = _rope(q.to(self.attn.dtype), cq, sq)
            kf = _rope(k_pre.to(self.attn.dtype), cq, sq)
            s_cur = (qf * kf).sum(-1).float()[..., 0] * scale                                  # (B,H)
        else:
            cC_n, kR_n, cV_n = cur_lat
            s_cur = ((qC[:, :, 0] * cC_n[:, None, 0].to(qC.dtype)).sum(-1).float()
                     + (qR[:, :, 0] * kR_n[:, None, 0].to(qR.dtype)).sum(-1).float()) * scale  # (B,H)
        M = torch.maximum(ms.amax(-1), s_cur)                                                   # (B,H)
        w = torch.exp(ms - M[..., None])
        l_lat = (ls * w).sum(-1)
        acc_lat = (accs * w[..., None]).sum(2)                                                  # (B,H,dv)
        p_cur = torch.exp(s_cur - M)                                                            # (B,H)
        if cur_true is not None:
            out_cur = p_cur[..., None] * v_cur[:, :, 0].float()                                 # (B,H,hd)
            l = l_lat + p_cur
        else:
            acc_lat = acc_lat + p_cur[..., None] * cV_n[:, None, 0].float()
            l_lat = l_lat + p_cur
            out_cur = 0.0
            l = l_lat
        out = torch.einsum("bhv,hdv->bhd", acc_lat.to(WUV.dtype), WUV).float() + l_lat[..., None] * muV[None].float() + out_cur
        out = out / l[..., None]
        return out.to(q.dtype)[:, :, None, :].transpose(1, 2).contiguous()                     # (B,1,H,hd)

    @torch.no_grad()
    def _partial_latent(self, d, t, key, value):
        """Latent of the CURRENT chunk from the loops seen so far (0..t) of layer d, with the not-yet-computed
        loops t+1..T-1 filled by the codec's per-loop mean (their centered contribution is then zero for the
        content/value latents). Lets pass 1 attend the token's own key/value in latent space, in the same
        calibrated score space as the past; exact once t == T-1."""
        B, H, n, hd = key.shape
        c = self.codecs[d]
        muk = c.mu_k.view(H, self.T, hd).to(key.dtype)
        muv = c.mu_v.view(H, self.T, hd).to(value.dtype)
        ks, vs = [], []
        for tt in range(self.T):
            if tt < t:
                kk, vv = self._kbuf[tt * self.D + d], self._vbuf[tt * self.D + d]
            elif tt == t:
                kk, vv = key, value
            else:
                kk = muk[None, :, tt][:, :, None, :].expand(B, H, n, hd)
                vv = muv[None, :, tt][:, :, None, :].expand(B, H, n, hd)
            ks.append(kk.transpose(1, 2).reshape(B * n, H, hd))
            vs.append(vv.transpose(1, 2).reshape(B * n, H, hd))
        ks = torch.stack(ks, 2); vs = torch.stack(vs, 2)                       # (B*n,H,T,hd)
        pos = self._cur_pos
        return self._encode_all([(ks, vs)], B, n, self._cos, self._sin, pos)[0]

    def _stacks(self, B, n):
        """Captured (T*D) pre-RoPE (B,n,proj) -> per-layer (B*n, H, T, hd) stacks."""
        out = []
        for d in range(self.D):
            ks = torch.stack([self._kbuf[t * self.D + d].transpose(1, 2).reshape(B * n, self.H, self.hd)
                              for t in range(self.T)], 2)
            vs = torch.stack([self._vbuf[t * self.D + d].transpose(1, 2).reshape(B * n, self.H, self.hd)
                              for t in range(self.T)], 2)
            out.append((ks, vs))
        return out

    def _encode_all(self, stacks, B, n, cos_tab, sin_tab, pos):
        """-> per layer (cC (B,n,dc), kRr (B,n,dr) ROTATED at RoPE positions `pos`, cV (B,n,dv)).
        `pos`: int (absolute start, shared across rows) or (B,n) per-row positions."""
        if isinstance(pos, int):
            cs, sn = self.attn.sub_cos_sin(cos_tab[pos:pos + n], sin_tab[pos:pos + n])       # (n,dr)
        else:
            cs, sn = self.attn.sub_cos_sin(cos_tab[pos], sin_tab[pos])                       # (B,n,dr)
        out = []
        for d, (ks, vs) in enumerate(stacks):
            cC, kR, cV = self.codecs[d].encode(ks.float(), vs.float())
            kR = _rope(kR.reshape(B, n, -1), cs.float(), sn.float())
            out.append((cC.reshape(B, n, -1), kR, cV.reshape(B, n, -1)))
        return out

    def _rope_tables(self, n):
        pos = torch.arange(n, device=self.dev).unsqueeze(0)
        dummy = torch.zeros(1, 1, device=self.dev, dtype=self.mdtype)
        cos, sin = self.rotary_emb(dummy, pos)
        return cos[0], sin[0]


class LLADSwap(_LLADRunnerBase):
    """Teacher-forced LLA-D forward: pass 1 = teacher (captures pre-RoPE K/V stacks), pass 2 = the frozen
    model attending through the decoupled latents of the same sequence (causal). With diag_true=True (the
    SERVED semantics) each position attends its own key/value as the true ones and every other position through
    latents, which is exactly what a single-pass streaming decoder can compute; with diag_true=False the
    diagonal is latent too (oracle-only semantics). Differentiable w.r.t. the codec parameters."""

    def __init__(self, teacher, codecs, cfg, *, chunk=2048, use_kernel=True, diag_true=None, self_latents=None):
        super().__init__(teacher, codecs, cfg, chunk=chunk, use_kernel=use_kernel)
        self.diag_true = bool(getattr(cfg, "diag_true", False)) if diag_true is None else bool(diag_true)
        # self_latents: after the latent pass, re-encode the latents from the SWAPPED model's own K/V trajectories
        # (what a streaming decoder stores) and run one more pass on them — the exposure-consistent objective
        self.self_latents = bool(getattr(cfg, "self_latents", False)) if self_latents is None else bool(self_latents)

    def forward_pair(self, input_ids, attention_mask=None, *, grad=False, record_attn=False):
        """Returns (teacher_logits, swapped_logits, keep_mask, teacher_attn, swapped_attn)."""
        B, S = input_ids.shape
        pad = attention_mask.bool() if attention_mask is not None else None
        # pass 1: plain teacher; capture stacks via the lla_d attention hook? No — the teacher must use its
        # own attention, so capture with forward hooks on k_proj/v_proj instead.
        from src.rmla.swap import _Recorder
        from scripts.train_rmla import AttnRecorder
        rec = _Recorder(self.teacher.layer_modules, r"(k_proj)$", r"(v_proj)$")
        arec = AttnRecorder(self.teacher.layer_modules, detach=True) if record_attn else None
        with torch.no_grad():
            base = self.model(input_ids, attention_mask=attention_mask, use_cache=False).logits
        rec.remove()
        if arec:
            arec.remove()
        kg, vg = rec.grid(rec.k_buf, self.T, self.D), rec.grid(rec.v_buf, self.T, self.D)
        stacks = []
        for d in range(self.D):
            ks = torch.stack([kg[t][d].reshape(B * S, self.H, self.hd) for t in range(self.T)], 2)
            vs = torch.stack([vg[t][d].reshape(B * S, self.H, self.hd) for t in range(self.T)], 2)
            stacks.append((ks, vs))
        del rec, kg, vg
        cos_tab, sin_tab = self._rope_tables(S)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            lat = self._encode_all(stacks, B, S, cos_tab, sin_tab, 0)
            del stacks
            mode = {"cur_lat": (lambda d: lat[d]), "pad_mask": pad, "diag_true": self.diag_true}
            if self.self_latents:
                # pass 2 (no grad): swapped model on teacher latents; capture ITS K/V trajectories; re-encode
                with torch.no_grad(), self._ctx(mode, capture=True):
                    self.model(input_ids, attention_mask=attention_mask, use_cache=False)
                    stacks2 = self._stacks(B, S)
                lat = self._encode_all(stacks2, B, S, cos_tab, sin_tab, 0)
                del stacks2
                mode = {"cur_lat": (lambda d: lat[d]), "pad_mask": pad, "diag_true": self.diag_true}
            arec2 = AttnRecorder(self.teacher.layer_modules, detach=False) if record_attn else None
            with self._ctx(mode, capture=False):
                swap = self.model(input_ids, attention_mask=attention_mask, use_cache=False).logits
            if arec2:
                arec2.remove()
        keep = pad.reshape(-1) if pad is not None else torch.ones(B * S, dtype=torch.bool, device=self.dev)
        return base, swap, keep, (arec.grid(self.T) if arec else None), (arec2.grid(self.T) if arec2 else None)

    @torch.no_grad()
    def logits(self, input_ids, attention_mask=None):
        return self.forward_pair(input_ids, attention_mask)[1]


class LLADLatentDecoder(_LLADRunnerBase):
    """Generation with a latents-only persistent store: per layer (cC, rotated kR, cV) per token."""

    def __init__(self, teacher, codecs, cfg, *, chunk=2048, prefill_chunk=1024, prefill_passes=2,
                 decode_passes=2, store_dtype=torch.bfloat16, use_kernel=True):
        super().__init__(teacher, codecs, cfg, chunk=chunk, use_kernel=use_kernel)
        assert decode_passes >= 1
        self.prefill_chunk, self.prefill_passes, self.decode_passes = prefill_chunk, prefill_passes, decode_passes
        self.store_dtype = store_dtype
        self.reset()

    # store
    def reset(self):
        self.B, self.L, self.cap = None, 0, 0
        self.cC, self.kR, self.cV = [], [], []
        self._pos = self._valid = self._nreal = None
        self._cos = self._sin = None

    def close(self):
        self.reset()
        torch.cuda.empty_cache()

    def _store_len(self):
        return self.L

    def latent_cache_bytes(self):
        if self.B is None:
            return 0
        el = torch.tensor([], dtype=self.store_dtype).element_size()
        return self.B * self.L * self.cfg.units_per_token_per_layer * el * self.D

    def reserve(self, B, n):
        self._ensure(B, n)

    def _ensure(self, B, need):
        if self.B is None:
            self.B = B
        assert B == self.B
        if need <= self.cap:
            return
        new_cap = max(need, 2 * self.cap, 256)

        def grow(old, w):
            out = []
            for d in range(self.D):
                buf = torch.empty(B, new_cap, w, device=self.dev, dtype=self.store_dtype)
                if old:
                    buf[:, : self.L] = old[d][:, : self.L]
                out.append(buf)
            return out

        self.cC, self.kR, self.cV = grow(self.cC, self.cfg.d_c), grow(self.kR, self.cfg.d_r), grow(self.cV, self.cfg.d_v)
        pos = torch.zeros(B, new_cap, dtype=torch.long, device=self.dev)
        val = torch.zeros(B, new_cap, dtype=torch.bool, device=self.dev)
        if self._pos is not None:
            pos[:, : self.L] = self._pos[:, : self.L]
            val[:, : self.L] = self._valid[:, : self.L]
        self._pos, self._valid = pos, val
        if self._nreal is None:
            self._nreal = torch.zeros(B, dtype=torch.long, device=self.dev)
        self.cap = new_cap
        self._cos, self._sin = self._rope_tables(new_cap)

    def _append(self, lat, pos, valid):
        B, n = lat[0][0].shape[:2]
        self._ensure(B, self.L + n)
        for d in range(self.D):
            self.cC[d][:, self.L: self.L + n] = lat[d][0].to(self.store_dtype)
            self.kR[d][:, self.L: self.L + n] = lat[d][1].to(self.store_dtype)
            self.cV[d][:, self.L: self.L + n] = lat[d][2].to(self.store_dtype)
        self._pos[:, self.L: self.L + n] = pos
        self._valid[:, self.L: self.L + n] = valid
        self._nreal = self._nreal + valid.long().sum(1)
        self.L += n

    def _past(self, d):
        L = self.L
        if L == 0:
            return None
        return (self.cC[d][:, :L], self.kR[d][:, :L], self.cV[d][:, :L])

    def _pad_mask(self, n):
        """(B, L+n) real-token mask for the current chunk, or None when everything is real."""
        v = torch.cat([self._valid[:, : self.L], self._cur_valid], 1)
        return None if bool(v.all()) else v

    @torch.no_grad()
    def _prefill_oracle(self, ids, valid):
        """Encode a prompt with the training semantics: pass 1 = the frozen TEACHER over the prompt (true K/V
        everywhere) to capture the loop trajectories; encode; pass 2 = the model attending every position through
        the latents (causal). Left padding: per-row positions, pads masked. Returns logits (B,S,V)."""
        from src.rmla.swap import _Recorder
        B, S = ids.shape
        pos = (valid.long().cumsum(1) - 1).clamp_min(0)
        attn_mask = valid.long()
        rec = _Recorder(self.teacher.layer_modules, r"(k_proj)$", r"(v_proj)$")
        try:
            self.model(ids, attention_mask=attn_mask, position_ids=pos, use_cache=False)
        finally:
            rec.remove()
        kg, vg = rec.grid(rec.k_buf, self.T, self.D), rec.grid(rec.v_buf, self.T, self.D)
        stacks = []
        for d in range(self.D):
            ks = torch.stack([kg[t][d].reshape(B * S, self.H, self.hd) for t in range(self.T)], 2)
            vs = torch.stack([vg[t][d].reshape(B * S, self.H, self.hd) for t in range(self.T)], 2)
            stacks.append((ks, vs))
        del rec, kg, vg
        self._ensure(B, S)
        lat = self._encode_all(stacks, B, S, self._cos, self._sin, pos)
        del stacks
        pm = None if bool(valid.all()) else valid
        self._cur_valid = valid
        with self._ctx({"cur_lat": (lambda d: lat[d]), "pad_mask": pm, "diag_true": bool(getattr(self.cfg, "diag_true", False))},
                       capture=False):
            out = self.model(ids, attention_mask=attn_mask, position_ids=pos, use_cache=False)
        self._append(lat, pos, valid)
        self._cur_valid = None
        return out.logits

    @torch.no_grad()
    def _forward_chunk(self, ids, passes, valid=None):
        """Decode one chunk (normally one token) against the latent store. Pass 1 attends the PAST ONLY in latent
        space (the token does not see itself; true-key scores are not calibrated against LLA-D's latent-space
        scores) to obtain the token's loop trajectory; pass 2 attends past + own latents (training semantics).
        passes=1 returns the pass-1 logits (fast but inconsistent: no self-attention on the new token)."""
        B, n = ids.shape
        self._ensure(B, self.L + n)
        if valid is None:
            valid = torch.ones(B, n, dtype=torch.bool, device=ids.device)
        self._cur_valid = valid
        pos = (self._nreal[:, None] + valid.long().cumsum(1) - 1).clamp_min(0)      # per-row RoPE positions
        pm = self._pad_mask(n)
        self._cur_pos = pos
        if getattr(self.cfg, "diag_true", False):
            # served semantics (codec trained for it): past via latents, own key/value true -> single pass exact
            mode1 = {"past": self._past, "pad_mask": pm, "cur_true": True}
            passes = 1
        else:
            mode1 = {"past": self._past, "pad_mask": pm, "cur_partial": True}        # oracle-trained codec (approx.)
        if self.L == 0:
            mode1["cur_true"] = True                                                 # empty store: teacher attention
        with self._ctx(mode1, capture=True):
            out = self.model(ids, position_ids=pos, use_cache=False)
        stacks = self._stacks(B, n)
        lat = self._encode_all(stacks, B, n, self._cos, self._sin, pos)
        del stacks
        # refinement passes: attend past + the token's OWN latents, re-encode from the refined trajectory
        # (fixed-point iteration towards the trajectory the token would have under its own latent); the last
        # pass produces the logits and the stored latent
        for k in range(1, passes):
            last = (k == passes - 1)
            with self._ctx({"past": self._past, "cur_lat": (lambda d: lat[d]), "pad_mask": pm}, capture=True):
                out = self.model(ids, position_ids=pos, use_cache=False)
            stacks = self._stacks(B, n)
            lat = self._encode_all(stacks, B, n, self._cos, self._sin, pos)
            del stacks
        self._append(lat, pos, valid)
        self._cur_valid = None
        return out.logits

    @torch.no_grad()
    def prefill(self, input_ids, attention_mask=None, position_ids=None):
        """Oracle two-pass prompt encoding (teacher forward -> latents -> all-latent pass); left-pad aware."""
        B, S = input_ids.shape
        if self.B != B or self.L != 0:
            self.reset()
        self._ensure(B, S)
        valid = attention_mask.bool() if attention_mask is not None else torch.ones(B, S, dtype=torch.bool, device=input_ids.device)
        return self._prefill_oracle(input_ids, valid), None

    @torch.no_grad()
    def decode_step(self, next_tok, *args, **kwargs):
        return self._forward_chunk(next_tok, self.decode_passes)

    @torch.no_grad()
    def generate(self, input_ids, attention_mask=None, *, max_new_tokens=256, do_sample=False,
                 temperature=1.0, top_p=1.0, eos_token_id=None, stop_on_eos=True, tokenizer=None,
                 stop_strings=None, evictor=None):
        from src.rmla.cached_decode import RMLACachedDecoder
        assert evictor is None
        B, S = input_ids.shape
        dev = input_ids.device
        self.reset()
        self.reserve(B, S + max_new_tokens)
        logits, _ = self.prefill(input_ids, attention_mask)
        cur = RMLACachedDecoder._pick(logits[:, -1, :], do_sample, temperature, top_p)
        gen = [cur]
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        stops = [s for s in (stop_strings or []) if s] if tokenizer is not None else []
        for _ in range(max_new_tokens - 1):
            if eos_token_id is not None:
                done |= cur.squeeze(1) == eos_token_id
            if stops:
                seq = torch.cat(gen, 1)
                for b in range(B):
                    if not done[b] and any(s in tokenizer.decode(seq[b, -32:].tolist(), skip_special_tokens=True)
                                           for s in stops):
                        done[b] = True
            if stop_on_eos and bool(done.all()):
                break
            logits = self.decode_step(cur)
            nxt = RMLACachedDecoder._pick(logits[:, -1, :], do_sample, temperature, top_p)
            if eos_token_id is not None:
                nxt = torch.where(done.unsqueeze(1), torch.full_like(nxt, eos_token_id), nxt)
            cur = nxt
            gen.append(cur)
        return torch.cat(gen, 1)

    # serving bench
    @torch.no_grad()
    def bench_alloc(self, B, L, headroom=0):
        self.reset()
        self._ensure(B, L + headroom)
        for d in range(self.D):
            self.cC[d][:, :L].normal_(); self.kR[d][:, :L].normal_(); self.cV[d][:, :L].normal_()
        self.L = L
        self._pos[:, :L] = torch.arange(L, device=self.dev)
        self._valid[:, :L] = True
        self._nreal[:] = L

    @torch.no_grad()
    def bench_step(self, tok=None):
        if tok is None:
            tok = torch.randint(0, self.model.config.vocab_size, (self.B, 1), device=self.dev)
        return self.decode_step(tok)

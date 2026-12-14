"""Latent-store decoder for the LLA codec: end-to-end decoding whose ONLY persistent per-request state
is the latent cache (c_k: r_k, c_v: r_v per token / head / layer, shared across the T loops).

Re-implementation (2026-09) of the decoder built and validated on 2026-06-23 (docs/rmla_paper_progress.md,
"Latent-cache decoder (#1)"); that source lived only in an uncommitted `src/` tree and was lost with the box.

What the frozen model sees is unchanged: at loop t, layer d, the attention over past tokens uses
    K̂_t(j) = RoPE_j( c_k(j) W_up,k[t]^T + mu_k[t] ),      V̂_t(j) = c_v(j) W_up,v[t]^T + mu_v[t],
exactly the reconstruction the codec was trained through (`src/rmla/swap.py`, `train_rmla.py`) and exactly
what `RMLACachedDecoder` stores in its FULL post-RoPE cache. The difference is purely representational:

  * `RMLACachedDecoder` caches the reconstructed K̂/V̂ for every (loop, layer)  -> teacher-sized cache, no
    memory saving (it is the *quality* decoder used for the paper's accuracy numbers).
  * `RMLALatentDecoder` (this file) caches only (c_k, c_v) and reconstructs ON READ, tile by tile inside the
    attention: K is up-projected + RoPE'd per chunk of `chunk` past positions (transient O(chunk*hd)), V is
    ABSORBED (attend over c_v, up-project the aggregate once: sum_j p_j (c_j U^T + mu) = (sum_j p_j c_j) U^T +
    (sum_j p_j) mu). Full K/V is never instantiated for the whole context. Persistent memory is therefore the
    exact rho-times-smaller latent store of Eq. (ratio) in the paper.

Mechanics. The decoder registers a custom attention implementation ("lla_latent") with transformers and flips
`model.config._attn_implementation` to it for the duration of a forward, so the *unmodified* Ouro forward
(embeddings, all T x D blocks, MLPs, norms, LM head) runs end to end; only the attention read is replaced.
Each block's attention receives the current chunk's own (post-RoPE) K/V from the model and reads the past
from the latent store with an online softmax across store chunks. The current chunk's pre-RoPE K_t/V_t are
captured with forward hooks on k_proj/v_proj (one fire per (loop, layer)), encoded with the trained codec
after the T-loop trajectory is complete (the "one-token scratchpad" of the paper), and appended to the store.

Two fidelity settings, per stage:
  passes=1  the current chunk attends to its OWN true K/V within the chunk (past = reconstruction). For
            decode (chunk = 1 token) this is the single-pass "fast" decoder: only the diagonal is un-reconstructed.
  passes=2  after capture+encode, the chunk is re-run with k_proj/v_proj outputs forced to the reconstruction
            (`RMLACachedDecoder` semantics: every attended key/value, including the diagonal, is the codec's).
Defaults: prefill_passes=2 (matches the cached decoder's faithful prompt encoding), decode_passes=1.

Batching: left-padded batches are supported (lm-eval style): pad slots stay in the store for alignment but are
never attended, and every row carries its own RoPE positions (real-token ordinals).
"""
from __future__ import annotations

import math
import sys
from contextlib import contextmanager

import torch

from src.rmla.swap import _find_one
from src.rmla.lora import set_lora

IMPL_NAME = "lla_latent"
_ACTIVE: dict = {"dec": None}
_KERNEL_OK: dict = {"ok": True, "err": None}   # flips to False (with the error) if the Triton read ever fails
_REGISTERED: dict = {"done": False}


def _dispatch_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    dec = _ACTIVE["dec"]
    if dec is None:
        raise RuntimeError("lla_latent attention called outside an RMLALatentDecoder forward")
    return dec._attention(module, query, key, value, scaling)


def _register_attention_impl():
    if _REGISTERED["done"]:
        return
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    ALL_ATTENTION_FUNCTIONS.register(IMPL_NAME, _dispatch_attention)
    # mask creation is keyed by the same name; we build our own causal mask, so any format is fine
    ALL_MASK_ATTENTION_FUNCTIONS.register(IMPL_NAME, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    _REGISTERED["done"] = True


def _rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope_k(k, cos, sin):
    """k: (B,H,c,hd); cos/sin: (c,hd) shared or (B,c,hd) per row -> RoPE'd k (rotate-half convention)."""
    if cos.dim() == 2:
        cos, sin = cos[None, None], sin[None, None]
    else:
        cos, sin = cos[:, None], sin[:, None]
    return (k * cos) + (_rotate_half(k) * sin)


def _rope_add_mu_eager(k, mu, cos, sin):
    """k: (B,H,c,hd) reconstructed pre-RoPE keys (without mean); mu: (1,H,1,hd); cos/sin: (B,1,c,hd) or (1,1,c,hd).
    Returns RoPE'd (k + mu). One fused elementwise pass when compiled."""
    k = k + mu
    return k * cos + _rotate_half(k) * sin


_COMPILED: dict = {"fn": None, "tried": False}


def _rope_add_mu(k, mu, cos, sin):
    import os
    if k.is_cuda and os.environ.get("RMLA_NO_COMPILE", "0") != "1":
        if not _COMPILED["tried"]:
            _COMPILED["tried"] = True
            try:
                _COMPILED["fn"] = torch.compile(_rope_add_mu_eager, dynamic=True)
            except Exception:   # noqa: BLE001
                _COMPILED["fn"] = None
        if _COMPILED["fn"] is not None:
            try:
                return _COMPILED["fn"](k, mu, cos, sin)
            except Exception:   # noqa: BLE001  (fall back to eager on any compile/runtime issue)
                _COMPILED["fn"] = None
    return _rope_add_mu_eager(k, mu, cos, sin)


class RMLALatentDecoder:
    def __init__(self, teacher, codecs, *, chunk: int = 1024, prefill_chunk: int = 1024,
                 store_dtype=torch.bfloat16, prefill_passes: int = 2, decode_passes: int = 1,
                 use_kernel: bool = True, use_absorb: bool = False, window: int = 0,
                 k_pat: str = r"(k_proj|key_proj|Wk|w_k)$", v_pat: str = r"(v_proj|value_proj|Wv|w_v)$"):
        assert prefill_passes in (1, 2) and decode_passes in (1, 2)
        # window > 0: hybrid store -- the EXACT pre-RoPE K/V of the most recent `window` tokens are kept in a ring
        # buffer next to the latent store and read exactly; older tokens are read through latents. This caps the
        # depth of the exposure recursion (a generated token's K/V are computed from exact recent context) at a
        # memory cost of window x (full per-token K/V) per sequence.
        self.window = int(window)
        self.teacher, self.codecs = teacher, codecs
        self.model = teacher.model
        sh = teacher.shape
        self.T, self.D = sh.num_recurrent_steps, sh.num_layers
        self.H = sh.num_key_value_heads or sh.num_attention_heads
        cfg = self.model.config
        self.hd = cfg.head_dim
        if cfg.num_attention_heads != self.H:
            raise NotImplementedError("GQA (num_attention_heads != num_key_value_heads) not supported yet")
        self.layers = teacher.layer_modules
        self.k_pat, self.v_pat = k_pat, v_pat
        self.chunk, self.prefill_chunk = chunk, prefill_chunk
        self.prefill_passes, self.decode_passes = prefill_passes, decode_passes
        self.use_kernel, self.use_absorb = use_kernel, use_absorb   # use_kernel: fused Triton decode read
        self.kernel_block = 32
        if use_kernel:
            try:
                from src.rmla.latent_kernel import HAVE_TRITON
                if not HAVE_TRITON:
                    self.use_kernel = False
            except Exception:   # noqa: BLE001
                self.use_kernel = False
        self.store_dtype = store_dtype
        self.mdtype = next(self.model.parameters()).dtype
        self.dev = next(codecs[0].parameters()).device
        self._init_tables(codecs)
        # the model's own RoPE (shared across loops: same position every loop)
        self.rotary_emb = self.model.model.rotary_emb
        from src.distillation.ouro_generate_patch import apply_ouro_generation_patch
        apply_ouro_generation_patch(self.model)   # harmless here; keeps cache-class patched for baselines
        _register_attention_impl()
        self.reset()

    # ── construction helpers ─────────────────────────────────────────────────────────────────────
    def _init_tables(self, codecs):
        """Stack per-layer codec decode params once: up (D,H,T,hd,r), mu (D,H,T,hd) in the store dtype."""
        self.rk, self.rv = codecs[0].k.r, codecs[0].v.r
        dt = self.store_dtype
        self.up_k = torch.stack([c.k.up.detach() for c in codecs]).to(self.dev, dt)
        self.up_v = torch.stack([c.v.up.detach() for c in codecs]).to(self.dev, dt)
        self.mu_k = torch.stack([c.k.mu.detach() for c in codecs]).to(self.dev, dt)
        self.mu_v = torch.stack([c.v.mu.detach() for c in codecs]).to(self.dev, dt)

    @classmethod
    def _bare(cls, codecs, *, T, D, H, hd, chunk=64, rope_theta=1e6, store_dtype=torch.bfloat16):
        """Model-free instance for unit-testing the attention math (no teacher / no transformers)."""
        self = cls.__new__(cls)
        self.teacher = self.model = None
        self.T, self.D, self.H, self.hd = T, D, H, hd
        self.codecs = codecs
        self.chunk, self.prefill_chunk = chunk, chunk
        self.prefill_passes, self.decode_passes = 2, 1
        self.use_kernel, self.kernel_block = False, 64
        self.window = 0
        self.store_dtype = store_dtype
        self.mdtype = store_dtype
        self.dev = next(codecs[0].parameters()).device
        self.rotary_emb = None
        self._rope_theta = rope_theta
        self._init_tables(codecs)
        self.reset()
        return self

    # ── latent store ─────────────────────────────────────────────────────────────────────────────
    def reset(self):
        self.B, self.L, self.cap = None, 0, 0
        self.ck, self.cv = [], []
        self._pos = self._valid = None      # (B,cap): RoPE position / real-token flag of each store slot
        self._nreal = None                  # (B,): real tokens seen per row (= next RoPE position)
        self._cos = self._sin = None
        self._tcount = [0] * self.D
        self._cur_valid = None
        self.kw = self.vw = None            # exact window rings: per layer (B,T,H,window,hd) pre-RoPE
        self._pos_ring = self._valid_ring = None
        self._ring_all_valid = True
        self._eyeT = None

    def window_bytes(self) -> int:
        if self.kw is None:
            return 0
        return sum(t.numel() * t.element_size() for t in self.kw) * 2

    def _push_window(self, kbuf, vbuf, B, n, pos, valid):
        """Write the chunk's TRUE pre-RoPE K/V (captured in pass 1) into the ring at slots (L+j) % window."""
        W, T, D, H, hd = self.window, self.T, self.D, self.H, self.hd
        if self.kw is None:
            self.kw = [torch.zeros(B, T, H, W, hd, device=self.dev, dtype=self.store_dtype) for _ in range(D)]
            self.vw = [torch.zeros(B, T, H, W, hd, device=self.dev, dtype=self.store_dtype) for _ in range(D)]
        j0 = max(0, n - W)                                   # only the last W tokens of a long chunk survive
        idx = ((self.L + torch.arange(j0, n, device=self.dev)) % W)
        if self._pos_ring is None:
            self._pos_ring = torch.zeros(B, W, dtype=torch.long, device=self.dev)
            self._valid_ring = torch.zeros(B, W, dtype=torch.bool, device=self.dev)
        # ring-aligned RoPE positions / validity of the slots (so the kernel can read the ring in place)
        self._pos_ring[:, idx] = pos[:, j0:]
        self._valid_ring[:, idx] = valid[:, j0:]
        self._ring_all_valid = self._ring_all_valid and bool(valid[:, j0:].all())
        for d in range(D):
            for t in range(T):
                k = kbuf[t * D + d].reshape(B, n, H, hd)[:, j0:].permute(0, 2, 1, 3).to(self.store_dtype)
                v = vbuf[t * D + d].reshape(B, n, H, hd)[:, j0:].permute(0, 2, 1, 3).to(self.store_dtype)
                self.kw[d][:, t, :, idx] = k
                self.vw[d][:, t, :, idx] = v

    def _window_term(self, q, m, l, acc_cur, d, t, scale, Wcur):
        """Merge the exact recent-window keys/values (store slots [L-Wcur, L)) into the running online-softmax
        state (m, l, acc_cur in hd space). Returns updated (m, l, acc_cur)."""
        L, W = self.L, self.window
        slots = torch.arange(L - Wcur, L, device=self.dev)
        idx = slots % W
        Kw = self.kw[d][:, t, :, idx]                                                     # (B,H,Wcur,hd) pre-RoPE
        Vw = self.vw[d][:, t, :, idx]
        pos = self._pos[:, slots]                                                         # (B,Wcur)
        cos, sin = self._cos[pos][:, None], self._sin[pos][:, None]                       # (B,1,Wcur,hd)
        Kw = Kw * cos + _rotate_half(Kw) * sin
        s_w = torch.matmul(q.to(Kw.dtype), Kw.transpose(2, 3)).float() * scale            # (B,H,n,Wcur)
        vmask = self._valid[:, slots]
        if not bool(vmask.all()):
            s_w = s_w.masked_fill(~vmask[:, None, None, :], float("-inf"))
        m_new = torch.maximum(m, s_w.amax(-1, keepdim=True))
        alpha = torch.exp(m - m_new)
        p_w = torch.exp(s_w - m_new)
        l = l * alpha + p_w.sum(-1, keepdim=True)
        acc_cur = acc_cur * alpha + torch.matmul(p_w.to(Vw.dtype), Vw).float()
        return m_new, l, acc_cur

    def close(self):
        self.reset()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _store_len(self) -> int:
        return self.L

    def latent_cache_bytes(self) -> int:
        """Exact bytes of the persistent latent store for the current context (both axes, all layers)."""
        if self.B is None:
            return 0
        el = torch.tensor([], dtype=self.store_dtype).element_size()
        return self.B * self.L * self.H * (self.rk + self.rv) * el * self.D

    def reserve(self, B: int, n: int):
        self._ensure(B, n)

    def _ensure(self, B: int, need: int):
        if self.B is None:
            self.B = B
        assert B == self.B, "batch size changed mid-context"
        if need <= self.cap:
            return
        new_cap = max(need, 2 * self.cap, 256)

        def grow(old, r):
            out = []
            for d in range(self.D):
                buf = torch.empty(B, self.H, new_cap, r, device=self.dev, dtype=self.store_dtype)   # head-major
                if old:
                    buf[:, :, : self.L] = old[d][:, :, : self.L]
                out.append(buf)
            return out

        self.ck, self.cv = grow(self.ck, self.rk), grow(self.cv, self.rv)
        pos = torch.zeros(B, new_cap, dtype=torch.long, device=self.dev)
        val = torch.zeros(B, new_cap, dtype=torch.bool, device=self.dev)
        if self._pos is not None:
            pos[:, : self.L] = self._pos[:, : self.L]
            val[:, : self.L] = self._valid[:, : self.L]
        self._pos, self._valid = pos, val
        if self._nreal is None:
            self._nreal = torch.zeros(B, dtype=torch.long, device=self.dev)
        self.cap = new_cap
        self._build_rope(new_cap)

    def _build_rope(self, n: int):
        if self.rotary_emb is not None:
            pos = torch.arange(n, device=self.dev).unsqueeze(0)
            dummy = torch.zeros(1, 1, device=self.dev, dtype=self.mdtype)
            cos, sin = self.rotary_emb(dummy, pos)            # (1,n,hd) in model dtype
            self._cos, self._sin = cos[0].to(self.store_dtype), sin[0].to(self.store_dtype)
        else:                                                  # bare/test mode: Llama-style table
            inv = 1.0 / (self._rope_theta ** (torch.arange(0, self.hd, 2, device=self.dev).float() / self.hd))
            f = torch.outer(torch.arange(n, device=self.dev).float(), inv)
            emb = torch.cat([f, f], -1)
            self._cos, self._sin = emb.cos().to(self.store_dtype), emb.sin().to(self.store_dtype)

    def _append(self, cks, cvs, pos=None, valid=None):
        """Append n slots. pos (B,n): RoPE position of each slot; valid (B,n): False for left-pad slots
        (kept in the store so rows stay aligned, never attended)."""
        B, n = cks[0].shape[:2]
        self._ensure(B, self.L + n)
        if pos is None:
            pos = (self._nreal[:, None] + torch.arange(n, device=self.dev)[None]).long()
        if valid is None:
            valid = torch.ones(B, n, dtype=torch.bool, device=self.dev)
        for d in range(self.D):   # cks/cvs: (B,n,H,r) -> store (B,H,n,r)
            self.ck[d][:, :, self.L: self.L + n] = cks[d].permute(0, 2, 1, 3).to(self.store_dtype)
            self.cv[d][:, :, self.L: self.L + n] = cvs[d].permute(0, 2, 1, 3).to(self.store_dtype)
        self._pos[:, self.L: self.L + n] = pos
        self._valid[:, self.L: self.L + n] = valid
        self._nreal = self._nreal + valid.long().sum(1)
        self.L += n

    # ── the attention read: current chunk (true or forced K/V) + past from latents ───────────────
    @torch.no_grad()
    def _attention(self, module, query, key, value, scaling):
        """query: (B,H,n,hd) post-RoPE; key/value: (B,H,n,hd) current chunk (post-RoPE K). Returns
        ((B,n,H,hd), None) like transformers' attention interface."""
        d = module.layer_idx
        t = self._tcount[d]
        self._tcount[d] = t + 1
        return self._attend(query, key, value, d, t, scaling)

    @torch.no_grad()
    def _attend(self, query, key, value, d, t, scaling=None):
        B, H, n, hd = query.shape
        L = self.L
        scale = scaling if scaling is not None else hd ** -0.5
        q = query
        # current chunk, causal within the chunk (the diagonal is always attended)
        s_cur = torch.matmul(q, key.transpose(2, 3)).float() * scale                  # (B,H,n,n)
        if n > 1:
            causal = torch.ones(n, n, device=q.device, dtype=torch.bool).tril()
            s_cur = s_cur.masked_fill(~causal, float("-inf"))
        cur_valid = self._cur_valid
        if cur_valid is not None and not bool(cur_valid.all()):
            # never attend to pad slots of the current chunk; a pad QUERY row must still have a finite
            # softmax, so keep its own diagonal (its output is discarded downstream)
            keymask = cur_valid[:, None, None, :] | torch.eye(n, device=q.device, dtype=torch.bool)[None, None]
            s_cur = s_cur.masked_fill(~keymask, float("-inf"))
        m = s_cur.amax(-1, keepdim=True)                                                # (B,H,n,1)
        p_cur = torch.exp(s_cur - m)
        l = p_cur.sum(-1, keepdim=True)
        acc_cur = torch.matmul(p_cur.to(value.dtype), value).float()                    # (B,H,n,hd)
        Wcur = min(self.window, L) if (self.window > 0 and self.kw is not None) else 0
        L_lat = L - Wcur                               # only older slots are read through latents
        if n == 1 and self.use_kernel and _KERNEL_OK["ok"] and q.is_cuda:
            # fused path: latent slots [0, L_lat) and the exact window [L_lat, L) are both read by the Triton kernel
            out = self._attend_kernel(q, m, l, acc_cur, d, t, scale, L_lat, Wcur)
            if out is not None:
                return out.to(query.dtype).transpose(1, 2).contiguous(), None
        if Wcur > 0:                                   # torch fallback: exact recent tokens merged into the current state
            m, l, acc_cur = self._window_term(q, m, l, acc_cur, d, t, scale, Wcur)
        if L_lat == 0:
            out = acc_cur / l
            return out.to(query.dtype).transpose(1, 2).contiguous(), None
        # past: online softmax over store chunks; K reconstructed per chunk, V absorbed in latent space
        upk_t = self.up_k[d, :, t].transpose(1, 2)                                        # (H,rk,hd)
        muk = self.mu_k[d, :, t][None, :, None, :]                                        # (1,H,1,hd)
        ck_d, cv_d = self.ck[d], self.cv[d]                                               # (B,H,cap,r) head-major
        acc_lat = torch.zeros(B, H, n, self.rv, device=q.device, dtype=torch.float32)
        l_past = torch.zeros_like(l)
        qd = q.to(upk_t.dtype)
        all_valid = bool(self._valid[:, :L_lat].all())
        for s in range(0, L_lat, self.chunk):
            e = min(s + self.chunk, L_lat)
            Kc = torch.matmul(ck_d[:, :, s:e], upk_t)                                   # (B,H,c,hd) contiguous
            pos = self._pos[:, s:e]
            Kc = _rope_add_mu(Kc, muk, self._cos[pos][:, None], self._sin[pos][:, None])  # fused (+mu, RoPE)
            s_c = torch.matmul(qd, Kc.transpose(2, 3)).float() * scale                  # (B,H,n,c)
            if not all_valid:
                s_c = s_c.masked_fill(~self._valid[:, None, None, s:e], float("-inf"))
            m_new = torch.maximum(m, s_c.amax(-1, keepdim=True))
            alpha = torch.exp(m - m_new)
            p_c = torch.exp(s_c - m_new)
            pc_sum = p_c.sum(-1, keepdim=True)
            l = l * alpha + pc_sum
            l_past = l_past * alpha + pc_sum
            acc_cur = acc_cur * alpha
            acc_lat = acc_lat * alpha + torch.matmul(p_c.to(cv_d.dtype), cv_d[:, :, s:e]).float()   # (B,H,n,c)@(B,H,c,rv)
            m = m_new
        upv, muv = self.up_v[d, :, t], self.mu_v[d, :, t]                                # (H,hd,rv),(H,hd)
        out_lat = torch.einsum("bhnr,hdr->bhnd", acc_lat.to(upv.dtype), upv).float() \
            + l_past * muv[None, :, None, :].float()
        out = (acc_cur + out_lat) / l
        return out.to(query.dtype).transpose(1, 2).contiguous(), None

    @torch.no_grad()
    def _attend_kernel(self, q, m_cur, p_cur, acc_cur, d, t, scale, L=None, Wcur=0):
        """Fused Triton read of the past: latent slots [0, L) (K reconstructed on read, V aggregated in latent
        space) and, if Wcur > 0, the exact window slots [L, L+Wcur) read by the same kernel with an identity
        up-projection (rank = hd), merged with the current state. q (B,H,1,hd); m_cur (B,H,1,1) running max;
        p_cur (B,H,1,1) probability mass of the current state relative to m_cur; acc_cur (B,H,1,hd)."""
        try:
            from src.rmla.latent_kernel import lla_decode_read
            B, H, _, hd = q.shape
            L = self.L if L is None else L
            q0 = q[:, :, 0]
            ms = None
            if L > 0:
                all_valid = bool(self._valid[:, :L].all())
                ms, ls, accs = lla_decode_read(q0, self.ck[d], self.cv[d], self.up_k[d, :, t].transpose(1, 2),
                                               self.mu_k[d, :, t], self._cos, self._sin, self._pos,
                                               None if all_valid else self._valid, L, scale, block_n=self.kernel_block,
                                               variant=2, num_warps=4, num_stages=3, target_programs=8192)
            mw = None
            if Wcur > 0:
                # the ring holds exactly the window slots [L, L+Wcur) (all W ring slots once full); read it in place
                Kw, Vw = self.kw[d][:, t], self.vw[d][:, t]          # (B,H,W,hd) strided views, pre-RoPE
                pos_w = self._pos_ring
                val_w = None if self._ring_all_valid else self._valid_ring
                if not hasattr(self, "_eyeT") or self._eyeT is None:
                    self._eyeT = torch.eye(hd, device=self.dev, dtype=self.up_k.dtype).expand(H, hd, hd).contiguous()
                    self._zero_mu = torch.zeros(H, hd, device=self.dev, dtype=self.mu_k.dtype)
                mw, lw, accw = lla_decode_read(q0, Kw, Vw, self._eyeT, self._zero_mu, self._cos, self._sin, pos_w,
                                               val_w, Wcur, scale, block_n=self.kernel_block, variant=2, num_warps=4,
                                               num_stages=3, target_programs=8192)
        except Exception as e:   # noqa: BLE001 — never fail decoding because of the kernel: fall back to torch
            _KERNEL_OK["ok"] = False
            _KERNEL_OK["err"] = repr(e)
            return None
        # merge all partials with the current-state term (all fp32)
        M = m_cur[:, :, 0, 0]
        if ms is not None:
            M = torch.maximum(M, ms.amax(-1))
        if mw is not None:
            M = torch.maximum(M, mw.amax(-1))
        pc = p_cur[:, :, 0, 0] * torch.exp(m_cur[:, :, 0, 0] - M)                           # rescale current mass
        acc = acc_cur[:, :, 0] * torch.exp(m_cur[:, :, 0, 0] - M)[..., None]                # (B,H,hd)
        l = pc
        if ms is not None:
            w = torch.exp(ms - M[..., None])                                                # (B,H,S)
            l_past = (ls * w).sum(-1)                                                       # (B,H)
            acc_lat = (accs * w[..., None]).sum(2)                                          # (B,H,rv)
            upv, muv = self.up_v[d, :, t], self.mu_v[d, :, t]                                # (H,hd,rv),(H,hd)
            acc = acc + torch.einsum("bhr,hdr->bhd", acc_lat.to(upv.dtype), upv).float() + l_past[..., None] * muv[None].float()
            l = l + l_past
        if mw is not None:
            w = torch.exp(mw - M[..., None])
            l = l + (lw * w).sum(-1)
            acc = acc + (accw * w[..., None]).sum(2)                                        # already in hd space
        out = acc / l[..., None]
        return out[:, :, None, :]                                                           # (B,H,1,hd)

    # ── reference: attention over the fully reconstructed past (test oracle only) ────────────────
    @torch.no_grad()
    def reconstruct_full(self, d: int, t: int):
        """Materialize this layer/loop's past K̂ (post-RoPE) and V̂ from the store: (B,H,L,hd) each."""
        L = self.L
        K = torch.matmul(self.ck[d][:, :, :L], self.up_k[d, :, t].transpose(1, 2)) + self.mu_k[d, :, t][None, :, None, :]
        pos = self._pos[:, :L]
        K = _apply_rope_k(K, self._cos[pos], self._sin[pos])
        V = torch.matmul(self.cv[d][:, :, :L], self.up_v[d, :, t].transpose(1, 2)) + self.mu_v[d, :, t][None, :, None, :]
        return K, V

    @torch.no_grad()
    def _attend_reference(self, query, key, value, d, t, scaling=None):
        B, H, n, hd = query.shape
        scale = scaling if scaling is not None else hd ** -0.5
        K, V = self.reconstruct_full(d, t)
        Kall = torch.cat([K, key], 2)
        Vall = torch.cat([V, value], 2)
        s = torch.matmul(query.to(Kall.dtype), Kall.transpose(2, 3)).float() * scale    # (B,H,n,L+n)
        if n > 1:
            L = K.shape[2]
            causal = torch.ones(n, n, device=query.device, dtype=torch.bool).tril()
            full = torch.ones(n, L + n, device=query.device, dtype=torch.bool)
            full[:, L:] = causal
            s = s.masked_fill(~full, float("-inf"))
        p = torch.softmax(s, -1)
        out = torch.matmul(p.to(Vall.dtype), Vall).float()
        return out.to(query.dtype).transpose(1, 2).contiguous()

    @torch.no_grad()
    def assert_matches_full(self, B=2, L=64, n=3, tol=2e-2):
        """Correctness gate: chunked-K + absorbed-V online-softmax read == attention over the fully
        reconstructed past plus the causal current chunk, for random latents. Returns max abs error."""
        self.reset()
        self._ensure(B, L)
        for d in range(self.D):
            self.ck[d][:, :, :L].normal_()
            self.cv[d][:, :, :L].normal_()
        self.L = L
        self._pos[:, :L] = torch.arange(L, device=self.dev)
        self._valid[:, :L] = True
        self._nreal[:] = L
        q = torch.randn(B, self.H, n, self.hd, device=self.dev, dtype=self.store_dtype)
        k = torch.randn(B, self.H, n, self.hd, device=self.dev, dtype=self.store_dtype)
        v = torch.randn(B, self.H, n, self.hd, device=self.dev, dtype=self.store_dtype)
        err = 0.0
        for d in range(self.D):
            for t in range(self.T):
                a, _ = self._attend(q, k, v, d, t)
                r = self._attend_reference(q, k, v, d, t)
                err = max(err, (a.float() - r.float()).abs().max().item())
        self.reset()
        assert err < tol, f"latent read != full-reconstruction attention: max err {err:.4f}"
        return err

    # ── running the real model ───────────────────────────────────────────────────────────────────
    @contextmanager
    def _latent_ctx(self):
        cfg = self.model.config
        prev_impl, prev_dec = cfg._attn_implementation, _ACTIVE["dec"]
        cfg._attn_implementation = IMPL_NAME
        _ACTIVE["dec"] = self
        self._tcount = [0] * self.D
        try:
            yield
        finally:
            cfg._attn_implementation = prev_impl
            _ACTIVE["dec"] = prev_dec

    def _capture_hooks(self, kbuf, vbuf):
        handles = []
        for d in range(self.D):
            km, vm = _find_one(self.layers[d], self.k_pat), _find_one(self.layers[d], self.v_pat)
            handles.append(km.register_forward_hook(lambda mod, inp, out, buf=kbuf: buf.append(out)))
            handles.append(vm.register_forward_hook(lambda mod, inp, out, buf=vbuf: buf.append(out)))
        return handles

    def _force_hooks(self, khat, vhat):
        """Replace k_proj/v_proj outputs of the current chunk with the (pre-RoPE) reconstruction."""
        handles, counters = [], {}

        def mk(store, d):
            counters[(id(store), d)] = 0

            def hook(module, inp, out):
                t = counters[(id(store), d)]
                counters[(id(store), d)] = t + 1
                return store[(t, d)].to(out.dtype)
            return hook

        for d in range(self.D):
            km, vm = _find_one(self.layers[d], self.k_pat), _find_one(self.layers[d], self.v_pat)
            handles.append(km.register_forward_hook(mk(khat, d)))
            handles.append(vm.register_forward_hook(mk(vhat, d)))
        return handles

    @torch.no_grad()
    def _encode(self, kbuf, vbuf, B, n):
        """(T*D) captured (B,n,proj) pre-RoPE K/V -> per-layer latents (B,n,H,r) fp32 via the trained codec."""
        T, D, H, hd = self.T, self.D, self.H, self.hd
        if len(kbuf) != T * D or len(vbuf) != T * D:
            raise RuntimeError(f"expected {T*D} k/v_proj fires, got {len(kbuf)}/{len(vbuf)}")
        cks, cvs = [], []
        for d in range(D):
            ks = torch.stack([kbuf[t * D + d].reshape(B * n, H, hd) for t in range(T)], 2).float()  # (B*n,H,T,hd)
            vs = torch.stack([vbuf[t * D + d].reshape(B * n, H, hd) for t in range(T)], 2).float()
            ck, cv = self.codecs[d].encode(ks, vs)
            cks.append(ck.reshape(B, n, H, self.rk))
            cvs.append(cv.reshape(B, n, H, self.rv))
        return cks, cvs

    @torch.no_grad()
    def _reconstruct_for_forcing(self, cks, cvs, B, n):
        T, D, H, hd = self.T, self.D, self.H, self.hd
        khat, vhat = {}, {}
        for d in range(D):
            kr = self.codecs[d].k.decode_all(cks[d].reshape(B * n, H, self.rk))   # (B*n,H,T,hd) fp32
            vr = self.codecs[d].v.decode_all(cvs[d].reshape(B * n, H, self.rv))
            for t in range(T):
                khat[(t, d)] = kr[:, :, t].reshape(B, n, H * hd).to(self.mdtype)
                vhat[(t, d)] = vr[:, :, t].reshape(B, n, H * hd).to(self.mdtype)
        return khat, vhat

    @torch.no_grad()
    def _forward_chunk(self, ids, passes: int, valid=None):
        """Run `ids` (B,n) as the next chunk of the context: past = latent store, then append the chunk's
        latents. `valid` (B,n) marks real tokens (False = left pad). Returns logits (B,n,V)."""
        B, n = ids.shape
        self._ensure(B, self.L + n)
        if valid is None:
            valid = torch.ones(B, n, dtype=torch.bool, device=ids.device)
        # per-row RoPE position of each chunk slot = (#real tokens before it); pads get a harmless 0
        pos = (self._nreal[:, None] + valid.long().cumsum(1) - 1).clamp_min(0)
        self._cur_valid = valid
        kbuf, vbuf = [], []
        handles = self._capture_hooks(kbuf, vbuf)
        # pass 1 computes the chunk's own K/V: TEACHER (adapters off) while prefilling the prompt, STUDENT
        # (adapters on) for generated tokens -- the semantics native training used
        set_lora(self.layers, not getattr(self, "_prefilling", False))
        try:
            with self._latent_ctx():
                out = self.model(ids, position_ids=pos, use_cache=False)
        finally:
            set_lora(self.layers, False)
            for h in handles:
                h.remove()
        cks, cvs = self._encode(kbuf, vbuf, B, n)
        if passes == 2:
            khat, vhat = self._reconstruct_for_forcing(cks, cvs, B, n)
            handles = self._force_hooks(khat, vhat)
            set_lora(self.layers, True)              # pass 2: the student reads latents
            try:
                with self._latent_ctx():
                    out = self.model(ids, position_ids=pos, use_cache=False)
            finally:
                set_lora(self.layers, False)
                for h in handles:
                    h.remove()
            del khat, vhat
        if self.window > 0:
            # push the chunk's TRUE K/V into the exact ring only after ALL passes over this chunk have read the
            # window (in pass 2 the current token must still be the diagonal, not a window slot)
            self._push_window(kbuf, vbuf, B, n, pos, valid)
        del kbuf, vbuf
        self._cur_valid = None
        self._append(cks, cvs, pos, valid)
        return out.logits

    # ── public API (mirrors RMLACachedDecoder / the June scripts) ───────────────────────────────
    @torch.no_grad()
    def prefill(self, input_ids, attention_mask=None, position_ids=None):
        """Encode the prompt into the latent store in chunks of `prefill_chunk`. Returns (logits of the
        last chunk, None) — the second element keeps the (logits, cache) call shape of the other decoders;
        the cache IS this object."""
        B, S = input_ids.shape
        if self.B != B or self.L != 0:
            self.reset()
        self._ensure(B, S)
        valid = attention_mask.bool() if attention_mask is not None else torch.ones(B, S, dtype=torch.bool, device=input_ids.device)
        logits = None
        self._prefilling = True
        try:
            for s in range(0, S, self.prefill_chunk):
                e = min(s + self.prefill_chunk, S)
                logits = self._forward_chunk(input_ids[:, s:e], self.prefill_passes, valid[:, s:e])
        finally:
            self._prefilling = False
        return logits, None

    @torch.no_grad()
    def decode_step(self, next_tok, *args, **kwargs):
        """One decode step: (B,1) token ids -> logits (B,1,V). Appends the token's latents to the store."""
        return self._forward_chunk(next_tok, self.decode_passes)

    decode_step_latent = decode_step   # name used by the June scripts

    @torch.no_grad()
    def generate(self, input_ids, attention_mask=None, *, max_new_tokens=256, do_sample=False,
                 temperature=1.0, top_p=1.0, eos_token_id=None, stop_on_eos=True, tokenizer=None,
                 stop_strings=None, evictor=None):
        from src.rmla.cached_decode import RMLACachedDecoder
        assert evictor is None, "token eviction not supported in the latent decoder"
        B, S = input_ids.shape
        dev = input_ids.device
        self.reset()
        self.reserve(B, S + max_new_tokens)
        logits, _ = self.prefill(input_ids, attention_mask)
        cur = RMLACachedDecoder._pick(logits[:, -1, :], do_sample, temperature, top_p)
        gen = [cur]
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        stops = [s for s in (stop_strings or []) if s] if tokenizer is not None else []

        def _update_stop(g):
            if not stops:
                return
            seq = torch.cat(g, dim=1)
            for b in range(B):
                if done[b]:
                    continue
                text = tokenizer.decode(seq[b, -32:].tolist(), skip_special_tokens=True)
                if any(s in text for s in stops):
                    done[b] = True

        for _ in range(max_new_tokens - 1):
            if eos_token_id is not None:
                done |= cur.squeeze(1) == eos_token_id
            _update_stop(gen)
            if stop_on_eos and bool(done.all()):
                break
            logits = self.decode_step(cur)
            nxt = RMLACachedDecoder._pick(logits[:, -1, :], do_sample, temperature, top_p)
            if eos_token_id is not None:
                nxt = torch.where(done.unsqueeze(1), torch.full_like(nxt, eos_token_id), nxt)
            cur = nxt
            gen.append(cur)
        return torch.cat(gen, dim=1)

    # ── serving-bench helpers: fabricated context, REAL end-to-end decode steps ─────────────────
    @torch.no_grad()
    def bench_alloc(self, B: int, L: int, headroom: int = 0):
        """Fill the store with a random L-token context for batch B (the decode steady state does not
        depend on the values, only on the dims). `headroom` pre-reserves capacity for decode steps."""
        self.reset()
        self._ensure(B, L + headroom)
        for d in range(self.D):
            self.ck[d][:, :, :L].normal_()
            self.cv[d][:, :, :L].normal_()
        self.L = L
        self._pos[:, :L] = torch.arange(L, device=self.dev)
        self._valid[:, :L] = True
        self._nreal[:] = L

    @torch.no_grad()
    def bench_step(self, tok=None):
        """One real end-to-end decode step over the current store (embeddings, T x D blocks with latent
        attention reads, MLPs, LM head, encode + append). Returns logits (B,1,V)."""
        if tok is None:
            vocab = self.model.config.vocab_size
            tok = torch.randint(0, vocab, (self.B, 1), device=self.dev)
        return self.decode_step(tok)

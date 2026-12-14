"""CPU unit tests for the LLA-D attention read (src/rmla/decoupled_lla.py).

The tiled online-softmax read over (past store + current chunk) must equal a dense evaluation of the same
decoupled scores/values over the whole context, for both current-chunk modes (latents / true K-V), with and
without a padding mask. Run: CUDA_VISIBLE_DEVICES="" uv run pytest tests/test_rmla_decoupled_lla.py -q
"""
from __future__ import annotations

import torch

from src.rmla.decoupled_lla import LLADAttention, LLADCodec, LLADConfig, _rope


def _setup(T=2, H=2, hd=16, d_c=6, d_r=4, d_v=5, D=2, seed=0):
    torch.manual_seed(seed)
    cfg = LLADConfig(T=T, H=H, head_dim=hd, d_c=d_c, d_r=d_r, d_v=d_v)
    codecs = []
    for _ in range(D):
        c = LLADCodec(cfg)
        with torch.no_grad():
            for p in c.parameters():
                p.normal_(0, 0.3)
        codecs.append(c.float())
    return cfg, codecs, LLADAttention(codecs, cfg, torch.device("cpu"), torch.float32)


def _tables(n, hd, theta=1e4):
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2).float() / hd))
    f = torch.outer(torch.arange(n).float(), inv)
    emb = torch.cat([f, f], -1)
    return emb.cos(), emb.sin()


def _dense_reference(att, q, d, t, cos_all, sin_all, cC, kRr, cV, n_cur, cur_true=None, pad=None):
    """Dense decoupled attention of the last n_cur queries over all Ltot=cC.shape[1] keys (causal on the
    current block; past fully visible). cur_true replaces the current block's keys/values by full-RoPE K/V."""
    B, H, _, hd = q.shape
    Ltot = cC.shape[1]
    L = Ltot - n_cur
    cos_q, sin_q = cos_all[L:Ltot], sin_all[L:Ltot]
    qC, qR = att.queries(q, d, t, cos_q, sin_q)
    s = torch.einsum("bhnc,blc->bhnl", qC, cC) + torch.einsum("bhnr,blr->bhnl", qR, kRr)
    vals_lat = cV                                                               # (B,Ltot,dv)
    A, Bq, WUV, muV = att.params(d, t)
    if cur_true is not None:
        k_pre, v_cur = cur_true
        qf = _rope(q, cos_q[None, None], sin_q[None, None])
        kf = _rope(k_pre, cos_q[None, None], sin_q[None, None])
        s[..., L:] = torch.matmul(qf, kf.transpose(2, 3))
    s = s * hd ** -0.5
    mask = torch.ones(n_cur, Ltot, dtype=torch.bool)
    mask[:, L:] = torch.ones(n_cur, n_cur, dtype=torch.bool).tril()
    s = s.masked_fill(~mask, float("-inf"))
    if pad is not None:
        s = s.masked_fill(~pad[:, None, None, :], float("-inf"))
    p = torch.softmax(s, -1)                                                    # (B,H,n,Ltot)
    if cur_true is not None:
        p_past, p_cur = p[..., :L], p[..., L:]
        agg = torch.einsum("bhnl,blv->bhnv", p_past, vals_lat[:, :L])
        out = torch.einsum("bhnv,hdv->bhnd", agg, WUV) + p_past.sum(-1, keepdim=True) * muV[None, :, None, :]
        out = out + torch.matmul(p_cur, v_cur)
    else:
        agg = torch.einsum("bhnl,blv->bhnv", p, vals_lat)
        out = torch.einsum("bhnv,hdv->bhnd", agg, WUV) + muV[None, :, None, :]   # p sums to 1
    return out.transpose(1, 2)


def test_past_plus_current_latents_matches_dense():
    cfg, codecs, att = _setup()
    B, L, n = 2, 23, 5
    Ltot = L + n
    cos, sin = _tables(Ltot, cfg.head_dim)
    cC = torch.randn(B, Ltot, cfg.d_c); kRr = torch.randn(B, Ltot, cfg.d_r); cV = torch.randn(B, Ltot, cfg.d_v)
    q = torch.randn(B, cfg.H, n, cfg.head_dim)
    for d in range(len(codecs)):
        for t in range(cfg.T):
            out = att.attend(q, d, t, cos[L:], sin[L:], past=(cC[:, :L], kRr[:, :L], cV[:, :L]),
                             cur_lat=(cC[:, L:], kRr[:, L:], cV[:, L:]), chunk=7)
            ref = _dense_reference(att, q, d, t, cos, sin, cC, kRr, cV, n)
            assert torch.allclose(out, ref, atol=1e-4), (out - ref).abs().max()


def test_past_plus_true_current_matches_dense():
    cfg, codecs, att = _setup()
    B, L, n = 1, 10, 3
    Ltot = L + n
    cos, sin = _tables(Ltot, cfg.head_dim)
    cC = torch.randn(B, Ltot, cfg.d_c); kRr = torch.randn(B, Ltot, cfg.d_r); cV = torch.randn(B, Ltot, cfg.d_v)
    q = torch.randn(B, cfg.H, n, cfg.head_dim)
    k = torch.randn(B, cfg.H, n, cfg.head_dim); v = torch.randn(B, cfg.H, n, cfg.head_dim)
    out = att.attend(q, 0, 1, cos[L:], sin[L:], past=(cC[:, :L], kRr[:, :L], cV[:, :L]), cur_true=(k, v), chunk=4)
    ref = _dense_reference(att, q, 0, 1, cos, sin, cC, kRr, cV, n, cur_true=(k, v))
    assert torch.allclose(out, ref, atol=1e-4), (out - ref).abs().max()


def test_full_sequence_with_left_padding():
    """Teacher-forced mode: no past, the whole sequence as current latents, left-padded rows masked."""
    cfg, codecs, att = _setup()
    B, S = 2, 9
    cos, sin = _tables(S, cfg.head_dim)
    cC = torch.randn(B, S, cfg.d_c); kRr = torch.randn(B, S, cfg.d_r); cV = torch.randn(B, S, cfg.d_v)
    q = torch.randn(B, cfg.H, S, cfg.head_dim)
    pad = torch.ones(B, S, dtype=torch.bool); pad[1, :3] = False
    out = att.attend(q, 1, 0, cos, sin, cur_lat=(cC, kRr, cV), pad_mask=pad)
    ref = _dense_reference(att, q, 1, 0, cos, sin, cC, kRr, cV, S, pad=pad)
    real = pad[1]
    assert torch.allclose(out[0], ref[0], atol=1e-4)
    assert torch.allclose(out[1, real], ref[1, real], atol=1e-4)


def test_svd_init_reproduces_content_scores():
    """At SVD init the absorbed content score q A c^C equals q . (K̂ - mu) for the PCA reconstruction."""
    torch.manual_seed(1)
    cfg = LLADConfig(T=2, H=2, head_dim=8, d_c=32, d_r=4, d_v=6)   # d_c = full dim -> exact reconstruction
    c = LLADCodec(cfg)
    N = 50
    k = torch.randn(N, cfg.H, cfg.T, cfg.head_dim); v = torch.randn(N, cfg.H, cfg.T, cfg.head_dim)
    c.fit_svd(k, v)
    cC, kR, cV = c.encode(k, v)
    q = torch.randn(cfg.H, cfg.head_dim)
    for t in range(cfg.T):
        for h in range(cfg.H):
            lhs = (q[h] @ c.A[t, h]) @ cC.T                                   # (N,)
            kc = k[:, h, t] - c.mu_k.view(cfg.H, cfg.T, cfg.head_dim)[h, t]
            rhs = kc @ q[h]
            assert torch.allclose(lhs, rhs, atol=1e-3), (lhs - rhs).abs().max()
    assert cfg.reduction_vs_teacher() == (2 * 2 * 2 * 8) / (32 + 4 + 6)

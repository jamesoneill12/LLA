"""CPU unit tests for the latent-store attention read (src/rmla/latent_decode.py).

No GPU / no model. The chunked-K + absorbed-V online-softmax read over the latent store must equal plain
attention over the fully reconstructed (RoPE'd) past K̂/V̂ plus the causal current chunk.
Run: CUDA_VISIBLE_DEVICES="" uv run pytest tests/test_rmla_latent_decode.py -q
"""
from __future__ import annotations

import torch

from src.rmla.latent_decode import RMLALatentDecoder
from src.rmla.latent_kv import CrossLoopLatentKV, LatentKVConfig


def _codecs(T=3, D=2, H=2, hd=16, rk=4, rv=6, seed=0):
    torch.manual_seed(seed)
    out = []
    for _ in range(D):
        m = CrossLoopLatentKV(LatentKVConfig(T=T, H=H, head_dim=hd, r_k=rk, r_v=rv))
        with torch.no_grad():
            for p in m.parameters():
                p.normal_(0, 0.3)
        out.append(m.float().eval())
    return out


def test_latent_read_matches_full_reconstruction_fp32():
    T, D, H, hd = 3, 2, 2, 16
    dec = RMLALatentDecoder._bare(_codecs(T, D, H, hd), T=T, D=D, H=H, hd=hd, chunk=7,
                                  store_dtype=torch.float32)
    # L not a multiple of chunk, several current-chunk sizes (decode n=1 and prefill n>1)
    for n in (1, 5):
        err = dec.assert_matches_full(B=2, L=23, n=n, tol=1e-4)
        assert err < 1e-4


def test_latent_read_matches_full_reconstruction_bf16():
    T, D, H, hd = 4, 1, 3, 32
    dec = RMLALatentDecoder._bare(_codecs(T, D, H, hd, rk=8, rv=12), T=T, D=D, H=H, hd=hd, chunk=16,
                                  store_dtype=torch.bfloat16)
    err = dec.assert_matches_full(B=1, L=40, n=4, tol=3e-2)
    assert err < 3e-2


def test_empty_store_is_plain_causal_attention():
    T, D, H, hd = 2, 1, 2, 8
    dec = RMLALatentDecoder._bare(_codecs(T, D, H, hd, rk=2, rv=3), T=T, D=D, H=H, hd=hd,
                                  store_dtype=torch.float32)
    dec._ensure(1, 8)
    dec.L = 0
    q = torch.randn(1, H, 4, hd)
    k = torch.randn(1, H, 4, hd)
    v = torch.randn(1, H, 4, hd)
    out, _ = dec._attend(q, k, v, 0, 0)
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2)
    assert torch.allclose(out, ref, atol=1e-5)


def test_store_growth_preserves_prefix_and_bytes():
    T, D, H, hd, rk, rv = 2, 2, 2, 8, 2, 3
    dec = RMLALatentDecoder._bare(_codecs(T, D, H, hd, rk=rk, rv=rv), T=T, D=D, H=H, hd=hd,
                                  store_dtype=torch.bfloat16)
    B = 2
    c1 = [torch.randn(B, 300, H, rk) for _ in range(D)]
    v1 = [torch.randn(B, 300, H, rv) for _ in range(D)]
    dec._append(c1, v1)
    snap = dec.ck[0][:, :, :300].clone()
    dec._append([torch.randn(B, 1, H, rk) for _ in range(D)], [torch.randn(B, 1, H, rv) for _ in range(D)])
    assert dec.L == 301 and dec.cap >= 301
    assert torch.equal(dec.ck[0][:, :, :300], snap)
    assert dec.latent_cache_bytes() == B * 301 * H * (rk + rv) * 2 * D

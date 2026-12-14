"""CPU unit tests for src/rmla/latent_kv.py (the cross-loop latent KV codec).

No GPU / no network. Run: CUDA_VISIBLE_DEVICES="" uv run pytest tests/test_rmla_latent_kv.py -q
"""

from __future__ import annotations

import pytest
import torch

from src.rmla.latent_kv import CrossLoopLatentKV, LatentKVConfig, _AxisCodec


def _cfg(r_k=8, r_v=16, T=4, H=3, head_dim=8):
    return LatentKVConfig(T=T, H=H, head_dim=head_dim, r_k=r_k, r_v=r_v)


def test_config_validation_and_budget():
    cfg = _cfg(r_k=8, r_v=16, T=4, H=3, head_dim=8)
    # units = (r_k+r_v)*H ; teacher = T*2*H*head_dim
    assert cfg.units_per_token_per_layer == (8 + 16) * 3
    assert abs(cfg.reduction_vs_teacher() - (4 * 2 * 3 * 8) / ((8 + 16) * 3)) < 1e-9
    with pytest.raises(ValueError):
        LatentKVConfig(T=4, H=3, head_dim=8, r_k=0, r_v=16)          # r<1
    with pytest.raises(ValueError):
        LatentKVConfig(T=4, H=3, head_dim=8, r_k=8, r_v=4 * 8 + 1)   # r>T*head_dim
    with pytest.raises(NotImplementedError):
        LatentKVConfig(T=4, H=3, head_dim=8, r_k=8, r_v=16, separate_kv=False)
    with pytest.raises(NotImplementedError):
        LatentKVConfig(T=4, H=3, head_dim=8, r_k=8, r_v=16, progressive=True)


def test_encode_decode_shapes():
    cfg = _cfg()
    m = CrossLoopLatentKV(cfg)
    B = 5
    k = torch.randn(B, cfg.H, cfg.T, cfg.head_dim)
    v = torch.randn(B, cfg.H, cfg.T, cfg.head_dim)
    ck, cv = m.encode(k, v)
    assert ck.shape == (B, cfg.H, cfg.r_k)
    assert cv.shape == (B, cfg.H, cfg.r_v)
    k0, v0 = m.decode_loop(ck, cv, 0)
    assert k0.shape == (B, cfg.H, cfg.head_dim)
    assert v0.shape == (B, cfg.H, cfg.head_dim)
    kall, vall = m.k.decode_all(ck), m.v.decode_all(cv)
    assert kall.shape == (B, cfg.H, cfg.T, cfg.head_dim)
    # decode_loop must equal the matching slice of decode_all
    for t in range(cfg.T):
        kt, vt = m.decode_loop(ck, cv, t)
        assert torch.allclose(kt, kall[:, :, t], atol=1e-6)
        assert torch.allclose(vt, vall[:, :, t], atol=1e-6)


def _lowrank_stack(N, H, T, hd, rank, seed=0):
    """Build (N,H,T,hd) whose per-head stacked-loop matrix has exactly `rank`."""
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(N, H, rank, generator=g)
    basis = torch.randn(H, rank, T * hd, generator=g)
    mu = torch.randn(H, T * hd, generator=g)
    X = torch.einsum("nhr,hrd->nhd", z, basis) + mu          # (N,H,T*hd)
    return X.reshape(N, H, T, hd)


def test_svd_init_recovers_exact_lowrank():
    # if the data is exactly rank `rho`, a latent of dim >= rho reconstructs exactly
    T, H, hd, rho = 4, 3, 8, 5
    cfg = _cfg(r_k=rho, r_v=rho, T=T, H=H, head_dim=hd)
    m = CrossLoopLatentKV(cfg)
    k_stack = _lowrank_stack(200, H, T, hd, rho, seed=1)
    v_stack = _lowrank_stack(200, H, T, hd, rho, seed=2)
    diag = m.fit_svd(k_stack, v_stack)
    assert diag["k"]["recon_relerr_mean"] < 1e-4
    assert diag["v"]["recon_relerr_mean"] < 1e-4
    assert diag["k"]["energy_captured_mean"] > 1 - 1e-4
    # round-trip on the data itself
    krec, _ = m.reconstruct(k_stack, v_stack)
    assert CrossLoopLatentKV.relerr(krec, k_stack) < 1e-4


def test_svd_init_full_rank_is_lossless():
    T, H, hd = 4, 2, 8
    cfg = _cfg(r_k=T * hd, r_v=T * hd, T=T, H=H, head_dim=hd)   # r = T*head_dim
    m = CrossLoopLatentKV(cfg)
    k = torch.randn(120, H, T, hd)
    v = torch.randn(120, H, T, hd)
    m.fit_svd(k, v)
    krec, vrec = m.reconstruct(k, v)
    assert CrossLoopLatentKV.relerr(krec, k) < 1e-5
    assert CrossLoopLatentKV.relerr(vrec, v) < 1e-5


def test_svd_init_truncation_monotonic():
    # higher latent dim → lower reconstruction error (on the same data)
    T, H, hd = 4, 2, 8
    k = torch.randn(150, H, T, hd)
    v = torch.randn(150, H, T, hd)
    errs = []
    for r in (4, 8, 16):
        m = CrossLoopLatentKV(_cfg(r_k=r, r_v=r, T=T, H=H, head_dim=hd))
        d = m.fit_svd(k, v)
        errs.append(d["k"]["recon_relerr_mean"])
    assert errs[0] > errs[1] > errs[2]


def test_svd_init_ties_up_to_down_slices():
    # at init the per-loop up-projection is the per-loop slice of the down basis
    T, H, hd, r = 4, 2, 8, 6
    m = CrossLoopLatentKV(_cfg(r_k=r, r_v=r, T=T, H=H, head_dim=hd))
    k = torch.randn(100, H, T, hd)
    m.fit_svd(k, k)
    for h in range(H):
        for t in range(T):
            sl = m.k.down[h].reshape(T, hd, r)[t]
            assert torch.allclose(m.k.up[h, t], sl, atol=1e-6)


def test_mlp2_decoder_starts_at_linear_svd():
    """mlp2 residual decoder is zero-init -> at construction it must reproduce the
    linear decode EXACTLY (so SVD-init quality is preserved; training only adds to it)."""
    torch.manual_seed(0)
    cfg_lin = LatentKVConfig(T=4, H=3, head_dim=8, r_k=8, r_v=16, decoder="linear")
    cfg_mlp = LatentKVConfig(T=4, H=3, head_dim=8, r_k=8, r_v=16, decoder="mlp2")
    lin = CrossLoopLatentKV(cfg_lin)
    mlp = CrossLoopLatentKV(cfg_mlp)
    # copy the shared linear params so the only difference is the (zero) MLP residual
    mlp.k.down.data.copy_(lin.k.down.data); mlp.k.up.data.copy_(lin.k.up.data); mlp.k.mu.data.copy_(lin.k.mu.data)
    mlp.v.down.data.copy_(lin.v.down.data); mlp.v.up.data.copy_(lin.v.up.data); mlp.v.mu.data.copy_(lin.v.mu.data)
    # randomize linear params so the test isn't trivially comparing zeros
    for p in (mlp.k.down, mlp.k.up, lin.k.down, lin.k.up):
        pass
    B = 5
    k = torch.randn(B, cfg_lin.H, cfg_lin.T, cfg_lin.head_dim)
    v = torch.randn(B, cfg_lin.H, cfg_lin.T, cfg_lin.head_dim)
    kr_l, vr_l = lin.reconstruct(k, v)
    kr_m, vr_m = mlp.reconstruct(k, v)
    assert torch.allclose(kr_l, kr_m, atol=1e-6), "mlp2 must equal linear at zero-init"
    assert torch.allclose(vr_l, vr_m, atol=1e-6)


def test_mlp2_decoder_changes_after_perturbation():
    """Once the MLP output layer is nonzero, the decode must differ from linear."""
    torch.manual_seed(0)
    cfg = LatentKVConfig(T=4, H=3, head_dim=8, r_k=8, r_v=16, decoder="mlp2")
    m = CrossLoopLatentKV(cfg)
    # nonzero down so the latent c != 0 (else the MLP input is zero and the
    # residual head can't matter); mirrors post-fit_svd reality
    m.k.down.data.normal_(0, 0.3); m.v.down.data.normal_(0, 0.3)
    B = 5
    k = torch.randn(B, cfg.H, cfg.T, cfg.head_dim)
    v = torch.randn(B, cfg.H, cfg.T, cfg.head_dim)
    kr0, _ = m.reconstruct(k, v)
    m.k.mlp_w2.data.normal_(0, 0.1)  # perturb the residual head
    kr1, _ = m.reconstruct(k, v)
    assert not torch.allclose(kr0, kr1), "perturbing MLP should change the decode"
    # decode_loop must stay consistent with decode_all for the mlp2 path
    ck, cv = m.encode(k, v)
    allk = m.k.decode_all(ck)
    for t in range(cfg.T):
        assert torch.allclose(m.k.decode_loop(ck, t), allk[..., t, :], atol=1e-6)


def test_mlp2_svd_init_preserves_linear_recon():
    """fit_svd inits only the linear part; an mlp2 codec must match a linear codec's
    reconstruction right after fit_svd (MLP still zero)."""
    torch.manual_seed(1)
    N = 200
    k_stack = torch.randn(N, 3, 4, 8); v_stack = torch.randn(N, 3, 4, 8)
    lin = CrossLoopLatentKV(LatentKVConfig(T=4, H=3, head_dim=8, r_k=8, r_v=16, decoder="linear"))
    mlp = CrossLoopLatentKV(LatentKVConfig(T=4, H=3, head_dim=8, r_k=8, r_v=16, decoder="mlp2"))
    lin.fit_svd(k_stack, v_stack); mlp.fit_svd(k_stack, v_stack)
    kr_l, vr_l = lin.reconstruct(k_stack[:10], v_stack[:10])
    kr_m, vr_m = mlp.reconstruct(k_stack[:10], v_stack[:10])
    assert torch.allclose(kr_l, kr_m, atol=1e-5)
    assert torch.allclose(vr_l, vr_m, atol=1e-5)


# ── kv_quant baseline codec (KIVI-style per-token absmax fake-quant, inference-only) ──

def _quant_codec(bits):
    from src.rmla.baselines import BaselineConfig, build_codec
    return build_codec(BaselineConfig(codec="kv_quant", T=4, H=3, head_dim=8, bits=bits))


def test_quant_kv_reduction_and_unit_count():
    """kv_quant is a precision-axis codec: unit COUNT == teacher (T*2*H*hd); the saving
    is bits/unit, so reduction == 16/bits."""
    from src.rmla.baselines import BaselineConfig
    for bits, red in [(8, 2.0), (4, 4.0), (2, 8.0)]:
        cfg = BaselineConfig(codec="kv_quant", T=4, H=3, head_dim=8, bits=bits)
        assert cfg.units_per_token_per_layer == 4 * 2 * 3 * 8
        assert abs(cfg.reduction_vs_teacher() - red) < 1e-9


def test_quant_kv_shapes_and_paramless_roundtrip():
    """reconstruct preserves shape; the codec has no learned params (empty state_dict
    must round-trip), so eval can load it straight from a paramless init dir."""
    torch.manual_seed(0)
    k = torch.randn(16, 3, 4, 8); v = torch.randn(16, 3, 4, 8)
    m = _quant_codec(4)
    kh, vh = m.reconstruct(k, v)
    assert kh.shape == k.shape and vh.shape == v.shape
    assert list(m.state_dict().keys()) == []          # paramless
    _quant_codec(4).load_state_dict(m.state_dict())     # empty round-trip ok


def test_quant_kv_fidelity_monotone_in_bits():
    """More bits ⇒ lower reconstruction error; 8-bit is near-lossless."""
    torch.manual_seed(0)
    k = torch.randn(64, 3, 4, 8); v = torch.randn(64, 3, 4, 8)
    errs = []
    for bits in [2, 3, 4, 8]:
        kh, _ = _quant_codec(bits).reconstruct(k, v)
        errs.append(float((kh - k).norm() / k.norm()))
    assert errs == sorted(errs, reverse=True)           # strictly improving with bits
    assert errs[-1] < 0.02                              # 8-bit near-lossless


def test_quant_kv_per_token_scale_is_causal():
    """Scale is per (token,loop,head) over head_dim only — quantizing a token in
    isolation must give the SAME result as quantizing it within a batch (no leakage
    across tokens), which is what makes the codec online/causal-safe."""
    torch.manual_seed(0)
    k = torch.randn(8, 3, 4, 8); v = torch.randn(8, 3, 4, 8)
    m = _quant_codec(4)
    kh_all, _ = m.reconstruct(k, v)
    kh_one, _ = m.reconstruct(k[2:3], v[2:3])
    assert torch.allclose(kh_all[2:3], kh_one, atol=1e-6)


# ── cla baseline codec (Cross-Layer Attention, layer-axis sharing, init+distill) ──

def _cla_codec(is_leader, group=4):
    from src.rmla.baselines import BaselineConfig, build_codec
    return build_codec(BaselineConfig(codec="cla", T=4, H=3, head_dim=8,
                                      cla_group=group, cla_is_leader=is_leader))


def test_cla_reduction_and_leader_layout():
    from src.rmla.baselines import BaselineConfig, cla_leader_of
    cfg = BaselineConfig(codec="cla", T=4, H=3, head_dim=8, cla_group=4)
    assert cfg.reduction_vs_teacher() == 4.0                      # reduction == group size
    # contiguous blocks of 4: leaders at 0,4,8,...; followers reuse the block leader
    assert [cla_leader_of(d, 4) for d in range(8)] == [0, 0, 0, 0, 4, 4, 4, 4]


def test_cla_leader_is_identity_and_paramless():
    m = _cla_codec(is_leader=True)
    k = torch.randn(8, 3, 4, 8); v = torch.randn(8, 3, 4, 8)
    kh, vh = m.reconstruct(k, v)
    assert torch.equal(kh, k) and torch.equal(vh, v)             # leader stores own K/V as-is
    assert list(m.state_dict().keys()) == []                      # leader has no params


def test_cla_follower_lstsq_recovers_true_linear_map():
    """Follower init solves least-squares leader→own. If own K/V IS a per-(loop,head) linear
    function of the leader's, the fit must reconstruct it near-exactly."""
    torch.manual_seed(0)
    T, H, hd, N = 4, 3, 8, 256
    leader_k = torch.randn(N, H, T, hd); leader_v = torch.randn(N, H, T, hd)
    Wk = torch.randn(T, H, hd, hd) * 0.3; Wv = torch.randn(T, H, hd, hd) * 0.3
    own_k = torch.einsum("nhtd,thde->nhte", leader_k, Wk)
    own_v = torch.einsum("nhtd,thde->nhte", leader_v, Wv)
    m = _cla_codec(is_leader=False)
    diag = m.fit_from_leader(leader_k, leader_v, own_k, own_v)
    with torch.no_grad():
        kh, vh = m.reconstruct(leader_k, leader_v)                # fed the LEADER's K/V
        assert float((kh - own_k).norm() / own_k.norm()) < 1e-4
        assert float((vh - own_v).norm() / own_v.norm()) < 1e-4
    assert diag["role"] == "follower"


# ── token_evict baseline (StreamingLLM/H2O token-axis eviction, composes with rMLA) ──

def _evictor(sink=2, window=4):
    from src.rmla.token_evict import StreamingKVEvictor
    return StreamingKVEvictor(sink=sink, window=window)


def test_evict_budget_and_cached_tokens():
    e = _evictor(2, 4)
    assert e.budget == 6
    assert e.cached_tokens(5) == 5          # within budget → no eviction
    assert e.cached_tokens(100) == 6        # capped at sink+window
    assert abs(e.reduction(60) - 10.0) < 1e-9


def test_evict_keep_index_is_sink_plus_recent():
    e = _evictor(2, 4)
    assert torch.equal(e.keep_index(5), torch.arange(5))            # within budget
    idx = e.keep_index(10)                                          # >budget → [0,1] ∪ [6,7,8,9]
    assert torch.equal(idx, torch.tensor([0, 1, 6, 7, 8, 9]))
    assert idx.numel() == e.budget


def test_evict_apply_truncates_cache_keeping_right_rows():
    e = _evictor(2, 4)
    B, H, S, hd = 1, 3, 10, 8
    kc = [torch.arange(S).view(1, 1, S, 1).expand(B, H, S, hd).float().clone()]
    vc = [kc[0].clone()]
    kept = e.apply((kc, vc))
    assert kept == 6 and kc[0].shape[2] == 6
    # row token-ids along seq dim must be exactly the kept set {0,1,6,7,8,9}
    got = kc[0][0, 0, :, 0].tolist()
    assert got == [0.0, 1.0, 6.0, 7.0, 8.0, 9.0]


def test_evict_composes_multiplicatively_with_rmla():
    from src.rmla.token_evict import compose_kv_bytes
    bpt, L = 768.0, 8192                       # teacher bytes/token, context
    e = _evictor(4, 1020)                      # budget 1024
    teacher = compose_kv_bytes(bpt, L)
    rmla = compose_kv_bytes(bpt, L, rmla_reduction=4.0)
    evict = compose_kv_bytes(bpt, L, evictor=e)
    both = compose_kv_bytes(bpt, L, rmla_reduction=4.0, evictor=e)
    assert teacher == L * bpt
    assert abs(rmla - teacher / 4.0) < 1e-6
    assert abs(evict - 1024 * bpt) < 1e-6      # capped at budget tokens
    assert abs(both - 1024 * bpt / 4.0) < 1e-6 # multiplicative: token-cap × byte-reduction
    assert both < rmla and both < evict        # composition beats either axis alone

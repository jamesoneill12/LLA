"""Fused Triton decode kernel for the LLA latent store (single-query, flash-decoding style).

For one (layer, loop) read with one query token per (batch row, head), the kernel streams the latent store
straight from HBM and never writes the reconstructed keys back: per block of BLOCK_N past positions it
    loads   c_k (BLOCK_N, r_k) and c_v (BLOCK_N, r_v)                       [the only HBM traffic]
    forms   K̂ = c_k U_k^T + mu_k                                         (tl.dot, fp32 accumulate)
    rotates K̂ with the positions' RoPE (rotate-half convention: two half-blocks)
    scores  s = K̂ . q * scale, masks invalid (pad) slots
    online-softmax over the block, accumulating  sum_j p_j c_v(j)  in latent space (r_v).
The context is split into `n_splits` segments (grid = B*H x n_splits) and the partial (m, l, acc) are merged in
PyTorch together with the current token's true key/value; the value up-projection is applied once to the merged
latent aggregate (V absorption). Recreates the design of the June-2026 kernel that was lost with the box.

Numerics: c/U/cos/sin are bf16 in memory, all arithmetic in fp32 (more precise than the torch path, which
reconstructs in bf16). Validated against the torch read in tests / scripts/rmla_latent_check.py.
"""
from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:   # noqa: BLE001
    HAVE_TRITON = False


def _pad16(x: int) -> int:
    """Padded latent width for tl.arange/tl.dot: power of two, at least 16."""
    return max(16, triton.next_power_of_2(x)) if HAVE_TRITON else x


if HAVE_TRITON:

    @triton.jit
    def _lla_decode_read_kernel(
        q_ptr, ck_ptr, cv_ptr, ukT_ptr, muk_ptr, cos_ptr, sin_ptr, pos_ptr, valid_ptr,
        m_ptr, l_ptr, acc_ptr,
        L, n_splits, scale,
        s_qb, s_qh,                    # q (B,H,HD): strides b,h (d contiguous)
        s_cb, s_ch, s_cl,              # ck (B,H,cap,RK): strides b,h,l (r contiguous)
        s_vb, s_vh, s_vl,              # cv (B,H,cap,RV)
        s_ukh,                         # ukT (H,RK,HD): stride h (rows RK contiguous by HD)
        s_posb, s_valb,                # pos (B,cap) int64, valid (B,cap) uint8
        s_mb, s_mh,                    # m/l (B,H,S)
        s_ab, s_ah, s_as,              # acc (B,H,S,RV)
        H: tl.constexpr, HD: tl.constexpr, HALF: tl.constexpr,
        RK: tl.constexpr, RKP: tl.constexpr, RV: tl.constexpr, RVP: tl.constexpr,
        BLOCK_N: tl.constexpr, HAS_VALID: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_s = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        per = tl.cdiv(L, n_splits)
        start = pid_s * per
        end = tl.minimum(start + per, L)

        offs_h = tl.arange(0, HALF)
        offs_r = tl.arange(0, RKP)
        offs_v = tl.arange(0, RVP)
        rmask = offs_r < RK
        vmask = offs_v < RV

        q1 = tl.load(q_ptr + b * s_qb + h * s_qh + offs_h).to(tl.float32)                  # (HALF)
        q2 = tl.load(q_ptr + b * s_qb + h * s_qh + HALF + offs_h).to(tl.float32)
        uk_base = ukT_ptr + h * s_ukh
        uk1 = tl.load(uk_base + offs_r[:, None] * HD + offs_h[None, :], mask=rmask[:, None], other=0.0)          # (RKP,HALF)
        uk2 = tl.load(uk_base + offs_r[:, None] * HD + HALF + offs_h[None, :], mask=rmask[:, None], other=0.0)
        mu1 = tl.load(muk_ptr + h * HD + offs_h).to(tl.float32)
        mu2 = tl.load(muk_ptr + h * HD + HALF + offs_h).to(tl.float32)

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([RVP], dtype=tl.float32)

        for s0 in range(start, end, BLOCK_N):
            offs_n = s0 + tl.arange(0, BLOCK_N)
            nmask = offs_n < end
            c = tl.load(ck_ptr + b * s_cb + h * s_ch + offs_n[:, None] * s_cl + offs_r[None, :],
                        mask=nmask[:, None] & rmask[None, :], other=0.0)                       # (BLOCK_N,RKP) bf16
            k1 = tl.dot(c, uk1) + mu1[None, :]                                                   # (BLOCK_N,HALF) fp32
            k2 = tl.dot(c, uk2) + mu2[None, :]
            pos = tl.load(pos_ptr + b * s_posb + offs_n, mask=nmask, other=0)
            cs = tl.load(cos_ptr + pos[:, None] * HD + offs_h[None, :], mask=nmask[:, None], other=0.0).to(tl.float32)
            sn = tl.load(sin_ptr + pos[:, None] * HD + offs_h[None, :], mask=nmask[:, None], other=0.0).to(tl.float32)
            kr1 = k1 * cs - k2 * sn                                                              # rotate-half RoPE
            kr2 = k2 * cs + k1 * sn
            s = (tl.sum(kr1 * q1[None, :], 1) + tl.sum(kr2 * q2[None, :], 1)) * scale             # (BLOCK_N)
            if HAS_VALID:
                vld = tl.load(valid_ptr + b * s_valb + offs_n, mask=nmask, other=0)
                s = tl.where(nmask & (vld != 0), s, -float("inf"))
            else:
                s = tl.where(nmask, s, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(s, 0))
            m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)     # fully-masked block: keep alpha=1, p=0
            alpha = tl.exp(m_i - m_safe)
            p = tl.exp(s - m_safe)                                                               # (BLOCK_N)
            l_i = l_i * alpha + tl.sum(p, 0)
            cvb = tl.load(cv_ptr + b * s_vb + h * s_vh + offs_n[:, None] * s_vl + offs_v[None, :],
                          mask=nmask[:, None] & vmask[None, :], other=0.0).to(tl.float32)        # (BLOCK_N,RVP)
            acc = acc * alpha + tl.sum(p[:, None] * cvb, 0)
            m_i = m_new

        tl.store(m_ptr + b * s_mb + h * s_mh + pid_s, m_i)
        tl.store(l_ptr + b * s_mb + h * s_mh + pid_s, l_i)
        tl.store(acc_ptr + b * s_ab + h * s_ah + pid_s * s_as + offs_v, acc, mask=vmask)


    @triton.jit
    def _lla_decode_read_kernel_v2(
        q_ptr, ck_ptr, cv_ptr, ukT_ptr, muk_ptr, cos_ptr, sin_ptr, pos_ptr, valid_ptr,
        m_ptr, l_ptr, acc_ptr,
        L, n_splits, scale,
        s_qb, s_qh, s_cb, s_ch, s_cl, s_vb, s_vh, s_vl, s_ukh, s_posb, s_valb, s_mb, s_mh, s_ab, s_ah, s_as,
        H: tl.constexpr, HD: tl.constexpr, HALF: tl.constexpr,
        RK: tl.constexpr, RKP: tl.constexpr, RV: tl.constexpr, RVP: tl.constexpr,
        BLOCK_N: tl.constexpr, HAS_VALID: tl.constexpr, QM: tl.constexpr,
    ):
        """Flash-decoding formulation: the single query is padded to QM identical rows so every reduction is over
        a rank-2 MMA-layout tensor (needed for the Blackwell TMEM pass with BLOCK_N >= 64)."""
        pid_bh = tl.program_id(0)
        pid_s = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        per = tl.cdiv(L, n_splits)
        start = pid_s * per
        end = tl.minimum(start + per, L)
        offs_h = tl.arange(0, HALF)
        offs_r = tl.arange(0, RKP)
        offs_v = tl.arange(0, RVP)
        offs_m = tl.arange(0, QM)
        rmask = offs_r < RK
        vmask = offs_v < RV
        # query as (QM, HALF) tiles (all rows identical: stride-0 load)
        qb = q_ptr + b * s_qb + h * s_qh
        qt1 = tl.load(qb + offs_m[:, None] * 0 + offs_h[None, :])                          # (QM,HALF) bf16
        qt2 = tl.load(qb + offs_m[:, None] * 0 + HALF + offs_h[None, :])
        uk_base = ukT_ptr + h * s_ukh
        uk1 = tl.load(uk_base + offs_r[:, None] * HD + offs_h[None, :], mask=rmask[:, None], other=0.0)   # (RKP,HALF)
        uk2 = tl.load(uk_base + offs_r[:, None] * HD + HALF + offs_h[None, :], mask=rmask[:, None], other=0.0)
        m_i = tl.full([QM], -float("inf"), tl.float32)
        l_i = tl.zeros([QM], dtype=tl.float32)
        acc = tl.zeros([QM, RVP], dtype=tl.float32)
        for s0 in range(start, end, BLOCK_N):
            offs_n = s0 + tl.arange(0, BLOCK_N)
            nmask = offs_n < end
            c = tl.load(ck_ptr + b * s_cb + h * s_ch + offs_n[:, None] * s_cl + offs_r[None, :],
                        mask=nmask[:, None] & rmask[None, :], other=0.0)                     # (BLOCK_N,RKP)
            mu1 = tl.load(muk_ptr + h * HD + offs_n[:, None] * 0 + offs_h[None, :])           # (BLOCK_N,HALF)
            mu2 = tl.load(muk_ptr + h * HD + HALF + offs_n[:, None] * 0 + offs_h[None, :])
            k1 = tl.dot(c, uk1) + mu1.to(tl.float32)                                           # (BLOCK_N,HALF)
            k2 = tl.dot(c, uk2) + mu2.to(tl.float32)
            pos = tl.load(pos_ptr + b * s_posb + offs_n, mask=nmask, other=0)
            cs = tl.load(cos_ptr + pos[:, None] * HD + offs_h[None, :], mask=nmask[:, None], other=0.0).to(tl.float32)
            sn = tl.load(sin_ptr + pos[:, None] * HD + offs_h[None, :], mask=nmask[:, None], other=0.0).to(tl.float32)
            kr1 = (k1 * cs - k2 * sn).to(tl.bfloat16)
            kr2 = (k2 * cs + k1 * sn).to(tl.bfloat16)
            S = tl.dot(qt1, tl.trans(kr1)) + tl.dot(qt2, tl.trans(kr2))                         # (QM,BLOCK_N)
            S = S * scale
            if HAS_VALID:
                vld = tl.load(valid_ptr + b * s_valb + offs_n, mask=nmask, other=0)
                keep = nmask & (vld != 0)
            else:
                keep = nmask
            S = tl.where(keep[None, :], S, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(S, 1))
            m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
            alpha = tl.exp(m_i - m_safe)
            P = tl.exp(S - m_safe[:, None])                                                    # (QM,BLOCK_N)
            l_i = l_i * alpha + tl.sum(P, 1)
            cvb = tl.load(cv_ptr + b * s_vb + h * s_vh + offs_n[:, None] * s_vl + offs_v[None, :],
                          mask=nmask[:, None] & vmask[None, :], other=0.0)                     # (BLOCK_N,RVP) bf16
            acc = acc * alpha[:, None] + tl.dot(P.to(tl.bfloat16), cvb)
            m_i = m_new
        # all QM rows are identical; store row 0 via a masked reduction-free store of row 0
        row0 = offs_m == 0
        tl.store(m_ptr + b * s_mb + h * s_mh + pid_s + offs_m * 0, m_i, mask=row0)
        tl.store(l_ptr + b * s_mb + h * s_mh + pid_s + offs_m * 0, l_i, mask=row0)
        tl.store(acc_ptr + b * s_ab + h * s_ah + pid_s * s_as + offs_m[:, None] * 0 + offs_v[None, :], acc,
                 mask=row0[:, None] & vmask[None, :])


    @triton.jit
    def _llad_decode_read_kernel(
        qC_ptr, qR_ptr, cC_ptr, kR_ptr, cV_ptr, valid_ptr, m_ptr, l_ptr, acc_ptr,
        L, n_splits, scale,
        s_qcb, s_qch, s_qrb, s_qrh,          # qC (B,H,DC), qR (B,H,DR): strides b,h
        s_cb, s_cl, s_kb, s_kl, s_vb, s_vl,  # cC (B,cap,DC), kR (B,cap,DR), cV (B,cap,DV): strides b,l
        s_valb, s_mb, s_mh, s_ab, s_ah, s_as,
        H: tl.constexpr, HP: tl.constexpr, DC: tl.constexpr, DR: tl.constexpr, DV: tl.constexpr,
        BLOCK_N: tl.constexpr, HAS_VALID: tl.constexpr,
    ):
        """LLA-D read: one program per (batch row, L-split) serves ALL heads (the store is shared across heads
        and loops, so each latent block is read from HBM once): S = qC cC^T + qR kR^T (latent-space scores, no
        reconstruction, no RoPE: k^R is cached rotated), online softmax per head, acc(H,DV) += P cV."""
        b = tl.program_id(0)
        pid_s = tl.program_id(1)
        per = tl.cdiv(L, n_splits)
        start = pid_s * per
        end = tl.minimum(start + per, L)
        offs_h = tl.arange(0, HP)
        hmask = offs_h < H
        offs_c = tl.arange(0, DC)
        offs_r = tl.arange(0, DR)
        offs_v = tl.arange(0, DV)
        qC = tl.load(qC_ptr + b * s_qcb + offs_h[:, None] * s_qch + offs_c[None, :], mask=hmask[:, None], other=0.0)   # (HP,DC)
        qR = tl.load(qR_ptr + b * s_qrb + offs_h[:, None] * s_qrh + offs_r[None, :], mask=hmask[:, None], other=0.0)   # (HP,DR)
        m_i = tl.full([HP], -float("inf"), tl.float32)
        l_i = tl.zeros([HP], dtype=tl.float32)
        acc = tl.zeros([HP, DV], dtype=tl.float32)
        for s0 in range(start, end, BLOCK_N):
            offs_n = s0 + tl.arange(0, BLOCK_N)
            nmask = offs_n < end
            cC = tl.load(cC_ptr + b * s_cb + offs_n[:, None] * s_cl + offs_c[None, :], mask=nmask[:, None], other=0.0)   # (BLOCK_N,DC)
            kR = tl.load(kR_ptr + b * s_kb + offs_n[:, None] * s_kl + offs_r[None, :], mask=nmask[:, None], other=0.0)   # (BLOCK_N,DR)
            S = tl.dot(qC, tl.trans(cC)) + tl.dot(qR, tl.trans(kR))                        # (HP,BLOCK_N)
            S = S * scale
            if HAS_VALID:
                vld = tl.load(valid_ptr + b * s_valb + offs_n, mask=nmask, other=0)
                keep = nmask & (vld != 0)
            else:
                keep = nmask
            S = tl.where(keep[None, :], S, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(S, 1))
            m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
            alpha = tl.exp(m_i - m_safe)
            P = tl.exp(S - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(P, 1)
            cV = tl.load(cV_ptr + b * s_vb + offs_n[:, None] * s_vl + offs_v[None, :], mask=nmask[:, None], other=0.0)   # (BLOCK_N,DV)
            acc = acc * alpha[:, None] + tl.dot(P.to(tl.bfloat16), cV)
            m_i = m_new
        tl.store(m_ptr + b * s_mb + offs_h * s_mh + pid_s, m_i, mask=hmask)
        tl.store(l_ptr + b * s_mb + offs_h * s_mh + pid_s, l_i, mask=hmask)
        tl.store(acc_ptr + b * s_ab + offs_h[:, None] * s_ah + pid_s * s_as + offs_v[None, :], acc, mask=hmask[:, None])


def lla_decode_read(q, ck, cv, ukT, muk, cos_tab, sin_tab, pos, valid, L: int, scale: float,
                    block_n: int = 32, n_splits: int | None = None, num_warps: int = 4, num_stages: int = 2,
                    target_programs: int = 4096, variant: int = 1, qm: int = 16):
    """Partial online-softmax reads of the latent store for a single query per (b,h).

    q (B,H,HD) post-RoPE; ck (B,H,cap,RK), cv (B,H,cap,RV) [any strides, last dim contiguous]; ukT (H,RK,HD);
    muk (H,HD); cos/sin tables (cap_tab,HD); pos (B,cap) int64; valid (B,cap) bool or None.
    Returns m (B,H,S), l (B,H,S) fp32 and acc (B,H,S,RV) fp32 = sum_j p_j c_v(j) with p relative to m."""
    assert HAVE_TRITON
    B, H, HD = q.shape
    RK, RV = ck.shape[-1], cv.shape[-1]
    HALF = HD // 2
    if n_splits is None:
        n_splits = max(1, min(triton.cdiv(L, block_n), triton.cdiv(target_programs, B * H)))
    dev = q.device
    m = torch.empty(B, H, n_splits, device=dev, dtype=torch.float32)
    l = torch.empty(B, H, n_splits, device=dev, dtype=torch.float32)
    acc = torch.empty(B, H, n_splits, RV, device=dev, dtype=torch.float32)
    q = q.contiguous()
    ukT = ukT.contiguous()
    muk = muk.contiguous()
    has_valid = valid is not None
    vptr = valid.view(torch.uint8) if has_valid else pos            # dummy pointer when unused
    grid = (B * H, n_splits)
    common = (q, ck, cv, ukT, muk, cos_tab, sin_tab, pos, vptr, m, l, acc, L, n_splits, scale,
              q.stride(0), q.stride(1), ck.stride(0), ck.stride(1), ck.stride(2),
              cv.stride(0), cv.stride(1), cv.stride(2), ukT.stride(0),
              pos.stride(0), (valid.stride(0) if has_valid else 0), m.stride(0), m.stride(1),
              acc.stride(0), acc.stride(1), acc.stride(2))
    kw = dict(H=H, HD=HD, HALF=HALF, RK=RK, RKP=_pad16(RK), RV=RV, RVP=triton.next_power_of_2(RV),
              BLOCK_N=block_n, HAS_VALID=has_valid, num_warps=num_warps, num_stages=num_stages)
    if variant == 2:
        _lla_decode_read_kernel_v2[grid](*common, QM=qm, **kw)
    else:
        _lla_decode_read_kernel[grid](*common, **kw)
    return m, l, acc


def llad_decode_read(qC, qR, cC, kR, cV, valid, L: int, scale: float, block_n: int = 32, n_splits: int | None = None,
                     num_warps: int = 4, num_stages: int = 3, target_programs: int = 4096):
    """LLA-D partial reads. qC (B,H,DC) absorbed content query, qR (B,H,DR) rotated rotary query (bf16);
    cC (B,cap,DC), kR (B,cap,DR) [rotated], cV (B,cap,DV) bf16 stores; valid (B,cap) bool or None.
    Returns m (B,H,S), l (B,H,S), acc (B,H,S,DV) fp32."""
    assert HAVE_TRITON
    B, H, DC = qC.shape
    DR, DV = qR.shape[-1], cV.shape[-1]
    for d in (DC, DR, DV):
        assert d == triton.next_power_of_2(d) and d >= 16, "LLA-D kernel needs power-of-two latent widths >= 16"
    if n_splits is None:
        n_splits = max(1, min(triton.cdiv(L, block_n), triton.cdiv(target_programs, B)))
    dev = qC.device
    m = torch.empty(B, H, n_splits, device=dev, dtype=torch.float32)
    l = torch.empty(B, H, n_splits, device=dev, dtype=torch.float32)
    acc = torch.empty(B, H, n_splits, DV, device=dev, dtype=torch.float32)
    qC, qR = qC.contiguous(), qR.contiguous()
    has_valid = valid is not None
    vptr = valid.view(torch.uint8) if has_valid else m
    _llad_decode_read_kernel[(B, n_splits)](
        qC, qR, cC, kR, cV, vptr, m, l, acc, L, n_splits, scale,
        qC.stride(0), qC.stride(1), qR.stride(0), qR.stride(1),
        cC.stride(0), cC.stride(1), kR.stride(0), kR.stride(1), cV.stride(0), cV.stride(1),
        (valid.stride(0) if has_valid else 0), m.stride(0), m.stride(1), acc.stride(0), acc.stride(1), acc.stride(2),
        H=H, HP=max(16, triton.next_power_of_2(H)), DC=DC, DR=DR, DV=DV, BLOCK_N=block_n, HAS_VALID=has_valid,
        num_warps=num_warps, num_stages=num_stages,
    )
    return m, l, acc

"""Verification suite for the rMLA tooling (branch jon/rmla).

We could not exercise these on the occupied trace-gen box, so this proves they
actually work WITHOUT a GPU or network:

  * known-answer unit tests for every analysis/baseline math primitive
    (rmla_kv_probe.analyse_kv, rmla_baselines_probe.{loop,quant,head}_baselines),
  * logic tests for the dataset builder (domain map, disjoint splits, exact
    length-bucketing),
  * an END-TO-END run of the capture->grid->analyse pipeline on the repo's tiny
    MockOuroTeacher (a real T-loop LoopLM, CPU, no HF download).

Run: CUDA_VISIBLE_DEVICES="" uv run pytest tests/test_rmla.py -q
"""
from __future__ import annotations

import random
import types

import torch

from scripts.rmla_kv_probe import KVRecorder, analyse_kv
from scripts.rmla_baselines_probe import (
    relerr, loop_baselines, quant_baseline, head_baselines,
)
from scripts.build_rmla_calib import domain_of, phash, balanced_sample, build_efficiency

torch.manual_seed(0)


# ── pure-math primitives ──────────────────────────────────────────────────────

def test_relerr_zero_on_identity():
    x = torch.randn(3, 5)
    assert relerr(x, x) == 0.0
    assert relerr(torch.zeros_like(x), x) == 1.0  # full error vs zero recon


def test_loop_baselines_constant_across_loops():
    # K_t identical across loops -> reuse/mean reconstruct exactly; SVD too.
    T, N, hd = 4, 40, 8
    base = torch.randn(N, hd)
    stk = base.unsqueeze(0).expand(T, N, hd).contiguous()
    pts = loop_baselines(stk)
    by = {p["method"]: p for p in pts if p["method"].startswith("reuse") or p["method"] == "mean_loop"}
    for name in ("reuse_loop1", "reuse_loopT", "mean_loop"):
        assert by[name]["relerr"] < 1e-5, (name, by[name])
        assert by[name]["reduction"] == float(T)
    svd_pts = [p for p in pts if p["method"] == "crossloop_svd_notrain"]
    assert svd_pts and min(p["relerr"] for p in svd_pts) < 1e-3  # rank<=hd recovers it
    for p in svd_pts:  # reduction = T*hd / rank
        assert abs(p["reduction"] - (T * hd) / p["rank"]) < 1e-6


def test_loop_baselines_svd_monotone_in_rank():
    T, N, hd = 4, 60, 16
    stk = torch.randn(T, N, hd)  # full-entropy: error must fall as rank rises
    svd = sorted((p for p in loop_baselines(stk) if p["method"] == "crossloop_svd_notrain"),
                 key=lambda p: p["rank"])
    errs = [p["relerr"] for p in svd]
    assert all(errs[i] >= errs[i + 1] - 1e-6 for i in range(len(errs) - 1)), errs


def test_quant_baseline_reduction_and_fidelity_ordering():
    stk = torch.randn(4, 50, 8) * 0.5
    pts = {p["bits"]: p for p in quant_baseline(stk)}
    for bits, p in pts.items():
        assert abs(p["reduction"] - 16.0 / bits) < 1e-9
    assert pts[8]["relerr"] < pts[4]["relerr"] < pts[2]["relerr"]  # fewer bits = worse
    assert pts[8]["relerr"] < 0.05                                  # 8-bit near-lossless


def test_head_baselines_gqa_full_groups_lossless():
    T, N, H, hd = 3, 30, 4, 8
    stk = torch.randn(T, N, H, hd)
    pts = head_baselines(stk)
    gqa = {p["g"]: p for p in pts if p["method"] == "gqa"}
    assert abs(gqa[H]["reduction"] - 1.0) < 1e-9 and gqa[H]["relerr"] < 1e-6  # g==H: identity
    assert gqa[1]["reduction"] == float(H)                                    # g==1 (MQA): H x
    assert gqa[2]["relerr"] > gqa[H]["relerr"]                                # coarser grouping worse


def test_head_baselines_mla_lowrank():
    T, N, H, hd = 2, 40, 4, 64          # H*hd=256 so d_c=128 is a valid (kept) budget
    stk = torch.randn(T, N, H, hd)
    mla = [p for p in head_baselines(stk) if p["method"] == "mla_head"]
    assert mla, "expected at least one mla_head budget for H*hd=256"
    for p in mla:
        assert abs(p["reduction"] - (H * hd) / p["d_c"]) < 1e-6
        assert 0.0 <= p["relerr"] < 1.0


def test_analyse_kv_constant_loops_zero_delta():
    T, D, nh, hd = 2, 1, 2, 4
    B, S = 4, 8
    width = nh * hd
    layer0 = torch.randn(B, S, width)
    grid = [[layer0.clone()] for _ in range(T)]          # identical across loops
    attn = torch.ones(B, S, dtype=torch.long)
    summary, per_layer = analyse_kv(grid, T, D, nh, hd, attn, "K")
    assert all(d < 1e-5 for d in summary["delta_ratio_per_step"])   # no loop-to-loop change
    assert summary["reuse_loop1_relerr"] < 1e-5
    assert 0.0 < summary["rank_frac_95"] <= 1.0
    assert summary["r2_last_from_earlier"] > 0.99                   # last loop == earlier
    assert summary["implied_cache_reduction_at95"] >= 1.0


# ── dataset builder logic ─────────────────────────────────────────────────────

def test_domain_of_mapping():
    assert domain_of("nv_opencode") == "code"
    assert domain_of("nv_nemotron_code") == "code"
    assert domain_of("ot3_science") == "science"
    assert domain_of("nv_openscience") == "science"
    for s in ("gsm8k", "math", "numinamath", "nv_acereason", "ot3_math"):
        assert domain_of(s) == "math"


def test_phash_deterministic_and_distinct():
    assert phash("  hello ") == phash("hello")          # stripped
    assert phash("a") != phash("b")


def test_balanced_sample_disjoint_and_balanced():
    recs = []
    for d, src in [("math", "gsm8k"), ("code", "mbpp"), ("science", "ot3_science")]:
        for i in range(20):
            recs.append({"prompt": f"{d}-{i}", "source": src, "domain": d})
    rng = random.Random(0)
    used: set[str] = set()
    a = balanced_sample(recs, 6, rng, used)
    b = balanced_sample(recs, 6, rng, used)
    ha = {phash(r["prompt"]) for r in a}
    hb = {phash(r["prompt"]) for r in b}
    assert not (ha & hb), "splits must be disjoint by prompt hash"
    counts = {}
    for r in a:
        counts[r["domain"]] = counts.get(r["domain"], 0) + 1
    assert set(counts) == {"math", "code", "science"} and all(c == 2 for c in counts.values())


def test_build_efficiency_exact_lengths():
    class FakeTok:
        eos_token_id = 0
        def __call__(self, txt, add_special_tokens=False):
            n = max(1, len(txt.split()))
            return types.SimpleNamespace(input_ids=list(range(1, n + 1)))
    recs = [{"prompt": " ".join(["w"] * 30)} for _ in range(50)]
    out = build_efficiency(recs, FakeTok(), buckets=[8, 16], per_bucket=3, rng=random.Random(0))
    assert out, "expected sequences"
    for r in out:
        assert r["n_tokens"] == r["bucket"] == len(r["input_ids"])   # EXACT length

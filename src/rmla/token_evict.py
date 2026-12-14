"""Token-axis KV eviction (StreamingLLM / H2O style) — the COMPOSABLE baseline (branch jon/rmla).

rMLA compresses the *bytes per cached token* (loop-axis rank). Token eviction compresses the
*number of cached tokens* (sequence axis): keep the first `sink` "attention-sink" tokens plus the
most recent `window` tokens, evict the middle. The two axes are orthogonal, so they **compose
multiplicatively** — that is the long-context deployment story (paper R7 composition figure):

    cached scalars/token/layer  =  (teacher 2·T·H·hd  /  rMLA reduction R)
    cached tokens               =  min(L, sink+window)               # eviction caps this
    total KV  =  min(L, sink+window) · (2·T·H·hd / R) · bytes        # rMLA × eviction

So eviction turns the cache from O(L) into a CONSTANT min(L, sink+window) beyond the window, and
rMLA makes that constant plateau R× lower. Eviction alone bounds memory but loses information
outside the kept set (the quality cost we measure); rMLA loses none of the kept tokens' fidelity.

This module is decoder-agnostic: `StreamingKVEvictor.apply(cache)` truncates a HuggingFace-style
KV cache (per-(loop,layer) `key_cache`/`value_cache` tensors shaped (B, H, S, hd)) along the token
axis, so it works identically on the teacher cache and on rMLA's reconstructed cache — that is what
makes the composition a drop-in rather than a new architecture.
"""
from __future__ import annotations

import dataclasses
from typing import Optional, Sequence

import torch


@dataclasses.dataclass
class StreamingKVEvictor:
    """Keep `sink` initial + `window` most-recent tokens; evict the middle. `budget = sink+window`
    is the cached-token cap (independent of context length once exceeded)."""

    sink: int = 4
    window: int = 1020

    def __post_init__(self):
        assert self.sink >= 0 and self.window >= 1, "need sink>=0, window>=1"

    @property
    def budget(self) -> int:
        return self.sink + self.window

    def cached_tokens(self, seq_len: int) -> int:
        """How many tokens remain cached at sequence length `seq_len`."""
        return min(seq_len, self.budget)

    def reduction(self, seq_len: int) -> float:
        """Token-axis reduction at `seq_len` (1.0 until the budget is exceeded)."""
        return seq_len / self.cached_tokens(seq_len)

    def keep_index(self, seq_len: int, device=None) -> torch.Tensor:
        """Indices (long tensor) to KEEP at sequence length `seq_len` — [0:sink] ∪ [seq_len-window:].
        Returns the full range while within budget (no eviction)."""
        if seq_len <= self.budget:
            return torch.arange(seq_len, device=device)
        return torch.cat([torch.arange(self.sink, device=device),
                          torch.arange(seq_len - self.window, seq_len, device=device)])

    @torch.no_grad()
    def apply(self, cache) -> int:
        """Evict in-place on a HF cache (`.key_cache`/`.value_cache` lists, tensors (B,H,S,hd)) OR
        a (key_cache, value_cache) tuple of such lists. Returns the kept token count. No-op while
        the sequence is within budget. Sink + recent original-position rows are kept (the post-RoPE
        K phase of kept tokens is preserved — an H2O-style drop, not StreamingLLM position-recoding)."""
        kc, vc = (cache.key_cache, cache.value_cache) if hasattr(cache, "key_cache") else cache
        if not kc:
            return 0
        seq_len = kc[0].shape[2]
        if seq_len <= self.budget:
            return seq_len
        idx = self.keep_index(seq_len, device=kc[0].device)
        for i in range(len(kc)):
            kc[i] = kc[i].index_select(2, idx).contiguous()
            vc[i] = vc[i].index_select(2, idx).contiguous()
        return idx.numel()


def compose_kv_bytes(teacher_bytes_per_token: float, ctx_len: int, *,
                     rmla_reduction: float = 1.0,
                     evictor: Optional[StreamingKVEvictor] = None) -> float:
    """Total KV-cache bytes at `ctx_len` under (optionally) rMLA byte-compression AND token
    eviction — the exact composition used for the long-context memory figure.

    bytes = cached_tokens(ctx_len) · teacher_bytes_per_token / rmla_reduction."""
    toks = evictor.cached_tokens(ctx_len) if evictor else ctx_len
    return toks * teacher_bytes_per_token / rmla_reduction

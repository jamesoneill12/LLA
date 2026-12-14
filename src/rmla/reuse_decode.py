"""Decode-only last-step K/V reuse (the Ouro Sec. 5.4.2 / Table 14 baseline), as a streaming decoder.

Ouro reports that reusing the FINAL recurrent step's K/V for every step is harmful during prefill (>10 GSM8K
points) but near-lossless during decoding (78.85 vs 78.92 GSM8K at 4x cache reduction on generated tokens).
Our zero-parameter `ReuseLoopKV` control broadcasts the final loop over ALL tokens including the prompt, i.e.
the prefill regime. This decoder reproduces the decode-only regime exactly:

  PREFILL  — the unmodified teacher with its full per-loop cache (prompt tokens keep all T loops).
  DECODE   — one teacher forward per new token (its own step-t K/V is exact for that step, as in Ouro's
             implementation); afterwards the cache row just appended is overwritten in loops 0..T-2 with the
             loop T-1 row, so every later token reads only the final loop's K/V for generated tokens.

The live cache is not shrunk here (rows are overwritten in place), so the accuracy measured is exactly what a
store that keeps one loop per generated token would give; the memory saving is the geometric 1/T on generated
tokens with the prompt cache unchanged. No codec, no training.
"""
from __future__ import annotations

import torch

from src.rmla.cached_decode import RMLACachedDecoder


class LastLoopReuseDecoder(RMLACachedDecoder):
    def __init__(self, teacher, *, reuse_loop: int = -1, average: bool = False):
        # codecs=None: nothing is reconstructed; we only need the cache patch, geometry and generate().
        super().__init__(teacher, codecs=None)
        self.reuse_loop = reuse_loop % self.T
        self.average = average

    @torch.no_grad()
    def prefill(self, input_ids, attention_mask=None, position_ids=None):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if position_ids is None:
            position_ids = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)
        out = self.model(input_ids, attention_mask=attention_mask, position_ids=position_ids,
                         use_cache=True, past_key_values=None)
        return out.logits, out.past_key_values

    @torch.no_grad()
    def _collapse_last_row(self, cache):
        T, D, r = self.T, self.D, self.reuse_loop
        for d in range(D):
            if self.average:                                   # Ouro's "averaged reuse": mean over the T loops
                k_src = sum(cache.key_cache[t * D + d][:, :, -1:, :] for t in range(T)) / T
                v_src = sum(cache.value_cache[t * D + d][:, :, -1:, :] for t in range(T)) / T
            else:
                src = r * D + d
                k_src = cache.key_cache[src][:, :, -1:, :]
                v_src = cache.value_cache[src][:, :, -1:, :]
            for t in range(T):
                if t == r and not self.average:
                    continue
                idx = t * D + d
                cache.key_cache[idx][:, :, -1:, :] = k_src
                cache.value_cache[idx][:, :, -1:, :] = v_src

    @torch.no_grad()
    def decode_step(self, next_tok, cache, position_ids=None, attention_mask=None):
        out = self.model(next_tok, past_key_values=cache, use_cache=True,
                         position_ids=position_ids, attention_mask=attention_mask)
        cache = out.past_key_values
        self._collapse_last_row(cache)
        return out.logits, cache

    decode_step_fast = decode_step


class HybridReuseDecoder(RMLACachedDecoder):
    """LLA prefill + decode-only last-loop reuse for generated tokens.

    Prompt tokens are stored as LLA latents (the codec's reconstruction, as in `RMLACachedDecoder.prefill`, so the
    prompt cache shrinks by rho); each generated token is decoded with one teacher forward and then keeps only its
    final loop's exact K/V (broadcast over loops, as in `LastLoopReuseDecoder`), so generated tokens shrink by T
    with no drift through the codec. Composes the two mechanisms the public critique contrasted."""

    def __init__(self, teacher, codecs, *, reuse_loop: int = -1, **kw):
        super().__init__(teacher, codecs, **kw)
        self.reuse_loop = reuse_loop % self.T
        self.average = False

    _collapse_last_row = LastLoopReuseDecoder._collapse_last_row

    @torch.no_grad()
    def decode_step(self, next_tok, cache, position_ids=None, attention_mask=None):
        out = self.model(next_tok, past_key_values=cache, use_cache=True,
                         position_ids=position_ids, attention_mask=attention_mask)
        cache = out.past_key_values
        self._collapse_last_row(cache)
        return out.logits, cache

    decode_step_fast = decode_step

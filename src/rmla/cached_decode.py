"""Streaming latent-KV decode for the rMLA codec (branch jon/rmla).

The STEP-4 quality swap (`src.rmla.swap`) is teacher-forced: it reconstructs every
position's K/V in a single full-sequence forward. Autoregressive *generation* and the
STEP-5 efficiency claims need an O(n) cached decoder where each token's K/V is stored
as the small latent and reconstructed on read. This module is that decoder.

Two regimes, both reproducing the trained objective (every *attended* key/value is the
codec reconstruction):

  PREFILL — two passes, exactly `rmla_verify_swap`/`train_rmla` but with use_cache=True
    on pass 2. Pass 1 captures the pre-RoPE K_t/V_t for the whole prompt; the codec
    reconstructs them; pass 2 forces the reconstructed pre-RoPE K̂ at each k_proj output,
    so RoPE is applied downstream as usual and the cache ends up holding the *post-RoPE*
    reconstruction. The prompt's last-token logits are therefore the faithful rMLA logits
    and the cache is the faithful rMLA cache.

  DECODE STEP — one forward for the new token (its own diagonal key is the true K for
    that single position — a negligible, train-consistent-up-to-one-row deviation), then
    the new token's pre-RoPE K_t/V_t are reconstructed through the codec, RoPE for the
    token's position is re-applied to K̂ (V carries no RoPE), and the cache's last slot at
    every (loop,layer) is overwritten with the reconstruction — so every *subsequent*
    token attends to the latent reconstruction.

Cache layout (Ouro `UniversalTransformerCache`): slot index = t*D + d, tensor (B,H,S,hd),
sequence on dim 2. RoPE/cos-sin come from the model's own `rotary_emb`, shared across
loops (same position every loop) — see `modeling_ouro.OuroModel.forward`.
"""

from __future__ import annotations

import sys

import torch

from src.rmla.swap import _Recorder, _find_one
from src.rmla.lora import set_lora


class RMLACachedDecoder:
    def __init__(self, teacher, codecs, *,
                 k_pat: str = r"(k_proj|key_proj|Wk|w_k)$",
                 v_pat: str = r"(v_proj|value_proj|Wv|w_v)$"):
        self.teacher = teacher
        self.model = teacher.model
        self.codecs = codecs
        self.k_pat, self.v_pat = k_pat, v_pat
        sh = teacher.shape
        self.T, self.D = sh.num_recurrent_steps, sh.num_layers
        self.H = sh.num_key_value_heads or sh.num_attention_heads
        self.layers = teacher.layer_modules
        # cached decode needs use_cache=True -> Ouro's UniversalTransformerCache, which
        # is broken under transformers>=4.54 until patched (OuroTeacher leaves it off
        # since the teacher is forward-only). Idempotent.
        from src.distillation.ouro_generate_patch import apply_ouro_generation_patch
        apply_ouro_generation_patch(self.model)
        # RoPE helpers from the model's own dynamic module (shared across loops).
        mod = sys.modules[type(self.model).__module__]
        self.apply_rope = mod.apply_rotary_pos_emb
        self.rotary_emb = self.model.model.rotary_emb

    # ── codec reconstruction of NEW positions (pre-RoPE) ──────────────────────
    def _reconstruct(self, k_grid, v_grid, sl, B, n, *, out_dtype=None, free_captures=False):
        """k_grid/v_grid[t][d]: (B,S,proj) pre-RoPE captures. Reconstruct the `sl`
        slice (n positions) through each layer codec. Returns khat_pre/vhat_pre
        dicts {(t,d): (B,n,H,hd)} (pre-RoPE).

        `out_dtype` casts each reconstruction to the model's compute dtype immediately —
        identical to the k_proj hook's `.to(out.dtype)`, just earlier — so the float32
        reconstruction is not held at full width across all layers. `free_captures` drops
        each layer's captures the moment it is reconstructed (the caller must hold the only
        other refs). Both default off => byte-identical to the original one-shot path used
        by decode_step; prefill turns them on so a 64k prompt fits (see prefill)."""
        T, D, H = self.T, self.D, self.H
        proj = k_grid[0][0].shape[-1]
        hd = proj // H
        khat, vhat = {}, {}
        for d in range(D):
            kc = self.codecs[d]
            ks = torch.stack([k_grid[t][d][:, sl, :].reshape(B * n, H, hd) for t in range(T)], 0)
            vs = torch.stack([v_grid[t][d][:, sl, :].reshape(B * n, H, hd) for t in range(T)], 0)
            krec, vrec = kc.reconstruct(ks.permute(1, 2, 0, 3), vs.permute(1, 2, 0, 3))  # (B*n,H,T,hd)
            for t in range(T):
                kk = krec[:, :, t, :].reshape(B, n, H, hd)
                vv = vrec[:, :, t, :].reshape(B, n, H, hd)
                if out_dtype is not None:
                    kk, vv = kk.to(out_dtype), vv.to(out_dtype)
                khat[(t, d)], vhat[(t, d)] = kk, vv
            del ks, vs, krec, vrec
            if free_captures:                     # release this layer's captures now
                for t in range(T):
                    k_grid[t][d] = v_grid[t][d] = None
        return khat, vhat, hd

    def _force_handles(self, khat_pre, vhat_pre):
        """Register hooks that replace each (loop,layer) k/v_proj output (pre-RoPE)
        with the codec reconstruction, so the model's own RoPE + cache.update store
        the post-RoPE reconstruction. Returns the handle list (caller removes)."""
        handles, counters = [], {}

        def mk(store, d, axis):
            counters[(axis, d)] = 0

            def hook(module, inp, out):
                t = counters[(axis, d)]
                counters[(axis, d)] = t + 1
                return store[(t, d)].to(out.dtype)
            return hook

        for d in range(self.D):
            km, vm = _find_one(self.layers[d], self.k_pat), _find_one(self.layers[d], self.v_pat)
            handles.append(km.register_forward_hook(mk(khat_pre, d, "k")))
            handles.append(vm.register_forward_hook(mk(vhat_pre, d, "v")))
        return handles

    # ── prefill (two-pass, faithful logits + faithful cache) ──────────────────
    @torch.no_grad()
    def prefill(self, input_ids, attention_mask=None, position_ids=None):
        model, T, D = self.model, self.T, self.D
        B, S = input_ids.shape
        # Left-padded batches: Ouro derives position_ids from cache_position (arange)
        # when not given, which is WRONG for left-pad — pass explicit RoPE positions
        # from the mask so each row's first real token is position 0. For batch=1 / no
        # padding this is exactly arange(0,S), so the single-stream path is unchanged.
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if position_ids is None:
            position_ids = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)
        # pass 1: capture pre-RoPE K/V (no cache)
        rec = _Recorder(self.layers, self.k_pat, self.v_pat)
        try:
            model(input_ids, attention_mask=attention_mask, position_ids=position_ids,
                  use_cache=False)
        finally:
            rec.remove()
        k_grid, v_grid = rec.grid(rec.k_buf, T, D), rec.grid(rec.v_buf, T, D)
        proj = k_grid[0][0].shape[-1]
        # Drop the recorder's own refs so k_grid/v_grid are the sole owners, then
        # reconstruct layer-by-layer, casting to the model dtype and freeing each layer's
        # (float32) captures as we go. At long context the naive one-shot path holds the
        # full float32 captures AND the full float32 reconstruction simultaneously (~2x
        # the bf16 cache each) and OOMs past ~32k; this caps the resident footprint so a
        # 64k prompt fits. Byte-identical result (same reconstruction, same cast the hook
        # would apply), just streamed — the decode-step path is unchanged.
        rec.k_buf.clear(); rec.v_buf.clear()
        mdl_dtype = next(self.model.parameters()).dtype
        khat_bnHhd, vhat_bnHhd, hd = self._reconstruct(k_grid, v_grid, slice(0, S), B, S,
                                                       out_dtype=mdl_dtype, free_captures=True)
        del k_grid, v_grid
        if input_ids.is_cuda:
            torch.cuda.empty_cache()
        khat_pre = {(t, d): khat_bnHhd[(t, d)].reshape(B, S, proj) for t in range(T) for d in range(D)}
        vhat_pre = {(t, d): vhat_bnHhd[(t, d)].reshape(B, S, proj) for t in range(T) for d in range(D)}
        del khat_bnHhd, vhat_bnHhd

        # pass 2: force reconstructed pre-RoPE K̂/V̂ at k_proj/v_proj, WITH cache —
        # the model applies RoPE itself, so the cache holds the post-RoPE reconstruction
        # and the logits are the faithful rMLA logits.
        handles = self._force_handles(khat_pre, vhat_pre)
        set_lora(self.layers, True)                  # student reads the (reconstructed) prompt cache
        try:
            out = model(input_ids, attention_mask=attention_mask, position_ids=position_ids,
                        use_cache=True, past_key_values=None)
        finally:
            set_lora(self.layers, False)
            for h in handles:
                h.remove()
        return out.logits, out.past_key_values

    # ── one decode step (rollback two-pass: reconstruct the new token's K/V) ──
    @torch.no_grad()
    def decode_step(self, next_tok, cache, position_ids=None, attention_mask=None):
        """One token forward. Pass 1 captures the new token's true pre-RoPE K_t/V_t
        (appended to the cache); we reconstruct them, ROLL BACK the appended row, and
        pass 2 re-runs the token forcing the reconstruction so the model's own RoPE +
        cache.update store the post-RoPE K̂/V̂ — fully faithful (diagonal reconstructed
        too), and reusing the model's RoPE instead of re-deriving it.

        `position_ids` (B,1) and `attention_mask` (B, past_len+1) carry the left-pad
        bookkeeping: per-row RoPE position and which past slots are real (so the new
        token never attends to left-pad columns). Both None => single-stream / no-pad,
        where the model's own arange + full-causal mask are already correct."""
        model, T, D = self.model, self.T, self.D
        B = next_tok.shape[0]
        # pass 1: capture true pre-RoPE K/V for the new token (mutates cache: +1 row)
        rec = _Recorder(self.layers, self.k_pat, self.v_pat)
        set_lora(self.layers, True)                  # generated token: student forward
        try:
            model(next_tok, past_key_values=cache, use_cache=True,
                  position_ids=position_ids, attention_mask=attention_mask)
        finally:
            rec.remove()
        k_grid, v_grid = rec.grid(rec.k_buf, T, D), rec.grid(rec.v_buf, T, D)
        P = k_grid[0][0].shape[-1]
        khat_bnHhd, vhat_bnHhd, hd = self._reconstruct(k_grid, v_grid, slice(0, 1), B, 1)
        khat_pre = {k: v.reshape(B, 1, P) for k, v in khat_bnHhd.items()}
        vhat_pre = {k: v.reshape(B, 1, P) for k, v in vhat_bnHhd.items()}

        # roll back the true row pass 1 appended, so pass 2 re-appends the reconstruction
        for idx in range(T * D):
            cache.key_cache[idx] = cache.key_cache[idx][:, :, :-1, :].contiguous()
            cache.value_cache[idx] = cache.value_cache[idx][:, :, :-1, :].contiguous()

        # pass 2: force the reconstruction; model RoPE + cache.update do the rest
        handles = self._force_handles(khat_pre, vhat_pre)
        set_lora(self.layers, True)
        try:
            out = model(next_tok, past_key_values=cache, use_cache=True,
                        position_ids=position_ids, attention_mask=attention_mask)
        finally:
            set_lora(self.layers, False)
            for h in handles:
                h.remove()
        return out.logits, out.past_key_values

    # ── one decode step, SINGLE pass (full-K̂ "fast" decoder) ─────────────────
    @torch.no_grad()
    def decode_step_fast(self, next_tok, cache, position_ids=None, attention_mask=None):
        """One forward for the new token (its own diagonal key/value is the TRUE K/V for that single
        position), then the token's captured pre-RoPE K_t/V_t are pushed through the codec, RoPE for the
        token's position is re-applied to K̂, and the cache's LAST slot at every (loop, layer) is
        overwritten with the reconstruction — so every subsequent token attends to the codec output.
        Same cache layout/size as the teacher (no memory saving); one forward per token instead of two.
        This is the full-K̂ counterpart of `RMLALatentDecoder` with decode_passes=1."""
        model, T, D = self.model, self.T, self.D
        B = next_tok.shape[0]
        rec = _Recorder(self.layers, self.k_pat, self.v_pat)
        set_lora(self.layers, True)
        try:
            out = model(next_tok, past_key_values=cache, use_cache=True,
                        position_ids=position_ids, attention_mask=attention_mask)
        finally:
            set_lora(self.layers, False)
            rec.remove()
        k_grid, v_grid = rec.grid(rec.k_buf, T, D), rec.grid(rec.v_buf, T, D)
        khat, vhat, hd = self._reconstruct(k_grid, v_grid, slice(0, 1), B, 1)   # {(t,d): (B,1,H,hd)} fp32
        cache = out.past_key_values
        if position_ids is None:
            pos = torch.full((B, 1), cache.get_seq_length() - 1, dtype=torch.long, device=next_tok.device)
        else:
            pos = position_ids
        dummy = torch.zeros(1, 1, device=next_tok.device, dtype=next(model.parameters()).dtype)
        cos, sin = self.rotary_emb(dummy, pos)                                    # (B,1,hd)
        for t in range(T):
            for d in range(D):
                idx = t * D + d
                kk = khat[(t, d)].permute(0, 2, 1, 3).to(cos.dtype)               # (B,H,1,hd) pre-RoPE
                _, kk = self.apply_rope(kk, kk, cos, sin)
                vv = vhat[(t, d)].permute(0, 2, 1, 3).to(cos.dtype)
                cache.key_cache[idx][:, :, -1:, :] = kk
                cache.value_cache[idx][:, :, -1:, :] = vv
        return out.logits, cache

    # ── greedy / sampled generation ───────────────────────────────────────────
    @torch.no_grad()
    def generate(self, input_ids, attention_mask=None, *, max_new_tokens=256,
                 do_sample=False, temperature=1.0, top_p=1.0, eos_token_id=None,
                 stop_on_eos=True, tokenizer=None, stop_strings=None, evictor=None,
                 single_pass=False):
        """Greedy/sampled decode, batched + left-pad aware. `attention_mask` (B,S) marks
        real prompt tokens (left-pad => 1s on the right); rows may have different real
        lengths. Per-row RoPE positions and a running attention mask are threaded so a
        left-padded batch decodes token-for-token identically to running each row alone
        (asserted by tests/test_rmla_batched_decode.py).

        `stop_strings` (lm-eval `until`) are honored PER ROW: after each token a row's
        decoded tail is checked and that row halts as soon as a stop marker appears,
        matching the teacher's stock-generate path. Without it rMLA would over-generate
        past the answer and the harness would extract from the ramble — an unfair gap.

        `evictor` is accepted only for signature-parity with FaithfulRMLAGenerator (eval_rmla
        passes it); token eviction is wired only in the faithful path and eval_rmla forces it to
        None here, so the cached path asserts it's None rather than silently ignoring eviction."""
        assert evictor is None, "token eviction not supported in the cached decoder; use --faithful-gen"
        B, S = input_ids.shape
        dev = input_ids.device
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        # per-row RoPE position of the NEXT token to emit = #real prompt tokens; the
        # prompt's real tokens occupy 0..base_pos-1, the first generated token is base_pos.
        base_pos = attention_mask.long().sum(-1)                       # (B,)
        prompt_pos = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)
        logits, cache = self.prefill(input_ids, attention_mask, prompt_pos)
        # left-pad puts the last real token in the last column for every row.
        cur = self._pick(logits[:, -1, :], do_sample, temperature, top_p)
        gen = [cur]
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        run_mask = attention_mask.clone()                              # grows by 1 per step
        pad_id = eos_token_id
        stops = [s for s in (stop_strings or []) if s] if tokenizer is not None else []

        def _update_stop(g):
            if not stops:
                return
            seq = torch.cat(g, dim=1)
            for b in range(B):
                if done[b]:
                    continue
                tail = seq[b, -32:].tolist()
                text = tokenizer.decode(tail, skip_special_tokens=True)
                if any(s in text for s in stops):
                    done[b] = True

        for k in range(max_new_tokens - 1):
            if eos_token_id is not None:
                done |= cur.squeeze(1) == eos_token_id
            _update_stop(gen)
            if stop_on_eos and bool(done.all()):
                break
            pos_ids = (base_pos + k).clamp_min(0).unsqueeze(1)         # (B,1) per-row RoPE pos
            run_mask = torch.cat([run_mask, torch.ones(B, 1, dtype=run_mask.dtype, device=dev)], dim=1)
            step = self.decode_step_fast if single_pass else self.decode_step
            logits, cache = step(cur, cache, position_ids=pos_ids, attention_mask=run_mask)
            nxt = self._pick(logits[:, -1, :], do_sample, temperature, top_p)
            if pad_id is not None:    # finished rows emit eos/pad (keeps decode clean;
                nxt = torch.where(done.unsqueeze(1), torch.full_like(nxt, pad_id), nxt)
            cur = nxt
            gen.append(cur)
        return torch.cat(gen, dim=1)

    @staticmethod
    def _pick(logits, do_sample, temperature, top_p):
        if not do_sample or temperature == 0:
            return logits.argmax(-1, keepdim=True)
        probs = torch.softmax(logits.float() / max(temperature, 1e-6), -1)
        if top_p < 1.0:
            srt, idx = torch.sort(probs, descending=True, dim=-1)
            cum = srt.cumsum(-1)
            srt[cum - srt > top_p] = 0.0
            probs = torch.zeros_like(probs).scatter_(-1, idx, srt)
            probs /= probs.sum(-1, keepdim=True)
        return torch.multinomial(probs, 1)


class FaithfulRMLAGenerator:
    """Reference (slow) generator that is FAITHFUL by construction: every step re-runs
    the full teacher-forced `RMLASwap.logits` over the whole sequence (no KV cache), so
    each position's K/V is reconstructed exactly as in training. O(n^2 * T) — only for
    small-scale eval and as the correctness ORACLE for the streaming `RMLACachedDecoder`.

    The streaming decoder's per-token `decode_step` is not faithful enough for high-
    reconstruction-error codecs (the STEP-7 head/joint baselines degenerate under it,
    while the low-error rMLA codec tolerates it); this path sidesteps that entirely.
    Same `.generate()` signature as RMLACachedDecoder so eval_rmla can swap it in."""

    def __init__(self, swap):
        self.swap = swap

    @torch.no_grad()
    def generate(self, input_ids, attention_mask=None, *, max_new_tokens=256,
                 do_sample=False, temperature=1.0, top_p=1.0, eos_token_id=None,
                 stop_on_eos=True, tokenizer=None, stop_strings=None, evictor=None):
        B = input_ids.shape[0]
        dev = input_ids.device
        seq = input_ids
        attn = attention_mask if attention_mask is not None else torch.ones_like(input_ids)
        gen = []
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        stops = [s for s in (stop_strings or []) if s] if tokenizer is not None else []

        def _evict_mask(attn):
            """StreamingLLM/H2O eviction realised as an attention mask over the FULL re-forward:
            keep each row's first `sink` real tokens + its last `window` real tokens, zero the
            middle, so the model behaves as if the evicted K/V were not cached (faithful to the
            memory figure; this oracle path doesn't itself save memory). Robust to left-pad via
            per-row real-token ordinals; composes with rMLA (rMLA reconstructs the KEPT tokens)."""
            if evictor is None:
                return attn
            real = attn.bool()
            ordn = attn.long().cumsum(1) - 1                       # ordinal among real tokens
            n_real = attn.long().sum(1, keepdim=True)
            keep = real & ((ordn < evictor.sink) | (ordn >= n_real - evictor.window))
            return (attn * keep.to(attn.dtype))

        for _ in range(max_new_tokens):
            logits = self.swap.logits(seq, attention_mask=_evict_mask(attn))   # (B, S, V) faithful
            cur = RMLACachedDecoder._pick(logits[:, -1, :], do_sample, temperature, top_p)
            if eos_token_id is not None:
                cur = torch.where(done.unsqueeze(1), torch.full_like(cur, eos_token_id), cur)
            gen.append(cur)
            if eos_token_id is not None:
                done |= cur.squeeze(1) == eos_token_id
            if stops:
                g = torch.cat(gen, dim=1)
                for b in range(B):
                    if not done[b] and any(
                        s in tokenizer.decode(g[b, -32:].tolist(), skip_special_tokens=True)
                        for s in stops):
                        done[b] = True
            if stop_on_eos and bool(done.all()):
                break
            seq = torch.cat([seq, cur], dim=1)
            attn = torch.cat([attn, torch.ones(B, 1, dtype=attn.dtype, device=dev)], dim=1)
        return torch.cat(gen, dim=1)

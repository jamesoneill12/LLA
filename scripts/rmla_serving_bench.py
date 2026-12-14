#!/usr/bin/env python3
"""End-to-end serving benchmark: teacher (full KV cache) vs full-RoPE LLA with the latent-store decoder.

Both arms run the REAL Ouro forward end to end (embeddings, T x D blocks, MLPs, LM head) on one GPU; the
only difference is the per-request state: the teacher keeps 2*T*D*H*hd bf16 scalars per token, LLA keeps
(r_k+r_v)*H*D latents per token and reconstructs tile-by-tile inside attention (`src/rmla/latent_decode.py`).
Both caches are PREALLOCATED (no per-step torch.cat), so the comparison isolates the cache representation.

Per context length, reports (medians over --repeats, with min/max):
  * prefill    : latency and transient peak memory of encoding a real random prompt (batch --prefill-batch),
                 reported separately from decode; the persistent cache bytes are reported alongside.
  * fixed-batch: decode ms/token and aggregate tok/s at each batch in --fixed-batches over --new generated
                 tokens (after --warmup steps), with peak memory and exact persistent cache bytes.
  * max batch  : largest batch in --batches for which allocating the context and decoding --max-steps tokens
                 succeeds (torch.cuda.OutOfMemoryError stops the sweep), and its aggregate tok/s.
The decode steady state is measured over a FABRICATED context (random cache contents) at (B, ctx): the
decode cost of both arms depends only on the tensor dims, not on the values.

    PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=N uv run scripts/rmla_serving_bench.py \
        --ckpt runs/ckpts/conv_rk96_rv160/ckpt.pt --ctx 4096 16384 65536 131072 \
        --fixed-batches 1 32 --new 128 --repeats 5 --out runs/serving_rk96.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402


# ── preallocated teacher cache (Ouro's UniversalTransformerCache semantics, no torch.cat) ────────────────
def make_static_cache_cls(model):
    """Subclass of the model's own UniversalTransformerCache (so Ouro's `needs_universal_cache` accepts it)
    with PREALLOCATED per-slot buffers: update() writes in place and returns a [:L+n] view (no torch.cat)."""
    UTC = sys.modules[type(model).__module__].UniversalTransformerCache

    class StaticUTCache(UTC):
        def __init__(self, n_slots, B, H, cap, hd, dtype, device):
            # do not call UTC.__init__ (it builds growable lists); mirror its attributes
            self.key_cache = [torch.empty(B, H, cap, hd, dtype=dtype, device=device) for _ in range(n_slots)]
            self.value_cache = [torch.empty(B, H, cap, hd, dtype=dtype, device=device) for _ in range(n_slots)]
            self.len = [0] * n_slots
            self.layers = []
            self._seen_tokens = 0
            self.max_cache_size = n_slots
            self.cap = cap

        def fill_random(self, L):
            for k, v in zip(self.key_cache, self.value_cache):
                k[:, :, :L].normal_()
                v[:, :, :L].normal_()
            self.len = [L] * len(self.key_cache)
            self._seen_tokens = L

        def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
            n = key_states.shape[2]
            L = self.len[layer_idx]
            if L + n > self.cap:
                raise RuntimeError("StaticUTCache capacity exceeded")
            self.key_cache[layer_idx][:, :, L:L + n] = key_states
            self.value_cache[layer_idx][:, :, L:L + n] = value_states
            self.len[layer_idx] = L + n
            self._seen_tokens = L + n
            return self.key_cache[layer_idx][:, :, :L + n], self.value_cache[layer_idx][:, :, :L + n]

        def get_seq_length(self, layer_idx=0):
            if layer_idx is None:
                layer_idx = 0
            return self.len[layer_idx]

        def bytes(self):
            L = self.len[0]
            return sum(k[:, :, :L].numel() * k.element_size() * 2 for k in self.key_cache)

    return StaticUTCache


class TeacherArm:
    """Teacher decode with a preallocated full KV cache."""

    def __init__(self, teacher, device):
        self.teacher, self.model, self.dev = teacher, teacher.model, device
        sh = teacher.shape
        self.T, self.D = sh.num_recurrent_steps, sh.num_layers
        self.H = sh.num_key_value_heads or sh.num_attention_heads
        self.hd = self.model.config.head_dim
        self.dtype = next(self.model.parameters()).dtype
        from src.distillation.ouro_generate_patch import apply_ouro_generation_patch
        apply_ouro_generation_patch(self.model)
        self.Cache = make_static_cache_cls(self.model)
        self.cache = None

    def _new_cache(self, B, cap):
        return self.Cache(self.T * self.D, B, self.H, cap, self.hd, self.dtype, self.dev)

    @torch.no_grad()
    def prefill(self, ids, headroom):
        B, S = ids.shape
        self.cache = self._new_cache(B, S + headroom)
        out = self.model(ids, past_key_values=self.cache, use_cache=True)
        return out.logits

    @torch.no_grad()
    def alloc(self, B, L, headroom):
        self.cache = self._new_cache(B, L + headroom)
        self.cache.fill_random(L)

    @torch.no_grad()
    def step(self):
        B = self.cache.key_cache[0].shape[0]
        L = self.cache.get_seq_length()
        tok = torch.randint(0, self.model.config.vocab_size, (B, 1), device=self.dev)
        pos = torch.full((B, 1), L, dtype=torch.long, device=self.dev)
        out = self.model(tok, past_key_values=self.cache, use_cache=True, position_ids=pos)
        return out.logits

    def cache_bytes(self):
        return self.cache.bytes() if self.cache is not None else 0

    def free(self):
        self.cache = None
        torch.cuda.empty_cache()


class LLADArm:
    """LLA-D (layer-level decoupled-RoPE) with its latent-store decoder: state = (c^C, k^R, c^V) per token-layer."""

    def __init__(self, teacher, llad_ckpt, device, chunk, prefill_chunk, decode_passes=1, prefill_passes=2):
        from src.rmla.decoupled_lla import LLADLatentDecoder, load_llad_ckpt
        codecs, self.meta = load_llad_ckpt(llad_ckpt, device)
        self.dec = LLADLatentDecoder(teacher, codecs, codecs[0].cfg, chunk=chunk, prefill_chunk=prefill_chunk,
                                     decode_passes=decode_passes, prefill_passes=prefill_passes)
        self.dev = device

    @torch.no_grad()
    def prefill(self, ids, headroom):
        self.dec.reset()
        self.dec.reserve(ids.shape[0], ids.shape[1] + headroom)
        logits, _ = self.dec.prefill(ids)
        return logits

    @torch.no_grad()
    def alloc(self, B, L, headroom):
        self.dec.bench_alloc(B, L, headroom=headroom)

    @torch.no_grad()
    def step(self):
        return self.dec.bench_step()

    def cache_bytes(self):
        return self.dec.latent_cache_bytes()

    def free(self):
        self.dec.reset()
        torch.cuda.empty_cache()


class LLAArm:
    """Full-RoPE LLA with the latent-store decoder (persistent state = latents only)."""

    def __init__(self, teacher, codecs, device, chunk, prefill_chunk, decode_passes=1, prefill_passes=2, window=0):
        from src.rmla.latent_decode import RMLALatentDecoder
        self.dec = RMLALatentDecoder(teacher, codecs, chunk=chunk, prefill_chunk=prefill_chunk,
                                     prefill_passes=prefill_passes, decode_passes=decode_passes, window=window)
        self.dev = device

    @torch.no_grad()
    def prefill(self, ids, headroom):
        self.dec.reset()
        self.dec.reserve(ids.shape[0], ids.shape[1] + headroom)
        logits, _ = self.dec.prefill(ids)
        return logits

    @torch.no_grad()
    def alloc(self, B, L, headroom):
        self.dec.bench_alloc(B, L, headroom=headroom)

    @torch.no_grad()
    def step(self):
        return self.dec.bench_step()

    def cache_bytes(self):
        return self.dec.latent_cache_bytes() + self.dec.window_bytes()   # hybrid store: latents + exact window ring

    def free(self):
        self.dec.reset()
        torch.cuda.empty_cache()


# ── measurement helpers ───────────────────────────────────────────────────────────────────────────────────
def _sync():
    torch.cuda.synchronize()


def _med(xs):
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs), "n": len(xs),
            "all": xs}


def measure_prefill(arm, ids, headroom, repeats):
    lat, peak, cache_b = [], [], None
    for _ in range(repeats):
        arm.free(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        _sync(); t0 = time.perf_counter()
        arm.prefill(ids, headroom)
        _sync(); lat.append(time.perf_counter() - t0)
        peak.append(torch.cuda.max_memory_allocated() - base)
        cache_b = arm.cache_bytes()
    arm.free()
    return {"latency_s": _med(lat), "peak_over_baseline_bytes": _med(peak), "cache_bytes": cache_b,
            "transient_bytes_median": statistics.median(peak) - cache_b}


def measure_decode(arm, B, L, new, warmup, repeats):
    """Fabricated (B, L) context; time `new` real decode steps after `warmup`. Returns None on OOM."""
    ms, peak, cache_b = [], [], None
    try:
        for _ in range(repeats):
            arm.free(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            arm.alloc(B, L, headroom=warmup + new + 1)
            for _ in range(warmup):
                arm.step()
            _sync(); t0 = time.perf_counter()
            for _ in range(new):
                arm.step()
            _sync(); dt = time.perf_counter() - t0
            ms.append(1000 * dt / new)
            peak.append(torch.cuda.max_memory_allocated() - base)
            cache_b = arm.cache_bytes()
    except torch.cuda.OutOfMemoryError:
        arm.free(); torch.cuda.empty_cache()
        return None
    arm.free()
    m = statistics.median(ms)
    return {"B": B, "ctx": L, "ms_per_token": _med(ms), "tok_s": B * 1000.0 / m,
            "peak_over_baseline_bytes": _med(peak), "cache_bytes": cache_b}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B")
    ap.add_argument("--ckpt", default=None, help="LLA codec checkpoint (train_rmla.py ckpt.pt); needed for the lla arm")
    ap.add_argument("--ctx", type=int, nargs="+", default=[4096, 16384, 65536, 131072])
    ap.add_argument("--fixed-batches", type=int, nargs="+", default=[1, 32])
    ap.add_argument("--batches", type=int, nargs="+",
                    default=[1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024])
    ap.add_argument("--new", type=int, default=128, help="timed decode tokens per fixed-batch run")
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=16, help="decode steps per batch in the max-batch sweep")
    ap.add_argument("--prefill-batch", type=int, default=1)
    ap.add_argument("--prefill-repeats", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=2048, help="latent-store read tile (past positions)")
    ap.add_argument("--prefill-chunk", type=int, default=1024)
    ap.add_argument("--arms", default="teacher,lla", help="comma list of teacher,lla,llad")
    ap.add_argument("--llad-ckpt", default=None, help="LLA-D codec (scripts/rmla_llad_train.py best.pt) for the llad arm")
    ap.add_argument("--window", type=int, default=0, help="lla arm: exact K/V ring for the most recent W tokens (hybrid store)")
    ap.add_argument("--decode-passes", type=int, default=1, choices=[1, 2],
                    help="decode passes for the lla/llad arms (1 = single forward per token)")
    ap.add_argument("--prefill-passes", type=int, default=2, choices=[1, 2],
                    help="prefill passes for the lla/llad arms (2 = faithful re-forward, as the accuracy decoder; "
                         "1 = single pass, intra-chunk attention on true K/V)")
    ap.add_argument("--skip-prefill", action="store_true")
    ap.add_argument("--skip-max-batch", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--s3", default="")
    args = ap.parse_args()

    dev = "cuda"
    from src.distillation.teacher import OuroTeacher
    from src.rmla.swap import load_codecs_from_ckpt
    teacher = OuroTeacher(args.model, torch_dtype=torch.bfloat16, device_map=None)
    teacher.model.to(dev).eval()
    if args.ckpt:
        codecs, meta = load_codecs_from_ckpt(args.ckpt, dev)
        red = meta["summary"]["reduction_vs_teacher"]
    else:
        codecs, meta, red = None, {"summary": {"geometry": {}}}, float("nan")
    free_b, total_b = torch.cuda.mem_get_info()
    props = torch.cuda.get_device_properties(0)
    weights_b = sum(p.numel() * p.element_size() for p in teacher.model.parameters())
    info = {"model": args.model, "ckpt": args.ckpt, "reduction": red,
            "geom": {k: getattr(meta["summary"]["geometry"], "get", lambda k: None)(k) for k in ()},
            "gpu": props.name, "gpu_total_bytes": total_b, "gpu_free_bytes_at_start": free_b,
            "weights_bytes": weights_b, "torch": torch.__version__,
            "attn_impl_teacher": teacher.model.config._attn_implementation,
            "args": vars(args)}
    if codecs is not None:
        info["geom"] = meta["summary"]["geometry"] | {"r_k": codecs[0].k.r, "r_v": codecs[0].v.r}
    print(f"[serve] {props.name} total {total_b/2**30:.1f} GiB free {free_b/2**30:.1f} GiB | weights "
          f"{weights_b/2**30:.2f} GiB | lla codec {red:.2f}x | teacher attn={info['attn_impl_teacher']}", flush=True)

    arms = {}
    if "teacher" in args.arms.split(","):
        arms["teacher"] = TeacherArm(teacher, dev)
    if "lla" in args.arms.split(","):
        arms["lla"] = LLAArm(teacher, codecs, dev, args.chunk, args.prefill_chunk, window=args.window, decode_passes=args.decode_passes,
                             prefill_passes=args.prefill_passes)
    if "llad" in args.arms.split(","):
        assert args.llad_ckpt, "--llad-ckpt required for the llad arm"
        arms["llad"] = LLADArm(teacher, args.llad_ckpt, dev, args.chunk, args.prefill_chunk,
                               decode_passes=args.decode_passes, prefill_passes=args.prefill_passes)
        info["llad"] = {"ckpt": args.llad_ckpt, "reduction": arms["llad"].meta["summary"]["reduction_vs_teacher"],
                        "config": arms["llad"].meta["summary"]["config"]}
    results = {"info": info, "ctx": {}}
    vocab = teacher.model.config.vocab_size

    def dump():
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(results, open(args.out, "w"), indent=2)
        if args.s3:
            subprocess.run(["aws", "s3", "cp", args.out, args.s3], check=False, capture_output=True)

    for L in args.ctx:
        results["ctx"][str(L)] = {}
        for name, arm in arms.items():
            r = {}
            if not args.skip_prefill:
                ids = torch.randint(0, vocab, (args.prefill_batch, L), device=dev)
                try:
                    r["prefill"] = measure_prefill(arm, ids, headroom=1, repeats=args.prefill_repeats)
                    p = r["prefill"]
                    print(f"[serve] ctx={L:>6} {name:>7} prefill B={args.prefill_batch}: "
                          f"{p['latency_s']['median']*1000:8.0f} ms | cache {p['cache_bytes']/2**30:6.2f} GiB | "
                          f"transient {p['transient_bytes_median']/2**30:6.2f} GiB", flush=True)
                except torch.cuda.OutOfMemoryError:
                    arm.free(); torch.cuda.empty_cache()
                    r["prefill"] = "OOM"
                    print(f"[serve] ctx={L:>6} {name:>7} prefill: OOM", flush=True)
                del ids
            r["fixed"] = {}
            for B in args.fixed_batches:
                m = measure_decode(arm, B, L, args.new, args.warmup, args.repeats)
                r["fixed"][str(B)] = m if m is not None else "OOM"
                if m is None:
                    print(f"[serve] ctx={L:>6} {name:>7} B={B:>4}: OOM", flush=True)
                else:
                    print(f"[serve] ctx={L:>6} {name:>7} B={B:>4}: {m['ms_per_token']['median']:7.1f} ms/tok "
                          f"[{m['ms_per_token']['min']:.1f}-{m['ms_per_token']['max']:.1f}] "
                          f"{m['tok_s']:8.1f} tok/s | cache {m['cache_bytes']/2**30:6.2f} GiB | "
                          f"peak {m['peak_over_baseline_bytes']['median']/2**30:6.2f} GiB", flush=True)
            if not args.skip_max_batch:
                best, rows = None, []
                for B in args.batches:
                    m = measure_decode(arm, B, L, args.max_steps, 2, 1)
                    if m is None:
                        print(f"[serve] ctx={L:>6} {name:>7} maxbatch sweep B={B:>4}: OOM (stop)", flush=True)
                        break
                    rows.append({"B": B, "tok_s": m["tok_s"], "ms_per_token": m["ms_per_token"]["median"],
                                 "peak_over_baseline_bytes": m["peak_over_baseline_bytes"]["median"],
                                 "cache_bytes": m["cache_bytes"]})
                    best = rows[-1]
                    print(f"[serve] ctx={L:>6} {name:>7} maxbatch sweep B={B:>4}: {m['tok_s']:8.1f} tok/s "
                          f"peak {m['peak_over_baseline_bytes']['median']/2**30:6.2f} GiB", flush=True)
                r["max_batch"] = {"max_B": best["B"] if best else 0, "at_max": best, "sweep": rows}
            results["ctx"][str(L)][name] = r
            dump()
    print(f"[serve] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()

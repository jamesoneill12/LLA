"""STEP 3 — conversion fine-tune for the rMLA cross-loop latent KV codec (jon/rmla).

The teacher (Ouro) is **fully frozen**; the only trainable parameters are the
per-layer codec projections (`CrossLoopLatentKV.k/v.{down,up,mu}`), initialised
from SVD (`scripts/rmla_init.py`). We fine-tune them to make the model's *logits*
match the frozen teacher when its per-loop K/V are reconstructed through the codec
— i.e. recover the quality that SVD-init alone leaves on the table
(`scripts/rmla_verify_swap.py` measured KL≈0.41 @3.2× before training).

Mechanism (per batch) reuses the *validated* two-pass swap from rmla_verify_swap:
  pass 1 (no_grad): capture pre-RoPE K_t/V_t per (loop,layer) + teacher logits.
  reconstruct      : encode→decode the stacked-loop K/V through the codec
                     (input detached; gradient flows into codec down/up/mu only).
  pass 2 (grad)    : forward hooks replace each k_proj/v_proj output with K̂/V̂;
                     teacher weights are frozen, so grad reaches only the codec.
  loss             : KL(teacher ‖ rMLA) on real tokens (the acceptance metric),
                     + optional K/V reconstruction MSE auxiliary (λ-weighted).

Codec compute runs in fp32 (stable AdamW on small matrices); the teacher runs in
bf16 and K̂/V̂ are cast to bf16 at the insertion point. Checkpoints (codec state +
optimizer) sync to s3://…/rmla/ckpts/<tag>/ so a spot reclaim resumes for free.

Example (pilot):
    CUDA_VISIBLE_DEVICES=0 uv run scripts/train_rmla.py \
        --init runs/init/rk128_rv192 \
        --steps 400 --batch 2 --max-tokens 512 --lr 1e-3 \
        --eval-every 50 --out runs/ckpts/rk128_rv192
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.rmla_kv_probe import KVRecorder, build_input_ids, log  # noqa: E402
from scripts.rmla_verify_swap import kl_top1  # noqa: E402
from src.rmla.baselines import load_codecs  # noqa: E402  (codec-aware: rmla | mla_head | rmla_x_mla_head)
from src.rmla.lora import install_lora, load_lora_state, lora_params, lora_state_dict, set_lora  # noqa: E402
from src.distillation.teacher import OuroTeacher  # noqa: E402


def stream_prompts(path: str):
    """Infinite generator of prompt strings from a {prompt,...} JSONL."""
    while True:
        with open(path) as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                p = json.loads(ln).get("prompt")
                if isinstance(p, str) and p.strip():
                    yield p.strip()


def load_eval_prompts(path: str, n: int) -> list[str]:
    out = []
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            p = json.loads(ln).get("prompt")
            if isinstance(p, str) and p.strip():
                out.append(p.strip())
            if len(out) >= n:
                break
    return out


def stream_completions(path: str):
    """Infinite generator of {prompt_ids, completion_ids} records from the teacher-
    completion JSONL (scripts/rmla_gen_completions.py output)."""
    while True:
        with open(path) as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                r = json.loads(ln)
                if r.get("prompt_ids") and r.get("completion_ids"):
                    yield r


def build_completion_batch(recs, max_tokens, dev, pad_id):
    """Build [prompt_ids + completion_ids] sequences (right-padded) and a `keep`
    mask over the COMPLETION-GENERATION positions — i.e. positions whose next-token
    target is a completion token (P-1 .. P+C-2). KL/attn supervision over `keep`
    therefore trains the codec through the teacher's reasoning, answer, and EOS —
    the generation regime the prompt-only fine-tune never covered."""
    seqs, comp_spans = [], []
    for r in recs:
        p, c = list(r["prompt_ids"]), list(r["completion_ids"])
        # the prompt is the completion's conditioning context — keep it intact (teacher
        # K/V are only valid given the real prompt). Only if the prompt alone overflows
        # do we trim its head; then truncate the COMPLETION tail to fit.
        if len(p) >= max_tokens:
            p = p[-(max_tokens - 1):]
        c = c[:max(1, max_tokens - len(p))]
        seqs.append(p + c)
        comp_spans.append((len(p), len(c)))           # (P, C) within this seq
    maxlen = max(len(s) for s in seqs)
    B = len(seqs)
    input_ids = torch.full((B, maxlen), pad_id, dtype=torch.long)
    attn = torch.zeros((B, maxlen), dtype=torch.long)
    keep = torch.zeros((B, maxlen), dtype=torch.bool)
    for j, (s, (P, C)) in enumerate(zip(seqs, comp_spans)):
        input_ids[j, :len(s)] = torch.tensor(s)
        attn[j, :len(s)] = 1
        keep[j, max(0, P - 1):P + C - 1] = True        # positions that generate completion tokens
    return (input_ids.to(dev), attn.to(dev), keep.reshape(-1).to(dev))


def reconstruct_with_grad(codecs, k_grid, v_grid, T, D, H, hd, proj, keep, keep_cpu, dev):
    """encode→decode the captured per-loop K/V through the codec, returning
    khat/vhat dicts of (B*S, proj) tensors. Gradient flows into the codec
    params (the captured K/V inputs are detached). Pad rows keep their captured
    value (masked out of the loss); only `keep` rows carry the reconstruction."""
    from src.rmla.swap import _codec_src_layer
    khat, vhat = {}, {}
    for d in range(D):
        kc = codecs[d]
        # CLA followers reconstruct from their block leader's captured K/V (cross-layer); all
        # other codecs use the layer's own K/V. _codec_src_layer encapsulates the routing.
        src = _codec_src_layer(kc, d)
        ks = torch.stack([k_grid[t][src].reshape(-1, H, hd)[keep_cpu] for t in range(T)], 0)
        vs = torch.stack([v_grid[t][src].reshape(-1, H, hd)[keep_cpu] for t in range(T)], 0)
        ks = ks.permute(1, 2, 0, 3).to(dev, torch.float32)   # (N,H,T,hd)
        vs = vs.permute(1, 2, 0, 3).to(dev, torch.float32)
        krec, vrec = kc.reconstruct(ks, vs)                  # (N,H,T,hd), grad
        for t in range(T):
            kf = k_grid[t][d].reshape(-1, proj).clone().to(dev, torch.float32)
            vf = v_grid[t][d].reshape(-1, proj).clone().to(dev, torch.float32)
            kf[keep] = krec[:, :, t, :].reshape(-1, proj)
            vf[keep] = vrec[:, :, t, :].reshape(-1, proj)
            khat[(t, d)] = kf
            vhat[(t, d)] = vf
    return khat, vhat


class AttnRecorder:
    """Capture each layer's per-loop attention-block output (post-o_proj) — the
    `self_attn` forward returns (attn_output, attn_weights), and fires once per
    loop. Used for deep supervision: matching the teacher's attention *output*
    (the downstream quantity) gives every codec a direct local gradient, unlike
    final-logit KL which must back-propagate through all D frozen layers. We
    supervise the attention output rather than raw K/V on purpose — raw-K/V MSE
    would pull back toward SVD-init and fight the logit objective."""

    def __init__(self, layers, detach: bool, target: str = "attn"):
        # target="attn": hook self_attn (attention-block output, post-o_proj).
        # target="layer": hook the whole decoder layer (output = residual stream
        #   after attn+MLP) — the most complete "rMLA-on vs rMLA-off per block".
        self.buf = {d: [] for d in range(len(layers))}
        self.detach = detach
        self.handles = []
        for d, layer in enumerate(layers):
            mod = layer if target == "layer" else (
                getattr(layer, "self_attn", None) or getattr(layer, "attn"))
            self.handles.append(mod.register_forward_hook(self._mk(d)))

    def _mk(self, d):
        def hook(m, i, o):
            out = o[0] if isinstance(o, tuple) else o
            self.buf[d].append(out.detach() if self.detach else out)
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()

    def grid(self, T):
        return {(t, d): self.buf[d][t] for d in self.buf for t in range(T)}


def make_swap_handles(layers, khat, vhat, B, S, proj, k_pat, v_pat):
    """Register forward hooks that replace each (loop,layer) k/v_proj output with
    the reconstructed tensor. A per-(axis,layer) counter maps successive calls to
    loops 0..T-1 (k_proj fires exactly once per loop per layer)."""
    handles, counters = [], {}

    def mk_hook(store, d, axis):
        counters[(axis, d)] = 0

        def hook(module, inp, out):
            t = counters[(axis, d)]
            counters[(axis, d)] = t + 1
            return store[(t, d)].reshape(B, S, proj).to(out.dtype)
        return hook

    for d in range(len(layers)):
        km = KVRecorder._find_one(layers[d], k_pat)
        vm = KVRecorder._find_one(layers[d], v_pat)
        handles.append(km.register_forward_hook(mk_hook(khat, d, "k")))
        handles.append(vm.register_forward_hook(mk_hook(vhat, d, "v")))
    return handles


def self_latent_kv(teacher, codecs, layers, input_ids, attn, khat, vhat, T, D, H, hd, proj, keep, dev, k_pat, v_pat,
                   k_grid=None, v_grid=None, self_mask=None, iters=1, window=0):
    """iters>1: repeat the self pass on the previous iteration's (detached) self latents, approaching the streaming
    decoder's fixed point where every generated token's K/V comes from hidden states that attended through the
    latents of OTHER self-K/V tokens (compounding exposure). Each iteration costs one no-grad forward."""
    for _ in range(max(1, iters) - 1):
        with torch.no_grad():
            khat, vhat = _self_latent_kv_once(teacher, codecs, layers, input_ids, attn, khat, vhat, T, D, H, hd, proj,
                                              keep, dev, k_pat, v_pat, k_grid, v_grid, self_mask, window)
    return _self_latent_kv_once(teacher, codecs, layers, input_ids, attn, khat, vhat, T, D, H, hd, proj, keep, dev,
                                k_pat, v_pat, k_grid, v_grid, self_mask, window)


def _window_index(attn, W):
    """Flattened (B*S) indices of the last W real tokens of each row (right-padded batches)."""
    B, S = attn.shape
    last = attn.long().sum(1) - 1                                   # (B,)
    ar = torch.arange(S, device=attn.device)[None]                 # (1,S)
    m = (ar <= last[:, None]) & (ar > (last[:, None] - W))
    return m.reshape(-1).nonzero(as_tuple=True)[0]


def _self_latent_kv_once(teacher, codecs, layers, input_ids, attn, khat, vhat, T, D, H, hd, proj, keep, dev, k_pat, v_pat,
                         k_grid=None, v_grid=None, self_mask=None, window=0):
    """Exposure-consistent ("self-latents") K/V: run the SWAPPED model once (no grad) on the given
    reconstructions, record the K/V projections it produces itself (i.e. from hidden states that attended
    through latents -- what a streaming latent-store decoder stores), and re-encode/decode THOSE through the
    codec with grad. The recorder is registered before the swap hooks so it sees the module's own output."""
    kd = {k: v.detach() for k, v in khat.items()}
    vd = {k: v.detach() for k, v in vhat.items()}
    rec = KVRecorder(layers, k_pat, v_pat)
    handles = make_swap_handles(layers, kd, vd, input_ids.shape[0], input_ids.shape[1], proj, k_pat, v_pat)
    set_lora(layers, True)
    try:
        with torch.no_grad():
            teacher.model(input_ids, attention_mask=attn)
    finally:
        set_lora(layers, False)
        for h in handles:
            h.remove()
        rec.remove()
    k2, v2 = rec.grid(rec.k_buf, T, D), rec.grid(rec.v_buf, T, D)
    if self_mask is not None:
        # served decoder = oracle prefill + self K/V for generated tokens: keep the TEACHER's K/V outside self_mask
        keep_t = (~self_mask).cpu()
        for t in range(T):
            for d in range(D):
                a = k2[t][d].reshape(-1, proj); a[keep_t] = k_grid[t][d].reshape(-1, proj)[keep_t]
                b = v2[t][d].reshape(-1, proj); b[keep_t] = v_grid[t][d].reshape(-1, proj)[keep_t]
    khat2, vhat2 = reconstruct_with_grad(codecs, k2, v2, T, D, H, hd, proj, keep, keep.cpu(), dev)
    if window and window > 0:
        # served-with-window semantics: the most recent W tokens are read EXACTLY (the student's own K/V), the rest
        # through latents. Exact for the last queries of every row, a mixture for earlier ones.
        widx = _window_index(attn, window)
        for t in range(T):
            for d in range(D):
                khat2[(t, d)] = khat2[(t, d)].clone(); vhat2[(t, d)] = vhat2[(t, d)].clone()
                khat2[(t, d)][widx] = k2[t][d].reshape(-1, proj).to(dev, torch.float32)[widx]
                vhat2[(t, d)][widx] = v2[t][d].reshape(-1, proj).to(dev, torch.float32)[widx]
    return khat2, vhat2


def completion_token_mask(keep_flat, B, S):
    """`keep` marks positions that GENERATE completion tokens (P-1..P+C-2); the completion TOKENS themselves
    (whose K/V a server computes through latents) sit one position later."""
    k = keep_flat.view(B, S)
    m = torch.zeros_like(k); m[:, 1:] = k[:, :-1]
    return m.reshape(-1)


@torch.no_grad()
def evaluate(teacher, codecs, prompts, T, D, H, k_pat, v_pat, dev, batch, max_tokens, self_latents=False):
    """Held-out KL(teacher‖rMLA) + top-1 agreement over `prompts`. With self_latents=True the swapped model
    reads latents of ITS OWN K/V (served semantics) instead of the teacher's (oracle semantics)."""
    layers = teacher.layer_modules
    kls, t1s = [], []
    for i in range(0, len(prompts), batch):
        chunk = prompts[i:i + batch]
        input_ids, attn = build_input_ids(teacher.tokenizer, chunk, max_tokens, dev)
        B, S = input_ids.shape
        keep = attn.bool().reshape(-1)
        rec = KVRecorder(layers, k_pat, v_pat)
        try:
            base = teacher.model(input_ids, attention_mask=attn).logits
        finally:
            rec.remove()
        k_grid, v_grid = rec.grid(rec.k_buf, T, D), rec.grid(rec.v_buf, T, D)
        proj = k_grid[0][0].shape[-1]
        hd = proj // H
        khat, vhat = reconstruct_with_grad(codecs, k_grid, v_grid, T, D, H, hd,
                                           proj, keep, keep.cpu(), dev)
        if self_latents:
            khat, vhat = self_latent_kv(teacher, codecs, layers, input_ids, attn, khat, vhat, T, D, H, hd, proj,
                                        keep, dev, k_pat, v_pat)
        handles = make_swap_handles(layers, khat, vhat, B, S, proj, k_pat, v_pat)
        set_lora(layers, True)
        try:
            swap = teacher.model(input_ids, attention_mask=attn).logits
        finally:
            set_lora(layers, False)
            for h in handles:
                h.remove()
        klm, _, t1 = kl_top1(base, swap, keep)
        kls.append(klm); t1s.append(t1)
    return sum(kls) / len(kls), sum(t1s) / len(t1s)


@torch.no_grad()
def evaluate_completion(teacher, codecs, recs, T, D, H, k_pat, v_pat, dev, batch, max_tokens, pad_id, self_latents=False,
                        self_iters=1, self_window=0):
    """On-policy held-out KL(teacher‖rMLA) over the COMPLETION region of `recs` (the
    codec's own rollouts held out of training). Mirrors the completion-mode TRAINING
    forward exactly — reconstruct ALL K/V (prefill regime), score KL only on the
    completion-generation positions — so keep-best on this metric tracks the
    on-policy objective, unlike teacher-forced prompt KL which rises as gsm8k
    improves (the round-1 selection bug)."""
    layers = teacher.layer_modules
    kls, t1s = [], []
    for i in range(0, len(recs), batch):
        chunk = recs[i:i + batch]
        input_ids, attn, keep = build_completion_batch(chunk, max_tokens, dev, pad_id)
        recon_keep = attn.bool().reshape(-1)            # reconstruct ALL K/V (matches prefill)
        B, S = input_ids.shape
        rec = KVRecorder(layers, k_pat, v_pat)
        try:
            base = teacher.model(input_ids, attention_mask=attn).logits
        finally:
            rec.remove()
        k_grid, v_grid = rec.grid(rec.k_buf, T, D), rec.grid(rec.v_buf, T, D)
        proj = k_grid[0][0].shape[-1]
        hd = proj // H
        khat, vhat = reconstruct_with_grad(codecs, k_grid, v_grid, T, D, H, hd,
                                           proj, recon_keep, recon_keep.cpu(), dev)
        if self_latents:
            khat, vhat = self_latent_kv(teacher, codecs, layers, input_ids, attn, khat, vhat, T, D, H, hd, proj,
                                        recon_keep, dev, k_pat, v_pat, k_grid, v_grid, completion_token_mask(keep, B, S),
                                        iters=self_iters, window=self_window)
        handles = make_swap_handles(layers, khat, vhat, B, S, proj, k_pat, v_pat)
        set_lora(layers, True)
        try:
            swap = teacher.model(input_ids, attention_mask=attn).logits
        finally:
            set_lora(layers, False)
            for h in handles:
                h.remove()
        klm, _, t1 = kl_top1(base, swap, keep)
        kls.append(klm); t1s.append(t1)
    return sum(kls) / len(kls), sum(t1s) / len(t1s)


def load_completion_recs(path: str, n: int) -> list[dict]:
    out = []
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            r = json.loads(ln)
            if r.get("prompt_ids") and r.get("completion_ids"):
                out.append(r)
            if len(out) >= n:
                break
    return out


def kl_loss(base_logits, swap_logits, keep):
    """Forward KL(teacher ‖ rMLA) over real-token rows, in fp32."""
    ref = base_logits.reshape(-1, base_logits.shape[-1])[keep].float()
    cmp = swap_logits.reshape(-1, swap_logits.shape[-1])[keep].float()
    p = F.softmax(ref, -1)
    return (p * (F.log_softmax(ref, -1) - F.log_softmax(cmp, -1))).sum(-1).mean()


def sync_s3(local, s3):
    if not s3:
        return
    try:
        subprocess.run(["aws", "s3", "sync", local, s3], check=True,
                       capture_output=True, timeout=600)
        log(f"[s3] synced {local} -> {s3}")
    except Exception as e:  # noqa: BLE001
        log(f"[s3] sync failed: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B")
    ap.add_argument("--total-ut-steps", type=int, default=4)
    ap.add_argument("--init", required=True, help="SVD-init dir (rmla_init.py output)")
    ap.add_argument("--warm-start-ckpt", default=None,
                    help="load codec weights from a converged ckpt.pt (fresh opt/step) — "
                         "continue a prompt-converged codec into the completion-aware phase")
    ap.add_argument("--data", default="runs/data/finetune/finetune_prompts.jsonl")
    ap.add_argument("--completion-data", default=None,
                    help="teacher-completion JSONL (rmla_gen_completions.py). When set, "
                         "distill KL/attn over the COMPLETION region (generation regime) "
                         "instead of prompt tokens — fixes the gsm8k generation collapse.")
    ap.add_argument("--eval-data", default="runs/data/eval/quality/heldout_kl_prompts.jsonl")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-min-frac", type=float, default=0.05, help="cosine floor as fraction of lr")
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--lambda-kl", type=float, default=1.0,
                    help="weight on final-logit KL distillation (set 0 for pure per-block matching)")
    ap.add_argument("--lambda-mse", type=float, default=0.0,
                    help="weight on the K/V reconstruction-MSE auxiliary (pulls toward SVD-init)")
    ap.add_argument("--lambda-attn", type=float, default=0.0,
                    help="weight on per-loop block-output deep supervision (relative MSE)")
    ap.add_argument("--block-target", default="attn", choices=["attn", "layer"],
                    help="deep-supervision target: attn sub-block output, or full decoder-layer output")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0, help="torch/python seed (data order + sampling)")
    ap.add_argument("--lora-r", type=int, default=0, help="native latent-cache training: LoRA rank on the attention "
                    "q/o projections, active only in the student (swapped) forwards; 0 = codec-only")
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    ap.add_argument("--lora-targets", default="q_proj,o_proj")
    ap.add_argument("--self-latents", action="store_true",
                    help="exposure-consistent objective: the swapped model reads latents encoded from ITS OWN K/V "
                         "(what a streaming latent-store decoder stores) rather than the teacher's; 3 forwards/step")
    ap.add_argument("--self-scope", default="completion", choices=["completion", "all"],
                    help="which positions' latents come from the model's own K/V: 'completion' = generated tokens only "
                         "(prompt = oracle prefill, exactly the served decoder; needs --completion-data), 'all' = every position")
    ap.add_argument("--self-iters", type=int, default=1,
                    help="with --self-latents: number of self passes (>1 approaches the streaming fixed point)")
    ap.add_argument("--self-window", type=int, default=0,
                    help="with --self-latents: keep the EXACT self K/V of the last W real tokens of each row (the served "
                         "decoder's exact recent-token window) instead of their reconstruction -> train what is served")
    ap.add_argument("--self-weight", type=float, default=1.0,
                    help="with --self-latents: loss = (1-w)*KL(oracle latents) + w*KL(self latents)")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-n", type=int, default=32)
    ap.add_argument("--select-metric", default="kl", choices=["kl", "onpolicy_kl"],
                    help="which held-out metric drives keep-best. kl = teacher-forced "
                         "prompt KL (off-policy; ROSE during round-1 on-policy training "
                         "while gsm8k improved, so it ships the warm-start by accident). "
                         "onpolicy_kl = KL over the COMPLETION region of "
                         "--eval-completion-data (the codec's own held-out rollouts) — "
                         "tracks the on-policy objective the way gsm8k does, cheaply.")
    ap.add_argument("--eval-completion-data", default=None,
                    help="held-out completion JSONL (a slice of the self-completions NOT "
                         "used for training) for onpolicy_kl selection. Required when "
                         "--select-metric onpolicy_kl.")
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--keep-periodic", action="store_true",
                    help="also save a distinct step_<N>.pt at each ckpt-every (for post-hoc "
                         "checkpoint selection by a long-generation proxy, not KL)")
    ap.add_argument("--k-pat", default=r"(k_proj|key_proj|Wk|w_k)$")
    ap.add_argument("--v-pat", default=r"(v_proj|value_proj|Wv|w_v)$")
    ap.add_argument("--mem-frac", type=float, default=0.92)
    ap.add_argument("--out", required=True)
    ap.add_argument("--s3", default=None)
    ap.add_argument("--resume", default="auto", choices=["auto", "never"],
                    help="auto: resume codec+optimizer+step from <out>/ckpt.pt "
                         "(pulled from --s3 if local is absent) so a spot reclaim "
                         "continues where it stopped; never: always start fresh")
    args = ap.parse_args()

    # cap CPU intra-op threads: the capture->reconstruct roundtrip is CPU-bound,
    # and N concurrent runs each defaulting to all cores oversubscribes badly
    # (load >> ncores). RMLA_THREADS keeps 8 runs * threads < ncores.
    _thr = int(os.environ.get("RMLA_THREADS", "0"))
    if _thr > 0:
        torch.set_num_threads(_thr)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, dev.index or 0)
    os.makedirs(args.out, exist_ok=True)

    import random as _random
    torch.manual_seed(args.seed); _random.seed(args.seed)
    teacher = OuroTeacher(args.model, torch_dtype=torch.bfloat16, device_map=None)
    teacher.model.to(dev)
    for p in teacher.model.parameters():
        p.requires_grad_(False)
    teacher.model.eval()
    sh = teacher.shape
    T, D = sh.num_recurrent_steps, sh.num_layers
    H = sh.num_key_value_heads or sh.num_attention_heads
    assert T == args.total_ut_steps, f"teacher T={T} != --total-ut-steps {args.total_ut_steps}"

    codecs, summary = load_codecs(args.init, dev)
    if args.warm_start_ckpt:
        # continue from an already-converged codec (e.g. conv_*/ckpt.pt): load codec
        # weights only, fresh optimizer/step. Lets the completion-aware phase ADD
        # generation-regime supervision on top of the prompt-regime convergence.
        ck = torch.load(args.warm_start_ckpt, map_location=dev)
        for c, csd in zip(codecs, ck["codecs"]):
            # strict=False: lets a linear-decoder ckpt warm-start an mlp2 codec —
            # the extra (zero-init) mlp residual params stay 0, so step 0 is
            # numerically identical to the source ckpt, then trains in.
            c.load_state_dict(csd, strict=False)
        log(f"[train] warm-started codec weights from {args.warm_start_ckpt} "
            f"(step {ck.get('step')}, kl {ck.get('kl')})")
    for c in codecs:
        c.float().train()
    params = [p for c in codecs for p in c.parameters()]
    loras = []
    if args.lora_r > 0:
        _targets = tuple(t for t in args.lora_targets.split(",") if t)
        loras = install_lora(teacher.layer_modules, r=args.lora_r, alpha=args.lora_alpha, targets=_targets)
        if args.warm_start_ckpt:
            _ck = torch.load(args.warm_start_ckpt, map_location="cpu", weights_only=False)
            if "lora" in _ck:
                load_lora_state(teacher.layer_modules, _ck["lora"]); log("[train] warm-started LoRA adapters too")
        set_lora(teacher.layer_modules, False)
        log(f"[train] NATIVE latent-cache training: {len(loras)} LoRA adapters (r={args.lora_r}, alpha={args.lora_alpha}, "
            f"targets={_targets}, {sum(p.numel() for p in lora_params(teacher.layer_modules))/1e6:.1f}M params, lr={args.lora_lr})")
    n_param = sum(p.numel() for p in params)
    log(f"[train] T={T} D={D} H={H} | codec params={n_param/1e6:.2f}M "
        f"| reduction={summary['reduction_vs_teacher']:.2f}x | init={args.init}")

    groups = [{"params": params, "lr": args.lr}]
    if loras:
        groups.append({"params": lora_params(teacher.layer_modules), "lr": args.lora_lr})
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd)
    params = params + (lora_params(teacher.layer_modules) if loras else [])   # for grad clipping

    def lr_factor(s):
        if s < args.warmup:                       # linear warmup
            return (s + 1) / max(1, args.warmup)
        # cosine decay warmup..steps down to lr_min_frac
        import math
        prog = (s - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr_min_frac + (1 - args.lr_min_frac) * 0.5 * (1 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)

    eval_prompts = load_eval_prompts(args.eval_data, args.eval_n)
    pad_id = teacher.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = teacher.tokenizer.eos_token_id or 0
    eval_comp_recs = None
    if args.select_metric == "onpolicy_kl" and not args.eval_completion_data:
        raise SystemExit("--select-metric onpolicy_kl requires --eval-completion-data")
    if args.eval_completion_data:
        eval_comp_recs = load_completion_recs(args.eval_completion_data, args.eval_n)
        if not eval_comp_recs:
            raise SystemExit(f"no usable completion records in {args.eval_completion_data}")
        log(f"[train] SELECTION = on-policy held-out KL over {len(eval_comp_recs)} "
            f"completions from {args.eval_completion_data}")
    completion_mode = args.completion_data is not None
    gen = stream_completions(args.completion_data) if completion_mode else stream_prompts(args.data)
    if completion_mode:
        log(f"[train] COMPLETION-aware distillation over teacher rollouts: {args.completion_data}")

    def run_eval(step):
        for c in codecs:
            c.eval()
        if args.select_metric == "onpolicy_kl":
            kl, t1 = evaluate_completion(teacher, codecs, eval_comp_recs, T, D, H,
                                         args.k_pat, args.v_pat, dev, args.batch,
                                         args.max_tokens, pad_id)
        else:
            kl, t1 = evaluate(teacher, codecs, eval_prompts, T, D, H,
                              args.k_pat, args.v_pat, dev, args.batch, args.max_tokens)
        extra = {}
        if args.self_latents:
            # served semantics (latents of the swapped model's own K/V) is what we ship: select on it, log both.
            # With held-out completions: oracle prefill + self completion tokens, scored on the completion (== server).
            if eval_comp_recs is not None:
                kl_or, t1_or = evaluate_completion(teacher, codecs, eval_comp_recs, T, D, H, args.k_pat, args.v_pat,
                                                   dev, args.batch, args.max_tokens, pad_id)
                kl, t1 = evaluate_completion(teacher, codecs, eval_comp_recs, T, D, H, args.k_pat, args.v_pat,
                                             dev, args.batch, args.max_tokens, pad_id, self_latents=True,
                                             self_iters=args.self_iters, self_window=args.self_window)
            else:
                kl_or, t1_or = kl, t1
                kl, t1 = evaluate(teacher, codecs, eval_prompts, T, D, H,
                                  args.k_pat, args.v_pat, dev, args.batch, args.max_tokens, self_latents=True)
            extra = {"kl_oracle": kl_or, "top1_oracle": t1_or}
        for c in codecs:
            c.train()
        log(f"[eval] step {step}: {args.select_metric}={kl:.4e} top1={t1:.4f}"
            + (f"  (served; oracle kl={extra['kl_oracle']:.4e} top1={extra['top1_oracle']:.4f})" if extra else ""))
        with open(os.path.join(args.out, "eval.jsonl"), "a") as f:
            f.write(json.dumps({"step": step, "metric": args.select_metric,
                                "kl": kl, "top1": t1, **extra}) + "\n")
        return kl, t1

    def save(step, kl, fname="ckpt.pt"):
        """fname=ckpt.pt -> rolling resume checkpoint (latest step, for spot reclaim).
        fname=best.pt  -> the keep-best shippable codec (lowest select-metric so far).
        Both carry full state so either can resume; the driver evals best.pt."""
        sd = {"step": step, "config": vars(args), "kl": kl, "best": best,
              "metric": args.select_metric,
              "codecs": [c.state_dict() for c in codecs],
              **({"lora": lora_state_dict(teacher.layer_modules),
                  "lora_cfg": {"r": args.lora_r, "alpha": args.lora_alpha, "targets": args.lora_targets.split(",")}} if loras else {}),
              "opt": opt.state_dict(), "sched": sched.state_dict()}
        try:
            sd["rng"] = torch.get_rng_state()
            if torch.cuda.is_available():
                sd["cuda_rng"] = torch.cuda.get_rng_state_all()
        except Exception:  # noqa: BLE001
            pass
        torch.save(sd, os.path.join(args.out, fname))
        sync_s3(args.out, args.s3)

    # ── resume (defensive: never crash — fall back to a fresh start) ───────────
    start_step, best = 0, None
    ckpt_path = os.path.join(args.out, "ckpt.pt")
    if args.resume != "never":
        if not os.path.exists(ckpt_path) and args.s3:  # fresh box: try S3
            try:
                subprocess.run(["aws", "s3", "cp", f"{args.s3}/ckpt.pt", ckpt_path],
                               check=True, capture_output=True, timeout=600)
                log(f"[resume] pulled ckpt.pt from {args.s3}")
            except Exception:  # noqa: BLE001
                pass
        if os.path.exists(ckpt_path):
            try:
                ck = torch.load(ckpt_path, map_location=dev)
                for c, csd in zip(codecs, ck["codecs"]):
                    c.load_state_dict(csd)
                opt.load_state_dict(ck["opt"])
                sched.load_state_dict(ck["sched"])
                start_step = int(ck.get("step", 0))
                best = ck.get("best", ck.get("kl"))
                try:
                    if ck.get("rng") is not None:
                        torch.set_rng_state(ck["rng"].cpu())
                    if ck.get("cuda_rng") is not None and torch.cuda.is_available():
                        torch.cuda.set_rng_state_all(ck["cuda_rng"])
                except Exception:  # noqa: BLE001
                    pass
                log(f"[resume] resumed from step {start_step} (best KL={best})")
            except Exception as e:  # noqa: BLE001
                log(f"[resume] load failed ({e}); starting fresh")
                start_step, best = 0, None

    if start_step >= args.steps:
        log(f"[resume] ckpt step {start_step} >= target steps {args.steps}; done")
    if best is None:
        best = run_eval(0)[0]
        save(0, best, "best.pt")          # seed the shippable best (warm-start baseline)
    layers = teacher.layer_modules
    t_start = time.time()
    for step in range(start_step + 1, args.steps + 1):
        chunk = [next(gen) for _ in range(args.batch)]
        if completion_mode:
            input_ids, attn, loss_keep = build_completion_batch(chunk, args.max_tokens, dev, pad_id)
            recon_keep = attn.bool().reshape(-1)   # reconstruct ALL K/V (matches inference prefill)
        else:
            input_ids, attn = build_input_ids(teacher.tokenizer, chunk, args.max_tokens, dev)
            recon_keep = loss_keep = attn.bool().reshape(-1)
        B, S = input_ids.shape

        rec = KVRecorder(layers, args.k_pat, args.v_pat)
        arec = AttnRecorder(layers, detach=True, target=args.block_target) if args.lambda_attn > 0 else None
        with torch.no_grad():
            base = teacher.model(input_ids, attention_mask=attn).logits
        rec.remove()
        teacher_attn = None
        if arec:
            arec.remove(); teacher_attn = arec.grid(T)
        k_grid, v_grid = rec.grid(rec.k_buf, T, D), rec.grid(rec.v_buf, T, D)
        proj = k_grid[0][0].shape[-1]
        hd = proj // H

        khat, vhat = reconstruct_with_grad(codecs, k_grid, v_grid, T, D, H, hd,
                                           proj, recon_keep, recon_keep.cpu(), dev)
        loss_or = None
        if not args.self_latents or args.self_weight < 1.0:
            handles = make_swap_handles(layers, khat, vhat, B, S, proj, args.k_pat, args.v_pat)
            set_lora(layers, True)
            try:
                swap_or = teacher.model(input_ids, attention_mask=attn).logits
            finally:
                set_lora(layers, False)
                for h in handles:
                    h.remove()
            loss_or = kl_loss(base, swap_or, loss_keep)
            if args.self_latents:
                del swap_or
        if args.self_latents:
            # served semantics: latents of the swapped model's own K/V trajectories (3rd forward, grad)
            smask = completion_token_mask(loss_keep, B, S) if (completion_mode and args.self_scope == "completion") else None
            khat, vhat = self_latent_kv(teacher, codecs, layers, input_ids, attn, khat, vhat, T, D, H, hd, proj,
                                        recon_keep, dev, args.k_pat, args.v_pat, k_grid, v_grid, smask, iters=args.self_iters,
                                        window=args.self_window)
        handles = make_swap_handles(layers, khat, vhat, B, S, proj, args.k_pat, args.v_pat)
        arec2 = AttnRecorder(layers, detach=False, target=args.block_target) if args.lambda_attn > 0 else None
        set_lora(layers, True)
        try:
            swap = teacher.model(input_ids, attention_mask=attn).logits
        finally:
            set_lora(layers, False)
            for h in handles:
                h.remove()
        rmla_attn = None
        if arec2:
            arec2.remove(); rmla_attn = arec2.grid(T)

        if args.self_latents:
            kl_self = kl_loss(base, swap, loss_keep)
            loss = args.lambda_kl * ((1.0 - args.self_weight) * loss_or + args.self_weight * kl_self
                                     if loss_or is not None else kl_self)
        else:
            loss = args.lambda_kl * loss_or
        if args.lambda_attn > 0:
            amse = 0.0
            for d in range(D):
                for t in range(T):
                    to = teacher_attn[(t, d)].reshape(-1, teacher_attn[(t, d)].shape[-1])[loss_keep].float()
                    ro = rmla_attn[(t, d)].reshape(-1, rmla_attn[(t, d)].shape[-1])[loss_keep].float()
                    amse = amse + (ro - to).pow(2).sum(-1).mean() / to.pow(2).sum(-1).mean().clamp_min(1e-9)
            loss = loss + args.lambda_attn * amse / (T * D)
        if args.lambda_mse > 0:
            mse = 0.0
            for d in range(D):
                for t in range(T):
                    tgt = k_grid[t][d].reshape(-1, proj).to(dev, torch.float32)[loss_keep]
                    mse = mse + F.mse_loss(khat[(t, d)][loss_keep], tgt)
                    tgt = v_grid[t][d].reshape(-1, proj).to(dev, torch.float32)[loss_keep]
                    mse = mse + F.mse_loss(vhat[(t, d)][loss_keep], tgt)
            loss = loss + args.lambda_mse * mse / (2 * T * D)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        opt.step(); sched.step()

        if step % 10 == 0 or step == 1:
            tok_s = step * B * S / (time.time() - t_start)
            log(f"[train] step {step}/{args.steps} loss={loss.item():.4e} "
                f"lr={sched.get_last_lr()[0]:.2e} {tok_s:.0f} tok/s")
        if args.eval_every and step % args.eval_every == 0:
            kl = run_eval(step)[0]
            if kl < best:
                best = kl
                save(step, kl, "best.pt")          # keep-best (shippable)
        if args.ckpt_every and step % args.ckpt_every == 0:
            save(step, best)                        # rolling resume (ckpt.pt)
            if args.keep_periodic:                  # distinct per-step ckpts for post-hoc selection
                save(step, best, f"step_{step}.pt")

    kl, t1 = run_eval(args.steps)
    if kl <= best:
        best = kl
        save(args.steps, kl, "best.pt")             # final step is the best -> ship it
    save(args.steps, best)                          # rolling ckpt.pt + final s3 sync
    summary_out = {"init": args.init, "steps": args.steps, "final_kl": kl,
                   "final_top1": t1, "best_kl": best, "select_metric": args.select_metric,
                   "reduction": summary["reduction_vs_teacher"],
                   "config": vars(args)}
    with open(os.path.join(args.out, "train_summary.json"), "w") as f:
        json.dump(summary_out, f, indent=2)
    sync_s3(args.out, args.s3)
    log(f"[done] final held-out KL={kl:.4e} top1={t1:.4f} (init-swap was ~0.41) -> {args.out}")


if __name__ == "__main__":
    main()

"""Evaluate LLA codecs and the uncompressed Ouro teacher with lm-eval.

Loglikelihood scoring uses a two-pass forward with reconstructed per-loop K/V.
For generative tasks, use `--latent-decoder` for native latent-cache decoding or
`--faithful-gen` for the slower re-forward reference. Use `--no-swap` to evaluate
the teacher.
"""

from __future__ import annotations

# scripts/ on sys.path[0] would shadow the HF `evaluate` package with scripts/evaluate.py.
import os as _os
import sys as _sys
if _sys.path and _os.path.basename(_sys.path[0].rstrip("/")) == "scripts":
    _sys.path.pop(0)
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse
import json
import subprocess
import time
from pathlib import Path

import torch

# generative tasks need the streaming decoder, not the teacher-forced swap.
# NB: membership here is what selects the 2-pass streaming decoder (dec). A
# generate_until task that is NOT listed silently falls back to stock teacher
# generation (dec=None) and reports wrong codec numbers. So CoT-MCQA tasks
# (gpqa_*_cot_*) MUST be registered here — unlike the loglikelihood MCQA panel
# (arc/hellaswag/winogrande/mmlu/...), which is teacher-forced single-forward.
_GENERATIVE = {"gsm8k", "gsm8k_cot", "gsm8k_cot_self_consistency", "math",
               "minerva_math", "minerva_math500", "humaneval", "mbpp", "bbh",
               "mmlu_pro",
               "gpqa_diamond_cot_zeroshot", "gpqa_main_cot_zeroshot",
               "gpqa_diamond_cot_n_shot", "gpqa_main_cot_n_shot"}

# Code tasks are NOT scored through lm-eval's `create_test` path: it scores
# Ouro-family models ~0 spuriously (the model rambles instead of emitting a code
# block — see scripts/eval_teacher_code.py / eval_student_code.py). Instead we
# drive the SAME evalplus protocol the teacher_paper_match numbers use: instruct
# prompt + 768-tok greedy gen (through the rMLA streaming decoder) + sanitize +
# evalplus.evaluate. So the codec's HumanEval/MBPP sits on the teacher's axis.
_CODE_TASKS = {"humaneval", "mbpp"}
INSTRUCTION_PREFIX = ("Please provide a self-contained Python script that solves "
                      "the following problem in a markdown code block:")
RESPONSE_PREFIX = ("Below is a Python script with a self-contained function that "
                   "solves the problem and passes corresponding tests:")
STOP_SEQS = ["\n```", "<|im_end|>", "<|endoftext|>", "<|endofmask|>", "</s>"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="ByteDance/Ouro-1.4B")
    p.add_argument("--ckpt", default=None,
                   help="Trained codec checkpoint (conv_*/ckpt.pt). Omit with "
                        "--no-swap to score the bare teacher through this wrapper.")
    p.add_argument("--init", default=None,
                   help="Eval an INFERENCE-ONLY codec straight from its init dir "
                        "(paramless SVD-init layer files), e.g. kv_quant. Mutually "
                        "exclusive with --ckpt; no trained checkpoint needed.")
    p.add_argument("--no-swap", action="store_true",
                   help="Disable the codec swap = bare teacher baseline (identical harness).")
    p.add_argument("--llad-ckpt", default=None,
                   help="LLA-D (layer-level decoupled-RoPE) codec checkpoint from scripts/rmla_llad_train.py "
                        "(best.pt). Loglikelihood runs the teacher-forced decoupled swap; generation uses the "
                        "LLA-D latent-store decoder (left-pad aware, batched via --gen-batch).")
    p.add_argument("--llad-decode-passes", type=int, default=2, choices=[1, 2],
                   help="LLA-D decoder: 2 = every attended key/value (incl. the diagonal) via the latents "
                        "(training-consistent, default); 1 = single forward per token, true diagonal.")
    p.add_argument("--tasks",
                   default="arc_easy,arc_challenge,hellaswag,piqa,winogrande,openbookqa,mathqa")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--num-fewshot", type=int, default=0,
                   help="Few-shot k (default 0, matches teacher MC eval).")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--total-ut-steps", type=int, default=4)
    p.add_argument("--batch-size", default="auto")
    p.add_argument("--gen-batch", type=int, default=16,
                   help="batch size for the streaming rMLA decoder on generative tasks "
                        "(left-padded). The decoder is O(n)-cached and ~30%% GPU-util at "
                        "batch 1, so batching gives a large speedup; 1 = the old "
                        "single-stream path. Loglikelihood ignores this (uses --batch-size).")
    p.add_argument("--last-loop-reuse", action="store_true",
                   help="teacher (no codec) served with decode-only last-step K/V reuse (Ouro Sec. 5.4.2 / "
                        "Table 14 baseline): prompt keeps the full per-loop cache, generated tokens store only "
                        "the final loop's K/V. Use with --no-swap.")
    p.add_argument("--hybrid-reuse", action="store_true",
                   help="with --ckpt: LLA latents for the prompt (codec prefill) + decode-only last-loop reuse for "
                        "generated tokens (no codec on generated tokens, no drift).")
    p.add_argument("--reuse-average", action="store_true",
                   help="with --last-loop-reuse: store the mean over loops instead of the final loop (Ouro's averaged reuse)")
    p.add_argument("--reuse-loop", type=int, default=-1,
                   help="with --last-loop-reuse: which loop's K/V generated tokens keep (-1 = final loop; 0 = "
                        "first loop, Ouro's collapse case)")
    p.add_argument("--latent-decoder", action="store_true",
                   help="full-RoPE generative eval through RMLALatentDecoder (latent store) instead of the cached decoder")
    p.add_argument("--window", type=int, default=0,
                   help="with the latent decoder: keep exact K/V of the most recent W tokens (hybrid store)")
    p.add_argument("--faithful-gen", action="store_true",
                   help="generate via the faithful (training-style) RMLASwap re-forward "
                        "instead of the streaming cached decoder. Provably correct for ANY "
                        "codec (required for the STEP-7 head/joint baselines, which the "
                        "streaming decode_step degenerates), but O(n^2*T) slow — small scale "
                        "/ oracle use. Ignores --gen-batch's speed benefit.")
    p.add_argument("--evict-window", type=int, default=0,
                   help="token_evict: keep only the most-recent N tokens (+ --evict-sink) during "
                        "generation (StreamingLLM/H2O). 0 = off. Composes with the codec swap, so "
                        "--ckpt/--init + --evict-window measures rMLA × eviction quality.")
    p.add_argument("--evict-sink", type=int, default=4,
                   help="token_evict: keep this many initial attention-sink tokens (default 4).")
    p.add_argument("--gen-kwargs", default=None,
                   help="lm-eval generation overrides, e.g. 'max_gen_toks=2048' "
                        "(required for the calibrated MATH-500 recipe).")
    p.add_argument("--apply-chat-template", action="store_true")
    p.add_argument("--confirm-unsafe-code", action="store_true",
                   help="allow code-execution tasks (humaneval/mbpp); also set HF_ALLOW_CODE_EVAL=1.")
    p.add_argument("--max-new-tokens", type=int, default=768,
                   help="evalplus code path: greedy generation cap per problem (768 "
                        "matches teacher_paper_match).")
    p.add_argument("--no-score", action="store_true",
                   help="evalplus code path: generate + sanitize only, skip scoring "
                        "(evalplus needs the full problem set to score).")
    p.add_argument("--mem-frac", type=float, default=0.9)
    p.add_argument("--k-pat", default=r"(k_proj|key_proj|Wk|w_k)$")
    p.add_argument("--v-pat", default=r"(v_proj|value_proj|Wv|w_v)$")
    p.add_argument("--output", required=True)
    p.add_argument("--s3", default=None)
    p.add_argument("--dump-samples", default=None,
                   help="write per-doc generations (resps/filtered_resps/target/metric) "
                        "to this jsonl for debugging the extraction filter.")
    p.add_argument("--cache", default=None,
                   help="local sqlite prefix for lm-eval's request cache (use_cache). Every "
                        "greedy generate_until/loglikelihood response is persisted as it "
                        "completes, so a killed/OOM/spot-reclaimed run RESUMES instead of "
                        "recomputing. The db lands at '<cache>_rank0.db'.")
    p.add_argument("--cache-s3", default=None,
                   help="S3 URI for the request cache db. On start it is restored from here "
                        "(resume across spot termination, since NVMe is ephemeral); during the "
                        "run a consistent snapshot is pushed every --cache-sync-secs. Requires --cache.")
    p.add_argument("--cache-sync-secs", type=int, default=120,
                   help="interval between cache->S3 backups (default 120s).")
    return p.parse_args()


def _backup_sqlite(db: str, snap: str):
    """Consistent online-backup snapshot of a live SqliteDict db (safe during writes)."""
    import sqlite3
    src = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=60)
    dst = sqlite3.connect(snap)
    try:
        with dst:
            src.backup(dst)
    finally:
        src.close()
        dst.close()


def _start_cache_syncer(db: str, s3: str, interval: int):
    """Daemon thread: every `interval`s snapshot `db` and aws-s3-cp it to `s3`.
    Returns the stop Event (set it, then call _sync_cache_once for a final push)."""
    import threading
    stop = threading.Event()
    snap = db + ".snap"

    def loop():
        while not stop.wait(interval):
            _sync_cache_once(db, snap, s3)

    threading.Thread(target=loop, daemon=True).start()
    return stop


def _sync_cache_once(db: str, snap: str, s3: str):
    try:
        if not Path(db).exists():
            return
        _backup_sqlite(db, snap)
        subprocess.run(["aws", "s3", "cp", snap, s3], check=True, capture_output=True)
        print(f"[rmla-eval] cache -> {s3}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[rmla-eval] cache sync failed (will retry): {e}", flush=True)


def build_rmla_lm(args, generative=False):
    from lm_eval.models.huggingface import HFLM
    from src.distillation.teacher import OuroTeacher
    from src.distillation.ouro_generate_patch import apply_ouro_generation_patch
    from src.rmla.swap import RMLASwap, load_codecs_from_ckpt, load_codecs_from_init
    from src.rmla.cached_decode import RMLACachedDecoder

    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, dev.index or 0)

    print(f"[rmla-eval] loading teacher {args.model} (T={args.total_ut_steps}) ...", flush=True)
    teacher = OuroTeacher(args.model, torch_dtype=torch.bfloat16, device_map=None)
    teacher.model.to(dev).eval()
    T = teacher.shape.num_recurrent_steps
    assert T == args.total_ut_steps, f"teacher T={T} != --total-ut-steps {args.total_ut_steps}"

    swap = dec = None
    meta = {"mode": "teacher (no swap)"}
    if args.llad_ckpt and not args.no_swap:
        from src.rmla.decoupled_lla import LLADLatentDecoder, LLADSwap, load_llad_ckpt
        llad_codecs, meta = load_llad_ckpt(args.llad_ckpt, dev)
        llad_cfg = llad_codecs[0].cfg
        _dt_env = _os.environ.get("LLAD_DIAG_TRUE")   # diagnostic override of the ckpt's served/oracle semantics
        swap = LLADSwap(teacher, llad_codecs, llad_cfg, diag_true=None if _dt_env is None else bool(int(_dt_env)))
        if _dt_env is not None:
            print(f"[rmla-eval] LLAD_DIAG_TRUE override -> swap.diag_true={swap.diag_true}", flush=True)
        if generative:   # left-pad aware (per-row positions + validity masks) -> batched generation OK
            if args.faithful_gen:
                # oracle: re-forward the whole sequence through the teacher-forced LLA-D swap every step (same
                # protocol as the paper's full-RoPE MATH-500 numbers; O(n^2), batch 1)
                from src.rmla.cached_decode import FaithfulRMLAGenerator
                dec = FaithfulRMLAGenerator(swap)
                print("[rmla-eval] LLA-D FAITHFUL generation (LLADSwap re-forward; slow, oracle)", flush=True)
            else:
                dec = LLADLatentDecoder(teacher, llad_codecs, llad_cfg, decode_passes=args.llad_decode_passes)
        red = meta["summary"]["reduction_vs_teacher"]
        print(f"[rmla-eval] LLA-D codec from {args.llad_ckpt}: step={meta.get('step')} kl={meta.get('kl')} "
              f"d_c/d_r/d_v={llad_cfg.d_c}/{llad_cfg.d_r}/{llad_cfg.d_v} reduction={red:.2f}x "
              f"decode_passes={args.llad_decode_passes}", flush=True)
    elif not args.no_swap:
        if args.init:
            # inference-only codec (e.g. kv_quant): no trained ckpt, load straight from
            # the init dir. Normalise meta to the ckpt-loader shape so the rest is shared.
            codecs, summary = load_codecs_from_init(args.init, dev)
            meta = {"summary": summary, "step": None, "kl": None,
                    "init": args.init, "ckpt": None}
            src = args.init
        elif args.ckpt:
            codecs, meta = load_codecs_from_ckpt(args.ckpt, dev)
            src = args.ckpt
        else:
            _sys.exit("[rmla-eval] need --ckpt or --init (or pass --no-swap for the teacher baseline)")
        from src.rmla.swap import load_lora_from_ckpt
        load_lora_from_ckpt(teacher.layer_modules, args.ckpt)
        swap = RMLASwap(teacher, codecs, k_pat=args.k_pat, v_pat=args.v_pat)
        if generative:
            if args.faithful_gen:
                from src.rmla.cached_decode import FaithfulRMLAGenerator
                dec = FaithfulRMLAGenerator(swap)
                if args.evict_window:
                    print(f"[rmla-eval] token eviction ON: sink={args.evict_sink} "
                          f"window={args.evict_window} (budget={args.evict_sink+args.evict_window})",
                          flush=True)
                print("[rmla-eval] FAITHFUL generation mode (RMLASwap re-forward; slow, exact)", flush=True)
            elif args.hybrid_reuse:
                from src.rmla.reuse_decode import HybridReuseDecoder
                dec = HybridReuseDecoder(teacher, codecs, reuse_loop=args.reuse_loop, k_pat=args.k_pat, v_pat=args.v_pat)
                print("[rmla-eval] HYBRID: LLA prompt latents + decode-only last-loop reuse for generated tokens", flush=True)
            elif args.latent_decoder or args.window:
                # the SERVED decoder proper: persistent state = latent store (+ optional exact recent window)
                from src.rmla.latent_decode import RMLALatentDecoder
                dec = RMLALatentDecoder(teacher, codecs, prefill_passes=2, decode_passes=2, window=args.window,
                                        k_pat=args.k_pat, v_pat=args.v_pat)
                print(f"[rmla-eval] LATENT-STORE decoder (window={args.window})", flush=True)
            else:
                dec = RMLACachedDecoder(teacher, codecs, k_pat=args.k_pat, v_pat=args.v_pat)
        red = meta["summary"]["reduction_vs_teacher"]
        kl_s = f"{meta['kl']:.4f}" if isinstance(meta.get("kl"), (int, float)) else "n/a"
        print(f"[rmla-eval] codec from {src}: step={meta.get('step')} "
              f"train_kl={kl_s} reduction={red:.2f}x", flush=True)
    elif generative and args.last_loop_reuse:
        from src.rmla.reuse_decode import LastLoopReuseDecoder
        dec = LastLoopReuseDecoder(teacher, reuse_loop=args.reuse_loop, average=args.reuse_average)
        meta = {"mode": "teacher + decode-only last-loop reuse"}
        print("[rmla-eval] TEACHER with decode-only last-step K/V reuse (Ouro Table 14 baseline)", flush=True)
    elif generative:
        apply_ouro_generation_patch(teacher.model)   # teacher baseline generation needs the cache patch

    # token-eviction policy (StreamingLLM/H2O), composed with whatever codec is loaded. Only the
    # faithful generator honors it; warn loudly if requested with the streaming/teacher path.
    evictor = None
    if args.evict_window:
        from src.rmla.token_evict import StreamingKVEvictor
        evictor = StreamingKVEvictor(sink=args.evict_sink, window=args.evict_window)
        if dec is None or not args.faithful_gen:
            print("[rmla-eval] WARN: --evict-window only wired for --faithful-gen; ignored here.",
                  flush=True)
            evictor = None

    # ── KV-cache geometry (exact, architectural memory claim) ──────────────────
    # Teacher caches T*2*H*head_dim scalars/token/layer; the rMLA codec caches only
    # the shared latent (r_k+r_v)*H. This is the memory SAVING the codec realizes in
    # a latent-cache kernel — it is a property of the geometry, independent of the
    # current research-faithful decoder (which stores the reconstructed full KV for
    # simplicity, so it does NOT itself shrink the live cache). Reported in scalars
    # and bytes@bf16 (2 B), per token (summed over all layers).
    sh = teacher.shape
    Tg = sh.num_recurrent_steps
    Dg = sh.num_layers
    Hg = sh.num_key_value_heads or sh.num_attention_heads
    cfg0 = teacher.model.config
    head_dim = getattr(cfg0, "head_dim", None) or (cfg0.hidden_size // cfg0.num_attention_heads)
    teacher_scalars = Dg * Tg * 2 * Hg * head_dim
    if swap is not None:
        # Codec-agnostic: derive the latent footprint from the recorded
        # reduction_vs_teacher (written by rmla_init.py for the rMLA codec AND the
        # STEP-7 head/joint baselines), so this perf block works for any codec
        # architecture rather than assuming the rMLA cfg's (r_k+r_v)*H geometry.
        red = meta["summary"]["reduction_vs_teacher"]
        latent_scalars = teacher_scalars / red
    else:
        latent_scalars = None
    DT = 2  # bf16
    kv_geom = {
        "T": Tg, "D": Dg, "H": Hg, "head_dim": head_dim, "dtype_bytes": DT,
        "teacher_kv_scalars_per_token": teacher_scalars,
        "teacher_kv_bytes_per_token": teacher_scalars * DT,
        "rmla_latent_scalars_per_token": latent_scalars,
        "rmla_latent_bytes_per_token": (latent_scalars * DT) if latent_scalars else None,
        "kv_reduction_vs_teacher": (teacher_scalars / latent_scalars) if latent_scalars else 1.0,
    }

    # ── latency accumulators (per generation request) ──────────────────────────
    perf = {"gen_requests": 0, "gen_new_tokens": 0, "gen_seconds": 0.0}

    # generation: the streaming decoder is now left-pad aware (per-row position_ids +
    # running mask), so lm-eval can batch generate_until requests at --gen-batch.
    # loglikelihood keeps the requested/auto batch.
    bs = max(1, args.gen_batch) if generative else \
        (args.batch_size if args.batch_size == "auto" else int(args.batch_size))

    class RMLALM(HFLM):
        def _model_call(self, inps, attn_mask=None, labels=None):
            if swap is None:
                return super()._model_call(inps, attn_mask, labels)
            assert attn_mask is None and labels is None, \
                "rMLA swap supports causal-LM loglikelihood only (no seq2seq attn_mask)"
            return swap.logits(inps.to(dev))

        def _model_generate(self, context, max_length, stop, **gen_kwargs):
            ctx_len = context.shape[1]
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            if dec is None:   # teacher baseline -> stock generate (cache-patched)
                res = super()._model_generate(context, max_length, stop, **gen_kwargs)
            else:
                ctx = context.to(dev)
                # HFLM left-pads the batch to a common length; mark real tokens so the
                # decoder gets per-row RoPE positions and never attends to the pad.
                pad_id = self.tokenizer.pad_token_id
                attn = (ctx != pad_id).long() if pad_id is not None else torch.ones_like(ctx)
                max_new = max(1, int(max_length) - ctx.shape[1])
                do_sample = bool(gen_kwargs.get("do_sample", False)) and \
                    float(gen_kwargs.get("temperature", 0.0) or 0.0) > 0
                gen = dec.generate(ctx, attention_mask=attn, max_new_tokens=max_new,
                                   do_sample=do_sample,
                                   temperature=float(gen_kwargs.get("temperature", 1.0) or 1.0),
                                   top_p=float(gen_kwargs.get("top_p", 1.0) or 1.0),
                                   eos_token_id=self.tokenizer.eos_token_id,
                                   tokenizer=self.tokenizer, stop_strings=stop, evictor=evictor)
                res = torch.cat([ctx, gen], dim=1)   # lm-eval strips context + truncates on `stop`
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            perf["gen_requests"] += int(res.shape[0])
            perf["gen_new_tokens"] += int(res.shape[0]) * max(0, int(res.shape[1]) - ctx_len)
            perf["gen_seconds"] += time.perf_counter() - t0
            return res

    lm = RMLALM(pretrained=teacher.model, tokenizer=teacher.tokenizer,
                batch_size=bs, device=args.device)
    return lm, meta, bs, perf, kv_geom, dec, teacher


def _truncate_at_stops(text: str) -> str:
    cut = len(text)
    for s in STOP_SEQS:
        i = text.find(s)
        if i != -1:
            cut = min(cut, i)
    return text[:cut]


def run_evalplus_code(args, dataset, dec, teacher, meta, kv_geom, dev):
    """Generate + sanitize + evalplus-score HumanEval/MBPP for the rMLA codec (or the
    bare teacher with --no-swap), driving the SAME instruct/greedy/768-tok protocol as
    scripts/eval_teacher_code.py so the codec's pass@1 is comparable to teacher_paper_match.
    Writes the evalplus summary to args.output and the raw/sanitized jsonl alongside it."""
    from evalplus.data import get_human_eval_plus, get_mbpp_plus, write_jsonl
    from evalplus.sanitize import sanitize
    from evalplus.provider.utility import make_raw_chat_prompt

    tok = teacher.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    problems = get_human_eval_plus() if dataset == "humaneval" else get_mbpp_plus()
    items = sorted(problems.items(), key=lambda kv: kv[0])
    if args.limit is not None:
        items = items[: args.limit]
    mode = meta.get("mode", "rmla-swap")
    bsz = max(1, args.gen_batch)
    print(f"[rmla-eval] evalplus {dataset}: {len(items)} problems "
          f"(instruct/greedy, max_new_tokens={args.max_new_tokens}, mode={mode}, "
          f"gen-batch={bsz} streaming-decoder) ...", flush=True)

    perf = {"gen_requests": 0, "gen_new_tokens": 0, "gen_seconds": 0.0}
    raw_records, san_records = [], []
    prev_side = tok.padding_side
    tok.padding_side = "left"                      # left-pad => decode stays position-aligned
    eos = tok.eos_token_id
    for bstart in range(0, len(items), bsz):
        batch = items[bstart:bstart + bsz]
        prompts = [make_raw_chat_prompt(prob["prompt"], INSTRUCTION_PREFIX, RESPONSE_PREFIX, tok)
                   for _, prob in batch]
        enc = tok(prompts, return_tensors="pt", padding=True,
                  add_special_tokens=False).to(dev)
        ctx, attn = enc["input_ids"], enc["attention_mask"]
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        if dec is not None:                       # rMLA streaming latent-KV decoder
            gen = dec.generate(ctx, attention_mask=attn, max_new_tokens=args.max_new_tokens,
                               do_sample=False, eos_token_id=eos, tokenizer=tok,
                               stop_strings=STOP_SEQS)
        else:                                     # bare teacher baseline (--no-swap)
            out = teacher.model.generate(input_ids=ctx, attention_mask=attn,
                                         max_new_tokens=args.max_new_tokens,
                                         do_sample=False, num_beams=1,
                                         pad_token_id=tok.pad_token_id)
            gen = out[:, ctx.shape[1]:]
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        perf["gen_requests"] += len(batch)
        perf["gen_new_tokens"] += int(gen.shape[0]) * int(gen.shape[1])
        perf["gen_seconds"] += time.perf_counter() - t0
        for j, (task_id, prob) in enumerate(batch):
            row = gen[j].tolist()
            if eos is not None and eos in row:    # trim at EOS => identical to single-stream
                row = row[: row.index(eos)]
            text = tok.decode(row, skip_special_tokens=False)
            solution = _truncate_at_stops(text)
            raw_records.append({"task_id": task_id, "solution": solution})
            san_records.append({"task_id": task_id,
                                "solution": sanitize(solution, prob.get("entry_point"))})
        print(f"[rmla-eval]   {min(bstart + bsz, len(items))}/{len(items)}", flush=True)
    tok.padding_side = prev_side

    raw_records.sort(key=lambda r: r["task_id"])
    san_records.sort(key=lambda r: r["task_id"])
    out_dir = Path(args.output).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / f"{dataset}.evalplus.raw.jsonl"
    san_path = out_dir / f"{dataset}.evalplus.jsonl"
    write_jsonl(str(raw_path), raw_records)
    write_jsonl(str(san_path), san_records)

    base_p1 = plus_p1 = None
    if args.no_score or args.limit is not None:
        print("[rmla-eval] skipping scoring (--no-score/--limit; evalplus needs the "
              "full set).", flush=True)
    else:
        print(f"[rmla-eval] scoring {san_path} with evalplus.evaluate ...", flush=True)
        proc = subprocess.run(
            [_sys.executable, "-m", "evalplus.evaluate",
             "--dataset", dataset, "--samples", str(san_path)],
            capture_output=True, text=True,
            cwd=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
        )
        print(proc.stdout, flush=True)
        if proc.returncode != 0:
            print(f"[rmla-eval] evalplus.evaluate exited {proc.returncode}\n{proc.stderr}",
                  flush=True)
        import re as _re
        p1s = [float(m) for m in _re.findall(r"pass@1:\s*([0-9.]+)", proc.stdout)]
        if len(p1s) >= 1:
            base_p1 = p1s[0]
        if len(p1s) >= 2:
            plus_p1 = p1s[1]

    secs, reqs, ntok = perf["gen_seconds"], perf["gen_requests"], perf["gen_new_tokens"]
    peak = (torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else None)
    summary = {
        "dataset": dataset,
        "model": args.model,
        "ckpt": (args.ckpt or args.init) if not args.no_swap else None,
        "mode": ("teacher+last-loop-reuse" if args.last_loop_reuse else "teacher") if args.no_swap else ("rmla-swap+last-loop-reuse" if args.hybrid_reuse else "rmla-swap"),
        "scorer": "evalplus",
        "reduction_vs_teacher": (None if args.no_swap
                                 else meta["summary"]["reduction_vs_teacher"]),
        "codec_train_kl": None if args.no_swap else meta.get("kl"),
        "max_new_tokens": args.max_new_tokens,
        "n_problems": len(items),
        f"{dataset}_base_pass@1": base_p1,
        f"{dataset}_plus_pass@1": plus_p1,
        "perf": {
            "gen_requests": reqs,
            "gen_new_tokens": ntok,
            "gen_seconds_total": round(secs, 3),
            "sec_per_request": round(secs / reqs, 3) if reqs else None,
            "tokens_per_second": round(ntok / secs, 3) if secs > 0 else None,
            "peak_gpu_gib": round(peak / 2**30, 3) if peak else None,
            "kv_cache_geometry": kv_geom,
        },
    }
    Path(args.output).write_text(json.dumps(summary, indent=2, default=str))
    print(f"[rmla-eval] {summary['mode']} {dataset}: base={base_p1} plus={plus_p1} "
          f"-> wrote {args.output}", flush=True)
    if args.s3:
        prefix = args.s3.rsplit("/", 1)[0]
        for f in (args.output, str(raw_path), str(san_path)):
            try:
                dest = args.s3 if f == args.output else f"{prefix}/{Path(f).name}"
                subprocess.run(["aws", "s3", "cp", f, dest], check=True, capture_output=True)
                print(f"[rmla-eval] uploaded -> {dest}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[rmla-eval] s3 upload failed for {Path(f).name}: {e}", flush=True)


def main():
    args = parse_args()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    generative = bool(set(tasks) & _GENERATIVE)

    # Code tasks (humaneval/mbpp) go through the evalplus protocol, not lm-eval.
    code_tasks = [t for t in tasks if t in _CODE_TASKS]
    if code_tasks:
        if len(tasks) != 1:
            _sys.exit(f"[rmla-eval] run code tasks one at a time (got {tasks}); "
                      "evalplus scores a single dataset per invocation.")
        dev = torch.device(args.device)
        _, meta, _, _, kv_geom, dec, teacher = build_rmla_lm(args, generative=True)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        run_evalplus_code(args, code_tasks[0], dec, teacher, meta, kv_geom, dev)
        return

    from lm_eval import simple_evaluate

    # ── resumable request cache (use_cache) ────────────────────────────────────
    # CachingLM persists each greedy generate_until/loglikelihood response to sqlite
    # as it completes (autocommit), so a killed run RESUMES rather than recomputing.
    # The db is on ephemeral NVMe; --cache-s3 restores it on start and snapshots it
    # to S3 every --cache-sync-secs, so even a spot reclaim only loses the in-flight
    # request. (do_sample=False tasks only — lm-eval refuses to cache sampled gens.)
    cache_prefix = None
    cache_stop = None
    cache_db = cache_snap = None
    if args.cache:
        cache_prefix = args.cache
        cache_db = f"{cache_prefix}_rank0.db"
        cache_snap = cache_db + ".snap"
        Path(cache_db).parent.mkdir(parents=True, exist_ok=True)
        if args.cache_s3:
            r = subprocess.run(["aws", "s3", "cp", args.cache_s3, cache_db],
                               capture_output=True, text=True)
            if r.returncode == 0:
                print(f"[rmla-eval] restored request cache <- {args.cache_s3}", flush=True)
            else:
                print(f"[rmla-eval] no prior cache at {args.cache_s3}; fresh start", flush=True)
            cache_stop = _start_cache_syncer(cache_db, args.cache_s3, args.cache_sync_secs)

    lm, meta, bs, perf, kv_geom, dec, teacher = build_rmla_lm(args, generative=generative)
    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    nfs = None if args.num_fewshot < 0 else args.num_fewshot
    eval_kwargs = {}
    if args.gen_kwargs:
        eval_kwargs["gen_kwargs"] = args.gen_kwargs
    if args.confirm_unsafe_code:
        eval_kwargs["confirm_run_unsafe_code"] = True
    print(f"[rmla-eval] tasks={tasks} num_fewshot={nfs} limit={args.limit} "
          f"device={args.device} mode={meta.get('mode', 'rmla-swap')} "
          f"generative={generative} gen_kwargs={args.gen_kwargs}", flush=True)
    out = simple_evaluate(model=lm, tasks=tasks, num_fewshot=nfs,
                          limit=args.limit, batch_size=bs,
                          use_cache=cache_prefix,
                          log_samples=bool(args.dump_samples),
                          apply_chat_template=args.apply_chat_template, **eval_kwargs)

    # flush the final cache state to S3 (covers the last requests since the periodic snapshot)
    if cache_stop is not None:
        cache_stop.set()
        _sync_cache_once(cache_db, cache_snap, args.cache_s3)

    if args.dump_samples:
        sp = Path(args.dump_samples)
        sp.parent.mkdir(parents=True, exist_ok=True)
        n = 0
        with sp.open("w") as fh:
            for task, rows in (out.get("samples") or {}).items():
                for r in rows:
                    fh.write(json.dumps({
                        "task": task,
                        "doc_id": r.get("doc_id"),
                        "target": r.get("target"),
                        "resps": r.get("resps"),
                        "filtered_resps": r.get("filtered_resps"),
                        "exact_match": r.get("exact_match"),
                    }, default=str) + "\n")
                    n += 1
        print(f"[rmla-eval] dumped {n} samples -> {sp}", flush=True)

    rec = {
        "model": args.model,
        "ckpt": (args.ckpt or args.init) if not args.no_swap else None,
        "mode": ("teacher+last-loop-reuse" if args.last_loop_reuse else "teacher") if args.no_swap else ("rmla-swap+last-loop-reuse" if args.hybrid_reuse else "rmla-swap"),
        "reduction_vs_teacher": (None if args.no_swap
                                 else meta["summary"]["reduction_vs_teacher"]),
        "codec_train_kl": None if args.no_swap else meta.get("kl"),
        "num_fewshot": args.num_fewshot,
        "limit": args.limit,
        "results": out.get("results", {}),
        "n-samples": out.get("n-samples", {}),
    }
    # ── perf block: latency + memory (only meaningful for generative tasks) ────
    if generative and perf["gen_requests"]:
        reqs, ntok, secs = perf["gen_requests"], perf["gen_new_tokens"], perf["gen_seconds"]
        peak = (torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else None)
        rec["perf"] = {
            "gen_requests": reqs,
            "gen_new_tokens": ntok,
            "gen_seconds_total": round(secs, 3),
            "sec_per_request": round(secs / reqs, 3),
            "tokens_per_second": round(ntok / secs, 3) if secs > 0 else None,
            "ms_per_token": round(1000 * secs / ntok, 2) if ntok else None,
            "peak_gpu_bytes": peak,
            "peak_gpu_gib": round(peak / 2**30, 3) if peak else None,
            "kv_cache_geometry": kv_geom,
            "note": ("latency is the research-faithful 2-pass decoder (not an optimized "
                     "latent-cache kernel); the memory claim is kv_cache_geometry "
                     "(architectural), which this decoder does not itself realize."),
        }
        p = rec["perf"]
        print(f"[rmla-eval] perf: {p['sec_per_request']}s/req  {p['tokens_per_second']} tok/s  "
              f"peak={p['peak_gpu_gib']}GiB  KV-reduction={kv_geom['kv_reduction_vs_teacher']:.2f}x "
              f"({kv_geom['teacher_kv_bytes_per_token']}->{kv_geom['rmla_latent_bytes_per_token']} B/tok)",
              flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(rec, indent=2, default=str))
    for t, m in rec["results"].items():
        prim = {k: round(v, 4) for k, v in m.items()
                if isinstance(v, float) and "stderr" not in k}
        print(f"[rmla-eval] {rec['mode']} {t}: {prim}", flush=True)
    print(f"[rmla-eval] wrote {args.output}", flush=True)
    if args.s3:
        try:
            subprocess.run(["aws", "s3", "cp", args.output, args.s3], check=True,
                           capture_output=True)
            print(f"[rmla-eval] uploaded -> {args.s3}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[rmla-eval] s3 upload failed: {e}", flush=True)


if __name__ == "__main__":
    main()

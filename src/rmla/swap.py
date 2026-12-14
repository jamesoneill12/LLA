"""rMLA forward-swap (branch jon/rmla).

Run the frozen Ouro looped teacher with its per-loop K/V **reconstructed through a
trained cross-loop latent codec**, and return the resulting logits. This is the
exact two-pass operation the STEP-3 fine-tune trains through
(`scripts/train_rmla.py::evaluate`) and the STEP-2 verifier measures
(`scripts/rmla_verify_swap.py`), factored out so the STEP-4 quality eval reproduces
the *identical* swap semantics.

Two passes per batch (teacher frozen, no grad):
  1. capture — forward once, hooks record every (loop t, layer d) pre-RoPE K_t/V_t.
  2. reconstruct — per layer, encode the stacked-loop K/V into the latent and decode
     every loop back (codec.reconstruct) → K̂_t/V̂_t.
  3. swap — forward again, a replacement hook on each k_proj/v_proj returns K̂_t/V̂_t.
The returned logits are what the model produces when every cached key/value is the
codec's reconstruction — i.e. the deployment rMLA behaviour. Faithful for
teacher-forced / loglikelihood scoring (every position's cache is reconstructed;
right-padding is never attended under causal masking). Autoregressive *generation*
needs the streaming latent cache instead — that is a separate decoder.

Numerics: captures are kept in fp32 (the codec runs in fp32, matching training); the
forced K̂/V̂ are cast back to the model dtype (bf16) at the hook, exactly as training
does. Keep-mask handling mirrors `reconstruct_with_grad`: only real-token rows are
reconstructed, pad rows keep their captured value (and are masked / discarded
downstream).
"""

from __future__ import annotations

import json
import os
import re

import torch
import torch.nn as nn

from src.rmla.latent_kv import CrossLoopLatentKV, LatentKVConfig
from src.rmla.lora import find_loras, load_lora_state, set_lora


# ── codec loading ────────────────────────────────────────────────────────────
def _cfg_from_summary(summary: dict) -> LatentKVConfig:
    g, c = summary["geometry"], summary["config"]
    return LatentKVConfig(
        T=g["T"], H=g["H"], head_dim=g["head_dim"],
        r_k=c["r_k"], r_v=c["r_v"],
        decoder=c.get("decoder", "linear"),
        decoder_hidden=c.get("decoder_hidden", 0),
        endpoint=bool(c.get("endpoint", False)),
    )


def _fresh_codec(summary: dict, d: int = 0) -> nn.Module:
    """Build one untrained codec module (for physical layer `d`) of the architecture this run
    was trained with.

    `rmla` (default / loop-axis) -> CrossLoopLatentKV. The iso-cache baselines `mla_head` /
    `rmla_x_mla_head` / `kv_quant` / `cla` (recorded in init_summary `config.codec`) are drop-in
    modules with the IDENTICAL swap interface (`reconstruct`, nn.Module), so the rest of
    swap/eval is unchanged. CLA needs `d`: its codec differs per layer (block leaders store KV
    and are paramless; followers carry the learned leader→layer maps)."""
    c = summary["config"]
    codec = c.get("codec", "rmla")
    if codec == "rmla":
        return CrossLoopLatentKV(_cfg_from_summary(summary))
    from src.rmla.baselines import BaselineConfig, build_codec, cla_leader_of
    g = summary["geometry"]
    grp = c.get("cla_group", 0)
    return build_codec(BaselineConfig(
        codec=codec, T=g["T"], H=g["H"], head_dim=g["head_dim"],
        d_c=c.get("d_c", 0), d_joint=c.get("d_joint", 0), bits=c.get("bits", 0),
        cla_group=grp, cla_is_leader=(codec == "cla" and d == cla_leader_of(d, grp))))


def _codec_src_layer(codec: nn.Module, d: int) -> int:
    """Which captured layer's K/V to feed `codec`. Identity (d) for everything except a CLA
    FOLLOWER, which reconstructs from its block leader (d // group * group)."""
    from src.rmla.baselines import CrossLayerCLA, cla_leader_of
    if isinstance(codec, CrossLayerCLA) and not codec.is_leader:
        return cla_leader_of(d, codec.cfg.cla_group)
    return d


def load_codecs_from_init(init_dir: str, dev) -> tuple[list[nn.Module], dict]:
    """SVD-init codecs (per-layer `layer_DD.pt`); same loader as rmla_verify_swap."""
    summary = json.load(open(os.path.join(init_dir, "init_summary.json")))
    codecs = []
    for d in range(summary["geometry"]["D"]):
        m = _fresh_codec(summary, d)
        m.load_state_dict(torch.load(os.path.join(init_dir, f"layer_{d:02d}.pt"),
                                     map_location="cpu"))
        codecs.append(m.to(dev).float().eval())
    return codecs, summary


def load_codecs_from_ckpt(ckpt_path: str, dev) -> tuple[list[nn.Module], dict]:
    """Trained codecs from a `train_rmla.py` checkpoint (`conv_*/ckpt.pt`).

    Geometry/rank/architecture come from the init dir the run was trained from
    (recorded in the ckpt config); the trained `codecs` state dicts are loaded over
    the fresh modules. Handles the rMLA codec and the STEP-7 head/joint baselines.
    """
    ck = torch.load(ckpt_path, map_location="cpu")
    init_dir = ck["config"]["init"]
    summary = json.load(open(os.path.join(init_dir, "init_summary.json")))
    codecs = []
    for d, csd in enumerate(ck["codecs"]):
        m = _fresh_codec(summary, d)
        m.load_state_dict(csd)
        codecs.append(m.to(dev).float().eval())
    meta = {"summary": summary, "step": ck.get("step"), "kl": ck.get("kl"),
            "init": init_dir, "ckpt": ckpt_path}
    return codecs, meta


# ── capture recorder (GPU-resident) ────────────────────────────────────────────
def _find_one(layer, pat: str):
    matches = [(n, m) for n, m in layer.named_modules() if re.search(pat, n)]
    if not matches:
        raise RuntimeError(f"no submodule matching /{pat}/ in layer")
    matches.sort(key=lambda nm: len(nm[0]))   # shortest name = the projection itself
    return matches[0][1]


class _Recorder:
    """Capture every k_proj/v_proj output (one fire per layer per loop), fp32, on the
    output's own device. Reshapes to a (T, D) grid exactly like rmla_kv_probe."""

    def __init__(self, layers, k_pat, v_pat):
        self.k_buf, self.v_buf, self.handles = [], [], []
        for layer in layers:
            km, vm = _find_one(layer, k_pat), _find_one(layer, v_pat)
            self.handles.append(km.register_forward_hook(self._mk(self.k_buf)))
            self.handles.append(vm.register_forward_hook(self._mk(self.v_buf)))

    @staticmethod
    def _mk(buf):
        def hook(module, args, output):
            t = output if isinstance(output, torch.Tensor) else output[0]
            buf.append(t.detach().float())
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    @staticmethod
    def grid(buf, T, D):
        if len(buf) != T * D:
            raise RuntimeError(f"expected T*D={T*D} k/v fires, got {len(buf)} "
                               f"(early-exit not disabled? wrong T/D?)")
        return [[buf[t * D + d] for d in range(D)] for t in range(T)]


# ── the swap ────────────────────────────────────────────────────────────────
class RMLASwap:
    """Frozen Ouro teacher whose per-loop K/V are reconstructed through `codecs`."""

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

    @torch.no_grad()
    def logits(self, input_ids, attention_mask=None):
        """Return rMLA-reconstructed logits (B, S, V) for the batch."""
        model, T, D, H = self.model, self.T, self.D, self.H
        B, S = input_ids.shape
        dev = input_ids.device
        if attention_mask is None:
            keep = torch.ones(B * S, dtype=torch.bool, device=dev)
        else:
            keep = attention_mask.bool().reshape(-1).to(dev)

        # ── pass 1: capture pre-RoPE K_t/V_t for every (loop, layer) ──
        rec = _Recorder(self.layers, self.k_pat, self.v_pat)
        set_lora(self.layers, False)                 # pass 1 is the frozen TEACHER (oracle K/V)
        try:
            model(input_ids, attention_mask=attention_mask)
        finally:
            rec.remove()
        k_grid = rec.grid(rec.k_buf, T, D)
        v_grid = rec.grid(rec.v_buf, T, D)
        proj = k_grid[0][0].shape[-1]
        hd = proj // H

        # ── reconstruct K̂_t/V̂_t per (t, d) into full (B, S, proj) tensors ──
        khat, vhat = {}, {}
        for d in range(D):
            kc = self.codecs[d]
            # CLA is cross-layer: feed a FOLLOWER codec its block LEADER's K/V (the leader
            # is the only layer in the group that stores KV); leaders/other codecs get own.
            src = _codec_src_layer(kc, d)
            ks = torch.stack([k_grid[t][src].reshape(B * S, H, hd)[keep] for t in range(T)], 0)
            vs = torch.stack([v_grid[t][src].reshape(B * S, H, hd)[keep] for t in range(T)], 0)
            ks = ks.permute(1, 2, 0, 3)   # (N, H, T, hd)
            vs = vs.permute(1, 2, 0, 3)
            krec, vrec = kc.reconstruct(ks, vs)   # (N, H, T, hd)
            for t in range(T):
                kf = k_grid[t][d].reshape(B * S, proj).clone()
                vf = v_grid[t][d].reshape(B * S, proj).clone()
                kf[keep] = krec[:, :, t, :].reshape(-1, proj)
                vf[keep] = vrec[:, :, t, :].reshape(-1, proj)
                khat[(t, d)] = kf.reshape(B, S, proj)
                vhat[(t, d)] = vf.reshape(B, S, proj)

        # ── pass 2: force the reconstructed K̂/V̂ per (loop, layer) ──
        handles, counters = [], {}

        def mk_hook(store, d, axis):
            counters[(axis, d)] = 0

            def hook(module, inp, out):
                t = counters[(axis, d)]
                counters[(axis, d)] = t + 1
                return store[(t, d)].to(out.dtype)
            return hook

        for d in range(D):
            km, vm = _find_one(self.layers[d], self.k_pat), _find_one(self.layers[d], self.v_pat)
            handles.append(km.register_forward_hook(mk_hook(khat, d, "k")))
            handles.append(vm.register_forward_hook(mk_hook(vhat, d, "v")))
        set_lora(self.layers, True)                  # pass 2 is the STUDENT reading latents (LoRA, if any)
        try:
            out = model(input_ids, attention_mask=attention_mask)
        finally:
            set_lora(self.layers, False)
            for h in handles:
                h.remove()
        return out.logits


def load_lora_from_ckpt(layers, ckpt_path: str) -> bool:
    """If `ckpt_path` carries native-training adapters ("lora"), install+load them (inactive by default)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "lora" not in ck:
        return False
    cfg = ck.get("lora_cfg", {})
    load_lora_state(layers, ck["lora"], r=cfg.get("r"), alpha=cfg.get("alpha"), targets=tuple(cfg.get("targets", ("q_proj", "o_proj"))))
    set_lora(layers, False)
    print(f"[lora] loaded {len(find_loras(layers))} adapters (r={cfg.get('r')}, targets={cfg.get('targets')}) from {ckpt_path}", flush=True)
    return True

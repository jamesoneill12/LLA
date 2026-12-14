"""Minimal LoRA for native latent-cache training: low-rank adapters on the attention query/output projections that are
ACTIVE ONLY when the model reads through the latent cache (the swapped/served forward) and inactive for the frozen
teacher forward, so one model instance serves as both teacher and student.

    install_lora(model_layers, r=16, alpha=32, targets=("q_proj", "o_proj"))  -> list of LoRALinear
    set_lora(layers, True/False) ; lora_params(layers) ; lora_state_dict(layers) ; load_lora_state(layers, sd)
"""
from __future__ import annotations

import math
import re

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.r, self.scale = r, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.enabled = False

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        h = self.drop(x).to(torch.float32) @ self.A.t() @ self.B.t()
        return y + (self.scale * h).to(y.dtype)


def _find(layer, pat):
    ms = [(n, m) for n, m in layer.named_modules() if re.search(pat, n) and isinstance(m, nn.Linear)]
    ms.sort(key=lambda nm: len(nm[0]))
    return ms


def install_lora(layers, r=16, alpha=32.0, targets=("q_proj", "o_proj"), dropout=0.0, device=None):
    """Wrap every target Linear of every layer in place. Returns the list of LoRALinear modules."""
    loras = []
    for layer in layers:
        for t in targets:
            for name, mod in _find(layer, rf"(^|\.){t}$"):
                if isinstance(mod, LoRALinear):
                    continue
                parent_name, _, attr = name.rpartition(".")
                parent = layer.get_submodule(parent_name) if parent_name else layer
                wrapped = LoRALinear(mod, r, alpha, dropout)
                if device is not None:
                    wrapped.A.data = wrapped.A.data.to(device); wrapped.B.data = wrapped.B.data.to(device)
                else:
                    dev = mod.weight.device
                    wrapped.A.data = wrapped.A.data.to(dev); wrapped.B.data = wrapped.B.data.to(dev)
                setattr(parent, attr, wrapped)
                loras.append(wrapped)
    return loras


def find_loras(layers):
    return [m for layer in layers for m in layer.modules() if isinstance(m, LoRALinear)]


def set_lora(layers, enabled: bool):
    for m in find_loras(layers):
        m.enabled = bool(enabled)


class lora_active:
    """Context manager: enable the adapters inside, restore outside."""
    def __init__(self, layers, enabled=True):
        self.layers, self.enabled = layers, enabled

    def __enter__(self):
        self.prev = [m.enabled for m in find_loras(self.layers)]
        set_lora(self.layers, self.enabled)

    def __exit__(self, *a):
        for m, p in zip(find_loras(self.layers), self.prev):
            m.enabled = p


def lora_params(layers):
    ps = []
    for m in find_loras(layers):
        ps += [m.A, m.B]
    return ps


def lora_state_dict(layers):
    return {f"{i}.A": m.A.detach().cpu() for i, m in enumerate(find_loras(layers))} | \
           {f"{i}.B": m.B.detach().cpu() for i, m in enumerate(find_loras(layers))}


def load_lora_state(layers, sd, r=None, alpha=None, targets=("q_proj", "o_proj")):
    """Install (if needed) and load adapters saved by lora_state_dict. Returns the modules."""
    loras = find_loras(layers)
    if not loras:
        n = len([k for k in sd if k.endswith(".A")])
        r = r or sd["0.A"].shape[0]
        loras = install_lora(layers, r=r, alpha=alpha or 2.0 * r, targets=targets)
        assert len(loras) == n, f"lora count mismatch {len(loras)} vs {n}"
    for i, m in enumerate(loras):
        m.A.data.copy_(sd[f"{i}.A"].to(m.A.device)); m.B.data.copy_(sd[f"{i}.B"].to(m.B.device))
    return loras

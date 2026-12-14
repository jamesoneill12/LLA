"""Hook-based hidden-state extraction for looped Transformer teachers.

Looped Transformers reuse the same decoder layer modules across `T` recurrent
steps. A forward hook on each layer therefore fires `T` times per forward
pass; this module turns that pattern into a structured `(T x D)` grid of
hidden states.

The same code path works for the ported upstream `LoopLM` (via the
`MockOuroTeacher`) and for HF Ouro remote-code models (via `OuroTeacher`),
so long as the caller can identify the list of decoder-layer modules.

Design choice: hooks rather than `output_hidden_states=True`. HF's standard
`output_hidden_states` returns a flat tuple of `D+1` states for a non-looped
model and behavior is undefined for looped models — we cannot assume it
expands across loop iterations. Hooks on a known layer list give us a
deterministic `T*D` capture order and let us fail loudly when the count
doesn't match.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch import Tensor


class TeacherTraceUnavailable(RuntimeError):
    """Raised when a teacher cannot expose the requested hidden states.

    Per `docs/distillation_plan.md` §5: hint losses are *unavailable*, not
    silently zero. Callers should catch this and either fail the run or
    degrade the trace level deliberately.
    """


@dataclass
class LoopHookRecorder:
    """Collects layer outputs across one forward pass of a looped model.

    Register the recorder against a list of decoder-layer modules; each
    hook fires once per layer per loop step, in execution order. After
    the forward pass call `to_grid(T, D)` to reshape into a `(T x D)`
    list-of-lists where `grid[t][d]` is the output of layer `d+1` at
    recurrent step `t+1` (1-indexed in the paper, 0-indexed here).
    """

    layers: list[nn.Module]
    _handles: list = field(default_factory=list, repr=False)
    _buffer: list[tuple[int, Tensor]] = field(default_factory=list, repr=False)

    def __post_init__(self):
        for idx, layer in enumerate(self.layers):
            self._handles.append(layer.register_forward_hook(self._make_hook(idx)))

    def _make_hook(self, layer_idx: int):
        def hook(module, args, output):
            tensor = output if isinstance(output, Tensor) else output[0]
            self._buffer.append((layer_idx, tensor.detach()))
        return hook

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def to_grid(self, T: int, D: int) -> list[list[Tensor]]:
        """Reshape the flat capture into a (T x D) list-of-lists.

        Raises `TeacherTraceUnavailable` if the capture count is not
        exactly `T*D` or if the within-step layer index does not advance
        in lock-step with the registered layer order.
        """
        if len(self._buffer) != T * D:
            raise TeacherTraceUnavailable(
                f"expected T*D = {T}*{D} = {T * D} hook fires, "
                f"got {len(self._buffer)}. Either T/D were inferred "
                f"wrong from the teacher config, or the model executed "
                f"a different number of layers (early exit? skipped block?)."
            )
        grid: list[list[Tensor | None]] = [[None] * D for _ in range(T)]
        for fire_idx, (layer_idx, tensor) in enumerate(self._buffer):
            step, within = divmod(fire_idx, D)
            if within != layer_idx:
                raise TeacherTraceUnavailable(
                    f"hook fire order mismatch at fire {fire_idx}: "
                    f"expected within-step layer {within}, recorder saw "
                    f"layer_idx={layer_idx}. The registered layer list is "
                    f"not executed strictly in order each loop."
                )
            grid[step][within] = tensor
        return [list(row) for row in grid]  # type: ignore[arg-type]

    def macro_states(self, T: int, D: int) -> list[Tensor]:
        """Return `r_t = z_{t, D}` for t in 1..T (the last-layer state per loop)."""
        grid = self.to_grid(T, D)
        return [grid[t][-1] for t in range(T)]


@contextmanager
def loop_hooks(layers: list[nn.Module]):
    """Context manager: register hooks, yield the recorder, always clean up."""
    rec = LoopHookRecorder(layers=layers)
    try:
        yield rec
    finally:
        rec.remove()


_KNOWN_LAYER_PATHS: list[tuple[str, callable]] = [
    # HF default — used by Llama, Mistral, Qwen, and most decoder-only configs
    ("model.model.layers", lambda m: m.model.layers),
    # If the wrapper is already an inner model
    ("model.layers", lambda m: m.layers),
    # GPT-2 family
    ("model.transformer.h", lambda m: m.transformer.h),
    ("transformer.h", lambda m: m.transformer.h),
    # Direct attribute (matches upstream LoopLM)
    ("layers", lambda m: m.layers),
]


def find_decoder_layers(
    model: nn.Module, *, patterns: list[str] | None = None
) -> list[nn.Module]:
    """Locate the decoder-block ModuleList within a loaded model.

    Tries a handful of common attribute paths first; falls back to regex
    matching against `named_modules()` if the caller supplies patterns.

    Returns the layer modules in execution order. Raises
    `TeacherTraceUnavailable` with the paths attempted if nothing matches.
    """
    attempted: list[str] = []
    for name, getter in _KNOWN_LAYER_PATHS:
        attempted.append(name)
        try:
            mods = getter(model)
        except (AttributeError, TypeError):
            continue
        if isinstance(mods, nn.ModuleList) and len(mods) > 0:
            return list(mods)

    if patterns:
        named = list(model.named_modules())
        for pattern in patterns:
            matches = [(n, m) for (n, m) in named if re.fullmatch(pattern, n)]
            if matches:
                matches.sort(key=lambda nm: nm[0])
                return [m for (_, m) in matches]
            attempted.append(f"regex={pattern!r}")

    raise TeacherTraceUnavailable(
        "could not locate decoder-layer ModuleList in model "
        f"(tried {attempted}). Pass `layer_module_patterns=[...]` "
        "with one or more regex strings matching the layer module names."
    )


def discover_module_shapes(
    model: nn.Module,
    sample_input_ids: Tensor,
    *,
    attention_mask: Tensor | None = None,
    top_level_only: bool = False,
) -> dict:
    """Trace one forward pass and capture per-module output shapes.

    Used by `scripts/trace_teacher.py --trace-dry-run` to print a JSON
    report identifying where the decoder layers, attention modules, and
    LM head live in the loaded model.
    """
    shapes: list[dict] = []
    handles: list = []

    def make_hook(name: str):
        def hook(module, args, output):
            if isinstance(output, Tensor):
                shapes.append(
                    {"name": name, "kind": "tensor",
                     "shape": list(output.shape), "dtype": str(output.dtype)}
                )
            elif isinstance(output, tuple) and len(output) > 0 and isinstance(output[0], Tensor):
                shapes.append(
                    {"name": name, "kind": "tuple[0]",
                     "shape": list(output[0].shape), "dtype": str(output[0].dtype)}
                )
            else:
                shapes.append({"name": name, "kind": type(output).__name__})
        return hook

    for name, module in model.named_modules():
        if not name:
            continue
        if top_level_only and name.count(".") > 1:
            continue
        handles.append(module.register_forward_hook(make_hook(name)))

    try:
        with torch.no_grad():
            if attention_mask is not None:
                model(sample_input_ids, attention_mask=attention_mask)
            else:
                model(sample_input_ids)
    finally:
        for h in handles:
            h.remove()
    return {"modules": shapes}

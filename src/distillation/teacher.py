"""Load and trace pretrained Ouro models for LLA."""

from __future__ import annotations

import dataclasses
from typing import Any, Protocol, runtime_checkable

import torch
import torch.nn as nn
from torch import Tensor

from src.distillation.tracing import (
    LoopHookRecorder,
    TeacherTraceUnavailable,
    find_decoder_layers,
    loop_hooks,
)


# ── Public dataclasses ───────────────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class TeacherShape:
    """Normalized teacher geometry, suitable for student-factory consumption.

    Fields are normalized to upstream/spec names; `hf_field_map` records the
    raw HF config field actually used so audits can verify the mapping.
    """

    hidden_size: int
    num_layers: int                # D in the paper
    num_recurrent_steps: int       # T in the paper
    num_attention_heads: int
    num_key_value_heads: int       # equals num_attention_heads when no GQA
    vocab_size: int
    max_position_embeddings: int
    rope_theta: float
    rms_norm_eps: float
    tie_word_embeddings: bool
    activation: str
    intermediate_size: int
    hf_field_map: dict = dataclasses.field(default_factory=dict)
    is_mock: bool = False
    notes: tuple = ()


@dataclasses.dataclass
class TeacherTrace:
    """Structured output of a teacher forward pass."""

    logits: Tensor
    loss: Tensor | None = None
    macro_hidden_states: list[Tensor] | None = None   # length T
    fine_hidden_states: list[list[Tensor]] | None = None  # T x D
    attentions: list[Tensor] | None = None
    actual_loop_count: int = 0
    trace_level: str = "logits"


# ── Protocol ─────────────────────────────────────────────────────────────────


@runtime_checkable
class TeacherProtocol(Protocol):
    """Surface area that distillation losses + training script consume."""

    @property
    def shape(self) -> TeacherShape: ...

    @property
    def tokenizer(self) -> Any: ...

    def forward_teacher(
        self,
        input_ids: Tensor,
        *,
        attention_mask: Tensor | None = None,
        labels: Tensor | None = None,
        trace_level: str = "macro",
    ) -> TeacherTrace: ...

    def trace_dry_run(self, *, batch_size: int = 1, seq_len: int = 16) -> dict: ...


# ── HF Ouro wrapper ──────────────────────────────────────────────────────────


_HF_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    # normalized name → candidate raw HF field names, first match wins
    "hidden_size": ("hidden_size", "d_model", "n_embd"),
    "num_layers": ("num_hidden_layers", "n_layer", "num_layers"),
    "num_recurrent_steps": ("total_ut_steps", "max_recurrent_steps", "ut_steps", "num_recurrent_steps"),
    "num_attention_heads": ("num_attention_heads", "n_head"),
    "num_key_value_heads": ("num_key_value_heads", "n_kv_head"),
    "vocab_size": ("vocab_size",),
    "max_position_embeddings": ("max_position_embeddings", "max_seq_len", "n_positions"),
    "rope_theta": ("rope_theta", "rope_base"),
    "rms_norm_eps": ("rms_norm_eps", "norm_eps", "layer_norm_eps"),
    "tie_word_embeddings": ("tie_word_embeddings",),
    "activation": ("hidden_act", "activation_function", "activation"),
    "intermediate_size": ("intermediate_size", "ffn_dim", "n_inner"),
}


def _normalize_hf_config(cfg: Any) -> tuple[dict, dict]:
    """Return (normalized_kwargs, hf_field_map) by walking _HF_FIELD_ALIASES."""
    out: dict = {}
    field_map: dict = {}
    for norm, aliases in _HF_FIELD_ALIASES.items():
        for a in aliases:
            if hasattr(cfg, a):
                out[norm] = getattr(cfg, a)
                field_map[norm] = a
                break
    return out, field_map


def _shape_from_hf_config(cfg: Any, *, notes: tuple = ()) -> TeacherShape:
    """Build a `TeacherShape` from an HF config (same mapping as OuroTeacher).

    Lets consumers (e.g. the eval script) reconstruct the student geometry from
    just the teacher's `config.json` — via `AutoConfig.from_pretrained`, no
    weights loaded — without duplicating the field-alias logic.
    """
    normalized, field_map = _normalize_hf_config(cfg)
    return TeacherShape(
        hidden_size=normalized.get("hidden_size", 0),
        num_layers=normalized.get("num_layers", 0),
        num_recurrent_steps=normalized.get("num_recurrent_steps", 1),
        num_attention_heads=normalized.get("num_attention_heads", 0),
        num_key_value_heads=normalized.get(
            "num_key_value_heads", normalized.get("num_attention_heads", 0)
        ),
        vocab_size=normalized.get("vocab_size", 0),
        max_position_embeddings=normalized.get("max_position_embeddings", 0),
        rope_theta=float(normalized.get("rope_theta", 10000.0)),
        rms_norm_eps=float(normalized.get("rms_norm_eps", 1e-6)),
        tie_word_embeddings=bool(normalized.get("tie_word_embeddings", True)),
        activation=str(normalized.get("activation", "silu")),
        intermediate_size=int(normalized.get("intermediate_size", 0)),
        hf_field_map=field_map,
        is_mock=False,
        notes=notes,
    )


class OuroTeacher:
    """Frozen-weights wrapper around a HF ByteDance Ouro looped teacher.

    Example:

        teacher = OuroTeacher(
            "ByteDance/Ouro-1.4B",
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        out = teacher.forward_teacher(input_ids, trace_level="macro")
        # out.macro_hidden_states: list of T tensors, each (B, S, H)
    """

    def __init__(
        self,
        model_name_or_path: str,
        *,
        torch_dtype: Any = None,
        device_map: Any = None,
        trust_remote_code: bool = True,
        force_full_loops: bool = True,
        tokenizer_name_or_path: str | None = None,
        layer_module_patterns: list[str] | None = None,
        attn_implementation: str | None = None,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # `attn_implementation` defaults to None → pass nothing → identical to the
        # historical load (the model's own default). Set to "sdpa"/"flash_attention_2"
        # ONLY after scripts/bench_teacher_speedup.py confirms the KD/hint targets are
        # numerically unchanged (FlashAttention is exact; eager→SDPA is a lossless
        # reassociation). trust_remote_code models may silently ignore the kwarg — the
        # bench prints what `config._attn_implementation` actually resolves to.
        _load_kwargs: dict[str, Any] = dict(
            trust_remote_code=trust_remote_code,
            torch_dtype=torch_dtype,
            device_map=device_map,
        )
        if attn_implementation is not None:
            _load_kwargs["attn_implementation"] = attn_implementation
        self._model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            **_load_kwargs,
        )
        self._tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name_or_path or model_name_or_path,
            trust_remote_code=trust_remote_code,
        )

        for p in self._model.parameters():
            p.requires_grad = False
        self._model.eval()

        cfg = self._model.config
        notes: list[str] = []

        # The teacher only ever does full-sequence forward passes (logit/hidden
        # tracing) — never autoregressive decoding — so a KV cache is pure
        # overhead. It also actively breaks loading: HF Ouro's remote
        # UniversalTransformerCache assigns to Cache.key_cache, which is a
        # read-only property in transformers>=4.54, raising on the first
        # forward. Disabling use_cache sidesteps both with no training cost.
        if getattr(cfg, "use_cache", False):
            cfg.use_cache = False
            notes.append("set config.use_cache=False (teacher is forward-only)")

        if force_full_loops:
            # Best-effort: HF Ouro remote code uses early_exit_threshold for
            # adaptive halting; setting to 1.0 forces all T loops.
            if hasattr(cfg, "early_exit_threshold"):
                try:
                    cfg.early_exit_threshold = 1.0
                    notes.append("force_full_loops=True: set early_exit_threshold=1.0")
                except Exception as e:
                    notes.append(f"force_full_loops requested but assignment failed: {e}")
            else:
                notes.append(
                    "force_full_loops requested but config has no "
                    "early_exit_threshold; assuming model already runs full T"
                )

        self._shape = _shape_from_hf_config(cfg, notes=tuple(notes))

        self._layer_modules = find_decoder_layers(
            self._model, patterns=layer_module_patterns
        )

    @property
    def shape(self) -> TeacherShape:
        return self._shape

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    @property
    def model(self) -> nn.Module:
        return self._model

    @property
    def layer_modules(self) -> list[nn.Module]:
        """The decoder-layer modules of the loaded teacher, in execution order.

        Consumed by `student_factory.build_student(..., init_mode='copied_unroll')`
        to replicate the teacher's recurrent stack into student macro-blocks.
        """
        return list(self._layer_modules)

    def forward_teacher(
        self,
        input_ids: Tensor,
        *,
        attention_mask: Tensor | None = None,
        labels: Tensor | None = None,
        trace_level: str = "macro",
    ) -> TeacherTrace:
        return _run_teacher_forward(
            model=self._model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            trace_level=trace_level,
            T=self._shape.num_recurrent_steps,
            layer_modules=self._layer_modules,
        )

    def trace_dry_run(self, *, batch_size: int = 1, seq_len: int = 16) -> dict:
        return _trace_dry_run(self, batch_size=batch_size, seq_len=seq_len)


# ── Shared forward / dry-run helpers ─────────────────────────────────────────


def _run_teacher_forward(
    *,
    model: nn.Module,
    input_ids: Tensor,
    attention_mask: Tensor | None,
    labels: Tensor | None,
    trace_level: str,
    T: int,
    layer_modules: list[nn.Module],
) -> TeacherTrace:
    if trace_level not in {"logits", "macro", "fine", "attn"}:
        raise ValueError(
            f"unknown trace_level: {trace_level!r}; "
            "expected one of 'logits', 'macro', 'fine', 'attn'"
        )

    D = len(layer_modules) if layer_modules else 0

    if trace_level == "logits":
        with torch.no_grad():
            out = _call_model(model, input_ids, attention_mask, labels)
        return TeacherTrace(
            logits=out.logits,
            loss=getattr(out, "loss", None),
            actual_loop_count=T,
            trace_level="logits",
        )

    if trace_level == "attn":
        with torch.no_grad():
            out = _call_model(
                model, input_ids, attention_mask, labels, output_attentions=True
            )
        attn = getattr(out, "attentions", None)
        if attn is None:
            raise TeacherTraceUnavailable(
                "trace_level='attn' requested but model returned no "
                "attentions. The model may not support output_attentions, "
                "or attention is implemented via flash-attn that does not "
                "materialize the (B, H, S, S) matrix."
            )
        return TeacherTrace(
            logits=out.logits,
            loss=getattr(out, "loss", None),
            attentions=list(attn),
            actual_loop_count=T,
            trace_level="attn",
        )

    # trace_level in {"macro", "fine"}
    if trace_level == "macro":
        # Macro hint only needs r_t = z_{t,D} (last-layer state per loop). Hook
        # only the final layer so the recorder buffer is T entries instead of
        # T*D: at K=192, B=2, S=4096 bf16 that's ~6 GiB of peak activation
        # memory we never pay.
        if not layer_modules:
            raise TeacherTraceUnavailable(
                "trace_level='macro' requested but no decoder-layer modules "
                "were located on the teacher; cannot install macro hooks."
            )
        with loop_hooks([layer_modules[-1]]) as rec:
            with torch.no_grad():
                out = _call_model(model, input_ids, attention_mask, labels)
        grid = rec.to_grid(T, 1)
        macro = [grid[t][0] for t in range(T)]
        fine = None
    else:  # "fine"
        with loop_hooks(layer_modules) as rec:
            with torch.no_grad():
                out = _call_model(model, input_ids, attention_mask, labels)
        grid = rec.to_grid(T, D)
        macro = [grid[t][-1] for t in range(T)]
        fine = grid
    return TeacherTrace(
        logits=out.logits,
        loss=getattr(out, "loss", None),
        macro_hidden_states=macro,
        fine_hidden_states=fine,
        actual_loop_count=T,
        trace_level=trace_level,
    )


def _call_model(
    model: nn.Module,
    input_ids: Tensor,
    attention_mask: Tensor | None,
    labels: Tensor | None,
    *,
    output_attentions: bool = False,
):
    """Adapter: HF models accept attention_mask/labels; mock models may not."""
    kwargs = {}
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    if labels is not None:
        kwargs["labels"] = labels
    if output_attentions:
        kwargs["output_attentions"] = True
    try:
        return model(input_ids=input_ids, **kwargs)
    except TypeError:
        # Mock-style positional invocation
        return model(input_ids, **kwargs)

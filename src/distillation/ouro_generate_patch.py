"""Make Ouro's ``UniversalTransformerCache`` work for *generation* under
transformers >= 4.54.

Ouro's ``trust_remote_code`` modeling file predates transformers 4.54's Cache
refactor and is only exercised in forward-only / loglikelihood mode in this repo
(``use_cache=False``, so no cache object is ever built). Autoregressive
generation needs ``use_cache=True``, which trips two 4.54 incompatibilities:

1. ``UniversalTransformerCache.__init__`` does ``self.key_cache = []`` but 4.54
   turned ``Cache.key_cache``/``value_cache`` into read-only properties backed by
   ``self.layers`` -> ``AttributeError: can't set attribute 'key_cache'``.
2. 4.54's ``create_causal_mask`` calls ``cache.get_mask_sizes(...)`` /
   ``get_max_cache_shape(...)``, whose parent implementations read
   ``self.layers`` — which Ouro never populates (it keeps its own per-index
   ``key_cache``/``value_cache`` lists, sized ``num_hidden_layers * total_ut_steps``).

This patch shadows the two read-only properties with plain attributes (so the
``__init__`` assignment lands in the instance ``__dict__``) and implements the two
mask helpers against Ouro's own storage. Idempotent; call once after loading the
model. Loglikelihood scoring is unaffected (it never builds the cache).
"""

from __future__ import annotations

import sys


def apply_ouro_generation_patch(model) -> bool:
    """Patch the ``UniversalTransformerCache`` of ``model``'s dynamic module.

    Returns True if a patch was applied (or already present), False if the class
    couldn't be found (e.g. a non-Ouro model).
    """
    mod = sys.modules.get(type(model).__module__)
    UTC = getattr(mod, "UniversalTransformerCache", None)
    if UTC is None:
        return False
    if getattr(UTC, "_gen_patched", False):
        return True

    # (1) Shadow the inherited read-only properties so `self.key_cache = []`
    #     in __init__ writes to the instance dict instead of hitting the
    #     setter-less property on the base Cache.
    UTC.key_cache = None
    UTC.value_cache = None

    # (2) Mask helpers HF's 4.54 mask creation calls on the cache. Implement
    #     them from Ouro's own get_seq_length (per-index storage), since the
    #     parent versions index self.layers, which Ouro leaves empty.
    def get_mask_sizes(self, cache_position, layer_idx: int = 0):
        past = self.get_seq_length(layer_idx)
        query_length = cache_position.shape[0]
        return past + query_length, 0

    def get_max_cache_shape(self, layer_idx: int = 0):
        return None  # dynamic cache: no fixed maximum

    UTC.get_mask_sizes = get_mask_sizes
    UTC.get_max_cache_shape = get_max_cache_shape
    UTC._gen_patched = True
    return True

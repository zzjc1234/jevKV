"""Attention kernel selection for the judgement model.

transformers builds a boolean mask whenever the cache is longer than the query, which sends
SDPA to its masked (mem-efficient) kernel: about 3x slower than a causal kernel on the Orin.
When the request is an exact causal prefix with the queries last (Mode P, full prefill) the
mask is redundant, so this function ignores it and calls FlashAttention-2 (bottom-right
causal, native GQA). Mode B's bridge tokens must not see later blocks; with the cache laid
out by position (runtime/engine.py) each query group attends a causal prefix, so it is a
few flash calls instead of a mask. Without flash-attn everything falls back to masked SDPA.
"""

from __future__ import annotations

import torch
from transformers import AttentionInterface, AttentionMaskInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import sdpa_mask

try:
    from flash_attn import flash_attn_func
except ImportError:  # x86 dev boxes; the Jetson venv has the wheel
    flash_attn_func = None

NAME = "jev"
_state = {"causal": False, "groups": None}


def set_causal(causal: bool) -> None:
    """Declare that the next forwards are exact causal prefixes with queries last."""
    _state["causal"] = causal


def set_groups(groups: list[tuple[int, int, int]] | None) -> None:
    """Declare query groups (q start, q end, cache end): each attends a causal prefix."""
    _state["groups"] = groups


def jev_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    use_flash = flash_attn_func is not None and query.dtype in (torch.float16, torch.bfloat16)
    if use_flash and (_state["causal"] or _state["groups"]):
        q, k, v = (t.transpose(1, 2) for t in (query, key, value))  # [b, n, heads, d]
        if _state["causal"]:
            return flash_attn_func(q, k, v, softmax_scale=scaling, causal=True), None
        out = torch.empty_like(q)
        for qs, qe, ke in _state["groups"]:
            out[:, qs:qe] = flash_attn_func(
                q[:, qs:qe], k[:, :ke], v[:, :ke], softmax_scale=scaling, causal=True
            )
        return out, None
    return sdpa_attention_forward(
        module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw
    )


AttentionInterface.register(NAME, jev_attention)
AttentionMaskInterface.register(NAME, sdpa_mask)  # without this transformers builds no mask

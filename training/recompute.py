"""Differentiable block-cache and bridge recomputation for a decision model.

The caller supplies already projected language and visual embeddings. This module does not
create labels or process images. A cached block is conditioned on the instruction prefix,
then its KV is rotated to its global position. Bridge and live tokens are recomputed with a
position-causal mask, as in the inference runtime. The full mode is a same-model teacher.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from jev_kv import kv
from jev_kv.runtime import attention


class RecomputeDecision(nn.Module):
    """Single-example, two-option decision head over a causal language backbone."""

    def __init__(self, language_model: nn.Module, hidden_size: int, bridge_k: int):
        super().__init__()
        if bridge_k < 0:
            raise ValueError("bridge_k must be non-negative")
        self.lm = language_model
        self.lm.config._attn_implementation = attention.NAME
        self.hidden_size = hidden_size
        self.bridge = nn.Parameter(torch.empty(bridge_k, hidden_size))
        self.head = nn.Linear(hidden_size, 2)
        # Keep the head's initial weights identical across bridge budgets at a fixed seed.
        nn.init.normal_(self.bridge, std=0.02)

    def _run(self, embeds, pos, cache=None, mask=None):
        attention.set_groups(None)
        attention.set_causal(mask is None)
        return self.lm(
            inputs_embeds=embeds.unsqueeze(0),
            position_ids=pos.unsqueeze(0),
            past_key_values=cache,
            attention_mask=None if mask is None else mask[None, None],
            use_cache=True,
        )

    def encode_prefix(self, prefix):
        """Encode a prefix once for block conditioning and stitched decisions."""
        n0 = len(prefix)
        out = self._run(prefix, torch.arange(n0, device=prefix.device))
        return kv.from_cache(out.past_key_values, 0, n0, 0)

    def encode_block(self, prefix_block, block):
        """Encode one block at its canonical position after the prefix."""
        n0 = prefix_block.n
        cache = kv.assemble([prefix_block])
        out = self._run(block, torch.arange(n0, n0 + len(block), device=block.device), cache)
        return kv.from_cache(out.past_key_values, n0, n0 + len(block), n0)

    def decide_cached(self, prefix_block, blocks, live):
        """Reuse canonical block KV and recompute bridge and live embeddings."""
        dev = live.device
        placed = [prefix_block]
        starts = [prefix_block.pos0]
        bridge_positions = []
        offset = prefix_block.n
        for block in blocks:
            placed.append(block)
            starts.append(offset)
            offset += block.n
            bridge_positions.append(torch.arange(offset, offset + len(self.bridge), device=dev))
            offset += len(self.bridge)
        bridge = self.bridge.to(dtype=live.dtype)
        queries = torch.cat([bridge for _ in blocks] + [live])
        positions = torch.cat(
            bridge_positions + [torch.arange(offset, offset + len(live), device=dev)]
        )
        all_positions = torch.cat(
            [
                torch.arange(start, start + block.n, device=dev)
                for block, start in zip(placed, starts)
            ]
            + [positions]
        )
        mask = all_positions[None, :] <= positions[:, None]
        out = self._run(
            queries, positions, kv.assemble_rotated(placed, starts, self.lm.rotary_emb), mask
        )
        return self.head(out.last_hidden_state[0, -1].to(dtype=self.head.weight.dtype))

    def forward(self, prefix, blocks, live, *, mode="recompute"):
        """Return two logits for embeddings shaped ``[tokens, hidden_size]``.

        ``full`` computes all tokens in order; ``recompute`` computes each block against
        the prefix and recomputes only bridge and live tokens against stitched cached KV.
        Both modes retain gradients. The caller should use ``no_grad`` for a KL teacher.
        """
        pieces = [prefix, *blocks, live]
        if any(x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != self.hidden_size for x in pieces):
            raise ValueError(
                "prefix, live and each block must be nonempty [tokens, hidden] tensors"
            )
        if mode not in ("full", "recompute"):
            raise ValueError(f"unknown decision mode: {mode}")
        if mode == "full":
            sequence = [prefix]
            for block in blocks:
                sequence.extend((block, self.bridge.to(dtype=block.dtype)))
            sequence.append(live)
            embeds = torch.cat(sequence)
            out = self._run(embeds, torch.arange(len(embeds), device=embeds.device))
            return self.head(out.last_hidden_state[0, -1].to(dtype=self.head.weight.dtype))

        prefix_block = self.encode_prefix(prefix)
        return self.decide_cached(
            prefix_block, [self.encode_block(prefix_block, block) for block in blocks], live
        )


def decision_loss(logits, label, *, teacher_logits=None, kl_weight=0.0):
    """Cross entropy plus optional KL from a detached full-attention teacher."""
    if kl_weight < 0:
        raise ValueError("kl_weight must be non-negative")
    loss = F.cross_entropy(logits.unsqueeze(0), label.reshape(1).long())
    if teacher_logits is not None and kl_weight:
        target = F.softmax(teacher_logits.detach(), dim=-1)
        loss = loss + kl_weight * F.kl_div(F.log_softmax(logits, dim=-1), target, reduction="sum")
    return loss

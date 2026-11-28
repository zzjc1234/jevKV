"""CUDA-graph event path over a static KV cache (paper §3: static shapes, CUDA graphs,
resident weights).

The cache has ``max_len`` slots, one per token, ordered by global position: cached blocks
and query tokens are interleaved, so Mode B's bridge tokens sit right after their block.
"Attend by global position" then equals "attend to earlier slots", and every maximal run of
query slots is a group that attends a contiguous prefix of the cache with bottom-right causal
alignment, which FlashAttention computes without a mask (runtime/attention.py). Without
flash-attn the same rule is applied as a boolean mask. The graph is captured once per
(n_q, max_len); a run only copies inputs and replays.
"""

from __future__ import annotations

import torch
from transformers import StaticCache

from jev_kv import kv
from jev_kv.model import Judge
from jev_kv.runtime import attention


def _runs(slots: list[int]) -> list[tuple[int, int, int]]:
    """Maximal runs of consecutive slots as (query start, query end, cache end)."""
    groups, start = [], 0
    for i in range(1, len(slots) + 1):
        if i == len(slots) or slots[i] != slots[i - 1] + 1:
            groups.append((start, i, slots[i - 1] + 1))
            start = i
    return groups


class GraphEngine:
    def __init__(self, judge: Judge, n_q: int, max_len: int, *, causal: bool):
        self.judge, self.n_q, self.max_len, self.causal = judge, n_q, max_len, causal
        dev, dtype = judge.device, judge.m.dtype
        self.cache = StaticCache(config=judge.cfg.text_config, max_cache_len=max_len)
        tc = judge.cfg.text_config
        head_dim = tc.hidden_size // tc.num_attention_heads
        probe = torch.zeros(1, tc.num_key_value_heads, 1, head_dim, device=dev, dtype=dtype)
        for L in self.cache.layers:  # allocate now; ``load`` writes before the first forward
            L.lazy_initialization(probe)
        self.embeds = torch.zeros(n_q, judge.hidden, device=dev, dtype=dtype)
        self.pos = torch.zeros(n_q, dtype=torch.long, device=dev)
        self.cache_pos = torch.zeros(n_q, dtype=torch.long, device=dev)
        self.mask = torch.zeros(n_q, max_len, dtype=torch.bool, device=dev)
        self.slot_pos = torch.full((max_len,), -1, dtype=torch.long, device=dev)
        self.q_slots = torch.arange(max_len - n_q, max_len, device=dev)
        self.groups: list[tuple[int, int, int]] = [(0, n_q, max_len)]
        self.graph: torch.cuda.CUDAGraph | None = None

    @classmethod
    def for_mode(cls, mode) -> "GraphEngine":
        """Engine sized exactly for a mode: its context plus its query tokens."""
        return cls(
            mode.judge,
            mode.query_tokens(),
            mode.context_tokens() + mode.query_tokens(),
            causal=mode.causal,
        )

    @torch.inference_mode()
    def _forward(self) -> torch.Tensor:
        attention.set_causal(self.causal)
        attention.set_groups(None if self.causal else self.groups)
        out = self.judge.lm(
            inputs_embeds=self.embeds[None],
            position_ids=self.pos[None],
            past_key_values=self.cache,
            attention_mask=None if self.causal else self.mask[None, None],
            cache_position=self.cache_pos,
            use_cache=True,
        )
        return self.judge.lm_head(out.last_hidden_state[0, -1])

    def capture(self) -> None:
        """Capture after ``load``: the slot layout and query groups are baked into the graph."""
        self._set_inputs(self.embeds, self.slot_pos[self.q_slots])
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._forward()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.logits = self._forward()

    @torch.inference_mode()
    def load(self, blocks: list[kv.KVBlock], q_pos: torch.Tensor) -> None:
        """Place the context KV and the query positions into slots ordered by position."""
        dev = q_pos.device
        ctx_pos = kv.positions(blocks, dev) if blocks else q_pos[:0]
        assert ctx_pos.numel() + self.n_q == self.max_len, (ctx_pos.numel(), self.n_q)
        assert bool((q_pos[1:] > q_pos[:-1]).all()), "query positions must be increasing"
        all_pos = torch.cat([ctx_pos, q_pos])
        slot_of = torch.empty_like(all_pos)
        slot_of[all_pos.argsort()] = torch.arange(self.max_len, device=dev)
        ctx_slots, self.q_slots = slot_of[: ctx_pos.numel()], slot_of[ctx_pos.numel() :]
        self.slot_pos[:] = all_pos[all_pos.argsort()]
        for layer, L in enumerate(self.cache.layers):
            if blocks:
                L.keys[:, :, ctx_slots] = torch.cat([b.keys[layer] for b in blocks], dim=-2)
                L.values[:, :, ctx_slots] = torch.cat([b.values[layer] for b in blocks], dim=-2)
        self.groups = _runs(self.q_slots.tolist())

    def _set_inputs(self, q_embeds: torch.Tensor, q_pos: torch.Tensor) -> None:
        self.embeds.copy_(q_embeds)
        self.pos.copy_(q_pos)
        self.cache_pos.copy_(self.q_slots)
        self.mask.copy_(self.slot_pos[None, :] <= q_pos[:, None])

    def run(self, q_embeds: torch.Tensor, q_pos: torch.Tensor) -> torch.Tensor:
        self._set_inputs(q_embeds, q_pos)
        self.graph.replay()
        return self.logits.clone()

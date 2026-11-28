"""Runtime modes (paper §3 ②), registered as ``mode`` plugins.

Every mode exposes the same four operations on a materialized sequence:
``prepare`` (off the critical path), ``event`` (the newest frame and the readout suffix),
``state_update`` (one world-state chunk changed) and ``pool_change`` (one experience
replaced). ``event`` returns last-position logits and leaves the prepared state unchanged,
so it can be timed repeatedly. A mode describes its event as ``query`` (embeddings and
global positions) over ``context_blocks``; the event runs eagerly over a ``DynamicCache``
or, when an ``engine`` is attached, as a CUDA graph over a static cache.
"""

from __future__ import annotations

import torch

from jev_kv import kv
from jev_kv.model import Judge
from jev_kv.registry import register
from jev_kv.runtime.sequence import Part, offsets


def _cat(parts: list[Part]) -> torch.Tensor:
    return torch.cat([p.embeds for p in parts])


def _arange(start: int, n: int, device) -> torch.Tensor:
    return torch.arange(start, start + n, device=device)


class Mode:
    live = 2  # trailing parts computed at the event: newest frame and readout
    causal = True  # queries come last and see the whole context (exact prefix)

    def __init__(self, judge: Judge, parts: list[Part], *, engine=None):
        self.judge = judge
        self.parts = parts
        self.pos = offsets(parts)
        self.dev = judge.device
        self.engine = engine
        self.cache = None  # eager context (DynamicCache) and its length
        self.n_ctx = 0
        self.mask = None  # eager 4D mask; None means exact causal prefix

    @property
    def context(self) -> list[Part]:
        return self.parts[: -self.live]

    def prepare(self) -> None:
        self._sync_engine()

    def query(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Embeddings and global positions of the tokens computed at the event."""
        emb = _cat(self.parts[-self.live :])
        return emb, _arange(self.pos[-self.live], emb.shape[0], self.dev)

    def query_tokens(self) -> int:
        return sum(p.seg.n_tokens for p in self.parts[-self.live :])

    def context_tokens(self) -> int:
        return sum(p.seg.n_tokens for p in self.context)

    def context_blocks(self) -> list[kv.KVBlock]:
        return [kv.from_cache(self.cache, 0, self.n_ctx, 0)] if self.cache is not None else []

    def event(self) -> torch.Tensor:
        emb, pos = self.query()
        if self.engine is not None:
            return self.engine.run(emb, pos)
        logits, _ = self.judge.forward(emb, pos, self.cache, self.mask)
        if self.cache is not None:
            self.cache.crop(self.n_ctx)
        return logits

    def state_update(self, chunk: int) -> int:
        """Re-encode after chunk ``chunk`` (index among W parts) changed; returns tokens run."""
        return 0

    def pool_change(self, exp: int) -> int:
        """Re-encode after experience ``exp`` (index among E parts) changed; returns tokens run."""
        return 0

    def _sync_engine(self) -> None:
        if self.engine is not None:
            self.engine.load(self.context_blocks(), self.query()[1])

    def _index(self, role: str, i: int) -> int:
        return [j for j, p in enumerate(self.parts) if p.seg.role == role][i]


@register("mode", "full")
class FullPrefill(Mode):
    """No reuse: the whole sequence is prefilled at the event."""

    live = 0

    def query(self) -> tuple[torch.Tensor, torch.Tensor]:
        emb = _cat(self.parts)
        return emb, _arange(0, emb.shape[0], self.dev)

    def query_tokens(self) -> int:
        return sum(p.seg.n_tokens for p in self.parts)


@register("mode", "prefix")
class ExactPrefix(Mode):
    """Mode P: the context is one exact causal prefix; a change re-prefills everything after it."""

    def prepare(self) -> None:
        self.cache = None
        self.n_ctx = 0
        self._extend(self.context)
        self._sync_engine()

    def _extend(self, parts: list[Part]) -> int:
        emb = _cat(parts)
        _, self.cache = self.judge.forward(
            emb, _arange(self.n_ctx, emb.shape[0], self.dev), self.cache
        )
        self.n_ctx += emb.shape[0]
        return emb.shape[0]

    def _reprefill_from(self, part_index: int) -> int:
        self.n_ctx = self.pos[part_index]
        self.cache.crop(self.n_ctx)
        n = self._extend(self.context[part_index:])
        self._sync_engine()
        return n

    def state_update(self, chunk: int) -> int:
        return self._reprefill_from(self._index("W", chunk))

    def pool_change(self, exp: int) -> int:
        return self._reprefill_from(self._index("E", exp))


@register("mode", "block")
class BlockStitch(Mode):
    """Mode B: every context part after the instruction is a block encoded on its own, then
    stitched by rotation. The last ``k`` tokens of each block are bridge tokens: their KV is
    dropped and recomputed at the event with attention over the whole stitched sequence.
    Untrained here, so this is the training-free variant (cf. EPIC / LegoLink)."""

    causal = False  # a bridge token must not see the blocks placed after its own

    def __init__(self, judge: Judge, parts: list[Part], *, k: int = 8, engine=None):
        super().__init__(judge, parts, engine=engine)
        if k < 0 or any(k > part.seg.n_tokens for part in self.context[1:]):
            raise ValueError("bridge count must be between 0 and every cached block's length")
        self.k = k

    def prepare(self) -> None:
        p = self.parts[0]
        n0 = p.seg.n_tokens
        _, prefix_cache = self.judge.forward(p.embeds, _arange(0, n0, self.dev))
        self.prefix = kv.from_cache(prefix_cache, 0, n0, 0)
        # Blocks are stored already rotated to their slot; a replacement re-rotates one.
        self.placed = [self.prefix] + [self._encode(i) for i in range(1, len(self.context))]
        self._assemble()

    def _encode(self, i: int) -> kv.KVBlock:
        """Encode part ``i`` against the instruction only; drop bridges; rotate to its slot."""
        p = self.parts[i]
        n0 = self.prefix.n
        cache = kv.assemble([self.prefix])
        self.judge.forward(p.embeds, _arange(n0, p.seg.n_tokens, self.dev), cache)
        block = kv.from_cache(cache, n0, n0 + p.seg.n_tokens, n0)
        return kv.rotate(block[: p.seg.n_tokens - self.k], self.pos[i], self.judge.rotary)

    def _assemble(self) -> None:
        self.cache = kv.assemble(self.placed)
        self.n_ctx = self.cache.get_seq_length()
        bridge_positions = [_arange(b.pos0 + b.n, self.k, self.dev) for b in self.placed[1:]]
        bridge_pos = torch.cat(bridge_positions) if bridge_positions else _arange(0, 0, self.dev)
        live_pos = torch.cat(
            [
                _arange(self.pos[i], self.parts[i].seg.n_tokens, self.dev)
                for i in range(len(self.parts) - self.live, len(self.parts))
            ]
        )
        self.q_pos = torch.cat([bridge_pos, live_pos])
        all_pos = torch.cat([kv.positions(self.placed, self.dev), self.q_pos])
        # Causal by global position: a query sees every token placed before it.
        self.mask = all_pos[None, :] <= self.q_pos[:, None]
        self._sync_engine()

    def query(self) -> tuple[torch.Tensor, torch.Tensor]:
        bridges = [part.embeds[-self.k :] for part in self.context[1:]] if self.k else []
        return torch.cat(bridges + [p.embeds for p in self.parts[-self.live :]]), self.q_pos

    def query_tokens(self) -> int:
        return self.k * (len(self.context) - 1) + super().query_tokens()

    def context_tokens(self) -> int:
        return super().context_tokens() - self.k * (len(self.context) - 1)

    def context_blocks(self) -> list[kv.KVBlock]:
        return self.placed

    def _replace(self, part_index: int) -> int:
        self.placed[part_index] = self._encode(part_index)
        self._assemble()
        return self.parts[part_index].seg.n_tokens

    def state_update(self, chunk: int) -> int:
        return self._replace(self._index("W", chunk))

    def pool_change(self, exp: int) -> int:
        return self._replace(self._index("E", exp))

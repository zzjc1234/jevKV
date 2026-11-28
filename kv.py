"""KV blocks: per-layer key/value tensors that can be re-rotated and stitched.

Keys are stored rotated at the positions they were computed at (``pos0`` onwards). RoPE is
a rotation, so moving a block to another position is a rotation by the position delta and
never touches the values (Block-Attention Eq. 1-3; TurboRAG).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import rotate_half


@dataclass
class KVBlock:
    keys: list[torch.Tensor]  # per layer: [1, n_kv_heads, n, head_dim]
    values: list[torch.Tensor]
    pos0: int

    @property
    def n(self) -> int:
        return self.keys[0].shape[-2]

    def __getitem__(self, s: slice) -> "KVBlock":
        start = s.start or 0
        return KVBlock(
            [k[..., s, :] for k in self.keys],
            [v[..., s, :] for v in self.values],
            self.pos0 + start,
        )

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.keys + self.values)


def from_cache(cache: DynamicCache, start: int, end: int, pos0: int) -> KVBlock:
    """Copy tokens ``start:end`` of every layer out of a cache."""
    keys, values = [], []
    for layer in range(len(cache)):
        k, v = cache[layer]
        keys.append(k[..., start:end, :].clone())
        values.append(v[..., start:end, :].clone())
    return KVBlock(keys, values, pos0)


def rotate(block: KVBlock, pos0: int, rotary) -> KVBlock:
    """Return the block rotated to start at ``pos0``; ``rotary`` is the model's rotary module."""
    delta = pos0 - block.pos0
    if delta == 0:
        return block
    k0 = block.keys[0]
    pos = torch.tensor([[delta]], device=k0.device)
    cos, sin = rotary(k0, pos)  # [1, 1, head_dim]
    cos, sin = cos.unsqueeze(1).float(), sin.unsqueeze(1).float()
    # Rotate in fp32 so that re-rotation adds a single bf16 rounding.
    keys = [(k.float() * cos + rotate_half(k.float()) * sin).to(k.dtype) for k in block.keys]
    return KVBlock(keys, block.values, pos0)


def assemble(blocks: list[KVBlock]) -> DynamicCache:
    """Concatenate blocks into a cache, in list order (positions live in the keys' rotation)."""
    cache = DynamicCache()
    for layer in range(len(blocks[0].keys)):
        k = torch.cat([b.keys[layer] for b in blocks], dim=-2)
        v = torch.cat([b.values[layer] for b in blocks], dim=-2)
        cache.update(k, v, layer)
    return cache


def assemble_rotated(blocks: list[KVBlock], starts: list[int], rotary) -> DynamicCache:
    """Stitch rotated blocks, vectorizing inference while preserving the training graph."""
    if not blocks or len(blocks) != len(starts):
        raise ValueError("one target start is required for each nonempty block list")
    if any(isinstance(start, bool) or not isinstance(start, int) for start in starts):
        raise ValueError("target starts must be integers")
    deltas = [start - block.pos0 for block, start in zip(blocks, starts)]
    if not any(deltas):
        return assemble(blocks)
    if (
        torch.is_grad_enabled()
        or getattr(rotary, "rope_type", None) != "default"
        or getattr(rotary, "attention_scaling", None) != 1.0
    ):
        return assemble([rotate(block, start, rotary) for block, start in zip(blocks, starts)])
    reference = blocks[0].keys[0]
    positions = torch.cat(
        [
            torch.full((block.n,), delta, device=reference.device, dtype=torch.long)
            for block, delta in zip(blocks, deltas)
        ]
    ).unsqueeze(0)
    cos, sin = rotary(reference, positions)
    cos, sin = cos.unsqueeze(1).float(), sin.unsqueeze(1).float()
    cache = DynamicCache()
    for layer in range(len(blocks[0].keys)):
        keys = torch.cat([block.keys[layer] for block in blocks], dim=-2)
        values = torch.cat([block.values[layer] for block in blocks], dim=-2)
        rotated = (keys.float() * cos + rotate_half(keys.float()) * sin).to(keys.dtype)
        cache.update(rotated, values, layer)
    return cache


def positions(blocks: list[KVBlock], device) -> torch.Tensor:
    """Global position of every cached token, in cache order."""
    return torch.cat([torch.arange(b.pos0, b.pos0 + b.n, device=device) for b in blocks])

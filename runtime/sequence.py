"""Materialize a Layout into embeddings.

Content is synthetic: seeded random token ids for text roles and seeded procedural images
for frames. Latency does not depend on content; fidelity numbers on this content are a
check of the mechanism, not a paper result.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from jev_kv.layout import Layout, Segment
from jev_kv.model import Judge


@dataclass
class Part:
    seg: Segment
    embeds: torch.Tensor  # [n, hidden]


def synthetic_frame(size: int, seed: int) -> torch.Tensor:
    """[1, 3, size, size] in [0, 1]: smooth gradient plus seeded noise, so ViT gets structure."""
    g = torch.Generator().manual_seed(seed)
    y, x = torch.meshgrid(torch.linspace(0, 1, size), torch.linspace(0, 1, size), indexing="ij")
    base = torch.stack([x, y, (x + y) / 2])
    return (0.7 * base + 0.3 * torch.rand(3, size, size, generator=g))[None].clamp(0, 1)


def frame_size(seg: Segment) -> int:
    return {64: 224, 256: 448}[seg.n_tokens]


def materialize(judge: Judge, layout: Layout, *, seed: int = 0) -> list[Part]:
    g = torch.Generator().manual_seed(seed)
    parts = []
    for i, seg in enumerate(layout.segments):
        if seg.is_image:
            emb = judge.image_embeds(synthetic_frame(frame_size(seg), seed * 1000 + i))
        else:
            ids = torch.randint(0, judge.plain_vocab, (seg.n_tokens,), generator=g)
            emb = judge.text_embeds(ids)
        assert emb.shape[0] == seg.n_tokens, (seg, emb.shape)
        parts.append(Part(seg, emb))
    return parts


def offsets(parts: list[Part]) -> list[int]:
    """Global start position of every part."""
    out, pos = [], 0
    for p in parts:
        out.append(pos)
        pos += p.seg.n_tokens
    return out

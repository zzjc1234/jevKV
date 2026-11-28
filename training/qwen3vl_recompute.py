"""Qwen3-VL block recomputation with multimodal positions and DeepStack features.

This module keeps causal token order separate from the model's three-dimensional RoPE
positions. It retains the original language-model head, so callers can train or generate
the same token protocol as the unmodified Sentry. The vision encoder is run by the caller.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from jev_kv import kv


@dataclass
class QwenTokens:
    """One contiguous part of a single Qwen3-VL input sequence."""

    embeds: torch.Tensor  # [tokens, hidden]
    positions: torch.Tensor  # [3, tokens]: temporal, height, width
    visual_mask: torch.Tensor  # [tokens]
    deepstack: tuple[torch.Tensor, ...]  # each [visual tokens, hidden]

    def __post_init__(self):
        if self.embeds.ndim != 2 or not len(self.embeds):
            raise ValueError("embeds must be a nonempty [tokens, hidden] tensor")
        if self.positions.shape != (3, len(self.embeds)):
            raise ValueError("positions must have shape [3, tokens]")
        if self.visual_mask.shape != (len(self.embeds),) or self.visual_mask.dtype != torch.bool:
            raise ValueError("visual_mask must be a boolean tensor of shape [tokens]")
        visual_count = int(self.visual_mask.sum())
        if any(x.shape != (visual_count, self.embeds.shape[1]) for x in self.deepstack):
            raise ValueError("DeepStack features must match the visual tokens and hidden size")

    def __len__(self):
        return len(self.embeds)

    def slice(self, start: int, end: int) -> QwenTokens:
        """Slice tokens and their corresponding DeepStack features without retokenizing."""
        if not 0 <= start < end <= len(self):
            raise ValueError("token slice must be nonempty and within the sequence")
        visual_start = int(self.visual_mask[:start].sum())
        visual_end = visual_start + int(self.visual_mask[start:end].sum())
        return QwenTokens(
            self.embeds[start:end],
            self.positions[:, start:end],
            self.visual_mask[start:end],
            tuple(x[visual_start:visual_end] for x in self.deepstack),
        )


def cached_image_features(core, pixels, grid, keys, cache, capacity):
    """Reuse per-image vision and DeepStack features for a fixed inference model."""
    if torch.is_grad_enabled() or core.visual.training:
        raise ValueError("visual feature caching requires inference mode and an eval model")
    if grid.ndim != 2 or grid.shape[1] != 3 or not len(grid) or len(keys) != len(grid):
        raise ValueError("one image key and a three-dimensional grid are required per image")
    grid_values = grid.detach().cpu().tolist()
    sizes = [math.prod(row) for row in grid_values]
    if any(size <= 0 for size in sizes) or sum(sizes) != len(pixels):
        raise ValueError("image grids do not match pixel patches")
    cache_keys = [(key, tuple(row)) for key, row in zip(keys, grid_values)]
    if capacity < len(set(cache_keys)):
        raise ValueError("visual cache capacity is smaller than the current image count")
    for key in cache_keys:
        if key in cache:
            cache.move_to_end(key)
    outputs, offset = [], 0
    for key, size, image_grid in zip(cache_keys, sizes, grid):
        if key not in cache:
            image, deep = core.get_image_features(pixels[offset : offset + size], image_grid[None])
            cache[key] = (torch.cat(image, dim=0), tuple(deep))
            while len(cache) > capacity:
                cache.popitem(last=False)
        cache.move_to_end(key)
        outputs.append(cache[key])
        offset += size
    layer_count = len(outputs[0][1])
    if any(len(deep) != layer_count for _, deep in outputs):
        raise ValueError("inconsistent DeepStack feature layers")
    return (
        torch.cat([image for image, _ in outputs], dim=0),
        [torch.cat([deep[i] for _, deep in outputs], dim=0) for i in range(layer_count)],
    )


def encode_qwen_images(
    model, inputs, *, image_cache=None, image_keys=None, cache_capacity=None
) -> QwenTokens:
    """Extract Qwen3-VL input embeddings, optionally reusing fixed-model vision features."""
    ids = inputs["input_ids"]
    if ids.ndim != 2 or ids.shape[0] != 1:
        raise ValueError("only one input sequence is supported")
    if inputs.get("pixel_values_videos") is not None or inputs.get("video_grid_thw") is not None:
        raise ValueError("video inputs are not supported; pass chronological images")
    mask = inputs.get("attention_mask")
    if mask is not None and (mask.shape != ids.shape or not bool(mask.all())):
        raise ValueError("padded inputs are not supported")

    core = model.model
    embeds = core.get_input_embeddings()(ids)
    visual_mask = ids == model.config.image_token_id
    pixels, grid = inputs.get("pixel_values"), inputs.get("image_grid_thw")
    if pixels is None or grid is None or not bool(visual_mask.any()):
        raise ValueError("input must contain image pixels, grid and image tokens")
    if image_cache is None:
        image_embeds, deepstack = core.get_image_features(pixels, grid)
        image_embeds = torch.cat(image_embeds, dim=0)
    else:
        if image_keys is None or cache_capacity is None:
            raise ValueError("cached vision encoding requires image keys and capacity")
        image_embeds, deepstack = cached_image_features(
            core, pixels, grid, image_keys, image_cache, cache_capacity
        )
    image_embeds = image_embeds.to(embeds.device, embeds.dtype)
    if image_embeds.shape != (int(visual_mask.sum()), embeds.shape[-1]):
        raise ValueError("image embeddings do not match the image placeholders")
    embeds = embeds.masked_scatter(visual_mask.unsqueeze(-1).expand_as(embeds), image_embeds)
    positions, _ = core.get_rope_index(ids, image_grid_thw=grid, attention_mask=mask)
    return QwenTokens(
        embeds[0],
        positions[:, 0],
        visual_mask[0],
        tuple(x.to(embeds.device, embeds.dtype) for x in deepstack),
    )


def split_qwen_frames(model, input_ids, tokens: QwenTokens, *, prefix_tokens=0):
    """Split a rendered chat input into prefix, prior-image blocks and a live suffix."""
    ids = input_ids[0] if input_ids.ndim == 2 and input_ids.shape[0] == 1 else input_ids
    if ids.ndim != 1 or len(ids) != len(tokens):
        raise ValueError("input ids must match the single encoded sequence")
    starts = torch.where(
        (ids[:-1] == model.config.vision_start_token_id) & (ids[1:] == model.config.image_token_id)
    )[0].tolist()
    if not starts or starts[0] == 0:
        raise ValueError("expected a nonempty text prefix followed by image blocks")
    if prefix_tokens < 0 or prefix_tokens >= starts[0]:
        raise ValueError("prefix_tokens must leave a nonempty text block")
    first = prefix_tokens or starts[0]
    prefix = tokens.slice(0, first)
    blocks = [tokens.slice(first, starts[0])] if prefix_tokens else []
    blocks.extend(tokens.slice(start, end) for start, end in zip(starts, starts[1:]))
    return prefix, blocks, tokens.slice(starts[-1], len(tokens))


def _join(parts: list[QwenTokens]) -> QwenTokens:
    layers = len(parts[0].deepstack)
    if any(len(part.deepstack) != layers for part in parts):
        raise ValueError("all parts must have the same number of DeepStack layers")
    return QwenTokens(
        torch.cat([part.embeds for part in parts]),
        torch.cat([part.positions for part in parts], dim=1),
        torch.cat([part.visual_mask for part in parts]),
        tuple(torch.cat([part.deepstack[i] for part in parts]) for i in range(layers)),
    )


@dataclass
class QwenCachedBlock:
    block: kv.KVBlock
    anchor: int


class Qwen3VLRecompute(nn.Module):
    """Differentiable full or prefix-conditioned block forward for Qwen3-VL."""

    def __init__(self, model, bridge_k: int):
        super().__init__()
        if bridge_k < 0:
            raise ValueError("bridge_k must be non-negative")
        self.lm = model.model.language_model
        self.lm_head = model.lm_head
        rotary = self.lm.rotary_emb
        if rotary.rope_type != "default" or rotary.attention_scaling != 1.0:
            raise ValueError("block relocation currently requires unscaled default RoPE")
        self.hidden_size = model.config.text_config.hidden_size
        self.bridge = nn.Parameter(torch.empty(bridge_k, self.hidden_size))
        nn.init.normal_(self.bridge, std=0.02)

    def _run(self, part: QwenTokens, *, cache=None, mask=None):
        has_visual = bool(part.visual_mask.any())
        return self.lm(
            inputs_embeds=part.embeds.unsqueeze(0),
            position_ids=part.positions.unsqueeze(1),
            past_key_values=cache,
            attention_mask=None if mask is None else mask[None, None],
            visual_pos_masks=part.visual_mask.unsqueeze(0) if has_visual else None,
            deepstack_visual_embeds=list(part.deepstack) if has_visual else None,
            use_cache=True,
        )

    def _shift(self, part: QwenTokens, delta: int) -> QwenTokens:
        return QwenTokens(part.embeds, part.positions + delta, part.visual_mask, part.deepstack)

    def _bridge(self, template: QwenTokens, start: int) -> QwenTokens | None:
        count = len(self.bridge)
        if not count:
            return None
        positions = torch.arange(start, start + count, device=template.positions.device)
        return QwenTokens(
            self.bridge.to(dtype=template.embeds.dtype),
            positions.unsqueeze(0).expand(3, -1),
            torch.zeros(count, dtype=torch.bool, device=template.visual_mask.device),
            tuple(x[:0] for x in template.deepstack),
        )

    def encode_prefix(self, prefix: QwenTokens) -> QwenCachedBlock:
        output = self._run(prefix)
        return QwenCachedBlock(kv.from_cache(output.past_key_values, 0, len(prefix), 0), 0)

    def encode_block(
        self, prefix: QwenTokens, prefix_cache: QwenCachedBlock, part: QwenTokens, *, anchor=None
    ):
        if anchor is None:
            anchor = int(prefix.positions.max()) + 1
        source_anchor = int(part.positions[:, 0].min())
        shifted = self._shift(part, anchor - source_anchor)
        output = self._run(shifted, cache=kv.assemble([prefix_cache.block]))
        block = kv.from_cache(output.past_key_values, len(prefix), len(prefix) + len(part), anchor)
        return QwenCachedBlock(block, anchor)

    def decide_cached(
        self,
        prefix,
        prefix_cache,
        blocks,
        cached_blocks,
        live,
        *,
        readout_tokens=1,
        placement="canonical",
    ):
        """Run bridge/live queries against reusable prefix-conditioned blocks.

        The caller is responsible for invalidating caches when the prefix, block content,
        visual features or model parameters change. Positioned blocks cannot be relocated.
        """
        if prefix_cache.block.n != len(prefix):
            raise ValueError("cached prefix and input prefix have different lengths")
        if len(blocks) != len(cached_blocks):
            raise ValueError("one cached block is required for each input block")
        if placement not in ("canonical", "positioned"):
            raise ValueError(f"unknown placement: {placement}")
        if not 1 <= readout_tokens <= len(live):
            raise ValueError("readout_tokens must select a nonempty part of the live suffix")
        k = len(self.bridge)
        shifted_blocks = [self._shift(part, i * k) for i, part in enumerate(blocks)]
        shifted_live = self._shift(live, len(blocks) * k)
        placed = [prefix_cache.block]
        starts = [prefix_cache.block.pos0]
        cache_order = [torch.arange(len(prefix), device=live.embeds.device)]
        query_order, queries = [], []
        offset = len(prefix)
        for original, shifted, cached in zip(blocks, shifted_blocks, cached_blocks):
            if cached.block.n != len(original):
                raise ValueError("cached block and input block have different lengths")
            target = int(shifted.positions[:, 0].min())
            if placement == "positioned" and cached.anchor != target:
                raise ValueError("positioned block must be re-encoded after its position changes")
            placed.append(cached.block)
            starts.append(target)
            cache_order.append(
                torch.arange(offset, offset + len(original), device=live.embeds.device)
            )
            offset += len(original)
            bridge = self._bridge(shifted, int(shifted.positions.max()) + 1)
            if bridge is not None:
                queries.append(bridge)
                query_order.append(torch.arange(offset, offset + k, device=live.embeds.device))
                offset += k
        queries.append(shifted_live)
        query_order.append(torch.arange(offset, offset + len(live), device=live.embeds.device))
        query_positions = torch.cat(query_order)
        key_positions = torch.cat([*cache_order, query_positions])
        mask = key_positions[None, :] <= query_positions[:, None]
        output = self._run(
            _join(queries), cache=kv.assemble_rotated(placed, starts, self.lm.rotary_emb), mask=mask
        )
        return self.lm_head(output.last_hidden_state[0, -readout_tokens:])

    def forward(
        self, prefix, blocks, live, *, mode="recompute", readout_tokens=1, placement="canonical"
    ):
        """Return vocabulary logits for the final ``readout_tokens`` of the live suffix.

        Canonical placement enables relocating a block, but approximates its attention to
        the fixed prefix. Positioned placement encodes each block at its target position,
        matching a dense block mask at the cost of re-encoding after a position change.
        """
        if mode not in ("full", "recompute"):
            raise ValueError(f"unknown mode: {mode}")
        if placement not in ("canonical", "positioned"):
            raise ValueError(f"unknown placement: {placement}")
        if not 1 <= readout_tokens <= len(live):
            raise ValueError("readout_tokens must select a nonempty part of the live suffix")
        k = len(self.bridge)
        shifted_blocks = [self._shift(part, i * k) for i, part in enumerate(blocks)]
        shifted_live = self._shift(live, len(blocks) * k)
        bridges = [self._bridge(part, int(part.positions.max()) + 1) for part in shifted_blocks]

        if mode == "full":
            parts = [prefix]
            for part, bridge in zip(shifted_blocks, bridges):
                parts.append(part)
                if bridge is not None:
                    parts.append(bridge)
            output = self._run(_join([*parts, shifted_live]))
            return self.lm_head(output.last_hidden_state[0, -readout_tokens:])
        prefix_cache = self.encode_prefix(prefix)
        cached = [
            self.encode_block(
                prefix,
                prefix_cache,
                original,
                anchor=int(shifted.positions[:, 0].min()) if placement == "positioned" else None,
            )
            for original, shifted in zip(blocks, shifted_blocks)
        ]
        return self.decide_cached(
            prefix,
            prefix_cache,
            blocks,
            cached,
            live,
            readout_tokens=readout_tokens,
            placement=placement,
        )

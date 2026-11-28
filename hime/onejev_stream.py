"""Exact append-only inference for OneJev's hybrid attention and recurrent cache.

The caller supplies already encoded token embeddings and explicit multimodal positions.
Cached state is valid only while model weights and all previous inputs remain unchanged.
This does not support removing, moving, or independently stitching earlier blocks.
"""

from __future__ import annotations

import copy

import torch
from torch.nn import functional as F


class OneJevStream:
    """Keep one episode's prefix and fork it for a non-mutating decision suffix."""

    def __init__(self, model):
        self.model = model
        self.base = model.get_base_model() if hasattr(model, "get_base_model") else model
        self.decoder = self.base.model.language_model
        self.head = self.base.get_output_embeddings()
        self.reset()

    def reset(self):
        """Drop every attention, convolution and recurrent state."""
        self.cache = None
        self.token_count = 0
        self.last_position = -1

    def _validate(self, embeddings, positions):
        if self.model.training:
            raise ValueError("streaming inference requires an evaluation-mode model")
        if (
            embeddings.ndim != 3
            or embeddings.shape[0] != 1
            or embeddings.shape[1] < 1
            or positions.shape != (3, 1, embeddings.shape[1])
            or positions.dtype not in (torch.int32, torch.int64)
            or positions.device != embeddings.device
        ):
            raise ValueError("expected batch-1 embeddings and matching three-axis positions")
        if int(positions.min()) <= self.last_position:
            raise ValueError("new positions must follow the existing stream")

    def encode_inputs(self, inputs):
        """Encode one unpadded text/image chunk with explicit cumulative M-RoPE positions.

        Chunks must end at image boundaries and their token IDs must come from the intended
        append-only prompt. Videos and non-unit temporal image grids are not supported.
        """
        if self.model.training:
            raise ValueError("streaming inference requires an evaluation-mode model")
        allowed = {
            "input_ids",
            "attention_mask",
            "mm_token_type_ids",
            "pixel_values",
            "image_grid_thw",
        }
        if set(inputs) - allowed:
            raise ValueError("unsupported multimodal input fields")
        ids = inputs.get("input_ids")
        if ids is None or ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1:
            raise ValueError("a nonempty batch-1 token sequence is required")
        attention = inputs.get("attention_mask", torch.ones_like(ids))
        kinds = inputs.get("mm_token_type_ids", torch.zeros_like(ids))
        if (
            attention.shape != ids.shape
            or kinds.shape != ids.shape
            or not bool((attention == 1).all())
        ):
            raise ValueError("stream chunks must be unpadded and have matching token types")
        if bool(((kinds != 0) & (kinds != 1)).any()):
            raise ValueError("only text and image tokens are supported")
        if not torch.equal(ids == self.base.config.image_token_id, kinds == 1):
            raise ValueError("image token IDs and token types do not match")
        pixels, grid = inputs.get("pixel_values"), inputs.get("image_grid_thw")
        if (pixels is None) != (grid is None) or bool((kinds == 1).any()) != (grid is not None):
            raise ValueError("image tokens, pixels and grid metadata must be supplied together")
        inner = self.base.model
        with torch.inference_mode():
            embeddings = inner.get_input_embeddings()(ids)
            if grid is None:
                positions = torch.arange(ids.shape[1], device=ids.device).view(1, 1, -1)
                positions = positions.expand(3, 1, -1)
            else:
                if grid.ndim != 2 or grid.shape[1] != 3 or not bool((grid[:, 0] == 1).all()):
                    raise ValueError("each image grid must have one temporal slice")
                image_tokens = kinds[0] == 1
                starts = image_tokens & torch.cat(
                    [torch.ones(1, dtype=torch.bool, device=ids.device), ~image_tokens[:-1]]
                )
                if (
                    int(starts.sum()) != grid.shape[0]
                    or int(grid.prod(dim=1).sum()) != pixels.shape[0]
                ):
                    raise ValueError("image grids do not match the token blocks or pixel patches")
                features = torch.cat(
                    inner.get_image_features(pixels, grid, return_dict=True).pooler_output, dim=0
                ).to(device=embeddings.device, dtype=embeddings.dtype)
                mask = inner.get_placeholder_mask(
                    ids, inputs_embeds=embeddings, image_features=features
                )[0]
                embeddings = embeddings.masked_scatter(mask, features)
                positions, _ = inner.get_rope_index(
                    ids,
                    mm_token_type_ids=kinds,
                    image_grid_thw=grid,
                    attention_mask=attention,
                )
            positions = positions + self.last_position + 1
        return embeddings, positions

    def append_inputs(self, inputs):
        """Encode and append a text/image chunk without re-encoding older images."""
        embeddings, positions = self.encode_inputs(inputs)
        return self.append(embeddings, positions)

    def decide_inputs(self, inputs, slot_ids):
        """Encode a decision suffix and score it without changing the stream."""
        embeddings, positions = self.encode_inputs(inputs)
        return self.decide(embeddings, positions, slot_ids)

    def append(self, embeddings, positions):
        """Append one preencoded block and retain its resulting hybrid cache."""
        self._validate(embeddings, positions)
        mask = torch.ones(
            (1, self.token_count + embeddings.shape[1]), dtype=torch.long, device=embeddings.device
        )
        try:
            with torch.inference_mode():
                output = self.decoder(
                    inputs_embeds=embeddings,
                    position_ids=positions,
                    attention_mask=mask,
                    past_key_values=self.cache,
                    use_cache=True,
                    return_dict=True,
                )
            if output.past_key_values is None:
                raise ValueError("decoder did not return a cache")
        except Exception:
            self.reset()
            raise
        self.cache = output.past_key_values
        self.token_count += embeddings.shape[1]
        self.last_position = int(positions.max())
        return output.last_hidden_state[:, -1]

    def decide(self, embeddings, positions, slot_ids):
        """Score a suffix on a private cache fork, leaving the episode prefix intact."""
        if self.cache is None:
            raise ValueError("append a prefix before making a decision")
        self._validate(embeddings, positions)
        if len(slot_ids) < 2 or len(set(slot_ids)) != len(slot_ids):
            raise ValueError("at least two distinct answer slots are required")
        mask = torch.ones(
            (1, self.token_count + embeddings.shape[1]), dtype=torch.long, device=embeddings.device
        )
        with torch.inference_mode():
            fork = copy.deepcopy(self.cache)
            output = self.decoder(
                inputs_embeds=embeddings,
                position_ids=positions,
                attention_mask=mask,
                past_key_values=fork,
                use_cache=True,
                return_dict=True,
            )
            index = torch.tensor(slot_ids, dtype=torch.long, device=self.head.weight.device)
            weight = self.head.weight.index_select(0, index).float()
            bias = getattr(self.head, "bias", None)
            bias = bias.index_select(0, index).float() if bias is not None else None
            return F.linear(output.last_hidden_state[:, -1].float(), weight, bias)

"""Thin wrapper over the HF InternVL3 checkpoint: vision encoding, embeddings, LM forward."""

from __future__ import annotations

import torch
from transformers import AutoConfig, DynamicCache, InternVLForConditionalGeneration

from jev_kv.runtime import attention

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
# Pinned checkpoint revisions; results record them.
PINNED = {"OpenGVLab/InternVL3-1B-hf": "014c0583a0d4bedf29fbe2dbff4f865eb998e171"}


class VisionPipeline(torch.nn.Module):
    """Vision tower, pixel shuffle and projector as one module: [b, 3, s, s] -> [b, n, hidden]."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.get_image_features(
            x, vision_feature_layer=-1, vision_feature_select_strategy="default"
        )


class Judge:
    def __init__(self, model_id: str, *, dtype=torch.bfloat16, device: str = "cuda"):
        self.device = torch.device(device)
        self.model_id, self.revision = model_id, PINNED.get(model_id)
        self.m = (
            InternVLForConditionalGeneration.from_pretrained(
                model_id, revision=self.revision, dtype=dtype, attn_implementation="sdpa"
            )
            .to(self.device)
            .eval()
        )
        self.cfg = AutoConfig.from_pretrained(model_id, revision=self.revision)
        self.lm = self.m.model.language_model
        self.lm.config._attn_implementation = attention.NAME  # the vision tower keeps sdpa
        self.rotary = self.lm.rotary_emb
        # Dynamic-NTK RoPE only rescales beyond max_position_embeddings (32k); our sequences
        # never get there, and its per-forward host sync breaks CUDA-graph capture.
        self.rotary.rope_type = "default"
        self.embed = self.lm.embed_tokens
        self.lm_head = self.m.lm_head
        self.hidden = self.cfg.text_config.hidden_size
        # Token ids below the first special token; sampled as synthetic text.
        self.plain_vocab = self.cfg.text_config.vocab_size - 32
        self.vision = VisionPipeline(self.m.model)
        # Compiled replacements per input size (see runtime/trt.py); torch otherwise.
        self.vision_engines: dict[int, torch.nn.Module] = {}

    @torch.inference_mode()
    def image_embeds(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """[1, 3, s, s] in [0, 1] -> [n, hidden]; n = (s/14/2)^2 (256 at 448, 64 at 224)."""
        x = (pixel_values - IMAGENET_MEAN.to(pixel_values)) / IMAGENET_STD.to(pixel_values)
        x = x.to(self.device, self.m.dtype)
        engine = self.vision_engines.get(x.shape[-1])
        if engine is None:
            return self.vision(x)[0]
        return engine(x.half())[0].to(self.m.dtype)

    @torch.inference_mode()
    def text_embeds(self, ids: torch.Tensor) -> torch.Tensor:
        return self.embed(ids.to(self.device))

    @torch.inference_mode()
    def forward(
        self,
        embeds: torch.Tensor,
        position_ids: torch.Tensor,
        cache: DynamicCache | None = None,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, DynamicCache]:
        """Run the LM on ``embeds`` [n, hidden] at ``position_ids`` [n] over ``cache``.

        ``mask`` is an optional boolean [n, n_cache + n] matrix (True = attend); without it the
        cache is treated as an exact causal prefix. Returns last-position logits and the cache,
        which now also holds the new tokens (crop it to discard them).
        """
        if cache is None:
            cache = DynamicCache()
        attention.set_causal(mask is None)
        attention.set_groups(None)
        out = self.lm(
            inputs_embeds=embeds[None],
            position_ids=position_ids[None],
            past_key_values=cache,
            attention_mask=None if mask is None else mask[None, None],
            use_cache=True,
        )
        return self.lm_head(out.last_hidden_state[0, -1]), cache


def load(model_id: str) -> Judge:
    return Judge(model_id)

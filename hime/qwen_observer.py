"""HiMe-compatible scoring with a trained Qwen3-VL recomputation student."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from io import BytesIO
from pathlib import Path

import torch
from PIL import Image

from jev_kv.hime.qwen_prompt import observer_messages
from jev_kv.training.qwen3vl_recompute import (
    Qwen3VLRecompute,
    QwenTokens,
    _join,
    encode_qwen_images,
    split_qwen_frames,
)

ANSWERS = ("<status>not_done</status>", "<status>done</status>")


def _digest(*parts: bytes) -> bytes:
    result = hashlib.sha256()
    for part in parts:
        result.update(len(part).to_bytes(8, "big"))
        result.update(part)
    return result.digest()


def _tensor_bytes(value: torch.Tensor) -> bytes:
    return value.detach().contiguous().cpu().numpy().tobytes()


def answer_token_ids(processor, prompt: str, answer: str, device) -> torch.Tensor:
    """Tokenize an answer only when its boundary is stable after the chat prompt."""
    tokenizer = processor.tokenizer
    prefix = tokenizer(prompt, add_special_tokens=False).input_ids
    complete = tokenizer(prompt + answer, add_special_tokens=False).input_ids
    if len(complete) <= len(prefix) or complete[: len(prefix)] != prefix:
        raise ValueError("the answer does not begin at a stable tokenizer boundary")
    return torch.tensor(complete[len(prefix) :], device=device, dtype=torch.long)


def append_answer(model, part: QwenTokens, target: torch.Tensor, device) -> QwenTokens:
    """Append text-token embeddings and their three-dimensional positions."""
    embeds = model.model.get_input_embeddings()(target)
    start = int(part.positions.max()) + 1
    positions = torch.arange(start, start + len(target), device=device)
    suffix = QwenTokens(
        embeds,
        positions.unsqueeze(0).expand(3, -1),
        torch.zeros(len(target), dtype=torch.bool, device=device),
        tuple(feature[:0] for feature in part.deepstack),
    )
    return _join([part, suffix])


class CachedQwenCandidateScorer:
    """Reuse prefix and historical block KV while scoring two fixed XML answers.

    Visual features and historical KV are cached. Both caches are valid only while the
    model parameters and processor configuration remain unchanged.
    """

    def __init__(
        self, model, processor, decision, *, device, split_plan_tokens, capacity, cache_visuals=True
    ):
        if capacity < 1 or split_plan_tokens < 0:
            raise ValueError("capacity must be positive and split_plan_tokens non-negative")
        self.model, self.processor, self.decision = model, processor, decision
        self.device, self.split_plan_tokens, self.capacity = device, split_plan_tokens, capacity
        self.cache_visuals = cache_visuals
        self.prefix_key, self.prefix_cache = None, None
        self.blocks = OrderedDict()
        self.visuals = OrderedDict()

    def __call__(self, frames: list[bytes], plan: str) -> tuple[float, list[float]]:
        if not frames or not plan.strip():
            raise ValueError("at least one frame and a nonempty plan are required")
        images = [Image.open(BytesIO(frame)).convert("RGB") for frame in frames]
        messages = observer_messages(plan, images)
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(text=[prompt], images=images, return_tensors="pt").to(self.device)
        frame_keys = [hashlib.sha256(frame).digest() for frame in frames]
        if self.cache_visuals:
            tokens = encode_qwen_images(
                self.model,
                inputs,
                image_cache=self.visuals,
                image_keys=frame_keys,
                cache_capacity=self.capacity,
            )
        else:
            tokens = encode_qwen_images(self.model, inputs)
        prefix, blocks, live = split_qwen_frames(
            self.model, inputs["input_ids"], tokens, prefix_tokens=self.split_plan_tokens
        )
        if len(blocks) > self.capacity:
            raise ValueError("cache capacity is smaller than the current block count")
        ids = inputs["input_ids"][0]
        prefix_key = _digest(_tensor_bytes(ids[: len(prefix)]), _tensor_bytes(prefix.positions))
        if prefix_key != self.prefix_key:
            prefix_cache = self.decision.encode_prefix(prefix)
            self.prefix_key = prefix_key
            self.prefix_cache = prefix_cache
            self.blocks.clear()

        keys, offset, image_index = [], len(prefix), 0
        for block in blocks:
            frame_hash = b""
            if bool(block.visual_mask.any()):
                frame_hash = frame_keys[image_index]
                image_index += 1
            anchor = int(block.positions[:, 0].min())
            key = _digest(
                _tensor_bytes(ids[offset : offset + len(block)]),
                _tensor_bytes(block.positions - anchor),
                frame_hash,
            )
            keys.append(key)
            offset += len(block)
        for key in keys:
            if key in self.blocks:
                self.blocks.move_to_end(key)
        cached = []
        for key, block in zip(keys, blocks):
            if key not in self.blocks:
                self.blocks[key] = self.decision.encode_block(prefix, self.prefix_cache, block)
                while len(self.blocks) > self.capacity:
                    self.blocks.popitem(last=False)
            self.blocks.move_to_end(key)
            cached.append(self.blocks[key])

        scores = []
        for answer in ANSWERS:
            target = answer_token_ids(self.processor, prompt, answer, self.device)
            live_answer = append_answer(self.model, live, target, self.device)
            logits = self.decision.decide_cached(
                prefix,
                self.prefix_cache,
                blocks,
                cached,
                live_answer,
                readout_tokens=len(target) + 1,
            )[:-1].float()
            scores.append(float(torch.log_softmax(logits, -1).gather(-1, target[:, None]).sum()))
        probability = float(torch.softmax(torch.tensor(scores, dtype=torch.float64), dim=0)[1])
        return probability, scores


class Qwen3VLProbability:
    """Load a Qwen LoRA/bridge checkpoint for the upstream HiMe Observer seam."""

    def __init__(
        self, model_path, checkpoint, *, device="cuda", max_frames=8, split_plan_tokens=None
    ):
        from peft import PeftModel
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        if max_frames < 1:
            raise ValueError("max_frames must be positive")
        self.device, self.max_frames = torch.device(device), max_frames
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(
            model_path, local_files_only=True, min_pixels=256 * 28 * 28, max_pixels=256 * 28 * 28
        )
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
        ).to(self.device)
        directory = Path(checkpoint)
        state = torch.load(directory / "training-state.pt", map_location="cpu", weights_only=True)
        saved_split = state["contract"]["split_plan_tokens"]
        if split_plan_tokens is not None and split_plan_tokens != saved_split:
            raise ValueError("checkpoint and requested plan segmentation differ")
        self.model.model.language_model = PeftModel.from_pretrained(
            self.model.model.language_model, str(directory / "adapter")
        )
        self.model.eval()
        self.decision = Qwen3VLRecompute(self.model, len(state["bridge"])).to(self.device).eval()
        with torch.no_grad():
            self.decision.bridge.copy_(state["bridge"].to(self.device))
        self.scorer = CachedQwenCandidateScorer(
            self.model,
            self.processor,
            self.decision,
            device=self.device,
            split_plan_tokens=saved_split,
            capacity=2 * max_frames + 2,
        )
        self._lock = threading.Lock()

    def __call__(self, image_paths: list[str], plan: str) -> float:
        frames = [Path(path).read_bytes() for path in image_paths[-self.max_frames :]]
        with self._lock, torch.no_grad():
            probability, _ = self.scorer(frames, plan)
        return probability

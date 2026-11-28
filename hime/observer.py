"""HiMe ObserverAgent-compatible wrapper around a binary decision probability."""

from __future__ import annotations

import json
import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Callable

import torch
from transformers import AutoTokenizer, InternVLForConditionalGeneration

from jev_kv.hime.encoding import encode_frames, encode_plan, encode_suffix, vision_size
from jev_kv.training.recompute import RecomputeDecision


@dataclass
class ObserverResult:
    status: str
    raw_xml: str


class DecisionObserver:
    """Implements ``run(image_paths, plan_list, max_tokens)`` used by HiMe."""

    def __init__(
        self,
        probability: Callable[[list[str], str], float],
        threshold: float = 0.5,
        *,
        max_frames: int | None = None,
        trace_path: Path | None = None,
    ):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        if max_frames is not None and max_frames < 1:
            raise ValueError("max_frames must be positive")
        self.probability = probability
        self.threshold = threshold
        self.max_frames = max_frames
        self.trace_path = trace_path
        self._trace_lock = threading.Lock()

    def run(self, image_paths: list[str], plan_list: str, max_tokens: int = 512) -> ObserverResult:
        del max_tokens  # Interface compatibility; this head does not decode tokens.
        if not image_paths or not plan_list.strip():
            raise ValueError("the observer needs images and a plan")
        frames = image_paths[-self.max_frames :] if self.max_frames else image_paths
        p_done = float(self.probability(frames, plan_list))
        if not math.isfinite(p_done) or not 0.0 <= p_done <= 1.0:
            raise ValueError("decision probability must be finite and in [0, 1]")
        status = "done" if p_done >= self.threshold else "not_done"
        if self.trace_path is not None:
            record = {
                "timestamp": time.time(),
                "plan_list": plan_list,
                "image_paths": frames,
                "prob_done": p_done,
                "predicted_status": status,
            }
            with self._trace_lock:
                self.trace_path.parent.mkdir(parents=True, exist_ok=True)
                with self.trace_path.open("a", encoding="utf-8") as output:
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
        return ObserverResult(
            status, f"<status>{status}</status><prob_done>{p_done:.8f}</prob_done>"
        )


class CachedRecompute:
    """Reuse image embeddings and prefix-conditioned canonical KV across requests."""

    def __init__(
        self, decision, plan_encoder, frame_encoder, suffix, *, capacity: int, split_plan_tokens=0
    ):
        if capacity < 1:
            raise ValueError("cache capacity must be positive")
        if split_plan_tokens < 0:
            raise ValueError("split_plan_tokens must be non-negative")
        self.decision = decision
        self.plan_encoder = plan_encoder
        self.frame_encoder = frame_encoder
        self.suffix = suffix
        self.capacity = capacity
        self.split_plan_tokens = split_plan_tokens
        self.plan = None
        self.prefix = None
        self.plan_block = None
        self.latest_key = None
        self.frames = OrderedDict()
        self.blocks = OrderedDict()

    def _put(self, cache, key, value):
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > self.capacity:
            cache.popitem(last=False)

    def __call__(self, image_bytes: list[bytes], plan: str):
        if not image_bytes or len(image_bytes) > self.capacity:
            raise ValueError("frame count must be between 1 and cache capacity")
        if plan != self.plan:
            self.latest_key = None
            plan_embeds = self.plan_encoder(plan)
            if self.split_plan_tokens:
                if self.split_plan_tokens >= len(plan_embeds):
                    raise ValueError("split_plan_tokens must leave a nonempty plan block")
                prefix = plan_embeds[: self.split_plan_tokens]
                plan_tail = plan_embeds[self.split_plan_tokens :]
            else:
                prefix, plan_tail = plan_embeds, None
            self.prefix = self.decision.encode_prefix(prefix)
            self.plan_block = (
                self.decision.encode_block(self.prefix, plan_tail)
                if plan_tail is not None
                else None
            )
            self.plan = plan
            self.blocks.clear()

        keys = [sha256(content).digest() for content in image_bytes]
        for key in keys:
            if key in self.frames:
                self.frames.move_to_end(key)
        missing = {key: data for key, data in zip(keys, image_bytes) if key not in self.frames}
        if missing:
            features = self.frame_encoder(list(missing.values()))
            if len(features) != len(missing):
                raise ValueError("frame encoder returned an unexpected number of embeddings")
            for key, feature in zip(missing, features):
                self._put(self.frames, key, feature)

        frame_values = []
        for key in keys:
            self.frames.move_to_end(key)
            frame_values.append(self.frames[key])
        blocks = [] if self.plan_block is None else [self.plan_block]
        for key, frame in zip(keys[:-1], frame_values[:-1]):
            if key not in self.blocks:
                self._put(self.blocks, key, self.decision.encode_block(self.prefix, frame))
            self.blocks.move_to_end(key)
            blocks.append(self.blocks[key])
        live = torch.cat((frame_values[-1], self.suffix))
        logits = self.decision.decide_cached(self.prefix, blocks, live)
        self.latest_key = keys[-1]
        return logits

    def prepare_latest(self):
        """Pre-encode the previous live frame for a possible next window."""
        key = self.latest_key
        if key is None or key not in self.frames:
            raise ValueError("a successful previous window with a cached latest frame is required")
        self.frames.move_to_end(key)
        if key in self.blocks:
            self.blocks.move_to_end(key)
            return False
        self._put(self.blocks, key, self.decision.encode_block(self.prefix, self.frames[key]))
        return True


def _decision_from_state(vlm, state, device):
    """Restore the training-time parameter dtypes alongside the frozen VLM backbone."""
    decision = RecomputeDecision(
        vlm.model.language_model,
        vlm.config.text_config.hidden_size,
        len(state["bridge"]),
    ).to(device=device)
    with torch.no_grad():
        decision.bridge.copy_(state["bridge"].to(device))
    decision.head.load_state_dict(state["head"])
    return decision.eval()


class InternVLProbability:
    """Load a trained bridge/head and score a HiMe frame window."""

    def __init__(
        self,
        model_path: str,
        checkpoint: str,
        *,
        device: str = "cuda",
        max_frames=8,
        split_plan_tokens=None,
    ):
        if max_frames < 1:
            raise ValueError("max_frames must be positive")
        self.device = torch.device(device)
        self.max_frames = max_frames
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.vlm = (
            InternVLForConditionalGeneration.from_pretrained(
                model_path, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
            )
            .to(self.device)
            .eval()
        )
        checkpoint_path = Path(checkpoint)
        if checkpoint_path.is_dir():
            from peft import PeftModel

            self.vlm.model.language_model = PeftModel.from_pretrained(
                self.vlm.model.language_model, str(checkpoint_path / "adapter")
            )
            checkpoint_path = checkpoint_path / "training-state.pt"
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if state.get("vision_image_size") != list(vision_size(self.vlm)):
            raise ValueError(
                "checkpoint vision size is missing or does not match the current model"
            )
        saved_split = state.get("split_plan_tokens", 0)
        if split_plan_tokens is not None and split_plan_tokens != saved_split:
            raise ValueError("checkpoint and requested plan segmentation differ")
        self.split_plan_tokens = saved_split
        self.decision = _decision_from_state(self.vlm, state, self.device)
        with torch.no_grad():
            suffix = encode_suffix(self.vlm, self.tokenizer, device=self.device)
        self._cache = CachedRecompute(
            self.decision,
            lambda plan: encode_plan(self.vlm, self.tokenizer, plan, device=self.device),
            lambda images: encode_frames(self.vlm, self.tokenizer, images, device=self.device),
            suffix,
            capacity=2 * max_frames,
            split_plan_tokens=self.split_plan_tokens,
        )
        # The current attention backend uses process-global mode state.
        self._lock = threading.Lock()

    def __call__(self, image_paths: list[str], plan_list: str) -> float:
        frames = [Path(path).read_bytes() for path in image_paths[-self.max_frames :]]
        with self._lock, torch.no_grad():
            logits = self._cache(frames, plan_list)
            return float(logits.float().softmax(-1)[1])

    def prepare_latest(self):
        """Schedule separately from scoring; invalidated when the plan changes."""
        with self._lock, torch.no_grad():
            return self._cache.prepare_latest()

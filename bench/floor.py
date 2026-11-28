"""P0-1: the floor of one platform. Vision encoder at 448/224, LM prefill over a grid of
(query tokens, cached tokens), and whether an explicit boolean SDPA mask costs more than the
built-in causal path (GQA + bool mask may fall back to the math kernel). ``--set vision=trt``
adds the TensorRT vision engines and their error against torch."""

from __future__ import annotations

import torch

from jev_kv.registry import register
from jev_kv.runtime.sequence import synthetic_frame
from jev_kv.timing import time_cuda


def _random_cache(judge, n_kv: int):
    if n_kv == 0:
        return None
    emb = torch.randn(n_kv, judge.hidden, device=judge.device, dtype=judge.m.dtype) * 0.02
    _, cache = judge.forward(emb, torch.arange(n_kv, device=judge.device))
    return cache


@register("bench", "floor")
def run(judge, cfg, opts: dict) -> dict:
    iters = opts["iters"]
    dev = judge.device
    out: dict = {"vit_ms": {}, "lm_ms": {}, "mask_ms": {}}

    for size in (448, 224):
        img = synthetic_frame(size, 0)
        out["vit_ms"][str(size)] = time_cuda(lambda: judge.image_embeds(img), iters=iters).as_dict()
    if opts.get("vision") == "trt":
        from jev_kv.runtime.trt import compile_vision

        refs = {s: judge.image_embeds(synthetic_frame(s, 0)).float() for s in (448, 224)}
        out["vit_trt_build_ms"] = time_cuda(
            lambda: compile_vision(judge), warmup=0, iters=1
        ).mean_ms
        out["vit_trt_ms"], out["vit_trt_rel_err"] = {}, {}
        for size in (448, 224):
            img = synthetic_frame(size, 0)
            emb = judge.image_embeds(img).float()
            out["vit_trt_rel_err"][str(size)] = float((emb - refs[size]).norm() / refs[size].norm())
            out["vit_trt_ms"][str(size)] = time_cuda(
                lambda: judge.image_embeds(img), iters=iters
            ).as_dict()

    for n_kv in opts.get("n_kv", [0, 1024, 2600, 5100]):
        cache = _random_cache(judge, n_kv)
        for n_q in opts.get("n_q", [128, 256, 512]):
            emb = torch.randn(n_q, judge.hidden, device=dev, dtype=judge.m.dtype) * 0.02
            pos = torch.arange(n_kv, n_kv + n_q, device=dev)

            def step():
                judge.forward(emb, pos, cache)
                if cache is not None:
                    cache.crop(n_kv)

            out["lm_ms"][f"q{n_q}_kv{n_kv}"] = time_cuda(step, iters=iters).as_dict()

    n_kv, n_q = 2600, 382
    cache = _random_cache(judge, n_kv)
    emb = torch.randn(n_q, judge.hidden, device=dev, dtype=judge.m.dtype) * 0.02
    pos = torch.arange(n_kv, n_kv + n_q, device=dev)
    all_pos = torch.arange(n_kv + n_q, device=dev)
    mask = all_pos[None, :] <= pos[:, None]

    def with_mask(m):
        def step():
            judge.forward(emb, pos, cache, m)
            cache.crop(n_kv)

        return step

    out["mask_ms"]["builtin_causal"] = time_cuda(with_mask(None), iters=iters).as_dict()
    out["mask_ms"]["bool_4d"] = time_cuda(with_mask(mask), iters=iters).as_dict()
    return out

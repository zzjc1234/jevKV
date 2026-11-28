"""TensorRT engines through torch-tensorrt (Jetson: JetPack's TensorRT 10.3).

Engines are built for one static input shape each and cached under ``.cache/trt`` keyed by
model revision, shape and precision, so a bench pays the build once per platform.
"""

from __future__ import annotations

import copy
from pathlib import Path

import torch

from jev_kv.model import Judge


def _engine_path(cache_dir: Path, name: str, judge: Judge, shape: tuple[int, ...], prec) -> Path:
    tag = f"{name}_{judge.revision[:8]}_{'x'.join(map(str, shape))}_{str(prec).split('.')[-1]}"
    return cache_dir / f"{tag}.pt2"


def compile_module(
    module: torch.nn.Module,
    example: torch.Tensor,
    *,
    judge: Judge,
    name: str,
    precision=torch.float16,
    cache_dir: Path = Path(".cache/trt"),
) -> torch.nn.Module:
    """Return a TensorRT-backed module for ``module`` at the shape of ``example``."""
    import torch_tensorrt

    path = _engine_path(cache_dir, name, judge, tuple(example.shape), precision)
    if path.exists():
        return torch_tensorrt.load(str(path)).module()
    cache_dir.mkdir(parents=True, exist_ok=True)
    example = example.to(precision)
    # A copy: the module's weights are shared with the torch path, which stays in bf16.
    exported = torch.export.export(copy.deepcopy(module).to(precision), (example,))
    engine = torch_tensorrt.dynamo.compile(
        exported,
        inputs=[example],
        enabled_precisions={precision},
        use_explicit_typing=False,
        truncate_double=True,
    )
    torch_tensorrt.save(engine, str(path), inputs=[example])
    return engine


def compile_vision(judge: Judge, sizes=(448, 224), **kw) -> None:
    """Replace the torch vision pipeline with a TensorRT engine per input size."""
    for s in sizes:
        example = torch.zeros(1, 3, s, s, device=judge.device, dtype=judge.m.dtype)
        judge.vision_engines[s] = compile_module(
            judge.vision, example, judge=judge, name="vit", **kw
        )

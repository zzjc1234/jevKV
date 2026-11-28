"""CUDA-event timing with warm-up and percentile summaries."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Callable

import torch


@dataclass
class Stats:
    n: int
    mean_ms: float
    p50_ms: float
    p90_ms: float
    p99_ms: float
    max_ms: float

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def summarize(samples_ms: list[float]) -> Stats:
    s = sorted(samples_ms)
    n = len(s)

    def pct(p: float) -> float:
        return s[min(n - 1, int(round(p * (n - 1))))]

    return Stats(n, statistics.fmean(s), pct(0.5), pct(0.9), pct(0.99), s[-1])


def time_cuda(fn: Callable[[], object], *, warmup: int = 5, iters: int = 50) -> Stats:
    """Time ``fn`` on the current CUDA stream; each sample is one call."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return summarize(samples)

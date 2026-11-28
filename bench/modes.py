"""Event path, state update and pool change per runtime mode, plus fidelity against full
prefill on the same content (top-1 agreement, KL, max logit difference).

``--set engine=graph`` runs every event through the CUDA-graph engine instead of eager."""

from __future__ import annotations

import torch

from jev_kv import layout
from jev_kv.registry import get, register
from jev_kv.runtime.engine import GraphEngine
from jev_kv.runtime.sequence import materialize
from jev_kv.timing import time_cuda


def fidelity(ref: torch.Tensor, other: torch.Tensor) -> dict:
    p = torch.log_softmax(ref.float(), -1)
    q = torch.log_softmax(other.float(), -1)
    return {
        "top1_agree": bool(ref.argmax() == other.argmax()),
        "kl_ref_other": float((p.exp() * (p - q)).sum()),
        "max_abs_logit_diff": float((ref.float() - other.float()).abs().max()),
    }


def _time_once(fn) -> float:
    return time_cuda(fn, warmup=0, iters=1).mean_ms


@register("bench", "modes")
def run(judge, cfg, opts: dict) -> dict:
    iters = opts["iters"]
    seed = opts.get("seed", 0)
    use_graph = opts.get("engine", "eager") == "graph"
    out = {}
    layouts = {"prefix": layout.mode_p(cfg), "block": layout.mode_b(cfg)}
    parts = {name: materialize(judge, lay, seed=seed) for name, lay in layouts.items()}
    refs = {name: get("mode", "full")(judge, p).event() for name, p in parts.items()}

    for name in opts.get("modes", ["full", "prefix", "block"]):
        cls = get("mode", name)
        lay = "block" if name == "block" else "prefix"
        kwargs = {"k": cfg.bridge_k} if name == "block" else {}
        mode = cls(judge, parts[lay], **kwargs)
        r = {"layout": lay, "engine": "graph" if use_graph else "eager"}
        if use_graph:
            mode.engine = GraphEngine.for_mode(mode)
            r["static_cache_len"] = mode.engine.max_len
        r["prepare_ms"] = _time_once(mode.prepare)
        if use_graph:
            r["graph_capture_ms"] = _time_once(mode.engine.capture)
        r["event_tokens"] = mode.query_tokens()
        r["event_ms"] = time_cuda(mode.event, iters=iters).as_dict()
        r["fidelity_vs_full"] = fidelity(refs[lay], mode.event())
        r["state_update_tokens"] = mode.state_update(0)
        r["state_update_ms"] = time_cuda(lambda: mode.state_update(0), iters=iters).as_dict()
        r["pool_change_tokens"] = mode.pool_change(0)
        r["pool_change_ms"] = time_cuda(lambda: mode.pool_change(0), iters=iters).as_dict()
        r["context_tokens"] = mode.n_ctx
        out[name] = r
    return {"modes": out}

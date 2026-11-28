"""P0-3: survivor error after frame eviction in Mode P.

When the oldest frame leaves the window, the surviving frames' KV was computed attending to
it. Re-rotating the survivors to their new positions (cheap) is compared with recomputing
the window (exact) on the event logits."""

from __future__ import annotations

import torch

from jev_kv import kv, layout
from jev_kv.bench.modes import fidelity
from jev_kv.registry import register
from jev_kv.runtime.sequence import materialize, offsets, synthetic_frame


def _arange(start, n, dev):
    return torch.arange(start, start + n, device=dev)


@register("bench", "survivor")
def run(judge, cfg, opts: dict) -> dict:
    dev = judge.device
    lay = layout.mode_p(cfg)
    per_seed = []
    for seed in range(opts.get("seeds", 5)):
        parts = materialize(judge, lay, seed=seed)
        pos = offsets(parts)
        f_old = [i for i, p in enumerate(parts) if p.seg.role == "F"][: cfg.old_frames]
        n_head = pos[f_old[0]]  # tokens before the window
        old_tok = cfg.old_frame_tokens

        # Context up to and including the old frames, as one causal prefix.
        emb = torch.cat([p.embeds for p in parts[: f_old[-1] + 1]])
        _, cache = judge.forward(emb, _arange(0, emb.shape[0], dev))
        head = kv.from_cache(cache, 0, n_head, 0)
        survivors = [kv.from_cache(cache, pos[i], pos[i] + old_tok, pos[i]) for i in f_old[1:]]

        # The previous newest frame joins the window at 224; a new frame arrives at 448.
        prev_224 = judge.image_embeds(synthetic_frame(224, seed * 1000 + f_old[-1] + 1))
        new_448 = judge.image_embeds(synthetic_frame(448, seed * 1000 + 99))
        readout = parts[-1].embeds
        n_surv = n_head + old_tok * len(survivors)
        live = torch.cat([new_448, readout])
        live_pos = _arange(n_surv + old_tok, live.shape[0], dev)

        def event(c):
            logits, _ = judge.forward(live, live_pos, c)
            return logits

        # (a) rotate survivors back by one frame, append the demoted frame causally.
        shifted = [kv.rotate(b, b.pos0 - old_tok, judge.rotary) for b in survivors]
        c_rot = kv.assemble([head] + shifted)
        judge.forward(prev_224, _arange(n_surv, old_tok, dev), c_rot)
        # (b) recompute the whole window after eviction.
        c_ref = kv.assemble([head])
        win = torch.cat([parts[i].embeds for i in f_old[1:]] + [prev_224])
        judge.forward(win, _arange(n_head, win.shape[0], dev), c_ref)

        per_seed.append(fidelity(event(c_ref), event(c_rot)))

    keys = per_seed[0].keys()
    summary = {k: sum(float(r[k]) for r in per_seed) / len(per_seed) for k in keys}
    return {"per_seed": per_seed, "mean": summary}

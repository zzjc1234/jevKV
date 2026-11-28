"""``jev-kv``: list plugins and run measurement benches."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from jev_kv import registry, results
from jev_kv.layout import LayoutConfig


def _parse_set(items: list[str]) -> dict:
    out = {}
    for item in items:
        key, _, value = item.partition("=")
        try:
            out[key] = json.loads(value)
        except json.JSONDecodeError:
            out[key] = value
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="jev-kv")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list registered modes and benches")
    run = sub.add_parser("bench", help="run one bench and write results/<bench>/<time>.json")
    run.add_argument("bench", help=f"one of: {', '.join(registry.names('bench'))}")
    run.add_argument("--model", default="OpenGVLab/InternVL3-1B-hf")
    run.add_argument("--out", type=Path, default=Path("results"))
    run.add_argument("--iters", type=int, default=50)
    run.add_argument(
        "--set",
        nargs="*",
        action="extend",
        default=[],
        metavar="KEY=VALUE",
        help="override LayoutConfig fields or bench options",
    )
    args = ap.parse_args(argv)

    if args.cmd == "list":
        for kind in registry.KINDS:
            print(f"{kind}: {', '.join(registry.names(kind))}")
        return 0

    overrides = _parse_set(args.set)
    layout_fields = {f.name for f in dataclasses.fields(LayoutConfig)}
    cfg = LayoutConfig(**{k: v for k, v in overrides.items() if k in layout_fields})
    opts = {k: v for k, v in overrides.items() if k not in layout_fields}
    opts["iters"] = args.iters

    from jev_kv.model import load

    model = load(args.model)
    bench = registry.get("bench", args.bench)
    payload = bench(model, cfg, opts)
    payload["layout"] = dataclasses.asdict(cfg)
    payload["opts"] = opts
    payload["model"] = {"id": model.model_id, "revision": model.revision}
    path = results.write(args.bench, payload, args.out)
    print(path)
    return 0

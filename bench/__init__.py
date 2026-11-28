"""Measurement benches (paper Table 4 / plan P0-1, P0-3), registered as ``bench`` plugins.

A bench is ``run(judge, cfg: LayoutConfig, opts: dict) -> dict``; the CLI writes the dict
to ``results/<bench>/<time>.json`` together with the environment.
"""

from jev_kv.bench import floor, modes, survivor  # noqa: F401  (registration on import)

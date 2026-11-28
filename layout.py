"""Sequence layout of one judgement request and its token accounting.

Roles (paper §3): P instruction, E experience pool, W world-state chunks, F frame window,
R readout suffix. Defaults reproduce the counts used in paper.md §4 (Mode P event = 286,
Mode B event = 382 at K = 8 over 12 blocks).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Segment:
    role: str  # "P" | "E" | "W" | "F" | "R"
    n_tokens: int
    is_image: bool = False


@dataclass
class LayoutConfig:
    instruction_tokens: int = 400
    pool_size: int = 16  # experiences carried as prefix (Mode P)
    routed: int = 5  # experiences assembled at the event (Mode B)
    exp_tokens: int = 200
    state_chunks: int = 4
    chunk_tokens: int = 250
    old_frames: int = 3
    old_frame_tokens: int = 64  # 224x224
    new_frame_tokens: int = 256  # 448x448
    readout_tokens: int = 30
    bridge_k: int = 8


@dataclass
class Layout:
    cfg: LayoutConfig
    segments: list[Segment] = field(default_factory=list)

    @classmethod
    def build(cls, cfg: LayoutConfig, *, n_exp: int) -> "Layout":
        c = cfg
        segs = [Segment("P", c.instruction_tokens)]
        segs += [Segment("E", c.exp_tokens) for _ in range(n_exp)]
        segs += [Segment("W", c.chunk_tokens) for _ in range(c.state_chunks)]
        segs += [Segment("F", c.old_frame_tokens, True) for _ in range(c.old_frames)]
        segs += [Segment("F", c.new_frame_tokens, True), Segment("R", c.readout_tokens)]
        return cls(cfg, segs)

    @property
    def blocks(self) -> list[Segment]:
        """Independently cached blocks (Mode B): everything except P, the newest frame and R."""
        return self.segments[1:-2]

    @property
    def total(self) -> int:
        return sum(s.n_tokens for s in self.segments)


def mode_p(cfg: LayoutConfig) -> Layout:
    return Layout.build(cfg, n_exp=cfg.pool_size)


def mode_b(cfg: LayoutConfig) -> Layout:
    return Layout.build(cfg, n_exp=cfg.routed)


def event_tokens(cfg: LayoutConfig, mode: str) -> int:
    """Tokens that pass through the language model at the event."""
    live = cfg.new_frame_tokens + cfg.readout_tokens
    if mode == "P":
        return live
    if mode == "B":
        return live + cfg.bridge_k * len(mode_b(cfg).blocks)
    if mode == "full":
        return mode_p(cfg).total
    raise ValueError(mode)


def state_update_tokens(cfg: LayoutConfig, mode: str) -> int:
    """Tokens re-encoded, off the critical path, when one world-state chunk changes."""
    if mode == "P":  # causal attention: the chunk and everything after it
        return cfg.state_chunks * cfg.chunk_tokens + frame_window_tokens(cfg)
    if mode == "B":
        return cfg.chunk_tokens
    raise ValueError(mode)


def pool_change_tokens(cfg: LayoutConfig, mode: str) -> int:
    """Tokens re-encoded when the experience pool changes."""
    if mode == "P":
        return (
            cfg.pool_size * cfg.exp_tokens
            + cfg.state_chunks * cfg.chunk_tokens
            + frame_window_tokens(cfg)
        )
    if mode == "B":  # only new experiences are encoded; assume one replaced
        return cfg.exp_tokens
    raise ValueError(mode)


def frame_window_tokens(cfg: LayoutConfig) -> int:
    return cfg.old_frames * cfg.old_frame_tokens + cfg.new_frame_tokens

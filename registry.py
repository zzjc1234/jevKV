"""Plugin registry.

Plugins are modules exposed through the ``jev_kv.plugins`` entry-point group; importing
such a module registers its components with ``@register(kind, name)``. Built-in plugins
use the same group (see pyproject.toml), so the core never imports them directly.
"""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import entry_points
from typing import Callable, TypeVar

T = TypeVar("T")

KINDS = ("mode", "bench")
_REGISTRY: dict[str, dict[str, object]] = {kind: {} for kind in KINDS}
_loaded = False


def register(kind: str, name: str) -> Callable[[T], T]:
    if kind not in _REGISTRY:
        raise ValueError(f"unknown plugin kind {kind!r}; expected one of {KINDS}")

    def deco(obj: T) -> T:
        if name in _REGISTRY[kind]:
            raise ValueError(f"{kind} {name!r} registered twice")
        _REGISTRY[kind][name] = obj
        return obj

    return deco


def load_plugins() -> None:
    global _loaded
    if _loaded:
        return
    for ep in entry_points(group="jev_kv.plugins"):
        import_module(ep.value)
    _loaded = True


def get(kind: str, name: str):
    load_plugins()
    try:
        return _REGISTRY[kind][name]
    except KeyError:
        raise KeyError(f"no {kind} named {name!r}; available: {names(kind)}") from None


def names(kind: str) -> list[str]:
    load_plugins()
    return sorted(_REGISTRY[kind])

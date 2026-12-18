"""Extensible registry for neuron identification methods.

Any identification algorithm conforming to the ``IdentifierFn`` signature can
register itself via ``register_method(name, fn, description=...)`` and then be
invoked through ``identify(method, atlas, positions, colors, known=...)``.
"""

from collections.abc import Callable
from typing import Any

from .orientation import WormOrientation
from .types import FloatArray, IdResult

IdentifierFn = Callable[..., IdResult]

_REGISTRY: dict[str, IdentifierFn] = {}
_DESCRIPTIONS: dict[str, str] = {}


def register_method(name: str, fn: IdentifierFn, *, description: str = "") -> None:
    """Register an identification method under ``name``."""
    if not name or not name.strip():
        raise ValueError("method name must be a non-empty string")
    _REGISTRY[name] = fn
    if description:
        _DESCRIPTIONS[name] = description
    else:
        _DESCRIPTIONS.pop(name, None)


def list_methods() -> tuple[str, ...]:
    """Return the names of all registered identification methods."""
    return tuple(_REGISTRY.keys())


def get_method_description(name: str) -> str:
    """Return the registered description for ``name`` (or empty string)."""
    get_method(name)
    return _DESCRIPTIONS.get(name, "")


def get_method(name: str) -> IdentifierFn:
    """Look up a registered identification method by name."""
    if name not in _REGISTRY:
        available = ", ".join(_REGISTRY) or "<none>"
        raise ValueError(f"unknown neuron ID method {name!r}; available: {available}")
    return _REGISTRY[name]


def identify(
    method: str,
    atlas: Any,  # pyright: ignore[reportExplicitAny]
    positions: FloatArray,
    colors: FloatArray | None = None,
    known: dict[int, str] | None = None,
    orientation: WormOrientation | None = None,
    **kwargs: Any,  # pyright: ignore[reportExplicitAny]
) -> IdResult:
    """Run a registered neuron identification method by name.

    Args:
        method: registered method name (e.g. ``"stat_atlas"``, ``"crf_id"``)
        atlas: atlas object or dict accepted by the chosen method
        positions: ``(N, 3)`` neuron positions in physical units (e.g. microns)
        colors: optional ``(N, C)`` neuron colours
        known: optional ``{neuron_index: atlas_name}`` of pinned landmark IDs
        orientation: optional ``WormOrientation`` constraining solver starts
        **kwargs: method-specific keyword arguments
    """
    fn = get_method(method)
    if orientation is not None:
        return fn(atlas, positions, colors, known=known, orientation=orientation, **kwargs)
    return fn(atlas, positions, colors, known=known, **kwargs)

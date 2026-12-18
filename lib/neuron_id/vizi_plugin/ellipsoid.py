"""Axis-aligned ellipsoid ``Roi`` builder for Vizi native annotations.

Adapted from ``vizi-plugin-sdk`` (``examples/peak_roi/python/peak/ellipsoid.py``,
Apache-2.0): four control vertices (center + Z/Y/X semi-axis tips), eighteen
display vertices via the linear compile operator, and twelve rational quadratic
Bezier quarter-arcs with ``ELEMENT_DRAWN``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence

from vizi_plugin_sdk import pb2, roi_pb2

ARC_WEIGHT = math.sqrt(2.0) / 2.0

_TIPS = (
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
)
_RINGS = ((0, 1), (0, 2), (1, 2))
_RING_CORNERS = ((1, 1), (-1, 1), (-1, -1), (1, -1))

# Stay well below Vizi's 32 MiB control-plane message ceiling.
MAX_BATCH_BYTES = 16 * 1024 * 1024


def _signature(axis_i: int, sign_i: int, axis_j: int = -1, sign_j: int = 0) -> tuple[int, int, int]:
    sig = [0, 0, 0]
    sig[axis_i] = sign_i
    if axis_j >= 0:
        sig[axis_j] = sign_j
    return (sig[0], sig[1], sig[2])


def _display_signatures() -> tuple[tuple[int, int, int], ...]:
    sigs = list(_TIPS)
    for axis_i, axis_j in _RINGS:
        for sign_i, sign_j in _RING_CORNERS:
            sigs.append(_signature(axis_i, sign_i, axis_j, sign_j))
    return tuple(sigs)


DISPLAY = _display_signatures()
_INDEX = {sig: idx for idx, sig in enumerate(DISPLAY)}


def _arcs() -> tuple[tuple[int, int, int], ...]:
    arcs: list[tuple[int, int, int]] = []
    for axis_i, axis_j in _RINGS:
        tips = [
            _INDEX[_signature(axis_i, 1)],
            _INDEX[_signature(axis_j, 1)],
            _INDEX[_signature(axis_i, -1)],
            _INDEX[_signature(axis_j, -1)],
        ]
        corners = [
            _INDEX[_signature(axis_i, sign_i, axis_j, sign_j)]
            for sign_i, sign_j in _RING_CORNERS
        ]
        for step in range(4):
            arcs.append((tips[step], tips[(step + 1) % 4], corners[step]))
    return tuple(arcs)


ARCS = _arcs()


def voxel_center(zyx: Sequence[float]) -> tuple[float, float, float]:
    """Convert a ``(z, y, x)`` integer voxel index to Vizi's center coordinate."""
    z, y, x = (float(v) for v in zyx)
    return (z + 0.5, y + 0.5, x + 0.5)


def ellipsoid(
    center_zyx: Sequence[float],
    extents_zyx: Sequence[float],
    *,
    attrs: dict[str, str] | None = None,
) -> roi_pb2.Roi:
    """Build an axis-aligned timeless ``ellipsoid`` ROI in ZYX voxel coordinates."""
    center = tuple(float(v) for v in center_zyx)
    extents = tuple(float(v) for v in extents_zyx)
    if len(center) != 3 or len(extents) != 3:
        raise ValueError("center_zyx and extents_zyx must be 3-element ZYX sequences")
    if any(not math.isfinite(v) for v in center + extents):
        raise ValueError("center_zyx and extents_zyx must be finite")
    if any(v <= 0.0 for v in extents):
        raise ValueError("extents_zyx must be strictly positive")

    roi = roi_pb2.Roi(type_name="ellipsoid", root=0)
    if attrs:
        for k, v in attrs.items():
            roi.attrs[str(k)] = str(v)

    semi_axes = (
        (extents[0], 0.0, 0.0),
        (0.0, extents[1], 0.0),
        (0.0, 0.0, extents[2]),
    )
    for offset in ((0.0, 0.0, 0.0),) + semi_axes:
        vertex = roi.vertices.add()
        vertex.position.z = center[0] + offset[0]
        vertex.position.y = center[1] + offset[1]
        vertex.position.x = center[2] + offset[2]

    roi.compile.num_display = len(DISPLAY)
    roi.compile.controls.extend((0, 1, 2, 3))
    for row, (alpha, beta, gamma) in enumerate(DISPLAY):
        coeffs = (1 - alpha - beta - gamma, alpha, beta, gamma)
        for col, coeff in enumerate(coeffs):
            if coeff:
                roi.compile.triplets.add(
                    display_vertex=row,
                    control=col,
                    coeff=float(coeff),
                )

    for source, target, control in ARCS:
        roi.edges.add(
            source=source,
            target=target,
            control=control,
            weight=ARC_WEIGHT,
            role=roi_pb2.ElementRole.ELEMENT_DRAWN,
        )

    return roi


def compile_display(roi: roi_pb2.Roi) -> list[tuple[float, float, float]]:
    """Evaluate a linear compile operator offline (for unit tests)."""
    positions = [[0.0, 0.0, 0.0] for _ in range(roi.compile.num_display)]
    controls = list(roi.compile.controls)
    for triplet in roi.compile.triplets:
        v = roi.vertices[controls[triplet.control]].position
        row = positions[triplet.display_vertex]
        row[0] += triplet.coeff * v.z
        row[1] += triplet.coeff * v.y
        row[2] += triplet.coeff * v.x
    return [(r[0], r[1], r[2]) for r in positions]


def batches(
    contributions: Iterable[pb2.RoiContribution],
    max_bytes: int = MAX_BATCH_BYTES,
) -> Iterator[list[pb2.RoiContribution]]:
    """Group ``RoiContribution`` messages so each batch stays below ``max_bytes``."""
    batch: list[pb2.RoiContribution] = []
    size = 0
    for item in contributions:
        item_size = item.ByteSize() + 16
        if batch and size + item_size > max_bytes:
            yield batch
            batch = []
            size = 0
        batch.append(item)
        size += item_size
    if batch:
        yield batch

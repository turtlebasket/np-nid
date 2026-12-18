"""High-level data types and top-level functions for scan-to-ID workflows.

Shared by both the Python SDK (``import neuron_id``) and the ``nid`` CLI.
"""

from __future__ import annotations

import csv
import io
import json
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .atlas import DEFAULT_ATLAS, Atlas, load_any_atlas, resolve_atlas_path
from .composite_tiff import (
    ZStack,
    detect_neurons,
    load_composite_tiff,
    read_colors,
    select_head,
)
from .histmatch import MatchOn, load_reference_histogram, match_histogram
from .orientation import NoseDirection, VncOrientation, WormOrientation
from .preprocess import (
    calibrate_colors_to_atlas,
    detect_head_nuclei,
    load_scan_metadata,
)
from .registry import identify
from .split_channels import load_split_channels
from .types import ARTIFACT, FloatArray, IdResult, IntArray

# False/None: off; True: the bundled reference; else a reference histogram or file.
HistMatch = bool | FloatArray | str | PathLike[str] | None

POINT_CLOUD_SUFFIXES = frozenset({".csv", ".tsv", ".npz", ".npy", ".json"})
TIFF_SUFFIXES = frozenset({".tif", ".tiff"})


@dataclass
class Scan:
    """Normalized microscope image stack and detected head nuclei ready for ID."""

    source: Path
    kind: Literal["composite_tiff", "split_channels", "in_memory"]
    stack: ZStack  # (Z, C, Y, X) float32 ordered R, G, B[, W]
    zyx: IntArray  # (N, 3) full-scan voxel indices (z, y, x) of head nuclei
    positions_um: FloatArray  # (N, 3) standardized (x, y, z) microns
    colors: FloatArray  # (N, C) colors calibrated to atlas scale
    nose: NoseDirection | None = None
    vnc: VncOrientation | None = None
    x_range: tuple[int, int] | None = None


@dataclass(frozen=True)
class Pin:
    """A known neuron landmark specified in scan voxel coordinates ``(x, y, z)``."""

    x: float
    y: float
    z: float
    name: str


PinLike = Pin | tuple[float, float, float, str]


@dataclass
class ScanResult:
    """Whole-brain neuron identification result paired with its source ``Scan``."""

    scan: Scan
    method: str
    atlas: str
    result: IdResult
    orientation: WormOrientation | None = None

    @property
    def ids(self) -> list[str]:
        return self.result.ids

    @property
    def candidates(self) -> list[list[str]]:
        return self.result.candidates

    @property
    def probs(self) -> FloatArray:
        return self.result.probs

    @property
    def cost(self) -> float:
        return self.result.cost


def _coerce_atlas(
    atlas: Atlas | str | PathLike[str],
    bodypart: str = "head",
) -> tuple[Atlas, str]:
    if isinstance(atlas, (str, PathLike)):
        path = resolve_atlas_path(atlas)
        return load_any_atlas(path, bodypart=bodypart), path.name
    return atlas, str(atlas.get("source", "custom")) if isinstance(atlas, dict) else (atlas.source or "custom")


def _hist_matched(stack: ZStack, hist_match: HistMatch, match_on: MatchOn) -> ZStack | None:
    """The stack histogram matched as asked, or ``None`` when matching is off."""
    if hist_match is False or hist_match is None:
        return None
    if isinstance(hist_match, np.ndarray):
        ref = hist_match
    else:
        ref = load_reference_histogram(None if hist_match is True else hist_match, match_on)
    return match_histogram(stack, ref, match_on)


def scan_from_stack(
    stack: ZStack,
    *,
    atlas: Atlas | str | PathLike[str] = DEFAULT_ATLAS,
    bodypart: str = "head",
    source: str | PathLike[str] = "<memory>",
    kind: Literal["composite_tiff", "split_channels", "in_memory"] = "in_memory",
    nose: NoseDirection | None = None,
    vnc: VncOrientation | None = None,
    x_range: tuple[int, int] | None = None,
    detect_channel: Literal["R", "G", "B", "W"] | None = None,
    threshold: float | None = None,
    hist_match: HistMatch = False,
    hist_match_on: MatchOn = "worm",
    warn: Callable[[str], None] | None = None,
) -> Scan:
    """Detect head nuclei and calibrate colours from an in-memory ``ZStack``.

    ``hist_match`` histogram matches the colour channels to a reference
    NeuroPAL image before colours are read (``True``: the bundled reference;
    or a reference histogram / file for ``load_reference_histogram``), counted
    over the worm or the whole volume as ``hist_match_on`` says. Detection uses
    the raw stack; the returned ``Scan.stack`` is the matched one.
    """
    loaded_atlas, _ = _coerce_atlas(atlas, bodypart=bodypart)

    eff_detect_ch = detect_channel
    if eff_detect_ch is None:
        eff_detect_ch = "W" if "W" in stack.channels else stack.channels[0]

    det = detect_neurons(
        stack,
        channel=eff_detect_ch,
        threshold=threshold,
        position_axes="xyz",
    )
    matched = _hist_matched(stack, hist_match, hist_match_on)
    if matched is not None:
        det.colors = read_colors(matched, det.voxels)
        stack = matched

    keep = np.ones(len(det.voxels), dtype=bool)
    if x_range is not None:
        x0, x1 = x_range
        keep &= (det.voxels[:, 2] >= x0) & (det.voxels[:, 2] < x1)
    if nose is not None:
        keep &= select_head(det, stack, loaded_atlas, nose)
    elif x_range is None:
        msg = (
            "neither nose orientation nor x_range was set (and no metadata found); "
            "identifying all detected neurons across the full field of view."
        )
        if warn is not None:
            warn(msg)
        else:
            warnings.warn(msg, UserWarning, stacklevel=2)

    if not keep.any():
        raise ValueError("no head detections remain after head/x_range filtering")

    return Scan(
        source=Path(source),
        kind=kind,
        stack=stack,
        zyx=det.voxels[keep],
        positions_um=det.positions_um[keep],
        colors=calibrate_colors_to_atlas(det.colors[keep], loaded_atlas),
        nose=nose,
        vnc=vnc,
        x_range=x_range,
    )


def load_scan(
    source: str | PathLike[str],
    *,
    atlas: Atlas | str | PathLike[str] = DEFAULT_ATLAS,
    bodypart: str = "head",
    nose: NoseDirection | None = None,
    vnc: VncOrientation | None = None,
    x_range: tuple[int, int] | None = None,
    voxel_size: tuple[float, float, float] | None = None,
    xy_um: float | None = None,
    z_um: float | None = None,
    channel_order: tuple[int, ...] | None = None,
    detect_channel: Literal["R", "G", "B", "W"] | None = None,
    threshold: float | None = None,
    w_threshold: float | None = None,
    hist_match: HistMatch = False,
    hist_match_on: MatchOn = "worm",
    warn: Callable[[str], None] | None = None,
) -> Scan:
    """Load a composite TIFF hyperstack or split-channel scan folder and detect head nuclei.

    Reads ``*_metadata.json`` automatically when present to infer default voxel
    spacing and worm orientation (``nose``, ``vnc``); explicit arguments take
    precedence.

    ``hist_match`` histogram matches the colour channels to a reference
    NeuroPAL image before colours are read (see ``scan_from_stack``).
    """
    input_path = Path(source)
    if not input_path.exists():
        raise FileNotFoundError(f"input path does not exist: {input_path}")

    if input_path.is_file() and input_path.suffix.lower() in POINT_CLOUD_SUFFIXES:
        raise ValueError(
            f"{input_path.name}: pre-detected point-cloud inputs "
            f"({input_path.suffix}) are not yet supported by load_scan/nid. "
            "Pass a composite .tif/.tiff hyperstack or a split-channel scan "
            "folder, or call neuron_id.identify(...) directly with arrays."
        )

    loaded_atlas, _ = _coerce_atlas(atlas, bodypart=bodypart)
    meta = load_scan_metadata(input_path)
    eff_nose: NoseDirection | None = nose or meta.nose_orientation
    eff_vnc: VncOrientation | None = vnc or meta.vnc_orientation

    if input_path.is_dir():
        if voxel_size is not None:
            eff_z_um, eff_xy_um, _ = voxel_size
        else:
            eff_xy_um = xy_um if xy_um is not None else meta.xy_um
            eff_z_um = z_um if z_um is not None else meta.z_um

        scan = load_split_channels(input_path, xy_um=eff_xy_um, z_um=eff_z_um)
        eff_threshold = threshold if threshold is not None else 20.0
        stack = ZStack(
            data=scan.rgbw().transpose(1, 0, 2, 3).astype(np.float32),
            voxel_size_um=scan.spacing_um,
            channels=("R", "G", "B", "W"),
        )
        stack = _hist_matched(stack, hist_match, hist_match_on) or stack
        head_det = detect_head_nuclei(
            scan,
            loaded_atlas,
            nose=eff_nose,
            threshold=eff_threshold,
            w_snr_threshold=w_threshold,
            x_range=x_range,
            color_stack=stack,
        )
        return Scan(
            source=input_path,
            kind="split_channels",
            stack=stack,
            zyx=head_det.zyx,
            positions_um=head_det.positions_um,
            colors=head_det.colors,
            nose=eff_nose,
            vnc=eff_vnc,
            x_range=x_range,
        )

    if input_path.suffix.lower() not in TIFF_SUFFIXES:
        raise ValueError(
            f"unsupported input {input_path.name!r}: expected a .tif/.tiff "
            "composite hyperstack or a split-channel structural scan folder"
        )

    eff_voxel_size: tuple[float, float, float] | None = voxel_size
    if eff_voxel_size is None and (xy_um is not None or z_um is not None):
        eff_xy = xy_um if xy_um is not None else meta.xy_um
        eff_z = z_um if z_um is not None else meta.z_um
        eff_voxel_size = (eff_z, eff_xy, eff_xy)

    stack = load_composite_tiff(
        input_path,
        voxel_size_um=eff_voxel_size,
        channel_order=channel_order,
    )
    return scan_from_stack(
        stack,
        atlas=loaded_atlas,
        bodypart=bodypart,
        source=input_path,
        kind="composite_tiff",
        nose=eff_nose,
        vnc=eff_vnc,
        x_range=x_range,
        detect_channel=detect_channel,
        threshold=threshold,
        hist_match=hist_match,
        hist_match_on=hist_match_on,
        warn=warn,
    )


def resolve_pins(
    scan: Scan,
    pins: Sequence[PinLike] | None,
    *,
    tol_um: float = 3.0,
) -> dict[int, str]:
    """Match ``(x, y, z, name)`` voxel landmarks to nearest detected head nuclei."""
    if not pins:
        return {}
    if len(scan.zyx) == 0:
        raise ValueError("cannot resolve pins on a scan with zero detected nuclei")

    spacing = np.asarray(scan.stack.voxel_size_um, dtype=np.float64)  # (z, y, x)
    det_zyx_um = scan.zyx * spacing
    resolved: dict[int, str] = {}

    for item in pins:
        if isinstance(item, Pin):
            x, y, z, name = item.x, item.y, item.z, item.name
        else:
            x, y, z, name = item
        name = name.strip()
        if not name:
            raise ValueError(f"empty neuron name in pin {item!r}")
        target_zyx_um = np.array([z, y, x], dtype=np.float64) * spacing
        dists = np.linalg.norm(det_zyx_um - target_zyx_um[None, :], axis=1)
        nearest = int(np.argmin(dists))
        if float(dists[nearest]) > tol_um:
            raise ValueError(
                f"pin ({x:g},{y:g},{z:g}={name}): nearest detected nucleus is "
                f"{dists[nearest]:.2f} um away (exceeds tol_um={tol_um:g} um)"
            )
        resolved[nearest] = name
    return resolved


def identify_scan(
    source_or_scan: Scan | str | PathLike[str],
    *,
    method: str = "stat_atlas",
    atlas: Atlas | str | PathLike[str] = DEFAULT_ATLAS,
    bodypart: str = "head",
    orientation: WormOrientation | None = None,
    known: dict[int, str] | None = None,
    pins: Sequence[PinLike] | None = None,
    pin_tol_um: float = 3.0,
    x_range: tuple[int, int] | None = None,
    voxel_size: tuple[float, float, float] | None = None,
    xy_um: float | None = None,
    z_um: float | None = None,
    channel_order: tuple[int, ...] | None = None,
    detect_channel: Literal["R", "G", "B", "W"] | None = None,
    threshold: float | None = None,
    w_threshold: float | None = None,
    hist_match: HistMatch = False,
    hist_match_on: MatchOn = "worm",
    **method_kwargs: Any,  # pyright: ignore[reportExplicitAny]
) -> ScanResult:
    """Run whole-brain neuron identification on a ``Scan`` or microscope scan path.

    Pass an already-loaded ``Scan`` (from ``load_scan``) to compare multiple
    methods or pin configurations without re-reading image files.
    """
    loaded_atlas, atlas_label = _coerce_atlas(atlas, bodypart=bodypart)

    if isinstance(source_or_scan, Scan):
        scan = source_or_scan
    else:
        scan = load_scan(
            source_or_scan,
            atlas=loaded_atlas,
            bodypart=bodypart,
            nose=orientation.nose if orientation is not None else None,
            vnc=orientation.vnc if orientation is not None else None,
            x_range=x_range,
            voxel_size=voxel_size,
            xy_um=xy_um,
            z_um=z_um,
            channel_order=channel_order,
            detect_channel=detect_channel,
            threshold=threshold,
            w_threshold=w_threshold,
            hist_match=hist_match,
            hist_match_on=hist_match_on,
        )

    eff_orientation = orientation
    if eff_orientation is None and (scan.nose is not None or scan.vnc is not None):
        eff_orientation = WormOrientation(nose=scan.nose, vnc=scan.vnc)

    known_map: dict[int, str] = {}
    if known:
        known_map.update(known)
    if pins:
        known_map.update(resolve_pins(scan, pins, tol_um=pin_tol_um))
    eff_known: dict[int, str] | None = known_map or None

    res = identify(
        method,
        loaded_atlas,
        scan.positions_um,
        scan.colors,
        known=eff_known,
        orientation=eff_orientation,
        **method_kwargs,
    )
    return ScanResult(
        scan=scan,
        method=method,
        atlas=atlas_label,
        result=res,
        orientation=eff_orientation,
    )


def match_neurons(
    ids_or_result: Sequence[str] | IdResult | ScanResult,
    queries: Sequence[str],
) -> dict[int, str]:
    """Match requested neuron names/classes against assigned IDs.

    A query matches:
    - an exact neuron name (case-insensitive, e.g. ``AWAL``, ``RID``)
    - bilateral L/R or dorsal/ventral L/R members of a class (e.g. ``AWA`` ->
      ``AWAL``, ``AWAR``; ``CEP`` -> ``CEPDL``, ``CEPDR``, ``CEPVL``, ``CEPVR``)
    """
    if isinstance(ids_or_result, ScanResult):
        ids: Sequence[str] = ids_or_result.result.ids
    elif isinstance(ids_or_result, IdResult):
        ids = ids_or_result.ids
    else:
        ids = ids_or_result

    accepted: set[str] = set()
    for q in queries:
        u = q.strip().upper()
        if not u:
            continue
        for suffix in ("", "L", "R", "DL", "DR", "VL", "VR"):
            accepted.add(u + suffix)

    matched: dict[int, str] = {}
    for i, name in enumerate(ids):
        if name == ARTIFACT:
            continue
        if name.upper() in accepted:
            matched[i] = name
    return matched


def to_records(
    scan_result: ScanResult,
    *,
    top_k: int = 3,
) -> list[dict[str, Any]]:  # pyright: ignore[reportExplicitAny]
    """Convert a ``ScanResult`` into JSON/CSV-friendly per-neuron dictionaries."""
    scan = scan_result.scan
    result = scan_result.result
    records: list[dict[str, Any]] = []
    for i in range(len(result.ids)):
        z, y, x = (int(v) for v in scan.zyx[i])
        n_cands = min(top_k, len(result.candidates[i]))
        cands = [
            {
                "name": result.candidates[i][j],
                "prob": round(float(result.probs[i, j]), 4),
            }
            for j in range(n_cands)
        ]
        records.append(
            {
                "method": scan_result.method,
                "index": i,
                "id": result.ids[i],
                "prob": round(float(result.probs[i, 0]), 4) if result.probs.size else 0.0,
                "x": x,
                "y": y,
                "z": z,
                "x_um": round(float(scan.positions_um[i, 0]), 3),
                "y_um": round(float(scan.positions_um[i, 1]), 3),
                "z_um": round(float(scan.positions_um[i, 2]), 3),
                "candidates": cands,
            }
        )
    return records


def format_table(
    results: ScanResult | Sequence[ScanResult],
    *,
    top_k: int = 3,
    queries: Sequence[str] = (),
    snapshots_by_method: dict[str, Sequence[Path]] | None = None,
) -> str:
    """Format one or more ``ScanResult`` objects as a human-readable text table."""
    runs = [results] if isinstance(results, ScanResult) else list(results)
    if not runs:
        return ""
    first = runs[0]
    scan = first.scan
    vz, vy, vx = scan.stack.voxel_size_um
    orient_parts = []
    if scan.nose:
        orient_parts.append(f"nose={scan.nose}")
    if scan.vnc:
        orient_parts.append(f"vnc={scan.vnc}")
    orient_str = ", ".join(orient_parts) if orient_parts else "unspecified"

    lines = [
        f"Scan: {scan.source} ({scan.kind})",
        (
            f"Atlas: {first.atlas} | Voxel: ({vz:g}, {vy:g}, {vx:g}) um | "
            f"Orientation: {orient_str} | Nuclei: {len(scan.zyx)}"
        ),
    ]

    for sr in runs:
        records = to_records(sr, top_k=top_k)
        n_assigned = sum(1 for r in records if r["id"] != ARTIFACT)
        lines.append("")
        lines.append(
            f"== [{sr.method}] assigned {n_assigned}/{len(records)} neurons "
            f"(cost={sr.cost:.2f})"
        )
        lines.append(
            f"  {'IDX':>4}  {'ID':<10}  {'PROB':>5}  {'X':>5}  {'Y':>5}  {'Z':>3}  TOP CANDIDATES"
        )
        for r in records:
            cand_str = ", ".join(f"{c['name']} {c['prob']:.2f}" for c in r["candidates"])
            lines.append(
                f"  {r['index']:>4}  {r['id']:<10}  {r['prob']:>5.2f}  "
                f"{r['x']:>5}  {r['y']:>5}  {r['z']:>3}  {cand_str}"
            )

        if queries:
            matched = match_neurons(sr, queries)
            snaps = (snapshots_by_method or {}).get(sr.method, ())
            lines.append("")
            lines.append(f"  Z-plane snapshots ({', '.join(queries)}):")
            if matched:
                for idx in sorted(matched, key=lambda i: matched[i]):
                    r = records[idx]
                    cand_str = ", ".join(
                        f"{c['name']} {c['prob']:.2f}" for c in r["candidates"]
                    )
                    lines.append(
                        f"    {r['id']:<8} (x={r['x']}, y={r['y']}, z={r['z']})  [{cand_str}]"
                    )
                for p in snaps:
                    lines.append(f"    saved: {p}")
            else:
                lines.append("    no matching neurons assigned")

    return "\n".join(lines) + "\n"


def format_csv(
    results: ScanResult | Sequence[ScanResult],
    *,
    top_k: int = 3,
) -> str:
    """Format one or more ``ScanResult`` objects as CSV."""
    runs = [results] if isinstance(results, ScanResult) else list(results)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        ["method", "index", "id", "prob", "x", "y", "z", "x_um", "y_um", "z_um", "candidates"]
    )
    for sr in runs:
        for r in to_records(sr, top_k=top_k):
            cand_str = "; ".join(f"{c['name']}:{c['prob']:.4f}" for c in r["candidates"])
            writer.writerow(
                [
                    r["method"],
                    r["index"],
                    r["id"],
                    r["prob"],
                    r["x"],
                    r["y"],
                    r["z"],
                    r["x_um"],
                    r["y_um"],
                    r["z_um"],
                    cand_str,
                ]
            )
    return buf.getvalue()


def format_json(
    results: ScanResult | Sequence[ScanResult],
    *,
    top_k: int = 3,
    snapshots_by_method: dict[str, Sequence[Path]] | None = None,
) -> str:
    """Format one or more ``ScanResult`` objects as structured JSON."""
    runs = [results] if isinstance(results, ScanResult) else list(results)
    if not runs:
        return "{}\n"
    first = runs[0]
    scan = first.scan
    orientation = first.orientation
    payload = {
        "scan": str(scan.source),
        "kind": scan.kind,
        "atlas": first.atlas,
        "voxel_size_um": list(scan.stack.voxel_size_um),
        "orientation": {
            "nose": scan.nose,
            "vnc": scan.vnc,
            "scope_handedness": orientation.scope_handedness if orientation else None,
            "roll_window_deg": (
                orientation.effective_roll_window_deg if orientation else None
            ),
        },
        "n_nuclei": len(scan.zyx),
        "results": {
            sr.method: {
                "cost": float(sr.cost),
                "neurons": to_records(sr, top_k=top_k),
                "snapshots": [
                    str(p) for p in (snapshots_by_method or {}).get(sr.method, ())
                ],
            }
            for sr in runs
        },
    }
    return json.dumps(payload, indent=2) + "\n"


__all__ = [
    "POINT_CLOUD_SUFFIXES",
    "TIFF_SUFFIXES",
    "Pin",
    "PinLike",
    "Scan",
    "ScanResult",
    "format_csv",
    "format_json",
    "format_table",
    "identify_scan",
    "load_scan",
    "match_neurons",
    "resolve_pins",
    "scan_from_stack",
    "to_records",
]

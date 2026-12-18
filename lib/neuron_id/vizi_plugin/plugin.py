"""Vizi plugin for np-nid: identify NeuroPAL neurons on the open image and add annotations.

The manifest is declared in code below; ``scripts/write_manifest.py`` renders
``vizi-plugin.json`` from these declarations. Vizi launches ``np_nid_plugin.py``
at the repository root, which calls :func:`main`.
"""

from __future__ import annotations

import math
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast
from urllib.parse import unquote, urlparse

import numpy as np
from vizi_plugin_sdk import (
    ChannelName,
    CommandContext,
    HostError,
    HostViewState,
    SessionEnded,
    ViewChange,
    command,
    on_view_changed,
    panel,
    panel_opened,
    pb2,
    plugin,
    serve,
)
from vizi_plugin_sdk import widgets as w

import neuron_id as nid
from neuron_id.composite_tiff import _imagej_voxel_size, _lut_channel_order
from neuron_id.orientation import NoseDirection, VncOrientation
from neuron_id.split_channels import DEFAULT_XY_UM, DEFAULT_Z_UM

from . import PLUGIN_ID, PLUGIN_NAME, PLUGIN_VERSION
from .compute import ComputeCancelled, ComputeJob, SharedStack, run_compute
from .ellipsoid import batches, ellipsoid, voxel_center

ORIGIN = f"plugin:{PLUGIN_ID}"
PANEL_ID = "np_nid"
RESULTS_TABLE = "results"

AUTO_OPTION = "auto"
NOSE_OPTIONS = (AUTO_OPTION, "left", "right", "up", "down")
VNC_OPTIONS = (AUTO_OPTION, "up", "down", "other")
METHOD_OPTIONS = tuple(nid.list_methods())
ATLAS_OPTIONS = tuple(spec.alias for spec in nid.list_atlases())

DEFAULT_METHOD = "stat_atlas" if "stat_atlas" in METHOD_OPTIONS else METHOD_OPTIONS[0]
DEFAULT_ATLAS = nid.DEFAULT_ATLAS
DEFAULT_RADIUS_UM = 2.0
MIN_EXTENT_VOX = 0.5

_UNIT_TO_UM: dict[str, float] = {
    "um": 1.0,
    "µm": 1.0,
    "μm": 1.0,
    "micron": 1.0,
    "microns": 1.0,
    "nm": 1e-3,
    "mm": 1e3,
}

plugin(
    PLUGIN_ID,
    name=PLUGIN_NAME,
    version=PLUGIN_VERSION,
    permissions=["data_access", "contribute_rois"],
    subscriptions=["view"],
    min_vizi="1.0.0",
)


def _log(msg: str) -> None:
    print(f"[np-nid] {msg}", file=sys.stderr, flush=True)


# --- Helpers: URI, metadata, channels, spacing, queries ----------------------


def uri_to_local_path(uri: str) -> Path | None:
    """Resolve a Vizi ``dataset_uri`` to an existing local ``Path``, if any."""
    raw = (uri or "").strip()
    if not raw:
        return None
    if raw.startswith("file://"):
        parsed = urlparse(raw)
        path_str = unquote(parsed.path)
        # Windows file:///C:/... leaves a leading slash before the drive letter.
        if len(path_str) >= 3 and path_str[0] == "/" and path_str[2] == ":":
            path_str = path_str[1:]
        p = Path(path_str)
    elif "://" in raw:
        return None
    else:
        p = Path(raw)
    return p if p.exists() else None


def parse_neuron_queries(raw: str) -> list[str]:
    """Parse a comma/whitespace-separated list of neurons of interest."""
    tokens: list[str] = []
    for part in raw.replace(";", ",").split(","):
        for piece in part.split():
            tok = piece.strip()
            if tok:
                tokens.append(tok)
    return tokens


def _tiff_hints(path: Path | None) -> tuple[list[int] | None, tuple[float, float, float] | None]:
    """Inspect a local TIFF header (no pixel read) for ImageJ LUTs and voxel size."""
    if path is None or not path.is_file() or path.suffix.lower() not in (".tif", ".tiff"):
        return None, None
    try:
        import tifffile

        with tifffile.TiffFile(path) as tif:
            ij = tif.imagej_metadata or {}
            luts = ij.get("LUTs")
            order = _lut_channel_order(luts) if luts is not None else None
            voxel = _imagej_voxel_size(tif)
            return order, voxel
    except Exception:  # noqa: BLE001 — header probing is best-effort
        return None, None


def _match_channel_role(name: str) -> str | None:
    """Classify a NeuroPAL channel name into ``'R'``, ``'G'``, ``'B'``, or ``'W'``."""
    low = name.strip().lower()
    if not low:
        return None
    # Check compound laser-filter presets before bare wavelengths (561-700 is Red, 561 is White).
    if "561-700" in low or "mneptune" in low or "cy5" in low or "far-red" in low or "farred" in low:
        return "R"
    if "488-700" in low or "cyofp" in low or "ofp" in low or "gfp" in low:
        return "G"
    if "405" in low or "mtagbfp" in low or "bfp" in low or "dapi" in low:
        return "B"
    if "tagrfp" in low or "pan" in low or "561" in low:
        return "W"

    tokens = {
        tok
        for tok in low.replace("-", " ").replace("_", " ").replace("/", " ").split()
        if tok
    }
    if tokens & {"r", "red"}:
        return "R"
    if tokens & {"g", "green"}:
        return "G"
    if tokens & {"b", "blue"}:
        return "B"
    if tokens & {"w", "white"}:
        return "W"
    return None


def infer_rgbw_channels(
    channels: Sequence[ChannelName],
    n_channels: int,
    *,
    local_path: Path | None = None,
) -> tuple[int, int, int, int, bool]:
    """Infer ``(r, g, b, w, use_w)`` channel indices for an open dataset."""
    if n_channels <= 0:
        return (0, 0, 0, 0, False)

    # 1. Declared channel names from Vizi.
    by_role: dict[str, int] = {}
    for ch in channels:
        if not ch.declared or not (0 <= ch.index < n_channels):
            continue
        role = _match_channel_role(ch.name)
        if role is not None and role not in by_role:
            by_role[role] = ch.index
    if all(role in by_role for role in ("R", "G", "B")):
        if "W" in by_role:
            return (by_role["R"], by_role["G"], by_role["B"], by_role["W"], True)
        fallback_w = min(3, n_channels - 1)
        return (by_role["R"], by_role["G"], by_role["B"], fallback_w, False)

    # 2. ImageJ LUT colors when backed by a local composite TIFF.
    lut_order, _ = _tiff_hints(local_path)
    if lut_order is not None and all(0 <= idx < n_channels for idx in lut_order):
        if len(lut_order) >= 4:
            return (lut_order[0], lut_order[1], lut_order[2], lut_order[3], True)
        if len(lut_order) == 3:
            return (lut_order[0], lut_order[1], lut_order[2], min(3, n_channels - 1), False)

    # 3. Positional fallback: 0, 1, 2[, 3].
    r = 0
    g = min(1, n_channels - 1)
    b = min(2, n_channels - 1)
    use_w = n_channels >= 4
    w_idx = 3 if use_w else b
    return (r, g, b, w_idx, use_w)


# A NeuroPAL voxel outside this range is a mis-set calibration (e.g. Vizi's
# voxel-size override typed in the wrong unit), not a measurement.  Detection
# blurs by a fixed size in microns, so a tiny voxel means a Gaussian kernel tens
# of thousands of pixels wide: a run that never finishes and pins a CPU core.
PLAUSIBLE_VOXEL_UM = (0.01, 50.0)


def _plausible_um(value: float) -> bool:
    lo, hi = PLAUSIBLE_VOXEL_UM
    return math.isfinite(value) and lo <= value <= hi


def resolve_spacing_um(
    view: HostViewState,
    *,
    local_path: Path | None = None,
    meta: nid.ScanMetadata | None = None,
) -> tuple[tuple[float, float, float], str]:
    """Resolve ``(z, y, x)`` voxel spacing in microns and a short provenance note.

    Vizi's measured spacing wins per axis when it is plausible (see
    :data:`PLAUSIBLE_VOXEL_UM`); otherwise the axis falls back to the TIFF
    header, the run metadata, or the defaults, and the note says ``vizi-rejected``.
    """
    scale = _UNIT_TO_UM.get(view.spacing_unit.strip().lower())
    measured = view.measured_spacing_zyx if scale is not None else (None, None, None)
    vizi_um: list[float | None] = []
    rejected = False
    for v in measured:
        if v is None or scale is None:
            vizi_um.append(None)
            continue
        um = float(v) * scale
        if _plausible_um(um):
            vizi_um.append(um)
        else:
            vizi_um.append(None)
            rejected = True

    vz, vy, vx = vizi_um
    if vz is not None and vy is not None and vx is not None:
        return (vz, vy, vx), "vizi"

    _, tiff_voxel = _tiff_hints(local_path)
    if meta is None and local_path is not None:
        meta = nid.load_scan_metadata(local_path)

    fallback = tiff_voxel or (
        (meta.z_um, meta.xy_um, meta.xy_um)
        if meta is not None
        else (DEFAULT_Z_UM, DEFAULT_XY_UM, DEFAULT_XY_UM)
    )
    source = (
        "tiff"
        if tiff_voxel is not None
        else ("metadata" if meta is not None and meta.source_file is not None else "default")
    )

    out: list[float] = []
    used_vizi = False
    for axis_val, fb_val in zip(vizi_um, fallback):
        if axis_val is not None:
            out.append(axis_val)
            used_vizi = True
        else:
            out.append(float(fb_val))
    note = f"vizi+{source}" if used_vizi else source
    if rejected:
        note += ", vizi-rejected"
    return (out[0], out[1], out[2]), note


def display_spacing(view: HostViewState) -> tuple[float, float, float] | None:
    """The ZYX pitch Vizi draws the dataset with, measured or display fallback.

    Only the ratios matter (it may be in any unit); ``None`` when any axis is
    missing, NaN or non-positive.
    """
    raw = view.spacing_zyx
    if not raw or len(raw) != 3:
        return None
    vals = (float(raw[0]), float(raw[1]), float(raw[2]))
    if not all(math.isfinite(v) and v > 0 for v in vals):
        return None
    return vals


def filter_note(
    shown: Any,
    labels: Sequence[str],
    channel_indices: Sequence[int],
    sources: Sequence[str],
) -> str | None:
    """Say which voxels a run used when Vizi is showing a filter's output.

    ``shown`` is ``HostViewState.filter``; ``sources`` is ``"filtered"`` or
    ``"original"`` per channel read, from each array's own ``filter``.
    """
    if shown is None:
        return None
    name = f"{shown.stage_id} ({shown.plugin_id})"
    # Channels the views show filtered but Vizi returned unfiltered.
    missed = [
        lab
        for lab, idx, src in zip(labels, channel_indices, sources)
        if src != "filtered" and int(idx) in shown.channels
    ]
    if missed:
        return (
            f"Vizi shows filter {name}, but gave np-nid the ORIGINAL data for "
            f"{'/'.join(missed)}. Tick Plugins → Apply Filter → Plugins See Filtered Data "
            "and click Identify again."
        )
    return f"Used the filtered data you see: {name}."


def ellipsoid_extents_vox(
    radius_um: float,
    physical_zyx: Sequence[float],
) -> tuple[float, float, float]:
    """Semi-axes ``(z, y, x)`` in voxels of a sphere of ``radius_um`` microns.

    The sphere is physical: it looks round wherever Vizi draws the dataset at
    its true voxel size, and flattened (like the nuclei around it) where Vizi
    draws an uncalibrated file with cubic voxels -- see :func:`aspect_warning`.
    """
    pz, py, px = (float(v) for v in physical_zyx)
    r = float(radius_um)
    return (
        max(MIN_EXTENT_VOX, r / pz),
        max(MIN_EXTENT_VOX, r / py),
        max(MIN_EXTENT_VOX, r / px),
    )


def aspect_warning(
    display_zyx: Sequence[float] | None,
    physical_zyx: Sequence[float],
    *,
    tolerance: float = 0.1,
) -> str | None:
    """A note for the panel when Vizi draws the dataset at the wrong aspect.

    Vizi draws voxel-index annotations with the same scaling as the image, so
    when its z:x pitch ratio differs from the physical one both the image and
    the (physically round) annotations look squashed or stretched in z.  The
    fix is Vizi's voxel size, which a plugin cannot set.
    """
    pz, py, px = (float(v) for v in physical_zyx)
    if display_zyx is None:
        return None
    dz, _, dx = (float(v) for v in display_zyx)
    shown, true = dz / dx, pz / px
    if abs(shown / true - 1.0) <= tolerance:
        return None
    shape = "flattened" if shown < true else "stretched"
    return (
        f"Vizi is drawing this file {true / shown:.3g}x {shape} in z, so neurons look "
        f"{shape}. Set Vizi's voxel size to {pz:g} × {py:g} × {px:g} µm (z × y × x)."
    )


def build_neuron_contributions(
    scan_result: nid.ScanResult,
    queries: Sequence[str],
    *,
    radius_um: float = DEFAULT_RADIUS_UM,
) -> tuple[list[pb2.RoiContribution], list[tuple[str, dict[str, Any]]]]:
    """Build Vizi ``RoiContribution`` messages and results-table rows.

    When ``queries`` is non-empty, only neurons matching ``match_neurons`` are
    annotated; when empty, every non-artifact identified head neuron is annotated.
    """
    records = nid.to_records(scan_result, top_k=3)
    if queries:
        matched_map = nid.match_neurons(scan_result, queries)
        selected_indices = sorted(matched_map, key=lambda idx: (matched_map[idx], idx))
    else:
        selected_indices = sorted(
            (i for i, rec in enumerate(records) if rec["id"] != nid.ARTIFACT),
            key=lambda idx: (records[idx]["id"], idx),
        )

    extents_zyx = ellipsoid_extents_vox(radius_um, scan_result.scan.stack.voxel_size_um)

    contributions: list[pb2.RoiContribution] = []
    table_rows: list[tuple[str, dict[str, Any]]] = []
    seen_ids: dict[str, int] = {}

    for idx in selected_indices:
        rec = records[idx]
        name = str(rec["id"])
        count = seen_ids.get(name, 0)
        seen_ids[name] = count + 1
        contrib_id = f"neuron:{name}" if count == 0 else f"neuron:{name}:{count}"

        cands_str = ", ".join(f"{c['name']} {c['prob']:.2f}" for c in rec["candidates"])
        attrs = {
            "neuron_id": name,
            "method": scan_result.method,
            "atlas": scan_result.atlas,
            "prob": f"{float(rec['prob']):.4f}",
            "top_candidates": cands_str,
            "x_um": f"{float(rec['x_um']):.3f}",
            "y_um": f"{float(rec['y_um']):.3f}",
            "z_um": f"{float(rec['z_um']):.3f}",
        }
        roi = ellipsoid(
            voxel_center((rec["z"], rec["y"], rec["x"])),
            extents_zyx,
            attrs=attrs,
        )
        contributions.append(
            pb2.RoiContribution(
                contrib_id=contrib_id,
                roi=roi,
                name=name,
            )
        )
        table_rows.append(
            (
                contrib_id,
                {
                    "id": name,
                    "prob": float(rec["prob"]),
                    "z": int(rec["z"]),
                    "y": int(rec["y"]),
                    "x": int(rec["x"]),
                    "cands": cands_str,
                },
            )
        )

    return contributions, table_rows


# --- Plugin state ------------------------------------------------------------


@dataclass
class PluginState:
    lock: threading.RLock = field(default_factory=threading.RLock)
    neurons: str = ""
    method: str = DEFAULT_METHOD
    atlas: str = DEFAULT_ATLAS
    nose: str = AUTO_OPTION
    vnc: str = AUTO_OPTION
    radius_um: float = DEFAULT_RADIUS_UM
    ch_r: int = 0
    ch_g: int = 1
    ch_b: int = 2
    ch_w: int = 3
    use_w: bool = True
    channels_customized: bool = False
    open_generation: int = -1
    status: str = "Open a NeuroPAL image and click Identify."
    table_rows: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    row_z: dict[str, int] = field(default_factory=dict)
    region_by_contrib: dict[str, str] = field(default_factory=dict)


S = PluginState()
_RUN_LOCK = threading.Lock()


def _say(panel_handle, text: str) -> None:
    with S.lock:
        S.status = text
    panel_handle.set_value("status", text)


def _sync_panel_controls(panel_handle) -> None:
    with S.lock:
        neurons = S.neurons
        method = S.method
        atlas = S.atlas
        nose = S.nose
        vnc = S.vnc
        radius_s = f"{S.radius_um:g}"
        ch_r, ch_g, ch_b, ch_w = S.ch_r, S.ch_g, S.ch_b, S.ch_w
        use_w = S.use_w
        status = S.status
        rows = list(S.table_rows)

    panel_handle.set_value("neurons", neurons)
    panel_handle.set_value("method", method)
    panel_handle.set_value("atlas", atlas)
    panel_handle.set_value("nose", nose)
    panel_handle.set_value("vnc", vnc)
    panel_handle.set_value("radius_um", radius_s)
    panel_handle.set_value("ch_r", ch_r)
    panel_handle.set_value("ch_g", ch_g)
    panel_handle.set_value("ch_b", ch_b)
    panel_handle.set_value("use_w", use_w)
    panel_handle.set_value("ch_w", ch_w)
    panel_handle.set_enabled("ch_w", use_w)
    panel_handle.set_value("status", status)
    panel_handle.set_table(RESULTS_TABLE, rows)


def _maybe_refresh_for_dataset(view: HostViewState, panel_handle=None) -> None:
    """Auto-infer channel mapping whenever a new dataset generation opens."""
    with S.lock:
        if view.open_generation == S.open_generation:
            return
        S.open_generation = view.open_generation
        S.channels_customized = False
        S.table_rows = []
        S.row_z = {}
        S.region_by_contrib = {}

    shape = tuple(view.shape_tczyx)
    if len(shape) != 5 or shape[1] <= 0:
        return

    local_path = uri_to_local_path(view.dataset_uri)
    r, g, b, w_idx, use_w = infer_rgbw_channels(
        view.channels, int(shape[1]), local_path=local_path
    )
    with S.lock:
        if not S.channels_customized:
            S.ch_r, S.ch_g, S.ch_b, S.ch_w, S.use_w = r, g, b, w_idx, use_w

    if panel_handle is not None:
        panel_handle.set_value("ch_r", r)
        panel_handle.set_value("ch_g", g)
        panel_handle.set_value("ch_b", b)
        panel_handle.set_value("use_w", use_w)
        panel_handle.set_value("ch_w", w_idx)
        panel_handle.set_enabled("ch_w", use_w)
        panel_handle.set_table(RESULTS_TABLE, [])


def _refresh_region_map(host) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for rec in host.get_rois():
        if rec.origin == ORIGIN and rec.contrib_id:
            mapping[str(rec.contrib_id)] = str(rec.region_id)
    with S.lock:
        S.region_by_contrib = mapping
    return mapping


def _dropdown_choice(args: dict[str, Any], options: Sequence[str], label: str) -> str:
    chosen = args.get("value")
    if chosen in options:
        return str(chosen)
    index = args.get("index")
    if isinstance(index, int) and 0 <= index < len(options):
        return str(options[index])
    raise ValueError(f"unknown {label}: {args!r}")


# --- Widget command handlers -------------------------------------------------


@command("np_nid.set_neurons", title="Set neurons of interest", menu=None)
def set_neurons(ctx: CommandContext) -> None:
    raw = str(ctx.args.get("value", "") or "")
    with S.lock:
        S.neurons = raw


@command("np_nid.set_method", title="Set identification method", menu=None)
def set_method(ctx: CommandContext) -> None:
    chosen = _dropdown_choice(ctx.args, METHOD_OPTIONS, "method")
    with S.lock:
        S.method = chosen


@command("np_nid.set_atlas", title="Set atlas", menu=None)
def set_atlas(ctx: CommandContext) -> None:
    chosen = _dropdown_choice(ctx.args, ATLAS_OPTIONS, "atlas")
    with S.lock:
        S.atlas = chosen


@command("np_nid.set_nose", title="Set nose direction", menu=None)
def set_nose(ctx: CommandContext) -> None:
    chosen = _dropdown_choice(ctx.args, NOSE_OPTIONS, "nose direction")
    with S.lock:
        S.nose = chosen


@command("np_nid.set_vnc", title="Set VNC orientation", menu=None)
def set_vnc(ctx: CommandContext) -> None:
    chosen = _dropdown_choice(ctx.args, VNC_OPTIONS, "VNC orientation")
    with S.lock:
        S.vnc = chosen


@command("np_nid.set_radius", title="Set annotation radius", menu=None)
def set_radius(ctx: CommandContext) -> None:
    raw = str(ctx.args.get("value", "")).strip()
    try:
        value = float(raw)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError
    except ValueError:
        _say(ctx.panel(PANEL_ID), f"Radius {raw!r} must be a positive number (µm).")
        raise ValueError(f"radius must be positive, got {raw!r}") from None
    with S.lock:
        S.radius_um = value


def _set_channel(ctx: CommandContext, attr: str) -> None:
    val = ctx.args.get("value")
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"invalid channel index {val!r}")
    with S.lock:
        setattr(S, attr, int(val))
        S.channels_customized = True


@command("np_nid.set_ch_r", title="Set red channel", menu=None)
def set_ch_r(ctx: CommandContext) -> None:
    _set_channel(ctx, "ch_r")


@command("np_nid.set_ch_g", title="Set green channel", menu=None)
def set_ch_g(ctx: CommandContext) -> None:
    _set_channel(ctx, "ch_g")


@command("np_nid.set_ch_b", title="Set blue channel", menu=None)
def set_ch_b(ctx: CommandContext) -> None:
    _set_channel(ctx, "ch_b")


@command("np_nid.set_ch_w", title="Set white channel", menu=None)
def set_ch_w(ctx: CommandContext) -> None:
    _set_channel(ctx, "ch_w")


@command("np_nid.set_use_w", title="Toggle pan-neuronal W channel", menu=None)
def set_use_w(ctx: CommandContext) -> None:
    enabled = bool(ctx.args.get("value", True))
    with S.lock:
        S.use_w = enabled
        S.channels_customized = True
    ctx.panel(PANEL_ID).set_enabled("ch_w", enabled)


@command("np_nid.select_result", title="Focus identified neuron", menu=None)
def select_result(ctx: CommandContext) -> None:
    rows = ctx.args.get("rows") or []
    if not rows:
        ctx.decline_view()
        return
    key = str(rows[0])
    with S.lock:
        region_id = S.region_by_contrib.get(key)
        z_idx = S.row_z.get(key)
    if region_id is None:
        try:
            region_id = _refresh_region_map(ctx.host).get(key)
        except (HostError, SessionEnded):
            region_id = None
    targets: dict[str, Any] = {}
    if region_id:
        targets["select_region"] = region_id
        targets["frame_region"] = region_id
    if z_idx is not None:
        targets["z"] = int(z_idx)
    if not targets:
        ctx.decline_view()
        return
    try:
        ctx.move_view(**targets)
    except (HostError, SessionEnded):
        pass


@command("np_nid.clear", title="Clear neuron annotations", menu=None)
def clear_annotations(ctx: CommandContext) -> str:
    panel_handle = ctx.panel(PANEL_ID)
    try:
        ctx.host.contribute_rois([], replace_all=True)
    except SessionEnded:
        return ""
    except HostError as exc:
        _say(panel_handle, f"Clear failed: {exc}")
        raise RuntimeError(f"could not clear annotations: {exc}") from exc
    with S.lock:
        S.table_rows = []
        S.row_z = {}
        S.region_by_contrib = {}
    panel_handle.set_table(RESULTS_TABLE, [])
    _say(panel_handle, "Cleared np-nid annotations.")
    return "Cleared np-nid annotations."


@command("np_nid.identify", title="Identify neurons", menu=None)
def run_identify(ctx: CommandContext) -> str:
    panel_handle = ctx.panel(PANEL_ID)
    if not _RUN_LOCK.acquire(blocking=False):
        _say(panel_handle, "Identification is already running…")
        raise RuntimeError("np-nid identification is already in progress")
    try:
        job = _prepare_job(ctx, panel_handle)
        threading.Thread(
            target=_identify_worker,
            args=(job,),
            daemon=True,
            name="np-nid-identify",
        ).start()
    except BaseException:
        _RUN_LOCK.release()
        raise
    return "Started neuron identification."


# --- Background identification worker ----------------------------------------


@dataclass(frozen=True)
class _IdentifyJob:
    ctx: CommandContext
    panel: Any
    view: HostViewState
    queries: list[str]
    method: str
    atlas: str
    nose_choice: str
    vnc_choice: str
    radius_um: float
    channel_indices: tuple[int, ...]
    channel_labels: tuple[str, ...]


def _prepare_job(ctx: CommandContext, panel_handle) -> _IdentifyJob:
    try:
        view = ctx.host.view_state()
    except SessionEnded:
        raise
    except HostError as exc:
        _say(panel_handle, f"Could not read view state: {exc}")
        raise RuntimeError(f"could not read view state: {exc}") from exc

    shape = tuple(view.shape_tczyx)
    if len(shape) != 5 or any(dim <= 0 for dim in shape):
        _say(panel_handle, "No dataset is open.")
        raise RuntimeError("no dataset is open")

    n_channels = int(shape[1])
    if n_channels < 3:
        _say(panel_handle, f"Need at least 3 channels (RGB), open image has {n_channels}.")
        raise RuntimeError(f"open image has only {n_channels} channel(s); need at least 3")

    _maybe_refresh_for_dataset(view, panel_handle)

    with S.lock:
        queries = parse_neuron_queries(S.neurons)
        method = S.method
        atlas = S.atlas
        nose_choice = S.nose
        vnc_choice = S.vnc
        radius_um = S.radius_um
        ch_r, ch_g, ch_b, ch_w = S.ch_r, S.ch_g, S.ch_b, S.ch_w
        use_w = S.use_w and n_channels >= 4

    channel_indices: tuple[int, ...] = (ch_r, ch_g, ch_b, ch_w) if use_w else (ch_r, ch_g, ch_b)
    channel_labels: tuple[str, ...] = ("R", "G", "B", "W") if use_w else ("R", "G", "B")

    for label, idx in zip(channel_labels, channel_indices):
        if not (0 <= idx < n_channels):
            msg = f"Channel {label} index {idx} is out of range (dataset has {n_channels} channels)."
            _say(panel_handle, msg)
            raise RuntimeError(msg)
    if len(set(channel_indices)) != len(channel_indices):
        msg = f"Channels R/G/B{'/W' if use_w else ''} must be distinct (got {channel_indices})."
        _say(panel_handle, msg)
        raise RuntimeError(msg)

    return _IdentifyJob(
        ctx=ctx,
        panel=panel_handle,
        view=view,
        queries=queries,
        method=method,
        atlas=atlas,
        nose_choice=nose_choice,
        vnc_choice=vnc_choice,
        radius_um=radius_um,
        channel_indices=channel_indices,
        channel_labels=channel_labels,
    )


def _identify_worker(job: _IdentifyJob) -> None:
    host = job.ctx.host
    panel_handle = job.panel

    def _cancelled_now(task) -> None:
        task.done("cancelled")
        _say(panel_handle, "Cancelled.")

    try:
        with job.ctx.start_task(f"np-nid ({job.method})", cancellable=True) as task:
            view = job.view
            shape_zcyx = (
                int(view.shape_tczyx[2]),
                len(job.channel_indices),
                int(view.shape_tczyx[3]),
                int(view.shape_tczyx[4]),
            )
            with SharedStack(shape_zcyx) as shared:
                # 1. Read full-resolution (level 0) volumes straight into shared memory.
                # Vizi serves these from memory; with a filter applied they are the
                # filtered voxels only when the person has ticked "Plugins See
                # Filtered Data" (each array's ``filter`` says which it is).
                local_path = uri_to_local_path(view.dataset_uri)
                shown = getattr(view, "filter", None)
                n_ch = len(job.channel_indices)
                sources: list[str] = []
                for k, (label, ch_idx) in enumerate(zip(job.channel_labels, job.channel_indices)):
                    if task.cancelled:
                        _cancelled_now(task)
                        return
                    msg = f"Reading channel {label} (c={ch_idx}, t={view.t})…"
                    task.progress(0.05 + 0.25 * (k / n_ch), msg)
                    _say(panel_handle, msg)
                    vol = host.read_volume(int(view.t), int(ch_idx), level=0)
                    if vol.open_generation != view.open_generation:
                        _say(panel_handle, "Dataset changed while reading; aborted.")
                        return
                    sources.append(
                        "filtered" if getattr(vol, "filter", None) is not None else "original"
                    )
                    shared.array[:, k] = np.asarray(vol, dtype=np.float32)
                    del vol

                if task.cancelled:
                    _cancelled_now(task)
                    return

                # 2. Resolve spacing and sidecar metadata.
                meta = (
                    nid.load_scan_metadata(local_path)
                    if local_path is not None
                    else nid.ScanMetadata()
                )
                voxel_size_um, spacing_src = resolve_spacing_um(
                    view, local_path=local_path, meta=meta
                )
                eff_nose: NoseDirection | None = (
                    meta.nose_orientation
                    if job.nose_choice == AUTO_OPTION
                    else cast(NoseDirection, job.nose_choice)
                )
                eff_vnc: VncOrientation | None = (
                    meta.vnc_orientation
                    if job.vnc_choice == AUTO_OPTION
                    else cast(VncOrientation, job.vnc_choice)
                )
                atlas_path = nid.resolve_atlas_path(job.atlas)

                # 3-4. Detect nuclei and identify them in a child process, which
                # Cancel terminates (the SciPy / solver calls can't be interrupted).
                voxel_str = "×".join(f"{v:g}" for v in voxel_size_um)
                msg = f"Detecting nuclei (voxel {voxel_str} µm, {spacing_src})…"
                task.progress(0.35, msg)
                _say(panel_handle, msg)

                def _on_stage(stage: str, n_nuclei: Any) -> None:
                    if stage == "identify":
                        text = f"Identifying {n_nuclei} nuclei with {job.method}…"
                        task.progress(0.55, text)
                        _say(panel_handle, text)

                try:
                    scan_result = run_compute(
                        ComputeJob(
                            shm_name=shared.name,
                            shape_zcyx=shape_zcyx,
                            voxel_size_um=voxel_size_um,
                            channel_labels=job.channel_labels,
                            atlas_path=str(atlas_path),
                            source=str(local_path or view.dataset_name or "<vizi>"),
                            nose=eff_nose,
                            vnc=eff_vnc,
                            method=job.method,
                        ),
                        cancelled=lambda: task.cancelled,
                        on_stage=_on_stage,
                        on_warn=_log,
                    )
                except ComputeCancelled:
                    _cancelled_now(task)
                    return

            # Ensure the user didn't open another dataset mid-run.
            if host.view_state().open_generation != view.open_generation:
                _say(panel_handle, "Dataset changed during identification; annotations not applied.")
                return

            # 5. Build and contribute native annotations.
            task.progress(0.85, "Adding annotations…")
            _say(panel_handle, "Adding annotations…")
            contributions, table_rows = build_neuron_contributions(
                scan_result,
                job.queries,
                radius_um=job.radius_um,
            )

            if contributions:
                for batch_idx, batch in enumerate(batches(contributions)):
                    host.contribute_rois(batch, replace_all=(batch_idx == 0))
            else:
                host.contribute_rois([], replace_all=True)

            try:
                _refresh_region_map(host)
            except HostError:
                pass

            with S.lock:
                S.table_rows = table_rows
                S.row_z = {key: int(cells["z"]) for key, cells in table_rows}

            panel_handle.set_table(RESULTS_TABLE, table_rows)
            n_nuclei = len(scan_result.ids)
            n_assigned = sum(1 for name in scan_result.ids if name != nid.ARTIFACT)
            if job.queries:
                query_str = ", ".join(job.queries)
                summary = (
                    f"Annotated {len(contributions)} matching {query_str} "
                    f"({n_assigned}/{n_nuclei} head nuclei identified)."
                )
            else:
                summary = f"Annotated {len(contributions)}/{n_nuclei} identified head nuclei."
            data_note = filter_note(shown, job.channel_labels, job.channel_indices, sources)
            if data_note:
                summary = f"{summary} {data_note}"
            warning = aspect_warning(
                display_spacing(view), scan_result.scan.stack.voxel_size_um
            )
            if warning:
                summary = f"{summary} {warning}"
            task.done(summary)
            _say(panel_handle, summary)
    except SessionEnded:
        pass
    except HostError as exc:
        _say(panel_handle, f"Host error: {exc}")
    except Exception as exc:  # noqa: BLE001 — surface errors to the panel
        _log(f"identification failed: {type(exc).__name__}: {exc}")
        _say(panel_handle, f"Failed: {exc}")
    finally:
        _RUN_LOCK.release()


# --- Lifecycle & view hooks --------------------------------------------------


@panel_opened(PANEL_ID)
def on_panel_opened(ctx: CommandContext) -> None:
    panel_handle = ctx.panel(PANEL_ID)
    try:
        view = ctx.host.view_state()
    except (HostError, SessionEnded):
        view = None
    if view is not None:
        _maybe_refresh_for_dataset(view)
    _sync_panel_controls(panel_handle)


@on_view_changed
def handle_view_changed(ctx, change: ViewChange) -> None:
    with S.lock:
        if change.open_generation == S.open_generation:
            return
    try:
        view = ctx.host.view_state()
    except (HostError, SessionEnded):
        return
    _maybe_refresh_for_dataset(view, ctx.panel(PANEL_ID))


# --- Panel declaration -------------------------------------------------------


panel(
    PANEL_ID,
    title=PLUGIN_NAME,
    menu_label=PLUGIN_NAME,
    view_targets=["select_region", "frame_region", "z"],
    root=w.column(
        "root",
        w.row(
            "row_neurons",
            w.label("lbl_neurons", "Neurons"),
            w.line_edit(
                "neurons",
                command=set_neurons,
                placeholder="e.g. AWA, ASH (blank = all)",
                value="",
            ),
        ),
        w.row(
            "row_method",
            w.label("lbl_method", "Method"),
            w.dropdown("method", list(METHOD_OPTIONS), command=set_method, value=DEFAULT_METHOD),
            w.label("lbl_atlas", "Atlas"),
            w.dropdown("atlas", list(ATLAS_OPTIONS), command=set_atlas, value=DEFAULT_ATLAS),
        ),
        w.row(
            "row_orient",
            w.label("lbl_nose", "Nose"),
            w.dropdown("nose", list(NOSE_OPTIONS), command=set_nose, value=AUTO_OPTION),
            w.label("lbl_vnc", "VNC"),
            w.dropdown("vnc", list(VNC_OPTIONS), command=set_vnc, value=AUTO_OPTION),
        ),
        w.row(
            "row_rgb",
            w.label("lbl_r", "R"),
            w.channel_picker("ch_r", command=set_ch_r, value=0),
            w.label("lbl_g", "G"),
            w.channel_picker("ch_g", command=set_ch_g, value=1),
            w.label("lbl_b", "B"),
            w.channel_picker("ch_b", command=set_ch_b, value=2),
        ),
        w.row(
            "row_w",
            w.checkbox("use_w", "W channel", command=set_use_w, value=True),
            w.channel_picker("ch_w", command=set_ch_w, value=3),
            w.label("lbl_radius", "Radius (µm)"),
            w.line_edit("radius_um", command=set_radius, value=f"{DEFAULT_RADIUS_UM:g}"),
        ),
        w.row(
            "row_actions",
            w.button("identify", "Identify", command=run_identify),
            w.button("clear", "Clear", command=clear_annotations),
        ),
        w.label("status", "Open a NeuroPAL image and click Identify."),
        w.table(
            RESULTS_TABLE,
            columns=[
                w.table_column("id", "Neuron"),
                w.table_column("prob", "Prob", type="number", precision=2),
                w.table_column("z", "Z", type="number", precision=0),
                w.table_column("y", "Y", type="number", precision=0),
                w.table_column("x", "X", type="number", precision=0),
                w.table_column("cands", "Top candidates"),
            ],
            command=select_result,
            selectable=True,
            sortable=True,
            visible_rows=10,
            moves_view=True,
        ),
    ),
)


def main() -> None:
    serve()

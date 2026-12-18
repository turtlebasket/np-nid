"""Universal scan preprocessing: metadata, W-gated detection, head selection,
and robust colour calibration shared across all identification methods."""

import json
import math
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu

from .composite_tiff import ZStack, read_colors, voxels_to_um
from .crf_id.atlas import CRFAtlas
from .orientation import (
    DEFAULT_SCOPE_HANDEDNESS,
    AnatomicalBasis,
    NoseDirection,
    PreorientedInput,
    VncOrientation,
    WormOrientation,
    atlas_anatomical_basis,
    preorient_positions,
)
from .split_channels import DEFAULT_XY_UM, DEFAULT_Z_UM, StructuralScan
from .types import FloatArray, IntArray

# Objective calibrations at 1x1 binning (um/px) on the innovation core scope.
OBJECTIVE_XY_UM_1X1: dict[str, float] = {
    "40x-1.1na-water": 0.1604,
    "10x-0.3na": 0.6416,
}

# Nucleus detection constants (C. elegans neuronal nuclei are ~2-3 um across).
NUCLEUS_SIGMA_UM = 0.6
BACKGROUND_SIGMA_UM = 4.0
MIN_SEPARATION_UM = 1.6
MIN_ROUNDNESS = 0.4
COLOR_KEYS = ("red", "green", "blue")


@dataclass(frozen=True)
class ScanMetadata:
    """Run metadata parsed from ``*_metadata.json``."""

    nose_orientation: NoseDirection | None = None
    vnc_orientation: VncOrientation | None = None
    microscope_name: str | None = None
    objective: str | None = None
    binning: str | None = None
    xy_um: float = DEFAULT_XY_UM
    z_um: float = DEFAULT_Z_UM
    source_file: Path | None = None


@dataclass
class HeadDetections:
    """Detected head nuclei with standardized ``(x, y, z)`` micron coordinates
    and calibrated RGB colours."""

    zyx: IntArray  # (N, 3) voxel indices (z, y, x) in full scan
    positions_um: FloatArray  # (N, 3) standardized (x, y, z) microns
    colors_raw: FloatArray  # (N, C) raw NeuroPAL readout
    colors: FloatArray  # (N, 3) head-calibrated RGB colours matched to atlas
    w_snr: FloatArray  # (N,) pan-neuronal W band-pass SNR per detection
    w_threshold: float  # applied W-SNR gate threshold
    n_total_rgb: int  # RGB detections before W-gating
    n_after_w_gate: int  # detections after W-gating, before head selection


def _parse_binning_factor(binning: str | None) -> float:
    if not binning:
        return 1.0
    parts = binning.lower().split("x")
    try:
        return float(parts[0])
    except (ValueError, IndexError):
        return 1.0


_PRESET_STEP_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:um|µm|μm|micron)s?\s*steps?", re.IGNORECASE)


def load_scan_metadata(scan_path: str | Path) -> ScanMetadata:
    """Read ``*_metadata.json`` beside or above ``scan_path``."""
    p = Path(scan_path)
    search_dirs = [p] if p.is_dir() else []
    search_dirs.extend([p.parent, p.parent.parent])

    meta_file: Path | None = None
    for d in search_dirs:
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*_metadata.json")):
            if not f.name.startswith("._"):
                meta_file = f
                break
        if meta_file is not None:
            break

    if meta_file is None:
        return ScanMetadata()

    raw = json.loads(meta_file.read_text())
    gooey = raw.get("gooey_args", {})
    mmc = raw.get("mmc_metadata", {})

    nose_raw = str(gooey.get("nose_orientation", "")).strip().lower()
    nose: NoseDirection | None = (
        nose_raw if nose_raw in ("left", "right", "up", "down") else None  # type: ignore[assignment]
    )

    vnc_raw = str(gooey.get("vnc_orientation", "")).strip().lower()
    vnc: VncOrientation | None = (
        vnc_raw if vnc_raw in ("up", "down", "other") else None  # type: ignore[assignment]
    )

    microscope = gooey.get("microscope_name")
    objective = mmc.get("objective")
    binning = mmc.get("binning")

    xy_um = DEFAULT_XY_UM
    if objective is not None:
        obj_key = str(objective).strip().lower()
        bin_factor = _parse_binning_factor(binning)
        if obj_key in OBJECTIVE_XY_UM_1X1:
            xy_um = OBJECTIVE_XY_UM_1X1[obj_key] * bin_factor
        else:
            warnings.warn(
                f"{meta_file.name}: unrecognized objective {objective!r}; "
                f"falling back to {DEFAULT_XY_UM} um/px",
                stacklevel=2,
            )

    # The structural scan's z step is named in its acquisition preset, e.g.
    # "NeuroPAL (innovation core) 1um steps".  ``gooey_args.z_step_size`` is NOT
    # it: in IMAGING-20260612-12-20-54 it says 2.5 while the structural stack was
    # taken at the preset's 1 um (nuclei measure ~1.8x longer in z than in xy at
    # 1 um, a plausible confocal PSF; 4.5x at 2.5 um).
    z_um = DEFAULT_Z_UM
    preset = gooey.get("save_structural_scan")
    if preset is not None:
        match = _PRESET_STEP_RE.search(str(preset))
        if match is not None:
            z_val = float(match.group(1))
            if math.isfinite(z_val) and z_val > 0:
                z_um = z_val

    return ScanMetadata(
        nose_orientation=nose,
        vnc_orientation=vnc,
        microscope_name=str(microscope) if microscope is not None else None,
        objective=str(objective) if objective is not None else None,
        binning=str(binning) if binning is not None else None,
        xy_um=xy_um,
        z_um=z_um,
        source_file=meta_file,
    )


def _background_subtracted(stack: NDArray[np.uint16]) -> NDArray[np.float32]:
    a = stack.astype(np.float32)
    return a - np.median(a)


def _sigma_px(
    spacing_um: tuple[float, float, float], um: float
) -> tuple[float, float, float]:
    z_um, y_um, x_um = spacing_um
    return (um / z_um, um / y_um, um / x_um)


def _peak_roundness(
    img: NDArray[np.float32], peaks: IntArray, step: int
) -> FloatArray:
    ymax, xmax = img.shape[1] - 1, img.shape[2] - 1
    out = np.empty(len(peaks), dtype=np.float64)
    for i, (z, y, x) in enumerate(peaks):
        ym, yp = max(int(y) - step, 0), min(int(y) + step, ymax)
        xm, xp = max(int(x) - step, 0), min(int(x) + step, xmax)
        c = img[z, y, x]
        dyy = img[z, yp, x] + img[z, ym, x] - 2 * c
        dxx = img[z, y, xp] + img[z, y, xm] - 2 * c
        dxy = (img[z, yp, xp] - img[z, yp, xm] - img[z, ym, xp] + img[z, ym, xm]) / 4
        ev = np.linalg.eigvalsh(np.array([[dyy, dxy], [dxy, dxx]], dtype=np.float64))
        out[i] = float(ev[1] / ev[0]) if ev[0] < 0 else 0.0
    return out


def _merge_peaks(
    peaks: IntArray, score: FloatArray, spacing_um: FloatArray
) -> tuple[IntArray, FloatArray]:
    order = np.argsort(-score, kind="stable")
    kept: list[int] = []
    for i in order:
        if all(
            float(np.linalg.norm((peaks[i] - peaks[k]) * spacing_um))
            >= MIN_SEPARATION_UM
            for k in kept
        ):
            kept.append(int(i))
    return peaks[kept], score[kept]


def _auto_w_snr_threshold(
    w_snr: FloatArray,
    floor: float = 15.0,
    min_ratio: float = 3.0,
) -> float:
    """Adaptive Otsu threshold on ``log10(w_snr)`` separating dim blue gut
    autofluorescence from pan-neuronal TagRFP-T (W) nuclei."""
    pos = w_snr[w_snr > 5.0]
    if pos.size < 10:
        return floor
    log_s = np.log10(pos)
    if np.ptp(log_s) < 1e-3:
        return floor
    t = float(threshold_otsu(log_s))
    lo, hi = log_s[log_s < t], log_s[log_s >= t]
    if lo.size == 0 or hi.size == 0 or float(hi.mean() - lo.mean()) < np.log10(min_ratio):
        return floor
    return max(floor, float(10.0**t))


def calibrate_colors_to_atlas(
    colors: FloatArray,
    atlas: dict[str, Any] | CRFAtlas,  # pyright: ignore[reportExplicitAny]
) -> FloatArray:
    """Robustly match observed head-neuron RGB colours to the atlas colour
    distribution using per-channel median and 10th-90th quantile spread."""
    if isinstance(atlas, CRFAtlas):
        if atlas.mu_col is None:
            return np.asarray(colors, dtype=np.float64)[:, :3].copy()
        ref = atlas.mu_col[:, :3]
    else:
        mu = np.asarray(atlas["mu"], dtype=np.float64)
        if mu.shape[1] < 6:
            return np.asarray(colors, dtype=np.float64)[:, :3].copy()
        ref = mu[:, 3:6]

    obs = np.asarray(colors, dtype=np.float64)[:, :3]
    obs_med = np.median(obs, axis=0)
    ref_med = np.median(ref, axis=0)
    obs_span = np.percentile(obs, 90, axis=0) - np.percentile(obs, 10, axis=0)
    ref_span = np.percentile(ref, 90, axis=0) - np.percentile(ref, 10, axis=0)
    obs_span = np.where(obs_span > 1e-6, obs_span, np.maximum(obs.std(axis=0), 1e-6))
    ref_span = np.where(ref_span > 1e-6, ref_span, np.maximum(ref.std(axis=0), 1e-6))
    return (obs - obs_med) * (ref_span / obs_span) + ref_med


def detect_head_nuclei(
    scan: StructuralScan,
    atlas: dict[str, Any] | CRFAtlas,  # pyright: ignore[reportExplicitAny]
    nose: NoseDirection | None = None,
    threshold: float = 20.0,
    w_snr_threshold: float | None = None,
    x_range: tuple[int, int] | None = None,
    head_margin: float = 0.1,
    isolation_um: float = 15.0,
    color_stack: ZStack | None = None,
) -> HeadDetections:
    """Universal full-frame head nucleus detector with W-channel gut gating,
    nose-anchored head selection, and robust head-level colour calibration.

    Colours are read from ``color_stack`` when given (e.g. the histogram-matched
    stack, see ``neuron_id.histmatch``); detection always runs on ``scan``."""
    nx = scan.data.shape[3]
    x0, x1 = x_range if x_range is not None else (0, nx)
    spacing = scan.spacing_um
    spacing_arr = np.asarray(spacing, dtype=np.float64)

    chans = [_background_subtracted(scan.channel(k)[:, :, x0:x1]) for k in COLOR_KEYS]
    sep = _sigma_px(spacing, MIN_SEPARATION_UM / 2)
    footprint = np.ones([2 * max(1, round(s)) + 1 for s in sep], dtype=bool)
    step = max(1, round(_sigma_px(spacing, NUCLEUS_SIGMA_UM)[1]))

    found: list[IntArray] = []
    scores: list[FloatArray] = []
    for c in chans:
        band = ndi.gaussian_filter(
            c, _sigma_px(spacing, NUCLEUS_SIGMA_UM)
        ) - ndi.gaussian_filter(c, _sigma_px(spacing, BACKGROUND_SIGMA_UM))
        noise = 1.4826 * float(np.median(np.abs(band - np.median(band))))
        if noise <= 0:
            continue
        snr = band / noise
        p: IntArray = np.asarray(
            peak_local_max(
                snr, footprint=footprint, threshold_abs=threshold, exclude_border=False
            ),
            dtype=np.intp,
        )
        if p.size == 0:
            continue
        p = p[_peak_roundness(snr, p, step) >= MIN_ROUNDNESS]
        if p.size == 0:
            continue
        found.append(p)
        scores.append(snr[tuple(p.T)].astype(np.float64))

    if not found:
        raise ValueError("no nucleus candidates detected in RGB channels")

    peaks, _ = _merge_peaks(np.vstack(found), np.concatenate(scores), spacing_arr)
    n_total_rgb = len(peaks)

    # Pan-neuronal W (561) band-pass SNR gate to drop blue gut autofluorescence.
    w_raw = _background_subtracted(scan.channel("white")[:, :, x0:x1])
    w_band = ndi.gaussian_filter(
        w_raw, _sigma_px(spacing, NUCLEUS_SIGMA_UM)
    ) - ndi.gaussian_filter(w_raw, _sigma_px(spacing, BACKGROUND_SIGMA_UM))
    w_noise = 1.4826 * float(np.median(np.abs(w_band - np.median(w_band))))
    w_snr_map = w_band / max(w_noise, 1e-6)
    peak_w_snr = w_snr_map[tuple(peaks.T)].astype(np.float64)

    w_thresh = (
        float(w_snr_threshold)
        if w_snr_threshold is not None
        else _auto_w_snr_threshold(peak_w_snr)
    )
    keep_w = peak_w_snr >= w_thresh
    if int(keep_w.sum()) >= 10:
        peaks = peaks[keep_w]
        peak_w_snr = peak_w_snr[keep_w]
    n_after_w = len(peaks)

    zyx = peaks + np.array([0, 0, x0], dtype=np.intp)

    # Nose-anchored head crop using the atlas's anatomical AP span.
    if nose is not None and len(zyx) >= 10:
        basis = atlas_anatomical_basis(atlas)
        max_len = basis.ap_length * (1.0 + head_margin)
        um_zyx = zyx * spacing_arr
        axis, sign = {
            "left": (2, 1.0),
            "right": (2, -1.0),
            "up": (1, 1.0),
            "down": (1, -1.0),
        }[nose]
        ap = sign * um_zyx[:, axis]
        d = np.linalg.norm(um_zyx[:, None, :] - um_zyx[None, :, :], axis=2)
        np.fill_diagonal(d, np.inf)
        connected = d.min(axis=1) <= isolation_um
        if connected.any():
            tip = float(ap[connected].min())
            head_mask = connected & (ap <= tip + max_len)
            if int(head_mask.sum()) >= 10:
                zyx = zyx[head_mask]
                peak_w_snr = peak_w_snr[head_mask]

    stack = color_stack
    if stack is None:
        stack = ZStack(
            data=scan.rgbw().transpose(1, 0, 2, 3).astype(np.float32),
            voxel_size_um=spacing,
            channels=("R", "G", "B", "W"),
        )
    colors_raw = read_colors(stack, zyx)
    colors_cal = calibrate_colors_to_atlas(colors_raw, atlas)
    positions_um = voxels_to_um(zyx, spacing, position_axes="xyz")

    return HeadDetections(
        zyx=zyx,
        positions_um=positions_um,
        colors_raw=colors_raw,
        colors=colors_cal,
        w_snr=peak_w_snr,
        w_threshold=w_thresh,
        n_total_rgb=n_total_rgb,
        n_after_w_gate=n_after_w,
    )


__all__ = [
    "DEFAULT_SCOPE_HANDEDNESS",
    "OBJECTIVE_XY_UM_1X1",
    "AnatomicalBasis",
    "HeadDetections",
    "NoseDirection",
    "PreorientedInput",
    "ScanMetadata",
    "VncOrientation",
    "WormOrientation",
    "atlas_anatomical_basis",
    "calibrate_colors_to_atlas",
    "detect_head_nuclei",
    "load_scan_metadata",
    "preorient_positions",
]

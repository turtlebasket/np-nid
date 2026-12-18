"""Load NeuroPAL z-stacks from TIFF, detect neurons and read out their colours,
producing the inputs neuron identification methods expect (positions in microns,
RGB(W) colours).

Pipeline:

    stack = load_composite_tiff("neuropal-composite.tiff", voxel_size_um=(1.0, 0.1604, 0.1604))
    det = detect_neurons(stack)
    head = select_head(det, stack, atlas, nose="left")
    result = identify("stat_atlas", atlas, det.positions_um[head], det.colors[head])

or ``run_id(path, atlas, nose="left", method="crf_id", ...)`` for all of it.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from os import PathLike
from typing import Any, Literal

import numpy as np
import tifffile
from numpy.typing import NDArray
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu

from .crf_id.atlas import CRFAtlas
from .orientation import WormOrientation
from .registry import identify
from .types import FloatArray, IdResult, IntArray

CHANNELS = ("R", "G", "B", "W")
# Colour of each NeuroPAL channel's LUT at full intensity.
LUT_COLORS = {
    "R": (255, 0, 0),
    "G": (0, 255, 0),
    "B": (0, 0, 255),
    "W": (255, 255, 255),
}


@dataclass
class ZStack:
    """A multichannel z-stack.

    data: Z x C x Y x X, channels ordered R, G, B, W (W optional)
    voxel_size_um: (z, y, x) voxel size in microns
    """

    data: NDArray[np.float32]
    voxel_size_um: tuple[float, float, float]
    channels: tuple[str, ...] = CHANNELS

    @property
    def shape_zyx(self) -> tuple[int, int, int]:
        z, _, y, x = self.data.shape
        return z, y, x


@dataclass
class Detections:
    """Detected neurons.

    voxels: N x 3 (z, y, x) voxel indices of each neuron centre
    positions_um: N x 3 positions in microns, axis order set by detect_neurons
    colors: N x C colour readout on the z-scored stack (see read_colors)
    strength: N detection strengths (DoG response in the detection channel)
    threshold: strength threshold that was applied
    """

    voxels: IntArray
    positions_um: FloatArray
    colors: FloatArray
    strength: FloatArray
    threshold: float
    meta: dict[str, Any] = field(default_factory=dict)  # pyright: ignore[reportExplicitAny]


# %% Loading
def _lut_channel_order(luts: Sequence[NDArray[np.uint8]]) -> list[int] | None:
    """Indices of the R, G, B, W channels from ImageJ LUTs, or None if the
    LUTs are not exactly NeuroPAL's red/green/blue/white."""
    by_color = {tuple(int(v) for v in lut[:, -1]): i for i, lut in enumerate(luts)}
    order = [by_color.get(LUT_COLORS[c]) for c in CHANNELS]
    if any(i is None for i in order[:3]):
        return None
    return [i for i in order if i is not None]


def _imagej_voxel_size(tif: tifffile.TiffFile) -> tuple[float, float, float] | None:
    """(z, y, x) voxel size in microns from ImageJ metadata, if recorded."""
    ij = tif.imagej_metadata or {}
    unit = str(ij.get("unit", "")).strip().lower()  # pyright: ignore[reportAny]
    if unit not in ("micron", "um", "µm", "\\u00b5m"):
        return None
    page = tif.pages.first
    xres = page.tags.get("XResolution")
    yres = page.tags.get("YResolution")
    spacing = ij.get("spacing")
    if xres is None or yres is None or spacing is None:
        return None
    xn, xd = xres.value  # pyright: ignore[reportAny]
    yn, yd = yres.value  # pyright: ignore[reportAny]
    # 1 pixel per unit is the TIFF default, written when no resolution was
    # set (e.g. clef's MultichannelZStackDataInterface records only the z
    # spacing): treat it as uncalibrated rather than as 1 um pixels.
    if xn == xd and yn == yd:
        return None
    return float(spacing), yd / yn, xd / xn  # pyright: ignore[reportAny]


def load_composite_tiff(
    path: str | PathLike[str],
    voxel_size_um: tuple[float, float, float] | None = None,
    channel_order: Sequence[int] | None = None,
) -> ZStack:
    """Load a NeuroPAL z-stack TIFF.

    Args:
        path: TIFF with axes ZCYX (e.g. an ImageJ composite hyperstack).
            For structural scan folders of one TIFF per channel use
            neuron_id.split_channels.load_split_channels.
        voxel_size_um: (z, y, x) microns per voxel. Required unless the file
            records its calibration in ImageJ metadata; overrides it if given.
        channel_order: indices of the file's R, G, B[, W] channels. Inferred
            from ImageJ LUT colours (red, green, blue, white) when omitted.
    """
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        axes = series.axes
        data = series.asarray()
        luts = (tif.imagej_metadata or {}).get("LUTs")
        file_voxel = _imagej_voxel_size(tif)

    # Bring to ZCYX.
    if "C" not in axes:
        raise ValueError(f"expected a multichannel stack, got axes {axes!r}")
    if "Z" not in axes:
        raise ValueError(f"expected a z-stack, got axes {axes!r}")
    extra = [a for a in axes if a not in "ZCYX"]
    for a in extra:
        if data.shape[axes.index(a)] != 1:
            raise ValueError(f"axis {a!r} has length > 1; pass a single ZCYX stack")
    data = data.squeeze(axis=tuple(axes.index(a) for a in extra))
    kept = "".join(a for a in axes if a in "ZCYX")
    data = np.moveaxis(data, [kept.index(a) for a in "ZCYX"], range(4))

    if channel_order is None:
        if luts is None:
            raise ValueError(
                "no ImageJ LUTs to infer channels from; pass channel_order"
            )
        order = _lut_channel_order(luts)  # pyright: ignore[reportArgumentType]
        if order is None:
            raise ValueError(
                "could not find red/green/blue LUTs; pass channel_order (R, G, B[, W])"
            )
    else:
        order = list(channel_order)
    if len(order) not in (3, 4):
        raise ValueError("channel_order needs 3 (RGB) or 4 (RGBW) indices")

    voxel = voxel_size_um or file_voxel
    if voxel is None:
        raise ValueError(
            "the file does not record its voxel size; pass voxel_size_um=(z, y, x)"
        )

    return ZStack(
        data=data[:, order].astype(np.float32),
        voxel_size_um=(float(voxel[0]), float(voxel[1]), float(voxel[2])),
        channels=CHANNELS[: len(order)],
    )


# %% Detection
def _downsample_xy(data: NDArray[np.float32], factor: int) -> NDArray[np.float32]:
    if factor == 1:
        return data
    z, c, y, x = data.shape
    y2, x2 = y // factor, x // factor
    v = data[:, :, : y2 * factor, : x2 * factor]
    return v.reshape(z, c, y2, factor, x2, factor).mean(axis=(3, 5))


def _ellipsoid(radius_vox: NDArray[np.float64]) -> NDArray[np.bool_]:
    r = np.maximum(radius_vox, 1e-6)
    half = np.floor(r).astype(int)
    grid = np.mgrid[tuple(slice(-h, h + 1) for h in half)]
    return ((grid / r[:, None, None, None]) ** 2).sum(0) <= 1


def _auto_threshold(
    strength: FloatArray, floor: float, min_ratio: float = 5.0
) -> float:
    """Otsu's threshold on log strength if the two classes' geometric means
    differ by at least min_ratio, else floor."""
    log_s = np.log10(strength)
    if log_s.size < 2 or np.ptp(log_s) == 0:
        return floor
    t = float(threshold_otsu(log_s))
    lo, hi = log_s[log_s < t], log_s[log_s >= t]
    if lo.size == 0 or hi.size == 0 or hi.mean() - lo.mean() < np.log10(min_ratio):
        return floor
    return float(10**t)


def detect_neurons(
    stack: ZStack,
    channel: str = "W",
    neuron_radius_um: float = 1.6,
    threshold: float | None = None,
    readout_patch_um: float = 0.6,
    xy_downsample: int = 2,
    position_axes: str = "xyz",
) -> Detections:
    """Find neuron centres as local maxima of a difference of Gaussians.

    In NeuroPAL the W channel (TagRFP-T) is pan-neuronal, so it is the
    default detection channel: gut autofluorescence, bright in B, is dim there.

    Args:
        channel: channel to detect on
        neuron_radius_um: approximate neuron radius; sets the smoothing scale
            and the minimum separation between detections
        threshold: DoG strength threshold. By default Otsu's threshold on
            log strength when that splits the peaks into two clearly separate
            populations (dim background, e.g. gut autofluorescence, and
            neurons); otherwise every peak above 5x the noise is kept.
        readout_patch_um: half-width of the xy patch read for colours
            (see read_colors)
        xy_downsample: bin x and y by this factor for detection (speed);
            colours are read from the full-resolution stack
        position_axes: order of the output positions_um columns, from "x",
            "y", "z" (e.g. "xyz"); prefix an axis with "-" to negate it
    """
    if channel not in stack.channels:
        raise ValueError(f"channel {channel!r} not in stack ({stack.channels})")
    vz, vy, vx = stack.voxel_size_um

    small = _downsample_xy(
        stack.data[:, [stack.channels.index(channel)]], xy_downsample
    )
    img = small[:, 0] - np.median(small[:, 0])
    vox = np.array([vz, vy * xy_downsample, vx * xy_downsample])

    sigma = neuron_radius_um / 2 / vox
    dog = ndi.gaussian_filter(img, sigma) - ndi.gaussian_filter(img, 4 * sigma)
    local_max = ndi.maximum_filter(
        dog, footprint=_ellipsoid(neuron_radius_um / vox), mode="nearest"
    )
    noise = 1.4826 * float(np.median(np.abs(dog - np.median(dog))))
    candidates = (dog == local_max) & (dog > 5 * noise)
    peaks = np.argwhere(candidates)
    strength = dog[candidates].astype(float)
    if peaks.shape[0] == 0:
        raise ValueError("no neuron candidates found")

    if threshold is None:
        threshold = _auto_threshold(strength, 5 * noise)
    keep = strength >= threshold
    peaks, strength = peaks[keep], strength[keep]

    # Back to full-resolution voxel indices (centre of the binned pixel).
    voxels = peaks.astype(np.intp)
    voxels[:, 1:] = peaks[:, 1:] * xy_downsample + xy_downsample // 2

    colors = read_colors(stack, voxels, readout_patch_um)
    positions = voxels_to_um(voxels, stack.voxel_size_um, position_axes)
    return Detections(
        voxels=voxels,
        positions_um=positions,
        colors=colors,
        strength=strength,
        threshold=threshold,
        meta={"channel": channel, "position_axes": position_axes},
    )


def voxels_to_um(
    voxels: IntArray,
    voxel_size_um: tuple[float, float, float],
    position_axes: str = "xyz",
) -> FloatArray:
    """Convert (z, y, x) voxel indices to microns with columns in
    position_axes order (e.g. "xyz", "yxz", "xy-z")."""
    um: FloatArray = voxels * np.asarray(voxel_size_um, dtype=np.float64)  # z, y, x
    by_axis: dict[str, FloatArray] = {"z": um[:, 0], "y": um[:, 1], "x": um[:, 2]}
    cols: list[FloatArray] = []
    sign = 1.0
    for ch in position_axes:
        if ch == "-":
            sign = -1.0
            continue
        if ch not in by_axis:
            raise ValueError(f"bad position_axes {position_axes!r}")
        cols.append(sign * by_axis[ch])
        sign = 1.0
    if sorted(c for c in position_axes if c != "-") != ["x", "y", "z"]:
        raise ValueError(f"position_axes must name x, y and z once: {position_axes!r}")
    return np.stack(cols, axis=1)


def zscore_channels(stack: ZStack) -> NDArray[np.float32]:
    """Z-score each channel over the whole volume, as NeuroPAL_ID does
    (Methods.Preprocess.zscore_frame) before reading out colours."""
    d = stack.data
    mean = d.mean(axis=(0, 2, 3), dtype=np.float64)
    std = d.std(axis=(0, 2, 3), dtype=np.float64)
    return ((d - mean[None, :, None, None]) / std[None, :, None, None]).astype(
        np.float32
    )


def read_colors(stack: ZStack, voxels: IntArray, patch_um: float = 0.6) -> FloatArray:
    """Per-channel median of a single-plane xy patch, +/- patch_um, around
    each voxel of the z-scored stack.

    This follows NeuroPAL_ID's readout (median of a 3x3x1 patch of the
    z-scored volume at its ~0.4 um detection resolution); the atlas colour
    means are on that scale. Patches are clipped at the image border.
    """
    z = zscore_channels(stack)
    _, vy, vx = stack.voxel_size_um
    hy = max(round(patch_um / vy), 0)
    hx = max(round(patch_um / vx), 0)
    _, _, ny, nx = z.shape
    colors = np.empty((voxels.shape[0], z.shape[1]))
    for i, (vz_i, vy_i, vx_i) in enumerate(voxels):
        patch = z[
            vz_i,
            :,
            max(vy_i - hy, 0) : min(vy_i + hy + 1, ny),
            max(vx_i - hx, 0) : min(vx_i + hx + 1, nx),
        ]
        colors[i] = np.median(patch.reshape(patch.shape[0], -1), axis=1)
    return colors


# %% Head selection
def select_head(
    det: Detections,
    stack: ZStack,
    atlas: dict[str, Any] | CRFAtlas,  # pyright: ignore[reportExplicitAny]
    nose: Literal["left", "right", "up", "down"],
    margin: float = 0.1,
    isolation_um: float = 15.0,
) -> NDArray[np.bool_]:
    """Mask of detections within the atlas's anterior-posterior length of the
    nose, measured along the image axis the worm lies on.

    The atlas covers the head (through the retrovesicular ganglion); the rest
    of the worm in view would otherwise pull the alignment off. Detections
    with no neighbour within isolation_um are ignored when locating the tip.

    Args:
        nose: which side of the image the nose points to
        margin: extra fraction of the atlas length to include
    """
    if isinstance(atlas, CRFAtlas):
        mu = atlas.mu_pos
    else:
        mu = np.asarray(atlas["mu"], dtype=float)[:, :3]
    centred = mu - mu.mean(0)
    vt = np.linalg.svd(centred, full_matrices=False)[2]
    along = centred @ vt[0]
    length = float(along.max() - along.min()) * (1 + margin)

    vz, vy, vx = stack.voxel_size_um
    um = det.voxels * np.array([vz, vy, vx])
    axis, sign = {
        "left": (2, 1.0),
        "right": (2, -1.0),
        "up": (1, 1.0),
        "down": (1, -1.0),
    }[nose]
    ap = sign * um[:, axis]  # increases from nose to tail

    d = np.linalg.norm(um[:, None, :] - um[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    connected = d.min(1) <= isolation_um
    if not connected.any():
        raise ValueError("no clustered detections to locate the head")
    tip = float(ap[connected].min())
    return connected & (ap <= tip + length)


# %% End to end
@dataclass
class ZStackId:
    stack: ZStack
    detections: Detections
    head: NDArray[np.bool_]
    result: IdResult


ZStackAutoId = ZStackId


def run_id(
    path: str | PathLike[str],
    atlas: dict[str, Any] | CRFAtlas,  # pyright: ignore[reportExplicitAny]
    nose: Literal["left", "right", "up", "down"],
    method: str = "stat_atlas",
    voxel_size_um: tuple[float, float, float] | None = None,
    channel_order: Sequence[int] | None = None,
    position_axes: str = "xyz",
    known: dict[int, str] | None = None,
    orientation: WormOrientation | None = None,
    method_kwargs: dict[str, Any] | None = None,  # pyright: ignore[reportExplicitAny]
    **detect_kwargs: Any,  # pyright: ignore[reportExplicitAny, reportAny]
) -> ZStackId:
    """Load a z-stack TIFF, detect neurons, keep the head and run the chosen
    registered identification ``method``."""
    stack = load_composite_tiff(path, voxel_size_um, channel_order)
    det = detect_neurons(stack, position_axes=position_axes, **detect_kwargs)  # pyright: ignore[reportAny]
    head = select_head(det, stack, atlas, nose)

    result = identify(
        method,
        atlas,
        det.positions_um[head],
        det.colors[head],
        known=known,
        orientation=orientation,
        **(method_kwargs or {}),
    )
    return ZStackId(stack=stack, detections=det, head=head, result=result)


def run_auto_id(
    path: str | PathLike[str],
    atlas: dict[str, Any] | CRFAtlas,  # pyright: ignore[reportExplicitAny]
    nose: Literal["left", "right", "up", "down"],
    voxel_size_um: tuple[float, float, float] | None = None,
    channel_order: Sequence[int] | None = None,
    position_axes: str = "xyz",
    method: str = "stat_atlas",
    **detect_kwargs: Any,  # pyright: ignore[reportExplicitAny, reportAny]
) -> ZStackId:
    """Load a z-stack TIFF, detect neurons, keep the head and run identification
    (defaults to ``method="stat_atlas"``)."""
    return run_id(
        path,
        atlas,
        nose=nose,
        method=method,
        voxel_size_um=voxel_size_um,
        channel_order=channel_order,
        position_axes=position_axes,
        **detect_kwargs,
    )

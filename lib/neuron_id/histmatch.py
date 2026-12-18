"""NeuroPAL colour histogram matching to a reference NeuroPAL image.

Ported from the lab's npex Vizi plugin (``org.focolab.npex`` 0.1.0,
``npex_vizi/matching.py``), which itself reproduces eats-worm's NeuroPAL
preprocessing (``improc.NPproc.process.histogram.match_histogram`` in
``focolab/image-processing``) without its per-voxel loop.

For each colour the image's brightness distribution is mapped onto the
reference's: every grey level takes the reference grey level whose cumulative
probability is nearest (``argmin |cdf[i] - cdf_ref|``, the first such level).

* ``"worm"`` (npex's default): both distributions are counted over the worm
  only (``body_mask``), in the image and in the reference, so background noise
  is not stretched to the reference's tissue brightness. The table is then
  applied to every voxel.
* ``"whole"``: both are counted over every voxel, as eats-worm does.

The reference is ``11_YAaLR.mat`` from the NeuroPAL paper's data (the one
eats-worm's ``examples/NP_example.py`` matches to, shipped with the npex
plugin). Only its per-channel histograms are bundled here
(``reference/neuropal_ref_hist_11_YAaLR.npz``, written by
``scripts/make_reference_histogram.py``).

A reference *histogram* can be passed instead of an image, e.g. NWBelegans'
``ref_histogram.mat`` (``avg_hist``, as ``hist_match`` in
``focolab/NWBelegans/histmatch.py`` takes; that file is not distributed).
"""

from __future__ import annotations

from collections.abc import Sequence
from os import PathLike
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter

from .composite_tiff import ZStack
from .types import FloatArray, IntArray

MatchOn = Literal["worm", "whole"]
WORM: MatchOn = "worm"
WHOLE: MatchOn = "whole"

BUNDLED_REFERENCE = Path(__file__).resolve().parent / "reference" / "neuropal_ref_hist_11_YAaLR.npz"
HISTOGRAM_KEY = "avg_hist"


class NoWormError(ValueError):
    """Nothing stands out from the background, so there is no worm to take the levels from."""


def level_table(cdf: FloatArray, cdf_ref: FloatArray) -> IntArray:
    """For each input level ``i``, the first reference level ``j`` minimising
    ``|cdf[i] - cdf_ref[j]|``: what ``np.argmin`` returns, for a
    non-decreasing ``cdf_ref``.

    The nearest value is the last one below ``cdf[i]`` or the first one at or
    above it. A tie goes to the lower, as ``argmin`` keeps the first of equal
    minima, and a run of equal values answers with its first level.
    """
    n = cdf_ref.size
    above = np.searchsorted(cdf_ref, cdf, side="left")  # first j with cdf_ref[j] >= cdf[i]
    below_value = cdf_ref[np.clip(above - 1, 0, n - 1)]
    above_value = cdf_ref[np.clip(above, 0, n - 1)]
    take_below = (above > 0) & (
        (above == n) | (np.abs(cdf - below_value) <= np.abs(cdf - above_value))
    )
    below_first = np.searchsorted(cdf_ref, below_value, side="left")
    return np.where(take_below, below_first, np.clip(above, 0, n - 1)).astype(np.intp)


def body_mask(
    channels: Sequence[NDArray[np.generic]],
    k: float = 4.0,
    sigma: tuple[float, float, float] = (1, 3, 3),
) -> NDArray[np.bool_]:
    """The worm's body in one volume: each channel smoothed, centred on its own
    background (the median) and scaled by its own background noise (the MAD),
    the channels summed; worm where the sum is above ``k`` noise units. It
    counts dim tissue and haze, not only bright nuclei, and needs no setting
    per microscope. ``sigma`` is in the arrays' own axis order (default z, y, x).
    """
    total: NDArray[np.float32] | None = None
    for ch in channels:
        smooth = gaussian_filter(np.asarray(ch, dtype=np.float32), sigma)
        med = np.median(smooth)
        mad = float(np.median(np.abs(smooth - med))) * 1.4826 + 1e-9
        z = (smooth - med) / mad
        total = z if total is None else total + z
    if total is None:
        raise ValueError("body_mask needs at least one channel")
    return total / np.sqrt(len(channels)) > k


def _levels(stack: ZStack) -> NDArray[np.int64]:
    """The stack as non-negative integer grey levels, Z x C x Y x X."""
    return np.rint(np.clip(stack.data, 0, None)).astype(np.int64)


def _histograms(
    levels: NDArray[np.int64], mask: NDArray[np.bool_] | None
) -> FloatArray:
    """Grey-level counts per channel, shape ``(bins, C)``, over ``mask`` if given."""
    per_channel = [
        np.bincount((levels[:, c] if mask is None else levels[:, c][mask]).ravel())
        for c in range(levels.shape[1])
    ]
    out = np.zeros((max(h.size for h in per_channel), len(per_channel)), dtype=np.float64)
    for c, h in enumerate(per_channel):
        out[: h.size, c] = h
    return out


def reference_histogram(image: ZStack, match_on: MatchOn = WORM) -> FloatArray:
    """Per-channel grey-level counts of a reference image, shape ``(bins, C)``,
    over its worm voxels (``body_mask``) or its whole volume."""
    levels = _levels(image)
    mask = None
    if match_on == WORM:
        mask = body_mask([levels[:, c] for c in range(levels.shape[1])])
        if not mask.any():
            raise NoWormError("no worm found in the reference: nothing stands out from the background")
    return _histograms(levels, mask)


def load_reference_image(path: str | PathLike[str]) -> ZStack:
    """A reference image in the NeuroPAL software's ``.mat`` format: ``data``
    (x, y, z, channel) and ``prefs.RGBW`` (1-based channel numbers)."""
    p = Path(path)
    try:
        mat = loadmat(p)
        data = np.asarray(mat["data"])
        rgbw = np.asarray(mat["prefs"]["RGBW"][0][0]).ravel().astype(int) - 1
    except (KeyError, ValueError, IndexError, TypeError) as exc:
        raise ValueError(f"{p.name}: not a NeuroPAL image .mat ('data' and 'prefs.RGBW')") from exc
    if data.ndim != 4 or rgbw.size not in (3, 4) or rgbw.min() < 0 or rgbw.max() >= data.shape[3]:
        raise ValueError(f"{p.name}: reference data or prefs.RGBW has the wrong shape")
    return ZStack(
        data=data[:, :, :, rgbw].transpose(2, 3, 1, 0).astype(np.float32),
        voxel_size_um=(1.0, 1.0, 1.0),  # not needed for histograms
        channels=tuple("RGBW"[: rgbw.size]),
    )


def load_reference_histogram(
    path: str | PathLike[str] | None = None, match_on: MatchOn = WORM
) -> FloatArray:
    """A reference histogram, shape ``(bins, C)`` with columns R, G, B[, W].

    Args:
        path: ``None`` for the bundled reference (``11_YAaLR``); a NeuroPAL
            image ``.mat`` (its histogram is computed as ``match_on`` says);
            or a ready histogram: NWBelegans' ``ref_histogram.mat``
            (``avg_hist``), a ``.npy``, or a ``.npz`` holding ``worm`` /
            ``whole``, ``avg_hist`` or a single array.
        match_on: which voxels of a reference image are counted
    """
    if match_on not in (WORM, WHOLE):
        raise ValueError(f"match_on must be 'worm' or 'whole', got {match_on!r}")
    p = BUNDLED_REFERENCE if path is None else Path(path)
    suffix = p.suffix.lower()
    if suffix == ".npy":
        return _check_reference(np.load(p))
    if suffix == ".npz":
        with np.load(p) as npz:
            keys = list(npz.files)
            for key in (match_on, HISTOGRAM_KEY):
                if key in keys:
                    return _check_reference(npz[key])
            if len(keys) == 1:
                return _check_reference(npz[keys[0]])
        raise ValueError(f"{p.name}: expected a {match_on!r} or {HISTOGRAM_KEY!r} array, found {keys}")
    if suffix == ".mat":
        mat = loadmat(p, variable_names=[HISTOGRAM_KEY])
        if HISTOGRAM_KEY in mat:
            return _check_reference(mat[HISTOGRAM_KEY])
        return reference_histogram(load_reference_image(p), match_on)
    raise ValueError(f"unsupported reference {p.name!r}: expected .mat, .npy or .npz")


def _check_reference(ref_hist: object) -> FloatArray:
    ref = np.asarray(ref_hist, dtype=np.float64)
    if ref.ndim != 2 or ref.shape[1] not in (3, 4):
        raise ValueError(f"reference histogram must have shape (bins, 3 or 4), got {ref.shape}")
    if (ref < 0).any() or not np.isfinite(ref).all() or (ref.sum(axis=0) <= 0).any():
        raise ValueError("reference histogram must be non-negative counts, some in every channel")
    return ref


def match_histogram(
    stack: ZStack,
    ref_hist: FloatArray | None = None,
    match_on: MatchOn = WORM,
) -> ZStack:
    """Histogram match a stack's R, G, B (and W) channels to a reference.

    Args:
        stack: raw (integer grey level) stack
        ref_hist: reference counts ``(bins, C)``, columns R, G, B[, W]
            (``load_reference_histogram``); ``None`` for the bundled reference
            counted as ``match_on`` says. A stack channel the reference has no
            column for is left as it is.
        match_on: take the image's levels from the worm only (``body_mask``
            over the matched channels) or from the whole volume. The table is
            applied to every voxel either way. Pass a reference counted the
            same way.

    Returns:
        a new stack; matched channels hold reference grey levels
    """
    if match_on not in (WORM, WHOLE):
        raise ValueError(f"match_on must be 'worm' or 'whole', got {match_on!r}")
    ref = load_reference_histogram(None, match_on) if ref_hist is None else _check_reference(ref_hist)
    pairs = [
        (c, "RGBW".index(name))
        for c, name in enumerate(stack.channels)
        if name in "RGBW" and "RGBW".index(name) < ref.shape[1]
    ]
    if not pairs:
        raise ValueError(f"no channel of {stack.channels} to match")

    levels = _levels(stack)
    mask = None
    if match_on == WORM:
        mask = body_mask([levels[:, c] for c, _ in pairs])
        if not mask.any():
            raise NoWormError("no worm found: nothing stands out from the background")

    data = stack.data.copy()
    for c, col in pairs:
        channel = levels[:, c]
        inside = channel if mask is None else channel[mask]
        counts = np.bincount(inside.ravel(), minlength=int(channel.max()) + 1)
        cdf = counts.cumsum() / inside.size
        cdf_ref = ref[:, col].cumsum() / ref[:, col].sum()
        data[:, c] = level_table(cdf, cdf_ref)[channel]
    return ZStack(data=data, voxel_size_um=stack.voxel_size_um, channels=stack.channels)


__all__ = [
    "BUNDLED_REFERENCE",
    "WHOLE",
    "WORM",
    "MatchOn",
    "NoWormError",
    "body_mask",
    "level_table",
    "load_reference_histogram",
    "load_reference_image",
    "match_histogram",
    "reference_histogram",
]

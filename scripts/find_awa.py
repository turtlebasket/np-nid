"""One-off demo: locate AWA in a NeuroPAL structural scan.

    uv run scripts/find_awa.py <scan> [<scan> ...] [--out-dir DIR]

<scan> is a structural scan folder of per-channel TIFFs (see
stat_atlas.split_channels.load_split_channels). Prints, per scan, the voxel
coordinates (x = column, y = row, z = page within a channel's stack) of the
nuclei AutoId assigns to AWAL and AWAR, with their probabilities, and writes
an overlay PNG.

Method:

1. Detect nuclei in the head (x_range) of the R, G, B channels.
2. Find the channelrhodopsin-labelled cells: the strain is NeuroPAL crossed
   with an ASH opsin line whose fluorescent tag makes ASH (soma and dendrite)
   far brighter in the 561 channels than any NeuroPAL nucleus, plus a dimmer
   labelled soma dorsal of it, taken as ASI.
3. Read colours as NeuroPAL_ID does (stat_atlas.composite_tiff.read_colors)
   and run AutoId (stat_atlas.autoid) with ASH and ASI pinned. Its affine
   position and colour fits absorb the worm's size and the scope's colour
   calibration.
   Which side ASH is on is unknown, so AutoId runs with ASH as L and as R and
   the lower-cost fit is reported.

Pinning matters: unpinned, AutoId reaches a lower cost on these scans but
labels the ASH reporter cell some other neuron and places AWA elsewhere.
"""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage as ndi
from skimage.feature import peak_local_max

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))

from stat_atlas.autoid import AutoIdResult, auto_id
from stat_atlas.composite_tiff import ZStack, read_colors
from stat_atlas.simulator import load_atlas
from stat_atlas.split_channels import (
    DEFAULT_XY_UM,
    StructuralScan,
    load_split_channels,
)

FloatArray = NDArray[np.float64]

TARGET = "AWA"
COLOR_KEYS = ("red", "green", "blue")  # atlas color order

# Nucleus detection. C. elegans neuronal nuclei are ~2-3 um across.
NUCLEUS_SIGMA_UM = 0.6
BACKGROUND_SIGMA_UM = 4.0
MIN_SEPARATION_UM = 1.6
# Minimum ratio of the weaker to the stronger in-plane curvature at a peak.
# Nuclei are round (ratio near 1); neurites are tubes (ratio near 0).
MIN_ROUNDNESS = 0.4

# Reporter somas.
SOMA_SIGMA_UM = 1.0
ASI_DISTANCE_UM = (4.0, 12.0)


# %% Detection
@dataclass
class Detections:
    zyx: NDArray[np.intp]  # voxel indices in the full scan
    score: FloatArray  # detection filter response (inf for forced points)


def background_subtracted(stack: NDArray[np.uint16]) -> NDArray[np.float32]:
    a = stack.astype(np.float32)
    return a - np.median(a)


def sigma_px(scan: StructuralScan, um: float) -> tuple[float, float, float]:
    z_um, xy_um, _ = scan.spacing_um
    return (um / z_um, um / xy_um, um / xy_um)


def detect_nuclei(
    scan: StructuralScan,
    x_range: tuple[int, int],
    threshold: float,
    forced: NDArray[np.intp] | None = None,
) -> Detections:
    """Nuclei in x_range of the scan. ``forced`` (Mx3 zyx, full-scan voxels)
    are always included, first, and suppress detections next to them."""
    x0, x1 = x_range
    chans = [background_subtracted(scan.channel(k)[:, :, x0:x1]) for k in COLOR_KEYS]

    # Band-pass each color at nucleus scale, in units of its own noise, and
    # find peaks in each color separately: a NeuroPAL nucleus can be bright
    # in any one of them, and one very bright cell in one color (the ASH
    # reporter) must not hide its neighbours in the others.
    # A small footprint only removes ripples; merge_peaks enforces the
    # nucleus spacing in true 3D distance afterwards.
    sep = sigma_px(scan, MIN_SEPARATION_UM / 2)
    footprint = np.ones([2 * max(1, round(s)) + 1 for s in sep], dtype=bool)
    step = max(1, round(sigma_px(scan, NUCLEUS_SIGMA_UM)[1]))
    found: list[NDArray[np.intp]] = []
    scores: list[FloatArray] = []
    for c in chans:
        band = ndi.gaussian_filter(
            c, sigma_px(scan, NUCLEUS_SIGMA_UM)
        ) - ndi.gaussian_filter(c, sigma_px(scan, BACKGROUND_SIGMA_UM))
        noise = 1.4826 * float(np.median(np.abs(band - np.median(band))))
        snr = band / noise
        p: NDArray[np.intp] = np.asarray(
            peak_local_max(
                snr, footprint=footprint, threshold_abs=threshold, exclude_border=False
            ),
            dtype=np.intp,
        )
        p = p[peak_roundness(snr, p, step) >= MIN_ROUNDNESS]
        found.append(p)
        scores.append(snr[tuple(p.T)].astype(np.float64))
    peaks, score = np.vstack(found), np.concatenate(scores)

    # Forced points first, then peaks strongest first, dropping any closer
    # than MIN_SEPARATION_UM to one already kept.
    if forced is not None and len(forced):
        local = forced - np.array([0, 0, x0])
        peaks = np.vstack((local, peaks))
        score = np.concatenate((np.full(len(local), np.inf), score))
    peaks, score = merge_peaks(peaks, score, np.array(scan.spacing_um))

    return Detections(peaks + np.array([0, 0, x0]), score)


def merge_peaks(
    peaks: NDArray[np.intp], score: FloatArray, um: FloatArray
) -> tuple[NDArray[np.intp], FloatArray]:
    """Greedy non-maximum suppression: keep peaks by descending score unless
    within MIN_SEPARATION_UM of a kept one. Ties keep input order, so
    forced points (score inf) stay first."""
    order = np.argsort(-score, kind="stable")
    kept: list[int] = []
    for i in order:
        if all(
            np.linalg.norm((peaks[i] - peaks[k]) * um) >= MIN_SEPARATION_UM
            for k in kept
        ):
            kept.append(int(i))
    return peaks[kept], score[kept]


def peak_roundness(
    img: NDArray[np.float32], peaks: NDArray[np.intp], step: int
) -> FloatArray:
    """Ratio of the in-plane Hessian eigenvalues at each peak, from central
    differences ``step`` pixels wide."""
    ymax, xmax = img.shape[1] - 1, img.shape[2] - 1
    out = np.empty(len(peaks))
    for i, (z, y, x) in enumerate(peaks):
        ym, yp = max(y - step, 0), min(y + step, ymax)
        xm, xp = max(x - step, 0), min(x + step, xmax)
        c = img[z, y, x]
        dyy = img[z, yp, x] + img[z, ym, x] - 2 * c
        dxx = img[z, y, xp] + img[z, y, xm] - 2 * c
        dxy = (img[z, yp, xp] - img[z, yp, xm] - img[z, ym, xp] + img[z, ym, xm]) / 4
        ev = np.linalg.eigvalsh(np.array([[dyy, dxy], [dxy, dxx]], dtype=np.float64))
        # At a maximum both are negative; ev[0] is the stronger curvature.
        out[i] = ev[1] / ev[0] if ev[0] < 0 else 0.0
    return out


def find_reporter_cells(
    scan: StructuralScan, x_range: tuple[int, int], vnc: str
) -> NDArray[np.intp]:
    """zyx of the ASH reporter soma and, if found, the dimmer labelled soma
    beside it (ASI). Somas are scored by 561 signal minus green signal, which
    drops objects bright in every channel (autofluorescent puncta)."""
    x0, x1 = x_range

    def norm(key: str) -> NDArray[np.float32]:
        c = ndi.gaussian_filter(
            background_subtracted(scan.channel(key)[:, :, x0:x1]),
            sigma_px(scan, SOMA_SIGMA_UM),
        )
        return c / np.percentile(c, 99.9)

    score = norm("white") - norm("green")
    sep = sigma_px(scan, MIN_SEPARATION_UM)
    footprint = np.ones([2 * max(1, round(s)) + 1 for s in sep], dtype=bool)
    peaks = peak_local_max(score, footprint=footprint, num_peaks=10)
    ash = peaks[0]

    # ASI sits ~6 um dorsal of ASH (dorsal is image -y when the cord is down).
    um = np.array(scan.spacing_um)
    dorsal = -1 if vnc == "down" else 1
    lo, hi = ASI_DISTANCE_UM
    for p in peaks[1:]:
        d = float(np.linalg.norm((p - ash) * um))
        if lo <= d <= hi and (p[1] - ash[1]) * dorsal > 0:
            return np.array([ash, p]) + np.array([0, 0, x0])
    return np.array([ash]) + np.array([0, 0, x0])


# %% Identification
@dataclass
class SideFit:
    side: str  # ASH's side in this fit
    result: AutoIdResult


def identify(
    scan: StructuralScan, det: Detections, n_reporters: int, atlas: dict[str, Any]
) -> list[SideFit]:
    """AutoId with the reporter cells pinned as ASH (and ASI), once per side,
    lowest cost first."""
    stack = ZStack(
        data=scan.rgbw().transpose(1, 0, 2, 3).astype(np.float32),
        voxel_size_um=scan.spacing_um,
        channels=("R", "G", "B", "W"),
    )
    colors = read_colors(stack, det.zyx)
    # x, y, z in um
    positions = (det.zyx * np.array(scan.spacing_um, dtype=np.float64))[:, ::-1]
    fits = []
    for side in "LR":
        known = {0: "ASH" + side}
        if n_reporters > 1:
            known[1] = "ASI" + side
        fits.append(SideFit(side, auto_id(atlas, positions, colors, known)))
    return sorted(fits, key=lambda f: f.result.cost)


# %% Output
def save_overlay(
    scan: StructuralScan,
    det: Detections,
    labels: dict[int, str],
    x_range: tuple[int, int],
    out: Path,
) -> None:
    """MIP of the R, G, B channels over x_range with all detections dotted
    and the labelled ones circled."""
    from PIL import Image, ImageDraw

    x0, x1 = x_range
    k = 2  # upscale for legible labels
    rgb = []
    for key in COLOR_KEYS:
        mip = background_subtracted(scan.channel(key)[:, :, x0:x1]).max(0)
        rgb.append(np.clip(mip / np.percentile(mip, 99.5), 0, 1))
    img = Image.fromarray((np.stack(rgb, -1) * 255).astype(np.uint8))
    img = img.resize((img.width * k, img.height * k))
    draw = ImageDraw.Draw(img)

    for i, (z, y, x) in enumerate(det.zyx):
        u, v = (x - x0) * k, y * k
        if i in labels:
            draw.ellipse((u - 14, v - 14, u + 14, v + 14), outline="yellow", width=2)
            draw.text((u + 16, v - 6), f"{labels[i]} z{z}", fill="yellow")
        else:
            draw.ellipse((u - 3, v - 3, u + 3, v + 3), outline=(150, 150, 150))
    img.save(out)


def ventral_cord_side(scan_path: Path) -> str:
    """vnc_orientation from the run's *_metadata.json (gooey_args)."""
    for d in (scan_path.parent, scan_path.parent.parent):
        for f in d.glob("*_metadata.json"):
            if f.name.startswith("._"):
                continue
            args = json.loads(f.read_text()).get("gooey_args", {})
            if "vnc_orientation" in args:
                return args["vnc_orientation"]
    return "down"


def fmt(zyx: NDArray[np.intp]) -> str:
    z, y, x = zyx
    return f"(x={x}, y={y}, z={z})"


def fmt_candidates(result: AutoIdResult, i: int, n: int = 3) -> str:
    return ", ".join(
        f"{c} {p:.2f}"
        for c, p in zip(result.candidates[i][:n], result.probs[i, :n], strict=True)
    )


def run(scan_path: Path, args: argparse.Namespace, atlas: dict[str, Any]) -> None:
    scan = load_split_channels(scan_path, xy_um=args.xy_um)
    vnc = args.vnc or ventral_cord_side(scan_path)
    x_range = args.x_range

    print(f"\n== {scan_path}")
    print(f"   ventral cord {vnc}, {scan.xy_um} um/px, {scan.z_um} um/plane")
    reporters = find_reporter_cells(scan, x_range, vnc)
    det = detect_nuclei(scan, x_range, args.threshold, reporters)
    print(f"   {len(det.zyx)} nuclei in x {x_range[0]}:{x_range[1]}")
    print(f"   ASH reporter soma  {fmt(det.zyx[0])}")
    if len(reporters) > 1:
        print(f"   ASI reporter soma  {fmt(det.zyx[1])}")
    else:
        print("   no second reporter soma (ASI) found; pinning ASH only")

    fits = identify(scan, det, len(reporters), atlas)
    print(
        "   AutoId cost with ASH as "
        + ", ".join(f"{f.side}: {f.result.cost:.0f}" for f in fits)
        + f"  (using ASH{fits[0].side})"
    )

    labels = {0: "ASH", **({1: "ASI"} if len(reporters) > 1 else {})}
    for f in fits:
        print(f"   ASH{f.side} fit{' (best)' if f is fits[0] else ''}:")
        for target in (TARGET + "L", TARGET + "R"):
            hits = [i for i, n in enumerate(f.result.ids) if n == target]
            for i in hits:
                print(
                    f"     {target} {fmt(det.zyx[i])}  [{fmt_candidates(f.result, i)}]"
                )
                if f is fits[0]:
                    labels[i] = target
            if not hits:
                print(f"     {target} not assigned")

    out = args.out_dir / f"awa_{scan_path.name}.png"
    save_overlay(scan, det, labels, x_range, out)
    print(f"   overlay: {out}")


def main() -> None:
    p = argparse.ArgumentParser(description="Locate AWA in a NeuroPAL structural scan.")
    p.add_argument("scans", nargs="+", type=Path, help="structural scan folders")
    p.add_argument(
        "--x-range",
        default="800:1700",
        type=lambda s: tuple(int(v) for v in s.split(":")),
        help="x pixel range holding the head neurons (excludes gut autofluorescence)",
    )
    p.add_argument("--xy-um", type=float, default=DEFAULT_XY_UM)
    p.add_argument(
        "--threshold",
        type=float,
        default=20.0,
        help="detection threshold, in noise units of each band-passed channel",
    )
    p.add_argument("--vnc", choices=("up", "down"), help="default: run metadata")
    p.add_argument("--atlas", type=Path, default=ROOT / "data/atlas_xx_rgb.mat")
    p.add_argument("--out-dir", type=Path, default=Path.cwd())
    args = p.parse_args()

    atlas = load_atlas(str(args.atlas), "head")
    for s in args.scans:
        run(s, args, atlas)


if __name__ == "__main__":
    main()

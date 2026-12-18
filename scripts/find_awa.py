"""Locate AWA in a NeuroPAL structural scan using universal preprocessing.

    uv run scripts/find_awa.py [--method METHOD ...] <scan> [<scan> ...] [--out-dir DIR]

<scan> is a structural scan folder of per-channel TIFFs (see
``neuron_id.split_channels.load_split_channels``). Uses the shared
``neuron_id`` preprocessing pipeline (metadata orientation, pan-neuronal
W-channel gut-autofluorescence gating, nose-anchored head selection, robust
head-level colour calibration, and constrained-roll anatomical pre-orientation)
and runs each requested identification method (e.g. ``--method stat_atlas``,
``--method crf_id``) without strain-specific reporter pinning.
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))

from neuron_id import (
    DEFAULT_SCOPE_HANDEDNESS,
    HeadDetections,
    IdResult,
    WormOrientation,
    detect_head_nuclei,
    list_methods,
    load_any_atlas,
    load_scan_metadata,
)
from neuron_id import identify as run_id_method
from neuron_id.split_channels import StructuralScan, load_split_channels

TARGET = "AWA"
COLOR_KEYS = ("red", "green", "blue")


def _background_subtracted(stack: NDArray[np.uint16]) -> NDArray[np.float32]:
    a = stack.astype(np.float32)
    return a - np.median(a)


def save_overlay(
    scan: StructuralScan,
    det: HeadDetections,
    labels: dict[int, str],
    out: Path,
    x_range: tuple[int, int] | None = None,
) -> None:
    """MIP of the R, G, B channels over the head region with all detected
    head nuclei dotted and target labels circled."""
    from PIL import Image, ImageDraw

    nx = scan.data.shape[3]
    if x_range is not None:
        x0, x1 = x_range
    else:
        xs = det.zyx[:, 2]
        x0 = max(0, int(xs.min()) - 60)
        x1 = min(nx, int(xs.max()) + 60)

    k = 2  # upscale for legible labels
    rgb = []
    for key in COLOR_KEYS:
        mip = _background_subtracted(scan.channel(key)[:, :, x0:x1]).max(0)
        scale = float(np.percentile(mip, 99.5))
        rgb.append(np.clip(mip / max(scale, 1e-6), 0, 1))
    img = Image.fromarray((np.stack(rgb, -1) * 255).astype(np.uint8))
    img = img.resize((img.width * k, img.height * k))
    draw = ImageDraw.Draw(img)

    for i, (z, y, x) in enumerate(det.zyx):
        if not (x0 <= x < x1):
            continue
        u, v = (int(x) - x0) * k, int(y) * k
        if i in labels:
            draw.ellipse((u - 14, v - 14, u + 14, v + 14), outline="yellow", width=2)
            draw.text((u + 16, v - 6), f"{labels[i]} z{z}", fill="yellow")
        else:
            draw.ellipse((u - 3, v - 3, u + 3, v + 3), outline=(150, 150, 150))
    img.save(out)


def fmt(zyx: NDArray[np.intp]) -> str:
    z, y, x = zyx
    return f"(x={x}, y={y}, z={z})"


def fmt_candidates(result: IdResult, i: int, n: int = 3) -> str:
    return ", ".join(
        f"{c} {p:.2f}"
        for c, p in zip(result.candidates[i][:n], result.probs[i, :n], strict=True)
    )


def _parse_handedness(raw: str) -> Literal[1, -1] | None:
    if raw == "auto":
        return None
    return 1 if int(raw) > 0 else -1


def run(scan_path: Path, args: argparse.Namespace, atlas: Any) -> None:
    meta = load_scan_metadata(scan_path)
    xy_um = args.xy_um if args.xy_um is not None else meta.xy_um
    scan = load_split_channels(scan_path, xy_um=xy_um, z_um=meta.z_um)
    nose = args.nose or meta.nose_orientation
    vnc = args.vnc or meta.vnc_orientation
    scope_h = _parse_handedness(args.scope_handedness)
    methods: list[str] = args.method or ["stat_atlas"]

    orientation = WormOrientation(
        nose=nose,
        vnc=vnc,
        scope_handedness=scope_h,
        roll_window_deg=args.roll_window,
    )

    print(f"\n== {scan_path}")
    print(
        f"   nose={nose}, vnc={vnc}, h_scope={scope_h}, "
        f"roll=±{orientation.effective_roll_window_deg:.0f} deg, "
        f"objective={meta.objective or 'unknown'} ({scan.xy_um} um/px, {scan.z_um} um/plane)"
    )

    det = detect_head_nuclei(
        scan,
        atlas,
        nose=nose,
        threshold=args.threshold,
        w_snr_threshold=args.w_threshold,
        x_range=args.x_range,
    )
    print(
        f"   detections: {det.n_total_rgb} RGB -> "
        f"{det.n_after_w_gate} after W-SNR>={det.w_threshold:.1f} -> "
        f"{len(det.zyx)} head nuclei"
    )

    for method in methods:
        res = run_id_method(
            method,
            atlas,
            det.positions_um,
            det.colors,
            orientation=orientation,
        )
        print(
            f"   [{method}] cost={res.cost:.1f} "
            f"(theta={res.meta.get('theta_deg', 0.0):+.1f} deg, "
            f"h={res.meta.get('chirality', scope_h)})"
        )
        labels: dict[int, str] = {}
        for target in (TARGET + "L", TARGET + "R"):
            hits = [i for i, n in enumerate(res.ids) if n == target]
            for i in hits:
                print(f"     {target} {fmt(det.zyx[i])}  [{fmt_candidates(res, i)}]")
                labels[i] = target
            if not hits:
                print(f"     {target} not assigned")

        out = args.out_dir / f"awa_{method}_{scan_path.name}.png"
        save_overlay(scan, det, labels, out, x_range=args.x_range)
        print(f"   overlay: {out}")


def main() -> None:
    available_methods = list_methods()
    p = argparse.ArgumentParser(description="Locate AWA in a NeuroPAL structural scan.")
    p.add_argument("scans", nargs="+", type=Path, help="structural scan folders")
    p.add_argument(
        "--method",
        action="append",
        choices=available_methods,
        help=(
            "identification method to run (repeatable to run multiple methods; "
            f"default: stat_atlas; available: {', '.join(available_methods)})"
        ),
    )
    p.add_argument(
        "--x-range",
        default=None,
        type=lambda s: tuple(int(v) for v in s.split(":")),
        help="optional x pixel crop (default: full frame with W-channel gating + head selection)",
    )
    p.add_argument(
        "--xy-um",
        type=float,
        default=None,
        help="xy pixel size in microns (default: inferred from metadata objective/binning)",
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=20.0,
        help="RGB detection threshold, in noise units of each band-passed channel",
    )
    p.add_argument(
        "--w-threshold",
        type=float,
        default=None,
        help="pan-neuronal W-channel SNR gate (default: adaptive Otsu on log10 W-SNR)",
    )
    p.add_argument(
        "--nose",
        choices=("left", "right", "up", "down"),
        help="nose direction (default: run metadata)",
    )
    p.add_argument(
        "--vnc",
        choices=("up", "down", "other"),
        help="ventral nerve cord orientation (default: run metadata)",
    )
    p.add_argument(
        "--scope-handedness",
        choices=("1", "-1", "auto"),
        default=str(DEFAULT_SCOPE_HANDEDNESS),
        help=(
            "microscope voxel-frame handedness h_scope in {1, -1, auto} "
            f"(default: {DEFAULT_SCOPE_HANDEDNESS})"
        ),
    )
    p.add_argument(
        "--roll-window",
        type=float,
        default=45.0,
        help="roll search half-width in degrees around VNC orientation (default: 45)",
    )
    p.add_argument("--atlas", type=Path, default=ROOT / "data/atlas_xx_rgb.mat")
    p.add_argument("--out-dir", type=Path, default=Path.cwd())
    args = p.parse_args()

    atlas = load_any_atlas(args.atlas, "head")
    for s in args.scans:
        run(s, args, atlas)


if __name__ == "__main__":
    main()

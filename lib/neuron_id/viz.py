"""Visualization helpers for ``ScanResult`` outputs (z-plane snapshots)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from os import PathLike
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .composite_tiff import ZStack
from .scan import ScanResult, match_neurons


def _normalize_rgb_plane(
    stack: ZStack, z: int, x0: int, x1: int
) -> NDArray[np.uint8]:
    """Extract plane ``z`` RGB channels normalized against whole-volume scale."""
    rgb: list[NDArray[np.float32]] = []
    for c_idx in range(min(3, stack.data.shape[1])):
        vol = stack.data[:, c_idx, :, x0:x1]
        med = float(np.median(vol))
        plane = stack.data[z, c_idx, :, x0:x1] - med
        scale = float(np.percentile(np.maximum(vol - med, 0.0), 99.5))
        if scale <= 1e-6:
            scale = max(float(plane.max()), 1.0)
        rgb.append(np.clip(plane / scale, 0.0, 1.0))
    while len(rgb) < 3:
        rgb.append(np.zeros_like(rgb[0]))
    return (np.stack(rgb, axis=-1) * 255.0).astype(np.uint8)


def save_z_snapshots(
    scan_result: ScanResult,
    queries: Sequence[str],
    out_dir: str | PathLike[str] = ".",
    *,
    upscale: int = 2,
) -> tuple[list[Path], dict[int, str]]:
    """Dump one RGB PNG per unique z-plane containing any queried neuron(s).

    Args:
        scan_result: identification result produced by ``identify_scan``.
        queries: neuron names or classes (e.g. ``["AWA"]``, ``["AWAL", "RID"]``).
        out_dir: directory where PNG files are written (created if absent).
        upscale: integer nearest-neighbor upscale factor for legibility.

    Returns:
        ``(written_paths, matched_index_to_name)``.
    """
    from PIL import Image, ImageDraw

    matched = match_neurons(scan_result, queries)
    if not matched:
        return [], matched

    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)
    scan = scan_result.scan
    result = scan_result.result
    _, _, _, width = scan.stack.data.shape

    if scan.x_range is not None:
        x0, x1 = scan.x_range
    elif len(scan.zyx) > 0 and width > 1024:
        pad = 80
        x0 = max(0, int(scan.zyx[:, 2].min()) - pad)
        x1 = min(width, int(scan.zyx[:, 2].max()) + pad)
    else:
        x0, x1 = 0, width

    by_z: dict[int, list[int]] = defaultdict(list)
    for idx in matched:
        z_plane = int(scan.zyx[idx, 0])
        by_z[z_plane].append(idx)

    stem = scan.source.stem if scan.source.is_file() else scan.source.name
    written: list[Path] = []

    for z_plane in sorted(by_z):
        target_indices = sorted(by_z[z_plane], key=lambda i: matched[i])
        rgb_u8 = _normalize_rgb_plane(scan.stack, z_plane, x0, x1)
        img = Image.fromarray(rgb_u8)
        img = img.resize((img.width * upscale, img.height * upscale))
        draw = ImageDraw.Draw(img)

        # Lightly mark other detected head nuclei on this optical plane for context.
        target_set = set(target_indices)
        for i, (dz, dy, dx) in enumerate(scan.zyx):
            if int(dz) != z_plane or i in target_set:
                continue
            if not (x0 <= int(dx) < x1):
                continue
            u, v = (int(dx) - x0) * upscale, int(dy) * upscale
            draw.ellipse((u - 4, v - 4, u + 4, v + 4), outline=(140, 140, 140), width=1)

        # Highlight and label the requested neuron(s) on this plane.
        names_on_plane: list[str] = []
        for idx in target_indices:
            dz, dy, dx = (int(v) for v in scan.zyx[idx])
            name = matched[idx]
            prob = float(result.probs[idx, 0]) if result.probs.size else 0.0
            names_on_plane.append(name)

            u, v = (dx - x0) * upscale, dy * upscale
            r = 14
            draw.ellipse((u - r, v - r, u + r, v + r), outline="yellow", width=2)
            label = f"{name} ({prob:.2f}) x={dx},y={dy}"
            tx = min(u + r + 4, max(4, img.width - 220))
            ty = max(18, min(v - 6, img.height - 16))
            draw.rectangle(
                (tx - 2, ty - 2, tx + len(label) * 6 + 4, ty + 12), fill=(0, 0, 0)
            )
            draw.text((tx, ty), label, fill="yellow")

        header = f"{stem} | {scan_result.method} | z={z_plane} | {', '.join(names_on_plane)}"
        draw.rectangle(
            (0, 0, min(img.width, len(header) * 6 + 12), 16), fill=(0, 0, 0)
        )
        draw.text((4, 2), header, fill=(220, 220, 220))

        tag = "_".join(names_on_plane)
        out_path = out_path_dir / f"{stem}_{scan_result.method}_z{z_plane:02d}_{tag}.png"
        img.save(out_path)
        written.append(out_path)

    return written, matched


__all__ = ["save_z_snapshots"]

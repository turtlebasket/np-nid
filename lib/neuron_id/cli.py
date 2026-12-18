"""Command-line interface (``nid``) for np-nid.

A thin CLI wrapper over the ``neuron_id`` Python SDK:
    nid identify <scan> [--method METHOD ...] [--atlas ATLAS] [--snapshot-z NEURON ...]
    nid methods
    nid atlases [ATLAS] [--fetch ALIAS|all]
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast

from . import (
    DEFAULT_ATLAS,
    DEFAULT_SCOPE_HANDEDNESS,
    Pin,
    ScanResult,
    WormOrientation,
    atlas_status,
    default_data_dir,
    describe_atlas,
    fetch_atlas,
    format_csv,
    format_json,
    format_table,
    get_method_description,
    identify_scan,
    list_atlases,
    list_methods,
    load_any_atlas,
    load_scan,
    match_neurons,
    resolve_atlas_path,
    save_z_snapshots,
)
from .split_channels import DEFAULT_XY_UM, DEFAULT_Z_UM

# Backwards-compatible alias for earlier CLI imports.
match_neuron_targets = match_neurons

POINT_CLOUD_NOTICE = (
    "Note: nid currently accepts microscope image stacks (composite .tif/.tiff "
    "hyperstacks or split-channel scan folders). Pre-detected point-cloud "
    "inputs (.csv/.npz) are not yet supported in the CLI—use "
    "neuron_id.identify(...) from Python."
)


# %% Argument parsing helpers
def _parse_x_range(spec: str) -> tuple[int, int]:
    parts = spec.split(":")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            f"expected START:END for --x-range, got {spec!r}"
        )
    try:
        x0, x1 = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid integer in --x-range {spec!r}"
        ) from exc
    if x0 < 0 or x1 <= x0:
        raise argparse.ArgumentTypeError(
            f"--x-range requires 0 <= START < END, got {spec!r}"
        )
    return (x0, x1)


def _parse_voxel_size(spec: str) -> tuple[float, float, float]:
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            f"expected Z,Y,X microns for --voxel-size, got {spec!r}"
        )
    try:
        z, y, x = (float(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid float in --voxel-size {spec!r}"
        ) from exc
    if z <= 0 or y <= 0 or x <= 0:
        raise argparse.ArgumentTypeError("--voxel-size values must be positive")
    return (z, y, x)


def _parse_channel_order(spec: str) -> tuple[int, ...]:
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    try:
        order = tuple(int(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid channel index in --channel-order {spec!r}"
        ) from exc
    if len(order) not in (3, 4):
        raise argparse.ArgumentTypeError(
            "--channel-order needs 3 (R,G,B) or 4 (R,G,B,W) integer indices"
        )
    return order


def _parse_known(items: Sequence[str] | None) -> dict[int, str] | None:
    if not items:
        return None
    known: dict[int, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(
                f"invalid --known entry {item!r}; expected INDEX=NAME (e.g. 0=ASHL)"
            )
        idx_s, name = item.split("=", 1)
        idx = int(idx_s.strip())
        name = name.strip()
        if not name:
            raise ValueError(f"empty neuron name in --known {item!r}")
        known[idx] = name
    return known


def _parse_pins(items: Sequence[str] | None) -> list[Pin]:
    if not items:
        return []
    pins: list[Pin] = []
    for item in items:
        if "=" not in item:
            raise ValueError(
                f"invalid --pin entry {item!r}; expected X,Y,Z=NAME (e.g. 959,179,14=ASHR)"
            )
        coord_s, name = item.split("=", 1)
        name = name.strip()
        if not name:
            raise ValueError(f"empty neuron name in --pin {item!r}")
        parts = [p.strip() for p in coord_s.split(",")]
        if len(parts) != 3:
            raise ValueError(
                f"invalid coordinates in --pin {item!r}; expected X,Y,Z=NAME"
            )
        try:
            x, y, z = (float(p) for p in parts)
        except ValueError as exc:
            raise ValueError(f"non-numeric coordinates in --pin {item!r}") from exc
        pins.append(Pin(x=x, y=y, z=z, name=name))
    return pins


def _parse_handedness(raw: str) -> Literal[1, -1] | None:
    if raw == "auto":
        return None
    return 1 if int(raw) > 0 else -1


def _expand_neuron_queries(raw_queries: Sequence[str] | None) -> list[str]:
    if not raw_queries:
        return []
    out: list[str] = []
    for entry in raw_queries:
        for part in entry.split(","):
            token = part.strip()
            if token:
                out.append(token)
    return out


# %% Subcommand handlers
def _cmd_identify(args: argparse.Namespace) -> int:
    atlas_path = resolve_atlas_path(args.atlas)
    atlas = load_any_atlas(atlas_path, bodypart=args.bodypart)
    scan = load_scan(
        args.input,
        atlas=atlas,
        bodypart=args.bodypart,
        nose=args.nose,
        vnc=args.vnc,
        x_range=args.x_range,
        voxel_size=args.voxel_size,
        xy_um=args.xy_um,
        z_um=args.z_um,
        channel_order=args.channel_order,
        detect_channel=args.detect_channel,
        threshold=args.threshold,
        w_threshold=args.w_threshold,
        hist_match=args.hist_match,
        hist_match_on=args.hist_match_on,
        warn=lambda msg: print(f"note: {msg}", file=sys.stderr),
    )

    known = _parse_known(args.known)
    pins = _parse_pins(args.pin)
    queries = _expand_neuron_queries(args.snapshot_z)
    methods: list[str] = args.method or ["stat_atlas"]

    scope_h = _parse_handedness(args.scope_handedness)
    orientation: WormOrientation | None = None
    if scan.nose is not None or scan.vnc is not None:
        orientation = WormOrientation(
            nose=scan.nose,
            vnc=scan.vnc,
            scope_handedness=scope_h,
            roll_window_deg=args.roll_window,
        )

    runs: list[ScanResult] = []
    snapshots_by_method: dict[str, Sequence[Path]] = {}
    for method in methods:
        sr = identify_scan(
            scan,
            method=method,
            atlas=atlas,
            bodypart=args.bodypart,
            orientation=orientation,
            known=known,
            pins=pins,
            pin_tol_um=args.pin_tol_um,
        )
        sr.atlas = atlas_path.name
        runs.append(sr)
        if queries:
            snaps, _ = save_z_snapshots(sr, queries, out_dir=args.out_dir)
            snapshots_by_method[method] = snaps

    fmt = args.format
    if fmt is None:
        if args.out is not None and args.out.suffix.lower() == ".json":
            fmt = "json"
        elif args.out is not None and args.out.suffix.lower() == ".csv":
            fmt = "csv"
        else:
            fmt = "table"

    if fmt == "json":
        text = format_json(
            runs, top_k=args.top_k, snapshots_by_method=snapshots_by_method
        )
    elif fmt == "csv":
        text = format_csv(runs, top_k=args.top_k)
    else:
        text = format_table(
            runs,
            top_k=args.top_k,
            queries=queries,
            snapshots_by_method=snapshots_by_method,
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
        print(f"wrote {fmt} results to {args.out}", file=sys.stderr)
        if queries:
            for method, snaps in snapshots_by_method.items():
                for snap in snaps:
                    print(f"[{method}] snapshot: {snap}", file=sys.stderr)
    else:
        sys.stdout.write(text)

    return 0


def _cmd_methods(_args: argparse.Namespace) -> int:
    print("Registered neuron identification methods:")
    for name in list_methods():
        desc = get_method_description(name) or "Custom registered method"
        print(f"  {name:<14} {desc}")
    return 0


def _cmd_atlases(args: argparse.Namespace) -> int:
    if args.fetch is not None:
        targets = (
            [spec.alias for spec in list_atlases()]
            if args.fetch == "all"
            else [args.fetch]
        )
        for alias in targets:
            path = fetch_atlas(alias, force=args.force)
            print(f"fetched {alias}: {path}")
        return 0

    if args.atlas is not None:
        path = resolve_atlas_path(args.atlas)
        atlas = load_any_atlas(path, bodypart=args.bodypart)
        info = describe_atlas(atlas)
        print(f"Atlas: {path}")
        print(f"  format:         {info['format']}")
        print(f"  bodypart:       {info['bodypart']}")
        print(f"  neurons:        {info['neurons']}")
        print(f"  color_channels: {info['color_channels']}")
        if info["source"]:
            print(f"  source:         {info['source']}")
        if info["description"]:
            print(f"  description:    {info['description']}")
        return 0

    print(f"Atlas catalog (default: {DEFAULT_ATLAS}, cache: {default_data_dir()}):")
    for spec in list_atlases():
        status = atlas_status(spec.alias)
        marker = " *" if spec.alias == DEFAULT_ATLAS else "  "
        print(
            f"{marker}{spec.alias:<12} [{status.location:<6}]  "
            f"{spec.neurons} neurons, {spec.color_channels} color ch "
            f"({spec.filename})"
        )
    return 0


# %% Argument parser & entrypoint
def build_parser() -> argparse.ArgumentParser:
    available_methods = list_methods()
    parser = argparse.ArgumentParser(
        prog="nid",
        description="Neuron-ID (nid): C. elegans whole-brain neuron identification CLI.",
        epilog=POINT_CLOUD_NOTICE,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # nid identify
    p_id = sub.add_parser(
        "identify",
        aliases=["id"],
        help="Identify all neurons in a NeuroPAL composite TIFF or split-channel scan folder.",
        description=(
            "Detect head nuclei and run whole-brain neuron identification across "
            "one or more registered methods. Outputs all identified neurons by "
            "default; pass --snapshot-z to also dump labeled z-plane PNGs for "
            "specific neurons of interest."
        ),
        epilog=POINT_CLOUD_NOTICE,
    )
    p_id.add_argument(
        "input",
        type=Path,
        help="Composite .tif/.tiff hyperstack or split-channel structural scan folder.",
    )
    p_id.add_argument(
        "-m",
        "--method",
        action="append",
        choices=available_methods,
        help=(
            "Identification method (repeatable to compare methods; "
            f"default: stat_atlas; available: {', '.join(available_methods)})."
        ),
    )
    p_id.add_argument(
        "-a",
        "--atlas",
        default=DEFAULT_ATLAS,
        help=(
            f"Atlas file path (.npz/.mat) or catalog alias "
            f"(default: {DEFAULT_ATLAS}; see `nid atlases`)."
        ),
    )
    p_id.add_argument(
        "--bodypart",
        default="head",
        help="Atlas bodypart for StatAtlas .mat files (default: head).",
    )
    p_id.add_argument(
        "--nose",
        choices=("left", "right", "up", "down"),
        help="Direction the worm's nose points (default: read from *_metadata.json if present).",
    )
    p_id.add_argument(
        "--vnc",
        choices=("up", "down", "other"),
        help="Ventral nerve cord side (default: read from *_metadata.json if present).",
    )
    p_id.add_argument(
        "--scope-handedness",
        choices=("1", "-1", "auto"),
        default=str(DEFAULT_SCOPE_HANDEDNESS),
        help=(
            "Microscope voxel-frame handedness h_scope in {1, -1, auto} "
            f"(default: {DEFAULT_SCOPE_HANDEDNESS})."
        ),
    )
    p_id.add_argument(
        "--roll-window",
        type=float,
        default=45.0,
        help="Roll search half-width in degrees around VNC orientation (default: 45).",
    )
    p_id.add_argument(
        "--x-range",
        type=_parse_x_range,
        help="Restrict detections to x pixel range START:END (e.g. 800:1700).",
    )
    p_id.add_argument(
        "--voxel-size",
        type=_parse_voxel_size,
        help="Voxel spacing in microns as Z,Y,X (e.g. 1.0,0.1604,0.1604).",
    )
    p_id.add_argument(
        "--xy-um",
        type=float,
        help=f"XY pixel size in microns (default: metadata or {DEFAULT_XY_UM}).",
    )
    p_id.add_argument(
        "--z-um",
        type=float,
        help=f"Z step in microns (default: metadata or {DEFAULT_Z_UM}).",
    )
    p_id.add_argument(
        "--channel-order",
        type=_parse_channel_order,
        help="Composite TIFF channel indices as R,G,B[,W] when LUTs are absent.",
    )
    p_id.add_argument(
        "--detect-channel",
        choices=("R", "G", "B", "W"),
        help="Detection channel for composite TIFFs (default: W if present, else R).",
    )
    p_id.add_argument(
        "--threshold",
        type=float,
        help="Nucleus detection threshold (SNR for split-channel scans; DoG strength for TIFFs).",
    )
    p_id.add_argument(
        "--w-threshold",
        type=float,
        help="Pan-neuronal W-channel SNR gate for split-channel scans (default: auto Otsu).",
    )
    p_id.add_argument(
        "--hist-match",
        nargs="?",
        const=True,
        default=False,
        metavar="REF",
        help=(
            "Histogram match the colour channels to a reference NeuroPAL image before "
            "reading colours (as the npex Vizi filter does). Without REF: the bundled "
            "reference (11_YAaLR). REF: a NeuroPAL image .mat, or a histogram "
            "(.npy/.npz, or NWBelegans ref_histogram.mat)."
        ),
    )
    p_id.add_argument(
        "--hist-match-on",
        choices=("worm", "whole"),
        default="worm",
        help="Count grey levels over the worm only (default) or the whole volume (as eats-worm).",
    )
    p_id.add_argument(
        "--known",
        action="append",
        metavar="IDX=NAME",
        help="Pin a known neuron landmark by detection index (off by default; repeatable, e.g. 0=ASHL).",
    )
    p_id.add_argument(
        "--pin",
        action="append",
        metavar="X,Y,Z=NAME",
        help="Pin a known neuron landmark by voxel coordinates (off by default; repeatable, e.g. 959,179,14=ASHR).",
    )
    p_id.add_argument(
        "--pin-tol-um",
        type=float,
        default=3.0,
        help="Max 3D distance in microns when matching --pin X,Y,Z=NAME to a detected nucleus (default: 3.0).",
    )
    p_id.add_argument(
        "--snapshot-z",
        action="append",
        metavar="NEURON",
        help=(
            "Dump labeled RGB PNG image(s) of the z-plane(s) containing the "
            "given neuron(s) of interest (repeatable or comma-separated; e.g. "
            "--snapshot-z AWA matches AWAL and AWAR, --snapshot-z AWAL matches AWAL)."
        ),
    )
    p_id.add_argument(
        "--out-dir",
        type=Path,
        default=Path.cwd(),
        help="Directory for --snapshot-z PNG images (default: current directory).",
    )
    p_id.add_argument(
        "--format",
        choices=("table", "json", "csv"),
        help="Output format (default: inferred from -o extension, or table).",
    )
    p_id.add_argument(
        "-o",
        "--out",
        type=Path,
        help="Write full identification results to PATH instead of stdout.",
    )
    p_id.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top candidate IDs to show per neuron (default: 3).",
    )
    p_id.set_defaults(func=_cmd_identify)

    # nid methods
    p_methods = sub.add_parser(
        "methods",
        help="List registered neuron identification methods.",
    )
    p_methods.set_defaults(func=_cmd_methods)

    # nid atlases
    p_atlases = sub.add_parser(
        "atlases",
        help="List catalogued atlases, inspect one, or pre-fetch into cache.",
    )
    p_atlases.add_argument(
        "atlas",
        nargs="?",
        help="Optional atlas alias or file path to inspect in detail.",
    )
    p_atlases.add_argument(
        "--fetch",
        metavar="ALIAS|all",
        help="Download a catalogued atlas (or 'all') into the local cache directory.",
    )
    p_atlases.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the atlas already exists in cache (with --fetch).",
    )
    p_atlases.add_argument(
        "--bodypart",
        default="head",
        help="Bodypart to inspect in StatAtlas .mat files (default: head).",
    )
    p_atlases.set_defaults(func=_cmd_atlases)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    func = cast(Any, args.func)
    try:
        return int(func(args))
    except (FileNotFoundError, KeyError, NotADirectoryError, ValueError) as exc:
        print(f"nid: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

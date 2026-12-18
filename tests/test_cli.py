"""Tests for the ``nid`` command-line interface (``neuron_id.cli``)."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import tifffile
from neuron_id import IdResult, register_method
from neuron_id.cli import (
    DEFAULT_ATLAS,
    main,
    match_neuron_targets,
    resolve_atlas_path,
)
from neuron_id.registry import _REGISTRY
from neuron_id.split_channels import NEUROPAL_CHANNELS
from PIL import Image


def _lut(rgb: tuple[int, int, int]) -> np.ndarray:
    ramp = np.arange(256, dtype=np.uint8)
    return np.stack([ramp * (c // 255) for c in rgb]).astype(np.uint8)


def _write_synthetic_composite_tiff(path: Path) -> tuple[Path, list[tuple[int, int, int]]]:
    """Write a compact ZCYX ImageJ hyperstack with 12 clear Gaussian nuclei."""
    rng = np.random.default_rng(7)
    shape_zyx = (12, 96, 160)
    centres = [
        (3, 24, 24),
        (3, 56, 32),
        (4, 34, 50),
        (4, 68, 54),
        (5, 28, 72),
        (5, 62, 78),
        (6, 40, 96),
        (6, 72, 102),
        (7, 30, 118),
        (7, 58, 122),
        (8, 44, 136),
        (9, 52, 144),
    ]
    vol = np.full((shape_zyx[0], 4, shape_zyx[1], shape_zyx[2]), 100.0, dtype=np.float32)
    zz, yy, xx = np.ogrid[: shape_zyx[0], : shape_zyx[1], : shape_zyx[2]]
    for idx, (cz, cy, cx) in enumerate(centres):
        blob = np.exp(-(((zz - cz) / 1.0) ** 2 + ((yy - cy) / 2.2) ** 2 + ((xx - cx) / 2.2) ** 2))
        vol[:, 0] += blob * float(400 + 80 * (idx % 4))
        vol[:, 1] += blob * float(350 + 90 * ((idx + 1) % 4))
        vol[:, 2] += blob * float(300 + 70 * ((idx + 2) % 4))
        vol[:, 3] += blob * 1800.0
    vol += rng.normal(0.0, 2.0, vol.shape).astype(np.float32)
    data = np.clip(vol, 0, 65535).astype(np.uint16)

    luts = [_lut((255, 0, 0)), _lut((0, 255, 0)), _lut((0, 0, 255)), _lut((255, 255, 255))]
    tifffile.imwrite(
        path,
        data,
        imagej=True,
        metadata={"axes": "ZCYX", "LUTs": luts},
    )
    return path, centres


def _write_synthetic_split_scan(folder: Path) -> Path:
    """Write a compact split-channel structural scan folder + metadata."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    shape_zyx = (12, 96, 160)
    centres = [
        (3, 24, 24),
        (3, 56, 32),
        (4, 34, 50),
        (4, 68, 54),
        (5, 28, 72),
        (5, 62, 78),
        (6, 40, 96),
        (6, 72, 102),
        (7, 30, 118),
        (7, 58, 122),
        (8, 44, 136),
        (9, 52, 144),
    ]
    zz, yy, xx = np.ogrid[: shape_zyx[0], : shape_zyx[1], : shape_zyx[2]]
    by_color: dict[str, np.ndarray] = {
        c: np.full(shape_zyx, 100.0, dtype=np.float32)
        for c in ("red", "green", "blue", "white")
    }
    for idx, (cz, cy, cx) in enumerate(centres):
        blob = np.exp(-(((zz - cz) / 0.9) ** 2 + ((yy - cy) / 2.2) ** 2 + ((xx - cx) / 2.2) ** 2))
        by_color["red"] += blob * float(500 + 60 * (idx % 3))
        by_color["green"] += blob * float(450 + 60 * ((idx + 1) % 3))
        by_color["blue"] += blob * float(400 + 60 * ((idx + 2) % 3))
        by_color["white"] += blob * 1800.0

    for ch in NEUROPAL_CHANNELS:
        arr = by_color[ch.color] + rng.normal(0.0, 2.0, shape_zyx).astype(np.float32)
        tifffile.imwrite(
            folder / f"run01_{ch.name}.tiff",
            np.clip(arr, 0, 65535).astype(np.uint16),
        )

    meta = {
        "gooey_args": {"nose_orientation": "left", "vnc_orientation": "down"},
        "mmc_metadata": {"objective": "40x-1.1na-water", "binning": "1x1"},
    }
    (folder / "run01_metadata.json").write_text(json.dumps(meta))
    return folder


@pytest.fixture
def dummy_method() -> Iterator[str]:
    """Register a fast deterministic method for CLI integration tests."""
    name = "_test_dummy"
    labels_pool = [
        "AWAL",
        "ASHL",
        "AWAR",
        "ASHR",
        "ASIL",
        "ASIR",
        "AVAL",
        "AVAR",
        "AIYL",
        "AIYR",
        "CEPDL",
        "CEPDR",
    ]

    def _dummy(atlas, positions, colors=None, known=None, orientation=None, **kwargs):
        n = len(positions)
        ids = [labels_pool[i % len(labels_pool)] for i in range(n)]
        if known:
            for idx, nm in known.items():
                if 0 <= idx < n:
                    ids[idx] = nm
        candidates = [[ids[i], "RID", "ALA"] for i in range(n)]
        probs = np.tile(np.array([0.85, 0.10, 0.05], dtype=np.float64), (n, 1))
        return IdResult(
            ids=ids,
            candidates=candidates,
            probs=probs,
            aligned=np.asarray(positions, dtype=np.float64),
            cost=42.5,
            log_likelihood=np.zeros((n, 3), dtype=np.float64),
            method=name,
        )

    register_method(name, _dummy)
    try:
        yield name
    finally:
        _REGISTRY.pop(name, None)


def test_methods_and_atlases_commands(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["methods"]) == 0
    out = capsys.readouterr().out
    assert "stat_atlas" in out
    assert "crf_id" in out

    assert main(["atlases"]) == 0
    out = capsys.readouterr().out
    assert f"*{DEFAULT_ATLAS}" in out
    assert "xx_rgb" in out

    assert main(["atlases", DEFAULT_ATLAS]) == 0
    out = capsys.readouterr().out
    assert "neurons:" in out
    assert resolve_atlas_path(DEFAULT_ATLAS).name == "atlas_nwb_full_2024_03_11.npz"


def test_point_cloud_notice_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_path = tmp_path / "detections.csv"
    csv_path.write_text("x,y,z,r,g,b\n1,2,3,0.1,0.2,0.3\n")
    rc = main(["identify", str(csv_path)])
    err = capsys.readouterr().err
    assert rc == 2
    assert "point-cloud" in err
    assert ".csv" in err


def test_match_neuron_targets() -> None:
    ids = ["AWAL", "AWAR", "ASHL", "CEPDL", "CEPVR", "RID", "Artifact"]
    assert match_neuron_targets(ids, ["AWA"]) == {0: "AWAL", 1: "AWAR"}
    assert match_neuron_targets(ids, ["awal"]) == {0: "AWAL"}
    assert match_neuron_targets(ids, ["CEP"]) == {3: "CEPDL", 4: "CEPVR"}
    assert match_neuron_targets(ids, ["AS"]) == {}
    assert match_neuron_targets(ids, ["Artifact"]) == {}


def test_identify_composite_tiff_outputs_all_and_snapshots_z(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], dummy_method: str
) -> None:
    tiff_path, _ = _write_synthetic_composite_tiff(tmp_path / "worm01.tiff")
    snap_dir = tmp_path / "snaps"
    json_out = tmp_path / "results.json"

    rc = main(
        [
            "identify",
            str(tiff_path),
            "--method",
            dummy_method,
            "--voxel-size",
            "1.0,0.4,0.4",
            "--nose",
            "left",
            "--snapshot-z",
            "AWA",
            "--snapshot-z",
            "ASHL",
            "--out-dir",
            str(snap_dir),
            "-o",
            str(json_out),
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()

    # Full-brain JSON contains ALL detected neurons, not only the snapshot targets.
    payload = json.loads(json_out.read_text())
    res = payload["results"][dummy_method]
    assert len(res["neurons"]) >= 10
    assert len(res["snapshots"]) >= 1

    for snap_str in res["snapshots"]:
        snap = Path(snap_str)
        assert snap.exists()
        with Image.open(snap) as im:
            assert im.mode == "RGB"
            assert im.width > 0 and im.height > 0


def test_identify_split_channel_folder_csv_and_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], dummy_method: str
) -> None:
    scan_dir = _write_synthetic_split_scan(tmp_path / "run01_structuralScan_0")

    rc = main(
        [
            "identify",
            str(scan_dir),
            "--method",
            dummy_method,
            "--xy-um",
            "0.4",
            "--format",
            "csv",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    rows = list(csv.DictReader(io.StringIO(out)))
    assert len(rows) >= 10
    assert rows[0]["method"] == dummy_method

    # Also check table format + alias `nid id` + --snapshot-z grouping
    snap_dir = tmp_path / "table_snaps"
    rc = main(
        [
            "id",
            str(scan_dir),
            "--method",
            dummy_method,
            "--xy-um",
            "0.4",
            "--snapshot-z",
            "AWA,ASH",
            "--out-dir",
            str(snap_dir),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Z-plane snapshots" in out
    assert list(snap_dir.glob("*.png"))


def test_identify_cli_configurable_pinning_and_orientation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], dummy_method: str
) -> None:
    tiff_path, centres = _write_synthetic_composite_tiff(tmp_path / "worm02.tiff")
    cz, cy, cx = centres[0]
    json_out = tmp_path / "pinned.json"

    rc = main(
        [
            "identify",
            str(tiff_path),
            "--method",
            dummy_method,
            "--voxel-size",
            "1.0,0.4,0.4",
            "--nose",
            "left",
            "--vnc",
            "down",
            "--scope-handedness",
            "1",
            "--roll-window",
            "30",
            "--pin",
            f"{cx},{cy},{cz}=RID",
            "-o",
            str(json_out),
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()

    payload = json.loads(json_out.read_text())
    assert payload["orientation"]["scope_handedness"] == 1
    assert payload["orientation"]["roll_window_deg"] == 30.0
    neurons = payload["results"][dummy_method]["neurons"]
    assert any(n["id"] == "RID" for n in neurons)

    # Pin far from any nucleus returns error code 2.
    rc_bad = main(
        [
            "identify",
            str(tiff_path),
            "--method",
            dummy_method,
            "--voxel-size",
            "1.0,0.4,0.4",
            "--nose",
            "left",
            "--pin",
            "0,0,0=RID",
            "--pin-tol-um",
            "0.5",
        ]
    )
    assert rc_bad == 2
    assert "exceeds tol_um" in capsys.readouterr().err

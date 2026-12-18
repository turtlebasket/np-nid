"""Tests for the unified ``neuron_id`` Python SDK and atlas catalog/fetcher."""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Iterator
from pathlib import Path

import neuron_id as nid
import numpy as np
import pytest
import tifffile
from neuron_id import atlas as atlas_mod
from neuron_id.cli import main as cli_main
from neuron_id.registry import _DESCRIPTIONS, _REGISTRY
from PIL import Image


class _FakeHTTPResponse(io.BytesIO):
    """Minimal context-manager stand-in for ``urllib.request.urlopen``
    (``BytesIO`` already closes itself on exit)."""


def _lut(rgb: tuple[int, int, int]) -> np.ndarray:
    ramp = np.arange(256, dtype=np.uint8)
    return np.stack([ramp * (c // 255) for c in rgb]).astype(np.uint8)


def _write_mini_tiff(path: Path) -> tuple[Path, list[tuple[int, int, int]]]:
    rng = np.random.default_rng(19)
    shape_zyx = (10, 80, 140)
    centres = [
        (2, 22, 24),
        (3, 48, 36),
        (4, 30, 56),
        (4, 58, 64),
        (5, 28, 82),
        (6, 52, 96),
        (7, 36, 112),
        (7, 56, 124),
    ]
    vol = np.full((shape_zyx[0], 4, shape_zyx[1], shape_zyx[2]), 100.0, dtype=np.float32)
    zz, yy, xx = np.ogrid[: shape_zyx[0], : shape_zyx[1], : shape_zyx[2]]
    for idx, (cz, cy, cx) in enumerate(centres):
        blob = np.exp(-(((zz - cz) / 1.0) ** 2 + ((yy - cy) / 2.2) ** 2 + ((xx - cx) / 2.2) ** 2))
        vol[:, 0] += blob * float(450 + 70 * (idx % 3))
        vol[:, 1] += blob * float(380 + 70 * ((idx + 1) % 3))
        vol[:, 2] += blob * float(320 + 70 * ((idx + 2) % 3))
        vol[:, 3] += blob * 1700.0
    vol += rng.normal(0.0, 2.0, vol.shape).astype(np.float32)
    data = np.clip(vol, 0, 65535).astype(np.uint16)
    luts = [_lut((255, 0, 0)), _lut((0, 255, 0)), _lut((0, 0, 255)), _lut((255, 255, 255))]
    tifffile.imwrite(path, data, imagej=True, metadata={"axes": "ZCYX", "LUTs": luts})
    return path, centres


@pytest.fixture
def sdk_dummy_method() -> Iterator[str]:
    name = "_sdk_dummy"
    pool = ["AWAL", "AWAR", "ASHL", "ASHR", "AVAL", "AVAR", "AIYL", "AIYR"]

    def _fn(atlas, positions, colors=None, known=None, orientation=None, **kwargs):
        n = len(positions)
        ids = [pool[i % len(pool)] for i in range(n)]
        if known:
            for idx, nm in known.items():
                if 0 <= idx < n:
                    ids[idx] = nm
        candidates = [[ids[i], "RID", "ALA"] for i in range(n)]
        probs = np.tile(np.array([0.9, 0.06, 0.04], dtype=np.float64), (n, 1))
        return nid.IdResult(
            ids=ids,
            candidates=candidates,
            probs=probs,
            aligned=np.asarray(positions, dtype=np.float64),
            cost=12.0,
            log_likelihood=np.zeros((n, 3), dtype=np.float64),
            method=name,
        )

    nid.register_method(name, _fn, description="Deterministic test solver")
    try:
        yield name
    finally:
        _REGISTRY.pop(name, None)
        _DESCRIPTIONS.pop(name, None)


def test_catalog_matches_repo_data() -> None:
    repo_data = Path(__file__).resolve().parents[1] / "data"
    specs = nid.list_atlases()
    assert len(specs) >= 6
    assert any(s.alias == nid.DEFAULT_ATLAS for s in specs)

    for spec in specs:
        p = repo_data / spec.filename
        assert p.is_file(), f"missing repo atlas file {p}"
        assert p.stat().st_size == spec.size_bytes
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        assert digest == spec.sha256

        loaded = nid.load_any_atlas(spec.alias)
        info = nid.describe_atlas(loaded)
        assert info["neurons"] == spec.neurons
        assert info["color_channels"] == spec.color_channels


def test_data_dir_defaults_and_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NID_DATA_DIR", raising=False)
    default_dir = nid.default_data_dir()
    assert default_dir.name == "atlases"
    assert default_dir.parent.name == "neuron_id"

    # Dev checkout resolves bundled atlases as "local" when NID_DATA_DIR is unset.
    st_dev = nid.atlas_status("xx_rgb")
    assert st_dev.location == "local"
    assert st_dev.path is not None and st_dev.path.parent.name == "data"

    # Overriding NID_DATA_DIR points cache resolution at that directory.
    custom = tmp_path / "my_atlases"
    monkeypatch.setenv("NID_DATA_DIR", str(custom))
    assert nid.default_data_dir() == custom
    st_remote = nid.atlas_status("xx_rgb")
    assert st_remote.location == "remote"
    assert st_remote.path is None


def test_atlas_auto_download_checksum_and_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = nid.get_atlas_spec("xx_rgb")
    real_bytes = (Path(__file__).resolve().parents[1] / "data" / spec.filename).read_bytes()
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("NID_DATA_DIR", str(cache_dir))
    monkeypatch.delenv("NID_ATLAS_BASE_URL", raising=False)
    monkeypatch.delenv("NID_OFFLINE", raising=False)

    # 1. Explicit blank base_url raises clear actionable error.
    with pytest.raises(FileNotFoundError, match="no download URL is configured"):
        nid.resolve_atlas_path("xx_rgb", base_url="")

    # 2. NID_OFFLINE=1 blocks download even with default catalog URL.
    monkeypatch.setenv("NID_OFFLINE", "1")
    with pytest.raises(FileNotFoundError, match="auto-download is disabled"):
        nid.resolve_atlas_path("xx_rgb")
    monkeypatch.delenv("NID_OFFLINE")

    # 3. Checksum mismatch rejects corrupt payload and leaves cache clean.
    monkeypatch.setattr(
        atlas_mod.urllib.request,
        "urlopen",
        lambda url, timeout=60: _FakeHTTPResponse(b"corrupted-bytes"),
    )
    with pytest.raises(ValueError, match="checksum mismatch"):
        nid.resolve_atlas_path("xx_rgb")
    assert not (cache_dir / spec.filename).exists()
    assert not (cache_dir / f"{spec.filename}.part").exists()

    # 4. Valid download uses default catalog URL, caches file, verifies sha256,
    #    and subsequent lookup skips network.
    calls: list[str] = []

    def _good_urlopen(url: str, timeout: int = 60) -> _FakeHTTPResponse:
        calls.append(url)
        return _FakeHTTPResponse(real_bytes)

    monkeypatch.setattr(atlas_mod.urllib.request, "urlopen", _good_urlopen)
    downloaded = nid.resolve_atlas_path("xx_rgb")
    assert downloaded == cache_dir / spec.filename
    assert downloaded.is_file()
    assert calls == [
        f"https://media.githubusercontent.com/media/turtlebasket/np-nid/master/data/{spec.filename}"
    ]
    assert nid.atlas_status("xx_rgb").location == "cached"

    # Second resolution hits cache (no second HTTP call).
    assert nid.resolve_atlas_path("xx_rgb") == downloaded
    assert len(calls) == 1

    # 5. NID_ATLAS_BASE_URL overrides default URL + CLI --fetch --force re-downloads.
    monkeypatch.setenv("NID_ATLAS_BASE_URL", "https://example.invalid/atlases")
    rc = cli_main(["atlases", "--fetch", "xx_rgb", "--force"])
    assert rc == 0
    assert "fetched xx_rgb:" in capsys.readouterr().out
    assert calls[-1] == f"https://example.invalid/atlases/{spec.filename}"


def test_sdk_end_to_end_functions(tmp_path: Path, sdk_dummy_method: str) -> None:
    assert nid.get_method_description(sdk_dummy_method) == "Deterministic test solver"

    tiff_path, centres = _write_mini_tiff(tmp_path / "worm_sdk.tiff")
    cz, cy, cx = centres[0]

    # Step 1: load_scan once
    scan = nid.load_scan(
        tiff_path,
        atlas="nwb_full",
        voxel_size=(1.0, 0.4, 0.4),
        nose="left",
        vnc="down",
    )
    assert scan.kind == "composite_tiff"
    assert len(scan.zyx) >= 6

    # Step 2: identify_scan on Scan with Pin landmark
    sr = nid.identify_scan(
        scan,
        method=sdk_dummy_method,
        atlas="nwb_full",
        pins=[nid.Pin(x=cx, y=cy, z=cz, name="RID")],
    )
    assert isinstance(sr, nid.ScanResult)
    assert "RID" in sr.ids

    # Also supports one-shot path input directly
    sr_oneshot = nid.identify_scan(
        tiff_path,
        method=sdk_dummy_method,
        atlas="nwb_full",
        voxel_size=(1.0, 0.4, 0.4),
        orientation=nid.WormOrientation(nose="left", vnc="down"),
        pins=[(cx, cy, cz, "ALA")],
    )
    assert "ALA" in sr_oneshot.ids

    # Step 3: query, records, formatting, snapshots
    awa = nid.match_neurons(sr, ["AWA"])
    assert set(awa.values()) <= {"AWAL", "AWAR"}
    assert len(awa) >= 1

    recs = nid.to_records(sr, top_k=2)
    assert len(recs) == len(sr.ids)
    assert len(recs[0]["candidates"]) == 2

    payload = json.loads(nid.format_json(sr))
    assert sdk_dummy_method in payload["results"]
    assert "method,index,id" in nid.format_csv(sr)
    assert sdk_dummy_method in nid.format_table(sr)

    snaps, matched = nid.save_z_snapshots(sr, ["AWA", "RID"], out_dir=tmp_path / "snaps")
    assert snaps
    assert "RID" in matched.values()
    with Image.open(snaps[0]) as im:
        assert im.mode == "RGB"

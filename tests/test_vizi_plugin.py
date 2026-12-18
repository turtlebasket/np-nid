"""Tests for the np-nid Vizi plugin."""

from __future__ import annotations

import importlib.util
import json
import math
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from neuron_id.atlas import Atlas

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("vizi_plugin_sdk") is None,
    reason="requires the vizi optional extra",
)

ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_stack(
    atlas: Atlas,
    *,
    n_neurons: int = 20,
    shape_zyx: tuple[int, int, int] = (16, 48, 64),
    voxel_size_um: tuple[float, float, float] = (1.0, 0.5, 0.5),
):
    """Build a synthetic 4-channel (Z, C, Y, X) NeuroPAL stack with clear Gaussian spots."""
    from neuron_id.composite_tiff import ZStack

    nz, ny, nx = shape_zyx
    data = np.full((nz, 4, ny, nx), 10.0, dtype=np.float32)
    rng = np.random.default_rng(42)

    assert isinstance(atlas, dict)
    mu = np.asarray(atlas["mu"], dtype=np.float64)
    # Place spots on a clean 3D grid inside the volume with distinct RGBW colors.
    coords: list[tuple[int, int, int]] = []
    for i in range(n_neurons):
        z = 2 + (i % 4) * 3
        y = 6 + ((i // 4) % 3) * 14
        x = 8 + (i // 12) * 24 + (i % 2) * 8
        coords.append((z, y, x))

    zz, yy, xx = np.ogrid[:nz, :ny, :nx]
    for idx, (cz, cy, cx) in enumerate(coords):
        blob = np.exp(
            -(
                ((zz - cz) / 1.2) ** 2
                + ((yy - cy) / 1.8) ** 2
                + ((xx - cx) / 1.8) ** 2
            )
            / 2.0
        ).astype(np.float32)
        rgb = np.clip(mu[idx % len(mu), 3:6] + 3.0, 0.5, 10.0)
        for c in range(3):
            data[:, c] += float(rgb[c]) * 80.0 * blob
        data[:, 3] += 300.0 * blob  # pan-neuronal W channel

    data += rng.normal(0.0, 0.5, size=data.shape).astype(np.float32)
    return ZStack(data=data, voxel_size_um=voxel_size_um, channels=("R", "G", "B", "W"))


def test_manifest_is_current_and_valid():
    import sys

    from vizi_plugin_sdk import manifest

    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import write_manifest  # pyright: ignore[reportMissingImports]  (scripts/ put on sys.path above)

    generated = write_manifest.generate()
    on_disk = (ROOT / "vizi-plugin.json").read_text(encoding="utf-8")
    assert on_disk == generated

    parsed = manifest.parse_manifest(json.loads(on_disk), ROOT)
    assert parsed.id == "org.focolab.np_nid"
    assert parsed.name == "np-nid"
    assert set(parsed.permissions) == {"data_access", "contribute_rois"}
    assert "view" in parsed.subscriptions


def test_ellipsoid_geometry_and_batching():
    from neuron_id.vizi_plugin.ellipsoid import (
        ARC_WEIGHT,
        batches,
        compile_display,
        ellipsoid,
        voxel_center,
    )
    from vizi_plugin_sdk import pb2, roi_pb2

    center = voxel_center((10, 20, 30))
    assert center == (10.5, 20.5, 30.5)

    roi = ellipsoid(center, (2.0, 4.0, 6.0), attrs={"neuron_id": "AWAL", "prob": "0.95"})
    assert roi.type_name == "ellipsoid"
    assert roi.root == 0
    assert len(roi.vertices) == 4
    assert roi.compile.num_display == 18
    assert list(roi.compile.controls) == [0, 1, 2, 3]
    assert len(roi.edges) == 12
    assert all(e.role == roi_pb2.ElementRole.ELEMENT_DRAWN for e in roi.edges)
    assert all(math.isclose(e.weight, ARC_WEIGHT) for e in roi.edges)
    assert roi.attrs["neuron_id"] == "AWAL"

    pts = compile_display(roi)
    assert len(pts) == 18
    # First 6 display vertices are the 6 axis tips: +/-Z, +/-Y, +/-X.
    expected_tips = [
        (12.5, 20.5, 30.5),
        (8.5, 20.5, 30.5),
        (10.5, 24.5, 30.5),
        (10.5, 16.5, 30.5),
        (10.5, 20.5, 36.5),
        (10.5, 20.5, 24.5),
    ]
    for actual, expected in zip(pts[:6], expected_tips):
        assert actual == pytest.approx(expected)

    contribs = [
        pb2.RoiContribution(contrib_id=f"neuron:N{i}", roi=roi, name=f"N{i}")
        for i in range(5)
    ]
    single_size = contribs[0].ByteSize() + 16
    grouped = list(batches(contribs, max_bytes=single_size * 2))
    assert [len(b) for b in grouped] == [2, 2, 1]


def test_parse_neuron_queries():
    from neuron_id.vizi_plugin.plugin import parse_neuron_queries

    assert parse_neuron_queries("") == []
    assert parse_neuron_queries("  ") == []
    assert parse_neuron_queries("AWA") == ["AWA"]
    assert parse_neuron_queries("AWA, ASH; AIY  RIM") == ["AWA", "ASH", "AIY", "RIM"]


def test_infer_rgbw_channels():
    from neuron_id.vizi_plugin.plugin import infer_rgbw_channels
    from vizi_plugin_sdk import ChannelName

    # Innovation core Micro-Manager preset names (405=B, 561-700-75m=R, 488-700-75m=G, 561=W).
    presets = (
        ChannelName(0, "405", "FILE"),
        ChannelName(1, "561-700-75m", "FILE"),
        ChannelName(2, "488-700-75m", "FILE"),
        ChannelName(3, "561", "FILE"),
    )
    assert infer_rgbw_channels(presets, 4) == (1, 2, 0, 3, True)

    # Fluorophore names (3 channels, no W).
    fluors = (
        ChannelName(0, "mTagBFP2", "USER"),
        ChannelName(1, "CyOFP1.5", "USER"),
        ChannelName(2, "mNeptune2.5", "USER"),
    )
    assert infer_rgbw_channels(fluors, 3) == (2, 1, 0, 2, False)

    # Placeholder names fall back to positional order.
    placeholders = tuple(ChannelName(i, f"Channel {i + 1}", "PLACEHOLDER") for i in range(4))
    assert infer_rgbw_channels(placeholders, 4) == (0, 1, 2, 3, True)
    assert infer_rgbw_channels(placeholders[:3], 3) == (0, 1, 2, 2, False)


def test_resolve_spacing_um(tmp_path: Path):
    from neuron_id.vizi_plugin.plugin import resolve_spacing_um
    from vizi_plugin_sdk import HostViewState

    def _view(spacing_zyx, unit, provenance="FILE", uri=""):
        return HostViewState(
            t=0,
            z=0,
            c=0,
            level=0,
            shape_tczyx=(1, 4, 16, 48, 64),
            dtype=np.dtype(np.uint16),
            has_crop=False,
            crop_min_zyx=None,
            crop_max_zyx=None,
            mip=False,
            levels=((0, (16, 48, 64)),),
            dataset_uri=uri,
            dataset_name="test.tif",
            open_generation=1,
            spacing_zyx=spacing_zyx,
            spacing_unit=unit,
            spacing_provenance=provenance,
        )

    # Full measurement in microns.
    spacing, src = resolve_spacing_um(_view((1.5, 0.25, 0.25), "um"))
    assert spacing == pytest.approx((1.5, 0.25, 0.25))
    assert src == "vizi"

    # Measurement in nanometers converts to microns.
    spacing, src = resolve_spacing_um(_view((1000.0, 160.0, 160.0), "nm"))
    assert spacing == pytest.approx((1.0, 0.16, 0.16))
    assert src == "vizi"

    # Missing Z falls back to sidecar metadata while keeping measured XY.
    meta_file = tmp_path / "run_metadata.json"
    meta_file.write_text(
        json.dumps(
            {
                "gooey_args": {"nose_orientation": "right"},
                "mmc_metadata": {"objective": "10x-0.3na", "binning": "1x1"},
            }
        )
    )
    img_file = tmp_path / "scan.tif"
    img_file.write_bytes(b"")
    spacing, src = resolve_spacing_um(
        _view((float("nan"), 0.2, 0.2), "um", uri=str(img_file)),
        local_path=img_file,
    )
    assert spacing == pytest.approx((1.0, 0.2, 0.2))
    assert src == "vizi+metadata"


def test_build_neuron_contributions_filtering():
    import neuron_id as nid
    from neuron_id.types import ARTIFACT, IdResult
    from neuron_id.vizi_plugin.plugin import build_neuron_contributions

    atlas = nid.load_any_atlas("nwb_full")
    stack = _make_synthetic_stack(atlas, n_neurons=6)
    scan = nid.Scan(
        source=Path("<test>"),
        kind="in_memory",
        stack=stack,
        zyx=np.array([[2, 10, 12], [5, 20, 22], [8, 30, 32]], dtype=np.intp),
        positions_um=np.array([[6.0, 5.0, 2.0], [11.0, 10.0, 5.0], [16.0, 15.0, 8.0]]),
        colors=np.zeros((3, 3), dtype=np.float64),
    )
    res = IdResult(
        ids=["AWAL", "AWAR", ARTIFACT],
        candidates=[
            ["AWAL", "ASHL", "AIZL"],
            ["AWAR", "ASHR", "AIZR"],
            [ARTIFACT, "OLQDL", "URYDL"],
        ],
        probs=np.array([[0.91, 0.05, 0.04], [0.85, 0.10, 0.05], [0.70, 0.20, 0.10]]),
        cost=1.23,
        aligned=np.zeros((3, 6), dtype=np.float64),
        log_likelihood=np.zeros(3, dtype=np.float64),
    )
    sr = nid.ScanResult(scan=scan, method="stat_atlas", atlas="nwb_full", result=res)

    # Filtered by class query "AWA" -> matches AWAL and AWAR, excludes ARTIFACT.
    contribs, rows = build_neuron_contributions(sr, ["AWA"], radius_um=2.0)
    assert [c.name for c in contribs] == ["AWAL", "AWAR"]
    assert [c.contrib_id for c in contribs] == ["neuron:AWAL", "neuron:AWAR"]
    assert contribs[0].roi.vertices[0].position.z == pytest.approx(2.5)
    assert contribs[0].roi.vertices[0].position.y == pytest.approx(10.5)
    assert contribs[0].roi.vertices[0].position.x == pytest.approx(12.5)
    # Extents: radius 2.0 um / (1.0, 0.5, 0.5) = (2.0, 4.0, 4.0) voxels.
    assert contribs[0].roi.vertices[1].position.z == pytest.approx(4.5)
    assert contribs[0].roi.vertices[2].position.y == pytest.approx(14.5)
    assert contribs[0].roi.vertices[3].position.x == pytest.approx(16.5)
    assert contribs[0].roi.attrs["method"] == "stat_atlas"
    assert len(rows) == 2

    # Empty query -> all non-artifact neurons (still 2 here).
    contribs_all, rows_all = build_neuron_contributions(sr, [], radius_um=2.0)
    assert [c.name for c in contribs_all] == ["AWAL", "AWAR"]
    assert len(rows_all) == 2

    # Unmatched query -> empty batch.
    contribs_none, rows_none = build_neuron_contributions(sr, ["RID"], radius_um=2.0)
    assert contribs_none == []
    assert rows_none == []


def test_end_to_end_plugin_commands_with_fake_host():
    import neuron_id as nid
    from neuron_id.types import IdResult
    from neuron_id.vizi_plugin import plugin as p
    from vizi_plugin_sdk import ChannelName, HostDataArray, HostViewState, pb2

    atlas = nid.load_any_atlas("nwb_full")
    stack = _make_synthetic_stack(atlas, n_neurons=10)
    nz, nc, ny, nx = stack.data.shape

    view = HostViewState(
        t=0,
        z=0,
        c=0,
        level=0,
        shape_tczyx=(1, nc, nz, ny, nx),
        dtype=np.dtype(np.float32),
        has_crop=False,
        crop_min_zyx=None,
        crop_max_zyx=None,
        mip=False,
        levels=((0, (nz, ny, nx)),),
        dataset_uri="",
        dataset_name="synthetic_neuropal.tif",
        open_generation=7,
        visible_channels=(0, 1, 2, 3),
        spacing_zyx=stack.voxel_size_um,
        spacing_unit="um",
        spacing_provenance="FILE",
        channels=(
            ChannelName(0, "R", "FILE"),
            ChannelName(1, "G", "FILE"),
            ChannelName(2, "B", "FILE"),
            ChannelName(3, "W", "FILE"),
        ),
    )

    class FakeTask:
        def __init__(self):
            self.cancelled = False
            self.done_msg = ""

        def progress(self, fraction=None, text=""):
            pass

        def done(self, message=""):
            self.done_msg = message

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    class FakePanel:
        def __init__(self):
            self.values: dict[str, object] = {}
            self.enabled: dict[str, bool] = {}
            self.tables: dict[str, list[object]] = {}

        def set_value(self, wid, val):
            self.values[wid] = val

        def set_enabled(self, wid, flag):
            self.enabled[wid] = flag

        def set_table(self, wid, rows):
            self.tables[wid] = list(rows)

    class FakeHost:
        def __init__(self):
            self.contributed: list[tuple[list[Any], bool]] = []  # pyright: ignore[reportExplicitAny]
            self.rois: list[pb2.RoiRecord] = []

        def view_state(self):
            return view

        def read_volume(self, t, c, level=0):
            assert t == 0 and level == 0
            return HostDataArray(stack.data[:, c], view.open_generation)

        def contribute_rois(self, rois, *, replace_all=False):
            self.contributed.append((list(rois), replace_all))
            if replace_all:
                self.rois = []
            for i, item in enumerate(rois):
                self.rois.append(
                    pb2.RoiRecord(
                        region_id=f"reg-{i}",
                        origin=p.ORIGIN,
                        contrib_id=item.contrib_id,
                        name=item.name,
                    )
                )

        def get_rois(self):
            return tuple(self.rois)

    fake_panel = FakePanel()
    fake_host = FakeHost()
    moved: list[dict[str, object]] = []
    declined: list[bool] = []
    done_event = threading.Event()

    class FakeCtx:
        def __init__(self, args=None):
            self.args = args or {}
            self.host = fake_host

        def panel(self, panel_id):
            assert panel_id == p.PANEL_ID
            return fake_panel

        def start_task(self, title, cancellable=True):
            task = FakeTask()
            orig_done = task.done

            def _done(msg=""):
                orig_done(msg)
                done_event.set()

            task.done = _done  # pyright: ignore[reportAttributeAccessIssue]
            return task

        def move_view(self, **targets):
            moved.append(targets)
            return SimpleNamespace(applied=True)

        def decline_view(self):
            declined.append(True)
            return SimpleNamespace(applied=False)

    # Reset global plugin state for a clean test.
    p.S = p.PluginState()

    # Stub out the slow solver so this test exercises the full plugin pipeline quickly.
    def _fake_identify(method, atlas_obj, positions, colors, **kwargs):
        n = len(positions)
        names = ["AWAL", "AWAR"] + [f"ASH{i}" for i in range(max(0, n - 2))]
        names = names[:n]
        return IdResult(
            ids=names,
            candidates=[[nm, "OLQDL", "URYDL"] for nm in names],
            probs=np.tile([0.9, 0.06, 0.04], (n, 1)),
            cost=0.5,
            aligned=np.zeros((n, 6), dtype=np.float64),
            log_likelihood=np.zeros(n, dtype=np.float64),
        )

    p.on_panel_opened(FakeCtx())
    assert p.S.ch_r == 0 and p.S.ch_g == 1 and p.S.ch_b == 2 and p.S.ch_w == 3

    p.set_neurons(FakeCtx({"value": "AWA"}))
    p.set_nose(FakeCtx({"value": "auto"}))

    # Run the compute step in-process so the solver stub applies (the plugin
    # normally runs it in a child process; see test_run_compute_cancel_*).
    from neuron_id.vizi_plugin import compute

    def _in_process(job, *, cancelled, on_stage=None, on_warn=None):
        return compute.compute_in_process(job, on_stage=on_stage, on_warn=on_warn)

    with (
        patch("neuron_id.scan.identify", side_effect=_fake_identify),
        patch.object(p, "run_compute", side_effect=_in_process),
    ):
        msg = p.run_identify(FakeCtx())
        assert "Started" in msg
        assert done_event.wait(timeout=15.0)
        # Wait briefly for finally block to release _RUN_LOCK.
        deadline = time.monotonic() + 2.0
        while p._RUN_LOCK.locked() and time.monotonic() < deadline:
            time.sleep(0.01)

    assert len(fake_host.contributed) == 1
    batch, replace_all = fake_host.contributed[0]
    assert replace_all is True
    assert [c.name for c in batch] == ["AWAL", "AWAR"]
    assert len(fake_panel.tables[p.RESULTS_TABLE]) == 2
    assert "Annotated 2 matching AWA" in str(fake_panel.values["status"])

    # Selecting a row in the table moves Vizi's view to that annotation.
    p.select_result(FakeCtx({"rows": ["neuron:AWAL"]}))
    assert moved and moved[-1]["select_region"] == "reg-0"
    assert moved[-1]["frame_region"] == "reg-0"
    assert "z" in moved[-1]

    # Clear removes this plugin's annotations and empties the table.
    p.clear_annotations(FakeCtx())
    assert fake_host.contributed[-1] == ([], True)
    assert fake_panel.tables[p.RESULTS_TABLE] == []


def test_run_compute_returns_light_result_from_child_process():
    import neuron_id as nid
    from neuron_id.vizi_plugin.compute import ComputeJob, SharedStack, run_compute

    atlas = nid.load_any_atlas("nwb_full")
    stack = _make_synthetic_stack(atlas, n_neurons=10)
    stages: list[str] = []
    with SharedStack(stack.data.shape) as shared:
        shared.array[...] = stack.data
        result = run_compute(
            ComputeJob(
                shm_name=shared.name,
                shape_zcyx=stack.data.shape,
                voxel_size_um=stack.voxel_size_um,
                channel_labels=stack.channels,
                atlas_path=str(nid.resolve_atlas_path("nwb_full")),
                source="synthetic.tif",
                nose=None,
                vnc=None,
                method="stat_atlas",
            ),
            cancelled=lambda: False,
            on_stage=lambda stage, _extra: stages.append(stage),
        )
    assert stages == ["detect", "identify"]
    assert len(result.ids) == len(result.scan.zyx) > 0
    assert result.scan.stack.data.size == 0
    assert result.scan.stack.voxel_size_um == stack.voxel_size_um


def test_run_compute_cancel_terminates_stuck_child():
    """Cancel must stop a run stuck inside one long SciPy call (e.g. a huge blur kernel)."""
    import neuron_id as nid
    from neuron_id.vizi_plugin.compute import (
        ComputeCancelled,
        ComputeJob,
        SharedStack,
        run_compute,
    )

    atlas = nid.load_any_atlas("nwb_full")
    stack = _make_synthetic_stack(atlas, n_neurons=10, shape_zyx=(16, 128, 128))
    detecting = threading.Event()
    with SharedStack(stack.data.shape) as shared:
        shared.array[...] = stack.data
        job = ComputeJob(
            shm_name=shared.name,
            shape_zcyx=stack.data.shape,
            # Absurdly small voxels -> enormous Gaussian kernels: detection hangs.
            voxel_size_um=(1e-4, 1e-4, 1e-4),
            channel_labels=stack.channels,
            atlas_path=str(nid.resolve_atlas_path("nwb_full")),
            source="synthetic.tif",
            nose=None,
            vnc=None,
            method="stat_atlas",
        )
        cancel_at: list[float] = []

        def cancelled() -> bool:
            if detecting.is_set() and not cancel_at:
                time.sleep(1.0)  # let the child get stuck in the filter
                cancel_at.append(time.monotonic())
            return bool(cancel_at)

        with pytest.raises(ComputeCancelled):
            run_compute(
                job,
                cancelled=cancelled,
                on_stage=lambda stage, _extra: detecting.set() if stage == "detect" else None,
            )
        assert time.monotonic() - cancel_at[0] < 5.0


def test_ellipsoid_extents_are_a_physical_sphere():
    from neuron_id.vizi_plugin.plugin import ellipsoid_extents_vox

    physical = (2.5, 0.1604, 0.1604)
    ez, ey, ex = ellipsoid_extents_vox(2.0, physical)
    # 2 um on every axis: round wherever Vizi draws at the physical pitch.
    assert ez * physical[0] == pytest.approx(2.0)
    assert ey * physical[1] == pytest.approx(2.0)
    assert ex * physical[2] == pytest.approx(2.0)


def test_aspect_warning_only_when_vizi_aspect_is_wrong():
    from neuron_id.vizi_plugin.plugin import aspect_warning

    physical = (2.5, 0.1604, 0.1604)
    assert aspect_warning(None, physical) is None
    assert aspect_warning(physical, physical) is None
    # Vizi's override in nm-scale numbers but the right ratio: still fine.
    assert aspect_warning((0.0025, 0.0001604, 0.0001604), physical) is None
    msg = aspect_warning((1.0, 1.0, 1.0), physical)
    assert msg is not None and "flattened" in msg and "2.5 × 0.1604 × 0.1604" in msg
    assert "stretched" in (aspect_warning((10.0, 0.1604, 0.1604), physical) or "")


def test_resolve_spacing_rejects_implausible_vizi_override(tmp_path: Path):
    from types import SimpleNamespace

    from neuron_id.vizi_plugin.plugin import resolve_spacing_um

    (tmp_path / "run_metadata.json").write_text(json.dumps({"gooey_args": {"save_structural_scan": "NeuroPAL 1um steps"}}))
    tif = tmp_path / "stack.tif"
    tif.write_bytes(b"")

    def view(spacing, unit="um", prov="OVERRIDE"):
        return SimpleNamespace(
            spacing_unit=unit,
            measured_spacing_zyx=tuple(spacing) if prov in ("FILE", "OVERRIDE") else (None,) * 3,
        )

    spacing, note = resolve_spacing_um(view((1e-4, 1e-4, 1e-4)), local_path=tif)
    assert spacing[0] == pytest.approx(1.0) and "vizi-rejected" in note
    spacing, note = resolve_spacing_um(view((1.0, 0.1604, 0.1604)), local_path=tif)
    assert spacing == pytest.approx((1.0, 0.1604, 0.1604)) and note == "vizi"


def test_display_spacing_accepts_fallback_and_rejects_bad():
    from types import SimpleNamespace

    from neuron_id.vizi_plugin.plugin import display_spacing

    assert display_spacing(SimpleNamespace(spacing_zyx=(2.5, 0.16, 0.16))) == (2.5, 0.16, 0.16)
    assert display_spacing(SimpleNamespace(spacing_zyx=None)) is None
    assert display_spacing(SimpleNamespace(spacing_zyx=(float("nan"), 1.0, 1.0))) is None
    assert display_spacing(SimpleNamespace(spacing_zyx=(0.0, 1.0, 1.0))) is None


def test_filter_note_says_which_voxels_were_used():
    from types import SimpleNamespace

    from neuron_id.vizi_plugin.plugin import filter_note

    labels, idx = ("R", "G", "B", "W"), (0, 1, 2, 3)
    shown = SimpleNamespace(plugin_id="org.focolab.npex", stage_id="match", channels=(0, 1, 2, 3))
    assert filter_note(None, labels, idx, ["original"] * 4) is None
    used = filter_note(shown, labels, idx, ["filtered"] * 4)
    assert used is not None and "Used the filtered data you see" in used
    msg = filter_note(shown, labels, idx, ["original"] * 4)
    assert msg is not None
    assert "ORIGINAL data for R/G/B/W" in msg and "Plugins See Filtered Data" in msg
    # A channel the filter does not rewrite is shown unfiltered: nothing was missed.
    rgb_only = SimpleNamespace(plugin_id="org.focolab.npex", stage_id="match", channels=(0, 1, 2))
    note = filter_note(rgb_only, labels, idx, ["filtered"] * 3 + ["original"])
    assert note is not None and "Used the filtered data you see" in note

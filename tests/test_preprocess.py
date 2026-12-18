"""Tests for universal preprocessing, anatomical frames, and constrained starts."""

import json
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from neuron_id import (
    WormOrientation,
    atlas_anatomical_basis,
    calibrate_colors_to_atlas,
    identify,
    load_any_atlas,
    load_scan_metadata,
    preorient_positions,
)
from neuron_id.split_channels import DEFAULT_Z_UM
from neuron_id.stat_atlas.autoid import major_axis_align

DATA_DIR = Path(__file__).parents[1] / "data"


@pytest.mark.parametrize(
    ("filename", "expected_handedness"),
    [
        ("atlas_xx_rgb.mat", 1),
        ("atlas_xx_rgbw.mat", 1),
        ("atlas_nwb_full_2024_03_11.npz", 1),
        ("atlas_nwb_nponly_2024_03_11.npz", 1),
        ("atlas_xo_rgb.mat", -1),
        ("atlas_xo_rgbw.mat", -1),
    ],
)
def test_atlas_anatomical_basis_all_atlases(filename: str, expected_handedness: int):
    atlas = load_any_atlas(DATA_DIR / filename, "head")
    assert isinstance(atlas, dict)
    basis = atlas_anatomical_basis(atlas)

    assert basis.handedness == expected_handedness
    # Columns must be strictly orthonormal.
    assert np.allclose(basis.axes.T @ basis.axes, np.eye(3), atol=1e-6)
    assert np.isclose(np.linalg.det(basis.axes), expected_handedness, atol=1e-6)

    names = [str(n) for n in atlas["names"]]
    idx = {n: i for i, n in enumerate(names)}
    mu_anat = basis.to_anatomical(np.asarray(atlas["mu"], dtype=float)[:, :3])

    # AP: anterior I1L < posterior AIYL
    assert mu_anat[idx["I1L"], 0] < mu_anat[idx["AIYL"], 0]
    # DV: dorsal RID < ventral AIYL
    assert mu_anat[idx["RID"], 1] < mu_anat[idx["AIYL"], 1]
    # LR: left ASHL < right ASHR
    assert mu_anat[idx["ASHL"], 2] < mu_anat[idx["ASHR"], 2]
    # Round-trip back to atlas frame
    assert np.allclose(basis.to_atlas(mu_anat), np.asarray(atlas["mu"])[:, :3], atol=1e-6)


def test_major_axis_align_never_mirrors():
    """Verify major_axis_align preserves handedness (det == +1) even when
    sigma_z > sigma_y (where raw PCA can return det == -1)."""
    rng = np.random.default_rng(0)
    pts = rng.normal(0, [20.0, 4.0, 9.0], size=(100, 3))
    aligned = major_axis_align(pts, +1)
    # Solve linear map pts_centred @ R = aligned
    c_in = pts - pts.mean(0)
    r, *_ = np.linalg.lstsq(c_in, aligned, rcond=None)
    assert np.linalg.det(r) > 0.99


def test_load_scan_metadata_objectives_and_vnc_other(tmp_path: Path):
    scan_dir = tmp_path / "run_0"
    scan_dir.mkdir()
    meta_file = tmp_path / "run_metadata.json"
    meta_file.write_text(
        json.dumps(
            {
                "gooey_args": {
                    "nose_orientation": "right",
                    "vnc_orientation": "other",
                    "microscope_name": "innovation core spinning disk",
                },
                "mmc_metadata": {
                    "objective": "10x-0.3na",
                    "binning": "1x1",
                },
            }
        )
    )
    meta = load_scan_metadata(scan_dir)
    assert meta.nose_orientation == "right"
    assert meta.vnc_orientation == "other"
    assert np.isclose(meta.xy_um, 0.6416)

    assert meta.z_um == DEFAULT_Z_UM  # no z_step_size recorded

    orient = WormOrientation(nose=meta.nose_orientation, vnc=meta.vnc_orientation)
    assert orient.effective_roll_window_deg == 180.0


@pytest.mark.parametrize(
    ("preset", "expected"),
    [
        ("NeuroPAL (innovation core) 1um steps", 1.0),
        ("NeuroPAL 0.5 um step", 0.5),
        ("NeuroPAL (innovation core)", None),
        (None, None),
    ],
)
def test_load_scan_metadata_z_from_structural_preset(tmp_path: Path, preset, expected):
    gooey = {"z_step_size": 2.5}  # not the structural scan's step: must be ignored
    if preset is not None:
        gooey["save_structural_scan"] = preset
    (tmp_path / "run_metadata.json").write_text(json.dumps({"gooey_args": gooey}))
    meta = load_scan_metadata(tmp_path)
    assert meta.z_um == (DEFAULT_Z_UM if expected is None else expected)


def test_calibrate_colors_outlier_resistant():
    atlas = load_any_atlas(DATA_DIR / "atlas_xx_rgb.mat", "head")
    assert isinstance(atlas, dict)
    mu_col = np.asarray(atlas["mu"], dtype=float)[:, 3:6]
    # Scale + shift colours AND inject a 100x bright ASH reporter outlier.
    obs = mu_col * np.array([2.5, 0.6, 1.8]) + np.array([5.0, -2.0, 3.0])
    obs[0] = np.array([500.0, 80.0, 20.0])

    cal = calibrate_colors_to_atlas(obs, atlas)
    # Excluding the outlier row, calibrated colours should closely match mu_col.
    err = np.median(np.abs(cal[1:] - mu_col[1:]), axis=0)
    assert (err < 0.5).all(), err


@pytest.mark.parametrize("method", ["stat_atlas", "crf_id"])
@pytest.mark.parametrize(
    "atlas_file",
    ["atlas_xx_rgb.mat", "atlas_nwb_full_2024_03_11.npz", "atlas_xo_rgb.mat"],
)
@pytest.mark.parametrize("h_scope", [1, -1])
def test_constrained_preoriented_both_solvers_all_atlases(
    method: str, atlas_file: str, h_scope: Literal[1, -1]
):
    """Build a worm placed in microscope (x, y, z) space with nose=right,
    vnc=down, 20-deg roll, and voxel handedness h_scope in {+1, -1}; verify
    BOTH stat_atlas and crf_id recover >85% accuracy using pre-orientation
    across right-handed, rolled-NPZ, and left-handed (xo) atlases."""
    rng = np.random.default_rng(11)
    atlas = load_any_atlas(DATA_DIR / atlas_file, "head")
    assert isinstance(atlas, dict)
    basis = atlas_anatomical_basis(atlas)
    names = [str(n) for n in atlas["names"]]
    mu = np.asarray(atlas["mu"], dtype=float)

    # Sample slightly jittered worm in anatomical (AP, DV, LR) space.
    mu_anat = basis.to_anatomical(mu[:, :3])
    pos_anat = mu_anat + rng.normal(0, 0.4, size=mu_anat.shape)
    col = mu[:, 3:6] + rng.normal(0, 0.2, size=(len(names), 3))

    # Apply a 20-degree natural roll around AP.
    roll = np.deg2rad(20.0)
    c, s = np.cos(roll), np.sin(roll)
    pos_rolled = pos_anat.copy()
    pos_rolled[:, 1:3] = pos_anat[:, 1:3] @ np.array([[c, -s], [s, c]])

    # Place into microscope (x, y, z) with nose="right" (AP=-x), vnc="down" (DV=+y),
    # and LR = h_scope * (AP x DV) = h_scope * (-z).
    obs_x = -pos_rolled[:, 0] * 1.2 + 200.0
    obs_y = pos_rolled[:, 1] * 1.2 + 40.0
    obs_z = -h_scope * pos_rolled[:, 2] * 1.2 + 20.0
    pos_obs = np.column_stack((obs_x, obs_y, obs_z))

    orient = WormOrientation(
        nose="right",
        vnc="down",
        scope_handedness=h_scope,
        roll_window_deg=45.0,
    )
    res = identify(method, atlas, pos_obs, col, orientation=orient)
    assert res.meta.get("preoriented") is True
    acc = float(np.mean([t == p for t, p in zip(names, res.ids)]))
    print(f"{method} {atlas_file} h={h_scope:+d} acc={acc:.3f}")
    assert acc > 0.85, (method, atlas_file, h_scope, acc)


def test_preorient_positions_respects_handedness_auto():
    atlas = load_any_atlas(DATA_DIR / "atlas_xx_rgb.mat", "head")
    pts = np.array([[0.0, 0.0, 0.0], [10.0, 1.0, 0.0], [20.0, -1.0, 2.0], [30.0, 2.0, -2.0]])
    pre = preorient_positions(
        pts,
        atlas,
        WormOrientation(nose="left", vnc="down", scope_handedness=None),
    )
    assert pre.handedness_candidates == (1, -1)
    assert pre.allow_flip_ap is False
    assert pre.roll_window_deg == 45.0

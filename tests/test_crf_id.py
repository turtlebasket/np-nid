"""Tests for the neuron_id registry, CRF_ID 2.0 solver, and atlas builders."""

from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
from neuron_id import (
    IdResult,
    atlas_anatomical_basis,
    identify,
    list_methods,
    load_any_atlas,
    load_atlas,
    load_atlas_npz,
    register_method,
)
from neuron_id.crf_id import CRFAtlas, CRFParams, build_crf_atlas, crf_id
from neuron_id.registry import _DESCRIPTIONS, _REGISTRY
from scipy.io import savemat
from scipy.spatial.transform import Rotation

DATA_DIR = Path(__file__).parents[1] / "data"
MAT_ATLAS = DATA_DIR / "atlas_xx_rgb.mat"
NPZ_ATLAS = DATA_DIR / "atlas_nwb_nponly_2024_03_11.npz"


def _sample_worm(
    atlas: dict[str, Any],
    seed: int = 0,
    scale: float = 1.25,
    pos_noise: float = 0.08,
    col_noise: float = 0.08,
    color_gain: tuple[float, float, float] = (1.8, 0.7, 1.3),
    color_offset: tuple[float, float, float] = (2.0, -0.5, 1.0),
    n_subset: int | None = None,
):
    """Sample a rotated, scaled, noisy worm from an atlas dict."""
    rng = np.random.default_rng(seed)
    mu = np.asarray(atlas["mu"], dtype=np.float64)
    sigma = np.asarray(atlas["sigma"], dtype=np.float64)
    names = [str(n) for n in atlas["names"]]

    idx = np.arange(len(names))
    if n_subset is not None:
        idx = rng.choice(len(names), size=n_subset, replace=False)

    pos = np.array(
        [
            rng.multivariate_normal(mu[i, :3], sigma[:3, :3, i] * pos_noise)
            for i in idx
        ]
    )
    col = np.array(
        [
            rng.multivariate_normal(mu[i, 3:6], sigma[3:6, 3:6, i] * col_noise)
            for i in idx
        ]
    )

    rot = Rotation.random(random_state=rng).as_matrix()
    pos_obs = (pos @ rot.T) * scale + np.array([12.0, -7.0, 5.0])
    col_obs = col * np.asarray(color_gain) + np.asarray(color_offset)
    true_names = [names[i] for i in idx]
    return pos_obs, col_obs, true_names


def test_registry_builtin_and_extensible():
    methods = list_methods()
    assert "stat_atlas" in methods
    assert "crf_id" in methods
    assert "both" not in methods

    with pytest.raises(ValueError, match="unknown neuron ID method"):
        identify("nonexistent_method", {}, np.zeros((5, 3)))

    def dummy_method(atlas, positions, colors=None, known=None):
        n = len(positions)
        return IdResult(
            ids=["DUMMY"] * n,
            candidates=[["DUMMY"] * 7 for _ in range(n)],
            probs=np.ones((n, 7)),
            aligned=np.asarray(positions, dtype=np.float64),
            cost=0.0,
            log_likelihood=np.zeros((n, 1)),
            method="dummy_test_method",
        )

    register_method("dummy_test_method", dummy_method)
    try:
        assert "dummy_test_method" in list_methods()
        res = identify("dummy_test_method", {}, np.zeros((4, 3)))
        assert res.method == "dummy_test_method"
        assert res.ids == ["DUMMY"] * 4
    finally:  # keep the shared registry clean for later tests
        _REGISTRY.pop("dummy_test_method", None)
        _DESCRIPTIONS.pop("dummy_test_method", None)


def test_build_crf_atlas_gaussian_and_npz():
    mat_atlas = load_atlas(str(MAT_ATLAS), "head")
    crf_g = build_crf_atlas(mat_atlas)
    assert isinstance(crf_g, CRFAtlas)
    assert crf_g.source == "gaussian"
    k = len(crf_g.names)
    assert crf_g.pa_matrix.shape == (k, k)
    off = ~np.eye(k, dtype=bool)
    assert np.allclose(crf_g.pa_matrix[off] + crf_g.pa_matrix.T[off], 1.0)
    assert np.allclose(crf_g.lr_matrix[off] + crf_g.lr_matrix.T[off], 1.0)
    assert np.allclose(crf_g.dv_matrix[off] + crf_g.dv_matrix.T[off], 1.0)
    assert np.allclose(crf_g.dist_matrix, crf_g.dist_matrix.T)

    npz_atlas = load_atlas_npz(NPZ_ATLAS)
    crf_emp = build_crf_atlas(npz_atlas)
    assert crf_emp.source == "aligned_worms"
    k2 = len(crf_emp.names)
    off2 = ~np.eye(k2, dtype=bool)
    assert np.isfinite(crf_emp.pa_matrix).all()
    assert np.isfinite(crf_emp.angle_vec).all()
    assert np.allclose(crf_emp.pa_matrix[off2] + crf_emp.pa_matrix.T[off2], 1.0)


def test_load_native_crf_mat_roundtrip(tmp_path: Path):
    crf_a = build_crf_atlas(load_atlas(str(MAT_ATLAS), "head"))
    out_mat = tmp_path / "native_crf_atlas.mat"
    savemat(
        out_mat,
        {
            "Neuron_head": np.array(crf_a.names, dtype=object),
            "PA_matrix": crf_a.pa_matrix,
            "LR_matrix": crf_a.lr_matrix,
            "DV_matrix": crf_a.dv_matrix,
            "angle_vec_atlas": crf_a.angle_vec,
            "X_rot": crf_a.mu_pos,
            "mu_col": crf_a.mu_col,
        },
    )
    loaded = load_any_atlas(out_mat)
    assert isinstance(loaded, CRFAtlas)
    assert loaded.source == "crf_mat"
    assert loaded.names == crf_a.names
    assert np.allclose(loaded.pa_matrix, crf_a.pa_matrix)


@pytest.mark.parametrize("inference", ["mean_field", "lbp"])
def test_crf_id_synthetic_with_colors(inference: Literal["mean_field", "lbp"]):
    atlas = load_atlas(str(MAT_ATLAS), "head")
    pos_obs, col_obs, true_names = _sample_worm(atlas, seed=42)

    params = CRFParams(inference=inference)
    res = identify("crf_id", atlas, pos_obs, col_obs, params=params)

    assert res.method == "crf_id"
    assert len(res.ids) == len(true_names)
    # 1-to-1 unique labels for all assigned neurons
    assigned = [n for n in res.ids if n != "Artifact"]
    assert len(assigned) == len(set(assigned))
    # Deterministic ID must appear first in candidates
    for i, det_id in enumerate(res.ids):
        assert res.candidates[i][0] == det_id

    acc = float(np.mean([t == p for t, p in zip(true_names, res.ids)]))
    print(f"CRF_ID ({inference}) accuracy with colors: {acc:.3f}")
    assert acc > 0.85, acc


def test_crf_id_position_only():
    atlas = load_atlas(str(MAT_ATLAS), "head")
    pos_obs, _, true_names = _sample_worm(atlas, seed=7, pos_noise=0.05)

    res = identify("crf_id", atlas, pos_obs, colors=None)
    assert res.method == "crf_id"
    acc = float(np.mean([t == p for t, p in zip(true_names, res.ids)]))
    print(f"CRF_ID position-only accuracy: {acc:.3f}")
    assert acc > 0.70, acc


def test_crf_id_sparse_multicell_subset():
    atlas = load_atlas_npz(NPZ_ATLAS)
    pos_obs, col_obs, true_names = _sample_worm(
        atlas,
        seed=13,
        pos_noise=0.05,
        col_noise=0.05,
        color_gain=(1.0, 1.0, 1.0),
        color_offset=(0.0, 0.0, 0.0),
        n_subset=30,
    )

    res = identify(
        "crf_id",
        atlas,
        pos_obs,
        col_obs,
        params=CRFParams(color_calibration="none"),
    )
    assert res.meta["atlas_source"] == "aligned_worms"
    acc = float(np.mean([t == p for t, p in zip(true_names, res.ids)]))
    print(f"CRF_ID 2.0 sparse 30-cell accuracy (WormID npz): {acc:.3f}")
    assert acc > 0.65, acc


def test_crf_id_landmark_pinning_and_side_selection():
    atlas = load_atlas(str(MAT_ATLAS), "head")
    pos_obs, col_obs, true_names = _sample_worm(atlas, seed=3)

    ashl_idx = true_names.index("ASHL")
    asil_idx = true_names.index("ASIL")

    res_true = crf_id(
        atlas, pos_obs, col_obs, known={ashl_idx: "ASHL", asil_idx: "ASIL"}
    )
    res_wrong = crf_id(
        atlas, pos_obs, col_obs, known={ashl_idx: "ASHR", asil_idx: "ASIR"}
    )

    assert res_true.ids[ashl_idx] == "ASHL"
    assert res_true.ids[asil_idx] == "ASIL"
    assert res_wrong.ids[ashl_idx] == "ASHR"
    assert res_wrong.ids[asil_idx] == "ASIR"

    print(f"ASHL/ASIL cost={res_true.cost:.1f} vs ASHR/ASIR cost={res_wrong.cost:.1f}")
    assert res_true.cost < res_wrong.cost


def test_interchangeable_on_wormid_real_worm():
    """Run BOTH stat_atlas and crf_id interchangeably on a real aligned worm
    from the WormID NeuroPAL corpus (.npz)."""
    atlas = load_atlas_npz(NPZ_ATLAS)
    aligned = np.asarray(atlas["aligned"], dtype=np.float64)
    names = [str(n) for n in atlas["names"]]

    # Pick the worm with the most annotated neurons in the corpus.
    counts = np.sum(~np.isnan(aligned[:, :6, :]).any(axis=1), axis=0)
    worm_idx = int(np.argmax(counts))
    valid = ~np.isnan(aligned[:, :6, worm_idx]).any(axis=1)

    # Note: NWBelegans .npz `aligned` is stored in a reflected frame relative
    # to `mu`; bring worm #3 into anatomical (AP, DV, LR) first so it has the
    # true right-handed biological chirality, then apply a random proper 3D rotation.
    mean_al = np.nanmean(aligned[:, :3, :], axis=2)
    al_basis = atlas_anatomical_basis({"mu": mean_al, "names": names})
    pos_anat = al_basis.to_anatomical(aligned[valid, :3, worm_idx])

    rng = np.random.default_rng(123)
    rot = Rotation.random(random_state=rng).as_matrix()
    pos = (pos_anat @ rot.T) * 1.15
    col = aligned[valid, 3:6, worm_idx]
    true_names = [names[i] for i in np.nonzero(valid)[0]]

    for method in ("stat_atlas", "crf_id"):
        res = identify(method, atlas, pos, col)
        acc = float(np.mean([t == p for t, p in zip(true_names, res.ids)]))
        print(f"WormID worm #{worm_idx} ({len(true_names)} neurons) {method} acc={acc:.3f}")
        assert acc > 0.5, (method, acc)

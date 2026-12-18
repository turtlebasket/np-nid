"""End-to-end test of the TIFF -> detection -> auto_id path on a synthetic
NeuroPAL stack rendered from the atlas, so the true IDs are known."""

from pathlib import Path

import numpy as np
import pytest
import tifffile
from neuron_id import WormOrientation, load_atlas
from neuron_id.composite_tiff import (
    detect_neurons,
    load_composite_tiff,
    run_id,
    select_head,
    voxels_to_um,
)

ATLAS = Path(__file__).parents[1] / "data" / "atlas_xx_rgb.mat"
VOXEL = (1.0, 0.1604, 0.1604)  # z, y, x microns, as the innovation core scope
SHAPE = (42, 320, 2200)  # z, y, x


def _lut(rgb: tuple[int, int, int]) -> np.ndarray:
    ramp = np.arange(256, dtype=np.uint8)
    return np.stack([ramp * (c // 255) for c in rgb]).astype(np.uint8)


def render(tmp_path: Path, mirror: bool = False, seed: int = 0):
    """Render atlas neurons (positions jittered by their covariance) as
    Gaussian blobs into a ZCYX uint16 ImageJ hyperstack with NeuroPAL LUTs
    and no calibration, plus a posterior 'nerve cord' of unlabelled neurons.

    Returns the path, true voxel centres (z, y, x), their names ('' for the
    extra neurons) and the atlas.
    """
    rng = np.random.default_rng(seed)
    atlas = load_atlas(str(ATLAS), "head")
    mu = np.asarray(atlas["mu"], dtype=np.float64)
    sigma = np.asarray(atlas["sigma"], dtype=np.float64)
    names = [str(n) for n in atlas["names"]]

    # The atlas frame is more compact than a real head (a quarter of its
    # neurons are < 2 um from a neighbour), so scale it up; auto_id fits an
    # affine transform and absorbs the scale.
    pos = 1.3 * np.array(
        [
            rng.multivariate_normal(mu[i, :3], sigma[:3, :3, i] * 0.1)
            for i in range(len(names))
        ]
    )
    col = mu[:, 3:6]
    # Atlas frame: column 0 runs nose (-) to tail (+). Put it along image x
    # with the nose on the left; columns 1 and 2 go to y and z (swapped when
    # mirror, which reflects the worm).
    lat, dv = (pos[:, 2], pos[:, 1]) if mirror else (pos[:, 1], pos[:, 2])
    zyx_um = np.stack(
        [dv - dv.min() + 6, lat - lat.min() + 12, pos[:, 0] - pos[:, 0].min() + 15], 1
    )

    # Posterior cord: 25 neurons beyond the head with random colours.
    n_extra = 25
    x0 = zyx_um[:, 2].max()
    cord = np.stack(
        [
            np.full(n_extra, zyx_um[:, 0].mean()) + rng.normal(0, 1, n_extra),
            np.full(n_extra, zyx_um[:, 1].mean()) + rng.normal(0, 2, n_extra),
            x0 + 25 + np.arange(n_extra) * 3.5,
        ],
        1,
    )
    zyx_um = np.vstack((zyx_um, cord))
    col = np.vstack((col, rng.uniform(-1, 20, (n_extra, 3))))
    names = names + [""] * n_extra

    vox = np.asarray(VOXEL)
    centres = zyx_um / vox
    assert (centres.max(0) < np.array(SHAPE) - 3).all(), centres.max(0)

    # Background 100, colours scaled from atlas z-units, W pan-neuronal.
    amp = np.hstack((np.clip(col, 0, None) * 40 + 20, np.full((len(names), 1), 1500.0)))
    img = np.full((SHAPE[0], 4) + SHAPE[1:], 100.0, dtype=np.float32)
    s = np.array([1.2, 0.8, 0.8]) / vox  # blob sigma in voxels
    half = np.ceil(3 * s).astype(int)
    for c_vox, a in zip(centres, amp):
        base = np.floor(c_vox).astype(int)
        lo = np.maximum(base - half, 0)
        hi = np.minimum(base + half + 1, SHAPE)
        g = np.ogrid[tuple(slice(l, h) for l, h in zip(lo, hi))]
        w = np.exp(-0.5 * sum(((gi - ci) / si) ** 2 for gi, ci, si in zip(g, c_vox, s)))
        img[lo[0] : hi[0], :, lo[1] : hi[1], lo[2] : hi[2]] += (
            w[:, None] * a[None, :, None, None]
        ).astype(np.float32)
    img += rng.normal(0, 4, img.shape).astype(np.float32)
    data = np.clip(img, 0, 65535).astype(np.uint16)

    # Write channels as B, R, G, W to exercise LUT-based channel inference.
    order = [2, 0, 1, 3]
    luts = [
        _lut(rgb) for rgb in [(0, 0, 255), (255, 0, 0), (0, 255, 0), (255, 255, 255)]
    ]
    path = tmp_path / "synthetic.tiff"
    tifffile.imwrite(
        path, data[:, order], imagej=True, metadata={"axes": "ZCYX", "LUTs": luts}
    )
    return path, centres, names, atlas


def match(det_vox: np.ndarray, true_vox: np.ndarray, tol_um: float = 2.0) -> np.ndarray:
    """Index of the true neuron within tol_um of each detection, or -1."""
    d = np.linalg.norm(
        (det_vox[:, None, :] - true_vox[None, :, :]) * np.asarray(VOXEL), axis=2
    )
    idx = d.argmin(1)
    idx[d.min(1) > tol_um] = -1
    return idx


def test_load_requires_voxel_size(tmp_path: Path):
    path, *_ = render(tmp_path)
    with pytest.raises(ValueError, match="voxel"):
        load_composite_tiff(path)


def test_load_infers_rgbw_from_luts(tmp_path: Path):
    path, *_ = render(tmp_path)
    stack = load_composite_tiff(path, voxel_size_um=VOXEL)
    assert stack.channels == ("R", "G", "B", "W")
    assert stack.data.shape == (SHAPE[0], 4, *SHAPE[1:])
    # W was written last in the file and is the brightest channel.
    assert stack.data[:, 3].max() > stack.data[:, :3].max()


def test_detection_and_head_selection(tmp_path: Path):
    path, true_vox, names, atlas = render(tmp_path)
    stack = load_composite_tiff(path, voxel_size_um=VOXEL)
    det = detect_neurons(stack)

    hit = match(det.voxels, true_vox)
    is_head = np.array([n != "" for n in names])
    found = set(hit[hit >= 0].tolist())
    recall = len(found & set(np.nonzero(is_head)[0].tolist())) / is_head.sum()
    precision = (hit >= 0).mean()
    print(f"detections {len(hit)}, recall {recall:.2f}, precision {precision:.2f}")
    assert recall > 0.8, recall
    assert precision > 0.95, precision

    head = select_head(det, stack, atlas, nose="left")
    true_head = (hit >= 0) & is_head[np.maximum(hit, 0)]
    true_cord = (hit >= 0) & ~is_head[np.maximum(hit, 0)]
    print(f"head kept {head[true_head].mean():.2f}, cord kept {head[true_cord].sum()}")
    assert head[true_head].mean() > 0.95
    assert head[true_cord].sum() <= 3


@pytest.mark.parametrize("method", ["stat_atlas", "crf_id"])
@pytest.mark.parametrize("mirror", [False, True])
def test_id_end_to_end(tmp_path: Path, method: str, mirror: bool):
    path, true_vox, names, atlas = render(tmp_path, mirror=mirror)
    # render(mirror=False) puts AP=+x, LR=-y, DV=+z (proper det=+1 relative to
    # atlas_xx_rgb.mat). render(mirror=True) swaps y and z (reflected det=-1,
    # corresponding to a microscope with opposite voxel handedness h_scope=-1).
    orientation = (
        WormOrientation(nose="left", vnc="other", scope_handedness=-1)
        if mirror
        else None
    )
    out = run_id(
        path,
        atlas,
        nose="left",
        method=method,
        voxel_size_um=VOXEL,
        orientation=orientation,
    )
    assert out.result.method == method

    hit = match(out.detections.voxels[out.head], true_vox)
    pairs = [
        (names[h], out.result.ids[i]) for i, h in enumerate(hit) if h >= 0 and names[h]
    ]
    acc = float(np.mean([t == p for t, p in pairs]))
    print(
        f"method={method} mirror={mirror}: {len(pairs)} matched head neurons, accuracy {acc:.2f}"
    )
    assert acc > 0.5, acc


def test_voxels_to_um_axes():
    v = np.array([[1, 2, 3]])
    assert voxels_to_um(v, (2.0, 0.5, 0.25)).tolist() == [[0.75, 1.0, 2.0]]
    assert voxels_to_um(v, (2.0, 0.5, 0.25), "yxz").tolist() == [[1.0, 0.75, 2.0]]
    assert voxels_to_um(v, (2.0, 0.5, 0.25), "x-yz").tolist() == [[0.75, -1.0, 2.0]]
    with pytest.raises(ValueError):
        voxels_to_um(v, (1, 1, 1), "xxz")

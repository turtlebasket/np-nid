"""Tests for NeuroPAL colour histogram matching (``neuron_id.histmatch``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import neuron_id as nid
import numpy as np
import pytest
from neuron_id.cli import main as cli_main
from neuron_id.composite_tiff import read_colors
from neuron_id.histmatch import BUNDLED_REFERENCE, MatchOn, NoWormError, level_table
from scipy.io import savemat
from test_cli import (  # pyright: ignore[reportImplicitRelativeImport]
    _write_synthetic_composite_tiff,
    _write_synthetic_split_scan,
    dummy_method,  # noqa: F401  (fixture)
)


def _eats_worm_match_histogram(A: np.ndarray, ref: np.ndarray, A_max: int, ref_max: int) -> np.ndarray:
    """``match_histogram`` from focolab/image-processing
    (``improc/NPproc/process/histogram.py``, what eats-worm calls), with only
    its per-voxel loop replaced by indexing. Images are X x Y x Z x C."""
    image = np.asarray(A)
    ref_im = np.asarray(ref)
    im_flat = image.reshape(-1, image.shape[-1])
    ref_flat = ref_im.reshape(-1, ref_im.shape[-1])
    newim = np.zeros(A.shape)
    for ch in range(image.shape[3]):
        chan_flat = im_flat[:, ch]
        chan_ref_flat = ref_flat[:, ch]
        hist, _ = np.histogram(chan_flat, A_max, (0, A_max))
        refhist, _ = np.histogram(chan_ref_flat, ref_max, (0, ref_max))
        cdf = hist.cumsum() / chan_flat.size
        cdf_ref = refhist.cumsum() / chan_ref_flat.size
        M = np.zeros(A_max)
        for idx in range(A_max):
            M[idx] = np.argmin(np.abs(cdf[idx] - cdf_ref))
        newim[..., ch] = M[A[..., ch]]
    return newim


def _stack(image_xyzc: np.ndarray) -> nid.ZStack:
    return nid.ZStack(
        data=image_xyzc.transpose(2, 3, 1, 0).astype(np.float32),
        voxel_size_um=(1.0, 0.5, 0.5),
        channels=tuple("RGBW"[: image_xyzc.shape[-1]]),
    )


def _xyzc(stack: nid.ZStack) -> np.ndarray:
    return stack.data.transpose(3, 2, 0, 1)


def _worm_image(rng: np.random.Generator, shape=(40, 30, 6, 4), gain: float = 1.0) -> np.ndarray:
    """Noisy background with a bright block ("worm") in the middle; X x Y x Z x C."""
    image = rng.normal(100.0, 3.0, shape)
    image[10:30, 8:22, 1:5] += gain * rng.gamma(2.0, 150.0, (20, 14, 4, shape[3]))
    return np.clip(np.rint(image), 0, 4095).astype(np.int64)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_whole_volume_match_equals_eats_worm(seed: int) -> None:
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 300, size=(9, 8, 4, 4)).astype(np.int64)
    image[..., 1] //= 7  # few distinct levels: ties between reference levels
    ref = rng.integers(0, 500, size=(7, 6, 5, 4)).astype(np.int64)
    ref[..., 2] = (ref[..., 2] // 40) * 40  # empty reference levels: plateaus in the CDF

    ref_hist = nid.reference_histogram(_stack(ref), "whole")
    matched = nid.match_histogram(_stack(image), ref_hist, "whole")

    expected = _eats_worm_match_histogram(image, ref, 300, 500)
    np.testing.assert_array_equal(_xyzc(matched), expected)


def test_level_table_is_first_argmin() -> None:
    rng = np.random.default_rng(3)
    cdf_ref = np.cumsum(rng.integers(0, 3, 400)).astype(float)
    cdf_ref /= cdf_ref[-1]
    cdf = np.sort(np.concatenate([rng.random(200), cdf_ref[::7], [0.0, 1.0, 1.5]]))
    expected = [int(np.argmin(np.abs(v - cdf_ref))) for v in cdf]
    np.testing.assert_array_equal(level_table(cdf, cdf_ref), expected)


@pytest.mark.parametrize("match_on", ["worm", "whole"])
def test_match_to_own_histogram_is_identity(match_on: MatchOn) -> None:
    image = _worm_image(np.random.default_rng(4))
    stack = _stack(image)
    matched = nid.match_histogram(stack, nid.reference_histogram(stack, match_on), match_on)
    if match_on == "whole":
        np.testing.assert_array_equal(matched.data, stack.data)
    else:  # levels the worm never takes move to a neighbouring worm level
        mask = nid.body_mask([stack.data[:, c] for c in range(4)])
        np.testing.assert_array_equal(matched.data.transpose(1, 0, 2, 3)[:, mask], stack.data.transpose(1, 0, 2, 3)[:, mask])
    assert matched.data is not stack.data


def test_worm_match_takes_levels_from_the_worm_only() -> None:
    rng = np.random.default_rng(5)
    image, ref = _worm_image(rng), _worm_image(rng, gain=3.0)
    stack, ref_stack = _stack(image), _stack(ref)
    mask = nid.body_mask([stack.data[:, c] for c in range(4)])
    assert 0.05 < mask.mean() < 0.5

    matched = nid.match_histogram(stack, nid.reference_histogram(ref_stack, "worm"), "worm")
    ref_mask = nid.body_mask([ref_stack.data[:, c] for c in range(4)])
    for c in range(4):
        got = np.percentile(matched.data[:, c][mask], [10, 50, 90])
        want = np.percentile(ref_stack.data[:, c][ref_mask], [10, 50, 90])
        np.testing.assert_allclose(got, want, rtol=0.05)
        order = np.argsort(stack.data[:, c].ravel(), kind="stable")
        assert np.all(np.diff(matched.data[:, c].ravel()[order]) >= 0)  # one monotone table

    # RGB reference: W is left as it is.
    rgb_only = nid.match_histogram(stack, nid.reference_histogram(ref_stack, "worm")[:, :3], "worm")
    np.testing.assert_array_equal(rgb_only.data[:, 3], stack.data[:, 3])
    assert not np.array_equal(rgb_only.data[:, 0], stack.data[:, 0])


def test_no_worm_and_bad_input() -> None:
    flat = _stack(np.full((12, 12, 4, 4), 100, dtype=np.int64))
    ref = np.ones((16, 4))
    with pytest.raises(NoWormError):
        nid.match_histogram(flat, ref, "worm")
    with pytest.raises(ValueError, match="shape"):
        nid.match_histogram(flat, np.ones(16), "whole")
    with pytest.raises(ValueError, match="non-negative"):
        nid.match_histogram(flat, -ref, "whole")
    with pytest.raises(ValueError, match="match_on"):
        nid.match_histogram(flat, ref, "body")  # pyright: ignore[reportArgumentType]


def test_bundled_reference() -> None:
    assert BUNDLED_REFERENCE.is_file()
    worm = nid.load_reference_histogram()
    whole = nid.load_reference_histogram(match_on="whole")
    assert worm.shape == whole.shape == (65536, 4)
    # 11_YAaLR.mat is 284 x 1011 x 42 voxels; its worm is a fraction of them.
    np.testing.assert_array_equal(whole.sum(axis=0), 284 * 1011 * 42)
    assert np.all(worm.sum(axis=0) == worm[:, 0].sum())
    assert 0.1 < worm[:, 0].sum() / whole[:, 0].sum() < 0.25
    assert np.all(worm <= whole)


def test_load_reference_histogram_formats(tmp_path: Path) -> None:
    rng = np.random.default_rng(6)
    ref = rng.integers(1, 50, size=(512, 3)).astype(np.float64)

    savemat(tmp_path / "ref_histogram.mat", {"avg_hist": ref})
    np.save(tmp_path / "ref.npy", ref)
    np.savez(tmp_path / "ref.npz", avg_hist=ref, other=np.zeros(3))
    np.savez(tmp_path / "both.npz", worm=ref, whole=ref * 2)
    for name in ("ref_histogram.mat", "ref.npy", "ref.npz", "both.npz"):
        np.testing.assert_array_equal(nid.load_reference_histogram(tmp_path / name), ref)
    np.testing.assert_array_equal(nid.load_reference_histogram(tmp_path / "both.npz", "whole"), ref * 2)

    # NeuroPAL software .mat (X x Y x Z x C, 1-based prefs.RGBW), as the npex plugin's reference
    image = _worm_image(rng, shape=(40, 30, 6, 5)).astype(np.uint16)
    rgbw = np.array([[5, 4, 1, 2]])
    savemat(tmp_path / "image.mat", {"data": image, "prefs": {"RGBW": rgbw}})
    loaded = nid.load_reference_image(tmp_path / "image.mat")
    assert loaded.channels == ("R", "G", "B", "W")
    np.testing.assert_array_equal(_xyzc(loaded), image[..., rgbw[0] - 1])
    whole = nid.load_reference_histogram(tmp_path / "image.mat", "whole")
    for col, ch in enumerate(rgbw[0] - 1):
        counts = np.bincount(image[..., ch].ravel())
        np.testing.assert_array_equal(whole[: counts.size, col], counts)
    worm = nid.load_reference_histogram(tmp_path / "image.mat", "worm")
    assert 0 < worm[:, 0].sum() < whole[:, 0].sum()

    with pytest.raises(ValueError, match="unsupported"):
        nid.load_reference_histogram(tmp_path / "ref.csv")
    savemat(tmp_path / "bad.mat", {"x": ref})
    with pytest.raises(ValueError, match="NeuroPAL image"):
        nid.load_reference_histogram(tmp_path / "bad.mat")


def test_load_scan_reads_colors_from_matched_stack(tmp_path: Path) -> None:
    tiff_path, _ = _write_synthetic_composite_tiff(tmp_path / "scan.tif")

    def load(**extra: Any) -> nid.Scan:  # pyright: ignore[reportExplicitAny]
        return nid.load_scan(
            tiff_path, atlas="nwb_full", nose="left", voxel_size=(1.0, 0.4, 0.4), **extra
        )

    plain = load()
    matched = load(hist_match=True)

    # Detection runs on the raw stack either way; only the colours change.
    np.testing.assert_array_equal(matched.zyx, plain.zyx)
    assert not np.allclose(matched.colors, plain.colors)

    expected_stack = nid.match_histogram(plain.stack)  # bundled reference, worm only
    np.testing.assert_array_equal(matched.stack.data, expected_stack.data)
    atlas = nid.load_any_atlas("nwb_full")
    expected = nid.calibrate_colors_to_atlas(read_colors(expected_stack, plain.zyx), atlas)
    np.testing.assert_allclose(matched.colors, expected)

    ref = nid.load_reference_histogram()
    from_array = nid.scan_from_stack(plain.stack, atlas="nwb_full", nose="left", hist_match=ref)
    np.testing.assert_allclose(from_array.colors, matched.colors)

    whole = load(hist_match=True, hist_match_on="whole")
    assert not np.allclose(whole.colors, matched.colors)


def test_cli_hist_match_on_split_scan(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    dummy_method: str,  # noqa: F811
) -> None:
    folder = _write_synthetic_split_scan(tmp_path / "scan")
    np.save(tmp_path / "ref.npy", nid.load_reference_histogram(match_on="whole"))

    plain = nid.load_scan(folder, atlas="nwb_full", xy_um=0.4)
    matched = nid.load_scan(folder, atlas="nwb_full", xy_um=0.4, hist_match=True)
    np.testing.assert_array_equal(matched.zyx, plain.zyx)
    assert not np.allclose(matched.colors, plain.colors)
    np.testing.assert_array_equal(matched.stack.data, nid.match_histogram(plain.stack).data)

    base = ["identify", str(folder), "--method", dummy_method, "--xy-um", "0.4"]
    assert cli_main([*base, "--hist-match"]) == 0
    assert cli_main([*base, "--hist-match", str(tmp_path / "ref.npy"), "--hist-match-on", "whole"]) == 0
    assert capsys.readouterr().out
    assert cli_main([*base, "--hist-match", str(tmp_path / "missing.npy")]) != 0

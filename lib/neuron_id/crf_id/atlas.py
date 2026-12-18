"""Data-driven and Gaussian-derived pairwise atlases for CRF_ID.

A ``CRFAtlas`` encodes the relational anatomical statistics used by CRF_ID and
CRF_ID 2.0:

- ``pa_matrix[a, b]``: probability that neuron ``a`` is anterior to ``b``
  (smaller coordinate along the canonical AP axis)
- ``lr_matrix[a, b]``: probability that neuron ``a`` is left of ``b``
- ``dv_matrix[a, b]``: probability that neuron ``a`` is dorsal/ventral
  relative to ``b``
- ``angle_vec[a, b]``: mean unit displacement vector from ``a`` to ``b``
- ``dist_matrix[a, b]``: mean pairwise distance normalized by ``scale``
- optional colour statistics (``mu_col``, ``sigma_col``) for NeuroPAL strains

Atlases can be built directly from:

1. WormID / NWBelegans ``.npz`` dicts containing per-worm ``aligned`` arrays
   ``(K, 3+C, M)`` — producing a genuinely data-driven CRF_ID 2.0 atlas.
2. StatAtlas Gaussian ``.mat`` / ``.npz`` dicts ``(mu, sigma, names)`` —
   computing exact closed-form Gaussian pairwise ordering probabilities via the
   standard normal CDF.
3. Native MATLAB CRF_ID ``.mat`` atlas files (``PA_matrix``, ``LR_matrix``,
   ``DV_matrix``, ``angle_vec_atlas``, ``X_rot``, ``Neuron_head``).
"""

from dataclasses import dataclass
from os import PathLike
from typing import Any

import numpy as np
from scipy.io import loadmat, whosmat
from scipy.special import ndtr

from ..orientation import atlas_anatomical_basis
from ..types import FloatArray


@dataclass
class CRFAtlas:
    """Pairwise relational + colour atlas for CRF_ID.

    Positions ``mu_pos`` and covariances ``sigma_pos`` are stored in the
    orthonormal anatomical frame ``(AP, DV, LR)`` (col 0 = Anterior->Posterior,
    col 1 = Dorsal->Ventral, col 2 = Left->Right).
    """

    names: list[str]
    mu_pos: FloatArray  # (K, 3) anatomical (AP, DV, LR) coordinates
    sigma_pos: FloatArray  # (3, 3, K) positional covariances in anatomical frame
    mu_col: FloatArray | None  # (K, C) colour means, or None if position-only
    sigma_col: FloatArray | None  # (C, C, K) colour covariances, or None
    pa_matrix: FloatArray  # (K, K) P(AP_a < AP_b)
    lr_matrix: FloatArray  # (K, K) P(LR_a < LR_b)
    dv_matrix: FloatArray  # (K, K) P(DV_a < DV_b)
    angle_vec: FloatArray  # (K, K, 3) mean unit vector a -> b in (AP, DV, LR)
    dist_matrix: FloatArray  # (K, K) mean pairwise distance / scale
    scale: float  # RMS radius of mu_pos (physical units)
    frame_rot: FloatArray  # (3, 3) orthogonal transform from atlas to (AP, DV, LR)
    frame_mean: FloatArray  # (3,) atlas centroid subtracted before frame_rot
    bodypart: str = "head"
    source: str = "gaussian"

    def to_atlas_coords(self, canonical_pos: FloatArray) -> FloatArray:
        """Map anatomical-frame positions back to the source atlas frame."""
        return canonical_pos @ self.frame_rot.T + self.frame_mean


def _rms_scale(pos: FloatArray) -> float:
    centred = pos - pos.mean(axis=0, keepdims=True)
    s = float(np.sqrt(np.mean(np.sum(centred**2, axis=1))))
    return max(s, 1e-6)


def _gaussian_pairwise(
    mu_pos: FloatArray, sigma_pos: FloatArray, scale: float
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Analytical pairwise PA/LR/DV probabilities, unit angles, and normalized
    distances from per-neuron Gaussian parameters in ``(AP, DV, LR)`` order."""
    diff = mu_pos[None, :, :] - mu_pos[:, None, :]  # (K, K, 3): mu_b - mu_a
    var = np.stack([sigma_pos[d, d, :] for d in range(3)], axis=1)  # (K, 3)
    var = np.maximum(var, 1e-6)
    std_pair = np.sqrt(var[:, None, :] + var[None, :, :])  # (K, K, 3)

    probs = ndtr(diff / std_pair)  # (K, K, 3) in (AP, DV, LR) order
    pa = probs[:, :, 0]
    dv = probs[:, :, 1]
    lr = probs[:, :, 2]
    np.fill_diagonal(pa, 0.5)
    np.fill_diagonal(lr, 0.5)
    np.fill_diagonal(dv, 0.5)

    dist = np.linalg.norm(diff, axis=2)  # (K, K)
    angle_vec = np.zeros_like(diff)
    nz = dist > 1e-9
    angle_vec[nz] = diff[nz] / dist[nz, None]
    return pa, lr, dv, angle_vec, dist / scale


def _empirical_pairwise(
    aligned_pos: FloatArray,
    mu_pos: FloatArray,
    sigma_pos: FloatArray,
    scale: float,
    prior_strength: float = 1.0,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Data-driven CRF_ID 2.0 pairwise statistics from M aligned worms
    ``(K, 3, M)`` in ``(AP, DV, LR)`` order with NaN-safe Bayesian shrinkage."""
    pa_g, lr_g, dv_g, ang_g, dist_g = _gaussian_pairwise(mu_pos, sigma_pos, scale)

    k, _, m = aligned_pos.shape
    valid = ~np.isnan(aligned_pos).any(axis=1)  # (K, M)

    pa_sum = np.zeros((k, k), dtype=np.float64)
    lr_sum = np.zeros((k, k), dtype=np.float64)
    dv_sum = np.zeros((k, k), dtype=np.float64)
    ang_sum = np.zeros((k, k, 3), dtype=np.float64)
    dist_sum = np.zeros((k, k), dtype=np.float64)
    counts = np.zeros((k, k), dtype=np.float64)

    for w in range(m):
        idx = np.nonzero(valid[:, w])[0]
        if idx.size < 2:
            continue
        p = aligned_pos[idx, :, w]  # (n_w, 3) in (AP, DV, LR)
        diff = p[None, :, :] - p[:, None, :]  # (n_w, n_w, 3): p_b - p_a
        d = np.linalg.norm(diff, axis=2)

        sub_atlas_scale = _rms_scale(mu_pos[idx])
        worm_scale = _rms_scale(p)
        d_norm = d * (sub_atlas_scale / worm_scale) / scale

        u = np.zeros_like(diff)
        nz = d > 1e-9
        u[nz] = diff[nz] / d[nz, None]

        # Column order: 0 = AP (pa), 1 = DV (dv), 2 = LR (lr).
        gt_pa = (diff[:, :, 0] > 0).astype(np.float64) + 0.5 * (diff[:, :, 0] == 0)
        gt_dv = (diff[:, :, 1] > 0).astype(np.float64) + 0.5 * (diff[:, :, 1] == 0)
        gt_lr = (diff[:, :, 2] > 0).astype(np.float64) + 0.5 * (diff[:, :, 2] == 0)

        ix = np.ix_(idx, idx)
        pa_sum[ix] += gt_pa
        dv_sum[ix] += gt_dv
        lr_sum[ix] += gt_lr
        dist_sum[ix] += d_norm
        ang_sum[ix] += u
        counts[ix] += 1.0

    denom = counts + prior_strength
    pa = (pa_sum + prior_strength * pa_g) / denom
    lr = (lr_sum + prior_strength * lr_g) / denom
    dv = (dv_sum + prior_strength * dv_g) / denom
    dist = (dist_sum + prior_strength * dist_g) / denom

    ang = (ang_sum + prior_strength * ang_g) / denom[:, :, None]
    ang_norm = np.linalg.norm(ang, axis=2)
    nz = ang_norm > 1e-9
    ang[nz] /= ang_norm[nz, None]
    ang[~nz] = ang_g[~nz]

    for mat in (pa, lr, dv):
        np.fill_diagonal(mat, 0.5)
    np.fill_diagonal(dist, 0.0)
    idx_diag = np.arange(k)
    ang[idx_diag, idx_diag, :] = 0.0
    return pa, lr, dv, ang, dist


def build_crf_atlas(
    atlas: dict[str, Any] | CRFAtlas,  # pyright: ignore[reportExplicitAny]
    prior_strength: float = 1.0,
) -> CRFAtlas:
    """Convert a StatAtlas / WormID atlas dict (from ``load_atlas`` or
    ``load_atlas_npz``) into a ``CRFAtlas`` in anatomical ``(AP, DV, LR)``
    coordinates."""
    if isinstance(atlas, CRFAtlas):
        return atlas

    mu = np.asarray(atlas["mu"], dtype=np.float64)
    sigma = np.asarray(atlas["sigma"], dtype=np.float64)
    names = [str(n) for n in atlas["names"]]  # pyright: ignore[reportAny]
    bodypart = str(atlas.get("bodypart", "head"))

    basis = atlas_anatomical_basis(atlas)
    rot, mean = basis.axes, basis.origin
    mu_pos = basis.to_anatomical(mu[:, :3])
    sigma_pos = np.einsum("ji,jkn,kl->iln", rot, sigma[:3, :3, :], rot)
    scale = basis.scale

    if mu.shape[1] > 3:
        mu_col: FloatArray | None = mu[:, 3:6].copy()
        sigma_col: FloatArray | None = sigma[3:6, 3:6, :].copy()
    else:
        mu_col = None
        sigma_col = None

    aligned_raw = atlas.get("aligned")
    if (
        aligned_raw is not None
        and np.asarray(aligned_raw).ndim == 3
        and np.asarray(aligned_raw).shape[0] == len(names)
    ):
        aligned_arr = np.asarray(aligned_raw, dtype=np.float64)
        # Note: in NWBelegans .npz atlases, `aligned` can sit in a different
        # coordinate frame (rotated/reflected) than `mu`. Derive its own
        # anatomical (AP, DV, LR) basis from its mean positions so empirical
        # PA/DV/LR/angle statistics always match `mu_pos`'s exact frame.
        mean_al = np.nanmean(aligned_arr[:, :3, :], axis=2)
        valid_al = ~np.isnan(mean_al).any(axis=1)
        if int(valid_al.sum()) >= 10:
            al_basis = atlas_anatomical_basis(
                {
                    "mu": mean_al[valid_al],
                    "names": [names[i] for i in np.nonzero(valid_al)[0]],
                }
            )
            al_mean, al_rot = al_basis.origin, al_basis.axes
        else:
            al_mean, al_rot = mean, rot
        aligned_pos = np.einsum(
            "kdm,di->kim", aligned_arr[:, :3, :] - al_mean[None, :, None], al_rot
        )
        pa, lr, dv, ang, dist = _empirical_pairwise(
            aligned_pos, mu_pos, sigma_pos, scale, prior_strength=prior_strength
        )
        source = "aligned_worms"
    else:
        pa, lr, dv, ang, dist = _gaussian_pairwise(mu_pos, sigma_pos, scale)
        source = "gaussian"

    return CRFAtlas(
        names=names,
        mu_pos=mu_pos,
        sigma_pos=sigma_pos,
        mu_col=mu_col,
        sigma_col=sigma_col,
        pa_matrix=pa,
        lr_matrix=lr,
        dv_matrix=dv,
        angle_vec=ang,
        dist_matrix=dist,
        scale=scale,
        frame_rot=rot,
        frame_mean=mean,
        bodypart=bodypart,
        source=source,
    )


def is_crf_atlas_mat(path: str | PathLike[str]) -> bool:
    """Return True if a ``.mat`` file appears to be a native CRF_ID atlas."""
    try:
        names = {entry[0] for entry in whosmat(str(path))}
    except (OSError, ValueError, TypeError):
        return False
    return bool({"PA_matrix", "LR_matrix", "DV_matrix"} <= names)


def load_crf_atlas_mat(path: str | PathLike[str]) -> CRFAtlas:
    """Load a native MATLAB CRF_ID / CRF_ID 2.0 ``.mat`` atlas file.

    Recognises the standard variable names from ``shiveshc/CRF_Cell_ID`` and
    ``lu-lab/CRF-Cell-ID-2.0``: ``PA_matrix``, ``LR_matrix``, ``DV_matrix``,
    ``angle_vec_atlas`` (optional), ``X_rot`` / ``mu_pos``, and
    ``Neuron_head`` / ``names``.
    """
    content = loadmat(str(path), simplify_cells=True)

    names_raw = None
    for key in ("Neuron_head", "neuron_names", "names"):
        if key in content and content[key] is not None:
            names_raw = content[key]
            break
    if names_raw is None:
        raise ValueError(f"{path}: missing neuron name array (Neuron_head / names)")
    names = [str(n).strip() for n in np.atleast_1d(names_raw)]
    k = len(names)

    pa = np.asarray(content["PA_matrix"], dtype=np.float64)
    lr = np.asarray(content["LR_matrix"], dtype=np.float64)
    dv = np.asarray(content["DV_matrix"], dtype=np.float64)
    for mat_name, mat in (("PA_matrix", pa), ("LR_matrix", lr), ("DV_matrix", dv)):
        if mat.shape != (k, k):
            raise ValueError(f"{path}: {mat_name} has shape {mat.shape}, expected {(k, k)}")

    pos_raw = content.get("X_rot")
    if pos_raw is None:
        pos_raw = content.get("mu_pos")
    if pos_raw is None:
        pos_raw = content.get("mu_marker")
    if pos_raw is None:
        raise ValueError(f"{path}: missing reference coordinates (X_rot / mu_pos)")
    mu_pos = np.asarray(pos_raw, dtype=np.float64)[:, :3]
    mean = mu_pos.mean(axis=0)
    mu_pos = mu_pos - mean
    scale = _rms_scale(mu_pos)

    sigma_raw = content.get("sigma_pos")
    if sigma_raw is not None:
        sigma_pos = np.asarray(sigma_raw, dtype=np.float64)
    else:
        default_var = (0.15 * scale) ** 2
        sigma_pos = np.repeat(np.eye(3)[:, :, None] * default_var, k, axis=2)

    diff = mu_pos[None, :, :] - mu_pos[:, None, :]
    dist = np.linalg.norm(diff, axis=2)
    if "angle_vec_atlas" in content:
        ang = np.asarray(content["angle_vec_atlas"], dtype=np.float64)
        if ang.shape != (k, k, 3):
            ang = np.zeros_like(diff)
            nz = dist > 1e-9
            ang[nz] = diff[nz] / dist[nz, None]
    else:
        ang = np.zeros_like(diff)
        nz = dist > 1e-9
        ang[nz] = diff[nz] / dist[nz, None]

    mu_col = None
    sigma_col = None
    if "mu_col" in content:
        mu_col = np.asarray(content["mu_col"], dtype=np.float64)
        if "sigma_col" in content:
            sigma_col = np.asarray(content["sigma_col"], dtype=np.float64)
        else:
            c = mu_col.shape[1]
            sigma_col = np.repeat(np.eye(c)[:, :, None], k, axis=2)

    return CRFAtlas(
        names=names,
        mu_pos=mu_pos,
        sigma_pos=sigma_pos,
        mu_col=mu_col,
        sigma_col=sigma_col,
        pa_matrix=pa,
        lr_matrix=lr,
        dv_matrix=dv,
        angle_vec=ang,
        dist_matrix=dist / scale,
        scale=scale,
        frame_rot=np.eye(3, dtype=np.float64),
        frame_mean=mean,
        bodypart=str(content.get("bodypart", "head")),
        source="crf_mat",
    )

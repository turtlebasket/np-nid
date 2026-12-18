"""Automatic neuron identification against a statistical atlas.

Python port of ``+Methods/AutoId.m`` from NeuroPAL_ID
(https://github.com/Yemini-Lab/NeuroPAL_ID, commit e80d2f5), by Amin Nejatbakhsh,
Erdem Varol and the Yemini lab. The original is licensed under CC BY-NC-SA 4.0
(https://creativecommons.org/licenses/by-nc-sa/4.0/), so this derived file is
too: attribution required, no commercial use, and adaptations must be shared
under the same license.

The algorithm (Varol et al. 2020, MICCAI):

1. Global alignment: try ``THETA`` rotations about the worm's long axis, with
   the first two principal axes in both directions, as starting points.
2. Local alignment from each start, ``ITER_RWC`` times: assign observed neurons
   to atlas neurons (Hungarian on Mahalanobis distance), then refit affine
   position and colour transforms by multiple covariance regression. Fits that
   mirror the worm are rejected. Keep the start with the lowest final cost.
3. Score the aligned neurons against every atlas neuron, take the Hungarian
   assignment as the ID, and Sinkhorn-normalize the likelihoods for ranked
   candidates with probabilities.

Neurons whose labels are already known are pinned to those labels.

Deviations from the MATLAB code, each fixing an indexing slip in the original:

- ``mcr_solver`` drops the covariances of rows it drops for being NaN. MATLAB
  keeps the full covariance array, so whenever an atlas neuron goes unassigned
  every later row is weighted by its neighbour's covariance. Pass
  ``matlab_sigma_indexing=True`` to ``auto_id`` to reproduce that.
- Candidate probabilities stay paired with their candidates. MATLAB moves the
  deterministic ID to rank 1 without reordering the probabilities.
"""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp

from ..orientation import WormOrientation, preorient_positions
from ..types import ARTIFACT, NCANDIDATES, FloatArray, IdResult
from .image import Image

# Constants from AutoId.m.
ANNOTATION_WEIGHT = 1e1
ITER_SINKHORN = 500
ITER_RWC = 10
MIN_LOG_LIKELIHOOD = -1e9
MAX_LOG_LIKELIHOOD = 1e5
COLOR_LAMBDA = 1e5
THETA = np.arange(0, 2 * np.pi, 0.25)  # MATLAB 0:0.25:2*pi, 26 values

AutoIdResult = IdResult


# %% Utilities
def pca(x: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Principal axes as columns, matching MATLAB's pca: sorted by variance,
    with the largest-magnitude element of each column made positive."""
    mean = x.mean(0)
    _, _, vt = np.linalg.svd(x - mean, full_matrices=False)
    coeff = vt.T
    idx = np.argmax(np.abs(coeff), axis=0)
    signs = np.sign(coeff[idx, np.arange(coeff.shape[1])])
    signs[signs == 0] = 1
    return coeff * signs, mean


def rotmat(theta: float) -> FloatArray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def _proper_pca(x: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Principal axes with det(coeff) == +1 (never mirrors the point cloud)."""
    coeff, mean = pca(x)
    if np.linalg.det(coeff) < 0:
        coeff[:, 2] = -coeff[:, 2]
    return coeff, mean


def major_axis_align(pos: FloatArray, sign: int) -> FloatArray:
    coeff, mean = _proper_pca(pos)
    coeff[:, :2] = coeff[:, :2] * sign
    return (pos - mean) @ coeff


def pdist2_maha(x: FloatArray, mu: FloatArray, sigma: FloatArray) -> FloatArray:
    """Half the squared Mahalanobis distance of each row of x (NxD) to each
    component (mu KxD, sigma DxDxK), as in AutoId.pdist2_maha."""
    if x.shape[0] == 0:
        return np.zeros((0, mu.shape[0]))
    reg = sigma.transpose(2, 0, 1) + np.eye(sigma.shape[0]) * 1e-5
    inv = np.linalg.inv(reg)
    d = x[:, None, :] - mu[None, :, :]
    return np.einsum("nki,kij,nkj->nk", d, inv, d) / 2


def mcr_solver(
    y: FloatArray,
    x: FloatArray,
    sigma: FloatArray,
    lam: float,
    matlab_sigma_indexing: bool = False,
) -> FloatArray:
    """Multiple covariance regression: argmin_beta sum_i ||y_i - x_i beta||^2
    in the metric of sigma_i^-1, plus lam * ||beta - [I; 0]||^2 (the linear
    part is pulled towards identity and the intercept towards 0).

    Args:
        y: target (n x d)
        x: source with a trailing ones column (n x p), p = d + 1
        sigma: covariance of each row of y (d x d x n)
        lam: regularization strength
    """
    keep = ~(np.isnan(x).any(1) | np.isnan(y).any(1))
    n_keep = int(keep.sum())
    x, y = x[keep], y[keep]
    sigma = sigma[:, :, :n_keep] if matlab_sigma_indexing else sigma[:, :, keep]

    d, p = y.shape[1], x.shape[1]
    reg = sigma.transpose(2, 0, 1) + np.eye(d) * 1e-5
    inv = np.linalg.inv(reg)  # n x d x d
    xx = np.einsum("ni,nj->nij", x, x)  # n x p x p
    # sum_i kron(inv_i, x_i' x_i), and sum_i x_i' y_i inv_i
    a = np.einsum("nab,nij->aibj", inv, xx).reshape(d * p, d * p)
    b = np.einsum("ni,nk,nkj->ij", x, y, inv)  # p x d

    a = a + lam * np.eye(d * p)
    b = b + lam * np.vstack((np.eye(p - 1, d), np.zeros((1, d))))

    vec_beta = np.linalg.solve(a, b.reshape(-1, order="F"))
    return vec_beta.reshape((p, d), order="F")


def sinkhorn_logspace(log_p: FloatArray, niter: int) -> FloatArray:
    log_p = log_p.copy()
    finite = log_p[np.isfinite(log_p)]
    a = float(finite.min())
    log_p[np.isinf(log_p)] = a - 10000
    log_p[np.isnan(log_p)] = -a - 10000

    n1, n2 = log_p.shape
    n = max(n1, n2)
    log_p2 = np.full((n, n), -1e-100)
    log_p2[:n1, :n2] = log_p

    for _ in range(niter):
        log_p2 = log_p2 - logsumexp(log_p2, axis=0, keepdims=True)
        log_p2 = log_p2 - logsumexp(log_p2, axis=1, keepdims=True)

    return np.exp(log_p2)[:n1, :n2]


def hungarian(cost: FloatArray) -> FloatArray:
    """Binary NxK assignment matrix minimizing cost (rectangular allowed).
    Equivalent to AutoId's munkres_extended with max_fp = 0."""
    rows, cols = linear_sum_assignment(cost)
    assign = np.zeros(cost.shape)
    assign[rows, cols] = 1
    return assign


# %% Alignment
def update_permutation(
    colors: FloatArray,
    positions: FloatArray,
    mu: FloatArray,
    sigma: FloatArray,
    known: NDArray[np.intp],
) -> tuple[FloatArray, float]:
    """Assign observed neurons to atlas neurons. Returns the NxK assignment
    (columns of unassigned atlas neurons are NaN) and its cost."""
    x = np.hstack((positions, colors))
    dist = pdist2_maha(x, mu, sigma)  # N x K

    if known.size:
        dist[known[:, 0], :] = MAX_LOG_LIKELIHOOD
        dist[known[:, 0], known[:, 1]] = MIN_LOG_LIKELIHOOD

    assign = hungarian(dist)
    assign[:, ~assign.any(0)] = np.nan

    q = assign.copy()
    if known.size:
        q[known[:, 0], known[:, 1]] = np.nan
    cost = float(np.nansum(q * dist))
    return assign, cost


def _rwc_align(
    col: FloatArray,
    pos: FloatArray,
    mu: FloatArray,
    sigma: FloatArray,
    known: NDArray[np.intp],
    matlab_sigma_indexing: bool = False,
) -> tuple[FloatArray, FloatArray, float, FloatArray]:
    """Run ``ITER_RWC`` alternating Hungarian + MCR affine alignment steps
    starting from ``pos`` and ``col``. Returns ``(col, pos, cost, a_cum)``
    where ``a_cum`` is the cumulative 3x3 linear position transform."""
    k = mu.shape[0]
    weights = np.ones(k)
    if known.size:
        weights[known[:, 1]] = 1 / (k * ANNOTATION_WEIGHT)
    sigma_w = sigma * weights[None, None, :]

    ones = np.ones((pos.shape[0], 1))
    a_cum = np.eye(3, dtype=np.float64)
    for _ in range(ITER_RWC):
        assign, _ = update_permutation(col, pos, mu, sigma, known)

        beta_pos = mcr_solver(
            mu[:, :3],
            assign.T @ np.hstack((pos, ones)),
            sigma_w[:3, :3, :],
            0,
            matlab_sigma_indexing,
        )
        beta_col = mcr_solver(
            mu[:, 3:],
            assign.T @ np.hstack((col, ones)),
            sigma_w[3:, 3:, :],
            COLOR_LAMBDA,
            matlab_sigma_indexing,
        )

        # No mirror flips.
        if np.linalg.det(beta_pos[:3, :3]) < 0:
            return col, pos, np.inf, a_cum

        pos = np.hstack((pos, ones)) @ beta_pos
        col = np.hstack((col, ones)) @ beta_col
        a_cum = a_cum @ beta_pos[:3, :3]

    _, cost = update_permutation(col, pos, mu, sigma, known)
    return col, pos, cost, a_cum


def local_alignment(
    col: FloatArray,
    pos: FloatArray,
    mu: FloatArray,
    sigma: FloatArray,
    theta: float,
    sgn: int,
    known: NDArray[np.intp],
    matlab_sigma_indexing: bool = False,
) -> tuple[FloatArray, FloatArray, float]:
    """Align one starting orientation to the atlas (AutoId.local_alignment)."""
    pos = major_axis_align(pos, sgn)

    coeff_mu, mean_mu = _proper_pca(mu[:, :3])

    pos[:, 1:3] = pos[:, 1:3] @ rotmat(theta)
    pos = pos @ coeff_mu.T + mean_mu

    col_out, pos_out, cost, _ = _rwc_align(
        col, pos, mu, sigma, known, matlab_sigma_indexing
    )
    return col_out, pos_out, cost


def _preoriented_alignment(
    col: FloatArray,
    pos: FloatArray,
    atlas: dict[str, Any],  # pyright: ignore[reportExplicitAny]
    mu_raw: FloatArray,
    sigma_raw: FloatArray,
    orientation: WormOrientation,
    known: NDArray[np.intp],
    matlab_sigma_indexing: bool = False,
) -> tuple[FloatArray, FloatArray, FloatArray, float, dict[str, Any]]:  # pyright: ignore[reportExplicitAny]
    """Constrained-start alignment in the atlas's anatomical ``(AP, DV, LR)``
    frame using ``WormOrientation``."""
    pre = preorient_positions(pos, atlas, orientation, scale_to_atlas=True)
    basis = pre.basis

    mu_anat = mu_raw.copy()
    mu_anat[:, :3] = basis.to_anatomical(mu_raw[:, :3])
    sigma_anat = sigma_raw.copy()
    sigma_anat[:3, :3, :] = np.einsum(
        "ji,jkn,kl->iln", basis.axes, sigma_raw[:3, :3, :], basis.axes
    )

    roll_deg = pre.roll_window_deg
    if roll_deg >= 179.9:
        thetas = THETA
    else:
        n_steps = max(5, round(2.0 * roll_deg / 10.0) + 1)
        thetas = np.linspace(-np.deg2rad(roll_deg), np.deg2rad(roll_deg), n_steps)

    ap_signs = (+1, -1) if pre.allow_flip_ap else (+1,)
    max_dv_angle = np.deg2rad(min(179.0, roll_deg + 25.0))

    best_valid: tuple[FloatArray, FloatArray, float, dict[str, Any]] | None = None
    best_any: tuple[FloatArray, FloatArray, float, dict[str, Any]] | None = None

    for h_idx, h_val in enumerate(pre.handedness_candidates):
        p_h = pre.positions_anat.copy()
        if h_idx == 1:
            p_h[:, 2] = -p_h[:, 2]
        for sgn in ap_signs:
            p_s = p_h.copy()
            if sgn < 0:
                p_s[:, 0] = -p_s[:, 0]
                p_s[:, 1] = -p_s[:, 1]
            for theta in thetas:
                p_init = p_s.copy()
                p_init[:, 1:3] = p_init[:, 1:3] @ rotmat(float(theta))
                c_out, p_out, cost, a_cum = _rwc_align(
                    col, p_init, mu_anat, sigma_anat, known, matlab_sigma_indexing
                )
                meta: dict[str, Any] = {
                    "preoriented": True,
                    "sgn_ap": sgn,
                    "theta": float(theta),
                    "theta_deg": float(np.rad2deg(theta)),
                    "chirality": int(h_val),
                    "roll_window_deg": roll_deg,
                }
                if not np.isfinite(cost):
                    continue
                if best_any is None or cost < best_any[2]:
                    best_any = (c_out, p_out, cost, meta)

                # Verify cumulative affine transform stays within the constrained cone.
                within_cone = True
                if not pre.allow_flip_ap:
                    ap_mapped = a_cum[0]
                    ap_norm = float(np.linalg.norm(ap_mapped))
                    if ap_norm < 1e-9 or ap_mapped[0] / ap_norm < 0.5:
                        within_cone = False
                if within_cone and roll_deg < 179.9:
                    dv_init = np.array(
                        [0.0, np.cos(float(theta)), -np.sin(float(theta))]
                    )
                    dv_mapped = dv_init @ a_cum
                    dv_norm = float(np.linalg.norm(dv_mapped))
                    if dv_norm < 1e-9 or dv_mapped[1] / dv_norm < np.cos(max_dv_angle):
                        within_cone = False

                if within_cone and (best_valid is None or cost < best_valid[2]):
                    best_valid = (c_out, p_out, cost, meta)

    chosen = best_valid if best_valid is not None else best_any
    if chosen is None:
        raise RuntimeError("All constrained alignment starts were rejected (det < 0)")
    c_b, p_b, cost_b, meta_b = chosen
    if best_valid is None:
        meta_b = {**meta_b, "roll_guard_relaxed": True}

    aligned = np.hstack((p_b, c_b))
    return mu_anat, sigma_anat, aligned, cost_b, meta_b


def global_alignment(
    col: FloatArray,
    pos: FloatArray,
    mu: FloatArray,
    sigma: FloatArray,
    known: NDArray[np.intp],
    matlab_sigma_indexing: bool = False,
) -> tuple[FloatArray, float]:
    """Search THETA x {+1, -1} starts and keep the lowest-cost alignment.
    Returns the aligned Nx6 [positions colors] and its cost."""
    best: tuple[FloatArray, FloatArray, float] | None = None
    for sgn in (+1, -1):
        for theta in THETA:
            result = local_alignment(
                col, pos, mu, sigma, float(theta), sgn, known, matlab_sigma_indexing
            )
            if best is None or result[2] < best[2]:
                best = result
    assert best is not None
    col_b, pos_b, cost = best
    return np.hstack((pos_b, col_b)), cost


# %% Assignment
def compute_assignments(
    log_likelihood: FloatArray,
) -> tuple[NDArray[np.intp], NDArray[np.intp], FloatArray]:
    """Deterministic assignment plus ranked candidates (AutoId.compute_assignments).

    Returns:
        assignment: atlas index per neuron, -1 if unassigned
        ranks: NxNCANDIDATES atlas indices, -1 for "none of the atlas"
        probs: probabilities paired with ranks
    """
    n, k = log_likelihood.shape
    det_mat = hungarian(-log_likelihood)
    assignment = np.full(n, -1, dtype=np.intp)
    rows, cols = np.nonzero(det_mat)
    assignment[rows] = cols

    # sinkhorn_logspace_extended with max_fp = 0 reduces to a constant shift.
    p1 = (1 - 1e-50) / k
    p = sinkhorn_logspace(log_likelihood + np.log(p1), ITER_SINKHORN)

    ranks = np.zeros((n, NCANDIDATES), dtype=np.intp)
    probs = np.zeros((n, NCANDIDATES))
    for i in range(n):
        prow = np.append(p[i], 1 - np.nansum(p[i]))
        order = np.argsort(-prow, kind="stable")
        order[order == k] = -1  # "none of the atlas"
        cand = list(order[:NCANDIDATES])
        cand_p = list(prow[np.where(order[:NCANDIDATES] == -1, k, order[:NCANDIDATES])])

        if assignment[i] in cand:
            j = cand.index(assignment[i])
            cand.insert(0, cand.pop(j))
            cand_p.insert(0, cand_p.pop(j))
        else:
            cand = [int(assignment[i])] + cand[: NCANDIDATES - 1]
            pi = prow[k] if assignment[i] == -1 else prow[assignment[i]]
            cand_p = [float(pi)] + cand_p[: NCANDIDATES - 1]

        ranks[i] = cand
        probs[i] = cand_p

    return assignment, ranks, probs


def log_likelihood_of(
    aligned: FloatArray, mu: FloatArray, sigma: FloatArray, known: NDArray[np.intp]
) -> FloatArray:
    ll = -pdist2_maha(aligned, mu, sigma)
    if known.size:
        ll[known[:, 0], :] = MIN_LOG_LIKELIHOOD
        ll[known[:, 0], known[:, 1]] = MAX_LOG_LIKELIHOOD
    return ll


# %% Public API
def canonical_frame(
    mu: FloatArray, sigma: FloatArray
) -> tuple[FloatArray, FloatArray, Callable[[FloatArray], FloatArray]]:
    """Rigidly move the atlas positions into their centred principal-axis
    frame, which AutoId assumes (NeuroPAL's atlas_xx_rgb.mat is stored that
    way; atlases from Python's major_axis_align are not). The rotation is
    proper, so the atlas is never mirrored.

    Returns the moved mu and sigma, and a function mapping positions in the
    new frame back to the atlas's own coordinates.
    """
    coeff, mean = _proper_pca(mu[:, :3])

    mu_c = mu.copy()
    mu_c[:, :3] = (mu[:, :3] - mean) @ coeff
    sigma_c = sigma.copy()
    sigma_c[:3, :3, :] = np.einsum("ji,jkn,kl->iln", coeff, sigma[:3, :3, :], coeff)

    def to_atlas(pos: FloatArray) -> FloatArray:
        return pos @ coeff.T + mean

    return mu_c, sigma_c, to_atlas


def auto_id(
    atlas: dict[str, Any],  # pyright: ignore[reportExplicitAny]
    positions: FloatArray,
    colors: FloatArray | None = None,
    known: dict[int, str] | None = None,
    matlab_sigma_indexing: bool = False,
    orientation: WormOrientation | None = None,
) -> AutoIdResult:
    """Identify neurons by aligning them to a statistical atlas.

    Args:
        atlas: dict with mu (Kx6), sigma (6x6xK) and names, as returned by
            load_atlas or load_atlas_npz
        positions: Nx3 neuron positions, in physical units (e.g. microns)
        colors: NxC neuron colours; the first 3 channels (RGB) are used.
            Preprocess them as the atlas was (the NWBElegans atlases were
            histogram matched).
        known: optional {neuron index: atlas name} of labels to pin
        matlab_sigma_indexing: reproduce the original covariance indexing
            in mcr_solver (see module docstring)
        orientation: optional ``WormOrientation`` constraining starts to the
            atlas's anatomical ``(AP, DV, LR)`` frame and roll window.

    Returns:
        AutoIdResult (alias of IdResult)
    """
    if colors is None:
        raise ValueError("stat_atlas requires neuron color features (colors=None)")
    mu_raw = np.asarray(atlas["mu"], dtype=float)
    sigma_raw = np.asarray(atlas["sigma"], dtype=float)
    names = [str(n) for n in atlas["names"]]  # pyright: ignore[reportAny]

    pos = np.asarray(positions, dtype=float)
    col = np.asarray(colors, dtype=float)[:, :3]
    if pos.shape[0] < 4:
        raise ValueError("AutoID needs at least 4 neurons")
    if np.isnan(pos).any() or np.isnan(col).any():
        raise ValueError("positions and colors must not contain NaN")

    index = {n: i for i, n in enumerate(names)}
    pairs = [(i, index[n]) for i, n in (known or {}).items() if n in index]
    known_arr = np.array(pairs, dtype=np.intp).reshape(-1, 2)

    meta: dict[str, Any] = {}
    if orientation is not None:
        mu, sigma, aligned, cost, meta = _preoriented_alignment(
            col, pos, atlas, mu_raw, sigma_raw, orientation, known_arr, matlab_sigma_indexing
        )
        basis = preorient_positions(pos, atlas, orientation, scale_to_atlas=False).basis
        to_atlas = basis.to_atlas
    else:
        mu, sigma, to_atlas = canonical_frame(mu_raw, sigma_raw)
        aligned, cost = global_alignment(
            col, pos, mu, sigma, known_arr, matlab_sigma_indexing
        )

    ll = log_likelihood_of(aligned, mu, sigma, known_arr)
    assignment, ranks, probs = compute_assignments(ll)
    aligned[:, :3] = to_atlas(aligned[:, :3])

    def name(j: int) -> str:
        return ARTIFACT if j < 0 else names[j]

    return AutoIdResult(
        ids=[name(int(j)) for j in assignment],
        candidates=[[name(int(j)) for j in row] for row in ranks],
        probs=probs,
        aligned=aligned,
        cost=cost,
        log_likelihood=ll,
        method="stat_atlas",
        meta=meta,
    )


def auto_id_image(
    atlas: dict[str, Any],  # pyright: ignore[reportExplicitAny]
    im: Image,
    use_annotations: bool = True,
    matlab_sigma_indexing: bool = False,
) -> AutoIdResult:
    """Run auto_id on an Image and store the results on its neurons
    (deterministic_id, probabilistic_ids, probabilistic_probs, rank, aligned).

    Existing annotations are pinned when use_annotations is True.
    """
    positions = im.get_positions() * im.scale
    colors = im.get_colors_readout()
    known: dict[int, str] = {}
    if use_annotations:
        annotations: Sequence[str] = im.get_annotations()
        known = {i: a for i, a in enumerate(annotations) if a}

    result = auto_id(atlas, positions, colors, known, matlab_sigma_indexing)

    # Rank 1 = least confident, as in AutoId.add_to_image.
    order = np.argsort(result.probs[:, 0], kind="stable")
    rank = np.empty(len(order), dtype=np.intp)
    rank[order] = np.arange(1, len(order) + 1)

    for i, neuron in enumerate(im.neurons):
        neuron.deterministic_id = result.ids[i]
        neuron.probabilistic_ids = result.candidates[i]
        neuron.probabilistic_probs = result.probs[i]
        neuron.rank = int(rank[i])
        neuron.aligned = np.append(result.aligned[i], np.nan)

    return result

"""Automatic neuron identification against a statistical atlas.

Python port of ``+Methods/AutoId.m`` from NeuroPAL_ID
(https://github.com/Yemini-Lab/NeuroPAL_ID, commit e80d2f5), by Amin Nejatbakhsh,
Erdem Varol and the Yemini lab. The original is licensed under CC BY-NC-SA 4.0,
so this derived file is too: attribution required, no commercial use, and
adaptations must be shared under the same license.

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
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp

from .image import Image

FloatArray = NDArray[np.float64]

# Constants from AutoId.m.
NCANDIDATES = 7
ANNOTATION_WEIGHT = 1e1
ITER_SINKHORN = 500
ITER_RWC = 10
MIN_LOG_LIKELIHOOD = -1e9
MAX_LOG_LIKELIHOOD = 1e5
COLOR_LAMBDA = 1e5
THETA = np.arange(0, 2 * np.pi, 0.25)  # MATLAB 0:0.25:2*pi, 26 values
ARTIFACT = "Artifact"


@dataclass
class AutoIdResult:
    """Output of auto_id, one row per input neuron.

    ids: deterministic ID (``"Artifact"`` if no atlas neuron was assigned).
    candidates: top NCANDIDATES IDs, deterministic ID first.
    probs: probability of each candidate (NxNCANDIDATES).
    aligned: neuron positions and colours in atlas space (Nx6).
    cost: alignment cost of the chosen start.
    log_likelihood: NxK log-likelihood against every atlas neuron.
    """

    ids: list[str]
    candidates: list[list[str]]
    probs: FloatArray
    aligned: FloatArray
    cost: float
    log_likelihood: FloatArray = field(repr=False)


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


def major_axis_align(pos: FloatArray, sign: int) -> FloatArray:
    coeff, mean = pca(pos)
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
    inv = np.linalg.inv(sigma.transpose(2, 0, 1))  # n x d x d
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
    k = mu.shape[0]

    pos = major_axis_align(pos, sgn)

    coeff_mu, mean_mu = pca(mu[:, :3])
    coeff_mu = coeff_mu * np.linalg.det(coeff_mu)

    pos[:, 1:3] = pos[:, 1:3] @ rotmat(theta)
    pos = pos @ coeff_mu.T + mean_mu
    pos = major_axis_align(pos, 1)

    # Upweight neurons with known labels.
    weights = np.ones(k)
    if known.size:
        weights[known[:, 1]] = 1 / (k * ANNOTATION_WEIGHT)
    sigma_w = sigma * weights[None, None, :]

    ones = np.ones((pos.shape[0], 1))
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
            return col, pos, np.inf

        pos = np.hstack((pos, ones)) @ beta_pos
        col = np.hstack((col, ones)) @ beta_col

    _, cost = update_permutation(col, pos, mu, sigma, known)
    return col, pos, cost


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
    coeff, mean = pca(mu[:, :3])
    coeff = coeff * np.linalg.det(coeff)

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
    colors: FloatArray,
    known: dict[int, str] | None = None,
    matlab_sigma_indexing: bool = False,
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

    Returns:
        AutoIdResult
    """
    mu, sigma, to_atlas = canonical_frame(
        np.asarray(atlas["mu"], dtype=float), np.asarray(atlas["sigma"], dtype=float)
    )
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

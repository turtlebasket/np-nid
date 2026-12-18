"""Pure-Python CRF_ID / CRF_ID 2.0 solver for C. elegans neuron identification.

Implements the Conditional Random Field graphical model of Chaudhary et al.
(2021, eLife) and CRF_ID 2.0 (Lu Lab) with data-driven or Gaussian-derived
pairwise atlases (``CRFAtlas``):

- **Unary potentials**: colour Mahalanobis likelihood (NeuroPAL RGB, optional
  when ``colors=None``), canonical position prior, and hard landmark pinning
  (``known``).
- **Pairwise potentials**: Anterior-Posterior (PA), Left-Right (LR),
  Dorsal-Ventral (DV) ordering consistency, 3D relative directional cosine
  (``angle_vec``), and scale-normalized pairwise distance, localized by a
  smooth spatial kernel whose incident weights are normalized per neuron so
  hyperparameters stay invariant from sparse multi-cell subsets to whole-brain
  scans.
- **Inference**:
  - ``"mean_field"`` (default): exact complete-graph Sinkhorn-projected damped
    mean-field variational inference exploiting the low-rank bilinear structure
    of CRF_ID's pairwise potentials.
  - ``"lbp"``: damped log-space sum-product Loopy Belief Propagation on a
    symmetric k-NN graph over top-M candidate labels per neuron, with explicit
    pairwise mutual-exclusion potentials.
- **Decoding**: 1-to-1 Hungarian assignment on final log-beliefs plus ranked
  top-``NCANDIDATES`` candidates and probabilities returned as ``IdResult``.
"""

from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp

from ..orientation import WormOrientation, preorient_positions
from ..stat_atlas.autoid import COLOR_LAMBDA, mcr_solver, pca, pdist2_maha, rotmat
from ..types import ARTIFACT, NCANDIDATES, FloatArray, IdResult, IntArray
from .atlas import CRFAtlas, _rms_scale, build_crf_atlas

PIN_PENALTY = 1e4
MAX_MAHA = 25.0


@dataclass(frozen=True)
class CRFParams:
    """Hyperparameters for the CRF_ID 2.0 solver."""

    lambda_pa: float = 1.0
    lambda_lr: float = 1.0
    lambda_dv: float = 1.0
    lambda_angle: float = 2.0
    lambda_dist: float = 1.5
    lambda_pos: float | None = None  # None -> 0.5 for whole-brain, 0.0 for sparse multi-cell with colors
    lambda_col: float = 1.0
    pair_scale: float = 6.0
    dist_sigma: float = 0.30
    edge_length_scale: float = 0.65
    order_smoothness: float = 0.05
    inference: Literal["mean_field", "lbp"] = "mean_field"
    max_iter: int = 40
    damping: float = 0.5
    temperature: float = 1.0
    sinkhorn_iters: int = 12
    lbp_knn: int = 10
    lbp_top_m: int = 24
    lbp_exclusion: float = 12.0
    n_angles: int = 16
    top_orientations: int = 6
    allow_reflection: bool = True
    color_calibration: Literal["zscore", "affine", "none"] = "zscore"
    refine_rotation: bool = True


# %% Preprocessing & calibration
def _calibrate_colors_robust(col: FloatArray, atlas: CRFAtlas) -> FloatArray:
    """Robustly match observed colour channels to the atlas colour scale using
    median and IQR (or 10th-90th quantile spread) so bright reporter cells
    (e.g. an ASH opsin tag) cannot skew the normalization."""
    assert atlas.mu_col is not None
    c = min(col.shape[1], atlas.mu_col.shape[1])
    obs = col[:, :c].astype(np.float64, copy=True)
    ref = atlas.mu_col[:, :c]

    obs_med = np.median(obs, axis=0)
    ref_med = np.median(ref, axis=0)
    obs_span = np.percentile(obs, 90, axis=0) - np.percentile(obs, 10, axis=0)
    ref_span = np.percentile(ref, 90, axis=0) - np.percentile(ref, 10, axis=0)
    obs_span = np.where(obs_span > 1e-6, obs_span, np.maximum(obs.std(axis=0), 1e-6))
    ref_span = np.where(ref_span > 1e-6, ref_span, np.maximum(ref.std(axis=0), 1e-6))

    return (obs - obs_med) * (ref_span / obs_span) + ref_med


def _refine_colors_affine(
    col: FloatArray,
    atlas: CRFAtlas,
    assignment: IntArray,
    confidence: FloatArray,
    known_arr: IntArray,
) -> FloatArray:
    """Regularized affine colour refinement (MCR) using confident assignments,
    excluding pinned reporter landmarks whose fluorescence may be exogenous."""
    assert atlas.mu_col is not None and atlas.sigma_col is not None
    n = col.shape[0]
    k, c = atlas.mu_col.shape
    pinned_rows = set(known_arr[:, 0].tolist()) if known_arr.size else set()

    # Build sparse NxK hard assignment of confident, non-pinned neurons.
    thresh = max(0.3, float(np.median(confidence)))
    assign = np.full((n, k), np.nan, dtype=np.float64)
    used = 0
    for i in range(n):
        j = int(assignment[i])
        if j >= 0 and i not in pinned_rows and confidence[i] >= thresh:
            assign[:, j] = 0.0
            assign[i, j] = 1.0
            used += 1
    if used < c + 2:
        return col

    ones = np.ones((n, 1), dtype=np.float64)
    x_obs = np.hstack((col[:, :c], ones))
    # For each assigned atlas column, pick its observed row; unassigned stay NaN.
    y_target = atlas.mu_col
    x_matched = np.full((k, c + 1), np.nan, dtype=np.float64)
    for i in range(n):
        j = int(assignment[i])
        if j >= 0 and i not in pinned_rows and confidence[i] >= thresh:
            x_matched[j] = x_obs[i]

    beta = mcr_solver(y_target, x_matched, atlas.sigma_col, COLOR_LAMBDA)
    return x_obs @ beta


def _kabsch_refine(
    pos: FloatArray,
    atlas_pos: FloatArray,
    weights: FloatArray,
) -> tuple[FloatArray, FloatArray, float]:
    """Proper (det = +1) weighted Procrustes alignment: R, t, scale minimizing
    sum_i w_i || s * (pos_i @ R) + t - atlas_pos_i ||^2."""
    w = weights / np.maximum(weights.sum(), 1e-12)
    mu_src = (w[:, None] * pos).sum(axis=0)
    mu_dst = (w[:, None] * atlas_pos).sum(axis=0)
    src = pos - mu_src
    dst = atlas_pos - mu_dst

    cov = (src * w[:, None]).T @ dst
    u, _, vt = np.linalg.svd(cov)
    d = np.linalg.det(u @ vt)
    s_mat = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    rot = u @ s_mat @ vt

    src_rot = src @ rot
    num = float(np.sum(w[:, None] * src_rot * dst))
    den = float(np.sum(w[:, None] * src_rot * src_rot))
    scale = float(np.clip(num / max(den, 1e-12), 0.7, 1.4))
    trans = mu_dst - scale * (mu_src @ rot)
    return rot, trans, scale


# %% Potentials & pairwise geometry
@dataclass
class _PairwiseGraph:
    """Precomputed observed pairwise geometry for a candidate orientation."""

    w: FloatArray  # (N, N) symmetric localized weights, zero diagonal
    w_pa: FloatArray  # (N, N) w * tanh((x_j - x_i) / tau)
    w_lr: FloatArray  # (N, N) w * tanh((y_j - y_i) / tau)
    w_dv: FloatArray  # (N, N) w * tanh((z_j - z_i) / tau)
    w_ang: FloatArray  # (3, N, N) w * unit_vec_{i->j, d}
    w_dist: FloatArray  # (N, N) w * d_{ij}
    dist: FloatArray  # (N, N) normalized observed pairwise distance
    unit: FloatArray  # (N, N, 3) unit displacement vectors i -> j
    sign_pa: FloatArray  # (N, N)
    sign_lr: FloatArray  # (N, N)
    sign_dv: FloatArray  # (N, N)


@dataclass
class _AtlasPairwiseMats:
    """Atlas pairwise basis matrices for fast factored CRF message passing."""

    m_pa: FloatArray  # (K, K) 2*PA - 1
    m_lr: FloatArray  # (K, K) 2*LR - 1
    m_dv: FloatArray  # (K, K) 2*DV - 1
    m_ang: FloatArray  # (3, K, K) angle_vec transposed to (3, K, K)
    m_dist: FloatArray  # (K, K) dist_matrix
    m_dist2: FloatArray  # (K, K) dist_matrix ** 2


def _prepare_atlas_mats(atlas: CRFAtlas) -> _AtlasPairwiseMats:
    return _AtlasPairwiseMats(
        m_pa=2.0 * atlas.pa_matrix - 1.0,
        m_lr=2.0 * atlas.lr_matrix - 1.0,
        m_dv=2.0 * atlas.dv_matrix - 1.0,
        m_ang=np.ascontiguousarray(atlas.angle_vec.transpose(2, 0, 1)),
        m_dist=atlas.dist_matrix,
        m_dist2=atlas.dist_matrix**2,
    )


def _build_pairwise_graph(
    pos_canon: FloatArray, scale: float, params: CRFParams
) -> _PairwiseGraph:
    p = pos_canon / scale
    diff = p[None, :, :] - p[:, None, :]  # (N, N, 3): p_j - p_i
    dist = np.linalg.norm(diff, axis=2)

    unit = np.zeros_like(diff)
    nz = dist > 1e-9
    unit[nz] = diff[nz] / dist[nz, None]

    # Symmetric degree-normalized Gaussian spatial kernel.
    w_raw = np.exp(-0.5 * (dist / params.edge_length_scale) ** 2)
    np.fill_diagonal(w_raw, 0.0)
    deg = np.maximum(w_raw.sum(axis=1), 1e-12)
    # Symmetrized row normalization keeps average row sum ~1 while preserving W == W.T.
    w = 0.5 * (w_raw / deg[:, None] + w_raw / deg[None, :])
    np.fill_diagonal(w, 0.0)

    # Column order of CRFAtlas is anatomical (AP=0, DV=1, LR=2).
    tau = max(params.order_smoothness, 1e-4)
    sign_pa = np.tanh(diff[:, :, 0] / tau)
    sign_dv = np.tanh(diff[:, :, 1] / tau)
    sign_lr = np.tanh(diff[:, :, 2] / tau)
    np.fill_diagonal(sign_pa, 0.0)
    np.fill_diagonal(sign_lr, 0.0)
    np.fill_diagonal(sign_dv, 0.0)

    return _PairwiseGraph(
        w=w,
        w_pa=w * sign_pa,
        w_lr=w * sign_lr,
        w_dv=w * sign_dv,
        w_ang=np.ascontiguousarray(
            (w[:, :, None] * unit).transpose(2, 0, 1)
        ),
        w_dist=w * dist,
        dist=dist,
        unit=unit,
        sign_pa=sign_pa,
        sign_lr=sign_lr,
        sign_dv=sign_dv,
    )


def _unary_potentials(
    pos_canon: FloatArray,
    col_cal: FloatArray | None,
    atlas: CRFAtlas,
    known_arr: IntArray,
    params: CRFParams,
) -> tuple[FloatArray, FloatArray]:
    """Return ``(unary_constrained, unary_real)`` of shape ``(N, K)``.

    ``unary_real`` holds the true log-potentials (without artificial pin
    penalties) for unbiased energy comparison across hypotheses; ``unary_constrained``
    additionally pins ``known_arr`` landmarks.
    """
    n = pos_canon.shape[0]
    k = len(atlas.names)
    unary_real = np.zeros((n, k), dtype=np.float64)

    if params.lambda_pos and params.lambda_pos > 0:
        d_pos = np.minimum(
            pdist2_maha(pos_canon, atlas.mu_pos, atlas.sigma_pos), MAX_MAHA
        )
        unary_real -= params.lambda_pos * d_pos

    if (
        params.lambda_col > 0
        and col_cal is not None
        and atlas.mu_col is not None
        and atlas.sigma_col is not None
    ):
        c = atlas.mu_col.shape[1]
        d_col = np.minimum(
            pdist2_maha(col_cal[:, :c], atlas.mu_col, atlas.sigma_col), MAX_MAHA
        )
        unary_real -= params.lambda_col * d_col

    unary = unary_real.copy()
    if known_arr.size:
        for row_idx, atlas_idx in known_arr:
            unary[:, atlas_idx] = -PIN_PENALTY
            unary[row_idx, :] = -PIN_PENALTY
            unary[row_idx, atlas_idx] = 0.0

    return unary, unary_real


def _pairwise_messages(
    q: FloatArray,
    graph: _PairwiseGraph,
    amats: _AtlasPairwiseMats,
    params: CRFParams,
) -> FloatArray:
    """Exact complete-graph expected pairwise log-potentials ``(N, K)`` for
    beliefs ``q`` ``(N, K)``, using the bilinear factorization of CRF_ID."""
    n, k = q.shape
    msg = np.zeros((n, k), dtype=np.float64)

    if params.lambda_pa != 0:
        msg += params.lambda_pa * ((graph.w_pa @ q) @ amats.m_pa.T)
    if params.lambda_lr != 0:
        msg += params.lambda_lr * ((graph.w_lr @ q) @ amats.m_lr.T)
    if params.lambda_dv != 0:
        msg += params.lambda_dv * ((graph.w_dv @ q) @ amats.m_dv.T)
    if params.lambda_angle != 0:
        ang_acc = np.zeros((n, k), dtype=np.float64)
        for d in range(3):
            ang_acc += (graph.w_ang[d] @ q) @ amats.m_ang[d].T
        msg += params.lambda_angle * ang_acc
    if params.lambda_dist != 0:
        inv_s2 = 1.0 / (params.dist_sigma**2)
        dist_acc = inv_s2 * ((graph.w_dist @ q) @ amats.m_dist.T) - 0.5 * inv_s2 * (
            (graph.w @ q) @ amats.m_dist2.T
        )
        msg += params.lambda_dist * dist_acc

    return params.pair_scale * msg


def _exact_crf_energy(
    assignment: IntArray,
    unary_real: FloatArray,
    graph: _PairwiseGraph,
    amats: _AtlasPairwiseMats,
    params: CRFParams,
) -> float:
    """Exact negative CRF log-potential (energy, lower is better) of a
    deterministic assignment ``assignment`` (length N, -1 for unassigned)."""
    valid = np.nonzero(assignment >= 0)[0]
    if valid.size == 0:
        return float("inf")

    labels = assignment[valid]
    unary_score = float(np.sum(unary_real[valid, labels]))

    # Pairwise score over all ordered pairs (i != j), multiplied by 0.5 for undirected edges.
    ix_obs = np.ix_(valid, valid)
    ix_atl = np.ix_(labels, labels)

    pair_mat = np.zeros((valid.size, valid.size), dtype=np.float64)
    if params.lambda_pa != 0:
        pair_mat += params.lambda_pa * graph.sign_pa[ix_obs] * amats.m_pa[ix_atl]
    if params.lambda_lr != 0:
        pair_mat += params.lambda_lr * graph.sign_lr[ix_obs] * amats.m_lr[ix_atl]
    if params.lambda_dv != 0:
        pair_mat += params.lambda_dv * graph.sign_dv[ix_obs] * amats.m_dv[ix_atl]
    if params.lambda_angle != 0:
        cos_sim = np.zeros_like(pair_mat)
        for d in range(3):
            cos_sim += graph.unit[ix_obs][:, :, d] * amats.m_ang[d][ix_atl]
        pair_mat += params.lambda_angle * cos_sim
    if params.lambda_dist != 0:
        dd = graph.dist[ix_obs] - amats.m_dist[ix_atl]
        pair_mat -= params.lambda_dist * 0.5 * (dd / params.dist_sigma) ** 2

    pair_score = 0.5 * params.pair_scale * float(np.sum(graph.w[ix_obs] * pair_mat))
    return -(unary_score + pair_score)


# %% Inference solvers
def _project_beliefs(
    log_pot: FloatArray, known_arr: IntArray, n_iters: int
) -> tuple[FloatArray, FloatArray]:
    """Bregman / Sinkhorn projection enforcing soft 1-to-1 uniqueness:

    - When ``N <= K``: rows sum to 1, columns sum to <= 1.
    - When ``N > K``: columns sum to 1, rows sum to <= 1.

    Pinned rows in ``known_arr`` are held exact (probability 1 on pinned label).
    Returns ``(q, log_q)``.
    """
    n, k = log_pot.shape
    log_q = log_pot.copy()

    if n <= k:
        for _ in range(n_iters):
            log_q -= logsumexp(log_q, axis=1, keepdims=True)
            col_lse = logsumexp(log_q, axis=0, keepdims=True)
            log_q -= np.maximum(col_lse, 0.0)
        log_q -= logsumexp(log_q, axis=1, keepdims=True)
    else:
        for _ in range(n_iters):
            log_q -= logsumexp(log_q, axis=0, keepdims=True)
            row_lse = logsumexp(log_q, axis=1, keepdims=True)
            log_q -= np.maximum(row_lse, 0.0)
        row_lse = logsumexp(log_q, axis=1, keepdims=True)
        log_q -= np.maximum(row_lse, 0.0)

    q = np.exp(log_q)
    if known_arr.size:
        for row_idx, atlas_idx in known_arr:
            q[:, atlas_idx] = 0.0
            q[row_idx, :] = 0.0
            q[row_idx, atlas_idx] = 1.0
            log_q[:, atlas_idx] = -PIN_PENALTY
            log_q[row_idx, :] = -PIN_PENALTY
            log_q[row_idx, atlas_idx] = 0.0

    return q, log_q


def _infer_mean_field(
    unary: FloatArray,
    graph: _PairwiseGraph,
    amats: _AtlasPairwiseMats,
    known_arr: IntArray,
    params: CRFParams,
) -> tuple[FloatArray, FloatArray, int]:
    """Damped Sinkhorn-projected mean-field variational inference on the
    complete pairwise CRF graph."""
    inv_t = 1.0 / max(params.temperature, 1e-3)
    q, log_q = _project_beliefs(unary * inv_t, known_arr, params.sinkhorn_iters)
    prev_log_pot = unary * inv_t

    iters_run = 0
    for it in range(1, params.max_iter + 1):
        iters_run = it
        msg = _pairwise_messages(q, graph, amats, params)
        target_log_pot = (unary + msg) * inv_t
        log_pot = params.damping * prev_log_pot + (1.0 - params.damping) * target_log_pot
        q_new, log_q = _project_beliefs(log_pot, known_arr, params.sinkhorn_iters)

        delta = float(np.max(np.abs(q_new - q)))
        q = q_new
        prev_log_pot = log_pot
        if delta < 1e-4:
            break

    return q, log_q, iters_run


def _infer_lbp(
    unary: FloatArray,
    graph: _PairwiseGraph,
    amats: _AtlasPairwiseMats,
    known_arr: IntArray,
    params: CRFParams,
) -> tuple[FloatArray, FloatArray, int]:
    """Damped log-space sum-product Loopy Belief Propagation on a symmetric
    k-NN graph over top-M candidate atlas labels per neuron."""
    n, k = unary.shape
    m = min(params.lbp_top_m, k)
    inv_t = 1.0 / max(params.temperature, 1e-3)

    # Select top-M candidate states per node (always including pinned labels).
    order = np.argsort(-unary, axis=1)[:, :m]
    pinned_map = {int(r): int(c) for r, c in known_arr} if known_arr.size else {}
    for row_idx, atlas_idx in pinned_map.items():
        if atlas_idx not in order[row_idx]:
            order[row_idx, -1] = atlas_idx
    cand = order  # (N, M)

    # Build symmetric k-NN undirected edge list.
    knn = min(params.lbp_knn, n - 1)
    adj = np.zeros((n, n), dtype=bool)
    dist_masked = graph.dist.copy()
    np.fill_diagonal(dist_masked, np.inf)
    for i in range(n):
        nbrs = np.argpartition(dist_masked[i], knn)[:knn]
        adj[i, nbrs] = True
    adj = adj | adj.T
    np.fill_diagonal(adj, False)

    src_list, dst_list = np.nonzero(adj)
    n_edges = len(src_list)
    if n_edges == 0:
        q, log_q = _project_beliefs(unary * inv_t, known_arr, params.sinkhorn_iters)
        return q, log_q, 0

    # Map each directed edge (i -> j) to its reverse edge (j -> i).
    edge_lookup = {(int(s), int(d)): e for e, (s, d) in enumerate(zip(src_list, dst_list))}
    rev_idx = np.array(
        [edge_lookup[(int(d), int(s))] for s, d in zip(src_list, dst_list)],
        dtype=np.intp,
    )

    # Normalize edge weights over the k-NN neighborhood.
    w_knn = np.where(adj, graph.w, 0.0)
    deg = np.maximum(w_knn.sum(axis=1), 1e-12)
    w_knn = 0.5 * (w_knn / deg[:, None] + w_knn / deg[None, :])

    # Precompute edge log-potentials (E, M, M) for (cand[src], cand[dst]).
    c_src = cand[src_list]  # (E, M)
    c_dst = cand[dst_list]  # (E, M)
    e_w = w_knn[src_list, dst_list][:, None, None]  # (E, 1, 1)

    pair = np.zeros((n_edges, m, m), dtype=np.float64)
    if params.lambda_pa != 0:
        pair += (
            params.lambda_pa
            * graph.sign_pa[src_list, dst_list][:, None, None]
            * amats.m_pa[c_src[:, :, None], c_dst[:, None, :]]
        )
    if params.lambda_lr != 0:
        pair += (
            params.lambda_lr
            * graph.sign_lr[src_list, dst_list][:, None, None]
            * amats.m_lr[c_src[:, :, None], c_dst[:, None, :]]
        )
    if params.lambda_dv != 0:
        pair += (
            params.lambda_dv
            * graph.sign_dv[src_list, dst_list][:, None, None]
            * amats.m_dv[c_src[:, :, None], c_dst[:, None, :]]
        )
    if params.lambda_angle != 0:
        cos_sim = np.zeros_like(pair)
        for d in range(3):
            cos_sim += (
                graph.unit[src_list, dst_list, d][:, None, None]
                * amats.m_ang[d][c_src[:, :, None], c_dst[:, None, :]]
            )
        pair += params.lambda_angle * cos_sim
    if params.lambda_dist != 0:
        dd = (
            graph.dist[src_list, dst_list][:, None, None]
            - amats.m_dist[c_src[:, :, None], c_dst[:, None, :]]
        )
        pair -= params.lambda_dist * 0.5 * (dd / params.dist_sigma) ** 2

    edge_pot = (params.pair_scale * e_w * pair) * inv_t
    # Mutual exclusion: two different observed neurons cannot share a label.
    same_label = c_src[:, :, None] == c_dst[:, None, :]
    edge_pot = np.where(same_label, edge_pot - params.lbp_exclusion, edge_pot)

    node_pot = unary[np.arange(n)[:, None], cand] * inv_t  # (N, M)
    msgs = np.zeros((n_edges, m), dtype=np.float64)

    iters_run = 0
    for it in range(1, params.max_iter + 1):
        iters_run = it
        incoming = np.zeros((n, m), dtype=np.float64)
        np.add.at(incoming, dst_list, msgs)

        cavity = node_pot[src_list] + incoming[src_list] - msgs[rev_idx]  # (E, M)
        new_msgs = logsumexp(cavity[:, :, None] + edge_pot, axis=1)  # (E, M)
        new_msgs -= logsumexp(new_msgs, axis=1, keepdims=True)

        damped = params.damping * msgs + (1.0 - params.damping) * new_msgs
        delta = float(np.max(np.abs(damped - msgs)))
        msgs = damped
        if delta < 1e-4:
            break

    incoming = np.zeros((n, m), dtype=np.float64)
    np.add.at(incoming, dst_list, msgs)
    cand_log_bel = node_pot + incoming

    # Embed top-M log-beliefs back into full (N, K) matrix, using unary floor elsewhere.
    full_log = unary * inv_t - 50.0
    full_log[np.arange(n)[:, None], cand] = cand_log_bel
    q, log_q = _project_beliefs(full_log, known_arr, params.sinkhorn_iters)
    return q, log_q, iters_run


def _decode_assignment(
    log_q: FloatArray, q: FloatArray
) -> tuple[IntArray, IntArray, FloatArray]:
    """1-to-1 Hungarian assignment on ``log_q`` plus top-``NCANDIDATES`` ranked
    candidates and probabilities (matching ``AutoId.compute_assignments``)."""
    n, k = log_q.shape
    rows, cols = linear_sum_assignment(-log_q)
    assignment = np.full(n, -1, dtype=np.intp)
    assignment[rows] = cols

    n_cand = min(NCANDIDATES, k + 1)
    ranks = np.full((n, NCANDIDATES), -1, dtype=np.intp)
    probs = np.zeros((n, NCANDIDATES), dtype=np.float64)

    for i in range(n):
        p_unmatched = max(0.0, 1.0 - float(np.nansum(q[i])))
        prow = np.append(q[i], p_unmatched)
        order = np.argsort(-prow, kind="stable")
        order[order == k] = -1
        cand = [int(x) for x in order[:n_cand]]
        cand_p = [float(prow[k if x == -1 else x]) for x in cand]

        det_id = int(assignment[i])
        if det_id in cand:
            j = cand.index(det_id)
            cand.insert(0, cand.pop(j))
            cand_p.insert(0, cand_p.pop(j))
        else:
            cand = [det_id] + cand[: n_cand - 1]
            pi = float(prow[k] if det_id == -1 else prow[det_id])
            cand_p = [pi] + cand_p[: n_cand - 1]

        ranks[i, :n_cand] = cand
        probs[i, :n_cand] = cand_p

    return assignment, ranks, probs


# %% Orientation search & public API
def _candidate_orientations(
    pos: FloatArray,
    atlas: CRFAtlas,
    known_arr: IntArray,
    params: CRFParams,
) -> list[tuple[FloatArray, dict[str, Any]]]:  # pyright: ignore[reportExplicitAny]
    """Generate PCA-initialized candidate orientations around the AP axis.

    When ``known_arr`` landmarks are supplied:
    - If ``N > K`` (e.g. extra gut autofluorescence detections), principal axes
      and spatial scale are estimated from the ``K`` detections closest to the
      pinned landmarks so distant outliers cannot tilt or squash the head.
    - Each candidate orientation is translated so the pinned landmarks align
      with their atlas positions (anchoring the head even when extra posterior
      detections shift the raw point-cloud centroid).
    """
    n = pos.shape[0]
    k = len(atlas.names)
    if known_arr.size and n > k:
        anchor_pos = pos[known_arr[:, 0]].mean(axis=0, keepdims=True)
        d_anchor = np.linalg.norm(pos - anchor_pos, axis=1)
        fit_idx = np.argpartition(d_anchor, k)[:k]
        pos_fit = pos[fit_idx]
    else:
        pos_fit = pos

    coeff, mean = pca(pos_fit)
    if np.linalg.det(coeff) < 0:
        coeff[:, 2] = -coeff[:, 2]

    scale_obs = _rms_scale(pos_fit)
    base = ((pos - mean) @ coeff) * (atlas.scale / scale_obs)

    thetas = np.linspace(0.0, 2.0 * np.pi, params.n_angles, endpoint=False)
    chiralities = (+1, -1) if params.allow_reflection else (+1,)

    candidates: list[tuple[FloatArray, dict[str, Any]]] = []
    for chir in chiralities:
        for sgn in (+1, -1):
            p0 = base.copy()
            if sgn < 0:
                p0[:, 0] = -p0[:, 0]
                p0[:, 1] = -p0[:, 1]
            if chir < 0:
                p0[:, 2] = -p0[:, 2]
            for theta in thetas:
                p_rot = p0.copy()
                p_rot[:, 1:3] = p_rot[:, 1:3] @ rotmat(float(theta))
                if known_arr.size:
                    shift = atlas.mu_pos[known_arr[:, 1]].mean(axis=0) - p_rot[
                        known_arr[:, 0]
                    ].mean(axis=0)
                    p_rot = p_rot + shift
                candidates.append(
                    (
                        p_rot,
                        {"sgn_ap": sgn, "theta": float(theta), "chirality": chir},
                    )
                )
    return candidates


def _preoriented_candidates(
    pos: FloatArray,
    atlas: CRFAtlas,
    orientation: WormOrientation,
    known_arr: IntArray,
    params: CRFParams,
) -> list[tuple[FloatArray, dict[str, Any]]]:  # pyright: ignore[reportExplicitAny]
    """Generate constrained-start candidate orientations directly in anatomical
    ``(AP, DV, LR)`` space from ``WormOrientation``."""
    pre = preorient_positions(pos, atlas, orientation, scale_to_atlas=True)
    roll_deg = pre.roll_window_deg
    if roll_deg >= 179.9:
        thetas = np.linspace(0.0, 2.0 * np.pi, params.n_angles, endpoint=False)
    else:
        n_steps = max(5, round(2.0 * roll_deg / 10.0) + 1)
        thetas = np.linspace(-np.deg2rad(roll_deg), np.deg2rad(roll_deg), n_steps)

    ap_signs = (+1, -1) if pre.allow_flip_ap else (+1,)
    candidates: list[tuple[FloatArray, dict[str, Any]]] = []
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
                p_rot = p_s.copy()
                p_rot[:, 1:3] = p_rot[:, 1:3] @ rotmat(float(theta))
                if known_arr.size:
                    shift = atlas.mu_pos[known_arr[:, 1]].mean(axis=0) - p_rot[
                        known_arr[:, 0]
                    ].mean(axis=0)
                    p_rot = p_rot + shift
                candidates.append(
                    (
                        p_rot,
                        {
                            "preoriented": True,
                            "sgn_ap": sgn,
                            "theta": float(theta),
                            "theta_deg": float(np.rad2deg(theta)),
                            "chirality": int(h_val),
                            "roll_window_deg": roll_deg,
                        },
                    )
                )
    return candidates


def _solve_orientation(
    pos_canon: FloatArray,
    col_cal: FloatArray | None,
    atlas: CRFAtlas,
    amats: _AtlasPairwiseMats,
    known_arr: IntArray,
    params: CRFParams,
) -> tuple[FloatArray, FloatArray, IntArray, float, int]:
    """Run full CRF inference and exact energy scoring for one orientation."""
    graph = _build_pairwise_graph(pos_canon, atlas.scale, params)
    unary, unary_real = _unary_potentials(pos_canon, col_cal, atlas, known_arr, params)

    if params.inference == "lbp":
        q, log_q, iters = _infer_lbp(unary, graph, amats, known_arr, params)
    else:
        q, log_q, iters = _infer_mean_field(unary, graph, amats, known_arr, params)

    rows, cols = linear_sum_assignment(-log_q)
    assignment = np.full(pos_canon.shape[0], -1, dtype=np.intp)
    assignment[rows] = cols
    energy = _exact_crf_energy(assignment, unary_real, graph, amats, params)
    return q, log_q, assignment, energy, iters


def crf_id(
    atlas: dict[str, Any] | CRFAtlas,  # pyright: ignore[reportExplicitAny]
    positions: FloatArray,
    colors: FloatArray | None = None,
    known: dict[int, str] | None = None,
    params: CRFParams | None = None,
    orientation: WormOrientation | None = None,
) -> IdResult:
    """Identify neurons using CRF_ID 2.0 (pairwise relational + colour CRF).

    Args:
        atlas: a ``CRFAtlas`` or a StatAtlas/WormID dict (as returned by
            ``load_atlas`` or ``load_atlas_npz``). When given an ``.npz`` dict
            with ``aligned`` worms, data-driven pairwise statistics are built
            automatically.
        positions: ``(N, 3)`` neuron positions in physical units (e.g. microns).
        colors: optional ``(N, C)`` neuron colours (first 3 RGB channels used).
            Pass ``None`` for position-only CRF_ID.
        known: optional ``{neuron_index: atlas_name}`` of pinned landmarks.
        params: optional ``CRFParams`` overriding default weights / solver.
        orientation: optional ``WormOrientation`` locking A->P, D->V roll
            window, and microscope handedness ``h_scope``.

    Returns:
        ``IdResult`` with ``method="crf_id"``.
    """
    cfg = params or CRFParams()
    crf_atlas = build_crf_atlas(atlas)
    amats = _prepare_atlas_mats(crf_atlas)
    names = crf_atlas.names

    pos = np.asarray(positions, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"positions must have shape (N, 3), got {pos.shape}")
    if pos.shape[0] < 3:
        raise ValueError("CRF_ID needs at least 3 neurons")
    if np.isnan(pos).any():
        raise ValueError("positions must not contain NaN")

    # Resolve automatic unary position weight: helpful for dense whole-brain
    # scans where centroid/scale match the full atlas, but disabled for sparse
    # colour-labelled multi-cell subsets where subset centroid is shifted.
    if cfg.lambda_pos is None:
        is_sparse = pos.shape[0] < 0.5 * len(names)
        auto_lpos = 0.0 if (is_sparse and colors is not None and crf_atlas.mu_col is not None) else 0.5
        cfg = replace(cfg, lambda_pos=auto_lpos)

    col_cal: FloatArray | None = None
    if colors is not None and crf_atlas.mu_col is not None:
        col_raw = np.asarray(colors, dtype=np.float64)
        if np.isnan(col_raw).any():
            raise ValueError("colors must not contain NaN")
        if cfg.color_calibration == "none":
            col_cal = col_raw[:, : crf_atlas.mu_col.shape[1]].copy()
        else:
            col_cal = _calibrate_colors_robust(col_raw, crf_atlas)

    index = {n: i for i, n in enumerate(names)}
    pairs = [(i, index[n]) for i, n in (known or {}).items() if n in index]
    known_arr = np.array(pairs, dtype=np.intp).reshape(-1, 2)

    # Stage 1: coarse orientation screening via unary Hungarian + exact CRF energy.
    if orientation is not None:
        orientations = _preoriented_candidates(
            pos, crf_atlas, orientation, known_arr, cfg
        )
    else:
        orientations = _candidate_orientations(pos, crf_atlas, known_arr, cfg)
    screened: list[tuple[float, FloatArray, dict[str, Any]]] = []
    for p_rot, meta in orientations:
        graph = _build_pairwise_graph(p_rot, crf_atlas.scale, cfg)
        unary, unary_real = _unary_potentials(p_rot, col_cal, crf_atlas, known_arr, cfg)
        rows, cols = linear_sum_assignment(-unary)
        assign = np.full(pos.shape[0], -1, dtype=np.intp)
        assign[rows] = cols
        coarse_e = _exact_crf_energy(assign, unary_real, graph, amats, cfg)
        screened.append((coarse_e, p_rot, meta))

    screened.sort(key=lambda item: item[0])
    top_k = max(1, min(cfg.top_orientations, len(screened)))

    # Stage 2: full CRF inference on top candidate orientations.
    best: tuple[float, FloatArray, FloatArray, FloatArray, IntArray, int, dict[str, Any]] | None = None
    for _, p_rot, meta in screened[:top_k]:
        q, log_q, assign, energy, iters = _solve_orientation(
            p_rot, col_cal, crf_atlas, amats, known_arr, cfg
        )
        if best is None or energy < best[0]:
            best = (energy, p_rot, q, log_q, assign, iters, meta)

    assert best is not None
    best_energy, best_pos, best_q, best_log_q, best_assign, best_iters, best_meta = best
    best_col = col_cal

    # Stage 3: optional rigid Procrustes (+ regularized affine colour) refinement.
    if cfg.refine_rotation:
        valid = np.nonzero(best_assign >= 0)[0]
        if valid.size >= 4:
            conf = best_q[valid, best_assign[valid]]
            weights = np.where(conf >= 0.25, conf, 0.0)
            if known_arr.size:
                for row_idx, _ in known_arr:
                    pos_in_valid = np.nonzero(valid == row_idx)[0]
                    if pos_in_valid.size:
                        weights[pos_in_valid[0]] = 5.0
            if np.count_nonzero(weights > 0) >= 4:
                rot, trans, scale = _kabsch_refine(
                    best_pos[valid], crf_atlas.mu_pos[best_assign[valid]], weights
                )
                # Respect constrained roll/AP cone when pre-oriented.
                allow_refine = True
                if orientation is not None:
                    roll_lim = orientation.effective_roll_window_deg
                    if orientation.nose is not None and rot[0, 0] < 0.5:
                        allow_refine = False
                    if roll_lim < 179.9:
                        total_dv_cos = float(
                            np.cos(best_meta.get("theta", 0.0)) * rot[1, 1]
                            - np.sin(best_meta.get("theta", 0.0)) * rot[2, 1]
                        )
                        if total_dv_cos < np.cos(np.deg2rad(min(179.0, roll_lim + 15.0))):
                            allow_refine = False

                if allow_refine:
                    refined_pos = scale * (best_pos @ rot) + trans
                    refined_col = best_col
                    if (
                        cfg.color_calibration == "affine"
                        and best_col is not None
                        and crf_atlas.mu_col is not None
                    ):
                        row_conf = np.zeros(pos.shape[0], dtype=np.float64)
                        row_conf[valid] = conf
                        refined_col = _refine_colors_affine(
                            best_col, crf_atlas, best_assign, row_conf, known_arr
                        )

                    r_q, r_log_q, r_assign, r_energy, r_iters = _solve_orientation(
                        refined_pos, refined_col, crf_atlas, amats, known_arr, cfg
                    )
                    if r_energy < best_energy:
                        best_energy = r_energy
                        best_pos = refined_pos
                        best_col = refined_col
                        best_q = r_q
                        best_log_q = r_log_q
                        best_assign = r_assign
                        best_iters = r_iters
                        best_meta = {**best_meta, "refined": True}

    assignment, ranks, probs = _decode_assignment(best_log_q, best_q)
    aligned_pos = crf_atlas.to_atlas_coords(best_pos)
    aligned = (
        np.hstack((aligned_pos, best_col))
        if best_col is not None
        else aligned_pos
    )

    def _name(j: int) -> str:
        return ARTIFACT if j < 0 else names[j]

    return IdResult(
        ids=[_name(int(j)) for j in assignment],
        candidates=[[_name(int(j)) for j in row] for row in ranks],
        probs=probs,
        aligned=aligned,
        cost=best_energy,
        log_likelihood=best_log_q,
        method="crf_id",
        meta={
            **best_meta,
            "inference": cfg.inference,
            "iterations": best_iters,
            "atlas_source": crf_atlas.source,
        },
    )

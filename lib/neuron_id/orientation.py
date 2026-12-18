"""Anatomical coordinate frames and worm pre-orientation shared across solvers.

Defines the canonical right-handed *C. elegans* anatomical frame ``(AP, DV, LR)``:
- Column 0 (``AP``): Anterior -> Posterior (nose to tail)
- Column 1 (``DV``): Dorsal -> Ventral
- Column 2 (``LR``): Left -> Right, satisfying ``(AP) x (DV) = (LR)``

In standardized microscope coordinates ``(x, y, z)`` (microns), a fixed
microscope constant ``h_scope`` in ``{+1, -1}`` relates image axes to the worm:
``h_scope * ((A->P) x (D->V)) = (L->R)``.
"""

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .types import FloatArray

NoseDirection = Literal["left", "right", "up", "down"]
VncOrientation = Literal["up", "down", "other"]

# Default voxel-frame handedness h_scope in {+1, -1} for the innovation core
# spinning-disk microscope in standardized (x, y, z) micron coordinates.
# Preliminary deduction from 20260612-12-20-54 (AQR at -z with nose=left,
# vnc=down + CRF_ID cost); re-verify on more recordings.
DEFAULT_SCOPE_HANDEDNESS: Literal[1, -1] = -1

_ANTERIOR_LANDMARKS = (
    "I1L",
    "I1R",
    "IL1L",
    "IL1R",
    "IL2L",
    "IL2R",
    "IL2DL",
    "IL2DR",
    "IL2VL",
    "IL2VR",
    "OLQDL",
    "OLQDR",
    "OLQVL",
    "OLQVR",
)
_POSTERIOR_LANDMARKS = (
    "AVAL",
    "AVAR",
    "AIYL",
    "AIYR",
    "RIGL",
    "RIGR",
    "RIVL",
    "RIVR",
    "AVBL",
    "AVBR",
    "AS1",
    "AS2",
    "VD1",
    "VD2",
    "DD1",
)
_DV_PAIRS: tuple[tuple[str, str], ...] = (
    ("IL2DL", "IL2VL"),
    ("IL2DR", "IL2VR"),
    ("OLQDL", "OLQVL"),
    ("OLQDR", "OLQVR"),
    ("CEPDL", "CEPVL"),
    ("CEPDR", "CEPVR"),
    ("SMDDL", "SMDVL"),
    ("SMDDR", "SMDVR"),
    ("RMDDL", "RMDVL"),
    ("RMDDR", "RMDVR"),
    ("URYDL", "URYVL"),
    ("URYDR", "URYVR"),
    ("SIBDL", "SIBVL"),
    ("SIBDR", "SIBVR"),
    ("SIADL", "SIAVL"),
    ("SIADR", "SIAVR"),
    ("SAADL", "SAAVL"),
    ("SAADR", "SAAVR"),
)
_DORSAL_FALLBACK = ("RID", "ALA", "URXL", "URXR", "ASIL", "ASIR")
_VENTRAL_FALLBACK = ("AIYL", "AIYR", "RIGL", "RIGR", "AVAL", "AVAR")


@dataclass(frozen=True)
class WormOrientation:
    """Known or partial worm orientation used to constrain solver starts.

    Attributes:
        nose: image edge the worm's nose points toward (locks A->P).
        vnc: side of the worm where the ventral nerve cord lies (``"down"``
            or ``"up"`` locks D->V within ``roll_window_deg``; ``"other"`` or
            ``None`` widens the roll search to a full 360 degrees).
        scope_handedness: fixed chirality ``h_scope`` in ``{+1, -1}`` of the
            microscope's standardized ``(x, y, z)`` frame, satisfying
            ``h_scope * ((A->P) x (D->V)) = (L->R)``. Pass ``None`` to test
            both ``+1`` and ``-1`` while still locking A->P and D->V.
        roll_window_deg: half-width of the roll search around the D->V axis
            (in degrees) when ``vnc`` is ``"up"`` or ``"down"``.
    """

    nose: NoseDirection | None = None
    vnc: VncOrientation | None = None
    scope_handedness: Literal[1, -1] | None = DEFAULT_SCOPE_HANDEDNESS
    roll_window_deg: float = 45.0

    @property
    def effective_roll_window_deg(self) -> float:
        if self.vnc in ("up", "down"):
            return float(np.clip(self.roll_window_deg, 0.0, 180.0))
        return 180.0


@dataclass(frozen=True)
class AnatomicalBasis:
    """Orthonormal anatomical ``(AP, DV, LR)`` frame of an atlas.

    Column 0: A->P (nose to tail)
    Column 1: D->V (dorsal to ventral)
    Column 2: L->R (left to right)
    ``handedness`` is ``+1`` if ``det(axes) > 0`` (right-handed atlas) else
    ``-1`` (left-handed atlas, e.g. ``atlas_xo_rgb.mat``).
    """

    origin: FloatArray  # (3,) atlas centroid
    axes: FloatArray  # (3, 3) columns = [u_ap, u_dv, u_lr]
    handedness: Literal[1, -1]
    scale: float  # RMS radius of atlas positions
    ap_length: float  # anterior-posterior span of atlas positions

    def to_anatomical(self, atlas_pos: FloatArray) -> FloatArray:
        """Map positions from raw atlas coordinates into ``(AP, DV, LR)``."""
        return (atlas_pos - self.origin) @ self.axes

    def to_atlas(self, anat_pos: FloatArray) -> FloatArray:
        """Map ``(AP, DV, LR)`` coordinates back into raw atlas coordinates."""
        return anat_pos @ self.axes.T + self.origin


@dataclass
class PreorientedInput:
    """Observed positions mapped into anatomical ``(AP, DV, LR)`` space."""

    positions_anat: FloatArray  # (N, 3) in anatomical (AP, DV, LR) coordinates
    handedness_candidates: tuple[Literal[1, -1], ...]
    roll_window_deg: float
    allow_flip_ap: bool
    basis: AnatomicalBasis


def _extract_mu_and_names(
    atlas: Any,  # pyright: ignore[reportExplicitAny]
) -> tuple[FloatArray, list[str]]:
    if hasattr(atlas, "to_atlas_coords") and hasattr(atlas, "mu_pos"):
        return atlas.to_atlas_coords(atlas.mu_pos), list(atlas.names)
    mu = np.asarray(atlas["mu"], dtype=np.float64)[:, :3]
    names = [str(n) for n in atlas["names"]]  # pyright: ignore[reportAny]
    return mu, names


def atlas_anatomical_basis(
    atlas: Any,  # pyright: ignore[reportExplicitAny]
) -> AnatomicalBasis:
    """Derive a strictly orthonormal ``(AP, DV, LR)`` basis from labeled atlas
    neurons (columns: ``[u_ap, u_dv, u_lr]``)."""
    mu, names = _extract_mu_and_names(atlas)
    idx = {n: i for i, n in enumerate(names)}
    origin = mu.mean(axis=0)
    centred = mu - origin
    scale = max(float(np.sqrt(np.mean(np.sum(centred**2, axis=1)))), 1e-6)

    # 1. AP axis: primary variance axis oriented anterior -> posterior.
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    u_ap = vt[0].copy()
    ant = [mu[idx[n]] for n in _ANTERIOR_LANDMARKS if n in idx]
    post = [mu[idx[n]] for n in _POSTERIOR_LANDMARKS if n in idx]
    if ant and post:
        ap_ref = np.mean(post, axis=0) - np.mean(ant, axis=0)
        if float(u_ap @ ap_ref) < 0:
            u_ap = -u_ap
    u_ap /= np.linalg.norm(u_ap)

    # 2. L->R reference from all bilateral *L/*R pairs.
    lr_diffs = [
        mu[idx[n[:-1] + "R"]] - mu[idx[n]]
        for n in names
        if n.endswith("L") and (n[:-1] + "R") in idx
    ]
    lr_ref = np.mean(lr_diffs, axis=0) if lr_diffs else vt[1]

    # 3. D->V axis from AP-matched (dorsal, ventral) pairs.
    dv_diffs = [
        mu[idx[v]] - mu[idx[d]] for d, v in _DV_PAIRS if d in idx and v in idx
    ]
    if dv_diffs:
        dv_raw = np.mean(dv_diffs, axis=0)
    else:
        d_pts = [mu[idx[n]] for n in _DORSAL_FALLBACK if n in idx]
        v_pts = [mu[idx[n]] for n in _VENTRAL_FALLBACK if n in idx]
        dv_raw = (
            np.mean(v_pts, axis=0) - np.mean(d_pts, axis=0)
            if (d_pts and v_pts)
            else vt[2]
        )

    dv_perp = dv_raw - float(dv_raw @ u_ap) * u_ap
    lr_perp = lr_ref - float(lr_ref @ u_ap) * u_ap
    if np.linalg.norm(lr_perp) > 1e-6:
        u_lr_raw = lr_perp / np.linalg.norm(lr_perp)
        dv_orth = dv_perp - float(dv_perp @ u_lr_raw) * u_lr_raw
        if np.linalg.norm(dv_orth) > 1e-6:
            u_dv = dv_orth / np.linalg.norm(dv_orth)
            u_lr = u_lr_raw
        else:
            u_dv = dv_perp / max(float(np.linalg.norm(dv_perp)), 1e-9)
            u_lr = np.cross(u_ap, u_dv)
            if float(u_lr @ lr_ref) < 0:
                u_lr = -u_lr
    else:
        u_dv = dv_perp / max(float(np.linalg.norm(dv_perp)), 1e-9)
        u_lr = np.cross(u_ap, u_dv)

    axes = np.column_stack((u_ap, u_dv, u_lr))
    det = float(np.linalg.det(axes))
    handedness: Literal[1, -1] = 1 if det >= 0 else -1
    ap_proj = centred @ u_ap
    ap_length = float(ap_proj.max() - ap_proj.min())

    return AnatomicalBasis(
        origin=origin,
        axes=axes,
        handedness=handedness,
        scale=scale,
        ap_length=ap_length,
    )


def _obs_axis_vectors(
    orientation: WormOrientation,
) -> tuple[FloatArray | None, FloatArray | None]:
    ap_map: dict[str, tuple[float, float, float]] = {
        "left": (1.0, 0.0, 0.0),
        "right": (-1.0, 0.0, 0.0),
        "up": (0.0, 1.0, 0.0),
        "down": (0.0, -1.0, 0.0),
    }
    obs_ap = (
        np.array(ap_map[orientation.nose], dtype=np.float64)
        if orientation.nose is not None
        else None
    )

    obs_dv: FloatArray | None = None
    if orientation.vnc == "down":
        obs_dv = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    elif orientation.vnc == "up":
        obs_dv = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    if obs_ap is not None and obs_dv is not None and abs(float(obs_ap @ obs_dv)) > 0.9:
        obs_dv = None
    return obs_ap, obs_dv


def preorient_positions(
    positions_xyz: FloatArray,
    atlas: Any,  # pyright: ignore[reportExplicitAny]
    orientation: WormOrientation,
    scale_to_atlas: bool = True,
) -> PreorientedInput:
    """Map standardized ``(x, y, z)`` micron positions into the atlas's
    anatomical ``(AP, DV, LR)`` frame for a given ``WormOrientation``."""
    basis = atlas_anatomical_basis(atlas)
    pos = np.asarray(positions_xyz, dtype=np.float64)
    centred = pos - pos.mean(axis=0, keepdims=True)
    obs_scale = max(float(np.sqrt(np.mean(np.sum(centred**2, axis=1)))), 1e-6)
    scale_factor = (basis.scale / obs_scale) if scale_to_atlas else 1.0

    obs_ap, obs_dv = _obs_axis_vectors(orientation)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    pc1 = vt[0].copy()

    if obs_ap is not None:
        if abs(float(pc1 @ obs_ap)) >= 0.5:
            u_ap = pc1 if float(pc1 @ obs_ap) > 0 else -pc1
        else:
            u_ap = obs_ap.copy()
        allow_flip_ap = False
    else:
        u_ap = pc1
        allow_flip_ap = True
    u_ap /= np.linalg.norm(u_ap)

    if obs_dv is not None:
        dv_perp = obs_dv - float(obs_dv @ u_ap) * u_ap
        u_dv = dv_perp / max(float(np.linalg.norm(dv_perp)), 1e-9)
    else:
        trial = vt[1] - float(vt[1] @ u_ap) * u_ap
        if np.linalg.norm(trial) < 1e-6:
            trial = np.array([0.0, 1.0, 0.0])
            trial = trial - float(trial @ u_ap) * u_ap
        u_dv = trial / np.linalg.norm(trial)

    u_lr_pos = np.cross(u_ap, u_dv)
    u_lr_pos /= np.linalg.norm(u_lr_pos)

    if orientation.scope_handedness is None:
        h_cands: tuple[Literal[1, -1], ...] = (1, -1)
        r_obs = np.column_stack((u_ap, u_dv, u_lr_pos))
    else:
        h_val: Literal[1, -1] = 1 if orientation.scope_handedness >= 0 else -1
        h_cands = (h_val,)
        r_obs = np.column_stack((u_ap, u_dv, h_val * u_lr_pos))

    pos_anat = (centred @ r_obs) * scale_factor
    return PreorientedInput(
        positions_anat=pos_anat,
        handedness_candidates=h_cands,
        roll_window_deg=orientation.effective_roll_window_deg,
        allow_flip_ap=allow_flip_ap,
        basis=basis,
    )

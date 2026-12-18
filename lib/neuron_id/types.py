"""Shared types and constants for interchangeable neuron identification methods."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]

NCANDIDATES = 7
ARTIFACT = "Artifact"


@dataclass
class IdResult:
    """Common output returned by any neuron identification method.

    Attributes:
        ids: deterministic 1-to-1 ID per input neuron (``"Artifact"`` if
            unassigned).
        candidates: top ``NCANDIDATES`` ranked IDs per neuron, with the
            deterministic ID first.
        probs: probability paired with each candidate, shape ``(N, NCANDIDATES)``.
        aligned: neuron positions (and colours when used) in atlas coordinates,
            shape ``(N, 3)`` or ``(N, 3 + C)``.
        cost: scalar objective value of the returned fit (lower is better;
            used to compare orientation / landmark hypotheses within a method).
        log_likelihood: ``(N, K)`` per-neuron score / log-likelihood / log-belief
            against every atlas neuron.
        method: registered name of the identification method that produced this
            result (e.g. ``"stat_atlas"``, ``"crf_id"``).
        meta: optional method-specific diagnostics.
    """

    ids: list[str]
    candidates: list[list[str]]
    probs: FloatArray
    aligned: FloatArray
    cost: float
    log_likelihood: FloatArray = field(repr=False)
    method: str = ""
    meta: dict[str, Any] = field(default_factory=dict, repr=False)  # pyright: ignore[reportExplicitAny]

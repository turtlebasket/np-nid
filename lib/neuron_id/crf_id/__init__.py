"""CRF_ID / CRF_ID 2.0 neuron identification method."""

from ..registry import register_method
from .atlas import CRFAtlas, build_crf_atlas, is_crf_atlas_mat, load_crf_atlas_mat
from .solver import CRFParams, crf_id

register_method(
    "crf_id",
    crf_id,
    description="Conditional Random Field pairwise relational + color model (Chaudhary et al. 2021 / CRF_ID 2.0)",
)

__all__ = [
    "CRFAtlas",
    "CRFParams",
    "build_crf_atlas",
    "crf_id",
    "is_crf_atlas_mat",
    "load_crf_atlas_mat",
]

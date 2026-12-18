"""StatAtlas neuron identification method (Varol et al. 2020 / NeuroPAL_ID)."""

from ..registry import register_method
from .autoid import AutoIdResult, auto_id, auto_id_image, canonical_frame
from .simulator import load_atlas, load_atlas_npz

register_method(
    "stat_atlas",
    auto_id,
    description="Statistical Atlas EM/MCR affine alignment (Varol et al. 2020 / NeuroPAL_ID)",
)

__all__ = [
    "AutoIdResult",
    "auto_id",
    "auto_id_image",
    "canonical_frame",
    "load_atlas",
    "load_atlas_npz",
]

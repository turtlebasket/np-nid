"""np-nid: interchangeable C. elegans neuron identification.

Importing ``neuron_id`` registers the built-in identification methods
(``stat_atlas``, ``crf_id``) in the open registry. Additional methods can be
registered at runtime with ``register_method(name, fn, description=...)``.

High-level SDK (shared with the ``nid`` CLI)::

    import neuron_id as nid

    scan = nid.load_scan("path/to/scan", atlas="nwb_full", nose="right")
    result = nid.identify_scan(scan, method="stat_atlas")
    awa = nid.match_neurons(result, ["AWA"])
    nid.save_z_snapshots(result, ["AWA"], out_dir="outputs/")
"""

from . import crf_id, stat_atlas
from .atlas import (
    DEFAULT_ATLAS,
    Atlas,
    AtlasLocation,
    AtlasSpec,
    AtlasStatus,
    CRFAtlas,
    atlas_status,
    default_data_dir,
    describe_atlas,
    fetch_atlas,
    get_atlas_spec,
    list_atlases,
    load_any_atlas,
    load_atlas,
    load_atlas_npz,
    load_crf_atlas_mat,
    resolve_atlas_path,
)
from .composite_tiff import ZStack
from .histmatch import (
    body_mask,
    load_reference_histogram,
    load_reference_image,
    match_histogram,
    reference_histogram,
)
from .orientation import (
    DEFAULT_SCOPE_HANDEDNESS,
    AnatomicalBasis,
    PreorientedInput,
    WormOrientation,
    atlas_anatomical_basis,
    preorient_positions,
)
from .preprocess import (
    HeadDetections,
    ScanMetadata,
    calibrate_colors_to_atlas,
    detect_head_nuclei,
    load_scan_metadata,
)
from .registry import (
    get_method,
    get_method_description,
    identify,
    list_methods,
    register_method,
)
from .scan import (
    Pin,
    PinLike,
    Scan,
    ScanResult,
    format_csv,
    format_json,
    format_table,
    identify_scan,
    load_scan,
    match_neurons,
    resolve_pins,
    scan_from_stack,
    to_records,
)
from .types import ARTIFACT, NCANDIDATES, IdResult
from .viz import save_z_snapshots

__all__ = [
    "ARTIFACT",
    "DEFAULT_ATLAS",
    "DEFAULT_SCOPE_HANDEDNESS",
    "NCANDIDATES",
    "AnatomicalBasis",
    "Atlas",
    "AtlasLocation",
    "AtlasSpec",
    "AtlasStatus",
    "CRFAtlas",
    "HeadDetections",
    "IdResult",
    "Pin",
    "PinLike",
    "PreorientedInput",
    "Scan",
    "ScanMetadata",
    "ScanResult",
    "WormOrientation",
    "ZStack",
    "atlas_anatomical_basis",
    "atlas_status",
    "body_mask",
    "calibrate_colors_to_atlas",
    "crf_id",
    "default_data_dir",
    "describe_atlas",
    "detect_head_nuclei",
    "fetch_atlas",
    "format_csv",
    "format_json",
    "format_table",
    "get_atlas_spec",
    "get_method",
    "get_method_description",
    "identify",
    "identify_scan",
    "list_atlases",
    "list_methods",
    "load_any_atlas",
    "load_atlas",
    "load_atlas_npz",
    "load_crf_atlas_mat",
    "load_reference_histogram",
    "load_reference_image",
    "load_scan",
    "load_scan_metadata",
    "match_histogram",
    "match_neurons",
    "preorient_positions",
    "reference_histogram",
    "register_method",
    "resolve_atlas_path",
    "resolve_pins",
    "save_z_snapshots",
    "scan_from_stack",
    "stat_atlas",
    "to_records",
]

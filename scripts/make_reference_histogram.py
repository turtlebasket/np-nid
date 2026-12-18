"""Write the bundled histogram-matching reference from the NeuroPAL image it comes from.

    uv run scripts/make_reference_histogram.py /path/to/11_YAaLR.mat

``11_YAaLR.mat`` (88,095,930 bytes, SHA-256
046d186e6cafcbc1fe26635a066f90bfb9f60f5b70a625998abd50c2f5b70499) is the
reference eats-worm's ``examples/NP_example.py`` matches to; the npex Vizi plugin
(``org.focolab.npex``) ships it as ``reference/11_YAaLR.mat``. Only its
per-channel grey-level counts are kept here: over the worm (``worm``) and over
the whole volume (``whole``), columns R, G, B, W.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))

from neuron_id.histmatch import (
    BUNDLED_REFERENCE,
    WHOLE,
    WORM,
    load_reference_image,
    reference_histogram,
)

SHA256 = "046d186e6cafcbc1fe26635a066f90bfb9f60f5b70a625998abd50c2f5b70499"


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    source = Path(sys.argv[1])
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != SHA256:
        print(f"warning: {source.name} is not the expected reference (sha256 {digest})", file=sys.stderr)
    image = load_reference_image(source)
    hists = {key: reference_histogram(image, key).astype(np.uint32) for key in (WORM, WHOLE)}
    BUNDLED_REFERENCE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        BUNDLED_REFERENCE,
        worm=hists[WORM],
        whole=hists[WHOLE],
        source_sha256=np.array(digest),
    )
    for key, h in hists.items():
        print(f"{key}: {h.shape}, voxels per channel {h.sum(axis=0)}")
    print(f"wrote {BUNDLED_REFERENCE} ({BUNDLED_REFERENCE.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Third-Party Notices & Licenses

This repository incorporates code and pretrained atlas data from third-party
academic repositories alongside newly written code. Each upstream source's
licensing terms are listed below.

---

## 1. NeuroPAL_ID (`Yemini-Lab/NeuroPAL_ID`)

- **Upstream**: https://github.com/Yemini-Lab/NeuroPAL_ID (commit `e80d2f5`)
- **Authors**: Amin Nejatbakhsh, Erdem Varol, Eviatar Yemini, and the Yemini Lab
  (Varol et al., 2020, MICCAI; Yemini et al., 2021, *Cell*)
- **Files in this repository**:
  - `lib/neuron_id/stat_atlas/autoid.py` (Python port of `+Methods/AutoId.m`,
    with indexing fixes noted in the module docstring)
  - `data/atlas_xx_rgb.mat`
  - `data/atlas_xx_rgbw.mat`
  - `data/atlas_xo_rgb.mat`
  - `data/atlas_xo_rgbw.mat`
- **License**: **Creative Commons Attribution-NonCommercial-ShareAlike 4.0
  International (CC BY-NC-SA 4.0)**
  https://creativecommons.org/licenses/by-nc-sa/4.0/
  - **Attribution**: Give appropriate credit, link to the license, and indicate
    if changes were made.
  - **NonCommercial**: Not permitted for commercial purposes.
  - **ShareAlike**: Remixes, transformations, or derivative works must be
    distributed under the same CC BY-NC-SA 4.0 license.

---

## 2. StatAtlas (`amin-nejat/stat-atlas`)

- **Upstream**: https://github.com/amin-nejat/stat-atlas
- **Authors**: Amin Nejatbakhsh, Erdem Varol, et al. (Varol et al., 2020, MICCAI)
- **Files in this repository**:
  - `lib/neuron_id/stat_atlas/image.py`
  - `lib/neuron_id/stat_atlas/neuron.py`
  - `lib/neuron_id/stat_atlas/utils.py`
  - `lib/neuron_id/stat_atlas/visualizations.py`
  - `lib/neuron_id/stat_atlas/models.py` (with modifications from
    `focolab/NWBelegans` listed below)
  - `lib/neuron_id/stat_atlas/simulator.py` (`load_atlas` and `simulate_gmm`;
    `load_atlas_npz` was added in this repository)
- **License**: **No explicit `LICENSE` file upstream.** Copyright remains with
  the original authors; redistribution outside research/permitted contexts
  requires permission from the authors.

---

## 3. NWBelegans / WormID (`focolab/NWBelegans`)

- **Upstream**: https://github.com/focolab/NWBelegans and the accompanying
  UCSF Box data release (`atlases/`)
- **Authors**: Daniel Y. Sprague, Saul Kato / Foundations of Cognition Lab
  (UCSF), et al. (Sprague et al., 2025, *Cell Reports Methods*)
- **Files in this repository**:
  - `lib/neuron_id/stat_atlas/models.py` (multi-dataset alignment and training
    subset extensions: `train_indices`, `match_indices`, `sort_mu`)
  - `data/atlas_nwb_full_2024_03_11.npz` (converted from
    `atlases/2024_03_11_match_full_nosplit.pkl`)
  - `data/atlas_nwb_nponly_2024_03_11.npz` (converted from
    `atlases/2024_03_11_NPonly.pkl`)
- **License**: **No explicit `LICENSE` file upstream.** Copyright remains with
  the original authors (`focolab` / UCSF).

---

## 4. npex Vizi plugin / eats-worm histogram matching (`org.focolab.npex`, `focolab/image-processing`)

- **Upstream**: the lab's npex Vizi plugin, `org.focolab.npex` 0.1.0
  (`npex_vizi/matching.py`; FOCO Lab internal plugin catalog), which reproduces
  `improc/NPproc/process/histogram.py::match_histogram` from
  https://github.com/focolab/image-processing (commit `73a75d2b`), as called by
  eats-worm's `Extractor.process_im`.
- **Authors**: Foundations of Cognition Lab (UCSF); original histogram matching
  by Daniel Y. Sprague.
- **Files in this repository**:
  - `lib/neuron_id/histmatch.py` (port of `level_table`, `body_mask` and the
    worm-only / whole-volume matching; checked value for value against the
    plugin on a lab structural scan)
  - `lib/neuron_id/reference/neuropal_ref_hist_11_YAaLR.npz` (per-channel
    grey-level histograms of the plugin's reference image `11_YAaLR.mat`,
    SHA-256 `046d186e…b70499`, a NeuroPAL-software image from the NeuroPAL
    paper's data (Yemini et al., 2021, *Cell*); written by
    `scripts/make_reference_histogram.py`. The image itself is not included.)
- **License**: **No explicit license upstream.** The plugin describes the
  reference image as internal lab data; confirm with the lab and the image's
  authors before redistributing the derived histograms outside the lab.

---

## 5. Newly Written Code in This Repository

The following files were written from scratch for this repository (not copied
from upstream repositories):

- `lib/neuron_id/__init__.py`
- `lib/neuron_id/atlas.py`
- `lib/neuron_id/composite_tiff.py`
- `lib/neuron_id/registry.py`
- `lib/neuron_id/split_channels.py`
- `lib/neuron_id/types.py`
- `lib/neuron_id/stat_atlas/__init__.py`
- `lib/neuron_id/crf_id/__init__.py`, `atlas.py`, `solver.py` (clean-room
  Python implementation of Chaudhary et al., 2021 and CRF_ID 2.0)
- `scripts/find_awa.py`, `tests/`

No separate top-level `LICENSE` file has been selected for these newly written
files yet. Note that combining or distributing them together with
`lib/neuron_id/stat_atlas/autoid.py` or `data/atlas_*.mat` remains subject to
the **CC BY-NC-SA 4.0** terms on those files, and the upstream `stat-atlas` /
`NWBelegans` files carry no explicit open-source license.

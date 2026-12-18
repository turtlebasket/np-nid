# np-nid

Interchangeable *C. elegans* whole-brain NeuroPAL neuron identification (`neuron_id` SDK, `nid` CLI, and Vizi plugin) supporting multiple identification algorithms under a common interface.

## Vizi Plugin

`np-nid` ships as a [Vizi](https://vizi.science) plugin (ID `org.focolab.np_nid`) that reads the currently open NeuroPAL image and adds native 3D ellipsoid annotations for your neurons of interest.

From the repository root, install the `vizi` extra and link the checkout into Vizi's plugin directory:

```bash
uv sync --extra vizi
mkdir -p ~/.vizi/plugins
ln -s "$PWD" ~/.vizi/plugins/org.focolab.np_nid
```

(Alternatively, run `.venv/bin/python np_nid_plugin.py --install` to register the plugin directly.)

Open a multichannel NeuroPAL image in Vizi, then open **Tools → np-nid**:

* Enter **Neurons** of interest (e.g. `AWA, ASH`, or leave blank to annotate all identified head neurons).
* Pick the **Method** (`stat_atlas` or `crf_id`), **Atlas** (default `nwb_full`), optional **Nose** / **VNC** orientation (`auto` reads sidecar `*_metadata.json` when present), and verify the **R / G / B / W** channel mapping (auto-inferred from channel names or ImageJ LUTs when available).
* Click **Identify** to detect head nuclei, run identification in a background task, and add native annotations (`AWAL`, `AWAR`, …) to Vizi. Clicking a row in the results table focuses and selects that annotation; **Clear** removes `np-nid`'s annotations.

After changing panel/command declarations in [`lib/neuron_id/vizi_plugin/plugin.py`](lib/neuron_id/vizi_plugin/plugin.py), regenerate [`vizi-plugin.json`](vizi-plugin.json) with:

```bash
.venv/bin/python scripts/write_manifest.py
```

## CLI (`nid`)

The package installs a `nid` CLI entrypoint (`uv run nid ...`, or `nid ...` once installed), backed directly by the `neuron_id` Python SDK:

```bash
# List registered identification methods and catalogued atlases
uv run nid methods
uv run nid atlases
uv run nid atlases --fetch nwb_full   # pre-download into cache for offline use

# Identify all neurons in a composite TIFF or split-channel scan folder
uv run nid identify <scan>
uv run nid identify <scan> --method stat_atlas --method crf_id --atlas nwb_full

# Save full results to JSON/CSV and dump labeled RGB z-plane PNGs for specific neurons
uv run nid identify <scan> --method crf_id --snapshot-z AWA --out-dir outputs/ -o results.json
```

* By default, `nid identify` outputs **all** identified head neurons and uses the `nwb_full` atlas (`atlas_nwb_full_2024_03_11.npz`).
* Pass `--snapshot-z <NEURON>` (repeatable or comma-separated, e.g. `--snapshot-z AWA` for `AWAL`/`AWAR`, or `--snapshot-z AWAL`) to dump labeled RGB z-plane PNGs for the optical plane(s) containing those neurons.
* Pass `--hist-match` to histogram match the colour channels to a reference NeuroPAL image before colours are read, as the lab's npex Vizi filter (**Histogram match (npex)**) and eats-worm's NeuroPAL preprocessing do. Without a value it uses the bundled reference (`11_YAaLR`); `--hist-match REF` takes another NeuroPAL image `.mat` or a histogram file. `--hist-match-on worm` (default) counts grey levels over the worm only; `whole` counts every voxel, as eats-worm does. Nuclei are still detected on the raw image. In Python: `nid.load_scan(path, hist_match=True)` or `nid.match_histogram(stack)`.
* **Note:** `nid identify` and `load_scan` currently accept microscope image inputs (ImageJ composite `.tif`/`.tiff` hyperstacks or split-channel structural scan folders). Pre-detected point-cloud files (`.csv`/`.npz`) are not yet supported via the CLI—use `neuron_id.identify(...)` directly from Python.

## Python SDK

The Python SDK shares the same data types and top-level functions that power `nid`:

```python
import neuron_id as nid

# 1. Load & detect once (composite TIFF or split-channel scan folder)
scan = nid.load_scan("path/to/scan", atlas="nwb_full", nose="right")

# 2. Identify (pass a Scan or a path directly; optional voxel-coordinate pins)
res = nid.identify_scan(
    scan,
    method="stat_atlas",
    atlas="nwb_full",
    pins=[nid.Pin(959, 179, 14, "ASHR")],
)

# 3. Query neurons of interest, export records, or dump labeled z-plane PNGs
awa = nid.match_neurons(res, ["AWA"])          # matches AWAL, AWAR
records = nid.to_records(res, top_k=3)
nid.save_z_snapshots(res, ["AWA"], out_dir="outputs/")
```

For pre-detected point-cloud arrays (or custom registered algorithms), use the low-level registry API directly:

```python
from neuron_id import identify, list_methods, load_any_atlas

print(list_methods())  # ('stat_atlas', 'crf_id')
atlas = load_any_atlas("nwb_full")  # alias or path to .npz/.mat
result = identify("crf_id", atlas, positions, colors, known={0: "ASHL"})
```

### Atlas Catalog & Caching

Known atlases are tracked in the plaintext catalog [`lib/neuron_id/atlases.json`](lib/neuron_id/atlases.json) with filenames and SHA-256 digests:

* **During development**: local files in `data/` are resolved automatically (`[local]`) without network access.
* **For installed end users**: `resolve_atlas_path` / `load_any_atlas` checks the OS cache directory (`~/Library/Caches/neuron_id/atlases` on macOS, `~/.cache/neuron_id/atlases` on Linux, `%LOCALAPPDATA%/neuron_id/atlases` on Windows) and auto-downloads missing catalogued atlases with SHA-256 verification.
* **Environment overrides**:
  * `NID_DATA_DIR`: override the atlas cache directory.
  * `NID_ATLAS_BASE_URL`: base URL used to download catalogued atlases when not set in `atlases.json`.
  * `NID_OFFLINE=1`: disable automatic atlas downloads.

For the ASH-reporter AWA demo script (`scripts/find_awa.py`), pass one or more `--method` flags:

```bash
uv run scripts/find_awa.py --method stat_atlas <scan>
uv run scripts/find_awa.py --method crf_id <scan>
uv run scripts/find_awa.py --method stat_atlas --method crf_id <scan>
```

## Provenance, Attribution & Licenses

This repository combines newly written infrastructure and ports with adapted code and pretrained atlases from upstream *C. elegans* neuron-identification projects. See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md), the file-by-file breakdown below, and per-subpackage READMEs in `lib/neuron_id/stat_atlas/README.md` and `lib/neuron_id/crf_id/README.md`.

### Code

| Path | Origin / Upstream | Notes & License |
| --- | --- | --- |
| `lib/neuron_id/stat_atlas/autoid.py` | [Yemini-Lab/NeuroPAL_ID](https://github.com/Yemini-Lab/NeuroPAL_ID) (`+Methods/AutoId.m`, commit `e80d2f5`; Varol et al., 2020, MICCAI) | Pure-Python port of `AutoId.m` (StatAtlas ID algorithm). Derived work licensed under [**CC BY-NC-SA 4.0**](https://creativecommons.org/licenses/by-nc-sa/4.0/) (attribution required, non-commercial, share-alike). |
| `lib/neuron_id/stat_atlas/models.py` | [amin-nejat/stat-atlas](https://github.com/amin-nejat/stat-atlas) + [focolab/NWBelegans](https://github.com/focolab/NWBelegans) | Atlas training code by Amin Nejatbakhsh (`stat-atlas`) with `NWBelegans` fork modifications by Daniel Sprague (`train_indices`, `match_indices`, `sort_mu`). No explicit upstream `LICENSE` file in either repo (copyright retained by original authors). |
| `lib/neuron_id/stat_atlas/simulator.py` | [amin-nejat/stat-atlas](https://github.com/amin-nejat/stat-atlas) + [focolab/NWBelegans](https://github.com/focolab/NWBelegans) | `.mat` atlas loader and GMM simulator by Amin Nejatbakhsh (no explicit upstream `LICENSE` file); `load_atlas_npz` added here for `NWBelegans` (`NWB_atlas.ipynb`) converted atlases. |
| `lib/neuron_id/stat_atlas/{image,neuron,utils,visualizations}.py` | [amin-nejat/stat-atlas](https://github.com/amin-nejat/stat-atlas) (via [focolab/NWBelegans](https://github.com/focolab/NWBelegans)) | Data structures, MCR/rotation utilities, and 2D/3D atlas visualizations by Amin Nejatbakhsh, with minor bug/typing fixes. No explicit upstream `LICENSE` file (copyright retained by original authors). |
| `lib/neuron_id/crf_id/{atlas,solver}.py` | Original pure-Python implementation based on [shiveshc/CRF_Cell_ID](https://github.com/shiveshc/CRF_Cell_ID) & [lu-lab/CRF-Cell-ID-2.0](https://github.com/lu-lab/CRF-Cell-ID-2.0) | Clean-room implementation of CRF_ID / CRF_ID 2.0 pairwise relational + colour CRF (Chaudhary et al., 2021, *eLife*; Sprague et al., 2025, *Cell Reports Methods*) and data-driven / Gaussian / native `.mat` atlas loaders. |
| `lib/neuron_id/{types,registry,atlas,atlases.json,scan,viz,orientation,preprocess,composite_tiff,split_channels,cli}.py` | Newly written for this repo | Shared `IdResult` interface, open method registry, atlas catalog & cache/auto-download loader, unified scan-to-ID SDK, z-plane snapshots, worm orientation & preprocessing, composite TIFF & split-channel I/O, and the `nid` CLI. |
| `scripts/find_awa.py`, `tests/` | Newly written for this repo | Demo AWA locator CLI and test suite. |

### Data (`data/`)

| Path | Origin / Upstream | Notes & License |
| --- | --- | --- |
| `data/atlas_xx_rgb.mat`, `data/atlas_xx_rgbw.mat`, `data/atlas_xo_rgb.mat`, `data/atlas_xo_rgbw.mat` | [Yemini-Lab/NeuroPAL_ID](https://github.com/Yemini-Lab/NeuroPAL_ID) (also distributed via [amin-nejat/stat-atlas](https://github.com/amin-nejat/stat-atlas)) | Pretrained NeuroPAL statistical atlases (hermaphrodite `xx` and male `xo`, RGB and RGBW). [**CC BY-NC-SA 4.0**](https://creativecommons.org/licenses/by-nc-sa/4.0/) (NeuroPAL_ID). |
| `data/atlas_nwb_full_2024_03_11.npz`, `data/atlas_nwb_nponly_2024_03_11.npz` | [focolab/NWBelegans](https://github.com/focolab/NWBelegans) / WormID (`NWB_atlas.ipynb`; Sprague et al., 2025, *Cell Reports Methods*) | Converted from the UCSF Box pickles (`2024_03_11_match_full_nosplit.pkl` and `2024_03_11_NPonly.pkl`); each `.npz` embeds `source` and `description` provenance arrays. No explicit `LICENSE` file in `focolab/NWBelegans`. |

## References

- Sprague, D. Y., Rusch, K., Dunn, R. L., Kato, S., et al. (2025). *Unifying community whole-brain imaging datasets enables robust neuron identification and reveals determinants of neuron position in C. elegans*. Cell Reports Methods, 5(1), 100964. https://www.cell.com/cell-reports-methods/fulltext/S2667-2375(24)00354-0
- Varol, E., Nejatbakhsh, A., Sun, R., Mena, G., Yemini, E., Hobert, O., & Paninski, L. (2020). *Statistical atlas of C. elegans neurons*. MICCAI 2020, 119–129.
- Yemini, E., Lin, A., Nejatbakhsh, A., Varol, E., Sun, R., Mena, G. E., Samuel, A. D. T., Paninski, L., Venkatachalam, V., & Hobert, O. (2021). *NeuroPAL: A multicolor atlas for whole-brain neuronal identification in C. elegans*. Cell, 184(1), 272–288.
- Chaudhary, S., Lee, S. A., Li, Y., Patel, D. S., & Lu, H. (2021). *Graphical-model framework for automated annotation of cell identities in dense cellular images*. eLife, 10, e60321.

# StatAtlas Subpackage (`neuron_id.stat_atlas`)

This subpackage collects the StatAtlas atlas-training/simulation code and the
NeuroPAL_ID `AutoId` algorithm port. Because files here come from multiple
upstream repositories with different licenses, provenance is tracked per file:

| File | Upstream Source | Authors / Notes | License |
| --- | --- | --- | --- |
| `autoid.py` | [Yemini-Lab/NeuroPAL_ID](https://github.com/Yemini-Lab/NeuroPAL_ID) (`+Methods/AutoId.m`, commit `e80d2f5`) | Python port of MATLAB `AutoId.m` by Amin Nejatbakhsh, Erdem Varol, and the Yemini Lab. | [**CC BY-NC-SA 4.0**](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| `models.py` | [amin-nejat/stat-atlas](https://github.com/amin-nejat/stat-atlas) & [focolab/NWBelegans](https://github.com/focolab/NWBelegans) | Atlas training code by Amin Nejatbakhsh with `NWBelegans` modifications by Daniel Sprague (`train_indices`, `match_indices`, `sort_mu`) and minor typing fixes here. | No explicit upstream `LICENSE` file (copyright retained by original authors) |
| `simulator.py` | [amin-nejat/stat-atlas](https://github.com/amin-nejat/stat-atlas) & [focolab/NWBelegans](https://github.com/focolab/NWBelegans) | `load_atlas` and `simulate_gmm` by Amin Nejatbakhsh (rigid-rotation fix applied here); `load_atlas_npz` added here to load `NWBelegans` (`NWB_atlas.ipynb`) `.npz` atlases. | No explicit upstream `LICENSE` file (`stat-atlas` portions; copyright retained by original authors) |
| `image.py`, `neuron.py`, `utils.py`, `visualizations.py` | [amin-nejat/stat-atlas](https://github.com/amin-nejat/stat-atlas) (via [focolab/NWBelegans](https://github.com/focolab/NWBelegans)) | Core `Image`/`Neuron` classes, MCR/rotation utilities, and 2D/3D plotting by Amin Nejatbakhsh, with minor bug/typing fixes here. | No explicit upstream `LICENSE` file (copyright retained by original authors) |
| `__init__.py` | Newly written for this repo | Exports and method registration (`"stat_atlas"`). | See repository root |

See [`THIRD_PARTY_LICENSES.md`](../../../THIRD_PARTY_LICENSES.md) for full upstream licensing details.

## Citations

```bibtex
@inproceedings{varol2020statistical,
  title={Statistical atlas of C. elegans neurons},
  author={Varol, Erdem and Nejatbakhsh, Amin and Sun, Ruoxi and Mena, Gonzalo and Yemini, Eviatar and Hobert, Oliver and Paninski, Liam},
  booktitle={Medical Image Computing and Computer Assisted Intervention--MICCAI 2020: 23rd International Conference, Lima, Peru, October 4--8, 2020, Proceedings, Part V 23},
  pages={119--129},
  year={2020},
  organization={Springer}
}

@article{yemini2021neuropal,
  title={NeuroPAL: a multicolor atlas for whole-brain neuronal identification in C. elegans},
  author={Yemini, Eviatar and Lin, Albert and Nejatbakhsh, Amin and Varol, Erdem and Sun, Ruoxi and Mena, Gonzalo E and Samuel, Aravinthan DT and Paninski, Liam and Venkatachalam, Vivek and Hobert, Oliver},
  journal={Cell},
  volume={184},
  number={1},
  pages={272--288},
  year={2021},
  publisher={Elsevier}
}

@article{sprague2025unifying,
  title={Unifying community whole-brain imaging datasets enables robust neuron identification and reveals determinants of neuron position in C. elegans},
  author={Sprague, Daniel Y and Rusch, K and Dunn, R L and Kato, Saul and others},
  journal={Cell Reports Methods},
  volume={5},
  number={1},
  pages={100964},
  year={2025},
  publisher={Elsevier}
}
```

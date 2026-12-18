# CRF_ID Subpackage (`neuron_id.crf_id`)

Original pure-Python implementation of the Conditional Random Field cell
identification framework (**CRF_ID** / **CRF_ID 2.0**) for *C. elegans*
whole-brain and multi-cell neuron annotation.

## Provenance

All files in this subpackage (`atlas.py`, `solver.py`, `__init__.py`) were
written from scratch in Python for `np-nid`, implementing the
mathematical formulation published in Chaudhary et al. (2021) and the Lu Lab's
MATLAB CRF_ID 2.0 toolkit, and consuming the WormID / NeuroPAL atlas formats
benchmarked in Sprague et al. (2025).

## References

- Chaudhary, S., Lee, S. A., Li, Y., Patel, D. S., & Lu, H. (2021).
  *Graphical-model framework for automated annotation of cell identities in
  dense cellular images*. eLife, 10, e60321.
  https://github.com/shiveshc/CRF_Cell_ID
- Lu Lab, *CRF-Cell-ID-2.0* (data-driven atlases and generalized multi-cell
  identification): https://github.com/lu-lab/CRF-Cell-ID-2.0
- Sprague, D. Y., Rusch, K., Dunn, R. L., Kato, S., et al. (2025).
  *Unifying community whole-brain imaging datasets enables robust neuron
  identification and reveals determinants of neuron position in C. elegans*.
  Cell Reports Methods, 5(1), 100964.

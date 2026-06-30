# Changelog

## 2026-07-01
- Removed pre-normalization angle-transfer artifacts from `results/transfer/`
  (early `p=1`/`p=2` runs and the donors=3 smoke test). They were confounded by
  **un-normalized cost-Hamiltonian scaling**: optimal QAOA γ couples to the
  coupling magnitude, so without normalizing each instance to a common scale,
  fixed donor angles cannot transfer and the efficiency numbers were misleading.
  The retained runs (`183900` p=1, `205612` p=2, `223635` p=3) use
  normalized instances; see `src/transfer.py::_normalize`.

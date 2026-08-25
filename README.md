# ETGOPS — Enhanced Topological Generative Oversampling

Reference implementation of the core ETGOPS method: topology-aware
oversampling for fragmented, imbalanced, high-dimensional data via
persistent homology, bridge-vertex repair, and persistence-tuned
Dirichlet sampling.

## What's in this repo

- `etgops.py` — the method itself: Vietoris-Rips connectivity, bridge-vertex
  identification, LID estimation, LID-weighted barycentric repair, and
  persistence-tuned Dirichlet synthetic sample generation.
- `ETGOPS_figures.py` — reproduces the paper's sensitivity-analysis and
  ablation-study figures from `results/*.csv`.
- `results/` — result tables backing the figures above.
- `requirements.txt`

## Usage

```bash
pip install -r requirements.txt
python etgops.py          # runs a minimal demo on synthetic data
```

```python
from etgops import ETGOPS, ETGOPSConfig

etgops = ETGOPS(ETGOPSConfig(epsilon=0.5))
X_resampled, y_resampled = etgops.fit_resample(X, y)
```

## Scope note

This repository contains the method implementation and figure-generation
utilities. It does not include the private benchmark datasets, the full
experimental sweep across all 13 datasets, or the statistical-comparison
harness used to produce the manuscript's headline numbers — those remain
with the corresponding author and are available on reasonable request per
the manuscript's Data/Code Availability statement.

## Citation

If you use this code, please cite:

> Ahmad, T., Yang, J. "Topology-Aware Oversampling for Fragmented
> Imbalanced High-Dimensional Data."

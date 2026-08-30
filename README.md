# C-DIBmix

A Python implementation of **DIBmix** (Deterministic Information Bottleneck
clustering for mixed-type data) and **C-DIBmix**, a constrained extension that
adds pairwise must-link / cannot-link side information to it.

DIBmix clusters data containing continuous, nominal and ordinal variables
together by applying the deterministic information bottleneck to a
kernel-based relevance distribution `p(y|x)`, and it automatically balances
the contribution of each variable type through its bandwidth calibration.
C-DIBmix extends this with two ways of injecting pairwise constraints:

- **Variant A** — adds soft must-link and cannot-link penalties to the
  assignment score.
- **Variant B** — enforces must-link constraints exactly by merging linked
  observations into weighted "chunklets" before clustering, while retaining a
  soft cannot-link penalty.

Both variants re-derive DIBmix's adaptive trade-off parameter (`beta`) search
under the penalised score, so that clusters remain guaranteed non-empty in the
presence of constraints as well as without them.

## Installation

Requires Python 3.9+, `numpy`, `pandas` and `scipy`.

```bash
pip install numpy pandas scipy
```

Then just copy `dibmix.py` and `cdibmix.py` into your project — there is no
packaging/build step.

## Quick start

```python
import pandas as pd
from dibmix import DIBmix
from cdibmix import CDIBmixA, CDIBmixB, sample_ml_cl_constraints

# df: a DataFrame with continuous, nominal and/or ordinal columns.
# Ordinal columns need either an explicit level order (ordinal_orders) or an
# already-ordered pandas Categorical dtype.
cont_cols = ["age", "income"]
nominal_cols = ["region"]

# Unconstrained baseline
result = DIBmix(df, ncl=3, cont_cols=cont_cols, nominal_cols=nominal_cols, nstart=50, seed=0)
print(result.cluster)          # 1-indexed cluster labels
print(result.mutual_info)      # I(Y;T) retained by the partition

# Sample some must-link/cannot-link constraints from a ground-truth label
# (or supply your own (k, 2) arrays of 0-based observation-index pairs)
import numpy as np
rng = np.random.default_rng(0)
ml_pairs, cl_pairs = sample_ml_cl_constraints(ground_truth_labels, n_ml=20, n_cl=20, rng=rng)

# Variant A: soft penalties for both constraint types
result_a = CDIBmixA(df, ncl=3, ml_pairs=ml_pairs, cl_pairs=cl_pairs,
                     cont_cols=cont_cols, nominal_cols=nominal_cols,
                     lambda_ml=1.0, lambda_cl_0=0.5, lambda_cl_rho=1.5, lambda_cl_max=20.0,
                     nstart=50, seed=0)

# Variant B: exact must-link via chunklet merging, soft cannot-link
result_b = CDIBmixB(df, ncl=3, ml_pairs=ml_pairs, cl_pairs=cl_pairs,
                     cont_cols=cont_cols, nominal_cols=nominal_cols,
                     lambda_cl_0=0.5, lambda_cl_rho=1.5, lambda_cl_max=20.0,
                     nstart=50, seed=0)

print(result_b.ml_violations)  # always 0 for Variant B, by construction
```

## Repository layout

```
dibmix.py    Unconstrained DIBmix: kernel construction, bandwidth
             auto-selection, the DIB fixed-point iteration, and the
             multi-start driver.
cdibmix.py   C-DIBmix: constraint sampling, chunklet construction, the
             penalised assignment step, the constraint-aware adaptive-beta
             search, and Variant A / Variant B.
```

`cdibmix.py` imports directly from `dibmix.py` and reuses its bandwidth
selection, kernel construction, KL-divergence machinery, cluster-conditional
update and information-theoretic metrics unchanged — only the assignment
step, the beta search, and the constraint/chunklet bookkeeping are new.

## API overview

**`DIBmix(df, ncl, cont_cols=(), nominal_cols=(), ordinal_cols=(), ordinal_orders=None, s=-1, lam=-1, nstart=100, seed=None, ...)`**
Unconstrained clustering. `s`/`lam` (continuous/categorical kernel
bandwidths) may be `-1` for automatic selection, a single float, or a
per-column dict. Returns a `DIBmixResult` with `.cluster`, `.mutual_info`,
`.beta`, and the selected bandwidths.

**`CDIBmixA(df, ncl, ml_pairs, cl_pairs, ..., lambda_ml, lambda_cl_0, lambda_cl_rho, lambda_cl_max, ...)`**
Soft-penalty variant. `lambda_cl` is annealed geometrically across
iterations from `lambda_cl_0` up to `lambda_cl_max` at rate `lambda_cl_rho`
(`lambda_cl_rho=1.0` gives a constant weight).

**`CDIBmixB(df, ncl, ml_pairs, cl_pairs, ..., lambda_cl_0, lambda_cl_rho, lambda_cl_max, ...)`**
Exact must-link variant. Same cannot-link annealing schedule as Variant A;
no `lambda_ml` parameter, since must-link is enforced exactly rather than
penalised.

Both return a `CDIBmixResult` with `.cluster`, `.ml_violations`,
`.cl_violations`, `.mutual_info`, `.beta`, and the constraint counts used.

**`sample_ml_cl_constraints(labels, n_ml, n_cl, rng)`**
Draws must-link pairs from same-label observations and cannot-link pairs
from different-label observations, for benchmarking against a withheld
ground-truth label.

## Background

This code was developed as part of an MSc thesis (Imperial College London,
MLDS) proposing C-DIBmix as a constrained extension of DIBmix. DIBmix itself
is due to Costa, Papatsouma & Markos (2026),
[doi:10.1016/j.patcog.2026.113580](https://doi.org/10.1016/j.patcog.2026.113580),
originally implemented in the R package
[IBclust](https://cran.r-project.org/package=IBclust); this repository is an
independent, from-scratch Python port extended with the constrained variants,
not a wrapper around the R package.

## License

GPL-3.0-or-later (see `LICENSE`), matching the license of DIBmix's original R
implementation, [IBclust](https://cran.r-project.org/package=IBclust), since
this code is a faithful algorithmic port of it.

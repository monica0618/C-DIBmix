"""
Deterministic Information Bottleneck clustering for mixed-type data (DIBmix).

A from-scratch Python implementation of DIBmix, ported from the R package
IBclust (Costa, Papatsouma & Markos; https://doi.org/10.1016/j.patcog.2026.113580).
Only DIBmix is implemented here (not IBmix/GIBmix/AIBmix/sIBmix, and not the
Nystrom approximation).

Column bandwidth semantics (kernels), matching IBclust:
  Continuous : Gaussian or Epanechnikov kernel, bandwidth `s`.
  Nominal    : Aitchison & Aitken or Li & Racine kernel, bandwidth `lambda`.
  Ordinal    : Li & Racine or Wang & van Ryzin kernel, bandwidth `lambda`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import brentq


# ---------------------------------------------------------------------------
# Kernel primitives
# ---------------------------------------------------------------------------

def _continuous_kernel(diff: np.ndarray, s: float, kind: str) -> np.ndarray:
    if kind == "gaussian":
        return (1.0 / np.sqrt(2.0 * np.pi)) * np.exp(-(diff ** 2) / (2.0 * s ** 2))
    if kind == "epanechnikov":
        u2 = (diff ** 2) / (s ** 2)
        coeff = 3.0 / (4.0 * np.sqrt(5.0))
        return np.where(u2 < 5.0, coeff * (1.0 - (diff ** 2) / (5.0 * s ** 2)), 0.0)
    raise ValueError(f"Unknown contkernel '{kind}'")


def _nominal_kernel(equal: np.ndarray, lam: float, n_levels: int, kind: str) -> np.ndarray:
    if kind == "aitchisonaitken":
        other = lam / (n_levels - 1) if n_levels > 1 else 0.0
        return np.where(equal, 1.0 - lam, other)
    if kind == "liracine":
        return np.where(equal, 1.0, lam)
    raise ValueError(f"Unknown nomkernel '{kind}'")


def _ordinal_kernel(absdiff: np.ndarray, lam: float, kind: str) -> np.ndarray:
    if kind == "liracine":
        return lam ** absdiff
    if kind == "wangvanryzin":
        return np.where(absdiff == 0, 1.0 - lam, ((1.0 - lam) / 2.0) * (lam ** absdiff))
    raise ValueError(f"Unknown ordkernel '{kind}'")


def build_kernel_matrix(cont_arrays: dict, nominal_arrays: dict, ordinal_arrays: dict,
                         n_levels: dict, bw: dict,
                         contkernel: str, nomkernel: str, ordkernel: str) -> np.ndarray:
    """Product kernel weight matrix K[i, j] between all pairs of observations."""
    any_array = next(iter({**cont_arrays, **nominal_arrays, **ordinal_arrays}.values()))
    n = len(any_array)
    K = np.ones((n, n))
    for col, x in cont_arrays.items():
        diff = x[:, None] - x[None, :]
        K *= _continuous_kernel(diff, bw[col], contkernel)
    for col, codes in nominal_arrays.items():
        equal = codes[:, None] == codes[None, :]
        K *= _nominal_kernel(equal, bw[col], n_levels[col], nomkernel)
    for col, codes in ordinal_arrays.items():
        absdiff = np.abs(codes[:, None] - codes[None, :])
        K *= _ordinal_kernel(absdiff, bw[col], ordkernel)
    return K


# ---------------------------------------------------------------------------
# p(y|x) construction and entropy
# ---------------------------------------------------------------------------

def entropy_vec(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    mask = p > 0
    if not np.any(mask):
        return 0.0
    return float(-np.sum(p[mask] * np.log2(p[mask])))


def entropy_cols(P: np.ndarray) -> np.ndarray:
    """Column-wise entropy of a matrix (each column treated as a distribution)."""
    P = np.asarray(P, dtype=float)
    mask = P > 0
    logP = np.zeros_like(P)
    logP[mask] = np.log2(P[mask])
    return -np.sum(np.where(mask, P * logP, 0.0), axis=0)


def compute_py_x_hy(cont_arrays: dict, nominal_arrays: dict, ordinal_arrays: dict,
                     n_levels: dict, bw: dict,
                     contkernel: str, nomkernel: str, ordkernel: str):
    """Build p(y|x) (columns sum to 1) and H(Y) from the product kernel."""
    K = build_kernel_matrix(cont_arrays, nominal_arrays, ordinal_arrays, n_levels, bw,
                             contkernel, nomkernel, ordkernel)
    row_sums = K.sum(axis=1)
    keep = row_sums > 0
    K = K[keep, :]
    col_sums = K.sum(axis=0)
    py_x = K / col_sums[None, :]
    p_y_marginal = py_x.mean(axis=1)
    hy = entropy_vec(p_y_marginal)
    return py_x, hy


def _nearest_neighbour_ratios(py_x: np.ndarray) -> np.ndarray:
    sorted_desc = -np.sort(-py_x, axis=0)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return sorted_desc[0, :] / sorted_desc[1, :]


def _furthest_neighbour_ratios(py_x: np.ndarray) -> np.ndarray:
    col_max = py_x.max(axis=0)
    masked = np.where(py_x > 0, py_x, np.inf)
    col_min_pos = masked.min(axis=0)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return col_max / col_min_pos


# ---------------------------------------------------------------------------
# Bandwidth auto-selection
# ---------------------------------------------------------------------------

def find_s_nn(cont_arrays: dict, contkernel: str, nomkernel: str, ordkernel: str,
              s_min: float = 0.1, s_max: float = 100.0) -> float:
    """Bandwidth for continuous-only data via nearest-neighbour density ratio."""
    ratio_thresh = 1.1 if contkernel == "gaussian" else 1.04

    def compute_avg(s_val):
        py_x, _ = compute_py_x_hy(cont_arrays, {}, {}, {}, {c: s_val for c in cont_arrays},
                                   contkernel, nomkernel, ordkernel)
        ratios = _nearest_neighbour_ratios(py_x)
        if not np.all(np.isfinite(ratios)):
            return np.inf
        return float(np.mean(ratios))

    try:
        root = brentq(lambda sv: compute_avg(sv) - ratio_thresh, s_min, s_max, xtol=0.05)
        return np.floor(root * 10) / 10
    except ValueError:
        return s_max if compute_avg(s_max) >= ratio_thresh else s_min


def find_s_fn(cont_arrays: dict, n_cat_cols: int, contkernel: str, nomkernel: str, ordkernel: str,
              cat_rel_imp: float, s_min: float = 0.1, s_max: float = 100.0) -> float:
    """Bandwidth for continuous variables when categorical variables are prioritised
    (cat_first branch), via furthest-neighbour density ratio."""
    thresh = cat_rel_imp ** n_cat_cols

    def compute_avg(s_val):
        py_x, _ = compute_py_x_hy(cont_arrays, {}, {}, {}, {c: s_val for c in cont_arrays},
                                   contkernel, nomkernel, ordkernel)
        ratios = _furthest_neighbour_ratios(py_x)
        avg = float(np.mean(ratios))
        return avg if np.isfinite(avg) else np.inf

    try:
        root = brentq(lambda sv: compute_avg(sv) - thresh, s_min, s_max, xtol=0.05)
        s_candidate = np.ceil(root * 10) / 10
        while s_candidate > s_min and compute_avg(s_candidate - 0.1) < thresh:
            s_candidate -= 0.1
        return s_candidate
    except ValueError:
        return s_min if compute_avg(s_min) < thresh else s_max


def compute_lambda_cat(nominal_arrays: dict, ordinal_arrays: dict, n_levels: dict,
                        nomkernel: str, ordkernel: str) -> dict:
    """Lambda for categorical-only data (fixed cat_rel_imp = 2)."""
    cat_rel_imp = 2.0
    lam = {}
    for c in nominal_arrays:
        l = n_levels[c]
        lam[c] = (l - 1) / (l + cat_rel_imp - 1) if nomkernel == "aitchisonaitken" else 1.0 / cat_rel_imp
    for c in ordinal_arrays:
        l = n_levels[c]
        if ordkernel == "liracine":
            lam[c] = (1.0 / cat_rel_imp) ** (1.0 / (l - 1))
        else:
            cat_rel_imp_wvr = 2.0 * cat_rel_imp
            lam[c] = (1.0 / (cat_rel_imp_wvr / 2.0)) ** (1.0 / (l - 1))
    return lam


def _lambda_from_cat_rel_imp(nominal_arrays, ordinal_arrays, n_levels, nomkernel, ordkernel,
                              cat_rel_imp, cat_ratio):
    lam = {}
    for c in nominal_arrays:
        l = n_levels[c]
        lam[c] = (l - 1) / (l + cat_rel_imp - 1) if nomkernel == "aitchisonaitken" else 1.0 / cat_rel_imp
    for c in ordinal_arrays:
        l = n_levels[c]
        if ordkernel == "liracine":
            lam[c] = (1.0 / cat_rel_imp) ** (1.0 / (l - 1))
        else:
            cat_rel_imp_wvr = 2.0 * (2.0 - cat_ratio)
            lam[c] = (1.0 / (cat_rel_imp_wvr / 2.0)) ** (1.0 / (l - 1))
    return lam


def compute_s_lambda(cont_arrays: dict, nominal_arrays: dict, ordinal_arrays: dict,
                      n_levels: dict, s, lam, contkernel: str, nomkernel: str, ordkernel: str,
                      cat_first: bool, rng: np.random.Generator,
                      n_bw_reps: int = 100, s_min: float = 0.1, s_max: float = 100.0):
    """Mixed continuous + categorical bandwidth selection."""
    cont_cols = list(cont_arrays.keys())
    cat_cols = list(nominal_arrays.keys()) + list(ordinal_arrays.keys())
    cat_ratio = len(cat_cols) / (len(cont_cols) + len(cat_cols))

    s_result = dict(s) if isinstance(s, dict) else None
    lam_result = dict(lam) if isinstance(lam, dict) else None
    auto_s = not isinstance(s, dict) and s == -1
    auto_lam = not isinstance(lam, dict) and lam == -1

    n = len(next(iter(cont_arrays.values())))
    n_bw_sample = min(n, 1000)

    if not cat_first:
        if auto_s:
            s_val = find_s_nn(cont_arrays, contkernel, nomkernel, ordkernel, s_min=s_min, s_max=s_max)
            s_result = {c: s_val for c in cont_cols}
        if auto_lam:
            s_for_stat = s_result if s_result is not None else {c: float(s) for c in cont_cols}
            reps = []
            for _ in range(n_bw_reps):
                idx = rng.choice(n, size=n_bw_sample, replace=False)
                sub = {c: v[idx] for c, v in cont_arrays.items()}
                py_x, _ = compute_py_x_hy(sub, {}, {}, {}, s_for_stat, contkernel, nomkernel, ordkernel)
                reps.append(float(np.mean(_furthest_neighbour_ratios(py_x))))
            reps = np.array(reps)
            finite = reps[np.isfinite(reps)]
            avg_max_min_py_x = float(np.median(finite)) if finite.size else np.inf

            cat_rel_imp = min(2.0, avg_max_min_py_x ** (1.0 / len(cont_cols)))
            if cat_rel_imp == 2.0 and cat_ratio > 0.5:
                cat_rel_imp = 2.0 - cat_ratio
                cat_first = True
            lam_result = _lambda_from_cat_rel_imp(nominal_arrays, ordinal_arrays, n_levels,
                                                   nomkernel, ordkernel, cat_rel_imp, cat_ratio)

    if cat_first:
        cat_rel_imp = 2.0 - cat_ratio
        lam_result = _lambda_from_cat_rel_imp(nominal_arrays, ordinal_arrays, n_levels,
                                               nomkernel, ordkernel, cat_rel_imp, cat_ratio)
        s_val = find_s_fn(cont_arrays, len(cat_cols), contkernel, nomkernel, ordkernel,
                           cat_rel_imp, s_min=s_min, s_max=s_max)
        s_result = {c: s_val for c in cont_cols}

    return s_result, lam_result


def select_bandwidths(cont_arrays: dict, nominal_arrays: dict, ordinal_arrays: dict, n_levels: dict,
                       s, lam, contkernel: str, nomkernel: str, ordkernel: str,
                       cat_first: bool, rng: np.random.Generator):
    """Dispatch bandwidth selection: all-continuous, all-categorical, or mixed."""
    has_cont = len(cont_arrays) > 0
    has_cat = len(nominal_arrays) + len(ordinal_arrays) > 0

    if has_cont and not has_cat:
        if isinstance(s, dict):
            return dict(s), {}
        s_val = find_s_nn(cont_arrays, contkernel, nomkernel, ordkernel) if s == -1 else float(s)
        return {c: s_val for c in cont_arrays}, {}

    if has_cat and not has_cont:
        if isinstance(lam, dict):
            return {}, dict(lam)
        if lam == -1:
            return {}, compute_lambda_cat(nominal_arrays, ordinal_arrays, n_levels, nomkernel, ordkernel)
        return {}, {c: float(lam) for c in list(nominal_arrays) + list(ordinal_arrays)}

    if has_cont and has_cat:
        return compute_s_lambda(cont_arrays, nominal_arrays, ordinal_arrays, n_levels, s, lam,
                                 contkernel, nomkernel, ordkernel, cat_first, rng)

    raise ValueError("No columns supplied (need at least one of cont_cols/nominal_cols/ordinal_cols).")


# ---------------------------------------------------------------------------
# Preprocessing: scaling + categorical encoding
# ---------------------------------------------------------------------------

def prepare_columns(df: pd.DataFrame, cont_cols, nominal_cols, ordinal_cols,
                     ordinal_orders: Optional[dict] = None, scale: bool = True):
    """Build the (values, n_levels) representation used throughout this module.

    ordinal_orders: optional {column: [levels in increasing order]}. If a
    column in ordinal_cols is omitted, it must already be an ordered
    pandas Categorical dtype in `df`.
    """
    cont_arrays = {}
    for c in cont_cols:
        x = df[c].astype(float).to_numpy()
        if scale:
            x = (x - x.mean()) / x.std(ddof=1)
        cont_arrays[c] = x

    nominal_arrays = {}
    n_levels = {}
    for c in nominal_cols:
        cat = pd.Categorical(df[c])
        nominal_arrays[c] = cat.codes.astype(float)
        n_levels[c] = len(cat.categories)

    ordinal_arrays = {}
    for c in ordinal_cols:
        if ordinal_orders is not None and c in ordinal_orders:
            cat = pd.Categorical(df[c], categories=ordinal_orders[c], ordered=True)
            codes, categories = cat.codes, cat.categories
        else:
            s = df[c]
            if not (isinstance(s.dtype, pd.CategoricalDtype) and s.dtype.ordered):
                raise ValueError(
                    f"Ordinal column '{c}' needs an explicit level order via "
                    f"ordinal_orders, or must already be an ordered pandas Categorical."
                )
            codes, categories = s.cat.codes, s.cat.categories
        if (np.asarray(codes) < 0).any():
            raise ValueError(f"Column '{c}' has values outside its declared ordinal categories.")
        ordinal_arrays[c] = np.asarray(codes).astype(float)
        n_levels[c] = len(categories)

    return cont_arrays, nominal_arrays, ordinal_arrays, n_levels


# ---------------------------------------------------------------------------
# Core DIB fixed-point steps
# ---------------------------------------------------------------------------

def qt_step(qt_x: np.ndarray, ptol: float = 0.0, px: Optional[np.ndarray] = None):
    """Cluster mass update. `px` defaults to uniform 1/n; C-DIBmix's exact
    must-link variant passes chunklet weights here instead."""
    n = qt_x.shape[1]
    if px is None:
        px = np.full(n, 1.0 / n)
    qt = qt_x @ px
    dropped = qt <= ptol
    if np.any(dropped):
        qt = qt[~dropped]
        qt_x = qt_x[~dropped, :]
        T = len(qt)
        if T > 1:
            qt_x = qt_x / qt_x.sum(axis=0, keepdims=True)
        qt = qt_x @ px
    return qt, qt_x, qt_x.shape[0]


def qy_t_step(py_x: np.ndarray, qt_x: np.ndarray, qt: np.ndarray, px: np.ndarray) -> np.ndarray:
    """Cluster-conditional relevance distribution update, q(y|t)."""
    safe_qt = np.where(qt == 0, 1e-10, qt)
    qt_px = np.outer(1.0 / safe_qt, px)
    scaled = qt_x * qt_px
    return py_x @ scaled.T


def _vlog(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.full_like(x, -np.inf)
    mask = x > 0
    out[mask] = np.log(x[mask])
    return out


def kl_matrix(py_x: np.ndarray, qy_t: np.ndarray) -> np.ndarray:
    """KL(p(y|x) || q(y|t)) for every (x, t) pair, in nats."""
    n_y, n_x = py_x.shape
    T = qy_t.shape[1]
    logP = np.zeros_like(py_x)
    pos_p = py_x > 0
    logP[pos_p] = np.log(py_x[pos_p])
    KL = np.zeros((n_x, T))
    for t in range(T):
        q = qy_t[:, t]
        valid_q = q > 0
        logq = np.zeros_like(q)
        logq[valid_q] = np.log(q[valid_q])
        mask = pos_p & valid_q[:, None]
        contrib = np.where(mask, py_x * (logP - logq[:, None]), 0.0)
        KL[:, t] = contrib.sum(axis=0)
    return KL


def qt_x_step(n_rows: int, T: int, beta: float, py_x: np.ndarray, qy_t: np.ndarray, qt: np.ndarray):
    """Hard assignment step with empty-cluster rescue."""
    log_qt = _vlog(qt)
    KL = kl_matrix(py_x, qy_t)
    L = log_qt[None, :] - beta * KL

    qt_x = np.zeros((T, n_rows))
    t_max = np.argmax(L, axis=1)
    qt_x[t_max, np.arange(n_rows)] = 1.0

    cluster_sizes = qt_x.sum(axis=1)
    empty_clusters = np.where(cluster_sizes == 0)[0]
    rescue_occurred = False
    if empty_clusters.size > 0:
        rescue_occurred = True
        for empty_c in empty_clusters:
            current_assignments = np.argmax(qt_x, axis=0)
            available = np.where(cluster_sizes[current_assignments] > 1)[0]
            if available.size == 0:
                available = np.arange(n_rows)
            best_obs = available[np.argmax(L[available, empty_c])]
            old_cluster = current_assignments[best_obs]
            qt_x[old_cluster, best_obs] = 0.0
            qt_x[empty_c, best_obs] = 1.0
            cluster_sizes[old_cluster] -= 1
            cluster_sizes[empty_c] += 1
    return qt_x, rescue_occurred


def qt_x_step_beta(n_rows: int, T: int, py_x: np.ndarray, qy_t: np.ndarray,
                    qt: np.ndarray, qt_x: np.ndarray):
    """Adaptive-beta search: finds the smallest beta that keeps every cluster
    non-empty, then re-assigns at that beta."""
    min_t = int(np.argmin(qt))
    current_assignments = np.argmax(qt_x, axis=0)
    x_min_t = np.where(current_assignments == min_t)[0]

    if T == 1:
        return np.ones_like(qt_x), 1.0, False

    KL = kl_matrix(py_x, qy_t)
    log_qt = _vlog(qt)

    if x_min_t.size == 0:
        beta = 1.0
    else:
        beta_min = np.empty(x_min_t.size)
        for i, x in enumerate(x_min_t):
            numerator = log_qt[min_t] - log_qt
            denominator = KL[x, min_t] - KL[x, :]
            denominator = np.where(denominator == 0, 1e-10, denominator)
            beta_min[i] = np.max(numerator / denominator)
        beta = max(float(np.max(beta_min)) + 1e-3, 1.0)

    qt_x_new, rescue = qt_x_step(n_rows, T, beta, py_x, qy_t, qt)
    return qt_x_new, beta, rescue


def calc_metrics(qt: np.ndarray, qy_t: np.ndarray, hy: float, px: np.ndarray, qt_x: np.ndarray):
    """H(T), H(T|X), I(Y;T), I(X;T) for the current partition."""
    ht = entropy_vec(qt)
    hy_t = float(qt @ entropy_cols(qy_t))
    iyt = hy - hy_t
    ht_x = float(px @ entropy_cols(qt_x))
    ixt = ht - ht_x
    return ht, ht_x, iyt, ixt


# ---------------------------------------------------------------------------
# Multi-start driver
# ---------------------------------------------------------------------------

def dibmix_iterate(n: int, ncl: int, randinit, py_x: np.ndarray, hy: float, px: np.ndarray,
                    maxiter: int, runs: int, rng: np.random.Generator, verbose: bool = False):
    if ncl == 1:
        return dict(Cluster=np.ones(n, dtype=int), Entropy=0.0, CondEntropy=0.0,
                    MutualInfo=0.0, InfoXT=0.0, beta=[1.0], iters=0, converged=False)

    best = dict(Cluster=np.full(n, np.nan), Entropy=np.inf, CondEntropy=np.inf,
                MutualInfo=np.inf, InfoXT=np.inf, beta=None, iters=None, converged=None)
    best_loss = -np.inf
    best_rescue_used = True
    threshold = 1e-5

    for run in range(runs):
        rescue_used_this_run = False

        if randinit is None:
            base = np.tile(np.arange(1, ncl + 1), int(np.ceil(n / ncl)))
            rand_init = rng.choice(base, size=n, replace=False)
        else:
            rand_init = np.asarray(randinit)

        qt_x_init = np.zeros((ncl, n))
        for j in range(1, ncl + 1):
            qt_x_init[j - 1, rand_init == j] = 1.0

        qt, qt_x, T = qt_step(qt_x_init, ptol=0.0)
        qy_t = qy_t_step(py_x, qt_x, qt, px)
        qt_x, beta, rescue = qt_x_step_beta(n, T, py_x, qy_t, qt, qt_x)
        rescue_used_this_run |= rescue
        beta_vec = [beta]
        _, _, Lval, _ = calc_metrics(qt, qy_t, hy, px, qt_x)

        iterations = 0
        change = np.inf
        while change > threshold and iterations < maxiter:
            iterations += 1
            old_qt_x = qt_x
            qt, qt_x, T = qt_step(qt_x, ptol=0.0)
            qy_t = qy_t_step(py_x, qt_x, qt, px)
            qt_x, beta, rescue = qt_x_step_beta(n, T, py_x, qy_t, qt, qt_x)
            rescue_used_this_run |= rescue
            beta_vec.append(beta)

            if qt_x.shape[0] != ncl:
                Lval = -np.inf
                change = 0.0
                continue
            change = float(np.abs(qt_x - old_qt_x).sum())
            _, _, Lval, _ = calc_metrics(qt, qy_t, hy, px, qt_x)

        converged_run = change <= threshold

        should_update = False
        if not rescue_used_this_run and best_rescue_used:
            should_update = True
        elif rescue_used_this_run == best_rescue_used:
            should_update = Lval > best_loss

        if should_update:
            best_loss = Lval
            ht, ht_x, iyt, ixt = calc_metrics(qt, qy_t, hy, px, qt_x)
            best.update(
                Cluster=np.argmax(qt_x, axis=0) + 1,
                Entropy=ht, CondEntropy=ht_x, MutualInfo=iyt, InfoXT=ixt,
                beta=beta_vec, iters=iterations, converged=converged_run,
            )
            best_rescue_used = rescue_used_this_run

        if verbose:
            print(f"Run {run + 1}/{runs} complete.")

    return best


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------

@dataclass
class DIBmixResult:
    cluster: np.ndarray
    entropy: float
    cond_entropy: float
    mutual_info: float
    info_xt: float
    beta: list
    s: dict
    lam: dict
    ncl: int
    n: int
    iters: int
    converged: bool
    cont_cols: list = field(default_factory=list)
    nominal_cols: list = field(default_factory=list)
    ordinal_cols: list = field(default_factory=list)
    py_x: Optional[np.ndarray] = None


def DIBmix(df: pd.DataFrame, ncl: int,
           cont_cols=(), nominal_cols=(), ordinal_cols=(),
           ordinal_orders: Optional[dict] = None,
           s=-1, lam=-1, scale: bool = True,
           maxiter: int = 100, nstart: int = 100,
           contkernel: str = "gaussian", nomkernel: str = "aitchisonaitken",
           ordkernel: str = "liracine", cat_first: bool = False,
           randinit=None, seed: Optional[int] = None, verbose: bool = False,
           keep_py_x: bool = False) -> DIBmixResult:
    """Deterministic Information Bottleneck clustering for mixed-type data.

    Parameters mirror IBclust::DIBmix. `s`/`lam` may each be -1 (automatic
    selection), a single float (applied to every column of that type), or a
    dict {column: value} for per-column bandwidths.
    """
    if not (isinstance(ncl, (int, np.integer)) and ncl >= 2):
        raise ValueError("'ncl' must be an integer >= 2.")
    if not (isinstance(maxiter, (int, np.integer)) and maxiter > 0):
        raise ValueError("'maxiter' must be a positive integer.")
    if not (isinstance(nstart, (int, np.integer)) and nstart > 0):
        raise ValueError("'nstart' must be a positive integer.")
    if randinit is not None and len(randinit) != len(df):
        raise ValueError("'randinit' must have length equal to the number of rows in df.")

    rng = np.random.default_rng(seed)

    cont_arrays, nominal_arrays, ordinal_arrays, n_levels = prepare_columns(
        df, cont_cols, nominal_cols, ordinal_cols, ordinal_orders, scale
    )
    s_result, lam_result = select_bandwidths(
        cont_arrays, nominal_arrays, ordinal_arrays, n_levels, s, lam,
        contkernel, nomkernel, ordkernel, cat_first, rng
    )
    bw = {**s_result, **lam_result}
    py_x, hy = compute_py_x_hy(cont_arrays, nominal_arrays, ordinal_arrays, n_levels, bw,
                                contkernel, nomkernel, ordkernel)

    n = len(df)
    px = np.full(n, 1.0 / n)
    best = dibmix_iterate(n, ncl, randinit, py_x, hy, px, maxiter, nstart, rng, verbose)

    if best["MutualInfo"] == np.inf:
        import warnings
        warnings.warn("Initial cluster assignment remained unchanged; try other "
                       "hyperparameter values for DIBmix to converge.")

    return DIBmixResult(
        cluster=best["Cluster"], entropy=best["Entropy"], cond_entropy=best["CondEntropy"],
        mutual_info=best["MutualInfo"], info_xt=best["InfoXT"], beta=best["beta"],
        s=s_result, lam=lam_result, ncl=ncl, n=n,
        iters=best["iters"] if best["converged"] else maxiter, converged=bool(best["converged"]),
        cont_cols=list(cont_cols), nominal_cols=list(nominal_cols), ordinal_cols=list(ordinal_cols),
        py_x=py_x if keep_py_x else None,
    )

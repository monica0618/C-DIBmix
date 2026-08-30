"""
C-DIBmix: must-link (ML) / cannot-link (CL) constrained extension of DIBmix.

Implements two variants:
  Variant A -- soft penalties for both must-link and cannot-link violations,
               added directly to DIBmix's assignment score.
  Variant B -- exact must-link satisfaction via chunklet merging (linked
               observations are coarsened into a single weighted unit before
               clustering), plus a soft cannot-link penalty.

Builds directly on `dibmix.py` and reuses its bandwidth selection, kernel
construction, KL-divergence machinery, cluster-conditional update and
information-theoretic metrics unchanged. Only the penalised assignment step,
the constraint-aware adaptive-beta search, and the constraint/chunklet
bookkeeping are new here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from dibmix import (
    prepare_columns, select_bandwidths, compute_py_x_hy,
    qt_step, qy_t_step, kl_matrix, calc_metrics, entropy_vec, entropy_cols, _vlog,
)


# ---------------------------------------------------------------------------
# Constraint sampling from a ground-truth labelling
# ---------------------------------------------------------------------------

def sample_ml_cl_constraints(labels, n_ml: int, n_cl: int, rng: np.random.Generator):
    """Sample must-link and cannot-link pairs from a ground-truth labelling.

    Must-links are drawn uniformly from pairs sharing a label, cannot-links
    uniformly from pairs with different labels, so every sampled constraint
    is consistent with `labels`.

    Returns
    -------
    ml_pairs, cl_pairs : (k, 2) int arrays of 0-based observation indices
        (each row i < j; k may be less than n_ml/n_cl if fewer pairs of that
        kind exist than requested).
    """
    labels = np.asarray(labels)
    n = len(labels)
    iu = np.triu_indices(n, k=1)
    same = labels[iu[0]] == labels[iu[1]]

    same_pairs = np.column_stack([iu[0][same], iu[1][same]])
    diff_pairs = np.column_stack([iu[0][~same], iu[1][~same]])

    def _sample(pairs, k):
        k = min(k, len(pairs))
        if k == 0:
            return np.empty((0, 2), dtype=int)
        idx = rng.choice(len(pairs), size=k, replace=False)
        return pairs[idx]

    return _sample(same_pairs, n_ml), _sample(diff_pairs, n_cl)


def build_adjacency(pairs: np.ndarray, n: int) -> list:
    """{x: set of partners} for a symmetric set of pairs, as a list indexed by x."""
    adj = [set() for _ in range(n)]
    for i, j in pairs:
        adj[i].add(int(j))
        adj[j].add(int(i))
    return adj


def count_violations(assignment: np.ndarray, ml_pairs: np.ndarray, cl_pairs: np.ndarray):
    """Instance-level violation counts for a hard assignment (1-indexed labels,
    as returned by CDIBmixA/B and DIBmix)."""
    ml_viol = int(np.sum(assignment[ml_pairs[:, 0]] != assignment[ml_pairs[:, 1]])) if len(ml_pairs) else 0
    cl_viol = int(np.sum(assignment[cl_pairs[:, 0]] == assignment[cl_pairs[:, 1]])) if len(cl_pairs) else 0
    return ml_viol, cl_viol


# ---------------------------------------------------------------------------
# Chunklets: transitive closure of ML via union-find, and CL lifting
# ---------------------------------------------------------------------------

class _UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def build_chunklets(ml_pairs: np.ndarray, n: int):
    """Transitive closure of must-links into chunklets. Unconstrained observations
    form singleton chunklets, giving n_tilde <= n chunklets in total.

    Returns
    -------
    chunklet_id : (n,) int array, chunklet_id[x] in [0, n_tilde)
    members : list of length n_tilde, each a sorted list of observation indices
    """
    uf = _UnionFind(n)
    for i, j in ml_pairs:
        uf.union(int(i), int(j))
    roots = np.array([uf.find(x) for x in range(n)])
    unique_roots, chunklet_id = np.unique(roots, return_inverse=True)
    n_tilde = len(unique_roots)
    members = [[] for _ in range(n_tilde)]
    for x, g in enumerate(chunklet_id):
        members[g].append(x)
    return chunklet_id, members


def lift_cl_to_chunklets(cl_pairs: np.ndarray, chunklet_id: np.ndarray):
    """Lift instance-level cannot-links to chunklet level, de-duplicated.
    Returns a list of sets: cl_adj_g[g] = set of chunklets cannot-linked to g."""
    n_tilde = int(chunklet_id.max()) + 1 if len(chunklet_id) else 0
    cl_adj_g = [set() for _ in range(n_tilde)]
    for i, j in cl_pairs:
        gi, gj = int(chunklet_id[i]), int(chunklet_id[j])
        if gi != gj:
            cl_adj_g[gi].add(gj)
            cl_adj_g[gj].add(gi)
    return cl_adj_g


# ---------------------------------------------------------------------------
# Lambda_CL annealing schedule
# ---------------------------------------------------------------------------

def lambda_cl_schedule(m: int, lambda_0: float = 0.5, rho: float = 1.5,
                        lambda_max: float = 20.0) -> float:
    """lambda_CL^(m) = min(lambda_0 * rho^(m-1), lambda_max); m is 1-indexed.
    rho=1.0 gives a constant (unannealed) weight."""
    return min(lambda_0 * (rho ** (m - 1)), lambda_max)


# ---------------------------------------------------------------------------
# Penalty terms
# ---------------------------------------------------------------------------

def _variant_a_penalty_point(x: int, assignment: np.ndarray, T: int,
                              ml_adj: list, cl_adj: list,
                              lambda_ml: float, lambda_cl: float) -> np.ndarray:
    """Pi_A(t, x) for a single observation against a given assignment field."""
    pen = np.zeros(T)
    ml_partners = ml_adj[x]
    cl_partners = cl_adj[x]
    if ml_partners:
        partner_labels = assignment[list(ml_partners)]
        pen += (lambda_ml / max(1, len(ml_partners))) * np.array(
            [np.sum(partner_labels != t) for t in range(T)])
    if cl_partners:
        partner_labels = assignment[list(cl_partners)]
        pen += (lambda_cl / max(1, len(cl_partners))) * np.array(
            [np.sum(partner_labels == t) for t in range(T)])
    return pen


def variant_a_penalty(prev_assignment: np.ndarray, T: int,
                       ml_adj: list, cl_adj: list,
                       lambda_ml: float, lambda_cl: float) -> np.ndarray:
    """Pi_A^(m)(t, x), shape (n, T), from the previous iteration's assignment field."""
    n = len(prev_assignment)
    penalty = np.zeros((n, T))
    for x in range(n):
        penalty[x, :] = _variant_a_penalty_point(x, prev_assignment, T, ml_adj, cl_adj, lambda_ml, lambda_cl)
    return penalty


def _variant_b_penalty_point(g: int, assignment_g: np.ndarray, T: int,
                              cl_adj_g: list, lambda_cl: float) -> np.ndarray:
    """Pi_B(t, g) for a single chunklet against a given assignment field."""
    pen = np.zeros(T)
    partners = cl_adj_g[g]
    if partners:
        partner_labels = assignment_g[list(partners)]
        pen += (lambda_cl / max(1, len(partners))) * np.array(
            [np.sum(partner_labels == t) for t in range(T)])
    return pen


def variant_b_penalty(prev_assignment_g: np.ndarray, T: int,
                       cl_adj_g: list, lambda_cl: float) -> np.ndarray:
    """Pi_B^(m)(t, g), shape (n_tilde, T), from the previous iteration's chunklet field."""
    n_tilde = len(prev_assignment_g)
    penalty = np.zeros((n_tilde, T))
    for g in range(n_tilde):
        penalty[g, :] = _variant_b_penalty_point(g, prev_assignment_g, T, cl_adj_g, lambda_cl)
    return penalty


# ---------------------------------------------------------------------------
# Sequential re-sweep: a Gauss-Seidel refinement pass applied after the main
# (simultaneous-update) loop settles, reassigning one point at a time using
# every other point's already-updated label within the same pass.
# ---------------------------------------------------------------------------

def _sequential_resweep(assignment: np.ndarray, T: int, log_qt: np.ndarray, KL: np.ndarray,
                         beta: float, penalty_point_fn, rng: np.random.Generator,
                         max_sweeps: int = 5):
    """Gauss-Seidel refinement holding qy_t/qt/beta fixed at their converged
    values, reassigning one observation (or chunklet) at a time using the
    latest labels of every other. `penalty_point_fn(i, assignment) -> (T,)`.
    Returns (refined_assignment, total_changed)."""
    assignment = assignment.copy()
    n_rows = len(assignment)
    total_changed = 0
    for _ in range(max_sweeps):
        order = rng.permutation(n_rows)
        changed = 0
        for i in order:
            penalty_i = penalty_point_fn(int(i), assignment)
            scores = log_qt - beta * KL[i, :] - penalty_i
            new_t = int(np.argmax(scores))
            if new_t != assignment[i]:
                assignment[i] = new_t
                changed += 1
        total_changed += changed
        if changed == 0:
            break
    return assignment, total_changed


# ---------------------------------------------------------------------------
# Penalised assignment step and constraint-aware beta search (shared by both
# variants: "x" below is an observation index for Variant A, a chunklet
# index for Variant B)
# ---------------------------------------------------------------------------

def qt_x_step_penalized(n_rows: int, T: int, beta: float, py_x: np.ndarray,
                         qy_t: np.ndarray, qt: np.ndarray, penalty: np.ndarray,
                         prev_assignment: Optional[np.ndarray] = None,
                         tie_tol: float = 1e-6):
    """Hard assignment step with a penalty term, tie-breaking toward the
    incumbent assignment, and empty-cluster rescue."""
    log_qt = _vlog(qt)
    KL = kl_matrix(py_x, qy_t)
    L = log_qt[None, :] - beta * KL - penalty

    t_max = np.argmax(L, axis=1)
    if prev_assignment is not None:
        best_val = L[np.arange(n_rows), t_max]
        incumbent_val = L[np.arange(n_rows), prev_assignment]
        keep_incumbent = incumbent_val >= best_val - tie_tol
        t_max = np.where(keep_incumbent, prev_assignment, t_max)

    qt_x = np.zeros((T, n_rows))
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


def qt_x_step_beta_constrained(n_rows: int, T: int, py_x: np.ndarray, qy_t: np.ndarray,
                                qt: np.ndarray, qt_x: np.ndarray, penalty: np.ndarray,
                                tie_tol: float = 1e-6, use_eligible_filter: bool = True,
                                beta_floor: float = 0.0, beta_eps: float = 1e-5):
    """Constraint-aware adaptive-beta search: generalises the unconstrained
    beta search with the constraint-penalty gap folded into the retention
    bound's numerator.

    `use_eligible_filter`: if True (default), anchor the search on the
    eligible subset of the smallest cluster (points whose closest cluster
    under KL is the smallest cluster itself); if False, anchor on the full
    smallest-cluster set.

    `beta_floor`/`beta_eps`: floor and epsilon added to the raw beta bound.

    Returns qt_x_new, beta, rescue_occurred, eligible_empty.
    """
    min_t = int(np.argmin(qt))
    current_assignments = np.argmax(qt_x, axis=0)
    x_min_t = np.where(current_assignments == min_t)[0]

    if T == 1:
        qt_x_new = np.ones_like(qt_x)
        return qt_x_new, 1.0, False, False

    KL = kl_matrix(py_x, qy_t)
    log_qt = _vlog(qt)

    eligible_empty = False
    if x_min_t.size == 0:
        anchor_set = x_min_t
    elif not use_eligible_filter:
        anchor_set = x_min_t
    else:
        kl_sub = KL[x_min_t, :]
        t_range = np.arange(T)
        is_eligible = np.all(
            (kl_sub[:, min_t][:, None] < kl_sub) | (t_range[None, :] == min_t), axis=1
        )
        E = x_min_t[is_eligible]
        if E.size == 0:
            eligible_empty = True
            anchor_set = x_min_t
        else:
            anchor_set = E

    if anchor_set.size == 0:
        beta = beta_floor if beta_floor > 0 else 1.0
    else:
        beta_min = np.empty(anchor_set.size)
        for i, x in enumerate(anchor_set):
            numerator = (log_qt[min_t] - log_qt) + (penalty[x, :] - penalty[x, min_t])
            denominator = KL[x, min_t] - KL[x, :]
            denominator = np.where(denominator == 0, 1e-10, denominator)
            beta_min[i] = np.max(numerator / denominator)
        raw = float(np.max(beta_min))
        beta = max(raw + beta_eps, beta_floor)

    qt_x_new, rescue = qt_x_step_penalized(n_rows, T, beta, py_x, qy_t, qt, penalty,
                                            prev_assignment=current_assignments, tie_tol=tie_tol)
    return qt_x_new, beta, rescue, eligible_empty


# ---------------------------------------------------------------------------
# Variant A: soft must-link + soft cannot-link
# ---------------------------------------------------------------------------

@dataclass
class CDIBmixResult:
    variant: str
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
    ml_violations: int
    cl_violations: int
    n_ml: int
    n_cl: int
    lambda_ml: float
    lambda_cl_final: float
    eligible_empty_ever: bool
    resweep_changed: int = 0
    n_chunklets: Optional[int] = None
    cont_cols: list = field(default_factory=list)
    nominal_cols: list = field(default_factory=list)
    ordinal_cols: list = field(default_factory=list)


def _penalized_objective(iyt: float, penalty: np.ndarray, assignment0: np.ndarray, px: np.ndarray) -> float:
    """Penalised objective J = I(Y;T) - E_x[penalty incurred], used for the
    non-improving-over-two-iterations stopping rule."""
    incurred = penalty[np.arange(len(assignment0)), assignment0]
    return iyt - float(np.dot(px, incurred))


def _cdibmix_a_iterate(n, ncl, randinit, py_x, hy, px, maxiter, runs,
                        ml_adj, cl_adj, lambda_ml, lambda_cl_kwargs,
                        rng, tie_tol, verbose=False, beta_kwargs=None,
                        use_resweep=True, resweep_max_sweeps=5):
    beta_kwargs = beta_kwargs or {}
    best = dict(Cluster=np.full(n, np.nan), Entropy=np.inf, CondEntropy=np.inf,
                MutualInfo=np.inf, InfoXT=np.inf, beta=None, iters=None, converged=None,
                lambda_cl_final=np.nan, eligible_empty_ever=False, resweep_changed=0)
    best_loss = -np.inf
    best_rescue_used = True
    threshold = 1e-5

    for run in range(runs):
        rescue_used_this_run = False
        eligible_empty_ever = False

        if randinit is None:
            base = np.tile(np.arange(1, ncl + 1), int(np.ceil(n / ncl)))
            rand_init = rng.choice(base, size=n, replace=False)
        else:
            rand_init = np.asarray(randinit)

        qt_x_init = np.zeros((ncl, n))
        for j in range(1, ncl + 1):
            qt_x_init[j - 1, rand_init == j] = 1.0

        qt, qt_x, T = qt_step(qt_x_init, ptol=0.0, px=px)
        qy_t = qy_t_step(py_x, qt_x, qt, px)

        m = 1
        lambda_cl_m = lambda_cl_schedule(m, **lambda_cl_kwargs)
        prev_assignment = np.argmax(qt_x, axis=0)
        penalty = variant_a_penalty(prev_assignment, T, ml_adj, cl_adj, lambda_ml, lambda_cl_m)
        qt_x, beta, rescue, elig_empty = qt_x_step_beta_constrained(
            n, T, py_x, qy_t, qt, qt_x, penalty, tie_tol=tie_tol, **beta_kwargs)
        rescue_used_this_run |= rescue
        eligible_empty_ever |= elig_empty
        beta_vec = [beta]
        _, _, iyt, _ = calc_metrics(qt, qy_t, hy, px, qt_x)
        obj_hist = [_penalized_objective(iyt, penalty, prev_assignment, px)]

        iterations = 0
        change = np.inf
        while change > threshold and iterations < maxiter:
            iterations += 1
            m += 1
            old_qt_x = qt_x
            qt, qt_x, T = qt_step(qt_x, ptol=0.0, px=px)
            qy_t = qy_t_step(py_x, qt_x, qt, px)

            if qt_x.shape[0] != ncl:
                change = 0.0
                iyt = -np.inf
                continue

            lambda_cl_m = lambda_cl_schedule(m, **lambda_cl_kwargs)
            prev_assignment = np.argmax(qt_x, axis=0)
            penalty = variant_a_penalty(prev_assignment, T, ml_adj, cl_adj, lambda_ml, lambda_cl_m)
            qt_x, beta, rescue, elig_empty = qt_x_step_beta_constrained(
                n, T, py_x, qy_t, qt, qt_x, penalty, tie_tol=tie_tol, **beta_kwargs)
            rescue_used_this_run |= rescue
            eligible_empty_ever |= elig_empty
            beta_vec.append(beta)

            if qt_x.shape[0] != ncl:
                change = 0.0
                iyt = -np.inf
                continue

            change = float(np.abs(qt_x - old_qt_x).sum())
            _, _, iyt, _ = calc_metrics(qt, qy_t, hy, px, qt_x)
            obj_hist.append(_penalized_objective(iyt, penalty, prev_assignment, px))
            # Only apply the objective-based stopping check while a penalty is
            # actually active, so the unconstrained convergence guarantee is
            # left untouched when lambda_ml = lambda_cl = 0 or no pairs are supplied.
            penalty_active = bool(np.any(penalty))
            if penalty_active and len(obj_hist) >= 3 and obj_hist[-1] <= obj_hist[-3] and change > threshold:
                change = threshold

        converged_run = change <= threshold
        resweep_changed = 0

        if use_resweep and bool(np.any(penalty)) and qt_x.shape[0] == ncl:
            current_assignment = np.argmax(qt_x, axis=0)
            KL_final = kl_matrix(py_x, qy_t)
            log_qt_final = _vlog(qt)

            def _pen_fn(x, a, _T=T, _lam_ml=lambda_ml, _lam_cl=lambda_cl_m):
                return _variant_a_penalty_point(x, a, _T, ml_adj, cl_adj, _lam_ml, _lam_cl)

            refined_assignment, resweep_changed = _sequential_resweep(
                current_assignment, T, log_qt_final, KL_final, beta, _pen_fn, rng,
                max_sweeps=resweep_max_sweeps)
            if resweep_changed > 0:
                qt_x_refined = np.zeros((T, n))
                qt_x_refined[refined_assignment, np.arange(n)] = 1.0
                qt_r, qt_x_r, T_r = qt_step(qt_x_refined, ptol=0.0, px=px)
                if T_r == ncl:
                    qt, qt_x, T = qt_r, qt_x_r, T_r
                    _, _, iyt, _ = calc_metrics(qt, qy_t, hy, px, qt_x)
                else:
                    resweep_changed = 0

        should_update = False
        if not rescue_used_this_run and best_rescue_used:
            should_update = True
        elif rescue_used_this_run == best_rescue_used:
            should_update = iyt > best_loss

        if should_update:
            best_loss = iyt
            ht, ht_x, iyt_final, ixt = calc_metrics(qt, qy_t, hy, px, qt_x)
            best.update(
                Cluster=np.argmax(qt_x, axis=0) + 1,
                Entropy=ht, CondEntropy=ht_x, MutualInfo=iyt_final, InfoXT=ixt,
                beta=beta_vec, iters=iterations, converged=converged_run,
                lambda_cl_final=lambda_cl_m, eligible_empty_ever=eligible_empty_ever,
                resweep_changed=resweep_changed,
            )
            best_rescue_used = rescue_used_this_run

        if verbose:
            print(f"[Variant A] run {run + 1}/{runs} complete.")

    return best


def CDIBmixA(df: pd.DataFrame, ncl: int, ml_pairs: np.ndarray, cl_pairs: np.ndarray,
             cont_cols=(), nominal_cols=(), ordinal_cols=(), ordinal_orders=None,
             lambda_ml: float = 1.0,
             lambda_cl_0: float = 0.5, lambda_cl_rho: float = 1.5, lambda_cl_max: float = 20.0,
             s=-1, lam=-1, scale: bool = True, maxiter: int = 100, nstart: int = 100,
             contkernel: str = "gaussian", nomkernel: str = "aitchisonaitken",
             ordkernel: str = "liracine", cat_first: bool = False,
             randinit=None, seed: Optional[int] = None, tie_tol: float = 1e-6,
             use_eligible_filter: bool = True, beta_floor: float = 0.0, beta_eps: float = 1e-5,
             use_resweep: bool = True, resweep_max_sweeps: int = 5,
             verbose: bool = False) -> CDIBmixResult:
    """C-DIBmix Variant A: soft must-link + soft cannot-link penalties.

    `ml_pairs`/`cl_pairs` are (k, 2) arrays of 0-based observation index
    pairs. `use_eligible_filter`, `beta_floor`, `beta_eps` control the
    adaptive-beta search (see `qt_x_step_beta_constrained`). `use_resweep`/
    `resweep_max_sweeps` control the Gauss-Seidel refinement pass applied
    after each run's main loop.
    """
    if not (isinstance(ncl, (int, np.integer)) and ncl >= 2):
        raise ValueError("'ncl' must be an integer >= 2.")
    rng = np.random.default_rng(seed)

    cont_arrays, nominal_arrays, ordinal_arrays, n_levels = prepare_columns(
        df, cont_cols, nominal_cols, ordinal_cols, ordinal_orders, scale)
    s_result, lam_result = select_bandwidths(
        cont_arrays, nominal_arrays, ordinal_arrays, n_levels, s, lam,
        contkernel, nomkernel, ordkernel, cat_first, rng)
    bw = {**s_result, **lam_result}
    py_x, hy = compute_py_x_hy(cont_arrays, nominal_arrays, ordinal_arrays, n_levels, bw,
                                contkernel, nomkernel, ordkernel)

    n = len(df)
    px = np.full(n, 1.0 / n)
    ml_adj = build_adjacency(ml_pairs, n)
    cl_adj = build_adjacency(cl_pairs, n)
    lambda_cl_kwargs = dict(lambda_0=lambda_cl_0, rho=lambda_cl_rho, lambda_max=lambda_cl_max)
    beta_kwargs = dict(use_eligible_filter=use_eligible_filter, beta_floor=beta_floor, beta_eps=beta_eps)

    best = _cdibmix_a_iterate(n, ncl, randinit, py_x, hy, px, maxiter, nstart,
                               ml_adj, cl_adj, lambda_ml, lambda_cl_kwargs, rng, tie_tol, verbose,
                               beta_kwargs=beta_kwargs, use_resweep=use_resweep,
                               resweep_max_sweeps=resweep_max_sweeps)

    ml_viol, cl_viol = count_violations(best["Cluster"], ml_pairs, cl_pairs)

    return CDIBmixResult(
        variant="A", cluster=best["Cluster"], entropy=best["Entropy"], cond_entropy=best["CondEntropy"],
        mutual_info=best["MutualInfo"], info_xt=best["InfoXT"], beta=best["beta"],
        s=s_result, lam=lam_result, ncl=ncl, n=n,
        iters=best["iters"] if best["converged"] else maxiter, converged=bool(best["converged"]),
        ml_violations=ml_viol, cl_violations=cl_viol, n_ml=len(ml_pairs), n_cl=len(cl_pairs),
        lambda_ml=lambda_ml, lambda_cl_final=best["lambda_cl_final"],
        eligible_empty_ever=best["eligible_empty_ever"], resweep_changed=best["resweep_changed"],
        cont_cols=list(cont_cols), nominal_cols=list(nominal_cols), ordinal_cols=list(ordinal_cols),
    )


# ---------------------------------------------------------------------------
# Variant B: exact must-link via chunklet merging, soft cannot-link
# ---------------------------------------------------------------------------

def _merge_columns(py_x: np.ndarray, members: list) -> np.ndarray:
    """Merged conditional p(y|g): equal-weight mixture of each chunklet's members."""
    n_tilde = len(members)
    n_y = py_x.shape[0]
    py_tilde = np.empty((n_y, n_tilde))
    for g, obs in enumerate(members):
        py_tilde[:, g] = py_x[:, obs].mean(axis=1)
    return py_tilde


def _cdibmix_b_iterate(n_tilde, ncl, py_x_tilde, hy, w, maxiter, runs,
                        cl_adj_g, lambda_cl_kwargs, rng, tie_tol, verbose=False,
                        beta_kwargs=None, use_resweep=True, resweep_max_sweeps=5):
    beta_kwargs = beta_kwargs or {}
    best = dict(Cluster=np.full(n_tilde, np.nan), Entropy=np.inf, CondEntropy=np.inf,
                MutualInfo=np.inf, InfoXT=np.inf, beta=None, iters=None, converged=None,
                lambda_cl_final=np.nan, eligible_empty_ever=False, resweep_changed=0)
    best_loss = -np.inf
    best_rescue_used = True
    threshold = 1e-5

    for run in range(runs):
        rescue_used_this_run = False
        eligible_empty_ever = False

        base = np.tile(np.arange(1, ncl + 1), int(np.ceil(n_tilde / ncl)))
        rand_init = rng.choice(base, size=n_tilde, replace=False)
        qt_x_init = np.zeros((ncl, n_tilde))
        for j in range(1, ncl + 1):
            qt_x_init[j - 1, rand_init == j] = 1.0

        qt, qt_x, T = qt_step(qt_x_init, ptol=0.0, px=w)
        qy_t = qy_t_step(py_x_tilde, qt_x, qt, w)

        m = 1
        lambda_cl_m = lambda_cl_schedule(m, **lambda_cl_kwargs)
        prev_assignment = np.argmax(qt_x, axis=0)
        penalty = variant_b_penalty(prev_assignment, T, cl_adj_g, lambda_cl_m)
        qt_x, beta, rescue, elig_empty = qt_x_step_beta_constrained(
            n_tilde, T, py_x_tilde, qy_t, qt, qt_x, penalty, tie_tol=tie_tol, **beta_kwargs)
        rescue_used_this_run |= rescue
        eligible_empty_ever |= elig_empty
        beta_vec = [beta]
        _, _, iyt, _ = calc_metrics(qt, qy_t, hy, w, qt_x)
        obj_hist = [_penalized_objective(iyt, penalty, prev_assignment, w)]

        iterations = 0
        change = np.inf
        while change > threshold and iterations < maxiter:
            iterations += 1
            m += 1
            old_qt_x = qt_x
            qt, qt_x, T = qt_step(qt_x, ptol=0.0, px=w)
            qy_t = qy_t_step(py_x_tilde, qt_x, qt, w)

            if qt_x.shape[0] != ncl:
                change = 0.0
                iyt = -np.inf
                continue

            lambda_cl_m = lambda_cl_schedule(m, **lambda_cl_kwargs)
            prev_assignment = np.argmax(qt_x, axis=0)
            penalty = variant_b_penalty(prev_assignment, T, cl_adj_g, lambda_cl_m)
            qt_x, beta, rescue, elig_empty = qt_x_step_beta_constrained(
                n_tilde, T, py_x_tilde, qy_t, qt, qt_x, penalty, tie_tol=tie_tol, **beta_kwargs)
            rescue_used_this_run |= rescue
            eligible_empty_ever |= elig_empty
            beta_vec.append(beta)

            if qt_x.shape[0] != ncl:
                change = 0.0
                iyt = -np.inf
                continue

            change = float(np.abs(qt_x - old_qt_x).sum())
            _, _, iyt, _ = calc_metrics(qt, qy_t, hy, w, qt_x)
            obj_hist.append(_penalized_objective(iyt, penalty, prev_assignment, w))
            penalty_active = bool(np.any(penalty))
            if penalty_active and len(obj_hist) >= 3 and obj_hist[-1] <= obj_hist[-3] and change > threshold:
                change = threshold

        converged_run = change <= threshold
        resweep_changed = 0

        if use_resweep and bool(np.any(penalty)) and qt_x.shape[0] == ncl:
            current_assignment = np.argmax(qt_x, axis=0)
            KL_final = kl_matrix(py_x_tilde, qy_t)
            log_qt_final = _vlog(qt)

            def _pen_fn(g, a, _T=T, _lam_cl=lambda_cl_m):
                return _variant_b_penalty_point(g, a, _T, cl_adj_g, _lam_cl)

            refined_assignment, resweep_changed = _sequential_resweep(
                current_assignment, T, log_qt_final, KL_final, beta, _pen_fn, rng,
                max_sweeps=resweep_max_sweeps)
            if resweep_changed > 0:
                qt_x_refined = np.zeros((T, n_tilde))
                qt_x_refined[refined_assignment, np.arange(n_tilde)] = 1.0
                qt_r, qt_x_r, T_r = qt_step(qt_x_refined, ptol=0.0, px=w)
                if T_r == ncl:
                    qt, qt_x, T = qt_r, qt_x_r, T_r
                    _, _, iyt, _ = calc_metrics(qt, qy_t, hy, w, qt_x)
                else:
                    resweep_changed = 0

        should_update = False
        if not rescue_used_this_run and best_rescue_used:
            should_update = True
        elif rescue_used_this_run == best_rescue_used:
            should_update = iyt > best_loss

        if should_update:
            best_loss = iyt
            ht, ht_x, iyt_final, ixt = calc_metrics(qt, qy_t, hy, w, qt_x)
            best.update(
                Cluster=np.argmax(qt_x, axis=0) + 1,
                Entropy=ht, CondEntropy=ht_x, MutualInfo=iyt_final, InfoXT=ixt,
                beta=beta_vec, iters=iterations, converged=converged_run,
                lambda_cl_final=lambda_cl_m, eligible_empty_ever=eligible_empty_ever,
                resweep_changed=resweep_changed,
            )
            best_rescue_used = rescue_used_this_run

        if verbose:
            print(f"[Variant B] run {run + 1}/{runs} complete.")

    return best


def CDIBmixB(df: pd.DataFrame, ncl: int, ml_pairs: np.ndarray, cl_pairs: np.ndarray,
             cont_cols=(), nominal_cols=(), ordinal_cols=(), ordinal_orders=None,
             lambda_cl_0: float = 0.5, lambda_cl_rho: float = 1.5, lambda_cl_max: float = 20.0,
             s=-1, lam=-1, scale: bool = True, maxiter: int = 100, nstart: int = 100,
             contkernel: str = "gaussian", nomkernel: str = "aitchisonaitken",
             ordkernel: str = "liracine", cat_first: bool = False,
             seed: Optional[int] = None, tie_tol: float = 1e-6,
             use_eligible_filter: bool = True, beta_floor: float = 0.0, beta_eps: float = 1e-5,
             use_resweep: bool = True, resweep_max_sweeps: int = 5,
             verbose: bool = False) -> CDIBmixResult:
    """C-DIBmix Variant B: exact must-link via chunklet merging, soft cannot-link.

    `ml_pairs`/`cl_pairs` are (k, 2) arrays of 0-based observation index
    pairs. Other parameters mirror `CDIBmixA`. The re-sweep here operates at
    chunklet granularity (whole chunklets are reassigned, never split), so it
    cannot break must-link exactness.
    """
    if not (isinstance(ncl, (int, np.integer)) and ncl >= 2):
        raise ValueError("'ncl' must be an integer >= 2.")
    rng = np.random.default_rng(seed)
    n = len(df)

    # Bandwidth selection and p(y|x) are computed on the original, unmerged data.
    cont_arrays, nominal_arrays, ordinal_arrays, n_levels = prepare_columns(
        df, cont_cols, nominal_cols, ordinal_cols, ordinal_orders, scale)
    s_result, lam_result = select_bandwidths(
        cont_arrays, nominal_arrays, ordinal_arrays, n_levels, s, lam,
        contkernel, nomkernel, ordkernel, cat_first, rng)
    bw = {**s_result, **lam_result}
    py_x, hy = compute_py_x_hy(cont_arrays, nominal_arrays, ordinal_arrays, n_levels, bw,
                                contkernel, nomkernel, ordkernel)

    chunklet_id, members = build_chunklets(ml_pairs, n)
    n_tilde = len(members)
    w = np.array([len(m) / n for m in members])
    py_x_tilde = _merge_columns(py_x, members)
    cl_adj_g = lift_cl_to_chunklets(cl_pairs, chunklet_id)
    lambda_cl_kwargs = dict(lambda_0=lambda_cl_0, rho=lambda_cl_rho, lambda_max=lambda_cl_max)
    beta_kwargs = dict(use_eligible_filter=use_eligible_filter, beta_floor=beta_floor, beta_eps=beta_eps)

    best = _cdibmix_b_iterate(n_tilde, ncl, py_x_tilde, hy, w, maxiter, nstart,
                               cl_adj_g, lambda_cl_kwargs, rng, tie_tol, verbose,
                               beta_kwargs=beta_kwargs, use_resweep=use_resweep,
                               resweep_max_sweeps=resweep_max_sweeps)

    # Every member of a chunklet receives its chunklet's label.
    cluster_instance = best["Cluster"][chunklet_id].astype(int)
    ml_viol, cl_viol = count_violations(cluster_instance, ml_pairs, cl_pairs)

    return CDIBmixResult(
        variant="B", cluster=cluster_instance, entropy=best["Entropy"], cond_entropy=best["CondEntropy"],
        mutual_info=best["MutualInfo"], info_xt=best["InfoXT"], beta=best["beta"],
        s=s_result, lam=lam_result, ncl=ncl, n=n,
        iters=best["iters"] if best["converged"] else maxiter, converged=bool(best["converged"]),
        ml_violations=ml_viol, cl_violations=cl_viol, n_ml=len(ml_pairs), n_cl=len(cl_pairs),
        lambda_ml=0.0, lambda_cl_final=best["lambda_cl_final"],
        eligible_empty_ever=best["eligible_empty_ever"], resweep_changed=best["resweep_changed"],
        n_chunklets=n_tilde,
        cont_cols=list(cont_cols), nominal_cols=list(nominal_cols), ordinal_cols=list(ordinal_cols),
    )

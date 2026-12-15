"""Uncertainty and significance for estimated graphs.

Bootstrap concordance (Jaccard)
-------------------------------
For edge sets ``E1, E2`` the Jaccard index is ``J = |E1 ∩ E2| / |E1 ∪ E2|``
(``J = 1`` when both are empty; Jaccard, 1912). :func:`graph_bootstrap`
re-estimates the graph on resampled data and reports, per replicate, ``J`` with
the full-data graph (and with a known truth, if given), the per-edge selection
frequency (stability selection, Meinshausen & Bühlmann, 2010) and the running
mean of ``J`` (to check Monte-Carlo convergence). Resampling schemes:

* ``"iid"`` — rows drawn independently (Efron, 1979): ignores time;
* ``"mbb"`` / ``"cbb"`` — moving / circular block bootstrap (Künsch, 1989;
  Politis & Romano, 1992);
* ``"stationary"`` — stationary bootstrap with geometric blocks (Politis &
  Romano, 1994); default block length by Politis & White (2004).

Under serial dependence the i.i.d. bootstrap underestimates the variability
of the estimator, so its concordance is optimistic; block schemes keep the
dependence within blocks. :func:`graph_convergence` instead estimates the graph
on sub-samples of increasing size ``m`` (contiguous windows or random rows) and
tracks ``J`` with the full-data graph: the curve should rise towards 1 as ``m``
approaches ``n`` if the estimate is stable.

Edge permutation tests
----------------------
For an edge ``{u, v}`` and direction ``v <- u`` let ``S = N_hat(v) \\ {u}``. The
statistic is the empirical conditional mutual information (nats)

    T = I_hat(X_v ; X_u | X_S) = [ell_v(S ∪ {u}) - ell_v(S)] / n,

i.e. ``2 n T`` is the likelihood-ratio statistic of H0: ``X_v ⊥ X_u | X_S``.
The null distribution is simulated:

* ``"conditional"`` — permute ``X_u`` within each stratum ``X_S = a``
  (conditional permutation; exact under H0 for exchangeable observations;
  cf. Berrett et al., 2020);
* ``"block_conditional"`` — the same, but permuting contiguous blocks (in time
  order) of length ``b`` within each stratum, which keeps short-range serial
  dependence of ``X_u`` (block permutation as in the IC);
* ``"shift_conditional"`` — within each stratum, circularly shift the
  time-ordered subsequence of ``X_u`` by a random offset (at least ``b``
  from 0): keeps almost all of its serial dependence (random-shift /
  toroidal-shift idea for dependent series);
* ``"crt"`` — conditional randomisation: draw ``X_v* ~ P_hat(X_v | X_S)``
  independently for each t (Candès et al., 2018).

``p = (1 + #{T* >= T}) / (B + 1)``. The two directions are combined by
Bonferroni (``p_edge = min(1, 2 min(p_uv, p_vu))``) and the edge p-values are
adjusted for multiplicity by Holm (FWER) and Benjamini–Hochberg (FDR).
With serial dependence the exchangeability behind ``"conditional"`` and
``"crt"`` fails and they become anti-conservative (in simulations with
persistent binary chains they rejected a true H0 in 45–82.5% of the cases at
level 5%); ``"block_conditional"`` (blocks of consecutive members of the same
stratum; since v0.6 the block length is the conservative rule of
:func:`tangara.block_lengths`) kept it at about 12% and ``"shift_conditional"``
at 14.5% in the v0.4 study (see the efficacy report). They are heuristic
approximations calibrated by simulation, recommended for time series.

References
----------
Benjamini, Y. & Hochberg, Y. (1995). JRSS-B 57. · Berrett, T. B., Wang, Y., Barber, R. F. & Samworth, R. J. (2020).
The conditional permutation test. JRSS-B 82. · Candès, E., Fan, Y., Janson, L. & Lv, J. (2018). Panning for gold:
model-X knockoffs. JRSS-B 80. · Efron, B. (1979). Ann. Statist. 7. · Holm, S. (1979). Scand. J. Statist. 6.
· Jaccard, P. (1912). New Phytologist 11. · Künsch, H. R. (1989). Ann. Statist. 17. · Meinshausen, N. &
Bühlmann, P. (2010). Stability selection. JRSS-B 72. · Politis, D. N. & Romano, J. P. (1994). JASA 89.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone

from ._parallel import default_rng as _default_rng
from ._parallel import run_tasks
from ._report import Report, ReportMixin, format_pvalue, stars
from ._utils import check_discrete_X, infer_n_states, no_cache
from .diagnostics.resampling import get_resampler
from .diagnostics.temporal import optimal_block_length


# --------------------------------------------------------------------------- helpers
def jaccard(A: np.ndarray, B: np.ndarray) -> float:
    """Jaccard index between the edge sets of two adjacency matrices."""
    A = np.triu(np.asarray(A) > 0, 1)
    B = np.triu(np.asarray(B) > 0, 1)
    union = np.sum(A | B)
    return 1.0 if union == 0 else float(np.sum(A & B) / union)


def hamming(A: np.ndarray, B: np.ndarray) -> int:
    """Number of edges in exactly one of the two graphs."""
    return int(np.sum(np.triu((np.asarray(A) > 0) != (np.asarray(B) > 0), 1)))


def _frame(X) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        df = X.copy()
        df.columns = [str(c) for c in df.columns]
        return df.reset_index(drop=True)
    arr = np.asarray(X)
    return pd.DataFrame(arr, columns=[str(j) for j in range(arr.shape[1])])


def default_block_length(X) -> int:
    """Median over columns of the Politis–White stationary-bootstrap block length."""
    df = pd.DataFrame(X)
    return int(max(1, round(np.median([optimal_block_length(df[c].to_numpy())["stationary"] for c in df.columns]))))


# --------------------------------------------------------------------------- bootstrap
@dataclass(eq=False)
class GraphBootstrapResult(ReportMixin):
    """Output of :func:`graph_bootstrap`."""

    reference: pd.DataFrame
    jaccard_reference: np.ndarray
    hamming_reference: np.ndarray
    n_edges: np.ndarray
    edge_frequency: pd.DataFrame
    scheme: str
    block_size: Optional[float]
    jaccard_truth: Optional[np.ndarray] = None
    mean_pairwise_jaccard: float = float("nan")
    extra: dict = field(default_factory=dict)

    def stable_graph(self, threshold: float = 0.6) -> pd.DataFrame:
        """Edges selected in at least ``threshold`` of the replicates (stability selection)."""
        return (self.edge_frequency >= threshold).astype(int)

    def running_mean(self) -> np.ndarray:
        j = self.jaccard_reference
        return np.cumsum(j) / np.arange(1, len(j) + 1)

    def summary(self, threshold: float = 0.6) -> dict:
        j = self.jaccard_reference
        lo, hi = np.quantile(j, [0.025, 0.975])
        out = {"scheme": self.scheme, "block_size": self.block_size, "n_boot": len(j),
               "mean_jaccard": float(j.mean()), "jaccard_ci95": (float(lo), float(hi)),
               "mc_se_mean_jaccard": float(j.std(ddof=1) / np.sqrt(len(j))) if len(j) > 1 else np.nan,
               "mean_pairwise_jaccard": self.mean_pairwise_jaccard,
               "prop_identical_to_reference": float(np.mean(self.hamming_reference == 0)),
               "stable_vs_reference_jaccard": jaccard(self.stable_graph(threshold).to_numpy(),
                                                      self.reference.to_numpy())}
        F, R = self.edge_frequency.to_numpy(), self.reference.to_numpy()
        iu = np.triu_indices(len(R), 1)
        ref = R[iu] > 0
        out["recovered_share"] = float(F[iu][ref].mean()) if ref.any() else np.nan
        out["extra_edges_mean"] = float(F[iu][~ref].sum())
        if self.jaccard_truth is not None:
            out["mean_jaccard_truth"] = float(np.mean(self.jaccard_truth))
        return out

    def _build_report(self, threshold: float = 0.6) -> Report:
        s = self.summary(threshold)
        names = list(self.reference.index)
        r = Report("Graph bootstrap (Jaccard concordance)",
                   "re-estimate the graph on resampled data and compare with the full-data graph")
        r.kv("scheme", {"iid": "iid rows (ignores time)", "mbb": "moving blocks", "cbb": "circular blocks",
                        "stationary": "stationary bootstrap (Politis-Romano)",
                        "subsample": "block subsampling (half the blocks, no replacement)",
                        "cluster": "cluster bootstrap (whole groups)"}.get(self.scheme, self.scheme))
        r.kv("block size", "-" if self.block_size is None else f"{float(self.block_size):.1f}")
        r.kv("replicates", s["n_boot"])
        r.section("Concordance")
        r.kv("mean Jaccard", f"{s['mean_jaccard']:.3f}  (95% interval {s['jaccard_ci95'][0]:.3f} - "
                             f"{s['jaccard_ci95'][1]:.3f}, MC se {s['mc_se_mean_jaccard']:.3f})")
        r.kv("reference edges found", f"{s['recovered_share']:.1%} on average (missed edges lower Jaccard)")
        r.kv("extra edges", f"{s['extra_edges_mean']:.2f} per replicate on average (added edges lower Jaccard)")
        r.kv("replicates = reference", f"{s['prop_identical_to_reference']:.1%}")
        if self._details:
            r.kv("mean pairwise Jaccard", s["mean_pairwise_jaccard"])
            j = self.jaccard_reference
            r.kv("Jaccard quantiles", f"5% {np.quantile(j, 0.05):.3f}, 50% {np.median(j):.3f}, 95% "
                                      f"{np.quantile(j, 0.95):.3f}")
            r.kv("edges per replicate", f"mean {self.n_edges.mean():.2f}, range {self.n_edges.min()}-"
                                        f"{self.n_edges.max()}")
        r.kv(f"stable graph (>= {threshold:.0%})", f"Jaccard {s['stable_vs_reference_jaccard']:.3f} with the "
                                                  f"reference")
        if "mean_jaccard_truth" in s:
            r.kv("Jaccard with the truth", s["mean_jaccard_truth"])
        r.section("Edge support (proportion of replicates containing the edge)")
        F = self.edge_frequency.to_numpy()
        R = self.reference.to_numpy()
        iu = np.triu_indices(len(names), 1)
        tab = pd.DataFrame({"u": np.array(names)[iu[0]], "v": np.array(names)[iu[1]], "support": F[iu],
                            "in reference": R[iu] > 0})
        if not self._details:
            tab = tab[(tab["support"] > 0.05) | tab["in reference"]]
        tab = tab.sort_values("support", ascending=False)
        r.table(tab.reset_index(drop=True), max_rows=200 if self._details else 20)
        what = {"iid": "rows were resampled independently with replacement (for independent units; duplicated "
                       "rows can make the estimator add edges)",
                "cluster": "whole groups were resampled: right when rows within a group are dependent (e.g. "
                           "species of the same family); usually lower than the iid concordance, and the gap "
                           "measures how much the within-group dependence matters",
                "subsample": "half of the blocks of consecutive rows were drawn without replacement (no "
                             "duplicated rows; each replicate has half the data, so weak edges may be missed)",
                }.get(self.scheme, "blocks of consecutive rows were resampled with replacement; duplicated blocks "
                                   "tend to make the penalised estimator add edges, so this concordance is "
                                   "pessimistic about extra edges")
        level = ("high" if s["mean_jaccard"] >= 0.8 else "moderate" if s["mean_jaccard"] >= 0.5 else
                 "low: individual edges should be treated with caution")
        r.reading(f"Jaccard = shared edges / edges in either graph (1 = identical). Here {what}. Concordance is "
                  f"{level}. A low Jaccard can come from missed reference edges or from extra edges; the two "
                  f"lines above separate them. Edges with support >= {threshold:.0%} form the stable graph "
                  f"(stability selection).")
        return r

    def plot(self, true_adjacency=None):
        """Four panels: Jaccard histogram, running mean, edge-frequency matrix, frequency-weighted graph."""
        from .plotting import plot_graph_bootstrap

        return plot_graph_bootstrap(self, true_adjacency=true_adjacency)


def _cluster_indices(groups: np.ndarray, rng) -> np.ndarray:
    """Resample whole clusters with replacement (all rows of each drawn cluster)."""
    codes, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(codes))]
    draw = rng.integers(0, len(codes), len(codes))
    return np.concatenate([members[g] for g in draw])


def graph_bootstrap(estimator, X, n_boot: int = 200, scheme: str = "subsample", block_size=None,
                    true_adjacency=None, random_state=None, groups=None, n_jobs: Optional[int] = None,
                    progress: Optional[bool] = None) -> GraphBootstrapResult:
    """Re-estimate the graph on bootstrap replicates and measure concordance (Jaccard).

    Parameters
    ----------
    estimator : graph estimator (``MRFGraphEstimator`` or ``GlobalMRFGraphEstimator``), unfitted template
    scheme : {"subsample", "stationary", "mbb", "cbb", "iid", "cluster"}
        ``"subsample"`` (default): half of the blocks of consecutive rows, drawn
        without replacement and kept in time order (block length from
        Politis-White; for independent rows it is 1, i.e. half-sampling). No
        row is duplicated, which matters for penalised selection: resampling
        *with* replacement duplicates blocks, makes configurations look more
        frequent than they are and leads the estimator to add spurious edges,
        so the with-replacement schemes are pessimistic about extra edges.
        ``"cluster"`` resamples whole groups (``groups``), e.g. taxonomic
        families when species are not independent (phylogenetic dependence).
    block_size : int/float, optional — default: Politis–White (median over columns)
    groups : array (n,), required for ``scheme="cluster"``
    true_adjacency : optional known graph (simulations)
    n_jobs : processes for the replicates (``-1`` = all cores); the result does not depend on it
    progress : progress bar (``None``: automatic for long runs)
    """
    from .api import _check_coded

    df = _check_coded(_frame(X))
    n = len(df)
    rng = _default_rng(random_state)
    if scheme == "cluster":
        if groups is None:
            raise ValueError("scheme='cluster' needs groups")
        g_arr = np.asarray(groups)

        def resample(n_, b_, rng_):
            return _cluster_indices(g_arr, rng_)
    elif scheme == "subsample":
        if block_size is None:
            block_size = default_block_length(df)

        def resample(n_, b_, rng_):
            b_ = max(int(round(b_)), 1)
            starts = np.arange(0, n_, b_)
            keep = np.sort(rng_.choice(len(starts), max(len(starts) // 2, 1), replace=False))
            return np.concatenate([np.arange(s0, min(s0 + b_, n_)) for s0 in starts[keep]])
    else:
        if scheme != "iid" and block_size is None:
            block_size = default_block_length(df)
        resample = get_resampler(scheme)
    ref = clone(estimator).fit(df).adjacency_
    R = ref.to_numpy()
    T = None if true_adjacency is None else np.asarray(
        true_adjacency.to_numpy() if hasattr(true_adjacency, "to_numpy") else true_adjacency)
    freq = np.zeros_like(R, dtype=float)
    jr, hr, ne, jt, mats = [], [], [], [], []
    draws = [resample(n, block_size or 1, rng) for _ in range(n_boot)]  # drawn first: same result for any n_jobs

    def fit_one(idx):
        with no_cache():  # every replicate is new data: caching would only fill memory
            return clone(estimator).fit(df.iloc[idx].reset_index(drop=True)).adjacency_.to_numpy()

    graphs = []
    for A in run_tasks(fit_one, draws, n_jobs=n_jobs, progress=progress, desc="bootstrap"):
        if A.shape[0] <= 300:
            graphs.append(A.astype(np.int8))
        freq += A
        jr.append(jaccard(A, R))
        hr.append(hamming(A, R))
        ne.append(int(np.triu(A, 1).sum()))
        mats.append(np.triu(A, 1) > 0)
        if T is not None:
            jt.append(jaccard(A, T))
    pairs = list(combinations(range(n_boot), 2))
    if len(pairs) > 5000:
        pairs = [tuple(rng.choice(n_boot, 2, replace=False)) for _ in range(5000)]
    mpj = float(np.mean([jaccard(mats[i], mats[j]) for i, j in pairs])) if pairs else 1.0
    return GraphBootstrapResult(
        reference=ref, jaccard_reference=np.array(jr), hamming_reference=np.array(hr), n_edges=np.array(ne),
        edge_frequency=pd.DataFrame(freq / n_boot, index=ref.index, columns=ref.columns), scheme=scheme,
        block_size=block_size, jaccard_truth=np.array(jt) if T is not None else None, mean_pairwise_jaccard=mpj,
        extra={"graphs": graphs})


def compare_bootstrap_schemes(estimator, X, schemes: Sequence[str] = ("subsample", "iid", "mbb", "stationary"),
                              n_boot: int = 100, true_adjacency=None, random_state=None,
                              n_jobs: Optional[int] = None, progress: Optional[bool] = None) -> pd.DataFrame:
    """:func:`graph_bootstrap` under several schemes, one summary row each."""
    rows = []
    for s in schemes:
        r = graph_bootstrap(estimator, X, n_boot=n_boot, scheme=s, true_adjacency=true_adjacency,
                            random_state=random_state, n_jobs=n_jobs, progress=progress)
        rows.append(r.summary())
    return pd.DataFrame(rows)


def graph_convergence(estimator, X, sizes: Optional[Sequence[int]] = None, n_rep: int = 20,
                      sampling: str = "window", true_adjacency=None, random_state=None,
                      n_jobs: Optional[int] = None, progress: Optional[bool] = None) -> pd.DataFrame:
    """Jaccard between graphs estimated on sub-samples of size ``m`` and the full-data graph.

    ``sampling="window"`` uses contiguous windows starting at random times
    (respects time); ``"random"`` uses random rows without replacement.
    Returns one row per (m, replicate) with ``jaccard_full`` (and
    ``jaccard_truth``); aggregate with ``groupby("m").mean()``.
    """
    from .api import _check_coded

    df = _check_coded(_frame(X))
    n = len(df)
    rng = _default_rng(random_state)
    if sizes is None:
        sizes = sorted({int(n * f) for f in (0.1, 0.2, 0.3, 0.5, 0.7, 0.9)})
    sizes = [int(m) for m in sizes]
    if min(sizes) < 10 or max(sizes) > n:
        raise ValueError(f"sizes must be between 10 and n = {n}")
    R = clone(estimator).fit(df).adjacency_.to_numpy()
    T = None if true_adjacency is None else np.asarray(
        true_adjacency.to_numpy() if hasattr(true_adjacency, "to_numpy") else true_adjacency)
    if sampling not in ("window", "random"):
        raise ValueError("sampling must be 'window' or 'random'.")
    draws = []
    for m in sizes:
        for r in range(n_rep):
            if sampling == "window":
                s0 = int(rng.integers(0, n - m + 1))
                idx = np.arange(s0, s0 + m)
            else:
                idx = np.sort(rng.choice(n, m, replace=False))
            draws.append((m, r, idx))

    def fit_one(task):
        with no_cache():
            return clone(estimator).fit(df.iloc[task[2]].reset_index(drop=True)).adjacency_.to_numpy()

    fits = run_tasks(fit_one, draws, n_jobs=n_jobs, progress=progress, desc="convergence")
    rows = []
    for (m, r, _), A in zip(draws, fits):
        row = {"m": m, "rep": r, "jaccard_full": jaccard(A, R), "hamming_full": hamming(A, R),
               "n_edges": int(np.triu(A, 1).sum())}
        if T is not None:
            row["jaccard_truth"] = jaccard(A, T)
            row["exact_truth"] = hamming(A, T) == 0
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- permutation tests
def _config(X: np.ndarray, cols: Sequence[int], n_states: np.ndarray) -> np.ndarray:
    if len(cols) == 0:
        return np.zeros(X.shape[0], dtype=np.int64)
    w = np.concatenate(([1], np.cumprod(n_states[list(cols)][:-1]))).astype(np.int64)
    return X[:, list(cols)] @ w


def _cmi(s: np.ndarray, u: np.ndarray, v: np.ndarray, ns: int, nu: int, nv: int) -> float:
    """Empirical I(v; u | s) in nats from integer codes."""
    n = len(v)
    joint = np.bincount((s * nu + u) * nv + v, minlength=ns * nu * nv).reshape(ns, nu, nv).astype(float)
    n_su = joint.sum(2, keepdims=True)
    n_sv = joint.sum(1, keepdims=True)
    n_s = n_sv.sum(2, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(joint > 0, joint * np.log(joint * n_s / (n_su * n_sv)), 0.0)
    return float(np.nansum(t) / n)


def _strata_order(s: np.ndarray):
    return np.argsort(s, kind="stable")


def _permute_within(u, s, order, rng, block: int = 1):
    n = len(u)
    if block <= 1:
        shuffled = np.lexsort((rng.random(n), s))
    else:
        ss = s[order]
        starts = np.r_[0, np.flatnonzero(np.diff(ss)) + 1]
        rank = np.arange(n) - np.repeat(starts, np.diff(np.r_[starts, n]))
        blk = rank // block
        uniq, inv = np.unique(ss.astype(np.int64) * (n + 1) + blk, return_inverse=True)
        rb = rng.random(len(uniq))[inv]  # one random key per (stratum, block)
        shuffled = order[np.lexsort((rank, rb, ss))]
    out = np.empty_like(u)
    out[order] = u[shuffled]
    return out


def _shift_within(u, s, order, rng, min_shift: int):
    ss = s[order]
    n = len(u)
    starts = np.r_[0, np.flatnonzero(np.diff(ss)) + 1]
    ends = np.r_[starts[1:], n]
    src = order.copy()
    for a, b in zip(starts, ends):
        L = b - a
        k = int(rng.integers(min_shift, L - min_shift)) if L > 2 * min_shift + 1 else int(rng.integers(0, max(L, 1)))
        src[a:b] = np.roll(order[a:b], k)
    out = np.empty_like(u)
    out[order] = u[src]
    return out


def _cmi_batch(s: np.ndarray, U: np.ndarray, V: np.ndarray, ns: int, nu: int, nv: int) -> np.ndarray:
    """``I(v; u | s)`` for each row of ``U`` (R, n) and ``V`` (R, n) or (n,), in one bincount."""
    R, n = U.shape
    cells = ns * nu * nv
    codes = (s[None, :] * nu + U) * nv + V + (np.arange(R) * cells)[:, None]
    joint = np.bincount(codes.ravel(), minlength=R * cells).reshape(R, ns, nu, nv).astype(float)
    n_su = joint.sum(3, keepdims=True)
    n_sv = joint.sum(2, keepdims=True)
    n_s = n_sv.sum(3, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(joint > 0, joint * np.log(joint * n_s / (n_su * n_sv)), 0.0)
    return np.nansum(t, axis=(1, 2, 3)) / n


def _permute_within_batch(u, s, order, rng, R: int, block: int = 1) -> np.ndarray:
    """``R`` permutations of ``u`` within the strata ``s`` (whole blocks of ``block`` rows when ``block > 1``)."""
    n = len(u)
    out = np.empty((R, n), dtype=u.dtype)
    if block <= 1:
        keys = s[None, :] + rng.random((R, n))  # s is integer, so sorting keeps strata and shuffles inside
        shuffled = np.argsort(keys, axis=1, kind="stable")
    else:
        ss = s[order]
        starts = np.r_[0, np.flatnonzero(np.diff(ss)) + 1]
        rank = np.arange(n) - np.repeat(starts, np.diff(np.r_[starts, n]))
        blk = rank // block
        uniq, inv = np.unique(ss.astype(np.int64) * (n + 1) + blk, return_inverse=True)
        rb = rng.random((R, len(uniq)))[:, inv]  # one random key per (stratum, block)
        keys = np.lexsort((np.broadcast_to(rank, (R, n)), rb, np.broadcast_to(ss, (R, n))), axis=-1)
        shuffled = order[keys]
    # rows of ``shuffled`` are listed stratum by stratum, like ``order``: put them back in place
    out[:, order] = u[shuffled]
    return out


def _directional_test(X, v, u, S, n_states, method, n_perm, block, rng, chunk: int = 256):
    s = _config(X, S, n_states)
    _, s = np.unique(s, return_inverse=True)
    s = s.astype(np.int64)
    ns = int(s.max()) + 1
    nu, nv = int(n_states[u]), int(n_states[v])
    xu, xv = X[:, u].astype(np.int64), X[:, v].astype(np.int64)
    t_obs = _cmi(s, xu, xv, ns, nu, nv)
    null = np.empty(n_perm)
    order = _strata_order(s)
    if method in ("conditional", "block_conditional"):
        b = block if method == "block_conditional" else 1
        for r0 in range(0, n_perm, chunk):
            R = min(chunk, n_perm - r0)
            null[r0:r0 + R] = _cmi_batch(s, _permute_within_batch(xu, s, order, rng, R, b), xv, ns, nu, nv)
    elif method == "shift_conditional":
        for r in range(n_perm):
            null[r] = _cmi(s, _shift_within(xu, s, order, rng, block), xv, ns, nu, nv)
    elif method == "crt":
        tab = np.bincount(s * nv + xv, minlength=ns * nv).reshape(ns, nv).astype(float)
        cdf = np.cumsum(tab / np.maximum(tab.sum(1, keepdims=True), 1), axis=1)[s]  # (n, nv)
        for r0 in range(0, n_perm, chunk):
            R = min(chunk, n_perm - r0)
            V = (rng.random((R, len(s), 1)) > cdf[None]).sum(2).clip(0, nv - 1)
            null[r0:r0 + R] = _cmi_batch(s, np.broadcast_to(xu, (R, len(s))), V, ns, nu, nv)
    else:
        raise ValueError("method must be 'block_conditional', 'shift_conditional', 'conditional' or 'crt'.")
    p = (1 + np.sum(null >= t_obs - 1e-12)) / (n_perm + 1)
    return t_obs, float(p), null


def holm(p: np.ndarray) -> np.ndarray:
    """Holm (1979) step-down adjusted p-values."""
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o])
    out = np.empty(m)
    out[o] = np.minimum(adj, 1)
    return out


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """Benjamini–Hochberg (1995) adjusted p-values (q-values)."""
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p)[::-1]
    adj = np.minimum.accumulate(p[o] * m / np.arange(m, 0, -1))
    out = np.empty(m)
    out[o] = np.minimum(adj, 1)
    return out


def edge_permutation_test(X, adjacency, n_perm: int = 999, method: str = "block_conditional",
                          block_size=None, pairs: str = "edges", alpha: float = 0.05,
                          random_state=None, n_jobs: Optional[int] = None,
                          progress: Optional[bool] = None, adjust_for=None) -> pd.DataFrame:
    """Permutation p-values for the edges of an estimated graph.

    Parameters
    ----------
    X : data used to estimate the graph
    adjacency : DataFrame (p, p) or fitted graph estimator (its ``adjacency_``)
    method : {"block_conditional", "shift_conditional", "conditional", "crt"}
    block_size : block length / minimum shift for the temporal methods
        (default: twice the Politis–White length, median over columns)
    pairs : {"edges", "all"} — test only estimated edges, or every pair
        (for non-edges ``S`` is the estimated neighbourhood of ``v`` itself)
    n_jobs : processes (one pair per task; ``-1`` = all cores). Results do not depend on it.
    progress : show a progress bar (``None``: automatic for long runs)
    adjust_for : covariates (DataFrame/array, one row per observation, discrete codes) added to every
        conditioning set; the permutations are done within the strata of neighbours x covariates

    Returns
    -------
    DataFrame with ``u``, ``v``, ``is_edge``, ``stat_vu``, ``p_vu``, ``stat_uv``,
    ``p_uv``, ``lr_stat`` (``2 n max(T)``), ``p_value`` (Bonferroni over the two
    directions), ``p_holm``, ``q_bh`` and ``significant`` (``q_bh < alpha``).
    """
    if hasattr(adjacency, "adjacency_"):
        adjacency = adjacency.adjacency_
    from .api import _check_coded

    df = _check_coded(_frame(X))
    if hasattr(adjacency, "index"):
        missing = [str(c) for c in adjacency.index if str(c) not in df.columns]
        if missing:
            raise ValueError(f"adjacency nodes not in X: {missing}")
        adjacency = adjacency.copy()
        adjacency.index = adjacency.columns = [str(c) for c in adjacency.index]
        df = df[list(adjacency.index)]  # align the data with the order of the adjacency
        names = list(adjacency.index)
    else:
        names = list(df.columns)
    A = np.asarray(adjacency.to_numpy() if hasattr(adjacency, "to_numpy") else adjacency) > 0
    if A.shape != (df.shape[1], df.shape[1]):
        raise ValueError(f"adjacency shape {A.shape} does not match the {df.shape[1]} columns of X")
    from .adjust import append_covariates

    Xc, zi = append_covariates(check_discrete_X(df), adjust_for)
    zs = [] if zi is None else [zi]
    n_states = infer_n_states(Xc)
    n = Xc.shape[0]
    rng = _default_rng(random_state)
    if method in ("block_conditional", "shift_conditional") and block_size is None:
        # since v0.6 the conservative rule of the interaction tests (largest circular Politis-White length over
        # the codes and |code - median|, capped at n/10): the median rule missed volatility clustering
        from .interaction import _default_block

        block_size = int(_default_block(df.to_numpy()))
    p = A.shape[0]
    todo = [(i, j) for i, j in combinations(range(p), 2) if pairs == "all" or A[i, j]]
    # one seed per pair, derived from the pair: a p-value does not depend on which other pairs are tested
    base = int(rng.integers(2**63))
    seeds = [np.random.SeedSequence([base, int(i), int(j)]) for i, j in todo]
    blk = int(block_size or 1)

    def one(task):
        (i, j), seed = task
        g = np.random.default_rng(seed)
        Si = [k for k in np.flatnonzero(A[i]) if k != j] + zs
        Sj = [k for k in np.flatnonzero(A[j]) if k != i] + zs
        t1, p1, _ = _directional_test(Xc, i, j, Si, n_states, method, n_perm, blk, g)
        t2, p2, _ = _directional_test(Xc, j, i, Sj, n_states, method, n_perm, blk, g)
        return {"u": names[i], "v": names[j], "is_edge": bool(A[i, j]), "stat_vu": t1, "p_vu": p1,
                "stat_uv": t2, "p_uv": p2, "lr_stat": 2 * n * max(t1, t2), "p_value": min(1.0, 2 * min(p1, p2))}

    rows = run_tasks(one, list(zip(todo, seeds)), n_jobs=n_jobs, progress=progress, desc="edge tests")
    cols = ["u", "v", "is_edge", "stat_vu", "p_vu", "stat_uv", "p_uv", "lr_stat", "p_value", "p_holm", "q_bh",
            "significant"]
    out = pd.DataFrame(rows, columns=cols[:9])
    min_q = min(1.0, 2.0 / (n_perm + 1) * max(len(out), 1))
    if len(out) and 2.0 / (n_perm + 1) * len(out) > alpha:
        import warnings

        warnings.warn(f"n_perm={n_perm} is too small for {len(out)} tests: the smallest attainable p-value is "
                      f"{2 / (n_perm + 1):.4f} and the multiplicity-adjusted values may never fall below "
                      f"alpha={alpha} after Holm (BH is less affected). Use n_perm >= "
                      f"{int(np.ceil(2 * len(out) / alpha))}.", UserWarning)
    if len(out):
        out["p_holm"] = holm(out["p_value"].to_numpy())
        out["q_bh"] = benjamini_hochberg(out["p_value"].to_numpy())
        out["significant"] = out["q_bh"] < alpha
    else:
        out = pd.DataFrame(columns=cols)
    out.attrs.update({"adjusted_for": getattr(adjust_for, "attrs", {}).get("adjust_for") if adjust_for is not None
                      else None})
    out.attrs.update({"method": method, "block_size": block_size, "n_perm": n_perm,
                      "min_attainable_p": 2.0 / (n_perm + 1), "bonferroni_floor": min_q})
    return out


# --------------------------------------------------------------------------- v0.4 names with formatted output
def alpha_of(attrs) -> float:
    return float(attrs.get("alpha", 0.05) or 0.05)


@dataclass(eq=False)
class EdgeTestResult(ReportMixin):
    """Output of :func:`test_edges`: the table of :func:`edge_permutation_test` with a formatted report."""

    table: pd.DataFrame

    def _build_report(self) -> Report:
        t, a = self.table, self.table.attrs
        r = Report("Edge permutation tests",
                   "H0: u and v are independent given the neighbours of v (each edge tested in both directions)")
        r.kv("method", a.get("method"))
        if a.get("adjusted_for"):
            r.kv("adjusted for", "; ".join(a["adjusted_for"]))
        r.kv("edges selected on", a.get("selected_on", "same data"))
        r.kv("block size", a.get("block_size"))
        r.kv("permutations", a.get("n_perm"))
        r.kv("smallest p possible", a.get("min_attainable_p"))
        r.kv("significant (BH 5%)", f"{int(t['significant'].sum()) if len(t) else 0} of {len(t)} pairs")
        r.section("Tests (sorted by p-value)")
        if len(t):
            show = t.sort_values("p_value").copy()
            pv = [format_pvalue(x, floor=a.get("min_attainable_p")) for x in show["p_value"]]
            if self._details:
                out = pd.DataFrame({"u": show["u"], "v": show["v"], "edge": show["is_edge"],
                                    "CMI v|u": show["stat_vu"], "CMI u|v": show["stat_uv"], "p-value": pv,
                                    "Holm": [format_pvalue(x) for x in show["p_holm"]],
                                    "BH q": [format_pvalue(x) for x in show["q_bh"]],
                                    "": [stars(x) for x in show["q_bh"]]})
            else:
                out = pd.DataFrame({"u": show["u"], "v": show["v"],
                                    "CMI": np.maximum(show["stat_vu"], show["stat_uv"]), "p-value": pv,
                                    "BH q": [format_pvalue(x) for x in show["q_bh"]],
                                    "": [stars(x) for x in show["q_bh"]]})
            r.table(out.reset_index(drop=True), col_floatfmt={"CMI v|u": ".4f", "CMI u|v": ".4f", "CMI": ".4f"},
                    max_rows=30)
            r.text("Signif. codes (BH q): *** 0.001  ** 0.01  * 0.05  . 0.1")
        m = a.get("method", "")
        how = {"block_conditional": "permutes u within strata of the neighbours in blocks of consecutive rows "
                                    "(keeps the time dependence)",
               "shift_conditional": "circularly shifts u within strata of the neighbours (keeps the time "
                                    "dependence)",
               "conditional": "permutes u within strata of the neighbours (rows assumed independent)",
               "crt": "re-draws u from its conditional distribution given the neighbours (conditional "
                      "randomisation; rows assumed independent)"}.get(m, "permutes u within strata of the neighbours")
        floor = a.get("min_attainable_p")
        if self._details and floor and len(t) and floor * len(t) > alpha_of(a):  # Holm floor = m x smallest p
            r.warning(f"with {a.get('n_perm')} permutations the smallest p-value is {floor:.4f}; after Holm over "
                      f"{len(t)} tests it cannot go below {min(1, floor * len(t)):.3f}. Increase n_perm to at least "
                      f"{int(np.ceil(2 * len(t) / alpha_of(a)))} for Holm to be able to reject.")
        selective = a.get("selected_on") == "same data"
        r.reading("CMI is the conditional mutual information (nats) between u and v given the other neighbours "
                  "(the larger of the two directions); "
                  f"the test {how}, and takes twice the smaller of the two directional p-values (Bonferroni). "
                  "BH q controls the false discovery rate"
                  + (" and Holm the family-wise error. " if self._details else
                     " (report(details=True) adds both directions and Holm). ")
                  + ("These edges were selected on the same data, so the tests are optimistic (post-selection): "
                     "use test_edges(split=True) to select on one half and test on the other."
                     if selective else f"The graph was estimated on {a.get('selected_on')} of the rows and its "
                                      "edges tested on the other half (honest tests; a missing edge may "
                                      "just mean that half the data had too little power)."))
        return r

    def plot(self, kind: str = "diagnostics", **kwargs):
        """Four diagnostic panels; ``kind="effects"`` draws only the effect sizes."""
        if kind == "effects":
            from .plotting import plot_edge_tests

            return plot_edge_tests(self, **kwargs).figure
        from .figures import edge_tests_figure

        return edge_tests_figure(self)


def test_edges(X, adjacency, n_perm: int = 999, method: str = "block_conditional", block_size=None,
               pairs: str = "edges", alpha: float = 0.05, random_state=None,
               selected_on: str = "same data", n_jobs: Optional[int] = None,
               progress: Optional[bool] = None, adjust_for=None) -> EdgeTestResult:
    """Permutation tests for the edges (formatted version of :func:`edge_permutation_test`).

    ``selected_on`` only labels the report (``"same data"`` warns that the tests are post-selection).
    """
    t = edge_permutation_test(X, adjacency, n_perm, method, block_size, pairs, alpha, random_state,
                              n_jobs=n_jobs, progress=progress, adjust_for=adjust_for)
    t.attrs.update({"selected_on": selected_on, "alpha": alpha})
    return EdgeTestResult(t)


test_edges.__test__ = False  # not a pytest test

#: v0.4 name of :func:`graph_bootstrap`
bootstrap_graph = graph_bootstrap


@dataclass(eq=False)
class ConvergenceResult(ReportMixin):
    """Output of :func:`convergence_curve`: Jaccard with the full-data graph against the sub-sample size."""

    table: pd.DataFrame
    sampling: str = "window"

    def curve(self) -> pd.DataFrame:
        g = self.table.groupby("m")
        out = pd.DataFrame({"mean_jaccard": g["jaccard_full"].mean(), "sd": g["jaccard_full"].std(),
                            "mean_edges": g["n_edges"].mean()})
        if "jaccard_truth" in self.table:
            out["jaccard_truth"] = g["jaccard_truth"].mean()
            out["P(exact)"] = g["exact_truth"].mean()
        return out.reset_index()

    def _build_report(self) -> Report:
        c = self.curve()
        r = Report("Convergence of the graph with the sample size",
                   "graphs estimated on sub-samples of m observations vs the full-data graph")
        r.kv("sampling", "contiguous windows (keeps time order)" if self.sampling == "window" else "random rows")
        r.kv("replicates per size", int(self.table.groupby("m").size().iloc[0]))
        r.section("Curve")
        r.table(c)
        r.reading("if the mean Jaccard increases towards 1 and its spread shrinks as m grows, the estimate is "
                  "stabilising: the full sample is large enough for this graph. A curve that is still rising at "
                  "the largest m suggests that more data would still change the graph.")
        return r

    def plot(self, ax=None, label=None, kind: str = "diagnostics"):
        """Four diagnostic panels; with ``ax`` (or ``kind="curve"``) only the Jaccard curve, e.g. to overlay
        several curves on one axis."""
        if ax is not None or kind == "curve":
            from .plotting import plot_convergence

            out = plot_convergence(self.table, ax=ax, label=label)
            return getattr(out, "figure", out)
        from .figures import convergence_figure

        return convergence_figure(self)


def convergence_curve(estimator, X, sizes=None, n_rep: int = 20, sampling: str = "window", true_adjacency=None,
                      random_state=None, n_jobs: Optional[int] = None,
                      progress: Optional[bool] = None) -> ConvergenceResult:
    """Formatted version of :func:`graph_convergence`."""
    return ConvergenceResult(graph_convergence(estimator, X, sizes, n_rep, sampling, true_adjacency, random_state,
                                               n_jobs=n_jobs, progress=progress), sampling)

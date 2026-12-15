"""Interaction tests for single edges, with the marginal distributions held fixed.

In a pairwise Markov random field the dependence between two neighbours ``u`` and ``v``
is carried by an *interaction parameter*: given the other neighbours ``S`` of the pair,

    log P(u = a, v = b | S = s) = alpha_s(a) + beta_s(b) + lambda(a, b) + const_s,

where ``alpha_s`` and ``beta_s`` describe how ``u`` and ``v`` depend on ``S`` (and their
marginal levels), and ``lambda`` is the same in every stratum ``s`` (the homogeneous
association, or no-three-factor-interaction, log-linear model [uS][vS][uv]; Bishop,
Fienberg & Holland, 1975; Agresti, 2013, ch. 9). With reference coding
(``lambda(0, .) = lambda(., 0) = 0``) the ``(K_u - 1)(K_v - 1)`` free values are
conditional log odds ratios; for two binary variables ``lambda`` is *the* conditional
log odds ratio of the edge (for the Ising/Potts model it is ``2 J_uv``).

Two questions are answered:

**Is the interaction different from zero?** (:func:`test_interaction`) Likelihood-ratio
statistic ``G^2 = 2 n I(u; v | S)`` of [uS][vS] against [uS][vS][uv], chi-square with
``(K_u-1)(K_v-1)`` degrees of freedom for independent rows; for time series a block
permutation of ``u`` inside the strata of ``S`` keeps the serial dependence and gives a
valid p-value. The estimate of ``lambda`` comes with a block-bootstrap confidence interval.

**Did the interaction change between periods?** (:func:`test_dependence_change`) The
marginal distributions, and the way ``u`` and ``v`` depend on ``S``, may change freely
between periods (nuisance terms ``[uSG][vSG]``); only ``lambda`` is compared::

    H0: lambda^(1) = ... = lambda^(G)        vs        H1: lambda^(g) free.

The Wald statistic uses block-bootstrap covariances estimated inside each period, so it
is valid for serially dependent rows (weak dependence, blocks longer than the memory):

    W = sum_g (lambda_g - lambda_bar)' V_g^{-1} (lambda_g - lambda_bar),
    lambda_bar = (sum_g V_g^{-1})^{-1} sum_g V_g^{-1} lambda_g,    W ~ chi^2((G-1) d).

The likelihood-ratio statistic of [uSG][vSG][uv] against [uSG][vSG][uvG] (fitted by
iterative proportional fitting) is also reported; it is exact asymptotically only for
independent rows. This version of the graph-change test targets a change of *dependence*:
when S contains every neighbour of u and v and each period is homogeneous, a change of the
marginals alone (e.g. one variable becoming more often "high") leaves ``lambda`` and the test
unaffected, whereas it can change the estimated graphs and the W statistic of Cerqueira et
al. (2017). An edge missed by the graph, or a split that mixes regimes, can carry a marginal
change into ``lambda``; ``conditioning="all"`` is a sensitivity check for the first.

lambda is estimated by Mantel-Haenszel (no pseudo-counts); edges whose Mantel-Haenszel sums
have fewer than ``min_mass`` effective counts in some period are reported as not estimable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from ._parallel import default_rng as _default_rng
from ._parallel import resolve_random_state as _resolve_rs
from ._parallel import run_tasks
from ._report import Report, ReportMixin, format_pvalue, stars
from ._utils import check_discrete_X, infer_n_states


# --------------------------------------------------------------------------- tables and log-linear fits
def _strata(X: np.ndarray, S: Sequence[int], n_states: np.ndarray) -> np.ndarray:
    if len(S) == 0:
        return np.zeros(X.shape[0], dtype=np.int64)
    w = np.concatenate(([1], np.cumprod(n_states[list(S)][:-1]))).astype(np.int64)
    code = X[:, list(S)] @ w
    return np.unique(code, return_inverse=True)[1].astype(np.int64)


def _table(xu, xv, s, ku, kv, ns) -> np.ndarray:
    """Counts n[u, v, s]."""
    return np.bincount((xu * kv + xv) * ns + s, minlength=ku * kv * ns).reshape(ku, kv, ns).astype(float)


def _ipf_homogeneous(n: np.ndarray, tol: float = 1e-8, max_iter: int = 500) -> np.ndarray:
    """Fitted values of [uS][vS][uv] for a table n[u, v, s] (iterative proportional fitting)."""
    m = np.ones_like(n) * (n.sum() / n.size)
    us, vs, uv = n.sum(1), n.sum(0), n.sum(2)
    for _ in range(max_iter):
        old = m
        with np.errstate(divide="ignore", invalid="ignore"):
            m = m * np.nan_to_num(us / m.sum(1))[:, None, :]
            m = m * np.nan_to_num(vs / m.sum(0))[None, :, :]
            m = m * np.nan_to_num(uv / m.sum(2))[:, :, None]
        if np.max(np.abs(m - old)) < tol * max(1.0, n.sum()):
            break
    return m


def _ipf_homogeneous_batch(n: np.ndarray, tol: float = 1e-7, max_iter: int = 300) -> np.ndarray:
    """:func:`_ipf_homogeneous` for a stack of tables n[r, u, v, s]."""
    m = np.ones_like(n) * (n.sum((1, 2, 3), keepdims=True) / np.prod(n.shape[1:]))
    us, vs, uv = n.sum(2), n.sum(1), n.sum(3)
    scale = np.maximum(1.0, n.sum((1, 2, 3)).max())
    for _ in range(max_iter):
        old = m
        with np.errstate(divide="ignore", invalid="ignore"):
            m = m * np.nan_to_num(us / m.sum(2))[:, :, None, :]
            m = m * np.nan_to_num(vs / m.sum(1))[:, None, :, :]
            m = m * np.nan_to_num(uv / m.sum(3))[:, :, :, None]
        if np.max(np.abs(m - old)) < tol * scale:
            break
    return m


def _g2_interaction_batch(n: np.ndarray) -> np.ndarray:
    """Likelihood-ratio statistic of [uS][vS] against [uS][vS][uv] for each table of a stack n[r, u, v, s]."""
    m0 = n.sum(2, keepdims=True) * n.sum(1, keepdims=True) / np.maximum(n.sum((1, 2), keepdims=True), 1e-300)
    m1 = _ipf_homogeneous_batch(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(n > 0, n * (np.log(m1) - np.log(m0)), 0.0)
    return 2 * np.nansum(t, axis=(1, 2, 3))


def _perm_test_g2(xu, xv, s, ku, kv, ns, g2_obs, n_perm, block, rng, chunk: int = 128) -> float:
    """Permutation p-value of the homogeneous-association G2: u is permuted (in blocks) within strata of S."""
    from .inference import _permute_within_batch, _strata_order

    order = _strata_order(s)
    cells = ku * kv * ns
    null = np.empty(n_perm)
    for r0 in range(0, n_perm, chunk):
        R = min(chunk, n_perm - r0)
        U = _permute_within_batch(xu, s, order, rng, R, block)
        codes = ((U * kv + xv[None, :]) * ns + s[None, :]) + (np.arange(R) * cells)[:, None]
        tabs = np.bincount(codes.ravel(), minlength=R * cells).reshape(R, ku, kv, ns).astype(float)
        null[r0:r0 + R] = _g2_interaction_batch(tabs)
    return float((1 + np.sum(null >= g2_obs - 1e-9)) / (n_perm + 1))


def _ipf_change_h0(n: np.ndarray, tol: float = 1e-8, max_iter: int = 1000) -> np.ndarray:
    """Fitted values of [uSG][vSG][uv] for a table n[u, v, s, g]."""
    m = np.ones_like(n) * (n.sum() / n.size)
    usg, vsg, uv = n.sum(1), n.sum(0), n.sum((2, 3))
    for _ in range(max_iter):
        old = m
        with np.errstate(divide="ignore", invalid="ignore"):
            m = m * np.nan_to_num(usg / m.sum(1))[:, None, :, :]
            m = m * np.nan_to_num(vsg / m.sum(0))[None, :, :, :]
            m = m * np.nan_to_num(uv / m.sum((2, 3)))[:, :, None, None]
        if np.max(np.abs(m - old)) < tol * max(1.0, n.sum()):
            break
    return m


def _g2(n: np.ndarray, m: np.ndarray) -> float:
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(n > 0, n * np.log(n / m), 0.0)
    return float(2 * np.nansum(t))


def _lambda_from_fit(m: np.ndarray) -> np.ndarray:
    """Reference-coded interaction lambda[a, b] (a, b >= 1) of a fitted [uS][vS][uv] table.

    Under the model the log odds ratios are the same in every stratum; the count-weighted
    average over strata is used to remove numerical noise.
    """
    w = m.sum((0, 1))
    w = w / w.sum() if w.sum() > 0 else np.full_like(w, 1 / len(w))
    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.log(m)
        lam = L[1:, 1:, :] - L[1:, :1, :] - L[:1, 1:, :] + L[:1, :1, :]
    lam = np.where(np.isfinite(lam), lam, np.nan)
    return np.nansum(lam * w[None, None, :], axis=2).ravel()


def _lambda_mh(n: np.ndarray) -> np.ndarray:
    """Mantel-Haenszel estimate of the reference-coded log odds ratios from a table n[u, v, s].

    For each pair of states (a, b), a, b >= 1, the 2x2 sub-tables {0, a} x {0, b} of every stratum give
    ``OR_MH = sum_s n_ab n_00 / t_s  /  sum_s n_a0 n_0b / t_s`` with ``t_s`` the sub-table total. The
    estimator needs no pseudo-counts and stays consistent when the strata are many and sparse (the
    number of strata may grow with n), unlike the maximum likelihood estimate; it is the standard
    estimate of a common odds ratio (Mantel & Haenszel, 1959; Agresti, 2013, sec. 6.4).
    """
    ku, kv = n.shape[:2]
    out = []
    for a in range(1, ku):
        for b in range(1, kv):
            n11, n00, n10, n01 = n[a, b], n[0, 0], n[a, 0], n[0, b]
            t = n11 + n00 + n10 + n01
            ok = t > 0
            num = float(np.sum(n11[ok] * n00[ok] / t[ok]))
            den = float(np.sum(n10[ok] * n01[ok] / t[ok]))
            if num == 0 or den == 0:  # a zero sum: add half an observation to each, as a last resort
                num, den = num + 0.5, den + 0.5
            out.append(np.log(num / den))
    return np.asarray(out)


def _lambda(xu, xv, s, ku, kv, ns) -> np.ndarray:
    return _lambda_mh(_table(xu, xv, s, ku, kv, ns))


def _rbg_var(n11, n00, n10, n01) -> float:
    """Robins-Breslow-Greenland (1986) variance of the log Mantel-Haenszel odds ratio (inf if a sum is 0)."""
    t = n11 + n00 + n10 + n01
    ok = t > 0
    n11, n00, n10, n01, t = n11[ok], n00[ok], n10[ok], n01[ok], t[ok]
    P, Q, R, S = (n11 + n00) / t, (n10 + n01) / t, n11 * n00 / t, n10 * n01 / t
    Rs, Ss = R.sum(), S.sum()
    if Rs <= 0 or Ss <= 0:
        return float("inf")
    return float((P * R).sum() / (2 * Rs ** 2) + (P * S + Q * R).sum() / (2 * Rs * Ss) + (Q * S).sum() / (2 * Ss ** 2))


def _mh_mass_entries(n: np.ndarray) -> np.ndarray:
    """Effective number of observations behind each reference-coded log odds ratio (a, b).

    ``4 / Var_RBG(log OR_MH)``: for one 2x2 table with m observations in every cell the variance of the log
    odds ratio is 4/m, so this is the number of observations per cell of an equally precise balanced table.
    It is 0 when the concordant or the discordant configurations are never observed (log OR not estimable).
    """
    ku, kv = n.shape[:2]
    out = []
    for a in range(1, ku):
        for b in range(1, kv):
            v = _rbg_var(n[a, b], n[0, 0], n[a, 0], n[0, b])
            out.append(0.0 if not np.isfinite(v) or v <= 0 else 4.0 / v)
    return np.asarray(out)


def _mh_mass(n: np.ndarray) -> float:
    """Smallest effective count (:func:`_mh_mass_entries`) over the (a, b) sub-tables. Below a few counts
    the log odds ratio is not estimable (an interaction so strong, or a period so short, that the
    discordant configurations are almost never observed)."""
    e = _mh_mass_entries(n)
    return float(e.min()) if len(e) else float("inf")


def _block_indices(n: int, block: int, rng) -> np.ndarray:
    """Circular block bootstrap indices of length n."""
    block = max(int(block), 1)
    k = int(np.ceil(n / block))
    starts = rng.integers(0, n, k)
    return (starts[:, None] + np.arange(block)[None, :]).ravel()[:n] % n


def _default_block(X: np.ndarray) -> int:
    """Conservative block length for the circular block bootstrap: the largest Politis-White (circular) length over
    the columns, computed on the codes and
    on their distance from the median (volatility clustering), capped at n / 10.

    Too short blocks make bootstrap variances too small and the Wald test anti-conservative; too long blocks
    only cost a little efficiency, so the largest value is used.
    """
    from .diagnostics.temporal import optimal_block_length

    X = np.asarray(X)
    best = 1.0
    for c in range(X.shape[1]):
        x = X[:, c].astype(float)
        if np.ptp(x) == 0:
            continue
        for z in (x, np.abs(x - np.median(x))):
            if np.ptp(z) > 0:
                best = max(best, float(optimal_block_length(z)["circular"]))
    return int(max(1, min(round(best), X.shape[0] // 10)))


def _boot_cov(xu, xv, s, ku, kv, ns, n_boot, block, seed):
    rng = np.random.default_rng(seed)
    n = len(xu)
    lams = []
    for _ in range(n_boot):
        idx = _block_indices(n, block, rng)
        lams.append(_lambda(xu[idx], xv[idx], s[idx], ku, kv, ns))
    L = np.vstack(lams)
    return L, np.atleast_2d(np.cov(L, rowvar=False))


def _neighbour_set(A: np.ndarray, i: int, j: int) -> list:
    return sorted((set(np.flatnonzero(A[i])) | set(np.flatnonzero(A[j]))) - {i, j})


def _coded(X):
    from .api import _check_coded

    attrs = dict(getattr(X, "attrs", {}) or {})
    raw = pd.DataFrame(X).reset_index(drop=True).rename(columns=str)
    raw.attrs.update(attrs)
    df = _check_coded(raw)
    return df, check_discrete_X(df)


def _pos(names, x):
    if isinstance(x, (int, np.integer)) and str(x) not in names:
        if not 0 <= int(x) < len(names):
            raise ValueError(f"column position {x} out of range (0..{len(names) - 1})")
        return int(x)
    if str(x) not in names:
        raise ValueError(f"{x!r} is not a column of X; columns are: {', '.join(names)}")
    return names.index(str(x))


# --------------------------------------------------------------------------- single interaction
@dataclass(eq=False)
class InteractionTest(ReportMixin):
    """Output of :func:`test_interaction`."""

    u: str
    v: str
    conditioning: list
    lam: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray
    g2: float
    df: int
    p_chi2: float
    p_perm: float
    cmi: float
    n: int
    n_perm: int
    block: int
    states: tuple
    table: pd.DataFrame = field(repr=False, default=None)
    note: Optional[str] = None
    p_wald: float = float("nan")
    wald: float = float("nan")
    n_boot: int = 0
    ref_states: tuple = ()
    counts: Optional[np.ndarray] = field(default=None, repr=False)
    boot_lambda: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def p_value(self) -> float:
        """The p-value the report bases its conclusion on (see :attr:`p_value_source`)."""
        return {"permutation": self.p_perm, "bootstrap Wald": self.p_wald, "chi-square": self.p_chi2}[
            self.p_value_source]

    @property
    def p_value_source(self) -> str:
        """Time series (block > 1): the block-bootstrap Wald test, which held its size in the simulations
        of the efficacy report (the block permutation within strata was somewhat liberal). Independent rows:
        the permutation test, else the chi-square test."""
        if self.block > 1 and np.isfinite(self.p_wald):
            return "bootstrap Wald"
        if np.isfinite(self.p_perm):
            return "permutation"
        return "chi-square"

    def plot(self):
        """Four diagnostic panels: lambda with intervals, homogeneity across strata, bootstrap distribution,
        the three tests."""
        from .figures import interaction_figure

        return interaction_figure(self)

    def _build_report(self) -> Report:
        r = Report(f"Interaction test: {self.u} - {self.v}",
                   "H0: u and v are conditionally independent given S (lambda = 0), log-linear model [uS][vS][uv]")
        r.kv("conditioning set S", ", ".join(self.conditioning) if self.conditioning else "(none)")
        r.kv("observations", self.n)
        r.kv("states", f"{self.u}: {self.states[0]}, {self.v}: {self.states[1]}")
        dep = self.block > 1
        r.kv("rows treated as", f"serially dependent (bootstrap and permutation blocks of {self.block} rows)"
             if dep else "independent")
        r.section("Tests")
        perm = "block permutation" if dep else "permutation"
        tab = pd.DataFrame({
            "test": ["LR G2 (chi-square, indep. rows)", f"{perm} within S",
                     "Wald, bootstrap covariance"],
            "statistic": [self.g2, self.g2, self.wald], "df": [str(self.df), "-", str(self.df)],
            "p-value": [format_pvalue(self.p_chi2), format_pvalue(self.p_perm, self.n_perm),
                        format_pvalue(self.p_wald)],
            "": [stars(self.p_chi2), stars(self.p_perm), stars(self.p_wald)]})
        r.table(tab, col_floatfmt={"statistic": ".2f"})
        if self.note:
            r.warning(self.note)
        r.kv("conclusion based on", f"{self.p_value_source} (p {format_pvalue(self.p_value)})")
        r.kv("CMI (nats)", f"{self.cmi:.4f}")
        ref = (f"{self.u} = {self.ref_states[0]}, "
               f"{self.v} = {self.ref_states[1]}") if self.ref_states else "state 0"
        r.section(f"Interaction lambda (conditional log odds ratio; reference {ref})")
        r.table(self.table, col_floatfmt={"lambda": ".3f", "odds ratio": ".2f", "95% CI low": ".3f",
                                          "95% CI high": ".3f"})
        sig = self.p_value < 0.05
        txt = (f"lambda is the log odds ratio between {self.u} and {self.v} inside each stratum of S (the model "
               "takes it equal in every stratum, as in a pairwise MRF): lambda > 0 means the two tend to take the "
               "given states together, < 0 that they avoid each other, 0 no direct interaction. The interval is "
               f"lambda +- 1.96 standard errors from a {'circular block' if dep else 'row'} bootstrap "
               f"({self.n_boot} replicates). ")
        txt += (f"Using the {self.p_value_source} p-value, the interaction is significant: this edge carries "
                "dependence that the other neighbours do not explain." if sig else
                f"Using the {self.p_value_source} p-value, there is no evidence of a direct interaction once S is "
                "taken into account.")
        if dep:
            txt += (" The chi-square p-value assumes independent rows and is too small under serial dependence, and "
                    "the block permutation within strata can also be somewhat liberal; both are shown for "
                    "reference only.")
        r.reading(txt)
        return r


def test_interaction(X, u, v, conditioning=None, adjacency=None, n_perm: int = 999, n_boot: int = 200,
                     block_size: Optional[int] = None, random_state=None, adjust_for=None) -> InteractionTest:
    """Test and estimate the interaction of one pair ``u - v`` given a conditioning set.

    Three tests of lambda = 0 are reported: the likelihood ratio G2 (chi-square, valid for
    independent rows), the same G2 under a (block) permutation of ``u`` within the strata of S,
    and a Wald test with a block-bootstrap covariance. For time series the conclusion uses the
    bootstrap Wald test; for independent rows (``block_size=1``) the permutation test.

    Parameters
    ----------
    X : DataFrame of discrete states
    u, v : column names (or positions)
    conditioning : columns of S. Default: the neighbours of ``u`` and ``v`` in ``adjacency``
        (the estimated graph), which is the Markov blanket of the pair.
    adjacency : adjacency matrix (DataFrame) used for the default ``conditioning``
    n_perm : block permutations of ``u`` within the strata of S (0 to skip)
    n_boot : block-bootstrap replicates for the interval and the Wald test of lambda
    block_size : bootstrap block length (default: the largest Politis-White length over the columns;
        1 for independent rows), used by the bootstrap and by the permutations.
    adjust_for : covariates (discrete codes, one row per observation; e.g. ``GraphResult.covariates``) added
        to the strata of S: lambda is then the interaction beyond S and the covariates.
    """
    from .adjust import combine_covariates, strata_with

    df, Xc = _coded(X)
    zc = None if adjust_for is None else combine_covariates(pd.DataFrame(adjust_for))
    names = list(df.columns)
    i, j = _pos(names, u), _pos(names, v)
    if i == j:
        raise ValueError("u and v must be two different variables")
    if conditioning is None:
        if adjacency is None:
            S = [k for k in range(len(names)) if k not in (i, j)]
        else:
            A = adjacency.loc[names, names].to_numpy() if hasattr(adjacency, "loc") else np.asarray(adjacency)
            S = _neighbour_set(A > 0, i, j)
    else:
        S = [_pos(names, c) for c in conditioning]
        if i in S or j in S:
            raise ValueError("the conditioning set cannot contain u or v")
    ns_all = infer_n_states(Xc)
    s = strata_with(_strata(Xc, S, ns_all), zc)
    ns = int(s.max()) + 1
    ku, kv = int(ns_all[i]), int(ns_all[j])
    xu, xv = Xc[:, i], Xc[:, j]
    n = len(xu)
    tab = _table(xu, xv, s, ku, kv, ns)
    m0 = tab.sum(1, keepdims=True) * tab.sum(0, keepdims=True) / np.maximum(tab.sum((0, 1), keepdims=True), 1)
    g2 = _g2(tab, m0) - _g2(tab, _ipf_homogeneous(tab))
    cmi = _g2(tab, m0) / (2 * n)
    d = (ku - 1) * (kv - 1)
    p_chi2 = float(stats.chi2.sf(g2, d))
    block = int(block_size) if block_size else _default_block(Xc)
    rng = _default_rng(random_state)
    perm_block = block
    # share of the rows that can actually move: rows in strata of S with at least two blocks
    sizes = np.bincount(s, minlength=ns)
    movable = float(sizes[sizes >= 2 * perm_block].sum() / n)
    note = None
    if n_perm and movable >= 0.5:
        # the permuted statistic is the displayed one: the G2 of [uS][vS] against [uS][vS][uv]
        p_perm = _perm_test_g2(xu.astype(np.int64), xv.astype(np.int64), s, ku, kv, ns, g2, n_perm, perm_block, rng)
    else:
        p_perm = np.nan
        if n_perm:
            note = (f"only {movable:.0%} of the rows are in strata of S with two or more blocks of {perm_block} rows, "
                    "so a block permutation cannot shuffle the data and is not reported; the conclusion uses the "
                    "bootstrap Wald test instead.")
    lam = _lambda(xu, xv, s, ku, kv, ns)
    keep = _mh_mass_entries(tab) >= 2.0  # log odds ratios of configurations almost never seen are not estimable
    lam = np.where(keep, lam, np.nan)
    if n_boot and keep.any():
        L, V = _boot_cov(xu, xv, s, ku, kv, ns, n_boot, block, rng.integers(2**31 - 1))
        boot_lambda = L
        # normal interval with the bootstrap standard error (the percentile interval of the block bootstrap
        # under-covered in the simulations: resampled blocks shift the distribution of the estimate)
        se = np.where(keep, np.sqrt(np.clip(np.diag(V), 0, None)), np.nan)
        lo, hi = lam - 1.96 * se, lam + 1.96 * se
        Vk, lk = V[np.ix_(keep, keep)], lam[keep]
        Vr = Vk + 1e-12 * np.eye(len(lk))
        wald = float(lk @ np.linalg.pinv(Vr) @ lk)
        # degrees of freedom = rank of the bootstrap covariance (a singular V loses directions)
        p_wald = float(stats.chi2.sf(wald, max(1, int(np.linalg.matrix_rank(Vr, tol=1e-8 * np.trace(Vr) + 1e-15)))))
    else:
        lo = hi = np.full(d, np.nan)
        wald = p_wald = float("nan")
        boot_lambda = None
    if not keep.all():
        extra = (f"{int((~keep).sum())} of {d} log odds ratios are not estimable (configurations almost never "
                 "observed) and are left out of the Wald test.")
        note = extra if note is None else note + " " + extra
    lab = df.attrs.get("state_labels", {})

    def L(name, a):
        ll = lab.get(name)
        return ll[a] if ll and a < len(ll) else str(a)

    rows = [{f"{names[i]}": L(names[i], a), f"{names[j]}": L(names[j], b), "lambda": lam[k],
             "odds ratio": float(np.exp(lam[k])),
             "95% CI low": lo[k], "95% CI high": hi[k]}
            for k, (a, b) in enumerate((a, b) for a in range(1, ku) for b in range(1, kv))]
    S_names = [names[k] for k in S] + ([f"[covariates: {', '.join(map(str, pd.DataFrame(adjust_for).columns))}]"]
                                       if zc is not None else [])
    return InteractionTest(names[i], names[j], S_names, lam, lo, hi, g2, d, p_chi2, float(p_perm), cmi,
                           n, n_perm, block, (ku, kv), pd.DataFrame(rows), note, p_wald, wald, int(n_boot),
                           (L(names[i], 0), L(names[j], 0)), tab, boot_lambda)


test_interaction.__test__ = False


# --------------------------------------------------------------------------- change of interactions
@dataclass(eq=False)
class DependenceChangeTest(ReportMixin):
    """Output of :func:`test_dependence_change`."""

    table: pd.DataFrame
    groups: list
    group_sizes: dict
    n_boot: int
    block: int
    omnibus: dict
    marginal_shift: dict = field(default_factory=dict)
    conditioning: str = "neighbours"
    min_mass: float = 2.0

    def _build_report(self) -> Report:
        t = self.table
        r = Report("Dependence change test (marginals held fixed)",
                   "H0: the interaction lambda of each edge is the same in every period/group; marginals free")
        r.kv("periods / groups", ", ".join(f"{k}: {v} rows" for k, v in self.group_sizes.items()))
        r.kv("edges tested", len(t))
        r.kv("conditioning set S", "other neighbours of u and v" if self.conditioning == "neighbours" else
             "all other variables (sensitivity check)")
        r.kv("calibration", f"Wald test with block-bootstrap covariances ({self.n_boot} replicates, blocks of "
                            f"{self.block} rows, within each period)")
        if self.marginal_shift:
            r.kv("marginal shift (TV)", f"{self.marginal_shift['max_tv']:.3f} ({self.marginal_shift['variable']})"
                                            " - absorbed by the nuisance terms")
        o = self.omnibus
        r.kv("global test (Simes)", f"p {format_pvalue(o['p_value'])}  {stars(o['p_value'])}  (any edge changed?)")
        if self._details:
            r.kv("sum of Wald (descr.)", f"{o['stat']:.2f} on {o['df']} df (edges share variables: not a test)")
        r.kv("changed edges (BH 5%)", f"{int((t['q_bh'] < 0.05).sum()) if len(t) else 0} of {len(t)}")
        if len(t) and "estimable" in t and (~t["estimable"].astype(bool)).any():
            bad = t[~t["estimable"].astype(bool)]
            r.warning(f"{len(bad)} edge(s) not estimable (in some period every log odds ratio has a Mantel-Haenszel "
                      f"sum below {self.min_mass:g} effective counts: interaction too strong or period too short) "
                      "and not tested: "
                      + ", ".join(f"{u}-{v}" for u, v in zip(bad["u"], bad["v"])))
        if not len(t):
            r.text("no edges to test: the graph is empty.")
            return r
        r.section("Edges (sorted by p-value)")
        g = self.groups
        cols = ["u", "v"] + [f"lambda_{k}" for k in g] + ["wald", "df", "p_value", "q_bh"]
        if self._details:
            cols = cols[:-2] + ["p_lr_iid", "p_value", "q_bh"]
        t = t.sort_values("p_value", na_position="last")
        show = t[cols].copy()
        multi = (t["summary"] == "rms").to_numpy()
        show["v"] = [f"{v} (rms)" if m else v for v, m in zip(show["v"], multi)]
        show["wald"] = show["wald"].round(2)
        for c in ("p_value", "q_bh", "p_lr_iid"):
            if c in show:
                show[c] = [format_pvalue(x) for x in show[c]]
        show[""] = [stars(x) if np.isfinite(x) else "n.e." for x in t["q_bh"]]
        r.table(show.reset_index(drop=True), col_floatfmt={**{f"lambda_{k}": "+.3f" for k in g}, "wald": ".2f",
                                                          "df": ".0f"}, max_rows=25)
        r.text("Signif. codes (BH q): *** 0.001  ** 0.01  * 0.05  . 0.1")
        r.reading("lambda_<group> is the conditional log odds ratio of the edge in that period or group. For pairs "
                  "with more than two states (marked rms) there are (K_u-1)(K_v-1) log odds ratios; the table shows "
                  "their root mean square (a size, without sign) and the test uses all of them, so a pair can change "
                  "while its rms stays put (the full vectors are in table['all_lambda_<group>']). The marginal "
                  "distribution of every variable and its dependence on the other neighbours may change between "
                  "periods; only the interaction is compared. A significant edge changed its dependence, not "
                  "only its frequency of states, PROVIDED that (i) the conditioning set S contains every neighbour "
                  "of u and v (an edge missed by the graph can carry a marginal change into lambda), (ii) each "
                  "period is homogeneous (a split that does not fall where the change happens mixes regimes) and "
                  "(iii) the periods are long enough for the strata of S. The global test is Simes' test on the "
                  "edge p-values (valid when the edge statistics are positively dependent)."
                  + ("" if self._details else " report(details=True) adds the likelihood-ratio p-value that "
                     "assumes independent rows."))
        return r

    def plot(self, top: int = 15, kind: str = "diagnostics"):
        """Four diagnostic panels (``kind="diagnostics"``) or only the interactions by period (``"forest"``)."""
        if kind == "forest":
            from .plotting import plot_dependence_change

            return plot_dependence_change(self, top=top)
        from .figures import dependence_change_figure

        return dependence_change_figure(self, top=top)


def _split_groups(n: int, split, groups, labels):
    if groups is not None:
        g = np.asarray(groups, dtype=object)
        if len(g) != n:
            raise ValueError("groups must have one entry per row")
        if pd.isna(pd.Series(g)).any():
            raise ValueError("groups contains missing values; drop those rows first")
        return g.astype(str)
    if split is None:
        raise ValueError("give split (a row, a fraction or a label such as a date) or groups")
    from .api import split_position

    pos = split_position(n, split, labels)
    return np.where(np.arange(n) < pos, "before", "after")


def test_dependence_change(X, split=None, groups=None, labels=None, adjacency=None, edges=None,
                           n_boot: int = 300, block_size: Optional[int] = None, random_state=None,
                           conditioning: str = "neighbours", min_mass: float = 2.0,
                           n_jobs: Optional[int] = None, progress: Optional[bool] = None,
                           adjust_for=None) -> DependenceChangeTest:
    """Test, edge by edge, whether the interaction changed between periods, with marginals held fixed.

    Parameters
    ----------
    X : DataFrame of discrete states (rows in time order)
    split : row position, fraction in (0, 1), or a value of ``labels`` (e.g. a date):
        rows before it form the period "before", the others "after"
    groups : alternatively, one period label per row (two or more periods)
    adjacency : graph whose edges are tested and whose neighbourhoods give the conditioning
        sets (default: the graph estimated on all rows with :func:`tangara.fit_graph`; graphs
        selected period by period would favour edges that look different, and inflate the size)
    edges : optional list of pairs to test (default: every edge of ``adjacency``)
    n_boot : block-bootstrap replicates for the covariance of lambda in each period
    block_size : block length (default: the largest Politis-White length over the columns and
        over the periods, computed inside each period so that the change itself does not lengthen it)
    conditioning : ``"neighbours"`` (default): S = the other neighbours of u and v in ``adjacency``;
        ``"all"``: S = every other variable. Use ``"all"`` as a sensitivity check when edges may be
        missing from the graph (it needs long periods: the strata of S multiply).
    min_mass : a log odds ratio (a, b) of an edge is used only if its Mantel-Haenszel sums have at least
        this many effective counts in every period (configurations almost never seen are dropped, and the
        degrees of freedom reduced); an edge with no usable entry is reported as not estimable.

    Notes
    -----
    The test isolates a change of dependence from a change of marginals only when the conditioning
    set contains all the neighbours of u and v, each period is homogeneous and the strata of S
    are not too sparse. lambda is estimated by Mantel-Haenszel (no pseudo-counts), which stays
    consistent with many sparse strata, so unequal period lengths do not bias the comparison.

    ``adjust_for`` : covariates (discrete codes, one row per observation) added to every S.
    """
    from .adjust import combine_covariates, strata_with

    df, Xc = _coded(X)
    zc = None if adjust_for is None else combine_covariates(pd.DataFrame(adjust_for))
    names = list(df.columns)
    n = len(df)
    g_arr = _split_groups(n, split, groups, labels)
    levels = list(dict.fromkeys(g_arr.tolist()))
    if len(levels) < 2:
        raise ValueError("need at least two periods/groups")
    small = {str(gv): int((g_arr == gv).sum()) for gv in levels if (g_arr == gv).sum() < 30}
    if small:
        raise ValueError(f"each period/group needs at least 30 rows; too small: {small}")
    if adjacency is None:
        from .api import fit_graph

        A = fit_graph(df, adjust_for=None if adjust_for is None else pd.DataFrame(adjust_for).assign()
                      ).adjacency.loc[names, names].to_numpy().astype(int)
    elif hasattr(adjacency, "loc"):
        missing = [c for c in names if c not in adjacency.index]
        if missing:
            raise ValueError(f"adjacency lacks the columns {missing}")
        A = (adjacency.loc[names, names].to_numpy() > 0).astype(int)
    else:
        A = (np.asarray(adjacency) > 0).astype(int)
        if A.shape != (len(names), len(names)):
            raise ValueError(f"adjacency has shape {A.shape}; X has {len(names)} columns (same order expected)")
    pairs = [(i, j) for i, j in combinations(range(len(names)), 2) if A[i, j]] if edges is None else \
        [(_pos(names, a), _pos(names, b)) for a, b in edges]
    if any(i == j for i, j in pairs):
        raise ValueError("an edge must join two different variables")
    ns_all = infer_n_states(Xc)
    idx_g = [np.flatnonzero(g_arr == gv) for gv in levels]
    block = int(block_size) if block_size else max(_default_block(Xc[ix]) for ix in idx_g)
    # one seed per pair, derived from the pair itself: the result of an edge does not depend on which other
    # edges are tested
    if conditioning not in ("neighbours", "all"):
        raise ValueError("conditioning must be 'neighbours' or 'all'")
    if isinstance(random_state, np.random.SeedSequence):
        base_entropy = random_state.entropy
    elif isinstance(random_state, np.random.Generator):
        base_entropy = int(random_state.integers(2**63))
    else:
        base_entropy = np.random.SeedSequence(_resolve_rs(random_state)).entropy
    seeds = [np.random.SeedSequence([base_entropy, min(i, j), max(i, j)]) for i, j in pairs]

    def one(task):
        (i, j), seed = task
        S = _neighbour_set(A > 0, i, j) if conditioning == "neighbours" else \
            [k for k in range(len(names)) if k not in (i, j)]
        s = strata_with(_strata(Xc, S, ns_all), zc)
        ns = int(s.max()) + 1
        ku, kv = int(ns_all[i]), int(ns_all[j])
        d = (ku - 1) * (kv - 1)
        lams, covs, tabs, boots = [], [], [], []
        child = seed.spawn(len(idx_g))
        for ix, cs in zip(idx_g, child):
            xu, xv, ss = Xc[ix, i], Xc[ix, j], s[ix]
            lams.append(_lambda(xu, xv, ss, ku, kv, ns))
            Lb, V = _boot_cov(xu, xv, ss, ku, kv, ns, n_boot, block, cs)
            boots.append(Lb)
            covs.append(V + 1e-9 * np.eye(d))
            tabs.append(_table(xu, xv, ss, ku, kv, ns))
        # entries (a, b) estimable in every period; the others (a configuration almost never seen) are dropped
        masses = np.vstack([_mh_mass_entries(t_) for t_ in tabs]).min(axis=0)
        keep = masses >= min_mass
        mass = float(masses.max()) if len(masses) else 0.0
        if not keep.any():
            row = {"u": names[i], "v": names[j], "conditioning": ", ".join(names[k] for k in S),
                   "summary": "lambda" if d == 1 else "rms", "wald": np.nan, "df": 0,
                   "p_value": np.nan, "lr": np.nan, "p_lr_iid": np.nan, "estimable": False, "mh_mass": mass,
                   "entries_used": 0}
            for gv, lk in zip(levels, lams):
                row[f"lambda_{gv}"], row[f"se_{gv}"] = np.nan, np.nan
                row[f"all_lambda_{gv}"] = [float(x) for x in lk]
            return row
        lams_k = [lk[keep] for lk in lams]
        covs_k = [V[np.ix_(keep, keep)] for V in covs]
        boots_k = [Lb[:, keep] for Lb in boots]
        dk = int(keep.sum())
        P = [np.linalg.pinv(V) for V in covs_k]
        lam_bar = np.linalg.solve(sum(P), sum(Pk @ lk for Pk, lk in zip(P, lams_k)))
        wald = float(sum((lk - lam_bar) @ Pk @ (lk - lam_bar) for lk, Pk in zip(lams_k, P)))
        dfw = dk * (len(idx_g) - 1)
        n4 = np.stack(tabs, axis=3)
        lr = _g2(n4, _ipf_change_h0(n4)) - sum(_g2(t, _ipf_homogeneous(t)) for t in tabs)
        row = {"u": names[i], "v": names[j], "conditioning": ", ".join(names[k] for k in S),
               "summary": "lambda" if d == 1 else "rms"}
        for gv, lk, V, Lb, full in zip(levels, lams_k, covs_k, boots_k, lams):
            # one number per period for tables and plots: lambda itself for binary pairs, the root mean square of
            # the log odds ratios used otherwise (the test always uses all of them)
            if dk == 1 and d == 1:
                row[f"lambda_{gv}"], row[f"se_{gv}"] = float(lk[0]), float(np.sqrt(V[0, 0]))
            else:
                row[f"lambda_{gv}"] = float(np.sqrt(np.mean(lk ** 2)))
                row[f"se_{gv}"] = float(np.nanstd(np.sqrt(np.mean(Lb ** 2, axis=1)), ddof=1))
            row[f"all_lambda_{gv}"] = [float(x) for x in full]
        row.update({"wald": wald, "df": dfw, "p_value": float(stats.chi2.sf(wald, dfw)), "lr": float(max(lr, 0.0)),
                    "p_lr_iid": float(stats.chi2.sf(max(lr, 0.0), d * (len(idx_g) - 1))),
                    "estimable": True, "mh_mass": mass, "entries_used": dk})
        return row

    rows = run_tasks(one, list(zip(pairs, seeds)), n_jobs=n_jobs, progress=progress, desc="interaction change")
    from .inference import benjamini_hochberg

    t = pd.DataFrame(rows)
    if len(t):
        t["q_bh"] = np.nan
        ok = t["p_value"].notna().to_numpy()
        if ok.any():
            t.loc[ok, "q_bh"] = benjamini_hochberg(t.loc[ok, "p_value"].to_numpy())
        stat, dft = float(t["wald"].sum()), int(t.loc[ok, "df"].sum())
        # Simes' global test = the smallest BH q-value
        omni = {"stat": stat, "df": dft, "p_value": float(t["q_bh"].min()) if ok.any() else float("nan"),
                "method": "Simes"}
    else:
        t["q_bh"] = []
        omni = {"stat": 0.0, "df": 0, "p_value": 1.0}
    # marginal shift, for the record (it is absorbed by the nuisance terms)
    tv, var, per = 0.0, None, {}
    for c, col in enumerate(names):
        K = int(ns_all[c])
        dist = [np.bincount(Xc[ix, c], minlength=K) / max(len(ix), 1) for ix in idx_g]
        d_ = max(0.5 * np.abs(a - b).sum() for a, b in combinations(dist, 2))
        per[col] = float(d_)
        if d_ > tv:
            tv, var = float(d_), col
    return DependenceChangeTest(t, [str(x) for x in levels], {str(gv): int(len(ix)) for gv, ix in zip(levels, idx_g)},
                                n_boot, block, omni, {"max_tv": tv, "variable": var, "per_variable": per}, conditioning,
                                min_mass)


test_dependence_change.__test__ = False

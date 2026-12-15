"""Greedy neighbourhood selection by conditional influence (Bresler, 2015),
in the finite-alphabet adaptation of Carvalho (2023, R package *mrfse*).

At each step the candidate ``i`` that maximises

    Delta(i | S) = sum_{x_S, x_i} N(x_S, x_i) / n * KL( P(y | x_S, x_i) || P(y | x_S) )

is added to ``S`` while ``Delta >= tau`` (pseudo-neighbourhood phase); then
every ``i`` in ``S`` with ``Delta(i | S \\ {i}) < tau`` is removed (pruning).

``Delta(i | S)`` is exactly the empirical conditional mutual information
``I(y; x_i | x_S)`` in nats, which this module computes directly from counts.
"""

from __future__ import annotations

from typing import List, Union

import numpy as np
import pandas as pd

from ._core import encode_configurations, n_configurations
from .model import ThresholdLike, _EmpiricalConditionalBase


def conditional_influence(X: np.ndarray, y: np.ndarray, i: int, S: List[int], n_states: np.ndarray,
                          n_classes: int, alpha: float = 0.0) -> float:
    """``Delta(i | S)`` = empirical ``I(y; x_i | x_S)`` (nats), from counts.

    With ``alpha > 0`` the conditional distributions are Laplace-smoothed
    before the KL divergence is taken.
    """
    n = len(y)
    m_s = n_configurations(S, n_states)
    a_i = int(n_states[i])
    cfg_s = encode_configurations(X, S, n_states, check=False)
    flat = (cfg_s * a_i + X[:, i]) * n_classes + y
    joint = np.bincount(flat, minlength=m_s * a_i * n_classes).reshape(m_s, a_i, n_classes).astype(float)
    n_si = joint.sum(axis=2, keepdims=True)              # N(x_S, x_i)
    n_s_y = joint.sum(axis=1, keepdims=True)             # N(x_S, y)
    n_s = n_s_y.sum(axis=2, keepdims=True)               # N(x_S)
    with np.errstate(divide="ignore", invalid="ignore"):
        p_full = (joint + alpha) / (n_si + n_classes * alpha)
        p_red = (n_s_y + alpha) / (n_s + n_classes * alpha)
        term = np.where(p_full > 0, p_full * np.log(p_full / p_red), 0.0)
    kl = np.nansum(term, axis=2, keepdims=True)
    return float(np.sum(n_si / n * kl))


def integrated_autocorrelation_time(y, c: float = 5.0) -> float:
    """``tau_int = 1 + 2 sum_{k=1}^{W} rho(k)`` with Sokal's window ``W = min{k : k >= c tau_int(k)}``.

    ``n / tau_int`` is the effective number of independent observations for
    the sample mean of a stationary series (Sokal, 1997; Geyer, 1992).
    """
    from .diagnostics.autocorrelation import acf

    y = np.asarray(y, dtype=float)
    r = acf(y, max_lag=min(len(y) // 4, 1000))
    tau = 1.0
    for k in range(1, len(r)):
        tau += 2 * r[k]
        if k >= c * tau:
            break
    return float(max(tau, 1.0))


class GreedyInfluenceSelector(_EmpiricalConditionalBase):
    """Greedy (Bresler-type) neighbourhood selection with KL conditional influence.

    Parameters
    ----------
    tau : float, "auto" or "chi2", default="auto"
        Threshold on the conditional influence.

        * ``"auto"``: ``tau_scale * log(n) / n`` (the mrfse simulations use
          ``tau_scale = 10`` for non-binary alphabets);
        * ``"chi2"``: adaptive threshold ``chi2_{1-level}(df) / (2 n)`` with
          ``df = (K - 1)(A_i - 1)|configs(S)|``. Under conditional
          independence ``2 n I(y; x_i | x_S)`` is asymptotically chi-square
          with ``df`` degrees of freedom, so this corrects the upward bias of
          the plug-in estimate, which grows with the size of ``S``;
        * a float: fixed threshold.
    tau_scale : float, default=10.0
    level : float, default=0.01
        Significance level for ``tau="chi2"``.
    n_effective : None, "auto" or float, default="auto"
        Sample size used in the chi-square threshold. The asymptotic
        ``chi2(df)`` law of ``2 n I`` assumes independent observations; with
        serial dependence the effective sample size is smaller and the test
        becomes anti-conservative (spurious edges). ``"auto"`` uses
        ``n_eff = n / tau_int`` with the integrated autocorrelation time
        ``tau_int = 1 + 2 sum_k rho(k)`` of the target (Sokal's adaptive
        window, ``k <= 5 tau_int``); ``None`` uses ``n``.
    max_degree : int, default=5
        Maximum size of the pseudo-neighbourhood.
    prune : bool, default=True
    alpha : float, default=1.0
        Laplace smoothing of the *final* conditional model ``P(y | x_W)``.
    alpha_influence : float, default=0.0
        Smoothing used inside the influence measure (0 = plain MLE, as in mrfse).
    unseen, threshold : as in :class:`~tangara.EmpiricalConditionalModel`.

    Attributes
    ----------
    neighbors_ : selected neighbourhood (after pruning)
    pseudo_neighbors_ : neighbourhood before pruning
    history_ : DataFrame of the greedy steps (added variable and its influence)
    tau_ : threshold actually used
    """

    def __init__(self, tau: Union[float, str] = "chi2", tau_scale: float = 10.0, level: float = 0.01,
                 n_effective="auto", max_degree: int = 5,
                 prune: bool = True, alpha: float = 1.0, alpha_influence: float = 0.0,
                 unseen: str = "laplace", threshold: ThresholdLike = 0.5):
        self.tau = tau
        self.tau_scale = tau_scale
        self.level = level
        self.n_effective = n_effective
        self.max_degree = max_degree
        self.prune = prune
        self.alpha = alpha
        self.alpha_influence = alpha_influence
        self.unseen = unseen
        self.threshold = threshold

    def fit(self, X, y):
        Xc, y_codes = self._prepare_fit(X, y)
        n, p = Xc.shape
        K = len(self.classes_)
        if self.tau == "auto":
            self.tau_ = self.tau_scale * np.log(n) / n
        elif self.tau == "chi2":
            self.tau_ = "chi2"
        else:
            self.tau_ = float(self.tau)

        if self.n_effective == "auto":
            self.tau_int_ = integrated_autocorrelation_time(y_codes)
            self.n_effective_ = n / self.tau_int_
        elif self.n_effective is None:
            self.tau_int_, self.n_effective_ = 1.0, float(n)
        else:
            self.n_effective_ = float(self.n_effective)
            self.tau_int_ = n / self.n_effective_

        def thr(i, S_):
            if self.tau_ != "chi2":
                return self.tau_
            from scipy.stats import chi2

            df = (K - 1) * (int(self.n_states_[i]) - 1) * n_configurations(S_, self.n_states_)
            return float(chi2.ppf(1 - self.level, df) / (2 * self.n_effective_))

        S: List[int] = []
        hist = []
        while len(S) < self.max_degree:
            rest = [j for j in range(p) if j not in S]
            if not rest:
                break
            deltas = np.array([conditional_influence(Xc, y_codes, j, S, self.n_states_, K, self.alpha_influence)
                               for j in rest])
            thrs = np.array([thr(j, S) for j in rest])
            b = int(np.argmax(deltas - thrs))
            ok = bool(deltas[b] >= thrs[b])
            hist.append({"step": len(S) + 1, "candidate": rest[b], "influence": float(deltas[b]),
                         "threshold": float(thrs[b]), "added": ok})
            if not ok:
                break
            S.append(rest[b])
        self.pseudo_neighbors_ = np.asarray(S, dtype=np.int64)
        kept = S
        self.pruning_ = []
        if self.prune and S:
            kept = []
            for i in S:
                rest_S = [j for j in S if j != i]
                d = conditional_influence(Xc, y_codes, i, rest_S, self.n_states_, K, self.alpha_influence)
                t = thr(i, rest_S)
                self.pruning_.append({"variable": i, "influence_given_rest": d, "threshold": t, "kept": bool(d >= t)})
                if d >= t:
                    kept.append(i)
        self.history_ = pd.DataFrame(hist)
        self.neighbors_ = np.asarray(kept, dtype=np.int64)
        self.k_ = len(kept)
        self._fit_table(Xc, y_codes)
        return self


# Backward-compatible aliases (names used up to v0.3).
KLGreedySelector = GreedyInfluenceSelector

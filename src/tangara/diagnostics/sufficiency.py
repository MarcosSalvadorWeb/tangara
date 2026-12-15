"""Is the selected neighbourhood *sufficient*?

If ``W`` is the Markov neighbourhood of ``y`` then ``y`` is conditionally
independent of every other variable given ``x_W``: a model that sees all
variables should not predict ``y`` better than a model restricted to ``W``.
This module compares the two out of sample, on a chronological hold-out.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .._parallel import default_rng as _default_rng
from .._utils import resolve_columns
from ..model import EmpiricalConditionalModel

_EPS = 1e-8


@dataclass
class SufficiencyResult:
    """Output of :func:`neighborhood_sufficiency`.

    Attributes
    ----------
    summary : dict
        ``logloss_full``, ``logloss_neighborhood``, ``logloss_null`` (marginal
        model), ``delta_logloss`` (neighbourhood - full; ~0 or negative
        supports sufficiency), ``information_retained`` (share of the full
        model's improvement over the null captured by the neighbourhood; values
        above 1 mean the neighbourhood model beats the full model),
        ``mean_kl`` (average KL(full || neighbourhood)), ``lr_statistic``
        (``2 * sum(log p_full - log p_neigh)``), accuracies, and the random-
        neighbourhood comparison when requested.
    pointwise : DataFrame
        Per-observation log-probabilities, KL and log-likelihood ratio.
    residual_dependence : DataFrame
        Spearman correlation between each variable outside ``W`` and the
        residual ``1{y=c} - p_neigh(c)`` (for binary targets, ``c = 1``),
        strongest first. Large values point to variables the neighbourhood
        misses.
    random_logloss : ndarray or None
        Held-out log-loss of random neighbourhoods of the same size.
    """

    summary: dict
    pointwise: pd.DataFrame
    residual_dependence: pd.DataFrame
    random_logloss: Optional[np.ndarray] = None


def _default_full_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def _proba(model, X, classes):
    p = model.predict_proba(X)
    cols = list(getattr(model, "classes_", classes))
    out = np.full((len(X), len(classes)), _EPS)
    for j, c in enumerate(cols):
        out[:, list(classes).index(c)] = p[:, j]
    out = np.clip(out, _EPS, 1.0)
    return out / out.sum(axis=1, keepdims=True)


def neighborhood_sufficiency(
    X,
    y,
    neighbors: Sequence,
    *,
    neighborhood_model: str = "empirical",
    full_model=None,
    train_size: float = 0.7,
    gap: int = 0,
    alpha: float = 1.0,
    n_random: int = 0,
    random_state=None,
) -> SufficiencyResult:
    """Compare a model on ``x_W`` with a model on all variables.

    Parameters
    ----------
    neighbors : sequence of names or indices
    neighborhood_model : {"empirical", "logistic"}, default="empirical"
        ``"empirical"`` uses :class:`~tangara.EmpiricalConditionalModel`
        (the MRF itself); ``"logistic"`` matches the full model's family, which
        isolates the effect of dropping variables.
    full_model : sklearn classifier, optional
        Defaults to standardised logistic regression.
    train_size, gap : chronological hold-out split.
    n_random : int, default=0
        Also evaluate this many random neighbourhoods of the same size
        (same model family as ``neighborhood_model``) and report the share
        that beat ``W``.
    """
    Xf = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
    Xf = Xf.copy()
    Xf.columns = [str(c) for c in Xf.columns]
    names = np.asarray(Xf.columns, dtype=object)
    ya = np.asarray(y).ravel()
    nb_idx = resolve_columns(list(neighbors), names, Xf.shape[1])
    nb_cols = [names[j] for j in nb_idx]
    cut = int(len(ya) * train_size)
    if cut < 2 or cut + gap >= len(ya):
        raise ValueError("Not enough samples for the hold-out split.")
    Xtr, Xte = Xf.iloc[:cut], Xf.iloc[cut + gap :]
    ytr, yte = ya[:cut], ya[cut + gap :]
    classes = np.unique(ya)
    y_idx = np.searchsorted(classes, yte)

    def fit_neigh(cols):
        if neighborhood_model == "empirical":
            m = EmpiricalConditionalModel(neighbors=list(cols), alpha=alpha).fit(Xtr, ytr)
            return _proba(m, Xte, classes)
        if neighborhood_model == "logistic":
            if len(cols) == 0:
                freq = np.array([(ytr == c).mean() for c in classes])
                return np.tile(np.clip(freq, _EPS, 1), (len(yte), 1))
            m = clone(_default_full_model()).fit(Xtr[list(cols)].to_numpy(float), ytr)
            return _proba(m, Xte[list(cols)].to_numpy(float), classes)
        raise ValueError("neighborhood_model must be 'empirical' or 'logistic'.")

    full = clone(full_model) if full_model is not None else _default_full_model()
    full.fit(Xtr.to_numpy(float), ytr)
    p_full = _proba(full, Xte.to_numpy(float), classes)
    p_nb = fit_neigh(nb_cols)
    prior = np.array([((ytr == c).sum() + alpha) / (len(ytr) + len(classes) * alpha) for c in classes])
    p_null = np.tile(prior, (len(yte), 1))

    rows = np.arange(len(yte))
    lp_full = np.log(p_full[rows, y_idx])
    lp_nb = np.log(p_nb[rows, y_idx])
    lp_null = np.log(p_null[rows, y_idx])
    kl = np.sum(p_full * (np.log(p_full) - np.log(p_nb)), axis=1)

    ll_full, ll_nb, ll_null = lp_full.sum(), lp_nb.sum(), lp_null.sum()
    gain_full = ll_full - ll_null
    retained = (ll_nb - ll_null) / gain_full if gain_full > 0 else np.nan

    summary = {
        "n_train": len(ytr),
        "n_test": len(yte),
        "k": len(nb_cols),
        "neighbors": tuple(nb_cols),
        "logloss_full": float(-lp_full.mean()),
        "logloss_neighborhood": float(-lp_nb.mean()),
        "logloss_null": float(-lp_null.mean()),
        "delta_logloss": float(-lp_nb.mean() + lp_full.mean()),
        "information_retained": float(retained),
        "mean_kl": float(kl.mean()),
        "lr_statistic": float(2.0 * (ll_full - ll_nb)),
        "accuracy_full": float(accuracy_score(y_idx, p_full.argmax(1))),
        "accuracy_neighborhood": float(accuracy_score(y_idx, p_nb.argmax(1))),
    }

    # residual dependence of variables outside W
    target_col = 1 if len(classes) == 2 else None
    if target_col is not None:
        resid = (y_idx == 1).astype(float) - p_nb[:, 1]
    else:
        resid = 1.0 - p_nb[rows, y_idx]
    dep = []
    for c in names:
        if c in nb_cols:
            continue
        x = Xte[c].to_numpy(float)
        if np.std(x) == 0 or np.std(resid) == 0:
            continue
        rho, p = spearmanr(x, resid)
        dep.append({"variable": c, "spearman_rho": float(rho), "p_value": float(p)})
    dep_df = pd.DataFrame(dep, columns=["variable", "spearman_rho", "p_value"])
    if not dep_df.empty:
        dep_df = dep_df.reindex(dep_df["spearman_rho"].abs().sort_values(ascending=False).index).reset_index(drop=True)
        summary["max_abs_residual_rho"] = float(dep_df["spearman_rho"].abs().iloc[0])
        summary["top_residual_variable"] = dep_df["variable"].iloc[0]

    random_ll = None
    if n_random > 0 and 0 < len(nb_cols) < len(names):
        rng = _default_rng(random_state)
        random_ll = np.empty(n_random)
        for r in range(n_random):
            cols = list(names[np.sort(rng.choice(len(names), len(nb_cols), replace=False))])
            p = fit_neigh(cols)
            random_ll[r] = float(-np.mean(np.log(p[rows, y_idx])))
        summary["random_better_share"] = float(np.mean(random_ll <= summary["logloss_neighborhood"]))
        summary["random_logloss_median"] = float(np.median(random_ll))

    pointwise = pd.DataFrame(
        {"y": yte, "logp_full": lp_full, "logp_neighborhood": lp_nb, "logp_null": lp_null,
         "kl": kl, "llr": lp_nb - lp_full}
    )
    return SufficiencyResult(summary, pointwise, dep_df, random_ll)

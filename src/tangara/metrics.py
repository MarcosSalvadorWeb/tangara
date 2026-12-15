"""Out-of-sample metrics for probabilistic classifiers.

All functions take integer class codes ``y`` (0..K-1) and a probability
matrix ``proba`` of shape ``(n, K)``.

RMSE
    ``sqrt( mean_i  (1/2) sum_c (p_ic - 1{y_i = c})^2 )``. For a binary target
    this is exactly ``sqrt(mean (y_i - p_i)^2)`` with ``p_i = P(y_i = 1)``; the
    factor 1/2 keeps the same scale for K classes.
Log-likelihood
    ``sum_i log p_{i, y_i}`` (``mean_log_likelihood`` divides by n).
"""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np

from ._core import EPS


def log_likelihood(y: np.ndarray, proba: np.ndarray) -> float:
    return float(np.sum(np.log(proba[np.arange(len(y)), y] + EPS)))


def mean_log_likelihood(y, proba) -> float:
    return log_likelihood(y, proba) / max(len(y), 1)


def nll(y, proba) -> float:
    """Mean negative log-likelihood (log-loss)."""
    return -mean_log_likelihood(y, proba)


def brier(y, proba) -> float:
    """Half multiclass Brier score; equals the usual Brier score for binary targets."""
    onehot = np.eye(proba.shape[1])[y]
    return float(np.mean(0.5 * np.sum((proba - onehot) ** 2, axis=1)))


def rmse(y, proba) -> float:
    return float(np.sqrt(brier(y, proba)))


def accuracy(y, proba) -> float:
    return float(np.mean(np.argmax(proba, axis=1) == y))


def auc(y, proba) -> float:
    """ROC AUC (binary: P(y=1); multiclass: macro one-vs-rest). NaN if undefined."""
    from sklearn.metrics import roc_auc_score

    try:
        if proba.shape[1] == 2:
            return float(roc_auc_score(y, proba[:, 1]))
        return float(roc_auc_score(y, proba, multi_class="ovr", labels=np.arange(proba.shape[1])))
    except ValueError:
        return float("nan")


#: name -> (function, greater_is_better)
SCORERS: Dict[str, Tuple[Callable, bool]] = {
    "log_likelihood": (log_likelihood, True),
    "mean_log_likelihood": (mean_log_likelihood, True),
    "nll": (nll, False),
    "rmse": (rmse, False),
    "brier": (brier, False),
    "accuracy": (accuracy, True),
    "auc": (auc, True),
}


def get_scorer(name: str) -> Tuple[Callable, bool]:
    aliases = {"likelihood": "log_likelihood", "loglik": "log_likelihood", "ll": "log_likelihood",
               "verossimilhanca": "log_likelihood", "logloss": "nll"}
    name = aliases.get(name, name)
    if name not in SCORERS:
        raise ValueError(f"Unknown scoring {name!r}. Options: {sorted(SCORERS)}.")
    return SCORERS[name]


def all_scores(y, proba) -> Dict[str, float]:
    """Every metric in :data:`SCORERS`."""
    return {k: f(y, proba) for k, (f, _) in SCORERS.items()}

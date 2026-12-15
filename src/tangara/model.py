"""Empirical conditional model ``P(y | x_W)`` for a fixed neighbourhood ``W``."""

from __future__ import annotations

from typing import Sequence, Union

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import precision_recall_curve
from sklearn.utils.validation import check_is_fitted

from ._core import (
    EPS,
    class_counts,
    encode_configurations,
    n_configurations,
    n_parameters,
    smoothed_probabilities,
)
from ._utils import (
    check_consistent_length,
    check_discrete_X,
    encode_target,
    feature_names,
    infer_n_states,
    resolve_columns,
)

ThresholdLike = Union[float, str]


def f1_optimal_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Threshold that maximises F1 on ``(y_true, proba)`` (0.5 if undefined)."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], EPS)
    return float(thresholds[int(np.argmax(f1))])


class _EmpiricalConditionalBase(ClassifierMixin, BaseEstimator):
    """Prediction / scoring logic shared by every empirical estimator.

    Subclasses must set, during ``fit``: ``neighbors_``, ``n_states_``,
    ``classes_`` and then call :meth:`_fit_table`.
    """

    # -- fitting helpers -------------------------------------------------
    def _prepare_fit(self, X, y):
        self.feature_names_in_ = feature_names(X)
        Xc = check_discrete_X(X)
        self.classes_, y_codes = encode_target(y)
        check_consistent_length(Xc, y_codes)
        self.n_features_in_ = Xc.shape[1]
        self.n_states_ = infer_n_states(Xc)
        return Xc, y_codes

    def _fit_table(self, X: np.ndarray, y_codes: np.ndarray) -> None:
        n_classes = len(self.classes_)
        nb = list(self.neighbors_)
        n_cfg = n_configurations(nb, self.n_states_)
        self.counts_ = class_counts(encode_configurations(X, nb, self.n_states_), y_codes, n_cfg, n_classes)
        class_totals = np.bincount(y_codes, minlength=n_classes).astype(float)
        self.marginal_ = (class_totals + self.alpha) / (class_totals.sum() + n_classes * self.alpha)
        if self.unseen not in ("laplace", "marginal"):
            raise ValueError("unseen must be 'laplace' or 'marginal'.")
        fallback = self.marginal_ if self.unseen == "marginal" else None
        self.table_ = smoothed_probabilities(self.counts_, self.alpha, fallback)
        self.n_params_ = n_parameters(nb, self.n_states_, n_classes)
        self.n_train_ = int(X.shape[0])
        self.threshold_ = self._resolve_threshold(X, y_codes)

    def _resolve_threshold(self, X, y_codes) -> float:
        thr = self.threshold
        if len(self.classes_) != 2:
            return float("nan")
        if isinstance(thr, str):
            if thr != "f1":
                raise ValueError("threshold must be a float in (0, 1) or 'f1'.")
            return f1_optimal_threshold(y_codes, self._proba_codes(X)[:, 1])
        return float(thr)

    # -- prediction --------------------------------------------------------
    def _check_X(self, X) -> np.ndarray:
        check_is_fitted(self, "table_")
        Xc = check_discrete_X(X)
        if Xc.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {Xc.shape[1]} features, expected {self.n_features_in_}.")
        return Xc

    def _proba_codes(self, X: np.ndarray) -> np.ndarray:
        cfg = encode_configurations(X, list(self.neighbors_), self.n_states_)
        out = np.empty((X.shape[0], len(self.classes_)), dtype=float)
        valid = cfg >= 0
        out[valid] = self.table_[cfg[valid]]
        if (~valid).any():
            fb = self.marginal_ if self.unseen == "marginal" else np.full(len(self.classes_), 1.0 / len(self.classes_))
            out[~valid] = fb
        return out

    def predict_proba(self, X) -> np.ndarray:
        """Class probabilities, columns ordered as ``classes_``."""
        return self._proba_codes(self._check_X(X))

    def predict(self, X) -> np.ndarray:
        """Most probable class (binary targets use ``threshold_``)."""
        proba = self.predict_proba(X)
        if len(self.classes_) == 2:
            return self.classes_[(proba[:, 1] >= self.threshold_).astype(int)]
        return self.classes_[np.argmax(proba, axis=1)]

    def pointwise_log_likelihood(self, X, y) -> np.ndarray:
        """``log P(y_t | x_{W,t})`` for each sample."""
        proba = self.predict_proba(X)
        y = np.asarray(y).ravel()
        idx = np.searchsorted(self.classes_, y)
        idx = np.clip(idx, 0, len(self.classes_) - 1)
        known = self.classes_[idx] == y
        out = np.full(len(y), np.log(EPS))
        out[known] = np.log(proba[np.flatnonzero(known), idx[known]] + EPS)
        return out

    def log_likelihood(self, X, y) -> float:
        """Total conditional log-likelihood of ``y`` given ``X``."""
        return float(np.sum(self.pointwise_log_likelihood(X, y)))

    def score(self, X, y, sample_weight=None) -> float:
        """Mean conditional log-likelihood per sample (higher is better).

        This replaces scikit-learn's default accuracy so that ``GridSearchCV``
        and ``cross_val_score`` optimise the likelihood out of the box.
        """
        ll = self.pointwise_log_likelihood(X, y)
        if sample_weight is not None:
            return float(np.average(ll, weights=sample_weight))
        return float(np.mean(ll))

    # -- convenience -------------------------------------------------------
    @property
    def neighbors_names_(self):
        """Names of the selected neighbours (indices if ``X`` had no names)."""
        check_is_fitted(self, "neighbors_")
        if self.feature_names_in_ is None:
            return [int(j) for j in self.neighbors_]
        return [str(self.feature_names_in_[j]) for j in self.neighbors_]

    def conditional_table(self):
        """``P(y | configuration)`` as a DataFrame, one row per configuration."""
        import pandas as pd

        check_is_fitted(self, "table_")
        nb = list(self.neighbors_)
        n_cfg = self.table_.shape[0]
        states = {}
        rem = np.arange(n_cfg)
        for j in nb:
            states[self.neighbors_names_[nb.index(j)]] = rem % self.n_states_[j]
            rem = rem // self.n_states_[j]
        df = pd.DataFrame(states)
        df["n"] = self.counts_.sum(axis=1).astype(int)
        for c, cls in enumerate(self.classes_):
            df[f"P(y={cls})"] = self.table_[:, c]
        return df


class ConditionalProbabilityModel(_EmpiricalConditionalBase):
    """Laplace-smoothed empirical estimate of ``P(y | x_W)`` for a fixed ``W``.

    Parameters
    ----------
    neighbors : sequence of int or str
        Neighbourhood ``W`` (column indices, or names when ``X`` is a DataFrame).
    alpha : float, default=1.0
        Additive smoothing.
    unseen : {"laplace", "marginal"}, default="laplace"
        Probability assigned to configurations absent from the training data:
        the Laplace prior ``1/K`` or the (smoothed) marginal class frequency.
    threshold : float or "f1", default=0.5
        Decision threshold for binary targets. ``"f1"`` picks the
        F1-optimal threshold on the training data.
    """

    def __init__(
        self,
        neighbors: Sequence = (),
        alpha: float = 1.0,
        unseen: str = "laplace",
        threshold: ThresholdLike = 0.5,
    ):
        self.neighbors = neighbors
        self.alpha = alpha
        self.unseen = unseen
        self.threshold = threshold

    def fit(self, X, y):
        Xc, y_codes = self._prepare_fit(X, y)
        self.neighbors_ = np.asarray(
            resolve_columns(list(self.neighbors), self.feature_names_in_, Xc.shape[1]), dtype=np.int64
        )
        self._fit_table(Xc, y_codes)
        return self


# Backward-compatible aliases (names used up to v0.3).
EmpiricalConditionalModel = ConditionalProbabilityModel

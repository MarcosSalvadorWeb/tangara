"""Estimation of ``P(y | x_W)`` by stochastic gradient descent.

Model
-----
A multinomial-logit (softmax) model on a design matrix built from the discrete
variables:

    P(y = c | x) = exp(phi(x)' b_c) / sum_l exp(phi(x)' b_l),   B = [b_1 ... b_K]

with three parametrisations of ``phi``:

* ``"main_effects"`` — intercept + one indicator per non-reference state of
  each variable (dummy coding, reference = state 0); additive on the logit
  scale, ``1 + sum_j (A_j - 1)`` rows of ``B``.
* ``"interactions"`` — main effects plus all products of indicators for
  subsets of up to ``max_order`` variables (a log-linear hierarchy);
  ``max_order = |W|`` recovers the saturated model.
* ``"saturated"`` — one indicator per joint configuration of ``x_W``; the
  unpenalised optimum equals the empirical conditional frequencies of
  :class:`~tangara.EmpiricalConditionalModel` with ``alpha = 0``.

Objective
---------
    L(B) = -(1/n) sum_t log P(y_t | x_t) + (l2 / 2) ||B_-0||_F^2 + l1 sum_g sqrt(|g|) ||B_g||_F

where ``B_-0`` excludes the intercept and ``g`` runs over the groups of rows
belonging to the same variable (group lasso). The L1/group term is handled by
a proximal (group soft-thresholding) step after each gradient step, so whole
variables are set exactly to zero — with ``neighbors=None`` this performs
neighbourhood selection in the spirit of Ravikumar et al. (2010).

Algorithm (mini-batch SGD)
--------------------------
For each epoch the rows are (optionally) shuffled and split into batches
``b`` of size ``batch_size``; for each batch

    G = Phi_b' (P_b - Y_b) / |b| + l2 * B_-0
    B <- update(B, G, eta_t)                    # plain SGD or Adam
    B_g <- B_g * max(0, 1 - eta_t l1 sqrt(|g|) / ||B_g||)   # proximal step

with learning-rate schedule ``eta_t`` (cosine by default, inverse or constant).
After every epoch the full training objective and, with early stopping, the
validation log-loss are recorded; training stops when the validation loss
has not improved by ``tol`` for ``patience`` epochs and the best weights are
restored.
"""

from __future__ import annotations

from itertools import combinations, product
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from ._core import EPS
from ._parallel import default_rng as _default_rng
from ._utils import (
    check_consistent_length,
    check_discrete_X,
    encode_target,
    feature_names,
    infer_n_states,
    resolve_columns,
)


def _softmax(Z: np.ndarray) -> np.ndarray:
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


class GradientConditionalModel(ClassifierMixin, BaseEstimator):
    """Softmax model for ``P(y | x_W)`` fitted by mini-batch SGD.

    Parameters
    ----------
    neighbors : sequence of int/str or None, default=None
        Variables in the model (``None`` = all columns).
    parametrization : {"main_effects", "interactions", "saturated"}, default="main_effects"
    max_order : int, default=2
        Highest interaction order for ``"interactions"``.
    l2 : float, default=1e-4
        Ridge penalty (intercept not penalised).
    l1 : float, default=0.0
        Group-lasso penalty (proximal); > 0 performs variable selection.
    optimizer : {"adam", "sgd"}, default="adam"
    learning_rate : float, default=0.05
    schedule : {"cosine", "inverse", "constant"}, default="cosine"
        ``cosine``: from ``eta`` to 0 over all iterations (converges to the
        optimum; recommended); ``inverse``: ``eta / (1 + decay * t)``
        (Robbins–Monro); ``constant``: stays in a noise ball around the
        optimum, useful only with early stopping.
    decay : parameter of the inverse schedule
    beta1, beta2, eps_adam : Adam parameters

    Notes
    -----
    Version 0.3 removed the ``"momentum"`` optimizer and the ``"step"``
    schedule: in the convergence checks of v0.2 heavy-ball momentum with a
    constant rate was the least accurate option (max |p - p_emp| = 0.165)
    and neither added anything over Adam / cosine.
    batch_size : int, default=32
    n_epochs : int, default=200
    shuffle : bool, default=True
    early_stopping : bool, default=True
    validation_fraction : float, default=0.15
    validation : {"temporal", "random"}, default="temporal"
        Which rows form the early-stopping set (the last ones, or random).
    patience : int, default=10
    tol : float, default=1e-5
    polish_iter : int, default=200
        When ``l1 > 0``: full-batch proximal-gradient (ISTA) iterations run
        after SGD, with step ``1 / L`` (``L`` = Lipschitz bound of the
        gradient). Stochastic proximal steps rarely land exactly on zero
        because of gradient noise; the polishing makes the group-lasso
        sparsity pattern exact.
    threshold : float, default=0.5
        Decision threshold for binary ``predict``.
    random_state : int, optional

    Attributes
    ----------
    coef_ : ndarray (n_terms, n_classes)
    terms_ : list of str — names of the design columns
    loss_curve_, val_loss_curve_, lr_curve_ : per-epoch histories
    n_epochs_, n_iter_, best_epoch_ : int
    selected_variables_ : list — variables with non-zero coefficients
    """

    def __init__(self, neighbors: Optional[Sequence] = None, parametrization: str = "main_effects",
                 max_order: int = 2, l2: float = 1e-4, l1: float = 0.0, optimizer: str = "adam",
                 learning_rate: float = 0.05, schedule: str = "cosine", decay: float = 1e-3,
                 beta1: float = 0.9, beta2: float = 0.999,
                 eps_adam: float = 1e-8, batch_size: int = 32, n_epochs: int = 200, shuffle: bool = True,
                 early_stopping: bool = True, validation_fraction: float = 0.15, validation: str = "temporal",
                 patience: int = 10, tol: float = 1e-5, polish_iter: int = 200, threshold: float = 0.5,
                 random_state=None):
        self.neighbors = neighbors
        self.parametrization = parametrization
        self.max_order = max_order
        self.l2 = l2
        self.l1 = l1
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.schedule = schedule
        self.decay = decay
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps_adam = eps_adam
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.shuffle = shuffle
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.validation = validation
        self.patience = patience
        self.tol = tol
        self.polish_iter = polish_iter
        self.threshold = threshold
        self.random_state = random_state

    # ------------------------------------------------------------------ design
    def _build_terms(self) -> None:
        vars_ = list(self.neighbors_)
        st = self.n_states_
        names = self._var_names(vars_)
        terms: List[Tuple[Tuple[int, int], ...]] = []   # each term: ((var, state), ...)
        if self.parametrization == "saturated":
            self.intercept_ = False
            states = [range(st[v]) for v in vars_]
            for combo in product(*states):
                terms.append(tuple(zip(vars_, combo)))
        elif self.parametrization in ("main_effects", "interactions"):
            self.intercept_ = True
            terms.append(())
            order = 1 if self.parametrization == "main_effects" else max(1, int(self.max_order))
            for r in range(1, min(order, len(vars_)) + 1):
                for sub in combinations(vars_, r):
                    for combo in product(*[range(1, st[v]) for v in sub]):
                        terms.append(tuple(zip(sub, combo)))
        else:
            raise ValueError("parametrization must be 'main_effects', 'interactions' or 'saturated'.")
        self._terms = terms
        label = {v: n for v, n in zip(vars_, names)}
        self.terms_ = ["(intercept)" if t == () else ":".join(f"{label[v]}={s}" for v, s in t) for t in terms]
        # group = variable for main effects; interactions get their own group
        groups = {}
        for i, t in enumerate(terms):
            if t == () or self.parametrization == "saturated":
                continue
            key = tuple(v for v, _ in t)
            groups.setdefault(key, []).append(i)
        self._groups = list(groups.items())

    def _design(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        if self.parametrization == "saturated":
            vars_ = list(self.neighbors_)
            st = self.n_states_[vars_].astype(np.int64)
            w = np.concatenate(([1], np.cumprod(st[:-1]))) if len(vars_) else np.array([], dtype=np.int64)
            sub = X[:, vars_]
            valid = np.all((sub >= 0) & (sub < st), axis=1) if len(vars_) else np.ones(n, bool)
            cfg = (np.clip(sub, 0, st - 1) @ w) if len(vars_) else np.zeros(n, dtype=np.int64)
            # configuration index in product() order (first variable slowest) -> reorder
            m = len(self._terms)
            order = np.empty(m, dtype=np.int64)
            for i, t in enumerate(self._terms):
                order[sum(s * w[j] for j, (_, s) in enumerate(t)) if t else 0] = i
            Phi = np.zeros((n, m))
            Phi[np.flatnonzero(valid), order[cfg[valid]]] = 1.0
            return Phi
        Phi = np.empty((n, len(self._terms)))
        for i, t in enumerate(self._terms):
            col = np.ones(n)
            for v, s in t:
                col = col * (X[:, v] == s)
            Phi[:, i] = col
        return Phi

    def _var_names(self, idx):
        if self.feature_names_in_ is None:
            return [str(int(j)) for j in idx]
        return [str(self.feature_names_in_[j]) for j in idx]

    # --------------------------------------------------------------- training
    def _lr(self, t: int, epoch: int, total: int) -> float:
        eta = self.learning_rate
        if self.schedule == "constant":
            return eta
        if self.schedule == "inverse":
            return eta / (1.0 + self.decay * t)
        if self.schedule == "cosine":
            return 0.5 * eta * (1 + np.cos(np.pi * min(t, total) / max(total, 1)))
        raise ValueError("schedule must be 'cosine', 'inverse' or 'constant'.")

    def _objective(self, Phi, Y, B) -> float:
        P = _softmax(Phi @ B)
        nll = -np.mean(np.log(np.sum(P * Y, axis=1) + EPS))
        Bp = B[1:] if self.intercept_ else B
        pen = 0.5 * self.l2 * np.sum(Bp**2)
        if self.l1 > 0:
            pen += self.l1 * sum(np.sqrt(len(g)) * np.linalg.norm(B[g]) for _, g in self._groups)
        return float(nll + pen)

    def _prox(self, B, eta):
        if self.l1 <= 0:
            return B
        for _, g in self._groups:
            nrm = np.linalg.norm(B[g])
            shrink = max(0.0, 1.0 - eta * self.l1 * np.sqrt(len(g)) / nrm) if nrm > 0 else 0.0
            B[g] *= shrink
        return B

    def fit(self, X, y):
        self.feature_names_in_ = feature_names(X)
        Xc = check_discrete_X(X)
        self.classes_, yc = encode_target(y)
        check_consistent_length(Xc, yc)
        self.n_features_in_ = Xc.shape[1]
        self.n_states_ = infer_n_states(Xc)
        nb = list(range(Xc.shape[1])) if self.neighbors is None else resolve_columns(
            list(self.neighbors), self.feature_names_in_, Xc.shape[1])
        self.neighbors_ = np.asarray(nb, dtype=np.int64)
        self._build_terms()
        K = len(self.classes_)
        rng = _default_rng(self.random_state)
        Phi = self._design(Xc)
        Y = np.eye(K)[yc]
        n = len(yc)

        idx_tr = np.arange(n)
        idx_va = np.array([], dtype=int)
        if self.early_stopping and self.validation_fraction > 0:
            n_va = max(1, int(round(self.validation_fraction * n)))
            if self.validation == "temporal":
                idx_tr, idx_va = np.arange(n - n_va), np.arange(n - n_va, n)
            elif self.validation == "random":
                perm = rng.permutation(n)
                idx_tr, idx_va = np.sort(perm[n_va:]), np.sort(perm[:n_va])
            else:
                raise ValueError("validation must be 'temporal' or 'random'.")
        Ptr, Ytr = Phi[idx_tr], Y[idx_tr]

        d = Phi.shape[1]
        B = np.zeros((d, K))
        if self.intercept_:
            prior = (Ytr.sum(0) + 1) / (len(Ytr) + K)
            B[0] = np.log(prior) - np.log(prior).mean()
        mask = np.ones((d, 1))
        if self.intercept_:
            mask[0] = 0.0
        m1 = np.zeros_like(B)
        m2 = np.zeros_like(B)
        bs = max(1, min(int(self.batch_size), len(idx_tr)))
        n_batches = int(np.ceil(len(idx_tr) / bs))
        total = n_batches * int(self.n_epochs)

        self.loss_curve_, self.val_loss_curve_, self.lr_curve_ = [], [], []
        best_val, best_B, best_epoch, wait, t = np.inf, B.copy(), 0, 0, 0
        prev_loss = np.inf
        for epoch in range(int(self.n_epochs)):
            order = rng.permutation(len(idx_tr)) if self.shuffle else np.arange(len(idx_tr))
            for b in range(n_batches):
                sel = order[b * bs:(b + 1) * bs]
                Pb, Yb = Ptr[sel], Ytr[sel]
                G = Pb.T @ (_softmax(Pb @ B) - Yb) / len(sel) + self.l2 * mask * B
                eta = self._lr(t, epoch, total)
                t += 1
                if self.optimizer == "sgd":
                    B = B - eta * G
                elif self.optimizer == "adam":
                    m1 = self.beta1 * m1 + (1 - self.beta1) * G
                    m2 = self.beta2 * m2 + (1 - self.beta2) * G**2
                    mh = m1 / (1 - self.beta1**t)
                    vh = m2 / (1 - self.beta2**t)
                    B = B - eta * mh / (np.sqrt(vh) + self.eps_adam)
                else:
                    raise ValueError("optimizer must be 'adam' or 'sgd'.")
                B = self._prox(B, eta)
            loss = self._objective(Ptr, Ytr, B)
            self.loss_curve_.append(loss)
            self.lr_curve_.append(eta)
            if len(idx_va):
                Pv = _softmax(Phi[idx_va] @ B)
                vl = float(-np.mean(np.log(np.sum(Pv * Y[idx_va], axis=1) + EPS)))
                self.val_loss_curve_.append(vl)
                if vl < best_val - self.tol:
                    best_val, best_B, best_epoch, wait = vl, B.copy(), epoch, 0
                else:
                    wait += 1
                    if wait >= self.patience:
                        break
            else:
                best_B, best_epoch = B.copy(), epoch
                if abs(prev_loss - loss) < self.tol * max(1.0, abs(prev_loss)):
                    wait += 1
                    if wait >= self.patience:
                        break
                else:
                    wait = 0
                prev_loss = loss
        if self.l1 > 0 and self.polish_iter > 0:
            # Lipschitz bound of the softmax log-loss gradient: ||Phi||_2^2 / (2 n) + l2
            L = np.linalg.norm(Ptr, 2) ** 2 / (2 * len(Ptr)) + self.l2
            step = 1.0 / max(L, 1e-12)
            Bp = best_B.copy()
            for _ in range(int(self.polish_iter)):
                G = Ptr.T @ (_softmax(Ptr @ Bp) - Ytr) / len(Ptr) + self.l2 * mask * Bp
                Bp = self._prox(Bp - step * G, step)
            best_B = Bp
            self.loss_curve_.append(self._objective(Ptr, Ytr, best_B))
        self.coef_ = best_B
        self.best_epoch_ = int(best_epoch)
        self.n_epochs_ = len(self.loss_curve_)
        self.n_iter_ = int(t)
        self.converged_ = self.n_epochs_ < int(self.n_epochs)
        self.selected_variables_ = self._selected()
        return self

    def _selected(self):
        if self.parametrization == "saturated":
            return self._var_names(self.neighbors_)
        used = set()
        for key, g in self._groups:
            if np.linalg.norm(self.coef_[g]) > 1e-10:
                used.update(key)
        return [n for v, n in zip(self.neighbors_, self._var_names(self.neighbors_)) if v in used]

    # ------------------------------------------------------------- prediction
    def predict_proba(self, X) -> np.ndarray:
        check_is_fitted(self, "coef_")
        Xc = check_discrete_X(X)
        return _softmax(self._design(Xc) @ self.coef_)

    def predict(self, X):
        P = self.predict_proba(X)
        if len(self.classes_) == 2:
            return self.classes_[(P[:, 1] >= self.threshold).astype(int)]
        return self.classes_[P.argmax(axis=1)]

    def pointwise_log_likelihood(self, X, y) -> np.ndarray:
        P = self.predict_proba(X)
        y = np.asarray(y).ravel()
        idx = np.clip(np.searchsorted(self.classes_, y), 0, len(self.classes_) - 1)
        known = self.classes_[idx] == y
        out = np.full(len(y), np.log(EPS))
        out[known] = np.log(P[np.flatnonzero(known), idx[known]] + EPS)
        return out

    def log_likelihood(self, X, y) -> float:
        return float(np.sum(self.pointwise_log_likelihood(X, y)))

    def score(self, X, y, sample_weight=None) -> float:
        """Mean log-likelihood per observation."""
        return float(np.mean(self.pointwise_log_likelihood(X, y)))

    def coef_table(self) -> pd.DataFrame:
        """Coefficients by term (rows) and class (columns)."""
        check_is_fitted(self, "coef_")
        return pd.DataFrame(self.coef_, index=self.terms_, columns=[str(c) for c in self.classes_])

    @property
    def neighbors_names_(self):
        return self._var_names(self.neighbors_)


# Backward-compatible aliases (names used up to v0.3).
SGDConditionalModel = GradientConditionalModel

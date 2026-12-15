"""Neighbourhood selection by penalised conditional likelihood.

For a target ``y`` and candidate variables ``x_1, ..., x_p`` the selector looks
for the neighbourhood ``W`` maximising::

    score(W) = LL(W) - c0 * pen(n_params(W), n)

where ``LL(W)`` is the conditional log-likelihood of the empirical model
``P(y | x_W)``, computed either on the whole training set
(``criterion="penalized_likelihood"``, as in the IC) or out-of-sample with a
temporal cross-validation (``criterion="cv"``).

Key implementation detail: for a fixed model size the penalty is constant, so
the best neighbourhood of each size does not depend on ``c0``. The selector
stores this *path* (``path_``) and any ``c0`` can then be applied instantly
with :func:`select_from_path` — this is what makes :class:`~tangara.MRFSearchCV`
cheap.
"""

from __future__ import annotations

import warnings
from itertools import combinations
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ._core import neighborhood_log_likelihoods
from ._parallel import default_rng as _default_rng
from ._utils import LRUCache, cache_enabled, data_key
from .model import ThresholdLike, _EmpiricalConditionalBase
from .penalties import PenaltyLike, get_penalty
from .screening import ScreeningLike, screen_features

# The path (best neighbourhood of each size) does not depend on the penalty constant c0, so fits
# on the same data with different c0 (tuning, the global estimator's start) share it.
_PATH_CACHE = LRUCache(maxsize=256)


# --------------------------------------------------------------------------
# path computation
# --------------------------------------------------------------------------
def _chunks(seq: List, n_chunks: int) -> List[List]:
    if n_chunks <= 1 or len(seq) < 2 * n_chunks:
        return [seq]
    size = int(np.ceil(len(seq) / n_chunks))
    return [seq[i : i + size] for i in range(0, len(seq), size)]


def _score_combos(X, y, combos, n_states, n_classes, alpha, splits, n_jobs):
    """Objective for each combo.

    Returns ``(objective, objective_std)``; with ``splits=None`` the objective
    is the in-sample log-likelihood, otherwise the mean held-out
    log-likelihood across folds.
    """

    def run(chunk):
        if splits is None:
            ll, _ = neighborhood_log_likelihoods(X, y, chunk, n_states, n_classes, alpha)
            return ll, np.zeros_like(ll)
        per_fold = []
        for tr, va in splits:
            _, ll_va = neighborhood_log_likelihoods(
                X[tr], y[tr], chunk, n_states, n_classes, alpha, X_eval=X[va], y_eval=y[va]
            )
            per_fold.append(ll_va)
        per_fold = np.vstack(per_fold)
        return per_fold.mean(axis=0), per_fold.std(axis=0)

    parts = _chunks(combos, n_jobs)
    if len(parts) == 1:
        res = [run(parts[0])]
    else:
        res = Parallel(n_jobs=n_jobs)(delayed(run)(c) for c in parts)
    return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])


def compute_path(
    X: np.ndarray,
    y: np.ndarray,
    candidates: Sequence[int],
    n_states: np.ndarray,
    n_classes: int,
    *,
    k_min: int = 1,
    k_max: int = 3,
    alpha: float = 1.0,
    penalty: PenaltyLike = "log",
    search: str = "exhaustive",
    splits=None,
    n_jobs: int = 1,
    anneal_params: Optional[dict] = None,
    random_state=None,
) -> pd.DataFrame:
    """Best neighbourhood for each model size.

    Parameters
    ----------
    X, y : integer-coded arrays
    candidates : column indices, in enumeration order
    splits : list of (train_idx, val_idx), optional
        When given, the objective is the mean held-out log-likelihood.

    Returns
    -------
    DataFrame with one row per ``(k, n_params)`` and columns ``k``,
    ``neighbors``, ``n_params``, ``objective``, ``objective_std`` and
    ``pen_base`` (the penalty for ``c0 = 1``; averaged over folds for CV).
    """
    cacheable = cache_enabled() and splits is None and isinstance(penalty, str) and search in ("exhaustive",
                                                                                               "forward")
    if cacheable:
        key = (data_key(np.asarray(X), np.asarray(y), np.asarray(n_states)), tuple(int(c) for c in candidates),
               int(n_classes), int(k_min), int(k_max), float(alpha), penalty, search)
        hit = _PATH_CACHE.get(key)
        if hit is not None:
            return hit.copy()
    path = _compute_path(X, y, candidates, n_states, n_classes, k_min=k_min, k_max=k_max, alpha=alpha,
                         penalty=penalty, search=search, splits=splits, n_jobs=n_jobs,
                         anneal_params=anneal_params, random_state=random_state)
    if cacheable:
        _PATH_CACHE.set(key, path.copy())
    return path


def _compute_path(X, y, candidates, n_states, n_classes, *, k_min, k_max, alpha, penalty, search, splits, n_jobs,
                  anneal_params, random_state) -> pd.DataFrame:
    pen = get_penalty(penalty)
    candidates = [int(c) for c in candidates]
    k_max = min(int(k_max), len(candidates))
    if k_min > k_max:
        raise ValueError(f"k_min={k_min} is larger than the number of usable candidates ({k_max}).")

    if splits is None:
        n_list = [len(y)]
    else:
        splits = [(np.asarray(tr), np.asarray(va)) for tr, va in splits]
        n_list = [len(tr) for tr, _ in splits]

    def pen_base(n_params: int) -> float:
        return float(np.mean([pen(n_params, n, n_classes) for n in n_list]))

    rows: List[Dict] = []

    def add_rows(k, combos, obj, obj_sd):
        if k == 0:
            params = np.array([n_classes - 1])
        else:
            params = np.prod(n_states[np.asarray(combos, dtype=np.int64)], axis=1) * (n_classes - 1)
        for p in np.unique(params):
            idx_p = np.flatnonzero(params == p)
            best = idx_p[int(np.argmax(obj[idx_p]))]  # first maximum -> ties keep order
            rows.append(
                {
                    "k": int(k),
                    "neighbors": tuple(int(j) for j in combos[best]),
                    "n_params": int(p),
                    "objective": float(obj[best]),
                    "objective_std": float(obj_sd[best]),
                    "pen_base": pen_base(int(p)),
                    "n_evaluated": int(len(combos)),
                }
            )

    if search == "exhaustive":
        for k in range(k_min, k_max + 1):
            combos = list(combinations(candidates, k))
            obj, sd = _score_combos(X, y, combos, n_states, n_classes, alpha, splits, n_jobs)
            add_rows(k, combos, obj, sd)
    elif search == "forward":
        current: tuple = ()
        if k_min == 0:
            obj, sd = _score_combos(X, y, [()], n_states, n_classes, alpha, splits, 1)
            add_rows(0, [()], obj, sd)
        for k in range(1, k_max + 1):
            remaining = [c for c in candidates if c not in current]
            combos = [current + (c,) for c in remaining]
            obj, sd = _score_combos(X, y, combos, n_states, n_classes, alpha, splits, n_jobs)
            best = int(np.argmax(obj))
            current = combos[best]
            if k >= k_min:
                add_rows(k, [current], obj[[best]], sd[[best]])
    elif search == "annealing":
        ap = {"T0": 10.0, "n_iter": 500, "cooling": 0.99, **(anneal_params or {})}
        rng = _default_rng(random_state)
        for k in range(k_min, k_max + 1):
            best_c, best_o, best_sd, n_eval = _anneal_size_k(
                X, y, candidates, k, n_states, n_classes, alpha, splits, ap, rng
            )
            add_rows(k, [best_c], np.array([best_o]), np.array([best_sd]))
            rows[-1]["n_evaluated"] = n_eval
    else:
        raise ValueError("search must be 'exhaustive', 'forward' or 'annealing'.")

    return pd.DataFrame(rows)


def _anneal_size_k(X, y, candidates, k, n_states, n_classes, alpha, splits, ap, rng):
    """Simulated annealing over neighbourhoods of fixed size ``k``.

    State: a k-subset of the candidates. Move: swap one member for one
    non-member (uniformly). A worse move is accepted with probability
    ``exp(delta / T)``; ``T`` starts at ``T0`` and is multiplied by
    ``cooling`` after every iteration. Evaluations are memoised. The best
    state ever visited is returned. Starting state: the first k candidates
    (i.e. the k best-screened variables).
    """
    cache = {}

    def f(c):
        key = tuple(sorted(c))
        if key not in cache:
            o, sd = _score_combos(X, y, [tuple(c)], n_states, n_classes, alpha, splits, 1)
            cache[key] = (float(o[0]), float(sd[0]))
        return cache[key]

    if k == 0 or k >= len(candidates):
        c = tuple(candidates[:k])
        o, sd = f(c)
        return c, o, sd, len(cache)
    current = list(candidates[:k])
    cur_o, cur_sd = f(current)
    best, best_o, best_sd = list(current), cur_o, cur_sd
    T = float(ap["T0"])
    for _ in range(int(ap["n_iter"])):
        outside = [c for c in candidates if c not in current]
        i = int(rng.integers(k))
        j = outside[int(rng.integers(len(outside)))]
        prop = list(current)
        prop[i] = j
        o, sd = f(prop)
        delta = o - cur_o
        if delta >= 0 or rng.random() < np.exp(delta / max(T, 1e-12)):
            current, cur_o, cur_sd = prop, o, sd
            if o > best_o:
                best, best_o, best_sd = list(prop), o, sd
        T *= float(ap["cooling"])
    order = {c: r for r, c in enumerate(candidates)}
    best = tuple(sorted(best, key=order.get))
    return best, best_o, best_sd, len(cache)


def select_from_path(
    path: pd.DataFrame,
    c0: float,
    *,
    k_min: Optional[int] = None,
    k_max: Optional[int] = None,
) -> pd.Series:
    """Row of ``path`` maximising ``objective - c0 * pen_base``.

    Ties are broken in favour of the smallest model (first row).
    """
    mask = np.ones(len(path), dtype=bool)
    if k_min is not None:
        mask &= path["k"].to_numpy() >= k_min
    if k_max is not None:
        mask &= path["k"].to_numpy() <= k_max
    sub = path[mask]
    if sub.empty:
        raise ValueError("No model in the path satisfies the k constraints.")
    scores = sub["objective"].to_numpy() - float(c0) * sub["pen_base"].to_numpy()
    row = sub.iloc[int(np.argmax(scores))].copy()
    row["penalty"] = float(c0) * row["pen_base"]
    row["score"] = float(row["objective"] - row["penalty"])
    return row


# --------------------------------------------------------------------------
# estimator
# --------------------------------------------------------------------------
class NeighborhoodSelector(_EmpiricalConditionalBase):
    """Select the Markov neighbourhood of a discrete target and fit ``P(y | x_W)``.

    Parameters
    ----------
    c0 : float, default=0.3
        Penalty constant.
    k_min, k_max : int, default=1, 3
        Range of neighbourhood sizes searched.
    alpha : float, default=1.0
        Laplace smoothing of the conditional probabilities (0 = unsmoothed
        maximum likelihood, as in the R package mrfse).
    penalty : {"log", "bic", "aic", "mrfse"} or callable, default="log"
        See :mod:`tangara.penalties`; callables ``f(n_params, n[, n_classes])``.
    criterion : {"penalized_likelihood", "cv"}, default="penalized_likelihood"
        Use the in-sample likelihood, or the mean held-out likelihood over
        the folds of ``cv``.
    cv : splitter, optional
        Any object with ``split(X)`` (default :class:`~tangara.TemporalSplit`).
        Only used when ``criterion="cv"``.
    screening : None, "correlation", "mutual_info" or callable, default="correlation"
        Marginal ranking of candidates (computed on the training data). For
        multiclass targets "correlation" falls back to "mutual_info".
    max_candidates : int, optional
        Keep only the best ``max_candidates`` screened features.
    search : {"exhaustive", "forward", "annealing"}, default="exhaustive"
        Exhaustive enumeration, greedy forward selection, or simulated
        annealing over subsets of each size (swap moves; see
        ``anneal_T0``, ``anneal_iter``, ``anneal_cooling``). The last two
        scale to many candidates.
    unseen : {"laplace", "marginal"}, default="laplace"
        Probability used for configurations not seen in training.
    threshold : float or "f1", default=0.5
        Decision threshold for binary ``predict``.
    n_jobs : int, default=1
        Parallel workers for the enumeration.

    Attributes
    ----------
    neighbors_ : ndarray of int
        Selected neighbourhood (column indices).
    neighbors_names_ : list
        Selected neighbourhood by column name.
    k_ : int
    path_ : DataFrame
        Best neighbourhood per model size (independent of ``c0``).
    log_likelihood_, penalty_, score_ : float
        Objective, penalty and penalised score of the selected model.
    candidates_ : ndarray
        Screened candidate columns, in ranking order.
    screening_scores_ : ndarray or None
    """

    def __init__(
        self,
        c0: float = 0.3,
        k_min: int = 1,
        k_max: int = 3,
        alpha: float = 1.0,
        penalty: PenaltyLike = "log",
        criterion: str = "penalized_likelihood",
        cv=None,
        screening: ScreeningLike = "correlation",
        max_candidates: Optional[int] = None,
        search: str = "exhaustive",
        unseen: str = "laplace",
        threshold: ThresholdLike = 0.5,
        n_jobs: int = 1,
        anneal_T0: float = 10.0,
        anneal_iter: int = 500,
        anneal_cooling: float = 0.99,
        random_state=None,
    ):
        self.c0 = c0
        self.k_min = k_min
        self.k_max = k_max
        self.alpha = alpha
        self.penalty = penalty
        self.criterion = criterion
        self.cv = cv
        self.screening = screening
        self.max_candidates = max_candidates
        self.search = search
        self.unseen = unseen
        self.threshold = threshold
        self.n_jobs = n_jobs
        self.anneal_T0 = anneal_T0
        self.anneal_iter = anneal_iter
        self.anneal_cooling = anneal_cooling
        self.random_state = random_state

    def _validate_params_local(self):
        if self.c0 < 0:
            raise ValueError("c0 must be >= 0.")
        if self.k_min < 0 or self.k_max < self.k_min:
            raise ValueError("Require 0 <= k_min <= k_max.")
        if self.alpha < 0:
            raise ValueError("alpha must be >= 0 (0 = unsmoothed MLE).")
        if self.criterion not in ("penalized_likelihood", "cv"):
            raise ValueError("criterion must be 'penalized_likelihood' or 'cv'.")

    def _screen(self, Xc, y_codes):
        method = self.screening
        if method == "correlation" and len(self.classes_) > 2:
            method = "mutual_info"
        return screen_features(Xc, y_codes, method, self.max_candidates)

    def _splits(self, Xc):
        if self.criterion != "cv":
            return None
        from .splitters import make_cv

        splits = list(make_cv(self.cv).split(Xc, self._y_codes_))
        if not splits:
            raise ValueError("The cross-validation splitter produced no folds.")
        return splits

    def fit(self, X, y):
        """Select the neighbourhood and fit the conditional model."""
        self._validate_params_local()
        Xc, y_codes = self._prepare_fit(X, y)
        if len(self.classes_) < 2:
            warnings.warn("y has a single class; the model is degenerate.", UserWarning)
        self._y_codes_ = y_codes
        self.candidates_, self.screening_scores_ = self._screen(Xc, y_codes)
        self.path_ = compute_path(
            Xc,
            y_codes,
            self.candidates_,
            self.n_states_,
            len(self.classes_),
            k_min=self.k_min,
            k_max=self.k_max,
            alpha=self.alpha,
            penalty=self.penalty,
            search=self.search,
            splits=self._splits(Xc),
            n_jobs=self.n_jobs,
            anneal_params={"T0": self.anneal_T0, "n_iter": self.anneal_iter, "cooling": self.anneal_cooling},
            random_state=self.random_state,
        )
        del self._y_codes_
        best = select_from_path(self.path_, self.c0)
        self.neighbors_ = np.asarray(best["neighbors"], dtype=np.int64)
        self.k_ = int(best["k"])
        self.log_likelihood_ = float(best["objective"])
        self.penalty_ = float(best["penalty"])
        self.score_ = float(best["score"])
        self._fit_table(Xc, y_codes)
        return self

    def path_summary(self, c0_grid: Optional[Sequence[float]] = None) -> pd.DataFrame:
        """Selected model for each value of ``c0`` (no refitting needed)."""
        from sklearn.utils.validation import check_is_fitted

        check_is_fitted(self, "path_")
        if c0_grid is None:
            c0_grid = np.round(np.linspace(0, 2 * max(self.c0, 0.05), 21), 6)
        rows = []
        for c0 in c0_grid:
            r = select_from_path(self.path_, c0)
            rows.append(
                {
                    "c0": float(c0),
                    "k": int(r["k"]),
                    "neighbors": self._names(r["neighbors"]),
                    "objective": float(r["objective"]),
                    "penalty": float(r["penalty"]),
                    "score": float(r["score"]),
                }
            )
        return pd.DataFrame(rows)

    def _names(self, idx):
        if self.feature_names_in_ is None:
            return [int(j) for j in idx]
        return [str(self.feature_names_in_[j]) for j in idx]


# Backward-compatible aliases (names used up to v0.3).
MRFNeighborhoodSelector = NeighborhoodSelector

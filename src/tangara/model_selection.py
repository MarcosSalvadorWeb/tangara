"""Cross-validation and hyper-parameter optimisation.

* splitters (re-exported from :mod:`tangara.splitters`) and :func:`make_cv`;
* :func:`temporal_train_test_split`;
* :func:`cross_validate_neighborhood` – held-out metrics of a fixed neighbourhood;
* :class:`MRFSearchCV` – grid or random search over an explicit
  :class:`~tangara.SearchSpace`, scored by log-likelihood, RMSE or other
  metrics, with complexity curves and elbow detection;
* :func:`elbow_point` and :func:`tune_hyperparameters` (search + figure).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.utils.validation import check_is_fitted

from ._utils import check_consistent_length, check_discrete_X, encode_target, infer_n_states
from .metrics import all_scores, get_scorer
from .model import EmpiricalConditionalModel
from .penalties import get_penalty
from .screening import screen_features
from .search_space import SearchSpace, as_search_space
from .selection import MRFNeighborhoodSelector, compute_path, select_from_path
from .splitters import (  # noqa: F401  (re-exported)
    BlockedKFold,
    HoldoutSplit,
    KFoldSplit,
    MonteCarloSplit,
    RepeatedKFold,
    StratifiedKFoldSplit,
    TemporalSplit,
    make_cv,
    split_table,
)

METRICS = ("log_likelihood", "mean_log_likelihood", "nll", "rmse", "brier", "accuracy", "auc")
PATH_PARAMS = ("alpha", "max_candidates", "k_min", "penalty", "screening")


def temporal_train_test_split(*arrays, train_size: float = 0.7, gap: int = 0, min_train: int = 1):
    """Chronological split: the first ``train_size`` fraction is training.

    ``gap`` observations after the cut are discarded. Works with arrays and
    DataFrames; returns ``train_1, test_1, train_2, test_2, ...``.
    """
    if not arrays:
        raise ValueError("At least one array is required.")
    if not 0.0 < train_size < 1.0:
        raise ValueError("train_size must be in (0, 1).")
    n = len(arrays[0])
    cut = int(n * train_size)
    if cut < min_train or cut + gap >= n:
        raise ValueError("Not enough samples for the requested temporal split.")
    out = []
    for a in arrays:
        if len(a) != n:
            raise ValueError("All arrays must have the same length.")
        if hasattr(a, "iloc"):
            out.extend([a.iloc[:cut], a.iloc[cut + gap:]])
        else:
            a = np.asarray(a)
            out.extend([a[:cut], a[cut + gap:]])
    return out


def _frame(Xa, idx, names):
    return pd.DataFrame(Xa[idx], columns=names) if names is not None else Xa[idx]


def cross_validate_neighborhood(X, y, neighbors: Sequence, cv=None, *, c0: float = 0.0, alpha: float = 1.0,
                                penalty="log", unseen: str = "laplace") -> pd.DataFrame:
    """Held-out metrics of a fixed neighbourhood on each fold.

    Returns one row per fold with ``ll_val`` (total held-out log-likelihood),
    ``nll_val``, ``rmse_val``, ``brier_val``, ``accuracy_val``, ``auc_val``,
    ``score`` (``ll_val - c0 * pen``), ``aic``, ``bic`` and fold sizes.
    """
    cv = make_cv(cv)
    pen = get_penalty(penalty)
    Xa = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
    ya = np.asarray(y).ravel()
    names = getattr(X, "columns", None)
    rows = []
    for fold, (tr, va) in enumerate(cv.split(Xa, ya)):
        model = EmpiricalConditionalModel(neighbors=neighbors, alpha=alpha, unseen=unseen)
        model.fit(_frame(Xa, tr, names), ya[tr])
        proba = model.predict_proba(_frame(Xa, va, names))
        codes = np.searchsorted(model.classes_, ya[va])
        sc = all_scores(np.clip(codes, 0, len(model.classes_) - 1), proba)
        ll = model.log_likelihood(_frame(Xa, va, names), ya[va])
        p = model.n_params_
        rows.append({
            "fold": fold, "n_train": len(tr), "n_val": len(va), "ll_val": ll,
            "nll_val": -ll / max(len(va), 1), "rmse_val": sc["rmse"], "brier_val": sc["brier"],
            "accuracy_val": sc["accuracy"], "auc_val": sc["auc"],
            "score": ll - c0 * pen(p, len(tr), len(model.classes_)),
            "aic": -2.0 * ll + 2.0 * p, "bic": -2.0 * ll + p * np.log(max(len(va), 2)), "n_params": p,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# elbow
# --------------------------------------------------------------------------
def elbow_point(x, y, greater_is_better: bool = True) -> Dict[str, object]:
    """Knee of a curve by the maximum-distance-to-chord rule (Kneedle-like).

    The curve is oriented so that "better" is up, both axes are scaled to
    [0, 1], and the elbow is the point farthest *above* the straight line
    joining the first and last points — where extra complexity stops paying
    off.

    Returns ``{"index", "x", "y", "distance"}`` (``distance`` per point).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    order = np.argsort(x, kind="mergesort")
    xs, ys = x[order], y[order]
    yo = ys if greater_is_better else -ys
    if len(xs) < 3 or np.ptp(xs) == 0 or np.ptp(yo) == 0:
        i = int(np.argmax(yo))
        return {"index": int(order[i]), "x": float(xs[i]), "y": float(ys[i]), "distance": np.zeros(len(x))}
    xn = (xs - xs.min()) / np.ptp(xs)
    yn = (yo - yo.min()) / np.ptp(yo)
    chord = yn[0] + (yn[-1] - yn[0]) * (xn - xn[0]) / (xn[-1] - xn[0])
    d = yn - chord
    i = int(np.argmax(d))
    dist = np.empty(len(x))
    dist[order] = d
    return {"index": int(order[i]), "x": float(xs[i]), "y": float(ys[i]), "distance": dist}


# --------------------------------------------------------------------------
# search
# --------------------------------------------------------------------------
class NeighborhoodSearchCV(BaseEstimator):
    """Hyper-parameter search for :class:`MRFNeighborhoodSelector`.

    Parameters
    ----------
    estimator : MRFNeighborhoodSelector, optional
        Template; parameters not in the search space keep its values.
    space : SearchSpace or dict, optional
        Search space; must contain ``c0``; may contain ``k_max``, ``alpha``,
        ``max_candidates``, ``k_min``, ``penalty``, ``screening``.
    c0_grid, k_max_grid : sequences, optional
        Shortcut used when ``space`` is None.
    cv : splitter, name or int, optional
        Any splitter of :mod:`tangara.splitters` (``"temporal"``,
        ``"holdout"``, ``"kfold"``, ``"random_kfold"``, ``"hv_block"``, ...).
        Default: ``TemporalSplit()``.
    search : {"grid", "random"}, default="grid"
    n_iter : int, optional
        Number of configurations for random search.
    scoring : str, default="log_likelihood"
        Criterion used to choose the hyper-parameters: ``"log_likelihood"``
        (held-out log-likelihood, maximised) or ``"rmse"`` (minimised); also
        ``"nll"``, ``"brier"``, ``"accuracy"``, ``"auc"``. All metrics are
        reported regardless.
    strategy : {"nested", "legacy"}, default="nested"
        ``"nested"``: the neighbourhood is selected on the training part of
        each fold (penalised likelihood with c0) and evaluated on the
        validation part. ``"legacy"``: the IC routine (structure chosen by
        ``LL_val - c0 * pen``; optimistic).
    rule : {"best", "one_se", "elbow"}, default="best"
        ``"one_se"``: most parsimonious configuration within one standard
        error of the best. ``"elbow"``: configuration whose mean selected
        size is closest to the elbow of the complexity curve, best score
        among those.
    refit : bool, default=True
    random_state : int, optional (random search)

    Attributes
    ----------
    cv_results_ : DataFrame — one row per configuration with
        ``val_<metric>_mean/std/se`` for every metric, ``score_mean``,
        ``score_std``, ``mean_k``, ``modal_neighbors``, ``modal_frequency``,
        ``rank``.
    fold_results_ : DataFrame — one row per (configuration, fold).
    path_results_ : DataFrame — every model of the c0-independent path, per
        fold: size k, neighbourhood, train objective and all validation metrics.
    complexity_curve_ : DataFrame — path_results_ averaged over folds per k
        (for the path parameters of the best configuration).
    elbow_ : dict — elbow of the complexity curve.
    best_params_, best_index_, best_score_, best_estimator_
    space_, n_candidates_, n_splits_
    """

    def __init__(self, estimator: Optional[MRFNeighborhoodSelector] = None, space=None,
                 c0_grid: Optional[Sequence[float]] = None, k_max_grid: Optional[Sequence[int]] = None,
                 cv=None, search: str = "grid", n_iter: Optional[int] = None, scoring: str = "log_likelihood",
                 strategy: str = "nested", rule: str = "best", refit: bool = True, random_state=None):
        self.estimator = estimator
        self.space = space
        self.c0_grid = c0_grid
        self.k_max_grid = k_max_grid
        self.cv = cv
        self.search = search
        self.n_iter = n_iter
        self.scoring = scoring
        self.strategy = strategy
        self.rule = rule
        self.refit = refit
        self.random_state = random_state

    def _names(self, idx, names):
        return [int(j) for j in idx] if names is None else [str(names[j]) for j in idx]

    def _path_for(self, est, Xc, y_codes, tr, va, n_states, n_classes, gparams, k_top):
        e = clone(est).set_params(**gparams)
        method = e.screening
        if method == "correlation" and n_classes > 2:
            method = "mutual_info"
        kw = dict(k_min=e.k_min, k_max=k_top, alpha=e.alpha, penalty=e.penalty, search=e.search,
                  n_jobs=e.n_jobs, random_state=e.random_state,
                  anneal_params={"T0": e.anneal_T0, "n_iter": e.anneal_iter, "cooling": e.anneal_cooling})
        if self.strategy == "nested":
            Xtr, ytr = Xc[tr], y_codes[tr]
            cands, _ = screen_features(Xtr, ytr, method, e.max_candidates)
            inner = None
            if e.criterion == "cv":
                inner = list(make_cv(e.cv).split(Xtr, ytr))
            path = compute_path(Xtr, ytr, cands, n_states, n_classes, splits=inner, **kw)
        else:
            cands, _ = screen_features(Xc, y_codes, method, e.max_candidates)
            path = compute_path(Xc, y_codes, cands, n_states, n_classes, splits=[(tr, va)], **kw)
        return e, path

    def fit(self, X, y):
        est = self.estimator if self.estimator is not None else MRFNeighborhoodSelector()
        if self.strategy not in ("nested", "legacy"):
            raise ValueError("strategy must be 'nested' or 'legacy'.")
        if self.rule not in ("best", "one_se", "elbow"):
            raise ValueError("rule must be 'best', 'one_se' or 'elbow'.")
        score_name = {"likelihood": "log_likelihood", "loglik": "log_likelihood", "ll": "log_likelihood",
                      "verossimilhanca": "log_likelihood", "logloss": "nll"}.get(self.scoring, self.scoring)
        _, greater = get_scorer(score_name)
        space = as_search_space(self.space, self.c0_grid, self.k_max_grid, est.k_max)
        configs = space.candidates(self.search, self.n_iter, self.random_state)
        for c in configs:
            c.setdefault("k_max", est.k_max)
        self.space_ = space
        self.n_candidates_ = len(configs)

        names = getattr(X, "columns", None)
        names = None if names is None else np.asarray([str(c) for c in names], dtype=object)
        Xc = check_discrete_X(X)
        classes, y_codes = encode_target(y)
        check_consistent_length(Xc, y_codes)
        n_states = infer_n_states(Xc)
        n_classes = len(classes)
        cv = make_cv(self.cv)
        splits = list(cv.split(Xc, y_codes))
        if not splits:
            raise ValueError("The cross-validation splitter produced no folds.")
        self.n_splits_ = len(splits)

        # group configurations by the parameters that change the path
        groups: Dict[tuple, List[int]] = {}
        for i, c in enumerate(configs):
            key = tuple((p, c[p]) for p in PATH_PARAMS if p in c)
            groups.setdefault(key, []).append(i)

        fold_rows, path_rows = [], []
        for key, idxs in groups.items():
            gparams = dict(key)
            k_top = max(int(configs[i]["k_max"]) for i in idxs)
            for f, (tr, va) in enumerate(splits):
                e, path = self._path_for(est, Xc, y_codes, tr, va, n_states, n_classes, gparams, k_top)
                metrics = []
                for nb in path["neighbors"]:
                    m = EmpiricalConditionalModel(neighbors=list(nb), alpha=e.alpha, unseen=e.unseen)
                    m.fit(Xc[tr], classes[y_codes[tr]])
                    proba = np.zeros((len(va), n_classes))
                    pm = m.predict_proba(Xc[va])
                    for j, cl in enumerate(m.classes_):
                        proba[:, int(np.searchsorted(classes, cl))] = pm[:, j]
                    proba = np.clip(proba, 1e-12, 1.0)
                    proba /= proba.sum(axis=1, keepdims=True)
                    metrics.append(all_scores(y_codes[va], proba))
                mdf = pd.DataFrame(metrics)
                for r, (_, row) in enumerate(path.iterrows()):
                    path_rows.append({"group": key, "fold": f, "k": int(row["k"]),
                                      "neighbors": tuple(self._names(row["neighbors"], names)),
                                      "n_params": int(row["n_params"]), "objective": float(row["objective"]),
                                      "pen_base": float(row["pen_base"]),
                                      **{f"val_{k}": float(v) for k, v in mdf.iloc[r].items()}})
                for i in idxs:
                    c = configs[i]
                    try:
                        r = select_from_path(path, float(c["c0"]), k_max=int(c["k_max"]))
                    except ValueError:
                        continue
                    pos = int(np.flatnonzero(path.index == r.name)[0])
                    fold_rows.append({"config": i, **{k: v for k, v in c.items()}, "fold": f,
                                      "n_train": len(tr), "n_val": len(va), "k": int(r["k"]),
                                      "neighbors": tuple(self._names(r["neighbors"], names)),
                                      "n_params": int(r["n_params"]),
                                      **{f"val_{k}": float(v) for k, v in mdf.iloc[pos].items()}})

        folds = pd.DataFrame(fold_rows)
        self.fold_results_ = folds
        self.path_results_ = pd.DataFrame(path_rows)
        sc_col = f"val_{score_name}"

        def summarise(g):
            modal = g["neighbors"].value_counts()
            out = {}
            for m in METRICS:
                col = g[f"val_{m}"]
                out[f"val_{m}_mean"] = col.mean()
                out[f"val_{m}_std"] = col.std(ddof=0)
                out[f"val_{m}_se"] = col.std(ddof=1) / np.sqrt(len(col)) if len(col) > 1 else np.nan
            out.update({"mean_k": g["k"].mean(), "modal_neighbors": modal.index[0],
                        "modal_frequency": modal.iloc[0] / len(g),
                        "neighbors_per_fold": list(g["neighbors"]), "n_folds": len(g)})
            return pd.Series(out)

        param_cols = [c for c in folds.columns if c in set(space.dims) | {"k_max"}]
        res = pd.DataFrame([
            {"config": cfg, **{k: configs[int(cfg)][k] for k in param_cols}, **summarise(g).to_dict()}
            for cfg, g in folds.groupby("config", sort=True)
        ])
        res["score_mean"] = res[f"{sc_col}_mean"]
        res["score_std"] = res[f"{sc_col}_std"]
        res["score_se"] = res[f"{sc_col}_se"]
        res["rank"] = res["score_mean"].rank(ascending=not greater, method="min").astype(int)
        signed = res["score_mean"].to_numpy() * (1 if greater else -1)
        top = np.nanmax(signed)
        ties = res[np.isclose(signed, top, rtol=0, atol=1e-10 * max(1.0, abs(top)))]
        if self.strategy == "legacy":  # original IC rule: first maximum in grid order
            best = int(ties.index[0])
        else:  # exact ties: prefer the simplest model (smaller mean k, then larger c0)
            best = int(ties.sort_values(["mean_k", "c0"], ascending=[True, False]).index[0])

        # complexity curve for the path group of the best configuration
        best_cfg = configs[int(res.loc[best, "config"])]
        bkey = tuple((p, best_cfg[p]) for p in PATH_PARAMS if p in best_cfg)
        pr = self.path_results_[self.path_results_["group"] == bkey]
        agg = {"objective": "mean"}
        agg.update({f"val_{m}": ["mean", "std"] for m in METRICS})
        cc = pr.groupby("k").agg(agg)
        cc.columns = ["train_objective" if a == "objective" else f"{a}_{b}" for a, b in cc.columns]
        cc = cc.reset_index()
        self.complexity_curve_ = cc
        if len(cc):
            self.elbow_ = elbow_point(cc["k"], cc[f"{sc_col}_mean"], greater_is_better=greater)
            self.elbow_["k"] = int(cc["k"].iloc[self.elbow_["index"]])
        else:
            self.elbow_ = {"k": None}

        if self.rule == "one_se":
            se = res.loc[best, "score_se"]
            se = 0.0 if not np.isfinite(se) else se
            thr = res.loc[best, "score_mean"] - se if greater else res.loc[best, "score_mean"] + se
            ok = res[res["score_mean"] >= thr] if greater else res[res["score_mean"] <= thr]
            best = int(ok.sort_values(["mean_k", "c0"], ascending=[True, False]).index[0])
        elif self.rule == "elbow" and self.elbow_.get("k") is not None:
            dist = (res["mean_k"] - self.elbow_["k"]).abs()
            near = res[dist == dist.min()]
            s = near["score_mean"] * (1 if greater else -1)
            best = int(s.idxmax())

        self.cv_results_ = res
        self.best_index_ = best
        self.best_params_ = dict(configs[int(res.loc[best, "config"])])
        self.best_score_ = float(res.loc[best, "score_mean"])
        self.scoring_ = score_name
        self.greater_is_better_ = greater
        if self.refit:
            self.best_estimator_ = clone(est).set_params(**self.best_params_).fit(X, y)
        return self

    # -- delegation ----------------------------------------------------
    def _best(self):
        check_is_fitted(self, "best_estimator_")
        return self.best_estimator_

    def predict(self, X):
        return self._best().predict(X)

    def predict_proba(self, X):
        return self._best().predict_proba(X)

    def score(self, X, y):
        return self._best().score(X, y)

    def plot(self, ax=None):
        """Mean CV score against c0 (one line per k_max)."""
        from .plotting import plot_cv_results

        check_is_fitted(self, "cv_results_")
        return plot_cv_results(self.cv_results_, best_params=self.best_params_, ax=ax,
                               metric=self.scoring_)

    def plot_tuning(self, X=None, y=None):
        """Four-panel tuning figure (CV curve, selected k, complexity/elbow, penalised score)."""
        from .plotting import plot_tuning

        check_is_fitted(self, "cv_results_")
        return plot_tuning(self)


@dataclass
class TuningResult:
    """Output of :func:`tune_hyperparameters`."""

    search: MRFSearchCV
    figure: object
    best_params: dict
    elbow: dict
    space_description: pd.DataFrame
    cost: dict

    @property
    def best_estimator(self):
        return self.search.best_estimator_


def tune_hyperparameters(X, y, space=None, *, estimator: Optional[MRFNeighborhoodSelector] = None, cv=None,
                         scoring: str = "log_likelihood", search: str = "grid", n_iter: Optional[int] = None,
                         rule: str = "best", strategy: str = "nested", random_state=None, plot: bool = True,
                         save_path: Optional[str] = None) -> TuningResult:
    """Run :class:`MRFSearchCV` and return the result together with the tuning figure.

    The figure has four panels: (a) CV score against ``c0`` for each
    ``k_max``; (b) mean selected neighbourhood size against ``c0``;
    (c) complexity curve — CV score against k with the elbow marked; and
    (d) training log-likelihood and penalised score against k on the full
    data, for the chosen ``c0``.
    """
    est = estimator if estimator is not None else MRFNeighborhoodSelector()
    space = as_search_space(space, default_k_max=est.k_max) if not isinstance(space, SearchSpace) else space
    s = MRFSearchCV(est, space=space, cv=cv, scoring=scoring, search=search, n_iter=n_iter, rule=rule,
                    strategy=strategy, random_state=random_state).fit(X, y)
    fig = None
    if plot:
        fig = s.plot_tuning()
        if save_path is not None:
            fig.savefig(save_path, dpi=200, bbox_inches="tight")
    n_cand = len(s.best_estimator_.candidates_)
    cost = space.cost(n_cand, k_min=est.k_min, default_k_max=est.k_max, n_folds=s.n_splits_, search=est.search)
    return TuningResult(s, fig, s.best_params_, s.elbow_, space.describe(), cost)


# Backward-compatible aliases (names used up to v0.3).
MRFSearchCV = NeighborhoodSearchCV

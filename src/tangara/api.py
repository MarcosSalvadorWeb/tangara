"""High-level, friendly interface.

Typical session::

    import tangara as tg

    data = tg.load_example("social")               # or your own DataFrame of discrete states
    temporal = tg.analyze_temporal(data.X)          # dependence + mixing diagnostics
    result = tg.fit_graph(data.X, tune=True)        # graph with c chosen by temporal CV
    print(result.summary())
    result.plot(true_adjacency=data.adjacency)       # graph + adjacency matrix
    boot = result.bootstrap(n_boot=200)              # Jaccard concordance (block bootstrap)
    tests = result.permutation_test(n_perm=999)      # edge p-values (block permutation)

Every heavy step is a method of :class:`GraphResult`, so the user never has to
wire estimators, splitters and tests by hand.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from ._parallel import default_rng as _default_rng
from ._parallel import run_tasks
from ._report import Report, ReportMixin, format_pvalue
from .diagnostics.mixing import fit_mixing_rate, markov_mixing, psi_coefficients
from .diagnostics.temporal import temporal_report
from .graph import GlobalMRFGraphEstimator, MRFGraphEstimator
from .greedy import KLGreedySelector
from .inference import edge_permutation_test, graph_bootstrap, graph_convergence, jaccard
from .metrics import rmse as _rmse
from .model import EmpiricalConditionalModel
from .model_selection import elbow_point
from .selection import MRFNeighborhoodSelector
from .splitters import make_cv

METHODS = {
    "global": "global penalised pseudo-likelihood (Leonardi & Severino, 2023); parameter c",
    "nodewise": "node-wise penalised likelihood + AND/OR rule (Leonardi et al., 2023); parameter c",
    "greedy": "greedy conditional-influence selection (Bresler, 2015; Carvalho, 2023); parameter level",
}
# v0.3: the node-wise group-lasso graph (SGD) was removed from the public methods: in the asymptotic study it never
# recovered the graph of the social-network or EEG examples (P(exact) = 0 up to n = 16000) and was ~15x slower.
# It remains available as the private class ``_LassoGraph`` for comparison studies.
DEFAULT_GRID = {"global": np.round(np.geomspace(0.02, 4, 15), 4).tolist(),
                "nodewise": np.round(np.geomspace(0.02, 4, 15), 4).tolist(),
                "greedy": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1]}
PARAM = {"global": "c", "nodewise": "c", "greedy": "level"}
#: old method names accepted by every function (v0.3 -> v0.4)
METHOD_ALIASES = {"neighborhood": "nodewise", "neighbourhood": "nodewise", "node-wise": "nodewise"}


def _method(name: str) -> str:
    name = METHOD_ALIASES.get(name, name)
    if name not in METHODS:
        raise ValueError(f"method must be one of {list(METHODS)} (got {name!r})")
    return name


class _LassoGraph(MRFGraphEstimator):
    """Node-wise group-lasso (SGD) graph, OR/AND rule."""

    def __init__(self, l1: float = 0.01, rule: str = "or", random_state=0):
        self.l1 = l1
        self.random_state = random_state
        super().__init__(selector=None, rule=rule)

    def fit(self, X, y=None):
        from ._utils import check_discrete_X, feature_names
        from .sgd import SGDConditionalModel

        names = feature_names(X)
        Xc = check_discrete_X(X)
        p = Xc.shape[1]
        names = names if names is not None else np.array([str(j) for j in range(p)], dtype=object)
        directed = np.zeros((p, p), dtype=int)
        self.neighborhoods_ = {}
        for i in range(p):
            others = [j for j in range(p) if j != i]
            m = SGDConditionalModel(l1=self.l1, random_state=self.random_state, n_epochs=100).fit(
                pd.DataFrame(Xc[:, others], columns=names[others]), Xc[:, i])
            chosen = [others[list(names[others]).index(v)] for v in m.selected_variables_]
            directed[i, chosen] = 1
            self.neighborhoods_[names[i]] = list(m.selected_variables_)
        adj = directed & directed.T if self.rule == "and" else directed | directed.T
        self.directed_ = pd.DataFrame(directed, index=names, columns=names)
        self.adjacency_ = pd.DataFrame(adj, index=names, columns=names)
        self._compute_edge_strength(Xc, 1.0)
        return self


def make_graph_estimator(method: str = "global", value: Optional[float] = None, max_degree: int = 4,
                         rule: str = "or", random_state=0):
    """Graph estimator for ``method`` with its main parameter set to ``value``."""
    method = _method(method)
    if method == "global":
        return GlobalMRFGraphEstimator(c=0.5 if value is None else value, max_degree=max_degree,
                                       random_state=random_state)
    if method == "nodewise":
        return MRFGraphEstimator(MRFNeighborhoodSelector(c0=0.5 if value is None else value, k_min=0,
                                                         k_max=max_degree), rule=rule)
    return MRFGraphEstimator(KLGreedySelector(tau="chi2", level=0.01 if value is None else value,
                                              max_degree=max_degree), rule=rule)


def split_position(n: int, split, labels=None, min_rows: int = 30) -> int:
    """Row position of ``split``: a row number, a fraction in (0, 1), or a value of ``labels`` (e.g. a date).

    Both sides must keep at least ``min_rows`` rows.
    """
    if isinstance(split, (float, np.floating)) and not (0 < split < 1) and not float(split).is_integer():
        raise ValueError(f"split={split} is neither a fraction in (0, 1) nor a row number")
    if labels is not None and not (isinstance(split, (int, np.integer)) or
                                   (isinstance(split, float) and 0 < split < 1)):
        lab = pd.Index(labels)
        if len(lab) != n:
            raise ValueError(f"labels has length {len(lab)} but the data have {n} rows")
        if isinstance(lab, pd.DatetimeIndex) or np.issubdtype(np.asarray(lab).dtype, np.datetime64):
            split = pd.Timestamp(split)
        try:
            if lab.is_monotonic_increasing:
                pos = int(lab.searchsorted(split))
            else:
                pos = int(np.argmax(np.asarray(lab >= split)))
        except TypeError as exc:
            raise ValueError(f"split={split!r} cannot be compared with the row labels ({lab.dtype})") from exc
    elif isinstance(split, (float, np.floating)) and 0 < split < 1:
        pos = int(round(float(split) * n))
    elif isinstance(split, (int, np.integer)) or (isinstance(split, float) and float(split).is_integer()):
        pos = int(split)
    else:
        raise ValueError("split must be a row number, a fraction in (0, 1) or a value of the row labels (e.g. a "
                         f"date when the data have a date index); got {split!r}")
    if pos < min_rows or n - pos < min_rows:
        raise ValueError(f"the split leaves {pos} rows before and {n - pos} after; each side needs at least "
                         f"{min_rows} rows")
    return pos


def heldout_pseudo_loglik(adjacency, X_train, X_test, alpha: float = 1.0, z_train=None, z_test=None):
    """Held-out pseudo-log-likelihood ``sum_v sum_t log P_hat(x_v | x_N(v)[, z])`` and mean node RMSE
    (with ``z_*``, the combined covariate codes, every node also conditions on the covariates)."""
    names = list(adjacency.index)
    A = adjacency.to_numpy()
    zc = None
    if z_train is not None:
        zc = "__covariates__"
        X_train = X_train.assign(**{zc: np.asarray(z_train)})
        X_test = X_test.assign(**{zc: np.asarray(z_test)})
    ll, rm = 0.0, []
    for i, v in enumerate(names):
        nb = [names[j] for j in np.flatnonzero(A[i])] + ([zc] if zc else [])
        m = EmpiricalConditionalModel(neighbors=nb, alpha=alpha).fit(X_train, X_train[v])
        ll += m.log_likelihood(X_test, X_test[v])
        proba = m.predict_proba(X_test)
        codes = np.clip(np.searchsorted(m.classes_, X_test[v].to_numpy()), 0, len(m.classes_) - 1)
        rm.append(_rmse(codes, proba))
    return float(ll), float(np.mean(rm))


def tune_graph(X, method: str = "global", grid: Optional[Sequence[float]] = None, cv="temporal",
               scoring: str = "log_likelihood", max_degree: int = 4, rule: str = "or", rule_select: str = "best",
               random_state=0, n_jobs: Optional[int] = None, progress: Optional[bool] = None,
               adjust_for=None) -> pd.DataFrame:
    """Choose the graph-level penalty by cross-validation.

    For each value of the method's parameter and each fold, the graph is
    estimated on the training part and scored on the validation part by the
    held-out pseudo-log-likelihood (or the mean node RMSE). Returns one row per
    value with means, standard errors, mean number of edges and the elbow /
    selected flags (``rule_select``: ``"best"``, ``"one_se"`` or ``"elbow"``).
    """
    method = _method(method)
    df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
    df.columns = [str(c) for c in df.columns]
    df = _check_coded(df.reset_index(drop=True))
    from .adjust import combine_covariates

    z = None if adjust_for is None else combine_covariates(pd.DataFrame(adjust_for))
    if z is not None and method != "global":
        raise ValueError("adjust_for is available for method='global'")
    grid = list(grid if grid is not None else DEFAULT_GRID[method])
    splitter = make_cv(cv) if not isinstance(cv, str) or cv != "temporal" else make_cv("temporal", n_splits=5,
                                                                                       gap=10)
    def run_fold(task):
        # all grid values of one fold in the same task: the neighbourhood paths, which do not depend on
        # the penalty, are computed once and reused
        f, (tr, va) = task
        Xtr, Xva = df.iloc[tr].reset_index(drop=True), df.iloc[va].reset_index(drop=True)
        out = []
        ztr, zva = (None, None) if z is None else (z[tr], z[va])
        for val in grid:
            est = make_graph_estimator(method, val, max_degree, rule, random_state)
            est = est.fit(Xtr, Z=ztr) if ztr is not None else est.fit(Xtr)
            ll, rm = heldout_pseudo_loglik(est.adjacency_, Xtr, Xva, z_train=ztr, z_test=zva)
            out.append({"value": val, "fold": f, "pseudo_loglik": ll / len(va), "rmse": rm,
                        "n_edges": len(est.edges())})
        return out

    tasks = list(enumerate(splitter.split(df)))
    rows = [r for part in run_tasks(run_fold, tasks, n_jobs=n_jobs, progress=progress, desc="tuning folds")
            for r in part]
    folds = pd.DataFrame(rows)
    g = folds.groupby("value")
    res = pd.DataFrame({"pseudo_loglik_mean": g["pseudo_loglik"].mean(), "pseudo_loglik_se": g["pseudo_loglik"].sem(),
                        "rmse_mean": g["rmse"].mean(), "rmse_se": g["rmse"].sem(),
                        "n_edges_mean": g["n_edges"].mean()}).reset_index()
    if scoring not in ("log_likelihood", "pseudo_loglik", "likelihood", "rmse"):
        raise ValueError("scoring must be 'pseudo_loglik' (alias 'log_likelihood', 'likelihood') or 'rmse'")
    if rule_select not in ("best", "one_se", "elbow"):
        raise ValueError("rule_select must be 'best', 'one_se' or 'elbow'")
    greater = scoring in ("log_likelihood", "pseudo_loglik", "likelihood")
    col = "pseudo_loglik_mean" if greater else "rmse_mean"
    secol = col.replace("_mean", "_se")
    score = res[col] * (1 if greater else -1)
    best = int(score.idxmax())
    if rule_select == "one_se":
        thr = score[best] - res.loc[best, secol]
        best = int(res[score >= thr].sort_values(["n_edges_mean", "value"], ascending=[True, False]).index[0])
    elif rule_select == "elbow":
        e = elbow_point(res["n_edges_mean"], res[col], greater_is_better=greater)
        best = int(e["index"])
    res["selected"] = False
    res.loc[best, "selected"] = True
    res.attrs.update({"method": method, "parameter": PARAM[method], "scoring": col, "folds": folds})
    return res


@dataclass(eq=False)
class GraphResult(ReportMixin):
    """Everything about an estimated graph, with one-call follow-up analyses.

    Attributes
    ----------
    adjacency : DataFrame (p, p) — the estimated adjacency matrix
    edges : DataFrame — edge list with strength (pseudo-log-likelihood drop when removed)
    method, params : how it was estimated
    estimator : the fitted estimator
    tuning : DataFrame or None — CV table when ``tune=True``
    """

    adjacency: pd.DataFrame
    edges: pd.DataFrame
    method: str
    params: dict
    estimator: object
    X: pd.DataFrame = field(repr=False)
    tuning: Optional[pd.DataFrame] = None
    row_labels: Optional[pd.Index] = field(default=None, repr=False)
    state_labels: dict = field(default_factory=dict, repr=False)
    covariates: Optional[pd.DataFrame] = field(default=None, repr=False)

    def state_label(self, variable: str, code: int) -> str:
        """Meaning of state ``code`` of ``variable`` (the original value or category)."""
        lab = self.state_labels.get(variable)
        return lab[int(code)] if lab and 0 <= int(code) < len(lab) else str(code)

    # ------------------------------------------------------------- reporting
    def _build_report(self) -> Report:
        A = self.adjacency.to_numpy()
        deg = pd.Series(A.sum(1), index=self.adjacency.index)
        r = Report("Graph estimate", METHODS[self.method])
        r.kv("method", self.method)
        r.kv("parameters", ", ".join(f"{k} = {v}" for k, v in self.params.items() if k != "adjusted for"))
        if "adjusted for" in self.params:
            r.kv("adjusted for", self.params["adjusted for"] + " (in every conditional law; not nodes)")
        r.kv("observations (n)", len(self.X))
        r.kv("variables (p)", A.shape[0])
        if self.params.get("tuned") is False:
            r.warning(f"the penalty was not tuned ({PARAM[self.method]} = {self.params.get(PARAM[self.method])}, the "
                      "default); with strong serial dependence the default can add false edges. Use "
                      "fit_graph(X, tune=True).")
        def _st(c):
            lab = self.state_labels.get(c)
            k = int(self.X[c].nunique())
            if lab and lab != [str(i) for i in range(k)]:
                return f"{c} ({'/'.join(lab)})" if len(lab) <= 4 else f"{c} ({lab[0]}/.../{lab[-1]}, {k})"
            return f"{c}:{k}"

        r.kv("states per variable", ", ".join(_st(c) for c in self.X.columns[:12])
             + (" ..." if self.X.shape[1] > 12 else ""))
        r.kv("edges", int(np.triu(A, 1).sum()))
        r.kv("density", float(np.triu(A, 1).sum() / max(A.shape[0] * (A.shape[0] - 1) / 2, 1)))
        r.kv("degree", f"mean {deg.mean():.2f}, max {int(deg.max())}")
        if self.tuning is not None:
            t = self.tuning
            sel = t[t["selected"]].iloc[0]
            r.section(f"Tuning of {t.attrs['parameter']} by cross-validation ({t.attrs['scoring']})")
            show = t.copy()
            show["chosen"] = np.where(show["selected"], "<--", "")
            score_col = [c for c in show.columns if c.endswith("_mean") and not c.startswith("n_edges")]
            cols = ["value"] + score_col[:1] + [c for c in ("n_edges_mean",) if c in show] + ["chosen"]
            r.table(show[cols])
            r.kv(f"chosen {t.attrs['parameter']}", float(sel["value"]))
            best_val = float(t.loc[t[score_col[0]].idxmax(), "value"]) if score_col else float(sel["value"])
            if best_val in (float(t["value"].min()), float(t["value"].max())):
                r.warning(f"the best cross-validated value ({best_val:g}) is at the edge of the grid "
                          f"[{t['value'].min():g}, {t['value'].max():g}]; extend the grid in that direction.")
        r.section("Edge list (strongest first)")
        e = self.edges.copy()
        if len(e):
            e = e.rename(columns={"strength": "LL drop", "cmi": "CMI (nats)", "association": "assoc."})
            if "assoc." in e:
                e["sign"] = np.where(e["assoc."] > 0.02, "+", np.where(e["assoc."] < -0.02, "-", "0"))
            r.table(e, col_floatfmt={"LL drop": ".1f", "CMI (nats)": ".4f", "assoc.": "+.3f"}, max_rows=80)
        else:
            r.text("(no edges)", indent=4)
        iso = list(deg.index[deg == 0])
        if iso:
            r.kv("isolated variables", ", ".join(map(str, iso)))
        if self._details:
            r.section("Neighbourhoods")
            A = self.adjacency
            nb = pd.DataFrame({"node": A.index, "degree": A.sum(1).astype(int).to_numpy(),
                               "neighbours": [", ".join(A.columns[A.loc[v] > 0]) or "-" for v in A.index]})
            r.table(nb, max_rows=200)
        r.reading("an edge u - v means that u and v are dependent given all the other variables (conditional "
                  "dependence). 'LL drop' = loss in pseudo-log-likelihood when the edge is removed: how much the "
                  "data support the edge (it grows with n). 'CMI' = conditional mutual information per observation, "
                  "an effect size comparable across data sets. 'assoc.' = conditional rank correlation of the codes "
                  "(+ the two tend to be high together, - one high when the other is low; only meaningful for "
                  "ordered codes). For the full conditional probabilities use result.conditional_table(variable).")
        return r

    def summary(self) -> str:
        """The text report (same as ``str(result)``)."""
        return str(self._build_report())

    def degrees(self) -> pd.Series:
        return self.adjacency.sum(1).rename("degree")

    def compare(self, true_adjacency) -> dict:
        """Jaccard, Hamming, false positives/negatives against a known graph."""
        A = self.adjacency.to_numpy() > 0
        T = np.asarray(true_adjacency.to_numpy() if hasattr(true_adjacency, "to_numpy") else true_adjacency) > 0
        up = np.triu(np.ones_like(A, bool), 1)
        return {"jaccard": jaccard(A, T), "false_positives": int((A & ~T & up).sum()),
                "false_negatives": int((~A & T & up).sum()), "exact": bool(((A == T) | ~up).all())}

    def plot(self, true_adjacency=None, layout: str = "spring", node_groups=None, title=None,
             kind: str = "diagnostics"):
        """Four diagnostic panels (graph, adjacency by CMI, edge effect sizes, tuning or degrees); with
        ``kind="graph"`` only the graph.

        ``node_groups``: one label per variable (Series indexed by name or list) to colour the nodes.
        """
        if kind == "graph":
            from .plotting import plot_graph

            par = ", ".join(f"{k}={v}" for k, v in self.params.items() if k in ("c", "level"))
            return plot_graph(self.adjacency, weights=self.estimator.edge_strength_, layout=layout,
                              true_adjacency=true_adjacency, node_groups=node_groups,
                              title=title or f"Estimated graph ({self.method}, {par})").figure
        from .figures import graph_result_figure

        return graph_result_figure(self, true_adjacency=true_adjacency, layout=layout, node_groups=node_groups)

    def plot_tuning(self):
        """CV score and number of edges against the penalty (with the selected value)."""
        from .plotting import plot_graph_tuning

        if self.tuning is None:
            raise ValueError("fit_graph(..., tune=True) first.")
        return plot_graph_tuning(self.tuning)

    # ------------------------------------------------------------- analyses
    def _template(self):
        est = make_graph_estimator(self.method, self.params.get(PARAM[self.method]),
                                   self.params.get("max_degree", 4), self.params.get("rule", "or"))
        if self.covariates is not None:
            est.set_params(z_column=Z_COLUMN)
        return est

    @property
    def _Xfit(self) -> pd.DataFrame:
        """The data refitted by the resampling methods: with covariates, their combined code rides along as
        an extra column so that every resample keeps it aligned with the rows."""
        if self.covariates is None:
            return self.X
        from .adjust import combine_covariates

        return self.X.assign(**{Z_COLUMN: combine_covariates(self.covariates)})

    def bootstrap(self, n_boot: int = 200, scheme: str = "subsample", block_size=None, true_adjacency=None,
                  random_state=None, groups=None, n_jobs=None, progress=None):
        """Jaccard concordance of the graph under resampling (see :func:`graph_bootstrap`).

        ``scheme``: ``"subsample"`` (default: half the blocks without replacement; works for time
        series and, with block length 1, for independent rows), ``"stationary"``, ``"mbb"``,
        ``"cbb"`` (with replacement), ``"iid"`` or ``"cluster"`` with ``groups``.
        """
        return graph_bootstrap(self._template(), self._Xfit, n_boot=n_boot, scheme=scheme, block_size=block_size,
                               true_adjacency=true_adjacency, random_state=random_state, groups=groups,
                               n_jobs=n_jobs, progress=progress)

    def convergence(self, sizes=None, n_rep: int = 20, sampling: str = "window", true_adjacency=None,
                    random_state=None, n_jobs=None, progress=None):
        """Raw table of :func:`graph_convergence` (see :meth:`convergence_curve` for the formatted version)."""
        return graph_convergence(self._template(), self._Xfit, sizes=sizes, n_rep=n_rep, sampling=sampling,
                                 true_adjacency=true_adjacency, random_state=random_state, n_jobs=n_jobs,
                                 progress=progress)

    def permutation_test(self, n_perm: int = 999, method: str = "block_conditional", pairs: str = "edges",
                         alpha: float = 0.05, block_size=None, random_state=None, n_jobs=None, progress=None):
        """Raw table of :func:`edge_permutation_test` (see :meth:`test_edges` for the formatted version)."""
        return edge_permutation_test(self.X, self.adjacency, n_perm=n_perm, method=method, pairs=pairs,
                                     alpha=alpha, block_size=block_size, random_state=random_state,
                                     n_jobs=n_jobs, progress=progress, adjust_for=self.covariates)

    def test_edges(self, n_perm: int = 999, method: str = "block_conditional", pairs: str = "edges",
                   alpha: float = 0.05, block_size=None, random_state=None, split=False, n_jobs=None,
                   progress=None):
        """Edge permutation tests with a formatted report (see :func:`tangara.test_edges`).

        With ``split=True`` (or ``"contiguous"``) the graph is re-estimated on the first half of the
        rows (keeps time order) and its edges are tested on the second half; ``split="random"``
        uses a random half (independent rows). Honest p-values, at the price of half the data for
        each step. Otherwise the edges are selected and tested on the same data (post-selection;
        the report says so).
        """
        from .inference import test_edges

        if not split:
            return test_edges(self.X, self.adjacency, n_perm, method, block_size, pairs, alpha, random_state,
                              selected_on="same data", n_jobs=n_jobs, progress=progress, adjust_for=self.covariates)
        n = len(self.X)
        if split == "random":
            perm = _default_rng(random_state).permutation(n)
            a_idx, b_idx, label = perm[: n // 2], perm[n // 2:], "a random half"
        elif split in (True, "contiguous"):
            a_idx, b_idx, label = np.arange(n // 2), np.arange(n // 2, n), "the first half"
        else:
            raise ValueError("split must be False, True/'contiguous' or 'random'")
        first = self._template().fit(self._Xfit.iloc[a_idx].reset_index(drop=True))
        zb = None if self.covariates is None else self.covariates.iloc[b_idx].reset_index(drop=True)
        return test_edges(self.X.iloc[b_idx].reset_index(drop=True), first.adjacency_, n_perm, method, block_size,
                          pairs, alpha, random_state, selected_on=label, n_jobs=n_jobs, progress=progress,
                          adjust_for=zb)

    def convergence_curve(self, sizes=None, n_rep: int = 20, sampling: str = "window", true_adjacency=None,
                          random_state=None, n_jobs=None, progress=None):
        """Jaccard with the full-data graph on growing sub-samples, formatted (see :func:`convergence_curve`)."""
        from .inference import convergence_curve

        return convergence_curve(self._template(), self._Xfit, sizes, n_rep, sampling, true_adjacency, random_state,
                                 n_jobs=n_jobs, progress=progress)

    def samples(self, window: Optional[int] = None, n_windows: Optional[int] = None, gap: int = 0, labels=None,
                shuffle: bool = False, random_state=None, n_jobs=None, progress=None):
        """One graph per time window, with the same method and penalty (see :func:`graph_samples`)."""
        from .change import graph_samples

        return graph_samples(self._Xfit, window=window, n_windows=n_windows, gap=gap, estimator=self._template(),
                             labels=labels, shuffle=shuffle, random_state=random_state, n_jobs=n_jobs,
                             progress=progress)

    def scan_change(self, window: Optional[int] = None, n_windows: Optional[int] = None, gap: int = 0,
                    min_size: int = 3, n_perm: int = 499, labels=None, permutation: str = "auto",
                    random_state=None, n_jobs=None, progress=None):
        """Change-point scan of the graph along time (see :func:`scan_graph_change`)."""
        from .change import scan_graph_change

        if labels is None:
            labels = self.row_labels
        smp = self.samples(window, n_windows, gap, labels, n_jobs=n_jobs, progress=progress)
        return scan_graph_change(sample=smp, min_size=min_size,
                                 n_perm=n_perm, permutation=permutation, random_state=random_state)

    def test_change(self, split, window: Optional[int] = None, n_windows: Optional[int] = None, gap: int = 0,
                    labels=None, n_perm: int = 999, permutation: str = "auto", random_state=None, n_jobs=None,
                    progress=None):
        """Test whether the graph before ``split`` differs from the graph after it.

        ``split`` is a row position, a fraction in (0, 1) of the series, or a
        value of ``labels`` (e.g. a date):
        windows that end before it form sample A, windows that start at or
        after it form sample B (a window that straddles the split is dropped).
        """
        from .change import test_graph_change

        if labels is None:
            labels = self.row_labels
        smp = self.samples(window, n_windows, gap, labels, n_jobs=n_jobs, progress=progress)
        pos = split_position(len(self.X), split, labels)
        before = (smp.windows["end"] <= pos).to_numpy()
        after = (smp.windows["start"] >= pos).to_numpy()
        return test_graph_change(smp.subset(before), smp.subset(after), labels=["before", "after"], n_perm=n_perm,
                                 permutation=permutation, random_state=random_state)

    def communities(self, method: str = "louvain", weight: Optional[str] = "strength", resolution: float = 1.0,
                    n_starts: Optional[int] = None, n_communities: Optional[int] = None, random_state=0):
        """Communities (blocks of mutually dependent variables) of the estimated graph.

        Returns a :class:`~tangara.communities.Communities` with ``report()``, ``table()``,
        ``roles()``, ``compare(labels)``, ``stability(n_boot)``, ``test(n_perm)`` and ``plot()``.
        Edge weights are the edge strengths (``weight="strength"``), the conditional mutual
        information (``"cmi"``) or none. See :func:`tangara.find_communities`.
        """
        from .community import find_communities

        return find_communities(self, method=method, weight=weight, resolution=resolution, n_starts=n_starts,
                                n_communities=n_communities, random_state=random_state)

    def structure(self, n_null: int = 200, n_boot: int = 0, n_key=None, communities=None, scheme: str = "subsample",
                  block_size=None, random_state=None, n_jobs=None, progress=None):
        """Centralities, key nodes, bridges, motifs and (with ``n_boot``) their bootstrap stability
        (see :func:`tangara.analyze_graph`). ``communities=True`` colours the nodes by community."""
        from .structure import analyze_graph

        return analyze_graph(self, n_null=n_null, n_boot=n_boot, n_key=n_key, communities=communities,
                             scheme=scheme, block_size=block_size, random_state=random_state, n_jobs=n_jobs,
                             progress=progress)

    def test_interaction(self, u, v, conditioning=None, n_perm: int = 999, n_boot: int = 200, block_size=None,
                         random_state=None):
        """Is the interaction of the pair ``u - v`` significant given its Markov blanket?

        Estimates the interaction lambda (conditional log odds ratio, log-linear model
        [uS][vS][uv]) with a block-bootstrap interval and tests lambda = 0 by a likelihood
        ratio (chi-square) and a block permutation. ``S`` defaults to the neighbours of ``u``
        and ``v`` in this graph. See :func:`tangara.test_interaction`.
        """
        from .interaction import test_interaction

        return test_interaction(self.X, u, v, conditioning=conditioning, adjacency=self.adjacency, n_perm=n_perm,
                                n_boot=n_boot, block_size=block_size, random_state=random_state,
                                adjust_for=self.covariates)

    def test_dependence_change(self, split=None, groups=None, labels=None, edges=None, n_boot: int = 300,
                               block_size=None, random_state=None, conditioning: str = "neighbours",
                               n_jobs=None, progress=None):
        """Did the interactions change between periods, with the marginals held fixed?

        Each edge of this graph is tested for a change of its interaction lambda between the
        periods (before/after ``split``, or ``groups``); the marginal distributions and the
        dependence on the other neighbours are free to change. This separates a change of
        dependence from a change of marginals provided the graph has all the neighbours of the
        pair and each period is homogeneous (``conditioning="all"`` re-tests with every other
        variable in S). See :func:`tangara.test_dependence_change`.
        """
        from .interaction import test_dependence_change

        return test_dependence_change(self.X, split=split, groups=groups,
                                      labels=labels if labels is not None else self.row_labels,
                                      adjacency=self.adjacency, edges=edges, n_boot=n_boot, block_size=block_size,
                                      random_state=random_state, conditioning=conditioning, n_jobs=n_jobs,
                                      progress=progress, adjust_for=self.covariates)

    def conditional_table(self, node: str) -> pd.DataFrame:
        """``P(node = a | neighbours)`` estimated on all data, one row per neighbour configuration."""
        if node not in self.adjacency.index:
            raise KeyError(f"{node!r} is not a variable; choose one of {list(self.adjacency.index)}")
        nb = [c for c in self.adjacency.columns if self.adjacency.loc[node, c]]
        tab = EmpiricalConditionalModel(neighbors=nb).fit(self.X, self.X[node]).conditional_table()
        for c in nb:  # neighbour states by their labels
            tab[c] = [self.state_label(c, k) for k in tab[c]]

        def ren(c):
            if isinstance(c, str) and c.startswith("P(y="):
                return f"P({node}={self.state_label(node, int(c[4:-1]))})"
            return c

        return tab.rename(columns=ren)

    def to_networkx(self):
        """The graph as a ``networkx.Graph`` with edge attributes (strength, cmi, association)."""
        import networkx as nx

        G = nx.Graph()
        G.add_nodes_from(self.adjacency.index)
        for row in self.edges.to_dict("records"):
            G.add_edge(row.pop("u"), row.pop("v"), **row)
        return G

    def export(self, path: Optional[str] = None, format: Optional[str] = None, communities=None, node_data=None):
        """Write the graph to GraphML / GEXF / CSV / JSON / GML, or return a NetworkX graph (see
        :func:`tangara.export_graph`). Node attributes include the state labels of each variable."""
        from .inputs import export_graph

        nd = pd.DataFrame({"states": [len(self.state_labels.get(c, [])) or int(self.X[c].nunique())
                                      for c in self.adjacency.index],
                           "state_labels": ["|".join(self.state_labels.get(c, [])) for c in self.adjacency.index]},
                          index=self.adjacency.index)
        if node_data is not None:
            nd = nd.join(node_data, how="left")
        return export_graph(self, path, format, communities, nd)

    def summary_frame(self) -> pd.DataFrame:
        """One row per edge with all its numbers (for tables in papers)."""
        return self.edges.copy()


def edge_effects(X: pd.DataFrame, adjacency: pd.DataFrame, edges: pd.DataFrame, Z=None) -> pd.DataFrame:
    """Add effect sizes to an edge table.

    * ``cmi``: conditional mutual information I(u; v | other neighbours) in nats per observation
      (symmetrised: mean of the two directions). Comparable across data sets of different size,
      unlike the log-likelihood drop, which grows with n.
    * ``association``: sign and size of the conditional association, the size-weighted mean over the
      strata of the other neighbours of Spearman's correlation between the codes of u and v
      (meaningful when codes are ordered, e.g. quantile bins; for nominal variables read only cmi).
    """
    from scipy.stats import spearmanr

    from .inference import _cmi, _config

    if edges is None or len(edges) == 0:
        out = pd.DataFrame(columns=["u", "v", "strength"]) if edges is None else edges.copy()
        out["cmi"] = pd.Series(dtype=float)
        out["association"] = pd.Series(dtype=float)
        return out
    from .adjust import append_covariates

    names = list(adjacency.index)
    Xa, zi = append_covariates(X[names].to_numpy(np.int64), Z)
    ns = Xa.max(0) + 1
    A = adjacency.to_numpy()
    zs = [] if zi is None else [zi]
    cmi, assoc = [], []
    for u, v in zip(edges["u"], edges["v"]):
        iu, iv = names.index(u), names.index(v)
        vals = []
        for a, b in ((iu, iv), (iv, iu)):
            S = [k for k in np.flatnonzero(A[b]) if k != a] + zs
            sc = _config(Xa, S, ns)
            _, s_codes = np.unique(sc, return_inverse=True)
            vals.append(_cmi(s_codes, Xa[:, a], Xa[:, b], int(s_codes.max()) + 1, int(ns[a]), int(ns[b])))
        cmi.append(float(np.mean(vals)))
        S = sorted({k for k in np.r_[np.flatnonzero(A[iu]), np.flatnonzero(A[iv])] if k not in (iu, iv)}) + zs
        sc = _config(Xa, S, ns)
        num = den = 0.0
        for g in np.unique(sc):
            m = sc == g
            if m.sum() < 10:
                continue
            x, y = Xa[m, iu], Xa[m, iv]
            if x.std() == 0 or y.std() == 0:
                continue
            r = spearmanr(x, y).statistic
            if np.isfinite(r):
                num += m.sum() * r
                den += m.sum()
        assoc.append(num / den if den > 0 else np.nan)
    out = edges.copy()
    out["cmi"] = cmi
    out["association"] = assoc
    return out


def _warn_index(idx) -> None:
    """Warnings about the row index of a time series (order and repeated times)."""
    from .formatting import data_warning

    if isinstance(idx, pd.DatetimeIndex) or (not isinstance(idx, pd.RangeIndex) and pd.api.types.is_numeric_dtype(idx)):
        if not idx.is_monotonic_increasing:
            data_warning("the rows are not in time order (the index is not increasing). The graph does not depend "
                         "on the order, but every time-series tool does (blocks, windows, splits by date). Sort "
                         "first: X = X.sort_index(), or tg.format_data(data, time='date').", stacklevel=4)
        dup = int(idx.duplicated().sum())
        if dup:
            data_warning(f"{dup} repeated times in the index; if they are repeated measurements of the same moment, "
                         "aggregate them first (X.groupby(level=0).last()).", stacklevel=4)


Z_COLUMN = "__covariates__"  # column that carries the combined covariate code through resampling


def _state_labels(df: pd.DataFrame) -> dict:
    """Meaning of the codes 0..K-1 of every column: from ``tg.prepare`` (``attrs``), from the categories of
    text/categorical columns, or the original integer values."""
    given = dict(df.attrs.get("state_labels") or {})
    out = {}
    for c in df.columns:
        if c in given:
            out[c] = [str(x) for x in given[c]]
            continue
        x = df[c].dropna()
        if isinstance(x.dtype, pd.CategoricalDtype):
            cats = [v for v in x.cat.categories if (x == v).any()]
            out[c] = [str(v) for v in cats]
        elif not pd.api.types.is_numeric_dtype(x) or pd.api.types.is_bool_dtype(x):
            out[c] = [str(v) for v in pd.Categorical(x).categories]
        else:
            out[c] = [str(int(v)) if float(v).is_integer() else str(v) for v in np.unique(x.to_numpy())]
    return out


def _check_coded(df: pd.DataFrame) -> pd.DataFrame:
    """Accept integer codes; encode text/categorical/boolean columns; refuse continuous or missing data.

    The meaning of each code is kept in ``out.attrs["state_labels"]``. Error messages say what is wrong,
    in which column, and how to fix it (see :func:`tangara.check_data`).
    """
    if df.shape[1] < 2:
        raise ValueError(f"need at least 2 variables (columns) to estimate a graph; got {df.shape[1]}. "
                         "Expected input: one row per time point (or unit), one column per variable. "
                         "Run tg.check_data(X) for a full diagnosis.")
    if df.columns.duplicated().any():
        raise ValueError("duplicated column names: " + ", ".join(df.columns[df.columns.duplicated()].unique()))
    if df.isna().any().any():
        bad = ", ".join(f"{c} ({int(df[c].isna().sum())} missing)" for c in df.columns[df.isna().any()])
        raise ValueError(f"missing values in {bad}. tangara needs complete rows. Either drop those rows "
                         "(X = X.dropna(), or tg.prepare(data, missing='drop')) or treat 'missing' as one more state "
                         "(tg.prepare(data, missing='state')) when being missing is informative. To fill them in, see "
                         "the extra example tg.impute_missing ('Can I use tangara for missing data?').")
    labels = _state_labels(df)
    out = df.copy()
    for c in df.columns:
        x = df[c]
        if not pd.api.types.is_numeric_dtype(x) or pd.api.types.is_bool_dtype(x):
            if not isinstance(x.dtype, pd.CategoricalDtype) and not pd.api.types.is_bool_dtype(x):
                from .formatting import _to_number

                if x.nunique() > 12 and _to_number(x, None) is not None:
                    raise ValueError(f"column {c!r} holds numbers written as text (e.g. {x.iloc[0]!r}); read them as "
                                     "numbers and discretise: tg.format_data(data) converts '1,5'-style text, then "
                                     "X, coding = tg.prepare(formatted.X, n_states=3).")
                txt = x.astype(str)
                if txt.str.strip().str.lower().nunique() < txt.nunique():
                    from .formatting import data_warning

                    data_warning(f"column {c!r} has spelling variants of the same state (spaces or upper/lower case, "
                                 f"e.g. {sorted(txt.unique())[:4]}); they are treated as different states. Unify "
                                 "them with tg.format_data(data).", stacklevel=4)
            if not isinstance(x.dtype, pd.CategoricalDtype) and x.nunique() > max(20, len(x) // 5):
                raise ValueError(f"column {c!r} is text with {x.nunique()} distinct values in {len(x)} rows: it looks "
                                 "like an identifier or free text, not a discrete state. Remove it or group its "
                                 "values; tg.check_data(X) lists every column.")
            cat = pd.Categorical(x)
            codes = pd.Series(cat.codes, index=x.index)
            used = np.unique(codes.to_numpy())
            out[c] = np.searchsorted(used, codes.to_numpy()).astype(np.int64)
        elif not np.all(np.mod(x.to_numpy(float), 1) == 0):
            ex = ", ".join(f"{v:g}" for v in x[np.mod(x.to_numpy(float), 1) != 0].head(3))
            raise ValueError(f"column {c!r} is continuous (values such as {ex}); tangara works with discrete states. "
                             f"Discretise first, e.g. X, coding = tg.prepare(data, n_states=3) (quantile bins) "
                             f"or tg.preprocessing.binarize(data)")
        else:
            # states are labels: map the observed codes to 0..K-1 so that unused codes (1-based or gapped
            # coding) do not inflate the number of configurations and the penalty
            out[c] = np.unique(x.to_numpy(), return_inverse=True)[1].astype(np.int64)
    const = [c for c in out.columns if out[c].nunique() < 2 and c != Z_COLUMN]
    if const:
        raise ValueError("constant columns carry no information about dependence: " + ", ".join(const)
                         + ". Remove them, e.g. X = X.drop(columns=[...])")
    from .formatting import data_warning

    many = [f"{c} ({out[c].nunique()})" for c in out.columns if c != Z_COLUMN and out[c].nunique() > 12]
    if many:
        data_warning("columns with many states make the conditional tables sparse: " + ", ".join(many)
                     + ". Use fewer states, e.g. X, coding = tg.prepare(data, n_states=3).", stacklevel=4)
    rare = [c for c in out.columns if c != Z_COLUMN and (out[c].value_counts() < 5).any()]
    if rare:
        data_warning("some states occur fewer than 5 times (" + ", ".join(rare[:8]) + (" ..." if len(rare) > 8 else "")
                     + "): their conditional probabilities are poorly estimated. Merge rare states or use fewer "
                     "(tg.prepare(data, n_states=2 or 3)).", stacklevel=4)
    if len(out) < 100:
        data_warning(f"only {len(out)} rows: expect a sparse graph and wide intervals (hundreds of rows are usual).",
                     stacklevel=4)
    out.attrs["state_labels"] = {c: labels[c] for c in out.columns}
    return out


def fit_graph(X, method: str = "global", c: Optional[float] = None, tune: bool = False, grid=None,
              cv="temporal", scoring: str = "log_likelihood", rule_select: str = "best", max_degree: int = 4,
              rule: str = "or", random_state=0, n_jobs: Optional[int] = None,
              progress: Optional[bool] = None, adjust_for=None, adjust_states: int = 3) -> GraphResult:
    """Estimate the Markov graph of a multivariate discrete series in one call.

    Parameters
    ----------
    X : DataFrame (rows = time, columns = variables) of integer-coded states
    method : {"global", "nodewise", "greedy"}, default="global"
        (``"neighborhood"`` is accepted as the old name of ``"nodewise"``)
        See :data:`METHODS`. ``"global"`` is the estimator of Leonardi &
        Severino (2023), consistent under psi-mixing.
    c : value of the method's parameter (``c`` for global/neighborhood,
        ``level`` for greedy). Ignored when ``tune=True``.
    tune : choose the parameter by cross-validation (:func:`tune_graph`)
    cv, scoring, rule_select, grid : tuning options
    max_degree : maximum neighbourhood size searched
    rule : "or"/"and" for the node-wise methods
    n_jobs, progress : parallel tuning folds and progress bar (see :func:`tangara.set_config`)
    adjust_for : covariates (confounders) every node conditions on, which are not nodes of the graph:
        column names of ``X`` (removed from the nodes), calendar shortcuts (``"trend"``, ``"weekday"``,
        ``"month"``, ... see :mod:`tangara.adjust`) or Series/DataFrames with one row per observation.
        Edges then mean dependence beyond the covariates, and every follow-up test conditions on them too.
        Only for ``method="global"``.
    adjust_states : quantile bins for numeric covariates (and periods of ``"trend"``)
    """
    method = _method(method)
    df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
    df.columns = [str(col) for col in df.columns]
    row_labels = None if isinstance(df.index, pd.RangeIndex) else df.index.copy()
    _warn_index(df.index)
    Z = None
    if adjust_for is not None:
        from .adjust import covariate_frame

        if method != "global":
            raise ValueError("adjust_for is available for method='global' (the estimator whose criterion takes "
                             "the covariates into the conditional laws)")
        Z, _, used = covariate_frame(adjust_for, df, adjust_states, df.index)
        df = df.drop(columns=used)
    df = df.reset_index(drop=True)
    df = _check_coded(df)
    tuning = None
    if tune:
        tuning = tune_graph(df, method, grid, cv, scoring, max_degree, rule, rule_select, random_state,
                            n_jobs=n_jobs, progress=progress, adjust_for=Z)
        c = float(tuning.loc[tuning["selected"], "value"].iloc[0])
    est = make_graph_estimator(method, c, max_degree, rule, random_state)
    est = est.fit(df, Z=Z) if Z is not None else est.fit(df)
    value = c if c is not None else {"global": 0.5, "nodewise": 0.5, "greedy": 0.01}[method]
    params = {PARAM[method]: value, "max_degree": max_degree}
    if method != "global":
        params["rule"] = rule
    if c is None and not tune:
        params["tuned"] = False
    labels = dict(df.attrs.get("state_labels", {}))
    if Z is not None:
        params["adjusted for"] = "; ".join(Z.attrs.get("adjust_for", list(Z.columns)))
    return GraphResult(est.adjacency_, edge_effects(df, est.adjacency_, est.edge_table(), Z), method, params, est,
                       df, tuning, row_labels, labels, Z)


@dataclass(eq=False)
class TemporalAnalysis(ReportMixin):
    """Output of :func:`analyze_temporal`.

    Attributes
    ----------
    tests : DataFrame, one row per variable (ACF, Ljung-Box, runs, Markov order, block length)
    mixing : DataFrame, one row per variable (fitted psi-mixing decay)
    markov : dict, joint-chain diagnostics (irreducibility, rho, relaxation time, psi)
    psi_tables : dict variable -> DataFrame of psi_hat(l) with its permutation noise floor
    """

    tests: pd.DataFrame
    mixing: pd.DataFrame
    markov: dict
    X: pd.DataFrame = field(repr=False)
    psi_tables: dict = field(default_factory=dict, repr=False)
    nlags: int = 20

    def _build_report(self) -> Report:
        t, m = self.tests, self.mixing
        r = Report("Temporal analysis", "serial dependence (ACF, Ljung-Box), block length and psi-mixing, "
                                        "per variable")
        r.kv("observations (n)", len(self.X))
        r.kv("variables (p)", t.shape[0])
        r.kv("dependent (LB p<.05)", f"{int((t['verdict'] == 'dependent').sum())} of {len(t)} (codes or |x|)")
        r.kv("median lag-1 ACF", float(t["acf_lag1"].median()))
        r.kv("median PW block", f"{float(t['block_length_sb'].median()):.1f}")
        r.kv("psi decays (marginal)", f"{int(m['no_evidence_against'].sum())} of {len(m)} variables")
        r.section(f"Per-variable tests (Ljung-Box at lag {self.nlags})")
        cols = {"variable": t["variable"], "ACF(1)": t["acf_lag1"],
                "LB p": [format_pvalue(v) for v in t["ljung_box_p"]],
                "LB |x| p": [format_pvalue(v) for v in t["ljung_box_extreme_p"]],
                "block": t["block_length_sb"], "verdict": t["verdict"]}
        if self._details:
            cols = {"variable": t["variable"], "ACF(1)": t["acf_lag1"], "lags>band": t["acf_lags_outside_band"],
                    "LB p": cols["LB p"], "LB |x| p": cols["LB |x| p"],
                    "runs p": [format_pvalue(v) for v in t["runs_p"]] if "runs_p" in t else np.nan,
                    "Markov ord.": t["markov_order_bic"], "block": t["block_length_sb"],
                    "rho": m["rho"].to_numpy() if "rho" in m else np.nan, "psi fit": m["condition"].to_numpy(),
                    "verdict": t["verdict"]}
        r.table(pd.DataFrame(cols), col_floatfmt={"block": ".1f", "rho": ".3f"})
        mk = self.markov
        if self._details:
            r.section("Joint Markov chain (all variables together)")
            if "rho" in mk and mk.get("n_states", 0) >= 2:
                r.kv("observed states", f"{mk['n_states_raw']} ({mk['n_states']} after lumping rare states)")
                r.kv("irreducible", mk["irreducible"])
                r.kv("aperiodic", mk["aperiodic"])
                r.kv("rho (2nd eigenvalue)", mk["rho"])
                r.kv("relaxation time", mk["relaxation_time"])
                if not mk["reliable"]:
                    r.warning("few transitions per state: the joint-chain numbers are rough.")
            else:
                r.text("not estimable: " + str(mk.get("error", "too few observations per joint state")), indent=3)
        reading = ("ACF(1) is the lag-1 autocorrelation. LB p is the Ljung-Box p-value of the codes (small = serial "
                   "dependence); 'LB |x| p' is the same test on the distance of the code from its median, which "
                   "detects volatility clustering (calm and turbulent periods). 'block' is the Politis-White block "
                   "length used by the graph bootstrap (the edge and interaction tests use the larger, conservative "
                   "rule of tg.block_lengths(X)). 'psi decays' counts variables whose marginal psi-mixing "
                   "coefficient psi(l) decays with the lag: no evidence against the mixing condition of Leonardi & "
                   "Severino (2023), though not a proof of it (the condition is about the joint process).")
        if self._details:
            reading += (" Details: 'lags>band' counts ACF lags outside the Bartlett 95% band; the runs test checks "
                        "the order of the codes; 'Markov ord.' is the BIC order of each variable as a chain (0 = "
                        "independent over time); rho is the fitted rate in psi(l) ~ C rho^l (closer to 1 = slower "
                        "mixing).")
        else:
            reading += " report(details=True) adds the runs test, Markov order, psi-mixing fit and the joint chain."
        r.reading(reading)
        return r

    def summary(self) -> str:
        """The text report (same as ``str(analysis)``)."""
        return str(self._build_report())

    def plot(self, variable: Optional[str] = None, max_lag: int = 30, columns=None, kind: Optional[str] = None):
        """Figures of the analysis.

        * ``plot()`` – overview of all variables (ACF heat-map, Ljung-Box,
          psi-mixing decay, block lengths);
        * ``plot(variable="x")`` – six-panel detail for one variable (series,
          ACF, PACF, Ljung-Box by lag, psi decay with fitted rate, transition matrix);
        * ``plot(kind="grid")`` – small multiples of the ACF of every variable.
        """
        from .plotting import plot_temporal_analysis, plot_temporal_overview, plot_temporal_variable

        if variable is not None:
            return plot_temporal_variable(self, variable, max_lag=max_lag)
        if kind == "grid" or columns is not None:
            return plot_temporal_analysis(self, max_lag=max_lag, columns=columns)
        return plot_temporal_overview(self, max_lag=max_lag)


def analyze_temporal(X, nlags: int = 20, max_lag_mixing: Optional[int] = None, max_order: int = 2,
                     random_state=0) -> TemporalAnalysis:
    """Dependence and mixing diagnostics for every variable (and the joint chain when feasible).

    ``max_lag_mixing`` defaults to ``min(n / 10, max(30, 3 x median Politis-White block))``.
    Print the result for a formatted report; ``.plot()`` for figures.
    """
    df = pd.DataFrame(X).reset_index(drop=True)
    df.columns = [str(c) for c in df.columns]
    df = _check_coded(df)
    tests = temporal_report(df, nlags=nlags, max_order=max_order)
    if max_lag_mixing is None:
        max_lag_mixing = int(min(len(df) // 10, max(30, 3 * tests["block_length_sb"].median())))
    rows, tables = [], {}
    for c in df.columns:
        t = psi_coefficients(df[[c]], max_lag=max_lag_mixing, n_null=30, random_state=random_state)
        tables[c] = t
        rows.append({"variable": c, **fit_mixing_rate(t)})
    try:
        mk = markov_mixing(df, max_lag=max_lag_mixing)
    except ValueError as exc:
        mk = {"error": str(exc)}
    return TemporalAnalysis(tests, pd.DataFrame(rows), mk, df, tables, nlags)

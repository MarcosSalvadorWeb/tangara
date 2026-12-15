"""Has the graph changed? Tests on samples of graphs.

The idea follows Cerqueira, Fraiman, Vargas & Leonardi (2017), *A test of
hypotheses for random graph distributions built from EEG data*, IEEE
Transactions on Network Science and Engineering 4(2): 75-82 (arXiv:1504.06478).
Instead of one graph per period we build a *sample* of graphs per period and
compare the samples.

Notation
--------
A sample of ``m`` graphs on ``p`` nodes is ``g^1, ..., g^m``, each a 0/1
adjacency matrix. Its **mean graph** is

    gbar_ij = (1/m) sum_k g^k_ij        (proportion of graphs that contain edge ij)

and the distance between two samples A and B is the L1 distance between their
mean graphs,

    W(A, B) = sum_{i<j} | gbar^A_ij - gbar^B_ij |.

Under ``H0: both samples come from the same distribution on graphs`` the labels
"A" and "B" are exchangeable, so the p-value is obtained by pooling the
``m_A + m_B`` graphs, re-splitting them at random into groups of sizes
``m_A`` and ``m_B`` and recomputing ``W`` (permutation test).

A second statistic uses the Jaccard index ``J``:

    D_J = mean J(within the same period) - mean J(between periods),

which is positive when graphs of the same period resemble each other more than
graphs of different periods.

Where do the graph samples come from?
-------------------------------------
* **Time series** – the series is cut into consecutive, non-overlapping
  windows (optionally separated by a ``gap``) and one graph is estimated per
  window (:func:`graph_samples`). If the windows are long compared with the
  mixing time of the process, window graphs are approximately independent.
* **Independent rows** – rows are shuffled and split into disjoint chunks
  (``shuffle=True``).

Functions
---------
graph_samples        one graph per window / chunk
test_graph_change    two-sample (or k-sample) test: W and D_J with permutation p-values
scan_graph_change    where did it change? Maximum of a standardised W over split points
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
from ._utils import no_cache
from .inference import jaccard


# --------------------------------------------------------------------------- samples of graphs
@dataclass(eq=False)
class GraphSample(ReportMixin):
    """A sample of graphs on the same nodes.

    Attributes
    ----------
    adjacencies : ndarray (m, p, p) of 0/1
    names : node names
    windows : DataFrame with ``start``, ``end`` (row positions) and ``label`` per graph
    """

    adjacencies: np.ndarray
    names: list
    windows: pd.DataFrame
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return self.adjacencies.shape[0]

    @property
    def mean_graph(self) -> pd.DataFrame:
        """Proportion of graphs of the sample that contain each edge."""
        return pd.DataFrame(self.adjacencies.mean(0), index=self.names, columns=self.names)

    def subset(self, mask) -> "GraphSample":
        mask = np.asarray(mask)
        meta = dict(self.meta)
        if "marginals" in meta:
            meta["marginals"] = meta["marginals"][mask]
        return GraphSample(self.adjacencies[mask], self.names, self.windows[mask].reset_index(drop=True), meta)

    def jaccard_matrix(self) -> np.ndarray:
        m = len(self)
        J = np.eye(m)
        for a, b in combinations(range(m), 2):
            J[a, b] = J[b, a] = jaccard(self.adjacencies[a], self.adjacencies[b])
        return J

    def edge_frequency_table(self, min_freq: float = 0.0) -> pd.DataFrame:
        g = self.adjacencies.mean(0)
        iu = np.triu_indices(len(self.names), 1)
        df = pd.DataFrame({"u": np.array(self.names)[iu[0]], "v": np.array(self.names)[iu[1]],
                           "frequency": g[iu]})
        return df[df["frequency"] > min_freq].sort_values("frequency", ascending=False).reset_index(drop=True)

    def _build_report(self) -> Report:
        J = self.jaccard_matrix()
        off = J[np.triu_indices(len(self), 1)]
        r = Report("Sample of graphs", f"{len(self)} graphs on {len(self.names)} nodes")
        r.kv("source", self.meta.get("source", "-"))
        r.kv("window length", self.meta.get("window", "-"))
        r.kv("edges per graph", float(np.mean([np.triu(A, 1).sum() for A in self.adjacencies])))
        r.kv("mean pairwise Jaccard", float(off.mean()) if len(off) else float("nan"))
        r.section("Most frequent edges")
        r.table(self.edge_frequency_table(0.0).head(15))
        r.reading("frequency = proportion of windows whose graph contains the edge (the mean graph). Edges "
                  "near 1 are persistent; edges near 0.5 come and go.")
        return r

    def plot(self, **kwargs):
        from .plotting import plot_graph_sample

        return plot_graph_sample(self, **kwargs)


def _frame(X) -> pd.DataFrame:
    df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
    df.columns = [str(c) for c in df.columns]
    return df


def _template(estimator, method, c, max_degree):
    if estimator is not None:
        return estimator
    from .api import make_graph_estimator

    return make_graph_estimator(method, c, max_degree)


def graph_samples(X, window: Optional[int] = None, n_windows: Optional[int] = None, gap: int = 0,
                  estimator=None, method: str = "global", c: Optional[float] = None, max_degree: int = 4,
                  shuffle: bool = False, labels=None, random_state=None, n_jobs: Optional[int] = None,
                  progress: Optional[bool] = None) -> GraphSample:
    """Estimate one graph per window (time series) or per chunk (independent rows).

    Parameters
    ----------
    X : DataFrame (rows = observations, columns = variables) of discrete states
    window : int, optional
        Rows per window. Give ``window`` or ``n_windows``.
    n_windows : int, optional
        Number of windows; ``window = (n - gap*(n_windows-1)) // n_windows``.
    gap : int, default=0
        Rows discarded between consecutive windows (reduces dependence between
        window graphs; a good choice is the mixing time / Politis-White length).
    estimator : graph estimator template, optional
        Default: ``make_graph_estimator(method, c, max_degree)``. **Keep the
        penalty fixed across windows** – tune it once on the full data.
    shuffle : bool, default=False
        Shuffle the rows first (only for independent observations).
    labels : sequence, optional
        Row labels (e.g. dates); the window label is the label of its first row.
    n_jobs, progress : parallel fits of the windows and progress bar (see :func:`tangara.set_config`)

    Returns
    -------
    GraphSample
    """
    from .api import _check_coded

    df = _check_coded(_frame(X).reset_index(drop=True))
    n = len(df)
    if gap < 0:
        raise ValueError("gap must be >= 0")
    if n_windows is not None and n_windows < 2:
        raise ValueError("n_windows must be at least 2")
    lab = np.arange(n) if labels is None else np.asarray(labels)
    if len(lab) != n:
        raise ValueError(f"labels has length {len(lab)} but X has {n} rows")
    if shuffle:
        perm = _default_rng(random_state).permutation(n)
        df, lab = df.iloc[perm].reset_index(drop=True), lab[perm]
    if window is None:
        if n_windows is None:
            raise ValueError("give window or n_windows")
        window = (n - gap * (n_windows - 1)) // n_windows
    if window < 10:
        raise ValueError(f"window={window} rows is too short to estimate a graph")
    tpl = _template(estimator, method, c, max_degree)
    codes = df.to_numpy()
    K = [int(codes[:, j].max()) + 1 for j in range(codes.shape[1])]
    marg_index = [(c, a) for c, k in zip(df.columns, K) for a in range(k)]
    mats, rows, margs = [], [], []
    starts = list(range(0, n - window + 1, window + gap))

    def fit_one(s0):
        with no_cache():
            return clone(tpl).fit(df.iloc[s0:s0 + window].reset_index(drop=True)).adjacency_.to_numpy().astype(
                np.int8)

    fits = run_tasks(fit_one, starts, n_jobs=n_jobs, progress=progress, desc="window graphs")
    for s, A in zip(starts, fits):
        mats.append(A)
        w_codes = codes[s:s + window]
        margs.append(np.concatenate([np.bincount(w_codes[:, j], minlength=K[j]) / window
                                     for j in range(codes.shape[1])]))
        rows.append({"start": s, "end": s + window, "label": lab[s], "label_end": lab[s + window - 1],
                     "n_edges": int(np.triu(A, 1).sum())})
    if len(mats) < 2:
        raise ValueError("fewer than two windows: decrease window or gap")
    return GraphSample(np.stack(mats), list(df.columns), pd.DataFrame(rows),
                       {"source": "shuffled chunks" if shuffle else "consecutive windows", "window": window,
                        "gap": gap, "marginals": np.vstack(margs), "marg_index": marg_index})


def _block_permutation(m: int, block: int, rng) -> np.ndarray:
    """Permutation of range(m) that shuffles blocks of `block` consecutive positions (order kept inside)."""
    blocks = [np.arange(s0, min(s0 + block, m)) for s0 in range(0, m, block)]
    return np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])


def _restack(F: np.ndarray, p: int) -> np.ndarray:
    """(m, p(p-1)/2) upper-triangle rows back to (m, p, p) symmetric adjacencies."""
    iu = np.triu_indices(p, 1)
    out = np.zeros((F.shape[0], p, p))
    out[:, iu[0], iu[1]] = F
    return out + out.transpose(0, 2, 1)


def _as_stack(s) -> np.ndarray:
    if isinstance(s, GraphSample):
        return s.adjacencies.astype(float)
    a = np.asarray(s, dtype=float)
    if a.ndim != 3:
        raise ValueError("a sample of graphs must be a GraphSample or an array (m, p, p)")
    return a


# --------------------------------------------------------------------------- statistics
def cerqueira_w(sample_a, sample_b) -> float:
    """``W = sum_{i<j} |gbar^A_ij - gbar^B_ij|`` (Cerqueira et al., 2017)."""
    A, B = _as_stack(sample_a), _as_stack(sample_b)
    iu = np.triu_indices(A.shape[1], 1)
    return float(np.abs(A.mean(0)[iu] - B.mean(0)[iu]).sum())


def _upper_flat(stack: np.ndarray) -> np.ndarray:
    iu = np.triu_indices(stack.shape[1], 1)
    return stack[:, iu[0], iu[1]] > 0


def _jaccard_matrix_flat(F: np.ndarray) -> np.ndarray:
    inter = F.astype(float) @ F.T.astype(float)
    sizes = F.sum(1).astype(float)
    union = sizes[:, None] + sizes[None, :] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        J = np.where(union > 0, inter / union, 1.0)
    return J


def _k_sample_w(F: np.ndarray, groups: np.ndarray, ks: Sequence) -> float:
    """k-sample version: sum_g (m_g/m) sum_{i<j} |gbar^g - gbar| (= 2 m_A m_B / m^2 * W for k = 2)."""
    overall = F.mean(0)
    m = len(groups)
    return float(sum((groups == g).sum() / m * np.abs(F[groups == g].mean(0) - overall).sum() for g in ks))


def _jaccard_contrast(J: np.ndarray, groups: np.ndarray) -> float:
    same = groups[:, None] == groups[None, :]
    off = ~np.eye(len(groups), dtype=bool)
    w = J[same & off]
    b = J[~same]
    return float((w.mean() if len(w) else np.nan) - (b.mean() if len(b) else np.nan))


def window_dependence(sample, groups=None, n_perm: int = 999, random_state=None) -> dict:
    """Are consecutive window graphs more alike than distant ones?

    Statistic: mean Jaccard between neighbouring windows (lag 1) minus mean Jaccard between windows at
    lag >= 2. Under exchangeable (e.g. independent) window graphs the order is irrelevant, so the p-value
    permutes the order of the windows. A small p-value means the window graphs are serially dependent:
    then the ordinary permutation tests of :func:`test_graph_change` and :func:`scan_graph_change` are
    anti-conservative, and ``permutation="block"`` (or longer gaps between windows) should be used.

    ``groups`` (one label per window, consecutive segments) restricts the comparison to pairs inside the
    same segment and permutes the order within segments: a change between segments then does not look
    like serial dependence.
    """
    F = _upper_flat(_as_stack(sample)) > 0
    m = F.shape[0]
    g = np.zeros(m, int) if groups is None else np.asarray(groups)
    J = _jaccard_matrix_flat(F)
    i, j = np.triu_indices(m, 1)
    same = g[i] == g[j]
    lag1 = ((j - i) == 1) & same
    far = ((j - i) >= 2) & same
    if lag1.sum() < 2 or far.sum() < 2:
        return {"statistic": np.nan, "p_value": np.nan, "lag1_jaccard": np.nan, "far_jaccard": np.nan}

    def stat(Jm):
        v = Jm[i, j]
        return float(v[lag1].mean() - v[far].mean())

    obs = stat(J)
    rng = _default_rng(random_state)
    segments = [np.flatnonzero(g == lab) for lab in dict.fromkeys(g)]
    null = np.empty(n_perm)
    for b in range(n_perm):
        q = np.concatenate([rng.permutation(seg) for seg in segments])
        null[b] = stat(J[np.ix_(q, q)])
    v = J[i, j]
    return {"statistic": obs, "p_value": float((1 + np.sum(null >= obs - 1e-12)) / (1 + n_perm)),
            "lag1_jaccard": float(v[lag1].mean()), "far_jaccard": float(v[far].mean())}


def _marginal_shift(samples) -> Optional[dict]:
    """Largest total-variation distance between group marginal state distributions (per variable)."""
    if not all(isinstance(s, GraphSample) and "marginals" in s.meta for s in samples):
        return None
    idx = samples[0].meta["marg_index"]
    if any(s.meta["marg_index"] != idx for s in samples):
        return None
    means = [s.meta["marginals"].mean(0) for s in samples]
    pooled = np.mean(means, axis=0)
    var = np.array([v for v, _ in idx])
    best = (0.0, None)
    for name in dict.fromkeys(var):
        mk = var == name
        tv = max(0.5 * np.abs(mu[mk] - pooled[mk]).sum() for mu in means) * (2 if len(samples) == 2 else 1)
        if tv > best[0]:
            best = (float(tv), name)
    return {"max_tv": best[0], "variable": best[1]}


# --------------------------------------------------------------------------- test
@dataclass(eq=False)
class GraphChangeTest(ReportMixin):
    """Output of :func:`test_graph_change`."""

    statistic_w: float
    p_value_w: float
    statistic_jaccard: float
    p_value_jaccard: float
    group_sizes: dict
    mean_graphs: dict
    edge_changes: pd.DataFrame
    null_w: np.ndarray = field(repr=False)
    null_jaccard: np.ndarray = field(repr=False)
    n_perm: int = 999
    names: list = field(default_factory=list)
    within_jaccard: dict = field(default_factory=dict)
    between_jaccard: float = float("nan")
    statistic_max: float = float("nan")
    p_value_max: float = float("nan")
    null_max: np.ndarray = field(default=None, repr=False)
    permutation: str = "exchangeable"
    dependence: Optional[dict] = None
    p_values_other: dict = field(default_factory=dict)
    marginal_shift: Optional[dict] = None

    @property
    def changed(self) -> bool:
        return self.p_value_w < 0.05

    def _build_report(self) -> Report:
        g = list(self.group_sizes)
        r = Report("Graph change test", "Cerqueira et al. (2017) W statistic and Jaccard contrast, "
                                        "permutation p-values")
        r.kv("groups (graphs)", ", ".join(f"{k}: {v}" for k, v in self.group_sizes.items()))
        r.kv("nodes", len(self.names))
        r.kv("null distribution", {"exchangeable": f"random re-splits of the windows ({self.n_perm})",
                                   "block": f"shuffled blocks of consecutive windows ({self.n_perm})",
                                   "cyclic": f"cyclic rotations of the window sequence ({self.n_perm})"}
             [self.permutation])
        if self.dependence is not None and np.isfinite(self.dependence.get("p_value", np.nan)):
            d = self.dependence
            r.kv("window dependence", f"Jaccard lag 1 {d['lag1_jaccard']:.3f} vs lag>=2 {d['far_jaccard']:.3f}, "
                                      f"p = {d['p_value']:.3f}")
        if self.marginal_shift is not None:
            ms = self.marginal_shift
            r.kv("marginal shift (TV)", f"{ms['max_tv']:.3f} ({ms['variable']})")
        r.section("Tests")
        k2 = len(self.group_sizes) == 2
        rows = [("W   (L1 distance of mean graphs)" if k2 else "W_k (weighted L1 to pooled mean)",
                 self.statistic_w, float(np.mean(self.null_w)), self.p_value_w),
                ("D_J (Jaccard within - between)", self.statistic_jaccard, float(np.nanmean(self.null_jaccard)),
                 self.p_value_jaccard)]
        if self._details:
            rows.insert(1, ("M   (largest edge difference)" if k2 else "M   (largest deviation from pooled)",
                            self.statistic_max, float(np.mean(self.null_max)), self.p_value_max))
        tab = pd.DataFrame({"statistic": [x[0] for x in rows], "value": [x[1] for x in rows],
                            "null mean": [x[2] for x in rows],
                            "p-value": [format_pvalue(x[3], self.n_perm) for x in rows],
                            "": [stars(x[3]) for x in rows]})
        r.table(tab)
        r.text("Signif. codes: *** 0.001  ** 0.01  * 0.05  . 0.1")
        if self.p_values_other:
            other = "block" if self.permutation == "exchangeable" else "exchangeable"
            shown = {k: v for k, v in self.p_values_other.items() if self._details or k != "M"}
            r.kv(f"p-values, {other} null", ", ".join(f"{k} {format_pvalue(v)}" for k, v in shown.items()))
        if self.permutation == "exchangeable" and self.dependence is not None and \
                self.dependence.get("p_value", 1) < 0.05:
            r.warning("the window graphs are serially dependent: the exchangeable null is anti-conservative; "
                      "use permutation='block' or a larger gap between windows.")
        if self.permutation == "cyclic":
            r.text(f"(cyclic null: only {self.n_perm} rotations, so the smallest p-value is "
                   f"{1 / (self.n_perm + 1):.3f})")
        if self.permutation == "block":
            r.text("(block null: blocks of consecutive windows are shuffled; valid if the dependence between "
                   "window graphs does not reach beyond a block)")
        if self.marginal_shift is not None and self.marginal_shift["max_tv"] > 0.1:
            r.warning(f"the state distribution of {self.marginal_shift['variable']} differs between groups (total "
                      f"variation {self.marginal_shift['max_tv']:.2f}). Estimated graphs depend on the marginals "
                      "(power to detect an edge changes with them), so a rejection may reflect different "
                      "marginals rather than a different dependence structure. Discretise within each group or "
                      "standardise (e.g. devolatilise) first.")
        r.section("Jaccard similarity")
        for k, v in self.within_jaccard.items():
            r.kv(f"within {k}", v)
        r.kv("between groups", self.between_jaccard)
        r.section("Edges that changed most")
        cols = ["u", "v"] + [f"freq_{k}" for k in g] + ["difference"]
        if self._details:
            cols += [c for c in ("p_edge", "q_edge") if c in self.edge_changes]
        r.table(self.edge_changes[cols].head(12 if self._details else 8),
                col_floatfmt={"p_edge": ".3f", "q_edge": ".3f"})
        verdict = ("the graphs of the groups differ" if self.p_value_w < 0.05 else
                   "no evidence that the graph changed")
        pw = format_pvalue(self.p_value_w, self.n_perm)
        ptxt = pw if pw.startswith("<") else "= " + pw
        if not k2:
            r.reading(f"k-sample test: W_k = sum over groups of (m_g/m) x L1 distance between the group's mean graph "
                      f"and the pooled mean graph. W_k test: {verdict} at the 5% level (p {ptxt}). freq_* are the "
                      f"edge frequencies of each group; 'difference' is the largest deviation of a group from the "
                      f"pooled frequency.")
            return r
        r.reading(f"W measures how many edges changed frequency between the groups (in edge units: W = 1 means "
                  f"one edge went from always present to always absent). W test: {verdict} at the 5% level "
                  f"(p {ptxt}). D_J compares the Jaccard similarity of graphs within and between groups. "
                  f"freq_* is the proportion of graphs of each group that contain the edge. "
                  + ("M (the largest single-edge change, max-type test) is powerful when few edges change a lot; "
                     "p_edge is the permutation p-value of one edge and q_edge its Benjamini-Hochberg q-value."
                     if self._details else
                     "report(details=True) adds the max-type statistic M and per-edge p-values; "
                     "test_dependence_change() tests each edge's interaction with the marginals held fixed."))
        return r

    def plot(self, **kwargs):
        from .plotting import plot_graph_change_test

        return plot_graph_change_test(self, **kwargs)


def test_graph_change(*samples, labels: Optional[Sequence[str]] = None, n_perm: int = 999,
                      permutation: str = "auto", block_windows: int = 3, random_state=None) -> GraphChangeTest:
    """Test whether two (or more) samples of graphs come from the same distribution.

    Parameters
    ----------
    *samples : GraphSample or ndarray (m, p, p)
        Two or more samples of graphs on the same nodes (e.g. windows before
        and after a date, see :func:`graph_samples`).
    labels : names of the groups (default ``A``, ``B``, ...)
    n_perm : number of random re-splits of the pooled sample
    permutation : {"auto", "exchangeable", "block", "cyclic"}
        ``"exchangeable"``: random re-splits (valid when window graphs are
        exchangeable, e.g. independent). ``"block"``: the samples are taken as
        consecutive segments of one ordered sequence of windows, and the null
        shuffles blocks of ``block_windows`` consecutive windows (keeps
        dependence between neighbouring windows). ``"cyclic"``: rotations of
        the sequence (keeps all serial dependence, but only m - 1 distinct
        rotations, so p >= 1/m: useless with fewer than ~40 windows).
        ``"auto"`` (default) uses ``"block"`` for ordered windows when there are
        at least ``8 * block_windows`` of them (or when :func:`window_dependence`
        finds serial dependence), ``"exchangeable"`` otherwise; with few
        windows the block null has almost no permutations, so the report then
        warns that the exchangeable null assumes nearly independent windows
        (use a ``gap``). Changed in v0.6: the dependence pretest alone detected
        dependence too rarely to protect the level.

    Returns
    -------
    GraphChangeTest
        ``statistic_w``/``p_value_w`` (Cerqueira et al., 2017),
        ``statistic_max``/``p_value_max`` (largest single-edge change
        ``M = max_{i<j} |gbar^A_ij - gbar^B_ij|``; max-type permutation test,
        powerful for sparse changes),
        ``statistic_jaccard``/``p_value_jaccard`` and ``edge_changes``
        (per-edge frequencies, permutation p-values and BH q-values).

    Notes
    -----
    For two groups the statistic is ``W = sum_{i<j} |gbar^A_ij - gbar^B_ij|``.
    For ``k > 2`` groups the k-sample analogue
    ``sum_g (m_g/m) sum_{i<j} |gbar^g_ij - gbar_ij|`` is used (for ``k = 2`` it
    is ``2 m_A m_B / m^2`` times ``W``, hence gives the same p-value; the
    reported ``statistic_w`` is always the un-scaled two-sample ``W`` when
    ``k = 2``). The p-value is ``(1 + #{W* >= W}) / (1 + n_perm)``.
    """
    if len(samples) == 1 and isinstance(samples[0], (list, tuple)):
        samples = tuple(samples[0])
    if len(samples) < 2:
        raise ValueError("give at least two samples of graphs")
    stacks = [_as_stack(s) for s in samples]
    p = stacks[0].shape[1]
    if any(s.shape[1:] != (p, p) for s in stacks):
        raise ValueError("all samples must have the same nodes")
    names = next((s.names for s in samples if isinstance(s, GraphSample)), [str(i) for i in range(p)])
    labels = list(labels) if labels is not None else [chr(65 + i) for i in range(len(stacks))]
    sizes = [s.shape[0] for s in stacks]
    if min(sizes) < 2:
        raise ValueError("each sample needs at least two graphs")
    F = np.concatenate([_upper_flat(s) for s in stacks]).astype(float)
    groups = np.repeat(np.arange(len(stacks)), sizes)
    ks = list(range(len(stacks)))
    J = _jaccard_matrix_flat(F > 0)
    k2 = len(stacks) == 2

    def stat_w(gr):
        if k2:
            return float(np.abs(F[gr == 0].mean(0) - F[gr == 1].mean(0)).sum())
        return _k_sample_w(F, gr, ks)

    w_obs = stat_w(groups)
    j_obs = _jaccard_contrast(J, groups)
    diff_obs = (np.abs(F[groups == 0].mean(0) - F[groups == 1].mean(0)) if k2 else
                np.max([np.abs(F[groups == g].mean(0) - F.mean(0)) for g in ks], axis=0))
    m_obs = float(diff_obs.max()) if diff_obs.size else 0.0
    if permutation not in ("auto", "exchangeable", "block", "cyclic"):
        raise ValueError("permutation must be 'auto', 'exchangeable', 'block' or 'cyclic'")
    ordered = not any(isinstance(s, GraphSample) and s.meta.get("source") == "shuffled chunks" for s in samples)
    dep = window_dependence(_restack(F, p), groups=groups, n_perm=499,
                            random_state=random_state) if ordered else None
    if permutation == "auto":
        # block null whenever the windows are ordered and there are enough blocks for it to have power; the
        # pretest alone detected dependence too rarely to protect the level (v0.6 theory review)
        enough = len(groups) >= 8 * block_windows
        permutation = "block" if ordered and (enough or (dep is not None and dep["p_value"] < 0.05)) \
            else "exchangeable"
    rng = _default_rng(random_state)

    def run_null(kind):
        if kind == "exchangeable":
            draws = [rng.permutation(groups) for _ in range(n_perm)]
        elif kind == "block":
            draws = [groups[_block_permutation(len(groups), block_windows, rng)] for _ in range(n_perm)]
        else:
            draws = [np.roll(groups, s_) for s_ in range(1, len(groups))]
        nw, nj, nm = np.empty(len(draws)), np.empty(len(draws)), np.empty(len(draws))
        exc = np.zeros(F.shape[1])
        for b, gr in enumerate(draws):
            nw[b] = stat_w(gr)
            nj[b] = _jaccard_contrast(J, gr)
            d = (np.abs(F[gr == 0].mean(0) - F[gr == 1].mean(0)) if k2 else
                 np.max([np.abs(F[gr == g].mean(0) - F.mean(0)) for g in ks], axis=0))
            exc += d >= diff_obs - 1e-12
            nm[b] = d.max() if d.size else 0.0
        B = len(draws)
        pv = {"W": (1 + np.sum(nw >= w_obs - 1e-12)) / (1 + B),
              "M": (1 + np.sum(nm >= m_obs - 1e-12)) / (1 + B),
              "D_J": (1 + np.sum(nj >= j_obs - 1e-12)) / (1 + B) if np.isfinite(j_obs) else np.nan}
        return nw, nj, nm, exc, B, pv

    null_w, null_j, null_m, exceed_edge, n_used, pv = run_null(permutation)
    other_kind = "block" if permutation == "exchangeable" else "exchangeable"
    other = run_null(other_kind)[5] if ordered else {}
    p_w, p_m, p_j = pv["W"], pv["M"], pv["D_J"]
    p_edge = (1 + exceed_edge) / (1 + n_used)
    iu = np.triu_indices(p, 1)
    nm = np.asarray(names)
    tab = pd.DataFrame({"u": nm[iu[0]], "v": nm[iu[1]]})
    for g, lab in zip(ks, labels):
        tab[f"freq_{lab}"] = F[groups == g].mean(0)
    tab["difference"] = diff_obs
    tab["p_edge"] = p_edge
    active = F.sum(0) > 0
    from .inference import benjamini_hochberg

    tab["q_edge"] = np.nan
    if active.any():
        tab.loc[active, "q_edge"] = benjamini_hochberg(p_edge[active])
    tab = tab[active].sort_values(["difference", "p_edge"], ascending=[False, True]).reset_index(drop=True)
    same = groups[:, None] == groups[None, :]
    off = ~np.eye(len(groups), dtype=bool)
    within = {lab: float(J[(groups[:, None] == g) & (groups[None, :] == g) & off].mean())
              for g, lab in zip(ks, labels)}
    means = {lab: pd.DataFrame(s.mean(0), index=names, columns=names) for lab, s in zip(labels, stacks)}
    return GraphChangeTest(statistic_w=w_obs, p_value_w=float(p_w), statistic_jaccard=j_obs,
                           p_value_jaccard=float(p_j), group_sizes=dict(zip(labels, sizes)), mean_graphs=means,
                           edge_changes=tab, null_w=null_w, null_jaccard=null_j, n_perm=n_used, names=list(names),
                           within_jaccard=within, between_jaccard=float(J[~same].mean()), statistic_max=m_obs,
                           p_value_max=float(p_m), null_max=null_m, permutation=permutation, dependence=dep,
                           p_values_other={k: float(v) for k, v in other.items()},
                           marginal_shift=_marginal_shift(samples))


# --------------------------------------------------------------------------- scan
@dataclass(eq=False)
class GraphChangeScan(ReportMixin):
    """Output of :func:`scan_graph_change`."""

    sample: GraphSample
    profile: pd.DataFrame
    change_index: int
    statistic: float
    p_value: float
    threshold95: float
    null_max: np.ndarray = field(repr=False)
    n_perm: int = 499
    test: Optional[GraphChangeTest] = None
    permutation: str = "exchangeable"
    dependence: Optional[dict] = None
    p_value_other: float = float("nan")

    @property
    def change_label(self):
        return self.sample.windows["label"].iloc[self.change_index]

    def _build_report(self) -> Report:
        s = self.sample
        J = s.jaccard_matrix()
        cons = np.array([J[i, i + 1] for i in range(len(s) - 1)])
        r = Report("Graph change-point scan",
                   "standardised Cerqueira statistic T(k) over all split points k of a sequence of window graphs")
        r.kv("windows", f"{len(s)} x {s.meta.get('window')} rows (gap {s.meta.get('gap', 0)})")
        r.kv("first / last window", f"{s.windows['label'].iloc[0]}  ->  {s.windows['label'].iloc[-1]}")
        r.kv("Jaccard consecutive", f"mean {cons.mean():.3f}, min {cons.min():.3f}")
        r.section("Most likely change point")
        r.kv("split before window", f"{self.change_index} (label {self.change_label})")
        r.kv("max T(k)", self.statistic)
        r.kv("95% null quantile", self.threshold95)
        r.kv("p-value (max-type)", format_pvalue(self.p_value, self.n_perm) + "  " + stars(self.p_value)
             + f"  [{self.permutation} null, {self.n_perm} draws]")
        if np.isfinite(self.p_value_other):
            other = "block" if self.permutation == "exchangeable" else "exchangeable"
            r.kv(f"p-value, {other} null", format_pvalue(self.p_value_other))
        if self.dependence is not None and np.isfinite(self.dependence.get("p_value", np.nan)):
            d = self.dependence
            r.kv("window dependence", f"Jaccard lag 1 {d['lag1_jaccard']:.3f} vs lag>=2 {d['far_jaccard']:.3f}, "
                                      f"p = {d['p_value']:.3f}")
            if d["p_value"] < 0.05 and self.permutation == "exchangeable":
                r.warning("window graphs are serially dependent; the exchangeable p-value is anti-conservative. "
                          "Use permutation='block' or a larger gap.")
        T = self.profile["T"].to_numpy()
        peaks = [k for k in range(1, len(T) - 1) if np.isfinite(T[k]) and T[k] >= np.nan_to_num(T[k - 1], nan=-1)
                 and T[k] >= np.nan_to_num(T[k + 1], nan=-1)]
        peaks = sorted(peaks, key=lambda k: -T[k])[:3]
        if len(peaks) > 1:
            r.kv("other local maxima", ", ".join(f"{self.sample.windows['label'].iloc[k]} (T = {T[k]:.2f})"
                                                 for k in peaks if k != self.change_index))
            if T[peaks[1 if peaks[0] == self.change_index else 0]] > 0.9 * self.statistic:
                r.warning("another split has almost the same T(k): the location of the change is poorly "
                          "identified (there may be several changes, or a gradual one).")
        if self.test is not None:
            r.kv("W before vs after", f"{self.test.statistic_w:.3f} (descriptive)")
            r.section("Edges that differ most before / after (descriptive)")
            t = self.test.edge_changes
            r.table(t.head(10 if self._details else 6))
            ms = self.test.marginal_shift
            if ms is not None:
                r.kv("marginal shift (TV)", f"{ms['max_tv']:.3f} ({ms['variable']})")
                if ms["max_tv"] > 0.1:
                    r.warning("the state distributions differ before and after the split; the change in the "
                              "estimated graphs may reflect changed marginals rather than a changed dependence "
                              "structure.")
            r.text("These frequencies compare the windows before and after the split that maximises T(k); "
                   "because the split was chosen from the same data, they describe the change but are not tests "
                   "(no p-values are shown). Test a pre-specified date with test_change().")
        r.reading("T(k) compares the windows before k with the windows after k, scaled by "
                  "sqrt(k(m-k)/m) so that early and late splits are comparable. The p-value accounts for "
                  "scanning all k (the null distribution is that of the maximum). A small p-value says the "
                  "distribution of the estimated window graphs is not the same along the series: a change in "
                  "the dependence structure, or in the marginal distributions (which change what the estimator "
                  "can detect). The location is the argmax.")
        return r

    def plot(self, **kwargs):
        from .plotting import plot_graph_change_scan

        return plot_graph_change_scan(self, **kwargs)


def _scan_profile(F: np.ndarray, min_size: int) -> np.ndarray:
    m = F.shape[0]
    cs = np.cumsum(F, axis=0)
    total = cs[-1]
    T = np.full(m, np.nan)
    for k in range(min_size, m - min_size + 1):
        a = cs[k - 1] / k
        b = (total - cs[k - 1]) / (m - k)
        T[k] = np.sqrt(k * (m - k) / m) * np.abs(a - b).sum()
    return T


def scan_graph_change(X=None, sample: Optional[GraphSample] = None, window: Optional[int] = None,
                      n_windows: Optional[int] = None, gap: int = 0, min_size: int = 3, n_perm: int = 499,
                      estimator=None, method: str = "global", c: Optional[float] = None, max_degree: int = 4,
                      labels=None, permutation: str = "auto", block_windows: int = 3,
                      random_state=None) -> GraphChangeScan:
    """Locate a change in the graph along a series of window graphs.

    For each split ``k`` (``min_size <= k <= m - min_size``) of the ``m``
    window graphs,

        T(k) = sqrt(k (m - k) / m) * sum_{i<j} | gbar^{1:k}_ij - gbar^{k+1:m}_ij |,

    and the change point is ``argmax_k T(k)``. The p-value of ``max_k T(k)`` is
    obtained by permuting the order of the windows (``permutation="exchangeable"``,
    valid when window graphs are approximately independent – use long windows
    or a ``gap``), by shuffling blocks of ``block_windows`` consecutive windows
    (``"block"``, keeps short-range dependence) or by cyclic rotations
    (``"cyclic"``, coarse: m - 1 rotations). ``"auto"`` (default) chooses ``"block"`` for ordered windows
    when there are at least ``8 * block_windows`` windows or serial dependence is detected.
    The before/after comparison at the estimated split is attached for
    description only (it is not a valid test: the split was chosen to
    maximise the difference).

    Give either ``X`` (+ ``window``/``n_windows``) or a ready ``sample``.
    """
    if sample is None:
        if X is None:
            raise ValueError("give X or sample")
        sample = graph_samples(X, window=window, n_windows=n_windows, gap=gap, estimator=estimator, method=method,
                               c=c, max_degree=max_degree, labels=labels)
    m = len(sample)
    if m < 2 * min_size:
        raise ValueError(f"need at least {2 * min_size} windows (have {m}); lower min_size or the window")
    F = _upper_flat(sample.adjacencies).astype(float)
    T = _scan_profile(F, min_size)
    k_hat = int(np.nanargmax(T))
    t_obs = float(T[k_hat])
    rng = _default_rng(random_state)
    if permutation not in ("auto", "exchangeable", "block", "cyclic"):
        raise ValueError("permutation must be 'auto', 'exchangeable', 'block' or 'cyclic'")
    dep = window_dependence(sample, groups=(np.arange(m) >= k_hat).astype(int), n_perm=499,
                            random_state=random_state) if sample.meta.get("source") != "shuffled chunks" else None
    if permutation == "auto":
        ordered = sample.meta.get("source") != "shuffled chunks"
        permutation = "block" if ordered and (m >= 8 * block_windows or (dep is not None and dep["p_value"] < 0.05)) \
            else "exchangeable"

    def null_dist(kind):
        if kind == "exchangeable":
            return np.array([np.nanmax(_scan_profile(F[rng.permutation(m)], min_size)) for _ in range(n_perm)])
        if kind == "block":
            return np.array([np.nanmax(_scan_profile(F[_block_permutation(m, block_windows, rng)], min_size))
                             for _ in range(n_perm)])
        return np.array([np.nanmax(_scan_profile(np.roll(F, s_, axis=0), min_size)) for s_ in range(1, m)])

    null = null_dist(permutation)
    p = (1 + np.sum(null >= t_obs - 1e-12)) / (1 + len(null))
    other = null_dist("block" if permutation == "exchangeable" else "exchangeable")
    p_other = (1 + np.sum(other >= t_obs - 1e-12)) / (1 + len(other))
    test = test_graph_change(sample.subset(np.arange(m) < k_hat), sample.subset(np.arange(m) >= k_hat),
                             labels=["before", "after"], n_perm=n_perm, permutation="exchangeable",
                             random_state=random_state)
    # the split was chosen to maximise the difference: the attached comparison is descriptive, its p-values
    # would be invalid, so they are removed
    test.p_value_w = test.p_value_max = test.p_value_jaccard = float("nan")
    test.p_values_other = {}
    test.edge_changes = test.edge_changes.drop(columns=["p_edge", "q_edge"])
    prof = sample.windows.copy()
    prof["T"] = T
    J = sample.jaccard_matrix()
    prof["jaccard_previous"] = [np.nan] + [J[i, i - 1] for i in range(1, m)]
    return GraphChangeScan(sample, prof, k_hat, t_obs, float(p), float(np.quantile(null, 0.95)), null, len(null),
                           test, permutation, dep, float(p_other))

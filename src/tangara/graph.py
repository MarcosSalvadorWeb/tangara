"""Graph estimators.

* :class:`MRFGraphEstimator` — one neighbourhood per node, combined by the AND
  (conservative) or OR (non-conservative) rule (Leonardi, Carvalho & Frondana, 2023).
* :class:`GlobalMRFGraphEstimator` — the *global* penalised pseudo-likelihood
  estimator of Leonardi & Severino (2023), consistent under psi-mixing:

      G_hat = argmax_G  sum_v [ log L_v(G(v)) - lambda_n prod_{u in G(v)} |A_u| ],   lambda_n = c log n,

  optimised over undirected graphs by best-improvement edge toggling (and,
  optionally, simulated annealing), started from the OR-graph of the
  neighbourhood estimates. For a common alphabet the penalty is
  ``lambda_n sum_v |A|^{|G(v)|}`` exactly as in the paper.

Both expose ``adjacency_`` (DataFrame), ``edges()``, ``edge_table()``,
``edge_strength_`` and ``plot()``.
"""

from __future__ import annotations

from itertools import combinations, product
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone

from ._core import neighborhood_log_likelihoods
from ._parallel import default_rng as _default_rng
from ._utils import LRUCache, cache_enabled, check_discrete_X, data_key, feature_names, infer_n_states, relabel_columns
from .selection import MRFNeighborhoodSelector

# Node log-pseudo-likelihoods do not depend on the penalty constant: fits on the same data share them.
_LL_CACHE = LRUCache(maxsize=16)


def _ll_store(Xc: np.ndarray, alpha: float) -> dict:
    if not cache_enabled():
        return {}
    key = (data_key(Xc), float(alpha))
    store = _LL_CACHE.get(key)
    if store is None:
        store = _LL_CACHE.set(key, {})
    return store


class _GraphMixin:
    """Shared output layer: adjacency matrix, edge list, edge strength, plot."""

    def edges(self):
        """Undirected edges ``(u, v)``."""
        a = self.adjacency_.to_numpy()
        n = list(self.adjacency_.index)
        return [(n[i], n[j]) for i in range(len(n)) for j in range(i + 1, len(n)) if a[i, j]]

    def _compute_edge_strength(self, Xc: np.ndarray, alpha: float, zi: Optional[int] = None) -> None:
        """Drop in pseudo-log-likelihood (both endpoints, no penalty) when the edge is removed.

        With covariates (``zi`` = column of the combined covariate code in ``Xc``) every node also conditions
        on them, so the drop measures dependence beyond the covariates."""
        names = list(self.adjacency_.index)
        A = self.adjacency_.to_numpy()
        n_states = infer_n_states(Xc)
        cache: Dict = {}
        extra = () if zi is None else (zi,)

        def ll(v, nb):
            key = (v, tuple(sorted(nb)) + extra)
            if key not in cache:
                K = int(n_states[v])
                yv = Xc[:, v]
                cache[key] = float(neighborhood_log_likelihoods(Xc, yv, [key[1]], n_states, K, alpha)[0][0])
            return cache[key]

        S = np.zeros_like(A, dtype=float)
        for i, j in zip(*np.nonzero(np.triu(A, 1))):
            ni = list(np.flatnonzero(A[i]))
            nj = list(np.flatnonzero(A[j]))
            drop = (ll(i, ni) - ll(i, [u for u in ni if u != j])) + (ll(j, nj) - ll(j, [u for u in nj if u != i]))
            S[i, j] = S[j, i] = drop
        self.edge_strength_ = pd.DataFrame(S, index=names, columns=names)

    def edge_table(self) -> pd.DataFrame:
        """One row per edge with its strength (pseudo-log-likelihood drop when removed)."""
        rows = [{"u": u, "v": v, "strength": float(self.edge_strength_.loc[u, v])} for u, v in self.edges()]
        return pd.DataFrame(rows, columns=["u", "v", "strength"]).sort_values("strength", ascending=False,
                                                                                  ignore_index=True)

    def plot(self, ax=None, layout: str = "spring", weights: str = "strength", title: Optional[str] = None,
             **kwargs):
        """Draw the estimated graph (edge width proportional to ``edge_strength_``)."""
        from .plotting import plot_graph

        W = self.edge_strength_ if weights == "strength" and hasattr(self, "edge_strength_") else None
        return plot_graph(self.adjacency_, weights=W, ax=ax, layout=layout, title=title, **kwargs)

    def plot_adjacency(self, ax=None, title: Optional[str] = None):
        from .plotting import plot_adjacency

        return plot_adjacency(self.adjacency_, ax=ax, title=title)


class NodewiseGraphEstimator(_GraphMixin, BaseEstimator):
    """Estimate the Markov graph node by node.

    Each variable is in turn the target and its neighbourhood is selected
    among the remaining ones; the directed neighbourhoods are combined into an
    undirected graph with the ``"and"`` rule (edge if each node selects the
    other; conservative) or the ``"or"`` rule (edge if at least one does;
    non-conservative).

    Attributes
    ----------
    neighborhoods_ : dict  node -> selected neighbours
    directed_ : DataFrame; ``directed_.loc[i, j] = 1`` if ``j`` was selected for ``i``
    adjacency_ : DataFrame (p, p) of 0/1
    edge_strength_ : DataFrame (p, p)
    selectors_ : dict of fitted selectors
    """

    def __init__(self, selector: Optional[MRFNeighborhoodSelector] = None, rule: str = "and"):
        self.selector = selector
        self.rule = rule

    def fit(self, X, y=None):
        if self.rule not in ("and", "or"):
            raise ValueError("rule must be 'and' or 'or'.")
        names = feature_names(X)
        Xc = relabel_columns(check_discrete_X(X))
        p = Xc.shape[1]
        names = names if names is not None else np.array([str(j) for j in range(p)], dtype=object)
        template = self.selector if self.selector is not None else MRFNeighborhoodSelector()
        directed = np.zeros((p, p), dtype=int)
        self.selectors_, self.neighborhoods_ = {}, {}
        for i in range(p):
            others = [j for j in range(p) if j != i]
            Xi = pd.DataFrame(Xc[:, others], columns=names[others])
            sel = clone(template).fit(Xi, Xc[:, i])
            chosen = [others[j] for j in sel.neighbors_]
            directed[i, chosen] = 1
            self.selectors_[names[i]] = sel
            self.neighborhoods_[names[i]] = [str(names[j]) for j in chosen]
        adj = directed & directed.T if self.rule == "and" else directed | directed.T
        self.directed_ = pd.DataFrame(directed, index=names, columns=names)
        self.adjacency_ = pd.DataFrame(adj, index=names, columns=names)
        self.n_samples_ = Xc.shape[0]
        self._compute_edge_strength(Xc, getattr(template, "alpha", 1.0))
        return self


class GlobalGraphEstimator(_GraphMixin, BaseEstimator):
    """Global penalised pseudo-likelihood graph estimator (Leonardi & Severino, 2023).

    Parameters
    ----------
    c : float, default=0.5
        Penalty constant: ``lambda_n = c log n`` (Theorem 4 holds for any c > 0).
    alpha : float, default=0.0
        Smoothing of the conditional probabilities (0 = the maximum
        pseudo-likelihood of the paper).
    max_degree : int, default=4
        Maximum number of neighbours of a node during the search.
    init : {"or", "and", "empty"} or array, default="or"
        Starting graph: OR/AND graph of the neighbourhood estimates
        (:class:`MRFNeighborhoodSelector` with ``c0 = c``), the empty graph,
        or a given adjacency matrix.
    search : {"greedy", "annealing", "exhaustive"}, default="greedy"
        ``"greedy"``: best-improvement edge toggling until no toggle increases
        the criterion (a local maximum). ``"annealing"``: greedy followed by
        simulated annealing over random toggles (``n_iter``, ``T0``,
        ``cooling``), keeping the best graph. ``"exhaustive"``: all
        ``2^{p(p-1)/2}`` graphs (only for ``p <= 6``).

    Attributes
    ----------
    adjacency_, edge_strength_, neighborhoods_ : as in :class:`MRFGraphEstimator`
    score_ : criterion value of the estimate
    history_ : DataFrame of the search (step, move, score)
    """

    def __init__(self, c: float = 0.5, alpha: float = 0.0, max_degree: int = 4, init="or", search: str = "greedy",
                 n_iter: int = 2000, T0: float = 2.0, cooling: float = 0.998, random_state=None,
                 z_column: Optional[str] = None):
        self.z_column = z_column
        self.c = c
        self.alpha = alpha
        self.max_degree = max_degree
        self.init = init
        self.search = search
        self.n_iter = n_iter
        self.T0 = T0
        self.cooling = cooling
        self.random_state = random_state

    # criterion ---------------------------------------------------------
    def _prefill(self, keys) -> None:
        """Compute missing node log-likelihoods in one vectorised call per node."""
        todo: Dict[int, list] = {}
        for v, nb in keys:
            if (v, nb) not in self._cache:
                todo.setdefault(v, []).append(nb)
        for v, nbs in todo.items():
            nbs = list(dict.fromkeys(nbs))
            K = int(self._n_states[v])
            ll = neighborhood_log_likelihoods(self._X, self._X[:, v], nbs, self._n_states, K, self.alpha)[0]
            for nb, val in zip(nbs, ll):
                self._cache[(v, nb)] = float(val)

    def _node_term(self, v: int, nb: tuple) -> float:
        key = (v, nb + self._extra)
        if key not in self._cache:
            self._prefill([key])
        pen = self._lam * float(np.prod(self._n_states[list(nb)])) if nb else self._lam
        return self._cache[key] - pen * self._kz

    def _toggled(self, A, i, j):
        A[i, j] = A[j, i] = 1 - A[i, j]
        out = [(i, self._nbs(A, i) + self._extra), (j, self._nbs(A, j) + self._extra)]
        A[i, j] = A[j, i] = 1 - A[i, j]
        return out

    def _nbs(self, A, v):
        return tuple(int(u) for u in np.flatnonzero(A[v]))

    def criterion(self, A: np.ndarray) -> float:
        """``sum_v [log L_v(G(v)) - c log n prod_{u in G(v)} |A_u|]`` for adjacency ``A``."""
        return float(sum(self._node_term(v, self._nbs(A, v)) for v in range(A.shape[0])))

    def _delta(self, A, i, j) -> float:
        before = self._node_term(i, self._nbs(A, i)) + self._node_term(j, self._nbs(A, j))
        A[i, j] = A[j, i] = 1 - A[i, j]
        after = self._node_term(i, self._nbs(A, i)) + self._node_term(j, self._nbs(A, j))
        A[i, j] = A[j, i] = 1 - A[i, j]
        return after - before

    def _allowed(self, A, i, j) -> bool:
        if A[i, j]:
            return True
        return A[i].sum() < self.max_degree and A[j].sum() < self.max_degree

    # fit -----------------------------------------------------------------
    def fit(self, X, y=None, Z=None):
        """Fit on ``X``; ``Z`` (optional, one row per observation) are covariates every node conditions on
        (see :mod:`tangara.adjust`): they are not nodes and the penalty is multiplied by their number of
        strata."""
        from .adjust import append_covariates

        if self.z_column is not None and hasattr(X, "columns") and self.z_column in X.columns:
            # covariates carried as a column of the data (so that resampling keeps them aligned with the rows)
            Z = X[self.z_column].to_numpy() if Z is None else Z
            X = X.drop(columns=[self.z_column])
        names = feature_names(X)
        Xc = relabel_columns(check_discrete_X(X))
        n, p = Xc.shape
        names = names if names is not None else np.array([str(j) for j in range(p)], dtype=object)
        Xa, zi = append_covariates(Xc, Z)
        self._extra = () if zi is None else (zi,)
        self._kz = 1.0 if zi is None else float(Xa[:, zi].max() + 1)
        self.n_covariate_strata_ = int(self._kz)
        self._X, self._n_states, self._cache = Xa, infer_n_states(Xa), _ll_store(Xa, self.alpha)
        self._lam = self.c * np.log(n)
        rng = _default_rng(self.random_state)
        pairs = list(combinations(range(p), 2))

        if isinstance(self.init, str) and self.init in ("or", "and"):
            # exhaustive start for small p; forward search (cheap, same criterion) when the number of
            # candidate subsets per node would be large
            search = "exhaustive" if p <= 12 else "forward"
            base = MRFGraphEstimator(MRFNeighborhoodSelector(c0=self.c, k_min=0, k_max=self.max_degree,
                                                             alpha=self.alpha, search=search),
                                     rule=self.init).fit(Xc)
            A = base.adjacency_.to_numpy().astype(int)
        elif isinstance(self.init, str) and self.init == "empty":
            A = np.zeros((p, p), dtype=int)
        else:
            A = np.asarray(self.init, dtype=int).copy()
        hist = [{"step": 0, "move": "init", "score": self.criterion(A)}]

        if self.search == "exhaustive":
            if len(pairs) > 15:
                raise ValueError("exhaustive search is limited to p <= 6 nodes.")
            best, best_s = None, -np.inf
            for bits in product([0, 1], repeat=len(pairs)):
                B = np.zeros((p, p), dtype=int)
                for b, (i, j) in zip(bits, pairs):
                    B[i, j] = B[j, i] = b
                if B.sum(1).max() > self.max_degree:
                    continue
                s = self.criterion(B)
                if s > best_s:
                    best, best_s = B, s
            A = best
            hist.append({"step": 1, "move": "exhaustive", "score": best_s})
        elif self.search in ("greedy", "annealing"):
            step = 0
            while True:
                allowed = [(i, j) for i, j in pairs if self._allowed(A, i, j)]
                need = [(v, self._nbs(A, v) + self._extra) for v in range(p)]
                for i, j in allowed:
                    need += self._toggled(A, i, j)
                self._prefill(need)
                deltas = [(self._delta(A, i, j), i, j) for i, j in allowed]
                d, i, j = max(deltas) if deltas else (0, -1, -1)
                if d <= 1e-10:
                    break
                A[i, j] = A[j, i] = 1 - A[i, j]
                step += 1
                hist.append({"step": step, "move": f"{'add' if A[i, j] else 'remove'} {names[i]}-{names[j]}",
                             "score": hist[-1]["score"] + d})
            if self.search == "annealing":
                cur, cur_s = A.copy(), hist[-1]["score"]
                best, best_s, T = A.copy(), cur_s, self.T0
                for it in range(self.n_iter):
                    i, j = pairs[int(rng.integers(len(pairs)))]
                    if not self._allowed(cur, i, j):
                        continue
                    d = self._delta(cur, i, j)
                    if d >= 0 or rng.random() < np.exp(d / max(T, 1e-12)):
                        cur[i, j] = cur[j, i] = 1 - cur[i, j]
                        cur_s += d
                        if cur_s > best_s + 1e-10:
                            best, best_s = cur.copy(), cur_s
                            hist.append({"step": len(hist), "move": f"anneal it {it}", "score": best_s})
                    T *= self.cooling
                A = best
        else:
            raise ValueError("search must be 'greedy', 'annealing' or 'exhaustive'.")

        self.adjacency_ = pd.DataFrame(A, index=names, columns=names)
        self.neighborhoods_ = {names[v]: [str(names[u]) for u in np.flatnonzero(A[v])] for v in range(p)}
        self.score_ = self.criterion(A)
        self.history_ = pd.DataFrame(hist)
        self.n_samples_ = n
        self._compute_edge_strength(Xa, self.alpha, zi)
        del self._X, self._cache
        return self


# Backward-compatible aliases (names used up to v0.3).
MRFGraphEstimator = NodewiseGraphEstimator
GlobalMRFGraphEstimator = GlobalGraphEstimator

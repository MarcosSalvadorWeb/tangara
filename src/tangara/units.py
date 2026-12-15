"""Graphs between units (individuals, species, regions) built from their covariates.

In :func:`tangara.fit_graph` the **nodes are variables** and an edge is a
conditional dependence. Here the **nodes are units** (rows of the data) and an
edge links two units whose covariate profiles are close: unit ``j`` is a
*neighbour* of unit ``i`` when it is among the ``k`` units most similar to
``i``.

Notation
--------
Unit ``i`` has a covariate vector ``z_i`` (standardised). With a distance
``d(z_i, z_j)``, let ``N_k(i)`` be the ``k`` nearest units of ``i``. As with the
AND/OR rules of node-wise MRF selection,

* ``rule="mutual"``: edge ``i ~ j`` when ``j in N_k(i)`` **and** ``i in N_k(j)``;
* ``rule="union"``:  edge ``i ~ j`` when ``j in N_k(i)`` **or**  ``i in N_k(j)``.

Choosing ``k`` (multivariate optimisation)
------------------------------------------
Each unit is reconstructed from its neighbours,
``zhat_i(k) = (1/k) sum_{j in N_k(i)} z_j``, and the leave-one-out
reconstruction error ``E(k) = (1/(n d)) sum_i ||z_i - zhat_i(k)||^2`` is
computed for every ``k`` (and, optionally, every distance). Small ``k`` gives
noisy reconstructions, large ``k`` mixes dissimilar units: ``E(k)`` is
U-shaped and its minimum (or the one-standard-error rule) is chosen.

Stability
---------
Like Felsenstein's bootstrap for phylogenies, the covariates are resampled
with replacement (``scheme="features"``) and the graph is rebuilt; the
proportion of replicates that contain an edge is its support.

Comparisons with external structure
-----------------------------------
* groups (taxonomy, habitat, region): homophily and assortativity, with a
  label-permutation p-value;
* another graph (e.g. spatial neighbours): Jaccard with a node-permutation
  (QAP) p-value;
* a distance matrix (geographic, taxonomic): Mantel test;
* a variable on the graph: Moran's I;
* communities (Louvain) against labels: adjusted Rand index and NMI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy import sparse

from ._parallel import default_rng as _default_rng
from ._parallel import run_tasks
from ._report import Report, ReportMixin, format_pvalue, stars

METRICS = ("euclidean", "manhattan", "cosine", "mahalanobis", "gower")


# --------------------------------------------------------------------------- preparation
def _prepare(data: pd.DataFrame, features: Optional[Sequence[str]], standardize: str, log: Sequence[str]):
    df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(np.asarray(data))
    df = df.copy()
    df.columns = [str(c) for c in df.columns]
    feats = list(features) if features is not None else [c for c in df.columns
                                                          if pd.api.types.is_numeric_dtype(df[c])]
    Z = df[feats].copy()
    for c in log:
        Z[c] = np.log(Z[c].astype(float).clip(lower=1e-12))
    num = [c for c in feats if pd.api.types.is_numeric_dtype(Z[c])]
    cat = [c for c in feats if c not in num]
    if Z[num].isna().any().any() or (cat and Z[cat].isna().any().any()):
        raise ValueError("features contain missing values; impute or drop them first")
    const = [c for c in num if Z[c].nunique() < 2]
    if const:
        import warnings

        warnings.warn(f"constant features ignored: {const}", UserWarning)
        num = [c for c in num if c not in const]
    M = Z[num].to_numpy(float)
    if standardize == "zscore":
        M = (M - M.mean(0)) / np.where(M.std(0) > 0, M.std(0), 1)
    elif standardize == "robust":
        med = np.median(M, 0)
        iqr = np.subtract(*np.percentile(M, [75, 25], 0))
        M = (M - med) / np.where(iqr > 0, iqr / 1.349, 1)
    elif standardize == "rank":
        M = (pd.DataFrame(M).rank().to_numpy() - 0.5) / len(M)
        M = (M - M.mean(0)) / np.where(M.std(0) > 0, M.std(0), 1)
    elif standardize not in ("none", None):
        raise ValueError("standardize must be 'zscore', 'robust', 'rank' or 'none'")
    return df, num, cat, M, Z[cat] if cat else None


def _gower(M_range: np.ndarray, C: Optional[pd.DataFrame], w_num=None, w_cat=None) -> np.ndarray:
    n = M_range.shape[0] if M_range.size else len(C)
    D = np.zeros((n, n))
    tot = 0.0
    if M_range.size:
        w_num = np.ones(M_range.shape[1]) if w_num is None else w_num
        rng = M_range.max(0) - M_range.min(0)
        rng[rng == 0] = 1
        for f in range(M_range.shape[1]):
            if w_num[f] == 0:
                continue
            x = M_range[:, f] / rng[f]
            D += w_num[f] * np.abs(x[:, None] - x[None, :])
            tot += w_num[f]
    if C is not None:
        w_cat = np.ones(C.shape[1]) if w_cat is None else w_cat
        for f, c in enumerate(C.columns):
            if w_cat[f] == 0:
                continue
            codes = pd.Categorical(C[c]).codes
            D += w_cat[f] * (codes[:, None] != codes[None, :])
            tot += w_cat[f]
    return D / max(tot, 1e-12)


def _neighbours(M: np.ndarray, k_max: int, metric: str, cat: Optional[pd.DataFrame] = None,
                raw_num: Optional[np.ndarray] = None, weights: Optional[np.ndarray] = None):
    """Indices and distances of the ``k_max`` nearest other units (self excluded)."""
    from sklearn.neighbors import NearestNeighbors

    n = M.shape[0] if M.size else len(cat)
    k_max = min(k_max, n - 1)
    if metric == "gower" or cat is not None:
        if n > 6000:
            raise ValueError("Gower distance (or categorical features) is limited to n <= 6000 units")
        wn = None if weights is None else weights[: (raw_num.shape[1] if raw_num is not None else 0)]
        wc = None if weights is None else weights[(raw_num.shape[1] if raw_num is not None else 0):]
        D = _gower(raw_num if raw_num is not None else np.empty((n, 0)), cat, wn, wc)
        np.fill_diagonal(D, np.inf)
        idx = np.argpartition(D, k_max, axis=1)[:, :k_max]
        dist = np.take_along_axis(D, idx, 1)
        o = np.argsort(dist, 1)
        return np.take_along_axis(idx, o, 1), np.take_along_axis(dist, o, 1)
    X = M if weights is None else M * np.sqrt(weights)[None, :]
    kw = {}
    if metric == "mahalanobis":
        VI = np.linalg.pinv(np.cov(X, rowvar=False))
        L = np.linalg.cholesky(VI + 1e-10 * np.eye(len(VI)))
        X = X @ L
        metric = "euclidean"
    nn = NearestNeighbors(n_neighbors=k_max + 1, metric=metric, **kw).fit(X)
    dist, idx = nn.kneighbors(X)
    # drop self (first column normally; handle duplicates)
    out_i, out_d = np.empty((n, k_max), int), np.empty((n, k_max))
    for r in range(n):
        keep = idx[r] != r
        ii, dd = idx[r][keep][:k_max], dist[r][keep][:k_max]
        out_i[r], out_d[r] = ii, dd
    return out_i, out_d


def knn_adjacency(nbr_idx: np.ndarray, k: int, rule: str = "mutual") -> sparse.csr_matrix:
    """Symmetric 0/1 adjacency from the first ``k`` neighbour indices of every unit."""
    n = nbr_idx.shape[0]
    rows = np.repeat(np.arange(n), k)
    cols = nbr_idx[:, :k].ravel()
    D = sparse.csr_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(n, n))
    if rule == "mutual":
        A = D.multiply(D.T)
    elif rule == "union":
        A = ((D + D.T) > 0).astype(np.int8)
    else:
        raise ValueError("rule must be 'mutual' or 'union'")
    A = sparse.csr_matrix(A, dtype=np.int8)
    A.setdiag(0)
    A.eliminate_zeros()
    return A


def reconstruction_error(M: np.ndarray, nbr_idx: np.ndarray, ks: Sequence[int]) -> pd.DataFrame:
    """Leave-one-out kNN reconstruction error ``E(k)`` (mean squared error per feature) and its SE."""
    n, d = M.shape
    kmax = max(ks)
    cs = np.cumsum(M[nbr_idx[:, :kmax]], axis=1)  # (n, kmax, d)
    rows = []
    for k in ks:
        zhat = cs[:, k - 1, :] / k
        e = ((M - zhat) ** 2).mean(1)
        rows.append({"k": k, "error": float(e.mean()), "se": float(e.std(ddof=1) / np.sqrt(n))})
    return pd.DataFrame(rows)


def _select_k(tab: pd.DataFrame, rule: str) -> int:
    best = tab.loc[tab["error"].idxmin()]
    if rule == "min":
        return int(best["k"])
    if rule == "one_se":
        ok = tab[tab["error"] <= best["error"] + best["se"]]
        return int(ok["k"].min())
    raise ValueError("k_rule must be 'min' or 'one_se'")


# --------------------------------------------------------------------------- comparisons
def _labels_codes(labels) -> np.ndarray:
    return pd.Categorical(pd.Series(labels).astype(str)).codes


def homophily_test(adjacency, labels, n_perm: int = 999, random_state=None) -> dict:
    """Share of edges joining units with the same label vs. random relabelling.

    Returns observed share, the expected share under random labels, the ratio
    (``> 1``: neighbours tend to share the label), Newman's assortativity
    coefficient ``r`` and a permutation p-value (one-sided, ``share >= observed``).
    """
    A = sparse.triu(sparse.csr_matrix(adjacency), 1).tocoo()
    if pd.Series(labels).isna().any():
        raise ValueError("labels contain missing values; give them an explicit label (e.g. 'unknown') or drop "
                         "those units")
    lab = _labels_codes(labels)
    if A.nnz == 0:
        return {"share_same": np.nan, "expected": np.nan, "ratio": np.nan, "assortativity": np.nan,
                "p_value": np.nan, "n_edges": 0}
    i, j = A.row, A.col

    def share(lb):
        return float(np.mean(lb[i] == lb[j]))

    obs = share(lab)
    rng = _default_rng(random_state)
    null = np.array([share(rng.permutation(lab)) for _ in range(n_perm)])
    # Newman assortativity for categorical labels
    K = lab.max() + 1
    E = np.zeros((K, K))
    np.add.at(E, (lab[i], lab[j]), 1)
    np.add.at(E, (lab[j], lab[i]), 1)
    E /= E.sum()
    a = E.sum(1)
    denom = 1 - (a ** 2).sum()
    r = float((np.trace(E) - (a ** 2).sum()) / denom) if denom > 0 else np.nan
    return {"share_same": obs, "expected": float(null.mean()), "ratio": obs / max(null.mean(), 1e-12),
            "assortativity": r, "p_value": float((1 + np.sum(null >= obs - 1e-12)) / (1 + n_perm)),
            "n_edges": int(A.nnz), "n_perm": n_perm}


def graph_overlap_test(A, B, n_perm: int = 999, random_state=None) -> dict:
    """Jaccard between two graphs on the same units, QAP p-value (random relabelling of B's nodes)."""
    A = sparse.triu(sparse.csr_matrix(A), 1).tocsr()
    B = sparse.csr_matrix(B)
    n = A.shape[0]
    Bu = sparse.triu(B, 1).tocsr()

    def jac(Bm):
        inter = A.multiply(Bm).nnz
        union = A.nnz + Bm.nnz - inter
        return inter / union if union else 1.0

    obs = jac(Bu)
    rng = _default_rng(random_state)
    null = []
    for _ in range(n_perm):
        p = rng.permutation(n)
        Bp = B[p][:, p]
        null.append(jac(sparse.triu(Bp, 1).tocsr()))
    null = np.array(null)
    return {"jaccard": float(obs), "expected": float(null.mean()), "ratio": float(obs / max(null.mean(), 1e-12)),
            "p_value": float((1 + np.sum(null >= obs - 1e-12)) / (1 + n_perm)), "n_perm": n_perm,
            "edges_A": int(A.nnz),
            "edges_B": int(Bu.nnz), "shared": int(A.multiply(Bu).nnz)}


def mantel_test(D1, D2, n_perm: int = 999, method: str = "spearman", max_units: int = 2000,
                random_state=None) -> dict:
    """Mantel test between two distance matrices (correlation of the off-diagonal entries).

    The p-value permutes the units of ``D2`` (rows and columns together).
    With more than ``max_units`` units a random subset is used.
    """
    from scipy.stats import rankdata

    D1, D2 = np.asarray(D1, float), np.asarray(D2, float)
    if np.isnan(D1).any() or np.isnan(D2).any():
        raise ValueError("distance matrices contain NaN")
    n = D1.shape[0]
    if D1.shape != (n, n) or D2.shape != (n, n):
        raise ValueError(f"distance matrices must be square and of the same size (got {D1.shape} and {D2.shape})")
    rng = _default_rng(random_state)
    sub = np.arange(n)
    if n > max_units:
        sub = np.sort(rng.choice(n, max_units, replace=False))
        D1, D2 = D1[np.ix_(sub, sub)], D2[np.ix_(sub, sub)]
        n = max_units
    iu = np.triu_indices(n, 1)
    x = D1[iu]
    y = D2[iu]
    if method == "spearman":
        # permuting units only moves the entries, so the ranks can be computed once
        x, y = rankdata(x), rankdata(y)
    x = (x - x.mean()) / (x.std() if x.std() > 0 else 1)
    y = (y - y.mean()) / (y.std() if y.std() > 0 else 1)
    Y = np.zeros((n, n))
    Y[iu] = y
    Y = Y + Y.T
    obs = float(np.mean(x * y))
    null = np.empty(n_perm)
    for b in range(n_perm):
        p = rng.permutation(n)
        null[b] = float(np.mean(x * Y[p[iu[0]], p[iu[1]]]))
    return {"r": obs, "p_value": float((1 + np.sum(null >= obs - 1e-12)) / (1 + n_perm)), "method": method,
            "n_perm": n_perm,
            "n_units": n, "null_q95": float(np.quantile(null, 0.95))}


def morans_i(values, adjacency, n_perm: int = 999, random_state=None) -> dict:
    """Moran's I of a variable on a graph (binary weights) with a permutation p-value.

    ``I = (n / S0) * sum_ij w_ij (x_i - xbar)(x_j - xbar) / sum_i (x_i - xbar)^2``;
    ``E[I] = -1/(n-1)`` under no spatial/graph autocorrelation.
    """
    W = sparse.csr_matrix(adjacency, dtype=float)
    x = np.asarray(values, float)
    if np.isnan(x).any():
        raise ValueError("values contain NaN; drop or impute them (and the corresponding units) first")
    n = len(x)
    S0 = W.sum()
    if S0 == 0 or np.std(x) == 0:
        return {"I": np.nan, "expected": -1 / (n - 1), "p_value": np.nan, "n_perm": n_perm,
                "note": "undefined: empty graph" if S0 == 0 else "undefined: constant variable"}

    def stat(v):
        z = v - v.mean()
        return float(n / S0 * (z @ (W @ z)) / (z @ z))

    obs = stat(x)
    rng = _default_rng(random_state)
    null = np.array([stat(rng.permutation(x)) for _ in range(n_perm)])
    return {"I": obs, "expected": -1 / (n - 1), "p_value": float((1 + np.sum(null >= obs - 1e-12)) / (1 + n_perm)),
            "n_perm": n_perm}


def spatial_knn_graph(coords, k: int = 8, rule: str = "mutual", haversine: bool = True) -> sparse.csr_matrix:
    """kNN graph from coordinates (``haversine=True`` expects columns latitude, longitude in degrees)."""
    from sklearn.neighbors import NearestNeighbors

    C = np.asarray(coords, float)
    if haversine:
        nn = NearestNeighbors(n_neighbors=k + 1, metric="haversine").fit(np.radians(C))
        _, idx = nn.kneighbors(np.radians(C))
    else:
        nn = NearestNeighbors(n_neighbors=k + 1).fit(C)
        _, idx = nn.kneighbors(C)
    clean = np.empty((len(C), k), int)
    for r in range(len(C)):
        row = idx[r][idx[r] != r][:k]
        clean[r] = row
    return knn_adjacency(clean, k, rule)


def haversine_matrix(coords) -> np.ndarray:
    """Great-circle distances in km between all pairs of (lat, lon) points."""
    C = np.radians(np.asarray(coords, float))
    lat, lon = C[:, 0][:, None], C[:, 1][:, None]
    a = np.sin((lat - lat.T) / 2) ** 2 + np.cos(lat) * np.cos(lat.T) * np.sin((lon - lon.T) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def taxonomic_distance(taxa: pd.DataFrame) -> np.ndarray:
    """Distance from a hierarchy of labels, finest last (e.g. Order, Family, Genus).

    ``d = 0`` same finest label, ..., ``d = L`` different at the coarsest level.
    """
    L = taxa.shape[1]
    n = len(taxa)
    D = np.full((n, n), float(L))
    for lvl, c in enumerate(taxa.columns):
        codes = _labels_codes(taxa[c])
        same = codes[:, None] == codes[None, :]
        D[same] = L - lvl - 1
    np.fill_diagonal(D, 0)
    return D


# --------------------------------------------------------------------------- result
@dataclass(eq=False)
class UnitGraph(ReportMixin):
    """Graph between units. Build it with :func:`fit_unit_graph`.

    Attributes
    ----------
    adjacency : scipy.sparse.csr_matrix (n, n) of 0/1
    names : unit labels
    k, rule, metric : construction
    tuning : DataFrame of the reconstruction error ``E(k)`` per metric
    neighbours : DataFrame (n, k) – the k nearest units of each unit
    """

    adjacency: sparse.csr_matrix
    names: list
    k: int
    rule: str
    metric: str
    tuning: pd.DataFrame
    features: list
    Z: np.ndarray = field(repr=False)
    data: pd.DataFrame = field(repr=False)
    nbr_idx: np.ndarray = field(repr=False)
    nbr_dist: np.ndarray = field(repr=False)
    options: dict = field(default_factory=dict)
    comparisons: dict = field(default_factory=dict)
    stability_: Optional[dict] = None

    @property
    def n_units(self) -> int:
        return self.adjacency.shape[0]

    @property
    def n_edges(self) -> int:
        return int(self.adjacency.nnz // 2)

    def degrees(self) -> pd.Series:
        return pd.Series(np.asarray(self.adjacency.sum(1)).ravel(), index=self.names, name="degree")

    def neighbours_of(self, unit, k: Optional[int] = None) -> pd.DataFrame:
        """The ``k`` most similar units of ``unit`` with their distances (and whether the edge is in the graph)."""
        i = self.names.index(unit) if not isinstance(unit, (int, np.integer)) else int(unit)
        k = k or self.k
        idx = self.nbr_idx[i, :k]
        return pd.DataFrame({"neighbour": [self.names[j] for j in idx], "distance": self.nbr_dist[i, :k],
                             "edge_in_graph": [bool(self.adjacency[i, j]) for j in idx]})

    def edge_list(self) -> pd.DataFrame:
        A = sparse.triu(self.adjacency, 1).tocoo()
        nm = np.asarray(self.names, dtype=object)
        return pd.DataFrame({"u": nm[A.row], "v": nm[A.col]})

    def to_networkx(self):
        import networkx as nx

        G = nx.from_scipy_sparse_array(self.adjacency)
        return nx.relabel_nodes(G, dict(enumerate(self.names)))

    # ------------------------------------------------------------- analyses
    def communities(self, method: str = "louvain", resolution: float = 1.0, n_starts: Optional[int] = None,
                    n_communities: Optional[int] = None, random_state=0):
        """Communities of the graph (see :func:`tangara.find_communities`); isolated units get their own label.

        Returns a :class:`~tangara.communities.Communities` object (``.labels`` is the
        Series of v0.4; the object also supports ``value_counts()``, ``np.asarray`` and
        indexing by unit name).
        """
        from .community import find_communities

        return find_communities(self, method=method, weight=None, resolution=resolution, n_starts=n_starts,
                                n_communities=n_communities, random_state=random_state)

    def compare_groups(self, labels, name: str = "groups", n_perm: int = 999, random_state=None) -> dict:
        """Homophily of a categorical attribute on the graph (see :func:`homophily_test`)."""
        if isinstance(labels, pd.Series) and set(map(str, labels.index)) >= set(self.names) \
                and not isinstance(labels.index, pd.RangeIndex):
            labels = labels.set_axis(labels.index.map(str)).loc[self.names]  # align by unit name
        out = homophily_test(self.adjacency, np.asarray(labels), n_perm, random_state)
        self.comparisons[name] = {"type": "groups", **out}
        return out

    def compare_graph(self, other, name: str = "graph", n_perm: int = 499, random_state=None) -> dict:
        """Overlap with another graph on the same units (see :func:`graph_overlap_test`)."""
        other = other.adjacency if isinstance(other, UnitGraph) else other
        out = graph_overlap_test(self.adjacency, other, n_perm, random_state)
        self.comparisons[name] = {"type": "graph", **out}
        return out

    def compare_distance(self, D, name: str = "distance", n_perm: int = 999, method: str = "spearman",
                         max_units: int = 2000, random_state=None) -> dict:
        """Mantel test between the covariate distance and an external distance ``D``."""
        from sklearn.metrics import pairwise_distances

        if self.metric == "gower":
            raw = self.data[self.features]
            num = raw.select_dtypes("number")
            cat = raw.drop(columns=num.columns)
            Dz = _gower(num.to_numpy(float), cat if cat.shape[1] else None)
        else:
            Dz = pairwise_distances(self.Z, metric="euclidean" if self.metric == "mahalanobis" else self.metric)
        out = mantel_test(Dz, D, n_perm, method, max_units, random_state)
        self.comparisons[name] = {"type": "distance", **out}
        return out

    def morans_i(self, values, n_perm: int = 999, random_state=None) -> dict:
        return morans_i(values, self.adjacency, n_perm, random_state)

    def _replicate_adjacencies(self, n_boot: int = 100, scheme: str = "features", noise: float = 0.1,
                               random_state=None, n_jobs: Optional[int] = None, progress: Optional[bool] = None):
        """Unit graphs rebuilt after resampling the covariates (``features``) or adding noise (``noise``)."""
        if self.metric == "gower":
            raise NotImplementedError("resampling is available for numeric covariates (non-Gower distances)")
        if scheme not in ("features", "noise"):
            raise ValueError("scheme must be 'features' or 'noise'")
        rng = _default_rng(random_state)
        d = self.Z.shape[1]
        # random numbers drawn up front: same result for any n_jobs
        # features: the resampled columns; noise: a seed for the noise matrix (drawn inside the task, so that
        # n_boot full-size matrices are never held in memory at once)
        draws = [rng.integers(0, d, d) if scheme == "features" else int(rng.integers(2**63))
                 for _ in range(n_boot)]

        def one(draw):
            if scheme == "features":
                # resampling the covariates with replacement (duplicated columns) is equivalent to integer
                # weights for every distance, including Manhattan and Mahalanobis
                idx, _ = _neighbours(self.Z[:, draw], self.k, self.metric)
            else:
                Zn = self.Z + noise * np.random.default_rng(draw).standard_normal(self.Z.shape)
                idx, _ = _neighbours(Zn, self.k, self.metric)
            return knn_adjacency(idx, self.k, self.rule)

        return run_tasks(one, draws, n_jobs=n_jobs, progress=progress, desc="unit-graph replicates")

    def stability(self, n_boot: int = 100, scheme: str = "features", noise: float = 0.1,
                  random_state=None, n_jobs: Optional[int] = None, progress: Optional[bool] = None) -> dict:
        """Edge support under resampling of the covariates (``features``) or added noise (``noise``)."""
        base = sparse.triu(self.adjacency, 1).tocsr()
        freq = sparse.csr_matrix(self.adjacency.shape, dtype=float)
        jac = []
        for A in self._replicate_adjacencies(n_boot, scheme, noise, random_state, n_jobs, progress):
            freq = freq + A
            Au = sparse.triu(A, 1).tocsr()
            inter = Au.multiply(base).nnz
            jac.append(inter / max(Au.nnz + base.nnz - inter, 1))
        freq = freq / n_boot
        sup = np.asarray(freq[base.nonzero()]).ravel()
        self.stability_ = {"scheme": scheme, "n_boot": n_boot, "mean_jaccard": float(np.mean(jac)),
                           "jaccard": np.array(jac), "edge_support": sup,
                           "share_edges_support_70": float(np.mean(sup >= 0.7)) if len(sup) else np.nan}
        return self.stability_

    # ------------------------------------------------------------- output
    def _build_report(self) -> Report:
        deg = self.degrees()
        r = Report("Graph between units",
                   "nodes = units, edge = covariate profiles among each other's k nearest (" + self.rule + " rule)")
        r.kv("units", self.n_units)
        r.kv("covariates", f"{len(self.features)}: " + ", ".join(self.features))
        r.kv("distance", f"{self.metric} on {self.options.get('standardize')}-standardised covariates")
        r.kv("k (neighbours)", f"{self.k}  (chosen by {self.options.get('k_rule')})")
        r.kv("edges", self.n_edges)
        r.kv("degree", f"mean {deg.mean():.2f}, max {int(deg.max())}, isolated {int((deg == 0).sum())}")
        t = self.tuning
        if t is not None and len(t):
            r.section("Choice of k: leave-one-out reconstruction error E(k)")
            show = t.copy()
            if show["metric"].nunique() > 1:
                best = show.loc[show.groupby("metric")["error"].idxmin()].sort_values("error")
                r.table(best[["metric", "k", "error", "se"]].reset_index(drop=True), col_floatfmt={"error": ".4f",
                                                                                                  "se": ".4f"})
                r.reading("best k and minimum error for each distance (see the note below on comparing "
                          "distances).")
            sub = show[show["metric"] == self.metric].reset_index(drop=True)
            sub["chosen"] = np.where(sub["k"] == self.k, "<--", "")
            r.text(f" E(k) for the chosen distance ({self.metric}):")
            r.table(sub[["k", "error", "se", "chosen"]], col_floatfmt={"error": ".4f", "se": ".4f"}, max_rows=30)
            r.reading("E(k) measures how well the k nearest units reconstruct each unit's standardised covariates. "
                      "It is computed in standardised Euclidean space, so it favours the Euclidean distance when "
                      "distances are compared; choose the distance on substantive grounds when they differ little. "
                      "E(k) always has a minimum, even without group structure: use stability() and the "
                      "comparisons below to judge whether the neighbourhoods are meaningful.")
        if self.stability_:
            s = self.stability_
            r.section("Stability")
            r.kv("scheme", f"{s['scheme']} ({s['n_boot']} replicates)")
            r.kv("mean Jaccard", s["mean_jaccard"])
            r.kv("share of edges, support>=0.7", f"{s['share_edges_support_70']:.1%}")
            if s["mean_jaccard"] < 0.5:
                r.warning(f"low stability (mean Jaccard {s['mean_jaccard']:.2f}): many individual edges would change "
                          "with slightly different covariates; interpret groups of edges (communities, homophily), "
                          "not single links.")
        if self.comparisons:
            r.section("Comparison with external structure")
            rows = []
            for name, c in self.comparisons.items():
                if c["type"] == "groups":
                    rows.append({"structure": name, "test": "homophily", "observed": c["share_same"],
                                 "expected": c["expected"], "ratio": c["ratio"],
                                 "extra": f"r = {c['assortativity']:.3f}",
                                 "p-value": format_pvalue(c["p_value"], c.get("n_perm")), "": stars(c["p_value"])})
                elif c["type"] == "graph":
                    rows.append({"structure": name, "test": "Jaccard (QAP)", "observed": c["jaccard"],
                                 "expected": c["expected"], "ratio": c["ratio"], "extra": f"{c['shared']} shared",
                                 "p-value": format_pvalue(c["p_value"], c.get("n_perm")), "": stars(c["p_value"])})
                else:
                    rows.append({"structure": name, "test": f"Mantel ({c['method']})", "observed": c["r"],
                                 "expected": "-", "ratio": "-", "extra": f"n = {c['n_units']}",
                                 "p-value": format_pvalue(c["p_value"], c.get("n_perm")), "": stars(c["p_value"])})
            r.table(pd.DataFrame(rows))
            types = {c["type"] for c in self.comparisons.values()}
            parts = []
            if "groups" in types:
                parts.append("homophily: share of edges joining units with the same label; ratio > 1 means "
                             "neighbours share the label more often than under random relabelling (p-value); r is "
                             "Newman's assortativity (0 = none, 1 = edges only within labels)")
            if "graph" in types:
                parts.append("Jaccard (QAP): overlap with another graph on the same units, compared with random "
                             "relabelling of its nodes; with many units a tiny overlap can be significant, so read "
                             "the Jaccard itself")
            if "distance" in types:
                parts.append("Mantel: rank correlation between covariate distance and the external distance over "
                             "all pairs (a global, large-scale association)")
            r.reading(". ".join(parts) + ".")
        return r

    def plot(self, coords=None, color_by=None, ax=None, title=None, max_edges: int = 20000):
        """Units on a map (``coords``) or on the first two principal components, edges drawn as thin lines."""
        from .plotting import plot_unit_graph

        return plot_unit_graph(self, coords=coords, color_by=color_by, ax=ax, title=title,
                               max_edges=max_edges).figure

    def plot_tuning(self, ax=None):
        from .plotting import plot_unit_tuning

        return plot_unit_tuning(self, ax=ax).figure


def fit_unit_graph(data, features: Optional[Sequence[str]] = None, k="auto", rule: str = "mutual",
                   metric="euclidean", standardize: str = "zscore", log: Sequence[str] = (), k_grid=None,
                   k_rule: str = "min", names=None) -> UnitGraph:
    """Build a graph between units from their covariates.

    Parameters
    ----------
    data : DataFrame, one row per unit
    features : columns used as covariates (default: all numeric columns)
    k : int or "auto"
        Number of nearest neighbours. ``"auto"`` minimises the leave-one-out
        reconstruction error over ``k_grid`` (``k_rule="min"``, default) or
        takes the smallest ``k`` within one standard error of the minimum
        (``"one_se"``; sparser graphs, more isolated units).
    rule : {"mutual", "union"}
        ``mutual`` = edge only if both units are among each other's ``k``
        nearest (AND rule); ``union`` = if either is (OR rule).
    metric : str or list
        One of ``euclidean``, ``manhattan``, ``cosine``, ``mahalanobis``,
        ``gower`` (mixed numeric/categorical). A list searches the metric
        jointly with ``k`` (the pair with the smallest error is used).
    standardize : {"zscore", "robust", "rank", "none"}
    log : columns to log-transform first (e.g. body mass)
    names : unit labels (default: the index of ``data``)

    Returns
    -------
    UnitGraph
    """
    k_given = k
    df, num, cat, M, C = _prepare(data, features, standardize, log)
    feats = num + (list(C.columns) if C is not None else [])
    n = len(df)
    names = [str(x) for x in (names if names is not None else df.index)]
    metrics = [metric] if isinstance(metric, str) else list(metric)
    for mt in metrics:
        if mt not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}")
    if k_grid is None:
        k_grid = sorted({int(x) for x in np.unique(np.round(np.geomspace(1, min(60, n - 1), 16)))})
    k_grid = [kk for kk in k_grid if 1 <= kk < n]
    if isinstance(k, (int, np.integer)) and not 1 <= k < n:
        raise ValueError(f"k = {k} must be between 1 and the number of units minus 1 ({n - 1})")
    if rule not in ("mutual", "union"):
        raise ValueError("rule must be 'mutual' or 'union'")
    kmax = max(k_grid + ([k] if isinstance(k, (int, np.integer)) else []))
    raw_num = df[num].to_numpy(float) if num else np.empty((n, 0))
    if log:
        raw_num = np.column_stack([np.log(df[c].astype(float).clip(lower=1e-12)) if c in log else df[c]
                                   for c in num]) if num else raw_num
    tabs, nbrs = [], {}
    for mt in metrics:
        idx, dist = _neighbours(M, kmax, mt, C if (mt == "gower" or C is not None) else None, raw_num)
        nbrs[mt] = (idx, dist)
        if M.size:
            t = reconstruction_error(M, idx, k_grid)
            t.insert(0, "metric", mt)
            tabs.append(t)
    tuning = pd.concat(tabs, ignore_index=True) if tabs else pd.DataFrame(columns=["metric", "k", "error", "se"])
    if C is not None:
        chosen = "gower"  # categorical covariates: Gower distance is always used
        if metrics != ["gower"]:
            import warnings

            warnings.warn("categorical covariates present: the Gower distance is used", UserWarning)
        tuning = tuning[tuning["metric"] == metrics[0]].assign(metric="gower") if len(tuning) else tuning
        nbrs = {"gower": nbrs[metrics[0]]}
    elif len(metrics) > 1 and len(tuning):
        chosen = tuning.loc[tuning["error"].idxmin(), "metric"]
    else:
        chosen = metrics[0]
    if k == "auto":
        if not len(tuning):
            raise ValueError("k='auto' needs numeric covariates; give k explicitly")
        k = _select_k(tuning[tuning["metric"] == chosen].reset_index(drop=True), k_rule)
    idx, dist = nbrs[chosen]
    A = knn_adjacency(idx, int(k), rule)
    return UnitGraph(A, names, int(k), rule, chosen, tuning, feats, M, df, idx, dist,
                     {"standardize": standardize, "k_rule": k_rule if k_given == "auto" else "fixed by the user",
                      "metrics_searched": metrics, "k_grid": k_grid})


def adjusted_rand(labels_a, labels_b) -> dict:
    """Adjusted Rand index and normalised mutual information between two partitions."""
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    a, b = _labels_codes(labels_a), _labels_codes(labels_b)
    return {"ari": float(adjusted_rand_score(a, b)), "nmi": float(normalized_mutual_info_score(a, b))}

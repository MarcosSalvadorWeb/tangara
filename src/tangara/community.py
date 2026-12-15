"""Communities (modules) of an estimated graph.

A community is a group of nodes with many edges among themselves and few to the rest
of the graph. On the Markov graph of the variables, a community is a block of variables
that depend on each other more than on the others (e.g. a cluster of currencies, of
brain regions, of friends); on a graph between units it is a group of similar units.

Everything works on top of objects the package already returns::

    res = tg.fit_graph(X)
    com = res.communities()          # Louvain, best of 25 starts, weights = edge strength
    com.report()                     # sizes, modularity, members, roles of the nodes
    com.table()                      # one row per community
    com.roles()                      # hubs and connectors (Guimerà & Amaral, 2005)
    com.compare(labels)              # agreement with known groups (ARI, NMI)
    com.stability(n_boot=100)        # co-assignment under bootstrap re-estimation of the graph
    com.test(n_perm=199)             # is the modularity higher than in random graphs with the same degrees?
    com.plot()

The same calls work on a :class:`~tangara.units.UnitGraph` (``ug.communities()``), on an
adjacency matrix (``tg.find_communities(A)``) or on a networkx graph.

Definitions
-----------
For a weighted graph with weights ``w_ij``, node strengths ``k_i = sum_j w_ij`` and total
weight ``2m = sum_i k_i``, the modularity of a partition ``c`` is (Newman, 2006)::

    Q = (1 / 2m) sum_ij [ w_ij - k_i k_j / 2m ] 1{c_i = c_j}

Within-module degree z-score ``z_i`` (how connected a node is inside its community) and
participation coefficient ``P_i = 1 - sum_s (k_is / k_i)^2`` (how evenly its edges are
spread over communities) give the seven node roles of Guimerà & Amaral (2005): hubs
(``z >= 2.5``) are provincial (``P <= 0.30``), connector (``P <= 0.75``) or kinless; the other
nodes are ultra-peripheral (``P <= 0.05``), peripheral (``P <= 0.62``), connector (``P <= 0.80``)
or kinless. A z-score of 2.5 needs a community of at least 8 nodes, so small graphs have no hubs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from ._parallel import default_rng as _default_rng
from ._parallel import run_tasks
from ._report import Report, ReportMixin, format_pvalue

METHODS = ("louvain", "greedy", "label_propagation", "spectral")


# --------------------------------------------------------------------------- input handling
def _as_weighted(graph, weight: Optional[str] = "strength"):
    """``(W, names, kind, source)``: symmetric weight matrix (scipy sparse or dense) from many inputs."""
    from scipy import sparse

    kind, source = "adjacency", None
    if hasattr(graph, "adjacency") and hasattr(graph, "edges") and hasattr(graph, "estimator"):  # GraphResult
        kind, source = "mrf", graph
        names = [str(c) for c in graph.adjacency.index]
        A = graph.adjacency.to_numpy().astype(float)
        if weight == "strength":
            S = graph.estimator.edge_strength_.loc[names, names].to_numpy()
            W = np.where(A > 0, np.maximum(S, 1e-12), 0.0)
        elif weight == "cmi" and "cmi" in graph.edges:
            W = np.zeros_like(A)
            pos = {n: i for i, n in enumerate(names)}
            for u, v, c in graph.edges[["u", "v", "cmi"]].itertuples(index=False):
                W[pos[u], pos[v]] = W[pos[v], pos[u]] = max(float(c), 1e-12)
        else:
            W = A
        return W, names, kind, source
    if hasattr(graph, "adjacency") and hasattr(graph, "n_units"):  # UnitGraph
        return graph.adjacency.astype(float).tocsr(), list(graph.names), "units", graph
    try:
        import networkx as nx

        if isinstance(graph, nx.Graph):
            names = [str(n) for n in graph.nodes]
            W = nx.to_scipy_sparse_array(graph, weight="weight" if weight else None, format="csr").astype(float)
            return W, names, "networkx", graph
    except ImportError:  # pragma: no cover
        pass
    if sparse.issparse(graph):
        W = sparse.csr_matrix(graph, dtype=float)
        return W, [str(i) for i in range(W.shape[0])], "adjacency", None
    names = [str(c) for c in graph.index] if hasattr(graph, "index") else None
    W = np.asarray(graph.to_numpy() if hasattr(graph, "to_numpy") else graph, dtype=float)
    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError("graph must be a square adjacency matrix, a GraphResult, a UnitGraph or a networkx graph")
    return W, names or [str(i) for i in range(W.shape[0])], "adjacency", None


def _nx_graph(W, names=None):
    import networkx as nx
    from scipy import sparse

    G = nx.from_scipy_sparse_array(W) if sparse.issparse(W) else nx.from_numpy_array(np.asarray(W))
    return G


def _labels_from_sets(sets, n):
    """Community labels 1..K, the largest community first (C1 in reports and plots)."""
    lab = np.zeros(n, dtype=int)
    for c, members in enumerate(sorted(sets, key=lambda s: (-len(s), min(s)))):
        lab[list(members)] = c + 1
    return lab


def _partition(W, method: str, resolution: float, n_starts: int, n_communities: Optional[int], seed):
    """Labels 0..K-1 (largest community first) and the modularity of the partition."""
    import networkx as nx

    G = _nx_graph(W)
    n = G.number_of_nodes()
    if G.number_of_edges() == 0:
        return np.arange(1, n + 1), 0.0
    if method == "louvain":
        rng = np.random.default_rng(seed)
        best, best_q = None, -np.inf
        for _ in range(max(int(n_starts), 1)):
            sets = nx.community.louvain_communities(G, weight="weight", resolution=resolution,
                                                    seed=int(rng.integers(2**31 - 1)))
            q = nx.community.modularity(G, sets, weight="weight", resolution=resolution)
            if q > best_q + 1e-12:
                best, best_q = sets, q
        sets = best
    elif method == "greedy":
        sets = nx.community.greedy_modularity_communities(G, weight="weight", resolution=resolution)
    elif method == "label_propagation":
        sets = list(nx.community.asyn_lpa_communities(G, weight="weight", seed=int(np.random.default_rng(seed)
                                                                                  .integers(2**31 - 1))))
    elif method == "spectral":
        from scipy import sparse
        from sklearn.cluster import SpectralClustering

        if n_communities is None:
            raise ValueError("method='spectral' needs n_communities")
        M = W.toarray() if sparse.issparse(W) else np.asarray(W)
        M = M + 1e-9 * (M.sum() / max(n * n, 1)) * (1 - np.eye(n))  # keeps isolated nodes from breaking the solver
        lab = SpectralClustering(n_clusters=int(n_communities), affinity="precomputed",
                                 random_state=int(np.random.default_rng(seed).integers(2**31 - 1))).fit_predict(M)
        sets = [set(np.flatnonzero(lab == k)) for k in np.unique(lab)]
    else:
        raise ValueError(f"method must be one of {METHODS}")
    sets = [set(s) for s in sets if len(s)]
    q = float(nx.community.modularity(G, sets, weight="weight", resolution=resolution))
    return _labels_from_sets(sets, n), q


def _roles(W, lab):
    """Within-module degree z-score and participation coefficient of each node."""
    from scipy import sparse

    n = len(lab)
    K = int(lab.max()) + 1
    H = sparse.csr_matrix((np.ones(n), (np.arange(n), lab)), shape=(n, K))
    ks = np.asarray((W @ H).todense()) if sparse.issparse(W) else np.asarray(W, dtype=float) @ H.toarray()
    k = ks.sum(1)
    k_in = ks[np.arange(n), lab]
    z = np.zeros(n)
    for c in range(K):
        m = lab == c
        sd = k_in[m].std()
        z[m] = (k_in[m] - k_in[m].mean()) / sd if sd > 0 else 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        P = np.where(k > 0, 1 - ((ks / np.where(k > 0, k, 1)[:, None]) ** 2).sum(1), 0.0)
    # Guimerà & Amaral (2005): hubs (z >= 2.5) and non-hubs, split by the participation coefficient
    role = np.where(
        z >= 2.5,
        np.where(P <= 0.30, "provincial hub", np.where(P <= 0.75, "connector hub", "kinless hub")),
        np.where(P <= 0.05, "ultra-peripheral", np.where(P <= 0.62, "peripheral",
                                                         np.where(P <= 0.80, "connector", "kinless"))))
    role = np.where(k == 0, "isolated", role)
    return k, k_in, z, P, role


def _rewire(W, rng, n_swaps_per_edge: int = 10):
    """Degree-preserving randomisation (double edge swaps) of the binary graph; weights are shuffled on edges."""
    import networkx as nx

    G = _nx_graph(W)
    m = G.number_of_edges()
    if m < 2:
        return W
    w = np.array([d.get("weight", 1.0) for _, _, d in G.edges(data=True)])
    H = nx.Graph()
    H.add_nodes_from(G.nodes)
    H.add_edges_from(G.edges)
    try:
        nx.double_edge_swap(H, nswap=n_swaps_per_edge * m, max_tries=100 * n_swaps_per_edge * m,
                            seed=int(rng.integers(2**31 - 1)))
    except nx.NetworkXException:
        pass
    rng.shuffle(w)
    for (u, v), x in zip(H.edges, w):
        H[u][v]["weight"] = float(x)
    from scipy import sparse

    R = nx.to_scipy_sparse_array(H, nodelist=sorted(H.nodes), weight="weight", format="csr")
    return R if sparse.issparse(W) else R.toarray()


# --------------------------------------------------------------------------- result object
@dataclass(eq=False)
class Communities(ReportMixin):
    """Partition of the nodes of a graph into communities (see :func:`find_communities`).

    Attributes
    ----------
    labels : Series node -> community (0 = largest)
    modularity : Newman modularity Q of the partition
    method, resolution : how it was found
    """

    labels: pd.Series
    modularity: float
    method: str
    resolution: float
    W: object = field(repr=False)
    kind: str = "adjacency"
    source: object = field(default=None, repr=False)
    options: dict = field(default_factory=dict, repr=False)
    stability_: Optional[dict] = field(default=None, repr=False)
    test_: Optional[dict] = field(default=None, repr=False)
    comparisons: dict = field(default_factory=dict, repr=False)

    # ---------------------------------------------------------------- basic views
    @property
    def n_communities(self) -> int:
        return int(self.labels.max()) if len(self.labels) else 0

    @property
    def groups(self) -> dict:
        """Community -> list of members."""
        return {f"C{c}": list(self.labels.index[self.labels == c]) for c in range(1, self.n_communities + 1)}

    def __len__(self):
        return len(self.labels)

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.labels.to_numpy(), dtype=dtype)

    def __getitem__(self, key):
        return self.labels[key]

    def value_counts(self, **kwargs):
        return self.labels.value_counts(**kwargs)

    def table(self) -> pd.DataFrame:
        """One row per community: size, edges inside/outside, density, conductance and members."""
        from scipy import sparse

        M = self.W.toarray() if sparse.issparse(self.W) and self.W.shape[0] <= 3000 else self.W
        lab = self.labels.to_numpy()
        B = (M > 0) if not sparse.issparse(M) else (M > 0).astype(float)
        rows = []
        for c in range(1, self.n_communities + 1):
            m = lab == c
            idx = np.flatnonzero(m)
            if sparse.issparse(B):
                sub = B[idx][:, idx]
                e_in = int(sub.sum() / 2)
                cut = int(B[idx].sum() - sub.sum())
                vol = float(self.W[idx].sum())
                w_in = float(self.W[idx][:, idx].sum() / 2)
            else:
                e_in = int(B[np.ix_(m, m)].sum() / 2)
                cut = int(B[m][:, ~m].sum())
                vol = float(np.asarray(M)[m].sum())
                w_in = float(np.asarray(M)[np.ix_(m, m)].sum() / 2)
            size = int(m.sum())
            pairs = size * (size - 1) / 2
            members = list(self.labels.index[m])
            rows.append({"community": f"C{c}", "size": size, "edges_inside": e_in, "edges_out": cut,
                         "density": e_in / pairs if pairs else np.nan,
                         "conductance": cut / max(2 * e_in + cut, 1) if size else np.nan,
                         "weight_inside": w_in, "volume": vol,
                         "members": ", ".join(map(str, members[:12])) + (" …" if len(members) > 12 else "")})
        return pd.DataFrame(rows)

    def roles(self) -> pd.DataFrame:
        """Node roles: strength, strength inside its community, z-score, participation, role."""
        k, k_in, z, P, role = _roles(self.W, self.labels.to_numpy() - 1)
        out = pd.DataFrame({"node": self.labels.index, "community": [f"C{c}" for c in self.labels.to_numpy()],
                            "strength": k,
                            "strength_inside": k_in, "z_within": z, "participation": P, "role": role})
        out["_c"] = self.labels.to_numpy()
        return out.sort_values(["_c", "z_within"], ascending=[True, False], ignore_index=True).drop(columns="_c")

    # ---------------------------------------------------------------- comparisons and inference
    def compare(self, labels, name: str = "groups") -> dict:
        """Agreement with known groups: adjusted Rand index, normalised mutual information and the cross table.

        ``labels`` is a Series indexed by node name, a dict, or a sequence in node order.
        """
        from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

        if isinstance(labels, dict):
            labels = pd.Series(labels)
        if isinstance(labels, pd.Series) and not isinstance(labels.index, pd.RangeIndex):
            labels = labels.set_axis(labels.index.map(str)).reindex(self.labels.index)
        lab = pd.Series(np.asarray(labels), index=self.labels.index)
        ok = lab.notna().to_numpy()
        a, b = self.labels.to_numpy()[ok], lab.to_numpy()[ok].astype(str)
        out = {"ari": float(adjusted_rand_score(a, b)), "nmi": float(normalized_mutual_info_score(a, b)),
               "n": int(ok.sum()), "crosstab": pd.crosstab(pd.Series(a, name="community"),
                                                              pd.Series(b, name=name))}
        self.comparisons[name] = out
        return out

    def test(self, n_perm: int = 199, random_state=None, n_jobs: Optional[int] = None,
             progress: Optional[bool] = None) -> dict:
        """Is the community structure stronger than in random graphs with the same degrees?

        The test is done on the 0/1 graph: the communities of the observed graph (without weights) are
        compared with those of graphs rewired by double edge swaps, which keep every degree exactly,
        partitioned with the same method (Guimerà, Sales-Pardo & Amaral, 2004: random graphs also have
        high modularity, so Q alone is not evidence). Weights are not used because shuffling them over
        the rewired edges would not keep the node strengths.
        """
        from scipy import sparse

        B = (self.W > 0).astype(float)
        B = B.tocsr() if sparse.issparse(B) else np.asarray(B, dtype=float)
        rng = _default_rng(random_state)
        seeds = [int(x) for x in rng.integers(0, 2**31 - 1, n_perm)]
        opt = self.options
        q_obs = _partition(B, self.method, self.resolution, opt.get("n_starts", 10), opt.get("n_communities"),
                           int(rng.integers(2**31 - 1)))[1]

        def one(seed):
            R = _rewire(B, np.random.default_rng(seed))
            return _partition(R, self.method, self.resolution, opt.get("n_starts", 10), opt.get("n_communities"),
                              seed)[1]

        null = np.array(run_tasks(one, seeds, n_jobs=n_jobs, progress=progress, desc="modularity null"))
        p = (1 + np.sum(null >= q_obs - 1e-12)) / (n_perm + 1)
        z = (q_obs - null.mean()) / null.std() if null.std() > 0 else np.nan
        self.test_ = {"modularity": q_obs, "null_mean": float(null.mean()), "null_sd": float(null.std()),
                      "z": float(z), "p_value": float(p), "n_perm": n_perm, "null": null, "on": "0/1 graph"}
        return self.test_

    def stability(self, n_boot: int = 100, random_state=None, n_jobs: Optional[int] = None,
                  progress: Optional[bool] = None, **kwargs) -> dict:
        """Co-assignment frequencies under re-estimation of the graph.

        For an MRF graph (from :func:`tangara.fit_graph`) the graph is re-estimated on
        bootstrap sub-samples (same method and penalty; ``scheme`` etc. passed to
        :meth:`GraphResult.bootstrap`). For a graph between units the covariates are
        resampled (:meth:`UnitGraph.stability`). In each replicate the communities are found
        again with the same method; the result has the co-assignment matrix (share of
        replicates in which two nodes fall in the same community), the adjusted Rand index
        of each replicate with the reference partition, and a consensus partition
        (communities of the co-assignment graph).
        """
        from sklearn.metrics import adjusted_rand_score

        if self.kind == "mrf":
            boot = self.source.bootstrap(n_boot=n_boot, random_state=random_state, n_jobs=n_jobs,
                                         progress=progress, **kwargs)
            mats = boot.extra["graphs"]
            names = list(self.source.adjacency.index)
            res_tpl = self.source

            def weights(A):
                # edge weights of a replicate: its own edges with the full-data strength where available
                S = res_tpl.estimator.edge_strength_.loc[names, names].to_numpy()
                return np.where(A > 0, np.where(S > 0, S, np.nanmedian(S[S > 0]) if (S > 0).any() else 1.0), 0.0)

            Ws = [weights(A) for A in mats]
        elif self.kind == "units":
            Ws = self.source._replicate_adjacencies(n_boot=n_boot, random_state=random_state, n_jobs=n_jobs,
                                                    progress=progress, **kwargs)
        else:
            raise NotImplementedError("stability() needs communities found on a GraphResult or a UnitGraph")
        opt = self.options
        rng = _default_rng(random_state)
        seeds = [int(x) for x in rng.integers(0, 2**31 - 1, len(Ws))]
        labs = run_tasks(lambda t: _partition(t[0], self.method, self.resolution, opt.get("n_starts", 10),
                                              opt.get("n_communities"), t[1])[0],
                         list(zip(Ws, seeds)), n_jobs=1, progress=progress, desc="communities")
        n = len(self.labels)
        ref = self.labels.to_numpy()
        ari = np.array([adjusted_rand_score(ref, L) for L in labs])
        out = {"n_boot": len(labs), "ari": ari, "mean_ari": float(ari.mean())}
        if n <= 3000:
            C = np.zeros((n, n))
            for L in labs:
                C += L[:, None] == L[None, :]
            C /= len(labs)
            cons, _ = _partition(np.where(C >= 0.5, C, 0.0) - np.diag(np.diag(C)), "louvain", 1.0, 10, None, 0)
            out["coassignment"] = pd.DataFrame(C, index=self.labels.index, columns=self.labels.index)
            out["consensus"] = pd.Series(cons, index=self.labels.index, name="consensus")
            same = ref[:, None] == ref[None, :]
            off = ~np.eye(n, dtype=bool)
            out["within_coassignment"] = float(C[same & off].mean()) if (same & off).any() else np.nan
            out["between_coassignment"] = float(C[~same].mean()) if (~same).any() else np.nan
            node_stab = np.array([C[i, same[i] & off[i]].mean() if (same[i] & off[i]).any() else 1.0
                                  for i in range(n)])
            out["node_stability"] = pd.Series(node_stab, index=self.labels.index)
        self.stability_ = out
        return out

    # ---------------------------------------------------------------- output
    def _build_report(self) -> Report:
        t = self.table()
        r = Report("Communities of the graph", "groups of nodes with more edges inside than to the rest")
        r.kv("graph", {"mrf": "Markov graph of the variables", "units": "graph between units"}.get(self.kind,
                                                                                                   self.kind))
        r.kv("method", f"{self.method}" + (f" (best of {self.options.get('n_starts')} starts)"
                                            if self.method == "louvain" else "")
             + (f", resolution {self.resolution:g}" if self.resolution != 1 else ""))
        r.kv("weights", self.options.get("weight") or "none (0/1)")
        r.kv("communities", f"{self.n_communities} (sizes {', '.join(map(str, t['size'].head(8)))}"
                            + (" …" if len(t) > 8 else "") + ")")
        r.kv("modularity Q", f"{self.modularity:.3f}")
        if self.test_ is not None:
            tt = self.test_
            r.kv("Q of the 0/1 graph", f"{tt['modularity']:.3f}")
            r.kv("Q in random graphs", f"{tt['null_mean']:.3f} ± {tt['null_sd']:.3f} (same degrees, 0/1)")
            r.kv("p-value (Q)", format_pvalue(tt["p_value"], n_perm=tt["n_perm"]))
        if self.stability_ is not None:
            st = self.stability_
            r.kv("stability (mean ARI)", f"{st['mean_ari']:.3f} over {st['n_boot']} replicates")
            if "within_coassignment" in st:
                r.kv("co-assignment", f"within {st['within_coassignment']:.2f}, between "
                                      f"{st['between_coassignment']:.2f}")
        r.section("Communities")
        show = t[["community", "size", "edges_inside", "edges_out", "density", "conductance", "members"]]
        r.table(show, col_floatfmt={"density": ".2f", "conductance": ".2f"}, max_rows=20)
        if len(self.labels) <= 200:
            ro = self.roles()
            key = ro if self._details else ro[ro["role"].str.contains("hub|connector|kinless")]
            if len(key):
                r.section("Node roles" if self._details else "Key nodes")
                r.table(key[["node", "community", "role", "z_within", "participation"]].reset_index(drop=True),
                        col_floatfmt={"z_within": ".2f", "participation": ".2f"},
                        max_rows=200 if self._details else 15)
        for name, c in self.comparisons.items():
            r.kv(f"vs {name}", f"ARI {c['ari']:.3f}, NMI {c['nmi']:.3f} (n = {c['n']})")
        r.reading(self._reading(t))
        return r

    def _reading(self, t) -> str:
        Q = self.modularity
        if self.n_communities <= 1:
            return "the graph has a single community: no block of nodes is more connected inside than outside."
        level = "high" if Q >= 0.4 else "moderate" if Q >= 0.3 else "low"
        txt = f"Q = {Q:.2f} is {level} in absolute terms (Q above about 0.3 is often read as clear structure)"
        if self.test_ is not None:
            tt = self.test_
            txt += f". On the 0/1 graph Q = {tt['modularity']:.2f}"
            if tt["p_value"] < 0.05:
                txt += (f", higher than in random graphs with the same degrees ({tt['null_mean']:.2f} ± "
                        f"{tt['null_sd']:.2f}): the communities are not just a by-product of the degrees.")
            else:
                txt += (f", but random graphs with the same degrees reach {tt['null_mean']:.2f} ± "
                        f"{tt['null_sd']:.2f}: with this few edges the partition is not clearly better than chance, "
                        "so read it as a description, not as evidence of modules.")
        else:
            txt += "; compare with random graphs (test()) before calling it a modular structure."
        if self.kind == "mrf":
            txt += (" In a Markov graph, variables of one community are conditionally dependent mostly on each other; "
                    "the conductance column is the share of each community's edges that leave it (low = well "
                    "separated). Connectors link communities and are the variables through which dependence "
                    "spreads from one block to another.")
        if self.stability_ is not None:
            a = self.stability_["mean_ari"]
            word = "stable" if a >= 0.7 else "partly stable" if a >= 0.4 else "unstable"
            txt += (f" Under re-estimation the partition is {word} (mean ARI {a:.2f}); the co-assignment matrix "
                    "shows which nodes move.")
        return txt

    def plot(self, ax=None, layout: str = "spring", title: Optional[str] = None, show_stability: bool = True,
             kind: str = "diagnostics"):
        """Four diagnostic panels (graph by community, node roles, co-assignment or sizes, modularity test);
        with ``ax`` or ``kind="graph"`` only the graph (plus the co-assignment matrix after :meth:`stability`)."""
        if ax is not None or kind == "graph" or self.kind == "units":
            from .plotting import plot_communities

            return plot_communities(self, ax=ax, layout=layout, title=title, show_stability=show_stability)
        from .figures import communities_figure

        return communities_figure(self, layout=layout)


def find_communities(graph, method: str = "louvain", weight: Optional[str] = "strength", resolution: float = 1.0,
                     n_starts: Optional[int] = None, n_communities: Optional[int] = None,
                     random_state=0) -> Communities:
    """Find communities of a graph.

    Parameters
    ----------
    graph : GraphResult (from :func:`fit_graph`), UnitGraph, adjacency matrix (DataFrame,
        array or scipy sparse) or networkx graph
    method : {"louvain", "greedy", "label_propagation", "spectral"}
        ``"louvain"`` (default; Blondel et al., 2008) maximises modularity; it is randomised,
        so the best of ``n_starts`` runs is kept. ``"greedy"``: Clauset–Newman–Moore
        agglomeration (deterministic). ``"label_propagation"``: fast, for very large graphs.
        ``"spectral"``: spectral clustering with a fixed ``n_communities``.
    weight : for an MRF graph, ``"strength"`` (pseudo-log-likelihood drop of each edge,
        default), ``"cmi"`` (conditional mutual information) or ``None`` (0/1 edges)
    resolution : larger values give more, smaller communities (Reichardt & Bornholdt, 2006)
    n_starts : Louvain runs (best modularity kept); default 25 for graphs up to 500 nodes, 3 above
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    W, names, kind, source = _as_weighted(graph, weight)
    if n_starts is None:
        n_starts = 25 if W.shape[0] <= 500 else 3
    lab, q = _partition(W, method, resolution, n_starts, n_communities, random_state)
    return Communities(pd.Series(lab, index=names, name="community"), q, method, float(resolution), W, kind, source,
                       {"weight": weight if kind == "mrf" else None, "n_starts": n_starts,
                        "n_communities": n_communities})

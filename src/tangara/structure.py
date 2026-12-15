"""Structure of an estimated graph: centralities, key nodes, bridges, motifs and their stability.

:func:`analyze_graph` (or ``GraphResult.structure()``) summarises the estimated Markov graph:

* **Structural summary** - nodes, edges, density, connected components, diameter, mean shortest
  path, transitivity, degree assortativity and the small-world ratios ``C / C_null`` and
  ``L / L_null`` against degree-preserving random graphs.
* **Centralities** per node - degree, strength (sum of the edge strengths, i.e. of the drops in
  pseudo-log-likelihood), betweenness, closeness, eigenvector centrality, clustering and k-core.
  In a Markov graph the neighbours of a node are its Markov blanket, so degree is the size of
  the blanket and betweenness measures how much conditional dependence between other variables
  passes through the node.
* **Key nodes** - the nodes with the best mean rank over degree, strength and betweenness, and the
  articulation points (removing them disconnects the graph: conditional independence between the
  parts given the node).
* **Bridges** - edges whose removal disconnects the graph: the only route of dependence between
  two groups of variables.
* **Motifs** - counts of triangles, open triads (2-paths), 3-stars, 4-cycles and 4-cliques compared
  with degree-preserving random graphs (z-scores and two-sided Monte Carlo p-values). An excess of
  triangles means dependence organised in tightly knit groups beyond what the degrees imply.
* **Bootstrap stability** (``n_boot > 0``) - the same quantities on graphs re-estimated on block
  resamples: an interval for every node's degree and betweenness, the probability of each node to
  be among the key nodes, and of each edge to be present and to be a bridge.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from ._parallel import default_rng as _default_rng
from ._report import Report, ReportMixin

__all__ = ["analyze_graph", "GraphStructure", "motif_counts"]

MOTIFS = ["triangles", "open triads", "3-stars", "4-cycles", "4-cliques"]


def _A(graph) -> pd.DataFrame:
    if hasattr(graph, "adjacency") and isinstance(getattr(graph, "adjacency"), pd.DataFrame):
        return (graph.adjacency > 0).astype(int)
    if hasattr(graph, "adjacency_"):
        return (graph.adjacency_ > 0).astype(int)
    A = pd.DataFrame(graph)
    return (A > 0).astype(int)


def motif_counts(A: np.ndarray) -> dict:
    """Counts of the undirected motifs on 3 and 4 nodes in a 0/1 adjacency matrix.

    triangles = tr(A^3)/6; open triads = sum_v C(d_v, 2) - 3 x triangles; 3-stars = sum_v C(d_v, 3);
    4-cycles = (1/2) sum_{u<v} C(c_uv, 2), with c_uv the common neighbours of u and v (all 4-cycles,
    with or without chords); 4-cliques by enumeration.
    """
    A = (np.asarray(A) > 0).astype(np.int64)
    np.fill_diagonal(A, 0)
    d = A.sum(1)
    A2 = A @ A
    tri = int(np.trace(A2 @ A) // 6)
    wedges = int((d * (d - 1) // 2).sum() - 3 * tri)
    stars = int((d * (d - 1) * (d - 2) // 6).sum())
    C = np.triu(A2, 1)
    cyc4 = int((C * (C - 1) // 2).sum() // 2)
    k4 = 0
    p = len(A)
    nb = [set(np.flatnonzero(A[i])) for i in range(p)]
    for i in range(p):
        for j in nb[i]:
            if j <= i:
                continue
            common = sorted(x for x in nb[i] & nb[j] if x > j)
            for a_i, a in enumerate(common):
                for b in common[a_i + 1:]:
                    if b in nb[a]:
                        k4 += 1
    return {"triangles": tri, "open triads": wedges, "3-stars": stars, "4-cycles": cyc4, "4-cliques": k4}


def _nx(A: pd.DataFrame, W: Optional[pd.DataFrame] = None):
    import networkx as nx

    G = nx.Graph()
    G.add_nodes_from(A.index)
    a = A.to_numpy()
    names = list(A.index)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if a[i, j]:
                w = float(W.iloc[i, j]) if W is not None else 1.0
                G.add_edge(names[i], names[j], weight=w, distance=1.0)
    return G


def _centralities(A: pd.DataFrame, W: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    import networkx as nx

    G = _nx(A, W)
    names = list(A.index)
    deg = dict(G.degree())
    stren = dict(G.degree(weight="weight")) if W is not None else deg
    btw = nx.betweenness_centrality(G, normalized=True)
    clo = nx.closeness_centrality(G)
    try:
        eig = nx.eigenvector_centrality_numpy(G) if G.number_of_edges() else {v: 0.0 for v in names}
    except Exception:  # disconnected graphs may fail to converge
        eig = {v: np.nan for v in names}
    clu = nx.clustering(G)
    G2 = G.copy()
    G2.remove_edges_from(nx.selfloop_edges(G2))
    core = nx.core_number(G2)
    art = set(nx.articulation_points(G)) if G.number_of_edges() else set()
    out = pd.DataFrame({"node": names, "degree": [deg[v] for v in names], "strength": [stren[v] for v in names],
                        "betweenness": [btw[v] for v in names], "closeness": [clo[v] for v in names],
                        "eigenvector": [abs(eig[v]) for v in names], "clustering": [clu[v] for v in names],
                        "core": [core[v] for v in names], "articulation": [v in art for v in names]})
    ranks = out[["degree", "strength", "betweenness"]].rank(ascending=False, method="average")
    out["mean_rank"] = ranks.mean(axis=1)
    return out


def _summary(A: pd.DataFrame) -> dict:
    import networkx as nx

    G = _nx(A)
    p, m = G.number_of_nodes(), G.number_of_edges()
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    big = G.subgraph(comps[0]) if comps else G
    out = {"nodes": p, "edges": m, "density": 2 * m / max(p * (p - 1), 1),
           "components": len(comps), "isolated nodes": sum(1 for c in comps if len(c) == 1),
           "largest component": len(comps[0]) if comps else 0,
           "diameter": nx.diameter(big) if big.number_of_edges() else 0,
           "mean shortest path": nx.average_shortest_path_length(big) if big.number_of_edges() else np.nan,
           "transitivity": nx.transitivity(G), "mean clustering": nx.average_clustering(G)}
    try:
        out["degree assortativity"] = float(nx.degree_assortativity_coefficient(G)) if m > 1 else np.nan
    except Exception:
        out["degree assortativity"] = np.nan
    return out


def _null_stats(A: pd.DataFrame, n_null: int, rng) -> pd.DataFrame:
    """Motif counts, transitivity and mean shortest path of degree-preserving rewired graphs."""
    from .community import _rewire

    rows = []
    a = A.to_numpy().astype(float)
    for _ in range(n_null):
        R = _rewire(a, rng)
        R = (np.asarray(R) > 0).astype(int)
        Rd = pd.DataFrame(R, index=A.index, columns=A.index)
        s = _summary(Rd)
        rows.append({**motif_counts(R), "transitivity": s["transitivity"],
                     "mean shortest path": s["mean shortest path"]})
    return pd.DataFrame(rows)


@dataclass(eq=False)
class GraphStructure(ReportMixin):
    """Output of :func:`analyze_graph`.

    Attributes
    ----------
    summary : dict - structural summary
    nodes : DataFrame - centralities per node (and bootstrap intervals when ``n_boot > 0``)
    edges : DataFrame - edges with strength, edge betweenness, bridge flag (and bootstrap frequencies)
    motifs : DataFrame - observed counts, null mean and sd, z-score and p-value of every motif
    key_nodes : list - nodes with the best mean rank of degree, strength and betweenness
    """

    adjacency: pd.DataFrame
    summary: dict
    nodes: pd.DataFrame
    edges: pd.DataFrame
    motifs: pd.DataFrame
    key_nodes: list
    n_null: int
    n_boot: int = 0
    communities: Optional[object] = field(default=None, repr=False)
    weights: Optional[pd.DataFrame] = field(default=None, repr=False)
    boot: dict = field(default_factory=dict, repr=False)

    @property
    def bridges(self) -> pd.DataFrame:
        return self.edges[self.edges["bridge"]].reset_index(drop=True)

    @property
    def articulation_points(self) -> list:
        return self.nodes.loc[self.nodes["articulation"], "node"].tolist()

    def _build_report(self) -> Report:
        s = self.summary
        r = Report("Graph structure", "centralities, key nodes, bridges and motifs of the estimated Markov graph")
        r.kv("nodes / edges", f"{s['nodes']} / {s['edges']} (density {s['density']:.3f})")
        r.kv("components", f"{s['components']} (largest {s['largest component']} nodes, "
                           f"{s['isolated nodes']} isolated)")
        r.kv("diameter / mean path", f"{s['diameter']} / {s['mean shortest path']:.2f} (largest component)")
        r.kv("transitivity", f"{s['transitivity']:.3f}  (random graphs, same degrees: "
                             f"{s.get('transitivity_null', np.nan):.3f})")
        if np.isfinite(s.get("small_world_C", np.nan)):
            r.kv("small-world ratios", f"C/C_null = {s['small_world_C']:.2f}, L/L_null = "
                                       f"{s.get('small_world_L', np.nan):.2f}")
        r.kv("degree assortativity", s["degree assortativity"])
        r.section("Key nodes (best mean rank of degree, strength and betweenness)")
        cols = ["node", "degree", "strength", "betweenness", "clustering", "articulation"]
        if self.n_boot:
            cols += ["P(key)", "degree 90%"]
        top = self.nodes.sort_values("mean_rank").head(10)[cols]
        r.table(top, col_floatfmt={"strength": ".1f", "betweenness": ".3f", "clustering": ".2f", "P(key)": ".2f"})
        if self.articulation_points:
            r.kv("articulation points", ", ".join(self.articulation_points))
        r.section("Bridges (edges whose removal disconnects the graph)")
        b = self.bridges
        if len(b):
            show = ["u", "v", "strength", "edge betweenness"] + (["P(present)", "P(bridge)"] if self.n_boot else [])
            r.table(b[show], col_floatfmt={"strength": ".1f", "edge betweenness": ".3f"})
        else:
            r.text("   none: every edge lies on a cycle")
        r.section(f"Motifs vs {self.n_null} degree-preserving random graphs")
        mt = self.motifs.copy()
        from ._report import format_pvalue, stars

        mt["p-value"] = [format_pvalue(x) for x in self.motifs["p_value"]]
        mt[""] = [stars(x) for x in self.motifs["p_value"]]
        cols = ["motif", "observed", "null mean", "null sd", "z"] + (["boot 90%"] if self.n_boot else []) + \
            ["p-value", ""]
        r.table(mt[cols], col_floatfmt={"null mean": ".1f", "null sd": ".1f", "z": ".2f"})
        txt = ("in a Markov graph the neighbours of a node are its Markov blanket: degree is the number of variables "
               "a node depends on directly, betweenness how much of the dependence between other variables runs "
               "through it, and an articulation point separates the graph (the parts are conditionally independent "
               "given it). Motif z-scores compare the graph with random graphs that have the same degrees: z > 2 "
               "for triangles means dependence organised in tight groups beyond what the degrees imply.")
        if self.n_boot:
            txt += (f" P(key) is the share of {self.n_boot} bootstrap graphs in which the node is among the "
                    f"{len(self.key_nodes)} key nodes; P(bridge) the share in which the edge is a bridge.")
        else:
            txt += " Use n_boot > 0 to see how stable these conclusions are."
        r.reading(txt)
        return r

    def plot(self, layout: str = "spring", random_state: int = 0):
        """Four diagnostic panels: (a) the graph with key nodes and bridges, (b) centralities, (c) motif
        z-scores, (d) bootstrap stability of the key nodes (or the edge strengths without bootstrap)."""
        from .palettes import ACTIVE, INSTITUCIONAL
        from .plotting import _plt, _style, graph_layout

        plt = _plt()
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.5))
        a, b, c, d = axes.ravel()
        A = self.adjacency.to_numpy()
        names = list(self.adjacency.index)
        pos = graph_layout(A, layout, random_state)
        nodes = self.nodes.set_index("node").loc[names]
        bridges = {tuple(sorted(x)) for x in zip(self.bridges["u"], self.bridges["v"])}
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                if A[i, j]:
                    br = tuple(sorted((names[i], names[j]))) in bridges
                    a.plot(pos[[i, j], 0], pos[[i, j], 1], color=INSTITUCIONAL["muted_coral"] if br else "#9aa5ad",
                           lw=2.6 if br else 1.2, ls="--" if br else "-", zorder=1)
        if self.communities is not None:
            lab = self.communities.labels.loc[names].to_numpy()
            col = [ACTIVE[(int(x) - 1) % len(ACTIVE)] for x in lab]
        else:
            col = [ACTIVE[0]] * len(names)
        btw = nodes["betweenness"].to_numpy()
        size = 220 + 1400 * (btw / btw.max() if btw.max() > 0 else 0)
        edge = ["#1b1b1b" if x else "white" for x in nodes["articulation"]]
        a.scatter(pos[:, 0], pos[:, 1], s=size, c=col, edgecolors=edge, linewidths=2.2, zorder=2)
        for k, nm in enumerate(names):
            a.annotate(nm, pos[k], xytext=(0, -np.sqrt(size[k]) / 2 - 7), textcoords="offset points", ha="center",
                       va="top", fontsize=8, color="#333333")
        a.set_axis_off()
        a.set_title("(a) Graph: size = betweenness, black ring = articulation,\n     dashed = bridge", loc="left",
                    fontsize=10)
        # (b) centralities of the top nodes
        _style(b)
        top = self.nodes.sort_values("mean_rank").head(12).iloc[::-1]
        y = np.arange(len(top))
        dn = top["degree"] / max(top["degree"].max(), 1)
        bn = top["betweenness"] / max(top["betweenness"].max(), 1e-12)
        b.barh(y + 0.2, dn, height=0.38, color=ACTIVE[0], label="degree (scaled)")
        b.barh(y - 0.2, bn, height=0.38, color=ACTIVE[1], label="betweenness (scaled)")
        if self.n_boot and "degree_lo" in top:
            dm = max(top["degree"].max(), 1)
            b.errorbar(dn, y + 0.2, xerr=[dn - top["degree_lo"] / dm,
                                                                      top["degree_hi"] / dm - dn],
                       fmt="none", ecolor="#333333", lw=1, capsize=2)
        b.set_yticks(y, top["node"])
        b.set_xlim(0, 1.15)
        b.legend(frameon=False, fontsize=8, loc="lower right")
        b.set_title("(b) Centralities of the 12 best-ranked nodes", loc="left", fontsize=10)
        # (c) motif z-scores
        _style(c)
        mt = self.motifs
        z = mt["z"].to_numpy(float)
        zc = np.where(np.isfinite(z), z, 0)
        c.bar(range(len(mt)), zc, color=[ACTIVE[0] if v >= 0 else ACTIVE[1] for v in zc], width=0.6)
        for lv in (-2, 2):
            c.axhline(lv, color="#777777", ls=":", lw=1)
        c.axhline(0, color="#333333", lw=0.8)
        c.set_xticks(range(len(mt)), mt["motif"], rotation=20)
        c.set_ylabel("z-score vs random graphs (same degrees)")
        c.set_title("(c) Motifs: excess (+) or deficit (-)", loc="left", fontsize=10)
        # (d) stability or edge strengths
        _style(d)
        if self.n_boot:
            st = self.nodes.sort_values("P(key)", ascending=True).tail(12)
            d.barh(range(len(st)), st["P(key)"], color=ACTIVE[2])
            d.set_yticks(range(len(st)), st["node"])
            d.set_xlim(0, 1)
            d.axvline(0.5, color="#777777", ls=":", lw=1)
            d.set_xlabel(f"share of {self.n_boot} bootstrap graphs")
            d.set_title("(d) Stability: P(node is a key node)", loc="left", fontsize=10)
        else:
            e = self.edges.sort_values("strength", ascending=False).head(20).iloc[::-1]
            d.barh(range(len(e)), e["strength"], color=[INSTITUCIONAL["muted_coral"] if x else ACTIVE[0]
                                                        for x in e["bridge"]])
            d.set_yticks(range(len(e)), [f"{u} - {v}" for u, v in zip(e["u"], e["v"])], fontsize=8)
            d.set_xlabel("edge strength (pseudo-log-likelihood drop)")
            d.set_title("(d) Strongest edges (coral = bridge)", loc="left", fontsize=10)
        fig.tight_layout()
        return fig


def analyze_graph(graph, n_null: int = 200, n_boot: int = 0, n_key: Optional[int] = None, communities=None,
                  scheme: str = "subsample", block_size=None, random_state=None, n_jobs=None,
                  progress=None) -> GraphStructure:
    """Structure of an estimated graph: summary, centralities, key nodes, bridges, motifs, stability.

    Parameters
    ----------
    graph : GraphResult (recommended: edge strengths and bootstrap available) or adjacency DataFrame
    n_null : degree-preserving random graphs for the motif and small-world comparisons
    n_boot : bootstrap graphs for the stability of centralities, key nodes and bridges (0 = skip; needs a
        GraphResult)
    n_key : number of key nodes (default ``max(3, round(sqrt(p)))``)
    communities : optional :class:`~tangara.Communities` to colour the nodes (``True``: compute them)
    scheme, block_size : bootstrap scheme (see :meth:`GraphResult.bootstrap`)
    """
    import networkx as nx

    A = _A(graph)
    names = list(A.index)
    p = len(names)
    W = None
    if hasattr(graph, "edges") and isinstance(getattr(graph, "edges"), pd.DataFrame) and "strength" in graph.edges:
        W = pd.DataFrame(0.0, index=names, columns=names)
        for u, v, s in zip(graph.edges["u"], graph.edges["v"], graph.edges["strength"]):
            W.loc[u, v] = W.loc[v, u] = float(s)
    n_key = int(n_key or max(3, round(np.sqrt(p))))
    rng = _default_rng(random_state)
    nodes = _centralities(A, W)
    summary = _summary(A)
    key = nodes.sort_values("mean_rank").head(n_key)["node"].tolist()
    G = _nx(A, W)
    ebt = nx.edge_betweenness_centrality(G, normalized=True) if G.number_of_edges() else {}
    br = {tuple(sorted(e)) for e in nx.bridges(G)} if G.number_of_edges() else set()
    erows = []
    for u, v in G.edges():
        erows.append({"u": u, "v": v, "strength": float(W.loc[u, v]) if W is not None else 1.0,
                      "edge betweenness": ebt.get((u, v), ebt.get((v, u), 0.0)), "bridge": tuple(sorted((u, v))) in br})
    edges = pd.DataFrame(erows, columns=["u", "v", "strength", "edge betweenness", "bridge"])
    edges = edges.sort_values("strength", ascending=False, ignore_index=True)
    obs = motif_counts(A.to_numpy())
    null = _null_stats(A, n_null, rng) if n_null and summary["edges"] >= 2 else pd.DataFrame()
    mrows = []
    for mname in MOTIFS:
        x = obs[mname]
        if len(null):
            nv = null[mname].to_numpy(float)
            mu, sd = nv.mean(), nv.std(ddof=1)
            z = (x - mu) / sd if sd > 0 else (0.0 if x == mu else np.sign(x - mu) * np.inf)
            pv = min(1.0, 2 * min((1 + np.sum(nv >= x)) / (len(nv) + 1), (1 + np.sum(nv <= x)) / (len(nv) + 1)))
        else:
            mu = sd = z = pv = np.nan
        mrows.append({"motif": mname, "observed": x, "null mean": mu, "null sd": sd, "z": z, "p_value": pv})
    motifs = pd.DataFrame(mrows)
    if len(null):
        tn = float(null["transitivity"].mean())
        ln = float(np.nanmean(null["mean shortest path"]))
        summary["transitivity_null"] = tn
        summary["small_world_C"] = summary["transitivity"] / tn if tn > 0 else np.nan
        summary["small_world_L"] = summary["mean shortest path"] / ln if ln > 0 else np.nan
    if communities is True and hasattr(graph, "communities"):
        communities = graph.communities()
    boot = {}
    if n_boot:
        if not hasattr(graph, "bootstrap"):
            raise ValueError("n_boot > 0 needs a GraphResult (the graphs are re-estimated on resamples)")
        res = graph.bootstrap(n_boot=n_boot, scheme=scheme, block_size=block_size,
                              random_state=int(rng.integers(2**31 - 1)), n_jobs=n_jobs, progress=progress)
        graphs = res.extra.get("graphs", [])
        degs, btws, keyc, artc = [], [], np.zeros(p), np.zeros(p)
        pres = {(u, v): 0 for u, v in zip(edges["u"], edges["v"])}
        brc = dict(pres)
        mcounts = []
        for Gb in graphs:
            Ab = pd.DataFrame(np.asarray(Gb), index=names, columns=names)
            cb = _centralities(Ab).set_index("node").loc[names]
            degs.append(cb["degree"].to_numpy())
            btws.append(cb["betweenness"].to_numpy())
            kb = set(cb.sort_values("mean_rank").head(n_key).index)
            keyc += np.array([x in kb for x in names])
            artc += cb["articulation"].to_numpy()
            Gx = _nx(Ab)
            bb = {tuple(sorted(e)) for e in nx.bridges(Gx)} if Gx.number_of_edges() else set()
            for (u, v) in pres:
                if Ab.loc[u, v]:
                    pres[(u, v)] += 1
                    brc[(u, v)] += tuple(sorted((u, v))) in bb
            mcounts.append(motif_counts(Ab.to_numpy()))
        B = max(len(graphs), 1)
        degs, btws = np.array(degs), np.array(btws)
        nodes = nodes.set_index("node").loc[names].reset_index()
        nodes["degree_lo"], nodes["degree_hi"] = np.quantile(degs, 0.05, axis=0), np.quantile(degs, 0.95, axis=0)
        nodes["degree 90%"] = [f"[{lo:.0f}, {hi:.0f}]" for lo, hi in zip(nodes["degree_lo"], nodes["degree_hi"])]
        nodes["betweenness_lo"] = np.quantile(btws, 0.05, axis=0)
        nodes["betweenness_hi"] = np.quantile(btws, 0.95, axis=0)
        nodes["P(key)"] = keyc / B
        nodes["P(articulation)"] = artc / B
        edges["P(present)"] = [pres[(u, v)] / B for u, v in zip(edges["u"], edges["v"])]
        edges["P(bridge)"] = [brc[(u, v)] / B for u, v in zip(edges["u"], edges["v"])]
        mc = pd.DataFrame(mcounts)
        motifs["boot 90%"] = [f"[{np.quantile(mc[m], 0.05):.0f}, {np.quantile(mc[m], 0.95):.0f}]" for m in MOTIFS]
        boot = {"result": res, "motif_counts": mc}
    return GraphStructure(A, summary, nodes, edges, motifs, key, int(n_null), int(n_boot), communities, W, boot)

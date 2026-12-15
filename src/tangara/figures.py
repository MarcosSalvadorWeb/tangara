"""Four-panel diagnostic figures (one set per analysis, in the spirit of the GAMLSS ``plot()``).

Every result object of the package draws a 2 x 2 figure with panels (a)-(d): what was estimated,
how uncertain it is, whether the assumptions behind it look reasonable, and the decision. The
functions here build the figures that are not in :mod:`tangara.plotting`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .palettes import INSTITUCIONAL
from .plotting import PALETTE, TEXT_SECONDARY, _plt, _seq_cmap, _style, plot_graph

GREY = "#bcbcbc"


def _fig4(title: str = None, size=(12, 9.2)):
    plt = _plt()
    fig, axes = plt.subplots(2, 2, figsize=size)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INSTITUCIONAL["deep_teal"], fontweight="bold")
    return fig, axes.ravel()


def _finish(fig, title=None):
    fig.tight_layout(rect=(0, 0, 1, 0.965) if title else None)
    return fig


# --------------------------------------------------------------------------- GraphResult
def graph_result_figure(res, true_adjacency=None, layout: str = "spring", node_groups=None):
    """(a) graph, (b) adjacency coloured by CMI, (c) edge effect sizes, (d) tuning curve or degrees."""
    title = f"Estimated graph - {res.method} (" + ", ".join(f"{k}={v}" for k, v in res.params.items()
                                                            if k in ("c", "level")) + ")"
    fig, (a, b, c, d) = _fig4(title)
    W = getattr(res.estimator, "edge_strength_", None)
    plot_graph(res.adjacency, weights=W, ax=a, layout=layout, true_adjacency=true_adjacency, node_groups=node_groups,
               title=None)
    a.set_title("(a) Graph (edge width = strength)", loc="left", fontsize=10)
    names = list(res.adjacency.index)
    M = np.zeros((len(names), len(names)))
    for u, v, x in zip(res.edges["u"], res.edges["v"], res.edges.get("cmi", res.edges["strength"])):
        i, j = names.index(u), names.index(v)
        M[i, j] = M[j, i] = x
    im = b.imshow(np.where(M > 0, M, np.nan), cmap=_seq_cmap(), interpolation="nearest")
    b.set_facecolor("#f4f4f4")
    fs = 8 if len(names) <= 20 else 6
    b.set_xticks(range(len(names)), names, rotation=90, fontsize=fs)
    b.set_yticks(range(len(names)), names, fontsize=fs)
    fig.colorbar(im, ax=b, fraction=0.046, pad=0.03, label="CMI (nats)")
    b.set_title("(b) Adjacency matrix (colour = conditional mutual information)", loc="left", fontsize=10)
    _style(c)
    e = res.edges.head(20).iloc[::-1]
    if len(e):
        val = e["cmi"] if "cmi" in e else e["strength"]
        sign = e["association"] if "association" in e else pd.Series(1.0, index=e.index)
        col = [PALETTE[0] if (np.isfinite(sg) and sg >= 0) else PALETTE[1] for sg in sign]
        c.barh(range(len(e)), val, color=col, height=0.7)
        c.set_yticks(range(len(e)), [f"{u} - {v}" for u, v in zip(e["u"], e["v"])], fontsize=8)
        c.set_xlabel("conditional mutual information (nats per observation)")
    c.set_title("(c) Edge effect sizes (blue = positive, orange = negative assoc.)", loc="left", fontsize=10)
    _style(d)
    if res.tuning is not None:
        t = res.tuning
        x = t["value"].to_numpy(float)
        col = t.attrs.get("scoring", "pseudo_loglik_mean")
        se = col.replace("_mean", "_se")
        d.errorbar(x, t[col], yerr=t[se], fmt="o-", color=PALETTE[0], capsize=2, ms=4)
        sel = t[t["selected"]]
        d.axvline(float(sel["value"].iloc[0]), color=PALETTE[1], ls="--", lw=1.2, label="selected")
        d.set_xscale("log")
        d.set_xlabel(f"penalty parameter ({t.attrs.get('parameter', 'c')}, log scale)")
        d.set_ylabel("held-out pseudo-log-likelihood per row")
        d2 = d.twinx()
        d2.plot(x, t["n_edges_mean"], color=GREY, lw=1.2, ls=":")
        d2.set_ylabel("edges (dotted)", color=TEXT_SECONDARY)
        d.legend(frameon=False, fontsize=8)
        d.set_title("(d) Cross-validation of the penalty", loc="left", fontsize=10)
    else:
        deg = res.adjacency.sum(1).to_numpy()
        k = np.arange(deg.max() + 2)
        d.bar(k, [np.sum(deg == x) for x in k], color=PALETTE[0], width=0.7)
        d.set_xlabel("degree (size of the Markov blanket)")
        d.set_ylabel("variables")
        d.set_title("(d) Degree distribution (penalty not tuned: use tune=True)", loc="left", fontsize=10)
    return _finish(fig, title)


# --------------------------------------------------------------------------- convergence
def convergence_figure(conv):
    """(a) Jaccard vs m, (b) number of edges vs m, (c) Hamming distance vs m, (d) spread of the Jaccard."""
    title = f"Convergence of the estimated graph ({conv.sampling} sub-samples)"
    fig, (a, b, c, d) = _fig4(title)
    t = conv.table
    g = t.groupby("m")
    m = np.array(sorted(t["m"].unique()))
    for ax in (a, b, c, d):
        _style(ax)
    mean, sd = g["jaccard_full"].mean().loc[m], g["jaccard_full"].std().fillna(0).loc[m]
    a.fill_between(m, (mean - sd).clip(0, 1), (mean + sd).clip(0, 1), color=PALETTE[0], alpha=0.18, lw=0)
    a.plot(m, mean, "o-", color=PALETTE[0], label="vs full-data graph")
    if "jaccard_truth" in t:
        a.plot(m, g["jaccard_truth"].mean().loc[m], "s--", color=PALETTE[1], label="vs true graph")
    a.set_ylim(0, 1.03)
    a.set_xlabel("sub-sample size m")
    a.set_ylabel("Jaccard index")
    a.legend(frameon=False, fontsize=8)
    a.set_title("(a) Agreement with the full-data graph (band = +-1 sd)", loc="left", fontsize=10)
    ne = g["n_edges"]
    b.fill_between(m, ne.quantile(0.1).loc[m], ne.quantile(0.9).loc[m], color=PALETTE[2], alpha=0.2, lw=0)
    b.plot(m, ne.mean().loc[m], "o-", color=PALETTE[2])
    b.set_xlabel("sub-sample size m")
    b.set_ylabel("edges")
    b.set_title("(b) Number of edges (band = 10-90%)", loc="left", fontsize=10)
    c.plot(m, g["hamming_full"].mean().loc[m], "o-", color=PALETTE[3])
    c.set_xlabel("sub-sample size m")
    c.set_ylabel("edges differing from the full-data graph")
    c.set_title("(c) Hamming distance", loc="left", fontsize=10)
    data = [t.loc[t["m"] == x, "jaccard_full"].to_numpy() for x in m]
    bp = d.boxplot(data, positions=range(len(m)), widths=0.55, patch_artist=True, showfliers=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("#dbe6f7")
        patch.set_edgecolor(PALETTE[0])
    d.set_xticks(range(len(m)), [str(int(x)) for x in m], rotation=45)
    d.set_xlabel("sub-sample size m")
    d.set_ylabel("Jaccard index")
    d.set_title("(d) Replicate spread", loc="left", fontsize=10)
    return _finish(fig, title)


# --------------------------------------------------------------------------- edge tests
def edge_tests_figure(res):
    """(a) effect sizes and significance, (b) p-value QQ plot, (c) volcano, (d) the two directions."""
    from .plotting import plot_edge_tests

    t = res.table
    title = f"Edge permutation tests ({t.attrs.get('method', '')}, {t.attrs.get('n_perm', '')} permutations)"
    fig, (a, b, c, d) = _fig4(title, size=(12.5, max(9.2, 0.28 * len(t) + 5)))
    plot_edge_tests(res, ax=a)
    a.set_title("(a) Effect size and significance (filled = BH 5%)", loc="left", fontsize=10)
    a.legend().remove() if a.get_legend() else None
    for ax in (b, c, d):
        _style(ax)
    if len(t):
        p = np.sort(t["p_value"].to_numpy(float))
        exp = (np.arange(1, len(p) + 1) - 0.5) / len(p)
        b.plot(-np.log10(exp), -np.log10(p), "o", color=PALETTE[0], ms=5)
        lim = max(-np.log10(exp).max(), -np.log10(p).max()) * 1.05
        b.plot([0, lim], [0, lim], color=TEXT_SECONDARY, ls="--", lw=1)
        floor = t.attrs.get("min_attainable_p")
        if floor:
            b.axhline(-np.log10(2 * floor), color=GREY, ls=":", lw=1, label="smallest attainable p")
            b.legend(frameon=False, fontsize=8)
        b.set_xlabel("expected -log10 p (uniform)")
        b.set_ylabel("observed -log10 p")
        cm = np.maximum(t["stat_vu"].astype(float), t["stat_uv"].astype(float))
        sig = t["significant"].to_numpy(bool)
        c.scatter(cm[~sig], -np.log10(t["p_value"][~sig].astype(float)), s=30, facecolors="white",
                  edgecolors=PALETTE[0])
        c.scatter(cm[sig], -np.log10(t["p_value"][sig].astype(float)), s=30, color=PALETTE[0])
        c.set_xscale("log")
        c.set_xlabel("CMI (nats, log scale)")
        c.set_ylabel("-log10 p")
        lp = -np.log10(t["p_vu"].astype(float).clip(lower=1e-6))
        lq = -np.log10(t["p_uv"].astype(float).clip(lower=1e-6))
        d.scatter(lp, lq, s=30, color=[PALETTE[0] if s_ else GREY for s_ in sig])
        mx = max(lp.max(), lq.max()) * 1.05 + 0.1
        d.plot([0, mx], [0, mx], color=TEXT_SECONDARY, ls="--", lw=1)
        d.set_xlabel("-log10 p, v given its neighbours")
        d.set_ylabel("-log10 p, u given its neighbours")
    b.set_title("(b) p-values against uniform (points above the line = signal)", loc="left", fontsize=10)
    c.set_title("(c) Effect size vs p-value", loc="left", fontsize=10)
    d.set_title("(d) Agreement of the two directions", loc="left", fontsize=10)
    return _finish(fig, title)


# --------------------------------------------------------------------------- communities
def communities_figure(com, layout: str = "spring"):
    """(a) graph by community, (b) Guimera-Amaral roles, (c) co-assignment or sizes, (d) modularity test."""
    from .plotting import plot_communities

    title = f"Communities - {com.method} (Q = {com.modularity:.2f}, {com.n_communities} communities)"
    fig, (a, b, c, d) = _fig4(title)
    plot_communities(com, ax=a, layout=layout, title="(a) Graph coloured by community")
    a.title.set_fontsize(10)
    a.title.set_ha("left")
    for ax in (b, c, d):
        _style(ax)
    r = com.roles()
    k = r["community"].map(lambda x: int(str(x)[1:]) - 1)
    b.scatter(r["participation"], r["z_within"], s=40, c=[PALETTE[int(i) % len(PALETTE)] for i in k],
              edgecolors="white", linewidths=0.6)
    for x, y, nm in zip(r["participation"], r["z_within"], r["node"]):
        if abs(y) > 1.5 or x > 0.62:
            b.annotate(str(nm), (x, y), xytext=(3, 3), textcoords="offset points", fontsize=7)
    b.axhline(2.5, color=TEXT_SECONDARY, ls="--", lw=1)
    for xv in (0.05, 0.3, 0.62, 0.8):
        b.axvline(xv, color=GREY, ls=":", lw=0.8)
    b.set_xlim(-0.02, 1)
    b.set_xlabel("participation coefficient P (links to other communities)")
    b.set_ylabel("within-community z-score")
    b.set_title("(b) Node roles (Guimera & Amaral; hub above z = 2.5)", loc="left", fontsize=10)
    st = com.stability_
    if st is not None and "coassignment" in st and len(com.labels) <= 60:
        lab = com.labels
        order = np.argsort(lab.to_numpy(), kind="stable")
        M = st["coassignment"].to_numpy()[np.ix_(order, order)]
        c.grid(False)
        im = c.imshow(M, cmap=_seq_cmap(), vmin=0, vmax=1)
        names = [str(lab.index[i]) for i in order]
        fs = 7 if len(names) <= 25 else 5
        c.set_xticks(range(len(names)), names, rotation=90, fontsize=fs)
        c.set_yticks(range(len(names)), names, fontsize=fs)
        fig.colorbar(im, ax=c, fraction=0.046, pad=0.03)
        c.set_title(f"(c) Co-assignment over {st['n_boot']} bootstrap graphs (ARI {st['mean_ari']:.2f})",
                    loc="left", fontsize=10)
    else:
        sizes = com.labels.value_counts().sort_index()
        c.bar([f"C{i}" for i in sizes.index], sizes.to_numpy(),
              color=[PALETTE[(int(i) - 1) % len(PALETTE)] for i in sizes.index])
        c.set_ylabel("nodes")
        c.set_title("(c) Community sizes (run .stability() for co-assignment)", loc="left", fontsize=10)
    tt = com.test_
    if tt is not None and "null" in tt:
        nl = np.asarray(tt["null"], float)
        d.hist(nl, bins=25, color=GREY, edgecolor="white", label="random graphs, same degrees")
        d.axvline(tt.get("observed", com.modularity), color=PALETTE[1], lw=2,
                  label=f"observed (p = {tt.get('p_value', np.nan):.3g})")
        d.legend(frameon=False, fontsize=8)
        d.set_xlabel("modularity Q of the best partition")
        d.set_title("(d) Modularity test", loc="left", fontsize=10)
    else:
        r2 = r.sort_values("strength")
        d.barh(range(len(r2)), r2["strength"], color="#dbe6f7", height=0.7, label="total")
        d.barh(range(len(r2)), r2["strength_inside"], color=PALETTE[0], height=0.7, label="inside its community")
        d.set_yticks(range(len(r2)), r2["node"], fontsize=7 if len(r2) <= 30 else 5)
        d.legend(frameon=False, fontsize=8)
        d.set_xlabel("strength")
        d.set_title("(d) Strength inside vs total (run .test() for the null)", loc="left", fontsize=10)
    return _finish(fig, title)


# --------------------------------------------------------------------------- interaction
def interaction_figure(it):
    """(a) lambda with 95% CI, (b) homogeneity across strata, (c) bootstrap distribution, (d) tests."""
    title = f"Interaction test: {it.u} - {it.v}"
    fig, (a, b, c, d) = _fig4(title)
    for ax in (a, b, c, d):
        _style(ax)
    t = it.table
    y = np.arange(len(t))[::-1]
    labs = [f"{x} / {z}" for x, z in zip(t.iloc[:, 0], t.iloc[:, 1])]
    ok = np.isfinite(t["lambda"].to_numpy(float))
    a.errorbar(t["lambda"][ok], y[ok], xerr=[(t["lambda"] - t["95% CI low"])[ok], (t["95% CI high"] - t["lambda"])[ok]],
               fmt="o", color=PALETTE[0], capsize=3, ms=6)
    a.axvline(0, color="#191919", lw=0.8)
    a.set_yticks(y, labs, fontsize=8)
    ref = f"{it.ref_states[0]} / {it.ref_states[1]}" if it.ref_states else "state 0 / state 0"
    a.set_xlabel(f"lambda = conditional log odds ratio vs reference {ref}")
    a.set_title(f"(a) Interaction ({it.u} / {it.v} states), 95% CI", loc="left", fontsize=10)
    k = int(np.nanargmax(np.abs(np.where(ok, it.lam, np.nan)))) if ok.any() else 0
    if it.counts is not None and ok.any():
        n = it.counts
        ku, kv = n.shape[:2]
        pairs = [(aa, bb) for aa in range(1, ku) for bb in range(1, kv)]
        aa, bb = pairs[k]
        n11, n00, n10, n01 = n[aa, bb], n[0, 0], n[aa, 0], n[0, bb]
        tot = n11 + n00 + n10 + n01
        lo = np.log((n11 + 0.5) * (n00 + 0.5) / ((n10 + 0.5) * (n01 + 0.5)))
        keep = tot >= 10
        order = np.argsort(-tot[keep])
        b.scatter(np.arange(keep.sum()), lo[keep][order], s=12 + 120 * tot[keep][order] / tot.max(),
                  color=PALETTE[2], alpha=0.8, edgecolors="white")
        b.axhline(it.lam[k], color=PALETTE[0], lw=1.6, label="pooled (Mantel-Haenszel)")
        b.axhline(0, color="#191919", lw=0.7)
        b.set_xlabel("strata of S (largest first; size = observations)")
        b.set_ylabel("log odds ratio in the stratum")
        b.legend(frameon=False, fontsize=8)
        b.set_title(f"(b) Homogeneity across strata (entry {labs[k]})", loc="left", fontsize=10)
    else:
        b.set_title("(b) Homogeneity across strata (no estimable entry)", loc="left", fontsize=10)
    if it.boot_lambda is not None and ok.any():
        bl = np.asarray(it.boot_lambda)[:, k]
        bl = bl[np.isfinite(bl)]
        c.hist(bl, bins=30, color="#dbe6f7", edgecolor=PALETTE[0])
        c.axvline(it.lam[k], color=PALETTE[0], lw=2, label="estimate")
        c.axvline(it.ci_low[k], color=PALETTE[1], ls="--", lw=1.2, label="95% CI (normal)")
        c.axvline(it.ci_high[k], color=PALETTE[1], ls="--", lw=1.2)
        c.legend(frameon=False, fontsize=8)
        c.set_xlabel(f"lambda, entry {labs[k]}")
        c.set_title(f"(c) Block-bootstrap distribution ({it.n_boot} replicates, blocks of {it.block})", loc="left",
                    fontsize=10)
    else:
        c.set_title("(c) Bootstrap distribution (n_boot = 0)", loc="left", fontsize=10)
    names = ["LR chi-square\n(indep. rows)", "permutation\nwithin S", "Wald, bootstrap\ncovariance"]
    ps = [it.p_chi2, it.p_perm, it.p_wald]
    src = {"chi-square": 0, "permutation": 1, "bootstrap Wald": 2}[it.p_value_source]
    vals = [-np.log10(max(x, 1e-16)) if np.isfinite(x) else 0 for x in ps]
    d.bar(range(3), vals, color=[PALETTE[0] if i == src else GREY for i in range(3)], width=0.6)
    d.axhline(-np.log10(0.05), color=TEXT_SECONDARY, ls="--", lw=1)
    d.set_xticks(range(3), names, fontsize=8)
    d.set_ylabel("-log10 p (dashed: 0.05)")
    d.set_title("(d) Tests of lambda = 0 (blue = the one the conclusion uses)", loc="left", fontsize=10)
    return _finish(fig, title)


# --------------------------------------------------------------------------- dependence change
def dependence_change_figure(test, top: int = 15):
    """(a) lambda by period, (b) evidence per edge, (c) before vs after, (d) marginal shifts."""
    t = test.table
    title = "Dependence change test (interactions by period; marginals free)"
    if not len(t):
        plt = _plt()
        fig, ax = plt.subplots(figsize=(8, 2.4))
        ax.axis("off")
        ax.text(0.5, 0.5, "No edges to test: the graph has no edges, or none could be estimated in every period.",
                ha="center", va="center", fontsize=10, color=INSTITUCIONAL["deep_teal"], wrap=True)
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INSTITUCIONAL["deep_teal"], fontweight="bold")
        return fig
    fig, (a, b, c, d) = _fig4(title, size=(12.5, max(9.2, 0.42 * min(len(t), top) + 5)))
    for ax in (a, b, c, d):
        _style(ax)
    tt = t.sort_values("p_value").head(top).iloc[::-1]
    g = test.groups
    y = np.arange(len(tt))
    off = np.linspace(-0.18, 0.18, len(g)) if len(g) > 1 else [0.0]
    for k, gv in enumerate(g):
        lam, se = tt[f"lambda_{gv}"].to_numpy(float), tt[f"se_{gv}"].to_numpy(float)
        a.errorbar(lam, y + off[k], xerr=1.96 * se, fmt="o", ms=4.5, color=PALETTE[k % len(PALETTE)], capsize=2,
                   lw=1.2, label=str(gv))
    a.axvline(0, color="#191919", lw=0.7)
    a.set_yticks(y, [f"{u} - {v}" + ("  *" if q < 0.05 else "") for u, v, q in zip(tt["u"], tt["v"], tt["q_bh"])],
                 fontsize=8)
    a.legend(frameon=False, fontsize=8, loc="lower right")
    a.set_xlabel("interaction lambda (rms for multi-state pairs)")
    a.set_title("(a) Interaction by period (* = BH q < 0.05)", loc="left", fontsize=10)
    lp = -np.log10(tt["p_value"].astype(float).clip(lower=1e-16))
    b.barh(y, lp.fillna(0), color=[PALETTE[1] if q < 0.05 else GREY for q in tt["q_bh"]], height=0.7)
    b.axvline(-np.log10(0.05), color=TEXT_SECONDARY, ls="--", lw=1)
    b.set_yticks(y, [f"{u} - {v}" for u, v in zip(tt["u"], tt["v"])], fontsize=8)
    b.set_xlabel("-log10 p (Wald, bootstrap covariance)")
    b.set_title(f"(b) Evidence of change (Simes global p = {test.omnibus['p_value']:.3g})", loc="left", fontsize=10)
    if len(g) >= 2:
        x0, x1 = t[f"lambda_{g[0]}"].astype(float), t[f"lambda_{g[1]}"].astype(float)
        sig = (t["q_bh"] < 0.05).to_numpy()
        c.scatter(x0[~sig], x1[~sig], s=30, color=GREY)
        c.scatter(x0[sig], x1[sig], s=36, color=PALETTE[1])
        lim = np.nanmax(np.abs(np.r_[x0, x1])) * 1.1 if len(t) else 1
        c.plot([-lim, lim], [-lim, lim], color=TEXT_SECONDARY, ls="--", lw=1)
        c.set_xlabel(f"lambda in {g[0]}")
        c.set_ylabel(f"lambda in {g[1]}")
        for u, v, a0, a1, s_ in zip(t["u"], t["v"], x0, x1, sig):
            if s_:
                c.annotate(f"{u}-{v}", (a0, a1), xytext=(3, 3), textcoords="offset points", fontsize=7)
    c.set_title("(c) Before vs after (on the line = unchanged)", loc="left", fontsize=10)
    ms = test.marginal_shift or {}
    tv = ms.get("per_variable")
    if tv is not None and len(tv):
        tv = pd.Series(tv).sort_values()
        d.barh(range(len(tv)), tv.to_numpy(), color=PALETTE[2], height=0.7)
        d.set_yticks(range(len(tv)), tv.index, fontsize=7 if len(tv) <= 30 else 5)
        d.set_xlabel("total variation distance between periods")
        d.set_title("(d) Marginal shifts (absorbed by the nuisance terms)", loc="left", fontsize=10)
    else:
        d.text(0.5, 0.5, f"largest marginal shift: {ms.get('max_tv', np.nan):.3f} ({ms.get('variable', '-')})",
               ha="center", va="center", transform=d.transAxes)
        d.set_axis_off()
    return _finish(fig, title)

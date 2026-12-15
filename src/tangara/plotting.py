"""Optional matplotlib helpers (``pip install 'tangara[plot]'``)."""

from __future__ import annotations

import numpy as np

from .palettes import ACTIVE, diverging_cmap, sequential_cmap


def _plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Plotting needs matplotlib: pip install 'tangara[plot]'") from exc
    return plt


#: categorical palette: the active bird palette of :mod:`tangara.palettes` (validated for colour-vision
#: deficiency; fixed order, never cycled). The same list object, so ``tg.use_birds()`` recolours every plot.
PALETTE = ACTIVE
TEXT_SECONDARY = "#666666"


def _style(ax):
    ax.set_prop_cycle(color=PALETTE)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def _ax(ax, figsize=(7, 4.5)):
    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return _style(ax)


_LABEL = {"log_likelihood": "Held-out log-likelihood", "mean_log_likelihood": "Held-out log-lik. / obs",
          "nll": "Held-out log-loss", "rmse": "Held-out RMSE", "brier": "Held-out Brier",
          "accuracy": "Held-out accuracy", "auc": "Held-out AUC"}


def plot_cv_results(cv_results, best_params=None, ax=None, metric="log_likelihood"):
    """Mean CV score (+-1 sd) against c0, one line per k_max."""
    ax = _ax(ax)
    mcol, scol = f"val_{metric}_mean", f"val_{metric}_std"
    for k_max, g in cv_results.groupby("k_max"):
        g = g.sort_values("c0")
        x, m, s = g["c0"].to_numpy(float), g[mcol].to_numpy(float), g[scol].to_numpy(float)
        (line,) = ax.plot(x, m, marker="o", markersize=3.5, label=f"k_max = {k_max}")
        ax.fill_between(x, m - s, m + s, alpha=0.12, color=line.get_color(), linewidth=0)
    if best_params is not None:
        ax.axvline(best_params["c0"], linestyle="--", color=TEXT_SECONDARY, linewidth=1)
    c0 = cv_results["c0"].to_numpy(float)
    if c0.min() > 0 and c0.max() / c0.min() > 50:
        ax.set_xscale("log")
    ax.set_xlabel("c0")
    ax.set_ylabel(_LABEL.get(metric, metric) + " (mean over folds)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def plot_tuning(search):
    """Four-panel tuning figure for a fitted :class:`~tangara.MRFSearchCV`.

    (a) CV score vs c0 per k_max; (b) mean selected k vs c0; (c) complexity
    curve (CV score vs k, +-1 sd) with the elbow; (d) on the full data, the
    training log-likelihood and the penalised score vs k for the chosen c0.
    """
    plt = _plt()
    metric = search.scoring_
    res = search.cv_results_
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax in axes.ravel():
        _style(ax)
    a, b, c, d = axes.ravel()

    plot_cv_results(res, search.best_params_, ax=a, metric=metric)
    a.set_title("(a) CV score vs penalty c0", loc="left", fontsize=10)

    for k_max, g in res.groupby("k_max"):
        g = g.sort_values("c0")
        b.step(g["c0"], g["mean_k"], where="post", label=f"k_max = {k_max}")
    b.axvline(search.best_params_["c0"], linestyle="--", color=TEXT_SECONDARY, linewidth=1)
    if a.get_xscale() == "log":
        b.set_xscale("log")
    b.set_xlabel("c0")
    b.set_ylabel("Mean selected k over folds")
    b.set_title("(b) Model size chosen by c0", loc="left", fontsize=10)
    b.legend(frameon=False, fontsize=8)

    cc = search.complexity_curve_
    mcol, scol = f"val_{metric}_mean", f"val_{metric}_std"
    if len(cc):
        c.errorbar(cc["k"], cc[mcol], yerr=cc[scol], marker="o", capsize=3)
        ek = search.elbow_.get("k")
        if ek is not None:
            c.axvline(ek, color="tab:red", linestyle=":", linewidth=1.5, label=f"elbow k = {ek}")
        bk = search.best_estimator_.k_ if hasattr(search, "best_estimator_") else None
        if bk is not None:
            c.axvline(bk, color=TEXT_SECONDARY, linestyle="--", linewidth=1, label=f"selected k = {bk}")
        c.legend(frameon=False, fontsize=8)
    c.set_xlabel("Neighbourhood size k (best set of each size, per fold)")
    c.set_ylabel(_LABEL.get(metric, metric))
    c.set_title("(c) Complexity curve and elbow", loc="left", fontsize=10)

    if hasattr(search, "best_estimator_"):
        est = search.best_estimator_
        path = est.path_.groupby("k", as_index=False).agg(objective=("objective", "max"),
                                                          pen_base=("pen_base", "min"))
        c0 = search.best_params_["c0"]
        d.plot(path["k"], path["objective"], marker="o", label="training log-likelihood")
        d.plot(path["k"], path["objective"] - c0 * path["pen_base"], marker="s",
               label=f"penalised score (c0 = {c0:g})")
        d.axvline(est.k_, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
        d.legend(frameon=False, fontsize=8)
    d.set_xlabel("Neighbourhood size k")
    d.set_ylabel("Full-data objective")
    d.set_title("(d) Fit vs penalty on the full data", loc="left", fontsize=10)
    from matplotlib.ticker import MaxNLocator

    for ax in (c, d):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in axes.ravel():
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Hyper-parameter tuning — scoring: {metric}, best {search.best_params_}", fontsize=11)
    fig.tight_layout()
    return fig


def plot_splits(cv, n_samples: int, y=None, ax=None, title=None):
    """Train (blue) / validation (orange) / unused (white) pattern of a splitter."""
    from matplotlib.colors import ListedColormap

    from .splitters import split_table

    tab = split_table(cv, n_samples, y)
    ax = _ax(ax, figsize=(7, 0.35 * max(len(tab), 1) + 1))
    ax.imshow(tab, aspect="auto", interpolation="nearest",
              cmap=ListedColormap(["#ffffff", PALETTE[0], PALETTE[1]]), vmin=0, vmax=2)
    ax.set_yticks(range(len(tab)))
    ax.set_yticklabels([f"fold {i + 1}" for i in range(len(tab))], fontsize=7)
    ax.set_xlabel("observation (time order)")
    ax.set_title(title or type(cv).__name__, fontsize=9, loc="left")
    return ax


def plot_sgd_history(model, axes=None):
    """Loss per epoch (top) and learning rate per epoch (bottom), sharing the epoch axis."""
    plt = _plt()
    if axes is None:
        _, axes = plt.subplots(2, 1, figsize=(7, 5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    top, bottom = _style(axes[0]), _style(axes[1])
    ep = np.arange(1, len(model.lr_curve_) + 1)
    top.plot(ep, model.loss_curve_[: len(ep)], linewidth=2, label="training objective")
    if model.val_loss_curve_:
        top.plot(ep[: len(model.val_loss_curve_)], model.val_loss_curve_, linewidth=2, label="validation log-loss")
        top.axvline(model.best_epoch_ + 1, linestyle="--", color=TEXT_SECONDARY, linewidth=1, label="best epoch")
    top.set_ylabel("loss")
    top.legend(frameon=False, fontsize=8)
    bottom.plot(ep, model.lr_curve_, color=TEXT_SECONDARY, linewidth=1.5)
    bottom.set_ylabel("learning rate")
    bottom.set_xlabel("epoch")
    return axes


def plot_path(path_summary, ax=None):
    """Selected neighbourhood size against c0 (from ``selector.path_summary()``)."""
    ax = _ax(ax)
    ax.step(path_summary["c0"], path_summary["k"], where="post")
    ax.set_xlabel("c0")
    ax.set_ylabel("Selected k")
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def plot_acf(x, max_lag: int = 40, ax=None, label=None):
    """Bar plot of the ACF with the white-noise band."""
    from .diagnostics.autocorrelation import acf, acf_confidence_bound

    ax = _ax(ax)
    r = acf(x, max_lag)
    lags = np.arange(len(r))
    ax.vlines(lags, 0, r, linewidth=2, label=label)
    band = acf_confidence_bound(len(np.asarray(x)))
    ax.axhspan(-band, band, alpha=0.15, color="0.5", linewidth=0)
    ax.axhline(0, color="0.2", linewidth=0.8)
    ax.set_xlabel("Lag")
    ax.set_ylabel("ACF")
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def plot_selection_frequency(stability_result, top: int = 20, ax=None):
    """Horizontal bars of per-variable selection frequency."""
    ax = _ax(ax, figsize=(6, 0.3 * min(top, len(stability_result.selection_frequency)) + 1.2))
    s = stability_result.selection_frequency.head(top)[::-1]
    ax.barh(s.index, s.to_numpy())
    ax.set_xlim(0, 1)
    ax.set_xlabel("Selection frequency")
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def plot_rolling(rolling_stats, rolling_adf=None):
    """Rolling mean with band and, optionally, rolling ADF statistic."""
    plt = _plt()
    n = 2 if rolling_adf is not None and len(rolling_adf) else 1
    fig, axes = plt.subplots(n, 1, figsize=(10, 3.2 * n), sharex=True, squeeze=False)
    a = axes[0, 0]
    a.plot(rolling_stats["t"], rolling_stats["value"], color="0.7", linewidth=0.8, label="series")
    a.plot(rolling_stats["t"], rolling_stats["rolling_mean"], linewidth=2, label="rolling mean")
    a.fill_between(rolling_stats["t"], rolling_stats["ci_low"], rolling_stats["ci_high"], alpha=0.2, linewidth=0)
    a.legend(frameon=False)
    if n == 2:
        b = axes[1, 0]
        b.plot(rolling_adf["t"], rolling_adf["adf_stat"], label="ADF stat")
        b.plot(rolling_adf["t"], rolling_adf["adf_crit_5pct"], linestyle="--", label="5% critical")
        b.legend(frameon=False)
        b.set_xlabel("t")
    for ax in axes[:, 0]:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- graphs
def graph_layout(adjacency, layout: str = "spring", random_state: int = 0):
    """Node positions.

    ``"spring"`` uses the Kamada–Kawai energy layout of networkx (Kamada &
    Kawai, 1989) when networkx is installed (``pip install 'tangara[plot]'``),
    falling back to ``"circular"`` otherwise; ``"circular"`` places the nodes
    on a circle in column order.
    """
    A = np.asarray(adjacency.to_numpy() if hasattr(adjacency, "to_numpy") else adjacency, dtype=float)
    p = A.shape[0]
    ang = np.pi / 2 - 2 * np.pi * np.arange(p) / max(p, 1)
    circ = np.column_stack([np.cos(ang), np.sin(ang)])
    if layout == "circular" or p < 3:
        return circ
    if layout != "spring":
        raise ValueError("layout must be 'spring' or 'circular'.")
    try:
        import networkx as nx
    except ImportError:
        return circ
    G = nx.from_numpy_array((A > 0).astype(float))
    pos0 = {i: circ[i] for i in range(p)}
    # Kamada-Kawai with graph distances; pairs in different components get distance (diameter + 1), so that
    # components and isolated nodes stay close by instead of being pushed to the border.
    sp = dict(nx.all_pairs_shortest_path_length(G))
    finite = [d for row in sp.values() for d in row.values()]
    far = (max(finite) if finite else 1) + 1
    dist = {i: {j: sp[i].get(j, far) for j in range(p)} for i in range(p)}
    pos = nx.kamada_kawai_layout(G, dist=dist, pos=pos0)
    P = np.array([pos[i] for i in range(p)])
    P -= P.mean(0)
    return P / max(np.abs(P).max(), 1e-9)


def _tint(hex_color: str, amount: float = 0.55) -> str:
    """Blend a colour with white (amount = share of white) so that black labels stay readable."""
    h = hex_color.lstrip("#")
    rgb = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    return "#" + "".join(f"{int(round(c + (255 - c) * amount)):02x}" for c in rgb)


def plot_graph(adjacency, weights=None, ax=None, layout: str = "spring", title=None, node_color=None,
               true_adjacency=None, edge_labels: bool = False, random_state: int = 0, node_groups=None):
    """Draw an undirected graph from its adjacency matrix.

    Edge width is proportional to ``weights`` (e.g. edge strength or bootstrap
    frequency). With ``true_adjacency`` the edges are coloured: correct (blue),
    false positive (orange, dashed); missed true edges are drawn dotted grey.
    ``node_groups`` (one label per node, e.g. a region) fills the nodes with
    light tints of the categorical palette and adds a legend.
    """
    plt = _plt()
    names = list(adjacency.index) if hasattr(adjacency, "index") else [str(i) for i in range(len(adjacency))]
    A = np.asarray(adjacency.to_numpy() if hasattr(adjacency, "to_numpy") else adjacency)
    W = None if weights is None else np.asarray(weights.to_numpy() if hasattr(weights, "to_numpy") else weights, float)
    T = None if true_adjacency is None else np.asarray(
        true_adjacency.to_numpy() if hasattr(true_adjacency, "to_numpy") else true_adjacency)
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 5.5))
    pos = graph_layout(T if T is not None and layout == "spring" else A, layout, random_state)
    p = len(names)
    wmax = np.max(W[A > 0]) if W is not None and (A > 0).any() else 1.0
    for i in range(p):
        for j in range(i + 1, p):
            x, y = pos[[i, j], 0], pos[[i, j], 1]
            if A[i, j]:
                lw = 1.0 + 4.0 * (W[i, j] / wmax if W is not None and wmax > 0 else 0.5)
                if T is not None and not T[i, j]:
                    ax.plot(x, y, color=PALETTE[1], lw=lw, ls="--", zorder=1)
                else:
                    ax.plot(x, y, color=PALETTE[0], lw=lw, zorder=1)
                if edge_labels and W is not None:
                    ax.text(x.mean(), y.mean(), f"{W[i, j]:.2f}", fontsize=7, color=TEXT_SECONDARY,
                            ha="center", va="center", bbox=dict(fc="white", ec="none", pad=0.5))
            elif T is not None and T[i, j]:
                ax.plot(x, y, color="#9c9c9c", lw=1.2, ls=":", zorder=0)
    size = 900 if p <= 8 else (650 if p <= 14 else 420)
    group_handles = []
    if node_groups is not None:
        from matplotlib.lines import Line2D

        lab = [str(g) for g in (node_groups.loc[names] if hasattr(node_groups, "loc") else node_groups)]
        cats = list(dict.fromkeys(lab))
        if all(isinstance(c, str) and c[:1] == "C" and c[1:].isdigit() for c in cats):
            cats = sorted(cats, key=lambda c: int(c[1:]))  # community labels C1, C2, ... in order
        cmap = {c: _tint(PALETTE[k % len(PALETTE)]) for k, c in enumerate(cats)}
        node_color = [cmap[g] for g in lab]
        group_handles = [Line2D([], [], marker="o", ls="", markersize=8, markerfacecolor=cmap[c],
                                markeredgecolor="#191919", label=c) for c in cats]
    ax.scatter(pos[:, 0], pos[:, 1], s=size, c="#ffffff" if node_color is None else node_color,
               edgecolors="#191919", linewidths=1.2, zorder=2)
    for i, nme in enumerate(names):
        fs = 8 if len(str(nme)) <= 4 else (6.5 if len(str(nme)) <= 6 else 5.5)
        ax.text(pos[i, 0], pos[i, 1], nme, ha="center", va="center", fontsize=fs, color="#191919", zorder=3)
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10, loc="left")
    if T is not None:
        from matplotlib.lines import Line2D

        handles = [Line2D([], [], color=PALETTE[0], lw=2.5, label="estimated, true"),
                   Line2D([], [], color=PALETTE[1], lw=2.5, ls="--", label="estimated, false"),
                   Line2D([], [], color="#9c9c9c", lw=1.2, ls=":", label="true, missed")]
        ax.legend(handles=handles, frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, -0.08),
                  ncol=3)
    elif group_handles:
        ax.legend(handles=group_handles, frameon=False, fontsize=7, loc="lower center",
                  bbox_to_anchor=(0.5, -0.1), ncol=min(len(group_handles), 5))
    return ax


def plot_adjacency(adjacency, ax=None, title=None, values=None, cmap=None):
    """Heatmap of the adjacency matrix (or of ``values``, e.g. bootstrap edge frequencies)."""
    plt = _plt()
    names = list(adjacency.index)
    M = np.asarray((values if values is not None else adjacency).to_numpy(), dtype=float)
    if ax is None:
        _, ax = plt.subplots(figsize=(0.42 * len(names) + 1.8, 0.42 * len(names) + 1.2))
    cmap = sequential_cmap() if cmap is None else cmap
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=max(1.0, float(np.nanmax(M)) if values is not None else 1.0))
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=7)
    for i in range(len(names)):
        for j in range(len(names)):
            if values is not None and i != j:
                ax.text(j, i, f"{M[i, j]:.2f}".lstrip("0") if M[i, j] < 1 else "1", ha="center", va="center",
                        fontsize=5.5, color="white" if M[i, j] > 0.6 else "#191919")
    if values is not None:
        ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    if title:
        ax.set_title(title, fontsize=10, loc="left")
    return ax


def plot_graph_bootstrap(result, true_adjacency=None):
    """Four-panel figure for a :class:`~tangara.inference.GraphBootstrapResult`."""
    plt = _plt()
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.5))
    a, b, c, d = axes.ravel()
    for ax in (a, b):
        _style(ax)
    j = result.jaccard_reference
    bins = np.linspace(0, 1, 21)
    a.hist(j, bins=bins, color=PALETTE[0], edgecolor="white", label="vs full-data graph")
    if result.jaccard_truth is not None:
        a.hist(result.jaccard_truth, bins=bins, histtype="step", color=PALETTE[1], lw=2, label="vs true graph")
    a.axvline(j.mean(), color=TEXT_SECONDARY, ls="--", lw=1)
    a.set_xlabel("Jaccard index")
    a.set_ylabel("replicates")
    a.legend(frameon=False, fontsize=8)
    a.set_title(f"(a) Concordance — {result.scheme} bootstrap", loc="left", fontsize=10)
    rm = result.running_mean()
    k = np.arange(1, len(rm) + 1)
    se = np.array([j[:i].std(ddof=1) / np.sqrt(i) if i > 1 else np.nan for i in k])
    b.plot(k, rm, color=PALETTE[0], lw=2)
    b.fill_between(k, np.clip(rm - 1.96 * se, 0, 1), np.clip(rm + 1.96 * se, 0, 1), color=PALETTE[0], alpha=0.15,
                   lw=0)
    b.set_xlabel("number of bootstrap replicates")
    b.set_ylabel("running mean Jaccard (±1.96 MC s.e.)")
    b.set_title("(b) Monte-Carlo convergence", loc="left", fontsize=10)
    plot_adjacency(result.reference, ax=c, values=result.edge_frequency, title="(c) Edge selection frequency")
    plot_graph(result.stable_graph(0.6), weights=result.edge_frequency, ax=d, true_adjacency=true_adjacency,
               title="(d) Stable graph: edges in ≥ 60% of replicates (width = support)")
    fig.tight_layout()
    return fig


def plot_convergence(conv, ax=None, label=None):
    """Mean Jaccard (±1 sd) against sub-sample size, from :func:`~tangara.inference.graph_convergence`."""
    ax = _ax(ax)
    g = conv.groupby("m")
    for col, name, color in [("jaccard_full", "vs full-data graph", PALETTE[0]),
                             ("jaccard_truth", "vs true graph", PALETTE[1])]:
        if col in conv:
            m, s = g[col].mean(), g[col].std()
            ax.plot(m.index, m.to_numpy(), marker="o", color=color, lw=2,
                    label=name if label is None else f"{label} — {name}")
            ax.fill_between(m.index, (m - s).to_numpy(), (m + s).clip(upper=1).to_numpy(), color=color, alpha=0.12,
                            lw=0)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("sub-sample size m")
    ax.set_ylabel("Jaccard index")
    ax.legend(frameon=False, fontsize=8)
    return ax


def plot_graph_tuning(tuning):
    """Held-out pseudo-log-likelihood (or RMSE) and number of edges against the penalty."""
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    a, b = _style(ax[0]), _style(ax[1])
    t = tuning.sort_values("value")
    col = tuning.attrs.get("scoring", "pseudo_loglik_mean")
    se = col.replace("_mean", "_se")
    a.errorbar(t["value"], t[col], yerr=t[se], marker="o", color=PALETTE[0], capsize=3, lw=2)
    b.plot(t["value"], t["n_edges_mean"], marker="o", color=PALETTE[0], lw=2)
    sel = t[t["selected"]]["value"].iloc[0]
    for x in (a, b):
        x.axvline(sel, color=TEXT_SECONDARY, ls="--", lw=1)
        if t["value"].min() > 0 and t["value"].max() / t["value"].min() > 20:
            x.set_xscale("log")
        x.set_xlabel(tuning.attrs.get("parameter", "parameter"))
    a.set_ylabel("held-out pseudo-log-likelihood / obs" if "loglik" in col else "held-out mean node RMSE")
    b.set_ylabel("mean number of edges (training folds)")
    a.set_title(f"(a) CV criterion — selected {sel}", loc="left", fontsize=10)
    b.set_title("(b) Graph size", loc="left", fontsize=10)
    fig.tight_layout()
    return fig


def plot_temporal_analysis(analysis, max_lag: int = 30, columns=None):
    """Small-multiple ACFs (Bartlett band) + joint-chain psi decay."""
    from .diagnostics.autocorrelation import acf, acf_confidence_bound

    plt = _plt()
    df = analysis.X if columns is None else analysis.X[list(columns)]
    cols = list(df.columns)[:12]
    ncol = 4
    nrow = int(np.ceil((len(cols) + 1) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.4 * nrow), squeeze=False)
    for ax, c in zip(axes.ravel(), cols):
        _style(ax)
        r = acf(df[c].to_numpy(), max_lag)
        band = acf_confidence_bound(len(df))
        ax.vlines(np.arange(1, len(r)), 0, r[1:], color=PALETTE[0], lw=2)
        ax.axhspan(-band, band, color="#9c9c9c", alpha=0.25, lw=0)
        ax.axhline(0, color="#191919", lw=0.6)
        ax.set_ylim(-0.3, 1.0)
        ax.set_title(str(c), fontsize=9, loc="left")
    last = axes.ravel()[len(cols)]
    _style(last)
    mk = analysis.markov
    if "psi_markov" in mk:
        pm = mk["psi_markov"]
        last.semilogy(pm["lag"], pm["psi_markov"].clip(lower=1e-6), color=PALETTE[1], lw=2)
        last.set_title(f"joint chain psi(l), rho = {mk['rho']:.2f}", fontsize=9, loc="left")
        last.set_xlabel("lag l")
    else:
        last.text(0.5, 0.5, "joint chain too large", ha="center", va="center", transform=last.transAxes)
    for ax in axes.ravel()[len(cols) + 1:]:
        ax.axis("off")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- v0.4: graph change
def _diverging_cmap():
    return diverging_cmap()


def _seq_cmap():
    return sequential_cmap()


def _short_label(v):
    s = str(v)
    return s[:10] if len(s) > 10 else s


def _window_ticks(ax, labels, axis="x", n=8):
    m = len(labels)
    step = max(1, int(np.ceil(m / n)))
    pos = np.arange(0, m, step)
    lab = [_short_label(labels[i]) for i in pos]
    if axis in ("x", "both"):
        ax.set_xticks(pos)
        ax.set_xticklabels(lab, rotation=45, ha="right", fontsize=7)
    if axis in ("y", "both"):
        ax.set_yticks(pos)
        ax.set_yticklabels(lab, fontsize=7)


def _edge_presence(sample, top=14, order=None):
    m, p = sample.adjacencies.shape[:2]
    iu = np.triu_indices(p, 1)
    F = sample.adjacencies[:, iu[0], iu[1]]
    names = np.asarray(sample.names)
    labels = np.array([f"{names[a]} - {names[b]}" for a, b in zip(*iu)])
    if order is None:
        freq = F.mean(0)
        var = freq * (1 - freq)
        order = np.argsort(-(var + 1e-3 * freq))
    keep = [k for k in order if F[:, k].any()][:top]
    return F[:, keep].T, labels[keep]


def plot_graph_sample(sample, top: int = 14):
    """Three panels: Jaccard similarity between window graphs, edge presence over windows, edges per window."""
    plt = _plt()
    fig = plt.figure(figsize=(12, 9.2))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.35)
    ax0, ax1, ax2, ax3 = (fig.add_subplot(gs[i // 2, i % 2]) for i in range(4))
    J = sample.jaccard_matrix()
    im = ax0.imshow(J, cmap=_seq_cmap(), vmin=0, vmax=1)
    labs = sample.windows["label"].tolist()
    _window_ticks(ax0, labs, "both")
    ax0.set_title("(a) Jaccard similarity between window graphs", fontsize=10, loc="left")
    fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
    P, names = _edge_presence(sample, top)
    ax1.imshow(P, aspect="auto", cmap=_seq_cmap(), vmin=0, vmax=1, interpolation="nearest")
    ax1.set_yticks(range(len(names)))
    ax1.set_yticklabels(names, fontsize=7)
    _window_ticks(ax1, labs, "x")
    ax1.set_title("(b) Edge present (dark) in each window", fontsize=10, loc="left")
    _style(ax2)
    ne = sample.windows["n_edges"].to_numpy()
    ax2.plot(np.arange(len(ne)), ne, marker="o", ms=3.5, color=PALETTE[0], lw=2)
    _window_ticks(ax2, labs, "x")
    ax2.set_title("(c) Edges per window graph", fontsize=10, loc="left")
    ax2.set_ylabel("number of edges")
    from matplotlib.ticker import MaxNLocator

    ax2.yaxis.set_major_locator(MaxNLocator(integer=True))
    _style(ax3)
    freq = P.mean(axis=1)
    order = np.argsort(freq)
    ax3.barh(np.arange(len(freq)), freq[order], color=[PALETTE[0] if f >= 0.5 else "#bcbcbc" for f in freq[order]],
             height=0.7)
    ax3.set_yticks(np.arange(len(freq)), [names[k] for k in order], fontsize=7)
    ax3.axvline(0.5, color=TEXT_SECONDARY, ls=":", lw=1)
    ax3.set_xlim(0, 1)
    ax3.set_xlabel("share of windows in which the edge is present")
    ax3.set_title("(d) Edge stability across windows", fontsize=10, loc="left")
    return fig


def plot_graph_change_test(test, top: int = 12):
    """Null distributions of W and D_J, mean-graph difference matrix and top changed edges."""
    plt = _plt()
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))
    axes = axes.ravel()
    for k_, (ax, null, obs, p, name) in enumerate(((axes[0], test.null_w, test.statistic_w, test.p_value_w, "W"),
                                                   (axes[1], test.null_jaccard, test.statistic_jaccard,
                                                    test.p_value_jaccard, "D_J"))):
        _style(ax)
        ax.hist(null[np.isfinite(null)], bins=30, color="#bcbcbc", edgecolor="white", linewidth=0.5,
                label="permutation null")
        ax.axvline(obs, color=PALETTE[1], lw=2.2, label=f"observed (p = {p:.3g})")
        ax.set_title(f"({'ab'[k_]}) Null distribution of {name}", fontsize=10, loc="left")
        ax.set_xlabel(name)
        ax.set_ylabel("count")
        ax.legend(frameon=False, fontsize=8)
    labs = list(test.group_sizes)
    if len(labs) == 2:
        D = test.mean_graphs[labs[1]].to_numpy() - test.mean_graphs[labs[0]].to_numpy()
        im = axes[2].imshow(D, cmap=_diverging_cmap(), vmin=-1, vmax=1)
        axes[2].set_title(f"(c) Mean graph {labs[1]} minus {labs[0]}", fontsize=10, loc="left")
        p = len(test.names)
        axes[2].set_xticks(range(p))
        axes[2].set_yticks(range(p))
        axes[2].set_xticklabels(test.names, rotation=90, fontsize=7)
        axes[2].set_yticklabels(test.names, fontsize=7)
        fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.03, label="difference in edge frequency")
    else:
        axes[2].axis("off")
    ax = _style(axes[3])
    t = test.edge_changes.head(top).iloc[::-1]
    y = np.arange(len(t))
    h = 0.8 / len(labs)
    for g, lab in enumerate(labs):
        ax.barh(y + (g - (len(labs) - 1) / 2) * h, t[f"freq_{lab}"], height=h * 0.92, color=PALETTE[g % len(PALETTE)],
                label=lab)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{a} - {b}" for a, b in zip(t["u"], t["v"])], fontsize=7)
    ax.set_xlim(0, 1)
    ax.set_xlabel("edge frequency in the group")
    ax.set_title("(d) Edges that changed most", fontsize=10, loc="left")
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig


def plot_graph_change_scan(scan, top: int = 14):
    """Scan profile T(k) with the 95% max-null line, window Jaccard matrix and edge presence over time."""
    plt = _plt()
    fig = plt.figure(figsize=(12, 9.2))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.35)
    ax0, ax1, ax2, ax3 = (fig.add_subplot(gs[i // 2, i % 2]) for i in range(4))
    _style(ax0)
    prof = scan.profile
    labs = prof["label"].tolist()
    x = np.arange(len(prof))
    ax0.plot(x, prof["T"], color=PALETTE[0], lw=2, marker="o", ms=3, label="T(k)")
    ax0.axhline(scan.threshold95, color=TEXT_SECONDARY, ls="--", lw=1, label="95% quantile of max (null)")
    ax0.axvline(scan.change_index, color=PALETTE[1], lw=1.6, label=f"change: {_short_label(scan.change_label)}")
    ax0.set_title(f"(a) Change-point scan (p = {scan.p_value:.3g})", fontsize=10, loc="left")
    ax0.set_ylabel("standardised W")
    ax0.set_xlabel("split before window (label of the window's first row)")
    _window_ticks(ax0, labs, "x")
    ax0.legend(frameon=False, fontsize=8, loc="lower left")
    J = scan.sample.jaccard_matrix()
    im = ax1.imshow(J, cmap=_seq_cmap(), vmin=0, vmax=1)
    for f in (ax1.axvline, ax1.axhline):
        f(scan.change_index - 0.5, color=PALETTE[1], lw=1.4)
    _window_ticks(ax1, labs, "both")
    ax1.set_title("(b) Jaccard between window graphs", fontsize=10, loc="left")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
    t = scan.test.edge_changes if scan.test is not None else None
    order = None
    if t is not None:
        p = len(scan.sample.names)
        iu = np.triu_indices(p, 1)
        key = {f"{scan.sample.names[a]}|{scan.sample.names[b]}": k for k, (a, b) in enumerate(zip(*iu))}
        order = [key[f"{u}|{v}"] for u, v in zip(t["u"], t["v"])]
    P, names = _edge_presence(scan.sample, top, order)
    ax2.imshow(P, aspect="auto", cmap=_seq_cmap(), vmin=0, vmax=1, interpolation="nearest")
    ax2.axvline(scan.change_index - 0.5, color=PALETTE[1], lw=1.6)
    ax2.set_yticks(range(len(names)))
    ax2.set_yticklabels(names, fontsize=7)
    _window_ticks(ax2, labs, "x")
    ax2.set_title("(c) Edges that differ most: presence per window", fontsize=10, loc="left")
    _style(ax3)
    nm = np.asarray(scan.null_max, float) if scan.null_max is not None else np.array([])
    if nm.size:
        ax3.hist(nm, bins=min(30, max(8, nm.size // 10)), color="#bcbcbc", edgecolor="white", label="null max T")
        ax3.axvline(scan.statistic, color=PALETTE[1], lw=2, label=f"observed max T (p = {scan.p_value:.3g})")
        ax3.axvline(scan.threshold95, color=TEXT_SECONDARY, ls="--", lw=1, label="95% quantile")
        ax3.legend(frameon=False, fontsize=8)
    ax3.set_xlabel("maximum of the scan statistic")
    ax3.set_ylabel("permutations")
    ax3.set_title(f"(d) Null distribution ({scan.permutation} permutations)", fontsize=10, loc="left")
    return fig


# --------------------------------------------------------------------------- v0.4: graphs between units
def plot_unit_graph(ug, coords=None, color_by=None, ax=None, title=None, max_edges: int = 20000):
    """Units as points (map coordinates or first two principal components), graph edges as thin grey lines."""
    from matplotlib.collections import LineCollection
    from scipy import sparse

    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 6.2))
    if coords is not None:
        C = np.asarray(coords, float)
        if C.shape[1] == 2 and np.all(np.abs(C[:, 0]) <= 90):  # (lat, lon) -> (lon, lat) for plotting
            C = C[:, ::-1]
        xlab, ylab = "longitude", "latitude"
    else:
        Z = ug.Z - ug.Z.mean(0)
        U, S, Vt = np.linalg.svd(Z, full_matrices=False)
        C = U[:, :2] * S[:2]
        ev = S ** 2 / (S ** 2).sum()
        xlab, ylab = f"PC1 ({ev[0]:.0%} of variance)", f"PC2 ({ev[1]:.0%})"
    A = sparse.triu(ug.adjacency, 1).tocoo()
    sel = np.arange(A.nnz)
    if A.nnz > max_edges:
        sel = np.random.default_rng(0).choice(A.nnz, max_edges, replace=False)
    segs = np.stack([C[A.row[sel]], C[A.col[sel]]], axis=1)
    ax.add_collection(LineCollection(segs, colors="#9c9c9c", linewidths=0.4, alpha=0.5, zorder=1))
    if color_by is None:
        ax.scatter(C[:, 0], C[:, 1], s=9, color=PALETTE[0], zorder=2, edgecolors="white", linewidths=0.3)
    else:
        lab = pd_series(color_by)
        cats = [c for c in lab.value_counts().index.tolist() if c != "other"]
        top = cats[:7]
        for g, cat in enumerate(top):
            m = (lab == cat).to_numpy()
            ax.scatter(C[m, 0], C[m, 1], s=11, color=PALETTE[g % len(PALETTE)], label=str(cat), zorder=2,
                       edgecolors="white", linewidths=0.3)
        rest = (~lab.isin(top)).to_numpy()
        if rest.any():
            ax.scatter(C[rest, 0], C[rest, 1], s=8, color="#bcbcbc", label="other", zorder=2, edgecolors="white",
                       linewidths=0.3)
        ax.legend(frameon=False, fontsize=8, markerscale=1.6, loc="best")
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title or f"Graph between units: k = {ug.k} ({ug.rule}), {ug.n_edges} edges", fontsize=10,
                 loc="left")
    ax.autoscale()
    return ax


def pd_series(x):
    import pandas as pd

    return x.astype(str).reset_index(drop=True) if isinstance(x, pd.Series) else pd.Series(np.asarray(x)).astype(str)


def plot_unit_tuning(ug, ax=None):
    """Leave-one-out reconstruction error E(k) (+- 1 SE) per distance, chosen k marked."""
    ax = _ax(ax, (7, 4.3))
    t = ug.tuning
    for g, (mt, d) in enumerate(t.groupby("metric", sort=False)):
        ax.plot(d["k"], d["error"], marker="o", ms=3.5, lw=2, color=PALETTE[g % len(PALETTE)], label=mt)
        ax.fill_between(d["k"], d["error"] - d["se"], d["error"] + d["se"], color=PALETTE[g % len(PALETTE)],
                        alpha=0.15, lw=0)
    ax.axvline(ug.k, color=TEXT_SECONDARY, ls="--", lw=1, label=f"chosen k = {ug.k}")
    ax.set_xscale("log")
    ax.set_xlabel("k (number of neighbours)")
    ax.set_ylabel("leave-one-out reconstruction error E(k)")
    ax.set_title("Choosing k: reconstruct each unit from its neighbours", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8)
    return ax


# --------------------------------------------------------------------------- v0.4: temporal figures
def _ljung_box_curve(x, max_lag):
    from statsmodels.stats.diagnostic import acorr_ljungbox

    x = np.asarray(x, float)
    if np.std(x) == 0:
        return np.arange(1, max_lag + 1), np.zeros(max_lag), np.ones(max_lag)
    lb = acorr_ljungbox(x, lags=list(range(1, max_lag + 1)), return_df=True)
    return np.arange(1, max_lag + 1), lb["lb_stat"].to_numpy(), lb["lb_pvalue"].to_numpy()


def plot_temporal_overview(analysis, max_lag: int = 30):
    """Overview of all variables: ACF heat-map (with Bartlett significance), Ljung-Box, psi decay, block length."""
    from .diagnostics.autocorrelation import acf, acf_confidence_bound

    plt = _plt()
    df = analysis.X
    cols = list(df.columns)
    p = len(cols)
    L = min(max_lag, len(df) // 4)
    R = np.array([acf(df[c].to_numpy(), L)[1:] for c in cols])
    band = acf_confidence_bound(len(df))
    h = max(4.0, 0.26 * p + 1.4)
    fig = plt.figure(figsize=(12.5, 2 * h + 0.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], hspace=0.38, wspace=0.42)
    ax0 = fig.add_subplot(gs[0, 0])
    lim = max(0.2, float(np.nanmax(np.abs(R))))
    im = ax0.imshow(R, aspect="auto", cmap=_diverging_cmap(), vmin=-lim, vmax=lim,
                    interpolation="nearest", extent=(0.5, L + 0.5, p - 0.5, -0.5))
    yy, xx = np.nonzero(np.abs(R) > band)
    ax0.scatter(xx + 1, yy, s=5, color="#191919", marker="o", linewidths=0)
    ax0.set_yticks(range(p))
    ax0.set_yticklabels(cols, fontsize=8)
    ax0.set_xlabel("lag")
    ax0.set_title("(a) Autocorrelation by lag (dot = outside the 95% band)", fontsize=10, loc="left")
    fig.colorbar(im, ax=ax0, fraction=0.035, pad=0.02, label="ACF")
    ax1 = _style(fig.add_subplot(gs[0, 1]))
    t = analysis.tests.set_index("variable").loc[cols]
    lp = -np.log10(np.clip(t["ljung_box_p"].to_numpy(float), 1e-16, 1))
    yv = np.arange(p)
    ax1.barh(yv, lp, color=[PALETTE[1] if v > -np.log10(0.05) else "#bcbcbc" for v in lp], height=0.7)
    ax1.axvline(-np.log10(0.05), color=TEXT_SECONDARY, ls="--", lw=1)
    ax1.set_yticks(yv)
    ax1.set_yticklabels(cols, fontsize=8)
    ax1.invert_yaxis()
    ax1.set_xlabel("-log10 Ljung-Box p (dashed: p = 0.05)")
    ax1.set_title(f"(b) Ljung-Box test, lag {analysis.nlags}", fontsize=10, loc="left")
    ax1.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    ax1.grid(axis="y", visible=False)
    ax2 = _style(fig.add_subplot(gs[1, 0]))
    show = cols[:8]
    for g, c in enumerate(show):
        tab = analysis.psi_tables.get(c)
        if tab is None:
            continue
        ax2.semilogy(tab["lag"], tab["psi_hat"].clip(lower=1e-4), color=PALETTE[g % len(PALETTE)], lw=1.6, label=c)
    mk = analysis.markov
    if analysis.psi_tables:
        nq = np.nanmedian(np.vstack([analysis.psi_tables[c]["null_q"].to_numpy() for c in cols]), axis=0)
        ax2.semilogy(analysis.psi_tables[cols[0]]["lag"], nq, color="#9c9c9c", lw=1, ls=":",
                     label="noise floor")
    ax2.set_xlabel("lag l")
    ax2.set_ylabel("psi(l)")
    ax2.set_ylim(1e-3, 2)
    if "last_significant_lag" in getattr(analysis, "mixing", pd_series([])):
        far = int(np.nanmax(analysis.mixing["last_significant_lag"].to_numpy(float)))
        ax2.set_xlim(0, max(10, 3 * far + 5))
    extra = f"; joint chain rho = {mk['rho']:.2f}" if "rho" in mk else ""
    ax2.set_title("(c) psi-mixing coefficients" + (" (first 8)" if p > 8 else "") + extra, fontsize=10, loc="left")
    ax2.legend(frameon=False, fontsize=7, ncol=2)
    ax3 = _style(fig.add_subplot(gs[1, 1]))
    ax3.barh(yv, t["block_length_sb"].to_numpy(float), color=PALETTE[0], height=0.7)
    ax3.set_yticks(yv)
    ax3.set_yticklabels(cols, fontsize=8)
    ax3.invert_yaxis()
    ax3.set_xlabel("Politis-White block length (stationary bootstrap), rows")
    ax3.set_title("(d) Block length per variable", fontsize=10, loc="left")
    ax3.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    ax3.grid(axis="y", visible=False)
    return fig


def plot_temporal_variable(analysis, variable: str, max_lag: int = 30, n_show: int = 400):
    """Six panels for one variable: series, ACF, PACF, Ljung-Box by lag, psi decay with fit, transition matrix."""
    from statsmodels.tsa.stattools import pacf

    from .diagnostics.autocorrelation import acf, acf_confidence_bound

    plt = _plt()
    x = analysis.X[variable].to_numpy()
    n = len(x)
    L = min(max_lag, n // 4)
    band = acf_confidence_bound(n)
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6))
    ax = _style(axes[0, 0])
    seg = x[:n_show]
    ax.step(np.arange(len(seg)), seg, where="post", color=PALETTE[0], lw=1)
    states = np.unique(x)
    ax.set_yticks(states)
    ax.set_xlabel("time t")
    ax.set_ylabel("state")
    ax.set_title(f"{variable}: first {len(seg)} observations", fontsize=10, loc="left")
    for a_, vals, name in ((axes[0, 1], acf(x, L)[1:], "ACF"),
                           (axes[0, 2], pacf(x.astype(float), nlags=L, method="ywadjusted")[1:]
                            if np.std(x) > 0 else np.zeros(L), "PACF")):
        _style(a_)
        lags = np.arange(1, len(vals) + 1)
        out = np.abs(vals) > band
        a_.vlines(lags, 0, vals, color=np.where(out, PALETTE[0], "#9c9c9c"), lw=2.2)
        a_.scatter(lags[out], vals[out], s=12, color=PALETTE[0], zorder=3)
        a_.axhspan(-band, band, color="#9c9c9c", alpha=0.2, lw=0, label="95% band (Bartlett)")
        a_.axhline(0, color="#191919", lw=0.6)
        a_.set_xlabel("lag")
        a_.set_title(f"{name} ({int(out.sum())} of {len(vals)} lags outside the band)", fontsize=10, loc="left")
        a_.legend(frameon=False, fontsize=8, loc="upper right")
    ax = _style(axes[1, 0])
    from scipy.stats import chi2 as _chi2

    lags, q, pv = _ljung_box_curve(x, L)
    ax.plot(lags, q, color=PALETTE[0], lw=2, marker="o", ms=3, label="Q(m) observed")
    ax.plot(lags, _chi2.ppf(0.95, lags), color=TEXT_SECONDARY, ls="--", lw=1.2, label="95% critical value chi2(m)")
    ax.set_yscale("log")
    ax.set_xlabel("number of lags m")
    ax.set_ylabel("Ljung-Box statistic Q(m)")
    ptxt = "< 1e-4" if pv[-1] < 1e-4 else f"{pv[-1]:.3f}"
    ax.set_title(f"Ljung-Box: Q above the line = dependent (p at m = {L}: {ptxt})", fontsize=10,
                 loc="left")
    ax.legend(frameon=False, fontsize=8)
    ax = _style(axes[1, 1])
    tab = analysis.psi_tables.get(variable)
    fit = analysis.mixing.set_index("variable").loc[variable] if variable in set(analysis.mixing["variable"]) \
        else None
    if tab is not None:
        ax.semilogy(tab["lag"], tab["psi_hat"].clip(lower=1e-4), color=PALETTE[0], lw=2, marker="o", ms=3,
                    label="psi_hat(l)")
        ax.semilogy(tab["lag"], tab["null_q"], color="#9c9c9c", ls=":", lw=1.2, label="noise floor (95%)")
        if fit is not None and np.isfinite(fit.get("rho", np.nan)) and np.isfinite(fit.get("C", np.nan)):
            ll = tab["lag"].to_numpy(float)[: max(int(fit.get("fit_lags", len(tab))), 2)]
            ax.semilogy(ll, fit["C"] * fit["rho"] ** ll, color=PALETTE[1], lw=1.6, ls="--",
                        label=f"fit C rho^l, rho = {fit['rho']:.2f}")
        ax.legend(frameon=False, fontsize=8)
    cond = fit["condition"] if fit is not None else "-"
    ax.set_ylim(1e-3, 2)
    ax.set_xlabel("lag l")
    ax.set_ylabel("psi(l)")
    ax.set_title(f"psi-mixing decay: {cond}", fontsize=10, loc="left")
    ax = axes[1, 2]
    codes = np.searchsorted(states, x)
    K = len(states)
    P = np.zeros((K, K))
    np.add.at(P, (codes[:-1], codes[1:]), 1)
    P = P / np.maximum(P.sum(1, keepdims=True), 1)
    im = ax.imshow(P, cmap=_seq_cmap(), vmin=0, vmax=1)
    for i in range(K):
        for j in range(K):
            ax.text(j, i, f"{P[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if P[i, j] > 0.55 else "#191919")
    ax.set_xticks(range(K))
    ax.set_yticks(range(K))
    ax.set_xticklabels(states)
    ax.set_yticklabels(states)
    ax.set_xlabel("state at t+1")
    ax.set_ylabel("state at t")
    ax.set_title("Transition matrix P(x_{t+1} | x_t)", fontsize=10, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    return fig


def plot_edge_tests(result, ax=None):
    """Effect size (CMI, log scale) of each tested pair; filled = significant after BH, hollow = not."""
    t = result.table.copy()
    if len(t) == 0:
        ax = _ax(ax, (6, 2.5))
        ax.text(0.5, 0.5, "no pairs were tested (empty graph)", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return ax
    t["cmi"] = t[["stat_vu", "stat_uv"]].astype(float).mean(axis=1)
    t = t.sort_values("cmi", ascending=False)
    ax = _ax(ax, (7.5, max(3, 0.28 * len(t) + 1.2)))
    y = np.arange(len(t))
    sig = t["significant"].to_numpy(bool)
    col = np.where(t["is_edge"].to_numpy(bool), PALETTE[0], "#7f7f7f")
    ax.hlines(y, t["cmi"].clip(lower=1e-6).min() / 2, t["cmi"].clip(lower=1e-6), color="#d9d9d9", lw=1)
    ax.scatter(t["cmi"].clip(lower=1e-6)[sig], y[sig], s=40, color=col[sig], zorder=3, label="significant (BH 5%)")
    ax.scatter(t["cmi"].clip(lower=1e-6)[~sig], y[~sig], s=40, facecolors="white", edgecolors=col[~sig], zorder=3,
               label="not significant")
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{u} - {v}" for u, v in zip(t["u"], t["v"])], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("conditional mutual information (nats per observation, log scale)")
    ax.set_title("Edge tests: effect size and significance (grey = pair not in the graph)", fontsize=10,
                 loc="left")
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return ax


def plot_communities(com, ax=None, layout: str = "spring", title=None, show_stability: bool = True):
    """Graph coloured by community; with stability results, also the co-assignment matrix."""
    plt = _plt()
    st = com.stability_ if show_stability else None
    has_C = st is not None and "coassignment" in st and len(com.labels) <= 60
    lab = com.labels
    if com.kind == "units" and len(lab) > 300:
        raise ValueError("for large graphs between units, plot the communities on the units' own coordinates "
                         "(e.g. UnitGraph.plot(coords=..., color=com.labels))")
    if ax is None:
        fig, axes = plt.subplots(1, 2 if has_C else 1, figsize=(12.5 if has_C else 7, 5.6),
                                 gridspec_kw={"width_ratios": [1.15, 1]} if has_C else None)
        ax0 = axes[0] if has_C else axes
    else:
        ax0, fig = ax, ax.figure
        has_C = False
    from scipy import sparse

    W = com.W.toarray() if sparse.issparse(com.W) else np.asarray(com.W)
    import pandas as pd

    A = pd.DataFrame((W > 0).astype(int), index=lab.index, columns=lab.index)
    Wd = pd.DataFrame(W, index=lab.index, columns=lab.index) if com.options.get("weight") else None
    groups = [f"C{c}" for c in lab.to_numpy()]
    plot_graph(A, weights=Wd, ax=ax0, layout=layout, node_groups=groups,
               title=title or f"Communities ({com.method}, Q = {com.modularity:.2f})")
    if has_C:
        C = st["coassignment"]
        order = np.argsort(lab.to_numpy(), kind="stable")
        M = C.to_numpy()[np.ix_(order, order)]
        ax1 = axes[1]
        im = ax1.imshow(M, cmap=_seq_cmap(), vmin=0, vmax=1)
        names = [str(lab.index[i]) for i in order]
        ax1.set_xticks(range(len(names)))
        ax1.set_yticks(range(len(names)))
        fs = 8 if len(names) <= 20 else 6
        ax1.set_xticklabels(names, rotation=90, fontsize=fs)
        ax1.set_yticklabels(names, fontsize=fs)
        cuts = np.flatnonzero(np.diff(lab.to_numpy()[order])) + 0.5
        for c in cuts:
            ax1.axhline(c, color="#191919", lw=0.8)
            ax1.axvline(c, color="#191919", lw=0.8)
        ax1.set_title(f"Co-assignment over {st['n_boot']} replicates (mean ARI {st['mean_ari']:.2f})",
                      fontsize=10, loc="left")
        fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
    fig.tight_layout()
    return fig


def plot_dependence_change(test, top: int = 15):
    """Interaction lambda of each edge in each period (with 95% intervals); significant changes highlighted."""
    plt = _plt()
    if not len(test.table):
        raise ValueError("no edges were tested (empty graph): nothing to plot")
    t = test.table.sort_values("p_value").head(top).iloc[::-1]
    g = test.groups
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(t) + 1.6))
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    y = np.arange(len(t))
    off = np.linspace(-0.18, 0.18, len(g)) if len(g) > 1 else [0.0]
    for k, gv in enumerate(g):
        lam, se = t[f"lambda_{gv}"].to_numpy(), t[f"se_{gv}"].to_numpy()
        ax.errorbar(lam, y + off[k], xerr=1.96 * se, fmt="o", ms=5, color=PALETTE[k % len(PALETTE)], capsize=2,
                    lw=1.4, label=str(gv))
    ax.axvline(0, color="#191919", lw=0.7)
    labels = [f"{u} - {v}" + (" (rms)" if sm == "rms" else "") + ("  *" if q < 0.05 else "")
              for u, v, q, sm in zip(t["u"], t["v"], t["q_bh"], t.get("summary", ["lambda"] * len(t)))]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("interaction lambda (conditional log odds ratio; rms of the log odds ratios for multi-state pairs)")
    ax.set_title("Edge interactions by period/group (* = changed, BH q < 0.05)", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig

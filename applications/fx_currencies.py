"""Application 1 (time series): which currencies move together?

Question
--------
Exchange rates summarise how the market prices each economy. If two
currencies keep moving together *after* accounting for all the others, their
economies are linked (trade, finance, a peg, a shared commodity exposure).
We estimate the conditional-dependence graph of 16 currencies, daily, from
January 1999 (birth of the euro) to December 2026, and ask whether the
graph changed over time (Cerqueira et al. test + Jaccard scan).

Data
----
Daily noon buying rates in New York (US Federal Reserve, H.10 release), as
redistributed by https://github.com/datasets/exchange-rates (``daily.csv``).
All rates are quoted as units of currency per US dollar.

Run
---
    python applications/fx_currencies.py            # full analysis (about 20 minutes)
    python applications/fx_currencies.py --fast     # quick check
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from _common import DATA, Output, fast_mode, plt

import tangara as tg
from tangara.plotting import PALETTE, TEXT_SECONDARY, _style

FAST = fast_mode()
out = Output("fx_currencies")
t0 = time.time()

CURRENCIES = {  # name in the data -> (short code, region)
    "Euro": ("EUR", "Europe"), "United Kingdom": ("GBP", "Europe"), "Switzerland": ("CHF", "Europe"),
    "Sweden": ("SEK", "Europe"), "Norway": ("NOK", "Europe"), "Denmark": ("DKK", "Europe"),
    "Japan": ("JPY", "Asia"), "South Korea": ("KRW", "Asia"), "Singapore": ("SGD", "Asia"),
    "India": ("INR", "Asia"), "Australia": ("AUD", "Oceania"), "New Zealand": ("NZD", "Oceania"),
    "Canada": ("CAD", "Americas"), "Mexico": ("MXN", "Americas"), "Brazil": ("BRL", "Americas"),
    "South Africa": ("ZAR", "Africa"),
}
REGION = pd.Series({v[0]: v[1] for v in CURRENCIES.values()})

# ---------------------------------------------------------------- 1. data
raw = pd.read_csv(DATA / "fx_daily.csv", parse_dates=["Date"])
wide_all = raw.pivot(index="Date", columns="Country", values="Exchange rate")
wide = wide_all.loc["1999-01-04":, list(CURRENCIES)].replace(0, np.nan).dropna()
wide.columns = [CURRENCIES[c][0] for c in wide.columns]
value = 1.0 / wide                                   # US dollars per unit of currency
ret = np.log(value).diff().dropna()                  # daily log-return of each currency against the dollar
# 1. devolatilise: divide by the volatility of the previous 60 days (no look-ahead), so that calm and
#    turbulent years produce the same share of "large" moves and the states describe direction, not regime
vol60 = ret.rolling(60).std().shift(1)
dv = (ret / vol60).dropna()
# 2. remove the dollar: compare each currency with the equal-weighted basket of the 16 currencies.
#    (Excluding the currency itself from the basket only rescales these relative returns by p/(p-1), so it
#    gives exactly the same tertile codes.) A basket estimated from the same variables creates weak
#    dependence between them; section 6a measures this artefact with surrogate data, and section 6b repeats
#    the analysis with an external numeraire (Thai baht and Taiwan dollar, not in the graph).
p_ = dv.shape[1]
rel = dv.sub(dv.mean(axis=1), axis=0)
out.say(f"Data: {ret.shape[0]} trading days x {ret.shape[1]} currencies, "
        f"{ret.index.min():%Y-%m-%d} to {ret.index.max():%Y-%m-%d}; {len(rel)} days after the 60-day volatility "
        f"burn-in")
pca1 = np.linalg.eigvalsh(np.corrcoef(ret.T.to_numpy()))[::-1]
out.say(f"Share of variance of the raw returns in the first principal component (the dollar): "
        f"{pca1[0] / pca1.sum():.1%}")

# ---------------------------------------------------------------- 2. look at the data
fig, axes = plt.subplots(4, 4, figsize=(14, 9), sharex=True)
reg_col = {r: PALETTE[k] for k, r in enumerate(dict.fromkeys(REGION))}
for ax, c in zip(axes.ravel(), value.columns):
    _style(ax)
    idx = 100 * value[c] / value[c].iloc[0]
    ax.plot(idx.index, idx, color=reg_col[REGION[c]], lw=1)
    ax.axhline(100, color=TEXT_SECONDARY, lw=0.6, ls="--")
    ax.set_yscale("log")
    ax.set_title(f"{c} ({REGION[c]})", fontsize=9, loc="left")
fig.suptitle("Value of each currency in US dollars, January 1999 = 100 (log scale)", x=0.01, ha="left")
fig.tight_layout()
out.fig("01_currency_paths", fig)

corr_raw, corr_rel = ret.corr(), rel.corr()
fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
from tangara.plotting import _diverging_cmap  # noqa: E402

order = list(REGION.sort_values(kind="stable").index)
for ax, C, ttl in ((axes[0], corr_raw, "raw returns against the dollar"),
                   (axes[1], corr_rel, "devolatilised returns relative to the other 15")):
    M = C.loc[order, order].to_numpy().copy()
    np.fill_diagonal(M, np.nan)
    im = ax.imshow(M, cmap=_diverging_cmap(), vmin=-1, vmax=1)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=90, fontsize=8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=8)
    ax.set_title(f"Correlation of daily {ttl}", fontsize=10, loc="left")
fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="Pearson correlation")
out.fig("02_correlations", fig)

raw_rel = ret.sub(ret.mean(axis=1), axis=0)
vol = raw_rel.rolling(250).std() * np.sqrt(250)
fig, ax = plt.subplots(figsize=(11, 4))
_style(ax)
ax.plot(vol.index, vol.median(axis=1), color=PALETTE[0], lw=1.8, label="median over currencies")
ax.fill_between(vol.index, vol.quantile(0.1, axis=1), vol.quantile(0.9, axis=1), color=PALETTE[0], alpha=0.15,
                lw=0, label="10%-90% range")
for d, lab in (("2008-09-15", "Lehman"), ("2020-03-16", "Covid-19"), ("2015-01-15", "CHF floor removed")):
    ax.axvline(pd.Timestamp(d), color=TEXT_SECONDARY, lw=0.8, ls="--")
    ax.text(pd.Timestamp(d), ax.get_ylim()[1] * 0.98, " " + lab, fontsize=7.5, va="top", color=TEXT_SECONDARY)
ax.set_ylabel("annualised volatility (1-year window)")
ax.set_title("Volatility of returns relative to the basket (before devolatilising)", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=8, loc="upper left")
out.fig("03_volatility", fig)

# ---------------------------------------------------------------- 3. discrete states
# Three states per currency and day: 0 = weaker than usual, 1 = about as usual, 2 = stronger than usual
# (tertiles of its relative return). Tertiles make the states balanced and robust to outliers.
X = rel.apply(lambda s: pd.qcut(s, 3, labels=False)).astype(int)
cut = rel.quantile([1 / 3, 2 / 3]).T.rename(columns={1 / 3: "lower", 2 / 3: "upper"})
rep = tg.Report("Discretisation", "tertiles of the devolatilised daily return relative to the other currencies "
                                   "(units: recent standard deviations)")
rep.table(cut.reset_index().rename(columns={"index": "currency"}), floatfmt=".3f")
rep.reading("state 0 = the currency fell against the other 15 by more than its lower tertile (in units of its "
            "recent volatility), state 2 = it rose by more than its upper tertile, state 1 = in between.")
out.report("03_discretisation", rep)

# ---------------------------------------------------------------- 4. temporal analysis
ta = tg.analyze_temporal(X, nlags=20)
out.report("04_temporal_analysis", ta)
out.fig("04_temporal_overview", ta.plot())
out.fig("04_temporal_EUR", ta.plot(variable="EUR"))
out.fig("04_temporal_BRL", ta.plot(variable="BRL"))

# ---------------------------------------------------------------- 5. the graph, penalty tuned by temporal CV
grid = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0] if not FAST else [0.25, 0.5, 1.0]
res = tg.fit_graph(X, method="global", tune=True, grid=grid, cv="temporal", rule_select="one_se",
                    max_degree=4)
out.report("05_graph", res)
out.fig("05_graph", res.plot(node_groups=REGION, title="Currency graph, 1999-2026 (global estimator)"))
out.fig("05_tuning", res.plot_tuning())
c_star = res.params["c"]

# regional homophily of the edges (is the graph organised by geography?)
A = res.adjacency
h = tg.homophily_test(A.to_numpy(), REGION.loc[A.index].to_numpy(), n_perm=1999 if not FAST else 199,
                       random_state=0)
rep = tg.Report("Regional structure of the currency graph")
rep.kvs({"edges": h["n_edges"], "share within a region": h["share_same"], "expected at random": h["expected"],
         "ratio": h["ratio"], "assortativity r": h["assortativity"], "p-value": h["p_value"]})
rep.reading("a ratio above 1 with a small p-value says that currencies are linked mostly to currencies of the "
            "same region.")
out.report("05_regions", rep)

# communities of the graph: blocks of currencies that depend mostly on each other. Are they the regions?
com = res.communities(random_state=0)
com.test(n_perm=199 if not FAST else 29, random_state=11)
com.compare(REGION, name="regions")
com.stability(n_boot=100 if not FAST else 10, random_state=12)
out.report("05_communities", com)
out.fig("05_communities", com.plot())

# ---------------------------------------------------------------- 6. how reliable is each edge?
boot = res.bootstrap(n_boot=100 if not FAST else 10, random_state=1)
out.report("06_bootstrap", boot)
out.fig("06_bootstrap", boot.plot())
tests = res.test_edges(n_perm=1999 if not FAST else 199, method="block_conditional", random_state=2, split=True)
out.report("06_edge_tests", tests)
out.fig("06_edge_tests", tests.plot())

# ---------------------------------------------------------------- 6a. null calibration of the pipeline
# Removing a basket can itself create (weak, negative) dependence. To measure it, the same pipeline is applied
# to surrogate data in which each currency's return series is shifted in time by its own random amount: the
# serial structure and the marginal distribution of every currency are kept, the links between currencies
# are destroyed. Real edges weaker than the strongest surrogate edges cannot be told apart from the artefact.
def pipeline(r_):
    v_ = r_.rolling(60).std().shift(1)
    d_ = (r_ / v_).dropna()
    rl_ = d_.sub(d_.mean(axis=1), axis=0)
    return rl_.apply(lambda s_: pd.qcut(s_, 3, labels=False)).astype(int)


rng_s = np.random.default_rng(11)
null_rows = []
for b_ in range(20 if not FAST else 3):
    shifted = pd.DataFrame({c: np.roll(ret[c].to_numpy(), int(rng_s.integers(250, len(ret) - 250)))
                            for c in ret.columns}, index=ret.index)
    g_ = tg.fit_graph(pipeline(shifted), method="global", c=c_star, max_degree=4)
    null_rows.append({"replicate": b_, "edges": len(g_.edges),
                      "max_cmi": float(g_.edges["cmi"].max()) if len(g_.edges) else 0.0})
null_tab = pd.DataFrame(null_rows)
cmi_thr = float(null_tab["max_cmi"].quantile(0.95))
res.edges["above_null"] = res.edges["cmi"] > cmi_thr
rep = tg.Report("Null calibration: the same pipeline on currencies made independent",
                 f"{len(null_tab)} surrogate data sets (each currency shifted in time by a random amount)")
rep.kv("surrogate edges", f"mean {null_tab['edges'].mean():.1f}, max {int(null_tab['edges'].max())}")
rep.kv("95% of max surrogate CMI", f"{cmi_thr:.4f} nats")
rep.kv("real edges above it", f"{int(res.edges['above_null'].sum())} of {len(res.edges)}")
rep.table(res.edges[["u", "v", "cmi", "association", "above_null"]], col_floatfmt={"cmi": ".4f",
                                                                                     "association": "+.3f"})
rep.reading("edges marked 'no' are as weak as the links that the basket construction creates between "
            "independent currencies; only the others are interpreted as economic links.")
out.report("06_null_calibration", rep)

# ---------------------------------------------------------------- 6b. does the graph depend on modelling choices?
def tertiles(df):
    return df.apply(lambda s: pd.qcut(s, 3, labels=False)).astype(int)


Z = dv.to_numpy() - dv.to_numpy().mean(0)
U, S_, Vt = np.linalg.svd(Z, full_matrices=False)
pc_resid = pd.DataFrame(Z - (U[:, :2] * S_[:2]) @ Vt[:2], index=dv.index, columns=dv.columns)
weekly = np.log(value).resample("W-FRI").last().diff().dropna()
wk_rel = weekly.sub(weekly.mean(axis=1), axis=0)
not_devol = ret.sub(ret.mean(axis=1), axis=0)
# external numeraire: value of each currency in units of a basket of two currencies outside the graph
ext = wide_all[["Thailand", "Taiwan"]].replace(0, np.nan)
ext_log = np.log(1.0 / ext).ffill().reindex(value.index)          # same trading days as the 16 currencies
ext_ret = ext_log.diff().mean(axis=1).reindex(ret.index)
ext_rel = (ret.sub(ext_ret, axis=0) / ret.sub(ext_ret, axis=0).rolling(60).std().shift(1)).dropna()
variants = {
    "main: devolatilised, basket of the 16": X,
    "not devolatilised": tertiles(not_devol.loc[X.index]),
    "residuals of the first 2 principal components": tertiles(pc_resid),
    "weekly returns": tertiles(wk_rel),
    "external numeraire (THB+TWD basket)": tertiles(ext_rel),
    "raw returns against the dollar": tertiles(ret.loc[X.index]),
}
sens_graphs = {k: (res if k.startswith("main") else tg.fit_graph(v, method="global", c=c_star, max_degree=4))
               for k, v in variants.items()}
A_main = A.to_numpy()
iu_ = np.triu_indices(len(A), 1)
count = sum((g.adjacency.to_numpy()[iu_] > 0).astype(int) for k, g in sens_graphs.items()
            if not k.startswith("raw"))
rows = [{"variant": k, "n": len(variants[k]), "edges": len(g.edges),
         "Jaccard with main": tg.jaccard(g.adjacency.to_numpy(), A_main)} for k, g in sens_graphs.items()]
n_rel = sum(1 for k in sens_graphs if not k.startswith("raw"))
robust = [f"{A.index[i]}-{A.index[j]}" for k, (i, j) in enumerate(zip(*iu_)) if count[k] >= n_rel - 1]
rep = tg.Report("Sensitivity of the currency graph to modelling choices", f"same penalty c = {c_star:g}")
rep.table(pd.DataFrame(rows))
rep.kv(f"edges in >= {n_rel - 1} of {n_rel}", ", ".join(robust) if robust else "none")
rep.reading("the 'relative' variants remove the dollar in different ways; edges found in (almost) all of them do "
            "not depend on that choice. The raw-returns graph answers a different question (co-movement "
            "against the dollar, dominated by the common dollar factor) and is shown only for contrast.")
out.report("06_sensitivity", rep)
res_raw = sens_graphs["raw returns against the dollar"]
j_raw = tg.jaccard(res_raw.adjacency.to_numpy(), A_main)
out.fig("06_graph_raw", res_raw.plot(node_groups=REGION, title="Raw returns against the dollar (for comparison)"))

# ---------------------------------------------------------------- 7. did the graph change over time?
dates = X.index
win = 250 if not FAST else 500                          # about one trading year per window
# gap between windows: at least the largest Politis-White block length (codes and extremeness), and 20 days
GAP = int(max(20, np.ceil(ta.tests["block_length_sb"].max())))
out.say(f"Windows of {win} trading days separated by gaps of {GAP} days")
scan = res.scan_change(window=win, gap=GAP, n_perm=999 if not FAST else 99, labels=dates.year, random_state=3)
out.report("07_change_scan", scan)
out.fig("07_change_scan", scan.plot())
out.fig("07_window_graphs", scan.sample.plot())

periods = {"1999-2007": ("1999", "2007"), "2010-2019": ("2010", "2019"), "2020-2026": ("2020", "2026")}
samples = {}
for lab, (a, b) in periods.items():
    Xp = X.loc[a:b]
    samples[lab] = tg.graph_samples(Xp, window=win, gap=GAP, estimator=res._template(), labels=Xp.index.year)
pairs = [("1999-2007", "2010-2019"), ("2010-2019", "2020-2026")]
change_tests = {}
for a, b in pairs:
    t = tg.test_graph_change(samples[a], samples[b], labels=[a, b], n_perm=4999 if not FAST else 199,
                              random_state=4)
    change_tests[f"{a} vs {b}"] = t
    out.report(f"07_change_{a}_vs_{b}", t)
    out.fig(f"07_change_{a}_vs_{b}", t.plot())
from tangara.inference import holm  # noqa: E402

pre = [change_tests[k].p_value_w for k in change_tests]
holm_p = dict(zip(change_tests, holm(np.array(pre))))
out.say("Holm-adjusted p-values of the two pre-specified comparisons (W): "
        + ", ".join(f"{k}: {v:.3f}" for k, v in holm_p.items()))
k3 = tg.test_graph_change(*samples.values(), labels=list(samples), n_perm=4999 if not FAST else 199,
                           random_state=5)
out.report("07_change_three_periods", k3)

# the same question with the marginals held fixed: did the *interaction* of each edge change between the eras?
# (the W test compares estimated graphs, which also react to changes of the marginal distributions)
era_of = pd.Series(np.nan, index=X.index, dtype=object)
for lab, (a, b) in periods.items():
    era_of.loc[a:b] = lab
keep = era_of.notna().to_numpy()
dep = tg.test_dependence_change(X[keep], groups=era_of[keep].to_numpy(), adjacency=res.adjacency,
                                 n_boot=300 if not FAST else 40, random_state=6)
out.report("07_dependence_change", dep)
out.fig("07_dependence_change", dep.plot())

# full-period graphs of each era (for the figure)
fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
from tangara.plotting import plot_graph  # noqa: E402

era_graphs = {}
for ax, (lab, (a, b)) in zip(axes, periods.items()):
    g = tg.fit_graph(X.loc[a:b], method="global", c=c_star, max_degree=4)
    era_graphs[lab] = g
    plot_graph(g.adjacency, weights=g.estimator.edge_strength_, ax=ax, node_groups=REGION,
               title=f"{lab}: {len(g.edges)} edges")
fig.tight_layout()
out.fig("07_era_graphs", fig)

# ---------------------------------------------------------------- 8. save numbers for the report
out.save(
    n_days=int(ret.shape[0]), n_currencies=int(ret.shape[1]), start=str(ret.index.min().date()),
    end=str(ret.index.max().date()), pc1_share=float(pca1[0] / pca1.sum()),
    c_selected=float(c_star), n_edges=int(len(res.edges)), edges=res.edges.to_dict("records"),
    tuning=res.tuning.to_dict("records"),
    temporal={"dependent": int((ta.tests["verdict"] == "dependent").sum()),
              "acf1_median": float(ta.tests["acf_lag1"].median()),
              "block_median": float(ta.tests["block_length_sb"].median()),
              "markov_orders": ta.tests["markov_order_bic"].value_counts().to_dict(),
              "psi_decays": int(ta.mixing["no_evidence_against"].sum()),
              "rho_joint": ta.markov.get("rho"), "tests": ta.tests.to_dict("records"),
              "mixing": ta.mixing[["variable", "rho", "condition"]].to_dict("records")},
    regions=h, bootstrap=boot.summary(), edge_tests=tests.table.drop(columns=[]).to_dict("records"),
    raw={"n_edges": int(len(res_raw.edges)), "jaccard_with_relative": j_raw,
         "edges": res_raw.edges.to_dict("records")},
    sensitivity=rows, robust_edges=robust,
    null_calibration={"edges_mean": float(null_tab["edges"].mean()), "edges_max": int(null_tab["edges"].max()),
                      "cmi_threshold": cmi_thr, "above": int(res.edges["above_null"].sum())},
    scan={"change_label": int(scan.change_label), "p_value": scan.p_value, "statistic": scan.statistic,
          "permutation": scan.permutation, "p_other": scan.p_value_other,
          "dependence_p": (scan.dependence or {}).get("p_value"),
          "threshold95": scan.threshold95, "n_windows": len(scan.sample),
          "top_edges": scan.test.edge_changes.head(8).to_dict("records")},
    change_holm=holm_p, gap=GAP,
    change={k: {"W": v.statistic_w, "p_W": v.p_value_w, "permutation": v.permutation,
                "dependence_p": (v.dependence or {}).get("p_value"), "p_other": v.p_values_other,
                "marginal_shift": v.marginal_shift, "M": v.statistic_max, "p_M": v.p_value_max,
                "DJ": v.statistic_jaccard, "p_DJ": v.p_value_jaccard, "sizes": v.group_sizes,
                "within": v.within_jaccard, "between": v.between_jaccard,
                "top": v.edge_changes.head(8).to_dict("records")} for k, v in change_tests.items()},
    change3={"W": k3.statistic_w, "p_W": k3.p_value_w, "p_M": k3.p_value_max, "p_DJ": k3.p_value_jaccard,
             "sizes": k3.group_sizes, "permutation": k3.permutation, "marginal_shift": k3.marginal_shift,
             "dependence_p": (k3.dependence or {}).get("p_value")},
    communities={"n": com.n_communities, "Q": com.modularity, "Q01": com.test_["modularity"],
                 "p_Q": com.test_["p_value"],
                 "Q_null": com.test_["null_mean"], "ari_regions": com.comparisons["regions"]["ari"],
                 "nmi_regions": com.comparisons["regions"]["nmi"], "stability_ari": com.stability_["mean_ari"],
                 "groups": com.groups},
    dependence_change={"omnibus": dep.omnibus, "n_changed": int((dep.table["q_bh"] < 0.05).sum()),
                       "n_edges": int(len(dep.table)), "marginal_shift": dep.marginal_shift,
                       "table": dep.table.drop(columns=["conditioning"]).to_dict("records")},
    eras={k: {"n_edges": int(len(g.edges)), "edges": g.edges.to_dict("records")} for k, g in era_graphs.items()},
    seconds=time.time() - t0,
)
out.say(f"done in {time.time() - t0:.0f} s; outputs in {out.dir}")

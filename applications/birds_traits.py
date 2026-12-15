"""Application 2 (independent units): how do bird traits depend on each other, and who resembles whom?

Questions
---------
A. Among body measurements and ecology (beak, wing, tarsus, tail, mass,
   habitat, diet, lifestyle), which pairs are *directly* related once all the
   others are accounted for? (graph between variables, MRF)
B. If each species is linked to the species most similar in morphology, do
   the links follow evolution (same order, family, genus) or ecology (same
   habitat, diet, lifestyle)? Which links cross orders (convergent evolution)?
   (graph between units)
C. Is the dependence structure among traits the same in songbirds
   (Passeriformes) and in the other orders? (Cerqueira et al. test on samples of graphs)

Data
----
AVONET (Tobias et al., 2022, Ecology Letters 25: 581-597), BirdLife taxonomy:
11 009 species, morphological averages and ecological categories. Copy from
https://github.com/txm676/GlobalFDPDLoss (``Data/AVONET_BIRDLIFE.csv``).

Run
---
    python applications/birds_traits.py [--fast]
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from _common import DATA, Output, fast_mode, plt

import tangara as tg
from tangara.plotting import PALETTE, _style
from tangara.units import adjusted_rand

FAST = fast_mode()
out = Output("birds_traits")
t0 = time.time()
rng = np.random.default_rng(0)

TRAITS = {"Beak.Length_Culmen": "BeakLength", "Beak.Width": "BeakWidth", "Beak.Depth": "BeakDepth",
          "Tarsus.Length": "Tarsus", "Wing.Length": "Wing", "Kipps.Distance": "Kipps", "Hand-Wing.Index": "HWI",
          "Tail.Length": "Tail", "Mass": "Mass"}
HABITAT = {"Forest": "Forest", "Woodland": "Woodland/Shrub", "Shrubland": "Woodland/Shrub",
           "Grassland": "Open", "Desert": "Open", "Rock": "Open", "Human Modified": "Open",
           "Wetland": "Aquatic", "Marine": "Aquatic", "Coastal": "Aquatic", "Riverine": "Aquatic"}

# ---------------------------------------------------------------- 1. data
b = pd.read_csv(DATA / "avonet_birdlife.csv", encoding="latin-1")
b = b.dropna(subset=["Habitat", "Trophic.Level", "Trophic.Niche"]).reset_index(drop=True)
b = b.rename(columns=TRAITS)
b["HabitatGroup"] = b["Habitat"].map(HABITAT)
b["Diet"] = b["Trophic.Level"].replace({"Scavenger": "Carnivore"})
b["Lifestyle"] = b["Primary.Lifestyle"]
b["Songbird"] = np.where(b["Order"] == "Passeriformes", "Passeriformes", "other orders")
all_traits = list(TRAITS.values())
logT = np.log(b[all_traits])
# Hand-wing index = 100 x Kipp's distance / wing length: Kipps is dropped, otherwise the strongest "edges"
# would be this arithmetic identity rather than biology
trait_cols = [c for c in all_traits if c != "Kipps"]
out.say(f"Data: {len(b)} species, {b['Order'].nunique()} orders, {b['Family'].nunique()} families, "
        f"{b['Genus'].nunique()} genera")

# ---------------------------------------------------------------- 2. look at the data
top_orders = b["Order"].value_counts().index[:7].tolist()
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
ax = _style(axes[0])
for g, o in enumerate(top_orders):
    m = b["Order"] == o
    ax.scatter(logT.loc[m, "Mass"], logT.loc[m, "Wing"], s=4, color=PALETTE[g], alpha=0.6, label=o, lw=0)
m = ~b["Order"].isin(top_orders)
ax.scatter(logT.loc[m, "Mass"], logT.loc[m, "Wing"], s=4, color="#bcbcbc", alpha=0.5, label="other", lw=0)
ax.set_xlabel("log body mass (g)")
ax.set_ylabel("log wing length (mm)")
ax.set_title("Wing length grows with body mass", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=7, markerscale=3)
ax = _style(axes[1])
data = [logT.loc[b["Lifestyle"] == ls, "HWI"] for ls in sorted(b["Lifestyle"].unique())]
bp = ax.boxplot(data, patch_artist=True, widths=0.6, medianprops={"color": "#191919"}, flierprops={"ms": 1.5})
for patch in bp["boxes"]:
    patch.set_facecolor(PALETTE[0])
    patch.set_alpha(0.55)
ax.set_xticks(range(1, len(data) + 1))
ax.set_xticklabels(sorted(b["Lifestyle"].unique()), fontsize=8)
ax.set_ylabel("log hand-wing index")
ax.set_title("Aerial species have pointed wings (high HWI)", fontsize=10, loc="left")
ax = axes[2]
ct = pd.crosstab(b["HabitatGroup"], b["Lifestyle"], normalize="index")
from tangara.plotting import _seq_cmap  # noqa: E402

im = ax.imshow(ct.to_numpy(), cmap=_seq_cmap(), vmin=0, vmax=1)
for i in range(ct.shape[0]):
    for j in range(ct.shape[1]):
        ax.text(j, i, f"{ct.iat[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if ct.iat[i, j] > 0.55 else "#191919")
ax.set_xticks(range(ct.shape[1]))
ax.set_xticklabels(ct.columns, rotation=30, ha="right", fontsize=8)
ax.set_yticks(range(ct.shape[0]))
ax.set_yticklabels(ct.index, fontsize=8)
ax.set_title("Lifestyle by habitat (row proportions)", fontsize=10, loc="left")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
fig.tight_layout()
out.fig("01_data", fig)

C = logT[trait_cols].corr()
fig, ax = plt.subplots(figsize=(6.2, 5.2))
im = ax.imshow(C.to_numpy(), cmap=_seq_cmap(), vmin=0, vmax=1)
for i in range(len(C)):
    for j in range(len(C)):
        ax.text(j, i, f"{C.iat[i, j]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if C.iat[i, j] > 0.6 else "#191919")
ax.set_xticks(range(len(C)))
ax.set_xticklabels(C.columns, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(C)))
ax.set_yticklabels(C.columns, fontsize=8)
pc = np.linalg.eigvalsh(C.to_numpy())[::-1]
ax.set_title(f"Correlation of the log traits (PC1 = size: {pc[0] / pc.sum():.0%} of variance)", fontsize=10,
             loc="left")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
out.fig("02_trait_correlation", fig)

# ---------------------------------------------------------------- 3. A: graph between variables
X = pd.DataFrame({c: pd.qcut(logT[c], 3, labels=False) for c in trait_cols})
for c in ["HabitatGroup", "Diet", "Lifestyle"]:
    X[c] = pd.Categorical(b[c]).codes
X.columns = trait_cols + ["Habitat", "Diet", "Lifestyle"]
coding = tg.Report("Coding of the variables")
coding.table(pd.DataFrame({
    "variable": X.columns,
    "states": [X[c].nunique() for c in X.columns],
    "meaning": ["tertiles of log trait (0 small, 2 large)"] * len(trait_cols)
    + [" / ".join(pd.Categorical(b[c]).categories) for c in ["HabitatGroup", "Diet", "Lifestyle"]]}))
out.report("03_coding", coding)

grid = [0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0] if not FAST else [0.05, 0.2, 0.5]
res = tg.fit_graph(X, method="global", tune=True, grid=grid, cv="kfold", rule_select="one_se", max_degree=4)
# honest edge tests later use split=True (select on half of the species, test on the other half)
out.report("03_graph", res)
KIND = pd.Series({c: ("beak" if c.startswith("Beak") else "ecology" if c in ("Habitat", "Diet", "Lifestyle")
                      else "wing" if c in ("Wing", "Kipps", "HWI") else "body") for c in X.columns})
out.fig("03_graph", res.plot(node_groups=KIND, title="Bird traits and ecology: conditional dependence graph"))
out.fig("03_tuning", res.plot_tuning())

# size-corrected ("shape") traits: residual of each log trait on log body mass (allometry removed)
lm = logT["Mass"].to_numpy()
Dm = np.column_stack([np.ones_like(lm), lm])
shape = pd.DataFrame({c: logT[c] - Dm @ np.linalg.lstsq(Dm, logT[c].to_numpy(), rcond=None)[0]
                      for c in trait_cols if c != "Mass"})
Xs = X.copy()
for c in shape.columns:
    Xs[c] = pd.qcut(shape[c], 3, labels=False)
res_shape = tg.fit_graph(Xs, method="global", c=res.params["c"], max_degree=4)
out.report("03_graph_shape", res_shape)
out.fig("03_graph_shape", res_shape.plot(node_groups=KIND, title="Size-corrected traits (shape) and ecology"))
j_shape = tg.jaccard(res.adjacency.to_numpy(), res_shape.adjacency.to_numpy())
out.say(f"Jaccard between the size graph and the shape graph: {j_shape:.3f}")

# species are not independent (shared ancestry): resample whole families instead of species
boot_iid = res.bootstrap(n_boot=100 if not FAST else 10, scheme="subsample", random_state=1)
boot_fam = res.bootstrap(n_boot=100 if not FAST else 10, scheme="cluster", groups=b["Family"], random_state=1)
out.report("03_bootstrap_species", boot_iid)
out.report("03_bootstrap_families", boot_fam)
out.fig("03_bootstrap_families", boot_fam.plot())
tests = res.test_edges(n_perm=999 if not FAST else 199, method="conditional", random_state=2, split="random")
out.report("03_edge_tests", tests)
out.fig("03_edge_tests", tests.plot())
lifestyle_table = res.conditional_table("Lifestyle")

# ---------------------------------------------------------------- 4. C: songbirds vs other orders
def _within(g):
    m_ = (b["Songbird"] == g).to_numpy()
    Xg = X[m_].reset_index(drop=True)
    for c in trait_cols:
        Xg[c] = pd.qcut(logT.loc[m_, c], 3, labels=False).to_numpy()
    return Xg



# tertiles are recomputed WITHIN each clade (see _within): songbirds are mostly small, and pooled tertiles
# would put them almost all in the "small" state, changing what can be detected for reasons unrelated to
# dependence
samples = {g: tg.graph_samples(_within(g), n_windows=10 if not FAST else 4, shuffle=True,
                                estimator=res._template(), random_state=3)
           for g in ["Passeriformes", "other orders"]}
clade = tg.test_graph_change(samples["Passeriformes"], samples["other orders"],
                              labels=["Passeriformes", "other"], n_perm=4999 if not FAST else 199, random_state=4)
out.report("04_songbirds_vs_others", clade)
out.fig("04_songbirds_vs_others", clade.plot())
g_pass = tg.fit_graph(_within("Passeriformes"), c=res.params["c"])
g_oth = tg.fit_graph(_within("other orders"), c=res.params["c"])
fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
from tangara.plotting import plot_graph  # noqa: E402

for ax, g, lab in ((axes[0], g_pass, "Passeriformes"), (axes[1], g_oth, "other orders")):
    plot_graph(g.adjacency, weights=g.estimator.edge_strength_, ax=ax, node_groups=KIND,
               title=f"{lab}: {len(g.edges)} edges (n = {len(g.X)})")
fig.tight_layout()
out.fig("04_clade_graphs", fig)

# the same comparison with the marginals held fixed: the pooled tertiles are kept (songbirds are mostly
# "small"), and the test compares only the interaction lambda of each edge between the two clades. Rows are
# in taxonomic order, so the block bootstrap (blocks of related species) also absorbs part of the
# phylogenetic dependence.
dep_clade = tg.test_dependence_change(X, groups=b["Songbird"].to_numpy(), adjacency=res.adjacency,
                                      n_boot=300 if not FAST else 40, random_state=8)
out.report("04_dependence_change", dep_clade)
out.fig("04_dependence_change", dep_clade.plot())

# how strong is the link between morphology and ecology? interaction test of the strongest such edge
eco = {"Habitat", "Diet", "Lifestyle"}
mixed = res.edges[res.edges["u"].isin(eco) ^ res.edges["v"].isin(eco)]
if len(mixed):
    e0 = mixed.iloc[0]
    # species treated as independent rows here (block_size=1); the clade comparison above uses blocks of
    # related species
    inter = res.test_interaction(e0["u"], e0["v"], n_perm=999 if not FAST else 99, n_boot=200 if not FAST else 30,
                                 block_size=1, random_state=9)
    out.report("04_interaction", inter)

# ---------------------------------------------------------------- 5. B: graph between species
ug = tg.fit_unit_graph(logT, features=trait_cols, k="auto", rule="mutual",
                        metric=["euclidean", "manhattan", "mahalanobis"], names=b["species"])
nperm = 999 if not FAST else 99
for col, name in (("Order", "order"), ("Family", "family"), ("Genus", "genus"), ("HabitatGroup", "habitat"),
                  ("Trophic.Niche", "diet niche"), ("Lifestyle", "lifestyle")):
    ug.compare_groups(b[col], name, n_perm=nperm, random_state=5)
sub = np.sort(rng.choice(len(b), 2000, replace=False))
D_tax = tg.taxonomic_distance(b.loc[sub, ["Order", "Family", "Genus"]].reset_index(drop=True))
from sklearn.metrics import pairwise_distances  # noqa: E402

D_morph = pairwise_distances(ug.Z[sub], metric="euclidean" if ug.metric == "mahalanobis" else ug.metric)
mant = tg.mantel_test(D_morph, D_tax, n_perm=nperm, random_state=6)
ug.comparisons["taxonomic distance"] = {"type": "distance", **mant}
ug.stability(n_boot=50 if not FAST else 5, scheme="features", random_state=7)
# communities need a connected graph: union rule (every species keeps at least k links)
ug_union = tg.fit_unit_graph(logT, features=trait_cols, k=ug.k, rule="union", metric=ug.metric,
                              names=b["species"])
comm = ug_union.communities(random_state=0).labels
ari = {lvl: adjusted_rand(comm, b[lvl]) for lvl in ("Order", "Family", "HabitatGroup", "Lifestyle")}
out.report("05_species_graph", ug)
rep = tg.Report("Morphological communities (Louvain on the union-rule graph) against taxonomy and ecology")
rep.kv("communities", int(comm.nunique()))
rep.kv("largest community", int(comm.value_counts().iloc[0]))
rep.table(pd.DataFrame([{"partition": k, "ARI": v["ari"], "NMI": v["nmi"]} for k, v in ari.items()]))
best = max(ari, key=lambda k: ari[k]["nmi"])
rep.reading("ARI = 0 means agreement no better than chance, 1 identical partitions; NMI is the normalised "
            f"mutual information. The partition closest to the morphological communities is {best} "
            f"(NMI {ari[best]['nmi']:.2f}). With many small communities the ARI stays near 0 even when "
            "communities are nested inside the groups, so read the NMI.")
out.report("05_communities", rep)

# convergent pairs: mutual nearest neighbours that belong to different orders
E = ug.edge_list()
iu = {s: i for i, s in enumerate(ug.names)}
E["order_u"] = b["Order"].to_numpy()[[iu[s] for s in E["u"]]]
E["order_v"] = b["Order"].to_numpy()[[iu[s] for s in E["v"]]]
cross = E[E["order_u"] != E["order_v"]].copy()
dist = {(ug.names[i], ug.names[j]): d for i in range(len(ug.names)) for j, d in
        zip(ug.nbr_idx[i, :ug.k], ug.nbr_dist[i, :ug.k])}
cross["distance"] = [dist.get((u, v), dist.get((v, u), np.nan)) for u, v in zip(cross["u"], cross["v"])]
cross = cross.sort_values("distance")
pairs = cross.assign(pair=[" & ".join(sorted([a, c])) for a, c in zip(cross["order_u"], cross["order_v"])])
pair_counts = pairs["pair"].value_counts().head(10)
fam = dict(zip(b["species"], b["Family"]))
swift_swallow = int(sum({fam[u], fam[v]} == {"Apodidae", "Hirundinidae"} for u, v in zip(cross["u"], cross["v"])))
rep = tg.Report("Links between different orders (cross-order morphological neighbours)",
                 f"{len(cross)} of {len(E)} edges ({len(cross) / max(len(E), 1):.1%}) join species of different "
                 f"orders")
rep.section("Most similar cross-order pairs")
rep.table(cross[["u", "order_u", "v", "order_v", "distance"]].head(15).reset_index(drop=True))
rep.section("Order pairs with most cross-order links")
rep.table(pair_counts.rename_axis("orders").reset_index(name="edges"))
order_pairs = {"hawks-falcons": {"Accipitriformes", "Falconiformes"}, "hawks-owls": {"Accipitriformes", "Strigiformes"},
               "falcons-owls": {"Falconiformes", "Strigiformes"}}
raptor = {k: int(sum({a_, b_} == v for a_, b_ in zip(cross["order_u"], cross["order_v"])))
          for k, v in order_pairs.items()}
rep.kv("raptor links", ", ".join(f"{k} {v}" for k, v in raptor.items()))
rep.kv("swift-swallow links", f"{swift_swallow} (Apodidae-Hirundinidae)")
top_pairs = ", ".join(pair_counts.index[:3])
controls = [k for k, v in raptor.items() if v > 0] + (["swifts-swallows"] if swift_swallow else [])
rep.reading("pairs of species from different orders whose body measurements are mutual nearest neighbours. "
            f"The most frequent order pairs are {top_pairs}. "
            + (f"Known convergences found among them: {', '.join(controls)}. " if controls else
               "None of the textbook convergences checked here appears. ")
            + ("Swifts and swallows, a classic convergence in flight style, are not linked in this graph: "
               "a graph built from these eight measurements does not capture every convergence. "
               if not swift_swallow else "")
            + "Similar measurements alone do not prove convergent evolution: that needs a phylogenetic "
              "analysis showing that the similarity arose independently.")
out.report("05_convergence", rep)

fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), gridspec_kw={"width_ratios": [1.2, 1, 1]})
ug.plot(color_by=b["Order"].where(b["Order"].isin(top_orders), "other"), ax=axes[0],
        title=f"Species graph on the first two principal components (k = {ug.k}, mutual)")
ug.plot_tuning(ax=axes[1])
ax = _style(axes[2])
names = [k for k, v in ug.comparisons.items() if v["type"] == "groups"]
obs = [ug.comparisons[k]["share_same"] for k in names]
exp = [ug.comparisons[k]["expected"] for k in names]
y = np.arange(len(names))
ax.barh(y + 0.2, obs, height=0.38, color=PALETTE[0], label="observed")
ax.barh(y - 0.2, exp, height=0.38, color="#bcbcbc", label="expected at random")
ax.set_yticks(y)
ax.set_yticklabels(names)
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("share of edges joining species with the same label")
ax.set_title("Who are the morphological neighbours?", fontsize=10, loc="left")
ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
ax.grid(axis="y", visible=False)
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
out.fig("05_species_graph", fig)

# ---------------------------------------------------------------- 6. save
out.save(
    n_species=len(b), n_orders=int(b["Order"].nunique()), n_families=int(b["Family"].nunique()),
    c_selected=res.params["c"], edges=res.edges.to_dict("records"), n_edges=int(len(res.edges)),
    shape_edges=res_shape.edges.to_dict("records"), jaccard_size_shape=j_shape,
    tuning=res.tuning.to_dict("records"), bootstrap_iid=boot_iid.summary(), bootstrap_family=boot_fam.summary(),
    edge_freq_family=boot_fam.edge_frequency.to_dict(), edge_tests=tests.table.to_dict("records"),
    lifestyle_neighbours=[c for c in res.adjacency.columns if res.adjacency.loc["Lifestyle", c]],
    dependence_clade={"omnibus": dep_clade.omnibus, "n_changed": int((dep_clade.table["q_bh"] < 0.05).sum()),
                      "n_edges": int(len(dep_clade.table)), "marginal_shift": dep_clade.marginal_shift,
                      "table": dep_clade.table.drop(columns=["conditioning"]).to_dict("records")},
    interaction=({"u": inter.u, "v": inter.v, "lambda": inter.lam.tolist(), "p_perm": inter.p_perm,
                  "p_chi2": inter.p_chi2, "cmi": inter.cmi, "table": inter.table.to_dict("records")}
                 if len(mixed) else None),
    clade={"W": clade.statistic_w, "p_W": clade.p_value_w, "M": clade.statistic_max, "p_M": clade.p_value_max,
           "DJ": clade.statistic_jaccard, "p_DJ": clade.p_value_jaccard, "within": clade.within_jaccard,
           "between": clade.between_jaccard, "top": clade.edge_changes.head(10).to_dict("records"),
           "n_edges_pass": int(len(g_pass.edges)), "n_edges_other": int(len(g_oth.edges)),
           "jaccard_full": tg.jaccard(g_pass.adjacency.to_numpy(), g_oth.adjacency.to_numpy())},
    units={"k": ug.k, "metric": ug.metric, "n_edges": ug.n_edges, "isolated": int((ug.degrees() == 0).sum()),
           "tuning_best": ug.tuning.loc[ug.tuning.groupby("metric")["error"].idxmin()].to_dict("records"),
           "comparisons": ug.comparisons, "stability": {k: v for k, v in ug.stability_.items()
                                                         if k not in ("jaccard", "edge_support")},
           "communities": int(comm.nunique()), "ari": ari, "cross_order_edges": int(len(cross)),
           "swift_swallow": swift_swallow, "raptor_links": raptor,
           "cross_order_share": float(len(cross) / max(len(E), 1)),
           "cross_examples": cross.head(12).to_dict("records"), "cross_pairs": pair_counts.to_dict()},
    seconds=time.time() - t0,
)
out.say(f"done in {time.time() - t0:.0f} s; outputs in {out.dir}")

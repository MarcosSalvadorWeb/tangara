"""Application 3 (geostatistics): do neighbourhoods with similar profiles sit close to each other?

Questions
---------
1. If each Californian block group is linked to the block groups with the most
   similar socio-economic profile, how many of these links are also
   geographic neighbours? (covariate graph vs spatial graph, QAP test)
2. Does similarity of profile decay with distance? (Mantel test, Moran's I)
3. Can a community be *approximated* by its geographic neighbours? We
   reconstruct each block group's profile from (a) its most similar block
   groups and (b) its nearest block groups on the map, and compare the errors.
4. Do the communities found in the covariate graph form compact regions on
   the map?

Data
----
1990 US census, California block groups (Pace & Barry, 1997, Statistics &
Probability Letters 33: 291-297), as distributed with "Hands-on Machine
Learning" (https://github.com/ageron/handson-ml2, ``datasets/housing/housing.csv``).
20 640 block groups with coordinates, median income, median house value,
median age of the houses, rooms, bedrooms, population and households.

Run
---
    python applications/california_communities.py [--fast]
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from _common import DATA, Output, fast_mode, plt
from sklearn.neighbors import NearestNeighbors

import tangara as tg
from tangara.plotting import PALETTE, TEXT_SECONDARY, _seq_cmap, _style
from tangara.units import reconstruction_error

FAST = fast_mode()
out = Output("california_communities")
t0 = time.time()

# ---------------------------------------------------------------- 1. data
h = pd.read_csv(DATA / "california_housing.csv").dropna().reset_index(drop=True)
h["rooms_per_household"] = h["total_rooms"] / h["households"]
h["bedrooms_per_room"] = h["total_bedrooms"] / h["total_rooms"]
h["people_per_household"] = h["population"] / h["households"]
FEATURES = ["median_income", "median_house_value", "housing_median_age", "rooms_per_household",
            "bedrooms_per_room", "people_per_household"]
LOG = ["median_income", "median_house_value", "rooms_per_household", "people_per_household"]
# a few block groups have absurd ratios (institutions, tiny household counts): keep the central 99.8%
keep = np.ones(len(h), bool)
for c in ["rooms_per_household", "people_per_household", "bedrooms_per_room"]:
    lo, hi = h[c].quantile([0.001, 0.999])
    keep &= h[c].between(lo, hi).to_numpy()
h = h[keep].reset_index(drop=True)
coords = h[["latitude", "longitude"]].to_numpy()
out.say(f"Data: {len(h)} block groups (removed {int((~keep).sum())} with extreme ratios); "
        f"house value censored at 500 001 USD in {int((h['median_house_value'] >= 500001).sum())} block groups")

# ---------------------------------------------------------------- 2. maps of the covariates
fig, axes = plt.subplots(2, 3, figsize=(15, 9.6))
for ax, c in zip(axes.ravel(), FEATURES):
    v = np.log(h[c]) if c in LOG else h[c]
    lo, hi = np.quantile(v, [0.02, 0.98])
    sc = ax.scatter(h["longitude"], h["latitude"], c=v, s=1.2, cmap=_seq_cmap(), vmin=lo, vmax=hi, lw=0)
    ax.set_title(("log " if c in LOG else "") + c.replace("_", " "), fontsize=10, loc="left")
    ax.set_aspect(1.15)
    ax.spines[["top", "right"]].set_visible(False)
    fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
fig.suptitle("California block groups (1990 census): the six covariates", x=0.01, ha="left")
fig.tight_layout()
out.fig("01_maps", fig)

# ---------------------------------------------------------------- 3. covariate graph
ug = tg.fit_unit_graph(h, features=FEATURES, log=LOG, standardize="robust", k="auto", rule="mutual",
                        metric=["euclidean", "manhattan"], names=[f"bg{i}" for i in range(len(h))])
spatial = tg.spatial_knn_graph(coords, k=ug.k, rule="mutual")
nperm = 199 if not FAST else 29
ug.compare_graph(spatial, "spatial kNN graph (same k)", n_perm=nperm, random_state=1)
ug.compare_groups(h["ocean_proximity"], "ocean proximity", n_perm=999 if not FAST else 99, random_state=2)
rng = np.random.default_rng(3)
sub = np.sort(rng.choice(len(h), 2000, replace=False))
from sklearn.metrics import pairwise_distances  # noqa: E402

D_geo = tg.haversine_matrix(coords[sub])
D_cov = pairwise_distances(ug.Z[sub], metric=ug.metric)
mant = tg.mantel_test(D_cov, D_geo, n_perm=999 if not FAST else 99, random_state=4)
ug.comparisons["geographic distance"] = {"type": "distance", **mant}
ug.stability(n_boot=30 if not FAST else 5, scheme="noise", noise=0.1, random_state=5)
out.report("03_covariate_graph", ug)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
ug.plot(coords=coords, ax=axes[0], max_edges=3000,
        title=f"Covariate graph on the map (k = {ug.k}, mutual; 3000 random edges drawn)")
ug.plot_tuning(ax=axes[1])
fig.tight_layout()
out.fig("03_covariate_graph", fig)

# distance between linked block groups: covariate edges vs random pairs
E = ug.edge_list()
iu = np.array([int(s[2:]) for s in E["u"]])
iv = np.array([int(s[2:]) for s in E["v"]])


def hav(a, b):
    la1, lo1, la2, lo2 = map(np.radians, (coords[a, 0], coords[a, 1], coords[b, 0], coords[b, 1]))
    x = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(x))


d_edges = hav(iu, iv)
ra, rb = rng.integers(0, len(h), 20000), rng.integers(0, len(h), 20000)
d_rand = hav(ra, rb)
fig, ax = plt.subplots(figsize=(8, 4.2))
_style(ax)
bins = np.geomspace(0.1, 1500, 60)
ax.hist(d_rand, bins=bins, color="#bcbcbc", alpha=0.9, density=True, label="random pairs")
ax.hist(d_edges, bins=bins, color=PALETTE[0], alpha=0.7, density=True, label="pairs linked in the covariate graph")
ax.set_xscale("log")
ax.set_xlabel("distance between the two block groups (km, log scale)")
ax.set_ylabel("density")
ax.set_title(f"Linked profiles are closer on the map: median {np.median(d_edges):.0f} km vs "
             f"{np.median(d_rand):.0f} km for random pairs", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=8)
out.fig("03_edge_distances", fig)

# ---------------------------------------------------------------- 4. spatial autocorrelation of each covariate
W8 = tg.spatial_knn_graph(coords, k=8, rule="union")
mor = []
for c in FEATURES:
    v = np.log(h[c]) if c in LOG else h[c]
    m = tg.morans_i(v.to_numpy(), W8, n_perm=199 if not FAST else 29, random_state=6)
    mor.append({"covariate": c, "Moran I": m["I"], "E[I]": m["expected"], "p-value": m["p_value"]})
mor = pd.DataFrame(mor)
rep = tg.Report("Spatial autocorrelation (Moran's I, 8 nearest block groups)")
rep.table(mor, col_floatfmt={"E[I]": ".5f"})
srt = mor.sort_values("Moran I", ascending=False)
rep.reading("I close to 0 means no spatial pattern; values near 1 mean that neighbouring block groups have very "
            f"similar values. All covariates are clustered in space; the strongest is {srt['covariate'].iloc[0]} "
            f"(I = {srt['Moran I'].iloc[0]:.2f}) and the weakest {srt['covariate'].iloc[-1]} "
            f"(I = {srt['Moran I'].iloc[-1]:.2f}).")
out.report("04_moran", rep)

# Moran's I at several neighbourhood scales (spatial correlogram)
corr_rows = []
for kk in (4, 16, 64, 256):
    Wk = tg.spatial_knn_graph(coords, k=kk, rule="union")
    for c in FEATURES:
        v = np.log(h[c]) if c in LOG else h[c]
        corr_rows.append({"k": kk, "covariate": c,
                          "I": tg.morans_i(v.to_numpy(), Wk, n_perm=19, random_state=0)["I"]})
corr = pd.DataFrame(corr_rows)
nn_km = NearestNeighbors(n_neighbors=257, metric="haversine").fit(np.radians(coords))
dk, _ = nn_km.kneighbors(np.radians(coords[::20]))
scale_km = {kk: float(np.median(dk[:, kk]) * 6371) for kk in (4, 16, 64, 256)}
fig, ax = plt.subplots(figsize=(7.5, 4.4))
_style(ax)
for g, (c, d) in enumerate(corr.groupby("covariate", sort=False)):
    ax.plot([scale_km[k] for k in d["k"]], d["I"], marker="o", ms=4, lw=2, color=PALETTE[g], label=c.replace("_", " "))
ax.set_xscale("log")
ax.set_xlabel("typical distance to the k-th neighbour (km), k = 4, 16, 64, 256")
ax.set_ylabel("Moran's I")
ax.set_title("Spatial correlogram: similarity fades with the neighbourhood scale", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=7, ncol=2)
out.fig("04_correlogram", fig)
rep = tg.Report("Spatial correlogram (Moran's I by neighbourhood scale)")
tab = corr.pivot(index="covariate", columns="k", values="I").loc[FEATURES]
tab.columns = [f"k={k} (~{scale_km[k]:.1f} km)" for k in tab.columns]
rep.table(tab.reset_index())
rep.reading("Moran's I with few neighbours measures very local similarity; with many neighbours, similarity over "
            "tens of kilometres. The Mantel test above uses all pairs (distances up to ~1000 km) and is "
            "therefore much weaker: profiles are similar locally, not across the state.")
out.report("04_correlogram", rep)

# ---------------------------------------------------------------- 5. approximating a community by its neighbours
ks = [1, 2, 4, 8, 16, 32, 64]
nn = NearestNeighbors(n_neighbors=max(ks) + 1, metric="haversine").fit(np.radians(coords))
_, idx = nn.kneighbors(np.radians(coords))
sp_idx = np.array([row[row != i][:max(ks)] for i, row in enumerate(idx)])
err_sp = reconstruction_error(ug.Z, sp_idx, ks).assign(neighbours="geographic")
err_cv = reconstruction_error(ug.Z, ug.nbr_idx, [k for k in ks if k <= ug.nbr_idx.shape[1]]).assign(
    neighbours="most similar profile")
per = []
for j, c in enumerate(FEATURES):
    for name, idx_nb in (("geographic", sp_idx), ("profile", ug.nbr_idx)):
        zhat = ug.Z[idx_nb[:, :8], j].mean(1)
        per.append({"covariate": c, "neighbours": name,
                    "R2": 1 - np.mean((ug.Z[:, j] - zhat) ** 2) / np.var(ug.Z[:, j])})
per = pd.DataFrame(per).pivot(index="covariate", columns="neighbours", values="R2").loc[FEATURES].reset_index()
per.columns.name = None
rep = tg.Report("Can a block group be approximated by its neighbours?",
                 "share of variance (R2) of each covariate recovered by the mean of 8 neighbours")
rep.table(per)
best_sp = err_sp.loc[err_sp["error"].idxmin()]
rep.kv("best geographic k", f"{int(best_sp['k'])} (error {best_sp['error']:.3f})")
rep.kv("profile neighbours", f"k = {ug.k} (error {ug.tuning.loc[ug.tuning['metric'] == ug.metric, 'error'].min():.3f})")
ps = per.sort_values("geographic", ascending=False)
rep.reading("the profile neighbours are an upper bound (they are chosen to be similar). Geographic neighbours "
            f"recover between {ps['geographic'].min():.0%} ({ps['covariate'].iloc[-1]}) and "
            f"{ps['geographic'].max():.0%} ({ps['covariate'].iloc[0]}) of the variance: the map approximates a "
            "community's profile well for the best-recovered covariates and only partly for the others.")
out.report("05_approximation", rep)
fig, ax = plt.subplots(figsize=(7.5, 4.4))
_style(ax)
for g, e in enumerate((err_sp, err_cv)):
    ax.plot(e["k"], e["error"], marker="o", ms=4, lw=2, color=PALETTE[g], label=e["neighbours"].iloc[0])
ax.axhline(np.mean(ug.Z.var(0)), color=TEXT_SECONDARY, ls="--", lw=1, label="no neighbours (overall mean)")
ax.set_xscale("log")
ax.set_xlabel("number of neighbours k")
ax.set_ylabel("reconstruction error E(k) (standardised units)")
ax.set_title("Reconstructing each block group from its neighbours", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=8)
out.fig("05_approximation", fig)

# ---------------------------------------------------------------- 6. communities of profiles on the map
ug_u = tg.fit_unit_graph(h, features=FEATURES, log=LOG, standardize="robust", k=max(ug.k, 5), rule="union",
                          metric=ug.metric, names=ug.names)
comm = ug_u.communities(resolution=1.0, random_state=0).labels
sizes = comm.value_counts()
compact = tg.homophily_test(spatial, comm.to_numpy(), n_perm=199 if not FAST else 29, random_state=7)
SHORT = {"median_income": "income", "median_house_value": "value", "housing_median_age": "age",
         "rooms_per_household": "rooms/hh", "bedrooms_per_room": "bedr/room", "people_per_household": "people/hh"}
prof = pd.DataFrame(ug.Z, columns=[SHORT[c] for c in FEATURES]).groupby(comm.to_numpy()).mean().loc[sizes.index[:7]]
prof.insert(0, "block groups", sizes.iloc[:7].to_numpy())
prof.index = [f"C{i}" for i in prof.index]
rep = tg.Report("Communities of similar profiles (Louvain on the covariate graph, union rule)")
rep.kv("communities", int(comm.nunique()))
rep.kv("in the 7 largest", f"{sizes.iloc[:7].sum() / len(comm):.1%} of block groups")
rep.kv("spatial edges inside", f"{compact['share_same']:.3f} of geographic-neighbour pairs share the community "
                                f"(random labels: {compact['expected']:.3f}, p = {compact['p_value']:.3f})")
rep.section("Mean standardised profile of the 7 largest communities (0 = California median)")
rep.table(prof.reset_index().rename(columns={"index": "community"}), floatfmt=".2f")
rep.reading("communities are defined only by the covariates, never by location; if they still occupy compact "
            "regions (geographic neighbours tend to fall in the same community), similar profiles are "
            "spatially clustered and the map can be used to approximate them.")
out.report("06_communities", rep)
top = sizes.index[:7]
fig, axes = plt.subplots(2, 4, figsize=(16, 8.4), sharex=True, sharey=True)
for g, (ax, cidx) in enumerate(zip(axes.ravel(), top)):
    ax.scatter(h["longitude"], h["latitude"], s=0.6, color="#e3e3e3", lw=0)
    m = (comm == cidx).to_numpy()
    ax.scatter(h.loc[m, "longitude"], h.loc[m, "latitude"], s=2.5, color=PALETTE[g], lw=0)
    hi_ = prof.loc[f"C{cidx}"].drop("block groups").sort_values()
    ax.set_title(f"C{cidx}: {int(m.sum())} block groups\nhigh {hi_.index[-1]}, low {hi_.index[0]}", fontsize=9,
                 loc="left")
    ax.set_aspect(1.15)
    ax.spines[["top", "right"]].set_visible(False)
for ax in axes[1]:
    ax.set_xlabel("longitude")
for ax in axes[:, 0]:
    ax.set_ylabel("latitude")
ax = axes.ravel()[-1]
m = ~comm.isin(top).to_numpy()
ax.scatter(h["longitude"], h["latitude"], s=0.6, color="#e3e3e3", lw=0)
ax.scatter(h.loc[m, "longitude"], h.loc[m, "latitude"], s=1.5, color="#7f7f7f", lw=0)
ax.set_title(f"all other communities: {int(m.sum())}", fontsize=9, loc="left")
ax.set_aspect(1.15)
fig.suptitle("Communities of similar profiles, one map each (found without using location)", x=0.01, ha="left")
fig.tight_layout()
out.fig("06_communities_map", fig)

# ---------------------------------------------------------------- 7. censored values
cens = (h["median_house_value"] >= 500001) | (h["housing_median_age"] >= 52)
hc = h[~cens].reset_index(drop=True)
ugc = tg.fit_unit_graph(hc, features=FEATURES, log=LOG, standardize="robust", k=ug.k, rule="mutual",
                         metric=ug.metric, names=[f"bg{i}" for i in range(len(hc))])
spc = tg.spatial_knn_graph(hc[["latitude", "longitude"]].to_numpy(), k=ug.k, rule="mutual")
ov_c = tg.graph_overlap_test(ugc.adjacency, spc, n_perm=nperm, random_state=8)
hom_c = tg.homophily_test(ugc.adjacency, hc["ocean_proximity"], n_perm=199 if not FAST else 29, random_state=9)
rep = tg.Report("Sensitivity: without censored or top-coded block groups",
                 f"{int(cens.sum())} block groups removed (house value capped at 500 001 or house age capped at 52)")
rep.table(pd.DataFrame([
    {"data": "all", "units": len(h), "edges": ug.n_edges,
     "Jaccard with spatial": ug.comparisons["spatial kNN graph (same k)"]["jaccard"],
     "ocean homophily ratio": ug.comparisons["ocean proximity"]["ratio"]},
    {"data": "without censored", "units": len(hc), "edges": ugc.n_edges, "Jaccard with spatial": ov_c["jaccard"],
     "ocean homophily ratio": hom_c["ratio"]}]))
rep.reading("if the numbers barely change, the ties created by the censoring do not drive the conclusions.")
out.report("07_censoring", rep)

# ---------------------------------------------------------------- 8. save
out.save(
    n_units=len(h), removed=int((~keep).sum()), k=ug.k, metric=ug.metric, n_edges=ug.n_edges,
    isolated=int((ug.degrees() == 0).sum()), comparisons=ug.comparisons,
    stability={k: v for k, v in ug.stability_.items() if k not in ("jaccard", "edge_support")},
    edge_distance_median_km=float(np.median(d_edges)), random_distance_median_km=float(np.median(d_rand)),
    share_edges_within_10km=float(np.mean(d_edges < 10)), moran=mor.to_dict("records"),
    approximation=per.to_dict("records"), error_spatial=err_sp.to_dict("records"),
    error_profile=err_cv.to_dict("records"), communities=int(comm.nunique()),
    top7_share=float(sizes.iloc[:7].sum() / len(comm)), compactness=compact,
    profiles=prof.reset_index().to_dict("records"), correlogram=corr.to_dict("records"), scale_km=scale_km,
    censoring={"removed": int(cens.sum()), "jaccard_spatial": ov_c["jaccard"], "ocean_ratio": hom_c["ratio"],
               "edges": ugc.n_edges},
    seconds=time.time() - t0,
)
out.say(f"done in {time.time() - t0:.0f} s; outputs in {out.dir}")

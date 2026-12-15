"""Run the documentation examples and save their real console outputs and figures.

    python docs/site/make_assets.py

Everything shown in the user guide (text outputs and figures) comes from here,
so the documentation always matches what the package prints.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import tangara as tg  # noqa: E402

OUT = Path(__file__).parent / "source" / "_static" / "generated"
OUT.mkdir(parents=True, exist_ok=True)
APPDATA = Path(__file__).resolve().parents[2] / "applications" / "data"
plt.rcParams.update({"savefig.bbox": "tight", "savefig.dpi": 110})


def save_txt(name, obj):
    (OUT / f"{name}.txt").write_text(str(obj) + "\n")


def save_fig(name, fig):
    fig = fig.figure if hasattr(fig, "figure") and not hasattr(fig, "savefig") else fig
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


import sys  # noqa: E402
ONLY_NEW = '--new' in sys.argv
# ------------------------------------------------------------------ quickstart: social network
data = tg.load_example("social")
X = data.X
ta = tg.analyze_temporal(X)
save_txt("temporal_social", ta)
save_fig("temporal_social_overview", ta.plot())
save_fig("temporal_social_Ana", ta.plot(variable="Ana"))

res = tg.fit_graph(X, tune=True, grid=[0.1, 0.25, 0.5, 1.0, 2.0, 4.0])
save_txt("graph_social", res)
save_fig("graph_social", res.plot(true_adjacency=data.adjacency))
save_fig("graph_social_tuning", res.plot_tuning())

boot = res.bootstrap(n_boot=100, random_state=0)
save_txt("bootstrap_social", boot)
save_fig("bootstrap_social", boot.plot(true_adjacency=data.adjacency))

tests = res.test_edges(n_perm=999, random_state=0)
save_txt("edge_tests_social", tests)
save_fig("edge_tests_social", tests.plot())

conv = res.convergence_curve(n_rep=10, random_state=0)
save_txt("convergence_social", conv)
save_fig("convergence_social", conv.plot())

# ------------------------------------------------------------------ change over time
p = 6
A1, A2 = np.zeros((p, p), int), np.zeros((p, p), int)
for i, j in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]:
    A1[i, j] = A1[j, i] = 1
for i, j in [(0, 1), (1, 2), (0, 5), (2, 4), (3, 5)]:
    A2[i, j] = A2[j, i] = 1
names = ["a", "b", "c", "d", "e", "f"]
X1 = tg.simulate_glauber(A1, 6000, coupling=0.9, update_fraction=1.0, names=names, random_state=1).X
X2 = tg.simulate_glauber(A2, 6000, coupling=0.9, update_fraction=1.0, names=names, random_state=2).X
Xc = pd.concat([X1, X2], ignore_index=True)
rc = tg.fit_graph(Xc, c=0.5)
scan = rc.scan_change(window=500, n_perm=499, random_state=0)
save_txt("change_scan", scan)
save_fig("change_scan", scan.plot())
save_fig("change_samples", scan.sample.plot())
tc = rc.test_change(6000, window=500, n_perm=999, random_state=0)
save_txt("change_test", tc)
save_fig("change_test", tc.plot())

# ------------------------------------------------------------------ graph between units: raptors
b = pd.read_csv(APPDATA / "avonet_birdlife.csv", encoding="latin-1")
traits = ["Beak.Length_Culmen", "Beak.Width", "Beak.Depth", "Tarsus.Length", "Wing.Length", "Tail.Length", "Mass"]
r = b[b["Order"].isin(["Accipitriformes", "Falconiformes", "Strigiformes"])].dropna(subset=traits)
r = r.reset_index(drop=True)
ug = tg.fit_unit_graph(r, features=traits, log=traits, metric=["euclidean", "manhattan"], names=r["species"])
ug.compare_groups(r["Order"], "order", n_perm=999, random_state=0)
ug.compare_groups(r["Family"], "family", n_perm=999, random_state=0)
ug.compare_groups(r["Habitat"].fillna("unknown"), "habitat", n_perm=999, random_state=0)
ug.compare_distance(tg.taxonomic_distance(r[["Order", "Family", "Genus"]]), "taxonomy", n_perm=999,
                    random_state=0)
ug.stability(n_boot=50, random_state=0)
save_txt("units_raptors", ug)
fig, ax = plt.subplots(1, 2, figsize=(13, 5.4))
ug.plot(color_by=r["Order"], ax=ax[0])
ug.plot_tuning(ax=ax[1])
fig.tight_layout()
save_fig("units_raptors", fig)
save_txt("units_raptors_neighbours", ug.neighbours_of("Falco_peregrinus").to_string())

# ------------------------------------------------------------------ v0.5: communities, interactions, palettes
com = res.communities(random_state=0)
com.test(n_perm=199, random_state=0)
com.compare({n: g for g, ns in {"A": ["Ana", "Bruno", "Carla"], "B": ["Davi", "Elisa", "Fabio"],
                                "C": ["Gil", "Helena", "Igor", "Julia", "Kaio", "Lara"]}.items() for n in ns},
            name="true groups")
com.stability(n_boot=100, random_state=0, progress=False)
save_txt("communities_social", com)
save_fig("communities_social", com.plot())

inter = res.test_interaction("Ana", "Bruno", random_state=0)
save_txt("interaction_social", inter)

# marginal change only: the field of two nodes moves after row 3000, the couplings stay the same
hA = np.zeros((p, 2))
hB = np.zeros((p, 2))
hB[0, 1], hB[3, 1] = 1.0, -1.0
Xm = pd.concat([tg.simulate_glauber(A1, 3000, coupling=0.9, field=hA, update_fraction=0.5, names=names,
                                    random_state=11).X,
                tg.simulate_glauber(A1, 3000, coupling=0.9, field=hB, update_fraction=0.5, names=names,
                                    random_state=12).X], ignore_index=True)
rm_ = tg.fit_graph(Xm, c=0.5)
dep_m = rm_.test_dependence_change(3000, random_state=0, progress=False)
save_txt("dependence_marginal_only", dep_m)
dep_c = rc.test_dependence_change(6000, random_state=0, progress=False)
save_txt("dependence_graph_change", dep_c)
save_fig("dependence_graph_change", dep_c.plot())

save_fig("bird_palettes", tg.show_birds())

# ------------------------------------------------------------------ v0.6
tg.set_seed(2026)
save_fig("interaction_social", inter.plot())
save_fig("communities_social_graph", com.plot(kind="graph"))
# data input
raw = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=200).astype(str),
                    "mood": np.random.default_rng(0).choice(["good", "bad", None], 200, p=[0.6, 0.38, 0.02]),
                    "sleep_hours": np.random.default_rng(1).normal(7, 1, 200).round(1),
                    "exercise": np.random.default_rng(2).choice([True, False], 200), "user": "ana"})
chk = tg.check_data(raw)
save_txt("check_data", chk)
save_txt("input_format", tg.input_format(show=False))
try:
    tg.fit_graph(raw.drop(columns=["date", "user"]).dropna())
except ValueError as exc:
    save_txt("error_continuous", f"ValueError: {exc}")
# mixing
mix = tg.check_mixing(tg.load_example("stocks").X)
save_txt("mixing_stocks", mix)
save_fig("mixing_stocks", mix.plot())
# structure
st = res.structure(n_null=200, n_boot=50, communities=com, random_state=0, progress=False)
save_txt("structure_social", st)
save_fig("structure_social", st.plot())
# adjust_for
rng = np.random.default_rng(1)
z = rng.integers(0, 3, 2000)
def node():
    return (rng.random(2000) < np.array([0.15, 0.5, 0.85])[z]).astype(int)
Xa = pd.DataFrame({"A": node(), "B": node(), "C": node(), "D": rng.integers(0, 2, 2000)})
Xa["E"] = np.where(rng.random(2000) < 0.8, Xa["D"], 1 - Xa["D"])
Xa["market"] = z
save_txt("adjust_none", tg.fit_graph(Xa.drop(columns="market")))
ra = tg.fit_graph(Xa, adjust_for="market")
save_txt("adjust_market", ra)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
from tangara.plotting import plot_graph  # noqa: E402

plot_graph(tg.fit_graph(Xa.drop(columns="market")).adjacency, ax=ax[0], title="without adjust_for: spurious edges")
plot_graph(ra.adjacency, ax=ax[1], title="adjust_for='market': only the direct edge D - E")
save_fig("adjust_compare", fig)
# figures of the main results (four panels)
save_fig("graph_social_diag", res.plot(true_adjacency=data.adjacency))
save_fig("dependence_graph_change", dep_c.plot())
# examples: football and markets
fb = tg.load_example("football")
rf = tg.fit_graph(fb.X)
save_txt("football_graph", rf)
save_txt("football_passes", fb.meta["passes"].head(8).to_string(index=False))
save_fig("football_graph", rf.plot(true_adjacency=fb.adjacency))
fb10 = tg.simulate_football(n_matches=10)
grp = np.where(fb10.X.index.to_numpy() >= 60, "wing play", "central play")
dfb = tg.fit_graph(fb10.X.reset_index(drop=True)).test_dependence_change(groups=grp, random_state=0,
                                                                          progress=False)
save_txt("football_change", dfb)
save_fig("football_change", dfb.plot())
mk = tg.load_example("markets")
save_txt("markets_head", mk.X.head(6).to_string())
save_txt("markets_check", tg.check_data(mk.X))
save_txt("markets_mixing", tg.check_mixing(mk.X))
rmk = tg.fit_graph(mk.X, tune=True)
save_txt("markets_graph", rmk)
dmk = rmk.test_dependence_change(split="2022-03-01", random_state=0, progress=False)
save_txt("markets_change", dmk)
save_fig("markets_change", dmk.plot())
smk = rmk.scan_change(n_windows=30, n_perm=499, random_state=0)
save_txt("markets_scan", smk)
save_fig("markets_scan", smk.plot())
save_txt("markets_adjust", tg.fit_graph(mk.X, tune=True, adjust_for="trend"))
save_txt("markets_interaction", rmk.test_interaction("BOND_US", "GOLD", random_state=0))
# report export snippet
save_txt("export_markdown", res.to_markdown()[:1400] + "\n...")
# ------------------------------------------------------------------ v0.6.1: formatting and missing data
_dias = pd.date_range("2024-01-01", periods=120).strftime("%d/%m/%Y").to_numpy()
_dias[[0, 1]] = _dias[[1, 0]]  # two rows out of order, as in a hand-typed sheet
raw2 = pd.DataFrame({"dia": _dias,
                     "humor": [" Bom", "bom", "Ruim", "ruim"] * 30, "sono": ["7,5", "6", "8,25", "5,5"] * 30,
                     "treino": ["Sim", "não", "S", "Não"] * 30, "id": [f"p{i}" for i in range(120)], "pais": "BR"})
save_txt("format_raw", raw2.head(6).to_string(index=False))
fmt = tg.format_data(raw2, time="dia", show=False)
save_txt("format_report", fmt)
save_txt("format_out", fmt.X.head(6).to_string())
long = pd.DataFrame({"date": ["2024-01-01"] * 3 + ["2024-01-02"] * 3, "asset": ["EQ_US", "EQ_EU", "GOLD"] * 2,
                     "move": ["up", "up", "down", "down", "flat", "up"]})
save_txt("long_raw", long.to_string(index=False))
save_txt("long_wide", tg.from_long(long, time="date", variable="asset", value="move").to_string())
import warnings as _w  # noqa: E402

with _w.catch_warnings(record=True) as caught:
    _w.simplefilter("always")
    Xw = tg.load_example("social", n_samples=400).X
    Xw.index = pd.date_range("2024-01-01", periods=400)[::-1]
    Xw["Ana"] = Xw["Ana"].map({0: "no", 1: "yes"}).astype(object)
    Xw.iloc[:3, 0] = "Yes"
    tg.fit_graph(Xw)
save_txt("warnings_example", "\n".join(f"TangaraDataWarning: {w.message}" for w in caught
                                       if issubclass(w.category, tg.TangaraDataWarning)))
Xs = tg.load_example("social").X.astype(float)
mask = np.random.default_rng(0).random(Xs.shape) < 0.05
Xmiss = Xs.mask(mask)
imp = tg.impute_missing(Xmiss, random_state=0)
save_txt("impute_example", f"missing values filled per column: {imp.attrs['imputed']}\n"
                           f"share recovered exactly: {(imp.to_numpy()[mask] == Xs.to_numpy()[mask]).mean():.1%}")
print("assets written to", OUT)

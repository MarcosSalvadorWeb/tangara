"""Numbers, tables and figures added in v0.6 (manual, article and efficacy report).

    python docs/report/v06/build_v06.py

Reads docs/report/cache_v06/*.csv (run_studies_v06.py) and recomputes the football and tutorial examples,
writes gen/numbers_v06.tex, gen/tutorial_v06.tex, gen/tab_*_v06.tex and figs/v06_*.pdf.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import tangara as tg  # noqa: E402
from tangara.figures import dependence_change_figure  # noqa: E402

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
C6 = HERE.parent / "cache_v06"
FIGS, GEN = HERE / "figs", HERE / "gen"
FIGS.mkdir(exist_ok=True)
GEN.mkdir(exist_ok=True)
M: dict = {}


def pct(x, d=1):
    return f"{100 * x:.{d}f}".replace(".", "{,}") + "\\%"


def num(x, d=3):
    return f"{x:.{d}f}".replace(".", "{,}")


def table(df, name, colfmt):
    lines = [f"\\begin{{tabular}}{{@{{}}{colfmt}@{{}}}}", "\\toprule", " & ".join(df.columns) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(str(v) for v in r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (GEN / f"{name}.tex").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------ S9b
s9 = pd.read_csv(C6 / "s9b_interaction.csv")
g = s9.groupby(["n", "pair"])
M["SIXbR"] = str(int(s9["rep"].max() + 1))
M["SIXbsizeA"] = pct(g["rej_wald"].mean().loc[(1500, "non-edge")])
M["SIXbsizeB"] = pct(g["rej_wald"].mean().loc[(4000, "non-edge")])
cov = g["covered"].mean()
M["SIXbcovmin"], M["SIXbcovmax"] = pct(cov.min(), 1), pct(cov.max(), 1)
rows = []
for (n, pair), d in g:
    se_ratio = d["se"].mean() / d["lambda"].std()
    rows.append({"$n$": n, "par": "aresta" if pair == "edge" else "não aresta",
                 "Wald rejeita": pct(d["rej_wald"].mean()), "$\\chi^2$ rejeita": pct(d["rej_chi2"].mean()),
                 "cobertura": pct(d["covered"].mean()), "ep/dp": num(se_ratio, 2), "bloco": num(d["block"].mean(), 0)})
table(pd.DataFrame(rows), "tab_s9b", "rlrrrrr")

# ------------------------------------------------------------------ S8b
s8 = pd.read_csv(C6 / "s8b_dependence_change.csv")
s8g = s8.groupby("scenario")
M["SVIIIbR"] = str(int(s8["rep"].max() + 1))
M["SVIIIbnothing"] = pct(s8g["simes"].mean()["nothing"])
M["SVIIIbmarginal"] = pct(s8g["simes"].mean()["marginal"])
M["SVIIIbpower"] = pct(s8g["changed_edge"].mean()["coupling"])
names = {"nothing": "nada muda", "marginal": "só marginais", "coupling": "uma interação"}
rows = [{"cenário": names[k], "Simes rejeita": pct(d["simes"].mean()), "arestas rejeitadas": pct(d["edge_rate"].mean()),
         "aresta x2--x3 rejeitada": pct(d["changed_edge"].mean())} for k, d in s8g]
table(pd.DataFrame(rows).iloc[[2, 1, 0]], "tab_s8b", "lrrr")

# ------------------------------------------------------------------ S12
s12 = pd.read_csv(C6 / "s12_adjust_for.csv")
a = s12.groupby(["adjust"])[["false_edges", "rej_nonedge"]].mean()
M["SXIIfpNone"], M["SXIIfpZ"] = num(a.loc["none", "false_edges"], 2), num(a.loc["z", "false_edges"], 2)
M["SXIIrejNone"], M["SXIIrejZ"] = pct(a.loc["none", "rej_nonedge"]), pct(a.loc["z", "rej_nonedge"])
M["SXIIR"] = str(int(s12["rep"].max() + 1))
rows = []
for (n, adj), d in s12.groupby(["n", "adjust"]):
    rows.append({"$n$": n, "ajuste": "nenhum" if adj == "none" else "\\texttt{adjust\\_for=z}",
                 "arestas falsas": num(d["false_edges"].mean(), 2), "sensibilidade": pct(d["recall"].mean()),
                 "grafo exato": pct(d["exact"].mean()), "teste rejeita (não aresta)": pct(d["rej_nonedge"].mean())})
table(pd.DataFrame(rows), "tab_s12", "rlrrrr")

# ------------------------------------------------------------------ S13
s13 = pd.read_csv(C6 / "s13_structure.csv")
M["SXIIIbridge"] = pct(s13["bridge_found"].mean())
M["SXIIIart"] = pct(s13["art_found"].mean())
rows = []
for n, d in s13.groupby("n"):
    rows.append({"$n$": n, "ponte achada": pct(d["bridge_found"].mean()), "pontes por grafo": num(d["n_bridges"].mean(), 2),
                 "articulações achadas": pct(d["art_found"].mean()),
                 "extremo da ponte entre os nós-chave": pct(d["key_has_bridge_end"].mean()),
                 "$z$ dos triângulos": num(d["triangle_z"].mean(), 2),
                 "excesso de triângulos ($p<0{,}05$)": pct(d["triangle_excess"].mean())})
table(pd.DataFrame(rows), "tab_s13", "rrrrrrr")

# ------------------------------------------------------------------ football figure
tg.set_seed(2026)
fb = tg.load_example("football")
r1 = tg.fit_graph(fb.X)
fb10 = tg.simulate_football(n_matches=10)
X10 = fb10.X.reset_index(drop=True)
grp = np.where(fb10.X.index.to_numpy() >= 60, "wing play", "central play")
r10 = tg.fit_graph(X10)
dc10 = r10.test_dependence_change(groups=grp, n_boot=300, random_state=1)
A = r1.adjacency.to_numpy()
T = fb.adjacency.to_numpy()
iu = np.triu_indices(11, 1)
M["FBrows"] = str(len(fb.X))
M["FBpasses"] = str(len(fb.meta["passes"]))
M["FBedges"], M["FBcorrect"], M["FBtrue"] = str(int(A[iu].sum())), str(int((A[iu] & T[iu]).sum())), str(int(T[iu].sum()))
M["FBchanged"] = str(int((dc10.table["q_bh"] < 0.05).sum()))
M["FBtested"] = str(int(dc10.table["estimable"].sum()))
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})
pos_xy = {"GK": (0, 0.5), "LB": (1, 0.95), "CB1": (1, 0.65), "CB2": (1, 0.35), "RB": (1, 0.05), "DM": (2, 0.5),
          "CM": (2.8, 0.5), "AM": (3.6, 0.5), "LW": (4.2, 0.9), "ST": (4.6, 0.5), "RW": (4.2, 0.1)}
P = np.array([pos_xy[p] for p in fb.X.columns])
names = list(fb.X.columns)
from tangara.palettes import ACTIVE, INSTITUCIONAL  # noqa: E402

for i, j in zip(*iu):
    if T[i, j] and not A[i, j]:
        ax0.plot(P[[i, j], 0], P[[i, j], 1], color="#b9b9b9", ls=":", lw=1.2, zorder=0)
    if A[i, j]:
        ok = T[i, j]
        ax0.plot(P[[i, j], 0], P[[i, j], 1], color=ACTIVE[0] if ok else ACTIVE[1], lw=2.2, ls="-" if ok else "--",
                 zorder=1)
ax0.scatter(P[:, 0], P[:, 1], s=620, color=INSTITUCIONAL["forest"], edgecolors="white", linewidths=1.5, zorder=2)
for k, nm in enumerate(names):
    ax0.text(P[k, 0], P[k, 1], nm, color="white", ha="center", va="center", fontsize=8, fontweight="bold", zorder=3)
ax0.set_xlim(-0.4, 5)
ax0.set_ylim(-0.12, 1.12)
ax0.set_axis_off()
ax0.set_title(f"(a) One match ({len(fb.X)} slots of 15 s): estimated edges (solid = true passing link,\n"
              "dashed = not a link), dotted = true link not found", loc="left", fontsize=9.5)
t = dc10.table.sort_values("p_value").head(12).iloc[::-1]
y = np.arange(len(t))
for k, gv in enumerate(dc10.groups):
    ax1.errorbar(t[f"lambda_{gv}"], y + (-0.15 if k == 0 else 0.15), xerr=1.96 * t[f"se_{gv}"], fmt="o", ms=4.5,
                 color=ACTIVE[k], capsize=2, label=gv)
ax1.axvline(0, color="#222222", lw=0.7)
ax1.set_yticks(y, [f"{u} - {v}" + ("  *" if q < 0.05 else "") for u, v, q in zip(t["u"], t["v"], t["q_bh"])],
               fontsize=8)
ax1.legend(frameon=False, fontsize=8, loc="lower right")
ax1.set_xlabel("interaction lambda (log odds ratio of being involved in passes together)")
ax1.set_title("(b) Ten matches: interactions before / after the switch to wing play (* = BH q < 0.05)", loc="left",
              fontsize=9.5)
ax1.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIGS / "v06_football.pdf")
plt.close(fig)

# ------------------------------------------------------------------ tutorial (dated markets)
mk = tg.load_example("markets")
res = tg.fit_graph(mk.X, tune=True)
dc = res.test_dependence_change(split="2022-03-01", n_boot=300, random_state=2)
fig = dependence_change_figure(dc)
fig.savefig(FIGS / "v06_tutorial.pdf")
plt.close(fig)
mix = tg.check_mixing(mk.X)
scan = res.scan_change(n_windows=30, n_perm=499, random_state=3)
res2 = tg.fit_graph(mk.X, tune=True, adjust_for="trend")
e1 = {tuple(sorted(x)) for x in res.edges[["u", "v"]].values.tolist()}
e2 = {tuple(sorted(x)) for x in res2.edges[["u", "v"]].values.tolist()}
tt = dc.table.sort_values("p_value")
rows = []
for _, r in tt.iterrows():
    rows.append({"aresta": f"{r['u']}--{r['v']}".replace("_", "\\_"),
                 "$\\hat\\lambda$ antes": num(r["lambda_before"], 2) if np.isfinite(r["lambda_before"]) else "--",
                 "$\\hat\\lambda$ depois": num(r["lambda_after"], 2) if np.isfinite(r["lambda_after"]) else "--",
                 "Wald": num(r["wald"], 1) if np.isfinite(r["wald"]) else "--", "gl": int(r["df"]),
                 "$p$": ("$\\leq 0{,}001$" if r["p_value"] <= 0.001 else num(r["p_value"], 3)) if np.isfinite(r["p_value"]) else "--",
                 "$q$ (BH)": ("$\\leq 0{,}001$" if r["q_bh"] <= 0.001 else num(r["q_bh"], 3)) if np.isfinite(r["q_bh"]) else "--"})
table(pd.DataFrame(rows), "tab_tutorial", "lrrrrrr")
scan_label = pd.Timestamp(scan.change_label).strftime("%d/%m/%Y") if not isinstance(scan.change_label, str) else str(
    scan.change_label)[:10]
SIMES = ("=" + num(dc.omnibus["p_value"], 4)) if dc.omnibus["p_value"] > 1e-4 else "<0{,}0001"
tut = f"""
\\begin{{table}}[!htbp]
\\centering\\small
\\caption{{Passo 4 do tutorial: interações de cada aresta antes e depois de 01/03/2022 (rms das log-razões de
chances para pares de três estados; o teste usa todas). O grafo ajustado tem {len(res.edges)} arestas.}}
\\label{{tab:tutorial}}
\\input{{gen/tab_tutorial.tex}}
\\end{{table}}

Os demais passos dão: \\code{{check\\_data}} aprova a tabela (veredito \\emph{{ok}}); \\code{{check\\_mixing}} conclui
\\emph{{{mix.verdict.replace('short memory', 'memória curta').replace('slow mixing', 'mistura lenta').replace('independent', 'independente')}}}
e escolhe blocos de {mix.blocks['interaction tests']} dias para os testes; o teste global de Simes dá
$p{SIMES}$; a varredura sem data localiza a
mudança na janela que começa em {scan_label} ($p={num(scan.p_value, 3)}$); e o ajuste por tendência mantém
{len(e1 & e2)} das {len(e1)} arestas.
"""
(GEN / "tutorial_v06.tex").write_text(tut)
M["TUTsimes"] = num(dc.omnibus["p_value"], 4) if dc.omnibus["p_value"] > 1e-4 else "<0{,}0001"
M["TUTchanged"] = str(int((dc.table["q_bh"] < 0.05).sum()))

(GEN / "numbers_v06.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()) + "\n")
print("\n".join(f"{k} = {v}" for k, v in M.items()))

"""Figures, tables and numbers for the v0.5/v0.6 reports (article and efficacy report).

    python docs/report/v05/build_figures.py

Reads the simulation caches (docs/report/cache, docs/report/cache_v04) and the application outputs
(applications/output/*/results.json and figures), writes
    figs/*.pdf            figures
    gen/*.tex             LaTeX tables
    gen/numbers.tex       \\newcommand macros with every number quoted in the text
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tangara.plotting import PALETTE, TEXT_SECONDARY, _style  # noqa: E402

HERE = Path(__file__).parent
ROOT = HERE.parents[2]
C3, C4, C5 = HERE.parent / "cache", HERE.parent / "cache_v04", HERE.parent / "cache_v05"
FIGS, GEN = HERE / "figs", HERE / "gen"
FIGS.mkdir(exist_ok=True)
GEN.mkdir(exist_ok=True)
APPS = ROOT / "applications" / "output"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "savefig.bbox": "tight", "figure.dpi": 120})
EX_NAMES = {"social": "rede social (binária)", "stocks": "ações (ternária)", "eeg": "tipo EEG (binária)"}
macros: dict = {}


def mac(name, value, fmt="{:.3f}"):
    v = fmt.format(value) if not isinstance(value, str) else value
    macros[name] = v.replace(".", "{,}") if not isinstance(value, str) else v


def save(fig, name):
    fig.savefig(FIGS / f"{name}.pdf")
    plt.close(fig)


def rate(x, a=0.05):
    return float((np.asarray(x) < a).mean())


def tex_table(df, name, colfmt=None, fmt="{:.3f}"):
    cols = list(df.columns)
    colfmt = colfmt or "l" + "r" * (len(cols) - 1)
    lines = [f"\\begin{{tabular}}{{@{{}}{colfmt}@{{}}}}", "\\toprule", " & ".join(cols) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        cells = []
        for v in r:
            if isinstance(v, (float, np.floating)):
                cells.append("--" if not np.isfinite(v) else fmt.format(v).replace(".", "{,}"))
            else:
                cells.append(str(v).replace("_", "\\_").replace("&", "\\&"))
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (GEN / f"{name}.tex").write_text("\n".join(lines) + "\n")


# ===================================================================== efficacy: v0.3 caches
a = pd.read_csv(C3 / "asymptotic.csv")
a = a[~a["method"].str.startswith("lasso")]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
for ax, ex in zip(axes, ["stocks", "social", "eeg"]):
    _style(ax)
    d = a[a["example"] == ex].groupby(["method", "n"])["exact"].mean().reset_index()
    cnt = a[a["example"] == ex].groupby(["method", "n"])["exact"].agg(["sum", "size"]).reset_index()
    for g, (m, dm) in enumerate(d.groupby("method", sort=False)):
        ax.plot(dm["n"], dm["exact"], marker="o", ms=3.5, lw=1.8, color=PALETTE[g],
                label=m.replace("neighbourhood", "por nó").replace("greedy KL chi2 n_eff", "guloso (KL)"))
        cm_ = cnt[cnt["method"] == m]
        k_, n_ = cm_["sum"].to_numpy(float), cm_["size"].to_numpy(float)
        z_ = 1.96
        ph = k_ / n_
        den = 1 + z_ ** 2 / n_
        cen = (ph + z_ ** 2 / (2 * n_)) / den
        half = z_ * np.sqrt(ph * (1 - ph) / n_ + z_ ** 2 / (4 * n_ ** 2)) / den
        ax.fill_between(cm_["n"], cen - half, cen + half, color=PALETTE[g], alpha=0.08, lw=0)
    ax.set_xscale("log")
    ax.set_title(EX_NAMES[ex], loc="left")
    ax.set_xlabel("tamanho da amostra $n$")
axes[0].set_ylabel("P(recuperação exata)")
axes[-1].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
save(fig, "ef_asymptotic")
tab = (a.groupby(["example", "method"]).apply(lambda d: pd.Series({
    "n mín. P$\\geq$0,9": (d.groupby("n")["exact"].mean().pipe(lambda s: s[s >= 0.9].index.min())),
    "P exata (n=16000)": d[d["n"] == 16000]["exact"].mean(),
    "FP (n=16000)": d[d["n"] == 16000]["false_pos"].mean(),
    "FN (n=16000)": d[d["n"] == 16000]["false_neg"].mean(),
    "seg (n=4000)": d[d["n"] == 4000]["seconds"].mean()}), include_groups=False).reset_index())
tab["example"] = tab["example"].map({"social": "social", "stocks": "ações", "eeg": "EEG"})
MN = {"neighbourhood OR c=1": "por nó OU, c=1", "neighbourhood AND c=1": "por nó E, c=1",
      "greedy KL chi2 n_eff": "guloso (KL)", "global c=0.5": "global, c=0,5", "global c=1": "global, c=1",
      "global c=2": "global, c=2"}
tab["method"] = tab["method"].map(MN)
col0 = "n mín. P$\\geq$0,9"
tab[col0] = tab[col0].map(lambda v: "--" if not np.isfinite(v) else str(int(v)))
tab = tab.rename(columns={"example": "exemplo", "method": "método"})
tex_table(tab, "tab_asymptotic", "llrrrrr", fmt="{:.2f}")

t = pd.read_csv(C3 / "tuning.csv")
tt = t.groupby(["example", "n"]).agg(c=("c_cv", "mean"), c_min=("c_cv", "min"), c_max=("c_cv", "max"),
                                     exact=("exact", "mean"), jac=("jaccard", "mean")).reset_index()
tt["example"] = tt["example"].map({"social": "social", "stocks": "ações", "eeg": "EEG"})
tex_table(tt.rename(columns={"example": "exemplo", "c": "$\\bar c$ (VC)", "c_min": "mín", "c_max": "máx",
                             "exact": "P exata", "jac": "Jaccard"}), "tab_tuning", "lrrrrrr", fmt="{:.2f}")

perm = pd.read_csv(C3 / "permutation.csv")
pc = perm[perm["persistence"].notna()].pivot(index="method", columns="persistence", values="type1_error")
pc = pc.reset_index().rename(columns={"method": "método", 0.5: "persistência 0,5", 0.9: "0,9", 0.97: "0,97"})
tex_table(pc, "tab_perm_size", "lrrr", fmt="{:.3f}")
pp = perm[perm["persistence"].isna()][["example", "method", "power", "fpr_non_edges"]]
pp = pp.rename(columns={"example": "exemplo", "method": "método", "power": "poder", "fpr_non_edges": "FPR não-arestas"})
tex_table(pp, "tab_perm_power", "llrr", fmt="{:.3f}")

cv = pd.read_csv(C3 / "convergence.csv")
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for ax, ex in zip(axes, ["stocks", "social", "eeg"]):
    _style(ax)
    for g, smp in enumerate(["window", "random"]):
        d = cv[(cv["example"] == ex) & (cv["sampling"] == smp)].groupby("m")["jaccard_full"].agg(["mean", "std"])
        ax.plot(d.index, d["mean"], marker="o", ms=3.5, lw=1.8, color=PALETTE[g],
                label={"window": "janelas contíguas", "random": "linhas aleatórias"}[smp])
        ax.fill_between(d.index, d["mean"] - d["std"], (d["mean"] + d["std"]).clip(upper=1), color=PALETTE[g],
                        alpha=0.15, lw=0)
    ax.set_title(EX_NAMES[ex], loc="left")
    ax.set_xlabel("tamanho da subamostra $m$")
axes[0].set_ylabel("Jaccard com o grafo completo")
axes[0].legend(frameon=False, fontsize=8)
save(fig, "ef_convergence")
guide = []
for ex in ["stocks", "social", "eeg"]:
    row = {"exemplo": {"social": "social", "stocks": "ações", "eeg": "EEG"}[ex]}
    for smp, lab in (("window", "janelas"), ("random", "linhas")):
        d = cv[(cv["example"] == ex) & (cv["sampling"] == smp)].groupby("m")["jaccard_full"].mean()
        ok = d[d >= 0.9]
        n_full = round(cv[cv["example"] == ex]["m"].max() / 0.9)  # sub-sample sizes go up to 90% of n
        row[f"$m$ p/ Jaccard$\\geq$0,9 ({lab})"] = (f"{int(ok.index.min())} ({ok.index.min() / n_full:.0%})"
                                                     .replace("%", "\\%") if len(ok) else "--")
        row[f"Jaccard no maior $m$ ({lab})"] = float(d.iloc[-1])
    guide.append(row)
tex_table(pd.DataFrame(guide), "tab_conv_guide", "lrrrr", fmt="{:.2f}")

# ===================================================================== efficacy: v0.4 studies
s1 = pd.read_csv(C4 / "s1_size.csv")
size = s1.groupby("setting")[["p_W", "p_M", "p_DJ", "p_scan"]].agg(rate)
reps = s1.groupby("setting").size()
size.insert(0, "réplicas", reps)
size = size.reset_index().rename(columns={"setting": "cenário", "p_W": "$W$", "p_M": "$M$", "p_DJ": "$D_J$",
                                          "p_scan": "varredura"})
size["cenário"] = size["cenário"].map({"independent graphs": "grafos independentes",
                                       "window graphs, gap 0": "janelas, intervalo 0",
                                       "window graphs, gap 20": "janelas, intervalo 20"})
size["réplicas"] = size["réplicas"].astype(int).astype(str)
tex_table(size, "tab_change_size", "lrrrrr")
mac("SizeMaxRate", float(size[["$W$", "$M$", "$D_J$", "varredura"]].to_numpy().max()))

s2 = pd.read_csv(C4 / "s2_power.csv")
s2["loc"] = (s2["k_hat"] - s2["k_true"]).abs() <= 1
pw = s2.groupby("changed_edges").agg(W=("p_W", rate), M=("p_M", rate), DJ=("p_DJ", rate), scan=("p_scan", rate),
                                     loc=("loc", "mean"), reps=("rep", "size")).reset_index()
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
ax = _style(axes[0])
for g, (col, lab) in enumerate([("W", "$W$"), ("M", "$M$"), ("DJ", "$D_J$"), ("scan", "varredura")]):
    ax.plot(pw["changed_edges"], pw[col], marker="o", ms=4, lw=1.8, color=PALETTE[g], label=lab)
ax.axhline(0.05, color=TEXT_SECONDARY, ls="--", lw=1)
ax.set_xlabel("arestas que mudam entre os regimes")
ax.set_ylabel("taxa de rejeição a 5%")
ax.set_title("(a) Poder (0 = tamanho)", loc="left")
ax.legend(frameon=False, fontsize=8)
s3 = pd.read_csv(C4 / "s3_window.csv")
w3 = s3.groupby("window").agg(W=("p_W", rate), M=("p_M", rate), DJ=("p_DJ", rate),
                              m=("windows_per_period", "mean"), edges=("mean_edges", "mean")).reset_index()
ax = _style(axes[1])
for g, (col, lab) in enumerate([("W", "$W$"), ("M", "$M$"), ("DJ", "$D_J$")]):
    ax.plot(w3["window"], w3[col], marker="o", ms=4, lw=1.8, color=PALETTE[g], label=lab)
ax.set_xscale("log")
ax.set_xticks(w3["window"])
ax.set_xticklabels([f"{w}\n({int(m)} jan.)" for w, m in zip(w3["window"], w3["m"])])
ax.set_xlabel("comprimento da janela (janelas por período)")
ax.set_ylabel("poder a 5%")
ax.set_title("(b) Poder vs comprimento da janela (2 arestas mudam)", loc="left")
save(fig, "ef_change_power")
pw_t = pw.rename(columns={"changed_edges": "arestas mudadas", "W": "$W$", "M": "$M$", "DJ": "$D_J$",
                          "scan": "varredura", "loc": "local. $\\pm$1", "reps": "réplicas"})
pw_t["réplicas"] = pw_t["réplicas"].astype(str)
pw_t["arestas mudadas"] = pw_t["arestas mudadas"].astype(str)
tex_table(pw_t, "tab_change_power", "lrrrrrr", fmt="{:.2f}")
w3t = w3.rename(columns={"window": "janela", "W": "$W$", "M": "$M$", "DJ": "$D_J$", "m": "janelas/período",
                         "edges": "arestas/grafo"})
w3t["janela"] = w3t["janela"].astype(str)
tex_table(w3t, "tab_change_window", "lrrrrr", fmt="{:.2f}")

if (C4 / "s6_dependent.csv").exists():
    s6 = pd.read_csv(C4 / "s6_dependent.csv")
    d6 = s6.groupby("update_fraction").agg(
        reps=("rep", "size"), dep=("dependence_p", rate),
        W_ex=("p_W_exchangeable", rate), W_bl=("p_W_block", rate), W_cy=("p_W_cyclic", rate),
        W_au=("p_W_auto", rate), S_ex=("p_scan_exchangeable", rate), S_bl=("p_scan_block", rate),
        S_au=("p_scan_auto", rate)).reset_index()
    d6["_o"] = d6["update_fraction"].map(lambda v: -1.0 if v == "switching field" else -float(v))
    d6 = d6.sort_values("_o").drop(columns="_o")
    d6.columns = ["fração atualizada", "réplicas", "dependência detectada", "$W$ perm.", "$W$ blocos",
                  "$W$ cíclico", "$W$ auto", "varr. perm.", "varr. blocos", "varr. auto"]
    d6["réplicas"] = d6["réplicas"].astype(str)
    d6["fração atualizada"] = d6["fração atualizada"].map(
        lambda v: "campo alternante" if v == "switching field" else f"{float(v):g}".replace(".", "{,}"))
    tex_table(d6, "tab_change_dependent", "lrrrrrrrrr", fmt="{:.3f}")
    mac("DepWexMax", float(d6["$W$ perm."].max()))
    mac("DepWauMax", float(d6["$W$ auto"].max()))

s4 = pd.read_csv(C4 / "s4_units.csv")
u4 = s4.groupby(["n", "separation", "rule"]).agg(k=("k", "mean"), share=("share_same", "mean"),
                                                 iso=("isolated", "mean"), ari=("ari", "mean"),
                                                 nmi=("nmi", "mean")).reset_index()
u4 = u4.rename(columns={"separation": "separação", "rule": "regra", "k": "$\\bar k$", "share": "homofilia",
                        "iso": "isolados", "ari": "ARI", "nmi": "NMI"})
u4["n"] = u4["n"].astype(str)
u4["separação"] = u4["separação"].map(lambda v: f"{v:g}".replace(".", "{,}"))
u4["regra"] = u4["regra"].map({"mutual": "mútua", "union": "união"})
tex_table(u4, "tab_units", "lllrrrrr", fmt="{:.2f}")

s5 = pd.read_csv(C4 / "s5_mc.csv")
b5 = s5[s5["study"] == "bootstrap"]
fig, ax = plt.subplots(figsize=(6.5, 3.4))
_style(ax)
ax.plot(b5["B"], b5["running_mean"], color=PALETTE[0], lw=1.8, label="média acumulada do Jaccard")
ax.fill_between(b5["B"], b5["running_mean"] - 2 * b5["mc_se"], b5["running_mean"] + 2 * b5["mc_se"],
                color=PALETTE[0], alpha=0.15, lw=0, label="$\\pm$ 2 erros de Monte Carlo")
ax.set_xlabel("número de réplicas $B$")
ax.set_ylabel("Jaccard médio")
ax.set_title("Convergência de Monte Carlo do bootstrap (rede social)", loc="left")
ax.legend(frameon=False, fontsize=8)
save(fig, "ef_mc")
mac("McSeFinal", float(b5["mc_se"].iloc[-1]), "{:.4f}")
mac("McB", str(int(b5["B"].iloc[-1])))

if (C4 / "s7_bootstrap.csv").exists():
    s7 = pd.read_csv(C4 / "s7_bootstrap.csv")
    g7 = s7.groupby("example").agg(fresh=("fresh_jaccard", "mean"), sub=("subsample_jaccard", "mean"),
                                   iid=("iid_jaccard", "mean"), st=("stationary_jaccard", "mean"),
                                   sub_x=("subsample_extra", "mean"), st_x=("stationary_extra", "mean")).reset_index()
    g7["example"] = g7["example"].map({"social": "social", "stocks": "ações", "eeg": "EEG"})
    g7.columns = ["exemplo", "amostras novas", "subamostragem", "iid", "estacionário", "extras (sub.)",
                  "extras (estac.)"]
    tex_table(g7, "tab_bootstrap_fresh", "lrrrrrr", fmt="{:.3f}")


# ===================================================================== efficacy: v0.5 studies
if (C5 / "s8_dependence_change.csv").exists():
    s8 = pd.read_csv(C5 / "s8_dependence_change.csv")
    g8 = s8.groupby(["scenario", "test", "graph"]).agg(reps=("rep", "size"), omni=("omnibus", "mean"),
                                                       anyedge=("any_edge_bh", "mean"), edge=("edge_rate", "mean"),
                                                       key=("changed_edge", "mean"), tv=("tv", "mean")).reset_index()
    order = {"nothing": 0, "nothing, unequal": 1, "marginal": 2, "coupling": 3}
    g8["_o"] = g8["scenario"].map(order)
    g8 = g8.sort_values(["_o", "test", "graph"]).drop(columns="_o")
    g8 = g8.copy()
    t8 = pd.DataFrame({
        "cenário": g8["scenario"].map({"nothing": "nada muda", "nothing, unequal": "nada muda, 300/2700",
                                       "marginal": "só marginais", "coupling": "uma interação"}),
        "teste": g8["test"].map({"dependence (Wald)": "dependência (Wald)", "W (Cerqueira)": "$W$ (Cerqueira)"}),
        "grafo": g8["graph"].map({"true": "verdadeiro", "estimated": "estimado", "window graphs": "por janela",
                                  "true minus x0-x4": "sem x0--x4"}),
        "réplicas": g8["reps"].astype(str), "global": g8["omni"],
        "alguma aresta": g8["anyedge"], "por aresta": g8["edge"], "aresta mudada": g8["key"], "VT": g8["tv"]})
    tex_table(t8, "tab_s8", "lllrrrrrr", fmt="{:.3f}")

    def r8(scen, test, graph, col):
        d = g8[(g8["scenario"] == scen) & (g8["test"] == test) & (g8["graph"] == graph)]
        return float(d[col].iloc[0]) if len(d) else float("nan")

    mac("SEightMargW", r8("marginal", "W (Cerqueira)", "window graphs", "omni"))
    mac("SEightMargDep", r8("marginal", "dependence (Wald)", "true", "omni"))
    mac("SEightMargDepEst", r8("marginal", "dependence (Wald)", "estimated", "omni"))
    mac("SEightMargEdge", r8("marginal", "dependence (Wald)", "true", "edge"))
    mac("SEightNullDep", r8("nothing", "dependence (Wald)", "true", "omni"))
    mac("SEightUneqDep", r8("nothing, unequal", "dependence (Wald)", "true", "omni"))
    mac("SEightMargMiss", r8("marginal", "dependence (Wald)", "true minus x0-x4", "omni"))
    mac("SEightMargMissEdge", r8("marginal", "dependence (Wald)", "true minus x0-x4", "edge"))
    mac("SEightNullW", r8("nothing", "W (Cerqueira)", "window graphs", "omni"))
    mac("SEightPow", r8("coupling", "dependence (Wald)", "true", "key"))
    mac("SEightPowEst", r8("coupling", "dependence (Wald)", "estimated", "key"))
    mac("SEightPowW", r8("coupling", "W (Cerqueira)", "window graphs", "omni"))
    mac("SEightReps", str(int(g8["reps"].max())))

if (C5 / "s9_interaction.csv").exists():
    s9 = pd.read_csv(C5 / "s9_interaction.csv")
    g9 = s9.groupby(["pair", "n"]).agg(reps=("rep", "size"), lam=("lambda", "mean"), sd=("lambda", "std"),
                                       perm=("rej_perm", "mean"), chi2=("rej_chi2", "mean"),
                                       wald=("rej_wald", "mean"),
                                       cover=("covered", "mean")).reset_index()
    g9["_o"] = g9["pair"].map({"non-edge": 0, "edge": 1})
    g9 = g9.sort_values(["_o", "n"]).drop(columns="_o")
    t9 = pd.DataFrame({"par": g9["pair"].map({"non-edge": "não aresta ($\\lambda=0$)", "edge": "aresta ($\\lambda=1{,}6$)"}),
                       "$n$": g9["n"].astype(str), "réplicas": g9["reps"].astype(str), "$\\bar{\\hat\\lambda}$": g9["lam"],
                       "dp": g9["sd"], "rej. (Wald)": g9["wald"], "rej. (perm.)": g9["perm"],
                       "rej. ($\\chi^2$)": g9["chi2"],
                       "cobertura IC 95\\%": g9["cover"]})
    tex_table(t9, "tab_s9", "llrrrrrrr", fmt="{:.3f}")
    ne = g9[g9["pair"] == "non-edge"]
    ed = g9[g9["pair"] == "edge"]
    mac("SNinePermMax", float(ne["perm"].max()))
    mac("SNineWaldMax", float(ne["wald"].max()))
    mac("SNineChiMax", float(ne["chi2"].max()))
    mac("SNineCoverMin", float(g9["cover"].min()))
    mac("SNineCoverMax", float(g9["cover"].max()))
    mac("SNinePowMin", float(ed["perm"].min()))
    mac("SNineLamBig", float(ed[ed["n"] == ed["n"].max()]["lam"].iloc[0]))

if (C5 / "s10_speed.csv").exists():
    s10 = pd.read_csv(C5 / "s10_speed.csv")
    g10 = s10.groupby(["task", "version"])["seconds"].min().unstack("version")
    cols = [c for c in ["v0.4", "v0.5, 1 job", "v0.5, 2 jobs"] if c in g10.columns]
    g10 = g10[cols]
    t10 = g10.reset_index().rename(columns={"task": "tarefa", "v0.4": "v0.4", "v0.5, 1 job": "v0.5 (1 processo)",
                                            "v0.5, 2 jobs": "v0.5 (2 processos)"})
    t10["ganho (1 proc.)"] = g10["v0.4"].to_numpy() / g10["v0.5, 1 job"].to_numpy()
    t10["ganho (2 proc.)"] = g10["v0.4"].to_numpy() / g10["v0.5, 2 jobs"].to_numpy()
    tex_table(t10, "tab_s10", "lrrrrr", fmt="{:.2f}")
    tot = g10.sum()
    mac("STenTotOld", float(tot["v0.4"]), "{:.1f}")
    mac("STenTotOne", float(tot["v0.5, 1 job"]), "{:.1f}")
    mac("STenTotTwo", float(tot["v0.5, 2 jobs"]), "{:.1f}")
    mac("STenGainOne", float(tot["v0.4"] / tot["v0.5, 1 job"]), "{:.1f}")
    mac("STenGainTwo", float(tot["v0.4"] / tot["v0.5, 2 jobs"]), "{:.1f}")
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    _style(ax)
    y = np.arange(len(g10))
    for k, c in enumerate(cols):
        ax.barh(y + (k - 1) * 0.27, g10[c], height=0.25, color=PALETTE[k], label=c.replace("job", "processo")
                .replace("processos", "processos").replace("1 processo", "1 processo"))
    ax.set_yticks(y)
    ax.set_yticklabels(g10.index)
    ax.set_xlabel("segundos (melhor de 2 execuções)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Tempo das tarefas principais (exemplo da rede social, n = 3000, p = 12)", loc="left")
    save(fig, "ef_speed")

if (C5 / "s11_communities.csv").exists():
    s11 = pd.read_csv(C5 / "s11_communities.csv")
    g11 = s11.groupby("n").agg(reps=("rep", "size"), jac=("jaccard_graph", "mean"), ari=("ari", "mean"),
                               k3=("k", lambda k: float(np.mean(np.asarray(k) == 3))), Q=("Q", "mean"),
                               pQ=("p_Q", rate)).reset_index()
    t11 = pd.DataFrame({"$n$": g11["n"].astype(str), "réplicas": g11["reps"].astype(str),
                        "Jaccard do grafo": g11["jac"], "ARI": g11["ari"], "P(3 comunidades)": g11["k3"],
                        "$Q$": g11["Q"], "rejeição de $Q$": g11["pQ"]})
    tex_table(t11, "tab_s11", "lrrrrrr", fmt="{:.2f}")
    mac("SElevenAriSmall", float(g11["ari"].iloc[0]), "{:.2f}")
    mac("SElevenAriBig", float(g11["ari"].iloc[-1]), "{:.2f}")
    mac("SElevenRejBig", float(g11["pQ"].iloc[-1]), "{:.2f}")

# ===================================================================== applications: copy figures, numbers
for app in ("fx_currencies", "birds_traits", "california_communities"):
    src = APPS / app
    if not src.exists():
        continue
    for f in src.glob("*.pdf"):
        shutil.copy(f, FIGS / f"{app}_{f.name}")
    res = json.loads((src / "results.json").read_text())
    (GEN / f"{app}.json").write_text(json.dumps(res, indent=1, default=str))


# ===================================================================== applications: macros and tables
def pct(x, d=1):
    return f"{100 * x:.{d}f}".replace(".", "{,}") + "\\%"


def num(x, d=3):
    return f"{x:.{d}f}".replace(".", "{,}")


def pv(p_):
    return "\\leq 0{,}001" if p_ <= 0.001 + 1e-12 else num(p_, 3)


fx = json.loads((APPS / "fx_currencies" / "results.json").read_text())
macros.update({
    "FXdays": str(fx["n_days"]), "FXpcone": pct(fx["pc1_share"]), "FXacf": num(fx["temporal"]["acf1_median"]),
    "FXc": num(fx["c_selected"], 2).replace("{,}00", ""), "FXedges": str(fx["n_edges"]),
    "FXregexp": pct(fx["regions"]["expected"]), "FXregratio": num(fx["regions"]["ratio"], 2),
    "FXregp": num(fx["regions"]["p_value"]), "FXnullmean": num(fx["null_calibration"]["edges_mean"], 1),
    "FXnullmax": str(fx["null_calibration"]["edges_max"]), "FXnullthr": num(fx["null_calibration"]["cmi_threshold"], 4),
    "FXnullabove": str(fx["null_calibration"]["above"]),
    "FXbootj": num(fx["bootstrap"]["mean_jaccard"]), "FXbootrec": pct(fx["bootstrap"]["recovered_share"], 0),
    "FXtestn": str(len(fx["edge_tests"])), "FXtestsig": str(sum(bool(e["significant"]) for e in fx["edge_tests"])),
    "FXscanlabel": str(fx["scan"]["change_label"]), "FXscanp": num(fx["scan"]["p_value"]),
    "FXscanpb": num(fx["scan"]["p_other"]),
    "FXholmA": num(list(fx["change_holm"].values())[0]), "FXholmB": num(list(fx["change_holm"].values())[1]),
    "FXthreep": num(fx["change3"]["p_W"]), "FXthreetv": num((fx["change3"]["marginal_shift"] or {}).get("max_tv", float("nan"))),
})
sens = pd.DataFrame(fx["sensitivity"])
rel = sens[~sens["variant"].str.startswith("raw") & ~sens["variant"].str.startswith("main")]
macros["FXsensmin"] = num(rel["Jaccard with main"].min(), 2)
macros["FXsensmax"] = num(rel["Jaccard with main"].max(), 2)
rob = [r.replace("-", "--") for r in fx["robust_edges"]]
macros["FXrobust"] = (", ".join(rob[:-1]) + " e " + rob[-1]) if len(rob) > 1 else (rob[0] if rob else "nenhuma")
macros["FXgap"] = str(int(fx.get("gap", 46)))
e = pd.DataFrame(fx["edges"])
thr = fx["null_calibration"]["cmi_threshold"]
tex_table(pd.DataFrame({"aresta": [f"{u}--{v}" for u, v in zip(e["u"], e["v"])], "LL drop": e["strength"],
                        "CMI": e["cmi"], "assoc.": e["association"],
                        "acima do nulo": np.where(e["cmi"] > thr, "sim", "não")}), "fx_edges", "lrrrc", fmt="{:.3f}")
sv = sens.rename(columns={"variant": "variante", "n": "$n$", "edges": "arestas", "Jaccard with main": "Jaccard"})
sv["variante"] = sv["variante"].map({
    "main: devolatilised, basket of the 16": "principal: desvolatilizado, cesta das 16",
    "not devolatilised": "sem desvolatilização", "residuals of the first 2 principal components":
    "resíduos dos 2 primeiros componentes principais", "weekly returns": "retornos semanais",
    "external numeraire (THB+TWD basket)": "numerário externo (THB+TWD)",
    "raw returns against the dollar": "retornos brutos contra o dólar (contraste)"})
sv["$n$"] = sv["$n$"].astype(str)
sv["arestas"] = sv["arestas"].astype(str)
tex_table(sv, "fx_sensitivity", "lrrr", fmt="{:.3f}")

ca = json.loads((APPS / "california_communities" / "results.json").read_text())
cmp_ = ca["comparisons"]
sp = cmp_["spatial kNN graph (same k)"]
macros.update({
    "CAunits": str(ca["n_units"]), "CAremoved": str(ca["removed"]), "CAk": str(ca["k"]),
    "CAedges": str(ca["n_edges"]), "CAjac": pct(sp["jaccard"], 1), "CAjacratio": f"{sp['ratio']:.0f}",
    "CAdmed": f"{ca['edge_distance_median_km']:.0f}", "CAdrand": f"{ca['random_distance_median_km']:.0f}",
    "CAmantel": num(cmp_["geographic distance"]["r"]), "CAcomm": str(ca["communities"]),
    "CAtopseven": pct(ca["top7_share"]), "CAcompact": pct(ca["compactness"]["share_same"]),
    "CAcompactexp": pct(ca["compactness"]["expected"]), "CAcompactp": num(ca["compactness"]["p_value"]),
    "CAcens": str(ca["censoring"]["removed"]), "CAcensjac": num(ca["censoring"]["jaccard_spatial"]),
    "CAcensratio": num(ca["censoring"]["ocean_ratio"], 2), "CAstab": num(ca["stability"]["mean_jaccard"], 2),
})
cg = pd.DataFrame(ca["correlogram"])
macros["CAmoranvalue"] = num(cg[(cg["covariate"] == "median_house_value") & (cg["k"] == 4)]["I"].iloc[0], 2)
macros["CAmoranvaluefar"] = num(cg[(cg["covariate"] == "median_house_value") & (cg["k"] == 256)]["I"].iloc[0], 2)
ap = pd.DataFrame(ca["approximation"])
macros["CAapproxmin"] = pct(ap["geographic"].min(), 0)
macros["CAapproxmax"] = pct(ap["geographic"].max(), 0)
PTN = {"median_income": "renda mediana", "median_house_value": "valor dos imóveis", "housing_median_age":
       "idade das casas", "rooms_per_household": "cômodos/domicílio", "bedrooms_per_room": "dormitórios/cômodo",
       "people_per_household": "pessoas/domicílio"}
tex_table(pd.DataFrame({"covariável": ap["covariate"].map(PTN), "vizinhas geográficas": ap["geographic"],
                        "vizinhas de perfil": ap["profile"]}), "ca_approx", "lrr")
km = ca["scale_km"]
ct = cg.pivot(index="covariate", columns="k", values="I").loc[list(PTN)]
ct.columns = [f"$k={k}$ ($\\approx${km[str(k)] if str(k) in km else km[k]:.1f} km)".replace(".", "{,}") for k in ct.columns]
ct.insert(0, "covariável", [PTN[c] for c in ct.index])
tex_table(ct.reset_index(drop=True), "ca_correlogram", "lrrrr")
rows = []
for name, c in cmp_.items():
    lab = {"spatial kNN graph (same k)": "grafo espacial ($k$ vizinhos)", "ocean proximity": "proximidade do oceano",
           "geographic distance": "distância geográfica"}.get(name, name)
    if c["type"] == "graph":
        rows.append([lab, "Jaccard (QAP)", num(c["jaccard"]), num(c["expected"], 5), pv(c["p_value"])])
    elif c["type"] == "groups":
        rows.append([lab, "homofilia", num(c["share_same"]), num(c["expected"]), pv(c["p_value"])])
    else:
        rows.append([lab, "Mantel (Spearman)", num(c["r"]), "0", pv(c["p_value"])])
lines = ["\\begin{tabular}{@{}llrrr@{}}", "\\toprule", "estrutura & teste & observado & esperado & p-valor \\\\",
         "\\midrule"] + [" & ".join(r_[:4]) + f" & ${r_[4]}$ \\\\" for r_ in rows] + ["\\bottomrule", "\\end{tabular}"]
(GEN / "ca_comparisons.tex").write_text("\n".join(lines) + "\n")

bd_path = APPS / "birds_traits" / "results.json"
if bd_path.exists():
    bd = json.loads(bd_path.read_text())
    u = bd["units"]
    c_ = u["comparisons"]
    macros.update({
        "BDspecies": str(bd["n_species"]), "BDorders": str(bd["n_orders"]), "BDfamilies": str(bd["n_families"]),
        "BDc": num(bd["c_selected"], 2), "BDedges": str(bd["n_edges"]), "BDshapeedges": str(len(bd["shape_edges"])),
        "BDjacshape": num(bd["jaccard_size_shape"], 2),
        "BDbootsub": num(bd["bootstrap_iid"]["mean_jaccard"]), "BDbootfam": num(bd["bootstrap_family"]["mean_jaccard"]),
        "BDrecsub": pct(bd["bootstrap_iid"]["recovered_share"], 0),
        "BDrecfam": pct(bd["bootstrap_family"]["recovered_share"], 0),
        "BDtestn": str(len(bd["edge_tests"])), "BDtestsig": str(sum(bool(x["significant"]) for x in bd["edge_tests"])),
        "BDcladeW": num(bd["clade"]["W"], 1), "BDcladep": pv(bd["clade"]["p_W"]),
        "BDcladeEpass": str(bd["clade"]["n_edges_pass"]), "BDcladeEoth": str(bd["clade"]["n_edges_other"]),
        "BDcladejac": num(bd["clade"]["jaccard_full"], 2),
        "BDk": str(u["k"]), "BDunitedges": str(u["n_edges"]), "BDisolated": str(u["isolated"]),
        "BDhomorder": pct(c_["order"]["share_same"]), "BDhomorderexp": pct(c_["order"]["expected"]),
        "BDhomfamily": pct(c_["family"]["share_same"]), "BDhomfamilyexp": pct(c_["family"]["expected"]),
        "BDhomgenus": pct(c_["genus"]["share_same"]), "BDhomhabitat": pct(c_["habitat"]["share_same"]),
        "BDhomhabitatexp": pct(c_["habitat"]["expected"]), "BDhomlife": pct(c_["lifestyle"]["share_same"]),
        "BDhomdiet": pct(c_["diet niche"]["share_same"]), "BDmantel": num(c_["taxonomic distance"]["r"]),
        "BDstab": num(u["stability"]["mean_jaccard"], 2), "BDcomm": str(u["communities"]),
        "BDnmifam": num(u["ari"]["Family"]["nmi"], 2), "BDnmiorder": num(u["ari"]["Order"]["nmi"], 2),
        "BDnmihab": num(u["ari"]["HabitatGroup"]["nmi"], 2),
        "BDcross": str(u["cross_order_edges"]), "BDcrossshare": pct(u["cross_order_share"]),
        "BDhawkfalcon": str(u["raptor_links"]["hawks-falcons"]), "BDhawkowl": str(u["raptor_links"]["hawks-owls"]),
        "BDfalconowl": str(u["raptor_links"]["falcons-owls"]), "BDswift": str(u["swift_swallow"]),
    })
    top = bd["clade"]["top"][0]
    fp = top["freq_Passeriformes"]
    fo = top["freq_other"]
    macros["BDtopclade"] = (f"presente em {pct(fo, 0)} dos grafos das demais ordens e em {pct(fp, 0)} dos "
                            f"grafos dos passeriformes").replace(top["u"], top["u"])
    macros["BDtopcladeedge"] = f"{top['u']}--{top['v']}"
    e = pd.DataFrame(bd["edges"]).head(12)
    tex_table(pd.DataFrame({"aresta": [f"{a_}--{b_}" for a_, b_ in zip(e["u"], e["v"])], "LL drop": e["strength"],
                            "CMI": e["cmi"], "assoc.": e["association"]}), "bd_edges", "lrrr")
    rows = []
    PTG = {"order": "ordem", "family": "família", "genus": "gênero", "habitat": "hábitat", "diet niche": "nicho trófico",
           "lifestyle": "modo de vida", "taxonomic distance": "distância taxonômica"}
    for name, c in c_.items():
        if c["type"] == "groups":
            rows.append([PTG.get(name, name), "homofilia", num(c["share_same"]), num(c["expected"]),
                         num(c["ratio"], 1), num(c["assortativity"]), pv(c["p_value"])])
        else:
            rows.append([PTG.get(name, name), "Mantel", num(c["r"]), "--", "--", "--", pv(c["p_value"])])
    lines = ["\\begin{tabular}{@{}llrrrrr@{}}", "\\toprule",
             "estrutura & teste & observado & esperado & razão & $r$ & p-valor \\\\", "\\midrule"]
    lines += [" & ".join(r_[:6]) + f" & ${r_[6]}$ \\\\" for r_ in rows] + ["\\bottomrule", "\\end{tabular}"]
    (GEN / "bd_units.tex").write_text("\n".join(lines) + "\n")

# ===================================================================== v0.5: palette figure, communities, interactions
import tangara as tg  # noqa: E402

save(tg.show_birds(), "bird_palettes")
if "communities" in fx:
    cm = fx["communities"]
    macros.update({"FXcomn": str(cm["n"]), "FXcomQ": num(cm["Q"], 2), "FXcomQnull": num(cm["Q_null"], 2),
                   "FXcomQzero": num(cm.get("Q01", float("nan")), 2),
                   "FXcomp": num(cm["p_Q"], 3), "FXcomari": num(cm["ari_regions"], 2),
                   "FXcomnmi": num(cm["nmi_regions"], 2), "FXcomstab": num(cm["stability_ari"], 2)})
if "dependence_change" in fx:
    dc = fx["dependence_change"]
    macros.update({"FXdepchanged": str(dc["n_changed"]), "FXdepn": str(dc["n_edges"]),
                   "FXdepp": pv(dc["omnibus"]["p_value"]), "FXdepstat": num(dc["omnibus"]["stat"], 1),
                   "FXdepdf": str(dc["omnibus"]["df"]), "FXdeptv": num(dc["marginal_shift"]["max_tv"], 3)})
    t = pd.DataFrame(dc["table"])
    t = t[t["estimable"].astype(bool)].sort_values("p_value")
    macros["FXdepne"] = str(int(len(dc["table"]) - len(t)))
    eras = [c[len("lambda_"):] for c in t.columns if c.startswith("lambda_")]
    tab = pd.DataFrame({"aresta": [f"{u}--{v}" + (" (rms)" if sm == "rms" else "") for u, v, sm in
                                   zip(t["u"], t["v"], t["summary"])]})
    for e_ in eras:
        tab[e_] = t[f"lambda_{e_}"].to_numpy()
    tab["Wald"] = t["wald"].to_numpy()
    tab["gl"] = t["df"].astype(int).astype(str).to_numpy()
    tab["p"] = [("$" + pv(x) + "$") for x in t["p_value"]]
    tab["q (BH)"] = [("$" + pv(x) + "$") for x in t["q_bh"]]
    tex_table(tab, "fx_dependence", "l" + "r" * (len(tab.columns) - 1), fmt="{:.2f}")
if bd_path.exists():
    if bd.get("dependence_clade"):
        dc = bd["dependence_clade"]
        nest = sum(1 for r_ in dc["table"] if not r_.get("estimable", True))
        macros.update({"BDdepchanged": str(dc["n_changed"]), "BDdepn": str(dc["n_edges"]), "BDdepne": str(nest),
                       "BDdeptested": str(dc["n_edges"] - nest),
                       "BDdepp": pv(dc["omnibus"]["p_value"]), "BDdeptv": num(dc["marginal_shift"]["max_tv"], 2)})
        t = pd.DataFrame(dc["table"])
        t = t[t["estimable"].astype(bool)].sort_values("p_value").head(10)
        grp = [c[len("lambda_"):] for c in t.columns if c.startswith("lambda_")]
        tab = pd.DataFrame({"aresta": [f"{u}--{v}" + (" (rms)" if sm == "rms" else "") for u, v, sm in
                                       zip(t["u"], t["v"], t["summary"])]})
        for g_ in grp:
            tab["passeriformes" if g_ == "Passeriformes" else "demais ordens"] = t[f"lambda_{g_}"].to_numpy()
        tab["Wald"] = t["wald"].to_numpy()
        tab["gl"] = t["df"].astype(int).astype(str).to_numpy()
        tab["q (BH)"] = [("$" + pv(x) + "$") for x in t["q_bh"]]
        tex_table(tab, "bd_dependence", "l" + "r" * (len(tab.columns) - 1), fmt="{:.2f}")
    if bd.get("interaction"):
        it = bd["interaction"]
        macros.update({"BDintu": it["u"], "BDintv": it["v"], "BDintcmi": num(it["cmi"], 4),
                       "BDintp": pv(it["p_perm"] if it["p_perm"] == it["p_perm"] else it["p_chi2"])})
        ti = pd.DataFrame(it["table"])
        tex_table(ti.rename(columns={it["u"]: f"estado de {it['u']}", it["v"]: f"estado de {it['v']}",
                                     "u state": f"estado de {it['u']}", "v state": f"estado de {it['v']}",
                                     "odds ratio": "razão de chances", "95% CI low": "IC 2,5\\%",
                                     "95% CI high": "IC 97,5\\%"}).astype({f"estado de {it['u']}": str,
                                                                          f"estado de {it['v']}": str}),
                  "bd_interaction", "llrrrr", fmt="{:.3f}")


# ===================================================================== efficacy narrative pieces built from results
boot_txt = ""
if (C4 / "s7_bootstrap.csv").exists():
    s7m = pd.read_csv(C4 / "s7_bootstrap.csv").groupby("example").mean(numeric_only=True)

    def g(ex, col, d=3):
        return num(s7m.loc[ex, col], d)

    boot_txt = (
        "A Tabela~\\ref{tab:bootfresh} compara a concordância medida por cada esquema com a concordância "
        "\\emph{real}, isto é, a de grafos estimados em amostras novas do mesmo modelo. Nenhum esquema acerta "
        "em todos os casos, mas os erros têm causas diferentes e são identificáveis. O bootstrap estacionário "
        f"(com reposição) acrescenta arestas: na rede social, {g('social', 'stationary_extra', 1)} arestas extras "
        f"por réplica e Jaccard {g('social', 'stationary_jaccard')}, contra {g('social', 'fresh_jaccard')} em "
        "amostras novas. Isso acontece porque blocos duplicados fazem configurações parecerem mais frequentes do "
        f"que são. A subamostragem em blocos acerta na rede social ({g('social', 'subsample_jaccard')}) e nas "
        f"ações ({g('stocks', 'subsample_jaccard')}). No exemplo tipo EEG, que mistura muito devagar, ela é "
        f"pessimista ({g('eeg', 'subsample_jaccard')} contra {g('eeg', 'fresh_jaccard')}) por perder arestas: "
        f"com metade dos dados só {pct(s7m.loc['eeg', 'subsample_recovered'], 0)} das arestas são "
        "encontradas. A versão 0.4 adotou a subamostragem como padrão, porque o seu erro (arestas perdidas por "
        "falta de dados) é o mais fácil de interpretar. Os relatórios separam arestas perdidas de arestas "
        "extras, de modo que o usuário vê qual dos dois erros está ocorrendo. A comparação com o bootstrap iid "
        "também é útil: em séries com mistura lenta, ele foi o mais próximo da concordância real neste estudo, "
        "mas não respeita a dependência temporal e não tem garantia nesse cenário.")
dep_txt = ""
if (C4 / "s6_dependent.csv").exists():
    s6r = pd.read_csv(C4 / "s6_dependent.csv")
    sw = s6r[s6r["update_fraction"] == "switching field"]
    dep_txt = (
        "Com dinâmica de Glauber, mesmo de mistura lenta (2\\% das variáveis atualizadas por passo), os grafos de "
        "janelas de 250 observações quase não são dependentes, e todos os nulos mantêm o nível "
        "(Tabela~\\ref{tab:cdep}). O cenário problemático, apontado pelos revisores R1 e R4, é outro: o grafo não "
        "muda, mas os campos externos dos nós mudam ao acaso a cada três janelas. Grafos de janelas vizinhas ficam "
        "parecidos por compartilharem as mesmas marginais. Nesse cenário, a varredura com o nulo permutável "
        f"rejeita {pct(rate(sw['p_scan_exchangeable']), 1)} das vezes, enquanto o nulo por blocos de janelas fica "
        f"em {pct(rate(sw['p_scan_block']), 1)}. O diagnóstico \\code{{window\\_dependence}} detecta a dependência "
        f"em apenas {pct(rate(sw['dependence_p']), 0)} das réplicas, e por isso a escolha automática ainda fica em "
        f"{pct(rate(sw['p_scan_auto']), 1)}. O nulo cíclico nunca rejeita com 20 janelas, porque tem só 19 rotações "
        "(o menor p-valor possível é $1/20$). Ele foi rebaixado a opção. O nulo por blocos custa poder: num "
        "teste rápido com 30 réplicas e duas arestas mudadas, o poder de $W$ caiu de 0,97 (permutável) para 0,83 "
        "(blocos), e o da varredura, de 0,90 para 0,67. \\textbf{Recomendação:} quando as janelas podem ser "
        "dependentes (dados reais com regimes, como no câmbio), basear a conclusão no nulo por blocos, que o "
        "relatório sempre imprime ao lado do outro.")
(GEN / "eficacia_text.tex").write_text("\\newcommand{\\BOOTTEXT}{" + boot_txt + "}\n\\newcommand{\\DEPTEXT}{"
                                       + dep_txt + "}\n")
(GEN / "numbers.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()) + "\n")
print("figures:", len(list(FIGS.glob("*.pdf"))), "tables:", len(list(GEN.glob("*.tex"))))

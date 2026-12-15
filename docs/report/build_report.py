"""Build the implementation report (PDF) of the current tangara version.

    python docs/report/run_studies.py      # Monte-Carlo studies (cached in docs/report/cache/)
    python docs/report/build_report.py     # -> docs/report/tangara_vX.Y.Z_relatorio.pdf

Figures and tables are recomputed from the code (studies read from the cache).
Requires matplotlib, networkx, statsmodels and xelatex.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import tangara as tg  # noqa: E402
from tangara import diagnostics as dg  # noqa: E402
from tangara.greedy import integrated_autocorrelation_time  # noqa: E402
from tangara.plotting import PALETTE, TEXT_SECONDARY, _style  # noqa: E402
from tangara.simulation import sample_size_needed  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIG = HERE / "figs"
CACHE = HERE / "cache"
FIG.mkdir(exist_ok=True)
VERSION = tg.__version__
NAMES = {"social": "Rede social", "stocks": "Mercado", "eeg": "EEG"}
C_FIXED = {"social": 1.0, "stocks": 0.5, "eeg": 1.5}


def tex(s) -> str:
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"),
                 ("{", r"\{"), ("}", r"\}"), ("$", r"\$")]:
        s = s.replace(a, b)
    return s


def fmt(x, d=3):
    if isinstance(x, (bool, np.bool_)):
        return "sim" if x else "não"
    if isinstance(x, (float, np.floating)):
        return "---" if not np.isfinite(x) else f"{x:.{d}f}"
    if isinstance(x, str) and (x.startswith("$") or x.startswith("[")):
        return x
    return tex(x)


def table(rows, header, align=None):
    align = align or "l" * len(header)
    out = [r"\begin{tabular}{" + align + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    out += [" & ".join(fmt(c) for c in r) + r" \\" for r in rows]
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- sections
def temporal_tables(data):
    rows, mixrows, rhorows, analyses = [], [], [], {}
    rho_exact = json.loads((CACHE / "rho.json").read_text()) if (CACHE / "rho.json").exists() else {}
    for name, d in data.items():
        ta = tg.analyze_temporal(d.X)
        analyses[name] = ta
        t = ta.tests
        tau = np.median([integrated_autocorrelation_time(d.X[c].to_numpy()) for c in d.X.columns])
        rows.append([NAMES[name], len(d.X), d.X.shape[1], float(t["acf_lag1"].median()),
                     f"{int((t['ljung_box_p'] < 0.05).sum())}/{len(t)}", float(t["runs_z"].median()),
                     str(t["markov_order_bic"].mode().iloc[0]), float(t["block_length_sb"].median()), float(tau)])
        m = ta.mixing
        mixrows.append([NAMES[name], f"{int((m['condition'] == 'consistent').sum())}/{len(m)}",
                        float(m["rho"].median()), float(m["r2_exponential"].median()), float(m["beta"].median()),
                        float(m["last_significant_lag"].median())])
        mk = ta.markov
        ex = rho_exact.get(name, {}).get("rho_exact", np.nan)
        rhorows.append([NAMES[name], mk.get("n_states_raw", np.nan), mk.get("irreducible"), mk.get("aperiodic"),
                        float(mk.get("rho", np.nan)), float(ex),
                        float(1 / (1 - mk["rho"])) if mk.get("rho", 1) < 1 else np.nan,
                        float(1 / (1 - ex)) if np.isfinite(ex) else np.nan])
    temp = table(rows, ["Exemplo", "$n$", "$d$", "ACF(1) med.", "Ljung--Box rej.", "runs $z$ med.", "ordem BIC",
                        "bloco PW", r"$\tau_{\mathrm{int}}$ med."], "lrrrrrrrr")
    mix = table(mixrows, ["Exemplo", "compatível", r"$\hat\rho$ med.", r"$R^2$ exp. med.", r"$\hat\beta$ med.",
                          "último lag signif. med."], "lrrrrr")
    rho = table(rhorows, ["Exemplo", "estados obs.", "irredutível", "aperiódica", r"$\hat\rho$", r"$\rho$ exato",
                          "relax. est.", "relax. exata"], "lrllrrrr")
    rtext = ("O $\\hat\\rho$ empírico subestima o $\\rho$ exato (tempos de relaxação menores), porque agrupar "
             "os estados raros e estimar $P$ com poucas transições por estado suaviza a componente mais lenta. O "
             "diagnóstico ordena corretamente os exemplos (o EEG é o mais lento), mas o valor absoluto deve ser lido "
             "como indicativo. Para o mercado (alfabeto 3, $3^9$ estados) o $\\rho$ exato não foi calculado.")
    return temp, mix, rho, rtext, analyses


def fig_mixing(data):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (name, d) in zip(axes, data.items()):
        _style(ax)
        col = d.X.columns[0]
        t = dg.psi_coefficients(d.X[[col]], max_lag=60, n_null=30, random_state=0)
        ax.semilogy(t["lag"], t["psi_hat"].clip(lower=1e-4), color=PALETTE[0], lw=2, label=rf"$\hat\psi$ ({col})")
        ax.semilogy(t["lag"], t["null_q"], color=TEXT_SECONDARY, ls="--", lw=1, label="noise floor (95%)")
        mk = dg.markov_mixing(d.X, max_lag=60)
        ax.semilogy(mk["psi_markov"]["lag"], mk["psi_markov"]["psi_markov"].clip(lower=1e-4), color=PALETTE[1],
                    lw=2, label=r"joint chain $\psi$")
        ax.set_title(NAMES[name], fontsize=10, loc="left")
        ax.set_xlabel(r"lag $\ell$")
        ax.set_ylim(1e-3, 5)
        ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "mixing.pdf")


def bootstrap_section(data):
    b = pd.read_csv(CACHE / "bootstrap.csv")
    rows = [[NAMES[r.example], r.c, r.scheme, r.block_size if r.scheme != "iid" else np.nan, r.mean_jaccard,
             f"[{r.ci_low:.2f}; {r.ci_high:.2f}]", r.mean_pairwise_jaccard, r.prop_identical_to_reference,
             r.mean_jaccard_truth] for r in b.itertuples()]
    tab = table(rows, ["Exemplo", "$c$", "esquema", "bloco", r"$\bar J$ (ref.)", r"IC 95\%", r"$J$ entre pares",
                       "fração idêntica", r"$\bar J$ (verdade)"], "lrlrrlrrr")
    d = data["social"]
    r = tg.graph_bootstrap(tg.make_graph_estimator("global", C_FIXED["social"]), d.X, n_boot=60,
                            scheme="stationary", true_adjacency=d.adjacency, random_state=0)
    save(r.plot(true_adjacency=d.adjacency), "bootstrap_social.pdf")
    conv = pd.read_csv(CACHE / "convergence.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, name in zip(axes, data):
        _style(ax)
        for sampling, ls, col in [("window", "-", PALETTE[0]), ("random", "--", PALETTE[1])]:
            c = conv[(conv.example == name) & (conv.sampling == sampling)]
            g = c.groupby("m")["jaccard_truth"]
            m, s = g.mean(), g.std()
            ax.plot(m.index, m.to_numpy(), ls=ls, marker="o", color=col, lw=2,
                    label="contiguous windows" if sampling == "window" else "random rows")
            ax.fill_between(m.index, (m - s).to_numpy(), (m + s).clip(upper=1).to_numpy(), color=col, alpha=0.1,
                            lw=0)
        ax.set_ylim(0, 1.05)
        ax.set_title(NAMES[name], fontsize=10, loc="left")
        ax.set_xlabel("sub-sample size m")
        ax.set_ylabel("Jaccard with true graph")
        ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "convergence.pdf")
    return tab


def permutation_tables():
    p = pd.read_csv(CACHE / "permutation.csv")
    cal = p[p["persistence"].notna()]
    piv = cal.pivot(index="method", columns="persistence", values="type1_error")
    order = ["conditional", "crt", "block_conditional", "shift_conditional"]
    rows = [[m] + [float(piv.loc[m, c]) for c in piv.columns] for m in order]
    caltab = table(rows, ["método"] + [f"persistência {c:g}" for c in piv.columns], "lrrr")
    pw = p[p["example"].notna()]
    rows = [[NAMES[r.example], r.method, r.block if r.method == "block_conditional" else np.nan, r.power,
             r.fpr_non_edges] for r in pw.itertuples()]
    powtab = table(rows, ["Exemplo", "método", "bloco", "poder (arestas verdadeiras)",
                          "falsos positivos (não-arestas)"], "llrrr")
    return caltab, powtab


def examples_section(data, analyses):
    caps, summary = [], ""
    for name, d in data.items():
        r = tg.fit_graph(d.X, tune=True)
        cmp = r.compare(d.adjacency)
        caps.append(f"{NAMES[name]}: $c={r.params['c']:g}$ (validação cruzada), Jaccard ${cmp['jaccard']:.2f}$, "
                    f"{cmp['false_positives']} falsos positivos e {cmp['false_negatives']} falsos negativos")
        save(r.plot(true_adjacency=d.adjacency), f"graph_{name}.pdf")
        if name == "eeg":
            save(r.plot_tuning(), "tuning_eeg.pdf")
            save(analyses["eeg"].plot(), "temporal_eeg.pdf")
        if name == "social":
            summary = r.summary()
    return "; ".join(caps) + ".", summary


def asymptotic_section():
    path = CACHE / "asymptotic.csv"
    if not path.exists():
        return "(estudo assintótico não executado)", "(estudo assintótico não executado)"
    st = pd.read_csv(path)
    s = st.groupby(["example", "method", "n"]).agg(p_exact=("exact", "mean"), jaccard=("jaccard", "mean"),
                                                   seconds=("seconds", "mean"), fp=("false_pos", "mean"),
                                                   fn=("false_neg", "mean")).reset_index()
    methods = list(dict.fromkeys(st["method"]))
    for metric, fname, ylab, logy in [("p_exact", "asymptotic_exact.pdf", "P(exact recovery)", False),
                                      ("jaccard", "asymptotic_jaccard.pdf", "mean Jaccard with true graph", False),
                                      ("seconds", "asymptotic_time.pdf", "seconds per fit", True)]:
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.9), sharey=not logy)
        for ax, ex in zip(axes, ["stocks", "social", "eeg"]):
            _style(ax)
            for i, m in enumerate(methods):
                g = s[(s.example == ex) & (s.method == m)]
                ax.plot(g["n"], g[metric], marker="o", ms=3.5, lw=1.8, color=PALETTE[i % len(PALETTE)], label=m)
            ax.set_xscale("log")
            if logy:
                ax.set_yscale("log")
            ax.set_title(NAMES[ex], fontsize=10, loc="left")
            ax.set_xlabel("n")
        axes[0].set_ylabel(ylab)
        axes[-1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
        fig.tight_layout()
        save(fig, fname)
    rows = []
    for ex in ["stocks", "social", "eeg"]:
        need = sample_size_needed(st[st.example == ex], 0.9)
        rows.append([NAMES[ex]] + [("---" if not np.isfinite(need.get(m, np.nan)) else str(int(need[m])))
                                   for m in methods])
    short = [m.replace("neighbourhood", "nó").replace("global ", "glob. ").replace(" chi2 n_eff", "")
             .replace("lasso SGD l1=0.01", "lasso") for m in methods]
    need_tab = table(rows, ["Exemplo"] + short, "l" + "r" * len(methods))
    nmax = int(s.n.max())
    P = s.pivot_table(index=["example", "method"], columns="n", values="p_exact")
    F = s[s.n == nmax].set_index(["example", "method"])

    def first_n(ex, m, target=0.9):
        row = P.loc[(ex, m)]
        ok = row[row >= target]
        return f"$n={int(ok.index.min())}$" if len(ok) else f"nunca até {nmax}"

    txt = (
        "(i) \\textbf{O $c$ fixo ideal cresce com a dependência.} No mercado (mixing rápido), $c=0{,}5$ atinge "
        f"$\\Pp\\ge0{{,}}9$ em {first_n('stocks', 'global c=0.5')}, enquanto $c=2$ precisa de "
        f"{first_n('stocks', 'global c=2')} (subajuste com $n$ pequeno). Na rede social, o melhor é $c=1$ "
        f"({first_n('social', 'global c=1')}), e $c=0{{,}}5$ ainda erra em $n={nmax}$ "
        f"($\\Pp={P.loc[('social', 'global c=0.5'), nmax]:.1f}$). No EEG (mixing lento), $c=0{{,}}5$ nunca recupera o "
        f"grafo (em média {F.loc[('eeg', 'global c=0.5'), 'fp']:.1f} arestas falsas com $n={nmax}$), e $c=2$ atinge "
        f"$\\Pp\\ge0{{,}}9$ em {first_n('eeg', 'global c=2')}. É o que a correção R2 prevê: a constante efetiva da "
        "penalidade precisa crescer com a variância de longo prazo. "
        "(ii) A regra AND por nó se aproxima do estimador global; a regra OR acumula falsos positivos sob dependência "
        f"(EEG: $\\Pp={P.loc[('eeg', 'neighbourhood OR c=1'), nmax]:.1f}$ com $n={nmax}$). "
        f"(iii) O guloso KL é o mais rápido ({F.loc[('eeg', 'greedy KL chi2 n_eff'), 'seconds']:.2f} s contra "
        f"{F.loc[('eeg', 'global c=1'), 'seconds']:.2f} s do global no EEG), mas com a correção pelo $n$ efetivo fica "
        f"conservador e perde arestas ({F.loc[('eeg', 'greedy KL chi2 n_eff'), 'fn']:.1f} em média no EEG). "
        "(iv) O lasso por SGD só funciona no mercado; na rede social e no EEG, $\\Pp=0$ até "
        f"$n={nmax}$, com {F.loc[('social', 'lasso SGD l1=0.01'), 'fp']:.0f} a "
        f"{F.loc[('eeg', 'lasso SGD l1=0.01'), 'fp']:.0f} arestas falsas, e é cerca de "
        f"{F.loc[('eeg', 'lasso SGD l1=0.01'), 'seconds'] / F.loc[('eeg', 'global c=1'), 'seconds']:.0f} vezes mais "
        "lento. Por isso foi retirado de \\code{fit\\_graph} (\\S\\ref{sec:otim}).")
    return need_tab, txt


def tuning_table():
    t = pd.read_csv(CACHE / "tuning.csv")
    g = t.groupby(["example", "n"]).agg(c=("c_cv", "mean"), exact=("exact", "mean"), j=("jaccard", "mean"),
                                        fp=("false_positives", "mean"), fn=("false_negatives", "mean")).reset_index()
    rows = [[NAMES[r.example], int(r.n), r.c, r.exact, r.j, r.fp, r.fn] for r in g.itertuples()]
    tab = table(rows, ["Exemplo", "$n$", "$c$ médio (CV)", r"$\Pp$(exato)", "Jaccard", "falsos pos.", "falsos neg."],
                "lrrrrrr")
    st = pd.read_csv(CACHE / "asymptotic.csv")
    fixed = st[(st.method == "global c=0.5") & (st.n == 4000)].groupby("example")["exact"].mean()
    g4 = g[g.n == 4000].set_index("example")
    text = ("O $c$ médio escolhido cresce com a memória do processo: "
            + ", ".join(f"{NAMES[e]} {g4.loc[e, 'c']:.2f}" for e in ["stocks", "social", "eeg"])
            + " ($n=4000$). Com $n=4000$, o ajuste por CV recupera o grafo exato em "
            + ", ".join(f"{100 * g4.loc[e, 'exact']:.0f}\\%" for e in ["stocks", "social", "eeg"])
            + " das réplicas (mercado, rede social, EEG), contra "
            + ", ".join(f"{100 * fixed.get(e, np.nan):.0f}\\%" for e in ["stocks", "social", "eeg"])
            + " com $c=0{,}5$ fixo. Com $n=1000$ o EEG ainda não é recuperado (o CV escolhe $c$ alto e perde arestas): "
            "com mixing lento, 1000 observações carregam pouca informação efetiva.")
    return tab, text


def test_summary():
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:warnings", str(ROOT / "tests")],
                         capture_output=True, text=True, cwd=ROOT)
    last = out.stdout.strip().splitlines()[-1]
    col = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", str(ROOT / "tests")],
                         capture_output=True, text=True, cwd=ROOT).stdout
    counts = {}
    for line in col.splitlines():
        if "::" in line:
            f = line.split("::")[0].split("/")[-1]
            counts[f] = counts.get(f, 0) + 1
    return last, counts


DESCR = {
    "test_legacy_equivalence.py": "igualdade numérica com o Core.py da IC",
    "test_selection.py": "seletor por nó, grafo, defasagens, sklearn",
    "test_model_selection.py": "TemporalSplit, MRFSearchCV",
    "test_diagnostics.py": "ACF, estacionariedade, informação, estabilidade, suficiência",
    "test_splitters.py": "esquemas de validação",
    "test_search.py": "espaço de busca, scoring, cotovelo",
    "test_mrfse_and_sgd.py": "port do mrfse e SGD",
    "test_temporal_mixing.py": "testes temporais vs statsmodels/arch; psi e cadeia de Markov (v0.3)",
    "test_graph_inference.py": "Glauber exato, estimador global, Jaccard, bootstrap, permutação, API (v0.3)",
}


def main():
    data = {name: tg.load_example(name) for name in ["stocks", "social", "eeg"]}
    print("temporal", flush=True)
    temp, mix, rho, rtext, analyses = temporal_tables(data)
    fig_mixing(data)
    print("bootstrap", flush=True)
    boot = bootstrap_section(data)
    print("permutation", flush=True)
    cal, pw = permutation_tables()
    print("examples", flush=True)
    excap, summary = examples_section(data, analyses)
    print("asymptotic", flush=True)
    need, asymtext = asymptotic_section()
    tune, tunetext = tuning_table()
    print("tests", flush=True)
    test_line, counts = test_summary()
    subs = {
        "VERSION": VERSION, "DATE": time.strftime("%d/%m/%Y"), "TESTLINE": tex(test_line),
        "NTESTS": str(sum(counts.values())),
        "TESTTABLE": table([[f, counts[f], DESCR.get(f, "")] for f in sorted(counts)],
                           ["Arquivo", "Testes", "Conteúdo"], "lrl"),
        "TEMPTABLE": temp, "MIXTABLE": mix, "RHOTABLE": rho, "RHOTEXT": rtext, "BOOTTABLE": boot, "CALTABLE": cal,
        "POWTABLE": pw, "EXCAPTION": excap, "SUMMARY": summary, "NEEDTABLE": need, "ASYMTEXT": asymtext,
        "TUNETABLE": tune, "TUNETEXT": tunetext,
    }
    texsrc = (HERE / "template.tex").read_text(encoding="utf-8")
    texsrc = re.sub(r"@@([A-Z]+)@@", lambda m: subs[m.group(1)], texsrc)
    name = f"tangara_v{VERSION}_relatorio"
    (HERE / f"{name}.tex").write_text(texsrc, encoding="utf-8")
    for _ in range(2):
        r = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"], cwd=HERE,
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3000:])
            raise SystemExit("LaTeX failed")
    for ext in (".aux", ".log", ".out", ".toc"):
        (HERE / f"{name}{ext}").unlink(missing_ok=True)
    print("wrote", HERE / f"{name}.pdf")


if __name__ == "__main__":
    main()

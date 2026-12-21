"""Gera ``docs/artigo/gen/numeros.tex`` (macros com cada número citado no texto) e as tabelas LaTeX.

Nenhum número do artigo é digitado à mão: o texto usa as macros, e este script as recalcula a partir
das saídas em ``results/`` e ``data/metrics/``.
"""

from __future__ import annotations

import ast

import numpy as np
import pandas as pd

from .. import config as C

R = C.RESULTS
GEN = C.GEN_ARTIGO


def f(x, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    t = f"{abs(x):.{d}f}".replace(".", ",")
    return ("$-$" + t) if round(x, d) < 0 else t


def pct(x, d=1):
    return f(100 * x, d) + "\\%"


def pval(p):
    if p < 0.001:
        return "< 0{,}001"
    return "= " + f(p, 3)


class Macros:
    def __init__(self):
        self.linhas = []

    def __setitem__(self, nome, valor):
        self.linhas.append(f"\\newcommand{{\\{nome}}}{{{valor}}}")

    def salvar(self):
        import re
        GEN.mkdir(parents=True, exist_ok=True)
        definidos = {re.match(r"\\newcommand\{\\(\w+)\}", ln).group(1) for ln in self.linhas}
        usados = set(re.findall(r"\\([A-Z][A-Za-z]+)", C.ARTIGO_TEX.read_text()))
        faltam = sorted(usados - definidos - {"IC", "Nhat", "Ghat", "Prob", "E", "MakeUppercase", "LaTeX", "Bigl", "Bigr", "Delta", "FloatBarrier", "InputIfFileExists"})
        if faltam:
            print("[numeros] sem valor ainda:", ", ".join(faltam))
        self.linhas += [f"\\providecommand{{\\{n}}}{{\\textbf{{??}}}}" for n in faltam]
        (GEN / "numeros.tex").write_text("% gerado por src/core/reporting/numeros.py\n" + "\n".join(self.linhas) + "\n")


def tabela(nome, cabecalho, linhas, alinh, legenda=None):
    corpo = "\n".join(" & ".join(map(str, linha)) + r" \\" for linha in linhas)
    tex = (f"\\begin{{tabular}}{{{alinh}}}\n\\toprule\n{cabecalho} \\\\\n\\midrule\n{corpo}\n\\bottomrule\n"
           f"\\end{{tabular}}\n")
    (GEN / f"{nome}.tex").write_text(tex)


def replicacao(M):
    esc = pd.read_csv(C.METRICS / "Estimacao" / "modelos_escolhidos.csv")
    esc["vizinhos"] = esc["vizinhos"].map(ast.literal_eval)
    M["NVol"] = len(C.VOLUNTARIOS)
    M["NCasos"] = len(esc)
    for alvo, nome in [("bin_direita", "Dir"), ("bin_meio", "Meio"), ("bin_esquerda", "Esq")]:
        k = esc[esc.Variavel == alvo]["k"].mean()
        M[f"K{nome}"] = f(k, 2)
        M[f"Red{nome}"] = f(100 * (1 - k / 32), 2) + "\\%"
        M[f"AUC{nome}"] = f(esc[esc.Variavel == alvo]["AUC_Teste"].mean(), 3)
    M["KMedio"] = f(esc["k"].mean(), 2)
    M["AUCBinMedia"] = f(esc["AUC_Teste"].mean(), 3)
    M["AUCBinAbaixo"] = int((esc["AUC_Teste"] < 0.5).sum())

    # comparação com as vizinhanças da IC original (data/metrics/IC_original)
    # comparação com as vizinhanças da IC original (arquivo privado do repositório FapespIC, opcional)
    arq_ic = C.METRICS / "IC_original" / "modelos_escolhidos_ic.csv"
    if arq_ic.exists():
        old = pd.read_csv(arq_ic)
        old["viz"] = old["vizinhos"].map(lambda s: tuple(sorted(x.replace(" average", "")
                                                                for x in ast.literal_eval(s))))
        novo = esc.assign(viz=esc["vizinhos"].map(lambda lst: tuple(sorted(lst))))
        m = old.merge(novo, on=["ID", "Variavel"], suffixes=("_ic", "_tg"))
        M["NComparados"] = len(m)
        M["PctIguais"] = pct(np.mean(m["viz_ic"] == m["viz_tg"]), 0)
    else:
        print("[numeros] sem data/metrics/IC_original: comparação com a IC omitida")

    cx = R / "Complexity_Analysis" / "tabelas"
    tk = pd.read_csv(cx / "distribuicao_k_por_c0.csv", index_col=0)
    ic = {1: [12.50, 12.92, 35.83, 57.71, 70.83], 2: [12.50, 30.21, 54.17, 41.04, 29.17],
          3: [12.50, 46.46, 10.00, 1.25, 0.00], 4: [12.50, 10.42, 0, 0, 0], 5: [29.38, 0, 0, 0, 0],
          6: [20.62, 0, 0, 0, 0]}
    linhas = []
    for k, row in tk.iterrows():
        linhas.append([k] + [f(v, 1) + f" {{\\color{{mrfgray}}\\scriptsize({f(ic[k][j], 1)})}}"
                             for j, v in enumerate(row.values)])
    tabela("tab_k", "$k$ escolhido & " + " & ".join(f"$c_0={f(float(c), 1)}$" for c in tk.columns), linhas, "c" + "r" * 5)
    M["KUmTres"] = f(tk.loc[1, "0.3"], 1) + "\\%"
    M["KDoisTres"] = f(tk.loc[2, "0.3"], 1) + "\\%"
    M["KTresTres"] = f(tk.loc[3, "0.3"], 1) + "\\%"

    for est in ("maxtrain", "nested"):
        t = pd.read_csv(cx / f"delta_ll_kmax_c0_{est}.csv", index_col=0)
        linhas = [[i] + [f(v, 3) for v in r.values] for i, r in t.iterrows()]
        tabela(f"tab_dll_{est}", "$k_{max}$ & " + " & ".join(f"$c_0={f(float(c), 1)}$" for c in t.columns),
               linhas, "l" + "r" * 5)
        M["DLL" + ("IC" if est == "maxtrain" else "Nest") + "Tres"] = f(t.loc["MÉDIA", "0.3"], 3)
    tn = pd.read_csv(cx / "delta_ll_kmax_c0_nested.csv", index_col=0)
    M["DLLNestUm"] = f(tn.loc["MÉDIA", "0.1"], 2)
    M["DLLNestCinco"] = f(tn.loc["MÉDIA", "0.5"], 3)
    rs = pd.read_csv(cx / "analise_complexidade_k_resumo.csv")
    r3 = rs[rs.c0 == C.C0_FINAL].set_index("k_max")["AUC_mean"]
    M["AUCKUm"], M["AUCKDois"], M["AUCKSeis"] = f(r3.loc[1], 3), f(r3.loc[2], 3), f(r3.loc[6], 3)
    auto = pd.read_csv(cx / "escolha_automatica_tangara.csv")
    M["AutoKUm"] = pct(np.mean(auto["best_kmax"] == 1), 0)
    M["AutoOneSeKUm"] = pct(np.mean(auto["onese_kmax"] == 1), 0)
    llk = pd.read_csv(cx / "ll_validacao_por_kmax.csv", index_col=0)
    M["LLLegUm"], M["LLLegTres"] = f(llk.loc[1, "legacy"], 1), f(llk.loc[3, "legacy"], 1)
    M["LLNestUm"], M["LLNestTres"] = f(llk.loc[1, "nested"], 1), f(llk.loc[3, "nested"], 1)

    # predição OvR
    th = pd.read_csv(R / "Prediction_Tests" / "testes_hipotese.csv").set_index("metrica")
    nomes = {"roc_auc": "ROC AUC", "balanced_accuracy": "Acurácia balanceada", "f1_macro": "F1 macro",
             "brier": "Brier ($\\downarrow$)"}
    icv = {"roc_auc": "0,5656", "balanced_accuracy": "0,5381", "f1_macro": "0,4121", "brier": "0,3342"}
    linhas = []
    for k, n in nomes.items():
        r = th.loc[k]
        p = r["p_wilcoxon"]
        linhas.append([n, f"{f(r.real_media, 4)} $\\pm$ {f(r.real_dp, 4)}", f"{f(r.acaso_media, 4)} $\\pm$ {f(r.acaso_dp, 4)}",
                       ("$<10^{-4}$" if p < 1e-4 else f(p, 4)), icv[k]])
    tabela("tab_ovr", "Métrica & OvR (média $\\pm$ DP) & Acaso (média $\\pm$ DP) & Valor-$p$ & IC original", linhas, "lcccc")
    M["OvrAUC"] = f(th.loc["roc_auc", "real_media"], 4)
    M["OvrAUCdp"] = f(th.loc["roc_auc", "real_dp"], 4)
    M["OvrBA"] = f(th.loc["balanced_accuracy", "real_media"], 4)

    # topografia
    tt = pd.read_csv(R / "Stability_Tests" / "tables" / "topografia_testes.csv", index_col=0).iloc[:, 0]
    M["TopoN"] = int(tt["n_selecoes"])
    M["TopoChi"] = f(tt["chi2"], 1)
    M["TopoGl"] = int(tt["gl"])
    M["TopoP"] = f(tt["p"], 2)
    M["TopoOmega"] = f(tt["omega"], 3)
    M["TopoEsp"] = f(tt["pct_esperadas_menor_5"], 0) + "\\%"
    M["TopoPerm"] = f(tt["p_perm_voluntario"], 2)
    M["TopoRegP"] = f(tt["regiao_p"], 2)
    M["TopoRegPerm"] = f(tt["regiao_p_perm_voluntario"], 2)
    M["TopoICChi"] = f(tt["ic_chi2"], 1)
    M["TopoICp"] = f(tt["ic_p"], 4)
    M["TopoICV"] = f(tt["ic_v_cramer"], 3)
    M["TopoICDesc"] = int(tt["ic_descartadas"])
    M["TopoICN"] = int(tt["ic_n_selecoes"])
    z = pd.read_csv(R / "Stability_Tests" / "tables" / "topografia_residuos.csv", index_col=0)
    M["ZFtres"] = f(z.loc["F3", "Direita"], 2)
    M["NZsig"] = int((z.abs() > 1.96).to_numpy().sum())
    fp = pd.read_csv(R / "Stability_Tests" / "tables" / "topografia_fisher_pares.csv")
    tabela("tab_fisher", "Comparação (regiões) & $p$ (Fisher, Monte Carlo) & $p$ Bonferroni & IC original ($p$ ajustado)",
           [[r.comparacao, f(r.p_fisher, 4), f(r.p_bonferroni, 4), ic_] for r, ic_ in
            zip(fp.itertuples(), ["0,2710", "0,0447", "0,0006"])], "lccc")
    sens = pd.read_csv(R / "Sensitivity" / "tabelas" / "comparacao_versoes.csv")
    s20 = sens.iloc[1]
    M["SensVinteP"] = f(s20["chi2_p"], 3)
    M["SensVinteICp"] = f(s20["ic_p"], 4)
    M["SensVinteICV"] = f(s20["ic_v_cramer"], 4)
    M["SensVinteK"] = f(s20["k_medio"], 3)
    tabela("tab_sens", "Versão & casos & $k$ médio & AUC teste & $p$ ($\\chi^2$) & $p$ (perm.) & $p$ (proc. IC) & $V$ (proc. IC)",
           [[r.versao, r.n_casos, f(r.k_medio, 3), f(r.auc_teste_medio, 3), f(r.chi2_p, 3), f(r.p_perm_voluntario, 3),
             f(r.ic_p, 4), f(r.ic_v_cramer, 3)] for r in sens.itertuples()], "lrrrrrrr")


def suficiencia(M):
    tab = pd.read_csv(R / "Stability_Tests" / "tables" / "resumo_geral.csv")
    from ..validation.suficiencia import resumir
    rs = resumir(tab).set_index("target")
    cols = ["bin_direita", "bin_esquerda", "bin_meio"]
    linhas_def = [
        ("Estrutura do modelo", None, None),
        ("Número de casos", "n", 0), ("$k$ médio de vizinhos", "k_medio", 2), ("Redução dimensional (\\%)", "reducao_pct", 2),
        ("KL médio", "kl_mean", 4),
        ("Desempenho médio (reduzido $-$ completo)", None, None),
        ("$\\Delta$Acurácia", "delta_acc", 4), ("$\\Delta$Log-Loss", "delta_logloss", 4),
        ("Vitórias em acurácia (\\%)", "vitorias_acc_pct", 1), ("Vitórias em Log-Loss (\\%)", "vitorias_logloss_pct", 1),
        ("Testes de equivalência (\\% com $p>0{,}05$)", None, None),
        ("Diebold--Mariano", "dm_aprov_pct", 1), ("Wilcoxon probabilístico (blocos)", "wilcoxon_aprov_pct", 1),
        ("Razão de verossimilhança (MBB)", "lr_aprov_pct", 1),
        ("Comparações novas", None, None),
        ("Log-Loss reduzido $-$ nulo", "delta_logloss_vs_nulo", 4), ("\\% reduzido pior que o nulo", "pct_reduzido_pior_que_nulo", 1),
        ("\\% completo pior que o nulo", "pct_completo_pior_que_nulo", 1),
        ("\\% vizinhanças aleatórias melhores", "aleatorias_melhores_pct", 1),
    ]
    linhas = []
    for nome, chave, d in linhas_def:
        if chave is None:
            linhas.append([f"\\multicolumn{{4}}{{l}}{{\\textit{{{nome}}}}}"])
            continue
        linhas.append([nome] + [f(rs.loc[c, chave], d) if d else int(rs.loc[c, chave]) for c in cols])
    tabela("tab_suf", "Indicador & Direita & Esquerda & Meio", linhas, "lrrr")
    g = rs.loc["gk_ch"]
    conj = tab[tab.target == "gk_ch"]
    M["ConjK"] = f(g["k_medio"], 2)
    M["ConjRed"] = f(g["reducao_pct"], 2) + "\\%"
    M["ConjRet"] = f(g["retencao_ll_pct"], 2) + "\\%"
    M["ConjKL"] = f(g["kl_mean"], 4)
    M["ConjDAcc"] = f(g["delta_acc"], 4)
    M["ConjDLL"] = f(g["delta_logloss"], 4)
    M["ConjTostAcc"] = f(g["tost_acc_p"], 4)
    M["ConjTostLL"] = f(g["tost_logloss_p"], 4)
    M["ConjVsNulo"] = f(g["delta_logloss_vs_nulo"], 4)
    M["ConjVsNuloAbs"] = f(abs(g["delta_logloss_vs_nulo"]), 4)
    M["ConjPiorNulo"] = f(g["pct_reduzido_pior_que_nulo"], 0) + "\\%"
    M["ConjCompPiorNulo"] = f(g["pct_completo_pior_que_nulo"], 0) + "\\%"
    M["ConjAleat"] = f(g["aleatorias_melhores_pct"], 0) + "\\%"
    M["ConjWilNuloP"] = f(g["wilcoxon_vs_nulo_p"], 3)
    b = rs.loc[cols]
    M["BinPiorNulo"] = f(b["pct_reduzido_pior_que_nulo"].mean(), 0) + "\\%"
    M["BinCompPiorNulo"] = f(b["pct_completo_pior_que_nulo"].mean(), 0) + "\\%"
    M["BinAleat"] = f(b["aleatorias_melhores_pct"].mean(), 0) + "\\%"
    bb = tab[tab.target != "gk_ch"]["random_better_share"]
    M["AleatBaixo"] = int((bb < 0.2).sum())
    M["AleatAlto"] = int((bb > 0.8).sum())
    M["BinDMAprov"] = f(b["dm_aprov_pct"].mean(), 0) + "\\%"
    conj_tab = [
        ["Número médio de eletrodos", f(g["k_medio"], 2), "4,40"],
        ["Redução dimensional", f(g["reducao_pct"], 2) + "\\%", "86,25\\%"],
        ["Retenção da log-verossimilhança", f(g["retencao_ll_pct"], 2) + "\\%", "101,32\\%"],
        ["KL médio", f(g["kl_mean"], 4), "0,0365"],
        ["$\\Delta$Acurácia (reduzido $-$ completo); TOST $\\pm0{,}02$", f"{f(g['delta_acc'], 4)}; $p={f(g['tost_acc_p'], 4)}$", "0,0071; $p=0{,}0409$"],
        ["$\\Delta$Log-Loss; TOST $\\pm0{,}02$", f"{f(g['delta_logloss'], 4)}; $p={f(g['tost_logloss_p'], 4)}$", "$-$0,0143; $p=0{,}0268$"],
        ["Log-Loss reduzido $-$ nulo (sem EEG)", f(g["delta_logloss_vs_nulo"], 4), "não avaliado"],
        ["Casos com reduzido pior que o nulo", f(g["pct_reduzido_pior_que_nulo"], 0) + "\\%", "não avaliado"],
        ["Vizinhanças aleatórias melhores", f(g["aleatorias_melhores_pct"], 0) + "\\%", "não avaliado"],
    ]
    tabela("tab_conj", "Indicador & tangara (19 vol.) & IC original (20 vol.)", conj_tab, "lcc")
    del conj


def redes(M):
    gt = pd.read_csv(R / "Graph_Analysis" / "tabelas" / "grafos_por_voluntario.csv")
    M["GArestas"] = f(gt["n_arestas"].mean(), 1)
    M["GArestasMin"], M["GArestasMax"] = int(gt["n_arestas"].min()), int(gt["n_arestas"].max())
    M["GGrau"] = f(gt["grau_medio"].mean(), 2)
    M["GC"] = f(gt["c"].median(), 2)
    M["GJacc"] = f(gt["jaccard_boot"].mean(), 2)
    fis = pd.read_csv(R / "Graph_Analysis" / "tabelas" / "adjacencia_fisica.csv")
    M["GVizPct"] = pct(fis["pct_arestas_adjacentes"].mean(), 0)
    M["GParPct"] = pct(fis["pct_pares_adjacentes"].mean(), 0)
    M["GPAdj"] = f(fis["p_aresta_adjacente"].mean(), 2)
    M["GPNaoAdj"] = f(fis["p_aresta_nao_adjacente"].mean(), 3)
    ah = pd.read_csv(R / "Graph_Analysis" / "tabelas" / "arestas_honestas.csv")
    M["HonConf"] = pct(ah["pct_confirmadas"].mean(), 0)
    M["HonMin"] = pct(ah["pct_confirmadas"].min(), 0)
    cv = pd.read_csv(R / "Graph_Analysis" / "tabelas" / "convergencia_grafos.csv").groupby("m")["jaccard_full"].mean()
    M["ConvCentoCinq"], M["ConvTrezentos"] = f(cv.loc[150], 2), f(cv.loc[300], 2)
    M["ConvMil"] = f(cv.loc[1050], 2)
    est = (R / "Graph_Analysis" / "tabelas" / "estrutura_consenso.txt").read_text()
    import re as _re
    dm = _re.search(r"diameter / mean path \.+ (\d+) / ([\d.]+)", est)
    M["ConsDiam"] = dm.group(1) if dm else "--"
    M["ConsCaminho"] = f(float(dm.group(2)), 2) if dm else "--"
    M["GCom"] = f(gt["n_comunidades"].mean(), 1)
    M["GMod"] = f(gt["modularidade"].mean(), 2)
    M["GComSig"] = int((gt["p_comunidades"] < 0.05).sum())
    M["GARI"] = f(gt["ari_regioes"].mean(), 2)
    M["GNMI"] = f(gt["nmi_regioes"].mean(), 2)
    M["GMudSig"] = int((gt["p_mudanca_metades"] < 0.05).sum())
    M["GJaccMetades"] = f(gt["jaccard_entre"].mean(), 2)
    F = pd.read_csv(R / "Graph_Analysis" / "tabelas" / "frequencia_arestas.csv", index_col=0)
    iu = np.triu_indices(len(F), 1)
    v = F.to_numpy()[iu]
    M["ConsArestas"] = int((v >= 0.5).sum())
    M["ConsTodos"] = int((v >= 0.999).sum())
    M["ConsNenhum"] = int((v == 0).sum())
    alt = pd.read_csv(R / "Graph_Analysis" / "tabelas" / "consenso_vs_particoes.csv", index_col=0)
    M["ConsARIReg"] = f(alt.loc["regioes", "ari"], 2)
    M["ConsARIHemi"] = f(alt.loc["hemisferio", "ari"], 2)
    M["ConsARIHAP"] = f(alt.loc["hemisferio_x_ap", "ari"], 2)
    M["ConsNMIHAP"] = f(alt.loc["hemisferio_x_ap", "nmi"], 2)
    com = pd.read_csv(R / "Graph_Analysis" / "tabelas" / "comunidades_consenso.csv", index_col=0).iloc[:, 0]
    M["ConsNCom"] = com.nunique()
    top = sorted(zip(v, [f"{F.index[i]}--{F.columns[j]}" for i, j in zip(*iu)]), reverse=True)[:5]
    M["ConsTop"] = ", ".join(f"{n} ({f(100 * x, 0)}\\%)" for x, n in top)
    linhas = []
    for c, g in com.groupby(com):
        linhas.append([int(c) + 1, len(g), ", ".join(g.index)])
    tabela("tab_comunidades", "Comunidade & Eletrodos & Membros", linhas, "clp{10cm}")

    vt = R / "Graph_Analysis" / "tabelas"
    for nome, tag in [("conectividade", "Con"), ("vizinhancas", "Viz")]:
        t = pd.read_csv(vt / f"grafo_voluntarios_{nome}_testes.csv", index_col=0)
        cm = pd.read_csv(vt / f"grafo_voluntarios_{nome}_comunidades.csv", index_col=0).iloc[:, 0]
        M[f"UG{tag}Com"] = cm.nunique()
        M[f"UG{tag}MinP"] = f(np.nanmin(t[["homofilia_p", "mantel_p"]].to_numpy()), 3)
        M[f"UG{tag}HomEEGp"] = f(t.loc["auc_eeg", "homofilia_p"], 3)
        M[f"UG{tag}MantelEEGp"] = f(t.loc["auc_eeg", "mantel_p"], 3)
        M[f"UG{tag}MinPComp"] = f(np.nanmin(t.drop(index="auc_eeg")[["homofilia_p", "mantel_p"]].to_numpy()), 2)
        linhas = [[{"acerto": "Taxa de acerto", "rt_mediano": "TR mediano", "auc_contexto": "AUC do contexto",
                    "auc_eeg": "AUC do EEG"}[i], f(r.homofilia_razao, 2), f(r.homofilia_p, 3), f(r.mantel_r, 3), f(r.mantel_p, 3)]
                  for i, r in t.iterrows()]
        tabela(f"tab_ug_{nome}", "Atributo & Homofilia (razão) & $p$ & Mantel $r$ & $p$", linhas, "lrrrr")
    mt = pd.read_csv(vt / "mantel_conectividade_vizinhancas.csv", index_col=0).iloc[:, 0]
    M["UGMantelR"] = f(float(mt.get("r", mt.get("statistic", np.nan))), 3)
    M["UGMantelP"] = f(float(mt["p_value"]), 3)


def contexto(M):
    ct = pd.read_csv(R / "Context_Analysis" / "tabelas" / "contexto_por_voluntario.csv")
    te = pd.read_csv(R / "Context_Analysis" / "tabelas" / "testes_contexto.csv")
    M["CtxAUC"] = f(ct["contexto_roc_auc"].mean(), 3)
    M["CtxAUCmin"] = f(ct["contexto_roc_auc"].min(), 3)
    M["EEGAUC"] = f(ct["eeg_ic_roc_auc"].mean(), 3)
    M["CtxEEGAUC"] = f(ct["contexto_eeg_roc_auc"].mean(), 3)
    d = ct["contexto_eeg_roc_auc"] - ct["contexto_roc_auc"]
    M["CtxDelta"] = f(d.mean(), 4)
    r = te[(te.comparacao.str.startswith("contexto+EEG")) & (te.metrica == "roc_auc")].iloc[0]
    M["CtxDeltaP"] = f(r.p_wilcoxon, 3)
    r = te[(te.comparacao.str.startswith("contexto+EEG")) & (te.metrica == "logloss")].iloc[0]
    M["CtxDeltaLL"] = f(r.delta_medio, 4)
    M["CtxDeltaLLP"] = f(r.p_wilcoxon, 3)
    from statsmodels.stats.multitest import multipletests
    rej = multipletests(ct["lr_p"], method="fdr_bh")[0]
    M["CtxLRSig"] = int((ct["lr_p"] < 0.05).sum())
    M["CtxLRBH"] = int(rej.sum())
    M["AUCPrev"] = f(ct["auc_eeg32_chute_anterior"].mean(), 3)
    M["AUCCur"] = f(ct["auc_eeg32_chute_atual"].mean(), 3)
    M["AUCEsc"] = f(ct["auc_eeg32_escolha"].mean(), 3)
    for g, tag in [("g_sem_ajuste", "Sem"), ("g_ajustado", "Aj"), ("g_ctx_no", "No")]:
        M[f"Grau{tag}"] = f(ct[f"{g}_grau_escolha"].mean(), 2)
        M[f"Grau{tag}Zero"] = int((ct[f"{g}_grau_escolha"] == 0).sum())
    lig = ct["eeg_ligado_ao_contexto"].map(ast.literal_eval)
    M["EEGLigCtx"] = int((lig.map(len) > 0).sum())
    viz_no = ct["g_ctx_no_vizinhos"].map(ast.literal_eval)
    M["EscCtxViz"] = int(viz_no.map(lambda lst: any(x.startswith("chute") for x in lst)).sum())
    it = pd.read_csv(R / "Context_Analysis" / "tabelas" / "interacoes_eletrodo_direcao.csv")
    w = it.pivot_table(index=["vol", "alvo", "eletrodo"], columns="condicao", values=["p_wald", "lambda"])
    M["IntN"] = len(w)
    M["IntSigMarg"] = int((w[("p_wald", "marginal")] < 0.05).sum())
    M["IntSigCtx"] = int((w[("p_wald", "contexto")] < 0.05).sum())
    M["IntPctMarg"] = pct(np.mean(w[("p_wald", "marginal")] < 0.05), 0)
    M["IntPctCtx"] = pct(np.mean(w[("p_wald", "contexto")] < 0.05), 0)
    M["IntLamMarg"] = f(w[("lambda", "marginal")].abs().median(), 2)
    M["IntLamCtx"] = f(w[("lambda", "contexto")].abs().median(), 2)


def estabilidade(M):
    st = pd.read_csv(R / "Stability_Tests" / "tables" / "estabilidade_vizinhancas.csv")
    M["StabRef"] = pct(st["freq_referencia"].mean(), 0)
    M["StabRefMeio"] = int((st["freq_referencia"] >= 0.5).sum())
    M["StabRefMax"] = pct(st["freq_referencia"].max(), 0)
    M["StabPrim"] = pct(st["freq_primeiro"].mean(), 0)
    M["StabJacc"] = f(st["jaccard_medio"].mean(), 2)
    M["StabMetades"] = f(st["jaccard_metades"].mean(), 2)
    M["StabMetadesZero"] = int((st["jaccard_metades"] == 0).sum())
    M["StabBloco"] = int(st["bloco"].median())
    mx = pd.read_csv(R / "Stability_Tests" / "tables" / "mixing_por_eletrodo.csv")
    M["MixTotal"] = len(mx)
    M["MixCurta"] = int((mx["verdict"] == "short memory").sum())
    M["MixLenta"] = int((mx["verdict"] == "slow mixing").sum())
    M["MixLentaVol"] = mx.loc[mx["verdict"] == "slow mixing", "vol"].nunique()
    acf = pd.read_csv(R / "Stability_Tests" / "tables" / "acf_lag1_eeg.csv", index_col=0)
    M["ACFmedia"] = f(acf.to_numpy().mean(), 2)
    M["ACFmin"], M["ACFmax"] = f(acf.to_numpy().min(), 2), f(acf.to_numpy().max(), 2)


def comportamento(M):
    from ..dados import carregar
    ac = [carregar(v).taxa_acerto for v in C.VOLUNTARIOS]
    M["AcertoMedio"] = pct(np.mean(ac), 1)
    M["AcertoMin"], M["AcertoMax"] = pct(min(ac), 1), pct(max(ac), 1)
    v9, v9r = carregar("vol09"), carregar("vol09", realinhar=True)
    M["NoveAcerto"] = pct(v9.taxa_acerto, 1)
    M["NoveRealinhado"] = pct(v9r.taxa_acerto, 1)
    M["NoveCoincide"] = pct(np.mean(v9.gk_ch[1:] == v9.taker_ch[:-1]), 1)


def revisao(M):
    rv = pd.read_csv(R / "Review" / "tabelas" / "vazamento_resumo.csv", index_col=0)
    for cen, tag in [("chute_t", "Atual"), ("chute_t-1", "Ant"), ("chute_t+1", "Seg"), ("escolha_t", "Esc")]:
        M[f"Vaz{tag}"] = f(rv.loc[cen, "pct_p05"], 1) + "\\%"
        M[f"Vaz{tag}Um"] = f(rv.loc[cen, "pct_p01"], 1) + "\\%"
        M[f"Vaz{tag}Sinal"] = f(rv.loc[cen, "pct_sinal_pos_sig"], 0) + "\\%"
        M[f"Vaz{tag}Bin"] = ("$< 10^{-10}$" if rv.loc[cen, "binom_p"] < 1e-10 else f(rv.loc[cen, "binom_p"], 3))
    M["VazTestes"] = int(rv.loc["chute_t", "testes"])
    M["VazAntSinalNeg"] = f(100 - rv.loc["chute_t-1", "pct_sinal_pos_sig"], 0) + "\\%"
    pe = pd.read_csv(R / "Review" / "tabelas" / "vazamento_por_eletrodo.csv", index_col=0)
    top = pe["chute_t"].sort_values(ascending=False).head(4)
    M["VazTopEletrodos"] = ", ".join(f"{e} ({f(100 * x, 0)}\\%)" for e, x in top.items())


def comportamento_tarefa(M):
    bt = pd.read_csv(R / "Behavior_Analysis" / "tabelas" / "contexto_aprendido.csv")
    tt = pd.read_csv(R / "Behavior_Analysis" / "tabelas" / "testes_aprendizagem.csv", index_col=0).iloc[:, 0]
    viz = bt["vizinhanca"].map(ast.literal_eval)
    M["BehIdeal"] = int((viz.map(lambda lst: lst == ["chute_t-1"])).sum())
    M["BehUsaUm"] = int(viz.map(lambda lst: "chute_t-1" in lst).sum())
    M["BehUsaDois"] = int(viz.map(lambda lst: any(x.endswith("t-2") for x in lst)).sum())
    M["BehUsaEsc"] = int(viz.map(lambda lst: any(x.startswith("escolha") for x in lst)).sum())
    M["BehPdois"] = f(bt["p2_dado_0"].mean(), 2)
    M["BehPdoisMin"], M["BehPdoisMax"] = f(bt["p2_dado_0"].min(), 2), f(bt["p2_dado_0"].max(), 2)
    M["BehPvsSete"] = f(tt["p2_dado_0_vs_0.7"], 2)
    M["BehPvsUm"] = pval(tt["p2_dado_0_vs_1"]).replace("= ", "")
    M["BehDet"] = f(bt["acerto_deterministico"].mean(), 2)
    M["BehDetUm"], M["BehDetDois"] = f(bt["acerto_deterministico_m1"].mean(), 2), f(bt["acerto_deterministico_m2"].mean(), 2)
    M["BehDetP"] = f(tt["acerto_det_m1_vs_m2"], 4)
    M["BehPdoisUm"], M["BehPdoisDois"] = f(bt["p2_dado_0_m1"].mean(), 2), f(bt["p2_dado_0_m2"].mean(), 2)
    M["BehPdoisP"] = f(tt["p2_dado_0_m1_vs_m2"], 2)


def seletores(M):
    cx = R / "Complexity_Analysis" / "tabelas"
    rs = pd.read_csv(cx / "seletores_resumo.csv", index_col=0)
    for k, tag in [("exaustivo", "Ex"), ("aninhado", "An"), ("guloso_kl", "Gu"), ("recozimento", "Rec")]:
        M[f"Sel{tag}K"] = f(rs.loc[k, "k"], 2)
        M[f"Sel{tag}Jac"] = f(rs.loc[k, "jaccard_ic"], 2)
        M[f"Sel{tag}Pior"] = pct(rs.loc[k, "pct_pior_nulo"], 0)
        M[f"Sel{tag}Vazia"] = pct(rs.loc[k, "pct_vazia"], 0)
        M[f"Sel{tag}AUC"] = f(rs.loc[k, "auc"], 3)
    rm = pd.read_csv(cx / "multiclasse_direta_resumo.csv", index_col=0)
    for k, tag in [("uniao_binarias", "Un"), ("multiclasse_direta", "Dir"), ("multiclasse_aninhada", "MAn")]:
        M[f"MC{tag}K"] = f(rm.loc[k, "k"], 2)
        M[f"MC{tag}Pior"] = pct(rm.loc[k, "pct_pior_nulo"], 0)
        M[f"MC{tag}AUC"] = f(rm.loc[k, "auc"], 3)
        M[f"MC{tag}DLL"] = f(rm.loc[k, "logloss"] - rm.loc[k, "logloss_nulo"], 4)


def gerar():
    M = Macros()
    for etapa in (replicacao, suficiencia, redes, contexto, estabilidade, comportamento, revisao,
                  comportamento_tarefa, seletores):
        try:
            etapa(M)
        except FileNotFoundError as exc:
            print(f"[numeros] {etapa.__name__}: falta {exc.filename}")
    M.salvar()
    print(f"[numeros] {len(M.linhas)} macros em {GEN / 'numeros.tex'}")


if __name__ == "__main__":
    gerar()

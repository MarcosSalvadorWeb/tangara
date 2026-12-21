"""Efeito da regularização (c0) e da cardinalidade máxima (k_max): Seções 2.3.1-2.3.2 e Tabela A.1.

Lê os resultados de ``estimacao.py`` e produz:

* Tabela 2.1 — distribuição de k escolhido por c0 (sobre voluntários, direções e k_max = 1..6);
* Tabela A.1 — Delta LL de validação por (k_max, c0) nos dois modos (``legacy`` = IC; ``nested``);
* escolha automática do tangara por caso (regras ``best`` e ``one_se`` na validação aninhada);
* figuras ``DeltaLLXc``, ``K_escolhido`` e ``legacy_vs_nested``.
"""

from __future__ import annotations

import pandas as pd

from .. import config as C
from .estimacao import carregar_resultados


def tabela_k(caminho: pd.DataFrame) -> pd.DataFrame:
    t = pd.crosstab(caminho["k_escolhido"], caminho["c0"], normalize="columns") * 100
    return t.reindex(range(1, C.K_MAX_CAMINHO + 1), fill_value=0.0)


def k_livre(caminho: pd.DataFrame) -> pd.DataFrame:
    """k*(c0): vizinhança escolhida sem teto efetivo (k_max = 6)."""
    s = caminho[caminho.k_max == C.K_MAX_CAMINHO]
    return pd.crosstab(s["k_escolhido"], s["c0"], normalize="columns").mul(100).reindex(
        range(1, C.K_MAX_CAMINHO + 1), fill_value=0.0)


def tabela_delta_ll(cv: pd.DataFrame, estrategia: str) -> pd.DataFrame:
    d = cv[cv.estrategia == estrategia].copy()
    d["ll"] = d["val_log_likelihood_mean"]
    melhor = d.groupby(["ID", "Variavel", "k_max"])["ll"].transform("max")
    d["delta_ll"] = melhor - d["ll"]
    t = d.pivot_table(index="k_max", columns="c0", values="delta_ll", aggfunc="mean")
    t.loc["MÉDIA"] = t.mean()
    return t


def maxtrain(caminho: pd.DataFrame) -> pd.DataFrame:
    """Modo MAXTRAIN da IC: vizinhança escolhida no treino inteiro e avaliada nos folds temporais
    (``tg.cross_validate_neighborhood``). É o critério da Tabela A.1 original; como a escolha usa
    os mesmos dados dos folds, é otimista."""
    import tangara as tg

    from ..dados import carregar
    from .estimacao import cv_temporal

    linhas = []
    for (vol, alvo), g in caminho.groupby(["ID", "Variavel"]):
        v = carregar(vol)
        ntr = int(C.PCT_TREINO * len(v.gk_ch))
        X, y = v.X.iloc[:ntr], v.alvo(alvo)[:ntr]
        memo = {}
        for r in g[g.k_max <= max(C.GRADE_KMAX)].itertuples():
            chave = tuple(r.vizinhos)
            if chave not in memo:
                memo[chave] = tg.cross_validate_neighborhood(X, y, list(chave), cv=cv_temporal())["ll_val"].mean()
            linhas.append({"ID": vol, "Variavel": alvo, "c0": r.c0, "k_max": r.k_max, "LL_CV_MEAN": memo[chave]})
    d = pd.DataFrame(linhas)
    d["delta_ll"] = d.groupby(["ID", "Variavel", "k_max"])["LL_CV_MEAN"].transform("max") - d["LL_CV_MEAN"]
    t = d.pivot_table(index="k_max", columns="c0", values="delta_ll", aggfunc="mean")
    t.loc["MÉDIA"] = t.mean()
    return t


def ll_por_kmax(cv: pd.DataFrame) -> pd.DataFrame:
    """Verossimilhança de validação média por k_max e modo (c0 = 0,3)."""
    d = cv[cv.c0 == C.C0_FINAL]
    return d.pivot_table(index="k_max", columns="estrategia", values="val_log_likelihood_mean", aggfunc="mean")


def escolha_automatica(cv: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for (vol, alvo), g in cv[cv.estrategia == "nested"].groupby(["ID", "Variavel"]):
        g = g.reset_index(drop=True)
        i = g["val_log_likelihood_mean"].idxmax()
        lim = g.loc[i, "val_log_likelihood_mean"] - g.loc[i, "val_log_likelihood_se"]
        ok = g[g["val_log_likelihood_mean"] >= lim].sort_values(["mean_k", "c0"], ascending=[True, False])
        j = ok.index[0]
        linhas.append({"ID": vol, "Variavel": alvo, "best_c0": g.loc[i, "c0"], "best_kmax": g.loc[i, "k_max"],
                       "best_mean_k": g.loc[i, "mean_k"], "onese_c0": g.loc[j, "c0"],
                       "onese_kmax": g.loc[j, "k_max"], "onese_mean_k": g.loc[j, "mean_k"]})
    return pd.DataFrame(linhas)


def rodar(res=None, plot=True):
    res = res or carregar_resultados()
    caminho = pd.concat([r["caminho"] for r in res], ignore_index=True)
    cv = []
    for r in res:
        for est, b in r["buscas"].items():
            cv.append(b["cv_results"].assign(ID=r["vol"], Variavel=r["alvo"], estrategia=est))
    cv = pd.concat(cv, ignore_index=True)
    out = C.pasta("Complexity_Analysis", "tabelas")
    tk, tl = tabela_k(caminho), k_livre(caminho)
    dl = {"maxtrain": maxtrain(caminho), **{e: tabela_delta_ll(cv, e) for e in ("legacy", "nested")}}
    auto = escolha_automatica(cv)
    llk = ll_por_kmax(cv)
    tk.to_csv(out / "distribuicao_k_por_c0.csv")
    tl.to_csv(out / "k_livre_por_c0.csv")
    for e, t in dl.items():
        t.to_csv(out / f"delta_ll_kmax_c0_{e}.csv")
    auto.to_csv(out / "escolha_automatica_tangara.csv", index=False)
    llk.to_csv(out / "ll_validacao_por_kmax.csv")
    resumo = caminho.groupby(["c0", "k_max"]).agg(
        n_resultados=("ID", "size"), LL_Teste_mean=("LL_Teste", "mean"), AUC_mean=("AUC_Teste", "mean"),
        LogLoss_mean=("LogLoss_Teste", "mean"), k_escolhido_mean=("k_escolhido", "mean")).reset_index()
    resumo.to_csv(out / "analise_complexidade_k_resumo.csv", index=False)
    if plot:
        from ..reporting import fig_estrutura as F
        F.delta_ll(dl)
        F.k_escolhido(tk, tl)
        F.legacy_vs_nested(cv, resumo)
    return {"tabela_k": tk, "k_livre": tl, "delta_ll": dl, "auto": auto, "ll_kmax": llk, "resumo": resumo}


if __name__ == "__main__":
    r = rodar()
    for k in ("tabela_k", "k_livre", "ll_kmax"):
        print(k)
        print(r[k].round(2))
    print(r["delta_ll"]["maxtrain"].round(3))
    print(r["delta_ll"]["legacy"].round(3))
    print(r["delta_ll"]["nested"].round(3))
    print(r["auto"].describe().round(2))

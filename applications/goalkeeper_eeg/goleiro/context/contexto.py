"""Ajuste pelo contexto da tarefa: o EEG acrescenta informação além dos chutes anteriores?

No Jogo do Goleiro o próximo chute é gerado por uma árvore de contextos a partir dos chutes
anteriores, e as pessoas aprendem essa regra. A IC não incluía o contexto em nenhum modelo; aqui
ele entra de três formas:

1. **Predição** (teste 30%): OvR só com contexto, só com as vizinhanças EEG da IC e com ambos;
   razão de verossimilhança (treino) do EEG dado o contexto, por voluntário.
2. **Grafos conjuntos** (``tg.fit_graph``): EEG + escolha, sem e com ``adjust_for`` = contexto, e um
   grafo com o contexto como nó (mostra se o EEG se liga ao chute anterior).
3. **Interações** (``tg.test_interaction``): para cada eletrodo selecionado na IC, a interação com a
   direção escolhida sem condicionar e condicionando no contexto.
"""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder

import tangara as tg

from .. import config as C
from ..dados import carregar
from ..prediction.multiclasse import metricas, ovr, vizinhancas

warnings.filterwarnings("ignore")
CACHE = C.pasta("_cache", "contexto")


def dummies(ctx: pd.DataFrame) -> pd.DataFrame:
    enc = OneHotEncoder(drop="first", sparse_output=False).fit(ctx)
    return pd.DataFrame(enc.transform(ctx), columns=enc.get_feature_names_out(), index=ctx.index)


def lr_eeg_dado_contexto(v, viz_uniao):
    """Razão de verossimilhança no treino: multinomial(gk_ch ~ contexto) vs (~ contexto + EEG)."""
    ntr = int(C.PCT_TREINO * len(v.gk_ch))
    Dc = dummies(v.contexto())
    y = v.gk_ch[:ntr]
    m0 = LogisticRegression(max_iter=3000, C=1e6).fit(Dc.iloc[:ntr], y)
    F = pd.concat([Dc, v.X[viz_uniao]], axis=1)
    m1 = LogisticRegression(max_iter=3000, C=1e6).fit(F.iloc[:ntr], y)
    ll0 = -log_loss(y, m0.predict_proba(Dc.iloc[:ntr]), normalize=False)
    ll1 = -log_loss(y, m1.predict_proba(F.iloc[:ntr]), normalize=False)
    gl = 2 * len(viz_uniao)
    lr = 2 * (ll1 - ll0)
    return lr, gl, stats.chi2.sf(lr, gl)


def grafo_info(r, no="escolha"):
    A = r.adjacency
    viz = list(A.index[A.loc[no] == 1]) if no in A.index else []
    return {"grau": len(viz), "vizinhos": viz, "c": float(r.params.get("c", np.nan)), "adjacency": A}


def analisar_voluntario(vol: str, viz: dict) -> dict:
    arq = CACHE / f"{vol}.pkl"
    if arq.exists():
        return pickle.loads(arq.read_bytes())
    v = carregar(vol)
    ctx = v.contexto()
    Dc = dummies(ctx)
    uniao = sorted({e for lst in viz.values() for e in lst})
    out = {"vol": vol}

    # 1. predição
    for nome, extra, viz_ in [("contexto", Dc, {}), ("eeg_ic", None, viz), ("contexto_eeg", Dc, viz)]:
        y, P = ovr(vol, viz_, extra=extra)
        m = metricas(y, P)
        out.update({f"{nome}_{k}": val for k, val in m.items()})
        out[f"{nome}_logloss"] = log_loss(y, P, labels=[0, 1, 2])
    out["lr_eeg"], out["lr_gl"], out["lr_p"] = lr_eeg_dado_contexto(v, uniao)
    # o EEG prevê o chute anterior e o chute atual (ainda não visto) tão bem quanto a escolha?
    ntr = int(C.PCT_TREINO * len(v.gk_ch))
    for nome, alvo in [("chute_anterior", ctx["chute_t-1"].to_numpy()), ("chute_atual", v.taker_ch),
                       ("escolha", v.gk_ch)]:
        m = LogisticRegression(max_iter=3000).fit(v.X.iloc[:ntr], alvo[:ntr])
        out[f"auc_eeg32_{nome}"] = roc_auc_score(alvo[ntr:], m.predict_proba(v.X.iloc[ntr:]), multi_class="ovr")

    # 2. grafos conjuntos
    Z = v.X.copy()
    Z["escolha"] = v.gk_ch
    g1 = tg.fit_graph(Z, tune=True, random_state=C.SEED, n_jobs=1, progress=False)
    g2 = tg.fit_graph(Z, tune=True, random_state=C.SEED, n_jobs=1, progress=False, adjust_for=ctx)
    Z3 = Z.join(ctx)
    g3 = tg.fit_graph(Z3, tune=True, random_state=C.SEED, n_jobs=1, progress=False)
    out["g_sem_ajuste"], out["g_ajustado"], out["g_ctx_no"] = grafo_info(g1), grafo_info(g2), grafo_info(g3)
    A3 = g3.adjacency
    out["eeg_ligado_ao_contexto"] = sorted({e for c in ctx.columns for e in A3.index[A3.loc[c] == 1]
                                           if e in v.X.columns})

    # 3. interações eletrodo-direção, sem e com contexto
    inter = []
    for alvo, eletrodos_ in viz.items():
        W = v.X.copy()
        W["alvo"] = v.alvo(alvo)
        for e in eletrodos_:
            for cond, adj in [("marginal", None), ("contexto", ctx)]:
                t = tg.test_interaction(W, e, "alvo", conditioning=[], n_perm=0, n_boot=200,
                                        random_state=C.SEED, adjust_for=adj)
                inter.append({"vol": vol, "alvo": alvo, "eletrodo": e, "condicao": cond,
                              "lambda": float(np.ravel(t.table["lambda"])[0]) if "lambda" in t.table else np.nan,
                              "p_wald": float(t.p_wald), "p": float(t.p_value)})
    out["interacoes"] = pd.DataFrame(inter)
    arq.write_bytes(pickle.dumps(out))
    return out


def rodar(n_jobs=C.N_JOBS):
    viz = vizinhancas()
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(analisar_voluntario)(v, viz[v]) for v in C.VOLUNTARIOS)
    escalares = [{k: val for k, val in r.items() if not isinstance(val, (dict, pd.DataFrame, list))} for r in res]
    tab = pd.DataFrame(escalares)
    for g in ("g_sem_ajuste", "g_ajustado", "g_ctx_no"):
        tab[f"{g}_grau_escolha"] = [r[g]["grau"] for r in res]
        tab[f"{g}_vizinhos"] = [r[g]["vizinhos"] for r in res]
    tab["eeg_ligado_ao_contexto"] = [r["eeg_ligado_ao_contexto"] for r in res]
    inter = pd.concat([r["interacoes"] for r in res])
    out = C.pasta("Context_Analysis", "tabelas")
    tab.to_csv(out / "contexto_por_voluntario.csv", index=False)
    inter.to_csv(out / "interacoes_eletrodo_direcao.csv", index=False)
    testes = []
    pares = [("eeg_ic", "contexto", "contexto vs EEG (IC)"), ("contexto_eeg", "contexto", "contexto+EEG vs contexto")]
    for a, b, rot in pares:
        for k in ("roc_auc", "logloss", "brier"):
            x, y = tab[f"{a}_{k}"], tab[f"{b}_{k}"]
            testes.append({"comparacao": rot, "metrica": k, "media_a": x.mean(), "media_b": y.mean(),
                           "delta_medio": (x - y).mean(), "p_wilcoxon": stats.wilcoxon(x, y).pvalue})
    testes = pd.DataFrame(testes)
    testes.to_csv(out / "testes_contexto.csv", index=False)
    return res, tab, inter, testes


if __name__ == "__main__":
    res, tab, inter, testes = rodar()
    print(testes.round(4).to_string())
    print(tab.filter(like="grau_escolha").describe())
    print(inter.groupby("condicao")[["p_wald"]].agg(lambda s: np.mean(s < 0.05)))

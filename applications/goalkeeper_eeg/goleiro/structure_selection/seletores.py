"""Outros estimadores de vizinhança do tangara nos mesmos dados (análise nova).

Para cada voluntário e direção (treino 70%, teste 30%):

* ``exaustivo``: c0 = 0,3, k_max = 3 (a vizinhança da IC);
* ``aninhado``: c0 e k_max escolhidos pelo próprio pacote (validação aninhada, regra de 1 erro-padrão);
* ``guloso_kl``: seletor guloso de Bresler com influência condicional KL e limiar qui-quadrado
  corrigido pela dependência temporal (``n_effective="auto"``);
* ``recozimento``: busca por *simulated annealing* com o mesmo critério do exaustivo.

E, para a escolha ternária, a vizinhança **multiclasse direta** (alvo com 3 estados, penalidade
c0 (|A|-1)|A|^k log n) comparada com a união das três vizinhanças binárias usada na IC.
"""

from __future__ import annotations

import ast
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import log_loss, roc_auc_score

import tangara as tg

from .. import config as C
from ..dados import carregar
from .estimacao import cv_temporal

warnings.filterwarnings("ignore")


def _jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def _avaliar(viz, Xtr, ytr, Xte, yte):
    m = tg.EmpiricalConditionalModel(neighbors=list(viz), alpha=C.ALPHA_LAPLACE).fit(Xtr, ytr)
    P = m.predict_proba(Xte)
    labels = sorted(np.unique(ytr))
    p0 = np.tile(np.bincount(ytr, minlength=len(labels)) / len(ytr), (len(yte), 1))
    auc = roc_auc_score(yte, P[:, 1]) if P.shape[1] == 2 else roc_auc_score(yte, P, multi_class="ovr")
    return {"auc": auc, "logloss": log_loss(yte, P, labels=labels), "logloss_nulo": log_loss(yte, p0, labels=labels)}


def caso(vol: str, alvo: str, viz_ic: list, params_auto: dict) -> list:
    v = carregar(vol)
    y = v.alvo(alvo)
    Xtr, Xte, ytr, yte = tg.temporal_train_test_split(v.X, y, train_size=C.PCT_TREINO)
    est = {
        "exaustivo": tg.MRFNeighborhoodSelector(c0=C.C0_FINAL, k_max=C.KMAX_FINAL),
        "aninhado": tg.MRFNeighborhoodSelector(c0=params_auto["c0"], k_max=params_auto["k_max"]),
        "guloso_kl": tg.KLGreedySelector(tau="chi2", level=0.01, n_effective="auto", max_degree=3),
        "recozimento": tg.MRFNeighborhoodSelector(c0=C.C0_FINAL, k_max=C.KMAX_FINAL, search="annealing",
                                                  random_state=C.SEED),
    }
    linhas = []
    for nome, s in est.items():
        s.fit(Xtr, ytr)
        viz = list(getattr(s, "neighbors_names_", []))
        linhas.append({"vol": vol, "alvo": alvo, "estimador": nome, "vizinhos": viz, "k": len(viz),
                       "jaccard_ic": _jac(viz, viz_ic), **_avaliar(viz, Xtr, ytr, Xte, yte)})
    return linhas


def multiclasse(vol: str, uniao: list) -> list:
    v = carregar(vol)
    y = v.gk_ch
    Xtr, Xte, ytr, yte = tg.temporal_train_test_split(v.X, y, train_size=C.PCT_TREINO)
    linhas = []
    for nome, viz in [("uniao_binarias", uniao),
                      ("multiclasse_direta", list(tg.MRFNeighborhoodSelector(c0=C.C0_FINAL, k_max=C.KMAX_FINAL)
                                                  .fit(Xtr, ytr).neighbors_names_)),
                      ("multiclasse_aninhada", list(tg.MRFSearchCV(tg.MRFNeighborhoodSelector(k_min=1),
                                                    space=tg.SearchSpace(c0=C.GRADE_C0, k_max=[1, 2, 3]),
                                                    cv=cv_temporal(), rule="one_se").fit(Xtr, ytr)
                                                    .best_estimator_.neighbors_names_))]:
        linhas.append({"vol": vol, "estimador": nome, "vizinhos": viz, "k": len(viz),
                       **_avaliar(viz, Xtr, ytr, Xte, yte)})
    return linhas


def rodar(n_jobs=C.N_JOBS):
    esc = pd.read_csv(C.METRICS / "Estimacao" / "modelos_escolhidos.csv")
    esc["vizinhos"] = esc["vizinhos"].map(ast.literal_eval)
    auto = pd.read_csv(C.RESULTS / "Complexity_Analysis" / "tabelas" / "escolha_automatica_tangara.csv")
    auto = {(r.ID, r.Variavel): {"c0": r.onese_c0, "k_max": int(r.onese_kmax)} for r in auto.itertuples()}
    res = Parallel(n_jobs=n_jobs, verbose=2)(delayed(caso)(r.ID, r.Variavel, list(r.vizinhos), auto[(r.ID, r.Variavel)])
                                             for r in esc.itertuples())
    tab = pd.DataFrame([linha for r in res for linha in r])
    mc = Parallel(n_jobs=n_jobs)(delayed(multiclasse)(vol, sorted({e for lst in g.vizinhos for e in lst}))
                                 for vol, g in esc.groupby("ID"))
    mc = pd.DataFrame([linha for r in mc for linha in r])
    out = C.pasta("Complexity_Analysis", "tabelas")
    tab.to_csv(out / "seletores_comparacao.csv", index=False)
    mc.to_csv(out / "multiclasse_direta.csv", index=False)
    resumo = tab.assign(pior_nulo=tab["logloss"] > tab["logloss_nulo"]).groupby("estimador").agg(
        k=("k", "mean"), jaccard_ic=("jaccard_ic", "mean"), auc=("auc", "mean"), logloss=("logloss", "mean"),
        pct_pior_nulo=("pior_nulo", "mean"), pct_vazia=("k", lambda s: np.mean(s == 0)))
    resumo_mc = mc.assign(pior_nulo=mc["logloss"] > mc["logloss_nulo"]).groupby("estimador").agg(
        k=("k", "mean"), auc=("auc", "mean"), logloss=("logloss", "mean"), logloss_nulo=("logloss_nulo", "mean"),
        pct_pior_nulo=("pior_nulo", "mean"))
    resumo.to_csv(out / "seletores_resumo.csv")
    resumo_mc.to_csv(out / "multiclasse_direta_resumo.csv")
    return tab, mc, resumo, resumo_mc


if __name__ == "__main__":
    tab, mc, r, rm = rodar()
    print(r.round(4).to_string())
    print(rm.round(4).to_string())

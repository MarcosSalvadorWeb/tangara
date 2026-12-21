"""Estimação das vizinhanças MRF por voluntário e direção (etapa central da IC).

Para cada voluntário e alvo binário direcional:

1. divisão temporal 70/30 (``tg.temporal_train_test_split``);
2. grade c0 x k_max por validação cruzada temporal (6 folds, gap 40, janela 450) nos dois modos
   do tangara: ``legacy`` (rotina original da IC) e ``nested`` (a vizinhança é escolhida no treino
   de cada fold e avaliada na validação);
3. caminho completo das melhores vizinhanças de cada tamanho (k <= 7) no treino inteiro, de onde
   sai a vizinhança escolhida para qualquer par (c0, k_max) sem reajuste;
4. modelo final com c0 = 0,3 e k_max = 3, avaliado no teste.

Uso::

    python -m core.structure_selection.estimacao            # 19 voluntários x 3 direções
    python -m core.structure_selection.estimacao --vols vol04 --alvos bin_meio
"""

from __future__ import annotations

import argparse
import pickle
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import log_loss, roc_auc_score

import tangara as tg

from .. import config as C
from ..dados import carregar

warnings.filterwarnings("ignore")
CACHE = C.pasta("_cache", "estimacao")


def cv_temporal():
    return tg.TemporalSplit(n_splits=C.N_SPLITS_CV, gap=C.GAP_CV, max_train_size=C.MAX_TREINO_CV, adapt=False)


def _escolha_no_caminho(path: pd.DataFrame, c0: float, k_max: int) -> pd.Series:
    """Vizinhança que maximiza LL - c0 * 2^k log n entre os tamanhos k <= k_max."""
    sub = path[path["k"] <= k_max]
    score = sub["objective"] - c0 * sub["pen_base"]
    return sub.loc[score.idxmax()]


def analisar_alvo(vol: str, alvo: str, realinhar: bool = False, tag: str = "") -> dict:
    arq = CACHE / f"{vol}{tag}__{alvo}.pkl"
    if arq.exists():
        return pickle.loads(arq.read_bytes())
    t0 = time.time()
    v = carregar(vol, realinhar=realinhar)
    X, y = v.X, v.alvo(alvo)
    Xtr, Xte, ytr, yte = tg.temporal_train_test_split(X, y, train_size=C.PCT_TREINO)
    nomes = list(X.columns)
    space = tg.SearchSpace(c0=C.GRADE_C0, k_max=C.GRADE_KMAX)
    base = tg.MRFNeighborhoodSelector(k_min=1, alpha=C.ALPHA_LAPLACE, screening="correlation")

    buscas = {}
    for estrategia in ("legacy", "nested"):
        s = tg.MRFSearchCV(base, space=space, cv=cv_temporal(), scoring="log_likelihood",
                           strategy=estrategia, rule="best", refit=False).fit(Xtr, ytr)
        buscas[estrategia] = {"cv_results": s.cv_results_, "folds": s.fold_results_}

    # caminho completo no treino: melhor vizinhança de cada tamanho k (independente de c0)
    sel = tg.MRFNeighborhoodSelector(c0=C.C0_FINAL, k_min=1, k_max=C.K_MAX_CAMINHO,
                                     alpha=C.ALPHA_LAPLACE).fit(Xtr, ytr)
    path = sel.path_.copy()
    path["vizinhos"] = path["neighbors"].map(lambda t: [nomes[i] for i in t])

    linhas = []
    for c0 in C.GRADE_C0:
        for k_max in range(1, C.K_MAX_CAMINHO + 1):
            esc = _escolha_no_caminho(path, c0, k_max)
            m = tg.EmpiricalConditionalModel(neighbors=list(esc["vizinhos"]), alpha=C.ALPHA_LAPLACE).fit(Xtr, ytr)
            p = m.predict_proba(Xte)[:, 1]
            linhas.append({"ID": vol, "Variavel": alvo, "c0": c0, "k_max": k_max, "k_escolhido": int(esc["k"]),
                           "vizinhos": list(esc["vizinhos"]), "LL_Treino": float(esc["objective"]),
                           "Penalizacao": float(c0 * esc["pen_base"]),
                           "LL_Teste": float(m.log_likelihood(Xte, yte)),
                           "AUC_Teste": roc_auc_score(yte, p), "LogLoss_Teste": log_loss(yte, p, labels=[0, 1])})
    caminho = pd.DataFrame(linhas)

    corr = [abs(np.corrcoef(Xtr[c], ytr)[0, 1]) if Xtr[c].std() > 0 else 0.0 for c in nomes]
    screening = pd.DataFrame({"ID": vol, "Variavel": alvo, "eletrodo": nomes, "corr_abs": corr})
    screening["rank"] = screening["corr_abs"].rank(ascending=False, method="first").astype(int)

    final = caminho[(caminho.c0 == C.C0_FINAL) & (caminho.k_max == C.KMAX_FINAL)].iloc[0].to_dict()
    out = {"vol": vol, "alvo": alvo, "tag": tag, "buscas": buscas, "caminho": caminho, "path": path,
           "screening": screening, "final": final, "n_treino": len(ytr), "n_teste": len(yte),
           "segundos": time.time() - t0}
    arq.write_bytes(pickle.dumps(out))
    return out


def rodar(vols, alvos, realinhar=False, tag="", n_jobs=C.N_JOBS):
    tarefas = [(v, a) for v in vols for a in alvos]
    return Parallel(n_jobs=n_jobs, verbose=5)(delayed(analisar_alvo)(v, a, realinhar, tag) for v, a in tarefas)


def consolidar(res: list, destino=C.METRICS / "Estimacao", sufixo=""):
    """Tabelas no mesmo formato da IC: modelos_escolhidos, screening_eletrodos, cv_resultados_maxtrain."""
    destino.mkdir(parents=True, exist_ok=True)
    finais = pd.DataFrame([r["final"] for r in res])
    finais["k"] = finais["k_escolhido"]
    finais.to_csv(destino / f"modelos_escolhidos{sufixo}.csv", index=False)
    pd.concat([r["screening"] for r in res]).to_csv(destino / f"screening_eletrodos{sufixo}.csv", index=False)
    cvs = []
    for r in res:
        for est, b in r["buscas"].items():
            d = b["cv_results"].drop(columns=["neighbors_per_fold"], errors="ignore").copy()
            d.insert(0, "estrategia", est)
            d.insert(0, "Variavel", r["alvo"])
            d.insert(0, "ID", r["vol"])
            cvs.append(d)
    pd.concat(cvs).to_csv(destino / f"cv_resultados_maxtrain{sufixo}.csv", index=False)
    pd.concat([r["caminho"] for r in res]).to_csv(
        C.pasta("Complexity_Analysis", "tabelas") / f"analise_complexidade_k_detalhada{sufixo}.csv", index=False)
    return finais


def carregar_resultados(vols=None, alvos=None, tag=""):
    vols = vols or C.VOLUNTARIOS
    alvos = alvos or list(C.DIRECOES)
    return [pickle.loads((CACHE / f"{v}{tag}__{a}.pkl").read_bytes()) for v in vols for a in alvos]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vols", nargs="+", default=C.VOLUNTARIOS)
    ap.add_argument("--alvos", nargs="+", default=list(C.DIRECOES))
    ap.add_argument("--n-jobs", type=int, default=C.N_JOBS)
    a = ap.parse_args()
    res = rodar(a.vols, a.alvos, n_jobs=a.n_jobs)
    print(consolidar(res)[["ID", "Variavel", "k", "vizinhos", "AUC_Teste"]].to_string())

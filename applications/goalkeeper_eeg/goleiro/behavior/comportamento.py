"""O que cada pessoa aprendeu da árvore de contextos? (análise nova, só com o comportamento)

A regra do batedor depende só do último chute: depois de 1 vem 0, depois de 2 vem 1, e depois de 0
vem 1 (30%) ou 2 (70%). Para cada voluntário:

* ``MRFNeighborhoodSelector`` escolhe, entre os chutes e escolhas defasados (t-1 e t-2), a vizinhança
  da escolha: o "contexto" que a pessoa efetivamente usa. A vizinhança ideal é {chute_t-1};
* ``tg.fit_graph`` estima o grafo conjunto dessas variáveis;
* estratégia no contexto incerto: P(escolha = 2 | chute_t-1 = 0). Maximizar o acerto é escolher
  sempre 2 (P = 1); "probability matching" dá P ~ 0,7;
* aprendizagem: acerto nos contextos determinísticos e estratégia no contexto incerto na 1a e na 2a
  metade, e ``test_dependence_change`` (interações escolha-contexto com marginais livres).
"""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

import tangara as tg

from .. import config as C
from ..dados import carregar

warnings.filterwarnings("ignore")
CACHE = C.pasta("_cache", "comportamento")


def tabela(vol: str) -> pd.DataFrame:
    d = carregar(vol)
    k, g = d.taker_ch, d.gk_ch
    B = pd.DataFrame({"escolha": g, "chute_t-1": np.r_[0, k[:-1]], "chute_t-2": np.r_[0, 0, k[:-2]],
                      "escolha_t-1": np.r_[0, g[:-1]], "escolha_t-2": np.r_[0, 0, g[:-2]]})
    return B.iloc[2:].reset_index(drop=True)


def _estrategia(B: pd.DataFrame) -> dict:
    inc = B[B["chute_t-1"] == 0]
    det = B[B["chute_t-1"] != 0]
    certo_det = np.where(det["chute_t-1"] == 1, det["escolha"] == 0, det["escolha"] == 1)
    return {"p2_dado_0": float(np.mean(inc["escolha"] == 2)), "p1_dado_0": float(np.mean(inc["escolha"] == 1)),
            "acerto_deterministico": float(np.mean(certo_det))}


def analisar(vol: str) -> dict:
    arq = CACHE / f"{vol}.pkl"
    if arq.exists():
        return pickle.loads(arq.read_bytes())
    B = tabela(vol)
    X, y = B.drop(columns="escolha"), B["escolha"].to_numpy()
    busca = tg.MRFSearchCV(tg.MRFNeighborhoodSelector(k_min=1), space=tg.SearchSpace(c0=[0.05, 0.1, 0.3, 0.5, 1.0],
                           k_max=[1, 2, 3, 4]), cv=tg.TemporalSplit(n_splits=5), strategy="nested",
                           rule="one_se").fit(X, y)
    viz = list(busca.best_estimator_.neighbors_names_)
    g = tg.fit_graph(B, tune=True, random_state=C.SEED, n_jobs=1, progress=False)
    A = g.adjacency
    meio = len(B) // 2
    e1, e2 = _estrategia(B.iloc[:meio]), _estrategia(B.iloc[meio:])
    try:
        dc = g.test_dependence_change(split=0.5, n_boot=200, random_state=C.SEED, progress=False)
        p_mud = float(dc.p_value_global) if hasattr(dc, "p_value_global") else np.nan
        tab_dc = dc.table if hasattr(dc, "table") else None
    except Exception:  # noqa: BLE001
        p_mud, tab_dc, dc = np.nan, None, None
    out = {"vol": vol, "vizinhanca": viz, "k": len(viz), "contexto_ideal": viz == ["chute_t-1"],
           "usa_chute_t-1": "chute_t-1" in viz, "usa_t-2": any(v.endswith("t-2") for v in viz),
           "usa_escolhas": any(v.startswith("escolha") for v in viz),
           "graus": A.sum(axis=1).to_dict(), "viz_grafo_escolha": list(A.index[A.loc["escolha"] == 1]),
           **_estrategia(B), **{f"{k}_m1": v for k, v in e1.items()}, **{f"{k}_m2": v for k, v in e2.items()},
           "relatorio_mudanca": str(dc) if dc is not None else "", "p_mudanca": p_mud, "tab_mudanca": tab_dc,
           "cv_score": float(busca.best_score_), "params": busca.best_params_}
    arq.write_bytes(pickle.dumps(out))
    return out


def _p_global(texto: str) -> float:
    for linha in texto.splitlines():
        if "global test" in linha and " p " in linha:
            try:
                return float(linha.split(" p ")[1].split()[0])
            except (IndexError, ValueError):
                return np.nan
    return np.nan


def rodar(n_jobs=C.N_JOBS):
    res = Parallel(n_jobs=n_jobs, verbose=2)(delayed(analisar)(v) for v in C.VOLUNTARIOS)
    tab = pd.DataFrame([{k: v for k, v in r.items() if k not in ("graus", "relatorio_mudanca", "tab_mudanca")}
                        for r in res])
    tab["p_mudanca"] = [_p_global(r["relatorio_mudanca"]) for r in res]
    out = C.pasta("Behavior_Analysis", "tabelas")
    tab.to_csv(out / "contexto_aprendido.csv", index=False)
    testes = {
        "p2_dado_0_m1_vs_m2": stats.wilcoxon(tab["p2_dado_0_m1"], tab["p2_dado_0_m2"]).pvalue,
        "acerto_det_m1_vs_m2": stats.wilcoxon(tab["acerto_deterministico_m1"], tab["acerto_deterministico_m2"]).pvalue,
        "p2_dado_0_vs_0.7": stats.wilcoxon(tab["p2_dado_0"] - 0.7).pvalue,
        "p2_dado_0_vs_1": stats.wilcoxon(tab["p2_dado_0"] - 1.0).pvalue,
    }
    pd.Series(testes).to_csv(out / "testes_aprendizagem.csv")
    # curva de aprendizagem em blocos de 150 ensaios
    curvas = []
    for v in C.VOLUNTARIOS:
        B = tabela(v)
        for b in range(len(B) // 150):
            s = _estrategia(B.iloc[b * 150:(b + 1) * 150])
            curvas.append({"vol": v, "bloco": b + 1, **s})
    pd.DataFrame(curvas).to_csv(out / "curvas_aprendizagem.csv", index=False)
    return res, tab, testes, pd.DataFrame(curvas)


if __name__ == "__main__":
    res, tab, testes, curvas = rodar()
    print(tab[["vol", "vizinhanca", "viz_grafo_escolha", "p2_dado_0", "acerto_deterministico", "p2_dado_0_m1",
               "p2_dado_0_m2", "p_mudanca"]].round(3).to_string())
    print(pd.Series(testes).round(4))
    print(tab[["contexto_ideal", "usa_chute_t-1", "usa_t-2", "usa_escolhas"]].mean())

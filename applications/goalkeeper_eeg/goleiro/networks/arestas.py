"""Validação honesta das arestas entre eletrodos, convergência e papéis dos nós (análise nova).

* ``result.test_edges(split=True)``: o grafo é reestimado na primeira metade da sessão e cada aresta é
  testada na segunda, por permutação condicional em blocos (p-valores sem viés de seleção, BH 5%);
* ``result.convergence_curve``: Jaccard com o grafo de toda a sessão em função do número de ensaios;
* ``tg.analyze_graph`` no grafo de consenso: centralidades, nós-chave e pontes entre comunidades;
* adjacência física por triangulação de Delaunay das posições 10-20 (substitui o limiar de distância).
"""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.spatial import Delaunay

import tangara as tg

from .. import config as C
from ..dados import carregar, eletrodos
from ..reporting.figuras import POS
from .grafos_eletrodos import CACHE as CACHE_G

warnings.filterwarnings("ignore")
CACHE = C.pasta("_cache", "arestas")


def adjacencia_delaunay() -> pd.DataFrame:
    e = eletrodos()
    xy = np.array([POS[n] for n in e])
    tri = Delaunay(xy)
    A = np.zeros((len(e), len(e)), int)
    for s in tri.simplices:
        for i in range(3):
            for j in range(i + 1, 3):
                A[s[i], s[j]] = A[s[j], s[i]] = 1
    return pd.DataFrame(A, index=e, columns=e)


def analisar(vol: str) -> dict:
    arq = CACHE / f"{vol}.pkl"
    if arq.exists():
        return pickle.loads(arq.read_bytes())
    g = pickle.loads((CACHE_G / f"{vol}.pkl").read_bytes())
    X = carregar(vol).X
    r = tg.fit_graph(X, c=g["c"])
    te = r.test_edges(n_perm=199, split=True, random_state=C.SEED, progress=False).table
    qcol = next(c for c in te.columns if "q" in c.lower() or "bh" in c.lower())
    conf = te[qcol] < 0.05
    cv = r.convergence_curve(sizes=[150, 300, 450, 750, 1050], n_rep=5, random_state=C.SEED, progress=False)
    out = {"vol": vol, "arestas_metade1": len(te), "confirmadas": int(conf.sum()),
           "pct_confirmadas": float(conf.mean()), "tabela": te, "convergencia": getattr(cv, "table", cv)}
    arq.write_bytes(pickle.dumps(out))
    return out


def rodar(n_jobs=C.N_JOBS):
    res = Parallel(n_jobs=n_jobs, verbose=2)(delayed(analisar)(v) for v in C.VOLUNTARIOS)
    out = C.pasta("Graph_Analysis", "tabelas")
    tab = pd.DataFrame([{k: v for k, v in r.items() if k not in ("tabela", "convergencia")} for r in res])
    tab.to_csv(out / "arestas_honestas.csv", index=False)
    conv = []
    for r in res:
        c = r["convergencia"]
        if isinstance(c, pd.DataFrame):
            conv.append(c.assign(vol=r["vol"]))
    conv = pd.concat(conv) if conv else pd.DataFrame()
    conv.to_csv(out / "convergencia_grafos.csv", index=False)
    # adjacência física (Delaunay) e frequência das arestas
    D = adjacencia_delaunay()
    e = eletrodos()
    iu = np.triu_indices(len(e), 1)
    viz = D.to_numpy()[iu] == 1
    fis = []
    for v in C.VOLUNTARIOS:
        A = pickle.loads((CACHE_G / f"{v}.pkl").read_bytes())["adjacency"].loc[e, e].to_numpy()[iu]
        fis.append({"vol": v, "pct_arestas_adjacentes": A[viz].sum() / A.sum(), "pct_pares_adjacentes": viz.mean(),
                    "p_aresta_adjacente": A[viz].mean(), "p_aresta_nao_adjacente": A[~viz].mean()})
    fis = pd.DataFrame(fis)
    fis.to_csv(out / "adjacencia_fisica.csv", index=False)
    # estrutura do grafo de consenso
    F = pd.read_csv(out / "frequencia_arestas.csv", index_col=0)
    W = F.where(F >= 0.5, 0.0)
    est = tg.analyze_graph(W, n_null=200, random_state=C.SEED, progress=False)
    (out / "estrutura_consenso.txt").write_text(str(est))
    return res, tab, conv, fis, est


if __name__ == "__main__":
    res, tab, conv, fis, est = rodar()
    print(tab.describe().round(3))
    print(conv.head(12))
    print(fis.describe().round(3))
    print(str(est)[:3000])

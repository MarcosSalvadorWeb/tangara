"""Grafo entre voluntários: quem se parece com quem em conectividade e em vizinhanças?

Cada voluntário é descrito por dois perfis binários:

* **conectividade** — as 496 arestas possíveis do seu grafo entre eletrodos (``grafos_eletrodos``);
* **vizinhanças** — os 96 indicadores eletrodo x direção selecionados com c0 = 0,3, k_max = 3.

``tg.fit_unit_graph`` liga cada voluntário aos mais parecidos (k vizinhos mútuos, k escolhido por
erro de reconstrução deixa-um-fora), ``communities`` encontra grupos e ``compare_groups`` /
``compare_distance`` testam se os grupos seguem o desempenho comportamental (acerto, tempo de
resposta, quanto o contexto prevê a escolha).
"""

from __future__ import annotations

import ast
import warnings

import numpy as np
import pandas as pd

import tangara as tg

from .. import config as C
from ..dados import carregar, eletrodos
from .grafos_eletrodos import analisar_voluntario, rotulos

warnings.filterwarnings("ignore")


def perfis():
    e = eletrodos()
    iu = np.triu_indices(len(e), 1)
    con = {}
    for v in C.VOLUNTARIOS:
        A = analisar_voluntario(v)["adjacency"].loc[e, e].to_numpy()
        con[v] = A[iu]
    con = pd.DataFrame(con, index=[f"{e[i]}-{e[j]}" for i, j in zip(*iu)]).T
    esc = pd.read_csv(C.METRICS / "Estimacao" / "modelos_escolhidos.csv")
    esc["vizinhos"] = esc["vizinhos"].map(ast.literal_eval)
    viz = pd.DataFrame(0, index=C.VOLUNTARIOS, columns=[f"{C.NOMES_DIRECAO[a]}:{x}" for a in C.DIRECOES for x in e])
    for r in esc.itertuples():
        for x in r.vizinhos:
            viz.loc[r.ID, f"{C.NOMES_DIRECAO[r.Variavel]}:{x}"] = 1
    return con, viz


def comportamento() -> pd.DataFrame:
    ctx = pd.read_csv(C.RESULTS / "Context_Analysis" / "tabelas" / "contexto_por_voluntario.csv").set_index("vol")
    linhas = {}
    for v in C.VOLUNTARIOS:
        d = carregar(v)
        linhas[v] = {"acerto": d.taxa_acerto, "rt_mediano": float(np.median(d.rt)),
                     "auc_contexto": ctx.loc[v, "contexto_roc_auc"], "auc_eeg": ctx.loc[v, "eeg_ic_roc_auc"]}
    return pd.DataFrame(linhas).T


def _dist(x: pd.Series) -> np.ndarray:
    a = x.to_numpy(float)
    return np.abs(a[:, None] - a[None, :])


def grafo(perfil: pd.DataFrame, nome: str, comp: pd.DataFrame) -> dict:
    p = perfil.loc[:, perfil.std() > 0]
    ug = tg.fit_unit_graph(p, k="auto", rule="mutual", metric="manhattan", standardize="none",
                           k_grid=range(1, 7))
    com = ug.communities(random_state=C.SEED)
    grupos = rotulos(com.groups, list(p.index))
    testes = {}
    for col in comp.columns:
        lab = pd.Series(np.where(comp[col] > comp[col].median(), "alto", "baixo"), index=comp.index)
        h = ug.compare_groups(lab, name=col, n_perm=C.N_PERM, random_state=C.SEED)
        m = ug.compare_distance(_dist(comp[col]), name=col, n_perm=C.N_PERM, random_state=C.SEED)
        testes[col] = {"homofilia_razao": h.get("ratio"), "homofilia_p": h.get("p_value"),
                       "mantel_r": m.get("r", m.get("statistic")), "mantel_p": m.get("p_value")}
    return {"nome": nome, "ug": ug, "grupos": grupos, "n_arestas": ug.n_edges, "comunidades": com,
            "testes": pd.DataFrame(testes).T}


def rodar():
    con, viz = perfis()
    comp = comportamento()
    res = {n: grafo(p, n, comp) for n, p in [("conectividade", con), ("vizinhancas", viz)]}
    D1 = np.abs(con.to_numpy()[:, None, :] - con.to_numpy()[None, :, :]).sum(-1)
    D2 = np.abs(viz.to_numpy()[:, None, :] - viz.to_numpy()[None, :, :]).sum(-1)
    mantel = tg.mantel_test(D1, D2, n_perm=C.N_PERM, random_state=C.SEED)
    out = C.pasta("Graph_Analysis", "tabelas")
    comp.to_csv(out / "comportamento_voluntarios.csv")
    for n, r in res.items():
        r["testes"].to_csv(out / f"grafo_voluntarios_{n}_testes.csv")
        r["grupos"].rename("comunidade").to_csv(out / f"grafo_voluntarios_{n}_comunidades.csv")
        r["ug"].edge_list().to_csv(out / f"grafo_voluntarios_{n}_arestas.csv", index=False) \
            if hasattr(r["ug"].edge_list(), "to_csv") else None
    pd.Series(mantel).drop(labels=["null"], errors="ignore").to_csv(out / "mantel_conectividade_vizinhancas.csv")
    return res, comp, mantel, con, viz


if __name__ == "__main__":
    res, comp, mantel, con, viz = rodar()
    for n, r in res.items():
        print(n, r["n_arestas"], r["grupos"].value_counts().to_dict())
        print(r["testes"].round(3))
    print({k: v for k, v in mantel.items() if k != "null"})

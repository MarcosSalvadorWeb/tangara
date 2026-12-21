"""Grafo de dependência condicional entre os 32 eletrodos de cada voluntário e suas comunidades.

Análise nova (a IC estimava só a vizinhança da escolha). Para cada voluntário:

* ``tg.fit_graph`` (estimador global de pseudo-verossimilhança penalizada de Leonardi & Severino,
  consistente sob psi-mixing), com c escolhido por validação cruzada temporal;
* comunidades de Louvain (``result.communities()``), teste contra grafos religados com os mesmos
  graus e concordância com as regiões do escalpo (índice de Rand ajustado, NMI);
* estabilidade das arestas por subamostragem em blocos (Jaccard);
* mudança do grafo entre a primeira e a segunda metade da sessão (``result.test_change``);
* relação entre arestas e distância física entre eletrodos (condução de volume).

Depois, o grafo de consenso (frequência de cada aresta nos voluntários) e suas comunidades.
"""

from __future__ import annotations

import pickle
import warnings

import networkx as nx
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import tangara as tg

from .. import config as C
from ..dados import carregar, eletrodos
from ..reporting.figuras import POS

warnings.filterwarnings("ignore")
CACHE = C.pasta("_cache", "grafos")


def distancia_fisica() -> pd.DataFrame:
    e = eletrodos()
    xy = np.array([POS[n] for n in e])
    D = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    return pd.DataFrame(D, index=e, columns=e)


def rotulos(groups, nomes) -> pd.Series:
    """Converte a lista de comunidades (listas de nós) em um rótulo por nó."""
    if isinstance(groups, pd.Series):
        return groups.reindex(nomes)
    if isinstance(groups, dict):
        groups = list(groups.values())
    mapa = {n: i for i, g in enumerate(sorted(groups, key=len, reverse=True)) for n in g}
    return pd.Series({n: mapa.get(n, -1) for n in nomes})


def regioes() -> pd.Series:
    return pd.Series({e: C.REGIAO_DE[e] for e in eletrodos()})


def analisar_voluntario(vol: str, n_boot: int = 40, n_perm: int = 199) -> dict:
    arq = CACHE / f"{vol}.pkl"
    if arq.exists():
        out = pickle.loads(arq.read_bytes())
        if (out["grupos"] == -1).all():  # cache antigo: refaz as comunidades a partir das forças das arestas
            Gw = nx.Graph()
            Gw.add_nodes_from(out["adjacency"].index)
            Gw.add_weighted_edges_from(out["arestas"][["u", "v", "strength"]].itertuples(index=False))
            com = tg.communities(Gw, weight="weight", random_state=C.SEED)
            out["grupos"] = rotulos(com.groups, list(out["adjacency"].index))
            arq.write_bytes(pickle.dumps(out))
        return out
    v = carregar(vol)
    X = v.X
    r = tg.fit_graph(X, tune=True, cv="temporal", random_state=C.SEED, n_jobs=1, progress=False)
    A = r.adjacency.astype(int)
    arestas = r.summary_frame()
    com = r.communities(random_state=C.SEED)
    cmp_reg = com.compare(regioes(), name="regiao")
    teste_com = com.test(n_perm=n_perm, random_state=C.SEED, n_jobs=1, progress=False)
    boot = r.bootstrap(n_boot=n_boot, scheme="subsample", random_state=C.SEED, n_jobs=1, progress=False)
    try:
        mud = r.test_change(0.5, n_windows=8, n_perm=n_perm, random_state=C.SEED, n_jobs=1, progress=False)
        mudanca = {"p_mudanca_metades": float(mud.p_value_max), "jaccard_entre": float(np.mean(mud.between_jaccard))
                   if np.size(mud.between_jaccard) else np.nan}
    except Exception as exc:  # noqa: BLE001
        mudanca = {"p_mudanca_metades": np.nan, "erro_mudanca": str(exc)}
    G = nx.from_pandas_adjacency(A)
    D = distancia_fisica().loc[A.index, A.columns]
    iu = np.triu_indices(len(A), 1)
    dist_arestas = D.to_numpy()[iu][A.to_numpy()[iu] == 1]
    out = {
        "vol": vol, "c": float(r.params.get("c", np.nan)), "adjacency": A, "arestas": arestas,
        "grupos": rotulos(com.groups, list(A.index)),
        "n_comunidades": int(com.n_communities), "ari_regioes": float(cmp_reg.get("ari", np.nan)),
        "nmi_regioes": float(cmp_reg.get("nmi", np.nan)), "teste_comunidades": teste_com,
        "jaccard_boot": float(boot.mean_pairwise_jaccard), "n_arestas": int(A.to_numpy()[iu].sum()),
        "densidade": float(nx.density(G)), "grau_medio": float(np.mean([d for _, d in G.degree()])),
        "dist_media_arestas": float(np.mean(dist_arestas)) if len(dist_arestas) else np.nan,
        "dist_media_pares": float(D.to_numpy()[iu].mean()),
        "pct_arestas_vizinhas": float(np.mean(dist_arestas < 0.2)) if len(dist_arestas) else np.nan,
        "pct_pares_vizinhos": float(np.mean(D.to_numpy()[iu] < 0.2)),
        **mudanca,
    }
    arq.write_bytes(pickle.dumps(out))
    return out


def consenso(res: list) -> dict:
    e = eletrodos()
    F = np.array(sum(r["adjacency"].loc[e, e].to_numpy() for r in res) / len(res), dtype=float)
    np.fill_diagonal(F, 0)
    F = pd.DataFrame(F, index=e, columns=e)
    W = F.where(F >= 0.5, 0.0)
    com = tg.communities(W, weight="weight", random_state=C.SEED)
    grupos = rotulos(com.groups, e)
    cmp_reg = com.compare(regioes(), name="regiao")
    from ..reporting.figuras import POS as _P
    hemi = pd.Series({n: C.hemisferio(n) for n in e})
    ap = pd.Series({n: ("anterior" if _P[n][1] > 0.01 else "posterior" if _P[n][1] < -0.01 else "central") for n in e})
    alternativas = {"regioes": cmp_reg, "hemisferio": com.compare(hemi, name="hemisferio"),
                    "hemisferio_x_ap": com.compare(hemi + "/" + ap, name="hemisferio_x_ap")}
    # coassociação: em quantos voluntários dois eletrodos caem na mesma comunidade
    M = np.zeros((len(e), len(e)))
    for r in res:
        g = r["grupos"].reindex(e).to_numpy()
        M += g[:, None] == g[None, :]
    M = pd.DataFrame(M / len(res), index=e, columns=e)
    return {"frequencia": F, "consenso": W, "grupos": grupos, "ari_regioes": cmp_reg.get("ari"),
            "nmi_regioes": cmp_reg.get("nmi"), "coassociacao": M, "comunidades": com,
            "alternativas": {k: {"ari": v.get("ari"), "nmi": v.get("nmi")} for k, v in alternativas.items()}}


def rodar(vols=None, n_jobs=C.N_JOBS):
    vols = vols or C.VOLUNTARIOS
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(analisar_voluntario)(v) for v in vols)
    tab = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (pd.DataFrame, pd.Series, dict))}
                        | {"p_comunidades": r["teste_comunidades"].get("p_value", np.nan),
                           "modularidade": r["teste_comunidades"].get("modularity", np.nan)} for r in res])
    out = C.pasta("Graph_Analysis", "tabelas")
    tab.to_csv(out / "grafos_por_voluntario.csv", index=False)
    cons = consenso(res)
    cons["frequencia"].to_csv(out / "frequencia_arestas.csv")
    cons["grupos"].rename("comunidade").to_csv(out / "comunidades_consenso.csv")
    cons["coassociacao"].to_csv(out / "coassociacao_comunidades.csv")
    pd.DataFrame(cons["alternativas"]).T.to_csv(out / "consenso_vs_particoes.csv")
    pd.concat([r["arestas"].assign(vol=r["vol"]) for r in res]).to_csv(out / "arestas_por_voluntario.csv", index=False)
    return res, tab, cons


if __name__ == "__main__":
    res, tab, cons = rodar()
    print(tab.describe().T.round(3).to_string())
    print(cons["grupos"].sort_values().to_string(), cons["ari_regioes"], cons["nmi_regioes"])

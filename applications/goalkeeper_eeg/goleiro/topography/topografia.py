"""Composição topográfica das vizinhanças por direção (Seção 2.3.4 da IC) e o teste corrigido.

Replicação: tabela de contingência eletrodo x direção, qui-quadrado de independência, tamanho de
efeito omega de Cohen, resíduos padronizados ajustados e comparações par a par por região (teste
exato de Fisher-Freeman-Halton por Monte Carlo, Bonferroni).

Novo: o qui-quadrado clássico supõe seleções independentes, mas as três direções vêm do mesmo
voluntário e os alvos são complementares (somam 1 em cada ensaio). O teste por permutação
**dentro do voluntário** troca os rótulos das três direções de cada voluntário (3! = 6 arranjos) e
recalcula a estatística; o p-valor respeita a unidade experimental.
"""

from __future__ import annotations

import ast
import itertools

import numpy as np
import pandas as pd
from scipy import stats

from .. import config as C
from ..dados import eletrodos


def contagens(esc: pd.DataFrame, por: str = "eletrodo") -> pd.DataFrame:
    linhas = [{"direcao": C.NOMES_DIRECAO[r.Variavel], "eletrodo": e, "ID": r.ID}
              for r in esc.itertuples() for e in r.vizinhos]
    d = pd.DataFrame(linhas)
    d["regiao"] = d["eletrodo"].map(C.REGIAO_DE)
    cols = eletrodos() if por == "eletrodo" else list(C.REGIOES)
    return pd.crosstab(d[por], d["direcao"]).reindex(cols, fill_value=0)[["Esquerda", "Meio", "Direita"]], d


def residuos_ajustados(tab: pd.DataFrame) -> pd.DataFrame:
    obs = tab.to_numpy(float)
    n = obs.sum()
    r, c = obs.sum(1, keepdims=True), obs.sum(0, keepdims=True)
    E = r @ c / n
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (obs - E) / np.sqrt(E * (1 - r / n) * (1 - c / n))
    return pd.DataFrame(np.nan_to_num(z), index=tab.index, columns=tab.columns)


def qui2(tab: pd.DataFrame) -> dict:
    t = tab[tab.sum(axis=1) > 0]
    chi, p, dof, E = stats.chi2_contingency(t.to_numpy())
    n = t.to_numpy().sum()
    return {"chi2": chi, "gl": dof, "p": p, "omega": np.sqrt(chi / n), "n_selecoes": int(n),
            "pct_esperadas_menor_5": 100 * np.mean(E < 5)}


def procedimento_ic(tab: pd.DataFrame, minimo: int = 2) -> dict:
    """Reprodução exata do teste da IC: células com menos de ``minimo`` seleções são zeradas antes do
    qui-quadrado, e o tamanho de efeito reportado como omega é o V de Cramér dessa tabela."""
    t = tab.where(tab >= minimo, 0)
    t = t[t.sum(axis=1) > 0]
    chi, p, dof, _ = stats.chi2_contingency(t.to_numpy())
    n = t.to_numpy().sum()
    return {"ic_chi2": chi, "ic_gl": dof, "ic_p": p, "ic_v_cramer": np.sqrt(chi / (n * (min(t.shape) - 1))),
            "ic_n_selecoes": int(n), "ic_descartadas": int(tab.to_numpy().sum() - n), "ic_tabela": t,
            "ic_residuos": residuos_ajustados(t)}


def _chi_stat(tab):
    t = tab[tab.sum(axis=1) > 0].to_numpy(float)
    return stats.chi2_contingency(t, correction=False)[0]


def permutacao_por_voluntario(d: pd.DataFrame, n_perm: int = C.N_PERM, seed: int = C.SEED,
                              por: str = "eletrodo") -> dict:
    """Permuta os rótulos de direção dentro de cada voluntário (mantém o que cada um selecionou)."""
    rng = np.random.default_rng(seed)
    cols = eletrodos() if por == "eletrodo" else list(C.REGIOES)
    dirs = ["Esquerda", "Meio", "Direita"]

    def tab_de(df):
        return pd.crosstab(df[por], df["direcao"]).reindex(index=cols, columns=dirs, fill_value=0)

    obs = _chi_stat(tab_de(d))
    grupos = {v: g for v, g in d.groupby("ID")}
    perms = list(itertools.permutations(dirs))
    null = np.empty(n_perm)
    for b in range(n_perm):
        partes = []
        for g in grupos.values():
            mapa = dict(zip(dirs, perms[rng.integers(len(perms))]))
            partes.append(g.assign(direcao=g["direcao"].map(mapa)))
        null[b] = _chi_stat(tab_de(pd.concat(partes)))
    return {"chi2_obs": obs, "p_perm_voluntario": (1 + np.sum(null >= obs)) / (n_perm + 1),
            "chi2_nulo_mediana": float(np.median(null))}


def fisher_mc(tab: pd.DataFrame, n_sim: int = 20000, seed: int = C.SEED) -> float:
    """Teste exato de Fisher-Freeman-Halton (r x 2) por Monte Carlo com marginais fixas."""
    rng = np.random.default_rng(seed)
    t = tab[tab.sum(axis=1) > 0].to_numpy(int)
    obs = _chi_stat(pd.DataFrame(t))
    linhas = np.repeat(np.arange(t.shape[0]), t.sum(1))
    n1 = t[:, 0].sum()
    cnt = 0
    for _ in range(n_sim):
        perm = rng.permutation(linhas)
        a = np.bincount(perm[:n1], minlength=t.shape[0])
        sim = np.column_stack([a, t.sum(1) - a])
        cnt += _chi_stat(pd.DataFrame(sim)) >= obs - 1e-12
    return (cnt + 1) / (n_sim + 1)


def rodar(arquivo=C.METRICS / "Estimacao" / "modelos_escolhidos.csv", sufixo=""):
    esc = pd.read_csv(arquivo)
    esc["vizinhos"] = esc["vizinhos"].map(ast.literal_eval)
    tab, d = contagens(esc)
    tab_reg, _ = contagens(esc, por="regiao")
    z = residuos_ajustados(tab)
    ic = procedimento_ic(tab)
    global_ = {**qui2(tab), **permutacao_por_voluntario(d),
               **{k: v for k, v in ic.items() if not k.startswith(("ic_tabela", "ic_residuos"))}}
    ic["ic_residuos"].to_csv(C.pasta("Stability_Tests", "tables") / f"topografia_residuos_procedimento_ic{sufixo}.csv")
    reg = {**{f"regiao_{k}": v for k, v in qui2(tab_reg).items()},
           **{f"regiao_{k}": v for k, v in permutacao_por_voluntario(d, por="regiao").items()}}
    pares = []
    for a, b in [("Esquerda", "Meio"), ("Esquerda", "Direita"), ("Meio", "Direita")]:
        p = fisher_mc(tab_reg[[a, b]])
        pares.append({"comparacao": f"{a} vs. {b}", "p_fisher": p, "p_bonferroni": min(1, 3 * p)})
    out = C.pasta("Graphics", "Relatorio")
    tt = C.pasta("Stability_Tests", "tables")
    tab.to_csv(tt / f"topografia_contagens{sufixo}.csv")
    z.to_csv(tt / f"topografia_residuos{sufixo}.csv")
    tab_reg.to_csv(tt / f"topografia_regioes{sufixo}.csv")
    pd.DataFrame(pares).to_csv(tt / f"topografia_fisher_pares{sufixo}.csv", index=False)
    pd.Series({**global_, **reg}).to_csv(tt / f"topografia_testes{sufixo}.csv")
    del out
    return {"contagens": tab, "residuos": z, "residuos_ic": ic["ic_residuos"], "regioes": tab_reg,
            "testes": {**global_, **reg},
            "pares": pd.DataFrame(pares)}


if __name__ == "__main__":
    r = rodar()
    print(pd.Series(r["testes"]))
    print(r["pares"])
    z = r["residuos"]
    print(z[(z.abs() > 2).any(axis=1)].round(2))

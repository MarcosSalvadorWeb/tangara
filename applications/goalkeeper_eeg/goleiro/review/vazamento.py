"""Revisão da construção dos estados do EEG: o que Z_t sabe, e de quando é a informação?

Em ``volXXalpha_data.csv`` a janela de atividade termina antes da resposta (``act_marker = gx_trig``),
mas a de referência é contada para trás a partir do **fim do feedback** (``r_marker = d4_fbend_trig``),
que vem depois da escolha e mostra para onde foi a bola. Se a potência alfa do ensaio i for
normalizada por uma referência do próprio ensaio, o estado Z_i = 1{alfa(i) < alfa(i-1)} carrega
informação do feedback dos ensaios i e i-1, posterior à decisão de i.

Teste natural: depois de um chute à esquerda (0), o chute seguinte é sorteado (1 com 30%, 2 com
70%), e a pessoa não o conhece no momento da resposta. Para cada eletrodo e voluntário,
``tg.test_interaction`` estima a interação (log da razão de chances, Mantel-Haenszel, IC por
bootstrap em blocos) entre Z_t e:

* o chute atual sorteado, condicionando na escolha do ensaio (vazamento se != 0);
* o chute anterior sorteado (efeito legítimo do feedback anterior, mas que mistura ensaios);
* o chute seguinte sorteado (controle negativo: nenhum caminho possível);
* a escolha, condicionando no chute (o sinal que a IC procurava).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

import tangara as tg

from .. import config as C
from ..dados import carregar

warnings.filterwarnings("ignore")

CENARIOS = {
    "chute_t": "chute atual sorteado | escolha",
    "chute_t-1": "chute anterior sorteado | escolha",
    "chute_t+1": "chute seguinte sorteado (controle)",
    "escolha_t": "escolha | chute atual",
}


def _tabela(vol: str, cenario: str) -> pd.DataFrame:
    d = carregar(vol)
    k, g, n = d.taker_ch, d.gk_ch, len(d.taker_ch)
    if cenario == "chute_t":            # chute t sorteado: o anterior foi 0
        idx = np.where(np.r_[-1, k[:-1]] == 0)[0]
        alvo, cond = (k[idx] == 2), g[idx]
    elif cenario == "chute_t-1":        # chute t-1 sorteado: o de t-2 foi 0
        idx = np.where(np.r_[-1, -1, k[:-2]] == 0)[0]
        alvo, cond = (k[idx - 1] == 2), g[idx]
    elif cenario == "chute_t+1":        # chute t+1 sorteado: o de t foi 0
        idx = np.where(k == 0)[0]
        idx = idx[idx < n - 1]
        alvo, cond = (k[idx + 1] == 2), g[idx]
    else:                               # escolha dada o chute, nos ensaios com chute sorteado
        idx = np.where(np.r_[-1, k[:-1]] == 0)[0]
        alvo, cond = (g[idx] == 2), k[idx]
    W = d.X.iloc[idx].reset_index(drop=True).copy()
    W["alvo"] = alvo.astype(int)
    W["cond"] = cond
    return W


def rodar(n_boot: int = 200) -> pd.DataFrame:
    linhas = []
    for vol in C.VOLUNTARIOS:
        for cen in CENARIOS:
            W = _tabela(vol, cen)
            for e in W.columns[:32]:
                t = tg.test_interaction(W, e, "alvo", conditioning=["cond"], n_perm=0, n_boot=n_boot,
                                        random_state=C.SEED)
                linhas.append({"vol": vol, "cenario": cen, "eletrodo": e, "n": len(W),
                               "lambda": float(t.table["lambda"].iloc[0]), "p": float(t.p_wald)})
    tab = pd.DataFrame(linhas)
    out = C.pasta("Review", "tabelas")
    tab.to_csv(out / "vazamento_interacoes.csv", index=False)
    resumo = []
    for cen, g in tab.groupby("cenario"):
        sig = g["p"] < 0.05
        resumo.append({"cenario": cen, "descricao": CENARIOS[cen], "testes": len(g),
                       "pct_p05": 100 * sig.mean(), "pct_p01": 100 * (g["p"] < 0.01).mean(),
                       "binom_p": stats.binomtest(int(sig.sum()), len(g), 0.05, alternative="greater").pvalue,
                       "pct_sinal_pos_sig": 100 * np.mean(g.loc[sig, "lambda"] > 0) if sig.any() else np.nan,
                       "lambda_abs_mediano": g["lambda"].abs().median(),
                       "voluntarios_com_algum_p001": int(g[g["p"] < 0.001]["vol"].nunique())})
    resumo = pd.DataFrame(resumo).set_index("cenario").loc[list(CENARIOS)]
    resumo.to_csv(out / "vazamento_resumo.csv")
    por_eletrodo = tab.assign(sig=tab["p"] < 0.05).pivot_table(index="eletrodo", columns="cenario",
                                                               values="sig", aggfunc="mean")
    por_eletrodo.to_csv(out / "vazamento_por_eletrodo.csv")
    return tab, resumo, por_eletrodo


if __name__ == "__main__":
    tab, resumo, pe = rodar()
    print(resumo.round(4).to_string())
    print(pe.sort_values("chute_t", ascending=False).head(10).round(2))

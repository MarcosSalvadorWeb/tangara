"""Estabilidade das vizinhanças e diagnóstico temporal (dependência, mistura, mudança na sessão).

* ``dg.bootstrap_stability``: reestima a vizinhança (c0 = 0,3, k_max = 3) em réplicas de bootstrap em
  blocos móveis do treino; frequência da vizinhança de referência, Jaccard médio entre réplicas e
  frequência de seleção de cada eletrodo.
* Metades da sessão: vizinhança estimada na 1a e na 2a metade (aprendizagem/fadiga).
* ``tg.analyze_temporal`` / ``tg.check_mixing``: autocorrelação dos estados do EEG (efeito da
  binarização por diferença) e decaimento da dependência (hipótese de psi-mixing).
"""

from __future__ import annotations

import ast
import pickle
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import tangara as tg
from tangara import diagnostics as dg

from .. import config as C
from ..dados import carregar

warnings.filterwarnings("ignore")
CACHE = C.pasta("_cache", "estabilidade")


def _jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def estabilidade_alvo(vol: str, alvo: str, ref: list) -> dict:
    v = carregar(vol)
    y = v.alvo(alvo)
    ntr = int(C.PCT_TREINO * len(y))
    sel = tg.MRFNeighborhoodSelector(c0=C.C0_FINAL, k_min=1, k_max=C.KMAX_FINAL, alpha=C.ALPHA_LAPLACE)
    st = dg.bootstrap_stability(sel, v.X.iloc[:ntr], y[:ntr], n_boot=C.N_BOOT, method="mbb", random_state=C.SEED)
    freq = st.selection_frequency
    meio = len(y) // 2
    n1 = sel.fit(v.X.iloc[:meio], y[:meio]).neighbors_names_
    n2 = sel.fit(v.X.iloc[meio:], y[meio:]).neighbors_names_
    return {"vol": vol, "alvo": alvo, "referencia": ref, "freq_referencia": float(st.reference_frequency),
            "bloco": int(st.block_size), "jaccard_medio": float(st.mean_pairwise_jaccard),
            "freq_primeiro": float(freq.iloc[0]), "eletrodo_mais_estavel": str(freq.index[0]),
            "freq_eletrodos": freq, "metade1": list(n1), "metade2": list(n2), "jaccard_metades": _jac(n1, n2),
            "k_distribuicao": st.k_distribution.to_dict()}


def temporal_voluntario(vol: str) -> dict:
    v = carregar(vol)
    acf1 = {e: float(dg.acf(v.X[e].to_numpy(), 1)[1]) for e in v.X.columns}
    ta = tg.analyze_temporal(pd.DataFrame({"escolha": v.gk_ch, "chute": v.taker_ch}), nlags=20)
    mx = tg.check_mixing(v.X, nlags=20)
    bl = tg.block_lengths(v.X)
    return {"vol": vol, "acf1_eeg_media": float(np.mean(list(acf1.values()))), "acf1_por_eletrodo": acf1,
            "temporal_escolha": ta, "mixing": mx, "bloco_mediano": float(np.median(list(bl.values())))
            if isinstance(bl, dict) else np.nan}


def rodar(n_jobs=C.N_JOBS):
    arq = CACHE / "estabilidade.pkl"
    esc = pd.read_csv(C.METRICS / "Estimacao" / "modelos_escolhidos.csv")
    esc["vizinhos"] = esc["vizinhos"].map(ast.literal_eval)
    if arq.exists():
        res = pickle.loads(arq.read_bytes())
    else:
        res = Parallel(n_jobs=n_jobs, verbose=2)(delayed(estabilidade_alvo)(r.ID, r.Variavel, list(r.vizinhos))
                                                 for r in esc.itertuples())
        arq.write_bytes(pickle.dumps(res))
    tab = pd.DataFrame([{k: v for k, v in r.items() if k not in ("freq_eletrodos", "k_distribuicao")} for r in res])
    out = C.pasta("Stability_Tests", "tables")
    tab.to_csv(out / "estabilidade_vizinhancas.csv", index=False)
    freq = pd.DataFrame({(r["vol"], r["alvo"]): pd.Series(r["freq_eletrodos"]) for r in res
                         if r["freq_eletrodos"] is not None}).T
    freq.to_csv(C.pasta("Stability_Tests", "bootstrap") / "frequencia_selecao_eletrodos.csv")

    arq_t = CACHE / "temporal.pkl"
    if arq_t.exists():
        tmp = pickle.loads(arq_t.read_bytes())
    else:
        tmp = Parallel(n_jobs=n_jobs)(delayed(temporal_voluntario)(v) for v in C.VOLUNTARIOS)
        arq_t.write_bytes(pickle.dumps(tmp))
    acf = pd.DataFrame({t["vol"]: t["acf1_por_eletrodo"] for t in tmp}).T
    acf.to_csv(out / "acf_lag1_eeg.csv")
    mix = pd.concat([t["mixing"].table.assign(vol=t["vol"]) for t in tmp])
    mix.to_csv(out / "mixing_por_eletrodo.csv", index=False)
    return tab, freq, tmp, acf


if __name__ == "__main__":
    tab, freq, tmp, acf = rodar()
    print(tab.describe().round(3))
    print("ACF lag 1 média:", acf.to_numpy().mean().round(3))
    print(tmp[0]["mixing"])
    print(tmp[0]["temporal_escolha"])

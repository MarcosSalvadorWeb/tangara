"""Sensibilidade à exclusão do vol09 (comportamento desalinhado em um ensaio).

Compara três versões: 19 voluntários (principal), 20 com o vol09 como no arquivo original (o que a
IC fez) e 20 com o vol09 realinhado. Saídas em ``results/Sensitivity/tabelas``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config as C
from ..dados import carregar
from ..structure_selection.estimacao import carregar_resultados
from ..topography import topografia as T


def rodar():
    out = C.pasta("Sensitivity", "tabelas")
    base = pd.read_csv(C.METRICS / "Estimacao" / "modelos_escolhidos.csv")
    v9 = pd.DataFrame([r["final"] for r in carregar_resultados(["vol09"])])
    v9r = pd.DataFrame([r["final"] for r in carregar_resultados(["vol09"], tag="_realinhado")])
    v9r["ID"] = "vol09"
    linhas = []
    for nome, df in [("19 voluntários (principal)", base), ("20, vol09 original", pd.concat([base, v9])),
                     ("20, vol09 realinhado", pd.concat([base, v9r]))]:
        df = df.copy()
        df["k"] = df["k_escolhido"]
        tipo = "orig" if "original" in nome else "real" if "realinh" in nome else "base"
        arq = out / f"_modelos_{nome[:2]}_{tipo}.csv"
        df.to_csv(arq, index=False)
        topo = T.rodar(arq, sufixo=f"_{arq.stem}")["testes"]
        linhas.append({"versao": nome, "n_casos": len(df), "k_medio": df["k"].mean(),
                       "auc_teste_medio": df["AUC_Teste"].mean(),
                       "chi2_p": topo["p"], "omega": topo["omega"], "p_perm_voluntario": topo["p_perm_voluntario"],
                       "ic_p": topo["ic_p"], "ic_v_cramer": topo["ic_v_cramer"],
                       "ic_descartadas": topo["ic_descartadas"]})
    comp = pd.DataFrame(linhas)
    comp.to_csv(out / "comparacao_versoes.csv", index=False)
    d_orig, d_real = carregar("vol09"), carregar("vol09", realinhar=True)
    det = pd.DataFrame({"original": v9.set_index("Variavel")[["vizinhos", "AUC_Teste"]].to_dict("index"),
                        "realinhado": v9r.set_index("Variavel")[["vizinhos", "AUC_Teste"]].to_dict("index")})
    det.to_csv(out / "vol09_vizinhancas.csv")
    acerto = pd.Series({"acerto_original": d_orig.taxa_acerto, "acerto_realinhado": d_real.taxa_acerto,
                        "coincide_t_menos_1": float(np.mean(d_orig.gk_ch[1:] == d_orig.taker_ch[:-1]))})
    acerto.to_csv(out / "vol09_alinhamento.csv")
    return comp, det, acerto


if __name__ == "__main__":
    c, d, a = rodar()
    print(c.round(4).to_string())
    print(d)
    print(a)

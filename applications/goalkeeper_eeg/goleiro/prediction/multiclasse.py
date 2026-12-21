"""Classificação multiclasse One-versus-Rest (Seção 2.3.5 da IC) e comparação com o acaso.

Cada direção j tem uma regressão logística binária que usa só a sua vizinhança MRF ne(j); as três
probabilidades são normalizadas e a decisão é o argmax. O grupo controle permuta os rótulos do
teste (rompe a associação EEG-resposta), como na IC.

Saídas: ``results/Prediction_Tests/resultados_modelos.csv``, ``testes_hipotese.csv``,
``predicoes_modelos.csv`` e as curvas ROC em ``results/Graphics/roc``.
"""

from __future__ import annotations

import ast
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import config as C
from ..dados import carregar

warnings.filterwarnings("ignore")
ORDEM = ["bin_esquerda", "bin_meio", "bin_direita"]


def metricas(y, P) -> dict:
    """Métricas com as definições da IC: AUC OvR macro, acurácia balanceada média dos três problemas
    binários OvR (acaso = 0,5), F1 macro e Brier multiclasse normalizado para [0, 1] (dividido por 2).
    A acurácia balanceada multiclasse estrita (acaso = 1/3) também é guardada."""
    Y = np.eye(3)[y]
    yh = P.argmax(1)
    return {"roc_auc": roc_auc_score(y, P, multi_class="ovr"),
            "balanced_accuracy": float(np.mean([balanced_accuracy_score(y == j, yh == j) for j in range(3)])),
            "balanced_accuracy_mc": balanced_accuracy_score(y, yh),
            "f1_macro": f1_score(y, yh, average="macro"),
            "brier": float(np.mean(np.sum((P - Y) ** 2, axis=1))) / 2}


def ovr(vol: str, vizinhos: dict, extra: pd.DataFrame | None = None):
    """Probabilidades de teste do OvR; ``extra`` acrescenta colunas (ex.: contexto) a todos os submodelos."""
    v = carregar(vol)
    n = len(v.gk_ch)
    ntr = int(C.PCT_TREINO * n)
    P = np.zeros((n - ntr, 3))
    for j, alvo in enumerate(ORDEM):
        F = v.X[vizinhos[alvo]] if vizinhos.get(alvo) else pd.DataFrame(index=v.X.index)
        if extra is not None:
            F = pd.concat([F, extra], axis=1)
        y = v.alvo(alvo)
        if F.shape[1] == 0:
            P[:, j] = y[:ntr].mean()
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(F.iloc[:ntr], y[:ntr])
        P[:, j] = m.predict_proba(F.iloc[ntr:])[:, 1]
    P = P / P.sum(1, keepdims=True)
    return v.gk_ch[ntr:], P


def acaso(y, P, n_perm=1000, seed=C.SEED) -> dict:
    rng = np.random.default_rng(seed)
    ms = [metricas(rng.permutation(y), P) for _ in range(n_perm)]
    return {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}


def vizinhancas(arquivo=C.METRICS / "Estimacao" / "modelos_escolhidos.csv") -> dict:
    esc = pd.read_csv(arquivo)
    esc["vizinhos"] = esc["vizinhos"].map(ast.literal_eval)
    return {vol: dict(zip(g.Variavel, g.vizinhos)) for vol, g in esc.groupby("ID")}


def rodar(plot=True):
    viz = vizinhancas()
    linhas, preds = [], []
    for vol in C.VOLUNTARIOS:
        y, P = ovr(vol, viz[vol])
        real, ch = metricas(y, P), acaso(y, P)
        linhas.append({"vol_id": vol, **{f"{k}_real": v for k, v in real.items()},
                       **{f"{k}_acaso": v for k, v in ch.items()}})
        preds.append(pd.DataFrame({"vol_id": vol, "y": y, "p_esq": P[:, 0], "p_meio": P[:, 1], "p_dir": P[:, 2]}))
        if plot:
            from ..reporting.figuras import roc_voluntario
            roc_voluntario(vol, y, P, C.pasta("Graphics", "roc") / f"ROC_{vol}.png")
    res = pd.DataFrame(linhas)
    testes = []
    for k, menor in [("roc_auc", False), ("balanced_accuracy", False), ("f1_macro", False), ("brier", True)]:
        a, b = res[f"{k}_real"], res[f"{k}_acaso"]
        p = stats.wilcoxon(a, b, alternative="less" if menor else "greater").pvalue
        testes.append({"metrica": k, "real_media": a.mean(), "real_dp": a.std(), "acaso_media": b.mean(),
                       "acaso_dp": b.std(), "p_wilcoxon": p, "n": len(a)})
    out = C.pasta("Prediction_Tests")
    res.to_csv(out / "resultados_modelos.csv", index=False)
    pd.DataFrame(testes).to_csv(out / "testes_hipotese.csv", index=False)
    pd.concat(preds).to_csv(out / "predicoes_modelos.csv.gz", index=False)
    return res, pd.DataFrame(testes)


if __name__ == "__main__":
    r, t = rodar()
    print(t.round(4).to_string())

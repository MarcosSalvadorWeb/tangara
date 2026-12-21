"""Suficiência das vizinhanças: modelo reduzido (vizinhos) contra modelo completo (32 eletrodos).

Usa ``tangara.diagnostics.neighborhood_sufficiency`` (mesma família logística nos dois modelos,
como na IC) e acrescenta, a partir das perdas ponto a ponto, os três testes da IC:

* Diebold-Mariano (variância HAC de Newey-West) para a diferença de log-loss;
* Wilcoxon da probabilidade atribuída à classe observada, com p-valor por bootstrap em blocos;
* razão de verossimilhança com distribuição nula por bootstrap em blocos (MBB).

Novidade em relação à IC: o modelo **nulo** (só intercepto, sem EEG) e vizinhanças **aleatórias**
do mesmo tamanho entram na comparação.

Saídas: ``results/Stability_Tests/tables/resumo_geral.csv`` e ``report/{binary,ternary}``.
"""

from __future__ import annotations

import ast
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from tangara import diagnostics as dg

from .. import config as C
from ..dados import carregar

warnings.filterwarnings("ignore")


# ------------------------------------------------------------------ testes ponto a ponto
def diebold_mariano(d: np.ndarray, lag: int) -> tuple:
    d = np.asarray(d, float)
    n, m = len(d), d.mean()
    u = d - m
    s = u @ u / n
    for h in range(1, lag + 1):
        s += 2 * (1 - h / (lag + 1)) * (u[h:] @ u[:-h]) / n
    z = m / np.sqrt(s / n) if s > 0 else 0.0
    return float(z), float(2 * stats.norm.sf(abs(z)))


def _mbb(n, b, rng):
    starts = rng.integers(0, n - b + 1, int(np.ceil(n / b)))
    return np.concatenate([np.arange(s, s + b) for s in starts])[:n]


def bootstrap_media(x: np.ndarray, b: int, n_boot: int, rng) -> float:
    """p-valor bilateral de H0: E[x] = 0 por bootstrap em blocos móveis da série centrada."""
    x = np.asarray(x, float)
    obs = x.mean()
    c = x - obs
    null = np.array([c[_mbb(len(x), b, rng)].mean() for _ in range(n_boot)])
    return float((1 + np.sum(np.abs(null) >= abs(obs))) / (n_boot + 1))


def wilcoxon_blocos(diff: np.ndarray, b: int, n_boot: int, rng) -> float:
    diff = np.asarray(diff, float)
    obs = stats.wilcoxon(diff, zero_method="zsplit").statistic
    c = diff - np.median(diff)
    null = np.array([stats.wilcoxon(c[_mbb(len(c), b, rng)], zero_method="zsplit").statistic
                     for _ in range(n_boot)])
    mu = np.mean(null)
    return float((1 + np.sum(np.abs(null - mu) >= abs(obs - mu))) / (n_boot + 1))


def _prob_classe_obs(logp):
    return np.exp(logp)


# ------------------------------------------------------------------ uma vizinhança
def avaliar(vol: str, alvo: str, vizinhos: list, n_random: int = 100, n_boot: int = 2000) -> dict:
    v = carregar(vol)
    y = v.alvo(alvo)
    s = dg.neighborhood_sufficiency(v.X, y, vizinhos, neighborhood_model="logistic",
                                    train_size=C.PCT_TREINO, n_random=n_random, random_state=C.SEED)
    pw = s.pointwise
    ntr = int(C.PCT_TREINO * len(y))
    b = max(2, int(dg.estimate_block_size(y[:ntr], v.X.iloc[:ntr].to_numpy())["block_size"]))
    rng = np.random.default_rng(C.SEED)
    loss_diff = -pw["logp_full"] + pw["logp_neighborhood"]          # > 0: reduzido melhor
    dm_z, dm_p = diebold_mariano(loss_diff.to_numpy(), lag=b - 1)
    wil_p = wilcoxon_blocos(_prob_classe_obs(pw["logp_neighborhood"]) - _prob_classe_obs(pw["logp_full"]),
                            b, 499, rng)
    lr_p = bootstrap_media(pw["llr"].to_numpy(), b, n_boot, rng)
    acc_null = float(np.mean(pw["y"] == pd.Series(y[: int(C.PCT_TREINO * len(y))]).mode()[0]))
    sm = dict(s.summary)
    sm.pop("neighbors", None)
    ll_red, ll_full, ll_null = pw["logp_neighborhood"].sum(), pw["logp_full"].sum(), pw["logp_null"].sum()
    return {"vol_id": vol, "target": alvo, "task_type": "multiclass" if alvo == "gk_ch" else "binary",
            "neighbors": vizinhos, **sm, "block_size": b,
            "delta_logloss_vs_null": sm["logloss_neighborhood"] - sm["logloss_null"],
            "info_retention_loglik_pct": 100 * ll_full / ll_red if ll_red else np.nan,
            "ganho_vs_nulo_full": ll_full - ll_null, "ganho_vs_nulo_red": ll_red - ll_null,
            "accuracy_null": acc_null,
            "dm_stat": dm_z, "dm_pvalue": dm_p, "wilcoxon_prob_pvalue": wil_p, "lr_pvalue": lr_p,
            "_pointwise": pw.assign(vol_id=vol, target=alvo)}


def tost(x: np.ndarray, margem: float = 0.02) -> float:
    """TOST de uma amostra (t), como o TOSTER::TOSTone.raw da IC: p = max(p_inf, p_sup)."""
    x = np.asarray(x, float)
    n, m, se = len(x), x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    p1 = stats.t.sf((m + margem) / se, n - 1)
    p2 = stats.t.cdf((m - margem) / se, n - 1)
    return float(max(p1, p2))


def rodar(n_jobs=C.N_JOBS):
    esc = pd.read_csv(C.METRICS / "Estimacao" / "modelos_escolhidos.csv")
    esc["vizinhos"] = esc["vizinhos"].map(ast.literal_eval)
    tarefas = [(r.ID, r.Variavel, list(r.vizinhos)) for r in esc.itertuples()]
    # modelo de conjunção (multiclasse): união das três vizinhanças direcionais
    for vol, g in esc.groupby("ID"):
        uniao = sorted({e for viz in g["vizinhos"] for e in viz})
        tarefas.append((vol, "gk_ch", uniao))
    res = Parallel(n_jobs=n_jobs, verbose=2)(delayed(avaliar)(*t) for t in tarefas)
    pw = pd.concat([r.pop("_pointwise") for r in res])
    tab = pd.DataFrame(res)
    out = C.pasta("Stability_Tests", "tables")
    tab.to_csv(out / "resumo_geral.csv", index=False)
    pw.to_csv(C.pasta("Stability_Tests", "pointwise") / "pointwise_todos.csv.gz", index=False)
    resumir(tab)
    return tab


def resumir(tab: pd.DataFrame) -> dict:
    """Tabelas-síntese no formato das Tabelas A.3 (direções) e A.4 (conjunção) da IC."""
    tab = tab.copy()
    tab["delta_acc"] = tab["accuracy_neighborhood"] - tab["accuracy_full"]
    linhas = []
    for alvo, g in tab.groupby("target"):
        linhas.append({
            "target": alvo, "n": len(g), "k_medio": g["k"].mean(),
            "reducao_pct": 100 * (1 - g["k"].mean() / 32), "kl_mean": g["mean_kl"].mean(),
            "delta_acc": g["delta_acc"].mean(), "delta_logloss": g["delta_logloss"].mean(),
            "vitorias_acc_pct": 100 * np.mean(g["delta_acc"] > 0),
            "vitorias_logloss_pct": 100 * np.mean(g["delta_logloss"] < 0),
            "dm_aprov_pct": 100 * np.mean(g["dm_pvalue"] > 0.05),
            "wilcoxon_aprov_pct": 100 * np.mean(g["wilcoxon_prob_pvalue"] > 0.05),
            "lr_aprov_pct": 100 * np.mean(g["lr_pvalue"] > 0.05),
            "retencao_ll_pct": g["info_retention_loglik_pct"].mean(),
            "tost_acc_p": tost(g["delta_acc"]), "tost_logloss_p": tost(g["delta_logloss"]),
            # comparações novas
            "delta_logloss_vs_nulo": g["delta_logloss_vs_null"].mean(),
            "pct_reduzido_pior_que_nulo": 100 * np.mean(g["delta_logloss_vs_null"] > 0),
            "pct_completo_pior_que_nulo": 100 * np.mean(g["logloss_full"] > g["logloss_null"]),
            "aleatorias_melhores_pct": 100 * g["random_better_share"].mean(),
            "wilcoxon_vs_nulo_p": stats.wilcoxon(g["delta_logloss_vs_null"]).pvalue,
        })
    resumo = pd.DataFrame(linhas)
    for tipo in ("binary", "ternary"):
        d = C.pasta("Stability_Tests", "report", tipo)
        sub = resumo[resumo.target != "gk_ch"] if tipo == "binary" else resumo[resumo.target == "gk_ch"]
        sub.to_csv(d / "task_target_resumo.csv", index=False)
    return resumo


if __name__ == "__main__":
    t = rodar()
    print(resumir(t).T.to_string())

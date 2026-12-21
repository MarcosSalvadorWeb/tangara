"""Figuras da replicação: regularização, cardinalidade, topografia, suficiência e predição."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import config as C
from .figuras import AVES, COR_DIR, DIV, INST, SEQ, salvar, topomapa

REL = C.pasta("Graphics", "Relatorio")
CPX = C.pasta("Complexity_Analysis", "figuras")


def delta_ll(dl: dict):
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.2), sharey=False)
    for ax, est in zip(axs, ("maxtrain", "nested")):
        t = dl[est]
        t = t.drop(index="MÉDIA")
        cores = SEQ(np.linspace(0.3, 1, len(t)))
        for cor, (km, linha) in zip(cores, t.iterrows()):
            ax.plot(linha.index, linha.values, marker="o", ms=3, color=cor, lw=1.2, label=f"$k_{{max}}$={km}")
        ax.axvline(C.C0_FINAL, color=INST["golden_ochre"], ls="--", lw=1)
        ax.set_xlabel("penalidade $c_0$")
        ax.set_title("Critério da IC (seleção no treino inteiro)" if est == "maxtrain"
                     else "Validação aninhada (tangara)")
    axs[0].set_ylabel(r"$\Delta LL_{CV}$ (nats por fold)")
    axs[1].legend(fontsize=6.5, ncol=2, loc="upper right")
    fig.tight_layout()
    salvar(fig, "DeltaLLXc", REL, CPX)


def k_escolhido(tk: pd.DataFrame, tl: pd.DataFrame):
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.0))
    for ax, t, tit in [(axs[0], tk, "Sobre $k_{max}$ = 1..6"), (axs[1], tl, "Sem teto ($k_{max}$ = 6)")]:
        base = np.zeros(t.shape[1])
        cores = SEQ(np.linspace(0.15, 1, len(t)))
        for cor, (k, linha) in zip(cores, t.iterrows()):
            ax.bar([f"{c:.1f}" for c in t.columns], linha.values, bottom=base, color=cor, label=f"k={k}",
                   edgecolor="white", lw=0.4)
            base += linha.values
        ax.set_xlabel("penalidade $c_0$")
        ax.set_ylabel("% das seleções")
        ax.set_title(tit)
    axs[1].legend(fontsize=6.5, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    salvar(fig, "K_escolhido", REL, CPX)


def legacy_vs_nested(cv: pd.DataFrame, resumo: pd.DataFrame):
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.0))
    d = cv[cv.c0 == C.C0_FINAL].groupby(["estrategia", "k_max"])["val_mean_log_likelihood_mean"].agg(["mean", "sem"])
    for est, cor, rot in [("legacy", INST["muted_coral"], "rotina da IC"), ("nested", INST["deep_teal"], "aninhada")]:
        s = d.loc[est]
        axs[0].errorbar(s.index, s["mean"], yerr=s["sem"], marker="o", ms=3, color=cor, label=rot, capsize=2)
    axs[0].set_xlabel("$k_{max}$")
    axs[0].set_ylabel("log-verossimilhança média de validação\n(por observação)")
    axs[0].set_title(f"Validação cruzada, $c_0$ = {C.C0_FINAL}")
    axs[0].legend()
    s = resumo[resumo.c0 == C.C0_FINAL]
    axs[1].plot(s["k_max"], s["AUC_mean"], marker="o", color=AVES[0], label="AUC")
    axs[1].axhline(0.5, color="#999", ls=":", lw=0.8)
    axs[1].set_xlabel("$k_{max}$")
    axs[1].set_ylabel("AUC média no teste (30%)")
    axs[1].set_title("Desempenho fora da amostra")
    fig.tight_layout()
    salvar(fig, "legacy_vs_nested", CPX)


def topografia(contagens: pd.DataFrame, residuos: pd.DataFrame, sufixo=""):
    fig, axs = plt.subplots(1, 3, figsize=(8.6, 3.2))
    vmax = contagens.to_numpy().max()
    for ax, d in zip(axs, ["Esquerda", "Meio", "Direita"]):
        z = residuos[d]
        im = topomapa(ax, contagens[d].astype(float), vmin=0, vmax=vmax, destaque=set(z[z > 2].index))
        ax.set_title(f"{d} (n = {int(contagens[d].sum())})", color=COR_DIR[d])
    cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02)
    cb.set_label("vezes selecionado (19 voluntários)")
    salvar(fig, f"Topoplot_Final{sufixo}", REL)

    sel = residuos[(residuos.abs() > 1.96).any(axis=1)]
    fig, ax = plt.subplots(figsize=(3.6, 0.28 * len(sel) + 1))
    lim = max(3, np.abs(sel.to_numpy()).max())
    im = ax.imshow(sel.to_numpy(), cmap=DIV, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(3), sel.columns)
    ax.set_yticks(range(len(sel)), sel.index)
    for i in range(sel.shape[0]):
        for j in range(3):
            ax.text(j, i, f"{sel.iat[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(sel.iat[i, j]) > 2 else "k")
    fig.colorbar(im, ax=ax, fraction=0.05, label="resíduo ajustado $z$")
    ax.set_title("Resíduos ajustados ($|z|>1{,}96$)")
    ax.spines[:].set_visible(False)
    salvar(fig, f"residuos_ajustados{sufixo}", REL)


def ovr_vs_acaso(res: pd.DataFrame):
    mets = [("roc_auc", "ROC AUC"), ("balanced_accuracy", "Acurácia balanceada"), ("f1_macro", "F1 macro"),
            ("brier", "Brier (↓)")]
    fig, axs = plt.subplots(1, 4, figsize=(8.6, 2.6))
    for ax, (k, nome) in zip(axs, mets):
        a, b = res[f"{k}_real"], res[f"{k}_acaso"]
        for x0, x1 in zip(b, a):
            ax.plot([0, 1], [x0, x1], color="#bbb", lw=0.7)
        ax.scatter(np.zeros(len(b)), b, color="#888", s=10, zorder=3)
        ax.scatter(np.ones(len(a)), a, color=AVES[0], s=10, zorder=3)
        ax.set_xticks([0, 1], ["acaso", "OvR"])
        ax.set_title(nome, fontsize=9)
        ax.set_xlim(-0.4, 1.4)
    fig.tight_layout()
    salvar(fig, "PrevisaoModelos", REL, C.pasta("Prediction_Tests", "graficos"))


def suficiencia(tab: pd.DataFrame):
    """Log-loss de teste: completo x reduzido x nulo, por direção."""
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.1))
    b = tab[tab.target != "gk_ch"].copy()
    b["dir"] = b["target"].map(C.NOMES_DIRECAO)
    for i, d in enumerate(["Esquerda", "Meio", "Direita"]):
        s = b[b.dir == d]
        x = np.full(len(s), i) + np.random.default_rng(0).uniform(-0.12, 0.12, len(s))
        axs[0].scatter(x - 0.2, s["logloss_full"] - s["logloss_null"], s=9, color=INST["muted_coral"],
                       label="completo (32)" if i == 0 else None)
        axs[0].scatter(x + 0.2, s["logloss_neighborhood"] - s["logloss_null"], s=9, color=COR_DIR[d],
                       label="reduzido (vizinhos)" if i == 0 else None)
    axs[0].axhline(0, color="k", lw=0.8)
    axs[0].set_xticks(range(3), ["Esquerda", "Meio", "Direita"])
    axs[0].set_ylabel("log-loss − log-loss do nulo\n(> 0: pior que sem EEG)")
    axs[0].set_title("Diante do modelo nulo")
    axs[0].legend(fontsize=7)
    axs[1].hist(b["random_better_share"] * 100, bins=np.linspace(0, 100, 11), color=AVES[2], edgecolor="white")
    axs[1].axvline(50, color="k", ls=":", lw=0.8)
    axs[1].set_xlabel("% de vizinhanças aleatórias (mesmo k) melhores")
    axs[1].set_ylabel("casos (voluntário × direção)")
    axs[1].set_title("Diante do acaso estrutural")
    fig.tight_layout()
    salvar(fig, "suficiencia_nulo_aleatorio", REL, C.pasta("Graphics", "analise_estabilidade"))

"""Figuras da revisão (vazamento temporal) e das análises novas da v1.0."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import config as C
from .figuras import AVES, INST, salvar, topomapa

RV = C.pasta("Review", "figuras")
BH = C.pasta("Behavior_Analysis", "figuras")
GA = C.pasta("Graph_Analysis", "figuras")
CX = C.pasta("Complexity_Analysis", "figuras")


def vazamento(tab: pd.DataFrame, por_eletrodo: pd.DataFrame):
    rot = {"chute_t": "chute atual\n(sorteado, não visto)\n| escolha",
           "chute_t-1": "chute anterior\n(sorteado)\n| escolha",
           "chute_t+1": "chute seguinte\n(controle)", "escolha_t": "escolha\n| chute atual"}
    fig = plt.figure(figsize=(9.0, 3.3))
    ax = fig.add_axes([0.06, 0.2, 0.44, 0.68])
    ordem = list(rot)
    for i, c in enumerate(ordem):
        g = tab[tab.cenario == c]
        sig = g["p"] < 0.05
        pos, neg = 100 * np.mean(sig & (g["lambda"] > 0)), 100 * np.mean(sig & (g["lambda"] <= 0))
        ax.bar(i, pos, color=INST["deep_teal"], label="λ > 0" if i == 0 else None)
        ax.bar(i, neg, bottom=pos, color=INST["muted_coral"], label="λ < 0" if i == 0 else None)
    ax.axhline(5, color="k", ls=":", lw=0.9)
    ax.text(3.45, 5.4, "5% (acaso)", fontsize=7, ha="right")
    ax.set_xticks(range(4), [rot[c] for c in ordem], fontsize=6.8)
    ax.set_ylabel("% de testes eletrodo × voluntário\ncom p < 0,05")
    ax.set_title("O que o estado $Z_t$ do EEG sabe")
    ax.legend(fontsize=7, loc="upper right")
    for j, (c, tit) in enumerate([("chute_t", "chute atual"), ("chute_t-1", "chute anterior")]):
        a = fig.add_axes([0.53 + 0.23 * j, 0.08, 0.22, 0.8])
        im = topomapa(a, 100 * por_eletrodo[c], vmin=0, vmax=40, rotulos=False)
        a.set_title(f"% de voluntários\n(p < 0,05): {tit}", fontsize=8.5)
    cax = fig.add_axes([0.985, 0.2, 0.012, 0.55])
    fig.colorbar(im, cax=cax)
    salvar(fig, "vazamento_temporal", RV)


def comportamento(tab: pd.DataFrame, curvas: pd.DataFrame):
    fig, axs = plt.subplots(1, 3, figsize=(9.0, 2.9), gridspec_kw={"width_ratios": [1.1, 1.1, 1]})
    m = curvas.groupby("bloco")[["acerto_deterministico", "p2_dado_0"]].agg(["mean", "sem"])
    for col, cor, rot in [("acerto_deterministico", INST["deep_teal"], "acerto nos contextos\ndeterminísticos"),
                          ("p2_dado_0", INST["golden_ochre"], "P(escolha = 2 | chute = 0)")]:
        axs[0].errorbar(m.index * 150, m[(col, "mean")], yerr=m[(col, "sem")], marker="o", ms=3, color=cor,
                        label=rot, capsize=2)
    axs[0].axhline(0.7, color=INST["golden_ochre"], ls=":", lw=0.8)
    axs[0].set_xlabel("ensaio (blocos de 150)")
    axs[0].set_ylim(0.5, 1.0)
    axs[0].set_title("Aprendizagem ao longo da sessão")
    axs[0].legend(fontsize=6.5, loc="lower right")
    contagem = pd.Series([v for lst in tab["vizinhanca"] for v in lst]).value_counts()
    ordem = ["chute_t-1", "chute_t-2", "escolha_t-1", "escolha_t-2"]
    axs[1].barh(range(4), [contagem.get(o, 0) for o in ordem][::-1], color=AVES[0])
    axs[1].set_yticks(range(4), ordem[::-1])
    axs[1].set_xlabel(f"voluntários (de {len(tab)})")
    axs[1].set_title("Contexto usado (vizinhança da escolha)")
    axs[2].scatter(tab["p2_dado_0"], tab["acerto_deterministico"], color=AVES[2], s=16)
    axs[2].axvline(0.7, color="#999", ls=":", lw=0.8)
    axs[2].axvline(1.0, color="#999", ls="--", lw=0.8)
    axs[2].text(0.705, 0.705, "matching", fontsize=6.5, rotation=90)
    axs[2].text(0.985, 0.705, "maximizar", fontsize=6.5, rotation=90, ha="right")
    axs[2].set_xlabel("P(escolha = 2 | chute anterior = 0)")
    axs[2].set_ylabel("acerto determinístico")
    axs[2].set_xlim(0.5, 1.02)
    axs[2].set_title("Estratégia por voluntário")
    fig.tight_layout()
    salvar(fig, "comportamento_contexto", BH)


def arestas(tab: pd.DataFrame, conv: pd.DataFrame):
    fig, axs = plt.subplots(1, 2, figsize=(8.0, 2.8))
    c = conv.groupby(["vol", "m"])["jaccard_full"].mean().reset_index()
    for v, g in c.groupby("vol"):
        axs[0].plot(g["m"], g["jaccard_full"], color="#ccc", lw=0.6)
    mm = c.groupby("m")["jaccard_full"].mean()
    axs[0].plot(mm.index, mm.values, color=INST["deep_teal"], lw=2, marker="o", ms=3)
    axs[0].set_xlabel("ensaios usados")
    axs[0].set_ylabel("Jaccard com o grafo\nda sessão inteira")
    axs[0].set_title("Convergência do grafo entre eletrodos")
    axs[1].hist(100 * tab["pct_confirmadas"], bins=np.arange(80, 102, 2.5), color=AVES[2], edgecolor="white")
    axs[1].set_xlabel("% das arestas da 1ª metade confirmadas na 2ª (BH 5%)")
    axs[1].set_ylabel("voluntários")
    axs[1].set_title("Teste honesto das arestas")
    fig.tight_layout()
    salvar(fig, "arestas_honestas_convergencia", GA)


def seletores(tab: pd.DataFrame, mc: pd.DataFrame):
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 2.9), gridspec_kw={"width_ratios": [1.4, 1]})
    nomes = {"exaustivo": "exaustivo\n(IC)", "aninhado": "aninhado\n(1 EP)", "guloso_kl": "guloso KL",
             "recozimento": "recozimento"}
    rng = np.random.default_rng(0)
    for i, (k, n) in enumerate(nomes.items()):
        g = tab[tab.estimador == k]
        d = g["logloss"] - g["logloss_nulo"]
        axs[0].scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, s=8, color=AVES[i], alpha=0.7)
        axs[0].hlines(d.mean(), i - 0.3, i + 0.3, color="k", lw=1.5)
    axs[0].axhline(0, color="#888", lw=0.8)
    ks = [tab[tab.estimador == k]["k"].mean() for k in nomes]
    axs[0].set_xticks(range(4), [f"{n}\nk médio {kk:.2f}".replace(".", ",") for n, kk in zip(nomes.values(), ks)],
                      fontsize=7)
    axs[0].set_ylabel("log-loss − log-loss do nulo")
    axs[0].set_title("Estimadores de vizinhança (binários)")
    nomes2 = {"uniao_binarias": "união das\nbinárias (IC)", "multiclasse_direta": "multiclasse\ndireta",
              "multiclasse_aninhada": "multiclasse\naninhada"}
    for i, (k, n) in enumerate(nomes2.items()):
        g = mc[mc.estimador == k]
        d = g["logloss"] - g["logloss_nulo"]
        axs[1].scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, s=10, color=AVES[i + 4], alpha=0.8)
        axs[1].hlines(d.mean(), i - 0.3, i + 0.3, color="k", lw=1.5)
    axs[1].axhline(0, color="#888", lw=0.8)
    ks2 = [mc[mc.estimador == k]["k"].mean() for k in nomes2]
    axs[1].set_xticks(range(3), [f"{n}\nk médio {kk:.2f}".replace(".", ",") for n, kk in zip(nomes2.values(), ks2)],
                      fontsize=7)
    axs[1].set_title("Escolha ternária")
    fig.tight_layout()
    salvar(fig, "seletores_alternativos", CX)

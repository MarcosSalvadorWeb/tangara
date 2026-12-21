"""Figuras das análises novas: grafos entre eletrodos, comunidades, voluntários, contexto e estabilidade."""

from __future__ import annotations

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from .. import config as C
from ..dados import eletrodos
from .figuras import AVES, DIV, INST, POS, SEQ, cabeca, salvar, topomapa

GA = C.pasta("Graph_Analysis", "figuras")
CA = C.pasta("Context_Analysis", "figuras")
ST = C.pasta("Graphics", "analise_estabilidade")


def consenso(cons: dict, tab: pd.DataFrame):
    F, grupos = cons["frequencia"], cons["grupos"]
    e = eletrodos()
    fig = plt.figure(figsize=(8.8, 3.9))
    ax = fig.add_axes([0.0, 0.02, 0.42, 0.92])
    iu = np.triu_indices(len(e), 1)
    for i, j in zip(*iu):
        f = F.iat[i, j]
        if f >= 0.5:
            (x0, y0), (x1, y1) = POS[e[i]], POS[e[j]]
            ax.plot([x0, x1], [y0, y1], color=INST["deep_teal"], lw=0.4 + 3.2 * (f - 0.5) * 2, alpha=0.25 + 0.7 * f,
                    zorder=1)
    cores_com = [AVES[k % len(AVES)] for k in range(grupos.max() + 1)]
    for n in e:
        x, y = POS[n]
        ax.scatter(x, y, s=120, color=cores_com[grupos[n]], edgecolor="white", lw=0.8, zorder=3)
        ax.text(x, y, n, ha="center", va="center", fontsize=4.8, color="white", fontweight="bold", zorder=4)
    cabeca(ax)
    ax.set_title("Grafo de consenso (aresta em ≥ 50% dos voluntários)\ncor = comunidade de Louvain")

    ax2 = fig.add_axes([0.47, 0.13, 0.22, 0.72])
    ordem = grupos.sort_values().index
    M = cons["coassociacao"].loc[ordem, ordem]
    im = ax2.imshow(M.to_numpy(), cmap=SEQ, vmin=0, vmax=1)
    ax2.set_xticks(range(len(ordem)), ordem, rotation=90, fontsize=4.5)
    ax2.set_yticks(range(len(ordem)), ordem, fontsize=4.5)
    ax2.set_title("Coassociação nas\ncomunidades individuais", fontsize=8.5)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)

    ax3 = fig.add_axes([0.80, 0.13, 0.19, 0.72])
    ax3.scatter(np.zeros(len(tab)) + np.random.default_rng(0).uniform(-0.1, 0.1, len(tab)), tab["ari_regioes"],
                color=AVES[2], s=14)
    ax3.axhline(0, color="#999", ls=":", lw=0.8)
    ax3.set_xticks([0], ["ARI com\nregiões 10–20"])
    ax3.set_xlim(-0.5, 0.5)
    ax3.set_title("Por voluntário", fontsize=8.5)
    salvar(fig, "grafo_consenso_comunidades", GA)


def distancia(res: list):
    from ..networks.grafos_eletrodos import distancia_fisica
    D = distancia_fisica()
    e = eletrodos()
    iu = np.triu_indices(len(e), 1)
    d = D.to_numpy()[iu]
    bins = np.quantile(d, np.linspace(0, 1, 9))
    centro, prob = [], []
    for r in res:
        a = r["adjacency"].loc[e, e].to_numpy()[iu]
        idx = np.clip(np.digitize(d, bins[1:-1]), 0, len(bins) - 2)
        prob.append([a[idx == b].mean() for b in range(len(bins) - 1)])
    prob = np.array(prob)
    centro = [(d[np.clip(np.digitize(d, bins[1:-1]), 0, len(bins) - 2) == b]).mean() for b in range(len(bins) - 1)]
    fig, axs = plt.subplots(1, 2, figsize=(8.0, 2.9))
    for p in prob:
        axs[0].plot(centro, p, color="#bbb", lw=0.6)
    axs[0].plot(centro, prob.mean(0), color=INST["deep_teal"], lw=2, marker="o", ms=3)
    axs[0].set_xlabel("distância entre eletrodos (unidades do mapa 10–20)")
    axs[0].set_ylabel("P(aresta)")
    axs[0].set_title("Arestas concentram-se entre vizinhos")
    fis = pd.read_csv(C.RESULTS / "Graph_Analysis" / "tabelas" / "adjacencia_fisica.csv")
    axs[1].bar(["pares possíveis", "arestas estimadas"],
               [100 * fis["pct_pares_adjacentes"].mean(), 100 * fis["pct_arestas_adjacentes"].mean()],
               color=[INST["muted_coral"], INST["deep_teal"]], yerr=[0, 100 * fis["pct_arestas_adjacentes"].std()],
               capsize=3)
    axs[1].set_ylabel("% entre eletrodos adjacentes\n(triangulação de Delaunay)")
    axs[1].set_title("Assinatura de condução de volume")
    fig.tight_layout()
    salvar(fig, "arestas_distancia", GA)


def voluntarios(res: dict, comp: pd.DataFrame):
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.6))
    for ax, (nome, r) in zip(axs, res.items()):
        G = r["ug"].to_networkx()
        pos = nx.spring_layout(G, seed=3, k=0.9)
        g = r["grupos"]
        cores = [AVES[int(g.get(n, 0)) % len(AVES)] for n in G.nodes]
        tam = [40 + 600 * (comp.loc[n, "acerto"] - 0.6) for n in G.nodes]
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#999", width=0.8)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_color=cores, node_size=tam, edgecolors="white")
        nx.draw_networkx_labels(G, pos, ax=ax, labels={n: n.replace("vol", "") for n in G.nodes}, font_size=6.5)
        rot = {"conectividade": "conectividade", "vizinhancas": "vizinhanças"}[nome]
        ax.set_title(f"Perfis de {rot}\n{r['n_arestas']} arestas, {g.nunique()} comunidades")
        ax.axis("off")
    fig.text(0.5, 0.01, "tamanho do nó ∝ taxa de acerto; cor = comunidade", ha="center", fontsize=7.5, color="#555")
    salvar(fig, "grafo_voluntarios", GA)


def contexto(tab: pd.DataFrame, inter: pd.DataFrame):
    fig, axs = plt.subplots(1, 3, figsize=(9.0, 3.0))
    ax = axs[0]
    cols = [("eeg_ic_roc_auc", "EEG\n(vizinhanças IC)"), ("contexto_roc_auc", "contexto\n(chutes t−1, t−2)"),
            ("contexto_eeg_roc_auc", "contexto\n+ EEG")]
    for i, (c, _) in enumerate(cols):
        ax.scatter(np.full(len(tab), i) + np.random.default_rng(i).uniform(-0.08, 0.08, len(tab)), tab[c], s=10,
                   color=[AVES[0], INST["golden_ochre"], INST["deep_teal"]][i])
    for _, r in tab.iterrows():
        ax.plot(range(3), [r[c] for c, _ in cols], color="#ccc", lw=0.5, zorder=0)
    ax.set_xticks(range(3), [n for _, n in cols], fontsize=7)
    ax.set_ylabel("ROC AUC no teste (OvR)")
    ax.axhline(0.5, color="#999", ls=":", lw=0.8)
    ax.set_title("Predição da escolha")
    ax = axs[1]
    g = [("g_sem_ajuste_grau_escolha", "sem ajuste"), ("g_ajustado_grau_escolha", "adjust_for=\ncontexto"),
         ("g_ctx_no_grau_escolha", "contexto\ncomo nó")]
    rng = np.random.default_rng(1)
    for i, (c, _) in enumerate(g, start=1):
        y = tab[c].to_numpy(float)
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(y)), y + rng.uniform(-0.12, 0.12, len(y)), s=12,
                   color=[AVES[0], INST["deep_teal"], INST["golden_ochre"]][i - 1], alpha=0.8)
        ax.hlines(y.mean(), i - 0.28, i + 0.28, color="k", lw=1.5)
    ax.set_xticks(range(1, 4), [n for _, n in g], fontsize=7)
    ax.set_xlim(0.5, 3.5)
    ax.set_ylabel("grau do nó 'escolha' (traço = média)")
    ax.set_title("Grafos conjuntos (tangara)")
    ax = axs[2]
    w = inter.pivot_table(index=["vol", "alvo", "eletrodo"], columns="condicao", values=["lambda", "p_wald"])
    sig_m = w[("p_wald", "marginal")] < 0.05
    sig_c = w[("p_wald", "contexto")] < 0.05
    ax.scatter(w[("lambda", "marginal")], w[("lambda", "contexto")], s=12,
               c=np.where(sig_c, INST["deep_teal"], np.where(sig_m, INST["muted_coral"], "#bbb")))
    lim = np.nanmax(np.abs(w["lambda"].to_numpy())) * 1.05
    ax.plot([-lim, lim], [-lim, lim], color="#999", ls=":", lw=0.8)
    ax.axhline(0, color="#ddd", lw=0.6)
    ax.axvline(0, color="#ddd", lw=0.6)
    ax.set_xlabel("λ marginal (eletrodo–direção)")
    ax.set_ylabel("λ dado o contexto")
    ax.set_title("Interações da IC após ajuste")
    fig.tight_layout()
    salvar(fig, "contexto_ganho", CA)

    fig, ax = plt.subplots(figsize=(4.0, 2.8))
    cols = [("auc_eeg32_chute_anterior", "chute\nanterior"), ("auc_eeg32_chute_atual", "chute atual\n(não visto)"),
            ("auc_eeg32_escolha", "escolha")]
    ax.boxplot([tab[c] for c, _ in cols], widths=0.5, patch_artist=True,
               boxprops={"facecolor": INST["warm_ivory"], "edgecolor": INST["deep_teal"]},
               medianprops={"color": INST["golden_ochre"]})
    ax.axhline(0.5, color="#999", ls=":", lw=0.8)
    ax.set_xticks(range(1, 4), [n for _, n in cols], fontsize=7.5)
    ax.set_ylabel("ROC AUC (32 eletrodos, teste)")
    ax.set_title("O que o EEG prevê")
    salvar(fig, "eeg_preve_contexto", CA)


def estabilidade(tab: pd.DataFrame, acf: pd.DataFrame):
    fig, axs = plt.subplots(1, 3, figsize=(9.0, 2.9), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    axs[0].hist(tab["freq_referencia"] * 100, bins=np.linspace(0, 100, 11), color=AVES[0], edgecolor="white",
                label="vizinhança inteira")
    axs[0].hist(tab["freq_primeiro"] * 100, bins=np.linspace(0, 100, 11), color=AVES[1], edgecolor="white",
                alpha=0.6, label="eletrodo mais estável")
    axs[0].set_xlabel("% das réplicas de bootstrap")
    axs[0].set_ylabel("casos")
    axs[0].set_title("Recuperação sob bootstrap em blocos")
    axs[0].legend(fontsize=6.5)
    axs[1].hist(tab["jaccard_metades"], bins=np.linspace(0, 1, 11), color=AVES[2], edgecolor="white")
    axs[1].set_xlabel("Jaccard 1ª × 2ª metade da sessão")
    axs[1].set_title("Mudança na sessão")
    im = topomapa(axs[2], acf.mean(), cmap=DIV, vmin=-0.5, vmax=0.5, rotulos=False)
    fig.colorbar(im, ax=axs[2], fraction=0.046, label="ACF lag 1")
    axs[2].set_title("Autocorrelação dos estados")
    fig.tight_layout()
    salvar(fig, "estabilidade_vizinhancas", ST)

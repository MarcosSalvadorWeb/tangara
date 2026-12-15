---
html_theme.sidebar_secondary.remove: true
---

# tangara

<div class="hero">
<div class="stripe"></div>
<div class="hero-title">tangara</div>
<div class="tagline">Markov random field graphs · discrete data · time series</div>
<p>Estimate which variables depend directly on each other, measure how strong each dependence is, test whether it
changed over time, and analyse the structure of the graph — with diagnostics, reports and figures that explain
themselves.</p>
<a class="btn-hero" href="en/quickstart.html">Get started</a>
<a class="btn-hero alt" href="en/methods/index.html">Methods</a>
<a class="btn-hero alt" href="pt/index.html">Português</a>
</div>

```python
import tangara as tg

data = tg.load_example("markets")                    # 6 assets, daily, states down / flat / up
tg.check_data(data.X); tg.check_mixing(data.X)       # is the table ready? how far does time dependence reach?
result = tg.fit_graph(data.X, tune=True)             # the graph, penalty chosen by temporal cross-validation
result.test_dependence_change(split="2022-03-01")    # did the interactions change, with marginals free?
result.structure(n_boot=100)                         # key nodes, bridges and motifs, with their stability
result.export("markets.graphml")                     # Gephi, Cytoscape, igraph, R, NetworkX
```

## What it does

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} Graph estimation
:link: en/methods/fit_graph
:link-type: doc
:img-top: _static/generated/graph_social_diag.png

Global penalised pseudo-likelihood (Leonardi & Severino, 2023), consistent under ψ-mixing; penalty tuned by
temporal cross-validation.
:::
:::{grid-item-card} Covariate adjustment
:link: en/methods/adjust_for
:link-type: doc
:img-top: _static/generated/adjust_compare.png

`adjust_for=` conditions every node on trends, calendars or common factors, so edges mean dependence beyond them.
:::
:::{grid-item-card} Serial dependence and mixing
:link: en/methods/check_mixing
:link-type: doc
:img-top: _static/generated/mixing_stocks.png

Ljung–Box, ψ-mixing decay and Politis–White blocks, summarised in one verdict and the block length of every tool.
:::
:::{grid-item-card} Edge interaction
:link: en/methods/test_interaction
:link-type: doc
:img-top: _static/generated/interaction_social.png

The conditional log odds ratio of an edge, free of the marginals, with a block-bootstrap Wald test.
:::
:::{grid-item-card} Dependence change
:link: en/methods/test_dependence_change
:link-type: doc
:img-top: _static/generated/markets_change.png

Did the interactions change between periods or groups? Marginal changes are absorbed, not mistaken for dependence.
:::
:::{grid-item-card} Graph change over time
:link: en/methods/graph_change
:link-type: doc
:img-top: _static/generated/markets_scan.png

Samples of window graphs, the W test of Cerqueira et al. (2017) and a change-point scan with block nulls.
:::
:::{grid-item-card} Graph structure
:link: en/methods/structure
:link-type: doc
:img-top: _static/generated/structure_social.png

Centralities, key nodes, articulation points, bridges and motifs against degree-preserving nulls, with bootstrap
stability.
:::
:::{grid-item-card} Communities
:link: en/methods/communities
:link-type: doc
:img-top: _static/generated/communities_social.png

Louvain partitions, Guimerà–Amaral roles, a modularity test against rewired graphs and co-assignment stability.
:::
:::{grid-item-card} Validation
:link: en/methods/test_edges
:link-type: doc
:img-top: _static/generated/edge_tests_social.png

Block bootstrap with Jaccard concordance, conditional permutation tests per edge, convergence curves.
:::
::::

## Documentation

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} English
:link: en/index
:link-type: doc

Installation, quickstart, user guide, method reference (one page per function and test), applications with
public data, theory and API.
:::
:::{grid-item-card} Português
:link: pt/index
:link-type: doc

Instalação, início rápido, guia do usuário, métodos, aplicações com dados públicos, teoria e referência da API;
o manual de métodos completo em PDF.
:::
::::

<p style="color:#5F6368;font-size:0.88rem;margin-top:1.5rem">tangara is named after a Brazilian bird; the data
colours of the package are bird palettes (arara-azul, tucano-toco, saíra-sete-cores, …), and the site uses its
institutional palette. Developed by Marcos Salvador (IME-USP) in a FAPESP undergraduate research project advised by
Prof. Florencia Leonardi.</p>

```{toctree}
:hidden:
:maxdepth: 2

English <en/index>
Português <pt/index>
API <api>
```

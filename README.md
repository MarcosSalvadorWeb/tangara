# tangara

**Markov random field graphs for discrete data and time series.** Estimate which variables depend on
which, check that the answer is reliable, test whether the dependence changed over time, find
communities of variables, and build graphs between individuals from their characteristics.

The name comes from *Tangara*, the genus of the saíra-sete-cores; the default colours of every plot come
from Brazilian birds (`tg.show_birds()`). Until version 0.4 the package was called `mrfselect`;
`import mrfselect` still works (with a warning).

*Português abaixo.*

```python
import tangara as tg

data = tg.load_example("social")              # 12 people, binary opinions over 3000 steps
print(tg.analyze_temporal(data.X))            # serial dependence, block length, psi-mixing
result = tg.fit_graph(data.X, tune=True)      # graph, penalty chosen by temporal cross-validation
result.report(plot=True)                      # formatted report + figure (details=True for more)

result.bootstrap(n_jobs=-1)                   # stability (Jaccard), all cores, with a progress bar
result.test_edges(split=True)                 # honest permutation test of each edge
result.test_interaction("Ana", "Bruno")       # size of one interaction (log odds ratio) and its test
result.scan_change(window=500)                # did the graph change? (Cerqueira et al., 2017)
result.test_dependence_change(0.5)            # did the interactions change? (split: row, fraction or date)
result.structure(n_boot=100)                  # key nodes, bridges, motifs and their stability
result.export("graph.graphml")                 # Gephi, Cytoscape, igraph, R, NetworkX
result.communities().report(plot=True)        # blocks of mutually dependent variables

X, coding = tg.prepare(raw_table, n_states=3) # from raw data (numbers, text, missing values)
units = tg.fit_unit_graph(species, features=traits, log=traits)   # graph between individuals
units.compare_groups(species["Order"], "order")                      # homophily test
```

## What is inside

| task | functions |
|---|---|
| graph between variables | `fit_graph` (global estimator of Leonardi & Severino 2023, node-wise, greedy), `GraphResult` |
| temporal diagnostics | `analyze_temporal`: ACF, Ljung–Box (codes and volatility), Politis–White blocks, psi-mixing |
| validation | `bootstrap` (subsample, block, cluster), `test_edges` (conditional/block permutation, BH), `convergence_curve` |
| one interaction | `test_interaction`: conditional log odds ratio of an edge, bootstrap interval, three tests |
| change over time | `test_graph_change` (W, Jaccard D_J), `scan_graph_change`, `test_dependence_change` (marginals fixed) |
| communities | `result.communities()` / `find_communities`: Louvain, modularity test, roles, stability, comparison |
| graphs between units | `fit_unit_graph` (mutual/union kNN), homophily, QAP, Mantel, Moran, communities |
| data preparation | `prepare`, `discretize`, `binarize`, `add_lags` |
| speed and look | `n_jobs` and `progress` everywhere, `tg.set_config`; `tg.bird_palette`, `tg.use_birds` |

Every result prints a formatted report (`print(result)`), has `result.report(plot=..., details=...)` and
`result.plot()`, and keeps its numbers in DataFrame attributes.

## Install

```bash
pip install -e ".[all]"        # from a clone; Python >= 3.9
```

## Documentation and reports

* Website (English and Portuguese): `docs/site` — build with `sphinx-build docs/site/source docs/site/_build/html`.
* Methods manual (every method: formula, computation, rationale; Portuguese): `docs/report/v06/tangara_v0.6.1_manual_de_metodos.pdf`.
* Main report (article style, Portuguese): `docs/report/v06/tangara_v0.6.1_artigo.pdf`.
* Efficacy and convergence report: `docs/report/v06/tangara_v0.6.1_eficacia.pdf`.
* Companion articles: birds `docs/report/v06/tangara_v0.6.1_aves.pdf`, California communities `docs/report/v06/tangara_v0.6.1_comunidades.pdf`.
* Getting raw data into shape: `tg.format_data`, `tg.from_long`, `tg.events_to_table` (see the site page *Data format*).
* Applications with public data: `applications/` (exchange rates, AVONET birds, California block groups).
* Review councils (independent reviews and syntheses): `docs/conclave/` (0.4) and `docs/conclave/v05/` (0.5); theory review `docs/conclave/v06/` (0.6).

## Português

**Grafos de campos aleatórios de Markov para dados discretos e séries temporais.** O pacote estima quais
variáveis dependem de quais, verifica se a resposta é confiável, testa se a dependência mudou ao longo do
tempo, encontra comunidades de variáveis e constrói grafos entre indivíduos a partir das suas
características. O nome vem do gênero *Tangara*, da saíra-sete-cores, e as cores dos gráficos vêm de aves
brasileiras. O exemplo acima funciona igual; a documentação em português está no site
(`docs/site/source/pt`) e os relatórios em PDF em `docs/report/v05`. Até a versão 0.4 o pacote se chamava
`mrfselect`; os nomes antigos continuam funcionando. Veja `docs/migracao.md`.

## References

Leonardi & Severino (2023), arXiv:2311.01999 · Leonardi, Carvalho & Frondana (2023), *Scand. J. Statist.* ·
Cerqueira, Fraiman, Vargas & Leonardi (2017), *IEEE Trans. Netw. Sci. Eng.* 4(2) · Politis & White (2004) ·
Blondel et al. (2008) · Guimerà & Amaral (2005) · Agresti (2013), *Categorical Data Analysis*.

Developed from the FAPESP scientific-initiation project 2025/06138-1 (IME-USP, advisor Florencia Leonardi).

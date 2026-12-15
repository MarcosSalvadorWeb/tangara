# Reports, figures and export

Every result object prints the same kind of report, draws a four-panel figure and can be saved or exported.

## Reports

```python
print(result)                              # default report: the tests used in the literature
result.report(details=True)                # plus secondary diagnostics
result.save_report("graph.md", figure=True)    # .txt, .md, .html or .tex, with the figure next to it
md = result.to_markdown(); html = result.to_html(); tex = result.to_latex()
```

```{literalinclude} ../../_static/generated/export_markdown.txt
:language: markdown
```

## Figures

Every `plot()` draws four panels (a)–(d), in the spirit of the diagnostic plots of GAMLSS: the estimate, its
uncertainty, a check of the assumptions and the decision. Single panels are available with `kind=` (e.g.
`result.plot(kind="graph")`, `tests.plot(kind="effects")`, `dep.plot(kind="forest")`). Colours come from the bird
palettes (`tg.show_birds()`); states appear with their labels.

## Export

```python
result.export("graph.graphml")             # Gephi, Cytoscape, igraph, R
result.export("graph.gexf")                # Gephi
result.export("edges.csv")                 # edge list with strength, CMI, association
result.export("graph.json")                # node-link JSON for D3
G = result.export()                        # a networkx.Graph
tg.export_graph(result, "g.graphml", communities=com, node_data=st.nodes.set_index("node"))
```

## Reproducibility

```python
tg.set_seed(2026)        # every random_state=None now draws from one package generator
```

A script run twice from the top gives the same p-values, bands and communities. Functions given an explicit
`random_state` are not affected, and parallel runs give the same results for any `n_jobs`.

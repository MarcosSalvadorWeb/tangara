# Reports, figures, seeds and export

Everything a result prints can be saved, every graph exported, and every analysis made reproducible.

<div class="signature">result.save_report('graph.md', figure=True); result.export('graph.graphml'); tg.set_seed(2026)</div>

## What it computes

<div class="definition-box"><div class="box-title">Definition</div>

* Reports: `print(result)`, `report(details=True)`, `to_markdown()`, `to_html()`, `to_latex()`,
  `save_report(path, figure=True)` (`.txt`, `.md`, `.html`, `.tex`).
* Figures: every `plot()` has four panels (a)–(d): the estimate, its uncertainty, the check of the assumptions and
  the decision.
* Export: GraphML (Gephi, Cytoscape, igraph, R), GEXF, GML, CSV edge list, JSON node-link (D3) or a NetworkX
  graph, with strength, CMI, association, state labels and communities as attributes.

</div>

## How the package computes it

<div class="how-box"><div class="box-title">In the package</div>

`tg.set_seed(s)` makes every `random_state=None` draw from one package generator started at $s$; parallel tasks
get seeds spawned by `SeedSequence`, so results do not depend on `n_jobs`.

</div>

## Why it is a good method

<div class="why-box"><div class="box-title">Why it works</div>

Reports and figures generated from the results themselves keep text and numbers consistent; standard network formats make the graph usable in the tools people already have.

</div>

## Output

```{literalinclude} ../../_static/generated/export_markdown.txt
:language: none
```

## See also

* API: {py:obj}`tangara.export_graph`
* Methods manual (PDF, Portuguese): every formula with its proof sketch and references.
* [Theory](../theory.md) and the [user guide](../guide/index.md).

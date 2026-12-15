# Graph structure

Which nodes and edges organise the graph, and how stable is that?

<div class="signature">result.structure(n_null=200, n_boot=0, communities=None)</div>

## What it computes

<div class="definition-box"><div class="box-title">Definition</div>

Degree (size of the Markov blanket), strength, betweenness, closeness, eigenvector, clustering, $k$-core; **key
nodes** (best mean rank of degree, strength and betweenness); **articulation points** and **bridges**; motifs
(triangles $\mathrm{tr}(A^3)/6$, open triads, 3-stars, 4-cycles, 4-cliques) against degree-preserving random graphs
($z$-scores, two-sided Monte Carlo p-values); small-world ratios $C/C_{\mathrm{null}}$, $L/L_{\mathrm{null}}$.

</div>

## How the package computes it

<div class="how-box"><div class="box-title">In the package</div>

With `n_boot > 0` everything is recomputed on bootstrap graphs: 90% intervals of degree and betweenness, $P$(key node) and $P$(bridge).

</div>

## Why it is a good method

<div class="why-box"><div class="box-title">Why it works</div>

In a Markov graph these measures read probabilistically: removing an articulation point leaves conditionally
independent parts; a bridge is the only route of dependence between two groups. In the S13 study the true bridge
between two blocks was found in 98.8% of the estimated graphs.

</div>

<div class="caveat-box"><div class="box-title">When it fails</div>

Measures of an *estimated* graph inherit its estimation error; look at the bootstrap columns.

</div>

## Output

```{literalinclude} ../../_static/generated/structure_social.txt
:language: none
```

## Figure

```{figure} ../../_static/generated/structure_social.png
:class: framed
:width: 100%

(a) graph with key nodes, articulation points and bridges, (b) centralities, (c) motif z-scores, (d) bootstrap stability of the key nodes.
```

## See also

* API: {py:obj}`tangara.analyze_graph`
* Methods manual (PDF, Portuguese): every formula with its proof sketch and references.
* [Theory](../theory.md) and the [user guide](../guide/index.md).

# Graph structure

Once the graph is estimated, `result.structure()` describes how it is organised: which nodes concentrate the
dependence, which edges hold the graph together, and which small patterns are more frequent than chance.

```python
st = result.structure(n_null=200, n_boot=100, communities=result.communities())
print(st); st.plot()
st.nodes          # centralities per node (with bootstrap intervals)
st.bridges        # edges whose removal disconnects the graph
st.motifs         # observed counts against degree-preserving random graphs
```

```{literalinclude} ../../_static/generated/structure_social.txt
:language: none
```

```{figure} ../../_static/generated/structure_social.png
:class: framed

(a) node size = betweenness, black ring = articulation point, dashed = bridge; (b) centralities; (c) motif
z-scores; (d) probability of being a key node across bootstrap graphs.
```

## Reading the measures in a Markov graph

| Measure | Meaning for conditional dependence |
|---|---|
| degree | size of the Markov blanket: how many variables the node depends on directly |
| strength | sum of the pseudo-log-likelihood drops of its edges |
| betweenness | how much of the dependence between other variables passes through the node |
| articulation point | removing it disconnects the graph: the parts are conditionally independent given it |
| bridge | the only route of dependence between two groups of variables |
| triangles, 4-cliques | tightly knit groups of mutually dependent variables |

Motifs are compared with graphs rewired by double edge swaps, which keep every degree (Maslov & Sneppen, 2002):
$z>2$ for triangles means more clustering than the degrees imply. With `n_boot > 0` every quantity is recomputed
on graphs re-estimated by block subsampling, so a key node or a bridge comes with the probability of being one.

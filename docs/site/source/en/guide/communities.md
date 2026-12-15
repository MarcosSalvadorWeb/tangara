# Communities

**Question:** do the variables split into groups that depend mostly on each other — clusters of
currencies, brain regions, friends?

## Idea

A **community** is a set of nodes with many edges inside and few to the rest of the graph. On the
Markov graph of the variables, a community is a block of variables that are conditionally dependent
mostly on each other. The partition is chosen by maximising the **modularity** (Newman, 2006)

$$Q=\frac{1}{2m}\sum_{i,j}\Big[w_{ij}-\frac{k_i k_j}{2m}\Big]\mathbf 1\{c_i=c_j\},$$

where $w_{ij}$ is the edge weight (by default the edge strength, the drop in pseudo-log-likelihood
when the edge is removed), $k_i=\sum_j w_{ij}$ and $2m=\sum_i k_i$. The Louvain algorithm (Blondel et
al., 2008) is randomised, so the best of 25 starts is kept.

## In practice

```python
result = tg.fit_graph(X, tune=True)
com = result.communities()          # or tg.communities(result)
com.test(n_perm=199)                # is Q larger than in random graphs with the same degrees?
com.stability(n_boot=100)           # do the communities survive re-estimation of the graph?
com.compare(known_groups)           # agreement with known labels (ARI, NMI)
print(com); com.plot()
```

```{literalinclude} ../../_static/generated/communities_social.txt
:language: none
```

![communities](../../_static/generated/communities_social.png)

## How to read it

* **Q** alone is not evidence: random graphs with the same degrees also have high modularity
  (Guimerà, Sales-Pardo & Amaral, 2004). `test()` rewires the graph keeping every degree, finds the
  communities again and compares. With few edges (small graphs) the test has little power.
* **conductance** = share of a community's edges that leave it (0 = isolated block).
* **roles** (Guimerà & Amaral, 2005): hubs ($z\ge2.5$, which needs communities of 8 or more nodes) are
  *provincial*, *connector* or *kinless*; other nodes are *ultra-peripheral*, *peripheral*, *connector*
  (edges spread over several communities: where dependence travels between blocks) or *kinless*.
* `test()` uses the 0/1 graph: rewiring keeps the degrees but could not keep weighted strengths.
* **stability** re-estimates the graph on bootstrap sub-samples and finds the communities again; the
  co-assignment matrix gives, for each pair, the share of replicates in which they fall together.
  A mean adjusted Rand index below about 0.4 means the partition is not reliable.

The same object comes from a graph between units (`unit_graph.communities()`), an adjacency matrix
or a networkx graph (`tg.find_communities(A)`). Other algorithms: `method="greedy"`,
`"label_propagation"` or `"spectral"` (with `n_communities`).

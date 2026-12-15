# Graphs between units

**Question:** if every individual (species, region, patient, country) is linked to the individuals
most similar to it, what structure appears — and does it match an external structure such as a
taxonomy, a habitat or the map?

Here the **nodes are the rows** of the data. Unit $j$ is a neighbour of unit $i$ when it is among the
$k$ units with the closest covariate profile.

```python
ug = tg.fit_unit_graph(data, features=[...], log=[...], k="auto", rule="mutual",
                        metric=["euclidean", "manhattan"])
ug.compare_groups(data["Order"], "order")
ug.compare_distance(tg.taxonomic_distance(data[["Order", "Family", "Genus"]]), "taxonomy")
ug.stability(n_boot=50)
print(ug); ug.plot(color_by=data["Order"]); ug.plot_tuning()
```

```{literalinclude} ../../_static/generated/units_raptors.txt
:language: none
```

![units](../../_static/generated/units_raptors.png)

## Choosing $k$ and the distance (multivariate optimisation)

Every unit is reconstructed from its $k$ nearest units,
$\hat z_i(k)=\frac1k\sum_{j\in N_k(i)} z_j$, and the leave-one-out error
$E(k)=\frac{1}{nd}\sum_i\lVert z_i-\hat z_i(k)\rVert^2$ is computed for each $k$ and each distance
in `metric`. The pair $(k,\text{distance})$ with the smallest error is used (`k_rule="min"`), or the
smallest $k$ within one standard error (`k_rule="one_se"`).

## Rules

* `rule="mutual"` (AND): edge when *both* units are among each other's $k$ nearest — sparse, robust,
  can leave isolated units.
* `rule="union"` (OR): edge when *either* is — every unit has at least $k$ links; better for
  community detection.

## Comparisons

| method | test | output |
|---|---|---|
| `compare_groups(labels)` | homophily, label permutation | share of edges within a label, expected share, Newman's assortativity $r$ |
| `compare_graph(other)` | Jaccard, QAP (node relabelling) | overlap with e.g. a spatial graph |
| `compare_distance(D)` | Mantel (Spearman) | correlation of covariate and external distances |
| `morans_i(values)` | Moran's $I$ | autocorrelation of a variable on the graph |
| `communities()` | Louvain | community label of every unit |
| `stability(scheme="features")` | resample covariates (like Felsenstein's bootstrap) | edge support, mean Jaccard |

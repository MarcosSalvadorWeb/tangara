# Communities

Which variables form blocks of mutual dependence?

<div class="signature">com = result.communities(); com.test(); com.stability(); com.roles()</div>

## What it computes

<div class="definition-box"><div class="box-title">Definition</div>

Modularity $Q=\frac1{2m}\sum_{i,j}[w_{ij}-k_ik_j/2m]\mathbf 1\{c_i=c_j\}$ with edge strengths as weights; within-module
$z$-score and participation $P_i=1-\sum_c(k_{ic}/k_i)^2$ give the seven Guimerà–Amaral roles.

</div>

## How the package computes it

<div class="how-box"><div class="box-title">In the package</div>

Louvain with 25 starts (best $Q$); `test()` compares $Q$ of the 0/1 graph with degree-preserving rewired graphs
(double edge swaps) partitioned by the same method; `stability()` repeats the partition on bootstrap graphs (ARI,
co-assignment, consensus); `compare(labels)` gives ARI and NMI.

</div>

## Why it is a good method

<div class="why-box"><div class="box-title">Why it works</div>

Random graphs also have high modularity (Guimerà et al., 2004): only the comparison with a null that keeps the degrees says whether there are blocks beyond what the degrees imply.

</div>

<div class="caveat-box"><div class="box-title">When it fails</div>

The modularity test has little power in graphs of 10–20 variables; roles are computed on strengths (the thresholds were calibrated on degrees).

</div>

## Output

```{literalinclude} ../../_static/generated/communities_social.txt
:language: none
```

## Figure

```{figure} ../../_static/generated/communities_social.png
:class: framed
:width: 100%

(a) graph coloured by community, (b) node roles, (c) co-assignment over bootstrap graphs, (d) modularity test.
```

## See also

* API: {py:obj}`tangara.find_communities`
* Methods manual (PDF, Portuguese): every formula with its proof sketch and references.
* [Theory](../theory.md) and the [user guide](../guide/index.md).

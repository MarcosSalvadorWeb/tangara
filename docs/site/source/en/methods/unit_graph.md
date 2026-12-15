# Graphs between units

Which units (species, regions, people) have similar profiles?

<div class="signature">tg.fit_unit_graph(Z, features=None, metric='euclidean', rule='mutual')</div>

## What it computes

<div class="definition-box"><div class="box-title">Definition</div>

$k$-nearest-neighbour graph on standardised covariates $z_i\in\mathbb R^q$ with a distance $\delta$; $k$ minimises the
leave-one-out reconstruction error $E(k)=\frac1{nq}\sum_i\|z_i-\frac1k\sum_{j\in N_k(i)}z_j\|^2$. Comparisons:
homophily and assortativity, Mantel test, Moran's $I$, communities.

</div>

## How the package computes it

<div class="how-box"><div class="box-title">In the package</div>

Mutual or union rule; Euclidean, Mahalanobis or Gower distance; bootstrap stability of the edges; Mantel and Moran tests are one-sided.

</div>

## Why it is a good method

<div class="why-box"><div class="box-title">Why it works</div>

Aggregate questions (homophily, correlograms, communities) are stable even when single edges are not.

</div>

<div class="caveat-box"><div class="box-title">When it fails</div>

The Mantel test is liberal under spatial autocorrelation (Legendre et al., 2015).

</div>

## Output

```{literalinclude} ../../_static/generated/units_raptors.txt
:language: none
```

## Figure

```{figure} ../../_static/generated/units_raptors.png
:class: framed
:width: 100%

Raptors: unit graph coloured by order and the choice of $k$.
```

## See also

* API: {py:obj}`tangara.fit_unit_graph`
* Methods manual (PDF, Portuguese): every formula with its proof sketch and references.
* [Theory](../theory.md) and the [user guide](../guide/index.md).

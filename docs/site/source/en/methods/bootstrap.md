# Bootstrap concordance

How stable is the estimated graph under resampling?

<div class="signature">result.bootstrap(n_boot=200, scheme='subsample', block_size=None, n_jobs=None)</div>

## What it computes

<div class="definition-box"><div class="box-title">Definition</div>

For $b=1,\dots,B$ the graph is re-estimated on a resample and compared with the full-data graph by the Jaccard
index $J=|E\cap E^*_b|/|E\cup E^*_b|$; the edge frequencies $\bar g_{ij}$ give the stable graph
$\{ij:\bar g_{ij}\ge 0.6\}$.

</div>

## How the package computes it

<div class="how-box"><div class="box-title">In the package</div>

Schemes: `"subsample"` (half of the blocks without replacement, default), `"stationary"`, `"mbb"`, `"cbb"`,
`"iid"`, `"cluster"` (groups). Parallel with per-replicate seeds; covariates of `adjust_for` follow the rows.

</div>

## Why it is a good method

<div class="why-box"><div class="box-title">Why it works</div>

Block subsampling (Politis, Romano & Wolf, 1999) is valid under weak mixing conditions even where the bootstrap
with replacement fails (model selection is not a smooth function of the data). The Jaccard index separates lost
reference edges from extra edges and is comparable across graph sizes.

</div>

<div class="caveat-box"><div class="box-title">When it fails</div>

With slow mixing, half-length subsamples are pessimistic (lower Jaccard than fresh samples of the same size).

</div>

## Output

```{literalinclude} ../../_static/generated/bootstrap_social.txt
:language: none
```

## Figure

```{figure} ../../_static/generated/bootstrap_social.png
:class: framed
:width: 100%

(a) Jaccard distribution, (b) Monte Carlo convergence, (c) edge selection frequencies, (d) stable graph.
```

## See also

* API: {py:obj}`tangara.GraphResult.bootstrap`
* Methods manual (PDF, Portuguese): every formula with its proof sketch and references.
* [Theory](../theory.md) and the [user guide](../guide/index.md).

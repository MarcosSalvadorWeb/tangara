# Convergence curve

Has the graph stabilised, or would more data change it?

<div class="signature">result.convergence_curve(sizes=None, n_rep=20, sampling='window')</div>

## What it computes

<div class="definition-box"><div class="box-title">Definition</div>

For growing sub-sample sizes $m$, the graph is re-estimated on `n_rep` windows (or random subsets) of $m$ rows,
and the mean Jaccard with the full-data graph, the number of edges and the Hamming distance are recorded.

</div>

## How the package computes it

<div class="how-box"><div class="box-title">In the package</div>

Sizes default to a geometric grid up to $0.9n$. Parallel; results do not depend on `n_jobs`.

</div>

## Why it is a good method

<div class="why-box"><div class="box-title">Why it works</div>

A consistent estimator gives a curve that rises to 1; a curve still rising at the largest $m$ says the sample is
too small for a stable graph. The efficacy report turns this into a practical guide of sample sizes.

</div>

## Figure

```{figure} ../../_static/generated/convergence_social.png
:class: framed
:width: 100%

(a) Jaccard with the full-data graph, (b) number of edges, (c) Hamming distance, (d) replicate spread, against $m$.
```

## See also

* API: {py:obj}`tangara.GraphResult.convergence_curve`
* Methods manual (PDF, Portuguese): every formula with its proof sketch and references.
* [Theory](../theory.md) and the [user guide](../guide/index.md).

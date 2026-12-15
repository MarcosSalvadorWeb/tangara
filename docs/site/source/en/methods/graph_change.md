# Graph change over time

Has the graph changed, and when?

<div class="signature">result.test_change(split, n_windows=None); result.scan_change(n_windows=None, permutation='auto')</div>

## What it computes

<div class="definition-box"><div class="box-title">Definition</div>

The series is cut into $m$ windows, each with its own graph. For two periods with mean graphs $\bar g^A,\bar g^B$:
$W=\sum_{i<j}|\bar g^A_{ij}-\bar g^B_{ij}|$ (Cerqueira et al., 2017), $M=\max_{i<j}|\cdot|$ and the Jaccard contrast
$D_J=\bar J_{\mathrm{within}}-\bar J_{\mathrm{between}}$. The scan uses
$T(k)=\sqrt{k(m-k)/m}\sum_{i<j}|\bar g^{1:k}_{ij}-\bar g^{k+1:m}_{ij}|$ and its maximum.

</div>

## How the package computes it

<div class="how-box"><div class="box-title">In the package</div>

Nulls: `"exchangeable"` (random re-splits), `"block"` (shuffles blocks of 3 consecutive windows) and `"cyclic"`.
The default `"auto"` uses the block null for ordered windows when there are at least 24 windows or dependence is
detected; both p-values are always printed.

</div>

## Why it is a good method

<div class="why-box"><div class="box-title">Why it works</div>

With exchangeable window graphs the permutation p-value is exact. Neighbouring windows of a slowly mixing process
give similar graphs; the block null keeps that short-range dependence. Power is high when edges appear or vanish.

</div>

<div class="caveat-box"><div class="box-title">When it fails</div>

These tests compare *estimated* graphs: a change of marginals changes the estimator's power and can produce a
rejection; confirm with the dependence change test.

</div>

## Output

```{literalinclude} ../../_static/generated/markets_scan.txt
:language: none
```

## Figure

```{figure} ../../_static/generated/markets_scan.png
:class: framed
:width: 100%

(a) scan profile $T(k)$, (b) Jaccard between window graphs, (c) edges that differ most, (d) null distribution of $\max_k T(k)$.
```

## See also

* API: {py:obj}`tangara.GraphResult.scan_change`
* Methods manual (PDF, Portuguese): every formula with its proof sketch and references.
* [Theory](../theory.md) and the [user guide](../guide/index.md).

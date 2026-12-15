# Dependence change test

Did the interactions change between periods or groups, with the marginals free to change?

<div class="signature">result.test_dependence_change(split='2022-03-01' | groups=labels, n_boot=300)</div>

## What it computes

<div class="definition-box"><div class="box-title">Definition</div>

For each edge, $H_0:\lambda^{(1)}=\dots=\lambda^{(G)}$ with $\alpha^{(g)}_s,\beta^{(g)}_s$ free;
$W=\sum_g(\hat\lambda_g-\bar\lambda)^\top\hat V_g^{-1}(\hat\lambda_g-\bar\lambda)$ against $\chi^2_{(G-1)d_k}$
($d_k$ = entries estimable in every period). Edges are corrected by BH; the global test is Simes (smallest $q$).

</div>

## How the package computes it

<div class="how-box"><div class="box-title">In the package</div>

* `split`: a date (with a date index), a row or a fraction; `groups`: any label per row.
* $\hat V_g$ from a circular block bootstrap *inside* each period; edges and $S$ from the graph of all rows.

</div>

## Why it is a good method

<div class="why-box"><div class="box-title">Why it works</div>

Comparing the parameter that carries the dependence separates a change of dependence from a change of marginals,
which tests on estimated graphs confuse. S8b: the global test rejected 8% when nothing changed and 7% when only the
marginals changed, and detected the change of a single interaction in 100% of the replicates (the graph-based W
test: 20%).

</div>

<div class="caveat-box"><div class="box-title">When it fails</div>

Simes controls the level under independence or positive dependence; edges sharing nodes may not satisfy it, so
the global test is approximate. The argument needs $S$ to contain the blanket and a pairwise field.

</div>

## Output

```{literalinclude} ../../_static/generated/markets_change.txt
:language: none
```

## Figure

```{figure} ../../_static/generated/markets_change.png
:class: framed
:width: 100%

Dated markets example: (a) interactions by period, (b) evidence per edge, (c) before vs after, (d) marginal shifts absorbed by the nuisance terms.
```

## See also

* API: {py:obj}`tangara.test_dependence_change`
* Methods manual (PDF, Portuguese): every formula with its proof sketch and references.
* [Theory](../theory.md) and the [user guide](../guide/index.md).

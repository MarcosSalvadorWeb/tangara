# Edge permutation tests

Is each edge significant?

<div class="signature">result.test_edges(n_perm=999, method='block_conditional', split=False)</div>

## What it computes

<div class="definition-box"><div class="box-title">Definition</div>

For the edge $u-v$ and $S=N(v)\setminus\{u\}$, $T=\hat I(X^u;X^v\mid X^S)$. Under $H_0:X^u\perp X^v\mid X^S$, $X^u$
is permuted within the strata of $X^S$ and $p=(1+\#\{T^*\ge T\})/(B+1)$. The two directions are combined by
Bonferroni, and the edges by Holm and Benjamini–Hochberg.

</div>

## How the package computes it

<div class="how-box"><div class="box-title">In the package</div>

* `"block_conditional"` (default) permutes blocks of consecutive members of the same stratum (block length
  from `tg.block_lengths`); `"shift_conditional"` uses circular shifts; `"conditional"` and `"crt"` are for
  independent rows.
* `split=True` estimates the graph on the first half and tests it on the second (honest p-values).
* All permutations of a batch are counted in one contingency table.

</div>

## Why it is a good method

<div class="why-box"><div class="box-title">Why it works</div>

For independent rows the within-strata permutation is **exact**: it keeps the joint laws of $(X^u,X^S)$ and
$(X^v,X^S)$ and breaks only the conditional dependence; the $+1$ makes the p-value valid (Phipson & Smyth,
2010). For time series the block version is an approximation calibrated by simulation.

</div>

<div class="caveat-box"><div class="box-title">When it fails</div>

Edges selected and tested on the same data give optimistic p-values; use `split=True`.

</div>

## Output

```{literalinclude} ../../_static/generated/edge_tests_social.txt
:language: none
```

## Figure

```{figure} ../../_static/generated/edge_tests_social.png
:class: framed
:width: 100%

(a) effect sizes and significance, (b) p-values against uniform, (c) effect size vs p-value, (d) agreement of the two directions.
```

## See also

* API: {py:obj}`tangara.GraphResult.test_edges`
* Methods manual (PDF, Portuguese): every formula with its proof sketch and references.
* [Theory](../theory.md) and the [user guide](../guide/index.md).

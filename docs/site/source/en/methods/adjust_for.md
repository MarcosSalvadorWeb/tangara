# Covariate adjustment

Removes the dependence created by common causes (a trend, the day of the week, a market factor, the phase of a match) without making them nodes of the graph.

<div class="signature">tg.fit_graph(X, adjust_for=['trend', 'weekday', market_series], adjust_states=3)</div>

## What it computes

<div class="definition-box"><div class="box-title">Definition</div>

With $\zeta_t$ the code of the observed combination of the discretised covariates ($K_\zeta$ strata), every node
conditions on them:

$$\hat G_Z=\arg\max_G\Big\{\sum_v\sum_t\log\hat p\big(X^v_t\mid X^{N(v)}_t,\zeta_t\big)-c\log n\,K_\zeta\sum_v|A_{N(v)}|\Big\}.$$

An edge then means dependence **beyond** the covariates.

</div>

## How the package computes it

<div class="how-box"><div class="box-title">In the package</div>

* Accepts column names of `X` (removed from the nodes), calendar shortcuts (`"trend"` = $K$ consecutive periods,
  `"weekday"`, `"weekend"`, `"month"`, `"quarter"`, `"hour"`, `"year"` from a date index) and Series/DataFrames.
* Standardised coding: numeric covariates with many values become `adjust_states=3` quantile bins.
* The covariates travel through every resample (bootstrap, windows, split tests) as a hidden column, and every
  follow-up test (`test_edges`, `test_interaction`, `test_dependence_change`) adds them to its conditioning set.

</div>

## Why it is a good method

<div class="why-box"><div class="box-title">Why it works</div>

It is the global criterion applied to the conditional process; multiplying the penalty by $K_\zeta$ keeps it equal
to the number of free conditionals. In the S12 study (a hidden persistent regime shifting all nodes of a
6-cycle) the unadjusted graph had 1.1 false edges on average and the interaction test of a non-edge rejected
29%; with `adjust_for` there were no false edges and the rejection fell to 6%.

</div>

<div class="caveat-box"><div class="box-title">When it fails</div>

Adjust only for **external common causes**. Adjusting for a consequence of the variables (a mediator or a common
effect) creates dependence instead of removing it. Each covariate stratum splits the data: many covariates with
few rows cost power. Available for `method="global"`.

</div>

## Output

```{literalinclude} ../../_static/generated/adjust_market.txt
:language: none
```

## Figure

```{figure} ../../_static/generated/adjust_compare.png
:class: framed
:width: 100%

A market factor drives A, B and C: without adjustment they look connected; with `adjust_for='market'` only the direct edge D – E remains.
```

## See also

* API: {py:obj}`tangara.fit_graph`
* Methods manual (PDF, Portuguese): every formula with its proof sketch and references.
* [Theory](../theory.md) and the [user guide](../guide/index.md).

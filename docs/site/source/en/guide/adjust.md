# Covariate adjustment

A covariate that moves several variables at once — a trend, the day of the week, a market factor, the phase of
a football match — creates dependence between them that is not a direct interaction. Making it a node mixes it
with the variables of interest; ignoring it produces spurious edges. `adjust_for=` puts it in **every node's
conditional distribution** instead:

$$P(X^v=a \mid X^{N(v)}, Z) ,$$

so an edge means dependence *beyond* the covariates.

## One call

```python
res = tg.fit_graph(X, adjust_for="market")                   # a column of X (removed from the nodes)
res = tg.fit_graph(X, adjust_for=["weekday", "trend"])        # calendar shortcuts (date index for weekday)
res = tg.fit_graph(X, adjust_for=market_index)                # any Series/DataFrame with one row per row of X
```

A market factor drives A, B and C; D and E are linked directly. Without adjustment:

```{literalinclude} ../../_static/generated/adjust_none.txt
:language: none
:lines: 1-22
```

With `adjust_for="market"`:

```{literalinclude} ../../_static/generated/adjust_market.txt
:language: none
:lines: 1-22
```

```{figure} ../../_static/generated/adjust_compare.png
:class: framed
```

## What is adjusted, and how

* **Coding is standardised**: numeric covariates with many values become `adjust_states=3` quantile bins,
  text becomes categories; the combinations observed form the strata $\zeta$.
* **The penalty** is multiplied by the number of strata, so it still counts the free conditional probabilities.
* **Every follow-up** conditions on the covariates too: `test_edges`, `test_interaction`,
  `test_dependence_change`, `bootstrap`, `convergence_curve`, `samples` (the covariates travel with the rows
  through every resample).

## Calibration

In the S12 study of the efficacy report a hidden persistent regime shifts all six nodes of a cycle. Without
adjustment the graph had 1.1 false edges on average (up to 1.8 with $n=3000$) and the interaction test of a pair
that is not linked rejected 29% of the time; with `adjust_for` there were no false edges, the exact graph was
recovered in 92.5–100% of the replicates and the rejection fell to 6%.

## Good practice

* Adjust only for **external common causes**. A variable that is a consequence of the others (a mediator, a
  common effect) creates dependence when conditioned on.
* Each stratum splits the data: two or three covariates with three states each are usually enough.
* `adjust_for="trend"` is a quick robustness check for slow drifts shared by many variables.

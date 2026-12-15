# Penalty selection by cross-validation

Chooses the penalty constant $c$ by out-of-sample pseudo-likelihood.

<div class="signature">tg.fit_graph(X, tune=True, grid=None, cv='temporal', rule_select='best')</div>

## What it computes

<div class="definition-box"><div class="box-title">Definition</div>

For every $c$ in a logarithmic grid and every fold $(\mathcal T,\mathcal V)$:

$$\ell(c)=\frac1{|\mathcal V|}\sum_{t\in\mathcal V}\sum_v\log\tilde p_{\mathcal T}\big(X^v_t\mid X^{\hat N_c(v)}_t\big),$$

the graph $\hat G_c$ and the Laplace-smoothed conditionals $\tilde p$ being estimated on the training part.

</div>

## How the package computes it

<div class="how-box"><div class="box-title">In the package</div>

* Folds: expanding-window temporal folds with a gap of 10 rows between training and validation (time series)
  or random folds (independent rows).
* Rules: `"best"` (largest mean, default), `"one_se"` (sparsest graph within one standard error),
  `"elbow"`. A warning is printed when the chosen value is at the edge of the grid.
* Folds run in parallel (`n_jobs`); the neighbourhood paths are shared between values of $c$.

</div>

## Why it is a good method

<div class="why-box"><div class="box-title">Why it works</div>

In finite samples the $c$ that recovers the graph depends on the serial dependence (about 0.5–1 for the
social example, 2 for the slowly mixing EEG-like example). Prediction of held-out rows does not need the true
graph, and the temporal folds respect the time order.

</div>

<div class="caveat-box"><div class="box-title">When it fails</div>

With $\hat c$ chosen from the data the consistency theorem no longer applies directly; no result covers the
graph with $\hat c$. Validate the graph (bootstrap, edge tests) instead of trusting the tuning alone.

</div>

## Figure

```{figure} ../../_static/generated/graph_social_tuning.png
:class: framed
:width: 100%

Cross-validation curve: held-out pseudo-log-likelihood per row against $c$ (log scale), with the number of edges.
```

## See also

* API: {py:obj}`tangara.tune_graph`
* Methods manual (PDF, Portuguese): every formula with its proof sketch and references.
* [Theory](../theory.md) and the [user guide](../guide/index.md).

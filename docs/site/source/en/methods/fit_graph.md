# Graph estimation

Estimates the Markov graph of a multivariate discrete series: an edge $u - v$ means that $u$ and $v$ are dependent given all the other variables.

<div class="signature">tg.fit_graph(X, method='global', c=None, tune=False, max_degree=4, adjust_for=None, random_state=0)</div>

## What it computes

<div class="definition-box"><div class="box-title">Definition</div>

The **global penalised pseudo-likelihood estimator** (Leonardi & Severino, 2023):

$$\hat G=\arg\max_G\Big\{\sum_{v}\sum_{t}\log\hat p\big(X^v_t\mid X^{N_G(v)}_t\big)-c\log n\sum_v|A_{N_G(v)}|\Big\},$$

with $\hat p(a\mid w)=N_n(a,w)/N_n(w)$ the empirical conditional probability and $|A_W|=\prod_{u\in W}K_u$ the
number of configurations of the neighbours. The penalty counts the free conditional probabilities.

</div>

## How the package computes it

<div class="how-box"><div class="box-title">In the package</div>

* Search: start from the node-wise OR graph, then toggle the edge with the largest gain until no toggle
  improves the criterion (a local maximum). `search="annealing"` adds simulated annealing; `"exhaustive"`
  checks every graph for $p\le6$.
* Only the two endpoint terms change at each toggle; node log-likelihoods are cached (they do not depend on
  $c$), so tuning many values of $c$ costs about one fit.
* Edge measures: **LL drop** (pseudo-log-likelihood lost when the edge is removed), **CMI** (conditional mutual
  information in nats, comparable across data sets) and **assoc.** (conditional rank correlation, sign of the
  association for ordered states).
* Defaults: $c=0.5$, `max_degree=4`; the report warns when $c$ was not tuned.

</div>

## Why it is a good method

<div class="why-box"><div class="box-title">Why it works</div>

The likelihood term grows like $n$ times the information lost by omitting a true neighbour, the penalty only
like $\log n$; a false neighbour gains at most a $\log\log n$ fluctuation under $\psi$-mixing. Hence
(Theorem 4 of Leonardi & Severino) $\hat G = G$ for all large $n$, almost surely, **for any $c>0$ and without
independence between rows** — which is why it is the default for time series. In the simulations the exact
graph is recovered with probability increasing in $n$ in all examples.

</div>

<div class="caveat-box"><div class="box-title">When it fails</div>

The theorem covers the *global* maximiser with a common alphabet, free degree and fixed $c$. The package
searches locally, caps the degree and may choose $c$ from the data; the guarantee applies when the search
reaches the global maximum, the true degree is at most `max_degree` and $c$ is fixed.

</div>

## Output

```{literalinclude} ../../_static/generated/graph_social.txt
:language: none
```

## Figure

```{figure} ../../_static/generated/graph_social_diag.png
:class: framed
:width: 100%

`result.plot()`: (a) graph with true edges, (b) adjacency coloured by CMI, (c) edge effect sizes, (d) cross-validation curve of the penalty.
```

## See also

* API: {py:obj}`tangara.fit_graph`
* Methods manual (PDF, Portuguese): every formula with its proof sketch and references.
* [Theory](../theory.md) and the [user guide](../guide/index.md).

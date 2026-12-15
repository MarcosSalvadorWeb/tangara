# Graph change over time

**Question:** is the dependence structure the same along the whole series, or did it change (a crisis,
a new policy, a different experimental condition)?

## Idea

Instead of one graph per period we build a **sample of graphs** per period — one graph per
non-overlapping window — and compare the samples (Cerqueira, Fraiman, Vargas & Leonardi, 2017).
For a sample of $m$ graphs the **mean graph** is

$$\bar g_{ij} = \frac{1}{m}\sum_{k=1}^{m} g^{k}_{ij}
\qquad (\text{share of windows whose graph contains the edge } ij).$$

Three statistics compare two samples $A$ and $B$:

| statistic | formula | powerful when |
|---|---|---|
| $W$ (Cerqueira et al.) | $\sum_{i<j} \lvert \bar g^A_{ij}-\bar g^B_{ij}\rvert$ | many edges change a little |
| $M$ (max-type) | $\max_{i<j} \lvert \bar g^A_{ij}-\bar g^B_{ij}\rvert$ | few edges change a lot |
| $D_J$ (Jaccard) | mean $J$ within periods $-$ mean $J$ between periods | graphs of a period resemble each other |

All p-values are permutation p-values: pool the $m_A+m_B$ graphs, re-split them at random with the
original sizes, recompute, and report $(1+\#\{T^*\ge T\})/(1+B)$.

## Test a given date

```python
result = tg.fit_graph(X, c=0.5)                      # fix c once, on all the data
test = result.test_change(split=6000, window=500)     # windows before vs after row 6000
print(test); test.plot()
```

```{literalinclude} ../../_static/generated/change_test.txt
:language: none
```

![test](../../_static/generated/change_test.png)

## Find the date

```python
scan = result.scan_change(window=500, n_perm=499)
print(scan); scan.plot()
```

For each split $k$ of the $m$ windows,
$T(k)=\sqrt{k(m-k)/m}\;\sum_{i<j}\lvert \bar g^{1:k}_{ij}-\bar g^{k+1:m}_{ij}\rvert$; the change point is
$\arg\max_k T(k)$ and its p-value uses the permutation distribution of $\max_k T(k)$, which accounts
for having scanned all $k$.

![scan](../../_static/generated/change_scan.png)

## Dependent windows and changed marginals

The permutation p-values assume that window graphs are exchangeable. Two checks are printed with every test:

* **window dependence**: mean Jaccard between neighbouring windows versus distant windows, *within* each
  period (so that a real change does not look like dependence), with a permutation p-value
  (`tg.window_dependence`);
* **marginal shift**: the largest total-variation distance between the state distributions of the periods.
  The test compares *estimated* graphs, and a change in the marginals changes what the estimator can detect;
  above 0.1 the report warns that a rejection may reflect the marginals rather than the dependence.

`permutation="auto"` (default) uses the ordinary null, or a **block null** that shuffles blocks of
`block_windows` consecutive windows when dependence is detected; both p-values are always printed. The block
null is safer when windows may be dependent (regimes, volatility) but has less power, and with few windows it
is coarse; `permutation="cyclic"` (rotations) is available but needs about 40 windows or more. The efficacy
report quantifies these trade-offs (studies S1, S2, S3 and S6).

## Lower-level functions

```python
smp = tg.graph_samples(X, window=250, gap=5, method="global", c=0.5, labels=dates)
smp.plot()                                   # Jaccard matrix, edges per window
tg.test_graph_change(smp_a, smp_b, smp_c)   # k-sample version
```

## Good practice

* **Keep the penalty fixed** across windows (tune once on all the data); otherwise the windows differ
  by construction.
* Windows must be **long compared with the mixing time** (see `analyze_temporal`); a `gap` between
  windows reduces the dependence between consecutive window graphs, which the permutation test
  assumes to be exchangeable.
* For independent data (e.g. two groups of species) use `graph_samples(..., shuffle=True)`: disjoint
  random chunks instead of time windows.

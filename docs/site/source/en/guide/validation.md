# Graph validation

Three complementary checks. All are methods of the result of `fit_graph`.

## 1. Bootstrap concordance (Jaccard)

```python
boot = result.bootstrap(n_boot=200, random_state=0)      # scheme="subsample" by default
print(boot); boot.plot()
```

The graph is re-estimated on resampled data and compared with the full-data graph by the Jaccard
index $J = |E_1\cap E_2|/|E_1\cup E_2|$.

| scheme | use for |
|---|---|
| `"subsample"` (default) | time series and independent rows: half of the blocks of consecutive rows, without replacement (block length from Politis–White; 1 for independent rows) |
| `"stationary"`, `"mbb"`, `"cbb"` | block bootstraps *with* replacement |
| `"iid"` | independent rows, with replacement |
| `"cluster"` + `groups=` | independent groups of dependent rows (e.g. families of species) |

**Why subsampling by default.** Resampling *with* replacement duplicates blocks of rows. The penalised
estimator then sees configurations more often than they really occur and adds spurious edges, so those
schemes are pessimistic: on the social example (true graph recovered exactly on fresh data in most runs)
the stationary bootstrap reports a mean Jaccard of about 0.78 with four extra edges per replicate, while
subsampling reports about 0.98. The report separates the two causes of a low Jaccard: reference edges that
are missed and extra edges.

**Reading:** mean Jaccard close to 1 and edges with support $\ge 0.6$ (the *stable graph*)
equal to the estimate mean the answer does not depend on the particular sample.

![bootstrap](../../_static/generated/bootstrap_social.png)

## 2. Permutation test for each edge

```python
tests = result.test_edges(n_perm=999, method="block_conditional")
print(tests); tests.plot()
```

$H_0$: $X^u$ and $X^v$ are independent given the other neighbours of $v$. The statistic is the
conditional mutual information; $X^u$ is permuted **within** strata of the neighbours, in blocks
(time series) so that the null keeps the serial dependence. Each edge is tested in both directions
(Bonferroni), then Holm (family-wise) and Benjamini–Hochberg (FDR) adjustments are reported.

```{literalinclude} ../../_static/generated/edge_tests_social.txt
:language: none
```

| method | when |
|---|---|
| `block_conditional` (default) | time series |
| `shift_conditional` | time series with very slow mixing (circular shifts) |
| `conditional` | independent rows |
| `crt` | conditional randomisation (independent rows, small samples) |

With `n_perm` permutations the smallest possible directional p-value is $1/(n_{perm}+1)$, so the
two-direction (Bonferroni) p-value cannot go below $2/(n_{perm}+1)$, and Holm over $K$ edges not below
$2K/(n_{perm}+1)$; the report warns when this floor exceeds $\alpha$. The block length used here is twice the
Politis–White length reported by `analyze_temporal` (a conservative choice).

**Selected and tested on the same data?** Testing only the edges that the estimator selected, on the data
used to select them, is optimistic. `test_edges(split=True)` (time series, contiguous halves) or
`split="random"` (independent rows) estimates the graph on one half and tests its edges on the other.

## 3. Convergence with the sample size

```python
conv = result.convergence_curve(n_rep=20)
print(conv); conv.plot()
```

![convergence](../../_static/generated/convergence_social.png)

The Jaccard between graphs from sub-samples of size $m$ and the full graph should approach 1 as
$m$ grows. A curve still rising at the largest $m$ says more data would still change the graph.

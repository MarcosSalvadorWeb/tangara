---
title: "tangara — User guide"
subtitle: "Estimating Markov graphs from multivariate discrete time series (v0.3)"
lang: en
---

# 1. What the package does

You observe $d$ discrete variables over time — opinions of people in a group, daily moves of stocks, binarised EEG
electrodes — as a table with one row per time point and one column per variable. `tangara` estimates the
**graph of conditional dependencies** between the variables: an edge $u - v$ means that $X_u$ and $X_v$ remain
dependent even after conditioning on every other variable. Missing edges are conditional independences.

The statistical model is a *Markov random field on a graph* (Lauritzen, 1996). The data are allowed to be **serially
dependent**: the theory of Leonardi & Severino (2023) guarantees that the penalised pseudo-likelihood estimator
recovers the true graph with probability one as $n \to \infty$ whenever the process is $\psi$-mixing with
$\psi(\ell) = O(\ell^{-(1+\varepsilon)})$.

# 2. Installation

```bash
pip install "tangara[all] @ git+https://github.com/MarcosSalvadorWeb/tangara.git"
```

`[all]` adds statsmodels (temporal tests), matplotlib and networkx (figures).

# 3. Five-minute tour

```python
import tangara as tg

data = tg.load_example("social")        # 12 friends, binary opinions over 3000 days
# DataFrame: rows = time, columns = variables (integer states)
X = data.X

# (1) temporal dependence: Ljung–Box, runs, Markov order, block length, mixing

temporal = tg.analyze_temporal(X)
print(temporal.summary())
temporal.plot()

# (2) estimate the graph, choosing the penalty by temporal cross-validation
result = tg.fit_graph(X, tune=True)
print(result.summary())                   # parameters, edges and their strength
result.adjacency                          # the adjacency matrix (DataFrame of 0/1)
result.plot()                             # graph + adjacency heat-map
result.plot_tuning()                      # CV curve: how the penalty was chosen

# (3) is the graph stable?  bootstrap with Jaccard concordance, respecting time
boot = result.bootstrap(n_boot=200, scheme="stationary")
print(boot.summary())
boot.plot()

# (4) are the edges significant?  block permutation tests with FDR control
tests = result.permutation_test(n_perm=999)
tests[["u", "v", "p_value", "q_bh", "significant"]]
```

Your own data only need to be a `pandas.DataFrame` of integer-coded states (0, 1, 2, ...). Continuous series can be
discretised with `tg.binarize` or `tg.discretize` (use `fit_on=slice(0, n_train)` to avoid look-ahead).

# 4. Concepts in one page

| Term | Meaning |
|---|---|
| neighbourhood $\mathrm{ne}(v)$ | smallest set $W$ with $P(x_v \mid x_{\text{rest}}) = P(x_v \mid x_W)$ |
| graph $G^\ast$ | edge $u - v$ iff $u \in \mathrm{ne}(v)$ (symmetric) |
| pseudo-likelihood | $\log \hat L(G) = \sum_v \sum_t \log \hat P(x^{(t)}_v \mid x^{(t)}_{G(v)})$ |
| penalty constant $c$ | $\hat G = \arg\max_G \{\log \hat L(G) - c \log n \sum_v \lvert A\rvert^{\lvert G(v)\rvert}\}$; larger $c$ = sparser graph |
| $\psi$-mixing | dependence between the past and the future decays with the time gap $\ell$ |
| Jaccard index | $J(E_1, E_2) = \lvert E_1 \cap E_2\rvert / \lvert E_1 \cup E_2\rvert$, 1 = identical edge sets |

# 5. Choosing a method

`fit_graph(X, method=...)`

| `method` | What it does | Parameter | When to use |
|---|---|---|---|
| `"global"` (default) | maximises the global penalised pseudo-likelihood over undirected graphs (Leonardi & Severino, 2023) | `c` | default; consistent under mixing |
| `"neighborhood"` | one penalised neighbourhood per node, combined by `rule="or"`/`"and"` (Leonardi, Carvalho & Frondana, 2023) | `c` | fast, classical |
| `"greedy"` | greedy conditional-influence search with a $\chi^2$ threshold corrected for serial dependence (Bresler, 2015; Carvalho, 2023) | `level` | many variables |

The penalty `c` matters most when mixing is slow (strong persistence): small `c` then produces spurious edges even
for large $n$. **Use `tune=True`** — it chooses `c` by maximising the held-out pseudo-likelihood under a temporal
cross-validation, which compensated slow mixing in all our examples.

# 6. Choosing a validation / resampling scheme

| Situation | Cross-validation (`cv=`) | Bootstrap (`scheme=`) | Permutation (`method=`) |
|---|---|---|---|
| independent rows | `"kfold"` | `"iid"` | `"conditional"` |
| weak serial dependence | `"temporal"` or `"hv_block"` | `"stationary"` | `"block_conditional"` |
| strong persistence (EEG-like) | `"temporal"` with a `gap` | `"stationary"` (block length by Politis–White) | `"block_conditional"` or `"shift_conditional"` |

Ignoring time is **optimistic**: in the social-network example (with `c = 0.5`) the i.i.d. bootstrap reported a mean
Jaccard of 0.95 and the block bootstrap 0.78; on the EEG example the naive permutation test flagged 97% of the
non-edges as significant and the block permutation 3%.

# 7. Reading the outputs

* `result.summary()` — method, parameter, $n$, $p$, number of edges and the edge list ordered by **strength**
  (how much the pseudo-log-likelihood drops if the edge is removed).
* `result.adjacency` — symmetric 0/1 matrix; `result.degrees()` — number of neighbours per variable.
* `result.conditional_table("Gil")` — the estimated $P(x_{\text{Gil}} \mid \text{neighbours})$.
* `boot.summary()` — mean Jaccard with the full-data graph and its 95% interval; `prop_identical_to_reference`;
  `boot.edge_frequency` (stability selection); `boot.stable_graph(0.6)`.
* `result.convergence()` — Jaccard on growing sub-samples; it should approach 1.
* `tests` — per edge: statistic (conditional mutual information), one-sided permutation p-values in each direction,
  `p_value` (Bonferroni over the two directions), `p_holm` (FWER), `q_bh` (FDR) and `significant`.
* `temporal.summary()` — dependence tests and the $\psi$-mixing diagnostic: `consistent` means the empirical
  $\psi(\ell)$ decays like $\rho^\ell$ or $\ell^{-\beta}$ with $\beta > 1$.

# 8. Pitfalls

* **Too few permutations.** With $B$ permutations the smallest p-value is $1/(B+1)$; after multiplicity correction
  over $m$ tests you need $B \gtrsim 2m/\alpha$. The function warns you.
* **Alphabet size.** Each extra neighbour multiplies the number of configurations by $\lvert A\rvert$; keep
  `max_degree` small (default 4) and discretise coarsely.
* **Mixing can only be checked, not proved.** The diagnostics reject obviously slow mixing; they cannot certify it.
* **Bootstrap and small penalties.** Bootstrap replicates contain repeated rows; with a small `c` they admit extra
  edges, so the concordance drops (stocks example: mean Jaccard 0.69 with the CV-chosen `c = 0.28`, 1.0 with
  `c = 0.5`). Compare schemes at the same `c`, or tune with `rule_select="one_se"`.
* **Non-stationarity.** Look at `temporal.tests` (ADF/KPSS via `tg.diagnostics.stationarity_tests`) before
  interpreting a single graph for the whole period.

# 9. Built-in examples

| `load_example(...)` | Variables | Alphabet | Dynamics |
|---|---|---|---|
| `"social"` | 12 friends in two groups joined by a bridge | 2 (supports / not) | 25% of people reconsider per day — moderate persistence |
| `"stocks"` | 9 stocks in 3 sectors + 2 cross-sector links | 3 (down / flat / up) | all re-drawn daily — weak persistence |
| `"eeg"` | 10 electrodes of the 10-20 montage, scalp neighbours | 2 (low / high power) | 10% updated per step — strong persistence |

All are generated by the Glauber dynamics of a Potts model (`tg.simulate_glauber`), whose stationary law is a Markov
random field on the known graph `data.adjacency` and which is $\psi$-mixing at an exponential rate.

# 10. API cheat-sheet

```python
tg.fit_graph(X, method="global", c=None, tune=False, cv="temporal",
              scoring="log_likelihood", rule_select="best",
              max_degree=4, rule="or")                    # -> GraphResult
# -> TemporalAnalysis
tg.analyze_temporal(X)
tg.GlobalMRFGraphEstimator(c=0.5, search="greedy" | "annealing" | "exhaustive")
tg.MRFGraphEstimator(tg.MRFNeighborhoodSelector(c0=0.5, k_max=4), rule="or")
tg.graph_bootstrap(estimator, X, n_boot, scheme)
tg.graph_convergence(estimator, X)
tg.edge_permutation_test(X, adjacency, n_perm, method)
tg.diagnostics.{acf_test, ljung_box, runs_test, markov_order_test,
                 optimal_block_length, psi_coefficients, fit_mixing_rate,
                 markov_mixing}
# lower-level building blocks
tg.MRFNeighborhoodSelector / MRFSearchCV / SGDConditionalModel
```

The full mathematical documentation (formulas, proofs reviewed, simulations) is the report
`docs/report/tangara_v0.3.0_relatorio.pdf`.

# Building blocks

`fit_graph` wires these pieces for you; use them directly for finer control.

| v0.4 name | old name (alias kept) | role |
|---|---|---|
| `NeighborhoodSelector` | `MRFNeighborhoodSelector` | neighbourhood of one target by penalised conditional likelihood (scikit-learn estimator) |
| `NodewiseGraphEstimator` | `MRFGraphEstimator` | one neighbourhood per variable + AND/OR rule |
| `GlobalGraphEstimator` | `GlobalMRFGraphEstimator` | global penalised pseudo-likelihood |
| `GreedyInfluenceSelector` | `KLGreedySelector` | greedy conditional-influence selection |
| `ConditionalProbabilityModel` | `EmpiricalConditionalModel` | $P(y\mid x_W)$ for a fixed neighbourhood |
| `GradientConditionalModel` | `SGDConditionalModel` | multinomial logistic model fitted by SGD/Adam, group lasso |
| `NeighborhoodSearchCV` | `MRFSearchCV` | grid/random search of `c0`, `k_max` |
| `bootstrap_graph` | `graph_bootstrap` | bootstrap concordance |
| `test_edges` | `edge_permutation_test` (returns the raw table) | edge permutation tests |
| `method="nodewise"` | `method="neighborhood"` | in `fit_graph` |

## Cross-validation splitters

`TemporalSplit` (expanding window), `HoldoutSplit` (80/20 in time), `KFoldSplit` (optionally with a
random number of folds), `BlockedKFold` ($hv$-block), `MonteCarloSplit`, `RepeatedKFold`,
`StratifiedKFoldSplit`; `make_cv("name", ...)` builds any of them.

## Search spaces

```python
space = tg.SearchSpace(c0=tg.LogUniform(0.01, 4), k_max=tg.Grid([1, 2, 3]))
print(space.describe())
res = tg.tune_hyperparameters(X, y, space, search="random", n_iter=40, scoring="rmse", rule="one_se")
res.plot()
```

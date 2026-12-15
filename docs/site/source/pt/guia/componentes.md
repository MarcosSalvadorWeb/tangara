# Componentes

`fit_graph` monta estas peças para você; use-as diretamente para um controle mais fino.

| nome v0.4 | nome antigo (alias mantido) | papel |
|---|---|---|
| `NeighborhoodSelector` | `MRFNeighborhoodSelector` | vizinhança de um alvo por verossimilhança condicional penalizada (estimador scikit-learn) |
| `NodewiseGraphEstimator` | `MRFGraphEstimator` | uma vizinhança por variável + regra E/OU |
| `GlobalGraphEstimator` | `GlobalMRFGraphEstimator` | pseudo-verossimilhança global penalizada |
| `GreedyInfluenceSelector` | `KLGreedySelector` | seleção gulosa por influência condicional |
| `ConditionalProbabilityModel` | `EmpiricalConditionalModel` | $P(y\mid x_W)$ para uma vizinhança fixa |
| `GradientConditionalModel` | `SGDConditionalModel` | logística multinomial ajustada por SGD/Adam, group lasso |
| `NeighborhoodSearchCV` | `MRFSearchCV` | busca em grade/aleatória de `c0`, `k_max` |
| `bootstrap_graph` | `graph_bootstrap` | concordância por bootstrap |
| `test_edges` | `edge_permutation_test` (devolve a tabela crua) | testes de permutação das arestas |
| `method="nodewise"` | `method="neighborhood"` | em `fit_graph` |

## Divisores de validação cruzada

`TemporalSplit` (janela expansiva), `HoldoutSplit` (80/20 no tempo), `KFoldSplit` (com número de dobras
opcionalmente aleatório), `BlockedKFold` (bloco $hv$), `MonteCarloSplit`, `RepeatedKFold`,
`StratifiedKFoldSplit`; `make_cv("nome", ...)` constrói qualquer um deles.

## Espaços de busca

```python
espaco = tg.SearchSpace(c0=tg.LogUniform(0.01, 4), k_max=tg.Grid([1, 2, 3]))
print(espaco.describe())
res = tg.tune_hyperparameters(X, y, espaco, search="random", n_iter=40, scoring="rmse", rule="one_se")
res.plot()
```

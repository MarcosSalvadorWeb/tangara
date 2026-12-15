# Extra: can I use tangara for missing data?

Partly, yes — as a simple extra. Once the graph is known, the distribution of a variable given all the others
depends only on its neighbours, so a missing value can be filled from $\hat p(x_v \mid x_{N(v)})$.

```python
X_filled = tg.impute_missing(X)                    # graph estimated on the complete rows
X_filled = tg.impute_missing(X, method="sample")   # a random draw instead of the most probable state
X_filled.attrs["imputed"]                          # how many values were filled per column
```

In the social example with 5% of the values deleted at random:

```{literalinclude} ../../_static/generated/impute_example.txt
:language: none
```

**How it works.** The graph is estimated on the complete rows; every missing value starts at the most frequent
state of its variable and, over a few sweeps, gets the most probable (or a sampled) state given its neighbours.

**When is it reasonable?** When few values are missing (say under 10% per variable) and they are missing at random
given the other variables. The filled values are *predictions*: re-estimating the graph on the filled table makes
the dependence look stronger than it is, so use them for tables or to complete a series, not to refit the graph. If
the fact that a value is missing is itself informative, code "missing" as a state (`tg.prepare(data,
missing="state")`) instead.

# Coding and discretisation

The estimators work on a table of **integer codes**: one row per observation (time point or unit), one
column per variable, a small number of states per column. This chapter goes from raw data to that table.

## Check the table first

```python
tg.check_data(raw)        # kind of every column, missing values, rare states, verdict
tg.input_format()         # the expected layout, with an example
```

```{literalinclude} ../../_static/generated/check_data.txt
:language: none
```

Errors from `fit_graph` say which column has which problem and give the command that fixes it:

```{literalinclude} ../../_static/generated/error_continuous.txt
:language: none
```

## State labels

The meaning of every code — the category, the original value or the quantile bin — is kept in
`result.state_labels` and shown in every table and figure (for example `P(GOLD=up)` in
`result.conditional_table("GOLD")`, or `BOND_US = flat / GOLD = up` in the interaction table). Pass text or an
ordered `pd.Categorical` and the labels follow automatically.

## One call

```python
X, coding = tg.prepare(raw, n_states=3, missing="drop")
tg.print_coding(coding)        # what each code means, missing values, rare states
result = tg.fit_graph(X)
```

`prepare` turns numeric columns into `n_states` quantile bins, text/categorical/boolean columns into
category codes, and handles missing values (`"drop"` rows, code them as an extra `"state"`, or `"raise"`).
`fit_graph` itself accepts text columns (it encodes them) and relabels integer codes to `0..K-1`, but
refuses continuous columns and missing values with an explicit message.

## Decisions to make

| decision | recommendation | why |
|---|---|---|
| number of states | 2–3 for $p \ge 10$ or $n < 2000$; up to 4–5 with large $n$ | the number of neighbour configurations grows as $\prod_u \lvert A_u\rvert$: with 3 states and 4 neighbours there are 81 configurations per state of the target |
| cut points | quantiles (balanced states) unless a substantive threshold exists | balanced states maximise information per observation |
| time series | compute cut points on the training part (`discretize(..., fit_on=slice(0, n_train))`) when you predict | avoids look-ahead |
| trends and volatility | remove trends; divide returns by a rolling standard deviation before cutting | otherwise states describe regimes, and a change test detects regime shifts instead of dependence changes |
| common factors | remove known common causes (a market factor, body size, a region effect) when they are not the question | a common cause creates edges between all its effects |
| derived variables | do not include a variable that is a function of others (ratios, sums) | the "edge" would be arithmetic |
| missing values | drop rows if few; code as a state if missingness may be informative | never let them become a regular state silently |
| how much data | as a rule of thumb, at least 20 observations per neighbour configuration of the largest neighbourhood you expect | below that the estimator stays sparse and misses edges |

## Check the sensitivity

```python
graphs = {k: tg.fit_graph(tg.prepare(raw, n_states=k)[0], c=0.5) for k in (2, 3, 4)}
tg.jaccard(graphs[2].adjacency.to_numpy(), graphs[3].adjacency.to_numpy())
```

Edges that appear for every number of states do not depend on the discretisation.

## Choosing $c$, windows and $k$

* **Penalty $c$**: `fit_graph(X, tune=True, grid=...)`; the report warns when the best value is at the
  edge of the grid. Prefer `rule_select="one_se"` when the cross-validation curve is flat.
* **Windows for change tests**: long enough that each window graph is estimated reasonably (see the
  efficacy report: 250–500 observations per window for 8 binary variables), separated by a `gap` of about
  the Politis–White block length, and at least 5 windows per period.
* **$k$ for graphs between units**: `k="auto"` (leave-one-out reconstruction error); use `rule="union"` when
  you need a connected graph (communities).

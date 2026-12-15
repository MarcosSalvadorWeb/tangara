# Graph estimation

**Question:** which variables are directly related, once all the others are taken into account?

An edge $u - v$ means *conditional dependence*: knowing $X^u$ still changes the distribution of
$X^v$ after we already know every other variable. This is stronger than correlation:
two variables correlated only through a third one are **not** linked.

## One call

```python
result = tg.fit_graph(X, method="global", tune=True)
```

| argument | default | meaning |
|---|---|---|
| `method` | `"global"` | `"global"` (Leonardi & Severino, 2023), `"nodewise"` (one neighbourhood per variable + AND/OR rule), `"greedy"` (conditional-influence selection) |
| `c` | 0.5 | penalty constant; larger $c$ = fewer edges |
| `tune` | `False` | choose `c` by cross-validation |
| `cv` | `"temporal"` | `"temporal"` (time series), `"kfold"` (independent rows), or any splitter |
| `rule_select` | `"best"` | `"best"`, `"one_se"` (sparsest within one SE), `"elbow"` |
| `max_degree` | 4 | largest neighbourhood searched |

## Which method?

| method | strengths | limitations |
|---|---|---|
| `global` | consistent under $\psi$-mixing; one penalty for the whole graph; best exact recovery in our studies | slower for many variables (greedy search over edges) |
| `nodewise` | simple, parallel, AND/OR rule | needs a larger $c$ under strong dependence; the OR rule adds false edges |
| `greedy` | fastest | misses weak edges |

See the efficacy report for the numbers behind this table.

## Reading the output

* **strength (LL drop)** — how much the pseudo-log-likelihood falls when the edge is removed. It
  grows with $n$; compare edges within one graph, not across data sets.
* **isolated variables** — conditionally independent of all the others.
* `result.conditional_table("Ana")` — the estimated $P(X^{Ana} = a \mid \text{neighbours})$,
  the substantive answer behind an edge.

## Choosing the penalty

`tune=True` estimates the graph on the training part of each fold for every value of `c` and scores
the held-out pseudo-log-likelihood. `result.plot_tuning()` shows the score (with standard errors)
and the number of edges against `c`. When the curve is flat, prefer `rule_select="one_se"`.

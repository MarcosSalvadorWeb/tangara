# Five-minute tour

The data are a table: **rows are observations** (time points, or independent units) and
**columns are discrete variables** coded as integers `0, 1, 2, ...`. Continuous variables are
discretised first (`tg.discretize`, tertiles with `pandas.qcut`, ...).

We use the built-in social-network example: the binary opinion of 12 people over 3000 time
steps, simulated from a known graph so that we can check the answers.

```python
import tangara as tg

data = tg.load_example("social")
X = data.X                      # DataFrame 3000 x 12, values 0/1
```

## 1. Is there time dependence?

```python
temporal = tg.analyze_temporal(X)
print(temporal)                 # formatted report
temporal.plot()                 # overview of all variables
temporal.plot(variable="Ana")   # six-panel detail of one variable
```

```{literalinclude} ../_static/generated/temporal_social.txt
:language: none
```

![overview](../_static/generated/temporal_social_overview.png)

![detail](../_static/generated/temporal_social_Ana.png)

**How to read it.** All series are strongly autocorrelated (lag-1 ACF about 0.87, Ljung–Box
p < 0.001) and behave like first-order Markov chains. The $\psi$-mixing coefficients decay
geometrically (fitted $\rho \approx 0.9$): no evidence against the mixing condition under which the
global estimator is consistent (this check is marginal, so it supports but does not prove the condition). The Politis–White block length (about 75) is what the block bootstrap and the block
permutation tests will use.

## 2. Estimate the graph

```python
result = tg.fit_graph(X, tune=True, grid=[0.1, 0.25, 0.5, 1, 2, 4])
print(result)
result.plot(true_adjacency=data.adjacency)
result.plot_tuning()
```

```{literalinclude} ../_static/generated/graph_social.txt
:language: none
```

![graph](../_static/generated/graph_social.png)

![tuning](../_static/generated/graph_social_tuning.png)

**How to read it.** The penalty constant $c$ was chosen by temporal cross-validation (held-out
pseudo-log-likelihood, one-standard-error rule available). The 15 estimated edges are exactly the
15 true edges (blue in the figure; a false edge would be dashed orange, a missed one dotted grey).

## 3. Is the graph reliable?

```python
boot = result.bootstrap(n_boot=100, random_state=0)   # block subsampling
print(boot); boot.plot()
tests = result.test_edges(n_perm=999, random_state=0)  # block permutation test per edge
print(tests); tests.plot()
conv = result.convergence_curve(n_rep=10, random_state=0)  # Jaccard vs sample size
print(conv); conv.plot()
```

```{literalinclude} ../_static/generated/bootstrap_social.txt
:language: none
```

![bootstrap](../_static/generated/bootstrap_social.png)

```{literalinclude} ../_static/generated/edge_tests_social.txt
:language: none
```

## 4. Every result prints the same way

| call | what you get |
|---|---|
| `print(result)` | the formatted report (`====` rules, aligned tables, a *Reading* note) |
| `result.report()` | prints the report and returns it as a string |
| `result.report(plot=True)` | prints the report and returns `(text, figure)` |
| `result.report(show=False)` | only returns the text (for files, logs, e-mails) |
| `result.plot()` | only the figure |
| attributes (`result.edges`, `boot.edge_frequency`, `tests.table`, ...) | the numbers as DataFrames |

Next: the {doc}`user guide <guide/index>`.

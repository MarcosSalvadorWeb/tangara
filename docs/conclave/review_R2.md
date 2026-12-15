# mrfselect v0.4: Review R2 (senior software engineer, scientific Python / scikit-learn API)

Reviewed: source as of 16:42 on 2026-12-12. Several files (api.py, change.py, units.py, inference.py, _report.py,
plotting.py) changed while I was reviewing. Every finding below was checked again against that later version.
`python -m pytest -q tests`: 116 passed, 2 warnings (81 s). `ruff check src tests`: 7 errors, 2 of them syntax errors
on the Python versions the package says it supports. Scratch reproducers are in `/tmp/conclave_R2/e*.py`.

## Overall assessment

The package has a clear layered design: estimators with sklearn conventions, result dataclasses, and a single
`Report` builder. The friendly API (`fit_graph`, `GraphResult.*`) is coherent, and the renamed classes clone, pickle
and `get_params` correctly. Two problems block a release: `import mrfselect` raises a SyntaxError on Python 3.9-3.11
even though the package declares `>=3.9`, and the estimate depends on how the states are numbered (1-based or gapped
codes give a different graph). Below those sit a group of silent-wrong-answer bugs in the new v0.4 code paths
(edge tests that ignore adjacency labels, `test_change` with integer labels, Moran's I p-values for undefined
statistics, stability for mixed data). The tests check the happy paths of these features and almost none of the edge
cases.

**Score: 6/10.** Once findings 1-6 are fixed I would give it 8.

## Findings (ranked by severity)

### 1. CRITICAL: `import mrfselect` fails on Python 3.9-3.11 (f-string syntax that needs 3.12)
- `src/mrfselect/plotting.py:828` (`plot_temporal_variable`):
  `f"... {"< 1e-4" if pv[-1] < 1e-4 else f"{pv[-1]:.3f}"})"` reuses the outer double quotes, which needs PEP 701
  (Python 3.12). `__init__.py` imports `plotting` eagerly, so on 3.9-3.11 the whole package fails to import.
- `tests/test_v04.py:63`: `np.concatenate([a, b])[:, *np.triu_indices(6, 1)]` needs Python 3.11.
- Repro: `python3.11 -c "import ast; ast.parse(open('src/mrfselect/plotting.py').read())"` gives `SyntaxError`.
  Ruff reports both lines as `invalid-syntax`.
- Fix: `pstr = "< 1e-4" if pv[-1] < 1e-4 else f"{pv[-1]:.3f}"`, then `f"... (p at m = {L}: {pstr})"`. In the test,
  use `iu = np.triu_indices(6, 1); F = X[:, iu[0], iu[1]]`. Add a CI job for 3.9 (or raise `requires-python` to
  `>=3.10` and run CI on it), and set `target-version = "py39"` in `[tool.ruff]` so these are caught.

### 2. MAJOR: the estimated graph changes when the states are relabelled (1-based or gapped codes)
- `src/mrfselect/_utils.py:48` `infer_n_states` returns `X.max(0) + 1`, so states that are never observed count
  toward the alphabet. This inflates the penalty `lambda_n * prod |A_u|` in `GlobalGraphEstimator._node_term` and the
  parameter counts of the node-wise selectors.
- Repro (social example, n=600): `fit_graph(X)` gives 15 edges, `fit_graph(X + 1)` gives 12 and `fit_graph(3 * X)`
  gives 8. Likert data coded 1..5 is therefore penalised as if it had 6 states. The same data typed as text is
  re-encoded to 0..K-1 by `_check_coded` (api.py:443-461), so strings and integers give different graphs for
  identical information.
- Fix: in `api._check_coded`, re-encode every column to dense codes
  (`pd.Categorical(x, categories=np.sort(x.unique())).codes`) and keep the mapping on `GraphResult` (for example
  `coding_`). In the estimators, store `categories_` per column at fit time and map at predict/score time; unseen
  states become a separate "unseen" bucket or raise a clear error. At minimum, warn when a column's observed states
  are not exactly `0..max`.

### 3. MAJOR: `edge_permutation_test` / `test_edges` silently tests the wrong pairs when the adjacency order differs from X
- `src/mrfselect/inference.py:444-447`: the names come from `adjacency.index`, but `Xc = check_discrete_X(df)` uses the
  column order of `X`. Row i of `A` is treated as column i of `X`.
- Repro: `A2 = A.loc[A.index[::-1], A.index[::-1]]`. Then `edge_permutation_test(X, A2)` labels pairs such as
  "Igor-Helena" but computes them on other columns. The CMI values are not even the same set as with `A`.
- Fix: when `adjacency` is a DataFrame, set `df = df[list(adjacency.index)]` (raise a `KeyError` that lists any
  missing names) and check that `adjacency.index.equals(adjacency.columns)`. Do the same in `api.edge_effects`
  (it already indexes by name, which is correct) and in `heldout_pseudo_loglik`.

### 4. MAJOR: `GraphResult.test_change` treats an integer label as a row position
- `src/mrfselect/api.py:359-363`: `if labels is not None and not isinstance(split, (int, np.integer))`. With
  integer labels (years, day numbers) an integer `split` is read as a position. The "after" sample is then empty and
  the call fails with the unhelpful message "each sample needs at least two graphs", or it silently splits in the
  wrong place when the label value happens to be smaller than n.
- Repro: `r.test_change(2300, n_windows=6, labels=np.arange(2000, 2600), n_perm=19)` gives `ValueError`, although
  label 2300 is row 300.
- Also: on unsorted labels, `np.argmax(lab >= split)` returns 0 when no label is `>= split`, so the call does not
  error even though nothing qualifies.
- Fix: when `labels` is given, always interpret `split` as a label (add `split_is_position: bool = False` for the
  other case). Raise when `(lab >= split).any()` is false. When a sample has fewer than 2 windows, report how many
  windows fell on each side and that windows straddling the split were dropped.

### 5. MAJOR: `morans_i` returns a "significant" p-value when I is undefined
- `src/mrfselect/units.py:294-313`. For an empty graph (`S0 = 0`) or a constant variable (`z @ z = 0`), `I = nan`.
  Every null value is also nan, `null >= obs` is always False, and `p = 1/(n_perm+1)`.
- Repro: `morans_i(df.a, np.zeros((200, 200)), 999)` gives `{'I': nan, 'p_value': 0.001}`.
- The same pattern (comparisons against nan count as "not exceeding") could produce a p-value at the floor wherever a
  statistic can be nan. `homophily_test` already guards `nnz == 0`, and `test_graph_change` guards `p_j`.
- Fix: return `p_value = nan` (and warn) when `S0 == 0` or `z @ z == 0`. More generally, write a helper
  `_perm_p(null, obs)` that returns nan when `obs` is not finite and ignores non-finite null draws, and use it
  everywhere.

### 6. MAJOR: when covariates include categorical columns, the reported metric, k tuning and stability are inconsistent with the graph
- `src/mrfselect/units.py:119` (`_neighbours`): `if metric == "gower" or cat is not None` switches to Gower silently.
  `UnitGraph.metric` still says `"euclidean"`, and the report prints "euclidean on zscore-standardised covariates".
- `fit_unit_graph` (around lines 605-633) chooses k by the reconstruction error of the numeric matrix `M` only,
  while the neighbours themselves come from Gower on numeric plus categorical columns.
- `UnitGraph.stability` (lines 472, 476) rebuilds graphs with Euclidean distance on `Z`, which excludes the
  categorical features, and compares them with a Gower baseline. Repro: features `a,b,c,d,grp` give a
  mean Jaccard of 0.08, against 0.18 for the numeric-only graph. The low support is an artefact of the mismatch.
- `compare_distance` for Gower ignores the `log=` transform used at fit time.
- Fix: when `cat is not None`, set `metric = "gower"` explicitly (or raise if the user asked for a numeric metric),
  record it in `UnitGraph.metric`, and make `stability` resample features through the same `_gower` path, using
  `raw_num` and `C` stored on the object.

### 7. MAJOR: the global estimator is very slow for moderate p, because the start graph enumerates every subset
- `src/mrfselect/graph.py:217` (`GlobalGraphEstimator.fit`, `init="or"`) fits a full node-wise
  `MRFNeighborhoodSelector(k_max=max_degree)` that enumerates every subset up to size 4 of the p-1 candidates.
  That is C(29,4) = 23 751 subsets per node at p = 30.
- Measured: p=10, n=4000 takes 0.46 s. p=30, n=2000 takes 74 s. cProfile at p=30, n=1000 shows 41.2 s of the 42.6 s
  total in this start step: `compute_path` → `_core._batch_tables`, with the einsum and ravel calls.
  The greedy toggling itself is cheap.
- Fix: for the start graph, use a forward-greedy or screened neighbourhood (`max_candidates=10` or `screening="mutual_info"`), or start
  from the empty graph when `p > 15`. Document the cost (`SearchSpace.cost` already exists; warn when it is large).

### 8. MAJOR: the analysis method names in `tune_graph` are not validated
- `src/mrfselect/api.py:153-165`: any `scoring` not in `("log_likelihood", "pseudo_loglik", "likelihood")` silently
  means RMSE. Any `rule_select` other than `"one_se"` or `"elbow"` silently means `"best"`.
- Repro: `fit_graph(X, tune=True, scoring="xx")` and `rule_select="xx"` both return results without an error.
- Fix: `if scoring not in {...}: raise ValueError(...)`, and the same for `rule_select`. Also check `rule` in
  `make_graph_estimator` and `method` in `UnitGraph.stability` before doing any work. `fit_unit_graph` validates
  `rule` only inside `knn_adjacency`, after the neighbours have been computed.

### 9. MAJOR: `mantel_test` re-ranks the whole distance matrix for every permutation
- `src/mrfselect/units.py:277-288`: for every permutation `corr()` re-extracts and re-ranks `D[iu]`. Spearman costs
  O(n^2 log n) per permutation. Measured: n=1500 takes 0.16 s per permutation, so the default 999 permutations take
  about 160 s, and about 300 s at `max_units=2000`.
- Permuting units only moves entries around. The ranks and the moments of the off-diagonal entries do not change.
- Fix: rank once. Build `R2` (the rank-transformed, standardised symmetric matrix of `D2`) and compute
  `null[b] = mean(x * R2[np.ix_(p, p)][iu])`. Better still, permute `x`'s matrix with index arithmetic so that
  `np.ix_` is not materialised. This is about 50-100x faster. Also check that `D1.shape == D2.shape == (n, n)`.
  Today a size mismatch gives `IndexError: index 150 is out of bounds`.

### 10. MAJOR: `fit_unit_graph` crashes when k >= n, and `standardize="rank"` produces NaN for a constant column
- `units.py:611-612`: `k_grid` is filtered to `< n`, but a user-given `k` is not. `_neighbours` caps `k_max` at
  `n-1`, and `knn_adjacency(idx, k)` then builds `rows` of length `n*k` against `cols` of length `n*(n-1)`.
  Repro: `fit_unit_graph(df.iloc[:10], k=20)` gives `ValueError: all index and data arrays must have the same
  length`.
- `units.py:81`: `M = (M - M.mean(0)) / M.std(0)` has no zero guard, unlike the `zscore` branch. Repro:
  `fit_unit_graph(df.assign(e=1.0), standardize="rank")` gives `ValueError: Input X contains NaN` from sklearn.
- Fix: `if k >= n: raise ValueError(f"k={k} must be < number of units ({n})")`, and
  `np.where(sd > 0, sd, 1)` in the rank branch. In `_prepare`, drop zero-variance features with a warning.

### 11. MINOR: `ReportMixin.report()` returns the text, which Jupyter displays a second time
- `src/mrfselect/_report.py:206-226`: with `show=True`, the method prints the report and also returns `str`. As the
  last line of a notebook cell, `result.report()` prints the report and then displays the escaped string repr
  (`'====...\n mrfselect | ...'`).
- Fix: return `None` when `show=True and not plot` (or return the `Report` object, whose `_repr_pretty_` and
  `__repr__` render properly). Also add `__repr__` to `ReportMixin`, for example
  `<GraphResult: global, 12 nodes, 15 edges>`. Today the plain REPL shows the dataclass repr (1.6 kB of DataFrames).

### 12. MINOR: result dataclasses use `eq=True` with DataFrame and ndarray fields
- `GraphResult`, `TemporalAnalysis`, `GraphSample`, `GraphChangeTest`, `GraphChangeScan`, `UnitGraph`, `EdgeTestResult`
  and the others. `r == copy.deepcopy(r)` raises `ValueError: The truth value of a DataFrame is ambiguous`.
- Fix: `@dataclass(eq=False)` (identity equality) on every result class.

### 13. MINOR: `plot()` methods return inconsistent types
- `GraphResult.plot`, `GraphBootstrapResult.plot` and `GraphSample.plot` return a `Figure`.
  `EdgeTestResult.plot` (`plotting.py:872`, `plot_edge_tests`) and `UnitGraph.plot` (`plot_unit_graph`) return
  `Axes`, and `plot_sgd_history` returns an array of axes. `ReportMixin.report(plot=True)` documents
  "(str, Figure)".
- Fix: every `ResultObject.plot()` returns a `Figure` (use `ax.figure`). Keep the `ax=` parameter for embedding.

### 14. MINOR: empty-input and empty-graph edge cases crash or give unclear errors
- `EdgeTestResult.plot()` on a graph with no edges: `KeyError: 'p_value'` (`plotting.py:874`
  `result.table.sort_values("p_value")`). The report itself handles the empty case. Fix: draw an
  annotated empty axis when `len(t) == 0`, and make `edge_permutation_test` return an empty DataFrame with the full
  column schema.
- `edge_effects` (api.py:392) returns the edge table without the `cmi` and `association` columns when there are no
  edges, so the schema of `GraphResult.edges` depends on the data. Fix: add the empty columns.
- p = 1 (one variable): `fit_graph(X.iloc[:, :1])` raises `ValueError: zero-size array to reduction operation
  minimum` for all three methods. Fix: raise "need at least 2 variables" in `_check_coded`, or return an empty graph.
- `graph_convergence(..., sizes=np.array([...]))`: `sizes = sizes or ...` (inference.py:289) raises the
  numpy truth-value error. Fix: `if sizes is None:`. Also check `10 <= m <= n`.
- `graph_samples(..., labels=...)` with the wrong length gives `IndexError`. Fix: `if len(lab) != n: raise`.
- `_check_coded` duplicate-name message repeats the name once per duplicate ("a, a, a, ..."). Use
  `df.columns[df.columns.duplicated()].unique()`.
- `_check_coded` now refuses constant columns (and therefore any n smaller than the number of states). For time
  windows and subsets this is surprising. I suggest a warning plus an isolated node, not an error.

### 15. MINOR: the warning about too few permutations in `edge_permutation_test` uses the wrong condition
- `inference.py:465`: the condition `2/(n_perm+1) * len(out) / n_edges > alpha` reduces to `2/(n_perm+1) > alpha`
  for `pairs="edges"`, but the message recommends `n_perm >= 2*len(out)/alpha` (the Holm/Bonferroni bound).
  With 15 edges and `n_perm=99` there is no warning, yet the smallest Holm-adjusted p is 0.30.
- Fix: warn when `len(out) * 2/(n_perm+1) > alpha` (this matches the message and the Holm floor). Note in the
  message that BH is less affected.

### 16. MINOR: report text and labels for k > 2 groups, and the report width
- `change.py:277`: for k > 2 the row label says "W (L1 distance of mean graphs)", but the statistic is the weighted
  k-sample deviation from the pooled mean. The `difference` column is the maximum deviation from the pooled mean, and
  the Reading text ("W = 1 means one edge went from always present to always absent") only holds for k = 2.
  Fix: choose the labels and the Reading text by `len(group_sizes)`.
- `_report.Report.__str__` widens the rules to the widest table line, and text cells are never truncated.
  `TemporalAnalysis` is 100 characters wide on the bundled example, and long variable names give 119+. Fix: add
  `max_colwidth=24` in `format_table` (truncate with `...`). For `TemporalAnalysis`, drop or abbreviate columns, or
  split the table in two.
- `TemporalAnalysis._build_report`: `r.text("   " + msg)` with `indent=1` puts 4 spaces on the first line and 1 on
  the continuation lines. Fix: `r.text(msg, indent=4)`. The same applies to `r.text("   (no edges)")`.
- `_fmt_value`: integers of 10 000 or more use spaces as thousands separators ("123 456 789 012"), which is easy to
  misread in tables. Use `_` or `,` consistently. `pd.NA` prints as `<NA>`; map it to `-` like `None`.
- `kv`: keys longer than 24 characters push the value column out of alignment. Either truncate or wrap long keys,
  or compute `key_width` per block.

### 17. MINOR: the version floors in packaging are wrong, and a headline function needs an optional extra
- `api.py:432` uses `spearmanr(...).statistic` (scipy >= 1.9), but the pin is `scipy>=1.8`.
  `units.py:414/422` use `nx.from_scipy_sparse_array` (networkx >= 2.7) and `nx.community.louvain_communities`
  (networkx >= 2.8), but the pin is `networkx>=2.6`.
- `analyze_temporal` is the second "Start here" function in `__init__`'s docstring, but it raises
  `ImportError` on a bare `pip install mrfselect` because statsmodels is only in `[diagnostics]`. I verified this by
  blocking statsmodels: `import mrfselect` works, `analyze_temporal` fails. `UnitGraph.communities` and
  `to_networkx` need networkx, which is only in `[plot]`.
- Fix: `scipy>=1.9` and `networkx>=2.8`. Either move statsmodels to the core dependencies or say in the README and
  docstrings that `analyze_temporal` needs `[diagnostics]`. Consider a `[units]` (or `[graph]`) extra for networkx.
  Add a CI job with the minimum versions installed.

### 18. MINOR: smaller API inconsistencies
- `fit_graph(c=...)` means `level` when `method="greedy"`. Rename it to `value=` (keep `c` as an alias), or add
  `level=`.
- `GraphResult.permutation_test` and `GraphResult.test_edges` do the same thing with different return types
  (DataFrame vs. `EdgeTestResult`), and so do `convergence` and `convergence_curve`, and `bootstrap_graph` and
  `graph_bootstrap`. Deprecate the DataFrame variants with a `DeprecationWarning` instead of keeping two first-class
  names.
- Parameter order differs: `GraphResult.permutation_test(n_perm, method, pairs, alpha, block_size, ...)` against
  `test_edges(X, adj, n_perm, method, block_size, pairs, ...)`. Make the parameters after `n_perm` keyword-only (`*`)
  in all public functions. The internal positional calls `test_edges(self.X, ..., block_size, pairs, alpha, ...)`
  (api.py, `GraphResult.test_edges`) are fragile.
- The result classes `EdgeTestResult`, `GraphBootstrapResult` and `ConvergenceResult` are not exported at top level.
  `GraphSample`, `GraphChangeTest` and `UnitGraph` are. Export all of them for `isinstance` checks and type hints.
- `homophily_test(adjacency, labels)` uses `labels` by position even when it is a `pd.Series` indexed by unit name.
  Align with `ug.names` when an index is present (as `color_by` probably should too).
- `tune_graph` does not call `_check_coded`, so calling it directly skips the validation and encoding that
  `fit_graph` does.

### 19. SUGGESTION: performance hot spots in the permutation loops
- `change.test_graph_change` (line 377) and `scan_graph_change` (line 518 with `_scan_profile`, line 475) loop in
  Python over permutations, and `_scan_profile` also loops over k. A vectorised version would compute all
  permutations at once: build a matrix of permuted group labels `G` (n_perm × m), then
  `means = G @ F / sizes` for the W and M statistics. For the scan, use cumulative sums on `F[perm]` stacked into a
  3-D array, in chunks. This currently takes about 2 s for 20 windows and 199 permutations, and grows with
  m × n_perm.
- `GraphSample.jaccard_matrix` (change.py:93) is an O(m^2) Python loop. Reuse `_jaccard_matrix_flat`, which is
  already vectorised.
- `units._neighbours` and `spatial_knn_graph` drop the self-neighbour with a per-row Python loop. Vectorise it with
  a mask: `keep = idx != arange(n)[:, None]`, then take the first k per row via `argsort(~keep, kind="stable")`.
- `reconstruction_error` materialises `(n, kmax, d)` (n=50 000, kmax=60, d=20 needs 480 MB), and `_gower` builds
  dense n×n matrices plus an n×n temporary per feature (about 0.6 GB at n=6000). Accumulate over k in a loop, and
  build Gower in row chunks.

### 20. SUGGESTION: test coverage gaps (none of these behaviours has a test)
- Python 3.9/3.10 import (finding 1). Relabelling invariance: `fit_graph(X)` vs `fit_graph(X + 1)` vs string codes
  (finding 2).
- `edge_permutation_test` with a reordered or subset adjacency (finding 3). `test_change` with integer, datetime and
  unsorted labels (finding 4).
- Empty graph through every result object and `plot()`: `GraphResult`, `EdgeTestResult`, `GraphBootstrapResult`,
  `GraphSample`, `GraphChangeTest`, `GraphChangeScan`, `ConvergenceResult`, `UnitGraph` (finding 14).
- p ∈ {1, 2}, n smaller than the number of states, a non-zero-based pandas index, duplicate column names, NaN,
  continuous floats, text and categorical input to `fit_graph`.
- Aliases: `test_new_names_are_aliases` omits `MRFSearchCV is NeighborhoodSearchCV` and the method strings
  `"neighbourhood"` and `"node-wise"`. There are no tests for `pickle` round-trips, `sklearn.base.clone`,
  `get_params()` or `set_params()` on the renamed classes, or for loading a v0.3 pickle that refers to an old name.
- `tune_graph` directly: the `one_se` and `elbow` rules, invalid `scoring` and `rule_select`, duplicate grid values.
- Units: `metric` lists, `mahalanobis`, `gower` and mixed features, `standardize="rank"` and `"robust"`, k ≥ n,
  duplicate covariate vectors (no self-loops), `compare_graph`, `compare_distance`, `stability`, `communities`,
  `plot`/`plot_tuning`, and a Mantel size mismatch.
- `morans_i`, `homophily_test` and `mantel_test` on degenerate inputs (empty graph, constant values, a single label).
- Report rendering: a golden-file test of `str(result)` for each result class (width ≤ 78 with typical names,
  NaN/inf/huge/tiny values, long names), and `report(show=False)` / `report(plot=True)` return types.
- `test_graph_change` with k = 3 (report labels), with all-empty graphs, and with `p_value_jaccard = nan`.
- An "import without optional dependencies" test, with statsmodels, matplotlib and networkx blocked, as in
  `/tmp/conclave_R2/e4.py`.

### 21. SUGGESTION: lint and housekeeping
- Ruff: `I001` (unsorted imports) in `__init__.py:26` and `inference.py:67`; `F841` unused `n` at
  `inference.py:503` (`EdgeTestResult._build_report`); `E501` at `plotting.py:828` and `units.py:532`.
- `__init__.py:93` sets `test_graph_change.__test__ = False` only in the package `__init__`, while `test_edges`
  sets it in its own module. Move the change.py one next to its definition for symmetry.
- `GlobalGraphEstimator.fit` stores `_X`, `_n_states`, `_lam` and `_cache` on `self` and deletes `_X` and `_cache`
  only on success. An exception mid-fit leaves a large array attached. Use `try/finally`, or a local
  context object.
- `diagnostics/temporal.py:103` annotates the return type as `-> (float, int)`. Use `Tuple[float, int]`.

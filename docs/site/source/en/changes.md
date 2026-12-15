# What's new in 0.6.2

* The currency application is now a separate article, in the same format as the bird and California articles; the
  technical report now describes the package and summarises the applications.
* Fixes: the "many states" warning is no longer raised for the internal covariate column of `adjust_for`, and the
  `test_dependence_change` figure works when there is no edge to test.
* The applications page shows the current (0.6) results and links to the articles.

# What's new in 0.6.1

* `tg.format_data`: cleans a raw table (dates as index, numbers written as text with a decimal comma, yes/no in any
  spelling, spelling variants of categories, identifier and constant columns) and reports every change.
* `tg.from_long` (long to wide) and `tg.events_to_table` (event lists to 0/1 slots).
* `tg.TangaraDataWarning`: warnings for rows out of time order, repeated times, spelling variants, rare states and
  few rows; error messages name the column and the command that fixes it.
* Extra: `tg.impute_missing`, a simple answer to "can I use tangara for missing data?".
* Reports: corrected covers; the bird and California applications are now separate journal-style articles.

# What's new in 0.6

**New**
* `adjust_for=` in `fit_graph`: covariates (trend, calendar, common factors) in every node's conditional law, not
  nodes of the graph; carried through every resample and every follow-up test.
* `result.structure()` / `tg.analyze_graph`: centralities, key nodes, articulation points, bridges, motifs against
  degree-preserving nulls, small-world ratios, bootstrap stability.
* `tg.check_mixing`: one verdict per variable (independent / short memory / slow mixing), the default blocks of every
  tool (`tg.block_lengths`) and a four-panel figure.
* `tg.check_data`, `tg.input_format` and error messages that name the column and the fix.
* State labels (categories, original values, quantile bins) in every table and figure (`result.state_labels`).
* `tg.set_seed(s)`: one seed makes a whole script reproducible.
* `result.export(...)` / `tg.export_graph`: GraphML, GEXF, GML, CSV, JSON and NetworkX.
* `to_markdown()`, `to_html()`, `to_latex()`, `save_report(path, figure=True)` on every result.
* Four-panel diagnostic figures (a)–(d) for every result (`kind=` gives single panels).
* Examples `football` (passes over a match, `tg.passes_to_table`) and `markets` (dated, labelled, with a known change).
* Colours: the exact bird palettes of the author, an institutional palette for the site and reports.

**Changed after the theory review** (two independent referees checked every formula against the code)
* Estimability of a log odds ratio by the Robins–Breslow–Greenland variance (the old rule dropped well-estimated
  entries; EUR–DKK in the FX application is now testable).
* The circular block bootstrap uses the circular Politis–White length (the stationary one is about 13% shorter and
  left the Wald test slightly liberal): Wald size 4.4–5.8% in 500 replicates.
* One conservative block rule for edge, interaction and dependence-change tests.
* Graph-change tests: `permutation="auto"` uses the block null for ordered windows with at least 24 windows.
* Wald degrees of freedom = rank of the bootstrap covariance; LR of the change test with $d(G-1)$ df.
* Ljung–Box verdict at $\alpha/2$; the $|x-\mathrm{med}|$ test is skipped for binary variables.
* Texts: scope of the consistency theorem, $G^2$ formula, Potts corollary for $K\ge3$, "marginals free".

# What's new in 0.5

**Renamed:** the package is now **tangara** (`import tangara as tg`); `import mrfselect` still works.

**New**
* `test_interaction` / `GraphResult.test_interaction(u, v)`: the interaction of one edge (conditional log
  odds ratio, log-linear model $[uS][vS][uv]$) with a block-bootstrap interval and three tests.
* `test_dependence_change` / `GraphResult.test_dependence_change(split)`: did each edge's interaction change
  between periods or groups, with the marginals held fixed? Isolates a change of dependence.
* `GraphResult.communities()`, `find_communities`, `tg.communities`: modularity, test against random graphs
  with the same degrees, node roles, comparison with labels, bootstrap stability.
* `n_jobs` and `progress` in every loop; `set_config`, `get_config`, `config_context`.
* Brazilian bird palettes: `bird_palette`, `bird_cmap`, `use_birds`, `show_birds`.
* `report(details=True)`; date splits; clearer errors.

**Faster:** cached neighbourhood paths across penalty values, 32-bit contingency tables, vectorised
permutation tests.

**Changed:** communities are numbered from 1; `UnitGraph.communities()` returns a `Communities` object
(the old Series is `.labels`); shorter default reports; a warning when the penalty was not tuned.

# What's new in 0.4

**New**
* `scan_graph_change`, `test_graph_change`, `graph_samples`; `GraphResult.scan_change`, `.test_change`,
  `.samples`: graph change over time with the Cerqueira et al. (2017) statistic $W$, a max-type
  statistic $M$ for sparse changes and a Jaccard contrast $D_J$.
* `fit_unit_graph` and `UnitGraph`: graphs between units from covariates, with $k$ and the distance
  chosen jointly; `homophily_test`, `graph_overlap_test` (QAP), `mantel_test`, `morans_i`,
  `spatial_knn_graph`, `haversine_matrix`, `taxonomic_distance`, Louvain communities, feature bootstrap.
* Formatted reports for every result (`print(result)`, `result.report(plot=True/False)`).
* `analyze_temporal(...).plot()` overview and `.plot(variable=...)` six-panel detail.
* `bootstrap(..., scheme="cluster", groups=...)` for clustered (e.g. phylogenetic) dependence.
* `test_edges`, `convergence_curve` with formatted outputs; `plot(node_groups=...)` colours nodes by group.

**Renamed** (old names still work): `NeighborhoodSelector`, `NodewiseGraphEstimator`,
`GlobalGraphEstimator`, `GreedyInfluenceSelector`, `ConditionalProbabilityModel`,
`GradientConditionalModel`, `NeighborhoodSearchCV`, `bootstrap_graph`; `method="nodewise"`.

**Fixed**
* The joint Markov chain is reported as *not estimable* when most observations fall in rare joint
  states (it used to collapse to a single state and report $\rho=0$).
* Graph layout keeps disconnected components and isolated nodes on screen.
* Interpretation notes in reports and applications are computed from the results.

See the full CHANGELOG in the repository.

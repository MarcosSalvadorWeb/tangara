# Review R3 — applied researcher and first-time user

*Reviewer R3 of the council. Object: `mrfselect` v0.4.0 (development tree). Read: README, `docs/site/source/en/*` (quickstart, guide, theory, install, index), `docs/site/source/api.md`, every `_static/generated/*.txt` and 7 of its PNGs, the three application scripts and all of their console and report outputs, and 12 application figures. Short probes run in `/tmp/conclave_R3/`. No package file was changed.*

## Overall assessment

The package has a coherent, well-designed "one call, one printed report, one figure" interface. The reports are much more readable than typical research code, and the theory page is compact and correct. For someone who arrives with their **own** raw data, though, the path to a defensible result is not there yet. Nothing documents how to discretise, how to handle missing values, how to choose `n_states`, the windows or `c`, or how to remove confounders. One silent bug turns missing values into the highest state. The "Reading:" notes are generic boilerplate that is sometimes wrong for the context and sometimes over-claims. Of the three applications, two contain substantive confounds (a deterministic trait identity in birds, and a closed basket plus volatility regimes in FX) that a domain referee would catch at once. The California outputs are stale fast-mode results.

**Score: 6 / 10.** The engineering and presentation are strong. The scientific guidance and the safeguards for real data are not yet at release level.

---

## Findings (ranked by severity)

### Critical

**1. `discretize` silently codes missing values as the highest state.**
*Location:* `src/mrfselect/preprocessing.py` lines 38–47 (`np.searchsorted` on NaN).
*Problem:* `mrf.discretize(pd.DataFrame({'a':[1,2,3,4,5,6,np.nan,8,9]}), 3)` returns `… 2 2 2 2`: the NaN becomes state 2 ("large"). `fit_graph` itself rejects NaN, so the documented route "discretise first, then fit" is exactly the one that hides the problem. Real ecological and economic data almost always have gaps, so the resulting graph will contain spurious edges between variables that tend to be missing together.
*Fix:* keep NaN as NaN (use pandas `Int64`) and add `missing={"raise","drop","state"}` to `discretize`, where `"state"` adds an explicit extra category. `fit_graph` should then say how many rows were dropped. Add a unit test for this.

**2. Birds: the strongest edges are a mathematical identity, not biology.**
*Location:* `applications/birds_traits.py`; `output/birds_traits/03_graph.txt`, `03_graph.png`.
*Problem:* in AVONET, Hand-Wing Index = 100 · Kipp's distance / wing length. The top edge (Kipps–HWI, LL drop 8661) and the third (Wing–Kipps, 5235) form a deterministic triangle, so any estimator must link them. The graph is presented as "conditional dependence of traits and ecology" with no caveat. The density (0.42) and the dominance of size edges also mostly reflect allometry: PC1 explains 65 % of the variance (90 % in the raptor example).
*Fix:* drop either Kipps or HWI, or keep HWI and Wing only. Fit a second graph on **size-corrected** traits (residuals of log trait on log mass, or the Mosimann shape ratios) and report the two side by side ("size" graph vs "shape" graph). Say in the reading note that edges among ratio-derived variables are partly definitional.

**3. California outputs are stale fast-mode results presented as final.**
*Location:* `applications/output/california_communities/*.txt`, `console_output.txt` ("done in 36 s").
*Problem:* the stability check used 5 replicates ("noise (5 replicates)"), Moran p-values all equal 0.033 (= 1/30, the 29-permutation floor) for I up to 0.83, and the "Reading" in `05_approximation.txt` differs from the text the current script writes. A reader cannot tell this is a `--fast` run. That reading says geographic neighbours recover "little of the household composition variables" when the R² values are 0.50–0.53, against 0.55 for house age, which the same sentence counts as "most".
*Fix:* rerun in full mode. Make `Output` write a header line (`mode: FAST/FULL, mrfselect version, date, seed`) into every report and into `results.json`. Never write numeric verdicts into hand-written prose.

### Major

**4. No documented path from raw data to a result.**
*Location:* `en/quickstart.md` ("Continuous variables are discretised first (`mrf.discretize`, tertiles with `pandas.qcut`, ...)"), `guide/pitfalls.md`.
*Problem:* this one sentence is all a new user gets. There is nothing on:
- how many states to use, and the trade-off with n (the configuration count $\prod|A_u|$);
- quantile vs. substantive cut-points;
- full-sample vs. causal (`fit_on`) cut-points for time series;
- categorical string columns (`fit_graph` fails with "could not convert string to float: 'hi'");
- missing data;
- de-trending, de-seasonalising or de-volatilising before discretisation;
- removing common factors or confounders;
- how much data is needed for p variables;
- how to choose `window`/`gap` for change tests;
- what `c` grid to use, and what to do when the optimum is at the grid edge.

The `discretize` default is `n_states=4`, while the docs recommend tertiles.
*Fix:* add a chapter, "Preparing your data", with a decision table. Add `mrf.prepare(df, n_states=3, categorical="auto", missing=..., detrend=None)` that returns the coded data plus a printed coding report (the birds `03_coding.txt` report is a good template). Add `mrf.sensitivity(X_raw, n_states=[2,3,4], c=[...])`, which reports the Jaccard between the resulting graphs. Pitfalls already says "check that conclusions survive 2 or 4 states", so provide the tool to do it.

**5. Edges carry no direction or sign and no comparable effect size.**
*Location:* the "Edge list" in every `GraphResult` report (`05_graph.txt`, `03_graph.txt`, `graph_social.txt`).
*Problem:* an economist reading "CHF – MXN, strength 577" cannot tell whether the two currencies move together or opposite (here almost certainly opposite: safe haven vs. carry currency). The "LL drop" grows with n and differs by orders of magnitude between applications (9870 in FX, 464 in social), so it says nothing about practical importance. The substantive answer is only in `conditional_table()`, which the report never mentions, and that table labels the target `P(y=0)` instead of using the variable's name.
*Fix:* add two columns to the edge list:
- **association**, for example the conditional log-odds ratio of high-vs-low states or Kendall's τ of the codes given the other neighbours, shown as +/−;
- **CMI per observation**, in nats or as a percentage of entropy.

Colour edges by sign in `plot()`. Name the variable in `conditional_table` and add a line "see `result.conditional_table(v)`" to the reading.

**6. "Reading:" notes are boilerplate and sometimes wrong for the context.**
*Location:* `_report.py` and the reading text of each result class; examples in birds `03_edge_tests.txt`, `03_bootstrap_*.txt`, `05_species_graph.txt`, and FX `04_temporal_analysis.txt`.
*Problems:*
- **Edge tests, birds (`method="conditional"`, species):** the reading says the test permutes "in blocks, to keep the time dependence".
- **Bootstrap, iid and cluster schemes:** the reading explains block schemes for time series. It does not say what the cluster bootstrap means (resampling families) or why its Jaccard (0.69) is lower than the iid one (0.84), which is the key phylogenetic message.
- **Unit graph:** the reading explains "Jaccard (QAP)" when no QAP row is in the table. It never flags stability as low, although the mean Jaccard is 0.307 (birds), 0.217 (California) and 0.316 (raptors). For a non-expert, 0.3 means most edges would change with slightly different covariates.
- **FX temporal analysis:** "psi decay consistent 16 of 16" is printed while `rho = nan` for all 16, i.e. nothing was fitted. The joint chain has 6958 distinct states in 7000 rows, yet the report prints "irreducible yes, aperiodic yes, rho 0.000, relaxation time 1.000" as if these were estimates.

*Fix:* build the reading from the actual settings and values, for example `if scheme == "iid"`, `if stability < 0.5: "low — treat individual edges with caution"`. Print "not estimable (too few observations per joint state)" in place of the numbers. Use "no evidence against" in place of "consistent" when rho is nan.

**7. The mixing diagnostic is over-claimed.**
*Location:* `temporal_social.txt`/FX reading ("'psi decay = consistent' means the decay is compatible with the mixing condition … under which the graph estimator is consistent"); `theory.md`, Theorem 1.
*Problem:* a finite-sample geometric fit to **marginal** ψ-coefficients of single variables cannot verify a condition on the **joint** process. Theorem 1 also needs stationarity and positivity (conditional probabilities bounded away from zero), and none of these are checked. The figures (`temporal_social_Ana.png`, `04_temporal_overview.png`) show ψ̂ fluctuating at or above the noise floor beyond lag ~30. A non-expert will read "consistent" as "the method is guaranteed to work on my data".
*Fix:* rename the column to `psi fit` with values `geometric decay / flat at noise floor / not estimable`. Rewrite the reading as "no evidence against fast mixing; this does not verify the conditions of the theorem (stationarity, positivity, joint mixing)". Show the stationarity tests (ADF/KPSS already exist in `diagnostics`) in the same report.

**8. Edge tests are post-selection, saturate at the p-value floor, and miss the promised warning.**
*Location:* `test_edges` reports (`edge_tests_social.txt`, FX `06_edge_tests.txt`, birds `03_edge_tests.txt`) and `guide/validation.md`.
*Problem:* only the edges selected on the same data are tested. Every report shows "N of N significant", all at the floor (0.001/0.002), so the table adds no information and gives false reassurance. Selection followed by testing on the same data is anti-conservative. In birds, Holm = 0.056 > 0.05 for **all** 28 edges, but the significance codes (from BH) show `**`, and the warning promised in `validation.md` ("the result warns when this floor makes the adjusted p-values unable to reach α") does not appear. The floor is also printed inconsistently: `0.002` in edge tests vs `<= 0.0020` elsewhere.
*Fix:*
- Default to sample splitting (select on half, test on the other half), or explain the selective-inference caveat in the reading.
- Offer `pairs="all"` so that non-edges are tested too.
- Report CMI with a bootstrap CI as the effect size.
- Emit the floor warning.
- Choose `n_perm` automatically, so that the floor after Holm is below α.

**9. The tuned penalty can sit at the edge of the grid with no warning.**
*Location:* birds `03_graph.txt` (c = 0.10, tied with 0.05 = grid minimum; `rule_select="one_se"`).
*Problem:* the optimum is at or near the boundary, so the "chosen c" is an artefact of the grid. The quickstart also picks c = 0.5, while `theory.md` says the social network "needs c ≈ 1".
*Fix:* warn when the best value is the first or last grid point and suggest extending the grid, or extend it automatically. Make the theory sentence agree with the documented example.

**10. Bootstrap Jaccard conflates missed edges with added edges, and its figure uses a different threshold.**
*Location:* `bootstrap_social.txt`/`.png`; FX `06_bootstrap.txt`.
*Problem:* in the social example every true edge has support 1.000, yet the mean Jaccard is only 0.78, because the block bootstrap adds spurious edges. The single number therefore suggests instability that is not there. The figure panel (d) says "selected in ≥ 50% of replicates", while the text defines the stable graph at ≥ 60%.
*Fix:* report the two parts separately ("reference edges recovered: mean 100 %", "extra edges per replicate: mean 4.1") next to Jaccard. Use the same threshold in the text and the figure.

**11. The change-point location is reported without uncertainty, and the test confounds volatility regimes with dependence change.**
*Location:* FX `07_change_scan.txt`/`.png`; `guide/change.md`.
*Problem:*
- T(k) peaks at 2007 (11.61) and again at 2014 (11.52, almost equal), and the p-value is 0.029, just past the 95 % threshold. The reading still says "the location is the argmax", with no indication that it is poorly identified.
- The full-sample tertiles mean that crisis years produce mostly extreme states. Window graphs then differ because the marginals shift, not necessarily because the dependence changed.
- Consecutive-window Jaccard is only 0.378, so single one-year windows of 16 three-state variables are very noisy.

*Fix:* list the top 2–3 local maxima, and add a bootstrap or leave-one-window-out interval for the location. In the guide, recommend re-discretising within each window, or devolatilising (dividing returns by a rolling or GARCH σ) before the tertiles. Add a power/size note relating window length, p and n_states.

**12. FX application: the basket construction and missing factors.**
*Location:* `applications/fx_currencies.py`, steps 1 and 3.
*Problems:*
- **Closed basket.** The basket includes the currency itself, so relative returns sum exactly to zero across the 16 currencies. Each currency is then linearly determined by the others, which induces mechanical negative dependence.
- **Factors left in.** Only the dollar factor is removed. A second, risk-on/risk-off (carry) factor remains: CHF/JPY against MXN/BRL/ZAR, which matches the edges CHF–MXN, CHF–BRL and JPY–ZAR. Together with finding 5 (no sign), the reader may interpret these as "economic links".
- **Pegs and managed regimes.** EUR–DKK (ERM II peg) dominates with LL drop 9870. SGD trades against a managed basket, and INR and KRW are managed. CHF had a floor in 2011–2015.
- **Timing and choice of approach.** H.10 rates are noon New York, when Asian markets are closed, so Asian quotes are effectively stale. The relative graph has Jaccard 0.167 with the raw-returns graph, so the conclusions depend heavily on this modelling choice, and that is not discussed.

*Fix / extra analyses:*
- (a) Use a leave-one-out basket, or regress each return on the first 2–3 principal components (dollar, risk factor), and fit the graph on the residuals. Report the stability of the edges across these choices.
- (b) Drop DKK, or mark pegged and managed currencies. Rerun with weekly returns (which reduce non-synchronicity and microstructure noise) and compare.
- (c) Devolatilise (GARCH or rolling σ) before the tertiles, and check that the 2007 change survives. Add a sign column to interpret safe-haven pairs.

**13. Birds application: phylogeny, size, group comparisons and "convergence".**
*Location:* `applications/birds_traits.py`, sections 3–5; `04_songbirds_vs_others.txt`, `05_convergence.txt`, `05_communities.txt`.
*Problems:*
- **Phylogeny.** The edge tests and the iid bootstrap treat 10 906 species as independent. The family-cluster bootstrap shows this is optimistic, but the permutation tests have no phylogenetic analogue. Taxonomic distance is used as a proxy (`pitfalls.md` admits this), even though published bird phylogenies exist (Jetz et al. 2012 / BirdTree).
- **Songbirds vs. others.** Tertiles are computed on the pooled data. Passerines sit mostly in the "small" tertiles, so range restriction alone changes which edges are detectable. The W = 10.8 difference may reflect different marginals rather than different dependence.
- **Convergence claim.** "Candidates for convergent evolution … e.g. aerial insectivores" is not supported. The listed pairs are passerines–woodpeckers and barbets (Telluraves, relatively close relatives), and no aerial insectivore pair appears. Similar linear measurements are not convergence without a phylogenetic null.
- **Communities.** Louvain is run on the **mutual** graph (13 % of species isolated), giving 3009 communities and ARI ≈ 0. This contradicts the package's own advice in `pitfalls.md` ("use `rule="union"` for communities"), which the California script follows.

*Fix / extra analyses:*
- (a) Size-corrected traits (see finding 2), plus a phylogenetically structured permutation: permute within genera or families, or use phylogenetic independent contrasts or residuals from a phylogenetic GLS on the BirdTree consensus tree.
- (b) Discretise **within** each clade before comparing songbirds and others, or compare against a size-matched subset of non-passerines.
- (c) Union-rule communities. Rephrase convergence as "cross-order morphological neighbours". Check against a phylogenetic distance threshold, and against the known aerial-insectivore pair Apodidae–Hirundinidae as a positive control.

**14. California application: censoring and scale.**
*Location:* `applications/california_communities.py`; `03_covariate_graph.txt`, `04_moran.txt`, `05_approximation.txt`.
*Problems:*
- **Censored values.** 936 block groups have house value censored at 500 001, and `housing_median_age` is top-coded at 52 in this dataset. Both are used unchanged as covariates. Censored units tie exactly on that coordinate, which manufactures mutual kNN edges among coastal high-value areas and inflates the ocean-proximity homophily.
- **Scale.** Spatial neighbours are fixed at 8 block groups, which is very local. Moran's I at one scale says nothing about the spatial range. The Mantel r on global geographic distance is 0.032, although Moran's I is 0.5–0.83. The report does not explain that these two quantities measure different scales, so a reader sees a contradiction.
- **Noisy small units.** Ratios such as rooms per household are noisy for block groups with few households. 110 extreme ratios were removed, but no population weighting is applied.
- **Graph-overlap reading.** The Jaccard with the spatial graph is 0.006, with a "ratio" of 110 and a `*`. That is a minute overlap, statistically detectable only because of n.

*Fix / extra analyses:*
- (a) Run a sensitivity analysis excluding the censored and top-coded units, or treating the censored value as its own category.
- (b) Produce a Moran/Mantel correlogram over distance bands (1, 5, 20, 100 km), or over k = 4…256 neighbours, to show the scale of homogeneity.
- (c) Weight by, or filter on, household count, and use the county or metro area as a grouping for the homophily test (Los Angeles vs. Bay Area vs. Central Valley).

**15. The documentation entry points are inconsistent and partly broken.**
*Location:* `README.md`, `docs/site/source/en/index.md`, `api.md`.
*Problems:*
- The README is in Portuguese only and describes "Uso rápido (v0.3)" with the old names (`MRFNeighborhoodSelector`, `MRFSearchCV`, `permutation_test`).
- It links `docs/report/mrfselect_v0.3.0_relatorio.pdf`, but only the v0.2.0 PDF exists.
- The English toctree lists `applications` and `changes`, but neither page exists in `en/`.
- The API page mixes the two languages line by line.
- `install.md` says "from PyPI, once published", while the README installs from GitHub.

*Fix:* write an English README for v0.4, with a 10-line example using the v0.4 names, a link to the PT version, and a figure. Add or remove the missing pages, and make `-W` (warnings as errors) part of the docs build.

**16. Five figures need the most work.** All were opened and inspected.
1. **`applications/output/fx_currencies/05_graph.png`, the worst figure.** The isolated node CAD is placed far to the left, and the other 15 nodes are squashed into an overlapping blob in which the labels (AUD, NZD, MXN, BRL, EUR, SEK…) are unreadable. The main result of the application cannot be read. *Fix:* lay out each connected component separately (`nx.connected_components`), put isolates in a row at the bottom, and offer `layout="circular_by_group"` (regions as arcs). Enforce a minimum node distance, and set the label font size to fit the node once for all nodes rather than shrinking long labels; this also affects `BeakDepth` and `Lifestyle` in `birds_traits/03_graph.png`.
2. **`applications/output/california_communities/03_covariate_graph.png`, left panel.** 24 758 grey edges between all corners of the state form a solid hairball that hides the points and makes the statement "similar profiles are spatially clustered" impossible to judge. *Fix:* plot only edges shorter than a distance quantile, or draw a 2-D histogram of edge length against a permutation null. Alternatively, colour the points by community and drop the edges.
3. **`applications/output/fx_currencies/06_edge_tests.png`** (and the same plot type in birds and social). All bars are identical, ending at the p-value floor, so the figure carries zero information. The legend overlaps the first bar. *Fix:* plot the effect size (CMI with a bootstrap CI, signed association) as a dot plot, mark significance with a symbol, and move the legend outside.
4. **`temporal_social_overview.png` / `fx_currencies/04_temporal_overview.png`.**
   - The Ljung–Box panel's y-axis is labelled "ACF".
   - That panel and the block-length panel rely on alignment with panel 1 for the variable names, with no tick labels of their own.
   - The LB bars are clipped at the floor (all identical in the social example).
   - The ψ panel shows only "first 8" variables, and its log scale with dips towards 10⁻³ exaggerates noise.
   - The FX title shows "joint chain rho = 0.00", a non-estimate.

   *Fix:* fix the label, repeat the y tick labels, show ψ as a heat-map (variable × lag) with the noise floor as a contour, and hide rho when it cannot be estimated.
5. **`applications/output/california_communities/06_communities_map.png`.** Roughly 64 % of the points are grey "other", the coloured points are 1-px dots, the axes have no longitude/latitude labels, and C1 and C3 (orange vs amber) are hard to tell apart. *Fix:* use larger markers, a basemap or county outlines, and one small-multiple map per community (7 panels). Label the axes, and use a palette checked for colour-vision deficiency with distinct hues.

Runners-up:
- `birds_traits/05_species_graph.png`: the legend has "other" twice (orange and grey), and the homophily-panel legend overlaps the "lifestyle" bar.
- `birds_traits/04_songbirds_vs_others.png`: the legend overlaps the last bars, and the symmetric difference heat-map shows both triangles.
- `change_scan.png`: the x-axis is unlabelled (it shows the window start row).
- `fx_currencies/07_window_graphs.png`: "edges per window" has non-integer y ticks (5.5, 6.5…).

### Minor

**17. Terms appear without being explained where they are printed.**
*Location:* all reports and `guide/units.md`.
*Problem:* the reports use "pseudo-log-likelihood drop", "ψ-mixing", "Politis–White block", "QAP", "Mantel (spearman)", "Newman's r", "relaxation time", "MC se", "CMI (nats)", "ARI/NMI" and "stability selection". Some are explained in a reading note, but many only in `theory.md`. QAP is never defined anywhere in user language.
*Fix:* add a Glossary page (one plain sentence plus "what is a large value" for each term), and link each report's footer to it ("terms: docs/glossary").

**18. Number formatting and table layout are inconsistent.**
*Problems:*
- "median PW block … 74.979" (three decimals for a block length).
- Thousands separators appear as a space in "10 906" and "20 323" but not in "7000".
- "With p = <= 0.0010:" is not a grammatical phrase.
- Mantel rows show `ratio nan` and `expected 0.000`.
- "edges with support>=.7 .. 0.238" does not say whether it is a share or of what.
- "identical to reference .. 1.0% of replicates" is ambiguous at a glance.
- Report widths range from 78 to 143 characters (`06_communities.txt`) and do not fit an 80-column terminal or e-mail.
- `units_raptors_neighbours.txt` is a raw `DataFrame` print, unlike every other report.

*Fix:* centralise the formatters, use "—" for not-applicable values, and wrap wide tables or show the transpose.

**19. Two block lengths are used without explanation.**
*Location:* `bootstrap_social.txt` (block 75) vs `edge_tests_social.txt` (block 150); FX bootstrap block 2 vs tests block 4.
*Problem:* the reason for the factor of 2 is never given. In FX, a block of 2 ignores volatility clustering, which matters for squared returns, though it is irrelevant for the linear ACF the Politis–White rule uses.
*Fix:* explain the factor in the reading, and allow a minimum block length. For financial data, compute the block length on |returns| as well and take the larger value.

**20. Categorical strings are not accepted directly.**
*Problem:* `fit_graph(pd.DataFrame({'x':['lo','hi',…]}))` raises "could not convert string to float". Ecological covariates (habitat, diet) are naturally strings, and the birds script encodes them by hand with `pd.Categorical(...).codes`.
*Fix:* auto-encode `object` and `category` columns, keeping the level names so that `conditional_table` can show "Forest" instead of 1.

**21. Long runs give no progress or time estimate.**
*Problem:* FX takes ~10 min and birds ~9 min, with no progress bar and no `n_jobs` in `fit_graph` or `bootstrap`. The README mentions `n_jobs` only for the selector.
*Fix:* add `verbose`/`tqdm` support and `n_jobs`, and add a `cost()` estimate like `SearchSpace.cost` for bootstrap, permutation and scan jobs.

### Suggestions: what a mature package of this kind would offer

**22. Interoperability.** `GraphResult.to_networkx()`, `to_csv` and `to_graphml` (only `UnitGraph` has `to_networkx`). A tidy `result.summary_frame()`, as in statsmodels, for downstream tables. Plot functions that accept `ax=` and return `Axes`, as in seaborn.

**23. Confounder adjustment as a first-class feature.** An `adjust_for=` or `residualise=` option (common factors in FX, body size in birds, region in California), because "remove the common factor first" in `pitfalls.md` is currently left to the user.

**24. Baselines and comparisons.** A one-line comparison with a Gaussian graphical model (graphical lasso, or a nonparanormal one on the undiscretised data), so users can see what discretisation costs or gains. This is what an applied referee will ask first.

**25. Planning tools.** A `power_simulation(p, n_states, n, degree, c)` helper and a table "observations needed per variable count", in the spirit of the convergence curve but before data collection.

**26. Gallery and how-to pages.** A gallery with thumbnails, in the style of scikit-learn and seaborn, built from the three applications. Each page should include the caveats above and a "what we would do next" box. Docs examples should be executed in CI (myst-nb or sphinx-gallery) so that the outputs can never be stale (see finding 3).

**27. Reproducibility metadata in every report.** Package version, seed, `n_perm`/`n_boot`, run mode and data hash in the report header. This is cheap and prevents finding 3 from happening again.

# Review R3: applied researcher, first-time user (tangara 0.5.0)

**Score: 7/10.** The core workflow (`load_example` → `fit_graph` → `report` → `bootstrap`/`test_edges`/`communities`) is easy to pick up, and the reports are among the most readable I have seen in a statistics package. The "Reading" paragraphs are the best feature. The FX communities report is a good example: it states honestly that "random graphs with the same degrees reach 0.48 ± 0.05 … read it as a description". The 0.5 additions are the weak spot. They are undocumented outside docstrings, they are rough at the edges (dates, validation, labels), and in several places the report text contradicts its own numbers.

What I ran (scratch in `/tmp/r3/`): the `social`, `stocks` and `eeg` examples, simulated t-distributed returns with a mid-sample loading change (`discretize`), and an 800-row categorical survey with missing values (`prepare`). I exercised every 0.5 feature and read `applications/output/*` (FX and birds full, California still FAST).

---

## Critical (wrong or misleading results a user will act on)

**C1. Date splits do not work, although the docs promise them.** The `test_change` docstring says `split` can be "a value of `labels` (e.g. a date)". `fit_graph` drops the DatetimeIndex (`res.X` has a `RangeIndex`), so every natural call fails with an internal error:
```
res.test_dependence_change(split='2018-09-01')            -> ValueError: invalid literal for int() with base 10: '2018-09-01'
res.test_dependence_change(split=pd.Timestamp(...))       -> TypeError: int() argument must be ... not 'Timestamp'
res.test_dependence_change(split='2018-09-01', labels=D.index) -> TypeError: '<' not supported between 'datetime.datetime' and 'str'
res.test_change('2018-09-01', window=200)                 -> ValueError: invalid literal for int() ...
```
*Fix:* keep `X.index` in `GraphResult` and use it as the default `labels`. Accept `str`/`Timestamp`/`date` through `pd.Index.searchsorted`. Add a test with a dated DataFrame.

**C2. Degenerate splits are accepted and come out as highly significant.**
`res.test_dependence_change(split=5)` prints `periods ... before: 5 rows, after: 1995 rows` and `omnibus ... 229.94 on 12 df, p < 0.001 ***`. `split=1.5` is silently read as row 1 (`before: 1 rows`) and gives `p < 0.001 ***`.
*Fix:* reject fractions ≥ 1 that are not integers. Require a minimum period size (for example ≥ 10 × the number of cells per edge, or ≥ 2 blocks) and raise an error with that number in it.

**C3. The interaction test contradicts itself on the package's own time-series example.** On `social`, `test_interaction("Gil","Julia")` prints:
```
block permutation of Gil within S  374.79  -   -
! Warning: only 30% of the rows are in strata of S with two or more blocks of 150 rows ... no permutation p-value.
... The interaction is significant ... For time series use the permutation p-value: the chi-square one assumes
independent rows and is too small under serial dependence.
```
The reading tells me to use a p-value that is not there, and it declares significance from the p-value it has just called invalid. The same report also uses blocks of 150 for the permutation and "blocks of 75 rows" for the bootstrap CI.
*Fix:* when the permutation is not available, the verdict must be "not testable with this S/block size". Fall back automatically to a smaller block, or to the conditional set restricted to the strongest neighbours. Use one block length, and print it once.

**C4. The plotted lambda in the dependence-change test does not show the change that was tested.** For multi-state variables the table and plot show only "the first reference-coded entry". In the birds output, `HWI - Lifestyle` shows `-0.029` vs `+0.008` with `wald 35.31, df 8, q < 0.001 ***`, and in `04_dependence_change.png` the two CIs overlap almost completely while the row carries a star. Readers will conclude that the test is wrong.
*Fix:* show a summary that matches the test, such as the group-wise CMI, or max |Δλ| with the cell that achieves it. Alternatively, show the cell with the largest Wald contribution and label it (for example `λ(Tarsus=high, Mass=high)`).

**C5. `test_interaction(u, u)` runs.** `res.test_interaction('BankA','BankA')` prints `states .... BankA: 3, BankA: 3`, `lambda 9.918, odds ratio 20292.82`, "The interaction is significant". *Fix:* validate that `u != v` and that both are columns.

## Major (usability and interpretability)

**M1. The 0.5 features are invisible.** README, CHANGELOG (stops at 0.4.0), `docs/site`, `docs/guide_en.md` and `examples/` contain no mention of `communities`, `test_interaction`, `test_dependence_change`, `use_birds`, `n_jobs` or `details=True`. A new user can only find them by running `dir(res)`.

**M2. Codes instead of labels.** `prepare` knows that `income` is `0=high; 1=low; 2=mid` (alphabetical!). Even so, the interaction table prints `u state 1, v state 2, lambda -0.535`, and `conditional_table('vote')` prints `P(vote=0)` with 6 decimals. Because the coding is alphabetical, the graph report's `assoc.`/`sign` columns for `income` and `news` are meaningless, yet they are shown (`income trust_gov ... -0.165 -`). The disclaimer "only meaningful for ordered codes" sits in the footnote.
*Fix:* (a) `prepare` should respect ordered `pd.Categorical` and accept `order={"income": ["low","mid","high"]}`. (b) Carry the coding inside the data or result, and print labels everywhere. (c) Print `assoc.` as `n/a` for nominal variables.

**M3. Report text contradicts the numbers.**
- Survey `income - vote`: two lambda CIs exclude 0 (`-1.004 … -0.146`, `-1.175 … -0.040`), yet the reading says "No evidence of a direct interaction". The reading should explain that per-cell CIs are unadjusted and that the joint df=4 test is the verdict.
- Interaction CMI vs G2: `G2 0.05` with `CMI 0.0060` (Ana–Lara). G2/(2n) would be 8e-6, so the two quantities clearly come from different models, and neither is labelled. The same edge has CMI 0.0774 in the graph report and 0.0699 in the interaction report.
- Graph-change warning: "a rejection may reflect different marginals … Discretise within each group" is printed when nothing was rejected (p = 0.615), and on binary opinions where "discretise within each group" is not possible.

**M4. Communities are numbered inconsistently.** The report table uses `community 0, 1, 2`. The plot legend uses `C1, C2, C3` (both `social` and `fx_currencies/05_communities.png`). California uses `C0…C6`. Pick one convention (1-based is friendlier).

**M5. Groups are called "periods".** In the birds output the groups are taxonomic, but the report says `periods ... other orders: 4353 rows, Passeriformes: 6553 rows`, `blocks of 243 rows, within each period`, and the plot title is "Edge interactions by period". The interaction report for the same data says "blocks of 1 rows". Use "groups" when `groups=` is given, and explain why a 243-row block was chosen for species.

**M6. The default `c` with no tuning, and no warning about it.** `fit_graph(X)` uses `c = 0.5`. On `eeg` that gives 3 false positives (`compare` → Jaccard 0.81, `C3 - Oz` and `C4 - Oz` are not scalp neighbours), and the report says nothing about it. *Fix:* when `tune=False`, add one line: "c not tuned (default 0.5); use tune=True or check with bootstrap()".

## Minor

- `details=True` returns exactly the default text for `GraphResult`, `bootstrap` and `communities`. Either add content or omit the parameter there.
- Report widths vary: graph report 78 columns, communities 86–103, `prepare` 112, birds dependence change 102. They wrap badly in an 80-column terminal or notebook. Truncated cells (`1=[2.393, 4.663);...`, `states … NZD:3 ...`) hide information.
- Unknown-variable error: `'Bank_C' is not in list`. It should be: `unknown variable 'Bank_C'; columns are BankA, BankB, …`.
- `bootstrap(scheme='block')` gives `method must be one of ['cbb','iid','mbb','stationary']`. The parameter is called `scheme`, and the list leaves out the valid `subsample` and `cluster`.
- `test_change(0.5)` without `window` fails with `give window or n_windows`. Give it a default (for example n/10), or say what the window is and suggest a value.
- Formatting: `block size .... 75.0` (float), "blocks of 1 rows", and the Monte Carlo floor `<= 0.0050 **` printed next to `< 0.001 ***`. Singleton communities show `density nan`, and `n_communities=2` is silently ignored with Louvain.
- `Communities.test()` returns a raw dict that prints a 99-element `null` array, with `z: nan` when Q = 0. Every other result has a `report()`.
- Roles: the reading mentions "Connectors", but `roles()` only produced `peripheral`/`member`, and the docstring does not define the role thresholds.
- `test_interaction` defaults to `random_state=None` (two identical calls give different reports), while `fit_graph` defaults to `0`. `test_interaction` also has no `n_jobs`/`progress`, unlike its siblings.
- With `n_jobs=2`, a 24-replicate bootstrap took 7.9 s vs 2.7 s serially, because of process start-up. Document when parallelism pays off, or stay serial below `progress_min_tasks`. Results with `n_jobs=1` and `n_jobs=2` were identical, which is good. `set_config(n_jobs=8)` on 2 cores is accepted silently.

## Naming

- `tg.communities` is a **module**, so `tg.communities(res)` gives "'module' object is not callable". The function is `tg.find_communities`, while the method is `res.communities()`. Export a callable `tg.communities`, or rename the module `_communities`.
- Both `test_edges` / `permutation_test` / `edge_permutation_test` and `convergence` / `convergence_curve` exist, and so do `bootstrap` / `graph_bootstrap` / `bootstrap_graph`. That is three spellings of one idea. Mark the aliases as deprecated in `help()`.
- Palette names collide: `arara` (sequential) vs `arara_azul` (species), and the same for `tie`/`tie_sangue`, `saira`/`saira_sete_cores`, `sabia`/`sabia_laranjeira`. It is easy to pick the wrong kind. A suffix such as `arara_seq` would help.

## Plots and palette

- The graph plot works well. The node-label font shrinks for longer names (Bruno, Julia and Helena come out smaller than Ana), the x-axis label "Helena" is clipped in the adjacency panel, and the adjacency matrix is binary (strength could be encoded). For EEG, a spring layout makes `Pz–Oz` run under the `Oz` node; allow `layout=positions`.
- In bootstrap panel (b), the CI band goes up to 1.02 although Jaccard ≤ 1 (clip it). Panel (a) wastes 80% of its width on 0–0.8.
- The graph-change figure is 4 panels in one row with the legend over the observed line. The dependence-change plot silently shows 15 of 26 edges.
- `show_birds()` has a Portuguese title ("paletas de aves do Brasil") in an otherwise English UI, and it does not label which rows are categorical, sequential or diverging.
- **Colour-blind safety of `aves`.** I simulated it (Machado 2009, CIELAB ΔE). Under deuteranopia, slots 1 & 7 (blue `#2f6fd6` / purple `#7a52d9`) give ΔE 2.0, and slots 6 & 8 (green `#2c9a3c` / red `#e2384a`) give ΔE 2.3. Both pairs are indistinguishable. Orange/gold (slots 2 & 4) give ΔE 6.9, which is weak, and this pair is already reached at n = 4. Gold `#dea000` has 2.3:1 contrast on white. `aves_escuro` has orange/gold at ΔE 2.0. Recommendations: change slot 4, document "safe up to 3", and add redundant markers/linestyles in multi-series plots.
- Species palettes are not monotone in lightness (`papagaio` L* 22-56-73-80-**45**; `arara_azul` ends in yellow). They must not be interpolated as sequential scales, as `bird_palette(n=...)` allows.

## Ideas to improve (prioritised)

1. **A 0.5 tutorial notebook**: "Did the dependence change?" on a dated return series. It should cover graph → communities → `test_interaction` on one edge → `test_dependence_change(split="2020-03-01")` vs `test_change`, ending with a decision table on which test to use when.
2. **Labels end to end**: an ordered `prepare`, `coding` stored on the result, and labels in every table and plot, including the lambda grids (`Tarsus=long × Lifestyle=aerial`).
3. **An interaction heat map**: `InteractionTest.plot()` as a K×L grid of λ with CIs, plus a "standardised effect" (for example the log odds ratio of top vs bottom state) that researchers can quote in a paper.
4. **`res.summary_paper()`**: a methods paragraph plus a results table (n, c and how it was chosen, edges with CI/support, tests used, block length), ready to paste. Most users will need to write this.
5. **Export**: `report(format="markdown"|"latex"|"html")` and `to_frame()` on every result.
6. **A guided pipeline**: `tg.check(X)` that runs `analyze_temporal`, chooses the block length, tunes `c`, bootstraps and prints traffic lights (stable/unstable, serial dependence, sparse strata).
7. **Rolling interaction**: `res.rolling_interaction(u, v, window)`, λ over time with a confidence ribbon. This is more convincing than a two-period test.
8. **A layout API**: fixed coordinates (electrodes, maps), community-coloured edges (within vs between), and an interactive HTML graph (pyvis/plotly) with tooltips showing CMI/support.
9. **A power and sample-size helper**: "with n = 1000 per period, what Δλ can I detect?". My simulated loading change 0.3→0.9 was not detected (p = 0.077).
10. **A CVD-safe default and `tg.check_palette()`**: print the simulated ΔE so that users choosing species palettes can see the risk.
11. **A one-page cheat sheet** mapping questions to functions, with aliases listed as deprecated.

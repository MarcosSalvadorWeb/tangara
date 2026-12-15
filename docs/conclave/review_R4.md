# Review R4: red team / reproducibility audit of `mrfselect` v0.4 (in development)

Reviewer: R4 (adversarial: calibration, robustness, reproducibility, claims). Date: 2026-12-12.
Scratch scripts: `/tmp/conclave_R4/*.py` (`common.py` holds the helpers; each file below is listed next to its experiment).
**Moving target:** `api.py`, `change.py`, `inference.py`, `units.py` and `__init__.py` changed during this review (16:49 to 16:56 local time). Every finding below was re-checked against the code as it stood at about 17:00 (`final.py`). Findings that were fixed while I worked are marked *(fixed during review)*.

## Overall assessment

The permutation machinery is sound. Every permutation test I simulated under an exchangeable null (W, M, D_J, the k-sample W, the scan max-type test, homophily, Mantel, Moran, and the block/shift conditional edge tests with true neighbourhoods) held its level at about 5% or below. Surprisingly, this includes window graphs from one stationary Glauber series with `gap=0`. Results are bit-for-bit reproducible given `random_state`. The weak points are elsewhere:

- the documented claim that the block bootstrap gives an "honest" concordance is falsified by the package's own showcase example (it is strongly pessimistic);
- `mantel_test` and `morans_i` silently return the *most significant possible* p-value when the input contains NaN;
- the low-level functions (`graph_samples`, `scan_graph_change(X)`, `test_edges`) do not apply the state recoding that `fit_graph` applies, so they give different graphs on the same data;
- the window-graph change tests become anti-conservative (18%) when a slowly varying latent factor changes edge detectability, even though the graph never changes, and the report's "Reading" then says the dependence structure changed.

## Calibration and power experiments

Permutation counts were 99 to 199 per test. MC s.e. = sqrt(r(1-r)/R). For pooled pair-level rates the s.e. ignores clustering within replicates, so it is a lower bound.

| # | test | setting | R | reject @5% | MC s.e. | verdict | script |
|---|---|---|---|---|---|---|---|
| 1 | `test_graph_change` W / M / D_J | i.i.d. random graphs, p=6, heterogeneous edge probs, 10 vs 10 | 200 | 0.035 / 0.015 / 0.040 | .013 / .009 / .014 | valid; M conservative (ties) | e1 |
| 2 | `test_graph_change` k=3, W / M | i.i.d. random graphs, p=5, 6+6+6 | 200 | 0.050 / 0.015 | .015 / .009 | valid; M conservative | w1 |
| 3 | `test_graph_change` W / M / D_J | windows (100 rows) from two independent Glauber series, chain p=5, J=0.8, uf=0.3 | 200 | 0.015 / 0.025 / 0.045 | .009 / .011 / .015 | valid (conservative) | e1 |
| 4 | `test_graph_change` W / M / D_J | **one stationary Glauber series**, uf=0.05 (slow), window 100, **gap=0**, first 10 vs last 10 windows | 150 | 0.020 / 0.013 / 0.053 | .011 / .009 / .018 | valid, not anti-conservative | e2 |
| 5 | same | gap = Politis–White length (about 52 rows) | 150 | 0.033 / 0.013 / 0.033 | .015 / .009 / .015 | valid | e2 |
| 6 | same | window 50, gap 0, 20 vs 20 windows | 150 | 0.027 / 0.007 / 0.027 | .013 / .007 / .013 | valid | e2 |
| 7 | `test_graph_change` W | **fixed graph** (chain p=5), but the external field switches slowly between h=0 and h=(0,1.8) (geometric dwell, mean 500 rows); window 100, 10 vs 10 | 120 | **0.183** | .035 | **anti-conservative (3.7x)** | e7 |
| 8 | `test_graph_change` W | stationary regime switching between two graphs (dwell 500); not a clean null, for context | 120 | 0.325 | .043 | rejects "no change" for a stationary process | e3 |
| 9 | `scan_graph_change` max-type | Glauber series as in #4, gap 0 / gap PW | 100 / 100 | 0.030 / 0.020 | .017 / .014 | valid | e2 |
| 10 | `scan_graph_change` max-type | 24 i.i.d. random graphs | 200 | 0.045 | .015 | valid | e3 |
| 11 | `scan.test` (before/after test attached at the argmax): W / min p_edge | as #10 | 200 | **0.255 / 0.445** | .031 / .035 | **invalid (post-selection)** | e3 |
| 12 | `homophily_test` | kNN graph k=5 on 120 Gaussian units, 3 random labels (60/30/10%) | 600 (pooled) | 0.037 | .008 | valid | e5, e6 |
| 13 | `mantel_test` Spearman / Pearson | independent point clouds, n=120 | 200 | 0.065 / 0.060 | .017 / .017 | valid | e5 |
| 14 | `morans_i` | white noise on a kNN graph | 200 | 0.060 | .017 | valid | e5 |
| 15 | `test_edges` `block_conditional`, **true** neighbourhoods, `pairs="all"` | Glauber chain p=5, n=1000, uf=0.3: pair (0,2) / all 6 non-edges | 120 | 0.050 / 0.051 | .020 / .008 | valid | e4 |
| 16 | same | uf=0.05 (slow mixing) | 120 | 0.025 / 0.040 | .014 / .007 | valid | e4 |
| 17 | `test_edges` `shift_conditional` | uf=0.05 | 50 | 0.040 / 0.063 | .028 / .014 | about valid | e4 |
| 18 | `test_edges` `conditional` (not for time series) | uf=0.05 | 50 | 0.42 / 0.47 | .07 / .03 | anti-conservative, as documented | e4 |
| 19 | `GraphResult.test_edges()` (selected and tested on the same data) | false edges of `fit_graph`, n=200, J=0.6, uf=0.05 (151 false edges in 150 reps) | 151 | **0.159** | .030 | **anti-conservative (post-selection)** | e6 |
| 20 | `GraphResult.test_edges(split=True)` (new) | false edges, n=400 (halves of 200) | 151 | 0.053 | .018 | valid | e8 |
| P1 | power: `test_graph_change` W / M; scan | one edge moved halfway; 10 vs 10 windows of 100 | 60 | 0.40 / 0.68; scan 0.35 (argmax within ±1 window of the true split: 45%) | .06 | moderate (hard problem) | pw |
| P2 | power: edge tests on true edges; homophily (label = sign of a covariate); Mantel (moderate); Moran (weak) | as above | 100–200 | 1.00; 1.00; 0.99; 0.37 | | adequate | e4, e5, pw |

The answer to the brief's question ("anti-conservative when windows are dependent?") is: **not for a finite-state Glauber chain**. Window graphs from consecutive windows were essentially uncorrelated: the lag-1 autocorrelation of the edge indicators was about 0 in every regime I tried (`e2b.py`). The test **is** anti-conservative when dependence between windows enters through a slow latent factor (#7). That can happen even when the true graph is the same at every time point.

## Findings

### 1. [major] The block-bootstrap concordance is strongly pessimistic, and the documentation claims the opposite

- **Where:** the `bootstrap_graph`/`GraphResult.bootstrap` reading and docstring (`inference.py` module docstring: "its concordance is optimistic; block schemes keep the dependence"); `guide/validation.md` ("Reading: mean Jaccard close to 1 ..."); `guide/pitfalls.md` ("iid bootstrap on time series overstates stability — use block schemes"); `guide/temporal.md` ("an iid bootstrap is optimistic").
- **Reproducer** (`b1.py`, `b2.py`): showcase `load_example("social")`, `fit_graph(X, c=0.5)`. The estimate equals the true graph.
  - **True** sampling variability, from 30 fresh series of the same generator: mean Jaccard with the truth **0.973**, P(exact) 0.63, 15.4 edges on average.
  - `bootstrap(scheme="stationary")`: mean Jaccard **0.781**, **19.4** edges per replicate (4.4 spurious).
  - `bootstrap(scheme="iid")`: **0.958**, 15.7 edges. That is *closer to the truth* than the recommended block scheme.
- **Why:** blocks drawn with replacement duplicate long stretches. The penalty `c log n` treats the duplicated rows as new information, so the penalised estimator adds edges. The new report lines ("reference edges found 100%, extra edges 4.23 per replicate") expose the symptom but do not explain it.
- **Fix:**
  - Stop calling the block concordance "honest". State that bootstrap replicates of a penalised selector are biased toward extra edges.
  - Better: replace resampling with replacement by subsampling without replacement (non-overlapping block subsamples of size n/2, with the penalty using the subsample n). Or rescale the penalty by the number of *distinct* rows.
  - Validate whichever scheme you keep against fresh-sample variability, as in `b2.py`, before documenting it.

### 2. [major] `mantel_test` and `morans_i` return p = 1/(n_perm+1) when the input contains NaN

- **Where:** `units.py` `mantel_test`, `morans_i`.
- **Reproducer** (`r2.py`, `final.py`): one NaN in either distance matrix gives `{'r': nan, 'p_value': 0.01}` with n_perm=99. NaN in `values` gives `{'I': nan, 'p_value': 0.01}`. The NaN statistic fails every `null >= obs` comparison, so the result is the *smallest attainable* p-value, and the report prints `**`.
- **Fix:** `if not np.all(np.isfinite(...)): raise ValueError(...)` for D1, D2 and values. More generally, any permutation p-value whose observed statistic is not finite should be `nan`, not `1/(B+1)`. Apply this to `homophily_test` and `graph_overlap_test` too.

### 3. [major] Low-level functions do not apply `fit_graph`'s recoding, so the same data give different graphs

- **Where:** `change.graph_samples` (and hence `scan_graph_change(X=...)`), `inference.edge_permutation_test`/`test_edges`, `graph_bootstrap`, `graph_convergence` when called directly. All of them use `check_discrete_X` and `infer_n_states = max+1`. Only `api._check_coded` remaps codes to 0..K-1 and encodes text.
- **Reproducer** (`r2.py`, `final.py`): a 3-state Glauber series with codes 0,1,2 versus the same series recoded as 1,3,5. `fit_graph` gives an identical graph. `graph_samples` gives edges per window `[2 3 2 2]` versus `[1 1 0 1]`, because the alphabet is taken as 6 states and the penalty grows accordingly. With text states, `fit_graph` works but `graph_samples` and `test_edges` fail with `invalid literal for int()` or `could not convert string to float`.
- `guide/data.md` says `fit_graph` relabels codes. `guide/change.md` shows the low-level route `graph_samples(X, ..., c=0.5)`. A user who follows it gets a different effective penalty than the `fit_graph` used to choose c.
- **Fix:** move `_check_coded` into one shared validator (`_utils`) and call it at every public entry point that accepts raw `X`.

### 4. [major] Window-graph change tests reject a fixed graph under slow latent variation, and the reading over-interprets

- **Where:** `test_graph_change`, `scan_graph_change`, the `GraphChangeScan` reading ("A small p-value says the dependence structure is not the same along the whole series"), `guide/change.md`, theory Theorem 2.
- **Reproducer** (`e7.py`): a chain graph that **never changes**, with a node field that switches slowly (dwell about 500 rows, window 100). W rejects in **18.3% ± 3.5%** of replicates. Edge detectability varies with the field, and adjacent windows share the latent state. The lag-1 autocorrelation of the edge indicators is only 0.026, so a simple autocorrelation check would not warn.
- **Fix:**
  - Reword the reading: "the window graphs are not exchangeable: the graph, the marginal distributions or the edge detectability changed, or windows are dependent."
  - Add a diagnostic that compares W for adjacent versus distant windows.
  - Offer a block-permutation null for both functions (permute blocks of consecutive windows, `block_windows=` argument), as you already do for edge tests.
  - Note in the docs that changes in marginals (field) alone can trigger the test. The data guide already hints at this for volatility regimes.

### 5. [major → mitigated] Post-selection edge tests

- **Where:** `GraphResult.test_edges()` default (`split=False`).
- **Reproducer** (`e6.py`): edges that `fit_graph` selected but that are false are "significant" in **15.9%** of cases. The new `split=True` is calibrated (5.3%, `e8.py`). Good addition.
- **Remaining problems:**
  - The reading still says "or pairs='all'" fixes the issue. `pairs='all'` uses the same estimated neighbourhoods. Its average rate over all non-edges looks fine (3.8%), but only because most non-edges were never selected. It does not fix the *selected* false edges.
  - `guide/validation.md` presents H0 with no post-selection caveat.
- **Fix:** remove "or pairs='all'" from the reading. Document `split=True` in validation.md and use it in the quickstart. Consider making `split=True` the default for `GraphResult.test_edges`.

### 6. [minor → fixed during review] The scan report printed post-hoc per-edge p-values

- **Where:** `GraphChangeScan._build_report`, `scan_graph_change`.
- At the start of the review the scan report printed `p_edge` of the before/after test attached at the argmax. Under the null, min p_edge < 0.05 in 44.5% of runs and W in 25.5% (#11). The current report labels the table "(descriptive)" and drops p_edge.
- `scan.test` (a full `GraphChangeTest` with p-values) is still attached. `print(scan.test)` shows invalid p-values with stars.
- **Fix:** strip the p-values from the attached object, or mark it `selective=True` and print a warning in its report. If per-edge inference after a scan is wanted, use the scan permutations: per edge, the max over k of the standardised difference, with the same null.

### 7. [minor] `homophily_test` turns missing labels into a regular group

- **Where:** `units._labels_codes` (`astype(str)`).
- **Reproducer:** labels with `None`/NaN form a group "None"/"nan" with no warning (`r2.py`). This contradicts `guide/data.md` ("never let them become a regular state silently"). `make_assets.py` already works around it with `fillna("unknown")`. Wrong-length labels raise a bare `IndexError`.
- **Fix:** drop units with missing labels (and their edges), with a warning or `missing=` option. Check `len(labels) == n`.

### 8. [minor] `analyze_temporal` on degenerate or unclean input

- Constant columns or all-identical rows give `LB p = nan` and verdict **"independent"**. That is not a finding, and it should not be printed as one.
- NaN input fails with `'list' argument must have no negative elements`. Text states fail with `could not convert string to float`.
- **Fix:** reuse the shared validator from finding 3 (it refuses NaN and constant columns, and encodes text). Report "constant: not tested".

### 9. [minor] `graph_samples` argument validation

- `gap=-50` silently produces **overlapping** windows (starts 0, 50, 100). That breaks the exchangeability assumption with no message.
- `n_windows=0` raises `ZeroDivisionError`.
- `GraphResult.test_change(split=...)` with a split inside the first window or outside the data raises "each sample needs at least two graphs" without saying which side or how many windows were found.
- **Fix:** require `gap >= 0` and `n_windows >= 2`. Report the window counts before and after the split in the error.

### 10. [minor] Documented examples cannot reproduce the documented numbers

- The quickstart and validation snippets call `result.bootstrap(n_boot=100)`, `result.test_edges(n_perm=999)` and `result.convergence_curve()` without `random_state`, and these methods default to `random_state=None`. The assets were built with `random_state=0` and `n_rep=10` (`docs/site/make_assets.py`), whereas the snippet's default is `n_rep=20`.
- Running `qs.py` reproduces the graph (15/15 true edges, exact) and the temporal numbers. The bootstrap gives 0.786 versus the documented 0.782, and every convergence row differs.
- All `_static/generated/*.txt` files (14:44 to 14:46) are stale relative to the current report formats (new temporal, bootstrap and edge-test lines).
- **Fix:** put `random_state=0` (and `n_rep=10`) in the snippets, or default `random_state=0` everywhere as `fit_graph` already does. Regenerate the assets in CI and fail the build when the text differs.

### 11. [minor] Inconsistent or false statements in the docs

- `theory.md`, "Practical consequence": "the binary social network needs c ≈ 1 ... Cross-validation finds this automatically". The quickstart's CV picks **c = 0.5** and recovers the graph exactly.
- The quickstart says the PW block length (about 75) "is what the block bootstrap **and the block permutation tests** will use". The edge tests use **2 × PW = 150** (see `edge_tests_social.txt`).
- `validation.md` and `pitfalls.md` give the floor as 1/(n_perm+1). Edge p-values are Bonferroni-doubled, so the floor is **2/(n_perm+1)**, as the code reports.
- Theory Definition 7 omits the two-direction Bonferroni step. It also says block permutation "keeps the null distribution"; that is exact only for exchangeable rows and approximate with blocks.
- `guide/change.md` snippets use undefined `X`, `dates`, `smp_a/b/c`, and the example data (update_fraction=1.0, abrupt swap of 6 edges) is the easiest possible case. Within-period Jaccard is 1.000. Show at least one hard case.
- `graphs.md`: "isolated variables — conditionally independent of all the others". This should read "no dependence detected".

### 12. [minor] The M (max-type) test is conservative

- M rejected 1.5% in #1 and #2 and 0.7 to 1.3% in #4 to #6. The statistic is a max of differences of frequencies on a 1/m grid, so ties at the maximum are frequent and `>=` counts them all.
- It is valid, but it loses power.
- **Fix:** randomised tie-breaking or a mid-p option, or at least a note.

### 13. [suggestion] Small items

- With the default n_perm=999 the smallest p is exactly 0.001, and `stars` uses `p < 0.001`, so a "maximally significant" result shows `**`. Print `<= 0.001 ***`, or use n_perm=1999 by default for tests that are reported with stars.
- In edge tests, strata smaller than the block length cannot be permuted, which makes the test silently conservative for large neighbourhoods. Report the share of rows in permutable strata.
- `homophily_test`, `mantel_test` and `morans_i` return plain dicts with no report, unlike the rest of the API.

## What held up

- All exchangeable-null permutation tests are calibrated (#1 to #6, #9, #10, #12 to #17).
- The documented anti-conservativeness of `conditional` (54 to 83%) and the calibration of `block_conditional`/`shift_conditional` (6 to 9%) are confirmed (42 to 47%; 2.5 to 6.3%).
- `fit_graph` fails loudly and clearly on constant columns, NaN, continuous columns, p=1, duplicated names and n=1. It accepts text, bool, negative and gapped codes correctly.
- Same `random_state` gives identical output for simulation, tuning, bootstrap, edge tests, convergence, scan, `test_change` and `analyze_temporal` (`rep.py`).
- The quickstart runs as written (about 80 s) and its graph claim (15/15 exact) reproduces.

## Score: **6.5 / 10**

The statistical core is calibrated and reproducible. One central validation tool (the block bootstrap) is documented with a claim that its own showcase falsifies. Two functions produce "significant" results from NaN input. The low-level API disagrees with `fit_graph` on the same data. The change tests need a stronger caveat or a dependence-robust null.

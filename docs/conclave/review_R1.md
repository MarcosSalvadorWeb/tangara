# Review R1: mathematical statistician

Reviewer R1, independent first opinion. Object: `mrfselect` v0.4 (dev tree as of 2026-12-12, ~16:50).
Scratch scripts behind every number quoted here are in `/tmp/conclave_R1/`. Simulations are small, so the
Monte-Carlo s.e. is about 2-4 percentage points.

## Overall assessment

The basic algebra is correct. I checked W, its k-sample version (including the claim that W_k equals
2 m_A m_B / m^2 times W for k = 2), the (1+#)/(1+B) p-values, the max-type nulls, Moran's I, Newman's
assortativity (it matches `networkx` to 1e-6), the Mantel correlation and the global penalty
(it matches Leonardi & Severino eq. 6). The problems are in what the tests are taken to mean.
The permutation tests are valid only for exchangeable window graphs, and no diagnostic for this is
offered. The test checks the distribution of *estimated* graphs, which moves when the marginals or
the sample size change even if the graph does not. The scan and the edge tests print post-selection
p-values as if they were valid. Several conclusions in the applications rest on these points:
the FX "change in 2007", the FX edges after removing the cross-sectional mean, and the
songbird-vs-other contrast. None of those conclusions survives as it is currently written.

**Score: 5/10.** The code is sound; the inferential claims in the docs and applications go too far.

---

## Findings (most severe first)

### 1. CRITICAL: serial dependence between window graphs makes the change tests anti-conservative; there is no diagnostic, and the FX conclusion is affected
*Location:* `change.py:scan_graph_change` (window-order permutation), `change.py:test_graph_change`
(when it is applied to consecutive windows), the module docstring ("window graphs are approximately
independent"), `guide/change.md` "Good practice".

*What is wrong:* the permutation null is exchangeability of the window graphs. Persistent variation
breaks it: volatility regimes, slowly drifting coupling, or the marginal shifts in finding 3. The
process can be stationary and still break it. A 5-day `gap` does not help when the persistence lasts
months. Nothing in the package checks the assumption.

*Evidence:*
- **Edge-level simulation** (`scan_dep.py`). m = 27 windows, p = 16. Each edge propensity follows a
  stationary AR(1) across windows, so there is no change point.

  | AR coefficient | P(scan p < .05) | P(W p < .05, split at the middle) |
  |---|---|---|
  | 0 | 0.05 | 0.05 |
  | 0.3 | 0.18 | 0.17 |
  | 0.6 | 0.61 | 0.50 |

- **FX data** (`fx_vol.py`, the 27 window graphs of `07_change_scan`):
  - Mean Jaccard at lag 1 is 0.378. At lags 2, 3 and 5 it is 0.357, 0.337 and 0.325; at lags ≥ 6
    it is 0.334.
  - A permutation test of the lag-1 excess gives **p = 0.0135**, so the window graphs are not
    exchangeable.
  - The scan's p = 0.029 and the 1999-2007 vs 2010-2019 test's p = 0.022 therefore cannot be read as
    "a change in 2007". The same evidence is equally consistent with smooth drift or with persistent
    stationary variation.

*Fix:*
- (a) Add an exchangeability diagnostic to `GraphSample` and the scan report. A good one is the
  lag-1 Jaccard excess above with its permutation p-value. The report already prints "Jaccard
  consecutive" but never compares it with anything.
- (b) Offer a dependence-robust null: a block permutation of window order, or the circular-shift
  null for the scan. Alternatively, choose the gap from a persistence diagnostic computed on the
  *volatility* (`|state - middle|`), not on the codes (see finding 6).
- (c) Rephrase the reading text. A small p means "the window graphs are not exchangeable", not "the
  dependence structure changed".

### 2. MAJOR: the scan prints post-selection inference (test and edge p-values at the estimated split)
*Location:* `change.py:scan_graph_change`, where the `test = test_graph_change(... < k_hat ...)` line
attaches the test. `GraphChangeScan._build_report` prints "W before vs after" and a `p_edge` column,
and deliberately drops `q_edge`. `fx_currencies.py` saves `scan.test.edge_changes` to `results.json`.

*What is wrong:* the split is the argmax of the same statistic, so the attached two-sample test is
selected on its own outcome. The p-values are also unadjusted across about 120 edges.

*Evidence* (`scan_post.py`): with i.i.d. window graphs (H0 true, m = 27, p = 16, 200 replications):
- The scan's own p-value rejects 3.0% of the time (fine).
- The attached before/after W rejects **28.5%** of the time.
- The minimum `p_edge` is below 0.05 in **83.5%** of replications.

In the FX output, MXN-BRL has `p_edge` = 0.017 at the scanned split. In the pre-specified
1999-2007 vs 2010-2019 test the same edge has `p_edge` = 0.127.

*Fix:*
- Do not print p-values for the attached test. Show only the edge frequencies before and after,
  labelled "descriptive, post-selection".
- If edge-level inference is wanted, compute it inside the permutation loop. For each permutation,
  take the maximum over k and over edges, giving max-type adjusted edge p-values for the scan.
- Alternatively, validate the split on held-out windows.

### 3. MAJOR: H0 concerns the distribution of *estimated* graphs, not the graph. Marginal shifts or sample-size differences alone cause rejections
*Location:* `guide/change.md` ("is the dependence structure the same…"), the reading text of
`GraphChangeScan._build_report`, `theory.md` Def. 8 / Thm 2, `birds_traits.py` (songbirds vs others),
`fx_currencies.py` (tertiles computed on the full sample, then windows).

*What is wrong:* the estimator's detection power depends on the following:
- The marginal entropy of each discretised variable, which changes when the full-sample cut points
  meet a period with a different location or scale.
- The interaction strength.
- The window length, through the c log n penalty against a log-likelihood that is O(n).

So W rejects whenever any of these differs, even when the conditional-independence graph is
identical.

*Evidence:*
- **Marginal shift only** (`marg_shift.py`). Latent Gaussian chain with p = 6 and the same copula
  and graph in A and B; B is shifted by 1.2 sd and both use the same tertile cuts. With 10 windows
  of 250 per group and c = 1, the test **rejects in 30%** of replications. Mean edges per window are
  1.43 in A and 0.47 in B; the true graph has 5 edges.
- **Birds** (`birds_marg.py`). The tertiles are computed on all species:
  - Passerines are in Mass states (0, 1, 2) with shares (0.48, 0.42, 0.10); the other orders have
    (0.12, 0.20, 0.68).
  - Wing and HWI show the same pattern.
  - The songbird-vs-other contrast (W = 10.8, p ≤ 0.0002) therefore compares graphs on restricted,
    very different marginals. It cannot be read as "trait coupling differs between clades".
- **Birds, chunk sizes.** Chunk sizes also differ: about 655 passerines vs about 435 others per
  chunk. Under a random split of the pooled data (`birds_size.py`, 8 reps), the larger chunks had
  systematically more edges (20.2 vs 19.3 per graph). The effect on the p-value is small but
  systematic.
- **FX** (`fx_vol.py`). With full-sample tertiles, the share of "extreme" states per 250-day window
  ranges from **0.54 to 0.79** (nominally 2/3). That is exactly the kind of marginal change that
  moves edge detection rates.

*Fix:*
- State H0 correctly in the docs: "the window graphs produced by this estimator are exchangeable".
- Discretise *within* each window or group, which makes the marginals uniform by construction.
- Use equal-size chunks by subsampling the larger group.
- Report edges per window and marginal entropies per group next to W.
- Optionally offer a statistic that is less sensitive to power, such as one based on signed edge
  strengths or CMI.

### 4. MAJOR: FX — removing the cross-sectional mean creates spurious conditional dependence (a sum constraint / collider)
*Location:* `fx_currencies.py` lines 56-57 (`basket = ret.mean(axis=1); rel = ret.sub(basket, axis=0)`),
and `guide/pitfalls.md` ("Remove the common factor first").

*What is wrong:* the relative returns sum to zero by construction. Each relative return also contains
−1/16 of every other currency. This conditions on the basket, which is a common *effect* of all the
currencies, so it induces dependence between currencies that are independent.

*Evidence:*
- **Simulation** (`fx_null.py`, `fx_null2.py`):
  - Setup: 16 *independent* t(4) series, n = 7000, with volatilities proportional to the tertile
    widths in `03_discretisation.txt`; same demeaning, tertiles, global estimator with c = 1.0.
  - Result: **4-5 spurious edges per replication** (with no demeaning, 0). Example edges: EUR-ZAR,
    DKK-SGD, JPY-NZD, KRW-BRL, CAD-ZAR.
  - Every spurious edge gets edge p = 0.01 (the floor) under `block_conditional`, because the
    dependence is real in the transformed data.
  - Their "strength" ranges from 35 to 77. The weakest real edges are NZD-MXN (157) and EUR-KRW (197),
    so they are within a factor of 2 to 3 of the artefact level.
  - Many real cross-region edges involve high-volatility currencies (BRL, ZAR, MXN), which dominate
    the basket.
- **Interpretation:** the regional homophily result (ratio 2.4) is not affected in direction, but
  individual cross-region edges cannot be interpreted as economic links without a null calibration.

*Fix:*
- Calibrate against a simulated demeaning null: independent series with the empirical volatilities
  (or with the columns block-permuted independently), then demeaned and discretised. Report which
  observed edge strengths exceed that null.
- Alternatively, use an external numeraire that contains none of the 16 currencies (for example
  gold, or a trade-weighted index of other currencies).
- Fix the pitfalls page as well. Removing a factor that is *estimated from the same variables*
  creates dependence; it does not only remove it.

### 5. MAJOR: edge permutation tests are run on edges selected from the same data (double dipping)
*Location:* `inference.py:edge_permutation_test` / `test_edges`, and `guide/validation.md` §2. Used in
all three applications ("16 of 16", "28 of 28 significant").

*What is wrong:* each tested edge was selected because its pseudo-likelihood gain exceeded the
penalty. The conditioning set S = N̂(v)\{u} is also data-dependent. The conditional permutation test
is exact only for a fixed (u, v, S).

*Evidence* (`edge_sel.py`):
- Setup: 8 *independent* 3-state variables, n = 400, global estimator with c = 0.1 (the value CV
  chose for the birds), 40 replications.
- 747 false edges were selected. **18%** of them have Bonferroni edge p < 0.05, against a nominal
  ≤ 5% (and the Bonferroni over two directions is already conservative).
- With n = 10 906 and large CMIs the birds conclusions do not change. But "28 of 28 significant"
  carries little information beyond the selection itself.

*Fix:*
- Offer `split=True`: estimate the graph on one half (blocks, for time series) and test on the
  other.
- Or document plainly that the p-values are conditional on selection and anti-conservative.
- For `pairs="all"`, the non-edges are fine only if S is fixed in advance.

### 6. MAJOR: the temporal "verdict" ignores volatility clustering, so blocks, gaps and the "independent" label are too optimistic
*Location:* `diagnostics/temporal.py:temporal_report` line 226 (`dependent = lb_pvalue < alpha`, a
Ljung–Box test on the integer codes 0/1/2). `fx_currencies/04_temporal_analysis.txt` reports
"2 of 16 dependent", a median Politis–White block of 2.3 and an edge-test block of 4.

*What is wrong:* for tertile-coded returns, dependence lives in |code − 1| (calm vs extreme days),
not in the linear ACF of the codes.

*Evidence* (`fx_vol.py`):
- For the indicator 1{state ≠ 1}, Ljung–Box(20) gives p < .05 for **16 of 16** currencies.
- The median ACF is 0.045, 0.039 and 0.028 at lags 1, 5 and 20, against a ±0.023 band, so the
  persistence is long.
- The block length of 4 used in `06_edge_tests` and the 5-day gap in `07_*` are therefore far too
  short.
- Note: `04_temporal_analysis.txt` is also stale. It still shows the lumped joint chain with
  1 state, ρ = 0, and "psi decay consistent" with ρ = nan for every variable, all of which the
  current `markov_mixing` / `mixing.py` code would refuse or relabel.

*Fix:*
- Base the verdict on several features: Ljung–Box on the codes **and** on the indicators 1{state = a}
  for each a, or a chi-square test of independence between X_t and X_{t−h} for h = 1..H.
- Use the maximum of the block lengths across those features.
- Use the multiple-testing-adjusted minimum across variables, not the "k of p" count.
- Re-run the FX script so the output matches the current code.

### 7. MAJOR (units): choosing the metric by E(k) is circular, and the Euclidean metric wins by construction
*Location:* `units.py:fit_unit_graph` (`chosen = tuning.loc[tuning["error"].idxmin(), "metric"]`),
`units.py:reconstruction_error`, `guide/units.md` ("The pair (k, distance) with the smallest error is
used"), and the report reading ("the distance with the smallest error reconstructs the units best").

*What is wrong:* E(k) is a squared *Euclidean* error in standardised-Z space.
- For k = 1, E(1) = (1/nd) Σ_i ‖z_i − z_{NN(i)}‖², which the Euclidean nearest neighbour minimises
  *by definition*. For small k the Euclidean neighbours are nearly optimal.
- Mahalanobis neighbours are chosen in whitened space but scored in Z space. Cosine neighbours ignore
  the norm, which E then penalises.

*Evidence* (`units_k.py`, correlated 9-d Gaussian, n = 3000):

| metric | E(1) |
|---|---|
| euclidean | 0.134 |
| manhattan | 0.145 |
| mahalanobis | 0.244 |
| cosine | 0.257 |

The same ordering appears in the birds output (0.0126 / 0.0139 / 0.0305) and in California. It says
nothing about which metric is more appropriate.

*Fix:* do not compare metrics on E. Score each metric in its own geometry, or use a criterion that is
external to the metric, such as stability under feature or row resampling, or the prediction of a
held-out covariate. Otherwise, drop the multi-metric search and document the metric as a modelling
choice.

### 8. MINOR (conceptual): E(k) is an in-sample geometric criterion; its argmin exists without any structure
*Location:* `units.py:reconstruction_error`; module docstring ("Small k gives noisy reconstructions,
large k mixes dissimilar units: E(k) is U-shaped"); `theory.md` Def. 9.

*What is wrong:* the neighbours of i are chosen *using z_i*, so the error is not leave-one-out in any
predictive sense. Only the self-match is excluded. The U-shape comes from local geometry: the bias
term grows like (k/n)^{2/d}, and the averaging term like k^{2/d−1}. It does not come from a
signal/noise trade-off.

*Evidence* (`units_k.py`): structureless N(0, I_d) data have a clear argmin. For d = 2 it is k = 2;
for d = 5, k = 5 (n = 1000) and 9 (n = 10 000); for d = 9, k = 7 to 9. Twenty tight clusters with
d = 9 give k = 7, which is the same order of magnitude. The choice tracks d and n (in practice the
intrinsic dimension), not community structure. That also explains why birds get k = 3: the
allometric traits lie close to a low-dimensional manifold.

*Fix:*
- Describe E(k) honestly, as an intrinsic-dimension-dependent smoothing criterion.
- Offer stability-based or connectivity-based alternatives, for example k ~ log n for connectivity
  of kNN graphs, or the k that maximises edge-support stability.
- In the applications, report results for a range of k.

### 9. MINOR: the theory page misstates Leonardi & Severino (2023), Theorem 1
*Location:* `theory.md`, "Theorem 1 (consistency…)".

*What is wrong:*
- The page says "for c large enough". In the paper (Thm 4), the penalty λ_n = c log n gives
  consistency for **any c > 0**.
- The page says "all conditional probabilities are bounded away from 0". The paper assumes the
  Markov *intersection property* and explicitly does not require positivity (a π_min appears in the
  proofs).
- The "Practical consequence" paragraph (c grows with dependence) is the package's empirical
  observation, not a consequence of the theorem.
- Also note: the global penalty uses |A_{N(v)}|, while the node-wise penalty uses
  |A_W|(|A_v| − 1). For 3-state data, c_global = 1 corresponds to c_nodewise = 0.5, and the global
  estimator's initialisation (`GlobalGraphEstimator.fit`, `init="or"`) uses the node-wise penalty
  with the *same* c. So c is not comparable across methods, and the docs should say so.

*Fix:* correct the statement, separate theory from empirical advice, and document the factor
(|A_v| − 1).

### 10. MINOR: the docs overstate exactness of the block and shift permutation tests
*Location:* `theory.md` Def. 7 ("permuting … (in blocks of length b for time series) keeps the null
distribution"), and `guide/validation.md`.

*What is wrong:* exactness holds only for exchangeable rows. The block and shift versions are
approximations; the module docstring of `inference.py` correctly reports 6-9% size in simulations.

*Also:* `validation.md` says the smallest possible p-value is 1/(n_perm + 1). The edge p-value is
min(1, 2 min(p_uv, p_vu)), so its floor is 2/(n_perm + 1), which is what the code uses.

*Fix:* reword both statements.

### 11. MINOR: `compare_distance` uses a different distance from the one that built the graph
*Location:* `units.py:UnitGraph.compare_distance`.

*What is wrong:* for `metric="mahalanobis"` the Mantel test uses Euclidean distances on Z. For Gower
it uses the raw numeric columns *without* the `log=` transforms that were applied when the graph was
built. `birds_traits.py` repeats the Mahalanobis → Euclidean substitution.

*Fix:* build `Dz` with exactly the transformation and metric stored in the `UnitGraph`.

### 12. MINOR: feature-bootstrap weighting is wrong for Manhattan and has no effect for Mahalanobis
*Location:* `units.py:_neighbours` (`X = M * np.sqrt(weights)`), called from `UnitGraph.stability`.

*What is wrong:*
- For L1 distance, a feature drawn w times should get weight w. Scaling by √w gives weight √w.
  Evidence (`units_checks.py`): only 61.7% of neighbour indices agree with the correctly weighted L1
  distance.
- For Mahalanobis, whitening undoes any diagonal rescaling. Neighbours with weights (3, 1, 1) are
  100% identical to the unweighted ones, so the "bootstrap" only acts through features that get
  zero counts.

*Fix:* scale by w for Manhattan, apply weights after whitening for Mahalanobis, or restrict
`scheme="features"` to Euclidean and cosine.

### 13. MINOR: `test_graph_change` does not check that samples are compatible
*Location:* `change.py:test_graph_change`.

*What is wrong:* only the array shapes are compared. Node names, and `meta["window"]` (window length,
which changes detection power — finding 3), are not checked. Two `GraphSample`s with permuted
columns would be compared silently.

*Fix:* assert that the names are equal, and warn when the window lengths or estimator parameters
differ.

### 14. MINOR: FX — unadjusted multiplicity and post-hoc periods
*Location:* `fx_currencies.py` §7.

*What is wrong:* the analysis reports the scan (p = 0.029), two pairwise tests (0.022 and the
2010-2019 vs 2020-2026 test) and a 3-sample test (0.007), all on overlapping data. The periods were
chosen to exclude 2008-2009, plausibly after looking. No adjustment is applied or discussed. Given
finding 1, a p = 0.022 is weak evidence.

*Fix:* pre-register one primary test, or Holm-adjust the family, and state that the periods are
exploratory.

### 15. MINOR: Birds — the HWI/Kipps/Wing identity, and phylogenetic dependence
*Location:* `birds_traits.py`, current outputs `03_graph.txt`, `03_edge_tests.txt`.

*What is wrong:*
- HWI = 100·Kipps/Wing (corr(log HWI, log Kipps − log Wing) = 0.968 in the data). The *outputs*
  still show a Kipps-HWI-Wing triangle as the strongest edges (8660, 5235), which is an arithmetic
  identity and violates the intersection-property regime. The current script drops Kipps (line 62),
  so the outputs are stale. Re-run.
- Edge tests use `method="conditional"` (exchangeable species), and the family cluster bootstrap
  treats families as independent. Both are anti-conservative under phylogenetic dependence.
- c = 0.1 is at the low end of the grid, tied with 0.05, and gives density 0.42.

*Fix:* re-run the analysis, state these caveats, and consider the grid's lower boundary a warning
sign (CV-chosen c tends to over-select).

### 16. MINOR: California — readings not supported by the numbers; outputs are from FAST mode
*Location:* `california_communities.py` line 200 reading, `05_approximation.txt`, `04_moran.txt`,
`03_covariate_graph.txt`.

*What is wrong:*
- The text says geographic neighbours "recover most of the variance of income, house value and house
  age, but little of the household composition variables". The geographic R² values are 0.586, 0.826
  and 0.555 vs 0.532, 0.523 and 0.497. Only house value stands out; 0.555 vs 0.532 is not
  "most" vs "little".
- The "profile" R² of about 0.98 is in-sample (finding 8), not an upper bound on a comparable
  quantity.
- The outputs were produced in FAST mode:
  - n_perm = 29, so every Moran p-value equals 0.033, the floor 1/30. It is printed without "≤".
  - Stability uses 5 replicates.
  - Mantel r = 0.032 is statistically "significant" but negligible.
- Mean stability Jaccard = 0.22, so individual edges are not interpretable; only aggregate
  statistics are.

*Fix:* rewrite the reading around house value, run in full mode, and pass `floor=` to
`format_pvalue` wherever p sits at 1/(B+1).

### 17. SUGGESTION: provide max-type-adjusted edge p-values in `test_graph_change`
*Location:* `change.py:test_graph_change`.

*What to change:* `null_m` already holds the permutation distribution of max_e |Δ_e|. The single-step
maxT adjusted p-value of edge e is (1 + #{M* ≥ d_e})/(1 + B), which controls the FWER under arbitrary
edge dependence at no extra cost. Report it next to the BH q-values. BH relies on PRDS, which is
plausible but unproven for |Δ| across edges.

### 18. SUGGESTION: tune the penalty for the window length, blind to the split
*Location:* `graph_samples` docstring, `guide/change.md` ("tune once on the full data").

*What is wrong:* a c tuned by CV at n = 7000 and applied to windows of 250 gives very sparse window
graphs. FX windows have 5-8 edges against 16 in the full graph, and in finding 3 only 1.4 of 5 true
edges were found. W then mostly measures estimation noise.

*Fix:* tune c by CV on windows of the target length, pooled over all windows (which keeps the
permutation test valid). Also report the expected edge-detection rate.

---

### Checked and found correct (no action)
- W and the k-sample W_k, including the identity W_k = 2 m_A m_B/m² · W for k = 2 (`_k_sample_w`).
- The (1+#)/(1+B) p-values with a tie tolerance, and the max-type nulls for M and for the scan.
- T(k) standardisation (it equalises E|ḡ_A − ḡ_B| under H0 to first order). Its location semantics:
  `change_index` = first window after the split.
- Moran's I and E[I] = −1/(n−1), which matches a manual computation.
- Newman's assortativity, which matches `networkx.attribute_assortativity_coefficient` (0.015050).
- The Mantel statistic and subsampling. The test on a random subset is valid; it only loses power.
  Consider averaging over several subsets.
- The QAP null in `graph_overlap_test`.
- The global criterion, which matches eq. (6) of arXiv:2311.01999 with λ_n = c log n.

### Verified fixed in the tree during this review (outputs not yet regenerated)
- Categorical covariates now force and label the metric as Gower. Before the fix, the report said
  "euclidean" while Gower was used.
- `stability()` now refuses Gower graphs. It used to bootstrap a Euclidean graph and compare it with
  the Gower graph, giving a spurious Jaccard of 0.11.
- The Holm warning condition in `edge_permutation_test` now fires correctly. In the old outputs, all
  birds Holm values are 0.056 > 0.05 and no warning was emitted.
- Kipps is dropped from the birds traits.

# Review council for tangara 0.5 — synthesis (stage 3, chairman)

Same three stages as the 0.4 council (Karpathy's *llm-council*):

1. **Independent reviews** (`review_R1.md` … `review_R4.md`): R1 mathematical statistician, R2 software
   engineer, R3 applied researcher / first-time user, R4 red team and reproducibility auditor.
2. **Anonymous peer ranking** (`stage2_peer_ranking.md`): the reviews relabelled A–D, ranked blind, and the
   ten most consequential claims re-checked against the code *after* the first round of fixes.
3. **Synthesis**: this document.

## Scores

| reviewer | role | score (stage 1) | stage-2 rank |
|---|---|---|---|
| R1 | mathematical statistician | 6.5/10 | 1st (9.0) |
| R4 | red team | 6/10 | 2nd (8.5) |
| R3 | applied user | 7/10 | 3rd (7.0) |
| R2 | software engineer | 7.5/10 | 4th (6.5) |

## Consolidated findings and status in 0.5.0

| # | finding | raised by | severity | status |
|---|---|---|---|---|
| 1 | "Isolates a change of dependence" is true only if S contains every neighbour of the pair and each period is homogeneous; a missed common neighbour leaks a marginal change into λ (16.7–21.7% rejections) | R1, R4 | critical | **Documented + mitigated.** Conditions stated in the report, docstrings, CHANGELOG, site and article; `conditioning="all"` sensitivity re-run; study S8 includes a missed-edge scenario. The leak itself is a property of the problem, not a bug. |
| 2 | The 0.5 pseudo-count biases λ towards 0 by an amount that depends on the period size; unequal periods inflate size (21.7–55%) | R1, R4 | critical | **Fixed.** λ by Mantel–Haenszel (no pseudo-counts, consistent with sparse strata); S8 "300/2700" scenario. |
| 3 | Strong edges in short periods hit the zero-sum fallback of MH (size 0.17–0.53) | stage 2 | major | **Fixed.** Log odds ratios whose MH sums have fewer than `min_mass` (2) effective counts in some period are dropped (fewer degrees of freedom); an edge with none left is reported as not estimable (EUR–DKK, a hard peg, is one). Regression test. |
| 4 | `test_interaction` permuted the CMI, not the displayed G², and fell back to the chi-square p-value | R1, R4, R3 | major | **Fixed.** The homogeneous-association G² is permuted (batched IPF). For time series the decision uses the block-bootstrap Wald test, which held its size in S9 (≤ 0.04), while the block permutation reached 0.12; the CI is λ ± 1.96 se (percentile interval under-covered). |
| 5 | Default edge set = union of per-period graphs (post-selection, 9.6–13.3%) | R1 | major | **Fixed.** Default is the graph fitted on all rows. |
| 6 | Omnibus = sum of dependent Wald statistics treated as χ² | R1 | minor | **Fixed.** Global test = Simes (min BH q); the sum is descriptive. |
| 7 | Block length estimated on the pooled, changing series | R4, R1 | major | **Fixed.** Maximum of the per-period Politis–White lengths (codes and volatility). |
| 8 | Weighted modularity null does not preserve strengths; role names differ from Guimerà–Amaral | R1, R4 | minor | **Fixed.** Test on the 0/1 graph; the seven G–A roles; 8-node minimum for hubs documented. |
| 9 | Date splits crash; 5-row splits give "p < 0.001"; `u == v` runs | R3, R4 | critical (usability) | **Fixed.** `split` = row, fraction or label/date; ≥ 30 rows per side; validation and clear errors. |
| 10 | Multi-state λ display showed only the first entry | R3 | major | **Fixed.** RMS of the log odds ratios, marked "(rms)"; full vectors kept. |
| 11 | Plots crash after `use_birds(<5-colour palette>)` | R2 | medium | **Fixed.** Palette indexed modulo its length; test. |
| 12 | Caches fill during bootstrap; index draws kept in memory | R2 | medium | **Fixed.** `no_cache()` inside resampling tasks; `tg.clear_caches()`; draws not stored; noise drawn from seeds. |
| 13 | Edge-test p-value depended on which other pairs were tested | R2 | low | **Fixed.** One seed per pair. |
| 14 | `mrfselect` shim aliased only loaded modules | R2 | low | **Fixed.** Every submodule aliased; test. |
| 15 | `_show_details` not thread-safe; `spawn_seeds` mutated user SeedSequence; `n_jobs=0` silently 1 | R2 | low | **Fixed.** Context variable; copy; error. |
| 16 | `tg.communities` was a module | R3 | low | **Fixed.** `tg.communities(...)` is the function; the module is `tangara.community`. |
| 17 | Community numbering inconsistent (0-based vs C1) | R3 | low | **Fixed.** C1… everywhere (largest first). |
| 18 | `details=True` printed the same text for graph, bootstrap, communities | R3 | low | **Fixed.** Neighbourhoods; Jaccard quantiles and all edge supports; all node roles. |
| 19 | Default c = 0.5 not flagged as untuned | R3 | low | **Fixed.** Warning in the graph report. |
| 20 | Stale application outputs | R4 | medium | **Fixed.** All applications regenerated after the fixes; the birds dependence change went from 26/26 changed edges to none among the 13 testable ones (12/26 after the first fix, before sparse log odds ratios were excluded). |
| 21 | Category codes alphabetical in `prepare` | R3 | low | **Documented.** Ordered `pd.Categorical` controls the codes. |
| 22 | Top-level `scan_graph_change`/`test_graph_change` lack `n_jobs` | R2 | low | **Open** (their permutation loops are cheap). |
| 23 | A top-level fit still hashes the data once per node | stage 2 | low | **Open.** |
| 24 | CVD: non-adjacent slots (1/7, 6/8) close under deuteranopia | R3 | low | **Documented.** The palette is validated for neighbouring slots; scatter plots should use ≤ 3 groups. |

## Ideas collected (roadmap)

Statistics
- Rolling interaction λ(t) with block-bootstrap ribbons, and change-point localisation of λ before testing (R1, R3).
- Placebo calibration of `test_dependence_change` by circular shifts of the split (R4).
- Linear-by-linear / 1-df Potts interaction for ordinal states: more power, one interpretable coupling (R1).
- Joint bootstrap across edges with Romano–Wolf step-down instead of BH (R1).
- Automatic S-sensitivity: second-order neighbourhoods, flag verdicts that flip (R1, R4).
- Degree-corrected stochastic block models for communities; role thresholds from a rewired null (R1).
- A power / sample-size helper for Δλ (R3).

Speed
- Bootstrap as weights in one batched `bincount` (5–20x expected on bootstrap/convergence) (R2).
- Optional numba kernel; incremental tables for forward and global search; sparse tables for large alphabets (R2).
- Golden-hash and benchmark tests in CI (R2).

Usability
- Tutorial notebook "Did the dependence change?" with dated returns (R3).
- Labels end to end (`coding` on the result, labels in tables and plots) (R3).
- `InteractionTest.plot()` heat map; `report(format="markdown"|"latex"|"html")`; a paste-ready methods paragraph (R3).
- `tg.check(X)` guided pipeline with traffic lights (R3).
- Provenance stamp (source hash) on every application output (R4).

# Stage 2: peer ranking and verification of the four v0.5 reviews

All checks were run on the current tree on 2026-12-13, 08:08–08:25. Scratch scripts and outputs are in `/tmp/stage2/`. Total CPU was about 4 minutes. **Note:** `src/tangara/interaction.py` changed again at 08:14 while this review was running. `p_value_source` now uses the bootstrap Wald test for every time series, and the CI is now the normal interval λ ± 1.96·se. Line numbers below refer to the file after that edit.

## 1. Blind ranking

| rank | review | score | assessment |
|---|---|---|---|
| 1 | C | 9.0 | This is the most accurate and deepest review. It checks the log-linear parametrisation by exact enumeration, finds the pseudo-count bias (Neyman–Scott), the missed-neighbour and within-period-mixture leaks, post-selection inflation, the dependent omnibus and the wrongly permuted statistic, and it states the invariance condition more precisely than the code does. Its fixes (MH, the pooled graph, a joint test, the 0/1 null) are the ones v0.5 adopted. |
| 2 | B | 8.5 | It finds the same two critical statistical failures, with an excellent size table, runnable repros and a placebo on the birds data that put the "26/26 changed" headline in doubt. It is less precise than C on mechanisms (some "size > 5%" rows are within Monte Carlo error), but it adds stale outputs, the FX modularity artefact and validation bugs. |
| 3 | D | 7.0 | It is a user-facing review, and it caught real result-changing bugs: date splits crashed, degenerate splits came out as p < 0.001, `test_interaction(u, u)` ran, and the multi-state λ display contradicted the test. The rest is mostly polish, with no depth on calibration. |
| 4 | A | 6.5 | It is an accurate engineering audit: determinism, cache keys, a benchmark, the palette crash, the shim gap and per-pair seeds were all confirmed and are now fixed. But it covers none of the statistical failures, and its headline "none of these change a statistical result" understates what the package needed. |

## 2. Verification of the 10 most consequential claims

| # | claim (reviews) | status | evidence (current code and runs) |
|---|---|---|---|
| 1 | The 0.5 pseudo-count makes λ depend on n, so unequal periods inflate size (B-C1, C-2) | **PARTIALLY-FIXED** | `PSEUDO` is gone, and λ is now Mantel–Haenszel (`interaction.py:165-190`). **Run (a)**: 8-node double star, J = 0.5 (true λ = 1), iid rows, true graph, n_boot = 100. At 300/2700 (30 reps) the per-edge rejection is **0.057** (7 edges), x0–x1 is 0/30, Simes is 0.033, and the mean λ of the short period is 0.97 (B measured 0.63 with the old code). At 150/2850 (60 reps) the rate is 0.043. Balanced 1500/1500 gives 0.038. **But** with stronger coupling, 300/2700 gives **0.167 at J = 1.0** and **0.533 at J = 1.5**, against 0.033 for the balanced control at J = 1.5. The cause is the zero-sum fallback `num+0.5, den+0.5` (`:183-184`), which fires in 19/30 of the 300-row samples (MH mean 1.92 vs true 3.0), plus MH small-sample bias (2.25 vs 2.0 at J = 1). See new problem N1. |
| 2 | A pure marginal change leaks into λ when S misses a common neighbour (B-C2, C-1.1) | **CONFIRMED-still-present** (documented limitation) | **Run (b)**: triangle x0–x1–x6, h₆: 0 → 2 in period 2 only, 1500 + 1500 rows, 30 reps. With S missing x6, rejection is **0.167** (λ 2.22 → 1.94). With the true S it is 0.033 (1.63/1.65; true 1.6). The condition is now stated in the report Reading (`:475-485`, "PROVIDED that (i) S contains every neighbour…, (ii) each period is homogeneous, (iii) …") and in the function Notes (`:533-536`). It is **still stated without conditions** in the module docstring (`:38-41`), in `GraphResult.test_dependence_change` (`api.py:481-482`, "Isolates a change of dependence…") and in the CHANGELOG ("Isola a mudança…"). No sensitivity option (an enlarged S) exists. |
| 3 | `test_interaction` permutes the CMI, not the displayed G², and silently falls back to χ² (B-M3, C-3, D-C3) | **CONFIRMED-and-FIXED** | `_perm_test_g2` permutes the homogeneous-association G² (`:113-126`, `:398`). The displayed statistic is the permuted one (`:311`). When the permutation is unavailable a note is printed and the decision uses the bootstrap Wald test (`:400-404`, `:287-295`). A quick size check (6-cycle non-edge, uf = 0.3, 40 reps, decision = Wald) gives **0/40 at n = 1000** and 0.075 at n = 150 (χ²: 0.10 and 0.25). The decision is valid but possibly very conservative. |
| 4 | The default adjacency is the union of per-period graphs, so edge selection inflates size (C-4) | **CONFIRMED-and-FIXED** | The default is `fit_graph(df)` on the pooled rows (`:549-551`), with the reason given in the docstring (`:523-525`). Not re-simulated. The pooled fit is untuned (c = 0.5), which makes claim 2 more likely. |
| 5 | The block length is estimated on the pooled, non-stationary series (B-M2, C-7) | **CONFIRMED-and-FIXED** | The code takes the maximum of the per-period Politis–White lengths (`:567`). Check with a field shift of 1.5 on all nodes, uf = 0.3, 5 reps: pooled lengths 102–110, per-period lengths (now used) 34–59. |
| 6 | The omnibus test sums dependent edge Wald statistics (C-5) | **CONFIRMED-and-FIXED** | The global test is now Simes, computed as the minimum BH q (`:617-619`). The sum is shown only with `details=True` and is labelled "not a test" (`:454`). Simes rejected at 0.033 in every null run above. Its validity rests on PRDS, which the Reading states. |
| 7 | The weighted modularity null does not preserve strengths, and the roles are not Guimerà–Amaral (B-M4, C-6) | **CONFIRMED-and-FIXED** (small residue) | `Communities.test` now works on the 0/1 graph (`community.py:312-342`). The seven G–A roles are in place (`:168-174`), and the module docstring notes the 8-node minimum for hubs (`:32-35`). Residue: swap failures are still swallowed (`:190-193`), so a graph with fewer than 4 nodes, or a failed swap, returns the observed graph as a "null" draw. The z-score uses strengths rather than degrees. |
| 8 | Date splits crash, degenerate splits come out significant, `u == v` runs (D-C1/C2/C5, B-m3) | **CONFIRMED-and-FIXED** | `split="2019-06-01"` and `pd.Timestamp` now work for `test_dependence_change` and `test_change` (516/2484 rows). `split=5` and `split=1.0` raise "each side needs at least 30 rows". `test_interaction(X, 'Gil', 'Gil')` raises. |
| 9 | Plotting crashes after `use_birds(<5-colour species>)` (A-M1) | **CONFIRMED-and-FIXED** | The palette is indexed modulo its length (`plotting.py:315, 586, 677, 704, 771, 977`). With `use_birds("tucano_toco")` (5 colours), a unit-graph plot with 9 categories and a community plot both run. |
| 10 | Caches thrash under resampling and memory grows with n × n_boot (A-M3, A-M2) | **PARTIALLY-FIXED** | `no_cache()` is entered *inside* each task (`inference.py:285, 358`; `change.py:202`), so it also holds in loky workers. Cache sizes are (12, 1) both before and after `bootstrap(10)`. The bootstrap `extra` no longer stores the index draws (keys: `graphs`). What remains: a top-level fit still hashes X₋ᵢ for every node (`selection.py:112-117`), and `no_cache` is a process-global flag, so it is not thread-safe. |

Other quick checks outside the top 10:
- **Edge-test seeds: fixed.** Each pair gets its own seed (`inference.py:567-569`), and p-values are identical for `pairs="edges"` and `"all"` (15 pairs).
- **Shim: fixed.** `mrfselect.simulation is tangara.simulation` is now True. Side effect: `import mrfselect` eagerly imports every submodule (about 1 s) and swallows import errors.
- **Stale application outputs (B-M5): partly fixed.**
  - The dependence-change outputs were regenerated on 2026-12-13 at 08:08–08:12. Birds now reports **12/26** changed edges (it was 26/26), and FX reports 6/14.
  - `birds_traits/04_interaction.txt`, `05_communities.txt` and `california_communities/06_*` are still dated 2026-12-12 22:38–22:41. The regeneration may still be running.

## 3. Problems none of the four reviews raised

- **N1 (major): the MH zero-sum fallback and small-sample bias bring size inflation back for strong edges in short periods.**
  - When Σ n₁₀n₀₁/t or Σ n₁₁n₀₀/t is 0, both sums get +0.5 (`interaction.py:183-184`). λ is then capped at about log(2·num), which depends on n. The bootstrap replicates of a short period hit the cap often, which distorts V.
  - Result at 300 vs 2700 rows, same law: size **0.17 at λ = 2** and **0.53 at λ = 3**. FX EUR–DKK (λ ≈ 5–7) and the strong birds edges fall in this regime.
  - The 30-row minimum does not protect against it, and `test_unequal_periods_do_not_bias_lambda` (6 reps, J = 0.8, |S| = 2) cannot detect it.
  - *Fix:*
    - Mark an edge "not estimable" in a period when the discordant or concordant MH mass is below about 5–10 effective counts, instead of adding 0.5.
      - Add the label-permutation (placebo) calibration that B proposed.
    - Add a regression test with λ ≥ 2 and a 10 % period.
- **N2: `random_state=np.random.SeedSequence(...)` raises `TypeError` in `test_dependence_change`** (`:570`). This is inconsistent with `spawn_seeds`, which accepts it. A `Generator` passed in is consumed. The per-pair seed uses `(i, j)` in the order given, so passing `("x1", "x0")` changes that edge's p-value.
- **N3: the interaction defaults changed without validation.**
  - The 08:14 edit makes the bootstrap Wald test the decision for every time series, even when the G² permutation is available ("the permutation was somewhat liberal").
  - In the run above the permutation rejected 0/17 and the Wald test 0/40 at n = 1000. The decision may now be strongly conservative.
  - The normal CI uses the same bootstrap V. Under the N1 regime that V is distorted, and the normal interval can extend past plausible values.
  - A power and coverage check is needed before release.
- **N4: there is no tool for the documented limitation.** The report correctly says that S must contain every neighbour, but the default S comes from an *untuned* pooled graph (c = 0.5), and there is no `conditioning="blanket+2"`/`"all"` sensitivity rerun. Users get the warning without a way to check it. The report title "marginals held fixed" also remains unconditional.
- **N5: the documentation is not in step with the code.** The module docstring, the `GraphResult` method docstring and the CHANGELOG still promise unconditional isolation (claim 2). The CHANGELOG omits MH, Simes and the pooled default.

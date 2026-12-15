# Stage 2: anonymous peer ranking of the four `mrfselect` v0.4 reviews

*Stage-2 reviewer. Inputs: `/tmp/council/review_{A,B,C,D}.md` (the key file was not opened). Code: `src/mrfselect` in the tree as of about 17:10 on 2026-12-12, read-only. Scratch scripts and outputs: `/tmp/council/work/` (`v_change.py`, `v_scanpost.py`, `v_boot.py`, `v_fx.py`, `v_fx2.py`, `v_sel.py`, `v_misc.py`, plus `*.out`). Every run took under 65 s.*

The reviews were judged as written. Each verification below says whether the claim held at the time of the review and whether it still holds now.

---

## 1. Ranking (most to least useful)

| Rank | Review | Score | One-line verdict |
|---|---|---|---|
| 1 | **B**, mathematical statistician | 9/10 | Found the problems that matter most for the scientific conclusions. Each one comes with a small simulation, and every claim I checked held up. |
| 2 | **D**, red team / reproducibility | 8.5/10 | Best calibration evidence: a 20-row size and power table, with MC s.e. It found the bootstrap bias and the NaN-to-floor p-values. Accurate and nuanced. |
| 3 | **C**, software engineer | 7.5/10 | Found the release blocker (import fails on Python 3.9-3.11) and several silent-wrong-answer bugs, each with a repro and a one-line fix. Weaker on the statistics. |
| 4 | **A**, applied researcher | 6.5/10 | Broadest, and the only review that covers the user's path, the figures and the domain. It found the NaN-to-top-state bug. But two of its technical statements are wrong, and the developer implemented one of them. |

**B (1st).** B identified the two weaknesses that invalidate published conclusions, and backed each with a small simulation:
- window-graph change tests under persistent dependence;
- inference after selection, both for the scan and for the edge tests.

B also showed that the FX basket demeaning creates edges (a collider argument plus a simulation). Its finding 3, that H0 concerns *estimated* graphs, is the conceptual point the whole change module needed. B also:
- checked the algebra it did not dispute (W_k identity, Moran, assortativity, the penalty against eq. 6), so its "correct" list is useful too;
- stated Theorem 1 correctly, which I checked against the paper;
- found the E(k) circularity, which still holds;
- found the √w feature-weighting error.

B gives fewer software details than C, and its finding 6 (FX blocks too short) points toward longer with-replacement blocks, which D's result shows would make the bootstrap worse (see §4). These are minor flaws.

**D (2nd).** D gives the most reliable calibration evidence: exchangeable nulls hold their level, and so do chain windows with gap = 0. D isolated the real failure mode, slow latent variation, instead of plain serial dependence. D1 (the block bootstrap is pessimistic, and the iid bootstrap is closer to the truth) contradicted the package's own documentation. It was correct, and it changed the default. D2 (NaN gives the most significant p-value) and D3 (low-level functions skip the recoding) are both real silent errors. D ranks below B only because its findings are narrower: it gives little on the FX and birds conclusions, and it does not discuss marginal shifts or the E(k) circularity.

**C (3rd).** C found:
- the import SyntaxError on Python 3.9-3.11, which I confirmed;
- the relabelling dependence (confirmed);
- the adjacency-order mismatch in `edge_permutation_test`;
- integer labels in `test_change`;
- Moran's I on an undefined statistic;
- the Gower metric mismatch;
- the wrong Holm-warning condition.

These are concrete, reproducible and cheap to fix, and nearly all are fixed now. The performance findings (start graph, Mantel re-ranking) are real. The test-gap list is a good checklist. C offers little on whether the inference is valid, which is where the most consequential problems are.

**A (4th).** A is valuable for what only it covers:
- discretize turning NaN into the top state (critical, confirmed, now fixed);
- the HWI = 100·Kipps/Wing identity;
- the closed FX basket, pegs and stale Asian quotes;
- California censoring;
- stale fast-mode outputs;
- boilerplate "Reading" notes;
- broken docs entry points;
- a careful figure-by-figure critique.

Two statements are wrong:
- **Theorem 1 "also needs ... positivity" is false.** The paper replaces positivity with the Markov intersection property, and B is right.
- **Fix 12(a), the "leave-one-out basket", is a mathematical no-op.** x_i − (S − x_i)/(p−1) = p/(p−1)·(x_i − S/p). The LOO relative returns are a fixed multiple of the closed-basket ones, still sum to zero, and give *identical* tertile codes (verified in `v_fx.py`). The developer adopted this fix (see §3).

Much of the rest of A is about stale outputs and docs rather than code.

---

## 2. Verification of the 8 most consequential claims

| # | Claim (reviewers) | Verdict as written | Evidence | Still holds now? |
|---|---|---|---|---|
| 1 | `import mrfselect` fails on Python 3.9-3.11 (PEP 701 f-string) (C1) | **CONFIRMED** | C's exact f-string raises `SyntaxError` under `python3.11` and runs under 3.12 (`fstr.py`). | **Fixed.** `plotting.py:832` now builds `ptxt` first. A real `import mrfselect` works under Python 3.11.18 (scratch venv). Every source and test file parses with the 3.9 grammar (`ast` with `feature_version=(3,9)`). CI matrix: 3.9 / 3.11 / 3.13. `[tool.ruff] target-version` is still unset. |
| 2 | The graph depends on the state numbering: 1-based or gapped codes inflate the alphabet (`max+1`) (C2, D3) | **CONFIRMED** | `infer_n_states = max+1` in `_utils.py:46`. A direct `GlobalGraphEstimator(c=0.5)` gives **15 edges on X and 8 on 3X** (`v_misc.py`). | **Fixed at public entry points.** `_check_coded` remaps to 0..K-1 and is now called by `fit_graph`, `tune_graph`, `graph_samples`, `edge_permutation_test`/`test_edges`, `graph_bootstrap`, `graph_convergence`: X, X+1, 3X and 2X+1 all give 15 edges and the same per-window counts. **Still holds** for the sklearn estimator classes (`GlobalGraphEstimator`, `MRFNeighborhoodSelector`, ...) used directly, and for per-window fits inside `graph_samples` (the alphabet is the window's `max+1`). |
| 3 | `discretize` codes NaN as the highest state (A1) | **CONFIRMED** | `np.searchsorted(edges, nan, side="right")` returns `len(edges)` = top state (`v_misc.py`: 2 for 3 states). | **Fixed.** `missing="raise"` is the default, and `"keep"` (nullable Int64) and `"state"` (extra level) are available. `_check_coded` refuses NaN. |
| 4 | Change tests are anti-conservative when window graphs are serially dependent, and nothing diagnoses it (B1). Refined by D4: only under slow latent variation, not for a plain finite-state chain. | **CONFIRMED** | `v_change.py`: m = 27 window graphs on 16 nodes, with edge propensities AR(1) across windows and no change, R = 200. Exchangeable W rejects 4.5% with iid windows, **34.5% at φ = 0.3 and 95% at φ = 0.6**. The exchangeable scan rejects 6.0% / 45.5% / 98%. | **Partly fixed.** The new `window_dependence` flags dependence in 95% (φ = 0.3) and 100% (φ = 0.6) of runs, with 5.5% false flags. The cyclic two-sample null brings size down to **5% / 12%**, still above nominal at strong persistence with m = 27. **The scan's cyclic null is broken by construction** (§3.1): its p-value is always ≥ 2/m, so it had **0% power** even under a strong change. |
| 5 | The before/after test attached at the scanned argmax is post-selection (B2, D6) | **CONFIRMED** | The old behaviour, re-created in `v_scanpost.py` (iid window graphs, H0 true, R = 200): scan p < .05 in 3.0% of runs, attached W in **32.5%**, min `p_edge` < .05 in **94%**. | **Fixed.** `scan.test` now has `p_value_w/max/jaccard = NaN`, and `p_edge`/`q_edge` are dropped. The report says "descriptive". |
| 6 | Removing a cross-sectional basket built from the same 16 currencies creates spurious conditional dependence (B4; A12 "closed basket") | **CONFIRMED** | `v_fx2.py` (B's setting): 16 independent t(4) series, n = 7000, FX-like volatilities, demeaned, tertiles, global estimator with c = 1, 8 replicates. **6.4 spurious edges per replicate** (0 without demeaning), 4.0 of them touching the three high-volatility series. 4.4 of the 6.4 are negative, so A's "negative dependence" is mostly right. | **Still holds in principle.** The script now uses a LOO basket, which gives byte-identical codes to the closed basket (row sums of 1e-15; ratio exactly p/(p−1)). The artefact shrank to about **0.5 edges per replicate** (`v_fx.py`) because of the new 60-day devolatilisation, which equalises variances, not because of the LOO basket. The surrogate null calibration B asked for (§6a of the script) is now in place. |
| 7 | Edge tests on edges selected from the same data are anti-conservative (B5, D5, A8) | **CONFIRMED** | `v_sel.py` (B's design): 8 independent 3-state variables, n = 400, c = 0.1, `conditional`, R = 50. Of 934 selected (all false) edges, **11.9%** have p_edge < .05. With `split="random"`, 3.7% of 814 do. | **Mitigated.** `GraphResult.test_edges(split=True/"random")` exists and is calibrated, and the report warns about post-selection when `split=False`. The FX script uses `split=True`. **The default is still `split=False`.** |
| 8 | The block bootstrap (with replacement) is strongly pessimistic, contrary to the docs (D1; A10 saw the symptom) | **CONFIRMED** | `v_boot.py`, social example, c = 0.5. Fresh series: mean J(truth) **0.975**, 15.4 edges. `stationary` bootstrap: **0.761, 19.9 edges** (4.5 spurious). `iid`: 0.915, 16.5 edges. | **Fixed.** The new default `scheme="subsample"` gives **0.975, 15.4 edges**, matching fresh-sample variability. **Leftovers:** `applications/fx_currencies.py` still calls `bootstrap(scheme="stationary")`. The `inference.py` module docstring (lines 18-20) and `guide/temporal.md:44` still say the iid bootstrap is optimistic and blocks are the fix. |

**Other spot checks (shorter):**

| Claim | Verdict as written | Now |
|---|---|---|
| C3: `edge_permutation_test` tests the wrong pairs when the adjacency order differs from X | Confirmed by code reading of the old logic | Fixed. The data are reordered to `adjacency.index` (`inference.py:477-484`). |
| C15: the Holm-floor warning used the wrong condition; A8: the warning was missing in the outputs | Confirmed | Fixed. The condition is `2/(n_perm+1)·n_tests > alpha`, in both the function and the report. |
| C4: `test_change` reads an integer label as a position | Confirmed | Fixed. `test_change(2300, labels=2000..2599)` splits 3/3. |
| C5/D2: Moran/Mantel return the floor p when the statistic is NaN | Confirmed | Fixed. Mantel and Moran raise on NaN input, an empty graph gives `p = nan`, and homophily refuses missing labels (also D7). |
| B7: the metric is chosen by E(k), which is Euclidean in Z, so the choice is circular | Confirmed by code reading | **Still holds.** `units.py:668` uses `idxmin` across metrics. |
| B11: `compare_distance` uses Euclidean for Mahalanobis | Confirmed | **Still holds** (`units.py:472`). |
| B12: the feature bootstrap is wrong for Manhattan and a no-op for Mahalanobis | Confirmed | **Partly fixed.** Manhattan is now correct (duplicated columns give integer weights, and neighbours change: 42% identical with weights 3,1,1,1). Mahalanobis neighbours are still **100% identical** under duplication (the pinv whitening undoes it), so the "bootstrap" only drops features. The code comment claiming equivalence "including Mahalanobis" is wrong. |
| B9: theory page misstates Theorem 1 | Confirmed against the paper: λ_n = c log n with any c > 0; intersection property, positivity explicitly unnecessary; stationarity also stated as unnecessary | Fixed in `theory.md`. |
| C7: the global estimator's start graph enumerates every subset | Confirmed by code reading | **Still holds.** `graph.py` initialises with the full `MRFNeighborhoodSelector(k_max=max_degree)`. The same c is reused for the node-wise init, so B9's comparability point also stands. |

---

## 3. Important problems that no reviewer mentioned

1. **The cyclic null of `scan_graph_change` can never reject at 5% unless m ≥ 40 windows. This is new code, and it affects the FX conclusion.** Rotating the window sequence by s = k̂ turns (F[:k̂], F[k̂:]) into (F[k̂:], F[:k̂]). Its profile at split m − k̂ equals T(k̂) exactly, because T is symmetric in the two segments. So the null always contains t_obs, and p ≥ 2/m for **any** data.
   - The simulation never went below 2/27 = 0.074 and had 0% power under a strong change.
   - The FX output (`07_change_scan.txt`, m = 23) shows "p-value, cyclic null 0.087" = 2/23: the most significant value attainable.
   - With `permutation="auto"`, a scan that detects window dependence switches to a test that cannot reject.
   - The two-sample cyclic null has the same floor when the two segments have equal size (the rotation by m/2 swaps the labels). It is also still about 2.4× nominal at strong persistence (12% at φ = 0.6, m = 27).
   - The report's note "smallest p-value is 1/(n_perm+1)" is wrong.

   *Fix:* use a block permutation or circular block bootstrap of the window sequence with block length L > 1 (many distinct draws), report the true floor, and do not auto-select a null whose floor exceeds α. A further point: the `"auto"` pretest at p < 0.05 decides the null. In FX the pretest p was 0.054, so the exchangeable null was used and gave the "*" (p = 0.048). That choice should be reported as a sensitivity, not made silently.

2. **The adopted "leave-one-out basket" (A's fix 12a) does nothing.** It is a constant multiple of the closed-basket demeaning. The relative returns still sum to zero, and the comment in `fx_currencies.py` ("including the currency itself would force the relative returns to sum to zero") is false. The artefact is now small for other reasons: devolatilisation and the surrogate calibration. If the goal is to avoid the sum constraint, use an external numeraire (B's suggestion) or principal-component residuals with a calibrated null.

3. **Leftovers that contradict the fixes:**
   - The FX bootstrap still uses `scheme="stationary"`, which is known to be pessimistic, so `06_bootstrap.txt` understates stability.
   - Two doc passages still recommend block bootstraps over iid (see claim 8).
   - The Mahalanobis feature bootstrap is still a no-op apart from feature dropping (see B12).
   - Per-window fits in `graph_samples` re-infer the alphabet as the window's `max+1`, so a window that lacks the top state gets a different penalty.

---

## 4. Disagreements between reviewers, and who is right

| Topic | Positions | Who is right |
|---|---|---|
| **Are change tests anti-conservative under dependent windows?** | B: yes (AR edge propensities give 18-61% rejections; FX windows not exchangeable, lag-1 p = 0.0135). D: not for a finite-state Glauber chain, even with gap = 0; yes (18%) when a slow latent factor moves edge detectability. | **Both, in their regimes, and they agree on the mechanism.** Short-memory chain dependence barely correlates successive window graphs. Persistent latent variation (volatility regimes, slow fields) does, and real data like FX have it. My AR(1) run confirms B's magnitude. D's warning that a lag-1 check may miss the latent-field case applies to the new `window_dependence` diagnostic, which is a lag-1 Jaccard contrast. |
| **Block bootstrap: honest, or biased?** | Package docs: iid is optimistic, use blocks. A: the block bootstrap adds spurious edges, so report recovered and extra edges separately (keeps blocks). B6: FX blocks are too *short*. D: blocks with replacement are pessimistic; iid is closer to truth; use subsampling. | **D.** Stationary: 0.761 vs fresh-sample 0.975. Subsample: 0.975. A diagnosed the symptom but not the cause. B6 is right that the dependence lasts longer than the PW block, but lengthening with-replacement blocks would add duplication. Use the subsampling scheme (now the default) with a longer block. |
| **Theorem 1 conditions** | A: also needs stationarity and positivity, unchecked. B: the paper needs the intersection property, not positivity, and any c > 0. | **B**, per arXiv:2311.01999 / SPA 2025, Thm 4: "the positivity assumption is not necessary"; λ_n = c log n with c > 0; the paper also says stationarity is not necessary. A's broader point stands: a marginal ψ-fit does not verify the joint mixing condition. |
| **How to fix the FX basket** | A: leave-one-out basket or PC residuals. B: external numeraire, or calibrate against a simulated demeaning null. | **B.** The LOO basket gives identical codes to the closed basket (§3.2). B's null calibration is what the script now uses to separate real edges from the artefact. |
| **Relabelling invariance of `fit_graph`** | C (16:42): `fit_graph(X+1)` changes the graph. D (17:00): `fit_graph` is invariant; the low-level functions are not. | **Both were right at their time stamps** (the fix landed in between). Now all public functions are invariant; the estimator classes are not. |
| **Holm-floor warning** | A: absent in the outputs. B: fixed. C: still the wrong condition. | **All three, chronologically.** The current condition matches C's fix. |
| **`pairs="all"` as a remedy** | A suggests it (to test non-edges). D: it does not fix selected false edges. | **D**, on the post-selection question. A's use (testing non-edges) is legitimate but separate. The current reading no longer offers it as the fix. |
| **Severity of edge-test post-selection** | A/B: major. D: mitigated by `split=True`. | **D, for the current code**, but the default is still `split=False`. Making `split=True` the default, or at least using it in the quickstart, settles it. |

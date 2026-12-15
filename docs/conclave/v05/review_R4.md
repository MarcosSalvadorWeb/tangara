# Review R4: red team and reproducibility audit of tangara 0.5

**Score: 6/10.** The engineering holds up. Runs are reproducible across processes and `n_jobs`, the caches are keyed on content, and the shim works. But the headline new claim of `test_dependence_change`, "marginals held fixed, so only dependence is tested", fails in two situations I could reproduce: groups of different sizes with many strata, and a conditioning set that misses a common neighbour. The birds application's "26 of 26 edges changed" may partly come from the first of these.

Caveat: `interaction.py`, `community.py` (renamed from `communities.py`), `api.py` and `units.py` were rewritten while I was reviewing them (22:43–22:44). Every finding below was re-checked on the code as it stood at 22:55. Problems that were fixed mid-review are listed at the end. Scratch scripts are in `/tmp/r4/` (`e1b.py`, `e2.py`, `e3.py`, `e4.py`, `bias.py`, `birds_placebo.py`, `edge*.py`, `com.py`, `repro.py`, `cache.py`).

## Critical

### C1. The λ estimate depends on sample size, so the dependence-change test rejects when nothing changed (`interaction.py:58,126-128`)

`_lambda` adds `PSEUDO = 0.5` to every cell of the `K_u × K_v × n_strata` table. When there are many strata, these pseudo-counts are comparable to the data, and λ is pulled towards 0 *by an amount that depends on n*. If two groups have the same distribution but different sizes, they get different λ. The bootstrap cannot see this bias, so the Wald test turns it into "significant changes".

The experiment below uses iid rows (shuffled), one edge with |S| = 6 (64 strata), and H0 exactly true.

```python
# /tmp/r4/e4.py (abridged)
A = star pair: x0-x1, x0-{x2,x3,x4}, x1-{x5,x6,x7}; coupling=0.5 (true lambda = 1.0)
X = tg.simulate_glauber(A, 9000, update_fraction=1.0, coupling=0.5, random_state=s).X.iloc[::3].sample(frac=1)
g = np.where(np.arange(3000) < 300, "small", "large")
tg.test_dependence_change(X, groups=g, adjacency=Ad, edges=[("x0","x1")], n_boot=200, block_size=1)
```

| groups (same law) | Wald size | LR (iid) size | mean λ small / large |
|---|---|---|---|
| 300 / 2700 | **0.417** | 0.117 | 0.63 / 0.96 |
| 150 / 1350 | **0.550** | 0.250 | 0.48 / 0.90 |
| 1500 / 1500 | 0.117 | 0.117 | 0.94 / 0.91 |

I checked the same effect on the real birds data (`/tmp/r4/bias.py`). Random subsamples of the *same* species table of size 6553 and 4353 (the two clade sizes) give rms λ values that differ by up to 0.56. For BeakWidth–BeakDepth the values are 1.93 vs 1.59, while the full data give 2.39. Strata per edge run from 104 to 1632, against 10906 rows.

**Fix.**
- Do not add a constant per cell. Estimate λ from the raw counts by IPF, using only informative strata (strata where both u and v vary). Alternatively, use a Mantel–Haenszel-type pooled log odds ratio, which stays consistent when strata are sparse.
- If smoothing must stay, add a fixed *total* pseudo-mass, the same for every group.
- Add a label-permutation calibration (Idea 1).
- Warn when `0.5·K_u·K_v·n_strata / n_g > 0.1`.

### C2. "A change of the marginals alone leaves the test unaffected" holds only if S contains every common neighbour (`interaction.py:36-40`, report `407-415`, docstring `290-291`)

In the setup below, a triangle x0–x1–x6 is part of a 7-node graph. The adjacency passed in misses x0–x6 and x1–x6. Only the field on x6 changes.

```python
# /tmp/r4/e3.py: field h_6 = (0, 2) in period 2 only
tg.test_dependence_change(X, split=0.5, adjacency=Amiss, edges=[("x0","x1")], n_boot=200)
```

The Wald test rejects in **21.7%** of runs (60 replicates). The collapsed λ moves from 2.16 to 1.88 although no interaction changed. With the correct S the rejection rate is 1.7%. Estimated graphs miss edges routinely (AND rule, `one_se`), so the report's Reading "A significant edge therefore changed its *dependence*" is too strong.

**Fix.**
- State the condition explicitly in the docstring and in the Reading.
- Offer `conditioning="blanket+2"` (add neighbours of neighbours) or `conditioning="all"` as a sensitivity check.
- Report when the test edges' S differs between the per-period graphs.

## Major

### M1. Some sizes stay above 5% for the decision p-values

From the size table below:
- `test_interaction` at n = 80 makes its decision with the bootstrap Wald test and rejects 12.5% of the time; with slow mixing it is 8.7%.
- `test_dependence_change` with no shift rejects 12.5% in one 6-node design and 5.0% in another (pooled about 9%).
- The bootstrap Wald uses the χ² reference even when a period holds only a few blocks: the block length is capped at n/10 *of the pooled series*, so a period of 1000 rows can have about 5 blocks.

**Fix.** Use an F / Hotelling reference with `df2 ≈ (#blocks − d)`, or a studentised bootstrap. Refuse or warn when a period has fewer than about 20 blocks.

### M2. The block length is estimated on the pooled, non-stationary series (`interaction.py:483`, `_default_block` 139-157)

The level shift being tested inflates the Politis–White length. In `e3`, the median block was 28 under H0 and 77 when only one field changed. Power therefore drops exactly when marginals change. **Fix:** estimate the block length inside each period, after centring per period, and take the maximum.

### M3. The permutation p-value is rarely available, and the report mislabels its statistic (`interaction.py:330-337, 248, 335`)

- With the default (largest) block length and |S| = 4, the permutation p-value existed in 46 of 80 replicates for the fast design and in **0 of 80** for the slow design and at n = 80.
- The comment on line 335 claims "CMI ... same ordering as G2 of [uS][vS][uv]". This is false. The CMI is the saturated-vs-[uS][vS] statistic and includes the heterogeneity term.
- The report table prints `self.g2` as the permutation statistic.

**Fix.** Print the CMI as the permutation statistic and correct the comment. Better, permute with the homogeneous G² itself, which is cheap because IPF has a closed form for 2×2 tables.

### M4. The weighted modularity null does not preserve strengths (`community.py:172-189, 306-308, 408`)

`_rewire` keeps degrees but shuffles weights across edges. This breaks the link between strength and degree, so the null is not the "same degrees" null the docstring and report describe. On the FX graph (rebuilt from `results.json`), weighted Q is 0.373 against a null of 0.476 ± 0.05, p = 0.97. Unweighted, Q is 0.554 against 0.558, p = 0.45. The FX report says "random graphs with the same degrees reach 0.48", but the observed Q is *below* chance because of the null, not the data (EUR–DKK carries about half of all weight). **Fix:** use the binary null by default, or a strength-preserving weighted null, for example rewiring edges with their weights attached plus a strength-constrained swap.

### M5. The application outputs are stale and contradict the current code

`fx_currencies/07_dependence_change.txt` (22:35) and `birds_traits/04_*` (22:38) were generated before the 22:43 rewrite:
- FX says "blocks of 2 rows". That was the old median block, which is far too short for FX volatility clustering.
- Both describe the multi-state λ as "first reference-coded entry"; the current code shows the rms.
- Birds 04: 26/26 edges "changed" with groups of 4353 vs 6553. Given C1, this cannot be taken at face value. My placebo, which keeps the same group sizes but assigns labels at random (7 runs, `n_boot = 300`, default block), gives **11.5% per-edge rejections** and 0.29 BH discoveries per run. So the method is also inflated on these data, though not enough to produce 26/26 on its own.
- Birds 04_interaction: the estimates sit at the top edge of their CIs (0.270 ∈ [0.224, 0.295]; 0.371 ∈ [0.324, 0.391]). This fits the bootstrap resamples being shrunk more than the original (1150 strata, pseudo-mass about 8600 against n = 10906).

**Fix:** regenerate the outputs after C1, and add a placebo row to the birds report.

## Minor

- **m1** Empty edge set: `test_dependence_change(...).report()` and `.plot()` raise `KeyError: 'p_value'` (`interaction.py:396-397`). Repro: `tg.test_dependence_change(X, split=.5, adjacency=zero_df).report()`.
- **m2** A numpy adjacency is accepted with no shape or order check (`interaction.py:307, 478`). A 4×4 array for 5 variables passes silently in `test_interaction`, and raises `IndexError` in `test_dependence_change`. Check the shape and require a DataFrame when the order matters.
- **m3** `split=1.0` is read as row 1 (`api.py:132`, `float.is_integer`), so the error message reads "leaves 1 rows before". Reject 0.0 and 1.0 explicitly as fractions.
- **m4** The docstring at `interaction.py:458` still says the block length is "median over the columns"; the code now uses the largest.
- **m5** Communities: isolated nodes count as communities (FX CAD gives "5 communities"). An edgeless graph gives n singletons and the Reading "Q = 0.00 is low" where it should say "no edges". `spectral` with `n_communities > n` raises a raw sklearn error. Negative weights are accepted silently (Louvain is undefined for them).
- **m6** `Communities.stability()` on a Gower `UnitGraph` raises `NotImplementedError` (`units.py:486-487`). Gower is forced whenever a covariate is categorical, which contradicts the docstring ("for a graph between units the covariates are resampled").
- **m7** The comment at `units.py:498-499` is false for Mahalanobis. Duplicating columns leaves the pinv-Mahalanobis distance unchanged (checked numerically), so feature resampling only *drops* features.
- **m8** Packaging: a wheel that ships the top-level packages `tangara` *and* `mrfselect` conflicts with any installed legacy `mrfselect` distribution. In this environment `importlib.metadata.version("mrfselect")` returns 0.1.0 while `mrfselect.__version__` returns 0.5.0.

## What held up

- **Reproducibility.** `repro.py` covers `fit_graph`, `test_dependence_change`, `test_interaction`, `bootstrap`, community `test`/`stability` and `test_edges`. It gave identical hashes in two separate processes and with `n_jobs = 1` vs `2`.
- **Caches.** `_PATH_CACHE` and `_LL_CACHE` are keyed on a blake2b hash of the bytes. Changing X in place and refitting gives the new graph (noise → 0 edges, and back), and `GraphResult` keeps a copy of X.
- **Shim.** `import mrfselect`, `mrfselect.selection`, `mrfselect.diagnostics.mixing`, `isinstance` identity and pickling all work, with one `FutureWarning`.

## Empirical sizes (nominal 5%)

All results are on the current code except where marked *old*.

| experiment | design | R | rejection rate |
|---|---|---|---|
| `test_interaction` non-edge x0–x3, true S | fast mixing, n = 1000 | 80 | χ² 0.075; perm 0.00 (46/80 available); **decision 0.062** |
| same | slow (uf 0.3) | 80 | χ² **0.212**; perm n/a; Wald (decision) **0.087** |
| same | n = 80 | 80 | χ² 0.113; decision (Wald) **0.125** |
| same, *old* code | iid (thin 20), n = 600 | 50 | χ² 0.02; perm 0.02 |
| `dep_change` no shift | 6-cycle, 2 × 1000 | 80 | Wald **0.125**, LR 0.125 |
| same | 7-node, 2 × 1000 | 60 | Wald 0.050, LR 0.067 |
| same | 7-node, slow | 60 | Wald 0.067, LR 0.100 |
| field on u | 6-cycle / 7-node | 80/60 | 0.062 / 0.050 |
| field on S node | 6-cycle | 80 | **0.113** |
| field on S node (x6), slow | 7-node | 60 | 0.067 (LR 0.117) |
| field on all nodes | 6-cycle | 80 | 0.037 |
| Potts K = 3, field on u (df 4) | 6-cycle | 80 | 0.075 (LR 0.113) |
| n = 80 per period, field on S | 6-cycle | 80 | 0.050 |
| S misses x5 (not a common nb), no shift / shift | 6-cycle | 80 | 0.113 / 0.100 |
| **S misses common nb x6, field on x6** | 7-node | 60 | **0.217** |
| **unbalanced groups 300/2700, \|S\| = 6, iid** | 8-node | 60 | **0.417** |
| **unbalanced 150/1350** | 8-node | 60 | **0.550** |
| balanced 1500/1500 | 8-node | 60 | 0.117 |
| birds placebo (random clade labels) | 26 edges | 7 | per-edge **0.115** |

The Monte Carlo SE is about 0.025–0.028. λ-CI coverage (|S| = 6, n = 1500, iid) was 0.92.

## Fixed while I was reviewing (verified on the pre-22:43 code, now guarded)

- NaN in `groups` created a phantom empty group with se = 0, and **every edge had p = 0**.
- `split=0.999` left a 1-row period, again giving p = 0 for every edge.
- `u == v` returned λ = 12.8, p = 1e-182.
- `u` inside S returned G² = 0.
- Position −1 left the variable inside S.

All of these now raise errors (`interaction.py:182-189, 301-312, 426-469`). Please keep regression tests for them.

## Ideas to improve

1. **Built-in placebo calibration** for `test_dependence_change`: `calibrate="permutation"` permutes group labels in blocks, or circularly shifts the split for time series, and recomputes W. This gives a valid p-value even with bias in λ.
2. **Sparse-stratum-robust λ**: a Mantel–Haenszel / conditional-MLE estimator, plus an "effective strata" diagnostic (n per informative stratum) printed in the report.
3. **Block length per period** after detrending, with the number of blocks per period shown in the report and an F-type small-sample reference.
4. **Sensitivity to S**: re-run each edge with S enlarged to the second-order neighbourhood, and flag edges whose verdict flips.
5. **Seeded size regression tests** in `tests/` (about 30 s), for example unbalanced H0 rejection < 0.10 and missed-common-neighbour behaviour documented. These would have caught C1.
6. **Input validation helper** `_align_adjacency(adjacency, names)`: shape, symmetry and name checks, and a numpy array accepted only when `len == p` with a warning about order.
7. **Strength-preserving weighted null** for `Communities.test`, or report the binary test alongside the weighted one.
8. **Report provenance**: stamp each output `.txt` with a hash of the source tree, so stale application outputs (M5) are detectable.

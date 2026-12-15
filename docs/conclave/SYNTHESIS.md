# Review council for mrfselect 0.4 — synthesis (stage 3, chairman)

The council followed the three stages of Karpathy's *llm-council*:

1. **Independent reviews.** Four reviewers with different roles worked without seeing each other:
   - R1, a mathematical statistician;
   - R2, a software engineer;
   - R3, an applied researcher and first-time user;
   - R4, a red team / reproducibility auditor.

   Their reviews are `review_R1.md` … `review_R4.md`.
2. **Anonymous peer ranking.** The four reviews were relabelled A–D in random order. A fifth reviewer ranked them blind and re-checked the eight most consequential claims against the current code (`stage2_peer_ranking.md`).
3. **Synthesis.** This document. It consolidates the findings, records what was changed, and lists what remains open.

## Scores

| reviewer | role | score (stage 1) | stage-2 rank |
|---|---|---|---|
| R1 | mathematical statistician | 5/10 | 1st (9/10) |
| R4 | red team | 6.5/10 | 2nd (8.5/10) |
| R2 | software engineer | 6/10 (≈ 8 after fixes 1–6) | 3rd (7.5/10) |
| R3 | applied user | 6/10 | 4th (6.5/10) |

In stage 2 all eight verified claims were confirmed. The stage-2 reviewer also found three problems that no reviewer had raised:

- the cyclic null of the scan cannot reject with fewer than about 40 windows;
- the "leave-one-out basket" in the FX script was only a rescaled closed basket, so it gave identical codes;
- the FX script still used the pessimistic bootstrap.

All three were fixed.

## Consolidated findings and status

| # | finding | raised by | severity | status in 0.4.0 |
|---|---|---|---|---|
| 1 | Change tests assume exchangeable window graphs; with dependent windows the size inflates (18–61% in R1's and R4's constructions) | R1, R4 | critical | **Mitigated.** `window_dependence` diagnostic, computed within segments so that a real change does not look like dependence. A `block` null (shuffles blocks of consecutive windows) is chosen automatically when dependence is detected. Study S6 in the efficacy report. Report warnings. |
| 2 | The before/after test attached to the scan is post-selection (25–32% rejections under H0) | R1, R4 | major | **Fixed.** The comparison is descriptive: its p-values are removed, and the report says so. |
| 3 | The change tests compare *estimated* graphs, so a shift in the marginals alone can produce a rejection | R1, R3, R4 | major | **Mitigated.** The maximum total-variation distance between group marginals is reported, with a warning above 0.1. FX returns are devolatilised. Bird traits are discretised within each clade. |
| 4 | FX: removing a basket estimated from the same currencies creates edges | R1, R3 | major | **Mitigated.** Null calibration with time-shifted surrogates (spurious edges are counted; real edges are compared with the surrogate CMI). Added an external-numeraire variant (THB+TWD) and a sensitivity table. The script's comment about the leave-one-out basket was corrected. |
| 5 | Edge tests reuse the data that selected the edges | R1, R3, R4 | major | **Mitigated.** `test_edges(split=True / "random")` gives honest tests (5.3% in R4's check) and is used in all applications. The default stays `split=False`; the report labels those results as post-selection. |
| 6 | The temporal check misses volatility clustering | R1 | major | **Fixed.** A Ljung–Box test on \|x − median\| was added. The block length is the larger of the two Politis–White lengths. |
| 7 | Block bootstrap (with replacement) is pessimistic: duplicated blocks make the penalised estimator add edges | R4 | major | **Fixed.** The new default is block subsampling (half the blocks, no replacement). Study S7. Docs corrected. |
| 8 | NaN or undefined inputs give the smallest possible p-value (`mantel_test`, `morans_i`) | R2, R4 | major | **Fixed.** These inputs now raise an error or return NaN. |
| 9 | The graph depends on how states are numbered; low-level functions skip the recoding | R2, R4 | major | **Fixed.** Recoding is done in `fit_graph`, in the low-level functions and in the estimators. |
| 10 | `import` fails on Python 3.9–3.11 | R2 | critical | **Fixed.** |
| 11 | Edge tests mismatch pairs when the adjacency order differs from the columns of X | R2 | major | **Fixed.** |
| 12 | `test_change` reads integer labels as row positions | R2 | major | **Fixed.** |
| 13 | Gower distance is used silently while the report says euclidean; stability is wrong with Gower | R2 | major | **Fixed.** |
| 14 | The global start graph is very slow for large p; Mantel re-ranks the matrix in every permutation | R2 | major | **Fixed.** The start graph uses forward search when p > 12. Mantel ranks once. |
| 15 | Invalid options are accepted silently (`scoring`, `rule_select`, `k ≥ n`, …) | R2 | major | **Fixed.** |
| 16 | The theory page misstates Theorem 4 of Leonardi & Severino ("c large enough", positivity) | R1 | minor | **Fixed.** The page now says any c > 0, under the intersection property. |
| 17 | The feature bootstrap weights are wrong for Manhattan and Mahalanobis | R1 | minor | **Fixed.** Columns are now resampled. |
| 18 | Choosing the distance by reconstruction error is circular; E(k) has a minimum even when there is no structure | R1 | major | **Documented.** The report and the docs say so; stability and external comparisons are used to judge structure. |
| 19 | `discretize` codes NaN as the highest state | R3 | critical | **Fixed.** Added the `missing=` option, `prepare()`, `print_coding()` and a "Preparing your data" chapter. |
| 20 | Birds: the strongest edges are an arithmetic identity (HWI = 100·Kipps/Wing) | R3 | critical | **Fixed.** Kipps was dropped, and a size-corrected ("shape") graph was added. |
| 21 | Outputs were stale or in fast mode; interpretations were written as fixed text | R1, R3 | critical | **Fixed.** Every application was re-run in full. Each output records its run metadata. The readings are computed from the results. |
| 22 | Edges have no sign and no comparable effect size | R3 | major | **Fixed.** CMI and association-sign columns were added, plus `conditional_table(node)` with names, `to_networkx` and `summary_frame`. |
| 23 | Boilerplate or wrong "Reading" notes; the mixing claim was overstated | R3 | major | **Fixed.** The readings depend on the context. The ψ check was renamed and its limits are stated. |
| 24 | The tuned c sits at the edge of the grid without a warning | R3 | major | **Fixed.** The report now warns. |
| 25 | Bootstrap Jaccard mixes up missed and extra edges; the 50% vs 60% thresholds were inconsistent | R3 | major | **Fixed.** |
| 26 | Unreadable figures | R3 | major | **Fixed.** The layout handles components, edge tests are shown as effect-size dot plots, community maps are small multiples, and the temporal panels have labels. |
| 27 | README and documentation entry points were inconsistent | R3 | major | **Fixed.** New English README and a bilingual Sphinx site with a glossary. |
| 28 | The scan's cyclic null cannot reach p < 0.05 with fewer than about 40 windows | stage 2 | major | **Fixed.** The default is now `block`, and `cyclic` is documented as coarse. |

## Open items (not done in 0.4.0)

- **Phylogenetic analysis of the birds.** This means phylogenetically structured permutations or contrasts on the BirdTree consensus tree. Taxonomy is used as a proxy, and this is stated.
- **Confounder adjustment.** A first-class `adjust_for=` option is still missing (the FX and birds applications do it by hand).
- **Baseline comparison.** There is no comparison with Gaussian graphical models (glasso or nonparanormal) on the undiscretised data.
- **Speed and progress.** Progress bars and `n_jobs` are missing in `fit_graph`, `bootstrap` and the permutation tests.
- **Executed documentation.** Building the documentation with executed notebooks (myst-nb or sphinx-gallery) would keep outputs from ever going stale.
- **`split=True` as the default for edge tests.** Not made the default, to keep backward compatibility; the report flags post-selection tests instead.
- **Diagnostic power.** The window-dependence diagnostic has limited power with few windows. When the result matters, compare the exchangeable and block p-values; both are printed.

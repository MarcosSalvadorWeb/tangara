"""Write the method reference pages of the site (one page per function or test, same layout).

    python docs/site/make_method_pages.py

Every page has: signature, what it computes (exact formula), how the package computes or approximates it
(defaults), why it is a good method (theory or simulation evidence), when it fails, the output and the
four-panel figure, and links to the API and to the methods manual (PDF, Portuguese).
"""

from pathlib import Path

OUT = Path(__file__).parent / "source" / "en" / "methods"
OUT.mkdir(parents=True, exist_ok=True)
G = "../../_static/generated"


def box(kind, title, body):
    return f'<div class="{kind}-box"><div class="box-title">{title}</div>\n\n{body.strip()}\n\n</div>\n'


PAGES = [
    dict(slug="fit_graph", title="Graph estimation", api="tangara.fit_graph",
         sig="tg.fit_graph(X, method='global', c=None, tune=False, max_degree=4, adjust_for=None, random_state=0)",
         lead="Estimates the Markov graph of a multivariate discrete series: an edge $u - v$ means that $u$ and $v$ "
              "are dependent given all the other variables.",
         what=r"""
The **global penalised pseudo-likelihood estimator** (Leonardi & Severino, 2023):

$$\hat G=\arg\max_G\Big\{\sum_{v}\sum_{t}\log\hat p\big(X^v_t\mid X^{N_G(v)}_t\big)-c\log n\sum_v|A_{N_G(v)}|\Big\},$$

with $\hat p(a\mid w)=N_n(a,w)/N_n(w)$ the empirical conditional probability and $|A_W|=\prod_{u\in W}K_u$ the
number of configurations of the neighbours. The penalty counts the free conditional probabilities.
""",
         how=r"""
* Search: start from the node-wise OR graph, then toggle the edge with the largest gain until no toggle
  improves the criterion (a local maximum). `search="annealing"` adds simulated annealing; `"exhaustive"`
  checks every graph for $p\le6$.
* Only the two endpoint terms change at each toggle; node log-likelihoods are cached (they do not depend on
  $c$), so tuning many values of $c$ costs about one fit.
* Edge measures: **LL drop** (pseudo-log-likelihood lost when the edge is removed), **CMI** (conditional mutual
  information in nats, comparable across data sets) and **assoc.** (conditional rank correlation, sign of the
  association for ordered states).
* Defaults: $c=0.5$, `max_degree=4`; the report warns when $c$ was not tuned.
""",
         why=r"""
The likelihood term grows like $n$ times the information lost by omitting a true neighbour, the penalty only
like $\log n$; a false neighbour gains at most a $\log\log n$ fluctuation under $\psi$-mixing. Hence
(Theorem 4 of Leonardi & Severino) $\hat G = G$ for all large $n$, almost surely, **for any $c>0$ and without
independence between rows** — which is why it is the default for time series. In the simulations the exact
graph is recovered with probability increasing in $n$ in all examples.
""",
         caveat=r"""
The theorem covers the *global* maximiser with a common alphabet, free degree and fixed $c$. The package
searches locally, caps the degree and may choose $c$ from the data; the guarantee applies when the search
reaches the global maximum, the true degree is at most `max_degree` and $c$ is fixed.
""",
         output="graph_social.txt", figure="graph_social_diag.png",
         figcap="`result.plot()`: (a) graph with true edges, (b) adjacency coloured by CMI, (c) edge effect sizes, "
                "(d) cross-validation curve of the penalty."),
    dict(slug="tuning", title="Penalty selection by cross-validation", api="tangara.tune_graph",
         sig="tg.fit_graph(X, tune=True, grid=None, cv='temporal', rule_select='best')",
         lead="Chooses the penalty constant $c$ by out-of-sample pseudo-likelihood.",
         what=r"""
For every $c$ in a logarithmic grid and every fold $(\mathcal T,\mathcal V)$:

$$\ell(c)=\frac1{|\mathcal V|}\sum_{t\in\mathcal V}\sum_v\log\tilde p_{\mathcal T}\big(X^v_t\mid X^{\hat N_c(v)}_t\big),$$

the graph $\hat G_c$ and the Laplace-smoothed conditionals $\tilde p$ being estimated on the training part.
""",
         how=r"""
* Folds: expanding-window temporal folds with a gap of 10 rows between training and validation (time series)
  or random folds (independent rows).
* Rules: `"best"` (largest mean, default), `"one_se"` (sparsest graph within one standard error),
  `"elbow"`. A warning is printed when the chosen value is at the edge of the grid.
* Folds run in parallel (`n_jobs`); the neighbourhood paths are shared between values of $c$.
""",
         why=r"""
In finite samples the $c$ that recovers the graph depends on the serial dependence (about 0.5–1 for the
social example, 2 for the slowly mixing EEG-like example). Prediction of held-out rows does not need the true
graph, and the temporal folds respect the time order.
""",
         caveat=r"""
With $\hat c$ chosen from the data the consistency theorem no longer applies directly; no result covers the
graph with $\hat c$. Validate the graph (bootstrap, edge tests) instead of trusting the tuning alone.
""",
         figure="graph_social_tuning.png", figcap="Cross-validation curve: held-out pseudo-log-likelihood per row "
                                                   "against $c$ (log scale), with the number of edges."),
    dict(slug="adjust_for", title="Covariate adjustment", api="tangara.fit_graph",
         sig="tg.fit_graph(X, adjust_for=['trend', 'weekday', market_series], adjust_states=3)",
         lead="Removes the dependence created by common causes (a trend, the day of the week, a market factor, the "
              "phase of a match) without making them nodes of the graph.",
         what=r"""
With $\zeta_t$ the code of the observed combination of the discretised covariates ($K_\zeta$ strata), every node
conditions on them:

$$\hat G_Z=\arg\max_G\Big\{\sum_v\sum_t\log\hat p\big(X^v_t\mid X^{N(v)}_t,\zeta_t\big)-c\log n\,K_\zeta\sum_v|A_{N(v)}|\Big\}.$$

An edge then means dependence **beyond** the covariates.
""",
         how=r"""
* Accepts column names of `X` (removed from the nodes), calendar shortcuts (`"trend"` = $K$ consecutive periods,
  `"weekday"`, `"weekend"`, `"month"`, `"quarter"`, `"hour"`, `"year"` from a date index) and Series/DataFrames.
* Standardised coding: numeric covariates with many values become `adjust_states=3` quantile bins.
* The covariates travel through every resample (bootstrap, windows, split tests) as a hidden column, and every
  follow-up test (`test_edges`, `test_interaction`, `test_dependence_change`) adds them to its conditioning set.
""",
         why=r"""
It is the global criterion applied to the conditional process; multiplying the penalty by $K_\zeta$ keeps it equal
to the number of free conditionals. In the S12 study (a hidden persistent regime shifting all nodes of a
6-cycle) the unadjusted graph had 1.1 false edges on average and the interaction test of a non-edge rejected
29%; with `adjust_for` there were no false edges and the rejection fell to 6%.
""",
         caveat=r"""
Adjust only for **external common causes**. Adjusting for a consequence of the variables (a mediator or a common
effect) creates dependence instead of removing it. Each covariate stratum splits the data: many covariates with
few rows cost power. Available for `method="global"`.
""",
         output="adjust_market.txt", figure="adjust_compare.png",
         figcap="A market factor drives A, B and C: without adjustment they look connected; with "
                "`adjust_for='market'` only the direct edge D – E remains."),
    dict(slug="check_data", title="Data check, coding and state labels", api="tangara.check_data",
         sig="tg.check_data(data); X, coding = tg.prepare(data, n_states=3, missing='drop')",
         lead="Checks that a table is ready for the estimators, codes it, and keeps the meaning of every state.",
         what=r"""
`check_data` classifies every column (integer states, text, categorical, boolean, continuous, identifier/free
text, constant), counts distinct values, missing values and rare states (<5), and gives a verdict: **ok**,
**needs preparation** or **unusable** (fewer than 2 usable variables or 30 rows). `prepare` codes numeric
columns with more than `n_states` values into quantile bins and text/categories into codes (alphabetical, or
the order of an ordered `pd.Categorical`).
""",
         how=r"""
* The meaning of every code (category, original value or bin such as `[0.02, 2.74]`) is kept in
  `result.state_labels` and shown in every table, figure and export.
* Error messages say which column has which problem and give the command that fixes it.
* `tg.input_format()` prints the expected layout with an example.
""",
         why=r"""
The estimators treat states as labels, so relabelling to $0,\dots,K-1$ changes nothing but avoids unused codes
inflating the penalty. Quantile bins give equally frequent states, which maximises the information per state and
avoids empty strata.
""",
         caveat=r"""
Discretising a continuous variable can destroy conditional independences and create higher-order interactions:
the graph is the graph of the **coded** vector. Repeat the analysis with 2 and 4 states and compare.
""",
         output="check_data.txt"),
    dict(slug="check_mixing", title="Serial dependence and mixing", api="tangara.check_mixing",
         sig="tg.check_mixing(X); tg.analyze_temporal(X); tg.block_lengths(X)",
         lead="Are the rows dependent, does the dependence fade fast enough, and which block lengths should the "
              "resampling tools use?",
         what=r"""
Per variable: lag-1 autocorrelation; Ljung–Box $Q=n(n+2)\sum_{h\le L}\hat\rho(h)^2/(n-h)$ on the codes and on
$|x-\mathrm{med}(x)|$ (volatility clustering); the empirical $\psi$-mixing coefficient
$\hat\psi(\ell)=\max_{a,b}|\hat P(X_t=a,X_{t+\ell}=b)/(\hat P(a)\hat P(b))-1|$ with a permutation noise floor and a
geometric fit $C\rho^\ell$ (half-life $\log 2/(-\log\rho)$); the Politis–White block length (with the
Patton–Politis–White correction).
""",
         how=r"""
* Verdict per variable: **independent** (neither Ljung–Box rejects at $\alpha/2$), **short memory** ($\psi$
  half-life ≤ 5 rows and block ≤ n/50), **slow mixing** (otherwise, or $\psi$ not decaying).
* Default blocks (`tg.block_lengths`): graph bootstrap = median stationary-bootstrap length; edge, interaction and
  dependence-change tests = the largest circular-bootstrap length over the codes and $|x-\mathrm{med}|$, capped at
  n/10 (conservative).
""",
         why=r"""
Serial dependence does not invalidate the estimator, but it invalidates resampling that treats rows as
exchangeable: permutation tests without blocks rejected a true null hypothesis in up to 82% of the simulations.
Too short blocks make tests liberal; too long blocks only cost some power, hence the conservative rule.
""",
         caveat=r"""
A decaying marginal $\hat\psi$ does not *prove* the mixing condition, which is about the joint process; a
non-decaying one is evidence against it.
""",
         output="mixing_stocks.txt", figure="mixing_stocks.png",
         figcap="`check_mixing(X).plot()`: (a) autocorrelation, (b) $\\psi(\\ell)$ with the geometric fit, (c) block "
                "length per variable with the rule of each tool, (d) Ljung–Box tests."),
    dict(slug="bootstrap", title="Bootstrap concordance", api="tangara.GraphResult.bootstrap",
         sig="result.bootstrap(n_boot=200, scheme='subsample', block_size=None, n_jobs=None)",
         lead="How stable is the estimated graph under resampling?",
         what=r"""
For $b=1,\dots,B$ the graph is re-estimated on a resample and compared with the full-data graph by the Jaccard
index $J=|E\cap E^*_b|/|E\cup E^*_b|$; the edge frequencies $\bar g_{ij}$ give the stable graph
$\{ij:\bar g_{ij}\ge 0.6\}$.
""",
         how=r"""
Schemes: `"subsample"` (half of the blocks without replacement, default), `"stationary"`, `"mbb"`, `"cbb"`,
`"iid"`, `"cluster"` (groups). Parallel with per-replicate seeds; covariates of `adjust_for` follow the rows.
""",
         why=r"""
Block subsampling (Politis, Romano & Wolf, 1999) is valid under weak mixing conditions even where the bootstrap
with replacement fails (model selection is not a smooth function of the data). The Jaccard index separates lost
reference edges from extra edges and is comparable across graph sizes.
""",
         caveat="With slow mixing, half-length subsamples are pessimistic (lower Jaccard than fresh samples of the "
                "same size).",
         output="bootstrap_social.txt", figure="bootstrap_social.png",
         figcap="(a) Jaccard distribution, (b) Monte Carlo convergence, (c) edge selection frequencies, (d) stable "
                "graph."),
    dict(slug="convergence", title="Convergence curve", api="tangara.GraphResult.convergence_curve",
         sig="result.convergence_curve(sizes=None, n_rep=20, sampling='window')",
         lead="Has the graph stabilised, or would more data change it?",
         what=r"""
For growing sub-sample sizes $m$, the graph is re-estimated on `n_rep` windows (or random subsets) of $m$ rows,
and the mean Jaccard with the full-data graph, the number of edges and the Hamming distance are recorded.
""",
         how="Sizes default to a geometric grid up to $0.9n$. Parallel; results do not depend on `n_jobs`.",
         why=r"""
A consistent estimator gives a curve that rises to 1; a curve still rising at the largest $m$ says the sample is
too small for a stable graph. The efficacy report turns this into a practical guide of sample sizes.
""",
         figure="convergence_social.png",
         figcap="(a) Jaccard with the full-data graph, (b) number of edges, (c) Hamming distance, (d) replicate "
                "spread, against $m$."),
    dict(slug="test_edges", title="Edge permutation tests", api="tangara.GraphResult.test_edges",
         sig="result.test_edges(n_perm=999, method='block_conditional', split=False)",
         lead="Is each edge significant?",
         what=r"""
For the edge $u-v$ and $S=N(v)\setminus\{u\}$, $T=\hat I(X^u;X^v\mid X^S)$. Under $H_0:X^u\perp X^v\mid X^S$, $X^u$
is permuted within the strata of $X^S$ and $p=(1+\#\{T^*\ge T\})/(B+1)$. The two directions are combined by
Bonferroni, and the edges by Holm and Benjamini–Hochberg.
""",
         how=r"""
* `"block_conditional"` (default) permutes blocks of consecutive members of the same stratum (block length
  from `tg.block_lengths`); `"shift_conditional"` uses circular shifts; `"conditional"` and `"crt"` are for
  independent rows.
* `split=True` estimates the graph on the first half and tests it on the second (honest p-values).
* All permutations of a batch are counted in one contingency table.
""",
         why=r"""
For independent rows the within-strata permutation is **exact**: it keeps the joint laws of $(X^u,X^S)$ and
$(X^v,X^S)$ and breaks only the conditional dependence; the $+1$ makes the p-value valid (Phipson & Smyth,
2010). For time series the block version is an approximation calibrated by simulation.
""",
         caveat="Edges selected and tested on the same data give optimistic p-values; use `split=True`.",
         output="edge_tests_social.txt", figure="edge_tests_social.png",
         figcap="(a) effect sizes and significance, (b) p-values against uniform, (c) effect size vs p-value, (d) "
                "agreement of the two directions."),
    dict(slug="test_interaction", title="Interaction test", api="tangara.test_interaction",
         sig="result.test_interaction(u, v, conditioning=None, n_perm=999, n_boot=200, block_size=None)",
         lead="How strong is the dependence carried by one edge, and is it significant?",
         what=r"""
The homogeneous-association model $[uS][vS][uv]$:
$\log P(u=a,v=b\mid S=s)=\alpha_s(a)+\beta_s(b)+\lambda(a,b)+\kappa_s$, $\lambda(0,\cdot)=\lambda(\cdot,0)=0$.
$\lambda(a,b)$ is a conditional log odds ratio, equal in every stratum. In a pairwise MRF
$\lambda(a,b)=\phi_{uv}(a,b)-\phi_{uv}(a,0)-\phi_{uv}(0,b)+\phi_{uv}(0,0)$ for **any** $S$ containing the Markov
blanket of the pair: it does not depend on the marginals (fields) nor on the other interactions. Potts:
$\lambda(a,a)=2J$, $\lambda(a,b)=J$ for $a\ne b$.
""",
         how=r"""
* $\hat\lambda$: Mantel–Haenszel on the sub-tables $\{0,a\}\times\{0,b\}$ of the strata; an entry is estimable
  when $4/\widehat{\mathrm{Var}}_{\mathrm{RBG}}\ge 2$ (Robins–Breslow–Greenland variance).
* Tests of $\lambda=0$: (i) $G^2=G^2_{[uS][vS]}-G^2_{[uS][vS][uv]}$ (IPF), $\chi^2_{(K_u-1)(K_v-1)}$ for
  independent rows; (ii) the same $G^2$ under block permutation within strata; (iii) **Wald**
  $\hat\lambda^\top\hat V^{-1}\hat\lambda$ with a circular block-bootstrap covariance, df = rank of $\hat V$.
* Conclusion: Wald for time series, permutation for independent rows. Interval $\hat\lambda\pm1.96\,\mathrm{se}$.
* Default $S$: the neighbours of $u$ and $v$ in the estimated graph, plus the `adjust_for` covariates.
""",
         why=r"""
$\lambda$ is *the* parameter of direct dependence and is free of the marginals, so it can be compared across
periods and groups. Mantel–Haenszel stays consistent with many sparse strata. In the S9b study (500 replicates,
300 bootstrap replicates) the Wald test rejected 4.4% and 5.8% under $H_0$, the bootstrap standard error matched
the Monte Carlo SD within 4%, and the interval covered 93–96%; the chi-square rejected about 14%.
""",
         caveat=r"""
With higher-order interactions (common after discretising continuous variables) $\lambda$ varies across strata;
check panel (b). If a true neighbour is missing from the estimated graph, $S$ does not contain the blanket.
""",
         output="interaction_social.txt", figure="interaction_social.png",
         figcap="(a) $\\lambda$ with 95% intervals, (b) log odds ratio in each stratum against the pooled estimate "
                "(homogeneity), (c) block-bootstrap distribution, (d) the three tests."),
    dict(slug="test_dependence_change", title="Dependence change test", api="tangara.test_dependence_change",
         sig="result.test_dependence_change(split='2022-03-01' | groups=labels, n_boot=300)",
         lead="Did the interactions change between periods or groups, with the marginals free to change?",
         what=r"""
For each edge, $H_0:\lambda^{(1)}=\dots=\lambda^{(G)}$ with $\alpha^{(g)}_s,\beta^{(g)}_s$ free;
$W=\sum_g(\hat\lambda_g-\bar\lambda)^\top\hat V_g^{-1}(\hat\lambda_g-\bar\lambda)$ against $\chi^2_{(G-1)d_k}$
($d_k$ = entries estimable in every period). Edges are corrected by BH; the global test is Simes (smallest $q$).
""",
         how=r"""
* `split`: a date (with a date index), a row or a fraction; `groups`: any label per row.
* $\hat V_g$ from a circular block bootstrap *inside* each period; edges and $S$ from the graph of all rows.
""",
         why=r"""
Comparing the parameter that carries the dependence separates a change of dependence from a change of marginals,
which tests on estimated graphs confuse. S8b: the global test rejected 8% when nothing changed and 7% when only the
marginals changed, and detected the change of a single interaction in 100% of the replicates (the graph-based W
test: 20%).
""",
         caveat=r"""
Simes controls the level under independence or positive dependence; edges sharing nodes may not satisfy it, so
the global test is approximate. The argument needs $S$ to contain the blanket and a pairwise field.
""",
         output="markets_change.txt", figure="markets_change.png",
         figcap="Dated markets example: (a) interactions by period, (b) evidence per edge, (c) before vs after, (d) "
                "marginal shifts absorbed by the nuisance terms."),
    dict(slug="graph_change", title="Graph change over time", api="tangara.GraphResult.scan_change",
         sig="result.test_change(split, n_windows=None); result.scan_change(n_windows=None, permutation='auto')",
         lead="Has the graph changed, and when?",
         what=r"""
The series is cut into $m$ windows, each with its own graph. For two periods with mean graphs $\bar g^A,\bar g^B$:
$W=\sum_{i<j}|\bar g^A_{ij}-\bar g^B_{ij}|$ (Cerqueira et al., 2017), $M=\max_{i<j}|\cdot|$ and the Jaccard contrast
$D_J=\bar J_{\mathrm{within}}-\bar J_{\mathrm{between}}$. The scan uses
$T(k)=\sqrt{k(m-k)/m}\sum_{i<j}|\bar g^{1:k}_{ij}-\bar g^{k+1:m}_{ij}|$ and its maximum.
""",
         how=r"""
Nulls: `"exchangeable"` (random re-splits), `"block"` (shuffles blocks of 3 consecutive windows) and `"cyclic"`.
The default `"auto"` uses the block null for ordered windows when there are at least 24 windows or dependence is
detected; both p-values are always printed.
""",
         why=r"""
With exchangeable window graphs the permutation p-value is exact. Neighbouring windows of a slowly mixing process
give similar graphs; the block null keeps that short-range dependence. Power is high when edges appear or vanish.
""",
         caveat=r"""
These tests compare *estimated* graphs: a change of marginals changes the estimator's power and can produce a
rejection; confirm with the dependence change test.
""",
         output="markets_scan.txt", figure="markets_scan.png",
         figcap="(a) scan profile $T(k)$, (b) Jaccard between window graphs, (c) edges that differ most, (d) null "
                "distribution of $\\max_k T(k)$."),
    dict(slug="communities", title="Communities", api="tangara.find_communities",
         sig="com = result.communities(); com.test(); com.stability(); com.roles()",
         lead="Which variables form blocks of mutual dependence?",
         what=r"""
Modularity $Q=\frac1{2m}\sum_{i,j}[w_{ij}-k_ik_j/2m]\mathbf 1\{c_i=c_j\}$ with edge strengths as weights; within-module
$z$-score and participation $P_i=1-\sum_c(k_{ic}/k_i)^2$ give the seven Guimerà–Amaral roles.
""",
         how=r"""
Louvain with 25 starts (best $Q$); `test()` compares $Q$ of the 0/1 graph with degree-preserving rewired graphs
(double edge swaps) partitioned by the same method; `stability()` repeats the partition on bootstrap graphs (ARI,
co-assignment, consensus); `compare(labels)` gives ARI and NMI.
""",
         why="Random graphs also have high modularity (Guimerà et al., 2004): only the comparison with a null that "
             "keeps the degrees says whether there are blocks beyond what the degrees imply.",
         caveat="The modularity test has little power in graphs of 10–20 variables; roles are computed on strengths "
                "(the thresholds were calibrated on degrees).",
         output="communities_social.txt", figure="communities_social.png",
         figcap="(a) graph coloured by community, (b) node roles, (c) co-assignment over bootstrap graphs, (d) "
                "modularity test."),
    dict(slug="structure", title="Graph structure", api="tangara.analyze_graph",
         sig="result.structure(n_null=200, n_boot=0, communities=None)",
         lead="Which nodes and edges organise the graph, and how stable is that?",
         what=r"""
Degree (size of the Markov blanket), strength, betweenness, closeness, eigenvector, clustering, $k$-core; **key
nodes** (best mean rank of degree, strength and betweenness); **articulation points** and **bridges**; motifs
(triangles $\mathrm{tr}(A^3)/6$, open triads, 3-stars, 4-cycles, 4-cliques) against degree-preserving random graphs
($z$-scores, two-sided Monte Carlo p-values); small-world ratios $C/C_{\mathrm{null}}$, $L/L_{\mathrm{null}}$.
""",
         how="With `n_boot > 0` everything is recomputed on bootstrap graphs: 90% intervals of degree and "
             "betweenness, $P$(key node) and $P$(bridge).",
         why=r"""
In a Markov graph these measures read probabilistically: removing an articulation point leaves conditionally
independent parts; a bridge is the only route of dependence between two groups. In the S13 study the true bridge
between two blocks was found in 98.8% of the estimated graphs.
""",
         caveat="Measures of an *estimated* graph inherit its estimation error; look at the bootstrap columns.",
         output="structure_social.txt", figure="structure_social.png",
         figcap="(a) graph with key nodes, articulation points and bridges, (b) centralities, (c) motif z-scores, "
                "(d) bootstrap stability of the key nodes."),
    dict(slug="unit_graph", title="Graphs between units", api="tangara.fit_unit_graph",
         sig="tg.fit_unit_graph(Z, features=None, metric='euclidean', rule='mutual')",
         lead="Which units (species, regions, people) have similar profiles?",
         what=r"""
$k$-nearest-neighbour graph on standardised covariates $z_i\in\mathbb R^q$ with a distance $\delta$; $k$ minimises the
leave-one-out reconstruction error $E(k)=\frac1{nq}\sum_i\|z_i-\frac1k\sum_{j\in N_k(i)}z_j\|^2$. Comparisons:
homophily and assortativity, Mantel test, Moran's $I$, communities.
""",
         how="Mutual or union rule; Euclidean, Mahalanobis or Gower distance; bootstrap stability of the edges; "
             "Mantel and Moran tests are one-sided.",
         why="Aggregate questions (homophily, correlograms, communities) are stable even when single edges are not.",
         caveat="The Mantel test is liberal under spatial autocorrelation (Legendre et al., 2015).",
         output="units_raptors.txt", figure="units_raptors.png", figcap="Raptors: unit graph coloured by order and "
                                                                       "the choice of $k$."),
    dict(slug="outputs", title="Reports, figures, seeds and export", api="tangara.export_graph",
         sig="result.save_report('graph.md', figure=True); result.export('graph.graphml'); tg.set_seed(2026)",
         lead="Everything a result prints can be saved, every graph exported, and every analysis made reproducible.",
         what=r"""
* Reports: `print(result)`, `report(details=True)`, `to_markdown()`, `to_html()`, `to_latex()`,
  `save_report(path, figure=True)` (`.txt`, `.md`, `.html`, `.tex`).
* Figures: every `plot()` has four panels (a)–(d): the estimate, its uncertainty, the check of the assumptions and
  the decision.
* Export: GraphML (Gephi, Cytoscape, igraph, R), GEXF, GML, CSV edge list, JSON node-link (D3) or a NetworkX
  graph, with strength, CMI, association, state labels and communities as attributes.
""",
         how=r"""
`tg.set_seed(s)` makes every `random_state=None` draw from one package generator started at $s$; parallel tasks
get seeds spawned by `SeedSequence`, so results do not depend on `n_jobs`.
""",
         why="Reports and figures generated from the results themselves keep text and numbers consistent; "
             "standard network formats make the graph usable in the tools people already have.",
         output="export_markdown.txt"),
]


def page(p):
    lines = [f"# {p['title']}", "", f"{p['lead']}", "", f'<div class="signature">{p["sig"]}</div>', "",
             "## What it computes", "", box("definition", "Definition", p["what"]), "## How the package computes it",
             "", box("how", "In the package", p["how"]), "## Why it is a good method", "",
             box("why", "Why it works", p["why"])]
    if p.get("caveat"):
        lines += [box("caveat", "When it fails", p["caveat"])]
    if p.get("output"):
        lines += ["## Output", "", f"```{{literalinclude}} {G}/{p['output']}", ":language: none", "```", ""]
    if p.get("figure"):
        lines += ["## Figure", "", f"```{{figure}} {G}/{p['figure']}", ":class: framed", ":width: 100%", "",
                  p.get("figcap", ""), "```", ""]
    lines += ["## See also", "", f"* API: {{py:obj}}`{p['api']}`",
              "* Methods manual (PDF, Portuguese): every formula with its proof sketch and references.",
              "* [Theory](../theory.md) and the [user guide](../guide/index.md).", ""]
    return "\n".join(lines)


cards = []
for p in PAGES:
    (OUT / f"{p['slug']}.md").write_text(page(p))
    img = f"\n:img-top: {G}/{p['figure']}" if p.get("figure") else ""
    cards.append(f":::{{grid-item-card}} {p['title']}\n:link: {p['slug']}\n:link-type: doc{img}\n\n{p['lead']}\n:::\n")
index = ["# Methods", "", "One page per function and test, all with the same layout: what it computes (the exact "
         "formula), how the package computes or approximates it, why it is a good method, when it fails, the output "
         "and the four-panel figure.", "", "::::{grid} 1 2 3 3", ":gutter: 3", ""] + cards + ["::::", "",
         "```{toctree}", ":hidden:", ""] + [p["slug"] for p in PAGES] + ["```", ""]
(OUT / "index.md").write_text("\n".join(index))
print("wrote", len(PAGES), "method pages to", OUT)

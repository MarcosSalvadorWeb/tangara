# Glossary

**Conditional dependence (edge).** $u$ and $v$ are linked when knowing $u$ changes the distribution of $v$
even after all other variables are known.

**Pseudo-log-likelihood (LL drop).** Sum over variables of the log of the estimated probability of each
observed state given the neighbours. The *LL drop* of an edge is how much it falls when the edge is removed;
it grows with $n$, so compare it only within one analysis.

**CMI (conditional mutual information).** Information, in nats per observation, that $u$ gives about $v$
beyond the other neighbours. 0 = none; values around 0.01 are weak but detectable with thousands of
observations; above 0.1 is strong.

**Association (sign).** Conditional rank correlation of the codes: $+$ high with high, $-$ high with low.

**$\psi$-mixing, $\rho$.** How fast the process forgets its past; $\rho$ is the fitted decay rate of
$\psi(\ell)\approx C\rho^\ell$ (0 = no memory, close to 1 = long memory).

**Politis–White block length.** Data-driven length of the blocks used by bootstraps and permutation tests so
that resampled series keep the serial dependence.

**Jaccard index.** Shared edges / edges in either graph: 1 identical, 0 nothing in common. Above 0.8 is high,
below 0.5 low.

**Stable graph.** Edges present in at least 60% of bootstrap replicates.

**Holm / Benjamini–Hochberg.** Corrections for testing many edges: Holm controls the probability of any false
discovery; BH controls the expected share of false discoveries.

**Mean graph, $W$, $M$, $D_J$.** For a sample of graphs, the share of graphs containing each edge; $W$ sums the
absolute differences of these shares between two periods, $M$ takes the largest one, $D_J$ compares Jaccard
similarity within and between periods.

**Homophily, assortativity $r$.** Share of edges joining units with the same label, and Newman's coefficient
(0 = no preference, 1 = only within labels).

**QAP.** Quadratic assignment procedure: a permutation test that relabels the nodes of one graph at random to
judge whether two graphs on the same units overlap more than by chance.

**Mantel test.** Correlation between two distance matrices over all pairs of units, with a unit-permutation
p-value.

**Moran's $I$.** Autocorrelation of a variable on a graph or map: neighbours with similar values give $I>0$.

**ARI / NMI.** Agreement between two partitions (e.g. communities and orders); 0 = chance, 1 = identical.

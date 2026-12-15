# Theory

The notation follows the articles the methods come from, simplified where possible.

## Setting and notation

| symbol | meaning |
|---|---|
| $V=\{1,\dots,p\}$ | the variables (nodes) |
| $A_v$, $\lvert A_v\rvert$ | finite set of states of variable $v$, and its size |
| $X_t=(X^1_t,\dots,X^p_t)$, $t=1,\dots,n$ | the observation at time $t$ (or of unit $t$) |
| $X^W_t$ | the sub-vector of the variables in $W\subset V$ |
| $N(v)$ | neighbourhood of $v$ in the graph $G$ |
| $\lvert A_W\rvert=\prod_{u\in W}\lvert A_u\rvert$ | number of configurations of $X^W$ |
| $N_n(a,w)$ | number of times $t$ with $X^v_t=a$ and $X^W_t=w$ |

:::{admonition} Definition 1 (Markov graph)
:class: definition-box
The graph $G=(V,E)$ is the Markov graph of the process if, for every $v$ and every time $t$,

$$\P\left(X^v_t=a \mid X^{V\setminus\{v\}}_t\right)=\P\left(X^v_t=a\mid X^{N(v)}_t\right),$$

with $N(v)$ the smallest set with this property. An edge $u-v$ means that $u\in N(v)$
(equivalently $v\in N(u)$).
:::

:::{admonition} Definition 2 (empirical conditional probability and pseudo-likelihood)
:class: definition-box
$$\hat p(a\mid w)=\frac{N_n(a,w)}{N_n(w)},\qquad
\log\hat L(G)=\sum_{v\in V}\sum_{t=1}^{n}\log \hat p\left(X^v_t\mid X^{N(v)}_t\right).$$
:::

## Estimators

:::{admonition} Definition 3 (global estimator — Leonardi & Severino, 2023)
:class: definition-box
$$\hat G=\arg\max_{G}\Big\{\log\hat L(G)-c\,\log n\sum_{v\in V}\lvert A_{N(v)}\rvert\Big\}.$$
The penalty counts the free conditional probabilities: more neighbours, more configurations,
larger penalty. The maximisation is a greedy (or annealing) search over edges.
:::

:::{admonition} Definition 4 (node-wise estimator — Leonardi et al., 2023)
:class: definition-box
For each $v$:
$\hat N(v)=\arg\max_{W}\{\log\hat L_v(W)-c\,\lvert A_W\rvert(\lvert A_v\rvert-1)\log n\}$; then
the AND rule keeps $u-v$ when $u\in\hat N(v)$ **and** $v\in\hat N(u)$, the OR rule when either holds.
:::

## Mixing

:::{admonition} Definition 5 ($\psi$-mixing)
:class: definition-box
$$\psi(\ell)=\sup\left\lvert\frac{\P(\text{future event}\mid\text{past event})}{\P(\text{future event})}-1\right\rvert,$$
the supremum over events of the past up to $t$ and of the future from $t+\ell$. $\psi(\ell)\to 0$
means that the far future forgets the past. `analyze_temporal` estimates $\hat\psi(\ell)$ with a
permutation noise floor and fits $\hat\psi(\ell)\approx C\rho^{\ell}$.
:::

:::{admonition} Theorem 1 (consistency — Leonardi & Severino, 2023, informal)
:class: theorem-box
If the process satisfies the Markov intersection property (positivity of all probabilities is not required),
has a common finite alphabet and $\psi(\ell)=O(\ell^{-(1+\varepsilon)})$ for some $\varepsilon>0$, then for any
constant $c>0$ in the penalty $c\log n$ and a fixed number of variables, $\hat G=G$ for all $n$ large enough,
almost surely (Theorem 4 of the paper).
:::

:::{admonition} Scope of the theorem
:class: caveat-box
The theorem is about the *global* maximiser over all graphs with a common alphabet and a fixed $c$. The package
maximises locally (edge toggling from the OR graph; exhaustive only for $p\le6$), caps the degree at
`max_degree`, allows different alphabets and can choose $c$ by cross-validation. The guarantee covers the
implemented estimator only when the search finds the global maximum, the true degree is at most `max_degree`,
the alphabets are equal and $c$ is fixed; no result covers $\hat c$ chosen from the data.
:::

**In finite samples** (an empirical observation of our studies, not part of the theorem) the value of $c$
that recovers the graph grows with the serial dependence: about 0.5–1 for the binary social network and
about 2 for the slowly mixing EEG-like example. Cross-validation finds this automatically. Note that $c$ is
not comparable across methods: the global penalty counts $\lvert A_{N(v)}\rvert$, the node-wise one
$\lvert A_W\rvert(\lvert A_v\rvert-1)$.

## Validation

:::{admonition} Definition 6 (Jaccard index)
:class: definition-box
$J(G,H)=\dfrac{\lvert E_G\cap E_H\rvert}{\lvert E_G\cup E_H\rvert}$ (1 when both are empty).
:::

:::{admonition} Definition 7 (conditional mutual information and the edge test)
:class: definition-box
$$I(X^u;X^v\mid X^S)=\sum_{a,b,s}\hat p(a,b,s)\log\frac{\hat p(a,b\mid s)}{\hat p(a\mid s)\,\hat p(b\mid s)},$$
with $S=N(v)\setminus\{u\}$. Under $H_0$: $X^u\perp X^v\mid X^S$, permuting $X^u$ within the strata of
$X^S$ (in blocks of length $b$ for time series) keeps the null distribution; the p-value is
$(1+\#\{I^*\ge I\})/(1+B)$.
:::

## Change over time

:::{admonition} Definition 8 (mean graph and the Cerqueira et al. statistic)
:class: definition-box
For a sample of graphs $g^1,\dots,g^m$: $\bar g_{ij}=\frac1m\sum_k g^k_{ij}$. For two samples,
$W=\sum_{i<j}\lvert\bar g^A_{ij}-\bar g^B_{ij}\rvert$; for $k$ samples
$W_k=\sum_{g}\frac{m_g}{m}\sum_{i<j}\lvert\bar g^g_{ij}-\bar g_{ij}\rvert$.
:::

:::{admonition} Theorem 2 (exactness of the permutation test)
:class: theorem-box
If, under $H_0$, the $m_A+m_B$ graphs are exchangeable (e.g. independent and identically
distributed), the permutation p-value satisfies $\P(p\le\alpha)\le\alpha$ for every $\alpha$.
:::

## Graphs between units

:::{admonition} Definition 9 (mutual and union $k$-nearest-neighbour graphs)
:class: definition-box
With covariate vectors $z_i$ and a distance $d$, let $N_k(i)$ be the $k$ closest units.
Mutual: $i\sim j \iff j\in N_k(i)$ and $i\in N_k(j)$. Union: $i\sim j\iff j\in N_k(i)$ or $i\in N_k(j)$.
$k$ minimises $E(k)=\frac{1}{nd}\sum_i\lVert z_i-\frac1k\sum_{j\in N_k(i)}z_j\rVert^2$.
:::

:::{admonition} Definition 10 (homophily, Mantel, Moran)
:class: definition-box
Homophily: share of edges whose two units have the same label, compared with random relabelling.
Mantel: Spearman correlation between the off-diagonal entries of two distance matrices, compared
with random permutations of units. Moran:
$I=\frac{n}{S_0}\frac{\sum_{ij}w_{ij}(x_i-\bar x)(x_j-\bar x)}{\sum_i(x_i-\bar x)^2}$, $E[I]=-1/(n-1)$.
:::

## References

* Cerqueira, A., Fraiman, D., Vargas, C. D. & Leonardi, F. (2017). A test of hypotheses for random graph distributions built from EEG data. *IEEE Transactions on Network Science and Engineering* 4(2): 75–82.
* Leonardi, F., Carvalho, R. R. S. & Frondana, I. M. (2023). Structure recovery for partially observed discrete Markov random fields on graphs under not necessarily positive distributions. *Scandinavian Journal of Statistics*, doi:10.1111/sjos.12674.
* Leonardi, F. & Severino, M. T. F. (2023). Model selection for Markov random fields on graphs under a mixing condition. arXiv:2311.01999.
* Politis, D. N. & Romano, J. P. (1994). The stationary bootstrap. *JASA* 89.
* Politis, D. N. & White, H. (2004). Automatic block-length selection for the dependent bootstrap. *Econometric Reviews* 23.
* Ljung, G. M. & Box, G. E. P. (1978). On a measure of lack of fit in time series models. *Biometrika* 65.
* Mantel, N. (1967). The detection of disease clustering and a generalized regression approach. *Cancer Research* 27.
* Moran, P. A. P. (1950). Notes on continuous stochastic phenomena. *Biometrika* 37.
* Newman, M. E. J. (2003). Mixing patterns in networks. *Physical Review E* 67.
* Blondel, V. D. et al. (2008). Fast unfolding of communities in large networks. *J. Stat. Mech.*
* Tobias, J. A. et al. (2022). AVONET: morphological, ecological and geographical data for all birds. *Ecology Letters* 25.
* Pace, R. K. & Barry, R. (1997). Sparse spatial autoregressions. *Statistics & Probability Letters* 33.

# Edge interaction and dependence change

An edge $u - v$ is in the graph. This chapter measures the dependence it carries, tests it, and tests
whether it changed between periods or groups — *without* being fooled by changes in how often each variable
takes each state.

## The interaction parameter

In a pairwise Markov random field the dependence of $u$ and $v$ given the rest of their neighbours
$S$ (the union of the neighbours of $u$ and $v$) has the log-linear form

$$\log P(u=a, v=b \mid S=s)=\alpha_s(a)+\beta_s(b)+\lambda(a,b)+\text{const}_s ,$$

the homogeneous-association model $[uS][vS][uv]$ (Agresti, 2013). The marginal levels of $u$ and $v$
and their dependence on $S$ are in $\alpha_s$ and $\beta_s$; the **interaction** $\lambda$ is the same in
every stratum of $S$. With state 0 as reference, $\lambda(a,b)$ is a conditional **log odds ratio**;
for two binary variables it is a single number. In a pairwise field $\lambda$ does not depend on the marginals
nor on the other interactions, provided $S$ *contains* the Markov blanket of the pair (extra neighbours do no
harm). In the Potts model $\lambda(a,a)=2J$ and $\lambda(a,b)=J$ for $a\neq b$ (binary: $\lambda=2J$).

## Is the interaction significant?

```python
it = result.test_interaction("Ana", "Bruno")
print(it)
```

```{literalinclude} ../../_static/generated/interaction_social.txt
:language: none
```

$\lambda$ is estimated by Mantel–Haenszel on each $2\times2$ sub-table of the strata (consistent with many sparse
strata; an entry is estimable when its effective count $4/\mathrm{Var}_{\mathrm{RBG}}$ is at least 2). Three tests of $\lambda=0$ are printed: the likelihood ratio $G^2$ of
$[uS][vS]$ against $[uS][vS][uv]$ (chi-square, valid for independent rows), the same $G^2$ under a block
permutation of $u$ inside the strata of $S$, and a Wald test with a circular block-bootstrap covariance. For
time series the conclusion uses the **Wald test** (it held its level in 500 simulated replicates: 4.4–5.8%); the
block permutation was somewhat liberal and the chi-square, which assumes independent rows, rejected about 14%
under the null, so both are shown for reference only. For independent rows the permutation decides.

```{figure} ../../_static/generated/interaction_social.png
:class: framed

`it.plot()`: (a) $\lambda$ with 95% intervals, (b) homogeneity across strata, (c) bootstrap distribution, (d) the
three tests (blue: the one the conclusion uses).
```

## Dependence change (marginals free)

The change tests of the previous chapter compare *estimated graphs*. If only the marginals change —
a currency becomes more volatile, a person more often says yes — the estimator's power changes and
the graphs can differ although the dependence did not. `test_dependence_change` compares only the
interactions:

$$H_0:\ \lambda^{(1)}=\dots=\lambda^{(G)}\qquad\text{with } \alpha_s^{(g)},\ \beta_s^{(g)} \text{ free.}$$

For each edge, $\lambda$ is estimated in each period and a Wald statistic
$W=\sum_g(\hat\lambda_g-\bar\lambda)^\top V_g^{-1}(\hat\lambda_g-\bar\lambda)$ is compared with a
$\chi^2_{(G-1)d_k}$ ($d_k$: log odds ratios estimable in every period); the covariances $V_g$ come from a circular block bootstrap inside each period, so
serial dependence is accounted for. Edges are corrected by Benjamini–Hochberg and the global test is
Simes' test (the smallest BH $q$, so it rejects exactly when some edge is flagged; it is exact under independence
or positive dependence, approximate for edges sharing nodes). By default the edges and the sets $S$ come from the graph estimated on all rows.

```python
dep = result.test_dependence_change("2008-09-15")   # a date (date index), a fraction or a row
dep = result.test_dependence_change(groups=era)     # or one label per row, two or more groups
print(dep); dep.plot()
```

Only the marginals change here (two external fields move); the test finds nothing:

```{literalinclude} ../../_static/generated/dependence_marginal_only.txt
:language: none
```

Here the graph itself changes and the test finds the edges:

![dependence](../../_static/generated/dependence_graph_change.png)

**Caveats.** The argument needs $S$ to be the Markov blanket of the pair; edges missed by the estimated
graph can make a marginal change look like a change of $\lambda$. Each period must also be homogeneous:
a split away from the real change point mixes regimes, and mixtures change $\lambda$. For variables with more than two
states the tables show the root mean square of the log odds ratios (marked *rms*); the test uses all
of them.

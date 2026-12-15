# Interaction test

How strong is the dependence carried by one edge, and is it significant?

<div class="signature">result.test_interaction(u, v, conditioning=None, n_perm=999, n_boot=200, block_size=None)</div>

## What it computes

<div class="definition-box"><div class="box-title">Definition</div>

The homogeneous-association model $[uS][vS][uv]$:
$\log P(u=a,v=b\mid S=s)=\alpha_s(a)+\beta_s(b)+\lambda(a,b)+\kappa_s$, $\lambda(0,\cdot)=\lambda(\cdot,0)=0$.
$\lambda(a,b)$ is a conditional log odds ratio, equal in every stratum. In a pairwise MRF
$\lambda(a,b)=\phi_{uv}(a,b)-\phi_{uv}(a,0)-\phi_{uv}(0,b)+\phi_{uv}(0,0)$ for **any** $S$ containing the Markov
blanket of the pair: it does not depend on the marginals (fields) nor on the other interactions. Potts:
$\lambda(a,a)=2J$, $\lambda(a,b)=J$ for $a\ne b$.

</div>

## How the package computes it

<div class="how-box"><div class="box-title">In the package</div>

* $\hat\lambda$: Mantel–Haenszel on the sub-tables $\{0,a\}\times\{0,b\}$ of the strata; an entry is estimable
  when $4/\widehat{\mathrm{Var}}_{\mathrm{RBG}}\ge 2$ (Robins–Breslow–Greenland variance).
* Tests of $\lambda=0$: (i) $G^2=G^2_{[uS][vS]}-G^2_{[uS][vS][uv]}$ (IPF), $\chi^2_{(K_u-1)(K_v-1)}$ for
  independent rows; (ii) the same $G^2$ under block permutation within strata; (iii) **Wald**
  $\hat\lambda^\top\hat V^{-1}\hat\lambda$ with a circular block-bootstrap covariance, df = rank of $\hat V$.
* Conclusion: Wald for time series, permutation for independent rows. Interval $\hat\lambda\pm1.96\,\mathrm{se}$.
* Default $S$: the neighbours of $u$ and $v$ in the estimated graph, plus the `adjust_for` covariates.

</div>

## Why it is a good method

<div class="why-box"><div class="box-title">Why it works</div>

$\lambda$ is *the* parameter of direct dependence and is free of the marginals, so it can be compared across
periods and groups. Mantel–Haenszel stays consistent with many sparse strata. In the S9b study (500 replicates,
300 bootstrap replicates) the Wald test rejected 4.4% and 5.8% under $H_0$, the bootstrap standard error matched
the Monte Carlo SD within 4%, and the interval covered 93–96%; the chi-square rejected about 14%.

</div>

<div class="caveat-box"><div class="box-title">When it fails</div>

With higher-order interactions (common after discretising continuous variables) $\lambda$ varies across strata;
check panel (b). If a true neighbour is missing from the estimated graph, $S$ does not contain the blanket.

</div>

## Output

```{literalinclude} ../../_static/generated/interaction_social.txt
:language: none
```

## Figure

```{figure} ../../_static/generated/interaction_social.png
:class: framed
:width: 100%

(a) $\lambda$ with 95% intervals, (b) log odds ratio in each stratum against the pooled estimate (homogeneity), (c) block-bootstrap distribution, (d) the three tests.
```

## See also

* API: {py:obj}`tangara.test_interaction`
* Methods manual (PDF, Portuguese): every formula with its proof sketch and references.
* [Theory](../theory.md) and the [user guide](../guide/index.md).

# Serial dependence and mixing

Are the observations dependent over time, how far does the dependence reach, and which block lengths should
the resampling tools use?

## One call: `check_mixing`

```python
tg.check_mixing(X)        # verdict per variable, default blocks of every tool, four-panel figure
tg.block_lengths(X)       # {'bootstrap': ..., 'edge tests': ..., 'interaction tests': ...}
```

```{literalinclude} ../../_static/generated/mixing_stocks.txt
:language: none
```

```{figure} ../../_static/generated/mixing_stocks.png
:class: framed
```

## In detail: `analyze_temporal`

```python
temporal = tg.analyze_temporal(X, nlags=20)
print(temporal)
temporal.plot()                    # all variables
temporal.plot(variable="Ana")      # one variable in detail
temporal.plot(kind="grid")         # ACF small multiples
```

## What is computed

| column | test | reading |
|---|---|---|
| `ACF(1)`, `lags>band` | autocorrelation with Bartlett 95% band | serial correlation, lag by lag |
| `LB p` | Ljung–Box $Q(m)=n(n+2)\sum_{k\le m}\hat r_k^2/(n-k)$ | small p: serial dependence |
| `runs p` | Wald–Wolfowitz runs test | non-parametric check |
| `Markov ord.` | likelihood-ratio and BIC order of the chain | 0 = no memory |
| `block` | Politis–White automatic block length | block size for bootstraps and permutations |
| `rho`, `psi fit` | fit $\hat\psi(\ell)\approx C\rho^\ell$ | marginal decay: evidence *against* the mixing condition of Leonardi & Severino (2023) when it does not decay (it cannot prove the condition) |

The joint chain (all variables together) gets irreducibility, aperiodicity, the second eigenvalue
$\rho$ and the relaxation time $1/(1-\rho)$ when the number of observed joint states allows it.

## The figures

![overview](../../_static/generated/temporal_social_overview.png)

*Left to right:* autocorrelation heat-map (a dot marks a lag outside the Bartlett band),
Ljung–Box evidence (orange = dependent), $\psi$-mixing coefficients with the permutation noise floor,
Politis–White block length.

![detail](../../_static/generated/temporal_social_Ana.png)

*Detail:* the series, ACF and PACF with bands, the Ljung–Box statistic against its 95% critical
value for every number of lags, $\hat\psi(\ell)$ with the fitted geometric decay, and the
transition matrix.

## Why it matters for the graph

* With dependence, an **iid bootstrap is optimistic** (it breaks the time structure); use the block
  schemes, with the block length reported here.
* Slow mixing ($\rho$ close to 1) means fewer effective observations: expect to need a larger
  penalty $c$ or more data.

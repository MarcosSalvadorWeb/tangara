# Serial dependence and mixing

Are the rows dependent, does the dependence fade fast enough, and which block lengths should the resampling tools use?

<div class="signature">tg.check_mixing(X); tg.analyze_temporal(X); tg.block_lengths(X)</div>

## What it computes

<div class="definition-box"><div class="box-title">Definition</div>

Per variable: lag-1 autocorrelation; Ljung–Box $Q=n(n+2)\sum_{h\le L}\hat\rho(h)^2/(n-h)$ on the codes and on
$|x-\mathrm{med}(x)|$ (volatility clustering); the empirical $\psi$-mixing coefficient
$\hat\psi(\ell)=\max_{a,b}|\hat P(X_t=a,X_{t+\ell}=b)/(\hat P(a)\hat P(b))-1|$ with a permutation noise floor and a
geometric fit $C\rho^\ell$ (half-life $\log 2/(-\log\rho)$); the Politis–White block length (with the
Patton–Politis–White correction).

</div>

## How the package computes it

<div class="how-box"><div class="box-title">In the package</div>

* Verdict per variable: **independent** (neither Ljung–Box rejects at $\alpha/2$), **short memory** ($\psi$
  half-life ≤ 5 rows and block ≤ n/50), **slow mixing** (otherwise, or $\psi$ not decaying).
* Default blocks (`tg.block_lengths`): graph bootstrap = median stationary-bootstrap length; edge, interaction and
  dependence-change tests = the largest circular-bootstrap length over the codes and $|x-\mathrm{med}|$, capped at
  n/10 (conservative).

</div>

## Why it is a good method

<div class="why-box"><div class="box-title">Why it works</div>

Serial dependence does not invalidate the estimator, but it invalidates resampling that treats rows as
exchangeable: permutation tests without blocks rejected a true null hypothesis in up to 82% of the simulations.
Too short blocks make tests liberal; too long blocks only cost some power, hence the conservative rule.

</div>

<div class="caveat-box"><div class="box-title">When it fails</div>

A decaying marginal $\hat\psi$ does not *prove* the mixing condition, which is about the joint process; a
non-decaying one is evidence against it.

</div>

## Output

```{literalinclude} ../../_static/generated/mixing_stocks.txt
:language: none
```

## Figure

```{figure} ../../_static/generated/mixing_stocks.png
:class: framed
:width: 100%

`check_mixing(X).plot()`: (a) autocorrelation, (b) $\psi(\ell)$ with the geometric fit, (c) block length per variable with the rule of each tool, (d) Ljung–Box tests.
```

## See also

* API: {py:obj}`tangara.check_mixing`
* Methods manual (PDF, Portuguese): every formula with its proof sketch and references.
* [Theory](../theory.md) and the [user guide](../guide/index.md).

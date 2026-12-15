"""Temporal-dependence diagnostics built on well-established tests.

* ACF / PACF with Bartlett confidence bands and the Ljung–Box portmanteau test
  (``statsmodels.tsa.stattools.acf/pacf``, ``statsmodels.stats.diagnostic.acorr_ljungbox``);
* the Wald–Wolfowitz runs test for binary series (``statsmodels`` implementation);
* likelihood-ratio test for the order of a finite-state Markov chain
  (Anderson & Goodman, 1957) and BIC order selection (Katz, 1981);
* the automatic block length of Politis & White (2004) with the correction of
  Patton, Politis & White (2009), for the stationary and circular block bootstrap;
* :func:`temporal_report` — one table with all of the above for every column.

References
----------
Anderson, T. W. & Goodman, L. A. (1957). Statistical inference about Markov chains. Ann. Math. Statist. 28.
Bartlett, M. S. (1946). On the theoretical specification of sampling properties of autocorrelated time series.
Katz, R. W. (1981). On some criteria for estimating the order of a Markov chain. Technometrics 23.
Ljung, G. M. & Box, G. E. P. (1978). On a measure of lack of fit in time series models. Biometrika 65.
Patton, A., Politis, D. N. & White, H. (2009). Correction to "Automatic block-length selection ...". Econometric Rev.
Politis, D. N. & White, H. (2004). Automatic block-length selection for the dependent bootstrap. Econometric Rev. 23.
Wald, A. & Wolfowitz, J. (1940). On a test whether two samples are from the same population. Ann. Math. Statist.
"""

from __future__ import annotations

import warnings
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.stats import chi2


def _sm():
    try:
        import statsmodels  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Temporal tests need statsmodels: pip install 'tangara[diagnostics]'") from exc


def _clean(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x[np.isfinite(x)]


# --------------------------------------------------------------------------- ACF / Ljung–Box
def acf_test(x, nlags: int = 20, alpha: float = 0.05) -> pd.DataFrame:
    """ACF and PACF with Bartlett bands and Ljung–Box Q statistics per lag.

    Columns: ``lag``, ``acf``, ``acf_low``, ``acf_high`` (Bartlett 1-alpha band
    for the null of zero autocorrelation beyond the lag), ``pacf``,
    ``lb_stat``, ``lb_pvalue`` (Ljung–Box test of rho(1) = ... = rho(lag) = 0).
    """
    _sm()
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.stattools import acf, pacf

    s = _clean(x)
    nlags = int(min(nlags, len(s) // 2 - 1))
    if nlags < 1 or np.std(s) == 0:
        return pd.DataFrame(columns=["lag", "acf", "acf_low", "acf_high", "pacf", "lb_stat", "lb_pvalue"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r, ci = acf(s, nlags=nlags, alpha=alpha, fft=True)
        p = pacf(s, nlags=nlags, method="ywm")
        lb = acorr_ljungbox(s, lags=list(range(1, nlags + 1)), return_df=True)
    lags = np.arange(nlags + 1)
    df = pd.DataFrame({"lag": lags, "acf": r, "acf_low": ci[:, 0] - r, "acf_high": ci[:, 1] - r, "pacf": p})
    df["lb_stat"] = np.r_[np.nan, lb["lb_stat"].to_numpy()]
    df["lb_pvalue"] = np.r_[np.nan, lb["lb_pvalue"].to_numpy()]
    return df.iloc[1:].reset_index(drop=True)


def ljung_box(x, lags: int = 10) -> Dict[str, float]:
    """Ljung–Box test of no autocorrelation up to ``lags`` (H0: white noise)."""
    _sm()
    from statsmodels.stats.diagnostic import acorr_ljungbox

    s = _clean(x)
    if np.std(s) == 0:
        return {"lb_stat": np.nan, "lb_pvalue": np.nan, "lags": lags}
    r = acorr_ljungbox(s, lags=[lags], return_df=True)
    return {"lb_stat": float(r["lb_stat"].iloc[0]), "lb_pvalue": float(r["lb_pvalue"].iloc[0]), "lags": lags}


def runs_test(x) -> Dict[str, float]:
    """Wald–Wolfowitz runs test (H0: the binary sequence is i.i.d.).

    Non-binary series are dichotomised at the median. A small number of runs
    (negative z) indicates positive serial dependence (persistence).
    """
    _sm()
    from statsmodels.sandbox.stats.runs import runstest_1samp

    s = _clean(x)
    if len(np.unique(s)) < 2:
        return {"z": np.nan, "pvalue": np.nan}
    cutoff = 0.5 * (s.min() + s.max()) if len(np.unique(s)) == 2 else "median"
    z, p = runstest_1samp(s, cutoff=cutoff, correction=True)
    return {"z": float(z), "pvalue": float(p)}


# --------------------------------------------------------------------------- Markov order
def _transition_loglik(codes: np.ndarray, order: int, n_states: int, start: int) -> (float, int):
    """Max log-likelihood of an order-``order`` chain on ``codes[start:]`` and its df."""
    n = len(codes)
    if order == 0:
        c = np.bincount(codes[start:], minlength=n_states).astype(float)
        p = c / c.sum()
        ll = float(np.sum(c[c > 0] * np.log(p[c > 0])))
        return ll, n_states - 1
    hist = np.zeros(n - start, dtype=np.int64)
    for j in range(1, order + 1):
        hist = hist * n_states + codes[start - j:n - j]
    flat = hist * n_states + codes[start:]
    m = n_states ** order
    tab = np.bincount(flat, minlength=m * n_states).reshape(m, n_states).astype(float)
    rows = tab.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.where(tab > 0, np.log(tab / rows), 0.0)
    ll = float(np.sum(tab * logp))
    observed_rows = int(np.sum(rows[:, 0] > 0))
    return ll, observed_rows * (n_states - 1)


def markov_order_test(x, max_order: int = 3, n_states: Optional[int] = None) -> pd.DataFrame:
    """Order of a finite-state Markov chain.

    For each ``k = 1..max_order``, likelihood-ratio test of H0: order ``k - 1``
    against H1: order ``k`` (Anderson & Goodman, 1957):
    ``LR = 2 (ell_k - ell_{k-1}) ~ chi2(df_k - df_{k-1})``; all likelihoods are
    computed on the same observations (from ``t = max_order``). Also reports
    the BIC of each order (Katz, 1981); the BIC-selected order is flagged.
    """
    codes = pd.Categorical(np.asarray(x)).codes.astype(np.int64)
    K = int(n_states or codes.max() + 1)
    start = max_order
    n_eff = len(codes) - start
    rows = []
    prev = None
    for k in range(0, max_order + 1):
        ll, df = _transition_loglik(codes, k, K, start)
        row = {"order": k, "loglik": ll, "n_params": df, "bic": -2 * ll + df * np.log(n_eff)}
        if prev is not None:
            lr = 2 * (ll - prev[0])
            ddf = max(df - prev[1], 1)
            row.update({"lr_stat": lr, "lr_df": ddf, "lr_pvalue": float(chi2.sf(lr, ddf))})
        rows.append(row)
        prev = (ll, df)
    out = pd.DataFrame(rows)
    out["bic_selected"] = out["bic"] == out["bic"].min()
    return out


# --------------------------------------------------------------------------- block length
def optimal_block_length(x) -> Dict[str, float]:
    """Politis & White (2004) automatic block length, with the Patton, Politis
    & White (2009) correction, for the stationary (SB) and circular (CB) bootstrap.

    With sample autocovariances ``R(k)``, the flat-top window
    ``lambda(t) = 1`` for ``|t| <= 1/2``, ``2(1 - |t|)`` for ``1/2 < |t| <= 1``,
    ``M = 2 m_hat`` (``m_hat`` = smallest lag after which ``K_N`` consecutive
    autocorrelations are inside ``+-2 sqrt(log10(n) / n)``):

        G   = sum_{|k| <= M} lambda(k / M) |k| R(k)
        g0  = sum_{|k| <= M} lambda(k / M) R(k)
        b_SB = (2 G^2 / (2 g0^2))^(1/3) n^(1/3)
        b_CB = (2 G^2 / ((4/3) g0^2))^(1/3) n^(1/3)

    Both are capped at ``min(3 sqrt(n), n / 3)``.
    """
    s = _clean(x)
    n = len(s)
    if n < 10 or np.std(s) == 0:
        return {"stationary": 1.0, "circular": 1.0, "m_hat": 0, "M": 0}
    s = s - s.mean()
    kn = max(5, int(np.sqrt(np.log10(n))))
    mmax = int(np.ceil(np.sqrt(n))) + kn
    bmax = np.ceil(min(3 * np.sqrt(n), n / 3))
    c = 2.0
    acov = np.array([np.dot(s[: n - k], s[k:]) / n for k in range(mmax + 1)])
    rho = acov[1:] / acov[0]
    thr = c * np.sqrt(np.log10(n) / n)
    m_hat = None
    for m in range(mmax - kn + 1):
        if np.all(np.abs(rho[m:m + kn]) < thr):
            m_hat = m + 1
            break
    if m_hat is None:
        sig = np.flatnonzero(np.abs(rho) > thr)
        m_hat = int(sig[-1] + 1) if len(sig) else 1
    M = int(min(2 * m_hat, mmax))
    k = np.arange(-M, M + 1)
    t = np.abs(k) / M if M > 0 else np.zeros_like(k, dtype=float)
    lam = np.where(t <= 0.5, 1.0, np.where(t <= 1, 2 * (1 - t), 0.0))
    R = acov[np.abs(k)]
    G = float(np.sum(lam * np.abs(k) * R))
    g0 = float(np.sum(lam * R))
    d_sb = 2 * g0**2
    d_cb = (4 / 3) * g0**2
    b_sb = (2 * G**2 / d_sb) ** (1 / 3) * n ** (1 / 3) if d_sb > 0 else 1.0
    b_cb = (2 * G**2 / d_cb) ** (1 / 3) * n ** (1 / 3) if d_cb > 0 else 1.0
    return {"stationary": float(min(max(b_sb, 1.0), bmax)), "circular": float(min(max(b_cb, 1.0), bmax)),
            "m_hat": int(m_hat), "M": M}


# --------------------------------------------------------------------------- report
def temporal_report(X, nlags: int = 10, max_order: int = 2, alpha: float = 0.05) -> pd.DataFrame:
    """One row per column of ``X`` with the main dependence diagnostics.

    Columns: mean, lag-1 ACF, number of lags outside the Bartlett band,
    Ljung–Box p-value at ``nlags``, Ljung–Box p-value of the *extremeness*
    ``|x - median(x)|`` (detects volatility clustering: calm and turbulent
    periods, invisible to the ACF of the codes), runs-test z and p-value,
    BIC-selected Markov order and LR p-value of order 1 vs 0, Politis–White
    block lengths (the larger of the codes' and the extremeness' lengths), and
    a one-word verdict (``"independent"`` / ``"dependent"``: dependent when
    either Ljung–Box test rejects at ``alpha / 2``, so that the verdict has level ``alpha``; for binary
    columns the extremeness test duplicates the codes test and is skipped). Ljung–Box on the codes
    assumes ordered states (McLeod & Li, 1983, for the squared/absolute version).
    """
    df = pd.DataFrame(X)
    rows = []
    for c in df.columns:
        x = df[c].to_numpy()
        a = acf_test(x, nlags=nlags, alpha=alpha)
        lb = ljung_box(x, lags=nlags)
        ext = np.abs(x - np.median(x)).astype(float)
        binary = len(np.unique(x)) <= 2
        lb_ext = ljung_box(ext, lags=nlags) if np.std(ext) > 0 and not binary else {"lb_pvalue": np.nan}
        rt = runs_test(x)
        mo = markov_order_test(x, max_order=max_order)
        bl = optimal_block_length(x)
        if np.std(ext) > 0 and not binary:
            bl_ext = optimal_block_length(ext)
            bl = {k: max(bl[k], bl_ext[k]) for k in ("stationary", "circular")}
        outside = int(np.sum((a["acf"] < a["acf_low"]) | (a["acf"] > a["acf_high"]))) if len(a) else 0
        p10 = mo.loc[mo["order"] == 1, "lr_pvalue"]
        a2 = alpha if binary else alpha / 2
        dependent = bool((np.isfinite(lb["lb_pvalue"]) and lb["lb_pvalue"] < a2)
                         or (np.isfinite(lb_ext["lb_pvalue"]) and lb_ext["lb_pvalue"] < a2))
        rows.append({
            "variable": str(c), "mean": float(np.mean(x)), "acf_lag1": float(a["acf"].iloc[0]) if len(a) else np.nan,
            "acf_lags_outside_band": outside, "ljung_box_p": lb["lb_pvalue"],
            "ljung_box_extreme_p": lb_ext["lb_pvalue"], "runs_z": rt["z"],
            "runs_p": rt["pvalue"], "markov_order_bic": int(mo.loc[mo["bic_selected"], "order"].iloc[0]),
            "markov_order1_vs0_p": float(p10.iloc[0]) if len(p10) else np.nan,
            "block_length_sb": bl["stationary"], "block_length_cb": bl["circular"],
            "verdict": "constant" if np.std(x) == 0 else ("dependent" if dependent else "independent"),
        })
    return pd.DataFrame(rows)

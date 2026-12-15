"""Stationarity and structural-break diagnostics (requires ``statsmodels``)."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def _require_statsmodels():
    try:
        import statsmodels  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Stationarity diagnostics need statsmodels: pip install 'tangara[diagnostics]'"
        ) from exc


def _clean(y) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    return y[np.isfinite(y)]


def stationarity_tests(y, alpha: float = 0.05, min_obs: int = 20) -> Dict[str, float]:
    """ADF, KPSS and OLS-CUSUM tests on one series.

    * ADF – H0: unit root (non-stationary). Small p-value supports stationarity.
    * KPSS – H0: level-stationary. Small p-value suggests non-stationarity.
    * CUSUM on the residuals of a linear trend – H0: no structural break.

    Returns a dict with statistics, p-values, critical values and a short
    ``verdict`` combining ADF and KPSS. Tests that fail return NaN.
    """
    _require_statsmodels()
    import warnings

    from statsmodels.regression.linear_model import OLS
    from statsmodels.stats.diagnostic import breaks_cusumolsresid
    from statsmodels.tools.tools import add_constant
    from statsmodels.tsa.stattools import adfuller, kpss

    s = _clean(y)
    out: Dict[str, float] = {
        k: np.nan
        for k in [
            "adf_stat", "adf_pvalue", "adf_crit_1pct", "adf_crit_5pct", "adf_crit_10pct",
            "kpss_stat", "kpss_pvalue", "kpss_crit_10pct", "kpss_crit_5pct", "kpss_crit_1pct",
            "cusum_stat", "cusum_pvalue",
        ]
    }
    out["n_obs"] = len(s)
    out["verdict"] = "insufficient data"
    if len(s) < min_obs or np.std(s) == 0:
        if len(s) >= min_obs:
            out["verdict"] = "constant series"
        return out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            st, p, _, _, crit, _ = adfuller(s, autolag="AIC")
            out.update(adf_stat=st, adf_pvalue=p, adf_crit_1pct=crit["1%"],
                       adf_crit_5pct=crit["5%"], adf_crit_10pct=crit["10%"])
        except Exception:
            pass
        try:
            st, p, _, crit = kpss(s, regression="c", nlags="auto")
            out.update(kpss_stat=st, kpss_pvalue=p, kpss_crit_10pct=crit["10%"],
                       kpss_crit_5pct=crit["5%"], kpss_crit_1pct=crit["1%"])
        except Exception:
            pass
        try:
            fit = OLS(s, add_constant(np.arange(len(s), dtype=float))).fit()
            st, p, _ = breaks_cusumolsresid(fit.resid, ddof=int(fit.df_model))
            out.update(cusum_stat=st, cusum_pvalue=p)
        except Exception:
            pass

    adf_stat = out["adf_pvalue"] < alpha if np.isfinite(out["adf_pvalue"]) else None
    kpss_ok = out["kpss_pvalue"] >= alpha if np.isfinite(out["kpss_pvalue"]) else None
    if adf_stat is None or kpss_ok is None:
        out["verdict"] = "inconclusive"
    elif adf_stat and kpss_ok:
        out["verdict"] = "stationary"
    elif not adf_stat and not kpss_ok:
        out["verdict"] = "non-stationary"
    elif adf_stat and not kpss_ok:
        out["verdict"] = "difference-stationary or breaks (tests disagree)"
    else:
        out["verdict"] = "trend-stationary or low power (tests disagree)"
    return out


def stationarity_table(X, **kwargs) -> pd.DataFrame:
    """:func:`stationarity_tests` for every column of ``X``."""
    df = pd.DataFrame(X)
    return pd.DataFrame({c: stationarity_tests(df[c], **kwargs) for c in df.columns}).T


def rolling_statistics(y, window: int = 100, z: float = 1.96) -> pd.DataFrame:
    """Rolling mean, std and a normal-approximation band for the mean."""
    s = pd.Series(np.asarray(y, dtype=float))
    m = s.rolling(window, min_periods=window).mean()
    sd = s.rolling(window, min_periods=window).std()
    half = z * sd / np.sqrt(window)
    return pd.DataFrame(
        {"t": np.arange(len(s)), "value": s, "rolling_mean": m, "rolling_std": sd,
         "ci_low": m - half, "ci_high": m + half}
    )


def rolling_adf(y, window: int = 100, step: int = 1) -> pd.DataFrame:
    """ADF statistic and p-value on rolling windows (indexed by window end)."""
    _require_statsmodels()
    import warnings

    from statsmodels.tsa.stattools import adfuller

    s = np.asarray(y, dtype=float)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for end in range(window, len(s) + 1, step):
            w = s[end - window : end]
            if not np.all(np.isfinite(w)) or np.std(w) == 0:
                continue
            try:
                st, p, _, _, crit, _ = adfuller(w, autolag="AIC")
            except Exception:
                continue
            rows.append({"t": end - 1, "adf_stat": st, "adf_pvalue": p,
                         "adf_crit_1pct": crit["1%"], "adf_crit_5pct": crit["5%"], "adf_crit_10pct": crit["10%"]})
    return pd.DataFrame(rows)

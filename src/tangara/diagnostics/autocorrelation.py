"""Autocorrelation and dependence-length diagnostics."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .._core import EPS


def acf(x, max_lag: int = 40) -> np.ndarray:
    """Sample autocorrelation ``rho(0..max_lag)`` with ``rho(0) = 1``.

    Uses the usual biased estimator (denominator ``sum (x_t - mean)^2``), the
    same as the IC ``autocorrelacao`` function. Constant series give zeros.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    max_lag = int(min(max_lag, max(len(x) - 1, 0)))
    x = x - x.mean() if len(x) else x
    den = float(np.dot(x, x))
    out = np.zeros(max_lag + 1, dtype=float)
    if den < EPS:
        return out
    out[0] = 1.0
    for lag in range(1, max_lag + 1):
        out[lag] = float(np.dot(x[:-lag], x[lag:]) / den)
    return out


def acf_confidence_bound(n: int, z: float = 1.96) -> float:
    """Approximate white-noise band ``z / sqrt(n)``."""
    return float(z / np.sqrt(max(n, 1)))


def acf_table(X, max_lag: int = 40) -> pd.DataFrame:
    """ACF of every column of ``X`` (rows = lags, columns = variables)."""
    df = pd.DataFrame(X)
    return pd.DataFrame({c: acf(df[c].to_numpy(), max_lag) for c in df.columns}).rename_axis("lag")


def last_significant_lag(x, max_lag: int = 10, z: float = 1.96) -> int:
    """Largest lag ``<= max_lag`` whose ACF exceeds the white-noise band (>= 1)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 3:
        return 1
    r = acf(x, max_lag)
    sig = np.flatnonzero(np.abs(r[1:]) > acf_confidence_bound(n, z))
    return int(sig[-1] + 1) if len(sig) else 1


def dominant_period(x, max_lag: int = 50) -> int:
    """Lag with the largest absolute autocorrelation (excluding lag 0)."""
    r = acf(x, max_lag)
    if len(r) < 2:
        return 1
    return int(np.argmax(np.abs(r[1:])) + 1)


def estimate_block_size(
    y,
    X=None,
    method: str = "significant_lag",
    max_lag: int = 10,
    quantile: float = 0.75,
    multiplier: float = 1.0,
    min_size: int = 3,
    max_fraction: float = 0.1,
) -> Dict[str, float]:
    """Block length for block bootstrap / permutation of a dependent series.

    Methods
    -------
    "significant_lag"
        ``multiplier * max(L_y, q-quantile of L_x)`` where ``L`` is the last
        significant ACF lag of the target and of each feature.
    "dominant_period"
        ``2 * dominant_period(y)``.

    The result is clipped to ``[min_size, max_fraction * n]``.
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    info: Dict[str, float] = {"target_lag": np.nan, "feature_lag_quantile": np.nan}
    if method == "significant_lag":
        ly = last_significant_lag(y, max_lag)
        info["target_lag"] = ly
        lx = 1
        if X is not None:
            Xa = np.asarray(X, dtype=float)
            lags = [last_significant_lag(Xa[:, j], max_lag) for j in range(Xa.shape[1])]
            lx = int(np.ceil(np.quantile(lags, quantile))) if lags else 1
            info["feature_lag_quantile"] = lx
        raw = multiplier * max(ly, lx)
    elif method == "dominant_period":
        p = dominant_period(y, max(max_lag, 2))
        info["target_lag"] = p
        raw = 2 * p
    else:
        raise ValueError("method must be 'significant_lag' or 'dominant_period'.")
    upper = max(min_size, int(max_fraction * n))
    info["block_size"] = int(min(max(min_size, int(np.ceil(raw))), upper))
    return info

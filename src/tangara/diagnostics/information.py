"""Plug-in information measures for discrete series (in bits)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _discretize_series(x, n_states: int = 4) -> np.ndarray:
    s = pd.Series(np.asarray(x, dtype=float)).replace([np.inf, -np.inf], np.nan).dropna()
    if s.empty:
        return np.array([], dtype=int)
    if s.nunique() <= n_states:
        return pd.Categorical(s).codes.astype(int)
    return pd.qcut(s, q=n_states, duplicates="drop").cat.codes.to_numpy(dtype=int)


def _row_codes(arr: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(arr))
    if arr.ndim == 1:
        return arr
    _, codes = np.unique(arr, axis=0, return_inverse=True)
    return codes.ravel()


def entropy(x) -> float:
    """Shannon entropy ``H(X)`` of a discrete vector, or joint entropy of the rows of a matrix."""
    codes = _row_codes(x)
    if codes.size == 0:
        return 0.0
    _, counts = np.unique(codes, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)))


def conditional_entropy(y, given) -> float:
    """``H(Y | Z) = H(Y, Z) - H(Z)``."""
    y = np.asarray(y)
    z = np.asarray(given)
    z2 = z.reshape(len(z), -1)
    return float(max(0.0, entropy(np.column_stack([y, z2])) - entropy(z2)))


def mutual_information(x, y) -> float:
    """``I(X; Y) = H(X) + H(Y) - H(X, Y)``."""
    x = np.asarray(x)
    y = np.asarray(y)
    return float(max(0.0, entropy(x) + entropy(y) - entropy(np.column_stack([x, y]))))


def conditional_mutual_information(x, y, given) -> float:
    """``I(X; Y | Z) = H(X | Z) - H(X | Y, Z)``.

    Useful to check the Markov property: for ``j`` outside the neighbourhood
    ``W`` we expect ``I(y; x_j | x_W) ~ 0``.
    """
    z = np.asarray(given).reshape(len(np.asarray(x)), -1)
    return float(max(0.0, conditional_entropy(x, z) - conditional_entropy(x, np.column_stack([y, z]))))


def temporal_information_gain(x, max_lag: int = 10, n_states: int = 4) -> pd.DataFrame:
    """How much the past of a series reduces the uncertainty of its present.

    For each lag ``L``: ``H(x_t)``, ``H(x_t | x_{t-1..t-L})``, the gain
    ``H(x_t) - H(x_t | past)`` and the pairwise ``I(x_t; x_{t-L})``.
    Continuous series are discretised in ``n_states`` quantile bins. Plug-in
    estimates are biased upwards for long pasts; compare across lags with care.
    """
    xd = _discretize_series(x, n_states)
    n = len(xd)
    rows = []
    for lag in range(1, min(max_lag, n - 2) + 1):
        yt = xd[lag:]
        past = np.column_stack([xd[lag - i : n - i] for i in range(1, lag + 1)])
        h = entropy(yt)
        hc = conditional_entropy(yt, past)
        rows.append(
            {
                "lag": lag,
                "entropy": h,
                "conditional_entropy": hc,
                "information_gain": max(0.0, h - hc),
                "mutual_information_lag": mutual_information(yt, xd[:-lag]),
            }
        )
    return pd.DataFrame(rows)

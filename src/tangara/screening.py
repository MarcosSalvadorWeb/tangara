"""Marginal screening of candidate neighbours.

Screening ranks the features by a marginal relevance score computed on the
training data only. The ranking also fixes the order in which combinations are
enumerated (and therefore how exact ties are broken).
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple, Union

import numpy as np

ScreeningLike = Union[None, str, Callable[[np.ndarray, np.ndarray], np.ndarray]]


def absolute_correlation(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``|corr(x_j, y)|`` for each column (0 for constant columns)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    xc = X - X.mean(axis=0)
    yc = y - y.mean()
    sx = np.sqrt(np.sum(xc**2, axis=0))
    sy = np.sqrt(np.sum(yc**2))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = (xc.T @ yc) / (sx * sy)
    corr = np.where((sx < 1e-12) | (sy < 1e-12) | ~np.isfinite(corr), 0.0, corr)
    return np.abs(corr)


def discrete_mutual_information(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Plug-in mutual information ``I(x_j; y)`` in bits for discrete columns."""
    X = np.asarray(X, dtype=np.int64)
    y = np.asarray(y, dtype=np.int64)
    _, y_codes = np.unique(y, return_inverse=True)
    n_y = y_codes.max() + 1
    out = np.empty(X.shape[1], dtype=float)
    n = len(y_codes)
    for j in range(X.shape[1]):
        _, x_codes = np.unique(X[:, j], return_inverse=True)
        n_x = x_codes.max() + 1
        joint = np.bincount(x_codes * n_y + y_codes, minlength=n_x * n_y).reshape(n_x, n_y) / n
        px = joint.sum(axis=1, keepdims=True)
        py = joint.sum(axis=0, keepdims=True)
        mask = joint > 0
        out[j] = float(np.sum(joint[mask] * np.log2(joint[mask] / (px @ py)[mask])))
    return np.maximum(out, 0.0)


_SCREENERS = {"correlation": absolute_correlation, "mutual_info": discrete_mutual_information}


def screen_features(
    X: np.ndarray,
    y: np.ndarray,
    method: ScreeningLike = None,
    max_candidates: Optional[int] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Rank and (optionally) truncate the candidate set.

    Parameters
    ----------
    method : None, "correlation", "mutual_info" or callable(X, y) -> scores
        ``None`` keeps the original column order.
    max_candidates : int, optional
        Keep only the top-ranked features.

    Returns
    -------
    candidates : array of int
        Candidate column indices, in ranking order.
    scores : array of float or None
        Screening score of *every* column (``None`` when ``method is None``).
    """
    n_features = X.shape[1]
    if method is None:
        order = np.arange(n_features)
        scores = None
    else:
        func = method if callable(method) else _SCREENERS.get(method)
        if func is None:
            raise ValueError(f"Unknown screening {method!r}. Use None, {sorted(_SCREENERS)} or a callable.")
        scores = np.asarray(func(X, y), dtype=float)
        if scores.shape != (n_features,):
            raise ValueError("Screening function must return one score per feature.")
        order = np.argsort(-scores, kind="mergesort")
    if max_candidates is not None:
        order = order[: int(max_candidates)]
    return order.astype(np.int64), scores

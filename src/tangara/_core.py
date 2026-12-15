"""Low-level, vectorised routines shared by every estimator.

Everything here works on *integer-coded* arrays:

* ``X`` has shape ``(n_samples, n_features)`` with values in ``0 .. n_states[j] - 1``;
* ``y`` has shape ``(n_samples,)`` with values in ``0 .. n_classes - 1``.

A *configuration* of a neighbourhood ``W = (j_1, ..., j_k)`` is the mixed-radix
integer ``sum_i x_{j_i} * prod_{l<i} n_states[j_l]``. For binary data this is
``sum_i x_{j_i} * 2**i``, exactly the encoding used in the original IC code.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

import numpy as np

#: Small constant added inside logarithms (same value used in the IC code).
EPS = 1e-12


def n_configurations(neighbors: Sequence[int], n_states: np.ndarray) -> int:
    """Number of distinct configurations of a neighbourhood."""
    if len(neighbors) == 0:
        return 1
    return int(np.prod(n_states[list(neighbors)], dtype=np.int64))


def n_parameters(neighbors: Sequence[int], n_states: np.ndarray, n_classes: int) -> int:
    """Free parameters of the conditional model ``P(y | x_W)``.

    ``|configurations(W)| * (n_classes - 1)``; for binary data and binary target
    this is ``2**k``.
    """
    return n_configurations(neighbors, n_states) * (n_classes - 1)


def encode_configurations(
    X: np.ndarray,
    neighbors: Sequence[int],
    n_states: np.ndarray,
    check: bool = True,
) -> np.ndarray:
    """Encode each row of ``X[:, neighbors]`` as one integer.

    Rows containing a value outside the alphabet seen during ``fit`` are encoded
    as ``-1`` (treated as an unseen configuration downstream).
    """
    n = X.shape[0]
    if len(neighbors) == 0:
        return np.zeros(n, dtype=np.int64)
    cols = list(neighbors)
    sub = X[:, cols].astype(np.int64, copy=False)
    radices = n_states[cols].astype(np.int64)
    weights = np.concatenate(([1], np.cumprod(radices[:-1]))).astype(np.int64)
    codes = sub @ weights
    if not check:
        return codes
    invalid = (sub < 0) | (sub >= radices)
    if invalid.any():
        codes = codes.copy()
        codes[invalid.any(axis=1)] = -1
    return codes


def class_counts(
    configs: np.ndarray,
    y: np.ndarray,
    n_configs: int,
    n_classes: int,
) -> np.ndarray:
    """Contingency table ``counts[config, class]`` (invalid configs ignored)."""
    if configs.size and configs.min() < 0:
        valid = configs >= 0
        configs, y = configs[valid], y[valid]
    flat = configs * n_classes + y
    counts = np.bincount(flat, minlength=n_configs * n_classes)
    return counts.reshape(n_configs, n_classes).astype(float)


def smoothed_probabilities(
    counts: np.ndarray,
    alpha: float,
    fallback: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Laplace-smoothed ``P(y = c | config)``.

    Parameters
    ----------
    counts : array (n_configs, n_classes)
    alpha : float
        Additive (Laplace / Dirichlet) smoothing.
    fallback : array (n_classes,), optional
        Distribution used for configurations never observed in training. When
        ``None`` the smoothed prior ``1 / n_classes`` is used, i.e. the plain
        Laplace estimate ``(0 + alpha) / (0 + K alpha)``.
    """
    n_classes = counts.shape[1]
    totals = counts.sum(axis=1, keepdims=True)
    den = totals + n_classes * alpha
    probs = np.full(counts.shape, 1.0 / n_classes)
    np.divide(counts + alpha, den, out=probs, where=np.broadcast_to(den > 0, counts.shape))
    if fallback is not None:
        unseen = totals[:, 0] == 0
        if unseen.any():
            probs[unseen] = fallback
    return probs


def log_likelihood_from_counts(counts_eval: np.ndarray, probs: np.ndarray) -> float:
    """``sum_{config, c} counts_eval[config, c] * log P(c | config)``."""
    return float(np.sum(counts_eval * np.log(probs + EPS)))


def _config_codes(Xt, C, W, offs, dtype):
    """Row-wise configuration code of each neighbourhood plus its offset: shape ``(B, n)``.

    ``Xt`` is the transposed data (columns as rows), which makes the gathers contiguous.
    """
    cfg = np.empty((C.shape[0], Xt.shape[1]), dtype=dtype)
    cfg[:] = offs[:, None]
    for m in range(C.shape[1]):
        cfg += Xt[C[:, m]] * W[:, m, None].astype(dtype)
    return cfg


def _batch_tables(X, y, C, n_states, n_classes, Xt=None):
    """Contingency tables for a batch of same-size neighbourhoods.

    ``C`` has shape ``(B, k)``. Returns ``counts`` of shape
    ``(B, n_cfg_max, n_classes)`` (configurations beyond a neighbourhood's own
    count stay at zero), the per-neighbourhood configuration weights ``W`` and
    the number of configurations of each neighbourhood.
    """
    B, k = C.shape
    rad = n_states[C]  # (B, k)
    W = np.ones((B, k), dtype=np.int64)
    if k > 1:
        W[:, 1:] = np.cumprod(rad[:, :-1], axis=1)
    n_cfg_max = int(np.prod(rad, axis=1).max())
    size = B * n_cfg_max * n_classes
    dtype = np.int32 if size < 2**31 - 1 else np.int64
    if Xt is None or Xt.dtype != dtype:
        Xt = np.ascontiguousarray(X.T, dtype=dtype)
    offs = np.arange(B, dtype=dtype) * n_cfg_max
    cfg = _config_codes(Xt, C, W, offs, dtype)
    cfg *= n_classes
    cfg += y.astype(dtype)[None, :]
    counts = np.bincount(cfg.ravel(), minlength=size).reshape(B, n_cfg_max, n_classes)
    return counts.astype(float), W, rad, n_cfg_max


def _batch_eval_counts(X, y, C, W, rad, n_cfg_max, n_classes):
    """Held-out counts for a batch; also returns the number of invalid rows per neighbourhood."""
    B = C.shape[0]
    sub = X[:, C]  # (n, B, k)
    invalid = ((sub < 0) | (sub >= rad[None])).any(axis=2)  # (n, B)
    cfg = np.einsum("nbk,bk->nb", np.clip(sub, 0, rad[None] - 1), W)
    offs = np.arange(B, dtype=np.int64) * n_cfg_max
    flat = ((cfg + offs) * n_classes + y[:, None])[~invalid]
    counts = np.bincount(flat, minlength=B * n_cfg_max * n_classes).reshape(B, n_cfg_max, n_classes)
    return counts.astype(float), invalid.sum(axis=0)


def neighborhood_log_likelihoods(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    combos: Iterable[Tuple[int, ...]],
    n_states: np.ndarray,
    n_classes: int,
    alpha: float,
    X_eval: Optional[np.ndarray] = None,
    y_eval: Optional[np.ndarray] = None,
    batch_cells: int = 4_000_000,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Train (and optionally held-out) log-likelihood for many neighbourhoods.

    Neighbourhoods of equal size are processed in vectorised batches.

    Returns
    -------
    ll_fit : array (n_combos,)
        Log-likelihood of ``y_fit`` under the model estimated on the same data.
    ll_eval : array (n_combos,) or None
        Log-likelihood of ``y_eval`` under the model estimated on ``X_fit``
        (configurations or values unseen in ``X_fit`` get the Laplace prior).
    """
    combos = [tuple(int(j) for j in c) for c in combos]
    X_fit = np.ascontiguousarray(X_fit, dtype=np.int64)
    y_fit = np.asarray(y_fit, dtype=np.int64)
    has_eval = X_eval is not None
    if has_eval:
        X_eval = np.ascontiguousarray(X_eval, dtype=np.int64)
        y_eval = np.asarray(y_eval, dtype=np.int64)
    ll_fit = np.empty(len(combos), dtype=float)
    ll_eval = np.empty(len(combos), dtype=float) if has_eval else None
    log_prior = float(np.log(1.0 / n_classes + EPS))

    Xt_fit = np.ascontiguousarray(X_fit.T, dtype=np.int32)
    by_size = {}
    for i, c in enumerate(combos):
        by_size.setdefault(len(c), []).append(i)

    for k, idx in by_size.items():
        idx = np.asarray(idx)
        if k == 0:
            counts = np.bincount(y_fit, minlength=n_classes).astype(float)[None, :]
            probs = smoothed_probabilities(counts, alpha)
            ll_fit[idx] = log_likelihood_from_counts(counts, probs)
            if has_eval:
                ce = np.bincount(y_eval, minlength=n_classes).astype(float)[None, :]
                ll_eval[idx] = log_likelihood_from_counts(ce, probs)
            continue
        C_all = np.asarray([combos[i] for i in idx], dtype=np.int64)
        n_rows = X_fit.shape[0] + (X_eval.shape[0] if has_eval else 0)
        cfg_max = int(np.prod(np.sort(n_states)[-k:]))
        step = max(1, batch_cells // max(n_rows * k, cfg_max * n_classes, 1))
        for s0 in range(0, len(idx), step):
            C = C_all[s0 : s0 + step]
            sel = idx[s0 : s0 + step]
            counts, W, rad, n_cfg_max = _batch_tables(X_fit, y_fit, C, n_states, n_classes, Xt=Xt_fit)
            totals = counts.sum(axis=2, keepdims=True)
            den = totals + n_classes * alpha
            probs = np.full(counts.shape, 1.0 / n_classes)
            np.divide(counts + alpha, den, out=probs, where=np.broadcast_to(den > 0, counts.shape))
            logp = np.log(probs + EPS)
            ll_fit[sel] = np.einsum("bcj,bcj->b", counts, logp)
            if has_eval:
                ce, n_bad = _batch_eval_counts(X_eval, y_eval, C, W, rad, n_cfg_max, n_classes)
                ll_eval[sel] = np.einsum("bcj,bcj->b", ce, logp) + n_bad * log_prior
    return ll_fit, ll_eval

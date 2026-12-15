"""Block resampling schemes that preserve short-range serial dependence."""

from __future__ import annotations

import numpy as np

from .._parallel import default_rng as _default_rng


def _rng(random_state) -> np.random.Generator:
    return random_state if isinstance(random_state, np.random.Generator) else _default_rng(random_state)


def moving_block_bootstrap_indices(n: int, block_size: int, random_state=None) -> np.ndarray:
    """Moving-block bootstrap: concatenate random contiguous blocks of length ``block_size``."""
    rng = _rng(random_state)
    block_size = int(min(max(block_size, 1), n))
    n_blocks = int(np.ceil(n / block_size))
    starts = rng.integers(0, n - block_size + 1, n_blocks)
    return (starts[:, None] + np.arange(block_size)).ravel()[:n]


def circular_block_bootstrap_indices(n: int, block_size: int, random_state=None) -> np.ndarray:
    """Circular-block bootstrap: blocks may wrap around the end of the series."""
    rng = _rng(random_state)
    block_size = int(min(max(block_size, 1), n))
    n_blocks = int(np.ceil(n / block_size))
    starts = rng.integers(0, n, n_blocks)
    return ((starts[:, None] + np.arange(block_size)) % n).ravel()[:n]


def block_subsample_indices(n: int, fraction: float = 0.5, block_size: int = 10, random_state=None) -> np.ndarray:
    """Sorted indices of randomly chosen non-overlapping blocks covering ``fraction`` of the series."""
    rng = _rng(random_state)
    starts = np.arange(0, n, block_size)
    k = max(1, int(round(fraction * len(starts))))
    chosen = np.sort(rng.choice(starts, size=k, replace=False))
    idx = (chosen[:, None] + np.arange(block_size)).ravel()
    return idx[idx < n]


def stationary_bootstrap_indices(n: int, block_size: float, random_state=None) -> np.ndarray:
    """Stationary bootstrap (Politis & Romano, 1994).

    Blocks start at uniform positions and have geometric lengths with mean
    ``block_size`` (wrapping around the end), so the resampled series is
    itself stationary. ``optimal_block_length(x)["stationary"]`` gives a
    data-driven ``block_size``.
    """
    rng = _rng(random_state)
    p = 1.0 / max(float(block_size), 1.0)
    idx = np.empty(n, dtype=np.int64)
    idx[0] = rng.integers(n)
    new_block = rng.random(n) < p
    starts = rng.integers(0, n, n)
    for t in range(1, n):
        idx[t] = starts[t] if new_block[t] else (idx[t - 1] + 1) % n
    return idx


def iid_bootstrap_indices(n: int, block_size: int = 1, random_state=None) -> np.ndarray:
    """Ordinary (Efron) bootstrap: rows drawn independently with replacement (ignores time)."""
    return _rng(random_state).integers(0, n, n)


RESAMPLERS = {
    "iid": iid_bootstrap_indices,
    "mbb": moving_block_bootstrap_indices,
    "cbb": circular_block_bootstrap_indices,
    "stationary": stationary_bootstrap_indices,
}


def get_resampler(method: str):
    """Return ``f(n, block_size, random_state) -> indices`` for
    ``"iid"``, ``"mbb"``, ``"cbb"`` or ``"stationary"``."""
    if method not in RESAMPLERS:
        raise ValueError(f"unknown resampling scheme {method!r}; choose from {sorted(RESAMPLERS)} (and, for "
                         "graph_bootstrap, 'subsample' or 'cluster').")
    return RESAMPLERS[method]

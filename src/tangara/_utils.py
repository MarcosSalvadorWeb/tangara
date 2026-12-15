"""Input validation helpers (kept independent of private scikit-learn APIs)."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


def feature_names(X) -> Optional[np.ndarray]:
    """Column names of a DataFrame-like ``X`` (``None`` for plain arrays)."""
    cols = getattr(X, "columns", None)
    if cols is None:
        return None
    return np.asarray([str(c) for c in cols], dtype=object)


def relabel_columns(arr: np.ndarray) -> np.ndarray:
    """Map the observed codes of every column to 0..K-1 (states are labels; unused codes would inflate the
    number of configurations and hence the penalty)."""
    out = np.empty_like(arr)
    for j in range(arr.shape[1]):
        out[:, j] = np.unique(arr[:, j], return_inverse=True)[1]
    return out


def check_discrete_X(X, *, name: str = "X") -> np.ndarray:
    """Return ``X`` as a 2-D ``int64`` array, refusing non-integer values."""
    arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-dimensional, got shape {arr.shape}.")
    if arr.shape[0] == 0:
        raise ValueError(f"{name} has no samples.")
    if not np.issubdtype(arr.dtype, np.integer):
        if arr.dtype == bool:
            arr = arr.astype(np.int64)
        else:
            as_float = arr.astype(float)
            if not np.all(np.isfinite(as_float)):
                raise ValueError(f"{name} contains NaN or infinite values.")
            if not np.all(as_float == np.round(as_float)):
                raise ValueError(
                    f"{name} must contain integer-coded discrete states. Use "
                    "tangara.preprocessing.discretize (or binarize) first."
                )
            arr = as_float.astype(np.int64)
    arr = arr.astype(np.int64, copy=False)
    if arr.min() < 0:
        raise ValueError(f"{name} must contain non-negative integer states.")
    return arr


def infer_n_states(X: np.ndarray) -> np.ndarray:
    """Alphabet size of each column (at least 2)."""
    return np.maximum(X.max(axis=0) + 1, 2).astype(np.int64)


def encode_target(y) -> Tuple[np.ndarray, np.ndarray]:
    """Label-encode ``y``; returns ``(classes, codes)``."""
    y = np.asarray(y)
    if y.ndim != 1:
        y = y.ravel()
    classes, codes = np.unique(y, return_inverse=True)
    return classes, codes.astype(np.int64)


def check_consistent_length(X: np.ndarray, y: np.ndarray) -> None:
    if X.shape[0] != len(y):
        raise ValueError(f"X has {X.shape[0]} samples but y has {len(y)}.")


def resolve_columns(cols, names: Optional[np.ndarray], n_features: int) -> List[int]:
    """Translate column names or indices into a list of integer indices."""
    out: List[int] = []
    for c in cols:
        if isinstance(c, (int, np.integer)):
            idx = int(c)
        elif names is not None:
            matches = np.flatnonzero(names == str(c))
            if len(matches) == 0:
                raise KeyError(f"Unknown feature {c!r}.")
            idx = int(matches[0])
        else:
            raise KeyError(f"Feature {c!r} given by name but X has no column names.")
        if not 0 <= idx < n_features:
            raise IndexError(f"Feature index {idx} out of range.")
        out.append(idx)
    return out


# ----------------------------------------------------------------------------
# small caches shared between fits on the same data
# ----------------------------------------------------------------------------
_CACHE_ON = [True]


class no_cache:
    """Context manager that turns the fit caches off (used inside resampling loops)."""

    def __enter__(self):
        self._old = _CACHE_ON[0]
        _CACHE_ON[0] = False
        return self

    def __exit__(self, *exc):
        _CACHE_ON[0] = self._old
        return False


def cache_enabled() -> bool:
    return _CACHE_ON[0]


class LRUCache:
    """A tiny least-recently-used cache (dict with a size limit)."""

    def __init__(self, maxsize: int = 32):
        from collections import OrderedDict

        self.maxsize = int(maxsize)
        self._d = OrderedDict()

    def get(self, key, default=None):
        if key in self._d:
            self._d.move_to_end(key)
            return self._d[key]
        return default

    def set(self, key, value):
        self._d[key] = value
        self._d.move_to_end(key)
        while len(self._d) > self.maxsize:
            self._d.popitem(last=False)
        return value

    def clear(self):
        self._d.clear()

    def __len__(self):
        return len(self._d)


def data_key(*arrays) -> str:
    """Fast fingerprint of numpy arrays (shape, dtype and bytes)."""
    import hashlib

    h = hashlib.blake2b(digest_size=16)
    for a in arrays:
        if a is None:
            h.update(b"none")
            continue
        a = np.ascontiguousarray(a)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()

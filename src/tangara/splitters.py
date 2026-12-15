"""Cross-validation splitters.

Every splitter exposes the scikit-learn protocol ``split(X, y=None, groups=None)``
and ``get_n_splits(X=None, y=None, groups=None)``, so they work with
:class:`~tangara.MRFSearchCV`, ``GridSearchCV`` and ``cross_val_score``.

=====================  =========================================================
Name (``make_cv``)     Scheme
=====================  =========================================================
``"temporal"``         forward chaining (expanding or rolling window), with gap
``"holdout"``          single train/test split (e.g. 80/20), chronological or shuffled
``"kfold"``            K-fold, optionally shuffled; ``n_splits="random"`` draws K
``"blocked"``          K contiguous blocks, each block validated once (no shuffle)
``"hv_block"``         blocked K-fold removing ``h`` observations on each side of
                       the validation block (Racine, 2000) — for dependent data
``"monte_carlo"``      repeated random hold-out (shuffle split)
``"repeated_kfold"``   K-fold repeated with different shuffles
``"stratified"``       stratified K-fold (keeps class proportions)
=====================  =========================================================
"""

from __future__ import annotations

from typing import Iterator, Optional, Tuple, Union

import numpy as np
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit

from ._parallel import default_rng as _default_rng

Split = Tuple[np.ndarray, np.ndarray]


def _n(X) -> int:
    return len(X)


class _Base:
    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v!r}" for k, v in self.__dict__.items() if not k.endswith("_"))
        return f"{type(self).__name__}({params})"

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        if X is None:
            return int(self.n_splits) if isinstance(getattr(self, "n_splits", None), (int, np.integer)) else 1
        return sum(1 for _ in self.split(X, y))


# --------------------------------------------------------------------------
class TemporalSplit(_Base):
    """Forward-chaining CV: train on the past, validate on the next block.

    Wraps :class:`sklearn.model_selection.TimeSeriesSplit` and adds
    ``adapt=True`` (reduce ``n_splits`` down to 2 when the series is too short
    instead of raising). ``max_train_size`` gives a rolling window.
    """

    def __init__(self, n_splits: int = 5, gap: int = 0, max_train_size: Optional[int] = None,
                 test_size: Optional[int] = None, adapt: bool = True):
        self.n_splits = n_splits
        self.gap = gap
        self.max_train_size = max_train_size
        self.test_size = test_size
        self.adapt = adapt

    def _splitter(self, n_samples: int):
        ks = range(self.n_splits, 1, -1) if self.adapt else [self.n_splits]
        for k in ks:
            sp = TimeSeriesSplit(n_splits=k, gap=self.gap, max_train_size=self.max_train_size,
                                 test_size=self.test_size)
            try:
                next(sp.split(np.arange(n_samples)))
                return sp
            except ValueError:
                if not self.adapt:
                    raise
        return None

    def split(self, X, y=None, groups=None) -> Iterator[Split]:
        sp = self._splitter(_n(X))
        self.n_splits_ = 0 if sp is None else sp.n_splits
        if sp is not None:
            yield from sp.split(np.arange(_n(X)))

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        if X is None:
            return self.n_splits
        sp = self._splitter(_n(X))
        return 0 if sp is None else sp.n_splits


class HoldoutSplit(_Base):
    """One train/validation split (default 80/20).

    Parameters
    ----------
    test_size : float in (0, 1) or int, default=0.2
    shuffle : bool, default=False
        ``False`` keeps chronology: the last ``test_size`` observations are
        the validation set. ``True`` draws them at random.
    gap : int, default=0
        Observations discarded between train and validation (chronological only).
    """

    def __init__(self, test_size: Union[float, int] = 0.2, shuffle: bool = False, gap: int = 0,
                 random_state=None):
        self.test_size = test_size
        self.shuffle = shuffle
        self.gap = gap
        self.random_state = random_state
        self.n_splits = 1

    def _n_test(self, n):
        t = int(round(self.test_size * n)) if isinstance(self.test_size, float) else int(self.test_size)
        if not 0 < t < n:
            raise ValueError("test_size leaves an empty train or test set.")
        return t

    def split(self, X, y=None, groups=None) -> Iterator[Split]:
        n = _n(X)
        t = self._n_test(n)
        if self.shuffle:
            perm = _default_rng(self.random_state).permutation(n)
            yield np.sort(perm[t:]), np.sort(perm[:t])
        else:
            cut = n - t
            if cut - self.gap <= 0:
                raise ValueError("gap too large for the hold-out split.")
            yield np.arange(cut - self.gap), np.arange(cut, n)

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return 1


class KFoldSplit(_Base):
    """K-fold cross-validation, optionally shuffled.

    Parameters
    ----------
    n_splits : int or "random", default=5
        Number of folds. ``"random"`` draws K uniformly from
        ``n_splits_range`` (inclusive) using ``random_state``; the value used
        is stored in ``n_splits_``.
    shuffle : bool, default=True
        Shuffle observations before forming folds (the "randomised" K-fold).
        ``False`` gives contiguous folds.
    n_splits_range : (int, int), default=(3, 10)
    random_state : int or Generator, optional

    Notes
    -----
    With serially dependent data a shuffled K-fold puts near-identical
    neighbours of each validation point in the training set, so its estimate
    is optimistic; prefer ``"temporal"`` or ``"hv_block"`` there.
    """

    def __init__(self, n_splits: Union[int, str] = 5, shuffle: bool = True,
                 n_splits_range: Tuple[int, int] = (3, 10), random_state=None):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.n_splits_range = n_splits_range
        self.random_state = random_state

    def _k(self, rng) -> int:
        if self.n_splits == "random":
            lo, hi = self.n_splits_range
            return int(rng.integers(lo, hi + 1))
        return int(self.n_splits)

    def split(self, X, y=None, groups=None) -> Iterator[Split]:
        n = _n(X)
        rng = _default_rng(self.random_state)
        k = self._k(rng)
        if not 2 <= k <= n:
            raise ValueError(f"n_splits={k} must be in [2, n_samples].")
        self.n_splits_ = k
        idx = rng.permutation(n) if self.shuffle else np.arange(n)
        for fold in np.array_split(idx, k):
            mask = np.zeros(n, dtype=bool)
            mask[fold] = True
            yield np.flatnonzero(~mask), np.sort(fold)

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self._k(_default_rng(self.random_state))


class BlockedKFold(_Base):
    """Contiguous-block K-fold with optional buffers (hv-block CV).

    The series is cut into ``n_splits`` contiguous blocks; each block is the
    validation set once and the remaining blocks are training data, *minus*
    ``h`` observations on each side of the validation block (``h=0`` is plain
    blocked CV; ``h>0`` is the hv-block scheme of Racine (2000), which removes
    the dependence between training and validation points).
    """

    def __init__(self, n_splits: int = 5, h: int = 0):
        self.n_splits = n_splits
        self.h = h

    def split(self, X, y=None, groups=None) -> Iterator[Split]:
        n = _n(X)
        if not 2 <= self.n_splits <= n:
            raise ValueError("n_splits must be in [2, n_samples].")
        for block in np.array_split(np.arange(n), self.n_splits):
            lo, hi = block[0] - self.h, block[-1] + self.h
            train = np.r_[np.arange(0, max(lo, 0)), np.arange(min(hi + 1, n), n)]
            if len(train) == 0:
                raise ValueError("h too large: empty training set.")
            yield train, block


class MonteCarloSplit(_Base):
    """Repeated random hold-out (a.k.a. shuffle split / Monte Carlo CV).

    Parameters
    ----------
    n_splits : int, default=10 — repetitions
    test_size : float, default=0.2
    temporal : bool, default=False
        ``True`` draws a random *cut point* each time and validates on the
        ``test_size`` block right after it, training on everything before
        (random-origin temporal hold-out).
    """

    def __init__(self, n_splits: int = 10, test_size: float = 0.2, temporal: bool = False,
                 min_train: Union[float, int] = 0.3, gap: int = 0, random_state=None):
        self.n_splits = n_splits
        self.test_size = test_size
        self.temporal = temporal
        self.min_train = min_train
        self.gap = gap
        self.random_state = random_state

    def split(self, X, y=None, groups=None) -> Iterator[Split]:
        n = _n(X)
        t = int(round(self.test_size * n)) if isinstance(self.test_size, float) else int(self.test_size)
        rng = _default_rng(self.random_state)
        if self.temporal:
            m = int(self.min_train * n) if isinstance(self.min_train, float) else int(self.min_train)
            hi = n - t - self.gap
            if hi <= m:
                raise ValueError("Series too short for the requested temporal Monte Carlo split.")
            for _ in range(self.n_splits):
                cut = int(rng.integers(m, hi + 1))
                yield np.arange(cut), np.arange(cut + self.gap, cut + self.gap + t)
        else:
            for _ in range(self.n_splits):
                perm = rng.permutation(n)
                yield np.sort(perm[t:]), np.sort(perm[:t])


class RepeatedKFold(_Base):
    """Shuffled K-fold repeated ``n_repeats`` times (K x R splits)."""

    def __init__(self, n_splits: int = 5, n_repeats: int = 3, random_state=None):
        self.n_splits = n_splits
        self.n_repeats = n_repeats
        self.random_state = random_state

    def split(self, X, y=None, groups=None) -> Iterator[Split]:
        rng = _default_rng(self.random_state)
        for _ in range(self.n_repeats):
            seed = int(rng.integers(0, 2**31 - 1))
            yield from KFoldSplit(self.n_splits, shuffle=True, random_state=seed).split(X)

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits * self.n_repeats


class StratifiedKFoldSplit(_Base):
    """Stratified K-fold (class proportions preserved in each fold); needs ``y``."""

    def __init__(self, n_splits: int = 5, shuffle: bool = True, random_state=None):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(self, X, y=None, groups=None) -> Iterator[Split]:
        if y is None:
            raise ValueError("StratifiedKFoldSplit needs y.")
        rs = self.random_state if self.shuffle else None
        yield from StratifiedKFold(self.n_splits, shuffle=self.shuffle, random_state=rs).split(
            np.zeros(_n(X)), np.asarray(y)
        )

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits


_REGISTRY = {
    "temporal": TemporalSplit,
    "holdout": HoldoutSplit,
    "kfold": KFoldSplit,
    "random_kfold": lambda **kw: KFoldSplit(**{"n_splits": "random", **kw}),
    "blocked": BlockedKFold,
    "hv_block": lambda **kw: BlockedKFold(**{"h": 10, **kw}),
    "monte_carlo": MonteCarloSplit,
    "repeated_kfold": RepeatedKFold,
    "stratified": StratifiedKFoldSplit,
}


def make_cv(cv=None, **kwargs):
    """Build a splitter from a name (see module docstring) or pass one through.

    Examples
    --------
    >>> make_cv("holdout", test_size=0.2)            # 80/20 chronological
    >>> make_cv("kfold", n_splits=10, random_state=0)
    >>> make_cv("random_kfold", n_splits_range=(3, 8), random_state=1)
    >>> make_cv("hv_block", n_splits=5, h=20)
    """
    if cv is None:
        return TemporalSplit(**kwargs)
    if isinstance(cv, str):
        if cv not in _REGISTRY:
            raise ValueError(f"Unknown cv {cv!r}. Options: {sorted(_REGISTRY)}.")
        return _REGISTRY[cv](**kwargs)
    if isinstance(cv, (int, np.integer)):
        return TemporalSplit(n_splits=int(cv), **kwargs)
    if not hasattr(cv, "split"):
        raise TypeError("cv must be None, a name, an int or an object with .split().")
    return cv


def split_table(cv, n_samples: int, y=None):
    """Matrix ``(n_folds, n_samples)`` with 1 = train, 2 = validation, 0 = unused."""
    X = np.zeros((n_samples, 1))
    rows = []
    for tr, va in cv.split(X, y):
        r = np.zeros(n_samples, dtype=int)
        r[tr] = 1
        r[va] = 2
        rows.append(r)
    return np.vstack(rows) if rows else np.zeros((0, n_samples), dtype=int)

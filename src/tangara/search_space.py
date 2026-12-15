"""Explicit hyper-parameter search spaces.

A :class:`SearchSpace` maps each hyper-parameter of
:class:`~tangara.MRFNeighborhoodSelector` to a *dimension*:

* :class:`Grid` – finite list of values (``Grid([1, 2, 3])``);
* :func:`linspace` / :func:`logspace` – regular grids built from a range;
* :class:`Uniform`, :class:`LogUniform`, :class:`IntUniform` – continuous or
  integer distributions, used by random search.

``space.grid()`` enumerates the Cartesian product (grid search) and
``space.sample(n_iter, random_state)`` draws random configurations (random
search). ``space.describe()`` reports the size of the space and
``space.cost(n_candidates)`` the number of neighbourhoods each fold evaluates.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from math import comb
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from ._parallel import default_rng as _default_rng


class Dimension:
    discrete = True

    def values(self) -> List:
        raise NotImplementedError

    def sample(self, rng: np.random.Generator):
        raise NotImplementedError


@dataclass
class Grid(Dimension):
    """Finite set of values."""

    items: Sequence

    def __post_init__(self):
        self.items = list(self.items)
        if not self.items:
            raise ValueError("Grid needs at least one value.")

    def values(self):
        return list(self.items)

    def sample(self, rng):
        return self.items[int(rng.integers(len(self.items)))]

    def __repr__(self):
        return f"Grid({self.items})"


@dataclass
class Uniform(Dimension):
    """Continuous U(low, high)."""

    low: float
    high: float
    discrete = False

    def sample(self, rng):
        return float(rng.uniform(self.low, self.high))

    def values(self):
        raise TypeError("Uniform is continuous; use random search or linspace().")


@dataclass
class LogUniform(Dimension):
    """Continuous log-uniform on [low, high] (low > 0)."""

    low: float
    high: float
    discrete = False

    def __post_init__(self):
        if self.low <= 0:
            raise ValueError("LogUniform needs low > 0.")

    def sample(self, rng):
        return float(np.exp(rng.uniform(np.log(self.low), np.log(self.high))))

    def values(self):
        raise TypeError("LogUniform is continuous; use random search or logspace().")


@dataclass
class IntUniform(Dimension):
    """Integers low..high (inclusive)."""

    low: int
    high: int

    def values(self):
        return list(range(int(self.low), int(self.high) + 1))

    def sample(self, rng):
        return int(rng.integers(self.low, self.high + 1))


def linspace(low: float, high: float, num: int) -> Grid:
    """``num`` equally spaced values in [low, high]."""
    return Grid([float(v) for v in np.round(np.linspace(low, high, num), 10)])


def logspace(low: float, high: float, num: int) -> Grid:
    """``num`` log-equally spaced values in [low, high] (low > 0)."""
    return Grid([float(v) for v in np.round(np.geomspace(low, high, num), 10)])


def _as_dim(v) -> Dimension:
    if isinstance(v, Dimension):
        return v
    if np.isscalar(v):
        return Grid([v])
    return Grid(list(v))


#: hyper-parameters understood by MRFSearchCV
KNOWN_PARAMS = ("c0", "k_max", "alpha", "max_candidates", "k_min", "penalty", "screening")


class SearchSpace:
    """Hyper-parameter search space for :class:`~tangara.MRFSearchCV`.

    Parameters
    ----------
    **dims
        ``name=dimension``; lists and scalars are turned into :class:`Grid`.

    Examples
    --------
    >>> SearchSpace(c0=logspace(0.01, 2, 25), k_max=IntUniform(1, 5))
    >>> SearchSpace(c0=LogUniform(1e-3, 3), k_max=[2, 3, 4], alpha=[0.5, 1.0])
    """

    def __init__(self, **dims):
        if "c0" not in dims:
            raise ValueError("The search space must contain 'c0'.")
        unknown = set(dims) - set(KNOWN_PARAMS)
        if unknown:
            raise ValueError(f"Unknown hyper-parameters {sorted(unknown)}; known: {KNOWN_PARAMS}.")
        self.dims: Dict[str, Dimension] = {k: _as_dim(v) for k, v in dims.items()}

    # -- enumeration ---------------------------------------------------
    @property
    def is_finite(self) -> bool:
        return all(d.discrete for d in self.dims.values())

    @property
    def size(self) -> Optional[int]:
        """Number of grid points (``None`` if a dimension is continuous)."""
        if not self.is_finite:
            return None
        return int(np.prod([len(d.values()) for d in self.dims.values()]))

    def grid(self) -> List[Dict]:
        names = list(self.dims)
        return [dict(zip(names, combo)) for combo in itertools.product(*(self.dims[n].values() for n in names))]

    def sample(self, n_iter: int, random_state=None) -> List[Dict]:
        rng = _default_rng(random_state)
        return [{k: d.sample(rng) for k, d in self.dims.items()} for _ in range(n_iter)]

    def candidates(self, search: str = "grid", n_iter: Optional[int] = None, random_state=None) -> List[Dict]:
        if search == "grid":
            if not self.is_finite:
                raise ValueError("Grid search needs finite dimensions; use search='random'.")
            return self.grid()
        if search == "random":
            if n_iter is None:
                raise ValueError("Random search needs n_iter.")
            return self.sample(n_iter, random_state)
        raise ValueError("search must be 'grid' or 'random'.")

    # -- reporting -----------------------------------------------------
    def describe(self) -> pd.DataFrame:
        """One row per hyper-parameter: type, range and number of values."""
        rows = []
        for k, d in self.dims.items():
            if isinstance(d, Grid):
                vals = d.values()
                num = all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in vals)
                rows.append({"parameter": k, "type": "grid", "n_values": len(vals),
                             "min": min(vals) if num else None, "max": max(vals) if num else None,
                             "values": vals})
            elif isinstance(d, IntUniform):
                rows.append({"parameter": k, "type": "int-uniform", "n_values": d.high - d.low + 1,
                             "min": d.low, "max": d.high, "values": d.values()})
            else:
                rows.append({"parameter": k, "type": type(d).__name__.lower(), "n_values": np.inf,
                             "min": d.low, "max": d.high, "values": None})
        return pd.DataFrame(rows)

    def k_values(self, default: int) -> List[int]:
        d = self.dims.get("k_max")
        if d is None:
            return [default]
        if d.discrete:
            return [int(v) for v in d.values()]
        raise ValueError("k_max must be discrete.")

    def cost(self, n_candidates: int, k_min: int = 1, default_k_max: int = 3, n_folds: int = 1,
             search: str = "exhaustive") -> Dict[str, int]:
        """Neighbourhoods evaluated by the path computation.

        Thanks to the c0-independent path, ``c0`` and ``k_max`` add *no*
        neighbourhood evaluations: the cost is that of one exhaustive (or
        forward) search up to ``max(k_max)`` per fold and per combination of
        the path-changing parameters (``alpha``, ``max_candidates``, ...).
        """
        k_top = max(self.k_values(default_k_max))
        path_groups = 1
        for name in ("alpha", "max_candidates", "k_min", "penalty", "screening"):
            if name in self.dims:
                d = self.dims[name]
                path_groups *= len(d.values()) if d.discrete else 1
        p = n_candidates
        if search == "exhaustive":
            per_path = sum(comb(p, k) for k in range(k_min, min(k_top, p) + 1))
        else:
            per_path = sum(p - j for j in range(min(k_top, p)))
        return {
            "neighbourhoods_per_path": int(per_path),
            "paths_per_fold": int(path_groups),
            "folds": int(n_folds),
            "total_neighbourhood_evaluations": int(per_path * path_groups * n_folds),
            "configurations": self.size if self.size is not None else -1,
        }

    def __repr__(self):
        inner = ", ".join(f"{k}={v!r}" for k, v in self.dims.items())
        return f"SearchSpace({inner})"


def as_search_space(space=None, c0_grid: Optional[Iterable] = None, k_max_grid: Optional[Iterable] = None,
                    default_k_max: int = 3) -> SearchSpace:
    """Build a SearchSpace from either a SearchSpace/dict or legacy grids."""
    if isinstance(space, SearchSpace):
        return space
    if isinstance(space, dict):
        return SearchSpace(**space)
    if c0_grid is None:
        c0_grid = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
    return SearchSpace(c0=list(c0_grid), k_max=list(k_max_grid) if k_max_grid is not None else [default_k_max])

"""Stability of the selected neighbourhood under resampling."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.base import clone

from .._parallel import default_rng as _default_rng
from .autocorrelation import estimate_block_size
from .resampling import get_resampler


@dataclass
class StabilityResult:
    """Summary of neighbourhoods selected on resampled data.

    Attributes
    ----------
    neighborhoods : list of tuple
        Neighbourhood (by name) selected in each replicate.
    selection_frequency : Series
        Fraction of replicates in which each feature was selected (all features listed).
    neighborhood_frequency : Series
        Frequency of each distinct neighbourhood, most common first.
    k_distribution : Series
        Frequency of each neighbourhood size.
    mean_pairwise_jaccard : float
        Average Jaccard similarity between replicates (1 = always identical).
    reference : tuple or None
        Neighbourhood selected on the full data, when available.
    reference_frequency : float
        Fraction of replicates reproducing ``reference`` exactly.
    block_size : int or None
    """

    neighborhoods: List[tuple]
    selection_frequency: pd.Series
    neighborhood_frequency: pd.Series
    k_distribution: pd.Series
    mean_pairwise_jaccard: float
    reference: Optional[tuple] = None
    reference_frequency: float = float("nan")
    block_size: Optional[int] = None
    extra: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {
            "n_replicates": len(self.neighborhoods),
            "modal_neighborhood": self.neighborhood_frequency.index[0],
            "modal_frequency": float(self.neighborhood_frequency.iloc[0]),
            "reference": self.reference,
            "reference_frequency": self.reference_frequency,
            "mean_pairwise_jaccard": self.mean_pairwise_jaccard,
            "block_size": self.block_size,
        }


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def summarize_neighborhoods(
    neighborhoods: List[tuple], all_features, reference=None, block_size=None
) -> StabilityResult:
    """Build a :class:`StabilityResult` from a list of neighbourhoods."""
    n = len(neighborhoods)
    freq = pd.Series(0.0, index=[str(f) for f in all_features])
    for nb in neighborhoods:
        for f in nb:
            freq[str(f)] += 1.0 / n
    nb_freq = pd.Series([tuple(nb) for nb in neighborhoods]).value_counts(normalize=True)
    k_dist = pd.Series([len(nb) for nb in neighborhoods]).value_counts(normalize=True).sort_index()
    sets = [set(nb) for nb in neighborhoods]
    pairs = list(combinations(range(n), 2))
    if len(pairs) > 20000:
        rng = np.random.default_rng(0)
        pairs = [tuple(rng.choice(n, 2, replace=False)) for _ in range(20000)]
    jac = float(np.mean([_jaccard(sets[i], sets[j]) for i, j in pairs])) if pairs else 1.0
    ref_freq = float("nan")
    if reference is not None:
        ref_freq = float(np.mean([set(nb) == set(reference) for nb in neighborhoods]))
    return StabilityResult(
        neighborhoods=[tuple(nb) for nb in neighborhoods],
        selection_frequency=freq.sort_values(ascending=False, kind="mergesort"),
        neighborhood_frequency=nb_freq,
        k_distribution=k_dist,
        mean_pairwise_jaccard=jac,
        reference=None if reference is None else tuple(reference),
        reference_frequency=ref_freq,
        block_size=block_size,
    )


def _as_frame(X):
    return X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))


def bootstrap_stability(
    selector,
    X,
    y,
    n_boot: int = 200,
    block_size: Optional[int] = None,
    method: str = "mbb",
    random_state=None,
) -> StabilityResult:
    """Refit ``selector`` on block-bootstrap replicates of ``(X, y)``.

    Rows are resampled jointly in contiguous blocks (moving or circular), so
    short-range serial dependence is preserved within blocks. When
    ``block_size`` is ``None`` it is estimated with
    :func:`~tangara.diagnostics.estimate_block_size`.
    """
    Xf = _as_frame(X)
    ya = np.asarray(y).ravel()
    n = len(ya)
    if block_size is None:
        block_size = int(estimate_block_size(ya, Xf.to_numpy(dtype=float))["block_size"])
    rng = _default_rng(random_state)
    resample = get_resampler(method)
    ref = clone(selector).fit(Xf, ya)
    nbs = []
    for _ in range(n_boot):
        idx = resample(n, block_size, rng)
        sel = clone(selector).fit(Xf.iloc[idx].reset_index(drop=True), ya[idx])
        nbs.append(tuple(sel.neighbors_names_))
    return summarize_neighborhoods(nbs, Xf.columns, reference=tuple(ref.neighbors_names_), block_size=block_size)


def fold_stability(selector, X, y, cv=None) -> StabilityResult:
    """Refit ``selector`` on the training part of each temporal fold."""
    from ..model_selection import TemporalSplit

    cv = cv if cv is not None else TemporalSplit()
    Xf = _as_frame(X)
    ya = np.asarray(y).ravel()
    ref = clone(selector).fit(Xf, ya)
    nbs = []
    for tr, _ in cv.split(Xf):
        sel = clone(selector).fit(Xf.iloc[tr].reset_index(drop=True), ya[tr])
        nbs.append(tuple(sel.neighbors_names_))
    return summarize_neighborhoods(nbs, Xf.columns, reference=tuple(ref.neighbors_names_))

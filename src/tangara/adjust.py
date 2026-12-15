"""Adjustment for confounders: covariates in the conditioning set (``adjust_for=``).

A covariate (a time trend, the day of the week, a market factor, a season) that moves several
variables at once creates dependence between them that is *not* a direct interaction. With
``adjust_for`` the covariates enter the conditional law of every node,

    P(x_v | x_{N(v)}, z),

but they are never nodes of the graph, so an edge ``u - v`` means dependence *beyond* the
covariates. The same covariates are added to the conditioning set of every test (edge permutation
tests, interaction tests, dependence-change tests), so tests and estimate agree.

The adjustment is standardised: every covariate is turned into a few discrete states in the same
way (``n_states`` quantile bins for numeric covariates, categories for text; calendar shortcuts give
fixed codings), and the covariates are combined into one stratum variable ``Z``. In the global
criterion the penalty of a neighbourhood is multiplied by the number of strata ``|Z|``, so the
penalty still counts the free parameters of each conditional table.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

__all__ = ["make_covariates", "combine_covariates", "CALENDAR"]

#: shortcuts accepted by ``adjust_for`` (computed from the row order or from a date index)
CALENDAR = ("trend", "weekday", "weekend", "month", "quarter", "hour", "year")


def _calendar(name: str, index, n: int, n_states: int) -> Tuple[pd.Series, str]:
    if name == "trend":
        k = max(2, int(n_states))
        codes = np.minimum((np.arange(n) * k) // n, k - 1)
        return pd.Series(codes), f"trend ({k} consecutive periods of equal length)"
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError(f"adjust_for={name!r} needs a date index (rows labelled by pd.DatetimeIndex); "
                         "use 'trend' or pass the covariate as a column instead")
    if name == "weekday":
        return pd.Series(index.dayofweek), "day of the week"
    if name == "weekend":
        return pd.Series((index.dayofweek >= 5).astype(int)), "weekend vs weekday"
    if name == "month":
        return pd.Series(index.month), "month"
    if name == "quarter":
        return pd.Series(index.quarter), "quarter"
    if name == "hour":
        return pd.Series(index.hour), "hour of the day"
    return pd.Series(index.year), "year"


def make_covariates(adjust_for, data: Optional[pd.DataFrame] = None, index=None, n: Optional[int] = None,
                    n_states: int = 3) -> Tuple[pd.DataFrame, List[str]]:
    """Code the covariates given to ``adjust_for`` as a DataFrame of small integers.

    Parameters
    ----------
    adjust_for : str, list, Series, DataFrame or array
        * names of columns of ``data`` (they are then removed from the nodes by the caller);
        * calendar shortcuts: ``"trend"``, ``"weekday"``, ``"weekend"``, ``"month"``, ``"quarter"``,
          ``"hour"``, ``"year"`` (all but ``"trend"`` need a date index);
        * a Series / DataFrame / array with one row per observation (e.g. a market index).
    data : the data table (for column names)
    index : row labels (dates) for the calendar shortcuts
    n : number of rows
    n_states : quantile bins for numeric covariates with many values (and periods of ``"trend"``)

    Returns
    -------
    Z : DataFrame (n rows) of integer codes, one column per covariate
    descriptions : one line per covariate
    """
    from .preprocessing import prepare

    if adjust_for is None:
        return None, []
    n = n if n is not None else (len(data) if data is not None else None)
    items = adjust_for if isinstance(adjust_for, (list, tuple)) else [adjust_for]
    cols, desc = {}, []
    for it in items:
        if isinstance(it, str) and it in CALENDAR and (data is None or it not in data.columns):
            s, d = _calendar(it, index, n, n_states)
            cols[it] = s.to_numpy()
            desc.append(f"{it}: {d}")
            continue
        if isinstance(it, str):
            if data is None or it not in data.columns:
                raise ValueError(f"adjust_for: {it!r} is neither a column of the data nor one of {CALENDAR}")
            raw = data[[it]]
        elif isinstance(it, pd.Series):
            raw = it.to_frame(name=str(it.name) if it.name is not None else f"z{len(cols)}")
        elif isinstance(it, pd.DataFrame):
            raw = it
        else:
            arr = np.asarray(it)
            raw = pd.DataFrame(arr.reshape(len(arr), -1)).rename(columns=lambda c: f"z{len(cols) + int(c)}")
        if n is not None and len(raw) != n:
            raise ValueError(f"adjust_for: a covariate has {len(raw)} rows but the data have {n}")
        coded, coding = prepare(raw.reset_index(drop=True), n_states=n_states, missing="raise")
        for c in coded.columns:
            cols[str(c)] = coded[c].to_numpy()
            row = coding.set_index("variable").loc[c]
            desc.append(f"{c}: {row['type']} ({row['states']} states)")
    Z = pd.DataFrame(cols)
    const = [c for c in Z.columns if Z[c].nunique() < 2]
    if const:
        raise ValueError("adjust_for: constant covariates carry no information: " + ", ".join(const))
    return Z, desc


def combine_covariates(Z: Optional[pd.DataFrame]) -> Optional[np.ndarray]:
    """One stratum code ``0..K-1`` per row from the covariate columns (observed combinations only)."""
    if Z is None or Z.shape[1] == 0:
        return None
    arr = np.asarray(Z, dtype=np.int64)
    _, codes = np.unique(arr, axis=0, return_inverse=True)
    return codes.reshape(-1).astype(np.int64)


def append_covariates(Xc: np.ndarray, Z) -> Tuple[np.ndarray, Optional[int]]:
    """``(X with the combined covariate code as last column, its column index)`` or ``(X, None)``."""
    if Z is None:
        return Xc, None
    z = Z if isinstance(Z, np.ndarray) and Z.ndim == 1 else combine_covariates(pd.DataFrame(Z))
    if len(z) != Xc.shape[0]:
        raise ValueError(f"adjust_for has {len(z)} rows but the data have {Xc.shape[0]}")
    return np.column_stack([Xc, z]).astype(np.int64), Xc.shape[1]


def covariate_frame(adjust_for, X: pd.DataFrame, n_states: int = 3, index=None) -> Tuple[Optional[pd.DataFrame],
                                                                                          List[str], List[str]]:
    """Resolve ``adjust_for`` for a data table: ``(Z, descriptions, names of data columns used)``."""
    if adjust_for is None:
        return None, [], []
    if isinstance(adjust_for, pd.DataFrame) and "adjust_for" in adjust_for.attrs:
        return adjust_for, list(adjust_for.attrs["adjust_for"]), []
    items = adjust_for if isinstance(adjust_for, (list, tuple)) else [adjust_for]
    used = [it for it in items if isinstance(it, str) and it in X.columns]
    Z, desc = make_covariates(adjust_for, X, index if index is not None else X.index, len(X), n_states)
    Z.attrs["adjust_for"] = desc
    return Z, desc, used


def strata_with(s: np.ndarray, z: Optional[np.ndarray]) -> np.ndarray:
    """Cross the strata ``s`` with the covariate code ``z`` (relabelled 0..K-1)."""
    if z is None:
        return s
    _, out = np.unique(s.astype(np.int64) * (int(z.max()) + 1) + z, return_inverse=True)
    return out.astype(np.int64)

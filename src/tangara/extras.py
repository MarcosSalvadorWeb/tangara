"""Extras: small helpers that go beyond the core of the package.

:func:`impute_missing` answers the question *can I use tangara for missing data?* with a simple example: once the
graph is known, a missing value of a variable can be filled from its conditional distribution given its neighbours
(its Markov blanket). This is a convenience, not a full missing-data method.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._parallel import default_rng as _default_rng

__all__ = ["impute_missing"]


def impute_missing(data: pd.DataFrame, graph=None, method: str = "mode", n_sweeps: int = 5, alpha: float = 1.0,
                   random_state=None) -> pd.DataFrame:
    """Fill missing discrete values from the estimated graph (simple example).

    1. the graph is estimated on the complete rows (or ``graph``, a GraphResult, is used);
    2. every missing value starts at the most frequent state of its variable;
    3. a few sweeps fill each missing value from ``P(x_v | neighbours)``, estimated on the complete rows with
       Laplace smoothing ``alpha``: its most probable state (``method="mode"``) or a random draw
       (``method="sample"``, a single stochastic imputation).

    Returns a copy of ``data`` with the values filled; ``out.attrs["imputed"]`` has the number of values filled per
    column. The states must already be discrete (run ``tg.prepare(data, missing="state")`` style coding first, but
    keep the missing values as NaN).

    When is it reasonable? When values are missing at random given the other variables (MAR) and few of them are
    missing (say < 10% per variable). The imputed values are *predictions*: refitting the graph on the filled table
    makes the dependence look stronger than it is, so use them for downstream tasks (tables, completing a series),
    not to re-estimate the graph. If the fact that a value is missing is informative, code it as a state instead.

    Examples
    --------
    >>> import tangara as tg
    >>> X = tg.load_example("social").X.astype(float)
    >>> X.iloc[5, 0] = np.nan
    >>> tg.impute_missing(X).isna().sum().sum()  # doctest: +SKIP
    0
    """
    from .api import fit_graph
    from .model import EmpiricalConditionalModel

    if method not in ("mode", "sample"):
        raise ValueError("method must be 'mode' or 'sample'")
    df = pd.DataFrame(data).copy()
    df.columns = [str(c) for c in df.columns]
    miss = df.isna()
    if not miss.any().any():
        df.attrs["imputed"] = {}
        return df
    complete = df[~miss.any(axis=1)]
    if len(complete) < 30:
        raise ValueError(f"only {len(complete)} complete rows: too few to estimate the graph used for the imputation")
    if graph is None:
        graph = fit_graph(complete.reset_index(drop=True))
    A = graph.adjacency
    coded = graph.X  # the complete rows, coded 0..K-1
    rng = _default_rng(random_state)
    # the codes of fit_graph are the positions of the sorted observed values (as in pd.Categorical)
    from_code = {c: list(pd.Categorical(complete[c]).categories) for c in df.columns}
    to_code = {c: {v: k for k, v in enumerate(from_code[c])} for c in df.columns}
    work = pd.DataFrame({c: df[c].map(to_code[c]) for c in df.columns})
    unknown = work.isna() & ~miss
    if unknown.any().any():
        bad = list(work.columns[unknown.any()])
        raise ValueError(f"values in {bad} never appear in the complete rows; code them first with tg.prepare")
    for c in df.columns:  # start at the most frequent state
        work[c] = work[c].fillna(int(coded[c].mode().iloc[0]))
    work = work.astype(int)
    models = {}
    for c in df.columns:
        nb = [u for u in A.columns if A.loc[c, u]]
        models[c] = EmpiricalConditionalModel(neighbors=nb, alpha=alpha).fit(coded, coded[c])
    cols = [c for c in df.columns if miss[c].any()]
    for _ in range(max(1, int(n_sweeps))):
        for c in cols:
            rows = miss[c].to_numpy()
            P = models[c].predict_proba(work.loc[rows])
            if method == "mode":
                new = np.asarray(models[c].classes_)[P.argmax(axis=1)]
            else:
                u = rng.random(len(P))[:, None]
                new = np.asarray(models[c].classes_)[(u > np.cumsum(P, axis=1)).sum(axis=1).clip(0, P.shape[1] - 1)]
            work.loc[rows, c] = new.astype(int)
    out = df.copy()
    for c in cols:
        rows = miss[c].to_numpy()
        out.loc[rows, c] = [from_code[c][k] for k in work.loc[rows, c]]
    out.attrs["imputed"] = {c: int(miss[c].sum()) for c in cols}
    return out

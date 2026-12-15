"""Turning raw series into discrete states, and adding temporal lags."""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Union

import numpy as np
import pandas as pd


def binarize(X, threshold: Union[str, float, Sequence[float]] = "median", fit_on: Optional[slice] = None):
    """Map each column to ``{0, 1}`` (1 above the threshold).

    Parameters
    ----------
    threshold : "median", "mean", float or one value per column
    fit_on : slice, optional
        Rows used to compute data-driven thresholds (e.g. ``slice(0, n_train)``
        to avoid look-ahead). Defaults to all rows.
    """
    df = pd.DataFrame(X).astype(float)
    ref = df.iloc[fit_on] if fit_on is not None else df
    if threshold == "median":
        thr = ref.median()
    elif threshold == "mean":
        thr = ref.mean()
    else:
        thr = pd.Series(np.broadcast_to(np.asarray(threshold, dtype=float), (df.shape[1],)), index=df.columns)
    out = (df > thr).astype(np.int64)
    return out if isinstance(X, pd.DataFrame) else out.to_numpy()


def discretize(X, n_states: int = 4, fit_on: Optional[slice] = None, missing: str = "raise"):
    """Quantile discretisation of each column into ``n_states`` levels.

    Columns with ``<= n_states`` distinct values are only re-coded.

    Parameters
    ----------
    n_states : number of levels (quantile bins)
    fit_on : rows used to compute the cut points (e.g. ``slice(0, n_train)`` to avoid look-ahead)
    missing : {"raise", "keep", "state"}
        What to do with missing values: ``"raise"`` (default) raises an error,
        ``"keep"`` keeps them as missing (nullable ``Int64`` columns; drop or
        impute them before fitting), ``"state"`` codes them as an extra level
        ``n_states`` (missingness becomes information).
    """
    if missing not in ("raise", "keep", "state"):
        raise ValueError("missing must be 'raise', 'keep' or 'state'")
    df = pd.DataFrame(X).astype(float)
    na = df.isna()
    if na.any().any() and missing == "raise":
        bad = ", ".join(f"{c} ({int(k)})" for c, k in na.sum().items() if k)
        raise ValueError(f"missing values in: {bad}. Use missing='keep' or 'state', or drop those rows first "
                         "(tg.impute_missing can fill them, as an extra).")
    ref = df.iloc[fit_on] if fit_on is not None else df
    out = pd.DataFrame(index=df.index)
    for col in df.columns:
        x = df[col].to_numpy()
        uniq = np.unique(ref[col].dropna())
        if len(uniq) <= n_states:
            codes = np.searchsorted(uniq, x).clip(0, max(len(uniq) - 1, 0))
        else:
            edges = np.unique(np.quantile(ref[col].dropna(), np.linspace(0, 1, n_states + 1)[1:-1]))
            codes = np.searchsorted(edges, x, side="right")
        codes = pd.array(codes, dtype="Int64")
        codes[na[col].to_numpy()] = pd.NA
        out[col] = codes
    if missing == "state":
        out = out.fillna(n_states)
    if not out.isna().any().any():
        out = out.astype(np.int64)
    return out if isinstance(X, pd.DataFrame) else out.to_numpy()


def prepare(data, n_states: int = 3, columns: Optional[Sequence] = None, missing: str = "drop",
            min_count: int = 5):
    """From raw data to the integer-coded table expected by :func:`tangara.fit_graph`.

    * numeric columns with more than ``n_states`` distinct values -> quantile bins (``n_states`` levels);
    * text / categorical / boolean columns and numeric columns with few values -> category codes
      (text is coded in alphabetical order; to control the order, e.g. low < mid < high, pass the
      column as an ordered ``pd.Categorical`` - the association column of the graph report is only
      meaningful for ordered codes);
    * missing values: ``"drop"`` the rows (default), code them as an extra ``"state"``, or ``"raise"``.

    Returns
    -------
    X : DataFrame of integer codes
    coding : DataFrame describing every column (type, states, meaning of each code, missing count),
        also available as ``X.attrs["coding"]``; print it with :func:`print_coding`.
    """
    if missing not in ("drop", "state", "raise"):
        raise ValueError("missing must be 'drop', 'state' or 'raise'")
    df = pd.DataFrame(data).copy()
    if columns is not None:
        df = df[list(columns)]
    df.columns = [str(c) for c in df.columns]
    if df.columns.duplicated().any():
        raise ValueError("duplicated column names")
    n_missing = df.isna().sum()
    if missing == "raise" and n_missing.any():
        raise ValueError("missing values in " + ", ".join(n_missing[n_missing > 0].index) + ". Use missing='drop' "
                         "(remove those rows) or missing='state' (code 'missing' as one more state).")
    keep = ~df.isna().any(axis=1) if missing == "drop" else pd.Series(True, index=df.index)
    df = df[keep]
    out, rows, labels = pd.DataFrame(index=df.index), [], {}
    for c in df.columns:
        x = df[c]
        numeric = pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x)
        if numeric and x.nunique() > n_states:
            q = np.unique(np.quantile(x.dropna(), np.linspace(0, 1, n_states + 1)[1:-1]))
            codes = pd.Series(np.searchsorted(q, x.to_numpy(), side="right"), index=x.index)
            bounds = np.concatenate([[x.min()], q, [x.max()]])
            meaning = [f"[{bounds[i]:.4g}, {bounds[i + 1]:.4g}{']' if i == len(q) else ')'}" for i in range(len(q) + 1)]
            kind = f"numeric -> {len(q) + 1} quantile bins"
        else:
            cat = pd.Categorical(x)
            codes = pd.Series(cat.codes, index=x.index)
            meaning = [str(v) for v in cat.categories]
            kind = "categorical" if not numeric else "numeric (few values) -> codes"
        codes = codes.where(x.notna(), -1)
        if missing == "state" and (codes < 0).any():
            codes = codes.where(codes >= 0, len(meaning))
            meaning = meaning + ["missing"]
        out[c] = codes.astype(np.int64)
        labels[c] = meaning
        counts = out[c].value_counts()
        rows.append({"variable": c, "type": kind, "states": len(meaning),
                     "codes": "; ".join(f"{i}={m}" for i, m in enumerate(meaning)),
                     "missing": int(n_missing[c]), "rare_states": int((counts < min_count).sum())})
    coding = pd.DataFrame(rows)
    coding.attrs["rows_dropped"] = int((~keep).sum())
    out = out.reset_index(drop=True)
    out.attrs["coding"] = coding
    out.attrs["state_labels"] = labels
    return out, coding


def print_coding(coding) -> str:
    """Formatted report of the coding returned by :func:`prepare`."""
    from ._report import Report

    r = Report("Data preparation", "how each raw column was turned into discrete states")
    r.kv("rows dropped (missing)", coding.attrs.get("rows_dropped", 0))
    r.table(coding, max_rows=200)
    if (coding["rare_states"] > 0).any():
        r.warning("some states have fewer than 5 observations; consider fewer states for those variables.")
    r.reading("the graph is about these coded variables. Check that conclusions do not depend on the number "
              "of states (fit again with n_states = 2 and 4 and compare the graphs with tg.jaccard).")
    text = str(r)
    print(text)
    return text


def add_lags(
    X,
    lags: Iterable[int] = (1,),
    y=None,
    y_lags: Iterable[int] = (),
    dropna: bool = True,
    y_name: str = "y",
):
    """Append lagged copies of the columns (and optionally of the target).

    Lagged variables can then be candidates for the neighbourhood, which turns
    the selector into an estimator of a *temporal* Markov graph
    (``x_{t-l}`` and ``y_{t-l}`` as possible neighbours of ``y_t``).

    Returns
    -------
    X_lagged : DataFrame
        Columns named ``"<col>"`` for lag 0 and ``"<col>_lag<l>"`` otherwise.
    y_aligned : ndarray, only when ``y`` is given
        Target aligned with the rows kept.
    """
    df = pd.DataFrame(X).copy()
    df.columns = [str(c) for c in df.columns]
    parts = [df]
    for lag in lags:
        if lag == 0:
            continue
        parts.append(df.shift(lag).add_suffix(f"_lag{lag}"))
    if y is not None:
        ys = pd.Series(np.asarray(y).ravel(), index=df.index)
        for lag in y_lags:
            if lag <= 0:
                raise ValueError("y_lags must be positive (lag 0 would leak the target).")
            parts.append(ys.shift(lag).rename(f"{y_name}_lag{lag}").to_frame())
    out = pd.concat(parts, axis=1)
    keep = out.notna().all(axis=1) if dropna else np.ones(len(out), dtype=bool)
    out = out[keep]
    if dropna:
        out = out.astype(np.int64)
    if y is None:
        return out.reset_index(drop=True)
    return out.reset_index(drop=True), np.asarray(y).ravel()[np.asarray(keep)]

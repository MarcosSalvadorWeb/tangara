"""Getting data into the format of tangara.

tangara works with ONE wide table: one row per observation (in time order for a time series), one column per
variable, every value a discrete state. Real data rarely arrive like that. This module turns the common layouts
into it and explains every change it makes:

* :func:`format_data` - a wide table with a date/time column, numbers written as text (``"1,5"``), yes/no
  answers in several spellings, identifier and constant columns: cleaned, sorted and reported;
* :func:`from_long` - a long table (one row per time x variable, e.g. ``date, asset, move``) pivoted to wide;
* :func:`passes_to_table` / :func:`events_to_table` - a list of interactions (passer -> receiver, sender ->
  recipient) cut into time slots of 0/1 involvement.

Messages are warnings that never stop the work; errors (raised by ``fit_graph`` and friends) always say which
column has which problem and the command that fixes it.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from ._report import Report, ReportMixin

__all__ = ["format_data", "from_long", "FormattedData", "TangaraDataWarning"]

_YES = {"yes", "y", "sim", "s", "true", "t", "verdadeiro", "v", "1"}
_NO = {"no", "n", "nao", "não", "false", "f", "falso", "0"}
_NUM = re.compile(r"^\s*[-+]?(\d{1,3}(\.\d{3})+|\d+)(,\d+)?\s*$")       # 1.234,5 or 12,5 (decimal comma)
_NUM_DOT = re.compile(r"^\s*[-+]?\d+(\.\d+)?([eE][-+]?\d+)?\s*$")


class TangaraDataWarning(UserWarning):
    """A problem in the input data that tangara works around (or that may bias the results)."""


def data_warning(msg: str, stacklevel: int = 3) -> None:
    warnings.warn(msg, TangaraDataWarning, stacklevel=stacklevel)


@dataclass(eq=False)
class FormattedData(ReportMixin):
    """Output of :func:`format_data`: the cleaned table and the log of every change."""

    X: pd.DataFrame
    changes: List[str] = field(default_factory=list)
    dropped: List[str] = field(default_factory=list)

    def _build_report(self) -> Report:
        r = Report("Data formatting", "what format_data changed to put the table in the format of tangara")
        r.kv("rows x columns", f"{self.X.shape[0]} x {self.X.shape[1]}")
        r.kv("index", type(self.X.index).__name__ + (f" ({self.X.index.name})" if self.X.index.name else ""))
        if self.dropped:
            r.kv("columns dropped", ", ".join(self.dropped))
        r.section("Changes")
        if self.changes:
            for c in self.changes:
                r.bullet(c)
        else:
            r.text("   none: the table was already in the expected format")
        r.reading("check the changes, then run tg.check_data(X) and tg.fit_graph(X) (or tg.prepare(X) first when "
                  "there are continuous columns or missing values).")
        return r


def _to_number(s: pd.Series, decimal: Optional[str]) -> Optional[pd.Series]:
    """Numbers stored as text: '1,5', '1.234,5' (decimal comma) or '1.5' -> float; None if not numeric."""
    x = s.dropna().astype(str).str.strip()
    if len(x) == 0:
        return None
    if decimal == "," or (decimal is None and x.str.match(_NUM).mean() > 0.95 and x.str.contains(",").any()):
        if x.str.match(_NUM).mean() > 0.95:
            return pd.to_numeric(s.astype(str).str.strip().str.replace(".", "", regex=False)
                                 .str.replace(",", ".", regex=False), errors="coerce").where(s.notna())
    if x.str.match(_NUM_DOT).mean() > 0.95:
        return pd.to_numeric(s, errors="coerce")
    return None


def format_data(data, time: Optional[str] = None, drop: Optional[Sequence[str]] = None, decimal: Optional[str] = None,
                drop_constant: bool = True, drop_identifiers: bool = True, show: bool = True) -> FormattedData:
    """Clean a table and put it in the format of tangara, saying what was changed.

    Parameters
    ----------
    data : DataFrame
    time : name of a date/time (or numeric time) column. It becomes the index, rows are sorted by it, and
        duplicated or irregular times are reported.
    drop : columns to remove (e.g. identifiers, free text)
    decimal : ``","`` to read numbers written with a decimal comma (``"1,5"``); detected automatically otherwise
    drop_constant, drop_identifiers : remove constant columns and text columns with one value per row
    show : print the report

    Notes
    -----
    What the function does:

    * text that is really numbers (``"1,5"``, ``"1.234,5"``, ``"2.75"``) becomes numbers;
    * yes/no answers in any spelling (``Sim``, ``sim``, ``S``, ``yes``, ``TRUE``, ``1``) become booleans;
    * extra spaces and upper/lower-case variants of the same category are merged (``" Bom"``, ``"bom"``);
    * identifier and constant columns are removed (they carry no dependence);
    * the time column becomes a sorted index.

    It never fills missing values; ``tg.check_data`` says what to do with them.

    Examples
    --------
    >>> raw = pd.DataFrame({"dia": ["02/01/2024", "01/01/2024"], "humor": [" Bom", "bom"], "sono": ["7,5", "6"]})
    >>> out = format_data(raw, time="dia", show=False)
    >>> out.X["sono"].tolist(), out.X["humor"].tolist()
    ([6.0, 7.5], ['bom', 'bom'])
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("format_data expects a pandas DataFrame (e.g. pd.read_csv('file.csv')); got "
                        f"{type(data).__name__}")
    df = data.copy()
    df.columns = [str(c).strip() for c in df.columns]
    changes, dropped = [], []
    if drop:
        missing = [c for c in drop if c not in df.columns]
        if missing:
            raise ValueError(f"drop: columns not found: {missing}; the columns are {list(df.columns)}")
        df = df.drop(columns=list(drop))
        dropped += list(drop)
    if time is not None:
        if time not in df.columns:
            raise ValueError(f"time={time!r} is not a column; the columns are {list(df.columns)}")
        t = df[time]
        if not pd.api.types.is_numeric_dtype(t):
            parsed = pd.to_datetime(t, errors="coerce", dayfirst=True)
            bad = int(parsed.isna().sum() - t.isna().sum())
            if bad > len(t) / 2:
                raise ValueError(f"the time column {time!r} could not be read as dates (e.g. {t.iloc[0]!r}); give "
                                 "it as dates (2024-01-31 or 31/01/2024) or as numbers")
            if bad:
                changes.append(f"{bad} values of {time!r} are not dates and their rows were removed")
            t = parsed
            changes.append(f"{time!r} read as dates (day first: 01/02/2024 = 1 February)")
        df = df.drop(columns=[time])
        df.index = pd.Index(t, name=time)
        df = df[df.index.notna()]
        if not df.index.is_monotonic_increasing:
            df = df.sort_index(kind="stable")
            changes.append(f"rows sorted by {time!r} (they were not in time order)")
        dup = int(df.index.duplicated().sum())
        if dup:
            changes.append(f"{dup} repeated times in {time!r}: kept as separate rows; if they are repeated "
                           "measurements, aggregate them first (e.g. df.groupby(time).last())")
        if isinstance(df.index, pd.DatetimeIndex) and len(df) > 3 and not dup:
            gaps = df.index.to_series().diff().dropna()
            if gaps.nunique() > 1 and (gaps.max() > 5 * gaps.median()):
                changes.append(f"irregular spacing in {time!r} (typical step {gaps.median()}, largest gap "
                               f"{gaps.max()}): fine for the graph, but block lengths count rows, not time")
    for c in list(df.columns):
        x = df[c]
        if x.dtype == object or pd.api.types.is_string_dtype(x):
            num = _to_number(x, decimal)
            if num is not None:
                df[c] = num
                changes.append(f"{c!r}: numbers written as text converted to numbers"
                               + (" (decimal comma)" if x.astype(str).str.contains(",").any() else ""))
                continue
            low = x.dropna().astype(str).str.strip().str.lower()
            if len(low) and set(low.unique()) <= (_YES | _NO) and low.nunique() >= 2 and not set(low) <= {"0", "1"}:
                df[c] = x.map(lambda v: np.nan if pd.isna(v) else str(v).strip().lower() in _YES).astype("boolean")
                changes.append(f"{c!r}: yes/no answers ({', '.join(sorted(set(x.dropna().astype(str))))[:60]}) "
                               "converted to True/False")
                continue
            stripped = x.where(x.isna(), x.astype(str).str.strip())
            canon = stripped.where(stripped.isna(), stripped.astype(str).str.lower())
            if canon.nunique() < stripped.nunique() or (stripped != x).fillna(False).any():
                merged = stripped.nunique() - canon.nunique()
                df[c] = canon
                changes.append(f"{c!r}: spaces and upper/lower case unified"
                               + (f" ({merged} spelling variants merged)" if merged else ""))
    if drop_identifiers:
        for c in list(df.columns):
            x = df[c]
            if not pd.api.types.is_numeric_dtype(x) and x.nunique() > max(20, len(x) // 5):
                df = df.drop(columns=[c])
                dropped.append(c)
                changes.append(f"{c!r} removed: {x.nunique()} different texts in {len(x)} rows looks like an "
                               "identifier or free text, not a state")
    if drop_constant:
        for c in list(df.columns):
            if df[c].nunique(dropna=True) < 2:
                df = df.drop(columns=[c])
                dropped.append(c)
                changes.append(f"{c!r} removed: constant (it carries no dependence)")
    out = FormattedData(df, changes, dropped)
    df.attrs["format_log"] = changes
    if show:
        out.report()
    return out


def from_long(data: pd.DataFrame, time: str, variable: str, value: str, agg: str = "last") -> pd.DataFrame:
    """Pivot a long table (one row per time x variable) into the wide table of tangara.

    >>> long = pd.DataFrame({"date": ["d1", "d1", "d2", "d2"], "asset": ["A", "B", "A", "B"],
    ...                      "move": ["up", "down", "up", "up"]})
    >>> from_long(long, time="date", variable="asset", value="move").to_dict("list")
    {'A': ['up', 'up'], 'B': ['down', 'up']}

    Repeated (time, variable) pairs are reduced by ``agg`` (``"last"``, ``"first"``, or any pandas aggregation
    such as ``"mean"`` or ``"max"``), and the number of repeats is reported as a warning.
    """
    for c in (time, variable, value):
        if c not in data.columns:
            raise ValueError(f"{c!r} is not a column; the columns are {list(data.columns)}")
    rep = int(data.duplicated([time, variable]).sum())
    if rep:
        data_warning(f"{rep} repeated ({time}, {variable}) pairs reduced with agg={agg!r}")
    wide = data.pivot_table(index=time, columns=variable, values=value, aggfunc=agg)
    wide.columns = [str(c) for c in wide.columns]
    wide.columns.name = None
    holes = int(wide.isna().sum().sum())
    if holes:
        data_warning(f"{holes} (time, variable) combinations have no value and are missing in the wide table; "
                     "see tg.check_data for what to do with them")
    return wide.sort_index()

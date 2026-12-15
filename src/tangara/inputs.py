"""Checking input data and exporting graphs.

* :func:`check_data` - a diagnosis of a data table before any fit: what each column is, how it
  would be coded, and what to change, with a verdict ``ok`` / ``needs preparation`` / ``unusable``.
* :func:`input_format` - the expected layout of the data, with a small example.
* :func:`export_graph` - write an estimated graph to GraphML, GEXF, CSV, JSON or a NetworkX object,
  the formats read by Gephi, Cytoscape, igraph, R and NetworkX.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ._report import Report, ReportMixin

__all__ = ["check_data", "DataCheck", "input_format", "export_graph"]

_FORMAT = """\
tangara expects ONE TABLE (pandas DataFrame):

  * one row per observation, in time order for a time series (the index may be dates);
  * one column per variable (the nodes of the graph), at least 2 columns;
  * every value a DISCRETE STATE: integers (0/1, 1..5, -1/0/1), text or categories
    ("low", "mid", "high"), or booleans. No missing values.

Other layouts:
  * a date column            -> tg.format_data(data, time="date")      (index, sorted)
  * numbers as text "1,5"    -> tg.format_data(data)                   (read as numbers)
  * long table (date, variable, value) -> tg.from_long(data, time=..., variable=..., value=...)
  * a list of events (who interacted with whom, when) -> tg.events_to_table(events, slot=...)

Example (3 variables, 5 time points):

               mood  sleep  exercise
  2024-01-01   good   long        no
  2024-01-02    bad  short        no
  2024-01-03   good   long       yes
  2024-01-04   good  short       yes
  2024-01-05    bad  short        no

Continuous columns (prices, temperatures) must be discretised first:

  X, coding = tg.prepare(raw_data, n_states=3)   # quantile bins + text codes + missing values
  result = tg.fit_graph(X)

Check a table before fitting with tg.check_data(raw_data). Missing values: drop the rows or make
'missing' a state (tg.prepare(..., missing='drop' | 'state')).
"""


def input_format(show: bool = True) -> str:
    """Print (and return) the expected layout of the input data, with an example."""
    if show:
        print(_FORMAT)
    return _FORMAT


@dataclass(eq=False)
class DataCheck(ReportMixin):
    """Output of :func:`check_data`.

    Attributes
    ----------
    table : DataFrame, one row per column of the data (kind, states, missing, action)
    verdict : ``"ok"`` (fit_graph accepts it as is), ``"needs preparation"`` (run ``tg.prepare``)
        or ``"unusable"`` (fewer than 2 usable variables or too few rows)
    issues : list of messages, most important first
    n_rows, n_cols : shape of the data
    """

    table: pd.DataFrame
    verdict: str
    issues: list = field(default_factory=list)
    n_rows: int = 0
    n_cols: int = 0
    time_index: str = ""

    @property
    def ok(self) -> bool:
        return self.verdict == "ok"

    def _build_report(self) -> Report:
        r = Report("Data check", "is this table ready for tg.fit_graph?")
        r.kv("rows x columns", f"{self.n_rows} x {self.n_cols}")
        r.kv("index", self.time_index)
        r.kv("verdict", self.verdict.upper())
        r.section("Columns")
        r.table(self.table, max_rows=60)
        if self.issues:
            r.section("What to do")
            for s in self.issues:
                r.bullet(s)
        if self.verdict == "ok":
            r.reading("every column is a discrete state with no missing values: call tg.fit_graph(X) directly.")
        elif self.verdict == "needs preparation":
            r.reading("run X, coding = tg.prepare(data, n_states=3) (it discretises continuous columns, codes text "
                      "and handles missing values), then tg.fit_graph(X). tg.input_format() shows the expected "
                      "layout.")
        else:
            r.reading("the table cannot be used as it is; see 'What to do'. tg.input_format() shows the expected "
                      "layout.")
        return r

    def plot(self):
        """Bar chart of the number of states per column, coloured by kind."""
        import matplotlib.pyplot as plt

        from .palettes import ACTIVE

        t = self.table
        kinds = list(dict.fromkeys(t["kind"]))
        col = {k: ACTIVE[i % len(ACTIVE)] for i, k in enumerate(kinds)}
        fig, ax = plt.subplots(figsize=(max(5, 0.45 * len(t) + 2), 3.2))
        ax.bar(range(len(t)), t["states"].clip(upper=30), color=[col[k] for k in t["kind"]])
        ax.set_xticks(range(len(t)), t["column"], rotation=45, ha="right")
        ax.set_ylabel("distinct values (capped at 30)")
        for k in kinds:
            ax.bar([], [], color=col[k], label=k)
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        return fig


def check_data(data, n_states: int = 3, max_states: int = 12) -> DataCheck:
    """Diagnose a data table before estimating a graph.

    For every column it reports the kind (integer states, text, boolean, continuous, identifier-like,
    constant), the number of distinct values, missing values, rare states and what ``tg.prepare`` would
    do with it. The verdict tells whether :func:`tangara.fit_graph` accepts the table as is.

    Parameters
    ----------
    data : DataFrame (or array) - rows = observations (time), columns = variables
    n_states : number of bins ``tg.prepare`` would use for continuous columns
    max_states : above this many states a discrete column is flagged (sparse conditional tables)

    Examples
    --------
    >>> import pandas as pd, tangara as tg
    >>> chk = tg.check_data(pd.DataFrame({"a": [0, 1, 1, 0], "b": ["x", "y", "y", "x"]}))
    >>> chk.verdict
    'ok'
    """
    if isinstance(data, (pd.Series,)):
        data = data.to_frame()
    if not isinstance(data, pd.DataFrame):
        arr = np.asarray(data)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2:
            raise TypeError(f"data must be a table (2-D); got an array of shape {arr.shape}. " + _FORMAT)
        data = pd.DataFrame(arr, columns=[f"x{j}" for j in range(arr.shape[1])])
    n, p = data.shape
    rows, issues = [], []
    need_prep = unusable = False
    for c in data.columns:
        x = data[c]
        miss = int(x.isna().sum())
        xv = x.dropna()
        k = int(xv.nunique())
        is_bool = pd.api.types.is_bool_dtype(x)
        is_num = pd.api.types.is_numeric_dtype(x) and not is_bool
        if k < 2:
            kind, action = "constant", "drop (no information)"
            issues.append(f"{c!r} is constant: remove it (X = X.drop(columns=[{str(c)!r}])).")
        elif is_num and not np.all(np.mod(xv.to_numpy(float), 1) == 0):
            kind = "continuous"
            action = f"quantile bins ({n_states} states)"
            need_prep = True
        elif is_num:
            kind = "integer states" if k <= max_states else "integer, many values"
            action = "use as is" if k <= max_states else f"many states: bin to {n_states}"
            if k > max_states:
                need_prep = True
        elif is_bool:
            kind, action = "boolean", "use as is (False=0, True=1)"
        else:
            from .formatting import _to_number

            if _to_number(x, None) is not None:
                kind, action = "numbers as text", "tg.format_data converts them"
                issues.append(f"{c!r} holds numbers written as text (e.g. {xv.iloc[0]!r}): tg.format_data(data) reads "
                              "them (also with a decimal comma).")
                need_prep = True
            elif xv.astype(str).str.strip().str.lower().nunique() < k:
                kind, action = "text (spelling variants)", "tg.format_data unifies them"
                issues.append(f"{c!r} has spelling variants of the same value (spaces, upper/lower case): "
                              "tg.format_data(data) unifies them.")
                need_prep = True
            elif k > max(20, n // 5):
                kind, action = "identifier/free text", "drop or group values"
                issues.append(f"{c!r} has {k} distinct text values in {n} rows: it looks like an identifier or free "
                              "text. Drop it or group its values before fitting.")
                need_prep = True
            else:
                kind = "categorical" if isinstance(x.dtype, pd.CategoricalDtype) else "text"
                action = "codes (alphabetical; use an ordered Categorical to fix the order)"
        counts = xv.value_counts()
        rare = int((counts < 5).sum()) if kind not in ("continuous", "identifier/free text") else 0
        if miss:
            need_prep = True
        rows.append({"column": str(c), "kind": kind, "dtype": str(x.dtype), "states": k, "missing": miss,
                     "rare states": rare, "action": action})
    tab = pd.DataFrame(rows)
    miss_cols = tab.loc[tab["missing"] > 0, "column"].tolist()
    if miss_cols:
        issues.insert(0, f"missing values in {', '.join(miss_cols)}: tangara needs complete rows. Drop them "
                         "(tg.prepare(data, missing='drop')) or, if being missing is informative, make it a state "
                         "(missing='state'). Filling them in is an extra: see tg.impute_missing.")
    cont = tab.loc[tab["kind"] == "continuous", "column"].tolist()
    if cont:
        issues.insert(0, f"continuous columns {', '.join(cont)}: discretise them with tg.prepare(data, "
                         f"n_states={n_states}) (or tg.preprocessing.binarize).")
    if (tab["rare states"] > 0).any():
        issues.append("some states have fewer than 5 observations ("
                      + ", ".join(tab.loc[tab["rare states"] > 0, "column"]) + "): merge them or use fewer states.")
    usable = tab["kind"].isin(["integer states", "boolean", "text", "categorical", "continuous",
                               "integer, many values", "numbers as text", "text (spelling variants)"]).sum()
    if usable < 2:
        unusable = True
        issues.insert(0, f"only {usable} usable variable(s): a graph needs at least 2 columns.")
    if n < 30:
        unusable = True
        issues.insert(0, f"only {n} rows: too few to estimate conditional dependence (aim for hundreds).")
    elif n < 200:
        issues.append(f"{n} rows is little data: expect a sparse graph and wide intervals.")
    if isinstance(data.index, pd.DatetimeIndex):
        idx = "dates" + ("" if data.index.is_monotonic_increasing else " (NOT sorted: sort with data.sort_index())")
        if not data.index.is_monotonic_increasing:
            issues.insert(0, "the date index is not in increasing order; sort it (data.sort_index()) so that the "
                             "time-series tools see the right order.")
    else:
        idx = type(data.index).__name__
    if tab["kind"].eq("constant").any() and not unusable:
        need_prep = True
    verdict = "unusable" if unusable else ("needs preparation" if need_prep else "ok")
    return DataCheck(tab, verdict, issues, n, p, idx)


# --------------------------------------------------------------------------- export
def _graph_frame(graph):
    """(names, edge DataFrame, node DataFrame) from a GraphResult, adjacency DataFrame or networkx graph."""
    import networkx as nx

    if isinstance(graph, nx.Graph):
        G = graph
    elif hasattr(graph, "to_networkx"):
        G = graph.to_networkx()
    else:
        A = pd.DataFrame(graph)
        G = nx.Graph()
        G.add_nodes_from(map(str, A.index))
        a = A.to_numpy()
        for i, u in enumerate(A.index):
            for j in range(i + 1, len(A)):
                if a[i, j]:
                    G.add_edge(str(u), str(A.columns[j]), weight=float(a[i, j]))
    return G


def export_graph(graph, path: Optional[str] = None, format: Optional[str] = None, communities=None,
                 node_data: Optional[pd.DataFrame] = None):
    """Write a graph to a file (or return a NetworkX graph).

    Parameters
    ----------
    graph : GraphResult, adjacency DataFrame or networkx graph
    path : output file. The extension picks the format: ``.graphml`` (Gephi, Cytoscape, igraph, R),
        ``.gexf`` (Gephi), ``.csv`` (edge list), ``.json`` (node-link, for D3/JavaScript) or ``.gml``.
        Without ``path`` the NetworkX graph is returned.
    format : override the extension ({"graphml", "gexf", "csv", "json", "gml", "networkx"})
    communities : optional :class:`~tangara.Communities` (or a Series node -> label) stored as a node
        attribute ``community``
    node_data : optional DataFrame indexed by node with extra node attributes (e.g. centralities)

    Edge attributes: strength (pseudo-log-likelihood drop), cmi, association and sign when ``graph``
    is a GraphResult. Missing values are written as empty/omitted (GraphML has no NaN).
    """
    import json

    import networkx as nx

    G = _graph_frame(graph).copy()
    if communities is not None:
        lab = communities.labels if hasattr(communities, "labels") else pd.Series(communities)
        for node, c in lab.items():
            if node in G:
                G.nodes[node]["community"] = str(c)
    if node_data is not None:
        for node, row in node_data.iterrows():
            if node in G:
                for k, v in row.items():
                    G.nodes[node][str(k)] = v
    # GraphML/GEXF only take str/int/float/bool attributes without NaN
    for _, _, d in G.edges(data=True):
        for k in list(d):
            v = d[k]
            if isinstance(v, (np.floating, float)):
                if np.isfinite(v):
                    d[k] = float(v)
                else:
                    del d[k]
            elif isinstance(v, (np.integer,)):
                d[k] = int(v)
            elif isinstance(v, (np.bool_,)):
                d[k] = bool(v)
            elif not isinstance(v, (int, float, str, bool)):
                d[k] = str(v)
    for _, d in G.nodes(data=True):
        for k in list(d):
            v = d[k]
            if isinstance(v, (np.floating, float)):
                if np.isfinite(v):
                    d[k] = float(v)
                else:
                    del d[k]
            elif isinstance(v, np.integer):
                d[k] = int(v)
            elif not isinstance(v, (int, float, str, bool)):
                d[k] = str(v)
    fmt = (format or (Path(path).suffix.lstrip(".") if path else "networkx")).lower()
    if fmt in ("networkx", "nx"):
        return G
    if path is None:
        raise ValueError("give a path to write a file (or format='networkx' to get the graph object)")
    if fmt == "graphml":
        nx.write_graphml(G, path)
    elif fmt == "gexf":
        nx.write_gexf(G, path)
    elif fmt == "gml":
        nx.write_gml(G, path)
    elif fmt == "csv":
        rows = [{"source": u, "target": v, **d} for u, v, d in G.edges(data=True)]
        pd.DataFrame(rows, columns=["source", "target"] + sorted({k for r in rows for k in r} - {"source", "target"})
                     ).to_csv(path, index=False)
    elif fmt == "json":
        Path(path).write_text(json.dumps(nx.node_link_data(G, edges="links"), indent=1, default=str), encoding="utf-8")
    else:
        raise ValueError(f"unknown format {fmt!r}; use graphml, gexf, gml, csv, json or networkx")
    return str(path)

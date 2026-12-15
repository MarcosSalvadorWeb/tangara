"""Plain-text reports with a consistent layout.

Every result object of :mod:`tangara` prints through :class:`Report`, so all
console outputs share the same look::

    ==============================================================================
     tangara | Graph estimate
    ==============================================================================
     method ................ global (Leonardi & Severino, 2023)
     observations .......... 4000
    ------------------------------------------------------------------------------
     Edges (strongest first)
    ------------------------------------------------------------------------------
       u      v      strength
       -----  -----  --------
       Ana    Bia       41.20
    ------------------------------------------------------------------------------
     > Reading: the strength is the drop in pseudo-log-likelihood when the edge
       is removed; larger means the edge carries more information.
    ==============================================================================

Only ASCII characters are used so the output looks the same in terminals,
notebooks, log files and Windows consoles.
"""

from __future__ import annotations

import textwrap
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

WIDTH = 78


def _fmt_value(v, floatfmt: str = ".3f") -> str:
    if v is None or v is pd.NA:
        return "-"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "nan" if np.isnan(v) else ("inf" if v > 0 else "-inf")
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e6):
            return f"{v:.2e}"
        return format(float(v), floatfmt)
    if isinstance(v, (tuple, list)) and all(isinstance(x, (float, np.floating, int, np.integer)) for x in v):
        return "(" + ", ".join(_fmt_value(x, floatfmt) for x in v) + ")"
    return str(v)


def format_pvalue(p: float, n_perm: Optional[int] = None, floor: Optional[float] = None) -> str:
    """``p < 0.001`` style; at the Monte Carlo floor (``1/(n_perm+1)``, or ``floor``) shows ``<= floor``."""
    if p is None or not np.isfinite(p):
        return "-"
    if floor is None and n_perm is not None:
        floor = 1.0 / (n_perm + 1)
    if floor is not None and p <= floor + 1e-12:
        return f"<= {floor:.4f}"
    if p < 0.001:
        return "< 0.001"
    return f"{p:.3f}"


def stars(p: float) -> str:
    """Significance code as in R: *** 0.001, ** 0.01, * 0.05, . 0.1."""
    if p is None or not np.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "." if p < 0.1 else ""


def format_table(df: pd.DataFrame, floatfmt: str = ".3f", index: bool = False, max_rows: Optional[int] = 25,
                 indent: int = 3, col_floatfmt: Optional[dict] = None, max_colwidth: int = 40) -> str:
    """Aligned plain-text table: numbers right-aligned, text left-aligned, dashed header rule."""
    col_floatfmt = col_floatfmt or {}
    d = df.reset_index() if index else df
    truncated = 0
    if max_rows is not None and len(d) > max_rows:
        truncated = len(d) - max_rows
        d = d.iloc[:max_rows]
    cols = [str(c) for c in d.columns]
    cells, numeric = [], []
    for c, name in zip(d.columns, cols):
        col = d[c]
        is_num = pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col)
        numeric.append(is_num)
        ff = col_floatfmt.get(name, floatfmt)
        vals = [_fmt_value(v, ff) for v in col.tolist()]
        cells.append([x if len(x) <= max_colwidth else x[: max_colwidth - 3] + "..." for x in vals])
    widths = [max([len(n)] + [len(x) for x in cl]) for n, cl in zip(cols, cells)]
    pad = " " * indent

    def line(vals):
        out = []
        for v, w, num in zip(vals, widths, numeric):
            out.append(v.rjust(w) if num else v.ljust(w))
        return (pad + "  ".join(out)).rstrip()

    rows = [line(cols), pad + "  ".join("-" * w for w in widths)]
    for i in range(len(d)):
        rows.append(line([cl[i] for cl in cells]))
    if truncated:
        rows.append(pad + f"... {truncated} more rows (see the DataFrame attribute for the full table)")
    return "\n".join(rows)


class Report:
    """Builder for the text reports printed by result objects.

    Examples
    --------
    >>> r = Report("Graph estimate")
    >>> r.kv("method", "global")
    >>> r.section("Edges")
    >>> r.table(pd.DataFrame({"u": ["a"], "v": ["b"], "strength": [1.5]}))
    >>> print(r)  # doctest: +SKIP
    """

    def __init__(self, title: str, subtitle: Optional[str] = None, width: int = WIDTH):
        self.width = width
        self.lines = ["=" * width, f" tangara | {title}"]
        if subtitle:
            self.lines += textwrap.wrap(subtitle, width - 2, initial_indent=" ", subsequent_indent=" ")
        self.lines.append("=" * width)
        self._key_width = 24
        # structured copy of the content, for export to Markdown, HTML and LaTeX
        self.title, self.subtitle = title, subtitle
        self.blocks = []

    # ----------------------------------------------------------------- blocks
    def section(self, name: str) -> "Report":
        self.blocks.append(("section", name))
        self.lines += ["-" * self.width, f" {name}", "-" * self.width]
        return self

    def kv(self, key: str, value, floatfmt: str = ".3f", key_width: Optional[int] = None) -> "Report":
        kw = key_width or self._key_width
        dots = "." * max(2, kw - len(key))
        val = _fmt_value(value, floatfmt)
        self.blocks.append(("kv", (key, val)))
        head = f" {key} {dots} "
        wrapped = textwrap.wrap(val, self.width - len(head)) or [""]
        self.lines.append(head + wrapped[0])
        self.lines += [" " * len(head) + w for w in wrapped[1:]]
        return self

    def kvs(self, items: Iterable, floatfmt: str = ".3f") -> "Report":
        for k, v in (items.items() if isinstance(items, dict) else items):
            self.kv(k, v, floatfmt)
        return self

    def table(self, df: pd.DataFrame, floatfmt: str = ".3f", index: bool = False, max_rows: Optional[int] = 25,
              col_floatfmt: Optional[dict] = None) -> "Report":
        if df is None or len(df) == 0:
            self.blocks.append(("text", "(empty)"))
            self.lines.append("   (empty)")
        else:
            self.blocks.append(("table", (df.reset_index() if index else df).head(max_rows or len(df)).copy(),
                                floatfmt, col_floatfmt or {}))
            self.lines.append(format_table(df, floatfmt, index, max_rows, col_floatfmt=col_floatfmt))
        return self

    def text(self, s: str, indent: int = 1) -> "Report":
        self.blocks.append(("text", str(s)))
        for para in str(s).split("\n"):
            self.lines += textwrap.wrap(para, self.width - indent, initial_indent=" " * indent,
                                        subsequent_indent=" " * indent) or [""]
        return self

    def bullet(self, s: str) -> "Report":
        self.blocks.append(("bullet", s))
        self.lines += textwrap.wrap(s, self.width - 3, initial_indent="  * ", subsequent_indent="    ")
        return self

    def reading(self, s: str) -> "Report":
        """Interpretation note, printed as ``> Reading: ...``."""
        self.blocks.append(("reading", s))
        self.lines += textwrap.wrap("Reading: " + s, self.width - 3, initial_indent=" > ",
                                    subsequent_indent="   ")
        return self

    def warning(self, s: str) -> "Report":
        self.blocks.append(("warning", s))
        self.lines += textwrap.wrap("Warning: " + s, self.width - 3, initial_indent=" ! ",
                                    subsequent_indent="   ")
        return self

    def blank(self) -> "Report":
        self.lines.append("")
        return self

    def __str__(self) -> str:
        body = "\n".join(self.lines).split("\n")
        if body[-1] != "=" * self.width:
            body.append("=" * self.width)
        w = max(self.width, max(len(x) for x in body))  # widen the rules to the widest table
        rules = {"=" * self.width: "=" * w, "-" * self.width: "-" * w}
        return "\n".join(rules.get(x, x) for x in body)

    __repr__ = __str__

    # ----------------------------------------------------------------- export
    @staticmethod
    def _cells(df, floatfmt, col_floatfmt):
        cols = [str(c) for c in df.columns]
        rows = [[_fmt_value(v, col_floatfmt.get(c, floatfmt)) for v, c in zip(r, cols)]
                for r in df.itertuples(index=False)]
        return cols, rows

    def to_markdown(self) -> str:
        """The report as Markdown (GitHub flavour): headings, key-value list, pipe tables, quotes."""
        out = [f"## tangara | {self.title}"]
        if self.subtitle:
            out.append(f"*{self.subtitle}*")
        out.append("")
        for b in self.blocks:
            kind = b[0]
            if kind == "section":
                out += ["", f"### {b[1]}", ""]
            elif kind == "kv":
                out.append(f"- **{b[1][0]}**: {b[1][1]}")
            elif kind == "table":
                cols, rows = self._cells(*b[1:])
                out += ["", "| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
                out += ["| " + " | ".join(x.replace("|", "\\|") for x in r) + " |" for r in rows]
                out.append("")
            elif kind == "reading":
                out += ["", f"> **Reading.** {b[1]}", ""]
            elif kind == "warning":
                out += ["", f"> **Warning.** {b[1]}", ""]
            elif kind == "bullet":
                out.append(f"- {b[1]}")
            else:
                out += ["", b[1], ""]
        return "\n".join(out).replace("\n\n\n", "\n\n") + "\n"

    def to_html(self) -> str:
        """The report as a self-contained HTML fragment (a ``<div class="tangara-report">``)."""
        import html as _h

        e = _h.escape
        out = ['<div class="tangara-report">', f"<h3>tangara | {e(self.title)}</h3>"]
        if self.subtitle:
            out.append(f"<p><em>{e(self.subtitle)}</em></p>")
        dl = []

        def flush():
            if dl:
                out.append("<dl>" + "".join(dl) + "</dl>")
                dl.clear()

        for b in self.blocks:
            kind = b[0]
            if kind == "kv":
                dl.append(f"<dt>{e(b[1][0])}</dt><dd>{e(b[1][1])}</dd>")
                continue
            flush()
            if kind == "section":
                out.append(f"<h4>{e(b[1])}</h4>")
            elif kind == "table":
                cols, rows = self._cells(*b[1:])
                out.append("<table><thead><tr>" + "".join(f"<th>{e(c)}</th>" for c in cols) + "</tr></thead><tbody>"
                           + "".join("<tr>" + "".join(f"<td>{e(x)}</td>" for x in r) + "</tr>" for r in rows)
                           + "</tbody></table>")
            elif kind == "reading":
                out.append(f'<p class="reading"><strong>Reading.</strong> {e(b[1])}</p>')
            elif kind == "warning":
                out.append(f'<p class="warning"><strong>Warning.</strong> {e(b[1])}</p>')
            else:
                out.append(f"<p>{e(b[1])}</p>")
        flush()
        out.append("</div>")
        return "\n".join(out)

    def to_latex(self) -> str:
        """The report as LaTeX (booktabs tables; needs ``\\usepackage{booktabs}``)."""
        def t(x):
            rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
                   "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
            return "".join(rep.get(ch, ch) for ch in str(x))

        out = [f"\\subsection*{{tangara: {t(self.title)}}}"]
        if self.subtitle:
            out.append(f"\\textit{{{t(self.subtitle)}}}\n")
        items = []

        def flush():
            if items:
                out.append("\\begin{description}\n" + "\n".join(items) + "\n\\end{description}")
                items.clear()

        for b in self.blocks:
            kind = b[0]
            if kind == "kv":
                items.append(f"  \\item[{t(b[1][0])}] {t(b[1][1])}")
                continue
            flush()
            if kind == "section":
                out.append(f"\\paragraph{{{t(b[1])}}}")
            elif kind == "table":
                cols, rows = self._cells(*b[1:])
                out.append("\\begin{tabular}{" + "l" * len(cols) + "}\n\\toprule\n" + " & ".join(t(c) for c in cols)
                           + r" \\" + "\n\\midrule\n" + "\n".join(" & ".join(t(x) for x in r) + r" \\" for r in rows)
                           + "\n\\bottomrule\n\\end{tabular}\n")
            elif kind in ("reading", "warning"):
                out.append(f"\\textbf{{{'Reading' if kind == 'reading' else 'Warning'}.}} {t(b[1])}\n")
            else:
                out.append(t(b[1]) + "\n")
        flush()
        return "\n".join(out) + "\n"


import contextvars  # noqa: E402

_DETAILS = contextvars.ContextVar("tangara_report_details", default=False)


class ReportMixin:
    """Gives a result object ``print(obj)``, ``obj.report(plot=...)`` and Jupyter display.

    Subclasses implement ``_build_report() -> Report`` and, optionally,
    ``plot(**kwargs) -> Figure``.
    """

    def _build_report(self) -> Report:  # pragma: no cover - abstract
        raise NotImplementedError

    @property
    def _details(self) -> bool:
        """True while a detailed report is being built (a context variable: safe across threads)."""
        return bool(_DETAILS.get())

    def _text(self, details: bool = False) -> str:
        token = _DETAILS.set(bool(details))
        try:
            return str(self._build_report())
        finally:
            _DETAILS.reset(token)

    def __str__(self) -> str:
        return self._text(False)

    def _built(self, details: bool = False) -> Report:
        token = _DETAILS.set(bool(details))
        try:
            return self._build_report()
        finally:
            _DETAILS.reset(token)

    def to_markdown(self, details: bool = False) -> str:
        """The report as Markdown."""
        return self._built(details).to_markdown()

    def to_html(self, details: bool = False) -> str:
        """The report as an HTML fragment."""
        return self._built(details).to_html()

    def to_latex(self, details: bool = False) -> str:
        """The report as LaTeX (booktabs)."""
        return self._built(details).to_latex()

    def save_report(self, path, format: Optional[str] = None, details: bool = False, figure: bool = False,
                    dpi: int = 150) -> str:
        """Write the report to a file: ``.txt``, ``.md``, ``.html`` or ``.tex`` (from the extension or ``format``).

        With ``figure=True`` the figure of ``plot()`` is saved next to it (same name, ``.png``) and, for
        Markdown and HTML, linked from the report. Returns the path written.
        """
        from pathlib import Path

        path = Path(path)
        fmt = (format or path.suffix.lstrip(".") or "txt").lower()
        fmt = {"markdown": "md", "htm": "html", "latex": "tex", "text": "txt"}.get(fmt, fmt)
        if fmt not in ("txt", "md", "html", "tex"):
            raise ValueError("format must be 'txt', 'md', 'html' or 'tex'")
        text = {"txt": lambda: self._text(details), "md": lambda: self.to_markdown(details),
                "html": lambda: self.to_html(details), "tex": lambda: self.to_latex(details)}[fmt]()
        if figure:
            fig = self.plot()
            fig = getattr(fig, "figure", fig)
            png = path.with_suffix(".png")
            fig.savefig(png, dpi=dpi, bbox_inches="tight")
            if fmt == "md":
                text += f"\n![figure]({png.name})\n"
            elif fmt == "html":
                text = text.replace("</div>", f'<img src="{png.name}" alt="figure" style="max-width:100%"></div>')
            elif fmt == "tex":
                text += f"\n\\includegraphics[width=\\linewidth]{{{png.stem}}}\n"
        path.write_text(text, encoding="utf-8")
        return str(path)

    def report(self, plot: bool = False, show: bool = True, details: bool = False, **plot_kwargs):
        """Print the text report; with ``plot=True`` also draw the figure.

        Parameters
        ----------
        plot : bool, default=False
            Also produce the figure (``self.plot(**plot_kwargs)``).
        show : bool, default=True
            Print the report. With ``show=False`` nothing is printed and the
            text is returned instead (for files, logs, e-mails).
        details : bool, default=False
            The default report shows the main tests used in the literature. With
            ``details=True`` it adds the secondary diagnostics (alternative
            statistics, per-item p-values, extra columns).

        Returns
        -------
        show=True:  None, or the Figure when ``plot=True``
        show=False: the text, or (text, Figure) when ``plot=True``
        """
        text = self._text(details)
        fig = None
        if plot:
            fig = self.plot(**plot_kwargs)
            fig = getattr(fig, "figure", fig)
        if show:
            print(text)
            return fig
        return (text, fig) if plot else text

    def _repr_pretty_(self, p, cycle):  # IPython
        p.text(str(self) if not cycle else "...")


def summarize_columns(values: Sequence[float]) -> str:
    v = np.asarray(values, float)
    return f"mean {v.mean():.3f} | sd {v.std(ddof=1) if len(v) > 1 else 0:.3f} | range [{v.min():.3f}, {v.max():.3f}]"

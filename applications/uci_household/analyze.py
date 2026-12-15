"""Household electricity use: which parts of a house use power together?

Reproduces the article *Cozinha, lavanderia e aquecimento* (docs/report/v06/energia.tex) from the public UCI
*Individual Household Electric Power Consumption* data (one house near Paris, one reading per minute,
December 2006 to November 2010). Run from the repository root after ``pip install -e ".[all]"``::

    python applications/uci_household/analyze.py            # analysis, outputs in applications/uci_household/output
    python applications/uci_household/analyze.py --report   # also refresh the article's numbers, tables and figures

The raw file is downloaded on the first run (see download_data.py); if the download is blocked, place
``household_power_consumption.txt`` (or the original .zip) in ``applications/uci_household/data/raw/``.

Steps
-----
1. Daily energy of each circuit (kitchen, laundry, water heater and air conditioning, rest of the house), mean
   reactive power and mean voltage, from days with at least 75% of the minutes recorded.
2. Each daily series coded in three states by its terciles (low, medium, high day).
3. Conditional dependence graph (global estimator, penalty with the best temporal cross-validation score), with
   day of the week and quarter as covariates: they enter every conditional law but are not nodes, so the graph is
   not just "everything is high on Sundays" or "everything is high in winter". Two contrasts are also fitted: the
   same graph without the calendar, and the one-standard-error rule used in the other applications (which here
   returns the empty graph, because the cross-validation curve is flat after its minimum).
4. Serial dependence, moving-block bootstrap stability, and an interaction-change test between full years.
"""

from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "output"
REPORT = ROOT / "docs" / "report" / "v06"
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from download_data import DATA_DIR, DATA_PATH, download  # noqa: E402

import tangara as tg  # noqa: E402
from tangara.plotting import PALETTE, _style  # noqa: E402

MINUTES_PER_DAY = 24 * 60
MIN_DAILY_COVERAGE = 0.75
GRID = [0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5]
MIN_DAYS_PER_YEAR = 300  # the change test compares whole years only (2006 has two weeks)
LABELS = {"Kitchen": "Cozinha", "Laundry": "Lavanderia", "HeatingCooling": "Aquecedor e ar-condicionado",
          "Other": "Resto da casa", "ReactivePower": "Potência reativa", "Voltage": "Tensão"}
UNITS = {"Kitchen": "kWh/dia", "Laundry": "kWh/dia", "HeatingCooling": "kWh/dia", "Other": "kWh/dia",
         "ReactivePower": "kW", "Voltage": "V"}
NUMERIC = ["Global_active_power", "Global_reactive_power", "Voltage", "Sub_metering_1", "Sub_metering_2",
           "Sub_metering_3"]


def source_file() -> Path:
    """The raw text file: an existing copy, the .zip placed by hand, or a fresh download."""
    if DATA_PATH.exists():
        return DATA_PATH
    archives = sorted(DATA_DIR.glob("*.zip")) if DATA_DIR.exists() else []
    if archives:
        with zipfile.ZipFile(archives[0]) as z:
            member = next(n for n in z.namelist() if n.endswith("household_power_consumption.txt"))
            with z.open(member) as src, DATA_PATH.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        return DATA_PATH
    return download()


def load_daily() -> tuple[pd.DataFrame, dict]:
    """Minute readings -> coverage-checked daily energy per circuit, reactive power and voltage."""
    raw = pd.read_csv(source_file(), sep=";", na_values=["?"], low_memory=False,
                      dtype={"Date": str, "Time": str})
    when = pd.to_datetime(raw["Date"] + " " + raw["Time"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
    v = raw[NUMERIC].apply(pd.to_numeric, errors="coerce")
    v.index = pd.DatetimeIndex(when, name="date")
    v = v.loc[v.index.notna()].sort_index()
    # Sub-meters record watt-hours in each minute. Active power is in kW, so one minute holds
    # kW * 1000 / 60 Wh; what the three sub-meters do not see is the rest of the house
    # (lighting, electronics, ...), the usual "fourth sub-meter" of this data set.
    v["Other"] = (v["Global_active_power"] * 1000 / 60 - v[["Sub_metering_1", "Sub_metering_2",
                                                             "Sub_metering_3"]].sum(axis=1)).clip(lower=0)
    complete = v.notna().all(axis=1)
    coverage = complete.groupby(v.index.floor("D")).mean() * (
        v.groupby(v.index.floor("D")).size() / MINUTES_PER_DAY)
    keep = coverage.index[coverage >= MIN_DAILY_COVERAGE]
    daily_mean = v.loc[complete].groupby(v.index[complete].floor("D")).mean()
    daily = pd.DataFrame(index=keep)
    # Mean Wh per recorded minute x 1440 minutes / 1000 = kWh per day (small gaps are filled at the day's mean).
    for new, col in (("Kitchen", "Sub_metering_1"), ("Laundry", "Sub_metering_2"),
                     ("HeatingCooling", "Sub_metering_3"), ("Other", "Other")):
        daily[new] = daily_mean.loc[keep, col] * MINUTES_PER_DAY / 1000
    daily["ReactivePower"] = daily_mean.loc[keep, "Global_reactive_power"]
    daily["Voltage"] = daily_mean.loc[keep, "Voltage"]
    daily.index.name = "date"
    stats = {
        "source_rows": int(len(raw)),
        "source_missing_share": float(raw[NUMERIC[1:]].apply(pd.to_numeric, errors="coerce").isna().any(axis=1).mean()),
        "calendar_days": int(len(coverage)),
        "retained_days": int(len(daily)),
        "dropped_days": int(len(coverage) - len(daily)),
        "date_start": str(daily.index.min().date()),
        "date_end": str(daily.index.max().date()),
        "mean_kwh_per_day": {c: float(daily[c].mean()) for c in ("Kitchen", "Laundry", "HeatingCooling", "Other")},
    }
    return daily, stats


def encode_states(daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Three ordered states per variable: low (0), medium (1) and high (2) days, by terciles."""
    coded, rows = {}, []
    for col in daily:
        state, edges = pd.qcut(daily[col], q=3, labels=False, retbins=True, duplicates="drop")
        coded[col] = state.astype("int64")
        rows.append({"variable": col, "states": int(state.nunique()), "lower_cut": float(edges[1]),
                     "upper_cut": float(edges[-2]), "units": UNITS[col]})
    return pd.DataFrame(coded, index=daily.index), pd.DataFrame(rows)


def save_figures(daily: pd.DataFrame, result, bootstrap, change) -> None:
    """Profiles by month and weekday, plus the package's four-panel figures."""
    circuits = ["Kitchen", "Laundry", "HeatingCooling", "Other"]
    monthly = daily[circuits].resample("MS").median()
    weekday = daily[circuits].groupby(daily.index.dayofweek).median()
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.2), gridspec_kw={"height_ratios": [1.6, 1]})
    for col, color in zip(circuits, PALETTE):
        axes[0].plot(monthly.index, monthly[col], color=color, lw=1.6, label=LABELS[col])
        axes[1].plot(range(7), weekday[col], color=color, lw=1.6, marker="o", ms=4)
    for ax in axes:
        _style(ax)
        ax.set_ylabel("kWh por dia (mediana)")
    axes[0].set_title("(a) Mediana mensal", loc="left", fontsize=10)
    axes[1].set_title("(b) Mediana por dia da semana", loc="left", fontsize=10)
    axes[1].set_xticks(range(7), ["seg", "ter", "qua", "qui", "sex", "sáb", "dom"])
    axes[0].legend(frameon=False, ncol=4, fontsize=9, loc="upper left", bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    fig.savefig(OUT / "01_daily_profiles.pdf")
    fig.savefig(OUT / "01_daily_profiles.png", dpi=150)
    plt.close(fig)
    for name, obj in (("02_conditional_graph", result), ("03_block_bootstrap", bootstrap),
                      ("04_interaction_change", change)):
        fig = obj.plot()
        fig.savefig(OUT / f"{name}.pdf")
        fig.savefig(OUT / f"{name}.png", dpi=150)
        plt.close(fig)


# ------------------------------------------------------------------------------------------ article files
def _br(x, nd=2):
    """Brazilian number format for LaTeX: 1.234,56 (thousands with a thin space)."""
    if isinstance(x, (int, np.integer)):
        return f"{x:,}".replace(",", "\\,")
    s = f"{x:,.{nd}f}".replace(",", "X").replace(".", "{,}").replace("X", "\\,")
    return s


def _pval(p):
    if not np.isfinite(p):
        return "\\text{ não estimável}"
    return "<0{,}001" if p < 0.001 else "=" + _br(float(p), 3)


def write_article_files(stats, coding, temporal, result, raw, one_se, bootstrap, change, years) -> None:
    gen, figs = REPORT / "gen", REPORT / "figs"
    gen.mkdir(exist_ok=True)
    figs.mkdir(exist_ok=True)
    e = result.edges.copy()
    boot = bootstrap.summary()
    key = lambda d: {frozenset((a, b)) for a, b in zip(d["u"], d["v"])}  # noqa: E731
    shared = key(e) & key(raw.edges)
    t = change.table
    q = t["q_bh"] if len(t) else pd.Series(dtype=float)
    lb = temporal.tests
    dep_col = next((c for c in lb.columns if c.lower().startswith("verdict")), None)
    n_dep = int((lb[dep_col] == "dependent").sum()) if dep_col else 0
    block_col = next((c for c in lb.columns if "block" in c.lower()), None)
    M = {
        "ENrows": _br(stats["source_rows"]),
        "ENmissing": _br(100 * stats["source_missing_share"], 1) + "\\%",
        "ENcaldays": _br(stats["calendar_days"]),
        "ENdays": _br(stats["retained_days"]),
        "ENdropped": _br(stats["dropped_days"]),
        "ENstart": pd.Timestamp(stats["date_start"]).strftime("%d/%m/%Y"),
        "ENend": pd.Timestamp(stats["date_end"]).strftime("%d/%m/%Y"),
        "ENkitchen": _br(stats["mean_kwh_per_day"]["Kitchen"], 2),
        "ENlaundry": _br(stats["mean_kwh_per_day"]["Laundry"], 2),
        "ENheat": _br(stats["mean_kwh_per_day"]["HeatingCooling"], 2),
        "ENother": _br(stats["mean_kwh_per_day"]["Other"], 2),
        "ENc": f"{float(result.params['c']):g}".replace(".", "{,}"),
        "ENedges": str(len(e)),
        "ENedgesraw": str(len(raw.edges)),
        "ENcraw": f"{float(raw.params['c']):g}".replace(".", "{,}"),
        "ENshared": str(len(shared)),
        "ENjaccal": _br(float(tg.jaccard(result.adjacency.to_numpy(), raw.adjacency.reindex(
            index=result.adjacency.index, columns=result.adjacency.columns).to_numpy())), 2),
        "ENonese": str(len(one_se.edges)),
        "ENconese": f"{float(one_se.params['c']):g}".replace(".", "{,}"),
        "ENpairs": str(len(result.adjacency) * (len(result.adjacency) - 1) // 2),
        "ENdep": str(n_dep),
        "ENblockmax": _br(float(lb[block_col].max()), 1) if block_col else "--",
        "ENjac": _br(boot["mean_jaccard"], 2),
        "ENjaclo": _br(boot["jaccard_ci95"][0], 2),
        "ENjachi": _br(boot["jaccard_ci95"][1], 2),
        "ENrec": _br(100 * boot["recovered_share"], 0) + "\\%" if np.isfinite(boot["recovered_share"]) else "--",
        "ENnboot": str(boot["n_boot"]),
        "ENyears": ", ".join(map(str, years[:-1])) + " e " + str(years[-1]),
        "ENchn": str(len(t)),
        "ENchanged": str(int((q < 0.05).sum())),
        "ENchp": _pval(float(change.omnibus["p_value"])),
    }
    (gen / "energia_numbers.tex").write_text(
        "% Gerado por applications/uci_household/analyze.py --report. Não edite à mão.\n"
        + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()) + "\n")

    rows = ["\\begin{tabular}{@{}llrrr@{}}", "\\toprule", "variável & unidade & tercil 1 & tercil 2 & estados \\\\",
            "\\midrule"]
    for r in coding.itertuples():
        nd = 3 if r.variable == "ReactivePower" else 1
        rows.append(f"{LABELS[r.variable]} & {r.units} & {_br(r.lower_cut, nd)} & {_br(r.upper_cut, nd)} & "
                    f"{r.states} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    (gen / "energia_coding.tex").write_text("\n".join(rows) + "\n")

    freq = bootstrap.edge_frequency
    rows = ["\\begin{tabular}{@{}lrrrr@{}}", "\\toprule",
            "aresta & queda da PL & CMI (nats) & assoc. & freq. bootstrap \\\\", "\\midrule"]
    for r in e.sort_values("strength", ascending=False).itertuples():
        rows.append(f"{LABELS[r.u]} -- {LABELS[r.v]} & {_br(float(r.strength), 1)} & {_br(float(r.cmi), 3)} & "
                    f"{'+' if r.association >= 0 else '$-$'}{_br(abs(float(r.association)), 2)} & "
                    f"{_br(100 * float(freq.loc[r.u, r.v]), 0)}\\% \\\\")
    if not len(e):
        rows.append("\\multicolumn{5}{c}{(o grafo não tem arestas)} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    (gen / "energia_edges.tex").write_text("\n".join(rows) + "\n")

    rows = ["\\begin{tabular}{@{}lrrrc@{}}", "\\toprule",
            "aresta & queda da PL & CMI (nats) & assoc. & também com calendário \\\\", "\\midrule"]
    with_cal = key(e)
    for r in raw.edges.sort_values("strength", ascending=False).itertuples():
        rows.append(f"{LABELS[r.u]} -- {LABELS[r.v]} & {_br(float(r.strength), 1)} & {_br(float(r.cmi), 3)} & "
                    f"{'+' if r.association >= 0 else '$-$'}{_br(abs(float(r.association)), 2)} & "
                    f"{'sim' if frozenset((r.u, r.v)) in with_cal else 'não'} \\\\")
    if not len(raw.edges):
        rows.append("\\multicolumn{5}{c}{(o grafo não tem arestas)} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    (gen / "energia_edges_raw.tex").write_text("\n".join(rows) + "\n")

    cols = "".join("r" for _ in years)
    rows = [f"\\begin{{tabular}}{{@{{}}l{cols}rr@{{}}}}", "\\toprule",
            "aresta & " + " & ".join(map(str, years)) + " & p & q (BH) \\\\", "\\midrule"]
    for r in (t.sort_values("p_value") if len(t) else t).to_dict("records"):
        lam = " & ".join(_br(float(r[f"lambda_{y}"]), 2) if np.isfinite(r[f"lambda_{y}"]) else "--" for y in years)
        pv = "--" if not np.isfinite(r["p_value"]) else _br(float(r["p_value"]), 3)
        qv = "--" if not np.isfinite(r["q_bh"]) else _br(float(r["q_bh"]), 3)
        rows.append(f"{LABELS[r['u']]} -- {LABELS[r['v']]} & {lam} & {pv} & {qv} \\\\")
    if not len(t):
        rows.append(f"\\multicolumn{{{len(years) + 3}}}{{c}}{{(nenhuma aresta para testar)}} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    (gen / "energia_change.tex").write_text("\n".join(rows) + "\n")

    for name in ("01_daily_profiles", "02_conditional_graph", "03_block_bootstrap", "04_interaction_change"):
        shutil.copy(OUT / f"{name}.pdf", figs / f"energia_{name}.pdf")
    for name in ("graph_report", "graph_report_no_calendar", "temporal_diagnostics", "bootstrap_report",
                 "annual_change_report"):
        shutil.copy(OUT / f"{name}.txt", gen / f"energia_{name}.txt")
    print(f"article files written to {gen} and {figs}")


def main(report: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tg.set_seed(0)
    daily, stats = load_daily()
    X, coding = encode_states(daily)
    coding.to_csv(OUT / "state_coding.csv", index=False)
    daily.to_csv(OUT / "daily_measurements.csv", index_label="date")
    (OUT / "data_quality.json").write_text(json.dumps(stats, indent=2))

    temporal = tg.analyze_temporal(X, nlags=14)
    # Day of week and quarter are nuisance covariates, not graph nodes.
    kw = dict(method="global", tune=True, grid=GRID, cv="temporal", max_degree=3, random_state=0)
    result = tg.fit_graph(X, rule_select="best", adjust_for=["weekday", "quarter"], **kw)
    raw = tg.fit_graph(X, rule_select="best", **kw)  # contrast: no calendar
    one_se = tg.fit_graph(X, rule_select="one_se", adjust_for=["weekday", "quarter"], **kw)  # contrast: 1-SE rule
    bootstrap = result.bootstrap(n_boot=200, scheme="mbb", random_state=1)
    year = X.index.year.to_numpy()
    counts = pd.Series(year).value_counts()
    years = sorted(int(y) for y in counts.index[counts >= MIN_DAYS_PER_YEAR])
    whole = np.isin(year, years)
    # Same graph and covariates, rows of whole years only (a two-week December 2006 is not a period).
    cov = result.covariates
    change = tg.test_dependence_change(X.loc[whole], groups=year[whole], adjacency=result.adjacency,
                                       adjust_for=None if cov is None else pd.DataFrame(cov).loc[whole],
                                       n_boot=300, random_state=2)

    result.edges.to_csv(OUT / "edges.csv", index=False)
    raw.edges.to_csv(OUT / "edges_no_calendar.csv", index=False)
    (OUT / "graph_report_no_calendar.txt").write_text(str(raw) + "\n")
    (OUT / "graph_report.txt").write_text(str(result) + "\n")
    (OUT / "temporal_diagnostics.txt").write_text(str(temporal) + "\n")
    (OUT / "bootstrap_report.txt").write_text(str(bootstrap) + "\n")
    (OUT / "annual_change_report.txt").write_text(str(change) + "\n")
    save_figures(daily, result, bootstrap, change)
    if report:
        write_article_files(stats, coding, temporal, result, raw, one_se, bootstrap, change, years)
    print(f"Analysis complete: {len(daily):,} days, {len(result.edges)} edges; outputs in {OUT}")


if __name__ == "__main__":
    main(report="--report" in sys.argv)

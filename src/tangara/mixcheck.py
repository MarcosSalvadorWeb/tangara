"""One-call check of serial dependence and mixing: :func:`check_mixing`.

The estimators of the package are consistent for psi-mixing processes (Leonardi & Severino, 2023), and
the resampling tools need to know how far the dependence reaches in time. :func:`check_mixing` answers
the three practical questions in one table and one figure:

1. **Are the rows serially dependent?** Ljung-Box on the codes and on their distance from the median
   (volatility clustering), and the lag-1 autocorrelation.
2. **Does the dependence fade fast enough?** The empirical psi-mixing coefficients psi(l) of every
   variable, a geometric fit ``psi(l) ~ C rho^l`` with its half-life ``log 2 / -log rho``, and the last
   lag at which psi(l) exceeds its permutation band.
3. **Which block lengths should the resampling tools use?** The Politis-White lengths and the exact
   rule each tool applies by default (:func:`block_lengths`).

Each variable gets a verdict (``independent``, ``short memory``, ``slow mixing``) and the data an overall
recommendation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ._report import Report, ReportMixin, format_pvalue

__all__ = ["check_mixing", "MixingCheck", "block_lengths"]


def block_lengths(X) -> dict:
    """The default block lengths of every resampling tool of the package for the data ``X``.

    * ``graph_bootstrap`` / ``GraphResult.bootstrap``: median over columns of the Politis-White
      stationary-bootstrap length (graph-level concordance; a typical column is enough);
    * ``edge_permutation_test`` / ``test_edges``, ``test_interaction`` / ``test_dependence_change``: the
      largest Politis-White circular-bootstrap length over the columns, computed on the codes and on their
      distance from the median, capped at n/10 (the conservative rule: too short blocks make the tests
      liberal, too long ones only cost some power). Until v0.5 the edge tests used twice the median, which
      missed volatility clustering.
    """
    from .api import _check_coded
    from .inference import default_block_length
    from .interaction import _default_block

    df = _check_coded(pd.DataFrame(X).reset_index(drop=True).rename(columns=str))
    b = default_block_length(df)
    cons = int(_default_block(df.to_numpy()))
    return {"bootstrap": int(b), "edge tests": cons, "interaction tests": cons}


@dataclass(eq=False)
class MixingCheck(ReportMixin):
    """Output of :func:`check_mixing`.

    Attributes
    ----------
    table : DataFrame, one row per variable (ACF(1), Ljung-Box p-values, block lengths, psi fit, verdict)
    verdict : overall verdict
    blocks : default block lengths of the resampling tools (:func:`block_lengths`)
    recommendations : list of messages
    analysis : the underlying :class:`~tangara.TemporalAnalysis`
    """

    table: pd.DataFrame
    verdict: str
    blocks: dict
    recommendations: list = field(default_factory=list)
    analysis: object = field(default=None, repr=False)

    def _build_report(self) -> Report:
        t = self.table
        r = Report("Mixing check", "serial dependence, psi-mixing decay and block lengths, per variable")
        r.kv("observations", len(self.analysis.X))
        r.kv("verdict", self.verdict.upper())
        r.kv("variables", ", ".join(f"{k}: {v}" for k, v in t["verdict"].value_counts().items()))
        r.kv("default blocks", f"bootstrap {self.blocks['bootstrap']}, edge tests {self.blocks['edge tests']}, "
                               f"interaction tests {self.blocks['interaction tests']} rows")
        r.section("Per variable")
        show = pd.DataFrame({"variable": t["variable"], "ACF(1)": t["acf1"],
                             "LB p": [format_pvalue(x) for x in t["lb_p"]],
                             "LB |x| p": [format_pvalue(x) for x in t["lb_abs_p"]],
                             "block (PW)": t["block_cb"], "psi half-life": t["half_life"],
                             "psi > band to lag": t["last_lag"], "verdict": t["verdict"]})
        r.table(show, col_floatfmt={"ACF(1)": ".2f", "block (PW)": ".1f", "psi half-life": ".1f"}, max_rows=60)
        if self.recommendations:
            r.section("What to do")
            for s in self.recommendations:
                r.bullet(s)
        r.reading("independent: no serial dependence detected (the i.i.d. tools apply, block size 1). short memory: "
                  "dependence that fades within a few rows (psi half-life <= 5 rows and block <= n/50): the block "
                  "tools of the package handle it with the default blocks. slow mixing: dependence that lasts long "
                  "(psi half-life > 5 rows or block > n/50, or psi does not decay within the lags examined): estimates "
                  "remain valid when the series is long compared with the block, but intervals widen and the effective "
                  "sample size is about n / block. The psi-mixing condition is about the joint process; these "
                  "per-variable checks can show evidence against it, not prove it.")
        return r

    def plot(self, max_lag: int = 30):
        """(a) ACF, (b) psi(l) with the geometric fit, (c) block lengths per variable, (d) Ljung-Box."""
        from .palettes import ACTIVE, INSTITUCIONAL
        from .plotting import _plt, _style

        plt = _plt()
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.8))
        a, b, c, d = axes.ravel()
        for ax in axes.ravel():
            _style(ax)
        X = self.analysis.X
        t = self.table
        show = t.sort_values("block_cb", ascending=False)["variable"].tolist()[:6]
        n = len(X)
        for k, v in enumerate(show):
            x = X[v].to_numpy(float) - X[v].mean()
            den = np.dot(x, x)
            acf = [np.dot(x[: n - h], x[h:]) / den if den > 0 else 0 for h in range(1, max_lag + 1)]
            a.plot(range(1, max_lag + 1), acf, color=ACTIVE[k % len(ACTIVE)], lw=1.6, label=v)
        a.axhspan(-1.96 / np.sqrt(n), 1.96 / np.sqrt(n), color="#dddddd", alpha=0.6, lw=0)
        a.axhline(0, color="#555555", lw=0.8)
        a.set_xlabel("lag")
        a.set_ylabel("autocorrelation of the codes")
        a.legend(frameon=False, fontsize=8, ncol=2)
        a.set_title("(a) Autocorrelation (6 slowest variables; grey = 95% band)", loc="left", fontsize=10)
        for k, v in enumerate(show):
            pt = self.analysis.psi_tables.get(v)
            if pt is None:
                continue
            col = ACTIVE[k % len(ACTIVE)]
            b.plot(pt["lag"], pt["psi_hat"], "-", lw=1.4, color=col, label=v)
            row = t.set_index("variable").loc[v]
            if np.isfinite(row["rho"]) and np.isfinite(row["C"]):
                lag = pt["lag"].to_numpy()
                b.plot(lag, row["C"] * row["rho"] ** lag, color=col, lw=0.8, ls="--", alpha=0.9)
            b.plot(pt["lag"], pt["null_q"], color="#9a9a9a", lw=0.8, ls=":")
        b.set_yscale("symlog", linthresh=0.05)
        far = int(t["last_lag"].max()) if len(t) else max_lag
        b.set_xlim(0, max(10, min(3 * far + 5, int(max(len(p) for p in self.analysis.psi_tables.values())))))
        b.legend(frameon=False, fontsize=8, ncol=2)
        b.set_xlabel("lag l")
        b.set_ylabel("psi(l)")
        b.set_title("(b) psi-mixing coefficients (thin = geometric fit,\n     dotted = permutation band)", loc="left",
                    fontsize=10)
        tt = t.sort_values("block_cb")
        y = np.arange(len(tt))
        colmap = {"independent": ACTIVE[2], "short memory": ACTIVE[0], "slow mixing": INSTITUCIONAL["muted_coral"]}
        c.barh(y, tt["block_cb"], color=[colmap.get(v, ACTIVE[3]) for v in tt["verdict"]])
        c.set_yticks(y, tt["variable"], fontsize=8 if len(tt) > 15 else 9)
        lines = (("bootstrap", self.blocks["bootstrap"], ":"), ("edge tests", self.blocks["edge tests"], "--"),
                 ("interaction", self.blocks["interaction tests"], "-."))
        for name, val, ls in lines:
            c.axvline(val, color="#333333", ls=ls, lw=1, label=f"{name}: {val}")
        c.legend(frameon=False, fontsize=8, loc="lower right")
        c.set_xlabel("Politis-White block length (circular), rows")
        c.set_title("(c) Block length per variable (colour = verdict)", loc="left", fontsize=10)
        lp = -np.log10(np.clip(t["lb_p"].to_numpy(float), 1e-16, 1))
        la = -np.log10(np.clip(t["lb_abs_p"].to_numpy(float), 1e-16, 1))
        xi = np.arange(len(t))
        d.bar(xi - 0.2, lp, width=0.4, color=ACTIVE[0], label="codes")
        d.bar(xi + 0.2, la, width=0.4, color=ACTIVE[1], label="|code - median|")
        d.axhline(-np.log10(0.05), color="#333333", ls="--", lw=1)
        d.set_xticks(xi, t["variable"], rotation=60, ha="right", fontsize=8 if len(t) > 15 else 9)
        d.set_ylabel("-log10 Ljung-Box p (capped at 16)")
        d.set_ylim(0, 18.5)
        d.legend(frameon=True, facecolor="white", edgecolor="none", fontsize=8, ncol=2, loc="upper center")
        d.set_title("(d) Ljung-Box tests (dashed = p 0.05)", loc="left", fontsize=10)
        fig.tight_layout()
        return fig


def check_mixing(X, nlags: int = 20, max_lag: int = None, random_state=0) -> MixingCheck:
    """Is the series dependent, does the dependence fade, which blocks to use? One table, one figure.

    Parameters
    ----------
    X : DataFrame of discrete states (rows = time)
    nlags : Ljung-Box lag
    max_lag : largest lag of the psi-mixing coefficients (default as in :func:`tangara.analyze_temporal`)

    Examples
    --------
    >>> import tangara as tg
    >>> chk = tg.check_mixing(tg.load_example("stocks").X)  # doctest: +SKIP
    >>> chk.verdict                                          # doctest: +SKIP
    'short memory'
    """
    from .api import _check_coded, analyze_temporal

    df = _check_coded(pd.DataFrame(X).reset_index(drop=True).rename(columns=str))
    an = analyze_temporal(df, nlags=nlags, max_lag_mixing=max_lag, random_state=random_state)
    tests = an.tests.set_index("variable")
    mix = an.mixing.set_index("variable")
    rows = []
    for v in df.columns:
        ts, mx = tests.loc[v], mix.loc[v]
        rho = float(mx.get("rho", np.nan))
        hl = float(np.log(2) / -np.log(rho)) if np.isfinite(rho) and 0 < rho < 1 else np.nan
        dep = (ts["ljung_box_p"] < 0.05) or (ts["ljung_box_extreme_p"] < 0.05)
        decayed = bool(mx.get("decayed_within_max_lag", True))
        blk = float(ts["block_length_cb"])
        if not dep:
            verdict = "independent"
        elif (np.isfinite(hl) and hl > 5) or blk > len(df) / 50 or not decayed:
            verdict = "slow mixing"
        else:
            verdict = "short memory"
        rows.append({"variable": v, "acf1": float(ts["acf_lag1"]), "lb_p": float(ts["ljung_box_p"]),
                     "lb_abs_p": float(ts["ljung_box_extreme_p"]), "block_sb": float(ts["block_length_sb"]),
                     "block_cb": blk, "rho": rho, "C": float(mx.get("C", np.nan)), "half_life": hl,
                     "last_lag": int(mx.get("last_significant_lag", 0) or 0), "decayed": decayed,
                     "verdict": verdict})
    tab = pd.DataFrame(rows)
    blocks = block_lengths(df)
    counts = tab["verdict"].value_counts()
    if counts.get("slow mixing", 0):
        verdict = "slow mixing"
    elif counts.get("short memory", 0):
        verdict = "short memory"
    else:
        verdict = "independent"
    rec = []
    n = len(df)
    if verdict == "independent":
        rec.append("no serial dependence detected: block_size=1 (or method='conditional' in the edge tests) is "
                   "appropriate and slightly more powerful.")
    else:
        rec.append(f"rows are serially dependent: keep the block methods (defaults: bootstrap {blocks['bootstrap']}, "
                   f"edge tests {blocks['edge tests']}, interaction tests {blocks['interaction tests']} rows).")
        neff = n / max(blocks["interaction tests"], 1)
        rec.append(f"effective sample size is roughly n / block = {neff:.0f} for the interaction tests.")
    if verdict == "slow mixing":
        slow = tab.loc[tab["verdict"] == "slow mixing", "variable"].tolist()
        rec.append(f"slow mixing in {', '.join(slow[:8])}{' ...' if len(slow) > 8 else ''}: consider changes or "
                   "returns instead of levels, fewer states, adjust_for='trend' if a slow drift drives several "
                   "variables, or a longer series.")
        if blocks["interaction tests"] >= n // 10:
            rec.append("the interaction block reached its cap n/10: the series is short for its memory; treat the "
                       "p-values as approximate.")
    return MixingCheck(tab, verdict, blocks, rec, an)

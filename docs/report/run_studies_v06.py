"""Simulation studies added in v0.6 (calibration after the theory review, and adjust_for).

    python docs/report/run_studies_v06.py [--fast] [S8b S9b S12 S13]

Results are cached in docs/report/cache_v06/*.csv; delete a file to recompute it.

S9b  interaction test after the v0.6 changes (circular-bootstrap block length, RBG estimability rule):
     size of the Wald test for a non-edge and coverage of lambda +- 1.96 se, 300 bootstrap replicates,
     many repetitions (the v0.5 study used 50)
S8b  dependence-change test after the same changes: size when nothing changes, when only marginals
     change, power for one changed coupling (true graph), 200 repetitions
S12  adjust_for: a persistent hidden regime z (3 states, Markov) shifts the field of every node; the
     true graph is a 6-cycle. False edges, recall and the size of the interaction test of a non-edge,
     with and without adjust_for=z
S13  graph structure: articulation points and bridges of a known graph, recovered from estimated graphs
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import tangara as tg

FAST = "--fast" in sys.argv
ONLY = [a for a in sys.argv[1:] if a.startswith("S")]
CACHE = Path(__file__).parent / "cache_v06"
CACHE.mkdir(exist_ok=True)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from run_studies_v05 import A0, ADF, P, series  # noqa: E402


def cached(name, fn):
    f = CACHE / f"{name}.csv"
    if f.exists():
        return pd.read_csv(f)
    t = time.time()
    df = fn()
    df.to_csv(f, index=False)
    print(f"{name}: {time.time() - t:.0f} s", flush=True)
    return df


# --------------------------------------------------------------------------- S9b
def s9b():
    R = 60 if FAST else 500
    rows = []
    for n in (1500, 4000):
        for r in range(R):
            X = series(n, 40_000 + r)
            for pair, kind, true in (((1, 5), "non-edge", 0.0), ((2, 3), "edge", 1.6)):
                it = tg.test_interaction(X, f"x{pair[0]}", f"x{pair[1]}", adjacency=ADF, n_perm=0, n_boot=300,
                                         random_state=r)
                se = (it.ci_high[0] - it.ci_low[0]) / (2 * 1.96)
                rows.append({"n": n, "rep": r, "pair": kind, "lambda": float(it.lam[0]), "se": float(se),
                             "covered": bool(it.ci_low[0] <= true <= it.ci_high[0]),
                             "rej_wald": bool(it.p_wald < 0.05), "rej_chi2": bool(it.p_chi2 < 0.05),
                             "block": it.block})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- S8b
def s8b():
    R = 40 if FAST else 200
    rows = []
    for scen in ("nothing", "marginal", "coupling"):
        for r in range(R):
            h2, J2 = None, 0.8 * A0.astype(float)
            if scen == "marginal":
                h2 = np.zeros((P, 2))
                h2[0, 1], h2[4, 1] = 0.8, -0.8
            elif scen == "coupling":
                J2[2, 3] = J2[3, 2] = 0.1
            a = series(1500, 50_000 + r)
            b = series(1500, 60_000 + r, J=J2, h=h2)
            X = pd.concat([a, b], ignore_index=True)
            g = np.repeat(["A", "B"], [1500, 1500])
            d = tg.test_dependence_change(X, groups=g, adjacency=ADF, n_boot=200, random_state=r, progress=False)
            t = d.table
            key = t[(t["u"] == "x2") & (t["v"] == "x3")]
            rows.append({"scenario": scen, "rep": r, "simes": d.omnibus["p_value"] < 0.05,
                         "edge_rate": float((t["p_value"] < 0.05).mean()),
                         "changed_edge": bool(key["p_value"].iloc[0] < 0.05), "block": d.block})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- S12
CYCLE = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)]


def confounded_series(n, seed, p=6, J=0.9, shift=1.2, stay=0.97, update=0.5):
    """Glauber dynamics of an Ising model on a 6-cycle whose fields all follow a hidden regime z."""
    rng = np.random.default_rng(seed)
    A = np.zeros((p, p), int)
    for i, j in CYCLE:
        A[i, j] = A[j, i] = 1
    nb = [np.flatnonzero(A[v]) for v in range(p)]
    fields = np.array([-shift, 0.0, shift])
    x = rng.integers(0, 2, p)
    z = 1
    X, Z = np.empty((n, p), int), np.empty(n, int)
    for t in range(n + 300):
        if rng.random() > stay:
            z = int(rng.integers(0, 3))
        for v in rng.integers(0, p, max(1, int(update * p))):
            e1 = fields[z] + J * (2 * x[nb[v]] - 1).sum()  # spin coding: field on state 1 against state 0
            x[v] = int(rng.random() < 1 / (1 + np.exp(-e1)))
        if t >= 300:
            X[t - 300], Z[t - 300] = x, z
    names = [f"x{i}" for i in range(p)]
    return pd.DataFrame(X, columns=names), Z, A


def s12():
    R = 10 if FAST else 200
    rows = []
    for n in (1000, 3000):
        for r in range(R):
            X, z, A = confounded_series(n, 70_000 + r)
            iu = np.triu_indices(6, 1)
            for adj in ("none", "z"):
                res = tg.fit_graph(X) if adj == "none" else tg.fit_graph(X, adjust_for=pd.Series(z, name="z"))
                E = res.adjacency.to_numpy()[iu]
                T = A[iu]
                it = tg.test_interaction(X, "x0", "x3", adjacency=pd.DataFrame(A, index=X.columns, columns=X.columns),
                                         n_perm=0, n_boot=200, random_state=r,
                                         adjust_for=None if adj == "none" else pd.DataFrame({"z": z}))
                rows.append({"n": n, "rep": r, "adjust": adj, "false_edges": int((E & (1 - T)).sum()),
                             "recall": float((E & T).sum() / T.sum()), "exact": bool((E == T).all()),
                             "rej_nonedge": bool(it.p_wald < 0.05)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- S13
def s13():
    R = 10 if FAST else 40
    names = [f"x{i}" for i in range(10)]
    # two triangles-rich blocks joined by a single bridge x4 - x5 (articulation points x4 and x5)
    edges = [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (2, 4), (4, 5), (5, 6), (6, 7), (5, 7), (7, 8), (8, 9), (7, 9)]
    A = np.zeros((10, 10), int)
    for i, j in edges:
        A[i, j] = A[j, i] = 1
    Adf = pd.DataFrame(A, index=names, columns=names)
    rows = []
    for n in (1000, 3000):
        for r in range(R):
            X = tg.simulate_glauber(Adf, n, coupling=0.9, update_fraction=0.5, random_state=80_000 + r).X
            st = tg.analyze_graph(tg.fit_graph(X), n_null=50, random_state=r)
            br = {tuple(sorted(e)) for e in zip(st.bridges["u"], st.bridges["v"])}
            art = set(st.articulation_points)
            key = set(st.key_nodes)
            tri = st.motifs.set_index("motif").loc["triangles"]
            rows.append({"n": n, "rep": r, "bridge_found": ("x4", "x5") in br, "n_bridges": len(br),
                         "art_found": {"x4", "x5"} <= art, "key_has_bridge_end": bool(key & {"x4", "x5"}),
                         "triangle_z": float(tri["z"]), "triangle_excess": bool(tri["p_value"] < 0.05)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    studies = {"S9b": ("s9b_interaction", s9b), "S8b": ("s8b_dependence_change", s8b),
               "S12": ("s12_adjust_for", s12), "S13": ("s13_structure", s13)}
    for key, (name, fn) in studies.items():
        if ONLY and key not in ONLY:
            continue
        df = cached(name, fn)
        print(key, len(df), "rows")

"""Simulation studies added in v0.5 (efficacy and convergence report).

    python docs/report/run_studies_v05.py [--fast] [S8 S9 ...]

Results are cached in docs/report/cache_v05/*.csv; delete a file to recompute it.

S8   dependence-change test (marginals held fixed) against the W test of Cerqueira et al.:
     size when nothing changes, size when only the marginals change (external field), power when one
     coupling changes; with the true graph and with the graph estimated from the data
S9   interaction test of one pair: size for a non-edge, power for an edge, coverage of the bootstrap
     interval of lambda (true value 2J for the Potts model), against the sample size
S10  speed: main workflow, v0.4 code (git tag/commit given by V04_COMMIT) against v0.5, 1 and 2 jobs
S11  communities: recovery of planted blocks (ARI) and modularity test, against the sample size
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import tangara as tg

FAST = "--fast" in sys.argv
ONLY = [a for a in sys.argv[1:] if a.startswith("S")]
CACHE = Path(__file__).parent / "cache_v05"
CACHE.mkdir(exist_ok=True)
R = 12 if FAST else 50
ROOT = Path(__file__).resolve().parents[2]
V04_COMMIT = "7a9d52e"


def cached(name, fn):
    f = CACHE / f"{name}.csv"
    if f.exists():
        return pd.read_csv(f)
    t = time.time()
    df = fn()
    df.to_csv(f, index=False)
    print(f"{name}: {time.time() - t:.0f} s", flush=True)
    return df


P = 8
BASE = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 0), (0, 4), (2, 6)]
NAMES = [f"x{i}" for i in range(P)]


def adj(edges, p=P):
    A = np.zeros((p, p), int)
    for i, j in edges:
        A[i, j] = A[j, i] = 1
    return A


A0 = adj(BASE)
ADF = pd.DataFrame(A0, index=NAMES, columns=NAMES)


def series(n, seed, J=None, h=None, A=A0):
    J = 0.8 * A if J is None else J
    return tg.simulate_glauber(A, n, coupling=J, field=h, update_fraction=0.5, random_state=seed).X


# --------------------------------------------------------------------------- S8
def s8():
    rows = []
    missing = ADF.copy()
    missing.loc["x0", "x4"] = missing.loc["x4", "x0"] = 0  # a true edge between the two shifted nodes is missed
    for scen in ("nothing", "nothing, unequal", "marginal", "coupling"):
        for r in range(R):
            h2, J2 = None, 0.8 * A0.astype(float)
            na, nb = (300, 2700) if scen == "nothing, unequal" else (1500, 1500)
            if scen == "marginal":
                h2 = np.zeros((P, 2))
                h2[0, 1], h2[4, 1] = 0.8, -0.8  # x0 more often 1, x4 more often 0 (both have 3 neighbours)
            elif scen == "coupling":
                J2[2, 3] = J2[3, 2] = 0.1
            a = series(na, 10_000 + r)
            b = series(nb, 20_000 + r, J=J2, h=h2)
            X = pd.concat([a, b], ignore_index=True)
            g = np.repeat(["A", "B"], [na, nb])
            graphs = {"true": ADF, "estimated": None, "true minus x0-x4": missing}
            for graph, Ad in graphs.items():
                d = tg.test_dependence_change(X, groups=g, adjacency=Ad, n_boot=150, random_state=r, progress=False)
                t = d.table
                key = t[(t["u"] == "x2") & (t["v"] == "x3")]
                rows.append({"scenario": scen, "rep": r, "graph": graph, "test": "dependence (Wald)",
                             "omnibus": d.omnibus["p_value"] < 0.05, "any_edge_bh": bool((t["q_bh"] < 0.05).any()),
                             "edge_rate": float((t["p_value"] < 0.05).mean()),
                             "changed_edge": bool(key["p_value"].iloc[0] < 0.05) if len(key) else np.nan,
                             "tv": d.marginal_shift["max_tv"]})
            if scen != "nothing, unequal":
                sa = tg.graph_samples(a, n_windows=10, estimator=tg.make_graph_estimator("global", 0.5, 4))
                sb = tg.graph_samples(b, n_windows=10, estimator=tg.make_graph_estimator("global", 0.5, 4))
                w = tg.test_graph_change(sa, sb, n_perm=199, permutation="exchangeable", random_state=r)
                rows.append({"scenario": scen, "rep": r, "graph": "window graphs", "test": "W (Cerqueira)",
                             "omnibus": w.p_value_w < 0.05, "any_edge_bh": w.p_value_jaccard < 0.05,
                             "edge_rate": np.nan, "changed_edge": np.nan, "tv": w.marginal_shift["max_tv"]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- S9
def s9():
    rows = []
    for n in (500, 1500, 4000):
        for r in range(R):
            X = series(n, 30_000 + r)
            for pair, kind in (((1, 5), "non-edge"), ((2, 3), "edge")):
                it = tg.test_interaction(X, f"x{pair[0]}", f"x{pair[1]}", adjacency=ADF, n_perm=199, n_boot=150,
                                         random_state=r)
                rows.append({"n": n, "rep": r, "pair": kind, "lambda": float(it.lam[0]),
                             "true": 0.0 if kind == "non-edge" else 1.6,
                             "covered": bool(it.ci_low[0] <= (0.0 if kind == "non-edge" else 1.6) <= it.ci_high[0]),
                             "rej_perm": bool(it.p_perm < 0.05) if np.isfinite(it.p_perm) else np.nan,
                             "rej_chi2": bool(it.p_chi2 < 0.05), "rej_wald": bool(it.p_wald < 0.05),
                             "block": it.block})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- S10
BENCH = r'''
import time, warnings, json, sys
warnings.filterwarnings("ignore")
import {pkg} as tg
X = tg.load_example("social").X
nj = {nj}
kw = {{}} if nj is None else {{"n_jobs": nj, "progress": False}}
out = {{}}
def T(name, f):
    t = time.perf_counter(); r = f(); out[name] = time.perf_counter() - t; return r
r = T("tune (8 x 5 folds)", lambda: tg.fit_graph(X, tune=True, **({{"n_jobs": nj}} if nj else {{}})))
r = tg.fit_graph(X)
T("bootstrap (100)", lambda: r.bootstrap(n_boot=100, random_state=0, **kw))
T("edge tests (999)", lambda: r.test_edges(n_perm=999, random_state=0, **kw))
T("convergence (6 x 10)", lambda: r.convergence_curve(n_rep=10, random_state=0, **kw))
T("change scan (20 windows)", lambda: r.scan_change(n_windows=20, n_perm=499, random_state=0, **kw))
print(json.dumps(out))
'''


def s10():
    import json
    import shutil

    wt = Path("/tmp/tangara_v04_worktree")
    if wt.exists():
        shutil.rmtree(wt)
    subprocess.run(["git", "-C", str(ROOT), "worktree", "add", "--force", str(wt), V04_COMMIT], check=True,
                   capture_output=True)
    rows = []
    try:
        configs = [("v0.4", "mrfselect", None, str(wt / "src")), ("v0.5, 1 job", "tangara", 1, str(ROOT / "src")),
                   ("v0.5, 2 jobs", "tangara", 2, str(ROOT / "src"))]
        for rep in range(2 if not FAST else 1):
            for label, pkg, nj, path in configs:
                code = BENCH.format(pkg=pkg, nj=nj)
                env = {"PYTHONPATH": path, "PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/root"}
                res = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {path!r})\n"
                                      + code], capture_output=True, text=True, env=env)
                if res.returncode:
                    raise RuntimeError(res.stderr[-2000:])
                for k, v in json.loads(res.stdout.strip().splitlines()[-1]).items():
                    rows.append({"version": label, "rep": rep, "task": k, "seconds": v})
    finally:
        subprocess.run(["git", "-C", str(ROOT), "worktree", "remove", "--force", str(wt)], capture_output=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- S11
def s11():
    rng = np.random.default_rng(7)
    blocks = np.repeat([0, 1, 2], 5)
    p = len(blocks)
    A = np.zeros((p, p), int)
    for i in range(p):
        for j in range(i + 1, p):
            if rng.random() < (0.6 if blocks[i] == blocks[j] else 0.04):
                A[i, j] = A[j, i] = 1
    for i in range(p):  # keep every node connected inside its block
        if not A[i, blocks == blocks[i]].any():
            j = int(np.flatnonzero((blocks == blocks[i]) & (np.arange(p) != i))[0])
            A[i, j] = A[j, i] = 1
    names = [f"v{i}" for i in range(p)]
    truth = pd.Series(blocks, index=names)
    rows = []
    for n in (300, 1000, 3000):
        for r in range(R // 2):
            X = tg.simulate_glauber(A, n, coupling=0.8, update_fraction=0.5, names=names, random_state=50_000 + r).X
            res = tg.fit_graph(X)
            com = res.communities(random_state=r)
            c = com.compare(truth)
            t = com.test(n_perm=49, random_state=r)
            rows.append({"n": n, "rep": r, "ari": c["ari"], "nmi": c["nmi"], "k": com.n_communities,
                         "Q": com.modularity, "p_Q": t["p_value"],
                         "jaccard_graph": tg.jaccard(res.adjacency.to_numpy(), A)})
    true_com = tg.find_communities(pd.DataFrame(A, index=names, columns=names), weight=None)
    out = pd.DataFrame(rows)
    out.attrs["true_graph_ari"] = true_com.compare(truth)["ari"]
    return out


if __name__ == "__main__":
    studies = {"S8": ("s8_dependence_change", s8), "S9": ("s9_interaction", s9), "S10": ("s10_speed", s10),
               "S11": ("s11_communities", s11)}
    for key, (name, fn) in studies.items():
        if ONLY and key not in ONLY:
            continue
        cached(name, fn)

"""Simulation studies added in v0.4 (efficacy and convergence report).

    python docs/report/run_studies_v04.py [--fast]

Results are cached in docs/report/cache_v04/*.csv; delete a file to recompute it.

S1  size of the graph-change tests (W, M, D_J) and of the scan, with window graphs from ONE
    stationary series (gap 0 and gap 20 between windows) and with independent graph samples
S2  power of the change tests and accuracy of the change-point location, by number of changed edges
S3  power against the window length (fixed total length)
S4  graphs between units: recovery of planted clusters against n and separation (mutual vs union)
S5  Monte Carlo convergence: bootstrap mean Jaccard vs number of replicates; permutation p-value spread vs B
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import tangara as tg
from tangara.change import graph_samples, scan_graph_change, test_graph_change

FAST = "--fast" in sys.argv
CACHE = Path(__file__).parent / "cache_v04"
CACHE.mkdir(exist_ok=True)
R = 40 if FAST else 200


def cached(name, fn):
    f = CACHE / f"{name}.csv"
    if f.exists():
        return pd.read_csv(f)
    t = time.time()
    df = fn()
    df.to_csv(f, index=False)
    print(f"{name}: {time.time() - t:.0f} s")
    return df


P = 8
BASE = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 0), (0, 4), (2, 6)]
ALT = [(1, 5), (3, 7), (0, 2), (4, 6)]  # candidate new edges


def adj(edges):
    A = np.zeros((P, P), int)
    for i, j in edges:
        A[i, j] = A[j, i] = 1
    return A


def series(A, n, seed):
    return tg.simulate_glauber(A, n, coupling=0.8, update_fraction=0.5, random_state=seed).X


EST = tg.make_graph_estimator("global", 0.5, 4)


# ------------------------------------------------------------------ S1 size
def s1():
    rows = []
    win, m = 250, 10
    for gap in (0, 20):
        for r in range(R):
            n = 2 * m * win + (2 * m - 1) * gap
            X = series(adj(BASE), n, 1000 + r)
            smp = graph_samples(X, window=win, gap=gap, estimator=EST)
            a, b = smp.subset(np.arange(len(smp)) < m), smp.subset(np.arange(len(smp)) >= m)
            t = test_graph_change(a, b, n_perm=199, random_state=r)
            sc = scan_graph_change(sample=smp, n_perm=199, random_state=r)
            rows.append({"setting": f"window graphs, gap {gap}", "rep": r, "p_W": t.p_value_w, "p_M": t.p_value_max,
                         "p_DJ": t.p_value_jaccard, "p_scan": sc.p_value})
    rng = np.random.default_rng(0)
    probs = rng.uniform(0.05, 0.95, (P, P))
    for r in range(R):
        def draw(mm):
            U = np.triu(rng.random((mm, P, P)) < probs, 1)
            return (U | U.transpose(0, 2, 1)).astype(int)
        a, b = draw(10), draw(10)
        t = test_graph_change(a, b, n_perm=199, random_state=r)
        sc = scan_graph_change(sample=tg.GraphSample(np.concatenate([a, b]), [str(i) for i in range(P)],
                                                      pd.DataFrame({"start": range(20), "end": range(1, 21),
                                                                    "label": range(20), "n_edges": 0}), {}),
                               n_perm=199, random_state=r)
        rows.append({"setting": "independent graphs", "rep": r, "p_W": t.p_value_w, "p_M": t.p_value_max,
                     "p_DJ": t.p_value_jaccard, "p_scan": sc.p_value})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ S2 power by number of changed edges
def regime_b(k):
    edges = list(BASE)
    removed = edges[:k] if k else []
    keep = [e for e in edges if e not in removed]
    return adj(keep + ALT[:k])


def s2():
    rows = []
    win, m, gap = 250, 10, 20
    for k in (0, 1, 2, 4):
        for r in range(R // 2 if not FAST else R):
            n = m * win + (m - 1) * gap
            X = pd.concat([series(adj(BASE), n + gap, 5000 + r), series(regime_b(k), n, 7000 + r)],
                          ignore_index=True)
            smp = graph_samples(X, window=win, gap=gap, estimator=EST)
            half = len(smp) // 2
            a, b = smp.subset(np.arange(len(smp)) < half), smp.subset(np.arange(len(smp)) >= half)
            t = test_graph_change(a, b, n_perm=199, random_state=r)
            sc = scan_graph_change(sample=smp, n_perm=199, random_state=r)
            rows.append({"changed_edges": 2 * k, "rep": r, "p_W": t.p_value_w, "p_M": t.p_value_max,
                         "p_DJ": t.p_value_jaccard, "p_scan": sc.p_value, "k_hat": sc.change_index,
                         "k_true": half})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ S3 window length
def s3():
    rows = []
    total, gap = 5000, 0
    for win in (100, 250, 500, 1250):
        for r in range(R // 4 if not FAST else R // 2):
            X = pd.concat([series(adj(BASE), total, 9000 + r), series(regime_b(1), total, 11000 + r)],
                          ignore_index=True)
            smp = graph_samples(X, window=win, gap=gap, estimator=EST)
            half = (smp.windows["end"] <= total).to_numpy()
            after = (smp.windows["start"] >= total).to_numpy()
            t = test_graph_change(smp.subset(half), smp.subset(after), n_perm=199, random_state=r)
            rows.append({"window": win, "windows_per_period": int(half.sum()), "rep": r, "p_W": t.p_value_w,
                         "p_M": t.p_value_max, "p_DJ": t.p_value_jaccard,
                         "mean_edges": float(smp.windows["n_edges"].mean())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ S4 units
def s4():
    rows = []
    rng = np.random.default_rng(1)
    for n in (250, 1000, 4000):
        for sep in (1.5, 3.0):
            for r in range(10 if not FAST else 3):
                G, d = 5, 6
                centers = rng.normal(0, sep, (G, d))
                lab = rng.integers(0, G, n)
                Z = centers[lab] + rng.normal(0, 1, (n, d))
                df = pd.DataFrame(Z, columns=[f"z{j}" for j in range(d)])
                for rule in ("mutual", "union"):
                    ug = tg.fit_unit_graph(df, k="auto", rule=rule)
                    h = tg.homophily_test(ug.adjacency, lab, n_perm=99, random_state=r)
                    comm = ug.communities(random_state=r)
                    from tangara.units import adjusted_rand

                    ar = adjusted_rand(comm, lab)
                    # Bayes-optimal agreement: share of edges whose endpoints share a label, best attainable
                    rows.append({"n": n, "separation": sep, "rule": rule, "rep": r, "k": ug.k,
                                 "share_same": h["share_same"], "expected": h["expected"],
                                 "isolated": float((ug.degrees() == 0).mean()), "communities": int(comm.nunique()),
                                 "ari": ar["ari"], "nmi": ar["nmi"]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ S5 Monte Carlo convergence
def s5():
    rows = []
    data = tg.load_example("social")
    res = tg.fit_graph(data.X, c=1.0)
    boot = res.bootstrap(n_boot=100 if FAST else 400, random_state=0)
    j = boot.jaccard_reference
    for b in range(1, len(j) + 1):
        rows.append({"study": "bootstrap", "B": b, "running_mean": float(j[:b].mean()),
                     "mc_se": float(j[:b].std(ddof=1) / np.sqrt(b)) if b > 1 else np.nan})
    # p-value of the weakest edge for several numbers of permutations and seeds
    weakest = res.edges.iloc[-1]
    A = res.adjacency.copy()
    for B in (99, 499, 1999):
        for seed in range(10 if FAST else 20):
            t = tg.edge_permutation_test(data.X, A, n_perm=B, method="block_conditional", random_state=seed)
            row = t[(t["u"] == weakest["u"]) & (t["v"] == weakest["v"])].iloc[0]
            rows.append({"study": "permutation", "B": B, "seed": seed, "p_value": float(row["p_value"])})
    # a non-edge with a weak signal: test all pairs once per B and seed, track the median p of non-edges
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ S6 dependent window graphs (no change)
def s6():
    """Slowly mixing series: consecutive window graphs are dependent. Size of the exchangeable, cyclic and
    automatic nulls, for the two-sample test (first vs second half) and for the scan."""
    rows = []
    win, m = 250, 10

    def switching(seed):
        """Same graph throughout; the external field of every node switches at random every 3 windows."""
        rng_ = np.random.default_rng(seed)
        parts = []
        for k_ in range(int(np.ceil(2 * m / 3))):
            f = rng_.choice([-0.6, 0.0, 0.6], size=P)
            parts.append(tg.simulate_glauber(adj(BASE), 3 * win, coupling=0.9, update_fraction=0.5,
                                              field=np.column_stack([np.zeros(P), f]),
                                              random_state=int(rng_.integers(1 << 30))).X)
        return pd.concat(parts, ignore_index=True).iloc[: 2 * m * win]

    for upd in (0.5, 0.05, 0.02, "switching field"):
        for r in range(R // 2 if not FAST else R // 4):
            if upd == "switching field":
                X = switching(30000 + r)
            else:
                X = tg.simulate_glauber(adj(BASE), 2 * m * win, coupling=0.9, update_fraction=upd,
                                         random_state=20000 + r).X
            smp = graph_samples(X, window=win, gap=0, estimator=EST)
            a, b = smp.subset(np.arange(len(smp)) < m), smp.subset(np.arange(len(smp)) >= m)
            row = {"update_fraction": upd, "rep": r}
            for perm in ("exchangeable", "block", "cyclic", "auto"):
                t = test_graph_change(a, b, n_perm=199, permutation=perm, random_state=r)
                sc = scan_graph_change(sample=smp, n_perm=199, permutation=perm, random_state=r)
                row[f"p_W_{perm}"] = t.p_value_w
                row[f"p_scan_{perm}"] = sc.p_value
            row["dependence_p"] = tg.window_dependence(smp, n_perm=199, random_state=r)["p_value"]
            rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ S7 bootstrap schemes vs fresh samples
def s7():
    """Is the bootstrap concordance close to the concordance of graphs from *new* data of the same model?"""
    rows = []
    gens = {"social": (tg.social_network_opinions, 3000, 0.5), "stocks": (tg.stock_market_moves, 3000, 0.5),
            "eeg": (tg.eeg_like_activity, 4000, 2.0)}
    n_data = 3 if not FAST else 2
    for name, (gen, n, c) in gens.items():
        est = tg.make_graph_estimator("global", c, 4)
        fresh = [gen(n, random_state=500 + k) for k in range(8)]
        graphs = [est.__class__(**est.get_params()).fit(f.X).adjacency_.to_numpy() for f in fresh]
        truth = fresh[0].adjacency.to_numpy() if hasattr(fresh[0].adjacency, "to_numpy") else fresh[0].adjacency
        for k in range(n_data):
            ref = graphs[k]
            others = [tg.jaccard(ref, g) for j, g in enumerate(graphs) if j != k]
            row = {"example": name, "data": k, "fresh_jaccard": float(np.mean(others)),
                   "ref_vs_truth": tg.jaccard(ref, truth)}
            for scheme in ("subsample", "iid", "stationary"):
                b = tg.bootstrap_graph(est, fresh[k].X, n_boot=40 if not FAST else 10, scheme=scheme,
                                        random_state=k)
                sm = b.summary()
                row[f"{scheme}_jaccard"] = sm["mean_jaccard"]
                row[f"{scheme}_extra"] = sm["extra_edges_mean"]
                row[f"{scheme}_recovered"] = sm["recovered_share"]
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import warnings

    warnings.filterwarnings("ignore")
    t0 = time.time()
    for name, fn in (("s1_size", s1), ("s2_power", s2), ("s3_window", s3), ("s4_units", s4), ("s5_mc", s5),
                     ("s6_dependent", s6), ("s7_bootstrap", s7)):
        cached(name, fn)
    print(f"all studies done in {time.time() - t0:.0f} s")

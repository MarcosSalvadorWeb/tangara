"""Monte-Carlo studies used in the v0.3 report. Results are cached in docs/report/cache/*.csv.

    python docs/report/run_studies.py [--force] [--only NAME ...]
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

import tangara as tg
from tangara import inference as inf
from tangara.api import make_graph_estimator
from tangara.datasets import EXAMPLES
from tangara.simulation import asymptotic_study

CACHE = Path(__file__).resolve().parent / "cache"
CACHE.mkdir(exist_ok=True)


def methods():
    return {
        "global c=0.5": make_graph_estimator("global", 0.5),
        "global c=1": make_graph_estimator("global", 1.0),
        "global c=2": make_graph_estimator("global", 2.0),
        "neighbourhood OR c=1": make_graph_estimator("neighborhood", 1.0, rule="or"),
        "neighbourhood AND c=1": make_graph_estimator("neighborhood", 1.0, rule="and"),
        "greedy KL chi2 n_eff": make_graph_estimator("greedy", 0.01, rule="and"),
        "lasso SGD l1=0.01": tg.api._LassoGraph(l1=0.01, rule="and"),
    }


def study_asymptotic():
    out = []
    for name, gen in EXAMPLES.items():
        t0 = time.time()
        s = asymptotic_study(gen, sizes=(500, 1000, 2000, 4000, 8000, 16000), n_rep=10, methods=methods(), n_jobs=2,
                             random_state=1)
        s["example"] = name
        out.append(s)
        print(name, f"{time.time() - t0:.0f}s", flush=True)
    return pd.concat(out)


def study_bootstrap():
    rows = []
    for name, gen in EXAMPLES.items():
        d = gen()
        c = {"social": 1.0, "stocks": 0.5, "eeg": 1.5}[name]
        est = make_graph_estimator("global", c)
        for scheme in ["iid", "mbb", "cbb", "stationary"]:
            r = inf.graph_bootstrap(est, d.X, n_boot=60, scheme=scheme, true_adjacency=d.adjacency, random_state=0)
            s = r.summary()
            rows.append({"example": name, "c": c, **{k: v for k, v in s.items() if k != "jaccard_ci95"},
                         "ci_low": s["jaccard_ci95"][0], "ci_high": s["jaccard_ci95"][1]})
            if scheme == "stationary":
                r.edge_frequency.to_csv(CACHE / f"edge_freq_{name}.csv")
                np.save(CACHE / f"jaccard_{name}.npy", r.jaccard_reference)
        print(name, flush=True)
    return pd.DataFrame(rows)


def study_permutation():
    rng = np.random.default_rng(3)

    def chain(n, stay):
        z = np.zeros(n, int)
        f = rng.random(n) > stay
        for t in range(1, n):
            z[t] = 1 - z[t - 1] if f[t] else z[t - 1]
        return z

    rows = []
    for stay, n_rep in [(0.5, 200), (0.9, 200), (0.97, 200)]:
        rej = {m: 0 for m in ["conditional", "crt", "block_conditional", "shift_conditional"]}
        for _ in range(n_rep):
            X = pd.DataFrame({"a": chain(1000, stay), "b": chain(1000, stay), "c": chain(1000, stay)})
            b = 2 * inf.default_block_length(X)
            for m in rej:
                bb = b if m in ("block_conditional", "shift_conditional") else 1
                rej[m] += inf._directional_test(X.to_numpy(), 0, 1, [2], np.full(3, 2), m, 199, bb, rng)[1] < 0.05
        for m, r in rej.items():
            rows.append({"persistence": stay, "method": m, "type1_error": r / n_rep, "reps": n_rep})
        print(stay, flush=True)
    # power / false-positive rate on the examples
    for name, gen in EXAMPLES.items():
        d = gen()
        est = make_graph_estimator("global", {"social": 1.0, "stocks": 0.5, "eeg": 1.5}[name]).fit(d.X)
        for m in ["conditional", "block_conditional"]:
            r = inf.edge_permutation_test(d.X, est, n_perm=999, method=m, pairs="all", random_state=0)
            truth = np.array([d.adjacency.loc[u, v] for u, v in zip(r.u, r.v)])
            rows.append({"example": name, "method": m, "power": r.loc[truth == 1, "significant"].mean(),
                         "fpr_non_edges": r.loc[truth == 0, "significant"].mean(), "block": r.attrs["block_size"]})
        print(name, flush=True)
    return pd.DataFrame(rows)


def study_tuning():
    rows = []
    grid = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    for name, gen in EXAMPLES.items():
        for n, rep in product([1000, 4000], range(4)):
            d = gen(n_samples=n, random_state=500 + rep)
            r = tg.fit_graph(d.X, tune=True, grid=grid)
            cmp = r.compare(d.adjacency)
            rows.append({"example": name, "n": n, "rep": rep, "c_cv": r.params["c"], **cmp})
        print(name, flush=True)
    return pd.DataFrame(rows)


def study_convergence():
    out = []
    for name, gen in EXAMPLES.items():
        d = gen()
        c = {"social": 1.0, "stocks": 0.5, "eeg": 1.5}[name]
        for sampling in ["window", "random"]:
            cv = inf.graph_convergence(make_graph_estimator("global", c), d.X, n_rep=10, sampling=sampling,
                                       true_adjacency=d.adjacency, random_state=0)
            cv["example"], cv["sampling"] = name, sampling
            out.append(cv)
    return pd.concat(out)


def exact_rho():
    """Exact second eigenvalue of the Glauber kernel (reversible: symmetrise with pi)."""
    res = {}
    for name in ["eeg", "social"]:
        d = EXAMPLES[name](n_samples=10)
        adj = d.adjacency.to_numpy()
        p = adj.shape[0]
        J = 0.8 if name == "eeg" else 0.9
        m = int(np.ceil(d.meta["update_fraction"] * p))
        S = np.array(list(product([0, 1], repeat=p)))
        N = len(S)
        energy = np.array([sum(J for u in range(p) for v in range(u + 1, p) if adj[u, v] and s[u] == s[v]) for s in S])
        pi = np.exp(energy - energy.max())
        pi /= pi.sum()
        K = np.zeros((N, N))
        pow2 = 2 ** np.arange(p)[::-1]
        for v in range(p):
            nb = np.flatnonzero(adj[v])
            agree1 = (S[:, nb] == 1).sum(1) * J
            agree0 = (S[:, nb] == 0).sum(1) * J
            p1 = 1 / (1 + np.exp(agree0 - agree1))
            base = S @ pow2 - S[:, v] * pow2[v]
            K[np.arange(N), base] += (1 - p1) / p
            K[np.arange(N), base + pow2[v]] += p1 / p
        D = np.sqrt(pi)
        Ssym = (D[:, None] * K) / D[None, :]
        ev = np.linalg.eigvalsh((Ssym + Ssym.T) / 2)
        ev = np.sort(np.abs(ev))[::-1]
        res[name] = {"rho_single_update": float(ev[1]), "updates_per_step": m, "rho_exact": float(ev[1] ** m)}
        print(name, res[name], flush=True)
    return res


STUDIES = {"asymptotic": study_asymptotic, "bootstrap": study_bootstrap, "permutation": study_permutation,
           "tuning": study_tuning, "convergence": study_convergence}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    for name, f in STUDIES.items():
        if a.only and name not in a.only:
            continue
        path = CACHE / f"{name}.csv"
        if path.exists() and not a.force:
            continue
        t0 = time.time()
        f().to_csv(path, index=False)
        print(f"== {name} done in {time.time() - t0:.0f}s", flush=True)
    if not (CACHE / "rho.json").exists() or a.force or (a.only and "rho" in a.only):
        (CACHE / "rho.json").write_text(json.dumps(exact_rho(), indent=2))

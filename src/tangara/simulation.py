"""Monte-Carlo studies of the estimators' asymptotic behaviour.

:func:`asymptotic_study` estimates, for each method and sample size ``n``,

* ``P(G_hat = G*)`` — probability of exact recovery (the event of Theorem 4 of
  Leonardi & Severino, 2023, whose probability must tend to 1);
* the mean Jaccard index with the true graph and the numbers of false
  positive / false negative edges;
* the mean computing time,

by simulating ``n_rep`` independent series of length ``n`` from a generator.
:func:`sample_size_needed` reads off the smallest ``n`` with
``P(exact) >= target``.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, Optional, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone

from ._parallel import default_rng as _default_rng
from .inference import hamming, jaccard

DEFAULT_METHODS = None  # filled lazily to avoid import cycles


def default_methods(c: float = 0.5, max_degree: int = 4) -> Dict[str, object]:
    """The estimators compared in the report (fixed penalty, as in the theory)."""
    from .api import make_graph_estimator

    return {
        "global (Leonardi-Severino)": make_graph_estimator("global", c, max_degree),
        "neighbourhood, OR": make_graph_estimator("neighborhood", c, max_degree, rule="or"),
        "neighbourhood, AND": make_graph_estimator("neighborhood", c, max_degree, rule="and"),
        "greedy KL (chi2, n_eff)": make_graph_estimator("greedy", 0.01, max_degree, rule="and"),
    }


def _one(generator, n, rep, methods, seed):
    data = generator(n_samples=n, random_state=seed)
    T = data.adjacency.to_numpy()
    rows = []
    for name, est in methods.items():
        t0 = time.perf_counter()
        A = clone(est).fit(data.X).adjacency_.to_numpy()
        dt = time.perf_counter() - t0
        up = np.triu(np.ones_like(T, bool), 1)
        rows.append({"method": name, "n": n, "rep": rep, "exact": hamming(A, T) == 0, "jaccard": jaccard(A, T),
                     "false_pos": int(((A > 0) & (T == 0) & up).sum()),
                     "false_neg": int(((A == 0) & (T > 0) & up).sum()), "seconds": dt})
    return rows


def asymptotic_study(generator: Callable, sizes: Sequence[int] = (250, 500, 1000, 2000, 4000, 8000),
                     n_rep: int = 20, methods: Optional[Dict[str, object]] = None, n_jobs: int = 1,
                     random_state: int = 0) -> pd.DataFrame:
    """Recovery of the true graph as a function of ``n``.

    ``generator(n_samples=..., random_state=...)`` must return an object with
    ``.X`` and ``.adjacency`` (e.g. :func:`tangara.load_example` generators).
    Returns one row per (method, n, replicate).
    """
    methods = methods or default_methods()
    seeds = _default_rng(random_state).integers(0, 2**31 - 1, (len(sizes), n_rep))
    jobs = [(n, r, int(seeds[i, r])) for i, n in enumerate(sizes) for r in range(n_rep)]
    if n_jobs == 1:
        out = [_one(generator, n, r, methods, s) for n, r, s in jobs]
    else:
        out = Parallel(n_jobs=n_jobs)(delayed(_one)(generator, n, r, methods, s) for n, r, s in jobs)
    return pd.DataFrame([row for rows in out for row in rows])


def summarize_study(study: pd.DataFrame) -> pd.DataFrame:
    """Mean of each metric (and a binomial s.e. of P(exact)) per method and n."""
    g = study.groupby(["method", "n"])
    s = g.agg(p_exact=("exact", "mean"), jaccard=("jaccard", "mean"), false_pos=("false_pos", "mean"),
              false_neg=("false_neg", "mean"), seconds=("seconds", "mean"), reps=("exact", "size")).reset_index()
    s["p_exact_se"] = np.sqrt(s["p_exact"] * (1 - s["p_exact"]) / s["reps"])
    return s


def sample_size_needed(study: pd.DataFrame, target: float = 0.9) -> pd.Series:
    """Smallest simulated ``n`` with ``P(exact) >= target`` for each method (NaN if never reached)."""
    s = summarize_study(study)
    out = {}
    for m, g in s.groupby("method"):
        ok = g[g["p_exact"] >= target]
        out[m] = int(ok["n"].min()) if len(ok) else np.nan
    return pd.Series(out, name=f"n for P(exact) >= {target}")

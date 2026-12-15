"""Temporal Markov graph: lagged variables as candidate neighbours, and a whole-graph estimate."""

import numpy as np
import pandas as pd

import tangara as tg

rng = np.random.default_rng(0)
n = 3000
a = rng.integers(0, 2, n)
b = np.where(rng.random(n) < 0.85, a, 1 - a)            # a - b (same time)
c = np.r_[0, np.where(rng.random(n - 1) < 0.8, b[:-1], 1 - b[:-1])]  # b_{t-1} -> c_t
d = rng.integers(0, 2, n)
X = pd.DataFrame({"a": a, "b": b, "c": c, "d": d})

# 1. neighbourhood of c_t among present and lag-1 variables (and c_{t-1})
Xl, yl = tg.add_lags(X.drop(columns="c"), lags=[1], y=X["c"], y_lags=[1], y_name="c")
sel = tg.MRFNeighborhoodSelector(c0=0.3, k_max=3).fit(Xl, yl)
print("neighbourhood of c_t:", sel.neighbors_names_)

# 2. contemporaneous graph with the AND rule
graph = tg.MRFGraphEstimator(tg.MRFNeighborhoodSelector(c0=0.3, k_min=0, k_max=2), rule="and").fit(X)
print("neighbourhoods:", graph.neighborhoods_)
print("edges:", graph.edges())
print(graph.adjacency_)

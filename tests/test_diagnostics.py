import numpy as np
import pytest

import tangara as tg
from tangara import diagnostics as dg


def ar1(n=3000, phi=0.7, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    e = rng.normal(size=n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def test_acf_ar1():
    r = dg.acf(ar1(), 5)
    assert r[0] == 1.0
    np.testing.assert_allclose(r[1:4], [0.7, 0.49, 0.343], atol=0.06)
    assert dg.acf(np.ones(50), 3).tolist() == [0, 0, 0, 0]


def test_dependence_length():
    x = ar1()
    assert dg.last_significant_lag(x, 10) >= 4
    assert dg.last_significant_lag(np.random.default_rng(1).normal(size=3000), 10) <= 10
    info = dg.estimate_block_size(x, np.column_stack([x, ar1(seed=3)]))
    assert 3 <= info["block_size"] <= 300
    assert dg.estimate_block_size(x, method="dominant_period")["block_size"] >= 3


def test_stationarity():
    pytest.importorskip("statsmodels")
    rng = np.random.default_rng(0)
    white = rng.normal(size=500)
    walk = np.cumsum(rng.normal(size=500))
    assert dg.stationarity_tests(white)["verdict"] == "stationary"
    assert dg.stationarity_tests(walk)["verdict"] == "non-stationary"
    assert dg.stationarity_tests(white[:5])["verdict"] == "insufficient data"
    roll = dg.rolling_statistics(white, 50)
    assert roll["rolling_mean"].notna().sum() == 451
    radf = dg.rolling_adf(white, 200, step=50)
    assert len(radf) == 7
    tab = dg.stationarity_table(np.column_stack([white, walk]))
    assert tab.shape[0] == 2


def test_information_measures():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 2, 5000)
    b = rng.integers(0, 2, 5000)
    assert dg.entropy(a) == pytest.approx(1.0, abs=0.01)
    assert dg.mutual_information(a, a) == pytest.approx(dg.entropy(a))
    assert dg.mutual_information(a, b) < 0.01
    c = a ^ b
    assert dg.mutual_information(a, c) < 0.01
    assert dg.conditional_mutual_information(a, c, b) == pytest.approx(1.0, abs=0.02)
    gain = dg.temporal_information_gain(ar1(), max_lag=3)
    assert gain["information_gain"].iloc[0] > 0.2


def test_block_bootstrap_indices():
    idx = dg.moving_block_bootstrap_indices(103, 10, random_state=0)
    assert len(idx) == 103 and idx.max() < 103
    assert np.all(np.diff(idx[:10]) == 1)
    cidx = dg.circular_block_bootstrap_indices(50, 7, random_state=0)
    assert len(cidx) == 50 and cidx.max() < 50
    sub = dg.block_subsample_indices(100, 0.5, 10, random_state=0)
    assert len(sub) == 50 and np.all(np.diff(sub) > 0)


def test_stability():
    d = tg.simulate_binary_mrf(1200, 8, neighbors=(1, 6), persistence=0.4, random_state=2)
    sel = tg.MRFNeighborhoodSelector(c0=0.3, k_max=3)
    res = dg.bootstrap_stability(sel, d.X, d.y, n_boot=30, random_state=0)
    assert res.reference == tuple(sorted(d.neighbors, key=lambda c: res.reference.index(c)))
    assert res.selection_frequency[d.neighbors].min() > 0.8
    assert res.reference_frequency > 0.6
    assert 0 <= res.mean_pairwise_jaccard <= 1
    assert res.summary()["n_replicates"] == 30
    folds = dg.fold_stability(sel, d.X, d.y, tg.TemporalSplit(4))
    assert len(folds.neighborhoods) == 4


def test_sufficiency():
    d = tg.simulate_binary_mrf(2000, 8, neighbors=(2, 5), persistence=0.2, random_state=4)
    good = dg.neighborhood_sufficiency(d.X, d.y, d.neighbors, n_random=20, random_state=0)
    bad = dg.neighborhood_sufficiency(d.X, d.y, ["x2"])
    s = good.summary
    assert abs(s["delta_logloss"]) < 0.02
    assert s["information_retained"] > 0.9
    assert s["random_better_share"] < 0.1
    assert bad.summary["top_residual_variable"] == "x5"
    assert len(good.pointwise) == s["n_test"]
    log = dg.neighborhood_sufficiency(d.X, d.y, d.neighbors, neighborhood_model="logistic")
    assert log.summary["logloss_neighborhood"] > 0


def test_plotting_smoke(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    from tangara import plotting

    d = tg.simulate_binary_mrf(600, 5, neighbors=(0,), random_state=0)
    search = tg.MRFSearchCV(c0_grid=[0.1, 0.5], k_max_grid=[1, 2], cv=tg.TemporalSplit(3)).fit(d.X, d.y)
    search.plot()
    plotting.plot_path(search.best_estimator_.path_summary())
    plotting.plot_acf(ar1())
    plotting.plot_selection_frequency(dg.fold_stability(tg.MRFNeighborhoodSelector(), d.X, d.y))
    plotting.plot_rolling(dg.rolling_statistics(ar1(500), 50))

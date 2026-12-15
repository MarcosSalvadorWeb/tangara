import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, cross_val_score

import tangara as tg


@pytest.fixture(scope="module")
def sim():
    return tg.simulate_binary_mrf(1500, 10, neighbors=(3, 6), persistence=0.3, random_state=1)


def test_recovers_true_neighborhood():
    hits = 0
    for seed in range(10):
        d = tg.simulate_binary_mrf(1500, 10, neighbors=(3, 6), persistence=0.3, random_state=seed)
        sel = tg.MRFNeighborhoodSelector(c0=0.3, k_max=4).fit(d.X, d.y)
        hits += set(sel.neighbors_names_) == set(d.neighbors)
    assert hits >= 9


def test_path_is_monotone_and_c0_controls_size(sim):
    sel = tg.MRFNeighborhoodSelector(c0=0.3, k_min=0, k_max=4).fit(sim.X, sim.y)
    assert sel.path_["objective"].is_monotonic_increasing
    ks = sel.path_summary([0.0, 0.3, 50.0])["k"].tolist()
    assert ks[0] == 4 and ks[-1] == 0 and ks[0] >= ks[1] >= ks[2]


def test_forward_search_and_cv_criterion(sim):
    fwd = tg.MRFNeighborhoodSelector(search="forward", k_max=4).fit(sim.X, sim.y)
    cvc = tg.MRFNeighborhoodSelector(criterion="cv", cv=tg.TemporalSplit(4, gap=10)).fit(sim.X, sim.y)
    assert set(fwd.neighbors_names_) == set(sim.neighbors)
    assert set(cvc.neighbors_names_) == set(sim.neighbors)


def test_parallel_matches_serial(sim):
    a = tg.MRFNeighborhoodSelector(k_max=3).fit(sim.X, sim.y)
    b = tg.MRFNeighborhoodSelector(k_max=3, n_jobs=2).fit(sim.X, sim.y)
    pd.testing.assert_frame_equal(a.path_, b.path_)


def test_screening_truncation(sim):
    sel = tg.MRFNeighborhoodSelector(max_candidates=4, screening="mutual_info").fit(sim.X, sim.y)
    assert len(sel.candidates_) == 4
    assert set(sel.neighbors_).issubset(set(sel.candidates_))


def test_probabilities_are_valid(sim):
    sel = tg.MRFNeighborhoodSelector().fit(sim.X, sim.y)
    p = sel.predict_proba(sim.X)
    assert p.shape == (len(sim.y), 2)
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    assert set(np.unique(sel.predict(sim.X))) <= {0, 1}
    table = sel.conditional_table()
    assert table["n"].sum() == len(sim.y)


def test_sklearn_compatibility(sim):
    sel = tg.MRFNeighborhoodSelector(k_max=2)
    assert clone(sel).get_params()["k_max"] == 2
    gs = GridSearchCV(sel, {"c0": [0.1, 1.0]}, cv=tg.TemporalSplit(3)).fit(sim.X, sim.y)
    assert gs.best_params_["c0"] in (0.1, 1.0)
    scores = cross_val_score(sel, sim.X, sim.y, cv=tg.TemporalSplit(3))
    assert np.all(scores < 0)  # mean log-likelihood


def test_multiclass_and_multistate():
    rng = np.random.default_rng(0)
    n = 2000
    X = rng.integers(0, 3, size=(n, 6))
    logits = np.stack([np.zeros(n), 1.5 * (X[:, 2] == 1), 1.5 * (X[:, 4] == 2)], axis=1)
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.array(["L", "C", "R"])[[rng.choice(3, p=pi) for pi in p]]
    sel = tg.MRFNeighborhoodSelector(c0=0.2, k_max=3).fit(X, y)
    assert set(sel.neighbors_) == {2, 4}
    assert sel.n_params_ == 9 * 2
    assert list(sel.classes_) == ["C", "L", "R"]
    assert sel.predict_proba(X).shape == (n, 3)


def test_unseen_values_fall_back():
    X = np.array([[0, 0], [1, 1], [0, 1], [1, 0]] * 10)
    y = X[:, 0]
    model = tg.EmpiricalConditionalModel(neighbors=[0]).fit(X, y)
    p = model.predict_proba(np.array([[5, 0]]))
    np.testing.assert_allclose(p, [[0.5, 0.5]])
    model_m = tg.EmpiricalConditionalModel(neighbors=[0], unseen="marginal").fit(X, y)
    np.testing.assert_allclose(model_m.predict_proba(np.array([[5, 0]])), [model_m.marginal_])


def test_input_validation():
    with pytest.raises(ValueError, match="integer-coded"):
        tg.MRFNeighborhoodSelector().fit(np.array([[0.5, 1.0], [1.0, 0.0]]), [0, 1])
    with pytest.raises(ValueError):
        tg.MRFNeighborhoodSelector(k_min=3, k_max=1).fit(np.zeros((10, 2), int), [0, 1] * 5)
    with pytest.raises(KeyError):
        tg.EmpiricalConditionalModel(neighbors=["nope"]).fit(pd.DataFrame({"a": [0, 1]}), [0, 1])


def test_names_and_indices_equivalent(sim):
    a = tg.EmpiricalConditionalModel(neighbors=sim.neighbors).fit(sim.X, sim.y)
    idx = [list(sim.X.columns).index(c) for c in sim.neighbors]
    b = tg.EmpiricalConditionalModel(neighbors=idx).fit(sim.X.to_numpy(), sim.y)
    np.testing.assert_allclose(a.predict_proba(sim.X), b.predict_proba(sim.X.to_numpy()))


def test_graph_estimator():
    rng = np.random.default_rng(3)
    n = 3000
    a = rng.integers(0, 2, n)
    b = np.where(rng.random(n) < 0.85, a, 1 - a)  # a - b
    c = np.where(rng.random(n) < 0.85, b, 1 - b)  # b - c
    d = rng.integers(0, 2, n)
    X = pd.DataFrame({"a": a, "b": b, "c": c, "d": d})
    g = tg.MRFGraphEstimator(tg.MRFNeighborhoodSelector(c0=0.3, k_min=0, k_max=2)).fit(X)
    assert set(g.edges()) == {("a", "b"), ("b", "c")}


def test_lagged_neighborhood():
    rng = np.random.default_rng(5)
    n = 2000
    x = rng.integers(0, 2, (n, 4))
    y = np.zeros(n, dtype=int)
    y[1:] = np.where(rng.random(n - 1) < 0.85, x[:-1, 2], 1 - x[:-1, 2])  # y_t depends on x2_{t-1}
    Xl, yl = tg.add_lags(pd.DataFrame(x, columns=list("abcd")), lags=[1], y=y, y_lags=[1])
    sel = tg.MRFNeighborhoodSelector(c0=0.3, k_max=2).fit(Xl, yl)
    assert sel.neighbors_names_ == ["c_lag1"]


def test_preprocessing():
    df = pd.DataFrame({"u": np.arange(10.0), "v": [0, 1] * 5})
    b = tg.binarize(df)
    assert b["u"].tolist() == [0] * 5 + [1] * 5
    q = tg.discretize(df, n_states=4)
    assert q["u"].nunique() == 4 and q["v"].tolist() == [0, 1] * 5

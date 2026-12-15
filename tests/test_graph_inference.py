from itertools import product

import numpy as np
import pandas as pd
import pytest

import tangara as tg
from tangara import inference as inf


# ------------------------------------------------------------------ Glauber dynamics
def exact_glauber_kernel(adj, J, A, m):
    d = adj.shape[0]
    states = list(product(range(A), repeat=d))
    idx = {s: i for i, s in enumerate(states)}
    K = np.zeros((len(states), len(states)))
    for s in states:
        for v in range(d):
            e = np.array([sum(J for u in np.flatnonzero(adj[v]) if s[u] == a) for a in range(A)], float)
            p = np.exp(e - e.max())
            p /= p.sum()
            for a in range(A):
                t = list(s)
                t[v] = a
                K[idx[s], idx[tuple(t)]] += p[a] / d
    P = np.linalg.matrix_power(K, m)
    w = np.array([np.exp(sum(J for u in range(d) for v in range(u + 1, d) if adj[u, v] and s[u] == s[v]))
                  for s in states])
    return states, P, w / w.sum()


def test_glauber_stationary_law_is_the_potts_field():
    adj = np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]])
    states, P, pi = exact_glauber_kernel(adj, 0.9, 2, m=2)
    np.testing.assert_allclose(pi @ P, pi, atol=1e-12)  # invariance
    g = tg.simulate_glauber(adj, 60000, coupling=0.9, update_fraction=0.5, random_state=0)
    freq = g.X.value_counts(normalize=True)
    emp = np.array([freq.get(s, 0.0) for s in states])
    assert np.abs(emp - pi).max() < 0.01


def test_examples_have_expected_structure():
    for name, (p, A) in {"social": (12, 2), "stocks": (9, 3), "eeg": (10, 2)}.items():
        d = tg.load_example(name, n_samples=500)
        assert d.X.shape == (500, p) and d.X.to_numpy().max() == A - 1
        assert (d.adjacency.to_numpy() == d.adjacency.to_numpy().T).all() and len(d.edges) > 0


# ------------------------------------------------------------------ global estimator
@pytest.fixture(scope="module")
def social():
    return tg.load_example("social")


def test_global_estimator_recovers_social_graph(social):
    est = tg.GlobalMRFGraphEstimator(c=1.0).fit(social.X)
    assert inf.hamming(est.adjacency_.to_numpy(), social.adjacency.to_numpy()) == 0
    assert est.history_["score"].is_monotonic_increasing
    assert set(est.edge_table().columns) == {"u", "v", "strength"} and (est.edge_table().strength > 0).all()


def test_global_criterion_formula(social):
    X = social.X.iloc[:, :5]
    est = tg.GlobalMRFGraphEstimator(c=0.7, search="exhaustive").fit(X)
    A = est.adjacency_.to_numpy()
    n = len(X)
    manual = 0.0
    for v in range(5):
        nb = [X.columns[u] for u in np.flatnonzero(A[v])]
        m = tg.EmpiricalConditionalModel(neighbors=nb, alpha=0).fit(X, X.iloc[:, v])
        manual += m.log_likelihood(X, X.iloc[:, v]) - 0.7 * np.log(n) * 2 ** len(nb)
    assert est.score_ == pytest.approx(manual, rel=1e-10)
    greedy = tg.GlobalMRFGraphEstimator(c=0.7, init="empty").fit(X)
    assert greedy.score_ <= est.score_ + 1e-9  # exhaustive is the global maximum


def test_annealing_never_worse_than_greedy(social):
    g = tg.GlobalMRFGraphEstimator(c=0.5, init="empty").fit(social.X)
    a = tg.GlobalMRFGraphEstimator(c=0.5, init="empty", search="annealing", n_iter=500, random_state=0).fit(social.X)
    assert a.score_ >= g.score_ - 1e-9


# ------------------------------------------------------------------ Jaccard / bootstrap
def test_jaccard_and_hamming():
    A = np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]])
    B = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    assert inf.jaccard(A, B) == pytest.approx(1 / 3) and inf.hamming(A, B) == 2
    assert inf.jaccard(np.zeros((3, 3)), np.zeros((3, 3))) == 1.0


def test_bootstrap_iid_is_more_optimistic_than_block(social):
    est = tg.GlobalMRFGraphEstimator(c=1.0)
    X = social.X.iloc[:1500]
    iid = inf.graph_bootstrap(est, X, n_boot=15, scheme="iid", random_state=0)
    blk = inf.graph_bootstrap(est, X, n_boot=15, scheme="stationary", random_state=0)
    assert iid.summary()["mean_jaccard"] > blk.summary()["mean_jaccard"]
    assert blk.block_size > 5 and blk.edge_frequency.shape == (12, 12)
    assert np.allclose(blk.edge_frequency, blk.edge_frequency.T)
    s = blk.summary()
    assert 0 <= s["jaccard_ci95"][0] <= s["mean_jaccard"] <= s["jaccard_ci95"][1] <= 1


def test_convergence_increases(social):
    c = inf.graph_convergence(tg.GlobalMRFGraphEstimator(c=1.0), social.X, sizes=[200, 2500], n_rep=5,
                              true_adjacency=social.adjacency, random_state=0)
    m = c.groupby("m")["jaccard_truth"].mean()
    assert m.loc[2500] > m.loc[200] and m.loc[2500] > 0.9


# ------------------------------------------------------------------ permutation tests
def test_multiplicity_corrections_match_statsmodels():
    sm = pytest.importorskip("statsmodels.stats.multitest")
    p = np.random.default_rng(0).random(30) ** 2
    np.testing.assert_allclose(inf.holm(p), sm.multipletests(p, method="holm")[1])
    np.testing.assert_allclose(inf.benjamini_hochberg(p), sm.multipletests(p, method="fdr_bh")[1])


def test_permutation_calibrated_under_iid_null():
    rng = np.random.default_rng(1)
    rej = {"conditional": 0, "crt": 0, "block_conditional": 0}
    for _ in range(60):
        X = rng.integers(0, 2, (400, 3))
        for m in rej:
            rej[m] += inf._directional_test(X, 0, 1, [2], np.full(3, 2), m, 99, 5, rng)[1] < 0.05
    assert all(r / 60 < 0.15 for r in rej.values())


def test_block_permutation_controls_type1_under_persistence():
    rng = np.random.default_rng(2)

    def chain(n):
        z = np.zeros(n, int)
        for t in range(1, n):
            z[t] = z[t - 1] if rng.random() < 0.95 else 1 - z[t - 1]
        return z

    rej_naive = rej_block = 0
    for _ in range(40):
        X = pd.DataFrame({"a": chain(800), "b": chain(800), "c": chain(800)})
        b = 2 * inf.default_block_length(X)
        rej_naive += inf._directional_test(X.to_numpy(), 0, 1, [2], np.full(3, 2), "conditional", 99, 1, rng)[1] < .05
        rej_block += inf._directional_test(X.to_numpy(), 0, 1, [2], np.full(3, 2), "block_conditional", 99, b,
                                           rng)[1] < .05
    assert rej_naive / 40 > 0.3 and rej_block / 40 < 0.2


def test_edge_permutation_test_on_example(social):
    X = social.X.iloc[:2000]
    est = tg.GlobalMRFGraphEstimator(c=1.0).fit(X)
    with pytest.warns(UserWarning, match="too small"):
        inf.edge_permutation_test(X, est, n_perm=19, pairs="all", random_state=0)
    r = inf.edge_permutation_test(X, est, n_perm=999, pairs="all", random_state=0)
    truth = np.array([social.adjacency.loc[u, v] for u, v in zip(r.u, r.v)])
    assert r.loc[truth == 1, "significant"].mean() > 0.9
    assert r.loc[truth == 0, "significant"].mean() < 0.1
    assert {"p_value", "p_holm", "q_bh", "lr_stat"} <= set(r.columns)
    for m in ["shift_conditional", "crt"]:
        assert len(inf.edge_permutation_test(X, est, n_perm=19, method=m, random_state=0)) == len(est.edges())


# ------------------------------------------------------------------ API
def test_fit_graph_api(social):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    r = tg.fit_graph(social.X.iloc[:2000], tune=True, grid=[0.1, 0.5, 1.0, 2.0])
    assert r.compare(social.adjacency)["jaccard"] > 0.9
    assert "Edge list" in r.summary() and r.tuning["selected"].sum() == 1
    assert len(r.plot(true_adjacency=social.adjacency).axes) >= 2
    r.plot_tuning()
    assert r.conditional_table("Gil").shape[0] == 2 ** int(r.adjacency.loc["Gil"].sum())
    for method in ["neighborhood", "greedy"]:
        assert tg.fit_graph(social.X.iloc[:800], method=method).adjacency.shape == (12, 12)

from itertools import product

import numpy as np
import pytest

import tangara as tg
from tangara import diagnostics as dg
from tangara.penalties import penalty_value


def mrfse_L_vertex(X, v, W, A):
    """Python transcription of L_vertex (without penalty) from the mrfse C++ code (Carvalho, 2023, A.3)."""
    L = 0.0
    for a in range(A):
        for aW in product(range(A), repeat=len(W)):
            mask = np.all(X[:, W] == aW, axis=1) if W else np.ones(len(X), bool)
            n_w = mask.sum()
            n_vw = np.sum(mask & (X[:, v] == a))
            p_hat = 1.0 / A if n_w == 0 else n_vw / n_w
            if n_vw:
                L += n_vw * np.log(p_hat)
    return L


@pytest.fixture(scope="module")
def dag_sample():
    dag = np.zeros((5, 5), int)
    dag[0, 2] = dag[1, 2] = dag[2, 3] = 1  # v-structure 0 -> 2 <- 1, then 2 -> 3
    return tg.simulate_dag_mrf(dag, 4000, alphabet_size=3, random_state=0)


def test_moral_graph_and_sampler(dag_sample):
    m = dag_sample.moral
    assert m[0, 1] == 1  # parents married
    assert dag_sample.neighborhoods["x2"] == ["x0", "x1", "x3"]
    assert dag_sample.neighborhoods["x4"] == []
    assert set(np.unique(dag_sample.X.to_numpy())) == {0, 1, 2}
    t = dag_sample.conditional_tables[0][0]
    freq = np.bincount(dag_sample.X["x0"], minlength=3) / 4000
    np.testing.assert_allclose(freq, t, atol=0.03)
    assert all(tab.min() >= 1 / 9 for tab in dag_sample.conditional_tables)


def test_alpha0_likelihood_matches_mrfse(dag_sample):
    X = dag_sample.X.to_numpy()
    for W in [[], [0], [0, 1], [0, 1, 3]]:
        ours = tg.EmpiricalConditionalModel(neighbors=W, alpha=0).fit(X, X[:, 2]).log_likelihood(X, X[:, 2])
        assert ours == pytest.approx(mrfse_L_vertex(X, 2, W, 3), rel=1e-9)


def test_mrfse_penalty():
    assert penalty_value(0.5, n_params=9 * 2, n_samples=1000, penalty="mrfse", n_classes=3) == pytest.approx(
        0.5 * 9 * np.log(1000) / np.log(3))
    assert penalty_value(1, 4, 100, "bic") == pytest.approx(2 * np.log(100))


def test_annealing_search_matches_exhaustive():
    d = tg.simulate_binary_mrf(1500, 14, neighbors=(3, 9, 12), persistence=0.2, random_state=1)
    ex = tg.MRFNeighborhoodSelector(c0=0.3, k_max=4).fit(d.X, d.y)
    sa = tg.MRFNeighborhoodSelector(c0=0.3, k_max=4, search="annealing", anneal_iter=300, random_state=0).fit(d.X, d.y)
    assert set(sa.neighbors_names_) == set(ex.neighbors_names_) == set(d.neighbors)
    assert sa.path_["n_evaluated"].sum() < ex.path_["n_evaluated"].sum()


def test_conditional_influence_is_conditional_mutual_information(dag_sample):
    X = dag_sample.X.to_numpy()
    n_states = np.full(5, 3)
    d = tg.conditional_influence(X, X[:, 2], 3, [0, 1], n_states, 3)
    cmi_bits = dg.conditional_mutual_information(X[:, 2], X[:, 3], X[:, [0, 1]])
    assert d == pytest.approx(cmi_bits * np.log(2), rel=1e-9)


def test_greedy_kl_recovers_graph(dag_sample):
    # i.i.d. sample: no effective-sample-size correction needed
    g = tg.MRFGraphEstimator(tg.KLGreedySelector(tau="chi2", n_effective=None), rule="or").fit(dag_sample.X)
    np.testing.assert_array_equal(g.adjacency_.to_numpy(), dag_sample.moral)
    # the fixed mrfse threshold (10 log n / n) is conservative: no false edges, but it can miss the
    # "married parents" edge x0 - x1, which is only visible conditionally on their common child
    a = tg.MRFGraphEstimator(tg.KLGreedySelector(tau="auto", n_effective=None), rule="or").fit(
        dag_sample.X).adjacency_.to_numpy()
    assert np.all(a <= dag_sample.moral)
    sel = tg.KLGreedySelector(tau="chi2", n_effective=None).fit(dag_sample.X.drop(columns="x2"), dag_sample.X["x2"])
    assert set(sel.neighbors_names_) == {"x0", "x1", "x3"}
    assert {"step", "candidate", "influence", "threshold", "added"} <= set(sel.history_.columns)


def test_penalized_graph_alphabet3(dag_sample):
    g = tg.MRFGraphEstimator(tg.MRFNeighborhoodSelector(c0=1.0, penalty="mrfse", alpha=0, k_min=0, k_max=3),
                              rule="or").fit(dag_sample.X)
    np.testing.assert_array_equal(g.adjacency_.to_numpy(), dag_sample.moral)


# ------------------------------------------------------------------ SGD
@pytest.fixture(scope="module")
def sim():
    return tg.simulate_binary_mrf(3000, 10, neighbors=(2, 7), random_state=0)


@pytest.mark.parametrize("optimizer,lr", [("adam", 0.05), ("sgd", 0.5)])
def test_sgd_saturated_converges_to_empirical(sim, optimizer, lr):
    emp = tg.EmpiricalConditionalModel(neighbors=["x2", "x7"], alpha=0).fit(sim.X, sim.y)
    s = tg.SGDConditionalModel(neighbors=["x2", "x7"], parametrization="saturated", l2=0, optimizer=optimizer,
                                learning_rate=lr, schedule="cosine", early_stopping=False, n_epochs=200,
                                batch_size=64, random_state=0).fit(sim.X, sim.y)
    np.testing.assert_allclose(s.predict_proba(sim.X), emp.predict_proba(sim.X), atol=5e-3)


def test_sgd_main_effects_match_logistic_regression(sim):
    from sklearn.linear_model import LogisticRegression

    cols = ["x2", "x7"]
    lr = LogisticRegression(C=1e6, max_iter=5000).fit(sim.X[cols], sim.y)
    s = tg.SGDConditionalModel(neighbors=cols, l2=0, early_stopping=False, n_epochs=200, schedule="cosine",
                                batch_size=64, random_state=0).fit(sim.X, sim.y)
    np.testing.assert_allclose(s.predict_proba(sim.X)[:, 1], lr.predict_proba(sim.X[cols])[:, 1], atol=5e-3)


def test_sgd_group_lasso_selects_neighborhood(sim):
    s = tg.SGDConditionalModel(l1=0.01, random_state=0).fit(sim.X, sim.y)
    assert s.selected_variables_ == ["x2", "x7"]
    assert np.all(s.coef_table().loc[["x0=1", "x5=1"]].to_numpy() == 0)


def test_sgd_options_and_early_stopping(sim):
    for sched in ["constant", "inverse", "cosine"]:
        s = tg.SGDConditionalModel(neighbors=["x2", "x7"], parametrization="interactions", schedule=sched,
                                    n_epochs=30, random_state=0, validation="random").fit(sim.X, sim.y)
        assert len(s.loss_curve_) == s.n_epochs_ and len(s.lr_curve_) == s.n_epochs_
        assert s.score(sim.X, sim.y) > -0.6
    s = tg.SGDConditionalModel(neighbors=["x2", "x7"], patience=3, n_epochs=500, random_state=0).fit(sim.X, sim.y)
    assert s.converged_ and s.best_epoch_ < s.n_epochs_
    assert np.argmin(s.val_loss_curve_) == s.best_epoch_
    assert "x2=1:x7=1" in tg.SGDConditionalModel(neighbors=["x2", "x7"], parametrization="interactions",
                                                  n_epochs=5).fit(sim.X, sim.y).terms_


def test_sgd_multiclass(dag_sample):
    X = dag_sample.X.drop(columns="x2")
    y = dag_sample.X["x2"]
    s = tg.SGDConditionalModel(neighbors=["x0", "x1", "x3"], parametrization="interactions", max_order=3,
                                random_state=0).fit(X, y)
    emp = tg.EmpiricalConditionalModel(neighbors=["x0", "x1", "x3"]).fit(X, y)
    assert s.predict_proba(X).shape == (len(y), 3)
    assert s.score(X, y) == pytest.approx(emp.score(X, y), abs=0.02)

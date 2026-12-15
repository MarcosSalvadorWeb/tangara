import numpy as np
import pytest

import tangara as tg
from tangara import metrics


@pytest.fixture(scope="module")
def sim():
    return tg.simulate_binary_mrf(1200, 9, neighbors=(2, 7, 4), persistence=0.3, random_state=0)


def test_search_space_enumeration_and_cost():
    sp = tg.SearchSpace(c0=tg.logspace(0.01, 1, 5), k_max=[2, 3], alpha=[0.5, 1.0])
    assert sp.size == 20 and len(sp.grid()) == 20
    desc = sp.describe()
    assert desc.loc[desc.parameter == "c0", "n_values"].item() == 5
    cost = sp.cost(n_candidates=10, k_min=1, n_folds=4)
    assert cost["neighbourhoods_per_path"] == 10 + 45 + 120
    assert cost["paths_per_fold"] == 2 and cost["total_neighbourhood_evaluations"] == 175 * 2 * 4
    cont = tg.SearchSpace(c0=tg.LogUniform(1e-3, 1), k_max=tg.IntUniform(1, 4))
    assert cont.size is None
    draws = cont.sample(50, random_state=0)
    assert all(1e-3 <= d["c0"] <= 1 and 1 <= d["k_max"] <= 4 for d in draws)
    with pytest.raises(ValueError):
        cont.grid() if False else cont.candidates("grid")
    with pytest.raises(ValueError):
        tg.SearchSpace(k_max=[1])
    with pytest.raises(ValueError):
        tg.SearchSpace(c0=[1], foo=[1])


def test_rmse_metric_binary_definition():
    y = np.array([0, 1, 1])
    p = np.array([[0.8, 0.2], [0.3, 0.7], [0.5, 0.5]])
    assert metrics.rmse(y, p) == pytest.approx(np.sqrt(np.mean((y - p[:, 1]) ** 2)))
    assert metrics.log_likelihood(y, p) == pytest.approx(np.log([0.8, 0.7, 0.5]).sum())


@pytest.mark.parametrize("scoring", ["log_likelihood", "rmse", "brier", "auc", "nll"])
def test_scoring_choices(sim, scoring):
    s = tg.MRFSearchCV(space=tg.SearchSpace(c0=[0.05, 0.3, 2.0], k_max=[3]), cv=tg.TemporalSplit(4, gap=10),
                        scoring=scoring).fit(sim.X, sim.y)
    res = s.cv_results_
    col = res["score_mean"]
    best = col.idxmax() if s.greater_is_better_ else col.idxmin()
    assert res.loc[s.best_index_, "score_mean"] == pytest.approx(res.loc[best, "score_mean"])
    assert s.scoring_ == scoring


def test_random_search_and_types(sim):
    space = tg.SearchSpace(c0=tg.LogUniform(0.01, 2), k_max=tg.IntUniform(1, 4), alpha=[0.5, 1.0])
    s = tg.MRFSearchCV(space=space, search="random", n_iter=12, random_state=0, cv="kfold").fit(sim.X, sim.y)
    assert s.n_candidates_ == 12 and len(s.cv_results_) == 12
    assert isinstance(s.best_params_["k_max"], int)
    assert {"group", "fold", "k", "val_rmse"} <= set(s.path_results_.columns)


def test_elbow_point():
    k = np.arange(1, 9)
    y = np.minimum(k, 3) + 0.01 * k  # saturates at k=3
    assert tg.elbow_point(k, y)["x"] == 3
    assert tg.elbow_point(k, -y, greater_is_better=False)["x"] == 3


def test_rules_and_tuning_figure(sim):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    space = tg.SearchSpace(c0=tg.logspace(0.005, 3, 12), k_max=[2, 3, 5])
    for rule in ["best", "one_se", "elbow"]:
        r = tg.tune_hyperparameters(sim.X, sim.y, space, cv=tg.TemporalSplit(4, gap=10), scoring="rmse",
                                     rule=rule, plot=(rule == "elbow"))
        assert set(r.best_estimator.neighbors_names_) == {"x2", "x4", "x7"}
    assert r.figure is not None and len(r.figure.axes) >= 4
    assert r.elbow["k"] == 3
    assert r.cost["total_neighbourhood_evaluations"] > 0

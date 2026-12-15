import numpy as np
import pytest

import tangara as tg


@pytest.fixture(scope="module")
def sim():
    return tg.simulate_binary_mrf(1200, 8, neighbors=(0, 5), persistence=0.4, random_state=11)


def test_temporal_split_adapts():
    sp = tg.TemporalSplit(n_splits=10, gap=30)
    folds = list(sp.split(np.zeros((200, 1))))
    assert 2 <= len(folds) < 10 and sp.n_splits_ == len(folds)
    for tr, va in folds:
        assert tr.max() + 30 < va.min()
    with pytest.raises(ValueError):
        list(tg.TemporalSplit(n_splits=10, gap=30, adapt=False).split(np.zeros((200, 1))))
    assert list(tg.TemporalSplit(n_splits=3, gap=30).split(np.zeros((40, 1)))) == []


def test_temporal_train_test_split():
    X = np.arange(20)
    a, b = tg.temporal_train_test_split(X, train_size=0.5, gap=2)
    assert a.tolist() == list(range(10)) and b.tolist() == list(range(12, 20))


def test_search_cv_nested(sim):
    search = tg.MRFSearchCV(
        c0_grid=[0.0, 0.1, 0.3, 1.0], k_max_grid=[1, 3], cv=tg.TemporalSplit(5, gap=20)
    ).fit(sim.X, sim.y)
    res = search.cv_results_
    expected = {"val_log_likelihood_mean", "val_rmse_mean", "score_mean", "mean_k", "modal_neighbors", "rank"}
    assert len(res) == 8 and set(res.columns) >= expected
    assert len(search.fold_results_) == 8 * search.n_splits_
    assert set(search.best_estimator_.neighbors_names_) == set(sim.neighbors)
    assert search.score(sim.X, sim.y) == pytest.approx(search.best_estimator_.score(sim.X, sim.y))


def test_search_cv_one_se_is_not_more_complex(sim):
    common = dict(c0_grid=[0.0, 0.05, 0.1, 0.3, 1.0], k_max_grid=[4], cv=tg.TemporalSplit(5, gap=20), refit=False)
    best = tg.MRFSearchCV(rule="best", **common).fit(sim.X, sim.y)
    one = tg.MRFSearchCV(rule="one_se", **common).fit(sim.X, sim.y)
    kb = best.cv_results_.loc[best.best_index_, "mean_k"]
    ko = one.cv_results_.loc[one.best_index_, "mean_k"]
    assert ko <= kb


def test_cross_validate_neighborhood(sim):
    res = tg.cross_validate_neighborhood(sim.X, sim.y, sim.neighbors, tg.TemporalSplit(4, gap=10), c0=0.3)
    wrong = tg.cross_validate_neighborhood(sim.X, sim.y, ["x1", "x2"], tg.TemporalSplit(4, gap=10))
    assert len(res) == 4
    assert res["ll_val"].mean() > wrong["ll_val"].mean()
    assert np.all(res["score"] < res["ll_val"])

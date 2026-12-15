import numpy as np
import pytest

import tangara as tg
from tangara.splitters import split_table

X = np.zeros((100, 1))


def folds(cv, y=None):
    return list(cv.split(X, y))


def test_holdout_80_20_temporal_and_shuffled():
    (tr, va), = folds(tg.HoldoutSplit(0.2))
    assert len(tr) == 80 and va.tolist() == list(range(80, 100))
    (tr, va), = folds(tg.HoldoutSplit(0.2, gap=5))
    assert tr.max() == 74 and va.min() == 80
    (tr, va), = folds(tg.HoldoutSplit(0.2, shuffle=True, random_state=0))
    assert len(va) == 20 and len(set(tr) & set(va)) == 0 and va.tolist() != list(range(80, 100))


def test_kfold_partition_and_shuffle():
    fs = folds(tg.KFoldSplit(5, shuffle=True, random_state=0))
    vals = np.concatenate([va for _, va in fs])
    assert len(fs) == 5 and sorted(vals.tolist()) == list(range(100))
    for tr, va in fs:
        assert len(set(tr) & set(va)) == 0 and len(tr) + len(va) == 100
    contiguous = folds(tg.KFoldSplit(4, shuffle=False))
    assert contiguous[0][1].tolist() == list(range(25))


def test_random_number_of_folds():
    ks = set()
    for seed in range(30):
        cv = tg.KFoldSplit("random", n_splits_range=(3, 8), random_state=seed)
        fs = folds(cv)
        assert 3 <= cv.n_splits_ <= 8 and len(fs) == cv.n_splits_ == cv.get_n_splits(X)
        ks.add(cv.n_splits_)
    assert len(ks) > 2
    a = folds(tg.make_cv("random_kfold", random_state=4))
    b = folds(tg.make_cv("random_kfold", random_state=4))
    assert len(a) == len(b) and all((x[1] == y[1]).all() for x, y in zip(a, b))


def test_blocked_and_hv_block():
    fs = folds(tg.BlockedKFold(5))
    assert fs[2][1].tolist() == list(range(40, 60))
    fs = folds(tg.BlockedKFold(5, h=10))
    tr, va = fs[2]
    assert set(range(30, 70)).isdisjoint(tr) and len(tr) == 60
    assert len(folds(tg.make_cv("hv_block", n_splits=4, h=3))) == 4


def test_monte_carlo_and_repeated():
    fs = folds(tg.MonteCarloSplit(7, 0.2, random_state=0))
    assert len(fs) == 7 and all(len(va) == 20 for _, va in fs)
    fs = folds(tg.MonteCarloSplit(5, 0.1, temporal=True, gap=2, random_state=1))
    for tr, va in fs:
        assert tr.max() + 2 < va.min() and len(va) == 10
    assert len(folds(tg.RepeatedKFold(4, 3, random_state=0))) == 12


def test_stratified():
    y = np.r_[np.zeros(80), np.ones(20)].astype(int)
    for _, va in folds(tg.StratifiedKFoldSplit(5, random_state=0), y):
        assert y[va].mean() == pytest.approx(0.2)
    with pytest.raises(ValueError):
        folds(tg.StratifiedKFoldSplit(5))


def test_make_cv_and_table():
    assert isinstance(tg.make_cv(None), tg.TemporalSplit)
    assert isinstance(tg.make_cv(4), tg.TemporalSplit)
    for name in ["temporal", "holdout", "kfold", "random_kfold", "blocked", "hv_block", "monte_carlo",
                 "repeated_kfold"]:
        assert len(folds(tg.make_cv(name))) >= 1
    with pytest.raises(ValueError):
        tg.make_cv("nope")
    tab = split_table(tg.HoldoutSplit(0.2), 10)
    assert tab.tolist() == [[1] * 8 + [2] * 2]


def test_all_splitters_work_in_search():
    d = tg.simulate_binary_mrf(600, 6, neighbors=(1, 4), random_state=0)
    y = d.y
    for cv in [tg.HoldoutSplit(0.2), tg.KFoldSplit("random", random_state=0), tg.BlockedKFold(4, h=5),
               tg.MonteCarloSplit(4, temporal=True, random_state=0), tg.StratifiedKFoldSplit(4, random_state=0)]:
        s = tg.MRFSearchCV(c0_grid=[0.1, 0.5], cv=cv).fit(d.X, y)
        assert set(s.best_estimator_.neighbors_names_) == {"x1", "x4"}

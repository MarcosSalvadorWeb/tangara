"""Tests for v0.5: speed-ups (caching, parallel runs), palettes, communities, interaction tests, reports."""

import warnings

import numpy as np
import pandas as pd
import pytest

import tangara as tg

warnings.filterwarnings("ignore")


@pytest.fixture(scope="module")
def social():
    d = tg.load_example("social", n_samples=1200, random_state=0) if "n_samples" in \
        tg.load_example.__code__.co_varnames else tg.load_example("social")
    return d


@pytest.fixture(scope="module")
def res(social):
    return tg.fit_graph(social.X)


def test_rename_shim():
    import importlib

    with pytest.warns(FutureWarning):
        m = importlib.reload(importlib.import_module("mrfselect"))
    assert m is tg or m.__name__ == "tangara"
    assert tg.__version__.startswith("0.")


def test_cache_gives_same_graph_for_any_order(social):
    import tangara.graph as G
    import tangara.selection as S

    S._PATH_CACHE.clear()
    G._LL_CACHE.clear()
    a = tg.fit_graph(social.X, c=0.5).adjacency
    tg.fit_graph(social.X, c=2.0)
    b = tg.fit_graph(social.X, c=0.5).adjacency  # served from the caches
    S._PATH_CACHE.clear()
    G._LL_CACHE.clear()
    c = tg.fit_graph(social.X, c=0.5).adjacency
    assert a.equals(b) and a.equals(c)


def test_results_do_not_depend_on_n_jobs(res):
    b1 = res.bootstrap(n_boot=6, random_state=3, n_jobs=1, progress=False)
    b2 = res.bootstrap(n_boot=6, random_state=3, n_jobs=2, progress=False)
    assert np.allclose(b1.edge_frequency, b2.edge_frequency)
    e1 = res.test_edges(n_perm=99, random_state=4, n_jobs=1)
    e2 = res.test_edges(n_perm=99, random_state=4, n_jobs=2)
    assert e1.table["p_value"].equals(e2.table["p_value"])


def test_vectorised_permutations_keep_strata():
    from tangara.inference import _permute_within_batch, _strata_order

    rng = np.random.default_rng(0)
    s = rng.integers(0, 4, 200)
    u = np.arange(200)
    for block in (1, 5):
        P = _permute_within_batch(u, s, _strata_order(s), rng, 7, block)
        for r in range(7):
            for k in range(4):
                assert sorted(P[r][s == k]) == sorted(u[s == k])


def test_permutation_pvalue_is_uniform_ish_under_h0():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.integers(0, 2, (600, 3)), columns=list("abc"))
    A = pd.DataFrame(np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]]), index=list("abc"), columns=list("abc"))
    p = tg.inference.edge_permutation_test(X, A, n_perm=199, method="conditional", random_state=2)["p_value"]
    assert 0.05 < float(p.iloc[0]) <= 1


def test_config_context():
    with tg.config_context(n_jobs=2, progress=False):
        assert tg.get_config()["n_jobs"] == 2
    assert tg.get_config()["n_jobs"] == 1


def test_palettes():
    pals = tg.bird_palettes()
    assert len(tg.bird_palette()) == 8
    assert len(tg.bird_palette("saira_sete_cores", 9)) == 9
    assert len(set(pals)) == sum(len(tg.bird_palettes(k)) for k in ("categorical", "species", "sequential",
                                                                   "diverging", "institutional"))  # no name collisions
    with pytest.raises(ValueError):
        tg.bird_palette("aves", 9)
    old = list(tg.palettes.ACTIVE)
    tg.use_birds("tucano_toco", matplotlib_cycle=False)
    from tangara.plotting import PALETTE

    assert PALETTE[0] == tg.bird_palette("tucano_toco")[0]
    tg.use_birds("aves", matplotlib_cycle=False)
    assert list(tg.palettes.ACTIVE) == old


def test_communities_on_mrf(res, social):
    com = res.communities(random_state=0)
    assert com.n_communities >= 2
    assert -0.5 <= com.modularity <= 1
    t = com.table()
    assert t["size"].sum() == len(res.adjacency)
    ro = com.roles()
    assert set(ro["role"]) <= {"provincial hub", "connector hub", "kinless hub", "ultra-peripheral", "peripheral",
                               "connector", "kinless", "isolated"}
    st = com.stability(n_boot=5, random_state=1, progress=False)
    assert 0 <= st["mean_ari"] <= 1 and st["coassignment"].shape == (12, 12)
    tt = com.test(n_perm=9, random_state=2)
    assert 0 < tt["p_value"] <= 1
    c = com.compare({n: n[0] < "G" for n in res.adjacency.index})
    assert -1 <= c["ari"] <= 1
    assert "Communities" in str(com)


def test_find_communities_on_matrix():
    A = np.zeros((8, 8))
    for blk in (range(4), range(4, 8)):
        for i in blk:
            for j in blk:
                if i != j:
                    A[i, j] = 1
    A[3, 4] = A[4, 3] = 1
    com = tg.find_communities(A, method="greedy")
    assert com.n_communities == 2
    assert len(set(com.labels[:4])) == 1


def _two_period(J2, h2, n=1500, seed=0):
    p = 4
    A = np.zeros((p, p), int)
    for i, j in [(0, 1), (1, 2), (2, 3)]:
        A[i, j] = A[j, i] = 1
    J = 1.0 * A
    a = tg.simulate_glauber(A, n_samples=n, coupling=J, update_fraction=0.6, random_state=seed).X
    b = tg.simulate_glauber(A, n_samples=n, coupling=J2(J), field=h2, update_fraction=0.6, random_state=seed + 1).X
    X = pd.concat([a, b], ignore_index=True)
    return X, pd.DataFrame(A, index=X.columns, columns=X.columns)


def test_interaction_estimate_and_test():
    X, A = _two_period(lambda J: J, None)
    it = tg.test_interaction(X, "x0", "x1", adjacency=A, n_perm=99, n_boot=30, random_state=0)
    assert it.p_value < 0.05
    assert 1.0 < it.lam[0] < 3.0  # Ising/Potts with J = 1: log odds ratio 2J = 2
    none = tg.test_interaction(X, "x0", "x3", adjacency=A, n_perm=99, n_boot=20, random_state=0)
    assert abs(none.lam[0]) < 0.6


def test_dependence_change_ignores_marginal_shift_and_finds_coupling_change():
    h = np.zeros((4, 2))
    h[0, 1] = 1.0  # x0 more often in state 1 after the split
    X, A = _two_period(lambda J: J, h)
    d0 = tg.test_dependence_change(X, split=0.5, adjacency=A, n_boot=60, random_state=0)
    assert d0.marginal_shift["max_tv"] > 0.1
    assert d0.table["q_bh"].min() > 0.01

    def weaker(J):
        J = J.copy()
        J[1, 2] = J[2, 1] = 0.1
        return J

    X1, A1 = _two_period(weaker, None, seed=5)
    d1 = tg.test_dependence_change(X1, split=0.5, adjacency=A1, n_boot=60, random_state=0)
    t = d1.table.set_index(["u", "v"])
    assert t.loc[("x1", "x2"), "p_value"] < 0.01
    assert "Dependence change" in str(d1)


def test_details_switch(res):
    t = res.test_edges(n_perm=99, random_state=0)
    short, long = t.report(show=False), t.report(show=False, details=True)
    assert "CMI v|u" not in short and "CMI v|u" in long
    ta = tg.analyze_temporal(res.X.iloc[:600])
    assert "Markov ord." not in str(ta) and "Markov ord." in ta.report(show=False, details=True)


def test_fractional_split(res):
    out = res.test_change(0.5, n_windows=8, n_perm=49, random_state=0)
    assert set(out.group_sizes) == {"before", "after"}


def test_unequal_periods_do_not_bias_lambda():
    """Mantel-Haenszel lambda: two periods of the same law with very different lengths are not 'changed'."""
    p = 4
    A = np.zeros((p, p), int)
    for i, j in [(0, 1), (1, 2), (2, 3), (0, 3)]:
        A[i, j] = A[j, i] = 1
    rej = 0
    for r in range(6):
        X = tg.simulate_glauber(A, 3000, coupling=0.8, update_fraction=1.0, random_state=100 + r).X
        Ad = pd.DataFrame(A, index=X.columns, columns=X.columns)
        d = tg.test_dependence_change(X, split=300, adjacency=Ad, n_boot=80, block_size=1, random_state=r)
        rej += int(d.omnibus["p_value"] < 0.05)
    assert rej <= 2


def test_edge_pvalue_does_not_depend_on_other_pairs(res):
    a = tg.inference.edge_permutation_test(res.X, res.adjacency, n_perm=49, pairs="edges", random_state=1)
    b = tg.inference.edge_permutation_test(res.X, res.adjacency, n_perm=49, pairs="all", random_state=1)
    m = a.merge(b, on=["u", "v"])
    assert np.allclose(m["p_value_x"], m["p_value_y"])


def test_empty_graph_dependence_change_and_species_palette(social):
    X = social.X.iloc[:, :3]
    A = pd.DataFrame(0, index=X.columns, columns=X.columns)
    d = tg.test_dependence_change(X, split=0.5, adjacency=A, n_boot=10)
    assert "no edges" in str(d)
    tg.use_birds("guara", matplotlib_cycle=False)
    try:
        import matplotlib

        matplotlib.use("Agg")
        r = tg.fit_graph(social.X)
        r.bootstrap(n_boot=3, random_state=0).plot()
    finally:
        tg.use_birds("aves", matplotlib_cycle=False)


def test_shim_submodules_are_the_same_objects():
    import importlib
    import warnings as w

    with w.catch_warnings():
        w.simplefilter("ignore")
        importlib.import_module("mrfselect")
        sim = importlib.import_module("mrfselect.simulation")
    import tangara.simulation as ts

    assert sim is ts


def test_strong_edges_in_short_periods_are_flagged_or_calibrated():
    p = 8
    A = np.zeros((p, p), int)
    for i, j in [(0, 1), (0, 2), (0, 3), (4, 5), (4, 6), (4, 7), (0, 4)]:
        A[i, j] = A[j, i] = 1
    rates = []
    for r in range(5):
        X = tg.simulate_glauber(A, 3000, coupling=1.5, update_fraction=1.0, random_state=700 + r).X
        Ad = pd.DataFrame(A, index=X.columns, columns=X.columns)
        d = tg.test_dependence_change(X, split=300, adjacency=Ad, n_boot=60, block_size=1, random_state=r)
        t = d.table[d.table["estimable"]]
        if len(t):
            rates.append(float((t["p_value"] < 0.05).mean()))
    assert not rates or np.mean(rates) < 0.3

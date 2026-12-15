"""Tests for the v0.4 additions: graph-change tests, graphs between units, reports, renamed API."""

import numpy as np
import pandas as pd
import pytest

import tangara as tg
from tangara.change import _scan_profile, cerqueira_w


def _random_sample(m, p, probs, rng):
    U = rng.random((m, p, p)) < probs
    U = np.triu(U, 1)
    return (U | U.transpose(0, 2, 1)).astype(int)


# ------------------------------------------------------------------ change tests
def test_cerqueira_w_definition():
    rng = np.random.default_rng(0)
    a, b = _random_sample(5, 4, 0.5, rng), _random_sample(7, 4, 0.5, rng)
    iu = np.triu_indices(4, 1)
    expected = np.abs(a.mean(0)[iu] - b.mean(0)[iu]).sum()
    assert cerqueira_w(a, b) == pytest.approx(expected)


def test_change_test_calibrated_under_null():
    """Under H0 the permutation p-value is (super-)uniform: rejection rate close to 5%."""
    rng = np.random.default_rng(1)
    probs = rng.uniform(0.1, 0.9, (6, 6))
    rej = []
    for r in range(200):
        a, b = _random_sample(10, 6, probs, rng), _random_sample(10, 6, probs, rng)
        rej.append(tg.test_graph_change(a, b, n_perm=199, random_state=r).p_value_w < 0.05)
    assert 0.01 <= np.mean(rej) <= 0.10


def test_change_test_power_and_edge_localisation():
    rng = np.random.default_rng(2)
    pa = np.full((6, 6), 0.3)
    pb = pa.copy()
    pb[0, 1] = pb[1, 0] = 0.95
    res = tg.test_graph_change(_random_sample(20, 6, pa, rng), _random_sample(20, 6, pb, rng), n_perm=499,
                                random_state=0, labels=["a", "b"])
    # a single changed edge: the max-type statistic detects it (W dilutes it over the 15 pairs)
    assert res.p_value_max < 0.05
    top = res.edge_changes.iloc[0]
    assert {top["u"], top["v"]} == {"0", "1"}
    assert "Graph change test" in str(res)


def test_k_sample_reduces_to_two_sample():
    rng = np.random.default_rng(3)
    a, b = _random_sample(6, 5, 0.4, rng), _random_sample(8, 5, 0.6, rng)
    two = tg.test_graph_change(a, b, n_perm=199, random_state=0)
    assert two.statistic_w == pytest.approx(cerqueira_w(a, b))
    three = tg.test_graph_change(a, b, _random_sample(5, 5, 0.5, rng), n_perm=99, random_state=0)
    assert 0 < three.p_value_w <= 1


def test_scan_profile_peaks_at_change():
    rng = np.random.default_rng(4)
    a, b = _random_sample(12, 6, 0.1, rng), _random_sample(12, 6, 0.9, rng)
    iu = np.triu_indices(6, 1)
    F = np.concatenate([a, b])[:, iu[0], iu[1]].astype(float)
    T = _scan_profile(F, 3)
    assert int(np.nanargmax(T)) == 12


def test_graph_samples_and_scan_on_simulated_regimes():
    p = 5
    A1, A2 = np.zeros((p, p), int), np.zeros((p, p), int)
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 4)]:
        A1[i, j] = A1[j, i] = 1
    for i, j in [(0, 1), (0, 4), (2, 4), (1, 3)]:
        A2[i, j] = A2[j, i] = 1
    X1 = tg.simulate_glauber(A1, 3000, coupling=1.0, update_fraction=1.0, random_state=1).X
    X2 = tg.simulate_glauber(A2, 3000, coupling=1.0, update_fraction=1.0, random_state=2).X
    X = pd.concat([X1, X2], ignore_index=True)
    r = tg.fit_graph(X, c=0.5)
    scan = r.scan_change(window=500, n_perm=199, random_state=0)
    assert scan.p_value < 0.05 and abs(scan.change_index - 6) <= 1
    test = r.test_change(3000, window=500, n_perm=199, random_state=0)
    assert test.p_value_w < 0.05 and test.group_sizes == {"before": 6, "after": 6}


# ------------------------------------------------------------------ units
@pytest.fixture(scope="module")
def clusters():
    rng = np.random.default_rng(5)
    centers = rng.normal(0, 4, (4, 3))
    lab = np.repeat(np.arange(4), 60)
    Z = centers[lab] + rng.normal(0, 1, (240, 3))
    return pd.DataFrame(Z, columns=["a", "b", "c"]), lab


def test_unit_graph_recovers_groups(clusters):
    df, lab = clusters
    ug = tg.fit_unit_graph(df, k="auto", metric=["euclidean", "manhattan"])
    h = ug.compare_groups(lab, "cluster", n_perm=199, random_state=0)
    assert h["share_same"] > 0.9 and h["p_value"] < 0.01 and h["assortativity"] > 0.8
    assert 1 <= ug.k <= 60 and ug.metric in ("euclidean", "manhattan")
    assert "Graph between units" in str(ug)
    nb = ug.neighbours_of(0)
    assert len(nb) == ug.k


def test_mutual_rule_is_subset_of_union(clusters):
    df, _ = clusters
    m = tg.fit_unit_graph(df, k=5, rule="mutual")
    u = tg.fit_unit_graph(df, k=5, rule="union")
    assert (m.adjacency.multiply(u.adjacency)).nnz == m.adjacency.nnz
    deg = np.asarray(u.adjacency.sum(1)).ravel()
    assert deg.min() >= 5


def test_mantel_and_moran():
    rng = np.random.default_rng(6)
    x = rng.normal(size=150)
    D1 = np.abs(x[:, None] - x[None, :])
    D2 = D1 + rng.normal(0, 0.1, D1.shape)
    D2 = (D2 + D2.T) / 2
    assert tg.mantel_test(D1, D2, n_perm=199, random_state=0)["p_value"] < 0.01
    D3 = rng.random((150, 150))
    D3 = (D3 + D3.T) / 2
    assert tg.mantel_test(D1, D3, n_perm=199, random_state=0)["p_value"] > 0.01
    coords = np.column_stack([np.linspace(0, 1, 150), np.zeros(150)])
    W = tg.spatial_knn_graph(coords, k=4, haversine=False)
    smooth = np.sin(np.linspace(0, 6, 150))
    assert tg.morans_i(smooth, W, n_perm=199, random_state=0)["I"] > 0.8


def test_taxonomic_distance():
    taxa = pd.DataFrame({"order": ["A", "A", "A", "B"], "family": ["f1", "f1", "f2", "f3"],
                         "genus": ["g1", "g2", "g3", "g4"]})
    D = tg.taxonomic_distance(taxa)
    assert D[0, 1] == 1 and D[0, 2] == 2 and D[0, 3] == 3 and D[0, 0] == 0


# ------------------------------------------------------------------ API, names, reports
def test_new_names_are_aliases():
    assert tg.NeighborhoodSelector is tg.MRFNeighborhoodSelector
    assert tg.GlobalGraphEstimator is tg.GlobalMRFGraphEstimator
    assert tg.NodewiseGraphEstimator is tg.MRFGraphEstimator
    assert tg.GreedyInfluenceSelector is tg.KLGreedySelector
    assert tg.ConditionalProbabilityModel is tg.EmpiricalConditionalModel
    assert tg.GradientConditionalModel is tg.SGDConditionalModel
    assert tg.bootstrap_graph is tg.graph_bootstrap


def test_method_alias_and_reports():
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    d = tg.load_example("stocks")
    X = d.X.iloc[:1500]
    a = tg.fit_graph(X, method="neighborhood", c=0.5)
    b = tg.fit_graph(X, method="nodewise", c=0.5)
    assert a.method == b.method == "nodewise"
    assert (a.adjacency.to_numpy() == b.adjacency.to_numpy()).all()
    text = b.report(show=False)
    assert text.startswith("=" * 78) and "Edge list" in text
    t, fig = b.report(plot=True, show=False)
    assert fig is not None
    tests = b.test_edges(n_perm=199, random_state=0)
    assert "Edge permutation tests" in str(tests) and len(tests.table) == len(b.edges)
    boot = b.bootstrap(n_boot=10, random_state=0)
    assert "Graph bootstrap" in str(boot)
    ta = tg.analyze_temporal(X)
    assert "Temporal analysis" in str(ta)
    ta.plot()
    ta.plot(variable=X.columns[0])


def test_report_table_alignment():
    df = pd.DataFrame({"name": ["a", "bbb"], "value": [1.5, 22.25]})
    lines = tg.Report("t").table(df).lines[-1].split("\n")[-2:]
    assert lines[0].rstrip().endswith("1.500") and lines[1].rstrip().endswith("22.250")
    assert len(lines[0].rstrip()) == len(lines[1].rstrip())


# ------------------------------------------------------------------ regressions found by the review council
def test_graph_invariant_to_state_relabelling():
    X = tg.load_example("social").X.iloc[:1500]
    a = tg.fit_graph(X, c=1.0).adjacency.to_numpy()
    for Y in (X + 1, 3 * X, X.replace({0: 5, 1: 9})):
        assert (tg.fit_graph(Y, c=1.0).adjacency.to_numpy() == a).all()


def test_fit_graph_input_validation():
    X = tg.load_example("social").X.iloc[:300]
    with pytest.raises(ValueError, match="continuous"):
        tg.fit_graph(X.assign(z=np.linspace(0, 1, 300)))
    with pytest.raises(ValueError, match="missing"):
        tg.fit_graph(X.assign(Ana=X["Ana"].where(X.index != 5)))
    with pytest.raises(ValueError, match="at least 2"):
        tg.fit_graph(X[["Ana"]])
    txt = tg.fit_graph(pd.DataFrame({"a": np.where(X["Ana"] == 1, "yes", "no"), "b": X["Bruno"]}), c=0.5)
    assert txt.adjacency.shape == (2, 2)
    with pytest.raises(ValueError):
        tg.fit_graph(X, tune=True, scoring="nonsense")


def test_edge_tests_align_adjacency_order():
    X = tg.load_example("stocks").X.iloc[:1500]
    r = tg.fit_graph(X, c=0.5)
    A = r.adjacency
    rev = A.loc[A.index[::-1], A.columns[::-1]]
    t1 = tg.edge_permutation_test(X, A, n_perm=99, random_state=0).set_index(["u", "v"])
    t2 = tg.edge_permutation_test(X, rev, n_perm=99, random_state=0)
    assert set(map(frozenset, zip(t1.reset_index()["u"], t1.reset_index()["v"]))) == \
        set(map(frozenset, zip(t2["u"], t2["v"])))
    assert sorted(np.round(t1[["stat_vu", "stat_uv"]].to_numpy().ravel(), 10)) == \
        sorted(np.round(t2[["stat_vu", "stat_uv"]].to_numpy().ravel(), 10))


def test_discretize_missing_and_prepare():
    d = pd.DataFrame({"a": [1, 2, 3, 4, 5, 6, np.nan, 8, 9]})
    with pytest.raises(ValueError):
        tg.discretize(d, 3)
    assert tg.discretize(d, 3, missing="state")["a"].iloc[6] == 3
    raw = pd.DataFrame({"x": np.arange(30.0), "h": ["f", "o", "w"] * 10})
    raw.loc[0, "x"] = np.nan
    X, coding = tg.prepare(raw, n_states=3)
    assert len(X) == 29 and set(X["h"]) == {0, 1, 2} and coding.attrs["rows_dropped"] == 1


def test_units_degenerate_inputs():
    df = pd.DataFrame(np.random.default_rng(0).normal(size=(10, 2)), columns=["a", "b"])
    with pytest.raises(ValueError, match="k = 20"):
        tg.fit_unit_graph(df, k=20)
    m = tg.morans_i(np.ones(10), np.eye(10, k=1) + np.eye(10, k=-1))
    assert np.isnan(m["I"]) and np.isnan(m["p_value"])
    with pytest.raises(ValueError, match="square"):
        tg.mantel_test(np.zeros((3, 3)), np.zeros((4, 4)))


def test_test_change_with_integer_labels():
    X = tg.load_example("social").X
    years = np.repeat(np.arange(2000, 2006), len(X) // 6 + 1)[: len(X)]
    r = tg.fit_graph(X, c=1.0)
    t = r.test_change(2003, window=250, labels=years, n_perm=99, random_state=0)
    assert sum(t.group_sizes.values()) >= 8


def test_empty_graph_outputs():
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.integers(0, 2, (400, 3)), columns=list("abc"))
    r = tg.fit_graph(X, c=4.0)
    assert len(r.edges) == 0 and {"cmi", "association"} <= set(r.edges.columns)
    t = r.test_edges(n_perm=49)
    assert "Edge permutation tests" in str(t)
    t.plot()
    assert "no edges" in str(r)


def test_r4_regressions():
    with pytest.raises(ValueError, match="NaN"):
        tg.mantel_test(np.array([[0, np.nan], [np.nan, 0]]), np.zeros((2, 2)))
    with pytest.raises(ValueError, match="NaN"):
        tg.morans_i(np.array([1.0, np.nan, 2.0]), np.ones((3, 3)) - np.eye(3))
    with pytest.raises(ValueError, match="missing"):
        tg.homophily_test(np.ones((3, 3)) - np.eye(3), ["a", None, "b"])
    X = tg.load_example("social").X.iloc[:2000]
    s0 = tg.graph_samples(X, window=500, c=1.0)
    s1 = tg.graph_samples(2 * X + 1, window=500, c=1.0)
    assert (s0.adjacencies == s1.adjacencies).all()
    with pytest.raises(ValueError, match="gap"):
        tg.graph_samples(X, window=500, gap=-1, c=1.0)
    sc = tg.scan_graph_change(sample=tg.graph_samples(X, window=250, c=1.0), n_perm=49, random_state=0)
    assert np.isnan(sc.test.p_value_w) and "p_edge" not in sc.test.edge_changes


def test_subsample_bootstrap_not_pessimistic():
    d = tg.load_example("social")
    r = tg.fit_graph(d.X, c=0.5)
    s = r.bootstrap(n_boot=20, random_state=0).summary()
    assert s["mean_jaccard"] > 0.9 and s["extra_edges_mean"] < 1.5

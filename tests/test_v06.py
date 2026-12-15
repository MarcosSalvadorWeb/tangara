"""Tests of the v0.6 features: palettes, seeds, labels, data checks, export, adjust_for, structure, mixing,
diagnostic figures and the new examples."""

import warnings

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import tangara as tg  # noqa: E402

warnings.filterwarnings("ignore")


@pytest.fixture(scope="module")
def social():
    return tg.fit_graph(tg.load_example("social", n_samples=1500).X)


def test_user_palettes_exact():
    assert tg.bird_palette("aves") == ["#306FD6", "#EF7A1B", "#00A58D", "#DEA001", "#E8759E", "#2C993C", "#7A52D9",
                                       "#E3384A"]
    assert tg.bird_palette("tucano_toco") == ["#141414", "#C3410D", "#EF7A1B", "#FBBF23", "#FFF7D6"]
    assert tg.palettes.INSTITUCIONAL["deep_teal"] == "#004B46"
    assert len(tg.bird_palette("arara")) == 7


def test_set_seed_reproducible(social):
    tg.set_seed(11)
    a = social.test_edges(n_perm=49).table["p_value"].to_numpy()
    tg.set_seed(11)
    b = social.test_edges(n_perm=49).table["p_value"].to_numpy()
    tg.set_seed(None)
    assert np.allclose(a, b)
    assert tg.get_seed() is None


def test_state_labels_everywhere():
    rng = np.random.default_rng(0)
    n = 600
    a = rng.choice(["low", "mid", "high"], n)
    b = np.where(rng.random(n) < 0.7, a, rng.choice(["low", "mid", "high"], n))
    X = pd.DataFrame({"A": a, "B": b, "C": rng.choice(["x", "y"], n)})
    r = tg.fit_graph(X)
    assert r.state_labels["A"] == ["high", "low", "mid"]
    tab = r.conditional_table("A")
    assert "P(A=high)" in tab.columns
    it = r.test_interaction("A", "B", n_boot=30, n_perm=0)
    assert set(it.table["A"]) <= {"low", "mid"}
    assert it.ref_states == ("high", "high")
    assert "A (high/low/mid)" in str(r)


def test_report_export(tmp_path, social):
    md = social.to_markdown()
    assert md.startswith("## tangara | Graph estimate") and "| u | v |" in md
    assert "<table>" in social.to_html()
    assert "\\begin{tabular}" in social.to_latex()
    p = social.save_report(tmp_path / "r.md", figure=True)
    assert (tmp_path / "r.png").exists() and "![figure]" in open(p).read()
    with pytest.raises(ValueError):
        social.save_report(tmp_path / "r.docx")


def test_check_data_and_errors():
    raw = pd.DataFrame({"id": [f"u{i}" for i in range(100)], "x": np.linspace(0, 1, 100),
                        "y": np.r_[[None], ["a", "b"] * 49 + ["a"]], "k": 1})
    chk = tg.check_data(raw)
    assert chk.verdict == "needs preparation"
    kinds = dict(zip(chk.table["column"], chk.table["kind"]))
    assert kinds["id"] == "identifier/free text" and kinds["x"] == "continuous" and kinds["k"] == "constant"
    assert tg.check_data(pd.DataFrame({"a": [0, 1] * 50, "b": [1, 0] * 50})).verdict == "ok"
    assert tg.check_data(pd.DataFrame({"a": [0, 1]})).verdict == "unusable"
    with pytest.raises(ValueError, match="continuous"):
        tg.fit_graph(pd.DataFrame({"a": np.linspace(0, 1, 50), "b": [0, 1] * 25}))
    with pytest.raises(ValueError, match="missing"):
        tg.fit_graph(pd.DataFrame({"a": [0, 1, None] * 20, "b": [0, 1, 1] * 20}))
    assert "ONE TABLE" in tg.input_format(show=False)


def test_export_graph(tmp_path, social):
    com = social.communities()
    for ext in ("graphml", "gexf", "csv", "json", "gml"):
        out = social.export(tmp_path / f"g.{ext}", communities=com)
        assert (tmp_path / f"g.{ext}").exists(), out
    G = social.export()
    assert G.number_of_edges() == len(social.edges)
    assert "state_labels" in G.nodes["Ana"]
    import networkx as nx

    H = nx.read_graphml(tmp_path / "g.graphml")
    assert H.number_of_edges() == len(social.edges) and "community" in H.nodes["Ana"]


def _confounded(n=2000, seed=1):
    rng = np.random.default_rng(seed)
    z = rng.integers(0, 3, n)

    def node():
        return (rng.random(n) < np.array([0.15, 0.5, 0.85])[z]).astype(int)

    X = pd.DataFrame({"A": node(), "B": node(), "C": node(), "D": rng.integers(0, 2, n)})
    X["E"] = np.where(rng.random(n) < 0.8, X["D"], 1 - X["D"])
    return X, z


def test_adjust_for_removes_confounding():
    X, z = _confounded()
    r0 = tg.fit_graph(X)
    r1 = tg.fit_graph(X.assign(market=z), adjust_for="market")
    e0 = {tuple(sorted(e)) for e in r0.edges[["u", "v"]].values.tolist()}
    e1 = {tuple(sorted(e)) for e in r1.edges[["u", "v"]].values.tolist()}
    assert ("A", "B") in e0 and e1 == {("D", "E")}
    assert "market" not in r1.adjacency.index
    assert "adjusted for" in str(r1)
    # the follow-up tests condition on the covariates too
    assert r1.test_interaction("D", "E", n_boot=20, n_perm=0).conditioning[-1].startswith("[covariates")
    assert len(r1.bootstrap(n_boot=4).jaccard_reference) == 4
    with pytest.raises(ValueError):
        tg.fit_graph(X.assign(market=z), adjust_for="market", method="nodewise")


def test_adjust_for_calendar():
    X, _ = _confounded(500)
    X.index = pd.date_range("2024-01-01", periods=len(X), freq="D")
    r = tg.fit_graph(X, adjust_for=["weekday", "trend"])
    assert "weekday" in r.params["adjusted for"]
    with pytest.raises(ValueError, match="date index"):
        tg.fit_graph(X.reset_index(drop=True), adjust_for="weekday")


def test_structure(social):
    st = social.structure(n_null=30, n_boot=4, random_state=0)
    assert set(st.motifs["motif"]) == {"triangles", "open triads", "3-stars", "4-cycles", "4-cliques"}
    assert {"Fabio", "Gil"} <= set(st.articulation_points)
    assert ("Fabio", "Gil") in {tuple(sorted(x)) for x in zip(st.bridges["u"], st.bridges["v"])}
    assert "P(key)" in st.nodes
    assert tg.motif_counts(np.ones((4, 4)) - np.eye(4))["4-cliques"] == 1
    assert tg.motif_counts(np.ones((4, 4)) - np.eye(4))["triangles"] == 4


def test_check_mixing():
    m = tg.check_mixing(tg.load_example("stocks", n_samples=1500).X)
    assert m.verdict in ("short memory", "slow mixing")
    assert set(m.blocks) == {"bootstrap", "edge tests", "interaction tests"}
    rng = np.random.default_rng(0)
    iid = pd.DataFrame(rng.integers(0, 2, (800, 3)), columns=list("abc"))
    assert tg.check_mixing(iid).verdict == "independent"


def test_diagnostic_figures_have_four_panels(social):
    figs = [social.plot(), social.test_edges(n_perm=49).plot(),
            social.test_interaction("Ana", "Carla", n_boot=30, n_perm=49).plot(),
            social.communities().plot(), social.convergence_curve(n_rep=2, sizes=[500, 1000]).plot(),
            social.test_dependence_change(split=0.5, n_boot=30).plot()]
    for f in figs:
        assert len([a for a in f.axes if a.get_label() != "<colorbar>"]) >= 4


def test_football_and_markets():
    d = tg.load_example("football")
    assert d.X.shape == (360, 11) and set(d.X.columns) == set(tg.datasets.FOOTBALL_PLAYERS)
    assert {"minute", "passer", "receiver", "phase"} <= set(d.meta["passes"].columns)
    tab = tg.passes_to_table(d.meta["passes"], players=list(d.X.columns), slot=0.25, end=90)
    assert tab.shape == d.X.shape and (tab.to_numpy() == d.X.to_numpy()).all()
    d2 = tg.simulate_football(n_matches=2)
    assert len(d2.X) == 720 and len(d2.meta["match"]) == 720
    m = tg.load_example("markets", n_days=400, change="2020-09-01")
    assert isinstance(m.X.index, pd.DatetimeIndex)
    r = tg.fit_graph(m.X)
    assert r.state_labels["GOLD"] == ["down", "flat", "up"]
    dc = r.test_dependence_change(split="2020-09-01", n_boot=30)
    assert dc.group_sizes["before"] > 100


def test_format_data_and_from_long():
    raw = pd.DataFrame({"dia": ["03/01/2024", "01/01/2024", "02/01/2024"] * 40, "humor": [" Bom", "bom", "Ruim"] * 40,
                        "sono": ["7,5", "6", "8,25"] * 40, "treino": ["Sim", "não", "S"] * 40,
                        "id": [f"p{i}" for i in range(120)], "pais": "BR"})
    f = tg.format_data(raw, time="dia", show=False)
    assert list(f.X.columns) == ["humor", "sono", "treino"]
    assert f.X.index.is_monotonic_increasing and f.X["sono"].dtype == float
    assert set(f.X["humor"]) == {"bom", "ruim"} and f.X["treino"].dtype == "boolean"
    assert {"id", "pais"} == set(f.dropped)
    long = pd.DataFrame({"date": ["d1", "d1", "d2", "d2"], "asset": ["A", "B", "A", "B"],
                         "move": ["up", "down", "up", "up"]})
    assert tg.from_long(long, "date", "asset", "move").shape == (2, 2)


def test_data_warnings_and_messages():
    with pytest.warns(tg.TangaraDataWarning, match="spelling variants"):
        tg.fit_graph(pd.DataFrame({"a": ["Sim", "sim"] * 60, "b": [0, 1] * 60}))
    X = tg.load_example("social", n_samples=300).X
    X.index = pd.date_range("2024-01-01", periods=300)[::-1]
    with pytest.warns(tg.TangaraDataWarning, match="time order"):
        tg.fit_graph(X)
    with pytest.raises(ValueError, match="complete rows"):
        tg.fit_graph(pd.DataFrame({"a": [0, 1, None] * 20, "b": [0, 1, 1] * 20}))


def test_impute_missing_simple():
    X = tg.load_example("social", n_samples=1500).X.astype(float)
    rng = np.random.default_rng(0)
    m = rng.random(X.shape) < 0.03
    Xm = X.mask(m)
    imp = tg.impute_missing(Xm, random_state=0)
    assert imp.isna().sum().sum() == 0
    assert (imp.to_numpy()[m] == X.to_numpy()[m]).mean() > 0.6
    assert sum(imp.attrs["imputed"].values()) == int(m.sum())


def test_adjust_for_no_covariate_warning_and_empty_change_figure():
    """The hidden covariate column is never reported as a user column; an empty change test still plots."""
    import warnings

    import matplotlib

    matplotlib.use("Agg")
    rng = np.random.default_rng(3)
    idx = pd.date_range("2020-01-01", periods=600, freq="D")
    X = pd.DataFrame(rng.integers(0, 3, size=(600, 3)), columns=list("abc"), index=idx)
    res = tg.fit_graph(X, c=5.0, adjust_for=["weekday", "quarter"])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res.bootstrap(n_boot=3, random_state=0)
    assert not any("__covariates__" in str(x.message) for x in w)
    change = res.test_dependence_change(groups=idx.year.to_numpy(), n_boot=20, random_state=0)
    assert len(change.table) == len(res.edges)
    fig = change.plot()
    assert fig is not None

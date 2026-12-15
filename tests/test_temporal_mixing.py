import numpy as np
import pytest

import tangara as tg
from tangara import diagnostics as dg

statsmodels = pytest.importorskip("statsmodels")


def binary_chain(n, stay, seed=0):
    rng = np.random.default_rng(seed)
    z = np.zeros(n, int)
    flips = rng.random(n) > stay
    for t in range(1, n):
        z[t] = 1 - z[t - 1] if flips[t] else z[t - 1]
    return z


def test_acf_matches_statsmodels():
    from statsmodels.tsa.stattools import acf

    x = binary_chain(2000, 0.8).astype(float)
    np.testing.assert_allclose(dg.acf(x, 10), acf(x, nlags=10, fft=False), atol=1e-12)
    t = dg.acf_test(x, nlags=10)
    assert t["lb_pvalue"].iloc[-1] < 1e-10 and np.all(t["acf_high"] > 0)


def test_ljung_box_and_runs_detect_dependence_only_when_present():
    rng = np.random.default_rng(1)
    iid = rng.integers(0, 2, 2000)
    dep = binary_chain(2000, 0.8, seed=2)
    assert dg.ljung_box(iid)["lb_pvalue"] > 0.01
    assert dg.ljung_box(dep)["lb_pvalue"] < 1e-6
    assert dg.runs_test(iid)["pvalue"] > 0.01
    r = dg.runs_test(dep)
    assert r["pvalue"] < 1e-6 and r["z"] < 0  # too few runs = persistence


def test_markov_order_test():
    z = binary_chain(3000, 0.8, seed=3)
    t = dg.markov_order_test(z, max_order=3)
    assert t.loc[t.bic_selected, "order"].item() == 1
    assert t.loc[t.order == 1, "lr_pvalue"].item() < 1e-10
    assert t.loc[t.order == 2, "lr_pvalue"].item() > 0.01
    iid = np.random.default_rng(4).integers(0, 3, 3000)
    assert dg.markov_order_test(iid, 2).query("bic_selected").order.item() == 0


def test_politis_white_matches_arch():
    arch = pytest.importorskip("arch.bootstrap")
    rng = np.random.default_rng(5)
    for phi in (0.3, 0.7, 0.9):
        e = rng.normal(size=2000)
        x = np.zeros(2000)
        for t in range(1, 2000):
            x[t] = phi * x[t - 1] + e[t]
        ref = arch.optimal_block_length(x)
        ours = dg.optimal_block_length(x)
        assert ours["stationary"] == pytest.approx(ref["stationary"].iloc[0], rel=1e-8)
        assert ours["circular"] == pytest.approx(ref["circular"].iloc[0], rel=1e-8)


def test_psi_coefficients_two_state_chain():
    # symmetric two-state chain: psi(l) = (2 stay - 1)^l exactly
    z = binary_chain(20000, 0.85, seed=6)
    t = dg.psi_coefficients(z.reshape(-1, 1), max_lag=6, n_null=20, random_state=0)
    np.testing.assert_allclose(t["psi_hat"].to_numpy(), 0.7 ** np.arange(1, 7), atol=0.03)
    f = dg.fit_mixing_rate(dg.psi_coefficients(z.reshape(-1, 1), max_lag=20, n_null=20, random_state=0))
    assert f["condition"] == "geometric decay" and f["no_evidence_against"] and 0.6 < f["rho"] < 0.8
    m = dg.markov_mixing(z.reshape(-1, 1))
    assert m["irreducible"] and m["aperiodic"] and m["rho"] == pytest.approx(0.7, abs=0.02)
    assert dg.fit_mixing_rate(dg.psi_coefficients(np.random.default_rng(0).integers(0, 2, (3000, 1)),
                                                  max_lag=10, n_null=20, random_state=0))["last_significant_lag"] <= 1


def test_stationary_bootstrap_indices():
    i = dg.stationary_bootstrap_indices(1000, 10, random_state=0)
    assert len(i) == 1000 and i.min() >= 0 and i.max() < 1000
    runs = np.diff(np.flatnonzero(np.diff(i) != 1))
    assert 6 < runs.mean() < 14  # geometric blocks with mean 10


def test_temporal_report_and_analyze():
    d = tg.load_example("stocks", n_samples=1500)
    rep = dg.temporal_report(d.X.iloc[:, :3])
    assert set(rep.columns) >= {"ljung_box_p", "runs_p", "markov_order_bic", "block_length_sb", "verdict"}
    ta = tg.analyze_temporal(d.X.iloc[:, :4])
    assert "Temporal analysis" in ta.summary() and len(ta.mixing) == 4

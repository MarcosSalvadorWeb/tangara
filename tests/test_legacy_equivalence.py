"""tangara must reproduce the original IC Core.py numbers exactly."""

import numpy as np
import pytest
from sklearn.model_selection import TimeSeriesSplit

import tangara as tg
from _legacy_core import Configuracao, ModeloMRF, SeletorEletrodos, SeletorModelos
from tangara._core import neighborhood_log_likelihoods


@pytest.fixture(scope="module", params=[0, 1, 2])
def data(request):
    d = tg.simulate_binary_mrf(700, 9, neighbors=(1, 4), persistence=0.5, random_state=request.param)
    X = d.X.to_numpy()
    matriz = np.column_stack([X, d.y])
    return X, d.y, matriz


def legacy_candidates(matriz):
    return SeletorEletrodos().selecionar_candidatos(matriz, matriz.shape[1] - 1, matriz.shape[1] - 1)


@pytest.mark.parametrize("c0", [0.0, 0.05, 0.3, 1.0])
def test_penalized_selection_matches(data, c0):
    X, y, matriz = data
    alvo = matriz.shape[1] - 1
    legacy = SeletorModelos(Configuracao()).selecionar_melhor_modelo_no_treino(
        matriz, alvo, legacy_candidates(matriz), c0=c0, k_min=1, k_max=3
    )
    sel = tg.MRFNeighborhoodSelector(c0=c0, k_min=1, k_max=3).fit(X, y)
    assert list(sel.neighbors_) == list(legacy["vizinhos"])
    assert sel.log_likelihood_ == pytest.approx(legacy["ll_treino"], rel=1e-12)
    assert sel.penalty_ == pytest.approx(legacy["penalizacao"], rel=1e-12)
    assert sel.score_ == pytest.approx(legacy["score_penalizado"], rel=1e-12)


def test_conditional_loglik_matches(data):
    X, y, matriz = data
    alvo = matriz.shape[1] - 1
    tr, te = matriz[:500], matriz[500:]
    for nb in [(), (0,), (1, 4), (2, 5, 7)]:
        old = SeletorModelos._log_verossimilhanca_condicional_estatica(tr, te, alvo, list(nb))
        model = tg.EmpiricalConditionalModel(neighbors=list(nb)).fit(X[:500], y[:500])
        assert model.log_likelihood(X[500:], y[500:]) == pytest.approx(old, rel=1e-10)
        _, ll = neighborhood_log_likelihoods(
            X[:500], y[:500], [nb], np.full(X.shape[1], 2), 2, 1.0, X_eval=X[500:], y_eval=y[500:]
        )
        assert ll[0] == pytest.approx(old, rel=1e-10)


def test_predict_proba_matches_with_marginal_fallback(data):
    X, y, matriz = data
    alvo = matriz.shape[1] - 1
    nb = [0, 1, 4, 6]
    old_p, old_pred = ModeloMRF.prever_probabilidades(matriz[:120], matriz[120:], alvo, nb, alpha=1.0)
    model = tg.EmpiricalConditionalModel(neighbors=nb, unseen="marginal", threshold="f1").fit(X[:120], y[:120])
    np.testing.assert_allclose(model.predict_proba(X[120:])[:, 1], old_p, rtol=1e-12)
    np.testing.assert_array_equal(model.predict(X[120:]), old_pred)


def test_cv_criterion_matches_precomputed_selection(data):
    X, y, matriz = data
    alvo = matriz.shape[1] - 1
    cands = legacy_candidates(matriz)
    seletor = SeletorModelos(Configuracao())
    pre = seletor.precomputar_log_verossimilhanca_cv(matriz, alvo, cands, 1, 3, [0.3])
    best, _ = seletor.selecionar_modelo_validacao_cruzada(pre)
    cv = tg.TemporalSplit(n_splits=6, gap=40, max_train_size=450, adapt=False)
    sel = tg.MRFNeighborhoodSelector(c0=0.3, k_max=3, criterion="cv", cv=cv).fit(X, y)
    assert set(sel.neighbors_) == set(best["vizinhos"])
    assert sel.score_ == pytest.approx(best["Score_CV_Mean"], rel=1e-10)


def test_legacy_c0_search_matches(data):
    X, y, matriz = data
    alvo = matriz.shape[1] - 1
    grid = [0.05, 0.2, 0.5, 1.0]
    best_c0, rows = SeletorModelos(Configuracao()).avaliar_c0_validacao_cruzada(
        matriz, alvo, legacy_candidates(matriz), grid, 1, 3
    )
    cv = tg.TemporalSplit(n_splits=6, gap=40, max_train_size=450, adapt=False)
    search = tg.MRFSearchCV(c0_grid=grid, k_max_grid=[3], cv=cv, strategy="legacy", refit=False).fit(X, y)
    res = search.cv_results_.set_index("c0")
    for r in rows:
        assert res.loc[r["c0"], "val_log_likelihood_mean"] == pytest.approx(r["LL_CV_MEAN"], rel=1e-10)
        assert res.loc[r["c0"], "val_log_likelihood_std"] == pytest.approx(r["LL_CV_STD"], rel=1e-8, abs=1e-9)
    assert search.best_params_["c0"] == best_c0


def test_temporal_split_matches_sklearn():
    X = np.zeros((300, 1))
    ours = list(tg.TemporalSplit(6, gap=40, max_train_size=150).split(X))
    ref = list(TimeSeriesSplit(6, gap=40, max_train_size=150).split(X))
    assert len(ours) == len(ref)
    for (a, b), (c, d) in zip(ours, ref):
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)

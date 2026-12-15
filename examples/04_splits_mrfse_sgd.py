"""Version 0.2 features: splitters, mrfse-style algorithms and SGD estimation."""

import tangara as tg

sim = tg.simulate_binary_mrf(1500, 10, neighbors=(2, 7), persistence=0.3, random_state=0)

# --- 1. the same search under different validation schemes -------------------
schemes = {
    "temporal (5 folds, gap 20)": tg.make_cv("temporal", n_splits=5, gap=20),
    "hold-out 80/20 (chronological)": tg.make_cv("holdout", test_size=0.2),
    "hold-out 80/20 (shuffled)": tg.make_cv("holdout", test_size=0.2, shuffle=True, random_state=0),
    "K-fold shuffled, K=10": tg.make_cv("kfold", n_splits=10, random_state=0),
    "K-fold, K drawn in [3, 10]": tg.make_cv("random_kfold", n_splits_range=(3, 10), random_state=1),
    "hv-block (5 blocks, h=20)": tg.make_cv("hv_block", n_splits=5, h=20),
    "Monte Carlo temporal (10x)": tg.make_cv("monte_carlo", n_splits=10, temporal=True, random_state=0),
}
space = tg.SearchSpace(c0=tg.logspace(0.01, 3, 15), k_max=[3])
for name, cv in schemes.items():
    for scoring in ["log_likelihood", "rmse"]:
        s = tg.MRFSearchCV(space=space, cv=cv, scoring=scoring).fit(sim.X, sim.y)
        print(f"{name:32s} {scoring:15s} folds={s.n_splits_:2d} best c0={s.best_params_['c0']:.3f} "
              f"-> {s.best_estimator_.neighbors_names_}")

# --- 2. mrfse (Carvalho, 2023): alphabet 3, greedy KL and simulated annealing --
dag = tg.random_dag(8, prob=0.25, random_state=1)
field = tg.simulate_dag_mrf(dag, n_samples=5000, alphabet_size=3, random_state=0)
for label, selector in [
    ("penalised likelihood (exhaustive)", tg.MRFNeighborhoodSelector(c0=0.3, k_min=0, k_max=3)),
    ("mrfse penalty, MLE, annealing", tg.MRFNeighborhoodSelector(c0=1.0, penalty="mrfse", alpha=0, k_min=0,
                                                                  k_max=3, search="annealing", random_state=0)),
    ("greedy KL, chi2 threshold", tg.KLGreedySelector(tau="chi2")),
]:
    g = tg.MRFGraphEstimator(selector, rule="or").fit(field.X)
    print(f"{label:36s} exact graph: {bool((g.adjacency_.to_numpy() == field.moral).all())}")

# --- 3. SGD estimation ---------------------------------------------------------
sgd = tg.SGDConditionalModel(neighbors=["x2", "x7"], parametrization="interactions", optimizer="adam",
                              learning_rate=0.05, schedule="cosine", batch_size=32, n_epochs=200,
                              early_stopping=True, patience=10, random_state=0).fit(sim.X, sim.y)
print(sgd.coef_table().round(3))
print("epochs:", sgd.n_epochs_, "best epoch:", sgd.best_epoch_, "score:", round(sgd.score(sim.X, sim.y), 4))

lasso = tg.SGDConditionalModel(l1=0.01, random_state=0).fit(sim.X, sim.y)  # all 10 variables, group lasso
print("group-lasso SGD selects:", lasso.selected_variables_)
print("empirical model score  :", round(tg.EmpiricalConditionalModel(neighbors=["x2", "x7"]).fit(sim.X, sim.y)
                                        .score(sim.X, sim.y), 4))

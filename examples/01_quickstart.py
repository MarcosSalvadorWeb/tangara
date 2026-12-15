"""Quick start: recover a known neighbourhood and tune c0 / k_max with an explicit search space."""

import matplotlib

matplotlib.use("Agg")

import tangara as tg  # noqa: E402
from tangara import diagnostics as dg  # noqa: E402

# 1. data with a known answer: y depends only on x2 and x7
sim = tg.simulate_binary_mrf(n_samples=1500, n_features=12, neighbors=(2, 7), persistence=0.4, random_state=0)
X_train, X_test, y_train, y_test = tg.temporal_train_test_split(sim.X, sim.y, train_size=0.8)

# 2. explicit search space: 25 log-spaced c0 values x 3 values of k_max = 75 configurations
space = tg.SearchSpace(c0=tg.logspace(0.005, 5, 25), k_max=[2, 3, 4])
print(space.describe()[["parameter", "type", "n_values", "min", "max"]])

# 3. tune by held-out log-likelihood (or scoring="rmse"), with figure
result = tg.tune_hyperparameters(
    X_train, y_train, space,
    cv=tg.make_cv("temporal", n_splits=5, gap=20),
    scoring="log_likelihood",
    rule="best",
    save_path="tuning.png",
)
print("cost of the search      :", result.cost)
print("true neighbourhood      :", sim.neighbors)
print("best params             :", result.best_params)
print("selected neighbourhood  :", result.best_estimator.neighbors_names_)
print("elbow of complexity curve:", result.elbow["k"])
print("test log-lik / obs      :", round(result.best_estimator.score(X_test, y_test), 4))
cols = ["k_max", "c0", "val_log_likelihood_mean", "val_rmse_mean", "mean_k", "modal_neighbors"]
print(result.search.cv_results_.sort_values("rank")[cols].head())

# 4. diagnostics
best = result.best_estimator
print(best.conditional_table())
stab = dg.bootstrap_stability(best, X_train, y_train, n_boot=50, random_state=0)
print("stability:", stab.summary())
suf = dg.neighborhood_sufficiency(sim.X, sim.y, best.neighbors_names_, n_random=50, random_state=0)
print("sufficiency:", {k: suf.summary[k] for k in ["delta_logloss", "information_retained", "random_better_share"]})

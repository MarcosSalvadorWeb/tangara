"""Full analysis of one volunteer of the Goalkeeper Game EEG data (IC FAPESP 2025/06138-1).

Expects the processed files of the IC repository:

    <DATA_DIR>/volXXgraph_input.csv   binary EEG states, one column per electrode
    <DATA_DIR>/volXXbehavior.csv      behaviour, with the choice column `gk_ch` (0/1/2)

Usage
-----
    python 02_eeg_goalkeeper.py --data-dir data/raw/processed_data --vol vol04 --out results/vol04

``--legacy`` reproduces the IC configuration exactly (c0 chosen by the original
validation routine, 6 folds, gap 40, rolling window 450).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import tangara as tg
from tangara import diagnostics as dg

SIDES = {"bin_esquerda": 0, "bin_meio": 1, "bin_direita": 2}


def load_volunteer(data_dir: Path, vol: str):
    eeg = pd.read_csv(data_dir / f"{vol}graph_input.csv")
    beh = pd.read_csv(data_dir / f"{vol}behavior.csv")
    n = min(len(eeg), len(beh))
    eeg = eeg.iloc[:n].reset_index(drop=True).astype(int)
    gk = beh["gk_ch"].iloc[:n].to_numpy()
    targets = {name: (gk == code).astype(int) for name, code in SIDES.items()}
    targets["gk_ch"] = gk  # the multiclass target works too
    return eeg, targets


def analyse_target(X, y, name, args, out: Path):
    X_train, X_test, y_train, y_test = tg.temporal_train_test_split(X, y, train_size=args.train_size)
    if args.cv == "temporal" or args.legacy:
        cv = tg.TemporalSplit(n_splits=6, gap=40, max_train_size=450, adapt=not args.legacy)
    else:
        cv = tg.make_cv(args.cv)
    space = tg.SearchSpace(c0=args.c0_grid, k_max=args.k_max_grid)
    search = tg.MRFSearchCV(
        tg.MRFNeighborhoodSelector(k_min=1, screening="correlation", n_jobs=args.n_jobs),
        space=space,
        cv=cv,
        scoring=args.scoring,
        strategy="legacy" if args.legacy else "nested",
        rule="best" if args.legacy else args.rule,
    ).fit(X_train, y_train)
    best = search.best_estimator_

    row = {
        "target": name,
        **search.best_params_,
        "k": best.k_,
        "neighbors": best.neighbors_names_,
        "cv_score": search.best_score_,
        "scoring": search.scoring_,
        "test_ll_per_obs": best.score(X_test, y_test),
        "n_train": len(y_train),
        "n_test": len(y_test),
    }
    if len(best.classes_) == 2:
        from sklearn.metrics import roc_auc_score

        p_test = best.predict_proba(X_test)[:, 1]
        row["test_auc"] = roc_auc_score(y_test, p_test) if len(np.unique(y_test)) > 1 else np.nan

    # temporal diagnostics of the target
    stat = dg.stationarity_tests(y)
    row.update({f"target_{k}": stat[k] for k in ("adf_pvalue", "kpss_pvalue", "verdict")})
    row["target_acf_lag"] = dg.last_significant_lag(y, 20)

    # structural diagnostics
    stab = dg.bootstrap_stability(best, X_train, y_train, n_boot=args.n_boot, random_state=0)
    suf = dg.neighborhood_sufficiency(
        X, y, best.neighbors_names_, train_size=args.train_size, n_random=100, random_state=0
    )
    row.update({"stability_reference_freq": stab.reference_frequency, "stability_jaccard": stab.mean_pairwise_jaccard})
    suf_keys = ["delta_logloss", "information_retained", "random_better_share", "top_residual_variable"]
    row.update({f"suf_{k}": suf.summary.get(k) for k in suf_keys})

    tdir = out / name
    tdir.mkdir(parents=True, exist_ok=True)
    search.cv_results_.to_csv(tdir / "cv_results.csv", index=False)
    search.fold_results_.to_csv(tdir / "cv_folds.csv", index=False)
    best.path_summary(args.c0_grid).to_csv(tdir / "path.csv", index=False)
    best.conditional_table().to_csv(tdir / "conditional_table.csv", index=False)
    stab.selection_frequency.rename("frequency").to_csv(tdir / "selection_frequency.csv")
    suf.residual_dependence.to_csv(tdir / "residual_dependence.csv", index=False)
    try:
        import matplotlib

        matplotlib.use("Agg")
        fig = search.plot_tuning()
        fig.savefig(tdir / "tuning.png", dpi=200, bbox_inches="tight")
        search.complexity_curve_.to_csv(tdir / "complexity_curve.csv", index=False)
    except ImportError:
        pass
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--vol", required=True)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--targets", nargs="+", default=list(SIDES))
    p.add_argument("--c0-grid", type=float, nargs="+",
                   default=[0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 2.0])
    p.add_argument("--k-max-grid", type=int, nargs="+", default=[2, 3, 4])
    p.add_argument("--train-size", type=float, default=0.7)
    p.add_argument("--n-boot", type=int, default=100)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--scoring", default="log_likelihood", choices=["log_likelihood", "rmse", "nll", "brier", "auc"])
    p.add_argument("--rule", default="one_se", choices=["best", "one_se", "elbow"])
    p.add_argument("--cv", default="temporal",
                   choices=["temporal", "holdout", "kfold", "random_kfold", "blocked", "hv_block", "monte_carlo"])
    p.add_argument("--legacy", action="store_true")
    args = p.parse_args()

    X, targets = load_volunteer(args.data_dir, args.vol)
    rows = [analyse_target(X, targets[t], t, args, args.out) for t in args.targets]
    summary = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out / f"{args.vol}_summary.csv", index=False)
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(summary)


if __name__ == "__main__":
    main()

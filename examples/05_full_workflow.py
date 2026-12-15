"""Full v0.3 workflow on the three built-in datasets (social network, stock market, EEG-like).

For each dataset: temporal analysis -> graph with tuned penalty -> adjacency matrix and plot ->
block-bootstrap Jaccard concordance -> convergence on growing windows -> edge permutation tests.
Figures and tables are written to ./workflow_output/<example>/.

    python examples/05_full_workflow.py [--fast]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import tangara as tg  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--fast", action="store_true", help="fewer bootstrap replicates / permutations")
args = ap.parse_args()
n_boot, n_perm = (30, 199) if args.fast else (200, 999)

for name in ["social", "stocks", "eeg"]:
    out = Path("workflow_output") / name
    out.mkdir(parents=True, exist_ok=True)
    data = tg.load_example(name)
    print(f"\n=== {name}: {data.description}")

    temporal = tg.analyze_temporal(data.X)
    print(temporal.summary())
    temporal.tests.to_csv(out / "temporal_tests.csv", index=False)
    temporal.plot().savefig(out / "temporal.png", dpi=150, bbox_inches="tight")

    result = tg.fit_graph(data.X, tune=True)
    print(result.summary())
    print("comparison with the true graph:", result.compare(data.adjacency))
    result.adjacency.to_csv(out / "adjacency.csv")
    result.edges.to_csv(out / "edges.csv", index=False)
    result.plot(true_adjacency=data.adjacency).savefig(out / "graph.png", dpi=150, bbox_inches="tight")
    result.plot_tuning().savefig(out / "tuning.png", dpi=150, bbox_inches="tight")

    for scheme in ["iid", "stationary"]:
        boot = result.bootstrap(n_boot=n_boot, scheme=scheme, true_adjacency=data.adjacency, random_state=0)
        print(f"bootstrap ({scheme}):", {k: v for k, v in boot.summary().items() if k in
                                         ("block_size", "mean_jaccard", "jaccard_ci95", "mean_jaccard_truth")})
        if scheme == "stationary":
            boot.plot(true_adjacency=data.adjacency).savefig(out / "bootstrap.png", dpi=150, bbox_inches="tight")
            boot.edge_frequency.to_csv(out / "edge_frequency.csv")

    conv = result.convergence(n_rep=10, true_adjacency=data.adjacency, random_state=0)
    print(conv.groupby("m")[["jaccard_full", "jaccard_truth"]].mean().round(3))
    ax = tg.plotting.plot_convergence(conv)
    ax.figure.savefig(out / "convergence.png", dpi=150, bbox_inches="tight")

    tests = result.permutation_test(n_perm=n_perm, pairs="all", random_state=0)
    tests.to_csv(out / "permutation_tests.csv", index=False)
    print(tests[tests.is_edge][["u", "v", "lr_stat", "p_value", "q_bh", "significant"]].to_string(index=False))
    print("non-edges flagged significant:", int(tests[~tests.is_edge].significant.sum()), "of",
          int((~tests.is_edge).sum()))

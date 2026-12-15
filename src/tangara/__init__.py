"""tangara - Markov random field graphs for discrete data and time series.

Start here
----------
fit_graph            estimate the graph between variables (one call, optional tuning)
analyze_temporal     dependence, Markov order and psi-mixing diagnostics
fit_unit_graph       graph between units (individuals, species, regions) from covariates
scan_graph_change    has the graph changed over time? (Cerqueira et al. test + Jaccard)

Every result prints a formatted report (``print(result)``) and has
``result.report(plot=True)`` and ``result.plot()``.

Building blocks
---------------
NeighborhoodSelector, NodewiseGraphEstimator, GlobalGraphEstimator,
GreedyInfluenceSelector, ConditionalProbabilityModel, GradientConditionalModel,
NeighborhoodSearchCV, splitters, bootstrap_graph, test_edges, graph_samples,
test_graph_change, tangara.diagnostics.

Names used up to v0.3 (MRFNeighborhoodSelector, MRFGraphEstimator,
GlobalMRFGraphEstimator, KLGreedySelector, EmpiricalConditionalModel,
SGDConditionalModel, MRFSearchCV, graph_bootstrap, edge_permutation_test) are
kept as aliases.
"""

from . import adjust, change, community, diagnostics, inference, palettes, plotting, structure, units
from ._parallel import clear_caches, config_context, default_rng, get_config, get_seed, set_config, set_seed
from ._report import Report
from .api import GraphResult, TemporalAnalysis, analyze_temporal, fit_graph, make_graph_estimator, tune_graph
from .change import (
    GraphChangeScan,
    GraphChangeTest,
    GraphSample,
    graph_samples,
    scan_graph_change,
    test_graph_change,
    window_dependence,
)
from .community import Communities, find_communities
from .datasets import (
    dated_markets,
    eeg_like_activity,
    events_to_table,
    load_example,
    moral_graph,
    passes_to_table,
    random_dag,
    simulate_binary_mrf,
    simulate_dag_mrf,
    simulate_football,
    simulate_glauber,
    social_network_opinions,
    stock_market_moves,
)
from .extras import impute_missing
from .formatting import FormattedData, TangaraDataWarning, format_data, from_long
from .graph import GlobalGraphEstimator, GlobalMRFGraphEstimator, MRFGraphEstimator, NodewiseGraphEstimator
from .greedy import GreedyInfluenceSelector, KLGreedySelector, conditional_influence
from .inference import (
    ConvergenceResult,
    EdgeTestResult,
    GraphBootstrapResult,
    bootstrap_graph,
    compare_bootstrap_schemes,
    convergence_curve,
    edge_permutation_test,
    graph_bootstrap,
    graph_convergence,
    jaccard,
    test_edges,
)
from .inputs import DataCheck, check_data, export_graph, input_format
from .interaction import DependenceChangeTest, InteractionTest, test_dependence_change, test_interaction
from .mixcheck import MixingCheck, block_lengths, check_mixing
from .model import ConditionalProbabilityModel, EmpiricalConditionalModel, f1_optimal_threshold
from .model_selection import (
    MRFSearchCV,
    NeighborhoodSearchCV,
    TuningResult,
    cross_validate_neighborhood,
    elbow_point,
    temporal_train_test_split,
    tune_hyperparameters,
)
from .palettes import bird_cmap, bird_palette, bird_palettes, show_birds, use_birds
from .preprocessing import add_lags, binarize, discretize, prepare, print_coding
from .search_space import Grid, IntUniform, LogUniform, SearchSpace, Uniform, linspace, logspace
from .selection import MRFNeighborhoodSelector, NeighborhoodSelector, compute_path, select_from_path
from .sgd import GradientConditionalModel, SGDConditionalModel
from .splitters import (
    BlockedKFold,
    HoldoutSplit,
    KFoldSplit,
    MonteCarloSplit,
    RepeatedKFold,
    StratifiedKFoldSplit,
    TemporalSplit,
    make_cv,
)
from .structure import GraphStructure, analyze_graph, motif_counts
from .units import (
    UnitGraph,
    fit_unit_graph,
    graph_overlap_test,
    haversine_matrix,
    homophily_test,
    mantel_test,
    morans_i,
    spatial_knn_graph,
    taxonomic_distance,
)

communities = find_communities  # tg.communities(result) works like result.communities()

__version__ = "0.6.1"

# not pytest tests, despite the name
test_graph_change.__test__ = False
test_interaction.__test__ = False
test_dependence_change.__test__ = False

__all__ = [
    "format_data",
    "from_long",
    "FormattedData",
    "TangaraDataWarning",
    "events_to_table",
    "impute_missing",
    "simulate_football",
    "dated_markets",
    "passes_to_table",
    "check_mixing",
    "MixingCheck",
    "block_lengths",
    "analyze_graph",
    "GraphStructure",
    "motif_counts",
    "adjust",
    "structure",
    "check_data",
    "DataCheck",
    "input_format",
    "export_graph",
    # v0.5
    "set_config",
    "set_seed",
    "get_seed",
    "default_rng",
    "get_config",
    "config_context",
    "clear_caches",
    "find_communities",
    "test_interaction",
    "test_dependence_change",
    "InteractionTest",
    "DependenceChangeTest",
    "Communities",
    "bird_palette",
    "bird_palettes",
    "bird_cmap",
    "use_birds",
    "show_birds",
    # v0.4 names (old names below remain as aliases)
    "NeighborhoodSelector",
    "NeighborhoodSearchCV",
    "NodewiseGraphEstimator",
    "GlobalGraphEstimator",
    "GreedyInfluenceSelector",
    "ConditionalProbabilityModel",
    "GradientConditionalModel",
    "bootstrap_graph",
    "test_edges",
    "convergence_curve",
    "prepare",
    "print_coding",
    # graph change over time
    "graph_samples",
    "test_graph_change",
    "scan_graph_change",
    "window_dependence",
    "GraphSample",
    "GraphChangeTest",
    "GraphChangeScan",
    # graphs between units
    "fit_unit_graph",
    "UnitGraph",
    "homophily_test",
    "graph_overlap_test",
    "mantel_test",
    "morans_i",
    "spatial_knn_graph",
    "haversine_matrix",
    "taxonomic_distance",
    "Report",
    "EdgeTestResult",
    "GraphBootstrapResult",
    "ConvergenceResult",
    "change",
    "units",
    "fit_graph",
    "analyze_temporal",
    "tune_graph",
    "make_graph_estimator",
    "GraphResult",
    "TemporalAnalysis",
    "load_example",
    "simulate_glauber",
    "social_network_opinions",
    "stock_market_moves",
    "eeg_like_activity",
    "graph_bootstrap",
    "compare_bootstrap_schemes",
    "graph_convergence",
    "edge_permutation_test",
    "jaccard",
    "diagnostics",
    "inference",
    "plotting",
    "palettes",
    "community",
    "communities",
    "MRFNeighborhoodSelector",
    "MRFSearchCV",
    "MRFGraphEstimator",
    "GlobalMRFGraphEstimator",
    "KLGreedySelector",
    "conditional_influence",
    "SGDConditionalModel",
    "SearchSpace",
    "Grid",
    "Uniform",
    "LogUniform",
    "IntUniform",
    "linspace",
    "logspace",
    "tune_hyperparameters",
    "TuningResult",
    "elbow_point",
    "HoldoutSplit",
    "KFoldSplit",
    "BlockedKFold",
    "MonteCarloSplit",
    "RepeatedKFold",
    "StratifiedKFoldSplit",
    "make_cv",
    "simulate_dag_mrf",
    "random_dag",
    "moral_graph",
    "EmpiricalConditionalModel",
    "TemporalSplit",
    "temporal_train_test_split",
    "cross_validate_neighborhood",
    "compute_path",
    "select_from_path",
    "f1_optimal_threshold",
    "add_lags",
    "binarize",
    "discretize",
    "simulate_binary_mrf",
    "__version__",
]

"""Temporal and structural diagnostics."""

from .autocorrelation import (
    acf,
    acf_confidence_bound,
    acf_table,
    dominant_period,
    estimate_block_size,
    last_significant_lag,
)
from .information import (
    conditional_entropy,
    conditional_mutual_information,
    entropy,
    mutual_information,
    temporal_information_gain,
)
from .mixing import fit_mixing_rate, markov_mixing, mixing_report, psi_coefficients
from .resampling import (
    block_subsample_indices,
    circular_block_bootstrap_indices,
    iid_bootstrap_indices,
    moving_block_bootstrap_indices,
    stationary_bootstrap_indices,
)
from .stability import StabilityResult, bootstrap_stability, fold_stability, summarize_neighborhoods
from .stationarity import rolling_adf, rolling_statistics, stationarity_table, stationarity_tests
from .sufficiency import SufficiencyResult, neighborhood_sufficiency
from .temporal import acf_test, ljung_box, markov_order_test, optimal_block_length, runs_test, temporal_report

__all__ = [
    "acf_test",
    "ljung_box",
    "runs_test",
    "markov_order_test",
    "optimal_block_length",
    "temporal_report",
    "psi_coefficients",
    "fit_mixing_rate",
    "markov_mixing",
    "mixing_report",
    "stationary_bootstrap_indices",
    "iid_bootstrap_indices",
    "acf",
    "acf_confidence_bound",
    "acf_table",
    "dominant_period",
    "estimate_block_size",
    "last_significant_lag",
    "entropy",
    "conditional_entropy",
    "mutual_information",
    "conditional_mutual_information",
    "temporal_information_gain",
    "moving_block_bootstrap_indices",
    "circular_block_bootstrap_indices",
    "block_subsample_indices",
    "StabilityResult",
    "bootstrap_stability",
    "fold_stability",
    "summarize_neighborhoods",
    "stationarity_tests",
    "stationarity_table",
    "rolling_statistics",
    "rolling_adf",
    "SufficiencyResult",
    "neighborhood_sufficiency",
]

"""Synthetic residual and CQR experiments for covariate-dependent selection."""

from .data import generate_data
from .interval import construct_prediction_interval
from .selection import selection_rule_covariate_dependent

__all__ = [
    "generate_data",
    "construct_prediction_interval",
    "selection_rule_covariate_dependent",
    "run_randomized_quantile_interval_experiment",
    "main",
]


def __getattr__(name):
    if name in {"run_randomized_quantile_interval_experiment", "main"}:
        from . import parallel_experiment
        return getattr(parallel_experiment, name)
    raise AttributeError(name)

"""Decision-driven selection experiments on DAVIS."""

from .data import generate_data
from .interval import construct_prediction_interval
from .selection import selection_rule, selection_rule_final

__all__ = [
    "generate_data", "construct_prediction_interval", "selection_rule",
    "selection_rule_final", "run_randomized_quantile_interval_experiment", "main",
]


def __getattr__(name):
    if name in {"run_randomized_quantile_interval_experiment", "main"}:
        from . import parallel_experiment
        return getattr(parallel_experiment, name)
    raise AttributeError(name)

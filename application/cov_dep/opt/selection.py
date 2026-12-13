# File: online optimization selection rule/selection.py
if __package__:
    from .config import method
else:
    from config import method
from typing import List
import numpy as np


def selection_rule_optimization(
    mu_linear: List[float],
    mu_random_forest: List[float],
    mu_polynomial: List[float],
    method: str = method
) -> bool:
    """
    Selection rule: online optimization.

    Parameters
    ----------
    mu_linear, mu_random_forest, mu_polynomial : List[float]
        Prediction sequences through the current test point, one per model.
    method : str, optional
        "direct" or "optimization".
    """
    if len(mu_linear) == 0:
        return False

    if method == "direct":
        eta = 0.01  # Step size.
        gamma = 0.4  # Target selection fraction.
        tau = 0.0   # Initial threshold.

        phi = False
        for i in range(len(mu_linear)):
            mus = [mu_linear[i], mu_random_forest[i], mu_polynomial[i]]
            s_t = np.var(mus)
            phi = s_t >= tau
            tau += eta * (int(phi) - gamma)  # Treat phi as 0 or 1.
        return phi

    elif method == "optimization":
        gamma = 0.4  # Target selection fraction.

        past_s = []
        for i in range(len(mu_linear) - 1):
            mus = [mu_linear[i], mu_random_forest[i], mu_polynomial[i]]
            past_s.append(np.var(mus))

        past_len = len(past_s)
        if past_len == 0:
            return False

        # Sort past_s in descending order
        s_sorted = sorted(past_s, reverse=True)

        # Initialize
        i = 0
        cum_num = 0
        tau = np.inf  # If no selection, high threshold

        while i < past_len:
            current_s = s_sorted[i]
            group_size = 0
            while i < past_len and s_sorted[i] == current_s:
                group_size += 1
                i += 1

            if (cum_num + group_size) / past_len <= gamma:
                cum_num += group_size
                tau = current_s  # Update tau to include this group
            else:
                break

        # Compute s_t for current
        current_i = len(mu_linear) - 1
        mus_current = [mu_linear[current_i], mu_random_forest[current_i], mu_polynomial[current_i]]
        s_t = np.var(mus_current)

        if tau == np.inf:
            return False
        else:
            return s_t >= tau



    else:
        raise ValueError(f"Unknown method: {method!r}")

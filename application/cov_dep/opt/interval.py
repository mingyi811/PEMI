import math
from typing import List, Tuple

import numpy as np

if __package__:
    from .config import method, reference_set_method
    from .selection import selection_rule_optimization
else:
    from config import method, reference_set_method
    from selection import selection_rule_optimization


def get_smoothed_cutoff_with_N1(
    scores: List[float],
    alpha: float,
    N1: int,
    quantile_method: str
) -> float:
    """Invert the PEMI p-value for the candidate residual ``v_test``.

    ``scores`` contains the visible conformity scores from reference
    permutations whose test position is not occupied by the observed test
    point. ``N1`` counts the other reference permutations; their conformity
    scores are equal to the candidate residual itself.

    The prediction set uses the strict condition ``p(v) > alpha``. A return
    value of ``+inf`` accepts every residual, while ``-inf`` accepts none.
    For randomized p-values, ``nextafter`` represents a boundary that is
    accepted strictly from below but rejected at equality.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1.")
    if N1 < 0:
        raise ValueError("N1 must be nonnegative.")

    scores_arr = np.asarray(scores, dtype=float)
    if np.any(np.isnan(scores_arr)):
        raise ValueError("scores contains NaN.")

    total = len(scores_arr) + N1
    if total <= 0:
        raise ValueError(
            "The reference collection is empty: "
            "len(scores) + N1 must be positive."
        )

    unique_scores, multiplicities = np.unique(
        scores_arr,
        return_counts=True
    )

    if quantile_method == "upper":
        # For v above every visible score, only the N1 candidate-dependent
        # score copies contribute to the p-value.
        if N1 / total > alpha:
            return math.inf

        num_gt = 0
        for v, multiplicity in zip(
            unique_scores[::-1],
            multiplicities[::-1]
        ):
            multiplicity = int(multiplicity)
            p_val_at_v = (num_gt + multiplicity + N1) / total
            if p_val_at_v > alpha:
                return float(v)
            num_gt += multiplicity

        return -math.inf

    if quantile_method == "randomize":
        U = float(np.random.uniform(0, 1))

        if U * N1 / total > alpha:
            return math.inf

        num_gt = 0
        for v, multiplicity in zip(
            unique_scores[::-1],
            multiplicities[::-1]
        ):
            multiplicity = int(multiplicity)

            p_val_at_v = (num_gt + U * (multiplicity + N1)) / total
            if p_val_at_v > alpha:
                return float(v)

            p_val_below_v = (
                num_gt + multiplicity + U * N1
            ) / total
            if p_val_below_v > alpha:
                return float(np.nextafter(float(v), -math.inf))

            num_gt += multiplicity

        return -math.inf

    raise ValueError(f"Unknown method: {quantile_method!r}")


def get_standard_conformal_cutoff(
    scores: List[float],
    alpha: float
) -> float:
    """Return the standard non-randomized split-conformal cutoff."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1.")

    scores_arr = np.asarray(scores, dtype=float)
    if np.any(np.isnan(scores_arr)):
        raise ValueError("scores contains NaN.")

    n = len(scores_arr)
    if n == 0:
        return math.inf

    rank = math.ceil((n + 1) * (1 - alpha))
    if rank > n:
        return math.inf

    return float(np.partition(scores_arr, rank - 1)[rank - 1])


def construct_prediction_interval(
    t: int,
    Y_on: np.ndarray,
    mu_on_1: np.ndarray,
    mu_on_2: np.ndarray,
    mu_on_3: np.ndarray,
    Y_off: np.ndarray,
    mu_off_1: np.ndarray,
    mu_off_2: np.ndarray,
    mu_off_3: np.ndarray,
    M: int,
    alpha: float,
    quantile_method: str = "upper",
    reference_set_method: str = reference_set_method
) -> Tuple[float, float, int, int]:
    """Build a selection-conditional interval at online time ``t``.

    The optimization selection rule consumes the three model-prediction
    histories through the current point. The conformity score continues to
    use model 1, matching the original implementation in this directory.

    Returns ``(lower, upper, cal_size, b_size)``, where ``cal_size`` is the
    full selection-preserving reference collection and ``b_size`` is the
    number of its visible, label-independent conformity scores.
    """
    n_off = len(mu_off_1)
    current_index = n_off + t

    mu_aug_1 = np.concatenate((mu_off_1, mu_on_1))
    mu_aug_2 = np.concatenate((mu_off_2, mu_on_2))
    mu_aug_3 = np.concatenate((mu_off_3, mu_on_3))
    Y_aug = np.concatenate((Y_off, Y_on))

    if reference_set_method == "ours":
        indices_aug = list(range(current_index + 1))
        base_perm_aug = tuple(indices_aug)

        def permutation_is_selected(pi: Tuple[int, ...]) -> bool:
            permuted_indices = list(pi)
            selection_slice = slice(n_off, current_index + 1)
            return bool(
                selection_rule_optimization(
                    mu_aug_1[permuted_indices][selection_slice],
                    mu_aug_2[permuted_indices][selection_slice],
                    mu_aug_3[permuted_indices][selection_slice],
                    method=method
                )
            )

        # One fixed identity plus M iid uniform draws with replacement.
        # Duplicate draws are retained as distinct Monte Carlo samples.
        perms_list_aug = [base_perm_aug]
        perms_list_aug.extend(
            tuple(np.random.permutation(indices_aug))
            for _ in range(M)
        )

        # The caller reaches this function only for an observed selected
        # point, so the identity is included by definition. Other references
        # must preserve the selection event.
        perms_selected = [base_perm_aug]
        for pi in perms_list_aug[1:]:
            if permutation_is_selected(pi):
                perms_selected.append(pi)

        cal_size = len(perms_selected)
        N1 = 0
        scores: List[float] = []

        for pi in perms_selected:
            test_original_index = pi[current_index]
            if test_original_index == current_index:
                N1 += 1
            else:
                scores.append(
                    float(
                        abs(
                            Y_aug[test_original_index]
                            - mu_aug_1[test_original_index]
                        )
                    )
                )

        if cal_size != len(scores) + N1:
            raise RuntimeError(
                "Reference-set accounting error: "
                "cal_size must equal len(scores) + N1."
            )

        b_size = len(scores)
        # No artificial +inf is appended: the denominator is exactly the
        # size of the selection-preserving reference collection.
        v_cut = get_smoothed_cutoff_with_N1(
            scores=scores,
            alpha=alpha,
            N1=N1,
            quantile_method=quantile_method
        )

        return (
            mu_on_1[t] - v_cut,
            mu_on_1[t] + v_cut,
            cal_size,
            b_size
        )

    if reference_set_method == "vanilla":
        # Every labeled point before the current online observation: all
        # offline data and online observations 0, ..., t - 1.
        scores = list(
            np.abs(
                Y_aug[:current_index]
                - mu_aug_1[:current_index]
            )
        )
        cal_size = len(scores)
        v_cut = get_standard_conformal_cutoff(scores, alpha)

        return (
            mu_on_1[t] - v_cut,
            mu_on_1[t] + v_cut,
            cal_size,
            cal_size
        )

    raise ValueError(
        f"Unknown reference_set_method: {reference_set_method!r}"
    )

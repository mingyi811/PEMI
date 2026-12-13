import math
from typing import List, Tuple

import numpy as np

if __package__:
    from .config import method, reference_set_method
    from .selection import selection_rule_covariate_dependent
else:
    from config import method, reference_set_method
    from selection import selection_rule_covariate_dependent


def get_smoothed_cutoff_with_N1(
    scores: List[float],
    alpha: float,
    N1: int,
    quantile_method: str
) -> float:
    """
    Invert the PEMI p-value for the candidate residual v_test.

    `scores` contains the visible conformity scores from reference
    permutations with pi(test_position) != observed_test_index.

    `N1` is the number of reference permutations with
    pi(test_position) == observed_test_index. For each such permutation,
    the conformity score equals the candidate residual v_test.

    Non-randomized p-value:
        p(v) = (#{s > v} + #{s == v} + N1) / (len(scores) + N1)

    Randomized p-value:
        p_rand(v) =
            (#{s > v} + U * (#{s == v} + N1))
            / (len(scores) + N1)

    The prediction set uses the strict condition p(v) > alpha.

    Returns
    -------
    float
        +inf means every residual is accepted.
        A finite value q means residuals up to q are accepted.
        -inf means no nonnegative residual is accepted.

        For the randomized method, when the exact accepted region is
        v < q rather than v <= q, the largest floating-point number
        strictly below q is returned.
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
        # For v above every visible score, only the N1 score copies
        # equal to the candidate residual contribute to the p-value.
        if N1 / total > alpha:
            return math.inf

        num_gt = 0

        for v, multiplicity in zip(
            unique_scores[::-1],
            multiplicities[::-1]
        ):
            multiplicity = int(multiplicity)

            p_val_at_v = (
                num_gt
                + multiplicity
                + N1
            ) / total

            if p_val_at_v > alpha:
                return float(v)

            num_gt += multiplicity

        # For alpha in (0, 1), this is reachable only in a degenerate
        # numerical situation.
        return -math.inf

    elif quantile_method == "randomize":
        U = float(np.random.uniform(0, 1))

        # P-value for v above every visible score.
        if U * N1 / total > alpha:
            return math.inf

        num_gt = 0

        for v, multiplicity in zip(
            unique_scores[::-1],
            multiplicities[::-1]
        ):
            multiplicity = int(multiplicity)

            # Candidate residual is exactly v.
            p_val_at_v = (
                num_gt
                + U * (multiplicity + N1)
            ) / total

            if p_val_at_v > alpha:
                return float(v)

            # Candidate residual is immediately below v. Scores equal
            # to v now enter the strict-greater count with full weight.
            p_val_below_v = (
                num_gt
                + multiplicity
                + U * N1
            ) / total

            if p_val_below_v > alpha:
                return float(np.nextafter(float(v), -math.inf))

            num_gt += multiplicity

        # Even residuals below every visible score are rejected.
        return -math.inf

    else:
        raise ValueError(f"Unknown method: {quantile_method!r}")


def get_standard_conformal_cutoff(
    scores: List[float],
    alpha: float
) -> float:
    """
    Return the standard non-randomized split-conformal cutoff.

    For n calibration scores, this is the
        ceil((n + 1) * (1 - alpha))-th
    smallest calibration score. If that rank exceeds n, the cutoff is
    +inf.
    """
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
    mu_on: np.ndarray,
    Y_off: np.ndarray,
    mu_off: np.ndarray,
    M: int,
    alpha: float,
    quantile_method: str = "upper",
    reference_set_method: str = reference_set_method
) -> Tuple[float, float, int, int]:
    """
    Build a symmetric prediction interval at online time t.

    The selection rule is covariate-dependent, so the selection-
    preserving reference set does not depend on the candidate label y.
    """
    if reference_set_method == "ours":
        n_off = len(mu_off)
        i = t
        current_index = n_off + i

        mu_aug = np.concatenate((mu_off, mu_on))
        Y_aug = np.concatenate((Y_off, Y_on))

        indices_aug = list(range(current_index + 1))
        base_perm_aug = tuple(indices_aug)

        def permutation_is_selected(pi: Tuple[int, ...]) -> bool:
            permuted_indices = list(pi)
            mu_hist = mu_aug[permuted_indices][n_off:current_index]
            mu_test = mu_aug[permuted_indices][current_index]

            return bool(
                selection_rule_covariate_dependent(
                    mu_test,
                    mu_hist,
                    method=method
                )
            )

        # One fixed identity permutation plus M iid uniform draws with
        # replacement. Duplicate permutations are retained.
        perms_list_aug = [base_perm_aug]
        perms_list_aug.extend(
            tuple(np.random.permutation(indices_aug))
            for _ in range(M)
        )

        # The identity is included by definition. Monte Carlo draws are
        # retained only when they preserve the selection event.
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
                            - mu_aug[test_original_index]
                        )
                    )
                )

        if cal_size != len(scores) + N1:
            raise RuntimeError(
                "Reference-set accounting error: "
                "cal_size must equal len(scores) + N1."
            )
        b_size = len(scores)

        # Do not append +inf here. The p-value denominator is exactly
        # len(scores) + N1, the size of the reference collection.
        v_cut = get_smoothed_cutoff_with_N1(
            scores=scores,
            alpha=alpha,
            N1=N1,
            quantile_method=quantile_method
        )

        return (
            mu_on[t] - v_cut,
            mu_on[t] + v_cut,
            cal_size,
            b_size
        )

    elif reference_set_method == "vanilla":
        n_off = len(mu_off)
        i = t
        current_index = n_off + i

        mu_aug = np.concatenate((mu_off, mu_on))
        Y_aug = np.concatenate((Y_off, Y_on))

        # All labeled observations before the current online point:
        # every offline point and online points 0, ..., t - 1.
        scores = list(
            np.abs(
                Y_aug[:current_index]
                - mu_aug[:current_index]
            )
        )

        cal_size = len(scores)

        v_cut = get_standard_conformal_cutoff(
            scores=scores,
            alpha=alpha
        )

        return (
            mu_on[t] - v_cut,
            mu_on[t] + v_cut,
            cal_size,
            cal_size
        )

    else:
        raise ValueError(
            f"Unknown reference_set_method: {reference_set_method!r}"
        )

import numpy as np
import math
from typing import List, Optional, Tuple, Union
if __package__:
    from .config import method
    from .selection import selection_rule_conformal_p_value
else:
    from config import method
    from selection import selection_rule_conformal_p_value


def get_smoothed_cutoff_with_N1(
    scores: List[float],
    alpha: float,
    N1: int,
    quantile_method: str,
    U: Optional[float] = None,
) -> float:
    """
    Invert the PEMI p-value for a candidate residual v.

    `scores` contains the visible conformity scores from reference
    permutations with pi(test_position) != original_test_index.

    `N1` is the number of reference permutations with
    pi(test_position) == original_test_index. Their conformity scores
    equal the candidate residual v itself.

    Non-randomized p-value:
        p(v) = (#{s > v} + #{s = v} + N1) / (len(scores) + N1)

    Randomized p-value:
        p_rand(v) = (#{s > v} + U * (#{s = v} + N1))
                    / (len(scores) + N1)

    The prediction set uses the strict condition p(v) > alpha.

    Returns:
        +inf: every nonnegative residual is accepted;
        finite q: residuals up to q are accepted;
        -inf: no nonnegative residual is accepted.

    In the randomized case, if the exact accepted region is v < q,
    np.nextafter(q, -inf) is returned to encode the open endpoint.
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
            "The reference collection is empty: len(scores) + N1 must be positive."
        )

    unique_scores, multiplicities = np.unique(scores_arr, return_counts=True)

    if quantile_method == "upper":
        # For v larger than every visible score, only the N1 copies
        # equal to the candidate score contribute.
        if N1 / total > alpha:
            return math.inf

        num_gt = 0
        for v, multiplicity in zip(
            unique_scores[::-1], multiplicities[::-1]
        ):
            multiplicity = int(multiplicity)
            p_val_at_v = (num_gt + multiplicity + N1) / total

            if p_val_at_v > alpha:
                return float(v)

            num_gt += multiplicity

        return -math.inf

    if quantile_method == "randomize":
        if U is None:
            U = float(np.random.uniform(0, 1))
        if not 0 <= U <= 1:
            raise ValueError("U must lie in [0, 1].")

        # Candidate residual is larger than every visible score.
        if U * N1 / total > alpha:
            return math.inf

        num_gt = 0
        for v, multiplicity in zip(
            unique_scores[::-1], multiplicities[::-1]
        ):
            multiplicity = int(multiplicity)

            # Candidate residual is exactly v.
            p_val_at_v = (
                num_gt + U * (multiplicity + N1)
            ) / total
            if p_val_at_v > alpha:
                return float(v)

            # Candidate residual is immediately below v. The visible
            # scores equal to v now contribute to the strict-greater count.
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
    alpha: float,
) -> float:
    """Return the standard split-conformal cutoff."""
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


def _split_reference_scores(
    permutations: List[Tuple[int, ...]],
    current_index: int,
    Y_aug: np.ndarray,
    mu_aug: np.ndarray,
) -> Tuple[List[float], int]:
    """Split one reference set into B_t scores (pi(t) != t) and N1."""
    scores: List[float] = []
    N1 = 0

    for pi in permutations:
        test_original_index = pi[current_index]
        if test_original_index == current_index:
            N1 += 1
        else:
            scores.append(
                float(
                    np.abs(
                        Y_aug[test_original_index]
                        - mu_aug[test_original_index]
                    )
                )
            )

    if len(permutations) != len(scores) + N1:
        raise RuntimeError(
            "Reference-set accounting error: "
            "len(reference_set) must equal len(scores) + N1."
        )

    return scores, N1


def _construct_two_regime_bounds(
    mu_t: float,
    c_t: float,
    v_cut_k_0: float,
    v_cut_k_1: float,
) -> Tuple[float, float, float, float]:
    """
    Construct the two pieces

        k = 1: {y <= c_t, |y - mu_t| <= v_cut_k_1}
        k = 0: {y >  c_t, |y - mu_t| <= v_cut_k_0}.

    An empty piece is represented as (inf, -inf).
    The strict condition y > c_t is represented numerically by
    np.nextafter(c_t, +inf).
    """
    empty = (math.inf, -math.inf)

    # k = 1: y <= c_t
    if v_cut_k_1 < 0:
        bound_1, bound_2 = empty
    else:
        lower_1 = mu_t - v_cut_k_1
        upper_1 = min(mu_t + v_cut_k_1, c_t)
        if lower_1 <= upper_1:
            bound_1, bound_2 = lower_1, upper_1
        else:
            bound_1, bound_2 = empty

    # k = 0: y > c_t
    if v_cut_k_0 < 0 or math.isinf(c_t) and c_t > 0:
        bound_3, bound_4 = empty
    else:
        strict_lower = float(np.nextafter(float(c_t), math.inf))
        lower_0 = max(mu_t - v_cut_k_0, strict_lower)
        upper_0 = mu_t + v_cut_k_0
        if lower_0 <= upper_0:
            bound_3, bound_4 = lower_0, upper_0
        else:
            bound_3, bound_4 = empty

    return bound_1, bound_2, bound_3, bound_4


def construct_prediction_interval(
    t: int,
    Y_on: np.ndarray,
    mu_on: np.ndarray,
    Y_off: np.ndarray,
    mu_off: np.ndarray,
    c_on: np.ndarray,
    w_i_on: np.ndarray,
    c_off: np.ndarray,
    w_i_off: np.ndarray,
    M: int,
    alpha: float,
    u: Union[float, np.ndarray],
    quantile_method: str = "upper",
    reference_set_method: str = "ours",
) -> Tuple[float, float, float, float, float, float, float, float]:
    """Build the prediction set at online time t."""
    if M < 0:
        raise ValueError("M must be nonnegative.")

    if reference_set_method == "ours":
        n_off = len(mu_off)
        mu_aug = np.concatenate((mu_off, mu_on))
        Y_aug = np.concatenate((Y_off, Y_on))
        c_aug = np.concatenate((c_off, c_on))
        w_i_aug = np.concatenate((w_i_off, w_i_on))

        i = t
        current_index = i + n_off
        indices_aug = list(range(current_index + 1))
        base_perm_aug = tuple(indices_aug)

        # One fixed identity plus M iid uniform permutations with replacement.
        # Duplicate draws, including duplicate identity permutations, are kept.
        perms_list_aug = [base_perm_aug]
        perms_list_aug.extend(
            tuple(np.random.permutation(indices_aug))
            for _ in range(M)
        )

        def permutation_preserves_selection(
                pi: Tuple[int, ...],
                k: int,
            ) -> bool:
                permuted_indices = np.asarray(pi, dtype=int)

                # Find the original test point in the augmented permutation.
                y_index_aug = pi.index(current_index)

                # A negative online index places the original point in offline calibration.
                y_index = y_index_aug - n_off

                online_slice = slice(n_off, current_index + 1)

                # Permute the prediction, label, and threshold together.
                mu_select = mu_aug[permuted_indices][online_slice]
                Y_select = Y_aug[permuted_indices][online_slice]
                c_select = c_aug[permuted_indices][online_slice]

                # Keep weights attached to time positions.
                w_i_select = w_i_aug[online_slice]

                # The data have already been permuted, so use the identity within the online split.
                pi_select = tuple(range(i + 1))

                # Pass the permuted offline calibration data to the selection rule.
                Y_cal = Y_aug[permuted_indices][:n_off]
                mu_cal = mu_aug[permuted_indices][:n_off]
                c_cal = c_aug[permuted_indices][:n_off]


                w_i_cal = w_i_aug[:n_off]

                return bool(
                    selection_rule_conformal_p_value(
                        w_i_select,
                        c_select,
                        Y_select,
                        mu_select,
                        Y_cal,
                        mu_cal,
                        c_cal,
                        w_i_cal,
                        pi_select,
                        y_index,
                        k,
                        u,
                        method=method,
                    )
                )

        # The identity is included once in both reference sets by definition.
        perms_selected_k_0 = [base_perm_aug]
        perms_selected_k_1 = [base_perm_aug]

        for pi in perms_list_aug[1:]:
            if permutation_preserves_selection(pi, k=0):
                perms_selected_k_0.append(pi)
            if permutation_preserves_selection(pi, k=1):
                perms_selected_k_1.append(pi)

        scores_k_0, N1_k_0 = _split_reference_scores(
            perms_selected_k_0,
            current_index,
            Y_aug,
            mu_aug,
        )
        scores_k_1, N1_k_1 = _split_reference_scores(
            perms_selected_k_1,
            current_index,
            Y_aug,
            mu_aug,
        )

        # The randomized PEMI construction uses one common U_t for all y,
        # hence the same tie randomizer must be used for both regimes.
        tie_U = (
            float(np.random.uniform(0, 1))
            if quantile_method == "randomize"
            else None
        )

        v_cut_k_0 = get_smoothed_cutoff_with_N1(
            scores_k_0,
            alpha,
            N1_k_0,
            quantile_method=quantile_method,
            U=tie_U,
        )
        v_cut_k_1 = get_smoothed_cutoff_with_N1(
            scores_k_1,
            alpha,
            N1_k_1,
            quantile_method=quantile_method,
            U=tie_U,
        )

        bounds = _construct_two_regime_bounds(
            mu_t=float(mu_on[t]),
            c_t=float(c_on[t]),
            v_cut_k_0=v_cut_k_0,
            v_cut_k_1=v_cut_k_1,
        )

        cal_0 = float(len(perms_selected_k_0))
        cal_1 = float(len(perms_selected_k_1))
        b_0 = float(len(scores_k_0))
        b_1 = float(len(scores_k_1))

        return (*bounds, cal_0, cal_1, b_0, b_1)

    if reference_set_method == "vanilla":
        n_off = len(mu_off)
        mu_aug = np.concatenate((mu_off, mu_on))
        Y_aug = np.concatenate((Y_off, Y_on))

        current_index = n_off + t

        # All labeled observations preceding the current test point:
        # offline data plus online observations 0, ..., t - 1.
        scores = list(
            np.abs(
                Y_aug[:current_index]
                - mu_aug[:current_index]
            )
        )
        cal_size = len(scores)

        v_cut = get_standard_conformal_cutoff(scores, alpha)

        return (
            mu_on[t] - v_cut,
            mu_on[t] + v_cut,
            mu_on[t],
            mu_on[t],
            float(cal_size),
            float(cal_size),
            float(cal_size),
            float(cal_size),
        )

    raise ValueError(
        f"Unknown reference_set_method: {reference_set_method!r}"
    )

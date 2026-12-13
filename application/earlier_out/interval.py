import numpy as np
import math
from typing import List, Optional, Tuple
if __package__:
    from .config import method, q, reference_set_method
    from .selection import selection_rule_earlier_outcomes
else:
    from config import method, q, reference_set_method
    from selection import selection_rule_earlier_outcomes


def get_smoothed_cutoff_with_N1(
    scores: List[float],
    alpha: float,
    N1: int,
    quantile_method: str,
    U: Optional[float] = None,
) -> float:
    """
    Exactly invert the PEMI p-value.

    `scores` only contains visible conformity scores from permutations with
    pi(test_position) != original_test_index. `N1` counts permutations with
    pi(test_position) == original_test_index, whose score equals the candidate
    residual itself. No artificial +inf score is appended.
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
        raise ValueError("len(scores) + N1 must be positive.")

    unique_scores, multiplicities = np.unique(scores_arr, return_counts=True)

    if quantile_method == "upper":
        # For a candidate residual larger than every visible score, only the
        # N1 candidate-score copies contribute to the p-value.
        if N1 / total > alpha:
            return math.inf

        num_gt = 0
        for v, multiplicity in zip(unique_scores[::-1], multiplicities[::-1]):
            multiplicity = int(multiplicity)
            p_val = (num_gt + multiplicity + N1) / total
            if p_val > alpha:
                return float(v)
            num_gt += multiplicity
        return -math.inf

    elif quantile_method == "randomize":
        if U is None:
            U = float(np.random.uniform(0, 1))
        if not 0 <= U <= 1:
            raise ValueError("U must lie in [0, 1].")

        if U * N1 / total > alpha:
            return math.inf

        num_gt = 0
        for v, multiplicity in zip(unique_scores[::-1], multiplicities[::-1]):
            v = float(v)
            multiplicity = int(multiplicity)

            p_val_at_v = (num_gt + U * (multiplicity + N1)) / total
            if p_val_at_v > alpha:
                return v

            p_val_below_v = (num_gt + multiplicity + U * N1) / total
            if p_val_below_v > alpha:
                return float(np.nextafter(v, -math.inf))

            num_gt += multiplicity
        return -math.inf

    else:
        raise ValueError(f"Unknown method: {quantile_method!r}")


def construct_prediction_interval(
    t: int,
    Y_on: np.ndarray,
    mu_on: np.ndarray,
    Y_off: np.ndarray,
    mu_off: np.ndarray,
    M: int,
    alpha: float,
    quantile_method: str = "upper",
    q: float = q,
    method: str = method,
    reference_set_method: str = reference_set_method
) -> Tuple[List[Tuple[float, float]], int, int]:
    """Return the prediction-set pieces and the observed and minimum reference-set sizes."""
    if M < 0:
        raise ValueError("M must be nonnegative.")
    if quantile_method not in {"upper", "randomize"}:
        raise ValueError(f"Unknown quantile_method: {quantile_method!r}")

    n_off = len(mu_off)
    #X_aug = np.concatenate((X_off,X_on))
    mu_aug = np.concatenate((mu_off,mu_on))
    Y_aug = np.concatenate((Y_off,Y_on))

    if reference_set_method == "ours":
        if method == "quantile":
            # There is no earlier online outcome at t=0, even if offline data exist.
            if t == 0:
                return [(-math.inf, math.inf)], 0, 0
            i = t
            current_index = i + n_off
            indices_aug = list(range(current_index + 1))
            base_perm_aug = tuple(indices_aug)

            cal_size = 0
            min_cal_size = math.inf
            cal_size_lower = 0
            cal_size_upper = 0
            cal_size_middle = 0

            # One fixed identity plus M iid draws with replacement.
            perms_list_aug = [base_perm_aug]
            for _ in range(M):
                perms_list_aug.append(tuple(np.random.permutation(indices_aug)))

            # One common U for every open interval and every boundary point.
            shared_U = (
                float(np.random.uniform(0, 1))
                if quantile_method == "randomize"
                else None
            )

            # Find the earlier online quantile and its adjacent order statistics.
            y_hist = Y_aug[n_off:current_index]
            # 1-based order-statistic index used by
            # np.quantile(..., interpolation="higher").
            Q = int(np.ceil((i - 1) * q)) + 1
            y_hist_sorted = np.sort(y_hist)
            quantile = y_hist_sorted[Q-1]
            upper_quantile = (
                math.inf if Q == i else float(y_hist_sorted[Q])
            )
            lower_quantile = (
                -math.inf if Q == 1 else float(y_hist_sorted[Q-2])
            )

            # Compute the prediction set below the lower quantile boundary.
            lower_quantile_prediction_set = []
            if lower_quantile != -math.inf:
                perms_selected_lower = [base_perm_aug]
                for pi in perms_list_aug[1:]:
                    y_hist_temp = Y_aug[list(pi)][n_off:current_index].copy()
                    y_index_aug = pi.index(current_index)
                    if n_off <= y_index_aug < current_index:
                        # y_hist_temp uses local online-history coordinates.
                        y_hist_temp[y_index_aug - n_off] = np.nextafter(
                            lower_quantile, -math.inf
                        )
                    if selection_rule_earlier_outcomes(
                        mu_aug[pi[current_index]], y_hist_temp,
                        method=method, q=q
                    ):
                        perms_selected_lower.append(pi)
                cal_size_lower = len(perms_selected_lower)
                min_cal_size = min(min_cal_size, cal_size_lower)
                if Y_on[i] < lower_quantile:
                    cal_size = cal_size_lower

                N1 = 0
                scores: List[float] = []
                for pi in perms_selected_lower:
                    if pi[current_index] == current_index:
                        N1 += 1
                    else:
                        k = pi[current_index]
                        scores.append(abs(Y_aug[k] - mu_aug[k]))

                v_cut = get_smoothed_cutoff_with_N1(
                    scores, alpha, N1,
                    quantile_method=quantile_method,
                    U=shared_U,
                )
                if v_cut == math.inf:
                    lower_quantile_prediction_set.append(
                        (-math.inf, float(np.nextafter(
                            lower_quantile, -math.inf
                        )))
                    )
                elif v_cut != -math.inf:
                    lower = float(mu_on[i] - v_cut)
                    upper = min(
                        float(mu_on[i] + v_cut),
                        float(np.nextafter(lower_quantile, -math.inf)),
                    )
                    if lower <= upper:
                        lower_quantile_prediction_set.append((lower, upper))

            # Compute the prediction set above the upper quantile boundary.
            upper_quantile_prediction_set = []
            if upper_quantile != math.inf:
                perms_selected_upper = [base_perm_aug]
                for pi in perms_list_aug[1:]:
                    y_hist_temp = Y_aug[list(pi)][n_off:current_index].copy()
                    y_index_aug = pi.index(current_index)
                    if n_off <= y_index_aug < current_index:
                        y_hist_temp[y_index_aug - n_off] = np.nextafter(
                            upper_quantile, math.inf
                        )
                    if selection_rule_earlier_outcomes(
                        mu_aug[pi[current_index]], y_hist_temp,
                        method=method, q=q
                    ):
                        perms_selected_upper.append(pi)
                cal_size_upper = len(perms_selected_upper)
                min_cal_size = min(min_cal_size, cal_size_upper)
                if Y_on[i] > upper_quantile:
                    cal_size = cal_size_upper

                N1 = 0
                scores: List[float] = []
                for pi in perms_selected_upper:
                    if pi[current_index] == current_index:
                        N1 += 1
                    else:
                        k = pi[current_index]
                        scores.append(abs(Y_aug[k] - mu_aug[k]))

                v_cut = get_smoothed_cutoff_with_N1(
                    scores, alpha, N1,
                    quantile_method=quantile_method,
                    U=shared_U,
                )
                interval_lower = float(np.nextafter(
                    upper_quantile, math.inf
                ))
                if v_cut == math.inf:
                    upper_quantile_prediction_set.append(
                        (interval_lower, math.inf)
                    )
                elif v_cut != -math.inf:
                    lower = max(float(mu_on[i] - v_cut), interval_lower)
                    upper = float(mu_on[i] + v_cut)
                    if lower <= upper:
                        upper_quantile_prediction_set.append((lower, upper))

            # Compute the prediction set between the quantile boundaries.
            middle_quantile_prediction_set = []
            mu_middle=[]
            for mu in mu_aug[:current_index]:
                if lower_quantile <= mu <= upper_quantile:
                    mu_middle.append(mu)
            middle_mu_intervals=[lower_quantile, upper_quantile]
            middle_mu_intervals_sorted = [lower_quantile, upper_quantile]
            if mu_middle:
                middle_mu_intervals.extend(mu_middle)
                middle_mu_intervals_sorted = np.sort(middle_mu_intervals)

            for mu_index in range(len(middle_mu_intervals_sorted)-1):
                lower_bound = float(middle_mu_intervals_sorted[mu_index])
                upper_bound = float(middle_mu_intervals_sorted[mu_index+1])
                if lower_bound == upper_bound:
                    continue

                if lower_bound == -math.inf:
                    candidate_y = np.nextafter(upper_bound, -math.inf)
                elif upper_bound == math.inf:
                    candidate_y = np.nextafter(lower_bound, math.inf)
                else:
                    candidate_y = (lower_bound + upper_bound) / 2.0

                perms_selected_middle = [base_perm_aug]
                for pi in perms_list_aug[1:]:
                    y_hist_temp = Y_aug[list(pi)][n_off:current_index].copy()
                    y_index_aug = pi.index(current_index)
                    if n_off <= y_index_aug < current_index:
                        y_hist_temp[y_index_aug - n_off] = candidate_y
                    if selection_rule_earlier_outcomes(
                        mu_aug[pi[current_index]], y_hist_temp,
                        method=method, q=q
                    ):
                        perms_selected_middle.append(pi)
                cal_size_middle = len(perms_selected_middle)
                min_cal_size = min(min_cal_size, cal_size_middle)
                if lower_bound < Y_on[i] < upper_bound:
                    cal_size = cal_size_middle

                N1 = 0
                scores: List[float] = []
                for pi in perms_selected_middle:
                    if pi[current_index] == current_index:
                        N1 += 1
                    else:
                        k = pi[current_index]
                        scores.append(abs(Y_aug[k] - mu_aug[k]))

                v_cut = get_smoothed_cutoff_with_N1(
                    scores, alpha, N1,
                    quantile_method=quantile_method,
                    U=shared_U,
                )
                if v_cut == -math.inf:
                    continue

                interval_lower = (
                    -math.inf if lower_bound == -math.inf
                    else float(np.nextafter(lower_bound, math.inf))
                )
                interval_upper = (
                    math.inf if upper_bound == math.inf
                    else float(np.nextafter(upper_bound, -math.inf))
                )
                if v_cut == math.inf:
                    middle_quantile_prediction_set.append(
                        (interval_lower, interval_upper)
                    )
                else:
                    lower = max(interval_lower, float(mu_on[i] - v_cut))
                    upper = min(interval_upper, float(mu_on[i] + v_cut))
                    if lower <= upper:
                        middle_quantile_prediction_set.append((lower, upper))

            # Boundary points must be checked separately, as in the weighted
            # quantile branch, because the selection rule uses a strict
            # comparison against its quantile threshold.
            boundary_quantile_prediction_set = []
            for boundary in np.unique(middle_mu_intervals_sorted):
                boundary = float(boundary)
                if not np.isfinite(boundary):
                    continue
                perms_selected_boundary = [base_perm_aug]

                for pi in perms_list_aug[1:]:
                    y_hist_temp = Y_aug[list(pi)][n_off:current_index].copy()
                    y_index_aug = pi.index(current_index)
                    if n_off <= y_index_aug < current_index:
                        y_hist_temp[y_index_aug - n_off] = boundary
                    if selection_rule_earlier_outcomes(
                        mu_aug[pi[current_index]], y_hist_temp,
                        method=method, q=q
                    ):
                        perms_selected_boundary.append(pi)

                min_cal_size = min(
                    min_cal_size, len(perms_selected_boundary)
                )
                if Y_on[i] == boundary:
                    cal_size = len(perms_selected_boundary)

                N1 = 0
                scores = []
                for pi in perms_selected_boundary:
                    if pi[current_index] == current_index:
                        N1 += 1
                    else:
                        k = pi[current_index]
                        scores.append(abs(Y_aug[k] - mu_aug[k]))

                scores_arr = np.asarray(scores, dtype=float)
                total = len(scores_arr) + N1
                candidate_score = abs(boundary - mu_on[i])

                if quantile_method == "upper":
                    p_value = (
                        np.sum(scores_arr > candidate_score)
                        + np.sum(scores_arr == candidate_score)
                        + N1
                    ) / total
                else:
                    p_value = (
                        np.sum(scores_arr > candidate_score)
                        + shared_U * (
                            np.sum(scores_arr == candidate_score) + N1
                        )
                    ) / total

                if p_value > alpha:
                    boundary_quantile_prediction_set.append(
                        (boundary, boundary)
                    )

            final_prediction_set = (
                lower_quantile_prediction_set
                + upper_quantile_prediction_set
                + middle_quantile_prediction_set
                + boundary_quantile_prediction_set
            )
            return final_prediction_set, cal_size, int(min_cal_size)

        elif method == "weighted_quantile":
            # There is no earlier online outcome at t=0, even if offline data exist.
            if t == 0:
                return [(-math.inf, math.inf)], 0, 0
            i = t
            current_index = i + n_off
            indices_aug = list(range(current_index + 1))
            base_perm_aug = tuple(indices_aug)

            cal_size_weighted = 0
            min_cal_size_weighted = math.inf

            # One fixed identity plus M iid draws with replacement.
            perms_list_aug = [base_perm_aug]
            for _ in range(M):
                perms_list_aug.append(tuple(np.random.permutation(indices_aug)))

            # One common U for every open interval and every boundary point.
            shared_U = (
                float(np.random.uniform(0, 1))
                if quantile_method == "randomize"
                else None
            )

            # Match selection.py exactly: more recent outcomes receive larger
            # exponentially decaying weights.  These weights only depend on
            # the online-history length, so compute them once for this t.
            weighted_distances = np.arange(i, 0, -1)
            weighted_raw_weights = 0.5 ** weighted_distances
            weighted_weights = (
                weighted_raw_weights / weighted_raw_weights.sum()
            )

            weighted_quantile_prediction_set = []
            # Every non-candidate observation can be moved into the test position,
            # so offline and earlier-online mu values are all breakpoints.
            finite_mus = np.unique(mu_aug[:current_index].astype(float))
            mus_sorted = np.concatenate(([-math.inf], finite_mus, [math.inf]))

            # Open intervals (lower_bound, upper_bound).
            for mu_index in range(len(mus_sorted)-1):
                lower_bound = float(mus_sorted[mu_index])
                upper_bound = float(mus_sorted[mu_index+1])
                if lower_bound == upper_bound:
                    continue

                if lower_bound == -math.inf:
                    candidate_y = float(np.nextafter(upper_bound, -math.inf))
                elif upper_bound == math.inf:
                    candidate_y = float(np.nextafter(lower_bound, math.inf))
                else:
                    candidate_y = (lower_bound + upper_bound) / 2.0

                # Identity is included once by construction.
                perms_selected_weighted = [base_perm_aug]
                for pi in perms_list_aug[1:]:
                    y_hist_temp = Y_aug[list(pi)][n_off:current_index].copy()
                    y_index_aug = pi.index(current_index)
                    if n_off <= y_index_aug < current_index:
                        y_hist_temp[y_index_aug - n_off] = candidate_y
                    mu_test = mu_aug[pi[current_index]]
                    # mu_test > weighted_quantile(y_hist_temp, q) iff the
                    # total weight strictly below mu_test is at least q.
                    if np.sum(weighted_weights[y_hist_temp < mu_test]) >= q:
                        perms_selected_weighted.append(pi)

                min_cal_size_weighted = min(
                    min_cal_size_weighted, len(perms_selected_weighted)
                )
                if lower_bound < Y_on[i] < upper_bound:
                    cal_size_weighted = len(perms_selected_weighted)

                N1 = 0
                scores: List[float] = []
                for pi in perms_selected_weighted:
                    if pi[current_index] == current_index:
                        N1 += 1
                    else:
                        k = pi[current_index]
                        scores.append(abs(Y_aug[k] - mu_aug[k]))

                v_cut = get_smoothed_cutoff_with_N1(
                    scores, alpha, N1,
                    quantile_method=quantile_method,
                    U=shared_U,
                )
                if v_cut == -math.inf:
                    continue

                interval_lower = (
                    -math.inf if lower_bound == -math.inf
                    else float(np.nextafter(lower_bound, math.inf))
                )
                interval_upper = (
                    math.inf if upper_bound == math.inf
                    else float(np.nextafter(upper_bound, -math.inf))
                )

                if v_cut == math.inf:
                    lower = interval_lower
                    upper = interval_upper
                else:
                    lower = max(interval_lower, float(mu_on[i] - v_cut))
                    upper = min(interval_upper, float(mu_on[i] + v_cut))

                if lower <= upper:
                    weighted_quantile_prediction_set.append((lower, upper))

            # Evaluate the strict selection inequality separately at each breakpoint.
            for boundary in finite_mus:
                boundary = float(boundary)
                perms_selected_boundary = [base_perm_aug]

                for pi in perms_list_aug[1:]:
                    y_hist_temp = Y_aug[list(pi)][n_off:current_index].copy()
                    y_index_aug = pi.index(current_index)
                    if n_off <= y_index_aug < current_index:
                        y_hist_temp[y_index_aug - n_off] = boundary
                    mu_test = mu_aug[pi[current_index]]
                    if np.sum(weighted_weights[y_hist_temp < mu_test]) >= q:
                        perms_selected_boundary.append(pi)

                min_cal_size_weighted = min(
                    min_cal_size_weighted, len(perms_selected_boundary)
                )
                if Y_on[i] == boundary:
                    cal_size_weighted = len(perms_selected_boundary)

                N1 = 0
                scores = []
                for pi in perms_selected_boundary:
                    if pi[current_index] == current_index:
                        N1 += 1
                    else:
                        k = pi[current_index]
                        scores.append(abs(Y_aug[k] - mu_aug[k]))

                scores_arr = np.asarray(scores, dtype=float)
                total = len(scores_arr) + N1
                candidate_score = abs(boundary - mu_on[i])

                if quantile_method == "upper":
                    p_value = (
                        np.sum(scores_arr > candidate_score)
                        + np.sum(scores_arr == candidate_score)
                        + N1
                    ) / total
                else:
                    p_value = (
                        np.sum(scores_arr > candidate_score)
                        + shared_U * (
                            np.sum(scores_arr == candidate_score) + N1
                        )
                    ) / total

                if p_value > alpha:
                    weighted_quantile_prediction_set.append((boundary, boundary))

            final_prediction_set = weighted_quantile_prediction_set
            return (
                final_prediction_set,
                cal_size_weighted,
                int(min_cal_size_weighted),
            )

    elif reference_set_method == "vanilla":
        n_off = len(mu_off)
        mu_aug = np.concatenate((mu_off,mu_on))
        Y_aug = np.concatenate((Y_off,Y_on))
        current_index = n_off + t
        if current_index == 0:
            return [(-math.inf, math.inf)], 0, 0
        i = t
        cal_size = current_index

        # Use all labeled observations before the current online point,
        # including offline data.
        scores = list(np.abs(Y_aug[:current_index] - mu_aug[:current_index]))
        rank = math.ceil((len(scores) + 1) * (1 - alpha))
        if rank > len(scores):
            v_cut = math.inf
        else:
            scores_arr = np.asarray(scores, dtype=float)
            v_cut = float(np.partition(scores_arr, rank - 1)[rank - 1])

        prediction_set = []
        prediction_set.append((mu_on[t] - v_cut, mu_on[t] + v_cut))
        return prediction_set, cal_size, cal_size

    else:
        raise ValueError(f"Unknown method: {method!r}")

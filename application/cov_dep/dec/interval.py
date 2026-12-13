import math
from typing import List, Tuple

import numpy as np

if __package__:
    from .config import reference_set_method
    from .selection import selection_rule_final
else:
    from config import reference_set_method
    from selection import selection_rule_final


def get_smoothed_cutoff_with_N1(
    scores: List[float],
    alpha: float,
    N1: int,
    method: str
) -> float:
    """
    Invert the PEMI p-value for the candidate residual v_test.

    Let `scores` contain the visible conformity scores from reference
    permutations satisfying pi(test_position) != observed_test_index.

    N1 is the number of reference permutations satisfying
    pi(test_position) == observed_test_index. For each such permutation,
    the conformity score equals the candidate residual v_test.

    Non-randomized p-value:
        p(v) =
            (#{s > v} + #{s == v} + N1)
            / (len(scores) + N1)

    Randomized p-value:
        p_rand(v) =
            (#{s > v} + U * (#{s == v} + N1))
            / (len(scores) + N1)

    The prediction set uses the strict condition p(v) > alpha.

    Returns
    -------
    cutoff:
        +inf:
            all residual values are accepted;
        finite value:
            accepted residuals are at or below the cutoff;
        -inf:
            no nonnegative residual value is accepted.

    For the randomized method, when the exact accepted region is v < q,
    np.nextafter(q, -inf) is returned to encode the open endpoint using
    a floating-point cutoff.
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

    unique_scores, multiplicities = np.unique(
        scores_arr,
        return_counts=True
    )

    # Method 1: exact inversion of the non-randomized PEMI p-value.
    if method == "upper":
        # For v larger than every visible score, only the N1
        # candidate-score copies contribute to the p-value.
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
                # v itself is accepted because the p-value comparison
                # uses visible scores greater than or equal to v.
                return float(v)

            num_gt += multiplicity

        # For alpha in (0, 1), this branch should normally be unreachable
        # when at least one visible score exists.
        return -math.inf

    # Method 2: exact inversion of the randomized PEMI p-value.
    elif method == "randomize":
        U = float(np.random.uniform(0, 1))

        # P-value for a candidate residual larger than all visible scores.
        if U * N1 / total > alpha:
            return math.inf

        num_gt = 0

        for v, multiplicity in zip(
            unique_scores[::-1],
            multiplicities[::-1]
        ):
            multiplicity = int(multiplicity)

            # Candidate residual is exactly equal to v.
            p_val_at_v = (
                num_gt
                + U * (multiplicity + N1)
            ) / total

            if p_val_at_v > alpha:
                # Exact boundary is closed: candidate residual v is accepted.
                return float(v)

            # Candidate residual is immediately below v. The visible scores
            # equal to v now contribute to the strict-greater count.
            p_val_below_v = (
                num_gt
                + multiplicity
                + U * N1
            ) / total

            if p_val_below_v > alpha:
                # Exact accepted region is residual < v rather than <= v.
                return float(np.nextafter(float(v), -math.inf))

            num_gt += multiplicity

        # Even residuals below all visible scores are rejected.
        # Since conformity scores are nonnegative, this represents
        # an empty prediction interval.
        return -math.inf

    else:
        raise ValueError(f"Unknown method: {method!r}")


def get_standard_conformal_cutoff(
    scores: List[float],
    alpha: float
) -> float:
    """
    Compute the standard non-randomized split-conformal cutoff.

    For n calibration scores, this returns the
        ceil((n + 1) * (1 - alpha))-th
    smallest calibration score, with +inf returned when that rank
    exceeds n.

    This is equivalent to appending +inf under the standard conformal
    empirical-quantile convention, but avoids relying on NumPy's
    interpolation convention.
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

    return float(
        np.partition(scores_arr, rank - 1)[rank - 1]
    )


def construct_prediction_interval(
    t: int,
    Y_on: np.ndarray,
    mu_on: np.ndarray,
    Y_off: np.ndarray,
    mu_off: np.ndarray,
    history: List[bool],
    M: int,
    alpha: float,
    quantile_method: str = "upper",
    reference_set_method: str = reference_set_method
) -> Tuple[float, float, int, int]:
    """
    Build a prediction interval at online time t.

    This function is assumed to be called only when the observed
    online point at time t is selected.
    """

    if reference_set_method in {"ours", "taxonomy"}:
        n_off = len(mu_off)

        mu_aug = np.concatenate((mu_off, mu_on))
        Y_aug = np.concatenate((Y_off, Y_on))

        i = t
        current_index = i + n_off

        if reference_set_method == "taxonomy":
            if len(history) <= i:
                raise ValueError(
                    "taxonomy requires the observed selection history "
                    "through the current time t."
                )
            if not bool(history[i]):
                raise ValueError(
                    "taxonomy prediction intervals are constructed only "
                    "at selected time points."
                )

        indices_aug = list(range(current_index + 1))
        base_perm_aug = tuple(indices_aug)

        mu_slice = mu_aug[:current_index + 1]

        def permutation_is_selected(pi: Tuple[int, ...]) -> bool:
            """
            Replay the online selection trajectory under permutation pi.

            The first n_off permuted positions are treated as offline data.
            Positions n_off, ..., n_off + t - 1 are the online history,
            and position n_off + t is the current test position.
            """
            cum = 0

            for k in range(i):
                original_index = pi[k + n_off]

                selected_k = bool(
                    selection_rule_final(
                        mu_slice[original_index],
                        cum
                    )
                )

                # The ordinary PEMI reference set conditions only on
                # selection at time t.  The singleton-taxonomy reference
                # set additionally requires the entire permuted selection
                # trajectory to equal the observed trajectory.
                if (
                    reference_set_method == "taxonomy"
                    and selected_k != bool(history[k])
                ):
                    return False

                if selected_k:
                    cum += 1

            test_original_index = pi[current_index]

            selected_t = bool(
                selection_rule_final(
                    mu_slice[test_original_index],
                    cum
                )
            )

            if (
                reference_set_method == "taxonomy"
                and selected_t != bool(history[i])
            ):
                return False

            return selected_t

        if (
            reference_set_method == "taxonomy"
            and not permutation_is_selected(base_perm_aug)
        ):
            raise ValueError(
                "history is inconsistent with the observed selection "
                "trajectory replayed under the identity permutation."
            )

        # Draw M permutations with replacement. Retain duplicates,
        # including repeated draws of the identity permutation.
        candidate_permutations = [
            tuple(np.random.permutation(indices_aug))
            for _ in range(M)
        ]

        # Identity is included because this function is called at a
        # genuinely selected time point. Other permutations must preserve
        # current selection, or the full trajectory for singleton taxonomy.
        perms_selected = [base_perm_aug]

        for pi in candidate_permutations:
            if permutation_is_selected(pi):
                perms_selected.append(pi)

        cal_size = len(perms_selected)

        # Separate reference permutations whose final score is visible
        # from permutations whose final score equals the candidate score.
        N1 = 0
        scores: List[float] = []

        for pi in perms_selected:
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

        if cal_size != len(scores) + N1:
            raise RuntimeError(
                "Reference-set accounting error: "
                "cal_size must equal len(scores) + N1."
            )
        b_size = len(scores)

        # Do not append +inf here. The PEMI p-value denominator is exactly
        # the reference-set size len(scores) + N1.
        v_cut = get_smoothed_cutoff_with_N1(
            scores=scores,
            alpha=alpha,
            N1=N1,
            method=quantile_method
        )

        return (
            mu_on[t] - v_cut,
            mu_on[t] + v_cut,
            cal_size,
            b_size
        )

    elif reference_set_method == "vanilla":
        n_off = len(mu_off)

        mu_aug = np.concatenate((mu_off, mu_on))
        Y_aug = np.concatenate((Y_off, Y_on))

        if t + n_off == 0:
            return -math.inf, math.inf, 0, 0

        i = t
        current_index = n_off + i

        # Use every labeled point preceding the current online point:
        # all offline points and online points 0, ..., t - 1.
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

from __future__ import annotations

import math
from typing import TYPE_CHECKING, List, Tuple

import numpy as np

if TYPE_CHECKING:
    from quantile_forest import RandomForestQuantileRegressor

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
    Invert the PEMI p-value for the candidate score v_test.

    `scores` contains the visible conformity scores from reference
    permutations with pi(test_position) != observed_test_index.

    `N1` is the number of reference permutations with
    pi(test_position) == observed_test_index. For each such permutation,
    the conformity score equals the candidate score v_test.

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
        +inf means every score is accepted.
        A finite value q means scores up to q are accepted.
        -inf means no finite score is accepted.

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
        # equal to the candidate score contribute to the p-value.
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

            # The candidate score is exactly v.
            p_val_at_v = (
                num_gt
                + U * (multiplicity + N1)
            ) / total

            if p_val_at_v > alpha:
                return float(v)

            # The candidate score is immediately below v. Scores equal
            # to v now enter the strict-greater count with full weight.
            p_val_below_v = (
                num_gt
                + multiplicity
                + U * N1
            ) / total

            if p_val_below_v > alpha:
                return float(np.nextafter(float(v), -math.inf))

            num_gt += multiplicity

        # Even scores below every visible score are rejected.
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


def predict_cqr_bounds(
    qrf_model: RandomForestQuantileRegressor,
    X: np.ndarray,
    alpha: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict the lower and upper conditional quantiles for a batch."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1.")
    cqr_quantiles = [alpha / 2.0, 1.0 - alpha / 2.0]
    predictions = qrf_model.predict(X, quantiles=cqr_quantiles)
    return predictions[:, 0], predictions[:, 1]


def compute_cqr_score_batch(
    qrf_model: RandomForestQuantileRegressor,
    X: np.ndarray,
    Y: np.ndarray,
    alpha: float
) -> np.ndarray:
    """Return max(q_lower - Y, Y - q_upper) for each observation."""
    if len(Y) == 0:
        return np.empty(0, dtype=float)
    q_lower, q_upper = predict_cqr_bounds(qrf_model, X, alpha)
    return np.maximum(q_lower - Y, Y - q_upper)


def construct_prediction_interval(
    t: int,
    Y_on: np.ndarray,
    mu_on: np.ndarray,
    Y_off: np.ndarray,
    mu_off: np.ndarray,
    M: int,
    alpha: float,
    quantile_method: str = "upper",
    reference_set_method: str = reference_set_method,
    *,
    X_off: np.ndarray | None = None,
    X_on: np.ndarray | None = None,
    qrf_model: RandomForestQuantileRegressor | None = None
) -> Tuple[float, float, int, int]:
    """
    Build a residual or CQR prediction interval at online time t.

    Supply the fitted qrf_model and both feature arrays to use CQR.
    The returned values are the lower bound, upper bound, Cal, and B.

    The selection rule is covariate-dependent, so the selection-
    preserving reference set does not depend on the candidate label y.
    """
    if qrf_model is not None and (X_off is None or X_on is None):
        raise ValueError("X_off and X_on must be provided for CQR intervals.")

    n_off = len(mu_off)
    current_index = n_off + t
    mu_aug = np.concatenate((mu_off, mu_on))
    Y_aug = np.concatenate((Y_off, Y_on))

    if reference_set_method == "ours":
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
        permuted_score_indices: List[int] = []

        for pi in perms_selected:
            test_original_index = pi[current_index]

            if test_original_index == current_index:
                N1 += 1
            else:
                permuted_score_indices.append(test_original_index)
        score_indices = permuted_score_indices

    elif reference_set_method == "vanilla":
        # Every offline point and all online points before time t.
        score_indices = slice(current_index)

    else:
        raise ValueError(
            f"Unknown reference_set_method: {reference_set_method!r}"
        )

    if qrf_model is None:
        scores = np.abs(Y_aug[score_indices] - mu_aug[score_indices]).tolist()
    else:
        X_aug = np.concatenate((X_off, X_on))
        scores = compute_cqr_score_batch(
            qrf_model, X_aug[score_indices], Y_aug[score_indices], alpha
        ).tolist()

    b_size = len(scores)
    if reference_set_method == "ours":
        if cal_size != b_size + N1:
            raise RuntimeError(
                "Reference-set accounting error: "
                "cal_size must equal len(scores) + N1."
            )
        # The p-value denominator is exactly len(scores) + N1.
        v_cut = get_smoothed_cutoff_with_N1(
            scores=scores,
            alpha=alpha,
            N1=N1,
            quantile_method=quantile_method
        )

    else:
        cal_size = b_size
        v_cut = get_standard_conformal_cutoff(scores=scores, alpha=alpha)

    if qrf_model is None:
        lower = upper = mu_on[t]
    else:
        q_lower, q_upper = predict_cqr_bounds(qrf_model, X_on[t].reshape(1, -1), alpha)
        lower, upper = q_lower[0], q_upper[0]

    return lower - v_cut, upper + v_cut, cal_size, b_size

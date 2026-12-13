# File: decision_permutation/selection.py
if __package__:
    from .config import E_LOND_ONLINE_HORIZON, method
else:
    from config import E_LOND_ONLINE_HORIZON, method
from typing import List, Union
import numpy as np


def selection_rule_conformal_p_value(
    w_i: List[float],
    c_i: List[float],
    Y_on: np.ndarray,
    mu_on: np.ndarray,
    Y_cal: np.ndarray,
    mu_cal: np.ndarray,
    c_cal: np.ndarray,
    w_i_cal: np.ndarray,
    perm_on: tuple,
    y_index: int,
    k: int,
    u: Union[float, np.ndarray],
    method: str = method

) -> bool:
    """
    Selection rule: fixed threshold or adaptive threshold.

    Parameters
    ----------
    w_i : List[float]
        weight of the current t.
    X_on : np.ndarray
        covariates of the calibration and test points.
    Y_on : np.ndarray
        outcomes of the calibration and test points.
    mu_on : np.ndarray
        mu of the calibration and test points.
    X_cal : np.ndarray
        covariates of the calibration points.
    Y_cal : np.ndarray
        outcomes of the calibration points.
    mu_cal : np.ndarray
        mu of the calibration points.
    c_cal : np.ndarray
        c of the calibration points.
    w_i_cal : np.ndarray
        weight of the calibration points.
    perm_on : np.ndarray
        permutation of the calibration and test points.
    y_index : int
        index of the current test point.
    method : str, optional
        "fixed threshold" or "adaptive threshold" .
    """


    if isinstance(mu_on, (np.float64, float, int)):
        return False


    if method == "fixed_threshold":
        perm = np.asarray(perm_on, dtype=int)
        weights = np.asarray(w_i, dtype=float)

        scores = np.asarray(mu_on)[perm] - np.asarray(c_i)[perm]
        y_perm = np.asarray(Y_on)[perm]
        c_perm = np.asarray(c_i)[perm]

        current_pos = len(weights) - 1
        numerator = weights[current_pos]

        test_is_in_online_history = 0 <= y_index < current_pos

        for pos in range(current_pos):
            score_indicator = scores[pos] >= scores[current_pos]

            if test_is_in_online_history and pos == y_index:
                numerator += (
                    k
                    * weights[pos]
                    * score_indicator
                )
            else:
                numerator += (
                    weights[pos]
                    * score_indicator
                    * (y_perm[pos] <= c_perm[pos])
                )

        denominator = np.sum(weights)
        p_value = numerator / denominator

        threshold = 0.3
        return p_value <= threshold

    elif method == "rLOND_threshold":

        # p_{i,sigma}^{w,k} = (w_i + sum_{t!=j}^{i-1} w_t * 1{S_t >= S_i, Y_t <= c_t} + k * w_j * 1{S_j >= S_i}) / sum_{t=1}^i w_t


        alpha_fdr = 0.4

        scores=mu_on[list(perm_on)]-c_i[list(perm_on)]
        y_perm=Y_on[list(perm_on)]



        i=len(w_i)-1
        numerator = w_i[i]   # w_i

        # w0 = 0.3*alpha_fdr   # Initial weight
        # b0 = 0.7*alpha_fdr  # Penalty for rejections
        pvalues=[]
        taus=[]


        # Compute gamma_t = log(log(max(t, 2))) / (t * exp(sqrt(log(t))))
        # from math import log, exp, sqrt
        # gammas=[]

        # for t in range(i+1):
        #     t_max = max(t+1, 2)
        #     log_t = log(t_max)
        #     gamma_t = log_t / ((t+1) * exp(sqrt(log(t+1))))
        #     gammas.append(gamma_t)


        import mpmath as mp
        p=1.6
        c=1.0/float(mp.zeta(p))
        gammas=[c * (t+1)**(-p) for t in range(i+1)]
        # for t in range(i+1):
        #     gamma_t=1.0/(t+1)**1.6
        #     gammas.append(gamma_t)


        # w_i + sum_{t!=j}^{i-1} w_t * 1{S_t >= S_i, Y_t <= c_t} + k * w_j * 1{S_j >= S_i}
        # u=np.random.uniform(0,1)
        for j in range(i+1):
            numerator=w_i[j]
            for t in range(j):
                # numerator=w_i[j]
                if t==y_index:
                    numerator += k*w_i[t]*(scores[t]>=scores[j])
                else:
                    numerator += w_i[t]*(scores[t]>=scores[j] and y_perm[t]<=c_i[t])

            p_value = numerator / np.sum(w_i[:j+1])
            pvalues.append(p_value)

            #alpha = compute_alpha_lord(j, taus, gammas, w0, b0)
            alpha = compute_alpha_rlond_BY(j, taus, gammas, alpha_fdr,u)
            if p_value <= alpha:
                taus.append(j)


        #taus=[]
        #for j in range(i+1):
        #    alpha = compute_alpha(j, taus, gammas, w0, b0)
        #    if pvalues[j] <= alpha:
        #        taus.append(j)

        #adaptive_threshold = compute_alpha_lord(i, taus, gammas, w0, b0)
        return pvalues[i] <= alpha

    elif method == "online_BH_threshold":

        # p_{i,sigma}^{w,k} = (w_i + sum_{t!=j}^{i-1} w_t * 1{S_t >= S_i, Y_t <= c_t} + k * w_j * 1{S_j >= S_i}) / sum_{t=1}^i w_t


        alpha_fdr = 0.4

        scores=mu_on[list(perm_on)]-c_i[list(perm_on)]
        y_perm=Y_on[list(perm_on)]



        i=len(w_i)-1
        numerator = w_i[i]   # w_i

        # w0 = 0.3*alpha_fdr   # Initial weight
        # b0 = 0.7*alpha_fdr  # Penalty for rejections
        pvalues=[]
        taus=[]


        # Compute gamma_t = log(log(max(t, 2))) / (t * exp(sqrt(log(t))))
        # from math import log, exp, sqrt
        # gammas=[]

        # for t in range(i+1):
        #     t_max = max(t+1, 2)
        #     log_t = log(t_max)
        #     gamma_t = log_t / ((t+1) * exp(sqrt(log(t+1))))
        #     gammas.append(gamma_t)


        import mpmath as mp
        p=1.6
        c=1.0/float(mp.zeta(p))
        gammas=[c * (t+1)**(-p) for t in range(i+1)]


        # w_i + sum_{t!=j}^{i-1} w_t * 1{S_t >= S_i, Y_t <= c_t} + k * w_j * 1{S_j >= S_i}
        #u=np.random.uniform(0,1)
        for j in range(i+1):
            numerator=w_i[j]*u
            for t in range(j):
                # numerator=w_i[j]
                if t==y_index:
                    numerator += k*w_i[t]*(scores[t]>=scores[j])
                else:
                    numerator += w_i[t]*(scores[t]>=scores[j] and y_perm[t]<=c_i[t])

            p_value = numerator / np.sum(w_i[:j+1])
            pvalues.append(p_value)

            #alpha = compute_alpha_lord(j, taus, gammas, w0, b0)
            alpha = compute_alpha_online_BH(j, pvalues, gammas, alpha_fdr)
            if p_value <= alpha:
                taus.append(j)


        #taus=[]
        #for j in range(i+1):
        #    alpha = compute_alpha(j, taus, gammas, w0, b0)
        #    if pvalues[j] <= alpha:
        #        taus.append(j)

        #adaptive_threshold = compute_alpha_lord(i, taus, gammas, w0, b0)
        return pvalues[i] <= alpha

    elif method == "E_LOND_threshold":

        alpha_fdr = 0.5


        perm = np.asarray(perm_on, dtype=int)
        scores = mu_on[perm] - c_i[perm]
        y_perm = Y_on[perm]


        n_cal = len(mu_cal)
        scores_cal = mu_cal - c_cal

        i = len(w_i) - 1

        pvalues_neg = []
        pvalues_pos = []

        taus_neg = []
        taus_pos = []
        taus_e_lond = []

        # Normalize gamma over the fixed experiment horizon, then use its prefix.
        T_max = E_LOND_ONLINE_HORIZON
        gamma_power = 0.8

        gamma_indices = np.arange(1, T_max + 1, dtype=float)
        gamma_raw = gamma_indices ** (-gamma_power)
        gamma_full = gamma_raw / np.sum(gamma_raw)


        gammas = gamma_full[: i + 1]


        # Reuse the same time-indexed randomizers for all permutations and both regimes.
        u_seq = np.asarray(u, dtype=float)

        if u_seq.ndim != 1 or len(u_seq) < i + 1:
            raise ValueError(
                "For Ue-LOND, u must be a one-dimensional sequence "
                "with at least len(w_i) entries."
            )

        if np.any(u_seq[: i + 1] <= 0) or np.any(u_seq[: i + 1] > 1):
            raise ValueError("Each Ue-LOND randomizer must lie in (0, 1].")


        #


        # A negative online index locates the original test point in the offline split.
        test_in_cal = y_index < 0
        test_cal_pos = y_index + n_cal if test_in_cal else None

        if test_in_cal and not (0 <= test_cal_pos < n_cal):
            raise ValueError(
                "The implied position of the current test point "
                "in the offline calibration set is invalid."
            )


        for j in range(i):


            #


            # The auxiliary p-values start at zero and one, respectively.
            numerator_neg = 0.0
            numerator_pos = 1.0

            for cal_pos in range(n_cal):


                # Substitute the candidate indicator k for the unknown test outcome.
                if test_in_cal and cal_pos == test_cal_pos:
                    continue

                ordinary_indicator = (
                    scores_cal[cal_pos] >= scores[j]
                    and Y_cal[cal_pos] <= c_cal[cal_pos]
                )

                numerator_neg += ordinary_indicator
                numerator_pos += ordinary_indicator


            #
            # k * 1{F_t >= F_{pi(j)}} * 1{pi^{-1}(t) <= 0}.

            if test_in_cal:
                special_term = k * (
                    scores_cal[test_cal_pos] >= scores[j]
                )

                numerator_neg += special_term
                numerator_pos += special_term

            p_value_neg = numerator_neg / (n_cal + 1)
            p_value_pos = numerator_pos / (n_cal + 1)

            pvalues_neg.append(p_value_neg)
            pvalues_pos.append(p_value_pos)


            alpha_neg = compute_alpha_lond(
                j,
                taus_neg,
                gammas,
                alpha_fdr,
                1.0,
            )

            alpha_pos = compute_alpha_lond(
                j,
                taus_pos,
                gammas,
                alpha_fdr,
                1.0,
            )

            # E_j^k = 1{p_j^{k,+} <= alpha_j^{k,+}}
            #         / alpha_j^{k,-}
            e_value_j = float(p_value_pos <= alpha_pos) / alpha_neg


            #
            # alpha_j^{Ue-LOND}
            # = alpha_j^{e-LOND} / U_j.

            # Randomize the e-LOND level only, leaving the auxiliary levels unchanged.
            alpha_j = compute_alpha_lond(
                j,
                taus_e_lond,
                gammas,
                alpha_fdr,
                float(u_seq[j]),
            )


            if p_value_neg <= alpha_neg:
                taus_neg.append(j)

            if p_value_pos <= alpha_pos:
                taus_pos.append(j)

            if e_value_j >= 1.0 / alpha_j:
                taus_e_lond.append(j)


        #


        # The final p-plus uses the same initial value as the historical terms.
        numerator_i_pos = 1.0

        for cal_pos in range(n_cal):
            if test_in_cal and cal_pos == test_cal_pos:
                continue

            ordinary_indicator = (
                scores_cal[cal_pos] >= scores[i]
                and Y_cal[cal_pos] <= c_cal[cal_pos]
            )

            numerator_i_pos += ordinary_indicator

        if test_in_cal:
            special_term_i = k * (
                scores_cal[test_cal_pos] >= scores[i]
            )
            numerator_i_pos += special_term_i

        p_i_pos = numerator_i_pos / (n_cal + 1)


        alpha_neg_i = compute_alpha_lond(
            i,
            taus_neg,
            gammas,
            alpha_fdr,
            1.0,
        )

        alpha_pos_i = compute_alpha_lond(
            i,
            taus_pos,
            gammas,
            alpha_fdr,
            1.0,
        )


        e_lond = float(p_i_pos <= alpha_pos_i) / alpha_neg_i


        alpha_i = compute_alpha_lond(
            i,
            taus_e_lond,
            gammas,
            alpha_fdr,
            float(u_seq[i]),
        )

        is_selected = e_lond >= 1.0 / alpha_i

        return is_selected

    else:
        raise ValueError(f"Unknown method: {method!r}")

def compute_alpha_lord(t:int, taus: List[int], gammas: List[float], w0: float, b0: float):
    adaptive_threshold = w0 * gammas[t]
    # Simulate rejection times (tau_j), here we assume a list of past rejection times
    for tau_j in taus:
        if tau_j != 0:  # t1 is the first rejection time, adjust accordingly
            adaptive_threshold += gammas[t-tau_j] * b0
    return adaptive_threshold

def compute_alpha_lond(t:int, taus: List[int], gammas: List[float], alpha_fdr: float, u: float):
    taus_length=len(taus)
    alpha_lond=alpha_fdr * gammas[t] * (taus_length+1)
    return alpha_lond/u

def compute_alpha_online_BH(t: int, pvalues: List[float], gammas: List[float], alpha_fdr: float):
    k_star = 0
    for k in range(1, t + 1):
        sum_val = sum(1 for j in range(t) if pvalues[j] <= k * alpha_fdr * gammas[j])
        if sum_val < k:
            k_star = k - 1
            break
    else:
        k_star = t
    threshold = k_star * alpha_fdr * gammas[t-1] if k_star > 0 else 0
    return threshold

def compute_alpha_rlond_BY(t: int,taus: List[int],gammas: List[float],alpha: float,u: float) -> float:

    H_t = 0.0
    for i in range(1, t+2):
        H_t += 1.0 / i


    #R_prev = sum(1 for tau in taus if 1 <= tau <= t - 1)
    R_prev = len(taus)


    r = (R_prev + 1)/u
    r = r if r <= t+1 else t+1

    # BY reshaping: beta_t = r / H_t
    beta_BY = r / H_t


    alpha_t = alpha * gammas[t-1] * beta_BY
    return alpha_t
